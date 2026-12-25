#pragma once
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <sys/resource.h>
#include <unordered_set>
#include <vector>
namespace audit {
using Clock = std::chrono::steady_clock;
inline uint64_t total = 0, bins[16]{};
inline int bucket = 0;
inline std::string current;
inline uint64_t prior_count = 0;
inline Clock::time_point prior_time;
inline float squared(const float *a, const float *b, size_t d) {
    float s = 0;
    for (size_t k = 0; k < d; ++k) {
        float v = a[k] - b[k];
        s += v * v;
    }
    return s;
}
inline float distance(const void *a, const void *b, const void *p) {
    ++total;
    ++bins[bucket];
    return squared((const float *)a, (const float *)b, *(const size_t *)p);
}
inline void reset() {
    total = 0;
    std::fill(std::begin(bins), std::end(bins), 0);
    current.clear();
    bucket = 0;
}
inline void mark(const std::string &name, int b) {
    auto now = Clock::now();
    if (!current.empty())
        std::cout << "AUDIT_STAGE " << current
                  << " seconds=" << std::chrono::duration<double>(now - prior_time).count()
                  << " ndc=" << total - prior_count << std::endl;
    current = name;
    prior_time = now;
    prior_count = total;
    bucket = b;
}
inline double seconds(Clock::time_point t) {
    return std::chrono::duration<double>(Clock::now() - t).count();
}
inline uint64_t rss() {
    std::ifstream f("/proc/self/status");
    std::string k;
    while (f >> k) {
        if (k == "VmRSS:") {
            uint64_t v;
            f >> v;
            return v;
        }
        std::getline(f, k);
    }
    return 0;
}
inline void marker(const std::string &out, const std::string &name) {
    std::ofstream f(out + "/phase.txt");
    f << name;
}
struct Matrix {
    uint32_t n = 0, d = 0;
    std::vector<float> x;
    const float *operator[](size_t i) const {
        return x.data() + i * d;
    }
};
inline Matrix load(const std::string &p) {
    std::ifstream f(p, std::ios::binary);
    if (!f)
        throw std::runtime_error("missing " + p);
    uint32_t d = 0;
    if (!f.read((char *)&d, 4) || d < 1 || d > 1024)
        throw std::runtime_error("invalid FP32 dimension");
    f.seekg(0, std::ios::end);
    size_t bytes = f.tellg();
    if (!d || bytes % ((d + 1) * 4))
        throw std::runtime_error("bad fvecs");
    Matrix m;
    m.n = bytes / ((d + 1) * 4);
    m.d = d;
    m.x.resize(size_t(m.n) * d);
    f.seekg(0);
    for (size_t i = 0; i < m.n; ++i) {
        uint32_t dd;
        f.read((char *)&dd, 4);
        if (dd != d)
            throw std::runtime_error("dim");
        f.read((char *)(m.x.data() + i * d), d * 4);
    }
    return m;
}
struct Graph {
    uint32_t n = 0, d = 0, M = 32, ef = 200, entry = 0, maxlevel = 0;
    std::vector<uint32_t> levels;
    std::vector<std::vector<std::vector<uint32_t>>> adj;
};
template <class T> inline void put(std::ofstream &f, T v) {
    f.write((char *)&v, sizeof(v));
}
template <class T> inline T get(std::ifstream &f) {
    T v;
    f.read((char *)&v, sizeof(v));
    if (!f)
        throw std::runtime_error("truncated canonical graph");
    return v;
}
inline void save(const Graph &g, const std::string &p) {
    std::ofstream f(p, std::ios::binary);
    for (auto v : {0x46474331u, g.n, g.d, g.M, g.ef, g.entry, g.maxlevel})
        put(f, v);
    f.write((char *)g.levels.data(), g.n * 4);
    for (uint32_t u = 0; u < g.n; ++u)
        for (uint32_t l = 0; l <= g.levels[u]; ++l) {
            put(f, uint32_t(g.adj[l][u].size()));
            for (auto v : g.adj[l][u])
                put(f, v);
        }
    if (!f)
        throw std::runtime_error("write graph");
}
inline Graph read(const std::string &p) {
    std::ifstream f(p, std::ios::binary);
    if (get<uint32_t>(f) != 0x46474331u)
        throw std::runtime_error("graph magic");
    Graph g;
    g.n = get<uint32_t>(f);
    g.d = get<uint32_t>(f);
    g.M = get<uint32_t>(f);
    g.ef = get<uint32_t>(f);
    g.entry = get<uint32_t>(f);
    g.maxlevel = get<uint32_t>(f);
    g.levels.resize(g.n);
    f.read((char *)g.levels.data(), g.n * 4);
    g.adj.resize(g.maxlevel + 1, std::vector<std::vector<uint32_t>>(g.n));
    for (uint32_t u = 0; u < g.n; ++u)
        for (uint32_t l = 0; l <= g.levels[u]; ++l) {
            auto n = get<uint32_t>(f);
            g.adj[l][u].resize(n);
            for (auto &v : g.adj[l][u])
                v = get<uint32_t>(f);
        }
    return g;
}
inline void validate(const Graph &g) {
    if (g.entry >= g.n || g.levels[g.entry] < g.maxlevel)
        throw std::runtime_error("invalid entry/levels");
    uint64_t self = 0, dup = 0, edges = 0;
    for (unsigned l = 0; l <= g.maxlevel; ++l)
        for (unsigned u = 0; u < g.n; ++u) {
            if (g.adj[l][u].size() > (l ? g.M : g.M * 2))
                throw std::runtime_error("degree capacity");
            std::unordered_set<unsigned> seen;
            for (auto v : g.adj[l][u]) {
                if (v >= g.n || g.levels[v] < l)
                    throw std::runtime_error("invalid neighbor level/id");
                self += u == v;
                dup += !seen.insert(v).second;
                ++edges;
            }
        }
    std::cout << "AUDIT_GRAPH N=" << g.n << " maxlevel=" << g.maxlevel << " entry=" << g.entry
              << " edges=" << edges << " duplicate_edges=" << dup << " self=" << self << std::endl;
}
inline void cost(const std::string &out, double load_s, uint64_t load_ndc, double merge_s,
                 uint64_t input_rss, double serial_s, double adaptation_s = 0) {
    rusage ru{};
    getrusage(RUSAGE_SELF, &ru);
    std::ofstream f(out + "/cost.json");
    f << std::setprecision(12) << "{\"load_seconds\":" << load_s << ",\"load_ndc\":" << load_ndc
      << ",\"adaptation_seconds\":" << adaptation_s << ",\"kernel_seconds\":" << merge_s
      << ",\"merge_seconds\":" << merge_s + adaptation_s << ",\"merge_ndc\":" << total
      << ",\"input_rss_kib\":" << input_rss << ",\"after_merge_rss_kib\":" << rss()
      << ",\"process_hwm_kib\":" << ru.ru_maxrss << ",\"serialize_seconds\":" << serial_s
      << ",\"bins\":[";
    for (int i = 0; i < 16; ++i)
        f << (i ? "," : "") << bins[i];
    f << "]}";
}
} // namespace audit
