#include "../src/core_memory.hpp"
#include "../baselines/native_adapter.hpp"
#include "vecs.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <map>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <omp.h>
#include <sys/resource.h>

namespace {
using namespace formal;
struct Layers {
    std::vector<uint8_t> heights;
    std::vector<size_t> offsets;
    std::vector<std::vector<U>> ids;
    explicit Layers(std::vector<uint8_t> h) : heights(std::move(h)), offsets(heights.size() + 1) {
        if (heights.empty())
            throw std::invalid_argument("empty HNSW layer assignment");
        unsigned max = *std::max_element(heights.begin(), heights.end());
        if (max >= 64)
            throw std::invalid_argument("invalid HNSW layer assignment");
        ids.resize(max + 1);
        for (U i = 0; i < heights.size(); ++i) {
            offsets[i + 1] = offsets[i] + 4 + size_t(heights[i]) * 132;
            for (U l = 1; l <= heights[i]; ++l)
                ids[l].push_back(i);
        }
    }
    static Layers read(const Index &g) {
        const auto &tail = IndexBuilder::upper(g);
        size_t pos = 0;
        std::vector<uint8_t> levels(g.size());
        for (auto &l : levels) {
            U length;
            std::memcpy(&length, tail.data() + pos, 4);
            l = length / 132;
            pos += 4 + length;
        }
        return Layers(std::move(levels));
    }
    std::vector<char> empty_tail() const {
        std::vector<char> out(offsets.back());
        for (U i = 0; i < heights.size(); ++i) {
            U bytes = 132u * heights[i];
            std::memcpy(out.data() + offsets[i], &bytes, 4);
        }
        return out;
    }
    Index slice(const Index &g, U level) const {
        if (level >= ids.size() || ids[level].empty())
            return {};
        const auto &members = ids[level];
        auto rank = [&](U id) {
            auto it = std::lower_bound(members.begin(), members.end(), id);
            if (it == members.end() || *it != id)
                throw std::runtime_error("upper edge below layer");
            return static_cast<U>(it - members.begin());
        };
        Index out = IndexBuilder::empty_layer0(members.size(), g.dimension(), rank(g.entry()));
        for (U i = 0; i < members.size(); ++i) {
            U u = members[i], local[32];
            auto row = reinterpret_cast<const U *>(IndexBuilder::upper(g).data() + offsets[u] + 4 +
                                                   132 * (level - 1));
            for (U j = 0; j < row[0]; ++j)
                local[j] = rank(row[j + 1]);
            write_record(out, i, g.vector(u), local, row[0]);
        }
        return out;
    }
    void install(std::vector<char> &tail, U level, const Index &g) const {
        const auto &map = ids[level];
        if (g.size() != map.size())
            throw std::runtime_error("wrong output layer size");
        for (U i = 0; i < map.size(); ++i) {
            auto r = g.row(i);
            if (r[0] > 32)
                throw std::runtime_error("upper level degree overflow");
            auto *dst =
                reinterpret_cast<U *>(tail.data() + offsets[map[i]] + 4 + 132 * (level - 1));
            dst[0] = r[0];
            for (U j = 1; j <= r[0]; ++j)
                dst[j] = map.at(r[j]);
        }
    }
};
Matrix<float> load_fbin(const std::filesystem::path &file) {
    Matrix<float> x{};
    std::ifstream in(file, std::ios::binary);
    if (!in.read(reinterpret_cast<char *>(&x.rows), 4)
             .read(reinterpret_cast<char *>(&x.width), 4) ||
        !x.rows || x.rows > INT32_MAX || !x.width || x.width > 1024 ||
        std::filesystem::file_size(file) != 8 + uint64_t(x.rows) * x.width * 4)
        throw std::invalid_argument("invalid fbin shape");
    x.data.resize(size_t(x.rows) * x.width);
    if (!in.read(reinterpret_cast<char *>(x.data.data()), x.data.size() * 4))
        throw std::runtime_error("truncated fbin");
    return x;
}
Index merge_layer(const Index &a, const Index &b, const std::string &method, U entry, U cap,
                  U threads) {
    if (method == "rnsm")
        return rnsm_layer(a, b, cap, entry);
    ggm::MergeConfig cfg;
    cfg.entry = entry;
    cfg.threads = threads;
    cfg.receiver_capacity = cap;
    cfg.forward_limit = cap / 2;
    return ggm::merge(a, b, cfg).index;
}
void log_layer(U layer, U n, double start) {
    std::cout << "LAYER " << layer << ' ' << n << ' ' << ggm::now() - start << '\n';
}
void full_merge(const std::string &method, U threads, U entry, const char *out, const char *ap,
                const char *bp, double &core) {
    auto a = Index::load(ap), b = Index::load(bp);
    if (a.dimension() != b.dimension() || uint64_t(a.size()) + b.size() > INT32_MAX)
        throw std::invalid_argument("incompatible HNSW inputs");
    ggm_measure::CoreMemory memory;
    const double begin = ggm::now();
    auto la = Layers::read(a), lb = Layers::read(b);
    auto heights = la.heights;
    heights.insert(heights.end(), lb.heights.begin(), lb.heights.end());
    Layers all(std::move(heights));
    if (entry >= all.heights.size() || all.heights[entry] + 1 != all.ids.size())
        throw std::invalid_argument("expected shared highest-level query entry");
    double tick = ggm::now();
    auto base = merge_layer(a, b, method, entry, 64, threads);
    log_layer(0, base.size(), tick);
    auto tail = all.empty_tail();
    for (U l = 1; l < all.ids.size(); ++l) {
        tick = ggm::now();
        auto x = la.slice(a, l), y = lb.slice(b, l);
        auto &members = all.ids[l];
        U ep = std::lower_bound(members.begin(), members.end(), entry) - members.begin();
        auto merged = !x.size()   ? std::move(y)
                      : !y.size() ? std::move(x)
                                  : merge_layer(x, y, method, ep, 32, threads);
        all.install(tail, l, merged);
        log_layer(l, merged.size(), tick);
    }
    IndexBuilder::set_upper(base, std::move(tail), all.ids.size() - 1, entry);
    core = ggm::now() - begin;
    memory.finish();
    base.save(out);
}
// Required in every formal invocation. Fixed author switches have one supported value here.
PipOptions pipnn_config(int argc, char **argv, const std::string &kind) {
    std::map<std::string, std::string> flags;
    for (int i = 8; i < argc; i += 2) {
        if (i + 1 == argc || !flags.emplace(argv[i], argv[i + 1]).second)
            throw std::invalid_argument("incomplete or duplicate PiPNN option");
    }
    auto take = [&](const char *key) {
        auto it = flags.find(key);
        if (it == flags.end())
            throw std::invalid_argument(std::string("missing PiPNN option ") + key);
        auto value = it->second;
        flags.erase(it);
        return value;
    };
    auto integer = [&](const char *key) { return parse(take(key).c_str()); };
    auto real = [&](const char *key) {
        auto value = take(key);
        size_t used = 0;
        double v = std::stod(value, &used);
        if (used != value.size() || !std::isfinite(v))
            throw std::invalid_argument(std::string("invalid PiPNN value for ") + key);
        return v;
    };
    PipOptions p{};
    p.leaf_k = integer("--leaf-knn");
    p.alpha = real("--alpha");
    p.clusters = integer("--clusters");
    p.capacity = integer("--leaf-capacity");
    p.first = integer("--first-fanout");
    p.second = integer("--second-fanout");
    p.budget = integer("--fanout-budget");
    p.per_level = integer("--fanout-per-level");
    p.leaders = integer("--top-leaders");
    p.fraction = real("--leader-fraction");
    p.fixed_leaders = integer("--fixed-leaders");
    p.hash_bits = integer("--hash-bits");
    p.table_size = integer("--table-size");
    p.degree = integer("--degree");
    p.upper_degree = integer("--upper-degree");
    for (auto [key, value] : {std::pair{"--leaf-method", "bidirected-eigen"},
                               {"--prune", "on"}, {"--final-prune", "on"}, {"--reservoir", "on"},
                               {"--level-by-level", "off"}, {"--no-merge", "off"}})
        if (take(key) != value)
            throw std::invalid_argument(std::string("unsupported PiPNN option ") + key);
    if (!flags.empty() || !p.leaf_k || p.leaf_k >= p.capacity || p.alpha < 1 ||
        !p.clusters || !p.first || p.first > 100 || !p.second || p.second > 100 ||
        p.budget != p.first * p.second || !p.leaders || p.fraction <= 0 || p.fraction > 1 ||
        !p.hash_bits || p.hash_bits > 16 || !p.table_size ||
        p.degree != (kind == "nsg" ? 32u : 64u) || p.upper_degree != 32)
        throw std::invalid_argument("invalid PiPNN configuration for graph type");
    std::cout << "PIPNN_CONFIG";
    for (int i = 8; i < argc; i += 2)
        std::cout << ' ' << argv[i] + 2 << '=' << argv[i + 1];
    std::cout << '\n';
    return p;
}

void rebuild(const std::string &kind, U entry, const char *out, const char *bp,
             const char *assignment, const PipOptions &options, double &core) {
    auto x = load_fbin(bp);
    std::vector<uint8_t> heights;
    if (kind == "full") {
        std::ifstream in(assignment, std::ios::binary);
        heights.resize(x.rows);
        if (!in.read(reinterpret_cast<char *>(heights.data()), heights.size()) || in.peek() != EOF)
            throw std::runtime_error("invalid canonical HNSW levels");
    }
    ggm_measure::CoreMemory memory;
    const double begin = ggm::now();
    const bool flat = kind == "nsg" || kind == "vamana";
    if (flat)
        entry = ggm::flat::centroid_entry(x.data.data(), x.rows, x.width);
    Index base = IndexBuilder::empty_layer0(x.rows, x.width, entry);
#pragma omp parallel for schedule(static)
    for (U i = 0; i < x.rows; ++i)
        write_record(base, i, x.data.data() + size_t(i) * x.width, nullptr, 0);
    if (!flat)
        std::vector<float>().swap(x.data);
    const double tick = ggm::now();
    pipnn_layer(base, options.degree, options);
    log_layer(0, base.size(), tick);
    if (flat) {
        ggm::flat::Config cfg(kind == "nsg" ? ggm::flat::Kind::nsg : ggm::flat::Kind::vamana);
        Rows rows(x.rows);
        for (U i = 0; i < x.rows; ++i) {
            auto r = base.row(i);
            rows[i].assign(r + 1, r + 1 + r[0]);
        }
        ggm::flat::Stats stats;
        ggm::flat::connect(rows, entry, cfg.degree, x.data.data(), x.width, stats);
        auto graph = ggm::flat::Graph::from_rows(entry, rows);
        core = ggm::now() - begin;
        memory.finish();
        graph.save(out, cfg.kind);
        return;
    }
    if (kind == "full") {
        Layers all(std::move(heights));
        auto tail = all.empty_tail();
        if (all.heights.at(entry) + 1 != all.ids.size())
            throw std::invalid_argument("expected highest entry");
        for (U l = 1; l < all.ids.size(); ++l) {
            double t = ggm::now();
            const auto &ids = all.ids[l];
            Index layer = IndexBuilder::empty_layer0(ids.size(), x.width, 0);
            for (U i = 0; i < ids.size(); ++i)
                write_record(layer, i, base.vector(ids[i]), nullptr, 0);
            pipnn_layer(layer, options.upper_degree, options);
            all.install(tail, l, layer);
            log_layer(l, ids.size(), t);
        }
        IndexBuilder::set_upper(base, std::move(tail), all.ids.size() - 1, entry);
    }
    core = ggm::now() - begin;
    memory.finish();
    base.save(out);
}
} // namespace
int main(int argc, char **argv) {
    try {
        if (argc < 8)
            throw std::invalid_argument("ggm_native METHOD KIND THREADS ENTRY OUTPUT INPUT ...");
        const std::string method = argv[1], kind = argv[2];
        U threads = parse(argv[3]), entry = parse(argv[4]);
        if (!threads || threads > 1024 || std::filesystem::exists(argv[5]))
            throw std::invalid_argument("invalid threads/output");
        if (kind != "full" && kind != "l0" && kind != "nsg" && kind != "vamana")
            throw std::invalid_argument("invalid graph kind");
        omp_set_dynamic(0);
        omp_set_num_threads(threads);
        setenv("PARLAY_NUM_THREADS", argv[3], 1);
        setenv("OPENBLAS_NUM_THREADS", "1", 1);
        std::cout << std::setprecision(12);
        double core = 0;
        if (method == "pipnn")
            rebuild(kind, entry, argv[5], argv[6], argv[7], pipnn_config(argc, argv, kind), core);
        else if (kind == "full" && (method == "pgim" || method == "rnsm") && argc == 8)
            full_merge(method, threads, entry, argv[5], argv[6], argv[7], core);
        else if (method == "rnsm" && (kind == "nsg" || kind == "vamana") && argc == 9) {
            auto x = load_fbin(argv[6]);
            ggm::flat::Config cfg(kind == "nsg" ? ggm::flat::Kind::nsg : ggm::flat::Kind::vamana);
            auto a = ggm::flat::Graph::load(argv[7], cfg.kind),
                 b = ggm::flat::Graph::load(argv[8], cfg.kind);
            if (x.rows != uint64_t(a.size()) + b.size())
                throw std::invalid_argument("vector count does not match both source graphs");
            if (cfg.kind == ggm::flat::Kind::vamana &&
                (a.max_degree() > cfg.degree || b.max_degree() > cfg.degree))
                throw std::invalid_argument("Vamana input exceeds its degree bound");
            ggm_measure::CoreMemory memory;
            const double begin = ggm::now();
            auto rows = rnsm_flat(a.without_redundant_edges(), b.without_redundant_edges(), x.data,
                                  x.width, cfg);
            entry = ggm::flat::centroid_entry(x.data.data(), x.rows, x.width);
            ggm::flat::Stats stats;
            ggm::flat::connect(rows, entry, cfg.degree, x.data.data(), x.width, stats);
            auto graph = ggm::flat::Graph::from_rows(entry, rows);
            core = ggm::now() - begin;
            memory.finish();
            graph.save(argv[5], cfg.kind);
        } else
            throw std::invalid_argument("invalid native method/graph arguments");
        rusage usage{};
        getrusage(RUSAGE_SELF, &usage);
        std::cout << "NATIVE_CORE " << core << ' ' << usage.ru_maxrss << '\n';
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
