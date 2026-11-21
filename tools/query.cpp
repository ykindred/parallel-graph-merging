#include "../src/internal.hpp"
#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
struct Work {
    uint64_t distances = 0, expanded = 0, scanned = 0;
};
#ifdef GGM_QUERY_COUNTERS
static thread_local Work current;
#define GGM_QUERY_COUNT(field) (++current.field)
#endif
#include "hnswlib.h"

using U = unsigned;
template <class T> struct Matrix {
    U rows, width;
    std::vector<T> data;
};
template <class T> Matrix<T> read_matrix(const std::filesystem::path &path) {
    std::ifstream in(path, std::ios::binary);
    U width = 0;
    in.read(reinterpret_cast<char *>(&width), 4);
    if (!in || width == 0 || width > 1048576)
        throw std::runtime_error("invalid matrix " + path.string());
    auto bytes = std::filesystem::file_size(path), stride = (uint64_t(width) + 1) * 4;
    if (!bytes || bytes % stride || bytes / stride > UINT32_MAX)
        throw std::runtime_error("invalid row count");
    Matrix<T> out{U(bytes / stride), width, {}};
    out.data.resize(size_t(out.rows) * width);
    in.seekg(0);
    for (U i = 0; i < out.rows; ++i) {
        U k = 0;
        in.read(reinterpret_cast<char *>(&k), 4);
        in.read(reinterpret_cast<char *>(&out.data[size_t(i) * width]), size_t(width) * 4);
        if (k != width || !in)
            throw std::runtime_error("invalid matrix record");
    }
    return out;
}
U parse(const char *v) {
    std::string s(v);
    U n;
    auto [p, e] = std::from_chars(s.data(), s.data() + s.size(), n);
    if (e != std::errc() || p != s.data() + s.size())
        throw std::invalid_argument("invalid unsigned integer");
    return n;
}
int main(int argc, char **argv) {
    try {
        if (argc < 4)
            throw std::invalid_argument(
                "usage: ggm_query INDEX.native PANEL [--entry ID] [--limit N] EF [EF ...]");
        auto file = std::filesystem::path(argv[1]), panel = std::filesystem::path(argv[2]);
        auto q = read_matrix<float>(panel / "queries.fvecs");
        auto gt = read_matrix<U>(panel / "truth.ivecs");
        U count = q.rows, entry = UINT32_MAX;
        std::vector<U> efs;
        for (int i = 3; i < argc; ++i) {
            std::string o = argv[i];
            if ((o == "--entry" || o == "--limit") && i + 1 < argc) {
                auto value = parse(argv[++i]);
                (o == "--entry" ? entry : count) = value;
            } else
                efs.push_back(parse(argv[i]));
        }
        if (efs.empty() || !count || count > q.rows || gt.rows != q.rows || gt.width < 10 ||
            std::any_of(efs.begin(), efs.end(), [](U e) { return e < 10; }))
            throw std::invalid_argument("invalid query configuration");
        // Validate offsets, vector dimension, labels and adjacency before handing the file to
        // hnswlib.
        {
            auto meta = ggm::IndexReader::load(file, true);
            if (meta.dimension() != q.width || meta.size() < 10)
                throw std::invalid_argument("invalid query dimension or index size");
            if (entry != UINT32_MAX && (meta.max_level() != 0 || entry >= meta.size()))
                throw std::invalid_argument("entry override requires a valid ID in a flat index");
        }
        for (float x : q.data)
            if (!std::isfinite(x))
                throw std::invalid_argument("nonfinite query");
        hnswlib::L2Space space(q.width);
        hnswlib::MergeHierarchicalNSW<float> h(&space, file.string(), false);
        if (entry != UINT32_MAX)
            h.enterpoint_node_ = h.label_lookup_.at(entry);
        std::vector<U> order(count);
        std::iota(order.begin(), order.end(), 0u);
        std::mt19937 rng(20261111);
        std::shuffle(order.begin(), order.end(), rng);
        std::cout << std::setprecision(12);
        for (U ef : efs) {
            h.setEf(ef);
            for (U j = 0; j < std::min(96u, count); ++j)
                h.searchKnn(q.data.data() + size_t(order[j]) * q.width, 10);
            std::vector<std::array<U, 10>> ids(count);
#ifdef GGM_QUERY_COUNTERS
            std::vector<Work> work(count);
#endif
            auto start = ggm::now();
            for (U i : order) {
#ifdef GGM_QUERY_COUNTERS
                current = Work{};
#endif
                auto ans = h.searchKnn(q.data.data() + size_t(i) * q.width, 10);
                if (ans.size() != 10)
                    throw std::runtime_error("fewer than 10 reachable results");
                for (auto &v : ids[i]) {
                    v = ans.top().second;
                    ans.pop();
                }
#ifdef GGM_QUERY_COUNTERS
                work[i] = current;
#endif
            }
            double sec = ggm::now() - start;
            uint64_t hits = 0, digest = 1469598103934665603ULL;
            for (U i : order) {
                auto truth = gt.data.data() + size_t(i) * gt.width;
                U row_hits = 0;
                uint64_t row_hash = 1469598103934665603ULL;
                for (U j = 0; j < 10; ++j) {
                    U v = ids[i][j];
                    if (truth[j] >= h.cur_element_count ||
                        std::find(truth, truth + j, truth[j]) != truth + j ||
                        v >= h.cur_element_count ||
                        std::find(ids[i].begin(), ids[i].begin() + j, v) != ids[i].begin() + j)
                        throw std::runtime_error("invalid ground truth or answer IDs");
                    row_hits += std::find(truth, truth + 10, v) != truth + 10;
                    digest = (digest ^ v) * 1099511628211ULL;
                    row_hash = (row_hash ^ v) * 1099511628211ULL;
                }
                hits += row_hits;
#ifdef GGM_QUERY_COUNTERS
                std::cout << "W," << ef << ',' << i << ',' << row_hits << ',' << row_hash << ','
                          << work[i].distances << ',' << work[i].expanded << ',' << work[i].scanned
                          << '\n';
#endif
            }
            std::cout << "Q," << ef << ',' << count << ',' << hits << ',' << sec << ',' << digest
                      << '\n';
        }
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
