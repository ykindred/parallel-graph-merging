#include "../src/internal.hpp"
#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <atomic>
#include <omp.h>
#include <random>
struct Work {
    uint64_t distances = 0, expanded = 0, scanned = 0;
};
#ifdef GGM_QUERY_COUNTERS
static thread_local Work current;
#define GGM_QUERY_COUNT(field) (++current.field)
#endif
#include "hnswlib.h"

#include "vecs.hpp"
int main(int argc, char **argv) {
    try {
        if (argc < 4)
            throw std::invalid_argument("usage: ggm_query INDEX.native PANEL [--entry ID | "
                                        "--level0-entry ID] [--full] [--formal] [--limit N] [--threads T] EF [EF ...]");
        auto file = std::filesystem::path(argv[1]), panel = std::filesystem::path(argv[2]);
        auto q = read_matrix<float>(panel / "queries.fvecs");
        auto gt = read_matrix<U>(panel / "truth.ivecs");
        U count = q.rows, entry = UINT32_MAX, workers = 1;
        bool full = false, formal = false;
        std::vector<U> efs;
        for (int i = 3; i < argc; ++i) {
            std::string o = argv[i];
            if (o == "--full") { full = true; continue; }
            if (o == "--formal") { formal = true; continue; }
            if ((o == "--entry" || o == "--level0-entry" || o == "--limit" || o == "--threads") && i + 1 < argc) {
                auto value = parse(argv[++i]);
                if (o == "--threads") {
                    workers = value;
                } else if (o == "--limit") {
                    count = value;
                } else {
                    if (entry != UINT32_MAX || value == UINT32_MAX)
                        throw std::invalid_argument("invalid or repeated entry override");
                    entry = value;
                }
            } else
                efs.push_back(parse(argv[i]));
        }
        if ((full && entry != UINT32_MAX) || !workers || workers > INT32_MAX || efs.empty() || !count || count > q.rows || gt.rows != q.rows || gt.width < 10 ||
            std::any_of(efs.begin(), efs.end(), [](U e) { return e < 10; }))
            throw std::invalid_argument("invalid query configuration");
        // Validate offsets, vector dimension, labels and adjacency before handing the file to
        // hnswlib.
        {
            auto meta = ggm::IndexReader::load(file, true);
            if (meta.dimension() != q.width || meta.size() < 10)
                throw std::invalid_argument("invalid query dimension or index size");
            if (entry == UINT32_MAX)
                entry = full || meta.max_level() == 0 ? meta.entry() : (meta.size() > 7 ? 7 : 0);
            if (entry >= meta.size())
                throw std::invalid_argument("entry label exceeds index size");
        }
        for (float x : q.data)
            if (!std::isfinite(x))
                throw std::invalid_argument("nonfinite query");
        hnswlib::L2Space space(q.width);
        hnswlib::MergeHierarchicalNSW<float> h(&space, file.string(), false);
        if (!full) h.maxlevel_ = 0;
        h.enterpoint_node_ = h.label_lookup_.at(entry);
        auto squared_distance = [&](U qi, U label) {
            const float *x = reinterpret_cast<const float *>(h.getDataByInternalId(h.label_lookup_.at(label)));
            const float *y = q.data.data() + size_t(qi) * q.width;
            double total = 0;
            for (U d = 0; d < q.width; ++d) {
                const double difference = double(x[d]) - y[d];
                total += difference * difference;
            }
            return total;
        };
        std::vector<double> radius(count, 0);
        for (U i = 0; i < count; ++i) {
            const U *truth = gt.data.data() + size_t(i) * gt.width;
            for (U j = 0; j < 10; ++j) {
                if (truth[j] >= h.cur_element_count ||
                    std::find(truth, truth + j, truth[j]) != truth + j)
                    throw std::runtime_error("invalid ground truth IDs");
                radius[i] = std::max(radius[i], squared_distance(i, truth[j]));
            }
        }
        std::vector<U> order(count);
        std::iota(order.begin(), order.end(), 0u);
        std::mt19937 rng(20261111);
        std::shuffle(order.begin(), order.end(), rng);
        std::cout << std::setprecision(12);
        omp_set_dynamic(0);
        for (U ef : efs) {
            h.setEf(ef);
            const U warm = std::min(96u, count);
#pragma omp parallel for schedule(static) num_threads(workers) if(workers > 1)
            for (U j = 0; j < warm; ++j)
                h.searchKnn(q.data.data() + size_t(order[j]) * q.width, 10);
            std::vector<std::array<U, 10>> ids(count);
#ifdef GGM_QUERY_COUNTERS
            std::vector<Work> work(count);
#endif
            std::atomic<bool> incomplete{false};
            auto start = ggm::now();
#pragma omp parallel for schedule(static) num_threads(workers) if(workers > 1)
            for (U j = 0; j < count; ++j) {
                const U i = order[j];
#ifdef GGM_QUERY_COUNTERS
                current = Work{};
#endif
                auto ans = h.searchKnn(q.data.data() + size_t(i) * q.width, 10);
                if (ans.size() != 10) {
                    incomplete.store(true, std::memory_order_relaxed);
                    continue;
                }
                for (auto &v : ids[i]) {
                    v = ans.top().second;
                    ans.pop();
                }
#ifdef GGM_QUERY_COUNTERS
                work[i] = current;
#endif
            }
            double sec = ggm::now() - start;
            if (incomplete.load()) throw std::runtime_error("fewer than 10 reachable results");
            uint64_t hits = 0, id_hits = 0, digest = 1469598103934665603ULL;
            for (U i : order) {
                U row_hits = 0;
                uint64_t row_hash = 1469598103934665603ULL;
                for (U j = 0; j < 10; ++j) {
                    U v = ids[i][j];
                    if (v >= h.cur_element_count ||
                        std::find(ids[i].begin(), ids[i].begin() + j, v) != ids[i].begin() + j)
                        throw std::runtime_error("invalid ground truth or answer IDs");
                    const U *truth = gt.data.data() + size_t(i) * gt.width;
                    id_hits += std::find(truth, truth + 10, v) != truth + 10;
                    row_hits += squared_distance(i, v) <= radius[i];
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
            std::cout << "Q," << ef << ',' << count << ',' << hits << ',' << sec << ',' << digest;
            if (formal) std::cout << ',' << id_hits;
            std::cout << '\n';
        }
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
