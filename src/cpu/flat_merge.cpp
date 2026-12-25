#include "flat_internal.hpp"
#include "../connectivity.hpp"
#include "../internal.hpp"
#include <parlay/primitives.h>
#include <cblas.h>
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <optional>
#include <stdexcept>
#include <utility>

namespace ggm::flat {
using Id = unsigned;
using Scored = std::pair<float, Id>;

Config::Config(Kind k)
    : kind(k), degree(k == Kind::nsg ? 32 : 64), candidate_limit(k == Kind::nsg ? 300 : 750) {}

void prune(std::vector<Id> &ids, Id source, const float *vectors, Id dim, const Config &cfg,
           bool reverse_overflow) {
    auto vec = [&](Id u) { return vectors + size_t(u) * dim; };
    std::sort(ids.begin(), ids.end());
    ids.erase(std::unique(ids.begin(), ids.end()), ids.end());
    thread_local std::vector<Scored> pool;
    pool.clear();
    for (Id v : ids)
        if (v != source)
            pool.emplace_back(squared_l2(vec(source), vec(v), dim), v);
    std::sort(pool.begin(), pool.end());
    bool limit_pool =
        cfg.kind == Kind::nsg ? !reverse_overflow : cfg.vamana_rule == VamanaRule::diskann;
    if (limit_pool && pool.size() > cfg.candidate_limit)
        pool.resize(cfg.candidate_limit);
    ids.clear();
    if (cfg.kind == Kind::nsg || cfg.vamana_rule == VamanaRule::paper) {
        double alpha_sq = double(cfg.alpha) * cfg.alpha;
        for (const auto &[distance, v] : pool) {
            bool occluded = std::any_of(ids.begin(), ids.end(), [&](Id u) {
                float between = squared_l2(vec(u), vec(v), dim);
                return cfg.kind == Kind::nsg ? between < distance : alpha_sq * between <= distance;
            });
            if (!occluded)
                ids.push_back(v);
            if (ids.size() == cfg.degree)
                break;
        }
        return;
    }
    // DiskANN C++ occlude_list for unfiltered L2, without degree saturation.
    // Later passes relax the distance ratio in increments of 1.2.
    thread_local std::vector<float> factor;
    factor.assign(pool.size(), 0);
    for (float alpha = 1.f; alpha <= cfg.alpha && ids.size() < cfg.degree; alpha *= 1.2f) {
        for (size_t i = 0; i < pool.size() && ids.size() < cfg.degree; ++i) {
            if (factor[i] > alpha)
                continue;
            Id u = pool[i].second;
            ids.push_back(u);
            factor[i] = std::numeric_limits<float>::infinity();
            for (size_t j = i + 1; j < pool.size(); ++j) {
                if (factor[j] > cfg.alpha)
                    continue;
                auto [distance, v] = pool[j];
                float between = squared_l2(vec(u), vec(v), dim);
                factor[j] = between == 0 ? std::numeric_limits<float>::infinity()
                                         : std::max(factor[j], distance / between);
            }
        }
    }
}

Id centroid_entry(const float *vectors, Id n, Id dim) {
    constexpr size_t block_size = 1024;
    const size_t blocks = (size_t(n) + block_size - 1) / block_size;
    std::vector<double> sums(blocks * dim);
    parlay::parallel_for(
        0, blocks,
        [&](size_t block) {
            double *sum = sums.data() + block * dim;
            for (size_t i = block * block_size; i < std::min<size_t>(n, (block + 1) * block_size);
                 ++i)
                for (Id j = 0; j < dim; ++j)
                    sum[j] += vectors[i * dim + j];
        },
        1);
    std::vector<float> center(dim);
    for (Id j = 0; j < dim; ++j) {
        double sum = 0;
        for (size_t b = 0; b < blocks; ++b)
            sum += sums[b * dim + j];
        center[j] = static_cast<float>(sum / n);
    }
    std::vector<Scored> best(blocks, {std::numeric_limits<float>::infinity(), UINT32_MAX});
    parlay::parallel_for(
        0, blocks,
        [&](size_t b) {
            for (size_t i = b * block_size; i < std::min<size_t>(n, (b + 1) * block_size); ++i)
                best[b] =
                    std::min(best[b], Scored{squared_l2(center.data(), vectors + i * dim, dim),
                                             static_cast<Id>(i)});
        },
        1);
    return std::min_element(best.begin(), best.end())->second;
}

namespace {
void reverse_edges(Rows &rows, const Graph &active, Id ao, const Graph &target, Id bo,
                   const float *vectors, Id dim, const Config &cfg) {
    // Publish only forward nominations from the active shard. Prefix sums give
    // each receiver a disjoint incoming range; each final row has one writer.
    std::vector<size_t> start(rows.size() + 1);
    parlay::parallel_for(
        0, active.size(),
        [&](size_t q) {
            for (Id v : rows[ao + q])
                __atomic_fetch_add(&start[v], size_t(1), __ATOMIC_RELAXED);
        },
        128);
    parlay::scan_inplace(start);
    std::vector<Id> incoming(start.back());
    auto cursor = start;
    parlay::parallel_for(
        0, active.size(),
        [&](size_t q) {
            for (Id v : rows[ao + q]) {
                size_t pos = __atomic_fetch_add(&cursor[v], size_t(1), __ATOMIC_RELAXED);
                incoming[pos] = ao + q;
            }
        },
        128);
    parlay::parallel_for(
        0, rows.size(),
        [&](size_t u) {
            auto &row = rows[u];
            if (u >= bo && u - bo < target.size()) {
                auto base = target.row(u - bo);
                row.reserve(*base + start[u + 1] - start[u]);
                for (Id i = 1; i <= *base; ++i)
                    row.push_back(bo + base[i]);
            }
            auto begin = incoming.begin() + start[u], end = incoming.begin() + start[u + 1];
            std::sort(begin, end);
            auto original = row.size();
            for (auto it = begin; it != end; ++it)
                if (std::find(row.begin(), row.begin() + original, *it) == row.begin() + original)
                    row.push_back(*it);
            if (row.size() > cfg.degree)
                prune(row, u, vectors, dim, cfg, true);
        },
        32);
}
} // namespace

void connect(Rows &rows, Id entry, Id cap, const float *vectors, Id dim, Stats &stats) {
    auto neighbors=[&](Id u) { return std::make_pair(rows[u].data(),unsigned(rows[u].size())); };
    auto store=[&](Id u,Id slot,Id v) {
        if (slot==rows[u].size()) rows[u].push_back(v);
        else rows[u][slot]=v;
    };
    auto distance=[&](Id u,Id v) {
        return squared_l2(vectors+size_t(u)*dim,vectors+size_t(v)*dim,dim);
    };
    connect_from_entry(rows.size(),entry,cap,neighbors,store,distance,stats);
}

Result merge(const Graph &first, const Graph &second, const std::vector<float> &vectors, Id dim,
             const Config &cfg) {
    const uint64_t count = uint64_t(first.size()) + second.size();
    const auto &p = cfg.pipeline;
    if (!valid(p.source_sharing)) throw std::invalid_argument("invalid flat source selection");
    if (!first.size() || !second.size() || count > INT32_MAX || !dim || dim > 1024 ||
        vectors.size() != count * dim || !cfg.degree || !cfg.candidate_limit ||
        !std::isfinite(cfg.alpha) || cfg.alpha < 1 || (p.leaf_size != 128 && p.leaf_size != 256) ||
        p.trees < 1 || p.trees > 32 || p.rounds < 0 || p.rounds > 32 || p.source_neighbors < 0 ||
        p.source_neighbors > 8 || p.target_expansions < 0 || p.target_expansions > 2 ||
        p.threads < 1 || p.threads > 1024)
        throw std::invalid_argument("invalid two-shard flat merge configuration or vectors");
    auto t = now();
    if (setenv("PARLAY_NUM_THREADS", std::to_string(p.threads).c_str(), 1) != 0)
        throw std::runtime_error("could not set Parlay worker count");
    openblas_set_num_threads(1);
    if (parlay::num_workers() != size_t(p.threads))
        throw std::invalid_argument("Parlay worker count is fixed at process initialization");
    // Bound L2 and projection intermediates for this FP32 pipeline.
    float limit = std::sqrt(std::numeric_limits<float>::max() / (8. * dim));
    if (std::any_of(vectors.begin(), vectors.end(),
                    [&](float x) { return !(std::abs(x) <= limit); }))
        throw std::invalid_argument("nonfinite or out-of-range FP32 coordinate");
    Result out;
    auto &stats = out.stats;
    bool swapped = second.size() < first.size();
    stats.pipeline.active_shard = swapped;
    std::optional<Graph> clean_a, clean_b;
    auto clean = [](const Graph &graph, std::optional<Graph> &storage) -> const Graph & {
        if (!graph.self_edges() && !graph.duplicate_edges())
            return graph;
        storage.emplace(graph.without_redundant_edges());
        return *storage;
    };
    const Graph &active = clean(swapped ? second : first, clean_a);
    const Graph &target = clean(swapped ? first : second, clean_b);
    Id ao = swapped ? first.size() : 0, bo = swapped ? 0 : first.size();
    Rows rows(count);
    double init_end = now();
    stats.pipeline.initialize_seconds = init_end - t;
    discover(active, ao, target, bo, vectors.data(), dim, cfg, rows, stats);
    auto mark = now();
    reverse_edges(rows, active, ao, target, bo, vectors.data(), dim, cfg);
    stats.reverse_seconds = now() - mark;
    mark = now();
    Id entry = centroid_entry(vectors.data(), count, dim);
    stats.entry_seconds = now() - mark;
    mark = now();
    connect(rows, entry, cfg.degree, vectors.data(), dim, stats);
    stats.reachability_seconds = now() - mark;
    mark = now();
    out.graph = Graph::from_rows(entry, rows);
    stats.pipeline.output_edges = out.graph.edges();
    Rows().swap(rows);
    clean_a.reset();
    clean_b.reset();
    stats.pipeline.materialize_seconds = now() - mark;
    stats.pipeline.core_seconds = now() - t;
    stats.pipeline.stage3_seconds = stats.pipeline.core_seconds -
                                    stats.pipeline.initialize_seconds -
                                    stats.pipeline.stage1_seconds - stats.pipeline.stage2_seconds;
    return out;
}
} // namespace ggm::flat
