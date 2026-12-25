#pragma once
#include "../adapters/hnsw_adapter.hpp"
#include "mos_plan.hpp"

namespace hm {
using Neighbor = std::pair<float, hnswlib::tableint>;
using Heap = std::priority_queue<Neighbor, std::vector<Neighbor>, Hnsw::CompareByFirst>;

// Combine the current result row with all nominations. Exactly as in the author kernel,
// only an overflowing row goes through the diversity heuristic.
inline void prune_row(Hnsw &out, unsigned id, Heap &candidates) {
    auto *row = out.get_linklist0(id);
    auto *distances = out.get_dist0(id);
    for (unsigned i = 0; i < out.getListCount(row); ++i)
        candidates.emplace(distances[i], row[i + 1]);
    out.getNeighborsByHeuristic2(candidates, out.maxM0_, false, -1, 1.05f);
    out.setListCount(row, candidates.size());
    for (unsigned j = 0; !candidates.empty(); ++j) {
        distances[j] = candidates.top().first;
        row[j + 1] = candidates.top().second;
        candidates.pop();
    }
}

inline void prepend(Hnsw &out, unsigned id, const std::vector<Neighbor> &found) {
    auto *row = out.get_linklist0(id);
    auto *dist = out.get_dist0(id);
    const unsigned n = out.getListCount(row);
    std::move_backward(row + 1, row + 1 + n, row + 1 + n + found.size());
    std::move_backward(dist, dist + n, dist + n + found.size());
    for (size_t i = 0; i < found.size(); ++i) {
        row[i + 1] = found[i].second;
        dist[i] = found[i].first;
    }
    out.setListCount(row, n + found.size());
}

// Each unordered owner pair occurs once in an official plan. New neighbors belong
// to the opposite owner, so they cannot already be present from an earlier operation.
inline void mos_edge(Hnsw &out, Hnsw &source, Hnsw &target, unsigned from, unsigned to,
                     unsigned lambda) {
    const unsigned ns = source.cur_element_count, nt = target.cur_element_count;
    std::vector<std::vector<Neighbor>> incoming(nt);
    std::vector<std::mutex> locks(nt);
#pragma omp parallel for schedule(dynamic, 64)
    for (unsigned i = 0; i < ns; ++i) {
        unsigned entry = UINT32_MAX;
        Heap candidates;
        target.search2Layer(source.getDataByInternalId(i), entry, 0, 0, lambda, &candidates, to);
        auto *row = out.get_linklist0(from + i);
        auto *distances = out.get_dist0(from + i);
        const auto old_count = out.getListCount(row);
        const auto count = candidates.size();
        const bool overflow = old_count + count > out.maxM0_;
        Heap for_prune;
        if (overflow) {
            for_prune = candidates;
        } else {
            std::move_backward(row + 1, row + 1 + old_count, row + 1 + old_count + count);
            std::move_backward(distances, distances + old_count, distances + old_count + count);
        }
        for (size_t j = 0; !candidates.empty(); ++j) {
            const auto [distance, neighbor] = candidates.top();
            candidates.pop();
            if (!overflow) {
                row[1 + j] = neighbor;
                distances[j] = distance;
            }
            const unsigned local = neighbor - to;
            std::lock_guard<std::mutex> guard(locks[local]);
            incoming[local].emplace_back(distance, from + i);
        }
        if (overflow)
            prune_row(out, from + i, for_prune);
        else
            out.setListCount(row, old_count + count);
    }
#pragma omp parallel for schedule(static)
    for (unsigned i = 0; i < nt; ++i) {
        const auto &votes = incoming[i];
        if (votes.empty())
            continue;
        if (out.getListCount(out.get_linklist0(to + i)) + votes.size() > out.maxM0_) {
            Heap candidates;
            for (const auto &v : votes)
                candidates.push(v);
            prune_row(out, to + i, candidates);
        } else {
            prepend(out, to + i, votes);
        }
    }
}
} // namespace hm
