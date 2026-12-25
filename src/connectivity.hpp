#pragma once
#include "internal.hpp"
#include <algorithm>
#include <cstdint>
#include <utility>
#include <vector>
namespace ggm {
// Audit-only view supports shard-local and global adjacency without copying the graph.
template <class Visit>
std::pair<unsigned, unsigned> inspect_stages(unsigned n, unsigned entry, Visit visit) {
    std::vector<unsigned char> seen(n), incoming(n);
    std::vector<unsigned> queue{entry};
    seen[entry] = 1;
    for (unsigned u = 0; u < n; ++u)
        visit(u, [&](unsigned v) { incoming[v] = 1; });
    for (size_t i = 0; i < queue.size(); ++i)
        visit(queue[i], [&](unsigned v) {
            if (!seen[v]) {
                seen[v] = 1;
                queue.push_back(v);
            }
        });
    return {unsigned(queue.size()), unsigned(std::count(incoming.begin(), incoming.end(), 0))};
}
// Protect the entry's directed spanning tree when attaching a previously unreachable component.
// Neighbors returns (IDs, degree). Store may replace one non-tree edge, or append at degree.
template <class Neighbors, class Store, class Distance, class Stats>
void connect_from_entry(unsigned n, unsigned entry, unsigned cap, Neighbors neighbors, Store store,
                        Distance distance, Stats &stats) {
    std::vector<unsigned> parent(n, UINT32_MAX), queue;
    queue.reserve(n);
    queue.push_back(entry);
    parent[entry] = entry;
    size_t head = 0;
    auto flood = [&] {
        while (head < queue.size()) {
            unsigned u = queue[head++];
            auto [ids, degree] = neighbors(u);
            for (unsigned j = 0; j < degree; ++j) {
                unsigned v = ids[j];
                if (parent[v] == UINT32_MAX) {
                    parent[v] = u;
                    queue.push_back(v);
                }
            }
        }
    };
    flood();
    stats.reachable_before = queue.size();
    if (queue.size() == n)
        return;
    std::vector<unsigned> children(n);
    for (size_t i = 1; i < queue.size(); ++i)
        ++children[parent[queue[i]]];
    size_t available = 0;
    for (unsigned v = 0; queue.size() < n; ++v) {
        if (parent[v] != UINT32_MAX)
            continue;
        while (children[queue[available]] == cap)
            ++available;
        unsigned source = queue[available];
        auto key = [&](unsigned u) {
            return std::make_pair(neighbors(u).second >= cap, std::make_pair(distance(u, v), u));
        };
        auto best = key(source);
        auto [ids, count] = neighbors(v);
        for (unsigned j = 0; j < count; ++j) {
            unsigned u = ids[j];
            if (parent[u] == UINT32_MAX || children[u] == cap)
                continue;
            auto candidate = key(u);
            if (candidate < best) {
                best = candidate;
                source = u;
            }
        }
        auto [row, degree] = neighbors(source);
        unsigned slot = degree;
        if (degree == cap) {
            float farthest = -1;
            for (unsigned j = 0; j < degree; ++j)
                if (parent[row[j]] != source) {
                    float d = distance(source, row[j]);
                    if (d > farthest) {
                        farthest = d;
                        slot = j;
                    }
                }
            if (slot == degree)
                throw std::logic_error("bounded reachability repair found no non-tree edge");
            ++stats.replaced_edges;
        }
        store(source, slot, v);
        ++stats.repair_edges;
        ++children[source];
        parent[v] = source;
        size_t previous = queue.size();
        queue.push_back(v);
        flood();
        for (size_t i = previous + 1; i < queue.size(); ++i)
            ++children[parent[queue[i]]];
    }
}

// Native variable-width rows usually have spare slots. Certify the entry in parallel;
// appending to a reachable row preserves every existing path. Full donors use the protected tree.
template <class Neighbors, class Store, class Distance, class Stats>
void connect_native_rows(unsigned n, unsigned entry, unsigned cap, unsigned threads, Neighbors row,
                         Store store, Distance distance, Stats &stats) {
    std::vector<unsigned char> seen(n, 0);
    std::vector<unsigned> queue(n);
    seen[entry] = 1;
    queue[0] = entry;
    unsigned tail = 1, head = 0;
    auto flood = [&] {
        while (head < tail) {
            const unsigned lo = head, hi = tail;
            head = hi;
            if (threads == 1 || hi - lo < 2048) {
                for (unsigned i = lo; i < hi; ++i) {
                    auto [ids, k] = row(queue[i]);
                    for (unsigned j = 0; j < k; ++j)
                        if (!seen[ids[j]]) {
                            seen[ids[j]] = 1;
                            queue[tail++] = ids[j];
                        }
                }
                continue;
            }
#pragma omp parallel num_threads(threads)
            {
                unsigned local[128], used = 0;
                auto flush = [&] {
                    if (!used)
                        return;
                    unsigned first = __atomic_fetch_add(&tail, used, __ATOMIC_RELAXED);
                    std::copy_n(local, used, queue.data() + first);
                    used = 0;
                };
#pragma omp for schedule(static)
                for (unsigned i = lo; i < hi; ++i) {
                    auto [ids, k] = row(queue[i]);
                    for (unsigned j = 0; j < k; ++j) {
                        unsigned v = ids[j];
                        if (!__atomic_load_n(&seen[v], __ATOMIC_RELAXED) &&
                            !__atomic_exchange_n(&seen[v], 1, __ATOMIC_RELAXED)) {
                            local[used++] = v;
                            if (used == 128)
                                flush();
                        }
                    }
                }
                flush();
            }
        }
    };
    flood();
    const unsigned originally_reached = tail;
    stats.reachable_before = tail;
    unsigned spare = 0;
    for (unsigned v = 0; tail < n; ++v) {
        if (seen[v])
            continue;
        unsigned donor = n;
        float best = 0;
        auto [ids, k] = row(v);
        for (unsigned j = 0; j < k; ++j) {
            unsigned u = ids[j];
            if (!seen[u] || row(u).second >= cap)
                continue;
            float d = distance(u, v);
            if (donor == n || d < best || (d == best && u < donor)) {
                donor = u;
                best = d;
            }
        }
        if (donor == n) {
            while (spare < n && (!seen[spare] || row(spare).second >= cap))
                ++spare;
            if (spare == n) {
                std::vector<unsigned>().swap(queue);
                std::vector<unsigned char>().swap(seen);
                connect_from_entry(n, entry, cap, row, store, distance, stats);
                stats.reachable_before = originally_reached;
                return;
            }
            donor = spare;
        }
        store(donor, row(donor).second, v);
        ++stats.repair_edges;
        seen[v] = 1;
        queue[tail++] = v;
        flood();
    }
}

// The exclusive two-shard CLI stores global IDs in two separate native row buffers.
template <class Stats>
void connect_native(Index &index, OutputShards *shards, Stats &stats, unsigned threads,
                    unsigned *zero = nullptr, unsigned cap = 64) {
    const double start = now();
    auto row = [&](unsigned u) -> unsigned * {
        if (!shards)
            return IndexBuilder::mutable_row(index, u);
        if (u < shards->first.size())
            return IndexBuilder::mutable_row(shards->first, u);
        return IndexBuilder::mutable_row(shards->second, u - shards->first.size());
    };
    auto neighbors = [&](unsigned u) {
        auto r = row(u);
        return std::make_pair(r + 1, r[0]);
    };
    auto store = [&](unsigned u, unsigned slot, unsigned v) {
        auto r = row(u);
        if (slot == r[0])
            ++r[0];
        r[1 + slot] = v;
    };
    auto distance = [&](unsigned u, unsigned v) {
        auto x = reinterpret_cast<const float *>(row(u) + 65);
        auto y = reinterpret_cast<const float *>(row(v) + 65);
        float d = 0;
        for (unsigned i = 0; i < index.dimension(); ++i) {
            float dx = x[i] - y[i];
            d += dx * dx;
        }
        return d;
    };
    if (zero) {
        std::vector<unsigned char> incoming(index.size());
        for (unsigned u = 0; u < index.size(); ++u) {
            auto [ids, k] = neighbors(u);
            for (unsigned j = 0; j < k; ++j)
                incoming[ids[j]] = 1;
        }
        *zero = std::count(incoming.begin(), incoming.end(), 0);
    }
    connect_native_rows(index.size(), index.entry(), cap, threads, neighbors, store, distance,
                        stats);
    stats.connectivity_seconds = now() - start;
}
} // namespace ggm
