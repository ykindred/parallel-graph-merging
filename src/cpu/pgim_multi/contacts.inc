// Every provisional cell is nonempty after bound_cells(). Resident IDs are
// sorted by the stable scatter, so recomputing the means is deterministic.
Centers cell_means(Coordinates x, const Grouped &cells) {
    const Id count = cells.start.size() - 1;
    Centers centers(x.dim, count);
    batches(count, 16, [&](Id lo, Id hi) {
        for (Id c = lo; c < hi; ++c) {
            auto *sum = centers.vectors.data() + size_t(c) * x.dim;
            for (Id i = cells.start[c]; i < cells.start[c + 1]; ++i) {
                const float *v = x[cells.members[i]];
#pragma omp simd
                for (Id d = 0; d < x.dim; ++d)
                    sum[d] += v[d];
            }
            const Id n = cells.start[c + 1] - cells.start[c];
            for (Id d = 0; d < x.dim; ++d)
                sum[d] /= n;
            centers.norms[c] = norm(sum, x.dim);
        }
    });
    return centers;
}

inline float center_distance(const float *u, const Centers &centers, Id c) {
    const float *v = centers.vectors.data() + size_t(c) * centers.dim;
    COUNT_L2();
    return centers.dim == 96 ? squared<96>(u, v, centers.dim) : squared<0>(u, v, centers.dim);
}

template <class Fn>
inline void follow(const Graph &graph, const std::vector<Id> &home, Id u, Id cap, Fn fn) {
    const Id *e = graph.row(u);
    const Id size = std::min(cap, e[0]);
    for (Id j = 0; j < size; ++j)
        fn(home[e[e[0] - j]]);
}

// Geometry controls use exact center rankings computed in bounded batches.
// All operations, including this lookup table, are inside the build timer.
std::vector<Id> nearest_centers(const Centers &c, Id k) {
    std::vector<Id> out(size_t(c.count) * k);
    if (!k)
        return out;
    batches(c.count, 32, [&](Id lo, Id hi) {
        thread_local std::vector<float> scores;
        thread_local std::vector<Hit> row;
        row.resize(c.count);
        scores.resize(size_t(hi - lo) * c.count);
        dot_scores(c.vectors.data() + size_t(lo) * c.dim, hi - lo, c.dim, c.vectors.data(), c.count,
                   c.dim, scores.data());
        for (Id a = lo; a < hi; ++a) {
            const float *v = scores.data() + size_t(a - lo) * c.count;
            for (Id b = 0; b < c.count; ++b)
                row[b] = a == b ? empty_hit : Hit{v[b] + c.norms[b], b};
            std::nth_element(row.begin(), row.begin() + k, row.end(), nearer);
            for (Id j = 0; j < k; ++j)
                out[size_t(a) * k + j] = row[j].id;
        }
    });
    return out;
}

// Evaluate only the old home and homes reached via a native edge. All
// vertices read the same assignment; no vertex acquires two memberships.
Grouped reassign(const Graph &graph, Coordinates x, const Grouped &cells,
                 const std::vector<Id> &home, const Options &o) {
    auto centers = cell_means(x, cells);
    const Id k = o.near_move ? std::min(o.move, centers.count - 1) : 0;
    const auto peers = nearest_centers(centers, k);
    std::vector<Id> next(home.size());
    batches(home.size(), 128, [&](Id lo, Id hi) {
        for (Id u = lo; u < hi; ++u) {
            const float *q = x[u];
            Hit best{center_distance(q, centers, home[u]), home[u]};
            auto consider = [&](Id c) {
                if (c == best.id)
                    return;
                const Hit cand{center_distance(q, centers, c), c};
                if (cand.distance < best.distance || (best.id != home[u] && nearer(cand, best)))
                    best = cand;
            };
            if (o.near_move) {
                for (Id j = 0; j < k; ++j)
                    consider(peers[size_t(home[u]) * k + j]);
            } else
                follow(graph, home, u, o.move, consider);
            next[u] = best.id;
        }
    });
    return group_rows(next.size(), centers.count, [&](Id u) { return next[u]; });
}

// The graph supplies the short list. Each resident ranks the proposed cells
// with its own coordinates, then considers extra contacts of itself and its seeds.
Table destinations(const Graph &graph, Coordinates x, const Grouped &cells,
                   const std::vector<Id> &home, const Table &seeds, const Options &o) {
    auto centers = cell_means(x, cells);
    const Id width = o.near_pool ? std::min(o.pool, centers.count - 1) : 0;
    const auto nearby = nearest_centers(centers, width);
    Table requests(home.size(), o.ports);
#ifdef GGM_MULTI_ABLATION
    if (o.selection == 1) {
        // Floyd's sampling without replacement, over all IDs except the home.
        batches(home.size(), 128, [&](Id lo, Id hi) {
            const Id n = centers.count - 1, k = std::min(n, o.ports);
            for (Id u = lo; u < hi; ++u) {
                std::minstd_rand rng(o.seed + u);
                auto *dst = requests.row(u);
                Id used = 0;
                for (Id j = n - k; j < n; ++j) {
                    const Id id = std::uniform_int_distribution<Id>(0, j)(rng);
                    dst[used] = std::find(dst, dst + used, id) == dst + used ? id : j;
                    ++used;
                }
                for (Id i = 0; i < k; ++i)
                    dst[i] += dst[i] >= home[u];
                requests.size[u] = k;
            }
        });
        return requests;
    }
    if (o.selection == 2) {
        batches(home.size(), 64, [&](Id lo, Id hi) {
            thread_local std::vector<float> q, scores;
            q.resize(size_t(hi - lo) * x.dim);
            scores.resize(size_t(hi - lo) * centers.count);
            for (Id u = lo; u < hi; ++u)
                std::copy_n(x[u], x.dim, q.data() + size_t(u - lo) * x.dim);
            dot_scores(q.data(), hi - lo, x.dim, centers.vectors.data(), centers.count, x.dim,
                       scores.data());
            for (Id u = lo; u < hi; ++u) {
                Hit best[32];
                std::fill_n(best, o.ports, empty_hit);
                select_hits<false>(scores.data() + size_t(u - lo) * centers.count,
                                   centers.norms.data(), centers.count, best, o.ports, nullptr, 0,
                                   home[u]);
                Id k = 0;
                while (k < o.ports && best[k].id != missing) {
                    requests.row(u)[k] = best[k].id;
                    ++k;
                }
                requests.size[u] = k;
            }
        });
        return requests;
    }
#endif
    // Every source has one home, so the source ID is a unique stamp for this pass.
    // Initialize once per worker instead of clearing all leaf IDs at every home.
    std::vector<std::vector<Id>> stamps(parlay::num_workers());
    parlay::parallel_for(
        0, centers.count,
        [&](size_t cell) {
            const auto *ids = cells.members.data() + cells.start[cell];
            const Id n = cells.start[cell + 1] - cells.start[cell];
            thread_local std::vector<Id> count, panel;
            auto &stamp = stamps[parlay::worker_id()];
            if (count.size() != centers.count)
                count.assign(centers.count, 0);
            if (stamp.empty())
                stamp.assign(centers.count, missing);
            panel.clear();
            if (o.near_pool)
                panel.assign(nearby.begin() + cell * width, nearby.begin() + (cell + 1) * width);
            else if (o.share)
                for (Id j = 0; j < n; ++j)
                    follow(graph, home, ids[j], o.fanout, [&](Id c) {
                        if (c != cell && count[c]++ == 0)
                            panel.push_back(c);
                    });
            auto order = [&](Id a, Id b) {
                return count[a] == count[b] ? a < b : count[a] > count[b];
            };
            const Id k = std::min<size_t>(o.pool, panel.size());
            if (k < panel.size())
                std::nth_element(panel.begin(), panel.begin() + k, panel.end(), order);
            for (Id c : panel)
                count[c] = 0;
            thread_local std::vector<float> q, targets, norms, scores;
            targets.resize(size_t(k) * x.dim);
            norms.resize(k);
            for (Id j = 0; j < k; ++j) {
                const Id c = panel[j];
                count[c] = 1;
                std::copy_n(centers.vectors.data() + size_t(c) * x.dim, x.dim,
                            targets.data() + size_t(j) * x.dim);
                norms[j] = centers.norms[c];
            }
            for (Id start = 0; start < n; start += 64) {
                const Id rows = std::min(n - start, 64u);
                q.resize(size_t(rows) * x.dim);
                scores.resize(size_t(rows) * k);
                for (Id j = 0; j < rows; ++j)
                    std::copy_n(x[ids[start + j]], x.dim, q.data() + size_t(j) * x.dim);
                if (k)
                    dot_scores(q.data(), rows, x.dim, targets.data(), k, x.dim, scores.data());
                for (Id j = 0; j < rows; ++j) {
                    const Id u = ids[start + j];
                    Hit best[32];
                    std::fill_n(best, o.ports, empty_hit);
                    if (k)
                        select_hits<true>(scores.data() + size_t(j) * k, norms.data(), k, best,
                                          o.ports, panel.data());
                    const float *v = q.data() + size_t(j) * x.dim;
                    const float offset = norm(v, x.dim);
                    auto add = [&](Id c) {
                        if (c == cell || count[c] || stamp[c] == u)
                            return;
                        stamp[c] = u;
                        insert(best, o.ports, {center_distance(v, centers, c) - offset, c});
                    };
                    if (o.private_paths) {
                        follow(graph, home, u, o.fanout, add);
                        for (Id i = 0; i < std::min<Id>(seeds.size[u], o.witness_seeds); ++i) {
                            const Id s = seeds.row(u)[i];
                            add(home[s]);
                            follow(graph, home, s, o.fanout, add);
                        }
                    }
                    Id used = 0;
                    for (; used < o.ports && best[used].id != missing; ++used)
                        requests.row(u)[used] = best[used].id;
                    requests.size[u] = used;
                }
            }
            for (Id j = 0; j < k; ++j)
                count[panel[j]] = 0;
        },
        1);
    return requests;
}
