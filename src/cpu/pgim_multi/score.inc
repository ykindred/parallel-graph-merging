struct Target {
    std::vector<Id> ids, shards;
    std::vector<float> lengths, packed;
    const float *columns = nullptr;
    void prepare(Coordinates x, const Id *members, Id n, const std::vector<Id> &owner,
                 const std::vector<float> &norms, Id exclude = missing) {
        ids.clear();
        shards.clear();
        lengths.clear();
        for (Id i = 0; i < n; ++i) {
            const Id u = members[i];
            if (owner[u] != exclude) {
                ids.push_back(u);
                shards.push_back(owner[u]);
                lengths.push_back(norms[u]);
            }
        }
#if defined(__AVX512F__)
        if (!ids.empty())
            columns = transpose_rows<48>(x, ids.data(), ids.size(), packed);
#else
        (void)x;
#endif
    }
    Id allowed(Id group) const {
        const auto range = std::equal_range(shards.begin(), shards.end(), group);
        return ids.size() - (range.second - range.first);
    }
    void best_three(Coordinates x, const Id *src, Id rows, const std::vector<Id> &owner,
                    std::vector<LeafTop> &best, bool rebuild) const {
        if (ids.empty()) {
            best.assign(rows, {empty_hit, empty_hit, empty_hit});
            return;
        }
#if defined(__AVX512F__)
        tiled_three<3>(x, src, rows, ids.size(), ids.data(), rebuild ? nullptr : shards.data(),
                       owner.data(), columns, lengths.data(), best);
#else
        // Portable reference for correctness tests on hosts without AVX-512.
        best.assign(rows, {empty_hit, empty_hit, empty_hit});
        for (Id j = 0; j < rows; ++j) {
            const float *q = x[src[j]];
            for (Id i = 0; i < ids.size(); ++i)
                if (rebuild || shards[i] != owner[src[j]]) {
                    const float *p = x[ids[i]];
                    float dot = 0.f;
                    for (Id d = 0; d < x.dim; ++d)
                        dot = std::fma(q[d], p[d], dot);
                    insert(best[j].data(), 3, {std::fma(-2.f, dot, lengths[i]), ids[i]});
                }
        }
#endif
    }
};

struct alignas(64) Count {
    uint64_t tiles = 0, pairs = 0, lanes = 0;
};

// Every (source, target cell) owns three slots. The stable transpose groups
// requests from one shard, allowing the same-shard complement to be packed once.
void score_cells(Coordinates x, const Grouped &cells, const std::vector<Id> &owner,
                 const std::vector<float> &norms, const Table &requests, const Incoming &incoming,
                 Table &offers, Stats &st, bool rebuild) {
    std::vector<Count> stats(parlay::num_workers());
    parlay::parallel_for(
        0, cells.start.size() - 1,
        [&](size_t cell) {
            size_t row = incoming.starts[cell], end = incoming.starts[cell + 1];
            if (row == end)
                return;
            const Id *members = cells.members.data() + cells.start[cell];
            const Id n = cells.start[cell + 1] - cells.start[cell];
            thread_local Target full, complement;
            thread_local std::vector<LeafTop> best;
            full.prepare(x, members, n, owner, norms);
            auto &total = stats[parlay::worker_id()];
            bool split = false;
            for (Id b = 0; !rebuild && b < n;) {
                Id a = b++;
                while (b < n && full.shards[b] == full.shards[a])
                    ++b;
                if (2 * (b - a) >= n) {
                    split = true;
                    break;
                }
            }
            Id last = missing, allowed = 0;
            while (row < end) {
                const Target *target = &full;
                size_t limit = end;
                if (split) {
                    const Id s = owner[incoming.src[row]];
                    limit = row + 1;
                    while (limit < end && owner[incoming.src[limit]] == s)
                        ++limit;
                    if (2 * full.allowed(s) <= n) {
                        complement.prepare(x, members, n, owner, norms, s);
                        target = &complement;
                    }
                }
                for (; row < limit;) {
                    const Id rows = std::min<size_t>(128, limit - row);
                    const Id *src = incoming.src.get() + row;
                    target->best_three(x, src, rows, owner, best, rebuild);
                    COUNT_DOTS(uint64_t(rows) * target->ids.size());
                    total.tiles += !target->ids.empty();
                    total.lanes += rows * target->ids.size();
                    for (Id j = 0; j < rows; ++j) {
                        const Id u = src[j];
                        if (owner[u] != last) {
                            last = owner[u];
                            allowed = rebuild ? n : full.allowed(last);
                        }
                        total.pairs += allowed;
                        const Id *r = requests.row(u);
                        const Id slot = std::find(r, r + requests.size[u], cell) - r;
                        for (Id p = 0; p < 3; ++p) {
                            const Hit h = best[j][p];
                            offers.row(u)[slot * 3 + p] = h.id;
                            offers.distances[size_t(u) * offers.width + slot * 3 + p] =
                                std::max(0.f, h.distance + norms[u]);
                        }
                    }
                    row += rows;
                }
            }
        },
        1);
    for (const auto &s : stats) {
        st.native_pairs += s.pairs;
        st.native_lanes += s.lanes;
        st.native_tiles += s.tiles;
    }
}

// Each leaf is visited at most once. Its members are disjoint from all
// other returned candidates, so sorting the nonempty offers is sufficient.
void compact(Table &offers, const Table &requests) {
    batches(offers.n, 128, [&](Id lo, Id hi) {
        for (Id u = lo; u < hi; ++u) {
            Hit h[96];
            Id k = 0;
            float *d = offers.distances.get() + size_t(u) * offers.width;
            for (Id i = 0; i < 3u * requests.size[u]; ++i) {
                auto v = offers.row(u)[i];
                if (v != missing)
                    h[k++] = {d[i], v};
            }
            std::sort(h, h + k, nearer);
            for (Id i = 0; i < k; ++i) {
                offers.row(u)[i] = h[i].id;
                d[i] = h[i].distance;
            }
            offers.size[u] = k;
        }
    });
}
