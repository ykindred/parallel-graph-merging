// A row is read to completion before it is reused for forward edges.
// Every access to another vertex's nominations uses the immutable transpose.
template <int D>
void select_neighbors(const Graph &g, Coordinates x, const Table &seeds, Table &history,
                      const Incoming &back, const std::vector<uint8_t> &quota, const Options &o,
                      Stats &st) {
    std::vector<uint64_t> additions(parlay::num_workers());
    st.reverse_received = back.starts.back();
    batches(g.size(), 64, [&](Id lo, Id hi) {
        uint64_t novel = 0;
        thread_local std::vector<Hit> candidates;
        thread_local std::vector<Id> seen;
        thread_local std::vector<float> buffer;
        buffer.resize(size_t(o.forward) * x.dim);
        auto hint = [&](Id id) {
            const float *point = x[id];
            for (Id d = 0; d < std::min(128u, x.dim); d += 16)
                __builtin_prefetch(point + d, 0, 2);
        };
        for (Id u = lo; u < hi; ++u) {
            const Id *native = g.row(u);
            const Id keep = quota[u];
            const Id available = keep ? native[0] : 0;
            for (Id j = 1; j <= available; ++j)
                hint(native[j]);
            for (Id j = 0; j < seeds.size[u]; ++j)
                hint(seeds.row(u)[j]);
            candidates.clear();
            const float *q = x[u];
            auto score = [&](Id v) { candidates.push_back({local_l2<D>(q, x[v], x.dim), v}); };
            for (Id j = 1; j <= available; ++j)
                score(native[j]);
            if (candidates.size() > keep) {
                std::nth_element(candidates.begin(), candidates.begin() + keep, candidates.end(),
                                 nearer);
                candidates.resize(keep);
            }
            const size_t total = candidates.size() + seeds.size[u] + history.size[u] +
                                 back.starts[u + 1] - back.starts[u];
            size_t cap = 1;
            while (cap <= 2 * total)
                cap *= 2;
            seen.assign(cap, missing);
            auto first = [&](Id v) {
                if (v == u)
                    return false;
                size_t i = (uint64_t(v) * 2654435761u) & (cap - 1);
                while (seen[i] != missing && seen[i] != v)
                    i = (i + 1) & (cap - 1);
                if (seen[i] == v)
                    return false;
                seen[i] = v;
                return true;
            };
            candidates.erase(std::remove_if(candidates.begin(), candidates.end(),
                                            [&](Hit h) { return !first(h.id); }),
                             candidates.end());
            for (Id i = 0; i < seeds.size[u]; ++i) {
                const Id v = seeds.row(u)[i];
                if (first(v))
                    score(v);
            }
            for (Id i = 0; i < history.size[u]; ++i) {
                const Id v = history.row(u)[i];
                if (first(v))
                    candidates.push_back({history.distances[size_t(u) * history.width + i], v});
            }
            for (size_t i = back.starts[u]; i < back.starts[u + 1]; ++i) {
                const Id v = back.src[i];
                if (first(v)) {
                    score(v);
                    ++novel;
                }
            }
            for (Id i = 0; i < history.size[u]; ++i)
                hint(history.row(u)[i]);
            PROFILE(capture(u, g.size(), seeds, history, candidates);)
            std::sort(candidates.begin(), candidates.end(), nearer);
            Id n = 0;
            for (const Hit h : candidates) {
                const float *v = x[h.id];
                Id i = 0;
                for (; i < n; ++i) {
                    const float *prev = buffer.data() + size_t(i) * x.dim;
                    if (o.alpha * local_l2<D>(v, prev, x.dim) < h.distance)
                        break;
                }
                if (i < n)
                    continue;
                std::copy_n(v, x.dim, buffer.data() + size_t(n) * x.dim);
                history.row(u)[n++] = h.id;
                if (n == o.forward)
                    break;
            }
            history.size[u] = n;
        }
        additions[parlay::worker_id()] += novel;
    });
    st.reverse_novel = std::accumulate(additions.begin(), additions.end(), uint64_t{});
}

void publish(Graph &g, Coordinates x, const Table &forward, Stats &st) {
    auto in = reverse_striped(forward);
    st.nominations = in.starts.back();
    batches(g.size(), 96, [&](Id lo, Id hi) {
        thread_local std::vector<Hit> incoming;
        for (Id u = lo; u < hi; ++u) {
            auto *r = g.mutable_row(u);
            const Id n = forward.size[u];
            std::copy_n(forward.row(u), n, r + 1);
            std::sort(r + 1, r + 1 + n);
            incoming.clear();
            for (size_t j = in.starts[u]; j < in.starts[u + 1]; ++j) {
                Id v = in.src[j];
                if (!std::binary_search(r + 1, r + 1 + n, v))
                    incoming.push_back({0.f, v});
            }
            Id spare = 64 - n;
            if (incoming.size() > spare) {
                for (auto &h : incoming)
                    h.distance = square(x[u], x[h.id], x.dim);
                std::nth_element(incoming.begin(), incoming.begin() + spare, incoming.end(),
                                 nearer);
                incoming.resize(spare);
            }
            Id count = n;
            for (auto h : incoming)
                r[++count] = h.id;
            std::fill(r + 1 + count, r + 65, 0u);
            r[0] = count;
        }
    });
}
