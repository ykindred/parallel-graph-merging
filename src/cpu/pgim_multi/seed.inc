// Single-home training and score selection adapted from 9711846.
using Id = uint32_t;
constexpr Id missing = UINT32_MAX;
constexpr Id row_batch = 48;
struct Hit {
    float distance;
    Id id;
};
constexpr Hit empty_hit{std::numeric_limits<float>::infinity(), missing};
bool nearer(const Hit &a, const Hit &b) {
    return a.distance < b.distance || (a.distance == b.distance && a.id < b.id);
}
void insert(Hit *p, Id k, Hit h) {
    if (!nearer(h, p[k - 1]))
        return;
    Id j = k - 1;
    while (j && nearer(h, p[j - 1])) {
        p[j] = p[j - 1];
        --j;
    }
    p[j] = h;
}
// Test a block against the current cutoff in SIMD, then insert only surviving lanes.
// A later insertion can only tighten the cutoff. Rechecking at insertion preserves ties.
template <bool mapped>
void select_hits(const float *dots, const float *norms, Id count, Hit *best, Id keep,
                 const Id *ids = nullptr, Id id_base = 0, Id skip = missing) {
    constexpr Id width = 16;
    Id c = 0;
    for (; c + width <= count; c += width) {
        const float bound = best[keep - 1].distance;
        unsigned mask = 0;
#pragma omp simd reduction(| : mask)
        for (Id j = 0; j < width; ++j) {
            if (dots[c + j] + norms[c + j] <= bound)
                mask |= 1u << j;
        }
        while (mask) {
            Id i = c + static_cast<Id>(__builtin_ctz(mask));
            mask &= mask - 1;
            if (i != skip)
                insert(best, keep, {dots[i] + norms[i], mapped ? ids[i] : id_base + i});
        }
    }
    for (; c < count; ++c) {
        if (c != skip && dots[c] + norms[c] <= best[keep - 1].distance)
            insert(best, keep, {dots[c] + norms[c], mapped ? ids[c] : id_base + c});
    }
}
struct Coordinates {
    const float *data;
    Id stride, dim;
    const Graph *graph = nullptr;
    const float *operator[](Id u) const {
        return graph ? graph->vector(u) : data + size_t(u) * stride;
    }
};
float square(const float *a, const float *b, Id d) {
    COUNT_L2();
    float s = 0;
#pragma omp simd reduction(+ : s)
    for (Id i = 0; i < d; ++i) {
        const float delta = a[i] - b[i];
        s += delta * delta;
    }
    return s;
}
float norm(const float *a, Id d) {
    float s = 0;
#pragma omp simd reduction(+ : s)
    for (Id i = 0; i < d; ++i)
        s += a[i] * a[i];
    return s;
}
// Per query the omitted squared norm is constant for all cells and all database vectors.
void dot_scores(const float *a, Id rows, Id stride, const float *b, Id count, Id dim, float *out) {
    COUNT_DOTS(uint64_t(rows) * count);
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, rows, count, dim, -2.f, a, stride, b, dim,
                0.f, out, count);
}
template <class F> void batches(Id n, Id width, F fn) {
    parlay::parallel_for(
        0, (size_t(n) + width - 1) / width,
        [&](size_t b) {
            Id lo = b * width;
            fn(lo, std::min(n, lo + width));
        },
        1);
}
struct Grouped {
    std::vector<Id> start, members;
};
// Stable scatter, with private histogram slices. All lists have a deterministic row order.
template <class Label> Grouped group_rows(Id n, Id groups, Label label, bool blocked = false) {
    const Id chunks =
        std::max(1u, std::min((n + 16383u) / 16384u, std::max(1u, 16777216u / groups)));
    std::vector<Id> hist(size_t(chunks) * groups, 0);
    parlay::parallel_for(
        0, chunks,
        [&](size_t c) {
            auto *p = hist.data() + c * groups;
            for (Id i = uint64_t(n) * c / chunks, e = uint64_t(n) * (c + 1) / chunks; i < e; ++i) {
                Id g = label(i);
                if (g != missing)
                    ++p[g];
            }
        },
        1);
    Grouped out;
    out.start.resize(groups + 1);
    if (blocked) {
        // Visit each chunk histogram in cache-line slices. The offset assigned
        // to (chunk, group) is identical to the serial group-major scan.
        batches(groups, 128, [&](Id lo, Id hi) {
            for (Id c = 0; c < chunks; ++c)
                for (Id g = lo; g < hi; ++g)
                    out.start[g + 1] += hist[size_t(c) * groups + g];
        });
        for (Id g = 0; g < groups; ++g)
            out.start[g + 1] += out.start[g];
        batches(groups, 128, [&](Id lo, Id hi) {
            std::array<Id, 128> position;
            std::copy_n(out.start.data() + lo, hi - lo, position.begin());
            for (Id c = 0; c < chunks; ++c)
                for (Id g = lo; g < hi; ++g) {
                    Id &h = hist[size_t(c) * groups + g];
                    const Id count = h;
                    h = position[g - lo];
                    position[g - lo] += count;
                }
        });
    } else
        for (Id g = 0; g < groups; ++g) {
            Id pos = out.start[g];
            for (Id c = 0; c < chunks; ++c) {
                Id &h = hist[size_t(c) * groups + g];
                Id count = h;
                h = pos;
                pos += count;
            }
            out.start[g + 1] = pos;
        }
    out.members.resize(out.start.back());
    parlay::parallel_for(
        0, chunks,
        [&](size_t c) {
            auto *p = hist.data() + c * groups;
            for (Id i = uint64_t(n) * c / chunks, e = uint64_t(n) * (c + 1) / chunks; i < e; ++i) {
                Id g = label(i);
                if (g != missing)
                    out.members[p[g]++] = i;
            }
        },
        1);
    return out;
}

struct Centers {
    Id dim, count;
    std::vector<float> vectors, norms;
    Centers(Id d, Id k) : dim(d), count(k), vectors(size_t(k) * d), norms(k) {}
    void update_norms() {
        for (Id c = 0; c < count; ++c)
            norms[c] = norm(&vectors[size_t(c) * dim], dim);
    }
};
// Two Lloyd passes on a reproducible stratified sample. No query vectors enter training.
Centers train(Coordinates x, const Id *members, Id n, Id k, Id seed, Id per_center = 48) {
    Centers model(x.dim, k);
    Id s = static_cast<Id>(std::min<uint64_t>(n, uint64_t(per_center) * k));
    std::vector<float> sample(size_t(s) * x.dim);
    std::mt19937 gen(seed);
    for (Id j = 0; j < s; ++j) {
        Id lo = uint64_t(j) * n / s, hi = uint64_t(j + 1) * n / s;
        Id i = lo + gen() % (hi - lo);
        std::copy_n(x[members ? members[i] : i], x.dim, &sample[size_t(j) * x.dim]);
    }
    for (Id c = 0; c < k; ++c) {
        Id lo = uint64_t(c) * s / k, hi = uint64_t(c + 1) * s / k;
        std::copy_n(&sample[size_t(lo + gen() % (hi - lo)) * x.dim], x.dim,
                    &model.vectors[size_t(c) * x.dim]);
    }
    std::vector<float> sums(model.vectors.size());
    std::vector<Id> counts(k), labels(s);
    for (Id round = 0; round < 2; ++round) {
        model.update_norms();
        std::fill(sums.begin(), sums.end(), 0.f);
        std::fill(counts.begin(), counts.end(), 0u);
        auto assign = [&](Id lo, Id hi) {
            thread_local std::vector<float> scores;
            scores.resize(size_t(hi - lo) * k);
            dot_scores(&sample[size_t(lo) * x.dim], hi - lo, x.dim, model.vectors.data(), k, x.dim,
                       scores.data());
            for (Id j = 0; j < hi - lo; ++j) {
                Hit best = empty_hit;
                select_hits<false>(scores.data() + size_t(j) * k, model.norms.data(), k, &best, 1);
                labels[lo + j] = best.id;
            }
        };
        // Root samples share a model. Child regions already run in parallel.
        if (!members && s >= 4096)
            batches(s, row_batch, assign);
        else
            for (Id b = 0; b < s; b += row_batch)
                assign(b, std::min(s, b + row_batch));
        // The original sample order also fixes the floating-point reduction order.
        for (Id j = 0; j < s; ++j) {
            const Id label = labels[j];
            auto *dst = &sums[size_t(label) * x.dim];
            const auto *src = &sample[size_t(j) * x.dim];
            ++counts[label];
            for (Id t = 0; t < x.dim; ++t)
                dst[t] += src[t];
        }
        for (Id c = 0; c < k; ++c)
            if (counts[c]) {
                float inv = 1.f / counts[c];
                for (Id t = 0; t < x.dim; ++t)
                    model.vectors[size_t(c) * x.dim + t] = sums[size_t(c) * x.dim + t] * inv;
            }
    }
    model.update_norms();
    return model;
}

// A point has one label at each level on one root-to-leaf path. Only the final leaves make seeds.
void assign_one(Coordinates x, const Id *ids, Id count, const Centers &centers, Id offset,
                Id *labels, bool parallel) {
    auto task = [&](Id lo, Id hi) {
        thread_local std::vector<float> packed, scores;
        const Id rows = hi - lo;
        packed.resize(size_t(rows) * x.dim);
        scores.resize(size_t(rows) * centers.count);
        for (Id i = 0; i < rows; ++i)
            std::copy_n(x[ids ? ids[lo + i] : lo + i], x.dim, packed.data() + size_t(i) * x.dim);
        dot_scores(packed.data(), rows, x.dim, centers.vectors.data(), centers.count, x.dim,
                   scores.data());
        for (Id i = 0; i < rows; ++i) {
            Hit best = empty_hit;
            select_hits<false>(scores.data() + size_t(i) * centers.count, centers.norms.data(),
                               centers.count, &best, 1);
            labels[ids ? ids[lo + i] : lo + i] = offset + best.id;
        }
    };
    if (parallel)
        batches(count, row_batch, task);
    else
        for (Id lo = 0; lo < count; lo += row_batch)
            task(lo, std::min(count, lo + row_batch));
}
Grouped partition(Coordinates x, Id n, const Options &o, std::vector<Id> &labels) {
    Id roots = std::max(1u, Id(std::ceil(std::sqrt(double(n) / o.leaf))));
    auto coarse = train(x, nullptr, n, roots, o.seed);
    labels.resize(n);
    assign_one(x, nullptr, n, coarse, 0, labels.data(), true);
    constexpr unsigned plan = 7;
    auto groups = group_rows(
        n, roots, [&](Id u) { return labels[u]; }, plan & 4);
    std::vector<Id> first(roots + 1);
    for (Id c = 0; c < roots; ++c) {
        Id count = groups.start[c + 1] - groups.start[c];
        first[c + 1] = first[c] + (uint64_t(count) + o.leaf - 1) / o.leaf;
    }
    parlay::parallel_for(
        0, roots,
        [&](size_t c) {
            Id nlocal = groups.start[c + 1] - groups.start[c], k = first[c + 1] - first[c];
            if (!nlocal)
                return;
            auto ids = groups.members.data() + groups.start[c];
            auto local = train(x, ids, nlocal, k, o.seed + 2654435761u * (Id(c) + 1));
            assign_one(x, ids, nlocal, local, first[c], labels.data(), plan & 1);
        },
        1);
    return group_rows(
        n, first.back(), [&](Id u) { return labels[u]; }, plan & 4);
}
struct Table {
    Id n = 0, width = 0;
    std::unique_ptr<Id[]> ids;
    std::unique_ptr<float[]> distances;
    std::vector<uint8_t> size;
    Table() = default;
    Table(Id rows, Id capacity)
        : n(rows), width(capacity), ids(new Id[size_t(rows) * capacity]), size(rows) {}
    Id *row(Id u) {
        return ids.get() + size_t(u) * width;
    }
    const Id *row(Id u) const {
        return ids.get() + size_t(u) * width;
    }
};
// Bound a degenerate k-means cell without ever giving a vertex a second home.
Grouped bound_cells(Coordinates x, Grouped groups, std::vector<Id> &home, Id cap,
                    unsigned plan = 0) {
    std::vector<Id> start(groups.start.size());
    for (size_t c = 0; c + 1 < start.size(); ++c) {
        const uint64_t size = groups.start[c + 1] - groups.start[c];
        start[c + 1] = start[c] + (size + cap - 1) / cap;
    }
    std::vector<Id> compact;
    if (plan & 2)
        compact.resize(start.back() + 1);
    parlay::parallel_for(
        0, start.size() - 1,
        [&](size_t c) {
            Id members = groups.start[c + 1] - groups.start[c];
            if (!members)
                return;
            auto ids = groups.members.data() + groups.start[c];
            Id parts = start[c + 1] - start[c];
            if (parts > 1) {
                const float *a = x[ids[0]], *b = x[ids[members / 2]];
                Id axis = 0;
                for (Id d = 1; d < x.dim; ++d)
                    if (std::abs(a[d] - b[d]) > std::abs(a[axis] - b[axis]))
                        axis = d;
                std::sort(ids, ids + members, [&](Id u, Id v) {
                    return std::make_pair(x[u][axis], u) < std::make_pair(x[v][axis], v);
                });
            }
            for (Id j = 0; j < members; ++j)
                home[ids[j]] = start[c] + uint64_t(j) * parts / members;
            if (plan & 2) {
                // Members are already in global ID order unless a large cell
                // was split. Only its new subranges need the ID order restored.
                for (Id p = 0; p < parts; ++p) {
                    const Id begin = (uint64_t(p) * members + parts - 1) / parts;
                    const Id end = (uint64_t(p + 1) * members + parts - 1) / parts;
                    compact[start[c] + p] = groups.start[c] + begin;
                    if (parts > 1)
                        std::sort(ids + begin, ids + end);
                }
            }
        },
        1);
    if (plan & 2) {
        compact.back() = groups.members.size();
        groups.start.swap(compact);
        return groups;
    }
    return group_rows(
        home.size(), start.back(), [&](Id u) { return home[u]; }, plan & 4);
}

Table seed_cells(Coordinates x, const Grouped &cells, const std::vector<Id> &owner, Id seeds,
                 Stats &st, std::vector<uint8_t> &native_limits, Id native_floor, bool rebuild) {
    Table table(owner.size(), seeds);
    struct alignas(64) SeedWork {
        uint64_t pairs = 0, empty = 0, native_budget = 0, native_above = 0;
    };
    std::vector<SeedWork> work(parlay::num_workers());
    parlay::parallel_for(
        0, cells.start.size() - 1,
        [&](size_t cell) {
            const Id m = cells.start[cell + 1] - cells.start[cell];
            const Id *ids = cells.members.data() + cells.start[cell];
            thread_local std::vector<float> packed, norms, scores, column;
            thread_local std::vector<Hit> best;
            packed.resize(size_t(m) * x.dim);
            norms.resize(m);
            column.resize(m);
            best.assign(size_t(m) * seeds, empty_hit);
            for (Id i = 0; i < m; ++i) {
                std::copy_n(x[ids[i]], x.dim, packed.data() + size_t(i) * x.dim);
                norms[i] = norm(x[ids[i]], x.dim);
            }
            auto &counter = work[parlay::worker_id()];
            auto quota = [&](Id a, Id end) {
                const Id rows = end - a;
                if (!native_limits.empty()) {
                    // Native candidates matter most when the source shard occupies the
                    // neighborhood. At least half the residents belonging to that shard unlocks its
                    // full degree.
                    const Id limit =
                        std::max(native_floor, std::min(64u, (128u * rows + m - 1) / m));
                    for (Id i = a; i < end; ++i)
                        native_limits[ids[i]] = static_cast<uint8_t>(limit);
                    counter.native_budget += uint64_t(rows) * limit;
                    if (limit > native_floor)
                        counter.native_above += rows;
                }
            };
            // Inputs on either side contain disjoint sets of shards. Use
            // the transpose for the other endpoints.
            auto rectangle = [&](Id a, Id end, Id stop) {
                const Id rows = end - a, cols = stop - end;
                scores.resize(size_t(rows) * cols);
                dot_scores(packed.data() + size_t(a) * x.dim, rows, x.dim,
                           packed.data() + size_t(end) * x.dim, cols, x.dim, scores.data());
                auto score_range = [&](const float *s, Id start, Id count, Id dest) {
                    Hit *out = best.data() + size_t(dest) * seeds;
                    select_hits<true>(s, norms.data() + start, count, out, seeds, ids + start);
                };
                for (Id i = 0; i < rows; ++i)
                    score_range(scores.data() + size_t(i) * cols, end, cols, a + i);
                for (Id j = 0; j < cols; ++j) {
                    for (Id i = 0; i < rows; ++i)
                        column[i] = scores[size_t(i) * cols + j];
                    score_range(column.data(), a, rows, end + j);
                }
                counter.pairs += uint64_t(rows) * cols;
            };
            // Compute larger, nearly square rectangles first. Each pair
            // is evaluated at the one split separating its two shards.
            thread_local std::vector<Id> cuts;
            cuts.clear();
            cuts.push_back(0);
            // The vector control ignores shard membership. A small diagonal
            // tile admits all distinct pairs. Rectangles cover the rest.
            if (rebuild) {
                for (Id a = 0; a < m; a += 32) {
                    const Id b = std::min(a + 32, m), n = b - a;
                    const float *p = packed.data() + size_t(a) * x.dim;
                    if (n > 1) {
                        scores.resize(size_t(n) * n);
                        dot_scores(p, n, x.dim, p, n, x.dim, scores.data());
                        for (Id i = 0; i < n; ++i)
                            select_hits<true>(scores.data() + i * n, norms.data() + a, n,
                                              best.data() + size_t(a + i) * seeds, seeds, ids + a,
                                              0, i);
                        counter.pairs += uint64_t(n) * (n - 1) / 2;
                    }
                    cuts.push_back(b);
                }
            } else
                for (Id a = 0; a < m;) {
                    Id end = a + 1;
                    while (end < m && owner[ids[end]] == owner[ids[a]])
                        ++end;
                    quota(a, end);
                    cuts.push_back(end);
                    a = end;
                }
            auto split = [&](auto &&self, Id lo, Id hi) -> void {
                if (hi - lo <= 1)
                    return;
                const Id mid = lo + (hi - lo) / 2;
                rectangle(cuts[lo], cuts[mid], cuts[hi]);
                self(self, lo, mid);
                self(self, mid, hi);
            };
            split(split, 0, Id(cuts.size() - 1));
            for (Id i = 0; i < m; ++i) {
                Id u = ids[i], k = 0;
                auto row = best.data() + size_t(i) * seeds;
                while (k < seeds && row[k].id != missing) {
                    table.row(u)[k] = row[k].id;
                    ++k;
                }
                table.size[u] = k;
                counter.empty += (k == 0);
            }
        },
        1);
    for (auto v : work) {
        st.seed_pairs += v.pairs;
        st.seedless += v.empty;
        st.native_budget_sum += v.native_budget;
        st.native_above_floor += v.native_above;
    }
    return table;
}
uint32_t scramble(uint32_t v) {
    v ^= v >> 16;
    v *= 0x7feb352du;
    v ^= v >> 15;
    v *= 0x846ca68bu;
    return v ^ (v >> 16);
}

void fallback(Coordinates x, const std::vector<Id> &owner, const std::vector<Id> &offsets,
              Table &seed, const std::vector<Id> &leaf, Id salt, bool rebuild) {
    batches(owner.size(), 256, [&](Id lo, Id hi) {
        std::vector<Hit> offers;
        for (Id u = lo; u < hi; ++u)
            if (!seed.size[u]) {
                Id a = rebuild ? 0 : owner[u], first = rebuild ? u : offsets[a],
                   size = rebuild ? 1 : offsets[a + 1] - first, other = owner.size() - size;
                Id count = std::min(other, seed.width);
                offers.clear();
                for (Id i = 0; i < count; ++i) {
                    Id l = uint64_t(other) * i / count, h = uint64_t(other) * (i + 1) / count;
                    Id v = l +
                           scramble(salt ^ scramble(leaf[u]) ^ scramble(a) ^ scramble(i)) % (h - l);
                    if (v >= first)
                        v += size;
                    offers.push_back({square(x[u], x[v], x.dim), v});
                }
                std::sort(offers.begin(), offers.end(), nearer);
                for (auto q : offers) {
                    seed.row(u)[seed.size[u]++] = q.id;
                }
            }
    });
}
