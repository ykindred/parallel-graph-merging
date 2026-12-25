// Each request scans a target leaf once. Transpose its resident vectors
// 48 at a time once, then score one 8 x 48 tile directly into eight top-r lists.
using LeafTop = std::array<Hit, 3>;
#if defined(__AVX512F__)
template <Id W>
const float *transpose_rows(Coordinates x, const Id *ids, Id n, std::vector<float> &storage) {
    const size_t pitch = ((size_t(n) + W - 1) / W) * W;
    storage.resize(pitch * x.dim + 15);
    float *first = storage.data();
    first += ((64u - (uintptr_t(first) & 63u)) & 63u) / sizeof(float);
    for (Id b = 0; b < n; b += W) {
        float *p = first + size_t(b) * x.dim;
        const Id nr = std::min(W, n - b);
        // Pad only a partial tile.
        if (nr != W)
            std::fill_n(p, size_t(W) * x.dim, 0.f);
        for (Id j = 0; j < nr; ++j) {
            const float *v = x[ids[b + j]];
            for (Id t = 0; t < x.dim; ++t)
                p[size_t(t) * W + j] = v[t];
        }
    }
    return first;
}
inline __m512 third_from_groups(__m512 lanes) {
    auto a = _mm512_min_ps(lanes, _mm512_shuffle_f32x4(lanes, lanes, 0x4e));
    a = _mm512_min_ps(a, _mm512_shuffle_f32x4(a, a, 0xb1));
    const auto b = _mm512_shuffle_ps(a, a, 0x4e);
    const auto lo = _mm512_min_ps(a, b);
    const auto hi = _mm512_max_ps(a, b);
    return _mm512_max_ps(_mm512_max_ps(lo, _mm512_shuffle_ps(lo, lo, 0xb1)),
                         _mm512_min_ps(hi, _mm512_shuffle_ps(hi, hi, 0xb1)));
}

// Eight simultaneous queries and V groups of sixteen residents.
template <Id V>
__attribute__((noinline)) void
tiled_three(Coordinates x, const Id *src, Id n, Id width, const Id *ids, const Id *shard,
            const Id *owner, const float *packed, const float *norms, std::vector<LeafTop> &best) {
    constexpr Id U = 8, W = V * 16;
    const Id pitch = ((width + W - 1) / W) * W;
    thread_local std::vector<float> scratch;
    scratch.resize(size_t(U) * pitch + 15);
    float *scores = scratch.data();
    scores += ((64u - (uintptr_t(scores) & 63u)) & 63u) / sizeof(float);
    alignas(64) float minima[U][16];
    best.resize(n);
    for (Id j = 0; j < n; j += U) {
        Id used = std::min(U, n - j);
        const float *q[U];
        Id group[U];
        for (Id i = 0; i < U; ++i) {
            Id id = src[j + (i < used ? i : 0)];
            group[i] = owner[id];
            q[i] = x[id];
        }
        for (Id base = 0; base < width; base += W) {
            const float *p = packed + size_t(base) * x.dim;
            __m512 acc[U][V] = {};
            for (Id d = 0; d < x.dim; ++d) {
                __m512 col[V];
#pragma GCC unroll 8
                for (Id k = 0; k < V; ++k)
                    col[k] = _mm512_load_ps(p + 16 * k);
                p += W;
#pragma GCC unroll 8
                for (Id i = 0; i < U; ++i) {
                    const auto r = _mm512_set1_ps(q[i][d]);
#pragma GCC unroll 8
                    for (Id k = 0; k < V; ++k)
                        acc[i][k] = _mm512_fmadd_ps(r, col[k], acc[i][k]);
                }
            }
            const auto inf = _mm512_set1_ps(empty_hit.distance);
#pragma GCC unroll 8
            for (Id k = 0; k < V; ++k) {
                const Id start = std::min(width, base + k * 16);
                const __mmask16 tail = (1u << std::min(width - start, 16u)) - 1;
                const auto grp =
                    shard ? _mm512_maskz_loadu_epi32(tail, shard + start) : _mm512_setzero_si512();
                const auto len = _mm512_maskz_loadu_ps(tail, norms + start);
#pragma GCC unroll 8
                for (Id i = 0; i < U; ++i) {
                    const auto valid =
                        shard
                            ? _mm512_mask_cmpneq_epi32_mask(tail, grp, _mm512_set1_epi32(group[i]))
                            : tail;
                    const auto cost = _mm512_fmadd_ps(_mm512_set1_ps(-2.f), acc[i][k], len);
                    const auto safe = _mm512_mask_mov_ps(inf, valid, cost);
                    const auto prev = !k && !base ? inf : _mm512_load_ps(minima[i]);
                    _mm512_store_ps(minima[i], _mm512_min_ps(prev, safe));
                    _mm512_store_ps(scores + size_t(i) * pitch + base + k * 16, safe);
                }
            }
        }
        for (Id i = 0; i < used; ++i) {
            Hit *top = best[j + i].data();
            std::fill_n(top, 3, empty_hit);
            if (!width)
                continue;
            const auto bound = third_from_groups(_mm512_load_ps(minima[i]));
            const float *s = scores + size_t(i) * pitch;
            const auto inf = _mm512_set1_ps(empty_hit.distance);
            for (Id b = 0; b < width; b += 16) {
                const auto z = _mm512_load_ps(s + b);
                unsigned m = _mm512_cmp_ps_mask(z, bound, _CMP_LE_OQ) &
                             _mm512_cmp_ps_mask(z, inf, _CMP_LT_OQ);
                while (m) {
                    Id f = b + __builtin_ctz(m);
                    m &= m - 1;
                    insert(top, 3, {s[f], ids[f]});
                }
            }
        }
    }
}
#endif
