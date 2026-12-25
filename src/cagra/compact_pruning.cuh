// A warp owns a short receiver. Several independent rows can now share a CTA.
// Keep the original 32-lane FP32 accumulation and heap tie order exactly.
struct LaneVector {
    float value[4];
    __device__ LaneVector(const float *v, int dim, int lane) {
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            int j = lane + 32 * k;
            value[k] = j < dim ? v[j] : 0.f;
        }
    }
    __device__ float distance_to(const float *v, int dim, int lane) const {
        float sum = 0.f;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            int j = lane + 32 * k;
            if (j < dim) {
                float d = value[k] - v[j];
                sum += d * d;
            }
        }
        return warp_sum(sum);
    }
};
struct PairLess {
    __device__ bool operator()(Pair a, Pair b) const {
        return a.d < b.d || (a.d == b.d && a.id > b.id);
    }
};
template <U Limit, bool Sorted, bool Cache, bool Timed = false>
__device__ U greedy(const char *a, const char *b, U ns, int dim, int stride, int offset, Pair *cand,
                    Pair *chosen, U count, U lane, ForwardOcclusion rule, U &work,
                    Q *sort_end = nullptr,U cap=Limit) {
    if constexpr (Sorted) {
        using Sort = cub::WarpMergeSort<Pair, 4, 32>;
        __shared__ typename Sort::TempStorage temp[4];
        Pair items[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            U i = lane * 4 + k;
            items[k] = i < count ? cand[i] : Pair{CUDART_INF_F, 0};
        }
        Sort(temp[threadIdx.x / 32]).Sort(items, PairLess{});
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            U i = lane * 4 + k;
            if (i < count)
                cand[i] = items[k];
        }
    } else if (!lane) {
        sort_pairs(cand, count);
    }
    __syncwarp();
    if constexpr (Timed)
        *sort_end = clock64();
    U used = 0;
    float witness[2][4];
    for (U j = 0; j < count && used < cap; ++j) {
        Pair item = cand[j];
        LaneVector candidate(point_vector(a, b, item.id, ns, stride, offset), dim, lane);
        bool keep = true;
        for (U k = 0; k < used; ++k) {
            ++work;
            float d;
            if (Cache && k < 2) {
                float sum = 0;
#pragma unroll
                for (int t = 0; t < 4; ++t) {
                    float delta = candidate.value[t] - witness[k][t];
                    sum += delta * delta;
                }
                d = warp_sum(sum);
            } else {
                d = candidate.distance_to(point_vector(a, b, chosen[k].id, ns, stride, offset), dim,
                                          lane);
            }
            if (rule.rejects(d, item.d)) {
                keep = false;
                break;
            }
        }
        if (keep) {
            if (!lane)
                chosen[used] = item;
            if (Cache && used < 2) {
#pragma unroll
                for (int t = 0; t < 4; ++t)
                    witness[used][t] = candidate.value[t];
            }
            ++used;
            __syncwarp();
        }
    }
    return used;
}
template <int Warps, bool Sorted = false, bool Cache = false, bool Timed = false>
__global__ void compact_reverse(const char *a, const char *b, U ns, int dim, int stride, int offset,
                                const Q *keys, const U *bounds, const U *labels, bool sparse,
                                const U *queue, U pending, U *rows, Q *stats, U *long_rows,
                                U *long_count, U *timings = nullptr) {
    U warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    U i = blockIdx.x * Warps + warp;
    if (i >= pending)
        return;
    U slot = queue[i], u = (sparse && slot >= ns) ? labels[slot - ns] : slot;
    U lo = bounds[slot], incoming = bounds[slot + 1] - lo;
    if (u < ns || incoming > 64) {
        if (!lane)
            long_rows[atomicAdd(long_count, 1u)] = slot;
        return;
    }
    Q start = 0, middle = 0, sorted = 0, pruned = 0;
    if constexpr (Timed)
        start = clock64();
    // B starts with 64 local neighbors. Every nomination is a distinct source in A.
    __shared__ Pair candidates[Warps][128], selected_rows[Warps][64];
    Pair *cand = candidates[warp], *chosen = selected_rows[warp];
    const U *row = reinterpret_cast<const U *>(b + size_t(u - ns) * stride);
    U count = 64 + incoming;
    for (U j = lane; j < count; j += 32)
        cand[j].id = j < 64 ? row[j + 1] + ns : U(keys[lo + j - 64]);
    __syncwarp();
    LaneVector center(point_vector(a, b, u, ns, stride, offset), dim, lane);
    for (U j = 0; j < count; ++j) {
        float d = center.distance_to(point_vector(a, b, cand[j].id, ns, stride, offset), dim, lane);
        if (!lane)
            cand[j].d = d;
    }
    __syncwarp();
    U work = count;
    if constexpr (Timed)
        middle = clock64();
    U used = greedy<64, Sorted, Cache, Timed>(a, b, ns, dim, stride, offset, cand, chosen, count,
                                              lane, {1.f}, work, &sorted);
    if constexpr (Timed)
        pruned = clock64();
    if (!lane) {
        int heap_size = 0;
        for (U j = 0; j < used; ++j)
            push(cand, heap_size, chosen[j]);
        U *out = rows + size_t(slot) * 65;
        out[0] = used;
        for (U j = 0; j < used; ++j)
            out[j + 1] = pop(cand, heap_size).id;
        stats[slot] = work;
        if constexpr (Timed) {
            Q end = clock64();
            U *t = timings + size_t(i) * 6;
            t[0] = slot;
            t[1] = count;
            t[2] = U(middle - start);
            t[3] = U(sorted - middle);
            t[4] = U(pruned - sorted);
            t[5] = U(end - pruned);
        }
    }
}

template <bool Sorted, bool Cache>
__global__ void compact_forward(const char *a, const char *b, U ns, int dim, int stride, int offset,
                                const U *cross, const float *cd, const U *width, U *rows, Q *keys,
                                Q *stats, ForwardOcclusion rule, bool cross_only=false,U cap=32) {
    U lane = threadIdx.x % 32, warp = threadIdx.x / 32, u = blockIdx.x * 4 + warp;
    if (u >= ns)
        return;
    __shared__ Pair candidates[4][104], selected[4][32];
    Pair *cand = candidates[warp], *chosen = selected[warp];
    const U *row = reinterpret_cast<const U *>(a + size_t(u) * stride);
    U n_cross = min(width[u], 40u);
    for (U j = lane; j < n_cross; j += 32)
        cand[j] = {cd[size_t(u) * 40 + j], cross[size_t(u) * 40 + j] + ns};
    LaneVector center(point_vector(a, b, u, ns, stride, offset), dim, lane);
    for (U j = 0; j < 64; ++j) {
        U id = row[j + 1];
        float d = center.distance_to(point_vector(a, b, id, ns, stride, offset), dim, lane);
        if (!lane)
            cand[n_cross + j] = {d, id};
    }
    __syncwarp();
    U work = 64;
    U used = greedy<32, Sorted, Cache>(a, b, ns, dim, stride, offset, cand, chosen, n_cross + 64,
                                       lane, rule, work,nullptr,cap);
    if (!lane) {
        int nheap = 0;
        for (U j = 0; j < used; ++j)
            push(cand, nheap, chosen[j]);
        U *out = rows + size_t(u) * 65;
        out[0] = used;
        for (U j = 0; j < 32; ++j) {
            Q key = ~Q(0);
            if (j < used) {
                U v = pop(cand, nheap).id;
                out[j + 1] = v;
                if (!cross_only || v>=ns) key = (Q(v) << 32) | u;
            }
            keys[size_t(u) * 32 + j] = key;
        }
        stats[u] = work;
    }
}
