// Derived from frozen src/cuda/propagation.cuh at 2ba9af3.
// Optional early deduplication is an isolated experimental engineering ablation.
struct Pool {
    U *id = nullptr;
    float *d = nullptr;
    U *w = nullptr;
    int pitch = 40;
};
static Pool make_pool(int pitch) {
    return {alloc<U>(size_t(s.ns) * pitch), alloc<float>(size_t(s.ns) * pitch), alloc<U>(s.ns),
            pitch};
}
#include "../cuda/source_sharing.cuh"
template <int K, int BMAX, int ITEMS, bool EARLY_DEDUP = false, int Layout = 0>
__global__ void propagate(const char *a, const char *b, U ns, int dim, int stride, int offset,
                          Pool old, const U *flags, Pool out, int keep, int share,
                          int target, const U *source_ids,Q *stats, const U *native_graph = nullptr,
                          const float *native_vectors = nullptr, size_t vector_stride = 0) {
    constexpr int S = 128 * ITEMS, A0 = K + BMAX * 64, END = A0 + 8 * K;
    static_assert(END <= S, "proposal capacity");
    int tid = threadIdx.x, team = tid / 8, lane = tid % 8;
    U u = blockIdx.x;
    __shared__ float query[1024], ds[S];
    __shared__ U ids[S], own[K], expand[BMAX], mask;
    for (int j = tid; j < dim; j += 128)
        query[j] = vec(a, b, u, ns, stride, offset)[j];
    if (!tid) {
        mask = flags[u];
        for (int j = 0; j < BMAX; ++j)
            expand[j] = ~0u;
        int count = 0;
        for (int j = 0; j < K; ++j) {
            U v = j < old.w[u] ? old.id[size_t(u) * old.pitch + j] : ~0u;
            own[j] = v;
            if (v != ~0u && !(mask & (1u << j)) && count < target) {
                expand[count++] = v;
                mask |= 1u << j;
            }
        }
    }
    __syncthreads();
    const U *row = (const U *)(a + size_t(u) * stride);
    U deg = row[0] & 65535u;
    for (int z = tid; z < S; z += 128) {
        U v = ~0u;
        if (z < K)
            v = own[z];
        else if (z < A0) {
            U parent = expand[(z - K) / 64], j = (z - K) % 64;
            if (parent != ~0u) {
                if constexpr (Layout != 0)
                    v = native_graph[size_t(parent) * 64 + j];
                else {
                    const U *br = (const U *)(b + size_t(parent) * stride);
                    if (j < (br[0] & 65535u))
                        v = br[j + 1];
                }
            }
        } else if (z < END) {
            U k = (z - A0) / K, j = (z - A0) % K;
            if (k < deg && k < share) {
                U parent = source_ids ? source_ids[size_t(u)*8+k] : row[deg-k];
                if (j < old.w[parent] && (flags[parent] & (1u << (8+j))))
                    v = old.id[size_t(parent) * old.pitch + j];
            }
        }
        ids[z] = v;
    }

    __syncthreads();
    if constexpr (EARLY_DEDUP) {
        __shared__ U table[512], first_slot[512], bucket[S];
        for (int i = tid; i < 512; i += 128) {
            table[i] = ~0u;
            first_slot[i] = ~0u;
        }
        __syncthreads();
        for (int z = tid; z < S; z += 128) {
            U v = ids[z];
            if (v != ~0u) {
                U h = hash32(v) & 511;
                for (;;) {
                    U previous = atomicCAS(table + h, ~0u, v);
                    if (previous == ~0u || previous == v)
                        break;
                    h = (h + 1) & 511;
                }
                bucket[z] = h;
                atomicMin(first_slot + h, U(z));
            }
        }
        __syncthreads();
        for (int z = tid; z < S; z += 128)
            if (ids[z] != ~0u && first_slot[bucket[z]] != U(z))
                ids[z] = ~0u;
        __syncthreads();
    }
    // Collisions cost a distance as usual. Equal IDs can reuse the winner's exact distance
    // without probing or removing proposals from the stable sort.
    __shared__ U owner[Layout == 3 ? S : 1];
    if constexpr (Layout == 3) {
        for (int z = tid; z < S; z += 128)
            owner[z] = ~0u;
        __syncthreads();
        for (int z = tid; z < S; z += 128)
            if (ids[z] != ~0u)
                atomicMin(owner + (ids[z] & (S - 1)), U(z));
        __syncthreads();
    }
    for (int z = team; z < S; z += 16) {
        U v = ids[z];
        float d = 0;
        bool compute = v != ~0u;
        if constexpr (Layout == 3)
            if (compute) {
                U winner = owner[v & (S - 1)];
                compute = winner == U(z) || ids[winner] != v;
            }
        if (compute) {
            if constexpr (Layout >= 2) {
                const float4 *v4 = reinterpret_cast<const float4 *>(b) + size_t(v) * 32;
                // One 128-bit transaction per lane gives the same four consecutive
                // terms of its original strided sum. Both supported dimensions use four tiles.
#pragma unroll
                for (int tile = 0; tile < 4; ++tile) {
                    float4 t = v4[tile * 8 + lane];
                    float coord[4] = {t.x, t.y, t.z, t.w};
#pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        int j = tile * 32 + 8 * k + lane;
                        if (j < dim) {
                            float delta = query[j] - coord[k];
                            d += delta * delta;
                        }
                    }
                }
            } else {
                const float *x = Layout == 1 ? native_vectors + size_t(v) * vector_stride
                                             : (const float *)(b + size_t(v) * stride + offset);
                if (dim == 128 || dim == 100) {
#pragma unroll
                    for (int k = 0; k < 16; ++k) {
                        int j = lane + k * 8;
                        if (j < dim) {
                            float t = query[j] - x[j];
                            d += t * t;
                        }
                    }
                } else {
                    for (int j = lane; j < dim; j += 8) {
                        float t = query[j] - x[j];
                        d += t * t;
                    }
                }
            }
        }
        for (int delta = 4; delta; delta /= 2)
            d += __shfl_down_sync(0xffu << ((tid % 32) & ~7u), d, delta, 8);
        if (!lane)
            ds[z] = v == ~0u ? CUDART_INF_F : d;
    }
    __syncthreads();
    if constexpr (Layout == 3) {
        for (int z = tid; z < S; z += 128)
            if (ids[z] != ~0u) {
                U winner = owner[ids[z] & (S - 1)];
                if (winner != U(z) && ids[winner] == ids[z])
                    ds[z] = ds[winner];
            }
        __syncthreads();
    }
    using Sort = cub::BlockRadixSort<float, 128, ITEMS, U>;
    __shared__ typename Sort::TempStorage temp;
    float d[ITEMS];
    U id[ITEMS];
    for (int j = 0; j < ITEMS; ++j) {
        d[j] = ds[tid * ITEMS + j];
        id[j] = ids[tid * ITEMS + j];
    }
    unsigned valid = 0;
    for (int j = 0; j < ITEMS; ++j)
        if (id[j] != ~0u) {
            bool executed = true;
            if constexpr (Layout == 3) {
                U winner = owner[id[j] & (S - 1)];
                executed = winner == U(tid * ITEMS + j) || ids[winner] != id[j];
            }
            valid += executed;
        }
    for (int step = 16; step; step /= 2)
        valid += __shfl_down_sync(0xffffffffu, valid, step);
    __shared__ unsigned warp_counts[4];
    if ((tid % 32) == 0)
        warp_counts[tid / 32] = valid;
    __syncthreads();
    if (!tid)
        stats[u] = warp_counts[0] + warp_counts[1] + warp_counts[2] + warp_counts[3];
    Sort(temp).Sort(d, id);
    __syncthreads();
    for (int j = 0; j < ITEMS; ++j) {
        ds[tid * ITEMS + j] = d[j];
        ids[tid * ITEMS + j] = id[j];
    }
    __syncthreads();
    // Equal distances are contiguous after the stable sort. Duplicate IDs in
    // a tie can be separated by other IDs, especially for identical vectors.
    __shared__ unsigned width;
    if (tid < 32) {
        unsigned used = 0;
        const size_t base = size_t(u) * out.pitch;
        for (int start = 0; start < S && used < keep; start += 32) {
            int slot = start + tid;
            U v = ids[slot];
            float dist = ds[slot];
            bool fresh = v != ~0u;
            if (fresh) {
                for (int j = slot - 1; j >= 0 && ds[j] == dist; --j) {
                    if (ids[j] == v) {
                        fresh = false;
                        break;
                    }
                }
            }
            unsigned bits = __ballot_sync(0xffffffffu, fresh);
            unsigned pos = used + __popc(bits & ((1u << tid) - 1u));
            if (fresh && pos < keep) {
                out.id[base + pos] = v;
                out.d[base + pos] = dist;
            }
            used += __popc(bits);
            if (__ballot_sync(0xffffffffu, v == ~0u))
                break;
        }
        if (!tid) {
            width = min(used, U(keep));
            out.w[u] = width;
        }
    }
    __syncthreads();
    if (tid >= width && tid < out.pitch) {
        size_t slot = size_t(u) * out.pitch + tid;
        out.id[slot] = ~0u;
        out.d[slot] = CUDART_INF_F;
    }
}
#include "../cuda/active_history.cuh"
