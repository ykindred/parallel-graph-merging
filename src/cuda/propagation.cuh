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
template <int K, int BMAX, int ITEMS>
__global__ void propagate(const char *a, const char *b, U ns, int dim, int stride, int offset,
                          Pool old, const U *flags, Pool out, U *nf, int keep, int share,
                          int target, Q *stats) {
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
                const U *br = (const U *)(b + size_t(parent) * stride);
                if (j < (br[0] & 65535u))
                    v = br[j + 1];
            }
        } else if (z < END) {
            U k = (z - A0) / K, j = (z - A0) % K;
            if (k < deg && k < share) {
                U parent = row[deg - k];
                if (j < old.w[parent])
                    v = old.id[size_t(parent) * old.pitch + j];
            }
        }
        ids[z] = v;
    }
    __syncthreads();
    for (int z = team; z < S; z += 16) {
        U v = ids[z];
        float d = 0;
        if (v != ~0u) {
            const float *x = (const float *)(b + size_t(v) * stride + offset);
            for (int j = lane; j < dim; j += 8) {
                float t = query[j] - x[j];
                d += t * t;
            }
        }
        for (int delta = 4; delta; delta /= 2)
            d += __shfl_down_sync(0xffu << ((tid % 32) & ~7u), d, delta, 8);
        if (!lane)
            ds[z] = v == ~0u ? CUDART_INF_F : d;
    }
    __syncthreads();
    using Sort = cub::BlockRadixSort<float, 128, ITEMS, U>;
    __shared__ typename Sort::TempStorage temp;
    float d[ITEMS];
    U id[ITEMS];
    for (int j = 0; j < ITEMS; ++j) {
        d[j] = ds[tid * ITEMS + j];
        id[j] = ids[tid * ITEMS + j];
    }
    if (!tid) {
        Q count = 0;
        for (int j = 0; j < END; ++j)
            count += ids[j] != ~0u;
        stats[u] = count;
    }
    Sort(temp).Sort(d, id);
    __syncthreads();
    for (int j = 0; j < ITEMS; ++j) {
        ds[tid * ITEMS + j] = d[j];
        ids[tid * ITEMS + j] = id[j];
    }
    __syncthreads();
    if (!tid) {
        U k = 0, updated = 0, chosen[80];
        size_t base = size_t(u) * out.pitch;
        for (int z = 0; z < S && k < keep; ++z) {
            U v = ids[z];
            if (v == ~0u)
                break;
            bool seen = false;
            for (int j = int(k) - 1; j >= 0 && ds[z] == out.d[base + j]; --j)
                seen |= chosen[j] == v;
            if (seen)
                continue;
            chosen[k] = v;
            out.id[base + k] = v;
            out.d[base + k] = ds[z];
            if (k < K) {
                for (int j = 0; j < K; ++j)
                    if (own[j] == v && (mask & (1u << j)))
                        updated |= 1u << k;
            }
            ++k;
        }
        out.w[u] = k;
        nf[u] = updated;
        for (U j = k; j < out.pitch; ++j) {
            out.id[base + j] = ~0u;
            out.d[base + j] = CUDART_INF_F;
        }
    }
}
// Same coordinates use identical lane arithmetic in every round. Ties prefer the
// earlier round, then proposal order. This makes the narrower history a prefix.
__global__ void accumulate(U n, Pool cur, Pool old, Pool dest, bool first) {
    U u = blockIdx.x * blockDim.x + threadIdx.x;
    if (u >= n)
        return;
    size_t l = size_t(u) * cur.pitch, h = size_t(u) * dest.pitch;
    U i = 0, j = 0, k = 0, c = cur.w[u], o = first ? 0 : old.w[u];
    float last = -1;
    U equal = 0;
    while ((i < c || j < o) && k < dest.pitch) {
        bool take = j < o && (i == c || old.d[h + j] <= cur.d[l + i]);
        float d = take ? old.d[h + j] : cur.d[l + i];
        U v = take ? old.id[h + j++] : cur.id[l + i++];
        if (d != last) {
            equal = k;
            last = d;
        }
        bool seen = false;
        for (U z = equal; z < k; ++z)
            seen |= dest.id[h + z] == v;
        if (!seen) {
            dest.id[h + k] = v;
            dest.d[h + k++] = d;
        }
    }
    dest.w[u] = k;
    for (U z = k; z < dest.pitch; ++z) {
        dest.id[h + z] = ~0u;
        dest.d[h + z] = CUDART_INF_F;
    }
}
void propagate_history(const MergeConfig &config, BuildStats &st) {
    if (!config.rounds)
        return;
    Pool old{s.cross, s.cd, s.width, 40}, next = make_pool(40), hist = make_pool(40),
                                          new_hist = make_pool(40);
    U *flags = alloc<U>(s.ns);
    U *new_flags = alloc<U>(s.ns);
    Q *counts = alloc<Q>(s.ns);
    ck(cudaMemset(flags, 0, s.ns * 4));
    for (int r = 0; r < config.rounds; ++r) {
        propagate<8, 2, 2><<<s.ns, 128>>>(s.a, s.b, s.ns, s.dim, s.stride, s.offset, old, flags,
                                          next, new_flags, 40, config.source_neighbors,
                                          config.target_expansions, counts);
        ck(cudaDeviceSynchronize());
        st.propagation_distances += sum_stats(counts, s.ns);
        accumulate<<<(s.ns + 127) / 128, 128>>>(s.ns, next, hist, new_hist, r == 0);
        ck(cudaDeviceSynchronize());
        std::swap(hist, new_hist);
        std::swap(old, next);
        std::swap(flags, new_flags);
    }
    s.cross = hist.id;
    s.cd = hist.d;
    s.width = hist.w;
}
