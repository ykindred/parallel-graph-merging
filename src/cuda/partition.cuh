__device__ unsigned hash32(unsigned x) {
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    return x ^ (x >> 16);
}
__device__ const float *vec(const char *a, const char *b, U id, U ns, int stride, int offset) {
    return (const float *)((id < ns ? a : b) + size_t(id < ns ? id : id - ns) * stride + offset);
}
__global__ void projection(const char *a, const char *b, U ns, U n, int dim, int stride, int offset,
                           const U *perm, U *ids, Q *keys, U groups, U seed) {
    U pos = blockIdx.x * 4 + threadIdx.x / 32;
    int lane = threadIdx.x % 32;
    if (pos >= n)
        return;
    U g = Q(pos) * groups / n, lo = (Q(g) * n + groups - 1) / groups,
      hi = (Q(g + 1) * n + groups - 1) / groups;
    U ia = lo + hash32(seed + g * 17) % (hi - lo), ib = lo + hash32(seed + g * 17 + 1) % (hi - lo);
    if (ia == ib)
        ib = lo + (ib - lo + 1) % (hi - lo);
    U u = perm[pos];
    const float *x = vec(a, b, u, ns, stride, offset), *v = vec(a, b, perm[ia], ns, stride, offset),
                *w = vec(a, b, perm[ib], ns, stride, offset);
    float sum = 0;
    for (int j = lane; j < dim; j += 32)
        sum += x[j] * (v[j] - w[j]);
    for (int d = 16; d; d /= 2)
        sum += __shfl_down_sync(0xffffffff, sum, d);
    if (!lane) {
        U bits = __float_as_uint(sum);
        bits ^= (bits & 0x80000000u) ? 0xffffffffu : 0x80000000u;
        keys[pos] = (Q(g) << 32) | bits;
        ids[pos] = u;
    }
}
__global__ void pack_leaves(const char *a, const char *b, U ns, U n, int dim, int stride,
                            int offset, const U *perm, U groups, U begin, U batch, int leaf,
                            float *x, float *norm) {
    U at = blockIdx.x * 4 + threadIdx.x / 32;
    int lane = threadIdx.x % 32;
    if (at >= batch * leaf)
        return;
    U g = begin + at / leaf, j = at % leaf, lo = (Q(g) * n + groups - 1) / groups,
      hi = (Q(g + 1) * n + groups - 1) / groups;
    float sum = 0;
    const float *v = j < hi - lo ? vec(a, b, perm[lo + j], ns, stride, offset) : nullptr;
    for (int k = lane; k < dim; k += 32) {
        float value = v ? v[k] : 0;
        x[size_t(at) * dim + k] = value;
        sum += value * value;
    }
    for (int d = 16; d; d /= 2)
        sum += __shfl_down_sync(0xffffffff, sum, d);
    if (!lane)
        norm[at] = sum;
}
__global__ void collect_leaves(U ns, U n, const U *perm, U groups, U begin, int leaf,
                               const float *dot, const float *norm, U *cross, float *cd, U *width) {
    U tile = blockIdx.x / leaf, j = blockIdx.x % leaf, g = begin + tile,
      lo = (Q(g) * n + groups - 1) / groups, hi = (Q(g + 1) * n + groups - 1) / groups;
    if (j >= hi - lo)
        return;
    U u = perm[lo + j];
    if (u >= ns)
        return;
    using Sort = cub::BlockRadixSort<float, 128, 4, U>;
    __shared__ typename Sort::TempStorage temp;
    __shared__ U selected[40];
    __shared__ float sd[40];
    float d[4];
    U id[4];
    for (int it = 0; it < 4; ++it) {
        int z = threadIdx.x * 4 + it;
        id[it] = ~0u;
        d[it] = CUDART_INF_F;
        if (z < 40) {
            id[it] = cross[size_t(u) * 40 + z];
            d[it] = cd[size_t(u) * 40 + z];
        } else if (z - 40 < hi - lo) {
            U v = perm[lo + z - 40];
            if (v >= ns) {
                id[it] = v - ns;
                d[it] = fmaxf(0., norm[tile * leaf + j] + norm[tile * leaf + z - 40] -
                                      2 * dot[size_t(tile) * leaf * leaf + j * leaf + z - 40]);
            }
        }
    }
    Sort(temp).Sort(d, id);
    __syncthreads();
    __shared__ float ds[512];
    __shared__ U ids2[512];
    for (int it = 0; it < 4; ++it) {
        ds[threadIdx.x * 4 + it] = d[it];
        ids2[threadIdx.x * 4 + it] = id[it];
    }
    __syncthreads();
    if (!threadIdx.x) {
        U k = 0;
        for (int z = 0; z < 512 && k < 8; ++z) {
            U v = ids2[z];
            if (v == ~0u)
                break;
            bool seen = false;
            for (U t = 0; t < k; ++t)
                seen |= selected[t] == v;
            if (!seen) {
                selected[k] = v;
                sd[k++] = ds[z];
            }
        }
        width[u] = k;
        for (U z = 0; z < 40; ++z) {
            cross[size_t(u) * 40 + z] = z < k ? selected[z] : ~0u;
            cd[size_t(u) * 40 + z] = z < k ? sd[z] : CUDART_INF_F;
        }
    }
}
__global__ void init_candidates(U n, U *c, float *d, U *w) {
    U i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        w[i] = 0;
        for (int j = 0; j < 40; ++j) {
            c[size_t(i) * 40 + j] = ~0u;
            d[size_t(i) * 40 + j] = CUDART_INF_F;
        }
    }
}
static void blasck(cublasStatus_t e) {
    if (e != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error("cublas " + std::to_string(int(e)));
}

struct BlasContext {
    cublasHandle_t handle;
    BlasContext() {
        blasck(cublasCreate(&handle));
    }
    ~BlasContext() {
        cublasDestroy(handle);
    }
};
#include "seed_fallback.cuh"

void joint_partition(int leaf, int trees, U seed, BuildStats &st) {

    if ((leaf != 128 && leaf != 256) || trees < 1)
        throw std::runtime_error("leaf must be128/256");
    U groups = 1, depth = 0;
    while ((s.n + groups - 1) / groups > U(leaf)) {
        groups *= 2;
        ++depth;
    }
    U *perm = alloc<U>(s.n), *ids = alloc<U>(s.n);
    Q *keys = alloc<Q>(s.n);
    U batch = std::max<U>(1, std::min<U>(128, 8388608ull / (leaf * s.dim + leaf * leaf)));
    float *x = alloc<float>(size_t(batch) * leaf * s.dim),
          *norm = alloc<float>(size_t(batch) * leaf),
          *dot = alloc<float>(size_t(batch) * leaf * leaf);
    BlasContext context;
    auto handle = context.handle;
    blasck(cublasSetMathMode(handle, CUBLAS_PEDANTIC_MATH));
    init_candidates<<<(s.ns + 255) / 256, 256>>>(s.ns, s.cross, s.cd, s.width);
    ck(cudaDeviceSynchronize());
    for (int tree = 0; tree < trees; ++tree) {
        thrust::sequence(thrust::device_pointer_cast(perm),
                         thrust::device_pointer_cast(perm) + s.n);
        for (U lev = 0; lev < depth; ++lev) {
            projection<<<(s.n + 3) / 4, 128>>>(s.a, s.b, s.ns, s.n, s.dim, s.stride, s.offset, perm,
                                               ids, keys, 1u << lev,
                                               seed + tree * 104729u + lev * 7919u);
            thrust::sort_by_key(thrust::device_pointer_cast(keys),
                                thrust::device_pointer_cast(keys) + s.n,
                                thrust::device_pointer_cast(ids));
            std::swap(perm, ids);
        }
        ck(cudaDeviceSynchronize());
        for (U first = 0; first < groups; first += batch) {
            U count = std::min(batch, groups - first);
            pack_leaves<<<(count * leaf + 3) / 4, 128>>>(s.a, s.b, s.ns, s.n, s.dim, s.stride,
                                                         s.offset, perm, groups, first, count, leaf,
                                                         x, norm);
            ck(cudaDeviceSynchronize());
            float alpha = 1, beta = 0;
            blasck(cublasSgemmStridedBatched(handle, CUBLAS_OP_T, CUBLAS_OP_N, leaf, leaf, s.dim,
                                             &alpha, x, s.dim, size_t(leaf) * s.dim, x, s.dim,
                                             size_t(leaf) * s.dim, &beta, dot, leaf,
                                             size_t(leaf) * leaf, count));
            ck(cudaDeviceSynchronize());
            collect_leaves<<<count * leaf, 128>>>(s.ns, s.n, perm, groups, first, leaf, dot, norm,
                                                  s.cross, s.cd, s.width);
            ck(cudaDeviceSynchronize());
        }
    }
    complete_seedless_rows(perm, groups, seed, keys, st);
    st.gemm_pairs = Q(groups) * leaf * leaf * trees;
}
