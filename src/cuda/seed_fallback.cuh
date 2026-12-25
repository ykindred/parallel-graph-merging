// The last projection already gives all rows in a mixed leaf an ordinary candidate.
// Read its permutation first. Only pure source leaves need to inspect history or score vectors.
__global__ void seed_pure_leaves(const char* a, const char* b, U ns, U n, int dim, int stride,
                                 int offset, const U* perm, U groups, U seed, U* cross,
                                 float* distances, U* width, U* totals) {
    const U group = blockIdx.x;
    const U lo = (Q(group) * n + groups - 1) / groups;
    const U hi = (Q(group + 1) * n + groups - 1) / groups;
    const U lane = threadIdx.x, warp = threadIdx.y, tid = warp * 32 + lane;
    const U first = tid < hi - lo ? perm[lo + tid] : ~0u;
    const U second = tid + 128 < hi - lo ? perm[lo + tid + 128] : ~0u;
    if (__syncthreads_or((first != ~0u && first >= ns) || (second != ~0u && second >= ns)))
        return;

    __shared__ U missing[256], count, panel[MergeConfig::active];
    if (tid == 0)
        count = 0;
    __syncthreads();
    if (first != ~0u && width[first] == 0)
        missing[atomicAdd(&count, 1u)] = first;
    if (second != ~0u && width[second] == 0)
        missing[atomicAdd(&count, 1u)] = second;
    __syncthreads();
    if (count == 0)
        return;

    const U targets = n - ns, keep = min(U(MergeConfig::active), targets);
    if (tid < keep) {
        const U begin = Q(tid) * targets / keep, end = Q(tid + 1) * targets / keep;
        panel[tid] = begin + hash32(hash32(seed ^ group) + tid) % (end - begin);
    }
    if (tid == 0) {
        atomicAdd(totals, count);
        atomicAdd(totals + 1, 1u);
    }
    __syncthreads();
    for (U i = warp; i < count; i += blockDim.y) {
        const U u = missing[i];
        float mine = CUDART_INF_F;
        for (U j = 0; j < keep; ++j) {
            const float d = distance(a, u, b, panel[j], dim, stride, offset);
            if (lane == j)
                mine = d;
        }
        U rank = 0;
        for (U j = 0; j < keep; ++j) {
            const float other = __shfl_sync(0xffffffff, mine, j);
            rank += other < mine || (other == mine && j < lane);
        }
        if (lane < keep) {
            const size_t slot = size_t(u) * MergeConfig::history + rank;
            cross[slot] = panel[lane];
            distances[slot] = mine;
        }
        if (lane == 0)
            width[u] = keep;
    }
}

static void complete_seedless_rows(const U* perm, U groups, U seed, Q* sort_scratch,
                                   BuildStats& stats) {
    // The radix keys are dead. Even a single key has room for both 32-bit counts.
    U* totals = reinterpret_cast<U*>(sort_scratch);
    ck(cudaMemsetAsync(totals, 0, 2 * sizeof(U)));
    seed_pure_leaves<<<groups, dim3(32, 4)>>>(s.a, s.b, s.ns, s.n, s.dim, s.stride, s.offset,
                                             perm, groups, seed, s.cross, s.cd, s.width, totals);
    U host[2];
    ck(cudaMemcpy(host, totals, sizeof(host), cudaMemcpyDeviceToHost));
    stats.seed_fallback_rows = host[0];
    stats.seed_fallback_leaves = host[1];
    stats.seed_fallback_pairs = Q(host[0]) * std::min(U(MergeConfig::active), s.n - s.ns);
}
