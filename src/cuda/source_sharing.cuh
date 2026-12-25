// Ordering a native row is optional. The selected IDs live separately from the input graph.
__global__ void nearest_sources(const char *a, U ns, U dim, U stride, U offset, U keep, U *output) {
    const U u = blockIdx.x, lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const U *row = reinterpret_cast<const U *>(a + size_t(u) * stride);
    const float *q = reinterpret_cast<const float *>(a + size_t(u) * stride + offset);
    const U degree = row[0] & 65535u;
    __shared__ float scores[64];
    for (U i = warp; i < degree; i += 4) {
        const float *v = reinterpret_cast<const float *>(a + size_t(row[i + 1]) * stride + offset);
        float d = 0;
        for (U j = lane; j < dim; j += 32) {
            float z = q[j] - v[j];
            d += z * z;
        }
        for (U step = 16; step; step /= 2)
            d += __shfl_down_sync(~0u, d, step);
        if (!lane)
            scores[i] = d;
    }
    __syncthreads();
    if (!threadIdx.x)
        for (U k = 0; k < min(keep, degree); ++k) {
            U best = 0;
            for (U j = 1; j < degree; ++j)
                if (scores[j] < scores[best] ||
                    (scores[j] == scores[best] && row[j + 1] < row[best + 1]))
                    best = j;
            output[size_t(u) * 8 + k] = row[best + 1];
            scores[best] = CUDART_INF_F;
        }
}
static U *prepare_source_sharing(const MergeConfig &config) {
    if (config.source_sharing != SourceSharing::nearest || !config.source_neighbors)
        return nullptr;
    U *result = alloc<U>(size_t(s.ns) * 8);
    nearest_sources<<<s.ns, 128>>>(s.a, s.ns, s.dim, s.stride, s.offset, config.source_neighbors,
                                   result);
    ck(cudaGetLastError());
    return result;
}
