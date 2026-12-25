// Independent diagnostics; enabled only in audit runs, never formal timing.
__global__ void audit_proposals(const char *a, const char *b, U ns, U stride, Pool old,
                                const U *flags, Q *unique,const U *source_ids, const U *native_graph = nullptr) {
    U u = blockIdx.x;
    int tid = threadIdx.x;
    __shared__ U expansion[2], ids[256];
    if (!tid) {
        expansion[0] = expansion[1] = ~0u;
        int count = 0;
        for (int j = 0; j < 8 && count < 2; ++j)
            if (j < int(old.w[u]) && !(flags[u] & (1u << j)))
                expansion[count++] = old.id[size_t(u) * old.pitch + j];
    }
    __syncthreads();
    U value[2];
    const U *row = reinterpret_cast<const U *>(a + size_t(u) * stride);
    for (int i = 0; i < 2; ++i) {
        int z = 2 * tid + i;
        U v = ~0u;
        if (z < 8) {
            if (z < int(old.w[u]))
                v = old.id[size_t(u) * old.pitch + z];
        } else if (z < 136) {
            U parent = expansion[(z - 8) / 64], j = (z - 8) % 64;
            if (parent != ~0u) {
                if (native_graph)
                    v = native_graph[size_t(parent) * 64 + j];
                else {
                    const U *r = reinterpret_cast<const U *>(b + size_t(parent) * stride);
                    if (j < (r[0] & 65535u))
                        v = r[j + 1];
                }
            }
        } else if (z < 200) {
            U k = (z - 136) / 8, j = (z - 136) % 8, deg = row[0] & 65535u;
            if (k < deg) {
                U parent = source_ids ? source_ids[size_t(u)*8+k] : row[deg-k];
                if (j < old.w[parent] && (flags[parent] & (1u << (8+j))))
                    v = old.id[size_t(parent) * old.pitch + j];
            }
        }
        value[i] = v;
    }
    using Sort = cub::BlockRadixSort<U, 128, 2>;
    __shared__ typename Sort::TempStorage temp;
    Sort(temp).Sort(value);
    __syncthreads();
    for (int i = 0; i < 2; ++i)
        ids[2 * tid + i] = value[i];
    __syncthreads();
    U count = 0;
    for (int i = 0; i < 2; ++i) {
        int z = 2 * tid + i;
        count += ids[z] != ~0u && (z == 0 || ids[z] != ids[z - 1]);
    }
    for (int delta = 16; delta; delta /= 2)
        count += __shfl_down_sync(0xffffffffu, count, delta);
    __shared__ U warp[4];
    if (tid % 32 == 0)
        warp[tid / 32] = count;
    __syncthreads();
    if (!tid)
        unique[u] = warp[0] + warp[1] + warp[2] + warp[3];
}
__global__ void audit_history(Pool old, Pool current, U ns, U nt, bool first, Q *added,
                              int *error) {
    U u = blockIdx.x * blockDim.x + threadIdx.x;
    if (u >= ns)
        return;
    U changes = 0;
    U width = current.w[u];
    if (width > 40) {
        atomicAdd(error, 1);
        return;
    }
    for (U j = 0; j < width; ++j) {
        U v = current.id[size_t(u) * 40 + j];
        float d = current.d[size_t(u) * 40 + j];
        if (v >= nt || !isfinite(d) || d < 0)
            atomicAdd(error, 1);
        for (U k = 0; k < j; ++k)
            if (v == current.id[size_t(u) * 40 + k])
                atomicAdd(error, 1);
        bool seen = false;
        if (!first)
            for (U k = 0; k < old.w[u]; ++k)
                seen |= v == old.id[size_t(u) * 40 + k];
        changes += !seen;
    }
    added[u] = changes;
}
