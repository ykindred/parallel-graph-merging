__global__ void boundaries(const Q *keys, size_t count, U n, U *starts) {
    U u = blockIdx.x * blockDim.x + threadIdx.x;
    if (u > n)
        return;
    Q target = Q(u) << 32;
    size_t lo = 0, hi = count;
    while (lo < hi) {
        size_t mid = (lo + hi) / 2;
        if (keys[mid] < target)
            lo = mid + 1;
        else
            hi = mid;
    }
    starts[u] = lo;
}
__global__ void reverse_queued(const char *a, const char *b, U ns, U n, int dim, int stride,
                               int offset, const U *fwd, const Q *keys, const U *starts, U *out,
                               Q *stats, int *err, const U *labels, const U *queue, bool sparse) {
    U slot = queue ? queue[blockIdx.x] : blockIdx.x,
      u = (!sparse || slot < ns) ? slot : labels[slot - ns];
    __shared__ Pair cand[2048], chosen[64], heap[64];
    __shared__ int count, selected, hn, overflow;
    __shared__ Q work;
    if (!threadIdx.x) {
        count = 0;
        selected = 0;
        work = 0;
        overflow = 0;
        const U *base = u < ns ? fwd + size_t(u) * 65 : (const U *)(b + size_t(u - ns) * stride);
        U old = base[0] & 65535u;
        for (U j = 0; j < old; ++j)
            cand[count++] = {0, base[j + 1] + (u < ns ? 0 : ns)};
        for (U j = starts[slot]; j < starts[slot + 1]; ++j) {
            U v = U(keys[j]);
            bool seen = false;
            for (U k = 0; k < old; ++k)
                seen |= cand[k].id == v;
            if (!seen) {
                if (count == 2048) {
                    overflow = 1;
                    break;
                }
                cand[count++] = {0, v};
            }
        }
    }
    __syncwarp();
    if (overflow) {
        if (!threadIdx.x) {
            out[size_t(slot) * 65] = ~0u;
            stats[slot] = 0;
        }
        return;
    }
    if (count <= 64) {
        if (!threadIdx.x) {
            out[size_t(slot) * 65] = count;
            for (int j = 0; j < count; ++j)
                out[size_t(slot) * 65 + j + 1] = cand[j].id;
            stats[slot] = 0;
        }
        return;
    }
    for (int j = 0; j < count; ++j) {
        float d = all_distance(a, b, u, cand[j].id, ns, dim, stride, offset);
        if (!threadIdx.x) {
            cand[j].d = d;
            ++work;
        }
    }
    __syncwarp();
    if (!threadIdx.x)
        sort_pairs(cand, count);
    __syncwarp();
    for (int j = 0; j < count; ++j) {
        if (selected >= 64)
            break;
        PruningCandidate candidate(point_vector(a, b, cand[j].id, ns, stride, offset), dim);
        int good = 1;
        for (int k = 0; k < selected; ++k) {
            float d =
                candidate.distance_to(point_vector(a, b, chosen[k].id, ns, stride, offset), dim);
            if (!threadIdx.x)
                ++work;
            if (d < cand[j].d) {
                good = 0;
                break;
            }
        }
        if (good && !threadIdx.x)
            chosen[selected++] = cand[j];
        __syncwarp();
    }
    if (!threadIdx.x) {
        hn = 0;
        for (int j = 0; j < selected; ++j)
            push(heap, hn, chosen[j]);
        out[size_t(slot) * 65] = selected;
        for (int j = 0; j < selected; ++j)
            out[size_t(slot) * 65 + j + 1] = pop(heap, hn).id;
        stats[slot] = work;
    }
}
// Sorted incoming keys include all A proposals followed by the padding sentinel.
struct BHead {
    const Q *keys;
    U ns;
    __device__ bool operator()(U i) const {
        Q here = keys[i];
        U u = here >> 32;
        return here != ~Q(0) && u >= ns && (i == 0 || (keys[i - 1] >> 32) != u);
    }
};
__device__ U lower_target(const Q *keys, U count, Q target) {
    U lo = 0, hi = count;
    while (lo < hi) {
        U m = lo + (hi - lo) / 2;
        if (keys[m] < target)
            lo = m + 1;
        else
            hi = m;
    }
    return lo;
}
__global__ void active_ranges(const Q *keys, U count, U ns, U n, const U *heads, U active,
                              U *bounds, U *labels) {
    U slot = blockIdx.x * blockDim.x + threadIdx.x;
    if (slot > active)
        return;
    if (slot == active)
        bounds[slot] = lower_target(keys, count, Q(n) << 32);
    else if (slot < ns)
        bounds[slot] = lower_target(keys, count, Q(slot) << 32);
    else {
        U head = heads[slot - ns];
        bounds[slot] = head;
        labels[slot - ns] = keys[head] >> 32;
    }
}
// Most destination rows need only a stable union. Queue a row exactly when its
// distinct union exceeds capacity, then let the original greedy rule process it.
__global__ void union_or_queue(const char *b, U ns, int stride, const U *fwd, const Q *keys,
                               const U *bounds, const U *labels, bool sparse, U active, U *rows,
                               U *queue, U *tail, Q *stats) {
    U slot = (blockIdx.x * blockDim.x + threadIdx.x) / 32, lane = threadIdx.x % 32;
    if (slot >= active)
        return;
    U u = (sparse && slot >= ns) ? labels[slot - ns] : slot;
    const U *from = u < ns ? fwd + size_t(u) * 65 : (const U *)(b + size_t(u - ns) * stride);
    U old = from[0] & 65535u, lo = bounds[slot], hi = bounds[slot + 1], length = old;
    U *out = rows + size_t(slot) * 65;
    if (!lane)
        stats[slot] = 0;
    if (u >= ns && old + hi - lo > 64) {
        if (!lane)
            queue[atomicAdd(tail, 1u)] = slot;
        return;
    }
    for (U j = lane; j < old; j += 32)
        out[1 + j] = from[j + 1] + (u < ns ? 0 : ns);
    for (U base = lo; base < hi; base += 32) {
        bool fresh = base + lane < hi;
        U source = fresh ? U(keys[base + lane]) : 0;
        if (fresh && u < ns) {
            for (U j = 1; j <= old; ++j)
                if (from[j] == source) {
                    fresh = false;
                    break;
                }
        }
        U mask = __ballot_sync(0xffffffffu, fresh);
        U after = length + __popc(mask);
        if (after > 64) {
            if (!lane)
                queue[atomicAdd(tail, 1u)] = slot;
            return;
        }
        if (fresh) {
            U before = __popc(mask & ((1u << lane) - 1u));
            out[1 + length + before] = source;
        }
        length = after;
    }
    if (!lane)
        out[0] = length;
}
