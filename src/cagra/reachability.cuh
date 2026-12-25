// The physical CAGRA result is a directed, fixed-width graph. Certify entry zero on device.
__global__ void visit_frontier(const U *graph, U *queue, U lo, U hi, U level, U *depth, U *tail) {
    U at = lo + (blockIdx.x * blockDim.x + threadIdx.x) / 32, lane = threadIdx.x % 32;
    if (at >= hi)
        return;
    U u = queue[at];
    for (U j = lane; j < 64; j += 32) {
        U v = graph[size_t(u) * 64 + j];
        if (atomicCAS(depth + v, ~0u, level) == ~0u)
            queue[atomicAdd(tail, 1u)] = v;
    }
}
__global__ void tree_parents(const U *graph, const U *queue, U lo, U hi, const U *depth, U *parent,
                             U floor) {
    U at = lo + (blockIdx.x * blockDim.x + threadIdx.x) / 32, lane = threadIdx.x % 32;
    if (at >= hi)
        return;
    U u = queue[at];
    for (U j = lane; j < 64; j += 32) {
        U v = graph[size_t(u) * 64 + j];
        if (depth[v] > floor && depth[v] == depth[u] + 1)
            atomicMin(parent + v, u);
    }
}
__global__ void count_children(const U *queue, U lo, U hi, const U *parent, U *children) {
    U i = lo + blockIdx.x * blockDim.x + threadIdx.x;
    if (i < hi)
        atomicAdd(children + parent[queue[i]], 1u);
}
struct MissingDepth {
    const U *depth;
    __device__ bool operator()(U u) const {
        return depth[u] == ~0u;
    }
};
struct HasSlot {
    const U *depth, *children;
    __device__ bool operator()(U u) const {
        return depth[u] != ~0u && children[u] < 64;
    }
};
__device__ const float *output_vector(View a, View b, U u) {
    return u < a.size ? a.vectors + size_t(u) * a.vector_stride
                      : b.vectors + size_t(u - a.size) * b.vector_stride;
}
__device__ float output_distance(View a, View b, U u, U v) {
    auto x = output_vector(a, b, u), y = output_vector(a, b, v);
    float d = 0;
    for (U i = 0; i < a.dimension; ++i) {
        float z = x[i] - y[i];
        d += z * z;
    }
    return d;
}
// Only disconnected outputs enter this kernel. Replace a non-tree arc at the selected donor.
__global__ void attach_component(View a, View b, U *graph, U *depth, U *parent, U *children,
                                 U *queue, U *tail, U v, U fallback, U level) {
    U source = fallback;
    float best = output_distance(a, b, v, source);
    for (U j = 0; j < 64; ++j) {
        U u = graph[size_t(v) * 64 + j];
        if (depth[u] == ~0u || children[u] >= 64)
            continue;
        float d = output_distance(a, b, v, u);
        if (d < best || (d == best && u < source)) {
            best = d;
            source = u;
        }
    }
    U *row = graph + size_t(source) * 64, slot = 64;
    float far = -1;
    for (U j = 0; j < 64; ++j)
        if (parent[row[j]] != source) {
            float d = output_distance(a, b, source, row[j]);
            if (d > far) {
                far = d;
                slot = j;
            }
        }
    if (slot == 64)
        return;
    row[slot] = v;
    ++children[source];
    parent[v] = source;
    depth[v] = level;
    queue[(*tail)++] = v;
}
void connect_device(View a, View b, U *graph, BuildStats &st) {
    const double begin = now();
    const U n = a.size + b.size, entry = 0;
    U *depth = alloc<U>(n), *queue = alloc<U>(n), *tail = alloc<U>(1);
    ck(cudaMemset(depth, 0xff, n * sizeof(U)));
    ck(cudaMemset(depth + entry, 0, sizeof(U)));
    U hi = 1, lo = 0, level = 0;
    ck(cudaMemcpy(queue, &entry, sizeof(U), cudaMemcpyHostToDevice));
    ck(cudaMemcpy(tail, &hi, sizeof(U), cudaMemcpyHostToDevice));
    auto flood = [&] {
        while (lo < hi) {
            visit_frontier<<<(hi - lo + 3) / 4, 128>>>(graph, queue, lo, hi, ++level, depth, tail);
            ck(cudaGetLastError());
            lo = hi;
            ck(cudaMemcpy(&hi, tail, sizeof(U), cudaMemcpyDeviceToHost));
        }
    };
    flood();
    st.reachable_before = hi;
    if (hi < n) {
        U *parent = alloc<U>(n), *children = alloc<U>(n);
        ck(cudaMemset(parent, 0xff, n * sizeof(U)));
        ck(cudaMemset(children, 0, n * sizeof(U)));
        auto protect = [&](U first, U floor) {
            tree_parents<<<(hi - first + 3) / 4, 128>>>(graph, queue, first, hi, depth, parent,
                                                        floor);
            if (first + 1 < hi)
                count_children<<<(hi - first + 126) / 128, 128>>>(queue, first + 1, hi, parent,
                                                                  children);
            ck(cudaGetLastError());
        };
        protect(0, 0);
        auto it = thrust::make_counting_iterator<U>(0);
        U start = 0;
        while (hi < n) {
            U v = *thrust::find_if(thrust::device, it + start, it + n, MissingDepth{depth});
            U donor = *thrust::find_if(thrust::device, it, it + n, HasSlot{depth, children});
            if (v >= n || donor >= n)
                throw std::logic_error("no bounded CAGRA reachability attachment");
            const U first = hi, floor = ++level;
            attach_component<<<1, 1>>>(a, b, graph, depth, parent, children, queue, tail, v, donor,
                                       floor);
            ck(cudaGetLastError());
            ck(cudaMemcpy(&hi, tail, sizeof(U), cudaMemcpyDeviceToHost));
            if (hi != first + 1)
                throw std::logic_error("no removable CAGRA non-tree edge");
            flood();
            protect(first, floor);
            ++st.repair_edges;
            ++st.replaced_edges;
            start = v + 1;
        }
    }
    ck(cudaDeviceSynchronize());
    st.connectivity_seconds = now() - begin;
}
