struct Pair {
    float d;
    U id;
};
__device__ void push(Pair *a, int &n, Pair v) {
    int hole = n++;
    while (hole > 0) {
        int parent = (hole - 1) / 2;
        if (!(a[parent].d < v.d))
            break;
        a[hole] = a[parent];
        hole = parent;
    }
    a[hole] = v;
}
__device__ Pair pop(Pair *a, int &n) {
    Pair root = a[0], value = a[--n];
    if (!n)
        return root;
    int hole = 0, child = 2;
    while (child < n) {
        if (a[child].d < a[child - 1].d)
            --child;
        a[hole] = a[child];
        hole = child;
        child = 2 * (hole + 1);
    }
    if (child == n) {
        a[hole] = a[child - 1];
        hole = child - 1;
    }
    while (hole > 0) {
        int parent = (hole - 1) / 2;
        if (!(a[parent].d < value.d))
            break;
        a[hole] = a[parent];
        hole = parent;
    }
    a[hole] = value;
    return root;
}
__device__ float warp_sum(float sum) {
    for (int d = 16; d; d /= 2)
        sum += __shfl_down_sync(0xffffffff, sum, d);
    return __shfl_sync(0xffffffff, sum, 0);
}
__device__ float distance(const char *a, U u, const char *b, U v, int dim, int stride, int offset) {
    const float *x = (const float *)(a + size_t(u) * stride + offset);
    const float *y = (const float *)(b + size_t(v) * stride + offset);
    float sum = 0;
    for (int j = threadIdx.x; j < dim; j += 32) {
        float d = x[j] - y[j];
        sum += d * d;
    }
    return warp_sum(sum);
}
__device__ const char *data_source(const char *a, const char *b, U id, U ns, U &local) {
    local = id < ns ? id : id - ns;
    return id < ns ? a : b;
}
__device__ float all_distance(const char *a, const char *b, U u, U v, U ns, int dim, int stride,
                              int offset) {
    U x, y;
    const char *pa = data_source(a, b, u, ns, x);
    const char *pb = data_source(a, b, v, ns, y);
    return distance(pa, x, pb, y, dim, stride, offset);
}
__device__ const float *point_vector(const char *a, const char *b, U id, U ns, int stride,
                                     int offset) {
    U local;
    const char *row = data_source(a, b, id, ns, local);
    return reinterpret_cast<const float *>(row + size_t(local) * stride + offset);
}

// One warp tests this candidate against successive witnesses in their original order.
// Up to 128 coordinates fit in four registers per lane.
struct PruningCandidate {
    const float *point;
    float coordinates[4];

    __device__ PruningCandidate(const float *v, int dim) : point(v) {
        if (dim <= 128) {
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                int j = threadIdx.x + 32 * k;
                coordinates[k] = j < dim ? point[j] : 0.0f;
            }
        }
    }

    __device__ float distance_to(const float *witness, int dim) const {
        float sum = 0;
        if (dim <= 128) {
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                int j = threadIdx.x + 32 * k;
                if (j < dim) {
                    float delta = coordinates[k] - witness[j];
                    sum += delta * delta;
                }
            }
        } else {
            for (int j = threadIdx.x; j < dim; j += 32) {
                float delta = point[j] - witness[j];
                sum += delta * delta;
            }
        }
        return warp_sum(sum);
    }
};
__device__ void sort_pairs(Pair *p, int n) {
    for (int i = 1; i < n; ++i) {
        Pair v = p[i];
        int j = i;
        while (j > 0 && (p[j - 1].d > v.d || (p[j - 1].d == v.d && p[j - 1].id < v.id))) {
            p[j] = p[j - 1];
            --j;
        }
        p[j] = v;
    }
}
template <int MAXPOOL>
__global__ void forward(const char *a, const char *b, U ns, int dim, int stride, int offset,
                        const U *cross, const float *cd, const U *width, U *rows, Q *keys, Q *stats,
                        ForwardOcclusion rule, U pitch, U limit, bool cross_only=false,U cap=32) {
    U u = blockIdx.x;
    __shared__ Pair cand[64 + MAXPOOL], chosen[64], heap[64];
    __shared__ int n, selected, hn;
    __shared__ Q work;
    U old = *(const U *)(a + size_t(u) * stride) & 65535u;
    if (!threadIdx.x) {
        n = min(width[u], limit) + old;
        selected = 0;
        work = 0;
        for (U j = 0; j < min(width[u], limit); ++j)
            cand[j] = {cd[size_t(u) * pitch + j], cross[size_t(u) * pitch + j] + ns};
    }
    __syncwarp();
    for (U j = 0; j < old; ++j) {
        U v = ((const U *)(a + size_t(u) * stride))[j + 1];
        float d = distance(a, u, a, v, dim, stride, offset);
        if (!threadIdx.x) {
            cand[min(width[u], limit) + j] = {d, v};
            ++work;
        }
    }
    __syncwarp();
    if (!threadIdx.x) {
        if (n < int(cap)) {
            selected = n;
            for (int j = 0; j < n; ++j)
                chosen[j] = cand[j];
        } else
            sort_pairs(cand, n);
    }
    __syncwarp();
    for (int j = 0; j < n && n >= int(cap); ++j) {
        if (selected >= int(cap))
            break;
        PruningCandidate candidate(point_vector(a, b, cand[j].id, ns, stride, offset), dim);
        int good = 1;
        for (int k = 0; k < selected; ++k) {
            float d =
                candidate.distance_to(point_vector(a, b, chosen[k].id, ns, stride, offset), dim);
            if (!threadIdx.x)
                ++work;
            if (rule.rejects(d, cand[j].d)) {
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
        rows[size_t(u) * 65] = selected;
        for (int j = 0; j < 32; ++j) {
            if (j < selected) {
                U v = pop(heap, hn).id;
                rows[size_t(u) * 65 + j + 1] = v;
                keys[size_t(u) * 32 + j] = cross_only && v<ns ? ~Q(0) : (Q(v) << 32) | u;
            } else
                keys[size_t(u) * 32 + j] = ~Q(0);
        }
        stats[u] = work;
    }
}
