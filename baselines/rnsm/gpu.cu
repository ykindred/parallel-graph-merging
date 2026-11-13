#include "gpu_api.hpp"
#include <cuda_runtime.h>
#include <thrust/device_ptr.h>
#include <thrust/sort.h>
#include <thrust/binary_search.h>
#include <thrust/iterator/counting_iterator.h>
#include <stdexcept>
#include <iostream>
#include <chrono>
#include <vector>
#include <algorithm>
#include <cstdlib>
using U = unsigned;
using Q = unsigned long long;
static void ck(cudaError_t e) {
    if (e != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(e));
}
using Clock = std::chrono::steady_clock;
static double elapsed(Clock::time_point t) {
    return std::chrono::duration<double>(Clock::now() - t).count();
}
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
__device__ bool visit(U *hash, U v, int &error) {
    U i = (v * 2654435761u) & 8191;
    for (int p = 0; p < 8192; ++p) {
        if (hash[i] == v)
            return false;
        if (hash[i] == ~0u) {
            hash[i] = v;
            return true;
        }
        i = (i + 1) & 8191;
    }
    error = 1;
    return false;
}
// 同一 warp 协作计算距离；两个二叉堆保留官方 CompareByFirst 及 libstdc++ 堆的平局处理。
template <bool HASH, int DIMCAP>
__global__ void searches_cta(const char *a, const char *b, U nq, int dim, int stride, int offset,
                             const U *jobs, const U *seeds, U count, int beam, int kind,
                             const U *parent, const U *pivot_results, U *out, float *dout, Q *stats,
                             int *err) {
    U task = blockIdx.x, u = kind == 2 ? task : jobs[task];
    int tid = threadIdx.x;
    __shared__ U visited[HASH ? 8192 : 1], nodes[64], fresh[64], current, degree;
    __shared__ Pair top[64], frontier[1024];
    __shared__ int nt, nf, error, stop;
    __shared__ float bound, ds[64], query[DIMCAP];
    __shared__ Q dc, exp;
    if (HASH)
        for (int i = tid; i < 8192; i += 128)
            visited[i] = ~0u;
    for (int z = tid; z < dim; z += 128)
        query[z] = *(const float *)(a + size_t(u) * stride + offset + z * 4);
    if (!tid) {
        nt = nf = error = 0;
        dc = exp = 0;
        degree = kind == 1 ? 40 : 1;
    }
    __syncthreads();
    if (!tid)
        for (U j = 0; j < degree; ++j) {
            nodes[j] = kind == 2 ? u
                                 : (kind == 1 ? pivot_results[size_t(parent[task]) * 40 + j]
                                              : seeds[task]);
            fresh[j] = HASH ? visit(visited, nodes[j], error) : 1;
        }
    __syncthreads();
    int team = tid / 8, lane = tid % 8;
    for (int j = team; j < 64; j += 16) {
        float d = 0;
        if (j < degree && fresh[j] && kind != 2) {
            const float *x = (const float *)(b + size_t(nodes[j]) * stride + offset);
            for (int z = lane; z < dim; z += 8) {
                float v = query[z] - x[z];
                d += v * v;
            }
        }
        for (int delta = 4; delta; delta /= 2)
            d += __shfl_down_sync(0xffu << ((tid % 32) & ~7u), d, delta, 8);
        if (!lane)
            ds[j] = d;
    }
    __syncthreads();
    if (!tid) {
        for (U j = 0; j < degree; ++j)
            if (fresh[j]) {
                dc += kind != 2;
                push(top, nt, {ds[j], nodes[j]});
                push(frontier, nf, {-ds[j], nodes[j]});
            }
        while (nt > beam)
            pop(top, nt);
        bound = top[0].d;
    }
    __syncthreads();
    for (int steps = 0; steps < 4096; ++steps) {
        if (!tid) {
            stop = error || !nf || -frontier[0].d > bound;
            if (!stop) {
                current = pop(frontier, nf).id;
                const U *row = (const U *)(b + size_t(current) * stride);
                degree = row[0] & 65535u;
                ++exp;
                for (U j = 0; j < degree; ++j) {
                    nodes[j] = row[j + 1];
                    fresh[j] = HASH ? visit(visited, nodes[j], error) : 1;
                }
            }
        }
        __syncthreads();
        bool done = stop;
        __syncthreads();
        if (done)
            break;
        for (int j = team; j < 64; j += 16) {
            float d = 0;
            if (j < degree && fresh[j]) {
                const float *x = (const float *)(b + size_t(nodes[j]) * stride + offset);
                for (int z = lane; z < dim; z += 8) {
                    float v = query[z] - x[z];
                    d += v * v;
                }
            }
            for (int delta = 4; delta; delta /= 2)
                d += __shfl_down_sync(0xffu << ((tid % 32) & ~7u), d, delta, 8);
            if (!lane)
                ds[j] = d;
        }
        __syncthreads();
        if (!tid) {
            for (U j = 0; j < degree; ++j)
                if (fresh[j]) {
                    ++dc;
                    float d = ds[j];
                    U id = nodes[j];
                    if (nt < beam || bound > d) {
                        bool duplicate = false;
                        if (!HASH)
                            for (int k = 0; k < nt; ++k)
                                duplicate |= top[k].id == id;
                        if (duplicate)
                            continue;
                        if (nf >= 1023)
                            error = 2;
                        else {
                            push(frontier, nf, {-d, id});
                            push(top, nt, {d, id});
                            if (nt > beam)
                                pop(top, nt);
                            bound = top[0].d;
                        }
                    }
                }
            if (steps == 4095)
                error = 3;
        }
        __syncthreads();
    }
    if (!tid) {
        if (error)
            atomicMax(err, error);
        if (nt != beam)
            atomicMax(err, 4);
        int width = kind == 2 ? 3 : 40;
        for (int j = 0; nt; ++j) {
            auto x = pop(top, nt);
            out[size_t(u) * width + j] = x.id;
            if (dout)
                dout[size_t(u) * width + j] = x.d;
        }
        stats[task * 2] = dc;
        stats[task * 2 + 1] = exp;
    }
}
template <bool HASH>
static void dispatch_searches(const char *a, const char *b, U nq, int dim, int stride, int offset,
                              const U *jobs, const U *seeds, U count, int beam, int kind,
                              const U *parent, const U *pivot_results, U *out, float *dout,
                              Q *stats, int *err) {
    if (!count)
        return;
    if (dim <= 256)
        searches_cta<HASH, 256><<<count, 128>>>(a, b, nq, dim, stride, offset, jobs, seeds, count,
                                                beam, kind, parent, pivot_results, out, dout, stats,
                                                err);
    else
        searches_cta<HASH, 1024><<<count, 128>>>(a, b, nq, dim, stride, offset, jobs, seeds, count,
                                                 beam, kind, parent, pivot_results, out, dout,
                                                 stats, err);
}
struct State {
    char *a = nullptr, *b = nullptr;
    U ns, n, dim, stride, offset;
    U *cross = nullptr, *width = nullptr;
    float *cd = nullptr;
    std::vector<void *> alloc;
    size_t bytes = 0, peak = 0;
};
static State s;
template <class T> T *alloc(size_t n) {
    T *p = nullptr;
    ck(cudaMalloc(&p, n * sizeof(T)));
    s.alloc.push_back(p);
    s.bytes += n * sizeof(T);
    s.peak = std::max(s.peak, s.bytes);
    return p;
}
template <class T> void upload(T *p, const T *q, size_t n) {
    ck(cudaMemcpy(p, q, n * sizeof(T), cudaMemcpyHostToDevice));
}
static void check(int *err) {
    int e;
    ck(cudaMemcpy(&e, err, 4, cudaMemcpyDeviceToHost));
    if (e)
        throw std::runtime_error("GPU capacity/iteration violation " + std::to_string(e));
}
void rn_init() {
    ck(cudaFree(0));
}
void rn_prepare(const char *a, const char *b, U ns, U nt, U dim, U stride, U offset) {
    if (!dim || dim > 1024)
        throw std::runtime_error("GPU dimension outside supported range 1..1024");
    auto t = Clock::now();
    std::cout << "GPU_VISITED " << (std::getenv("RN_GPU_HASH") ? "hash" : "top") << '\n';
    s.ns = ns;
    s.n = ns + nt;
    s.dim = dim;
    s.stride = stride;
    s.offset = offset;
    s.a = alloc<char>(size_t(ns) * stride);
    s.b = alloc<char>(size_t(nt) * stride);
    upload(s.a, a, size_t(ns) * stride);
    upload(s.b, b, size_t(nt) * stride);
    s.cross = alloc<U>(size_t(ns) * 40);
    s.cd = alloc<float>(size_t(ns) * 40);
    s.width = alloc<U>(ns);
    std::cout << "GPU_UPLOAD " << elapsed(t) << '\n';
}
void rn_self(U *out) {
    auto t = Clock::now();
    U *near = alloc<U>(size_t(s.ns) * 3);
    Q *stats = alloc<Q>(size_t(s.ns) * 2);
    int *err = alloc<int>(1);
    ck(cudaMemset(err, 0, 4));
    if (std::getenv("RN_GPU_HASH"))
        dispatch_searches<true>(s.a, s.a, s.ns, s.dim, s.stride, s.offset, nullptr, nullptr, s.ns,
                                3, 2, nullptr, nullptr, near, nullptr, stats, err);
    else
        dispatch_searches<false>(s.a, s.a, s.ns, s.dim, s.stride, s.offset, nullptr, nullptr, s.ns,
                                 3, 2, nullptr, nullptr, near, nullptr, stats, err);
    ck(cudaDeviceSynchronize());
    check(err);
    ck(cudaMemcpy(out, near, size_t(s.ns) * 3 * 4, cudaMemcpyDeviceToHost));
    std::vector<Q> counts(size_t(s.ns) * 2);
    ck(cudaMemcpy(counts.data(), stats, counts.size() * 8, cudaMemcpyDeviceToHost));
    Q nd = 0, ex = 0;
    for (U i = 0; i < s.ns; ++i) {
        nd += counts[i * 2];
        ex += counts[i * 2 + 1];
    }
    std::cout << "GPU_SELF " << elapsed(t) << ' ' << nd << ' ' << ex << '\n';
}
void rn_cross(const U *piv, const U *land, U np, const U *follow, const U *parent, U nf, U *out,
              float *dout, bool copy) {
    U *jobs = alloc<U>(std::max(np, nf));
    U *entries = alloc<U>(std::max(np, nf));
    Q *stats = alloc<Q>(size_t(std::max(np, nf)) * 2);
    int *err = alloc<int>(1);
    ck(cudaMemset(err, 0, 4));
    std::vector<U> width(s.ns, 10);
    for (U i = 0; i < np; ++i)
        width[piv[i]] = 40;
    upload(s.width, width.data(), s.ns);
    auto t = Clock::now();
    upload(jobs, piv, np);
    upload(entries, land, np);
    if (std::getenv("RN_GPU_HASH"))
        dispatch_searches<true>(s.a, s.b, s.ns, s.dim, s.stride, s.offset, jobs, entries, np, 40, 0,
                                nullptr, nullptr, s.cross, s.cd, stats, err);
    else
        dispatch_searches<false>(s.a, s.b, s.ns, s.dim, s.stride, s.offset, jobs, entries, np, 40,
                                 0, nullptr, nullptr, s.cross, s.cd, stats, err);
    ck(cudaDeviceSynchronize());
    check(err);
    double pivot = elapsed(t);
    std::vector<Q> stat(np * 2);
    ck(cudaMemcpy(stat.data(), stats, np * 16, cudaMemcpyDeviceToHost));
    Q nd = 0, ex = 0;
    for (U i = 0; i < np; ++i) {
        nd += stat[i * 2];
        ex += stat[i * 2 + 1];
    }
    std::cout << "GPU_PIVOT " << pivot << ' ' << nd << ' ' << ex << '\n';
    t = Clock::now();
    upload(jobs, follow, nf);
    upload(entries, parent, nf);
    if (std::getenv("RN_GPU_HASH"))
        dispatch_searches<true>(s.a, s.b, s.ns, s.dim, s.stride, s.offset, jobs, nullptr, nf, 10, 1,
                                entries, s.cross, s.cross, s.cd, stats, err);
    else
        dispatch_searches<false>(s.a, s.b, s.ns, s.dim, s.stride, s.offset, jobs, nullptr, nf, 10,
                                 1, entries, s.cross, s.cross, s.cd, stats, err);
    ck(cudaDeviceSynchronize());
    check(err);
    double follower = elapsed(t);
    stat.resize(nf * 2);
    ck(cudaMemcpy(stat.data(), stats, nf * 16, cudaMemcpyDeviceToHost));
    nd = 0;
    ex = 0;
    for (U i = 0; i < nf; ++i) {
        nd += stat[i * 2];
        ex += stat[i * 2 + 1];
    }
    std::cout << "GPU_FOLLOWER " << follower << ' ' << nd << ' ' << ex << '\n';
    t = Clock::now();
    if (copy) {
        ck(cudaMemcpy(out, s.cross, size_t(s.ns) * 40 * 4, cudaMemcpyDeviceToHost));
        ck(cudaMemcpy(dout, s.cd, size_t(s.ns) * 40 * 4, cudaMemcpyDeviceToHost));
    }
    std::cout << "GPU_CANDIDATE_COPY " << elapsed(t) << '\n';
}
void rn_release() {
    std::cout << "GPU_BYTES " << s.peak << '\n';
    for (void *p : s.alloc)
        ck(cudaFree(p));
    s = State{};
}
