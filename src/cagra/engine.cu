#include "../diagnostics.hpp"
#include "ggm/cagra.hpp"
#include <cub/warp/warp_merge_sort.cuh>
#include "../internal.hpp"
#include <algorithm>
#include <chrono>
#include <limits>
#include <unordered_set>
#include <vector>
#include <thrust/copy.h>
#include <thrust/find.h>
#include <thrust/reduce.h>
#include <thrust/execution_policy.h>
#include <thrust/sequence.h>
#include <thrust/device_ptr.h>
#include <thrust/sort.h>
#include <thrust/binary_search.h>
#include <thrust/iterator/counting_iterator.h>
#include <cub/block/block_radix_sort.cuh>
#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <math_constants.h>

namespace ggm::cagra {
namespace {
using U = unsigned;
using Q = unsigned long long;
void ck(cudaError_t e) {
    if (e != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(e));
}
struct Allocation {
    void *pointer;
    size_t bytes;
};
struct State {
    char *a = nullptr, *b = nullptr;
    const char *hosta = nullptr, *hostb = nullptr;
    U ns, n, dim, stride, offset;
    bool device_stat_sums = false;
    U *cross = nullptr, *width = nullptr;
    float *cd = nullptr;
    std::vector<Allocation> alloc;
    size_t bytes = 0, peak = 0;
};
static thread_local State s;
template <class T> T *alloc(size_t n) {
    T *p = nullptr;
    ck(cudaMalloc(&p, n * sizeof(T)));
    try {
        s.alloc.push_back({p, n * sizeof(T)});
    } catch (...) {
        cudaFree(p);
        throw;
    }
    s.bytes += n * sizeof(T);
    s.peak = std::max(s.peak, s.bytes);
    return p;
}
template <class T> void upload(T *p, const T *q, size_t n) {
    ck(cudaMemcpy(p, q, n * sizeof(T), cudaMemcpyHostToDevice));
}
void check(int *err) {
    int e;
    ck(cudaMemcpy(&e, err, 4, cudaMemcpyDeviceToHost));
    if (e)
        throw std::runtime_error("GPU capacity/iteration violation " + std::to_string(e));
}
Q sum_stats(Q *p, size_t n) {
    if (s.device_stat_sums) {
        auto first = thrust::device_pointer_cast(p);
        return thrust::reduce(thrust::device, first, first + n, Q{0});
    }
    std::vector<Q> x(n);
    ck(cudaMemcpy(x.data(), p, n * 8, cudaMemcpyDeviceToHost));
    Q z = 0;
    for (Q v : x)
        z += v;
    return z;
}
void release_workspace(const U *rows = nullptr, const U *labels = nullptr) {
    for (auto &block : s.alloc) {
        void *p = block.pointer;
        if (rows ? (p == rows || p == labels)
                 : (p == s.a || p == s.b || p == s.cross || p == s.cd || p == s.width))
            continue;
        ck(cudaFree(p));
        s.bytes -= block.bytes;
        block.pointer = nullptr;
    }
    s.alloc.erase(
        std::remove_if(s.alloc.begin(), s.alloc.end(), [](Allocation b) { return !b.pointer; }),
        s.alloc.end());
}
struct Arena {
    ~Arena() {
        for (auto p : s.alloc)
            if (p.pointer)
                cudaFree(p.pointer);
        s = State{};
    }
};
struct EventPair {
    cudaEvent_t begin, end;
    EventPair() {
        ck(cudaEventCreate(&begin));
        ck(cudaEventCreate(&end));
    }
    ~EventPair() {
        cudaEventDestroy(begin);
        cudaEventDestroy(end);
    }
    void start() {
        ck(cudaEventRecord(begin));
    }
    float stop() {
        ck(cudaEventRecord(end));
        ck(cudaEventSynchronize(end));
        float ms;
        ck(cudaEventElapsedTime(&ms, begin, end));
        return ms;
    }
};
// Reuse the frozen PGIM kernels without modifying the HNSW implementation.
// Working records contain a count, 64 native CAGRA neighbors, and FP32 vectors;
// they are not serialized HNSW indexes and contain no upper layers or labels.
#include "../cuda/pruning.cuh"
#include "../cuda/geometry.cuh"
#include "../cuda/partition.cuh"
#include "propagation.cuh"
#include "audit.cuh"

#define sparse_overflow historical_sparse_overflow
#include "../cuda/overflow.cuh"
#undef sparse_overflow
void sparse_overflow(const char *hosta, const char *hostb, U ns, U n, U dim, U stride, U offset,
                     const U *fwd, const Q *keys, const U *starts, U *out,
                     const std::vector<U> &labels, U active, bool sparse, BuildStats &st) {
    std::vector<char> a, b;
    bool needed = false;
    for (U i = 0; i < active; ++i)
        needed |= out[size_t(i) * 65] == ~0u;
    if (needed && !hosta) {
        a.resize(size_t(ns) * stride);
        b.resize(size_t(n - ns) * stride);
        ck(cudaMemcpy(a.data(), s.a, a.size(), cudaMemcpyDeviceToHost));
        ck(cudaMemcpy(b.data(), s.b, b.size(), cudaMemcpyDeviceToHost));
        hosta = a.data();
        hostb = b.data();
    }
    historical_sparse_overflow(hosta, hostb, ns, n, dim, stride, offset, fwd, keys, starts, out,
                               labels, active, sparse, st);
    st.fallback_download_bytes += a.size() + b.size();
}
#include "reachability.cuh"
#include "../cuda/receiver.cuh"
#include "../cuda/selection.cuh"
#include "receiver_bin.cuh"
#include "compact_pruning.cuh"
#include "selection.cuh"

uint64_t widths(U *ptr) {
    std::vector<U> h(s.ns);
    ck(cudaMemcpy(h.data(), ptr, h.size() * 4, cudaMemcpyDeviceToHost));
    uint64_t total = 0;
    for (U x : h)
        total += x;
    return total;
}
__global__ void round_totals(const Q *counts, const U *active, const U *history, U n, Q *partials) {
    U i = blockIdx.x * blockDim.x + threadIdx.x;
    Q a = i < n ? counts[i] : 0, b = i < n ? active[i] : 0, c = i < n ? history[i] : 0;
    for (int d = 16; d; d /= 2) {
        a += __shfl_down_sync(~0u, a, d);
        b += __shfl_down_sync(~0u, b, d);
        c += __shfl_down_sync(~0u, c, d);
    }
    if (!(threadIdx.x % 32)) {
        Q *out = partials + size_t(i / 32) * 3;
        out[0] = a;
        out[1] = b;
        out[2] = c;
    }
}
__global__ void pack_native_warps(View v, char *records, U stride);
__global__ void tile_target(View v, float4 *out) {
    U u = (blockIdx.x * blockDim.x + threadIdx.x) / 32, lane = threadIdx.x % 32;
    if (u >= v.size)
        return;
    U tile = lane / 8, within = lane % 8;
    const float *src = v.vectors + size_t(u) * v.vector_stride;
    float value[4];
#pragma unroll
    for (U k = 0; k < 4; ++k) {
        U j = tile * 32 + k * 8 + within;
        value[k] = j < v.dimension ? src[j] : 0.f;
    }
    out[size_t(u) * 32 + lane] = make_float4(value[0], value[1], value[2], value[3]);
}
void propagate_profile(const MergeConfig &c, Stats &st, bool audit, bool reduce,
                       View target) {
    Pool old{s.cross, s.cd, s.width, 40}, next = make_pool(40), hist = make_pool(40),
                                          nh = make_pool(40);
    U *flags = alloc<U>(s.ns);
    U *nf = alloc<U>(s.ns);
    Q *counts = alloc<Q>(s.ns);
    Q *unique = audit ? alloc<Q>(s.ns) : nullptr;
    Q *changes = audit ? alloc<Q>(s.ns) : nullptr;
    int *error = audit ? alloc<int>(1) : nullptr;
    if (audit)
        ck(cudaMemset(error, 0, 4));
    initialize_publication<<<(s.ns+127)/128,128>>>(s.ns,flags);
    const bool tiled = (s.dim == 100 || s.dim == 128);
    if (tiled)
        tile_target<<<(target.size + 3) / 4, 128>>>(target, reinterpret_cast<float4 *>(s.b));
    const U blocks = (s.ns + 127) / 128;
    std::vector<Q> partials(reduce ? size_t(blocks) * 12 : 0);
    Q *device_totals = reduce ? alloc<Q>(partials.size()) : nullptr;
    U *source_ids=prepare_source_sharing(c);
    for (int r = 0; r < c.rounds; ++r) {
        EventPair timer;
        timer.start();
        if (audit)
            audit_proposals<<<s.ns, 128>>>(s.a, s.b, s.ns, s.stride, old, flags, unique, source_ids,
                                           tiled ? target.graph : nullptr);
        if (tiled)
            propagate<8, 2, 2, false, 2>
                <<<s.ns, 128>>>(s.a, s.b, s.ns, s.dim, s.stride, s.offset, old, flags, next, 40,
                                c.source_neighbors, c.target_expansions, source_ids,counts, target.graph,
                                target.vectors, target.vector_stride);
        else
            propagate<8, 2, 2><<<s.ns, 128>>>(s.a, s.b, s.ns, s.dim, s.stride, s.offset, old, flags,
                                              next, 40, c.source_neighbors, c.target_expansions,source_ids,
                                              counts);
        if (reduce) {
            accumulate<<<blocks, 128>>>(s.ns, next, old, nh, r == 0, flags,
                r+1<c.rounds ? nf : nullptr, c.target_expansions);
            round_totals<<<blocks, 128>>>(counts, next.w, nh.w, s.ns, device_totals);
            st.round_device_span_ms.push_back(timer.stop());
            ck(cudaMemcpy(partials.data(), device_totals, partials.size() * sizeof(Q),
                          cudaMemcpyDeviceToHost));
            Q dc = 0, retained = 0, history = 0;
            for (size_t i = 0; i < partials.size(); i += 3) {
                dc += partials[i];
                retained += partials[i + 1];
                history += partials[i + 2];
            }
            st.pgim.propagation_distances += dc;
            st.round_distances.push_back(dc);
            st.round_retained.push_back(retained);
            st.round_history.push_back(history);
        } else {
            ck(cudaDeviceSynchronize());
            auto dc = sum_stats(counts, s.ns);
            st.pgim.propagation_distances += dc;
            st.round_distances.push_back(dc);
            accumulate<<<(s.ns + 127) / 128, 128>>>(s.ns, next, old, nh, r == 0, flags,
                r+1<c.rounds ? nf : nullptr, c.target_expansions);
            ck(cudaDeviceSynchronize());
            st.round_device_span_ms.push_back(timer.stop());
            st.round_retained.push_back(widths(next.w));
            st.round_history.push_back(widths(nh.w));
        }
        if (audit) {
            audit_history<<<(s.ns + 127) / 128, 128>>>(hist, nh, s.ns, s.n - s.ns, r == 0, changes,
                                                       error);
            st.round_unique.push_back(sum_stats(unique, s.ns));
            st.round_history_added.push_back(sum_stats(changes, s.ns));
            check(error);
        }
        std::swap(hist, nh);
        old = hist;
        std::swap(flags, nf);
    }
    if (tiled)
        pack_native_warps<<<(target.size + 3) / 4, 128>>>(target, s.b, s.stride);
    s.cross = hist.id;
    s.cd = hist.d;
    s.width = hist.w;
}
__global__ void pack_native_warps(View v, char *records, U stride) {
    U lane = threadIdx.x % 32, u = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (u >= v.size)
        return;
    U *row = reinterpret_cast<U *>(records + size_t(u) * stride);
    if (!lane)
        row[0] = 64;
    for (U j = lane; j < 64; j += 32)
        row[1 + j] = v.graph[size_t(u) * 64 + j];
    auto dst = reinterpret_cast<float *>(row + 65);
    for (U j = lane; j < v.dimension; j += 32)
        dst[j] = v.vectors[size_t(u) * v.vector_stride + j];
}

__global__ void map_slots(U ns, U active, const U *labels, bool sparse, U *slots) {
    U slot = blockIdx.x * blockDim.x + threadIdx.x;
    if (slot < active)
        slots[(!sparse || slot < ns) ? slot : labels[slot - ns]] = slot;
}
__device__ U caller_id(U id, U ns, U first_size, bool swapped) {
    return swapped ? (id < ns ? id + first_size : id - ns) : id;
}
__global__ void materialize(const U *a, const U *b, U ns, U n, U first_size, bool swapped,
                            const U *rows, const U *slots, U *graph, Q *added) {
    U u = blockIdx.x * blockDim.x + threadIdx.x;
    if (u >= n)
        return;
    U chosen[64], used = 0, extra = 0;
    U slot = slots[u];
    if (slot != ~0u) {
        const U *row = rows + size_t(slot) * 65;
        for (U j = 0; j < row[0]; ++j) {
            U v = row[j + 1];
            bool seen = false;
            for (U k = 0; k < used; ++k)
                seen |= chosen[k] == v;
            if (!seen)
                chosen[used++] = v;
        }
    }
    const U *original = (u < ns ? a : b) + size_t(u < ns ? u : u - ns) * 64;
    U base = u < ns ? 0 : ns;
    for (U j = 0; j < 64 && used < 64; ++j) {
        U v = original[j] + base;
        bool seen = false;
        for (U k = 0; k < used; ++k)
            seen |= chosen[k] == v;
        if (!seen) {
            chosen[used++] = v;
            extra += slot != ~0u;
        }
    }
    for (U j = 0; j < 64; ++j)
        graph[size_t(caller_id(u, ns, first_size, swapped)) * 64 + j] =
            caller_id(chosen[j], ns, first_size, swapped);
    added[u] = extra;
}
void finish_device(View a, View b, U first_size, bool swapped, const SelectedRows &rows,
                   const DeviceRows &device, Result &r) {
    const U active = r.stats.pgim.materialized_rows;
    U *selected = device.records, *labels = device.labels;
    if (!selected) {
        selected = alloc<U>(rows.records.size());
        upload(selected, rows.records.data(), rows.records.size());
        labels = alloc<U>(std::max<size_t>(1, rows.labels.size()));
        if (!rows.labels.empty())
            upload(labels, rows.labels.data(), rows.labels.size());
    }
    U *slots = alloc<U>(s.n);
    ck(cudaMemset(slots, 0xff, size_t(s.n) * 4));
    map_slots<<<(active + 127) / 128, 128>>>(s.ns, active, labels, r.stats.pgim.sparse, slots);
    Q *added = alloc<Q>(s.n);
    U *graph = nullptr;
    ck(cudaMalloc(&graph, size_t(s.n) * 64 * 4));
    r.device_graph = std::shared_ptr<U>(graph, [](U *p) { cudaFree(p); });
    EventPair t;
    t.start();
    materialize<<<(s.n + 127) / 128, 128>>>(a.graph, b.graph, s.ns, s.n, first_size, swapped,
                                            selected, slots, graph, added);
    r.stats.materialize_kernel_ms = t.stop();
    r.stats.padded_edges = sum_stats(added, s.n);
    r.stats.pgim.explicit_device_peak_bytes =
        std::max(r.stats.pgim.explicit_device_peak_bytes, s.bytes + size_t(s.n) * 64 * 4);
}
void validate(View v) {
    if (!v.vectors || !v.graph || v.size <= 64 || v.degree != 64 || !v.dimension ||
        v.dimension > 1024 || v.vector_stride < v.dimension)
        throw std::invalid_argument(
            "PGIM-CAGRA requires N>64, degree64, FP32 D<=1024 device views");
}
} // namespace

Result merge(View first, View second, const MergeConfig &c, bool audit) {
    validate(first);
    validate(second);
    if (!valid(c.nomination) || !valid(c.source_sharing) || (c.entry!=UINT32_MAX && c.entry!=0))
        throw std::invalid_argument("invalid CAGRA nomination, source selection or certificate entry");
    if (!c.forward_limit || c.forward_limit>32 || first.dimension != second.dimension || c.rounds != 4 || c.source_neighbors != 8 ||
        c.target_expansions != 2 || c.trees < 1 || c.trees > 32 ||
        (c.leaf_size != 128 && c.leaf_size != 256) ||
        uint64_t(first.size) + second.size > INT32_MAX ||
        uint64_t(std::min(first.size, second.size)) * 32 > UINT32_MAX)
        throw std::invalid_argument(
            "invalid PGIM-CAGRA dimensions or frozen propagation parameters");
    const double begin = now();
    Result result;
    auto &st = result.stats;
    auto &ps = st.pgim;
    Arena arena;
    s.device_stat_sums = true;
    bool swapped = second.size < first.size;
    View a = swapped ? second : first, b = swapped ? first : second;
    s.ns = a.size;
    s.n = a.size + b.size;
    s.dim = a.dimension;
    s.offset = 260;
    s.stride = 260 + 4 * s.dim;
    ps.active_shard = swapped ? 1 : 0;
        s.a = alloc<char>(size_t(a.size) * s.stride);
        s.b = alloc<char>(size_t(b.size) * s.stride);
            pack_native_warps<<<(a.size + 3) / 4, 128>>>(a, s.a, s.stride);
            pack_native_warps<<<(b.size + 3) / 4, 128>>>(b, s.b, s.stride);
        ck(cudaDeviceSynchronize());
    s.cross = alloc<U>(size_t(s.ns) * 40);
    s.cd = alloc<float>(size_t(s.ns) * 40);
    s.width = alloc<U>(s.ns);
    ps.input_upload_bytes = 0;
    st.prepare_seconds = now() - begin;
    EventPair event;
    double t = now();
    event.start();
    GGM_SET(Seed);
        joint_partition(c.leaf_size, c.trees, c.seed, ps);
    st.stage_device_span_ms[0] = event.stop();
    release_workspace();
    ps.stage1_seconds = now() - t;
    t = now();
    event.start();
    GGM_SET(Propagate);
    propagate_profile(c, st, audit, true, b);
    st.stage_device_span_ms[1] = event.stop();
    release_workspace();
    ps.stage2_seconds = now() - t;
    t = now();
    event.start();
    GGM_SET(Refine);
    SelectedRows selected;
    DeviceRows device;
    select_native(c, ps, selected, device, st, audit, true, true, 0);
    st.stage_device_span_ms[2] = event.stop();
    ps.stage3_seconds = now() - t;
    ps.explicit_device_peak_bytes = s.peak;
    t = now();
        release_workspace(device.records, device.labels);
        finish_device(a, b, first.size, swapped, selected, device, result);
        s.a=s.b=nullptr; s.cross=s.width=nullptr; s.cd=nullptr;
        release_workspace();
        GGM_SET(Connectivity);
        connect_device(first,second,result.device_graph.get(),ps);
        GGM_STOP();
        ps.explicit_device_peak_bytes=std::max(ps.explicit_device_peak_bytes,s.bytes+size_t(s.n)*64*4);
        st.finish_seconds = now() - t;
        ps.core_seconds = now() - begin;
        ps.output_edges = uint64_t(s.n) * 64;
        return result;
}
} // namespace ggm::cagra
