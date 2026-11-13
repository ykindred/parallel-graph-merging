#include "../internal.hpp"
#include <limits>
#include <unordered_set>
#include <thrust/copy.h>
#include <thrust/execution_policy.h>
#include <cub/block/block_radix_sort.cuh>
#include <cublas_v2.h>
#include <thrust/sequence.h>
#include <cuda_runtime.h>
#include <math_constants.h>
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

namespace ggm {
namespace {
using U = unsigned;
using Q = unsigned long long;
static void ck(cudaError_t e) {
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
static void check(int *err) {
    int e;
    ck(cudaMemcpy(&e, err, 4, cudaMemcpyDeviceToHost));
    if (e)
        throw std::runtime_error("GPU capacity/iteration violation " + std::to_string(e));
}
static Q sum_stats(Q *p, size_t n) {
    std::vector<Q> x(n);
    ck(cudaMemcpy(x.data(), p, n * 8, cudaMemcpyDeviceToHost));
    Q z = 0;
    for (Q v : x)
        z += v;
    return z;
}

// At a phase boundary only input rows and the current candidate pool remain live.
static void release_workspace() {
    for (auto &block : s.alloc) {
        void *p = block.pointer;
        if (p == s.a || p == s.b || p == s.cross || p == s.cd || p == s.width)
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
static void prepare(const char *a, const char *b, U ns, U nt, U dim, U stride, U offset) {
    s.hosta = a;
    s.hostb = b;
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
}
#include "pruning.cuh"
#include "geometry.cuh"
#include "partition.cuh"
#include "propagation.cuh"
#include "overflow.cuh"
#include "receiver.cuh"
#include "selection.cuh"
} // namespace
void warm_up_gpu() {
    ck(cudaFree(nullptr));
}
SelectedRows gpu_select(const Index &a, const Index &b, const MergeConfig &c, BuildStats &st) {
    SelectedRows result;
    double last = now();
    {
        Arena arena;
        prepare(a.records(), b.records(), a.size(), b.size(), a.dimension(), a.stride(), 260);
        st.input_upload_bytes = size_t(s.n) * s.stride;
        st.upload_seconds = now() - last;
        last = now();
        joint_partition(c.leaf_size, c.trees, c.seed, st);
        release_workspace();
        st.stage1_seconds = now() - last;
        last = now();
        propagate_history(c, st);
        release_workspace();
        st.stage2_seconds = now() - last;
        last = now();
        select_rows(c, st, result);
        st.explicit_device_peak_bytes = s.peak;
    }
    st.stage3_seconds = now() - last;
    return result;
}
} // namespace ggm

#ifdef GGM_TEST_RECEIVERS
#include "../../tests/receivers.cuh"
#endif
