#pragma once
#include <cuvs/neighbors/cagra.h>
#include <cuvs/core/dataset.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>
#include <filesystem>
#include <sys/resource.h>

namespace cb {
using U = uint32_t;
inline void ck(cudaError_t e) {
    if (e != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(e));
}
inline void cv(cuvsError_t e) {
    if (e != CUVS_SUCCESS) {
        const char *msg = cuvsGetLastErrorText();
        throw std::runtime_error(msg ? msg : "cuVS error");
    }
}
inline double now() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch())
        .count();
}
std::shared_ptr<void> limit_workspace(uintptr_t handle, size_t bytes);
size_t workspace_limit(uintptr_t handle);
void observe_automatic_solver();
const char *selected_automatic_solver();
struct Resource {
    std::shared_ptr<void> workspace_owner;
    double create_start = now(), create_end = 0;
    cuvsResources_t r = 0;
    Resource() {
        const char *memory = std::getenv("GGM_CUVS_MEMORY");
        if (memory)
            cv(cuvsResourcesCreateWithMemoryTracking(&r, memory, 1));
        else
            cv(cuvsResourcesCreate(&r));
        create_end = now();
        cv(cuvsStreamSet(r, nullptr));
    }
    ~Resource() {
        if (r)
            cuvsResourcesDestroy(r);
    }
    void sync() {
        cv(cuvsStreamSync(r));
        ck(cudaDeviceSynchronize());
    }
};
struct Tensor {
    DLManagedTensor t{};
    int64_t shape[2];
    Tensor(void *data, int64_t rows, int64_t cols, uint8_t code = kDLFloat,
           DLDeviceType device = kDLCUDA) {
        shape[0] = rows;
        shape[1] = cols;
        t.dl_tensor = {data, {device, 0}, 2, {code, 32, 1}, shape, nullptr, 0};
    }
    Tensor(const Tensor &) = delete;
};
struct Export {
    DLManagedTensor t{};
    ~Export() {
        if (t.deleter)
            t.deleter(&t);
    }
    template <class T> T *data() {
        return reinterpret_cast<T *>(static_cast<char *>(t.dl_tensor.data) +
                                     t.dl_tensor.byte_offset);
    }
    int64_t rows() const {
        return t.dl_tensor.shape[0];
    }
    int64_t cols() const {
        return t.dl_tensor.shape[1];
    }
    size_t stride() const {
        return t.dl_tensor.strides ? t.dl_tensor.strides[0] : cols();
    }
};
template <class T> struct Device {
    T *p = nullptr;
    explicit Device(size_t n) {
        ck(cudaMalloc(&p, n * sizeof(T)));
    }
    ~Device() {
        if (p)
            cudaFree(p);
    }
    Device(const Device &) = delete;
};
struct Index {
    cuvsCagraIndex_t idx = nullptr;
    cuvsDataset_t dataset = nullptr;
    float *storage = nullptr;
    std::shared_ptr<U> graph_storage;
    Index() {
        cv(cuvsCagraIndexCreate(&idx));
    }
    ~Index() {
        if (idx)
            cuvsCagraIndexDestroy(idx);
        if (dataset)
            cuvsDatasetDestroy(dataset);
        if (storage)
            cudaFree(storage);
    }
    Index(const Index &) = delete;
};
inline cuvsFilter no_filter() {
    cuvsFilter f{};
    f.type = NO_FILTER;
    f.addr = 0;
    return f;
}
inline cuvsCagraIndexParams build_params() {
    return {L2Expanded, 128, 64, NN_DESCENT, 20, nullptr};
}
inline std::vector<float> fvecs(const std::string &path, size_t n, U &dim) {
    std::ifstream in(path, std::ios::binary);
    if (!in)
        throw std::runtime_error("cannot read " + path);
    int32_t d;
    if (!in.read(reinterpret_cast<char *>(&d), 4) || d <= 0 || d > 1024)
        throw std::runtime_error("invalid fvec dimension");
    dim = d;
    in.seekg(0);
    std::vector<float> x(n * dim);
    for (size_t i = 0; i < n; ++i) {
        in.read(reinterpret_cast<char *>(&d), 4);
        if (d != int32_t(dim))
            throw std::runtime_error("inconsistent fvec dimension");
        in.read(reinterpret_cast<char *>(x.data() + i * dim), 4 * dim);
        if (!in)
            throw std::runtime_error("truncated fvec input");
    }
    for (float f : x)
        if (!std::isfinite(f) || std::abs(f) > 1e15f)
            throw std::runtime_error("nonfinite/unsafe vector coordinate");
    return x;
}
inline std::vector<U> ids(const std::string &file, size_t n) {
    std::ifstream in(file, std::ios::binary);
    std::vector<U> x(n);
    in.read(reinterpret_cast<char *>(x.data()), n * 4);
    if (!in)
        throw std::runtime_error("invalid ID file " + file);
    return x;
}
template <class T> void array(std::ostream &out, const T &values) {
    out << "[";
    bool comma = false;
    for (auto x : values) {
        if (comma)
            out << ",";
        out << x;
        comma = true;
    }
    out << "]";
}
inline uint64_t hash(const U *p, size_t n) {
    uint64_t h = 1469598103934665603ull;
    for (size_t i = 0; i < n; ++i)
        for (int j = 0; j < 4; ++j) {
            h ^= (p[i] >> (8 * j)) & 255;
            h *= 1099511628211ull;
        }
    return h;
}
struct Structure {
    uint64_t fingerprint = 0;
    U weak = 0, strong = 0, largest = 0, zero_in = 0, reached0 = 0;
};
inline Structure structure(const std::vector<U> &g, U n) {
    if (g.size() != size_t(n) * 64)
        throw std::runtime_error("wrong graph shape");
    Structure out;
    out.fingerprint = hash(g.data(), g.size());
    std::vector<U> parent(n), indeg(n), rev(g.size());
    std::vector<size_t> offset(size_t(n)+1),cursor;
    std::iota(parent.begin(), parent.end(), 0);
    auto root = [&](U x) {
        while (parent[x] != x) {
            parent[x] = parent[parent[x]];
            x = parent[x];
        }
        return x;
    };
    for (U u = 0; u < n; ++u) {
        U tmp[64];
        std::copy_n(g.data() + size_t(u) * 64, 64, tmp);
        std::sort(tmp, tmp + 64);
        for (U j = 0; j < 64; ++j) {
            U v = tmp[j];
            if (v >= n || v == u || (j && v == tmp[j - 1]))
                throw std::runtime_error("invalid/duplicate/self graph edge");
            ++indeg[v];
            U a = root(u), b = root(v);
            if (a != b)
                parent[a] = b;
        }
    }
    for (U u = 0; u < n; ++u) {
        out.weak += root(u) == u;
        out.zero_in += indeg[u] == 0;
        offset[u + 1] = offset[u] + indeg[u];
    }
    cursor = offset;
    for (U u = 0; u < n; ++u)
        for (U j = 0; j < 64; ++j) {
            U v = g[size_t(u) * 64 + j];
            rev[cursor[v]++] = u;
        }
    std::vector<uint8_t> seen(n);
    std::vector<U> order, stack;
    order.reserve(n);
    std::vector<std::pair<U, U>> dfs;
    for (U start = 0; start < n; ++start) {
        if (seen[start])
            continue;
        dfs.emplace_back(start, 0);
        seen[start] = 1;
        while (!dfs.empty()) {
            auto &top = dfs.back();
            U u = top.first;
            if (top.second == 64) {
                order.push_back(u);
                dfs.pop_back();
                continue;
            }
            U v = g[size_t(u) * 64 + top.second++];
            if (!seen[v]) {
                seen[v] = 1;
                dfs.emplace_back(v, 0);
            }
        }
        if (start == 0)
            out.reached0 = order.size();
    }
    std::fill(seen.begin(), seen.end(), 0);
    for (auto it = order.rbegin(); it != order.rend(); ++it) {
        U u = *it;
        if (seen[u])
            continue;
        ++out.strong;
        U count = 0;
        stack.push_back(u);
        seen[u] = 1;
        while (!stack.empty()) {
            U v = stack.back();
            stack.pop_back();
            ++count;
            for (size_t j = offset[v]; j < offset[v + 1]; ++j) {
                U w = rev[j];
                if (!seen[w]) {
                    seen[w] = 1;
                    stack.push_back(w);
                }
            }
        }
        out.largest = std::max(out.largest, count);
    }
    return out;
}
inline std::vector<U> graph(cuvsCagraIndex_t idx, U n) {
    Export t;
    cv(cuvsCagraIndexGetGraph(idx, &t.t));
    if (t.rows() != n || t.cols() != 64 || t.stride() != 64)
        throw std::runtime_error("invalid CAGRA graph view");
    std::vector<U> g(size_t(n) * 64);
    ck(cudaMemcpy(g.data(), t.data<U>(), g.size() * 4, cudaMemcpyDeviceToHost));
    return g;
}
} // namespace cb
