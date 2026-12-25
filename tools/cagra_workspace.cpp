// Compile against the same RAPIDS headers as the loaded cuVS C library.
#include <raft/core/resource/device_memory_resource.hpp>
#include <raft/core/mdspan_types.hpp>
#include <atomic>
#include <dlfcn.h>
#include <cstdint>
#include <memory>
#include <stdexcept>

namespace cb {
std::shared_ptr<void> limit_workspace(uintptr_t handle, size_t bytes) {
    auto &res = *reinterpret_cast<raft::resources *>(handle);
    // The snapshot owns the upstream adaptor, including its optional allocation reporter.
    auto owner = std::make_shared<raft::resources>(res);
    auto upstream = raft::resource::get_workspace_resource_ref(*owner);
    raft::resource::set_workspace_resource(res, raft::mr::device_resource{upstream}, bytes);
    if (raft::resource::get_workspace_free_bytes(res) != bytes)
        throw std::runtime_error("RAFT workspace limit mismatch");
    return owner;
}
size_t workspace_limit(uintptr_t handle) {
    return raft::resource::get_workspace_total_bytes(*reinterpret_cast<raft::resources *>(handle));
}
} // namespace cb

namespace {
std::atomic<int> automatic_solver{-2}; // -2 disabled, -1 awaiting the author's decision.
}
namespace cb {
void observe_automatic_solver() {
    automatic_solver.store(-1);
}
const char *selected_automatic_solver() {
    int selected = automatic_solver.exchange(-2);
    if (selected < 0)
        throw std::runtime_error("pinned cuVS auto-selection was not observed");
    return selected ? "NN_DESCENT" : "IVF_PQ";
}
} // namespace cb
// cuVS 26.10 dispatches AUTO_SELECT on the return value of this exported function.
// Forward the very same call to the library; record only its first return value.
namespace cuvs::neighbors::nn_descent {
bool has_enough_device_memory(const raft::resources &res, raft::matrix_extent<int64_t> shape,
                              size_t index_bytes) {
    using Fn = decltype(&has_enough_device_memory);
    static const auto native = [] {
        Dl_info info{};
        if (!dladdr(reinterpret_cast<void *>(&has_enough_device_memory), &info) || !info.dli_sname)
            throw std::runtime_error("cuVS selector symbol unavailable");
        auto function = reinterpret_cast<Fn>(dlsym(RTLD_NEXT, info.dli_sname));
        if (!function)
            throw std::runtime_error("missing pinned cuVS selector");
        return function;
    }();
    const bool decision = native(res, shape, index_bytes);
    int pending = -1;
    automatic_solver.compare_exchange_strong(pending, int(decision));
    return decision;
}
} // namespace cuvs::neighbors::nn_descent
