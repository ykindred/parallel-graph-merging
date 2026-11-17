#pragma once
#include "ggm/merge.hpp"
#include <ctime>
#include <memory>
#include <stdexcept>
namespace ggm {
inline double now() {
    timespec t;
    if (clock_gettime(CLOCK_MONOTONIC_RAW, &t))
        throw std::runtime_error("clock_gettime failed");
    return t.tv_sec + t.tv_nsec * 1e-9;
}
struct SelectedRows {
    std::vector<unsigned> records, labels;
    std::unique_ptr<unsigned[]> uninitialized_records;
    size_t uninitialized_size=0;
    const unsigned* record_data() const { return uninitialized_records ? uninitialized_records.get() : records.data(); }
    unsigned* record_data() { return uninitialized_records ? uninitialized_records.get() : records.data(); }
    size_t record_size() const { return uninitialized_records ? uninitialized_size : records.size(); }
};
SelectedRows gpu_select(const Index &active, const Index &target, const MergeConfig &,
                        BuildStats &);
// Some reference graphs contain repeated arcs. A query visits each vertex once,
// but still scans those arcs; preserving them is required for fair work counts.
struct IndexReader {
    static Index load(const std::filesystem::path &, bool allow_repeated_arcs);
};
struct IndexBuilder {
    static Index initialize(const Index &first, const Index &second, uint64_t &edges);
    static void apply(Index &, const SelectedRows &, unsigned active_count, bool reversed,
                      int threads, uint64_t &edges);
};
} // namespace ggm
