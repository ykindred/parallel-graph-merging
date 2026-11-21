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
// Exclusive owners used by the command-line streaming path. Rows keep their vectors in place.
struct OutputShards { Index &first, &second; };
#ifdef GGM_CPU_BACKEND
BuildStats merge_owned_to(Index first, Index second, const MergeConfig &, const std::filesystem::path *output,
                          double &write_seconds);
void cpu_multi_global(Index &, const std::vector<unsigned> &owner);
void cpu_multi_refine(Index &);
void cpu_merge(const Index &first, const Index &second, bool swapped, const MergeConfig &, MergeResult &, OutputShards *);
#endif
// Some reference graphs contain repeated arcs. A query visits each vertex once,
// but still scans those arcs; preserving them is required for fair work counts.
struct IndexReader {
    static Index load(const std::filesystem::path &, bool allow_repeated_arcs);
};
struct IndexBuilder {
    static Index initialize(const Index &first, const Index &second, uint64_t &edges);
    static void write_header(Index &);
    static Index assemble_multi(const std::vector<Index> &, std::vector<unsigned> &owner);
    static void build_multi_upper(Index &);
    static Index flat_metadata(const Index &, const Index &);
    static void save_shards(const Index &metadata, Index &first, Index &second,
                            const std::filesystem::path &);
    static void release_upper(Index &index) { std::vector<char>().swap(index.upper_); }
    static unsigned* mutable_row(Index &, unsigned);
    static unsigned external(unsigned id, unsigned na, unsigned n, bool reversed) {
        return !reversed ? id : id < na ? n - na + id : id - na;
    }
    static void write_row(unsigned *dst, const unsigned *src, unsigned na, unsigned n, bool reversed);
    static void apply(Index &, const SelectedRows &, unsigned active_count, bool reversed,
                      int threads, uint64_t &edges);
};
} // namespace ggm
