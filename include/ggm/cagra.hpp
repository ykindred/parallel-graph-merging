#pragma once
#include "ggm/merge.hpp"
#include <array>
#include <memory>

namespace ggm::cagra {
// Views of cuVS-built, device-resident CAGRA inputs. IDs are local to each shard.
// The owner must retain vectors and graph through merge(). FP32 squared L2 only.
struct View {
    const float *vectors;
    const unsigned *graph;
    unsigned size, dimension, degree;
    size_t vector_stride;
};
struct Stats {
    BuildStats pgim;
    double prepare_seconds = 0, finish_seconds = 0;
    std::array<double, 3> stage_device_span_ms{};
    std::vector<double> round_device_span_ms;
    std::vector<uint64_t> round_distances, round_retained, round_history;
    std::vector<uint64_t> round_unique, round_history_added;
    std::vector<unsigned> receiver_profile, receiver_bin_rows;
    std::vector<float> receiver_bin_ms;
    uint64_t padded_edges = 0;
    double materialize_kernel_ms = 0;
};
struct Result {
    // Caller order: first-shard IDs, followed by second-shard IDs.
    std::shared_ptr<unsigned> device_graph;
    Stats stats;
};
Result merge(View first, View second, const MergeConfig &config = {}, bool audit = false);
} // namespace ggm::cagra
