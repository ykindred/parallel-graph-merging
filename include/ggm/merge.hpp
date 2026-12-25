#pragma once
#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

namespace ggm {
// LP64 little-endian hnswlib native format. Rows are bottom-level records with
// embedded vectors and dense local IDs. Loading preserves upper-layer records. The two-shard
// merge emits a single level.
class Index {
  public:
    static Index load(const std::filesystem::path &path);
    void save(const std::filesystem::path &path) const;
    unsigned size() const {
        return count_;
    }
    unsigned dimension() const {
        return dimension_;
    }
    unsigned entry() const {
        return entry_;
    }
    int max_level() const {
        return level_;
    }
    unsigned stride() const {
        return 268 + 4 * dimension_;
    }
    const char *records() const {
        return rows_.data();
    }
    const float *vector(unsigned id) const;
    const unsigned *row(unsigned id) const;

  private:
    friend struct IndexBuilder;
    friend struct IndexReader;
    unsigned count_ = 0, dimension_ = 0, entry_ = 0;
    int level_ = 0;
    std::vector<char> rows_;
    std::vector<char> upper_;
    std::vector<char> header_;
};

enum class ForwardPruning { geometric, relaxed };
enum class Nomination { all_edges, cross_only, new_only, none };
enum class SeedMethod { projection, random, cross_query };
enum class SourceSharing { graph_default, native_suffix, nearest };
inline bool valid(Nomination rule) {
    return rule==Nomination::all_edges || rule==Nomination::cross_only || rule==Nomination::new_only || rule==Nomination::none;
}
inline bool valid(SourceSharing rule) {
    return rule==SourceSharing::graph_default || rule==SourceSharing::native_suffix || rule==SourceSharing::nearest;
}
enum class Receiver { automatic, dense, sparse };
struct Pruning {
    ForwardPruning forward = ForwardPruning::geometric;
    float relaxed_squared_factor = 1.15f;
    Receiver receiver = Receiver::automatic;
    bool overflow_only = true;
};
struct MergeConfig {
    int leaf_size = 128, trees = 1, rounds = 4, source_neighbors = 8, target_expansions = 2;
    unsigned seed = 20261110;
    unsigned entry=UINT32_MAX; // optional global output label
    int threads = 16;
    static constexpr unsigned active = 8, history = 40, forward_capacity = 32, final_capacity = 64;
    Pruning pruning;
    unsigned forward_limit=forward_capacity, history_limit=history;
    unsigned receiver_capacity=final_capacity;
    SeedMethod seed_method=SeedMethod::projection;
    bool seed_fallback=true, ensure_reachable=true;
    Nomination nomination = Nomination::all_edges;
    SourceSharing source_sharing = SourceSharing::graph_default;
    bool audit_topology = false;
};
struct BuildStats {
    double algorithm_seconds = 0, cleanup_seconds = 0;
    uint64_t propagation_proposals = 0, propagation_unique = 0, propagation_cache_hits = 0;
    double core_seconds = 0, initialize_seconds = 0, upload_seconds = 0, stage1_seconds = 0,
           stage2_seconds = 0, stage3_seconds = 0, materialize_seconds = 0;
    uint64_t gemm_pairs = 0, propagation_distances = 0, forward_distances = 0,
             reverse_distances = 0;
    uint64_t explicit_device_peak_bytes = 0, input_upload_bytes = 0, adjacency_download_bytes = 0,
             fallback_download_bytes = 0, output_edges = 0;
    unsigned active_shard = 0, recipient_rows = 0, materialized_rows = 0, overflow_rows = 0,
             host_fallback_rows = 0;
    uint64_t nominations = 0, seed_search_distances=0, seed_empty_rows=0;
    struct Round { uint64_t distances=0, new_active=0; double seconds=0; uint64_t published_rows=0,proposals=0; bool updates_complete=true; };
    std::vector<Round> propagation_rounds;
    unsigned reachable_before = 0, repair_edges = 0, replaced_edges = 0;
    double connectivity_seconds = 0;
    unsigned input_reach_first=0,input_reach_second=0,forward_reach=0,forward_zero=0,before_zero=0;
    bool sparse = false;
    // CPU GEMM includes fallback pairs. GPU reports padded tiles in gemm_pairs and scores fallback separately.
    uint64_t seed_fallback_rows = 0, seed_fallback_pairs = 0, seed_fallback_leaves = 0;
};
struct MergeResult {
    Index index;
    BuildStats stats;
};
// Output IDs follow argument order even if the second shard drives discovery.
MergeResult merge(const Index &first, const Index &second, const MergeConfig &config = {});
// Optional startup outside a benchmark's timed core.
void warm_up_gpu();
} // namespace ggm
