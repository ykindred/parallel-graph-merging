#pragma once

#include "ggm/merge.hpp"
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <vector>

namespace ggm::flat {
enum class Kind { nsg, vamana };

// Both native formats store just the graph. The caller supplies vectors in local ID order.
class Graph {
  public:
    static Graph load(const std::filesystem::path &, Kind, bool allow_redundant = true);
    Graph without_redundant_edges() const;
    size_t self_edges() const {
        return self_edges_;
    }
    size_t duplicate_edges() const {
        return duplicate_edges_;
    }
    static Graph from_rows(unsigned entry, const std::vector<std::vector<unsigned>> &);
    void save(const std::filesystem::path &, Kind) const;
    unsigned size() const {
        return static_cast<unsigned>(offsets_.size());
    }
    unsigned entry() const {
        return entry_;
    }
    unsigned max_degree() const {
        return max_degree_;
    }
    size_t edges() const {
        return words_.size() - offsets_.size();
    }
    // Native rows are a length followed by that many local IDs.
    const unsigned *row(unsigned id) const {
        return words_.data() + offsets_.at(id);
    }
    size_t reachable() const;

  private:
    std::vector<size_t> offsets_;
    std::vector<unsigned> words_;
    unsigned entry_ = 0, max_degree_ = 0;
    size_t self_edges_ = 0, duplicate_edges_ = 0;
    void validate(bool allow_redundant = false);
};

enum class VamanaRule { diskann, paper };
struct Config {
    explicit Config(Kind);
    Kind kind;
    unsigned degree, candidate_limit;
    float alpha = 1.2f;
    VamanaRule vamana_rule = VamanaRule::diskann;
    MergeConfig pipeline;
};
struct Stats {
    BuildStats pipeline;
    double forward_seconds = 0, reverse_seconds = 0, entry_seconds = 0, reachability_seconds = 0;
    unsigned reachable_before = 0, repair_edges = 0, replaced_edges = 0;
};
struct Result {
    Graph graph;
    Stats stats;
};

// FP32 squared L2. Vectors for first precede those for second. Dimension is in [1,1024].
Result merge(const Graph &first, const Graph &second, const std::vector<float> &vectors,
             unsigned dimension, const Config &);
class SearchScratch {
  public:
    // IDs are returned nearest first, using the saved navigation entry.
    std::vector<unsigned> search(const Graph &, const float *vectors, unsigned dimension,
                                 const float *query, unsigned k, unsigned budget);

  private:
    std::vector<unsigned> marks_;
    unsigned epoch_ = 0;
};
} // namespace ggm::flat
