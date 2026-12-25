#pragma once
#include "ggm/merge.hpp"

namespace ggm::pgim_multi {
struct Stats;
// The owned input blocks already have the native output record layout. The
// optional segmented representation keeps these blocks as the final graph.
class Graph {
  public:
    Graph() = default;
    Graph(const Graph &) = delete;
    Graph &operator=(const Graph &) = delete;
    Graph(Graph &&) = default;
    Graph &operator=(Graph &&) = default;
    void assemble(std::vector<Index> &inputs, std::vector<unsigned> &owner, bool segmented,
                  unsigned entry, bool reuse_edges = true);
    void take_owners(std::vector<unsigned> owner);
    void finish(unsigned entry, unsigned threads, Stats &stats);
    void save(const std::filesystem::path &path) const;
    unsigned size() const {
        return meta_.size();
    }
    unsigned stride() const {
        return meta_.stride();
    }
    unsigned dimension() const {
        return meta_.dimension();
    }
    const unsigned *row(unsigned u) const {
        if (parts_.empty())
            return meta_.row(u);
        const Block &b = blocks_[owners_[u]];
        return reinterpret_cast<const unsigned *>(b.base + size_t(u - b.first) * stride());
    }
    unsigned *mutable_row(unsigned u) {
        return const_cast<unsigned *>(row(u));
    }
    const float *vector(unsigned u) const {
        return reinterpret_cast<const float *>(row(u) + 65);
    }
    bool segmented() const {
        return !parts_.empty();
    }

  private:
    struct Block {
        char *base;
        unsigned first;
    };
    Index meta_;
    std::vector<Index> parts_;
    std::vector<Block> blocks_;
    std::vector<unsigned> owned_owners_;
    const unsigned *owners_ = nullptr;
};
} // namespace ggm::pgim_multi
