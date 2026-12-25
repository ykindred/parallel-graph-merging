#pragma once
#include "ggm/flat.hpp"

namespace ggm::flat {
using Rows = std::vector<std::vector<unsigned>>;
float squared_l2(const float *a, const float *b, unsigned dimension);
void prune(std::vector<unsigned> &ids, unsigned source, const float *vectors, unsigned dimension,
           const Config &, bool reverse_overflow);
void discover(const Graph &active, unsigned active_offset, const Graph &target,
              unsigned target_offset, const float *vectors, unsigned dimension, const Config &,
              Rows &forward, Stats &);
unsigned centroid_entry(const float *, unsigned, unsigned);
void connect(Rows &, unsigned entry, unsigned degree, const float *vectors, unsigned dimension,
             Stats &);
} // namespace ggm::flat
