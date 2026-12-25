#pragma once
#include <string>
#include <utility>
#include <vector>

namespace hm {
using Edges = std::vector<std::pair<unsigned, unsigned>>;
Edges mos_plan(unsigned shards, const std::string &matrix, unsigned degree, unsigned diameter);
} // namespace hm
