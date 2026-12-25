#pragma once

#include <cstdint>
#include <stdexcept>
#include <vector>

namespace fgim_output {

// A graph row represents directed edges. Preserve the first occurrence and its order.
template <class Neighbors>
void copy_distinct(const Neighbors &neighbors, uint32_t source,
                   std::vector<uint32_t> &seen_at, std::vector<uint32_t> &dest) {
    dest.reserve(neighbors.size());
    for (const auto &neighbor : neighbors) {
        const auto id = static_cast<uint32_t>(neighbor.id);
        if (id >= seen_at.size()) throw std::out_of_range("FGIM output neighbor outside graph");
        if (seen_at[id] == source) continue;
        seen_at[id] = source;
        dest.push_back(id);
    }
}

}  // namespace fgim_output
