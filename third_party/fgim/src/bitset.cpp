#include "bitset.h"

#include <algorithm>

namespace graph {

Bitset::Bitset(size_t size) : data_((size + 63) / 64, 0ULL) {
}

void
Bitset::clear() {
    std::fill(data_.begin(), data_.end(), 0ULL);
}

}  // namespace graph
