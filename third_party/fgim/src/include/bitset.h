#ifndef FGIM_BITSET_H
#define FGIM_BITSET_H

#include <cstddef>
#include <cstdint>
#include <vector>

namespace graph {

class Bitset {
public:
    explicit Bitset(size_t size);

    bool
    test_and_set(size_t pos) {
        const size_t index = pos >> 6;
        const uint64_t mask = 1ULL << (pos & 63);
        const uint64_t old = __atomic_fetch_or(&data_[index], mask, __ATOMIC_SEQ_CST);
        return old & mask;
    }

    void
    clear();

private:
    std::vector<uint64_t> data_;
};

}  // namespace graph

#endif  // FGIM_BITSET_H
