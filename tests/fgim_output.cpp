#include "../baselines/adapters/fgim_output.hpp"

#include <limits>

struct Neighbor { int id; };

int main() {
    const auto unset = std::numeric_limits<uint32_t>::max();
    std::vector<uint32_t> marks(5, unset), row;
    fgim_output::copy_distinct(std::vector<Neighbor>{{3},{1},{3},{4},{1},{0}}, 0, marks, row);
    if (row != std::vector<uint32_t>{3,1,4,0}) return 1;
    row.clear();
    fgim_output::copy_distinct(std::vector<Neighbor>{{3},{4},{2}}, 1, marks, row);
    if (row != std::vector<uint32_t>{3,4,2}) return 2;
    for (int invalid : {-1, 5}) {
        try { fgim_output::copy_distinct(std::vector<Neighbor>{{invalid}}, 2, marks, row); }
        catch (const std::out_of_range &) { continue; }
        return 3;
    }
    return 0;
}
