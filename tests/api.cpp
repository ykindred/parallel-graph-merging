#include <algorithm>
#include "ggm/merge.hpp"
#include <iostream>
int main(int argc, char **argv) {
    try {
        if (argc != 4)
            return 2;
        auto first = ggm::Index::load(argv[1]), second = ggm::Index::load(argv[2]);
        auto invalid = ggm::MergeConfig{};
        invalid.rounds = -1;
        try {
            ggm::merge(first, second, invalid);
            return 3;
        } catch (const std::invalid_argument &) {
        }
        auto r = ggm::merge(first, second);
        auto t = ggm::merge(first, second);
        if (t.stats.output_edges != r.stats.output_edges)
            return 4;
        for (unsigned i = 0; i < r.index.size(); ++i) {
            auto row = r.index.row(i), other = t.index.row(i);
            if (!std::equal(row, row + 1 + *row, other))
                return 5;
        }
        r.index.save(argv[3]);
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
