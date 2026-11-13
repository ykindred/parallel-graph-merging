#include "ggm/merge.hpp"
#include <iostream>

int main(int argc, char **argv) {
    if (argc != 4) {
        std::cerr << "usage: example_merge first.native second.native merged.native\n";
        return 2;
    }
    try {
        auto first = ggm::Index::load(argv[1]);
        auto second = ggm::Index::load(argv[2]);
        auto result = ggm::merge(first, second);
        result.index.save(argv[3]);
        std::cout << result.index.size() << " vectors, " << result.stats.output_edges << " arcs\n";
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
