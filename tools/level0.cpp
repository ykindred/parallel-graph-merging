// Canonicalize dense labels, preserve the physical entry, and retain the original base rows.
#include "../src/internal.hpp"
#include <iostream>
int main(int argc, char **argv) {
    try {
        bool preserve = argc == 4 && std::string(argv[3]) == "--keep-levels";
        if ((argc != 3 && !preserve) || std::filesystem::exists(argv[2]))
            throw std::invalid_argument("ggm_level0 INPUT.native NEW_OUTPUT.native [--keep-levels]");
        auto index = ggm::Index::load(argv[1]);
        if (!preserve) ggm::IndexBuilder::keep_layer0(index);
        index.save(argv[2]);
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
