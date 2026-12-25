// Check the author's public label API before and after native serialization.
#include "hnswlib.h"
#include <cstdio>
#include <iostream>
#include <stdexcept>
#include <unistd.h>

using Index = hnswlib::HierarchicalNSW<float>;
int main() {
    try {
        hnswlib::L2Space space(3);
        Index built(&space, 2, 32, 200);
        const float v[] = {1, 2, 3};
        const float w[] = {2, 3, 4};
        built.addPoint(v, 77);
        built.addPoint(w, 88);
        const auto check = [](Index &h) {
            if (h.label_lookup_.at(77) != 0 ||
                h.getDataByLabel<float>(77) != std::vector<float>{1, 2, 3} ||
                h.getDataByLabel<float>(88) != std::vector<float>{2, 3, 4})
                throw std::runtime_error("label/vector mismatch");
            auto hits = h.searchKnn(h.getDataByInternalId(0), 1);
            if (hits.size() != 1 || hits.top().second != 77)
                throw std::runtime_error("self query did not return the external label");
        };
        check(built);
        char file[] = "/tmp/ggm-hnsw-merger-labels-XXXXXX";
        const int fd = mkstemp(file);
        if (fd < 0)
            throw std::runtime_error("mkstemp");
        close(fd);
        struct Cleanup {
            const char *name;
            ~Cleanup() {
                std::remove(name);
            }
        } cleanup{file};
        built.saveIndex(file);
        Index loaded(&space, std::string(file));
        check(loaded);
        auto calls = Index::get_dist_call_counter();
#ifdef HNSW_MERGER_DISABLE_GLOBAL_DISTANCE_COUNTER
        if (calls != 0)
            throw std::runtime_error("unexpected production distance counting");
#else
        if (!calls)
            throw std::runtime_error("diagnostic distance count is empty");
#endif
        std::cout << "label round-trip and self query passed; distance calls=" << calls << '\n';
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
