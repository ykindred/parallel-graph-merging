// Shared adapters for frozen source graphs and bottom-layer query comparisons.
#include "../baselines/legacy/hnsw_adapter.hpp"
#include "../baselines/rnsm/common_output.hpp"
int main(int argc, char **argv) {
    try {
        if (argc < 2)
            throw std::invalid_argument(
                "usage: ggm_graphs sources BASE.fvecs FIRST.native SECOND.native DIRECTORY | "
                "flatten BASE.fvecs GRAPH.cgraph OUTPUT.native ENTRY");
        std::string op = argv[1];
        if (argc != 6)
            throw std::invalid_argument("expected four arguments");
        auto started = audit::Clock::now();
        auto x = audit::load(argv[2]);
        CountedSpace space(x.d);
        if (op == "sources") {
            std::filesystem::create_directory(argv[5]);
            unsigned offset = 0;
            for (unsigned i = 0; i < 2; ++i) {
                Hnsw h(&space, argv[3 + i], false);
                if (h.offsetData_ != 260 || h.label_offset_ != 260 + x.d * 4 ||
                    offset + h.cur_element_count > x.n)
                    throw std::runtime_error("incompatible source layout");
                auto g = export_graph(h, x, offset, 0);
                audit::save(g, std::string(argv[5]) + "/source" + std::to_string(i) + ".cgraph");
                offset += g.n;
            }
            if (offset != x.n)
                throw std::runtime_error("source/base size mismatch");
        } else if (op == "flatten") {
            auto g = audit::read(argv[3]);
            audit::validate(g);
            if (g.n != x.n || g.d != x.d || g.M != 32)
                throw std::invalid_argument("incompatible graph");
            const double read = audit::seconds(started);
            auto adapting = audit::Clock::now();
            hnswlib::MergeHierarchicalNSW<float> h(&space, x.n, 32, 40);
            h.cur_element_count = x.n;
            h.maxlevel_ = 0;
            h.enterpoint_node_ = std::stoul(argv[5]);
            if (h.enterpoint_node_ >= x.n)
                throw std::invalid_argument("entry");
            for (unsigned i = 0; i < x.n; ++i) {
                auto row = h.get_linklist0(i);
                auto &ids = g.adj[0][i];
                row[0] = ids.size();
                std::copy(ids.begin(), ids.end(), row + 1);
                std::memcpy(h.getDataByInternalId(i), x[i], x.d * 4);
                h.setExternalLabel(i, i);
            }
            std::cout << std::setprecision(12) << "ADAPT " << read << " "
                      << audit::seconds(adapting) << std::endl;
            auto edges = persist_full_result(h, argv[4]);
            std::cout << "EDGES " << edges << std::endl;
        } else
            throw std::invalid_argument("unknown operation");
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
