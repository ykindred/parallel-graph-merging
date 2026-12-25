#include "../src/core_memory.hpp"
#include "large_first.hpp"
#include "../src/internal.hpp"
#include <algorithm>
#include <array>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <map>
#include <numeric>

struct Node {
    ggm::Index graph;
    std::vector<unsigned> labels;
};
int main(int argc, char **argv) {
    try {
        if (argc < 5) throw std::invalid_argument("ggm_pairwise_cpu THREADS OUTPUT [--entry ID] [--large-first] SHARD SHARD ...");
        ggm::MergeConfig cfg;
        cfg.threads=std::stoi(argv[1]);
        if (cfg.threads<1 || cfg.threads>1024 || std::filesystem::exists(argv[2]))
            throw std::invalid_argument("invalid threads or output");
        setenv("PARLAY_NUM_THREADS",argv[1],1);
        const bool explicit_entry=std::string(argv[3])=="--entry";
        const unsigned entry=explicit_entry?std::stoul(argv[4]):UINT32_MAX;
        int first=explicit_entry?5:3;
        const bool large_first=first<argc && std::string(argv[first])=="--large-first";
        if (large_first) ++first;
        if (argc-first<2) throw std::invalid_argument("at least two shards required");
        std::vector<ggm::Index> inputs;
        uint64_t total=0;
        for (int i=first;i<argc;++i) {
            inputs.emplace_back(ggm::Index::load(argv[i]));
            total+=inputs.back().size();
            if (inputs.back().max_level() || total>INT32_MAX ||
                inputs.back().dimension()!=inputs.front().dimension()) throw std::invalid_argument("incompatible shards");
        }
        if (explicit_entry && entry>=total) throw std::invalid_argument("entry outside data");
        ggm_measure::CoreMemory memory;
        const double start=ggm::now();
        const auto order = large_first ? large_first_order(inputs) : std::vector<unsigned>{};
        using Key = std::pair<unsigned,unsigned>;
        Key cumulative{};
        std::vector<Key> leaves;
        if (large_first) {
            for (auto id : order) leaves.emplace_back(inputs[id].size(), id);
            cumulative = leaves.front();
        }
        std::vector<std::array<unsigned,4>> chain;
        std::map<std::pair<unsigned,unsigned>,Node> queue;
        unsigned serial=0, offset=0, merges=0;
        uint64_t work=0;
        for (auto &g:inputs) {
            const unsigned n=g.size();
            std::vector<unsigned> labels(n);
            std::iota(labels.begin(),labels.end(),offset);
            queue.emplace(std::make_pair(n,serial++),Node{std::move(g),std::move(labels)});
            offset+=n;
        }
        std::vector<std::array<unsigned,3>> operations;
        while (queue.size()>1) {
            // The left operand of every large-first step is the entire previous output.
            auto a = large_first ? queue.extract(cumulative)
                                 : queue.extract(queue.begin());
            auto b = large_first ? queue.extract(leaves[merges+1])
                                 : queue.extract(queue.begin());
            if (large_first) chain.push_back({a.key().second,b.key().second,a.key().first,b.key().first});
            auto &left=a.mapped(), &right=b.mapped();
            left.labels.insert(left.labels.end(),right.labels.begin(),right.labels.end());
            if (explicit_entry && queue.empty()) {
                cfg.entry=std::find(left.labels.begin(),left.labels.end(),entry)-left.labels.begin();
            }
            auto result=ggm::merge(left.graph,right.graph,cfg);
            const auto n=result.index.size();
            if (large_first) cumulative = {n,serial};
            operations.push_back({a.key().second,b.key().second,n});
            queue.emplace(std::make_pair(n,serial++),Node{std::move(result.index),std::move(left.labels)});
            work+=n; ++merges;
        }
        auto root=queue.extract(queue.begin());
        auto &node=root.mapped();
        if (!std::is_sorted(node.labels.begin(),node.labels.end()))
            node.graph=ggm::IndexBuilder::reorder_layer0(node.graph,node.labels);
        const double seconds=ggm::now()-start;
        memory.finish();
        node.graph.save(argv[2]);
        for (auto s:chain) std::cout<<"LF_STEP "<<s[0]<<' '<<s[1]<<' '<<s[2]<<' '<<s[3]<<'\n';
        for (auto op:operations) std::cout<<"TREE "<<op[0]<<' '<<op[1]<<' '<<op[2]<<'\n';
        std::cout<<std::setprecision(12)<<"PAIRWISE "<<seconds<<' '<<merges<<' '<<work<<'\n';
    } catch(const std::exception &e) { std::cerr<<e.what()<<'\n';return 1; }
}
