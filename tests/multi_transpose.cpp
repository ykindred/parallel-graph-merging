#define main ggm_pgim_multi_driver
#include "../src/cpu/pgim_multi/main.cpp"
#undef main

int main() {
    using namespace ggm::pgim_multi;
    constexpr Id n = 34567, leaves = 101, width = 14;
    Table t(n, width);
    for (Id u=0; u<n; ++u) {
        t.size[u] = u%15;
        for (Id k=0; k<t.size[u]; ++k) t.row(u)[k]=(k==0)?0:1+(u*13+k)%100;
    }
    for (Id prefix : {0u, 4u, 12u, width}) {
        std::vector<std::vector<Id>> expected(leaves);
        for (Id u=0;u<n;++u)
            for (Id k=0;k<std::min<Id>(prefix,t.size[u]);++k) expected[t.row(u)[k]].push_back(u);
        auto check=[&](Incoming in) {
            for(Id c=0;c<leaves;++c) {
                size_t a=in.starts[c],b=in.starts[c+1];
                if(b-a!=expected[c].size() || !std::equal(expected[c].begin(),expected[c].end(),in.src.get()+a))
                    throw std::logic_error("source ordering changed in the transpose");
            }
        };
        check(reverse_striped(t,leaves,prefix));
        check(ordered_reverse(t,prefix));
        if(prefix==width)check(transpose_leaf_requests(t,leaves));
    }
    std::cout<<"source order and prefixes agree, including a target with over 30,000 sources\n";
}
