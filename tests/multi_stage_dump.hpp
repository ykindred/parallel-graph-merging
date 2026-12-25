// Test-only snapshot of rows at the barriers between the production stages.
namespace stage_test {
std::ofstream &stream() {
    static std::ofstream out([] {
        const char *p = std::getenv("GGM_STAGE_TRACE");
        if (!p) throw std::invalid_argument("stage-test binary requires GGM_STAGE_TRACE");
        return p;
    }());
    out.exceptions(std::ios::badbit | std::ios::failbit);
    return out;
}
template<class Values> void values(const char *phase, const Values &data) {
    for (size_t i=0; i<data.size(); ++i) stream() << phase << ' ' << i << ' ' << +data[i] << '\n';
}
void table(const char *phase, const Table &t, const Table *routes=nullptr, Id per=0) {
    auto &out=stream();
    for (Id u=0; u<t.n; ++u) {
        out << phase << ' ' << u;
        Id count=routes ? routes->size[u]*per : t.size[u];
        for (Id j=0; j<count; ++j) {
            out << ' ' << t.row(u)[j];
            if (t.distances) out << ':' << std::hexfloat << t.distances[size_t(u)*t.width+j];
        }
        out << '\n';
    }
}
void graph(const char *phase,const Graph &g) {
    for(Id u=0; u<g.size(); ++u) {
        auto row=g.row(u);auto &out=stream();out << phase << ' ' << u;
        for(Id j=1;j<=row[0];++j)out << ' ' << row[j];
        out << '\n';
    }
}
} // namespace stage_test
