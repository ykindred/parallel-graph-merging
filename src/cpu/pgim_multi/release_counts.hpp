// Included only by the frozen experiment's separate diagnostic executable.
namespace release_counts {
struct alignas(64) Counts { uint64_t dot = 0, l2 = 0; };
inline std::array<Counts, 2048> counters{};
inline std::atomic<unsigned> next{0};
inline Counts &local() {
    thread_local const unsigned slot = next.fetch_add(1, std::memory_order_relaxed);
    return counters.at(slot);
}
inline void mark(std::ostream &out) {
    uint64_t dot=0, l2=0;
    for (const auto &c:counters) { dot+=c.dot; l2+=c.l2; }
    out << '\t' << dot << '\t' << l2;
}
template<class Row> void snapshot(const char *name, unsigned n, Row row) {
    const char *dir=std::getenv("GGM_RELEASE_SNAPSHOTS");
    if (!dir) return;
    std::ofstream f(std::filesystem::path(dir)/(std::string(name)+".rows"),std::ios::binary);
    f.exceptions(std::ios::failbit | std::ios::badbit);
    f.write(reinterpret_cast<const char*>(&n),sizeof(n));
    for(unsigned u=0;u<n;++u) {
        auto [ids,count]=row(u);
        f.write(reinterpret_cast<const char*>(&count),sizeof(count));
        f.write(reinterpret_cast<const char*>(ids),sizeof(*ids)*count);
    }
}
}
