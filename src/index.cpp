#ifdef GGM_CPU_BACKEND
#include <parlay/parallel.h>
#endif
#include "internal.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>
#include <system_error>
#include <fcntl.h>
#include <cstdlib>
#include <sys/vfs.h>
#include <unistd.h>

namespace ggm {
namespace {
struct Header {
    uint64_t bottom, capacity, count, stride, label, data;
    int32_t level;
    uint32_t entry;
    uint64_t upper_degree, bottom_degree, m;
    double multiplier;
    uint64_t ef;
};
static_assert(sizeof(Header) == 96 && sizeof(unsigned) == 4 && sizeof(size_t) == 8);
constexpr unsigned data_offset = 260;
template <class T> T get(const char *ptr) {
    T out;
    std::memcpy(&out, ptr, sizeof out);
    return out;
}
void require(bool b, const char *message) {
    if (!b)
        throw std::invalid_argument(message);
}
void read_bytes(std::ifstream &f, char *dst, size_t n) {
    if (n && !f.read(dst, n))
        throw std::runtime_error("truncated native index");
}
void check_edges(const char *p, unsigned capacity, unsigned source, unsigned n,
                 std::vector<unsigned> &seen, bool allow_repeated_arcs) {
    unsigned degree = get<unsigned>(p);
    require(degree <= capacity, "invalid degree or deleted node");
    for (unsigned j = 0; j < degree; ++j) {
        unsigned v = get<unsigned>(p + 4 + 4 * j);
        require(v < n && (allow_repeated_arcs || (v != source && seen[v] != source)),
                "invalid, self or duplicate edge");
        seen[v] = source;
    }
    for (unsigned j = 0; j < degree; ++j)
        seen[get<unsigned>(p + 4 + 4 * j)] = UINT32_MAX;
}
void remap(char *row, const std::vector<unsigned> &labels) {
    unsigned k = get<unsigned>(row);
    for (unsigned j = 0; j < k; ++j) {
        auto *dst = row + 4 + 4 * j;
        unsigned v = labels[get<unsigned>(dst)];
        std::memcpy(dst, &v, 4);
    }
}
} // namespace
Index Index::load(const std::filesystem::path &path) {
    return IndexReader::load(path, false);
}
Index IndexReader::load(const std::filesystem::path &path, bool allow_repeated_arcs) {
    std::ifstream f(path, std::ios::binary);
    if (!f)
        throw std::runtime_error("cannot open " + path.string());
    const uint64_t bytes = std::filesystem::file_size(path);
    Header h;
    read_bytes(f, reinterpret_cast<char *>(&h), sizeof h);
    require(h.count > 0 && h.count <= INT32_MAX && h.count <= h.capacity, "invalid native count");
    require(h.bottom == 0 && h.m == 32 && h.upper_degree == 32 && h.bottom_degree == 64 &&
                h.data == data_offset,
            "expected native HNSW M32/base64");
    require(h.label > h.data && h.label <= h.data + 4096 && (h.label - h.data) % 4 == 0 &&
                h.stride == h.label + 8,
            "invalid FP32 native layout or unsupported dimension");
    require(h.level >= 0 && h.level < 64 && h.entry < h.count, "invalid native entry/level");
    const uint64_t base_bytes = h.count * h.stride;
    require(bytes >= 96 + base_bytes + 4 * h.count, "native file too short for row count");
    Index out;
    out.count_ = h.count;
    out.dimension_ = (h.label - h.data) / 4;
    out.level_ = h.level;
    out.entry_ = h.entry;
    out.rows_.resize(base_bytes);
    read_bytes(f, out.rows_.data(), base_bytes);
    const uint64_t tail_bytes = bytes - 96 - base_bytes;
    require(tail_bytes <= h.count * (4 + uint64_t(h.level) * 132),
            "inconsistent upper-layer length");
    out.upper_.resize(tail_bytes);
    read_bytes(f, out.upper_.data(), tail_bytes);
    const unsigned n = out.size();
    std::vector<unsigned> labels(n), seen(n, UINT32_MAX), levels(n);
    std::vector<uint64_t> upper_offset(n);
    std::vector<bool> label_seen(n);
    bool identity = true;
    const float coordinate_limit =
        std::sqrt(std::numeric_limits<float>::max() / (8.0f * out.dimension_));
    uint64_t offset = 0;
    for (unsigned u = 0; u < n; ++u) {
        const char *row = out.rows_.data() + size_t(u) * h.stride;
        check_edges(row, 64, u, n, seen, allow_repeated_arcs);
        const uint64_t id = get<uint64_t>(row + h.label);
        require(id < n && !label_seen[id], "expected unique dense local labels [0,N)");
        label_seen[id] = true;
        labels[u] = id;
        identity &= id == u;
        const float *v = reinterpret_cast<const float *>(row + h.data);
        for (unsigned j = 0; j < out.dimension_; ++j)
            require(std::isfinite(v[j]) && std::abs(v[j]) <= coordinate_limit,
                    "coordinate exceeds safe FP32 squared-L2 range");
        require(offset + 4 <= tail_bytes, "missing upper-layer length");
        upper_offset[u] = offset;
        const char *p = out.upper_.data() + offset;
        unsigned len = get<unsigned>(p);
        require(len % 132 == 0 && len / 132 <= unsigned(h.level) && offset + 4 + len <= tail_bytes,
                "invalid upper-layer size");
        levels[u] = len / 132;
        for (unsigned l = 0; l < levels[u]; ++l)
            check_edges(p + 4 + l * 132, 32, u, n, seen, allow_repeated_arcs);
        offset += 4 + len;
    }
    require(offset == tail_bytes && levels[h.entry] == unsigned(h.level),
            "trailing data or invalid entry level");
    for (unsigned u = 0; u < n; ++u)
        for (unsigned l = 1; l <= levels[u]; ++l) {
            const char *p = out.upper_.data() + upper_offset[u] + 4 + (l - 1) * 132;
            for (unsigned j = 0; j < get<unsigned>(p); ++j)
                require(levels[get<unsigned>(p + 4 + 4 * j)] >= l,
                        "upper edge points below its level");
        }
    if (!identity) {
        auto rows = std::move(out.rows_), tail = std::move(out.upper_);
        out.rows_.resize(base_bytes);
        out.upper_.reserve(tail_bytes);
        std::vector<unsigned> inverse(n);
        for (unsigned u = 0; u < n; ++u)
            inverse[labels[u]] = u;
        for (unsigned v = 0; v < n; ++v) {
            unsigned u = inverse[v];
            char *dst = out.rows_.data() + size_t(v) * h.stride;
            std::memcpy(dst, rows.data() + size_t(u) * h.stride, h.stride);
            remap(dst, labels);
            char *p = tail.data() + upper_offset[u];
            for (unsigned l = 0; l < levels[u]; ++l)
                remap(p + 4 + l * 132, labels);
            out.upper_.insert(out.upper_.end(), p, p + 4 + levels[u] * 132);
        }
        h.entry = labels[h.entry];
        out.entry_ = h.entry;
    }
    out.header_.resize(96);
    std::memcpy(out.header_.data(), &h, 96);
    return out;
}
const unsigned *Index::row(unsigned id) const {
    if (id >= count_)
        throw std::out_of_range("row ID");
    return reinterpret_cast<const unsigned *>(rows_.data() + size_t(id) * stride());
}
const float *Index::vector(unsigned id) const {
    return reinterpret_cast<const float *>(row(id) + 65);
}
Index IndexBuilder::initialize(const Index &first, const Index &second, uint64_t &edges) {
    Index out;
    out.count_ = first.size() + second.size();
    out.dimension_ = first.dimension();
    out.entry_ =
        first.max_level() >= second.max_level() ? first.entry() : first.size() + second.entry();
    out.level_ = 0;
    Header h{0,          out.count_, out.count_, out.stride(), out.stride() - 8u,    260, 0,
             out.entry_, 32,         64,         32,           1.0 / std::log(32.0), 40};
    out.header_.resize(96);
    std::memcpy(out.header_.data(), &h, 96);
    out.rows_.reserve(size_t(out.count_) * out.stride());
    for (const Index *input : {&first, &second}) {
        const char *base = input->records();
        out.rows_.insert(out.rows_.end(), base, base + size_t(input->size()) * out.stride());
    }
    out.upper_.resize(size_t(out.count_) * 4, 0);
    for (unsigned u = 0; u < out.count_; ++u) {
        char *record = out.rows_.data() + size_t(u) * out.stride();
        auto *row = reinterpret_cast<unsigned *>(record);
        const unsigned degree = row[0];
        edges += degree;
        std::fill(row + 1 + degree, row + 65, 0u);
        if (u >= first.size()) {
            for (unsigned j = 1; j <= degree; ++j)
                row[j] += first.size();
        }
        uint64_t label = u;
        std::memcpy(record + h.label, &label, sizeof(label));
    }
    return out;
}
void IndexBuilder::apply(Index &out, const SelectedRows &selected, unsigned na, bool reversed,
                         int threads, uint64_t &edges) {
    auto external = [&](unsigned id) {
        return !reversed ? id : id < na ? out.size() - na + id : id - na;
    };
    const unsigned rows = selected.record_size() / 65;
    const unsigned* selected_data=selected.record_data();
    int64_t delta=0;
    auto apply_row=[&](unsigned slot)->int64_t {
        unsigned u = selected.labels.empty() || slot < na ? slot : selected.labels[slot - na];
        const unsigned *input = selected_data + size_t(slot) * 65;
        auto *dst =
            reinterpret_cast<unsigned *>(out.rows_.data() + size_t(external(u)) * out.stride());
        int64_t difference=int64_t(input[0])-dst[0];
        dst[0] = input[0];
        for (unsigned j = 0; j < input[0]; ++j)
            dst[j + 1] = external(input[j + 1]);
        std::fill(dst + 1 + input[0], dst + 65, 0u);
        return difference;
    };
#ifdef GGM_CPU_BACKEND
    struct alignas(64) Counter {int64_t value=0;};
    std::vector<Counter> counters(parlay::num_workers());
    parlay::parallel_for(0,rows,[&](size_t slot){counters[parlay::worker_id()].value+=apply_row(slot);},256);
    for(auto c:counters)delta+=c.value;
#else
#pragma omp parallel for num_threads(threads) schedule(static) reduction(+:delta)
    for(unsigned slot=0;slot<rows;slot++)delta+=apply_row(slot);
#endif
    edges = uint64_t(int64_t(edges) + delta);
}
void Index::save(const std::filesystem::path &path) const {
    require(count_ > 0, "empty index");
    if (std::getenv("GGM_RAM_ONLY")) {
        int fd=::open(path.c_str(),O_WRONLY|O_CLOEXEC);
        if(fd<0)throw std::system_error(errno,std::generic_category(),"open RAM index");
        try {
            struct statfs fs{};
            require(fstatfs(fd,&fs)==0 && fs.f_type==0x01021994,"RAM-only output must be tmpfs/memfd");
            if(ftruncate(fd,0))throw std::system_error(errno,std::generic_category(),"truncate RAM index");
            for(const auto*buf:{&header_,&rows_,&upper_}) {
                size_t pos=0;
                while(pos<buf->size()) {
                    auto n=::write(fd,buf->data()+pos,std::min<size_t>(buf->size()-pos,1u<<28));
                    if(n<0&&errno==EINTR)continue;
                    if(n<=0)throw std::system_error(errno,std::generic_category(),"write RAM index");
                    pos+=n;
                }
            }
            ::close(fd);
        } catch(...) {::close(fd);throw;}
        return;
    }
    // Stage the complete file next to its destination and publish atomically.
    std::string name = path.string() + ".tmp.XXXXXX";
    int fd = mkstemp(name.data());
    if (fd < 0)
        throw std::system_error(errno, std::generic_category(), "create output");
    try {
        auto write_all = [&](const std::vector<char> &buf) {
            size_t pos = 0;
            while (pos < buf.size()) {
                auto n =
                    ::write(fd, buf.data() + pos, std::min<size_t>(buf.size() - pos, 1u << 28));
                if (n < 0 && errno == EINTR)
                    continue;
                if (n <= 0)
                    throw std::system_error(errno, std::generic_category(), "write index");
                pos += n;
            }
        };
        write_all(header_);
        write_all(rows_);
        write_all(upper_);
        if (fsync(fd))
            throw std::system_error(errno, std::generic_category(), "fsync");
        int rc = close(fd);
        fd = -1;
        if (rc)
            throw std::system_error(errno, std::generic_category(), "close");
        std::filesystem::rename(name, path);
    } catch (...) {
        if (fd >= 0)
            close(fd);
        unlink(name.c_str());
        throw;
    }
}
} // namespace ggm
