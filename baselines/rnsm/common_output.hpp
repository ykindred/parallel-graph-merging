#pragma once
#include <array>
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <cerrno>
#include <fcntl.h>
#include <unistd.h>
#include <sys/stat.h>
#include <string>
#include <stdexcept>
#include <vector>
#include <limits>
#include <iostream>
namespace native_writer {
using Timer = std::chrono::steady_clock;
inline double clock_s() {
    return std::chrono::duration<double>(Timer::now().time_since_epoch()).count();
}
inline void require(bool ok, const char *what) {
    if (!ok)
        throw std::runtime_error(std::string(what) + " errno=" + std::to_string(errno));
}
class Fd {
  public:
    int id;
    explicit Fd(int fd) : id(fd) {
        require(id >= 0, "open");
    }
    ~Fd() {
        if (id >= 0)
            ::close(id);
    }
    void checked_close() {
        int f = id;
        id = -1;
        require(::close(f) == 0, "close");
    }
};
struct FileWriter {
    int fd;
    uint64_t bytes = 0, calls = 0;
    void append(const void *data, size_t n) {
        auto p = static_cast<const char *>(data);
        while (n) {
            ssize_t w = ::write(fd, p, n);
            if (w < 0 && errno == EINTR)
                continue;
            require(w > 0, "write");
            p += w;
            n -= w;
            bytes += w;
            ++calls;
        }
    }
};
struct Header {
    std::array<char, 96> raw{};
    size_t used = 0;
    template <class T> void append(const T &value) {
        require(used + sizeof(T) <= raw.size(), "header capacity");
        std::memcpy(raw.data() + used, &value, sizeof(T));
        used += sizeof(T);
    }
};
template <class Index> uint64_t save(Index &h, const std::string &path) {
    double start = clock_s();
    size_t n = h.cur_element_count;
    require(h.maxlevel_ == 0 && h.maxM0_ == 64, "flat form");
    uint64_t edges = 0;
    for (size_t i = 0; i < n; ++i) {
        auto row = h.get_linklist0(i);
        auto d = h.getListCount(row);
        require(d <= 64, "degree");
        edges += d;
        std::fill(row + 1 + d, row + 65, 0);
    }
    double canonical = clock_s();
    Header hdr;
    hdr.append(h.offsetLevel0_);
    hdr.append(h.max_elements_);
    hdr.append(n);
    hdr.append(h.size_data_per_element_);
    hdr.append(h.label_offset_);
    hdr.append(h.offsetData_);
    hdr.append(h.maxlevel_);
    hdr.append(h.enterpoint_node_);
    hdr.append(h.maxM_);
    hdr.append(h.maxM0_);
    hdr.append(h.M_);
    hdr.append(h.mult_);
    hdr.append(h.ef_construction_);
    require(hdr.used == 96, "header length");
    std::vector<uint32_t> levels(n);
    for (size_t i = 0; i < n; ++i) {
        require(h.element_levels_[i] == 0, "nonflat level");
        levels[i] = 0;
    }
    double encoded = clock_s();
    const size_t expected = 96 + n * (h.size_data_per_element_ + sizeof(uint32_t));
    // The caller supplies a fresh filename for each trial. Never replace an existing result.
    Fd fd(::open(path.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0600));
    double opened = clock_s();
    FileWriter writer{fd.id};
    writer.append(hdr.raw.data(), hdr.raw.size());
    writer.append(h.data_level0_memory_, n * h.size_data_per_element_);
    writer.append(levels.data(), levels.size() * sizeof(uint32_t));
    struct stat st {};
    require(::fstat(fd.id, &st) == 0 && uint64_t(st.st_size) == expected &&
                writer.bytes == expected,
            "output size/write accounting");
    double written = clock_s();
    require(::fsync(fd.id) == 0, "fsync file");
    double persisted = clock_s();
    fd.checked_close();
    double closed = clock_s();
    auto slash = path.find_last_of('/');
    std::string parent = slash == std::string::npos ? "." : path.substr(0, slash);
    Fd dir(::open(parent.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC));
    require(::fsync(dir.id) == 0, "fsync directory");
    dir.checked_close();
    double end = clock_s();
    std::cout << "OUTPUT " << canonical - start << " " << encoded - canonical << " "
              << opened - encoded << " " << written - opened << " " << persisted - written << " "
              << closed - persisted << " " << end - closed << " " << end - start << " "
              << writer.bytes << " " << writer.calls << " " << st.st_blocks << " " << edges << '\n';
    return edges;
}
} // namespace native_writer
template <class Index, class Source>
void initialize_full_result(Index &result, Source &a, Source &b) {
    result.globalid_offset = {0, static_cast<unsigned>(a.cur_element_count)};
    result.init_merge_graph_level0({&a, &b});
}
template <class Index> uint64_t persist_full_result(Index &result, const std::string &path) {
    return native_writer::save(result, path);
}
