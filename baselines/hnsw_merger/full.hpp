#pragma once
#include "../../src/internal.hpp"
#include "../rnsm/common_output.hpp"

namespace hm {
// GGM has checked the public input and remapped internal IDs to local labels.
inline void prepare_upper(const ggm::Index &src, Hnsw &h, CountedSpace &space) {
    h.maxlevel_ = src.max_level();
    const auto &tail = ggm::IndexBuilder::upper(src);
    const char *p = tail.data();
    const auto distance = space.get_dist_func();
    for (unsigned i = 0; i < src.size(); ++i) {
        unsigned bytes;
        std::memcpy(&bytes, p, 4);
        p += 4;
        if (!bytes)
            continue;
        const unsigned level = bytes / h.size_links_per_element_;
        h.linkLists_[i] = static_cast<char *>(std::malloc(bytes));
        h.dist_linkLists_[i] =
            static_cast<char *>(std::malloc(level * h.size_dist_links_per_element_));
        if (!h.linkLists_[i] || !h.dist_linkLists_[i]) {
            std::free(h.linkLists_[i]);
            std::free(h.dist_linkLists_[i]);
            throw std::bad_alloc();
        }
        h.element_levels_[i] = level;
        std::memcpy(h.linkLists_[i], p, bytes);
        p += bytes;
    }
#pragma omp parallel for schedule(static)
    for (unsigned i = 0; i < src.size(); ++i) {
        for (int l = 1; l <= h.element_levels_[i]; ++l) {
            const auto *row = h.get_linklist(i, l);
            auto *ds = h.get_dist(i, l);
            for (unsigned j = 0; j < h.getListCount(const_cast<unsigned *>(row)); ++j)
                ds[j] =
                    distance(src.vector(i), src.vector(row[1 + j]), space.get_dist_func_param());
        }
    }
}

// Persist the common HNSW representation. Distance caches are native merger scratch.
inline uint64_t write_full(Hnsw &h, const std::filesystem::path &file) {
    native_writer::Header head;
    const size_t n = h.cur_element_count;
    head.append(h.offsetLevel0_);
    head.append(h.max_elements_);
    head.append(n);
    head.append(h.size_data_per_element_);
    head.append(h.label_offset_);
    head.append(h.offsetData_);
    head.append(h.maxlevel_);
    head.append(h.enterpoint_node_);
    head.append(h.maxM_);
    head.append(h.maxM0_);
    head.append(h.M_);
    head.append(h.mult_);
    head.append(h.ef_construction_);
    native_writer::Fd fd(::open(file.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0600));
    native_writer::FileWriter writer{fd.id};
    writer.append(head.raw.data(), head.used);
    writer.append(h.data_level0_memory_, n * h.size_data_per_element_);
    std::vector<char> buf;
    buf.reserve(1 << 20);
    uint64_t edges = 0;
    for (unsigned u = 0; u < n; ++u) {
        edges += h.getListCount(h.get_linklist0(u));
        unsigned bytes = h.element_levels_[u] * h.size_links_per_element_;
        size_t at = buf.size();
        buf.resize(at + 4 + bytes);
        std::memcpy(buf.data() + at, &bytes, 4);
        if (bytes)
            std::memcpy(buf.data() + at + 4, h.linkLists_[u], bytes);
        if (buf.size() >= 1 << 20) {
            writer.append(buf.data(), buf.size());
            buf.clear();
        }
    }
    writer.append(buf.data(), buf.size());
    native_writer::require(::fsync(fd.id) == 0, "sync multilayer output");
    fd.checked_close();
    return edges;
}
} // namespace hm
