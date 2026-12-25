#include "flat_internal.hpp"
#include <algorithm>
#include <fstream>
#include <cstdio>
#include <cstdlib>
#include <unistd.h>
#include <limits>
#include <stdexcept>

namespace ggm::flat {
namespace {
template <class T> void read(std::ifstream &file, T &value) {
    if (!file.read(reinterpret_cast<char *>(&value), sizeof(T)))
        throw std::runtime_error("truncated native graph header");
}
template <class T> void put(FILE *file, T value) {
    if (std::fwrite(&value, sizeof(value), 1, file) != 1)
        throw std::runtime_error("graph header write failed");
}
} // namespace

Graph Graph::load(const std::filesystem::path &path, Kind kind, bool allow_redundant) {
    static_assert(sizeof(unsigned) == 4);
    std::ifstream file(path, std::ios::binary);
    if (!file)
        throw std::runtime_error("cannot open graph " + path.string());
    uint64_t bytes = std::filesystem::file_size(path);
    unsigned width;
    Graph g;
    if (kind == Kind::vamana) {
        uint64_t expected, frozen;
        read(file, expected);
        read(file, width);
        read(file, g.entry_);
        read(file, frozen);
        if (expected != bytes || frozen != 0)
            throw std::invalid_argument(
                "expected a static DiskANN in-memory graph with zero frozen points");
        bytes -= 24;
    } else {
        read(file, width);
        read(file, g.entry_);
        bytes -= 8;
    }
    if (!bytes || bytes % 4 || bytes / 4 > g.words_.max_size())
        throw std::invalid_argument("invalid native graph length");
    g.words_.resize(bytes / 4);
    if (!file.read(reinterpret_cast<char *>(g.words_.data()), bytes))
        throw std::runtime_error("truncated graph");
    g.validate(allow_redundant);
    if (g.max_degree_ > width)
        throw std::invalid_argument("row exceeds native width header");
    return g;
}

void Graph::validate(bool allow_redundant) {
    for (size_t i = 0; i < words_.size();) {
        unsigned degree = words_[i];
        if (degree > words_.size() - i - 1 || offsets_.size() >= INT32_MAX)
            throw std::invalid_argument("invalid native adjacency length or count");
        offsets_.push_back(i);
        max_degree_ = std::max(max_degree_, degree);
        i += 1 + size_t(degree);
    }
    if (entry_ >= size())
        throw std::invalid_argument("invalid navigation entry");
    std::vector<unsigned> seen(size(), UINT32_MAX);
    for (unsigned u = 0; u < size(); ++u) {
        const unsigned *p = row(u);
        for (unsigned i = 1; i <= *p; ++i) {
            unsigned v = p[i];
            if (v >= size() || (!allow_redundant && (u == v || seen[v] == u)))
                throw std::invalid_argument("self, duplicate or invalid native edge at row " +
                                            std::to_string(u));
            self_edges_ += u == v;
            duplicate_edges_ += seen[v] == u;
            seen[v] = u;
        }
    }
}

Graph Graph::without_redundant_edges() const {
    Graph clean;
    clean.entry_ = entry_;
    clean.words_.reserve(words_.size());
    clean.offsets_.reserve(size());
    std::vector<unsigned> seen(size(), UINT32_MAX);
    for (unsigned u = 0; u < size(); ++u) {
        size_t start = clean.words_.size();
        clean.offsets_.push_back(start);
        clean.words_.push_back(0);
        auto p = row(u);
        for (unsigned i = 1; i <= *p; ++i) {
            unsigned v = p[i];
            if (v != u && seen[v] != u)
                clean.words_.push_back(v);
            seen[v] = u;
        }
        unsigned degree = clean.words_.size() - start - 1;
        clean.words_[start] = degree;
        clean.max_degree_ = std::max(clean.max_degree_, degree);
    }
    return clean;
}

Graph Graph::from_rows(unsigned entry, const Rows &rows) {
    Graph g;
    g.entry_ = entry;
    size_t words = rows.size();
    for (const auto &row : rows)
        words += row.size();
    g.words_.reserve(words);
    for (const auto &r : rows) {
        if (r.size() > UINT32_MAX)
            throw std::invalid_argument("row too long");
        g.words_.push_back(static_cast<unsigned>(r.size()));
        g.words_.insert(g.words_.end(), r.begin(), r.end());
    }
    g.validate();
    return g;
}

void Graph::save(const std::filesystem::path &path, Kind kind) const {
    if (!size())
        throw std::invalid_argument("empty graph");
    std::string temp = path.string() + ".tmp.XXXXXX";
    int fd = mkstemp(temp.data());
    if (fd < 0)
        throw std::runtime_error("cannot create output graph in " + path.parent_path().string());
    FILE *file = fdopen(fd, "wb");
    if (!file) {
        close(fd);
        unlink(temp.c_str());
        throw std::runtime_error("cannot open temporary graph");
    }
    try {
        if (kind == Kind::vamana)
            put<uint64_t>(file, 24 + 4ull * words_.size());
        put(file, max_degree_);
        put(file, entry_);
        if (kind == Kind::vamana)
            put<uint64_t>(file, 0);
        if (std::fwrite(words_.data(), sizeof(unsigned), words_.size(), file) != words_.size())
            throw std::runtime_error("graph adjacency write failed");
        int error = std::fclose(file);
        file = nullptr;
        if (error)
            throw std::runtime_error("graph close failed");
        std::filesystem::rename(temp, path);
    } catch (...) {
        if (file)
            std::fclose(file);
        unlink(temp.c_str());
        throw;
    }
}

size_t Graph::reachable() const {
    if (!size())
        return 0;
    std::vector<char> seen(size());
    std::vector<unsigned> queue{entry_};
    seen[entry_] = true;
    for (size_t i = 0; i < queue.size(); ++i) {
        const auto *p = row(queue[i]);
        for (unsigned j = 1; j <= *p; ++j)
            if (!seen[p[j]]) {
                seen[p[j]] = true;
                queue.push_back(p[j]);
            }
    }
    return queue.size();
}
} // namespace ggm::flat
