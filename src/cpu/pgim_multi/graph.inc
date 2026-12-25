void Graph::assemble(std::vector<Index> &inputs, std::vector<unsigned> &owner, bool segmented,
                     unsigned entry, bool reuse_edges) {
    if (!segmented) {
        meta_ = IndexBuilder::assemble_multi(inputs, owner, &inputs);
        return;
    }
    parts_ = std::move(inputs);
    meta_ = IndexBuilder::flat_metadata(parts_[0], parts_[1]);
    for (size_t i = 2; i < parts_.size(); ++i)
        meta_ = IndexBuilder::flat_metadata(meta_, parts_[i]);
    IndexBuilder::set_entry(meta_, entry);
    unsigned first = 0;
    for (size_t s = 0; s < parts_.size(); ++s) {
        auto &part = parts_[s];
        IndexBuilder::release_upper(part);
        blocks_.push_back({reinterpret_cast<char *>(IndexBuilder::mutable_row(part, 0)), first});
        first += part.size();
    }
    owners_ = owner.data();
    const unsigned bytes = stride();
    parlay::parallel_for(
        0, (size_t(size()) + 255) / 256,
        [&](size_t block) {
            unsigned u = block * 256, end = std::min<uint64_t>(size(), uint64_t(u) + 256);
            size_t s = std::upper_bound(blocks_.begin(), blocks_.end(), u,
                                        [](unsigned id, const Block &b) { return id < b.first; }) -
                       blocks_.begin() - 1;
            while (u < end) {
                auto &b = blocks_[s];
                unsigned limit = std::min(end, b.first + parts_[s].size());
                for (; u < limit; ++u) {
                    owner[u] = s;
                    auto p = b.base + size_t(u - b.first) * bytes;
                    auto row = reinterpret_cast<unsigned *>(p);
                    // The all-vector control uses the same records but no input adjacency.
                    if (!reuse_edges) row[0] = 0;
                    for (unsigned j = 1; j <= row[0]; ++j)
                        row[j] += b.first;
                    std::fill(row + 1 + row[0], row + 65, 0u);
                    const uint64_t label = u;
                    std::memcpy(p + bytes - sizeof(label), &label, sizeof(label));
                }
                ++s;
            }
        },
        1);
}
void Graph::take_owners(std::vector<unsigned> owner) {
    if (segmented()) {
        owned_owners_ = std::move(owner);
        owners_ = owned_owners_.data();
    }
}
void Graph::finish(unsigned entry, unsigned threads, Stats &stats) {
    if (!segmented()) {
        IndexBuilder::finish_multi_layer0(meta_, entry);
        connect_native(meta_, nullptr, stats, threads);
        return;
    }
    const double start = now();
    auto edges = [&](unsigned u) {
        const auto r = row(u);
        return std::make_pair(r + 1, r[0]);
    };
    auto put = [&](unsigned u, unsigned slot, unsigned v) {
        auto r = mutable_row(u);
        if (slot == r[0])
            ++r[0];
        r[1 + slot] = v;
    };
    auto distance = [&](unsigned u, unsigned v) {
#ifdef GGM_RELEASE_COUNTERS
        ++release_counts::local().l2;
#endif
        auto a = vector(u), b = vector(v);
        float d = 0;
        for (unsigned j = 0; j < dimension(); ++j) {
            float delta = a[j] - b[j];
            d += delta * delta;
        }
        return d;
    };
    connect_native_rows(size(), entry, 64, threads, edges, put, distance, stats);
    stats.connectivity_seconds = now() - start;
}
void Graph::save(const std::filesystem::path &path) const {
    if (!segmented()) {
        meta_.save(path);
        return;
    }
    // The frozen metadata writer supplies the exact native header. Every
    // row and the entry have already been finalized inside the core timer.
    auto pattern = path.string() + ".segments-XXXXXX";
    int fd = mkstemp(pattern.data());
    if (fd < 0)
        throw std::system_error(errno, std::generic_category(), "create segmented output");
    close(fd);
    struct Remove {
        std::string path;
        ~Remove() {
            std::error_code e;
            std::filesystem::remove(path, e);
        }
    } cleanup{pattern};
    meta_.save(pattern);
    std::ofstream stream(pattern, std::ios::binary | std::ios::app);
    stream.exceptions(std::ios::badbit | std::ios::failbit);
    for (const auto &p : parts_)
        stream.write(p.records(), size_t(p.size()) * p.stride());
    stream.close();
    std::filesystem::resize_file(pattern,
                                 std::filesystem::file_size(pattern) + uint64_t(size()) * 4);
    std::filesystem::create_hard_link(pattern, path);
}
