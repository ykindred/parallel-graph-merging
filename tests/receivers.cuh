// This synthetic test enters Stage 3 with controlled nominations; it never enters timed results.
namespace ggm {
void exercise_receivers(bool empty) {
    const U na = 2107, nb = 100, n = na + nb, dim = 12, offset = 65 * 4, stride = offset + dim * 4;
    std::vector<char> a(size_t(na) * stride), b(size_t(nb) * stride);
    auto init = [&](std::vector<char> &buf, U count, bool side) {
        for (U i = 0; i < count; ++i) {
            U *row = reinterpret_cast<U *>(&buf[size_t(i) * stride]);
            if (side) {
                row[0] = 2;
                row[1] = (i + 1) % nb;
                row[2] = (i + 3) % nb;
            } else if (i == 0) {
                row[0] = 1;
                row[1] = 1;
            } else {
                row[0] = 1;
                row[1] = 0;
            }
            float *v = reinterpret_cast<float *>(&buf[size_t(i) * stride + offset]);
            for (U j = 0; j < dim; ++j)
                v[j] = float((i * 77 + j * 49 + (side ? 208 : 19)) % 997) / 997.f;
        }
    };
    init(a, na, false);
    init(b, nb, true);
    Arena arena;
    prepare(a.data(), b.data(), na, nb, dim, stride, offset);
    std::vector<U> ids(size_t(na) * 40, ~0u), width(na, 0);
    std::vector<float> dist(ids.size(), INFINITY);
    for (U i = 0; i < na && !empty; ++i) {
        std::vector<U> targets = {77};
        if (i % 16 == 0)
            targets.push_back(3);
        if (i < 62)
            targets.push_back(12);
        if (i < 63)
            targets.push_back(14);
        for (U v : targets) {
            size_t p = size_t(i) * 40 + width[i]++;
            ids[p] = v;
            dist[p] = overflow_distance(a.data(), b.data(), na, dim, stride, offset, i, na + v);
        }
    }
    upload(s.cross, ids.data(), ids.size());
    upload(s.cd, dist.data(), dist.size());
    upload(s.width, width.data(), width.size());
    MergeConfig c;
    c.pruning.receiver = Receiver::dense;
    c.pruning.overflow_only = false;
    BuildStats original;
    SelectedRows reference;
    select_rows(c, original, reference);
    auto &ref = reference.records;
    for (bool sparse : {false, true}) {
        c.pruning.receiver = sparse ? Receiver::sparse : Receiver::dense;
        c.pruning.overflow_only = true;
        BuildStats st;
        SelectedRows selected;
        select_rows(c, st, selected);
        auto &got = selected.records;
        auto &labels = selected.labels;
        if (st.reverse_distances != original.reverse_distances ||
            st.forward_distances != original.forward_distances ||
            st.host_fallback_rows != (empty ? 1 : 2) || st.overflow_rows != (empty ? 1 : 4))
            throw std::runtime_error("work or fallback mismatch");
        U slots = sparse ? na + labels.size() : n, slot = na;
        if (sparse && ((empty && labels.size() != 0) || (!empty && labels.size() != 4)))
            throw std::runtime_error("wrong recipients");
        for (U u = 0; u < n; ++u) {
            const U *want = ref.data() + size_t(u) * 65;
            const U *row = nullptr;
            if (!sparse || u < na)
                row = got.data() + size_t(u) * 65;
            else if (slot < slots && na + 0u <= u && labels[slot - na] == u)
                row = got.data() + size_t(slot++) * 65;
            if (row) {
                if (row[0] != want[0] || !std::equal(row + 1, row + 1 + row[0], want + 1))
                    throw std::runtime_error("changed row");
            } else {
                const U *old = (const U *)(b.data() + size_t(u - na) * stride);
                if (old[0] != want[0])
                    throw std::runtime_error("changed untouched degree");
                for (U j = 1; j <= old[0]; ++j)
                    if (want[j] != na + old[j])
                        throw std::runtime_error("changed untouched target");
            }
        }
        if (!empty && (ref[size_t(na + 12) * 65] != 64 || ref[size_t(na + 14) * 65] >= 64))
            throw std::runtime_error("capacity boundary");
        std::cout << "SYNTHETIC_OK " << empty << " " << sparse << " " << slots << " "
                  << labels.size() << std::endl;
    }
}
} // namespace ggm
