struct OverflowPair {
    float d;
    U id;
};
static void overflow_push(OverflowPair *a, int &n, OverflowPair v) {
    int hole = n++;
    while (hole > 0) {
        int parent = (hole - 1) / 2;
        if (!(a[parent].d < v.d))
            break;
        a[hole] = a[parent];
        hole = parent;
    }
    a[hole] = v;
}
static OverflowPair overflow_pop(OverflowPair *a, int &n) {
    OverflowPair root = a[0], value = a[--n];
    if (!n)
        return root;
    int hole = 0, child = 2;
    while (child < n) {
        if (a[child].d < a[child - 1].d)
            --child;
        a[hole] = a[child];
        hole = child;
        child = 2 * (hole + 1);
    }
    if (child == n) {
        a[hole] = a[child - 1];
        hole = child - 1;
    }
    while (hole > 0) {
        int parent = (hole - 1) / 2;
        if (!(a[parent].d < value.d))
            break;
        a[hole] = a[parent];
        hole = parent;
    }
    a[hole] = value;
    return root;
}
static float overflow_distance(const char *a, const char *b, U ns, U dim, U stride, U offset, U u,
                               U v) {
    const float *x = reinterpret_cast<const float *>((u < ns ? a : b) +
                                                     size_t(u < ns ? u : u - ns) * stride + offset);
    const float *y = reinterpret_cast<const float *>((v < ns ? a : b) +
                                                     size_t(v < ns ? v : v - ns) * stride + offset);
    float lane[32]{};
    for (U i = 0; i < 32; ++i)
        for (U j = i; j < dim; j += 32) {
            float delta = x[j] - y[j];
            volatile float product = delta * delta;
            lane[i] = lane[i] + product;
        }
    // Read higher lanes first to emulate a synchronous shuffle down.
    for (int step = 16; step; step /= 2)
        for (int i = 0; i < 32 - step; ++i)
            lane[i] = lane[i] + lane[i + step];
    return lane[0];
}
static void sparse_overflow(const char *hosta, const char *hostb, U ns, U n, U dim, U stride,
                            U offset, const U *fwd, const Q *keys, const U *starts, U *out,
                            const std::vector<U> &labels, U active, bool sparse, BuildStats &st) {
    size_t rows = 0;
    Q ndc = 0, downloaded = 0;
    for (U slot = 0; slot < active; ++slot) {
        U u = !sparse || slot < ns ? slot : labels[slot - ns];
        if (out[size_t(slot) * 65] != std::numeric_limits<U>::max())
            continue;
        ++rows;
        U bounds[2];
        ck(cudaMemcpy(bounds, starts + slot, sizeof(bounds), cudaMemcpyDeviceToHost));
        downloaded += sizeof(bounds);
        if (bounds[1] < bounds[0])
            throw std::runtime_error("invalid overflow reverse bounds");
        std::vector<Q> incoming(bounds[1] - bounds[0]);
        if (!incoming.empty()) {
            ck(cudaMemcpy(incoming.data(), keys + bounds[0], incoming.size() * sizeof(Q),
                          cudaMemcpyDeviceToHost));
            downloaded += incoming.size() * sizeof(Q);
        }
        U forward_row[65];
        const U *old = nullptr;
        if (u < ns) {
            ck(cudaMemcpy(forward_row, fwd + size_t(u) * 65, sizeof(forward_row),
                          cudaMemcpyDeviceToHost));
            downloaded += sizeof(forward_row);
            old = forward_row;
        } else
            old = reinterpret_cast<const U *>(hostb + size_t(u - ns) * stride);
        U old_count = old[0] & 65535u;
        if (old_count > 64)
            throw std::runtime_error("invalid overflow old degree");
        std::vector<OverflowPair> cand;
        cand.reserve(old_count + incoming.size());
        std::unordered_set<U> seen;
        seen.reserve(old_count + incoming.size());
        for (U j = 0; j < old_count; ++j) {
            U v = old[j + 1] + (u < ns ? 0 : ns);
            if (v >= n || v == u)
                throw std::runtime_error("invalid overflow old edge");
            if (seen.insert(v).second)
                cand.push_back({0, v});
        }
        for (Q key : incoming) {
            U v = U(key);
            if (U(key >> 32) != u || v >= ns || v == u)
                throw std::runtime_error("invalid overflow reverse edge");
            if (seen.insert(v).second)
                cand.push_back({0, v});
        }

        for (auto &x : cand) {
            x.d = overflow_distance(hosta, hostb, ns, dim, stride, offset, u, x.id);
            ++ndc;
        }
        std::sort(cand.begin(), cand.end(), [](const OverflowPair &x, const OverflowPair &y) {
            return x.d < y.d || (x.d == y.d && x.id > y.id);
        });
        OverflowPair chosen[64], heap[64];
        int selected = 0, hn = 0;
        for (const auto &x : cand) {
            if (selected >= 64)
                break;
            bool good = true;
            for (int k = 0; k < selected; ++k) {
                float d =
                    overflow_distance(hosta, hostb, ns, dim, stride, offset, chosen[k].id, x.id);
                ++ndc;
                if (d < x.d) {
                    good = false;
                    break;
                }
            }
            if (good)
                chosen[selected++] = x;
        }
        for (int j = 0; j < selected; ++j)
            overflow_push(heap, hn, chosen[j]);
        out[size_t(slot) * 65] = selected;
        for (int j = 0; j < selected; ++j)
            out[size_t(slot) * 65 + j + 1] = overflow_pop(heap, hn).id;
    }
    st.host_fallback_rows = rows;
    st.reverse_distances += ndc;
    st.fallback_download_bytes = downloaded;
}
