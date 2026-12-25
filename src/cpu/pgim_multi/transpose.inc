// Nomination transpose adapted from the disjoint PGIM research checkout 9711846.
struct Incoming {
    std::vector<size_t> starts;
    std::unique_ptr<Id[]> src;
};
Incoming reverse(const Table &table, Id limit) {
    Id n = table.n;
    std::vector<Id> counts(n);
    batches(n, 128, [&](Id lo, Id hi) {
        for (Id u = lo; u < hi; ++u)
            for (Id j = 0; j < std::min<Id>(table.size[u], limit); ++j)
                __atomic_fetch_add(&counts[table.row(u)[j]], 1u, __ATOMIC_RELAXED);
    });
    Incoming r;
    r.starts.resize(size_t(n) + 1);
    for (Id i = 0; i < n; ++i) {
        r.starts[i + 1] = r.starts[i] + counts[i];
        counts[i] = 0;
    }
    r.src.reset(new Id[r.starts.back()]);
    batches(n, 128, [&](Id lo, Id hi) {
        for (Id u = lo; u < hi; ++u)
            for (Id j = 0; j < std::min<Id>(table.size[u], limit); ++j) {
                Id v = table.row(u)[j];
                r.src[r.starts[v] + __atomic_fetch_add(&counts[v], 1u, __ATOMIC_RELAXED)] = u;
            }
    });
    return r;
}
// The large-matrix fallback scatters concurrently. Restore the source order
// observed by the striped transpose before adjacency rows are published.
Incoming ordered_reverse(const Table &table, Id limit) {
    auto r = reverse(table, limit);
    batches(table.n, 128, [&](Id lo, Id hi) {
        for (Id v = lo; v < hi; ++v)
            std::sort(r.src.get() + r.starts[v], r.src.get() + r.starts[v + 1]);
    });
    return r;
}
// Two short local coordinates fit in a word. Each destination stripe owns
// its CSR interval; source-block boundaries recover the full source ID.
Incoming reverse_striped(const Table &table, Id destinations = 0, Id limit = UINT32_MAX) {
    constexpr Id chunk_size = 16384, stripe_size = 8192, bits = 13;
    const Id n = table.n;
    const size_t chunks = (uint64_t(n) + chunk_size - 1) / chunk_size;
    if (!destinations)
        destinations = n;
    const size_t stripes = (uint64_t(destinations) + stripe_size - 1) / stripe_size;
    if (chunks * stripes > 8 * 1024 * 1024)
        return ordered_reverse(table, limit);
    std::vector<size_t> boundary(chunks * stripes);
    auto visit = [&](size_t chunk, auto fn) {
        Id begin = chunk * chunk_size, end = std::min<uint64_t>(n, uint64_t(begin) + chunk_size);
        for (Id u = begin; u < end; ++u) {
            const Id *row = table.row(u);
            for (Id j = 0; j < std::min<Id>(limit, table.size[u]); ++j)
                fn(u, row[j], j);
        }
    };
    parlay::parallel_for(
        0, chunks,
        [&](size_t c) {
            auto hist = boundary.data() + c * stripes;
            visit(c, [&](Id, Id v, Id) { ++hist[v >> bits]; });
        },
        1);
    std::vector<size_t> start(stripes + 1);
    for (size_t b = 0; b < stripes; ++b) {
        size_t sum = start[b];
        for (size_t c = 0; c < chunks; ++c) {
            size_t &h = boundary[c * stripes + b], count = h;
            h = sum;
            sum += count;
        }
        start[b + 1] = sum;
    }
    Incoming out;
    out.starts.resize(size_t(destinations) + 1);
    out.src.reset(new Id[start.back()]);
    parlay::parallel_for(
        0, chunks,
        [&](size_t c) {
            auto begin = boundary.data() + c * stripes;
            thread_local std::vector<size_t> write;
            write.assign(begin, begin + stripes);
            visit(c, [&](Id u, Id v, Id j) {
                const size_t dst = write[v >> bits]++;
                out.src[dst] = ((u % chunk_size) << bits) | (v % stripe_size);
            });
        },
        1);
    parlay::parallel_for(
        0, stripes,
        [&](size_t b) {
            size_t base = start[b], end = start[b + 1];
            thread_local std::vector<Id> records;
            thread_local std::vector<size_t> write;
            records.assign(out.src.get() + base, out.src.get() + end);
            size_t width = std::min<size_t>(stripe_size, destinations - b * stripe_size);
            write.assign(width, 0);
            for (Id k : records)
                ++write[k % stripe_size];
            size_t at = base;
            for (size_t v = 0; v < width; ++v) {
                size_t count = write[v];
                out.starts[b * stripe_size + v] = write[v] = at;
                at += count;
            }
            for (size_t c = 0; c < chunks; ++c) {
                size_t a = boundary[c * stripes + b],
                       z = c + 1 == chunks ? end : boundary[(c + 1) * stripes + b];
                for (size_t i = a; i < z; ++i) {
                    Id k = records[i - base];
                    const size_t dst = write[k % stripe_size]++;
                    out.src[dst] = Id(c * chunk_size) + (k >> bits);
                }
            }
        },
        1);
    out.starts[destinations] = start.back();
    return out;
}

// Leaf requests have far fewer destinations than vertex nominations. Each
// source block owns a contiguous slice of each destination's final list.
Incoming transpose_leaf_requests(const Table &table, Id leaves) {
    constexpr Id block_size = 16384;
    const size_t blocks = (size_t(table.n) + block_size - 1) / block_size;
    if (blocks * leaves > 16 * 1024 * 1024)
        return reverse_striped(table, leaves);
    std::vector<size_t> cursor(blocks * leaves);
    auto visit = [&](size_t b, auto accept) {
        Id end = std::min<size_t>(table.n, (b + 1) * block_size);
        for (Id u = b * block_size; u < end; ++u)
            for (Id j = 0; j < table.size[u]; ++j)
                accept(u, table.row(u)[j]);
    };
    parlay::parallel_for(
        0, blocks,
        [&](size_t b) {
            auto *row = cursor.data() + b * leaves;
            visit(b, [&](Id, Id dest) { ++row[dest]; });
        },
        1);
    Incoming out;
    out.starts.resize(size_t(leaves) + 1);
    batches(leaves, 64, [&](Id lo, Id hi) {
        for (Id v = lo; v < hi; ++v) {
            size_t sum = 0;
            for (size_t b = 0; b < blocks; ++b) {
                auto &at = cursor[b * leaves + v];
                size_t count = at;
                at = sum;
                sum += count;
            }
            out.starts[v + 1] = sum;
        }
    });
    std::partial_sum(out.starts.begin(), out.starts.end(), out.starts.begin());
    out.src.reset(new Id[out.starts.back()]);
    parlay::parallel_for(
        0, blocks,
        [&](size_t b) {
            auto *row = cursor.data() + b * leaves;
            for (Id v = 0; v < leaves; ++v)
                row[v] += out.starts[v];
            visit(b, [&](Id u, Id dest) { out.src[row[dest]++] = u; });
        },
        1);
    return out;
}
