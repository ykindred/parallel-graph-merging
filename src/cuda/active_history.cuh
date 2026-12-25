// Same coordinates use identical lane arithmetic in every round. Ties prefer the
// earlier round, then proposal order. This makes the narrower history a prefix.
__global__ void initialize_publication(U n, U *flags) {
    U u = blockIdx.x * blockDim.x + threadIdx.x;
    if (u < n)
        flags[u] = 0xff00u;
}
__global__ void accumulate(U n, Pool cur, Pool prev, Pool dest, bool first, const U *flags,
                           U *next_flags, U expansions) {
    U u = blockIdx.x * blockDim.x + threadIdx.x;
    if (u >= n)
        return;
    size_t l = size_t(u) * cur.pitch, h = size_t(u) * dest.pitch;
    U i = 0, j = 0, k = 0, c = cur.w[u], o = first ? 0 : prev.w[u];
    float last = -1;
    U equal = 0;
    while ((i < c || j < o) && k < dest.pitch) {
        bool take = j < o && (i == c || prev.d[h + j] <= cur.d[l + i]);
        float d = take ? prev.d[h + j] : cur.d[l + i];
        U v = take ? prev.id[h + j++] : cur.id[l + i++];
        if (d != last) {
            equal = k;
            last = d;
        }
        bool seen = false;
        for (U z = equal; z < k; ++z)
            seen |= dest.id[h + z] == v;
        if (!seen) {
            dest.id[h + k] = v;
            dest.d[h + k++] = d;
        }
    }
    // The low bits follow expanded IDs; the high bits publish first entries into the prefix.
    // Seed scores are recomputed in round one, so match by ID even when ties reorder.
    if (next_flags) {
        U pw = min(8u, prev.w[u]), expanded = flags[u] & 255u, next = 0;
        for (U j = 0; j < pw && expansions; ++j)
            if (!(expanded & (1u << j))) {
                expanded |= 1u << j;
                --expansions;
            }
        for (U j = 0; j < min(k, 8u); ++j) {
            U id = dest.id[h + j], slot = 0;
            while (slot < pw && prev.id[size_t(u) * prev.pitch + slot] != id)
                ++slot;
            if (slot == pw)
                next |= 1u << (8 + j);
            else
                next |= ((expanded >> slot) & 1u) << j;
        }
        next_flags[u] = next;
    }
    dest.w[u] = k;
    for (U z = k; z < dest.pitch; ++z) {
        dest.id[h + z] = ~0u;
        dest.d[h + z] = CUDART_INF_F;
    }
}
