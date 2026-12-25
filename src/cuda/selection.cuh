
void select_rows(const MergeConfig &c, BuildStats &st, SelectedRows &result) {
    const size_t slots = size_t(s.ns) * 32;
    U *fwd = alloc<U>(size_t(s.ns) * 65);
    Q *keys = alloc<Q>(slots);
    Q *fw_counts = alloc<Q>(s.ns);
    const auto factor =
        c.pruning.forward == ForwardPruning::relaxed ? c.pruning.relaxed_squared_factor : 1.f;
    forward<40><<<s.ns, 32>>>(s.a, s.b, s.ns, s.dim, s.stride, s.offset, s.cross, s.cd, s.width,
                              fwd, keys, fw_counts, ForwardOcclusion{factor}, 40, 40,c.nomination!=Nomination::all_edges,c.forward_limit);
    ck(cudaDeviceSynchronize());
    st.forward_distances = sum_stats(fw_counts, s.ns);
    auto ptr = thrust::device_pointer_cast(keys);
    thrust::sort(ptr, ptr + slots);
    const U nb = s.n - s.ns;
    // Determine density from sorted small-side nominations, without a pass over B.
    const U head_capacity = std::min<size_t>(nb, slots);
    U *heads = alloc<U>(head_capacity);
    auto first = thrust::make_counting_iterator<U>(0);
    auto h = thrust::device_pointer_cast(heads);
    const U touched =
        thrust::copy_if(thrust::device, first, first + U(slots), h, BHead{keys, s.ns}) - h;
    const bool sparse = c.pruning.receiver == Receiver::sparse ||
                        (c.pruning.receiver == Receiver::automatic && uint64_t(touched) * 2 < nb);
    st.sparse = sparse;
    st.recipient_rows = touched;
    const U active = sparse ? s.ns + touched : s.n;
    U *bounds = alloc<U>(size_t(active) + 1);
    U *ids = nullptr;
    if (sparse) {
        ids = alloc<U>(std::max(1u, touched));
        active_ranges<<<(active + 256) / 256, 256>>>(keys, U(slots), s.ns, s.n, heads, active,
                                                     bounds, ids);
    } else
        boundaries<<<(s.n + 256) / 256, 256>>>(keys, slots, s.n, bounds);
    U valid_votes;
    ck(cudaMemcpy(&valid_votes,bounds+active,sizeof(U),cudaMemcpyDeviceToHost));
    st.nominations=valid_votes;
    U *rows = alloc<U>(size_t(active) * 65);
    Q *counts = alloc<Q>(active);
    int *error = alloc<int>(1);
    ck(cudaMemset(error, 0, sizeof(int)));
    U pending = active;
    U *queue = nullptr;
    if (c.pruning.overflow_only) {
        queue = alloc<U>(active);
        U *tail = alloc<U>(1);
        ck(cudaMemset(tail, 0, 4));
        union_or_queue<<<(active + 3) / 4, 128>>>(s.b, s.ns, s.stride, fwd, keys, bounds, ids,
                                                  sparse, active, rows, queue, tail, counts);
        ck(cudaMemcpy(&pending, tail, 4, cudaMemcpyDeviceToHost));
        st.overflow_rows = pending;
    }
    if (pending)
        reverse_queued<<<pending, 32>>>(s.a, s.b, s.ns, s.n, s.dim, s.stride, s.offset, fwd, keys,
                                        bounds, rows, counts, error, ids, queue, sparse);
    ck(cudaDeviceSynchronize());
    check(error);
    st.reverse_distances = sum_stats(counts, active);
    result.records.resize(size_t(active) * 65);
    result.labels.resize(sparse ? touched : 0);
    ck(cudaMemcpy(result.records.data(), rows, result.records.size() * 4, cudaMemcpyDeviceToHost));
    if (!result.labels.empty())
        ck(cudaMemcpy(result.labels.data(), ids, touched * 4, cudaMemcpyDeviceToHost));
    st.adjacency_download_bytes = 4 * (result.records.size() + result.labels.size());
    st.materialized_rows = active;
    sparse_overflow(s.hosta, s.hostb, s.ns, s.n, s.dim, s.stride, s.offset, fwd, keys, bounds,
                    result.records.data(), result.labels, active, sparse, st);
}
