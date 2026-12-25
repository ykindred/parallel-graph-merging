template <class Launch> void dispatch_pruning(unsigned options, Launch launch) {
            launch(std::true_type{}, std::false_type{});
}
struct NeedsHostPruning {
    const U *records;
    __device__ bool operator()(U slot) const {
        return records[size_t(slot) * 65] == ~0u;
    }
};

struct DeviceRows {
    U *records = nullptr, *labels = nullptr;
    U active = 0;
};
void select_native(const MergeConfig &c, BuildStats &st, SelectedRows &result, DeviceRows &device,
                   Stats &stats, bool detail, bool native, bool keep_device, unsigned options) {
    const size_t slots = size_t(s.ns) * 32;
    U *fwd = alloc<U>(size_t(s.ns) * 65);
    Q *keys = alloc<Q>(slots);
    Q *fw_counts = alloc<Q>(s.ns);
    const auto factor =
        c.pruning.forward == ForwardPruning::relaxed ? c.pruning.relaxed_squared_factor : 1.f;
    if (s.dim <= 128) {
        auto launch = [&](auto sorted, auto cache) {
            compact_forward<decltype(sorted)::value, decltype(cache)::value>
                <<<(s.ns + 3) / 4, 128>>>(s.a, s.b, s.ns, s.dim, s.stride, s.offset, s.cross, s.cd,
                                          s.width, fwd, keys, fw_counts, {factor},c.nomination!=Nomination::all_edges,c.forward_limit);
        };
        dispatch_pruning(options, launch);
    } else {
        forward<40><<<s.ns, 32>>>(s.a, s.b, s.ns, s.dim, s.stride, s.offset, s.cross, s.cd, s.width,
                                  fwd, keys, fw_counts, ForwardOcclusion{factor}, 40, 40,c.nomination!=Nomination::all_edges,c.forward_limit);
    }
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
    auto historical = [&](const U *work, U nrows) {
        if (nrows)
            reverse_queued<<<nrows, 32>>>(s.a, s.b, s.ns, s.n, s.dim, s.stride, s.offset, fwd, keys,
                                          bounds, rows, counts, error, ids, work, sparse);
    };
    bool may_need_host = pending != 0;
    if (detail && queue) {
        U *bucket = alloc<U>(active);
        U low = 0;
        auto src = thrust::device_pointer_cast(queue);
        auto dst = thrust::device_pointer_cast(bucket);
        for (U high : {68u, 72u, 80u, 96u, 128u, 256u, ~0u}) {
            U size = thrust::copy_if(thrust::device, src, src + pending, dst,
                                     ReceiverBin{bounds, fwd, s.ns, low, high}) -
                     dst;
            EventPair timer;
            timer.start();
            historical(bucket, size);
            stats.receiver_bin_ms.push_back(timer.stop());
            stats.receiver_bin_rows.push_back(size);
            low = high;
        }
    } else if (native && queue && pending && s.dim <= 128) {
        U *long_rows = alloc<U>(pending), *long_count = alloc<U>(1);
        ck(cudaMemset(long_count, 0, sizeof(U)));
        auto launch = [&](auto sorted, auto cache) {
            compact_reverse<4, decltype(sorted)::value, decltype(cache)::value>
                <<<(pending + 3) / 4, 128>>>(s.a, s.b, s.ns, s.dim, s.stride, s.offset, keys,
                                             bounds, ids, sparse, queue, pending, rows, counts,
                                             long_rows, long_count);
        };
            dispatch_pruning(options, launch);
        U remaining;
        ck(cudaMemcpy(&remaining, long_count, sizeof(U), cudaMemcpyDeviceToHost));
        historical(long_rows, remaining);
        may_need_host = remaining != 0;
    } else {
        historical(queue, pending);
    }
    ck(cudaDeviceSynchronize());
    check(error);
    st.reverse_distances = sum_stats(counts, active);
    device = {rows, ids, active};
    st.materialized_rows = active;
    if (keep_device &&
        (!may_need_host || thrust::find_if(thrust::device, first, first + active,
                                           NeedsHostPruning{rows}) == first + active))
        return;
    result.records.resize(size_t(active) * 65);
    result.labels.resize(sparse ? touched : 0);
    ck(cudaMemcpy(result.records.data(), rows, result.records.size() * 4, cudaMemcpyDeviceToHost));
    if (!result.labels.empty())
        ck(cudaMemcpy(result.labels.data(), ids, touched * 4, cudaMemcpyDeviceToHost));
    st.adjacency_download_bytes = 4 * (result.records.size() + result.labels.size());
    sparse_overflow(s.hosta, s.hostb, s.ns, s.n, s.dim, s.stride, s.offset, fwd, keys, bounds,
                    result.records.data(), result.labels, active, sparse, st);
    if (keep_device)
        upload(rows, result.records.data(), result.records.size());
}
