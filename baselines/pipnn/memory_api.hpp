#pragma once
// C ABI keeps the author library and its Parlay version isolated from PGIM.
struct PipOptions {
    unsigned leaf_k, clusters, capacity, first, second, budget, per_level, leaders;
    unsigned fixed_leaders, hash_bits, table_size, degree, upper_degree;
    double fraction, alpha;
};
struct PipInput {
    unsigned n, dimension, degree;
    PipOptions options;
    void *context;
    const float *(*vector_at)(void *, unsigned);
    void (*put_row)(void *, unsigned, const unsigned *, unsigned);
};
extern "C" void pgim_pipnn_build_v2(PipInput input);
