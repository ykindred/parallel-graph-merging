// Separate diagnostic launches; the timed merge does not allocate these arrays.
struct ReceiverBin {
    const U *bounds;
    const U *fwd;
    U ns, low, high;
    __device__ bool operator()(U slot) const {
        U old = slot < ns ? fwd[size_t(slot) * 65] : 64;
        U upper = old + bounds[slot + 1] - bounds[slot];
        return upper > low && upper <= high;
    }
};
