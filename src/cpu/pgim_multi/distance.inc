template <int D> float squared(const float *a, const float *b, Id dim) {
    float z = 0;
#pragma omp simd reduction(+ : z)
    for (Id d = 0; d < (D ? Id(D) : dim); ++d) {
        float v = a[d] - b[d];
        z += v * v;
    }
    return z;
}

// Four independent sums reduce the dependency length for full-dimensional L2.
// FP32 throughout, including the remainder of vectors not divisible by 16.
template <int D, bool Vector = true> inline float local_l2(const float *a, const float *b, Id dim) {
    COUNT_L2();
#if defined(__AVX512F__)
    if constexpr (Vector) {
        const Id n = D ? Id(D) : dim;
        __m512 s0 = _mm512_setzero_ps(), s1 = s0, s2 = s0, s3 = s0;
        auto block = [&](Id off, __m512 &acc) {
            const auto d = _mm512_sub_ps(_mm512_loadu_ps(a + off), _mm512_loadu_ps(b + off));
            acc = _mm512_fmadd_ps(d, d, acc);
        };
        Id i = 0;
        for (; i + 64 <= n; i += 64) {
            block(i, s0);
            block(i + 16, s1);
            block(i + 32, s2);
            block(i + 48, s3);
        }
        if (i + 16 <= n) {
            block(i, s0);
            i += 16;
        }
        if (i + 16 <= n) {
            block(i, s1);
            i += 16;
        }
        if (i + 16 <= n) {
            block(i, s2);
            i += 16;
        }
        if (i < n) {
            const __mmask16 m = (1u << (n - i)) - 1u;
            const auto d =
                _mm512_sub_ps(_mm512_maskz_loadu_ps(m, a + i), _mm512_maskz_loadu_ps(m, b + i));
            s3 = _mm512_fmadd_ps(d, d, s3);
        }
        return _mm512_reduce_add_ps(_mm512_add_ps(_mm512_add_ps(s0, s1), _mm512_add_ps(s2, s3)));
    }
#endif
    return squared<D>(a, b, dim);
}
