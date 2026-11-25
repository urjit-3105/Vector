#include "hnsw/distance.hpp"

#include <immintrin.h>
#include <cmath>

namespace hnsw {

// Mathematical formula: 8-lane horizontal sum across a 256-bit SIMD vector register
static inline float hsum256(__m256 v) noexcept {
    __m128 vlow = _mm256_castps256_ps128(v);
    __m128 vhigh = _mm256_extractf128_ps(v, 1);
    __m128 sum128 = _mm_add_ps(vlow, vhigh);
    __m128 shuf = _mm_movehdup_ps(sum128);
    __m128 sums = _mm_add_ps(sum128, shuf);
    __m128 high = _mm_movehl_ps(sums, sums);
    __m128 res = _mm_add_ss(sums, high);
    return _mm_cvtss_f32(res);
}

// Mathematical formula: \mathcal{D}_{L2}^2(a, b) = \sum_{i=0}^{D-1} (a_i - b_i)^2
// 4-way loop unrolling across 32 floats (4 x 8 lanes) to hide FMA pipeline latency (4 cycles)
float l2_squared_avx2_kernel(const float* a, const float* b, size_t dim) noexcept {
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    __m256 acc2 = _mm256_setzero_ps();
    __m256 acc3 = _mm256_setzero_ps();

    size_t i = 0;
    for (; i + 32 <= dim; i += 32) {
        __m256 va0 = _mm256_loadu_ps(a + i + 0);
        __m256 vb0 = _mm256_loadu_ps(b + i + 0);
        __m256 d0 = _mm256_sub_ps(va0, vb0);
        acc0 = _mm256_fmadd_ps(d0, d0, acc0);

        __m256 va1 = _mm256_loadu_ps(a + i + 8);
        __m256 vb1 = _mm256_loadu_ps(b + i + 8);
        __m256 d1 = _mm256_sub_ps(va1, vb1);
        acc1 = _mm256_fmadd_ps(d1, d1, acc1);

        __m256 va2 = _mm256_loadu_ps(a + i + 16);
        __m256 vb2 = _mm256_loadu_ps(b + i + 16);
        __m256 d2 = _mm256_sub_ps(va2, vb2);
        acc2 = _mm256_fmadd_ps(d2, d2, acc2);

        __m256 va3 = _mm256_loadu_ps(a + i + 24);
        __m256 vb3 = _mm256_loadu_ps(b + i + 24);
        __m256 d3 = _mm256_sub_ps(va3, vb3);
        acc3 = _mm256_fmadd_ps(d3, d3, acc3);
    }

    for (; i + 8 <= dim; i += 8) {
        __m256 va = _mm256_loadu_ps(a + i);
        __m256 vb = _mm256_loadu_ps(b + i);
        __m256 d = _mm256_sub_ps(va, vb);
        acc0 = _mm256_fmadd_ps(d, d, acc0);
    }

    acc0 = _mm256_add_ps(acc0, acc1);
    acc2 = _mm256_add_ps(acc2, acc3);
    acc0 = _mm256_add_ps(acc0, acc2);

    float total = hsum256(acc0);

    for (; i < dim; ++i) {
        const float diff = a[i] - b[i];
        total += diff * diff;
    }

    return total;
}

// Mathematical formula: \langle a, b \rangle = \sum_{i=0}^{D-1} a_i \cdot b_i
float dot_product_avx2_kernel(const float* a, const float* b, size_t dim) noexcept {
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    __m256 acc2 = _mm256_setzero_ps();
    __m256 acc3 = _mm256_setzero_ps();

    size_t i = 0;
    for (; i + 32 <= dim; i += 32) {
        __m256 va0 = _mm256_loadu_ps(a + i + 0);
        __m256 vb0 = _mm256_loadu_ps(b + i + 0);
        acc0 = _mm256_fmadd_ps(va0, vb0, acc0);

        __m256 va1 = _mm256_loadu_ps(a + i + 8);
        __m256 vb1 = _mm256_loadu_ps(b + i + 8);
        acc1 = _mm256_fmadd_ps(va1, vb1, acc1);

        __m256 va2 = _mm256_loadu_ps(a + i + 16);
        __m256 vb2 = _mm256_loadu_ps(b + i + 16);
        acc2 = _mm256_fmadd_ps(va2, vb2, acc2);

        __m256 va3 = _mm256_loadu_ps(a + i + 24);
        __m256 vb3 = _mm256_loadu_ps(b + i + 24);
        acc3 = _mm256_fmadd_ps(va3, vb3, acc3);
    }

    for (; i + 8 <= dim; i += 8) {
        __m256 va = _mm256_loadu_ps(a + i);
        __m256 vb = _mm256_loadu_ps(b + i);
        acc0 = _mm256_fmadd_ps(va, vb, acc0);
    }

    acc0 = _mm256_add_ps(acc0, acc1);
    acc2 = _mm256_add_ps(acc2, acc3);
    acc0 = _mm256_add_ps(acc0, acc2);

    float total = hsum256(acc0);

    for (; i < dim; ++i) {
        total += a[i] * b[i];
    }

    return total;
}

// Mathematical formula: \mathcal{D}_{\text{IP}}(a, b) = -\sum_{i=0}^{D-1} a_i \cdot b_i
float dot_product_distance_avx2_kernel(const float* a, const float* b, size_t dim) noexcept {
    return -dot_product_avx2_kernel(a, b, dim);
}

// Mathematical formula: \mathcal{D}_{\cos}(a, b) = 1.0 - \frac{\sum a_i b_i}{\sqrt{\sum a_i^2} \sqrt{\sum b_i^2}}
// Single-pass computation of dot product, norm_a, and norm_b simultaneously in 6 ymm registers
float cosine_distance_avx2_kernel(const float* a, const float* b, size_t dim) noexcept {
    __m256 dot_acc0 = _mm256_setzero_ps();
    __m256 dot_acc1 = _mm256_setzero_ps();
    __m256 na_acc0  = _mm256_setzero_ps();
    __m256 na_acc1  = _mm256_setzero_ps();
    __m256 nb_acc0  = _mm256_setzero_ps();
    __m256 nb_acc1  = _mm256_setzero_ps();

    size_t i = 0;
    for (; i + 16 <= dim; i += 16) {
        __m256 va0 = _mm256_loadu_ps(a + i + 0);
        __m256 vb0 = _mm256_loadu_ps(b + i + 0);
        dot_acc0 = _mm256_fmadd_ps(va0, vb0, dot_acc0);
        na_acc0  = _mm256_fmadd_ps(va0, va0, na_acc0);
        nb_acc0  = _mm256_fmadd_ps(vb0, vb0, nb_acc0);

        __m256 va1 = _mm256_loadu_ps(a + i + 8);
        __m256 vb1 = _mm256_loadu_ps(b + i + 8);
        dot_acc1 = _mm256_fmadd_ps(va1, vb1, dot_acc1);
        na_acc1  = _mm256_fmadd_ps(va1, va1, na_acc1);
        nb_acc1  = _mm256_fmadd_ps(vb1, vb1, nb_acc1);
    }

    for (; i + 8 <= dim; i += 8) {
        __m256 va = _mm256_loadu_ps(a + i);
        __m256 vb = _mm256_loadu_ps(b + i);
        dot_acc0 = _mm256_fmadd_ps(va, vb, dot_acc0);
        na_acc0  = _mm256_fmadd_ps(va, va, na_acc0);
        nb_acc0  = _mm256_fmadd_ps(vb, vb, nb_acc0);
    }

    dot_acc0 = _mm256_add_ps(dot_acc0, dot_acc1);
    na_acc0  = _mm256_add_ps(na_acc0, na_acc1);
    nb_acc0  = _mm256_add_ps(nb_acc0, nb_acc1);

    float dot = hsum256(dot_acc0);
    float norm_a = hsum256(na_acc0);
    float norm_b = hsum256(nb_acc0);

    for (; i < dim; ++i) {
        const float ai = a[i];
        const float bi = b[i];
        dot += ai * bi;
        norm_a += ai * ai;
        norm_b += bi * bi;
    }

    const float denom = std::sqrt(norm_a * norm_b);
    if (denom < 1e-12f) {
        return 1.0f;
    }

    float sim = dot / denom;
    if (sim > 1.0f) {
        sim = 1.0f;
    } else if (sim < -1.0f) {
        sim = -1.0f;
    }

    return 1.0f - sim;
}

} // namespace hnsw
