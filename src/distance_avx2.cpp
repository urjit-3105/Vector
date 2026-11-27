#include "hnsw/distance.hpp"

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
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

// Returns a 256-bit SIMD integer mask with MSB set in lanes [0, remainder - 1] and clear in lanes [remainder, 7]
static inline __m256i get_mask_avx2(size_t remainder) noexcept {
    alignas(32) static const int32_t MASK_TABLE[16] = {
        -1, -1, -1, -1, -1, -1, -1, -1,
         0,  0,  0,  0,  0,  0,  0,  0
    };
    return _mm256_loadu_si256(reinterpret_cast<const __m256i*>(&MASK_TABLE[8 - remainder]));
}

// =============================================================================
// 1-to-1 AVX2 Kernels with Masked Load Remainder
// =============================================================================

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

    if (const size_t rem = dim - i; rem > 0) {
        const __m256i mask = get_mask_avx2(rem);
        __m256 va = _mm256_maskload_ps(a + i, mask);
        __m256 vb = _mm256_maskload_ps(b + i, mask);
        __m256 d = _mm256_sub_ps(va, vb);
        acc0 = _mm256_fmadd_ps(d, d, acc0);
    }

    acc0 = _mm256_add_ps(acc0, acc1);
    acc2 = _mm256_add_ps(acc2, acc3);
    acc0 = _mm256_add_ps(acc0, acc2);

    return hsum256(acc0);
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

    if (const size_t rem = dim - i; rem > 0) {
        const __m256i mask = get_mask_avx2(rem);
        __m256 va = _mm256_maskload_ps(a + i, mask);
        __m256 vb = _mm256_maskload_ps(b + i, mask);
        acc0 = _mm256_fmadd_ps(va, vb, acc0);
    }

    acc0 = _mm256_add_ps(acc0, acc1);
    acc2 = _mm256_add_ps(acc2, acc3);
    acc0 = _mm256_add_ps(acc0, acc2);

    return hsum256(acc0);
}

// Mathematical formula: \mathcal{D}_{\text{IP}}(a, b) = -\sum_{i=0}^{D-1} a_i \cdot b_i
float dot_product_distance_avx2_kernel(const float* a, const float* b, size_t dim) noexcept {
    return -dot_product_avx2_kernel(a, b, dim);
}

// Mathematical formula: \mathcal{D}_{\cos}(a, b) = 1.0 - \frac{\sum a_i b_i}{\sqrt{\sum a_i^2} \sqrt{\sum b_i^2}}
// Single-pass computation of dot product, norm_a, and norm_b simultaneously in ymm registers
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

    if (const size_t rem = dim - i; rem > 0) {
        const __m256i mask = get_mask_avx2(rem);
        __m256 va = _mm256_maskload_ps(a + i, mask);
        __m256 vb = _mm256_maskload_ps(b + i, mask);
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

    if (norm_a <= 0.0f || norm_b <= 0.0f) {
        return 1.0f;
    }

    const float denom = std::sqrt(norm_a) * std::sqrt(norm_b);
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

// =============================================================================
// 1-to-4 Batch AVX2 + FMA Kernels
// Keeps query vector hot in YMM register across 4 candidate vector computations
// =============================================================================

// Mathematical formula: \mathcal{D}_{L2}^2(q, b_j) = \sum_{i=0}^{D-1} (q_i - b_{j,i})^2 \quad \forall j \in \{0, 1, 2, 3\}
void l2_squared_1to4_avx2_kernel(
    const float* query,
    const float* b0,
    const float* b1,
    const float* b2,
    const float* b3,
    size_t dim,
    float* distances
) noexcept {
    __m256 acc0_0 = _mm256_setzero_ps();
    __m256 acc0_1 = _mm256_setzero_ps();
    __m256 acc1_0 = _mm256_setzero_ps();
    __m256 acc1_1 = _mm256_setzero_ps();
    __m256 acc2_0 = _mm256_setzero_ps();
    __m256 acc2_1 = _mm256_setzero_ps();
    __m256 acc3_0 = _mm256_setzero_ps();
    __m256 acc3_1 = _mm256_setzero_ps();

    size_t i = 0;
    for (; i + 16 <= dim; i += 16) {
        __m256 vq0 = _mm256_loadu_ps(query + i + 0);
        __m256 vb0_0 = _mm256_loadu_ps(b0 + i + 0);
        __m256 d0_0 = _mm256_sub_ps(vq0, vb0_0);
        acc0_0 = _mm256_fmadd_ps(d0_0, d0_0, acc0_0);

        __m256 vb1_0 = _mm256_loadu_ps(b1 + i + 0);
        __m256 d1_0 = _mm256_sub_ps(vq0, vb1_0);
        acc1_0 = _mm256_fmadd_ps(d1_0, d1_0, acc1_0);

        __m256 vb2_0 = _mm256_loadu_ps(b2 + i + 0);
        __m256 d2_0 = _mm256_sub_ps(vq0, vb2_0);
        acc2_0 = _mm256_fmadd_ps(d2_0, d2_0, acc2_0);

        __m256 vb3_0 = _mm256_loadu_ps(b3 + i + 0);
        __m256 d3_0 = _mm256_sub_ps(vq0, vb3_0);
        acc3_0 = _mm256_fmadd_ps(d3_0, d3_0, acc3_0);

        __m256 vq1 = _mm256_loadu_ps(query + i + 8);
        __m256 vb0_1 = _mm256_loadu_ps(b0 + i + 8);
        __m256 d0_1 = _mm256_sub_ps(vq1, vb0_1);
        acc0_1 = _mm256_fmadd_ps(d0_1, d0_1, acc0_1);

        __m256 vb1_1 = _mm256_loadu_ps(b1 + i + 8);
        __m256 d1_1 = _mm256_sub_ps(vq1, vb1_1);
        acc1_1 = _mm256_fmadd_ps(d1_1, d1_1, acc1_1);

        __m256 vb2_1 = _mm256_loadu_ps(b2 + i + 8);
        __m256 d2_1 = _mm256_sub_ps(vq1, vb2_1);
        acc2_1 = _mm256_fmadd_ps(d2_1, d2_1, acc2_1);

        __m256 vb3_1 = _mm256_loadu_ps(b3 + i + 8);
        __m256 d3_1 = _mm256_sub_ps(vq1, vb3_1);
        acc3_1 = _mm256_fmadd_ps(d3_1, d3_1, acc3_1);
    }

    for (; i + 8 <= dim; i += 8) {
        __m256 vq = _mm256_loadu_ps(query + i);

        __m256 vb0 = _mm256_loadu_ps(b0 + i);
        __m256 d0 = _mm256_sub_ps(vq, vb0);
        acc0_0 = _mm256_fmadd_ps(d0, d0, acc0_0);

        __m256 vb1 = _mm256_loadu_ps(b1 + i);
        __m256 d1 = _mm256_sub_ps(vq, vb1);
        acc1_0 = _mm256_fmadd_ps(d1, d1, acc1_0);

        __m256 vb2 = _mm256_loadu_ps(b2 + i);
        __m256 d2 = _mm256_sub_ps(vq, vb2);
        acc2_0 = _mm256_fmadd_ps(d2, d2, acc2_0);

        __m256 vb3 = _mm256_loadu_ps(b3 + i);
        __m256 d3 = _mm256_sub_ps(vq, vb3);
        acc3_0 = _mm256_fmadd_ps(d3, d3, acc3_0);
    }

    acc0_0 = _mm256_add_ps(acc0_0, acc0_1);
    acc1_0 = _mm256_add_ps(acc1_0, acc1_1);
    acc2_0 = _mm256_add_ps(acc2_0, acc2_1);
    acc3_0 = _mm256_add_ps(acc3_0, acc3_1);

    if (const size_t rem = dim - i; rem > 0) {
        const __m256i mask = get_mask_avx2(rem);
        __m256 vq = _mm256_maskload_ps(query + i, mask);

        __m256 vb0 = _mm256_maskload_ps(b0 + i, mask);
        __m256 d0 = _mm256_sub_ps(vq, vb0);
        acc0_0 = _mm256_fmadd_ps(d0, d0, acc0_0);

        __m256 vb1 = _mm256_maskload_ps(b1 + i, mask);
        __m256 d1 = _mm256_sub_ps(vq, vb1);
        acc1_0 = _mm256_fmadd_ps(d1, d1, acc1_0);

        __m256 vb2 = _mm256_maskload_ps(b2 + i, mask);
        __m256 d2 = _mm256_sub_ps(vq, vb2);
        acc2_0 = _mm256_fmadd_ps(d2, d2, acc2_0);

        __m256 vb3 = _mm256_maskload_ps(b3 + i, mask);
        __m256 d3 = _mm256_sub_ps(vq, vb3);
        acc3_0 = _mm256_fmadd_ps(d3, d3, acc3_0);
    }

    distances[0] = hsum256(acc0_0);
    distances[1] = hsum256(acc1_0);
    distances[2] = hsum256(acc2_0);
    distances[3] = hsum256(acc3_0);
}

// Mathematical formula: \langle q, b_j \rangle = \sum_{i=0}^{D-1} q_i \cdot b_{j,i} \quad \forall j \in \{0, 1, 2, 3\}
void dot_product_1to4_avx2_kernel(
    const float* query,
    const float* b0,
    const float* b1,
    const float* b2,
    const float* b3,
    size_t dim,
    float* distances
) noexcept {
    __m256 acc0_0 = _mm256_setzero_ps();
    __m256 acc0_1 = _mm256_setzero_ps();
    __m256 acc1_0 = _mm256_setzero_ps();
    __m256 acc1_1 = _mm256_setzero_ps();
    __m256 acc2_0 = _mm256_setzero_ps();
    __m256 acc2_1 = _mm256_setzero_ps();
    __m256 acc3_0 = _mm256_setzero_ps();
    __m256 acc3_1 = _mm256_setzero_ps();

    size_t i = 0;
    for (; i + 16 <= dim; i += 16) {
        __m256 vq0 = _mm256_loadu_ps(query + i + 0);
        acc0_0 = _mm256_fmadd_ps(vq0, _mm256_loadu_ps(b0 + i + 0), acc0_0);
        acc1_0 = _mm256_fmadd_ps(vq0, _mm256_loadu_ps(b1 + i + 0), acc1_0);
        acc2_0 = _mm256_fmadd_ps(vq0, _mm256_loadu_ps(b2 + i + 0), acc2_0);
        acc3_0 = _mm256_fmadd_ps(vq0, _mm256_loadu_ps(b3 + i + 0), acc3_0);

        __m256 vq1 = _mm256_loadu_ps(query + i + 8);
        acc0_1 = _mm256_fmadd_ps(vq1, _mm256_loadu_ps(b0 + i + 8), acc0_1);
        acc1_1 = _mm256_fmadd_ps(vq1, _mm256_loadu_ps(b1 + i + 8), acc1_1);
        acc2_1 = _mm256_fmadd_ps(vq1, _mm256_loadu_ps(b2 + i + 8), acc2_1);
        acc3_1 = _mm256_fmadd_ps(vq1, _mm256_loadu_ps(b3 + i + 8), acc3_1);
    }

    for (; i + 8 <= dim; i += 8) {
        __m256 vq = _mm256_loadu_ps(query + i);
        acc0_0 = _mm256_fmadd_ps(vq, _mm256_loadu_ps(b0 + i), acc0_0);
        acc1_0 = _mm256_fmadd_ps(vq, _mm256_loadu_ps(b1 + i), acc1_0);
        acc2_0 = _mm256_fmadd_ps(vq, _mm256_loadu_ps(b2 + i), acc2_0);
        acc3_0 = _mm256_fmadd_ps(vq, _mm256_loadu_ps(b3 + i), acc3_0);
    }

    acc0_0 = _mm256_add_ps(acc0_0, acc0_1);
    acc1_0 = _mm256_add_ps(acc1_0, acc1_1);
    acc2_0 = _mm256_add_ps(acc2_0, acc2_1);
    acc3_0 = _mm256_add_ps(acc3_0, acc3_1);

    if (const size_t rem = dim - i; rem > 0) {
        const __m256i mask = get_mask_avx2(rem);
        __m256 vq = _mm256_maskload_ps(query + i, mask);
        acc0_0 = _mm256_fmadd_ps(vq, _mm256_maskload_ps(b0 + i, mask), acc0_0);
        acc1_0 = _mm256_fmadd_ps(vq, _mm256_maskload_ps(b1 + i, mask), acc1_0);
        acc2_0 = _mm256_fmadd_ps(vq, _mm256_maskload_ps(b2 + i, mask), acc2_0);
        acc3_0 = _mm256_fmadd_ps(vq, _mm256_maskload_ps(b3 + i, mask), acc3_0);
    }

    distances[0] = hsum256(acc0_0);
    distances[1] = hsum256(acc1_0);
    distances[2] = hsum256(acc2_0);
    distances[3] = hsum256(acc3_0);
}

// Mathematical formula: \mathcal{D}_{\text{IP}}(q, b_j) = -\langle q, b_j \rangle \quad \forall j \in \{0, 1, 2, 3\}
void dot_product_distance_1to4_avx2_kernel(
    const float* query,
    const float* b0,
    const float* b1,
    const float* b2,
    const float* b3,
    size_t dim,
    float* distances
) noexcept {
    dot_product_1to4_avx2_kernel(query, b0, b1, b2, b3, dim, distances);
    distances[0] = -distances[0];
    distances[1] = -distances[1];
    distances[2] = -distances[2];
    distances[3] = -distances[3];
}

// Mathematical formula: \mathcal{D}_{\cos}(q, b_j) = 1.0 - \frac{\langle q, b_j \rangle}{\|q\|_2 \cdot \|b_j\|_2} \quad \forall j \in \{0, 1, 2, 3\}
// Evaluates query norm once across all 4 candidate comparisons
void cosine_distance_1to4_avx2_kernel(
    const float* query,
    const float* b0,
    const float* b1,
    const float* b2,
    const float* b3,
    size_t dim,
    float* distances
) noexcept {
    __m256 nq_acc = _mm256_setzero_ps();
    __m256 dot0 = _mm256_setzero_ps();
    __m256 dot1 = _mm256_setzero_ps();
    __m256 dot2 = _mm256_setzero_ps();
    __m256 dot3 = _mm256_setzero_ps();
    __m256 nb0 = _mm256_setzero_ps();
    __m256 nb1 = _mm256_setzero_ps();
    __m256 nb2 = _mm256_setzero_ps();
    __m256 nb3 = _mm256_setzero_ps();

    size_t i = 0;
    for (; i + 8 <= dim; i += 8) {
        __m256 vq = _mm256_loadu_ps(query + i);
        nq_acc = _mm256_fmadd_ps(vq, vq, nq_acc);

        __m256 vb0 = _mm256_loadu_ps(b0 + i);
        dot0 = _mm256_fmadd_ps(vq, vb0, dot0);
        nb0  = _mm256_fmadd_ps(vb0, vb0, nb0);

        __m256 vb1 = _mm256_loadu_ps(b1 + i);
        dot1 = _mm256_fmadd_ps(vq, vb1, dot1);
        nb1  = _mm256_fmadd_ps(vb1, vb1, nb1);

        __m256 vb2 = _mm256_loadu_ps(b2 + i);
        dot2 = _mm256_fmadd_ps(vq, vb2, dot2);
        nb2  = _mm256_fmadd_ps(vb2, vb2, nb2);

        __m256 vb3 = _mm256_loadu_ps(b3 + i);
        dot3 = _mm256_fmadd_ps(vq, vb3, dot3);
        nb3  = _mm256_fmadd_ps(vb3, vb3, nb3);
    }

    if (const size_t rem = dim - i; rem > 0) {
        const __m256i mask = get_mask_avx2(rem);
        __m256 vq = _mm256_maskload_ps(query + i, mask);
        nq_acc = _mm256_fmadd_ps(vq, vq, nq_acc);

        __m256 vb0 = _mm256_maskload_ps(b0 + i, mask);
        dot0 = _mm256_fmadd_ps(vq, vb0, dot0);
        nb0  = _mm256_fmadd_ps(vb0, vb0, nb0);

        __m256 vb1 = _mm256_maskload_ps(b1 + i, mask);
        dot1 = _mm256_fmadd_ps(vq, vb1, dot1);
        nb1  = _mm256_fmadd_ps(vb1, vb1, nb1);

        __m256 vb2 = _mm256_maskload_ps(b2 + i, mask);
        dot2 = _mm256_fmadd_ps(vq, vb2, dot2);
        nb2  = _mm256_fmadd_ps(vb2, vb2, nb2);

        __m256 vb3 = _mm256_maskload_ps(b3 + i, mask);
        dot3 = _mm256_fmadd_ps(vq, vb3, dot3);
        nb3  = _mm256_fmadd_ps(vb3, vb3, nb3);
    }

    float nq = hsum256(nq_acc);
    if (nq <= 0.0f) {
        distances[0] = 1.0f;
        distances[1] = 1.0f;
        distances[2] = 1.0f;
        distances[3] = 1.0f;
        return;
    }

    const float sqrt_q = std::sqrt(nq);
    const float dots[4] = {hsum256(dot0), hsum256(dot1), hsum256(dot2), hsum256(dot3)};
    const float norms_b[4] = {hsum256(nb0), hsum256(nb1), hsum256(nb2), hsum256(nb3)};

    for (size_t j = 0; j < 4; ++j) {
        if (norms_b[j] <= 0.0f) {
            distances[j] = 1.0f;
            continue;
        }

        const float denom = sqrt_q * std::sqrt(norms_b[j]);
        if (denom < 1e-12f) {
            distances[j] = 1.0f;
            continue;
        }

        float sim = dots[j] / denom;
        if (sim > 1.0f) {
            sim = 1.0f;
        } else if (sim < -1.0f) {
            sim = -1.0f;
        }
        distances[j] = 1.0f - sim;
    }
}

#else

// Non-x86 fallback kernels forwarding directly to reference scalar kernels
float l2_squared_avx2_kernel(const float* a, const float* b, size_t dim) noexcept {
    return l2_squared_scalar_kernel(a, b, dim);
}

float dot_product_avx2_kernel(const float* a, const float* b, size_t dim) noexcept {
    return dot_product_scalar_kernel(a, b, dim);
}

float dot_product_distance_avx2_kernel(const float* a, const float* b, size_t dim) noexcept {
    return dot_product_distance_scalar_kernel(a, b, dim);
}

float cosine_distance_avx2_kernel(const float* a, const float* b, size_t dim) noexcept {
    return cosine_distance_scalar_kernel(a, b, dim);
}

void l2_squared_1to4_avx2_kernel(
    const float* query,
    const float* b0,
    const float* b1,
    const float* b2,
    const float* b3,
    size_t dim,
    float* distances
) noexcept {
    l2_squared_1to4_scalar_kernel(query, b0, b1, b2, b3, dim, distances);
}

void dot_product_1to4_avx2_kernel(
    const float* query,
    const float* b0,
    const float* b1,
    const float* b2,
    const float* b3,
    size_t dim,
    float* distances
) noexcept {
    dot_product_1to4_scalar_kernel(query, b0, b1, b2, b3, dim, distances);
}

void dot_product_distance_1to4_avx2_kernel(
    const float* query,
    const float* b0,
    const float* b1,
    const float* b2,
    const float* b3,
    size_t dim,
    float* distances
) noexcept {
    dot_product_distance_1to4_scalar_kernel(query, b0, b1, b2, b3, dim, distances);
}

void cosine_distance_1to4_avx2_kernel(
    const float* query,
    const float* b0,
    const float* b1,
    const float* b2,
    const float* b3,
    size_t dim,
    float* distances
) noexcept {
    cosine_distance_1to4_scalar_kernel(query, b0, b1, b2, b3, dim, distances);
}

#endif

} // namespace hnsw
