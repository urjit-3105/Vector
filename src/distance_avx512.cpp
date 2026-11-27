#include "hnsw/distance.hpp"

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
#include <immintrin.h>
#include <cmath>

namespace hnsw {

// =============================================================================
// 1-to-1 AVX-512 Kernels with Masked Load Remainder
// =============================================================================

// Mathematical formula: \mathcal{D}_{L2}^2(a, b) = \sum_{i=0}^{D-1} (a_i - b_i)^2
// 2-way unrolling across 32 floats using 512-bit registers (16 floats per zmm register)
float l2_squared_avx512_kernel(const float* a, const float* b, size_t dim) noexcept {
    __m512 acc0 = _mm512_setzero_ps();
    __m512 acc1 = _mm512_setzero_ps();

    size_t i = 0;
    for (; i + 32 <= dim; i += 32) {
        __m512 va0 = _mm512_loadu_ps(a + i + 0);
        __m512 vb0 = _mm512_loadu_ps(b + i + 0);
        __m512 d0 = _mm512_sub_ps(va0, vb0);
        acc0 = _mm512_fmadd_ps(d0, d0, acc0);

        __m512 va1 = _mm512_loadu_ps(a + i + 16);
        __m512 vb1 = _mm512_loadu_ps(b + i + 16);
        __m512 d1 = _mm512_sub_ps(va1, vb1);
        acc1 = _mm512_fmadd_ps(d1, d1, acc1);
    }

    if (i + 16 <= dim) {
        __m512 va = _mm512_loadu_ps(a + i);
        __m512 vb = _mm512_loadu_ps(b + i);
        __m512 d = _mm512_sub_ps(va, vb);
        acc0 = _mm512_fmadd_ps(d, d, acc0);
        i += 16;
    }

    if (const size_t rem = dim - i; rem > 0) {
        const __mmask16 mask = static_cast<__mmask16>((1U << rem) - 1U);
        __m512 va = _mm512_maskz_loadu_ps(mask, a + i);
        __m512 vb = _mm512_maskz_loadu_ps(mask, b + i);
        __m512 d = _mm512_sub_ps(va, vb);
        acc0 = _mm512_fmadd_ps(d, d, acc0);
    }

    acc0 = _mm512_add_ps(acc0, acc1);
    return _mm512_reduce_add_ps(acc0);
}

// Mathematical formula: \langle a, b \rangle = \sum_{i=0}^{D-1} a_i \cdot b_i
float dot_product_avx512_kernel(const float* a, const float* b, size_t dim) noexcept {
    __m512 acc0 = _mm512_setzero_ps();
    __m512 acc1 = _mm512_setzero_ps();

    size_t i = 0;
    for (; i + 32 <= dim; i += 32) {
        __m512 va0 = _mm512_loadu_ps(a + i + 0);
        __m512 vb0 = _mm512_loadu_ps(b + i + 0);
        acc0 = _mm512_fmadd_ps(va0, vb0, acc0);

        __m512 va1 = _mm512_loadu_ps(a + i + 16);
        __m512 vb1 = _mm512_loadu_ps(b + i + 16);
        acc1 = _mm512_fmadd_ps(va1, vb1, acc1);
    }

    if (i + 16 <= dim) {
        __m512 va = _mm512_loadu_ps(a + i);
        __m512 vb = _mm512_loadu_ps(b + i);
        acc0 = _mm512_fmadd_ps(va, vb, acc0);
        i += 16;
    }

    if (const size_t rem = dim - i; rem > 0) {
        const __mmask16 mask = static_cast<__mmask16>((1U << rem) - 1U);
        __m512 va = _mm512_maskz_loadu_ps(mask, a + i);
        __m512 vb = _mm512_maskz_loadu_ps(mask, b + i);
        acc0 = _mm512_fmadd_ps(va, vb, acc0);
    }

    acc0 = _mm512_add_ps(acc0, acc1);
    return _mm512_reduce_add_ps(acc0);
}

// Mathematical formula: \mathcal{D}_{\text{IP}}(a, b) = -\sum_{i=0}^{D-1} a_i \cdot b_i
float dot_product_distance_avx512_kernel(const float* a, const float* b, size_t dim) noexcept {
    return -dot_product_avx512_kernel(a, b, dim);
}

// Mathematical formula: \mathcal{D}_{\cos}(a, b) = 1.0 - \frac{\sum a_i b_i}{\sqrt{\sum a_i^2} \sqrt{\sum b_i^2}}
float cosine_distance_avx512_kernel(const float* a, const float* b, size_t dim) noexcept {
    __m512 dot_acc0 = _mm512_setzero_ps();
    __m512 dot_acc1 = _mm512_setzero_ps();
    __m512 na_acc0  = _mm512_setzero_ps();
    __m512 na_acc1  = _mm512_setzero_ps();
    __m512 nb_acc0  = _mm512_setzero_ps();
    __m512 nb_acc1  = _mm512_setzero_ps();

    size_t i = 0;
    for (; i + 32 <= dim; i += 32) {
        __m512 va0 = _mm512_loadu_ps(a + i + 0);
        __m512 vb0 = _mm512_loadu_ps(b + i + 0);
        dot_acc0 = _mm512_fmadd_ps(va0, vb0, dot_acc0);
        na_acc0  = _mm512_fmadd_ps(va0, va0, na_acc0);
        nb_acc0  = _mm512_fmadd_ps(vb0, vb0, nb_acc0);

        __m512 va1 = _mm512_loadu_ps(a + i + 16);
        __m512 vb1 = _mm512_loadu_ps(b + i + 16);
        dot_acc1 = _mm512_fmadd_ps(va1, vb1, dot_acc1);
        na_acc1  = _mm512_fmadd_ps(va1, va1, na_acc1);
        nb_acc1  = _mm512_fmadd_ps(vb1, vb1, nb_acc1);
    }

    if (i + 16 <= dim) {
        __m512 va = _mm512_loadu_ps(a + i);
        __m512 vb = _mm512_loadu_ps(b + i);
        dot_acc0 = _mm512_fmadd_ps(va, vb, dot_acc0);
        na_acc0  = _mm512_fmadd_ps(va, va, na_acc0);
        nb_acc0  = _mm512_fmadd_ps(vb, vb, nb_acc0);
        i += 16;
    }

    if (const size_t rem = dim - i; rem > 0) {
        const __mmask16 mask = static_cast<__mmask16>((1U << rem) - 1U);
        __m512 va = _mm512_maskz_loadu_ps(mask, a + i);
        __m512 vb = _mm512_maskz_loadu_ps(mask, b + i);
        dot_acc0 = _mm512_fmadd_ps(va, vb, dot_acc0);
        na_acc0  = _mm512_fmadd_ps(va, va, na_acc0);
        nb_acc0  = _mm512_fmadd_ps(vb, vb, nb_acc0);
    }

    dot_acc0 = _mm512_add_ps(dot_acc0, dot_acc1);
    na_acc0  = _mm512_add_ps(na_acc0, na_acc1);
    nb_acc0  = _mm512_add_ps(nb_acc0, nb_acc1);

    float dot = _mm512_reduce_add_ps(dot_acc0);
    float norm_a = _mm512_reduce_add_ps(na_acc0);
    float norm_b = _mm512_reduce_add_ps(nb_acc0);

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
// 1-to-4 Batch AVX-512 Kernels
// Keeps query vector hot in ZMM register across 4 candidate vector computations
// =============================================================================

// Mathematical formula: \mathcal{D}_{L2}^2(q, b_j) = \sum_{i=0}^{D-1} (q_i - b_{j,i})^2 \quad \forall j \in \{0, 1, 2, 3\}
void l2_squared_1to4_avx512_kernel(
    const float* query,
    const float* b0,
    const float* b1,
    const float* b2,
    const float* b3,
    size_t dim,
    float* distances
) noexcept {
    __m512 acc0_0 = _mm512_setzero_ps();
    __m512 acc0_1 = _mm512_setzero_ps();
    __m512 acc1_0 = _mm512_setzero_ps();
    __m512 acc1_1 = _mm512_setzero_ps();
    __m512 acc2_0 = _mm512_setzero_ps();
    __m512 acc2_1 = _mm512_setzero_ps();
    __m512 acc3_0 = _mm512_setzero_ps();
    __m512 acc3_1 = _mm512_setzero_ps();

    size_t i = 0;
    for (; i + 32 <= dim; i += 32) {
        __m512 vq0 = _mm512_loadu_ps(query + i + 0);
        __m512 vb0_0 = _mm512_loadu_ps(b0 + i + 0);
        __m512 d0_0 = _mm512_sub_ps(vq0, vb0_0);
        acc0_0 = _mm512_fmadd_ps(d0_0, d0_0, acc0_0);

        __m512 vb1_0 = _mm512_loadu_ps(b1 + i + 0);
        __m512 d1_0 = _mm512_sub_ps(vq0, vb1_0);
        acc1_0 = _mm512_fmadd_ps(d1_0, d1_0, acc1_0);

        __m512 vb2_0 = _mm512_loadu_ps(b2 + i + 0);
        __m512 d2_0 = _mm512_sub_ps(vq0, vb2_0);
        acc2_0 = _mm512_fmadd_ps(d2_0, d2_0, acc2_0);

        __m512 vb3_0 = _mm512_loadu_ps(b3 + i + 0);
        __m512 d3_0 = _mm512_sub_ps(vq0, vb3_0);
        acc3_0 = _mm512_fmadd_ps(d3_0, d3_0, acc3_0);

        __m512 vq1 = _mm512_loadu_ps(query + i + 16);
        __m512 vb0_1 = _mm512_loadu_ps(b0 + i + 16);
        __m512 d0_1 = _mm512_sub_ps(vq1, vb0_1);
        acc0_1 = _mm512_fmadd_ps(d0_1, d0_1, acc0_1);

        __m512 vb1_1 = _mm512_loadu_ps(b1 + i + 16);
        __m512 d1_1 = _mm512_sub_ps(vq1, vb1_1);
        acc1_1 = _mm512_fmadd_ps(d1_1, d1_1, acc1_1);

        __m512 vb2_1 = _mm512_loadu_ps(b2 + i + 16);
        __m512 d2_1 = _mm512_sub_ps(vq1, vb2_1);
        acc2_1 = _mm512_fmadd_ps(d2_1, d2_1, acc2_1);

        __m512 vb3_1 = _mm512_loadu_ps(b3 + i + 16);
        __m512 d3_1 = _mm512_sub_ps(vq1, vb3_1);
        acc3_1 = _mm512_fmadd_ps(d3_1, d3_1, acc3_1);
    }

    if (i + 16 <= dim) {
        __m512 vq = _mm512_loadu_ps(query + i);

        __m512 vb0 = _mm512_loadu_ps(b0 + i);
        __m512 d0 = _mm512_sub_ps(vq, vb0);
        acc0_0 = _mm512_fmadd_ps(d0, d0, acc0_0);

        __m512 vb1 = _mm512_loadu_ps(b1 + i);
        __m512 d1 = _mm512_sub_ps(vq, vb1);
        acc1_0 = _mm512_fmadd_ps(d1, d1, acc1_0);

        __m512 vb2 = _mm512_loadu_ps(b2 + i);
        __m512 d2 = _mm512_sub_ps(vq, vb2);
        acc2_0 = _mm512_fmadd_ps(d2, d2, acc2_0);

        __m512 vb3 = _mm512_loadu_ps(b3 + i);
        __m512 d3 = _mm512_sub_ps(vq, vb3);
        acc3_0 = _mm512_fmadd_ps(d3, d3, acc3_0);

        i += 16;
    }

    acc0_0 = _mm512_add_ps(acc0_0, acc0_1);
    acc1_0 = _mm512_add_ps(acc1_0, acc1_1);
    acc2_0 = _mm512_add_ps(acc2_0, acc2_1);
    acc3_0 = _mm512_add_ps(acc3_0, acc3_1);

    if (const size_t rem = dim - i; rem > 0) {
        const __mmask16 mask = static_cast<__mmask16>((1U << rem) - 1U);
        __m512 vq = _mm512_maskz_loadu_ps(mask, query + i);

        __m512 vb0 = _mm512_maskz_loadu_ps(mask, b0 + i);
        __m512 d0 = _mm512_sub_ps(vq, vb0);
        acc0_0 = _mm512_fmadd_ps(d0, d0, acc0_0);

        __m512 vb1 = _mm512_maskz_loadu_ps(mask, b1 + i);
        __m512 d1 = _mm512_sub_ps(vq, vb1);
        acc1_0 = _mm512_fmadd_ps(d1, d1, acc1_0);

        __m512 vb2 = _mm512_maskz_loadu_ps(mask, b2 + i);
        __m512 d2 = _mm512_sub_ps(vq, vb2);
        acc2_0 = _mm512_fmadd_ps(d2, d2, acc2_0);

        __m512 vb3 = _mm512_maskz_loadu_ps(mask, b3 + i);
        __m512 d3 = _mm512_sub_ps(vq, vb3);
        acc3_0 = _mm512_fmadd_ps(d3, d3, acc3_0);
    }

    distances[0] = _mm512_reduce_add_ps(acc0_0);
    distances[1] = _mm512_reduce_add_ps(acc1_0);
    distances[2] = _mm512_reduce_add_ps(acc2_0);
    distances[3] = _mm512_reduce_add_ps(acc3_0);
}

// Mathematical formula: \langle q, b_j \rangle = \sum_{i=0}^{D-1} q_i \cdot b_{j,i} \quad \forall j \in \{0, 1, 2, 3\}
void dot_product_1to4_avx512_kernel(
    const float* query,
    const float* b0,
    const float* b1,
    const float* b2,
    const float* b3,
    size_t dim,
    float* distances
) noexcept {
    __m512 acc0_0 = _mm512_setzero_ps();
    __m512 acc0_1 = _mm512_setzero_ps();
    __m512 acc1_0 = _mm512_setzero_ps();
    __m512 acc1_1 = _mm512_setzero_ps();
    __m512 acc2_0 = _mm512_setzero_ps();
    __m512 acc2_1 = _mm512_setzero_ps();
    __m512 acc3_0 = _mm512_setzero_ps();
    __m512 acc3_1 = _mm512_setzero_ps();

    size_t i = 0;
    for (; i + 32 <= dim; i += 32) {
        __m512 vq0 = _mm512_loadu_ps(query + i + 0);
        acc0_0 = _mm512_fmadd_ps(vq0, _mm512_loadu_ps(b0 + i + 0), acc0_0);
        acc1_0 = _mm512_fmadd_ps(vq0, _mm512_loadu_ps(b1 + i + 0), acc1_0);
        acc2_0 = _mm512_fmadd_ps(vq0, _mm512_loadu_ps(b2 + i + 0), acc2_0);
        acc3_0 = _mm512_fmadd_ps(vq0, _mm512_loadu_ps(b3 + i + 0), acc3_0);

        __m512 vq1 = _mm512_loadu_ps(query + i + 16);
        acc0_1 = _mm512_fmadd_ps(vq1, _mm512_loadu_ps(b0 + i + 16), acc0_1);
        acc1_1 = _mm512_fmadd_ps(vq1, _mm512_loadu_ps(b1 + i + 16), acc1_1);
        acc2_1 = _mm512_fmadd_ps(vq1, _mm512_loadu_ps(b2 + i + 16), acc2_1);
        acc3_1 = _mm512_fmadd_ps(vq1, _mm512_loadu_ps(b3 + i + 16), acc3_1);
    }

    if (i + 16 <= dim) {
        __m512 vq = _mm512_loadu_ps(query + i);
        acc0_0 = _mm512_fmadd_ps(vq, _mm512_loadu_ps(b0 + i), acc0_0);
        acc1_0 = _mm512_fmadd_ps(vq, _mm512_loadu_ps(b1 + i), acc1_0);
        acc2_0 = _mm512_fmadd_ps(vq, _mm512_loadu_ps(b2 + i), acc2_0);
        acc3_0 = _mm512_fmadd_ps(vq, _mm512_loadu_ps(b3 + i), acc3_0);
        i += 16;
    }

    acc0_0 = _mm512_add_ps(acc0_0, acc0_1);
    acc1_0 = _mm512_add_ps(acc1_0, acc1_1);
    acc2_0 = _mm512_add_ps(acc2_0, acc2_1);
    acc3_0 = _mm512_add_ps(acc3_0, acc3_1);

    if (const size_t rem = dim - i; rem > 0) {
        const __mmask16 mask = static_cast<__mmask16>((1U << rem) - 1U);
        __m512 vq = _mm512_maskz_loadu_ps(mask, query + i);
        acc0_0 = _mm512_fmadd_ps(vq, _mm512_maskz_loadu_ps(mask, b0 + i), acc0_0);
        acc1_0 = _mm512_fmadd_ps(vq, _mm512_maskz_loadu_ps(mask, b1 + i), acc1_0);
        acc2_0 = _mm512_fmadd_ps(vq, _mm512_maskz_loadu_ps(mask, b2 + i), acc2_0);
        acc3_0 = _mm512_fmadd_ps(vq, _mm512_maskz_loadu_ps(mask, b3 + i), acc3_0);
    }

    distances[0] = _mm512_reduce_add_ps(acc0_0);
    distances[1] = _mm512_reduce_add_ps(acc1_0);
    distances[2] = _mm512_reduce_add_ps(acc2_0);
    distances[3] = _mm512_reduce_add_ps(acc3_0);
}

// Mathematical formula: \mathcal{D}_{\text{IP}}(q, b_j) = -\langle q, b_j \rangle \quad \forall j \in \{0, 1, 2, 3\}
void dot_product_distance_1to4_avx512_kernel(
    const float* query,
    const float* b0,
    const float* b1,
    const float* b2,
    const float* b3,
    size_t dim,
    float* distances
) noexcept {
    dot_product_1to4_avx512_kernel(query, b0, b1, b2, b3, dim, distances);
    distances[0] = -distances[0];
    distances[1] = -distances[1];
    distances[2] = -distances[2];
    distances[3] = -distances[3];
}

// Mathematical formula: \mathcal{D}_{\cos}(q, b_j) = 1.0 - \frac{\langle q, b_j \rangle}{\|q\|_2 \cdot \|b_j\|_2} \quad \forall j \in \{0, 1, 2, 3\}
void cosine_distance_1to4_avx512_kernel(
    const float* query,
    const float* b0,
    const float* b1,
    const float* b2,
    const float* b3,
    size_t dim,
    float* distances
) noexcept {
    __m512 nq_acc = _mm512_setzero_ps();
    __m512 dot0 = _mm512_setzero_ps();
    __m512 dot1 = _mm512_setzero_ps();
    __m512 dot2 = _mm512_setzero_ps();
    __m512 dot3 = _mm512_setzero_ps();
    __m512 nb0 = _mm512_setzero_ps();
    __m512 nb1 = _mm512_setzero_ps();
    __m512 nb2 = _mm512_setzero_ps();
    __m512 nb3 = _mm512_setzero_ps();

    size_t i = 0;
    for (; i + 16 <= dim; i += 16) {
        __m512 vq = _mm512_loadu_ps(query + i);
        nq_acc = _mm512_fmadd_ps(vq, vq, nq_acc);

        __m512 vb0 = _mm512_loadu_ps(b0 + i);
        dot0 = _mm512_fmadd_ps(vq, vb0, dot0);
        nb0  = _mm512_fmadd_ps(vb0, vb0, nb0);

        __m512 vb1 = _mm512_loadu_ps(b1 + i);
        dot1 = _mm512_fmadd_ps(vq, vb1, dot1);
        nb1  = _mm512_fmadd_ps(vb1, vb1, nb1);

        __m512 vb2 = _mm512_loadu_ps(b2 + i);
        dot2 = _mm512_fmadd_ps(vq, vb2, dot2);
        nb2  = _mm512_fmadd_ps(vb2, vb2, nb2);

        __m512 vb3 = _mm512_loadu_ps(b3 + i);
        dot3 = _mm512_fmadd_ps(vq, vb3, dot3);
        nb3  = _mm512_fmadd_ps(vb3, vb3, nb3);
    }

    if (const size_t rem = dim - i; rem > 0) {
        const __mmask16 mask = static_cast<__mmask16>((1U << rem) - 1U);
        __m512 vq = _mm512_maskz_loadu_ps(mask, query + i);
        nq_acc = _mm512_fmadd_ps(vq, vq, nq_acc);

        __m512 vb0 = _mm512_maskz_loadu_ps(mask, b0 + i);
        dot0 = _mm512_fmadd_ps(vq, vb0, dot0);
        nb0  = _mm512_fmadd_ps(vb0, vb0, nb0);

        __m512 vb1 = _mm512_maskz_loadu_ps(mask, b1 + i);
        dot1 = _mm512_fmadd_ps(vq, vb1, dot1);
        nb1  = _mm512_fmadd_ps(vb1, vb1, nb1);

        __m512 vb2 = _mm512_maskz_loadu_ps(mask, b2 + i);
        dot2 = _mm512_fmadd_ps(vq, vb2, dot2);
        nb2  = _mm512_fmadd_ps(vb2, vb2, nb2);

        __m512 vb3 = _mm512_maskz_loadu_ps(mask, b3 + i);
        dot3 = _mm512_fmadd_ps(vq, vb3, dot3);
        nb3  = _mm512_fmadd_ps(vb3, vb3, nb3);
    }

    float nq = _mm512_reduce_add_ps(nq_acc);
    if (nq <= 0.0f) {
        distances[0] = 1.0f;
        distances[1] = 1.0f;
        distances[2] = 1.0f;
        distances[3] = 1.0f;
        return;
    }

    const float sqrt_q = std::sqrt(nq);
    const float dots[4] = {
        _mm512_reduce_add_ps(dot0),
        _mm512_reduce_add_ps(dot1),
        _mm512_reduce_add_ps(dot2),
        _mm512_reduce_add_ps(dot3)
    };
    const float norms_b[4] = {
        _mm512_reduce_add_ps(nb0),
        _mm512_reduce_add_ps(nb1),
        _mm512_reduce_add_ps(nb2),
        _mm512_reduce_add_ps(nb3)
    };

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
float l2_squared_avx512_kernel(const float* a, const float* b, size_t dim) noexcept {
    return l2_squared_scalar_kernel(a, b, dim);
}

float dot_product_avx512_kernel(const float* a, const float* b, size_t dim) noexcept {
    return dot_product_scalar_kernel(a, b, dim);
}

float dot_product_distance_avx512_kernel(const float* a, const float* b, size_t dim) noexcept {
    return dot_product_distance_scalar_kernel(a, b, dim);
}

float cosine_distance_avx512_kernel(const float* a, const float* b, size_t dim) noexcept {
    return cosine_distance_scalar_kernel(a, b, dim);
}

void l2_squared_1to4_avx512_kernel(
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

void dot_product_1to4_avx512_kernel(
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

void dot_product_distance_1to4_avx512_kernel(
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

void cosine_distance_1to4_avx512_kernel(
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
