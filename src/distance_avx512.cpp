#include "hnsw/distance.hpp"

#include <immintrin.h>
#include <cmath>

namespace hnsw {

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

    for (; i + 16 <= dim; i += 16) {
        __m512 va = _mm512_loadu_ps(a + i);
        __m512 vb = _mm512_loadu_ps(b + i);
        __m512 d = _mm512_sub_ps(va, vb);
        acc0 = _mm512_fmadd_ps(d, d, acc0);
    }

    acc0 = _mm512_add_ps(acc0, acc1);
    float total = _mm512_reduce_add_ps(acc0);

    for (; i < dim; ++i) {
        const float diff = a[i] - b[i];
        total += diff * diff;
    }

    return total;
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

    for (; i + 16 <= dim; i += 16) {
        __m512 va = _mm512_loadu_ps(a + i);
        __m512 vb = _mm512_loadu_ps(b + i);
        acc0 = _mm512_fmadd_ps(va, vb, acc0);
    }

    acc0 = _mm512_add_ps(acc0, acc1);
    float total = _mm512_reduce_add_ps(acc0);

    for (; i < dim; ++i) {
        total += a[i] * b[i];
    }

    return total;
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

    for (; i + 16 <= dim; i += 16) {
        __m512 va = _mm512_loadu_ps(a + i);
        __m512 vb = _mm512_loadu_ps(b + i);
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
