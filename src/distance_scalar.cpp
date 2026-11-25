#include "hnsw/distance.hpp"

#include <cmath>

namespace hnsw {

// Mathematical formula: \mathcal{D}_{L2}^2(a, b) = \sum_{i=0}^{D-1} (a_i - b_i)^2
float l2_squared_scalar_kernel(const float* a, const float* b, size_t dim) noexcept {
    float sum0 = 0.0f;
    float sum1 = 0.0f;
    float sum2 = 0.0f;
    float sum3 = 0.0f;

    size_t i = 0;
    for (; i + 4 <= dim; i += 4) {
        const float diff0 = a[i + 0] - b[i + 0];
        const float diff1 = a[i + 1] - b[i + 1];
        const float diff2 = a[i + 2] - b[i + 2];
        const float diff3 = a[i + 3] - b[i + 3];

        sum0 += diff0 * diff0;
        sum1 += diff1 * diff1;
        sum2 += diff2 * diff2;
        sum3 += diff3 * diff3;
    }

    float total = (sum0 + sum1) + (sum2 + sum3);
    for (; i < dim; ++i) {
        const float diff = a[i] - b[i];
        total += diff * diff;
    }

    return total;
}

// Mathematical formula: \langle a, b \rangle = \sum_{i=0}^{D-1} a_i \cdot b_i
float dot_product_scalar_kernel(const float* a, const float* b, size_t dim) noexcept {
    float sum0 = 0.0f;
    float sum1 = 0.0f;
    float sum2 = 0.0f;
    float sum3 = 0.0f;

    size_t i = 0;
    for (; i + 4 <= dim; i += 4) {
        sum0 += a[i + 0] * b[i + 0];
        sum1 += a[i + 1] * b[i + 1];
        sum2 += a[i + 2] * b[i + 2];
        sum3 += a[i + 3] * b[i + 3];
    }

    float total = (sum0 + sum1) + (sum2 + sum3);
    for (; i < dim; ++i) {
        total += a[i] * b[i];
    }

    return total;
}

// Mathematical formula: \mathcal{D}_{\text{IP}}(a, b) = -\sum_{i=0}^{D-1} a_i \cdot b_i
float dot_product_distance_scalar_kernel(const float* a, const float* b, size_t dim) noexcept {
    return -dot_product_scalar_kernel(a, b, dim);
}

// Mathematical formula: \mathcal{D}_{\cos}(a, b) = 1.0 - \frac{\sum a_i b_i}{\sqrt{\sum a_i^2} \sqrt{\sum b_i^2}}
float cosine_distance_scalar_kernel(const float* a, const float* b, size_t dim) noexcept {
    float dot0 = 0.0f, dot1 = 0.0f, dot2 = 0.0f, dot3 = 0.0f;
    float norm_a0 = 0.0f, norm_a1 = 0.0f, norm_a2 = 0.0f, norm_a3 = 0.0f;
    float norm_b0 = 0.0f, norm_b1 = 0.0f, norm_b2 = 0.0f, norm_b3 = 0.0f;

    size_t i = 0;
    for (; i + 4 <= dim; i += 4) {
        const float ai0 = a[i + 0], bi0 = b[i + 0];
        const float ai1 = a[i + 1], bi1 = b[i + 1];
        const float ai2 = a[i + 2], bi2 = b[i + 2];
        const float ai3 = a[i + 3], bi3 = b[i + 3];

        dot0 += ai0 * bi0;
        dot1 += ai1 * bi1;
        dot2 += ai2 * bi2;
        dot3 += ai3 * bi3;

        norm_a0 += ai0 * ai0;
        norm_a1 += ai1 * ai1;
        norm_a2 += ai2 * ai2;
        norm_a3 += ai3 * ai3;

        norm_b0 += bi0 * bi0;
        norm_b1 += bi1 * bi1;
        norm_b2 += bi2 * bi2;
        norm_b3 += bi3 * bi3;
    }

    float dot = (dot0 + dot1) + (dot2 + dot3);
    float norm_a = (norm_a0 + norm_a1) + (norm_a2 + norm_a3);
    float norm_b = (norm_b0 + norm_b1) + (norm_b2 + norm_b3);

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
