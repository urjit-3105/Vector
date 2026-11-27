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
// 1-to-4 Batch Scalar Kernels
// =============================================================================

// Mathematical formula: \mathcal{D}_{L2}^2(q, b_j) = \sum_{i=0}^{D-1} (q_i - b_{j,i})^2 \quad \forall j \in \{0, 1, 2, 3\}
void l2_squared_1to4_scalar_kernel(
    const float* query,
    const float* b0,
    const float* b1,
    const float* b2,
    const float* b3,
    size_t dim,
    float* distances
) noexcept {
    float sum0_a = 0.0f, sum0_b = 0.0f;
    float sum1_a = 0.0f, sum1_b = 0.0f;
    float sum2_a = 0.0f, sum2_b = 0.0f;
    float sum3_a = 0.0f, sum3_b = 0.0f;

    size_t i = 0;
    for (; i + 2 <= dim; i += 2) {
        const float q0 = query[i + 0];
        const float q1 = query[i + 1];

        const float d0_0 = q0 - b0[i + 0];
        const float d0_1 = q1 - b0[i + 1];
        sum0_a += d0_0 * d0_0;
        sum0_b += d0_1 * d0_1;

        const float d1_0 = q0 - b1[i + 0];
        const float d1_1 = q1 - b1[i + 1];
        sum1_a += d1_0 * d1_0;
        sum1_b += d1_1 * d1_1;

        const float d2_0 = q0 - b2[i + 0];
        const float d2_1 = q1 - b2[i + 1];
        sum2_a += d2_0 * d2_0;
        sum2_b += d2_1 * d2_1;

        const float d3_0 = q0 - b3[i + 0];
        const float d3_1 = q1 - b3[i + 1];
        sum3_a += d3_0 * d3_0;
        sum3_b += d3_1 * d3_1;
    }

    float s0 = sum0_a + sum0_b;
    float s1 = sum1_a + sum1_b;
    float s2 = sum2_a + sum2_b;
    float s3 = sum3_a + sum3_b;

    for (; i < dim; ++i) {
        const float q = query[i];
        const float diff0 = q - b0[i];
        const float diff1 = q - b1[i];
        const float diff2 = q - b2[i];
        const float diff3 = q - b3[i];

        s0 += diff0 * diff0;
        s1 += diff1 * diff1;
        s2 += diff2 * diff2;
        s3 += diff3 * diff3;
    }

    distances[0] = s0;
    distances[1] = s1;
    distances[2] = s2;
    distances[3] = s3;
}

// Mathematical formula: \langle q, b_j \rangle = \sum_{i=0}^{D-1} q_i \cdot b_{j,i} \quad \forall j \in \{0, 1, 2, 3\}
void dot_product_1to4_scalar_kernel(
    const float* query,
    const float* b0,
    const float* b1,
    const float* b2,
    const float* b3,
    size_t dim,
    float* distances
) noexcept {
    float sum0_a = 0.0f, sum0_b = 0.0f;
    float sum1_a = 0.0f, sum1_b = 0.0f;
    float sum2_a = 0.0f, sum2_b = 0.0f;
    float sum3_a = 0.0f, sum3_b = 0.0f;

    size_t i = 0;
    for (; i + 2 <= dim; i += 2) {
        const float q0 = query[i + 0];
        const float q1 = query[i + 1];

        sum0_a += q0 * b0[i + 0];
        sum0_b += q1 * b0[i + 1];

        sum1_a += q0 * b1[i + 0];
        sum1_b += q1 * b1[i + 1];

        sum2_a += q0 * b2[i + 0];
        sum2_b += q1 * b2[i + 1];

        sum3_a += q0 * b3[i + 0];
        sum3_b += q1 * b3[i + 1];
    }

    float s0 = sum0_a + sum0_b;
    float s1 = sum1_a + sum1_b;
    float s2 = sum2_a + sum2_b;
    float s3 = sum3_a + sum3_b;

    for (; i < dim; ++i) {
        const float q = query[i];
        s0 += q * b0[i];
        s1 += q * b1[i];
        s2 += q * b2[i];
        s3 += q * b3[i];
    }

    distances[0] = s0;
    distances[1] = s1;
    distances[2] = s2;
    distances[3] = s3;
}

// Mathematical formula: \mathcal{D}_{\text{IP}}(q, b_j) = -\langle q, b_j \rangle \quad \forall j \in \{0, 1, 2, 3\}
void dot_product_distance_1to4_scalar_kernel(
    const float* query,
    const float* b0,
    const float* b1,
    const float* b2,
    const float* b3,
    size_t dim,
    float* distances
) noexcept {
    dot_product_1to4_scalar_kernel(query, b0, b1, b2, b3, dim, distances);
    distances[0] = -distances[0];
    distances[1] = -distances[1];
    distances[2] = -distances[2];
    distances[3] = -distances[3];
}

// Mathematical formula: \mathcal{D}_{\cos}(q, b_j) = 1.0 - \frac{\langle q, b_j \rangle}{\|q\|_2 \cdot \|b_j\|_2} \quad \forall j \in \{0, 1, 2, 3\}
void cosine_distance_1to4_scalar_kernel(
    const float* query,
    const float* b0,
    const float* b1,
    const float* b2,
    const float* b3,
    size_t dim,
    float* distances
) noexcept {
    // Amortize query norm: compute ||q||^2 once upfront using 4-way unrolled kernel
    const float norm_q = dot_product_scalar_kernel(query, query, dim);
    if (norm_q <= 0.0f) {
        distances[0] = 1.0f;
        distances[1] = 1.0f;
        distances[2] = 1.0f;
        distances[3] = 1.0f;
        return;
    }

    float dot0_a = 0.0f, dot0_b = 0.0f;
    float dot1_a = 0.0f, dot1_b = 0.0f;
    float dot2_a = 0.0f, dot2_b = 0.0f;
    float dot3_a = 0.0f, dot3_b = 0.0f;
    float norm_b0_a = 0.0f, norm_b0_b = 0.0f;
    float norm_b1_a = 0.0f, norm_b1_b = 0.0f;
    float norm_b2_a = 0.0f, norm_b2_b = 0.0f;
    float norm_b3_a = 0.0f, norm_b3_b = 0.0f;

    size_t i = 0;
    for (; i + 2 <= dim; i += 2) {
        const float q0 = query[i + 0];
        const float q1 = query[i + 1];

        const float v0_0 = b0[i + 0];
        const float v0_1 = b0[i + 1];
        dot0_a += q0 * v0_0;
        dot0_b += q1 * v0_1;
        norm_b0_a += v0_0 * v0_0;
        norm_b0_b += v0_1 * v0_1;

        const float v1_0 = b1[i + 0];
        const float v1_1 = b1[i + 1];
        dot1_a += q0 * v1_0;
        dot1_b += q1 * v1_1;
        norm_b1_a += v1_0 * v1_0;
        norm_b1_b += v1_1 * v1_1;

        const float v2_0 = b2[i + 0];
        const float v2_1 = b2[i + 1];
        dot2_a += q0 * v2_0;
        dot2_b += q1 * v2_1;
        norm_b2_a += v2_0 * v2_0;
        norm_b2_b += v2_1 * v2_1;

        const float v3_0 = b3[i + 0];
        const float v3_1 = b3[i + 1];
        dot3_a += q0 * v3_0;
        dot3_b += q1 * v3_1;
        norm_b3_a += v3_0 * v3_0;
        norm_b3_b += v3_1 * v3_1;
    }

    float dot0 = dot0_a + dot0_b;
    float dot1 = dot1_a + dot1_b;
    float dot2 = dot2_a + dot2_b;
    float dot3 = dot3_a + dot3_b;
    float norm_b0 = norm_b0_a + norm_b0_b;
    float norm_b1 = norm_b1_a + norm_b1_b;
    float norm_b2 = norm_b2_a + norm_b2_b;
    float norm_b3 = norm_b3_a + norm_b3_b;

    for (; i < dim; ++i) {
        const float q = query[i];

        const float v0 = b0[i];
        dot0 += q * v0;
        norm_b0 += v0 * v0;

        const float v1 = b1[i];
        dot1 += q * v1;
        norm_b1 += v1 * v1;

        const float v2 = b2[i];
        dot2 += q * v2;
        norm_b2 += v2 * v2;

        const float v3 = b3[i];
        dot3 += q * v3;
        norm_b3 += v3 * v3;
    }

    const float sqrt_q = std::sqrt(norm_q);
    const float dots[4] = {dot0, dot1, dot2, dot3};
    const float norms_b[4] = {norm_b0, norm_b1, norm_b2, norm_b3};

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

} // namespace hnsw
