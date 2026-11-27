#include "hnsw/quantization.hpp"

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
#include <immintrin.h>
#endif
#include <cmath>
#include <cstring>
#include <algorithm>
#include <stdexcept>

namespace hnsw {

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
namespace {

// Mathematical formula: 8-lane horizontal sum across a 256-bit SIMD vector register
inline float hsum256(__m256 v) noexcept {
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
inline __m256i get_mask_avx2(size_t remainder) noexcept {
    alignas(32) static const int32_t MASK_TABLE[16] = {
        -1, -1, -1, -1, -1, -1, -1, -1,
         0,  0,  0,  0,  0,  0,  0,  0
    };
    return _mm256_loadu_si256(reinterpret_cast<const __m256i*>(&MASK_TABLE[8 - remainder]));
}

} // namespace
#endif

// =============================================================================
// Quantization and Dequantization Kernels
// =============================================================================

// Mathematical formula: q_i = round(255 * (x_i - min) / (max - min))
void quantize_vector_scalar(
    const float* src,
    uint8_t* dst,
    size_t dim,
    float& out_scale,
    float& out_offset
) noexcept {
    if (dim == 0 || src == nullptr || dst == nullptr) {
        out_scale = 0.0f;
        out_offset = 0.0f;
        return;
    }

    float min_val = src[0];
    float max_val = src[0];
    for (size_t i = 1; i < dim; ++i) {
        if (src[i] < min_val) min_val = src[i];
        if (src[i] > max_val) max_val = src[i];
    }

    if (max_val <= min_val || std::isnan(min_val) || std::isnan(max_val) || std::isinf(min_val) || std::isinf(max_val)) {
        out_scale = 0.0f;
        out_offset = min_val;
        std::memset(dst, 0, dim);
        return;
    }

    const double delta_d = static_cast<double>(max_val) - static_cast<double>(min_val);
    if (delta_d <= 0.0 || std::isnan(delta_d) || std::isinf(delta_d)) {
        out_scale = 0.0f;
        out_offset = min_val;
        std::memset(dst, 0, dim);
        return;
    }

    const double inv_scale_d = 255.0 / delta_d;
    const double out_scale_d = delta_d / 255.0;
    if (std::isinf(inv_scale_d) || std::isnan(inv_scale_d) || inv_scale_d <= 0.0 ||
        std::isinf(out_scale_d) || std::isnan(out_scale_d) || out_scale_d <= 0.0) {
        out_scale = 0.0f;
        out_offset = min_val;
        std::memset(dst, 0, dim);
        return;
    }

    out_scale = static_cast<float>(out_scale_d);
    out_offset = min_val;

    for (size_t i = 0; i < dim; ++i) {
        const double norm_d = (static_cast<double>(src[i]) - static_cast<double>(min_val)) * inv_scale_d;
        const double rounded = std::round(norm_d);
        const double clamped = std::clamp(rounded, 0.0, 255.0);
        dst[i] = static_cast<uint8_t>(clamped);
    }
}

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)

void quantize_vector_avx2(
    const float* src,
    uint8_t* dst,
    size_t dim,
    float& out_scale,
    float& out_offset
) noexcept {
    if (dim == 0 || src == nullptr || dst == nullptr) {
        out_scale = 0.0f;
        out_offset = 0.0f;
        return;
    }

    __m256 min_vec = _mm256_set1_ps(src[0]);
    __m256 max_vec = _mm256_set1_ps(src[0]);

    size_t i = 0;
    for (; i + 8 <= dim; i += 8) {
        __m256 v = _mm256_loadu_ps(src + i);
        min_vec = _mm256_min_ps(min_vec, v);
        max_vec = _mm256_max_ps(max_vec, v);
    }

    alignas(32) float min_arr[8];
    alignas(32) float max_arr[8];
    _mm256_storeu_ps(min_arr, min_vec);
    _mm256_storeu_ps(max_arr, max_vec);

    float min_val = min_arr[0];
    float max_val = max_arr[0];
    for (size_t j = 1; j < 8; ++j) {
        if (min_arr[j] < min_val) min_val = min_arr[j];
        if (max_arr[j] > max_val) max_val = max_arr[j];
    }
    for (; i < dim; ++i) {
        if (src[i] < min_val) min_val = src[i];
        if (src[i] > max_val) max_val = src[i];
    }

    if (max_val <= min_val || std::isnan(min_val) || std::isnan(max_val) || std::isinf(min_val) || std::isinf(max_val)) {
        out_scale = 0.0f;
        out_offset = min_val;
        std::memset(dst, 0, dim);
        return;
    }

    const double delta_d = static_cast<double>(max_val) - static_cast<double>(min_val);
    if (delta_d <= 0.0 || std::isnan(delta_d) || std::isinf(delta_d)) {
        out_scale = 0.0f;
        out_offset = min_val;
        std::memset(dst, 0, dim);
        return;
    }

    const double inv_scale_d = 255.0 / delta_d;
    const double out_scale_d = delta_d / 255.0;
    if (std::isinf(inv_scale_d) || std::isnan(inv_scale_d) || inv_scale_d <= 0.0 ||
        std::isinf(out_scale_d) || std::isnan(out_scale_d) || out_scale_d <= 0.0) {
        out_scale = 0.0f;
        out_offset = min_val;
        std::memset(dst, 0, dim);
        return;
    }

    out_scale = static_cast<float>(out_scale_d);
    out_offset = min_val;

    const bool delta_overflow = std::isinf(max_val - min_val);
    const __m256 v_min = _mm256_set1_ps(min_val);
    const __m256 v_inv_scale = _mm256_set1_ps(static_cast<float>(inv_scale_d));
    const __m256 v_min_scaled = delta_overflow
        ? _mm256_set1_ps(static_cast<float>(static_cast<double>(min_val) * inv_scale_d))
        : _mm256_setzero_ps();
    const __m256 v_half = _mm256_set1_ps(0.5f);

    i = 0;
    for (; i + 16 <= dim; i += 16) {
        __m256 v0 = _mm256_loadu_ps(src + i + 0);
        __m256 v1 = _mm256_loadu_ps(src + i + 8);

        __m256 norm0 = delta_overflow
            ? _mm256_sub_ps(_mm256_mul_ps(v0, v_inv_scale), v_min_scaled)
            : _mm256_mul_ps(_mm256_sub_ps(v0, v_min), v_inv_scale);

        __m256 norm1 = delta_overflow
            ? _mm256_sub_ps(_mm256_mul_ps(v1, v_inv_scale), v_min_scaled)
            : _mm256_mul_ps(_mm256_sub_ps(v1, v_min), v_inv_scale);

        __m256i i32_0 = _mm256_cvttps_epi32(_mm256_add_ps(norm0, v_half));
        __m256i i32_1 = _mm256_cvttps_epi32(_mm256_add_ps(norm1, v_half));

        __m128i lo0 = _mm256_castsi256_si128(i32_0);
        __m128i hi0 = _mm256_extracti128_si256(i32_0, 1);
        __m128i p16_0 = _mm_packus_epi32(lo0, hi0);

        __m128i lo1 = _mm256_castsi256_si128(i32_1);
        __m128i hi1 = _mm256_extracti128_si256(i32_1, 1);
        __m128i p16_1 = _mm_packus_epi32(lo1, hi1);

        __m128i p8 = _mm_packus_epi16(p16_0, p16_1);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i), p8);
    }

    for (; i + 8 <= dim; i += 8) {
        __m256 v = _mm256_loadu_ps(src + i);
        __m256 norm = delta_overflow
            ? _mm256_sub_ps(_mm256_mul_ps(v, v_inv_scale), v_min_scaled)
            : _mm256_mul_ps(_mm256_sub_ps(v, v_min), v_inv_scale);

        __m256i i32 = _mm256_cvttps_epi32(_mm256_add_ps(norm, v_half));

        __m128i lo = _mm256_castsi256_si128(i32);
        __m128i hi = _mm256_extracti128_si256(i32, 1);
        __m128i p16 = _mm_packus_epi32(lo, hi);
        __m128i p8 = _mm_packus_epi16(p16, p16);

        _mm_storel_epi64(reinterpret_cast<__m128i*>(dst + i), p8);
    }

    for (; i < dim; ++i) {
        const double norm_d = (static_cast<double>(src[i]) - static_cast<double>(min_val)) * inv_scale_d;
        const double rounded = std::round(norm_d);
        const double clamped = std::clamp(rounded, 0.0, 255.0);
        dst[i] = static_cast<uint8_t>(clamped);
    }
}

// Mathematical formula: x_i' = q_i * scale + offset
void dequantize_vector_scalar(
    const uint8_t* code,
    float scale,
    float offset,
    size_t dim,
    float* out_vec
) noexcept {
    if (dim == 0 || code == nullptr || out_vec == nullptr) {
        return;
    }
    for (size_t i = 0; i < dim; ++i) {
        out_vec[i] = static_cast<float>(code[i]) * scale + offset;
    }
}

void dequantize_vector_avx2(
    const uint8_t* code,
    float scale,
    float offset,
    size_t dim,
    float* out_vec
) noexcept {
    if (dim == 0 || code == nullptr || out_vec == nullptr) {
        return;
    }
    const __m256 v_scale = _mm256_set1_ps(scale);
    const __m256 v_offset = _mm256_set1_ps(offset);

    size_t i = 0;
    for (; i + 8 <= dim; i += 8) {
        __m128i c8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(code + i));
        __m256 f = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(c8));
        __m256 v = _mm256_fmadd_ps(f, v_scale, v_offset);
        _mm256_storeu_ps(out_vec + i, v);
    }

    for (; i < dim; ++i) {
        out_vec[i] = static_cast<float>(code[i]) * scale + offset;
    }
}

// =============================================================================
// Asymmetric Distance Kernels (FP32 Query vs Quantized Vector)
// =============================================================================

// Mathematical formula: \mathcal{D}_{L2}^2(q, v') = \sum (q_i - (c_i * s + o))^2
float asymmetric_l2_squared_scalar(
    const float* query,
    const uint8_t* code,
    float scale,
    float offset,
    size_t dim
) noexcept {
    float sum0 = 0.0f, sum1 = 0.0f, sum2 = 0.0f, sum3 = 0.0f;
    size_t i = 0;
    for (; i + 4 <= dim; i += 4) {
        const float v0 = static_cast<float>(code[i + 0]) * scale + offset;
        const float v1 = static_cast<float>(code[i + 1]) * scale + offset;
        const float v2 = static_cast<float>(code[i + 2]) * scale + offset;
        const float v3 = static_cast<float>(code[i + 3]) * scale + offset;

        const float d0 = query[i + 0] - v0;
        const float d1 = query[i + 1] - v1;
        const float d2 = query[i + 2] - v2;
        const float d3 = query[i + 3] - v3;

        sum0 += d0 * d0;
        sum1 += d1 * d1;
        sum2 += d2 * d2;
        sum3 += d3 * d3;
    }

    float total = (sum0 + sum1) + (sum2 + sum3);
    for (; i < dim; ++i) {
        const float v = static_cast<float>(code[i]) * scale + offset;
        const float d = query[i] - v;
        total += d * d;
    }
    return total;
}

float asymmetric_l2_squared_avx2(
    const float* query,
    const uint8_t* code,
    float scale,
    float offset,
    size_t dim
) noexcept {
    const __m256 v_scale = _mm256_set1_ps(scale);
    const __m256 v_offset = _mm256_set1_ps(offset);

    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    __m256 acc2 = _mm256_setzero_ps();
    __m256 acc3 = _mm256_setzero_ps();

    size_t i = 0;
    for (; i + 32 <= dim; i += 32) {
        __m256i c32 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(code + i));
        __m128i c_lo = _mm256_castsi256_si128(c32);
        __m128i c_hi = _mm256_extracti128_si256(c32, 1);

        __m256 f0 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(c_lo));
        __m256 f1 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(c_lo, 8)));
        __m256 f2 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(c_hi));
        __m256 f3 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(c_hi, 8)));

        __m256 v0 = _mm256_fmadd_ps(f0, v_scale, v_offset);
        __m256 v1 = _mm256_fmadd_ps(f1, v_scale, v_offset);
        __m256 v2 = _mm256_fmadd_ps(f2, v_scale, v_offset);
        __m256 v3 = _mm256_fmadd_ps(f3, v_scale, v_offset);

        __m256 q0 = _mm256_loadu_ps(query + i + 0);
        __m256 q1 = _mm256_loadu_ps(query + i + 8);
        __m256 q2 = _mm256_loadu_ps(query + i + 16);
        __m256 q3 = _mm256_loadu_ps(query + i + 24);

        __m256 d0 = _mm256_sub_ps(q0, v0);
        __m256 d1 = _mm256_sub_ps(q1, v1);
        __m256 d2 = _mm256_sub_ps(q2, v2);
        __m256 d3 = _mm256_sub_ps(q3, v3);

        acc0 = _mm256_fmadd_ps(d0, d0, acc0);
        acc1 = _mm256_fmadd_ps(d1, d1, acc1);
        acc2 = _mm256_fmadd_ps(d2, d2, acc2);
        acc3 = _mm256_fmadd_ps(d3, d3, acc3);
    }

    for (; i + 8 <= dim; i += 8) {
        __m128i c8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(code + i));
        __m256 f = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(c8));
        __m256 v = _mm256_fmadd_ps(f, v_scale, v_offset);
        __m256 q = _mm256_loadu_ps(query + i);
        __m256 d = _mm256_sub_ps(q, v);
        acc0 = _mm256_fmadd_ps(d, d, acc0);
    }

    if (const size_t rem = dim - i; rem > 0) {
        alignas(16) uint8_t temp[16] = {0};
        std::memcpy(temp, code + i, rem);
        __m128i c8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(temp));
        __m256 f = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(c8));
        __m256 v = _mm256_fmadd_ps(f, v_scale, v_offset);
        __m256i mask = get_mask_avx2(rem);
        __m256 q = _mm256_maskload_ps(query + i, mask);
        __m256 d = _mm256_sub_ps(q, v);
        d = _mm256_blendv_ps(_mm256_setzero_ps(), d, _mm256_castsi256_ps(mask));
        acc0 = _mm256_fmadd_ps(d, d, acc0);
    }

    acc0 = _mm256_add_ps(acc0, acc1);
    acc2 = _mm256_add_ps(acc2, acc3);
    acc0 = _mm256_add_ps(acc0, acc2);
    return hsum256(acc0);
}

// Mathematical formula: \langle q, v' \rangle = \sum q_i * (c_i * s + o)
float asymmetric_dot_product_scalar(
    const float* query,
    const uint8_t* code,
    float scale,
    float offset,
    size_t dim
) noexcept {
    float sum0 = 0.0f, sum1 = 0.0f, sum2 = 0.0f, sum3 = 0.0f;
    size_t i = 0;
    for (; i + 4 <= dim; i += 4) {
        const float v0 = static_cast<float>(code[i + 0]) * scale + offset;
        const float v1 = static_cast<float>(code[i + 1]) * scale + offset;
        const float v2 = static_cast<float>(code[i + 2]) * scale + offset;
        const float v3 = static_cast<float>(code[i + 3]) * scale + offset;

        sum0 += query[i + 0] * v0;
        sum1 += query[i + 1] * v1;
        sum2 += query[i + 2] * v2;
        sum3 += query[i + 3] * v3;
    }

    float total = (sum0 + sum1) + (sum2 + sum3);
    for (; i < dim; ++i) {
        const float v = static_cast<float>(code[i]) * scale + offset;
        total += query[i] * v;
    }
    return total;
}

float asymmetric_dot_product_distance_scalar(
    const float* query,
    const uint8_t* code,
    float scale,
    float offset,
    size_t dim
) noexcept {
    return -asymmetric_dot_product_scalar(query, code, scale, offset, dim);
}

float asymmetric_dot_product_avx2(
    const float* query,
    const uint8_t* code,
    float scale,
    float offset,
    size_t dim
) noexcept {
    const __m256 v_scale = _mm256_set1_ps(scale);
    const __m256 v_offset = _mm256_set1_ps(offset);

    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    __m256 acc2 = _mm256_setzero_ps();
    __m256 acc3 = _mm256_setzero_ps();

    size_t i = 0;
    for (; i + 32 <= dim; i += 32) {
        __m256i c32 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(code + i));
        __m128i c_lo = _mm256_castsi256_si128(c32);
        __m128i c_hi = _mm256_extracti128_si256(c32, 1);

        __m256 f0 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(c_lo));
        __m256 f1 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(c_lo, 8)));
        __m256 f2 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(c_hi));
        __m256 f3 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(c_hi, 8)));

        __m256 v0 = _mm256_fmadd_ps(f0, v_scale, v_offset);
        __m256 v1 = _mm256_fmadd_ps(f1, v_scale, v_offset);
        __m256 v2 = _mm256_fmadd_ps(f2, v_scale, v_offset);
        __m256 v3 = _mm256_fmadd_ps(f3, v_scale, v_offset);

        __m256 q0 = _mm256_loadu_ps(query + i + 0);
        __m256 q1 = _mm256_loadu_ps(query + i + 8);
        __m256 q2 = _mm256_loadu_ps(query + i + 16);
        __m256 q3 = _mm256_loadu_ps(query + i + 24);

        acc0 = _mm256_fmadd_ps(q0, v0, acc0);
        acc1 = _mm256_fmadd_ps(q1, v1, acc1);
        acc2 = _mm256_fmadd_ps(q2, v2, acc2);
        acc3 = _mm256_fmadd_ps(q3, v3, acc3);
    }

    for (; i + 8 <= dim; i += 8) {
        __m128i c8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(code + i));
        __m256 f = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(c8));
        __m256 v = _mm256_fmadd_ps(f, v_scale, v_offset);
        __m256 q = _mm256_loadu_ps(query + i);
        acc0 = _mm256_fmadd_ps(q, v, acc0);
    }

    if (const size_t rem = dim - i; rem > 0) {
        alignas(16) uint8_t temp[16] = {0};
        std::memcpy(temp, code + i, rem);
        __m128i c8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(temp));
        __m256 f = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(c8));
        __m256 v = _mm256_fmadd_ps(f, v_scale, v_offset);
        __m256i mask = get_mask_avx2(rem);
        __m256 q = _mm256_maskload_ps(query + i, mask);
        __m256 prod = _mm256_mul_ps(q, v);
        prod = _mm256_blendv_ps(_mm256_setzero_ps(), prod, _mm256_castsi256_ps(mask));
        acc0 = _mm256_add_ps(acc0, prod);
    }

    acc0 = _mm256_add_ps(acc0, acc1);
    acc2 = _mm256_add_ps(acc2, acc3);
    acc0 = _mm256_add_ps(acc0, acc2);
    return hsum256(acc0);
}

float asymmetric_dot_product_distance_avx2(
    const float* query,
    const uint8_t* code,
    float scale,
    float offset,
    size_t dim
) noexcept {
    return -asymmetric_dot_product_avx2(query, code, scale, offset, dim);
}

// Mathematical formula: \mathcal{D}_{\cos}(q, v') = 1.0 - \frac{\sum q_i v_i'}{\sqrt{\sum q_i^2} \sqrt{\sum (v_i')^2}}
float asymmetric_cosine_distance_scalar(
    const float* query,
    const uint8_t* code,
    float scale,
    float offset,
    size_t dim
) noexcept {
    float dot0 = 0.0f, dot1 = 0.0f, dot2 = 0.0f, dot3 = 0.0f;
    float nq0 = 0.0f, nq1 = 0.0f, nq2 = 0.0f, nq3 = 0.0f;
    float nv0 = 0.0f, nv1 = 0.0f, nv2 = 0.0f, nv3 = 0.0f;

    size_t i = 0;
    for (; i + 4 <= dim; i += 4) {
        const float v0 = static_cast<float>(code[i + 0]) * scale + offset;
        const float v1 = static_cast<float>(code[i + 1]) * scale + offset;
        const float v2 = static_cast<float>(code[i + 2]) * scale + offset;
        const float v3 = static_cast<float>(code[i + 3]) * scale + offset;

        const float q0 = query[i + 0], q1 = query[i + 1], q2 = query[i + 2], q3 = query[i + 3];

        dot0 += q0 * v0; dot1 += q1 * v1; dot2 += q2 * v2; dot3 += q3 * v3;
        nq0 += q0 * q0;  nq1 += q1 * q1;  nq2 += q2 * q2;  nq3 += q3 * q3;
        nv0 += v0 * v0;  nv1 += v1 * v1;  nv2 += v2 * v2;  nv3 += v3 * v3;
    }

    float dot = (dot0 + dot1) + (dot2 + dot3);
    float nq = (nq0 + nq1) + (nq2 + nq3);
    float nv = (nv0 + nv1) + (nv2 + nv3);

    for (; i < dim; ++i) {
        const float v = static_cast<float>(code[i]) * scale + offset;
        const float q = query[i];
        dot += q * v;
        nq += q * q;
        nv += v * v;
    }

    if (nq <= 0.0f || nv <= 0.0f) {
        return 1.0f;
    }

    const float denom = std::sqrt(nq) * std::sqrt(nv);
    if (denom < 1e-12f) {
        return 1.0f;
    }

    const float sim = std::clamp(dot / denom, -1.0f, 1.0f);
    return 1.0f - sim;
}

float asymmetric_cosine_distance_avx2(
    const float* query,
    const uint8_t* code,
    float scale,
    float offset,
    size_t dim
) noexcept {
    const __m256 v_scale = _mm256_set1_ps(scale);
    const __m256 v_offset = _mm256_set1_ps(offset);

    __m256 dot0 = _mm256_setzero_ps();
    __m256 dot1 = _mm256_setzero_ps();
    __m256 nq0 = _mm256_setzero_ps();
    __m256 nq1 = _mm256_setzero_ps();
    __m256 nv0 = _mm256_setzero_ps();
    __m256 nv1 = _mm256_setzero_ps();

    size_t i = 0;
    for (; i + 16 <= dim; i += 16) {
        __m128i c16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(code + i));
        __m256 f0 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(c16));
        __m256 f1 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(c16, 8)));

        __m256 v0 = _mm256_fmadd_ps(f0, v_scale, v_offset);
        __m256 v1 = _mm256_fmadd_ps(f1, v_scale, v_offset);

        __m256 q0 = _mm256_loadu_ps(query + i + 0);
        __m256 q1 = _mm256_loadu_ps(query + i + 8);

        dot0 = _mm256_fmadd_ps(q0, v0, dot0);
        dot1 = _mm256_fmadd_ps(q1, v1, dot1);

        nq0 = _mm256_fmadd_ps(q0, q0, nq0);
        nq1 = _mm256_fmadd_ps(q1, q1, nq1);

        nv0 = _mm256_fmadd_ps(v0, v0, nv0);
        nv1 = _mm256_fmadd_ps(v1, v1, nv1);
    }

    for (; i + 8 <= dim; i += 8) {
        __m128i c8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(code + i));
        __m256 f = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(c8));
        __m256 v = _mm256_fmadd_ps(f, v_scale, v_offset);
        __m256 q = _mm256_loadu_ps(query + i);

        dot0 = _mm256_fmadd_ps(q, v, dot0);
        nq0 = _mm256_fmadd_ps(q, q, nq0);
        nv0 = _mm256_fmadd_ps(v, v, nv0);
    }

    if (const size_t rem = dim - i; rem > 0) {
        alignas(16) uint8_t temp[16] = {0};
        std::memcpy(temp, code + i, rem);
        __m128i c8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(temp));
        __m256 f = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(c8));
        __m256 v = _mm256_fmadd_ps(f, v_scale, v_offset);
        __m256i mask = get_mask_avx2(rem);
        __m256 q = _mm256_maskload_ps(query + i, mask);

        __m256 mask_ps = _mm256_castsi256_ps(mask);
        __m256 prod = _mm256_blendv_ps(_mm256_setzero_ps(), _mm256_mul_ps(q, v), mask_ps);
        __m256 nq_val = _mm256_blendv_ps(_mm256_setzero_ps(), _mm256_mul_ps(q, q), mask_ps);
        __m256 nv_val = _mm256_blendv_ps(_mm256_setzero_ps(), _mm256_mul_ps(v, v), mask_ps);

        dot0 = _mm256_add_ps(dot0, prod);
        nq0 = _mm256_add_ps(nq0, nq_val);
        nv0 = _mm256_add_ps(nv0, nv_val);
    }

    dot0 = _mm256_add_ps(dot0, dot1);
    nq0 = _mm256_add_ps(nq0, nq1);
    nv0 = _mm256_add_ps(nv0, nv1);

    const float dot = hsum256(dot0);
    const float nq = hsum256(nq0);
    const float nv = hsum256(nv0);

    if (nq <= 0.0f || nv <= 0.0f) {
        return 1.0f;
    }

    const float denom = std::sqrt(nq) * std::sqrt(nv);
    if (denom < 1e-12f) {
        return 1.0f;
    }

    const float sim = std::clamp(dot / denom, -1.0f, 1.0f);
    return 1.0f - sim;
}

// =============================================================================
// 1-to-4 Batch Asymmetric Distance Kernels
// =============================================================================

void asymmetric_l2_squared_1to4_scalar(
    const float* query,
    const uint8_t* c0, float s0, float o0,
    const uint8_t* c1, float s1, float o1,
    const uint8_t* c2, float s2, float o2,
    const uint8_t* c3, float s3, float o3,
    size_t dim,
    float* distances
) noexcept {
    distances[0] = asymmetric_l2_squared_scalar(query, c0, s0, o0, dim);
    distances[1] = asymmetric_l2_squared_scalar(query, c1, s1, o1, dim);
    distances[2] = asymmetric_l2_squared_scalar(query, c2, s2, o2, dim);
    distances[3] = asymmetric_l2_squared_scalar(query, c3, s3, o3, dim);
}

void asymmetric_dot_product_distance_1to4_scalar(
    const float* query,
    const uint8_t* c0, float s0, float o0,
    const uint8_t* c1, float s1, float o1,
    const uint8_t* c2, float s2, float o2,
    const uint8_t* c3, float s3, float o3,
    size_t dim,
    float* distances
) noexcept {
    distances[0] = asymmetric_dot_product_distance_scalar(query, c0, s0, o0, dim);
    distances[1] = asymmetric_dot_product_distance_scalar(query, c1, s1, o1, dim);
    distances[2] = asymmetric_dot_product_distance_scalar(query, c2, s2, o2, dim);
    distances[3] = asymmetric_dot_product_distance_scalar(query, c3, s3, o3, dim);
}

void asymmetric_cosine_distance_1to4_scalar(
    const float* query,
    const uint8_t* c0, float s0, float o0,
    const uint8_t* c1, float s1, float o1,
    const uint8_t* c2, float s2, float o2,
    const uint8_t* c3, float s3, float o3,
    size_t dim,
    float* distances
) noexcept {
    float nq = 0.0f;
    float dot0 = 0.0f, dot1 = 0.0f, dot2 = 0.0f, dot3 = 0.0f;
    float nv0 = 0.0f, nv1 = 0.0f, nv2 = 0.0f, nv3 = 0.0f;

    for (size_t i = 0; i < dim; ++i) {
        const float q = query[i];
        nq += q * q;

        const float v0 = static_cast<float>(c0[i]) * s0 + o0;
        const float v1 = static_cast<float>(c1[i]) * s1 + o1;
        const float v2 = static_cast<float>(c2[i]) * s2 + o2;
        const float v3 = static_cast<float>(c3[i]) * s3 + o3;

        dot0 += q * v0; nv0 += v0 * v0;
        dot1 += q * v1; nv1 += v1 * v1;
        dot2 += q * v2; nv2 += v2 * v2;
        dot3 += q * v3; nv3 += v3 * v3;
    }

    if (nq <= 0.0f) {
        distances[0] = 1.0f;
        distances[1] = 1.0f;
        distances[2] = 1.0f;
        distances[3] = 1.0f;
        return;
    }

    const float sqrt_q = std::sqrt(nq);
    const float dots[4] = {dot0, dot1, dot2, dot3};
    const float nvs[4] = {nv0, nv1, nv2, nv3};

    for (size_t j = 0; j < 4; ++j) {
        if (nvs[j] <= 0.0f) {
            distances[j] = 1.0f;
            continue;
        }
        const float denom = sqrt_q * std::sqrt(nvs[j]);
        if (denom < 1e-12f) {
            distances[j] = 1.0f;
            continue;
        }
        const float sim = std::clamp(dots[j] / denom, -1.0f, 1.0f);
        distances[j] = 1.0f - sim;
    }
}

void asymmetric_l2_squared_1to4_avx2(
    const float* query,
    const uint8_t* c0, float s0, float o0,
    const uint8_t* c1, float s1, float o1,
    const uint8_t* c2, float s2, float o2,
    const uint8_t* c3, float s3, float o3,
    size_t dim,
    float* distances
) noexcept {
    const __m256 s0_vec = _mm256_set1_ps(s0);
    const __m256 o0_vec = _mm256_set1_ps(o0);
    const __m256 s1_vec = _mm256_set1_ps(s1);
    const __m256 o1_vec = _mm256_set1_ps(o1);
    const __m256 s2_vec = _mm256_set1_ps(s2);
    const __m256 o2_vec = _mm256_set1_ps(o2);
    const __m256 s3_vec = _mm256_set1_ps(s3);
    const __m256 o3_vec = _mm256_set1_ps(o3);

    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    __m256 acc2 = _mm256_setzero_ps();
    __m256 acc3 = _mm256_setzero_ps();

    size_t i = 0;
    for (; i + 16 <= dim; i += 16) {
        __m256 q_lo = _mm256_loadu_ps(query + i);
        __m256 q_hi = _mm256_loadu_ps(query + i + 8);

        __m128i r0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(c0 + i));
        __m256 v0_lo = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(r0)), s0_vec, o0_vec);
        __m256 v0_hi = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(r0, 8))), s0_vec, o0_vec);
        __m256 d0_lo = _mm256_sub_ps(q_lo, v0_lo);
        __m256 d0_hi = _mm256_sub_ps(q_hi, v0_hi);
        acc0 = _mm256_fmadd_ps(d0_lo, d0_lo, acc0);
        acc0 = _mm256_fmadd_ps(d0_hi, d0_hi, acc0);

        __m128i r1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(c1 + i));
        __m256 v1_lo = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(r1)), s1_vec, o1_vec);
        __m256 v1_hi = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(r1, 8))), s1_vec, o1_vec);
        __m256 d1_lo = _mm256_sub_ps(q_lo, v1_lo);
        __m256 d1_hi = _mm256_sub_ps(q_hi, v1_hi);
        acc1 = _mm256_fmadd_ps(d1_lo, d1_lo, acc1);
        acc1 = _mm256_fmadd_ps(d1_hi, d1_hi, acc1);

        __m128i r2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(c2 + i));
        __m256 v2_lo = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(r2)), s2_vec, o2_vec);
        __m256 v2_hi = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(r2, 8))), s2_vec, o2_vec);
        __m256 d2_lo = _mm256_sub_ps(q_lo, v2_lo);
        __m256 d2_hi = _mm256_sub_ps(q_hi, v2_hi);
        acc2 = _mm256_fmadd_ps(d2_lo, d2_lo, acc2);
        acc2 = _mm256_fmadd_ps(d2_hi, d2_hi, acc2);

        __m128i r3 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(c3 + i));
        __m256 v3_lo = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(r3)), s3_vec, o3_vec);
        __m256 v3_hi = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(r3, 8))), s3_vec, o3_vec);
        __m256 d3_lo = _mm256_sub_ps(q_lo, v3_lo);
        __m256 d3_hi = _mm256_sub_ps(q_hi, v3_hi);
        acc3 = _mm256_fmadd_ps(d3_lo, d3_lo, acc3);
        acc3 = _mm256_fmadd_ps(d3_hi, d3_hi, acc3);
    }

    for (; i + 8 <= dim; i += 8) {
        __m256 q = _mm256_loadu_ps(query + i);

        __m128i raw0 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(c0 + i));
        __m256 v0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(raw0)), s0_vec, o0_vec);
        __m256 d0 = _mm256_sub_ps(q, v0);
        acc0 = _mm256_fmadd_ps(d0, d0, acc0);

        __m128i raw1 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(c1 + i));
        __m256 v1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(raw1)), s1_vec, o1_vec);
        __m256 d1 = _mm256_sub_ps(q, v1);
        acc1 = _mm256_fmadd_ps(d1, d1, acc1);

        __m128i raw2 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(c2 + i));
        __m256 v2 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(raw2)), s2_vec, o2_vec);
        __m256 d2 = _mm256_sub_ps(q, v2);
        acc2 = _mm256_fmadd_ps(d2, d2, acc2);

        __m128i raw3 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(c3 + i));
        __m256 v3 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(raw3)), s3_vec, o3_vec);
        __m256 d3 = _mm256_sub_ps(q, v3);
        acc3 = _mm256_fmadd_ps(d3, d3, acc3);
    }

    if (const size_t rem = dim - i; rem > 0) {
        alignas(16) uint8_t t0[16] = {0}, t1[16] = {0}, t2[16] = {0}, t3[16] = {0};
        std::memcpy(t0, c0 + i, rem);
        std::memcpy(t1, c1 + i, rem);
        std::memcpy(t2, c2 + i, rem);
        std::memcpy(t3, c3 + i, rem);

        __m256i mask = get_mask_avx2(rem);
        __m256 q = _mm256_maskload_ps(query + i, mask);
        __m256 mask_ps = _mm256_castsi256_ps(mask);

        __m256 v0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(t0)))), s0_vec, o0_vec);
        __m256 d0 = _mm256_blendv_ps(_mm256_setzero_ps(), _mm256_sub_ps(q, v0), mask_ps);
        acc0 = _mm256_fmadd_ps(d0, d0, acc0);

        __m256 v1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(t1)))), s1_vec, o1_vec);
        __m256 d1 = _mm256_blendv_ps(_mm256_setzero_ps(), _mm256_sub_ps(q, v1), mask_ps);
        acc1 = _mm256_fmadd_ps(d1, d1, acc1);

        __m256 v2 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(t2)))), s2_vec, o2_vec);
        __m256 d2 = _mm256_blendv_ps(_mm256_setzero_ps(), _mm256_sub_ps(q, v2), mask_ps);
        acc2 = _mm256_fmadd_ps(d2, d2, acc2);

        __m256 v3 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(t3)))), s3_vec, o3_vec);
        __m256 d3 = _mm256_blendv_ps(_mm256_setzero_ps(), _mm256_sub_ps(q, v3), mask_ps);
        acc3 = _mm256_fmadd_ps(d3, d3, acc3);
    }

    distances[0] = hsum256(acc0);
    distances[1] = hsum256(acc1);
    distances[2] = hsum256(acc2);
    distances[3] = hsum256(acc3);
}

void asymmetric_dot_product_distance_1to4_avx2(
    const float* query,
    const uint8_t* c0, float s0, float o0,
    const uint8_t* c1, float s1, float o1,
    const uint8_t* c2, float s2, float o2,
    const uint8_t* c3, float s3, float o3,
    size_t dim,
    float* distances
) noexcept {
    const __m256 s0_vec = _mm256_set1_ps(s0);
    const __m256 o0_vec = _mm256_set1_ps(o0);
    const __m256 s1_vec = _mm256_set1_ps(s1);
    const __m256 o1_vec = _mm256_set1_ps(o1);
    const __m256 s2_vec = _mm256_set1_ps(s2);
    const __m256 o2_vec = _mm256_set1_ps(o2);
    const __m256 s3_vec = _mm256_set1_ps(s3);
    const __m256 o3_vec = _mm256_set1_ps(o3);

    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    __m256 acc2 = _mm256_setzero_ps();
    __m256 acc3 = _mm256_setzero_ps();

    size_t i = 0;
    for (; i + 16 <= dim; i += 16) {
        __m256 q_lo = _mm256_loadu_ps(query + i);
        __m256 q_hi = _mm256_loadu_ps(query + i + 8);

        __m128i r0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(c0 + i));
        __m256 v0_lo = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(r0)), s0_vec, o0_vec);
        __m256 v0_hi = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(r0, 8))), s0_vec, o0_vec);
        acc0 = _mm256_fmadd_ps(q_lo, v0_lo, acc0);
        acc0 = _mm256_fmadd_ps(q_hi, v0_hi, acc0);

        __m128i r1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(c1 + i));
        __m256 v1_lo = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(r1)), s1_vec, o1_vec);
        __m256 v1_hi = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(r1, 8))), s1_vec, o1_vec);
        acc1 = _mm256_fmadd_ps(q_lo, v1_lo, acc1);
        acc1 = _mm256_fmadd_ps(q_hi, v1_hi, acc1);

        __m128i r2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(c2 + i));
        __m256 v2_lo = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(r2)), s2_vec, o2_vec);
        __m256 v2_hi = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(r2, 8))), s2_vec, o2_vec);
        acc2 = _mm256_fmadd_ps(q_lo, v2_lo, acc2);
        acc2 = _mm256_fmadd_ps(q_hi, v2_hi, acc2);

        __m128i r3 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(c3 + i));
        __m256 v3_lo = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(r3)), s3_vec, o3_vec);
        __m256 v3_hi = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(r3, 8))), s3_vec, o3_vec);
        acc3 = _mm256_fmadd_ps(q_lo, v3_lo, acc3);
        acc3 = _mm256_fmadd_ps(q_hi, v3_hi, acc3);
    }

    for (; i + 8 <= dim; i += 8) {
        __m256 q = _mm256_loadu_ps(query + i);

        __m128i raw0 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(c0 + i));
        __m256 v0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(raw0)), s0_vec, o0_vec);
        acc0 = _mm256_fmadd_ps(q, v0, acc0);

        __m128i raw1 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(c1 + i));
        __m256 v1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(raw1)), s1_vec, o1_vec);
        acc1 = _mm256_fmadd_ps(q, v1, acc1);

        __m128i raw2 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(c2 + i));
        __m256 v2 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(raw2)), s2_vec, o2_vec);
        acc2 = _mm256_fmadd_ps(q, v2, acc2);

        __m128i raw3 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(c3 + i));
        __m256 v3 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(raw3)), s3_vec, o3_vec);
        acc3 = _mm256_fmadd_ps(q, v3, acc3);
    }

    if (const size_t rem = dim - i; rem > 0) {
        alignas(16) uint8_t t0[16] = {0}, t1[16] = {0}, t2[16] = {0}, t3[16] = {0};
        std::memcpy(t0, c0 + i, rem);
        std::memcpy(t1, c1 + i, rem);
        std::memcpy(t2, c2 + i, rem);
        std::memcpy(t3, c3 + i, rem);

        __m256i mask = get_mask_avx2(rem);
        __m256 q = _mm256_maskload_ps(query + i, mask);
        __m256 mask_ps = _mm256_castsi256_ps(mask);

        __m256 v0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(t0)))), s0_vec, o0_vec);
        acc0 = _mm256_add_ps(acc0, _mm256_blendv_ps(_mm256_setzero_ps(), _mm256_mul_ps(q, v0), mask_ps));

        __m256 v1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(t1)))), s1_vec, o1_vec);
        acc1 = _mm256_add_ps(acc1, _mm256_blendv_ps(_mm256_setzero_ps(), _mm256_mul_ps(q, v1), mask_ps));

        __m256 v2 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(t2)))), s2_vec, o2_vec);
        acc2 = _mm256_add_ps(acc2, _mm256_blendv_ps(_mm256_setzero_ps(), _mm256_mul_ps(q, v2), mask_ps));

        __m256 v3 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(t3)))), s3_vec, o3_vec);
        acc3 = _mm256_add_ps(acc3, _mm256_blendv_ps(_mm256_setzero_ps(), _mm256_mul_ps(q, v3), mask_ps));
    }

    distances[0] = -hsum256(acc0);
    distances[1] = -hsum256(acc1);
    distances[2] = -hsum256(acc2);
    distances[3] = -hsum256(acc3);
}

void asymmetric_cosine_distance_1to4_avx2(
    const float* query,
    const uint8_t* c0, float s0, float o0,
    const uint8_t* c1, float s1, float o1,
    const uint8_t* c2, float s2, float o2,
    const uint8_t* c3, float s3, float o3,
    size_t dim,
    float* distances
) noexcept {
    const __m256 s0_vec = _mm256_set1_ps(s0);
    const __m256 o0_vec = _mm256_set1_ps(o0);
    const __m256 s1_vec = _mm256_set1_ps(s1);
    const __m256 o1_vec = _mm256_set1_ps(o1);
    const __m256 s2_vec = _mm256_set1_ps(s2);
    const __m256 o2_vec = _mm256_set1_ps(o2);
    const __m256 s3_vec = _mm256_set1_ps(s3);
    const __m256 o3_vec = _mm256_set1_ps(o3);

    __m256 nq_acc = _mm256_setzero_ps();
    __m256 dot0 = _mm256_setzero_ps();
    __m256 dot1 = _mm256_setzero_ps();
    __m256 dot2 = _mm256_setzero_ps();
    __m256 dot3 = _mm256_setzero_ps();
    __m256 nv0 = _mm256_setzero_ps();
    __m256 nv1 = _mm256_setzero_ps();
    __m256 nv2 = _mm256_setzero_ps();
    __m256 nv3 = _mm256_setzero_ps();

    size_t i = 0;
    for (; i + 8 <= dim; i += 8) {
        __m256 q = _mm256_loadu_ps(query + i);
        nq_acc = _mm256_fmadd_ps(q, q, nq_acc);

        __m128i raw0 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(c0 + i));
        __m256 v0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(raw0)), s0_vec, o0_vec);
        dot0 = _mm256_fmadd_ps(q, v0, dot0);
        nv0  = _mm256_fmadd_ps(v0, v0, nv0);

        __m128i raw1 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(c1 + i));
        __m256 v1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(raw1)), s1_vec, o1_vec);
        dot1 = _mm256_fmadd_ps(q, v1, dot1);
        nv1  = _mm256_fmadd_ps(v1, v1, nv1);

        __m128i raw2 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(c2 + i));
        __m256 v2 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(raw2)), s2_vec, o2_vec);
        dot2 = _mm256_fmadd_ps(q, v2, dot2);
        nv2  = _mm256_fmadd_ps(v2, v2, nv2);

        __m128i raw3 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(c3 + i));
        __m256 v3 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(raw3)), s3_vec, o3_vec);
        dot3 = _mm256_fmadd_ps(q, v3, dot3);
        nv3  = _mm256_fmadd_ps(v3, v3, nv3);
    }

    if (const size_t rem = dim - i; rem > 0) {
        alignas(16) uint8_t t0[16] = {0}, t1[16] = {0}, t2[16] = {0}, t3[16] = {0};
        std::memcpy(t0, c0 + i, rem);
        std::memcpy(t1, c1 + i, rem);
        std::memcpy(t2, c2 + i, rem);
        std::memcpy(t3, c3 + i, rem);

        __m256i mask = get_mask_avx2(rem);
        __m256 q = _mm256_maskload_ps(query + i, mask);
        __m256 mask_ps = _mm256_castsi256_ps(mask);

        nq_acc = _mm256_add_ps(nq_acc, _mm256_blendv_ps(_mm256_setzero_ps(), _mm256_mul_ps(q, q), mask_ps));

        __m256 v0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(t0)))), s0_vec, o0_vec);
        dot0 = _mm256_add_ps(dot0, _mm256_blendv_ps(_mm256_setzero_ps(), _mm256_mul_ps(q, v0), mask_ps));
        nv0  = _mm256_add_ps(nv0,  _mm256_blendv_ps(_mm256_setzero_ps(), _mm256_mul_ps(v0, v0), mask_ps));

        __m256 v1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(t1)))), s1_vec, o1_vec);
        dot1 = _mm256_add_ps(dot1, _mm256_blendv_ps(_mm256_setzero_ps(), _mm256_mul_ps(q, v1), mask_ps));
        nv1  = _mm256_add_ps(nv1,  _mm256_blendv_ps(_mm256_setzero_ps(), _mm256_mul_ps(v1, v1), mask_ps));

        __m256 v2 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(t2)))), s2_vec, o2_vec);
        dot2 = _mm256_add_ps(dot2, _mm256_blendv_ps(_mm256_setzero_ps(), _mm256_mul_ps(q, v2), mask_ps));
        nv2  = _mm256_add_ps(nv2,  _mm256_blendv_ps(_mm256_setzero_ps(), _mm256_mul_ps(v2, v2), mask_ps));

        __m256 v3 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(t3)))), s3_vec, o3_vec);
        dot3 = _mm256_add_ps(dot3, _mm256_blendv_ps(_mm256_setzero_ps(), _mm256_mul_ps(q, v3), mask_ps));
        nv3  = _mm256_add_ps(nv3,  _mm256_blendv_ps(_mm256_setzero_ps(), _mm256_mul_ps(v3, v3), mask_ps));
    }

    const float nq = hsum256(nq_acc);
    if (nq <= 0.0f) {
        distances[0] = 1.0f;
        distances[1] = 1.0f;
        distances[2] = 1.0f;
        distances[3] = 1.0f;
        return;
    }

    const float sqrt_q = std::sqrt(nq);
    const float dots[4] = {hsum256(dot0), hsum256(dot1), hsum256(dot2), hsum256(dot3)};
    const float nvs[4] = {hsum256(nv0), hsum256(nv1), hsum256(nv2), hsum256(nv3)};

    for (size_t j = 0; j < 4; ++j) {
        if (nvs[j] <= 0.0f) {
            distances[j] = 1.0f;
            continue;
        }
        const float denom = sqrt_q * std::sqrt(nvs[j]);
        if (denom < 1e-12f) {
            distances[j] = 1.0f;
            continue;
        }
        const float sim = std::clamp(dots[j] / denom, -1.0f, 1.0f);
        distances[j] = 1.0f - sim;
    }
}

// =============================================================================
// Symmetric Distance Kernels (Quantized Vector vs Quantized Vector)
// =============================================================================

// Mathematical formula: \mathcal{D}_{L2}^2(v_a', v_b') = \sum (v_a' - v_b')^2
float symmetric_l2_squared_scalar(
    const uint8_t* code_a, float scale_a, float offset_a,
    const uint8_t* code_b, float scale_b, float offset_b,
    size_t dim
) noexcept {
    float sum0 = 0.0f, sum1 = 0.0f, sum2 = 0.0f, sum3 = 0.0f;
    size_t i = 0;
    for (; i + 4 <= dim; i += 4) {
        const float va0 = static_cast<float>(code_a[i + 0]) * scale_a + offset_a;
        const float va1 = static_cast<float>(code_a[i + 1]) * scale_a + offset_a;
        const float va2 = static_cast<float>(code_a[i + 2]) * scale_a + offset_a;
        const float va3 = static_cast<float>(code_a[i + 3]) * scale_a + offset_a;

        const float vb0 = static_cast<float>(code_b[i + 0]) * scale_b + offset_b;
        const float vb1 = static_cast<float>(code_b[i + 1]) * scale_b + offset_b;
        const float vb2 = static_cast<float>(code_b[i + 2]) * scale_b + offset_b;
        const float vb3 = static_cast<float>(code_b[i + 3]) * scale_b + offset_b;

        const float d0 = va0 - vb0;
        const float d1 = va1 - vb1;
        const float d2 = va2 - vb2;
        const float d3 = va3 - vb3;

        sum0 += d0 * d0;
        sum1 += d1 * d1;
        sum2 += d2 * d2;
        sum3 += d3 * d3;
    }

    float total = (sum0 + sum1) + (sum2 + sum3);
    for (; i < dim; ++i) {
        const float va = static_cast<float>(code_a[i]) * scale_a + offset_a;
        const float vb = static_cast<float>(code_b[i]) * scale_b + offset_b;
        const float d = va - vb;
        total += d * d;
    }
    return total;
}

float symmetric_l2_squared_avx2(
    const uint8_t* code_a, float scale_a, float offset_a,
    const uint8_t* code_b, float scale_b, float offset_b,
    size_t dim
) noexcept {
    const __m256 sa_vec = _mm256_set1_ps(scale_a);
    const __m256 oa_vec = _mm256_set1_ps(offset_a);
    const __m256 sb_vec = _mm256_set1_ps(scale_b);
    const __m256 ob_vec = _mm256_set1_ps(offset_b);

    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();

    size_t i = 0;
    for (; i + 16 <= dim; i += 16) {
        __m128i ca16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(code_a + i));
        __m128i cb16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(code_b + i));

        __m256 va0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(ca16)), sa_vec, oa_vec);
        __m256 va1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(ca16, 8))), sa_vec, oa_vec);

        __m256 vb0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(cb16)), sb_vec, ob_vec);
        __m256 vb1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(cb16, 8))), sb_vec, ob_vec);

        __m256 d0 = _mm256_sub_ps(va0, vb0);
        __m256 d1 = _mm256_sub_ps(va1, vb1);

        acc0 = _mm256_fmadd_ps(d0, d0, acc0);
        acc1 = _mm256_fmadd_ps(d1, d1, acc1);
    }

    for (; i + 8 <= dim; i += 8) {
        __m128i ca8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(code_a + i));
        __m128i cb8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(code_b + i));

        __m256 va = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(ca8)), sa_vec, oa_vec);
        __m256 vb = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(cb8)), sb_vec, ob_vec);

        __m256 d = _mm256_sub_ps(va, vb);
        acc0 = _mm256_fmadd_ps(d, d, acc0);
    }

    if (const size_t rem = dim - i; rem > 0) {
        alignas(16) uint8_t ta[16] = {0}, tb[16] = {0};
        std::memcpy(ta, code_a + i, rem);
        std::memcpy(tb, code_b + i, rem);

        __m256 va = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(ta)))), sa_vec, oa_vec);
        __m256 vb = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(tb)))), sb_vec, ob_vec);

        __m256i mask = get_mask_avx2(rem);
        __m256 mask_ps = _mm256_castsi256_ps(mask);
        __m256 d = _mm256_blendv_ps(_mm256_setzero_ps(), _mm256_sub_ps(va, vb), mask_ps);
        acc0 = _mm256_fmadd_ps(d, d, acc0);
    }

    acc0 = _mm256_add_ps(acc0, acc1);
    return hsum256(acc0);
}

// Mathematical formula: \langle v_a', v_b' \rangle = \sum v_a' * v_b'
float symmetric_dot_product_scalar(
    const uint8_t* code_a, float scale_a, float offset_a,
    const uint8_t* code_b, float scale_b, float offset_b,
    size_t dim
) noexcept {
    float sum0 = 0.0f, sum1 = 0.0f, sum2 = 0.0f, sum3 = 0.0f;
    size_t i = 0;
    for (; i + 4 <= dim; i += 4) {
        const float va0 = static_cast<float>(code_a[i + 0]) * scale_a + offset_a;
        const float va1 = static_cast<float>(code_a[i + 1]) * scale_a + offset_a;
        const float va2 = static_cast<float>(code_a[i + 2]) * scale_a + offset_a;
        const float va3 = static_cast<float>(code_a[i + 3]) * scale_a + offset_a;

        const float vb0 = static_cast<float>(code_b[i + 0]) * scale_b + offset_b;
        const float vb1 = static_cast<float>(code_b[i + 1]) * scale_b + offset_b;
        const float vb2 = static_cast<float>(code_b[i + 2]) * scale_b + offset_b;
        const float vb3 = static_cast<float>(code_b[i + 3]) * scale_b + offset_b;

        sum0 += va0 * vb0;
        sum1 += va1 * vb1;
        sum2 += va2 * vb2;
        sum3 += va3 * vb3;
    }

    float total = (sum0 + sum1) + (sum2 + sum3);
    for (; i < dim; ++i) {
        const float va = static_cast<float>(code_a[i]) * scale_a + offset_a;
        const float vb = static_cast<float>(code_b[i]) * scale_b + offset_b;
        total += va * vb;
    }
    return total;
}

float symmetric_dot_product_distance_scalar(
    const uint8_t* code_a, float scale_a, float offset_a,
    const uint8_t* code_b, float scale_b, float offset_b,
    size_t dim
) noexcept {
    return -symmetric_dot_product_scalar(code_a, scale_a, offset_a, code_b, scale_b, offset_b, dim);
}

float symmetric_dot_product_avx2(
    const uint8_t* code_a, float scale_a, float offset_a,
    const uint8_t* code_b, float scale_b, float offset_b,
    size_t dim
) noexcept {
    const __m256 sa_vec = _mm256_set1_ps(scale_a);
    const __m256 oa_vec = _mm256_set1_ps(offset_a);
    const __m256 sb_vec = _mm256_set1_ps(scale_b);
    const __m256 ob_vec = _mm256_set1_ps(offset_b);

    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();

    size_t i = 0;
    for (; i + 16 <= dim; i += 16) {
        __m128i ca16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(code_a + i));
        __m128i cb16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(code_b + i));

        __m256 va0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(ca16)), sa_vec, oa_vec);
        __m256 va1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(ca16, 8))), sa_vec, oa_vec);

        __m256 vb0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(cb16)), sb_vec, ob_vec);
        __m256 vb1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(cb16, 8))), sb_vec, ob_vec);

        acc0 = _mm256_fmadd_ps(va0, vb0, acc0);
        acc1 = _mm256_fmadd_ps(va1, vb1, acc1);
    }

    for (; i + 8 <= dim; i += 8) {
        __m128i ca8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(code_a + i));
        __m128i cb8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(code_b + i));

        __m256 va = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(ca8)), sa_vec, oa_vec);
        __m256 vb = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(cb8)), sb_vec, ob_vec);

        acc0 = _mm256_fmadd_ps(va, vb, acc0);
    }

    if (const size_t rem = dim - i; rem > 0) {
        alignas(16) uint8_t ta[16] = {0}, tb[16] = {0};
        std::memcpy(ta, code_a + i, rem);
        std::memcpy(tb, code_b + i, rem);

        __m256 va = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(ta)))), sa_vec, oa_vec);
        __m256 vb = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(tb)))), sb_vec, ob_vec);

        __m256i mask = get_mask_avx2(rem);
        __m256 mask_ps = _mm256_castsi256_ps(mask);
        __m256 prod = _mm256_blendv_ps(_mm256_setzero_ps(), _mm256_mul_ps(va, vb), mask_ps);
        acc0 = _mm256_add_ps(acc0, prod);
    }

    acc0 = _mm256_add_ps(acc0, acc1);
    return hsum256(acc0);
}

float symmetric_dot_product_distance_avx2(
    const uint8_t* code_a, float scale_a, float offset_a,
    const uint8_t* code_b, float scale_b, float offset_b,
    size_t dim
) noexcept {
    return -symmetric_dot_product_avx2(code_a, scale_a, offset_a, code_b, scale_b, offset_b, dim);
}

float symmetric_cosine_distance_scalar(
    const uint8_t* code_a, float scale_a, float offset_a,
    const uint8_t* code_b, float scale_b, float offset_b,
    size_t dim
) noexcept {
    float dot = 0.0f, na = 0.0f, nb = 0.0f;
    for (size_t i = 0; i < dim; ++i) {
        const float va = static_cast<float>(code_a[i]) * scale_a + offset_a;
        const float vb = static_cast<float>(code_b[i]) * scale_b + offset_b;
        dot += va * vb;
        na += va * va;
        nb += vb * vb;
    }

    if (na <= 0.0f || nb <= 0.0f) {
        return 1.0f;
    }

    const float denom = std::sqrt(na) * std::sqrt(nb);
    if (denom < 1e-12f) {
        return 1.0f;
    }

    const float sim = std::clamp(dot / denom, -1.0f, 1.0f);
    return 1.0f - sim;
}

float symmetric_cosine_distance_avx2(
    const uint8_t* code_a, float scale_a, float offset_a,
    const uint8_t* code_b, float scale_b, float offset_b,
    size_t dim
) noexcept {
    const __m256 sa_vec = _mm256_set1_ps(scale_a);
    const __m256 oa_vec = _mm256_set1_ps(offset_a);
    const __m256 sb_vec = _mm256_set1_ps(scale_b);
    const __m256 ob_vec = _mm256_set1_ps(offset_b);

    __m256 dot0 = _mm256_setzero_ps();
    __m256 dot1 = _mm256_setzero_ps();
    __m256 na0 = _mm256_setzero_ps();
    __m256 na1 = _mm256_setzero_ps();
    __m256 nb0 = _mm256_setzero_ps();
    __m256 nb1 = _mm256_setzero_ps();

    size_t i = 0;
    for (; i + 16 <= dim; i += 16) {
        __m128i ca16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(code_a + i));
        __m128i cb16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(code_b + i));

        __m256 va0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(ca16)), sa_vec, oa_vec);
        __m256 va1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(ca16, 8))), sa_vec, oa_vec);

        __m256 vb0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(cb16)), sb_vec, ob_vec);
        __m256 vb1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(cb16, 8))), sb_vec, ob_vec);

        dot0 = _mm256_fmadd_ps(va0, vb0, dot0);
        dot1 = _mm256_fmadd_ps(va1, vb1, dot1);

        na0 = _mm256_fmadd_ps(va0, va0, na0);
        na1 = _mm256_fmadd_ps(va1, va1, na1);

        nb0 = _mm256_fmadd_ps(vb0, vb0, nb0);
        nb1 = _mm256_fmadd_ps(vb1, vb1, nb1);
    }

    for (; i + 8 <= dim; i += 8) {
        __m128i ca8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(code_a + i));
        __m128i cb8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(code_b + i));

        __m256 va = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(ca8)), sa_vec, oa_vec);
        __m256 vb = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(cb8)), sb_vec, ob_vec);

        dot0 = _mm256_fmadd_ps(va, vb, dot0);
        na0 = _mm256_fmadd_ps(va, va, na0);
        nb0 = _mm256_fmadd_ps(vb, vb, nb0);
    }

    if (const size_t rem = dim - i; rem > 0) {
        alignas(16) uint8_t ta[16] = {0}, tb[16] = {0};
        std::memcpy(ta, code_a + i, rem);
        std::memcpy(tb, code_b + i, rem);

        __m256 va = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(ta)))), sa_vec, oa_vec);
        __m256 vb = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(tb)))), sb_vec, ob_vec);

        __m256i mask = get_mask_avx2(rem);
        __m256 mask_ps = _mm256_castsi256_ps(mask);

        dot0 = _mm256_add_ps(dot0, _mm256_blendv_ps(_mm256_setzero_ps(), _mm256_mul_ps(va, vb), mask_ps));
        na0 = _mm256_add_ps(na0, _mm256_blendv_ps(_mm256_setzero_ps(), _mm256_mul_ps(va, va), mask_ps));
        nb0 = _mm256_add_ps(nb0, _mm256_blendv_ps(_mm256_setzero_ps(), _mm256_mul_ps(vb, vb), mask_ps));
    }

    dot0 = _mm256_add_ps(dot0, dot1);
    na0 = _mm256_add_ps(na0, na1);
    nb0 = _mm256_add_ps(nb0, nb1);

    const float dot = hsum256(dot0);
    const float na = hsum256(na0);
    const float nb = hsum256(nb0);

    if (na <= 0.0f || nb <= 0.0f) {
        return 1.0f;
    }

    const float denom = std::sqrt(na) * std::sqrt(nb);
    if (denom < 1e-12f) {
        return 1.0f;
    }

    const float sim = std::clamp(dot / denom, -1.0f, 1.0f);
    return 1.0f - sim;
}

#else

// Non-x86 fallback kernels forwarding directly to reference scalar kernels
void quantize_vector_avx2(
    const float* src,
    uint8_t* dst,
    size_t dim,
    float& out_scale,
    float& out_offset
) noexcept {
    quantize_vector_scalar(src, dst, dim, out_scale, out_offset);
}

void dequantize_vector_avx2(
    const uint8_t* code,
    float scale,
    float offset,
    size_t dim,
    float* out_vec
) noexcept {
    dequantize_vector_scalar(code, scale, offset, dim, out_vec);
}

float asymmetric_l2_squared_avx2(
    const float* query,
    const uint8_t* code,
    float scale,
    float offset,
    size_t dim
) noexcept {
    return asymmetric_l2_squared_scalar(query, code, scale, offset, dim);
}

float asymmetric_dot_product_avx2(
    const float* query,
    const uint8_t* code,
    float scale,
    float offset,
    size_t dim
) noexcept {
    return asymmetric_dot_product_scalar(query, code, scale, offset, dim);
}

float asymmetric_dot_product_distance_avx2(
    const float* query,
    const uint8_t* code,
    float scale,
    float offset,
    size_t dim
) noexcept {
    return asymmetric_dot_product_distance_scalar(query, code, scale, offset, dim);
}

float asymmetric_cosine_distance_avx2(
    const float* query,
    const uint8_t* code,
    float scale,
    float offset,
    size_t dim
) noexcept {
    return asymmetric_cosine_distance_scalar(query, code, scale, offset, dim);
}

void asymmetric_l2_squared_1to4_avx2(
    const float* query,
    const uint8_t* c0, float s0, float o0,
    const uint8_t* c1, float s1, float o1,
    const uint8_t* c2, float s2, float o2,
    const uint8_t* c3, float s3, float o3,
    size_t dim,
    float* distances
) noexcept {
    asymmetric_l2_squared_1to4_scalar(query, c0, s0, o0, c1, s1, o1, c2, s2, o2, c3, s3, o3, dim, distances);
}

void asymmetric_dot_product_distance_1to4_avx2(
    const float* query,
    const uint8_t* c0, float s0, float o0,
    const uint8_t* c1, float s1, float o1,
    const uint8_t* c2, float s2, float o2,
    const uint8_t* c3, float s3, float o3,
    size_t dim,
    float* distances
) noexcept {
    asymmetric_dot_product_distance_1to4_scalar(query, c0, s0, o0, c1, s1, o1, c2, s2, o2, c3, s3, o3, dim, distances);
}

void asymmetric_cosine_distance_1to4_avx2(
    const float* query,
    const uint8_t* c0, float s0, float o0,
    const uint8_t* c1, float s1, float o1,
    const uint8_t* c2, float s2, float o2,
    const uint8_t* c3, float s3, float o3,
    size_t dim,
    float* distances
) noexcept {
    asymmetric_cosine_distance_1to4_scalar(query, c0, s0, o0, c1, s1, o1, c2, s2, o2, c3, s3, o3, dim, distances);
}

float symmetric_l2_squared_avx2(
    const uint8_t* code_a, float scale_a, float offset_a,
    const uint8_t* code_b, float scale_b, float offset_b,
    size_t dim
) noexcept {
    return symmetric_l2_squared_scalar(code_a, scale_a, offset_a, code_b, scale_b, offset_b, dim);
}

float symmetric_dot_product_avx2(
    const uint8_t* code_a, float scale_a, float offset_a,
    const uint8_t* code_b, float scale_b, float offset_b,
    size_t dim
) noexcept {
    return symmetric_dot_product_scalar(code_a, scale_a, offset_a, code_b, scale_b, offset_b, dim);
}

float symmetric_dot_product_distance_avx2(
    const uint8_t* code_a, float scale_a, float offset_a,
    const uint8_t* code_b, float scale_b, float offset_b,
    size_t dim
) noexcept {
    return symmetric_dot_product_distance_scalar(code_a, scale_a, offset_a, code_b, scale_b, offset_b, dim);
}

float symmetric_cosine_distance_avx2(
    const uint8_t* code_a, float scale_a, float offset_a,
    const uint8_t* code_b, float scale_b, float offset_b,
    size_t dim
) noexcept {
    return symmetric_cosine_distance_scalar(code_a, scale_a, offset_a, code_b, scale_b, offset_b, dim);
}

#endif

// =============================================================================
// Dynamic Kernel Dispatch Resolvers
// =============================================================================

AsymmetricDistanceKernel resolve_asymmetric_distance_kernel(
    MetricType metric,
    SimdLevel simd
) noexcept {
    if (simd == SimdLevel::Auto) {
        simd = detect_supported_simd();
    }

    if (simd == SimdLevel::AVX2 || simd == SimdLevel::AVX512) {
        switch (metric) {
            case MetricType::L2:
                return &asymmetric_l2_squared_avx2;
            case MetricType::Cosine:
                return &asymmetric_cosine_distance_avx2;
            case MetricType::DotProduct:
                return &asymmetric_dot_product_distance_avx2;
        }
    }

    switch (metric) {
        case MetricType::L2:
            return &asymmetric_l2_squared_scalar;
        case MetricType::Cosine:
            return &asymmetric_cosine_distance_scalar;
        case MetricType::DotProduct:
            return &asymmetric_dot_product_distance_scalar;
    }

    return &asymmetric_l2_squared_scalar;
}

SymmetricDistanceKernel resolve_symmetric_distance_kernel(
    MetricType metric,
    SimdLevel simd
) noexcept {
    if (simd == SimdLevel::Auto) {
        simd = detect_supported_simd();
    }

    if (simd == SimdLevel::AVX2 || simd == SimdLevel::AVX512) {
        switch (metric) {
            case MetricType::L2:
                return &symmetric_l2_squared_avx2;
            case MetricType::Cosine:
                return &symmetric_cosine_distance_avx2;
            case MetricType::DotProduct:
                return &symmetric_dot_product_distance_avx2;
        }
    }

    switch (metric) {
        case MetricType::L2:
            return &symmetric_l2_squared_scalar;
        case MetricType::Cosine:
            return &symmetric_cosine_distance_scalar;
        case MetricType::DotProduct:
            return &symmetric_dot_product_distance_scalar;
    }

    return &symmetric_l2_squared_scalar;
}

Batch4AsymmetricDistanceKernel resolve_batch4_asymmetric_distance_kernel(
    MetricType metric,
    SimdLevel simd
) noexcept {
    if (simd == SimdLevel::Auto) {
        simd = detect_supported_simd();
    }

    if (simd == SimdLevel::AVX2 || simd == SimdLevel::AVX512) {
        switch (metric) {
            case MetricType::L2:
                return &asymmetric_l2_squared_1to4_avx2;
            case MetricType::Cosine:
                return &asymmetric_cosine_distance_1to4_avx2;
            case MetricType::DotProduct:
                return &asymmetric_dot_product_distance_1to4_avx2;
        }
    }

    switch (metric) {
        case MetricType::L2:
            return &asymmetric_l2_squared_1to4_scalar;
        case MetricType::Cosine:
            return &asymmetric_cosine_distance_1to4_scalar;
        case MetricType::DotProduct:
            return &asymmetric_dot_product_distance_1to4_scalar;
    }

    return &asymmetric_l2_squared_1to4_scalar;
}

// =============================================================================
// High-Level User-Facing Functions with Strict Input Validation
// =============================================================================

QuantizedVector quantize_vector(
    std::span<const float> vector,
    SimdLevel simd
) {
    if (vector.empty()) {
        throw std::invalid_argument("Vector dimension must be strictly positive");
    }
    if (vector.data() == nullptr) {
        throw std::invalid_argument("Vector data pointer must not be null");
    }
    for (float val : vector) {
        if (std::isnan(val) || std::isinf(val)) {
            throw std::invalid_argument("Vector contains NaN or Infinity values");
        }
    }

    const size_t dim = vector.size();
    const size_t padded_dim = compute_padded_code_dimension(dim);
    QuantizedVector qv;
    qv.dimension = dim;
    qv.codes.resize(padded_dim, 0);

    if (simd == SimdLevel::Auto) {
        simd = detect_supported_simd();
    }

    if (simd == SimdLevel::AVX2 || simd == SimdLevel::AVX512) {
        quantize_vector_avx2(vector.data(), qv.codes.data(), dim, qv.scale, qv.offset);
    } else {
        quantize_vector_scalar(vector.data(), qv.codes.data(), dim, qv.scale, qv.offset);
    }

    return qv;
}

void quantize_vector(
    std::span<const float> src,
    std::span<uint8_t> dst_codes,
    float& out_scale,
    float& out_offset,
    SimdLevel simd
) {
    if (src.empty()) {
        throw std::invalid_argument("Vector dimension must be strictly positive");
    }
    if (src.data() == nullptr || dst_codes.data() == nullptr) {
        throw std::invalid_argument("Vector data pointers must not be null");
    }
    if (dst_codes.size() < src.size()) {
        throw std::invalid_argument("Destination codes buffer is smaller than source vector dimension");
    }
    for (float val : src) {
        if (std::isnan(val) || std::isinf(val)) {
            throw std::invalid_argument("Vector contains NaN or Infinity values");
        }
    }

    if (simd == SimdLevel::Auto) {
        simd = detect_supported_simd();
    }

    if (simd == SimdLevel::AVX2 || simd == SimdLevel::AVX512) {
        quantize_vector_avx2(src.data(), dst_codes.data(), src.size(), out_scale, out_offset);
    } else {
        quantize_vector_scalar(src.data(), dst_codes.data(), src.size(), out_scale, out_offset);
    }
}

void dequantize_vector(
    QuantizedVectorView quantized,
    std::span<float> dst,
    SimdLevel simd
) {
    if (quantized.empty()) {
        throw std::invalid_argument("Quantized vector dimension must be strictly positive");
    }
    if (quantized.data() == nullptr || dst.data() == nullptr) {
        throw std::invalid_argument("Data pointer must not be null");
    }
    if (dst.size() < quantized.dimension()) {
        throw std::invalid_argument("Destination buffer is smaller than quantized vector dimension");
    }
    if (std::isnan(quantized.scale) || std::isinf(quantized.scale) || quantized.scale < 0.0f ||
        std::isnan(quantized.offset) || std::isinf(quantized.offset)) {
        throw std::invalid_argument("Quantized vector scale or offset is invalid, negative, NaN or Infinity");
    }

    if (simd == SimdLevel::Auto) {
        simd = detect_supported_simd();
    }

    if (simd == SimdLevel::AVX2 || simd == SimdLevel::AVX512) {
        dequantize_vector_avx2(quantized.data(), quantized.scale, quantized.offset, quantized.dimension(), dst.data());
    } else {
        dequantize_vector_scalar(quantized.data(), quantized.scale, quantized.offset, quantized.dimension(), dst.data());
    }
}

std::vector<float, AlignedAllocator<float, 64>> dequantize_vector(
    QuantizedVectorView quantized,
    SimdLevel simd
) {
    if (quantized.empty()) {
        throw std::invalid_argument("Quantized vector dimension must be strictly positive");
    }
    if (quantized.data() == nullptr) {
        throw std::invalid_argument("Quantized vector data pointer must not be null");
    }
    if (std::isnan(quantized.scale) || std::isinf(quantized.scale) || quantized.scale < 0.0f ||
        std::isnan(quantized.offset) || std::isinf(quantized.offset)) {
        throw std::invalid_argument("Quantized vector scale or offset is invalid, negative, NaN or Infinity");
    }

    const size_t dim = quantized.dimension();
    const size_t padded_dim = compute_padded_dimension(dim);
    std::vector<float, AlignedAllocator<float, 64>> out;
    out.reserve(padded_dim);
    out.resize(dim, 0.0f);

    dequantize_vector(quantized, std::span<float>(out.data(), dim), simd);
    return out;
}

float compute_asymmetric_distance(
    std::span<const float> query,
    QuantizedVectorView quantized,
    MetricType metric,
    SimdLevel simd
) {
    if (query.empty()) {
        throw std::invalid_argument("Query vector dimension must be strictly positive");
    }
    if (query.size() != quantized.dimension()) {
        throw std::invalid_argument("Query dimension does not match quantized vector dimension");
    }
    if (query.data() == nullptr || quantized.data() == nullptr) {
        throw std::invalid_argument("Vector data pointers must not be null");
    }
    if (std::isnan(quantized.scale) || std::isinf(quantized.scale) || quantized.scale < 0.0f ||
        std::isnan(quantized.offset) || std::isinf(quantized.offset)) {
        throw std::invalid_argument("Quantized vector scale or offset is invalid, negative, NaN or Infinity");
    }
    for (float val : query) {
        if (std::isnan(val) || std::isinf(val)) {
            throw std::invalid_argument("Query vector contains NaN or Infinity values");
        }
    }

    const auto kernel = resolve_asymmetric_distance_kernel(metric, simd);
    return kernel(query.data(), quantized.data(), quantized.scale, quantized.offset, query.size());
}

float compute_symmetric_distance(
    QuantizedVectorView a,
    QuantizedVectorView b,
    MetricType metric,
    SimdLevel simd
) {
    if (a.empty()) {
        throw std::invalid_argument("Quantized vector dimension must be strictly positive");
    }
    if (a.dimension() != b.dimension()) {
        throw std::invalid_argument("Quantized vector dimensions do not match");
    }
    if (a.data() == nullptr || b.data() == nullptr) {
        throw std::invalid_argument("Quantized vector data pointers must not be null");
    }
    if (std::isnan(a.scale) || std::isinf(a.scale) || a.scale < 0.0f ||
        std::isnan(a.offset) || std::isinf(a.offset) ||
        std::isnan(b.scale) || std::isinf(b.scale) || b.scale < 0.0f ||
        std::isnan(b.offset) || std::isinf(b.offset)) {
        throw std::invalid_argument("Quantized vector scale or offset is invalid, negative, NaN or Infinity");
    }

    const auto kernel = resolve_symmetric_distance_kernel(metric, simd);
    return kernel(a.data(), a.scale, a.offset, b.data(), b.scale, b.offset, a.dimension());
}

void compute_asymmetric_distance_1to4(
    std::span<const float> query,
    QuantizedVectorView b0,
    QuantizedVectorView b1,
    QuantizedVectorView b2,
    QuantizedVectorView b3,
    float* distances,
    MetricType metric,
    SimdLevel simd
) {
    if (distances == nullptr) {
        throw std::invalid_argument("Output distances buffer must not be null");
    }
    if (query.empty()) {
        throw std::invalid_argument("Query vector dimension must be strictly positive");
    }
    const size_t dim = query.size();
    if (b0.dimension() != dim || b1.dimension() != dim || b2.dimension() != dim || b3.dimension() != dim) {
        throw std::invalid_argument("Vector dimensions do not match query for 1-to-4 distance computation");
    }
    if (query.data() == nullptr || b0.data() == nullptr || b1.data() == nullptr || b2.data() == nullptr || b3.data() == nullptr) {
        throw std::invalid_argument("Vector data pointer must not be null");
    }
    if (std::isnan(b0.scale) || std::isinf(b0.scale) || b0.scale < 0.0f || std::isnan(b0.offset) || std::isinf(b0.offset) ||
        std::isnan(b1.scale) || std::isinf(b1.scale) || b1.scale < 0.0f || std::isnan(b1.offset) || std::isinf(b1.offset) ||
        std::isnan(b2.scale) || std::isinf(b2.scale) || b2.scale < 0.0f || std::isnan(b2.offset) || std::isinf(b2.offset) ||
        std::isnan(b3.scale) || std::isinf(b3.scale) || b3.scale < 0.0f || std::isnan(b3.offset) || std::isinf(b3.offset)) {
        throw std::invalid_argument("One or more candidate vectors have invalid, negative, NaN or Infinity scale or offset");
    }
    for (float val : query) {
        if (std::isnan(val) || std::isinf(val)) {
            throw std::invalid_argument("Query vector contains NaN or Infinity values");
        }
    }

    const auto kernel = resolve_batch4_asymmetric_distance_kernel(metric, simd);
    kernel(
        query.data(),
        b0.data(), b0.scale, b0.offset,
        b1.data(), b1.scale, b1.offset,
        b2.data(), b2.scale, b2.offset,
        b3.data(), b3.scale, b3.offset,
        dim,
        distances
    );
}

} // namespace hnsw
