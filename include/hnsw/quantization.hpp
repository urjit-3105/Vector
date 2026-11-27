#pragma once

#include "hnsw/common.hpp"
#include "hnsw/distance.hpp"

#include <span>
#include <vector>
#include <cstdint>
#include <cstddef>

namespace hnsw {

// Pads quantized code dimension to a multiple of 64 bytes for cache line alignment
constexpr size_t compute_padded_code_dimension(size_t dim) noexcept {
    return (dim + 63) & ~size_t(63);
}

// Non-owning read-only view of a scalar-quantized vector
struct QuantizedVectorView {
    std::span<const uint8_t> codes{};
    float scale{1.0f};
    float offset{0.0f};

    [[nodiscard]] constexpr size_t dimension() const noexcept { return codes.size(); }
    [[nodiscard]] constexpr const uint8_t* data() const noexcept { return codes.data(); }
    [[nodiscard]] constexpr bool empty() const noexcept { return codes.empty(); }
};

// Owning 64-byte aligned scalar-quantized vector
struct QuantizedVector {
    std::vector<uint8_t, AlignedAllocator<uint8_t, 64>> codes;
    float scale{1.0f};
    float offset{0.0f};
    size_t dimension{0};

    [[nodiscard]] QuantizedVectorView view() const noexcept {
        return {std::span<const uint8_t>(codes.data(), dimension), scale, offset};
    }
};

// =============================================================================
// Prefetch Helpers for Quantized Vectors
// =============================================================================

// Prefetches all 64-byte cache lines of a quantized vector into CPU cache
inline void prefetch_quantized_vector(const void* ptr, size_t code_bytes, PrefetchHint hint = PrefetchHint::T0) noexcept {
    if (!ptr || code_bytes == 0) return;
    const char* cptr = reinterpret_cast<const char*>(ptr);
    for (size_t offset = 0; offset < code_bytes; offset += 64) {
        prefetch_line(cptr + offset, hint);
    }
}

// Prefetches all 64-byte cache lines of 4 candidate quantized vectors for batch evaluation
inline void prefetch_quantized_batch_4(
    const void* b0,
    const void* b1,
    const void* b2,
    const void* b3,
    size_t code_bytes,
    PrefetchHint hint = PrefetchHint::T0
) noexcept {
    if (code_bytes == 0) return;
    const char* p0 = reinterpret_cast<const char*>(b0);
    const char* p1 = reinterpret_cast<const char*>(b1);
    const char* p2 = reinterpret_cast<const char*>(b2);
    const char* p3 = reinterpret_cast<const char*>(b3);
    for (size_t offset = 0; offset < code_bytes; offset += 64) {
        if (p0) prefetch_line(p0 + offset, hint);
        if (p1) prefetch_line(p1 + offset, hint);
        if (p2) prefetch_line(p2 + offset, hint);
        if (p3) prefetch_line(p3 + offset, hint);
    }
}

// =============================================================================
// Function Pointer Types
// =============================================================================

// Asymmetric distance kernel: FP32 query vs SQ8 quantized vector
using AsymmetricDistanceKernel = float (*)(
    const float* query,
    const uint8_t* code,
    float scale,
    float offset,
    size_t dim
) noexcept;

// Symmetric distance kernel: SQ8 vector vs SQ8 vector
using SymmetricDistanceKernel = float (*)(
    const uint8_t* code_a, float scale_a, float offset_a,
    const uint8_t* code_b, float scale_b, float offset_b,
    size_t dim
) noexcept;

// 1-to-4 batch asymmetric distance kernel: 1 FP32 query vs 4 SQ8 candidate vectors
using Batch4AsymmetricDistanceKernel = void (*)(
    const float* query,
    const uint8_t* c0, float s0, float o0,
    const uint8_t* c1, float s1, float o1,
    const uint8_t* c2, float s2, float o2,
    const uint8_t* c3, float s3, float o3,
    size_t dim,
    float* distances
) noexcept;

// =============================================================================
// Quantization and Dequantization Kernels
// =============================================================================

void quantize_vector_scalar(
    const float* src,
    uint8_t* dst,
    size_t dim,
    float& out_scale,
    float& out_offset
) noexcept;

void quantize_vector_avx2(
    const float* src,
    uint8_t* dst,
    size_t dim,
    float& out_scale,
    float& out_offset
) noexcept;

void dequantize_vector_scalar(
    const uint8_t* code,
    float scale,
    float offset,
    size_t dim,
    float* out_vec
) noexcept;

void dequantize_vector_avx2(
    const uint8_t* code,
    float scale,
    float offset,
    size_t dim,
    float* out_vec
) noexcept;

// =============================================================================
// Asymmetric Distance Kernels (FP32 Query vs Quantized Vector)
// =============================================================================

// Scalar Kernels (1-to-1)
float asymmetric_l2_squared_scalar(
    const float* query,
    const uint8_t* code,
    float scale,
    float offset,
    size_t dim
) noexcept;

float asymmetric_dot_product_scalar(
    const float* query,
    const uint8_t* code,
    float scale,
    float offset,
    size_t dim
) noexcept;

float asymmetric_dot_product_distance_scalar(
    const float* query,
    const uint8_t* code,
    float scale,
    float offset,
    size_t dim
) noexcept;

float asymmetric_cosine_distance_scalar(
    const float* query,
    const uint8_t* code,
    float scale,
    float offset,
    size_t dim
) noexcept;

// AVX2 Kernels (1-to-1)
float asymmetric_l2_squared_avx2(
    const float* query,
    const uint8_t* code,
    float scale,
    float offset,
    size_t dim
) noexcept;

float asymmetric_dot_product_avx2(
    const float* query,
    const uint8_t* code,
    float scale,
    float offset,
    size_t dim
) noexcept;

float asymmetric_dot_product_distance_avx2(
    const float* query,
    const uint8_t* code,
    float scale,
    float offset,
    size_t dim
) noexcept;

float asymmetric_cosine_distance_avx2(
    const float* query,
    const uint8_t* code,
    float scale,
    float offset,
    size_t dim
) noexcept;

// Scalar 1-to-4 Batch Kernels
void asymmetric_l2_squared_1to4_scalar(
    const float* query,
    const uint8_t* c0, float s0, float o0,
    const uint8_t* c1, float s1, float o1,
    const uint8_t* c2, float s2, float o2,
    const uint8_t* c3, float s3, float o3,
    size_t dim,
    float* distances
) noexcept;

void asymmetric_dot_product_distance_1to4_scalar(
    const float* query,
    const uint8_t* c0, float s0, float o0,
    const uint8_t* c1, float s1, float o1,
    const uint8_t* c2, float s2, float o2,
    const uint8_t* c3, float s3, float o3,
    size_t dim,
    float* distances
) noexcept;

void asymmetric_cosine_distance_1to4_scalar(
    const float* query,
    const uint8_t* c0, float s0, float o0,
    const uint8_t* c1, float s1, float o1,
    const uint8_t* c2, float s2, float o2,
    const uint8_t* c3, float s3, float o3,
    size_t dim,
    float* distances
) noexcept;

// AVX2 1-to-4 Batch Kernels
void asymmetric_l2_squared_1to4_avx2(
    const float* query,
    const uint8_t* c0, float s0, float o0,
    const uint8_t* c1, float s1, float o1,
    const uint8_t* c2, float s2, float o2,
    const uint8_t* c3, float s3, float o3,
    size_t dim,
    float* distances
) noexcept;

void asymmetric_dot_product_distance_1to4_avx2(
    const float* query,
    const uint8_t* c0, float s0, float o0,
    const uint8_t* c1, float s1, float o1,
    const uint8_t* c2, float s2, float o2,
    const uint8_t* c3, float s3, float o3,
    size_t dim,
    float* distances
) noexcept;

void asymmetric_cosine_distance_1to4_avx2(
    const float* query,
    const uint8_t* c0, float s0, float o0,
    const uint8_t* c1, float s1, float o1,
    const uint8_t* c2, float s2, float o2,
    const uint8_t* c3, float s3, float o3,
    size_t dim,
    float* distances
) noexcept;

// =============================================================================
// Symmetric Distance Kernels (Quantized Vector vs Quantized Vector)
// =============================================================================

// Scalar Kernels (1-to-1)
float symmetric_l2_squared_scalar(
    const uint8_t* code_a, float scale_a, float offset_a,
    const uint8_t* code_b, float scale_b, float offset_b,
    size_t dim
) noexcept;

float symmetric_dot_product_scalar(
    const uint8_t* code_a, float scale_a, float offset_a,
    const uint8_t* code_b, float scale_b, float offset_b,
    size_t dim
) noexcept;

float symmetric_dot_product_distance_scalar(
    const uint8_t* code_a, float scale_a, float offset_a,
    const uint8_t* code_b, float scale_b, float offset_b,
    size_t dim
) noexcept;

float symmetric_cosine_distance_scalar(
    const uint8_t* code_a, float scale_a, float offset_a,
    const uint8_t* code_b, float scale_b, float offset_b,
    size_t dim
) noexcept;

// AVX2 Kernels (1-to-1)
float symmetric_l2_squared_avx2(
    const uint8_t* code_a, float scale_a, float offset_a,
    const uint8_t* code_b, float scale_b, float offset_b,
    size_t dim
) noexcept;

float symmetric_dot_product_avx2(
    const uint8_t* code_a, float scale_a, float offset_a,
    const uint8_t* code_b, float scale_b, float offset_b,
    size_t dim
) noexcept;

float symmetric_dot_product_distance_avx2(
    const uint8_t* code_a, float scale_a, float offset_a,
    const uint8_t* code_b, float scale_b, float offset_b,
    size_t dim
) noexcept;

float symmetric_cosine_distance_avx2(
    const uint8_t* code_a, float scale_a, float offset_a,
    const uint8_t* code_b, float scale_b, float offset_b,
    size_t dim
) noexcept;

// =============================================================================
// Dynamic Kernel Dispatch Resolvers
// =============================================================================

AsymmetricDistanceKernel resolve_asymmetric_distance_kernel(
    MetricType metric,
    SimdLevel simd = SimdLevel::Auto
) noexcept;

SymmetricDistanceKernel resolve_symmetric_distance_kernel(
    MetricType metric,
    SimdLevel simd = SimdLevel::Auto
) noexcept;

Batch4AsymmetricDistanceKernel resolve_batch4_asymmetric_distance_kernel(
    MetricType metric,
    SimdLevel simd = SimdLevel::Auto
) noexcept;

// =============================================================================
// High-Level User-Facing Functions with Strict Input Validation
// =============================================================================

QuantizedVector quantize_vector(
    std::span<const float> vector,
    SimdLevel simd = SimdLevel::Auto
);

void quantize_vector(
    std::span<const float> src,
    std::span<uint8_t> dst_codes,
    float& out_scale,
    float& out_offset,
    SimdLevel simd = SimdLevel::Auto
);

void dequantize_vector(
    QuantizedVectorView quantized,
    std::span<float> dst,
    SimdLevel simd = SimdLevel::Auto
);

std::vector<float, AlignedAllocator<float, 64>> dequantize_vector(
    QuantizedVectorView quantized,
    SimdLevel simd = SimdLevel::Auto
);

float compute_asymmetric_distance(
    std::span<const float> query,
    QuantizedVectorView quantized,
    MetricType metric,
    SimdLevel simd = SimdLevel::Auto
);

float compute_symmetric_distance(
    QuantizedVectorView a,
    QuantizedVectorView b,
    MetricType metric,
    SimdLevel simd = SimdLevel::Auto
);

void compute_asymmetric_distance_1to4(
    std::span<const float> query,
    QuantizedVectorView b0,
    QuantizedVectorView b1,
    QuantizedVectorView b2,
    QuantizedVectorView b3,
    float* distances,
    MetricType metric,
    SimdLevel simd = SimdLevel::Auto
);

} // namespace hnsw
