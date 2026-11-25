#pragma once

#include "common.hpp"

namespace hnsw {

// Raw pointer kernel function pointer signature
using DistanceKernel = float (*)(const float* a, const float* b, size_t dim) noexcept;

// Scalar reference kernels (raw pointers)
float l2_squared_scalar_kernel(const float* a, const float* b, size_t dim) noexcept;
float dot_product_scalar_kernel(const float* a, const float* b, size_t dim) noexcept;
float dot_product_distance_scalar_kernel(const float* a, const float* b, size_t dim) noexcept;
float cosine_distance_scalar_kernel(const float* a, const float* b, size_t dim) noexcept;

// AVX2 + FMA accelerated kernels (raw pointers)
float l2_squared_avx2_kernel(const float* a, const float* b, size_t dim) noexcept;
float dot_product_avx2_kernel(const float* a, const float* b, size_t dim) noexcept;
float dot_product_distance_avx2_kernel(const float* a, const float* b, size_t dim) noexcept;
float cosine_distance_avx2_kernel(const float* a, const float* b, size_t dim) noexcept;

// AVX-512 accelerated kernels (raw pointers)
float l2_squared_avx512_kernel(const float* a, const float* b, size_t dim) noexcept;
float dot_product_avx512_kernel(const float* a, const float* b, size_t dim) noexcept;
float dot_product_distance_avx512_kernel(const float* a, const float* b, size_t dim) noexcept;
float cosine_distance_avx512_kernel(const float* a, const float* b, size_t dim) noexcept;

// Span wrappers for reference kernels
inline float l2_squared_scalar(std::span<const float> a, std::span<const float> b) noexcept {
    return l2_squared_scalar_kernel(a.data(), b.data(), a.size());
}
inline float dot_product_scalar(std::span<const float> a, std::span<const float> b) noexcept {
    return dot_product_scalar_kernel(a.data(), b.data(), a.size());
}
inline float dot_product_distance_scalar(std::span<const float> a, std::span<const float> b) noexcept {
    return dot_product_distance_scalar_kernel(a.data(), b.data(), a.size());
}
inline float cosine_distance_scalar(std::span<const float> a, std::span<const float> b) noexcept {
    return cosine_distance_scalar_kernel(a.data(), b.data(), a.size());
}

// Span wrappers for AVX2 kernels
inline float l2_squared_avx2(std::span<const float> a, std::span<const float> b) noexcept {
    return l2_squared_avx2_kernel(a.data(), b.data(), a.size());
}
inline float dot_product_avx2(std::span<const float> a, std::span<const float> b) noexcept {
    return dot_product_avx2_kernel(a.data(), b.data(), a.size());
}
inline float dot_product_distance_avx2(std::span<const float> a, std::span<const float> b) noexcept {
    return dot_product_distance_avx2_kernel(a.data(), b.data(), a.size());
}
inline float cosine_distance_avx2(std::span<const float> a, std::span<const float> b) noexcept {
    return cosine_distance_avx2_kernel(a.data(), b.data(), a.size());
}

// Span wrappers for AVX-512 kernels
inline float l2_squared_avx512(std::span<const float> a, std::span<const float> b) noexcept {
    return l2_squared_avx512_kernel(a.data(), b.data(), a.size());
}
inline float dot_product_avx512(std::span<const float> a, std::span<const float> b) noexcept {
    return dot_product_avx512_kernel(a.data(), b.data(), a.size());
}
inline float dot_product_distance_avx512(std::span<const float> a, std::span<const float> b) noexcept {
    return dot_product_distance_avx512_kernel(a.data(), b.data(), a.size());
}
inline float cosine_distance_avx512(std::span<const float> a, std::span<const float> b) noexcept {
    return cosine_distance_avx512_kernel(a.data(), b.data(), a.size());
}

// Runtime CPU capability detection
SimdLevel detect_supported_simd() noexcept;

// Resolves distance kernel based on metric and requested SIMD capability
DistanceKernel resolve_distance_kernel(MetricType metric, SimdLevel simd = SimdLevel::Auto) noexcept;

// Convenience wrapper for span-based distance computation
inline float compute_distance(
    std::span<const float> a,
    std::span<const float> b,
    MetricType metric,
    SimdLevel simd = SimdLevel::Auto
) {
    if (a.size() != b.size()) {
        throw std::invalid_argument("Vector dimensions do not match for distance computation");
    }
    const auto kernel = resolve_distance_kernel(metric, simd);
    return kernel(a.data(), b.data(), a.size());
}

} // namespace hnsw
