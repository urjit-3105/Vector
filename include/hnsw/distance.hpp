#pragma once

#include "common.hpp"

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
#include <xmmintrin.h>
#endif

namespace hnsw {

// Prefetch cache level hints matching hardware capabilities
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
enum class PrefetchHint : int {
    T0 = _MM_HINT_T0,   // Prefetch into all cache levels (L1, L2, L3)
    T1 = _MM_HINT_T1,   // Prefetch into L2 and L3 (skip L1)
    T2 = _MM_HINT_T2,   // Prefetch into L3 only
    NTA = _MM_HINT_NTA  // Non-temporal prefetch (bypass cache to avoid pollution)
};
#else
enum class PrefetchHint : int {
    T0 = 3,
    T1 = 2,
    T2 = 1,
    NTA = 0
};
#endif

// Prefetches a single 64-byte cache line into CPU cache
inline void prefetch_line(const void* ptr, PrefetchHint hint = PrefetchHint::T0) noexcept {
    if (!ptr) return;
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
#if defined(_MSC_VER)
    _mm_prefetch(reinterpret_cast<const char*>(ptr), static_cast<int>(hint));
#elif defined(__GNUC__) || defined(__clang__)
    _mm_prefetch(reinterpret_cast<const char*>(ptr), static_cast<enum _mm_hint>(hint));
#endif
#elif defined(__GNUC__) || defined(__clang__)
    __builtin_prefetch(ptr, 0, static_cast<int>(hint));
#endif
}

// Prefetches an entire contiguous vector into CPU cache
inline void prefetch_vector(const float* ptr, size_t dim, PrefetchHint hint = PrefetchHint::T0) noexcept {
    if (!ptr || dim == 0) return;
    const char* cptr = reinterpret_cast<const char*>(ptr);
    const size_t bytes = dim * sizeof(float);
    for (size_t offset = 0; offset < bytes; offset += 64) {
        prefetch_line(cptr + offset, hint);
    }
}

// Prefetches 4 candidate vectors into CPU cache for 1-to-4 batch distance evaluation
inline void prefetch_batch_4(
    const float* b0,
    const float* b1,
    const float* b2,
    const float* b3,
    size_t dim,
    PrefetchHint hint = PrefetchHint::T0
) noexcept {
    if (dim == 0) return;
    const char* p0 = reinterpret_cast<const char*>(b0);
    const char* p1 = reinterpret_cast<const char*>(b1);
    const char* p2 = reinterpret_cast<const char*>(b2);
    const char* p3 = reinterpret_cast<const char*>(b3);
    const size_t bytes = dim * sizeof(float);
    for (size_t offset = 0; offset < bytes; offset += 64) {
        if (p0) prefetch_line(p0 + offset, hint);
        if (p1) prefetch_line(p1 + offset, hint);
        if (p2) prefetch_line(p2 + offset, hint);
        if (p3) prefetch_line(p3 + offset, hint);
    }
}

inline void prefetch_batch_4(
    const float* const b[4],
    size_t dim,
    PrefetchHint hint = PrefetchHint::T0
) noexcept {
    if (!b || !b[0] || !b[1] || !b[2] || !b[3]) return;
    prefetch_batch_4(b[0], b[1], b[2], b[3], dim, hint);
}

// 1-to-1 distance kernel function pointer signature
using DistanceKernel = float (*)(const float* a, const float* b, size_t dim) noexcept;

// 1-to-4 batch distance kernel function pointer signature:
// Computes distance between 1 query vector and 4 candidate vectors (b0, b1, b2, b3) simultaneously.
// Writes the 4 computed distances into `distances[0..3]`.
using Batch4DistanceKernel = void (*)(
    const float* query,
    const float* b0,
    const float* b1,
    const float* b2,
    const float* b3,
    size_t dim,
    float* distances
) noexcept;

// =============================================================================
// Scalar Reference Kernels (1-to-1)
// =============================================================================
float l2_squared_scalar_kernel(const float* a, const float* b, size_t dim) noexcept;
float dot_product_scalar_kernel(const float* a, const float* b, size_t dim) noexcept;
float dot_product_distance_scalar_kernel(const float* a, const float* b, size_t dim) noexcept;
float cosine_distance_scalar_kernel(const float* a, const float* b, size_t dim) noexcept;

// =============================================================================
// Scalar Reference Kernels (1-to-4 Batch)
// =============================================================================
void l2_squared_1to4_scalar_kernel(
    const float* query,
    const float* b0,
    const float* b1,
    const float* b2,
    const float* b3,
    size_t dim,
    float* distances
) noexcept;

void dot_product_1to4_scalar_kernel(
    const float* query,
    const float* b0,
    const float* b1,
    const float* b2,
    const float* b3,
    size_t dim,
    float* distances
) noexcept;

void dot_product_distance_1to4_scalar_kernel(
    const float* query,
    const float* b0,
    const float* b1,
    const float* b2,
    const float* b3,
    size_t dim,
    float* distances
) noexcept;

void cosine_distance_1to4_scalar_kernel(
    const float* query,
    const float* b0,
    const float* b1,
    const float* b2,
    const float* b3,
    size_t dim,
    float* distances
) noexcept;

// =============================================================================
// AVX2 + FMA Accelerated Kernels (1-to-1)
// =============================================================================
float l2_squared_avx2_kernel(const float* a, const float* b, size_t dim) noexcept;
float dot_product_avx2_kernel(const float* a, const float* b, size_t dim) noexcept;
float dot_product_distance_avx2_kernel(const float* a, const float* b, size_t dim) noexcept;
float cosine_distance_avx2_kernel(const float* a, const float* b, size_t dim) noexcept;

// =============================================================================
// AVX2 + FMA Accelerated Kernels (1-to-4 Batch)
// =============================================================================
void l2_squared_1to4_avx2_kernel(
    const float* query,
    const float* b0,
    const float* b1,
    const float* b2,
    const float* b3,
    size_t dim,
    float* distances
) noexcept;

void dot_product_1to4_avx2_kernel(
    const float* query,
    const float* b0,
    const float* b1,
    const float* b2,
    const float* b3,
    size_t dim,
    float* distances
) noexcept;

void dot_product_distance_1to4_avx2_kernel(
    const float* query,
    const float* b0,
    const float* b1,
    const float* b2,
    const float* b3,
    size_t dim,
    float* distances
) noexcept;

void cosine_distance_1to4_avx2_kernel(
    const float* query,
    const float* b0,
    const float* b1,
    const float* b2,
    const float* b3,
    size_t dim,
    float* distances
) noexcept;

// =============================================================================
// AVX-512 Accelerated Kernels (1-to-1)
// =============================================================================
float l2_squared_avx512_kernel(const float* a, const float* b, size_t dim) noexcept;
float dot_product_avx512_kernel(const float* a, const float* b, size_t dim) noexcept;
float dot_product_distance_avx512_kernel(const float* a, const float* b, size_t dim) noexcept;
float cosine_distance_avx512_kernel(const float* a, const float* b, size_t dim) noexcept;

// =============================================================================
// AVX-512 Accelerated Kernels (1-to-4 Batch)
// =============================================================================
void l2_squared_1to4_avx512_kernel(
    const float* query,
    const float* b0,
    const float* b1,
    const float* b2,
    const float* b3,
    size_t dim,
    float* distances
) noexcept;

void dot_product_1to4_avx512_kernel(
    const float* query,
    const float* b0,
    const float* b1,
    const float* b2,
    const float* b3,
    size_t dim,
    float* distances
) noexcept;

void dot_product_distance_1to4_avx512_kernel(
    const float* query,
    const float* b0,
    const float* b1,
    const float* b2,
    const float* b3,
    size_t dim,
    float* distances
) noexcept;

void cosine_distance_1to4_avx512_kernel(
    const float* query,
    const float* b0,
    const float* b1,
    const float* b2,
    const float* b3,
    size_t dim,
    float* distances
) noexcept;

// =============================================================================
// Span Wrappers for 1-to-1 Kernels
// =============================================================================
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

// =============================================================================
// Span Wrappers for 1-to-4 Batch Kernels
// =============================================================================
inline void l2_squared_1to4_scalar(
    std::span<const float> q,
    std::span<const float> b0,
    std::span<const float> b1,
    std::span<const float> b2,
    std::span<const float> b3,
    float* distances
) noexcept {
    l2_squared_1to4_scalar_kernel(q.data(), b0.data(), b1.data(), b2.data(), b3.data(), q.size(), distances);
}

inline void l2_squared_1to4_avx2(
    std::span<const float> q,
    std::span<const float> b0,
    std::span<const float> b1,
    std::span<const float> b2,
    std::span<const float> b3,
    float* distances
) noexcept {
    l2_squared_1to4_avx2_kernel(q.data(), b0.data(), b1.data(), b2.data(), b3.data(), q.size(), distances);
}

inline void l2_squared_1to4_avx512(
    std::span<const float> q,
    std::span<const float> b0,
    std::span<const float> b1,
    std::span<const float> b2,
    std::span<const float> b3,
    float* distances
) noexcept {
    l2_squared_1to4_avx512_kernel(q.data(), b0.data(), b1.data(), b2.data(), b3.data(), q.size(), distances);
}

inline void dot_product_1to4_scalar(
    std::span<const float> q,
    std::span<const float> b0,
    std::span<const float> b1,
    std::span<const float> b2,
    std::span<const float> b3,
    float* distances
) noexcept {
    dot_product_1to4_scalar_kernel(q.data(), b0.data(), b1.data(), b2.data(), b3.data(), q.size(), distances);
}

inline void dot_product_1to4_avx2(
    std::span<const float> q,
    std::span<const float> b0,
    std::span<const float> b1,
    std::span<const float> b2,
    std::span<const float> b3,
    float* distances
) noexcept {
    dot_product_1to4_avx2_kernel(q.data(), b0.data(), b1.data(), b2.data(), b3.data(), q.size(), distances);
}

inline void dot_product_1to4_avx512(
    std::span<const float> q,
    std::span<const float> b0,
    std::span<const float> b1,
    std::span<const float> b2,
    std::span<const float> b3,
    float* distances
) noexcept {
    dot_product_1to4_avx512_kernel(q.data(), b0.data(), b1.data(), b2.data(), b3.data(), q.size(), distances);
}

inline void dot_product_distance_1to4_scalar(
    std::span<const float> q,
    std::span<const float> b0,
    std::span<const float> b1,
    std::span<const float> b2,
    std::span<const float> b3,
    float* distances
) noexcept {
    dot_product_distance_1to4_scalar_kernel(q.data(), b0.data(), b1.data(), b2.data(), b3.data(), q.size(), distances);
}

inline void dot_product_distance_1to4_avx2(
    std::span<const float> q,
    std::span<const float> b0,
    std::span<const float> b1,
    std::span<const float> b2,
    std::span<const float> b3,
    float* distances
) noexcept {
    dot_product_distance_1to4_avx2_kernel(q.data(), b0.data(), b1.data(), b2.data(), b3.data(), q.size(), distances);
}

inline void dot_product_distance_1to4_avx512(
    std::span<const float> q,
    std::span<const float> b0,
    std::span<const float> b1,
    std::span<const float> b2,
    std::span<const float> b3,
    float* distances
) noexcept {
    dot_product_distance_1to4_avx512_kernel(q.data(), b0.data(), b1.data(), b2.data(), b3.data(), q.size(), distances);
}

inline void cosine_distance_1to4_scalar(
    std::span<const float> q,
    std::span<const float> b0,
    std::span<const float> b1,
    std::span<const float> b2,
    std::span<const float> b3,
    float* distances
) noexcept {
    cosine_distance_1to4_scalar_kernel(q.data(), b0.data(), b1.data(), b2.data(), b3.data(), q.size(), distances);
}

inline void cosine_distance_1to4_avx2(
    std::span<const float> q,
    std::span<const float> b0,
    std::span<const float> b1,
    std::span<const float> b2,
    std::span<const float> b3,
    float* distances
) noexcept {
    cosine_distance_1to4_avx2_kernel(q.data(), b0.data(), b1.data(), b2.data(), b3.data(), q.size(), distances);
}

inline void cosine_distance_1to4_avx512(
    std::span<const float> q,
    std::span<const float> b0,
    std::span<const float> b1,
    std::span<const float> b2,
    std::span<const float> b3,
    float* distances
) noexcept {
    cosine_distance_1to4_avx512_kernel(q.data(), b0.data(), b1.data(), b2.data(), b3.data(), q.size(), distances);
}

// Runtime CPU capability detection
SimdLevel detect_supported_simd() noexcept;

// Resolves 1-to-1 distance kernel based on metric and requested SIMD capability
DistanceKernel resolve_distance_kernel(MetricType metric, SimdLevel simd = SimdLevel::Auto) noexcept;

// Resolves 1-to-4 batch distance kernel based on metric and requested SIMD capability
Batch4DistanceKernel resolve_batch4_distance_kernel(MetricType metric, SimdLevel simd = SimdLevel::Auto) noexcept;

// Convenience wrapper for 1-to-1 distance computation
inline float compute_distance(
    std::span<const float> a,
    std::span<const float> b,
    MetricType metric,
    SimdLevel simd = SimdLevel::Auto
) {
    if (a.size() != b.size()) {
        throw std::invalid_argument("Vector dimensions do not match for distance computation");
    }
    if (a.empty()) {
        throw std::invalid_argument("Vector dimension must be strictly positive");
    }
    if (a.data() == nullptr || b.data() == nullptr) {
        throw std::invalid_argument("Vector data pointer must not be null");
    }
    const auto kernel = resolve_distance_kernel(metric, simd);
    return kernel(a.data(), b.data(), a.size());
}

// Convenience wrapper for 1-to-4 batch distance computation (span-based)
inline void compute_distance_1to4(
    std::span<const float> query,
    std::span<const float> b0,
    std::span<const float> b1,
    std::span<const float> b2,
    std::span<const float> b3,
    float* distances,
    MetricType metric,
    SimdLevel simd = SimdLevel::Auto
) {
    if (distances == nullptr) {
        throw std::invalid_argument("Output distances buffer must not be null");
    }
    if (query.empty()) {
        throw std::invalid_argument("Vector dimension must be strictly positive");
    }
    const size_t dim = query.size();
    if (b0.size() != dim || b1.size() != dim || b2.size() != dim || b3.size() != dim) {
        throw std::invalid_argument("Vector dimensions do not match for 1-to-4 distance computation");
    }
    if (query.data() == nullptr || b0.data() == nullptr || b1.data() == nullptr || b2.data() == nullptr || b3.data() == nullptr) {
        throw std::invalid_argument("Vector data pointer must not be null");
    }
    const auto kernel = resolve_batch4_distance_kernel(metric, simd);
    kernel(query.data(), b0.data(), b1.data(), b2.data(), b3.data(), dim, distances);
}

// Convenience wrapper for 1-to-4 batch distance computation (raw pointer array)
inline void compute_distance_1to4(
    const float* query,
    const float* const b[4],
    size_t dim,
    float* distances,
    MetricType metric,
    SimdLevel simd = SimdLevel::Auto
) {
    if (distances == nullptr) {
        throw std::invalid_argument("Output distances buffer must not be null");
    }
    if (query == nullptr) {
        throw std::invalid_argument("Query vector pointer must not be null");
    }
    if (b == nullptr || b[0] == nullptr || b[1] == nullptr || b[2] == nullptr || b[3] == nullptr) {
        throw std::invalid_argument("Candidate vector pointer must not be null");
    }
    if (dim == 0) {
        throw std::invalid_argument("Vector dimension must be strictly positive");
    }
    const auto kernel = resolve_batch4_distance_kernel(metric, simd);
    kernel(query, b[0], b[1], b[2], b[3], dim, distances);
}

} // namespace hnsw
