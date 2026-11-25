#include "hnsw/distance.hpp"

namespace hnsw {

SimdLevel detect_supported_simd() noexcept {
#if defined(__GNUC__) || defined(__clang__)
    __builtin_cpu_init();
    if (__builtin_cpu_supports("avx512f") &&
        __builtin_cpu_supports("avx512dq") &&
        __builtin_cpu_supports("avx512bw") &&
        __builtin_cpu_supports("avx512vl")) {
        return SimdLevel::AVX512;
    }
    if (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma")) {
        return SimdLevel::AVX2;
    }
#endif
    return SimdLevel::Scalar;
}

DistanceKernel resolve_distance_kernel(MetricType metric, SimdLevel simd) noexcept {
    if (simd == SimdLevel::Auto) {
        simd = detect_supported_simd();
    }

    switch (simd) {
        case SimdLevel::AVX512:
            switch (metric) {
                case MetricType::L2:
                    return &l2_squared_avx512_kernel;
                case MetricType::Cosine:
                    return &cosine_distance_avx512_kernel;
                case MetricType::DotProduct:
                    return &dot_product_distance_avx512_kernel;
            }
            break;

        case SimdLevel::AVX2:
            switch (metric) {
                case MetricType::L2:
                    return &l2_squared_avx2_kernel;
                case MetricType::Cosine:
                    return &cosine_distance_avx2_kernel;
                case MetricType::DotProduct:
                    return &dot_product_distance_avx2_kernel;
            }
            break;

        case SimdLevel::Scalar:
        default:
            switch (metric) {
                case MetricType::L2:
                    return &l2_squared_scalar_kernel;
                case MetricType::Cosine:
                    return &cosine_distance_scalar_kernel;
                case MetricType::DotProduct:
                    return &dot_product_distance_scalar_kernel;
            }
            break;
    }

    return &l2_squared_scalar_kernel;
}

} // namespace hnsw
