#include "hnsw/distance.hpp"

#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
#include <intrin.h>
#endif

namespace hnsw {

SimdLevel detect_supported_simd() noexcept {
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86))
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
#elif defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
    int cpu_info[4] = {0};
    __cpuid(cpu_info, 0);
    int num_ids = cpu_info[0];
    if (num_ids >= 7) {
        __cpuid(cpu_info, 1);
        const bool osxsave = (cpu_info[2] & (1U << 27)) != 0;
        const bool has_fma = (cpu_info[2] & (1U << 12)) != 0;

        if (osxsave) {
            unsigned long long xcr0 = _xgetbv(0);
            __cpuidex(cpu_info, 7, 0);
            unsigned int ebx = static_cast<unsigned int>(cpu_info[1]);
            const bool has_avx512 = ((xcr0 & 0xE6) == 0xE6) &&
                ((ebx & (1U << 16)) != 0) && ((ebx & (1U << 17)) != 0) &&
                ((ebx & (1U << 30)) != 0) && ((ebx & (1U << 31)) != 0);
            if (has_avx512) {
                return SimdLevel::AVX512;
            }
            const bool has_avx2 = ((xcr0 & 0x06) == 0x06) && ((ebx & (1U << 5)) != 0);
            if (has_avx2 && has_fma) {
                return SimdLevel::AVX2;
            }
        }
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

Batch4DistanceKernel resolve_batch4_distance_kernel(MetricType metric, SimdLevel simd) noexcept {
    if (simd == SimdLevel::Auto) {
        simd = detect_supported_simd();
    }

    switch (simd) {
        case SimdLevel::AVX512:
            switch (metric) {
                case MetricType::L2:
                    return &l2_squared_1to4_avx512_kernel;
                case MetricType::Cosine:
                    return &cosine_distance_1to4_avx512_kernel;
                case MetricType::DotProduct:
                    return &dot_product_distance_1to4_avx512_kernel;
            }
            break;

        case SimdLevel::AVX2:
            switch (metric) {
                case MetricType::L2:
                    return &l2_squared_1to4_avx2_kernel;
                case MetricType::Cosine:
                    return &cosine_distance_1to4_avx2_kernel;
                case MetricType::DotProduct:
                    return &dot_product_distance_1to4_avx2_kernel;
            }
            break;

        case SimdLevel::Scalar:
        default:
            switch (metric) {
                case MetricType::L2:
                    return &l2_squared_1to4_scalar_kernel;
                case MetricType::Cosine:
                    return &cosine_distance_1to4_scalar_kernel;
                case MetricType::DotProduct:
                    return &dot_product_distance_1to4_scalar_kernel;
            }
            break;
    }

    return &l2_squared_1to4_scalar_kernel;
}

} // namespace hnsw
