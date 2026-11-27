#include "test_framework.hpp"
#include "hnsw/distance.hpp"
#include "hnsw/synthetic.hpp"

#include <vector>
#include <cmath>
#include <algorithm>

namespace hnsw::test {

TEST_CASE(L2DistanceExactSelfDistanceZero) {
    const std::vector<size_t> dims = {1, 3, 7, 8, 15, 16, 31, 64, 127, 128, 768, 1536};
    SyntheticVectorGenerator gen(12345);

    const SimdLevel supported = detect_supported_simd();
    const bool has_avx2 = (supported == SimdLevel::AVX2 || supported == SimdLevel::AVX512);
    const bool has_avx512 = (supported == SimdLevel::AVX512);

    for (size_t dim : dims) {
        auto vec = gen.generate_uniform(1, dim, -2.0f, 2.0f);
        float d_scalar = l2_squared_scalar(vec, vec);
        ASSERT_NEAR(d_scalar, 0.0f, 1e-6f);

        if (has_avx2) {
            float d_avx2 = l2_squared_avx2(vec, vec);
            ASSERT_NEAR(d_avx2, 0.0f, 1e-6f);
        }
        if (has_avx512) {
            float d_avx512 = l2_squared_avx512(vec, vec);
            ASSERT_NEAR(d_avx512, 0.0f, 1e-6f);
        }
    }
}

TEST_CASE(L2DistanceSymmetry) {
    const std::vector<size_t> dims = {1, 3, 7, 8, 16, 64, 128, 768};
    SyntheticVectorGenerator gen(54321);

    const SimdLevel supported = detect_supported_simd();
    const bool has_avx2 = (supported == SimdLevel::AVX2 || supported == SimdLevel::AVX512);
    const bool has_avx512 = (supported == SimdLevel::AVX512);

    for (size_t dim : dims) {
        auto data = gen.generate_uniform(2, dim, -10.0f, 10.0f);
        std::span<const float> u(&data[0], dim);
        std::span<const float> v(&data[dim], dim);

        float d_uv_scalar = l2_squared_scalar(u, v);
        float d_vu_scalar = l2_squared_scalar(v, u);
        ASSERT_NEAR(d_uv_scalar, d_vu_scalar, 1e-6f);

        if (has_avx2) {
            float d_uv_avx2 = l2_squared_avx2(u, v);
            float d_vu_avx2 = l2_squared_avx2(v, u);
            ASSERT_NEAR(d_uv_avx2, d_vu_avx2, 1e-6f);
        }
        if (has_avx512) {
            float d_uv_avx512 = l2_squared_avx512(u, v);
            float d_vu_avx512 = l2_squared_avx512(v, u);
            ASSERT_NEAR(d_uv_avx512, d_vu_avx512, 1e-6f);
        }
    }
}

TEST_CASE(L2DistanceScalarVsSimdParity) {
    const std::vector<size_t> dims = {1, 2, 3, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129, 300, 768, 1536};
    SyntheticVectorGenerator gen(999);

    const SimdLevel supported = detect_supported_simd();
    const bool has_avx2 = (supported == SimdLevel::AVX2 || supported == SimdLevel::AVX512);
    const bool has_avx512 = (supported == SimdLevel::AVX512);

    for (size_t dim : dims) {
        auto data = gen.generate_uniform(2, dim, -5.0f, 5.0f);
        std::span<const float> u(&data[0], dim);
        std::span<const float> v(&data[dim], dim);

        float d_scalar = l2_squared_scalar(u, v);
        float tol = std::max(1e-4f, d_scalar * 1e-5f);

        if (has_avx2) {
            float d_avx2 = l2_squared_avx2(u, v);
            ASSERT_NEAR(d_scalar, d_avx2, tol);
        }
        if (has_avx512) {
            float d_avx512 = l2_squared_avx512(u, v);
            ASSERT_NEAR(d_scalar, d_avx512, tol);
        }
    }
}

TEST_CASE(DotProductScalarVsSimdParity) {
    const std::vector<size_t> dims = {
        1, 2, 3, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129, 300, 768, 1536
    };
    SyntheticVectorGenerator gen(888);

    const SimdLevel supported = detect_supported_simd();
    const bool has_avx2 = (supported == SimdLevel::AVX2 || supported == SimdLevel::AVX512);
    const bool has_avx512 = (supported == SimdLevel::AVX512);

    for (size_t dim : dims) {
        auto data = gen.generate_uniform(2, dim, -3.0f, 3.0f);
        std::span<const float> u(&data[0], dim);
        std::span<const float> v(&data[dim], dim);

        float dot_scalar = dot_product_scalar(u, v);
        float dist_scalar = dot_product_distance_scalar(u, v);
        ASSERT_NEAR(dist_scalar, -dot_scalar, 1e-6f);

        float tol = std::max(1e-4f, std::abs(dot_scalar) * 1e-5f);

        if (has_avx2) {
            float dot_avx2 = dot_product_avx2(u, v);
            float dist_avx2 = dot_product_distance_avx2(u, v);
            ASSERT_NEAR(dot_scalar, dot_avx2, tol);
            ASSERT_NEAR(dist_avx2, -dot_avx2, 1e-6f);
        }
        if (has_avx512) {
            float dot_avx512 = dot_product_avx512(u, v);
            float dist_avx512 = dot_product_distance_avx512(u, v);
            ASSERT_NEAR(dot_scalar, dot_avx512, tol);
            ASSERT_NEAR(dist_avx512, -dot_avx512, 1e-6f);
        }
    }
}

TEST_CASE(CosineDistanceProperties) {
    const size_t dim = 128;
    SyntheticVectorGenerator gen(777);

    const SimdLevel supported = detect_supported_simd();
    const bool has_avx2 = (supported == SimdLevel::AVX2 || supported == SimdLevel::AVX512);
    const bool has_avx512 = (supported == SimdLevel::AVX512);

    // 1. Identical vectors: cosine distance should be 0
    auto u_data = gen.generate_unit_sphere(1, dim);
    std::span<const float> u(u_data.data(), dim);
    ASSERT_NEAR(cosine_distance_scalar(u, u), 0.0f, 1e-5f);
    if (has_avx2) {
        ASSERT_NEAR(cosine_distance_avx2(u, u), 0.0f, 1e-5f);
    }
    if (has_avx512) {
        ASSERT_NEAR(cosine_distance_avx512(u, u), 0.0f, 1e-5f);
    }

    // 2. Opposite vectors: cosine distance should be 2.0
    std::vector<float, AlignedAllocator<float, 64>> neg_u(dim);
    for (size_t d = 0; d < dim; ++d) {
        neg_u[d] = -u[d];
    }
    ASSERT_NEAR(cosine_distance_scalar(u, neg_u), 2.0f, 1e-5f);
    if (has_avx2) {
        ASSERT_NEAR(cosine_distance_avx2(u, neg_u), 2.0f, 1e-5f);
    }
    if (has_avx512) {
        ASSERT_NEAR(cosine_distance_avx512(u, neg_u), 2.0f, 1e-5f);
    }

    // 3. Orthogonal vectors: cosine distance should be 1.0
    std::vector<float, AlignedAllocator<float, 64>> e0(dim, 0.0f);
    std::vector<float, AlignedAllocator<float, 64>> e1(dim, 0.0f);
    e0[0] = 1.0f;
    e1[1] = 1.0f;
    ASSERT_NEAR(cosine_distance_scalar(e0, e1), 1.0f, 1e-6f);
    if (has_avx2) {
        ASSERT_NEAR(cosine_distance_avx2(e0, e1), 1.0f, 1e-6f);
    }
    if (has_avx512) {
        ASSERT_NEAR(cosine_distance_avx512(e0, e1), 1.0f, 1e-6f);
    }

    // 4. Zero vectors: guarded by epsilon band, must return 1.0f without NaN or crash
    std::vector<float, AlignedAllocator<float, 64>> zero_vec(dim, 0.0f);
    ASSERT_NEAR(cosine_distance_scalar(zero_vec, u), 1.0f, 1e-6f);
    ASSERT_NEAR(cosine_distance_scalar(zero_vec, zero_vec), 1.0f, 1e-6f);
    if (has_avx2) {
        ASSERT_NEAR(cosine_distance_avx2(zero_vec, u), 1.0f, 1e-6f);
        ASSERT_NEAR(cosine_distance_avx2(zero_vec, zero_vec), 1.0f, 1e-6f);
    }
    if (has_avx512) {
        ASSERT_NEAR(cosine_distance_avx512(zero_vec, u), 1.0f, 1e-6f);
        ASSERT_NEAR(cosine_distance_avx512(zero_vec, zero_vec), 1.0f, 1e-6f);
    }
}

TEST_CASE(CosineDistanceScalarVsSimdParity) {
    const std::vector<size_t> dims = {
        1, 2, 3, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129, 300, 768, 1536
    };
    SyntheticVectorGenerator gen(666);

    const SimdLevel supported = detect_supported_simd();
    const bool has_avx2 = (supported == SimdLevel::AVX2 || supported == SimdLevel::AVX512);
    const bool has_avx512 = (supported == SimdLevel::AVX512);

    for (size_t dim : dims) {
        auto data = gen.generate_uniform(2, dim, -2.0f, 2.0f);
        std::span<const float> u(&data[0], dim);
        std::span<const float> v(&data[dim], dim);

        float cos_scalar = cosine_distance_scalar(u, v);
        ASSERT_TRUE(cos_scalar >= 0.0f && cos_scalar <= 2.0f);

        if (has_avx2) {
            float cos_avx2 = cosine_distance_avx2(u, v);
            ASSERT_TRUE(cos_avx2 >= 0.0f && cos_avx2 <= 2.0f);
            ASSERT_NEAR(cos_scalar, cos_avx2, 1e-4f);
        }
        if (has_avx512) {
            float cos_avx512 = cosine_distance_avx512(u, v);
            ASSERT_TRUE(cos_avx512 >= 0.0f && cos_avx512 <= 2.0f);
            ASSERT_NEAR(cos_scalar, cos_avx512, 1e-4f);
        }
    }
}

TEST_CASE(KernelDispatchResolution) {
    auto k_l2_auto = resolve_distance_kernel(MetricType::L2, SimdLevel::Auto);
    auto k_l2_scalar = resolve_distance_kernel(MetricType::L2, SimdLevel::Scalar);
    auto k_l2_avx2 = resolve_distance_kernel(MetricType::L2, SimdLevel::AVX2);
    auto k_l2_avx512 = resolve_distance_kernel(MetricType::L2, SimdLevel::AVX512);

    ASSERT_TRUE(k_l2_auto != nullptr);
    ASSERT_TRUE(k_l2_scalar == &l2_squared_scalar_kernel);
    ASSERT_TRUE(k_l2_avx2 == &l2_squared_avx2_kernel);
    ASSERT_TRUE(k_l2_avx512 == &l2_squared_avx512_kernel);

    auto k_cos_scalar = resolve_distance_kernel(MetricType::Cosine, SimdLevel::Scalar);
    auto k_cos_avx2 = resolve_distance_kernel(MetricType::Cosine, SimdLevel::AVX2);
    ASSERT_TRUE(k_cos_scalar == &cosine_distance_scalar_kernel);
    ASSERT_TRUE(k_cos_avx2 == &cosine_distance_avx2_kernel);

    auto k_dot_scalar = resolve_distance_kernel(MetricType::DotProduct, SimdLevel::Scalar);
    auto k_dot_avx2 = resolve_distance_kernel(MetricType::DotProduct, SimdLevel::AVX2);
    ASSERT_TRUE(k_dot_scalar == &dot_product_distance_scalar_kernel);
    ASSERT_TRUE(k_dot_avx2 == &dot_product_distance_avx2_kernel);
}

TEST_CASE(CosineDistanceLargeMagnitudeNoOverflow) {
    const size_t dim = 128;
    std::vector<float, AlignedAllocator<float, 64>> large_vec_a(dim, 1e10f);
    std::vector<float, AlignedAllocator<float, 64>> large_vec_b(dim, 1e10f);
    std::vector<float, AlignedAllocator<float, 64>> large_vec_neg(dim, -1e10f);

    const SimdLevel supported = detect_supported_simd();
    const bool has_avx2 = (supported == SimdLevel::AVX2 || supported == SimdLevel::AVX512);
    const bool has_avx512 = (supported == SimdLevel::AVX512);

    float d_ident_scalar = cosine_distance_scalar(large_vec_a, large_vec_b);
    ASSERT_NEAR(d_ident_scalar, 0.0f, 1e-4f);

    if (has_avx2) {
        float d_ident_avx2 = cosine_distance_avx2(large_vec_a, large_vec_b);
        ASSERT_NEAR(d_ident_avx2, 0.0f, 1e-4f);
    }
    if (has_avx512) {
        float d_ident_avx512 = cosine_distance_avx512(large_vec_a, large_vec_b);
        ASSERT_NEAR(d_ident_avx512, 0.0f, 1e-4f);
    }

    float d_opp_scalar = cosine_distance_scalar(large_vec_a, large_vec_neg);
    ASSERT_NEAR(d_opp_scalar, 2.0f, 1e-4f);

    if (has_avx2) {
        float d_opp_avx2 = cosine_distance_avx2(large_vec_a, large_vec_neg);
        ASSERT_NEAR(d_opp_avx2, 2.0f, 1e-4f);
    }
    if (has_avx512) {
        float d_opp_avx512 = cosine_distance_avx512(large_vec_a, large_vec_neg);
        ASSERT_NEAR(d_opp_avx512, 2.0f, 1e-4f);
    }
}

TEST_CASE(ComputeDistanceValidation) {
    std::vector<float> v1 = {1.0f, 2.0f};
    std::vector<float> v2 = {1.0f, 2.0f, 3.0f};
    std::vector<float> empty_vec;

    ASSERT_THROW(compute_distance(v1, v2, MetricType::L2), std::invalid_argument);
    ASSERT_THROW(compute_distance(empty_vec, empty_vec, MetricType::L2), std::invalid_argument);

    std::vector<float> valid_a = {1.0f, 2.0f};
    std::vector<float> valid_b = {4.0f, 6.0f};
    float dist = compute_distance(valid_a, valid_b, MetricType::L2);
    ASSERT_NEAR(dist, 25.0f, 1e-5f);
}

TEST_CASE(SimdHardwareDetection) {
    SimdLevel detected = detect_supported_simd();
    // On x86 host, detect_supported_simd should return at least Scalar, and on Tiger Lake AVX-512
    ASSERT_TRUE(detected == SimdLevel::AVX512 || detected == SimdLevel::AVX2 || detected == SimdLevel::Scalar);
}

// =============================================================================
// Milestone 2 Tests: 1-to-4 Batch Distance Kernels, Masked Load & Prefetching
// =============================================================================

TEST_CASE(Batch4L2ScalarVsSimdParity) {
    const std::vector<size_t> dims = {
        1, 2, 3, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129, 300, 768, 1536
    };
    SyntheticVectorGenerator gen(13579);

    const SimdLevel supported = detect_supported_simd();
    const bool has_avx2 = (supported == SimdLevel::AVX2 || supported == SimdLevel::AVX512);
    const bool has_avx512 = (supported == SimdLevel::AVX512);

    for (size_t dim : dims) {
        auto q_data = gen.generate_uniform(1, dim, -4.0f, 4.0f);
        auto b_data = gen.generate_uniform(4, dim, -4.0f, 4.0f);

        std::span<const float> q(&q_data[0], dim);
        std::span<const float> b0(&b_data[0 * dim], dim);
        std::span<const float> b1(&b_data[1 * dim], dim);
        std::span<const float> b2(&b_data[2 * dim], dim);
        std::span<const float> b3(&b_data[3 * dim], dim);

        // Ground-truth 1-to-1 scalar reference distances
        const float ref[4] = {
            l2_squared_scalar(q, b0),
            l2_squared_scalar(q, b1),
            l2_squared_scalar(q, b2),
            l2_squared_scalar(q, b3)
        };

        float d_scalar[4] = {0.0f};
        l2_squared_1to4_scalar(q, b0, b1, b2, b3, d_scalar);

        for (size_t j = 0; j < 4; ++j) {
            const float tol = std::max(1e-4f, ref[j] * 1e-5f);
            ASSERT_NEAR(d_scalar[j], ref[j], tol);
        }

        if (has_avx2) {
            float d_avx2[4] = {0.0f};
            l2_squared_1to4_avx2(q, b0, b1, b2, b3, d_avx2);
            for (size_t j = 0; j < 4; ++j) {
                const float tol = std::max(1e-4f, ref[j] * 1e-5f);
                ASSERT_NEAR(d_avx2[j], ref[j], tol);
            }
        }

        if (has_avx512) {
            float d_avx512[4] = {0.0f};
            l2_squared_1to4_avx512(q, b0, b1, b2, b3, d_avx512);
            for (size_t j = 0; j < 4; ++j) {
                const float tol = std::max(1e-4f, ref[j] * 1e-5f);
                ASSERT_NEAR(d_avx512[j], ref[j], tol);
            }
        }
    }
}

TEST_CASE(Batch4L2ExactSelfDistanceZero) {
    const std::vector<size_t> dims = {1, 3, 7, 8, 15, 16, 31, 64, 128, 768};
    SyntheticVectorGenerator gen(24680);

    const SimdLevel supported = detect_supported_simd();
    const bool has_avx2 = (supported == SimdLevel::AVX2 || supported == SimdLevel::AVX512);
    const bool has_avx512 = (supported == SimdLevel::AVX512);

    for (size_t dim : dims) {
        auto vec = gen.generate_uniform(1, dim, -3.0f, 3.0f);
        std::span<const float> q(vec.data(), dim);

        float d_scalar[4] = {1.0f, 1.0f, 1.0f, 1.0f};
        l2_squared_1to4_scalar(q, q, q, q, q, d_scalar);
        for (size_t j = 0; j < 4; ++j) {
            ASSERT_NEAR(d_scalar[j], 0.0f, 1e-6f);
        }

        if (has_avx2) {
            float d_avx2[4] = {1.0f, 1.0f, 1.0f, 1.0f};
            l2_squared_1to4_avx2(q, q, q, q, q, d_avx2);
            for (size_t j = 0; j < 4; ++j) {
                ASSERT_NEAR(d_avx2[j], 0.0f, 1e-6f);
            }
        }

        if (has_avx512) {
            float d_avx512[4] = {1.0f, 1.0f, 1.0f, 1.0f};
            l2_squared_1to4_avx512(q, q, q, q, q, d_avx512);
            for (size_t j = 0; j < 4; ++j) {
                ASSERT_NEAR(d_avx512[j], 0.0f, 1e-6f);
            }
        }
    }
}

TEST_CASE(Batch4DotProductScalarVsSimdParity) {
    const std::vector<size_t> dims = {
        1, 2, 3, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129, 300, 768, 1536
    };
    SyntheticVectorGenerator gen(35791);

    const SimdLevel supported = detect_supported_simd();
    const bool has_avx2 = (supported == SimdLevel::AVX2 || supported == SimdLevel::AVX512);
    const bool has_avx512 = (supported == SimdLevel::AVX512);

    for (size_t dim : dims) {
        auto q_data = gen.generate_uniform(1, dim, -3.0f, 3.0f);
        auto b_data = gen.generate_uniform(4, dim, -3.0f, 3.0f);

        std::span<const float> q(&q_data[0], dim);
        std::span<const float> b0(&b_data[0 * dim], dim);
        std::span<const float> b1(&b_data[1 * dim], dim);
        std::span<const float> b2(&b_data[2 * dim], dim);
        std::span<const float> b3(&b_data[3 * dim], dim);

        const float ref_dot[4] = {
            dot_product_scalar(q, b0),
            dot_product_scalar(q, b1),
            dot_product_scalar(q, b2),
            dot_product_scalar(q, b3)
        };

        float dot_scalar[4] = {0.0f};
        dot_product_1to4_scalar(q, b0, b1, b2, b3, dot_scalar);

        float dist_scalar[4] = {0.0f};
        dot_product_distance_1to4_scalar_kernel(q.data(), b0.data(), b1.data(), b2.data(), b3.data(), dim, dist_scalar);

        for (size_t j = 0; j < 4; ++j) {
            const float tol = std::max(1e-4f, std::abs(ref_dot[j]) * 1e-5f);
            ASSERT_NEAR(dot_scalar[j], ref_dot[j], tol);
            ASSERT_NEAR(dist_scalar[j], -ref_dot[j], tol);
        }

        if (has_avx2) {
            float dot_avx2[4] = {0.0f};
            dot_product_1to4_avx2(q, b0, b1, b2, b3, dot_avx2);

            float dist_avx2[4] = {0.0f};
            dot_product_distance_1to4_avx2_kernel(q.data(), b0.data(), b1.data(), b2.data(), b3.data(), dim, dist_avx2);

            for (size_t j = 0; j < 4; ++j) {
                const float tol = std::max(1e-4f, std::abs(ref_dot[j]) * 1e-5f);
                ASSERT_NEAR(dot_avx2[j], ref_dot[j], tol);
                ASSERT_NEAR(dist_avx2[j], -ref_dot[j], tol);
            }
        }

        if (has_avx512) {
            float dot_avx512[4] = {0.0f};
            dot_product_1to4_avx512(q, b0, b1, b2, b3, dot_avx512);

            float dist_avx512[4] = {0.0f};
            dot_product_distance_1to4_avx512_kernel(q.data(), b0.data(), b1.data(), b2.data(), b3.data(), dim, dist_avx512);

            for (size_t j = 0; j < 4; ++j) {
                const float tol = std::max(1e-4f, std::abs(ref_dot[j]) * 1e-5f);
                ASSERT_NEAR(dot_avx512[j], ref_dot[j], tol);
                ASSERT_NEAR(dist_avx512[j], -ref_dot[j], tol);
            }
        }
    }
}

TEST_CASE(Batch4CosineDistanceScalarVsSimdParity) {
    const std::vector<size_t> dims = {
        1, 2, 3, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129, 300, 768, 1536
    };
    SyntheticVectorGenerator gen(46802);

    const SimdLevel supported = detect_supported_simd();
    const bool has_avx2 = (supported == SimdLevel::AVX2 || supported == SimdLevel::AVX512);
    const bool has_avx512 = (supported == SimdLevel::AVX512);

    for (size_t dim : dims) {
        auto q_data = gen.generate_uniform(1, dim, -2.0f, 2.0f);
        auto b_data = gen.generate_uniform(4, dim, -2.0f, 2.0f);

        std::span<const float> q(&q_data[0], dim);
        std::span<const float> b0(&b_data[0 * dim], dim);
        std::span<const float> b1(&b_data[1 * dim], dim);
        std::span<const float> b2(&b_data[2 * dim], dim);
        std::span<const float> b3(&b_data[3 * dim], dim);

        const float ref_cos[4] = {
            cosine_distance_scalar(q, b0),
            cosine_distance_scalar(q, b1),
            cosine_distance_scalar(q, b2),
            cosine_distance_scalar(q, b3)
        };

        float cos_scalar[4] = {0.0f};
        cosine_distance_1to4_scalar(q, b0, b1, b2, b3, cos_scalar);

        for (size_t j = 0; j < 4; ++j) {
            ASSERT_TRUE(cos_scalar[j] >= 0.0f && cos_scalar[j] <= 2.0f);
            ASSERT_NEAR(cos_scalar[j], ref_cos[j], 1e-4f);
        }

        if (has_avx2) {
            float cos_avx2[4] = {0.0f};
            cosine_distance_1to4_avx2(q, b0, b1, b2, b3, cos_avx2);
            for (size_t j = 0; j < 4; ++j) {
                ASSERT_TRUE(cos_avx2[j] >= 0.0f && cos_avx2[j] <= 2.0f);
                ASSERT_NEAR(cos_avx2[j], ref_cos[j], 1e-4f);
            }
        }

        if (has_avx512) {
            float cos_avx512[4] = {0.0f};
            cosine_distance_1to4_avx512(q, b0, b1, b2, b3, cos_avx512);
            for (size_t j = 0; j < 4; ++j) {
                ASSERT_TRUE(cos_avx512[j] >= 0.0f && cos_avx512[j] <= 2.0f);
                ASSERT_NEAR(cos_avx512[j], ref_cos[j], 1e-4f);
            }
        }
    }
}

TEST_CASE(Batch4CosineSpecialCases) {
    const size_t dim = 128;
    SyntheticVectorGenerator gen(57913);

    const SimdLevel supported = detect_supported_simd();
    const bool has_avx2 = (supported == SimdLevel::AVX2 || supported == SimdLevel::AVX512);
    const bool has_avx512 = (supported == SimdLevel::AVX512);

    auto q_data = gen.generate_unit_sphere(1, dim);
    std::span<const float> q(q_data.data(), dim);

    // b0 = identical to q (cos dist = 0.0)
    std::vector<float, AlignedAllocator<float, 64>> b0(q_data.begin(), q_data.end());

    // b1 = opposite to q (cos dist = 2.0)
    std::vector<float, AlignedAllocator<float, 64>> b1(dim);
    for (size_t d = 0; d < dim; ++d) {
        b1[d] = -q[d];
    }

    // b2 = orthogonal vector (cos dist = 1.0)
    std::vector<float, AlignedAllocator<float, 64>> b2(dim, 0.0f);
    b2[0] = q[1];
    b2[1] = -q[0]; // dot product of (q0, q1) with (q1, -q0) is q0*q1 - q1*q0 = 0

    // b3 = zero vector (guarded by epsilon band -> cos dist = 1.0)
    std::vector<float, AlignedAllocator<float, 64>> b3(dim, 0.0f);

    float d_scalar[4] = {0.0f};
    cosine_distance_1to4_scalar(q, b0, b1, b2, b3, d_scalar);
    ASSERT_NEAR(d_scalar[0], 0.0f, 1e-5f);
    ASSERT_NEAR(d_scalar[1], 2.0f, 1e-5f);
    ASSERT_NEAR(d_scalar[2], 1.0f, 1e-5f);
    ASSERT_NEAR(d_scalar[3], 1.0f, 1e-5f);

    if (has_avx2) {
        float d_avx2[4] = {0.0f};
        cosine_distance_1to4_avx2(q, b0, b1, b2, b3, d_avx2);
        ASSERT_NEAR(d_avx2[0], 0.0f, 1e-5f);
        ASSERT_NEAR(d_avx2[1], 2.0f, 1e-5f);
        ASSERT_NEAR(d_avx2[2], 1.0f, 1e-5f);
        ASSERT_NEAR(d_avx2[3], 1.0f, 1e-5f);
    }

    if (has_avx512) {
        float d_avx512[4] = {0.0f};
        cosine_distance_1to4_avx512(q, b0, b1, b2, b3, d_avx512);
        ASSERT_NEAR(d_avx512[0], 0.0f, 1e-5f);
        ASSERT_NEAR(d_avx512[1], 2.0f, 1e-5f);
        ASSERT_NEAR(d_avx512[2], 1.0f, 1e-5f);
        ASSERT_NEAR(d_avx512[3], 1.0f, 1e-5f);
    }

    // Stress test: 3 candidate vectors are zero vectors and 1 is non-zero (all 4 permutations)
    std::vector<float, AlignedAllocator<float, 64>> zero_vec(dim, 0.0f);
    for (size_t non_zero_idx = 0; non_zero_idx < 4; ++non_zero_idx) {
        std::span<const float> c[4];
        for (size_t k = 0; k < 4; ++k) {
            c[k] = (k == non_zero_idx) ? std::span<const float>(b0) : std::span<const float>(zero_vec);
        }
        float res_s[4] = {0.0f};
        cosine_distance_1to4_scalar(q, c[0], c[1], c[2], c[3], res_s);
        for (size_t k = 0; k < 4; ++k) {
            float exp_val = (k == non_zero_idx) ? 0.0f : 1.0f;
            ASSERT_NEAR(res_s[k], exp_val, 1e-5f);
        }

        if (has_avx2) {
            float res_a2[4] = {0.0f};
            cosine_distance_1to4_avx2(q, c[0], c[1], c[2], c[3], res_a2);
            for (size_t k = 0; k < 4; ++k) {
                float exp_val = (k == non_zero_idx) ? 0.0f : 1.0f;
                ASSERT_NEAR(res_a2[k], exp_val, 1e-5f);
            }
        }

        if (has_avx512) {
            float res_a5[4] = {0.0f};
            cosine_distance_1to4_avx512(q, c[0], c[1], c[2], c[3], res_a5);
            for (size_t k = 0; k < 4; ++k) {
                float exp_val = (k == non_zero_idx) ? 0.0f : 1.0f;
                ASSERT_NEAR(res_a5[k], exp_val, 1e-5f);
            }
        }
    }

    // All 4 candidates are zero vectors
    {
        float res_s[4] = {0.0f};
        cosine_distance_1to4_scalar(q, zero_vec, zero_vec, zero_vec, zero_vec, res_s);
        for (size_t k = 0; k < 4; ++k) ASSERT_NEAR(res_s[k], 1.0f, 1e-5f);

        if (has_avx2) {
            float res_a2[4] = {0.0f};
            cosine_distance_1to4_avx2(q, zero_vec, zero_vec, zero_vec, zero_vec, res_a2);
            for (size_t k = 0; k < 4; ++k) ASSERT_NEAR(res_a2[k], 1.0f, 1e-5f);
        }
        if (has_avx512) {
            float res_a5[4] = {0.0f};
            cosine_distance_1to4_avx512(q, zero_vec, zero_vec, zero_vec, zero_vec, res_a5);
            for (size_t k = 0; k < 4; ++k) ASSERT_NEAR(res_a5[k], 1.0f, 1e-5f);
        }
    }

    // Query is all zeros
    {
        float res_s[4] = {0.0f};
        cosine_distance_1to4_scalar(zero_vec, b0, b1, b2, b3, res_s);
        for (size_t k = 0; k < 4; ++k) ASSERT_NEAR(res_s[k], 1.0f, 1e-5f);

        if (has_avx2) {
            float res_a2[4] = {0.0f};
            cosine_distance_1to4_avx2(zero_vec, b0, b1, b2, b3, res_a2);
            for (size_t k = 0; k < 4; ++k) ASSERT_NEAR(res_a2[k], 1.0f, 1e-5f);
        }
        if (has_avx512) {
            float res_a5[4] = {0.0f};
            cosine_distance_1to4_avx512(zero_vec, b0, b1, b2, b3, res_a5);
            for (size_t k = 0; k < 4; ++k) ASSERT_NEAR(res_a5[k], 1.0f, 1e-5f);
        }
    }
}

TEST_CASE(Batch4CosineLargeMagnitudeNoOverflow) {
    const size_t dim = 128;
    std::vector<float, AlignedAllocator<float, 64>> q(dim, 1e10f);
    std::vector<float, AlignedAllocator<float, 64>> b0(dim, 1e10f);
    std::vector<float, AlignedAllocator<float, 64>> b1(dim, -1e10f);
    std::vector<float, AlignedAllocator<float, 64>> b2(dim, 1e10f);
    std::vector<float, AlignedAllocator<float, 64>> b3(dim, -1e10f);

    const SimdLevel supported = detect_supported_simd();
    const bool has_avx2 = (supported == SimdLevel::AVX2 || supported == SimdLevel::AVX512);
    const bool has_avx512 = (supported == SimdLevel::AVX512);

    float d_scalar[4] = {0.0f};
    cosine_distance_1to4_scalar(q, b0, b1, b2, b3, d_scalar);
    for (size_t j : {0, 2}) ASSERT_NEAR(d_scalar[j], 0.0f, 1e-4f);
    for (size_t j : {1, 3}) ASSERT_NEAR(d_scalar[j], 2.0f, 1e-4f);

    if (has_avx2) {
        float d_avx2[4] = {0.0f};
        cosine_distance_1to4_avx2(q, b0, b1, b2, b3, d_avx2);
        for (size_t j : {0, 2}) ASSERT_NEAR(d_avx2[j], 0.0f, 1e-4f);
        for (size_t j : {1, 3}) ASSERT_NEAR(d_avx2[j], 2.0f, 1e-4f);
    }

    if (has_avx512) {
        float d_avx512[4] = {0.0f};
        cosine_distance_1to4_avx512(q, b0, b1, b2, b3, d_avx512);
        for (size_t j : {0, 2}) ASSERT_NEAR(d_avx512[j], 0.0f, 1e-4f);
        for (size_t j : {1, 3}) ASSERT_NEAR(d_avx512[j], 2.0f, 1e-4f);
    }
}

TEST_CASE(Batch4MaskedLoadEdgeCases) {
    // Tests dimensions smaller than SIMD vector widths (1, 2, 3, 5, 7) and non-multiples (9, 15, 17, 33)
    const std::vector<size_t> small_dims = {1, 2, 3, 4, 5, 6, 7, 8, 9, 15, 16, 17, 31, 32, 33};
    SyntheticVectorGenerator gen(68024);

    const SimdLevel supported = detect_supported_simd();
    const bool has_avx2 = (supported == SimdLevel::AVX2 || supported == SimdLevel::AVX512);
    const bool has_avx512 = (supported == SimdLevel::AVX512);

    for (size_t dim : small_dims) {
        auto q = gen.generate_uniform(1, dim, -1.0f, 1.0f);
        auto b0 = gen.generate_uniform(1, dim, -1.0f, 1.0f);
        auto b1 = gen.generate_uniform(1, dim, -1.0f, 1.0f);
        auto b2 = gen.generate_uniform(1, dim, -1.0f, 1.0f);
        auto b3 = gen.generate_uniform(1, dim, -1.0f, 1.0f);

        float d_l2_s[4];
        l2_squared_1to4_scalar(q, b0, b1, b2, b3, d_l2_s);
        if (has_avx2) {
            float d_l2_a2[4];
            l2_squared_1to4_avx2(q, b0, b1, b2, b3, d_l2_a2);
            for (size_t j = 0; j < 4; ++j) {
                ASSERT_NEAR(d_l2_s[j], d_l2_a2[j], 1e-4f);
            }
        }
        if (has_avx512) {
            float d_l2_a5[4];
            l2_squared_1to4_avx512(q, b0, b1, b2, b3, d_l2_a5);
            for (size_t j = 0; j < 4; ++j) {
                ASSERT_NEAR(d_l2_s[j], d_l2_a5[j], 1e-4f);
            }
        }

        float d_dot_s[4];
        dot_product_1to4_scalar(q, b0, b1, b2, b3, d_dot_s);
        if (has_avx2) {
            float d_dot_a2[4];
            dot_product_1to4_avx2(q, b0, b1, b2, b3, d_dot_a2);
            for (size_t j = 0; j < 4; ++j) {
                ASSERT_NEAR(d_dot_s[j], d_dot_a2[j], 1e-4f);
            }
        }
        if (has_avx512) {
            float d_dot_a5[4];
            dot_product_1to4_avx512(q, b0, b1, b2, b3, d_dot_a5);
            for (size_t j = 0; j < 4; ++j) {
                ASSERT_NEAR(d_dot_s[j], d_dot_a5[j], 1e-4f);
            }
        }

        float d_cos_s[4];
        cosine_distance_1to4_scalar(q, b0, b1, b2, b3, d_cos_s);
        if (has_avx2) {
            float d_cos_a2[4];
            cosine_distance_1to4_avx2(q, b0, b1, b2, b3, d_cos_a2);
            for (size_t j = 0; j < 4; ++j) {
                ASSERT_NEAR(d_cos_s[j], d_cos_a2[j], 1e-4f);
            }
        }
        if (has_avx512) {
            float d_cos_a5[4];
            cosine_distance_1to4_avx512(q, b0, b1, b2, b3, d_cos_a5);
            for (size_t j = 0; j < 4; ++j) {
                ASSERT_NEAR(d_cos_s[j], d_cos_a5[j], 1e-4f);
            }
        }
    }
}

TEST_CASE(Batch4KernelDispatchResolution) {
    auto k_l2_auto = resolve_batch4_distance_kernel(MetricType::L2, SimdLevel::Auto);
    auto k_l2_scalar = resolve_batch4_distance_kernel(MetricType::L2, SimdLevel::Scalar);
    auto k_l2_avx2 = resolve_batch4_distance_kernel(MetricType::L2, SimdLevel::AVX2);
    auto k_l2_avx512 = resolve_batch4_distance_kernel(MetricType::L2, SimdLevel::AVX512);

    ASSERT_TRUE(k_l2_auto != nullptr);
    ASSERT_TRUE(k_l2_scalar == &l2_squared_1to4_scalar_kernel);
    ASSERT_TRUE(k_l2_avx2 == &l2_squared_1to4_avx2_kernel);
    ASSERT_TRUE(k_l2_avx512 == &l2_squared_1to4_avx512_kernel);

    auto k_cos_scalar = resolve_batch4_distance_kernel(MetricType::Cosine, SimdLevel::Scalar);
    auto k_cos_avx2 = resolve_batch4_distance_kernel(MetricType::Cosine, SimdLevel::AVX2);
    auto k_cos_avx512 = resolve_batch4_distance_kernel(MetricType::Cosine, SimdLevel::AVX512);
    ASSERT_TRUE(k_cos_scalar == &cosine_distance_1to4_scalar_kernel);
    ASSERT_TRUE(k_cos_avx2 == &cosine_distance_1to4_avx2_kernel);
    ASSERT_TRUE(k_cos_avx512 == &cosine_distance_1to4_avx512_kernel);

    auto k_dot_scalar = resolve_batch4_distance_kernel(MetricType::DotProduct, SimdLevel::Scalar);
    auto k_dot_avx2 = resolve_batch4_distance_kernel(MetricType::DotProduct, SimdLevel::AVX2);
    auto k_dot_avx512 = resolve_batch4_distance_kernel(MetricType::DotProduct, SimdLevel::AVX512);
    ASSERT_TRUE(k_dot_scalar == &dot_product_distance_1to4_scalar_kernel);
    ASSERT_TRUE(k_dot_avx2 == &dot_product_distance_1to4_avx2_kernel);
    ASSERT_TRUE(k_dot_avx512 == &dot_product_distance_1to4_avx512_kernel);
}

TEST_CASE(SoftwarePrefetchSanity) {
    const size_t dim = 128;
    std::vector<float, AlignedAllocator<float, 64>> v0(dim, 1.0f);
    std::vector<float, AlignedAllocator<float, 64>> v1(dim, 2.0f);
    std::vector<float, AlignedAllocator<float, 64>> v2(dim, 3.0f);
    std::vector<float, AlignedAllocator<float, 64>> v3(dim, 4.0f);

    // Call prefetch utilities across different hint levels to verify execution safety
    prefetch_line(v0.data(), PrefetchHint::T0);
    prefetch_line(v0.data(), PrefetchHint::T1);
    prefetch_line(v0.data(), PrefetchHint::T2);
    prefetch_line(v0.data(), PrefetchHint::NTA);

    prefetch_vector(v0.data(), dim, PrefetchHint::T0);
    prefetch_vector(v1.data(), dim, PrefetchHint::T1);

    prefetch_batch_4(v0.data(), v1.data(), v2.data(), v3.data(), dim, PrefetchHint::T0);

    const float* b_ptrs[4] = {v0.data(), v1.data(), v2.data(), v3.data()};
    prefetch_batch_4(b_ptrs, dim, PrefetchHint::T0);

    // Test null pointer and zero dimension robustness (must not fault or throw)
    prefetch_line(nullptr, PrefetchHint::T0);
    prefetch_vector(nullptr, dim, PrefetchHint::T0);
    prefetch_vector(v0.data(), 0, PrefetchHint::T0);
    prefetch_batch_4(nullptr, nullptr, nullptr, nullptr, dim, PrefetchHint::T0);
    prefetch_batch_4(v0.data(), v1.data(), v2.data(), v3.data(), 0, PrefetchHint::T0);
    prefetch_batch_4(nullptr, dim, PrefetchHint::T0);

    // Prefetches succeed without modifying data or throwing exceptions
    ASSERT_EQ(v0[0], 1.0f);
    ASSERT_EQ(v1[0], 2.0f);
    ASSERT_EQ(v2[0], 3.0f);
    ASSERT_EQ(v3[0], 4.0f);
}

TEST_CASE(ComputeDistance1To4Validation) {
    std::vector<float> q = {1.0f, 2.0f};
    std::vector<float> b0 = {1.0f, 2.0f};
    std::vector<float> b1 = {1.0f, 2.0f};
    std::vector<float> b2 = {1.0f, 2.0f};
    std::vector<float> b3_short = {1.0f};
    std::vector<float> empty;
    float dists[4] = {0.0f};

    // Null distances buffer must throw std::invalid_argument
    ASSERT_THROW(compute_distance_1to4(q, b0, b1, b2, b0, nullptr, MetricType::L2), std::invalid_argument);

    // Dimension mismatch must throw std::invalid_argument
    ASSERT_THROW(compute_distance_1to4(q, b0, b1, b2, b3_short, dists, MetricType::L2), std::invalid_argument);
    ASSERT_THROW(compute_distance_1to4(empty, b0, b1, b2, b0, dists, MetricType::L2), std::invalid_argument);

    // Raw pointer array validations: null pointers and zero dimension
    const float* const ptrs[4] = {b0.data(), b1.data(), b2.data(), b0.data()};
    ASSERT_THROW(compute_distance_1to4(q.data(), ptrs, 0, dists, MetricType::L2), std::invalid_argument);
    ASSERT_THROW(compute_distance_1to4(q.data(), ptrs, 2, nullptr, MetricType::L2), std::invalid_argument);
    ASSERT_THROW(compute_distance_1to4(nullptr, ptrs, 2, dists, MetricType::L2), std::invalid_argument);
    ASSERT_THROW(compute_distance_1to4(q.data(), nullptr, 2, dists, MetricType::L2), std::invalid_argument);

    const float* const null_ptrs[4] = {b0.data(), nullptr, b2.data(), b0.data()};
    ASSERT_THROW(compute_distance_1to4(q.data(), null_ptrs, 2, dists, MetricType::L2), std::invalid_argument);

    // Valid call
    std::vector<float> b3 = {4.0f, 6.0f};
    compute_distance_1to4(q, b0, b1, b2, b3, dists, MetricType::L2);
    ASSERT_NEAR(dists[0], 0.0f, 1e-5f);
    ASSERT_NEAR(dists[1], 0.0f, 1e-5f);
    ASSERT_NEAR(dists[2], 0.0f, 1e-5f);
    ASSERT_NEAR(dists[3], 25.0f, 1e-5f);

    // Test dot_product_distance_1to4 span wrappers
    const SimdLevel supported = detect_supported_simd();
    const bool has_avx2 = (supported == SimdLevel::AVX2 || supported == SimdLevel::AVX512);
    const bool has_avx512 = (supported == SimdLevel::AVX512);

    float dp_dists[4] = {0.0f};
    dot_product_distance_1to4_scalar(q, b0, b1, b2, b3, dp_dists);
    ASSERT_NEAR(dp_dists[3], -16.0f, 1e-5f);

    if (has_avx2) {
        float dp_dists_avx2[4] = {0.0f};
        dot_product_distance_1to4_avx2(q, b0, b1, b2, b3, dp_dists_avx2);
        ASSERT_NEAR(dp_dists_avx2[3], -16.0f, 1e-5f);
    }
    if (has_avx512) {
        float dp_dists_avx512[4] = {0.0f};
        dot_product_distance_1to4_avx512(q, b0, b1, b2, b3, dp_dists_avx512);
        ASSERT_NEAR(dp_dists_avx512[3], -16.0f, 1e-5f);
    }
}

TEST_CASE(Batch4NonContiguousMemoryValidation) {
    const size_t dim = 65;
    SyntheticVectorGenerator gen(9876);
    auto q = gen.generate_uniform(1, dim, -1.0f, 1.0f);
    auto b0 = gen.generate_uniform(1, dim, -1.0f, 1.0f);
    auto b1 = gen.generate_uniform(1, dim, -1.0f, 1.0f);
    auto b2 = gen.generate_uniform(1, dim, -1.0f, 1.0f);
    auto b3 = gen.generate_uniform(1, dim, -1.0f, 1.0f);

    float d_batch[4] = {0.0f};
    compute_distance_1to4(q, b0, b1, b2, b3, d_batch, MetricType::L2);

    ASSERT_NEAR(d_batch[0], compute_distance(q, b0, MetricType::L2), 1e-4f);
    ASSERT_NEAR(d_batch[1], compute_distance(q, b1, MetricType::L2), 1e-4f);
    ASSERT_NEAR(d_batch[2], compute_distance(q, b2, MetricType::L2), 1e-4f);
    ASSERT_NEAR(d_batch[3], compute_distance(q, b3, MetricType::L2), 1e-4f);
}

} // namespace hnsw::test

int main() {
    return hnsw::test::run_all_tests();
}
