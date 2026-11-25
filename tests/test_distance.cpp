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

    for (size_t dim : dims) {
        auto vec = gen.generate_uniform(1, dim, -2.0f, 2.0f);
        float d_scalar = l2_squared_scalar(vec, vec);
        float d_avx2   = l2_squared_avx2(vec, vec);
        float d_avx512 = l2_squared_avx512(vec, vec);

        ASSERT_NEAR(d_scalar, 0.0f, 1e-6f);
        ASSERT_NEAR(d_avx2, 0.0f, 1e-6f);
        ASSERT_NEAR(d_avx512, 0.0f, 1e-6f);
    }
}

TEST_CASE(L2DistanceSymmetry) {
    const std::vector<size_t> dims = {1, 3, 7, 8, 16, 64, 128, 768};
    SyntheticVectorGenerator gen(54321);

    for (size_t dim : dims) {
        auto data = gen.generate_uniform(2, dim, -10.0f, 10.0f);
        std::span<const float> u(&data[0], dim);
        std::span<const float> v(&data[dim], dim);

        float d_uv_scalar = l2_squared_scalar(u, v);
        float d_vu_scalar = l2_squared_scalar(v, u);
        ASSERT_NEAR(d_uv_scalar, d_vu_scalar, 1e-6f);

        float d_uv_avx2 = l2_squared_avx2(u, v);
        float d_vu_avx2 = l2_squared_avx2(v, u);
        ASSERT_NEAR(d_uv_avx2, d_vu_avx2, 1e-6f);

        float d_uv_avx512 = l2_squared_avx512(u, v);
        float d_vu_avx512 = l2_squared_avx512(v, u);
        ASSERT_NEAR(d_uv_avx512, d_vu_avx512, 1e-6f);
    }
}

TEST_CASE(L2DistanceScalarVsSimdParity) {
    const std::vector<size_t> dims = {1, 2, 3, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129, 300, 768, 1536};
    SyntheticVectorGenerator gen(999);

    for (size_t dim : dims) {
        auto data = gen.generate_uniform(2, dim, -5.0f, 5.0f);
        std::span<const float> u(&data[0], dim);
        std::span<const float> v(&data[dim], dim);

        float d_scalar = l2_squared_scalar(u, v);
        float d_avx2   = l2_squared_avx2(u, v);
        float d_avx512 = l2_squared_avx512(u, v);

        float tol = std::max(1e-4f, d_scalar * 1e-5f);
        ASSERT_NEAR(d_scalar, d_avx2, tol);
        ASSERT_NEAR(d_scalar, d_avx512, tol);
    }
}

TEST_CASE(DotProductScalarVsSimdParity) {
    const std::vector<size_t> dims = {1, 3, 7, 8, 15, 16, 31, 64, 127, 128, 768, 1536};
    SyntheticVectorGenerator gen(888);

    for (size_t dim : dims) {
        auto data = gen.generate_uniform(2, dim, -3.0f, 3.0f);
        std::span<const float> u(&data[0], dim);
        std::span<const float> v(&data[dim], dim);

        float dot_scalar = dot_product_scalar(u, v);
        float dot_avx2   = dot_product_avx2(u, v);
        float dot_avx512 = dot_product_avx512(u, v);

        float tol = std::max(1e-4f, std::abs(dot_scalar) * 1e-5f);
        ASSERT_NEAR(dot_scalar, dot_avx2, tol);
        ASSERT_NEAR(dot_scalar, dot_avx512, tol);

        float dist_scalar = dot_product_distance_scalar(u, v);
        float dist_avx2   = dot_product_distance_avx2(u, v);
        float dist_avx512 = dot_product_distance_avx512(u, v);

        ASSERT_NEAR(dist_scalar, -dot_scalar, 1e-6f);
        ASSERT_NEAR(dist_avx2, -dot_avx2, 1e-6f);
        ASSERT_NEAR(dist_avx512, -dot_avx512, 1e-6f);
    }
}

TEST_CASE(CosineDistanceProperties) {
    const size_t dim = 128;
    SyntheticVectorGenerator gen(777);

    // 1. Identical vectors: cosine distance should be 0
    auto u_data = gen.generate_unit_sphere(1, dim);
    std::span<const float> u(u_data.data(), dim);
    ASSERT_NEAR(cosine_distance_scalar(u, u), 0.0f, 1e-5f);
    ASSERT_NEAR(cosine_distance_avx2(u, u), 0.0f, 1e-5f);
    ASSERT_NEAR(cosine_distance_avx512(u, u), 0.0f, 1e-5f);

    // 2. Opposite vectors: cosine distance should be 2.0
    std::vector<float, AlignedAllocator<float, 64>> neg_u(dim);
    for (size_t d = 0; d < dim; ++d) {
        neg_u[d] = -u[d];
    }
    ASSERT_NEAR(cosine_distance_scalar(u, neg_u), 2.0f, 1e-5f);
    ASSERT_NEAR(cosine_distance_avx2(u, neg_u), 2.0f, 1e-5f);
    ASSERT_NEAR(cosine_distance_avx512(u, neg_u), 2.0f, 1e-5f);

    // 3. Orthogonal vectors: cosine distance should be 1.0
    std::vector<float, AlignedAllocator<float, 64>> e0(dim, 0.0f);
    std::vector<float, AlignedAllocator<float, 64>> e1(dim, 0.0f);
    e0[0] = 1.0f;
    e1[1] = 1.0f;
    ASSERT_NEAR(cosine_distance_scalar(e0, e1), 1.0f, 1e-6f);
    ASSERT_NEAR(cosine_distance_avx2(e0, e1), 1.0f, 1e-6f);
    ASSERT_NEAR(cosine_distance_avx512(e0, e1), 1.0f, 1e-6f);

    // 4. Zero vectors: guarded by epsilon band, must return 1.0f without NaN or crash
    std::vector<float, AlignedAllocator<float, 64>> zero_vec(dim, 0.0f);
    ASSERT_NEAR(cosine_distance_scalar(zero_vec, u), 1.0f, 1e-6f);
    ASSERT_NEAR(cosine_distance_avx2(zero_vec, u), 1.0f, 1e-6f);
    ASSERT_NEAR(cosine_distance_avx512(zero_vec, u), 1.0f, 1e-6f);
    ASSERT_NEAR(cosine_distance_scalar(zero_vec, zero_vec), 1.0f, 1e-6f);
    ASSERT_NEAR(cosine_distance_avx2(zero_vec, zero_vec), 1.0f, 1e-6f);
    ASSERT_NEAR(cosine_distance_avx512(zero_vec, zero_vec), 1.0f, 1e-6f);
}

TEST_CASE(CosineDistanceScalarVsSimdParity) {
    const std::vector<size_t> dims = {1, 3, 7, 8, 15, 16, 31, 64, 127, 128, 768, 1536};
    SyntheticVectorGenerator gen(666);

    for (size_t dim : dims) {
        auto data = gen.generate_uniform(2, dim, -2.0f, 2.0f);
        std::span<const float> u(&data[0], dim);
        std::span<const float> v(&data[dim], dim);

        float cos_scalar = cosine_distance_scalar(u, v);
        float cos_avx2   = cosine_distance_avx2(u, v);
        float cos_avx512 = cosine_distance_avx512(u, v);

        ASSERT_TRUE(cos_scalar >= 0.0f && cos_scalar <= 2.0f);
        ASSERT_TRUE(cos_avx2 >= 0.0f && cos_avx2 <= 2.0f);
        ASSERT_TRUE(cos_avx512 >= 0.0f && cos_avx512 <= 2.0f);

        ASSERT_NEAR(cos_scalar, cos_avx2, 1e-4f);
        ASSERT_NEAR(cos_scalar, cos_avx512, 1e-4f);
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

} // namespace hnsw::test

int main() {
    return hnsw::test::run_all_tests();
}
