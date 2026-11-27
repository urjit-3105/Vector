#include "test_framework.hpp"
#include "hnsw/synthetic.hpp"

#include <cmath>

namespace hnsw::test {

TEST_CASE(SyntheticDeterminism) {
    SyntheticVectorGenerator gen1(1234);
    SyntheticVectorGenerator gen2(1234);

    auto v1 = gen1.generate_uniform(10, 64, -1.0f, 1.0f);
    auto v2 = gen2.generate_uniform(10, 64, -1.0f, 1.0f);

    ASSERT_EQ(v1.size(), v2.size());
    for (size_t i = 0; i < v1.size(); ++i) {
        ASSERT_EQ(v1[i], v2[i]);
    }
}

TEST_CASE(SyntheticUniformBounds) {
    SyntheticVectorGenerator gen(555);
    const float min_v = -3.5f;
    const float max_v = 7.2f;
    auto data = gen.generate_uniform(100, 32, min_v, max_v);

    for (float val : data) {
        ASSERT_TRUE(val >= min_v);
        ASSERT_TRUE(val <= max_v);
    }
}

TEST_CASE(SyntheticUnitSphereNorm) {
    SyntheticVectorGenerator gen(444);
    const size_t count = 50;
    const size_t dim = 128;
    auto data = gen.generate_unit_sphere(count, dim);

    for (size_t i = 0; i < count; ++i) {
        float sum_sq = 0.0f;
        for (size_t d = 0; d < dim; ++d) {
            float val = data[i * dim + d];
            sum_sq += val * val;
        }
        float norm = std::sqrt(sum_sq);
        ASSERT_NEAR(norm, 1.0f, 1e-4f);
    }
}

TEST_CASE(SyntheticGaussianClusters) {
    SyntheticVectorGenerator gen(333);
    const size_t count = 100;
    const size_t dim = 64;
    auto data = gen.generate_gaussian_clusters(count, dim, 3, 0.05f);

    ASSERT_EQ(data.size(), count * dim);
    // Check that values are finite and within reasonable bounds
    for (float val : data) {
        ASSERT_TRUE(!std::isnan(val) && !std::isinf(val));
    }
}

TEST_CASE(SyntheticEdgeCases) {
    SyntheticVectorGenerator gen(222);
    const size_t dim = 32;
    auto data = gen.generate_edge_cases(dim);

    ASSERT_EQ(data.size(), 8 * dim);

    // Case 0: All zeros
    for (size_t d = 0; d < dim; ++d) {
        ASSERT_EQ(data[0 * dim + d], 0.0f);
    }

    // Case 1: All ones
    for (size_t d = 0; d < dim; ++d) {
        ASSERT_EQ(data[1 * dim + d], 1.0f);
    }

    // Case 3: Unit impulse at 0
    ASSERT_EQ(data[3 * dim + 0], 1.0f);
    ASSERT_EQ(data[3 * dim + 1], 0.0f);

    // Dimension 0 must throw invalid_argument
    ASSERT_THROW(gen.generate_edge_cases(0), std::invalid_argument);
}

} // namespace hnsw::test

int main() {
    return hnsw::test::run_all_tests();
}
