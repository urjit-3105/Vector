#include "test_framework.hpp"
#include "hnsw/flat_index.hpp"
#include "hnsw/synthetic.hpp"

#include <vector>
#include <algorithm>
#include <cmath>

namespace hnsw::test {

TEST_CASE(FlatIndexDimensionValidation) {
    ASSERT_THROW(FlatIndex(0, MetricType::L2), std::invalid_argument);

    FlatIndex index(128, MetricType::L2);
    ASSERT_EQ(index.dimension(), 128);
    ASSERT_EQ(index.size(), 0);

    std::vector<float> wrong_dim_vec(64, 1.0f);
    ASSERT_THROW(index.add(1, wrong_dim_vec), std::invalid_argument);

    std::vector<float> correct_vec(128, 1.0f);
    index.add(1, correct_vec);
    ASSERT_EQ(index.size(), 1);

    ASSERT_THROW(index.search(wrong_dim_vec, 5), std::invalid_argument);
}

TEST_CASE(FlatIndexDuplicateIdHandling) {
    FlatIndex index(64, MetricType::L2);
    std::vector<float> vec(64, 0.5f);

    index.add(42, vec);
    ASSERT_TRUE(index.contains(42));
    ASSERT_FALSE(index.contains(43));

    ASSERT_THROW(index.add(42, vec), std::runtime_error);
}

TEST_CASE(FlatIndexVectorRetrieval) {
    FlatIndex index(32, MetricType::L2);
    SyntheticVectorGenerator gen(111);

    auto data = gen.generate_uniform(1, 32, -1.0f, 1.0f);
    index.add(100, data);

    auto retrieved = index.get_vector(100);
    ASSERT_EQ(retrieved.size(), 32);
    for (size_t d = 0; d < 32; ++d) {
        ASSERT_EQ(retrieved[d], data[d]);
    }

    ASSERT_THROW(index.get_vector(999), std::out_of_range);
}

TEST_CASE(FlatIndexEmptyAndBoundarySearches) {
    FlatIndex index(16, MetricType::L2);
    std::vector<float> query(16, 0.0f);

    // Search on empty index
    auto res_empty = index.search(query, 10);
    ASSERT_TRUE(res_empty.empty());

    // Search with k = 0
    std::vector<float> v(16, 1.0f);
    index.add(1, v);
    auto res_k0 = index.search(query, 0);
    ASSERT_TRUE(res_k0.empty());

    // Search with k > N
    auto res_k_large = index.search(query, 10);
    ASSERT_EQ(res_k_large.size(), 1);
    ASSERT_EQ(res_k_large[0].id, 1);
}

TEST_CASE(FlatIndexExactRecallL2) {
    const size_t dimension = 128;
    const size_t num_vectors = 500;
    const size_t num_queries = 10;
    const size_t k = 10;

    SyntheticVectorGenerator gen(42);
    auto raw_vectors = gen.generate_uniform(num_vectors, dimension, -2.0f, 2.0f);

    FlatIndex index(dimension, MetricType::L2, SimdLevel::AVX2);
    for (size_t i = 0; i < num_vectors; ++i) {
        index.add(static_cast<VectorId>(i + 1), std::span<const float>(&raw_vectors[i * dimension], dimension));
    }
    ASSERT_EQ(index.size(), num_vectors);

    auto queries = gen.generate_uniform(num_queries, dimension, -2.0f, 2.0f);

    for (size_t q = 0; q < num_queries; ++q) {
        std::span<const float> query(&queries[q * dimension], dimension);

        // Ground-truth exhaustive scan with naive sort
        std::vector<SearchResult> ground_truth;
        ground_truth.reserve(num_vectors);
        for (size_t i = 0; i < num_vectors; ++i) {
            std::span<const float> target(&raw_vectors[i * dimension], dimension);
            float dist = l2_squared_scalar(query, target);
            ground_truth.push_back({static_cast<VectorId>(i + 1), dist});
        }
        std::sort(ground_truth.begin(), ground_truth.end(), [](const SearchResult& a, const SearchResult& b) {
            return a.distance < b.distance;
        });

        // Search with FlatIndex
        auto results = index.search(query, k);
        ASSERT_EQ(results.size(), k);

        // Verify top-k exact match
        for (size_t r = 0; r < k; ++r) {
            ASSERT_EQ(results[r].id, ground_truth[r].id);
            ASSERT_NEAR(results[r].distance, ground_truth[r].distance, 1e-4f);
        }
    }
}

TEST_CASE(FlatIndexExactRecallCosine) {
    const size_t dimension = 64;
    const size_t num_vectors = 300;
    const size_t num_queries = 5;
    const size_t k = 8;

    SyntheticVectorGenerator gen(777);
    auto raw_vectors = gen.generate_unit_sphere(num_vectors, dimension);

    FlatIndex index(dimension, MetricType::Cosine, SimdLevel::AVX2);
    for (size_t i = 0; i < num_vectors; ++i) {
        index.add(static_cast<VectorId>(i + 1), std::span<const float>(&raw_vectors[i * dimension], dimension));
    }

    auto queries = gen.generate_unit_sphere(num_queries, dimension);

    for (size_t q = 0; q < num_queries; ++q) {
        std::span<const float> query(&queries[q * dimension], dimension);

        std::vector<SearchResult> ground_truth;
        ground_truth.reserve(num_vectors);
        for (size_t i = 0; i < num_vectors; ++i) {
            std::span<const float> target(&raw_vectors[i * dimension], dimension);
            float dist = cosine_distance_scalar(query, target);
            ground_truth.push_back({static_cast<VectorId>(i + 1), dist});
        }
        std::sort(ground_truth.begin(), ground_truth.end(), [](const SearchResult& a, const SearchResult& b) {
            return a.distance < b.distance;
        });

        auto results = index.search(query, k);
        ASSERT_EQ(results.size(), k);

        for (size_t r = 0; r < k; ++r) {
            ASSERT_EQ(results[r].id, ground_truth[r].id);
            ASSERT_NEAR(results[r].distance, ground_truth[r].distance, 1e-4f);
        }
    }
}

TEST_CASE(FlatIndexExactRecallDotProduct) {
    const size_t dimension = 64;
    const size_t num_vectors = 300;
    const size_t num_queries = 5;
    const size_t k = 8;

    SyntheticVectorGenerator gen(888);
    auto raw_vectors = gen.generate_uniform(num_vectors, dimension, -1.0f, 1.0f);

    FlatIndex index(dimension, MetricType::DotProduct, SimdLevel::AVX2);
    for (size_t i = 0; i < num_vectors; ++i) {
        index.add(static_cast<VectorId>(i + 1), std::span<const float>(&raw_vectors[i * dimension], dimension));
    }

    auto queries = gen.generate_uniform(num_queries, dimension, -1.0f, 1.0f);

    for (size_t q = 0; q < num_queries; ++q) {
        std::span<const float> query(&queries[q * dimension], dimension);

        std::vector<SearchResult> ground_truth;
        ground_truth.reserve(num_vectors);
        for (size_t i = 0; i < num_vectors; ++i) {
            std::span<const float> target(&raw_vectors[i * dimension], dimension);
            float dist = dot_product_distance_scalar(query, target);
            ground_truth.push_back({static_cast<VectorId>(i + 1), dist});
        }
        std::sort(ground_truth.begin(), ground_truth.end(), [](const SearchResult& a, const SearchResult& b) {
            return a.distance < b.distance;
        });

        auto results = index.search(query, k);
        ASSERT_EQ(results.size(), k);

        for (size_t r = 0; r < k; ++r) {
            ASSERT_EQ(results[r].id, ground_truth[r].id);
            ASSERT_NEAR(results[r].distance, ground_truth[r].distance, 1e-4f);
        }
    }
}

TEST_CASE(FlatIndexBatchOperations) {
    const size_t dimension = 32;
    const size_t count = 50;

    SyntheticVectorGenerator gen(333);
    auto data = gen.generate_uniform(count, dimension);

    std::vector<VectorId> ids(count);
    for (size_t i = 0; i < count; ++i) {
        ids[i] = static_cast<VectorId>(i + 10);
    }

    FlatIndex index(dimension, MetricType::L2);
    index.add_batch(ids, data);
    ASSERT_EQ(index.size(), count);

    // Test batch search
    const size_t num_queries = 4;
    auto queries = gen.generate_uniform(num_queries, dimension);
    auto batch_results = index.search_batch(queries, num_queries, 5);

    ASSERT_EQ(batch_results.size(), num_queries);
    for (size_t q = 0; q < num_queries; ++q) {
        auto single_result = index.search(std::span(queries).subspan(q * dimension, dimension), 5);
        ASSERT_EQ(batch_results[q].size(), single_result.size());
        for (size_t r = 0; r < single_result.size(); ++r) {
            ASSERT_EQ(batch_results[q][r].id, single_result[r].id);
            ASSERT_NEAR(batch_results[q][r].distance, single_result[r].distance, 1e-6f);
        }
    }
}

TEST_CASE(FlatIndexClearAndReuse) {
    FlatIndex index(16, MetricType::L2);
    std::vector<float> v1(16, 1.0f);
    std::vector<float> v2(16, 2.0f);

    index.add(1, v1);
    index.add(2, v2);
    ASSERT_EQ(index.size(), 2);

    index.clear();
    ASSERT_EQ(index.size(), 0);
    ASSERT_FALSE(index.contains(1));
    ASSERT_FALSE(index.contains(2));

    index.add(10, v2);
    ASSERT_EQ(index.size(), 1);
    ASSERT_TRUE(index.contains(10));
}

TEST_CASE(SearchResultOrderingAndTieBreaking) {
    SearchResult r1{99, 0.1f};
    SearchResult r2{1, 0.9f};
    ASSERT_TRUE(r1 < r2);
    ASSERT_FALSE(r2 < r1);

    // Tie breaking by ID when distances are identical
    SearchResult r3{5, 1.0f};
    SearchResult r4{10, 1.0f};
    ASSERT_TRUE(r3 < r4);
    ASSERT_FALSE(r4 < r3);
    ASSERT_FALSE(r3 == r4);

    SearchResult r5{5, 1.0f};
    ASSERT_TRUE(r3 == r5);
}

TEST_CASE(FlatIndexPoisonVectorRejection) {
    FlatIndex index(16, MetricType::L2);
    std::vector<float> nan_vec(16, 1.0f);
    nan_vec[5] = std::numeric_limits<float>::quiet_NaN();

    std::vector<float> inf_vec(16, 1.0f);
    inf_vec[3] = std::numeric_limits<float>::infinity();

    ASSERT_THROW(index.add(1, nan_vec), std::invalid_argument);
    ASSERT_THROW(index.add(2, inf_vec), std::invalid_argument);
    ASSERT_EQ(index.size(), 0);

    std::vector<float> valid_vec(16, 2.0f);
    index.add(10, valid_vec);
    ASSERT_EQ(index.size(), 1);

    ASSERT_THROW(index.search(nan_vec, 5), std::invalid_argument);
    ASSERT_THROW(index.search(inf_vec, 5), std::invalid_argument);
}

TEST_CASE(FlatIndexTieBreakingDeterminism) {
    FlatIndex index(4, MetricType::L2);
    // Add 4 vectors equidistant to origin (0, 0, 0, 0)
    std::vector<float> v1 = {1.0f, 0.0f, 0.0f, 0.0f}; // id 40
    std::vector<float> v2 = {0.0f, 1.0f, 0.0f, 0.0f}; // id 20
    std::vector<float> v3 = {0.0f, 0.0f, 1.0f, 0.0f}; // id 30
    std::vector<float> v4 = {0.0f, 0.0f, 0.0f, 1.0f}; // id 10

    index.add(40, v1);
    index.add(20, v2);
    index.add(30, v3);
    index.add(10, v4);

    std::vector<float> query = {0.0f, 0.0f, 0.0f, 0.0f};
    
    // Test N <= k branch (k=4)
    auto res_all = index.search(query, 4);
    ASSERT_EQ(res_all.size(), 4);
    ASSERT_EQ(res_all[0].id, 10);
    ASSERT_EQ(res_all[1].id, 20);
    ASSERT_EQ(res_all[2].id, 30);
    ASSERT_EQ(res_all[3].id, 40);

    // Test N > k heap branch (k=2)
    auto res_top2 = index.search(query, 2);
    ASSERT_EQ(res_top2.size(), 2);
    ASSERT_EQ(res_top2[0].id, 10);
    ASSERT_EQ(res_top2[1].id, 20);
}

TEST_CASE(FlatIndexOddDimensionExactRecall) {
    // Tests odd dimension D=65 with masked remainder load across Scalar, AVX2, and AVX-512
    const size_t dimension = 65;
    const size_t num_vectors = 80;
    const size_t k = 7;

    SyntheticVectorGenerator gen(13579);
    auto raw_vectors = gen.generate_uniform(num_vectors, dimension, -2.0f, 2.0f);
    auto query = gen.generate_uniform(1, dimension, -2.0f, 2.0f);

    // Compute ground-truth using 1-to-1 scalar reference
    std::vector<SearchResult> ground_truth;
    ground_truth.reserve(num_vectors);
    for (size_t i = 0; i < num_vectors; ++i) {
        std::span<const float> target(&raw_vectors[i * dimension], dimension);
        float dist = l2_squared_scalar(query, target);
        ground_truth.push_back({static_cast<VectorId>(i + 1), dist});
    }
    std::sort(ground_truth.begin(), ground_truth.end());

    const SimdLevel supported = detect_supported_simd();
    std::vector<SimdLevel> levels_to_test = {SimdLevel::Scalar};
    if (supported == SimdLevel::AVX2 || supported == SimdLevel::AVX512) {
        levels_to_test.push_back(SimdLevel::AVX2);
    }
    if (supported == SimdLevel::AVX512) {
        levels_to_test.push_back(SimdLevel::AVX512);
    }

    for (SimdLevel level : levels_to_test) {
        FlatIndex index(dimension, MetricType::L2, level);
        for (size_t i = 0; i < num_vectors; ++i) {
            index.add(static_cast<VectorId>(i + 1), std::span<const float>(&raw_vectors[i * dimension], dimension));
        }

        // Test N > k path
        auto results_topk = index.search(query, k);
        ASSERT_EQ(results_topk.size(), k);
        for (size_t r = 0; r < k; ++r) {
            ASSERT_EQ(results_topk[r].id, ground_truth[r].id);
            ASSERT_NEAR(results_topk[r].distance, ground_truth[r].distance, 1e-4f);
        }

        // Test N <= k path
        auto results_all = index.search(query, num_vectors + 5);
        ASSERT_EQ(results_all.size(), num_vectors);
        for (size_t r = 0; r < num_vectors; ++r) {
            ASSERT_EQ(results_all[r].id, ground_truth[r].id);
            ASSERT_NEAR(results_all[r].distance, ground_truth[r].distance, 1e-4f);
        }
    }
}

} // namespace hnsw::test

int main() {
    return hnsw::test::run_all_tests();
}
