#include "test_framework.hpp"
#include "hnsw/quantization.hpp"
#include "hnsw/flat_index.hpp"
#include "hnsw/flat_index_sq8.hpp"
#include "hnsw/hnsw_index_sq8.hpp"
#include "hnsw/dataset_loader.hpp"
#include "hnsw/synthetic.hpp"

#include <vector>
#include <cmath>
#include <limits>
#include <unordered_set>
#include <numeric>
#include <filesystem>
#include <algorithm>

using namespace hnsw;

// =============================================================================
// Helper Functions
// =============================================================================

static float compute_relative_l2_error(const float* orig, const float* rec, size_t dim) {
    double diff_sq = 0.0;
    double orig_sq = 0.0;
    for (size_t i = 0; i < dim; ++i) {
        const double d = static_cast<double>(orig[i]) - static_cast<double>(rec[i]);
        diff_sq += d * d;
        orig_sq += static_cast<double>(orig[i]) * static_cast<double>(orig[i]);
    }
    if (orig_sq <= 0.0) {
        return static_cast<float>(std::sqrt(diff_sq));
    }
    return static_cast<float>(std::sqrt(diff_sq / orig_sq));
}

// =============================================================================
// 1. Quantize and Dequantize Reconstruction Error Bounds (< 1%)
// =============================================================================

TEST_CASE(test_quantize_dequantize_reconstruction_uniform) {
    SyntheticVectorGenerator gen(42);
    const std::vector<size_t> dims = {32, 64, 128, 256, 768};

    for (size_t dim : dims) {
        const size_t num_vectors = 50;
        auto data = gen.generate_uniform(num_vectors, dim, -2.0f, 3.0f);

        for (size_t v = 0; v < num_vectors; ++v) {
            std::span<const float> orig(&data[v * dim], dim);

            // Scalar quantize & dequantize
            auto q_scalar = quantize_vector(orig, SimdLevel::Scalar);
            auto rec_scalar = dequantize_vector(q_scalar.view(), SimdLevel::Scalar);

            const float rel_err_scalar = compute_relative_l2_error(orig.data(), rec_scalar.data(), dim);
            ASSERT_TRUE(rel_err_scalar < 0.01f); // Relative error < 1%

            // AVX2 quantize & dequantize
            auto q_avx2 = quantize_vector(orig, SimdLevel::AVX2);
            auto rec_avx2 = dequantize_vector(q_avx2.view(), SimdLevel::AVX2);

            const float rel_err_avx2 = compute_relative_l2_error(orig.data(), rec_avx2.data(), dim);
            ASSERT_TRUE(rel_err_avx2 < 0.01f); // Relative error < 1%

            // AVX2 and Scalar reconstruction parity
            for (size_t i = 0; i < dim; ++i) {
                ASSERT_NEAR(rec_avx2[i], rec_scalar[i], 1e-4f);
            }
        }
    }
}

TEST_CASE(test_quantize_dequantize_reconstruction_gaussian) {
    SyntheticVectorGenerator gen(1337);
    const size_t dim = 128;
    const size_t num_vectors = 100;
    auto data = gen.generate_gaussian_clusters(num_vectors, dim, 1, 1.0f);

    for (size_t v = 0; v < num_vectors; ++v) {
        std::span<const float> orig(&data[v * dim], dim);
        auto q = quantize_vector(orig, SimdLevel::AVX2);
        auto rec = dequantize_vector(q.view(), SimdLevel::AVX2);

        const float rel_err = compute_relative_l2_error(orig.data(), rec.data(), dim);
        ASSERT_TRUE(rel_err < 0.01f); // Relative error < 1%
    }
}

// =============================================================================
// 2. Edge Cases: Constant, Zero, Extreme, Odd Dim, Null, NaN/Inf
// =============================================================================

TEST_CASE(test_quantize_edge_case_constant_vector) {
    const size_t dim = 128;
    std::vector<float> vec(dim, 42.5f);

    auto q = quantize_vector(vec);
    ASSERT_EQ(q.scale, 0.0f);
    ASSERT_EQ(q.offset, 42.5f);
    for (size_t i = 0; i < dim; ++i) {
        ASSERT_EQ(q.codes[i], 0);
    }

    auto rec = dequantize_vector(q.view());
    for (size_t i = 0; i < dim; ++i) {
        ASSERT_EQ(rec[i], 42.5f);
    }
}

TEST_CASE(test_quantize_edge_case_all_zero_vector) {
    const size_t dim = 128;
    std::vector<float> vec(dim, 0.0f);

    auto q = quantize_vector(vec);
    ASSERT_EQ(q.scale, 0.0f);
    ASSERT_EQ(q.offset, 0.0f);
    for (size_t i = 0; i < dim; ++i) {
        ASSERT_EQ(q.codes[i], 0);
    }

    auto rec = dequantize_vector(q.view());
    for (size_t i = 0; i < dim; ++i) {
        ASSERT_EQ(rec[i], 0.0f);
    }
}

TEST_CASE(test_quantize_edge_case_extreme_magnitudes) {
    const size_t dim = 64;

    // Very large magnitudes
    std::vector<float> huge_vec(dim);
    for (size_t i = 0; i < dim; ++i) {
        huge_vec[i] = 1.0e6f + static_cast<float>(i) * 1.0e4f;
    }
    auto q_huge = quantize_vector(huge_vec);
    auto rec_huge = dequantize_vector(q_huge.view());
    float rel_err_huge = compute_relative_l2_error(huge_vec.data(), rec_huge.data(), dim);
    ASSERT_TRUE(rel_err_huge < 0.01f);

    // Very small magnitudes
    std::vector<float> tiny_vec(dim);
    for (size_t i = 0; i < dim; ++i) {
        tiny_vec[i] = 1.0e-6f + static_cast<float>(i) * 1.0e-8f;
    }
    auto q_tiny = quantize_vector(tiny_vec);
    auto rec_tiny = dequantize_vector(q_tiny.view());
    float rel_err_tiny = compute_relative_l2_error(tiny_vec.data(), rec_tiny.data(), dim);
    ASSERT_TRUE(rel_err_tiny < 0.01f);

    // Extreme dynamic range where max - min overflows float (> 3.4e38)
    std::vector<float> max_overflow_vec(dim);
    max_overflow_vec[0] = 2.0e38f;
    max_overflow_vec[1] = -2.0e38f;
    for (size_t i = 2; i < dim; ++i) {
        max_overflow_vec[i] = (static_cast<float>(i) / static_cast<float>(dim)) * 1.0e38f;
    }
    // Quantize and dequantize extreme float range [ -2e38, +2e38 ]
    auto q_overflow_s = quantize_vector(max_overflow_vec, SimdLevel::Scalar);
    auto rec_overflow_s = dequantize_vector(q_overflow_s.view(), SimdLevel::Scalar);
    float rel_err_overflow_s = compute_relative_l2_error(max_overflow_vec.data(), rec_overflow_s.data(), dim);
    ASSERT_TRUE(rel_err_overflow_s < 0.01f);

    auto q_overflow_a = quantize_vector(max_overflow_vec, SimdLevel::AVX2);
    auto rec_overflow_a = dequantize_vector(q_overflow_a.view(), SimdLevel::AVX2);
    float rel_err_overflow_a = compute_relative_l2_error(max_overflow_vec.data(), rec_overflow_a.data(), dim);
    ASSERT_TRUE(rel_err_overflow_a < 0.01f);

    // Extreme range where L2 squared distance fits within float (< 1.8e19)
    std::vector<float> large_l2_vec(dim);
    for (size_t i = 0; i < dim; ++i) {
        large_l2_vec[i] = -1.0e18f + (static_cast<float>(i) / static_cast<float>(dim)) * 2.0e18f;
    }
    auto q_large_l2 = quantize_vector(large_l2_vec, SimdLevel::AVX2);
    float asym_dist = compute_asymmetric_distance(large_l2_vec, q_large_l2.view(), MetricType::L2);
    ASSERT_FALSE(std::isnan(asym_dist));
    ASSERT_FALSE(std::isinf(asym_dist));
    ASSERT_TRUE(asym_dist >= 0.0f);
}

TEST_CASE(test_quantize_edge_case_odd_dimensions) {
    const std::vector<size_t> odd_dims = {1, 3, 7, 15, 33, 65, 127, 137, 255};
    SyntheticVectorGenerator gen(99);

    for (size_t dim : odd_dims) {
        auto vec = gen.generate_uniform(1, dim, -5.0f, 5.0f);

        // Scalar path
        auto q_s = quantize_vector(vec, SimdLevel::Scalar);
        auto rec_s = dequantize_vector(q_s.view(), SimdLevel::Scalar);
        float err_s = compute_relative_l2_error(vec.data(), rec_s.data(), dim);
        ASSERT_TRUE(err_s < 0.015f);

        // AVX2 path
        auto q_avx = quantize_vector(vec, SimdLevel::AVX2);
        auto rec_avx = dequantize_vector(q_avx.view(), SimdLevel::AVX2);
        float err_avx = compute_relative_l2_error(vec.data(), rec_avx.data(), dim);
        ASSERT_TRUE(err_avx < 0.015f);

        for (size_t i = 0; i < dim; ++i) {
            ASSERT_NEAR(rec_avx[i], rec_s[i], 1e-4f);
        }
    }
}

TEST_CASE(test_quantize_edge_case_null_and_nan_inf_rejection) {
    // Empty vector
    std::vector<float> empty_vec;
    ASSERT_THROW(quantize_vector(empty_vec), std::invalid_argument);

    // NaN input
    std::vector<float> nan_vec = {1.0f, std::numeric_limits<float>::quiet_NaN(), 3.0f};
    ASSERT_THROW(quantize_vector(nan_vec), std::invalid_argument);

    // Inf input
    std::vector<float> inf_vec = {1.0f, std::numeric_limits<float>::infinity(), 3.0f};
    ASSERT_THROW(quantize_vector(inf_vec), std::invalid_argument);

    std::vector<float> neg_inf_vec = {1.0f, -std::numeric_limits<float>::infinity(), 3.0f};
    ASSERT_THROW(quantize_vector(neg_inf_vec), std::invalid_argument);

    // Dequantize empty
    QuantizedVectorView empty_view;
    std::vector<float> out(4);
    ASSERT_THROW(dequantize_vector(empty_view, out), std::invalid_argument);
}

// =============================================================================
// 3. Asymmetric Distance Parity (AVX2 vs Scalar Exact Match within Epsilon)
// =============================================================================

TEST_CASE(test_asymmetric_distance_parity_l2) {
    SyntheticVectorGenerator gen(555);
    const std::vector<size_t> dims = {
        1, 2, 3, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129, 300, 768, 1536
    };

    for (size_t dim : dims) {
        auto query = gen.generate_uniform(1, dim, -3.0f, 3.0f);
        auto candidate = gen.generate_uniform(1, dim, -3.0f, 3.0f);

        auto qv = quantize_vector(candidate);

        const float scalar_dist = asymmetric_l2_squared_scalar(
            query.data(), qv.codes.data(), qv.scale, qv.offset, dim
        );
        const float avx2_dist = asymmetric_l2_squared_avx2(
            query.data(), qv.codes.data(), qv.scale, qv.offset, dim
        );

        ASSERT_NEAR(avx2_dist, scalar_dist, 1e-3f);
        ASSERT_TRUE(avx2_dist >= 0.0f);
    }
}

TEST_CASE(test_asymmetric_distance_parity_dot_product) {
    SyntheticVectorGenerator gen(666);
    const std::vector<size_t> dims = {
        1, 2, 3, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129, 300, 768, 1536
    };

    for (size_t dim : dims) {
        auto query = gen.generate_uniform(1, dim, -2.0f, 2.0f);
        auto candidate = gen.generate_uniform(1, dim, -2.0f, 2.0f);

        auto qv = quantize_vector(candidate);

        const float scalar_dot = asymmetric_dot_product_scalar(
            query.data(), qv.codes.data(), qv.scale, qv.offset, dim
        );
        const float avx2_dot = asymmetric_dot_product_avx2(
            query.data(), qv.codes.data(), qv.scale, qv.offset, dim
        );
        ASSERT_NEAR(avx2_dot, scalar_dot, 1e-3f);

        const float scalar_dist = asymmetric_dot_product_distance_scalar(
            query.data(), qv.codes.data(), qv.scale, qv.offset, dim
        );
        const float avx2_dist = asymmetric_dot_product_distance_avx2(
            query.data(), qv.codes.data(), qv.scale, qv.offset, dim
        );
        ASSERT_NEAR(avx2_dist, scalar_dist, 1e-3f);
        ASSERT_NEAR(avx2_dist, -avx2_dot, 1e-6f);
    }
}

TEST_CASE(test_asymmetric_distance_parity_cosine) {
    SyntheticVectorGenerator gen(777);
    const std::vector<size_t> dims = {
        1, 2, 3, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129, 300, 768, 1536
    };

    for (size_t dim : dims) {
        auto query = gen.generate_uniform(1, dim, -2.0f, 2.0f);
        auto candidate = gen.generate_uniform(1, dim, -2.0f, 2.0f);

        auto qv = quantize_vector(candidate);

        const float scalar_dist = asymmetric_cosine_distance_scalar(
            query.data(), qv.codes.data(), qv.scale, qv.offset, dim
        );
        const float avx2_dist = asymmetric_cosine_distance_avx2(
            query.data(), qv.codes.data(), qv.scale, qv.offset, dim
        );

        ASSERT_NEAR(avx2_dist, scalar_dist, 1e-4f);
        ASSERT_TRUE(avx2_dist >= 0.0f);
        ASSERT_TRUE(avx2_dist <= 2.0f);
    }
}

TEST_CASE(test_asymmetric_distance_1to4_batch_parity) {
    SyntheticVectorGenerator gen(888);
    const std::vector<size_t> dims = {8, 16, 64, 128, 137, 768};

    for (size_t dim : dims) {
        auto query = gen.generate_uniform(1, dim, -2.0f, 2.0f);
        auto c0 = gen.generate_uniform(1, dim, -2.0f, 2.0f);
        auto c1 = gen.generate_uniform(1, dim, -2.0f, 2.0f);
        auto c2 = gen.generate_uniform(1, dim, -2.0f, 2.0f);
        auto c3 = gen.generate_uniform(1, dim, -2.0f, 2.0f);

        auto q0 = quantize_vector(c0);
        auto q1 = quantize_vector(c1);
        auto q2 = quantize_vector(c2);
        auto q3 = quantize_vector(c3);

        // L2 Batch Parity
        float scalar_dists_l2[4];
        float avx2_dists_l2[4];
        asymmetric_l2_squared_1to4_scalar(
            query.data(),
            q0.codes.data(), q0.scale, q0.offset,
            q1.codes.data(), q1.scale, q1.offset,
            q2.codes.data(), q2.scale, q2.offset,
            q3.codes.data(), q3.scale, q3.offset,
            dim, scalar_dists_l2
        );
        asymmetric_l2_squared_1to4_avx2(
            query.data(),
            q0.codes.data(), q0.scale, q0.offset,
            q1.codes.data(), q1.scale, q1.offset,
            q2.codes.data(), q2.scale, q2.offset,
            q3.codes.data(), q3.scale, q3.offset,
            dim, avx2_dists_l2
        );
        for (size_t j = 0; j < 4; ++j) {
            ASSERT_NEAR(avx2_dists_l2[j], scalar_dists_l2[j], 1e-3f);
        }

        // Dot Product Distance Batch Parity
        float scalar_dists_dot[4];
        float avx2_dists_dot[4];
        asymmetric_dot_product_distance_1to4_scalar(
            query.data(),
            q0.codes.data(), q0.scale, q0.offset,
            q1.codes.data(), q1.scale, q1.offset,
            q2.codes.data(), q2.scale, q2.offset,
            q3.codes.data(), q3.scale, q3.offset,
            dim, scalar_dists_dot
        );
        asymmetric_dot_product_distance_1to4_avx2(
            query.data(),
            q0.codes.data(), q0.scale, q0.offset,
            q1.codes.data(), q1.scale, q1.offset,
            q2.codes.data(), q2.scale, q2.offset,
            q3.codes.data(), q3.scale, q3.offset,
            dim, avx2_dists_dot
        );
        for (size_t j = 0; j < 4; ++j) {
            ASSERT_NEAR(avx2_dists_dot[j], scalar_dists_dot[j], 1e-3f);
        }

        // Cosine Batch Parity
        float scalar_dists_cos[4];
        float avx2_dists_cos[4];
        asymmetric_cosine_distance_1to4_scalar(
            query.data(),
            q0.codes.data(), q0.scale, q0.offset,
            q1.codes.data(), q1.scale, q1.offset,
            q2.codes.data(), q2.scale, q2.offset,
            q3.codes.data(), q3.scale, q3.offset,
            dim, scalar_dists_cos
        );
        asymmetric_cosine_distance_1to4_avx2(
            query.data(),
            q0.codes.data(), q0.scale, q0.offset,
            q1.codes.data(), q1.scale, q1.offset,
            q2.codes.data(), q2.scale, q2.offset,
            q3.codes.data(), q3.scale, q3.offset,
            dim, avx2_dists_cos
        );
        for (size_t j = 0; j < 4; ++j) {
            ASSERT_NEAR(avx2_dists_cos[j], scalar_dists_cos[j], 1e-4f);
        }
    }
}

// =============================================================================
// 4. Symmetric Distance Parity (AVX2 vs Scalar Exact Match)
// =============================================================================

TEST_CASE(test_symmetric_distance_parity) {
    SyntheticVectorGenerator gen(999);
    const std::vector<size_t> dims = {
        1, 2, 3, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129, 300, 768, 1536
    };

    for (size_t dim : dims) {
        auto va = gen.generate_uniform(1, dim, -3.0f, 3.0f);
        auto vb = gen.generate_uniform(1, dim, -3.0f, 3.0f);

        auto qa = quantize_vector(va);
        auto qb = quantize_vector(vb);

        // L2
        const float s_l2 = symmetric_l2_squared_scalar(
            qa.codes.data(), qa.scale, qa.offset,
            qb.codes.data(), qb.scale, qb.offset, dim
        );
        const float a_l2 = symmetric_l2_squared_avx2(
            qa.codes.data(), qa.scale, qa.offset,
            qb.codes.data(), qb.scale, qb.offset, dim
        );
        ASSERT_NEAR(a_l2, s_l2, 1e-3f);
        ASSERT_TRUE(a_l2 >= 0.0f);

        // Dot
        const float s_dot = symmetric_dot_product_scalar(
            qa.codes.data(), qa.scale, qa.offset,
            qb.codes.data(), qb.scale, qb.offset, dim
        );
        const float a_dot = symmetric_dot_product_avx2(
            qa.codes.data(), qa.scale, qa.offset,
            qb.codes.data(), qb.scale, qb.offset, dim
        );
        ASSERT_NEAR(a_dot, s_dot, 1e-3f);

        // Cosine
        const float s_cos = symmetric_cosine_distance_scalar(
            qa.codes.data(), qa.scale, qa.offset,
            qb.codes.data(), qb.scale, qb.offset, dim
        );
        const float a_cos = symmetric_cosine_distance_avx2(
            qa.codes.data(), qa.scale, qa.offset,
            qb.codes.data(), qb.scale, qb.offset, dim
        );
        ASSERT_NEAR(a_cos, s_cos, 1e-4f);
        ASSERT_TRUE(a_cos >= 0.0f);
        ASSERT_TRUE(a_cos <= 2.0f);
    }
}

// =============================================================================
// 5. FlatIndexSQ8 Basic Operations and Invariants
// =============================================================================

TEST_CASE(test_flat_index_sq8_basic_operations) {
    const size_t dim = 128;
    FlatIndexSQ8 index(dim, MetricType::L2, SimdLevel::AVX2);

    ASSERT_EQ(index.dimension(), 128);
    ASSERT_EQ(index.code_stride(), 128);
    ASSERT_EQ(index.size(), 0);

    SyntheticVectorGenerator gen(123);
    auto data = gen.generate_uniform(10, dim, -1.0f, 1.0f);

    for (size_t i = 0; i < 10; ++i) {
        index.add(i + 1, std::span<const float>(&data[i * dim], dim));
    }

    ASSERT_EQ(index.size(), 10);
    ASSERT_TRUE(index.contains(1));
    ASSERT_TRUE(index.contains(10));
    ASSERT_FALSE(index.contains(11));

    // Duplicate ID rejection
    ASSERT_THROW(index.add(1, std::span<const float>(&data[0], dim)), std::runtime_error);

    // Dimension mismatch rejection
    std::vector<float> bad_dim(64, 1.0f);
    ASSERT_THROW(index.add(100, bad_dim), std::invalid_argument);

    // Reconstruct test
    auto rec = index.reconstruct(1);
    ASSERT_EQ(rec.size(), dim);
    float err = compute_relative_l2_error(&data[0], rec.data(), dim);
    ASSERT_TRUE(err < 0.01f);

    // Search Top-3
    std::span<const float> q(&data[0], dim);
    auto results = index.search(q, 3);
    ASSERT_EQ(results.size(), 3);
    ASSERT_EQ(results[0].id, 1); // Exact closest is vector itself
    ASSERT_TRUE(results[0].distance < 0.05f); // Tiny distance due to SQ8 quantization noise
}

// =============================================================================
// 6. FlatIndexSQ8 Recall vs Exact FP32 Ground Truth (> 95%)
// =============================================================================

TEST_CASE(test_flat_index_sq8_recall_vs_fp32_ground_truth) {
    SyntheticVectorGenerator gen(2024);
    const size_t dim = 128;
    const size_t num_vectors = 1000;
    const size_t num_queries = 50;
    const size_t k = 10;

    auto data = gen.generate_uniform(num_vectors, dim, -1.0f, 1.0f);
    auto queries = gen.generate_uniform(num_queries, dim, -1.0f, 1.0f);

    FlatIndex fp32_index(dim, MetricType::L2, SimdLevel::AVX2);
    FlatIndexSQ8 sq8_index(dim, MetricType::L2, SimdLevel::AVX2);

    std::vector<VectorId> ids(num_vectors);
    for (size_t i = 0; i < num_vectors; ++i) {
        ids[i] = static_cast<VectorId>(i + 1);
    }

    fp32_index.add_batch(ids, data);
    sq8_index.add_batch(ids, data);

    double total_recall = 0.0;
    for (size_t q = 0; q < num_queries; ++q) {
        std::span<const float> query(&queries[q * dim], dim);

        auto gt_results = fp32_index.search(query, k);
        auto sq8_results = sq8_index.search(query, k);

        ASSERT_EQ(gt_results.size(), k);
        ASSERT_EQ(sq8_results.size(), k);

        std::unordered_set<VectorId> gt_set;
        for (const auto& res : gt_results) {
            gt_set.insert(res.id);
        }

        size_t matches = 0;
        for (const auto& res : sq8_results) {
            if (gt_set.contains(res.id)) {
                matches++;
            }
        }

        const double recall = static_cast<double>(matches) / static_cast<double>(k);
        total_recall += recall;
    }

    const double mean_recall = total_recall / static_cast<double>(num_queries);
    std::cout << "FlatIndexSQ8 Recall@" << k << " on " << num_vectors << " vectors: "
              << (mean_recall * 100.0) << "%\n";

    // Requirement: Minimal recall drop, verifying recall > 95%
    ASSERT_TRUE(mean_recall >= 0.95);
}

TEST_CASE(test_flat_index_sq8_recall_clustered_dataset) {
    SyntheticVectorGenerator gen(4096);
    const size_t dim = 128;
    const size_t num_vectors = 800;
    const size_t num_queries = 40;
    const size_t k = 10;

    // 10 gaussian clusters
    auto data = gen.generate_gaussian_clusters(num_vectors, dim, 10, 0.2f);
    auto queries = gen.generate_uniform(num_queries, dim, -1.0f, 1.0f);

    FlatIndex fp32_index(dim, MetricType::L2, SimdLevel::AVX2);
    FlatIndexSQ8 sq8_index(dim, MetricType::L2, SimdLevel::AVX2);

    std::vector<VectorId> ids(num_vectors);
    for (size_t i = 0; i < num_vectors; ++i) {
        ids[i] = static_cast<VectorId>(i + 1);
    }

    fp32_index.add_batch(ids, data);
    sq8_index.add_batch(ids, data);

    double total_recall = 0.0;
    for (size_t q = 0; q < num_queries; ++q) {
        std::span<const float> query(&queries[q * dim], dim);
        auto gt_results = fp32_index.search(query, k);
        auto sq8_results = sq8_index.search(query, k);

        std::unordered_set<VectorId> gt_set;
        for (const auto& res : gt_results) {
            gt_set.insert(res.id);
        }

        size_t matches = 0;
        for (const auto& res : sq8_results) {
            if (gt_set.contains(res.id)) {
                matches++;
            }
        }
        total_recall += static_cast<double>(matches) / static_cast<double>(k);
    }

    const double mean_recall = total_recall / static_cast<double>(num_queries);
    std::cout << "FlatIndexSQ8 Clustered Recall@" << k << ": " << (mean_recall * 100.0) << "%\n";
    ASSERT_TRUE(mean_recall >= 0.95);
}

// =============================================================================
// 7. Memory Footprint Reduction Verification (75% Reduction)
// =============================================================================

TEST_CASE(test_memory_footprint_reduction) {
    const size_t num_vectors = 1000;
    const size_t dim = 128;

    FlatIndex fp32_index(dim);
    FlatIndexSQ8 sq8_index(dim);

    fp32_index.reserve(num_vectors);
    sq8_index.reserve(num_vectors);

    // FP32 raw vector storage: num_vectors * 128 * sizeof(float) = 1000 * 512 = 512,000 bytes
    // SQ8 raw vector storage: num_vectors * 128 * sizeof(uint8_t) = 1000 * 128 = 128,000 bytes
    const size_t sq8_bytes = sq8_index.raw_vector_bytes();
    const size_t fp32_bytes = num_vectors * compute_padded_dimension(dim) * sizeof(float);

    ASSERT_EQ(sq8_bytes, 128000);
    ASSERT_EQ(fp32_bytes, 512000);

    const double ratio = static_cast<double>(sq8_bytes) / static_cast<double>(fp32_bytes);
    const double savings_percent = (1.0 - ratio) * 100.0;

    std::cout << "FP32 vector buffer: " << fp32_bytes << " bytes\n";
    std::cout << "SQ8 vector buffer:  " << sq8_bytes << " bytes\n";
    std::cout << "Verified Memory Savings: " << savings_percent << "%\n";

    ASSERT_NEAR(savings_percent, 75.0, 0.01);
}

// =============================================================================
// 8. HnswIndexSQ8 Construction and Recall Test
// =============================================================================

TEST_CASE(test_hnsw_index_sq8_basic_and_recall) {
    SyntheticVectorGenerator gen(789);
    const size_t dim = 64;
    const size_t num_vectors = 500;
    const size_t num_queries = 20;
    const size_t k = 10;

    auto data = gen.generate_uniform(num_vectors, dim, -1.0f, 1.0f);
    auto queries = gen.generate_uniform(num_queries, dim, -1.0f, 1.0f);

    FlatIndex ground_truth(dim, MetricType::L2, SimdLevel::AVX2);
    HnswConfig cfg;
    cfg.m = 16;
    cfg.ef_construction = 100;
    cfg.ef_search = 64;
    HnswIndexSQ8 hnsw_sq8(dim, MetricType::L2, cfg, SimdLevel::AVX2);

    std::vector<VectorId> ids(num_vectors);
    for (size_t i = 0; i < num_vectors; ++i) {
        ids[i] = static_cast<VectorId>(i + 1);
    }

    ground_truth.add_batch(ids, data);
    hnsw_sq8.add_batch(ids, data);

    ASSERT_EQ(hnsw_sq8.size(), num_vectors);

    double total_recall = 0.0;
    for (size_t q = 0; q < num_queries; ++q) {
        std::span<const float> query(&queries[q * dim], dim);
        auto gt = ground_truth.search(query, k);
        auto results = hnsw_sq8.search(query, k);

        std::unordered_set<VectorId> gt_set;
        for (const auto& res : gt) {
            gt_set.insert(res.id);
        }

        size_t matches = 0;
        for (const auto& res : results) {
            if (gt_set.contains(res.id)) {
                matches++;
            }
        }
        total_recall += static_cast<double>(matches) / static_cast<double>(k);
    }

    const double mean_recall = total_recall / static_cast<double>(num_queries);
    std::cout << "HnswIndexSQ8 Recall@" << k << ": " << (mean_recall * 100.0) << "%\n";
    ASSERT_TRUE(mean_recall >= 0.90);
}

// =============================================================================
// 9. Exact Byte-Level Parity: Scalar vs AVX2 Quantization
// =============================================================================

TEST_CASE(test_quantize_exact_byte_parity_scalar_vs_avx2) {
    // 1. Half-integer ties test (verifying round-half-away-from-zero on ties)
    const std::vector<float> ties = {0.5f, 1.5f, 2.5f, 3.5f, 4.5f, 5.5f, 6.5f, 7.5f, 8.5f, 9.5f, 0.0f, 255.0f};
    auto q_s_ties = quantize_vector(ties, SimdLevel::Scalar);
    auto q_a_ties = quantize_vector(ties, SimdLevel::AVX2);

    ASSERT_EQ(q_s_ties.dimension, ties.size());
    ASSERT_EQ(q_a_ties.dimension, ties.size());
    ASSERT_NEAR(q_s_ties.scale, q_a_ties.scale, 1e-6f);
    ASSERT_NEAR(q_s_ties.offset, q_a_ties.offset, 1e-6f);
    for (size_t i = 0; i < ties.size(); ++i) {
        ASSERT_EQ(static_cast<int>(q_s_ties.codes[i]), static_cast<int>(q_a_ties.codes[i]));
    }

    // 2. Uniform random across arbitrary dimensions (both odd and even)
    SyntheticVectorGenerator gen(12345);
    const std::vector<size_t> test_dims = {1, 2, 3, 7, 8, 9, 15, 16, 17, 31, 32, 63, 64, 127, 128, 137, 255};
    for (size_t dim : test_dims) {
        auto vec = gen.generate_uniform(1, dim, -10.0f, 10.0f);
        auto q_s = quantize_vector(vec, SimdLevel::Scalar);
        auto q_a = quantize_vector(vec, SimdLevel::AVX2);

        ASSERT_NEAR(q_s.scale, q_a.scale, 1e-5f);
        ASSERT_NEAR(q_s.offset, q_a.offset, 1e-5f);
        for (size_t i = 0; i < dim; ++i) {
            ASSERT_EQ(static_cast<int>(q_s.codes[i]), static_cast<int>(q_a.codes[i]));
        }
    }
}

// =============================================================================
// 10. Dequantize Vector Exact Size & Alignment
// =============================================================================

TEST_CASE(test_dequantize_vector_exact_size) {
    const std::vector<size_t> dims = {1, 7, 10, 15, 16, 33, 65, 128};
    SyntheticVectorGenerator gen(77);

    for (size_t dim : dims) {
        auto vec = gen.generate_uniform(1, dim, -2.0f, 2.0f);
        auto q = quantize_vector(vec);
        auto rec = dequantize_vector(q.view());

        ASSERT_EQ(rec.size(), dim);
        ASSERT_TRUE(is_aligned(rec.data(), 64));
    }
}

// =============================================================================
// 11. Null Pointer & Negative Scale Rejection Tests
// =============================================================================

TEST_CASE(test_null_pointer_and_negative_scale_rejections) {
    const size_t dim = 32;
    FlatIndexSQ8 flat_idx(dim);
    HnswIndexSQ8 hnsw_idx(dim);

    // FlatIndexSQ8::add with null pointer
    ASSERT_THROW(flat_idx.add(1, std::span<const float>(static_cast<const float*>(nullptr), dim)), std::invalid_argument);

    // FlatIndexSQ8::add_quantized with null pointer
    ASSERT_THROW(flat_idx.add_quantized(1, std::span<const uint8_t>(static_cast<const uint8_t*>(nullptr), dim), 1.0f, 0.0f), std::invalid_argument);

    // FlatIndexSQ8::add_quantized with negative scale
    std::vector<uint8_t> valid_codes(dim, 128);
    ASSERT_THROW(flat_idx.add_quantized(1, valid_codes, -0.5f, 0.0f), std::invalid_argument);

    // FlatIndexSQ8::search with null pointer
    ASSERT_THROW(flat_idx.search(std::span<const float>(static_cast<const float*>(nullptr), dim), 10), std::invalid_argument);

    // FlatIndexSQ8::reconstruct with null destination
    ASSERT_THROW(flat_idx.reconstruct(1, std::span<float>(static_cast<float*>(nullptr), dim)), std::invalid_argument);

    // HnswIndexSQ8::add with null pointer
    ASSERT_THROW(hnsw_idx.add(1, std::span<const float>(static_cast<const float*>(nullptr), dim)), std::invalid_argument);

    // HnswIndexSQ8::search with null pointer
    ASSERT_THROW(hnsw_idx.search(std::span<const float>(static_cast<const float*>(nullptr), dim), 10), std::invalid_argument);

    // compute_asymmetric_distance with negative scale
    std::vector<float> query(dim, 1.0f);
    QuantizedVector qv = quantize_vector(query);
    QuantizedVectorView bad_view = qv.view();
    bad_view.scale = -1.0f;
    ASSERT_THROW(compute_asymmetric_distance(query, bad_view, MetricType::L2), std::invalid_argument);

    // compute_symmetric_distance with negative scale
    ASSERT_THROW(compute_symmetric_distance(bad_view, qv.view(), MetricType::L2), std::invalid_argument);

    // compute_asymmetric_distance_1to4 with null distances
    ASSERT_THROW(compute_asymmetric_distance_1to4(query, qv.view(), qv.view(), qv.view(), qv.view(), nullptr, MetricType::L2), std::invalid_argument);

    // dequantize_vector with negative or invalid scale / offset
    std::vector<float> deq_out(dim);
    ASSERT_THROW(dequantize_vector(bad_view, deq_out), std::invalid_argument);
    ASSERT_THROW(dequantize_vector(bad_view), std::invalid_argument);

    bad_view.scale = std::numeric_limits<float>::quiet_NaN();
    ASSERT_THROW(dequantize_vector(bad_view, deq_out), std::invalid_argument);
    bad_view.scale = std::numeric_limits<float>::infinity();
    ASSERT_THROW(dequantize_vector(bad_view, deq_out), std::invalid_argument);

    bad_view.scale = 1.0f;
    bad_view.offset = std::numeric_limits<float>::quiet_NaN();
    ASSERT_THROW(dequantize_vector(bad_view, deq_out), std::invalid_argument);
    bad_view.offset = std::numeric_limits<float>::infinity();
    ASSERT_THROW(dequantize_vector(bad_view, deq_out), std::invalid_argument);

    // FlatIndexSQ8 missing ID out_of_range rejections
    ASSERT_THROW(flat_idx.reconstruct(9999), std::out_of_range);
    ASSERT_THROW(flat_idx.reconstruct(9999, deq_out), std::out_of_range);
    ASSERT_THROW(flat_idx.get_quantized_vector(9999), std::out_of_range);

    // HnswIndexSQ8 ef_search = 0 rejection
    ASSERT_THROW(hnsw_idx.search(query, 10, 0), std::invalid_argument);

    // HnswIndexSQ8 reconstruct span checks
    ASSERT_THROW(hnsw_idx.reconstruct(1, std::span<float>(static_cast<float*>(nullptr), dim)), std::invalid_argument);
    std::vector<float> short_buf(dim / 2);
    ASSERT_THROW(hnsw_idx.reconstruct(1, short_buf), std::invalid_argument);
    ASSERT_THROW(hnsw_idx.reconstruct(9999, deq_out), std::out_of_range);
    ASSERT_THROW(hnsw_idx.reconstruct(9999), std::out_of_range);
    ASSERT_THROW(hnsw_idx.get_quantized_vector(9999), std::out_of_range);
    ASSERT_THROW(hnsw_idx.get_quantized_node_vector(9999), std::out_of_range);
    ASSERT_THROW(hnsw_idx.node_level(9999), std::out_of_range);
    ASSERT_THROW(hnsw_idx.node_neighbors(9999, 0), std::out_of_range);
    ASSERT_THROW(hnsw_idx.get_node_id(9999), std::out_of_range);
}

// =============================================================================
// 12. FlatIndexSQ8 VectorId Tie-Breaking Test
// =============================================================================

TEST_CASE(test_flat_index_sq8_tie_breaking) {
    const size_t dim = 16;
    FlatIndexSQ8 index(dim, MetricType::L2);

    // Add 10 vectors with identical content but IDs in descending order
    std::vector<float> identical_vec(dim, 1.0f);
    for (size_t i = 10; i >= 1; --i) {
        index.add(static_cast<VectorId>(i), identical_vec);
    }

    std::vector<float> query(dim, 1.0f);
    auto results = index.search(query, 5);
    ASSERT_EQ(results.size(), 5);

    // Results must be sorted with smallest IDs first: 1, 2, 3, 4, 5
    for (size_t i = 0; i < 5; ++i) {
        ASSERT_EQ(results[i].id, static_cast<VectorId>(i + 1));
        ASSERT_NEAR(results[i].distance, 0.0f, 1e-4f);
    }
}

// =============================================================================
// 13. 1-to-4 Batch Asymmetric Distance on Small & Odd Dimensions
// =============================================================================

TEST_CASE(test_asymmetric_distance_1to4_odd_dimensions) {
    const std::vector<size_t> odd_dims = {1, 2, 3, 5, 7, 11, 15, 31, 63, 127};
    SyntheticVectorGenerator gen(3333);

    for (size_t dim : odd_dims) {
        auto q = gen.generate_uniform(1, dim, -2.0f, 2.0f);
        auto c0 = gen.generate_uniform(1, dim, -2.0f, 2.0f);
        auto c1 = gen.generate_uniform(1, dim, -2.0f, 2.0f);
        auto c2 = gen.generate_uniform(1, dim, -2.0f, 2.0f);
        auto c3 = gen.generate_uniform(1, dim, -2.0f, 2.0f);

        auto q0 = quantize_vector(c0);
        auto q1 = quantize_vector(c1);
        auto q2 = quantize_vector(c2);
        auto q3 = quantize_vector(c3);

        // L2
        float s_l2[4], a_l2[4];
        asymmetric_l2_squared_1to4_scalar(q.data(), q0.codes.data(), q0.scale, q0.offset,
                                          q1.codes.data(), q1.scale, q1.offset,
                                          q2.codes.data(), q2.scale, q2.offset,
                                          q3.codes.data(), q3.scale, q3.offset,
                                          dim, s_l2);
        asymmetric_l2_squared_1to4_avx2(q.data(), q0.codes.data(), q0.scale, q0.offset,
                                        q1.codes.data(), q1.scale, q1.offset,
                                        q2.codes.data(), q2.scale, q2.offset,
                                        q3.codes.data(), q3.scale, q3.offset,
                                        dim, a_l2);
        for (size_t j = 0; j < 4; ++j) {
            ASSERT_NEAR(a_l2[j], s_l2[j], 1e-3f);
        }

        // Dot product distance
        float s_dot[4], a_dot[4];
        asymmetric_dot_product_distance_1to4_scalar(q.data(), q0.codes.data(), q0.scale, q0.offset,
                                                    q1.codes.data(), q1.scale, q1.offset,
                                                    q2.codes.data(), q2.scale, q2.offset,
                                                    q3.codes.data(), q3.scale, q3.offset,
                                                    dim, s_dot);
        asymmetric_dot_product_distance_1to4_avx2(q.data(), q0.codes.data(), q0.scale, q0.offset,
                                                  q1.codes.data(), q1.scale, q1.offset,
                                                  q2.codes.data(), q2.scale, q2.offset,
                                                  q3.codes.data(), q3.scale, q3.offset,
                                                  dim, a_dot);
        for (size_t j = 0; j < 4; ++j) {
            ASSERT_NEAR(a_dot[j], s_dot[j], 1e-3f);
        }

        // Cosine distance
        float s_cos[4], a_cos[4];
        asymmetric_cosine_distance_1to4_scalar(q.data(), q0.codes.data(), q0.scale, q0.offset,
                                               q1.codes.data(), q1.scale, q1.offset,
                                               q2.codes.data(), q2.scale, q2.offset,
                                               q3.codes.data(), q3.scale, q3.offset,
                                               dim, s_cos);
        asymmetric_cosine_distance_1to4_avx2(q.data(), q0.codes.data(), q0.scale, q0.offset,
                                             q1.codes.data(), q1.scale, q1.offset,
                                             q2.codes.data(), q2.scale, q2.offset,
                                             q3.codes.data(), q3.scale, q3.offset,
                                             dim, a_cos);
        for (size_t j = 0; j < 4; ++j) {
            ASSERT_NEAR(a_cos[j], s_cos[j], 1e-3f);
        }
    }
}

// =============================================================================
// 14. Extreme Variance & Dynamic Range Skew Robustness
// =============================================================================

TEST_CASE(test_extreme_variance_outlier_skew) {
    const size_t dim = 128;
    std::vector<float> skewed_vec(dim);

    // 99% of components clustered in [0.0, 0.001]
    for (size_t i = 0; i < dim - 1; ++i) {
        skewed_vec[i] = static_cast<float>(i) * 0.000008f;
    }
    // Outlier component
    skewed_vec[dim - 1] = 1000.0f;

    auto q = quantize_vector(skewed_vec);
    auto rec = dequantize_vector(q.view());

    ASSERT_EQ(rec.size(), dim);
    ASSERT_NEAR(rec[dim - 1], 1000.0f, 5.0f); // Outlier reconstructed within 0.5%

    // Verify distance computations produce no NaN or Inf
    float dist = compute_asymmetric_distance(skewed_vec, q.view(), MetricType::L2);
    ASSERT_FALSE(std::isnan(dist));
    ASSERT_FALSE(std::isinf(dist));
    ASSERT_TRUE(dist >= 0.0f);
}

// =============================================================================
// 15. Near-Zero Scale & Arbitrary Byte Add Quantized
// =============================================================================

TEST_CASE(test_add_quantized_near_zero_scale) {
    const size_t dim = 64;
    FlatIndexSQ8 index(dim, MetricType::DotProduct);

    std::vector<uint8_t> codes(dim);
    for (size_t i = 0; i < dim; ++i) {
        codes[i] = static_cast<uint8_t>(i % 256);
    }

    // Near zero scale
    index.add_quantized(100, codes, 1e-15f, 0.0f);
    ASSERT_TRUE(index.contains(100));

    std::vector<float> query(dim, 1.0f);
    auto results = index.search(query, 1);
    ASSERT_EQ(results.size(), 1);
    ASSERT_EQ(results[0].id, 100);
    ASSERT_FALSE(std::isnan(results[0].distance));
    ASSERT_FALSE(std::isinf(results[0].distance));
}

// =============================================================================
// 16. FlatIndexSQ8 Recall on SIFT Dataset Format (.fvecs)
// =============================================================================

TEST_CASE(test_flat_index_sq8_recall_sift_dataset) {
    const size_t dim = 128;
    const size_t num_base = 500;
    const size_t num_queries = 25;
    const size_t k = 10;

    // SIFT vectors: 128 dimensions, uint8-like values [0, 255] normalized
    SyntheticVectorGenerator gen(54321);
    auto base_data = gen.generate_gaussian_clusters(num_base, dim, 5, 1.5f);
    for (float& v : base_data) {
        v = std::clamp(std::abs(v) * 20.0f, 0.0f, 255.0f);
    }

    auto query_data = gen.generate_uniform(num_queries, dim, 0.0f, 255.0f);

    // Save and load via .fvecs format to verify binary dataset interop with SQ8
    const std::string tmp_file = (std::filesystem::temp_directory_path() / "test_sift_sq8.fvecs").string();
    save_fvecs(tmp_file, base_data, dim);

    FvecsDataset loaded_dataset = load_fvecs(tmp_file);
    ASSERT_EQ(loaded_dataset.count, num_base);
    ASSERT_EQ(loaded_dataset.dimension, dim);

    FlatIndex fp32_index(dim, MetricType::L2, SimdLevel::AVX2);
    FlatIndexSQ8 sq8_index(dim, MetricType::L2, SimdLevel::AVX2);

    std::vector<VectorId> ids(num_base);
    for (size_t i = 0; i < num_base; ++i) {
        ids[i] = static_cast<VectorId>(i + 1);
    }

    fp32_index.add_batch(ids, loaded_dataset.data);
    sq8_index.add_batch(ids, loaded_dataset.data);

    double total_recall = 0.0;
    for (size_t q = 0; q < num_queries; ++q) {
        std::span<const float> query(&query_data[q * dim], dim);
        auto gt = fp32_index.search(query, k);
        auto sq8_res = sq8_index.search(query, k);

        ASSERT_EQ(gt.size(), k);
        ASSERT_EQ(sq8_res.size(), k);

        std::unordered_set<VectorId> gt_set;
        for (const auto& r : gt) {
            gt_set.insert(r.id);
        }

        size_t matches = 0;
        for (const auto& r : sq8_res) {
            if (gt_set.contains(r.id)) {
                matches++;
            }
        }
        total_recall += static_cast<double>(matches) / static_cast<double>(k);
    }

    std::error_code ec;
    std::filesystem::remove(tmp_file, ec);

    const double mean_recall = total_recall / static_cast<double>(num_queries);
    std::cout << "FlatIndexSQ8 SIFT Dataset Recall@" << k << ": " << (mean_recall * 100.0) << "%\n";
    ASSERT_TRUE(mean_recall >= 0.95);
}

// =============================================================================
// 17. HnswIndexSQ8 In-Place Reconstruct, Topology Inspection & Layer Beam Safety
// =============================================================================

TEST_CASE(test_hnsw_index_sq8_topology_and_reconstruct) {
    const size_t dim = 32;
    const size_t num_vectors = 20;
    SyntheticVectorGenerator gen(1234);
    auto data = gen.generate_uniform(num_vectors, dim, -2.0f, 2.0f);

    HnswConfig cfg;
    cfg.m = 4;
    cfg.max_m0 = 8;
    cfg.ef_construction = 16;
    cfg.ef_search = 16;
    HnswIndexSQ8 index(dim, MetricType::L2, cfg);

    std::vector<VectorId> ids(num_vectors);
    for (size_t i = 0; i < num_vectors; ++i) {
        ids[i] = static_cast<VectorId>(i + 1);
        index.add(ids[i], std::span<const float>(&data[i * dim], dim));
    }

    ASSERT_EQ(index.size(), num_vectors);
    ASSERT_TRUE(index.max_level() >= 0);
    ASSERT_EQ(index.max_level(), index.entry_point_level());
    ASSERT_TRUE(index.enter_point() < num_vectors);

    // Verify node topology inspection
    for (size_t i = 0; i < num_vectors; ++i) {
        const VectorId vid = ids[i];
        const NodeId nid = index.get_node_id(vid);
        ASSERT_EQ(nid, static_cast<NodeId>(i));

        const int level = index.node_level(nid);
        ASSERT_TRUE(level >= 0);
        ASSERT_TRUE(level <= index.max_level());

        // Verify layer 0 neighbors
        const auto& nbrs0 = index.node_neighbors(nid, 0);
        ASSERT_FALSE(nbrs0.empty());
        ASSERT_TRUE(nbrs0.size() <= cfg.max_m0);

        // Verify in-place reconstruct
        std::vector<float> rec(dim);
        index.reconstruct(vid, rec);
        float err = compute_relative_l2_error(&data[i * dim], rec.data(), dim);
        ASSERT_TRUE(err < 0.015f);

        // Verify quantized view
        auto qv = index.get_quantized_vector(vid);
        ASSERT_EQ(qv.dimension(), dim);
        ASSERT_FALSE(qv.empty());

        auto qv_node = index.get_quantized_node_vector(nid);
        ASSERT_EQ(qv_node.dimension(), dim);
        ASSERT_EQ(qv.data(), qv_node.data());
    }

    // Out-of-bounds layer level check
    ASSERT_THROW(index.node_neighbors(0, index.max_level() + 10), std::out_of_range);
    ASSERT_THROW(index.node_neighbors(0, -1), std::out_of_range);
}

int main() {
    return hnsw::test::run_all_tests();
}
