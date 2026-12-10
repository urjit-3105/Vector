#include "test_framework.hpp"
#include "hnsw/hnsw_index.hpp"
#include "hnsw/flat_index.hpp"
#include "hnsw/synthetic.hpp"

#include <vector>
#include <unordered_set>
#include <cmath>
#include <numeric>
#include <algorithm>
#include <limits>
#include <span>

namespace hnsw::test {

TEST_CASE(test_hnsw_empty_index) {
    HnswIndex index(32, MetricType::L2);
    ASSERT_EQ(index.size(), 0);
    ASSERT_EQ(index.max_level(), -1);
    ASSERT_FALSE(index.contains(1));

    std::vector<float> query(32, 1.0f);
    auto results_k0 = index.search(query, 0);
    ASSERT_TRUE(results_k0.empty());

    auto results_k10 = index.search(query, 10);
    ASSERT_TRUE(results_k10.empty());

    ASSERT_THROW(index.get_vector(1), std::out_of_range);
    ASSERT_THROW(index.get_vector_by_node(0), std::out_of_range);
    ASSERT_THROW(index.node_level(0), std::out_of_range);
}

TEST_CASE(test_hnsw_parameter_validation) {
    ASSERT_THROW(HnswIndex(0, MetricType::L2), std::invalid_argument);

    HnswConfig bad_m{.m = 1};
    ASSERT_THROW(HnswIndex(16, MetricType::L2, bad_m), std::invalid_argument);

    HnswConfig bad_m0{.m = 16, .max_m0 = 8};
    ASSERT_THROW(HnswIndex(16, MetricType::L2, bad_m0), std::invalid_argument);

    HnswConfig bad_efc{.ef_construction = 0};
    ASSERT_THROW(HnswIndex(16, MetricType::L2, bad_efc), std::invalid_argument);

    HnswConfig bad_efs{.ef_search = 0};
    ASSERT_THROW(HnswIndex(16, MetricType::L2, bad_efs), std::invalid_argument);

    HnswConfig bad_alpha{.alpha = 0.5f};
    ASSERT_THROW(HnswIndex(16, MetricType::L2, bad_alpha), std::invalid_argument);
}

TEST_CASE(test_hnsw_single_element) {
    HnswIndex index(4, MetricType::L2);
    std::vector<float> vec = {1.0f, 2.0f, 3.0f, 4.0f};

    index.add(100, vec);
    ASSERT_EQ(index.size(), 1);
    ASSERT_TRUE(index.contains(100));
    ASSERT_FALSE(index.contains(200));

    // Vector retrieval
    auto retrieved = index.get_vector(100);
    ASSERT_EQ(retrieved.size(), 4);
    for (size_t d = 0; d < 4; ++d) {
        ASSERT_EQ(retrieved[d], vec[d]);
    }

    // Exact query should return distance 0
    auto results = index.search(vec, 1);
    ASSERT_EQ(results.size(), 1);
    ASSERT_EQ(results[0].id, 100);
    ASSERT_NEAR(results[0].distance, 0.0f, 1e-6f);

    // k > size() should return all indexed elements (1 element)
    auto results_k10 = index.search(vec, 10);
    ASSERT_EQ(results_k10.size(), 1);
    ASSERT_EQ(results_k10[0].id, 100);

    // Duplicate ID rejection
    ASSERT_THROW(index.add(100, vec), std::invalid_argument);

    // Dimension mismatch rejection
    std::vector<float> bad_dim = {1.0f, 2.0f};
    ASSERT_THROW(index.add(200, bad_dim), std::invalid_argument);
    ASSERT_THROW(index.search(bad_dim, 1), std::invalid_argument);
}

TEST_CASE(test_hnsw_exponential_level_generation) {
    HnswConfig config{.m = 16, .random_seed = 12345};
    HnswIndex index(8, MetricType::L2, config);

    constexpr size_t samples = 20000;
    std::vector<int> level_counts(10, 0);

    int max_observed = 0;
    for (size_t i = 0; i < samples; ++i) {
        const int lvl = index.generate_random_level();
        ASSERT_TRUE(lvl >= 0);
        if (lvl < 10) {
            level_counts[static_cast<size_t>(lvl)]++;
        }
        max_observed = std::max(max_observed, lvl);
    }

    // Level 0 should be the overwhelming majority (expected fraction: 1 - 1/M = 15/16 = ~93.75%)
    const double l0_ratio = static_cast<double>(level_counts[0]) / static_cast<double>(samples);
    ASSERT_TRUE(l0_ratio > 0.90 && l0_ratio < 0.96);

    // Level 1 count should be roughly samples / M = 20000 / 16 = ~1250 (allowing standard deviation band)
    ASSERT_TRUE(level_counts[1] > 800 && level_counts[1] < 1600);

    // Exponential decay invariant: Level counts strictly decrease with ascending levels
    for (size_t l = 0; l < 4; ++l) {
        ASSERT_TRUE(level_counts[l] > level_counts[l + 1]);
    }
}

TEST_CASE(test_hnsw_heuristic_diversity_pruning) {
    // 2D space: Base node at origin (0, 0)
    // Candidate 1 at (1.0, 0.0) -> distance to base = 1.0
    // Candidate 2 at (1.1, 0.0) -> distance to base = 1.1, distance to Cand 1 = 0.1
    // Candidate 3 at (0.0, 1.0) -> distance to base = 1.0, distance to Cand 1 = sqrt(2) ~ 1.414
    HnswConfig config{.m = 4, .max_m0 = 4, .alpha = 1.0f, .keep_pruned_connections = false};
    HnswIndex index(2, MetricType::L2, config);

    std::vector<float> base = {0.0f, 0.0f};
    std::vector<float> c1 = {1.0f, 0.0f};
    std::vector<float> c2 = {1.1f, 0.0f};
    std::vector<float> c3 = {0.0f, 1.0f};

    index.add(0, base);
    index.add(1, c1);
    index.add(2, c2);
    index.add(3, c3);

    // In a triangular clique, candidate 2 is shadowed by candidate 1 (D(c2, c1) = 0.01 < D(c2, base) = 1.21).
    // Candidate 3 is orthogonal and thus diverse.
    std::vector<Candidate> candidates = {
        {.dist = 1.0f, .id = 1},
        {.dist = 1.21f, .id = 2},
        {.dist = 1.0f, .id = 3}
    };

    auto selected = index.select_neighbors_heuristic(0, candidates, 2, 1.0f, false);
    ASSERT_EQ(selected.size(), 2);
    // Cand 1 and Cand 3 must be selected; Cand 2 must be pruned due to diversity heuristic.
    ASSERT_TRUE(std::find(selected.begin(), selected.end(), 1) != selected.end());
    ASSERT_TRUE(std::find(selected.begin(), selected.end(), 3) != selected.end());
    ASSERT_TRUE(std::find(selected.begin(), selected.end(), 2) == selected.end());
}

TEST_CASE(test_hnsw_alpha_slack_retention) {
    // With alpha-slack > 1.0, candidates that would otherwise be pruned are retained
    HnswConfig config{.m = 4, .max_m0 = 4, .alpha = 1.5f, .keep_pruned_connections = false};
    HnswIndex index(2, MetricType::L2, config);

    std::vector<float> base = {0.0f, 0.0f};
    std::vector<float> c1 = {1.0f, 0.0f};
    std::vector<float> c2 = {1.05f, 0.0f};

    index.add(0, base);
    index.add(1, c1);
    index.add(2, c2);

    // Squared distances:
    // D(c1, base) = 1.0
    // D(c2, base) = 1.1025
    // D(c2, c1) = (0.05)^2 = 0.0025
    // If alpha = 1000.0, alpha * D(c2, c1) = 2.5 > 1.1025 -> candidate 2 is retained!
    std::vector<Candidate> candidates = {
        {.dist = 1.0f, .id = 1},
        {.dist = 1.1025f, .id = 2}
    };

    auto selected_relaxed = index.select_neighbors_heuristic(0, candidates, 2, 1000.0f, false);
    ASSERT_EQ(selected_relaxed.size(), 2);
    ASSERT_TRUE(std::find(selected_relaxed.begin(), selected_relaxed.end(), 2) != selected_relaxed.end());
}

TEST_CASE(test_hnsw_graph_degree_invariants) {
    constexpr size_t count = 300;
    constexpr size_t dim = 32;
    HnswConfig config{
        .m = 16,
        .max_m0 = 32,
        .ef_construction = 64,
        .ef_search = 32,
        .alpha = 1.0f,
        .random_seed = 999
    };
    HnswIndex index(dim, MetricType::L2, config);

    SyntheticVectorGenerator gen(42);
    auto data = gen.generate_uniform(count, dim, -1.0f, 1.0f);

    std::vector<VectorId> ids(count);
    for (size_t i = 0; i < count; ++i) {
        ids[i] = static_cast<VectorId>(i + 1);
    }
    index.add_batch(ids, data);

    ASSERT_EQ(index.size(), count);
    ASSERT_TRUE(index.max_level() >= 0);

    for (size_t i = 0; i < count; ++i) {
        const auto node_id = static_cast<NodeId>(i);
        const int lvl = index.node_level(node_id);

        // Layer 0 degree check: <= max_m0 (32)
        const auto& layer0_nbrs = index.node_neighbors(node_id, 0);
        ASSERT_TRUE(layer0_nbrs.size() <= config.max_m0);
        ASSERT_TRUE(!layer0_nbrs.empty()); // Graph must be connected

        // No self-loops
        for (NodeId nbr : layer0_nbrs) {
            ASSERT_TRUE(nbr != node_id);
            ASSERT_TRUE(static_cast<size_t>(nbr) < count);
        }

        // Upper layers degree check: <= m (16)
        for (int l = 1; l <= lvl; ++l) {
            const auto& upper_nbrs = index.node_neighbors(node_id, l);
            ASSERT_TRUE(upper_nbrs.size() <= config.m);
            for (NodeId nbr : upper_nbrs) {
                ASSERT_TRUE(nbr != node_id);
                ASSERT_TRUE(static_cast<size_t>(nbr) < count);
            }
        }
    }
}

TEST_CASE(test_hnsw_recall_uniform_vectors) {
    constexpr size_t num_vectors = 1000;
    constexpr size_t dim = 64;
    constexpr size_t num_queries = 50;
    constexpr size_t k = 10;

    SyntheticVectorGenerator gen(5555);
    auto data = gen.generate_uniform(num_vectors, dim, -1.0f, 1.0f);
    auto queries = gen.generate_uniform(num_queries, dim, -1.0f, 1.0f);

    std::vector<VectorId> ids(num_vectors);
    for (size_t i = 0; i < num_vectors; ++i) {
        ids[i] = static_cast<VectorId>(i + 1);
    }

    // Build FlatIndex ground truth
    FlatIndex flat(dim, MetricType::L2);
    flat.add_batch(ids, data);

    // Build HnswIndex
    HnswConfig config{
        .m = 16,
        .max_m0 = 32,
        .ef_construction = 128,
        .ef_search = 64,
        .alpha = 1.0f,
        .random_seed = 42
    };
    HnswIndex hnsw(dim, MetricType::L2, config);
    hnsw.add_batch(ids, data);

    double total_recall = 0.0;
    for (size_t q = 0; q < num_queries; ++q) {
        std::span<const float> query(&queries[q * dim], dim);

        auto ground_truth = flat.search(query, k);
        auto hnsw_results = hnsw.search(query, k);

        ASSERT_EQ(ground_truth.size(), k);
        ASSERT_EQ(hnsw_results.size(), k);

        std::unordered_set<VectorId> gt_ids;
        for (const auto& r : ground_truth) {
            gt_ids.insert(r.id);
        }

        size_t hits = 0;
        for (const auto& r : hnsw_results) {
            if (gt_ids.contains(r.id)) {
                hits++;
            }
        }
        total_recall += static_cast<double>(hits) / static_cast<double>(k);
    }

    const double avg_recall = total_recall / static_cast<double>(num_queries);
    std::cout << "[ Recall Test ] Uniform Vectors Recall@" << k << ": " << (avg_recall * 100.0) << "%\n";
    // Milestone 3 requirement: > 95% recall
    ASSERT_TRUE(avg_recall >= 0.95);
}

TEST_CASE(test_hnsw_recall_clustered_vectors) {
    constexpr size_t num_vectors = 1000;
    constexpr size_t dim = 128;
    constexpr size_t num_queries = 50;
    constexpr size_t k = 10;
    constexpr size_t num_clusters = 10;

    SyntheticVectorGenerator gen(7777);
    auto data = gen.generate_gaussian_clusters(num_vectors, dim, num_clusters, 0.1f);
    auto queries = gen.generate_gaussian_clusters(num_queries, dim, num_clusters, 0.15f);

    std::vector<VectorId> ids(num_vectors);
    for (size_t i = 0; i < num_vectors; ++i) {
        ids[i] = static_cast<VectorId>(i + 1);
    }

    FlatIndex flat(dim, MetricType::L2);
    flat.add_batch(ids, data);

    HnswConfig config{
        .m = 24,
        .max_m0 = 48,
        .ef_construction = 128,
        .ef_search = 80,
        .alpha = 1.1f, // Robust HNSW alpha-slack for clustered distributions
        .random_seed = 42
    };
    HnswIndex hnsw(dim, MetricType::L2, config);
    hnsw.add_batch(ids, data);

    double total_recall = 0.0;
    for (size_t q = 0; q < num_queries; ++q) {
        std::span<const float> query(&queries[q * dim], dim);

        auto ground_truth = flat.search(query, k);
        auto hnsw_results = hnsw.search(query, k);

        ASSERT_EQ(ground_truth.size(), k);
        ASSERT_EQ(hnsw_results.size(), k);

        std::unordered_set<VectorId> gt_ids;
        for (const auto& r : ground_truth) {
            gt_ids.insert(r.id);
        }

        size_t hits = 0;
        for (const auto& r : hnsw_results) {
            if (gt_ids.contains(r.id)) {
                hits++;
            }
        }
        total_recall += static_cast<double>(hits) / static_cast<double>(k);
    }

    const double avg_recall = total_recall / static_cast<double>(num_queries);
    std::cout << "[ Recall Test ] Gaussian Clustered Vectors Recall@" << k << ": " << (avg_recall * 100.0) << "%\n";
    // Milestone 3 requirement: > 95% recall
    ASSERT_TRUE(avg_recall >= 0.95);
}

TEST_CASE(test_hnsw_cosine_metric_recall) {
    constexpr size_t num_vectors = 500;
    constexpr size_t dim = 64;
    constexpr size_t num_queries = 30;
    constexpr size_t k = 5;

    SyntheticVectorGenerator gen(8888);
    auto data = gen.generate_unit_sphere(num_vectors, dim);
    auto queries = gen.generate_unit_sphere(num_queries, dim);

    std::vector<VectorId> ids(num_vectors);
    for (size_t i = 0; i < num_vectors; ++i) {
        ids[i] = static_cast<VectorId>(i + 1);
    }

    FlatIndex flat(dim, MetricType::Cosine);
    flat.add_batch(ids, data);

    HnswConfig config{
        .m = 16,
        .max_m0 = 32,
        .ef_construction = 100,
        .ef_search = 64,
        .alpha = 1.0f,
        .random_seed = 42
    };
    HnswIndex hnsw(dim, MetricType::Cosine, config);
    hnsw.add_batch(ids, data);

    double total_recall = 0.0;
    for (size_t q = 0; q < num_queries; ++q) {
        std::span<const float> query(&queries[q * dim], dim);

        auto ground_truth = flat.search(query, k);
        auto hnsw_results = hnsw.search(query, k);

        std::unordered_set<VectorId> gt_ids;
        for (const auto& r : ground_truth) {
            gt_ids.insert(r.id);
        }

        size_t hits = 0;
        for (const auto& r : hnsw_results) {
            if (gt_ids.contains(r.id)) {
                hits++;
            }
        }
        total_recall += static_cast<double>(hits) / static_cast<double>(k);
    }

    const double avg_recall = total_recall / static_cast<double>(num_queries);
    std::cout << "[ Recall Test ] Cosine Unit Sphere Recall@" << k << ": " << (avg_recall * 100.0) << "%\n";
    ASSERT_TRUE(avg_recall >= 0.95);
}

TEST_CASE(test_hnsw_batch_search_equivalence) {
    constexpr size_t num_vectors = 200;
    constexpr size_t dim = 32;
    constexpr size_t num_queries = 10;
    constexpr size_t k = 5;

    SyntheticVectorGenerator gen(333);
    auto data = gen.generate_uniform(num_vectors, dim, -1.0f, 1.0f);
    auto queries = gen.generate_uniform(num_queries, dim, -1.0f, 1.0f);

    std::vector<VectorId> ids(num_vectors);
    std::iota(ids.begin(), ids.end(), 1);

    HnswIndex index(dim, MetricType::L2);
    index.add_batch(ids, data);

    auto batch_results = index.search_batch(queries, num_queries, k);
    ASSERT_EQ(batch_results.size(), num_queries);

    for (size_t q = 0; q < num_queries; ++q) {
        std::span<const float> query(&queries[q * dim], dim);
        auto single_result = index.search(query, k);

        ASSERT_EQ(batch_results[q].size(), single_result.size());
        for (size_t i = 0; i < single_result.size(); ++i) {
            ASSERT_EQ(batch_results[q][i].id, single_result[i].id);
            ASSERT_NEAR(batch_results[q][i].distance, single_result[i].distance, 1e-6f);
        }
    }
}

TEST_CASE(test_hnsw_clear_and_reuse) {
    HnswIndex index(4, MetricType::L2);
    std::vector<float> v1 = {1.0f, 0.0f, 0.0f, 0.0f};
    std::vector<float> v2 = {0.0f, 1.0f, 0.0f, 0.0f};

    index.add(1, v1);
    index.add(2, v2);
    ASSERT_EQ(index.size(), 2);

    index.clear();
    ASSERT_EQ(index.size(), 0);
    ASSERT_EQ(index.max_level(), -1);
    ASSERT_FALSE(index.contains(1));
    ASSERT_FALSE(index.contains(2));

    // Re-add new vectors
    std::vector<float> v3 = {0.0f, 0.0f, 1.0f, 0.0f};
    index.add(3, v3);
    ASSERT_EQ(index.size(), 1);
    ASSERT_TRUE(index.contains(3));

    auto res = index.search(v3, 1);
    ASSERT_EQ(res.size(), 1);
    ASSERT_EQ(res[0].id, 3);
    ASSERT_NEAR(res[0].distance, 0.0f, 1e-6f);
}

TEST_CASE(test_hnsw_degenerate_boundary_vectors) {
    constexpr size_t dim = 16;
    SyntheticVectorGenerator gen(123);
    auto edge_data = gen.generate_edge_cases(dim);
    constexpr size_t count = 8; // edge cases generator produces 8 vectors

    HnswIndex index(dim, MetricType::L2);
    for (size_t i = 0; i < count; ++i) {
        std::span<const float> vec(&edge_data[i * dim], dim);
        index.add(static_cast<VectorId>(i + 1), vec);
    }
    ASSERT_EQ(index.size(), count);

    // Exact query for each degenerate vector must return itself as rank 1 with 0.0 distance
    for (size_t i = 0; i < count; ++i) {
        std::span<const float> query(&edge_data[i * dim], dim);
        auto results = index.search(query, 3);
        ASSERT_TRUE(!results.empty());
        ASSERT_EQ(results[0].id, static_cast<VectorId>(i + 1));
        ASSERT_NEAR(results[0].distance, 0.0f, 1e-5f);
    }
}

TEST_CASE(test_hnsw_distance_tie_breaking) {
    // Two equidistant vectors: (+1, 0) and (-1, 0) from origin (0, 0)
    HnswIndex index(2, MetricType::L2);
    std::vector<float> v1 = {1.0f, 0.0f};
    std::vector<float> v2 = {-1.0f, 0.0f};

    index.add(20, v1);
    index.add(10, v2);

    std::vector<float> query = {0.0f, 0.0f};
    auto results = index.search(query, 2);
    ASSERT_EQ(results.size(), 2);
    ASSERT_NEAR(results[0].distance, 1.0f, 1e-6f);
    ASSERT_NEAR(results[1].distance, 1.0f, 1e-6f);
    // Tie-break must place smaller VectorId first (10 before 20)
    ASSERT_EQ(results[0].id, 10);
    ASSERT_EQ(results[1].id, 20);
}

TEST_CASE(test_hnsw_k_greater_than_n) {
    constexpr size_t count = 5;
    constexpr size_t dim = 8;
    HnswIndex index(dim, MetricType::L2);

    SyntheticVectorGenerator gen(42);
    auto data = gen.generate_uniform(count, dim);
    for (size_t i = 0; i < count; ++i) {
        std::span<const float> vec(&data[i * dim], dim);
        index.add(static_cast<VectorId>(i + 100), vec);
    }

    // Request k = 50 when only 5 elements exist
    std::vector<float> query(dim, 0.0f);
    auto results = index.search(query, 50);
    ASSERT_EQ(results.size(), 5);

    // Invariant: returned results must be in ascending order of distance
    for (size_t i = 0; i < results.size() - 1; ++i) {
        ASSERT_TRUE(results[i].distance <= results[i + 1].distance);
    }
}

TEST_CASE(test_hnsw_ef_search_smaller_than_k) {
    constexpr size_t count = 30;
    constexpr size_t dim = 16;
    HnswIndex index(dim, MetricType::L2);

    SyntheticVectorGenerator gen(99);
    auto data = gen.generate_uniform(count, dim);
    for (size_t i = 0; i < count; ++i) {
        std::span<const float> vec(&data[i * dim], dim);
        index.add(static_cast<VectorId>(i + 1), vec);
    }

    // Pass ef_search = 3 with k = 10 -> implementation must auto-expand ef to max(k, ef_search) = 10
    std::vector<float> query(dim, 0.5f);
    auto results = index.search(query, 10, 3);
    ASSERT_EQ(results.size(), 10);
}

TEST_CASE(test_hnsw_dot_product_recall) {
    constexpr size_t num_vectors = 500;
    constexpr size_t dim = 64;
    constexpr size_t num_queries = 30;
    constexpr size_t k = 5;

    SyntheticVectorGenerator gen(4321);
    auto data = gen.generate_unit_sphere(num_vectors, dim);
    auto queries = gen.generate_unit_sphere(num_queries, dim);

    std::vector<VectorId> ids(num_vectors);
    std::iota(ids.begin(), ids.end(), 1);

    FlatIndex flat(dim, MetricType::DotProduct);
    flat.add_batch(ids, data);

    HnswConfig config{
        .m = 16,
        .max_m0 = 32,
        .ef_construction = 100,
        .ef_search = 64,
        .alpha = 1.0f,
        .random_seed = 42
    };
    HnswIndex hnsw(dim, MetricType::DotProduct, config);
    hnsw.add_batch(ids, data);

    double total_recall = 0.0;
    for (size_t q = 0; q < num_queries; ++q) {
        std::span<const float> query(&queries[q * dim], dim);
        auto ground_truth = flat.search(query, k);
        auto hnsw_results = hnsw.search(query, k);

        ASSERT_EQ(ground_truth.size(), k);
        ASSERT_EQ(hnsw_results.size(), k);

        std::unordered_set<VectorId> gt_ids;
        for (const auto& r : ground_truth) {
            gt_ids.insert(r.id);
        }

        size_t hits = 0;
        for (const auto& r : hnsw_results) {
            if (gt_ids.contains(r.id)) {
                hits++;
            }
        }
        total_recall += static_cast<double>(hits) / static_cast<double>(k);
    }

    const double avg_recall = total_recall / static_cast<double>(num_queries);
    std::cout << "[ Recall Test ] DotProduct Unit Sphere Recall@" << k << ": " << (avg_recall * 100.0) << "%\n";
    ASSERT_TRUE(avg_recall >= 0.95);
}

TEST_CASE(test_hnsw_nan_inf_validation) {
    HnswIndex index(4, MetricType::L2);
    std::vector<float> valid = {1.0f, 2.0f, 3.0f, 4.0f};
    index.add(1, valid);

    std::vector<float> nan_vec = {1.0f, NAN, 3.0f, 4.0f};
    std::vector<float> inf_vec = {1.0f, INFINITY, 3.0f, 4.0f};
    std::vector<float> neg_inf_vec = {-INFINITY, 2.0f, 3.0f, 4.0f};

    ASSERT_THROW(index.add(2, nan_vec), std::invalid_argument);
    ASSERT_THROW(index.add(3, inf_vec), std::invalid_argument);
    ASSERT_THROW(index.add(4, neg_inf_vec), std::invalid_argument);

    // Search with NaN / Inf query must throw
    ASSERT_THROW(index.search(nan_vec, 1), std::invalid_argument);
    ASSERT_THROW(index.search(inf_vec, 1), std::invalid_argument);
    ASSERT_THROW(index.search(neg_inf_vec, 1), std::invalid_argument);

    // search_batch with NaN / Inf query must throw
    ASSERT_THROW(index.search_batch(nan_vec, 1, 1), std::invalid_argument);
}

TEST_CASE(test_hnsw_ef_search_zero_validation) {
    HnswIndex index(4, MetricType::L2);
    std::vector<float> vec = {1.0f, 2.0f, 3.0f, 4.0f};
    index.add(1, vec);

    ASSERT_THROW(index.search(vec, 1, 0), std::invalid_argument);
    ASSERT_THROW(index.search_batch(vec, 1, 1, 0), std::invalid_argument);
}

TEST_CASE(test_hnsw_public_graph_methods_bounds_checks) {
    HnswIndex index(2, MetricType::L2);
    std::vector<float> v0 = {0.0f, 0.0f};
    std::vector<float> v1 = {1.0f, 0.0f};
    index.add(0, v0);
    index.add(1, v1);

    // 1. greedy_search_layer
    ASSERT_THROW(index.greedy_search_layer(nullptr, 0, 0), std::invalid_argument);
    ASSERT_THROW(index.greedy_search_layer(v0.data(), 999, 0), std::out_of_range);
    ASSERT_THROW(index.greedy_search_layer(v0.data(), 0, -1), std::out_of_range);
    ASSERT_THROW(index.greedy_search_layer(v0.data(), 0, 50), std::out_of_range);

    // 2. search_layer
    ASSERT_THROW(index.search_layer(nullptr, 0, 10, 0), std::invalid_argument);
    ASSERT_THROW(index.search_layer(v0.data(), 999, 10, 0), std::out_of_range);
    ASSERT_THROW(index.search_layer(v0.data(), 0, 0, 0), std::invalid_argument);
    ASSERT_THROW(index.search_layer(v0.data(), 0, 10, -1), std::out_of_range);
    ASSERT_THROW(index.search_layer(v0.data(), 0, 10, 50), std::out_of_range);

    // 3. select_neighbors_heuristic
    std::vector<Candidate> valid_cands = {{.dist = 1.0f, .id = 1}};
    std::vector<Candidate> invalid_cands = {{.dist = 1.0f, .id = 999}};

    ASSERT_THROW(index.select_neighbors_heuristic(999, valid_cands, 2, 1.0f, false), std::out_of_range);
    ASSERT_THROW(index.select_neighbors_heuristic(0, valid_cands, 2, 0.5f, false), std::invalid_argument);
    ASSERT_THROW(index.select_neighbors_heuristic(0, valid_cands, 2, NAN, false), std::invalid_argument);
    ASSERT_THROW(index.select_neighbors_heuristic(0, invalid_cands, 2, 1.0f, false), std::out_of_range);
}

TEST_CASE(test_hnsw_equidistant_tie_breaking_ef1) {
    // Equidistant tie-breaking test with ef_search = 1 and k = 1
    HnswIndex index(2, MetricType::L2);
    std::vector<float> v1 = {1.0f, 0.0f};
    std::vector<float> v2 = {-1.0f, 0.0f};

    // Vector 20 inserted first, then Vector 10
    index.add(20, v1);
    index.add(10, v2);

    std::vector<float> query = {0.0f, 0.0f};
    // Query with k = 1, ef_search = 1
    auto results = index.search(query, 1, 1);
    ASSERT_EQ(results.size(), 1);
    ASSERT_NEAR(results[0].distance, 1.0f, 1e-6f);
    // Smaller ID (10) must be chosen deterministically
    ASSERT_EQ(results[0].id, 10);
}

TEST_CASE(test_hnsw_dot_product_alpha_slack) {
    // In DotProduct space, D = -dot.
    // Base node at (1.0, 0.0).
    // Cand 1 at (0.9, 0.436) -> dot = 0.9, dist = -0.9
    // Cand 2 at (0.8, 0.6)   -> dot = 0.8, dist = -0.8
    // Dot(Cand 1, Cand 2) = 0.9*0.8 + 0.436*0.6 = 0.72 + 0.2616 = 0.9816 -> dist = -0.9816
    HnswConfig cfg{.m = 4, .max_m0 = 4, .alpha = 1.0f, .keep_pruned_connections = false};
    HnswIndex index(2, MetricType::DotProduct, cfg);

    std::vector<float> base = {1.0f, 0.0f};
    std::vector<float> c1 = {0.9f, 0.436f};
    std::vector<float> c2 = {0.8f, 0.6f};

    index.add(0, base);
    index.add(1, c1);
    index.add(2, c2);

    std::vector<Candidate> cands = {
        {.dist = -0.9f, .id = 1},
        {.dist = -0.8f, .id = 2}
    };

    // With alpha = 1.0, Cand 2 is pruned because Cand 1 covers it:
    // dist(c2, base) = -0.8 >= -0.9816 (dist(c2, c1))
    auto sel_strict = index.select_neighbors_heuristic(0, cands, 2, 1.0f, false);
    ASSERT_EQ(sel_strict.size(), 1);
    ASSERT_EQ(sel_strict[0], 1);

    // With alpha = 2.0 (relaxed slack), Cand 2 is retained:
    // dist(c2, base) = -0.8 < -0.9816 / 2.0 = -0.4908
    auto sel_relaxed = index.select_neighbors_heuristic(0, cands, 2, 2.0f, false);
    ASSERT_EQ(sel_relaxed.size(), 2);
    ASSERT_TRUE(std::find(sel_relaxed.begin(), sel_relaxed.end(), 2) != sel_relaxed.end());
}

TEST_CASE(test_hnsw_level_generation_clamping) {
    HnswConfig config{.m = 2, .random_seed = 42}; // m=2 yields large m_L
    HnswIndex index(4, MetricType::L2, config);

    for (size_t i = 0; i < 50000; ++i) {
        int lvl = index.generate_random_level();
        ASSERT_TRUE(lvl >= 0);
        ASSERT_TRUE(lvl <= HnswIndex::MAX_LEVEL);
    }
}

TEST_CASE(test_hnsw_add_exception_safety) {
    HnswIndex index(4, MetricType::L2);
    std::vector<float> v1 = {1.0f, 0.0f, 0.0f, 0.0f};
    index.add(10, v1);
    ASSERT_EQ(index.size(), 1);

    // Duplicate add throws invalid_argument
    ASSERT_THROW(index.add(10, v1), std::invalid_argument);
    ASSERT_EQ(index.size(), 1);
    ASSERT_TRUE(index.contains(10));

    // NaN add throws invalid_argument
    std::vector<float> bad_v = {NAN, 0.0f, 0.0f, 0.0f};
    ASSERT_THROW(index.add(20, bad_v), std::invalid_argument);
    ASSERT_EQ(index.size(), 1);
    ASSERT_FALSE(index.contains(20));

    // Valid subsequent add succeeds
    std::vector<float> v2 = {0.0f, 1.0f, 0.0f, 0.0f};
    index.add(20, v2);
    ASSERT_EQ(index.size(), 2);
    ASSERT_TRUE(index.contains(20));

    auto res = index.search(v2, 2);
    ASSERT_EQ(res.size(), 2);
    ASSERT_EQ(res[0].id, 20);
    ASSERT_NEAR(res[0].distance, 0.0f, 1e-6f);
}

TEST_CASE(test_hnsw_odd_dimension_support) {
    // Tests odd dimension D = 65 requiring masked remainder loads and 64-byte padded stride
    constexpr size_t dim = 65;
    constexpr size_t count = 80;
    constexpr size_t k = 5;

    SyntheticVectorGenerator gen(12345);
    auto data = gen.generate_uniform(count, dim, -2.0f, 2.0f);
    auto query = gen.generate_uniform(1, dim, -2.0f, 2.0f);

    std::vector<VectorId> ids(count);
    std::iota(ids.begin(), ids.end(), 1);

    FlatIndex flat(dim, MetricType::L2);
    flat.add_batch(ids, data);

    HnswConfig cfg{
        .m = 16,
        .max_m0 = 32,
        .ef_construction = 100,
        .ef_search = 64,
        .alpha = 1.0f,
        .random_seed = 42
    };
    HnswIndex hnsw(dim, MetricType::L2, cfg);
    hnsw.add_batch(ids, data);

    ASSERT_EQ(hnsw.dimension(), 65);
    ASSERT_EQ(hnsw.stride(), 80); // 65 rounded up to next multiple of 16 is 80

    auto gt = flat.search(query, k);
    auto hnsw_res = hnsw.search(query, k);

    ASSERT_EQ(gt.size(), k);
    ASSERT_EQ(hnsw_res.size(), k);

    std::unordered_set<VectorId> gt_set;
    for (const auto& r : gt) {
        gt_set.insert(r.id);
    }
    size_t hits = 0;
    for (const auto& r : hnsw_res) {
        if (gt_set.contains(r.id)) {
            hits++;
        }
    }
    const double recall = static_cast<double>(hits) / static_cast<double>(k);
    ASSERT_TRUE(recall >= 0.80); // top-k overlap
}

TEST_CASE(test_hnsw_add_batch_empty_ids_non_empty_vectors) {
    HnswIndex index(4, MetricType::L2);
    std::vector<VectorId> empty_ids;
    std::vector<float> non_empty_vectors = {1.0f, 2.0f, 3.0f, 4.0f};

    // When IDs is empty but vector buffer is non-empty, must throw std::invalid_argument
    ASSERT_THROW(index.add_batch(empty_ids, non_empty_vectors), std::invalid_argument);

    // When IDs is non-empty but vector buffer is empty, must throw std::invalid_argument
    std::vector<VectorId> non_empty_ids = {101};
    std::vector<float> empty_vectors;
    ASSERT_THROW(index.add_batch(non_empty_ids, empty_vectors), std::invalid_argument);

    // When IDs count * dimension does not match vector buffer size, must throw std::invalid_argument
    std::vector<VectorId> two_ids = {101, 102};
    ASSERT_THROW(index.add_batch(two_ids, non_empty_vectors), std::invalid_argument);

    // When both IDs and vector buffer are empty, add_batch is a valid no-op
    index.add_batch(empty_ids, empty_vectors);
    ASSERT_EQ(index.size(), 0);
}

namespace {

double measure_recall(const HnswIndex& index, const FlatIndex& flat,
                      const std::vector<float, AlignedAllocator<float, 64>>& queries,
                      size_t num_queries, size_t dim, size_t k, size_t ef) {
    size_t hits = 0;
    for (size_t q = 0; q < num_queries; ++q) {
        std::span<const float> query(&queries[q * dim], dim);
        const auto truth = flat.search(query, k);
        const auto got = index.search(query, k, ef);
        std::unordered_set<VectorId> truth_ids;
        for (const auto& r : truth) truth_ids.insert(r.id);
        for (const auto& r : got) hits += truth_ids.count(r.id);
    }
    return static_cast<double>(hits) / static_cast<double>(num_queries * k);
}

} // namespace

TEST_CASE(test_hnsw_parallel_build_quality_and_invariants) {
    const size_t dim = 32;
    const size_t n = 4000;
    const size_t num_queries = 100;
    const size_t k = 10;

    SyntheticVectorGenerator gen(2024);
    auto data = gen.generate_gaussian_clusters(n, dim, 8, 0.2f);
    auto queries = gen.generate_gaussian_clusters(num_queries, dim, 8, 0.25f);

    std::vector<VectorId> ids(n);
    std::iota(ids.begin(), ids.end(), VectorId{1000});

    FlatIndex flat(dim, MetricType::L2);
    flat.add_batch(ids, data);

    HnswIndex seq(dim, MetricType::L2);
    seq.add_batch(ids, data);

    HnswIndex par(dim, MetricType::L2);
    par.add_batch_parallel(ids, data, 4);

    ASSERT_EQ(par.size(), n);
    ASSERT_TRUE(par.contains(1000));
    ASSERT_TRUE(par.contains(static_cast<VectorId>(1000 + n - 1)));

    // Structural invariants: degree limits, no self loops, no duplicate edges, valid ids
    for (NodeId node = 0; node < par.size(); ++node) {
        for (int lc = 0; lc <= par.node_level(node); ++lc) {
            const auto& nbrs = par.node_neighbors(node, lc);
            const size_t limit = (lc == 0) ? par.config().max_m0 : par.config().m;
            ASSERT_TRUE(nbrs.size() <= limit);
            std::unordered_set<NodeId> unique(nbrs.begin(), nbrs.end());
            ASSERT_EQ(unique.size(), nbrs.size());
            for (NodeId nb : nbrs) {
                ASSERT_TRUE(nb != node);
                ASSERT_TRUE(nb < par.size());
                ASSERT_TRUE(par.node_level(nb) >= lc);
            }
        }
    }

    // Every stored vector must find itself as nearest neighbor (graph is connected enough)
    size_t self_found = 0;
    for (size_t i = 0; i < n; i += 20) {
        const auto res = par.search(std::span<const float>(&data[i * dim], dim), 1, 64);
        if (!res.empty() && res[0].id == ids[i]) ++self_found;
    }
    ASSERT_TRUE(self_found >= (n / 20) * 99 / 100);

    // Recall must be in the same league as the sequential build
    const double recall_seq = measure_recall(seq, flat, queries, num_queries, dim, k, 64);
    const double recall_par = measure_recall(par, flat, queries, num_queries, dim, k, 64);
    ASSERT_TRUE(recall_par >= 0.75);  // sanity floor; this clustered set is hard (sequential scores ~0.85 at ef=64)
    ASSERT_TRUE(recall_par >= recall_seq - 0.05);
}

TEST_CASE(test_hnsw_parallel_build_incremental_and_errors) {
    const size_t dim = 16;
    SyntheticVectorGenerator gen(7);
    auto data = gen.generate_uniform(600, dim);
    std::vector<VectorId> ids(600);
    std::iota(ids.begin(), ids.end(), VectorId{1});

    HnswIndex index(dim, MetricType::L2);
    // Append in two parallel batches to an index that already has content
    index.add_batch_parallel(std::span<const VectorId>(ids.data(), 300),
                             std::span<const float>(data.data(), 300 * dim), 3);
    ASSERT_EQ(index.size(), 300);
    index.add_batch_parallel(std::span<const VectorId>(ids.data() + 300, 300),
                             std::span<const float>(data.data() + 300 * dim, 300 * dim), 3);
    ASSERT_EQ(index.size(), 600);

    const auto res = index.search(std::span<const float>(&data[450 * dim], dim), 1, 64);
    ASSERT_EQ(res.size(), 1);
    ASSERT_EQ(res[0].id, ids[450]);

    // Duplicate id (against existing and within batch) and NaN must throw and leave index unchanged
    std::vector<float> one(dim, 0.5f);
    std::vector<VectorId> dup_existing = {5};
    ASSERT_THROW(index.add_batch_parallel(dup_existing, one, 2), std::invalid_argument);
    std::vector<VectorId> dup_within = {9001, 9001};
    std::vector<float> two(2 * dim, 0.5f);
    ASSERT_THROW(index.add_batch_parallel(dup_within, two, 2), std::invalid_argument);
    std::vector<float> bad(dim, 0.5f);
    bad[3] = std::numeric_limits<float>::quiet_NaN();
    std::vector<VectorId> bad_id = {9002};
    ASSERT_THROW(index.add_batch_parallel(bad_id, bad, 2), std::invalid_argument);
    ASSERT_EQ(index.size(), 600);

    // Sequential add still works after a parallel build (lock state fully torn down)
    index.add(7777, one);
    ASSERT_EQ(index.size(), 601);
}

} // namespace hnsw::test

int main() {
    return hnsw::test::run_all_tests();
}
