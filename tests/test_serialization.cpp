#include "test_framework.hpp"
#include "hnsw/serialization.hpp"
#include "hnsw/synthetic.hpp"

#include <vector>
#include <cmath>
#include <numeric>
#include <algorithm>
#include <filesystem>
#include <fstream>
#include <chrono>

namespace hnsw {

inline std::ostream& operator<<(std::ostream& os, MetricType m) {
    switch (m) {
        case MetricType::L2: return os << "MetricType::L2";
        case MetricType::Cosine: return os << "MetricType::Cosine";
        case MetricType::DotProduct: return os << "MetricType::DotProduct";
    }
    return os << static_cast<int>(m);
}

} // namespace hnsw

namespace hnsw::test {

namespace {

std::filesystem::path get_temp_test_dir() {
    const auto dir = std::filesystem::temp_directory_path() / ("hnsw_test_ser_" + std::to_string(
        std::chrono::high_resolution_clock::now().time_since_epoch().count()));
    std::filesystem::create_directories(dir);
    return dir;
}

struct TempDirCleaner {
    std::filesystem::path dir;
    ~TempDirCleaner() {
        std::error_code ec;
        std::filesystem::remove_all(dir, ec);
    }
};

void verify_results_match(
    const std::vector<SearchResult>& expected,
    const std::vector<SearchResult>& actual,
    float tol = 1e-5f
) {
    ASSERT_EQ(expected.size(), actual.size());
    for (size_t i = 0; i < expected.size(); ++i) {
        ASSERT_EQ(expected[i].id, actual[i].id);
        ASSERT_NEAR(expected[i].distance, actual[i].distance, tol);
    }
}

} // namespace

// =============================================================================
// FlatIndex Serialization & Mmap Parity
// =============================================================================

TEST_CASE(test_flat_index_roundtrip_and_mmap_l2) {
    const auto temp_dir = get_temp_test_dir();
    TempDirCleaner cleaner{temp_dir};
    const auto path = temp_dir / "flat_l2.bin";

    constexpr size_t dim = 32;
    constexpr size_t num_vecs = 200;
    SyntheticVectorGenerator gen(12345);
    auto dataset = gen.generate_gaussian_clusters(num_vecs, dim, 5, 0.2f);

    FlatIndex orig_index(dim, MetricType::L2);
    for (size_t i = 0; i < num_vecs; ++i) {
        orig_index.add(i + 1, std::span<const float>(&dataset[i * dim], dim));
    }

    // Save index
    save_index(orig_index, path);
    ASSERT_TRUE(std::filesystem::exists(path));

    // Inspect header
    auto header = inspect_index_file(path);
    ASSERT_EQ(header.dimension, dim);
    ASSERT_EQ(header.count, num_vecs);
    ASSERT_EQ(header.metric_type, static_cast<uint32_t>(MetricType::L2));
    ASSERT_EQ(header.index_type, static_cast<uint32_t>(IndexType::Flat));

    // In-memory load
    FlatIndex loaded_index = load_flat_index(path);
    ASSERT_EQ(loaded_index.size(), num_vecs);
    ASSERT_EQ(loaded_index.dimension(), dim);
    ASSERT_EQ(loaded_index.metric_type(), MetricType::L2);

    // Mmap index
    MmapFlatIndex mmap_index(path);
    ASSERT_EQ(mmap_index.size(), num_vecs);
    ASSERT_EQ(mmap_index.dimension(), dim);
    ASSERT_EQ(mmap_index.metric_type(), MetricType::L2);

    // Verify search fidelity across 20 query vectors
    SyntheticVectorGenerator qgen(99999);
    auto queries = qgen.generate_gaussian_clusters(20, dim, 5, 0.2f);
    for (size_t q = 0; q < 20; ++q) {
        auto query = std::span<const float>(&queries[q * dim], dim);
        auto orig_res = orig_index.search(query, 10);
        auto loaded_res = loaded_index.search(query, 10);
        auto mmap_res = mmap_index.search(query, 10);

        verify_results_match(orig_res, loaded_res);
        verify_results_match(orig_res, mmap_res);
    }

    // Retrieval and containment verification
    for (size_t i = 0; i < 10; ++i) {
        const VectorId vid = i + 1;
        ASSERT_TRUE(loaded_index.contains(vid));
        ASSERT_TRUE(mmap_index.contains(vid));

        auto orig_vec = orig_index.get_vector(vid);
        auto loaded_vec = loaded_index.get_vector(vid);
        auto mmap_vec = mmap_index.get_vector(vid);

        for (size_t d = 0; d < dim; ++d) {
            ASSERT_EQ(orig_vec[d], loaded_vec[d]);
            ASSERT_EQ(orig_vec[d], mmap_vec[d]);
        }
    }
    ASSERT_FALSE(loaded_index.contains(999999));
    ASSERT_FALSE(mmap_index.contains(999999));
}

TEST_CASE(test_flat_index_metrics_cosine_and_dot) {
    const auto temp_dir = get_temp_test_dir();
    TempDirCleaner cleaner{temp_dir};

    constexpr size_t dim = 16;
    constexpr size_t num_vecs = 100;
    SyntheticVectorGenerator gen(42);
    auto dataset = gen.generate_unit_sphere(num_vecs, dim);

    // Test Cosine
    {
        const auto path = temp_dir / "flat_cos.bin";
        FlatIndex orig(dim, MetricType::Cosine);
        for (size_t i = 0; i < num_vecs; ++i) {
            orig.add(i + 10, std::span<const float>(&dataset[i * dim], dim));
        }
        orig.save(path);

        FlatIndex loaded = FlatIndex::load(path);
        MmapFlatIndex mmap(path);

        auto query = std::span<const float>(&dataset[0], dim);
        auto res_orig = orig.search(query, 5);
        auto res_loaded = loaded.search(query, 5);
        auto res_mmap = mmap.search(query, 5);

        verify_results_match(res_orig, res_loaded);
        verify_results_match(res_orig, res_mmap);
    }

    // Test DotProduct
    {
        const auto path = temp_dir / "flat_dot.bin";
        FlatIndex orig(dim, MetricType::DotProduct);
        for (size_t i = 0; i < num_vecs; ++i) {
            orig.add(i + 20, std::span<const float>(&dataset[i * dim], dim));
        }
        orig.save(path);

        FlatIndex loaded = FlatIndex::load(path);
        MmapFlatIndex mmap(path);

        auto query = std::span<const float>(&dataset[0], dim);
        auto res_orig = orig.search(query, 5);
        auto res_loaded = loaded.search(query, 5);
        auto res_mmap = mmap.search(query, 5);

        verify_results_match(res_orig, res_loaded);
        verify_results_match(res_orig, res_mmap);
    }
}

// =============================================================================
// HnswIndex Serialization & Mmap Parity
// =============================================================================

TEST_CASE(test_hnsw_index_roundtrip_and_mmap_l2) {
    const auto temp_dir = get_temp_test_dir();
    TempDirCleaner cleaner{temp_dir};
    const auto path = temp_dir / "hnsw_l2.bin";

    constexpr size_t dim = 16;
    constexpr size_t num_vecs = 250;
    SyntheticVectorGenerator gen(4321);
    auto dataset = gen.generate_gaussian_clusters(num_vecs, dim, 4, 0.25f);

    HnswConfig config{
        .m = 16,
        .max_m0 = 32,
        .ef_construction = 80,
        .ef_search = 32,
        .alpha = 1.2f,
        .random_seed = 123
    };

    HnswIndex orig_index(dim, MetricType::L2, config);
    for (size_t i = 0; i < num_vecs; ++i) {
        orig_index.add(i + 1, std::span<const float>(&dataset[i * dim], dim));
    }

    // Save
    orig_index.save(path);
    ASSERT_TRUE(std::filesystem::exists(path));

    // Inspect Header
    auto header = inspect_index_file(path);
    ASSERT_EQ(header.dimension, dim);
    ASSERT_EQ(header.count, num_vecs);
    ASSERT_EQ(header.m, 16);
    ASSERT_EQ(header.max_m0, 32);
    ASSERT_EQ(header.ef_construction, 80);
    ASSERT_NEAR(header.alpha, 1.2f, 1e-5f);
    ASSERT_EQ(header.max_level, orig_index.max_level());
    ASSERT_EQ(header.enter_point, orig_index.entry_point());

    // In-memory load
    HnswIndex loaded_index = HnswIndex::load(path);
    ASSERT_EQ(loaded_index.size(), num_vecs);
    ASSERT_EQ(loaded_index.dimension(), dim);
    ASSERT_EQ(loaded_index.max_level(), orig_index.max_level());
    ASSERT_EQ(loaded_index.entry_point(), orig_index.entry_point());
    ASSERT_EQ(loaded_index.config().m, 16);
    ASSERT_EQ(loaded_index.config().max_m0, 32);
    ASSERT_NEAR(loaded_index.config().alpha, 1.2f, 1e-5f);

    // Mmap load
    MmapHnswIndex mmap_index(path);
    ASSERT_EQ(mmap_index.size(), num_vecs);
    ASSERT_EQ(mmap_index.dimension(), dim);
    ASSERT_EQ(mmap_index.max_level(), orig_index.max_level());
    ASSERT_EQ(mmap_index.entry_point(), orig_index.entry_point());

    // Graph topology fidelity check across all nodes
    for (NodeId u = 0; u < static_cast<NodeId>(num_vecs); ++u) {
        const int orig_lvl = orig_index.node_level(u);
        const int loaded_lvl = loaded_index.node_level(u);
        const int mmap_lvl = mmap_index.node_level(u);

        ASSERT_EQ(orig_lvl, loaded_lvl);
        ASSERT_EQ(orig_lvl, mmap_lvl);

        for (int lc = 0; lc <= orig_lvl; ++lc) {
            const auto& orig_nbrs = orig_index.node_neighbors(u, lc);
            const auto& loaded_nbrs = loaded_index.node_neighbors(u, lc);
            const auto mmap_nbrs = mmap_index.node_neighbors(u, lc);

            ASSERT_EQ(orig_nbrs.size(), loaded_nbrs.size());
            ASSERT_EQ(orig_nbrs.size(), mmap_nbrs.size());

            for (size_t n = 0; n < orig_nbrs.size(); ++n) {
                ASSERT_EQ(orig_nbrs[n], loaded_nbrs[n]);
                ASSERT_EQ(orig_nbrs[n], mmap_nbrs[n]);
            }
        }
    }

    // Search parity check across different ef_search settings
    SyntheticVectorGenerator qgen(77777);
    auto queries = qgen.generate_gaussian_clusters(25, dim, 4, 0.25f);
    const std::vector<size_t> test_efs = {16, 32, 64, 100};

    for (size_t ef : test_efs) {
        for (size_t q = 0; q < 25; ++q) {
            auto query = std::span<const float>(&queries[q * dim], dim);
            auto orig_res = orig_index.search(query, 10, ef);
            auto loaded_res = loaded_index.search(query, 10, ef);
            auto mmap_res = mmap_index.search(query, 10, ef);

            verify_results_match(orig_res, loaded_res);
            verify_results_match(orig_res, mmap_res);
        }
    }

    // Vector retrieval and containment check
    for (size_t i = 0; i < 15; ++i) {
        const VectorId vid = i + 1;
        ASSERT_TRUE(loaded_index.contains(vid));
        ASSERT_TRUE(mmap_index.contains(vid));

        auto orig_vec = orig_index.get_vector(vid);
        auto loaded_vec = loaded_index.get_vector(vid);
        auto mmap_vec = mmap_index.get_vector(vid);

        for (size_t d = 0; d < dim; ++d) {
            ASSERT_EQ(orig_vec[d], loaded_vec[d]);
            ASSERT_EQ(orig_vec[d], mmap_vec[d]);
        }

        auto mmap_by_node = mmap_index.get_vector_by_node(static_cast<NodeId>(i));
        for (size_t d = 0; d < dim; ++d) {
            ASSERT_EQ(orig_vec[d], mmap_by_node[d]);
        }
    }
    ASSERT_FALSE(loaded_index.contains(888888));
    ASSERT_FALSE(mmap_index.contains(888888));
}

TEST_CASE(test_hnsw_index_metrics_cosine_and_dot) {
    const auto temp_dir = get_temp_test_dir();
    TempDirCleaner cleaner{temp_dir};

    constexpr size_t dim = 16;
    constexpr size_t num_vecs = 150;
    SyntheticVectorGenerator gen(789);
    auto dataset = gen.generate_unit_sphere(num_vecs, dim);

    // Cosine
    {
        const auto path = temp_dir / "hnsw_cos.bin";
        HnswIndex orig(dim, MetricType::Cosine);
        for (size_t i = 0; i < num_vecs; ++i) {
            orig.add(i + 1, std::span<const float>(&dataset[i * dim], dim));
        }
        orig.save(path);

        HnswIndex loaded = HnswIndex::load(path);
        MmapHnswIndex mmap(path);

        auto query = std::span<const float>(&dataset[0], dim);
        auto res_orig = orig.search(query, 10);
        auto res_loaded = loaded.search(query, 10);
        auto res_mmap = mmap.search(query, 10);

        verify_results_match(res_orig, res_loaded);
        verify_results_match(res_orig, res_mmap);
    }

    // DotProduct
    {
        const auto path = temp_dir / "hnsw_dot.bin";
        HnswIndex orig(dim, MetricType::DotProduct);
        for (size_t i = 0; i < num_vecs; ++i) {
            orig.add(i + 1, std::span<const float>(&dataset[i * dim], dim));
        }
        orig.save(path);

        HnswIndex loaded = HnswIndex::load(path);
        MmapHnswIndex mmap(path);

        auto query = std::span<const float>(&dataset[0], dim);
        auto res_orig = orig.search(query, 10);
        auto res_loaded = loaded.search(query, 10);
        auto res_mmap = mmap.search(query, 10);

        verify_results_match(res_orig, res_loaded);
        verify_results_match(res_orig, res_mmap);
    }
}

// =============================================================================
// FlatIndexSQ8 Serialization & Mmap Parity
// =============================================================================

TEST_CASE(test_flat_index_sq8_roundtrip_and_mmap) {
    const auto temp_dir = get_temp_test_dir();
    TempDirCleaner cleaner{temp_dir};
    const auto path = temp_dir / "flat_sq8.bin";

    constexpr size_t dim = 32;
    constexpr size_t num_vecs = 200;
    SyntheticVectorGenerator gen(55555);
    auto dataset = gen.generate_gaussian_clusters(num_vecs, dim, 5, 0.2f);

    FlatIndexSQ8 orig(dim, MetricType::L2);
    for (size_t i = 0; i < num_vecs; ++i) {
        orig.add(i + 1, std::span<const float>(&dataset[i * dim], dim));
    }

    orig.save(path);
    ASSERT_TRUE(std::filesystem::exists(path));

    auto header = inspect_index_file(path);
    ASSERT_EQ(header.index_type, static_cast<uint32_t>(IndexType::FlatSQ8));
    ASSERT_EQ(header.dimension, dim);
    ASSERT_EQ(header.count, num_vecs);

    FlatIndexSQ8 loaded = FlatIndexSQ8::load(path);
    MmapFlatIndexSQ8 mmap(path);

    ASSERT_EQ(loaded.size(), num_vecs);
    ASSERT_EQ(mmap.size(), num_vecs);
    ASSERT_TRUE(mmap.verify_integrity());
    ASSERT_TRUE(verify_index_file(path));

    // Search parity
    SyntheticVectorGenerator qgen(66666);
    auto queries = qgen.generate_gaussian_clusters(20, dim, 5, 0.2f);
    for (size_t q = 0; q < 20; ++q) {
        auto query = std::span<const float>(&queries[q * dim], dim);
        auto res_orig = orig.search(query, 10);
        auto res_loaded = loaded.search(query, 10);
        auto res_mmap = mmap.search(query, 10);

        verify_results_match(res_orig, res_loaded);
        verify_results_match(res_orig, res_mmap);
    }

    // Reconstruction parity
    for (size_t i = 0; i < 10; ++i) {
        const VectorId vid = i + 1;
        auto rec_orig = orig.reconstruct(vid);
        auto rec_loaded = loaded.reconstruct(vid);
        auto rec_mmap = mmap.reconstruct(vid);

        for (size_t d = 0; d < dim; ++d) {
            ASSERT_EQ(rec_orig[d], rec_loaded[d]);
            ASSERT_EQ(rec_orig[d], rec_mmap[d]);
        }
    }
}

TEST_CASE(test_flat_index_sq8_metrics_cosine_and_dot) {
    const auto temp_dir = get_temp_test_dir();
    TempDirCleaner cleaner{temp_dir};

    constexpr size_t dim = 16;
    constexpr size_t num_vecs = 100;
    SyntheticVectorGenerator gen(4242);
    auto dataset = gen.generate_unit_sphere(num_vecs, dim);

    // Cosine
    {
        const auto path = temp_dir / "flat_sq8_cos.bin";
        FlatIndexSQ8 orig(dim, MetricType::Cosine);
        for (size_t i = 0; i < num_vecs; ++i) {
            orig.add(i + 1, std::span<const float>(&dataset[i * dim], dim));
        }
        orig.save(path);

        FlatIndexSQ8 loaded = FlatIndexSQ8::load(path);
        MmapFlatIndexSQ8 mmap(path);
        ASSERT_TRUE(mmap.verify_integrity());

        auto query = std::span<const float>(&dataset[0], dim);
        auto res_orig = orig.search(query, 5);
        auto res_loaded = loaded.search(query, 5);
        auto res_mmap = mmap.search(query, 5);

        verify_results_match(res_orig, res_loaded);
        verify_results_match(res_orig, res_mmap);
    }

    // DotProduct
    {
        const auto path = temp_dir / "flat_sq8_dot.bin";
        FlatIndexSQ8 orig(dim, MetricType::DotProduct);
        for (size_t i = 0; i < num_vecs; ++i) {
            orig.add(i + 1, std::span<const float>(&dataset[i * dim], dim));
        }
        orig.save(path);

        FlatIndexSQ8 loaded = FlatIndexSQ8::load(path);
        MmapFlatIndexSQ8 mmap(path);
        ASSERT_TRUE(mmap.verify_integrity());

        auto query = std::span<const float>(&dataset[0], dim);
        auto res_orig = orig.search(query, 5);
        auto res_loaded = loaded.search(query, 5);
        auto res_mmap = mmap.search(query, 5);

        verify_results_match(res_orig, res_loaded);
        verify_results_match(res_orig, res_mmap);
    }
}

TEST_CASE(test_flat_index_sq8_arbitrary_counts_padding) {
    const auto temp_dir = get_temp_test_dir();
    TempDirCleaner cleaner{temp_dir};

    // Test non-multiples of 8 counts to verify 64-byte padding correctness
    const std::vector<size_t> test_counts = {3, 7, 9, 13, 17};
    constexpr size_t dim = 16;
    SyntheticVectorGenerator gen(9876);

    for (size_t count : test_counts) {
        const auto path = temp_dir / ("flat_sq8_cnt_" + std::to_string(count) + ".bin");
        auto dataset = gen.generate_gaussian_clusters(count, dim, 2, 0.1f);

        FlatIndexSQ8 orig(dim, MetricType::L2);
        for (size_t i = 0; i < count; ++i) {
            orig.add(i + 1, std::span<const float>(&dataset[i * dim], dim));
        }
        orig.save(path);

        FlatIndexSQ8 loaded = FlatIndexSQ8::load(path);
        MmapFlatIndexSQ8 mmap(path);

        ASSERT_EQ(loaded.size(), count);
        ASSERT_EQ(mmap.size(), count);
        ASSERT_TRUE(mmap.verify_integrity());

        auto query = std::span<const float>(&dataset[0], dim);
        auto res_orig = orig.search(query, std::min<size_t>(count, 5));
        auto res_loaded = loaded.search(query, std::min<size_t>(count, 5));
        auto res_mmap = mmap.search(query, std::min<size_t>(count, 5));

        verify_results_match(res_orig, res_loaded);
        verify_results_match(res_orig, res_mmap);
    }
}

// =============================================================================
// HnswIndexSQ8 Serialization & Mmap Parity
// =============================================================================

TEST_CASE(test_hnsw_index_sq8_roundtrip_and_mmap) {
    const auto temp_dir = get_temp_test_dir();
    TempDirCleaner cleaner{temp_dir};
    const auto path = temp_dir / "hnsw_sq8.bin";

    constexpr size_t dim = 16;
    constexpr size_t num_vecs = 200;
    SyntheticVectorGenerator gen(11111);
    auto dataset = gen.generate_gaussian_clusters(num_vecs, dim, 4, 0.25f);

    HnswConfig config{
        .m = 16,
        .max_m0 = 32,
        .ef_construction = 80,
        .ef_search = 32,
        .alpha = 1.0f,
        .random_seed = 42
    };

    HnswIndexSQ8 orig(dim, MetricType::L2, config);
    for (size_t i = 0; i < num_vecs; ++i) {
        orig.add(i + 1, std::span<const float>(&dataset[i * dim], dim));
    }

    orig.save(path);
    ASSERT_TRUE(std::filesystem::exists(path));

    auto header = inspect_index_file(path);
    ASSERT_EQ(header.index_type, static_cast<uint32_t>(IndexType::HnswSQ8));
    ASSERT_EQ(header.count, num_vecs);

    HnswIndexSQ8 loaded = HnswIndexSQ8::load(path);
    MmapHnswIndexSQ8 mmap(path);

    ASSERT_EQ(loaded.size(), num_vecs);
    ASSERT_EQ(mmap.size(), num_vecs);
    ASSERT_EQ(loaded.max_level(), orig.max_level());
    ASSERT_EQ(mmap.max_level(), orig.max_level());
    ASSERT_TRUE(mmap.verify_integrity());
    ASSERT_TRUE(verify_index_file(path));

    // Graph parity
    for (NodeId u = 0; u < static_cast<NodeId>(num_vecs); ++u) {
        ASSERT_EQ(orig.node_level(u), loaded.node_level(u));
        ASSERT_EQ(orig.node_level(u), mmap.node_level(u));

        for (int lc = 0; lc <= orig.node_level(u); ++lc) {
            const auto& orig_nbrs = orig.node_neighbors(u, lc);
            const auto& loaded_nbrs = loaded.node_neighbors(u, lc);
            const auto mmap_nbrs = mmap.node_neighbors(u, lc);

            ASSERT_EQ(orig_nbrs.size(), loaded_nbrs.size());
            ASSERT_EQ(orig_nbrs.size(), mmap_nbrs.size());

            for (size_t n = 0; n < orig_nbrs.size(); ++n) {
                ASSERT_EQ(orig_nbrs[n], loaded_nbrs[n]);
                ASSERT_EQ(orig_nbrs[n], mmap_nbrs[n]);
            }
        }
    }

    // Search parity
    SyntheticVectorGenerator qgen(22222);
    auto queries = qgen.generate_gaussian_clusters(20, dim, 4, 0.25f);
    for (size_t q = 0; q < 20; ++q) {
        auto query = std::span<const float>(&queries[q * dim], dim);
        auto res_orig = orig.search(query, 10);
        auto res_loaded = loaded.search(query, 10);
        auto res_mmap = mmap.search(query, 10);

        verify_results_match(res_orig, res_loaded);
        verify_results_match(res_orig, res_mmap);
    }
}

TEST_CASE(test_hnsw_index_sq8_metrics_cosine_and_dot) {
    const auto temp_dir = get_temp_test_dir();
    TempDirCleaner cleaner{temp_dir};

    constexpr size_t dim = 16;
    constexpr size_t num_vecs = 150;
    SyntheticVectorGenerator gen(33333);
    auto dataset = gen.generate_unit_sphere(num_vecs, dim);

    // Cosine
    {
        const auto path = temp_dir / "hnsw_sq8_cos.bin";
        HnswIndexSQ8 orig(dim, MetricType::Cosine);
        for (size_t i = 0; i < num_vecs; ++i) {
            orig.add(i + 1, std::span<const float>(&dataset[i * dim], dim));
        }
        orig.save(path);

        HnswIndexSQ8 loaded = HnswIndexSQ8::load(path);
        MmapHnswIndexSQ8 mmap(path);
        ASSERT_TRUE(mmap.verify_integrity());

        auto query = std::span<const float>(&dataset[0], dim);
        auto res_orig = orig.search(query, 10);
        auto res_loaded = loaded.search(query, 10);
        auto res_mmap = mmap.search(query, 10);

        verify_results_match(res_orig, res_loaded);
        verify_results_match(res_orig, res_mmap);
    }

    // DotProduct
    {
        const auto path = temp_dir / "hnsw_sq8_dot.bin";
        HnswIndexSQ8 orig(dim, MetricType::DotProduct);
        for (size_t i = 0; i < num_vecs; ++i) {
            orig.add(i + 1, std::span<const float>(&dataset[i * dim], dim));
        }
        orig.save(path);

        HnswIndexSQ8 loaded = HnswIndexSQ8::load(path);
        MmapHnswIndexSQ8 mmap(path);
        ASSERT_TRUE(mmap.verify_integrity());

        auto query = std::span<const float>(&dataset[0], dim);
        auto res_orig = orig.search(query, 10);
        auto res_loaded = loaded.search(query, 10);
        auto res_mmap = mmap.search(query, 10);

        verify_results_match(res_orig, res_loaded);
        verify_results_match(res_orig, res_mmap);
    }
}

// =============================================================================
// Edge Cases: Empty Index & Single Element
// =============================================================================

TEST_CASE(test_serialization_empty_indices) {
    const auto temp_dir = get_temp_test_dir();
    TempDirCleaner cleaner{temp_dir};

    // Flat Empty
    {
        const auto path = temp_dir / "empty_flat.bin";
        FlatIndex orig(16, MetricType::L2);
        orig.save(path);

        FlatIndex loaded = FlatIndex::load(path);
        ASSERT_EQ(loaded.size(), 0);

        std::vector<float> query(16, 1.0f);
        ASSERT_TRUE(loaded.search(query, 5).empty());

        MmapFlatIndex mmap(path);
        ASSERT_EQ(mmap.size(), 0);
        ASSERT_TRUE(mmap.empty());
        ASSERT_TRUE(mmap.search(query, 5).empty());
    }

    // HNSW Empty
    {
        const auto path = temp_dir / "empty_hnsw.bin";
        HnswIndex orig(16, MetricType::L2);
        orig.save(path);

        HnswIndex loaded = HnswIndex::load(path);
        ASSERT_EQ(loaded.size(), 0);
        ASSERT_EQ(loaded.max_level(), -1);

        std::vector<float> query(16, 1.0f);
        ASSERT_TRUE(loaded.search(query, 5).empty());

        MmapHnswIndex mmap(path);
        ASSERT_EQ(mmap.size(), 0);
        ASSERT_TRUE(mmap.empty());
        ASSERT_TRUE(mmap.search(query, 5).empty());
    }

    // FlatSQ8 Empty
    {
        const auto path = temp_dir / "empty_flat_sq8.bin";
        FlatIndexSQ8 orig(16, MetricType::L2);
        orig.save(path);

        FlatIndexSQ8 loaded = FlatIndexSQ8::load(path);
        ASSERT_EQ(loaded.size(), 0);

        std::vector<float> query(16, 1.0f);
        ASSERT_TRUE(loaded.search(query, 5).empty());

        MmapFlatIndexSQ8 mmap(path);
        ASSERT_EQ(mmap.size(), 0);
        ASSERT_TRUE(mmap.search(query, 5).empty());
    }

    // HnswSQ8 Empty
    {
        const auto path = temp_dir / "empty_hnsw_sq8.bin";
        HnswIndexSQ8 orig(16, MetricType::L2);
        orig.save(path);

        HnswIndexSQ8 loaded = HnswIndexSQ8::load(path);
        ASSERT_EQ(loaded.size(), 0);

        std::vector<float> query(16, 1.0f);
        ASSERT_TRUE(loaded.search(query, 5).empty());

        MmapHnswIndexSQ8 mmap(path);
        ASSERT_EQ(mmap.size(), 0);
        ASSERT_TRUE(mmap.search(query, 5).empty());
    }
}

TEST_CASE(test_serialization_single_element) {
    const auto temp_dir = get_temp_test_dir();
    TempDirCleaner cleaner{temp_dir};
    const auto path = temp_dir / "single_hnsw.bin";

    std::vector<float> vec = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f};
    HnswIndex orig(8, MetricType::L2);
    orig.add(42, vec);

    orig.save(path);

    HnswIndex loaded = HnswIndex::load(path);
    ASSERT_EQ(loaded.size(), 1);
    ASSERT_TRUE(loaded.contains(42));
    auto res_loaded = loaded.search(vec, 5);
    ASSERT_EQ(res_loaded.size(), 1);
    ASSERT_EQ(res_loaded[0].id, 42);
    ASSERT_NEAR(res_loaded[0].distance, 0.0f, 1e-6f);

    MmapHnswIndex mmap(path);
    ASSERT_EQ(mmap.size(), 1);
    ASSERT_TRUE(mmap.contains(42));
    auto res_mmap = mmap.search(vec, 5);
    ASSERT_EQ(res_mmap.size(), 1);
    ASSERT_EQ(res_mmap[0].id, 42);
    ASSERT_NEAR(res_mmap[0].distance, 0.0f, 1e-6f);

    // FlatIndex single element
    {
        const auto path_flat = temp_dir / "single_flat.bin";
        FlatIndex orig_flat(8, MetricType::L2);
        orig_flat.add(42, vec);
        orig_flat.save(path_flat);

        FlatIndex loaded_flat = FlatIndex::load(path_flat);
        ASSERT_EQ(loaded_flat.size(), 1);
        ASSERT_TRUE(loaded_flat.contains(42));
        auto r_load = loaded_flat.search(vec, 5);
        ASSERT_EQ(r_load.size(), 1);
        ASSERT_EQ(r_load[0].id, 42);

        MmapFlatIndex mmap_flat(path_flat);
        ASSERT_EQ(mmap_flat.size(), 1);
        ASSERT_TRUE(mmap_flat.contains(42));
        auto r_mmap = mmap_flat.search(vec, 5);
        ASSERT_EQ(r_mmap.size(), 1);
        ASSERT_EQ(r_mmap[0].id, 42);
    }

    // FlatIndexSQ8 single element
    {
        const auto path_sq8 = temp_dir / "single_flat_sq8.bin";
        FlatIndexSQ8 orig_sq8(8, MetricType::L2);
        orig_sq8.add(42, vec);
        orig_sq8.save(path_sq8);

        FlatIndexSQ8 loaded_sq8 = FlatIndexSQ8::load(path_sq8);
        ASSERT_EQ(loaded_sq8.size(), 1);
        ASSERT_TRUE(loaded_sq8.contains(42));

        MmapFlatIndexSQ8 mmap_sq8(path_sq8);
        ASSERT_EQ(mmap_sq8.size(), 1);
        ASSERT_TRUE(mmap_sq8.contains(42));
    }

    // HnswIndexSQ8 single element
    {
        const auto path_hnsw_sq8 = temp_dir / "single_hnsw_sq8.bin";
        HnswIndexSQ8 orig_hsq8(8, MetricType::L2);
        orig_hsq8.add(42, vec);
        orig_hsq8.save(path_hnsw_sq8);

        HnswIndexSQ8 loaded_hsq8 = HnswIndexSQ8::load(path_hnsw_sq8);
        ASSERT_EQ(loaded_hsq8.size(), 1);
        ASSERT_TRUE(loaded_hsq8.contains(42));

        MmapHnswIndexSQ8 mmap_hsq8(path_hnsw_sq8);
        ASSERT_EQ(mmap_hsq8.size(), 1);
        ASSERT_TRUE(mmap_hsq8.contains(42));
    }
}

// =============================================================================
// Corrupted File Defenses & Robustness
// =============================================================================

TEST_CASE(test_corrupted_file_defenses) {
    const auto temp_dir = get_temp_test_dir();
    TempDirCleaner cleaner{temp_dir};
    const auto valid_path = temp_dir / "valid.bin";

    FlatIndex orig(8, MetricType::L2);
    std::vector<float> vec(8, 1.0f);
    orig.add(1, vec);
    orig.save(valid_path);

    // 1. Non-existent path
    ASSERT_THROW(load_flat_index(temp_dir / "does_not_exist.bin"), std::runtime_error);
    ASSERT_THROW(MmapFlatIndex(temp_dir / "does_not_exist.bin"), std::runtime_error);

    // 2. Directory path
    ASSERT_THROW(load_flat_index(temp_dir), std::runtime_error);
    ASSERT_THROW(MmapFlatIndex(temp_dir), std::runtime_error);

    // 3. Truncated header (fewer than 256 bytes)
    {
        const auto trunc_path = temp_dir / "trunc_header.bin";
        std::ofstream out(trunc_path, std::ios::binary);
        char buf[50] = {0};
        out.write(buf, 50);
        out.close();

        ASSERT_THROW(load_flat_index(trunc_path), std::runtime_error);
        ASSERT_THROW(MmapFlatIndex(trunc_path), std::runtime_error);
    }

    // 4. Bad magic header
    {
        const auto bad_magic_path = temp_dir / "bad_magic.bin";
        std::filesystem::copy_file(valid_path, bad_magic_path);
        std::fstream file(bad_magic_path, std::ios::in | std::ios::out | std::ios::binary);
        file.seekp(0);
        file.write("NOPE", 4);
        file.close();

        ASSERT_THROW(load_flat_index(bad_magic_path), std::runtime_error);
        ASSERT_THROW(MmapFlatIndex(bad_magic_path), std::runtime_error);
    }

    // 5. Unsupported version
    {
        const auto bad_ver_path = temp_dir / "bad_ver.bin";
        std::filesystem::copy_file(valid_path, bad_ver_path);
        std::fstream file(bad_ver_path, std::ios::in | std::ios::out | std::ios::binary);
        uint32_t bad_ver = 999;
        file.seekp(4);
        file.write(reinterpret_cast<const char*>(&bad_ver), 4);
        file.close();

        ASSERT_THROW(load_flat_index(bad_ver_path), std::runtime_error);
        ASSERT_THROW(MmapFlatIndex(bad_ver_path), std::runtime_error);
    }

    // 6. Endianness mismatch
    {
        const auto bad_end_path = temp_dir / "bad_end.bin";
        std::filesystem::copy_file(valid_path, bad_end_path);
        std::fstream file(bad_end_path, std::ios::in | std::ios::out | std::ios::binary);
        uint32_t bad_end = 0x11223344;
        file.seekp(8);
        file.write(reinterpret_cast<const char*>(&bad_end), 4);
        file.close();

        ASSERT_THROW(load_flat_index(bad_end_path), std::runtime_error);
        ASSERT_THROW(MmapFlatIndex(bad_end_path), std::runtime_error);
    }

    // 7. Index type mismatch (try loading Flat file as HnswIndex)
    {
        ASSERT_THROW(load_hnsw_index(valid_path), std::runtime_error);
        ASSERT_THROW(MmapHnswIndex(valid_path), std::runtime_error);
        ASSERT_THROW(load_flat_index_sq8(valid_path), std::runtime_error);
        ASSERT_THROW(MmapFlatIndexSQ8(valid_path), std::runtime_error);
    }

    // 8. Corrupted header checksum (bit flip)
    {
        const auto bitflip_path = temp_dir / "bitflip.bin";
        std::filesystem::copy_file(valid_path, bitflip_path);
        std::fstream file(bitflip_path, std::ios::in | std::ios::out | std::ios::binary);
        uint64_t fake_dim = 12345;
        file.seekp(24); // dimension offset in header
        file.write(reinterpret_cast<const char*>(&fake_dim), sizeof(fake_dim));
        file.close();

        ASSERT_THROW(load_flat_index(bitflip_path), std::runtime_error);
        ASSERT_THROW(MmapFlatIndex(bitflip_path), std::runtime_error);
    }

    // 9. Truncated payload (file size is less than total_file_size)
    {
        const auto trunc_payload_path = temp_dir / "trunc_payload.bin";
        const size_t original_sz = std::filesystem::file_size(valid_path);
        std::ifstream in(valid_path, std::ios::binary);
        std::vector<char> buffer(original_sz - 10);
        in.read(buffer.data(), static_cast<std::streamsize>(buffer.size()));
        in.close();

        std::ofstream out(trunc_payload_path, std::ios::binary);
        out.write(buffer.data(), static_cast<std::streamsize>(buffer.size()));
        out.close();

        ASSERT_THROW(load_flat_index(trunc_payload_path), std::runtime_error);
        ASSERT_THROW(MmapFlatIndex(trunc_payload_path), std::runtime_error);
    }

    // 10. Corrupted payload (bit flip in payload detected by checksum)
    {
        const auto corrupt_payload_path = temp_dir / "corrupt_payload.bin";
        std::filesystem::copy_file(valid_path, corrupt_payload_path);
        std::fstream file(corrupt_payload_path, std::ios::in | std::ios::out | std::ios::binary);
        file.seekp(300); // within vectors data section
        char c = 0x77;
        file.write(&c, 1);
        file.close();

        // In-memory loading must detect payload corruption and reject the file
        ASSERT_THROW(load_flat_index(corrupt_payload_path), std::runtime_error);

        // verify_index_file must report false on corrupt payload and true on valid file
        ASSERT_FALSE(verify_index_file(corrupt_payload_path));
        ASSERT_TRUE(verify_index_file(valid_path));

        // Memory-mapped file verify_integrity must detect payload corruption
        MmapFlatIndex mmap_corrupt(corrupt_payload_path);
        ASSERT_FALSE(mmap_corrupt.verify_integrity());

        MmapFlatIndex mmap_valid(valid_path);
        ASSERT_TRUE(mmap_valid.verify_integrity());
    }

    // 11. Mismatched dimension (dimension == 0)
    {
        const auto zero_dim_path = temp_dir / "zero_dim.bin";
        std::filesystem::copy_file(valid_path, zero_dim_path);
        std::fstream file(zero_dim_path, std::ios::in | std::ios::out | std::ios::binary);
        FileHeader h{};
        file.read(reinterpret_cast<char*>(&h), sizeof(FileHeader));
        h.dimension = 0;
        h.header_checksum = compute_header_checksum(h);
        file.seekp(0);
        file.write(reinterpret_cast<const char*>(&h), sizeof(FileHeader));
        file.close();

        ASSERT_THROW(load_flat_index(zero_dim_path), std::runtime_error);
        ASSERT_THROW(MmapFlatIndex(zero_dim_path), std::runtime_error);
    }

    // 12. Corrupted section offsets (unaligned offset)
    {
        const auto unaligned_path = temp_dir / "unaligned_off.bin";
        std::filesystem::copy_file(valid_path, unaligned_path);
        std::fstream file(unaligned_path, std::ios::in | std::ios::out | std::ios::binary);
        FileHeader h{};
        file.read(reinterpret_cast<char*>(&h), sizeof(FileHeader));
        h.ids_offset = 257; // unaligned (not divisible by 64)
        h.header_checksum = compute_header_checksum(h);
        file.seekp(0);
        file.write(reinterpret_cast<const char*>(&h), sizeof(FileHeader));
        file.close();

        ASSERT_THROW(load_flat_index(unaligned_path), std::runtime_error);
        ASSERT_THROW(MmapFlatIndex(unaligned_path), std::runtime_error);
    }

    // 13. Corrupted section offsets (overlapping sections)
    {
        const auto overlap_path = temp_dir / "overlap.bin";
        std::filesystem::copy_file(valid_path, overlap_path);
        std::fstream file(overlap_path, std::ios::in | std::ios::out | std::ios::binary);
        FileHeader h{};
        file.read(reinterpret_cast<char*>(&h), sizeof(FileHeader));
        h.vectors_offset = h.ids_offset; // overlapping IDs and vectors
        h.header_checksum = compute_header_checksum(h);
        file.seekp(0);
        file.write(reinterpret_cast<const char*>(&h), sizeof(FileHeader));
        file.close();

        ASSERT_THROW(load_flat_index(overlap_path), std::runtime_error);
        ASSERT_THROW(MmapFlatIndex(overlap_path), std::runtime_error);
    }

    // 14. Corrupted HNSW parameters (enter_point out of bounds)
    {
        const auto hnsw_valid_path = temp_dir / "hnsw_valid.bin";
        HnswIndex h_orig(8, MetricType::L2);
        h_orig.add(1, vec);
        h_orig.save(hnsw_valid_path);

        const auto bad_ep_path = temp_dir / "bad_ep.bin";
        std::filesystem::copy_file(hnsw_valid_path, bad_ep_path);
        std::fstream file(bad_ep_path, std::ios::in | std::ios::out | std::ios::binary);
        FileHeader h{};
        file.read(reinterpret_cast<char*>(&h), sizeof(FileHeader));
        h.enter_point = 999999; // invalid enter point
        h.header_checksum = compute_header_checksum(h);
        file.seekp(0);
        file.write(reinterpret_cast<const char*>(&h), sizeof(FileHeader));
        file.close();

        ASSERT_THROW(load_hnsw_index(bad_ep_path), std::runtime_error);
        ASSERT_THROW(MmapHnswIndex(bad_ep_path), std::runtime_error);
    }
}

// =============================================================================
// Atomic Write Pattern Verification
// =============================================================================

TEST_CASE(test_atomic_write_replacement) {
    const auto temp_dir = get_temp_test_dir();
    TempDirCleaner cleaner{temp_dir};
    const auto path = temp_dir / "atomic.bin";

    FlatIndex index1(8, MetricType::L2);
    std::vector<float> vec1(8, 1.0f);
    index1.add(10, vec1);
    index1.save(path);

    ASSERT_EQ(FlatIndex::load(path).size(), 1);

    // Overwrite with larger index
    FlatIndex index2(8, MetricType::L2);
    for (size_t i = 0; i < 50; ++i) {
        std::vector<float> v(8, static_cast<float>(i));
        index2.add(i + 1, v);
    }
    index2.save(path);

    FlatIndex loaded2 = FlatIndex::load(path);
    ASSERT_EQ(loaded2.size(), 50);

    // Verify no temporary files left in directory
    for (const auto& entry : std::filesystem::directory_iterator(temp_dir)) {
        ASSERT_TRUE(entry.path().filename().string().find(".tmp.") == std::string::npos);
    }
}

// =============================================================================
// Empty and Truncated File Mmap Verification
// =============================================================================

TEST_CASE(test_mmap_empty_and_truncated_files) {
    const auto temp_dir = get_temp_test_dir();
    TempDirCleaner cleaner{temp_dir};

    const auto empty_path = temp_dir / "empty.bin";
    {
        std::ofstream out(empty_path, std::ios::binary);
        // Creates a 0-byte file
    }

    const auto one_byte_path = temp_dir / "one_byte.bin";
    {
        std::ofstream out(one_byte_path, std::ios::binary);
        const char dummy = 'H';
        out.write(&dummy, 1);
    }

    const auto truncated_path = temp_dir / "truncated_64.bin";
    {
        std::ofstream out(truncated_path, std::ios::binary);
        const char dummy[64] = {0}; // 64 bytes < sizeof(FileHeader) (256 bytes)
        out.write(dummy, sizeof(dummy));
    }

    const auto boundary_path = temp_dir / "boundary_255.bin";
    {
        std::ofstream out(boundary_path, std::ios::binary);
        const std::vector<char> dummy(sizeof(FileHeader) - 1, 0); // 255 bytes < 256 bytes
        out.write(dummy.data(), static_cast<std::streamsize>(dummy.size()));
    }

    const std::vector<std::filesystem::path> invalid_files = {
        empty_path,
        one_byte_path,
        truncated_path,
        boundary_path
    };

    for (const auto& path : invalid_files) {
        // Must throw std::runtime_error across all 4 mmap index classes
        ASSERT_THROW(MmapFlatIndex(path), std::runtime_error);
        ASSERT_THROW(MmapHnswIndex(path), std::runtime_error);
        ASSERT_THROW(MmapFlatIndexSQ8(path), std::runtime_error);
        ASSERT_THROW(MmapHnswIndexSQ8(path), std::runtime_error);

        // inspect_index_file must also throw std::runtime_error
        ASSERT_THROW(inspect_index_file(path), std::runtime_error);

        // verify_index_file must safely return false without throwing or crashing
        ASSERT_FALSE(verify_index_file(path));
    }
}

} // namespace hnsw::test

int main() {
    return hnsw::test::run_all_tests();
}
