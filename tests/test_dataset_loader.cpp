#include "test_framework.hpp"
#include "hnsw/dataset_loader.hpp"
#include "hnsw/flat_index.hpp"
#include "hnsw/hnsw_index.hpp"
#include "hnsw/synthetic.hpp"

#include <filesystem>
#include <fstream>
#include <vector>
#include <random>

namespace hnsw::test {

namespace {

struct TempDirGuard {
    std::filesystem::path dir;

    explicit TempDirGuard(const std::string& prefix) {
        dir = std::filesystem::temp_directory_path() / (prefix + "_" + std::to_string(std::random_device{}()));
        std::filesystem::create_directories(dir);
    }

    ~TempDirGuard() {
        std::error_code ec;
        std::filesystem::remove_all(dir, ec);
    }
};

} // namespace

TEST_CASE(FvecsRoundTripBufferedAndMmap) {
    TempDirGuard guard("test_fvecs_roundtrip");
    const auto file_path = (guard.dir / "sample.fvecs").string();

    constexpr size_t count = 15;
    constexpr size_t dim = 32;

    SyntheticVectorGenerator gen(12345);
    auto raw_vectors = gen.generate_uniform(count, dim, -2.0f, 2.0f);

    // 1. Save vectors
    save_fvecs(file_path, raw_vectors, dim);
    ASSERT_TRUE(std::filesystem::exists(file_path));

    // 2. Load via MemoryMappedFvecs
    {
        MemoryMappedFvecs mmap_fvecs(file_path);
        ASSERT_FALSE(mmap_fvecs.empty());
        ASSERT_EQ(mmap_fvecs.count(), count);
        ASSERT_EQ(mmap_fvecs.dimension(), dim);

        for (size_t i = 0; i < count; ++i) {
            auto span = mmap_fvecs[i];
            ASSERT_EQ(span.size(), dim);
            for (size_t d = 0; d < dim; ++d) {
                ASSERT_EQ(span[d], raw_vectors[i * dim + d]);
            }
        }

        // Out of bounds access check
        ASSERT_THROW((void)mmap_fvecs[count], std::out_of_range);

        // Materialize aligned vector
        auto aligned = mmap_fvecs.to_aligned_vector();
        ASSERT_EQ(aligned.size(), count * dim);
        ASSERT_TRUE(is_aligned(aligned.data(), 64));
        for (size_t i = 0; i < aligned.size(); ++i) {
            ASSERT_EQ(aligned[i], raw_vectors[i]);
        }
    }

    // 3. Load via load_fvecs
    {
        auto loaded = load_fvecs(file_path);
        ASSERT_EQ(loaded.count, count);
        ASSERT_EQ(loaded.dimension, dim);
        ASSERT_TRUE(is_aligned(loaded.data.data(), 64));
        for (size_t i = 0; i < raw_vectors.size(); ++i) {
            ASSERT_EQ(loaded.data[i], raw_vectors[i]);
        }
    }

    // 4. Load via load_fvecs_stream
    {
        auto loaded_stream = load_fvecs_stream(file_path);
        ASSERT_EQ(loaded_stream.count, count);
        ASSERT_EQ(loaded_stream.dimension, dim);
        for (size_t i = 0; i < raw_vectors.size(); ++i) {
            ASSERT_EQ(loaded_stream.data[i], raw_vectors[i]);
        }
    }
}

TEST_CASE(IvecsRoundTripBufferedAndMmap) {
    TempDirGuard guard("test_ivecs_roundtrip");
    const auto file_path = (guard.dir / "sample.ivecs").string();

    constexpr size_t count = 20;
    constexpr size_t k = 10;

    std::vector<int32_t> raw_indices(count * k);
    for (size_t i = 0; i < raw_indices.size(); ++i) {
        raw_indices[i] = static_cast<int32_t>(i * 3 + 7);
    }

    // 1. Save ivecs
    save_ivecs(file_path, raw_indices, k);
    ASSERT_TRUE(std::filesystem::exists(file_path));

    // 2. Load via MemoryMappedIvecs
    {
        MemoryMappedIvecs mmap_ivecs(file_path);
        ASSERT_FALSE(mmap_ivecs.empty());
        ASSERT_EQ(mmap_ivecs.count(), count);
        ASSERT_EQ(mmap_ivecs.k(), k);

        for (size_t i = 0; i < count; ++i) {
            auto span = mmap_ivecs[i];
            ASSERT_EQ(span.size(), k);
            for (size_t j = 0; j < k; ++j) {
                ASSERT_EQ(span[j], raw_indices[i * k + j]);
            }
        }

        ASSERT_THROW((void)mmap_ivecs[count], std::out_of_range);

        auto vec = mmap_ivecs.to_vector();
        ASSERT_EQ(vec.size(), count * k);
        for (size_t i = 0; i < vec.size(); ++i) {
            ASSERT_EQ(vec[i], raw_indices[i]);
        }
    }

    // 3. Load via load_ivecs
    {
        auto loaded = load_ivecs(file_path);
        ASSERT_EQ(loaded.count, count);
        ASSERT_EQ(loaded.k, k);
        for (size_t i = 0; i < raw_indices.size(); ++i) {
            ASSERT_EQ(loaded.data[i], raw_indices[i]);
        }
    }

    // 4. Load via load_ivecs_stream
    {
        auto loaded_stream = load_ivecs_stream(file_path);
        ASSERT_EQ(loaded_stream.count, count);
        ASSERT_EQ(loaded_stream.k, k);
        for (size_t i = 0; i < raw_indices.size(); ++i) {
            ASSERT_EQ(loaded_stream.data[i], raw_indices[i]);
        }
    }
}

TEST_CASE(EmptyFilesHandling) {
    TempDirGuard guard("test_empty_files");
    const auto empty_fvecs = (guard.dir / "empty.fvecs").string();
    const auto empty_ivecs = (guard.dir / "empty.ivecs").string();

    {
        std::ofstream out1(empty_fvecs, std::ios::binary);
        std::ofstream out2(empty_ivecs, std::ios::binary);
    }

    // Mmap empty files
    {
        MemoryMappedFvecs mmap_fvecs(empty_fvecs);
        ASSERT_TRUE(mmap_fvecs.empty());
        ASSERT_EQ(mmap_fvecs.count(), 0);
        ASSERT_EQ(mmap_fvecs.dimension(), 0);

        MemoryMappedIvecs mmap_ivecs(empty_ivecs);
        ASSERT_TRUE(mmap_ivecs.empty());
        ASSERT_EQ(mmap_ivecs.count(), 0);
        ASSERT_EQ(mmap_ivecs.k(), 0);
    }

    // Load empty files
    {
        auto ds_fvecs = load_fvecs(empty_fvecs);
        ASSERT_TRUE(ds_fvecs.empty());
        ASSERT_EQ(ds_fvecs.count, 0);

        auto ds_ivecs = load_ivecs(empty_ivecs);
        ASSERT_TRUE(ds_ivecs.empty());
        ASSERT_EQ(ds_ivecs.count, 0);

        auto ds_stream_fvecs = load_fvecs_stream(empty_fvecs);
        ASSERT_TRUE(ds_stream_fvecs.empty());

        auto ds_stream_ivecs = load_ivecs_stream(empty_ivecs);
        ASSERT_TRUE(ds_stream_ivecs.empty());
    }
}

TEST_CASE(CorruptedHeaderShortFiles) {
    TempDirGuard guard("test_corrupted_short");
    const auto short_fvecs = (guard.dir / "short.fvecs").string();

    {
        std::ofstream out(short_fvecs, std::ios::binary);
        uint8_t dummy[2] = {0x01, 0x02};
        out.write(reinterpret_cast<char*>(dummy), sizeof(dummy));
    }

    ASSERT_THROW(MemoryMappedFvecs(short_fvecs), std::runtime_error);
    ASSERT_THROW(load_fvecs(short_fvecs), std::runtime_error);
    ASSERT_THROW(load_fvecs_stream(short_fvecs), std::runtime_error);

    ASSERT_THROW(MemoryMappedIvecs(short_fvecs), std::runtime_error);
    ASSERT_THROW(load_ivecs(short_fvecs), std::runtime_error);
    ASSERT_THROW(load_ivecs_stream(short_fvecs), std::runtime_error);
}

TEST_CASE(CorruptedHeaderInvalidDimensionAndK) {
    TempDirGuard guard("test_corrupted_dim_k");

    // Zero dimension
    const auto zero_dim_file = (guard.dir / "zero_dim.fvecs").string();
    {
        std::ofstream out(zero_dim_file, std::ios::binary);
        int32_t d = 0;
        out.write(reinterpret_cast<char*>(&d), sizeof(d));
    }
    ASSERT_THROW(MemoryMappedFvecs(zero_dim_file), std::runtime_error);
    ASSERT_THROW(load_fvecs(zero_dim_file), std::runtime_error);
    ASSERT_THROW(load_fvecs_stream(zero_dim_file), std::runtime_error);

    // Negative dimension
    const auto neg_dim_file = (guard.dir / "neg_dim.fvecs").string();
    {
        std::ofstream out(neg_dim_file, std::ios::binary);
        int32_t d = -16;
        out.write(reinterpret_cast<char*>(&d), sizeof(d));
    }
    ASSERT_THROW(MemoryMappedFvecs(neg_dim_file), std::runtime_error);
    ASSERT_THROW(load_fvecs(neg_dim_file), std::runtime_error);

    // Unreasonably large dimension
    const auto huge_dim_file = (guard.dir / "huge_dim.fvecs").string();
    {
        std::ofstream out(huge_dim_file, std::ios::binary);
        int32_t d = 500000;
        out.write(reinterpret_cast<char*>(&d), sizeof(d));
    }
    ASSERT_THROW(MemoryMappedFvecs(huge_dim_file), std::runtime_error);
    ASSERT_THROW(load_fvecs(huge_dim_file), std::runtime_error);

    // Zero k in ivecs
    const auto zero_k_file = (guard.dir / "zero_k.ivecs").string();
    {
        std::ofstream out(zero_k_file, std::ios::binary);
        int32_t k = 0;
        out.write(reinterpret_cast<char*>(&k), sizeof(k));
    }
    ASSERT_THROW(MemoryMappedIvecs(zero_k_file), std::runtime_error);
    ASSERT_THROW(load_ivecs(zero_k_file), std::runtime_error);
}

TEST_CASE(TruncatedVectorFiles) {
    TempDirGuard guard("test_truncated_files");

    // Valid header dim=4 (record size = 4 + 16 = 20 bytes), but write only 12 bytes
    const auto trunc_fvecs = (guard.dir / "trunc.fvecs").string();
    {
        std::ofstream out(trunc_fvecs, std::ios::binary);
        int32_t d = 4;
        float data[2] = {1.0f, 2.0f}; // only 2 floats instead of 4
        out.write(reinterpret_cast<char*>(&d), sizeof(d));
        out.write(reinterpret_cast<char*>(data), sizeof(data));
    }
    ASSERT_THROW(MemoryMappedFvecs(trunc_fvecs), std::runtime_error);
    ASSERT_THROW(load_fvecs(trunc_fvecs), std::runtime_error);
    ASSERT_THROW(load_fvecs_stream(trunc_fvecs), std::runtime_error);

    // Valid header k=3 (record size = 4 + 12 = 16 bytes), but write 20 bytes (truncated record 2)
    const auto trunc_ivecs = (guard.dir / "trunc.ivecs").string();
    {
        std::ofstream out(trunc_ivecs, std::ios::binary);
        int32_t k = 3;
        int32_t data[3] = {1, 2, 3};
        out.write(reinterpret_cast<char*>(&k), sizeof(k));
        out.write(reinterpret_cast<char*>(data), sizeof(data));
        // partial second record
        int32_t next_k = 3;
        out.write(reinterpret_cast<char*>(&next_k), sizeof(next_k));
    }
    ASSERT_THROW(MemoryMappedIvecs(trunc_ivecs), std::runtime_error);
    ASSERT_THROW(load_ivecs(trunc_ivecs), std::runtime_error);
    ASSERT_THROW(load_ivecs_stream(trunc_ivecs), std::runtime_error);
}

TEST_CASE(InconsistentRecordDimensionAndK) {
    TempDirGuard guard("test_inconsistent_dim");

    // Record 0 has dim=4, record 1 has dim=6
    const auto file_fvecs = (guard.dir / "inconsistent.fvecs").string();
    {
        std::ofstream out(file_fvecs, std::ios::binary);
        int32_t d1 = 4;
        float f1[4] = {1.0f, 2.0f, 3.0f, 4.0f};
        out.write(reinterpret_cast<char*>(&d1), sizeof(d1));
        out.write(reinterpret_cast<char*>(f1), sizeof(f1));

        int32_t d2 = 6;
        float f2[4] = {5.0f, 6.0f, 7.0f, 8.0f};
        out.write(reinterpret_cast<char*>(&d2), sizeof(d2));
        out.write(reinterpret_cast<char*>(f2), sizeof(f2));
    }
    ASSERT_THROW(MemoryMappedFvecs(file_fvecs), std::runtime_error);
    ASSERT_THROW(load_fvecs(file_fvecs), std::runtime_error);
    ASSERT_THROW(load_fvecs_stream(file_fvecs), std::runtime_error);

    // Record 0 has k=2, record 1 has k=3
    const auto file_ivecs = (guard.dir / "inconsistent.ivecs").string();
    {
        std::ofstream out(file_ivecs, std::ios::binary);
        int32_t k1 = 2;
        int32_t i1[2] = {10, 20};
        out.write(reinterpret_cast<char*>(&k1), sizeof(k1));
        out.write(reinterpret_cast<char*>(i1), sizeof(i1));

        int32_t k2 = 5;
        int32_t i2[2] = {30, 40};
        out.write(reinterpret_cast<char*>(&k2), sizeof(k2));
        out.write(reinterpret_cast<char*>(i2), sizeof(i2));
    }
    ASSERT_THROW(MemoryMappedIvecs(file_ivecs), std::runtime_error);
    ASSERT_THROW(load_ivecs(file_ivecs), std::runtime_error);
    ASSERT_THROW(load_ivecs_stream(file_ivecs), std::runtime_error);
}

TEST_CASE(NonExistentFileThrows) {
    ASSERT_THROW(MemoryMappedFile("___non_existent_file_99999.bin"), std::runtime_error);
    ASSERT_THROW(MemoryMappedFvecs("___non_existent_file_99999.fvecs"), std::runtime_error);
    ASSERT_THROW(load_fvecs("___non_existent_file_99999.fvecs"), std::runtime_error);
    ASSERT_THROW(load_fvecs_stream("___non_existent_file_99999.fvecs"), std::runtime_error);
    ASSERT_THROW(MemoryMappedIvecs("___non_existent_file_99999.ivecs"), std::runtime_error);
    ASSERT_THROW(load_ivecs("___non_existent_file_99999.ivecs"), std::runtime_error);
    ASSERT_THROW(load_ivecs_stream("___non_existent_file_99999.ivecs"), std::runtime_error);
}

TEST_CASE(SaveValidationInvalidArguments) {
    TempDirGuard guard("test_save_validation");
    const auto f_path = (guard.dir / "dummy.fvecs").string();
    const auto i_path = (guard.dir / "dummy.ivecs").string();

    std::vector<float> floats = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f};
    ASSERT_THROW(save_fvecs(f_path, floats, 0), std::invalid_argument);
    ASSERT_THROW(save_fvecs(f_path, floats, 2), std::invalid_argument); // 5 not multiple of 2

    std::vector<int32_t> ints = {1, 2, 3, 4, 5, 6, 7};
    ASSERT_THROW(save_ivecs(i_path, ints, 0), std::invalid_argument);
    ASSERT_THROW(save_ivecs(i_path, ints, 3), std::invalid_argument); // 7 not multiple of 3
}

TEST_CASE(MaxVectorsSubsetting) {
    TempDirGuard guard("test_subsetting");
    const auto f_path = (guard.dir / "subset.fvecs").string();
    const auto i_path = (guard.dir / "subset.ivecs").string();

    SyntheticVectorGenerator gen(42);
    auto raw_vectors = gen.generate_uniform(25, 16);
    save_fvecs(f_path, raw_vectors, 16);

    std::vector<int32_t> raw_ints(25 * 5, 100);
    save_ivecs(i_path, raw_ints, 5);

    // Limit to 8 vectors
    auto ds_sub = load_fvecs(f_path, 8);
    ASSERT_EQ(ds_sub.count, 8);
    ASSERT_EQ(ds_sub.dimension, 16);
    ASSERT_EQ(ds_sub.data.size(), 8 * 16);

    auto ds_sub_stream = load_fvecs_stream(f_path, 8);
    ASSERT_EQ(ds_sub_stream.count, 8);

    // Limit exceeding total count loads all 25
    auto ds_all = load_fvecs(f_path, 100);
    ASSERT_EQ(ds_all.count, 25);

    // Subsetting ivecs
    auto ivecs_sub = load_ivecs(i_path, 7);
    ASSERT_EQ(ivecs_sub.count, 7);
    ASSERT_EQ(ivecs_sub.k, 5);

    auto ivecs_sub_stream = load_ivecs_stream(i_path, 7);
    ASSERT_EQ(ivecs_sub_stream.count, 7);
}

TEST_CASE(RecallComputationAccuracy) {
    // Single query evaluation
    std::vector<SearchResult> results = {
        {10, 0.1f}, {20, 0.2f}, {30, 0.3f}, {40, 0.4f}, {50, 0.5f}
    };

    std::vector<int32_t> gt_perfect = {10, 20, 30, 40, 50};
    ASSERT_NEAR(compute_recall_at_k(results, gt_perfect, 5), 1.0, 1e-6);

    // 3 out of 5 match
    std::vector<int32_t> gt_partial = {10, 99, 30, 88, 50};
    ASSERT_NEAR(compute_recall_at_k(results, gt_partial, 5), 0.6, 1e-6);

    // None match
    std::vector<int32_t> gt_none = {1, 2, 3, 4, 5};
    ASSERT_NEAR(compute_recall_at_k(results, gt_none, 5), 0.0, 1e-6);

    // Top-2 evaluation: results top 2 are {10, 20}, gt top 2 are {10, 99} -> 1 match -> 0.5
    ASSERT_NEAR(compute_recall_at_k(results, gt_partial, 2), 0.5, 1e-6);

    // Batch IvecsDataset evaluation
    IvecsDataset batch_gt;
    batch_gt.count = 2;
    batch_gt.k = 5;
    batch_gt.data = {
        10, 20, 30, 40, 50,  // Query 0: 5/5 = 1.0
        10, 99, 30, 88, 50   // Query 1: 3/5 = 0.6
    };

    std::vector<std::vector<SearchResult>> batch_results = {results, results};
    double avg_recall = compute_recall_at_k(batch_results, batch_gt, 5);
    ASSERT_NEAR(avg_recall, 0.8, 1e-6);

    // Batch SearchResult ground truth evaluation
    std::vector<std::vector<SearchResult>> batch_gt_res = {
        {{10, 0.1f}, {20, 0.2f}, {30, 0.3f}, {40, 0.4f}, {50, 0.5f}},
        {{10, 0.1f}, {99, 0.2f}, {30, 0.3f}, {88, 0.4f}, {50, 0.5f}}
    };
    double avg_recall_res = compute_recall_at_k(batch_results, batch_gt_res, 5);
    ASSERT_NEAR(avg_recall_res, 0.8, 1e-6);
}

TEST_CASE(SyntheticSiftDatasetGeneration) {
    SyntheticSiftConfig config{
        .num_base = 200,
        .num_queries = 20,
        .dimension = 32,
        .ground_truth_k = 10,
        .num_clusters = 5,
        .seed = 999
    };

    auto datasets = generate_synthetic_sift_dataset(config);

    ASSERT_EQ(datasets.base.count, 200);
    ASSERT_EQ(datasets.base.dimension, 32);
    ASSERT_EQ(datasets.queries.count, 20);
    ASSERT_EQ(datasets.queries.dimension, 32);
    ASSERT_EQ(datasets.ground_truth.count, 20);
    ASSERT_EQ(datasets.ground_truth.k, 10);

    // Validate ground truth against independent FlatIndex search
    FlatIndex flat_index(32, MetricType::L2, SimdLevel::AVX2);
    std::vector<VectorId> ids(200);
    std::iota(ids.begin(), ids.end(), 0);
    flat_index.add_batch(ids, datasets.base.data);

    for (size_t q = 0; q < 20; ++q) {
        auto res = flat_index.search(datasets.queries[q], 10);
        auto gt_span = datasets.ground_truth[q];
        ASSERT_EQ(res.size(), 10);
        for (size_t i = 0; i < 10; ++i) {
            ASSERT_EQ(static_cast<int32_t>(res[i].id), gt_span[i]);
        }
    }
}

TEST_CASE(SyntheticSiftFilesGenerationAndReload) {
    TempDirGuard guard("test_synthetic_sift_files");

    SyntheticSiftConfig config{
        .num_base = 300,
        .num_queries = 25,
        .dimension = 64,
        .ground_truth_k = 10,
        .num_clusters = 8,
        .seed = 777
    };

    auto files = generate_synthetic_sift_files(guard.dir.string(), config);

    ASSERT_TRUE(std::filesystem::exists(files.base_file));
    ASSERT_TRUE(std::filesystem::exists(files.query_file));
    ASSERT_TRUE(std::filesystem::exists(files.groundtruth_file));

    // Reload with memory mapping
    MemoryMappedFvecs base_mmap(files.base_file);
    ASSERT_EQ(base_mmap.count(), 300);
    ASSERT_EQ(base_mmap.dimension(), 64);

    MemoryMappedFvecs query_mmap(files.query_file);
    ASSERT_EQ(query_mmap.count(), 25);
    ASSERT_EQ(query_mmap.dimension(), 64);

    MemoryMappedIvecs gt_mmap(files.groundtruth_file);
    ASSERT_EQ(gt_mmap.count(), 25);
    ASSERT_EQ(gt_mmap.k(), 10);

    // Build HNSW index on the loaded data and verify high recall
    HnswConfig hnsw_cfg{
        .m = 16,
        .max_m0 = 32,
        .ef_construction = 100,
        .ef_search = 64,
        .alpha = 1.0f,
        .random_seed = 42
    };

    HnswIndex hnsw_index(64, MetricType::L2, hnsw_cfg, SimdLevel::AVX2);
    std::vector<VectorId> ids(300);
    std::iota(ids.begin(), ids.end(), 0);
    auto base_vecs = base_mmap.to_aligned_vector();
    hnsw_index.add_batch(ids, base_vecs);

    IvecsDataset gt_dataset = load_ivecs(files.groundtruth_file);
    std::vector<std::vector<SearchResult>> all_results;
    all_results.reserve(query_mmap.count());

    for (size_t q = 0; q < query_mmap.count(); ++q) {
        all_results.push_back(hnsw_index.search(query_mmap[q], 10, 64));
    }

    double recall = compute_recall_at_k(all_results, gt_dataset, 10);
    // On 300 clustered vectors with ef_search=64, HNSW should achieve > 90% recall
    ASSERT_TRUE(recall >= 0.90);
}

TEST_CASE(MemoryMappedFileCloseAndIsOpen) {
    TempDirGuard guard("test_mmap_close");
    const auto file_path = (guard.dir / "dummy.bin").string();
    {
        std::ofstream out(file_path, std::ios::binary);
        const char msg[] = "12345678";
        out.write(msg, sizeof(msg));
    }

    MemoryMappedFile mmap(file_path);
    ASSERT_TRUE(mmap.is_open());
    ASSERT_EQ(mmap.size(), 9);
    ASSERT_TRUE(mmap.data() != nullptr);

    mmap.close();
    ASSERT_FALSE(mmap.is_open());
    ASSERT_EQ(mmap.size(), 0);
    ASSERT_TRUE(mmap.data() == nullptr);

    // Redundant close is idempotent
    mmap.close();
    ASSERT_FALSE(mmap.is_open());
}

TEST_CASE(MemoryMappedMoveSemanticsSafety) {
    TempDirGuard guard("test_mmap_move");
    const auto f_path = (guard.dir / "sample.fvecs").string();
    const auto i_path = (guard.dir / "sample.ivecs").string();

    std::vector<float> floats = {1.0f, 2.0f, 3.0f, 4.0f};
    save_fvecs(f_path, floats, 4);

    std::vector<int32_t> ints = {10, 20, 30};
    save_ivecs(i_path, ints, 3);

    // Test MemoryMappedFvecs move constructor
    {
        MemoryMappedFvecs f1(f_path);
        ASSERT_EQ(f1.count(), 1);
        ASSERT_EQ(f1.dimension(), 4);
        ASSERT_FALSE(f1.empty());

        MemoryMappedFvecs f2(std::move(f1));
        ASSERT_EQ(f2.count(), 1);
        ASSERT_EQ(f2.dimension(), 4);
        ASSERT_FALSE(f2.empty());

        // Moved-from instance must be safely empty and not crash
        ASSERT_TRUE(f1.empty());
        ASSERT_EQ(f1.count(), 0);
        ASSERT_EQ(f1.dimension(), 0);
        ASSERT_THROW((void)f1[0], std::out_of_range);
        auto aligned_from_moved = f1.to_aligned_vector();
        ASSERT_TRUE(aligned_from_moved.empty());
    }

    // Test MemoryMappedFvecs move assignment
    {
        MemoryMappedFvecs f1(f_path);
        MemoryMappedFvecs f2(f_path);
        f2 = std::move(f1);
        ASSERT_EQ(f2.count(), 1);
        ASSERT_TRUE(f1.empty());
        ASSERT_EQ(f1.count(), 0);
        ASSERT_THROW((void)f1[0], std::out_of_range);
    }

    // Test MemoryMappedIvecs move constructor and assignment
    {
        MemoryMappedIvecs i1(i_path);
        ASSERT_EQ(i1.count(), 1);
        ASSERT_EQ(i1.k(), 3);
        ASSERT_FALSE(i1.empty());

        MemoryMappedIvecs i2(std::move(i1));
        ASSERT_EQ(i2.count(), 1);
        ASSERT_EQ(i2.k(), 3);

        ASSERT_TRUE(i1.empty());
        ASSERT_EQ(i1.count(), 0);
        ASSERT_EQ(i1.k(), 0);
        ASSERT_THROW((void)i1[0], std::out_of_range);
        auto vec_from_moved = i1.to_vector();
        ASSERT_TRUE(vec_from_moved.empty());

        MemoryMappedIvecs i3(i_path);
        i2 = std::move(i3);
        ASSERT_EQ(i2.count(), 1);
        ASSERT_TRUE(i3.empty());
        ASSERT_THROW((void)i3[0], std::out_of_range);
    }
}

TEST_CASE(FvecsAndIvecsDatasetBoundsChecking) {
    FvecsDataset fds;
    fds.count = 2;
    fds.dimension = 4;
    fds.data = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f};

    ASSERT_EQ(fds[0].size(), 4);
    ASSERT_EQ(fds[1].size(), 4);
    ASSERT_THROW((void)fds[2], std::out_of_range);
    ASSERT_THROW((void)fds.get(99), std::out_of_range);

    IvecsDataset ids;
    ids.count = 2;
    ids.k = 3;
    ids.data = {1, 2, 3, 4, 5, 6};

    ASSERT_EQ(ids[0].size(), 3);
    ASSERT_EQ(ids[1].size(), 3);
    ASSERT_THROW((void)ids[2], std::out_of_range);
    ASSERT_THROW((void)ids.get(10), std::out_of_range);
}

TEST_CASE(DirectoryAsFileThrows) {
    TempDirGuard guard("test_dir_throws");
    ASSERT_THROW(MemoryMappedFile(guard.dir.string()), std::runtime_error);
    ASSERT_THROW(load_fvecs_stream(guard.dir.string()), std::runtime_error);
    ASSERT_THROW(load_ivecs_stream(guard.dir.string()), std::runtime_error);
}

TEST_CASE(RecallComputationDeduplication) {
    // Duplicate search results must not inflate hits
    std::vector<SearchResult> dupe_results = {
        {10, 0.1f}, {10, 0.1f}, {10, 0.1f}, {10, 0.1f}, {10, 0.1f}
    };
    std::vector<int32_t> gt = {10, 20, 30, 40, 50};
    // Only 1 unique match exists (id 10), so recall@5 is 1/5 = 0.2
    ASSERT_NEAR(compute_recall_at_k(dupe_results, gt, 5), 0.2, 1e-6);

    // Negative sentinel values (-1) in ground truth must never be counted as hits
    std::vector<SearchResult> neg_results = {
        {static_cast<VectorId>(-1), 0.1f}, {10, 0.2f}
    };
    std::vector<int32_t> gt_sentinel = {-1, 10};
    // Only id 10 should match; sentinel -1 must be ignored
    ASSERT_NEAR(compute_recall_at_k(neg_results, gt_sentinel, 2), 0.5, 1e-6);
}

TEST_CASE(SaveFvecsCreatesParentDirectories) {
    TempDirGuard guard("test_save_dirs");
    const auto nested_fvecs = (guard.dir / "sub1" / "sub2" / "test.fvecs").string();
    const auto nested_ivecs = (guard.dir / "sub1" / "sub2" / "test.ivecs").string();

    std::vector<float> data = {1.0f, 2.0f, 3.0f, 4.0f};
    save_fvecs(nested_fvecs, data, 4);
    ASSERT_TRUE(std::filesystem::exists(nested_fvecs));

    std::vector<int32_t> idata = {1, 2, 3};
    save_ivecs(nested_ivecs, idata, 3);
    ASSERT_TRUE(std::filesystem::exists(nested_ivecs));

    auto loaded = load_fvecs(nested_fvecs);
    ASSERT_EQ(loaded.count, 1);
    ASSERT_EQ(loaded.dimension, 4);
}

TEST_CASE(ToAlignedVectorSubsetting) {
    TempDirGuard guard("test_aligned_sub");
    const auto f_path = (guard.dir / "data.fvecs").string();
    const auto i_path = (guard.dir / "data.ivecs").string();

    SyntheticVectorGenerator gen(42);
    auto raw = gen.generate_uniform(50, 16);
    save_fvecs(f_path, raw, 16);

    std::vector<int32_t> ids(50 * 5, 42);
    save_ivecs(i_path, ids, 5);

    MemoryMappedFvecs mmap_f(f_path);
    auto sub_f = mmap_f.to_aligned_vector(12);
    ASSERT_EQ(sub_f.size(), 12 * 16);
    ASSERT_TRUE(is_aligned(sub_f.data(), 64));

    MemoryMappedIvecs mmap_i(i_path);
    auto sub_i = mmap_i.to_vector(15);
    ASSERT_EQ(sub_i.size(), 15 * 5);
}

TEST_CASE(CorruptFvecsWithNaNAndInfDefensiveHandling) {
    TempDirGuard guard("test_nan_inf");
    const auto nan_file = (guard.dir / "nan.fvecs").string();

    // Directly write an fvecs file containing NaN and Inf payloads
    {
        std::ofstream out(nan_file, std::ios::binary);
        int32_t d = 4;
        float nan_val = std::numeric_limits<float>::quiet_NaN();
        float inf_val = std::numeric_limits<float>::infinity();
        float data[4] = {1.0f, nan_val, inf_val, 4.0f};
        out.write(reinterpret_cast<char*>(&d), sizeof(d));
        out.write(reinterpret_cast<char*>(data), sizeof(data));
    }

    auto ds = load_fvecs(nan_file);
    ASSERT_EQ(ds.count, 1);
    ASSERT_EQ(ds.dimension, 4);

    // FlatIndex::add must defensively throw when vector contains NaN/Inf
    FlatIndex flat_index(4, MetricType::L2, SimdLevel::AVX2);
    ASSERT_THROW(flat_index.add(0, ds[0]), std::invalid_argument);

    // HnswIndex::add must defensively throw when vector contains NaN/Inf
    HnswConfig cfg{.m = 16, .max_m0 = 32, .ef_construction = 50, .ef_search = 16, .alpha = 1.0f, .random_seed = 42};
    HnswIndex hnsw_index(4, MetricType::L2, cfg, SimdLevel::AVX2);
    ASSERT_THROW(hnsw_index.add(0, ds[0]), std::invalid_argument);

    // FlatIndex and HnswIndex search must also defensively reject NaN query
    ASSERT_THROW(flat_index.search(ds[0], 5), std::invalid_argument);
    ASSERT_THROW(hnsw_index.search(ds[0], 5), std::invalid_argument);
}

TEST_CASE(SaveValidationHugeDimensionAndK) {
    TempDirGuard guard("test_save_huge");
    const auto f_path = (guard.dir / "huge.fvecs").string();
    const auto i_path = (guard.dir / "huge.ivecs").string();

    std::vector<float> data(100001, 1.0f);
    ASSERT_THROW(save_fvecs(f_path, data, 100001), std::invalid_argument);

    std::vector<int32_t> idata(100001, 1);
    ASSERT_THROW(save_ivecs(i_path, idata, 100001), std::invalid_argument);
}

TEST_CASE(StreamCorruptedDimAndK) {
    TempDirGuard guard("test_stream_corrupt");

    const auto neg_dim_file = (guard.dir / "neg_dim.fvecs").string();
    {
        std::ofstream out(neg_dim_file, std::ios::binary);
        int32_t d = -8;
        out.write(reinterpret_cast<char*>(&d), sizeof(d));
    }
    ASSERT_THROW(load_fvecs_stream(neg_dim_file), std::runtime_error);

    const auto huge_dim_file = (guard.dir / "huge_dim.fvecs").string();
    {
        std::ofstream out(huge_dim_file, std::ios::binary);
        int32_t d = 500000;
        out.write(reinterpret_cast<char*>(&d), sizeof(d));
    }
    ASSERT_THROW(load_fvecs_stream(huge_dim_file), std::runtime_error);

    const auto neg_k_file = (guard.dir / "neg_k.ivecs").string();
    {
        std::ofstream out(neg_k_file, std::ios::binary);
        int32_t k = -4;
        out.write(reinterpret_cast<char*>(&k), sizeof(k));
    }
    ASSERT_THROW(load_ivecs_stream(neg_k_file), std::runtime_error);

    const auto huge_k_file = (guard.dir / "huge_k.ivecs").string();
    {
        std::ofstream out(huge_k_file, std::ios::binary);
        int32_t k = 200000;
        out.write(reinterpret_cast<char*>(&k), sizeof(k));
    }
    ASSERT_THROW(load_ivecs_stream(huge_k_file), std::runtime_error);
}

} // namespace hnsw::test

int main() {
    return hnsw::test::run_all_tests();
}
