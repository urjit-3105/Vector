#include "test_framework.hpp"
#include "hnsw/c_api.h"
#include "hnsw/synthetic.hpp"

#include <vector>
#include <cmath>
#include <cstring>
#include <limits>
#include <string>
#include <filesystem>
#include <chrono>
#include <fstream>

namespace hnsw::test {

namespace {

std::filesystem::path get_temp_dir() {
    const auto dir = std::filesystem::temp_directory_path() / ("hnsw_test_c_api_" + std::to_string(
        std::chrono::high_resolution_clock::now().time_since_epoch().count()));
    std::filesystem::create_directories(dir);
    return dir;
}

struct TempCleaner {
    std::filesystem::path dir;
    ~TempCleaner() {
        std::error_code ec;
        std::filesystem::remove_all(dir, ec);
    }
};

} // namespace

TEST_CASE(test_c_api_default_params) {
    hnsw_params_t params{};
    hnsw_status_t status = hnsw_default_params(&params);
    ASSERT_EQ(status, HNSW_SUCCESS);
    ASSERT_EQ(params.m, static_cast<size_t>(16));
    ASSERT_EQ(params.max_m0, static_cast<size_t>(32));
    ASSERT_EQ(params.ef_construction, static_cast<size_t>(100));
    ASSERT_EQ(params.ef_search, static_cast<size_t>(64));
    ASSERT_NEAR(params.alpha, 1.0f, 1e-6f);
    ASSERT_EQ(params.keep_pruned_connections, 1);
    ASSERT_EQ(params.random_seed, static_cast<uint64_t>(42));

    // Null pointer handling
    status = hnsw_default_params(nullptr);
    ASSERT_EQ(status, HNSW_ERR_INVALID_ARG);
    const char* err = hnsw_get_last_error();
    ASSERT_TRUE(err != nullptr && std::strlen(err) > 0);
}

TEST_CASE(test_c_api_status_to_string) {
    ASSERT_EQ(std::string(hnsw_status_to_string(HNSW_SUCCESS)), "HNSW_SUCCESS");
    ASSERT_EQ(std::string(hnsw_status_to_string(HNSW_ERR_INVALID_ARG)), "HNSW_ERR_INVALID_ARG");
    ASSERT_EQ(std::string(hnsw_status_to_string(HNSW_ERR_IO)), "HNSW_ERR_IO");
    ASSERT_EQ(std::string(hnsw_status_to_string(HNSW_ERR_INTERNAL)), "HNSW_ERR_INTERNAL");
    ASSERT_EQ(std::string(hnsw_status_to_string(HNSW_ERR_NOT_FOUND)), "HNSW_ERR_NOT_FOUND");
    ASSERT_EQ(std::string(hnsw_status_to_string(HNSW_ERR_DIMENSION_MISMATCH)), "HNSW_ERR_DIMENSION_MISMATCH");
    ASSERT_EQ(std::string(hnsw_status_to_string(HNSW_ERR_OUT_OF_MEMORY)), "HNSW_ERR_OUT_OF_MEMORY");
    ASSERT_EQ(std::string(hnsw_status_to_string(HNSW_ERR_UNSUPPORTED)), "HNSW_ERR_UNSUPPORTED");
    ASSERT_EQ(std::string(hnsw_status_to_string(static_cast<hnsw_status_t>(999))), "HNSW_ERR_UNKNOWN");
}

TEST_CASE(test_c_api_fp32_lifecycle) {
    const size_t dim = 16;
    hnsw_index_t index = nullptr;

    hnsw_params_t params{};
    hnsw_default_params(&params);
    params.m = 8;
    params.max_m0 = 16;
    params.ef_construction = 50;
    params.ef_search = 30;

    hnsw_status_t status = hnsw_create_index(dim, HNSW_METRIC_L2, &params, &index);
    ASSERT_EQ(status, HNSW_SUCCESS);
    ASSERT_TRUE(index != nullptr);

    size_t out_dim = 0;
    status = hnsw_get_dimension(index, &out_dim);
    ASSERT_EQ(status, HNSW_SUCCESS);
    ASSERT_EQ(out_dim, dim);

    int is_sq8 = 1;
    status = hnsw_is_sq8(index, &is_sq8);
    ASSERT_EQ(status, HNSW_SUCCESS);
    ASSERT_EQ(is_sq8, 0);

    size_t sz = 999;
    status = hnsw_get_size(index, &sz);
    ASSERT_EQ(status, HNSW_SUCCESS);
    ASSERT_EQ(sz, static_cast<size_t>(0));

    // Generate synthetic vectors
    SyntheticVectorGenerator gen(123);
    const size_t num_vectors = 100;
    auto data = gen.generate_uniform(num_vectors, dim);

    for (size_t i = 0; i < num_vectors; ++i) {
        status = hnsw_add(index, static_cast<uint64_t>(1000 + i), &data[i * dim]);
        ASSERT_EQ(status, HNSW_SUCCESS);
    }

    status = hnsw_get_size(index, &sz);
    ASSERT_EQ(status, HNSW_SUCCESS);
    ASSERT_EQ(sz, num_vectors);

    // Search query
    const size_t k = 5;
    uint64_t out_ids[5]{};
    float out_distances[5]{};
    size_t out_count = 0;

    // Search with exact vector of vector #10 -> should find ID 1010 as nearest with distance ~0
    status = hnsw_search(index, &data[10 * dim], k, out_ids, out_distances, &out_count);
    ASSERT_EQ(status, HNSW_SUCCESS);
    ASSERT_EQ(out_count, k);
    ASSERT_EQ(out_ids[0], static_cast<uint64_t>(1010));
    ASSERT_NEAR(out_distances[0], 0.0f, 1e-5f);

    // Verify distances strictly ascending
    for (size_t i = 1; i < out_count; ++i) {
        ASSERT_TRUE(out_distances[i] >= out_distances[i - 1]);
    }

    // Search with custom ef_search
    status = hnsw_search_with_ef(index, &data[10 * dim], k, 64, out_ids, out_distances, &out_count);
    ASSERT_EQ(status, HNSW_SUCCESS);
    ASSERT_EQ(out_count, k);
    ASSERT_EQ(out_ids[0], static_cast<uint64_t>(1010));

    // Clean destruction
    hnsw_free(index);
    // Null safety
    hnsw_free(nullptr);
}

TEST_CASE(test_c_api_sq8_batch_lifecycle) {
    const size_t dim = 32;
    hnsw_index_t index = nullptr;

    hnsw_params_t params{};
    hnsw_default_params(&params);
    params.m = 12;
    params.max_m0 = 24;

    hnsw_status_t status = hnsw_create_index_sq8(dim, HNSW_METRIC_COSINE, &params, &index);
    ASSERT_EQ(status, HNSW_SUCCESS);
    ASSERT_TRUE(index != nullptr);

    int is_sq8 = 0;
    status = hnsw_is_sq8(index, &is_sq8);
    ASSERT_EQ(status, HNSW_SUCCESS);
    ASSERT_EQ(is_sq8, 1);

    // Add batch
    const size_t count = 150;
    SyntheticVectorGenerator gen(456);
    auto data = gen.generate_unit_sphere(count, dim);

    std::vector<uint64_t> ids(count);
    for (size_t i = 0; i < count; ++i) {
        ids[i] = static_cast<uint64_t>(500 + i);
    }

    status = hnsw_add_batch(index, ids.data(), data.data(), count);
    ASSERT_EQ(status, HNSW_SUCCESS);

    size_t sz = 0;
    status = hnsw_get_size(index, &sz);
    ASSERT_EQ(status, HNSW_SUCCESS);
    ASSERT_EQ(sz, count);

    // Search query
    const size_t k = 10;
    std::vector<uint64_t> out_ids(k);
    std::vector<float> out_dists(k);
    size_t out_count = 0;

    status = hnsw_search(index, &data[5 * dim], k, out_ids.data(), out_dists.data(), &out_count);
    ASSERT_EQ(status, HNSW_SUCCESS);
    ASSERT_EQ(out_count, k);
    ASSERT_EQ(out_ids[0], static_cast<uint64_t>(505));
    ASSERT_NEAR(out_dists[0], 0.0f, 0.05f); // SQ8 has small quantization error

    hnsw_free(index);
}

TEST_CASE(test_c_api_serialization_and_mmap) {
    const auto temp_dir = get_temp_dir();
    TempCleaner cleaner{temp_dir};

    const size_t dim = 24;
    const size_t count = 100;
    SyntheticVectorGenerator gen(789);
    auto data = gen.generate_gaussian_clusters(count, dim, 5);

    // 1. FP32 Save & Mmap
    const auto fp32_file = (temp_dir / "test_fp32.bin").string();
    hnsw_index_t fp32_idx = nullptr;
    ASSERT_EQ(hnsw_create_index(dim, HNSW_METRIC_L2, nullptr, &fp32_idx), HNSW_SUCCESS);

    for (size_t i = 0; i < count; ++i) {
        ASSERT_EQ(hnsw_add(fp32_idx, static_cast<uint64_t>(i + 1), &data[i * dim]), HNSW_SUCCESS);
    }

    // In-memory search baseline
    uint64_t inmem_ids[5]{};
    float inmem_dists[5]{};
    size_t inmem_count = 0;
    ASSERT_EQ(hnsw_search(fp32_idx, &data[20 * dim], 5, inmem_ids, inmem_dists, &inmem_count), HNSW_SUCCESS);

    ASSERT_EQ(hnsw_save(fp32_idx, fp32_file.c_str()), HNSW_SUCCESS);
    hnsw_free(fp32_idx);

    // Mmap Open & Search
    hnsw_mmap_index_t mmap_fp32 = nullptr;
    ASSERT_EQ(hnsw_mmap_open(fp32_file.c_str(), &mmap_fp32), HNSW_SUCCESS);
    ASSERT_TRUE(mmap_fp32 != nullptr);

    size_t mmap_sz = 0;
    ASSERT_EQ(hnsw_mmap_get_size(mmap_fp32, &mmap_sz), HNSW_SUCCESS);
    ASSERT_EQ(mmap_sz, count);

    size_t mmap_dim = 0;
    ASSERT_EQ(hnsw_mmap_get_dimension(mmap_fp32, &mmap_dim), HNSW_SUCCESS);
    ASSERT_EQ(mmap_dim, dim);

    int mmap_is_sq8 = -1;
    ASSERT_EQ(hnsw_mmap_is_sq8(mmap_fp32, &mmap_is_sq8), HNSW_SUCCESS);
    ASSERT_EQ(mmap_is_sq8, 0);

    uint64_t mmap_ids[5]{};
    float mmap_dists[5]{};
    size_t mmap_count = 0;
    ASSERT_EQ(hnsw_mmap_search(mmap_fp32, &data[20 * dim], 5, mmap_ids, mmap_dists, &mmap_count), HNSW_SUCCESS);
    ASSERT_EQ(mmap_count, inmem_count);

    for (size_t i = 0; i < mmap_count; ++i) {
        ASSERT_EQ(mmap_ids[i], inmem_ids[i]);
        ASSERT_NEAR(mmap_dists[i], inmem_dists[i], 1e-5f);
    }

    // Search with custom ef on mmap
    ASSERT_EQ(hnsw_mmap_search_with_ef(mmap_fp32, &data[20 * dim], 5, 80, mmap_ids, mmap_dists, &mmap_count), HNSW_SUCCESS);
    ASSERT_EQ(mmap_count, static_cast<size_t>(5));
    ASSERT_EQ(mmap_ids[0], static_cast<uint64_t>(21));

    hnsw_free_mmap(mmap_fp32);
    hnsw_free_mmap(nullptr);

    // 2. SQ8 Save & Mmap
    const auto sq8_file = (temp_dir / "test_sq8.bin").string();
    hnsw_index_t sq8_idx = nullptr;
    ASSERT_EQ(hnsw_create_index_sq8(dim, HNSW_METRIC_L2, nullptr, &sq8_idx), HNSW_SUCCESS);

    for (size_t i = 0; i < count; ++i) {
        ASSERT_EQ(hnsw_add(sq8_idx, static_cast<uint64_t>(i + 100), &data[i * dim]), HNSW_SUCCESS);
    }

    uint64_t inmem_sq8_ids[5]{};
    float inmem_sq8_dists[5]{};
    size_t inmem_sq8_count = 0;
    ASSERT_EQ(hnsw_search(sq8_idx, &data[15 * dim], 5, inmem_sq8_ids, inmem_sq8_dists, &inmem_sq8_count), HNSW_SUCCESS);

    ASSERT_EQ(hnsw_save(sq8_idx, sq8_file.c_str()), HNSW_SUCCESS);
    hnsw_free(sq8_idx);

    hnsw_mmap_index_t mmap_sq8 = nullptr;
    ASSERT_EQ(hnsw_mmap_open(sq8_file.c_str(), &mmap_sq8), HNSW_SUCCESS);
    ASSERT_TRUE(mmap_sq8 != nullptr);

    ASSERT_EQ(hnsw_mmap_is_sq8(mmap_sq8, &mmap_is_sq8), HNSW_SUCCESS);
    ASSERT_EQ(mmap_is_sq8, 1);

    uint64_t mmap_sq8_ids[5]{};
    float mmap_sq8_dists[5]{};
    size_t mmap_sq8_count = 0;
    ASSERT_EQ(hnsw_mmap_search(mmap_sq8, &data[15 * dim], 5, mmap_sq8_ids, mmap_sq8_dists, &mmap_sq8_count), HNSW_SUCCESS);
    ASSERT_EQ(mmap_sq8_count, inmem_sq8_count);

    for (size_t i = 0; i < mmap_sq8_count; ++i) {
        ASSERT_EQ(mmap_sq8_ids[i], inmem_sq8_ids[i]);
        ASSERT_NEAR(mmap_sq8_dists[i], inmem_sq8_dists[i], 1e-5f);
    }

    hnsw_free_mmap(mmap_sq8);
}

TEST_CASE(test_c_api_load_lifecycle) {
    const auto temp_dir = get_temp_dir();
    TempCleaner cleaner{temp_dir};

    const size_t dim = 16;
    const size_t count = 50;
    SyntheticVectorGenerator gen(101);
    auto data = gen.generate_uniform(count, dim);

    // 1. FP32 Save & Heap Load
    const auto fp32_file = (temp_dir / "load_fp32.bin").string();
    hnsw_index_t fp32_idx = nullptr;
    ASSERT_EQ(hnsw_create_index(dim, HNSW_METRIC_L2, nullptr, &fp32_idx), HNSW_SUCCESS);

    for (size_t i = 0; i < count; ++i) {
        ASSERT_EQ(hnsw_add(fp32_idx, static_cast<uint64_t>(100 + i), &data[i * dim]), HNSW_SUCCESS);
    }
    ASSERT_EQ(hnsw_save(fp32_idx, fp32_file.c_str()), HNSW_SUCCESS);
    hnsw_free(fp32_idx);

    // Load from disk into new mutable heap index
    hnsw_index_t loaded_fp32 = nullptr;
    ASSERT_EQ(hnsw_load(fp32_file.c_str(), &loaded_fp32), HNSW_SUCCESS);
    ASSERT_TRUE(loaded_fp32 != nullptr);

    size_t loaded_dim = 0;
    ASSERT_EQ(hnsw_get_dimension(loaded_fp32, &loaded_dim), HNSW_SUCCESS);
    ASSERT_EQ(loaded_dim, dim);

    size_t loaded_sz = 0;
    ASSERT_EQ(hnsw_get_size(loaded_fp32, &loaded_sz), HNSW_SUCCESS);
    ASSERT_EQ(loaded_sz, count);

    int is_sq8 = -1;
    ASSERT_EQ(hnsw_is_sq8(loaded_fp32, &is_sq8), HNSW_SUCCESS);
    ASSERT_EQ(is_sq8, 0);

    // Verify search works on loaded index
    uint64_t search_ids[3]{};
    float search_dists[3]{};
    size_t search_count = 0;
    ASSERT_EQ(hnsw_search(loaded_fp32, &data[5 * dim], 3, search_ids, search_dists, &search_count), HNSW_SUCCESS);
    ASSERT_EQ(search_count, static_cast<size_t>(3));
    ASSERT_EQ(search_ids[0], static_cast<uint64_t>(105));
    ASSERT_NEAR(search_dists[0], 0.0f, 1e-5f);

    // Verify loaded index is mutable: insert an additional vector!
    std::vector<float> new_vec(dim, 2.5f);
    ASSERT_EQ(hnsw_add(loaded_fp32, 9999, new_vec.data()), HNSW_SUCCESS);
    ASSERT_EQ(hnsw_get_size(loaded_fp32, &loaded_sz), HNSW_SUCCESS);
    ASSERT_EQ(loaded_sz, count + 1);

    ASSERT_EQ(hnsw_search(loaded_fp32, new_vec.data(), 1, search_ids, search_dists, &search_count), HNSW_SUCCESS);
    ASSERT_EQ(search_ids[0], static_cast<uint64_t>(9999));
    ASSERT_NEAR(search_dists[0], 0.0f, 1e-5f);

    hnsw_free(loaded_fp32);

    // 2. SQ8 Save & Heap Load
    const auto sq8_file = (temp_dir / "load_sq8.bin").string();
    hnsw_index_t sq8_idx = nullptr;
    ASSERT_EQ(hnsw_create_index_sq8(dim, HNSW_METRIC_L2, nullptr, &sq8_idx), HNSW_SUCCESS);

    for (size_t i = 0; i < count; ++i) {
        ASSERT_EQ(hnsw_add(sq8_idx, static_cast<uint64_t>(200 + i), &data[i * dim]), HNSW_SUCCESS);
    }
    ASSERT_EQ(hnsw_save(sq8_idx, sq8_file.c_str()), HNSW_SUCCESS);
    hnsw_free(sq8_idx);

    hnsw_index_t loaded_sq8 = nullptr;
    ASSERT_EQ(hnsw_load(sq8_file.c_str(), &loaded_sq8), HNSW_SUCCESS);
    ASSERT_TRUE(loaded_sq8 != nullptr);

    ASSERT_EQ(hnsw_is_sq8(loaded_sq8, &is_sq8), HNSW_SUCCESS);
    ASSERT_EQ(is_sq8, 1);

    ASSERT_EQ(hnsw_get_size(loaded_sq8, &loaded_sz), HNSW_SUCCESS);
    ASSERT_EQ(loaded_sz, count);

    ASSERT_EQ(hnsw_search(loaded_sq8, &data[10 * dim], 1, search_ids, search_dists, &search_count), HNSW_SUCCESS);
    ASSERT_EQ(search_ids[0], static_cast<uint64_t>(210));

    // Mutate loaded SQ8 index
    ASSERT_EQ(hnsw_add(loaded_sq8, 8888, new_vec.data()), HNSW_SUCCESS);
    ASSERT_EQ(hnsw_get_size(loaded_sq8, &loaded_sz), HNSW_SUCCESS);
    ASSERT_EQ(loaded_sz, count + 1);

    hnsw_free(loaded_sq8);
}

TEST_CASE(test_c_api_error_handling) {
    const auto temp_dir = get_temp_dir();
    TempCleaner cleaner{temp_dir};

    hnsw_index_t index = nullptr;

    // Zero dimension
    ASSERT_EQ(hnsw_create_index(0, HNSW_METRIC_L2, nullptr, &index), HNSW_ERR_INVALID_ARG);
    ASSERT_TRUE(std::strlen(hnsw_get_last_error()) > 0);

    // Null out_index
    ASSERT_EQ(hnsw_create_index(16, HNSW_METRIC_L2, nullptr, nullptr), HNSW_ERR_INVALID_ARG);

    // Invalid metric
    ASSERT_EQ(hnsw_create_index(16, static_cast<hnsw_metric_t>(99), nullptr, &index), HNSW_ERR_INVALID_ARG);

    // Invalid params: m < 2
    hnsw_params_t bad_params{};
    hnsw_default_params(&bad_params);
    bad_params.m = 1;
    ASSERT_EQ(hnsw_create_index(16, HNSW_METRIC_L2, &bad_params, &index), HNSW_ERR_INVALID_ARG);

    // Invalid params: alpha < 1.0
    bad_params.m = 16;
    bad_params.alpha = 0.5f;
    ASSERT_EQ(hnsw_create_index(16, HNSW_METRIC_L2, &bad_params, &index), HNSW_ERR_INVALID_ARG);

    // Invalid params: max_m0 < m
    bad_params.alpha = 1.0f;
    bad_params.m = 16;
    bad_params.max_m0 = 8;
    ASSERT_EQ(hnsw_create_index(16, HNSW_METRIC_L2, &bad_params, &index), HNSW_ERR_INVALID_ARG);

    // SQ8 invalid params
    ASSERT_EQ(hnsw_create_index_sq8(16, HNSW_METRIC_L2, &bad_params, &index), HNSW_ERR_INVALID_ARG);
    bad_params.max_m0 = 32;
    bad_params.m = 1;
    ASSERT_EQ(hnsw_create_index_sq8(16, HNSW_METRIC_L2, &bad_params, &index), HNSW_ERR_INVALID_ARG);
    bad_params.m = 16;
    bad_params.alpha = 0.8f;
    ASSERT_EQ(hnsw_create_index_sq8(16, HNSW_METRIC_L2, &bad_params, &index), HNSW_ERR_INVALID_ARG);
    bad_params.alpha = 1.0f;

    // Create valid index to test operation errors
    ASSERT_EQ(hnsw_create_index(16, HNSW_METRIC_L2, nullptr, &index), HNSW_SUCCESS);

    // Null pointer errors in add
    ASSERT_EQ(hnsw_add(nullptr, 1, nullptr), HNSW_ERR_INVALID_ARG);
    float dummy[16]{};
    ASSERT_EQ(hnsw_add(nullptr, 1, dummy), HNSW_ERR_INVALID_ARG);
    ASSERT_EQ(hnsw_add(index, 1, nullptr), HNSW_ERR_INVALID_ARG);

    // NaN / Inf in vector
    float nan_vec[16]{};
    nan_vec[0] = std::numeric_limits<float>::quiet_NaN();
    ASSERT_EQ(hnsw_add(index, 10, nan_vec), HNSW_ERR_INVALID_ARG);
    nan_vec[0] = std::numeric_limits<float>::infinity();
    ASSERT_EQ(hnsw_add(index, 10, nan_vec), HNSW_ERR_INVALID_ARG);
    nan_vec[0] = 0.0f;

    // Valid add
    ASSERT_EQ(hnsw_add(index, 1, dummy), HNSW_SUCCESS);

    // Duplicate ID error
    ASSERT_EQ(hnsw_add(index, 1, dummy), HNSW_ERR_INVALID_ARG);

    // Batch add with count == 0 and null pointers -> SUCCESS
    ASSERT_EQ(hnsw_add_batch(index, nullptr, nullptr, 0), HNSW_SUCCESS);

    // Batch add with invalid args
    uint64_t dummy_id = 2;
    ASSERT_EQ(hnsw_add_batch(nullptr, &dummy_id, dummy, 1), HNSW_ERR_INVALID_ARG);
    ASSERT_EQ(hnsw_add_batch(index, nullptr, dummy, 1), HNSW_ERR_INVALID_ARG);
    ASSERT_EQ(hnsw_add_batch(index, &dummy_id, nullptr, 1), HNSW_ERR_INVALID_ARG);

    // Search errors
    uint64_t out_ids[5]{};
    float out_dists[5]{};
    size_t out_count = 0;
    ASSERT_EQ(hnsw_search(nullptr, dummy, 5, out_ids, out_dists, &out_count), HNSW_ERR_INVALID_ARG);
    ASSERT_EQ(hnsw_search(index, nullptr, 5, out_ids, out_dists, &out_count), HNSW_ERR_INVALID_ARG);
    ASSERT_EQ(hnsw_search(index, dummy, 5, nullptr, out_dists, &out_count), HNSW_ERR_INVALID_ARG);
    ASSERT_EQ(hnsw_search(index, dummy, 5, out_ids, nullptr, &out_count), HNSW_ERR_INVALID_ARG);
    ASSERT_EQ(hnsw_search(index, dummy, 5, out_ids, out_dists, nullptr), HNSW_ERR_INVALID_ARG);

    // Search query with NaN
    ASSERT_EQ(hnsw_search(index, nan_vec, 5, out_ids, out_dists, &out_count), HNSW_SUCCESS); // nan_vec[0] is 0.0f now
    nan_vec[0] = std::numeric_limits<float>::quiet_NaN();
    ASSERT_EQ(hnsw_search(index, nan_vec, 5, out_ids, out_dists, &out_count), HNSW_ERR_INVALID_ARG);
    nan_vec[0] = 0.0f;

    // Search with k = 0 (and NULL buffers) -> SUCCESS
    ASSERT_EQ(hnsw_search(index, dummy, 0, nullptr, nullptr, &out_count), HNSW_SUCCESS);
    ASSERT_EQ(out_count, static_cast<size_t>(0));
    ASSERT_EQ(hnsw_search(index, dummy, 0, out_ids, out_dists, &out_count), HNSW_SUCCESS);
    ASSERT_EQ(out_count, static_cast<size_t>(0));

    // Getters null validation
    size_t out_sz = 0;
    ASSERT_EQ(hnsw_get_size(nullptr, &out_sz), HNSW_ERR_INVALID_ARG);
    ASSERT_EQ(hnsw_get_size(index, nullptr), HNSW_ERR_INVALID_ARG);
    size_t out_dim = 0;
    ASSERT_EQ(hnsw_get_dimension(nullptr, &out_dim), HNSW_ERR_INVALID_ARG);
    ASSERT_EQ(hnsw_get_dimension(index, nullptr), HNSW_ERR_INVALID_ARG);
    int out_is_sq8 = 0;
    ASSERT_EQ(hnsw_is_sq8(nullptr, &out_is_sq8), HNSW_ERR_INVALID_ARG);
    ASSERT_EQ(hnsw_is_sq8(index, nullptr), HNSW_ERR_INVALID_ARG);

    // Save with null / empty path
    ASSERT_EQ(hnsw_save(nullptr, "test.bin"), HNSW_ERR_INVALID_ARG);
    ASSERT_EQ(hnsw_save(index, nullptr), HNSW_ERR_INVALID_ARG);
    ASSERT_EQ(hnsw_save(index, ""), HNSW_ERR_INVALID_ARG);

    // Load with null / empty / non-existent path
    hnsw_index_t load_idx = nullptr;
    ASSERT_EQ(hnsw_load(nullptr, &load_idx), HNSW_ERR_INVALID_ARG);
    ASSERT_EQ(hnsw_load("test.bin", nullptr), HNSW_ERR_INVALID_ARG);
    ASSERT_EQ(hnsw_load("", &load_idx), HNSW_ERR_INVALID_ARG);
    ASSERT_EQ(hnsw_load("non_existent_file_xyz.bin", &load_idx), HNSW_ERR_NOT_FOUND);

    // Open mmap with nonexistent file
    hnsw_mmap_index_t mmap_idx = nullptr;
    ASSERT_EQ(hnsw_mmap_open(nullptr, &mmap_idx), HNSW_ERR_INVALID_ARG);
    ASSERT_EQ(hnsw_mmap_open("test.bin", nullptr), HNSW_ERR_INVALID_ARG);
    ASSERT_EQ(hnsw_mmap_open("non_existent_file_path_xyz.bin", &mmap_idx), HNSW_ERR_NOT_FOUND);
    ASSERT_TRUE(std::strlen(hnsw_get_last_error()) > 0);

    // Test 0-byte file handling in hnsw_load and hnsw_mmap_open
    const auto empty_file = temp_dir / "empty.bin";
    {
        std::ofstream out(empty_file, std::ios::binary);
    }
    ASSERT_EQ(hnsw_load(empty_file.string().c_str(), &load_idx), HNSW_ERR_IO);
    ASSERT_EQ(hnsw_mmap_open(empty_file.string().c_str(), &mmap_idx), HNSW_ERR_IO);
    ASSERT_TRUE(std::strlen(hnsw_get_last_error()) > 0);

    // Test corrupted file handling in hnsw_load and hnsw_mmap_open
    const auto corrupt_file = temp_dir / "corrupted.bin";
    {
        std::ofstream out(corrupt_file, std::ios::binary);
        out << "This is definitely not a valid 256-byte HNSW binary header!";
    }
    ASSERT_EQ(hnsw_load(corrupt_file.string().c_str(), &load_idx), HNSW_ERR_IO);
    ASSERT_EQ(hnsw_mmap_open(corrupt_file.string().c_str(), &mmap_idx), HNSW_ERR_IO);

    // Mmap getters null checks
    ASSERT_EQ(hnsw_mmap_get_size(nullptr, &out_sz), HNSW_ERR_INVALID_ARG);
    ASSERT_EQ(hnsw_mmap_get_dimension(nullptr, &out_dim), HNSW_ERR_INVALID_ARG);
    ASSERT_EQ(hnsw_mmap_is_sq8(nullptr, &out_is_sq8), HNSW_ERR_INVALID_ARG);

    // Mmap search null checks with nullptr handle
    ASSERT_EQ(hnsw_mmap_search(nullptr, dummy, 5, out_ids, out_dists, &out_count), HNSW_ERR_INVALID_ARG);

    hnsw_free(index);
}

TEST_CASE(test_c_api_dot_product_metric) {
    const size_t dim = 8;
    hnsw_index_t index = nullptr;

    ASSERT_EQ(hnsw_create_index(dim, HNSW_METRIC_DOT_PRODUCT, nullptr, &index), HNSW_SUCCESS);

    float v1[8] = {1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float v2[8] = {0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    ASSERT_EQ(hnsw_add(index, 1, v1), HNSW_SUCCESS);
    ASSERT_EQ(hnsw_add(index, 2, v2), HNSW_SUCCESS);

    uint64_t out_ids[2]{};
    float out_dists[2]{};
    size_t out_count = 0;

    ASSERT_EQ(hnsw_search(index, v1, 2, out_ids, out_dists, &out_count), HNSW_SUCCESS);
    ASSERT_EQ(out_count, static_cast<size_t>(2));
    ASSERT_EQ(out_ids[0], static_cast<uint64_t>(1));

    hnsw_free(index);
}

} // namespace hnsw::test

int main() {
    return hnsw::test::run_all_tests();
}
