#pragma once

#include "common.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <vector>
#include <istream>
#include <filesystem>

namespace hnsw {

constexpr size_t MAX_DATASET_DIMENSION = 100000;
constexpr size_t MAX_DATASET_K = 100000;

/// Contiguous in-memory representation of float vectors loaded from .fvecs files.
/// Vectors are stored in a 64-byte aligned buffer suitable for SIMD loads.
struct FvecsDataset {
    size_t count{0};
    size_t dimension{0};
    std::vector<float, AlignedAllocator<float, 64>> data;

    [[nodiscard]] std::span<const float> operator[](size_t index) const {
        if (index >= count) {
            throw std::out_of_range("Vector index " + std::to_string(index) + " out of bounds (" + std::to_string(count) + ")");
        }
        return std::span<const float>(&data[index * dimension], dimension);
    }

    [[nodiscard]] std::span<const float> get(size_t index) const {
        return (*this)[index];
    }

    [[nodiscard]] bool empty() const noexcept { return count == 0; }
    [[nodiscard]] size_t size() const noexcept { return count; }
};

/// Contiguous in-memory representation of integer ground-truth nearest neighbors loaded from .ivecs files.
struct IvecsDataset {
    size_t count{0};
    size_t k{0};
    std::vector<int32_t> data;

    [[nodiscard]] std::span<const int32_t> operator[](size_t index) const {
        if (index >= count) {
            throw std::out_of_range("Ivecs record index " + std::to_string(index) + " out of bounds (" + std::to_string(count) + ")");
        }
        return std::span<const int32_t>(&data[index * k], k);
    }

    [[nodiscard]] std::span<const int32_t> get(size_t index) const {
        return (*this)[index];
    }

    [[nodiscard]] bool empty() const noexcept { return count == 0; }
    [[nodiscard]] size_t size() const noexcept { return count; }
};

/// Cross-platform RAII memory-mapped file abstraction.
/// Encapsulates OS-specific handles without leaking Windows or POSIX headers into public includes.
class MemoryMappedFile {
public:
    MemoryMappedFile();
    explicit MemoryMappedFile(const std::filesystem::path& path);
    ~MemoryMappedFile();

    MemoryMappedFile(const MemoryMappedFile&) = delete;
    MemoryMappedFile& operator=(const MemoryMappedFile&) = delete;

    MemoryMappedFile(MemoryMappedFile&& other) noexcept;
    MemoryMappedFile& operator=(MemoryMappedFile&& other) noexcept;

    void open(const std::filesystem::path& path);

    [[nodiscard]] const uint8_t* data() const noexcept;
    [[nodiscard]] size_t size() const noexcept;
    [[nodiscard]] bool is_open() const noexcept;
    void close() noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> m_impl;
};

/// Zero-copy memory-mapped parser for .fvecs binary datasets.
/// Each record begins with a 4-byte integer dimension D, followed by D IEEE 754 32-bit floats.
class MemoryMappedFvecs {
public:
    explicit MemoryMappedFvecs(const std::string& filepath);
    ~MemoryMappedFvecs() = default;

    MemoryMappedFvecs(const MemoryMappedFvecs&) = delete;
    MemoryMappedFvecs& operator=(const MemoryMappedFvecs&) = delete;
    MemoryMappedFvecs(MemoryMappedFvecs&&) noexcept;
    MemoryMappedFvecs& operator=(MemoryMappedFvecs&&) noexcept;

    [[nodiscard]] size_t count() const noexcept { return m_count; }
    [[nodiscard]] size_t dimension() const noexcept { return m_dimension; }
    [[nodiscard]] bool empty() const noexcept { return m_count == 0; }

    /// Returns a zero-copy span viewing the float data of vector at index.
    [[nodiscard]] std::span<const float> operator[](size_t index) const;
    [[nodiscard]] std::span<const float> get(size_t index) const { return (*this)[index]; }

    /// Materializes the memory-mapped vectors into a contiguous 64-byte aligned buffer.
    /// If max_vectors > 0, materializes at most max_vectors vectors.
    [[nodiscard]] std::vector<float, AlignedAllocator<float, 64>> to_aligned_vector(size_t max_vectors = 0) const;

private:
    MemoryMappedFile m_file;
    size_t m_count{0};
    size_t m_dimension{0};
    size_t m_stride_bytes{0};
};

/// Zero-copy memory-mapped parser for .ivecs ground truth datasets.
/// Each record begins with a 4-byte integer neighbor count K, followed by K 32-bit integer IDs.
class MemoryMappedIvecs {
public:
    explicit MemoryMappedIvecs(const std::string& filepath);
    ~MemoryMappedIvecs() = default;

    MemoryMappedIvecs(const MemoryMappedIvecs&) = delete;
    MemoryMappedIvecs& operator=(const MemoryMappedIvecs&) = delete;
    MemoryMappedIvecs(MemoryMappedIvecs&&) noexcept;
    MemoryMappedIvecs& operator=(MemoryMappedIvecs&&) noexcept;

    [[nodiscard]] size_t count() const noexcept { return m_count; }
    [[nodiscard]] size_t k() const noexcept { return m_k; }
    [[nodiscard]] bool empty() const noexcept { return m_count == 0; }

    /// Returns a zero-copy span viewing the neighbor IDs at query index.
    [[nodiscard]] std::span<const int32_t> operator[](size_t index) const;
    [[nodiscard]] std::span<const int32_t> get(size_t index) const { return (*this)[index]; }

    /// Materializes the ground-truth IDs into a standard vector.
    /// If max_records > 0, materializes at most max_records records.
    [[nodiscard]] std::vector<int32_t> to_vector(size_t max_records = 0) const;

private:
    MemoryMappedFile m_file;
    size_t m_count{0};
    size_t m_k{0};
    size_t m_stride_bytes{0};
};

/// Loads an .fvecs file into an aligned in-memory FvecsDataset.
/// If max_vectors > 0, reads at most max_vectors records.
[[nodiscard]] FvecsDataset load_fvecs(const std::string& filepath, size_t max_vectors = 0);

/// Loads an .ivecs file into an in-memory IvecsDataset.
/// If max_records > 0, reads at most max_records records.
[[nodiscard]] IvecsDataset load_ivecs(const std::string& filepath, size_t max_records = 0);

/// Buffered streaming loader for .fvecs files using standard streams.
[[nodiscard]] FvecsDataset load_fvecs_stream(std::istream& is, size_t max_vectors = 0);
[[nodiscard]] FvecsDataset load_fvecs_stream(const std::string& filepath, size_t max_vectors = 0);

/// Buffered streaming loader for .ivecs files using standard streams.
[[nodiscard]] IvecsDataset load_ivecs_stream(std::istream& is, size_t max_records = 0);
[[nodiscard]] IvecsDataset load_ivecs_stream(const std::string& filepath, size_t max_records = 0);

/// Writes float vectors to an .fvecs file.
/// data.size() must be an exact multiple of dimension.
void save_fvecs(const std::string& filepath, std::span<const float> data, size_t dimension);

/// Writes integer IDs to an .ivecs file.
/// data.size() must be an exact multiple of k.
void save_ivecs(const std::string& filepath, std::span<const int32_t> data, size_t k);

/// Computes Recall@K for a single query against ground truth IDs:
///   $$\text{Recall}@K = \frac{|\text{search\_results}[0..K-1] \cap \text{ground\_truth}[0..K-1]|}{K}$$
[[nodiscard]] double compute_recall_at_k(
    std::span<const SearchResult> search_results,
    std::span<const int32_t> ground_truth,
    size_t k
);

/// Computes average Recall@K across multiple queries against an IvecsDataset.
[[nodiscard]] double compute_recall_at_k(
    const std::vector<std::vector<SearchResult>>& search_results,
    const IvecsDataset& ground_truth,
    size_t k
);

/// Computes average Recall@K across multiple queries against brute-force SearchResult ground truth.
[[nodiscard]] double compute_recall_at_k(
    const std::vector<std::vector<SearchResult>>& search_results,
    const std::vector<std::vector<SearchResult>>& ground_truth,
    size_t k
);

struct SyntheticSiftConfig {
    size_t num_base{10000};
    size_t num_queries{100};
    size_t dimension{128};
    size_t ground_truth_k{100};
    size_t num_clusters{10};
    uint64_t seed{42};
};

struct SyntheticSiftDatasets {
    FvecsDataset base;
    FvecsDataset queries;
    IvecsDataset ground_truth;
};

struct SyntheticSiftFiles {
    std::string base_file;
    std::string query_file;
    std::string groundtruth_file;
};

/// Programmatic synthetic dataset generator for hermetic unit testing and automated CI benchmarking.
/// Computes exact brute-force L2 ground truth via FlatIndex.
[[nodiscard]] SyntheticSiftDatasets generate_synthetic_sift_dataset(
    const SyntheticSiftConfig& config = {}
);

/// Generates synthetic SIFT datasets and serializes them to .fvecs / .ivecs files in output_dir.
SyntheticSiftFiles generate_synthetic_sift_files(
    const std::string& output_dir,
    const SyntheticSiftConfig& config = {}
);

} // namespace hnsw
