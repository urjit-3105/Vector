#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>
#include <span>
#include <filesystem>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <stdexcept>

#include "hnsw/common.hpp"
#include "hnsw/distance.hpp"
#include "hnsw/quantization.hpp"
#include "hnsw/flat_index.hpp"
#include "hnsw/hnsw_index.hpp"
#include "hnsw/flat_index_sq8.hpp"
#include "hnsw/hnsw_index_sq8.hpp"
#include "hnsw/dataset_loader.hpp"

namespace hnsw {

constexpr uint32_t HNSW_MAGIC = 0x57534E48; // "HNSW" in little-endian ASCII ('H', 'N', 'S', 'W')
constexpr uint32_t HNSW_VERSION = 1;
constexpr uint32_t HNSW_ENDIANNESS = 0x01020304;

enum class IndexType : uint32_t {
    Flat = 0,
    Hnsw = 1,
    FlatSQ8 = 2,
    HnswSQ8 = 3
};

#pragma pack(push, 1)
struct alignas(64) FileHeader {
    char magic[4]{'H', 'N', 'S', 'W'};
    uint32_t version{HNSW_VERSION};
    uint32_t endianness{HNSW_ENDIANNESS};
    uint32_t index_type{0};
    uint32_t metric_type{0};
    uint32_t pad0{0};
    uint64_t dimension{0};
    uint64_t count{0};
    uint32_t m{0};
    uint32_t max_m0{0};
    uint32_t ef_construction{0};
    uint32_t ef_search{0};
    float alpha{1.0f};
    int32_t max_level{-1};
    uint32_t enter_point{0};
    uint32_t pad1{0};

    // 64-byte aligned file offsets and sizes
    uint64_t ids_offset{0};
    uint64_t ids_bytes{0};
    uint64_t vectors_offset{0};
    uint64_t vectors_bytes{0};
    uint64_t sq8_meta_offset{0};
    uint64_t sq8_meta_bytes{0};
    uint64_t graph_offset{0};
    uint64_t graph_bytes{0};
    uint64_t total_file_size{0};
    uint64_t header_checksum{0};
    uint64_t payload_checksum{0};
    uint8_t reserved[96]{0};
};
#pragma pack(pop)

static_assert(sizeof(FileHeader) == 256, "FileHeader must be exactly 256 bytes");

// 64-bit FNV-1a streaming hash for checksum computation
constexpr uint64_t FNV_OFFSET_BASIS = 14695981039346656037ULL;
constexpr uint64_t FNV_PRIME = 1099511628211ULL;

inline uint64_t compute_checksum(const void* data, size_t len, uint64_t hash = FNV_OFFSET_BASIS) noexcept {
    const auto* ptr = static_cast<const uint8_t*>(data);
    for (size_t i = 0; i < len; ++i) {
        hash ^= static_cast<uint64_t>(ptr[i]);
        hash *= FNV_PRIME;
    }
    return hash;
}

inline uint64_t compute_header_checksum(const FileHeader& header) noexcept {
    FileHeader copy = header;
    copy.header_checksum = 0;
    return compute_checksum(&copy, sizeof(FileHeader));
}

// =============================================================================
// IndexSerializer - Friend helper for full encapsulation
// =============================================================================

class IndexSerializer {
public:
    static void save_flat(const FlatIndex& index, const std::filesystem::path& path);
    static void save_hnsw(const HnswIndex& index, const std::filesystem::path& path);
    static void save_flat_sq8(const FlatIndexSQ8& index, const std::filesystem::path& path);
    static void save_hnsw_sq8(const HnswIndexSQ8& index, const std::filesystem::path& path);

    static FlatIndex load_flat(const std::filesystem::path& path, SimdLevel simd);
    static HnswIndex load_hnsw(const std::filesystem::path& path, SimdLevel simd);
    static FlatIndexSQ8 load_flat_sq8(const std::filesystem::path& path, SimdLevel simd);
    static HnswIndexSQ8 load_hnsw_sq8(const std::filesystem::path& path, SimdLevel simd);

    static void load_flat(const std::filesystem::path& path, FlatIndex& index, SimdLevel simd);
    static void load_hnsw(const std::filesystem::path& path, HnswIndex& index, SimdLevel simd);
    static void load_flat_sq8(const std::filesystem::path& path, FlatIndexSQ8& index, SimdLevel simd);
    static void load_hnsw_sq8(const std::filesystem::path& path, HnswIndexSQ8& index, SimdLevel simd);
};

// =============================================================================
// Top-Level Public Persistence API
// =============================================================================

void save_index(const FlatIndex& index, const std::filesystem::path& path);
void save_index(const HnswIndex& index, const std::filesystem::path& path);
void save_index(const FlatIndexSQ8& index, const std::filesystem::path& path);
void save_index(const HnswIndexSQ8& index, const std::filesystem::path& path);

FlatIndex load_flat_index(const std::filesystem::path& path, SimdLevel simd = SimdLevel::Auto);
HnswIndex load_hnsw_index(const std::filesystem::path& path, SimdLevel simd = SimdLevel::Auto);
FlatIndexSQ8 load_flat_index_sq8(const std::filesystem::path& path, SimdLevel simd = SimdLevel::Auto);
HnswIndexSQ8 load_hnsw_index_sq8(const std::filesystem::path& path, SimdLevel simd = SimdLevel::Auto);

void load_index(const std::filesystem::path& path, FlatIndex& index, SimdLevel simd = SimdLevel::Auto);
void load_index(const std::filesystem::path& path, HnswIndex& index, SimdLevel simd = SimdLevel::Auto);
void load_index(const std::filesystem::path& path, FlatIndexSQ8& index, SimdLevel simd = SimdLevel::Auto);
void load_index(const std::filesystem::path& path, HnswIndexSQ8& index, SimdLevel simd = SimdLevel::Auto);

FileHeader inspect_index_file(const std::filesystem::path& path);
[[nodiscard]] bool verify_index_file(const std::filesystem::path& path);

// =============================================================================
// Zero-Copy Memory-Mapped Search Classes
// =============================================================================

class MmapFlatIndex {
public:
    explicit MmapFlatIndex(const std::filesystem::path& path, SimdLevel simd = SimdLevel::Auto);
    ~MmapFlatIndex() = default;

    MmapFlatIndex(const MmapFlatIndex&) = delete;
    MmapFlatIndex& operator=(const MmapFlatIndex&) = delete;

    MmapFlatIndex(MmapFlatIndex&& other) noexcept;
    MmapFlatIndex& operator=(MmapFlatIndex&& other) noexcept;

    [[nodiscard]] std::vector<SearchResult> search(std::span<const float> query, size_t k) const;

    [[nodiscard]] std::vector<std::vector<SearchResult>> search_batch(
        std::span<const float> queries,
        size_t num_queries,
        size_t k
    ) const;

    [[nodiscard]] std::span<const float> get_vector(VectorId id) const;
    [[nodiscard]] bool contains(VectorId id) const;

    [[nodiscard]] size_t size() const noexcept { return m_count; }
    [[nodiscard]] size_t dimension() const noexcept { return m_dimension; }
    [[nodiscard]] size_t stride() const noexcept { return m_stride; }
    [[nodiscard]] MetricType metric_type() const noexcept { return m_metric; }
    [[nodiscard]] SimdLevel simd_level() const noexcept { return m_simd; }
    [[nodiscard]] bool empty() const noexcept { return m_count == 0; }
    [[nodiscard]] bool verify_integrity() const;

private:
    void ensure_id_map() const;

    MemoryMappedFile m_mmap;
    const float* m_vectors{nullptr};
    const VectorId* m_ids{nullptr};

    size_t m_dimension{0};
    size_t m_stride{0};
    size_t m_count{0};
    MetricType m_metric{MetricType::L2};
    SimdLevel m_simd{SimdLevel::Auto};
    DistanceKernel m_kernel{nullptr};
    Batch4DistanceKernel m_batch4_kernel{nullptr};

    mutable std::unique_ptr<std::once_flag> m_id_map_flag;
    mutable std::unordered_map<VectorId, size_t> m_id_to_idx;
};

class MmapHnswIndex {
public:
    explicit MmapHnswIndex(const std::filesystem::path& path, SimdLevel simd = SimdLevel::Auto);
    ~MmapHnswIndex() = default;

    MmapHnswIndex(const MmapHnswIndex&) = delete;
    MmapHnswIndex& operator=(const MmapHnswIndex&) = delete;

    MmapHnswIndex(MmapHnswIndex&& other) noexcept;
    MmapHnswIndex& operator=(MmapHnswIndex&& other) noexcept;

    [[nodiscard]] std::vector<SearchResult> search(std::span<const float> query, size_t k) const;
    [[nodiscard]] std::vector<SearchResult> search(std::span<const float> query, size_t k, size_t ef_search) const;

    [[nodiscard]] std::vector<std::vector<SearchResult>> search_batch(
        std::span<const float> queries,
        size_t num_queries,
        size_t k
    ) const;

    [[nodiscard]] std::vector<std::vector<SearchResult>> search_batch(
        std::span<const float> queries,
        size_t num_queries,
        size_t k,
        size_t ef_search
    ) const;

    [[nodiscard]] std::span<const float> get_vector(VectorId id) const;
    [[nodiscard]] std::span<const float> get_vector_by_node(NodeId node) const;
    [[nodiscard]] bool contains(VectorId id) const;

    [[nodiscard]] size_t size() const noexcept { return m_count; }
    [[nodiscard]] size_t dimension() const noexcept { return m_dimension; }
    [[nodiscard]] size_t stride() const noexcept { return m_stride; }
    [[nodiscard]] MetricType metric_type() const noexcept { return m_metric; }
    [[nodiscard]] SimdLevel simd_level() const noexcept { return m_simd; }
    [[nodiscard]] const HnswConfig& config() const noexcept { return m_config; }
    [[nodiscard]] int max_level() const noexcept { return m_max_level; }
    [[nodiscard]] NodeId entry_point() const noexcept { return m_enter_point; }
    [[nodiscard]] NodeId enter_point() const noexcept { return m_enter_point; }
    [[nodiscard]] bool empty() const noexcept { return m_count == 0; }
    [[nodiscard]] bool verify_integrity() const;

    [[nodiscard]] int node_level(NodeId node) const;
    [[nodiscard]] std::span<const NodeId> node_neighbors(NodeId node, int level) const;
    [[nodiscard]] VectorId node_external_id(NodeId node) const;

private:
    [[nodiscard]] const float* get_vector_ptr(NodeId node) const noexcept {
        return &m_vectors[static_cast<size_t>(node) * m_stride];
    }

    [[nodiscard]] Distance compute_node_distance(const float* query, NodeId node) const noexcept {
        return m_kernel(query, get_vector_ptr(node), m_dimension);
    }

    [[nodiscard]] NodeId greedy_search_layer(
        const float* query,
        NodeId enter_point,
        int layer
    ) const;

    [[nodiscard]] std::vector<Candidate> search_layer(
        const float* query,
        NodeId enter_point,
        size_t ef,
        int layer
    ) const;

    void ensure_id_map() const;

    MemoryMappedFile m_mmap;
    const float* m_vectors{nullptr};
    const VectorId* m_ids{nullptr};
    const uint64_t* m_node_offsets{nullptr};
    const uint8_t* m_graph_base{nullptr};

    size_t m_dimension{0};
    size_t m_stride{0};
    size_t m_count{0};
    MetricType m_metric{MetricType::L2};
    SimdLevel m_simd{SimdLevel::Auto};
    DistanceKernel m_kernel{nullptr};
    Batch4DistanceKernel m_batch4_kernel{nullptr};
    HnswConfig m_config{};
    int m_max_level{-1};
    NodeId m_enter_point{0};

    mutable std::unique_ptr<std::once_flag> m_id_map_flag;
    mutable std::unordered_map<VectorId, NodeId> m_id_to_node;
};

class MmapFlatIndexSQ8 {
public:
    explicit MmapFlatIndexSQ8(const std::filesystem::path& path, SimdLevel simd = SimdLevel::Auto);
    ~MmapFlatIndexSQ8() = default;

    MmapFlatIndexSQ8(const MmapFlatIndexSQ8&) = delete;
    MmapFlatIndexSQ8& operator=(const MmapFlatIndexSQ8&) = delete;

    MmapFlatIndexSQ8(MmapFlatIndexSQ8&& other) noexcept;
    MmapFlatIndexSQ8& operator=(MmapFlatIndexSQ8&& other) noexcept;

    [[nodiscard]] std::vector<SearchResult> search(std::span<const float> query, size_t k) const;

    [[nodiscard]] std::vector<std::vector<SearchResult>> search_batch(
        std::span<const float> queries,
        size_t num_queries,
        size_t k
    ) const;

    [[nodiscard]] std::vector<float> reconstruct(VectorId id) const;
    void reconstruct(VectorId id, std::span<float> out) const;

    [[nodiscard]] QuantizedVectorView get_quantized_vector(VectorId id) const;
    [[nodiscard]] bool contains(VectorId id) const;

    [[nodiscard]] size_t size() const noexcept { return m_count; }
    [[nodiscard]] size_t dimension() const noexcept { return m_dimension; }
    [[nodiscard]] size_t code_stride() const noexcept { return m_code_stride; }
    [[nodiscard]] MetricType metric_type() const noexcept { return m_metric; }
    [[nodiscard]] SimdLevel simd_level() const noexcept { return m_simd; }
    [[nodiscard]] SimdLevel effective_simd_level() const noexcept { return m_effective_simd; }
    [[nodiscard]] bool empty() const noexcept { return m_count == 0; }
    [[nodiscard]] bool verify_integrity() const;

private:
    void ensure_id_map() const;

    MemoryMappedFile m_mmap;
    const uint8_t* m_codes{nullptr};
    const float* m_scales{nullptr};
    const float* m_offsets{nullptr};
    const VectorId* m_ids{nullptr};

    size_t m_dimension{0};
    size_t m_code_stride{0};
    size_t m_count{0};
    MetricType m_metric{MetricType::L2};
    SimdLevel m_simd{SimdLevel::Auto};
    SimdLevel m_effective_simd{SimdLevel::Scalar};
    AsymmetricDistanceKernel m_asym_kernel{nullptr};
    Batch4AsymmetricDistanceKernel m_batch4_asym_kernel{nullptr};

    mutable std::unique_ptr<std::once_flag> m_id_map_flag;
    mutable std::unordered_map<VectorId, size_t> m_id_to_idx;
};

class MmapHnswIndexSQ8 {
public:
    explicit MmapHnswIndexSQ8(const std::filesystem::path& path, SimdLevel simd = SimdLevel::Auto);
    ~MmapHnswIndexSQ8() = default;

    MmapHnswIndexSQ8(const MmapHnswIndexSQ8&) = delete;
    MmapHnswIndexSQ8& operator=(const MmapHnswIndexSQ8&) = delete;

    MmapHnswIndexSQ8(MmapHnswIndexSQ8&& other) noexcept;
    MmapHnswIndexSQ8& operator=(MmapHnswIndexSQ8&& other) noexcept;

    [[nodiscard]] std::vector<SearchResult> search(std::span<const float> query, size_t k) const;
    [[nodiscard]] std::vector<SearchResult> search(std::span<const float> query, size_t k, size_t ef_search) const;

    [[nodiscard]] std::vector<std::vector<SearchResult>> search_batch(
        std::span<const float> queries,
        size_t num_queries,
        size_t k
    ) const;

    [[nodiscard]] std::vector<std::vector<SearchResult>> search_batch(
        std::span<const float> queries,
        size_t num_queries,
        size_t k,
        size_t ef_search
    ) const;

    [[nodiscard]] std::vector<float> reconstruct(VectorId id) const;
    void reconstruct(VectorId id, std::span<float> out) const;

    [[nodiscard]] QuantizedVectorView get_quantized_vector(VectorId id) const;
    [[nodiscard]] QuantizedVectorView get_quantized_node_vector(NodeId node) const;
    [[nodiscard]] bool contains(VectorId id) const;

    [[nodiscard]] size_t size() const noexcept { return m_count; }
    [[nodiscard]] size_t dimension() const noexcept { return m_dimension; }
    [[nodiscard]] size_t code_stride() const noexcept { return m_code_stride; }
    [[nodiscard]] MetricType metric_type() const noexcept { return m_metric; }
    [[nodiscard]] SimdLevel simd_level() const noexcept { return m_simd; }
    [[nodiscard]] SimdLevel effective_simd_level() const noexcept { return m_effective_simd; }
    [[nodiscard]] const HnswConfig& config() const noexcept { return m_config; }
    [[nodiscard]] int max_level() const noexcept { return m_enter_point_level; }
    [[nodiscard]] int entry_point_level() const noexcept { return m_enter_point_level; }
    [[nodiscard]] NodeId entry_point() const noexcept { return m_enter_point; }
    [[nodiscard]] NodeId enter_point() const noexcept { return m_enter_point; }
    [[nodiscard]] bool empty() const noexcept { return m_count == 0; }
    [[nodiscard]] bool verify_integrity() const;

    [[nodiscard]] int node_level(NodeId node) const;
    [[nodiscard]] std::span<const NodeId> node_neighbors(NodeId node, int level) const;
    [[nodiscard]] VectorId node_external_id(NodeId node) const;

private:
    [[nodiscard]] const uint8_t* get_code_ptr(NodeId node) const noexcept {
        return &m_codes[static_cast<size_t>(node) * m_code_stride];
    }

    [[nodiscard]] Distance compute_node_distance(const float* query, NodeId node) const noexcept {
        return m_asym_kernel(query, get_code_ptr(node), m_scales[node], m_offsets[node], m_dimension);
    }

    [[nodiscard]] NodeId greedy_search_layer(
        const float* query,
        NodeId enter_point,
        int layer
    ) const;

    [[nodiscard]] std::vector<Candidate> search_layer(
        const float* query,
        NodeId enter_point,
        size_t ef,
        int layer
    ) const;

    void ensure_id_map() const;

    MemoryMappedFile m_mmap;
    const uint8_t* m_codes{nullptr};
    const float* m_scales{nullptr};
    const float* m_offsets{nullptr};
    const VectorId* m_ids{nullptr};
    const uint64_t* m_node_offsets{nullptr};
    const uint8_t* m_graph_base{nullptr};

    size_t m_dimension{0};
    size_t m_code_stride{0};
    size_t m_count{0};
    MetricType m_metric{MetricType::L2};
    SimdLevel m_simd{SimdLevel::Auto};
    SimdLevel m_effective_simd{SimdLevel::Scalar};
    AsymmetricDistanceKernel m_asym_kernel{nullptr};
    SymmetricDistanceKernel m_sym_kernel{nullptr};
    HnswConfig m_config{};
    int m_enter_point_level{-1};
    NodeId m_enter_point{0};

    mutable std::unique_ptr<std::once_flag> m_id_map_flag;
    mutable std::unordered_map<VectorId, NodeId> m_id_to_node;
};

} // namespace hnsw
