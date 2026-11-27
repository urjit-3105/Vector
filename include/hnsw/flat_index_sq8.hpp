#pragma once

#include "hnsw/common.hpp"
#include "hnsw/distance.hpp"
#include "hnsw/quantization.hpp"

#include <vector>
#include <unordered_map>
#include <span>
#include <filesystem>

namespace hnsw {

class IndexSerializer;

class FlatIndexSQ8 {
public:
    explicit FlatIndexSQ8(
        size_t dimension,
        MetricType metric = MetricType::L2,
        SimdLevel simd = SimdLevel::Auto
    );

    ~FlatIndexSQ8() = default;

    FlatIndexSQ8(const FlatIndexSQ8&) = default;
    FlatIndexSQ8& operator=(const FlatIndexSQ8&) = default;
    FlatIndexSQ8(FlatIndexSQ8&&) noexcept = default;
    FlatIndexSQ8& operator=(FlatIndexSQ8&&) noexcept = default;

    // Adds a single unquantized vector with associated ID.
    // The vector is quantized on-the-fly into 64-byte aligned INT8 buffers.
    void add(VectorId id, std::span<const float> vector);

    // Adds a pre-quantized vector with associated ID.
    void add_quantized(VectorId id, std::span<const uint8_t> codes, float scale, float offset);

    // Adds a batch of unquantized vectors. flat_vectors size must be ids.size() * dimension.
    void add_batch(std::span<const VectorId> ids, std::span<const float> flat_vectors);

    // Performs brute-force Top-K nearest neighbor search using fast asymmetric distance SIMD.
    [[nodiscard]] std::vector<SearchResult> search(std::span<const float> query, size_t k) const;

    // Performs batch Top-K search.
    [[nodiscard]] std::vector<std::vector<SearchResult>> search_batch(
        std::span<const float> queries,
        size_t num_queries,
        size_t k
    ) const;

    // Reconstructs (dequantizes) an indexed vector into FP32 by VectorId.
    [[nodiscard]] std::vector<float> reconstruct(VectorId id) const;
    void reconstruct(VectorId id, std::span<float> out) const;

    // Retrieves quantized view of an indexed vector by VectorId.
    [[nodiscard]] QuantizedVectorView get_quantized_vector(VectorId id) const;

    // Checks if vector ID is indexed.
    [[nodiscard]] bool contains(VectorId id) const noexcept;

    [[nodiscard]] size_t size() const noexcept { return m_ids.size(); }
    [[nodiscard]] size_t dimension() const noexcept { return m_dimension; }
    [[nodiscard]] size_t code_stride() const noexcept { return m_code_stride; }
    [[nodiscard]] MetricType metric_type() const noexcept { return m_metric; }
    [[nodiscard]] SimdLevel simd_level() const noexcept { return m_simd; }
    [[nodiscard]] SimdLevel effective_simd_level() const noexcept { return m_effective_simd; }

    // Memory footprint tracking: raw quantized byte vector buffer vs unquantized FP32 buffer
    [[nodiscard]] size_t raw_vector_bytes() const noexcept {
        return m_codes.capacity() * sizeof(uint8_t);
    }

    [[nodiscard]] size_t total_bytes() const noexcept {
        return (m_codes.capacity() * sizeof(uint8_t))
             + (m_scales.capacity() * sizeof(float))
             + (m_offsets.capacity() * sizeof(float))
             + (m_ids.capacity() * sizeof(VectorId))
             + (m_id_to_idx.size() * (sizeof(VectorId) + sizeof(size_t) + sizeof(void*)));
    }

    void reserve(size_t capacity);
    void clear() noexcept;

    void save(const std::filesystem::path& path) const;
    static FlatIndexSQ8 load(const std::filesystem::path& path, SimdLevel simd = SimdLevel::Auto);

    friend class IndexSerializer;

private:
    size_t m_dimension{0};
    size_t m_code_stride{0};
    MetricType m_metric{MetricType::L2};
    SimdLevel m_simd{SimdLevel::Auto};
    SimdLevel m_effective_simd{SimdLevel::Scalar};
    AsymmetricDistanceKernel m_asym_kernel{nullptr};
    Batch4AsymmetricDistanceKernel m_batch4_asym_kernel{nullptr};

    std::vector<uint8_t, AlignedAllocator<uint8_t, 64>> m_codes;
    std::vector<float> m_scales;
    std::vector<float> m_offsets;
    std::vector<VectorId> m_ids;
    std::unordered_map<VectorId, size_t> m_id_to_idx;
};

} // namespace hnsw
