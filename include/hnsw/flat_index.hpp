#pragma once

#include "common.hpp"
#include "distance.hpp"

#include <vector>
#include <unordered_map>
#include <span>
#include <filesystem>

namespace hnsw {

class IndexSerializer;

class FlatIndex {
public:
    explicit FlatIndex(
        size_t dimension,
        MetricType metric = MetricType::L2,
        SimdLevel simd = SimdLevel::Auto
    );

    ~FlatIndex() = default;

    FlatIndex(const FlatIndex&) = default;
    FlatIndex& operator=(const FlatIndex&) = default;
    FlatIndex(FlatIndex&&) noexcept = default;
    FlatIndex& operator=(FlatIndex&&) noexcept = default;

    // Adds a single vector with associated ID.
    void add(VectorId id, std::span<const float> vector);

    // Adds a batch of vectors. flat_vectors size must be ids.size() * dimension.
    void add_batch(std::span<const VectorId> ids, std::span<const float> flat_vectors);

    // Performs brute-force Top-K nearest neighbor search.
    [[nodiscard]] std::vector<SearchResult> search(std::span<const float> query, size_t k) const;

    // Performs batch Top-K search.
    [[nodiscard]] std::vector<std::vector<SearchResult>> search_batch(
        std::span<const float> queries,
        size_t num_queries,
        size_t k
    ) const;

    // Retrieves vector view by ID.
    [[nodiscard]] std::span<const float> get_vector(VectorId id) const;

    // Checks if vector ID is indexed.
    [[nodiscard]] bool contains(VectorId id) const noexcept;

    [[nodiscard]] size_t size() const noexcept { return m_ids.size(); }
    [[nodiscard]] size_t dimension() const noexcept { return m_dimension; }
    [[nodiscard]] size_t stride() const noexcept { return m_stride; }
    [[nodiscard]] MetricType metric_type() const noexcept { return m_metric; }
    [[nodiscard]] SimdLevel simd_level() const noexcept { return m_simd; }

    void reserve(size_t capacity);
    void clear() noexcept;

    void save(const std::filesystem::path& path) const;
    static FlatIndex load(const std::filesystem::path& path, SimdLevel simd = SimdLevel::Auto);

    friend class IndexSerializer;

private:
    size_t m_dimension{0};
    size_t m_stride{0};
    MetricType m_metric{MetricType::L2};
    SimdLevel m_simd{SimdLevel::Auto};
    DistanceKernel m_kernel{nullptr};
    Batch4DistanceKernel m_batch4_kernel{nullptr};

    std::vector<float, AlignedAllocator<float, 64>> m_storage;
    std::vector<VectorId> m_ids;
    std::unordered_map<VectorId, size_t> m_id_to_idx;
};

} // namespace hnsw
