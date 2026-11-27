#pragma once

#include "hnsw/common.hpp"
#include "hnsw/distance.hpp"
#include "hnsw/quantization.hpp"
#include "hnsw/hnsw_index.hpp"

#include <vector>
#include <unordered_map>
#include <span>
#include <random>
#include <filesystem>

namespace hnsw {

class IndexSerializer;

class HnswIndexSQ8 {
public:
    static constexpr int MAX_LEVEL = 32;

    explicit HnswIndexSQ8(
        size_t dimension,
        MetricType metric = MetricType::L2,
        const HnswConfig& config = {},
        SimdLevel simd = SimdLevel::Auto
    );

    ~HnswIndexSQ8() = default;

    HnswIndexSQ8(const HnswIndexSQ8&) = default;
    HnswIndexSQ8& operator=(const HnswIndexSQ8&) = default;
    HnswIndexSQ8(HnswIndexSQ8&&) noexcept = default;
    HnswIndexSQ8& operator=(HnswIndexSQ8&&) noexcept = default;

    // Adds a single unquantized vector with associated external VectorId.
    void add(VectorId id, std::span<const float> vector);

    // Adds a batch of unquantized vectors.
    void add_batch(std::span<const VectorId> ids, std::span<const float> flat_vectors);

    // Performs HNSW Top-K nearest neighbor search with default config ef_search.
    [[nodiscard]] std::vector<SearchResult> search(std::span<const float> query, size_t k) const;

    // Performs HNSW Top-K nearest neighbor search with custom ef_search.
    [[nodiscard]] std::vector<SearchResult> search(std::span<const float> query, size_t k, size_t ef_search) const;

    // Performs batch Top-K search.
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

    // Retrieves reconstructed FP32 vector by external VectorId.
    [[nodiscard]] std::vector<float> reconstruct(VectorId id) const;
    void reconstruct(VectorId id, std::span<float> out) const;

    // Retrieves quantized view by external VectorId.
    [[nodiscard]] QuantizedVectorView get_quantized_vector(VectorId id) const;

    // Retrieves quantized view by internal NodeId.
    [[nodiscard]] QuantizedVectorView get_quantized_node_vector(NodeId node_id) const;

    [[nodiscard]] bool contains(VectorId id) const noexcept;
    [[nodiscard]] size_t size() const noexcept { return m_nodes.size(); }
    [[nodiscard]] size_t dimension() const noexcept { return m_dimension; }
    [[nodiscard]] size_t code_stride() const noexcept { return m_code_stride; }
    [[nodiscard]] MetricType metric_type() const noexcept { return m_metric; }
    [[nodiscard]] SimdLevel simd_level() const noexcept { return m_simd; }
    [[nodiscard]] SimdLevel effective_simd_level() const noexcept { return m_effective_simd; }
    [[nodiscard]] const HnswConfig& config() const noexcept { return m_config; }
    [[nodiscard]] NodeId enter_point() const noexcept { return m_enter_point; }
    [[nodiscard]] int max_level() const noexcept { return m_enter_point_level; }
    [[nodiscard]] int entry_point_level() const noexcept { return m_enter_point_level; }
    [[nodiscard]] int node_level(NodeId node) const;
    [[nodiscard]] const std::vector<NodeId>& node_neighbors(NodeId node, int level) const;
    [[nodiscard]] NodeId get_node_id(VectorId id) const;
    [[nodiscard]] bool empty() const noexcept { return m_nodes.empty(); }

    [[nodiscard]] size_t raw_vector_bytes() const noexcept {
        return m_codes.capacity() * sizeof(uint8_t);
    }

    [[nodiscard]] size_t total_bytes() const noexcept;

    void reserve(size_t capacity);
    void clear() noexcept;

    void save(const std::filesystem::path& path) const;
    static HnswIndexSQ8 load(const std::filesystem::path& path, SimdLevel simd = SimdLevel::Auto);

    friend class IndexSerializer;

private:
    [[nodiscard]] int generate_random_level();

    [[nodiscard]] NodeId greedy_search_layer(
        const float* query,
        NodeId enter_point,
        int layer
    ) const;

    [[nodiscard]] std::vector<Candidate> search_layer(
        const float* query,
        const std::vector<NodeId>& enter_points,
        size_t ef,
        int layer
    ) const;

    [[nodiscard]] std::vector<NodeId> select_neighbors_heuristic(
        NodeId base_node_id,
        std::vector<Candidate>& candidates,
        size_t m_max
    ) const;

    void prune_neighbors_heuristic(
        NodeId node_id,
        size_t m_max,
        int layer
    );

    size_t m_dimension{0};
    size_t m_code_stride{0};
    MetricType m_metric{MetricType::L2};
    SimdLevel m_simd{SimdLevel::Auto};
    SimdLevel m_effective_simd{SimdLevel::Scalar};
    AsymmetricDistanceKernel m_asym_kernel{nullptr};
    SymmetricDistanceKernel m_sym_kernel{nullptr};

    HnswConfig m_config{};
    double m_level_multiplier{0.0};
    std::mt19937_64 m_rng{};

    NodeId m_enter_point{0};
    int m_enter_point_level{-1};

    std::vector<uint8_t, AlignedAllocator<uint8_t, 64>> m_codes;
    std::vector<float> m_scales;
    std::vector<float> m_offsets;
    std::vector<Node> m_nodes;
    std::unordered_map<VectorId, NodeId> m_id_to_node;
};

} // namespace hnsw
