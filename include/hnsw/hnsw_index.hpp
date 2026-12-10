#pragma once

#include "common.hpp"
#include "distance.hpp"

#include <vector>
#include <unordered_map>
#include <span>
#include <random>
#include <memory>
#include <utility>
#include <filesystem>

namespace hnsw {

class IndexSerializer;

using NodeId = uint32_t;

struct HnswConfig {
    size_t m{16};                        // Max outgoing edges per node for upper layers (M >= 2)
    size_t max_m0{32};                   // Max outgoing edges per node for layer 0 (default 2 * M)
    size_t ef_construction{100};         // Candidate beam size during index construction
    size_t ef_search{64};                // Candidate beam size during query execution
    float alpha{1.0f};                   // Diversity pruning slack (HNSW-R alpha-slack, >= 1.0f)
    bool keep_pruned_connections{true};  // Backfill pruned candidates if degree < target M
    uint64_t random_seed{42};            // Seed for exponential level RNG
};

struct Candidate {
    Distance dist{0.0f};
    NodeId id{0};
    VectorId external_id{0};

    constexpr std::partial_ordering operator<=>(const Candidate& other) const noexcept {
        if (auto cmp = dist <=> other.dist; cmp != 0) {
            return cmp;
        }
        if (external_id < other.external_id) return std::partial_ordering::less;
        if (external_id > other.external_id) return std::partial_ordering::greater;
        return id <=> other.id;
    }

    constexpr bool operator==(const Candidate& other) const noexcept {
        return dist == other.dist && id == other.id && external_id == other.external_id;
    }
};

struct Node {
    VectorId id{0};
    int level{0};
    // neighbors[lc] is the list of neighbor NodeIds at layer lc (0 <= lc <= level)
    std::vector<std::vector<NodeId>> neighbors;
};

class HnswIndex {
public:
    static constexpr int MAX_LEVEL = 32;

    explicit HnswIndex(
        size_t dimension,
        MetricType metric = MetricType::L2,
        const HnswConfig& config = {},
        SimdLevel simd = SimdLevel::Auto
    );

    ~HnswIndex() = default;

    HnswIndex(const HnswIndex&) = default;
    HnswIndex& operator=(const HnswIndex&) = default;
    HnswIndex(HnswIndex&&) noexcept = default;
    HnswIndex& operator=(HnswIndex&&) noexcept = default;

    // Adds a single vector with associated external VectorId.
    void add(VectorId id, std::span<const float> vector);

    // Adds a batch of vectors. flat_vectors size must be ids.size() * dimension.
    void add_batch(std::span<const VectorId> ids, std::span<const float> flat_vectors);

    // Multi-threaded batch insert (num_threads == 0 uses all hardware threads). All inputs are
    // validated before the index is modified. Graph topology depends on thread timing, so results
    // are not bit-for-bit reproducible across runs; use add_batch() when determinism is required.
    void add_batch_parallel(std::span<const VectorId> ids, std::span<const float> flat_vectors, size_t num_threads = 0);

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

    // Retrieves vector view by external VectorId.
    [[nodiscard]] std::span<const float> get_vector(VectorId id) const;

    // Retrieves vector view by internal NodeId.
    [[nodiscard]] std::span<const float> get_vector_by_node(NodeId node) const;

    // Checks if external VectorId is indexed.
    [[nodiscard]] bool contains(VectorId id) const noexcept;

    // Graph inspection & accessors
    [[nodiscard]] size_t size() const noexcept { return m_nodes.size(); }
    [[nodiscard]] size_t dimension() const noexcept { return m_dimension; }
    [[nodiscard]] size_t stride() const noexcept { return m_stride; }
    [[nodiscard]] MetricType metric_type() const noexcept { return m_metric; }
    [[nodiscard]] SimdLevel simd_level() const noexcept { return m_simd; }
    [[nodiscard]] const HnswConfig& config() const noexcept { return m_config; }
    [[nodiscard]] int max_level() const noexcept { return m_max_level; }
    [[nodiscard]] NodeId entry_point() const noexcept { return m_enter_point; }
    [[nodiscard]] int node_level(NodeId node) const;
    [[nodiscard]] const std::vector<NodeId>& node_neighbors(NodeId node, int level) const;

    void reserve(size_t capacity);
    void clear() noexcept;

    void save(const std::filesystem::path& path) const;
    static HnswIndex load(const std::filesystem::path& path, SimdLevel simd = SimdLevel::Auto);

    friend class IndexSerializer;

    // Algorithmic components exposed for explicit testing and validation:
    [[nodiscard]] int generate_random_level();

    [[nodiscard]] std::vector<NodeId> select_neighbors_heuristic(
        NodeId base_node,
        std::vector<Candidate>& candidates,
        size_t m_max,
        float alpha,
        bool keep_pruned
    ) const;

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

private:
    [[nodiscard]] const float* get_vector_ptr(NodeId node) const noexcept {
        return &m_storage[static_cast<size_t>(node) * m_stride];
    }

    [[nodiscard]] Distance compute_node_distance(const float* query, NodeId node) const noexcept {
        return m_kernel(query, get_vector_ptr(node), m_dimension);
    }

    [[nodiscard]] Distance compute_node_distance(NodeId a, NodeId b) const noexcept {
        return m_kernel(get_vector_ptr(a), get_vector_ptr(b), m_dimension);
    }

    void prune_neighbors(NodeId node, int layer, size_t m_limit);

    // Links an already-stored node (vector + Node record present) into the graph.
    void link_node(NodeId new_node_id);

    struct BuildLocks;
    BuildLocks* m_locks{nullptr};  // Non-null only during add_batch_parallel()

    size_t m_dimension{0};
    size_t m_stride{0};
    MetricType m_metric{MetricType::L2};
    SimdLevel m_simd{SimdLevel::Auto};
    DistanceKernel m_kernel{nullptr};
    Batch4DistanceKernel m_batch4_kernel{nullptr};
    HnswConfig m_config{};
    double m_level_multiplier{1.0};

    int m_max_level{-1};
    NodeId m_enter_point{0};

    std::mt19937_64 m_rng;
    std::vector<float, AlignedAllocator<float, 64>> m_storage;
    std::vector<Node> m_nodes;
    std::unordered_map<VectorId, NodeId> m_id_to_node;
};

} // namespace hnsw
