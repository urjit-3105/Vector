#include "hnsw/hnsw_index.hpp"
#include "hnsw/serialization.hpp"

#include <cmath>
#include <algorithm>
#include <queue>
#include <cstring>
#include <stdexcept>

namespace hnsw {

namespace {

struct MinCandidateCmp {
    bool operator()(const Candidate& a, const Candidate& b) const noexcept {
        // Smaller distance has higher priority in min-heap
        if (a.dist != b.dist) {
            return a.dist > b.dist;
        }
        if (a.external_id != b.external_id) {
            return a.external_id > b.external_id;
        }
        return a.id > b.id;
    }
};

struct MaxCandidateCmp {
    bool operator()(const Candidate& a, const Candidate& b) const noexcept {
        // Larger distance has higher priority in max-heap
        if (a.dist != b.dist) {
            return a.dist < b.dist;
        }
        if (a.external_id != b.external_id) {
            return a.external_id < b.external_id;
        }
        return a.id < b.id;
    }
};

} // namespace

HnswIndex::HnswIndex(
    size_t dimension,
    MetricType metric,
    const HnswConfig& config,
    SimdLevel simd
)
    : m_dimension(dimension),
      m_stride(compute_padded_dimension(dimension)),
      m_metric(metric),
      m_simd(simd),
      m_kernel(resolve_distance_kernel(metric, simd)),
      m_batch4_kernel(resolve_batch4_distance_kernel(metric, simd)),
      m_config(config),
      m_rng(config.random_seed)
{
    if (m_dimension == 0) {
        throw std::invalid_argument("Vector dimension must be strictly positive");
    }
    if (m_config.m < 2) {
        throw std::invalid_argument("HNSW M parameter must be at least 2");
    }
    if (m_config.max_m0 == 0) {
        m_config.max_m0 = 2 * m_config.m;
    }
    if (m_config.max_m0 < m_config.m) {
        throw std::invalid_argument("HNSW max_m0 must be greater than or equal to M");
    }
    if (m_config.ef_construction == 0) {
        throw std::invalid_argument("HNSW ef_construction must be strictly positive");
    }
    if (m_config.ef_search == 0) {
        throw std::invalid_argument("HNSW ef_search must be strictly positive");
    }
    if (std::isnan(m_config.alpha) || m_config.alpha < 1.0f) {
        throw std::invalid_argument("HNSW-R alpha-slack parameter must be >= 1.0");
    }

    // Exponential distribution multiplier: m_L = 1.0 / ln(M)
    m_level_multiplier = 1.0 / std::log(static_cast<double>(m_config.m));
}

int HnswIndex::generate_random_level() {
    // Exponential level decay distribution: level = floor(-ln(uniform(0, 1)) * m_L)
    // Clamped to MAX_LEVEL = 32 to guarantee mathematical bounding and prevent memory explosion
    std::uniform_real_distribution<double> dist(0.0, 1.0);
    double r = dist(m_rng);
    while (r <= 0.0) {
        r = dist(m_rng);
    }
    const double level = -std::log(r) * m_level_multiplier;
    const int int_level = static_cast<int>(std::floor(level));
    return std::clamp(int_level, 0, MAX_LEVEL);
}

NodeId HnswIndex::greedy_search_layer(
    const float* query,
    NodeId enter_point,
    int layer
) const {
    if (!query) {
        throw std::invalid_argument("Query pointer cannot be null");
    }
    if (static_cast<size_t>(enter_point) >= m_nodes.size()) {
        throw std::out_of_range("Enter point NodeId out of range");
    }
    if (layer < 0 || static_cast<size_t>(layer) > static_cast<size_t>(m_nodes[enter_point].level)) {
        throw std::out_of_range("Layer level out of range for enter point node");
    }

    NodeId curr = enter_point;
    Distance curr_dist = compute_node_distance(query, curr);

    bool changed = true;
    while (changed) {
        changed = false;
        const auto& neighbors = m_nodes[curr].neighbors[static_cast<size_t>(layer)];
        NodeId best_nbr = curr;
        Distance best_dist = curr_dist;
        VectorId best_vec_id = m_nodes[curr].id;

        for (NodeId neighbor : neighbors) {
            prefetch_vector(get_vector_ptr(neighbor), m_dimension);
            const Distance d = compute_node_distance(query, neighbor);
            const VectorId neighbor_vec_id = m_nodes[neighbor].id;
            if (d < best_dist || (d == best_dist && neighbor_vec_id < best_vec_id)) {
                best_dist = d;
                best_nbr = neighbor;
                best_vec_id = neighbor_vec_id;
                changed = true;
            }
        }
        if (changed) {
            curr = best_nbr;
            curr_dist = best_dist;
        }
    }
    return curr;
}

std::vector<Candidate> HnswIndex::search_layer(
    const float* query,
    NodeId enter_point,
    size_t ef,
    int layer
) const {
    if (!query) {
        throw std::invalid_argument("Query pointer cannot be null");
    }
    if (static_cast<size_t>(enter_point) >= m_nodes.size()) {
        throw std::out_of_range("Enter point NodeId out of range");
    }
    if (ef == 0) {
        throw std::invalid_argument("ef parameter must be strictly positive");
    }
    if (layer < 0 || static_cast<size_t>(layer) > static_cast<size_t>(m_nodes[enter_point].level)) {
        throw std::out_of_range("Layer level out of range for enter point node");
    }

    std::priority_queue<Candidate, std::vector<Candidate>, MinCandidateCmp> candidates;
    std::priority_queue<Candidate, std::vector<Candidate>, MaxCandidateCmp> nearest;

    std::vector<bool> visited(m_nodes.size(), false);

    const Distance ep_dist = compute_node_distance(query, enter_point);
    const Candidate ep_cand{ep_dist, enter_point, m_nodes[enter_point].id};
    candidates.push(ep_cand);
    nearest.push(ep_cand);
    visited[enter_point] = true;

    while (!candidates.empty()) {
        const Candidate curr = candidates.top();
        candidates.pop();

        const Candidate furthest = nearest.top();
        // If the closest candidate in C is further than the furthest element in W, search has converged.
        if (furthest < curr) {
            break;
        }

        const auto& neighbors = m_nodes[curr.id].neighbors[static_cast<size_t>(layer)];
        for (NodeId neighbor : neighbors) {
            if (!visited[neighbor]) {
                visited[neighbor] = true;
                prefetch_vector(get_vector_ptr(neighbor), m_dimension);

                const Distance d = compute_node_distance(query, neighbor);
                const Candidate cand{d, neighbor, m_nodes[neighbor].id};

                if (cand < nearest.top() || nearest.size() < ef) {
                    candidates.push(cand);
                    nearest.push(cand);

                    if (nearest.size() > ef) {
                        nearest.pop();
                    }
                }
            }
        }
    }

    // Drain nearest max-heap into a vector sorted in ascending order of distance
    std::vector<Candidate> result(nearest.size());
    for (size_t i = result.size(); i > 0; --i) {
        result[i - 1] = nearest.top();
        nearest.pop();
    }
    return result;
}

std::vector<NodeId> HnswIndex::select_neighbors_heuristic(
    NodeId base_node,
    std::vector<Candidate>& candidates,
    size_t m_max,
    float alpha,
    bool keep_pruned
) const {
    if (static_cast<size_t>(base_node) >= m_nodes.size()) {
        throw std::out_of_range("Base NodeId out of range");
    }
    if (std::isnan(alpha) || alpha < 1.0f) {
        throw std::invalid_argument("Alpha-slack parameter must be a valid number >= 1.0");
    }
    for (const auto& cand : candidates) {
        if (static_cast<size_t>(cand.id) >= m_nodes.size()) {
            throw std::out_of_range("Candidate NodeId out of range");
        }
    }

    for (auto& cand : candidates) {
        if (cand.external_id == 0 && cand.id < m_nodes.size()) {
            cand.external_id = m_nodes[cand.id].id;
        }
    }

    // Sort candidate set in ascending order of distance to base_node, then by external VectorId
    std::sort(candidates.begin(), candidates.end(), [](const Candidate& a, const Candidate& b) {
        if (a.dist != b.dist) return a.dist < b.dist;
        if (a.external_id != b.external_id) return a.external_id < b.external_id;
        return a.id < b.id;
    });

    std::vector<NodeId> selected;
    selected.reserve(m_max);

    std::vector<NodeId> discarded;
    if (keep_pruned) {
        discarded.reserve(candidates.size());
    }

    for (const auto& cand : candidates) {
        if (cand.id == base_node) {
            continue;
        }
        if (selected.size() >= m_max) {
            break;
        }

        bool is_diverse = true;
        for (NodeId existing : selected) {
            if (existing == cand.id) {
                is_diverse = false;
                break;
            }
            const Distance dist_cand_existing = compute_node_distance(cand.id, existing);
            // Heuristic Diversity Condition with Alpha-Slack:
            // Reject candidate if an already-selected neighbor is closer to it than the base node:
            // D(cand, base) >= alpha * D(cand, existing)
            // For negative distances (e.g. DotProduct metric where D = -dot), dividing by alpha
            // ensures the rejection threshold increases, correctly preserving slack.
            const Distance threshold = (dist_cand_existing >= 0.0f)
                ? (alpha * dist_cand_existing)
                : (dist_cand_existing / alpha);
            if (cand.dist >= threshold) {
                is_diverse = false;
                break;
            }
        }

        if (is_diverse) {
            selected.push_back(cand.id);
        } else if (keep_pruned) {
            discarded.push_back(cand.id);
        }
    }

    // If diversity pruning was aggressive, backfill from discarded candidates up to m_max
    if (keep_pruned && selected.size() < m_max) {
        for (NodeId disc : discarded) {
            if (selected.size() >= m_max) {
                break;
            }
            if (std::find(selected.begin(), selected.end(), disc) == selected.end()) {
                selected.push_back(disc);
            }
        }
    }

    return selected;
}

void HnswIndex::prune_neighbors(NodeId node, int layer, size_t m_limit) {
    auto& neighbors = m_nodes[node].neighbors[static_cast<size_t>(layer)];
    if (neighbors.size() <= m_limit) {
        return;
    }

    std::vector<Candidate> cand_list;
    cand_list.reserve(neighbors.size());
    for (NodeId nbr : neighbors) {
        cand_list.push_back({
            .dist = compute_node_distance(node, nbr),
            .id = nbr,
            .external_id = m_nodes[nbr].id
        });
    }

    neighbors = select_neighbors_heuristic(
        node,
        cand_list,
        m_limit,
        m_config.alpha,
        m_config.keep_pruned_connections
    );
}

void HnswIndex::add(VectorId id, std::span<const float> vector) {
    if (vector.size() != m_dimension) {
        throw std::invalid_argument("Vector dimension does not match index dimension");
    }
    for (float val : vector) {
        if (std::isnan(val) || std::isinf(val)) {
            throw std::invalid_argument("Vector contains NaN or Infinity values");
        }
    }
    if (m_id_to_node.contains(id)) {
        throw std::invalid_argument("VectorId already exists in index");
    }

    const auto new_node_id = static_cast<NodeId>(m_nodes.size());
    const int insert_level = generate_random_level();

    // Append vector to aligned storage buffer with 64-byte padding
    const size_t storage_offset = static_cast<size_t>(new_node_id) * m_stride;
    m_storage.resize(storage_offset + m_stride, 0.0f);
    std::memcpy(&m_storage[storage_offset], vector.data(), m_dimension * sizeof(float));

    try {
        Node new_node;
        new_node.id = id;
        new_node.level = insert_level;
        new_node.neighbors.resize(static_cast<size_t>(insert_level + 1));
        new_node.neighbors[0].reserve(m_config.max_m0 + 1);
        for (size_t l = 1; l <= static_cast<size_t>(insert_level); ++l) {
            new_node.neighbors[l].reserve(m_config.m + 1);
        }
        m_nodes.push_back(std::move(new_node));
        m_id_to_node.emplace(id, new_node_id);
    } catch (...) {
        m_storage.resize(storage_offset);
        if (m_nodes.size() > new_node_id) {
            m_nodes.pop_back();
        }
        m_id_to_node.erase(id);
        throw;
    }

    // First vector inserted into graph becomes the initial entry point
    if (new_node_id == 0) {
        m_enter_point = 0;
        m_max_level = insert_level;
        return;
    }

    const float* query_ptr = &m_storage[storage_offset];
    NodeId curr_ep = m_enter_point;

    // Upper layer greedy routing: from max_level down to insert_level + 1
    for (int lc = m_max_level; lc > insert_level; --lc) {
        curr_ep = greedy_search_layer(query_ptr, curr_ep, lc);
    }

    // Insertion layers: from min(max_level, insert_level) down to layer 0
    for (int lc = std::min(m_max_level, insert_level); lc >= 0; --lc) {
        auto candidates = search_layer(query_ptr, curr_ep, m_config.ef_construction, lc);
        const size_t m_limit = (lc == 0) ? m_config.max_m0 : m_config.m;

        auto selected = select_neighbors_heuristic(
            new_node_id,
            candidates,
            m_limit,
            m_config.alpha,
            m_config.keep_pruned_connections
        );

        m_nodes[new_node_id].neighbors[static_cast<size_t>(lc)] = selected;

        // Bidirectional edge insertion and degree pruning
        for (NodeId nbr : selected) {
            auto& nbr_neighbors = m_nodes[nbr].neighbors[static_cast<size_t>(lc)];
            if (std::find(nbr_neighbors.begin(), nbr_neighbors.end(), new_node_id) == nbr_neighbors.end()) {
                nbr_neighbors.push_back(new_node_id);
                if (nbr_neighbors.size() > m_limit) {
                    prune_neighbors(nbr, lc, m_limit);
                }
            }
        }

        if (!candidates.empty()) {
            curr_ep = candidates[0].id;
        }
    }

    if (insert_level > m_max_level) {
        m_max_level = insert_level;
        m_enter_point = new_node_id;
    }
}

void HnswIndex::add_batch(std::span<const VectorId> ids, std::span<const float> flat_vectors) {
    if (ids.empty()) {
        return;
    }
    if (flat_vectors.size() != ids.size() * m_dimension) {
        throw std::invalid_argument("Batch flat vectors buffer size does not match ids.size() * dimension");
    }

    reserve(m_nodes.size() + ids.size());
    for (size_t i = 0; i < ids.size(); ++i) {
        add(ids[i], flat_vectors.subspan(i * m_dimension, m_dimension));
    }
}

std::vector<SearchResult> HnswIndex::search(std::span<const float> query, size_t k) const {
    return search(query, k, m_config.ef_search);
}

std::vector<SearchResult> HnswIndex::search(std::span<const float> query, size_t k, size_t ef_search) const {
    if (query.size() != m_dimension) {
        throw std::invalid_argument("Query dimension does not match index dimension");
    }
    for (float val : query) {
        if (std::isnan(val) || std::isinf(val)) {
            throw std::invalid_argument("Query vector contains NaN or Infinity values");
        }
    }
    if (ef_search == 0) {
        throw std::invalid_argument("ef_search must be strictly positive");
    }
    if (m_nodes.empty() || k == 0) {
        return {};
    }

    const size_t ef = std::max(k, ef_search);
    NodeId curr_ep = m_enter_point;
    const float* query_ptr = query.data();

    // Upper layer greedy routing: from max_level down to layer 1
    for (int lc = m_max_level; lc >= 1; --lc) {
        curr_ep = greedy_search_layer(query_ptr, curr_ep, lc);
    }

    // Layer 0 beam search with dynamic candidate capacity ef
    auto candidates = search_layer(query_ptr, curr_ep, ef, 0);

    const size_t num_results = std::min(k, candidates.size());
    std::vector<SearchResult> results;
    results.reserve(num_results);

    for (size_t i = 0; i < num_results; ++i) {
        results.push_back({
            .id = m_nodes[candidates[i].id].id,
            .distance = candidates[i].dist
        });
    }

    // Stable sort to ensure deterministic tie-breaking by VectorId on equal distances
    std::stable_sort(results.begin(), results.end());
    return results;
}

std::vector<std::vector<SearchResult>> HnswIndex::search_batch(
    std::span<const float> queries,
    size_t num_queries,
    size_t k
) const {
    return search_batch(queries, num_queries, k, m_config.ef_search);
}

std::vector<std::vector<SearchResult>> HnswIndex::search_batch(
    std::span<const float> queries,
    size_t num_queries,
    size_t k,
    size_t ef_search
) const {
    if (queries.size() != num_queries * m_dimension) {
        throw std::invalid_argument("Queries buffer size does not match num_queries * dimension");
    }
    if (ef_search == 0) {
        throw std::invalid_argument("ef_search must be strictly positive");
    }

    std::vector<std::vector<SearchResult>> batch_results;
    batch_results.reserve(num_queries);

    for (size_t q = 0; q < num_queries; ++q) {
        batch_results.push_back(
            search(queries.subspan(q * m_dimension, m_dimension), k, ef_search)
        );
    }
    return batch_results;
}

std::span<const float> HnswIndex::get_vector(VectorId id) const {
    const auto it = m_id_to_node.find(id);
    if (it == m_id_to_node.end()) {
        throw std::out_of_range("VectorId does not exist in index");
    }
    return get_vector_by_node(it->second);
}

std::span<const float> HnswIndex::get_vector_by_node(NodeId node) const {
    if (static_cast<size_t>(node) >= m_nodes.size()) {
        throw std::out_of_range("NodeId out of range");
    }
    return std::span<const float>(get_vector_ptr(node), m_dimension);
}

bool HnswIndex::contains(VectorId id) const noexcept {
    return m_id_to_node.contains(id);
}

int HnswIndex::node_level(NodeId node) const {
    if (static_cast<size_t>(node) >= m_nodes.size()) {
        throw std::out_of_range("NodeId out of range");
    }
    return m_nodes[node].level;
}

const std::vector<NodeId>& HnswIndex::node_neighbors(NodeId node, int level) const {
    if (static_cast<size_t>(node) >= m_nodes.size()) {
        throw std::out_of_range("NodeId out of range");
    }
    if (level < 0 || static_cast<size_t>(level) > static_cast<size_t>(m_nodes[node].level)) {
        throw std::out_of_range("Layer level out of range for node");
    }
    return m_nodes[node].neighbors[static_cast<size_t>(level)];
}

void HnswIndex::reserve(size_t capacity) {
    m_storage.reserve(capacity * m_stride);
    m_nodes.reserve(capacity);
    m_id_to_node.reserve(capacity);
}

void HnswIndex::clear() noexcept {
    m_storage.clear();
    m_nodes.clear();
    m_id_to_node.clear();
    m_enter_point = 0;
    m_max_level = -1;
}

void HnswIndex::save(const std::filesystem::path& path) const {
    save_index(*this, path);
}

HnswIndex HnswIndex::load(const std::filesystem::path& path, SimdLevel simd) {
    return load_hnsw_index(path, simd);
}

} // namespace hnsw
