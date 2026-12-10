#include "hnsw/hnsw_index_sq8.hpp"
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

HnswIndexSQ8::HnswIndexSQ8(
    size_t dimension,
    MetricType metric,
    const HnswConfig& config,
    SimdLevel simd
)
    : m_dimension(dimension)
    , m_code_stride(compute_padded_code_dimension(dimension))
    , m_metric(metric)
    , m_simd(simd)
    , m_effective_simd(simd == SimdLevel::Auto ? detect_supported_simd() : simd)
    , m_asym_kernel(resolve_asymmetric_distance_kernel(metric, simd))
    , m_sym_kernel(resolve_symmetric_distance_kernel(metric, simd))
    , m_config(config)
    , m_rng(config.random_seed)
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

    m_level_multiplier = 1.0 / std::log(static_cast<double>(m_config.m));
}

int HnswIndexSQ8::generate_random_level() {
    std::uniform_real_distribution<double> dist(0.0, 1.0);
    double r = dist(m_rng);
    while (r <= 0.0) {
        r = dist(m_rng);
    }
    const double level = -std::log(r) * m_level_multiplier;
    const int int_level = static_cast<int>(std::floor(level));
    return std::clamp(int_level, 0, MAX_LEVEL);
}

NodeId HnswIndexSQ8::greedy_search_layer(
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
    Distance curr_dist = m_asym_kernel(
        query,
        &m_codes[static_cast<size_t>(curr) * m_code_stride],
        m_scales[curr],
        m_offsets[curr],
        m_dimension
    );

    bool changed = true;
    while (changed) {
        changed = false;
        const auto& neighbors = m_nodes[curr].neighbors[static_cast<size_t>(layer)];
        NodeId best_nbr = curr;
        Distance best_dist = curr_dist;
        VectorId best_vec_id = m_nodes[curr].id;

        for (NodeId neighbor : neighbors) {
            prefetch_quantized_vector(&m_codes[static_cast<size_t>(neighbor) * m_code_stride], m_code_stride);
            const Distance d = m_asym_kernel(
                query,
                &m_codes[static_cast<size_t>(neighbor) * m_code_stride],
                m_scales[neighbor],
                m_offsets[neighbor],
                m_dimension
            );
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

std::vector<Candidate> HnswIndexSQ8::search_layer(
    const float* query,
    const std::vector<NodeId>& enter_points,
    size_t ef,
    int layer
) const {
    if (!query) {
        throw std::invalid_argument("Query pointer cannot be null");
    }
    if (ef == 0) {
        throw std::invalid_argument("ef parameter must be strictly positive");
    }

    std::priority_queue<Candidate, std::vector<Candidate>, MinCandidateCmp> candidates;
    std::priority_queue<Candidate, std::vector<Candidate>, MaxCandidateCmp> nearest;
    auto& visited = thread_visited_list();
    visited.reset(m_nodes.size());

    for (NodeId ep : enter_points) {
        if (static_cast<size_t>(ep) >= m_nodes.size()) {
            throw std::out_of_range("Enter point NodeId out of range");
        }
        if (visited.test(ep)) {
            continue;
        }
        visited.set(ep);

        const Distance ep_dist = m_asym_kernel(
            query,
            &m_codes[static_cast<size_t>(ep) * m_code_stride],
            m_scales[ep],
            m_offsets[ep],
            m_dimension
        );
        const Candidate ep_cand{ep_dist, ep, m_nodes[ep].id};
        candidates.push(ep_cand);

        if (nearest.size() < ef) {
            nearest.push(ep_cand);
        } else if (ep_cand < nearest.top()) {
            nearest.pop();
            nearest.push(ep_cand);
        }
    }

    while (!candidates.empty()) {
        const Candidate curr = candidates.top();
        candidates.pop();

        const Candidate furthest = nearest.top();
        if (furthest < curr) {
            break;
        }

        const auto& neighbors = m_nodes[curr.id].neighbors[static_cast<size_t>(layer)];
        for (NodeId neighbor : neighbors) {
            if (!visited.test(neighbor)) {
                visited.set(neighbor);
                prefetch_quantized_vector(&m_codes[static_cast<size_t>(neighbor) * m_code_stride], m_code_stride);

                const Distance d = m_asym_kernel(
                    query,
                    &m_codes[static_cast<size_t>(neighbor) * m_code_stride],
                    m_scales[neighbor],
                    m_offsets[neighbor],
                    m_dimension
                );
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

    std::vector<Candidate> result(nearest.size());
    for (size_t i = result.size(); i > 0; --i) {
        result[i - 1] = nearest.top();
        nearest.pop();
    }
    return result;
}

std::vector<NodeId> HnswIndexSQ8::select_neighbors_heuristic(
    NodeId base_node_id,
    std::vector<Candidate>& candidates,
    size_t m_max
) const {
    if (static_cast<size_t>(base_node_id) >= m_nodes.size()) {
        throw std::out_of_range("Base NodeId out of range");
    }

    std::sort(candidates.begin(), candidates.end(), [](const Candidate& a, const Candidate& b) {
        if (a.dist != b.dist) return a.dist < b.dist;
        if (a.external_id != b.external_id) return a.external_id < b.external_id;
        return a.id < b.id;
    });

    std::vector<NodeId> selected;
    selected.reserve(m_max);

    std::vector<NodeId> discarded;
    if (m_config.keep_pruned_connections) {
        discarded.reserve(candidates.size());
    }

    for (const auto& cand : candidates) {
        if (cand.id == base_node_id) {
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
            const Distance dist_cand_existing = m_sym_kernel(
                &m_codes[static_cast<size_t>(cand.id) * m_code_stride], m_scales[cand.id], m_offsets[cand.id],
                &m_codes[static_cast<size_t>(existing) * m_code_stride], m_scales[existing], m_offsets[existing],
                m_dimension
            );

            const Distance threshold = (dist_cand_existing >= 0.0f)
                ? (m_config.alpha * dist_cand_existing)
                : (dist_cand_existing / m_config.alpha);
            if (cand.dist >= threshold) {
                is_diverse = false;
                break;
            }
        }

        if (is_diverse) {
            selected.push_back(cand.id);
        } else if (m_config.keep_pruned_connections) {
            discarded.push_back(cand.id);
        }
    }

    if (m_config.keep_pruned_connections && selected.size() < m_max) {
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

void HnswIndexSQ8::prune_neighbors_heuristic(NodeId node_id, size_t m_max, int layer) {
    auto& neighbors = m_nodes[node_id].neighbors[static_cast<size_t>(layer)];
    if (neighbors.size() <= m_max) {
        return;
    }

    std::vector<Candidate> cand_list;
    cand_list.reserve(neighbors.size());
    for (NodeId nbr : neighbors) {
        const Distance d = m_sym_kernel(
            &m_codes[static_cast<size_t>(node_id) * m_code_stride], m_scales[node_id], m_offsets[node_id],
            &m_codes[static_cast<size_t>(nbr) * m_code_stride], m_scales[nbr], m_offsets[nbr],
            m_dimension
        );
        cand_list.push_back({
            .dist = d,
            .id = nbr,
            .external_id = m_nodes[nbr].id
        });
    }

    neighbors = select_neighbors_heuristic(node_id, cand_list, m_max);
}

void HnswIndexSQ8::add(VectorId id, std::span<const float> vector) {
    if (vector.size() != m_dimension) {
        throw std::invalid_argument("Vector dimension does not match index dimension");
    }
    if (vector.data() == nullptr) {
        throw std::invalid_argument("Vector data pointer must not be null");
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

    const size_t offset = static_cast<size_t>(new_node_id) * m_code_stride;
    m_codes.resize(offset + m_code_stride, 0);

    float scale = 0.0f;
    float v_offset = 0.0f;
    if (m_effective_simd == SimdLevel::AVX2 || m_effective_simd == SimdLevel::AVX512) {
        quantize_vector_avx2(vector.data(), &m_codes[offset], m_dimension, scale, v_offset);
    } else {
        quantize_vector_scalar(vector.data(), &m_codes[offset], m_dimension, scale, v_offset);
    }

    try {
        m_scales.push_back(scale);
        m_offsets.push_back(v_offset);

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
        m_codes.resize(offset);
        if (m_scales.size() > new_node_id) m_scales.pop_back();
        if (m_offsets.size() > new_node_id) m_offsets.pop_back();
        if (m_nodes.size() > new_node_id) m_nodes.pop_back();
        m_id_to_node.erase(id);
        throw;
    }

    if (new_node_id == 0) {
        m_enter_point = 0;
        m_enter_point_level = insert_level;
        return;
    }

    NodeId curr_ep = m_enter_point;
    // Greedy search upper layers
    for (int lc = m_enter_point_level; lc > insert_level; --lc) {
        curr_ep = greedy_search_layer(vector.data(), curr_ep, lc);
    }

    // Connect layers from min(insert_level, m_enter_point_level) down to 0
    std::vector<NodeId> enter_points = {curr_ep};
    for (int lc = std::min(insert_level, m_enter_point_level); lc >= 0; --lc) {
        auto candidates = search_layer(vector.data(), enter_points, m_config.ef_construction, lc);
        const size_t m_max = (lc == 0) ? m_config.max_m0 : m_config.m;
        auto neighbors = select_neighbors_heuristic(new_node_id, candidates, m_max);

        m_nodes[new_node_id].neighbors[static_cast<size_t>(lc)] = neighbors;

        // Add back-edges
        for (NodeId nbr : neighbors) {
            auto& nbr_neighbors = m_nodes[nbr].neighbors[static_cast<size_t>(lc)];
            if (std::find(nbr_neighbors.begin(), nbr_neighbors.end(), new_node_id) == nbr_neighbors.end()) {
                nbr_neighbors.push_back(new_node_id);
                if (nbr_neighbors.size() > m_max) {
                    prune_neighbors_heuristic(nbr, m_max, lc);
                }
            }
        }

        enter_points.clear();
        enter_points.reserve(candidates.size());
        for (const auto& c : candidates) {
            enter_points.push_back(c.id);
        }
    }

    if (insert_level > m_enter_point_level) {
        m_enter_point = new_node_id;
        m_enter_point_level = insert_level;
    }
}

void HnswIndexSQ8::add_batch(std::span<const VectorId> ids, std::span<const float> flat_vectors) {
    if (flat_vectors.size() != ids.size() * m_dimension) {
        throw std::invalid_argument("Flat vectors size does not match ids.size() * dimension");
    }
    if (!ids.empty() && (ids.data() == nullptr || flat_vectors.data() == nullptr)) {
        throw std::invalid_argument("Ids or flat vectors data pointer must not be null");
    }
    reserve(m_nodes.size() + ids.size());
    for (size_t i = 0; i < ids.size(); ++i) {
        add(ids[i], flat_vectors.subspan(i * m_dimension, m_dimension));
    }
}

std::vector<SearchResult> HnswIndexSQ8::search(std::span<const float> query, size_t k) const {
    return search(query, k, m_config.ef_search);
}

std::vector<SearchResult> HnswIndexSQ8::search(
    std::span<const float> query,
    size_t k,
    size_t ef_search
) const {
    if (query.size() != m_dimension) {
        throw std::invalid_argument("Query vector dimension does not match index dimension");
    }
    if (query.data() == nullptr) {
        throw std::invalid_argument("Query vector data pointer must not be null");
    }
    for (float val : query) {
        if (std::isnan(val) || std::isinf(val)) {
            throw std::invalid_argument("Query vector contains NaN or Infinity values");
        }
    }
    if (ef_search == 0) {
        throw std::invalid_argument("ef_search must be strictly positive");
    }
    if (k == 0 || m_nodes.empty()) {
        return {};
    }

    const size_t effective_ef = std::max(ef_search, k);
    NodeId curr_ep = m_enter_point;

    // Greedy routing down to layer 1
    for (int lc = m_enter_point_level; lc > 0; --lc) {
        curr_ep = greedy_search_layer(query.data(), curr_ep, lc);
    }

    // Beam search on layer 0
    auto candidates = search_layer(query.data(), {curr_ep}, effective_ef, 0);

    const size_t result_count = std::min(k, candidates.size());
    std::vector<SearchResult> results;
    results.reserve(result_count);
    for (size_t i = 0; i < result_count; ++i) {
        results.push_back({candidates[i].external_id, candidates[i].dist});
    }

    std::sort(results.begin(), results.end());
    return results;
}

std::vector<std::vector<SearchResult>> HnswIndexSQ8::search_batch(
    std::span<const float> queries,
    size_t num_queries,
    size_t k
) const {
    return search_batch(queries, num_queries, k, m_config.ef_search);
}

std::vector<std::vector<SearchResult>> HnswIndexSQ8::search_batch(
    std::span<const float> queries,
    size_t num_queries,
    size_t k,
    size_t ef_search
) const {
    if (queries.size() != num_queries * m_dimension) {
        throw std::invalid_argument("Queries buffer size does not match num_queries * dimension");
    }
    if (num_queries > 0 && queries.data() == nullptr) {
        throw std::invalid_argument("Queries data pointer must not be null");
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

std::vector<float> HnswIndexSQ8::reconstruct(VectorId id) const {
    const auto it = m_id_to_node.find(id);
    if (it == m_id_to_node.end()) {
        throw std::out_of_range("VectorId does not exist in index");
    }
    const NodeId node_id = it->second;
    const uint8_t* code = &m_codes[static_cast<size_t>(node_id) * m_code_stride];
    std::vector<float> out(m_dimension);
    if (m_effective_simd == SimdLevel::AVX2 || m_effective_simd == SimdLevel::AVX512) {
        dequantize_vector_avx2(code, m_scales[node_id], m_offsets[node_id], m_dimension, out.data());
    } else {
        dequantize_vector_scalar(code, m_scales[node_id], m_offsets[node_id], m_dimension, out.data());
    }
    return out;
}

void HnswIndexSQ8::reconstruct(VectorId id, std::span<float> out) const {
    if (out.size() < m_dimension) {
        throw std::invalid_argument("Destination buffer is smaller than vector dimension");
    }
    if (out.data() == nullptr) {
        throw std::invalid_argument("Destination buffer pointer must not be null");
    }
    const auto it = m_id_to_node.find(id);
    if (it == m_id_to_node.end()) {
        throw std::out_of_range("VectorId does not exist in index");
    }
    const NodeId node_id = it->second;
    const uint8_t* code = &m_codes[static_cast<size_t>(node_id) * m_code_stride];
    if (m_effective_simd == SimdLevel::AVX2 || m_effective_simd == SimdLevel::AVX512) {
        dequantize_vector_avx2(code, m_scales[node_id], m_offsets[node_id], m_dimension, out.data());
    } else {
        dequantize_vector_scalar(code, m_scales[node_id], m_offsets[node_id], m_dimension, out.data());
    }
}

QuantizedVectorView HnswIndexSQ8::get_quantized_vector(VectorId id) const {
    const auto it = m_id_to_node.find(id);
    if (it == m_id_to_node.end()) {
        throw std::out_of_range("VectorId does not exist in index");
    }
    return get_quantized_node_vector(it->second);
}

QuantizedVectorView HnswIndexSQ8::get_quantized_node_vector(NodeId node_id) const {
    if (static_cast<size_t>(node_id) >= m_nodes.size()) {
        throw std::out_of_range("NodeId out of range");
    }
    return {
        std::span<const uint8_t>(&m_codes[static_cast<size_t>(node_id) * m_code_stride], m_dimension),
        m_scales[node_id],
        m_offsets[node_id]
    };
}

bool HnswIndexSQ8::contains(VectorId id) const noexcept {
    return m_id_to_node.contains(id);
}

int HnswIndexSQ8::node_level(NodeId node) const {
    if (static_cast<size_t>(node) >= m_nodes.size()) {
        throw std::out_of_range("NodeId out of range");
    }
    return m_nodes[node].level;
}

const std::vector<NodeId>& HnswIndexSQ8::node_neighbors(NodeId node, int level) const {
    if (static_cast<size_t>(node) >= m_nodes.size()) {
        throw std::out_of_range("NodeId out of range");
    }
    if (level < 0 || static_cast<size_t>(level) > static_cast<size_t>(m_nodes[node].level)) {
        throw std::out_of_range("Layer level out of range for node");
    }
    return m_nodes[node].neighbors[static_cast<size_t>(level)];
}

NodeId HnswIndexSQ8::get_node_id(VectorId id) const {
    const auto it = m_id_to_node.find(id);
    if (it == m_id_to_node.end()) {
        throw std::out_of_range("VectorId does not exist in index");
    }
    return it->second;
}

size_t HnswIndexSQ8::total_bytes() const noexcept {
    size_t graph_bytes = m_nodes.capacity() * sizeof(Node);
    for (const auto& n : m_nodes) {
        graph_bytes += n.neighbors.capacity() * sizeof(std::vector<NodeId>);
        for (const auto& nbrs : n.neighbors) {
            graph_bytes += nbrs.capacity() * sizeof(NodeId);
        }
    }
    return (m_codes.capacity() * sizeof(uint8_t))
         + (m_scales.capacity() * sizeof(float))
         + (m_offsets.capacity() * sizeof(float))
         + graph_bytes
         + (m_id_to_node.size() * (sizeof(VectorId) + sizeof(NodeId) + sizeof(void*)));
}

void HnswIndexSQ8::reserve(size_t capacity) {
    m_codes.reserve(capacity * m_code_stride);
    m_scales.reserve(capacity);
    m_offsets.reserve(capacity);
    m_nodes.reserve(capacity);
    m_id_to_node.reserve(capacity);
}

void HnswIndexSQ8::clear() noexcept {
    m_codes.clear();
    m_scales.clear();
    m_offsets.clear();
    m_nodes.clear();
    m_id_to_node.clear();
    m_enter_point = 0;
    m_enter_point_level = -1;
}

void HnswIndexSQ8::save(const std::filesystem::path& path) const {
    save_index(*this, path);
}

HnswIndexSQ8 HnswIndexSQ8::load(const std::filesystem::path& path, SimdLevel simd) {
    return load_hnsw_index_sq8(path, simd);
}

} // namespace hnsw
