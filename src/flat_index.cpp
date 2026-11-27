#include "hnsw/flat_index.hpp"
#include "hnsw/serialization.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace hnsw {

FlatIndex::FlatIndex(size_t dimension, MetricType metric, SimdLevel simd)
    : m_dimension(dimension)
    , m_stride(compute_padded_dimension(dimension))
    , m_metric(metric)
    , m_simd(simd)
    , m_kernel(resolve_distance_kernel(metric, simd))
    , m_batch4_kernel(resolve_batch4_distance_kernel(metric, simd)) {
    if (m_dimension == 0) {
        throw std::invalid_argument("FlatIndex dimension must be strictly positive");
    }
}

void FlatIndex::add(VectorId id, std::span<const float> vector) {
    if (vector.size() != m_dimension) {
        throw std::invalid_argument("Vector dimension does not match FlatIndex dimension");
    }
    for (float val : vector) {
        if (std::isnan(val) || std::isinf(val)) {
            throw std::invalid_argument("Vector contains NaN or Infinity values");
        }
    }
    if (m_id_to_idx.contains(id)) {
        throw std::runtime_error("VectorId already exists in FlatIndex");
    }

    const size_t new_idx = m_ids.size();
    const size_t offset = new_idx * m_stride;

    // Resizes storage buffer by m_stride floats and zeros any padding beyond m_dimension
    m_storage.resize(offset + m_stride, 0.0f);
    std::memcpy(&m_storage[offset], vector.data(), m_dimension * sizeof(float));

    try {
        m_ids.push_back(id);
        m_id_to_idx.emplace(id, new_idx);
    } catch (...) {
        m_storage.resize(offset);
        if (m_ids.size() > new_idx) {
            m_ids.pop_back();
        }
        m_id_to_idx.erase(id);
        throw;
    }
}

void FlatIndex::add_batch(std::span<const VectorId> ids, std::span<const float> flat_vectors) {
    if (flat_vectors.size() != ids.size() * m_dimension) {
        throw std::invalid_argument("Flat vectors size does not match ids.size() * dimension");
    }

    reserve(m_ids.size() + ids.size());
    for (size_t i = 0; i < ids.size(); ++i) {
        add(ids[i], flat_vectors.subspan(i * m_dimension, m_dimension));
    }
}

struct HeapCandidate {
    Distance distance;
    VectorId id;

    // Standard max-heap ordering: candidate with largest distance is at the root.
    // If distances are equal, candidate with larger id is ordered as larger.
    bool operator<(const HeapCandidate& other) const noexcept {
        if (distance != other.distance) {
            return distance < other.distance;
        }
        return id < other.id;
    }
};

std::vector<SearchResult> FlatIndex::search(std::span<const float> query, size_t k) const {
    if (query.size() != m_dimension) {
        throw std::invalid_argument("Query vector dimension does not match FlatIndex dimension");
    }
    for (float val : query) {
        if (std::isnan(val) || std::isinf(val)) {
            throw std::invalid_argument("Query vector contains NaN or Infinity values");
        }
    }
    if (k == 0 || m_ids.empty()) {
        return {};
    }

    const size_t N = m_ids.size();
    if (N <= k) {
        std::vector<SearchResult> results;
        results.reserve(N);
        size_t i = 0;
        for (; i + 4 <= N; i += 4) {
            if (i + 8 <= N) {
                prefetch_batch_4(
                    &m_storage[(i + 4) * m_stride],
                    &m_storage[(i + 5) * m_stride],
                    &m_storage[(i + 6) * m_stride],
                    &m_storage[(i + 7) * m_stride],
                    m_dimension
                );
            }
            float dists[4];
            m_batch4_kernel(
                query.data(),
                &m_storage[(i + 0) * m_stride],
                &m_storage[(i + 1) * m_stride],
                &m_storage[(i + 2) * m_stride],
                &m_storage[(i + 3) * m_stride],
                m_dimension,
                dists
            );
            for (size_t offset = 0; offset < 4; ++offset) {
                results.push_back({m_ids[i + offset], dists[offset]});
            }
        }
        for (; i < N; ++i) {
            const float* vec_ptr = &m_storage[i * m_stride];
            const float dist = m_kernel(query.data(), vec_ptr, m_dimension);
            results.push_back({m_ids[i], dist});
        }
        std::sort(results.begin(), results.end());
        return results;
    }

    // Top-K bounded max-heap selection: O(N log K) time complexity
    // Leverages 1-to-4 batch kernel and candidate prefetching for cache-miss reduction
    std::vector<HeapCandidate> heap;
    heap.reserve(k);

    size_t i = 0;
    for (; i + 4 <= k; i += 4) {
        float dists[4];
        m_batch4_kernel(
            query.data(),
            &m_storage[(i + 0) * m_stride],
            &m_storage[(i + 1) * m_stride],
            &m_storage[(i + 2) * m_stride],
            &m_storage[(i + 3) * m_stride],
            m_dimension,
            dists
        );
        for (size_t offset = 0; offset < 4; ++offset) {
            heap.push_back({dists[offset], m_ids[i + offset]});
        }
    }
    for (; i < k; ++i) {
        const float* vec_ptr = &m_storage[i * m_stride];
        const float dist = m_kernel(query.data(), vec_ptr, m_dimension);
        heap.push_back({dist, m_ids[i]});
    }
    std::make_heap(heap.begin(), heap.end());

    for (; i + 4 <= N; i += 4) {
        if (i + 8 <= N) {
            prefetch_batch_4(
                &m_storage[(i + 4) * m_stride],
                &m_storage[(i + 5) * m_stride],
                &m_storage[(i + 6) * m_stride],
                &m_storage[(i + 7) * m_stride],
                m_dimension
            );
        }

        float dists[4];
        m_batch4_kernel(
            query.data(),
            &m_storage[(i + 0) * m_stride],
            &m_storage[(i + 1) * m_stride],
            &m_storage[(i + 2) * m_stride],
            &m_storage[(i + 3) * m_stride],
            m_dimension,
            dists
        );

        for (size_t offset = 0; offset < 4; ++offset) {
            const size_t idx = i + offset;
            const float dist = dists[offset];
            if (dist < heap.front().distance || (dist == heap.front().distance && m_ids[idx] < heap.front().id)) {
                std::pop_heap(heap.begin(), heap.end());
                heap.back() = {dist, m_ids[idx]};
                std::push_heap(heap.begin(), heap.end());
            }
        }
    }

    for (; i < N; ++i) {
        const float* vec_ptr = &m_storage[i * m_stride];
        const float dist = m_kernel(query.data(), vec_ptr, m_dimension);
        if (dist < heap.front().distance || (dist == heap.front().distance && m_ids[i] < heap.front().id)) {
            std::pop_heap(heap.begin(), heap.end());
            heap.back() = {dist, m_ids[i]};
            std::push_heap(heap.begin(), heap.end());
        }
    }

    std::sort_heap(heap.begin(), heap.end());
    std::vector<SearchResult> results;
    results.reserve(k);
    for (const auto& item : heap) {
        results.push_back({item.id, item.distance});
    }

    return results;
}

std::vector<std::vector<SearchResult>> FlatIndex::search_batch(
    std::span<const float> queries,
    size_t num_queries,
    size_t k
) const {
    if (queries.size() != num_queries * m_dimension) {
        throw std::invalid_argument("Batch queries buffer size does not match num_queries * dimension");
    }

    std::vector<std::vector<SearchResult>> batch_results;
    batch_results.reserve(num_queries);

    for (size_t q = 0; q < num_queries; ++q) {
        batch_results.push_back(search(queries.subspan(q * m_dimension, m_dimension), k));
    }

    return batch_results;
}

std::span<const float> FlatIndex::get_vector(VectorId id) const {
    const auto it = m_id_to_idx.find(id);
    if (it == m_id_to_idx.end()) {
        throw std::out_of_range("VectorId not found in FlatIndex");
    }
    return {&m_storage[it->second * m_stride], m_dimension};
}

bool FlatIndex::contains(VectorId id) const noexcept {
    return m_id_to_idx.contains(id);
}

void FlatIndex::reserve(size_t capacity) {
    m_storage.reserve(capacity * m_stride);
    m_ids.reserve(capacity);
    m_id_to_idx.reserve(capacity);
}

void FlatIndex::clear() noexcept {
    m_storage.clear();
    m_ids.clear();
    m_id_to_idx.clear();
}

void FlatIndex::save(const std::filesystem::path& path) const {
    save_index(*this, path);
}

FlatIndex FlatIndex::load(const std::filesystem::path& path, SimdLevel simd) {
    return load_flat_index(path, simd);
}

} // namespace hnsw
