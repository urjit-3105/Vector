#include "hnsw/flat_index_sq8.hpp"
#include "hnsw/serialization.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace hnsw {

FlatIndexSQ8::FlatIndexSQ8(size_t dimension, MetricType metric, SimdLevel simd)
    : m_dimension(dimension)
    , m_code_stride(compute_padded_code_dimension(dimension))
    , m_metric(metric)
    , m_simd(simd)
    , m_effective_simd(simd == SimdLevel::Auto ? detect_supported_simd() : simd)
    , m_asym_kernel(resolve_asymmetric_distance_kernel(metric, simd))
    , m_batch4_asym_kernel(resolve_batch4_asymmetric_distance_kernel(metric, simd)) {
    if (m_dimension == 0) {
        throw std::invalid_argument("FlatIndexSQ8 dimension must be strictly positive");
    }
}

void FlatIndexSQ8::add(VectorId id, std::span<const float> vector) {
    if (vector.size() != m_dimension) {
        throw std::invalid_argument("Vector dimension does not match FlatIndexSQ8 dimension");
    }
    if (vector.data() == nullptr) {
        throw std::invalid_argument("Vector data pointer must not be null");
    }
    for (float val : vector) {
        if (std::isnan(val) || std::isinf(val)) {
            throw std::invalid_argument("Vector contains NaN or Infinity values");
        }
    }
    if (m_id_to_idx.contains(id)) {
        throw std::runtime_error("VectorId already exists in FlatIndexSQ8");
    }

    const size_t new_idx = m_ids.size();
    const size_t offset = new_idx * m_code_stride;

    // Expand codes storage by m_code_stride bytes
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
        m_ids.push_back(id);
        m_id_to_idx.emplace(id, new_idx);
    } catch (...) {
        m_codes.resize(offset);
        if (m_scales.size() > new_idx) m_scales.pop_back();
        if (m_offsets.size() > new_idx) m_offsets.pop_back();
        if (m_ids.size() > new_idx) m_ids.pop_back();
        m_id_to_idx.erase(id);
        throw;
    }
}

void FlatIndexSQ8::add_quantized(VectorId id, std::span<const uint8_t> codes, float scale, float offset) {
    if (codes.size() != m_dimension) {
        throw std::invalid_argument("Codes dimension does not match FlatIndexSQ8 dimension");
    }
    if (codes.data() == nullptr) {
        throw std::invalid_argument("Codes buffer pointer must not be null");
    }
    if (std::isnan(scale) || std::isinf(scale) || scale < 0.0f || std::isnan(offset) || std::isinf(offset)) {
        throw std::invalid_argument("Scale or offset contains invalid, negative, NaN or Infinity values");
    }
    if (m_id_to_idx.contains(id)) {
        throw std::runtime_error("VectorId already exists in FlatIndexSQ8");
    }

    const size_t new_idx = m_ids.size();
    const size_t byte_offset = new_idx * m_code_stride;

    m_codes.resize(byte_offset + m_code_stride, 0);
    std::memcpy(&m_codes[byte_offset], codes.data(), m_dimension);

    try {
        m_scales.push_back(scale);
        m_offsets.push_back(offset);
        m_ids.push_back(id);
        m_id_to_idx.emplace(id, new_idx);
    } catch (...) {
        m_codes.resize(byte_offset);
        if (m_scales.size() > new_idx) m_scales.pop_back();
        if (m_offsets.size() > new_idx) m_offsets.pop_back();
        if (m_ids.size() > new_idx) m_ids.pop_back();
        m_id_to_idx.erase(id);
        throw;
    }
}

void FlatIndexSQ8::add_batch(std::span<const VectorId> ids, std::span<const float> flat_vectors) {
    if (flat_vectors.size() != ids.size() * m_dimension) {
        throw std::invalid_argument("Flat vectors size does not match ids.size() * dimension");
    }
    if (!ids.empty() && (ids.data() == nullptr || flat_vectors.data() == nullptr)) {
        throw std::invalid_argument("Ids or flat vectors data pointer must not be null");
    }

    reserve(m_ids.size() + ids.size());
    for (size_t i = 0; i < ids.size(); ++i) {
        add(ids[i], flat_vectors.subspan(i * m_dimension, m_dimension));
    }
}

struct HeapCandidate {
    Distance distance;
    VectorId id;

    bool operator<(const HeapCandidate& other) const noexcept {
        if (distance != other.distance) {
            return distance < other.distance;
        }
        return id < other.id;
    }
};

std::vector<SearchResult> FlatIndexSQ8::search(std::span<const float> query, size_t k) const {
    if (query.size() != m_dimension) {
        throw std::invalid_argument("Query vector dimension does not match FlatIndexSQ8 dimension");
    }
    if (query.data() == nullptr) {
        throw std::invalid_argument("Query vector data pointer must not be null");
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
                prefetch_quantized_batch_4(
                    &m_codes[(i + 4) * m_code_stride],
                    &m_codes[(i + 5) * m_code_stride],
                    &m_codes[(i + 6) * m_code_stride],
                    &m_codes[(i + 7) * m_code_stride],
                    m_code_stride
                );
            }
            float dists[4];
            m_batch4_asym_kernel(
                query.data(),
                &m_codes[(i + 0) * m_code_stride], m_scales[i + 0], m_offsets[i + 0],
                &m_codes[(i + 1) * m_code_stride], m_scales[i + 1], m_offsets[i + 1],
                &m_codes[(i + 2) * m_code_stride], m_scales[i + 2], m_offsets[i + 2],
                &m_codes[(i + 3) * m_code_stride], m_scales[i + 3], m_offsets[i + 3],
                m_dimension,
                dists
            );
            for (size_t offset = 0; offset < 4; ++offset) {
                results.push_back({m_ids[i + offset], dists[offset]});
            }
        }
        for (; i < N; ++i) {
            const uint8_t* code_ptr = &m_codes[i * m_code_stride];
            const float dist = m_asym_kernel(query.data(), code_ptr, m_scales[i], m_offsets[i], m_dimension);
            results.push_back({m_ids[i], dist});
        }
        std::sort(results.begin(), results.end());
        return results;
    }

    // Top-K bounded max-heap selection: O(N log K) time complexity
    std::vector<HeapCandidate> heap;
    heap.reserve(k);

    size_t i = 0;
    for (; i + 4 <= k; i += 4) {
        float dists[4];
        m_batch4_asym_kernel(
            query.data(),
            &m_codes[(i + 0) * m_code_stride], m_scales[i + 0], m_offsets[i + 0],
            &m_codes[(i + 1) * m_code_stride], m_scales[i + 1], m_offsets[i + 1],
            &m_codes[(i + 2) * m_code_stride], m_scales[i + 2], m_offsets[i + 2],
            &m_codes[(i + 3) * m_code_stride], m_scales[i + 3], m_offsets[i + 3],
            m_dimension,
            dists
        );
        for (size_t offset = 0; offset < 4; ++offset) {
            heap.push_back({dists[offset], m_ids[i + offset]});
        }
    }
    for (; i < k; ++i) {
        const float dist = m_asym_kernel(
            query.data(),
            &m_codes[i * m_code_stride],
            m_scales[i],
            m_offsets[i],
            m_dimension
        );
        heap.push_back({dist, m_ids[i]});
    }

    std::make_heap(heap.begin(), heap.end());

    // Evaluate remaining candidates against max-heap top with VectorId tie-breaking
    for (; i + 4 <= N; i += 4) {
        if (i + 8 <= N) {
            prefetch_quantized_batch_4(
                &m_codes[(i + 4) * m_code_stride],
                &m_codes[(i + 5) * m_code_stride],
                &m_codes[(i + 6) * m_code_stride],
                &m_codes[(i + 7) * m_code_stride],
                m_code_stride
            );
        }
        float dists[4];
        m_batch4_asym_kernel(
            query.data(),
            &m_codes[(i + 0) * m_code_stride], m_scales[i + 0], m_offsets[i + 0],
            &m_codes[(i + 1) * m_code_stride], m_scales[i + 1], m_offsets[i + 1],
            &m_codes[(i + 2) * m_code_stride], m_scales[i + 2], m_offsets[i + 2],
            &m_codes[(i + 3) * m_code_stride], m_scales[i + 3], m_offsets[i + 3],
            m_dimension,
            dists
        );
        for (size_t offset = 0; offset < 4; ++offset) {
            const float dist = dists[offset];
            const VectorId cand_id = m_ids[i + offset];
            if (dist < heap.front().distance || (dist == heap.front().distance && cand_id < heap.front().id)) {
                std::pop_heap(heap.begin(), heap.end());
                heap.back() = {dist, cand_id};
                std::push_heap(heap.begin(), heap.end());
            }
        }
    }

    for (; i < N; ++i) {
        const float dist = m_asym_kernel(
            query.data(),
            &m_codes[i * m_code_stride],
            m_scales[i],
            m_offsets[i],
            m_dimension
        );
        const VectorId cand_id = m_ids[i];
        if (dist < heap.front().distance || (dist == heap.front().distance && cand_id < heap.front().id)) {
            std::pop_heap(heap.begin(), heap.end());
            heap.back() = {dist, cand_id};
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

std::vector<std::vector<SearchResult>> FlatIndexSQ8::search_batch(
    std::span<const float> queries,
    size_t num_queries,
    size_t k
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
        std::span<const float> query(&queries[q * m_dimension], m_dimension);
        batch_results.push_back(search(query, k));
    }

    return batch_results;
}

std::vector<float> FlatIndexSQ8::reconstruct(VectorId id) const {
    auto it = m_id_to_idx.find(id);
    if (it == m_id_to_idx.end()) {
        throw std::out_of_range("VectorId not found in FlatIndexSQ8");
    }
    const size_t idx = it->second;
    const uint8_t* code = &m_codes[idx * m_code_stride];
    const float scale = m_scales[idx];
    const float offset = m_offsets[idx];

    std::vector<float> out(m_dimension);
    if (m_effective_simd == SimdLevel::AVX2 || m_effective_simd == SimdLevel::AVX512) {
        dequantize_vector_avx2(code, scale, offset, m_dimension, out.data());
    } else {
        dequantize_vector_scalar(code, scale, offset, m_dimension, out.data());
    }
    return out;
}

void FlatIndexSQ8::reconstruct(VectorId id, std::span<float> out) const {
    if (out.size() < m_dimension) {
        throw std::invalid_argument("Destination buffer is smaller than vector dimension");
    }
    if (out.data() == nullptr) {
        throw std::invalid_argument("Destination buffer pointer must not be null");
    }
    auto it = m_id_to_idx.find(id);
    if (it == m_id_to_idx.end()) {
        throw std::out_of_range("VectorId not found in FlatIndexSQ8");
    }
    const size_t idx = it->second;
    const uint8_t* code = &m_codes[idx * m_code_stride];
    const float scale = m_scales[idx];
    const float offset = m_offsets[idx];

    if (m_effective_simd == SimdLevel::AVX2 || m_effective_simd == SimdLevel::AVX512) {
        dequantize_vector_avx2(code, scale, offset, m_dimension, out.data());
    } else {
        dequantize_vector_scalar(code, scale, offset, m_dimension, out.data());
    }
}

QuantizedVectorView FlatIndexSQ8::get_quantized_vector(VectorId id) const {
    auto it = m_id_to_idx.find(id);
    if (it == m_id_to_idx.end()) {
        throw std::out_of_range("VectorId not found in FlatIndexSQ8");
    }
    const size_t idx = it->second;
    return {
        std::span<const uint8_t>(&m_codes[idx * m_code_stride], m_dimension),
        m_scales[idx],
        m_offsets[idx]
    };
}

bool FlatIndexSQ8::contains(VectorId id) const noexcept {
    return m_id_to_idx.contains(id);
}

void FlatIndexSQ8::reserve(size_t capacity) {
    m_codes.reserve(capacity * m_code_stride);
    m_scales.reserve(capacity);
    m_offsets.reserve(capacity);
    m_ids.reserve(capacity);
    m_id_to_idx.reserve(capacity);
}

void FlatIndexSQ8::clear() noexcept {
    m_codes.clear();
    m_scales.clear();
    m_offsets.clear();
    m_ids.clear();
    m_id_to_idx.clear();
}

void FlatIndexSQ8::save(const std::filesystem::path& path) const {
    save_index(*this, path);
}

FlatIndexSQ8 FlatIndexSQ8::load(const std::filesystem::path& path, SimdLevel simd) {
    return load_flat_index_sq8(path, simd);
}

} // namespace hnsw
