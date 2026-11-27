#pragma once

#include "common.hpp"

#include <vector>
#include <random>
#include <cmath>

namespace hnsw {

class SyntheticVectorGenerator {
public:
    explicit SyntheticVectorGenerator(uint64_t seed = 42)
        : m_rng(seed) {}

    void set_seed(uint64_t seed) {
        m_rng.seed(seed);
    }

    // Generates vectors uniformly distributed in [min_val, max_val].
    [[nodiscard]] std::vector<float, AlignedAllocator<float, 64>> generate_uniform(
        size_t count,
        size_t dimension,
        float min_val = -1.0f,
        float max_val = 1.0f
    ) {
        std::uniform_real_distribution<float> dist(min_val, max_val);
        std::vector<float, AlignedAllocator<float, 64>> data(count * dimension);
        for (auto& val : data) {
            val = dist(m_rng);
        }
        return data;
    }

    // Generates unit vectors distributed uniformly on the (D-1)-sphere via normalized Gaussian.
    [[nodiscard]] std::vector<float, AlignedAllocator<float, 64>> generate_unit_sphere(
        size_t count,
        size_t dimension
    ) {
        std::normal_distribution<float> dist(0.0f, 1.0f);
        std::vector<float, AlignedAllocator<float, 64>> data(count * dimension);

        for (size_t i = 0; i < count; ++i) {
            float* vec = &data[i * dimension];
            float sum_sq = 0.0f;
            for (size_t d = 0; d < dimension; ++d) {
                vec[d] = dist(m_rng);
                sum_sq += vec[d] * vec[d];
            }
            const float inv_norm = (sum_sq > 1e-12f) ? (1.0f / std::sqrt(sum_sq)) : 0.0f;
            for (size_t d = 0; d < dimension; ++d) {
                vec[d] *= inv_norm;
            }
        }
        return data;
    }

    // Generates clustered Gaussian vectors around random centroids.
    [[nodiscard]] std::vector<float, AlignedAllocator<float, 64>> generate_gaussian_clusters(
        size_t count,
        size_t dimension,
        size_t num_clusters = 5,
        float cluster_stddev = 0.1f
    ) {
        if (num_clusters == 0) num_clusters = 1;
        std::uniform_real_distribution<float> centroid_dist(-1.0f, 1.0f);
        std::normal_distribution<float> noise_dist(0.0f, cluster_stddev);
        std::uniform_int_distribution<size_t> cluster_choice(0, num_clusters - 1);

        // Generate centroids
        std::vector<float> centroids(num_clusters * dimension);
        for (auto& val : centroids) {
            val = centroid_dist(m_rng);
        }

        std::vector<float, AlignedAllocator<float, 64>> data(count * dimension);
        for (size_t i = 0; i < count; ++i) {
            const size_t c = cluster_choice(m_rng);
            const float* centroid = &centroids[c * dimension];
            float* vec = &data[i * dimension];
            for (size_t d = 0; d < dimension; ++d) {
                vec[d] = centroid[d] + noise_dist(m_rng);
            }
        }
        return data;
    }

    // Generates degenerate and boundary vectors for edge testing.
    [[nodiscard]] std::vector<float, AlignedAllocator<float, 64>> generate_edge_cases(
        size_t dimension
    ) {
        if (dimension == 0) {
            throw std::invalid_argument("Dimension must be strictly positive for edge cases");
        }
        // Cases:
        // 0: All zeros
        // 1: All ones
        // 2: All negative ones
        // 3: Unit impulse at d=0 (1, 0, 0, ...)
        // 4: Unit impulse at d=dimension-1 (..., 0, 1)
        // 5: Alternating +1, -1
        // 6: Large magnitude (1e5)
        // 7: Tiny magnitude (1e-5)
        constexpr size_t count = 8;
        std::vector<float, AlignedAllocator<float, 64>> data(count * dimension, 0.0f);

        // 0: All zeros is already 0.0f

        // 1: All ones
        for (size_t d = 0; d < dimension; ++d) {
            data[1 * dimension + d] = 1.0f;
        }

        // 2: All negative ones
        for (size_t d = 0; d < dimension; ++d) {
            data[2 * dimension + d] = -1.0f;
        }

        // 3: Unit impulse at 0
        data[3 * dimension + 0] = 1.0f;

        // 4: Unit impulse at dimension-1
        data[4 * dimension + (dimension - 1)] = 1.0f;

        // 5: Alternating +1, -1
        for (size_t d = 0; d < dimension; ++d) {
            data[5 * dimension + d] = (d % 2 == 0) ? 1.0f : -1.0f;
        }

        // 6: Large magnitude
        for (size_t d = 0; d < dimension; ++d) {
            data[6 * dimension + d] = 1e5f;
        }

        // 7: Tiny magnitude
        for (size_t d = 0; d < dimension; ++d) {
            data[7 * dimension + d] = 1e-5f;
        }

        return data;
    }

private:
    std::mt19937_64 m_rng;
};

} // namespace hnsw
