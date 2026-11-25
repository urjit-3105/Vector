#include "hnsw/flat_index.hpp"
#include "hnsw/synthetic.hpp"

#include <chrono>
#include <iostream>
#include <iomanip>
#include <vector>
#include <algorithm>

namespace hnsw::bench {

void run_flat_index_benchmark(size_t num_vectors, size_t dimension, size_t num_queries, size_t k) {
    std::cout << "\n========================================================================================\n";
    std::cout << "               FLAT INDEX (BRUTE-FORCE LINEAR SCAN) BENCHMARK                           \n";
    std::cout << "   Dataset: " << num_vectors << " vectors | Dim: " << dimension 
              << " | Queries: " << num_queries << " | Top-K: " << k << "\n";
    std::cout << "========================================================================================\n";

    SyntheticVectorGenerator gen(1234);

    std::cout << "Generating " << num_vectors << " synthetic vectors (" << dimension << "-dim)...\n";
    auto data = gen.generate_uniform(num_vectors, dimension, -1.0f, 1.0f);
    auto queries = gen.generate_uniform(num_queries, dimension, -1.0f, 1.0f);

    std::vector<VectorId> ids(num_vectors);
    for (size_t i = 0; i < num_vectors; ++i) {
        ids[i] = static_cast<VectorId>(i + 1);
    }

    // Benchmark Insertion
    FlatIndex index(dimension, MetricType::L2, SimdLevel::AVX2);
    const auto t0 = std::chrono::high_resolution_clock::now();
    index.add_batch(ids, data);
    const auto t1 = std::chrono::high_resolution_clock::now();

    const double insert_time_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    const double insert_throughput = static_cast<double>(num_vectors) / (insert_time_ms / 1000.0);
    std::cout << "Indexed " << num_vectors << " vectors in " << std::fixed << std::setprecision(2)
              << insert_time_ms << " ms (" << std::fixed << std::setprecision(0)
              << insert_throughput << " vectors/sec)\n";

    // Benchmark Queries
    std::vector<double> latencies_us;
    latencies_us.reserve(num_queries);

    const auto q_start = std::chrono::high_resolution_clock::now();
    for (size_t q = 0; q < num_queries; ++q) {
        std::span<const float> query(&queries[q * dimension], dimension);
        const auto t_start = std::chrono::high_resolution_clock::now();
        auto results = index.search(query, k);
        const auto t_end = std::chrono::high_resolution_clock::now();

        latencies_us.push_back(
            std::chrono::duration<double, std::micro>(t_end - t_start).count()
        );
    }
    const auto q_end = std::chrono::high_resolution_clock::now();

    const double total_search_sec = std::chrono::duration<double>(q_end - q_start).count();
    const double qps = static_cast<double>(num_queries) / total_search_sec;

    std::sort(latencies_us.begin(), latencies_us.end());
    const double p50 = latencies_us[latencies_us.size() * 50 / 100];
    const double p90 = latencies_us[latencies_us.size() * 90 / 100];
    const double p99 = latencies_us[latencies_us.size() * 99 / 100];

    std::cout << "\nSearch Performance:\n";
    std::cout << "  Throughput: " << std::fixed << std::setprecision(1) << qps << " QPS\n";
    std::cout << "  Latency P50: " << std::fixed << std::setprecision(2) << p50 << " us (" << p50 / 1000.0 << " ms)\n";
    std::cout << "  Latency P90: " << std::fixed << std::setprecision(2) << p90 << " us (" << p90 / 1000.0 << " ms)\n";
    std::cout << "  Latency P99: " << std::fixed << std::setprecision(2) << p99 << " us (" << p99 / 1000.0 << " ms)\n";
    std::cout << "========================================================================================\n";
}

} // namespace hnsw::bench

int main() {
    // 10K vectors, 128 dimensions (typical SIFT size)
    hnsw::bench::run_flat_index_benchmark(10000, 128, 500, 10);
    // 10K vectors, 768 dimensions (typical text embedding size)
    hnsw::bench::run_flat_index_benchmark(10000, 768, 100, 10);
    return 0;
}
