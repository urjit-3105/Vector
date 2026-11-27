#include "hnsw/hnsw_index.hpp"
#include "hnsw/flat_index.hpp"
#include "hnsw/synthetic.hpp"

#include <chrono>
#include <iostream>
#include <iomanip>
#include <vector>
#include <algorithm>
#include <unordered_set>
#include <numeric>

namespace hnsw::bench {

struct BenchmarkMetrics {
    size_t ef_search{0};
    double recall_at_k{0.0};
    double qps{0.0};
    double latency_p50_us{0.0};
    double latency_p90_us{0.0};
    double latency_p99_us{0.0};
    double speedup_vs_flat{0.0};
};

void run_hnsw_tradeoff_benchmark(
    const std::string& dataset_name,
    const std::vector<float, AlignedAllocator<float, 64>>& data,
    const std::vector<float, AlignedAllocator<float, 64>>& queries,
    size_t num_vectors,
    size_t dimension,
    size_t num_queries,
    size_t k,
    const HnswConfig& hnsw_config
) {
    std::cout << "\n=================================================================================================\n";
    std::cout << "          HNSW GRAPH INDEX BENCHMARK & RECALL@K VS EF_SEARCH TRADE-OFF CURVE                    \n";
    std::cout << "   Dataset: " << dataset_name << " | Vectors: " << num_vectors
              << " | Dim: " << dimension << " | Queries: " << num_queries << " | Top-K: " << k << "\n";
    std::cout << "   Config: M=" << hnsw_config.m << ", max_m0=" << hnsw_config.max_m0
              << ", efConstruction=" << hnsw_config.ef_construction << ", alpha=" << hnsw_config.alpha << "\n";
    std::cout << "=================================================================================================\n";

    std::vector<VectorId> ids(num_vectors);
    std::iota(ids.begin(), ids.end(), 1);

    // 1. Build FlatIndex Baseline
    FlatIndex flat_index(dimension, MetricType::L2, SimdLevel::AVX2);
    const auto t_flat_b0 = std::chrono::high_resolution_clock::now();
    flat_index.add_batch(ids, data);
    const auto t_flat_b1 = std::chrono::high_resolution_clock::now();
    const double flat_build_ms = std::chrono::duration<double, std::milli>(t_flat_b1 - t_flat_b0).count();

    // Compute Ground Truth via Flat Linear Scan
    std::vector<std::vector<SearchResult>> ground_truth;
    ground_truth.reserve(num_queries);
    std::vector<double> flat_latencies_us;
    flat_latencies_us.reserve(num_queries);

    const auto t_flat_s0 = std::chrono::high_resolution_clock::now();
    for (size_t q = 0; q < num_queries; ++q) {
        std::span<const float> query(&queries[q * dimension], dimension);
        const auto t0 = std::chrono::high_resolution_clock::now();
        auto res = flat_index.search(query, k);
        const auto t1 = std::chrono::high_resolution_clock::now();
        ground_truth.push_back(std::move(res));
        flat_latencies_us.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
    }
    const auto t_flat_s1 = std::chrono::high_resolution_clock::now();

    const double flat_total_sec = std::chrono::duration<double>(t_flat_s1 - t_flat_s0).count();
    const double flat_qps = static_cast<double>(num_queries) / flat_total_sec;
    std::sort(flat_latencies_us.begin(), flat_latencies_us.end());
    const double flat_p50 = flat_latencies_us[flat_latencies_us.size() * 50 / 100];
    const double flat_p90 = flat_latencies_us[flat_latencies_us.size() * 90 / 100];
    const double flat_p99 = flat_latencies_us[flat_latencies_us.size() * 99 / 100];

    std::cout << "\n[ FlatIndex Baseline (Ground Truth) ]\n";
    std::cout << "  Build Time: " << std::fixed << std::setprecision(2) << flat_build_ms << " ms\n";
    std::cout << "  Throughput: " << std::fixed << std::setprecision(1) << flat_qps << " QPS\n";
    std::cout << "  Latencies:  P50 = " << std::setprecision(1) << flat_p50 << " us | P90 = "
              << flat_p90 << " us | P99 = " << flat_p99 << " us\n";

    // 2. Build HNSW Index
    HnswIndex hnsw_index(dimension, MetricType::L2, hnsw_config, SimdLevel::AVX2);
    const auto t_hnsw_b0 = std::chrono::high_resolution_clock::now();
    hnsw_index.add_batch(ids, data);
    const auto t_hnsw_b1 = std::chrono::high_resolution_clock::now();

    const double hnsw_build_ms = std::chrono::duration<double, std::milli>(t_hnsw_b1 - t_hnsw_b0).count();
    const double hnsw_build_rate = static_cast<double>(num_vectors) / (hnsw_build_ms / 1000.0);

    std::cout << "\n[ HnswIndex Build Metrics ]\n";
    std::cout << "  Indexed " << num_vectors << " vectors in " << std::fixed << std::setprecision(2)
              << hnsw_build_ms << " ms (" << std::fixed << std::setprecision(0)
              << hnsw_build_rate << " vectors/sec)\n";
    std::cout << "  Top Graph Layer: " << hnsw_index.max_level()
              << " (Entry Point NodeId: " << hnsw_index.entry_point() << ")\n";

    // 3. Evaluate efSearch Trade-off Curve
    const std::vector<size_t> ef_search_candidates = {10, 16, 24, 32, 48, 64, 96, 128, 200};
    std::vector<BenchmarkMetrics> results;
    results.reserve(ef_search_candidates.size());

    for (size_t ef : ef_search_candidates) {
        std::vector<double> latencies_us;
        latencies_us.reserve(num_queries);
        double total_recall = 0.0;

        const auto q_start = std::chrono::high_resolution_clock::now();
        for (size_t q = 0; q < num_queries; ++q) {
            std::span<const float> query(&queries[q * dimension], dimension);
            const auto t0 = std::chrono::high_resolution_clock::now();
            auto hnsw_res = hnsw_index.search(query, k, ef);
            const auto t1 = std::chrono::high_resolution_clock::now();

            latencies_us.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());

            // Compute Recall@K against Ground Truth
            std::unordered_set<VectorId> gt_set;
            for (const auto& item : ground_truth[q]) {
                gt_set.insert(item.id);
            }
            size_t hits = 0;
            for (const auto& item : hnsw_res) {
                if (gt_set.contains(item.id)) {
                    hits++;
                }
            }
            total_recall += static_cast<double>(hits) / static_cast<double>(k);
        }
        const auto q_end = std::chrono::high_resolution_clock::now();

        const double total_sec = std::chrono::duration<double>(q_end - q_start).count();
        const double qps = static_cast<double>(num_queries) / total_sec;

        std::sort(latencies_us.begin(), latencies_us.end());
        const double p50 = latencies_us[latencies_us.size() * 50 / 100];
        const double p90 = latencies_us[latencies_us.size() * 90 / 100];
        const double p99 = latencies_us[latencies_us.size() * 99 / 100];
        const double avg_recall = total_recall / static_cast<double>(num_queries);
        const double speedup = (flat_p50 > 0.0) ? (flat_p50 / p50) : 1.0;

        results.push_back({
            .ef_search = ef,
            .recall_at_k = avg_recall,
            .qps = qps,
            .latency_p50_us = p50,
            .latency_p90_us = p90,
            .latency_p99_us = p99,
            .speedup_vs_flat = speedup
        });
    }

    // 4. Print Summary Trade-Off Table
    std::cout << "\n[ HNSW Search Trade-Off Table (Recall@K vs. Latency / Throughput) ]\n";
    std::cout << "+----------+------------+------------+---------------+---------------+---------------+---------+\n";
    std::cout << "| efSearch | Recall@" << std::left << std::setw(3) << k 
              << " |    QPS     |  Lat P50(us)  |  Lat P90(us)  |  Lat P99(us)  | Speedup |\n";
    std::cout << "+----------+------------+------------+---------------+---------------+---------------+---------+\n";

    for (const auto& m : results) {
        std::cout << "| " << std::right << std::setw(8) << m.ef_search << " | "
                  << std::setw(9) << std::fixed << std::setprecision(4) << m.recall_at_k << "  | "
                  << std::setw(10) << std::fixed << std::setprecision(1) << m.qps << " | "
                  << std::setw(13) << std::fixed << std::setprecision(2) << m.latency_p50_us << " | "
                  << std::setw(13) << std::fixed << std::setprecision(2) << m.latency_p90_us << " | "
                  << std::setw(13) << std::fixed << std::setprecision(2) << m.latency_p99_us << " | "
                  << std::setw(6) << std::fixed << std::setprecision(1) << m.speedup_vs_flat << "x |\n";
    }
    std::cout << "+----------+------------+------------+---------------+---------------+---------------+---------+\n";
    std::cout << "=================================================================================================\n";
}

} // namespace hnsw::bench

int main() {
    constexpr size_t num_vectors = 10000;
    constexpr size_t dim = 128;
    constexpr size_t num_queries = 200;
    constexpr size_t k = 10;

    hnsw::SyntheticVectorGenerator gen(1337);

    // 1. Uniform Synthetic Vectors
    std::cout << "Generating " << num_vectors << " uniform vectors (dim=" << dim << ")...\n";
    auto uniform_data = gen.generate_uniform(num_vectors, dim, -1.0f, 1.0f);
    auto uniform_queries = gen.generate_uniform(num_queries, dim, -1.0f, 1.0f);

    hnsw::HnswConfig config_uniform{
        .m = 16,
        .max_m0 = 32,
        .ef_construction = 100,
        .ef_search = 64,
        .alpha = 1.0f,
        .random_seed = 42
    };

    hnsw::bench::run_hnsw_tradeoff_benchmark(
        "Uniform Random Vectors",
        uniform_data,
        uniform_queries,
        num_vectors,
        dim,
        num_queries,
        k,
        config_uniform
    );

    // 2. Gaussian Clustered Vectors (10 clusters)
    std::cout << "\nGenerating " << num_vectors << " Gaussian clustered vectors (dim=" << dim << ", 10 clusters)...\n";
    auto clustered_data = gen.generate_gaussian_clusters(num_vectors, dim, 10, 0.1f);
    auto clustered_queries = gen.generate_gaussian_clusters(num_queries, dim, 10, 0.12f);

    hnsw::HnswConfig config_clustered{
        .m = 24,
        .max_m0 = 48,
        .ef_construction = 128,
        .ef_search = 64,
        .alpha = 1.15f, // Alpha-slack to preserve cross-cluster bridges
        .random_seed = 42
    };

    hnsw::bench::run_hnsw_tradeoff_benchmark(
        "Gaussian Clustered (10 Clusters)",
        clustered_data,
        clustered_queries,
        num_vectors,
        dim,
        num_queries,
        k,
        config_clustered
    );

    return 0;
}
