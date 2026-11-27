#include "hnsw/flat_index.hpp"
#include "hnsw/hnsw_index.hpp"
#include "hnsw/flat_index_sq8.hpp"
#include "hnsw/hnsw_index_sq8.hpp"
#include "hnsw/serialization.hpp"
#include "hnsw/synthetic.hpp"

#include <chrono>
#include <iostream>
#include <iomanip>
#include <vector>
#include <algorithm>
#include <numeric>
#include <filesystem>

namespace hnsw::bench {

struct BenchmarkResult {
    std::string index_name;
    double file_size_mb{0.0};
    double save_time_ms{0.0};
    double save_throughput_mb_s{0.0};
    double heap_load_time_ms{0.0};
    double heap_load_throughput_mb_s{0.0};
    double mmap_load_time_us{0.0};
    double startup_speedup{0.0};
    double in_memory_qps{0.0};
    double in_memory_p50_us{0.0};
    double in_memory_p99_us{0.0};
    double mmap_qps{0.0};
    double mmap_p50_us{0.0};
    double mmap_p99_us{0.0};
    double mmap_vs_heap_qps_ratio{0.0};
    bool parity_match{false};
};

struct LatencyStats {
    double mean_us{0.0};
    double p50_us{0.0};
    double p90_us{0.0};
    double p99_us{0.0};
};

LatencyStats compute_latency_stats(std::vector<double>& latencies) {
    if (latencies.empty()) return {};
    std::sort(latencies.begin(), latencies.end());
    const double sum = std::accumulate(latencies.begin(), latencies.end(), 0.0);
    const size_t n = latencies.size();
    return {
        .mean_us = sum / static_cast<double>(n),
        .p50_us = latencies[n * 50 / 100],
        .p90_us = latencies[n * 90 / 100],
        .p99_us = latencies[n * 99 / 100]
    };
}

void run_serialization_benchmarks() {
    constexpr size_t num_vectors = 10000;
    constexpr size_t dimension = 128;
    constexpr size_t num_queries = 100;
    constexpr size_t k = 10;

    std::cout << "=================================================================================================\n";
    std::cout << "        ZERO-COPY DISK SERIALIZATION & MEMORY-MAPPED (MMAP) SEARCH BENCHMARK                     \n";
    std::cout << "   Vectors: " << num_vectors << " | Dimension: " << dimension
              << " | Queries: " << num_queries << " | Top-K: " << k << "\n";
    std::cout << "=================================================================================================\n\n";

    SyntheticVectorGenerator gen(42);
    std::cout << "Generating " << num_vectors << " synthetic vectors (" << dimension << "-dim, Gaussian clusters)...\n";
    auto data = gen.generate_gaussian_clusters(num_vectors, dimension, 10, 0.2f);
    auto queries = gen.generate_gaussian_clusters(num_queries, dimension, 10, 0.2f);

    std::vector<VectorId> ids(num_vectors);
    std::iota(ids.begin(), ids.end(), 1);

    const auto temp_dir = std::filesystem::temp_directory_path() / ("hnsw_bench_ser_" + std::to_string(
        std::chrono::high_resolution_clock::now().time_since_epoch().count()));
    std::filesystem::create_directories(temp_dir);

    struct TempCleaner {
        std::filesystem::path dir;
        ~TempCleaner() {
            std::error_code ec;
            std::filesystem::remove_all(dir, ec);
        }
    } cleaner{temp_dir};

    std::vector<BenchmarkResult> results;

    // -------------------------------------------------------------------------
    // 1. FlatIndex
    // -------------------------------------------------------------------------
    {
        std::cout << "\n>>> Benchmarking FlatIndex (FP32 Linear Scan)...\n";
        FlatIndex flat_index(dimension, MetricType::L2);
        flat_index.add_batch(ids, data);

        const auto file_path = temp_dir / "bench_flat.bin";

        // Save
        const auto t_save0 = std::chrono::high_resolution_clock::now();
        save_index(flat_index, file_path);
        const auto t_save1 = std::chrono::high_resolution_clock::now();

        const size_t file_bytes = std::filesystem::file_size(file_path);
        const double file_mb = static_cast<double>(file_bytes) / (1024.0 * 1024.0);
        const double save_ms = std::chrono::duration<double, std::milli>(t_save1 - t_save0).count();
        const double save_mb_s = file_mb / (save_ms / 1000.0);

        // Heap load
        const auto t_load0 = std::chrono::high_resolution_clock::now();
        FlatIndex loaded_flat = load_flat_index(file_path);
        const auto t_load1 = std::chrono::high_resolution_clock::now();
        const double load_ms = std::chrono::duration<double, std::milli>(t_load1 - t_load0).count();
        const double load_mb_s = file_mb / (load_ms / 1000.0);

        // Mmap load
        const auto t_mmap0 = std::chrono::high_resolution_clock::now();
        MmapFlatIndex mmap_flat(file_path);
        const auto t_mmap1 = std::chrono::high_resolution_clock::now();
        const double mmap_us = std::chrono::duration<double, std::micro>(t_mmap1 - t_mmap0).count();

        // In-memory queries
        std::vector<double> in_mem_latencies;
        in_mem_latencies.reserve(num_queries);
        std::vector<std::vector<SearchResult>> in_mem_results;
        in_mem_results.reserve(num_queries);

        const auto t_q_im0 = std::chrono::high_resolution_clock::now();
        for (size_t q = 0; q < num_queries; ++q) {
            std::span<const float> query(&queries[q * dimension], dimension);
            const auto t0 = std::chrono::high_resolution_clock::now();
            auto res = loaded_flat.search(query, k);
            const auto t1 = std::chrono::high_resolution_clock::now();
            in_mem_latencies.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
            in_mem_results.push_back(std::move(res));
        }
        const auto t_q_im1 = std::chrono::high_resolution_clock::now();
        const double in_mem_sec = std::chrono::duration<double>(t_q_im1 - t_q_im0).count();
        const double in_mem_qps = static_cast<double>(num_queries) / in_mem_sec;
        const auto in_mem_stats = compute_latency_stats(in_mem_latencies);

        // Mmap queries
        std::vector<double> mmap_latencies;
        mmap_latencies.reserve(num_queries);
        std::vector<std::vector<SearchResult>> mmap_results;
        mmap_results.reserve(num_queries);

        const auto t_q_mm0 = std::chrono::high_resolution_clock::now();
        for (size_t q = 0; q < num_queries; ++q) {
            std::span<const float> query(&queries[q * dimension], dimension);
            const auto t0 = std::chrono::high_resolution_clock::now();
            auto res = mmap_flat.search(query, k);
            const auto t1 = std::chrono::high_resolution_clock::now();
            mmap_latencies.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
            mmap_results.push_back(std::move(res));
        }
        const auto t_q_mm1 = std::chrono::high_resolution_clock::now();
        const double mmap_sec = std::chrono::duration<double>(t_q_mm1 - t_q_mm0).count();
        const double mmap_qps = static_cast<double>(num_queries) / mmap_sec;
        const auto mmap_stats = compute_latency_stats(mmap_latencies);

        // Parity
        bool match = true;
        for (size_t q = 0; q < num_queries; ++q) {
            if (in_mem_results[q].size() != mmap_results[q].size()) { match = false; break; }
            for (size_t i = 0; i < in_mem_results[q].size(); ++i) {
                if (in_mem_results[q][i].id != mmap_results[q][i].id) { match = false; break; }
            }
        }

        results.push_back({
            .index_name = "FlatIndex (FP32)",
            .file_size_mb = file_mb,
            .save_time_ms = save_ms,
            .save_throughput_mb_s = save_mb_s,
            .heap_load_time_ms = load_ms,
            .heap_load_throughput_mb_s = load_mb_s,
            .mmap_load_time_us = mmap_us,
            .startup_speedup = (load_ms * 1000.0) / std::max(mmap_us, 0.1),
            .in_memory_qps = in_mem_qps,
            .in_memory_p50_us = in_mem_stats.p50_us,
            .in_memory_p99_us = in_mem_stats.p99_us,
            .mmap_qps = mmap_qps,
            .mmap_p50_us = mmap_stats.p50_us,
            .mmap_p99_us = mmap_stats.p99_us,
            .mmap_vs_heap_qps_ratio = mmap_qps / in_mem_qps,
            .parity_match = match
        });
    }

    // -------------------------------------------------------------------------
    // 2. HnswIndex
    // -------------------------------------------------------------------------
    {
        std::cout << "\n>>> Building and benchmarking HnswIndex (M=16, efC=100)...\n";
        HnswConfig config{
            .m = 16,
            .max_m0 = 32,
            .ef_construction = 100,
            .ef_search = 64,
            .alpha = 1.0f,
            .random_seed = 42
        };
        HnswIndex hnsw_index(dimension, MetricType::L2, config);
        hnsw_index.add_batch(ids, data);

        const auto file_path = temp_dir / "bench_hnsw.bin";

        // Save
        const auto t_save0 = std::chrono::high_resolution_clock::now();
        save_index(hnsw_index, file_path);
        const auto t_save1 = std::chrono::high_resolution_clock::now();

        const size_t file_bytes = std::filesystem::file_size(file_path);
        const double file_mb = static_cast<double>(file_bytes) / (1024.0 * 1024.0);
        const double save_ms = std::chrono::duration<double, std::milli>(t_save1 - t_save0).count();
        const double save_mb_s = file_mb / (save_ms / 1000.0);

        // Heap load
        const auto t_load0 = std::chrono::high_resolution_clock::now();
        HnswIndex loaded_hnsw = load_hnsw_index(file_path);
        const auto t_load1 = std::chrono::high_resolution_clock::now();
        const double load_ms = std::chrono::duration<double, std::milli>(t_load1 - t_load0).count();
        const double load_mb_s = file_mb / (load_ms / 1000.0);

        // Mmap load
        const auto t_mmap0 = std::chrono::high_resolution_clock::now();
        MmapHnswIndex mmap_hnsw(file_path);
        const auto t_mmap1 = std::chrono::high_resolution_clock::now();
        const double mmap_us = std::chrono::duration<double, std::micro>(t_mmap1 - t_mmap0).count();

        // In-memory queries
        std::vector<double> in_mem_latencies;
        in_mem_latencies.reserve(num_queries);
        std::vector<std::vector<SearchResult>> in_mem_results;
        in_mem_results.reserve(num_queries);

        const auto t_q_im0 = std::chrono::high_resolution_clock::now();
        for (size_t q = 0; q < num_queries; ++q) {
            std::span<const float> query(&queries[q * dimension], dimension);
            const auto t0 = std::chrono::high_resolution_clock::now();
            auto res = loaded_hnsw.search(query, k);
            const auto t1 = std::chrono::high_resolution_clock::now();
            in_mem_latencies.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
            in_mem_results.push_back(std::move(res));
        }
        const auto t_q_im1 = std::chrono::high_resolution_clock::now();
        const double in_mem_sec = std::chrono::duration<double>(t_q_im1 - t_q_im0).count();
        const double in_mem_qps = static_cast<double>(num_queries) / in_mem_sec;
        const auto in_mem_stats = compute_latency_stats(in_mem_latencies);

        // Mmap queries
        std::vector<double> mmap_latencies;
        mmap_latencies.reserve(num_queries);
        std::vector<std::vector<SearchResult>> mmap_results;
        mmap_results.reserve(num_queries);

        const auto t_q_mm0 = std::chrono::high_resolution_clock::now();
        for (size_t q = 0; q < num_queries; ++q) {
            std::span<const float> query(&queries[q * dimension], dimension);
            const auto t0 = std::chrono::high_resolution_clock::now();
            auto res = mmap_hnsw.search(query, k);
            const auto t1 = std::chrono::high_resolution_clock::now();
            mmap_latencies.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
            mmap_results.push_back(std::move(res));
        }
        const auto t_q_mm1 = std::chrono::high_resolution_clock::now();
        const double mmap_sec = std::chrono::duration<double>(t_q_mm1 - t_q_mm0).count();
        const double mmap_qps = static_cast<double>(num_queries) / mmap_sec;
        const auto mmap_stats = compute_latency_stats(mmap_latencies);

        // Parity
        bool match = true;
        for (size_t q = 0; q < num_queries; ++q) {
            if (in_mem_results[q].size() != mmap_results[q].size()) { match = false; break; }
            for (size_t i = 0; i < in_mem_results[q].size(); ++i) {
                if (in_mem_results[q][i].id != mmap_results[q][i].id) { match = false; break; }
            }
        }

        results.push_back({
            .index_name = "HnswIndex (FP32 Graph)",
            .file_size_mb = file_mb,
            .save_time_ms = save_ms,
            .save_throughput_mb_s = save_mb_s,
            .heap_load_time_ms = load_ms,
            .heap_load_throughput_mb_s = load_mb_s,
            .mmap_load_time_us = mmap_us,
            .startup_speedup = (load_ms * 1000.0) / std::max(mmap_us, 0.1),
            .in_memory_qps = in_mem_qps,
            .in_memory_p50_us = in_mem_stats.p50_us,
            .in_memory_p99_us = in_mem_stats.p99_us,
            .mmap_qps = mmap_qps,
            .mmap_p50_us = mmap_stats.p50_us,
            .mmap_p99_us = mmap_stats.p99_us,
            .mmap_vs_heap_qps_ratio = mmap_qps / in_mem_qps,
            .parity_match = match
        });
    }

    // -------------------------------------------------------------------------
    // 3. FlatIndexSQ8
    // -------------------------------------------------------------------------
    {
        std::cout << "\n>>> Benchmarking FlatIndexSQ8 (Quantized Linear Scan)...\n";
        FlatIndexSQ8 flat_sq8(dimension, MetricType::L2);
        flat_sq8.add_batch(ids, data);

        const auto file_path = temp_dir / "bench_flat_sq8.bin";

        // Save
        const auto t_save0 = std::chrono::high_resolution_clock::now();
        save_index(flat_sq8, file_path);
        const auto t_save1 = std::chrono::high_resolution_clock::now();

        const size_t file_bytes = std::filesystem::file_size(file_path);
        const double file_mb = static_cast<double>(file_bytes) / (1024.0 * 1024.0);
        const double save_ms = std::chrono::duration<double, std::milli>(t_save1 - t_save0).count();
        const double save_mb_s = file_mb / (save_ms / 1000.0);

        // Heap load
        const auto t_load0 = std::chrono::high_resolution_clock::now();
        FlatIndexSQ8 loaded_sq8 = load_flat_index_sq8(file_path);
        const auto t_load1 = std::chrono::high_resolution_clock::now();
        const double load_ms = std::chrono::duration<double, std::milli>(t_load1 - t_load0).count();
        const double load_mb_s = file_mb / (load_ms / 1000.0);

        // Mmap load
        const auto t_mmap0 = std::chrono::high_resolution_clock::now();
        MmapFlatIndexSQ8 mmap_sq8(file_path);
        const auto t_mmap1 = std::chrono::high_resolution_clock::now();
        const double mmap_us = std::chrono::duration<double, std::micro>(t_mmap1 - t_mmap0).count();

        // In-memory queries
        std::vector<double> in_mem_latencies;
        in_mem_latencies.reserve(num_queries);
        std::vector<std::vector<SearchResult>> in_mem_results;
        in_mem_results.reserve(num_queries);

        const auto t_q_im0 = std::chrono::high_resolution_clock::now();
        for (size_t q = 0; q < num_queries; ++q) {
            std::span<const float> query(&queries[q * dimension], dimension);
            const auto t0 = std::chrono::high_resolution_clock::now();
            auto res = loaded_sq8.search(query, k);
            const auto t1 = std::chrono::high_resolution_clock::now();
            in_mem_latencies.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
            in_mem_results.push_back(std::move(res));
        }
        const auto t_q_im1 = std::chrono::high_resolution_clock::now();
        const double in_mem_sec = std::chrono::duration<double>(t_q_im1 - t_q_im0).count();
        const double in_mem_qps = static_cast<double>(num_queries) / in_mem_sec;
        const auto in_mem_stats = compute_latency_stats(in_mem_latencies);

        // Mmap queries
        std::vector<double> mmap_latencies;
        mmap_latencies.reserve(num_queries);
        std::vector<std::vector<SearchResult>> mmap_results;
        mmap_results.reserve(num_queries);

        const auto t_q_mm0 = std::chrono::high_resolution_clock::now();
        for (size_t q = 0; q < num_queries; ++q) {
            std::span<const float> query(&queries[q * dimension], dimension);
            const auto t0 = std::chrono::high_resolution_clock::now();
            auto res = mmap_sq8.search(query, k);
            const auto t1 = std::chrono::high_resolution_clock::now();
            mmap_latencies.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
            mmap_results.push_back(std::move(res));
        }
        const auto t_q_mm1 = std::chrono::high_resolution_clock::now();
        const double mmap_sec = std::chrono::duration<double>(t_q_mm1 - t_q_mm0).count();
        const double mmap_qps = static_cast<double>(num_queries) / mmap_sec;
        const auto mmap_stats = compute_latency_stats(mmap_latencies);

        // Parity
        bool match = true;
        for (size_t q = 0; q < num_queries; ++q) {
            if (in_mem_results[q].size() != mmap_results[q].size()) { match = false; break; }
            for (size_t i = 0; i < in_mem_results[q].size(); ++i) {
                if (in_mem_results[q][i].id != mmap_results[q][i].id) { match = false; break; }
            }
        }

        results.push_back({
            .index_name = "FlatIndexSQ8 (INT8)",
            .file_size_mb = file_mb,
            .save_time_ms = save_ms,
            .save_throughput_mb_s = save_mb_s,
            .heap_load_time_ms = load_ms,
            .heap_load_throughput_mb_s = load_mb_s,
            .mmap_load_time_us = mmap_us,
            .startup_speedup = (load_ms * 1000.0) / std::max(mmap_us, 0.1),
            .in_memory_qps = in_mem_qps,
            .in_memory_p50_us = in_mem_stats.p50_us,
            .in_memory_p99_us = in_mem_stats.p99_us,
            .mmap_qps = mmap_qps,
            .mmap_p50_us = mmap_stats.p50_us,
            .mmap_p99_us = mmap_stats.p99_us,
            .mmap_vs_heap_qps_ratio = mmap_qps / in_mem_qps,
            .parity_match = match
        });
    }

    // -------------------------------------------------------------------------
    // 4. HnswIndexSQ8
    // -------------------------------------------------------------------------
    {
        std::cout << "\n>>> Building and benchmarking HnswIndexSQ8 (Quantized Graph)...\n";
        HnswConfig config{
            .m = 16,
            .max_m0 = 32,
            .ef_construction = 100,
            .ef_search = 64,
            .alpha = 1.0f,
            .random_seed = 42
        };
        HnswIndexSQ8 hnsw_sq8(dimension, MetricType::L2, config);
        hnsw_sq8.add_batch(ids, data);

        const auto file_path = temp_dir / "bench_hnsw_sq8.bin";

        // Save
        const auto t_save0 = std::chrono::high_resolution_clock::now();
        save_index(hnsw_sq8, file_path);
        const auto t_save1 = std::chrono::high_resolution_clock::now();

        const size_t file_bytes = std::filesystem::file_size(file_path);
        const double file_mb = static_cast<double>(file_bytes) / (1024.0 * 1024.0);
        const double save_ms = std::chrono::duration<double, std::milli>(t_save1 - t_save0).count();
        const double save_mb_s = file_mb / (save_ms / 1000.0);

        // Heap load
        const auto t_load0 = std::chrono::high_resolution_clock::now();
        HnswIndexSQ8 loaded_sq8 = load_hnsw_index_sq8(file_path);
        const auto t_load1 = std::chrono::high_resolution_clock::now();
        const double load_ms = std::chrono::duration<double, std::milli>(t_load1 - t_load0).count();
        const double load_mb_s = file_mb / (load_ms / 1000.0);

        // Mmap load
        const auto t_mmap0 = std::chrono::high_resolution_clock::now();
        MmapHnswIndexSQ8 mmap_sq8(file_path);
        const auto t_mmap1 = std::chrono::high_resolution_clock::now();
        const double mmap_us = std::chrono::duration<double, std::micro>(t_mmap1 - t_mmap0).count();

        // In-memory queries
        std::vector<double> in_mem_latencies;
        in_mem_latencies.reserve(num_queries);
        std::vector<std::vector<SearchResult>> in_mem_results;
        in_mem_results.reserve(num_queries);

        const auto t_q_im0 = std::chrono::high_resolution_clock::now();
        for (size_t q = 0; q < num_queries; ++q) {
            std::span<const float> query(&queries[q * dimension], dimension);
            const auto t0 = std::chrono::high_resolution_clock::now();
            auto res = loaded_sq8.search(query, k);
            const auto t1 = std::chrono::high_resolution_clock::now();
            in_mem_latencies.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
            in_mem_results.push_back(std::move(res));
        }
        const auto t_q_im1 = std::chrono::high_resolution_clock::now();
        const double in_mem_sec = std::chrono::duration<double>(t_q_im1 - t_q_im0).count();
        const double in_mem_qps = static_cast<double>(num_queries) / in_mem_sec;
        const auto in_mem_stats = compute_latency_stats(in_mem_latencies);

        // Mmap queries
        std::vector<double> mmap_latencies;
        mmap_latencies.reserve(num_queries);
        std::vector<std::vector<SearchResult>> mmap_results;
        mmap_results.reserve(num_queries);

        const auto t_q_mm0 = std::chrono::high_resolution_clock::now();
        for (size_t q = 0; q < num_queries; ++q) {
            std::span<const float> query(&queries[q * dimension], dimension);
            const auto t0 = std::chrono::high_resolution_clock::now();
            auto res = mmap_sq8.search(query, k);
            const auto t1 = std::chrono::high_resolution_clock::now();
            mmap_latencies.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
            mmap_results.push_back(std::move(res));
        }
        const auto t_q_mm1 = std::chrono::high_resolution_clock::now();
        const double mmap_sec = std::chrono::duration<double>(t_q_mm1 - t_q_mm0).count();
        const double mmap_qps = static_cast<double>(num_queries) / mmap_sec;
        const auto mmap_stats = compute_latency_stats(mmap_latencies);

        // Parity
        bool match = true;
        for (size_t q = 0; q < num_queries; ++q) {
            if (in_mem_results[q].size() != mmap_results[q].size()) { match = false; break; }
            for (size_t i = 0; i < in_mem_results[q].size(); ++i) {
                if (in_mem_results[q][i].id != mmap_results[q][i].id) { match = false; break; }
            }
        }

        results.push_back({
            .index_name = "HnswIndexSQ8 (INT8 Graph)",
            .file_size_mb = file_mb,
            .save_time_ms = save_ms,
            .save_throughput_mb_s = save_mb_s,
            .heap_load_time_ms = load_ms,
            .heap_load_throughput_mb_s = load_mb_s,
            .mmap_load_time_us = mmap_us,
            .startup_speedup = (load_ms * 1000.0) / std::max(mmap_us, 0.1),
            .in_memory_qps = in_mem_qps,
            .in_memory_p50_us = in_mem_stats.p50_us,
            .in_memory_p99_us = in_mem_stats.p99_us,
            .mmap_qps = mmap_qps,
            .mmap_p50_us = mmap_stats.p50_us,
            .mmap_p99_us = mmap_stats.p99_us,
            .mmap_vs_heap_qps_ratio = mmap_qps / in_mem_qps,
            .parity_match = match
        });
    }

    // -------------------------------------------------------------------------
    // Output Formatted Benchmark Tables
    // -------------------------------------------------------------------------
    std::cout << "\n=================================================================================================\n";
    std::cout << "                               BENCHMARK RESULTS SUMMARY TABLE                                   \n";
    std::cout << "=================================================================================================\n";

    std::cout << "\n--- 1. Persistence & Startup Performance ---\n";
    std::cout << std::left << std::setw(28) << "Index Type"
              << std::right << std::setw(12) << "Size (MB)"
              << std::setw(14) << "Save (ms)"
              << std::setw(14) << "Save (MB/s)"
              << std::setw(14) << "Heap (ms)"
              << std::setw(14) << "Mmap (us)"
              << std::setw(16) << "Mmap Speedup"
              << "\n";
    std::cout << std::string(112, '-') << "\n";

    for (const auto& r : results) {
        std::cout << std::left << std::setw(28) << r.index_name
                  << std::right << std::fixed << std::setprecision(2)
                  << std::setw(12) << r.file_size_mb
                  << std::setw(14) << r.save_time_ms
                  << std::setw(14) << r.save_throughput_mb_s
                  << std::setw(14) << r.heap_load_time_ms
                  << std::setw(14) << r.mmap_load_time_us
                  << std::setw(15) << r.startup_speedup << "x"
                  << "\n";
    }

    std::cout << "\n--- 2. Search Query Throughput, Latency & Zero-Copy Parity ---\n";
    std::cout << std::left << std::setw(28) << "Index Type"
              << std::right << std::setw(14) << "In-Mem (QPS)"
              << std::setw(14) << "Mmap (QPS)"
              << std::setw(16) << "In-Mem P50 (us)"
              << std::setw(16) << "Mmap P50 (us)"
              << std::setw(16) << "Mmap/InMem"
              << std::setw(14) << "Parity"
              << "\n";
    std::cout << std::string(118, '-') << "\n";

    for (const auto& r : results) {
        std::cout << std::left << std::setw(28) << r.index_name
                  << std::right << std::fixed << std::setprecision(1)
                  << std::setw(14) << r.in_memory_qps
                  << std::setw(14) << r.mmap_qps
                  << std::setw(16) << r.in_memory_p50_us
                  << std::setw(16) << r.mmap_p50_us
                  << std::setprecision(2)
                  << std::setw(15) << (r.mmap_vs_heap_qps_ratio * 100.0) << "%"
                  << std::setw(14) << (r.parity_match ? "100% MATCH" : "FAIL")
                  << "\n";
    }
    std::cout << "=================================================================================================\n\n";
}

} // namespace hnsw::bench

int main() {
    hnsw::bench::run_serialization_benchmarks();
    return 0;
}
