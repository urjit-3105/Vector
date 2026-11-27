#include "hnsw/quantization.hpp"
#include "hnsw/flat_index.hpp"
#include "hnsw/flat_index_sq8.hpp"
#include "hnsw/synthetic.hpp"

#include <chrono>
#include <iostream>
#include <iomanip>
#include <vector>
#include <algorithm>
#include <unordered_set>

namespace hnsw::bench {

void run_memory_reduction_benchmark() {
    std::cout << "\n========================================================================================\n";
    std::cout << "               BENCHMARK 1: MEMORY FOOTPRINT REDUCTION (75% SAVINGS)                    \n";
    std::cout << "========================================================================================\n";

    const size_t num_vectors = 10000;
    const std::vector<size_t> dims = {128, 768, 1536};

    std::cout << std::left << std::setw(10) << "Dim"
              << std::setw(15) << "Vectors"
              << std::setw(20) << "FP32 Buffer (MB)"
              << std::setw(20) << "SQ8 Buffer (MB)"
              << std::setw(20) << "Reduction (%)"
              << "\n";
    std::cout << std::string(85, '-') << "\n";

    for (size_t dim : dims) {
        FlatIndex fp32_idx(dim);
        FlatIndexSQ8 sq8_idx(dim);

        fp32_idx.reserve(num_vectors);
        sq8_idx.reserve(num_vectors);

        const size_t fp32_raw = num_vectors * compute_padded_dimension(dim) * sizeof(float);
        const size_t sq8_raw = sq8_idx.raw_vector_bytes();

        const double fp32_mb = static_cast<double>(fp32_raw) / (1024.0 * 1024.0);
        const double sq8_mb = static_cast<double>(sq8_raw) / (1024.0 * 1024.0);
        const double reduction = (1.0 - (static_cast<double>(sq8_raw) / static_cast<double>(fp32_raw))) * 100.0;

        std::cout << std::left << std::setw(10) << dim
                  << std::setw(15) << num_vectors
                  << std::fixed << std::setprecision(2)
                  << std::setw(20) << fp32_mb
                  << std::setw(20) << sq8_mb
                  << std::setw(20) << reduction
                  << "\n";
    }
    std::cout << "========================================================================================\n";
}

void run_quantization_throughput_benchmark() {
    std::cout << "\n========================================================================================\n";
    std::cout << "          BENCHMARK 2: QUANTIZATION & DEQUANTIZATION THROUGHPUT                         \n";
    std::cout << "========================================================================================\n";

    const size_t num_vectors = 100000;
    const size_t dim = 128;
    SyntheticVectorGenerator gen(42);

    std::cout << "Generating " << num_vectors << " vectors (" << dim << "-dim)...\n";
    auto data = gen.generate_uniform(num_vectors, dim, -1.0f, 1.0f);

    const size_t padded_code_dim = compute_padded_code_dimension(dim);
    std::vector<uint8_t, AlignedAllocator<uint8_t, 64>> codes(num_vectors * padded_code_dim);
    std::vector<float> scales(num_vectors);
    std::vector<float> offsets(num_vectors);
    std::vector<float, AlignedAllocator<float, 64>> dequant_buffer(num_vectors * compute_padded_dimension(dim));

    // Scalar Quantization
    const auto t0 = std::chrono::high_resolution_clock::now();
    for (size_t i = 0; i < num_vectors; ++i) {
        quantize_vector_scalar(
            &data[i * dim],
            &codes[i * padded_code_dim],
            dim,
            scales[i],
            offsets[i]
        );
    }
    const auto t1 = std::chrono::high_resolution_clock::now();
    const double q_scalar_sec = std::chrono::duration<double>(t1 - t0).count();
    const double q_scalar_vec_per_sec = static_cast<double>(num_vectors) / q_scalar_sec;
    const double q_scalar_mb_per_sec = (static_cast<double>(num_vectors * dim * sizeof(float)) / (1024.0 * 1024.0)) / q_scalar_sec;

    // AVX2 Quantization
    const auto t2 = std::chrono::high_resolution_clock::now();
    for (size_t i = 0; i < num_vectors; ++i) {
        quantize_vector_avx2(
            &data[i * dim],
            &codes[i * padded_code_dim],
            dim,
            scales[i],
            offsets[i]
        );
    }
    const auto t3 = std::chrono::high_resolution_clock::now();
    const double q_avx2_sec = std::chrono::duration<double>(t3 - t2).count();
    const double q_avx2_vec_per_sec = static_cast<double>(num_vectors) / q_avx2_sec;
    const double q_avx2_mb_per_sec = (static_cast<double>(num_vectors * dim * sizeof(float)) / (1024.0 * 1024.0)) / q_avx2_sec;

    // Scalar Dequantization
    const auto t4 = std::chrono::high_resolution_clock::now();
    for (size_t i = 0; i < num_vectors; ++i) {
        dequantize_vector_scalar(
            &codes[i * padded_code_dim],
            scales[i],
            offsets[i],
            dim,
            &dequant_buffer[i * dim]
        );
    }
    const auto t5 = std::chrono::high_resolution_clock::now();
    const double deq_scalar_sec = std::chrono::duration<double>(t5 - t4).count();
    const double deq_scalar_vec_per_sec = static_cast<double>(num_vectors) / deq_scalar_sec;
    const double deq_scalar_mb_per_sec = (static_cast<double>(num_vectors * dim * sizeof(float)) / (1024.0 * 1024.0)) / deq_scalar_sec;

    // AVX2 Dequantization
    const auto t6 = std::chrono::high_resolution_clock::now();
    for (size_t i = 0; i < num_vectors; ++i) {
        dequantize_vector_avx2(
            &codes[i * padded_code_dim],
            scales[i],
            offsets[i],
            dim,
            &dequant_buffer[i * dim]
        );
    }
    const auto t7 = std::chrono::high_resolution_clock::now();
    const double deq_avx2_sec = std::chrono::duration<double>(t7 - t6).count();
    const double deq_avx2_vec_per_sec = static_cast<double>(num_vectors) / deq_avx2_sec;
    const double deq_avx2_mb_per_sec = (static_cast<double>(num_vectors * dim * sizeof(float)) / (1024.0 * 1024.0)) / deq_avx2_sec;

    std::cout << "\nThroughput Results (" << num_vectors << " vectors, " << dim << "-dim):\n";
    std::cout << "  Quantization Scalar:    " << std::fixed << std::setprecision(0) << q_scalar_vec_per_sec
              << " vectors/sec (" << std::setprecision(1) << q_scalar_mb_per_sec << " MB/s)\n";
    std::cout << "  Quantization AVX2:      " << std::fixed << std::setprecision(0) << q_avx2_vec_per_sec
              << " vectors/sec (" << std::setprecision(1) << q_avx2_mb_per_sec << " MB/s, "
              << std::setprecision(2) << (q_avx2_vec_per_sec / q_scalar_vec_per_sec) << "x speedup)\n";
    std::cout << "  Dequantization Scalar:  " << std::fixed << std::setprecision(0) << deq_scalar_vec_per_sec
              << " vectors/sec (" << std::setprecision(1) << deq_scalar_mb_per_sec << " MB/s)\n";
    std::cout << "  Dequantization AVX2:    " << std::fixed << std::setprecision(0) << deq_avx2_vec_per_sec
              << " vectors/sec (" << std::setprecision(1) << deq_avx2_mb_per_sec << " MB/s, "
              << std::setprecision(2) << (deq_avx2_vec_per_sec / deq_scalar_vec_per_sec) << "x speedup)\n";
    std::cout << "========================================================================================\n";
}

void run_distance_kernel_benchmark() {
    std::cout << "\n========================================================================================\n";
    std::cout << "          BENCHMARK 3: ASYMMETRIC DISTANCE KERNEL THROUGHPUT VS FP32                    \n";
    std::cout << "========================================================================================\n";

    const size_t num_trials = 2000000;
    const size_t dim = 128;
    SyntheticVectorGenerator gen(101);

    auto q = gen.generate_uniform(1, dim, -1.0f, 1.0f);
    auto c = gen.generate_uniform(1, dim, -1.0f, 1.0f);
    auto qv = quantize_vector(c);

    volatile float sink = 0.0f;

    // 1. FP32 L2 AVX2
    const auto t0 = std::chrono::high_resolution_clock::now();
    for (size_t i = 0; i < num_trials; ++i) {
        sink += l2_squared_avx2_kernel(q.data(), c.data(), dim);
    }
    const auto t1 = std::chrono::high_resolution_clock::now();
    const double fp32_l2_sec = std::chrono::duration<double>(t1 - t0).count();
    const double fp32_l2_mops = (static_cast<double>(num_trials) / fp32_l2_sec) / 1.0e6;

    // 2. SQ8 Asymmetric L2 AVX2
    const auto t2 = std::chrono::high_resolution_clock::now();
    for (size_t i = 0; i < num_trials; ++i) {
        sink += asymmetric_l2_squared_avx2(q.data(), qv.codes.data(), qv.scale, qv.offset, dim);
    }
    const auto t3 = std::chrono::high_resolution_clock::now();
    const double sq8_l2_sec = std::chrono::duration<double>(t3 - t2).count();
    const double sq8_l2_mops = (static_cast<double>(num_trials) / sq8_l2_sec) / 1.0e6;

    // 3. SQ8 Asymmetric L2 1-to-4 Batch AVX2
    float dists4[4];
    const auto t4 = std::chrono::high_resolution_clock::now();
    for (size_t i = 0; i < num_trials / 4; ++i) {
        asymmetric_l2_squared_1to4_avx2(
            q.data(),
            qv.codes.data(), qv.scale, qv.offset,
            qv.codes.data(), qv.scale, qv.offset,
            qv.codes.data(), qv.scale, qv.offset,
            qv.codes.data(), qv.scale, qv.offset,
            dim, dists4
        );
        sink += dists4[0];
    }
    const auto t5 = std::chrono::high_resolution_clock::now();
    const double sq8_b4_sec = std::chrono::duration<double>(t5 - t4).count();
    const double sq8_b4_mops = (static_cast<double>(num_trials) / sq8_b4_sec) / 1.0e6;

    std::cout << "Distance Kernel Throughput (" << dim << "-dim, " << num_trials << " evaluations):\n";
    std::cout << "  FP32 L2 AVX2:              " << std::fixed << std::setprecision(2) << fp32_l2_mops << " M comparisons/sec\n";
    std::cout << "  SQ8 Asym L2 AVX2 (1-to-1): " << std::fixed << std::setprecision(2) << sq8_l2_mops << " M comparisons/sec\n";
    std::cout << "  SQ8 Asym L2 AVX2 (1-to-4): " << std::fixed << std::setprecision(2) << sq8_b4_mops << " M comparisons/sec ("
              << std::setprecision(2) << (sq8_b4_mops / fp32_l2_mops) << "x throughput vs FP32 1-to-1)\n";
    std::cout << "========================================================================================\n";
    (void)sink;
}

void run_search_qps_and_recall_benchmark() {
    std::cout << "\n========================================================================================\n";
    std::cout << "          BENCHMARK 4: SEARCH QPS & RECALL@10 TRADE-OFF (FP32 VS SQ8)                   \n";
    std::cout << "========================================================================================\n";

    const size_t num_vectors = 10000;
    const size_t dim = 128;
    const size_t num_queries = 500;
    const size_t k = 10;
    SyntheticVectorGenerator gen(42);

    std::cout << "Indexing " << num_vectors << " vectors (" << dim << "-dim)...\n";
    auto data = gen.generate_uniform(num_vectors, dim, -1.0f, 1.0f);
    auto queries = gen.generate_uniform(num_queries, dim, -1.0f, 1.0f);

    std::vector<VectorId> ids(num_vectors);
    for (size_t i = 0; i < num_vectors; ++i) {
        ids[i] = static_cast<VectorId>(i + 1);
    }

    FlatIndex fp32_idx(dim, MetricType::L2, SimdLevel::AVX2);
    FlatIndexSQ8 sq8_idx(dim, MetricType::L2, SimdLevel::AVX2);

    fp32_idx.add_batch(ids, data);
    sq8_idx.add_batch(ids, data);

    // FP32 Search Benchmark
    std::vector<double> fp32_latencies;
    fp32_latencies.reserve(num_queries);
    std::vector<std::vector<SearchResult>> fp32_results(num_queries);

    const auto t0 = std::chrono::high_resolution_clock::now();
    for (size_t q = 0; q < num_queries; ++q) {
        std::span<const float> query(&queries[q * dim], dim);
        const auto t_start = std::chrono::high_resolution_clock::now();
        fp32_results[q] = fp32_idx.search(query, k);
        const auto t_end = std::chrono::high_resolution_clock::now();
        fp32_latencies.push_back(std::chrono::duration<double, std::micro>(t_end - t_start).count());
    }
    const auto t1 = std::chrono::high_resolution_clock::now();
    const double fp32_total_sec = std::chrono::duration<double>(t1 - t0).count();
    const double fp32_qps = static_cast<double>(num_queries) / fp32_total_sec;

    // SQ8 Search Benchmark
    std::vector<double> sq8_latencies;
    sq8_latencies.reserve(num_queries);
    std::vector<std::vector<SearchResult>> sq8_results(num_queries);

    const auto t2 = std::chrono::high_resolution_clock::now();
    for (size_t q = 0; q < num_queries; ++q) {
        std::span<const float> query(&queries[q * dim], dim);
        const auto t_start = std::chrono::high_resolution_clock::now();
        sq8_results[q] = sq8_idx.search(query, k);
        const auto t_end = std::chrono::high_resolution_clock::now();
        sq8_latencies.push_back(std::chrono::duration<double, std::micro>(t_end - t_start).count());
    }
    const auto t3 = std::chrono::high_resolution_clock::now();
    const double sq8_total_sec = std::chrono::duration<double>(t3 - t2).count();
    const double sq8_qps = static_cast<double>(num_queries) / sq8_total_sec;

    // Compute Recall@10
    double total_recall = 0.0;
    for (size_t q = 0; q < num_queries; ++q) {
        std::unordered_set<VectorId> gt_set;
        for (const auto& res : fp32_results[q]) {
            gt_set.insert(res.id);
        }
        size_t matches = 0;
        for (const auto& res : sq8_results[q]) {
            if (gt_set.contains(res.id)) {
                matches++;
            }
        }
        total_recall += static_cast<double>(matches) / static_cast<double>(k);
    }
    const double mean_recall = total_recall / static_cast<double>(num_queries);

    std::sort(fp32_latencies.begin(), fp32_latencies.end());
    std::sort(sq8_latencies.begin(), sq8_latencies.end());

    std::cout << "\nPerformance Comparison (10,000 vectors, Top-10 search):\n";
    std::cout << "  FP32 FlatIndex:\n";
    std::cout << "    Throughput:  " << std::fixed << std::setprecision(1) << fp32_qps << " QPS\n";
    std::cout << "    Latency P50: " << std::fixed << std::setprecision(1) << fp32_latencies[num_queries * 50 / 100] << " us\n";
    std::cout << "    Latency P99: " << std::fixed << std::setprecision(1) << fp32_latencies[num_queries * 99 / 100] << " us\n";
    std::cout << "    Vector RAM:  " << std::fixed << std::setprecision(2) << (static_cast<double>(num_vectors * dim * sizeof(float)) / (1024.0 * 1024.0)) << " MB\n";
    std::cout << "    Recall@10:   100.0% (Ground Truth)\n";

    std::cout << "  SQ8 FlatIndex:\n";
    std::cout << "    Throughput:  " << std::fixed << std::setprecision(1) << sq8_qps << " QPS ("
              << std::setprecision(2) << (sq8_qps / fp32_qps) << "x FP32 QPS)\n";
    std::cout << "    Latency P50: " << std::fixed << std::setprecision(1) << sq8_latencies[num_queries * 50 / 100] << " us\n";
    std::cout << "    Latency P99: " << std::fixed << std::setprecision(1) << sq8_latencies[num_queries * 99 / 100] << " us\n";
    std::cout << "    Vector RAM:  " << std::fixed << std::setprecision(2) << (static_cast<double>(sq8_idx.raw_vector_bytes()) / (1024.0 * 1024.0)) << " MB (75% reduction)\n";
    std::cout << "    Recall@10:   " << std::fixed << std::setprecision(2) << (mean_recall * 100.0) << "%\n";
    std::cout << "========================================================================================\n";
}

} // namespace hnsw::bench

int main() {
    hnsw::bench::run_memory_reduction_benchmark();
    hnsw::bench::run_quantization_throughput_benchmark();
    hnsw::bench::run_distance_kernel_benchmark();
    hnsw::bench::run_search_qps_and_recall_benchmark();
    return 0;
}
