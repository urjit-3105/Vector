#include "hnsw/distance.hpp"
#include "hnsw/synthetic.hpp"

#include <chrono>
#include <iostream>
#include <iomanip>
#include <vector>
#include <numeric>
#include <sstream>

namespace hnsw::bench {

inline std::string format_speedup(double baseline_ns, double opt_ns) {
    if (opt_ns <= 0.0) return "N/A";
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(2) << (baseline_ns / opt_ns) << "x";
    return oss.str();
}

struct BenchMetric {
    double ns_per_vector;       // effective latency per single vector distance comparison
    double ns_per_batch;        // latency per batch of 4 vector distance comparisons
    double m_vecs_per_sec;      // throughput in million vectors evaluated / second
    double gflops;              // effective GFLOPS
};

template <typename Func1to1>
BenchMetric benchmark_1to1_quad(
    Func1to1&& func,
    const float* q,
    const float* b0,
    const float* b1,
    const float* b2,
    const float* b3,
    size_t dim,
    size_t flops_per_dim,
    size_t iterations = 100000
) {
    alignas(64) float dists[4] = {0.0f};

    // Warmup
    for (size_t i = 0; i < 2000; ++i) {
        dists[0] = func(q, b0, dim);
        dists[1] = func(q, b1, dim);
        dists[2] = func(q, b2, dim);
        dists[3] = func(q, b3, dim);
    }

    const auto start = std::chrono::high_resolution_clock::now();
    for (size_t i = 0; i < iterations; ++i) {
        dists[0] = func(q, b0, dim);
        dists[1] = func(q, b1, dim);
        dists[2] = func(q, b2, dim);
        dists[3] = func(q, b3, dim);
    }
    const auto end = std::chrono::high_resolution_clock::now();

    const double total_ns = static_cast<double>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count()
    );
    const double ns_per_batch = total_ns / static_cast<double>(iterations);
    const double ns_per_vector = ns_per_batch / 4.0;
    const double m_vecs_per_sec = (1.0e9 / ns_per_vector) / 1.0e6;
    const double gflops = (static_cast<double>(dim * flops_per_dim) / ns_per_vector);

    if (dists[0] == 1234567.0f) {
        std::cout << "dists: " << dists[0] << "\n";
    }

    return {ns_per_vector, ns_per_batch, m_vecs_per_sec, gflops};
}

template <typename Func1to4>
BenchMetric benchmark_1to4_batch(
    Func1to4&& func,
    const float* q,
    const float* b0,
    const float* b1,
    const float* b2,
    const float* b3,
    size_t dim,
    size_t flops_per_dim,
    size_t iterations = 100000
) {
    alignas(64) float dists[4] = {0.0f};

    // Warmup
    for (size_t i = 0; i < 2000; ++i) {
        func(q, b0, b1, b2, b3, dim, dists);
    }

    const auto start = std::chrono::high_resolution_clock::now();
    for (size_t i = 0; i < iterations; ++i) {
        func(q, b0, b1, b2, b3, dim, dists);
    }
    const auto end = std::chrono::high_resolution_clock::now();

    const double total_ns = static_cast<double>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count()
    );
    const double ns_per_batch = total_ns / static_cast<double>(iterations);
    const double ns_per_vector = ns_per_batch / 4.0;
    const double m_vecs_per_sec = (1.0e9 / ns_per_vector) / 1.0e6;
    const double gflops = (static_cast<double>(dim * flops_per_dim) / ns_per_vector);

    if (dists[0] == 1234567.0f) {
        std::cout << "dists: " << dists[0] << "\n";
    }

    return {ns_per_vector, ns_per_batch, m_vecs_per_sec, gflops};
}

void print_benchmark_row(
    const std::string& kernel,
    size_t dim,
    const std::string& mode,
    const std::string& impl,
    const BenchMetric& m,
    const std::string& speedup_scalar,
    const std::string& batch_gain
) {
    std::cout << std::left
              << std::setw(8)  << kernel
              << std::setw(6)  << dim
              << std::setw(8)  << mode
              << std::setw(11) << impl
              << std::setw(14) << std::fixed << std::setprecision(2) << m.ns_per_vector
              << std::setw(13) << std::fixed << std::setprecision(2) << m.ns_per_batch
              << std::setw(16) << std::fixed << std::setprecision(2) << m.m_vecs_per_sec
              << std::setw(12) << std::fixed << std::setprecision(2) << m.gflops
              << std::setw(12) << speedup_scalar
              << std::setw(10) << batch_gain
              << "\n";
}

void run_benchmarks() {
    std::cout << "\n====================================================================================================\n";
    std::cout << "                 DISTANCE KERNEL MICROBENCHMARK: 1-to-1 vs. 1-to-4 BATCH KERNELS                    \n";
    std::cout << "====================================================================================================\n";
    std::cout << std::left
              << std::setw(8)  << "Kernel"
              << std::setw(6)  << "Dim"
              << std::setw(8)  << "Mode"
              << std::setw(11) << "Impl"
              << std::setw(14) << "Lat (ns/vec)"
              << std::setw(13) << "Batch (ns)"
              << std::setw(16) << "Throughput(M/s)"
              << std::setw(12) << "GFLOPS"
              << std::setw(12) << "Speedup"
              << std::setw(10) << "1v4 Gain"
              << "\n";
    std::cout << "----------------------------------------------------------------------------------------------------\n";

    // Benchmarking both standard and odd / non-multiple-of-32 dimensions
    const std::vector<size_t> dims = {64, 65, 128, 300, 768, 1536};
    SyntheticVectorGenerator gen(42);

    const SimdLevel supported = detect_supported_simd();
    const bool has_avx2 = (supported == SimdLevel::AVX2 || supported == SimdLevel::AVX512);
    const bool has_avx512 = (supported == SimdLevel::AVX512);

    for (size_t dim : dims) {
        auto q  = gen.generate_uniform(1, dim, -1.0f, 1.0f);
        auto b0 = gen.generate_uniform(1, dim, -1.0f, 1.0f);
        auto b1 = gen.generate_uniform(1, dim, -1.0f, 1.0f);
        auto b2 = gen.generate_uniform(1, dim, -1.0f, 1.0f);
        auto b3 = gen.generate_uniform(1, dim, -1.0f, 1.0f);

        const float* q_ptr  = q.data();
        const float* b0_ptr = b0.data();
        const float* b1_ptr = b1.data();
        const float* b2_ptr = b2.data();
        const float* b3_ptr = b3.data();

        // ---------------------------------------------------------------------
        // L2 Squared Distance (2 FLOPs per dim)
        // ---------------------------------------------------------------------
        auto l2_1to1_scalar = benchmark_1to1_quad(l2_squared_scalar_kernel, q_ptr, b0_ptr, b1_ptr, b2_ptr, b3_ptr, dim, 2);
        auto l2_1to4_scalar = benchmark_1to4_batch(l2_squared_1to4_scalar_kernel, q_ptr, b0_ptr, b1_ptr, b2_ptr, b3_ptr, dim, 2);
        const double base_l2 = l2_1to1_scalar.ns_per_vector;
        print_benchmark_row("L2", dim, "1-to-1", "Scalar",  l2_1to1_scalar, "1.00x", "-");
        print_benchmark_row("L2", dim, "1-to-4", "Scalar",  l2_1to4_scalar, format_speedup(base_l2, l2_1to4_scalar.ns_per_vector), format_speedup(l2_1to1_scalar.ns_per_vector, l2_1to4_scalar.ns_per_vector));

        if (has_avx2) {
            auto l2_1to1_avx2 = benchmark_1to1_quad(l2_squared_avx2_kernel, q_ptr, b0_ptr, b1_ptr, b2_ptr, b3_ptr, dim, 2);
            auto l2_1to4_avx2 = benchmark_1to4_batch(l2_squared_1to4_avx2_kernel, q_ptr, b0_ptr, b1_ptr, b2_ptr, b3_ptr, dim, 2);
            print_benchmark_row("L2", dim, "1-to-1", "AVX2", l2_1to1_avx2, format_speedup(base_l2, l2_1to1_avx2.ns_per_vector), "-");
            print_benchmark_row("L2", dim, "1-to-4", "AVX2", l2_1to4_avx2, format_speedup(base_l2, l2_1to4_avx2.ns_per_vector), format_speedup(l2_1to1_avx2.ns_per_vector, l2_1to4_avx2.ns_per_vector));
        }

        if (has_avx512) {
            auto l2_1to1_avx512 = benchmark_1to1_quad(l2_squared_avx512_kernel, q_ptr, b0_ptr, b1_ptr, b2_ptr, b3_ptr, dim, 2);
            auto l2_1to4_avx512 = benchmark_1to4_batch(l2_squared_1to4_avx512_kernel, q_ptr, b0_ptr, b1_ptr, b2_ptr, b3_ptr, dim, 2);
            print_benchmark_row("L2", dim, "1-to-1", "AVX-512", l2_1to1_avx512, format_speedup(base_l2, l2_1to1_avx512.ns_per_vector), "-");
            print_benchmark_row("L2", dim, "1-to-4", "AVX-512", l2_1to4_avx512, format_speedup(base_l2, l2_1to4_avx512.ns_per_vector), format_speedup(l2_1to1_avx512.ns_per_vector, l2_1to4_avx512.ns_per_vector));
        }

        std::cout << "  - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -\n";

        // ---------------------------------------------------------------------
        // Dot Product (2 FLOPs per dim)
        // ---------------------------------------------------------------------
        auto dot_1to1_scalar = benchmark_1to1_quad(dot_product_scalar_kernel, q_ptr, b0_ptr, b1_ptr, b2_ptr, b3_ptr, dim, 2);
        auto dot_1to4_scalar = benchmark_1to4_batch(dot_product_1to4_scalar_kernel, q_ptr, b0_ptr, b1_ptr, b2_ptr, b3_ptr, dim, 2);
        const double base_dot = dot_1to1_scalar.ns_per_vector;
        print_benchmark_row("Dot", dim, "1-to-1", "Scalar",  dot_1to1_scalar, "1.00x", "-");
        print_benchmark_row("Dot", dim, "1-to-4", "Scalar",  dot_1to4_scalar, format_speedup(base_dot, dot_1to4_scalar.ns_per_vector), format_speedup(dot_1to1_scalar.ns_per_vector, dot_1to4_scalar.ns_per_vector));

        if (has_avx2) {
            auto dot_1to1_avx2 = benchmark_1to1_quad(dot_product_avx2_kernel, q_ptr, b0_ptr, b1_ptr, b2_ptr, b3_ptr, dim, 2);
            auto dot_1to4_avx2 = benchmark_1to4_batch(dot_product_1to4_avx2_kernel, q_ptr, b0_ptr, b1_ptr, b2_ptr, b3_ptr, dim, 2);
            print_benchmark_row("Dot", dim, "1-to-1", "AVX2", dot_1to1_avx2, format_speedup(base_dot, dot_1to1_avx2.ns_per_vector), "-");
            print_benchmark_row("Dot", dim, "1-to-4", "AVX2", dot_1to4_avx2, format_speedup(base_dot, dot_1to4_avx2.ns_per_vector), format_speedup(dot_1to1_avx2.ns_per_vector, dot_1to4_avx2.ns_per_vector));
        }

        if (has_avx512) {
            auto dot_1to1_avx512 = benchmark_1to1_quad(dot_product_avx512_kernel, q_ptr, b0_ptr, b1_ptr, b2_ptr, b3_ptr, dim, 2);
            auto dot_1to4_avx512 = benchmark_1to4_batch(dot_product_1to4_avx512_kernel, q_ptr, b0_ptr, b1_ptr, b2_ptr, b3_ptr, dim, 2);
            print_benchmark_row("Dot", dim, "1-to-1", "AVX-512", dot_1to1_avx512, format_speedup(base_dot, dot_1to1_avx512.ns_per_vector), "-");
            print_benchmark_row("Dot", dim, "1-to-4", "AVX-512", dot_1to4_avx512, format_speedup(base_dot, dot_1to4_avx512.ns_per_vector), format_speedup(dot_1to1_avx512.ns_per_vector, dot_1to4_avx512.ns_per_vector));
        }

        std::cout << "  - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -\n";

        // ---------------------------------------------------------------------
        // Cosine Distance (6 FLOPs per dim)
        // ---------------------------------------------------------------------
        auto cos_1to1_scalar = benchmark_1to1_quad(cosine_distance_scalar_kernel, q_ptr, b0_ptr, b1_ptr, b2_ptr, b3_ptr, dim, 6);
        auto cos_1to4_scalar = benchmark_1to4_batch(cosine_distance_1to4_scalar_kernel, q_ptr, b0_ptr, b1_ptr, b2_ptr, b3_ptr, dim, 6);
        const double base_cos = cos_1to1_scalar.ns_per_vector;
        print_benchmark_row("Cosine", dim, "1-to-1", "Scalar",  cos_1to1_scalar, "1.00x", "-");
        print_benchmark_row("Cosine", dim, "1-to-4", "Scalar",  cos_1to4_scalar, format_speedup(base_cos, cos_1to4_scalar.ns_per_vector), format_speedup(cos_1to1_scalar.ns_per_vector, cos_1to4_scalar.ns_per_vector));

        if (has_avx2) {
            auto cos_1to1_avx2 = benchmark_1to1_quad(cosine_distance_avx2_kernel, q_ptr, b0_ptr, b1_ptr, b2_ptr, b3_ptr, dim, 6);
            auto cos_1to4_avx2 = benchmark_1to4_batch(cosine_distance_1to4_avx2_kernel, q_ptr, b0_ptr, b1_ptr, b2_ptr, b3_ptr, dim, 6);
            print_benchmark_row("Cosine", dim, "1-to-1", "AVX2", cos_1to1_avx2, format_speedup(base_cos, cos_1to1_avx2.ns_per_vector), "-");
            print_benchmark_row("Cosine", dim, "1-to-4", "AVX2", cos_1to4_avx2, format_speedup(base_cos, cos_1to4_avx2.ns_per_vector), format_speedup(cos_1to1_avx2.ns_per_vector, cos_1to4_avx2.ns_per_vector));
        }

        if (has_avx512) {
            auto cos_1to1_avx512 = benchmark_1to1_quad(cosine_distance_avx512_kernel, q_ptr, b0_ptr, b1_ptr, b2_ptr, b3_ptr, dim, 6);
            auto cos_1to4_avx512 = benchmark_1to4_batch(cosine_distance_1to4_avx512_kernel, q_ptr, b0_ptr, b1_ptr, b2_ptr, b3_ptr, dim, 6);
            print_benchmark_row("Cosine", dim, "1-to-1", "AVX-512", cos_1to1_avx512, format_speedup(base_cos, cos_1to1_avx512.ns_per_vector), "-");
            print_benchmark_row("Cosine", dim, "1-to-4", "AVX-512", cos_1to4_avx512, format_speedup(base_cos, cos_1to4_avx512.ns_per_vector), format_speedup(cos_1to1_avx512.ns_per_vector, cos_1to4_avx512.ns_per_vector));
        }

        std::cout << "----------------------------------------------------------------------------------------------------\n";
    }
}

} // namespace hnsw::bench

int main() {
    hnsw::bench::run_benchmarks();
    return 0;
}
