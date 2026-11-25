#include "hnsw/distance.hpp"
#include "hnsw/synthetic.hpp"

#include <chrono>
#include <iostream>
#include <iomanip>
#include <vector>
#include <numeric>

namespace hnsw::bench {

struct BenchResult {
    double time_ns_per_call;
    double million_ops_per_sec;
    double gflops;
};

template <typename Func>
BenchResult benchmark_kernel(
    Func&& func,
    const float* a,
    const float* b,
    size_t dim,
    size_t flops_per_dim,
    size_t iterations = 200000
) {
    // Warmup
    volatile float sink = 0.0f;
    for (size_t i = 0; i < 10000; ++i) {
        sink = func(a, b, dim);
    }

    const auto start = std::chrono::high_resolution_clock::now();
    for (size_t i = 0; i < iterations; ++i) {
        sink = func(a, b, dim);
    }
    const auto end = std::chrono::high_resolution_clock::now();

    const double total_ns = static_cast<double>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count()
    );
    const double ns_per_call = total_ns / static_cast<double>(iterations);
    const double m_ops_per_sec = (1.0e9 / ns_per_call) / 1.0e6;
    const double gflops = (static_cast<double>(dim * flops_per_dim) / ns_per_call);

    // Prevent compiler dead-code elimination
    if (sink == 1234567.0f) {
        std::cout << "sink: " << sink << "\n";
    }

    return {ns_per_call, m_ops_per_sec, gflops};
}

void run_benchmarks() {
    std::cout << "\n========================================================================================\n";
    std::cout << "                         SIMD DISTANCE KERNEL MICROBENCHMARK                           \n";
    std::cout << "========================================================================================\n";
    std::cout << std::left << std::setw(10) << "Kernel"
              << std::setw(8)  << "Dim"
              << std::setw(12) << "Impl"
              << std::setw(16) << "Latency (ns)"
              << std::setw(18) << "Throughput (M/s)"
              << std::setw(14) << "GFLOPS"
              << std::setw(12) << "Speedup"
              << "\n";
    std::cout << "----------------------------------------------------------------------------------------\n";

    const std::vector<size_t> dims = {64, 128, 768, 1536};
    SyntheticVectorGenerator gen(42);

    for (size_t dim : dims) {
        auto u = gen.generate_uniform(1, dim, -1.0f, 1.0f);
        auto v = gen.generate_uniform(1, dim, -1.0f, 1.0f);

        // --- L2 Squared (2 FLOPs per dim) ---
        auto res_l2_scalar = benchmark_kernel(l2_squared_scalar_kernel, u.data(), v.data(), dim, 2);
        auto res_l2_avx2   = benchmark_kernel(l2_squared_avx2_kernel,   u.data(), v.data(), dim, 2);
        auto res_l2_avx512 = benchmark_kernel(l2_squared_avx512_kernel, u.data(), v.data(), dim, 2);

        std::cout << std::left << std::setw(10) << "L2"
                  << std::setw(8)  << dim
                  << std::setw(12) << "Scalar"
                  << std::setw(16) << std::fixed << std::setprecision(2) << res_l2_scalar.time_ns_per_call
                  << std::setw(18) << std::fixed << std::setprecision(2) << res_l2_scalar.million_ops_per_sec
                  << std::setw(14) << std::fixed << std::setprecision(2) << res_l2_scalar.gflops
                  << std::setw(12) << "1.00x"
                  << "\n";

        std::cout << std::left << std::setw(10) << "L2"
                  << std::setw(8)  << dim
                  << std::setw(12) << "AVX2+FMA"
                  << std::setw(16) << std::fixed << std::setprecision(2) << res_l2_avx2.time_ns_per_call
                  << std::setw(18) << std::fixed << std::setprecision(2) << res_l2_avx2.million_ops_per_sec
                  << std::setw(14) << std::fixed << std::setprecision(2) << res_l2_avx2.gflops
                  << std::setw(12) << (std::to_string(res_l2_scalar.time_ns_per_call / res_l2_avx2.time_ns_per_call).substr(0, 4) + "x")
                  << "\n";

        std::cout << std::left << std::setw(10) << "L2"
                  << std::setw(8)  << dim
                  << std::setw(12) << "AVX-512"
                  << std::setw(16) << std::fixed << std::setprecision(2) << res_l2_avx512.time_ns_per_call
                  << std::setw(18) << std::fixed << std::setprecision(2) << res_l2_avx512.million_ops_per_sec
                  << std::setw(14) << std::fixed << std::setprecision(2) << res_l2_avx512.gflops
                  << std::setw(12) << (std::to_string(res_l2_scalar.time_ns_per_call / res_l2_avx512.time_ns_per_call).substr(0, 4) + "x")
                  << "\n";

        // --- Dot Product (2 FLOPs per dim) ---
        auto res_dot_scalar = benchmark_kernel(dot_product_scalar_kernel, u.data(), v.data(), dim, 2);
        auto res_dot_avx2   = benchmark_kernel(dot_product_avx2_kernel,   u.data(), v.data(), dim, 2);
        auto res_dot_avx512 = benchmark_kernel(dot_product_avx512_kernel, u.data(), v.data(), dim, 2);

        std::cout << std::left << std::setw(10) << "Dot"
                  << std::setw(8)  << dim
                  << std::setw(12) << "Scalar"
                  << std::setw(16) << std::fixed << std::setprecision(2) << res_dot_scalar.time_ns_per_call
                  << std::setw(18) << std::fixed << std::setprecision(2) << res_dot_scalar.million_ops_per_sec
                  << std::setw(14) << std::fixed << std::setprecision(2) << res_dot_scalar.gflops
                  << std::setw(12) << "1.00x"
                  << "\n";

        std::cout << std::left << std::setw(10) << "Dot"
                  << std::setw(8)  << dim
                  << std::setw(12) << "AVX2+FMA"
                  << std::setw(16) << std::fixed << std::setprecision(2) << res_dot_avx2.time_ns_per_call
                  << std::setw(18) << std::fixed << std::setprecision(2) << res_dot_avx2.million_ops_per_sec
                  << std::setw(14) << std::fixed << std::setprecision(2) << res_dot_avx2.gflops
                  << std::setw(12) << (std::to_string(res_dot_scalar.time_ns_per_call / res_dot_avx2.time_ns_per_call).substr(0, 4) + "x")
                  << "\n";

        std::cout << std::left << std::setw(10) << "Dot"
                  << std::setw(8)  << dim
                  << std::setw(12) << "AVX-512"
                  << std::setw(16) << std::fixed << std::setprecision(2) << res_dot_avx512.time_ns_per_call
                  << std::setw(18) << std::fixed << std::setprecision(2) << res_dot_avx512.million_ops_per_sec
                  << std::setw(14) << std::fixed << std::setprecision(2) << res_dot_avx512.gflops
                  << std::setw(12) << (std::to_string(res_dot_scalar.time_ns_per_call / res_dot_avx512.time_ns_per_call).substr(0, 4) + "x")
                  << "\n";

        // --- Cosine (6 FLOPs per dim) ---
        auto res_cos_scalar = benchmark_kernel(cosine_distance_scalar_kernel, u.data(), v.data(), dim, 6);
        auto res_cos_avx2   = benchmark_kernel(cosine_distance_avx2_kernel,   u.data(), v.data(), dim, 6);
        auto res_cos_avx512 = benchmark_kernel(cosine_distance_avx512_kernel, u.data(), v.data(), dim, 6);

        std::cout << std::left << std::setw(10) << "Cosine"
                  << std::setw(8)  << dim
                  << std::setw(12) << "Scalar"
                  << std::setw(16) << std::fixed << std::setprecision(2) << res_cos_scalar.time_ns_per_call
                  << std::setw(18) << std::fixed << std::setprecision(2) << res_cos_scalar.million_ops_per_sec
                  << std::setw(14) << std::fixed << std::setprecision(2) << res_cos_scalar.gflops
                  << std::setw(12) << "1.00x"
                  << "\n";

        std::cout << std::left << std::setw(10) << "Cosine"
                  << std::setw(8)  << dim
                  << std::setw(12) << "AVX2+FMA"
                  << std::setw(16) << std::fixed << std::setprecision(2) << res_cos_avx2.time_ns_per_call
                  << std::setw(18) << std::fixed << std::setprecision(2) << res_cos_avx2.million_ops_per_sec
                  << std::setw(14) << std::fixed << std::setprecision(2) << res_cos_avx2.gflops
                  << std::setw(12) << (std::to_string(res_cos_scalar.time_ns_per_call / res_cos_avx2.time_ns_per_call).substr(0, 4) + "x")
                  << "\n";

        std::cout << std::left << std::setw(10) << "Cosine"
                  << std::setw(8)  << dim
                  << std::setw(12) << "AVX-512"
                  << std::setw(16) << std::fixed << std::setprecision(2) << res_cos_avx512.time_ns_per_call
                  << std::setw(18) << std::fixed << std::setprecision(2) << res_cos_avx512.million_ops_per_sec
                  << std::setw(14) << std::fixed << std::setprecision(2) << res_cos_avx512.gflops
                  << std::setw(12) << (std::to_string(res_cos_scalar.time_ns_per_call / res_cos_avx512.time_ns_per_call).substr(0, 4) + "x")
                  << "\n";

        std::cout << "----------------------------------------------------------------------------------------\n";
    }
}

} // namespace hnsw::bench

int main() {
    hnsw::bench::run_benchmarks();
    return 0;
}
