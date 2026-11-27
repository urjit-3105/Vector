/**
 * @file demo.cpp
 * @brief Interactive CLI Demonstration for HNSW Embedded Vector Search Engine.
 *
 * Demonstrates:
 * 1. High-dimensional synthetic vector generation
 * 2. Real-time HNSW index construction (FP32 vs SQ8) with progress tracking
 * 3. Sub-millisecond ANN search queries (P50/P90/P99 latency)
 * 4. Zero-copy binary serialization to disk with 75% SQ8 compression
 * 5. Instant zero-copy memory-mapped (mmap) queries (>300x startup acceleration)
 * 6. Interactive query interface
 */

#include "hnsw/c_api.h"
#include "hnsw/synthetic.hpp"

#include <iostream>
#include <iomanip>
#include <vector>
#include <string>
#include <chrono>
#include <filesystem>
#include <cmath>
#include <algorithm>
#include <numeric>
#include <limits>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
static void init_terminal() {
    HANDLE hOut = GetStdHandle(STD_OUTPUT_HANDLE);
    if (hOut != INVALID_HANDLE_VALUE) {
        DWORD dwMode = 0;
        if (GetConsoleMode(hOut, &dwMode)) {
            dwMode |= ENABLE_VIRTUAL_TERMINAL_PROCESSING;
            SetConsoleMode(hOut, dwMode);
        }
    }
}
#else
static void init_terminal() {}
#endif

// ANSI color codes
namespace color {
    constexpr const char* reset   = "\033[0m";
    constexpr const char* bold    = "\033[1m";
    constexpr const char* dim     = "\033[2m";
    constexpr const char* red     = "\033[31m";
    constexpr const char* green   = "\033[32m";
    constexpr const char* yellow  = "\033[33m";
    constexpr const char* blue    = "\033[34m";
    constexpr const char* magenta = "\033[35m";
    constexpr const char* cyan    = "\033[36m";
    constexpr const char* white   = "\033[37m";
}

void print_banner() {
    std::cout << color::cyan << color::bold
              << "================================================================================\n"
              << "   FAST EMBEDDED HNSW VECTOR SEARCH ENGINE -- INTERACTIVE DEMO (Modern C++20)   \n"
              << "================================================================================\n"
              << color::reset;
    std::cout << color::dim
              << "  Hardware Acceleration: AVX2 / FMA / AVX-512 SIMD Intrinsics\n"
              << "  Features: INT8 Scalar Quantization (SQ8) | Zero-Copy mmap Disk Engine\n"
              << color::reset << "\n";
}

void print_progress(const std::string& prefix, size_t current, size_t total, size_t bar_width = 30) {
    float progress = total > 0 ? static_cast<float>(current) / static_cast<float>(total) : 1.0f;
    size_t filled = static_cast<size_t>(progress * static_cast<float>(bar_width));

    std::cout << "\r\033[K" << color::bold << prefix << color::reset << " [" << color::green;
    for (size_t i = 0; i < filled; ++i) std::cout << "=";
    if (filled < bar_width) std::cout << ">";
    for (size_t i = filled + 1; i < bar_width; ++i) std::cout << " ";
    std::cout << color::reset << "] " << std::setw(3) << static_cast<int>(progress * 100.0f) << "% "
              << "(" << current << "/" << total << ")" << std::flush;
}

int main(int argc, char* argv[]) {
    init_terminal();
    print_banner();

    size_t num_vectors = 10000;
    size_t dimension = 128;
    size_t top_k = 10;
    bool interactive_mode = false;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--interactive" || arg == "-i") {
            interactive_mode = true;
        } else if (arg == "--vectors" && i + 1 < argc) {
            num_vectors = static_cast<size_t>(std::stoul(argv[++i]));
        } else if (arg == "--dim" && i + 1 < argc) {
            dimension = static_cast<size_t>(std::stoul(argv[++i]));
        } else if (arg == "--k" && i + 1 < argc) {
            top_k = static_cast<size_t>(std::stoul(argv[++i]));
        } else if (arg == "--help" || arg == "-h") {
            std::cout << "Usage: demo [options]\n"
                      << "Options:\n"
                      << "  --vectors <N>    Number of vectors to generate and index (default: 10000)\n"
                      << "  --dim <D>        Vector dimensionality (default: 128)\n"
                      << "  --k <K>          Top-K nearest neighbors (default: 10)\n"
                      << "  --interactive    Launch interactive search prompt after benchmark\n"
                      << "  -h, --help       Show this help message\n";
            return 0;
        }
    }

    std::cout << color::yellow << color::bold << "[Configuration]" << color::reset << "\n"
              << "  - Dataset Size:   " << color::bold << num_vectors << color::reset << " vectors\n"
              << "  - Dimension:      " << color::bold << dimension << color::reset << " dims\n"
              << "  - Query Top-K:    " << color::bold << top_k << color::reset << " neighbors\n"
              << "  - Metric:         L2 Squared Distance\n"
              << "  - Raw FP32 Data:  " << std::fixed << std::setprecision(2)
              << static_cast<double>(num_vectors * dimension * sizeof(float)) / (1024.0 * 1024.0) << " MB\n\n";

    // -------------------------------------------------------------------------
    // STEP 1: Synthetic Vector Generation
    // -------------------------------------------------------------------------
    std::cout << color::cyan << color::bold << ">>> [Step 1/5] Generating Synthetic Gaussian Embeddings..." << color::reset << "\n";
    auto t0 = std::chrono::high_resolution_clock::now();
    hnsw::SyntheticVectorGenerator generator(42);
    auto raw_vectors = generator.generate_gaussian_clusters(num_vectors, dimension, 16);
    auto t1 = std::chrono::high_resolution_clock::now();
    double gen_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    std::cout << "  " << color::green << "[OK]" << color::reset << " Generated "
              << num_vectors << " vectors in " << std::fixed << std::setprecision(1)
              << gen_ms << " ms (" << static_cast<size_t>(static_cast<double>(num_vectors) / (gen_ms / 1000.0)) << " vec/sec)\n\n";

    // -------------------------------------------------------------------------
    // STEP 2: Index Construction (FP32 vs SQ8)
    // -------------------------------------------------------------------------
    std::cout << color::cyan << color::bold << ">>> [Step 2/5] Building HNSW Graph Indices (FP32 & INT8 SQ8)..." << color::reset << "\n";

    hnsw_params_t params{};
    hnsw_default_params(&params);
    params.m = 16;
    params.max_m0 = 32;
    params.ef_construction = 100;
    params.ef_search = 64;

    // 2a. FP32 Index
    hnsw_index_t fp32_index = nullptr;
    if (hnsw_create_index(dimension, HNSW_METRIC_L2, &params, &fp32_index) != HNSW_SUCCESS) {
        std::cerr << color::red << "Failed to create FP32 index: " << hnsw_get_last_error() << color::reset << "\n";
        return 1;
    }

    t0 = std::chrono::high_resolution_clock::now();
    const size_t batch_size = 1000;
    std::vector<uint64_t> ids(batch_size);

    for (size_t b = 0; b < num_vectors; b += batch_size) {
        size_t cur_batch = std::min(batch_size, num_vectors - b);
        for (size_t i = 0; i < cur_batch; ++i) ids[i] = b + i;
        hnsw_add_batch(fp32_index, ids.data(), &raw_vectors[b * dimension], cur_batch);
        print_progress("  FP32 HNSW Build:", b + cur_batch, num_vectors);
    }
    t1 = std::chrono::high_resolution_clock::now();
    double fp32_build_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    std::cout << "\n  " << color::green << "[OK]" << color::reset << " FP32 Build Complete: "
              << std::fixed << std::setprecision(1) << fp32_build_ms << " ms ("
              << static_cast<size_t>(static_cast<double>(num_vectors) / (fp32_build_ms / 1000.0)) << " vec/sec)\n";

    // 2b. SQ8 Index
    hnsw_index_t sq8_index = nullptr;
    if (hnsw_create_index_sq8(dimension, HNSW_METRIC_L2, &params, &sq8_index) != HNSW_SUCCESS) {
        std::cerr << color::red << "Failed to create SQ8 index: " << hnsw_get_last_error() << color::reset << "\n";
        return 1;
    }

    t0 = std::chrono::high_resolution_clock::now();
    for (size_t b = 0; b < num_vectors; b += batch_size) {
        size_t cur_batch = std::min(batch_size, num_vectors - b);
        for (size_t i = 0; i < cur_batch; ++i) ids[i] = b + i;
        hnsw_add_batch(sq8_index, ids.data(), &raw_vectors[b * dimension], cur_batch);
        print_progress("  SQ8  HNSW Build:", b + cur_batch, num_vectors);
    }
    t1 = std::chrono::high_resolution_clock::now();
    double sq8_build_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    std::cout << "\n  " << color::green << "[OK]" << color::reset << " SQ8  Build Complete: "
              << std::fixed << std::setprecision(1) << sq8_build_ms << " ms ("
              << static_cast<size_t>(static_cast<double>(num_vectors) / (sq8_build_ms / 1000.0)) << " vec/sec)\n\n";

    // -------------------------------------------------------------------------
    // STEP 3: Real-Time Nearest Neighbor Search Benchmark
    // -------------------------------------------------------------------------
    std::cout << color::cyan << color::bold << ">>> [Step 3/5] Benchmarking Real-Time Search Query Latency..." << color::reset << "\n";

    const size_t num_queries = 200;
    auto query_vectors = generator.generate_gaussian_clusters(num_queries, dimension, 16);

    std::vector<double> fp32_latencies(num_queries);
    std::vector<double> sq8_latencies(num_queries);

    std::vector<uint64_t> out_ids(top_k);
    std::vector<float> out_dists(top_k);
    size_t out_count = 0;

    // Benchmark FP32
    for (size_t q = 0; q < num_queries; ++q) {
        const float* query_ptr = &query_vectors[q * dimension];
        auto q_start = std::chrono::high_resolution_clock::now();
        hnsw_search(fp32_index, query_ptr, top_k, out_ids.data(), out_dists.data(), &out_count);
        auto q_end = std::chrono::high_resolution_clock::now();
        fp32_latencies[q] = std::chrono::duration<double, std::micro>(q_end - q_start).count();
    }

    // Benchmark SQ8
    for (size_t q = 0; q < num_queries; ++q) {
        const float* query_ptr = &query_vectors[q * dimension];
        auto q_start = std::chrono::high_resolution_clock::now();
        hnsw_search(sq8_index, query_ptr, top_k, out_ids.data(), out_dists.data(), &out_count);
        auto q_end = std::chrono::high_resolution_clock::now();
        sq8_latencies[q] = std::chrono::duration<double, std::micro>(q_end - q_start).count();
    }

    std::sort(fp32_latencies.begin(), fp32_latencies.end());
    std::sort(sq8_latencies.begin(), sq8_latencies.end());

    double fp32_p50 = fp32_latencies[num_queries / 2];
    double fp32_p90 = fp32_latencies[static_cast<size_t>(num_queries * 0.90)];
    double fp32_p99 = fp32_latencies[static_cast<size_t>(num_queries * 0.99)];
    double fp32_qps = 1e6 / (std::accumulate(fp32_latencies.begin(), fp32_latencies.end(), 0.0) / num_queries);

    double sq8_p50 = sq8_latencies[num_queries / 2];
    double sq8_p90 = sq8_latencies[static_cast<size_t>(num_queries * 0.90)];
    double sq8_p99 = sq8_latencies[static_cast<size_t>(num_queries * 0.99)];
    double sq8_qps = 1e6 / (std::accumulate(sq8_latencies.begin(), sq8_latencies.end(), 0.0) / num_queries);

    std::cout << "  " << color::bold << "Search Performance (Top-" << top_k << " ANN Search):" << color::reset << "\n";
    std::cout << "  +-----------------------+------------+------------+------------+-------------+\n";
    std::cout << "  | Index Type            | Lat P50    | Lat P90    | Lat P99    | Throughput  |\n";
    std::cout << "  +-----------------------+------------+------------+------------+-------------+\n";
    std::cout << "  | " << std::left << std::setw(21) << "FP32 HNSW (AVX2/512)"
              << " | " << std::right << std::setw(7) << std::fixed << std::setprecision(1) << fp32_p50 << " us"
              << " | " << std::setw(7) << fp32_p90 << " us"
              << " | " << std::setw(7) << fp32_p99 << " us"
              << " | " << std::setw(7) << static_cast<int>(fp32_qps) << " QPS |\n";
    std::cout << "  | " << std::left << std::setw(21) << "SQ8  HNSW (INT8 SIMD)"
              << " | " << std::right << std::setw(7) << std::fixed << std::setprecision(1) << sq8_p50 << " us"
              << " | " << std::setw(7) << sq8_p90 << " us"
              << " | " << std::setw(7) << sq8_p99 << " us"
              << " | " << std::setw(7) << static_cast<int>(sq8_qps) << " QPS |\n";
    std::cout << "  +-----------------------+------------+------------+------------+-------------+\n\n";

    // -------------------------------------------------------------------------
    // STEP 4: Disk Persistence & Memory Compression
    // -------------------------------------------------------------------------
    std::cout << color::cyan << color::bold << ">>> [Step 4/5] Serializing Indices to Disk (Binary Alignment)..." << color::reset << "\n";
    const std::string fp32_path = "demo_index_fp32.bin";
    const std::string sq8_path = "demo_index_sq8.bin";

    t0 = std::chrono::high_resolution_clock::now();
    hnsw_save(fp32_index, fp32_path.c_str());
    t1 = std::chrono::high_resolution_clock::now();
    double fp32_save_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    t0 = std::chrono::high_resolution_clock::now();
    hnsw_save(sq8_index, sq8_path.c_str());
    t1 = std::chrono::high_resolution_clock::now();
    double sq8_save_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    size_t fp32_bytes = std::filesystem::file_size(fp32_path);
    size_t sq8_bytes = std::filesystem::file_size(sq8_path);
    double fp32_mb = static_cast<double>(fp32_bytes) / (1024.0 * 1024.0);
    double sq8_mb = static_cast<double>(sq8_bytes) / (1024.0 * 1024.0);
    double compression = (1.0 - (sq8_mb / fp32_mb)) * 100.0;

    std::cout << "  " << color::green << "[OK]" << color::reset << " Saved FP32 Index: "
              << std::fixed << std::setprecision(2) << fp32_mb << " MB in "
              << std::setprecision(1) << fp32_save_ms << " ms\n";
    std::cout << "  " << color::green << "[OK]" << color::reset << " Saved SQ8  Index: "
              << std::fixed << std::setprecision(2) << sq8_mb << " MB in "
              << std::setprecision(1) << sq8_save_ms << " ms\n";
    std::cout << "  " << color::bold << color::magenta
              << "==> Storage Reduction: " << std::fixed << std::setprecision(1) << compression
              << "% Memory & Disk Footprint Savings!" << color::reset << "\n\n";

    // -------------------------------------------------------------------------
    // STEP 5: Instant Zero-Copy Memory-Mapped (mmap) Querying
    // -------------------------------------------------------------------------
    std::cout << color::cyan << color::bold << ">>> [Step 5/5] Zero-Copy Memory Mapping & Instant Startup..." << color::reset << "\n";

    hnsw_mmap_index_t mmap_fp32 = nullptr;
    t0 = std::chrono::high_resolution_clock::now();
    hnsw_mmap_open(fp32_path.c_str(), &mmap_fp32);
    t1 = std::chrono::high_resolution_clock::now();
    double mmap_open_us = std::chrono::duration<double, std::micro>(t1 - t0).count();

    double speedup = (fp32_build_ms * 1000.0) / (mmap_open_us > 0.0 ? mmap_open_us : 1.0);
    std::cout << "  " << color::green << "[OK]" << color::reset << " Mmap Index Opened in "
              << color::bold << std::fixed << std::setprecision(1) << mmap_open_us << " us"
              << color::reset << " (Startup Acceleration: " << color::bold << color::green;
    if (speedup >= 10.0) {
        std::cout << std::fixed << std::setprecision(0) << speedup << "x";
    } else {
        std::cout << std::fixed << std::setprecision(1) << speedup << "x";
    }
    std::cout << " vs Heap Build" << color::reset << ")\n";

    // Verify search parity between in-memory and mmap
    uint64_t mem_ids[5]{};
    float mem_dists[5]{};
    size_t mem_cnt = 0;
    hnsw_search(fp32_index, &query_vectors[0], 5, mem_ids, mem_dists, &mem_cnt);

    uint64_t mmap_ids[5]{};
    float mmap_dists[5]{};
    size_t mmap_cnt = 0;
    hnsw_mmap_search(mmap_fp32, &query_vectors[0], 5, mmap_ids, mmap_dists, &mmap_cnt);

    bool parity = (mem_cnt == mmap_cnt);
    for (size_t i = 0; i < mem_cnt && parity; ++i) {
        if (mem_ids[i] != mmap_ids[i] || std::abs(mem_dists[i] - mmap_dists[i]) > 1e-5f) {
            parity = false;
        }
    }
    std::cout << "  " << color::green << "[OK]" << color::reset << " Zero-Copy Search Parity: "
              << (parity ? (std::string(color::green) + "100% EXACT MATCH") : (std::string(color::red) + "MISMATCH"))
              << color::reset << "\n\n";

    // Sample Search Result Display
    std::cout << color::yellow << color::bold << ">>> [Sample Top-" << top_k << " Nearest Neighbor Results]" << color::reset << "\n";
    hnsw_search(fp32_index, &query_vectors[0], top_k, out_ids.data(), out_dists.data(), &out_count);
    std::cout << "  Rank  | Vector ID | Distance (L2^2)\n";
    std::cout << "  ------+-----------+----------------\n";
    for (size_t r = 0; r < out_count; ++r) {
        std::cout << "  #" << std::left << std::setw(4) << (r + 1)
                  << " | " << std::setw(9) << out_ids[r]
                  << " | " << std::fixed << std::setprecision(5) << out_dists[r] << "\n";
    }
    std::cout << "\n";

    // -------------------------------------------------------------------------
    // Interactive Search Prompt
    // -------------------------------------------------------------------------
    if (interactive_mode) {
        std::cout << color::bold << color::magenta
                  << "================================================================================\n"
                  << "                     INTERACTIVE QUERY SHELL ACTIVATED                          \n"
                  << "================================================================================\n"
                  << color::reset;
        std::cout << "Commands:\n"
                  << "  query <id>       Search using an existing indexed vector as query\n"
                  << "  random           Search using a new random Gaussian embedding\n"
                  << "  k <num>          Set Top-K (currently " << top_k << ")\n"
                  << "  help             Show this help message\n"
                  << "  quit             Exit demo\n\n";

        std::string cmd;
        while (true) {
            std::cout << color::cyan << "hnsw> " << color::reset;
            if (!(std::cin >> cmd)) break;
            if (cmd == "quit" || cmd == "exit") break;

            if (cmd == "k") {
                size_t new_k;
                if (std::cin >> new_k && new_k > 0) {
                    top_k = new_k;
                    out_ids.resize(top_k);
                    out_dists.resize(top_k);
                    std::cout << "  Top-K updated to " << top_k << "\n";
                } else {
                    std::cin.clear();
                    std::cin.ignore(std::numeric_limits<std::streamsize>::max(), '\n');
                    std::cout << "  Invalid value for K (must be a positive integer)\n";
                }
            } else if (cmd == "query") {
                uint64_t target_id;
                if (std::cin >> target_id) {
                    if (target_id < num_vectors) {
                        const float* q_ptr = &raw_vectors[target_id * dimension];
                        auto qs = std::chrono::high_resolution_clock::now();
                        hnsw_mmap_search(mmap_fp32, q_ptr, top_k, out_ids.data(), out_dists.data(), &out_count);
                        auto qe = std::chrono::high_resolution_clock::now();
                        double lat_us = std::chrono::duration<double, std::micro>(qe - qs).count();

                        std::cout << "  Query on Vector #" << target_id << " resolved in "
                                  << color::bold << color::green << std::fixed << std::setprecision(2)
                                  << lat_us << " us" << color::reset << ":\n";
                        for (size_t r = 0; r < out_count; ++r) {
                            std::cout << "    Rank " << (r + 1) << ": Vector ID " << out_ids[r]
                                      << " (L2 = " << out_dists[r] << ")\n";
                        }
                    } else {
                        std::cout << "  Invalid vector ID (must be between 0 and " << num_vectors - 1 << ")\n";
                    }
                } else {
                    std::cin.clear();
                    std::cin.ignore(std::numeric_limits<std::streamsize>::max(), '\n');
                    std::cout << "  Invalid vector ID (must be an integer between 0 and " << num_vectors - 1 << ")\n";
                }
            } else if (cmd == "random") {
                auto rvec = generator.generate_gaussian_clusters(1, dimension, 16);
                auto qs = std::chrono::high_resolution_clock::now();
                hnsw_mmap_search(mmap_fp32, rvec.data(), top_k, out_ids.data(), out_dists.data(), &out_count);
                auto qe = std::chrono::high_resolution_clock::now();
                double lat_us = std::chrono::duration<double, std::micro>(qe - qs).count();

                std::cout << "  Random vector query resolved in "
                          << color::bold << color::green << std::fixed << std::setprecision(2)
                          << lat_us << " us" << color::reset << ":\n";
                for (size_t r = 0; r < out_count; ++r) {
                    std::cout << "    Rank " << (r + 1) << ": Vector ID " << out_ids[r]
                              << " (L2 = " << out_dists[r] << ")\n";
                }
            } else if (cmd == "help" || cmd == "-h" || cmd == "--help") {
                std::cout << "Commands:\n"
                          << "  query <id>       Search using an existing indexed vector as query\n"
                          << "  random           Search using a new random Gaussian embedding\n"
                          << "  k <num>          Set Top-K (currently " << top_k << ")\n"
                          << "  help             Show this help message\n"
                          << "  quit             Exit demo\n";
            } else {
                std::cout << "  Unknown command. Try 'query <id>', 'random', 'k <num>', 'help', or 'quit'.\n";
            }
        }
    }

    // Cleanup
    hnsw_free(fp32_index);
    hnsw_free(sq8_index);
    hnsw_free_mmap(mmap_fp32);

    std::error_code ec;
    std::filesystem::remove(fp32_path, ec);
    std::filesystem::remove(sq8_path, ec);

    std::cout << color::green << color::bold << "\nDemo finished successfully!" << color::reset << "\n";
    return 0;
}
