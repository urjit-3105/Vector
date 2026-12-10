#include "hnsw/dataset_loader.hpp"
#include "hnsw/flat_index.hpp"
#include "hnsw/hnsw_index.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <string>
#include <vector>

namespace hnsw::bench {

struct TradeoffResult {
    size_t ef_search{0};
    double recall{0.0};
    double qps{0.0};
    double p50_us{0.0};
    double p90_us{0.0};
    double p99_us{0.0};
    double speedup_vs_flat{0.0};
};

struct BenchmarkOptions {
    std::string base_file;
    std::string query_file;
    std::string groundtruth_file;
    std::string csv_output_file;
    size_t max_base{0};
    size_t threads{1};  // Build threads (0 = all hardware threads, 1 = sequential)
    size_t max_queries{0};
    size_t k{10};
    size_t m{16};
    size_t max_m0{32};
    size_t ef_construction{100};
    float alpha{1.0f};
    bool use_synthetic_if_absent{true};
};

void print_usage(const char* prog) {
    std::cout << "Usage: " << prog << " [options] [base.fvecs] [query.fvecs] [groundtruth.ivecs]\n\n"
              << "Options:\n"
              << "  --base <path>            Base vectors (.fvecs)\n"
              << "  --query <path>           Query vectors (.fvecs)\n"
              << "  --groundtruth <path>     Ground truth nearest neighbor indices (.ivecs)\n"
              << "  --max-base <N>           Limit number of base vectors to load/index (0 = all)\n"
              << "  --threads <T>            HNSW build threads (default: 1, 0 = all cores; parallel builds are not bit-reproducible)\n"
              << "  --max-queries <Q>        Limit number of queries to evaluate (0 = all)\n"
              << "  --k <K>                  Top-K nearest neighbors to retrieve (default: 10)\n"
              << "  --m <M>                  HNSW outgoing edges M (default: 16)\n"
              << "  --max-m0 <M0>            HNSW layer 0 outgoing edges (default: 32)\n"
              << "  --ef-construction <ef>   HNSW beam width during build (default: 100)\n"
              << "  --alpha <alpha>          HNSW-R alpha-slack parameter (default: 1.0)\n"
              << "  --csv <path>             Filepath to write benchmark results CSV\n"
              << "  -h, --help               Show this help message\n";
}

BenchmarkOptions parse_args(int argc, char* argv[]) {
    BenchmarkOptions opts;
    std::vector<std::string> positional;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "-h" || arg == "--help") {
            print_usage(argv[0]);
            std::exit(0);
        } else if (arg == "--base" && i + 1 < argc) {
            opts.base_file = argv[++i];
        } else if (arg == "--query" && i + 1 < argc) {
            opts.query_file = argv[++i];
        } else if (arg == "--groundtruth" && i + 1 < argc) {
            opts.groundtruth_file = argv[++i];
        } else if (arg == "--csv" && i + 1 < argc) {
            opts.csv_output_file = argv[++i];
        } else if (arg == "--threads" && i + 1 < argc) {
            opts.threads = static_cast<size_t>(std::stoull(argv[++i]));
        } else if (arg == "--max-base" && i + 1 < argc) {
            opts.max_base = static_cast<size_t>(std::stoull(argv[++i]));
        } else if (arg == "--max-queries" && i + 1 < argc) {
            opts.max_queries = static_cast<size_t>(std::stoull(argv[++i]));
        } else if (arg == "--k" && i + 1 < argc) {
            opts.k = static_cast<size_t>(std::stoull(argv[++i]));
        } else if (arg == "--m" && i + 1 < argc) {
            opts.m = static_cast<size_t>(std::stoull(argv[++i]));
        } else if (arg == "--max-m0" && i + 1 < argc) {
            opts.max_m0 = static_cast<size_t>(std::stoull(argv[++i]));
        } else if (arg == "--ef-construction" && i + 1 < argc) {
            opts.ef_construction = static_cast<size_t>(std::stoull(argv[++i]));
        } else if (arg == "--alpha" && i + 1 < argc) {
            opts.alpha = std::stof(argv[++i]);
        } else if (!arg.empty() && arg[0] != '-') {
            positional.push_back(arg);
        } else {
            std::cerr << "[Warning] Unrecognized command line option: " << arg << "\n";
        }
    }

    if (opts.base_file.empty() && positional.size() >= 1) {
        opts.base_file = positional[0];
    }
    if (opts.query_file.empty() && positional.size() >= 2) {
        opts.query_file = positional[1];
    }
    if (opts.groundtruth_file.empty() && positional.size() >= 3) {
        opts.groundtruth_file = positional[2];
    }

    if (opts.k == 0) {
        throw std::invalid_argument("--k must be at least 1");
    }
    if (opts.m < 2) {
        throw std::invalid_argument("--m must be at least 2");
    }
    if (opts.max_m0 < opts.m) {
        throw std::invalid_argument("--max-m0 must be greater than or equal to --m");
    }
    if (opts.ef_construction == 0) {
        throw std::invalid_argument("--ef-construction must be at least 1");
    }
    if (std::isnan(opts.alpha) || opts.alpha < 1.0f) {
        throw std::invalid_argument("--alpha must be >= 1.0");
    }

    return opts;
}

} // namespace hnsw::bench

int main(int argc, char* argv[]) {
    using namespace hnsw;
    using namespace hnsw::bench;

    try {
        std::cout << "=================================================================================================\n";
        std::cout << "               HNSW VECTOR SEARCH ENGINE - SIFT1M BENCHMARK & EVALUATION HARNESS                 \n";
        std::cout << "=================================================================================================\n";

        BenchmarkOptions opts = parse_args(argc, argv);

        // Default search paths for standard Texmex SIFT1M dataset
        if (opts.base_file.empty()) {
            const std::vector<std::string> candidate_base = {
                "data/sift/sift_base.fvecs",
                "data/sift_base.fvecs",
                "sift_base.fvecs"
            };
            for (const auto& path : candidate_base) {
                if (std::filesystem::exists(path)) {
                    opts.base_file = path;
                    break;
                }
            }
        }
        if (opts.query_file.empty()) {
            const std::vector<std::string> candidate_queries = {
                "data/sift/sift_query.fvecs",
                "data/sift_query.fvecs",
                "sift_query.fvecs"
            };
            for (const auto& path : candidate_queries) {
                if (std::filesystem::exists(path)) {
                    opts.query_file = path;
                    break;
                }
            }
        }
        if (opts.groundtruth_file.empty()) {
            const std::vector<std::string> candidate_gt = {
                "data/sift/sift_groundtruth.ivecs",
                "data/sift_groundtruth.ivecs",
                "sift_groundtruth.ivecs"
            };
            for (const auto& path : candidate_gt) {
                if (std::filesystem::exists(path)) {
                    opts.groundtruth_file = path;
                    break;
                }
            }
        }

        std::vector<float, AlignedAllocator<float, 64>> base_data;
        std::vector<float, AlignedAllocator<float, 64>> query_data;
        size_t num_base = 0;
        size_t num_queries = 0;
        size_t dimension = 0;
        IvecsDataset gt_dataset;
        bool has_groundtruth = false;

        const bool has_real_files = !opts.base_file.empty() && !opts.query_file.empty() &&
                                    std::filesystem::exists(opts.base_file) &&
                                    std::filesystem::exists(opts.query_file);

        if (has_real_files) {
            std::cout << "[Dataset Source] Loading external binary files:\n";
            std::cout << "  - Base:        " << opts.base_file << "\n";
            std::cout << "  - Query:       " << opts.query_file << "\n";

            MemoryMappedFvecs mmap_base(opts.base_file);
            num_base = (opts.max_base > 0 && opts.max_base < mmap_base.count()) ? opts.max_base : mmap_base.count();
            dimension = mmap_base.dimension();
            base_data = mmap_base.to_aligned_vector(num_base);

            MemoryMappedFvecs mmap_query(opts.query_file);
            if (mmap_query.dimension() != dimension) {
                throw std::runtime_error("Dimension mismatch: base vector dimension is " + std::to_string(dimension) +
                                         ", but query vector dimension is " + std::to_string(mmap_query.dimension()));
            }

            num_queries = (opts.max_queries > 0 && opts.max_queries < mmap_query.count()) ? opts.max_queries : mmap_query.count();
            query_data = mmap_query.to_aligned_vector(num_queries);

            if (!opts.groundtruth_file.empty() && std::filesystem::exists(opts.groundtruth_file)) {
                if (num_base < mmap_base.count()) {
                    std::cout << "  - Groundtruth: " << opts.groundtruth_file
                              << " (Subsetting base vectors to " << num_base << " < " << mmap_base.count()
                              << " invalidates external groundtruth; recomputing exact baseline via FlatIndex)\n";
                } else {
                    std::cout << "  - Groundtruth: " << opts.groundtruth_file << "\n";
                    gt_dataset = load_ivecs(opts.groundtruth_file, num_queries);
                    has_groundtruth = true;
                }
            } else {
                std::cout << "  - Groundtruth: (None provided - computing exact baseline via FlatIndex)\n";
            }
        } else {
            std::cout << "[Dataset Source] External SIFT files not found.\n";
            std::cout << "  -> Programmatically generating hermetic 128-dim synthetic SIFT benchmark set...\n";

            const size_t synth_base = (opts.max_base > 0) ? opts.max_base : 10000;
            const size_t synth_queries = (opts.max_queries > 0) ? opts.max_queries : 200;
            dimension = 128;

            SyntheticSiftConfig synth_cfg{
                .num_base = synth_base,
                .num_queries = synth_queries,
                .dimension = dimension,
                .ground_truth_k = (opts.k > 100 ? opts.k : 100),
                .num_clusters = 20,
                .seed = 1337
            };

            auto datasets = generate_synthetic_sift_dataset(synth_cfg);
            num_base = datasets.base.count;
            num_queries = datasets.queries.count;
            base_data = std::move(datasets.base.data);
            query_data = std::move(datasets.queries.data);
            gt_dataset = std::move(datasets.ground_truth);
            has_groundtruth = true;
        }

        if (num_base == 0) {
            std::cerr << "[Error] Base dataset is empty (num_base = 0). Cannot benchmark.\n";
            return 1;
        }
        if (num_queries == 0) {
            std::cerr << "[Error] Query dataset is empty (num_queries = 0). Cannot benchmark.\n";
            return 1;
        }

        std::cout << "\n[Dataset Summary]\n";
        std::cout << "  - Base Vectors:      " << num_base << "\n";
        std::cout << "  - Dimension:         " << dimension << "\n";
        std::cout << "  - Queries:           " << num_queries << "\n";
        std::cout << "  - Top-K Evaluated:   " << opts.k << "\n";
        std::cout << "  - Raw Memory (Base): " << std::fixed << std::setprecision(2)
                  << (static_cast<double>(num_base * dimension * sizeof(float)) / (1024.0 * 1024.0)) << " MB\n";

        // IDs for base vectors
        std::vector<VectorId> ids(num_base);
        std::iota(ids.begin(), ids.end(), 0);

        // =========================================================================
        // 1. Build FlatIndex Baseline
        // =========================================================================
        std::cout << "\n-------------------------------------------------------------------------------------------------\n";
        std::cout << "1. FLAT INDEX LINEAR SCAN (EXACT BRUTE-FORCE BASELINE)\n";
        std::cout << "-------------------------------------------------------------------------------------------------\n";

        FlatIndex flat_index(dimension, MetricType::L2, SimdLevel::Auto);
        const auto t_flat_b0 = std::chrono::high_resolution_clock::now();
        flat_index.add_batch(ids, base_data);
        const auto t_flat_b1 = std::chrono::high_resolution_clock::now();

        const double flat_build_ms = std::chrono::duration<double, std::milli>(t_flat_b1 - t_flat_b0).count();
        const double flat_build_rate = (flat_build_ms > 0.0)
            ? (static_cast<double>(num_base) / (flat_build_ms / 1000.0))
            : 0.0;

        std::cout << "  FlatIndex Build: " << std::fixed << std::setprecision(2) << flat_build_ms << " ms ("
                  << std::fixed << std::setprecision(0) << flat_build_rate << " vectors/sec)\n";

        std::vector<std::vector<SearchResult>> flat_results;
        flat_results.reserve(num_queries);
        std::vector<double> flat_latencies_us;
        flat_latencies_us.reserve(num_queries);

        const auto t_flat_s0 = std::chrono::high_resolution_clock::now();
        for (size_t q = 0; q < num_queries; ++q) {
            std::span<const float> query(&query_data[q * dimension], dimension);
            const auto t0 = std::chrono::high_resolution_clock::now();
            auto res = flat_index.search(query, opts.k);
            const auto t1 = std::chrono::high_resolution_clock::now();
            flat_results.push_back(std::move(res));
            flat_latencies_us.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
        }
        const auto t_flat_s1 = std::chrono::high_resolution_clock::now();

        const double flat_total_sec = std::chrono::duration<double>(t_flat_s1 - t_flat_s0).count();
        const double flat_qps = (flat_total_sec > 0.0) ? (static_cast<double>(num_queries) / flat_total_sec) : 0.0;

        std::sort(flat_latencies_us.begin(), flat_latencies_us.end());
        const double flat_p50 = flat_latencies_us.empty() ? 0.0 : flat_latencies_us[flat_latencies_us.size() * 50 / 100];
        const double flat_p90 = flat_latencies_us.empty() ? 0.0 : flat_latencies_us[flat_latencies_us.size() * 90 / 100];
        const double flat_p99 = flat_latencies_us.empty() ? 0.0 : flat_latencies_us[flat_latencies_us.size() * 99 / 100];

        std::cout << "  Flat Search QPS: " << std::fixed << std::setprecision(1) << flat_qps << " queries/sec\n";
        std::cout << "  Flat Latency:    P50 = " << std::fixed << std::setprecision(1) << flat_p50 << " us | P90 = "
                  << flat_p90 << " us | P99 = " << flat_p99 << " us\n";

        // If external groundtruth wasn't present or was invalidated by subsetting, construct from FlatIndex
        if (!has_groundtruth) {
            gt_dataset.count = num_queries;
            gt_dataset.k = opts.k;
            gt_dataset.data.resize(num_queries * opts.k);
            for (size_t q = 0; q < num_queries; ++q) {
                for (size_t i = 0; i < opts.k; ++i) {
                    gt_dataset.data[q * opts.k + i] = (i < flat_results[q].size())
                        ? static_cast<int32_t>(flat_results[q][i].id) : -1;
                }
            }
            has_groundtruth = true;
        }

        // =========================================================================
        // 2. Build HnswIndex
        // =========================================================================
        std::cout << "\n-------------------------------------------------------------------------------------------------\n";
        std::cout << "2. HNSW GRAPH INDEX CONSTRUCTION\n";
        std::cout << "-------------------------------------------------------------------------------------------------\n";

        HnswConfig hnsw_cfg{
            .m = opts.m,
            .max_m0 = opts.max_m0,
            .ef_construction = opts.ef_construction,
            .ef_search = 64,
            .alpha = opts.alpha,
            .keep_pruned_connections = true,
            .random_seed = 42
        };

        std::cout << "  Parameters: M = " << hnsw_cfg.m << ", max_m0 = " << hnsw_cfg.max_m0
                  << ", efConstruction = " << hnsw_cfg.ef_construction << ", alpha = " << hnsw_cfg.alpha << "\n";

        HnswIndex hnsw_index(dimension, MetricType::L2, hnsw_cfg, SimdLevel::Auto);

        const auto t_hnsw_b0 = std::chrono::high_resolution_clock::now();
        if (opts.threads == 1) {
            hnsw_index.add_batch(ids, base_data);
        } else {
            hnsw_index.add_batch_parallel(ids, base_data, opts.threads);
        }
        const auto t_hnsw_b1 = std::chrono::high_resolution_clock::now();

        const double hnsw_build_ms = std::chrono::duration<double, std::milli>(t_hnsw_b1 - t_hnsw_b0).count();
        const double hnsw_build_rate = (hnsw_build_ms > 0.0)
            ? (static_cast<double>(num_base) / (hnsw_build_ms / 1000.0))
            : 0.0;

        std::cout << "  HNSW Build Time: " << std::fixed << std::setprecision(2) << hnsw_build_ms << " ms ("
                  << std::fixed << std::setprecision(0) << hnsw_build_rate << " vectors/sec)\n";
        std::cout << "  Top Graph Layer: " << hnsw_index.max_level()
                  << " (Entry Point NodeId: " << hnsw_index.entry_point() << ")\n";

        // =========================================================================
        // 3. Evaluate efSearch Trade-off Curve
        // =========================================================================
        std::cout << "\n-------------------------------------------------------------------------------------------------\n";
        std::cout << "3. HNSW SEARCH RECALL@K VS. QPS & LATENCY TRADE-OFF CURVE\n";
        std::cout << "-------------------------------------------------------------------------------------------------\n";

        // Dynamic ef_candidates: ef must be >= opts.k (since HNSW clamps ef = max(k, ef_search))
        std::vector<size_t> ef_candidates;
        ef_candidates.push_back(opts.k);
        for (size_t ef : {10, 16, 24, 32, 48, 64, 96, 128, 192, 256, 400}) {
            if (ef > opts.k) {
                ef_candidates.push_back(ef);
            }
        }

        std::vector<TradeoffResult> trade_offs;
        trade_offs.reserve(ef_candidates.size());

        // Warm-up queries
        for (size_t w = 0; w < std::min(size_t(5), num_queries); ++w) {
            std::span<const float> q(&query_data[w * dimension], dimension);
            (void)hnsw_index.search(q, opts.k, 32);
        }

        for (size_t ef : ef_candidates) {
            std::vector<std::vector<SearchResult>> query_results;
            query_results.reserve(num_queries);
            std::vector<double> latencies_us;
            latencies_us.reserve(num_queries);

            const auto q_start = std::chrono::high_resolution_clock::now();
            for (size_t q = 0; q < num_queries; ++q) {
                std::span<const float> query(&query_data[q * dimension], dimension);
                const auto t0 = std::chrono::high_resolution_clock::now();
                auto res = hnsw_index.search(query, opts.k, ef);
                const auto t1 = std::chrono::high_resolution_clock::now();

                latencies_us.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
                query_results.push_back(std::move(res));
            }
            const auto q_end = std::chrono::high_resolution_clock::now();

            const double total_sec = std::chrono::duration<double>(q_end - q_start).count();
            const double qps = (total_sec > 0.0) ? (static_cast<double>(num_queries) / total_sec) : 0.0;

            std::sort(latencies_us.begin(), latencies_us.end());
            const double p50 = latencies_us.empty() ? 0.0 : latencies_us[latencies_us.size() * 50 / 100];
            const double p90 = latencies_us.empty() ? 0.0 : latencies_us[latencies_us.size() * 90 / 100];
            const double p99 = latencies_us.empty() ? 0.0 : latencies_us[latencies_us.size() * 99 / 100];

            const double recall = compute_recall_at_k(query_results, gt_dataset, opts.k);
            const double speedup = (p50 > 0.0) ? (flat_p50 / p50) : 1.0;

            trade_offs.push_back({
                .ef_search = ef,
                .recall = recall,
                .qps = qps,
                .p50_us = p50,
                .p90_us = p90,
                .p99_us = p99,
                .speedup_vs_flat = speedup
            });
        }

        // =========================================================================
        // 4. Output Markdown Table
        // =========================================================================
        std::cout << "\n### Benchmark Results: Recall@" << opts.k << " vs. Latency / Throughput (SIFT1M Format)\n\n";
        std::cout << "| efSearch | Recall@" << std::left << std::setw(3) << opts.k 
                  << " | Search QPS | Latency P50 (us) | Latency P90 (us) | Latency P99 (us) | Speedup vs Flat |\n";
        std::cout << "|:--------:|:---------:|:----------:|:----------------:|:----------------:|:----------------:|:---------------:|\n";

        for (const auto& r : trade_offs) {
            std::cout << "| " << std::right << std::setw(8) << r.ef_search << " | "
                      << std::setw(9) << std::fixed << std::setprecision(4) << r.recall << " | "
                      << std::setw(10) << std::fixed << std::setprecision(1) << r.qps << " | "
                      << std::setw(16) << std::fixed << std::setprecision(2) << r.p50_us << " | "
                      << std::setw(16) << std::fixed << std::setprecision(2) << r.p90_us << " | "
                      << std::setw(16) << std::fixed << std::setprecision(2) << r.p99_us << " | "
                      << std::setw(14) << std::fixed << std::setprecision(1) << r.speedup_vs_flat << "x |\n";
        }

        // =========================================================================
        // 5. Output CSV Data
        // =========================================================================
        std::cout << "\n### CSV Data (for Plotting / Python Matplotlib):\n";
        std::cout << "efSearch,Recall@" << opts.k << ",QPS,Latency_P50_us,Latency_P90_us,Latency_P99_us,Speedup_vs_Flat\n";

        for (const auto& r : trade_offs) {
            std::cout << r.ef_search << ","
                      << std::fixed << std::setprecision(4) << r.recall << ","
                      << std::fixed << std::setprecision(1) << r.qps << ","
                      << std::fixed << std::setprecision(2) << r.p50_us << ","
                      << std::fixed << std::setprecision(2) << r.p90_us << ","
                      << std::fixed << std::setprecision(2) << r.p99_us << ","
                      << std::fixed << std::setprecision(2) << r.speedup_vs_flat << "\n";
        }

        if (!opts.csv_output_file.empty()) {
            std::ofstream csv_out(opts.csv_output_file);
            if (csv_out.is_open()) {
                csv_out << "efSearch,Recall@" << opts.k << ",QPS,Latency_P50_us,Latency_P90_us,Latency_P99_us,Speedup_vs_Flat\n";
                for (const auto& r : trade_offs) {
                    csv_out << r.ef_search << ","
                            << std::fixed << std::setprecision(4) << r.recall << ","
                            << std::fixed << std::setprecision(1) << r.qps << ","
                            << std::fixed << std::setprecision(2) << r.p50_us << ","
                            << std::fixed << std::setprecision(2) << r.p90_us << ","
                            << std::fixed << std::setprecision(2) << r.p99_us << ","
                            << std::fixed << std::setprecision(2) << r.speedup_vs_flat << "\n";
                }
                std::cout << "\n[CSV Output] Successfully written to: " << opts.csv_output_file << "\n";
            } else {
                std::cerr << "\n[Warning] Could not open CSV output file: " << opts.csv_output_file << "\n";
            }
        }

        std::cout << "\n=================================================================================================\n";
        std::cout << "Benchmark run completed successfully.\n";
        std::cout << "=================================================================================================\n";

        return 0;
    } catch (const std::exception& ex) {
        std::cerr << "[Fatal Error] " << ex.what() << "\n";
        return 1;
    }
}
