// Head-to-head comparison against hnswlib (https://github.com/nmslib/hnswlib) on real SIFT data.
//
// Both indexes are built in the same process from the same vectors with the same parameters
// (M, efConstruction, build threads) and queried with the identical single-threaded timing loop,
// so compiler, flags, data and measurement method are the same. Recall is computed against the
// dataset's official ground truth.
//
// Build: only configured when data/hnswlib/hnswlib/hnswlib.h exists (see CMakeLists.txt).
// Run:   ./build/bench_vs_hnswlib data/sift/sift_base.fvecs data/sift/sift_query.fvecs \
//                                 data/sift/sift_groundtruth.ivecs [threads] [num_queries]

#include "hnsw/hnsw_index.hpp"
#include "hnswlib/hnswlib.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <numeric>
#include <string>
#include <thread>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;

double ms_since(Clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

std::vector<char> read_file(const std::string& path) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) {
        std::cerr << "Cannot open " << path << "\n";
        std::exit(1);
    }
    std::vector<char> buf(static_cast<size_t>(in.tellg()));
    in.seekg(0);
    in.read(buf.data(), static_cast<std::streamsize>(buf.size()));
    return buf;
}

// .fvecs / .ivecs: each record = int32 dim followed by dim 4-byte values.
template <typename T>
std::vector<T> load_vecs(const std::string& path, size_t& dim_out, size_t& count_out) {
    const auto buf = read_file(path);
    int32_t dim = 0;
    std::copy_n(buf.data(), sizeof(int32_t), reinterpret_cast<char*>(&dim));
    const size_t record = sizeof(int32_t) + static_cast<size_t>(dim) * sizeof(T);
    const size_t count = buf.size() / record;
    std::vector<T> out(count * static_cast<size_t>(dim));
    for (size_t i = 0; i < count; ++i) {
        std::copy_n(buf.data() + i * record + sizeof(int32_t),
                    static_cast<size_t>(dim) * sizeof(T),
                    reinterpret_cast<char*>(out.data() + i * static_cast<size_t>(dim)));
    }
    dim_out = static_cast<size_t>(dim);
    count_out = count;
    return out;
}

struct Result {
    double recall{0};
    double qps{0};
    double p50_us{0};
};

// Runs every query once (after a warm-up pass) on this thread; `search` returns the top-k ids.
template <typename SearchFn>
Result measure(SearchFn&& search, const std::vector<float>& queries, size_t dim, size_t nq,
               const std::vector<int32_t>& gt, size_t gt_k, size_t k) {
    std::vector<uint64_t> ids;
    for (size_t q = 0; q < std::min<size_t>(nq, 200); ++q) {
        search(&queries[q * dim], k, ids);  // warm-up
    }
    std::vector<double> lat(nq);
    size_t hits = 0;
    const auto t0 = Clock::now();
    for (size_t q = 0; q < nq; ++q) {
        const auto tq = Clock::now();
        search(&queries[q * dim], k, ids);
        lat[q] = std::chrono::duration<double, std::micro>(Clock::now() - tq).count();
        for (size_t i = 0; i < ids.size() && i < k; ++i) {
            for (size_t j = 0; j < k; ++j) {
                if (static_cast<int32_t>(ids[i]) == gt[q * gt_k + j]) {
                    ++hits;
                    break;
                }
            }
        }
    }
    const double total_ms = ms_since(t0);
    std::sort(lat.begin(), lat.end());
    return {static_cast<double>(hits) / static_cast<double>(nq * k),
            static_cast<double>(nq) / (total_ms / 1000.0), lat[nq / 2]};
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 4) {
        std::cerr << "usage: " << argv[0] << " base.fvecs query.fvecs groundtruth.ivecs [threads] [num_queries]\n";
        return 1;
    }
    const size_t threads = (argc > 4 && std::stoul(argv[4]) > 0)
                               ? std::stoul(argv[4])
                               : std::max<size_t>(1, std::thread::hardware_concurrency());
    size_t dim = 0, n = 0, qdim = 0, nq_all = 0, gt_k = 0, gt_n = 0;
    auto base = load_vecs<float>(argv[1], dim, n);
    auto queries = load_vecs<float>(argv[2], qdim, nq_all);
    auto gt = load_vecs<int32_t>(argv[3], gt_k, gt_n);
    const size_t nq = std::min<size_t>(nq_all, argc > 5 ? std::stoul(argv[5]) : 2000);
    constexpr size_t M = 16, EF_C = 100, K = 10;

    std::cout << "SIFT: " << n << " base x " << dim << "d, " << nq << " queries, k=" << K
              << ", M=" << M << ", efConstruction=" << EF_C << ", build threads=" << threads
              << ", query threads=1\n" << std::flush;

    // ---- hnswlib ----
    hnswlib::L2Space space(dim);
    auto theirs = std::make_unique<hnswlib::HierarchicalNSW<float>>(&space, n, M, EF_C, 100);
    double their_build_ms = 0;
    {
        const auto t0 = Clock::now();
        std::atomic<size_t> next{0};
        std::vector<std::thread> pool;
        for (size_t t = 0; t < threads; ++t) {
            pool.emplace_back([&] {
                for (;;) {
                    const size_t i = next.fetch_add(1);
                    if (i >= n) break;
                    theirs->addPoint(&base[i * dim], i);
                }
            });
        }
        for (auto& th : pool) th.join();
        their_build_ms = ms_since(t0);
    }
    std::cout << "hnswlib build: " << their_build_ms / 1000.0 << " s\n" << std::flush;

    // ---- ours ----
    hnsw::HnswConfig cfg;
    cfg.m = M;
    cfg.max_m0 = 2 * M;
    cfg.ef_construction = EF_C;
    hnsw::HnswIndex ours(dim, hnsw::MetricType::L2, cfg);
    double our_build_ms = 0;
    {
        std::vector<hnsw::VectorId> ids(n);
        std::iota(ids.begin(), ids.end(), hnsw::VectorId{0});
        const auto t0 = Clock::now();
        ours.add_batch_parallel(ids, base, threads);
        our_build_ms = ms_since(t0);
    }
    std::cout << "ours    build: " << our_build_ms / 1000.0 << " s\n\n" << std::flush;

    std::printf("| efSearch | hnswlib recall | hnswlib QPS | hnswlib p50 us | ours recall | ours QPS | ours p50 us | ours/hnswlib QPS |\n");
    std::printf("|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|\n");
    for (size_t ef : {10, 16, 32, 64, 96, 128, 256}) {
        theirs->setEf(ef);
        const auto r_their = measure(
            [&](const float* q, size_t k, std::vector<uint64_t>& out) {
                auto pq = theirs->searchKnn(q, k);
                out.clear();
                while (!pq.empty()) {
                    out.push_back(pq.top().second);
                    pq.pop();
                }
            },
            queries, dim, nq, gt, gt_k, K);
        const auto r_ours = measure(
            [&](const float* q, size_t k, std::vector<uint64_t>& out) {
                const auto res = ours.search(std::span<const float>(q, dim), k, ef);
                out.clear();
                for (const auto& r : res) out.push_back(r.id);
            },
            queries, dim, nq, gt, gt_k, K);
        std::printf("| %zu | %.4f | %.0f | %.1f | %.4f | %.0f | %.1f | %.2fx |\n", ef, r_their.recall,
                    r_their.qps, r_their.p50_us, r_ours.recall, r_ours.qps, r_ours.p50_us,
                    r_ours.qps / r_their.qps);
        std::fflush(stdout);
    }
    std::printf("\nBuild time (%zu threads): hnswlib %.1f s, ours %.1f s\n", threads,
                their_build_ms / 1000.0, our_build_ms / 1000.0);
    return 0;
}
