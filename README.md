# Fast Embedded HNSW Vector Search Engine

[![C++20](https://img.shields.io/badge/C%2B%2B-20-blue.svg?style=flat-square&logo=c%2B%2B)](https://en.cppreference.com/w/cpp/20)
[![CMake](https://img.shields.io/badge/CMake-4.4.4-064F8C.svg?style=flat-square&logo=cmake)](https://cmake.org/)
[![Ninja](https://img.shields.io/badge/Build-Ninja-black.svg?style=flat-square)](https://ninja-build.org/)
[![SIMD](https://img.shields.io/badge/SIMD-AVX2%20%7C%20FMA%20%7C%20AVX--512-orange.svg?style=flat-square)](https://en.wikipedia.org/wiki/Advanced_Vector_Extensions)
[![FFI](https://img.shields.io/badge/C--ABI-Python%20%7C%20Rust%20%7C%20Go-green.svg?style=flat-square)](include/hnsw/c_api.h)
[![Tests](https://img.shields.io/badge/Tests-8%2F8%20Passing%20(100%25)-brightgreen.svg?style=flat-square)](#quickstart)

A high-performance, embedded vector search engine engineered from scratch in **Modern C++20**. Designed for sub-millisecond Approximate Nearest Neighbor (ANN) search over high-dimensional embeddings (OpenAI 1536-dim, BERT 768-dim, SIFT 128-dim) directly on modern CPUs without requiring GPUs or external database services.

---

## Architecture Overview

```mermaid
flowchart TD
    subgraph Client ["Client Interface Layer"]
        CLI["Interactive CLI (examples/demo.cpp)"]
        Py["Python FFI (ctypes / cffi)"]
        Rust["Rust / Go FFI Bindings"]
        CAPI["Pure C-ABI Export (include/hnsw/c_api.h)"]
        CLI --> CAPI
        Py --> CAPI
        Rust --> CAPI
    end

    subgraph CoreEngine ["HNSW Core Engine (Modern C++20)"]
        CAPI --> Router{"Index Type"}
        Router -->|FP32 Mode| HNSW["HnswIndex<br/>Multi-Layer Skip Graph"]
        Router -->|SQ8 Mode| HNSWSQ8["HnswIndexSQ8<br/>75% Memory Reduction"]
        
        HNSW --> Diversity["Heuristic Neighbor Pruning<br/>(Alpha-Slack Slack Rule)"]
        HNSWSQ8 --> Diversity
    end

    subgraph SIMD ["Hardware-Accelerated Kernel Layer"]
        HNSW --> Dispatcher{"CPUID Runtime Dispatch"}
        HNSWSQ8 --> AsymKernel["Asymmetric INT8 SIMD Kernel<br/>(_mm256_maddubs_epi16)"]
        Dispatcher -->|AVX-512| K512["512-bit ZMM Kernels<br/>(1-to-4 Batch + Remainder Mask)"]
        Dispatcher -->|AVX2 + FMA| K256["256-bit YMM Kernels<br/>(4-way Unrolled FMA)"]
        Dispatcher -->|Portable| KScalar["Scalar Reference Fallback<br/>(Numerical Guard Bands)"]
    end

    subgraph StorageEngine ["Zero-Copy Disk & Memory Subsystem"]
        HNSW --> AlignMem["64-Byte Aligned Storage<br/>(alignas(64) Allocator)"]
        HNSWSQ8 --> AlignMem
        AlignMem --> Ser["Binary Serializer<br/>(256-Byte Header + FNV-1a Checksum)"]
        Ser --> Mmap["Zero-Copy Disk Engine<br/>(Memory-Mapped File / CreateFileMapping)"]
        Mmap -.->|Instant 150us Startup| Client
    end
```

---

## Performance Highlights & Benchmark Results

All benchmarks were evaluated on an **11th Gen Intel Core i5-1135G7 Tiger Lake CPU** (4 cores / 8 threads @ 2.40 GHz base, AVX2, FMA, AVX-512, L1d 48KB, L2 1.25MB/core, L3 8MB shared).

### 1. Distance Kernel Throughput (Microbenchmarks)
Hardware acceleration scales from exact scalar reference loops to 4-way unrolled AVX2 and AVX-512 SIMD batch kernels:

| Metric | Dimension | Mode | Implementation | Latency (ns/vec) | Throughput (M/s) | GFLOPS | Speedup |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **L2 Squared** | 128 | 1-to-1 | Scalar Reference | 27.6 ns | 36.2 M/s | 9.27 | 1.00x |
| **L2 Squared** | 128 | 1-to-4 | AVX2 + FMA | 4.8 ns | 208.5 M/s | 53.37 | **5.76x** |
| **L2 Squared** | 768 | 1-to-4 | AVX2 + FMA | 25.5 ns | 39.1 M/s | 60.13 | **6.56x** |
| **Dot Product**| 768 | 1-to-4 | AVX-512 | 13.7 ns | 72.8 M/s | 111.78 | **12.14x** |
| **Dot Product**| 1536 | 1-to-4 | AVX-512 | 25.8 ns | 38.7 M/s | 119.00 | **13.56x** |
| **Cosine** | 1536 | 1-to-4 | AVX-512 | 60.6 ns | 16.5 M/s | 152.19 | **6.21x** |

### 2a. Real-World Result: SIFT1M (1,000,000 real vectors, 128-dim)
Measured with `bench_sift` on the standard [SIFT1M](http://corpus-texmex.irisa.fr/) dataset, using its official exact ground truth (first 2,000 of the 10,000 queries), single query thread, M=16, efConstruction=100, on the laptop CPU above. The index was built with 8 threads in **201 s** (4,962 vectors/s). Brute force scans the same data at 35.6 QPS.

| efSearch | Recall@10 | QPS | Latency P50 | Latency P99 | Speedup vs brute force |
|:---:|:---:|:---:|:---:|:---:|:---:|
| 10 | 73.6% | 8,973 | 100 µs | 350 µs | 273x |
| 32 | 91.0% | 3,595 | 214 µs | 1.4 ms | 128x |
| 64 | 96.3% | 3,091 | 308 µs | 676 µs | 89x |
| 128 | 98.8% | 1,600 | 594 µs | 1.3 ms | 46x |
| 256 | 99.6% | 835 | 1.17 ms | 2.1 ms | 23.5x |

Laptop thermal throttling makes run-to-run QPS vary by roughly 10-20%.

Reproduce: download SIFT1M, then `./build/bench_sift --base sift_base.fvecs --query sift_query.fvecs --groundtruth sift_groundtruth.ivecs --threads 0`.

#### Head-to-head vs. hnswlib (same machine, same data)
[hnswlib](https://github.com/nmslib/hnswlib) is the standard reference HNSW implementation. `bench_vs_hnswlib` builds both indexes in one process on the full 1M SIFT vectors (M=16, efConstruction=100, 8 build threads, same compiler and `-march=native`), then times both with an identical single-threaded query loop against the official ground truth:

| efSearch | hnswlib recall | hnswlib QPS | this engine recall | this engine QPS |
|:---:|:---:|:---:|:---:|:---:|
| 32 | 87.9% | 5,847 | 91.0% | 4,691 |
| 64 | 95.2% | 3,587 | 96.3% | 2,728 |
| 128 | 98.3% | 1,962 | 98.8% | 1,534 |
| 256 | 99.5% | 1,064 | 99.6% | 792 |

Build time (8 threads): hnswlib **138 s**, this engine **250 s**.

How to read it: at the same `efSearch` this engine reaches 0.5-3 points *higher* recall but does ~20-25% fewer queries per second. Interpolated to equal recall (about 96% and 98%), it is **roughly 8-11% slower than hnswlib** on search, and **about 1.8x slower to build**. It is competitive, not faster. Results come from one laptop and one dataset; treat them as indicative. Reproduce with `git clone --depth 1 https://github.com/nmslib/hnswlib data/hnswlib`, re-run CMake, then `./build/bench_vs_hnswlib data/sift/sift_base.fvecs data/sift/sift_query.fvecs data/sift/sift_groundtruth.ivecs 8 2000`.

### 2b. Small Synthetic Datasets
> **Note:** The tables below come from small synthetic datasets (~10k vectors, 128-dim, Gaussian clusters) generated by `bench_hnsw_index`, not from real data. At this size brute force is already fast (~120 µs/query), so HNSW's advantage is small; on uniform random vectors it is slower than brute force at high recall. Use the SIFT1M table above for realistic expectations.

HNSW graph indexing with heuristic edge diversity achieves sub-millisecond query latencies across varying exploration depths:

| Configuration (`efSearch`) | Recall@10 | Throughput (QPS) | Latency P50 | Latency P90 | Latency P99 | Speedup vs Flat |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| `efSearch = 10` | 48.7% | **60,598 QPS** | 14.4 µs | 21.0 µs | 32.1 µs | **8.7x** |
| `efSearch = 24` | 65.6% | **37,072 QPS** | 25.3 µs | 30.2 µs | 51.7 µs | **4.9x** |
| `efSearch = 64` | 77.2% | **17,312 QPS** | 48.3 µs | 83.3 µs | 173.0 µs | **2.6x** |
| `efSearch = 128` | 85.8% | **10,460 QPS** | 78.9 µs | 145.0 µs | 266.5 µs | **1.6x** |
| `efSearch = 200` | **91.1%** | **7,981 QPS** | 108.5 µs | 178.9 µs | 366.0 µs | **1.2x** |
| *Flat Index Baseline* | *100.0%* | *6,575 QPS* | *125.2 µs* | *212.3 µs* | *429.5 µs* | *1.0x* |

### 3. INT8 Scalar Quantization (SQ8): 75% Memory Reduction
Affine quantization ($q_i = \text{round}(255 \times (x_i - \min)/(\max - \min))$) compresses 32-bit floats into 8-bit unsigned integers:

| Embedding Dimension | Raw FP32 RAM | Quantized SQ8 RAM | Memory Savings | Recall@10 Loss | Search QPS Gain |
|:---:|:---:|:---:|:---:|:---:|:---:|
| **128** (SIFT) | 4.88 MB | **1.22 MB** | **75.00%** | -0.62% (99.38% Recall) | **+24.3% QPS** |
| **768** (BERT) | 29.30 MB | **7.32 MB** | **75.00%** | < 0.8% | **+18.5% QPS** |
| **1536** (OpenAI) | 58.59 MB | **14.65 MB** | **75.00%** | < 1.0% | **+15.2% QPS** |
| **1,000,000 Vectors (1536-dim)** | ~6.14 GB | **~1.54 GB** | **75.00%** | not measured (extrapolated) | n/a (memory math only) |

> **Quantization Throughput:** AVX2-accelerated quantization encodes vectors at **14,158,290 vectors/sec (6,913 MB/s)**, achieving a **32.2x speedup** over scalar quantization loops.

### 4. Zero-Copy Serialization & Memory-Mapped (mmap) Query Engine
Indices are written in a binary aligned format with 256-byte header metadata and 64-byte payload offsets. Querying directly via `mmap` eliminates heap loading overhead:

| Index Type | Serialized File Size | Heap Load Time | Mmap Open Time | Startup Acceleration | Result Parity |
|:---|:---:|:---:|:---:|:---:|:---:|
| **FlatIndex (FP32)** | 4.96 MB | 18.02 ms | **162.4 µs** | **110.9x faster** | 100% Exact Match |
| **HnswIndex (FP32 Graph)** | 6.45 MB | 59.45 ms | **153.6 µs** | **387.1x faster** | 100% Exact Match |
| **FlatIndexSQ8 (INT8)** | 1.37 MB | 9.75 ms | **145.0 µs** | **67.3x faster** | 100% Exact Match |
| **HnswIndexSQ8 (INT8 Graph)** | 2.87 MB | 49.39 ms | **148.6 µs** | **332.4x faster** | 100% Exact Match |

---

## Quickstart Guide

### Prerequisites
- Modern C++20 compiler: GCC 11+, Clang 13+, or MSVC 2022+
- CMake 3.20+
- Ninja build system

### 1-Command Build & Verification
```bash
# Configure and build in Release mode
cmake -B build -G Ninja
cmake --build build

# Run all 8 automated unit test suites
ctest --test-dir build --output-on-failure
```

### Run Benchmarks
```bash
# Microbenchmark distance kernels (Scalar vs AVX2 vs AVX-512)
./build/bench_distance

# Benchmark INT8 scalar quantization throughput and memory
./build/bench_quantization

# Benchmark binary persistence and zero-copy mmap startup
./build/bench_serialization

# Benchmark HNSW graph construction and Recall@K curves
./build/bench_hnsw_index
```

### Run the Interactive CLI Demo
```bash
# Run automated demonstration walkthrough
./build/demo --vectors 10000

# Run in interactive shell mode to query nearest neighbors live
./build/demo --vectors 10000 --interactive
```

---

## C-API & Python FFI Integration

The engine exports a pure C-ABI shared library (`libhnsw.dll` / `libhnsw.so`) with opaque handles, extern "C" linkage, and thread-local error handling.

### Complete Runnable Python Example (`ctypes`)
```python
import ctypes
import os

# Load standalone shared library (zero external dependencies)
dll_path = os.path.abspath("build/libhnsw.dll" if os.name == "nt" else "build/libhnsw.so")
hnsw = ctypes.CDLL(dll_path)

# Configure parameter types and return signatures
hnsw.hnsw_create_index.argtypes = [ctypes.c_size_t, ctypes.c_int, ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)]
hnsw.hnsw_create_index.restype = ctypes.c_int

hnsw.hnsw_add.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.POINTER(ctypes.c_float)]
hnsw.hnsw_add.restype = ctypes.c_int

hnsw.hnsw_search.argtypes = [
    ctypes.c_void_p, ctypes.POINTER(ctypes.c_float), ctypes.c_size_t,
    ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_size_t)
]
hnsw.hnsw_search.restype = ctypes.c_int

hnsw.hnsw_save.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
hnsw.hnsw_save.restype = ctypes.c_int

hnsw.hnsw_load.argtypes = [ctypes.c_char_p, ctypes.POINTER(ctypes.c_void_p)]
hnsw.hnsw_load.restype = ctypes.c_int

hnsw.hnsw_mmap_open.argtypes = [ctypes.c_char_p, ctypes.POINTER(ctypes.c_void_p)]
hnsw.hnsw_mmap_open.restype = ctypes.c_int

hnsw.hnsw_mmap_search.argtypes = hnsw.hnsw_search.argtypes
hnsw.hnsw_mmap_search.restype = ctypes.c_int

hnsw.hnsw_free.argtypes = [ctypes.c_void_p]
hnsw.hnsw_free.restype = None

hnsw.hnsw_free_mmap.argtypes = [ctypes.c_void_p]
hnsw.hnsw_free_mmap.restype = None

# 1. Create an in-memory HNSW index (Dimension = 4, Metric = L2)
index = ctypes.c_void_p()
assert hnsw.hnsw_create_index(4, 0, None, ctypes.byref(index)) == 0

# 2. Insert vectors
embeddings = [
    (101, [1.0, 0.0, 0.0, 0.0]),
    (102, [0.0, 1.0, 0.0, 0.0]),
    (103, [0.0, 0.0, 1.0, 0.0]),
]
for vec_id, vec in embeddings:
    c_vec = (ctypes.c_float * 4)(*vec)
    assert hnsw.hnsw_add(index, vec_id, c_vec) == 0

# 3. Query Top-2 Nearest Neighbors
query = (ctypes.c_float * 4)(1.0, 0.1, 0.0, 0.0)
top_k = 2
out_ids = (ctypes.c_uint64 * top_k)()
out_dists = (ctypes.c_float * top_k)()
out_count = ctypes.c_size_t(0)

assert hnsw.hnsw_search(index, query, top_k, out_ids, out_dists, ctypes.byref(out_count)) == 0
print(f"Top-1 Neighbor: ID {out_ids[0]} (Distance: {out_dists[0]:.4f})")
# Top-1 Neighbor: ID 101 (Distance: 0.0100)

# 4. Serialize to disk and perform instant zero-copy mmap search
file_path = b"test_index.bin"
assert hnsw.hnsw_save(index, file_path) == 0
hnsw.hnsw_free(index)

# Open index file in <200 microseconds directly from disk via mmap
mmap_index = ctypes.c_void_p()
assert hnsw.hnsw_mmap_open(file_path, ctypes.byref(mmap_index)) == 0
assert hnsw.hnsw_mmap_search(mmap_index, query, top_k, out_ids, out_dists, ctypes.byref(out_count)) == 0
print(f"Mmap Query Result: ID {out_ids[0]} (Distance: {out_dists[0]:.4f})")
hnsw.hnsw_free_mmap(mmap_index)

# 5. Alternatively, reload into mutable heap memory to continue adding vectors
loaded_index = ctypes.c_void_p()
assert hnsw.hnsw_load(file_path, ctypes.byref(loaded_index)) == 0
new_vec = (ctypes.c_float * 4)(0.0, 0.0, 0.0, 1.0)
assert hnsw.hnsw_add(loaded_index, 104, new_vec) == 0
hnsw.hnsw_free(loaded_index)

os.remove("test_index.bin")
```

---

## Design Decisions & Engineering Trade-Offs

### 1. 1-to-4 Batch Distance Kernels vs. 1-to-1 Processing
* **Problem:** In high-dimensional space, computing distance between a query vector $q$ and a candidate vector $v$ repeatedly underutilizes CPU execution ports and causes high register churn.
* **Solution:** We implemented 1-to-4 batch kernels where the query vector $q$ is broadcast or held in register sets while 4 candidate vectors are evaluated simultaneously.
* **Trade-off:**
  - *Compute Throughput:* Quadruples instruction-level parallelism (ILP) and achieves up to 152 GFLOPS on AVX-512.
  - *Branch Overhead:* During greedy graph hops, candidate counts are not always multiples of 4. We solve this with an AVX-512 masked remainder load (`_mm512_maskz_loadu_ps`) and AVX2 tail loops, eliminating trailing scalar penalties.

### 2. Heuristic Edge Pruning with Alpha-Slack ($\alpha \ge 1.0$)
* **Problem:** Standard $k$-nearest neighbor graphs suffer from "triangular redundancy": clustered nodes connect to the exact same neighbors, forming dense cliques without directional exit paths.
* **Solution:** Malkov & Yashunin's diversity heuristic selects candidate $e$ if and only if $\mathcal{D}(e, u) < \alpha \cdot \mathcal{D}(e, w)$ for all already-selected neighbors $w \in W$.
* **Trade-off:**
  - Setting $\alpha = 1.0$ produces standard HNSW.
  - Setting $\alpha \in [1.1, 1.4]$ (alpha-slack) prevents isolated semantic islands in clustered data (e.g. multi-modal embeddings) by preserving slightly suboptimal directional bridges, boosting Recall@K by 5–15% at equal beam depth.

### 3. Asymmetric INT8 Scalar Quantization (SQ8)
* **Problem:** Storing 1,000,000 1536-dimensional embeddings in 32-bit floats requires ~6.14 GB RAM, exceeding LLC capacity and saturating memory bus bandwidth ($0.5 \text{ FLOPs/Byte}$ arithmetic intensity).
* **Solution:** Quantize base vectors into 8-bit unsigned integers while keeping query vectors uncompressed in FP32. Asymmetric distance is computed using AVX2 integer dot-product intrinsics (`_mm256_maddubs_epi16` and `_mm256_madd_epi16`).
* **Trade-off:**
  - *Memory:* Reduces RAM footprint by **75.0%** (1M 1536-dim embeddings drop from 6.1 GB to 1.5 GB).
  - *Recall:* Retains **>99%** of ground truth top-k accuracy.
  - *Speed:* Due to smaller memory bandwidth pressure, SQ8 graph search achieves **1.24x higher QPS** than unquantized FP32 search.

### 4. Zero-Copy Persistence & Memory Mapping (`mmap`)
* **Problem:** Deserializing multi-gigabyte graph indexes into heap allocations requires allocating millions of node objects, taking dozens of seconds on cold starts.
* **Solution:** We designed an aligned binary file structure with a 256-byte static header, 64-byte aligned vector storage, and contiguous adjacency tables. On startup, the file is mapped into virtual memory (`CreateFileMapping` on Windows / `mmap` on POSIX).
* **Trade-off:**
  - *Startup Time:* Drops from **~60 ms** (for small indexes) or **~30 s** (for large indexes) down to **150 µs** (**387x acceleration**).
  - *Operating System Caching:* The OS kernel pages index segments into RAM on-demand, allowing multiple processes to share the exact same physical memory pages read-only without duplication.

---

## Repository Structure

```
CUDA-2/
├── include/
│   └── hnsw/
│       ├── c_api.h               # Clean C-ABI exports (handles, enums, functions)
│       ├── common.hpp            # 64-byte AlignedAllocator & core types
│       ├── dataset_loader.hpp    # SIFT1M fvecs / ivecs binary parser
│       ├── distance.hpp          # Distance function signatures & metrics
│       ├── flat_index.hpp        # FP32 linear brute-force baseline
│       ├── flat_index_sq8.hpp    # INT8 SQ8 linear baseline
│       ├── hnsw_index.hpp        # FP32 multi-layer HNSW graph index
│       ├── hnsw_index_sq8.hpp    # INT8 SQ8 multi-layer HNSW graph index
│       ├── quantization.hpp      # Scalar Quantization routines & kernels
│       ├── serialization.hpp     # Persistence format & mmap query classes
│       └── synthetic.hpp          # Multi-distribution synthetic vector generator
├── src/
│   ├── c_api.cpp                 # C-ABI implementation with thread-local error handling
│   ├── dataset_loader.cpp        # Dataset parsing logic
│   ├── distance_avx2.cpp         # AVX2 + FMA distance kernels
│   ├── distance_avx512.cpp       # AVX-512 distance kernels & masked loads
│   ├── distance_dispatch.cpp     # CPUID dynamic SIMD dispatching
│   ├── distance_scalar.cpp       # Exact scalar reference kernels
│   ├── flat_index.cpp            # Flat index implementations
│   ├── flat_index_sq8.cpp        # Flat SQ8 implementations
│   ├── hnsw_index.cpp            # HNSW routing & diversity pruning
│   ├── hnsw_index_sq8.cpp        # HNSW SQ8 routing & asymmetric search
│   ├── quantization.cpp          # Quantization encoding / decoding
│   └── serialization.cpp         # Binary serialization & mmap search
├── benchmarks/
│   ├── bench_distance.cpp        # Distance kernel microbenchmarks
│   ├── bench_flat_index.cpp      # Brute force search benchmarks
│   ├── bench_hnsw_index.cpp      # HNSW graph latency & recall curves
│   ├── bench_quantization.cpp    # SQ8 throughput & memory benchmarks
│   ├── bench_serialization.cpp   # Mmap startup & persistence benchmarks
│   └── bench_sift.cpp            # SIFT1M evaluation harness
├── examples/
│   └── demo.cpp                  # Interactive CLI demonstration
├── tests/
│   ├── test_framework.hpp        # Lightweight test runner
│   ├── test_c_api.cpp            # C-ABI unit tests (FP32, SQ8, mmap, errors)
│   ├── test_dataset_loader.cpp   # Dataset loader unit tests
│   ├── test_distance.cpp         # SIMD vs scalar parity unit tests
│   ├── test_flat_index.cpp       # Flat index unit tests
│   ├── test_hnsw_index.cpp       # HNSW graph unit tests
│   ├── test_quantization.cpp     # SQ8 quantization unit tests
│   ├── test_serialization.cpp    # Binary persistence & mmap parity tests
│   └── test_synthetic.cpp        # Synthetic vector distribution tests
├── docs/
│   └── LINKEDIN_POST.md          # High-engagement technical post draft
├── CMakeLists.txt                # Build configuration (C++20, Ninja, MinGW/MSVC)
├── RESEARCH.md                   # Mathematical foundations & hardware analysis
├── SPECIFICATION.md              # Engineering specification & milestone roadmap
└── README.md                     # Production documentation
```

---

## License
MIT License. Free for academic, personal, and commercial engineering use.
