# Project Specification: Fast Embedded Vector Search Engine (HNSW + SIMD)

## 1. Project Overview & Pitch
A high-performance, embedded vector search engine built from scratch in C++20 or Rust, designed for sub-millisecond approximate nearest neighbor (ANN) search over high-dimensional vector embeddings on modern CPUs without requiring GPUs or external database services.

### The LinkedIn / Recruiter Hook
> *"Instead of relying on heavy black-box vector databases, I engineered an embedded vector search engine from scratch using Hierarchical Navigable Small World (HNSW) graphs and hardware-level AVX2/AVX-512 SIMD intrinsics. It indexes 1M vectors, applies 8-bit scalar quantization to reduce memory by 75%, and answers top-k queries in <2ms with >95% recall."*

---

## 2. Core Architecture & Modules

```
                    ┌───────────────────────────────────────────────┐
                    │               User Query Vector               │
                    └───────────────────────┬───────────────────────┘
                                            │
                                            ▼
                    ┌───────────────────────────────────────────────┐
                    │    SIMD Distance Metric (AVX2 / FMA / NEON)   │
                    │   - L2 Squared Distance                       │
                    │   - Cosine Similarity / Inner Product         │
                    └───────────────────────┬───────────────────────┘
                                            │
                                            ▼
┌───────────────────────────────────────────────────────────────────────────────────┐
│                           HNSW Graph Index Hierarchy                              │
│                                                                                   │
│  Layer 3: (Coarse)    [Node A] ───────────────────────────> [Node Z]             │
│                            │                                     │                │
│  Layer 2:                  v                                     v                │
│                       [Node A] ─────────> [Node M] ───────> [Node Z]              │
│                            │                 │                   │                │
│  Layer 1:                  v                 v                   v                │
│                       [Node A] ─> [Node D] ─> [Node M] ─> ... ─> [Node Z]        │
│                            │         │         │                   │              │
│  Layer 0: (Base Data)      v         v         v                   v              │
│                       Dense Multi-Layer Graph with All Indexed Embeddings         │
└───────────────────────────────────────────┬───────────────────────────────────────┘
                                            │
                                            ▼
                    ┌───────────────────────────────────────────────┐
                    │    Quantization & Storage Engine              │
                    │   - Contiguous 64-byte aligned memory buffer  │
                    │   - Scalar Quantization (FP32 -> INT8)        │
                    │   - Zero-copy mmap disk persistence format    │
                    └───────────────────────────────────────────────┘
```

### Module 1: SIMD Distance Kernel
* **Purpose:** Hardware-accelerated computation of vector distances (hot path).
* **Key Features:**
  * Memory aligned buffers (`alignas(64)` for cache-line and AVX-512 friendly reads).
  * Explicit vector intrinsics:
    * AVX2 + FMA: `_mm256_fmadd_ps`, `_mm256_loadu_ps`
    * Auto-fallback to standard scalar loops when CPU flags are absent.
  * Distance metrics: Squared Euclidean ($L_2$), Cosine Distance, Dot Product (Inner Product).

### Module 2: HNSW Graph Index
* **Purpose:** Multi-layer graph index for fast logarithmic search $O(\log N)$.
* **Key Components:**
  * Exponential decay probability distribution for assigning node layer heights ($m_L = \frac{1}{\ln(M)}$).
  * Greedy search for upper layers to quickly find entry points into lower layers.
  * Heuristic neighbor selection (pruning redundant edges to maintain diverse graph connectivity).
  * Tunable hyperparameters:
    * `M`: Max edges per node (e.g., 16–32).
    * `efConstruction`: Exploration depth during index build (e.g., 100–200).
    * `efSearch`: Dynamic beam width during query time (e.g., 32–128).

### Module 3: Memory Layout & Scalar Quantization (SQ8)
* **Purpose:** Drastically reduce RAM usage while preserving high recall.
* **Key Components:**
  * Compresses 32-bit float dimensions into 8-bit unsigned integers:
    $$q_i = \text{round}\left(255 \times \frac{x_i - \min}{\max - \min}\right)$$
  * Fast asymmetric distance computation (quantized vector vs. unquantized query vector).
  * 75% reduction in RAM footprint (e.g., 1M 1536-dim embeddings drop from ~6.1 GB to ~1.5 GB).

### Module 4: Zero-Copy Disk Serialization
* **Purpose:** Instant index save/load without recomputing graph connections.
* **Key Components:**
  * Binary file format with magic headers, metadata, graph adjacency lists, and vector payloads.
  * Support for `mmap` backing: query the index directly from disk without loading the entire dataset into RAM first.

---

## 3. Technology Stack Options
* **Language:** Modern C++ (C++20) or Rust.
* **Build System:** CMake / Cargo.
* **Benchmarking:** Google Benchmark or Criterion.
* **Testing:** Catch2 / GoogleTest or native Rust test runner.
* **Datasets for Evaluation:**
  * SIFT1M (128-dim standard benchmark).
  * GloVe / FastText (300-dim word vectors).
  * OpenAI / Cohere synthetic text embeddings (768 or 1536 dimensions).

---

## 4. Engineering Milestones

- [x] **Milestone 1:** Baseline brute-force linear search (Flat index) + testing harness with synthetic vectors.
- [x] **Milestone 2:** Hand-written AVX2 / AVX-512 distance kernels with 1-to-4 batch distance kernels, masked remainder load, software prefetching, and microbenchmarks comparing against naive C++ loops.
- [x] **Milestone 3:** Core HNSW implementation (Insertion algorithm, greedy beam search, edge pruning).
- [x] **Milestone 4:** Benchmark against SIFT1M dataset (Measure Recall@K vs. QPS curve).
- [x] **Milestone 5:** INT8 Scalar Quantization (SQ8) support + memory benchmarks.
- [x] **Milestone 6:** Binary file persistence format (`save_index` / `load_index` / `mmap`).
- [x] **Milestone 7:** Clean interactive CLI / C-API demo + reproducible benchmark charts for GitHub README and LinkedIn.
