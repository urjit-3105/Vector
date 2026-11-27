/**
 * @file c_api.h
 * @brief Clean, portable C-ABI interface for the HNSW Embedded Vector Search Engine.
 *
 * Designed for seamless Foreign Function Interface (FFI) bindings in
 * Python (ctypes/cffi), Rust, Go, Java (JNI/Panama), C#, and Node.js.
 */

#ifndef HNSW_C_API_H
#define HNSW_C_API_H

#include <stddef.h>
#include <stdint.h>

#if defined(_WIN32) || defined(__CYGWIN__)
    #if defined(HNSW_EXPORTS)
        #define HNSW_API __declspec(dllexport)
    #elif defined(HNSW_SHARED)
        #define HNSW_API __declspec(dllimport)
    #else
        #define HNSW_API
    #endif
#else
    #if defined(__GNUC__) && __GNUC__ >= 4
        #define HNSW_API __attribute__((visibility("default")))
    #else
        #define HNSW_API
    #endif
#endif

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief Error and status codes returned by all C-ABI functions.
 */
typedef enum hnsw_status_e {
    HNSW_SUCCESS                = 0,
    HNSW_ERR_INVALID_ARG        = 1,
    HNSW_ERR_IO                 = 2,
    HNSW_ERR_INTERNAL           = 3,
    HNSW_ERR_NOT_FOUND          = 4,
    HNSW_ERR_DIMENSION_MISMATCH = 5,
    HNSW_ERR_OUT_OF_MEMORY      = 6,
    HNSW_ERR_UNSUPPORTED        = 7,
    _HNSW_STATUS_FORCE_32BIT    = 0x7FFFFFFF
} hnsw_status_t;

/**
 * @brief Supported distance metric types.
 */
typedef enum hnsw_metric_e {
    HNSW_METRIC_L2              = 0,
    HNSW_METRIC_COSINE          = 1,
    HNSW_METRIC_DOT_PRODUCT     = 2,
    _HNSW_METRIC_FORCE_32BIT    = 0x7FFFFFFF
} hnsw_metric_t;

/**
 * @brief Opaque handle to an in-memory HNSW index (FP32 or INT8 SQ8).
 */
typedef struct hnsw_index_s* hnsw_index_t;

/**
 * @brief Opaque handle to a memory-mapped HNSW index on disk (zero-copy search).
 */
typedef struct hnsw_mmap_index_s* hnsw_mmap_index_t;

/**
 * @brief Graph construction and search hyperparameters.
 */
typedef struct hnsw_params_s {
    size_t   m;                       /**< Max outgoing edges per node for upper layers (default: 16) */
    size_t   max_m0;                  /**< Max outgoing edges per node for layer 0 (default: 32) */
    size_t   ef_construction;         /**< Exploration depth during build (default: 100) */
    size_t   ef_search;               /**< Exploration depth during search (default: 64) */
    float    alpha;                   /**< Diversity pruning slack heuristic (default: 1.0f) */
    int      keep_pruned_connections; /**< Non-zero to backfill connections up to M (default: 1) */
    uint64_t random_seed;             /**< Seed for exponential level RNG (default: 42) */
} hnsw_params_t;

/**
 * @brief Fills the parameter struct with optimal default values.
 *
 * @param out_params Pointer to parameter struct to initialize.
 * @return HNSW_SUCCESS on success, or HNSW_ERR_INVALID_ARG if out_params is NULL.
 */
HNSW_API hnsw_status_t hnsw_default_params(hnsw_params_t* out_params);

/**
 * @brief Creates a new unquantized FP32 HNSW index.
 *
 * @param dimension Dimensionality of vector embeddings (must be > 0).
 * @param metric Distance metric (L2, Cosine, or DotProduct).
 * @param params Pointer to hyperparameters, or NULL to use defaults.
 * @param out_index Pointer to receive the allocated index handle.
 * @return Status code.
 */
HNSW_API hnsw_status_t hnsw_create_index(
    size_t dimension,
    hnsw_metric_t metric,
    const hnsw_params_t* params,
    hnsw_index_t* out_index
);

/**
 * @brief Creates a new 8-bit Scalar Quantized (SQ8) HNSW index.
 *
 * Compresses 32-bit floats into 8-bit unsigned integers with 75% memory savings
 * and asymmetric SIMD distance queries.
 *
 * @param dimension Dimensionality of vector embeddings (must be > 0).
 * @param metric Distance metric (L2, Cosine, or DotProduct).
 * @param params Pointer to hyperparameters, or NULL to use defaults.
 * @param out_index Pointer to receive the allocated index handle.
 * @return Status code.
 */
HNSW_API hnsw_status_t hnsw_create_index_sq8(
    size_t dimension,
    hnsw_metric_t metric,
    const hnsw_params_t* params,
    hnsw_index_t* out_index
);

/**
 * @brief Inserts a single vector into the index with an external ID.
 *
 * @param index Index handle.
 * @param id External 64-bit unique identifier.
 * @param vector Pointer to floating-point array of length dimension.
 * @return Status code.
 */
HNSW_API hnsw_status_t hnsw_add(
    hnsw_index_t index,
    uint64_t id,
    const float* vector
);

/**
 * @brief Inserts a batch of vectors into the index.
 *
 * @param index Index handle.
 * @param ids Array of external 64-bit unique identifiers of length count.
 * @param vectors Contiguous float array of shape [count, dimension].
 * @param count Number of vectors in the batch.
 * @return Status code.
 */
HNSW_API hnsw_status_t hnsw_add_batch(
    hnsw_index_t index,
    const uint64_t* ids,
    const float* vectors,
    size_t count
);

/**
 * @brief Performs approximate Top-K nearest neighbor search using default ef_search.
 *
 * @param index Index handle.
 * @param query Pointer to floating-point query vector of length dimension.
 * @param k Number of nearest neighbors to retrieve.
 * @param out_ids Pre-allocated array of size at least k to receive neighbor IDs.
 * @param out_distances Pre-allocated array of size at least k to receive neighbor distances.
 * @param out_count Pointer to receive the actual number of neighbors returned (<= k).
 * @return Status code.
 */
HNSW_API hnsw_status_t hnsw_search(
    hnsw_index_t index,
    const float* query,
    size_t k,
    uint64_t* out_ids,
    float* out_distances,
    size_t* out_count
);

/**
 * @brief Performs approximate Top-K nearest neighbor search with custom ef_search.
 *
 * @param index Index handle.
 * @param query Pointer to floating-point query vector of length dimension.
 * @param k Number of nearest neighbors to retrieve.
 * @param ef_search Beam exploration depth (pass 0 to use configured ef_search).
 * @param out_ids Pre-allocated array of size at least k to receive neighbor IDs (may be NULL if k == 0).
 * @param out_distances Pre-allocated array of size at least k to receive neighbor distances (may be NULL if k == 0).
 * @param out_count Pointer to receive the actual number of neighbors returned (<= k).
 * @return Status code.
 */
HNSW_API hnsw_status_t hnsw_search_with_ef(
    hnsw_index_t index,
    const float* query,
    size_t k,
    size_t ef_search,
    uint64_t* out_ids,
    float* out_distances,
    size_t* out_count
);

/**
 * @brief Persists the in-memory index to disk in binary zero-copy format.
 *
 * @param index Index handle.
 * @param path Filepath on disk where the index should be written.
 * @return Status code.
 */
HNSW_API hnsw_status_t hnsw_save(
    hnsw_index_t index,
    const char* path
);

/**
 * @brief Loads an index file from disk into heap memory (mutable in-memory hnsw_index_t).
 *
 * Automatically detects whether the serialized index is FP32 or SQ8.
 *
 * @param path Filepath of the serialized index.
 * @param out_index Pointer to receive the allocated index handle.
 * @return Status code.
 */
HNSW_API hnsw_status_t hnsw_load(
    const char* path,
    hnsw_index_t* out_index
);

/**
 * @brief Opens an index file via zero-copy memory mapping without loading into heap.
 *
 * Detects whether the serialized index is FP32 or SQ8 automatically.
 *
 * @param path Filepath of the serialized index.
 * @param out_mmap Pointer to receive the allocated mmap index handle.
 * @return Status code.
 */
HNSW_API hnsw_status_t hnsw_mmap_open(
    const char* path,
    hnsw_mmap_index_t* out_mmap
);

/**
 * @brief Performs approximate Top-K search directly against memory-mapped disk file.
 *
 * @param mmap_index Memory-mapped index handle.
 * @param query Pointer to floating-point query vector of length dimension.
 * @param k Number of nearest neighbors to retrieve.
 * @param out_ids Pre-allocated array of size at least k to receive neighbor IDs (may be NULL if k == 0).
 * @param out_distances Pre-allocated array of size at least k to receive neighbor distances (may be NULL if k == 0).
 * @param out_count Pointer to receive the actual number of neighbors returned (<= k).
 * @return Status code.
 */
HNSW_API hnsw_status_t hnsw_mmap_search(
    hnsw_mmap_index_t mmap_index,
    const float* query,
    size_t k,
    uint64_t* out_ids,
    float* out_distances,
    size_t* out_count
);

/**
 * @brief Performs approximate Top-K search against memory-mapped file with custom ef_search.
 *
 * @param mmap_index Memory-mapped index handle.
 * @param query Pointer to floating-point query vector of length dimension.
 * @param k Number of nearest neighbors to retrieve.
 * @param ef_search Beam exploration depth (pass 0 to use configured ef_search).
 * @param out_ids Pre-allocated array of size at least k to receive neighbor IDs (may be NULL if k == 0).
 * @param out_distances Pre-allocated array of size at least k to receive neighbor distances (may be NULL if k == 0).
 * @param out_count Pointer to receive the actual number of neighbors returned (<= k).
 * @return Status code.
 */
HNSW_API hnsw_status_t hnsw_mmap_search_with_ef(
    hnsw_mmap_index_t mmap_index,
    const float* query,
    size_t k,
    size_t ef_search,
    uint64_t* out_ids,
    float* out_distances,
    size_t* out_count
);

/**
 * @brief Frees an in-memory index handle and its associated resources.
 *
 * Safe to call with NULL.
 *
 * @param index Handle to destroy.
 */
HNSW_API void hnsw_free(hnsw_index_t index);

/**
 * @brief Unmaps and closes a memory-mapped index handle.
 *
 * Safe to call with NULL.
 *
 * @param mmap_index Handle to destroy.
 */
HNSW_API void hnsw_free_mmap(hnsw_mmap_index_t mmap_index);

/**
 * @brief Retrieves the descriptive error string for the last failure on this thread.
 *
 * @return Null-terminated string. Returns empty string "" if the last call succeeded.
 */
HNSW_API const char* hnsw_get_last_error(void);

/**
 * @brief Returns a static string representation of a status code.
 *
 * @param status Status code.
 * @return Null-terminated string (e.g., "HNSW_SUCCESS", "HNSW_ERR_INVALID_ARG").
 */
HNSW_API const char* hnsw_status_to_string(hnsw_status_t status);

/**
 * @brief Queries the number of indexed vectors in an in-memory index.
 */
HNSW_API hnsw_status_t hnsw_get_size(hnsw_index_t index, size_t* out_size);

/**
 * @brief Queries vector dimensionality of an in-memory index.
 */
HNSW_API hnsw_status_t hnsw_get_dimension(hnsw_index_t index, size_t* out_dimension);

/**
 * @brief Checks if an in-memory index is SQ8 quantized.
 *
 * @param index Index handle.
 * @param out_is_sq8 Set to 1 if SQ8, 0 if FP32.
 */
HNSW_API hnsw_status_t hnsw_is_sq8(hnsw_index_t index, int* out_is_sq8);

/**
 * @brief Queries the number of indexed vectors in a memory-mapped index.
 */
HNSW_API hnsw_status_t hnsw_mmap_get_size(hnsw_mmap_index_t mmap_index, size_t* out_size);

/**
 * @brief Queries vector dimensionality of a memory-mapped index.
 */
HNSW_API hnsw_status_t hnsw_mmap_get_dimension(hnsw_mmap_index_t mmap_index, size_t* out_dimension);

/**
 * @brief Checks if a memory-mapped index is SQ8 quantized.
 *
 * @param mmap_index Memory-mapped index handle.
 * @param out_is_sq8 Set to 1 if SQ8, 0 if FP32.
 */
HNSW_API hnsw_status_t hnsw_mmap_is_sq8(hnsw_mmap_index_t mmap_index, int* out_is_sq8);

#ifdef __cplusplus
}
#endif

#endif /* HNSW_C_API_H */
