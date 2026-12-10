#include "hnsw/c_api.h"
#include "hnsw/hnsw_index.hpp"
#include "hnsw/hnsw_index_sq8.hpp"
#include "hnsw/serialization.hpp"

#include <string>
#include <string_view>
#include <memory>
#include <vector>
#include <span>
#include <cmath>
#include <filesystem>
#include <ios>
#include <new>
#include <stdexcept>

struct hnsw_index_s {
    enum class Kind { FP32, SQ8 } kind{Kind::FP32};
    std::unique_ptr<hnsw::HnswIndex> fp32_index;
    std::unique_ptr<hnsw::HnswIndexSQ8> sq8_index;
    size_t dimension{0};
    hnsw::MetricType metric{hnsw::MetricType::L2};
};

struct hnsw_mmap_index_s {
    enum class Kind { FP32, SQ8 } kind{Kind::FP32};
    std::unique_ptr<hnsw::MmapHnswIndex> fp32_mmap;
    std::unique_ptr<hnsw::MmapHnswIndexSQ8> sq8_mmap;
    size_t dimension{0};
    hnsw::MetricType metric{hnsw::MetricType::L2};
};

namespace {

thread_local std::string g_last_error;

void set_last_error(std::string_view msg) noexcept {
    try {
        g_last_error = msg;
    } catch (...) {
        // Suppress allocation failures in error reporting
    }
}

void clear_last_error() noexcept {
    g_last_error.clear();
}

bool convert_metric(hnsw_metric_t in_metric, hnsw::MetricType& out_metric) {
    switch (in_metric) {
        case HNSW_METRIC_L2:
            out_metric = hnsw::MetricType::L2;
            return true;
        case HNSW_METRIC_COSINE:
            out_metric = hnsw::MetricType::Cosine;
            return true;
        case HNSW_METRIC_DOT_PRODUCT:
            out_metric = hnsw::MetricType::DotProduct;
            return true;
        default:
            return false;
    }
}

bool convert_params(const hnsw_params_t* in_params, hnsw::HnswConfig& out_cfg, std::string& err) {
    if (!in_params) {
        return true;
    }
    if (in_params->m < 2) {
        err = "HNSW parameter m must be >= 2";
        return false;
    }
    if (in_params->max_m0 > 0 && in_params->max_m0 < in_params->m) {
        err = "HNSW parameter max_m0 must be >= m";
        return false;
    }
    if (in_params->ef_construction == 0) {
        err = "HNSW parameter ef_construction must be > 0";
        return false;
    }
    if (in_params->ef_search == 0) {
        err = "HNSW parameter ef_search must be > 0";
        return false;
    }
    if (std::isnan(in_params->alpha) || in_params->alpha < 1.0f) {
        err = "HNSW parameter alpha must be >= 1.0";
        return false;
    }
    out_cfg.m = in_params->m;
    out_cfg.max_m0 = in_params->max_m0 > 0 ? in_params->max_m0 : (2 * in_params->m);
    out_cfg.ef_construction = in_params->ef_construction;
    out_cfg.ef_search = in_params->ef_search;
    out_cfg.alpha = in_params->alpha;
    out_cfg.keep_pruned_connections = in_params->keep_pruned_connections != 0;
    out_cfg.random_seed = in_params->random_seed;
    return true;
}

hnsw_status_t map_invalid_arg(const std::invalid_argument& e) {
    set_last_error(e.what());
    std::string_view msg = e.what();
    if (msg.find("dimension") != std::string_view::npos ||
        msg.find("Dimension") != std::string_view::npos) {
        return HNSW_ERR_DIMENSION_MISMATCH;
    }
    return HNSW_ERR_INVALID_ARG;
}

} // namespace

extern "C" {

hnsw_status_t hnsw_default_params(hnsw_params_t* out_params) {
    if (!out_params) {
        set_last_error("out_params pointer is NULL");
        return HNSW_ERR_INVALID_ARG;
    }
    hnsw::HnswConfig cfg{};
    out_params->m = cfg.m;
    out_params->max_m0 = cfg.max_m0;
    out_params->ef_construction = cfg.ef_construction;
    out_params->ef_search = cfg.ef_search;
    out_params->alpha = cfg.alpha;
    out_params->keep_pruned_connections = cfg.keep_pruned_connections ? 1 : 0;
    out_params->random_seed = cfg.random_seed;
    clear_last_error();
    return HNSW_SUCCESS;
}

hnsw_status_t hnsw_create_index(
    size_t dimension,
    hnsw_metric_t metric,
    const hnsw_params_t* params,
    hnsw_index_t* out_index
) {
    if (!out_index) {
        set_last_error("out_index pointer is NULL");
        return HNSW_ERR_INVALID_ARG;
    }
    *out_index = nullptr;
    if (dimension == 0) {
        set_last_error("dimension must be strictly positive");
        return HNSW_ERR_INVALID_ARG;
    }
    hnsw::MetricType m{};
    if (!convert_metric(metric, m)) {
        set_last_error("Invalid metric type specified");
        return HNSW_ERR_INVALID_ARG;
    }
    hnsw::HnswConfig cfg{};
    std::string err;
    if (!convert_params(params, cfg, err)) {
        set_last_error(err);
        return HNSW_ERR_INVALID_ARG;
    }
    try {
        auto handle = std::make_unique<hnsw_index_s>();
        handle->kind = hnsw_index_s::Kind::FP32;
        handle->dimension = dimension;
        handle->metric = m;
        handle->fp32_index = std::make_unique<hnsw::HnswIndex>(dimension, m, cfg);
        *out_index = handle.release();
        clear_last_error();
        return HNSW_SUCCESS;
    } catch (const std::invalid_argument& e) {
        set_last_error(e.what());
        return HNSW_ERR_INVALID_ARG;
    } catch (const std::bad_alloc&) {
        set_last_error("Out of memory during index creation");
        return HNSW_ERR_OUT_OF_MEMORY;
    } catch (const std::exception& e) {
        set_last_error(e.what());
        return HNSW_ERR_INTERNAL;
    }
}

hnsw_status_t hnsw_create_index_sq8(
    size_t dimension,
    hnsw_metric_t metric,
    const hnsw_params_t* params,
    hnsw_index_t* out_index
) {
    if (!out_index) {
        set_last_error("out_index pointer is NULL");
        return HNSW_ERR_INVALID_ARG;
    }
    *out_index = nullptr;
    if (dimension == 0) {
        set_last_error("dimension must be strictly positive");
        return HNSW_ERR_INVALID_ARG;
    }
    hnsw::MetricType m{};
    if (!convert_metric(metric, m)) {
        set_last_error("Invalid metric type specified");
        return HNSW_ERR_INVALID_ARG;
    }
    hnsw::HnswConfig cfg{};
    std::string err;
    if (!convert_params(params, cfg, err)) {
        set_last_error(err);
        return HNSW_ERR_INVALID_ARG;
    }
    try {
        auto handle = std::make_unique<hnsw_index_s>();
        handle->kind = hnsw_index_s::Kind::SQ8;
        handle->dimension = dimension;
        handle->metric = m;
        handle->sq8_index = std::make_unique<hnsw::HnswIndexSQ8>(dimension, m, cfg);
        *out_index = handle.release();
        clear_last_error();
        return HNSW_SUCCESS;
    } catch (const std::invalid_argument& e) {
        set_last_error(e.what());
        return HNSW_ERR_INVALID_ARG;
    } catch (const std::bad_alloc&) {
        set_last_error("Out of memory during index creation");
        return HNSW_ERR_OUT_OF_MEMORY;
    } catch (const std::exception& e) {
        set_last_error(e.what());
        return HNSW_ERR_INTERNAL;
    }
}

hnsw_status_t hnsw_add(
    hnsw_index_t index,
    uint64_t id,
    const float* vector
) {
    if (!index) {
        set_last_error("index handle is NULL");
        return HNSW_ERR_INVALID_ARG;
    }
    if (!vector) {
        set_last_error("vector pointer is NULL");
        return HNSW_ERR_INVALID_ARG;
    }
    try {
        std::span<const float> vec_span(vector, index->dimension);
        if (index->kind == hnsw_index_s::Kind::FP32) {
            index->fp32_index->add(id, vec_span);
        } else {
            index->sq8_index->add(id, vec_span);
        }
        clear_last_error();
        return HNSW_SUCCESS;
    } catch (const std::invalid_argument& e) {
        return map_invalid_arg(e);
    } catch (const std::bad_alloc&) {
        set_last_error("Out of memory during vector insertion");
        return HNSW_ERR_OUT_OF_MEMORY;
    } catch (const std::exception& e) {
        set_last_error(e.what());
        return HNSW_ERR_INTERNAL;
    }
}

hnsw_status_t hnsw_add_batch(
    hnsw_index_t index,
    const uint64_t* ids,
    const float* vectors,
    size_t count
) {
    if (!index) {
        set_last_error("index handle is NULL");
        return HNSW_ERR_INVALID_ARG;
    }
    if (count == 0) {
        clear_last_error();
        return HNSW_SUCCESS;
    }
    if (!ids) {
        set_last_error("ids pointer is NULL");
        return HNSW_ERR_INVALID_ARG;
    }
    if (!vectors) {
        set_last_error("vectors pointer is NULL");
        return HNSW_ERR_INVALID_ARG;
    }
    try {
        std::span<const hnsw::VectorId> ids_span(ids, count);
        std::span<const float> flat_span(vectors, count * index->dimension);
        if (index->kind == hnsw_index_s::Kind::FP32) {
            index->fp32_index->add_batch(ids_span, flat_span);
        } else {
            index->sq8_index->add_batch(ids_span, flat_span);
        }
        clear_last_error();
        return HNSW_SUCCESS;
    } catch (const std::invalid_argument& e) {
        return map_invalid_arg(e);
    } catch (const std::bad_alloc&) {
        set_last_error("Out of memory during batch insertion");
        return HNSW_ERR_OUT_OF_MEMORY;
    } catch (const std::exception& e) {
        set_last_error(e.what());
        return HNSW_ERR_INTERNAL;
    }
}

hnsw_status_t hnsw_search(
    hnsw_index_t index,
    const float* query,
    size_t k,
    uint64_t* out_ids,
    float* out_distances,
    size_t* out_count
) {
    return hnsw_search_with_ef(index, query, k, 0, out_ids, out_distances, out_count);
}

hnsw_status_t hnsw_search_with_ef(
    hnsw_index_t index,
    const float* query,
    size_t k,
    size_t ef_search,
    uint64_t* out_ids,
    float* out_distances,
    size_t* out_count
) {
    if (!index) {
        set_last_error("index handle is NULL");
        return HNSW_ERR_INVALID_ARG;
    }
    if (!query) {
        set_last_error("query pointer is NULL");
        return HNSW_ERR_INVALID_ARG;
    }
    if (!out_count) {
        set_last_error("out_count pointer is NULL");
        return HNSW_ERR_INVALID_ARG;
    }
    *out_count = 0;
    if (k == 0) {
        clear_last_error();
        return HNSW_SUCCESS;
    }
    if (!out_ids) {
        set_last_error("out_ids pointer is NULL");
        return HNSW_ERR_INVALID_ARG;
    }
    if (!out_distances) {
        set_last_error("out_distances pointer is NULL");
        return HNSW_ERR_INVALID_ARG;
    }
    try {
        std::span<const float> query_span(query, index->dimension);
        std::vector<hnsw::SearchResult> results;
        if (index->kind == hnsw_index_s::Kind::FP32) {
            if (ef_search > 0) {
                results = index->fp32_index->search(query_span, k, ef_search);
            } else {
                results = index->fp32_index->search(query_span, k);
            }
        } else {
            if (ef_search > 0) {
                results = index->sq8_index->search(query_span, k, ef_search);
            } else {
                results = index->sq8_index->search(query_span, k);
            }
        }
        *out_count = results.size();
        for (size_t i = 0; i < results.size(); ++i) {
            out_ids[i] = results[i].id;
            out_distances[i] = results[i].distance;
        }
        clear_last_error();
        return HNSW_SUCCESS;
    } catch (const std::invalid_argument& e) {
        return map_invalid_arg(e);
    } catch (const std::bad_alloc&) {
        set_last_error("Out of memory during search query");
        return HNSW_ERR_OUT_OF_MEMORY;
    } catch (const std::exception& e) {
        set_last_error(e.what());
        return HNSW_ERR_INTERNAL;
    }
}

hnsw_status_t hnsw_save(
    hnsw_index_t index,
    const char* path
) {
    if (!index) {
        set_last_error("index handle is NULL");
        return HNSW_ERR_INVALID_ARG;
    }
    if (!path || *path == '\0') {
        set_last_error("path is NULL or empty");
        return HNSW_ERR_INVALID_ARG;
    }
    try {
        std::filesystem::path p(path);
        if (index->kind == hnsw_index_s::Kind::FP32) {
            index->fp32_index->save(p);
        } else {
            index->sq8_index->save(p);
        }
        clear_last_error();
        return HNSW_SUCCESS;
    } catch (const std::exception& e) {
        set_last_error(e.what());
        return HNSW_ERR_IO;
    }
}

hnsw_status_t hnsw_load(
    const char* path,
    hnsw_index_t* out_index
) {
    if (!out_index) {
        set_last_error("out_index pointer is NULL");
        return HNSW_ERR_INVALID_ARG;
    }
    *out_index = nullptr;
    if (!path || *path == '\0') {
        set_last_error("path is NULL or empty");
        return HNSW_ERR_INVALID_ARG;
    }
    try {
        std::filesystem::path p(path);
        if (!std::filesystem::exists(p)) {
            set_last_error("File does not exist: " + std::string(path));
            return HNSW_ERR_NOT_FOUND;
        }
        const auto header = hnsw::inspect_index_file(p);
        auto handle = std::make_unique<hnsw_index_s>();
        handle->dimension = static_cast<size_t>(header.dimension);
        handle->metric = static_cast<hnsw::MetricType>(header.metric_type);

        if (header.index_type == static_cast<uint32_t>(hnsw::IndexType::Hnsw)) {
            handle->kind = hnsw_index_s::Kind::FP32;
            handle->fp32_index = std::make_unique<hnsw::HnswIndex>(hnsw::load_hnsw_index(p));
        } else if (header.index_type == static_cast<uint32_t>(hnsw::IndexType::HnswSQ8)) {
            handle->kind = hnsw_index_s::Kind::SQ8;
            handle->sq8_index = std::make_unique<hnsw::HnswIndexSQ8>(hnsw::load_hnsw_index_sq8(p));
        } else {
            set_last_error("Unsupported index type in file: " + std::to_string(header.index_type));
            return HNSW_ERR_UNSUPPORTED;
        }

        *out_index = handle.release();
        clear_last_error();
        return HNSW_SUCCESS;
    } catch (const std::bad_alloc&) {
        set_last_error("Out of memory loading index");
        return HNSW_ERR_OUT_OF_MEMORY;
    } catch (const std::exception& e) {
        set_last_error(e.what());
        return HNSW_ERR_IO;
    }
}

hnsw_status_t hnsw_mmap_open(
    const char* path,
    hnsw_mmap_index_t* out_mmap
) {
    if (!out_mmap) {
        set_last_error("out_mmap pointer is NULL");
        return HNSW_ERR_INVALID_ARG;
    }
    *out_mmap = nullptr;
    if (!path || *path == '\0') {
        set_last_error("path is NULL or empty");
        return HNSW_ERR_INVALID_ARG;
    }
    try {
        std::filesystem::path p(path);
        if (!std::filesystem::exists(p)) {
            set_last_error("File does not exist: " + std::string(path));
            return HNSW_ERR_NOT_FOUND;
        }
        const auto header = hnsw::inspect_index_file(p);
        auto handle = std::make_unique<hnsw_mmap_index_s>();
        handle->dimension = static_cast<size_t>(header.dimension);
        handle->metric = static_cast<hnsw::MetricType>(header.metric_type);

        if (header.index_type == static_cast<uint32_t>(hnsw::IndexType::Hnsw)) {
            handle->kind = hnsw_mmap_index_s::Kind::FP32;
            handle->fp32_mmap = std::make_unique<hnsw::MmapHnswIndex>(p);
        } else if (header.index_type == static_cast<uint32_t>(hnsw::IndexType::HnswSQ8)) {
            handle->kind = hnsw_mmap_index_s::Kind::SQ8;
            handle->sq8_mmap = std::make_unique<hnsw::MmapHnswIndexSQ8>(p);
        } else {
            set_last_error("Unsupported index type in file: " + std::to_string(header.index_type));
            return HNSW_ERR_UNSUPPORTED;
        }

        *out_mmap = handle.release();
        clear_last_error();
        return HNSW_SUCCESS;
    } catch (const std::bad_alloc&) {
        set_last_error("Out of memory opening mmap index");
        return HNSW_ERR_OUT_OF_MEMORY;
    } catch (const std::exception& e) {
        set_last_error(e.what());
        return HNSW_ERR_IO;
    }
}

hnsw_status_t hnsw_mmap_search(
    hnsw_mmap_index_t mmap_index,
    const float* query,
    size_t k,
    uint64_t* out_ids,
    float* out_distances,
    size_t* out_count
) {
    return hnsw_mmap_search_with_ef(mmap_index, query, k, 0, out_ids, out_distances, out_count);
}

hnsw_status_t hnsw_mmap_search_with_ef(
    hnsw_mmap_index_t mmap_index,
    const float* query,
    size_t k,
    size_t ef_search,
    uint64_t* out_ids,
    float* out_distances,
    size_t* out_count
) {
    if (!mmap_index) {
        set_last_error("mmap_index handle is NULL");
        return HNSW_ERR_INVALID_ARG;
    }
    if (!query) {
        set_last_error("query pointer is NULL");
        return HNSW_ERR_INVALID_ARG;
    }
    if (!out_count) {
        set_last_error("out_count pointer is NULL");
        return HNSW_ERR_INVALID_ARG;
    }
    *out_count = 0;
    if (k == 0) {
        clear_last_error();
        return HNSW_SUCCESS;
    }
    if (!out_ids) {
        set_last_error("out_ids pointer is NULL");
        return HNSW_ERR_INVALID_ARG;
    }
    if (!out_distances) {
        set_last_error("out_distances pointer is NULL");
        return HNSW_ERR_INVALID_ARG;
    }
    try {
        std::span<const float> query_span(query, mmap_index->dimension);
        std::vector<hnsw::SearchResult> results;
        if (mmap_index->kind == hnsw_mmap_index_s::Kind::FP32) {
            if (ef_search > 0) {
                results = mmap_index->fp32_mmap->search(query_span, k, ef_search);
            } else {
                results = mmap_index->fp32_mmap->search(query_span, k);
            }
        } else {
            if (ef_search > 0) {
                results = mmap_index->sq8_mmap->search(query_span, k, ef_search);
            } else {
                results = mmap_index->sq8_mmap->search(query_span, k);
            }
        }
        *out_count = results.size();
        for (size_t i = 0; i < results.size(); ++i) {
            out_ids[i] = results[i].id;
            out_distances[i] = results[i].distance;
        }
        clear_last_error();
        return HNSW_SUCCESS;
    } catch (const std::invalid_argument& e) {
        return map_invalid_arg(e);
    } catch (const std::bad_alloc&) {
        set_last_error("Out of memory during mmap search");
        return HNSW_ERR_OUT_OF_MEMORY;
    } catch (const std::exception& e) {
        set_last_error(e.what());
        return HNSW_ERR_INTERNAL;
    }
}

void hnsw_free(hnsw_index_t index) {
    if (index) {
        delete index;
    }
}

void hnsw_free_mmap(hnsw_mmap_index_t mmap_index) {
    if (mmap_index) {
        delete mmap_index;
    }
}

const char* hnsw_get_last_error(void) {
    return g_last_error.c_str();
}

const char* hnsw_status_to_string(hnsw_status_t status) {
    switch (status) {
        case HNSW_SUCCESS:                return "HNSW_SUCCESS";
        case HNSW_ERR_INVALID_ARG:        return "HNSW_ERR_INVALID_ARG";
        case HNSW_ERR_IO:                 return "HNSW_ERR_IO";
        case HNSW_ERR_INTERNAL:           return "HNSW_ERR_INTERNAL";
        case HNSW_ERR_NOT_FOUND:          return "HNSW_ERR_NOT_FOUND";
        case HNSW_ERR_DIMENSION_MISMATCH: return "HNSW_ERR_DIMENSION_MISMATCH";
        case HNSW_ERR_OUT_OF_MEMORY:      return "HNSW_ERR_OUT_OF_MEMORY";
        case HNSW_ERR_UNSUPPORTED:        return "HNSW_ERR_UNSUPPORTED";
        default:                          return "HNSW_ERR_UNKNOWN";
    }
}

hnsw_status_t hnsw_get_size(hnsw_index_t index, size_t* out_size) {
    if (!index) {
        set_last_error("index handle is NULL");
        return HNSW_ERR_INVALID_ARG;
    }
    if (!out_size) {
        set_last_error("out_size pointer is NULL");
        return HNSW_ERR_INVALID_ARG;
    }
    if (index->kind == hnsw_index_s::Kind::FP32) {
        *out_size = index->fp32_index->size();
    } else {
        *out_size = index->sq8_index->size();
    }
    clear_last_error();
    return HNSW_SUCCESS;
}

hnsw_status_t hnsw_get_dimension(hnsw_index_t index, size_t* out_dimension) {
    if (!index) {
        set_last_error("index handle is NULL");
        return HNSW_ERR_INVALID_ARG;
    }
    if (!out_dimension) {
        set_last_error("out_dimension pointer is NULL");
        return HNSW_ERR_INVALID_ARG;
    }
    *out_dimension = index->dimension;
    clear_last_error();
    return HNSW_SUCCESS;
}

hnsw_status_t hnsw_is_sq8(hnsw_index_t index, int* out_is_sq8) {
    if (!index) {
        set_last_error("index handle is NULL");
        return HNSW_ERR_INVALID_ARG;
    }
    if (!out_is_sq8) {
        set_last_error("out_is_sq8 pointer is NULL");
        return HNSW_ERR_INVALID_ARG;
    }
    *out_is_sq8 = (index->kind == hnsw_index_s::Kind::SQ8) ? 1 : 0;
    clear_last_error();
    return HNSW_SUCCESS;
}

hnsw_status_t hnsw_mmap_get_size(hnsw_mmap_index_t mmap_index, size_t* out_size) {
    if (!mmap_index) {
        set_last_error("mmap_index handle is NULL");
        return HNSW_ERR_INVALID_ARG;
    }
    if (!out_size) {
        set_last_error("out_size pointer is NULL");
        return HNSW_ERR_INVALID_ARG;
    }
    if (mmap_index->kind == hnsw_mmap_index_s::Kind::FP32) {
        *out_size = mmap_index->fp32_mmap->size();
    } else {
        *out_size = mmap_index->sq8_mmap->size();
    }
    clear_last_error();
    return HNSW_SUCCESS;
}

hnsw_status_t hnsw_mmap_get_dimension(hnsw_mmap_index_t mmap_index, size_t* out_dimension) {
    if (!mmap_index) {
        set_last_error("mmap_index handle is NULL");
        return HNSW_ERR_INVALID_ARG;
    }
    if (!out_dimension) {
        set_last_error("out_dimension pointer is NULL");
        return HNSW_ERR_INVALID_ARG;
    }
    *out_dimension = mmap_index->dimension;
    clear_last_error();
    return HNSW_SUCCESS;
}

hnsw_status_t hnsw_mmap_is_sq8(hnsw_mmap_index_t mmap_index, int* out_is_sq8) {
    if (!mmap_index) {
        set_last_error("mmap_index handle is NULL");
        return HNSW_ERR_INVALID_ARG;
    }
    if (!out_is_sq8) {
        set_last_error("out_is_sq8 pointer is NULL");
        return HNSW_ERR_INVALID_ARG;
    }
    *out_is_sq8 = (mmap_index->kind == hnsw_mmap_index_s::Kind::SQ8) ? 1 : 0;
    clear_last_error();
    return HNSW_SUCCESS;
}

} // extern "C"
