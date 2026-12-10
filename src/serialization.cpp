#include "hnsw/serialization.hpp"

#if defined(_WIN32) || defined(_WIN64)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
#include <cerrno>
#endif

#include <fstream>
#include <algorithm>
#include <cstring>
#include <chrono>
#include <queue>
#include <cmath>

namespace hnsw {

namespace {

constexpr size_t align_to(size_t val, size_t alignment = 64) noexcept {
    return (val + (alignment - 1)) & ~(alignment - 1);
}

void write_padding(std::ostream& out, size_t bytes, uint64_t& checksum) {
    if (bytes == 0) return;
    static constexpr uint8_t zeros[64] = {0};
    while (bytes > 0) {
        const size_t chunk = std::min(bytes, sizeof(zeros));
        out.write(reinterpret_cast<const char*>(zeros), static_cast<std::streamsize>(chunk));
        checksum = compute_checksum(zeros, chunk, checksum);
        bytes -= chunk;
    }
}

void atomic_rename(const std::filesystem::path& from, const std::filesystem::path& to) {
#if defined(_WIN32) || defined(_WIN64)
    std::wstring w_from = from.wstring();
    std::wstring w_to = to.wstring();
    if (!MoveFileExW(w_from.c_str(), w_to.c_str(), MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)) {
        const DWORD err = GetLastError();
        std::error_code ec;
        std::filesystem::remove(from, ec);
        throw std::runtime_error("Atomic rename failed to " + to.string() + " (error " + std::to_string(err) + ")");
    }
#else
    if (std::rename(from.c_str(), to.c_str()) != 0) {
        const int err = errno;
        std::error_code ec;
        std::filesystem::remove(from, ec);
        throw std::runtime_error("Atomic rename failed: " + std::string(std::strerror(err)));
    }
#endif
}

struct TempFileGuard {
    std::filesystem::path path;
    bool released{false};

    ~TempFileGuard() {
        if (!released && !path.empty()) {
            std::error_code ec;
            std::filesystem::remove(path, ec);
        }
    }
};

void validate_header(const FileHeader& header, uint64_t file_size, IndexType expected_type) {
    if (file_size < sizeof(FileHeader)) {
        throw std::runtime_error("File size is smaller than header size");
    }
    if (std::memcmp(header.magic, "HNSW", 4) != 0) {
        throw std::runtime_error("Invalid file format: bad magic header");
    }
    if (header.version != HNSW_VERSION) {
        throw std::runtime_error("Unsupported file format version: " + std::to_string(header.version));
    }
    if (header.endianness != HNSW_ENDIANNESS) {
        throw std::runtime_error("Endianness mismatch in index file");
    }
    if (header.index_type != static_cast<uint32_t>(expected_type)) {
        throw std::runtime_error("Index type mismatch: expected " + std::to_string(static_cast<uint32_t>(expected_type))
            + ", found " + std::to_string(header.index_type));
    }
    if (header.header_checksum != compute_header_checksum(header)) {
        throw std::runtime_error("Corrupted file header: header checksum mismatch");
    }
    if (header.metric_type > static_cast<uint32_t>(MetricType::DotProduct)) {
        throw std::runtime_error("Corrupted header: invalid metric type " + std::to_string(header.metric_type));
    }
    if (header.dimension == 0 || header.dimension > MAX_DATASET_DIMENSION) {
        throw std::runtime_error("Corrupted header: invalid vector dimension " + std::to_string(header.dimension));
    }
    if (file_size < header.total_file_size) {
        throw std::runtime_error("File is truncated: actual size " + std::to_string(file_size)
            + " is less than expected " + std::to_string(header.total_file_size));
    }
    if (header.ids_offset < sizeof(FileHeader) || (header.ids_offset % 64 != 0)) {
        throw std::runtime_error("Corrupted header: invalid ids_offset");
    }
    if (header.vectors_offset < header.ids_offset || (header.vectors_offset % 64 != 0)) {
        throw std::runtime_error("Corrupted header: invalid vectors_offset");
    }
    if (header.sq8_meta_offset < header.vectors_offset || (header.sq8_meta_offset % 64 != 0)) {
        throw std::runtime_error("Corrupted header: invalid sq8_meta_offset");
    }
    if (header.graph_offset < header.sq8_meta_offset || (header.graph_offset % 64 != 0)) {
        throw std::runtime_error("Corrupted header: invalid graph_offset");
    }

    const size_t expected_ids_bytes = header.count * sizeof(VectorId);
    if (header.ids_bytes != expected_ids_bytes) {
        throw std::runtime_error("Corrupted header: ids_bytes does not match count");
    }
    if (header.ids_offset + header.ids_bytes > header.vectors_offset) {
        throw std::runtime_error("Corrupted header: IDs section overlaps with vectors section");
    }

    size_t expected_vectors_bytes = 0;
    size_t expected_sq8_meta_bytes = 0;
    if (expected_type == IndexType::Flat) {
        expected_vectors_bytes = header.count * compute_padded_dimension(header.dimension) * sizeof(float);
    } else if (expected_type == IndexType::Hnsw) {
        expected_vectors_bytes = header.count * compute_padded_dimension(header.dimension) * sizeof(float);
    } else if (expected_type == IndexType::FlatSQ8) {
        expected_vectors_bytes = header.count * compute_padded_code_dimension(header.dimension) * sizeof(uint8_t);
        expected_sq8_meta_bytes = 2 * header.count * sizeof(float);
    } else if (expected_type == IndexType::HnswSQ8) {
        expected_vectors_bytes = header.count * compute_padded_code_dimension(header.dimension) * sizeof(uint8_t);
        expected_sq8_meta_bytes = 2 * header.count * sizeof(float);
    }

    if (header.vectors_bytes != expected_vectors_bytes) {
        throw std::runtime_error("Corrupted header: vectors_bytes does not match dimension and count");
    }
    if (header.vectors_offset + header.vectors_bytes > header.sq8_meta_offset) {
        throw std::runtime_error("Corrupted header: vectors section overlaps with SQ8 metadata section");
    }
    if (header.sq8_meta_bytes != expected_sq8_meta_bytes) {
        throw std::runtime_error("Corrupted header: sq8_meta_bytes does not match index specification");
    }
    if (header.sq8_meta_offset + header.sq8_meta_bytes > header.graph_offset) {
        throw std::runtime_error("Corrupted header: SQ8 metadata section overlaps with graph section");
    }

    if (expected_type == IndexType::Flat || expected_type == IndexType::FlatSQ8) {
        if (header.graph_bytes != 0) {
            throw std::runtime_error("Corrupted header: Flat index must have 0 graph_bytes");
        }
    } else {
        if (header.count > 0) {
            if (header.graph_bytes < header.count * sizeof(uint64_t)) {
                throw std::runtime_error("Corrupted header: HNSW graph_bytes is smaller than node offsets table");
            }
            if (header.enter_point >= header.count) {
                throw std::runtime_error("Corrupted header: enter_point exceeds node count");
            }
            if (header.max_level < 0 || header.max_level > HnswIndex::MAX_LEVEL) {
                throw std::runtime_error("Corrupted header: invalid max_level " + std::to_string(header.max_level));
            }
            if (header.m < 2) {
                throw std::runtime_error("Corrupted header: invalid M parameter " + std::to_string(header.m));
            }
            if (header.max_m0 < header.m) {
                throw std::runtime_error("Corrupted header: max_m0 cannot be smaller than M");
            }
            if (std::isnan(header.alpha) || header.alpha < 1.0f) {
                throw std::runtime_error("Corrupted header: invalid alpha parameter");
            }
        } else {
            if (header.max_level != -1) {
                throw std::runtime_error("Corrupted header: empty HNSW must have max_level == -1");
            }
        }
    }

    if (header.graph_offset + header.graph_bytes > header.total_file_size) {
        throw std::runtime_error("Corrupted header: graph section exceeds total file size");
    }
}

void validate_payload_checksum(std::istream& in, const FileHeader& header) {
    if (header.total_file_size <= sizeof(FileHeader)) {
        if (header.payload_checksum != FNV_OFFSET_BASIS && header.payload_checksum != 0) {
            throw std::runtime_error("Corrupted file payload: payload checksum mismatch");
        }
        return;
    }
    const auto orig_pos = in.tellg();
    in.seekg(sizeof(FileHeader));
    size_t remaining = header.total_file_size - sizeof(FileHeader);
    uint64_t hash = FNV_OFFSET_BASIS;
    char buffer[65536];
    while (remaining > 0) {
        const size_t to_read = std::min(remaining, sizeof(buffer));
        in.read(buffer, static_cast<std::streamsize>(to_read));
        if (!in) {
            throw std::runtime_error("Failed to read payload for checksum verification");
        }
        hash = compute_checksum(buffer, to_read, hash);
        remaining -= to_read;
    }
    if (hash != header.payload_checksum) {
        throw std::runtime_error("Corrupted file payload: payload checksum mismatch");
    }
    in.clear();
    in.seekg(orig_pos);
}

struct MinCandidateCmp {
    bool operator()(const Candidate& a, const Candidate& b) const noexcept {
        if (a.dist != b.dist) return a.dist > b.dist;
        if (a.external_id != b.external_id) return a.external_id > b.external_id;
        return a.id > b.id;
    }
};

struct MaxCandidateCmp {
    bool operator()(const Candidate& a, const Candidate& b) const noexcept {
        if (a.dist != b.dist) return a.dist < b.dist;
        if (a.external_id != b.external_id) return a.external_id < b.external_id;
        return a.id < b.id;
    }
};

struct HeapCandidate {
    Distance distance;
    VectorId id;

    bool operator<(const HeapCandidate& other) const noexcept {
        if (distance != other.distance) return distance < other.distance;
        return id < other.id;
    }
};

} // namespace

FileHeader inspect_index_file(const std::filesystem::path& path) {
    std::error_code ec;
    if (!std::filesystem::exists(path, ec) || ec) {
        throw std::runtime_error("File does not exist: " + path.string());
    }
    if (std::filesystem::is_directory(path, ec) || ec) {
        throw std::runtime_error("Path is a directory: " + path.string());
    }
    const size_t file_sz = std::filesystem::file_size(path, ec);
    if (ec || file_sz < sizeof(FileHeader)) {
        throw std::runtime_error("File is smaller than required header size: " + path.string());
    }

    std::ifstream in(path, std::ios::binary);
    if (!in.is_open()) {
        throw std::runtime_error("Failed to open file: " + path.string());
    }

    FileHeader header{};
    in.read(reinterpret_cast<char*>(&header), sizeof(FileHeader));
    if (!in) {
        throw std::runtime_error("Failed to read header from " + path.string());
    }

    if (std::memcmp(header.magic, "HNSW", 4) != 0) {
        throw std::runtime_error("Invalid file format: bad magic header");
    }
    if (header.header_checksum != compute_header_checksum(header)) {
        throw std::runtime_error("Corrupted file header: header checksum mismatch");
    }
    return header;
}

bool verify_index_file(const std::filesystem::path& path) {
    std::error_code ec;
    if (!std::filesystem::exists(path, ec) || ec || std::filesystem::is_directory(path, ec)) {
        return false;
    }
    const size_t file_sz = std::filesystem::file_size(path, ec);
    if (ec || file_sz < sizeof(FileHeader)) {
        return false;
    }
    std::ifstream in(path, std::ios::binary);
    if (!in.is_open()) return false;
    FileHeader header{};
    in.read(reinterpret_cast<char*>(&header), sizeof(FileHeader));
    if (!in) return false;
    if (header.index_type > 3) return false;
    try {
        validate_header(header, file_sz, static_cast<IndexType>(header.index_type));
        validate_payload_checksum(in, header);
        return true;
    } catch (...) {
        return false;
    }
}

// =============================================================================
// IndexSerializer - Saving and Loading
// =============================================================================

void IndexSerializer::save_flat(const FlatIndex& index, const std::filesystem::path& path) {
    if (std::filesystem::is_directory(path)) {
        throw std::invalid_argument("Target path is a directory: " + path.string());
    }
    const auto parent = path.parent_path();
    if (!parent.empty() && !std::filesystem::exists(parent)) {
        throw std::invalid_argument("Parent directory does not exist: " + parent.string());
    }

    const std::filesystem::path temp_path = path.string() + ".tmp."
        + std::to_string(std::chrono::high_resolution_clock::now().time_since_epoch().count());
    TempFileGuard guard{temp_path, false};

    std::ofstream out(temp_path, std::ios::binary);
    if (!out.is_open()) {
        throw std::runtime_error("Failed to create temporary file: " + temp_path.string());
    }

    FileHeader header{};
    header.version = HNSW_VERSION;
    header.endianness = HNSW_ENDIANNESS;
    header.index_type = static_cast<uint32_t>(IndexType::Flat);
    header.metric_type = static_cast<uint32_t>(index.m_metric);
    header.dimension = index.m_dimension;
    header.count = index.m_ids.size();

    const size_t ids_raw_bytes = index.m_ids.size() * sizeof(VectorId);
    header.ids_offset = 256;
    header.ids_bytes = ids_raw_bytes;

    const size_t vectors_raw_bytes = index.m_storage.size() * sizeof(float);
    header.vectors_offset = align_to(header.ids_offset + header.ids_bytes, 64);
    header.vectors_bytes = vectors_raw_bytes;

    header.sq8_meta_offset = align_to(header.vectors_offset + header.vectors_bytes, 64);
    header.sq8_meta_bytes = 0;

    header.graph_offset = header.sq8_meta_offset;
    header.graph_bytes = 0;

    header.total_file_size = header.graph_offset;

    // Write placeholder header
    out.write(reinterpret_cast<const char*>(&header), sizeof(FileHeader));

    uint64_t payload_checksum = FNV_OFFSET_BASIS;

    // Write IDs
    if (!index.m_ids.empty()) {
        out.write(reinterpret_cast<const char*>(index.m_ids.data()), static_cast<std::streamsize>(ids_raw_bytes));
        payload_checksum = compute_checksum(index.m_ids.data(), ids_raw_bytes, payload_checksum);
    }
    const size_t pad_after_ids = header.vectors_offset - (header.ids_offset + ids_raw_bytes);
    write_padding(out, pad_after_ids, payload_checksum);

    // Write Vectors
    if (!index.m_storage.empty()) {
        out.write(reinterpret_cast<const char*>(index.m_storage.data()), static_cast<std::streamsize>(vectors_raw_bytes));
        payload_checksum = compute_checksum(index.m_storage.data(), vectors_raw_bytes, payload_checksum);
    }
    const size_t pad_after_vecs = header.total_file_size - (header.vectors_offset + vectors_raw_bytes);
    write_padding(out, pad_after_vecs, payload_checksum);

    header.payload_checksum = payload_checksum;
    header.header_checksum = compute_header_checksum(header);

    out.seekp(0);
    out.write(reinterpret_cast<const char*>(&header), sizeof(FileHeader));
    out.flush();
    out.close();

    atomic_rename(temp_path, path);
    guard.released = true;
}

FlatIndex IndexSerializer::load_flat(const std::filesystem::path& path, SimdLevel simd) {
    FlatIndex index(1, MetricType::L2, simd);
    load_flat(path, index, simd);
    return index;
}

void IndexSerializer::load_flat(const std::filesystem::path& path, FlatIndex& index, SimdLevel simd) {
    std::error_code ec;
    if (!std::filesystem::exists(path, ec) || ec) {
        throw std::runtime_error("File does not exist: " + path.string());
    }
    if (std::filesystem::is_directory(path, ec) || ec) {
        throw std::runtime_error("Path is a directory: " + path.string());
    }
    const size_t file_sz = std::filesystem::file_size(path, ec);
    if (ec || file_sz < sizeof(FileHeader)) {
        throw std::runtime_error("File smaller than header size: " + path.string());
    }

    std::ifstream in(path, std::ios::binary);
    if (!in.is_open()) {
        throw std::runtime_error("Failed to open file: " + path.string());
    }

    FileHeader header{};
    in.read(reinterpret_cast<char*>(&header), sizeof(FileHeader));
    validate_header(header, file_sz, IndexType::Flat);
    validate_payload_checksum(in, header);

    index.clear();
    index.m_dimension = header.dimension;
    index.m_stride = compute_padded_dimension(header.dimension);
    index.m_metric = static_cast<MetricType>(header.metric_type);
    index.m_simd = simd;
    index.m_kernel = resolve_distance_kernel(index.m_metric, simd);
    index.m_batch4_kernel = resolve_batch4_distance_kernel(index.m_metric, simd);

    const size_t count = header.count;
    if (count > 0) {
        index.m_ids.resize(count);
        in.seekg(static_cast<std::streamoff>(header.ids_offset));
        in.read(reinterpret_cast<char*>(index.m_ids.data()), static_cast<std::streamsize>(header.ids_bytes));

        index.m_storage.resize(count * index.m_stride, 0.0f);
        in.seekg(static_cast<std::streamoff>(header.vectors_offset));
        in.read(reinterpret_cast<char*>(index.m_storage.data()), static_cast<std::streamsize>(header.vectors_bytes));

        index.m_id_to_idx.reserve(count);
        for (size_t i = 0; i < count; ++i) {
            index.m_id_to_idx.emplace(index.m_ids[i], i);
        }
    }
}

void IndexSerializer::save_hnsw(const HnswIndex& index, const std::filesystem::path& path) {
    if (std::filesystem::is_directory(path)) {
        throw std::invalid_argument("Target path is a directory: " + path.string());
    }
    const auto parent = path.parent_path();
    if (!parent.empty() && !std::filesystem::exists(parent)) {
        throw std::invalid_argument("Parent directory does not exist: " + parent.string());
    }

    const std::filesystem::path temp_path = path.string() + ".tmp."
        + std::to_string(std::chrono::high_resolution_clock::now().time_since_epoch().count());
    TempFileGuard guard{temp_path, false};

    std::ofstream out(temp_path, std::ios::binary);
    if (!out.is_open()) {
        throw std::runtime_error("Failed to create temporary file: " + temp_path.string());
    }

    FileHeader header{};
    header.version = HNSW_VERSION;
    header.endianness = HNSW_ENDIANNESS;
    header.index_type = static_cast<uint32_t>(IndexType::Hnsw);
    header.metric_type = static_cast<uint32_t>(index.m_metric);
    header.dimension = index.m_dimension;
    header.count = index.m_nodes.size();
    header.m = static_cast<uint32_t>(index.m_config.m);
    header.max_m0 = static_cast<uint32_t>(index.m_config.max_m0);
    header.ef_construction = static_cast<uint32_t>(index.m_config.ef_construction);
    header.ef_search = static_cast<uint32_t>(index.m_config.ef_search);
    header.alpha = index.m_config.alpha;
    header.max_level = index.m_max_level;
    header.enter_point = index.m_enter_point;

    const size_t count = index.m_nodes.size();
    const size_t ids_raw_bytes = count * sizeof(VectorId);
    header.ids_offset = 256;
    header.ids_bytes = ids_raw_bytes;

    const size_t vectors_raw_bytes = index.m_storage.size() * sizeof(float);
    header.vectors_offset = align_to(header.ids_offset + header.ids_bytes, 64);
    header.vectors_bytes = vectors_raw_bytes;

    header.sq8_meta_offset = align_to(header.vectors_offset + header.vectors_bytes, 64);
    header.sq8_meta_bytes = 0;

    header.graph_offset = header.sq8_meta_offset;

    // Precompute graph section layout
    std::vector<uint64_t> node_offsets(count, 0);
    size_t graph_cur = align_to(count * sizeof(uint64_t), 64);

    for (size_t u = 0; u < count; ++u) {
        node_offsets[u] = graph_cur;
        const auto& node = index.m_nodes[u];
        const int level = node.level;
        const size_t num_layers = static_cast<size_t>(level + 1);

        size_t record_bytes = sizeof(int32_t) + num_layers * sizeof(uint32_t);
        record_bytes = align_to(record_bytes, 4);

        for (size_t lc = 0; lc < num_layers; ++lc) {
            const size_t nbr_count = (lc < node.neighbors.size()) ? node.neighbors[lc].size() : 0;
            record_bytes += sizeof(uint32_t) + nbr_count * sizeof(NodeId);
            record_bytes = align_to(record_bytes, 4);
        }
        graph_cur += align_to(record_bytes, 8);
    }

    header.graph_bytes = count > 0 ? align_to(graph_cur, 64) : 0;
    header.total_file_size = header.graph_offset + header.graph_bytes;

    // Write placeholder header
    out.write(reinterpret_cast<const char*>(&header), sizeof(FileHeader));

    uint64_t payload_checksum = FNV_OFFSET_BASIS;

    // Write IDs
    for (size_t u = 0; u < count; ++u) {
        const VectorId vid = index.m_nodes[u].id;
        out.write(reinterpret_cast<const char*>(&vid), sizeof(VectorId));
        payload_checksum = compute_checksum(&vid, sizeof(VectorId), payload_checksum);
    }
    const size_t pad_after_ids = header.vectors_offset - (header.ids_offset + ids_raw_bytes);
    write_padding(out, pad_after_ids, payload_checksum);

    // Write Vectors
    if (!index.m_storage.empty()) {
        out.write(reinterpret_cast<const char*>(index.m_storage.data()), static_cast<std::streamsize>(vectors_raw_bytes));
        payload_checksum = compute_checksum(index.m_storage.data(), vectors_raw_bytes, payload_checksum);
    }
    const size_t pad_after_vecs = header.graph_offset - (header.vectors_offset + vectors_raw_bytes);
    write_padding(out, pad_after_vecs, payload_checksum);

    // Write Graph Section
    if (count > 0) {
        // Node offsets table
        const size_t offsets_bytes = count * sizeof(uint64_t);
        out.write(reinterpret_cast<const char*>(node_offsets.data()), static_cast<std::streamsize>(offsets_bytes));
        payload_checksum = compute_checksum(node_offsets.data(), offsets_bytes, payload_checksum);

        const size_t pad_offsets = align_to(offsets_bytes, 64) - offsets_bytes;
        write_padding(out, pad_offsets, payload_checksum);

        size_t written_graph = align_to(offsets_bytes, 64);

        for (size_t u = 0; u < count; ++u) {
            const auto& node = index.m_nodes[u];
            const int32_t level = static_cast<int32_t>(node.level);
            const size_t num_layers = static_cast<size_t>(level + 1);

            std::vector<uint32_t> layer_offsets(num_layers, 0);
            size_t layer_off = sizeof(int32_t) + num_layers * sizeof(uint32_t);
            layer_off = align_to(layer_off, 4);

            for (size_t lc = 0; lc < num_layers; ++lc) {
                layer_offsets[lc] = static_cast<uint32_t>(layer_off);
                const size_t nbr_count = (lc < node.neighbors.size()) ? node.neighbors[lc].size() : 0;
                layer_off += sizeof(uint32_t) + nbr_count * sizeof(NodeId);
                layer_off = align_to(layer_off, 4);
            }

            // Write level
            out.write(reinterpret_cast<const char*>(&level), sizeof(int32_t));
            payload_checksum = compute_checksum(&level, sizeof(int32_t), payload_checksum);

            // Write layer offsets
            out.write(reinterpret_cast<const char*>(layer_offsets.data()), static_cast<std::streamsize>(num_layers * sizeof(uint32_t)));
            payload_checksum = compute_checksum(layer_offsets.data(), num_layers * sizeof(uint32_t), payload_checksum);

            const size_t header_pad = align_to(sizeof(int32_t) + num_layers * sizeof(uint32_t), 4)
                - (sizeof(int32_t) + num_layers * sizeof(uint32_t));
            write_padding(out, header_pad, payload_checksum);

            size_t node_record_bytes = align_to(sizeof(int32_t) + num_layers * sizeof(uint32_t), 4);

            for (size_t lc = 0; lc < num_layers; ++lc) {
                const uint32_t nbr_count = (lc < node.neighbors.size())
                    ? static_cast<uint32_t>(node.neighbors[lc].size()) : 0;
                out.write(reinterpret_cast<const char*>(&nbr_count), sizeof(uint32_t));
                payload_checksum = compute_checksum(&nbr_count, sizeof(uint32_t), payload_checksum);

                if (nbr_count > 0) {
                    out.write(reinterpret_cast<const char*>(node.neighbors[lc].data()), static_cast<std::streamsize>(nbr_count * sizeof(NodeId)));
                    payload_checksum = compute_checksum(node.neighbors[lc].data(), nbr_count * sizeof(NodeId), payload_checksum);
                }

                const size_t l_pad = align_to(sizeof(uint32_t) + nbr_count * sizeof(NodeId), 4)
                    - (sizeof(uint32_t) + nbr_count * sizeof(NodeId));
                write_padding(out, l_pad, payload_checksum);

                node_record_bytes += align_to(sizeof(uint32_t) + nbr_count * sizeof(NodeId), 4);
            }

            const size_t record_align_pad = align_to(node_record_bytes, 8) - node_record_bytes;
            write_padding(out, record_align_pad, payload_checksum);
            written_graph += align_to(node_record_bytes, 8);
        }

        const size_t graph_end_pad = header.graph_bytes - written_graph;
        write_padding(out, graph_end_pad, payload_checksum);
    }

    header.payload_checksum = payload_checksum;
    header.header_checksum = compute_header_checksum(header);

    out.seekp(0);
    out.write(reinterpret_cast<const char*>(&header), sizeof(FileHeader));
    out.flush();
    out.close();

    atomic_rename(temp_path, path);
    guard.released = true;
}

HnswIndex IndexSerializer::load_hnsw(const std::filesystem::path& path, SimdLevel simd) {
    HnswConfig cfg{};
    HnswIndex index(1, MetricType::L2, cfg, simd);
    load_hnsw(path, index, simd);
    return index;
}

void IndexSerializer::load_hnsw(const std::filesystem::path& path, HnswIndex& index, SimdLevel simd) {
    std::error_code ec;
    if (!std::filesystem::exists(path, ec) || ec) {
        throw std::runtime_error("File does not exist: " + path.string());
    }
    if (std::filesystem::is_directory(path, ec) || ec) {
        throw std::runtime_error("Path is a directory: " + path.string());
    }
    const size_t file_sz = std::filesystem::file_size(path, ec);
    if (ec || file_sz < sizeof(FileHeader)) {
        throw std::runtime_error("File smaller than header size: " + path.string());
    }

    std::ifstream in(path, std::ios::binary);
    if (!in.is_open()) {
        throw std::runtime_error("Failed to open file: " + path.string());
    }

    FileHeader header{};
    in.read(reinterpret_cast<char*>(&header), sizeof(FileHeader));
    validate_header(header, file_sz, IndexType::Hnsw);
    validate_payload_checksum(in, header);

    index.clear();
    index.m_dimension = header.dimension;
    index.m_stride = compute_padded_dimension(header.dimension);
    index.m_metric = static_cast<MetricType>(header.metric_type);
    index.m_simd = simd;
    index.m_kernel = resolve_distance_kernel(index.m_metric, simd);
    index.m_batch4_kernel = resolve_batch4_distance_kernel(index.m_metric, simd);

    index.m_config.m = header.m;
    index.m_config.max_m0 = header.max_m0;
    index.m_config.ef_construction = header.ef_construction;
    index.m_config.ef_search = header.ef_search;
    index.m_config.alpha = header.alpha;
    index.m_level_multiplier = 1.0 / std::log(static_cast<double>(index.m_config.m));

    index.m_max_level = header.max_level;
    index.m_enter_point = header.enter_point;

    const size_t count = header.count;
    if (count > 0) {
        std::vector<VectorId> ids(count);
        in.seekg(static_cast<std::streamoff>(header.ids_offset));
        in.read(reinterpret_cast<char*>(ids.data()), static_cast<std::streamsize>(header.ids_bytes));

        index.m_storage.resize(count * index.m_stride, 0.0f);
        in.seekg(static_cast<std::streamoff>(header.vectors_offset));
        in.read(reinterpret_cast<char*>(index.m_storage.data()), static_cast<std::streamsize>(header.vectors_bytes));

        // Read graph section
        in.seekg(static_cast<std::streamoff>(header.graph_offset));
        std::vector<uint64_t> node_offsets(count);
        in.read(reinterpret_cast<char*>(node_offsets.data()), static_cast<std::streamsize>(count * sizeof(uint64_t)));

        index.m_nodes.resize(count);
        index.m_id_to_node.reserve(count);

        for (size_t u = 0; u < count; ++u) {
            index.m_nodes[u].id = ids[u];
            index.m_id_to_node.emplace(ids[u], static_cast<NodeId>(u));

            const auto node_file_pos = header.graph_offset + node_offsets[u];
            in.seekg(static_cast<std::streamoff>(node_file_pos));

            int32_t level = 0;
            in.read(reinterpret_cast<char*>(&level), sizeof(int32_t));
            index.m_nodes[u].level = level;

            const size_t num_layers = static_cast<size_t>(level + 1);
            std::vector<uint32_t> layer_offsets(num_layers);
            in.read(reinterpret_cast<char*>(layer_offsets.data()), static_cast<std::streamsize>(num_layers * sizeof(uint32_t)));

            index.m_nodes[u].neighbors.resize(num_layers);
            for (size_t lc = 0; lc < num_layers; ++lc) {
                in.seekg(static_cast<std::streamoff>(node_file_pos + layer_offsets[lc]));
                uint32_t nbr_count = 0;
                in.read(reinterpret_cast<char*>(&nbr_count), sizeof(uint32_t));

                index.m_nodes[u].neighbors[lc].resize(nbr_count);
                if (nbr_count > 0) {
                    in.read(reinterpret_cast<char*>(index.m_nodes[u].neighbors[lc].data()),
                            static_cast<std::streamsize>(nbr_count * sizeof(NodeId)));
                }
            }
        }
    }
}

void IndexSerializer::save_flat_sq8(const FlatIndexSQ8& index, const std::filesystem::path& path) {
    if (std::filesystem::is_directory(path)) {
        throw std::invalid_argument("Target path is a directory: " + path.string());
    }
    const auto parent = path.parent_path();
    if (!parent.empty() && !std::filesystem::exists(parent)) {
        throw std::invalid_argument("Parent directory does not exist: " + parent.string());
    }

    const std::filesystem::path temp_path = path.string() + ".tmp."
        + std::to_string(std::chrono::high_resolution_clock::now().time_since_epoch().count());
    TempFileGuard guard{temp_path, false};

    std::ofstream out(temp_path, std::ios::binary);
    if (!out.is_open()) {
        throw std::runtime_error("Failed to create temporary file: " + temp_path.string());
    }

    FileHeader header{};
    header.version = HNSW_VERSION;
    header.endianness = HNSW_ENDIANNESS;
    header.index_type = static_cast<uint32_t>(IndexType::FlatSQ8);
    header.metric_type = static_cast<uint32_t>(index.m_metric);
    header.dimension = index.m_dimension;
    header.count = index.m_ids.size();

    const size_t count = index.m_ids.size();
    const size_t ids_raw_bytes = count * sizeof(VectorId);
    header.ids_offset = 256;
    header.ids_bytes = ids_raw_bytes;

    const size_t codes_raw_bytes = index.m_codes.size() * sizeof(uint8_t);
    header.vectors_offset = align_to(header.ids_offset + header.ids_bytes, 64);
    header.vectors_bytes = codes_raw_bytes;

    const size_t sq8_meta_raw_bytes = 2 * count * sizeof(float);
    header.sq8_meta_offset = align_to(header.vectors_offset + header.vectors_bytes, 64);
    header.sq8_meta_bytes = sq8_meta_raw_bytes;

    header.graph_offset = align_to(header.sq8_meta_offset + header.sq8_meta_bytes, 64);
    header.graph_bytes = 0;
    header.total_file_size = header.graph_offset;

    out.write(reinterpret_cast<const char*>(&header), sizeof(FileHeader));

    uint64_t payload_checksum = FNV_OFFSET_BASIS;

    // Write IDs
    if (!index.m_ids.empty()) {
        out.write(reinterpret_cast<const char*>(index.m_ids.data()), static_cast<std::streamsize>(ids_raw_bytes));
        payload_checksum = compute_checksum(index.m_ids.data(), ids_raw_bytes, payload_checksum);
    }
    const size_t pad_after_ids = header.vectors_offset - (header.ids_offset + ids_raw_bytes);
    write_padding(out, pad_after_ids, payload_checksum);

    // Write Codes
    if (!index.m_codes.empty()) {
        out.write(reinterpret_cast<const char*>(index.m_codes.data()), static_cast<std::streamsize>(codes_raw_bytes));
        payload_checksum = compute_checksum(index.m_codes.data(), codes_raw_bytes, payload_checksum);
    }
    const size_t pad_after_codes = header.sq8_meta_offset - (header.vectors_offset + codes_raw_bytes);
    write_padding(out, pad_after_codes, payload_checksum);

    // Write Scales and Offsets
    if (count > 0) {
        out.write(reinterpret_cast<const char*>(index.m_scales.data()), static_cast<std::streamsize>(count * sizeof(float)));
        payload_checksum = compute_checksum(index.m_scales.data(), count * sizeof(float), payload_checksum);

        out.write(reinterpret_cast<const char*>(index.m_offsets.data()), static_cast<std::streamsize>(count * sizeof(float)));
        payload_checksum = compute_checksum(index.m_offsets.data(), count * sizeof(float), payload_checksum);
    }
    const size_t pad_after_meta = header.total_file_size - (header.sq8_meta_offset + sq8_meta_raw_bytes);
    write_padding(out, pad_after_meta, payload_checksum);

    header.payload_checksum = payload_checksum;
    header.header_checksum = compute_header_checksum(header);

    out.seekp(0);
    out.write(reinterpret_cast<const char*>(&header), sizeof(FileHeader));
    out.flush();
    out.close();

    atomic_rename(temp_path, path);
    guard.released = true;
}

FlatIndexSQ8 IndexSerializer::load_flat_sq8(const std::filesystem::path& path, SimdLevel simd) {
    FlatIndexSQ8 index(1, MetricType::L2, simd);
    load_flat_sq8(path, index, simd);
    return index;
}

void IndexSerializer::load_flat_sq8(const std::filesystem::path& path, FlatIndexSQ8& index, SimdLevel simd) {
    std::error_code ec;
    if (!std::filesystem::exists(path, ec) || ec) {
        throw std::runtime_error("File does not exist: " + path.string());
    }
    if (std::filesystem::is_directory(path, ec) || ec) {
        throw std::runtime_error("Path is a directory: " + path.string());
    }
    const size_t file_sz = std::filesystem::file_size(path, ec);
    if (ec || file_sz < sizeof(FileHeader)) {
        throw std::runtime_error("File smaller than header size: " + path.string());
    }

    std::ifstream in(path, std::ios::binary);
    if (!in.is_open()) {
        throw std::runtime_error("Failed to open file: " + path.string());
    }

    FileHeader header{};
    in.read(reinterpret_cast<char*>(&header), sizeof(FileHeader));
    validate_header(header, file_sz, IndexType::FlatSQ8);
    validate_payload_checksum(in, header);

    index.clear();
    index.m_dimension = header.dimension;
    index.m_code_stride = compute_padded_code_dimension(header.dimension);
    index.m_metric = static_cast<MetricType>(header.metric_type);
    index.m_simd = simd;
    index.m_effective_simd = (simd == SimdLevel::Auto ? detect_supported_simd() : simd);
    index.m_asym_kernel = resolve_asymmetric_distance_kernel(index.m_metric, simd);
    index.m_batch4_asym_kernel = resolve_batch4_asymmetric_distance_kernel(index.m_metric, simd);

    const size_t count = header.count;
    if (count > 0) {
        index.m_ids.resize(count);
        in.seekg(static_cast<std::streamoff>(header.ids_offset));
        in.read(reinterpret_cast<char*>(index.m_ids.data()), static_cast<std::streamsize>(header.ids_bytes));

        index.m_codes.resize(count * index.m_code_stride, 0);
        in.seekg(static_cast<std::streamoff>(header.vectors_offset));
        in.read(reinterpret_cast<char*>(index.m_codes.data()), static_cast<std::streamsize>(header.vectors_bytes));

        index.m_scales.resize(count);
        index.m_offsets.resize(count);
        in.seekg(static_cast<std::streamoff>(header.sq8_meta_offset));
        in.read(reinterpret_cast<char*>(index.m_scales.data()), static_cast<std::streamsize>(count * sizeof(float)));
        in.read(reinterpret_cast<char*>(index.m_offsets.data()), static_cast<std::streamsize>(count * sizeof(float)));

        index.m_id_to_idx.reserve(count);
        for (size_t i = 0; i < count; ++i) {
            index.m_id_to_idx.emplace(index.m_ids[i], i);
        }
    }
}

void IndexSerializer::save_hnsw_sq8(const HnswIndexSQ8& index, const std::filesystem::path& path) {
    if (std::filesystem::is_directory(path)) {
        throw std::invalid_argument("Target path is a directory: " + path.string());
    }
    const auto parent = path.parent_path();
    if (!parent.empty() && !std::filesystem::exists(parent)) {
        throw std::invalid_argument("Parent directory does not exist: " + parent.string());
    }

    const std::filesystem::path temp_path = path.string() + ".tmp."
        + std::to_string(std::chrono::high_resolution_clock::now().time_since_epoch().count());
    TempFileGuard guard{temp_path, false};

    std::ofstream out(temp_path, std::ios::binary);
    if (!out.is_open()) {
        throw std::runtime_error("Failed to create temporary file: " + temp_path.string());
    }

    FileHeader header{};
    header.version = HNSW_VERSION;
    header.endianness = HNSW_ENDIANNESS;
    header.index_type = static_cast<uint32_t>(IndexType::HnswSQ8);
    header.metric_type = static_cast<uint32_t>(index.m_metric);
    header.dimension = index.m_dimension;
    header.count = index.m_nodes.size();
    header.m = static_cast<uint32_t>(index.m_config.m);
    header.max_m0 = static_cast<uint32_t>(index.m_config.max_m0);
    header.ef_construction = static_cast<uint32_t>(index.m_config.ef_construction);
    header.ef_search = static_cast<uint32_t>(index.m_config.ef_search);
    header.alpha = index.m_config.alpha;
    header.max_level = index.m_enter_point_level;
    header.enter_point = index.m_enter_point;

    const size_t count = index.m_nodes.size();
    const size_t ids_raw_bytes = count * sizeof(VectorId);
    header.ids_offset = 256;
    header.ids_bytes = ids_raw_bytes;

    const size_t codes_raw_bytes = index.m_codes.size() * sizeof(uint8_t);
    header.vectors_offset = align_to(header.ids_offset + header.ids_bytes, 64);
    header.vectors_bytes = codes_raw_bytes;

    const size_t sq8_meta_raw_bytes = 2 * count * sizeof(float);
    header.sq8_meta_offset = align_to(header.vectors_offset + header.vectors_bytes, 64);
    header.sq8_meta_bytes = sq8_meta_raw_bytes;

    header.graph_offset = align_to(header.sq8_meta_offset + header.sq8_meta_bytes, 64);

    // Precompute graph layout
    std::vector<uint64_t> node_offsets(count, 0);
    size_t graph_cur = align_to(count * sizeof(uint64_t), 64);

    for (size_t u = 0; u < count; ++u) {
        node_offsets[u] = graph_cur;
        const auto& node = index.m_nodes[u];
        const int level = node.level;
        const size_t num_layers = static_cast<size_t>(level + 1);

        size_t record_bytes = sizeof(int32_t) + num_layers * sizeof(uint32_t);
        record_bytes = align_to(record_bytes, 4);

        for (size_t lc = 0; lc < num_layers; ++lc) {
            const size_t nbr_count = (lc < node.neighbors.size()) ? node.neighbors[lc].size() : 0;
            record_bytes += sizeof(uint32_t) + nbr_count * sizeof(NodeId);
            record_bytes = align_to(record_bytes, 4);
        }
        graph_cur += align_to(record_bytes, 8);
    }

    header.graph_bytes = count > 0 ? align_to(graph_cur, 64) : 0;
    header.total_file_size = header.graph_offset + header.graph_bytes;

    out.write(reinterpret_cast<const char*>(&header), sizeof(FileHeader));

    uint64_t payload_checksum = FNV_OFFSET_BASIS;

    // Write IDs
    for (size_t u = 0; u < count; ++u) {
        const VectorId vid = index.m_nodes[u].id;
        out.write(reinterpret_cast<const char*>(&vid), sizeof(VectorId));
        payload_checksum = compute_checksum(&vid, sizeof(VectorId), payload_checksum);
    }
    const size_t pad_after_ids = header.vectors_offset - (header.ids_offset + ids_raw_bytes);
    write_padding(out, pad_after_ids, payload_checksum);

    // Write Codes
    if (!index.m_codes.empty()) {
        out.write(reinterpret_cast<const char*>(index.m_codes.data()), static_cast<std::streamsize>(codes_raw_bytes));
        payload_checksum = compute_checksum(index.m_codes.data(), codes_raw_bytes, payload_checksum);
    }
    const size_t pad_after_codes = header.sq8_meta_offset - (header.vectors_offset + codes_raw_bytes);
    write_padding(out, pad_after_codes, payload_checksum);

    // Write Scales and Offsets
    if (count > 0) {
        out.write(reinterpret_cast<const char*>(index.m_scales.data()), static_cast<std::streamsize>(count * sizeof(float)));
        payload_checksum = compute_checksum(index.m_scales.data(), count * sizeof(float), payload_checksum);

        out.write(reinterpret_cast<const char*>(index.m_offsets.data()), static_cast<std::streamsize>(count * sizeof(float)));
        payload_checksum = compute_checksum(index.m_offsets.data(), count * sizeof(float), payload_checksum);
    }
    const size_t pad_after_meta = header.graph_offset - (header.sq8_meta_offset + sq8_meta_raw_bytes);
    write_padding(out, pad_after_meta, payload_checksum);

    // Write Graph Section
    if (count > 0) {
        const size_t offsets_bytes = count * sizeof(uint64_t);
        out.write(reinterpret_cast<const char*>(node_offsets.data()), static_cast<std::streamsize>(offsets_bytes));
        payload_checksum = compute_checksum(node_offsets.data(), offsets_bytes, payload_checksum);

        const size_t pad_offsets = align_to(offsets_bytes, 64) - offsets_bytes;
        write_padding(out, pad_offsets, payload_checksum);

        size_t written_graph = align_to(offsets_bytes, 64);

        for (size_t u = 0; u < count; ++u) {
            const auto& node = index.m_nodes[u];
            const int32_t level = static_cast<int32_t>(node.level);
            const size_t num_layers = static_cast<size_t>(level + 1);

            std::vector<uint32_t> layer_offsets(num_layers, 0);
            size_t layer_off = sizeof(int32_t) + num_layers * sizeof(uint32_t);
            layer_off = align_to(layer_off, 4);

            for (size_t lc = 0; lc < num_layers; ++lc) {
                layer_offsets[lc] = static_cast<uint32_t>(layer_off);
                const size_t nbr_count = (lc < node.neighbors.size()) ? node.neighbors[lc].size() : 0;
                layer_off += sizeof(uint32_t) + nbr_count * sizeof(NodeId);
                layer_off = align_to(layer_off, 4);
            }

            out.write(reinterpret_cast<const char*>(&level), sizeof(int32_t));
            payload_checksum = compute_checksum(&level, sizeof(int32_t), payload_checksum);

            out.write(reinterpret_cast<const char*>(layer_offsets.data()), static_cast<std::streamsize>(num_layers * sizeof(uint32_t)));
            payload_checksum = compute_checksum(layer_offsets.data(), num_layers * sizeof(uint32_t), payload_checksum);

            const size_t header_pad = align_to(sizeof(int32_t) + num_layers * sizeof(uint32_t), 4)
                - (sizeof(int32_t) + num_layers * sizeof(uint32_t));
            write_padding(out, header_pad, payload_checksum);

            size_t node_record_bytes = align_to(sizeof(int32_t) + num_layers * sizeof(uint32_t), 4);

            for (size_t lc = 0; lc < num_layers; ++lc) {
                const uint32_t nbr_count = (lc < node.neighbors.size())
                    ? static_cast<uint32_t>(node.neighbors[lc].size()) : 0;
                out.write(reinterpret_cast<const char*>(&nbr_count), sizeof(uint32_t));
                payload_checksum = compute_checksum(&nbr_count, sizeof(uint32_t), payload_checksum);

                if (nbr_count > 0) {
                    out.write(reinterpret_cast<const char*>(node.neighbors[lc].data()), static_cast<std::streamsize>(nbr_count * sizeof(NodeId)));
                    payload_checksum = compute_checksum(node.neighbors[lc].data(), nbr_count * sizeof(NodeId), payload_checksum);
                }

                const size_t l_pad = align_to(sizeof(uint32_t) + nbr_count * sizeof(NodeId), 4)
                    - (sizeof(uint32_t) + nbr_count * sizeof(NodeId));
                write_padding(out, l_pad, payload_checksum);

                node_record_bytes += align_to(sizeof(uint32_t) + nbr_count * sizeof(NodeId), 4);
            }

            const size_t record_align_pad = align_to(node_record_bytes, 8) - node_record_bytes;
            write_padding(out, record_align_pad, payload_checksum);
            written_graph += align_to(node_record_bytes, 8);
        }

        const size_t graph_end_pad = header.graph_bytes - written_graph;
        write_padding(out, graph_end_pad, payload_checksum);
    }

    header.payload_checksum = payload_checksum;
    header.header_checksum = compute_header_checksum(header);

    out.seekp(0);
    out.write(reinterpret_cast<const char*>(&header), sizeof(FileHeader));
    out.flush();
    out.close();

    atomic_rename(temp_path, path);
    guard.released = true;
}

HnswIndexSQ8 IndexSerializer::load_hnsw_sq8(const std::filesystem::path& path, SimdLevel simd) {
    HnswConfig cfg{};
    HnswIndexSQ8 index(1, MetricType::L2, cfg, simd);
    load_hnsw_sq8(path, index, simd);
    return index;
}

void IndexSerializer::load_hnsw_sq8(const std::filesystem::path& path, HnswIndexSQ8& index, SimdLevel simd) {
    std::error_code ec;
    if (!std::filesystem::exists(path, ec) || ec) {
        throw std::runtime_error("File does not exist: " + path.string());
    }
    if (std::filesystem::is_directory(path, ec) || ec) {
        throw std::runtime_error("Path is a directory: " + path.string());
    }
    const size_t file_sz = std::filesystem::file_size(path, ec);
    if (ec || file_sz < sizeof(FileHeader)) {
        throw std::runtime_error("File smaller than header size: " + path.string());
    }

    std::ifstream in(path, std::ios::binary);
    if (!in.is_open()) {
        throw std::runtime_error("Failed to open file: " + path.string());
    }

    FileHeader header{};
    in.read(reinterpret_cast<char*>(&header), sizeof(FileHeader));
    validate_header(header, file_sz, IndexType::HnswSQ8);
    validate_payload_checksum(in, header);

    index.clear();
    index.m_dimension = header.dimension;
    index.m_code_stride = compute_padded_code_dimension(header.dimension);
    index.m_metric = static_cast<MetricType>(header.metric_type);
    index.m_simd = simd;
    index.m_effective_simd = (simd == SimdLevel::Auto ? detect_supported_simd() : simd);
    index.m_asym_kernel = resolve_asymmetric_distance_kernel(index.m_metric, simd);
    index.m_sym_kernel = resolve_symmetric_distance_kernel(index.m_metric, simd);

    index.m_config.m = header.m;
    index.m_config.max_m0 = header.max_m0;
    index.m_config.ef_construction = header.ef_construction;
    index.m_config.ef_search = header.ef_search;
    index.m_config.alpha = header.alpha;
    index.m_level_multiplier = 1.0 / std::log(static_cast<double>(index.m_config.m));

    index.m_enter_point_level = header.max_level;
    index.m_enter_point = header.enter_point;

    const size_t count = header.count;
    if (count > 0) {
        std::vector<VectorId> ids(count);
        in.seekg(static_cast<std::streamoff>(header.ids_offset));
        in.read(reinterpret_cast<char*>(ids.data()), static_cast<std::streamsize>(header.ids_bytes));

        index.m_codes.resize(count * index.m_code_stride, 0);
        in.seekg(static_cast<std::streamoff>(header.vectors_offset));
        in.read(reinterpret_cast<char*>(index.m_codes.data()), static_cast<std::streamsize>(header.vectors_bytes));

        index.m_scales.resize(count);
        index.m_offsets.resize(count);
        in.seekg(static_cast<std::streamoff>(header.sq8_meta_offset));
        in.read(reinterpret_cast<char*>(index.m_scales.data()), static_cast<std::streamsize>(count * sizeof(float)));
        in.read(reinterpret_cast<char*>(index.m_offsets.data()), static_cast<std::streamsize>(count * sizeof(float)));

        // Read graph section
        in.seekg(static_cast<std::streamoff>(header.graph_offset));
        std::vector<uint64_t> node_offsets(count);
        in.read(reinterpret_cast<char*>(node_offsets.data()), static_cast<std::streamsize>(count * sizeof(uint64_t)));

        index.m_nodes.resize(count);
        index.m_id_to_node.reserve(count);

        for (size_t u = 0; u < count; ++u) {
            index.m_nodes[u].id = ids[u];
            index.m_id_to_node.emplace(ids[u], static_cast<NodeId>(u));

            const auto node_file_pos = header.graph_offset + node_offsets[u];
            in.seekg(static_cast<std::streamoff>(node_file_pos));

            int32_t level = 0;
            in.read(reinterpret_cast<char*>(&level), sizeof(int32_t));
            index.m_nodes[u].level = level;

            const size_t num_layers = static_cast<size_t>(level + 1);
            std::vector<uint32_t> layer_offsets(num_layers);
            in.read(reinterpret_cast<char*>(layer_offsets.data()), static_cast<std::streamsize>(num_layers * sizeof(uint32_t)));

            index.m_nodes[u].neighbors.resize(num_layers);
            for (size_t lc = 0; lc < num_layers; ++lc) {
                in.seekg(static_cast<std::streamoff>(node_file_pos + layer_offsets[lc]));
                uint32_t nbr_count = 0;
                in.read(reinterpret_cast<char*>(&nbr_count), sizeof(uint32_t));

                index.m_nodes[u].neighbors[lc].resize(nbr_count);
                if (nbr_count > 0) {
                    in.read(reinterpret_cast<char*>(index.m_nodes[u].neighbors[lc].data()),
                            static_cast<std::streamsize>(nbr_count * sizeof(NodeId)));
                }
            }
        }
    }
}

// =============================================================================
// Top-Level Public Persistence API Wrappers
// =============================================================================

void save_index(const FlatIndex& index, const std::filesystem::path& path) {
    IndexSerializer::save_flat(index, path);
}

void save_index(const HnswIndex& index, const std::filesystem::path& path) {
    IndexSerializer::save_hnsw(index, path);
}

void save_index(const FlatIndexSQ8& index, const std::filesystem::path& path) {
    IndexSerializer::save_flat_sq8(index, path);
}

void save_index(const HnswIndexSQ8& index, const std::filesystem::path& path) {
    IndexSerializer::save_hnsw_sq8(index, path);
}

FlatIndex load_flat_index(const std::filesystem::path& path, SimdLevel simd) {
    return IndexSerializer::load_flat(path, simd);
}

HnswIndex load_hnsw_index(const std::filesystem::path& path, SimdLevel simd) {
    return IndexSerializer::load_hnsw(path, simd);
}

FlatIndexSQ8 load_flat_index_sq8(const std::filesystem::path& path, SimdLevel simd) {
    return IndexSerializer::load_flat_sq8(path, simd);
}

HnswIndexSQ8 load_hnsw_index_sq8(const std::filesystem::path& path, SimdLevel simd) {
    return IndexSerializer::load_hnsw_sq8(path, simd);
}

void load_index(const std::filesystem::path& path, FlatIndex& index, SimdLevel simd) {
    IndexSerializer::load_flat(path, index, simd);
}

void load_index(const std::filesystem::path& path, HnswIndex& index, SimdLevel simd) {
    IndexSerializer::load_hnsw(path, index, simd);
}

void load_index(const std::filesystem::path& path, FlatIndexSQ8& index, SimdLevel simd) {
    IndexSerializer::load_flat_sq8(path, index, simd);
}

void load_index(const std::filesystem::path& path, HnswIndexSQ8& index, SimdLevel simd) {
    IndexSerializer::load_hnsw_sq8(path, index, simd);
}

// =============================================================================
// MmapFlatIndex Implementation
// =============================================================================

MmapFlatIndex::MmapFlatIndex(const std::filesystem::path& path, SimdLevel simd)
    : m_mmap(path)
    , m_simd(simd)
    , m_id_map_flag(std::make_unique<std::once_flag>())
{
    if (!m_mmap.is_open() || m_mmap.size() < sizeof(FileHeader)) {
        throw std::runtime_error("File is empty or truncated: " + path.string());
    }
    const auto* header = reinterpret_cast<const FileHeader*>(m_mmap.data());
    validate_header(*header, m_mmap.size(), IndexType::Flat);

    m_dimension = header->dimension;
    m_stride = compute_padded_dimension(m_dimension);
    m_count = header->count;
    m_metric = static_cast<MetricType>(header->metric_type);
    m_kernel = resolve_distance_kernel(m_metric, simd);
    m_batch4_kernel = resolve_batch4_distance_kernel(m_metric, simd);

    if (m_count > 0) {
        m_ids = reinterpret_cast<const VectorId*>(m_mmap.data() + header->ids_offset);
        m_vectors = reinterpret_cast<const float*>(m_mmap.data() + header->vectors_offset);
    }
}

MmapFlatIndex::MmapFlatIndex(MmapFlatIndex&& other) noexcept
    : m_mmap(std::move(other.m_mmap))
    , m_vectors(other.m_vectors)
    , m_ids(other.m_ids)
    , m_dimension(other.m_dimension)
    , m_stride(other.m_stride)
    , m_count(other.m_count)
    , m_metric(other.m_metric)
    , m_simd(other.m_simd)
    , m_kernel(other.m_kernel)
    , m_batch4_kernel(other.m_batch4_kernel)
    , m_id_map_flag(std::make_unique<std::once_flag>())
    , m_id_to_idx(std::move(other.m_id_to_idx))
{
    other.m_vectors = nullptr;
    other.m_ids = nullptr;
    other.m_count = 0;
}

MmapFlatIndex& MmapFlatIndex::operator=(MmapFlatIndex&& other) noexcept {
    if (this != &other) {
        m_mmap = std::move(other.m_mmap);
        m_vectors = other.m_vectors;
        m_ids = other.m_ids;
        m_dimension = other.m_dimension;
        m_stride = other.m_stride;
        m_count = other.m_count;
        m_metric = other.m_metric;
        m_simd = other.m_simd;
        m_kernel = other.m_kernel;
        m_batch4_kernel = other.m_batch4_kernel;
        m_id_map_flag = std::make_unique<std::once_flag>();
        m_id_to_idx = std::move(other.m_id_to_idx);

        other.m_vectors = nullptr;
        other.m_ids = nullptr;
        other.m_count = 0;
    }
    return *this;
}

void MmapFlatIndex::ensure_id_map() const {
    if (!m_id_map_flag) {
        m_id_map_flag = std::make_unique<std::once_flag>();
    }
    std::call_once(*m_id_map_flag, [this]() {
        m_id_to_idx.reserve(m_count);
        for (size_t i = 0; i < m_count; ++i) {
            m_id_to_idx.emplace(m_ids[i], i);
        }
    });
}

std::vector<SearchResult> MmapFlatIndex::search(std::span<const float> query, size_t k) const {
    if (query.size() != m_dimension) {
        throw std::invalid_argument("Query vector dimension does not match FlatIndex dimension");
    }
    for (float val : query) {
        if (std::isnan(val) || std::isinf(val)) {
            throw std::invalid_argument("Query vector contains NaN or Infinity values");
        }
    }
    if (k == 0 || m_count == 0) {
        return {};
    }

    const size_t N = m_count;
    if (N <= k) {
        std::vector<SearchResult> results;
        results.reserve(N);
        size_t i = 0;
        for (; i + 4 <= N; i += 4) {
            if (i + 8 <= N) {
                prefetch_batch_4(
                    &m_vectors[(i + 4) * m_stride],
                    &m_vectors[(i + 5) * m_stride],
                    &m_vectors[(i + 6) * m_stride],
                    &m_vectors[(i + 7) * m_stride],
                    m_dimension
                );
            }
            float dists[4];
            m_batch4_kernel(
                query.data(),
                &m_vectors[i * m_stride],
                &m_vectors[(i + 1) * m_stride],
                &m_vectors[(i + 2) * m_stride],
                &m_vectors[(i + 3) * m_stride],
                m_dimension,
                dists
            );
            for (size_t b = 0; b < 4; ++b) {
                results.push_back({m_ids[i + b], dists[b]});
            }
        }
        for (; i < N; ++i) {
            results.push_back({m_ids[i], m_kernel(query.data(), &m_vectors[i * m_stride], m_dimension)});
        }
        std::sort(results.begin(), results.end());
        return results;
    }

    std::vector<HeapCandidate> heap;
    heap.reserve(k);

    size_t i = 0;
    for (; i + 4 <= k; i += 4) {
        if (i + 8 <= k) {
            prefetch_batch_4(
                &m_vectors[(i + 4) * m_stride],
                &m_vectors[(i + 5) * m_stride],
                &m_vectors[(i + 6) * m_stride],
                &m_vectors[(i + 7) * m_stride],
                m_dimension
            );
        }
        float dists[4];
        m_batch4_kernel(
            query.data(),
            &m_vectors[i * m_stride],
            &m_vectors[(i + 1) * m_stride],
            &m_vectors[(i + 2) * m_stride],
            &m_vectors[(i + 3) * m_stride],
            m_dimension,
            dists
        );
        for (size_t b = 0; b < 4; ++b) {
            heap.push_back({dists[b], m_ids[i + b]});
        }
    }
    for (; i < k; ++i) {
        heap.push_back({m_kernel(query.data(), &m_vectors[i * m_stride], m_dimension), m_ids[i]});
    }

    std::make_heap(heap.begin(), heap.end());

    for (; i + 4 <= N; i += 4) {
        if (i + 8 <= N) {
            prefetch_batch_4(
                &m_vectors[(i + 4) * m_stride],
                &m_vectors[(i + 5) * m_stride],
                &m_vectors[(i + 6) * m_stride],
                &m_vectors[(i + 7) * m_stride],
                m_dimension
            );
        }
        float dists[4];
        m_batch4_kernel(
            query.data(),
            &m_vectors[i * m_stride],
            &m_vectors[(i + 1) * m_stride],
            &m_vectors[(i + 2) * m_stride],
            &m_vectors[(i + 3) * m_stride],
            m_dimension,
            dists
        );
        for (size_t b = 0; b < 4; ++b) {
            const HeapCandidate cand{dists[b], m_ids[i + b]};
            if (cand < heap.front()) {
                std::pop_heap(heap.begin(), heap.end());
                heap.back() = cand;
                std::push_heap(heap.begin(), heap.end());
            }
        }
    }

    for (; i < N; ++i) {
        const float dist = m_kernel(query.data(), &m_vectors[i * m_stride], m_dimension);
        const HeapCandidate cand{dist, m_ids[i]};
        if (cand < heap.front()) {
            std::pop_heap(heap.begin(), heap.end());
            heap.back() = cand;
            std::push_heap(heap.begin(), heap.end());
        }
    }

    std::sort_heap(heap.begin(), heap.end());

    std::vector<SearchResult> results;
    results.reserve(k);
    for (const auto& item : heap) {
        results.push_back({item.id, item.distance});
    }
    return results;
}

std::vector<std::vector<SearchResult>> MmapFlatIndex::search_batch(
    std::span<const float> queries,
    size_t num_queries,
    size_t k
) const {
    if (queries.size() != num_queries * m_dimension) {
        throw std::invalid_argument("Queries buffer size does not match num_queries * dimension");
    }
    std::vector<std::vector<SearchResult>> batch_results(num_queries);
    for (size_t q = 0; q < num_queries; ++q) {
        batch_results[q] = search(queries.subspan(q * m_dimension, m_dimension), k);
    }
    return batch_results;
}

std::span<const float> MmapFlatIndex::get_vector(VectorId id) const {
    ensure_id_map();
    const auto it = m_id_to_idx.find(id);
    if (it == m_id_to_idx.end()) {
        throw std::out_of_range("VectorId not found in MmapFlatIndex");
    }
    return {&m_vectors[it->second * m_stride], m_dimension};
}

bool MmapFlatIndex::contains(VectorId id) const {
    ensure_id_map();
    return m_id_to_idx.contains(id);
}

bool MmapFlatIndex::verify_integrity() const {
    if (!m_mmap.is_open() || m_mmap.size() < sizeof(FileHeader)) return false;
    const auto* header = reinterpret_cast<const FileHeader*>(m_mmap.data());
    if (header->total_file_size > m_mmap.size()) return false;
    if (header->header_checksum != compute_header_checksum(*header)) return false;
    if (header->total_file_size <= sizeof(FileHeader)) {
        return header->payload_checksum == FNV_OFFSET_BASIS;
    }
    const uint64_t hash = compute_checksum(m_mmap.data() + sizeof(FileHeader), header->total_file_size - sizeof(FileHeader));
    return hash == header->payload_checksum;
}

// =============================================================================
// MmapHnswIndex Implementation
// =============================================================================

MmapHnswIndex::MmapHnswIndex(const std::filesystem::path& path, SimdLevel simd)
    : m_mmap(path)
    , m_simd(simd)
    , m_id_map_flag(std::make_unique<std::once_flag>())
{
    if (!m_mmap.is_open() || m_mmap.size() < sizeof(FileHeader)) {
        throw std::runtime_error("File is empty or truncated: " + path.string());
    }
    const auto* header = reinterpret_cast<const FileHeader*>(m_mmap.data());
    validate_header(*header, m_mmap.size(), IndexType::Hnsw);

    m_dimension = header->dimension;
    m_stride = compute_padded_dimension(m_dimension);
    m_count = header->count;
    m_metric = static_cast<MetricType>(header->metric_type);
    m_kernel = resolve_distance_kernel(m_metric, simd);
    m_batch4_kernel = resolve_batch4_distance_kernel(m_metric, simd);

    m_config.m = header->m;
    m_config.max_m0 = header->max_m0;
    m_config.ef_construction = header->ef_construction;
    m_config.ef_search = header->ef_search;
    m_config.alpha = header->alpha;

    m_max_level = header->max_level;
    m_enter_point = header->enter_point;

    if (m_count > 0) {
        m_ids = reinterpret_cast<const VectorId*>(m_mmap.data() + header->ids_offset);
        m_vectors = reinterpret_cast<const float*>(m_mmap.data() + header->vectors_offset);
        m_graph_base = m_mmap.data() + header->graph_offset;
        m_node_offsets = reinterpret_cast<const uint64_t*>(m_graph_base);
    }
}

MmapHnswIndex::MmapHnswIndex(MmapHnswIndex&& other) noexcept
    : m_mmap(std::move(other.m_mmap))
    , m_vectors(other.m_vectors)
    , m_ids(other.m_ids)
    , m_node_offsets(other.m_node_offsets)
    , m_graph_base(other.m_graph_base)
    , m_dimension(other.m_dimension)
    , m_stride(other.m_stride)
    , m_count(other.m_count)
    , m_metric(other.m_metric)
    , m_simd(other.m_simd)
    , m_kernel(other.m_kernel)
    , m_batch4_kernel(other.m_batch4_kernel)
    , m_config(other.m_config)
    , m_max_level(other.m_max_level)
    , m_enter_point(other.m_enter_point)
    , m_id_map_flag(std::make_unique<std::once_flag>())
    , m_id_to_node(std::move(other.m_id_to_node))
{
    other.m_vectors = nullptr;
    other.m_ids = nullptr;
    other.m_node_offsets = nullptr;
    other.m_graph_base = nullptr;
    other.m_count = 0;
}

MmapHnswIndex& MmapHnswIndex::operator=(MmapHnswIndex&& other) noexcept {
    if (this != &other) {
        m_mmap = std::move(other.m_mmap);
        m_vectors = other.m_vectors;
        m_ids = other.m_ids;
        m_node_offsets = other.m_node_offsets;
        m_graph_base = other.m_graph_base;
        m_dimension = other.m_dimension;
        m_stride = other.m_stride;
        m_count = other.m_count;
        m_metric = other.m_metric;
        m_simd = other.m_simd;
        m_kernel = other.m_kernel;
        m_batch4_kernel = other.m_batch4_kernel;
        m_config = other.m_config;
        m_max_level = other.m_max_level;
        m_enter_point = other.m_enter_point;
        m_id_map_flag = std::make_unique<std::once_flag>();
        m_id_to_node = std::move(other.m_id_to_node);

        other.m_vectors = nullptr;
        other.m_ids = nullptr;
        other.m_node_offsets = nullptr;
        other.m_graph_base = nullptr;
        other.m_count = 0;
    }
    return *this;
}

void MmapHnswIndex::ensure_id_map() const {
    if (!m_id_map_flag) {
        m_id_map_flag = std::make_unique<std::once_flag>();
    }
    std::call_once(*m_id_map_flag, [this]() {
        m_id_to_node.reserve(m_count);
        for (size_t i = 0; i < m_count; ++i) {
            m_id_to_node.emplace(m_ids[i], static_cast<NodeId>(i));
        }
    });
}

int MmapHnswIndex::node_level(NodeId node) const {
    if (node >= m_count) {
        throw std::out_of_range("NodeId out of range");
    }
    const uint64_t n_off = m_node_offsets[node];
    const size_t graph_remaining = m_mmap.size() - static_cast<size_t>(m_graph_base - m_mmap.data());
    if (n_off + sizeof(int32_t) > graph_remaining) {
        throw std::runtime_error("Corrupted graph node offset");
    }
    const uint8_t* node_ptr = m_graph_base + n_off;
    const int32_t lvl = *reinterpret_cast<const int32_t*>(node_ptr);
    if (lvl < 0 || lvl > HnswIndex::MAX_LEVEL) {
        throw std::runtime_error("Corrupted node level in graph record");
    }
    return lvl;
}

std::span<const NodeId> MmapHnswIndex::node_neighbors(NodeId node, int level) const {
    if (node >= m_count) {
        throw std::out_of_range("NodeId out of range");
    }
    const uint64_t n_off = m_node_offsets[node];
    const size_t graph_remaining = m_mmap.size() - static_cast<size_t>(m_graph_base - m_mmap.data());
    if (n_off + sizeof(int32_t) > graph_remaining) {
        throw std::runtime_error("Corrupted graph node offset");
    }
    const uint8_t* node_ptr = m_graph_base + n_off;
    const int32_t max_lvl = *reinterpret_cast<const int32_t*>(node_ptr);
    if (level < 0 || level > max_lvl) {
        throw std::out_of_range("Layer level out of range for node");
    }
    const size_t num_layers = static_cast<size_t>(max_lvl + 1);
    if (n_off + sizeof(int32_t) + num_layers * sizeof(uint32_t) > graph_remaining) {
        throw std::runtime_error("Corrupted layer offsets table in graph record");
    }
    const auto* layer_offsets = reinterpret_cast<const uint32_t*>(node_ptr + sizeof(int32_t));
    const size_t l_off = layer_offsets[level];
    if (n_off + l_off + sizeof(uint32_t) > graph_remaining) {
        throw std::runtime_error("Corrupted layer offset in graph record");
    }
    const uint8_t* layer_ptr = node_ptr + l_off;
    const uint32_t count = *reinterpret_cast<const uint32_t*>(layer_ptr);
    if (n_off + l_off + sizeof(uint32_t) + count * sizeof(NodeId) > graph_remaining) {
        throw std::runtime_error("Corrupted neighbor list in graph record");
    }
    const auto* nbrs = reinterpret_cast<const NodeId*>(layer_ptr + sizeof(uint32_t));
    return {nbrs, count};
}

VectorId MmapHnswIndex::node_external_id(NodeId node) const {
    if (node >= m_count) {
        throw std::out_of_range("NodeId out of range");
    }
    return m_ids[node];
}

NodeId MmapHnswIndex::greedy_search_layer(const float* query, NodeId enter_point, int layer) const {
    NodeId curr = enter_point;
    Distance curr_dist = compute_node_distance(query, curr);

    bool changed = true;
    while (changed) {
        changed = false;
        auto neighbors = node_neighbors(curr, layer);
        NodeId best_nbr = curr;
        Distance best_dist = curr_dist;
        VectorId best_vec_id = m_ids[curr];

        for (NodeId neighbor : neighbors) {
            prefetch_vector(get_vector_ptr(neighbor), m_dimension);
            const Distance d = compute_node_distance(query, neighbor);
            const VectorId neighbor_vec_id = m_ids[neighbor];
            if (d < best_dist || (d == best_dist && neighbor_vec_id < best_vec_id)) {
                best_dist = d;
                best_nbr = neighbor;
                best_vec_id = neighbor_vec_id;
                changed = true;
            }
        }
        if (changed) {
            curr = best_nbr;
            curr_dist = best_dist;
        }
    }
    return curr;
}

std::vector<Candidate> MmapHnswIndex::search_layer(
    const float* query,
    NodeId enter_point,
    size_t ef,
    int layer
) const {
    std::priority_queue<Candidate, std::vector<Candidate>, MinCandidateCmp> candidates;
    std::priority_queue<Candidate, std::vector<Candidate>, MaxCandidateCmp> nearest;

    auto& visited = thread_visited_list();
    visited.reset(m_count);

    const Distance ep_dist = compute_node_distance(query, enter_point);
    const Candidate ep_cand{ep_dist, enter_point, m_ids[enter_point]};
    candidates.push(ep_cand);
    nearest.push(ep_cand);
    visited.set(enter_point);

    while (!candidates.empty()) {
        const Candidate curr = candidates.top();
        candidates.pop();

        const Candidate furthest = nearest.top();
        if (furthest < curr) {
            break;
        }

        auto neighbors = node_neighbors(curr.id, layer);
        for (NodeId neighbor : neighbors) {
            if (!visited.test(neighbor)) {
                visited.set(neighbor);
                prefetch_vector(get_vector_ptr(neighbor), m_dimension);

                const Distance d = compute_node_distance(query, neighbor);
                const Candidate cand{d, neighbor, m_ids[neighbor]};

                if (cand < nearest.top() || nearest.size() < ef) {
                    candidates.push(cand);
                    nearest.push(cand);

                    if (nearest.size() > ef) {
                        nearest.pop();
                    }
                }
            }
        }
    }

    std::vector<Candidate> result(nearest.size());
    for (size_t i = result.size(); i > 0; --i) {
        result[i - 1] = nearest.top();
        nearest.pop();
    }
    return result;
}

std::vector<SearchResult> MmapHnswIndex::search(std::span<const float> query, size_t k) const {
    return search(query, k, m_config.ef_search);
}

std::vector<SearchResult> MmapHnswIndex::search(std::span<const float> query, size_t k, size_t ef_search) const {
    if (query.size() != m_dimension) {
        throw std::invalid_argument("Query dimension does not match index dimension");
    }
    for (float val : query) {
        if (std::isnan(val) || std::isinf(val)) {
            throw std::invalid_argument("Query vector contains NaN or Infinity values");
        }
    }
    if (ef_search == 0) {
        throw std::invalid_argument("ef_search must be strictly positive");
    }
    if (m_count == 0 || k == 0) {
        return {};
    }

    const size_t ef = std::max(k, ef_search);
    NodeId curr_ep = m_enter_point;
    const float* query_ptr = query.data();

    for (int lc = m_max_level; lc >= 1; --lc) {
        curr_ep = greedy_search_layer(query_ptr, curr_ep, lc);
    }

    auto candidates = search_layer(query_ptr, curr_ep, ef, 0);

    const size_t num_results = std::min(k, candidates.size());
    std::vector<SearchResult> results;
    results.reserve(num_results);

    for (size_t i = 0; i < num_results; ++i) {
        results.push_back({
            .id = m_ids[candidates[i].id],
            .distance = candidates[i].dist
        });
    }

    std::stable_sort(results.begin(), results.end());
    return results;
}

std::vector<std::vector<SearchResult>> MmapHnswIndex::search_batch(
    std::span<const float> queries,
    size_t num_queries,
    size_t k
) const {
    return search_batch(queries, num_queries, k, m_config.ef_search);
}

std::vector<std::vector<SearchResult>> MmapHnswIndex::search_batch(
    std::span<const float> queries,
    size_t num_queries,
    size_t k,
    size_t ef_search
) const {
    if (queries.size() != num_queries * m_dimension) {
        throw std::invalid_argument("Batch queries buffer size does not match num_queries * dimension");
    }
    std::vector<std::vector<SearchResult>> batch_results(num_queries);
    for (size_t q = 0; q < num_queries; ++q) {
        batch_results[q] = search(queries.subspan(q * m_dimension, m_dimension), k, ef_search);
    }
    return batch_results;
}

std::span<const float> MmapHnswIndex::get_vector(VectorId id) const {
    ensure_id_map();
    const auto it = m_id_to_node.find(id);
    if (it == m_id_to_node.end()) {
        throw std::out_of_range("VectorId not found in MmapHnswIndex");
    }
    return get_vector_by_node(it->second);
}

std::span<const float> MmapHnswIndex::get_vector_by_node(NodeId node) const {
    if (node >= m_count) {
        throw std::out_of_range("NodeId out of range");
    }
    return {get_vector_ptr(node), m_dimension};
}

bool MmapHnswIndex::contains(VectorId id) const {
    ensure_id_map();
    return m_id_to_node.contains(id);
}

bool MmapHnswIndex::verify_integrity() const {
    if (!m_mmap.is_open() || m_mmap.size() < sizeof(FileHeader)) return false;
    const auto* header = reinterpret_cast<const FileHeader*>(m_mmap.data());
    if (header->total_file_size > m_mmap.size()) return false;
    if (header->header_checksum != compute_header_checksum(*header)) return false;
    if (header->total_file_size <= sizeof(FileHeader)) {
        return header->payload_checksum == FNV_OFFSET_BASIS;
    }
    const uint64_t hash = compute_checksum(m_mmap.data() + sizeof(FileHeader), header->total_file_size - sizeof(FileHeader));
    return hash == header->payload_checksum;
}

// =============================================================================
// MmapFlatIndexSQ8 Implementation
// =============================================================================

MmapFlatIndexSQ8::MmapFlatIndexSQ8(const std::filesystem::path& path, SimdLevel simd)
    : m_mmap(path)
    , m_simd(simd)
    , m_effective_simd(simd == SimdLevel::Auto ? detect_supported_simd() : simd)
    , m_id_map_flag(std::make_unique<std::once_flag>())
{
    if (!m_mmap.is_open() || m_mmap.size() < sizeof(FileHeader)) {
        throw std::runtime_error("File is empty or truncated: " + path.string());
    }
    const auto* header = reinterpret_cast<const FileHeader*>(m_mmap.data());
    validate_header(*header, m_mmap.size(), IndexType::FlatSQ8);

    m_dimension = header->dimension;
    m_code_stride = compute_padded_code_dimension(m_dimension);
    m_count = header->count;
    m_metric = static_cast<MetricType>(header->metric_type);
    m_asym_kernel = resolve_asymmetric_distance_kernel(m_metric, simd);
    m_batch4_asym_kernel = resolve_batch4_asymmetric_distance_kernel(m_metric, simd);

    if (m_count > 0) {
        m_ids = reinterpret_cast<const VectorId*>(m_mmap.data() + header->ids_offset);
        m_codes = m_mmap.data() + header->vectors_offset;
        m_scales = reinterpret_cast<const float*>(m_mmap.data() + header->sq8_meta_offset);
        m_offsets = m_scales + m_count;
    }
}

MmapFlatIndexSQ8::MmapFlatIndexSQ8(MmapFlatIndexSQ8&& other) noexcept
    : m_mmap(std::move(other.m_mmap))
    , m_codes(other.m_codes)
    , m_scales(other.m_scales)
    , m_offsets(other.m_offsets)
    , m_ids(other.m_ids)
    , m_dimension(other.m_dimension)
    , m_code_stride(other.m_code_stride)
    , m_count(other.m_count)
    , m_metric(other.m_metric)
    , m_simd(other.m_simd)
    , m_effective_simd(other.m_effective_simd)
    , m_asym_kernel(other.m_asym_kernel)
    , m_batch4_asym_kernel(other.m_batch4_asym_kernel)
    , m_id_map_flag(std::make_unique<std::once_flag>())
    , m_id_to_idx(std::move(other.m_id_to_idx))
{
    other.m_codes = nullptr;
    other.m_scales = nullptr;
    other.m_offsets = nullptr;
    other.m_ids = nullptr;
    other.m_count = 0;
}

MmapFlatIndexSQ8& MmapFlatIndexSQ8::operator=(MmapFlatIndexSQ8&& other) noexcept {
    if (this != &other) {
        m_mmap = std::move(other.m_mmap);
        m_codes = other.m_codes;
        m_scales = other.m_scales;
        m_offsets = other.m_offsets;
        m_ids = other.m_ids;
        m_dimension = other.m_dimension;
        m_code_stride = other.m_code_stride;
        m_count = other.m_count;
        m_metric = other.m_metric;
        m_simd = other.m_simd;
        m_effective_simd = other.m_effective_simd;
        m_asym_kernel = other.m_asym_kernel;
        m_batch4_asym_kernel = other.m_batch4_asym_kernel;
        m_id_map_flag = std::make_unique<std::once_flag>();
        m_id_to_idx = std::move(other.m_id_to_idx);

        other.m_codes = nullptr;
        other.m_scales = nullptr;
        other.m_offsets = nullptr;
        other.m_ids = nullptr;
        other.m_count = 0;
    }
    return *this;
}

void MmapFlatIndexSQ8::ensure_id_map() const {
    if (!m_id_map_flag) {
        m_id_map_flag = std::make_unique<std::once_flag>();
    }
    std::call_once(*m_id_map_flag, [this]() {
        m_id_to_idx.reserve(m_count);
        for (size_t i = 0; i < m_count; ++i) {
            m_id_to_idx.emplace(m_ids[i], i);
        }
    });
}

std::vector<SearchResult> MmapFlatIndexSQ8::search(std::span<const float> query, size_t k) const {
    if (query.size() != m_dimension) {
        throw std::invalid_argument("Query vector dimension does not match FlatIndexSQ8 dimension");
    }
    for (float val : query) {
        if (std::isnan(val) || std::isinf(val)) {
            throw std::invalid_argument("Query vector contains NaN or Infinity values");
        }
    }
    if (k == 0 || m_count == 0) {
        return {};
    }

    const size_t N = m_count;
    if (N <= k) {
        std::vector<SearchResult> results;
        results.reserve(N);
        size_t i = 0;
        for (; i + 4 <= N; i += 4) {
            if (i + 8 <= N) {
                prefetch_quantized_batch_4(
                    &m_codes[(i + 4) * m_code_stride],
                    &m_codes[(i + 5) * m_code_stride],
                    &m_codes[(i + 6) * m_code_stride],
                    &m_codes[(i + 7) * m_code_stride],
                    m_code_stride
                );
            }
            float dists[4];
            m_batch4_asym_kernel(
                query.data(),
                &m_codes[i * m_code_stride], m_scales[i], m_offsets[i],
                &m_codes[(i + 1) * m_code_stride], m_scales[i + 1], m_offsets[i + 1],
                &m_codes[(i + 2) * m_code_stride], m_scales[i + 2], m_offsets[i + 2],
                &m_codes[(i + 3) * m_code_stride], m_scales[i + 3], m_offsets[i + 3],
                m_dimension,
                dists
            );
            for (size_t b = 0; b < 4; ++b) {
                results.push_back({m_ids[i + b], dists[b]});
            }
        }
        for (; i < N; ++i) {
            results.push_back({
                m_ids[i],
                m_asym_kernel(query.data(), &m_codes[i * m_code_stride], m_scales[i], m_offsets[i], m_dimension)
            });
        }
        std::sort(results.begin(), results.end());
        return results;
    }

    std::vector<HeapCandidate> heap;
    heap.reserve(k);

    size_t i = 0;
    for (; i + 4 <= k; i += 4) {
        if (i + 8 <= k) {
            prefetch_quantized_batch_4(
                &m_codes[(i + 4) * m_code_stride],
                &m_codes[(i + 5) * m_code_stride],
                &m_codes[(i + 6) * m_code_stride],
                &m_codes[(i + 7) * m_code_stride],
                m_code_stride
            );
        }
        float dists[4];
        m_batch4_asym_kernel(
            query.data(),
            &m_codes[i * m_code_stride], m_scales[i], m_offsets[i],
            &m_codes[(i + 1) * m_code_stride], m_scales[i + 1], m_offsets[i + 1],
            &m_codes[(i + 2) * m_code_stride], m_scales[i + 2], m_offsets[i + 2],
            &m_codes[(i + 3) * m_code_stride], m_scales[i + 3], m_offsets[i + 3],
            m_dimension,
            dists
        );
        for (size_t b = 0; b < 4; ++b) {
            heap.push_back({dists[b], m_ids[i + b]});
        }
    }
    for (; i < k; ++i) {
        const float dist = m_asym_kernel(query.data(), &m_codes[i * m_code_stride], m_scales[i], m_offsets[i], m_dimension);
        heap.push_back({dist, m_ids[i]});
    }

    std::make_heap(heap.begin(), heap.end());

    for (; i + 4 <= N; i += 4) {
        if (i + 8 <= N) {
            prefetch_quantized_batch_4(
                &m_codes[(i + 4) * m_code_stride],
                &m_codes[(i + 5) * m_code_stride],
                &m_codes[(i + 6) * m_code_stride],
                &m_codes[(i + 7) * m_code_stride],
                m_code_stride
            );
        }
        float dists[4];
        m_batch4_asym_kernel(
            query.data(),
            &m_codes[i * m_code_stride], m_scales[i], m_offsets[i],
            &m_codes[(i + 1) * m_code_stride], m_scales[i + 1], m_offsets[i + 1],
            &m_codes[(i + 2) * m_code_stride], m_scales[i + 2], m_offsets[i + 2],
            &m_codes[(i + 3) * m_code_stride], m_scales[i + 3], m_offsets[i + 3],
            m_dimension,
            dists
        );
        for (size_t b = 0; b < 4; ++b) {
            const HeapCandidate cand{dists[b], m_ids[i + b]};
            if (cand < heap.front()) {
                std::pop_heap(heap.begin(), heap.end());
                heap.back() = cand;
                std::push_heap(heap.begin(), heap.end());
            }
        }
    }

    for (; i < N; ++i) {
        const float dist = m_asym_kernel(query.data(), &m_codes[i * m_code_stride], m_scales[i], m_offsets[i], m_dimension);
        const HeapCandidate cand{dist, m_ids[i]};
        if (cand < heap.front()) {
            std::pop_heap(heap.begin(), heap.end());
            heap.back() = cand;
            std::push_heap(heap.begin(), heap.end());
        }
    }

    std::sort_heap(heap.begin(), heap.end());

    std::vector<SearchResult> results;
    results.reserve(k);
    for (const auto& item : heap) {
        results.push_back({item.id, item.distance});
    }
    return results;
}

std::vector<std::vector<SearchResult>> MmapFlatIndexSQ8::search_batch(
    std::span<const float> queries,
    size_t num_queries,
    size_t k
) const {
    if (queries.size() != num_queries * m_dimension) {
        throw std::invalid_argument("Queries buffer size does not match num_queries * dimension");
    }
    std::vector<std::vector<SearchResult>> batch_results(num_queries);
    for (size_t q = 0; q < num_queries; ++q) {
        batch_results[q] = search(queries.subspan(q * m_dimension, m_dimension), k);
    }
    return batch_results;
}

std::vector<float> MmapFlatIndexSQ8::reconstruct(VectorId id) const {
    std::vector<float> out(m_dimension);
    reconstruct(id, out);
    return out;
}

void MmapFlatIndexSQ8::reconstruct(VectorId id, std::span<float> out) const {
    if (out.size() != m_dimension) {
        throw std::invalid_argument("Output buffer dimension mismatch");
    }
    const auto view = get_quantized_vector(id);
    dequantize_vector(view, out, m_simd);
}

QuantizedVectorView MmapFlatIndexSQ8::get_quantized_vector(VectorId id) const {
    ensure_id_map();
    const auto it = m_id_to_idx.find(id);
    if (it == m_id_to_idx.end()) {
        throw std::out_of_range("VectorId not found in MmapFlatIndexSQ8");
    }
    const size_t idx = it->second;
    return {
        std::span<const uint8_t>(&m_codes[idx * m_code_stride], m_dimension),
        m_scales[idx],
        m_offsets[idx]
    };
}

bool MmapFlatIndexSQ8::contains(VectorId id) const {
    ensure_id_map();
    return m_id_to_idx.contains(id);
}

bool MmapFlatIndexSQ8::verify_integrity() const {
    if (!m_mmap.is_open() || m_mmap.size() < sizeof(FileHeader)) return false;
    const auto* header = reinterpret_cast<const FileHeader*>(m_mmap.data());
    if (header->total_file_size > m_mmap.size()) return false;
    if (header->header_checksum != compute_header_checksum(*header)) return false;
    if (header->total_file_size <= sizeof(FileHeader)) {
        return header->payload_checksum == FNV_OFFSET_BASIS;
    }
    const uint64_t hash = compute_checksum(m_mmap.data() + sizeof(FileHeader), header->total_file_size - sizeof(FileHeader));
    return hash == header->payload_checksum;
}

// =============================================================================
// MmapHnswIndexSQ8 Implementation
// =============================================================================

MmapHnswIndexSQ8::MmapHnswIndexSQ8(const std::filesystem::path& path, SimdLevel simd)
    : m_mmap(path)
    , m_simd(simd)
    , m_effective_simd(simd == SimdLevel::Auto ? detect_supported_simd() : simd)
    , m_id_map_flag(std::make_unique<std::once_flag>())
{
    if (!m_mmap.is_open() || m_mmap.size() < sizeof(FileHeader)) {
        throw std::runtime_error("File is empty or truncated: " + path.string());
    }
    const auto* header = reinterpret_cast<const FileHeader*>(m_mmap.data());
    validate_header(*header, m_mmap.size(), IndexType::HnswSQ8);

    m_dimension = header->dimension;
    m_code_stride = compute_padded_code_dimension(m_dimension);
    m_count = header->count;
    m_metric = static_cast<MetricType>(header->metric_type);
    m_asym_kernel = resolve_asymmetric_distance_kernel(m_metric, simd);
    m_sym_kernel = resolve_symmetric_distance_kernel(m_metric, simd);

    m_config.m = header->m;
    m_config.max_m0 = header->max_m0;
    m_config.ef_construction = header->ef_construction;
    m_config.ef_search = header->ef_search;
    m_config.alpha = header->alpha;

    m_enter_point_level = header->max_level;
    m_enter_point = header->enter_point;

    if (m_count > 0) {
        m_ids = reinterpret_cast<const VectorId*>(m_mmap.data() + header->ids_offset);
        m_codes = m_mmap.data() + header->vectors_offset;
        m_scales = reinterpret_cast<const float*>(m_mmap.data() + header->sq8_meta_offset);
        m_offsets = m_scales + m_count;
        m_graph_base = m_mmap.data() + header->graph_offset;
        m_node_offsets = reinterpret_cast<const uint64_t*>(m_graph_base);
    }
}

MmapHnswIndexSQ8::MmapHnswIndexSQ8(MmapHnswIndexSQ8&& other) noexcept
    : m_mmap(std::move(other.m_mmap))
    , m_codes(other.m_codes)
    , m_scales(other.m_scales)
    , m_offsets(other.m_offsets)
    , m_ids(other.m_ids)
    , m_node_offsets(other.m_node_offsets)
    , m_graph_base(other.m_graph_base)
    , m_dimension(other.m_dimension)
    , m_code_stride(other.m_code_stride)
    , m_count(other.m_count)
    , m_metric(other.m_metric)
    , m_simd(other.m_simd)
    , m_effective_simd(other.m_effective_simd)
    , m_asym_kernel(other.m_asym_kernel)
    , m_sym_kernel(other.m_sym_kernel)
    , m_config(other.m_config)
    , m_enter_point_level(other.m_enter_point_level)
    , m_enter_point(other.m_enter_point)
    , m_id_map_flag(std::make_unique<std::once_flag>())
    , m_id_to_node(std::move(other.m_id_to_node))
{
    other.m_codes = nullptr;
    other.m_scales = nullptr;
    other.m_offsets = nullptr;
    other.m_ids = nullptr;
    other.m_node_offsets = nullptr;
    other.m_graph_base = nullptr;
    other.m_count = 0;
}

MmapHnswIndexSQ8& MmapHnswIndexSQ8::operator=(MmapHnswIndexSQ8&& other) noexcept {
    if (this != &other) {
        m_mmap = std::move(other.m_mmap);
        m_codes = other.m_codes;
        m_scales = other.m_scales;
        m_offsets = other.m_offsets;
        m_ids = other.m_ids;
        m_node_offsets = other.m_node_offsets;
        m_graph_base = other.m_graph_base;
        m_dimension = other.m_dimension;
        m_code_stride = other.m_code_stride;
        m_count = other.m_count;
        m_metric = other.m_metric;
        m_simd = other.m_simd;
        m_effective_simd = other.m_effective_simd;
        m_asym_kernel = other.m_asym_kernel;
        m_sym_kernel = other.m_sym_kernel;
        m_config = other.m_config;
        m_enter_point_level = other.m_enter_point_level;
        m_enter_point = other.m_enter_point;
        m_id_map_flag = std::make_unique<std::once_flag>();
        m_id_to_node = std::move(other.m_id_to_node);

        other.m_codes = nullptr;
        other.m_scales = nullptr;
        other.m_offsets = nullptr;
        other.m_ids = nullptr;
        other.m_node_offsets = nullptr;
        other.m_graph_base = nullptr;
        other.m_count = 0;
    }
    return *this;
}

void MmapHnswIndexSQ8::ensure_id_map() const {
    if (!m_id_map_flag) {
        m_id_map_flag = std::make_unique<std::once_flag>();
    }
    std::call_once(*m_id_map_flag, [this]() {
        m_id_to_node.reserve(m_count);
        for (size_t i = 0; i < m_count; ++i) {
            m_id_to_node.emplace(m_ids[i], static_cast<NodeId>(i));
        }
    });
}

int MmapHnswIndexSQ8::node_level(NodeId node) const {
    if (node >= m_count) {
        throw std::out_of_range("NodeId out of range");
    }
    const uint64_t n_off = m_node_offsets[node];
    const size_t graph_remaining = m_mmap.size() - static_cast<size_t>(m_graph_base - m_mmap.data());
    if (n_off + sizeof(int32_t) > graph_remaining) {
        throw std::runtime_error("Corrupted graph node offset");
    }
    const uint8_t* node_ptr = m_graph_base + n_off;
    const int32_t lvl = *reinterpret_cast<const int32_t*>(node_ptr);
    if (lvl < 0 || lvl > HnswIndex::MAX_LEVEL) {
        throw std::runtime_error("Corrupted node level in graph record");
    }
    return lvl;
}

std::span<const NodeId> MmapHnswIndexSQ8::node_neighbors(NodeId node, int level) const {
    if (node >= m_count) {
        throw std::out_of_range("NodeId out of range");
    }
    const uint64_t n_off = m_node_offsets[node];
    const size_t graph_remaining = m_mmap.size() - static_cast<size_t>(m_graph_base - m_mmap.data());
    if (n_off + sizeof(int32_t) > graph_remaining) {
        throw std::runtime_error("Corrupted graph node offset");
    }
    const uint8_t* node_ptr = m_graph_base + n_off;
    const int32_t max_lvl = *reinterpret_cast<const int32_t*>(node_ptr);
    if (level < 0 || level > max_lvl) {
        throw std::out_of_range("Layer level out of range for node");
    }
    const size_t num_layers = static_cast<size_t>(max_lvl + 1);
    if (n_off + sizeof(int32_t) + num_layers * sizeof(uint32_t) > graph_remaining) {
        throw std::runtime_error("Corrupted layer offsets table in graph record");
    }
    const auto* layer_offsets = reinterpret_cast<const uint32_t*>(node_ptr + sizeof(int32_t));
    const size_t l_off = layer_offsets[level];
    if (n_off + l_off + sizeof(uint32_t) > graph_remaining) {
        throw std::runtime_error("Corrupted layer offset in graph record");
    }
    const uint8_t* layer_ptr = node_ptr + l_off;
    const uint32_t count = *reinterpret_cast<const uint32_t*>(layer_ptr);
    if (n_off + l_off + sizeof(uint32_t) + count * sizeof(NodeId) > graph_remaining) {
        throw std::runtime_error("Corrupted neighbor list in graph record");
    }
    const auto* nbrs = reinterpret_cast<const NodeId*>(layer_ptr + sizeof(uint32_t));
    return {nbrs, count};
}

VectorId MmapHnswIndexSQ8::node_external_id(NodeId node) const {
    if (node >= m_count) {
        throw std::out_of_range("NodeId out of range");
    }
    return m_ids[node];
}

QuantizedVectorView MmapHnswIndexSQ8::get_quantized_node_vector(NodeId node) const {
    if (node >= m_count) {
        throw std::out_of_range("NodeId out of range");
    }
    return {
        std::span<const uint8_t>(get_code_ptr(node), m_dimension),
        m_scales[node],
        m_offsets[node]
    };
}

QuantizedVectorView MmapHnswIndexSQ8::get_quantized_vector(VectorId id) const {
    ensure_id_map();
    const auto it = m_id_to_node.find(id);
    if (it == m_id_to_node.end()) {
        throw std::out_of_range("VectorId not found in MmapHnswIndexSQ8");
    }
    return get_quantized_node_vector(it->second);
}

std::vector<float> MmapHnswIndexSQ8::reconstruct(VectorId id) const {
    std::vector<float> out(m_dimension);
    reconstruct(id, out);
    return out;
}

void MmapHnswIndexSQ8::reconstruct(VectorId id, std::span<float> out) const {
    if (out.size() != m_dimension) {
        throw std::invalid_argument("Output buffer dimension mismatch");
    }
    const auto view = get_quantized_vector(id);
    dequantize_vector(view, out, m_simd);
}

bool MmapHnswIndexSQ8::contains(VectorId id) const {
    ensure_id_map();
    return m_id_to_node.contains(id);
}

bool MmapHnswIndexSQ8::verify_integrity() const {
    if (!m_mmap.is_open() || m_mmap.size() < sizeof(FileHeader)) return false;
    const auto* header = reinterpret_cast<const FileHeader*>(m_mmap.data());
    if (header->total_file_size > m_mmap.size()) return false;
    if (header->header_checksum != compute_header_checksum(*header)) return false;
    if (header->total_file_size <= sizeof(FileHeader)) {
        return header->payload_checksum == FNV_OFFSET_BASIS;
    }
    const uint64_t hash = compute_checksum(m_mmap.data() + sizeof(FileHeader), header->total_file_size - sizeof(FileHeader));
    return hash == header->payload_checksum;
}

NodeId MmapHnswIndexSQ8::greedy_search_layer(const float* query, NodeId enter_point, int layer) const {
    NodeId curr = enter_point;
    Distance curr_dist = compute_node_distance(query, curr);

    bool changed = true;
    while (changed) {
        changed = false;
        auto neighbors = node_neighbors(curr, layer);
        NodeId best_nbr = curr;
        Distance best_dist = curr_dist;
        VectorId best_vec_id = m_ids[curr];

        for (NodeId neighbor : neighbors) {
            prefetch_quantized_vector(get_code_ptr(neighbor), m_code_stride);
            const Distance d = compute_node_distance(query, neighbor);
            const VectorId neighbor_vec_id = m_ids[neighbor];
            if (d < best_dist || (d == best_dist && neighbor_vec_id < best_vec_id)) {
                best_dist = d;
                best_nbr = neighbor;
                best_vec_id = neighbor_vec_id;
                changed = true;
            }
        }
        if (changed) {
            curr = best_nbr;
            curr_dist = best_dist;
        }
    }
    return curr;
}

std::vector<Candidate> MmapHnswIndexSQ8::search_layer(
    const float* query,
    NodeId enter_point,
    size_t ef,
    int layer
) const {
    std::priority_queue<Candidate, std::vector<Candidate>, MinCandidateCmp> candidates;
    std::priority_queue<Candidate, std::vector<Candidate>, MaxCandidateCmp> nearest;

    auto& visited = thread_visited_list();
    visited.reset(m_count);

    const Distance ep_dist = compute_node_distance(query, enter_point);
    const Candidate ep_cand{ep_dist, enter_point, m_ids[enter_point]};
    candidates.push(ep_cand);
    nearest.push(ep_cand);
    visited.set(enter_point);

    while (!candidates.empty()) {
        const Candidate curr = candidates.top();
        candidates.pop();

        const Candidate furthest = nearest.top();
        if (furthest < curr) {
            break;
        }

        auto neighbors = node_neighbors(curr.id, layer);
        for (NodeId neighbor : neighbors) {
            if (!visited.test(neighbor)) {
                visited.set(neighbor);
                prefetch_quantized_vector(get_code_ptr(neighbor), m_code_stride);

                const Distance d = compute_node_distance(query, neighbor);
                const Candidate cand{d, neighbor, m_ids[neighbor]};

                if (cand < nearest.top() || nearest.size() < ef) {
                    candidates.push(cand);
                    nearest.push(cand);

                    if (nearest.size() > ef) {
                        nearest.pop();
                    }
                }
            }
        }
    }

    std::vector<Candidate> result(nearest.size());
    for (size_t i = result.size(); i > 0; --i) {
        result[i - 1] = nearest.top();
        nearest.pop();
    }
    return result;
}

std::vector<SearchResult> MmapHnswIndexSQ8::search(std::span<const float> query, size_t k) const {
    return search(query, k, m_config.ef_search);
}

std::vector<SearchResult> MmapHnswIndexSQ8::search(std::span<const float> query, size_t k, size_t ef_search) const {
    if (query.size() != m_dimension) {
        throw std::invalid_argument("Query dimension does not match index dimension");
    }
    for (float val : query) {
        if (std::isnan(val) || std::isinf(val)) {
            throw std::invalid_argument("Query vector contains NaN or Infinity values");
        }
    }
    if (ef_search == 0) {
        throw std::invalid_argument("ef_search must be strictly positive");
    }
    if (m_count == 0 || k == 0) {
        return {};
    }

    const size_t ef = std::max(k, ef_search);
    NodeId curr_ep = m_enter_point;
    const float* query_ptr = query.data();

    for (int lc = m_enter_point_level; lc >= 1; --lc) {
        curr_ep = greedy_search_layer(query_ptr, curr_ep, lc);
    }

    auto candidates = search_layer(query_ptr, curr_ep, ef, 0);

    const size_t num_results = std::min(k, candidates.size());
    std::vector<SearchResult> results;
    results.reserve(num_results);

    for (size_t i = 0; i < num_results; ++i) {
        results.push_back({
            .id = m_ids[candidates[i].id],
            .distance = candidates[i].dist
        });
    }

    std::stable_sort(results.begin(), results.end());
    return results;
}

std::vector<std::vector<SearchResult>> MmapHnswIndexSQ8::search_batch(
    std::span<const float> queries,
    size_t num_queries,
    size_t k
) const {
    return search_batch(queries, num_queries, k, m_config.ef_search);
}

std::vector<std::vector<SearchResult>> MmapHnswIndexSQ8::search_batch(
    std::span<const float> queries,
    size_t num_queries,
    size_t k,
    size_t ef_search
) const {
    if (queries.size() != num_queries * m_dimension) {
        throw std::invalid_argument("Batch queries buffer size does not match num_queries * dimension");
    }
    std::vector<std::vector<SearchResult>> batch_results(num_queries);
    for (size_t q = 0; q < num_queries; ++q) {
        batch_results[q] = search(queries.subspan(q * m_dimension, m_dimension), k, ef_search);
    }
    return batch_results;
}

} // namespace hnsw
