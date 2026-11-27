#include "hnsw/dataset_loader.hpp"
#include "hnsw/flat_index.hpp"
#include "hnsw/synthetic.hpp"

#include <algorithm>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <stdexcept>
#include <unordered_set>

#if defined(_WIN32) || defined(_WIN64)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace hnsw {

// ============================================================================
// MemoryMappedFile Implementation
// ============================================================================

struct MemoryMappedFile::Impl {
#if defined(_WIN32) || defined(_WIN64)
    HANDLE file_handle{INVALID_HANDLE_VALUE};
    HANDLE mapping_handle{nullptr};
#else
    int fd{-1};
#endif
    void* mapped_ptr{nullptr};
    size_t file_size{0};
    bool is_open{false};

    ~Impl() {
        close();
    }

    void close() noexcept {
        if (mapped_ptr) {
#if defined(_WIN32) || defined(_WIN64)
            UnmapViewOfFile(mapped_ptr);
#else
            munmap(mapped_ptr, file_size);
#endif
            mapped_ptr = nullptr;
        }

#if defined(_WIN32) || defined(_WIN64)
        if (mapping_handle) {
            CloseHandle(mapping_handle);
            mapping_handle = nullptr;
        }
        if (file_handle != INVALID_HANDLE_VALUE) {
            CloseHandle(file_handle);
            file_handle = INVALID_HANDLE_VALUE;
        }
#else
        if (fd >= 0) {
            ::close(fd);
            fd = -1;
        }
#endif
        file_size = 0;
        is_open = false;
    }
};

MemoryMappedFile::MemoryMappedFile()
    : m_impl(std::make_unique<Impl>()) {}

MemoryMappedFile::MemoryMappedFile(const std::filesystem::path& path)
    : MemoryMappedFile() {
    open(path);
}

void MemoryMappedFile::open(const std::filesystem::path& path) {
    if (!m_impl) {
        m_impl = std::make_unique<Impl>();
    }
    m_impl->close();

    const std::string filepath = path.string();
    std::error_code ec;
    if (!std::filesystem::exists(path, ec) || ec) {
        throw std::runtime_error("File does not exist: " + filepath);
    }
    if (std::filesystem::is_directory(path, ec)) {
        throw std::runtime_error("Path is a directory: " + filepath);
    }
    if (!std::filesystem::is_regular_file(path, ec) || ec) {
        throw std::runtime_error("Path is not a regular file: " + filepath);
    }

#if defined(_WIN32) || defined(_WIN64)
    m_impl->file_handle = CreateFileW(
        path.c_str(),
        GENERIC_READ,
        FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
        nullptr,
        OPEN_EXISTING,
        FILE_ATTRIBUTE_NORMAL,
        nullptr
    );

    if (m_impl->file_handle == INVALID_HANDLE_VALUE) {
        throw std::runtime_error("Failed to open file for memory mapping: " + filepath);
    }

    LARGE_INTEGER size_val;
    if (!GetFileSizeEx(m_impl->file_handle, &size_val)) {
        m_impl->close();
        throw std::runtime_error("Failed to query file size: " + filepath);
    }

    m_impl->file_size = static_cast<size_t>(size_val.QuadPart);
    if (m_impl->file_size == 0) {
        m_impl->mapped_ptr = nullptr;
        m_impl->is_open = true;
        return;
    }

    m_impl->mapping_handle = CreateFileMappingW(
        m_impl->file_handle,
        nullptr,
        PAGE_READONLY,
        0,
        0,
        nullptr
    );

    if (!m_impl->mapping_handle) {
        m_impl->close();
        throw std::runtime_error("Failed to create file mapping object: " + filepath);
    }

    m_impl->mapped_ptr = MapViewOfFile(
        m_impl->mapping_handle,
        FILE_MAP_READ,
        0,
        0,
        0
    );

    if (!m_impl->mapped_ptr) {
        m_impl->close();
        throw std::runtime_error("Failed to map view of file: " + filepath);
    }
    m_impl->is_open = true;
#else
    m_impl->fd = ::open(filepath.c_str(), O_RDONLY);
    if (m_impl->fd < 0) {
        throw std::runtime_error("Failed to open file for memory mapping: " + filepath);
    }

    struct stat sb;
    if (::fstat(m_impl->fd, &sb) < 0 || sb.st_size < 0) {
        m_impl->close();
        throw std::runtime_error("Failed to stat file: " + filepath);
    }

    m_impl->file_size = static_cast<size_t>(sb.st_size);
    if (m_impl->file_size == 0) {
        m_impl->mapped_ptr = nullptr;
        m_impl->is_open = true;
        return;
    }

    m_impl->mapped_ptr = ::mmap(nullptr, m_impl->file_size, PROT_READ, MAP_SHARED, m_impl->fd, 0);
    if (m_impl->mapped_ptr == MAP_FAILED) {
        m_impl->mapped_ptr = nullptr;
        m_impl->close();
        throw std::runtime_error("Failed to mmap file: " + filepath);
    }
    m_impl->is_open = true;
#endif
}

MemoryMappedFile::~MemoryMappedFile() = default;

MemoryMappedFile::MemoryMappedFile(MemoryMappedFile&& other) noexcept
    : m_impl(std::move(other.m_impl)) {}

MemoryMappedFile& MemoryMappedFile::operator=(MemoryMappedFile&& other) noexcept {
    if (this != &other) {
        close();
        m_impl = std::move(other.m_impl);
    }
    return *this;
}

const uint8_t* MemoryMappedFile::data() const noexcept {
    return m_impl ? static_cast<const uint8_t*>(m_impl->mapped_ptr) : nullptr;
}

size_t MemoryMappedFile::size() const noexcept {
    return m_impl ? m_impl->file_size : 0;
}

bool MemoryMappedFile::is_open() const noexcept {
    return m_impl && m_impl->is_open;
}

void MemoryMappedFile::close() noexcept {
    if (m_impl) {
        m_impl->close();
    }
}

// ============================================================================
// MemoryMappedFvecs Implementation
// ============================================================================

MemoryMappedFvecs::MemoryMappedFvecs(const std::string& filepath)
    : m_file(filepath) {
    if (m_file.size() == 0) {
        m_count = 0;
        m_dimension = 0;
        m_stride_bytes = 0;
        return;
    }

    if (m_file.size() < sizeof(int32_t)) {
        throw std::runtime_error("Corrupted .fvecs file: size is smaller than header (" + filepath + ")");
    }

    int32_t first_dim = 0;
    std::memcpy(&first_dim, m_file.data(), sizeof(int32_t));
    if (first_dim <= 0 || static_cast<size_t>(first_dim) > MAX_DATASET_DIMENSION) {
        throw std::runtime_error("Invalid dimension in .fvecs header: " + std::to_string(first_dim));
    }

    m_dimension = static_cast<size_t>(first_dim);
    m_stride_bytes = sizeof(int32_t) + m_dimension * sizeof(float);

    if ((m_file.size() % m_stride_bytes) != 0) {
        throw std::runtime_error("Corrupted .fvecs file: file size " + std::to_string(m_file.size()) +
                                 " is not aligned to record stride " + std::to_string(m_stride_bytes));
    }

    m_count = m_file.size() / m_stride_bytes;

    // Validate dimension consistency across all records
    for (size_t i = 0; i < m_count; ++i) {
        int32_t rec_dim = 0;
        std::memcpy(&rec_dim, m_file.data() + i * m_stride_bytes, sizeof(int32_t));
        if (rec_dim != first_dim) {
            throw std::runtime_error("Dimension mismatch in .fvecs at record " + std::to_string(i) +
                                     ": expected " + std::to_string(first_dim) + ", got " + std::to_string(rec_dim));
        }
    }
}

MemoryMappedFvecs::MemoryMappedFvecs(MemoryMappedFvecs&& other) noexcept
    : m_file(std::move(other.m_file)),
      m_count(other.m_count),
      m_dimension(other.m_dimension),
      m_stride_bytes(other.m_stride_bytes) {
    other.m_count = 0;
    other.m_dimension = 0;
    other.m_stride_bytes = 0;
}

MemoryMappedFvecs& MemoryMappedFvecs::operator=(MemoryMappedFvecs&& other) noexcept {
    if (this != &other) {
        m_file = std::move(other.m_file);
        m_count = other.m_count;
        m_dimension = other.m_dimension;
        m_stride_bytes = other.m_stride_bytes;
        other.m_count = 0;
        other.m_dimension = 0;
        other.m_stride_bytes = 0;
    }
    return *this;
}

std::span<const float> MemoryMappedFvecs::operator[](size_t index) const {
    if (index >= m_count || !m_file.data()) {
        throw std::out_of_range("Vector index " + std::to_string(index) + " out of bounds (" + std::to_string(m_count) + ")");
    }
    const size_t offset = index * m_stride_bytes + sizeof(int32_t);
    return std::span<const float>(
        reinterpret_cast<const float*>(m_file.data() + offset),
        m_dimension
    );
}

std::vector<float, AlignedAllocator<float, 64>> MemoryMappedFvecs::to_aligned_vector(size_t max_vectors) const {
    if (m_count == 0 || !m_file.data()) {
        return {};
    }
    const size_t count = (max_vectors > 0 && max_vectors < m_count) ? max_vectors : m_count;
    std::vector<float, AlignedAllocator<float, 64>> result(count * m_dimension);
    for (size_t i = 0; i < count; ++i) {
        auto vec = (*this)[i];
        std::memcpy(&result[i * m_dimension], vec.data(), m_dimension * sizeof(float));
    }
    return result;
}

// ============================================================================
// MemoryMappedIvecs Implementation
// ============================================================================

MemoryMappedIvecs::MemoryMappedIvecs(const std::string& filepath)
    : m_file(filepath) {
    if (m_file.size() == 0) {
        m_count = 0;
        m_k = 0;
        m_stride_bytes = 0;
        return;
    }

    if (m_file.size() < sizeof(int32_t)) {
        throw std::runtime_error("Corrupted .ivecs file: size is smaller than header (" + filepath + ")");
    }

    int32_t first_k = 0;
    std::memcpy(&first_k, m_file.data(), sizeof(int32_t));
    if (first_k <= 0 || static_cast<size_t>(first_k) > MAX_DATASET_K) {
        throw std::runtime_error("Invalid k in .ivecs header: " + std::to_string(first_k));
    }

    m_k = static_cast<size_t>(first_k);
    m_stride_bytes = sizeof(int32_t) + m_k * sizeof(int32_t);

    if ((m_file.size() % m_stride_bytes) != 0) {
        throw std::runtime_error("Corrupted .ivecs file: file size " + std::to_string(m_file.size()) +
                                 " is not aligned to record stride " + std::to_string(m_stride_bytes));
    }

    m_count = m_file.size() / m_stride_bytes;

    // Validate neighbor count consistency across all records
    for (size_t i = 0; i < m_count; ++i) {
        int32_t rec_k = 0;
        std::memcpy(&rec_k, m_file.data() + i * m_stride_bytes, sizeof(int32_t));
        if (rec_k != first_k) {
            throw std::runtime_error("K mismatch in .ivecs at record " + std::to_string(i) +
                                     ": expected " + std::to_string(first_k) + ", got " + std::to_string(rec_k));
        }
    }
}

MemoryMappedIvecs::MemoryMappedIvecs(MemoryMappedIvecs&& other) noexcept
    : m_file(std::move(other.m_file)),
      m_count(other.m_count),
      m_k(other.m_k),
      m_stride_bytes(other.m_stride_bytes) {
    other.m_count = 0;
    other.m_k = 0;
    other.m_stride_bytes = 0;
}

MemoryMappedIvecs& MemoryMappedIvecs::operator=(MemoryMappedIvecs&& other) noexcept {
    if (this != &other) {
        m_file = std::move(other.m_file);
        m_count = other.m_count;
        m_k = other.m_k;
        m_stride_bytes = other.m_stride_bytes;
        other.m_count = 0;
        other.m_k = 0;
        other.m_stride_bytes = 0;
    }
    return *this;
}

std::span<const int32_t> MemoryMappedIvecs::operator[](size_t index) const {
    if (index >= m_count || !m_file.data()) {
        throw std::out_of_range("Ground truth query index " + std::to_string(index) + " out of bounds (" + std::to_string(m_count) + ")");
    }
    const size_t offset = index * m_stride_bytes + sizeof(int32_t);
    return std::span<const int32_t>(
        reinterpret_cast<const int32_t*>(m_file.data() + offset),
        m_k
    );
}

std::vector<int32_t> MemoryMappedIvecs::to_vector(size_t max_records) const {
    if (m_count == 0 || !m_file.data()) {
        return {};
    }
    const size_t count = (max_records > 0 && max_records < m_count) ? max_records : m_count;
    std::vector<int32_t> result(count * m_k);
    for (size_t i = 0; i < count; ++i) {
        auto row = (*this)[i];
        std::memcpy(&result[i * m_k], row.data(), m_k * sizeof(int32_t));
    }
    return result;
}

// ============================================================================
// Loaders & Savers
// ============================================================================

FvecsDataset load_fvecs(const std::string& filepath, size_t max_vectors) {
    MemoryMappedFvecs mmap(filepath);
    FvecsDataset dataset;
    if (mmap.empty()) {
        return dataset;
    }

    const size_t total = mmap.count();
    const size_t count = (max_vectors > 0 && max_vectors < total) ? max_vectors : total;

    dataset.count = count;
    dataset.dimension = mmap.dimension();
    dataset.data = mmap.to_aligned_vector(count);

    return dataset;
}

IvecsDataset load_ivecs(const std::string& filepath, size_t max_records) {
    MemoryMappedIvecs mmap(filepath);
    IvecsDataset dataset;
    if (mmap.empty()) {
        return dataset;
    }

    const size_t total = mmap.count();
    const size_t count = (max_records > 0 && max_records < total) ? max_records : total;

    dataset.count = count;
    dataset.k = mmap.k();
    dataset.data = mmap.to_vector(count);

    return dataset;
}

FvecsDataset load_fvecs_stream(std::istream& is, size_t max_vectors) {
    FvecsDataset dataset;
    if (!is.good() || is.peek() == std::istream::traits_type::eof()) {
        return dataset;
    }

    int32_t first_dim = 0;
    is.read(reinterpret_cast<char*>(&first_dim), sizeof(int32_t));
    if (is.gcount() < static_cast<std::streamsize>(sizeof(int32_t))) {
        throw std::runtime_error("Corrupted .fvecs stream: header smaller than 4 bytes");
    }
    if (first_dim <= 0 || static_cast<size_t>(first_dim) > MAX_DATASET_DIMENSION) {
        throw std::runtime_error("Invalid dimension in .fvecs stream header: " + std::to_string(first_dim));
    }

    const size_t dim = static_cast<size_t>(first_dim);
    dataset.dimension = dim;

    if (max_vectors > 0) {
        dataset.data.reserve(max_vectors * dim);
    }

    dataset.data.resize(dim);
    is.read(reinterpret_cast<char*>(dataset.data.data()), static_cast<std::streamsize>(dim * sizeof(float)));
    if (is.gcount() < static_cast<std::streamsize>(dim * sizeof(float))) {
        throw std::runtime_error("Corrupted .fvecs stream: truncated vector at index 0");
    }
    dataset.count = 1;

    while (max_vectors == 0 || dataset.count < max_vectors) {
        if (is.peek() == std::istream::traits_type::eof()) {
            break;
        }
        int32_t rec_dim = 0;
        is.read(reinterpret_cast<char*>(&rec_dim), sizeof(int32_t));
        if (is.gcount() == 0) {
            break;
        }
        if (is.gcount() < static_cast<std::streamsize>(sizeof(int32_t))) {
            throw std::runtime_error("Corrupted .fvecs stream: partial header at record " + std::to_string(dataset.count));
        }
        if (rec_dim != first_dim) {
            throw std::runtime_error("Dimension mismatch in .fvecs stream at record " + std::to_string(dataset.count) +
                                     ": expected " + std::to_string(first_dim) + ", got " + std::to_string(rec_dim));
        }

        const size_t current_offset = dataset.data.size();
        dataset.data.resize(current_offset + dim);
        is.read(reinterpret_cast<char*>(&dataset.data[current_offset]), static_cast<std::streamsize>(dim * sizeof(float)));
        if (is.gcount() < static_cast<std::streamsize>(dim * sizeof(float))) {
            throw std::runtime_error("Corrupted .fvecs stream: truncated vector at record " + std::to_string(dataset.count));
        }
        dataset.count++;
    }

    return dataset;
}

FvecsDataset load_fvecs_stream(const std::string& filepath, size_t max_vectors) {
    std::ifstream in(filepath, std::ios::binary);
    if (!in.is_open()) {
        throw std::runtime_error("Failed to open file: " + filepath);
    }
    return load_fvecs_stream(in, max_vectors);
}

IvecsDataset load_ivecs_stream(std::istream& is, size_t max_records) {
    IvecsDataset dataset;
    if (!is.good() || is.peek() == std::istream::traits_type::eof()) {
        return dataset;
    }

    int32_t first_k = 0;
    is.read(reinterpret_cast<char*>(&first_k), sizeof(int32_t));
    if (is.gcount() < static_cast<std::streamsize>(sizeof(int32_t))) {
        throw std::runtime_error("Corrupted .ivecs stream: header smaller than 4 bytes");
    }
    if (first_k <= 0 || static_cast<size_t>(first_k) > MAX_DATASET_K) {
        throw std::runtime_error("Invalid k in .ivecs stream header: " + std::to_string(first_k));
    }

    const size_t k = static_cast<size_t>(first_k);
    dataset.k = k;

    if (max_records > 0) {
        dataset.data.reserve(max_records * k);
    }

    dataset.data.resize(k);
    is.read(reinterpret_cast<char*>(dataset.data.data()), static_cast<std::streamsize>(k * sizeof(int32_t)));
    if (is.gcount() < static_cast<std::streamsize>(k * sizeof(int32_t))) {
        throw std::runtime_error("Corrupted .ivecs stream: truncated record at index 0");
    }
    dataset.count = 1;

    while (max_records == 0 || dataset.count < max_records) {
        if (is.peek() == std::istream::traits_type::eof()) {
            break;
        }
        int32_t rec_k = 0;
        is.read(reinterpret_cast<char*>(&rec_k), sizeof(int32_t));
        if (is.gcount() == 0) {
            break;
        }
        if (is.gcount() < static_cast<std::streamsize>(sizeof(int32_t))) {
            throw std::runtime_error("Corrupted .ivecs stream: partial header at record " + std::to_string(dataset.count));
        }
        if (rec_k != first_k) {
            throw std::runtime_error("K mismatch in .ivecs stream at record " + std::to_string(dataset.count) +
                                     ": expected " + std::to_string(first_k) + ", got " + std::to_string(rec_k));
        }

        const size_t current_offset = dataset.data.size();
        dataset.data.resize(current_offset + k);
        is.read(reinterpret_cast<char*>(&dataset.data[current_offset]), static_cast<std::streamsize>(k * sizeof(int32_t)));
        if (is.gcount() < static_cast<std::streamsize>(k * sizeof(int32_t))) {
            throw std::runtime_error("Corrupted .ivecs stream: truncated record at " + std::to_string(dataset.count));
        }
        dataset.count++;
    }

    return dataset;
}

IvecsDataset load_ivecs_stream(const std::string& filepath, size_t max_records) {
    std::ifstream in(filepath, std::ios::binary);
    if (!in.is_open()) {
        throw std::runtime_error("Failed to open file: " + filepath);
    }
    return load_ivecs_stream(in, max_records);
}

void save_fvecs(const std::string& filepath, std::span<const float> data, size_t dimension) {
    if (dimension == 0 || dimension > MAX_DATASET_DIMENSION) {
        throw std::invalid_argument("Dimension must be positive and <= " + std::to_string(MAX_DATASET_DIMENSION));
    }
    if ((data.size() % dimension) != 0) {
        throw std::invalid_argument("Data size is not an exact multiple of dimension");
    }

    std::filesystem::path p(filepath);
    if (p.has_parent_path()) {
        std::error_code ec;
        std::filesystem::create_directories(p.parent_path(), ec);
        if (ec) {
            throw std::runtime_error("Failed to create parent directory " + p.parent_path().string() + ": " + ec.message());
        }
    }

    std::ofstream out(p, std::ios::binary | std::ios::trunc);
    if (!out.is_open()) {
        throw std::runtime_error("Failed to open file for writing: " + filepath);
    }

    const size_t count = data.size() / dimension;
    const int32_t dim_i32 = static_cast<int32_t>(dimension);

    for (size_t i = 0; i < count; ++i) {
        out.write(reinterpret_cast<const char*>(&dim_i32), sizeof(int32_t));
        out.write(
            reinterpret_cast<const char*>(&data[i * dimension]),
            static_cast<std::streamsize>(dimension * sizeof(float))
        );
    }

    out.flush();
    if (!out.good()) {
        throw std::runtime_error("I/O error while writing to: " + filepath);
    }
}

void save_ivecs(const std::string& filepath, std::span<const int32_t> data, size_t k) {
    if (k == 0 || k > MAX_DATASET_K) {
        throw std::invalid_argument("k must be positive and <= " + std::to_string(MAX_DATASET_K));
    }
    if ((data.size() % k) != 0) {
        throw std::invalid_argument("Data size is not an exact multiple of k");
    }

    std::filesystem::path p(filepath);
    if (p.has_parent_path()) {
        std::error_code ec;
        std::filesystem::create_directories(p.parent_path(), ec);
        if (ec) {
            throw std::runtime_error("Failed to create parent directory " + p.parent_path().string() + ": " + ec.message());
        }
    }

    std::ofstream out(p, std::ios::binary | std::ios::trunc);
    if (!out.is_open()) {
        throw std::runtime_error("Failed to open file for writing: " + filepath);
    }

    const size_t count = data.size() / k;
    const int32_t k_i32 = static_cast<int32_t>(k);

    for (size_t i = 0; i < count; ++i) {
        out.write(reinterpret_cast<const char*>(&k_i32), sizeof(int32_t));
        out.write(
            reinterpret_cast<const char*>(&data[i * k]),
            static_cast<std::streamsize>(k * sizeof(int32_t))
        );
    }

    out.flush();
    if (!out.good()) {
        throw std::runtime_error("I/O error while writing to: " + filepath);
    }
}

// ============================================================================
// Evaluation Metrics
// ============================================================================

double compute_recall_at_k(
    std::span<const SearchResult> search_results,
    std::span<const int32_t> ground_truth,
    size_t k
) {
    if (k == 0) {
        return 0.0;
    }
    const size_t eval_gt_k = std::min(k, ground_truth.size());
    const size_t eval_search_k = std::min(k, search_results.size());
    if (eval_gt_k == 0 || eval_search_k == 0) {
        return 0.0;
    }

    std::unordered_set<VectorId> gt_set;
    gt_set.reserve(eval_gt_k);
    for (size_t g = 0; g < eval_gt_k; ++g) {
        if (ground_truth[g] >= 0) {
            gt_set.insert(static_cast<VectorId>(ground_truth[g]));
        }
    }
    if (gt_set.empty()) {
        return 0.0;
    }

    size_t hits = 0;
    for (size_t i = 0; i < eval_search_k; ++i) {
        if (gt_set.erase(search_results[i].id) > 0) {
            hits++;
        }
    }

    return static_cast<double>(hits) / static_cast<double>(k);
}

double compute_recall_at_k(
    const std::vector<std::vector<SearchResult>>& search_results,
    const IvecsDataset& ground_truth,
    size_t k
) {
    if (search_results.empty() || ground_truth.empty() || k == 0) {
        return 0.0;
    }

    const size_t num_queries = std::min(search_results.size(), ground_truth.count);
    double total_recall = 0.0;
    for (size_t q = 0; q < num_queries; ++q) {
        total_recall += compute_recall_at_k(search_results[q], ground_truth[q], k);
    }

    return total_recall / static_cast<double>(num_queries);
}

double compute_recall_at_k(
    const std::vector<std::vector<SearchResult>>& search_results,
    const std::vector<std::vector<SearchResult>>& ground_truth,
    size_t k
) {
    if (search_results.empty() || ground_truth.empty() || k == 0) {
        return 0.0;
    }

    const size_t num_queries = std::min(search_results.size(), ground_truth.size());
    double total_recall = 0.0;

    for (size_t q = 0; q < num_queries; ++q) {
        const auto& gt_q = ground_truth[q];
        const size_t eval_gt_k = std::min(k, gt_q.size());
        const size_t eval_search_k = std::min(k, search_results[q].size());
        if (eval_gt_k == 0 || eval_search_k == 0) {
            continue;
        }

        std::unordered_set<VectorId> gt_set;
        gt_set.reserve(eval_gt_k);
        for (size_t g = 0; g < eval_gt_k; ++g) {
            gt_set.insert(gt_q[g].id);
        }

        size_t hits = 0;
        for (size_t i = 0; i < eval_search_k; ++i) {
            if (gt_set.erase(search_results[q][i].id) > 0) {
                hits++;
            }
        }

        total_recall += static_cast<double>(hits) / static_cast<double>(k);
    }

    return total_recall / static_cast<double>(num_queries);
}

// ============================================================================
// Synthetic SIFT Dataset Generation
// ============================================================================

SyntheticSiftDatasets generate_synthetic_sift_dataset(const SyntheticSiftConfig& config) {
    if (config.num_base == 0) {
        throw std::invalid_argument("num_base must be strictly positive");
    }
    if (config.num_queries == 0) {
        throw std::invalid_argument("num_queries must be strictly positive");
    }
    if (config.dimension == 0 || config.dimension > MAX_DATASET_DIMENSION) {
        throw std::invalid_argument("dimension must be positive and <= " + std::to_string(MAX_DATASET_DIMENSION));
    }
    if (config.ground_truth_k == 0 || config.ground_truth_k > MAX_DATASET_K) {
        throw std::invalid_argument("ground_truth_k must be positive and <= " + std::to_string(MAX_DATASET_K));
    }

    SyntheticVectorGenerator gen(config.seed);
    SyntheticSiftDatasets datasets;

    // Generate clustered embeddings from a shared cluster distribution
    // Total count = num_base + num_queries ensures base and query vectors share the same cluster centroids
    const size_t total_vectors = config.num_base + config.num_queries;
    auto all_vectors = gen.generate_gaussian_clusters(
        total_vectors,
        config.dimension,
        config.num_clusters,
        0.15f
    );

    datasets.base.count = config.num_base;
    datasets.base.dimension = config.dimension;
    datasets.base.data.resize(config.num_base * config.dimension);
    std::memcpy(
        datasets.base.data.data(),
        all_vectors.data(),
        config.num_base * config.dimension * sizeof(float)
    );

    datasets.queries.count = config.num_queries;
    datasets.queries.dimension = config.dimension;
    datasets.queries.data.resize(config.num_queries * config.dimension);
    std::memcpy(
        datasets.queries.data.data(),
        all_vectors.data() + config.num_base * config.dimension,
        config.num_queries * config.dimension * sizeof(float)
    );

    // Compute exact ground truth with FlatIndex L2 baseline
    FlatIndex flat_index(config.dimension, MetricType::L2, SimdLevel::AVX2);
    std::vector<VectorId> ids(config.num_base);
    std::iota(ids.begin(), ids.end(), 0);
    flat_index.add_batch(ids, datasets.base.data);

    datasets.ground_truth.count = config.num_queries;
    datasets.ground_truth.k = config.ground_truth_k;
    datasets.ground_truth.data.resize(config.num_queries * config.ground_truth_k);

    for (size_t q = 0; q < config.num_queries; ++q) {
        auto results = flat_index.search(datasets.queries[q], config.ground_truth_k);
        for (size_t i = 0; i < config.ground_truth_k; ++i) {
            if (i < results.size()) {
                datasets.ground_truth.data[q * config.ground_truth_k + i] =
                    static_cast<int32_t>(results[i].id);
            } else {
                datasets.ground_truth.data[q * config.ground_truth_k + i] = -1;
            }
        }
    }

    return datasets;
}

SyntheticSiftFiles generate_synthetic_sift_files(
    const std::string& output_dir,
    const SyntheticSiftConfig& config
) {
    std::filesystem::create_directories(output_dir);
    const std::filesystem::path dir(output_dir);

    const SyntheticSiftFiles files{
        .base_file = (dir / "sift_base.fvecs").string(),
        .query_file = (dir / "sift_query.fvecs").string(),
        .groundtruth_file = (dir / "sift_groundtruth.ivecs").string()
    };

    const auto datasets = generate_synthetic_sift_dataset(config);

    save_fvecs(files.base_file, datasets.base.data, datasets.base.dimension);
    save_fvecs(files.query_file, datasets.queries.data, datasets.queries.dimension);
    save_ivecs(files.groundtruth_file, datasets.ground_truth.data, datasets.ground_truth.k);

    return files;
}

} // namespace hnsw
