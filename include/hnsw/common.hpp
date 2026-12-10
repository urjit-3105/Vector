#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <new>
#include <limits>
#include <span>
#include <stdexcept>
#include <compare>

#if defined(_WIN32) || defined(_WIN64)
#include <malloc.h>
#include <vector>
#include <algorithm>
#endif

namespace hnsw {

using VectorId = uint64_t;
using Distance = float;
using VectorView = std::span<const float>;
using MutableVectorView = std::span<float>;

enum class MetricType : uint8_t {
    L2 = 0,
    Cosine = 1,
    DotProduct = 2
};

enum class SimdLevel : uint8_t {
    Auto = 0,
    Scalar = 1,
    AVX2 = 2,
    AVX512 = 3
};

struct SearchResult {
    VectorId id{0};
    Distance distance{0.0f};

    // Primary sort key is distance (nearest neighbor first).
    // Secondary sort key is id for deterministic tie-breaking.
    constexpr std::partial_ordering operator<=>(const SearchResult& other) const noexcept {
        if (auto cmp = distance <=> other.distance; cmp != 0) {
            return cmp;
        }
        if (id < other.id) return std::partial_ordering::less;
        if (id > other.id) return std::partial_ordering::greater;
        return std::partial_ordering::equivalent;
    }

    constexpr bool operator==(const SearchResult& other) const noexcept {
        return distance == other.distance && id == other.id;
    }
};

// 64-byte alignment corresponds to the x86 L1 cache-line size and AVX-512 register width (512 bits = 64 bytes).
inline bool is_aligned(const void* ptr, size_t alignment = 64) noexcept {
    return (reinterpret_cast<uintptr_t>(ptr) % alignment) == 0;
}

// Pads vector dimension to a multiple of 16 floats (64 bytes) to guarantee aligned SIMD vector loads.
constexpr size_t compute_padded_dimension(size_t dim) noexcept {
    return (dim + 15) & ~size_t(15);
}

template <typename T, size_t Alignment = 64>
class AlignedAllocator {
    static_assert((Alignment & (Alignment - 1)) == 0, "Alignment must be a power of two");
    static_assert(Alignment >= sizeof(void*), "Alignment must be at least pointer size");

public:
    using value_type = T;
    using size_type = size_t;
    using difference_type = ptrdiff_t;
    using is_always_equal = std::true_type;

    constexpr AlignedAllocator() noexcept = default;
    constexpr AlignedAllocator(const AlignedAllocator&) noexcept = default;
    template <typename U>
    constexpr AlignedAllocator(const AlignedAllocator<U, Alignment>&) noexcept {}

    [[nodiscard]] T* allocate(size_t n) {
        if (n == 0) {
            return nullptr;
        }
        if (n > std::numeric_limits<size_t>::max() / sizeof(T)) {
            throw std::bad_array_new_length();
        }
        const size_t bytes = n * sizeof(T);
        void* ptr = nullptr;
#if defined(_WIN32) || defined(_WIN64)
        ptr = _aligned_malloc(bytes, Alignment);
#else
        if (posix_memalign(&ptr, Alignment, bytes) != 0) {
            ptr = nullptr;
        }
#endif
        if (!ptr) {
            throw std::bad_alloc();
        }
        return static_cast<T*>(ptr);
    }

    void deallocate(T* p, [[maybe_unused]] size_t n) noexcept {
        if (!p) {
            return;
        }
#if defined(_WIN32) || defined(_WIN64)
        _aligned_free(p);
#else
        std::free(p);
#endif
    }

    template <typename U>
    struct rebind {
        using other = AlignedAllocator<U, Alignment>;
    };

    bool operator==(const AlignedAllocator&) const noexcept { return true; }
    bool operator!=(const AlignedAllocator&) const noexcept { return false; }
};

// Reusable per-thread "visited" set for graph search. Uses an epoch stamp so that
// starting a new search is O(1) instead of allocating and zeroing one bit per node.
class VisitedList {
public:
    void reset(size_t n) {
        if (marks_.size() < n) {
            marks_.resize(std::max(n, marks_.size() * 2), uint16_t{0});
        }
        if (++epoch_ == 0) {
            std::fill(marks_.begin(), marks_.end(), uint16_t{0});
            epoch_ = 1;
        }
    }
    [[nodiscard]] bool test(size_t i) const noexcept { return marks_[i] == epoch_; }
    void set(size_t i) noexcept { marks_[i] = epoch_; }

private:
    std::vector<uint16_t> marks_;
    uint16_t epoch_{0};
};

inline VisitedList& thread_visited_list() {
    thread_local VisitedList list;
    return list;
}

} // namespace hnsw
