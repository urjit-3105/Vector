cmake_minimum_required(VERSION 3.20)
project(hnsw_vector_engine VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Optimization and warning flags
if (MSVC)
    add_compile_options(
        /O2
        /W4
        /permissive-
    )
elseif (CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    add_compile_options(
        -O3
        -Wall
        -Wextra
        -Wpedantic
        -Wconversion
        -Wshadow
        $<$<CXX_COMPILER_ID:GNU>:-Wno-psabi>
    )
endif()

# Core static library
add_library(hnsw_core STATIC
    src/distance_scalar.cpp
    src/distance_avx2.cpp
    src/distance_avx512.cpp
    src/distance_dispatch.cpp
    src/flat_index.cpp
    src/hnsw_index.cpp
    src/dataset_loader.cpp
    src/quantization.cpp
    src/flat_index_sq8.cpp
    src/hnsw_index_sq8.cpp
    src/serialization.cpp
)

find_package(Threads REQUIRED)
target_include_directories(hnsw_core PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)
target_link_libraries(hnsw_core PUBLIC Threads::Threads)

# Shared C-ABI library for Python / Rust / Go FFI bindings
add_library(hnsw SHARED
    src/c_api.cpp
)
target_link_libraries(hnsw PRIVATE hnsw_core)
target_include_directories(hnsw PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)
target_compile_definitions(hnsw PRIVATE HNSW_EXPORTS INTERFACE HNSW_SHARED)
if (CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    if (MINGW)
        target_link_options(hnsw PRIVATE -static-libgcc -static-libstdc++ -Wl,-Bstatic,--whole-archive -lwinpthread -Wl,--no-whole-archive,-Bdynamic)
    elseif (NOT WIN32)
        target_link_options(hnsw PRIVATE -pthread)
    endif()
endif()

# Target-specific SIMD instruction sets
if (CMAKE_SYSTEM_PROCESSOR MATCHES "AMD64|x86_64|i[3-6]86|x86")
    if (MSVC)
        set_source_files_properties(src/distance_avx2.cpp PROPERTIES
            COMPILE_OPTIONS "/arch:AVX2"
        )
        set_source_files_properties(src/quantization.cpp PROPERTIES
            COMPILE_OPTIONS "/arch:AVX2"
        )
        set_source_files_properties(src/distance_avx512.cpp PROPERTIES
            COMPILE_OPTIONS "/arch:AVX512"
        )
    elseif (CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
        set_source_files_properties(src/distance_avx2.cpp PROPERTIES
            COMPILE_OPTIONS "-mavx2;-mfma"
        )
        set_source_files_properties(src/quantization.cpp PROPERTIES
            COMPILE_OPTIONS "-mavx2;-mfma"
        )
        set_source_files_properties(src/distance_avx512.cpp PROPERTIES
            COMPILE_OPTIONS "-mavx512f;-mavx512dq;-mavx512bw;-mavx512vl"
        )
    endif()
endif()

# Testing
enable_testing()

add_executable(test_distance
    tests/test_distance.cpp
)
target_link_libraries(test_distance PRIVATE hnsw_core)
target_include_directories(test_distance PRIVATE tests)
add_test(NAME test_distance COMMAND test_distance)

add_executable(test_flat_index
    tests/test_flat_index.cpp
)
target_link_libraries(test_flat_index PRIVATE hnsw_core)
target_include_directories(test_flat_index PRIVATE tests)
add_test(NAME test_flat_index COMMAND test_flat_index)

add_executable(test_synthetic
    tests/test_synthetic.cpp
)
target_link_libraries(test_synthetic PRIVATE hnsw_core)
target_include_directories(test_synthetic PRIVATE tests)
add_test(NAME test_synthetic COMMAND test_synthetic)

add_executable(test_hnsw_index
    tests/test_hnsw_index.cpp
)
target_link_libraries(test_hnsw_index PRIVATE hnsw_core)
target_include_directories(test_hnsw_index PRIVATE tests)
add_test(NAME test_hnsw_index COMMAND test_hnsw_index)

add_executable(test_dataset_loader
    tests/test_dataset_loader.cpp
)
target_link_libraries(test_dataset_loader PRIVATE hnsw_core)
target_include_directories(test_dataset_loader PRIVATE tests)
add_test(NAME test_dataset_loader COMMAND test_dataset_loader)

add_executable(test_quantization
    tests/test_quantization.cpp
)
target_link_libraries(test_quantization PRIVATE hnsw_core)
target_include_directories(test_quantization PRIVATE tests)
add_test(NAME test_quantization COMMAND test_quantization)

add_executable(test_serialization
    tests/test_serialization.cpp
)
target_link_libraries(test_serialization PRIVATE hnsw_core)
target_include_directories(test_serialization PRIVATE tests)
add_test(NAME test_serialization COMMAND test_serialization)

add_executable(test_c_api
    tests/test_c_api.cpp
)
target_link_libraries(test_c_api PRIVATE hnsw)
target_include_directories(test_c_api PRIVATE tests)
add_test(NAME test_c_api COMMAND test_c_api)

# Benchmarks
add_executable(bench_distance
    benchmarks/bench_distance.cpp
)
target_link_libraries(bench_distance PRIVATE hnsw_core)

add_executable(bench_flat_index
    benchmarks/bench_flat_index.cpp
)
target_link_libraries(bench_flat_index PRIVATE hnsw_core)

add_executable(bench_hnsw_index
    benchmarks/bench_hnsw_index.cpp
)
target_link_libraries(bench_hnsw_index PRIVATE hnsw_core)

add_executable(bench_sift
    benchmarks/bench_sift.cpp
)
target_link_libraries(bench_sift PRIVATE hnsw_core)

add_executable(bench_quantization
    benchmarks/bench_quantization.cpp
)
target_link_libraries(bench_quantization PRIVATE hnsw_core)

add_executable(bench_serialization
    benchmarks/bench_serialization.cpp
)
target_link_libraries(bench_serialization PRIVATE hnsw_core)

# Interactive CLI Demo
add_executable(demo
    examples/demo.cpp
)
target_link_libraries(demo PRIVATE hnsw)
target_include_directories(demo PRIVATE include)


# Optional head-to-head benchmark against hnswlib (header-only). Enabled only if the sources have
# been cloned to data/hnswlib (gitignored): git clone --depth 1 https://github.com/nmslib/hnswlib data/hnswlib
if (EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/data/hnswlib/hnswlib/hnswlib.h AND CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    add_executable(bench_vs_hnswlib benchmarks/bench_vs_hnswlib.cpp)
    target_include_directories(bench_vs_hnswlib PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/data/hnswlib)
    target_compile_options(bench_vs_hnswlib PRIVATE -march=native)  # let hnswlib use the CPU's best SIMD
    target_link_libraries(bench_vs_hnswlib PRIVATE hnsw_core)
endif()
