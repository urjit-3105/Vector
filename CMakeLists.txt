cmake_minimum_required(VERSION 3.20)
project(hnsw_vector_engine VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Optimization and warning flags
if (CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    add_compile_options(
        -O3
        -Wall
        -Wextra
        -Wpedantic
        -Wconversion
        -Wshadow
        -Wno-psabi
    )
endif()

# Core static library
add_library(hnsw_core STATIC
    src/distance_scalar.cpp
    src/distance_avx2.cpp
    src/distance_avx512.cpp
    src/distance_dispatch.cpp
    src/flat_index.cpp
)

target_include_directories(hnsw_core PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)

# Target-specific SIMD instruction sets
if (CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    set_source_files_properties(src/distance_avx2.cpp PROPERTIES
        COMPILE_OPTIONS "-mavx2;-mfma"
    )
    set_source_files_properties(src/distance_avx512.cpp PROPERTIES
        COMPILE_OPTIONS "-mavx512f;-mavx512dq;-mavx512bw;-mavx512vl"
    )
endif()

# Testing
enable_testing()

add_executable(test_distance
    tests/test_distance.cpp
)
target_link_libraries(test_distance PRIVATE hnsw_core)
target_include_directories(test_distance PRIVATE tests)
if (CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(test_distance PRIVATE -mavx2 -mfma -mavx512f -mavx512dq -mavx512bw -mavx512vl)
endif()
add_test(NAME test_distance COMMAND test_distance)

add_executable(test_flat_index
    tests/test_flat_index.cpp
)
target_link_libraries(test_flat_index PRIVATE hnsw_core)
target_include_directories(test_flat_index PRIVATE tests)
if (CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(test_flat_index PRIVATE -mavx2 -mfma -mavx512f -mavx512dq -mavx512bw -mavx512vl)
endif()
add_test(NAME test_flat_index COMMAND test_flat_index)

add_executable(test_synthetic
    tests/test_synthetic.cpp
)
target_link_libraries(test_synthetic PRIVATE hnsw_core)
target_include_directories(test_synthetic PRIVATE tests)
add_test(NAME test_synthetic COMMAND test_synthetic)

# Benchmarks
add_executable(bench_distance
    benchmarks/bench_distance.cpp
)
target_link_libraries(bench_distance PRIVATE hnsw_core)
if (CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(bench_distance PRIVATE -mavx2 -mfma -mavx512f -mavx512dq -mavx512bw -mavx512vl)
endif()

add_executable(bench_flat_index
    benchmarks/bench_flat_index.cpp
)
target_link_libraries(bench_flat_index PRIVATE hnsw_core)
if (CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(bench_flat_index PRIVATE -mavx2 -mfma -mavx512f -mavx512dq -mavx512bw -mavx512vl)
endif()
