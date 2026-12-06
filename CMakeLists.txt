# SPDX-License-Identifier: BSD-2-Clause
cmake_minimum_required(VERSION 3.22)
project(vectab VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

option(BUILD_TESTING "Build unit and differential fuzz tests" ON)
option(BUILD_BENCHMARKS "Build peer benchmark worker" ON)
option(VECTAB_WARNINGS_AS_ERRORS "Treat compiler warnings as errors on vectab targets" OFF)
option(VECTAB_SANITIZE "Enable AddressSanitizer and UndefinedBehaviorSanitizer" OFF)
option(VECTAB_ENABLE_IPO "Enable interprocedural optimization (LTO) in Release builds" ON)

if(BUILD_TESTING)
  enable_testing()
endif()

add_subdirectory(cpp)

if(BUILD_BENCHMARKS)
  include(FetchContent)

  FetchContent_Declare(
    unordered_dense
    GIT_REPOSITORY https://github.com/martinus/unordered_dense.git
    GIT_TAG v4.5.0
    GIT_SHALLOW TRUE
    SOURCE_SUBDIR include
  )
  FetchContent_Declare(
    parallel_hashmap
    GIT_REPOSITORY https://github.com/greg7mdp/parallel-hashmap.git
    GIT_TAG v2.0.0
    GIT_SHALLOW TRUE
    SOURCE_SUBDIR parallel_hashmap
  )
  FetchContent_Declare(
    emhash
    URL https://github.com/ktprime/emhash/archive/63f41785565d4def6cbb0c756a7f96d5a6addea9.tar.gz
    DOWNLOAD_EXTRACT_TIMESTAMP TRUE
    SOURCE_SUBDIR include
  )

  FetchContent_MakeAvailable(unordered_dense parallel_hashmap emhash)

  add_executable(vectab_bench_worker bench/cpp/worker.cpp)
  target_link_libraries(vectab_bench_worker PRIVATE vectab::vectab)
  target_include_directories(vectab_bench_worker SYSTEM PRIVATE
    "${unordered_dense_SOURCE_DIR}/include"
    "${parallel_hashmap_SOURCE_DIR}"
    "${emhash_SOURCE_DIR}/include"
  )
  target_compile_options(vectab_bench_worker PRIVATE
    $<$<CXX_COMPILER_ID:MSVC>:/W4;/utf-8;/permissive->
    $<$<NOT:$<CXX_COMPILER_ID:MSVC>>:-Wall;-Wextra;-Wpedantic>
  )

  if(VECTAB_ENABLE_IPO AND NOT VECTAB_SANITIZE AND CMAKE_BUILD_TYPE STREQUAL "Release")
    include(CheckIPOSupported)
    check_ipo_supported(RESULT vectab_bench_ipo_supported OUTPUT vectab_bench_ipo_error)
    if(vectab_bench_ipo_supported)
      set_property(TARGET vectab_bench_worker PROPERTY INTERPROCEDURAL_OPTIMIZATION TRUE)
    endif()
  endif()
endif()
