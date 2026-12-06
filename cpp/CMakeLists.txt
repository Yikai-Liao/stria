# SPDX-License-Identifier: BSD-2-Clause

# Unconditional mandatory Google Highway dependency:
#   1. CMake package config (system / vcpkg / Homebrew / conda)
#   2. pkg-config (libhwy >= 1.2.0)
#   3. FetchContent pinned to 1.2.0
add_library(stria_hwy INTERFACE)

find_package(hwy 1.2.0 CONFIG QUIET)
if(TARGET hwy::hwy)
  target_link_libraries(stria_hwy INTERFACE hwy::hwy)
else()
  find_package(PkgConfig QUIET)
  if(PkgConfig_FOUND)
    pkg_check_modules(HWY QUIET IMPORTED_TARGET libhwy>=1.2.0)
  endif()
  if(TARGET PkgConfig::HWY)
    target_link_libraries(stria_hwy INTERFACE PkgConfig::HWY)
  else()
    include(FetchContent)
    set(HWY_ENABLE_TESTS OFF CACHE BOOL "" FORCE)
    set(HWY_ENABLE_EXAMPLES OFF CACHE BOOL "" FORCE)
    set(HWY_ENABLE_CONTRIB OFF CACHE BOOL "" FORCE)
    set(HWY_ENABLE_INSTALL OFF CACHE BOOL "" FORCE)
    FetchContent_Declare(
      highway
      URL https://github.com/google/highway/archive/refs/tags/1.2.0.tar.gz
      DOWNLOAD_EXTRACT_TIMESTAMP TRUE
    )
    FetchContent_MakeAvailable(highway)
    set_target_properties(hwy PROPERTIES
      INTERFACE_SYSTEM_INCLUDE_DIRECTORIES $<TARGET_PROPERTY:hwy,INTERFACE_INCLUDE_DIRECTORIES>
    )
    target_link_libraries(stria_hwy INTERFACE hwy)
  endif()
endif()

add_library(stria STATIC src/simd_kernels.cpp)
add_library(stria::stria ALIAS stria)

target_compile_features(stria PUBLIC cxx_std_20)
target_include_directories(stria PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
)
target_link_libraries(stria PRIVATE stria_hwy)

function(stria_apply_target_flags target_name)
  target_compile_options(${target_name} PRIVATE
    $<$<CXX_COMPILER_ID:MSVC>:/W4;/utf-8;/permissive->
    $<$<NOT:$<CXX_COMPILER_ID:MSVC>>:-Wall;-Wextra;-Wpedantic;-Wconversion;-Wsign-conversion>
  )
  if(STRIA_WARNINGS_AS_ERRORS)
    target_compile_options(${target_name} PRIVATE
      $<$<CXX_COMPILER_ID:MSVC>:/WX>
      $<$<NOT:$<CXX_COMPILER_ID:MSVC>>:-Werror>
    )
  endif()
  if(STRIA_SANITIZE)
    if(NOT CMAKE_CXX_COMPILER_ID STREQUAL "MSVC")
      target_compile_options(${target_name} PRIVATE
        -fsanitize=address,undefined
        -fno-omit-frame-pointer
      )
      target_link_options(${target_name} PRIVATE
        -fsanitize=address,undefined
      )
    endif()
  endif()
endfunction()

stria_apply_target_flags(stria)

if(STRIA_ENABLE_IPO AND NOT STRIA_SANITIZE AND CMAKE_BUILD_TYPE STREQUAL "Release")
  include(CheckIPOSupported)
  check_ipo_supported(RESULT stria_ipo_supported OUTPUT stria_ipo_error)
  if(stria_ipo_supported)
    set_property(TARGET stria PROPERTY INTERPROCEDURAL_OPTIMIZATION TRUE)
  endif()
endif()

if(BUILD_TESTING)
  add_executable(stria_tests
    tests/test_stria.cpp
  )
  target_link_libraries(stria_tests PRIVATE stria::stria)
  stria_apply_target_flags(stria_tests)
  add_test(NAME stria_tests COMMAND stria_tests)
endif()
