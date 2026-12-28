cmake_minimum_required(VERSION 3.22)
project(xchplot2_android LANGUAGES C CXX)

if(NOT ANDROID OR NOT ANDROID_ABI MATCHES "^(arm64-v8a|x86_64)$")
    message(FATAL_ERROR "Use the Android NDK toolchain with arm64-v8a or x86_64")
endif()
find_package(Git REQUIRED)
get_filename_component(repo "${CMAKE_CURRENT_SOURCE_DIR}/../.." ABSOLUTE)
include("${repo}/cmake/ComputePool.cmake")

# Same PoS2 headers, worker patches, transport and compatibility IDs as the CLI.
if(NOT DEFINED POS2_REFERENCE_DIR)
    include(FetchContent)
    FetchContent_Declare(pos2_reference
        GIT_REPOSITORY https://github.com/Chia-Network/pos2-chip
        GIT_TAG 077c692b51a32cde748e6a8f1ccefe5354c81fa8
        SOURCE_SUBDIR .no-cmakelists-here)
    FetchContent_MakeAvailable(pos2_reference)
    set(POS2_REFERENCE_DIR "${pos2_reference_SOURCE_DIR}")
endif()
add_subdirectory("${POS2_REFERENCE_DIR}/lib/fse" fse EXCLUDE_FROM_ALL)
configure_file("${POS2_REFERENCE_DIR}/LICENSE" PoS2.txt COPYONLY)
configure_file("${POS2_REFERENCE_DIR}/lib/fse/LICENSE" FSE.txt COPYONLY)
# Match the binary notices in cmake/Packaging.cmake.
file(READ "${POS2_REFERENCE_DIR}/src/pos/aes/soft_aes.hpp" _aes_source)
string(REGEX MATCH "^/\\*([^*]|\\*+[^*/])*\\*/" _aes_license "${_aes_source}")
if(NOT _aes_license)
    message(FATAL_ERROR "Could not extract the pos2-chip AES license")
endif()
file(WRITE "${CMAKE_BINARY_DIR}/aes.txt" "${_aes_license}\n")
list(APPEND CMAKE_FIND_ROOT_PATH "${OPENSSL_ROOT_DIR}")
set(OPENSSL_USE_STATIC_LIBS TRUE)
# Keep host OpenSSL add-ons out of the NDK link.
set(ENV{PKG_CONFIG_LIBDIR} "${OPENSSL_ROOT_DIR}/lib/pkgconfig")
set(ENV{PKG_CONFIG_PATH} "")
pos2_pool_targets("${POS2_REFERENCE_DIR}" "")
configure_file("${XCHPLOT2_MDNS_DIR}/LICENSE" mdns.txt COPYONLY)
# The NDK r29 libc++ headers still gate C++20 syncstream on this switch.
target_compile_options(xchplot2_compute_worker_host PRIVATE "$<$<COMPILE_LANGUAGE:CXX>:-fexperimental-library>")
add_library(switchboard SHARED native/worker.cpp)
target_compile_features(switchboard PRIVATE cxx_std_20)
target_link_libraries(switchboard PRIVATE xchplot2_compute_worker_host "${KEYGEN_LIBRARY}" log)
target_link_options(switchboard PRIVATE "LINKER:--exclude-libs,ALL" "LINKER:-z,max-page-size=16384")
