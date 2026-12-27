if(NOT DEFINED POS2_CHIP_DIR)
    include(FetchContent)
    FetchContent_Declare(
        pos2_chip
        GIT_REPOSITORY https://github.com/Chia-Network/pos2-chip
        GIT_TAG        ${POS2_CHIP_GIT_TAG}
        SOURCE_SUBDIR  ".no-cmakelists-here"   # suppress auto add_subdirectory
    )
    FetchContent_MakeAvailable(pos2_chip)
    set(POS2_CHIP_DIR "${pos2_chip_SOURCE_DIR}")
endif()

if(NOT EXISTS "${POS2_CHIP_DIR}/src/pos/aes/AesHash.hpp")
    message(FATAL_ERROR
        "pos2-chip not found at ${POS2_CHIP_DIR}. "
        "Either remove -DPOS2_CHIP_DIR to let CMake fetch it automatically, "
        "or pass -DPOS2_CHIP_DIR=/abs/path/to/pos2-chip.")
endif()
message(STATUS "pos2-chip: ${POS2_CHIP_DIR}")

# pos2-chip vendors FSE under lib/fse with its own CMakeLists.txt.
# Bring it in so we can link against the same static lib pos2-chip uses.
add_subdirectory("${POS2_CHIP_DIR}/lib/fse" "${CMAKE_BINARY_DIR}/fse" EXCLUDE_FROM_ALL)
if(CMAKE_C_COMPILER_ID STREQUAL "MSVC")
    # Upstream's MSVC list has argumentless /wd, /we, and /D options.
    # CMake already supplies the optimization and debug flags per configuration.
    set_property(TARGET fse PROPERTY COMPILE_OPTIONS /W4)
endif()

# The Rust dependency on chia-protocol also links the upstream C++ API.
# Keep relative includes inside the patched tree. MSVC can emit out-of-line
# copies even for inline functions, so the header helpers need internal
# linkage to coexist with the external definitions in the Rust archive.
set(_pos2_solver_dir "${CMAKE_CURRENT_BINARY_DIR}/pos2-solver/src")
find_package(Git REQUIRED)
include(cmake/PatchedHeaders.cmake)
xchplot2_patch_headers("${POS2_CHIP_DIR}/src" "${_pos2_solver_dir}" FULL_TREE
    ARM_PATCH "${CMAKE_CURRENT_SOURCE_DIR}/contrib/pos2-arm-cuda.patch"
    PATCHES "${CMAKE_CURRENT_SOURCE_DIR}/contrib/pos2-inline-aes.patch"
            "${CMAKE_CURRENT_SOURCE_DIR}/contrib/pos2-solver-candidates.patch"
            "${CMAKE_CURRENT_SOURCE_DIR}/contrib/pos2-solver-thread-limit.patch"
            "${CMAKE_CURRENT_SOURCE_DIR}/contrib/pos2-sparse-index.patch"
            "${CMAKE_CURRENT_SOURCE_DIR}/contrib/pos2-inclusive-range.patch")
