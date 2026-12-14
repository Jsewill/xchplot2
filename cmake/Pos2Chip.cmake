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

# Header-only pos2-chip include surface
# Keep the upstream checkout intact. Its solver treats a statistical candidate
# estimate as a hard cap; apply the growing-buffer fix to a build-local copy.
set(_pos2_solver_dir "${CMAKE_CURRENT_BINARY_DIR}/pos2-solver")
find_package(Git REQUIRED)
include(cmake/PatchedHeaders.cmake)
