cmake_minimum_required(VERSION 3.20)
project(pos2_reference_compatibility LANGUAGES C CXX)

# Separate interoperability/assembly build, pinned to the production PoS2 version.
if(NOT DEFINED POS2_REFERENCE_DIR)
    include(FetchContent)
    FetchContent_Declare(pos2_reference
        GIT_REPOSITORY https://github.com/Chia-Network/pos2-chip
        GIT_TAG 077c692b51a32cde748e6a8f1ccefe5354c81fa8
        SOURCE_SUBDIR .no-cmakelists-here)
    FetchContent_MakeAvailable(pos2_reference)
    set(POS2_REFERENCE_DIR "${pos2_reference_SOURCE_DIR}")
endif()

get_filename_component(XCHPLOT2_SOURCE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../.." ABSOLUTE)
include_directories("${XCHPLOT2_SOURCE_DIR}/src")

find_package(Git REQUIRED)
find_package(Threads REQUIRED)
include("${XCHPLOT2_SOURCE_DIR}/cmake/GroupPlotter.cmake")
option(XCHPLOT2_BUILD_GROUP_POOL "Build shared compute reference services and tests" OFF)
option(XCHPLOT2_CPU_QUALIFICATION_ONLY "Build only the standalone CPU qualification tool" OFF)
add_subdirectory("${POS2_REFERENCE_DIR}/lib/fse" fse EXCLUDE_FROM_ALL)

# Exercise the same solver correctness fix as the production build.
set(solver_dir "${CMAKE_CURRENT_BINARY_DIR}/pos2-solver/src")
xchplot2_patch_headers("${POS2_REFERENCE_DIR}/src" "${solver_dir}" FULL_TREE
    ARM_PATCH "${XCHPLOT2_SOURCE_DIR}/contrib/pos2-arm-cuda.patch"
    PATCHES "${XCHPLOT2_SOURCE_DIR}/contrib/pos2-inline-aes.patch"
            "${XCHPLOT2_SOURCE_DIR}/contrib/pos2-solver-candidates.patch"
            "${XCHPLOT2_SOURCE_DIR}/contrib/pos2-solver-thread-limit.patch"
            "${XCHPLOT2_SOURCE_DIR}/contrib/pos2-inclusive-range.patch")

function(pos2_reference_checker target source)
    add_executable(${target} ${source} "${POS2_REFERENCE_DIR}/src/pos/sha/sha256.c")
    target_compile_features(${target} PRIVATE cxx_std_20)
    target_include_directories(${target} PRIVATE
        "${solver_dir}" "${POS2_REFERENCE_DIR}/src")
    target_link_libraries(${target} PRIVATE fse Threads::Threads)
    if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64" AND NOT MSVC)
        target_compile_options(${target} PRIVATE -maes -msse4.1 -mssse3 -msse2)
    elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64|arm64|ARM64")
        target_compile_options(${target} PRIVATE -march=armv8-a+crypto)
    endif()
endfunction()

pos2_reference_checker(xchplot2_cpu_qualification cpu_qualification.cpp)
target_sources(xchplot2_cpu_qualification PRIVATE "${XCHPLOT2_SOURCE_DIR}/src/host/NumaTopology.cpp")
if(XCHPLOT2_CPU_QUALIFICATION_ONLY)
    return()
endif()
set_property(TARGET xchplot2_cpu_qualification PROPERTY EXCLUDE_FROM_ALL TRUE)
pos2_reference_checker(pos2_reference_check reference.cpp)

# External-assembly prototype: deliberately use the unmodified upstream reader
# and format headers, without the experimental member-index extension.
if(UNIX)
    add_executable(pos2_reference_stream stream.cpp "${POS2_REFERENCE_DIR}/src/pos/sha/sha256.c")
    target_compile_features(pos2_reference_stream PRIVATE cxx_std_20)
    target_include_directories(pos2_reference_stream PRIVATE "${POS2_REFERENCE_DIR}/src")
    target_link_libraries(pos2_reference_stream PRIVATE fse Threads::Threads)
    if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64" AND NOT MSVC)
        target_compile_options(pos2_reference_stream PRIVATE -maes -msse4.1 -mssse3 -msse2)
    elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64|arm64")
        target_compile_options(pos2_reference_stream PRIVATE -march=armv8-a+crypto)
    endif()

    # Same-file construction uses the ordinary upstream v2 codec and reader.
    pos2_grow_prepare("${POS2_REFERENCE_DIR}" grow_include)
    add_executable(xchplot2_grow "${XCHPLOT2_SOURCE_DIR}/src/host/GroupPlotter.cpp" "${XCHPLOT2_SOURCE_DIR}/src/host/NumaTopology.cpp"
        "${XCHPLOT2_SOURCE_DIR}/tools/xchplot2/group_options.cpp" "${XCHPLOT2_SOURCE_DIR}/tools/xchplot2/group_reference.cpp" "${POS2_REFERENCE_DIR}/src/pos/sha/sha256.c")
    target_compile_features(xchplot2_grow PRIVATE cxx_std_20)
    target_include_directories(xchplot2_grow PRIVATE
        "${grow_include}" "${POS2_REFERENCE_DIR}/src"
        "${POS2_REFERENCE_DIR}/src/plot")
    target_link_libraries(xchplot2_grow PRIVATE fse Threads::Threads)
    if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64" AND NOT MSVC)
        target_compile_options(xchplot2_grow PRIVATE -maes -msse4.1 -mssse3 -msse2)
    elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64|arm64")
        target_compile_options(xchplot2_grow PRIVATE -march=armv8-a+crypto)
    endif()

    include("${XCHPLOT2_SOURCE_DIR}/cmake/GroupTests.cmake")
    pos2_group_tests("${POS2_REFERENCE_DIR}" "${grow_include}")
endif()

# Network workers are optional; ordinary reference builds need no TLS library.
if(XCHPLOT2_BUILD_GROUP_POOL)
    include("${XCHPLOT2_SOURCE_DIR}/cmake/ComputePool.cmake")
    pos2_pool_targets("${POS2_REFERENCE_DIR}" "${grow_include}")
    target_compile_definitions(xchplot2_grow PRIVATE GROW_POOL_NETWORK=1)
    target_sources(xchplot2_grow PRIVATE "${XCHPLOT2_SOURCE_DIR}/src/host/ComputeSession.cpp")
    target_link_libraries(xchplot2_grow PRIVATE xchplot2_compute_worker_host)
    # The controller and worker both include the same header-defined plot
    # codecs and checkpoint functions, as in the production executable.
    target_link_options(xchplot2_grow PRIVATE "LINKER:--allow-multiple-definition")
endif()

# Reuse the production Rust shim; no draft chia-rs dependency is introduced.
set(keygen_dir "${CMAKE_CURRENT_SOURCE_DIR}/../../keygen-rs")
set(keygen_target "${CMAKE_CURRENT_BINARY_DIR}/keygen-rs-target")
set(keygen_lib "${keygen_target}/release/${CMAKE_STATIC_LIBRARY_PREFIX}pos2_keygen${CMAKE_STATIC_LIBRARY_SUFFIX}")
find_program(CARGO_EXECUTABLE cargo HINTS "$ENV{HOME}/.cargo/bin" REQUIRED)
set(keygen_options)
set(keygen_deps)
if(XCHPLOT2_BUILD_GROUP_POOL)
    # The network-enabled controller uses the same hired member handoff
    # as fill. Keep the ordinary offline reference free of market code.
    list(APPEND keygen_options --features market)
    file(GLOB_RECURSE keygen_deps CONFIGURE_DEPENDS "${XCHPLOT2_SOURCE_DIR}/tools/market/*")
    list(APPEND keygen_deps "${keygen_dir}/src/desktop.rs")
endif()
add_custom_command(OUTPUT "${keygen_lib}"
    COMMAND "${CMAKE_COMMAND}" -E env "CARGO_TARGET_DIR=${keygen_target}"
        "${CARGO_EXECUTABLE}" build --release --locked ${keygen_options} --manifest-path "${keygen_dir}/Cargo.toml"
    DEPENDS "${keygen_dir}/src/lib.rs" "${keygen_dir}/src/plot_identity.rs" "${keygen_dir}/Cargo.toml" "${keygen_dir}/Cargo.lock"
        ${keygen_deps}
    VERBATIM)
add_custom_target(xchplot2_keygen_build DEPENDS "${keygen_lib}")
if(TARGET xchplot2_grow)
    foreach(target xchplot2_grow ${pos2_group_hash_tests})
        add_dependencies(${target} xchplot2_keygen_build)
        target_include_directories(${target} PRIVATE "${keygen_dir}/include")
        target_link_libraries(${target} PRIVATE "${keygen_lib}" ${CMAKE_DL_LIBS} m)
    endforeach()
endif()
foreach(target xchplot2_compute_worker_host xchplot2_compute_pool_owner_test xchplot2_compute_worker_test
               xchplot2_compute_worker_client_test compute_compatibility_test)
    if(TARGET ${target})
        add_dependencies(${target} xchplot2_keygen_build)
        target_link_libraries(${target} PRIVATE "${keygen_lib}" ${CMAKE_DL_LIBS} m)
    endif()
endforeach()
add_executable(pos2_reference_group group.cpp "${POS2_REFERENCE_DIR}/src/pos/sha/sha256.c")
# Only the grouped-job tool reads the experimental persisted member-index range.
# Keep pos2_reference_check on the unmodified upstream file format.
set(group_patch "${CMAKE_CURRENT_SOURCE_DIR}/plot-index-base.patch")
xchplot2_patch_headers("${POS2_REFERENCE_DIR}/src" "${CMAKE_CURRENT_BINARY_DIR}/pos2-group"
    HEADERS plot/PlotFile.hpp plot/ChunkCompression.hpp plot/PlotData.hpp plot/PlotIO.hpp prove/Prover.hpp
    PATCHES "${group_patch}" "${XCHPLOT2_SOURCE_DIR}/contrib/pos2-inclusive-range.patch")
# Record consumed source content as well as HEAD, including local edits and
# source archives without Git metadata. A resume must use the same reference.
file(GLOB_RECURSE upstream_identity_sources CONFIGURE_DEPENDS
    "${POS2_REFERENCE_DIR}/src/*.hpp" "${POS2_REFERENCE_DIR}/src/pos/sha/*.c"
    "${POS2_REFERENCE_DIR}/src/*.h" "${POS2_REFERENCE_DIR}/lib/fse/*.c"
    "${POS2_REFERENCE_DIR}/lib/fse/*.h")
set(upstream_identity_text "")
foreach(source IN LISTS upstream_identity_sources)
    file(SHA256 "${source}" source_hash)
    file(RELATIVE_PATH source_name "${POS2_REFERENCE_DIR}" "${source}")
    string(APPEND upstream_identity_text "${source_name}:${source_hash}\n")
endforeach()
foreach(solver_patch_name pos2-inline-aes.patch pos2-solver-candidates.patch pos2-solver-thread-limit.patch pos2-inclusive-range.patch)
    file(SHA256 "${CMAKE_CURRENT_SOURCE_DIR}/../${solver_patch_name}" solver_patch_hash)
    string(APPEND upstream_identity_text "${solver_patch_name}:${solver_patch_hash}\n")
endforeach()
file(SHA256 "${group_patch}" group_patch_hash)
string(APPEND upstream_identity_text "plot-index-base.patch:${group_patch_hash}\n")
string(SHA256 upstream_content_id "${upstream_identity_text}")
if(TARGET pos2_reference_stream)
    set(stream_identity "${upstream_identity_text}")
    foreach(source "${CMAKE_CURRENT_SOURCE_DIR}/stream.cpp"
                   "${XCHPLOT2_SOURCE_DIR}/src/host/GroupCheckpoint.hpp"
                   "${XCHPLOT2_SOURCE_DIR}/src/host/GroupConstructionIdentity.hpp"
                   "${XCHPLOT2_SOURCE_DIR}/src/host/GroupFile.hpp"
                   "${XCHPLOT2_SOURCE_DIR}/src/host/HostMemory.hpp"
                   "${XCHPLOT2_SOURCE_DIR}/src/host/HostCgroup.hpp"
                   "${XCHPLOT2_SOURCE_DIR}/src/host/PlotParameters.hpp"
                   "${XCHPLOT2_SOURCE_DIR}/src/host/GroupFormat.hpp")
        file(SHA256 "${source}" source_hash)
        file(RELATIVE_PATH source_name "${XCHPLOT2_SOURCE_DIR}" "${source}")
        string(APPEND stream_identity "${source_name}:${source_hash}\n")
        set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${source}")
    endforeach()
    string(SHA256 stream_identity "${stream_identity}")
    target_compile_definitions(pos2_reference_stream PRIVATE "STREAM_IDENTITY=\"${stream_identity}\"")
endif()
if(TARGET xchplot2_grow)
    pos2_grow_identity(xchplot2_grow "${POS2_REFERENCE_DIR}")
endif()
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${upstream_identity_sources})
set(upstream_git_result 1)
if(EXISTS "${POS2_REFERENCE_DIR}/.git")
    execute_process(COMMAND "${GIT_EXECUTABLE}" -C "${POS2_REFERENCE_DIR}" rev-parse HEAD
        RESULT_VARIABLE upstream_git_result OUTPUT_VARIABLE upstream_revision
        OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
endif()
set(upstream_identity "source-sha256:${upstream_content_id}")
if(upstream_git_result EQUAL 0)
    set(upstream_identity "${upstream_revision}+${upstream_identity}")
endif()
target_compile_definitions(pos2_reference_group PRIVATE "POS2_REFERENCE_IDENTITY=\"${upstream_identity}\"")
add_dependencies(pos2_reference_group xchplot2_keygen_build)
target_compile_features(pos2_reference_group PRIVATE cxx_std_20)
target_include_directories(pos2_reference_group PRIVATE
    "${CMAKE_CURRENT_BINARY_DIR}/pos2-group" "${solver_dir}"
    "${POS2_REFERENCE_DIR}/src" "${keygen_dir}/include")
target_link_libraries(pos2_reference_group PRIVATE "${keygen_lib}" fse Threads::Threads ${CMAKE_DL_LIBS})
if(WIN32)
    target_link_libraries(pos2_reference_group PRIVATE ws2_32 userenv bcrypt ntdll advapi32 dbghelp synchronization)
elseif(UNIX)
    target_link_libraries(pos2_reference_group PRIVATE m)
endif()
if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64" AND NOT MSVC)
    target_compile_options(pos2_reference_group PRIVATE -maes -msse4.1 -mssse3 -msse2)
elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64|arm64")
    target_compile_options(pos2_reference_group PRIVATE -march=armv8-a+crypto)
endif()

include("${XCHPLOT2_SOURCE_DIR}/cmake/RegisterTests.cmake")
