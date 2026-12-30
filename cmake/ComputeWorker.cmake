# Reference producer fanout is scoped per task, and inherited by its children.
# The upstream checkout and single-member batch producer keep their behavior.
include_guard(GLOBAL)
include("${CMAKE_CURRENT_LIST_DIR}/PatchedHeaders.cmake")
function(pos2_worker_prepare upstream_dir output_include)
    # Keep the full source tree distinct from the former partial overlay so
    # incremental builds also recompile objects that used upstream headers.
    set(worker_dir "${CMAKE_CURRENT_BINARY_DIR}/pos2-worker/src")
    # Grouped generation, workers and parity targets share this overlay. Build
    # it once per configure so the ARM platform patch is not applied twice.
    get_property(prepared_from DIRECTORY PROPERTY XCHPLOT2_WORKER_UPSTREAM)
    if(prepared_from)
        if(NOT prepared_from STREQUAL upstream_dir)
            message(FATAL_ERROR "Reference producers in one build must use the same upstream source")
        endif()
        set(${output_include} "${worker_dir}" PARENT_SCOPE)
        return()
    endif()
    get_filename_component(repo_dir "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/.." ABSOLUTE)
    # The market's chia-protocol dependency also links the upstream C++ API.
    # Relative includes must see the inline definitions throughout the tree.
    xchplot2_patch_headers("${upstream_dir}/src" "${worker_dir}" FULL_TREE
        ARM_PATCH "${repo_dir}/contrib/pos2-arm-cuda.patch"
        PATCHES "${repo_dir}/contrib/pos2-inline-aes.patch"
                "${repo_dir}/contrib/pos2-plotter-output-move.patch" "${repo_dir}/contrib/pos2-worker-thread-limit.patch"
                "${repo_dir}/contrib/pos2-sparse-index.patch"
                "${repo_dir}/contrib/pos2-inclusive-range.patch")
    configure_file("${repo_dir}/src/host/ComputeThreads.hpp"
        "${worker_dir}/common/grow-worker-threads.hpp" COPYONLY)
    set_property(DIRECTORY PROPERTY XCHPLOT2_WORKER_UPSTREAM "${upstream_dir}")
    set(${output_include} "${worker_dir}" PARENT_SCOPE)
endfunction()

# The wire contract is independent of the implementation. Include the
# selected kernels and build settings in producer diagnostics.
function(pos2_producer_sources repo_dir output)
    set(roots "${repo_dir}/src")
    if(XCHPLOT2_BACKEND STREQUAL "cuda")
        list(APPEND roots "${repo_dir}/backends/cuda/src")
    endif()
    set(files)
    foreach(root IN LISTS roots)
        file(GLOB_RECURSE sources CONFIGURE_DEPENDS
            "${root}/*.hpp" "${root}/*.h" "${root}/*.cuh" "${root}/*.inl"
            "${root}/*.cpp" "${root}/*.cu" "${root}/*.c" "${root}/*.mm")
        list(APPEND files ${sources})
    endforeach()
    if(XCHPLOT2_BACKEND STREQUAL "cuda")
        list(APPEND files "${repo_dir}/backends/cuda/Build.cmake")
    endif()
    list(APPEND files "${repo_dir}/cmake/Pos2CpuInstructions.cmake"
        "${repo_dir}/cmake/TargetSelection.cmake" "${repo_dir}/cmake/CudaArchitectures.cmake"
        "${repo_dir}/cmake/CudaHostCompiler.cmake")
    set(${output} "${files}" PARENT_SCOPE)
endfunction()

# Source content identifies the producer for diagnostics only. Scheduling uses
# the explicit task/generation/codec/representation contracts in
# ComputeCompatibility.cpp, independently of backend, tier and source build.
function(pos2_worker_identity target upstream_dir)
    get_filename_component(repo_dir "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/.." ABSOLUTE)
    file(GLOB_RECURSE upstream_sources CONFIGURE_DEPENDS
        "${upstream_dir}/src/*.hpp" "${upstream_dir}/src/*.h"
        "${upstream_dir}/src/*.cpp" "${upstream_dir}/src/*.c"
        "${upstream_dir}/lib/fse/*.h" "${upstream_dir}/lib/fse/*.c")
    pos2_producer_sources("${repo_dir}" gpu_sources)
    set(local_sources
        "${repo_dir}/cmake/ComputeWorker.cmake"
        "${repo_dir}/contrib/pos2-inline-aes.patch"
        "${repo_dir}/contrib/pos2-worker-thread-limit.patch"
        "${repo_dir}/contrib/pos2-sparse-index.patch"
        "${repo_dir}/contrib/pos2-inclusive-range.patch"
        "${repo_dir}/contrib/pos2-plotter-output-move.patch"
        "${repo_dir}/contrib/pos2-arm-cuda.patch")
    set(identity "ordinary-group-network-compute-producer-v1\n")
    string(APPEND identity "backend:${XCHPLOT2_BACKEND}:${ACPP_TARGETS}:${XCHPLOT2_BUILD_CUDA}:${CMAKE_CUDA_ARCHITECTURES}:${XCHPLOT2_AES_ROUND}\n")
    if(XCHPLOT2_CUDA_AJ)
        string(APPEND identity "cuda-aj:1\n")
    endif()
    if(XCHPLOT2_BACKEND STREQUAL "cuda" AND XCHPLOT2_CUDA_COMPACT_INDEX)
        string(APPEND identity "cuda-compact-index:1\n")
    endif()
    foreach(source IN LISTS upstream_sources)
        file(SHA256 "${source}" digest)
        file(RELATIVE_PATH name "${upstream_dir}" "${source}")
        string(APPEND identity "upstream/${name}:${digest}\n")
    endforeach()
    foreach(source IN LISTS gpu_sources local_sources)
        file(SHA256 "${source}" digest)
        file(RELATIVE_PATH name "${repo_dir}" "${source}")
        string(APPEND identity "${name}:${digest}\n")
    endforeach()
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
        ${upstream_sources} ${gpu_sources} ${local_sources})
    string(SHA256 identity "${identity}")
    target_compile_definitions(${target} PRIVATE "GROW_COMPUTE_PRODUCER_BUILD=\"${identity}\"")
endfunction()
