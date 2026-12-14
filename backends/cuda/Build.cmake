# Standalone native CUDA build. No AdaptiveCpp discovery or SYCL launcher.
if(NOT CMAKE_SYSTEM_NAME MATCHES "^(Linux|Windows)$")
    message(FATAL_ERROR "The native CUDA build requires Linux or Windows. Use -DXCHPLOT2_BACKEND=sycl on macOS.")
endif()
set(XCHPLOT2_BUILD_CUDA ON)
include(backends/cuda/CudaArchitectures.cmake)
enable_language(CUDA)

if(MSVC)
    # Match the release Rust staticlib's CRT in every CMake configuration.
    set(CMAKE_MSVC_RUNTIME_LIBRARY MultiThreaded)
    add_compile_definitions(NOMINMAX WIN32_LEAN_AND_MEAN _CRT_SECURE_NO_WARNINGS)
    add_compile_options("$<$<COMPILE_LANGUAGE:C,CXX>:/utf-8>"
                        "$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/utf-8>"
                        "$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/Zc:preprocessor>")
    # The controller and the test that includes it exceed the standard COFF section limit.
    set_property(SOURCE src/host/GroupPlotter.cpp tools/parity/compute_pool_owner_test.cpp
                 APPEND PROPERTY COMPILE_OPTIONS /bigobj)
endif()

# Default to Release: a plain `cmake -B build -S .` otherwise builds
# with EMPTY optimization flags — host C++ (FSE compression, writer,
# host-side merges) at -O0 silently runs several times slower while
# still producing valid plots. build.rs pins Release explicitly; this
# covers manual configures (e.g. the README's Windows snippet).
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
    set_property(CACHE CMAKE_BUILD_TYPE PROPERTY
                 STRINGS Release Debug RelWithDebInfo MinSizeRel)
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_SEPARABLE_COMPILATION ON)

# Every static library here is linked into both the standalone xchplot2
# executable and the top-level Rust crate's PIE binary (via build.rs +
# cargo install). rust-lld (the default linker on some distros) rejects
# non-PIC objects in a PIE output — seen in the wild as "relocation
# R_X86_64_32 cannot be used against local symbol; recompile with
# -fPIC" on BatchPlotter.cpp, GpuPlotter.cpp, etc. Setting this globally
# ensures pos2_gpu, pos2_gpu_host, fse, and any other transitively-
# compiled object is built with -fPIC, so the linker choice doesn't
# matter.
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

# Optional: compile in clock64 instrumentation for T3 match_all_buckets.
# Prints a per-region cycle breakdown to stderr on every launch_t3_match
# call. Off by default — enable with -DXCHPLOT2_INSTRUMENT_MATCH=ON.
option(XCHPLOT2_INSTRUMENT_MATCH "Instrument T3 match_all_buckets with clock64 breakdown" OFF)

# Shared-memory AES round variant for the hot kernels (Xs/T1/T2/T3).
#   auto     — tezcan16 on sm_86 and for Xs and exact matching on sm_89,
#              ttable4 otherwise
#   ttable4  — force the 4-table 4 KB path everywhere
#   tezcan16 — force Tezcan 16x-replica 16 KB path everywhere (needs hardware
#              validation on non-Ada arches; community measurements wanted)
set(XCHPLOT2_AES_ROUND "auto" CACHE STRING
    "AES smem round: auto | ttable4 | tezcan16")
set_property(CACHE XCHPLOT2_AES_ROUND PROPERTY STRINGS auto ttable4 tezcan16)
if(XCHPLOT2_AES_ROUND STREQUAL "ttable4")
    set(_AES_ROUND_DEFINE XCHPLOT2_AES_FORCE_TTABLE4=1)
elseif(XCHPLOT2_AES_ROUND STREQUAL "tezcan16")
    set(_AES_ROUND_DEFINE XCHPLOT2_AES_FORCE_TEZCAN16=1)
elseif(XCHPLOT2_AES_ROUND STREQUAL "auto")
    set(_AES_ROUND_DEFINE "")
else()
    message(FATAL_ERROR
        "XCHPLOT2_AES_ROUND must be auto, ttable4, or tezcan16 (got '${XCHPLOT2_AES_ROUND}')")
endif()
message(STATUS "XCHPLOT2_AES_ROUND=${XCHPLOT2_AES_ROUND}")

include(cmake/Pos2Chip.cmake)
xchplot2_patch_headers("${POS2_CHIP_DIR}/src" "${_pos2_solver_dir}"
    HEADERS solve/Solver.hpp solve/ParallelRadixSort.hpp solve/ProofSolverTimings.hpp
            plot/PlotFile.hpp
    ARM_PATCH "${CMAKE_CURRENT_SOURCE_DIR}/contrib/pos2-arm-cuda.patch"
    PATCHES "${CMAKE_CURRENT_SOURCE_DIR}/contrib/pos2-solver-candidates.patch"
            "${CMAKE_CURRENT_SOURCE_DIR}/contrib/pos2-solver-thread-limit.patch"
            "${CMAKE_CURRENT_SOURCE_DIR}/contrib/pos2-inclusive-range.patch")
# CCCL 2.x uses long2 for 64-bit PTX operands; Windows long is only 32 bits.
# Backport NVIDIA's fix to a build-local header, as with the solver below.
if(WIN32)
    set(_cccl_header_name "cuda/__ptx/instructions/generated/clusterlaunchcontrol.h")
    find_path(_cccl_header_dir "${_cccl_header_name}"
        PATHS ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES} NO_DEFAULT_PATH NO_CACHE)
    if(_cccl_header_dir)
        file(READ "${_cccl_header_dir}/${_cccl_header_name}" _cccl_text)
        if(_cccl_text MATCHES "reinterpret_cast<long2")
            message(STATUS "Applying CCCL Windows PTX operand fix")
            set(_cccl_dir "${CMAKE_CURRENT_BINARY_DIR}/cccl-windows")
            xchplot2_patch_headers("${_cccl_header_dir}" "${_cccl_dir}" HEADERS "${_cccl_header_name}"
                PATCHES "${CMAKE_CURRENT_SOURCE_DIR}/contrib/cccl-windows-ptx.patch")
            include_directories(BEFORE "${_cccl_dir}")
            set(_cccl_patch_applied TRUE)
        endif()
    endif()
endif()
# CCCL 2.8 omits a macro needed by CUDA 12.9's complete ARM GPU target list.
set(_cccl_header_name "cuda/std/__cccl/preprocessor.h")
find_path(_cccl_arch_header_dir "${_cccl_header_name}"
    PATHS ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES} NO_DEFAULT_PATH NO_CACHE)
if(_cccl_arch_header_dir)
    file(READ "${_cccl_arch_header_dir}/${_cccl_header_name}" _cccl_text)
    if(_cccl_text MATCHES "#define _CCCL_PP_SPLICE_WITH_IMPL21" AND
       NOT _cccl_text MATCHES "#define _CCCL_PP_SPLICE_WITH_IMPL20")
        message(STATUS "Applying CCCL GPU architecture list fix")
        set(_cccl_dir "${CMAKE_CURRENT_BINARY_DIR}/cccl-arch-list")
        xchplot2_patch_headers("${_cccl_arch_header_dir}" "${_cccl_dir}" HEADERS "${_cccl_header_name}"
            PATCHES "${CMAKE_CURRENT_SOURCE_DIR}/contrib/cccl-arch-list.patch")
        include_directories(BEFORE "${_cccl_dir}")
        set(_cccl_arch_patch_applied TRUE)
    endif()
endif()
add_library(pos2_sha256 STATIC "${POS2_CHIP_DIR}/src/pos/sha/sha256.c")
add_library(pos2_chip_headers INTERFACE)
target_include_directories(pos2_chip_headers INTERFACE
    "${_pos2_solver_dir}"
    "${POS2_CHIP_DIR}/src"
)
target_link_libraries(pos2_chip_headers INTERFACE fse pos2_sha256)
# Match pos2-chip's CPU AES build flags so its AesHash compiles in CPU TUs.
pos2_target_cpu_instructions(pos2_chip_headers INTERFACE)

# Shared GPU support library (kernels). AesGpu.cu MUST come first — it
# owns the constant-memory T-tables that all later kernels reference.
#
# CUDA OBJECT library: compiled once, referenced via $<TARGET_OBJECTS:>
# from each consuming target EXACTLY ONCE. The earlier design tried to
# put the .o files in BOTH pos2_gpu (STATIC) AND xchplot2_cli for hash
# matching, but nvlink's device-link step at xchplot2_cli archive
# creation refuses the duplicate kAesT0..3 / kernel definitions:
#
#   nvlink error : Multiple definition of '_ZN7pos2gpu6kAesT0E' in
#       'libpos2_gpu.a:AesGpu.cu.o', first defined in
#       'CMakeFiles/pos2_gpu_cuda_obj.dir/backends/cuda/src/gpu/AesGpu.cu.o'
#
# (--allow-multiple-definition is a host-linker flag — nvlink doesn't
# honour it.) So pos2_gpu is now an INTERFACE library that only
# propagates includes and link deps; the actual .o files are added
# explicitly to each leaf consumer (xchplot2_cli + each parity test
# below) so they appear EXACTLY once in any link line.
add_library(pos2_gpu_cuda_obj OBJECT
    backends/cuda/src/gpu/AesGpu.cu
    src/gpu/AesGpuBitsliced.cu
    backends/cuda/src/gpu/XsKernel.cu
    backends/cuda/src/gpu/GpuSolverFilter.cu
    backends/cuda/src/gpu/T1Kernel.cu
    backends/cuda/src/gpu/T2Kernel.cu
    backends/cuda/src/gpu/T3Kernel.cu
    backends/cuda/src/gpu/StreamingPartition.cu
    backends/cuda/src/gpu/CudaDeviceList.cu
    backends/cuda/src/host/GpuBufferPool.cu
    backends/cuda/src/host/MultiGpuPlotPipeline.cu
    backends/cuda/src/host/GroupGpuPacked.cu
    backends/cuda/src/host/GpuPipeline.cu
)
target_include_directories(pos2_gpu_cuda_obj PRIVATE ${_xchplot2_backend_include} src)
target_link_libraries(pos2_gpu_cuda_obj PRIVATE pos2_chip_headers)
target_compile_features(pos2_gpu_cuda_obj PRIVATE cxx_std_20)
set_target_properties(pos2_gpu_cuda_obj PROPERTIES POSITION_INDEPENDENT_CODE ON)
if(XCHPLOT2_INSTRUMENT_MATCH)
    target_compile_definitions(pos2_gpu_cuda_obj PRIVATE XCHPLOT2_INSTRUMENT_MATCH=1)
endif()
if(_AES_ROUND_DEFINE)
    target_compile_definitions(pos2_gpu_cuda_obj PRIVATE ${_AES_ROUND_DEFINE})
endif()

# pos2_gpu: INTERFACE lib. Only propagates the include path and the
# pos2_chip_headers / fse / AES compile flags. Carries no .o files —
# consumers add $<TARGET_OBJECTS:pos2_gpu_cuda_obj> directly.
add_library(pos2_gpu INTERFACE)
target_include_directories(pos2_gpu INTERFACE ${_xchplot2_backend_include} src)
target_link_libraries(pos2_gpu INTERFACE pos2_chip_headers)
target_compile_features(pos2_gpu INTERFACE cxx_std_20)
if(XCHPLOT2_INSTRUMENT_MATCH)
    target_compile_definitions(pos2_gpu INTERFACE XCHPLOT2_INSTRUMENT_MATCH=1)
endif()
if(_AES_ROUND_DEFINE)
    target_compile_definitions(pos2_gpu INTERFACE ${_AES_ROUND_DEFINE})
endif()

# Host orchestration (no CUDA code, just thin wrappers).
# PlotFileWriterParallel is the SOLE TU pulling in pos2-chip's plot/PlotFile.hpp
# + pos/ProofParams.hpp chain. Keeping it in one .cpp avoids multiple-definition
# link errors caused by non-inline soft_aesenc/soft_aesdec in pos2-chip headers.
add_library(pos2_gpu_host STATIC
    src/host/GpuPlotter.cpp
    src/host/PlotFileWriterParallel.cpp
    backends/cuda/src/host/BatchPlotter.cpp
    src/host/BatchManifest.cpp
    src/host/CpuPlotter.cpp
    src/host/NumaTopology.cpp
    src/host/Cancel.cpp
    src/host/ConfigFile.cpp
    # GpuPipeline.cu's spill path calls into TempFile, and GpuPipeline.cu lands
    # in xchplot2_cli via $<TARGET_OBJECTS:pos2_gpu_cuda_obj>, which links this
    # library — so the definitions have to be reachable from here or the
    # executable fails to link. The standalone spill tests compile TempFile.cpp
    # and HostRamPolicy.cpp directly and do NOT link pos2_gpu_host, so these are
    # not duplicates.
    src/host/TempFile.cpp
    backends/cuda/src/host/HostRamPolicy.cpp
    backends/cuda/src/host/MultiGpuPipelineParallel.cpp
    backends/cuda/src/host/NativeStreamingWorkspace.cpp
)
target_include_directories(pos2_gpu_host PUBLIC ${_xchplot2_backend_include} src PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
target_link_libraries(pos2_gpu_host PUBLIC pos2_chip_headers pos2_gpu)
if(WIN32)
    target_link_libraries(pos2_gpu_host PRIVATE ws2_32)
endif()

include(cmake/Keygen.cmake)

# xchplot2_cli: the CLI dispatch logic as a static library, with the
# entrypoint exported as `extern "C" int xchplot2_main(int, char**)`.
# Two consumers:
#   - tools/xchplot2/main.cpp builds the standalone executable below.
#   - the top-level Cargo crate (build.rs + src/main.rs) wraps this in a
#     Rust `[[bin]]` so `cargo install --git ...` produces the same binary.
#
# CUDA_RESOLVE_DEVICE_SYMBOLS=ON triggers an nvcc --device-link step at
# archive creation, producing a host-side dlink.o that defines the
# `__cudaRegisterLinkedBinary_*` symbols every `__sti____cudaRegisterAll()`
# constructor references. cli_devlink.cu is the marker that flips
# xchplot2_cli to a CUDA-language target so the device-link actually
# fires (it's a silent no-op on pure-C++ targets — see cli_devlink.cu).
#
# Just adding cli_devlink.cu isn't enough: the dlink.o it produces only
# resolves symbols for .cu objects directly compiled into xchplot2_cli.
# Pulling pos2_gpu's CUDA .o files in via $<TARGET_OBJECTS:pos2_gpu_cuda_obj>
# brings them into xchplot2_cli's archive-time device-link scope so the
# resulting dlink.o covers them too. See the pos2_gpu_cuda_obj OBJECT-lib
# comment above for why we share the .o files instead of recompiling.
add_library(xchplot2_cli STATIC
    tools/xchplot2/cli.cpp
    tools/xchplot2/cli_devlink.cu
    $<TARGET_OBJECTS:pos2_gpu_cuda_obj>)
xchplot2_target_version(xchplot2_cli)
target_include_directories(xchplot2_cli PUBLIC tools/xchplot2)
target_link_libraries(xchplot2_cli PUBLIC pos2_gpu_host pos2_keygen)
set_target_properties(xchplot2_cli PROPERTIES
    POSITION_INDEPENDENT_CODE ON
    CUDA_RESOLVE_DEVICE_SYMBOLS ON
)

# CLI: xchplot2  (the standalone plotter binary, formerly gpu_plotter)
add_executable(xchplot2 tools/xchplot2/main.cpp)
xchplot2_record_installed_revision(xchplot2)
# Wrap the CUDA-bearing static libs in --start-group/--end-group so
# the linker can rescan to resolve cross-archive references. Since
# pos2_gpu became an INTERFACE library (the nvlink-dedup fix moved
# pos2_gpu_cuda_obj's .o files into xchplot2_cli only), pos2_gpu_host
# now references symbols (initialize_aes_tables, run_gpu_pipeline,
# bind_current_device, ...) that live in xchplot2_cli — its own
# consumer. CMake's default transitive link order has xchplot2_cli
# BEFORE pos2_gpu_host on the cc line, so single-pass ld scans past
# the resolutions before it sees the unresolved references and bails.
# Cargo install already passes --start-group via build.rs; the cmake
# exe needs the same treatment.
if(MSVC)
    target_link_libraries(xchplot2 PRIVATE xchplot2_cli pos2_gpu_host)
else()
    target_link_libraries(xchplot2 PRIVATE
        "$<LINK_GROUP:RESCAN,xchplot2_cli,xchplot2_groups,xchplot2_compute_worker_host,xchplot2_compute_network,pos2_gpu_host>")
endif()
# pos2-chip's soft_aesenc / soft_aesdec are defined (not just declared)
# in headers without `inline`, so any TU that includes the chain — both
# PlotFileWriterParallel.cpp and CpuPlotter.cpp do, transitively via
# PlotFile.hpp / Plotter.hpp — emits its own copy. Definitions are
# bit-identical (same source, same compile flags) so first-wins is
# correctness-safe. cargo install already passes the same flag in
# build.rs for an unrelated keygen-rs / libstd duplication; the cmake
# exe needs it too once CpuPlotter joined PlotFileWriterParallel as a
# pos2-chip-including TU.
if(MSVC)
    set(_xchplot2_multiple_definitions LINKER:/FORCE:MULTIPLE)
    target_link_options(xchplot2 PRIVATE ${_xchplot2_multiple_definitions})
else()
    set(_xchplot2_multiple_definitions LINKER:--allow-multiple-definition)
    target_link_options(xchplot2 PRIVATE ${_xchplot2_multiple_definitions})
endif()

set(_xchplot2_cuda_include ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
include(cmake/GroupTargets.cmake)

# Parity tests. Each test gets $<TARGET_OBJECTS:pos2_gpu_cuda_obj>
# explicitly: pos2_gpu (INTERFACE) doesn't carry the .o files, so
# leaf executables that need kernel symbols (kAesT0..3, host-side
# kernel-wrapper functions in pos2_gpu_host) must pull them in
# directly. Doing it here — rather than via pos2_gpu_host — keeps
# the .o files appearing exactly once in each link, which nvlink's
# device-link step requires (it doesn't honour
# --allow-multiple-definition).
foreach(t IN ITEMS aes_parity aes_bs_parity aes_bs_bench aes_tezcan_bench
                   xs_parity xs_bench t1_parity t1_debug t2_parity t3_parity cuda_streaming_partition_parity)
    if(t STREQUAL "aes_bs_parity" OR t STREQUAL "t1_debug")
        set(source tools/parity/${t}.cu)
    else()
        set(source backends/cuda/tools/parity/${t}.cu)
    endif()
    add_executable(${t} ${source} $<TARGET_OBJECTS:pos2_gpu_cuda_obj>)
    target_include_directories(${t} PRIVATE tools/parity)
    target_link_libraries(${t} PRIVATE pos2_gpu_host)
endforeach()

add_executable(plot_file_parity tools/parity/plot_file_parity.cpp $<TARGET_OBJECTS:pos2_gpu_cuda_obj>)
add_executable(cuda_cooperative_parity backends/cuda/tools/parity/cuda_cooperative_parity.cpp
    $<TARGET_OBJECTS:pos2_gpu_cuda_obj>)
foreach(target plot_file_parity cuda_cooperative_parity)
    target_link_libraries(${target} PRIVATE pos2_gpu_host)
endforeach()

# bench_stats_test — the multi-worker bench arithmetic (per-worker warmup
# exclusion, drain-tail truncation, sum-of-rates aggregate). BenchStats.hpp is
# header-only and free of CUDA/GPU deps precisely so this can be built and run
# anywhere, with no device present: it is pure arithmetic over synthetic
# timelines, and it is the only thing standing between a plausible-looking
# throughput number and a wrong one.
include(cmake/HostTests.cmake)

add_executable(cuda_peer_access_test backends/cuda/tools/parity/cuda_peer_access_test.cpp)
target_include_directories(cuda_peer_access_test PRIVATE ${_xchplot2_backend_include} src ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
target_link_libraries(cuda_peer_access_test PRIVATE Threads::Threads)

add_executable(cuda_device_list_test backends/cuda/tools/parity/cuda_device_list_test.cpp)
target_include_directories(cuda_device_list_test PRIVATE ${_xchplot2_backend_include} src ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})

add_executable(cuda_spill_ops_test backends/cuda/tools/parity/cuda_spill_ops_test.cu
                                   src/host/TempFile.cpp)
target_include_directories(cuda_spill_ops_test PRIVATE ${_xchplot2_backend_include} ${CMAKE_SOURCE_DIR}/src)
target_compile_features(cuda_spill_ops_test PRIVATE cxx_std_20)
target_link_libraries(cuda_spill_ops_test PRIVATE Threads::Threads)
set_target_properties(cuda_spill_ops_test PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/tools/parity")

# Group binaries under build/tools/...
set_target_properties(xchplot2 PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/tools/xchplot2")
foreach(t aes_parity aes_bs_parity aes_bs_bench aes_tezcan_bench xs_parity xs_bench t1_parity t1_debug t2_parity t3_parity cuda_streaming_partition_parity)
    set_target_properties(${t} PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/tools/parity")
endforeach()

message(STATUS "pos2-gpu configured for CUDA arch(es): ${CMAKE_CUDA_ARCHITECTURES}")

add_executable(solver_filter_parity tools/parity/solver_filter_parity.cpp)
target_link_libraries(solver_filter_parity PRIVATE pos2_chip_headers Threads::Threads)

add_executable(gpu_solver_filter_parity tools/parity/gpu_solver_filter_parity.cpp
    $<TARGET_OBJECTS:pos2_gpu_cuda_obj>)
target_link_libraries(gpu_solver_filter_parity PRIVATE pos2_gpu_host Threads::Threads)

add_executable(gpu_ci_info backends/cuda/tools/sanity/gpu_ci_info.cpp
    $<TARGET_OBJECTS:pos2_gpu_cuda_obj>)
target_include_directories(gpu_ci_info PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
target_link_libraries(gpu_ci_info PRIVATE pos2_gpu_host)
set_target_properties(gpu_ci_info PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/tools/sanity")

include(cmake/RegisterTests.cmake)
