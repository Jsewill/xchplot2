cmake_minimum_required(VERSION 3.24)

project(pos2-gpu VERSION 0.15.0 LANGUAGES C CXX)
include(cmake/BuildVersion.cmake)

if(WIN32)
    add_compile_definitions(NOMINMAX WIN32_LEAN_AND_MEAN _CRT_SECURE_NO_WARNINGS _USE_MATH_DEFINES)
endif()

option(XCHPLOT2_HOST_TESTS_ONLY "Build host tests without GPU toolchains or downloads" OFF)
if(XCHPLOT2_HOST_TESTS_ONLY)
    set(CMAKE_CXX_STANDARD 20)
    set(CMAKE_CXX_STANDARD_REQUIRED ON)
    set(CMAKE_CXX_EXTENSIONS OFF)
    include(cmake/HostTests.cmake)
    include(cmake/RegisterTests.cmake)
    return()
endif()

if(WIN32)
    # AdaptiveCpp's launcher passes GNU-style arguments to its Clang build.
    if(NOT CMAKE_CXX_COMPILER_ID STREQUAL "Clang" OR
       CMAKE_CXX_COMPILER_FRONTEND_VARIANT STREQUAL "MSVC")
        message(FATAL_ERROR "Windows SYCL requires the AdaptiveCpp LLVM clang/clang++ compilers")
    endif()
    add_compile_options("$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/utf-8>"
                        "$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/Zc:preprocessor>")
    # Enabling nvcc loads Windows-MSVC and replaces the global library flags.
    # Keep Clang's lookup syntax for C/C++ links, including CUDA runtime libs.
    foreach(_lang C CXX)
        set(CMAKE_${_lang}_LINK_LIBRARY_FLAG "-l")
        set(CMAKE_${_lang}_LIBRARY_PATH_FLAG "-L")
    endforeach()
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Every static library here is linked into both the standalone xchplot2
# executable and the top-level Rust crate's PIE binary (via build.rs +
# cargo install). rust-lld (the default linker on some distros) rejects
# non-PIC objects in a PIE output — seen in the wild as "relocation
# R_X86_64_32 cannot be used against local symbol; recompile with
# -fPIC" on Cancel.cpp, BatchPlotter.cpp, etc. Setting this globally
# ensures pos2_gpu, pos2_gpu_host, fse, and any other transitively-
# compiled object is built with -fPIC, so the linker choice doesn't
# matter. The per-target POSITION_INDEPENDENT_CODE ON below stay as
# explicit markers for the public-interface static libraries.
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

# CUDA toolchain is conditional in slice 15. The CUDA path provides:
#   - SortCuda.cu (CUB radix sort — best perf on NVIDIA)
#   - AesGpu.cu (T-tables in __constant__ memory + cudaMemcpyToSymbol init)
#   - AesGpuBitsliced.cu (bench-only bitsliced AES; needs nvcc)
#   - The cuda-flavoured parity tests in tools/parity/
# SYCL kernels use queue-local AES tables and SortSycl.cpp on AMD/Intel
# through AdaptiveCpp's HIP / Level Zero backends.
#
# With XCHPLOT2_BUILD_CUDA=OFF neither nvcc nor the CUDA Toolkit headers are
# required: CudaHalfShim.hpp gates every CUDA include behind __has_include and
# falls through to its own stubs when nothing is found (src/gpu/CudaHalfShim.hpp
# lines 28 and 52). An earlier caveat here claimed the headers were still
# needed; that has not been true since the shim gained its final #else.
#
# Defaults follow the GPU vendor before toolchain availability. AMD/Intel
# hosts skip CUDA even when nvcc is installed; headless builds may use nvcc.
#
# An explicit -DXCHPLOT2_BUILD_CUDA=ON still fails loudly when nvcc is absent,
# which is correct: if you asked for CUDA you want to hear that it is missing.
# Standalone probes feed the same policy used by Cargo's platform probes.
execute_process(
    COMMAND nvidia-smi --query-gpu=compute_cap --format=csv,noheader,nounits
    OUTPUT_VARIABLE X2_CUDA_CAPABILITIES
    OUTPUT_STRIP_TRAILING_WHITESPACE
    ERROR_QUIET)

execute_process(
    COMMAND rocminfo
    OUTPUT_VARIABLE _xchplot2_rocm_out
    RESULT_VARIABLE _xchplot2_rocminfo_rc
    ERROR_QUIET)
set(_xchplot2_gfx "")
if(_xchplot2_rocminfo_rc EQUAL 0)
    string(REGEX MATCHALL "(^|\n)[ \t]*Name:[ \t]+gfx[0-9a-f]+" _xchplot2_gfx "${_xchplot2_rocm_out}")
    list(TRANSFORM _xchplot2_gfx REPLACE "^[\n \t]*Name:[ \t]+" "")
endif()

# PCI fallbacks count GPUs even when vendor utilities are unavailable.
# Skip connector nodes, matching the Cargo probes.
set(_xchplot2_have_intel FALSE)
set(_xchplot2_have_amd FALSE)
set(X2_HAVE_NVIDIA FALSE)
if(_xchplot2_gfx)
    set(_xchplot2_have_amd TRUE)
endif()
file(GLOB _xchplot2_drm_cards LIST_DIRECTORIES TRUE "/sys/class/drm/card*")
foreach(_xchplot2_card IN LISTS _xchplot2_drm_cards)
    get_filename_component(_xchplot2_card_name "${_xchplot2_card}" NAME)
    if(_xchplot2_card_name MATCHES "-")
        continue()
    endif()
    if(EXISTS "${_xchplot2_card}/device/vendor")
        file(READ "${_xchplot2_card}/device/vendor" _xchplot2_vid)
        string(STRIP "${_xchplot2_vid}" _xchplot2_vid)
        if(_xchplot2_vid STREQUAL "0x10de")
            set(X2_HAVE_NVIDIA TRUE)
        elseif(_xchplot2_vid STREQUAL "0x1002")
            set(_xchplot2_have_amd TRUE)
        elseif(_xchplot2_vid STREQUAL "0x8086")
            set(_xchplot2_have_intel TRUE)
        endif()
    endif()
endforeach()

if(CMAKE_CUDA_COMPILER)
    set(_xchplot2_nvcc_probe "${CMAKE_CUDA_COMPILER}")
else()
    find_program(_xchplot2_nvcc_probe nvcc
        HINTS "${CUDAToolkit_ROOT}/bin" "$ENV{CUDAToolkit_ROOT}/bin"
              "$ENV{CUDA_PATH}/bin" "$ENV{CUDA_HOME}/bin" /opt/cuda/bin /usr/local/cuda/bin)
endif()
set(X2_HAVE_NVCC FALSE)
if(_xchplot2_nvcc_probe)
    execute_process(COMMAND "${_xchplot2_nvcc_probe}" --version
        RESULT_VARIABLE _x2_nvcc_rc OUTPUT_VARIABLE _x2_nvcc_version ERROR_QUIET)
    if(_x2_nvcc_rc EQUAL 0)
        set(X2_HAVE_NVCC TRUE)
        if(_x2_nvcc_version MATCHES "release ([0-9]+)")
            set(X2_NVCC_MAJOR "${CMAKE_MATCH_1}")
        endif()
    endif()
endif()
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES AND NOT "$ENV{CUDAARCHS}" STREQUAL "")
    set(CMAKE_CUDA_ARCHITECTURES "$ENV{CUDAARCHS}")
endif()
set(X2_HAVE_AMD ${_xchplot2_have_amd})
set(X2_HAVE_INTEL ${_xchplot2_have_intel})
set(X2_AMD_GFX "${_xchplot2_gfx}")
include(cmake/TargetSelection.cmake)
set(ACPP_TARGETS "${ACPP_TARGETS}" CACHE STRING "AdaptiveCpp target list" FORCE)
option(XCHPLOT2_BUILD_CUDA "Compile CUDA-only TUs (CUB sort, __constant__ AES init, bench tests)" ${XCHPLOT2_BUILD_CUDA})
unset(_xchplot2_nvcc_probe CACHE)

# On dual-toolchain hosts (CUDA Toolkit + ROCm both installed), the SYCL
# TUs pull in CUDA's <cuda_runtime.h> via CudaHalfShim.hpp AND ROCm's
# <hip/hip_runtime.h> via AdaptiveCpp's HIP backend. Their vector_types
# headers declare conflicting typedefs for char1 / int2 / etc., which
# breaks the compile. CudaHalfShim respects XCHPLOT2_SKIP_CUDA_RUNTIME /
# _FP16 — turn them on when we're (a) NOT building CUDA TUs and (b) ROCm
# is present, so the shim falls back to its opaque stubs instead.
if(NOT XCHPLOT2_BUILD_CUDA)
    find_path(XCHPLOT2_HIP_RUNTIME_H hip/hip_runtime.h
              PATHS /opt/rocm/include /usr/include /usr/local/include
              NO_DEFAULT_PATH)
    if(XCHPLOT2_HIP_RUNTIME_H)
        add_compile_definitions(
            XCHPLOT2_SKIP_CUDA_RUNTIME
            XCHPLOT2_SKIP_CUDA_FP16)
        message(STATUS "xchplot2: ROCm at ${XCHPLOT2_HIP_RUNTIME_H} — "
                       "skipping CUDA runtime/fp16 includes (CudaHalfShim "
                       "falls through to ROCm's own fp16 header)")
    endif()
endif()

if(XCHPLOT2_BUILD_CUDA)
    include(cmake/CudaArchitectures.cmake)

    # Rolling distros can ship a GCC newer than nvcc supports. Probe the
    # actual toolkit, then try installed compilers (including the compatible
    # LLVM installed for AdaptiveCpp). Honor explicit compiler overrides.
    if(CMAKE_CUDA_COMPILER AND NOT CMAKE_CUDA_HOST_COMPILER AND "$ENV{CUDAHOSTCXX}" STREQUAL ""
       AND "$ENV{NVCC_CCBIN}" STREQUAL "")
        set(_x2_cuda_probe "${CMAKE_BINARY_DIR}/CMakeFiles/xchplot2-cuda-host")
        file(WRITE "${_x2_cuda_probe}.cu"
            "#include <type_traits>\n__global__ void k(){}\nint main(){return 0;}\n")
        execute_process(COMMAND "${CMAKE_CUDA_COMPILER}" -std=c++20
            -c "${_x2_cuda_probe}.cu" -o "${_x2_cuda_probe}.o"
            RESULT_VARIABLE _x2_ccbin_rc OUTPUT_QUIET ERROR_QUIET)
        if(NOT _x2_ccbin_rc EQUAL 0)
            file(GLOB _x2_ccbins
                "/usr/bin/g++-[0-9]*" "/usr/bin/clang++-[0-9]*"
                "/usr/lib/llvm*/bin/clang++" "/usr/lib64/llvm*/bin/clang++"
                "/opt/llvm*/bin/clang++")
            list(SORT _x2_ccbins COMPARE NATURAL ORDER DESCENDING)
            foreach(_x2_ccbin IN LISTS _x2_ccbins)
                execute_process(COMMAND "${CMAKE_CUDA_COMPILER}" -std=c++20
                    -ccbin "${_x2_ccbin}" -c "${_x2_cuda_probe}.cu"
                    -o "${_x2_cuda_probe}.o"
                    RESULT_VARIABLE _x2_ccbin_rc OUTPUT_QUIET ERROR_QUIET)
                if(_x2_ccbin_rc EQUAL 0)
                    set(CMAKE_CUDA_HOST_COMPILER "${_x2_ccbin}"
                        CACHE FILEPATH "Host compiler accepted by nvcc" FORCE)
                    message(STATUS "xchplot2: nvcc rejects the default host compiler; using ${_x2_ccbin}")
                    break()
                endif()
            endforeach()
        endif()
        file(REMOVE "${_x2_cuda_probe}.cu" "${_x2_cuda_probe}.o")
    endif()

    enable_language(CUDA)
    set(CMAKE_CUDA_STANDARD 20)
    set(CMAKE_CUDA_STANDARD_REQUIRED ON)
    set(CMAKE_CUDA_SEPARABLE_COMPILATION ON)
endif()

# Optional: compile in clock64 instrumentation for T3 match_all_buckets.
# Prints a per-region cycle breakdown to stderr on every launch_t3_match
# call. Off by default — enable with -DXCHPLOT2_INSTRUMENT_MATCH=ON.
option(XCHPLOT2_INSTRUMENT_MATCH "Instrument T3 match_all_buckets with clock64 breakdown" OFF)

# SYCL kernels via AdaptiveCpp are the only backend; the previous
# XCHPLOT2_BACKEND={cuda,sycl} toggle was retired in slice 9 once the
# CUDA-native wrapper TUs (T*OffsetsCuda.cu, PipelineKernelsCuda.cu)
# were deleted. AdaptiveCpp is now a hard build dependency.

# AdaptiveCpp target autodetect — must run BEFORE find_package(AdaptiveCpp)
# so the package config sees a non-empty target list. acpp errors on an
# empty -DACPP_TARGETS= (which we'd otherwise pass through unchanged from
# the Containerfile's default build-arg).
#   0. Multi-vendor: generic, ahead of every other rule. An AOT target
#      speaks one ISA, so hip:gfx* on a host that also holds an Intel or
#      NVIDIA card leaves that card with no code it can run. See build.rs's
#      matching arm for the longer version.
#   1. NVIDIA: stay on "generic" (LLVM SSCP). Empirically a few percent
#      faster than cuda:sm_XX on our kernels at k=28 — SSCP's runtime
#      specialization beats the CUDA-AOT path for this workload.
#   2. AMD: AOT for a single detected ISA, except RDNA1. A mixed set
#      of AMD architectures and RDNA1 use generic.
#   3. Fallback: generic (works everywhere; JITs on first use).
# Override with -DACPP_TARGETS=... on the cmake command line.
#
# Rule 0 was ported here from build.rs, which had it alone for a while. The
# two must agree: when a cargo build and a hand-run cmake on the same host
# pick different targets, they produce binaries that fail differently. That
# is bad on its own, and worse in the case it actually bit — the parity
# tests a user builds to diagnose an Intel GPU are configured through THIS
# path, so on an Intel+AMD host they were AOT-pinned to amdgcn and could not
# dispatch to the GPU under investigation at all.
message(STATUS "xchplot2: ACPP_TARGETS=${ACPP_TARGETS}")

# ── ROCm device bitcode ─────────────────────────────────────────────────────
# amdgcn codegen needs ockl.bc / ocml.bc, and two separate consumers have to
# be told where they live:
#   1. AdaptiveCpp's own build (-DROCM_DEVICE_LIBS_PATH), when we FetchContent
#      it rather than using an installed one.
#   2. clang, when it compiles OUR SYCL TUs for a hip:gfx* target. Its
#      built-in default is /opt/rocm, so on a distro-packaged ROCm every
#      pos2_gpu TU dies with "cannot find ROCm device library".
# Hence a single probe out here: scoping it to the FetchContent branch meant
# it never ran for an already-installed AdaptiveCpp, which is exactly the
# configuration scripts/install-deps.sh leaves behind.
#
# /opt/rocm is AMD's own installer layout. Distros that package ROCm
# themselves put the bitcode elsewhere — Fedora's rocm-device-libs ships
# /usr/lib64/rocm/llvm/lib/clang/<rocm-llvm-major>/lib/amdgcn/bitcode and has
# no /opt/rocm at all. Versioned prefixes (/opt/rocm-6.2.0, clang/22) are
# common alongside, or instead of, the unversioned ones.
if(NOT ROCM_DEVICE_LIBS_PATH)
    file(GLOB _x2_bc_dirs
        "/opt/rocm*/amdgcn/bitcode"
        "/opt/rocm*/lib/llvm-amdgpu/amdgcn/bitcode"
        "/opt/rocm*/share/amdgcn/bitcode"
        "/usr/lib64/rocm/llvm/lib/clang/*/lib/amdgcn/bitcode"
        "/usr/lib/rocm/llvm/lib/clang/*/lib/amdgcn/bitcode"
        "/usr/lib/llvm-*/lib/clang/*/amdgcn/bitcode"
        "/usr/lib64/amdgcn/bitcode"
        "/usr/lib/amdgcn/bitcode"
        "/usr/share/amdgcn/bitcode")
    # NATURAL so clang/9 sorts below clang/22; reversed, so highest wins.
    list(SORT _x2_bc_dirs COMPARE NATURAL)
    list(REVERSE _x2_bc_dirs)
    foreach(_x2_bc ${_x2_bc_dirs})
        if(EXISTS "${_x2_bc}/ockl.bc")
            set(ROCM_DEVICE_LIBS_PATH "${_x2_bc}" CACHE PATH
                "ROCm device bitcode dir (amdgcn ockl.bc / ocml.bc)" FORCE)
            message(STATUS "xchplot2: ROCm device libs = ${_x2_bc}")
            break()
        endif()
    endforeach()
endif()
if(ACPP_TARGETS MATCHES "hip" AND NOT ROCM_DEVICE_LIBS_PATH)
    message(WARNING
        "xchplot2: ACPP_TARGETS=${ACPP_TARGETS} needs amdgcn device bitcode "
        "(ockl.bc) but none was found. Install your distro's rocm-device-libs "
        "package, or pass -DROCM_DEVICE_LIBS_PATH=/path/to/amdgcn/bitcode. "
        "Without it clang fails every SYCL TU with \"cannot find ROCm device "
        "library\".")
endif()

# Lookup precedence:
#   1. find_package(AdaptiveCpp) — system or local install (e.g. /opt/adaptivecpp).
#      This is what scripts/install-deps.sh and the Containerfile produce.
#   2. FetchContent fallback — builds and installs AdaptiveCpp v25.10.0 to
#      ~/.local (or ACPP_PREFIX). Runtime libraries must survive Cargo's
#      temporary build directory. Opt out with -DXCHPLOT2_FETCH_ADAPTIVECPP=OFF.
option(XCHPLOT2_FETCH_ADAPTIVECPP "Fall back to FetchContent if AdaptiveCpp not found" ON)

# HINTS /opt/adaptivecpp matches scripts/install-deps.sh's default install
# prefix, and ENV ACPP_PREFIX honours users who installed to a custom
# location with `./scripts/install-deps.sh --acpp-prefix /elsewhere`. Without
# these, find_package wouldn't search /opt (not a standard CMake path), the
# user would have to remember to `export CMAKE_PREFIX_PATH=/opt/adaptivecpp`
# between running install-deps.sh and the build (the script can't set env
# vars in the parent shell), and FetchContent would fire pointlessly.
find_package(AdaptiveCpp QUIET HINTS /opt/adaptivecpp ENV ACPP_PREFIX "$ENV{HOME}/.local")
if(NOT AdaptiveCpp_FOUND)
    if(WIN32)
        message(FATAL_ERROR "Install AdaptiveCpp with LLVM on Windows and set ACPP_PREFIX to its installation directory")
    endif()
    if(XCHPLOT2_FETCH_ADAPTIVECPP)
        message(STATUS "xchplot2: AdaptiveCpp not found — fetching v25.10.0 via FetchContent")
        message(STATUS "xchplot2:   first build will take ~15-30 min while AdaptiveCpp compiles")
        message(STATUS "xchplot2:   pre-install via scripts/install-deps.sh to skip this")

        # AdaptiveCpp 25.10 hard-errors on LLVM > 20 ("LLVM versions greater
        # than 20 are not yet tested/supported"), and its find_package(LLVM)
        # resolves to whatever the system ships. On a rolling release that is
        # already past the cap — Fedora 43 is 21, Arch 22 — so a FetchContent
        # build dies at configure even when a perfectly good side-by-side
        # LLVM 20 is sitting right there installed. Probe for the newest
        # COMPLETE compatible prefix and pin AdaptiveCpp to it.
        #
        # "Complete" matters: on Fedora the `llvm20` package puts only
        # llvm-config in /usr/lib64/llvm20/bin — clang comes from `clang20`
        # and ld.lld from `lld20`. Requiring all three together stops us
        # pinning LLVM_DIR at a prefix that then fails for a missing clang,
        # and stops us pairing LLVM 20 headers with the system's ld.lld 22.
        # Mirrors find_llvm_root() in scripts/install-deps.sh.
        set(_x2_llvm_ver 0)
        set(_x2_llvm_root "")
        set(_x2_llvm_cmakedir "")
        foreach(_x2_p
                /usr/lib/llvm-20 /usr/lib/llvm-19 /usr/lib/llvm-18
                /usr/lib/llvm-17 /usr/lib/llvm-16
                /usr/lib/llvm20  /usr/lib/llvm19  /usr/lib/llvm18
                /usr/lib/llvm17  /usr/lib/llvm16
                /usr/lib64/llvm20 /usr/lib64/llvm19 /usr/lib64/llvm18
                /usr/lib64/llvm17 /usr/lib64/llvm16
                /opt/llvm-20 /opt/llvm-19 /opt/llvm-18
                /opt/llvm20  /opt/llvm19  /opt/llvm18
                /usr /usr/local)
            if(EXISTS "${_x2_p}/bin/llvm-config"
               AND EXISTS "${_x2_p}/bin/clang"
               AND EXISTS "${_x2_p}/bin/ld.lld")
                execute_process(
                    COMMAND "${_x2_p}/bin/llvm-config" --version
                    OUTPUT_VARIABLE _x2_v OUTPUT_STRIP_TRAILING_WHITESPACE
                    ERROR_QUIET RESULT_VARIABLE _x2_rc)
                execute_process(
                    COMMAND "${_x2_p}/bin/llvm-config" --cmakedir
                    OUTPUT_VARIABLE _x2_cd OUTPUT_STRIP_TRAILING_WHITESPACE
                    ERROR_QUIET)
                string(REGEX MATCH "^[0-9]+" _x2_major "${_x2_v}")
                # Fedora's compat packages answer with a lib64 INSIDE the
                # prefix (/usr/lib64/llvm20/lib64/cmake/llvm), so trust
                # llvm-config over any assumed layout.
                if(_x2_rc EQUAL 0 AND _x2_major AND _x2_major GREATER_EQUAL 16
                   AND _x2_major LESS_EQUAL 20
                   AND EXISTS "${_x2_cd}/LLVMConfig.cmake"
                   AND _x2_major GREATER _x2_llvm_ver)
                    set(_x2_llvm_ver "${_x2_major}")
                    set(_x2_llvm_root "${_x2_p}")
                    set(_x2_llvm_cmakedir "${_x2_cd}")
                endif()
            endif()
        endforeach()

        if(_x2_llvm_root)
            message(STATUS "xchplot2:   pinning AdaptiveCpp to LLVM ${_x2_llvm_ver} at ${_x2_llvm_root}")
            set(LLVM_DIR "${_x2_llvm_cmakedir}" CACHE PATH
                "LLVM CMake package dir for AdaptiveCpp" FORCE)
            # AdaptiveCpp find_package(Clang)s too; leaving Clang_DIR unset
            # would let it resolve to the system clang's config and
            # re-introduce the very version skew we just removed.
            foreach(_x2_cl "${_x2_llvm_root}/lib64/cmake/clang"
                           "${_x2_llvm_root}/lib/cmake/clang")
                if(EXISTS "${_x2_cl}/ClangConfig.cmake")
                    set(Clang_DIR "${_x2_cl}" CACHE PATH
                        "Clang CMake package dir for AdaptiveCpp" FORCE)
                    break()
                endif()
            endforeach()
            set(ACPP_LLD_PATH "${_x2_llvm_root}/bin/ld.lld" CACHE FILEPATH
                "Path to ld.lld for AdaptiveCpp's compiler/CMakeLists" FORCE)
            message(STATUS "xchplot2:   ld.lld = ${_x2_llvm_root}/bin/ld.lld")

            # AdaptiveCpp hunts for clang's resource dir only under
            # ${LLVM_PREFIX_DIR}/{include,lib,lib64}/clang/<major>/include and
            # reports SEND_ERROR ("CLANG_INCLUDE_PATH does not exist") when every
            # hint misses. Fedora's compat clang answers /usr/lib/clang/20 —
            # outside the LLVM prefix altogether — so it always misses there.
            # Ask clang itself: -print-resource-dir names the directory that
            # holds include/, which is precisely what AdaptiveCpp computes as
            # FOUND_CLANG_INCLUDE_PATH/.. on the happy path.
            execute_process(
                COMMAND "${_x2_llvm_root}/bin/clang" -print-resource-dir
                OUTPUT_VARIABLE _x2_res OUTPUT_STRIP_TRAILING_WHITESPACE
                ERROR_QUIET RESULT_VARIABLE _x2_res_rc)
            if(_x2_res_rc EQUAL 0 AND _x2_res)
                # -print-resource-dir answers relative to bin/ with ../.. hops.
                file(REAL_PATH "${_x2_res}" _x2_res)
                if(EXISTS "${_x2_res}/include/__clang_cuda_runtime_wrapper.h")
                    set(CLANG_INCLUDE_PATH "${_x2_res}" CACHE PATH
                        "clang internal header dir for AdaptiveCpp" FORCE)
                    message(STATUS "xchplot2:   clang resource dir = ${_x2_res}")
                endif()
            endif()
        else()
            # Nothing usable. Report the system version we DID find, because
            # "install LLVM" is unhelpful advice to someone who already has
            # three of them — the useful fact is which one is missing what.
            execute_process(COMMAND llvm-config --version
                OUTPUT_VARIABLE _x2_sys_v OUTPUT_STRIP_TRAILING_WHITESPACE
                ERROR_QUIET)
            if(_x2_sys_v)
                set(_x2_sys_note "Your system LLVM is ${_x2_sys_v}, past AdaptiveCpp's cap of 20.\n")
            else()
                set(_x2_sys_note "")
            endif()
            message(FATAL_ERROR
                "xchplot2: AdaptiveCpp's FetchContent build needs an LLVM "
                "between 16 and 20 providing clang, ld.lld AND the CMake "
                "package files, all under one prefix. None was found.\n"
                "${_x2_sys_note}"
                "A partial install does not count: on Fedora the `llvm20` "
                "package ships only llvm-config — clang and ld.lld come "
                "from `clang20` and `lld20`.\n"
                "  Fedora/RHEL:    sudo dnf install llvm20 llvm20-devel clang20 clang20-devel lld20\n"
                "  Ubuntu/Debian:  sudo apt install llvm-20 llvm-20-dev clang-20 lld-20 libomp-20-dev\n"
                "  Arch/CachyOS:   sudo pacman -S base-devel llvm20 llvm20-libs clang20 lld20 openmp\n"
                "Better: scripts/install-deps.sh installs exactly that set and "
                "then builds AdaptiveCpp against it at /opt/adaptivecpp, which "
                "skips this 15-30 min FetchContent build entirely.\n"
                "Override the probe with -DLLVM_DIR=… -DACPP_LLD_PATH=….")
        endif()

        include(cmake/AdaptiveCppDependencies.cmake)
        xchplot2_check_adaptivecpp_dependencies("${_x2_llvm_root}" "${_x2_llvm_ver}")

        # AdaptiveCpp's HIP backend needs ockl.bc / ocml.bc to compile amdgcn
        # kernels, and hard-errors with "ROCm device library path not found"
        # when it can't locate them. It only checks a couple of spots and the
        # bitcode dir moved between ROCm versions, so probe the known ones
        # ourselves — scripts/install-deps.sh already does exactly this for
        # the pre-install path, and the FetchContent path was simply missing
        # it, which is why an AMD host got that error on a bare
        # `cargo install`. Harmless elsewhere: on a non-AMD box nothing
        # matches and nothing is set.
        # ROCM_DEVICE_LIBS_PATH is probed once near the top of this file — it
        # is needed for an already-installed AdaptiveCpp too, so it cannot
        # live in this branch.
        # AdaptiveCpp probes HIP before setting its /opt/rocm default;
        # Arch's hipcc is not on PATH until a new login shell.
        if(XCHPLOT2_HIP_RUNTIME_H AND NOT ROCM_PATH)
            get_filename_component(ROCM_PATH "${XCHPLOT2_HIP_RUNTIME_H}/.." ABSOLUTE)
        endif()

        # AdaptiveCpp does not export add_sycl_to_target from add_subdirectory.
        # Populate only, then use its normal standalone build/install flow.
        # The full-argument Populate form does not create a dummy package
        # redirect that would shadow the installed consumer config.
        include(FetchContent)
        FetchContent_Populate(
            adaptivecpp
            GIT_REPOSITORY https://github.com/AdaptiveCpp/AdaptiveCpp.git
            GIT_TAG        v25.10.0
            SOURCE_DIR    "${CMAKE_BINARY_DIR}/_deps/adaptivecpp-src"
            BINARY_DIR    "${CMAKE_BINARY_DIR}/_deps/adaptivecpp-build"
        )
        # Use the same patch checks as the dependency installer.
        find_package(Git REQUIRED)
        foreach(_x2_patch IN ITEMS adaptivecpp-level-zero-events.patch adaptivecpp-level-zero-event-lifetime.patch)
            set(_x2_patch_file "${CMAKE_CURRENT_SOURCE_DIR}/ci/release/${_x2_patch}")
            set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${_x2_patch_file}")
            execute_process(COMMAND "${GIT_EXECUTABLE}" apply --reverse --check "${_x2_patch_file}"
                WORKING_DIRECTORY "${adaptivecpp_SOURCE_DIR}" RESULT_VARIABLE _x2_needs_patch ERROR_QUIET)
            if(_x2_needs_patch)
                execute_process(COMMAND "${GIT_EXECUTABLE}" apply "${_x2_patch_file}"
                    WORKING_DIRECTORY "${adaptivecpp_SOURCE_DIR}" COMMAND_ERROR_IS_FATAL ANY)
            endif()
        endforeach()
        set(_x2_acpp_prefix "$ENV{ACPP_PREFIX}")
        if(NOT _x2_acpp_prefix)
            set(_x2_acpp_prefix "$ENV{HOME}/.local")
        endif()
        set(_x2_acpp_flags
            "-DCMAKE_INSTALL_PREFIX=${_x2_acpp_prefix}"
            "-DCMAKE_C_COMPILER=${_x2_llvm_root}/bin/clang"
            "-DCMAKE_CXX_COMPILER=${_x2_llvm_root}/bin/clang++"
            "-DLLVM_DIR=${LLVM_DIR}" "-DClang_DIR=${Clang_DIR}"
            "-DACPP_LLD_PATH=${ACPP_LLD_PATH}" "-DCLANG_INCLUDE_PATH=${CLANG_INCLUDE_PATH}")
        foreach(_x2_var ROCM_PATH ROCM_DEVICE_LIBS_PATH WITH_LEVEL_ZERO_BACKEND)
            if(DEFINED ${_x2_var})
                list(APPEND _x2_acpp_flags "-D${_x2_var}=${${_x2_var}}")
            endif()
        endforeach()
        if(CUDAToolkit_ROOT)
            list(APPEND _x2_acpp_flags "-DCUDA_TOOLKIT_ROOT_DIR=${CUDAToolkit_ROOT}")
        elseif(XCHPLOT2_HIP_RUNTIME_H)
            list(APPEND _x2_acpp_flags -DCMAKE_DISABLE_FIND_PACKAGE_CUDA=TRUE)
        endif()
        execute_process(COMMAND "${CMAKE_COMMAND}"
            -S "${adaptivecpp_SOURCE_DIR}" -B "${adaptivecpp_BINARY_DIR}" -G Ninja
            -DCMAKE_BUILD_TYPE=Release ${_x2_acpp_flags}
            COMMAND_ERROR_IS_FATAL ANY)
        set(_x2_build_parallel --parallel)
        if(NOT "$ENV{CMAKE_BUILD_PARALLEL_LEVEL}" STREQUAL "")
            list(APPEND _x2_build_parallel "$ENV{CMAKE_BUILD_PARALLEL_LEVEL}")
        endif()
        execute_process(COMMAND "${CMAKE_COMMAND}" --build "${adaptivecpp_BINARY_DIR}" ${_x2_build_parallel}
            COMMAND_ERROR_IS_FATAL ANY)
        execute_process(COMMAND "${CMAKE_COMMAND}" --install "${adaptivecpp_BINARY_DIR}"
            COMMAND_ERROR_IS_FATAL ANY)
        if(WITH_LEVEL_ZERO_BACKEND)
            execute_process(COMMAND "${CMAKE_COMMAND}" --build "${adaptivecpp_BINARY_DIR}"
                --target InstallLLVMSpirvTranslator COMMAND_ERROR_IS_FATAL ANY)
        endif()
        find_package(AdaptiveCpp REQUIRED PATHS "${_x2_acpp_prefix}" NO_DEFAULT_PATH)
    else()
        message(FATAL_ERROR
            "xchplot2: AdaptiveCpp not found. Install it via scripts/install-deps.sh, "
            "use the Containerfile, or re-run with -DXCHPLOT2_FETCH_ADAPTIVECPP=ON.")
    endif()
endif()

# Wrap add_sycl_to_target so per-target SYCL compile settings attach to the
# one call that defines a SYCL target, and a target added later can't quietly
# miss them. Right now that means the ROCm device-lib path: on a hip:* AOT
# target acpp hands the TUs to clang for real amdgcn codegen, and clang looks
# under its built-in --rocm-path default of /opt/rocm, which a distro-packaged
# ROCm doesn't use (Fedora keeps it under /usr/lib64/rocm). Without the flag
# clang fails every SYCL TU with "cannot find ROCm device library" even though
# AdaptiveCpp itself built fine — it was told the path at ITS configure time;
# clang compiling OUR code was not.
#
# Only for hip:*: on generic SSCP no amdgcn codegen happens at build time, the
# JIT resolves device libs at runtime through AdaptiveCpp's own configuration,
# and the flag would just draw an unused-argument warning on every TU.
function(x2_add_sycl_to_target)
    cmake_parse_arguments(_X2_SYCL "" "TARGET" "SOURCES" ${ARGN})
    add_sycl_to_target(TARGET ${_X2_SYCL_TARGET} SOURCES ${_X2_SYCL_SOURCES})
    if(ACPP_TARGETS MATCHES "hip" AND ROCM_DEVICE_LIBS_PATH)
        target_compile_options(${_X2_SYCL_TARGET} PRIVATE
            "--rocm-device-lib-path=${ROCM_DEVICE_LIBS_PATH}")
    endif()
endfunction()

# Export the AdaptiveCpp lib directory to a file so build.rs knows where
# to add -L for libacpp-rt / libacpp-common at link time. Without this,
# the Rust binary fails to link on machines where AdaptiveCpp lives
# anywhere other than /opt/adaptivecpp or /usr/local, including the
# automatic per-user install to ~/.local.
set(_xchplot2_acpp_lib_dir "")
if(TARGET acpp-rt)
    # Parent-provided target: ask CMake where it'll land.
    set(_xchplot2_acpp_lib_dir "$<TARGET_FILE_DIR:acpp-rt>")
elseif(AdaptiveCpp_DIR)
    # Installed AdaptiveCpp: AdaptiveCpp_DIR is <prefix>/lib/cmake/AdaptiveCpp,
    # so two parent dirs up gives <prefix>/lib.
    get_filename_component(_xchplot2_acpp_cmake_root "${AdaptiveCpp_DIR}" DIRECTORY)
    get_filename_component(_xchplot2_acpp_lib_dir    "${_xchplot2_acpp_cmake_root}" DIRECTORY)
endif()
if(_xchplot2_acpp_lib_dir)
    file(GENERATE OUTPUT "${CMAKE_BINARY_DIR}/acpp-prefix.txt"
                  CONTENT "${_xchplot2_acpp_lib_dir}\n")
    message(STATUS "xchplot2: AdaptiveCpp lib dir = ${_xchplot2_acpp_lib_dir}")
endif()

# Embed runtime library paths so binaries built via plain `cmake` (parity
# tests, dev rebuilds, anything not invoked through cargo+build.rs) can
# locate AdaptiveCpp's runtime lib + ROCm's libamdhip64.so without an
# external LD_LIBRARY_PATH. build.rs sets the same rpaths via
# rustc-link-arg for the cargo path, so this is idempotent for the
# production binary. Without this, a fresh `cmake -B build && cmake
# --build build --target sycl_t1_parity` produces a binary that throws
# "No matching device" at SYCL queue construction because
# librt-backend-hip.so can't dynamically link libamdhip64.so.
#
# A parent-provided target leaves _xchplot2_acpp_lib_dir as a generator
# expression ("$<TARGET_FILE_DIR:acpp-rt>") which can't go into the
# RPATH variables at config time — CMake's BUILD_WITH_INSTALL_RPATH=OFF
# default already handles in-tree targets in that case.
if(_xchplot2_acpp_lib_dir AND NOT _xchplot2_acpp_lib_dir MATCHES "\\$<")
    list(APPEND CMAKE_BUILD_RPATH   "${_xchplot2_acpp_lib_dir}")
    list(APPEND CMAKE_INSTALL_RPATH "${_xchplot2_acpp_lib_dir}")
endif()
if(XCHPLOT2_HIP_RUNTIME_H)
    get_filename_component(_xchplot2_rocm_root "${XCHPLOT2_HIP_RUNTIME_H}/.." ABSOLUTE)
    # AMD's installer keeps the runtime in <root>/lib; multilib distros package
    # it in lib64. Fedora's rocm-hip ships /usr/lib64/libamdhip64.so, and its
    # headers put XCHPLOT2_HIP_RUNTIME_H at /usr/include, so <root>/lib resolves
    # to /usr/lib — the wrong directory. Ask for the library rather than
    # assuming the suffix: the hardcoded path both embedded a useless rpath and
    # skipped the direct link below (see why that matters there).
    find_library(XCHPLOT2_AMDHIP64 amdhip64
                 HINTS "${_xchplot2_rocm_root}" ENV ROCM_PATH /opt/rocm
                 PATH_SUFFIXES lib64 lib)
    if(XCHPLOT2_AMDHIP64)
        get_filename_component(_xchplot2_rocm_libdir "${XCHPLOT2_AMDHIP64}" DIRECTORY)
    else()
        set(_xchplot2_rocm_libdir "${_xchplot2_rocm_root}/lib")
    endif()
    list(APPEND CMAKE_BUILD_RPATH   "${_xchplot2_rocm_libdir}")
    list(APPEND CMAKE_INSTALL_RPATH "${_xchplot2_rocm_libdir}")
    message(STATUS "xchplot2: embedded rpath includes ${_xchplot2_rocm_libdir}")

    # Direct-link libamdhip64 so AdaptiveCpp's runtime-dlopen'd HIP
    # backend (librt-backend-hip.so) finds the library already loaded
    # in the process address space. dlopen of a backend's transitive
    # deps doesn't consult the calling binary's RUNPATH on glibc —
    # without this explicit link, ROCm silently fails to initialise
    # and AdaptiveCpp's default selector falls through to its OpenMP
    # host device. The fall-through makes hellosycl / sycl_t1_parity
    # report "ALL OK" while having executed entirely on CPU. Mirrors the
    # HIP runtime link in build.rs for the cargo build path.
    # It is also what puts the HIP runtime on the link line for targets that
    # merely consume libpos2_gpu.a rather than compiling SYCL themselves: with
    # a hip:gfx* AOT target those objects carry hipLaunchKernel /
    # __hipRegisterFatBinary, and tools/xchplot2 failed to link outright when
    # this was skipped.
    if(XCHPLOT2_AMDHIP64)
        if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
            # SSCP has no host-side HIP references, so --as-needed can drop
            # even a full library path. Keep the runtime in DT_NEEDED, as
            # Cargo does, before AdaptiveCpp loads its backend plugins.
            link_libraries("-Wl,--no-as-needed" "${XCHPLOT2_AMDHIP64}" "-Wl,--as-needed")
        else()
            link_libraries("${XCHPLOT2_AMDHIP64}")
        endif()
        message(STATUS "xchplot2: link_libraries(${XCHPLOT2_AMDHIP64}) — "
                       "AdaptiveCpp HIP backend will find ROCm at runtime")
    else()
        message(WARNING
            "xchplot2: ROCm headers found at ${XCHPLOT2_HIP_RUNTIME_H} but "
            "libamdhip64 was not. Install your distro's HIP runtime (Fedora: "
            "rocm-hip), or pass -DXCHPLOT2_AMDHIP64=/path/to/libamdhip64.so. "
            "Without it a hip:gfx* build fails to link, and a generic SSCP "
            "build silently falls through to the OpenMP host device.")
    endif()
endif()

# pos2-chip dependency.
#
# Default behavior: FetchContent auto-clones Chia-Network/pos2-chip into
# third_party/pos2-chip at configure time, pinned to a specific commit.
# We use FetchContent rather than `git submodule` because pos2-gpu was
# created with SHA-256 object format and the upstream pos2-chip repo
# uses SHA-1 — git refuses to mix the two within a submodule.
#
# Devs hacking on pos2-chip locally can override the default by passing
# -DPOS2_CHIP_DIR=/abs/path/to/pos2-chip on the cmake command line; the
# fetch is then skipped entirely.
# In-tree default. Override on the command line with
# -DPOS2_CHIP_GIT_TAG=<sha> (the cache entry created by -D sticks across
# reconfigures). We deliberately do NOT use `set(... CACHE STRING)` here:
# CACHE STRING is no-op when the cache already has a value, so editing this
# line and reconfiguring an existing build/ dir would silently keep the OLD
# pin. The `if(NOT DEFINED ...)` guard lets a plain edit take effect on
# reconfigure while still honouring user -D overrides.
if(NOT DEFINED POS2_CHIP_GIT_TAG)
    set(POS2_CHIP_GIT_TAG "077c692b51a32cde748e6a8f1ccefe5354c81fa8")
endif()

if(NOT DEFINED POS2_CHIP_DIR)
    include(FetchContent)
    FetchContent_Declare(
        pos2_chip
        GIT_REPOSITORY https://github.com/Chia-Network/pos2-chip
        GIT_TAG        ${POS2_CHIP_GIT_TAG}
        SOURCE_DIR     "${CMAKE_SOURCE_DIR}/third_party/pos2-chip"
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

# Header-only pos2-chip include surface
# Keep the upstream checkout intact. Its solver treats a statistical candidate
# estimate as a hard cap; apply the growing-buffer fix to a build-local copy.
set(_pos2_solver_dir "${CMAKE_CURRENT_BINARY_DIR}/pos2-solver")
foreach(_header Solver.hpp ParallelRadixSort.hpp ProofSolverTimings.hpp)
    configure_file("${POS2_CHIP_DIR}/src/solve/${_header}"
                   "${_pos2_solver_dir}/solve/${_header}" COPYONLY)
endforeach()
find_package(Git REQUIRED)
# Keep git apply in the copied header trees. Finding the source repository
# through a parent directory can silently skip these build-local patch paths.
# Remove an unused ARM header that collides with NVCC and enable MSVC ARM64 AES.
# Relative includes require one complete header tree, without mixed originals.
if(CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64|arm64|ARM64")
    file(COPY "${POS2_CHIP_DIR}/src/" DESTINATION "${_pos2_solver_dir}")
    execute_process(COMMAND "${CMAKE_COMMAND}" -E env --unset=GIT_DIR --unset=GIT_WORK_TREE
        "GIT_CEILING_DIRECTORIES=${CMAKE_CURRENT_BINARY_DIR}"
        "${GIT_EXECUTABLE}" apply --ignore-space-change
        "${CMAKE_CURRENT_SOURCE_DIR}/contrib/pos2-arm-cuda.patch"
        WORKING_DIRECTORY "${_pos2_solver_dir}" COMMAND_ERROR_IS_FATAL ANY)
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
        "${CMAKE_CURRENT_SOURCE_DIR}/contrib/pos2-arm-cuda.patch")
endif()
# CCCL 2.x uses long2 for 64-bit PTX operands; Windows long is only 32 bits.
# Backport NVIDIA's fix to a build-local header, as with the solver below.
if(WIN32 AND XCHPLOT2_BUILD_CUDA)
    set(_cccl_header_name "cuda/__ptx/instructions/generated/clusterlaunchcontrol.h")
    find_file(_cccl_header "${_cccl_header_name}"
        PATHS ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES} NO_DEFAULT_PATH NO_CACHE)
    if(_cccl_header)
        file(READ "${_cccl_header}" _cccl_text)
        if(_cccl_text MATCHES "reinterpret_cast<long2")
            message(STATUS "Applying CCCL Windows PTX operand fix")
            set(_cccl_dir "${CMAKE_CURRENT_BINARY_DIR}/cccl-windows")
            configure_file("${_cccl_header}" "${_cccl_dir}/${_cccl_header_name}" COPYONLY)
            execute_process(
                COMMAND "${CMAKE_COMMAND}" -E env --unset=GIT_DIR --unset=GIT_WORK_TREE
                    "GIT_CEILING_DIRECTORIES=${CMAKE_CURRENT_BINARY_DIR}"
                    "${GIT_EXECUTABLE}" apply --ignore-space-change
                    "${CMAKE_CURRENT_SOURCE_DIR}/contrib/cccl-windows-ptx.patch"
                WORKING_DIRECTORY "${_cccl_dir}"
                RESULT_VARIABLE _cccl_patch_result ERROR_VARIABLE _cccl_patch_error)
            if(NOT _cccl_patch_result EQUAL 0)
                message(FATAL_ERROR "CCCL Windows PTX patch failed: ${_cccl_patch_error}")
            endif()
            set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
                "${CMAKE_CURRENT_SOURCE_DIR}/contrib/cccl-windows-ptx.patch")
            include_directories(BEFORE "${_cccl_dir}")
            set(_cccl_patch_applied TRUE)
        endif()
    endif()
endif()
if(XCHPLOT2_BUILD_CUDA)
    # CCCL 2.8 omits a macro needed by CUDA 12.9's complete ARM GPU target list.
    set(_cccl_header_name "cuda/std/__cccl/preprocessor.h")
    find_file(_cccl_arch_header "${_cccl_header_name}"
        PATHS ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES} NO_DEFAULT_PATH NO_CACHE)
    if(_cccl_arch_header)
        file(READ "${_cccl_arch_header}" _cccl_text)
        if(_cccl_text MATCHES "#define _CCCL_PP_SPLICE_WITH_IMPL21" AND
           NOT _cccl_text MATCHES "#define _CCCL_PP_SPLICE_WITH_IMPL20")
            message(STATUS "Applying CCCL GPU architecture list fix")
            set(_cccl_dir "${CMAKE_CURRENT_BINARY_DIR}/cccl-arch-list")
            configure_file("${_cccl_arch_header}" "${_cccl_dir}/${_cccl_header_name}" COPYONLY)
            execute_process(
                COMMAND "${CMAKE_COMMAND}" -E env --unset=GIT_DIR --unset=GIT_WORK_TREE
                    "GIT_CEILING_DIRECTORIES=${CMAKE_CURRENT_BINARY_DIR}"
                    "${GIT_EXECUTABLE}" apply --ignore-space-change
                    "${CMAKE_CURRENT_SOURCE_DIR}/contrib/cccl-arch-list.patch"
                WORKING_DIRECTORY "${_cccl_dir}"
                RESULT_VARIABLE _cccl_patch_result ERROR_VARIABLE _cccl_patch_error)
            if(NOT _cccl_patch_result EQUAL 0)
                message(FATAL_ERROR "CCCL architecture list patch failed: ${_cccl_patch_error}")
            endif()
            set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
                "${CMAKE_CURRENT_SOURCE_DIR}/contrib/cccl-arch-list.patch")
            include_directories(BEFORE "${_cccl_dir}")
            set(_cccl_arch_patch_applied TRUE)
        endif()
    endif()
endif()
foreach(_solver_patch pos2-solver-candidates.patch pos2-solver-thread-limit.patch)
    execute_process(
        COMMAND "${CMAKE_COMMAND}" -E env --unset=GIT_DIR --unset=GIT_WORK_TREE
            "GIT_CEILING_DIRECTORIES=${CMAKE_CURRENT_BINARY_DIR}"
            "${GIT_EXECUTABLE}" apply --ignore-space-change "${CMAKE_CURRENT_SOURCE_DIR}/contrib/${_solver_patch}"
        WORKING_DIRECTORY "${_pos2_solver_dir}"
        RESULT_VARIABLE _solver_patch_result
        ERROR_VARIABLE _solver_patch_error)
    if(NOT _solver_patch_result EQUAL 0)
        message(FATAL_ERROR "pos2-chip solver patch failed: ${_solver_patch_error}")
    endif()
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
        "${CMAKE_CURRENT_SOURCE_DIR}/contrib/${_solver_patch}")
endforeach()
add_library(pos2_sha256 STATIC "${POS2_CHIP_DIR}/src/pos/sha/sha256.c")
add_library(pos2_chip_headers INTERFACE)
target_include_directories(pos2_chip_headers INTERFACE
    "${_pos2_solver_dir}"
    "${POS2_CHIP_DIR}/src"
)
target_link_libraries(pos2_chip_headers INTERFACE fse pos2_sha256)
# Match pos2-chip's CPU AES build flags so its AesHash compiles in CPU TUs.
if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
    if(WIN32)
        target_compile_options(pos2_chip_headers INTERFACE
            "$<$<COMPILE_LANGUAGE:C,CXX>:-maes;-msse4.1;-mssse3;-msse2>")
    else()
        target_compile_options(pos2_chip_headers INTERFACE -maes -msse4.1 -mssse3 -msse2)
    endif()
elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64|arm64|ARM64")
    if(WIN32)
        target_compile_options(pos2_chip_headers INTERFACE
            "$<$<COMPILE_LANGUAGE:C,CXX>:-march=armv8-a+crypto>")
    else()
        target_compile_options(pos2_chip_headers INTERFACE -march=armv8-a+crypto)
    endif()
endif()

# Shared GPU support library (kernels). AesGpu.cu MUST come first — it
# owns the constant-memory T-tables that all later kernels reference.
# All backend-dispatched wrapper TUs (T*OffsetsSycl.cpp, PipelineKernelsSycl.cpp)
# go through AdaptiveCpp via add_sycl_to_target below.
set(POS2_GPU_SYCL_SRC
    src/gpu/SyclBackend.cpp
    src/gpu/T1OffsetsSycl.cpp
    src/gpu/T2OffsetsSycl.cpp
    src/gpu/T3OffsetsSycl.cpp
    src/gpu/PipelineKernelsSycl.cpp
    src/gpu/TwoLevelSortSycl.cpp
    src/gpu/StreamingPartitionSycl.cpp
    src/gpu/XsKernel.cpp
    src/gpu/XsKernelsSycl.cpp
    src/gpu/T1Kernel.cpp
    src/gpu/T2Kernel.cpp
    src/gpu/T3Kernel.cpp
    src/host/GpuBufferPool.cpp
    src/host/GpuPipeline.cpp
    src/host/HostPinnedPool.cpp
    # P1 host-RAM disk-offload: GpuPipeline.cpp's h_t1_meta spill path
    # consumes TempFile, so it must live in this (lowest-level) archive.
    # pos2_gpu_host still gets it transitively via its pos2_gpu dep.
    src/host/TempFile.cpp)

# Sort path: SortSycl.cpp (hand-rolled LSD radix in pure SYCL) is now
# always compiled — it's the runtime fallback for non-CUDA backends on
# dual-toolchain builds, and the only path on AMD-only / Intel-only /
# CPU builds. SortDispatch.cpp picks at runtime based on the queue's
# device backend (sycl::backend::cuda → _cub variant; everything else →
# _sycl variant). When BUILD_CUDA=OFF, the dispatcher's CUB branch is
# compiled out and reduces to a single tail call into SortSycl.cpp.
list(APPEND POS2_GPU_SYCL_SRC
    src/gpu/SortSycl.cpp
    src/gpu/SortDispatch.cpp
    src/gpu/SortDistributed.cpp
    src/gpu/SortDistributedPeer.cpp
    src/gpu/SyclDeviceList.cpp)

if(XCHPLOT2_BUILD_CUDA)
    set(POS2_GPU_CUDA_SRC
        src/gpu/AesGpu.cu
        src/gpu/AesGpuBitsliced.cu
        src/gpu/DeviceMemCuda.cu
        src/gpu/SortCuda.cu)
    # SortSyclCub.cpp is the SYCL-typed adapter that bridges
    # sycl::queue → CUB. SortCuda.cu used to provide the SYCL-typed
    # entry points itself, but mixing nvcc + <sycl/sycl.hpp> in one
    # TU drags AdaptiveCpp's libkernel half.hpp into the legacy CUDA
    # arm of __acpp_backend_switch — a path AdaptiveCpp doesn't
    # support. Splitting the SYCL surface into this acpp-compiled
    # adapter (does q.wait()) and a pure-CUDA cub_sort_* in
    # SortCuda.cu (does the work + cudaStreamSync) keeps each
    # compiler in its lane.
    list(APPEND POS2_GPU_SYCL_SRC
        src/gpu/SortSyclCub.cpp)
else()
    set(POS2_GPU_CUDA_SRC)
endif()

# CUDA OBJECT library: compiled once, referenced via $<TARGET_OBJECTS:>
# from each consuming target EXACTLY ONCE. The earlier design tried to
# put the .o files in BOTH pos2_gpu (STATIC) AND xchplot2_cli for hash
# matching, but nvlink's device-link step at xchplot2_cli archive
# creation refuses the duplicate kAesT0..3 / kernel definitions:
#
#   nvlink error : Multiple definition of '_ZN7pos2gpu6kAesT0E' in
#       'libpos2_gpu.a:AesGpu.cu.o', first defined in
#       'CMakeFiles/pos2_gpu_cuda_obj.dir/src/gpu/AesGpu.cu.o'
#
# (--allow-multiple-definition is a host-linker flag — nvlink doesn't
# honour it.) So the .o files now live exclusively in xchplot2_cli for
# the cargo install path, and each parity test adds them explicitly
# below — pos2_gpu STATIC carries only the SYCL .cpp sources.
if(XCHPLOT2_BUILD_CUDA)
    add_library(pos2_gpu_cuda_obj OBJECT ${POS2_GPU_CUDA_SRC})
    target_include_directories(pos2_gpu_cuda_obj PRIVATE src)
    target_link_libraries(pos2_gpu_cuda_obj PRIVATE pos2_chip_headers)
    target_compile_features(pos2_gpu_cuda_obj PRIVATE cxx_std_20)
    set_target_properties(pos2_gpu_cuda_obj PROPERTIES POSITION_INDEPENDENT_CODE ON)
    # Explicit optimization level, mirroring the SYCL target below.
    # build.rs pins CMAKE_BUILD_TYPE=Release (which already implies
    # -O3 -DNDEBUG via CMAKE_CUDA_FLAGS_RELEASE), but a manual
    # RelWithDebInfo / unspecified-config build would otherwise ship
    # unoptimized AES-heavy kernels with no warning.
    target_compile_options(pos2_gpu_cuda_obj PRIVATE
        $<$<CONFIG:Release>:-O3>
        $<$<CONFIG:RelWithDebInfo>:-O2>
        $<$<CONFIG:MinSizeRel>:-Os>)
    if(XCHPLOT2_INSTRUMENT_MATCH)
        target_compile_definitions(pos2_gpu_cuda_obj PRIVATE XCHPLOT2_INSTRUMENT_MATCH=1)
    endif()
endif()

add_library(pos2_gpu STATIC
    ${POS2_GPU_SYCL_SRC}
)
target_include_directories(pos2_gpu PUBLIC
    src
)
target_link_libraries(pos2_gpu PUBLIC pos2_chip_headers)
target_compile_features(pos2_gpu PUBLIC cxx_std_20)
if(WIN32)
    find_path(XCHPLOT2_WINDOWS_HIP_INCLUDE hip/hip_runtime_api.h HINTS ENV HIP_PATH PATH_SUFFIXES include)
    include(CheckCXXSourceCompiles)
    check_cxx_source_compiles("#include <dxcore_interface.h>
        int main() { return int(DXCoreAdapterState::AdapterMemoryUsageBytes); }" XCHPLOT2_DXCORE_MEMORY)
    if(XCHPLOT2_DXCORE_MEMORY)
        target_sources(pos2_gpu PRIVATE src/host/WindowsHipBudget.cpp)
        target_compile_definitions(pos2_gpu PRIVATE XCHPLOT2_DXCORE_MEMORY=1)
    endif()
    if(XCHPLOT2_WINDOWS_HIP_INCLUDE AND XCHPLOT2_DXCORE_MEMORY)
        # The versioned HIP properties type is used in this host-only source, away from CUDA headers.
        set_source_files_properties(src/host/WindowsHipBudget.cpp PROPERTIES
            INCLUDE_DIRECTORIES "${XCHPLOT2_WINDOWS_HIP_INCLUDE}" COMPILE_DEFINITIONS "__HIP_PLATFORM_AMD__=1")
        target_compile_definitions(pos2_gpu PRIVATE XCHPLOT2_WINDOWS_HIP_BUDGET=1)
    endif()
endif()
if(XCHPLOT2_INSTRUMENT_MATCH)
    target_compile_definitions(pos2_gpu PUBLIC XCHPLOT2_INSTRUMENT_MATCH=1)
endif()
# Marker for SortDispatch.cpp: gates whether the runtime backend
# dispatcher includes the CUB branch. Defined when SortSyclCub.cpp +
# SortCuda.cu are linked (BUILD_CUDA=ON); undefined on AMD-only /
# Intel-only / CPU builds, in which case the dispatcher reduces to a
# single tail call into SortSycl.cpp.
if(XCHPLOT2_BUILD_CUDA)
    target_compile_definitions(pos2_gpu PUBLIC XCHPLOT2_HAVE_CUB=1)
endif()
x2_add_sycl_to_target(TARGET pos2_gpu SOURCES ${POS2_GPU_SYCL_SRC})

# AdaptiveCpp's acpp driver doesn't auto-propagate CMake's standard
# CMAKE_CXX_FLAGS_RELEASE (-O3 -DNDEBUG) into the SYCL compile step.
# Without an explicit -O flag, acpp warns "No optimization flag was
# given, optimizations are disabled by default" and the AES-heavy SYCL
# kernels (Xs gen, T*match) compile at -O0, which is dramatically
# slower on amdgcn (Xs gen alone was 200 ms / ~25% of wall on RX 6700
# XT before this fix).
#
# Earlier apparent optimization failures were traced to kernels built
# for the wrong AMD ISA.
target_compile_options(pos2_gpu PRIVATE
    $<$<CONFIG:Release>:-O3>
    $<$<CONFIG:RelWithDebInfo>:-O2>
    $<$<CONFIG:MinSizeRel>:-Os>)

# The SYCL TUs include CUDA headers (cuda_fp16.h, transitively cuda_runtime.h
# from the kernel-wrapper headers) on both the CUDA and non-CUDA paths
# (slice 17 will lift the CUDA-type dependencies out of the public API).
# On the CUDA build we already have CMAKE_CUDA_COMPILER. On the non-CUDA
# build we need to locate the CUDA Toolkit headers via find_package
# (CUDAToolkit) — which does NOT require enable_language(CUDA).
if(XCHPLOT2_BUILD_CUDA)
    get_filename_component(_xchplot2_cuda_bin ${CMAKE_CUDA_COMPILER} DIRECTORY)
    get_filename_component(_xchplot2_cuda_root ${_xchplot2_cuda_bin} DIRECTORY)
    set(_xchplot2_cuda_include "${_xchplot2_cuda_root}/include")
else()
    find_package(CUDAToolkit QUIET)
    if(CUDAToolkit_INCLUDE_DIRS)
        set(_xchplot2_cuda_include ${CUDAToolkit_INCLUDE_DIRS})
    else()
        # Last-resort guess; matches Arch / CachyOS layout.
        set(_xchplot2_cuda_include "/opt/cuda/include")
    endif()
endif()
target_include_directories(pos2_gpu PRIVATE ${_xchplot2_cuda_include})

# Keep native SDK headers out of the SYCL translation units. Both probes are optional.
target_sources(pos2_gpu PRIVATE src/gpu/NativeGpuMemory.cpp)
find_path(XCHPLOT2_MEMORY_CUDA_INCLUDE cuda.h HINTS ${CUDAToolkit_INCLUDE_DIRS} ENV CUDA_PATH
    PATHS /usr/local/cuda /opt/cuda PATH_SUFFIXES include)
if(XCHPLOT2_MEMORY_CUDA_INCLUDE)
    set_property(SOURCE src/gpu/NativeGpuMemory.cpp APPEND PROPERTY
        INCLUDE_DIRECTORIES "${XCHPLOT2_MEMORY_CUDA_INCLUDE}")
    set_property(SOURCE src/gpu/NativeGpuMemory.cpp APPEND PROPERTY
        COMPILE_DEFINITIONS XCHPLOT2_MEMORY_CUDA=1)
endif()
find_path(XCHPLOT2_MEMORY_HIP_INCLUDE hip/hip_runtime_api.h
    HINTS ${XCHPLOT2_HIP_RUNTIME_H} ${XCHPLOT2_WINDOWS_HIP_INCLUDE} ENV HIP_PATH ENV ROCM_PATH
    PATHS /opt/rocm PATH_SUFFIXES include)
if(XCHPLOT2_MEMORY_HIP_INCLUDE)
    set_property(SOURCE src/gpu/NativeGpuMemory.cpp APPEND PROPERTY
        INCLUDE_DIRECTORIES "${XCHPLOT2_MEMORY_HIP_INCLUDE}")
    set_property(SOURCE src/gpu/NativeGpuMemory.cpp APPEND PROPERTY
        COMPILE_DEFINITIONS XCHPLOT2_MEMORY_HIP=1 __HIP_PLATFORM_AMD__=1)
endif()

if(XCHPLOT2_BUILD_CUDA)
    # OBJECT lib doesn't inherit pos2_gpu's PUBLIC includes via
    # $<TARGET_OBJECTS:> (only the .o files travel), so propagate the
    # CUDA include path explicitly. Mirrors the line above for pos2_gpu.
    target_include_directories(pos2_gpu_cuda_obj PRIVATE ${_xchplot2_cuda_include})
endif()

# Slice 17 removed the last SYCL-TU reference to a cudart *function* — only
# cuda* types survive (used for API compatibility), and types don't require
# a link against libcudart.so. On the NVIDIA build path the nvcc-compiled
# TUs (AesGpu.cu, SortCuda.cu, AesGpuBitsliced.cu) bring in cudart
# automatically. On non-NVIDIA builds cudart isn't needed at all.
# Now that the kernel-wrapper headers (T*Offsets.cuh, PipelineKernels.cuh,
# T*Kernel.cuh, XsKernel.cuh) take sycl::queue&, every TU that includes them
# needs sycl/sycl.hpp on its include path — including the parity tests
# compiled by nvcc. Make AdaptiveCpp's include dir PUBLIC so it propagates.
get_filename_component(_xchplot2_acpp_cmake_dir
    "${AdaptiveCpp_DIR}" DIRECTORY)  # /opt/adaptivecpp/lib/cmake/AdaptiveCpp/.. = /opt/adaptivecpp/lib/cmake
get_filename_component(_xchplot2_acpp_lib_dir
    "${_xchplot2_acpp_cmake_dir}" DIRECTORY)  # /opt/adaptivecpp/lib
get_filename_component(_xchplot2_acpp_root
    "${_xchplot2_acpp_lib_dir}" DIRECTORY)  # /opt/adaptivecpp
target_include_directories(pos2_gpu PUBLIC
    ${_xchplot2_acpp_root}/include
    ${_xchplot2_acpp_root}/include/AdaptiveCpp)
if(XCHPLOT2_BUILD_CUDA)
    # Same reasoning as the CUDA include above — propagate AdaptiveCpp's
    # include dir to the OBJECT lib explicitly so its .cu TUs see the
    # kernel-wrapper headers (T*Offsets.cuh / PipelineKernels.cuh / ...)
    # that pull in sycl/sycl.hpp.
    target_include_directories(pos2_gpu_cuda_obj PRIVATE
        ${_xchplot2_acpp_root}/include
        ${_xchplot2_acpp_root}/include/AdaptiveCpp)
endif()

set_target_properties(pos2_gpu PROPERTIES
    POSITION_INDEPENDENT_CODE ON
    # No CUDA .o files in this archive (they live in pos2_gpu_cuda_obj
    # OBJECT lib and are added explicitly to each leaf consumer), so
    # device-symbol resolution doesn't apply here. CUDA_RESOLVE_DEVICE_SYMBOLS
    # is left explicitly OFF for clarity and to defend against any future
    # CUDA TU getting added to pos2_gpu's source list.
    CUDA_RESOLVE_DEVICE_SYMBOLS OFF
)

# Host orchestration (no CUDA code, just thin wrappers).
# PlotFileWriterParallel is the SOLE TU pulling in pos2-chip's plot/PlotFile.hpp
# + pos/ProofParams.hpp chain. Keeping it in one .cpp avoids multiple-definition
# link errors caused by non-inline soft_aesenc/soft_aesdec in pos2-chip headers.
add_library(pos2_gpu_host STATIC
    src/host/GpuPlotter.cpp
    src/host/PlotFileWriterParallel.cpp
    src/host/BatchManifest.cpp
    src/host/BatchPlotter.cpp
    # Pure integer policy, no SYCL/CUDA/device probe — see the header. Kept a
    # separate TU so host_spill_policy_test can link it on its own.
    src/host/HostRamPolicy.cpp
    src/host/CpuPlotter.cpp
    src/host/NumaTopology.cpp
    src/host/Cancel.cpp
    src/host/ConfigFile.cpp
    src/host/MultiGpuPlotPipeline.cpp
    src/host/MultiGpuPipelineParallel.cpp
    # TempFile.cpp moved to pos2_gpu (POS2_GPU_SYCL_SRC) — see note there.
)
target_include_directories(pos2_gpu_host PUBLIC src)
target_link_libraries(pos2_gpu_host PUBLIC pos2_chip_headers pos2_gpu)
if(WIN32)
    # Use AdaptiveCpp's SYCL mode for host orchestration that includes its headers.
    # Plain Clang instantiates the unsupported fallback host builtins instead.
    get_target_property(_xchplot2_host_sources pos2_gpu_host SOURCES)
    x2_add_sycl_to_target(TARGET pos2_gpu_host SOURCES ${_xchplot2_host_sources})
endif()

# ----------------------------------------------------------------------------
# pos2_keygen — Rust staticlib that wraps chia-rs (BLS + compute_plot_id_v2)
# so the standalone plotter can derive v2 plot_ids + memos without the chia
# Python toolchain.
#
# Built via cargo in keygen-rs/. We shell out to cargo from a custom_command
# rather than taking the Corrosion dependency, to keep the build system
# self-contained.
# ----------------------------------------------------------------------------
set(POS2_KEYGEN_CRATE_DIR "${CMAKE_SOURCE_DIR}/keygen-rs")
set(POS2_KEYGEN_TARGET_DIR "${CMAKE_BINARY_DIR}/keygen-rs-target")
set(POS2_KEYGEN_STATIC_LIB "${POS2_KEYGEN_TARGET_DIR}/release/${CMAKE_STATIC_LIBRARY_PREFIX}pos2_keygen${CMAKE_STATIC_LIBRARY_SUFFIX}")

# Resolve `cargo` once, with HINTS for the rustup default install
# location ($HOME/.cargo/bin). rustup writes its PATH entry to
# ~/.bashrc / ~/.profile / ~/.cargo/env at install time, but a non-
# login `ssh host "cmd"` shell doesn't source any of those — so a
# CI-style invocation that ran `install-deps.sh` and then immediately
# tried `cmake --build` from the same ssh session would otherwise
# fail to find cargo on PATH. Using find_program with HINTS makes
# the build pick up rustup's cargo regardless of shell login state.
find_program(POS2_CARGO_EXECUTABLE cargo
    HINTS "$ENV{HOME}/.cargo/bin"
          "$ENV{CARGO_HOME}/bin"
          "/root/.cargo/bin"
    DOC "Path to the rustup-installed cargo")
if(NOT POS2_CARGO_EXECUTABLE)
    message(FATAL_ERROR
        "xchplot2: cargo not found. Install Rust via rustup "
        "(scripts/install-deps.sh handles this) and re-run cmake. "
        "rustup's default install drops cargo at ~/.cargo/bin/cargo.")
endif()

# Collect the sources so CMake knows when to rebuild.
file(GLOB_RECURSE POS2_KEYGEN_SRCS
    "${POS2_KEYGEN_CRATE_DIR}/src/*.rs"
    "${POS2_KEYGEN_CRATE_DIR}/Cargo.toml"
    "${POS2_KEYGEN_CRATE_DIR}/Cargo.lock"
)

add_custom_command(
    OUTPUT "${POS2_KEYGEN_STATIC_LIB}"
    COMMAND ${CMAKE_COMMAND} -E env
            CARGO_TARGET_DIR=${POS2_KEYGEN_TARGET_DIR}
            ${POS2_CARGO_EXECUTABLE} build --release --locked --manifest-path=${POS2_KEYGEN_CRATE_DIR}/Cargo.toml
    DEPENDS ${POS2_KEYGEN_SRCS}
    WORKING_DIRECTORY "${POS2_KEYGEN_CRATE_DIR}"
    COMMENT "cargo build --release (pos2_keygen Rust shim)"
    VERBATIM
)
add_custom_target(pos2_keygen_build DEPENDS "${POS2_KEYGEN_STATIC_LIB}")

add_library(pos2_keygen STATIC IMPORTED GLOBAL)
set_target_properties(pos2_keygen PROPERTIES
    IMPORTED_LOCATION "${POS2_KEYGEN_STATIC_LIB}"
    INTERFACE_INCLUDE_DIRECTORIES "${POS2_KEYGEN_CRATE_DIR}/include"
)
add_dependencies(pos2_keygen pos2_keygen_build)

# Rust staticlibs link in std, which needs these system libs at final link.
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    target_link_libraries(pos2_keygen INTERFACE pthread dl m)
elseif(WIN32)
    target_link_libraries(pos2_keygen INTERFACE ws2_32 userenv bcrypt ntdll advapi32 dbghelp synchronization)
endif()

# xchplot2_cli: the CLI dispatch logic as a static library, with the
# entrypoint exported as `extern "C" int xchplot2_main(int, char**)`.
# Two consumers:
#   - tools/xchplot2/main.cpp builds the standalone executable below.
#   - the top-level Cargo crate (build.rs + src/main.rs) wraps this in a
#     Rust `[[bin]]` so `cargo install --git ...` produces the same binary.
#
# CUDA_RESOLVE_DEVICE_SYMBOLS ON makes this static lib self-contained at
# the device-symbol level, so a non-CMake linker (rustc) doesn't need to
# do its own `nvcc -dlink` step. We set it on this aggregate lib rather
# than on `pos2_gpu` so the parity tests (which reference device symbols
# externally) keep working unchanged.
add_library(xchplot2_cli STATIC tools/xchplot2/cli.cpp)
xchplot2_target_version(xchplot2_cli)
target_include_directories(xchplot2_cli PUBLIC tools/xchplot2)
target_link_libraries(xchplot2_cli PUBLIC pos2_gpu_host pos2_keygen)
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
if(XCHPLOT2_BUILD_CUDA)
    target_sources(xchplot2_cli PRIVATE
        tools/xchplot2/cli_devlink.cu
        $<TARGET_OBJECTS:pos2_gpu_cuda_obj>)
endif()
set_target_properties(xchplot2_cli PROPERTIES
    POSITION_INDEPENDENT_CODE ON
    CUDA_RESOLVE_DEVICE_SYMBOLS ON
)

# CLI: xchplot2  (the standalone plotter binary, formerly gpu_plotter)
#
# Rescan the CLI, host, and SYCL archives together, as build.rs does.
# SortSyclCub.cpp in pos2_gpu references cub_sort_* in xchplot2_cli;
# a single-pass linker has already processed that archive at this point.
add_executable(xchplot2 tools/xchplot2/main.cpp)
if(WIN32)
    target_link_libraries(xchplot2 PRIVATE xchplot2_cli pos2_gpu_host)
elseif(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    target_link_libraries(xchplot2 PRIVATE
        "$<LINK_GROUP:RESCAN,xchplot2_cli,xchplot2_groups,pos2_pr118_grow_worker_host,pos2_pr118_grow_network,pos2_gpu_host,pos2_gpu>")
else()
    target_link_libraries(xchplot2 PRIVATE
        "$<LINK_GROUP:RESCAN,xchplot2_cli,pos2_gpu_host,pos2_gpu>")
endif()
# pos2-chip headers define non-inline soft_aesenc/soft_aesdec, which now
# end up in two TUs (PlotFileWriterParallel.cpp and CpuPlotter.cpp) inside
# pos2_gpu_host. Tolerate the duplicates at host link.
set(_xchplot2_multiple_definitions LINKER:--allow-multiple-definition)
if(WIN32)
    set(_xchplot2_multiple_definitions LINKER:/FORCE:MULTIPLE)
endif()
target_link_options(xchplot2 PRIVATE ${_xchplot2_multiple_definitions})

# Ordinary grouped construction and shared compute are part of the installed
# Linux and Windows CLI. Only the GPU adapter needs AdaptiveCpp; the controller, codecs and
# network services use the native host compiler, like pos2_gpu_host.
if(CMAKE_SYSTEM_NAME MATCHES "^(Linux|Windows)$")
    find_package(Threads REQUIRED)
    include(cmake/GroupPlotter.cmake)
    pos2_grow_prepare("${POS2_CHIP_DIR}" _pos2_grow_include)
    include(cmake/ComputePool.cmake)
    pos2_pool_targets("${POS2_CHIP_DIR}" "${_pos2_grow_include}")

    add_library(xchplot2_group_gpu OBJECT src/host/GroupGpu.cpp)
    x2_add_sycl_to_target(TARGET xchplot2_group_gpu SOURCES src/host/GroupGpu.cpp)
    target_compile_features(xchplot2_group_gpu PRIVATE cxx_std_20)
    target_link_libraries(xchplot2_group_gpu PRIVATE pos2_gpu_host)
    target_compile_definitions(pos2_pr118_grow_worker_host PRIVATE GROW_GPU_BACKEND=1)
    target_link_libraries(pos2_pr118_grow_worker_host PRIVATE pos2_gpu_host pos2_keygen)

    add_library(xchplot2_groups STATIC src/host/GroupPlotter.cpp src/host/ComputeSession.cpp
        $<TARGET_OBJECTS:xchplot2_group_gpu>)
    target_compile_features(xchplot2_groups PRIVATE cxx_std_20)
    target_compile_definitions(xchplot2_groups PRIVATE
        XCHPLOT2_GROUP_COMMANDS=1 GROW_GPU_BACKEND=1 GROW_POOL_NETWORK=1)
    target_include_directories(xchplot2_groups BEFORE PRIVATE
        "${_pos2_grow_include}" "${POS2_CHIP_DIR}/src" "${POS2_CHIP_DIR}/src/plot"
        ${_xchplot2_cuda_include})
    target_link_libraries(xchplot2_groups PUBLIC pos2_pr118_grow_worker_host pos2_gpu_host pos2_keygen Threads::Threads)
    pos2_grow_identity(xchplot2_groups "${POS2_CHIP_DIR}" GPU NETWORK)
    target_sources(xchplot2_cli PRIVATE tools/xchplot2/group_options.cpp tools/xchplot2/group_commands.cpp
        tools/xchplot2/compute_broker.cpp tools/xchplot2/compute_worker.cpp tools/xchplot2/compute_commands.cpp
        tools/xchplot2/compute_membership.cpp tools/xchplot2/compute_status.cpp tools/xchplot2/compute_pairing.cpp)
    if(WIN32)
        target_sources(xchplot2_cli PRIVATE tools/xchplot2/compute_service_windows.cpp)
        target_link_libraries(xchplot2_cli PUBLIC taskschd oleaut32 uuid)
    else()
        target_sources(xchplot2_cli PRIVATE tools/xchplot2/compute_service.cpp)
    endif()
    target_compile_definitions(xchplot2_cli PRIVATE
        XCHPLOT2_GROUP_COMMANDS=1 GROW_GPU_BACKEND=1 GROW_POOL_NETWORK=1)
    target_link_libraries(xchplot2_cli PUBLIC xchplot2_groups)

    # Cargo links the same archives and exact TLS libraries selected by CMake.
    file(GENERATE OUTPUT "${CMAKE_BINARY_DIR}/group-link.txt"
        CONTENT "$<TARGET_FILE:OpenSSL::SSL>\n$<TARGET_FILE:OpenSSL::Crypto>\n")
    include(cmake/GroupTests.cmake)
    pos2_group_tests("${POS2_CHIP_DIR}" "${_pos2_grow_include}")
    foreach(target pos2_pr118_grow_codec_test pos2_pr118_grow_staging_test
                   pos2_pr118_grow_external_test pos2_pr118_grow_scratch_test pos2_pr118_grow_inventory_test pos2_pr118_grow_merge_test
                   pos2_pr118_grow_checkpoint_fixture pos2_pr118_grow_checkpoint_compatibility_test
                   pos2_pr118_grow_worker_test pos2_pr118_grow_worker_client_test compute_compatibility_test)
        if(TARGET ${target})
            target_link_libraries(${target} PRIVATE pos2_keygen)
        endif()
    endforeach()
    add_executable(pos2_pr118_grow_gpu_packed_test tools/parity/group_gpu_packed_test.cpp)
    x2_add_sycl_to_target(TARGET pos2_pr118_grow_gpu_packed_test
        SOURCES tools/parity/group_gpu_packed_test.cpp)
    target_compile_features(pos2_pr118_grow_gpu_packed_test PRIVATE cxx_std_20)
    target_include_directories(pos2_pr118_grow_gpu_packed_test PRIVATE src "${POS2_CHIP_DIR}/src")
    set_target_properties(pos2_pr118_grow_gpu_packed_test PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/tools/parity")
    target_link_libraries(pos2_pr118_grow_pool_owner_test PRIVATE pos2_keygen)
    foreach(target pos2_pr118_grow_worker pos2_pr118_grow_pool_codec_test pos2_pr118_grow_pool_owner_test
                   compute_compatibility_test compute_compatibility_compatible compute_compatibility_generation
                   compute_compatibility_task compute_compatibility_codec compute_compatibility_representation)
        if(NOT TARGET ${target})
            continue()
        endif()
        target_sources(${target} PRIVATE $<TARGET_OBJECTS:xchplot2_group_gpu>)
        if(XCHPLOT2_BUILD_CUDA)
            target_sources(${target} PRIVATE $<TARGET_OBJECTS:pos2_gpu_cuda_obj>)
        endif()
        target_link_libraries(${target} PRIVATE pos2_gpu_host)
        target_link_options(${target} PRIVATE ${_xchplot2_multiple_definitions})
    endforeach()
endif()

# Standalone low-level runners remain available for the reference and recovery
# harnesses. They are not required to install or use the public CLI commands.
option(XCHPLOT2_BUILD_GROUP_GROW "Build the standalone group recovery/reference runner" OFF)
option(XCHPLOT2_BUILD_GROUP_POOL "Enable shared compute in the standalone group runner" OFF)
if(XCHPLOT2_BUILD_GROUP_POOL AND NOT XCHPLOT2_BUILD_GROUP_GROW)
    message(FATAL_ERROR "XCHPLOT2_BUILD_GROUP_POOL requires XCHPLOT2_BUILD_GROUP_GROW")
endif()
if(XCHPLOT2_BUILD_GROUP_GROW)
    if(NOT CMAKE_SYSTEM_NAME MATCHES "^(Linux|Windows)$")
        message(FATAL_ERROR "Group construction requires Linux or Windows physical allocation preflight")
    endif()
    find_package(Threads REQUIRED)
    include(cmake/GroupPlotter.cmake)
    pos2_grow_prepare("${POS2_CHIP_DIR}" _pos2_grow_include)
    # Like pos2_gpu_host, the codec/runner uses the native host compiler. Only
    # the adapter needs AdaptiveCpp; its launcher applies to an entire target.
    add_library(pos2_pr118_grow_host OBJECT src/host/GroupPlotter.cpp
        tools/xchplot2/group_options.cpp tools/xchplot2/group_reference.cpp)
    add_executable(pos2_pr118_grow_gpu src/host/GroupGpu.cpp
        $<TARGET_OBJECTS:pos2_pr118_grow_host>)
    if(XCHPLOT2_BUILD_CUDA)
        target_sources(pos2_pr118_grow_gpu PRIVATE $<TARGET_OBJECTS:pos2_gpu_cuda_obj>)
    endif()
    x2_add_sycl_to_target(TARGET pos2_pr118_grow_gpu
        SOURCES src/host/GroupGpu.cpp)
    target_compile_features(pos2_pr118_grow_host PRIVATE cxx_std_20)
    target_compile_features(pos2_pr118_grow_gpu PRIVATE cxx_std_20)
    target_compile_definitions(pos2_pr118_grow_host PRIVATE GROW_GPU_BACKEND=1)
    # Ordinary format headers precede the transitive solver overlay. The CPU
    # producer alone uses the build-local final-vector ownership patch.
    target_include_directories(pos2_pr118_grow_host BEFORE PRIVATE
        "${_pos2_grow_include}" "${POS2_CHIP_DIR}/src" "${POS2_CHIP_DIR}/src/plot"
        ${_xchplot2_cuda_include})
    target_link_libraries(pos2_pr118_grow_gpu PRIVATE pos2_gpu_host pos2_keygen Threads::Threads)
    target_link_libraries(pos2_pr118_grow_host PRIVATE pos2_gpu_host pos2_keygen Threads::Threads)
    if(XCHPLOT2_BUILD_GROUP_POOL)
        target_compile_definitions(pos2_pr118_grow_host PRIVATE GROW_POOL_NETWORK=1)
        target_link_libraries(pos2_pr118_grow_host PRIVATE pos2_pr118_grow_worker_host)
        target_link_libraries(pos2_pr118_grow_gpu PRIVATE pos2_pr118_grow_worker_host)
    endif()
    target_link_options(pos2_pr118_grow_gpu PRIVATE ${_xchplot2_multiple_definitions})
    pos2_grow_identity(pos2_pr118_grow_host "${POS2_CHIP_DIR}" GPU)
    set_target_properties(pos2_pr118_grow_gpu PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/tools/experimental")
endif()

# These parity tests use CUDA allocations; AES tests also define CUDA
# kernels. The SYCL-native parity tests below stay unconditional so
# AMD/Intel builds still have correctness coverage.
#
# Each test gets $<TARGET_OBJECTS:pos2_gpu_cuda_obj> explicitly:
# pos2_gpu (STATIC) doesn't carry the CUDA .o files anymore — putting
# them in both pos2_gpu and xchplot2_cli triggered nvlink's "Multiple
# definition" error at xchplot2_cli's archive-time device-link, which
# host-only --allow-multiple-definition can't suppress. So leaf
# executables that need kernel symbols (kAesT0..3, host-side
# kernel-wrapper functions in pos2_gpu_host) pull them in directly,
# making the .o files appear exactly once in each link line.
if(XCHPLOT2_BUILD_CUDA)
    set(_xchplot2_sycl_cuda_tests xs_parity xs_bench t1_parity t2_parity t3_parity)
    foreach(t IN ITEMS aes_parity aes_bs_parity aes_bs_bench aes_tezcan_bench
                       xs_parity xs_bench t1_parity t1_debug t2_parity t3_parity)
        add_executable(${t} tools/parity/${t}.cu $<TARGET_OBJECTS:pos2_gpu_cuda_obj>)
        if(WIN32 AND t IN_LIST _xchplot2_sycl_cuda_tests)
            # These contain host calls only. MSVC/nvcc cannot parse SYCL headers.
            set_source_files_properties(tools/parity/${t}.cu PROPERTIES LANGUAGE CXX)
            x2_add_sycl_to_target(TARGET ${t} SOURCES tools/parity/${t}.cu)
            target_include_directories(${t} PRIVATE ${_xchplot2_cuda_include})
        endif()
        target_link_libraries(${t} PRIVATE pos2_gpu_host)
        set_target_properties(${t} PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/tools/parity")
    endforeach()

    message(STATUS "pos2-gpu configured for CUDA arch(es): ${CMAKE_CUDA_ARCHITECTURES}")
endif()

# plot_file_parity is a pure .cpp harness — reads a .plot file via
# pos2_gpu_host's file-format code and checks the header / table offsets.
# Builds on all backends (CUDA, HIP, SYCL-only). On the CUDA build it
# transitively needs pos2_gpu_host's kernel-wrapper symbols, which now
# live in the OBJECT lib rather than pos2_gpu.a — pull them in here.
if(XCHPLOT2_BUILD_CUDA)
    add_executable(plot_file_parity tools/parity/plot_file_parity.cpp
        $<TARGET_OBJECTS:pos2_gpu_cuda_obj>)
else()
    add_executable(plot_file_parity tools/parity/plot_file_parity.cpp)
endif()
target_link_libraries(plot_file_parity PRIVATE pos2_gpu_host)
set_target_properties(plot_file_parity PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/tools/parity")

# Group binaries under build/tools/...
set_target_properties(xchplot2 PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/tools/xchplot2")

# Slice-1 standalone SYCL parity test: exercises compute_bucket_offsets in
# isolation against a CPU reference on synthetic input — orthogonal to the
# t1_parity full-pipeline test, useful for narrowing any divergence to the
# SYCL kernel itself.
add_executable(sycl_bucket_offsets_parity tools/parity/sycl_bucket_offsets_parity.cpp)
x2_add_sycl_to_target(TARGET sycl_bucket_offsets_parity
                   SOURCES tools/parity/sycl_bucket_offsets_parity.cpp)

# host_pinned_pool_test links pos2_gpu_host, which drags in pos2_gpu's
# SortSyclCub.cpp.o (the CUB adapter). That references cub_sort_* from the
# CUDA OBJECT lib, so this leaf executable pulls the .o files in directly —
# same reason as plot_file_parity above.
if(XCHPLOT2_BUILD_CUDA)
    add_executable(host_pinned_pool_test tools/parity/host_pinned_pool_test.cpp
        $<TARGET_OBJECTS:pos2_gpu_cuda_obj>)
else()
    add_executable(host_pinned_pool_test tools/parity/host_pinned_pool_test.cpp)
endif()
x2_add_sycl_to_target(TARGET host_pinned_pool_test
                   SOURCES tools/parity/host_pinned_pool_test.cpp)
target_link_libraries(host_pinned_pool_test PRIVATE pos2_gpu_host)

target_compile_features(sycl_bucket_offsets_parity PRIVATE cxx_std_20)
set_target_properties(sycl_bucket_offsets_parity PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/tools/parity")

# Slice-4 standalone: validates the SYCL-compiled AES g_x_smem against the
# same function run on the host. Pulls the AES headers (now portable behind
# PortableAttrs.hpp) directly, so a host-vs-device divergence in the AES
# math isolates here without t1_parity scaffolding.
add_executable(sycl_g_x_parity tools/parity/sycl_g_x_parity.cpp)
x2_add_sycl_to_target(TARGET sycl_g_x_parity
                   SOURCES tools/parity/sycl_g_x_parity.cpp)
target_include_directories(sycl_g_x_parity PRIVATE src)
target_compile_features(sycl_g_x_parity PRIVATE cxx_std_20)
set_target_properties(sycl_g_x_parity PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/tools/parity")

# Slice-18 standalone: exercises launch_sort_pairs_u32_u32 and
# launch_sort_keys_u64 against a std::sort reference. Built always — runs
# the CUB-backed wrappers when XCHPLOT2_BUILD_CUDA=ON, the hand-rolled
# SYCL radix when OFF. Lets the SYCL sort path be validated on NVIDIA
# hardware without needing AMD/Intel access.
add_executable(sycl_sort_parity tools/parity/sycl_sort_parity.cpp)
x2_add_sycl_to_target(TARGET sycl_sort_parity
                   SOURCES tools/parity/sycl_sort_parity.cpp)
target_link_libraries(sycl_sort_parity PRIVATE pos2_gpu)
# On the CUDA build path, pos2_gpu's SortSyclCub.cpp (the SYCL→CUB
# adapter) calls cub_sort_* defined in SortCuda.cu — now in
# pos2_gpu_cuda_obj OBJECT lib instead of pos2_gpu STATIC. Pull the
# OBJECT lib's .o files in directly so the CUB symbols resolve.
# AMD/Intel builds use SortSycl.cpp (pure SYCL) instead and don't
# need this.
if(XCHPLOT2_BUILD_CUDA)
    target_sources(sycl_sort_parity PRIVATE $<TARGET_OBJECTS:pos2_gpu_cuda_obj>)
endif()
# cuda_fp16.h transitively required by SyclBackend.hpp → sycl/sycl.hpp
# (AdaptiveCpp's half.hpp uses cuda_fp16 intrinsics on the CUDA backend).
target_include_directories(sycl_sort_parity PRIVATE ${_xchplot2_cuda_include})
target_compile_features(sycl_sort_parity PRIVATE cxx_std_20)
set_target_properties(sycl_sort_parity PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/tools/parity")

# Wall-clock A/B harness for the SYCL radix sort's scan variants at real
# k=28 scale (parity tops out at 2^20). Same wiring as sycl_sort_parity.
add_executable(sycl_sort_bench tools/parity/sycl_sort_bench.cpp)
x2_add_sycl_to_target(TARGET sycl_sort_bench
                   SOURCES tools/parity/sycl_sort_bench.cpp)
target_link_libraries(sycl_sort_bench PRIVATE pos2_gpu)
if(XCHPLOT2_BUILD_CUDA)
    target_sources(sycl_sort_bench PRIVATE $<TARGET_OBJECTS:pos2_gpu_cuda_obj>)
endif()
target_include_directories(sycl_sort_bench PRIVATE ${_xchplot2_cuda_include})
target_compile_features(sycl_sort_bench PRIVATE cxx_std_20)
set_target_properties(sycl_sort_bench PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/tools/parity")

# Phase 0 of the StreamingPinned/StreamingDisk tier plan
# (project_streaming_pinned_disk_spec). Exercises the new scatter
# family (launch_compute_inverse_u32 + launch_scatter_{u64,u32} +
# launch_permute_t2_scatter) against the existing gather family.
# Pure SYCL — same wiring as sycl_sort_parity (CUDA-obj pull-in is
# only needed because pos2_gpu's SortSyclCub.cpp transitively calls
# CUB symbols, not because scatter itself needs CUB).
add_executable(sycl_scatter_parity tools/parity/sycl_scatter_parity.cpp)
x2_add_sycl_to_target(TARGET sycl_scatter_parity
                   SOURCES tools/parity/sycl_scatter_parity.cpp)
target_link_libraries(sycl_scatter_parity PRIVATE pos2_gpu)
if(XCHPLOT2_BUILD_CUDA)
    target_sources(sycl_scatter_parity PRIVATE $<TARGET_OBJECTS:pos2_gpu_cuda_obj>)
endif()
target_include_directories(sycl_scatter_parity PRIVATE ${_xchplot2_cuda_include})
target_compile_features(sycl_scatter_parity PRIVATE cxx_std_20)
set_target_properties(sycl_scatter_parity PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/tools/parity")

# Phase 1 of the StreamingPinned/StreamingDisk tier plan. Wraps
# launch_sort_pairs_u32_u32 in a top-bits partition pass so the
# output is segmented into 2^num_top_bits contiguous buckets. The
# parity test compares byte-identical output to a single-level
# sort over the same inputs, plus structural checks on the
# d_bucket_starts output array.
add_executable(sycl_two_level_sort_parity tools/parity/sycl_two_level_sort_parity.cpp)
x2_add_sycl_to_target(TARGET sycl_two_level_sort_parity
                   SOURCES tools/parity/sycl_two_level_sort_parity.cpp)
target_link_libraries(sycl_two_level_sort_parity PRIVATE pos2_gpu)
if(XCHPLOT2_BUILD_CUDA)
    target_sources(sycl_two_level_sort_parity PRIVATE $<TARGET_OBJECTS:pos2_gpu_cuda_obj>)
endif()
target_include_directories(sycl_two_level_sort_parity PRIVATE ${_xchplot2_cuda_include})
target_compile_features(sycl_two_level_sort_parity PRIVATE cxx_std_20)
set_target_properties(sycl_two_level_sort_parity PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/tools/parity")

# Phase 1.3a of the StreamingPinned/StreamingDisk tier plan. Validates
# launch_sort_pairs_u32_u64 against a u32_u32-sort-plus-gather reference.
# The u32_u64 sort is the foundation the streaming partition needs so
# meta values (u64) can ride alongside match-info keys (u32) through
# the per-bucket sort, eliminating the need for a downstream random
# gather of host-pinned data.
add_executable(sycl_sort_u32_u64_parity tools/parity/sycl_sort_u32_u64_parity.cpp)
x2_add_sycl_to_target(TARGET sycl_sort_u32_u64_parity
                   SOURCES tools/parity/sycl_sort_u32_u64_parity.cpp)
target_link_libraries(sycl_sort_u32_u64_parity PRIVATE pos2_gpu)
if(XCHPLOT2_BUILD_CUDA)
    target_sources(sycl_sort_u32_u64_parity PRIVATE $<TARGET_OBJECTS:pos2_gpu_cuda_obj>)
endif()
target_include_directories(sycl_sort_u32_u64_parity PRIVATE ${_xchplot2_cuda_include})
target_compile_features(sycl_sort_u32_u64_parity PRIVATE cxx_std_20)
set_target_properties(sycl_sort_u32_u64_parity PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/tools/parity")

# Phase 1.3b of the StreamingPinned/StreamingDisk tier plan. Validates
# launch_streaming_partition_u32_u64 by per-bucket multiset compare
# against a CPU reference. Exercises kernel zero-copy writes through
# USM-host pointers (the partition output lives on host-pinned and
# is written directly by the kernel).
add_executable(sycl_streaming_partition_parity
    tools/parity/sycl_streaming_partition_parity.cpp)
x2_add_sycl_to_target(TARGET sycl_streaming_partition_parity
                   SOURCES tools/parity/sycl_streaming_partition_parity.cpp)
target_link_libraries(sycl_streaming_partition_parity PRIVATE pos2_gpu)
if(XCHPLOT2_BUILD_CUDA)
    target_sources(sycl_streaming_partition_parity PRIVATE $<TARGET_OBJECTS:pos2_gpu_cuda_obj>)
endif()
target_include_directories(sycl_streaming_partition_parity PRIVATE ${_xchplot2_cuda_include})
target_compile_features(sycl_streaming_partition_parity PRIVATE cxx_std_20)
set_target_properties(sycl_streaming_partition_parity PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/tools/parity")

# Phase 1.5a of the StreamingPinned tier plan. Validates the
# triple-val streaming_partition (u32 key, u64 val_a, u32 val_b)
# needed by Phase 1.5b (T2 sort streaming) where meta + xbits
# must travel paired through the partition.
add_executable(sycl_streaming_partition_u32_u64_u32_parity
    tools/parity/sycl_streaming_partition_u32_u64_u32_parity.cpp)
x2_add_sycl_to_target(TARGET sycl_streaming_partition_u32_u64_u32_parity
                   SOURCES tools/parity/sycl_streaming_partition_u32_u64_u32_parity.cpp)
target_link_libraries(sycl_streaming_partition_u32_u64_u32_parity PRIVATE pos2_gpu)
if(XCHPLOT2_BUILD_CUDA)
    target_sources(sycl_streaming_partition_u32_u64_u32_parity PRIVATE $<TARGET_OBJECTS:pos2_gpu_cuda_obj>)
endif()
target_include_directories(sycl_streaming_partition_u32_u64_u32_parity PRIVATE ${_xchplot2_cuda_include})
target_compile_features(sycl_streaming_partition_u32_u64_u32_parity PRIVATE cxx_std_20)
set_target_properties(sycl_streaming_partition_u32_u64_u32_parity PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/tools/parity")

# Phase 2.2 — sharded Xs-phase parity test. Confirms
# MultiGpuPlotPipeline's run_xs_phase produces a union of per-shard
# packed XsCandidateGpu outputs that's byte-identical to single-GPU
# launch_xs_gen + sort + launch_xs_pack. Uses N=2 virtual shards on
# the same physical queue so it runs on the dev box without real
# multi-GPU hardware.
add_executable(sycl_xs_phase_sharded_parity
    tools/parity/sycl_xs_phase_sharded_parity.cpp)
x2_add_sycl_to_target(TARGET sycl_xs_phase_sharded_parity
                   SOURCES tools/parity/sycl_xs_phase_sharded_parity.cpp)
target_link_libraries(sycl_xs_phase_sharded_parity
    PRIVATE pos2_gpu pos2_gpu_host)
if(XCHPLOT2_BUILD_CUDA)
    target_sources(sycl_xs_phase_sharded_parity
                   PRIVATE $<TARGET_OBJECTS:pos2_gpu_cuda_obj>)
endif()
target_include_directories(sycl_xs_phase_sharded_parity
                           PRIVATE ${_xchplot2_cuda_include})
target_compile_features(sycl_xs_phase_sharded_parity PRIVATE cxx_std_20)
set_target_properties(sycl_xs_phase_sharded_parity PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/tools/parity")

# Phase 2.3a — sharded T1-phase parity test. Confirms
# MultiGpuPlotPipeline's run_t1_phase produces a union of per-shard
# sorted (mi, meta) outputs that's byte-identical to single-GPU
# launch_t1_match + identity-index radix sort by mi + meta gather.
# Uses N=2 virtual shards on the same physical queue so it runs on
# the dev box without real multi-GPU hardware.
add_executable(sycl_t1_phase_sharded_parity
    tools/parity/sycl_t1_phase_sharded_parity.cpp)
x2_add_sycl_to_target(TARGET sycl_t1_phase_sharded_parity
                   SOURCES tools/parity/sycl_t1_phase_sharded_parity.cpp)
target_link_libraries(sycl_t1_phase_sharded_parity
    PRIVATE pos2_gpu pos2_gpu_host)
if(XCHPLOT2_BUILD_CUDA)
    target_sources(sycl_t1_phase_sharded_parity
                   PRIVATE $<TARGET_OBJECTS:pos2_gpu_cuda_obj>)
endif()
target_include_directories(sycl_t1_phase_sharded_parity
                           PRIVATE ${_xchplot2_cuda_include})
target_compile_features(sycl_t1_phase_sharded_parity PRIVATE cxx_std_20)
set_target_properties(sycl_t1_phase_sharded_parity PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/tools/parity")

# Phase 2.3b — sharded T2-phase parity test. Confirms
# MultiGpuPlotPipeline's run_t2_phase produces a union of per-shard
# sorted (mi, meta, xbits) outputs that's a multiset-equivalent to
# single-GPU launch_t2_match + identity sort + launch_permute_t2.
# Uses N=2 virtual shards on the same physical queue.
add_executable(sycl_t2_phase_sharded_parity
    tools/parity/sycl_t2_phase_sharded_parity.cpp)
x2_add_sycl_to_target(TARGET sycl_t2_phase_sharded_parity
                   SOURCES tools/parity/sycl_t2_phase_sharded_parity.cpp)
target_link_libraries(sycl_t2_phase_sharded_parity
    PRIVATE pos2_gpu pos2_gpu_host)
if(XCHPLOT2_BUILD_CUDA)
    target_sources(sycl_t2_phase_sharded_parity
                   PRIVATE $<TARGET_OBJECTS:pos2_gpu_cuda_obj>)
endif()
target_include_directories(sycl_t2_phase_sharded_parity
                           PRIVATE ${_xchplot2_cuda_include})
target_compile_features(sycl_t2_phase_sharded_parity PRIVATE cxx_std_20)
set_target_properties(sycl_t2_phase_sharded_parity PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/tools/parity")

# Phase 2.3c — sharded T3-phase parity test. Confirms
# MultiGpuPlotPipeline's run_t3_phase produces a union of per-shard
# sorted u64 proof_fragment outputs that's a multiset-equivalent to
# single-GPU launch_t3_match + launch_sort_keys_u64.
# Uses N=2 virtual shards on the same physical queue.
add_executable(sycl_t3_phase_sharded_parity
    tools/parity/sycl_t3_phase_sharded_parity.cpp)
x2_add_sycl_to_target(TARGET sycl_t3_phase_sharded_parity
                   SOURCES tools/parity/sycl_t3_phase_sharded_parity.cpp)
target_link_libraries(sycl_t3_phase_sharded_parity
    PRIVATE pos2_gpu pos2_gpu_host)
if(XCHPLOT2_BUILD_CUDA)
    target_sources(sycl_t3_phase_sharded_parity
                   PRIVATE $<TARGET_OBJECTS:pos2_gpu_cuda_obj>)
endif()
target_include_directories(sycl_t3_phase_sharded_parity
                           PRIVATE ${_xchplot2_cuda_include})
target_compile_features(sycl_t3_phase_sharded_parity PRIVATE cxx_std_20)
set_target_properties(sycl_t3_phase_sharded_parity PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/tools/parity")

# Phase 2.3d — sharded fragment-phase parity test. Drives the full
# pipeline.run() (Xs through fragment phase) and verifies the host-
# bounced concatenated fragment span is multiset-equivalent to single-
# GPU. Validates the D2H + concat in run_fragment_phase on top of the
# T3 phase parity.
add_executable(sycl_fragment_phase_sharded_parity
    tools/parity/sycl_fragment_phase_sharded_parity.cpp)
x2_add_sycl_to_target(TARGET sycl_fragment_phase_sharded_parity
                   SOURCES tools/parity/sycl_fragment_phase_sharded_parity.cpp)
target_link_libraries(sycl_fragment_phase_sharded_parity
    PRIVATE pos2_gpu pos2_gpu_host)
if(XCHPLOT2_BUILD_CUDA)
    target_sources(sycl_fragment_phase_sharded_parity
                   PRIVATE $<TARGET_OBJECTS:pos2_gpu_cuda_obj>)
endif()
target_include_directories(sycl_fragment_phase_sharded_parity
                           PRIVATE ${_xchplot2_cuda_include})
target_compile_features(sycl_fragment_phase_sharded_parity PRIVATE cxx_std_20)
set_target_properties(sycl_fragment_phase_sharded_parity PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/tools/parity")

# Phase 2.0b — distributed sort fast-path regression test. Confirms
# launch_sort_*_distributed with shards.size() == 1 produces byte-
# identical output to the single-shard sort, and that N>1 throws the
# expected "not yet implemented" message. See
# docs/multi-gpu-single-plot-alt-bucket-partition.md.
add_executable(sycl_distributed_sort_parity
    tools/parity/sycl_distributed_sort_parity.cpp)
x2_add_sycl_to_target(TARGET sycl_distributed_sort_parity
                   SOURCES tools/parity/sycl_distributed_sort_parity.cpp)
target_link_libraries(sycl_distributed_sort_parity PRIVATE pos2_gpu)
if(XCHPLOT2_BUILD_CUDA)
    target_sources(sycl_distributed_sort_parity
                   PRIVATE $<TARGET_OBJECTS:pos2_gpu_cuda_obj>)
endif()
target_include_directories(sycl_distributed_sort_parity
                           PRIVATE ${_xchplot2_cuda_include})
target_compile_features(sycl_distributed_sort_parity PRIVATE cxx_std_20)
set_target_properties(sycl_distributed_sort_parity PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/tools/parity")

# SYCL-native sibling of t1_parity.cu. The .cu version is nvcc-only, so on
# AMD/Intel hosts the T1 matcher had no end-to-end CPU-vs-GPU coverage —
# this binary closes that gap. Same comparison semantics as t1_parity.cu
# (sorted-set equality of T1Pairings against pos2-chip's Table1Constructor),
# but uses sycl::malloc_device + q.memcpy in place of cudaMalloc /
# cudaMemcpy so it builds on the SYCL-only path too.
if(XCHPLOT2_BUILD_CUDA)
    add_executable(sycl_t1_parity tools/parity/sycl_t1_parity.cpp
        $<TARGET_OBJECTS:pos2_gpu_cuda_obj>)
else()
    add_executable(sycl_t1_parity tools/parity/sycl_t1_parity.cpp)
endif()
x2_add_sycl_to_target(TARGET sycl_t1_parity
                   SOURCES tools/parity/sycl_t1_parity.cpp)
target_link_libraries(sycl_t1_parity PRIVATE pos2_gpu_host)
target_include_directories(sycl_t1_parity PRIVATE ${_xchplot2_cuda_include})
target_compile_features(sycl_t1_parity PRIVATE cxx_std_20)
# pos2-chip's plot/PlotLayout.hpp + plot/TableConstructorGeneric.hpp pull
# in non-inline soft_aesenc/soft_aesdec, which already exist in pos2_gpu_host
# via PlotFileWriterParallel.cpp + CpuPlotter.cpp. Same mitigation as the
# xchplot2 CLI link line — see the --allow-multiple-definition note above.
target_link_options(sycl_t1_parity PRIVATE ${_xchplot2_multiple_definitions})
set_target_properties(sycl_t1_parity PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/tools/parity")

# Phase 2.1 — pipeline-parallel split parity. Drives the
# stop_after_t2_sort + start_at_t3_match entry points on the same
# physical queue and confirms the resulting plot fragments match a
# single-call run. Validates the T2-sort boundary handoff with the
# distinct-h_t2_meta buffer-reuse fix.
if(XCHPLOT2_BUILD_CUDA)
    add_executable(sycl_phase_split_parity tools/parity/sycl_phase_split_parity.cpp
        $<TARGET_OBJECTS:pos2_gpu_cuda_obj>)
else()
    add_executable(sycl_phase_split_parity tools/parity/sycl_phase_split_parity.cpp)
endif()
x2_add_sycl_to_target(TARGET sycl_phase_split_parity
                   SOURCES tools/parity/sycl_phase_split_parity.cpp)
target_link_libraries(sycl_phase_split_parity PRIVATE pos2_gpu_host)
target_include_directories(sycl_phase_split_parity PRIVATE ${_xchplot2_cuda_include})
target_compile_features(sycl_phase_split_parity PRIVATE cxx_std_20)
target_link_options(sycl_phase_split_parity PRIVATE ${_xchplot2_multiple_definitions})
set_target_properties(sycl_phase_split_parity PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/tools/parity")

# sycl_tier_parity — every streaming tier must emit the SAME plot. The other
# parity targets validate kernels and primitives in isolation, so a defect in
# a tier's surrounding host orchestration (slicing, parking, tile staging) had
# no oracle at all — each tier stayed self-consistent while being wrong. This
# is that oracle. See the file header for the concrete miss it closes.
if(XCHPLOT2_BUILD_CUDA)
    add_executable(sycl_tier_parity tools/parity/sycl_tier_parity.cpp
        $<TARGET_OBJECTS:pos2_gpu_cuda_obj>)
else()
    add_executable(sycl_tier_parity tools/parity/sycl_tier_parity.cpp)
endif()
x2_add_sycl_to_target(TARGET sycl_tier_parity
                   SOURCES tools/parity/sycl_tier_parity.cpp)
target_link_libraries(sycl_tier_parity PRIVATE pos2_gpu_host)
target_include_directories(sycl_tier_parity PRIVATE ${_xchplot2_cuda_include})
target_compile_features(sycl_tier_parity PRIVATE cxx_std_20)
target_link_options(sycl_tier_parity PRIVATE ${_xchplot2_multiple_definitions})
set_target_properties(sycl_tier_parity PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/tools/parity")

# Phase 2.1c — pipeline-parallel orchestrator parity. Drives
# run_pipeline_parallel_split with both halves pointing at device 0
# (single-GPU virtual two-device test). Real two-GPU validation runs
# on the VPS via --dev-first 0 --dev-second 1.
if(XCHPLOT2_BUILD_CUDA)
    add_executable(sycl_pipeline_parallel_parity tools/parity/sycl_pipeline_parallel_parity.cpp
        $<TARGET_OBJECTS:pos2_gpu_cuda_obj>)
else()
    add_executable(sycl_pipeline_parallel_parity tools/parity/sycl_pipeline_parallel_parity.cpp)
endif()
x2_add_sycl_to_target(TARGET sycl_pipeline_parallel_parity
                   SOURCES tools/parity/sycl_pipeline_parallel_parity.cpp)
target_link_libraries(sycl_pipeline_parallel_parity PRIVATE pos2_gpu_host)
target_include_directories(sycl_pipeline_parallel_parity PRIVATE ${_xchplot2_cuda_include})
target_compile_features(sycl_pipeline_parallel_parity PRIVATE cxx_std_20)
target_link_options(sycl_pipeline_parallel_parity PRIVATE ${_xchplot2_multiple_definitions})
set_target_properties(sycl_pipeline_parallel_parity PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/tools/parity")

# Lowest-level diagnostic: a hello-world SYCL kernel that proves
# AdaptiveCpp's HIP / CUDA backend can dispatch *anything* on the
# detected device. No pos2_gpu / pos2_gpu_host link — purely the SYCL
# runtime + a 16-element parallel_for. Use it as the first step when
# sycl_t1_parity or the production CLI silently produces no output: if
# hellosycl FAILs, no xchplot2-level fix can recover and the issue is
# below our level (driver mismatch, JIT no-op stubs, etc.).
add_executable(hellosycl tools/sanity/hellosycl.cpp)
x2_add_sycl_to_target(TARGET hellosycl SOURCES tools/sanity/hellosycl.cpp)
target_compile_features(hellosycl PRIVATE cxx_std_20)
set_target_properties(hellosycl PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/tools/sanity")

add_executable(gpu_ci_info tools/sanity/gpu_ci_info.cpp)
if(XCHPLOT2_BUILD_CUDA)
    target_sources(gpu_ci_info PRIVATE $<TARGET_OBJECTS:pos2_gpu_cuda_obj>)
endif()
target_compile_definitions(gpu_ci_info PRIVATE XCHPLOT2_GPU_CI_SYCL=1)
target_link_libraries(gpu_ci_info PRIVATE pos2_gpu_host)
set_target_properties(gpu_ci_info PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/tools/sanity")


add_executable(sycl_twophase_budget_test tools/parity/sycl_twophase_budget_test.cpp)
target_include_directories(sycl_twophase_budget_test PRIVATE src)
target_link_libraries(sycl_twophase_budget_test PRIVATE Threads::Threads)
x2_add_sycl_to_target(TARGET sycl_twophase_budget_test
                     SOURCES tools/parity/sycl_twophase_budget_test.cpp)

add_executable(solver_filter_parity tools/parity/solver_filter_parity.cpp)
target_link_libraries(solver_filter_parity PRIVATE pos2_chip_headers Threads::Threads)

include(cmake/HostTests.cmake)
include(cmake/RegisterTests.cmake)

# Archive packaging is opt-in; ordinary builds need no release tooling.
option(XCHPLOT2_PACKAGE "Configure binary release packaging" OFF)
if(XCHPLOT2_PACKAGE)
    include(cmake/Packaging.cmake)
endif()
