# Respect explicit targets and CMake's environment initializer. Default to
# sm_89 (RTX 4090) on standalone builds without a requested architecture.
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    if(NOT "$ENV{CUDAARCHS}" STREQUAL "")
        set(CMAKE_CUDA_ARCHITECTURES "$ENV{CUDAARCHS}")
    else()
        set(CMAKE_CUDA_ARCHITECTURES 89)
    endif()
endif()

# Preflight nvcc-vs-arch compatibility BEFORE enable_language(CUDA),
# which is what triggers the cryptic "Unsupported gpu architecture
# 'compute_61'" TryCompile failure when Pascal/Volta meets CUDA 13.x.
# CUDA 13.0 dropped codegen for sm_50/52/53/60/61/62/70/72 entirely.
# Skip the check if nvcc isn't findable yet — enable_language(CUDA)
# below will surface its own missing-toolchain message in that case.
if(CMAKE_CUDA_COMPILER)
    set(_xchplot2_nvcc "${CMAKE_CUDA_COMPILER}")
elseif(NOT "$ENV{CUDACXX}" STREQUAL "")
    # Leave the environment command and its optional arguments to CMake.
    get_filename_component(_xchplot2_nvcc "$ENV{CUDACXX}" PROGRAM)
else()
    find_program(_xchplot2_nvcc nvcc
        HINTS "${CUDAToolkit_ROOT}/bin" "$ENV{CUDAToolkit_ROOT}/bin"
              "$ENV{CUDA_PATH}/bin" "$ENV{CUDA_HOME}/bin" /opt/cuda/bin /usr/local/cuda/bin)
endif()
if(_xchplot2_nvcc)
    execute_process(
        COMMAND "${_xchplot2_nvcc}" --version
        OUTPUT_VARIABLE _nvcc_version_out
        RESULT_VARIABLE _nvcc_version_rc
        ERROR_QUIET
        OUTPUT_STRIP_TRAILING_WHITESPACE)
    # Parse "Cuda compilation tools, release 13.0, V13.0.48" → 13
    if(_nvcc_version_rc EQUAL 0 AND _nvcc_version_out MATCHES "release ([0-9]+)")
        set(_nvcc_major "${CMAKE_MATCH_1}")
    endif()
endif()

# Preserve native's SASS-only behavior on all detected GPUs. If the probe
# fails, leave native for CMake's own device detection.
if(CMAKE_CUDA_ARCHITECTURES STREQUAL "native")
    execute_process(COMMAND nvidia-smi --query-gpu=compute_cap --format=csv,noheader,nounits
        OUTPUT_VARIABLE _cap_out RESULT_VARIABLE _cap_rc ERROR_QUIET)
    if(_cap_rc EQUAL 0)
        string(REPLACE "\n" ";" _caps "${_cap_out}")
        set(_native)
        set(_skipped)
        foreach(_cap IN LISTS _caps)
            string(STRIP "${_cap}" _cap)
            if(_cap MATCHES "^([0-9]+)\\.([0-9])$")
                set(_arch "${CMAKE_MATCH_1}${CMAKE_MATCH_2}")
                if(_arch LESS 50 OR (_nvcc_major GREATER_EQUAL 13 AND _arch LESS 75))
                    list(APPEND _skipped "${_arch}")
                else()
                    list(APPEND _native "${_arch}-real")
                endif()
            endif()
        endforeach()
        if(_skipped)
            message(STATUS "xchplot2: skipping unsupported detected CUDA architectures ${_skipped}. The minimum is sm_50, or sm_75 with CUDA 13+.")
        endif()
        if(_native)
            list(REMOVE_DUPLICATES _native)
            list(SORT _native COMPARE NATURAL)
            set(CMAKE_CUDA_ARCHITECTURES "${_native}")
        elseif(_skipped)
            message(FATAL_ERROR "xchplot2: no detected NVIDIA card meets this build's CUDA architecture floor. Use CUDA 12.9 for sm_50–72 or set CMAKE_CUDA_ARCHITECTURES for a cross-build.")
        endif()
    endif()
endif()

if(_nvcc_major GREATER_EQUAL 13)
    set(_min_arch 9999)
    foreach(_a IN LISTS CMAKE_CUDA_ARCHITECTURES)
        # Strip sm_ / compute_ prefixes some users pass through
        string(REGEX REPLACE "^(sm_|compute_)" "" _a "${_a}")
        string(REGEX REPLACE "-(real|virtual)$" "" _a "${_a}")
        if(_a MATCHES "^[0-9]+$" AND _a LESS _min_arch)
            set(_min_arch ${_a})
        endif()
    endforeach()
    if(_min_arch LESS 75)
        # Container detection: Docker writes /.dockerenv, Podman writes
        # /run/.containerenv. Either presence means the host-side fixes
        # don't apply — the user needs to rebuild the image with a
        # different BASE_DEVEL.
        if(EXISTS "/.dockerenv" OR EXISTS "/run/.containerenv")
            set(_fix_block
                "You're building inside a container — the toolkit comes from\n"
                "the base image, not the host. Rebuild with a CUDA 12.x base:\n"
                "  - Recommended: rerun scripts/build-container.sh on the host;\n"
                "    it auto-pins nvidia/cuda:12.9.1 when CUDA_ARCH < 75.\n"
                "  - Or pass --build-arg explicitly:\n"
                "      podman build -t xchplot2:cuda-only \\\n"
                "        --build-arg BASE_DEVEL=docker.io/nvidia/cuda:12.9.1-devel-ubuntu24.04 \\\n"
                "        --build-arg BASE_RUNTIME=docker.io/nvidia/cuda:12.9.1-devel-ubuntu24.04 \\\n"
                "        --build-arg CUDA_ARCH=${_min_arch} \\\n"
                "        .\n")
        else()
            set(_fix_block
                "Fix one of:\n"
                "  - Install CUDA 12.9 (last toolkit with Pascal/Volta support) and re-run cmake:\n"
                "      sudo apt install cuda-toolkit-12-9     (Ubuntu/Debian)\n"
                "    Then point cmake at it:\n"
                "      cmake -DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.9/bin/nvcc -B build -S . [...]\n"
                "  - Or override the target arch (only valid if you actually have a Turing+ card):\n"
                "      cmake -DCMAKE_CUDA_ARCHITECTURES=75 -B build -S . [...]\n"
                "  - Or use the container path — scripts/build-container.sh auto-pins\n"
                "    the 12.9 base image when it detects a pre-Turing GPU.\n")
        endif()
        string(APPEND _fix_block
            "Cargo equivalents (use the same install source/options as before):\n"
            "  CUDA_PATH=/usr/local/cuda-12.9 cargo install --path backends/cuda --locked\n"
            "  CUDA_ARCHITECTURES=75 cargo install --path backends/cuda --locked\n"
            "For a Git install, replace --path backends/cuda with --git https://github.com/Jsewill/xchplot2 xchplot2-cuda.\n")
        message(FATAL_ERROR
            "xchplot2 (cuda-only): CUDA Toolkit ${_nvcc_major}.x dropped codegen for "
            "sm_${_min_arch} (Pascal / Volta / pre-Turing).\n"
            "\n"
            "Detected:\n"
            "  nvcc ${_nvcc_major}.x at ${_xchplot2_nvcc}\n"
            "  target arch: sm_${_min_arch} (from CMAKE_CUDA_ARCHITECTURES=${CMAKE_CUDA_ARCHITECTURES})\n"
            "\n"
            ${_fix_block})
    endif()
endif()

# Keep every native target nvcc supports. For a newer GPU, its driver can
# JIT PTX from the highest compute capability at or below the GPU's own.
if(_xchplot2_nvcc)
    execute_process(COMMAND "${_xchplot2_nvcc}" --list-gpu-arch
        OUTPUT_VARIABLE _nvcc_arch_out RESULT_VARIABLE _nvcc_arch_rc ERROR_QUIET)
    set(_supported)
    if(_nvcc_arch_rc EQUAL 0)
        string(REPLACE "\n" ";" _arches "${_nvcc_arch_out}")
        foreach(_entry IN LISTS _arches)
            string(STRIP "${_entry}" _entry)
            if(_entry MATCHES "^compute_([0-9]+)$")
                list(APPEND _supported "${CMAKE_MATCH_1}")
            endif()
        endforeach()
    endif()
    list(SORT _supported COMPARE NATURAL ORDER DESCENDING)
    set(_targets)
    foreach(_entry IN LISTS CMAKE_CUDA_ARCHITECTURES)
        string(REGEX REPLACE "^(sm_|compute_)" "" _entry "${_entry}")
        if(_supported AND _entry MATCHES "^([0-9]+)(-(real|virtual))?$")
            set(_arch "${CMAKE_MATCH_1}")
            list(FIND _supported "${_arch}" _found)
            if(_found EQUAL -1)
                set(_ptx "")
                foreach(_candidate IN LISTS _supported)
                    if(_candidate LESS_EQUAL _arch)
                        set(_ptx "${_candidate}")
                        break()
                    endif()
                endforeach()
                if(NOT _ptx)
                    message(FATAL_ERROR "xchplot2: nvcc cannot emit native code or compatible PTX for sm_${_arch}. Its supported targets are ${_supported}.")
                endif()
                message(WARNING "xchplot2: nvcc cannot emit sm_${_arch}. Using compute_${_ptx} PTX for the driver to JIT on this GPU.")
                set(_entry "${_ptx}-virtual")
            endif()
        endif()
        list(APPEND _targets "${_entry}")
    endforeach()
    list(REMOVE_DUPLICATES _targets)
    set(CMAKE_CUDA_ARCHITECTURES "${_targets}")
endif()
# Hand enable_language(CUDA) the nvcc the find_program above located.
# CMake's built-in toolkit search covers CUDAToolkit_ROOT / CUDA_PATH /
# $PATH / /usr/local/cuda — but NOT /opt/cuda, where Arch's `cuda` package
# installs it, and which only reaches PATH via /etc/profile.d/cuda.sh (a
# login-shell-only hook). Without this, configure dies with "Failed to find
# nvcc. Please set the CUDAToolkit_ROOT variable" on a host whose toolkit we
# found, ran, and version-checked seconds earlier.
if(_xchplot2_nvcc AND NOT DEFINED CMAKE_CUDA_COMPILER AND "$ENV{CUDACXX}" STREQUAL "")
    get_filename_component(_xchplot2_nvcc_bin  "${_xchplot2_nvcc}" DIRECTORY)
    get_filename_component(_xchplot2_nvcc_root "${_xchplot2_nvcc_bin}" DIRECTORY)
    set(CMAKE_CUDA_COMPILER "${_xchplot2_nvcc}"
        CACHE FILEPATH "nvcc located by xchplot2")
    if(NOT DEFINED CUDAToolkit_ROOT)
        set(CUDAToolkit_ROOT "${_xchplot2_nvcc_root}"
            CACHE PATH "CUDA toolkit root located by xchplot2")
    endif()
    message(STATUS "xchplot2: nvcc ${_xchplot2_nvcc} "
                   "(CUDAToolkit_ROOT=${_xchplot2_nvcc_root})")
endif()
unset(_xchplot2_nvcc CACHE)
