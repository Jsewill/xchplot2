# CUDA compatibility policy shared by Cargo and standalone CMake.
# The shared selector has already filtered every visible NVIDIA architecture
# against the project and toolkit floors. Honor CMake's native SASS-only mode.
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES OR CMAKE_CUDA_ARCHITECTURES STREQUAL "native")
    if(X2_CUDA_ARCHITECTURES)
        if(CMAKE_CUDA_ARCHITECTURES STREQUAL "native")
            list(TRANSFORM X2_CUDA_ARCHITECTURES APPEND "-real" OUTPUT_VARIABLE CMAKE_CUDA_ARCHITECTURES)
        else()
            set(CMAKE_CUDA_ARCHITECTURES "${X2_CUDA_ARCHITECTURES}")
        endif()
    elseif(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
        if(XCHPLOT2_BACKEND STREQUAL "cuda" AND CMAKE_SYSTEM_PROCESSOR MATCHES "^(aarch64|arm64|ARM64)$")
            set(CMAKE_CUDA_ARCHITECTURES 87)
        else()
            set(CMAKE_CUDA_ARCHITECTURES 89)
        endif()
    endif()
endif()

# Reject unsupported explicit targets before enable_language(CUDA) reports
# an opaque compiler identification failure. A retry must keep the backend
# and all requested GPU generations, including mixed Pascal/Turing systems.
include("${CMAKE_CURRENT_LIST_DIR}/CudaHostCompiler.cmake")
if(DEFINED X2_NVCC_MAJOR AND X2_NVCC_MAJOR LESS 12)
    message(FATAL_ERROR "xchplot2 requires CUDA Toolkit 12 or newer for C++20. The selected nvcc (${_xchplot2_nvcc}) reports CUDA ${X2_NVCC_MAJOR}.x. Set CUDACXX or CMAKE_CUDA_COMPILER to a newer nvcc and use a fresh build directory.")
endif()
set(_numeric_arches)
set(_requested_arches)
foreach(_entry IN LISTS CMAKE_CUDA_ARCHITECTURES)
    string(REGEX REPLACE "^(sm_|compute_)" "" _entry "${_entry}")
    if(_entry MATCHES "^([0-9]+)(-(real|virtual))?$")
        list(APPEND _numeric_arches "${CMAKE_MATCH_1}")
        list(APPEND _requested_arches "${_entry}")
    endif()
endforeach()
if(_numeric_arches)
    list(REMOVE_DUPLICATES _numeric_arches)
    list(SORT _numeric_arches COMPARE NATURAL)
    list(GET _numeric_arches 0 _min_arch)
    if(_min_arch LESS 50)
        message(FATAL_ERROR "xchplot2: sm_${_min_arch} is below the sm_50 minimum. Choose a supported architecture or use the SYCL build without CUDA.")
    endif()
    if(X2_NVCC_MAJOR GREATER_EQUAL 13 AND _min_arch LESS 75)
        if(XCHPLOT2_BACKEND STREQUAL "cuda")
            set(_package xchplot2-cuda)
            set(_package_dir backends/cuda)
            set(_backend cuda)
        else()
            set(_package xchplot2)
            set(_package_dir .)
            set(_backend sycl)
        endif()
        if(_x2_windows_arm64)
            message(FATAL_ERROR "xchplot2: Windows ARM64 requires sm_75 or newer. Remove sm_${_min_arch} from CMAKE_CUDA_ARCHITECTURES or use a machine that supports this GPU.")
        elseif(WIN32)
            message(FATAL_ERROR "xchplot2: CUDA Toolkit ${X2_NVCC_MAJOR}.x dropped codegen for sm_${_min_arch}. Install CUDA Toolkit 12.9 and rerun your CMake command with Ninja, a new build directory and these PowerShell arguments:\n"
                "  '-DCMAKE_CUDA_COMPILER=C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v12.9/bin/nvcc.exe' "
                "'-DCMAKE_CUDA_ARCHITECTURES=${_requested_arches}'")
        endif()
        message(FATAL_ERROR
            "xchplot2: CUDA Toolkit ${X2_NVCC_MAJOR}.x dropped codegen for sm_${_min_arch}.\n"
            "Selected compiler: ${_xchplot2_nvcc}\n"
            "Use CUDA 12.9 to include every requested GPU. From the checkout root,\n"
            "choose the command for your build and adjust the nvcc path as needed.\n"
            "  cmake -S . -B build-${_backend}-12 -DXCHPLOT2_BACKEND=${_backend} "
            "-DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.9/bin/nvcc "
            "-DCMAKE_CUDA_ARCHITECTURES='${_requested_arches}'\n"
            "  CUDA_ARCHITECTURES='${_requested_arches}' CUDACXX=/usr/local/cuda-12.9/bin/nvcc cargo install --path ${_package_dir} --locked\n"
            "  ./scripts/build-container.sh --gpu nvidia --backend ${_backend} --cuda-arch '${_numeric_arches}'\n"
            "For a Git install, set both variables above and retry the original ${_package} command.\n"
            "For a container, run the build script on the host to select the CUDA 12.9 image.")
    endif()
endif()

# Keep every native target nvcc supports. For a newer GPU, its driver can
# JIT PTX from the highest compute capability at or below the GPU's own.
if(_xchplot2_nvcc)
    execute_process(COMMAND "${_xchplot2_nvcc}" ${_xchplot2_nvcc_args} --list-gpu-arch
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
