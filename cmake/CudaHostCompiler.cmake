include_guard(DIRECTORY)

# Match CMakeDetermineCUDACompiler's command selection for all probes.
# Leave CUDACXX intact so enable_language(CUDA) also gets its arguments.
if(CMAKE_CUDA_COMPILER)
    # A toolchain can supply a list. After compiler identification CMake
    # keeps the executable and its required arguments separately.
    set(_xchplot2_nvcc_args "${CMAKE_CUDA_COMPILER}")
    list(POP_FRONT _xchplot2_nvcc_args _xchplot2_nvcc)
    if("${_xchplot2_nvcc_args}" STREQUAL "")
        separate_arguments(_xchplot2_nvcc_args NATIVE_COMMAND "${CMAKE_CUDA_COMPILER_ARG1}")
    endif()
elseif(NOT "$ENV{CUDACXX}" STREQUAL "")
    get_filename_component(_xchplot2_nvcc "$ENV{CUDACXX}" PROGRAM PROGRAM_ARGS _xchplot2_nvcc_args)
    separate_arguments(_xchplot2_nvcc_args NATIVE_COMMAND "${_xchplot2_nvcc_args}")
else()
    # An unset hint must not add /bin ahead of the selected toolkit.
    set(_x2_cuda_hints)
    foreach(_root IN ITEMS "${CUDAToolkit_ROOT}" "$ENV{CUDAToolkit_ROOT}" "$ENV{CUDA_PATH}" "$ENV{CUDA_HOME}")
        if(NOT "${_root}" STREQUAL "")
            list(APPEND _x2_cuda_hints "${_root}/bin")
        endif()
    endforeach()
    find_program(_xchplot2_nvcc nvcc NO_CACHE HINTS ${_x2_cuda_hints} PATHS /opt/cuda/bin /usr/local/cuda/bin)
endif()

# Cargo reuses the CMake build tree across environment changes. Remember
# the inputs that CMake would otherwise read only on a fresh configure.
string(SHA256 _x2_cuda_command
    "${_xchplot2_nvcc}\n$ENV{CUDACXX}\n$ENV{CUDAHOSTCXX}\n$ENV{NVCC_CCBIN}")
if(NOT CMAKE_SCRIPT_MODE_FILE)
    set(XCHPLOT2_CUDA_COMMAND "${_x2_cuda_command}" CACHE INTERNAL "CUDA compiler selection for Cargo")
endif()

set(X2_HAVE_NVCC FALSE)
if(_xchplot2_nvcc)
    execute_process(COMMAND "${_xchplot2_nvcc}" ${_xchplot2_nvcc_args} --version
        RESULT_VARIABLE _x2_nvcc_rc OUTPUT_VARIABLE _x2_nvcc_version ERROR_QUIET)
    if(_x2_nvcc_rc EQUAL 0)
        set(X2_HAVE_NVCC TRUE)
        if(_x2_nvcc_version MATCHES "release ([0-9]+)")
            set(X2_NVCC_MAJOR "${CMAKE_MATCH_1}")
        endif()
    endif()
endif()

# Rolling distros can ship a GCC newer than nvcc supports. Probe the selected
# toolkit before enabling CUDA in either build. Honor explicit host compilers.
function(xchplot2_select_cuda_host_compiler)
    if(NOT CMAKE_SYSTEM_NAME STREQUAL "Linux" OR NOT _xchplot2_nvcc OR CMAKE_CUDA_HOST_COMPILER
       OR NOT "$ENV{CUDAHOSTCXX}" STREQUAL "" OR NOT "$ENV{NVCC_CCBIN}" STREQUAL ""
       OR _xchplot2_nvcc_args MATCHES "(^|;)(-ccbin|--compiler-bindir)(=|;|$)")
        return()
    endif()
    set(_x2_cuda_probe "${CMAKE_BINARY_DIR}/CMakeFiles/xchplot2-cuda-host")
    file(WRITE "${_x2_cuda_probe}.cu"
        "#include <type_traits>\n__global__ void k(){}\nint main(){return 0;}\n")
    execute_process(COMMAND "${_xchplot2_nvcc}" ${_xchplot2_nvcc_args} -std=c++20
        -c "${_x2_cuda_probe}.cu" -o "${_x2_cuda_probe}.o"
        RESULT_VARIABLE _x2_ccbin_rc OUTPUT_QUIET ERROR_QUIET)
    if(NOT _x2_ccbin_rc EQUAL 0)
        file(GLOB _x2_ccbins
            "/usr/bin/g++-[0-9]*" "/usr/bin/clang++-[0-9]*"
            "/usr/lib/llvm*/bin/clang++" "/usr/lib64/llvm*/bin/clang++"
            "/opt/llvm*/bin/clang++")
        list(SORT _x2_ccbins COMPARE NATURAL ORDER DESCENDING)
        foreach(_x2_ccbin IN LISTS _x2_ccbins)
            execute_process(COMMAND "${_xchplot2_nvcc}" ${_xchplot2_nvcc_args} -std=c++20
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
endfunction()
