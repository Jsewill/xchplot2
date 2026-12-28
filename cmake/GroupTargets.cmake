# Ordinary grouped construction and shared compute are part of the installed
# Linux and Windows CLI. Only the GPU adapter needs AdaptiveCpp; the controller, codecs and
# network services use the native host compiler, like pos2_gpu_host.
if(CMAKE_SYSTEM_NAME MATCHES "^(Linux|Windows)$")
    find_package(Threads REQUIRED)
    include(cmake/GroupPlotter.cmake)
    pos2_grow_prepare("${POS2_CHIP_DIR}" _pos2_grow_include)
    include(cmake/ComputePool.cmake)
    pos2_pool_targets("${POS2_CHIP_DIR}" "${_pos2_grow_include}")

    if(XCHPLOT2_BACKEND STREQUAL "cuda")
        add_library(xchplot2_group_gpu OBJECT backends/cuda/src/host/GroupGpu.cpp)
        target_include_directories(xchplot2_group_gpu PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
    else()
        add_library(xchplot2_group_gpu OBJECT src/host/GroupGpu.cpp)
        x2_add_sycl_to_target(TARGET xchplot2_group_gpu SOURCES src/host/GroupGpu.cpp)
    endif()
    target_compile_features(xchplot2_group_gpu PRIVATE cxx_std_20)
    target_link_libraries(xchplot2_group_gpu PRIVATE pos2_gpu_host)
    target_compile_definitions(xchplot2_compute_worker_host PRIVATE GROW_GPU_BACKEND=1)
    target_link_libraries(xchplot2_compute_worker_host PRIVATE pos2_gpu_host pos2_keygen)

    add_library(xchplot2_groups STATIC src/host/GroupPlotter.cpp src/host/ComputeSession.cpp
        $<TARGET_OBJECTS:xchplot2_group_gpu>)
    target_compile_features(xchplot2_groups PRIVATE cxx_std_20)
    target_compile_definitions(xchplot2_groups PRIVATE
        XCHPLOT2_GROUP_COMMANDS=1 GROW_GPU_BACKEND=1 GROW_POOL_NETWORK=1)
    target_include_directories(xchplot2_groups BEFORE PRIVATE
        "${_pos2_grow_include}" "${POS2_CHIP_DIR}/src" "${POS2_CHIP_DIR}/src/plot"
        ${_xchplot2_cuda_include})
    target_link_libraries(xchplot2_groups PUBLIC xchplot2_compute_worker_host pos2_gpu_host pos2_keygen Threads::Threads)
    pos2_grow_identity(xchplot2_groups "${POS2_CHIP_DIR}" GPU NETWORK)
    target_sources(xchplot2_cli PRIVATE tools/xchplot2/group_options.cpp tools/xchplot2/group_commands.cpp
        tools/xchplot2/browser_worker.cpp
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
    foreach(target ${pos2_group_hash_tests}
                   xchplot2_compute_worker_test xchplot2_compute_worker_client_test compute_compatibility_test)
        if(TARGET ${target})
            target_link_libraries(${target} PRIVATE pos2_keygen)
        endif()
    endforeach()
    if(XCHPLOT2_BACKEND STREQUAL "sycl")
        add_executable(xchplot2_group_gpu_packed_test tools/parity/group_gpu_packed_test.cpp)
        x2_add_sycl_to_target(TARGET xchplot2_group_gpu_packed_test
            SOURCES tools/parity/group_gpu_packed_test.cpp)
        target_compile_features(xchplot2_group_gpu_packed_test PRIVATE cxx_std_20)
        target_include_directories(xchplot2_group_gpu_packed_test PRIVATE src "${POS2_CHIP_DIR}/src")
        set_target_properties(xchplot2_group_gpu_packed_test PROPERTIES
            RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/tools/parity")
    endif()
    target_link_libraries(xchplot2_compute_pool_owner_test PRIVATE pos2_keygen)
    foreach(target xchplot2_compute_worker xchplot2_compute_pool_codec_test xchplot2_compute_pool_owner_test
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
