# Shared reference headers and source provenance for both grow builds.
# Construction and farming compatibility use their explicit saved identities;
# legacy checkpoints and plans retain their original exact-build guards.
include_guard(GLOBAL)
include("${CMAKE_CURRENT_LIST_DIR}/ComputeWorker.cmake")

function(pos2_grow_prepare upstream_dir output_include)
    pos2_worker_prepare("${upstream_dir}" grow_dir)
    set(${output_include} "${grow_dir}" PARENT_SCOPE)
endfunction()

function(pos2_grow_identity target upstream_dir)
    cmake_parse_arguments(grow "GPU;NETWORK" "" "" ${ARGN})
    get_filename_component(repo_dir "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/.." ABSOLUTE)
    set(host_dir "${repo_dir}/src/host")
    # Only source roots are globbed. Build-local patched copies cannot enter
    # discovery recursively when a build directory lives inside the checkout.
    file(GLOB_RECURSE upstream_sources CONFIGURE_DEPENDS
        "${upstream_dir}/src/*.hpp" "${upstream_dir}/src/*.h"
        "${upstream_dir}/src/*.c" "${upstream_dir}/src/*.cpp"
        "${upstream_dir}/lib/fse/*.c" "${upstream_dir}/lib/fse/*.h")
    list(APPEND upstream_sources "${upstream_dir}/lib/fse/CMakeLists.txt")
    set(identity "ordinary-group-grow\n")
    foreach(source IN LISTS upstream_sources)
        file(SHA256 "${source}" digest)
        file(RELATIVE_PATH name "${upstream_dir}" "${source}")
        string(APPEND identity "upstream/${name}:${digest}\n")
    endforeach()
    set(local_sources)
    foreach(name CpuPlotMemory.hpp CpuTableStorage.hpp CpuTables.hpp GroupPlotter.cpp GroupPlotter.hpp GroupOptions.hpp GroupGpu.hpp GroupConstructionCache.hpp GroupDashboard.hpp DashboardAppearance.hpp DashboardPreferences.hpp GroupDashboardStyle.hpp ConfigFile.hpp GroupDashboardFeed.hpp ComputePoolChoice.hpp GroupHardwareTelemetry.hpp GroupFarmService.hpp GroupComputeSettings.hpp GroupEngine.hpp GroupCodec.hpp GroupMembers.hpp GroupPacked.hpp
                 CpuPlotTuning.hpp CpuReplay.hpp SortedBin.hpp NumaTopology.hpp NumaTopology.cpp HostCgroup.hpp
                 HostMemory.hpp JoiningThread.hpp FileReservation.hpp ShellArgument.hpp
                 PlotParameters.hpp PlotNames.hpp GroupOutputIndex.hpp PlotFileWriterParallel.hpp PlotOutputTemp.hpp
                 BatchPlotter.hpp BatchGpuSelection.hpp BenchStats.hpp GpuPlotter.hpp GpuPipeline.hpp GpuReplay.hpp
                 MultiGpuPipelineParallel.hpp VramBudget.hpp PoolSizing.hpp ResidentSizing.hpp MatchSizing.hpp
                 GroupStaging.hpp GroupStorage.hpp GroupStorageTopology.hpp GroupVolumeCapacity.hpp GroupFilePlacement.hpp
                 GroupMergerfsFile.hpp GroupMounts.hpp GroupMergeState.hpp GroupMerge.hpp GroupExternal.hpp
                 GroupScratch.hpp GroupScratchBudget.hpp GroupScratchHistory.hpp GroupWriter.hpp GroupCheckpointPolicy.hpp GroupPolicy.hpp GroupFarming.hpp GroupFarmState.hpp
                 GroupDashboardWeb.hpp GroupFillForecast.hpp
                 GroupFarmPreview.hpp GroupFarmUpdate.hpp GroupFarmProgress.hpp GroupFarmControlState.hpp GroupFarmControl.hpp GroupFarmParent.hpp
                 GroupFarmOwner.hpp GroupFarmMembership.hpp GroupFarmMetadata.hpp GroupMarket.hpp GroupFarmMigration.hpp GroupFarmRetirement.hpp
                 GroupFarmFile.hpp GroupFarmInventory.hpp GroupFarmCoverage.hpp GroupFarmResources.hpp GroupFarmReplotResources.hpp
                 GroupLocalFarmingService.hpp GroupFarmFilterReader.hpp GroupFarmFilterSchedule.hpp GroupFarmFilterScope.hpp GroupFarmSignage.hpp
                 GroupFarmAdapters.hpp GroupFarmAdapterProcess.hpp GroupHarvesterProfile.hpp GroupCalibrationProcess.hpp
                 GroupPlotterLimits.hpp GroupFarmOptions.hpp GroupFarmDestinations.hpp GroupFarmSelection.hpp
                 GroupFarmPace.hpp GroupFarmAdmission.hpp GroupFarmReplotReview.hpp GroupFarmReplotCopies.hpp GroupFarmReplotWorkloads.hpp
                 GroupFarmReplotCapacity.hpp GroupFarmReplotSources.hpp
                 ComputeAddress.hpp ComputeNetwork.hpp ComputeIdentity.hpp ComputeSession.hpp
                 GroupFarmComputeResources.hpp GroupCheckpoint.hpp GroupConstructionIdentity.hpp GroupFormat.hpp GroupFile.hpp GroupPublication.hpp GroupNativeIdentity.hpp WindowsFile.hpp Random.hpp Json.hpp Utf8.hpp ComputeThreads.hpp ComputeGenerationWindow.hpp)
        list(APPEND local_sources "${host_dir}/${name}")
    endforeach()
    list(APPEND local_sources "${repo_dir}/tools/xchplot2/group_options.cpp"
        "${repo_dir}/tools/xchplot2/group_commands.cpp" "${repo_dir}/tools/xchplot2/group_commands.hpp"
        "${repo_dir}/tools/xchplot2/pace_options.hpp" "${repo_dir}/tools/xchplot2/size_options.hpp"
        "${repo_dir}/tools/xchplot2/device_options.hpp" "${repo_dir}/tools/xchplot2/runtime_options.hpp"
        "${host_dir}/PlotRuntimeOptions.hpp"
        "${repo_dir}/contrib/pos2-inline-aes.patch"
        "${repo_dir}/contrib/pos2-plotter-output-move.patch"
        "${repo_dir}/contrib/pos2-worker-thread-limit.patch"
        "${repo_dir}/contrib/pos2-sparse-index.patch"
        "${repo_dir}/contrib/pos2-inclusive-range.patch"
        "${repo_dir}/cmake/ComputeWorker.cmake"
        "${repo_dir}/cmake/GroupPlotter.cmake")
    if(CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64|arm64|ARM64")
        list(APPEND local_sources "${repo_dir}/contrib/pos2-arm-cuda.patch")
    endif()
    if(grow_NETWORK OR XCHPLOT2_BUILD_GROUP_POOL)
        foreach(name ComputeNetwork.cpp ComputePool.hpp ComputePool.cpp ComputeIdentity.cpp ComputeSession.cpp
                     ComputeDiscovery.hpp ComputeDiscovery.cpp ComputeWorker.hpp ComputeWorker.cpp
                     ComputeCompatibility.cpp SharedSnapshot.hpp GroupRemoteCodec.hpp)
            list(APPEND local_sources "${host_dir}/${name}")
        endforeach()
        list(APPEND local_sources "${repo_dir}/cmake/ComputePool.cmake")
        string(APPEND identity "network-compute:1\n")
    endif()
    file(GLOB_RECURSE keygen_sources CONFIGURE_DEPENDS "${repo_dir}/keygen-rs/src/*.rs")
    list(APPEND local_sources ${keygen_sources}
        "${repo_dir}/keygen-rs/Cargo.toml" "${repo_dir}/keygen-rs/Cargo.lock"
        "${repo_dir}/keygen-rs/include/pos2_keygen.h"
        "${CMAKE_CURRENT_SOURCE_DIR}/CMakeLists.txt")
    if(grow_GPU)
        if(XCHPLOT2_CUDA_AJ)
            string(APPEND identity "cuda-aj:1\n")
        endif()
        if(XCHPLOT2_BACKEND STREQUAL "cuda" AND XCHPLOT2_CUDA_COMPACT_INDEX)
            string(APPEND identity "cuda-compact-index:1\n")
        endif()
        pos2_producer_sources("${repo_dir}" gpu_sources)
        file(GLOB modules CONFIGURE_DEPENDS "${repo_dir}/cmake/*.cmake")
        list(APPEND local_sources ${modules})
        list(APPEND local_sources ${gpu_sources}
            "${repo_dir}/contrib/pos2-solver-candidates.patch"
            "${repo_dir}/contrib/pos2-solver-thread-limit.patch")
        if(XCHPLOT2_BUILD_CUDA)
            list(APPEND local_sources "${repo_dir}/contrib/cccl-arch-list.patch")
        endif()
        string(APPEND identity
            "gpu:${XCHPLOT2_BACKEND}:${XCHPLOT2_AES_ROUND}:${ACPP_TARGETS}:${XCHPLOT2_BUILD_CUDA}:${CMAKE_CUDA_ARCHITECTURES}:${XCHPLOT2_INSTRUMENT_MATCH}\n")
    else()
        # The CPU reference consumes the shared device declarations through
        # the controller and batch options, without the GPU producer sources.
        foreach(name AsyncErrorLog.hpp DeviceIds.hpp GpuDeviceList.hpp GpuPci.hpp)
            list(APPEND local_sources "${repo_dir}/src/gpu/${name}")
        endforeach()
    endif()
    if(NOT grow_NETWORK)
        list(APPEND local_sources "${repo_dir}/tools/xchplot2/group_reference.cpp")
    endif()
    # Desktop producer sources already include the shared host headers.
    list(REMOVE_DUPLICATES local_sources)
    foreach(source IN LISTS local_sources)
        file(SHA256 "${source}" digest)
        file(RELATIVE_PATH name "${repo_dir}" "${source}")
        string(APPEND identity "${name}:${digest}\n")
    endforeach()
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
        ${upstream_sources} ${local_sources})
    string(SHA256 identity "${identity}")
    target_compile_definitions(${target} PRIVATE "GROW_IDENTITY=\"${identity}\"")
endfunction()
