include_guard(GLOBAL)

# Patch private copies, then update compiler inputs only when their bytes change.
function(xchplot2_patch_headers source_dir output_dir)
    cmake_parse_arguments(PARSE_ARGV 2 overlay "FULL_TREE" "ARM_PATCH" "HEADERS;PATCHES")
    if(overlay_ARM_PATCH AND CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64|arm64|ARM64")
        set(overlay_FULL_TREE ON)
        list(PREPEND overlay_PATCHES "${overlay_ARM_PATCH}")
    endif()
    if(overlay_FULL_TREE)
        # Relative includes in pos2-chip must see the same private platform headers.
        file(GLOB_RECURSE overlay_HEADERS CONFIGURE_DEPENDS LIST_DIRECTORIES false
            RELATIVE "${source_dir}" "${source_dir}/*")
    endif()
    set(stage "${output_dir}-patch")
    foreach(header IN LISTS overlay_HEADERS)
        configure_file("${source_dir}/${header}" "${stage}/${header}" COPYONLY)
    endforeach()
    foreach(patch IN LISTS overlay_PATCHES)
        # A Git checkout above the build directory must not own these paths.
        execute_process(COMMAND "${CMAKE_COMMAND}" -E env --unset=GIT_DIR --unset=GIT_WORK_TREE
            "GIT_CEILING_DIRECTORIES=${CMAKE_CURRENT_BINARY_DIR}"
            "${GIT_EXECUTABLE}" apply --ignore-space-change "${patch}"
            WORKING_DIRECTORY "${stage}" COMMAND_ERROR_IS_FATAL ANY)
        set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${patch}")
    endforeach()
    foreach(header IN LISTS overlay_HEADERS)
        configure_file("${stage}/${header}" "${output_dir}/${header}" COPYONLY)
    endforeach()
endfunction()
