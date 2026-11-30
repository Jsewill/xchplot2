# Refresh source provenance at build time, including incremental builds after
# a commit. The CLI and the private release inventory use the same observation.
if(CMAKE_SCRIPT_MODE_FILE)
    cmake_minimum_required(VERSION 3.24)
    set(revision "unknown source")
    set(source_revision "unknown source")
    find_package(Git QUIET)
    if(GIT_FOUND)
        execute_process(COMMAND "${GIT_EXECUTABLE}" -C "${SOURCE_DIR}" rev-parse --show-toplevel
            OUTPUT_VARIABLE root OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
        file(REAL_PATH "${SOURCE_DIR}" source_root)
        if(root STREQUAL source_root)
            execute_process(COMMAND "${GIT_EXECUTABLE}" -C "${SOURCE_DIR}" log -1 --no-show-signature "--format=%H %h" --abbrev=12 HEAD
                OUTPUT_VARIABLE commit OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET
                RESULT_VARIABLE result)
            if(result EQUAL 0 AND commit MATCHES "^([0-9a-f]+) ([0-9a-f]+)$")
                set(full "${CMAKE_MATCH_1}")
                set(short "${CMAKE_MATCH_2}")
                execute_process(COMMAND "${GIT_EXECUTABLE}" -C "${SOURCE_DIR}" diff --quiet "${full}" --
                    RESULT_VARIABLE dirty ERROR_QUIET)
                if(dirty EQUAL 0)
                    set(revision "${short}")
                    set(source_revision "${full}")
                elseif(dirty EQUAL 1)
                    set(revision "${short}-dirty")
                    set(source_revision "${full}-dirty")
                endif()
            endif()
        endif()
    endif()
    file(CONFIGURE OUTPUT "${OUTPUT}" CONTENT
        "#pragma once\n#define XCHPLOT2_VERSION \"@VERSION@\"\n#define XCHPLOT2_REVISION \"@revision@\"\n" @ONLY)
    cmake_path(GET OUTPUT PARENT_PATH version_dir)
    file(CONFIGURE OUTPUT "${version_dir}/SourceRevision.txt" CONTENT "@source_revision@\n" @ONLY)
else()
    set(_xchplot2_version_dir "${CMAKE_CURRENT_BINARY_DIR}/xchplot2-version")
    add_custom_target(xchplot2_version
        COMMAND "${CMAKE_COMMAND}" "-DSOURCE_DIR=${CMAKE_CURRENT_SOURCE_DIR}"
            "-DVERSION=${PROJECT_VERSION}" "-DOUTPUT=${_xchplot2_version_dir}/BuildVersion.hpp"
            -P "${CMAKE_CURRENT_LIST_FILE}"
        BYPRODUCTS "${_xchplot2_version_dir}/BuildVersion.hpp" "${_xchplot2_version_dir}/SourceRevision.txt"
        VERBATIM)
    function(xchplot2_target_version target)
        add_dependencies(${target} xchplot2_version)
        target_include_directories(${target} PRIVATE "${_xchplot2_version_dir}")
    endfunction()

    # Other targets also refresh BuildVersion.hpp. Keep the revision of the
    # executable that was actually linked and selected by cmake --install.
    function(xchplot2_record_installed_revision target)
        set(linked "${_xchplot2_version_dir}/${target}-$<CONFIG>.revision")
        add_custom_command(TARGET ${target} POST_BUILD
            COMMAND "${CMAKE_COMMAND}" -E copy_if_different "${_xchplot2_version_dir}/SourceRevision.txt" "${linked}"
            BYPRODUCTS "${linked}" VERBATIM)
        install(CODE "file(COPY_FILE \"${linked}\" \"${_xchplot2_version_dir}/InstalledRevision.txt\" ONLY_IF_DIFFERENT)")
    endfunction()
endif()
