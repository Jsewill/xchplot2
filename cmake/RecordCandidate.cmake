# Keep the binding between the candidate and its qualification tools private.
list(GET CPACK_PACKAGE_FILES 0 archive)
get_filename_component(name "${archive}" NAME)
file(STRINGS "${CPACK_XCHPLOT2_BUILD_DIR}/xchplot2-version/InstalledRevision.txt" source_revision)
string(REGEX REPLACE "-dirty$" "" object_id "${source_revision}")
string(LENGTH "${object_id}" id_length)
if(NOT object_id MATCHES "^[0-9a-f]+$" OR NOT (id_length EQUAL 40 OR id_length EQUAL 64))
    message(FATAL_ERROR "Release packaging requires a build from an identifiable Git revision")
endif()
configure_file("${CPACK_XCHPLOT2_BUILD_DIR}/BUILDINFO.txt.in" "${CPACK_XCHPLOT2_BUILD_DIR}/BUILDINFO.txt" @ONLY)
file(SHA256 "${archive}" candidate)
file(SHA256 "${CPACK_XCHPLOT2_BUILD_DIR}/BUILDINFO.txt" inventory)
file(WRITE "${CPACK_XCHPLOT2_BUILD_DIR}/candidate.sha256"
    "${candidate}  ${name}\n${inventory}  BUILDINFO.txt\n")
