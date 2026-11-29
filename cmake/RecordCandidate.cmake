# Keep the binding between the candidate and its qualification tools private.
list(GET CPACK_PACKAGE_FILES 0 archive)
get_filename_component(name "${archive}" NAME)
file(SHA256 "${archive}" candidate)
file(SHA256 "${CPACK_XCHPLOT2_BUILD_DIR}/BUILDINFO.txt" inventory)
file(WRITE "${CPACK_XCHPLOT2_BUILD_DIR}/candidate.sha256"
    "${candidate}  ${name}\n${inventory}  BUILDINFO.txt\n")
