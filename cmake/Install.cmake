option(XCHPLOT2_PACKAGE "Configure binary release packaging" OFF)
if(XCHPLOT2_PACKAGE)
    include(cmake/Packaging.cmake)
else()
    # For local installs the two commands can share a prefix. Release
    # archives continue to contain bin/xchplot2 in their own directory.
    if(XCHPLOT2_BACKEND STREQUAL "cuda")
        set(_xchplot2_program xchplot2-cuda)
    else()
        set(_xchplot2_program xchplot2)
    endif()
    include(GNUInstallDirs)
    install(PROGRAMS "$<TARGET_FILE:xchplot2>" DESTINATION "${CMAKE_INSTALL_BINDIR}"
        RENAME "${_xchplot2_program}${CMAKE_EXECUTABLE_SUFFIX}")
endif()
