cmake_minimum_required(VERSION 3.22)
project(xchplot2_browser LANGUAGES C CXX)

if(NOT EMSCRIPTEN)
    message(FATAL_ERROR "Run emcmake cmake to build the browser CPU check")
endif()

get_filename_component(repo "${CMAKE_CURRENT_SOURCE_DIR}/../.." ABSOLUTE)
if(NOT DEFINED POS2_REFERENCE_DIR)
    include(FetchContent)
    FetchContent_Declare(pos2_reference
        GIT_REPOSITORY https://github.com/Chia-Network/pos2-chip
        GIT_TAG 077c692b51a32cde748e6a8f1ccefe5354c81fa8
        SOURCE_SUBDIR .no-cmakelists-here)
    FetchContent_MakeAvailable(pos2_reference)
    set(POS2_REFERENCE_DIR "${pos2_reference_SOURCE_DIR}")
endif()
add_subdirectory("${POS2_REFERENCE_DIR}/lib/fse" fse EXCLUDE_FROM_ALL)

# A single CPU lane in a dedicated browser worker. No pthreads, shared
# memory, GPU runtime or access to a phone's filesystem is required.
add_executable(plotter plotter.cpp "${repo}/src/host/NumaTopology.cpp"
    "${POS2_REFERENCE_DIR}/src/pos/sha/sha256.c")
target_compile_features(plotter PRIVATE cxx_std_20)
target_include_directories(plotter PRIVATE "${repo}/src" "${POS2_REFERENCE_DIR}/src")
target_link_libraries(plotter PRIVATE fse)
target_compile_options(plotter PRIVATE "$<$<COMPILE_LANGUAGE:CXX>:-fwasm-exceptions>")
target_link_options(plotter PRIVATE -fwasm-exceptions
    -sENVIRONMENT=worker -sMODULARIZE=1 -sEXPORT_NAME=BrowserPlotter
    -sINVOKE_RUN=0 -sEXPORTED_RUNTIME_METHODS=FS,callMain
    # Small practice jobs still start with a small heap. k28 uses the
    # three-pass CPU layout and never puts a full output file in MEMFS.
    -sALLOW_MEMORY_GROWTH=1 -sMAXIMUM_MEMORY=3584MB -sSTACK_SIZE=1MB)

file(READ "${repo}/LICENSE" license)
file(READ "${repo}/NOTICE" notice)
file(READ "${POS2_REFERENCE_DIR}/LICENSE" pos2)
file(READ "${POS2_REFERENCE_DIR}/lib/fse/LICENSE" fse)
file(READ "${EMSCRIPTEN_ROOT_PATH}/LICENSE" emscripten)
set(licenses "${notice}\n${license}\n\npos2-chip\n${pos2}\n\nFSE\n${fse}\n\nEmscripten\n${emscripten}")
string(REGEX REPLACE "[ \t]+\n" "\n" licenses "${licenses}")
string(STRIP "${licenses}" licenses)
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/licenses.txt" "${licenses}\n")
install(FILES "${CMAKE_CURRENT_BINARY_DIR}/plotter.js"
              "${CMAKE_CURRENT_BINARY_DIR}/plotter.wasm"
              "${CMAKE_CURRENT_BINARY_DIR}/licenses.txt" DESTINATION .)
