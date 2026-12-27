# ----------------------------------------------------------------------------
# pos2_keygen — Rust staticlib that wraps chia-rs (BLS + compute_plot_id_v2)
# so the standalone plotter can derive v2 plot_ids + memos without the chia
# Python toolchain.
#
# Built via cargo in keygen-rs/. We shell out to cargo from a custom_command
# rather than taking the Corrosion dependency, to keep the build system
# self-contained.
# ----------------------------------------------------------------------------
set(POS2_KEYGEN_CRATE_DIR "${CMAKE_SOURCE_DIR}/keygen-rs")
set(POS2_KEYGEN_TARGET_DIR "${CMAKE_BINARY_DIR}/keygen-rs-target")
set(POS2_KEYGEN_STATIC_LIB "${POS2_KEYGEN_TARGET_DIR}/release/${CMAKE_STATIC_LIBRARY_PREFIX}pos2_keygen${CMAKE_STATIC_LIBRARY_SUFFIX}")

# Resolve `cargo` once, with HINTS for the rustup default install
# location ($HOME/.cargo/bin). rustup writes its PATH entry to
# ~/.bashrc / ~/.profile / ~/.cargo/env at install time, but a non-
# login `ssh host "cmd"` shell doesn't source any of those — so a
# CI-style invocation that ran `install-deps.sh` and then immediately
# tried `cmake --build` from the same ssh session would otherwise
# fail to find cargo on PATH. Using find_program with HINTS makes
# the build pick up rustup's cargo regardless of shell login state.
find_program(POS2_CARGO_EXECUTABLE cargo
    HINTS "$ENV{HOME}/.cargo/bin"
          "$ENV{CARGO_HOME}/bin"
          "/root/.cargo/bin"
    DOC "Path to the rustup-installed cargo")
if(NOT POS2_CARGO_EXECUTABLE)
    message(FATAL_ERROR
        "xchplot2: cargo not found. Install Rust via rustup "
        "(scripts/install-deps.sh handles this) and re-run cmake. "
        "rustup's default install drops cargo at ~/.cargo/bin/cargo.")
endif()

set(_pos2_keygen_env "CARGO_TARGET_DIR=${POS2_KEYGEN_TARGET_DIR}")
if(_x2_windows_arm64)
    # chia-pos2 0.4.2 uses an anonymous struct in its MSVC ARM64 fallback.
    # cc-rs omits its default /W4 when CXXFLAGS is set. Keep /W4 and /WX
    # and allow just that extension in the Rust build's ARM64 C++ code.
    list(APPEND _pos2_keygen_env
        "CXXFLAGS_aarch64_pc_windows_msvc=/W4 /wd4201 $ENV{CXXFLAGS_aarch64_pc_windows_msvc}")
endif()
if(CMAKE_MSVC_RUNTIME_LIBRARY STREQUAL "MultiThreaded")
    list(APPEND _pos2_keygen_env "RUSTFLAGS=$ENV{RUSTFLAGS} -C target-feature=+crt-static")
endif()

# Collect the sources so CMake knows when to rebuild.
file(GLOB_RECURSE POS2_KEYGEN_SRCS CONFIGURE_DEPENDS
    "${POS2_KEYGEN_CRATE_DIR}/src/*.rs"
    "${POS2_KEYGEN_CRATE_DIR}/Cargo.toml"
    "${POS2_KEYGEN_CRATE_DIR}/Cargo.lock"
    "${CMAKE_SOURCE_DIR}/tools/phone/*"
    "${CMAKE_SOURCE_DIR}/tools/market/*"
)

add_custom_command(
    OUTPUT "${POS2_KEYGEN_STATIC_LIB}"
    COMMAND ${CMAKE_COMMAND} -E env
            ${_pos2_keygen_env}
            ${POS2_CARGO_EXECUTABLE} build --release --locked --features phone,market --manifest-path=${POS2_KEYGEN_CRATE_DIR}/Cargo.toml
    DEPENDS ${POS2_KEYGEN_SRCS}
    WORKING_DIRECTORY "${POS2_KEYGEN_CRATE_DIR}"
    COMMENT "cargo build --release (pos2_keygen Rust shim)"
    VERBATIM
)
add_custom_target(pos2_keygen_build DEPENDS "${POS2_KEYGEN_STATIC_LIB}")

add_library(pos2_keygen STATIC IMPORTED GLOBAL)
set_target_properties(pos2_keygen PROPERTIES
    IMPORTED_LOCATION "${POS2_KEYGEN_STATIC_LIB}"
    INTERFACE_INCLUDE_DIRECTORIES "${POS2_KEYGEN_CRATE_DIR}/include"
)
add_dependencies(pos2_keygen pos2_keygen_build)

# Rust staticlibs link in std, which needs these system libs at final link.
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    target_link_libraries(pos2_keygen INTERFACE pthread dl m)
elseif(WIN32)
    target_link_libraries(pos2_keygen INTERFACE ws2_32 userenv bcrypt ntdll advapi32 dbghelp synchronization)
endif()
