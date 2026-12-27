// build.rs — drive the existing CMake build to produce the static libs
// linked by the xchplot2 and xchplot2-cuda Cargo packages.
//
// The CMake build is the authoritative one (CUDA, separable compilation,
// pos2-chip FetchContent, the keygen-rs Rust shim). We just call it from
// here so a `cargo install` works end-to-end on a machine with the build
// dependencies listed in INSTALL.md for the selected backend.

use std::env;
use std::path::{Path, PathBuf};
use std::process::Command;

/// Pass the full inventory to the same target policy as standalone CMake.
fn cuda_capabilities() -> String {
    Command::new("nvidia-smi")
        .args(["--query-gpu=compute_cap", "--format=csv,noheader,nounits"])
        .output().ok()
        .and_then(|out| String::from_utf8(out.stdout).ok()).unwrap_or_default()
}

/// Canonical CUDA Toolkit install prefixes — the same roots that
/// scripts/install-deps.sh and CMakeLists.txt already probe:
///   /opt/cuda        Arch / CachyOS / Manjaro (pacman `cuda`)
///   /usr/local/cuda  NVIDIA's .run and .deb installers, NGC / RunPod
///                    images, `cuda-toolkit-X-Y` — usually a symlink to a
///                    versioned /usr/local/cuda-X.Y sibling, which we also
///                    scan (newest first) in case the symlink is absent.
fn cuda_prefixes() -> Vec<PathBuf> {
    let mut prefixes = vec![
        PathBuf::from("/opt/cuda"),
        PathBuf::from("/usr/local/cuda"),
    ];
    if let Ok(entries) = std::fs::read_dir("/usr/local") {
        let mut versioned: Vec<(u32, u32, PathBuf)> = entries
            .filter_map(|e| e.ok())
            .map(|e| e.path())
            .filter_map(|p| {
                let name = p.file_name()?.to_str()?.to_string();
                let ver = name.strip_prefix("cuda-")?;
                let mut parts = ver.split('.');
                let major: u32 = parts.next()?.parse().ok()?;
                let minor: u32 = parts.next().and_then(|m| m.parse().ok()).unwrap_or(0);
                Some((major, minor, p))
            })
            .collect();
        // Sort on the parsed version, newest first. Sorting the strings would
        // rank cuda-9.2 above cuda-12.8, and since this list is the last-resort
        // probe that would silently select an ancient toolkit on a host with no
        // /usr/local/cuda symlink — trading a clean "no nvcc" error for a
        // cryptic C++20 failure deep inside nvcc.
        versioned.sort_by(|a, b| b.0.cmp(&a.0).then(b.1.cmp(&a.1)));
        prefixes.extend(versioned.into_iter().map(|(_, _, path)| path));
    }
    prefixes
}

/// True when this path is an nvcc that actually executes. Runs
/// `nvcc --version` rather than testing the exec bit so a stale symlink
/// or a wrong-arch binary doesn't pass.
fn nvcc_runs(nvcc: &Path) -> bool {
    nvcc.is_file()
        && Command::new(nvcc)
            .arg("--version")
            .output()
            .map(|o| o.status.success())
            .unwrap_or(false)
}

/// Resolve nvcc to an absolute, runnable path.
///
/// Probe order: $CUDAToolkit_ROOT / $CUDA_PATH / $CUDA_HOME (an explicit
/// override wins) → $PATH → the canonical install prefixes. The env vars
/// deliberately outrank PATH: that is CMake's own CUDAToolkit precedence,
/// and it is how a user picks between several installed toolkits when a
/// stale nvcc also sits on PATH.
///
/// The last step is the one that earns its keep. Distro packages do not all
/// leave nvcc on a default PATH: Arch's `cuda` installs it to /opt/cuda/bin
/// and front-loads PATH from /etc/profile.d/cuda.sh — which calls
/// append_path(), a helper defined in /etc/profile, so it only fires in a
/// *login* shell. The shell that just ran install-deps.sh therefore cannot
/// see nvcc, and a PATH-only probe concludes "no CUDA Toolkit" on a box that
/// demonstrably has one — failing the build with an error telling the user
/// to install what they just installed.
fn find_nvcc() -> Option<PathBuf> {
    // CMake parses an explicit compiler command and any required arguments.
    if env::var_os("CUDACXX").is_some_and(|v| !v.is_empty()) {
        return None;
    }
    let mut candidates: Vec<PathBuf> = Vec::new();
    for var in ["CUDAToolkit_ROOT", "CUDA_PATH", "CUDA_HOME"] {
        if let Ok(root) = env::var(var) {
            if !root.is_empty() {
                candidates.push(PathBuf::from(root).join("bin").join("nvcc"));
            }
        }
    }
    if let Ok(path) = env::var("PATH") {
        candidates.extend(env::split_paths(&path).map(|dir| dir.join("nvcc")));
    }
    candidates.extend(cuda_prefixes().iter().map(|p| p.join("bin").join("nvcc")));
    candidates.into_iter().find(|c| nvcc_runs(c))
}

/// Probe /sys/class/drm for a display-class PCI device with Intel's
/// vendor ID (0x8086). Used as a heuristic to default
/// XCHPLOT2_BUILD_CUDA=OFF on Intel hosts, mirroring what rocminfo
/// already does for AMD. Returns false on non-Linux or when the sysfs
/// path isn't accessible — callers fall back to the next signal.
fn detect_intel_gpu() -> bool {
    let entries = match std::fs::read_dir("/sys/class/drm") {
        Ok(d) => d,
        Err(_) => return false,
    };
    for entry in entries.flatten() {
        let name = entry.file_name();
        let name = name.to_string_lossy();
        // Skip connector nodes like card0-DP-1; we only want the card itself.
        if !name.starts_with("card") || name.contains('-') {
            continue;
        }
        let vendor = entry.path().join("device/vendor");
        if let Ok(v) = std::fs::read_to_string(&vendor) {
            if v.trim() == "0x8086" {
                return true;
            }
        }
    }
    false
}

/// PCI fallback when nvidia-smi cannot report compute capabilities.
fn nvidia_gpu_present() -> bool {
    let entries = match std::fs::read_dir("/sys/class/drm") {
        Ok(d) => d,
        Err(_) => return false,
    };
    for entry in entries.flatten() {
        let name = entry.file_name();
        let name = name.to_string_lossy();
        if !name.starts_with("card") || name.contains('-') {
            continue;
        }
        let vendor = entry.path().join("device/vendor");
        if let Ok(v) = std::fs::read_to_string(&vendor) {
            if v.trim() == "0x10de" {
                return true;
            }
        }
    }
    false
}

/// Does the host have any AMD GPU detectable by rocminfo? Independent
/// of which ACPP_TARGETS string we pick (including RDNA1 generic SSCP).
/// The GPU is still present and BUILD_CUDA detection
/// should still see it as "AMD host, skip CUDA TUs".
///
/// Falls back to /sys/class/drm vendor-ID probe (0x1002) when rocminfo
/// isn't on $PATH at build time. That happens reliably when users
/// install ROCm via /opt/rocm/bin without sourcing /etc/profile.d/rocm.sh
/// in the shell that runs `cargo install`, or run `cargo install` under
/// systemd / sudo / chroot where the parent shell's PATH is stripped.
/// Without the fallback the BUILD_CUDA selector falls through to the
/// `nvcc present → ON, "CI fallback"` arm, the build links CUB, and the
/// streaming pipeline dies on first sort dispatch against the AMD card.
fn amd_gpu_present() -> bool {
    if let Ok(out) = Command::new("rocminfo").output() {
        if out.status.success() {
            if let Ok(s) = std::str::from_utf8(&out.stdout) {
                if s.lines().any(|l| {
                    l.trim().strip_prefix("Name:")
                        .map(|rest| rest.trim().starts_with("gfx"))
                        .unwrap_or(false)
                }) {
                    return true;
                }
            }
        }
    }
    // PCI fallback — same pattern as detect_intel_gpu(). Doesn't need any
    // user-space tools, only readable sysfs (true on every Linux host
    // with the amdgpu / radeon kernel module loaded).
    let entries = match std::fs::read_dir("/sys/class/drm") {
        Ok(d) => d,
        Err(_) => return false,
    };
    for entry in entries.flatten() {
        let name = entry.file_name();
        let name = name.to_string_lossy();
        if !name.starts_with("card") || name.contains('-') {
            continue;
        }
        let vendor = entry.path().join("device/vendor");
        if let Ok(v) = std::fs::read_to_string(&vendor) {
            if v.trim() == "0x1002" {
                return true;
            }
        }
    }
    false
}

/// Supply each AMD architecture so TargetSelection.cmake can select a
/// portable target on mixed-ISA hosts.
fn detect_amd_gfx() -> Option<String> {
    let out = Command::new("rocminfo").output().ok()?;
    if !out.status.success() { return None; }
    let text = std::str::from_utf8(&out.stdout).ok()?;
    let targets: Vec<_> = text.lines().filter_map(|line| line.trim().strip_prefix("Name:"))
        .map(str::trim).filter(|name| name.starts_with("gfx")).collect();
    Some(targets.join(";"))
}

/// Probe whether `cmd` is on PATH and runnable. Used by preflight()
/// to detect missing toolchain pieces before cmake gets to fail with
/// a cryptic message.
fn command_runs(cmd: &str) -> bool {
    Command::new(cmd)
        .arg("--version")
        .output()
        .map(|o| o.status.success())
        .unwrap_or(false)
}

/// Detect a container engine on PATH, preferring podman (matches
/// scripts/build-container.sh's default). Used to phrase the preflight
/// panic differently when the user already has tooling that lets them
/// skip the host-side install entirely.
fn detect_container_engine() -> Option<&'static str> {
    if command_runs("podman") { return Some("podman"); }
    if command_runs("docker") { return Some("docker"); }
    None
}

/// Walk critical build-time prerequisites and return human-readable
/// names of anything missing. Cargo install users in particular don't
/// read the Build section of README.md (and don't expect to need to),
/// so a friendly preflight is much better than letting CMake or
/// AdaptiveCpp fail with cryptic errors deep into a build.
fn preflight(build_cuda_on: bool, have_nvcc: bool) -> Vec<String> {
    let mut missing: Vec<String> = vec![];
    if !command_runs("cmake") {
        missing.push("cmake (3.24+) — apt install cmake / dnf install cmake / pacman -S cmake".into());
    }
    if !command_runs("c++") && !command_runs("g++") && !command_runs("clang++") {
        missing.push("C++20 compiler (g++ ≥ 13 or clang++ ≥ 18) — apt install build-essential, dnf install gcc-c++, or pacman -S base-devel".into());
    }
    if build_cuda_on && !have_nvcc && env::var_os("CUDACXX").is_some_and(|v| !v.is_empty()) {
        missing.push("CUDACXX cannot run nvcc --version. Check the compiler path and its arguments, or unset CUDACXX for automatic detection.".into());
    } else if build_cuda_on && !have_nvcc {
        missing.push(
            "nvcc (CUDA Toolkit 12+) — XCHPLOT2_BUILD_CUDA=ON requested, but no runnable \
             nvcc on $PATH, under $CUDA_PATH / $CUDA_HOME, or in /opt/cuda or /usr/local/cuda*.\n    \
             If the toolkit IS installed somewhere else, point us at it:\n      \
             export CUDA_PATH=/path/to/cuda    # the dir holding bin/nvcc"
                .into(),
        );
    }
    missing
}

fn main() {
    // Give each backend its own install identity and CMake cache. Both
    // manifests compile the same sources from the workspace root.
    let native = env::var("CARGO_PKG_NAME").as_deref() == Ok("xchplot2-cuda");
    let package_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    let manifest_dir = if native {
        package_dir.parent().and_then(Path::parent).expect("backends/cuda package")
    } else {
        package_dir.as_path()
    };
    let out_dir      = PathBuf::from(env::var("OUT_DIR").unwrap());
    let cmake_build  = out_dir.join("cmake-build");
    std::fs::create_dir_all(&cmake_build).expect("create cmake-build dir");

    // Cargo accepts a target override for cross-builds. The CMake configure
    // resolves automatic targets against the selected nvcc, including PTX.
    let cuda_arch = env::var("CUDA_ARCHITECTURES").ok().filter(|v| !v.is_empty())
        .or_else(|| env::var("CUDAARCHS").ok().filter(|v| !v.is_empty()));
    let amd_gpu = !native && amd_gpu_present();
    let intel_gpu = !native && detect_intel_gpu();
    let nvidia_gpu = nvidia_gpu_present();
    let capabilities = cuda_capabilities();
    let reported_capability = capabilities.lines().any(|line| line.trim().parse::<f64>().is_ok());
    // Keep a headless build and its recovery instructions on the same
    // target, even when CMake is the missing prerequisite.
    let headless_native = (native && cuda_arch.is_none() && !reported_capability).then(|| {
        if env::var("CARGO_CFG_TARGET_ARCH").as_deref() == Ok("aarch64") { "87" } else { "89" }
    });
    // An explicit request still needs the toolkit on a host without an
    // NVIDIA GPU, even when CMake is missing and cannot run target selection.
    let enabled = |value: &str| matches!(value.to_ascii_uppercase().as_str(), "ON" | "TRUE" | "YES" | "Y" | "1");
    let cuda_requested = native || match env::var("XCHPLOT2_BUILD_CUDA") {
        Ok(value) if !value.is_empty() => enabled(&value),
        _ => cuda_arch.as_deref().is_some_and(|arch| arch != "native"),
    };
    let level_zero = !native && env::var("WITH_LEVEL_ZERO_BACKEND").is_ok_and(|value| enabled(&value));
    // A visible GPU need not be a build target, e.g. a CPU-only desktop install.
    let requested_targets = env::var("ACPP_TARGETS").unwrap_or_default();
    let omp_only = requested_targets == "omp" && !level_zero;
    // The ROCm container accepts a single gfx ISA, or generic for a mixed build.
    let mut hip_targets = requested_targets.split(';').filter_map(|t| t.strip_prefix("hip:"));
    let hip_target = hip_targets.next().map(|target| {
        if hip_targets.next().is_none() && target.strip_prefix("gfx")
            .is_some_and(|isa| !isa.is_empty() && isa.bytes().all(|b| b.is_ascii_hexdigit())) {
            target
        } else {
            "generic"
        }
    });
    let selection = cmake_build.join("target-selection.txt");

    // Git installs can start outside the checkout. Quote the absolute paths
    // for the shell and point Compose at the same source as the build script.
    let root = manifest_dir.display().to_string().replace('\'', "'\\''");
    let host_install = |build_cuda_on: bool, nvidia_gpu: bool| {
        let args = if native {
            " --gpu nvidia --no-acpp"
        } else if build_cuda_on && level_zero {
            " --gpu nvidia --level-zero on"
        } else if build_cuda_on && !nvidia_gpu {
            " --gpu nvidia"
        } else if !build_cuda_on && hip_target.is_some() {
            if level_zero { " --gpu amd --level-zero on" } else { " --gpu amd" }
        } else if level_zero {
            " --gpu intel"
        } else if (build_cuda_on || !omp_only) && (nvidia_gpu || amd_gpu || intel_gpu) {
            "" // Keep automatic detection for mixed-vendor hosts.
        } else {
            // The installer needs a GPU vendor. CPU builds use no GPU toolkit.
            return format!("See Manual dependencies in '{root}/INSTALL.md'.");
        };
        format!("Install the build dependencies on the host:\n      '{root}/scripts/install-deps.sh'{args}\n\
            If install-deps.sh just ran, check its last lines for the failed package.")
    };

    // Missing CMake prevents target selection. Use the same recovery steps
    // for that case and for dependencies checked after selection.
    let check_prerequisites = |build_cuda_on: bool, nvidia_gpu: bool, have_nvcc: bool| {
        let missing = preflight(build_cuda_on, have_nvcc);
        if missing.is_empty() { return; }
        let host_install = host_install(build_cuda_on, nvidia_gpu);
        let bullets = missing.join("\n  - ");
        // Pair build-container.sh's vendor with its service in compose.yaml.
        let (gpu, service) = if native {
            ("nvidia", "native-cuda")
        } else if !build_cuda_on && omp_only {
            ("cpu", "cpu")
        } else if !build_cuda_on && hip_target.is_some() {
            ("amd", "rocm")
        } else if !build_cuda_on && level_zero {
            ("intel", "intel")
        } else if nvidia_gpu || build_cuda_on {
            ("nvidia", "cuda")
        } else if amd_gpu {
            ("amd", "rocm")
        } else if intel_gpu {
            ("intel", "intel")
        } else {
            ("cpu", "cpu")
        };
        let vendor_note = if !build_cuda_on && matches!(gpu, "amd" | "intel") {
            "AMD and Intel builds do not require nvidia-smi or nvcc.\n\n"
        } else {
            ""
        };
        let mut container_args = String::from(if native { " --backend cuda" } else { "" });
        // Compose selects the toolkit from a numeric list. Keep each GPU
        // generation even when CMake requested only SASS or PTX for it.
        if gpu == "nvidia" {
            if let Some(list) = cuda_arch.as_deref().or(headless_native) {
                let arches: Vec<_> = list.split(';').map(|arch| {
                    let arch = arch.strip_prefix("sm_").or_else(|| arch.strip_prefix("compute_")).unwrap_or(arch);
                    arch.strip_suffix("-real").or_else(|| arch.strip_suffix("-virtual")).unwrap_or(arch)
                }).collect();
                if arches.iter().all(|arch| !arch.is_empty() && !arch.starts_with('0')
                                     && arch.bytes().all(|b| b.is_ascii_digit())) {
                    container_args.push_str(&format!(" --cuda-arch '{}'", arches.join(";")));
                }
            }
        } else if let Some(target) = hip_target {
            container_args.push_str(&format!(" --amd-target {target}"));
        }
        let (engine, setup) = match detect_container_engine() {
            Some(engine) => (engine, ""),
            None => ("podman", "Install Podman with Compose first. For Docker Compose, \
                replace podman with docker in both commands.\n      "),
        };
        // GPU services need device access. A headless builder
        // can check the installed command directly in the image.
        let check = if (gpu == "nvidia" && !reported_capability) || (gpu == "intel" && !intel_gpu)
            || (gpu == "amd" && !amd_gpu) {
            format!("{engine} run --rm xchplot2:{service} --version")
        } else {
            format!("{engine} compose -f '{root}/compose.yaml' run --rm {service} devices -v")
        };
        panic!("\nxchplot2: build prerequisites missing:\n  - {bullets}\n\n\
            {vendor_note}{host_install}\n\n\
            Or build and check the container image\n      \
            {setup}'{root}/scripts/build-container.sh' --engine {engine} --gpu {gpu}{container_args}\n      \
            {check}\n");
    };
    let cuda_command = env::var_os("CUDACXX").filter(|v| !v.is_empty());
    let fallback = find_nvcc();
    if !command_runs("cmake") {
        check_prerequisites(cuda_requested, nvidia_gpu || reported_capability,
                            cuda_command.is_some() || fallback.is_some());
    }
    let mut select = Command::new("cmake");
    select.arg(format!("-DX2_HAVE_NVIDIA={nvidia_gpu}"))
        .arg(format!("-DX2_CUDA_CAPABILITIES={capabilities}"))
        .arg(format!("-DX2_CARGO_NVCC={}", fallback.as_deref().unwrap_or(Path::new("")).display()))
        .arg(format!("-DX2_HAVE_AMD={amd_gpu}"))
        .arg(format!("-DX2_HAVE_INTEL={intel_gpu}"))
        .arg(format!("-DX2_AMD_GFX={}", if native { String::new() } else { detect_amd_gfx().unwrap_or_default() }))
        .arg(format!("-DX2_SELECTION_OUTPUT={}", selection.display()));
    if let Some(arch) = &cuda_arch {
        select.arg(format!("-DCMAKE_CUDA_ARCHITECTURES={arch}"));
    }
    if native {
        select.arg("-DXCHPLOT2_BUILD_CUDA=ON");
    } else {
        for var in ["ACPP_TARGETS", "XCHPLOT2_BUILD_CUDA"] {
            if let Ok(value) = env::var(var) {
                select.arg(format!("-D{var}={value}"));
            }
        }
    }
    let status = select.arg("-P").arg(manifest_dir.join("cmake/TargetSelection.cmake"))
        .status().expect("failed to invoke cmake — is it installed?");
    assert!(status.success(), "CMake target selection failed");
    let selected = std::fs::read_to_string(selection).expect("read CMake target selection");
    let mut values = selected.lines();
    let acpp_targets = values.next().expect("AdaptiveCpp target selection").to_string();
    let build_cuda = values.next().expect("CUDA build selection").to_string();
    let nvidia_gpu = matches!(values.next(), Some("ON" | "true"));
    let detected_arch = values.next().filter(|value| !value.is_empty());
    let command_id = values.next().expect("CUDA compiler selection");
    let nvcc = values.next().filter(|value| !value.is_empty()).map(Path::new);
    let cuda_arch = cuda_arch.as_deref().or(detected_arch).or(headless_native);
    if native {
        println!("cargo:warning=xchplot2: native CUDA");
        if cuda_arch.is_none() {
            panic!("No detected NVIDIA GPU is supported by this toolkit. Use a compatible CUDA version or set CUDA_ARCHITECTURES for a cross-build.");
        }
        if headless_native.is_some() && detected_arch.is_none() {
            println!("cargo:warning=No NVIDIA GPU detected. Set CUDA_ARCHITECTURES to override the fallback target.");
        }
    } else {
        println!("cargo:warning=xchplot2: ACPP_TARGETS={acpp_targets}");
        println!("cargo:warning=xchplot2: XCHPLOT2_BUILD_CUDA={build_cuda}");
    }
    if build_cuda == "ON" {
        if let Some(arches) = cuda_arch {
            println!("cargo:warning=xchplot2: CUDA target architectures: {arches}");
        }
    }

    check_prerequisites(build_cuda == "ON", nvidia_gpu, nvcc.is_some());

    // CMake performs nvcc floor/ceiling compatibility checks for both builds.

    // Cargo's job budget applies to CMake and its dependency bootstrap too.
    let jobs = env::var("CMAKE_BUILD_PARALLEL_LEVEL").ok().filter(|v| !v.is_empty())
        .or_else(|| env::var("NUM_JOBS").ok()).unwrap_or_else(|| "1".to_string());

    // ---- configure ----
    let mut configure = Command::new("cmake");
    configure
        .env("CMAKE_BUILD_PARALLEL_LEVEL", &jobs)
        .args([
            "-S", manifest_dir.to_str().unwrap(),
            "-B", cmake_build.to_str().unwrap(),
            "-DCMAKE_BUILD_TYPE=Release",
        ]);
    // A shared Cargo target directory can outlive a Git checkout. CMake
    // binds its cache to absolute paths, even across same-version installs.
    if let Ok(cache) = std::fs::read_to_string(cmake_build.join("CMakeCache.txt")) {
        let moved = cache.lines().any(|line| {
            line.strip_prefix("CMAKE_HOME_DIRECTORY:INTERNAL=")
                .is_some_and(|source| Path::new(source) != manifest_dir)
                || line.strip_prefix("CMAKE_CACHEFILE_DIR:INTERNAL=")
                    .is_some_and(|build| Path::new(build) != cmake_build)
        });
        // CUDACXX and CUDAHOSTCXX only initialize a new CMake cache.
        let changed_compiler = cache.lines().any(|line| line.starts_with("CMAKE_CUDA_COMPILER:"))
            && !cache.lines().any(|line| line.strip_prefix("XCHPLOT2_CUDA_COMMAND:INTERNAL=") == Some(command_id));
        if moved || changed_compiler {
            configure.arg("--fresh");
        }
    }
    if native {
        configure.arg("-DXCHPLOT2_BACKEND=cuda");
    } else {
        // Cargo reuses this build directory when the user changes prefixes.
        // A cached find_package result would bypass the new search paths.
        configure.arg("-DXCHPLOT2_BACKEND=sycl")
            .arg("-UAdaptiveCpp_DIR")
            .arg(format!("-DACPP_TARGETS={acpp_targets}"))
            .arg(format!("-DXCHPLOT2_BUILD_CUDA={build_cuda}"));
        if let Ok(value) = env::var("WITH_LEVEL_ZERO_BACKEND") {
            configure.arg(format!("-DWITH_LEVEL_ZERO_BACKEND={value}"));
        } else {
            configure.arg("-UWITH_LEVEL_ZERO_BACKEND");
        }
    }
    if let Some(arch) = cuda_arch {
        configure.arg(format!("-DCMAKE_CUDA_ARCHITECTURES={arch}"));
    } else {
        configure.arg("-UCMAKE_CUDA_ARCHITECTURES");
    }

    // Hand CMake the exact nvcc preflight just validated. enable_language(CUDA)
    // otherwise runs CMake's own toolkit search, which covers $CUDAToolkit_ROOT,
    // $CUDA_PATH, $PATH and /usr/local/cuda — but NOT /opt/cuda, where Arch puts
    // it. Without this, a host whose toolkit we version-checked seconds earlier
    // still fails configure with "Failed to find nvcc. Please set the
    // CUDAToolkit_ROOT variable." Passing it explicitly also removes any skew
    // between the nvcc we checked and the one CMake would have picked.
    if build_cuda == "ON" && cuda_command.is_none() {
        if let Some(nvcc) = nvcc {
            configure.arg(format!("-DCMAKE_CUDA_COMPILER={}", nvcc.display()));
            if let Some(root) = nvcc.parent().and_then(|bin| bin.parent()) {
                configure.arg(format!("-DCUDAToolkit_ROOT={}", root.display()));
            }
        }
    }

    let status = configure
        .status()
        .expect("failed to invoke cmake — is it installed?");
    if !status.success() {
        panic!("cmake configure failed. {}", host_install(build_cuda == "ON", nvidia_gpu));
    }

    // ---- build only the static libs we need; skip the cmake-built
    // executable (we're producing our own via cargo) and the parity tests.
    let status = Command::new("cmake")
        .args([
            "--build", cmake_build.to_str().unwrap(),
            "--target", "xchplot2_cli",
            "--parallel",
        ])
        .arg(&jobs)
        .status()
        .expect("failed to invoke cmake --build");
    if !status.success() {
        panic!("cmake build of xchplot2_cli failed");
    }

    // ---- tell rustc where each static lib lives ----
    let cb = cmake_build.display();
    println!("cargo:rustc-link-search=native={cb}");
    println!("cargo:rustc-link-search=native={cb}/fse");
    println!("cargo:rustc-link-search=native={cb}/keygen-rs-target/release");

    // Order matters: xchplot2_cli depends on pos2_gpu_host depends on pos2_gpu.
    // Wrap in --start-group/--end-group so the static linker resolves any
    // remaining cross-archive references without us having to pin order.
    //
    // --allow-multiple-definition: pos2_keygen.a is a Rust staticlib, so it
    // bundles its own copy of libstd (rust_eh_personality, ARGV_INIT_ARRAY,
    // EMPTY_PANIC). The host xchplot2 binary also brings in libstd. Both
    // copies come from the same toolchain and are bit-identical, so letting
    // the linker pick the first is safe. The clean alternative is to make
    // keygen-rs a Rust workspace member with crate-type = ["rlib"], but
    // that breaks the standalone CMake-only build path which expects a
    // staticlib for the cmake-built executable.
    println!("cargo:rustc-link-arg=-Wl,--allow-multiple-definition");
    println!("cargo:rustc-link-arg=-Wl,--start-group");
    println!("cargo:rustc-link-lib=static=xchplot2_cli");
    let group_link = cmake_build.join("group-link.txt");
    if group_link.exists() {
        println!("cargo:rustc-link-lib=static=xchplot2_groups");
        println!("cargo:rustc-link-lib=static=xchplot2_compute_worker_host");
        println!("cargo:rustc-link-lib=static=xchplot2_compute_network");
    }
    println!("cargo:rustc-link-lib=static=pos2_gpu_host");
    if !native {
        println!("cargo:rustc-link-lib=static=pos2_gpu");
    }
    println!("cargo:rustc-link-lib=static=pos2_keygen");
    println!("cargo:rustc-link-lib=static=fse");
    println!("cargo:rustc-link-lib=static=pos2_sha256");
    println!("cargo:rustc-link-arg=-Wl,--end-group");
    if group_link.exists() {
        for library in std::fs::read_to_string(&group_link)
            .expect("read grouped CLI TLS libraries")
            .lines()
        {
            if !library.is_empty() {
                println!("cargo:rustc-link-arg={library}");
            }
        }
    }

    if !native {
        link_adaptivecpp(&cmake_build, &acpp_targets);
    }

    // ---- CUDA runtime ----
    // Only needed when XCHPLOT2_BUILD_CUDA=ON — then the nvcc-compiled
    // TUs (SortCuda, AesGpu, AesGpuBitsliced) pull in cudart / cudadevrt.
    // On the AMD/Intel OFF path there's no CUDA Toolkit on the image and
    // nothing in the static archives references cudart, so emitting
    // `-lcudart` would make rust-lld fail with "unable to find library".
    if build_cuda == "ON" {
        // Order matters: the *first* libcudart_static.a the linker
        // finds wins. If the user has multiple toolkits installed and
        // /usr/local/cuda symlinks to a stale CUDA 11.x leftover, we'd
        // statically link the wrong runtime and fail on the v2 ABI.
        // Resolve the selected compiler's symlinks before searching
        // any fallback toolkit, including on ARM hosts.
        let nvcc_toolkit_root = nvcc.and_then(nvcc_canonical_toolkit_root);
        let cuda_root = env::var("CUDA_PATH")
            .or_else(|_| env::var("CUDA_HOME"))
            .ok()
            .or_else(|| nvcc_toolkit_root.clone())
            .unwrap_or_else(|| {
                for guess in ["/opt/cuda", "/usr/local/cuda"] {
                    if std::path::Path::new(guess).exists() { return guess.to_string(); }
                }
                "/opt/cuda".to_string()
            });
        // Search the per-target layouts used by NVIDIA's packages,
        // including Jetson (aarch64-linux) and SBSA servers.
        let search_toolkit = |root: &str| {
            for dir in ["lib64", "lib", "targets/x86_64-linux/lib",
                        "targets/aarch64-linux/lib", "targets/sbsa-linux/lib"] {
                println!("cargo:rustc-link-search=native={root}/{dir}");
            }
        };
        if let Some(ref root) = nvcc_toolkit_root {
            if root != &cuda_root { search_toolkit(root); }
        }
        search_toolkit(&cuda_root);
        // Distro-packaged CUDA fallbacks. Debian/Ubuntu's
        // `apt install nvidia-cuda-toolkit` ships libcudart_static.a /
        // libcudadevrt.a at the multi-arch path /usr/lib/x86_64-linux-gnu,
        // not the /usr/local/cuda layout the NVIDIA apt repo / runfile
        // installer uses. Fedora/RHEL parks them at /usr/lib64. Emit
        // both as additional search paths so cargo install works on
        // stock distro packages too. Gated on dir existence so we don't
        // pollute the search list on non-Linux hosts.
        for extra in ["/usr/lib/x86_64-linux-gnu", "/usr/lib64"] {
            if std::path::Path::new(extra).is_dir() {
                println!("cargo:rustc-link-search=native={extra}");
            }
        }
        // Static-link the CUDA runtime so we don't depend on whatever
        // libcudart.so happens to be earliest on the user's link path.
        // Reported failure was `undefined symbol: cudaGetDeviceProperties_v2`
        // — that symbol was added in CUDA 12.0; users with a stale
        // pre-12 libcudart.so somewhere on the linker path (mixed
        // installs, post-upgrade leftovers, certain WSL setups) saw
        // the linker resolve against the old lib even though nvcc
        // compiled against 12-era headers. libcudart_static.a is the
        // toolkit's own runtime, so it always matches our headers and
        // there's nothing to mismatch against. Costs ~600 KB of binary
        // size; eliminates a whole class of distro-install bugs.
        //
        // cudart_static drags in libculibos (CUDA's internal OS shim)
        // plus pthread/dl/rt (already linked below). cudadevrt is
        // .a-only (no .so) — separable-compilation device-code linker,
        // always static.
        println!("cargo:rustc-link-lib=static=cudart_static");
        println!("cargo:rustc-link-lib=static=culibos");
        println!("cargo:rustc-link-lib=static=cudadevrt");

        // WSL defensive rpath. libcudart_static's dlopen("libcuda.so.1")
        // needs /usr/lib/wsl/lib on the runtime loader path. WSL distros
        // usually set that up via /etc/ld.so.conf.d/ld.wsl.conf, but
        // non-wslg / custom images can be missing the entry — then the
        // binary installs fine but fails at first GPU call. Bake
        // /usr/lib/wsl/lib into the binary's runtime search path.
        //
        // --disable-new-dtags emits DT_RPATH (legacy) instead of
        // DT_RUNPATH. We need DT_RPATH because it propagates to dlopen
        // calls made from libraries linked into this binary (libcudart);
        // DT_RUNPATH only helps DT_NEEDED resolution we declare directly.
        //
        // No cost on non-WSL: loader hits the missing dir, skips it.
        println!("cargo:rustc-link-arg=-Wl,-rpath,/usr/lib/wsl/lib");
        println!("cargo:rustc-link-arg=-Wl,--disable-new-dtags");
    }

    if !native {
        link_hip(&acpp_targets);
    }

    // C++ stdlib + POSIX bits the static libs (Rust std + pthread inside
    // pos2_keygen, std::async + std::thread in pos2_gpu_host) reach for.
    println!("cargo:rustc-link-lib=stdc++");
    println!("cargo:rustc-link-lib=pthread");
    println!("cargo:rustc-link-lib=dl");
    println!("cargo:rustc-link-lib=m");
    println!("cargo:rustc-link-lib=rt");

    // ---- rebuild triggers ----
    if native {
        println!("cargo:rerun-if-changed={}", package_dir.display());
    }
    for p in &[
        "src", "tools", "keygen-rs/src", "keygen-rs/include", "keygen-rs/Cargo.toml",
        "keygen-rs/Cargo.lock", "CMakeLists.txt", "cmake", "contrib", "build.rs",
        "ci/release/adaptivecpp-level-zero-events.patch",
        "ci/release/adaptivecpp-level-zero-event-lifetime.patch",
    ] {
        println!("cargo:rerun-if-changed={}", manifest_dir.join(p).display());
    }
    // CMake refreshes the embedded revision on every build. Run it again when
    // a checkout advances even if no compiler input changed in that commit.
    if manifest_dir.join(".git").exists() {
        for name in ["HEAD", "index", "packed-refs", "refs"] {
            if let Ok(output) = Command::new("git").current_dir(manifest_dir)
                .args(["rev-parse", "--git-path", name]).output() {
                if output.status.success() {
                    let path = String::from_utf8_lossy(&output.stdout);
                    let path = manifest_dir.join(path.trim());
                    if path.exists() {
                        println!("cargo:rerun-if-changed={}", path.display());
                    }
                }
            }
        }
    }
    // Every env var read anywhere in this script must appear here, or a
    // user flipping it (e.g. XCHPLOT2_BUILD_CUDA=OFF after a failed
    // build) silently keeps the stale configuration.
    for var in &[
        "CMAKE_BUILD_PARALLEL_LEVEL",
        "CUDA_ARCHITECTURES",
        "CUDAARCHS",
        "CUDAToolkit_ROOT",
        "CUDACXX",
        "CUDAHOSTCXX",
        "NVCC_CCBIN",
        "PATH",
        "CUDA_PATH",
        "CUDA_HOME",
        "ACPP_TARGETS",
        "ACPP_PREFIX",
        "AdaptiveCpp_ROOT",
        "ROCM_PATH",
        "XCHPLOT2_BUILD_CUDA",
        "WITH_LEVEL_ZERO_BACKEND",
    ] {
        println!("cargo:rerun-if-env-changed={var}");
    }
    if !native {
        println!("cargo:rerun-if-env-changed=CMAKE_PREFIX_PATH");
        println!("cargo:rerun-if-env-changed=AdaptiveCpp_DIR");
    }
}

/// The symlink-resolved toolkit root of the compiler selected by CMake.
/// The directories under this root hold
/// the libcudart_static.a matching what nvcc compiled the .o against.
///
/// Returns None if no nvcc is reachable — caller falls back to the
/// legacy /opt/cuda / /usr/local/cuda probe.
fn nvcc_canonical_toolkit_root(nvcc: &Path) -> Option<String> {
    let real = std::fs::canonicalize(nvcc).ok()?;
    let toolkit = real.parent().and_then(|bin| bin.parent())?;
    toolkit.to_str().map(String::from)
}

fn link_adaptivecpp(cmake_build: &Path, acpp_targets: &str) {
    // ---- AdaptiveCpp runtime ----
    // The static archives produced by CMake reference hipsycl::rt::* symbols
    // that live in libacpp-rt + libacpp-common (shared). CMake writes the
    // exact lib directory to $cmake_build/acpp-prefix.txt during configure;
    // honour that, then $ACPP_PREFIX / standard locations as fallbacks.
    let acpp_lib_dir = std::fs::read_to_string(cmake_build.join("acpp-prefix.txt"))
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .or_else(|| env::var("ACPP_PREFIX").ok().map(|p| format!("{p}/lib")))
        .or_else(|| env::var("AdaptiveCpp_ROOT").ok().map(|p| format!("{p}/lib")))
        .unwrap_or_else(|| {
            for guess in ["/opt/adaptivecpp/lib", "/usr/local/lib",
                          "/usr/lib/x86_64-linux-gnu", "/usr/lib"] {
                if std::path::Path::new(&format!("{guess}/libacpp-rt.so")).exists() {
                    return guess.to_string();
                }
            }
            "/opt/adaptivecpp/lib".to_string()
        });
    println!("cargo:rustc-link-search=native={acpp_lib_dir}");
    println!("cargo:rustc-link-arg=-Wl,-rpath,{acpp_lib_dir}");
    println!("cargo:rustc-link-lib=acpp-rt");
    println!("cargo:rustc-link-lib=acpp-common");

    // ---- LLVM OpenMP runtime (SYCL→OMP backend) ----
    // AdaptiveCpp's OMP backend lowers SYCL nd_range kernels to OpenMP
    // parallel loops. The compiled .o files reference libomp's runtime
    // symbols (__kmpc_fork_call, __kmpc_global_thread_num, __kmpc_barrier,
    // __kmpc_for_static_init_8u / _fini). cc / rust-lld don't auto-link
    // libomp — pos2_gpu's SYCL TUs would then fail to link with
    //
    //   rust-lld: error: undefined symbol: __kmpc_fork_call
    //
    // Only fire on builds where ACPP_TARGETS includes "omp"; HIP and
    // SSCP-with-CUDA backends translate to their own runtimes and don't
    // need libomp at link time.
    //
    // Locations:
    //   Ubuntu/Debian (apt libomp-18-dev): /usr/lib/llvm-18/lib/libomp.so
    //   Arch (pacman openmp):              /usr/lib/libomp.so
    //   AdaptiveCpp install (bundled):     $ACPP_PREFIX/lib/libomp.so
    if acpp_targets.split(';').any(|t| t.trim() == "omp") {
        for guess in ["/usr/lib/llvm-18/lib", "/usr/lib/llvm-19/lib",
                      "/usr/lib/llvm-20/lib", "/usr/lib"] {
            if std::path::Path::new(&format!("{guess}/libomp.so")).exists()
                || std::path::Path::new(&format!("{guess}/libomp.so.5")).exists() {
                println!("cargo:rustc-link-search=native={guess}");
                println!("cargo:rustc-link-arg=-Wl,-rpath,{guess}");
                break;
            }
        }
        println!("cargo:rustc-link-lib=omp");
    }
}

fn link_hip(acpp_targets: &str) {
    // ---- HIP runtime ----
    // When ACPP_TARGETS is "hip:gfxXXXX", AdaptiveCpp's HIP backend
    // compiles SYCL kernels into HIP fat binaries whose host-side
    // launcher stubs reference __hipPushCallConfiguration /
    // __hipRegisterFatBinary / hipLaunchKernel from libamdhip64. Without
    // -lamdhip64 rust-lld fails with "undefined symbol: __hip*".
    // Honour $ROCM_PATH if set, else fall back to /opt/rocm (standard
    // bare-metal + all official ROCm container images).
    // Link libamdhip64 whenever ROCm is reachable, not just when
    // ACPP_TARGETS is hip-prefixed. ACPP_TARGETS=generic (SSCP JIT) on
    // an AMD host still needs the HIP runtime at load time —
    // librt-backend-hip.so dlopens libamdhip64, but glibc doesn't walk
    // the binary's RUNPATH for transitive backend deps. By making
    // libamdhip64 a direct dependency of the binary, the loader pulls
    // it in at startup via RUNPATH, and AdaptiveCpp's runtime dlopen
    // finds the already-loaded handle. Without this, an AMD-host
    // build with the new RDNA1 default (generic instead of the
    // gfx1013 spoof) fails at first queue construction with
    // "No matching device" because HIP can't initialise.
    //
    // The SSCP path emits no host-side HIP symbol references. Wrap the
    // resolved runtime path with --no-as-needed/--as-needed below so it
    // stays in DT_NEEDED, matching CMakeLists.txt's HIP runtime link.
    let rocm_root = env::var("ROCM_PATH")
        .unwrap_or_else(|_| "/opt/rocm".to_string());
    // <root>/lib is AMD's own installer layout. Multilib distros package the
    // runtime elsewhere — Fedora's rocm-hip ships /usr/lib64/libamdhip64.so and
    // has no /opt/rocm at all — so probing only <root>/lib missed it entirely
    // there. On a hip:gfx* target that merely cost us the positional-path trick
    // below (the -l fallback still resolves from the default search path), but
    // on ACPP_TARGETS=generic the whole block was skipped, and per the note
    // above that means libamdhip64 never reaches DT_NEEDED, the HIP backend
    // never initialises, and the plotter runs on the OpenMP host device while
    // reporting success. That is the RDNA1 default path, so it was reachable.
    let amdhip_lib = [format!("{rocm_root}/lib"), format!("{rocm_root}/lib64"),
                      "/usr/lib/x86_64-linux-gnu".to_string(),
                      "/usr/lib64".to_string(), "/usr/lib".to_string()]
        .into_iter()
        .map(|dir| format!("{dir}/libamdhip64.so"))
        .find(|path| std::path::Path::new(path).exists());
    if acpp_targets.starts_with("hip:") || amdhip_lib.is_some() {
        println!("cargo:rustc-link-search=native={rocm_root}/lib");
        println!("cargo:rustc-link-search=native={rocm_root}/hip/lib");
        println!("cargo:rustc-link-arg=-Wl,-rpath,{rocm_root}/lib");
        if let Some(ref amdhip_lib) = amdhip_lib {
            let libdir = std::path::Path::new(amdhip_lib)
                .parent()
                .map(|p| p.display().to_string())
                .unwrap_or_else(|| format!("{rocm_root}/lib"));
            println!("cargo:rustc-link-search=native={libdir}");
            println!("cargo:rustc-link-arg=-Wl,-rpath,{libdir}");
            // Wrap with --no-as-needed/--as-needed: even a positional
            // .so path gets dropped from NEEDED by ld's --as-needed
            // when no symbol references it (true for the SSCP path
            // that has zero host-side HIP symbol refs). The library
            // itself must end up in DT_NEEDED so AdaptiveCpp's runtime
            // dlopen finds it already loaded; otherwise HIP backend
            // never initialises and we throw "No matching device".
            println!("cargo:rustc-link-arg=-Wl,--no-as-needed");
            println!("cargo:rustc-link-arg={amdhip_lib}");
            println!("cargo:rustc-link-arg=-Wl,--as-needed");
        } else {
            // Fallback: the runtime wasn't in any probed directory, but
            // the user set ACPP_TARGETS=hip:* explicitly — so trust them
            // and let the linker's own search path find it. AOT HIP fat
            // binaries reference HIP symbols directly, so --as-needed
            // keeps -lamdhip64 in NEEDED on that path.
            println!("cargo:rustc-link-lib=amdhip64");
        }
    }
}
