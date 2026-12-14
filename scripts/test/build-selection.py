#!/usr/bin/env python3
"""GPU-free checks for Cargo's script mode and standalone CMake's include mode."""
import json
import os
import shutil
from pathlib import Path
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[2]


def run(args, env):
    return subprocess.run(["cmake", *args], env=env, text=True, capture_output=True)


def check_build_directories(work, env):
    for backend, other in (("sycl", "cuda"), ("cuda", "sycl")):
        command = ["-S", ROOT, "-B", work / ("host " + backend), "-DXCHPLOT2_HOST_TESTS_ONLY=ON"]
        result = run([*command, f"-DXCHPLOT2_BACKEND={backend}"], env)
        assert result.returncode == 0, result.stderr
        result = run([*command, f"-DXCHPLOT2_BACKEND={other}"], env)
        assert result.returncode != 0 and "separate -B" in result.stderr, result.stderr
        result = run(command, env)
        assert result.returncode == 0 and f"xchplot2 backend: {backend}" in result.stdout, result.stderr


def check_install(work, env):
    # Use a tiny stand-in so CI can exercise the actual install rules
    # without downloading either GPU toolchain.
    source = work / "local install"
    source.mkdir()
    (source / "CMakeLists.txt").write_text(
        'cmake_minimum_required(VERSION 3.24)\nproject(install_check LANGUAGES C)\n'
        'add_executable(xchplot2 main.c)\n'
        'target_compile_definitions(xchplot2 PRIVATE BUILD="${XCHPLOT2_BACKEND}")\n'
        f'include("{ROOT / "cmake/Install.cmake"}")\n')
    (source / "main.c").write_text('#include <stdio.h>\nint main(void) { puts(BUILD); }\n')
    prefix = work / "shared prefix"
    for backend in ("cuda", "sycl"):
        build = work / ("build " + backend)
        for options in (["-S", source, "-B", build, f"-DXCHPLOT2_BACKEND={backend}"],
                        ["--build", build], ["--install", build, "--prefix", prefix]):
            result = run(options, env)
            assert result.returncode == 0, result.stdout + result.stderr
    for command, expected in (("xchplot2", "sycl"), ("xchplot2-cuda", "cuda")):
        assert subprocess.check_output([prefix / "bin" / command], text=True).strip() == expected


with tempfile.TemporaryDirectory() as tmp:
    work = Path(tmp)
    env = os.environ.copy()
    check_build_directories(work, env)
    check_install(work, env)
    policy = ROOT / "cmake/TargetSelection.cmake"
    include = work / "include.cmake"
    include.write_text(f'include("{policy}")\n')
    cases = [
        ({}, ("generic", "OFF")),
        ({"X2_HAVE_NVCC": "ON"}, ("generic", "ON")),
        ({"X2_HAVE_NVIDIA": "true", "X2_HAVE_AMD": "false", "X2_HAVE_INTEL": "false"}, ("generic", "ON")),
        ({"X2_CUDA_CAPABILITIES": "3.7\n6.1", "X2_NVCC_MAJOR": "13", "X2_HAVE_NVCC": "ON"}, ("generic", "OFF")),
        ({"X2_CUDA_CAPABILITIES": "6.1\n3.7", "X2_NVCC_MAJOR": "13", "X2_HAVE_AMD": "ON", "X2_AMD_GFX": "gfx1100"}, ("hip:gfx1100", "OFF")),
        ({"X2_HAVE_AMD": "ON", "X2_AMD_GFX": "gfx1100", "X2_HAVE_NVCC": "ON"}, ("hip:gfx1100", "OFF")),
        ({"X2_HAVE_AMD": "ON", "X2_HAVE_INTEL": "ON", "X2_AMD_GFX": "gfx1100"}, ("generic", "OFF")),
        ({"X2_HAVE_AMD": "ON", "X2_HAVE_NVIDIA": "ON", "X2_AMD_GFX": "gfx1100"}, ("generic", "ON")),
        ({"X2_HAVE_AMD": "ON", "X2_AMD_GFX": "gfx1010"}, ("generic", "OFF")),
        ({"X2_HAVE_AMD": "ON", "X2_AMD_GFX": "gfx1031;gfx1100"}, ("generic", "OFF")),
        ({"X2_HAVE_AMD": "ON", "X2_AMD_GFX": "gfx1031;gfx1031"}, ("hip:gfx1031", "OFF")),
        ({"ACPP_TARGETS": "generic;omp", "XCHPLOT2_BUILD_CUDA": "OFF", "X2_HAVE_NVIDIA": "ON"}, ("generic;omp", "OFF")),
        ({"XCHPLOT2_BUILD_CUDA": "true"}, ("generic", "ON")),
        ({"XCHPLOT2_BUILD_CUDA": "0", "X2_HAVE_NVIDIA": "ON"}, ("generic", "OFF")),
        ({"ACPP_TARGETS": "hip:gfx1010", "XCHPLOT2_BUILD_CUDA": "ON"}, ("hip:gfx1010", "ON")),
    ]
    for facts, expected in cases:
        for script in (policy, include):
            output = work / "selection.txt"
            result = run([*[f"-D{k}={v}" for k, v in facts.items()],
                          f"-DX2_SELECTION_OUTPUT={output}", "-P", str(script)], env)
            assert result.returncode == 0, result.stderr
            assert tuple(output.read_text().splitlines()[:2]) == expected, (facts, result.stdout)
    for requested in ("hip:gfx1013", "hip:gfx1011"):
        result = run(["-DX2_HAVE_AMD=ON", "-DX2_AMD_GFX=gfx1011", f"-DACPP_TARGETS={requested}",
                      f"-DX2_SELECTION_OUTPUT={output}", "-P", str(policy)], env)
        assert result.returncode == 0 and output.read_text().splitlines()[:2] == [requested, "OFF"]

    # Fake nvcc exercises toolkit compatibility before enable_language(CUDA).
    nvcc = work / "nvcc"
    arch_script = work / "arches.cmake"
    output = work / "arches.txt"
    arch_script.write_text(f'include("{policy}")\n'
                           f'include("{ROOT / "cmake/CudaArchitectures.cmake"}")\n'
                           f'file(WRITE "{output}" "${{CMAKE_CUDA_ARCHITECTURES}}")\n')
    for version, supported, requested, expected in (
        ("12.9", "compute_90\ncompute_61\ncompute_89", "61", "61"),
        ("13.0", "compute_120\ncompute_75\ncompute_103", "61", None),
        ("12.4", "compute_90\ncompute_75\ncompute_89", "89;120", "89;90-virtual"),
        ("13.0", "compute_120\ncompute_75\ncompute_103", "120", "120"),
        ("unknown", "", "120", "120"),
        ("13.0", "compute_120\ncompute_75", "all-major", "all-major"),
        ("12.4", "compute_75\ncompute_90\ncompute_90a", "75-real;86;120", "75-real;75-virtual;90-virtual"),
    ):
        nvcc.write_text('#!/bin/sh\ncase "$1" in\n'
                        f'--version) printf "Cuda compilation tools, release {version}\\n" ;;\n'
                        f'--list-gpu-arch) printf "{supported}\\n" ;;\nesac\n')
        nvcc.chmod(0o755)
        result = run([f"-DCMAKE_CUDA_COMPILER={nvcc}", f"-DCMAKE_CUDA_ARCHITECTURES={requested}",
                      "-P", str(arch_script)], env)
        if expected is None:
            assert result.returncode != 0 and "dropped codegen" in result.stderr, result.stderr
        else:
            assert result.returncode == 0, result.stderr
            assert output.read_text() == expected, (requested, output.read_text())

    # Mixed inventories in either PCI order keep every usable SASS target
    # and only fall back to PTX for cards this compiler cannot emit.
    for major, supported, auto, native in (
        (12, "compute_90\ncompute_86\ncompute_61", "61;86;90-virtual", "61-real;86-real;90-virtual"),
        (13, "compute_120\ncompute_86", "86;120", "86-real;120-real"),
    ):
        nvcc.write_text('#!/bin/sh\ncase "$1" in\n'
                        f'--version) echo "Cuda compilation tools, release {major}.0" ;;\n'
                        f'--list-gpu-arch) printf "{supported}\\n" ;;\nesac\n')
        caps = ["3.7", "6.1", " 8.6", "8.6", "12.0", "[N/A]"]
        for rows in (caps, reversed(caps)):
            probe = "-DX2_CUDA_CAPABILITIES=" + "\n".join(rows)
            for arguments, expected in (([], auto), (["-DCMAKE_CUDA_ARCHITECTURES=native"], native),
                                        (["-DCMAKE_CUDA_ARCHITECTURES=86-real"], "86-real")):
                result = run([f"-DCMAKE_CUDA_COMPILER={nvcc}", f"-DX2_NVCC_MAJOR={major}", probe,
                              *arguments, "-P", str(arch_script)], env)
                assert result.returncode == 0, result.stderr
                assert output.read_text() == expected, (expected, output.read_text())
    # Inspect the arguments Compose actually receives. No GPU or container engine is needed.
    if os.name != "nt" and shutil.which("bash"):
        probes = work / "container-probes"
        probes.mkdir()
        for name, script in {
                "docker": 'printf "%s\\n" "$@"',
                "rocminfo": 'cat "$(dirname "$0")/gpu-list"',
                "nvidia-smi": 'exit 1',
                "lspci": 'echo "VGA compatible controller: Intel Corporation [8086:1234]"',
        }.items():
            tool = probes / name
            tool.write_text("#!/bin/sh\n" + script + "\n")
            tool.chmod(0o755)
        inventory = probes / "gpu-list"
        container_env = dict(env, PATH=str(probes) + os.pathsep + env["PATH"])
        def compose_build(*options):
            return subprocess.check_output([ROOT / "scripts/build-container.sh", "--engine", "docker", *options],
                                           cwd=work, env=container_env, text=True, stderr=subprocess.PIPE).splitlines()
        for targets, expected in ((["gfx1031"], "hip:gfx1031"), (["gfx1010"], "generic"),
                                  (["gfx1031", "gfx1100"], "generic")):
            inventory.write_text("".join(f"  Name: {target}\n" for target in targets))
            assert compose_build() == ["compose", "build", "--build-arg", "ACPP_TARGETS=" + expected, "rocm"]
        inventory.write_text("")
        assert compose_build()[-1] == "intel"
        assert compose_build("--gpu", "cpu", "--jobs", "3")[-3:] == ["--build-arg", "CMAKE_BUILD_PARALLEL_LEVEL=3", "cpu"]
        assert "ACPP_TARGETS=hip:gfx1100" in compose_build("--gpu", "amd", "--amd-target", "gfx1100")
        nvidia = compose_build("--gpu", "nvidia", "--cuda-arch", "61;86")
        assert "CUDA_ARCH=61;86" in nvidia and any("12.9.1-devel" in arg for arg in nvidia) and nvidia[-1] == "cuda"
        nvidia = compose_build("--gpu", "nvidia", "--cuda-arch", "86", "--base-devel", "custom/devel",
                               "--base-runtime", "custom/runtime", "--no-cache")
        assert all(arg in nvidia for arg in ("CUDA_ARCH=86", "BASE_DEVEL=custom/devel", "BASE_RUNTIME=custom/runtime", "--no-cache"))
        (probes / "nvidia-smi").write_text('#!/bin/sh\ncase "$1" in\n'
                                          '-L) echo "GPU 0, GPU 1" ;;\n'
                                          '--query-gpu=compute_cap) cat "$(dirname "$0")/cuda-caps" ;;\nesac\n')
        caps = ["3.7", "8.6", "6.1", "8.6"]
        for rows in (caps, reversed(caps)):
            (probes / "cuda-caps").write_text("\n".join(rows) + "\n")
            nvidia = compose_build()
            assert "CUDA_ARCH=61;86" in nvidia and any("12.9.1-devel" in arg for arg in nvidia)
            native_cuda = compose_build("--backend", "cuda")
            assert nvidia[-1] == "cuda" and native_cuda == [*nvidia[:-1], "native-cuda"]
        (probes / "cuda-caps").write_text("3.7\n")
        assert compose_build()[-1] == "intel"
        assert "CUDA_ARCH=86" in compose_build("--gpu", "nvidia", "--cuda-arch", "86")
        for options in (("--jobs", "0"), ("--cuda-arch", "61;bad"), ("--gpu", "cpu", "--amd-target", "gfx1031"),
                        ("--backend", "cuda", "--gpu", "amd"), ("--backend", "unknown")):
            result = subprocess.run([ROOT / "scripts/build-container.sh", "--engine", "docker", *options],
                                    env=container_env, capture_output=True)
            assert result.returncode == 2, options

        # Run the native installer with isolated OS/toolkit paths. Package,
        # privilege and download commands only record their arguments.
        native = work / "native"
        native.mkdir()
        commands = native / "commands"
        for name, body in {
            "sudo": 'echo "sudo $*" >> "$MOCK_COMMANDS"; cat >/dev/null',
            "curl": 'echo "curl $*" >> "$MOCK_COMMANDS"',
            "dpkg": 'test "$1" = --print-architecture && echo "$MOCK_ARCH"',
            "rpm": 'echo "$MOCK_ARCH"',
            "dnf": 'exit 1', "apt-cache": 'exit 1', "cargo": 'exit 0',
        }.items():
            tool = native / name
            tool.write_text("#!/bin/sh\n" + body + "\n")
            tool.chmod(0o755)
        installer = native / "install-deps.sh"
        source = (ROOT / "scripts/install-deps.sh").read_text()
        for absolute in ("/etc/os-release", "/proc/sys/kernel/osrelease", "/etc/nv_tegra_release",
                         "/proc/device-tree/compatible", "/usr/local/cuda", "/opt/cuda"):
            source = source.replace(absolute, str(native / absolute.removeprefix("/")))
        installer.write_text(source)
        release = native / "etc/os-release"
        release.parent.mkdir()
        kernel = native / "proc/sys/kernel/osrelease"
        kernel.parent.mkdir(parents=True)
        kernel.write_text("Linux")
        toolkit = native / "user toolkit"
        (toolkit / "bin").mkdir(parents=True)
        (toolkit / "bin/nvcc").write_text("#!/bin/sh\necho 'release 12.9'\n")
        (toolkit / "bin/nvcc").chmod(0o755)
        def native_install(distro, version, arch, *args, acpp=False):
            release.write_text(f"ID={distro}\nVERSION_ID={version}\n")
            commands.write_text("")
            process_env = dict(env, PATH=str(native) + os.pathsep + env["PATH"], MOCK_COMMANDS=str(commands),
                               MOCK_ARCH=arch)
            for var in ("CUDA_PATH", "CUDA_HOME", "CUDAToolkit_ROOT"):
                process_env.pop(var, None)
            result = subprocess.run(["bash", installer, "--gpu", "nvidia", *([] if acpp else ["--no-acpp"]), *args],
                                    env=process_env, stdin=subprocess.DEVNULL, capture_output=True, text=True)
            assert "/etc/profile.d" not in commands.read_text()
            return result, commands.read_text()
        for distro, version, arch, repo in (("ubuntu", "24.04", "amd64", "ubuntu2404/x86_64"),
                ("ubuntu", "24.04", "arm64", "ubuntu2404/sbsa"), ("debian", "13", "arm64", "debian13/sbsa"),
                ("fedora", "44", "x86_64", "fedora44/x86_64"), ("rhel", "9", "aarch64", "rhel9/sbsa"),
                ("rhel", "9", "x86_64", "rhel9/x86_64")):
            result, log = native_install(distro, version, arch)
            assert result.returncode == 0 and f"repos/{repo}/cuda-" in log, (log, result.stderr)
            assert "cuda-toolkit" in log
            result, log = native_install(distro, version, arch, "--cuda-root", str(toolkit))
            assert result.returncode == 0 and "cuda-toolkit" not in log and "repos/" not in log, log
            assert str(toolkit / "bin/nvcc") in result.stdout and "export CUDA_PATH=" in result.stdout
        prefix = native / "installed"
        package = prefix / "lib/cmake/AdaptiveCpp/adaptivecpp-config.cmake"
        package.parent.mkdir(parents=True)
        package.touch()
        result, log = native_install("ubuntu", "24.04", "amd64", "--cuda-root", str(toolkit),
                                     "--acpp-prefix", str(prefix), acpp=True)
        assert result.returncode == 0 and "AdaptiveCpp already installed" in result.stdout, result.stderr
        result, log = native_install("debian", "13", "arm64", "--cuda-root", str(native / "missing"))
        assert result.returncode != 0 and "bin/nvcc" in result.stderr and not log
        result, log = native_install("fedora", "44", "s390x")
        assert result.returncode != 0 and "--cuda-root" in result.stderr and "repos/" not in log
        result, log = native_install("fedora", "44", "aarch64")
        assert result.returncode != 0 and "--cuda-root" in result.stderr and "repos/" not in log
        result, log = native_install("fedora", "44", "aarch64", "--cuda-root", str(toolkit))
        assert result.returncode == 0 and "cuda-toolkit" not in log and "repos/" not in log
        kernel.write_text("microsoft-standard-WSL2")
        result, log = native_install("ubuntu", "24.04", "amd64")
        assert result.returncode == 0 and "repos/wsl-ubuntu/x86_64/" in log
        result, log = native_install("ubuntu", "24.04", "arm64")
        assert result.returncode != 0 and "--cuda-root" in result.stderr and "repos/" not in log

        # Capture the real Cargo build script's CMake configure arguments
        # before it tries to compile dependencies.
        if shutil.which("rustc"):
            if shutil.which("cargo"):
                metadata = json.loads(subprocess.check_output(
                    ["cargo", "metadata", "--format-version=1", "--locked", "--offline", "--no-deps"],
                    cwd=ROOT, text=True))
                packages = {p["name"]: p for p in metadata["packages"]}
                assert set(packages) == {"xchplot2", "xchplot2-cuda"}
                assert metadata["workspace_default_members"] == [packages["xchplot2"]["id"]]
                for name, package in packages.items():
                    assert package["version"] == packages["xchplot2"]["version"]
                    directory = Path(package["manifest_path"]).parent
                    binary, = (t for t in package["targets"] if t["kind"] == ["bin"])
                    assert binary["name"] == name
                    assert Path(binary["src_path"]).resolve() == directory / "src/main.rs"
                    builder, = (t for t in package["targets"] if t["kind"] == ["custom-build"])
                    assert Path(builder["src_path"]).resolve() == directory / "build.rs"
            build_script = work / "cargo-build-script"
            subprocess.run(["rustc", "--edition=2021", ROOT / "build.rs", "-o", build_script], check=True)
            configure_args = probes / "configure-args"
            cmake = probes / "cmake"
            cmake.write_text('#!/bin/sh\nif [ "$1" = -S ]; then\n'
                             '  printf "%s\\n" "$@" > "$(dirname "$0")/configure-args"; exit 1\nfi\n'
                             f'exec "{shutil.which("cmake")}" "$@"\n')
            cmake.chmod(0o755)
            (probes / "nvcc").symlink_to(nvcc)
            cargo_env = dict(container_env, CARGO_PKG_NAME="xchplot2",
                             CARGO_MANIFEST_DIR=str(ROOT), OUT_DIR=str(work / "cargo-out"))
            for name in ("CUDAToolkit_ROOT", "CUDA_HOME", "CUDA_PATH", "CUDA_ARCHITECTURES", "CUDAARCHS", "XCHPLOT2_BUILD_CUDA"):
                cargo_env.pop(name, None)
            for major, expected in ((12, "61;86"), (13, "86")):
                nvcc.write_text(f'#!/bin/sh\necho "Cuda compilation tools, release {major}.0"\n')
                for rows in (caps, reversed(caps)):
                    (probes / "cuda-caps").write_text("\n".join(rows) + "\n")
                    configure_args.unlink(missing_ok=True)
                    attempt = subprocess.run([build_script], env=cargo_env, text=True, capture_output=True)
                    assert attempt.returncode != 0 and configure_args.is_file(), attempt.stderr
                    args = configure_args.read_text().splitlines()
                    assert "-DXCHPLOT2_BACKEND=sycl" in args
                    assert "-DXCHPLOT2_BUILD_CUDA=ON" in args and f"-DCMAKE_CUDA_ARCHITECTURES={expected}" in args

            # Native CUDA shares the architecture policy but must not pick up
            # SYCL settings (even when inherited from a previous build).
            subprocess.run(["rustc", "--edition=2021", ROOT / "backends/cuda/build.rs", "-o", build_script], check=True)
            cargo_env.update(CARGO_PKG_NAME="xchplot2-cuda", CARGO_MANIFEST_DIR=str(ROOT / "backends/cuda"),
                             ACPP_TARGETS="hip:gfx1100", XCHPLOT2_BUILD_CUDA="OFF")
            for devices, override, expected in [("6.1\n8.6\n", "", "86"), ("6.1\n", "", None),
                                                ("6.1\n", "90", "90")]:
                (probes / "cuda-caps").write_text(devices)
                configure_args.unlink(missing_ok=True)
                attempt = subprocess.run([build_script], env=dict(cargo_env, CUDA_ARCHITECTURES=override),
                                         text=True, capture_output=True)
                assert attempt.returncode != 0, attempt.stderr
                if not expected:
                    assert "No detected NVIDIA GPU" in attempt.stderr and not configure_args.exists()
                    continue
                args = configure_args.read_text().splitlines()
                assert args[:2] == ["-S", str(ROOT)]
                assert "-DXCHPLOT2_BACKEND=cuda" in args and f"-DCMAKE_CUDA_ARCHITECTURES={expected}" in args
                assert not any(arg.startswith(("-DACPP_", "-DXCHPLOT2_BUILD_CUDA=")) for arg in args)

            # A Git upgrade can reuse OUT_DIR with a different checkout.
            # Only a moved source or build directory needs a fresh cache.
            build = Path(args[args.index("-B") + 1])
            for source, target, moved in ((work / "previous checkout", build, True),
                                          (ROOT, work / "previous target", True),
                                          (ROOT, build, False)):
                (build / "CMakeCache.txt").write_text(
                    f"CMAKE_HOME_DIRECTORY:INTERNAL={source}\nCMAKE_CACHEFILE_DIR:INTERNAL={target}\n")
                configure_args.unlink()
                attempt = subprocess.run([build_script], env=dict(cargo_env, CUDA_ARCHITECTURES="90"),
                                         text=True, capture_output=True)
                assert attempt.returncode != 0 and configure_args.is_file(), attempt.stderr
                assert ("--fresh" in configure_args.read_text().splitlines()) == moved

    # Exercise the dependency bootstrap without downloading AdaptiveCpp or
    # installing packages. A loader without headers must not select Intel on
    # a mixed host, while an explicit Intel request must explain the failure.
    compiler_root = work / "llvm"
    (compiler_root / "bin").mkdir(parents=True)
    compiler = compiler_root / "bin/clang++"
    dependencies = work / "dependencies.cmake"
    dependencies.write_text(
        f'include("{ROOT / "cmake/AdaptiveCppDependencies.cmake"}")\n'
        f'xchplot2_check_adaptivecpp_dependencies("{compiler_root}" 20)\n'
        f'file(WRITE "{output}" "${{WITH_LEVEL_ZERO_BACKEND}}")\n')
    for cxx, omp, ze, facts, expected, missing in (
        (0, 0, 1, {"X2_HAVE_NVIDIA": "ON", "X2_HAVE_INTEL": "ON"}, "OFF", ()),
        (0, 0, 1, {"X2_HAVE_INTEL": "ON"}, None, ("Level Zero loader and headers",)),
        (0, 0, 1, {"WITH_LEVEL_ZERO_BACKEND": "ON"}, None, ("Level Zero loader and headers",)),
        (0, 0, 1, {"WITH_LEVEL_ZERO_BACKEND": "OFF", "X2_HAVE_INTEL": "ON"}, "OFF", ()),
        (0, 0, 0, {}, "ON", ()),
        (0, 0, 0, {"ACPP_TARGETS": "omp"}, "OFF", ()),
        (1, 1, 1, {"WITH_LEVEL_ZERO_BACKEND": "ON"}, None,
         ("C++20 headers and libraries", "LLVM OpenMP headers and runtime", "Level Zero loader and headers")),
    ):
        compiler.write_text('#!/bin/sh\ncase "$*" in\n'
                            f'*openmp.cpp*) echo "OpenMP probe" >&2; exit {omp} ;;\n'
                            f'*level_zero.cpp*) echo "Level Zero header/link probe" >&2; exit {ze} ;;\n'
                            f'*) echo "C++ library probe" >&2; exit {cxx} ;;\nesac\n')
        compiler.chmod(0o755)
        values = {"ACPP_TARGETS": "generic", **facts}
        result = run([*[f"-D{k}={v}" for k, v in values.items()],
                      f"-DXCHPLOT2_PREREQUISITES_DIR={work / 'probes'}",
                      "-P", str(dependencies)], env)
        if expected is None:
            assert result.returncode != 0, result.stdout
            assert all(message in result.stderr for message in missing), result.stderr
            assert "install-deps.sh" in result.stderr, result.stderr
        else:
            assert result.returncode == 0, result.stderr
            assert output.read_text() == expected, (facts, result.stdout)
print("build selection: target policy, toolchain compatibility and dependency checks passed")
