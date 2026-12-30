#!/usr/bin/env python3
"""GPU-free checks for Cargo's script mode and standalone CMake's include mode."""
import json
import os
import shlex
import shutil
from pathlib import Path
import subprocess
import sys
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


def check_adaptivecpp_prefix(work, env, build_script):
    # Stop the real configure at package discovery, before fetching pos2-chip.
    # Reuse Cargo's build directory across switches between installed runtimes.
    default, custom = work / "opt/adaptivecpp", work / "custom prefix"
    for prefix in (default, custom):
        package = prefix / "lib/cmake/AdaptiveCpp"
        package.mkdir(parents=True)
        (package / "adaptivecpp-config.cmake").write_text(
            f'message(FATAL_ERROR "Selected {prefix.name}")\n')
    cmake = work / "prefix-probes/cmake"
    cmake.parent.mkdir()
    cmake.write_text('#!/bin/sh\nif [ "$1" = -S ]; then\n'
                     f'  set -- "$@" "-DCMAKE_FIND_ROOT_PATH={work}" -DFETCHCONTENT_FULLY_DISCONNECTED=ON '
                     '-DXCHPLOT2_FETCH_ADAPTIVECPP=OFF\nfi\n'
                     f'exec "{shutil.which("cmake")}" "$@"\n')
    cmake.chmod(0o755)
    probe = dict(env, PATH=str(cmake.parent) + os.pathsep + env["PATH"], OUT_DIR=str(work / "prefix-out"),
                 XCHPLOT2_BUILD_CUDA="OFF", ACPP_TARGETS="generic")
    for key in ("CMAKE_PREFIX_PATH", "AdaptiveCpp_DIR", "AdaptiveCpp_ROOT", "ACPP_PREFIX"):
        probe.pop(key, None)
    for selection, expected in (
        ({"CMAKE_PREFIX_PATH": default}, default),
        ({"CMAKE_PREFIX_PATH": custom}, custom),
        ({"AdaptiveCpp_ROOT": default}, default),
        ({"AdaptiveCpp_DIR": custom / "lib/cmake/AdaptiveCpp", "ACPP_PREFIX": default}, custom),
        ({"ACPP_PREFIX": default}, default),
        ({"ACPP_PREFIX": custom}, custom),
        ({}, default),
    ):
        attempt = subprocess.run([build_script], env={**probe, **selection}, text=True, capture_output=True)
        assert attempt.returncode and f"Selected {expected.name}" in attempt.stderr, (selection, attempt.stderr)
        assert "Manual dependencies" in attempt.stderr and "install-deps.sh" not in attempt.stderr, attempt.stderr

    # Standalone builds retain an explicit package directory over the hint.
    result = run(["-S", ROOT, "-B", work / "prefix-cmake", "-DXCHPLOT2_BUILD_CUDA=OFF",
                  f"-DAdaptiveCpp_DIR={custom / 'lib/cmake/AdaptiveCpp'}"], dict(probe, ACPP_PREFIX=default))
    assert result.returncode and f"Selected {custom.name}" in result.stderr, result.stderr


def check_cuda_host_compiler(work, env):
    # Stop at CUDA compiler identification, after the host probe in each build.
    nvcc = work / "host-nvcc"
    nvcc.write_text('''#!/bin/sh
case "$1" in
    '-DPROBE=two words'|--compiler-bindir=*) shift ;;
    -ccbin) test "$2" = "$PROBE_HOST" || exit 1; shift 2 ;;
    *) test -z "$CUDACXX$PROBE_HOST" || exit 1 ;;
esac
case "$1" in
    --version) echo "Cuda compilation tools, release 12.9" ;;
    --list-gpu-arch) echo arches >> "$PROBE_LOG"; echo compute_86 ;;
    -std=c++20)
        if [ "$2" = -ccbin ]; then
            echo "$3" >> "$PROBE_LOG"
        else
            echo default >> "$PROBE_LOG"
            test "$ACCEPT_DEFAULT" = yes
        fi ;;
    *) exit 1 ;;
esac
''')
    nvcc.chmod(0o755)
    log = work / "host-probes"
    host = shutil.which("c++") or shutil.which("g++") or shutil.which("clang++")
    for backend in ("sycl", "cuda"):
        build = work / ("cuda host " + backend)
        command = ["--fresh", "-S", ROOT, "-B", build, f"-DXCHPLOT2_BACKEND={backend}",
                   "-DXCHPLOT2_BUILD_CUDA=ON", "-DCMAKE_CUDA_ARCHITECTURES=86",
                   "-DFETCHCONTENT_FULLY_DISCONNECTED=ON"]
        for override in ("default", "fallback", "CUDAHOSTCXX", "NVCC_CCBIN", "CMAKE_CUDA_HOST_COMPILER",
                         "CUDACXX", "CUDACXX-host", "compiler-list", "compiler-arg1"):
            log.write_text("")
            probe = dict(env, CUDACXX="", CUDAHOSTCXX="", NVCC_CCBIN="", PROBE_LOG=str(log), PROBE_HOST="",
                         ACCEPT_DEFAULT="yes" if override == "default" else "no")
            options = [f"-DCMAKE_CUDA_COMPILER={nvcc}"]
            if override in ("CUDACXX", "CUDACXX-host"):
                options = []
                argument = "-DPROBE=two words" if override == "CUDACXX" else f"--compiler-bindir={host}"
                probe["CUDACXX"] = f'"{nvcc}" "{argument}"'
            elif override in ("compiler-list", "compiler-arg1"):
                probe["PROBE_HOST"] = host
                if override == "compiler-list":
                    options = [f"-DCMAKE_CUDA_COMPILER={nvcc};-ccbin;{host}"]
                else:
                    options.append(f"-DCMAKE_CUDA_COMPILER_ARG1=-ccbin {host}")
            elif override == "CMAKE_CUDA_HOST_COMPILER":
                options.append(f"-DCMAKE_CUDA_HOST_COMPILER={host}")
            elif override in ("CUDAHOSTCXX", "NVCC_CCBIN"):
                probe[override] = host
            result = run([*command, *options], probe)
            assert result.returncode != 0 and "enable_language" in result.stderr, result.stderr
            checks = log.read_text().splitlines()
            assert checks and checks[0] == "arches", (backend, override, checks)
            attempts = checks[1:]
            cache = (build / "CMakeCache.txt").read_text()
            if probe["CUDACXX"]:
                assert any(line.startswith("CMAKE_CUDA_COMPILER_ARG1:") and argument in line
                           for line in cache.splitlines()), (backend, override)
            if override in ("fallback", "CUDACXX"):
                # A minimal host may have no alternate compiler installed.
                assert attempts and attempts[0] == "default", (backend, attempts)
                if attempts[1:]:
                    selected, = attempts[1:]
                    assert f"CMAKE_CUDA_HOST_COMPILER:FILEPATH={selected}" in cache
            else:
                assert attempts == (["default"] if override == "default" else []), (backend, override, attempts)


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
        ({"X2_HAVE_AMD": "ON", "X2_AMD_GFX": "gfx1100", "CMAKE_CUDA_ARCHITECTURES": "89;120"}, ("generic", "ON")),
        ({"X2_HAVE_AMD": "ON", "X2_AMD_GFX": "gfx1100", "CMAKE_CUDA_ARCHITECTURES": "89",
          "XCHPLOT2_BUILD_CUDA": "OFF"}, ("hip:gfx1100", "OFF")),
        ({"X2_HAVE_INTEL": "ON", "CMAKE_CUDA_ARCHITECTURES": "75-real"}, ("generic", "ON")),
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
        ("13.0", "compute_120\ncompute_75\ncompute_103", "86;sm_61-real", None),
        ("13.0", "compute_120\ncompute_75", "37;86", None),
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
        for backend, package in (("cuda", "backends/cuda"), ("sycl", ".")):
            result = run([f"-DXCHPLOT2_BACKEND={backend}", f"-DCMAKE_CUDA_COMPILER={nvcc}",
                          f"-DCMAKE_CUDA_ARCHITECTURES={requested}", "-P", str(arch_script)], env)
            if expected is None:
                error = " ".join(result.stderr.split())
                assert result.returncode != 0, error
                if "37" in requested:
                    assert "below the sm_50 minimum" in error and "CUDA 12.9" not in error, error
                    continue
                assert "dropped codegen" in error and f"-DXCHPLOT2_BACKEND={backend}" in error, error
                assert "-DCMAKE_CUDA_ARCHITECTURES='86;61-real'" in error, error
                assert "CUDA_ARCHITECTURES='86;61-real' CUDACXX=" in error, error
                assert f"CUDACXX=/usr/local/cuda-12.9/bin/nvcc cargo install --path {package} --locked" in error, error
                assert f"--backend {backend} --cuda-arch '61;86'" in error, error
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
                for backend in ("cuda", "sycl"):
                    result = run([f"-DXCHPLOT2_BACKEND={backend}", f"-DCMAKE_CUDA_COMPILER={nvcc}",
                                  f"-DX2_NVCC_MAJOR={major}", probe, *arguments, "-P", str(arch_script)], env)
                    assert result.returncode == 0, result.stderr
                    assert output.read_text() == expected, (expected, output.read_text())
    for backend in ("cuda", "sycl"):
        common = [f"-DXCHPLOT2_BACKEND={backend}", f"-DCMAKE_CUDA_COMPILER={nvcc}",
                  "-DXCHPLOT2_BUILD_CUDA=ON", "-DX2_NVCC_MAJOR=13"]
        for platform, hint in (("AMD64", "PowerShell"), ("ARM64", "sm_75 or newer")):
            result = run([*common, "-DWIN32=ON", f"-DCMAKE_SYSTEM_PROCESSOR={platform}",
                          "-DCMAKE_CUDA_ARCHITECTURES=61;86", "-P", str(arch_script)], env)
            error = " ".join(result.stderr.split())
            assert result.returncode and hint in error and "cargo" not in error and "/usr/local/" not in error, error
            assert ("12.9" in error) == (platform == "AMD64"), error
        for caps, downgrade in (("3.7", False), ("3.7\n6.1", True)):
            result = run([*common, f"-DX2_CUDA_CAPABILITIES={caps}", "-P", str(arch_script)], env)
            assert result.returncode and "No detected NVIDIA GPU" in result.stderr, result.stderr
            assert ("12.9" in result.stderr) == downgrade, result.stderr
    nvcc.write_text('#!/bin/sh\necho "Cuda compilation tools, release 11.5"\n')
    for backend in ("cuda", "sycl"):
        result = run([f"-DXCHPLOT2_BACKEND={backend}", f"-DCMAKE_CUDA_COMPILER={nvcc}",
                      "-DCMAKE_CUDA_ARCHITECTURES=75", "-P", str(arch_script)], env)
        assert result.returncode and "CUDA Toolkit 12 or newer" in result.stderr, result.stderr
    nvcc.write_text('#!/bin/sh\nexit 1\n')
    for arm, expected in (("aarch64", "87"), ("ARM64", "87"), ("x86_64", "89")):
        result = run(["-DXCHPLOT2_BACKEND=cuda", f"-DCMAKE_CUDA_COMPILER={nvcc}",
                      f"-DCMAKE_SYSTEM_PROCESSOR={arm}", "-P", str(arch_script)], env)
        assert result.returncode == 0 and output.read_text() == expected, result.stderr
    # Inspect the arguments Compose actually receives. No GPU or container engine is needed.
    if os.name != "nt" and shutil.which("bash"):
        probes = work / "container-probes"
        probes.mkdir()
        for name, script in {
                "docker": 'printf "%s\\n" "$@"',
                "rocminfo": 'echo probe >>"$(dirname "$0")/rocm-calls"\ncat "$(dirname "$0")/gpu-list"',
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
        if sys.platform == "linux":
            check_cuda_host_compiler(work, container_env)
        assert compose_build()[-1] == "intel"
        assert compose_build("--gpu", "cpu", "--jobs", "3")[-3:] == ["--build-arg", "CMAKE_BUILD_PARALLEL_LEVEL=3", "cpu"]
        assert "ACPP_TARGETS=hip:gfx1100" in compose_build("--gpu", "amd", "--amd-target", "gfx1100")
        uname = probes / "uname"
        uname.write_text('#!/bin/sh\nif [ "$1" = -m ]; then echo aarch64; else echo Linux; fi\n')
        uname.chmod(0o755)
        assert "CUDA_ARCH=87" in compose_build("--gpu", "nvidia", "--backend", "cuda")
        assert "CUDA_ARCH=89" in compose_build("--gpu", "nvidia")
        assert "CUDA_ARCH=86" in compose_build("--gpu", "nvidia", "--backend", "cuda", "--cuda-arch", "86")
        uname.unlink()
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
        for options in (("--jobs", "0"), ("--cuda-arch", "61;bad"), ("--cuda-arch", "37;86"),
                        ("--gpu", "cpu", "--amd-target", "gfx1031"),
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
        def native_install(distro, version, arch, *args, acpp=False, cuda_env=None):
            release.write_text(f"ID={distro}\nVERSION_ID={version}\n")
            commands.write_text("")
            process_env = dict(env, PATH=str(native) + os.pathsep + env["PATH"], MOCK_COMMANDS=str(commands),
                               MOCK_ARCH=arch)
            for var in ("CUDA_PATH", "CUDA_HOME", "CUDAToolkit_ROOT", "CUDACXX"):
                process_env.pop(var, None)
            process_env.update(cuda_env or {})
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
        old = native / "old toolkit"
        (old / "bin").mkdir(parents=True)
        (old / "bin/nvcc").write_text("#!/bin/sh\necho 'release 11.5'\n")
        (old / "bin/nvcc").chmod(0o755)
        result, log = native_install("ubuntu", "22.04", "amd64", "--cuda-root", str(old))
        assert result.returncode and "CUDA Toolkit 12 or newer" in result.stderr and not log, result.stderr
        # Use the installer's shell instructions in the same environment
        # that selected the wrong toolkit before running setup.
        probe = native / "toolkit.cmake"
        probe.write_text(f'include("{ROOT / "cmake/CudaHostCompiler.cmake"}")\n'
                         f'file(WRITE "{output}" "${{_xchplot2_nvcc}}")\n')
        for override in ([], ["--cuda-root", str(toolkit)]):
            hints = {"CUDAToolkit_ROOT": str(old), "CUDA_PATH": str(toolkit) if not override else str(old)}
            result, log = native_install("ubuntu", "22.04", "amd64", *override, cuda_env=hints)
            assert not result.returncode and "cuda-toolkit" not in log, result.stderr
            exports = "\n".join(line for line in result.stdout.splitlines() if line.lstrip().startswith("export "))
            shell_env = dict(env, **hints, CUDACXX="", PATH=str(old / "bin") + os.pathsep + env["PATH"])
            check = subprocess.run(["bash", "-ec", exports + '\necho "$CUDAToolkit_ROOT"\ncommand -v nvcc\ncmake -P "$1"',
                                    "bash", probe], env=shell_env, capture_output=True, text=True)
            assert check.returncode == 0 and check.stdout.splitlines()[:2] == [str(toolkit), str(toolkit / "bin/nvcc")], check
            assert output.read_text() == str(toolkit / "bin/nvcc"), output.read_text()
        result, log = native_install("ubuntu", "22.04", "amd64", "--cuda-root", str(toolkit),
                                     cuda_env={"CUDACXX": "my-provider --compiler-flag"})
        assert result.returncode == 0 and "unset CUDACXX" in result.stdout
        # An obsolete auto-detected toolkit should trigger package setup.
        # Check both a stale installation and an in-place package upgrade.
        hints = {"CUDAToolkit_ROOT": str(old)}
        result, log = native_install("ubuntu", "22.04", "amd64", cuda_env=hints)
        assert "cuda-toolkit" in log and result.returncode and "CUDA Toolkit 12 or newer" in result.stderr, (log, result)
        (old / "bin/nvcc").write_text(
            '#!/bin/sh\nif grep -qw cuda-toolkit "$MOCK_COMMANDS"; then echo "release 12.9"; else echo "release 11.5"; fi\n')
        result, log = native_install("ubuntu", "22.04", "amd64", cuda_env=hints)
        assert "cuda-toolkit" in log and result.returncode == 0 and f"nvcc 12.9 at {old}/bin/nvcc" in result.stdout, (log, result)
        (old / "bin/nvcc").write_text("#!/bin/sh\nexit 1\n")
        result, log = native_install("ubuntu", "22.04", "amd64", "--cuda-root", str(old))
        assert result.returncode and "nvcc --version" in result.stderr and not log, result.stderr
        result, log = native_install("ubuntu", "22.04", "amd64",
                                     cuda_env={"CUDAToolkit_ROOT": str(old), "CUDA_PATH": str(toolkit)})
        assert result.returncode == 0 and str(toolkit / "bin/nvcc") in result.stdout and "cuda-toolkit" not in log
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
            # Keep local PCI devices out of the simulated headless inventory.
            cargo_source = work / "build.rs"
            cargo_source.write_text((ROOT / "build.rs").read_text().replace(
                '"/sys/class/drm"', json.dumps(str(work / "drm"))))
            subprocess.run(["rustc", "--edition=2021", cargo_source, "-o", build_script], check=True)
            configure_args = probes / "configure-args"
            cmake = probes / "cmake"
            cmake.write_text('#!/bin/sh\nif [ "$1" = -S ]; then\n'
                             '  printf "%s\\n" "$@" > "$(dirname "$0")/configure-args"; exit 1\nfi\n'
                             f'exec "{shutil.which("cmake")}" "$@"\n')
            cmake.chmod(0o755)
            (probes / "nvcc").symlink_to(nvcc)
            cargo_env = dict(container_env, CARGO_PKG_NAME="xchplot2",
                             CARGO_MANIFEST_DIR=str(ROOT), OUT_DIR=str(work / "cargo-out"))
            for name in ("CUDAToolkit_ROOT", "CUDA_HOME", "CUDA_PATH", "CUDA_ARCHITECTURES", "CUDAARCHS",
                         "XCHPLOT2_BUILD_CUDA", "CUDACXX", "CUDAHOSTCXX", "NVCC_CCBIN",
                         "ACPP_TARGETS", "WITH_LEVEL_ZERO_BACKEND"):
                cargo_env.pop(name, None)

            # A Git install can start outside the checkout on a Docker-only
            # host. Check the suggested commands against the mock Compose.
            checkout = work / "user's checkout"
            checkout.symlink_to(ROOT, target_is_directory=True)
            missing = work / "missing prerequisites"
            missing.mkdir()
            (missing / "docker").symlink_to(probes / "docker")
            (probes / "cuda-caps").write_text("8.6\n")

            def check_container_hint(native, arches=None, target=None, expected_arches=None, cpu=False,
                                     level_zero=False, hip=None):
                manifest = checkout / "backends/cuda" if native else checkout
                probe_env = dict(cargo_env, PATH=str(missing), CARGO_MANIFEST_DIR=str(manifest))
                if target:
                    probe_env["CARGO_CFG_TARGET_ARCH"] = target
                if arches:
                    probe_env["CUDA_ARCHITECTURES"] = arches
                if cpu or level_zero or hip:
                    probe_env.update(ACPP_TARGETS=hip or "omp", XCHPLOT2_BUILD_CUDA="ON" if arches else "OFF")
                if level_zero:
                    probe_env["WITH_LEVEL_ZERO_BACKEND"] = "ON"
                result = subprocess.run([build_script], cwd=work, env=probe_env, text=True, capture_output=True)
                assert result.returncode != 0 and "build prerequisites missing" in result.stderr, result.stderr
                lines = result.stderr.splitlines()
                build = shlex.split(next(line for line in lines if "/scripts/build-container.sh" in line))
                assert build[:4] == [str(checkout / "scripts/build-container.sh"), "--engine", "docker", "--gpu"], build
                if cpu:
                    assert "Manual dependencies" in result.stderr and "/INSTALL.md" in result.stderr, result.stderr
                    assert "install-deps.sh" not in result.stderr and build[4:] == ["cpu"], result.stderr
                else:
                    install = shlex.split(next(line for line in lines if "/scripts/install-deps.sh" in line))
                    assert install[0] == str(checkout / "scripts/install-deps.sh")
                    if native:
                        assert install[1:] == ["--gpu", "nvidia", "--no-acpp"]
                        assert build[4:7] == ["nvidia", "--backend", "cuda"], build
                    elif arches:
                        assert install[1:] == ["--gpu", "nvidia"] + (["--level-zero", "on"] if level_zero else []), install
                    elif hip:
                        assert install[1:] == ["--gpu", "amd"] + (["--level-zero", "on"] if level_zero else []), install
                        assert build[4:] == ["amd", "--amd-target", expected_arches or hip.removeprefix("hip:")], build
                    elif level_zero:
                        assert install[1:] == ["--gpu", "intel"] and build[4:] == ["intel"], result.stderr
                compose = subprocess.check_output(build, cwd=work, env=container_env, text=True,
                                                  stderr=subprocess.PIPE).splitlines()
                service = compose[-1]
                if hip:
                    assert service == "rocm" and f"ACPP_TARGETS={expected_arches or hip}" in compose, compose
                elif level_zero and not arches:
                    assert service == "intel", compose
                if arches or target:
                    assert service == ("native-cuda" if native else "cuda"), compose
                    expected = expected_arches or arches or ("87" if target == "aarch64" else "89")
                    assert f"CUDA_ARCH={expected}" in compose, compose
                    if expected == "61;86":
                        assert any("12.9.1-devel" in arg for arg in compose), compose
                    check = shlex.split(next(line for line in lines if "docker run" in line))
                    assert check == ["docker", "run", "--rm", f"xchplot2:{service}", "--version"], check
                elif (hip or level_zero) and not (work / "drm").exists():
                    assert f"docker run --rm xchplot2:{service} --version" in result.stderr
                else:
                    devices = shlex.split(next(line for line in lines if "/compose.yaml" in line))
                    assert devices == ["docker", "compose", "-f", str(checkout / "compose.yaml"),
                                       "run", "--rm", service, "devices", "-v"], devices

            (missing / "nvidia-smi").write_text("#!/bin/sh\necho 8.6\n")
            (missing / "nvidia-smi").chmod(0o755)
            check_container_hint(False)  # No CMake to select a target.
            check_container_hint(False, cpu=True)  # A visible GPU need not be a build target.
            # Keep an explicit non-CUDA target on a mixed desktop, before
            # and after CMake can run its target selection.
            for card, vendor in enumerate(("0x1002", "0x8086")):
                device = work / "drm" / f"card{card}" / "device"
                device.mkdir(parents=True)
                (device / "vendor").write_text(vendor)
            check_container_hint(False, hip="hip:gfx1031")
            check_container_hint(False, level_zero=True)
            (missing / "cmake").symlink_to(shutil.which("cmake"))
            check_container_hint(False, cpu=True)
            check_container_hint(False, hip="hip:gfx1031")
            check_container_hint(False, level_zero=True)
            check_container_hint(False, hip="hip:gfx1031;hip:gfx1100", expected_arches="generic", level_zero=True)
            (work / "drm").rename(work / "mixed-drm")
            check_container_hint(False, hip="hip:gfx1031")
            (missing / "cmake").unlink()
            (missing / "nvidia-smi").unlink()
            check_container_hint(False, cpu=True)
            check_container_hint(False, "61;86")
            check_container_hint(False, "sm_61-real;compute_86-virtual", expected_arches="61;86")
            (missing / "cmake").symlink_to(shutil.which("cmake"))
            check_container_hint(False, cpu=True)
            check_container_hint(False, level_zero=True)
            check_container_hint(False, "86", level_zero=True)
            check_container_hint(False, "61")
            # Presence and targets must come from one ROCm inventory.
            probes_log = probes / "rocm-calls"
            probes_log.write_text("")
            inventory.write_text("  Name: gfx1031\n")
            (probes / "cuda-caps").write_text("")
            configure_args.unlink(missing_ok=True)
            attempt = subprocess.run([build_script], env=cargo_env, text=True, capture_output=True)
            assert attempt.returncode != 0 and configure_args.is_file(), attempt.stderr
            assert "-DACPP_TARGETS=hip:gfx1031" in configure_args.read_text().splitlines()
            assert probes_log.read_text().splitlines() == ["probe"]
            inventory.write_text("")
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

            def check_cuda_compiler():
                # A CUDA 12 command with required arguments wins over CUDA
                # 13 on PATH. The former can still target the Pascal card.
                custom = work / "custom nvcc"
                custom.write_text('#!/bin/sh\n[ "$1" = "-DPROBE=two words" ] && [ "$2" = "--version" ] || exit 1\n'
                                  'echo "Cuda compilation tools, release 12.9"\n')
                custom.chmod(0o755)
                (probes / "cuda-caps").write_text("6.1\n8.6\n")
                override = f'"{custom}" "-DPROBE=two words"'
                for command in (override, str(custom)):
                    configure_args.unlink(missing_ok=True)
                    attempt = subprocess.run([build_script], env=dict(cargo_env, CUDACXX=command),
                                             text=True, capture_output=True)
                    assert attempt.returncode != 0
                    if command == override:
                        assert configure_args.is_file(), attempt.stderr
                        args = configure_args.read_text().splitlines()
                        assert "-DCMAKE_CUDA_ARCHITECTURES=61;86" in args, args
                        assert not any(arg.startswith("-DCMAKE_CUDA_COMPILER=") for arg in args), args
                    else:
                        assert not configure_args.exists() and "CUDACXX" in attempt.stderr, attempt.stderr

            check_cuda_compiler()
            (probes / "cuda-caps").write_text("")
            check_adaptivecpp_prefix(work, cargo_env, build_script)
            # Native CUDA shares the architecture policy but must not pick up
            # SYCL settings (even when inherited from a previous build).
            subprocess.run(["rustc", "--edition=2021", ROOT / "backends/cuda/build.rs", "-o", build_script], check=True)
            cargo_env.update(CARGO_PKG_NAME="xchplot2-cuda", CARGO_MANIFEST_DIR=str(ROOT / "backends/cuda"),
                             ACPP_TARGETS="hip:gfx1100", XCHPLOT2_BUILD_CUDA="OFF")
            check_container_hint(True, "61;86")  # No host GPU or C++ compiler.
            check_container_hint(True, "61-real;86-virtual", expected_arches="61;86")
            check_container_hint(True, target="aarch64")
            (missing / "cmake").unlink()
            check_container_hint(True, target="aarch64")
            check_container_hint(True, target="x86_64")
            check_container_hint(True, "86", target="aarch64")
            check_cuda_compiler()
            for devices, override, target, expected in [("6.1\n8.6\n", "", "x86_64", "86"),
                                                       ("6.1\n", "", "x86_64", None),
                                                       ("6.1\n", "90", "x86_64", "90"),
                                                       ("", "", "aarch64", "87"),
                                                       ("", "", "x86_64", "89")]:
                (probes / "cuda-caps").write_text(devices)
                configure_args.unlink(missing_ok=True)
                attempt = subprocess.run([build_script], env=dict(cargo_env, CUDA_ARCHITECTURES=override,
                                                                  CARGO_CFG_TARGET_ARCH=target),
                                         text=True, capture_output=True)
                assert attempt.returncode != 0, attempt.stderr
                if not expected:
                    assert "No detected NVIDIA GPU" in attempt.stderr and not configure_args.exists()
                    continue
                args = configure_args.read_text().splitlines()
                assert args[:2] == ["-S", str(ROOT)]
                assert "-DXCHPLOT2_BACKEND=cuda" in args and f"-DCMAKE_CUDA_ARCHITECTURES={expected}" in args
                assert not any(arg.startswith(("-DACPP_", "-UAdaptiveCpp_DIR", "-DXCHPLOT2_BUILD_CUDA=")) for arg in args)

            # A Git upgrade can reuse OUT_DIR with a different checkout.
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

            # Keep the cache on a normal rebuild, refresh it when CMake
            # would ignore a changed compiler or a new required argument.
            command_id, compiler = (build / "target-selection.txt").read_text().splitlines()[-2:]
            (build / "CMakeCache.txt").write_text(
                f"CMAKE_CUDA_COMPILER:FILEPATH={compiler}\nXCHPLOT2_CUDA_COMMAND:INTERNAL={command_id}\n")
            for change in ({}, {"CUDACXX": f'"{compiler}" -lineinfo'},
                           {"CUDAHOSTCXX": "/test/g++"}, {"NVCC_CCBIN": "/test/clang++"}):
                configure_args.unlink()
                attempt = subprocess.run([build_script], env=dict(cargo_env, CUDA_ARCHITECTURES="90", **change),
                                         text=True, capture_output=True)
                assert attempt.returncode != 0 and configure_args.is_file(), attempt.stderr
                assert ("--fresh" in configure_args.read_text().splitlines()) == bool(change)

            # Let the configure and build stubs succeed so we can inspect
            # Cargo's linker inputs as well as the selected architectures.
            cmake.write_text('#!/bin/sh\ncase "$1" in -S|--build) exit 0 ;; esac\n'
                             f'exec "{shutil.which("cmake")}" "$@"\n')
            attempt = subprocess.run([build_script], env=dict(
                cargo_env, CARGO_PKG_NAME="xchplot2", CARGO_MANIFEST_DIR=str(ROOT), ACPP_TARGETS="generic"),
                text=True, capture_output=True)
            assert attempt.returncode == 0, attempt.stderr
            for key in ("CMAKE_PREFIX_PATH", "AdaptiveCpp_DIR", "AdaptiveCpp_ROOT", "ACPP_PREFIX"):
                assert f"cargo:rerun-if-env-changed={key}" in attempt.stdout.splitlines()
            other = work / "other toolkit"
            attempt = subprocess.run([build_script], env=dict(
                cargo_env, CUDACXX=f'"{toolkit / "bin/nvcc"}" -lineinfo',
                CUDA_PATH=str(other), CUDA_ARCHITECTURES="86"), text=True, capture_output=True)
            assert attempt.returncode == 0, attempt.stderr
            paths = [line.split("=", 2)[-1] for line in attempt.stdout.splitlines()
                     if line.startswith("cargo:rustc-link-search=native=")]
            for arch in ("x86_64-linux", "aarch64-linux", "sbsa-linux"):
                selected = str(toolkit.resolve() / "targets" / arch / "lib")
                assert selected in paths and paths.index(selected) < paths.index(str(other / "lib64")), paths

    # Exercise the dependency bootstrap without downloading AdaptiveCpp or
    # installing packages. A loader without headers must not select Intel on
    # a mixed host, while an explicit Intel request must explain the failure.
    compiler_root = work / "llvm"
    (compiler_root / "bin").mkdir(parents=True)
    compiler = compiler_root / "bin/clang++"
    dependencies = work / "dependencies.cmake"
    dependencies.write_text(
        f'include("{policy}")\n'
        f'include("{ROOT / "cmake/AdaptiveCppDependencies.cmake"}")\n'
        f'xchplot2_check_adaptivecpp_dependencies("{compiler_root}" 20)\n'
        f'file(WRITE "{output}" "${{WITH_LEVEL_ZERO_BACKEND}}")\n')
    cross_cuda = {"X2_HAVE_INTEL": "ON", "CMAKE_CUDA_ARCHITECTURES": "86"}
    mixed = {"X2_HAVE_NVIDIA": "ON", "X2_HAVE_AMD": "ON", "X2_HAVE_INTEL": "ON", "XCHPLOT2_BUILD_CUDA": "OFF"}
    for cxx, omp, ze, facts, expected, missing in (
        (0, 0, 1, {"X2_HAVE_NVIDIA": "ON", "X2_HAVE_INTEL": "ON"}, "OFF", ()),
        (0, 0, 1, {"X2_HAVE_INTEL": "ON"}, None, ("Level Zero loader and headers",)),
        (0, 0, 1, cross_cuda, "OFF", ()),
        (0, 0, 0, cross_cuda, "ON", ()),
        (0, 0, 0, {**cross_cuda, "WITH_LEVEL_ZERO_BACKEND": "OFF"}, "OFF", ()),
        (0, 0, 1, {**cross_cuda, "XCHPLOT2_BUILD_CUDA": "OFF"}, None, ("Level Zero loader and headers",)),
        (0, 0, 1, {**cross_cuda, "WITH_LEVEL_ZERO_BACKEND": "ON"}, None,
         ("Level Zero loader and headers", "--gpu nvidia --level-zero on")),
        (0, 0, 1, {"X2_HAVE_INTEL": "ON", "XCHPLOT2_BUILD_CUDA": "ON"}, None, ("Level Zero loader and headers",)),
        (0, 0, 1, {"WITH_LEVEL_ZERO_BACKEND": "ON"}, None, ("Level Zero loader and headers",)),
        (0, 0, 1, {**mixed, "WITH_LEVEL_ZERO_BACKEND": "ON"}, None, ("--gpu intel",)),
        (0, 1, 1, {**mixed, "ACPP_TARGETS": "hip:gfx1031"}, None, ("--gpu amd",)),
        (0, 0, 1, {**mixed, "ACPP_TARGETS": "hip:gfx1031", "WITH_LEVEL_ZERO_BACKEND": "ON"},
         None, ("--gpu amd --level-zero on",)),
        (0, 1, 1, {"ACPP_TARGETS": "hip:gfx1031"}, None, ("--gpu amd",)),
        (0, 0, 1, {"WITH_LEVEL_ZERO_BACKEND": "OFF", "X2_HAVE_INTEL": "ON"}, "OFF", ()),
        (0, 0, 0, {}, "ON", ()),
        (0, 0, 0, {"ACPP_TARGETS": "omp"}, "OFF", ()),
        (0, 1, 1, {"ACPP_TARGETS": "omp"}, None,
         ("LLVM OpenMP headers and runtime", "Manual dependencies", "INSTALL.md")),
        (0, 1, 1, {"ACPP_TARGETS": "omp", "X2_HAVE_INTEL": "ON"}, None,
         ("LLVM OpenMP headers and runtime", "Manual dependencies", "INSTALL.md")),
        (0, 1, 1, {"ACPP_TARGETS": "omp", "XCHPLOT2_BUILD_CUDA": "ON"}, None,
         ("LLVM OpenMP headers and runtime", "--gpu nvidia")),
        (0, 0, 1, {"ACPP_TARGETS": "omp", "WITH_LEVEL_ZERO_BACKEND": "ON"}, None,
         ("Level Zero loader and headers", "--gpu intel")),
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
            if "Manual dependencies" in missing:
                assert "install-deps.sh" not in result.stderr, result.stderr
            else:
                assert "install-deps.sh" in result.stderr, result.stderr
        else:
            assert result.returncode == 0, result.stderr
            assert output.read_text() == expected, (facts, result.stdout)
print("build selection: target policy, toolchain compatibility and dependency checks passed")
