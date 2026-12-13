#!/usr/bin/env python3
"""Check CUDA preflight with stub compilers and the optional Docker build context."""
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]


def compiler(root, version, supported):
    nvcc = root / "bin/nvcc"
    nvcc.parent.mkdir(parents=True)
    nvcc.write_text('#!/bin/sh\ncase "$1" in\n'
                    f'--version) printf "Cuda compilation tools, release {version}\\n" ;;\n'
                    f'--list-gpu-arch) printf "{supported}\\n" ;;\nesac\n')
    nvcc.chmod(0o755)
    return nvcc


with tempfile.TemporaryDirectory() as tmp:
    work = Path(tmp)
    script = work / "arches.cmake"
    output = work / "arches.txt"
    script.write_text('cmake_minimum_required(VERSION 3.24)\n'
                      f'include("{ROOT / "cmake/CudaArchitectures.cmake"}")\n'
                      f'file(WRITE "{output}" "${{CMAKE_CUDA_ARCHITECTURES}}")\n')
    selected = compiler(work / "selected", "12.9", "compute_90\ncompute_61\ncompute_89\ncompute_100a")
    hinted = compiler(work / "hinted", "13.0", "compute_120\ncompute_75\ncompute_103")
    probe = work / "nvidia-smi"
    probe.write_text('#!/bin/sh\nprintf "12.0\\n8.9\\n6.1\\n8.9\\n[N/A]\\n"\n')
    probe.chmod(0o755)
    env = dict(os.environ, PATH=str(work) + os.pathsep + os.environ["PATH"],
               CUDA_PATH=str(hinted.parent.parent), CUDACXX=str(hinted))
    for requested, expected in (
        ("61", "61"),
        ("89;120", "89;90-virtual"),
        ("sm_89-real;86;120;121", "89-real;61-virtual;90-virtual"),
        ("native", "61-real;89-real;90-virtual"),
        ("all-major", "all-major"),
    ):
        result = subprocess.run(["cmake", f"-DCMAKE_CUDA_COMPILER={selected}",
                                 f"-DCMAKE_CUDA_ARCHITECTURES={requested}", "-P", script],
                                env=env, text=True, capture_output=True)
        assert result.returncode == 0, result.stderr
        assert output.read_text() == expected, (requested, output.read_text())

    # CMake's environment compiler also takes precedence over a toolkit hint.
    result = subprocess.run(["cmake", "-P", script], env=dict(env, CUDACXX=str(selected), CUDAARCHS="61"),
                            text=True, capture_output=True)
    assert result.returncode == 0 and output.read_text() == "61", result.stderr
    result = subprocess.run(["cmake", "-DCMAKE_CUDA_ARCHITECTURES=native", "-P", script],
                            env=env, text=True, capture_output=True)
    assert result.returncode == 0 and output.read_text() == "75-virtual;120-real", result.stderr
    result = subprocess.run(["cmake", "-DCMAKE_CUDA_ARCHITECTURES=61", "-P", script],
                            env=env, text=True, capture_output=True)
    assert result.returncode != 0 and "dropped codegen" in result.stderr, result.stderr

    # Use the engine's own ignore semantics on synthetic files only.
    if "--docker-context" in sys.argv:
        context = work / "context"
        context.mkdir()
        shutil.copyfile(ROOT / ".dockerignore", context / ".dockerignore")
        (context / "Dockerfile").write_text("FROM scratch\nCOPY . .\n")
        inputs = {"Cargo.toml", "Cargo.lock", "build.rs", "README.md", "CMakeLists.txt",
                  "cmake/CudaArchitectures.cmake", "contrib/pos2-solver-candidates.patch",
                  "contrib/pos2-inclusive-range.patch", "src/host/BatchWorkerRates.hpp",
                  "src/main.rs", "src/host/BatchPlotter.cpp", "tools/parity/group_merge_test.cpp",
                  "keygen-rs/Cargo.toml", "keygen-rs/Cargo.lock", "keygen-rs/src/lib.rs"}
        private = {"plots/one.gplot", "plots/two.plot2", "plots/renamed",
                   "plots/.xchplot2/grow-farm.plan", "xchplot2-job-1.tsv", "backup/custom-name",
                   "tools/xchplot2-job-2.tsv.tmp", "src/.xchplot2-work-owner/file.partial",
                   "keygen-rs/target/cache", "tools/__pycache__/cache"}
        for name in inputs | private:
            if name in inputs:
                assert (ROOT / name).is_file(), name
            path = context / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("fixture")
        copied = work / "copied"
        subprocess.run(["docker", "build", "--network=none", "--output", f"type=local,dest={copied}",
                        context], check=True)
        files = {str(path.relative_to(copied)) for path in copied.rglob("*") if path.is_file()}
        assert files == inputs, (inputs - files, files - inputs)
