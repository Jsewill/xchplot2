#!/usr/bin/env python3
"""Retain the release build's runnable GPU qualification tools for CI."""
import argparse
import io
import json
import os
from pathlib import Path
import re
import subprocess
import tarfile


def package(build, output):
    parity = Path("tools/parity")
    manifest = parity / "parity-tools.txt"
    executables = set((build / manifest).read_text(encoding="utf-8").splitlines())
    if not executables or any(name in ("", ".", "..") or Path(name).name != name for name in executables):
        raise ValueError("invalid CMake parity executable list")
    # Check the real CTest registration before archiving. Incomplete builds
    # omit the command from their discovery output.
    tests = json.loads(subprocess.check_output(
        ["ctest", "--test-dir", build, "--show-only=json-v1"], text=True))["tests"]
    if not tests:
        raise ValueError("release build has no registered tests")
    for test in tests:
        if not test.get("command"):
            raise ValueError(f'release test executable is missing: {test["name"]}')
        executable = test["command"][0]
        relative = Path(executable).relative_to(build)
        if relative.parent != parity or relative.name not in executables:
            raise ValueError(f"unexpected release test executable: {executable}")
    # Registered tests can launch sibling executables with no CTest entry.
    suffix = ".exe" if os.name == "nt" else ""
    parity_paths = [build / parity / name for name in sorted(executables)]
    for path in parity_paths:
        if path.suffix != suffix or not path.is_file() or not os.access(path, os.X_OK):
            raise ValueError(f"release parity executable is missing or not runnable: {path.name}")
    # Relocate CMake's own cases, arguments and test properties together.
    index = (build / "CTestTestfile.cmake").read_text(encoding="utf-8")
    # An extracted archive has no CMake build tree for CTest to check.
    index = re.sub(r'(?m)^(set_tests_properties\([^\r\n]*?) +_CMAKE_TEST_BUILD_DEPENDS "(?:\\.|[^"\\\r\n])*"',
                   r"\1", index)
    index = index.replace(build.as_posix() + "/", "${CMAKE_CURRENT_LIST_DIR}/").encode("utf-8")
    with tarfile.open(output, "w:gz", compresslevel=1, dereference=True) as archive:
        archive.add(build / "BUILDINFO.txt", arcname="BUILDINFO.txt")
        archive.add(build / "candidate.sha256", arcname="candidate.sha256")
        info = (build / "BUILDINFO.txt").read_text(encoding="utf-8").splitlines()
        native = "Backend: native CUDA" in info
        for name in (("gpu_ci_info",) if native else ("gpu_ci_info", "hellosycl")):
            path = Path("tools/sanity") / (name + suffix)
            archive.add(build / path, arcname=path.as_posix())
        archive.add(build / manifest, arcname=manifest.as_posix())
        for path in parity_paths:
            archive.add(path, arcname=path.relative_to(build).as_posix())
        info = tarfile.TarInfo("CTestTestfile.cmake")
        info.size = len(index)
        archive.addfile(info, io.BytesIO(index))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("build", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    package(args.build.resolve(), args.output)
