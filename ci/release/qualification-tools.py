#!/usr/bin/env python3
"""Retain the release build's runnable GPU qualification tools for CI."""
import argparse
import io
import json
import os
from pathlib import Path
import subprocess
import tarfile


def package(build, output):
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
        if relative.parent != Path("tools/parity"):
            raise ValueError(f"unexpected release test executable: {executable}")
    # Relocate CMake's own cases, arguments and test properties together.
    index = (build / "CTestTestfile.cmake").read_text(encoding="utf-8")
    index = index.replace(build.as_posix() + "/", "${CMAKE_CURRENT_LIST_DIR}/").encode("utf-8")
    suffix = ".exe" if os.name == "nt" else ""
    checksum, = (build / "dist").glob("*.sha256")
    with tarfile.open(output, "w:gz", compresslevel=1, dereference=True) as archive:
        archive.add(build / "BUILDINFO.txt", arcname="BUILDINFO.txt")
        archive.add(checksum, arcname="candidate.sha256")
        for name in ("gpu_ci_info", "hellosycl"):
            path = Path("tools/sanity") / (name + suffix)
            archive.add(build / path, arcname=path.as_posix())
        # Compatibility tests start sibling fixtures that have no independent
        # CTest registration. Include those release-built executables as well.
        for path in sorted((build / "tools/parity").iterdir()):
            if path.is_file() and path.suffix == suffix and os.access(path, os.X_OK):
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
