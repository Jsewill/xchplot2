#!/usr/bin/env python3
"""Exercise an extracted binary archive without a compiler or GPU toolkit."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import os
import pathlib
import platform
import shutil
import subprocess
import sys
import tarfile
import tempfile
import zipfile


def archive_runtime(source, binary):
    variable = "PATH" if os.name == "nt" else "LD_LIBRARY_PATH"
    runtime = str(binary.parent if os.name == "nt" else binary.parent.parent / "lib")
    return {variable: runtime + (os.pathsep + source[variable] if source.get(variable) else "")}


def archive_workspace(scratch):
    directory = scratch.resolve(strict=True)
    if not directory.is_dir():
        raise ValueError(f"{directory} is not a directory")
    if sys.platform.startswith("linux"):
        # Match the tmpfs, ramfs and hugetlbfs check in GroupStorage.hpp.
        magic = subprocess.check_output(["stat", "-f", "-c", "%t", "--", directory], text=True)
        if (int(magic, 16) & 0xffffffff) in (0x01021994, 0x858458f6, 0x958458f6):
            raise ValueError(f"{directory} is on a RAM-backed filesystem")
    elif os.name == "nt":
        import ctypes
        import stat
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        volume = ctypes.create_unicode_buffer(32768)
        features = ctypes.c_uint32()
        if not kernel.GetVolumePathNameW(str(directory), volume, len(volume)):
            raise ctypes.WinError(ctypes.get_last_error())
        if not kernel.GetVolumeInformationW(volume, None, 0, None, None, ctypes.byref(features), None, 0):
            raise ctypes.WinError(ctypes.get_last_error())
        if kernel.GetDriveTypeW(volume) == 6:  # DRIVE_RAMDISK
            raise ValueError(f"{directory} is on a RAM-backed filesystem")
        if not features.value & 0x00000008:  # FILE_PERSISTENT_ACLS
            raise ValueError(f"choose a scratch directory that can protect the test pool credentials and spill files: {directory}")
        if directory.stat().st_file_attributes & (stat.FILE_ATTRIBUTE_COMPRESSED | stat.FILE_ATTRIBUTE_ENCRYPTED):
            raise ValueError(f"{directory} must be uncompressed and unencrypted for grouped plotting")
    return tempfile.TemporaryDirectory(prefix="xchplot2 release é-", dir=directory)


def file_sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def extract_archive(archive_path, work):
    digest = file_sha256(archive_path)
    checksum = pathlib.Path(str(archive_path) + ".sha256").read_text().split()
    if checksum != [digest, archive_path.name]:
        raise ValueError("Archive checksum mismatch")
    if archive_path.suffix == ".zip":
        with zipfile.ZipFile(archive_path) as archive:
            archive.extractall(work)
    else:
        with tarfile.open(archive_path) as archive:
            archive.extractall(work, filter="data")
    packages = list(work.iterdir())
    if len(packages) != 1 or not packages[0].is_dir():
        raise ValueError("Expected one package directory")
    return packages[0], digest


def check_cli_suites(binary, work):
    service_options = ["--service-manager"] if os.name == "nt" else []

    def run_suite(script, options, timeout):
        label = " ".join(map(str, (script, *options)))
        print(f"Running {label}", flush=True)
        try:
            subprocess.run([sys.executable, pathlib.Path(__file__).with_name(script), binary, *options],
                           check=True, timeout=timeout)
        except subprocess.CalledProcessError as error:
            return f"{label} exited with {error.returncode}"
        except subprocess.TimeoutExpired:
            return f"{label} timed out after {timeout} seconds"

    def run_group(suite, timeout):
        options = ["--suite", suite, "--scratch", work]
        if suite == "groups":
            options.append("--automatic-compute")
        return run_suite("group-cli.py", options, timeout)

    results = [run_suite("recovery.py", [], 720)]
    if sys.platform == "linux":
        # Protected replotting observes live CPU availability. Give each
        # suite the runner to itself and replotting its own time limit.
        results.append(run_group("groups", 15 * 60))
        results.append(run_group("farm", 15 * 60))
        results.append(run_group("replot", 60 * 60))
    else:
        with ThreadPoolExecutor(max_workers=1) as pool:
            farm = pool.submit(run_group, "farm", 60 * 60)
            results.append(run_group("groups", 60 * 60))
            results.append(farm.result())
    results.append(run_suite("compute-cli.py", ["--scratch", work, *service_options], 15 * 60))
    failures = [error for error in results if error]
    if failures:
        raise SystemExit("\n".join(failures))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=pathlib.Path)
    parser.add_argument("--scratch", type=pathlib.Path, default=pathlib.Path.cwd(),
                        help="Existing disk-backed directory for extraction, plots and spill (default: current directory)")
    args = parser.parse_args()
    try:
        workspace = archive_workspace(args.scratch)
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        parser.error(f"choose a writable disk-backed directory with --scratch: {error}")
    with workspace as temporary:
        work = pathlib.Path(temporary)
        # Recovery, JIT and child CLI processes also create temporary files.
        os.environ["TMPDIR"] = temporary
        if os.name == "nt":
            os.environ["TMP"] = os.environ["TEMP"] = temporary
        package, _ = extract_archive(args.archive, work)
        arm64 = platform.machine().lower() in ("aarch64", "arm64")
        for internal in ("BUILDINFO.txt", "candidate.sha256"):
            assert not (package / internal).exists(), f"Public archive includes qualification file {internal}"
        for name in ("README.txt", "licenses/LICENSE", "licenses/NOTICE", "licenses/mdns.txt", "licenses/rust.txt",
                     "licenses/pos2-chip.txt", "licenses/fse.txt", "licenses/aes.txt", "licenses/cuda.txt",
                     "licenses/cuda-cccl.txt", "licenses/rust-standard-library/COPYRIGHT-library.html"):
            assert (package / name).stat().st_size > 0, f"Missing or empty {name}"
        binary = package / ("bin/xchplot2.exe" if os.name == "nt" else "bin/xchplot2")
        if os.name == "nt":
            with binary.open("rb") as executable:
                header = executable.read(64)
                assert header[:2] == b"MZ", "Expected a Windows executable"
                executable.seek(int.from_bytes(header[60:64], "little"))
                pe = executable.read(6)
            machine = 0xAA64 if platform.machine().lower() in ("aarch64", "arm64") else 0x8664
            assert pe[:4] == b"PE\0\0" and int.from_bytes(pe[4:6], "little") == machine, "Archive CPU architecture mismatch"
        else:
            with binary.open("rb") as executable:
                header = executable.read(20)
            machine = 183 if platform.machine().lower() in ("aarch64", "arm64") else 62
            assert header[:6] == b"\x7fELF\x02\x01", "Expected a 64-bit little-endian ELF executable"
            assert int.from_bytes(header[18:20], "little") == machine, "Archive CPU architecture mismatch"
        subprocess.run([binary, "--help", "--config", os.devnull], check=True, timeout=30)
        group_id, memo = "ab" * 32, "00" * 112
        manifest = work / "cpu.tsv"
        manifest.write_text(f"18 2 0 0 gplot-v2 {group_id} {memo} . cpu.gplot\n")
        subprocess.run([binary, "batch", manifest, "--devices", "cpu", "--cpu-workers", "2",
                        "--config", os.devnull],
                       cwd=work, check=True, timeout=180)
        subprocess.run([binary, "verify", work / "cpu.gplot", "--full", "--trials", "100",
                        "--config", os.devnull],
                       check=True, timeout=180)
        subprocess.run([binary, "test", "18", group_id, "2", "0", "0", "-m", memo,
                        "-o", work, "-N", "reference.gplot", "--config", os.devnull],
                       check=True, timeout=180)
        reference = (work / "reference.gplot").read_bytes()
        assert (work / "cpu.gplot").read_bytes() == reference, "CPU batch differs from single plot"
        if os.name == "nt":
            assert (package / "licenses/microsoft-runtime.txt").stat().st_size > 0
        assert (package / ("licenses/openssl.txt" if os.name == "nt" else "licenses/libssl-dev.txt")).stat().st_size > 0
        check_cli_suites(binary, work)
        print("Release archive: extraction, grouped CLI, CPU plotting, and full proofs passed")


if __name__ == "__main__":
    main()
