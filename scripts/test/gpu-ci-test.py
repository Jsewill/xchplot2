#!/usr/bin/env python3
"""Host-only checks for GPU CI's backend and capacity gates."""
from pathlib import Path
import hashlib
import json
import os
import runpy
import subprocess
import sys
import tarfile
import tempfile
from types import SimpleNamespace
from unittest.mock import patch
import zipfile

ci = runpy.run_path(str(Path(__file__).with_name("gpu-ci.py")))
MIB = ci["MIB"]
parse = ci["parse_inventory"]
select = ci["tier_caps"]
vectors = ci["plot_vectors"](28)
assert [(v["k"], v["strength"], v["plot_index"], v["collection"], v["raw"])
        for v in vectors] == [(28, 2, 0, 0, False), (18, 3, 65535, 255, True),
                              (18, 4, 1, 1, True), (18, 9, 0, 0, True)]
assert vectors[0]["group_id"] == "ab" * 32 and vectors[0]["memo"] == "00" * 112
assert vectors[1]["group_id"] == "ff" * 32 and bytes.fromhex(vectors[1]["memo"]) == bytes(range(255))
assert bytes.fromhex(vectors[2]["group_id"]) == bytes(range(32))
assert ci["plot_vectors"](18)[0]["k"] == 18
assert ci["plot_vectors"](18, release_archive=True) == ci["plot_vectors"](18)
assert ci["plot_vectors"](28, release_archive=True) == [*vectors, dict(vectors[0], name="k22", k=22)]

with tempfile.TemporaryDirectory() as directory:
    root = Path(directory)
    seen = []
    ci["cpu_reference"]("xchplot2", "reference", vectors[0], root / "cpu.gplot", ["--max-host-ram", "11G"],
                        lambda label, command, **kwargs: seen.append((label, command, kwargs)))
    label, command, options = seen.pop()
    assert label == "reference" and command[1] == "batch" and options["cwd"] == root
    assert command[command.index("--devices") + 1] == "cpu" and command[command.index("--cpu-workers") + 1] == "1"
    assert command[-2:] == ["--max-host-ram", "11G"]
    assert Path(command[2]).read_text().split() == ["28", "2", "0", "0", "gplot-v2", "ab" * 32, "00" * 112, ".", "cpu.gplot"]

def rejects(function, *args, **kwargs):
    try:
        function(*args, **kwargs)
    except (ValueError, KeyError):
        return
    raise AssertionError(f"Accepted invalid CI input: {args}")


info = dict(total_bytes=8192 * MIB, free_bytes=7900 * MIB, margin_bytes=128 * MIB,
            tiny=1100 * MIB, pinned=1150 * MIB, minimal=3900 * MIB,
            compact=5200 * MIB, plain=7290 * MIB)
text = "backend=cuda\nmemory_kind=dedicated\nspill_tiers=tiny,pinned,minimal,compact\n" + "".join(f"{key}={value}\n" for key, value in info.items())
info["spill_tiers"] = ["tiny", "pinned", "minimal", "compact"]
info["memory_kind"] = "dedicated"
assert parse(text, "cuda") == info
assert parse(text.replace("memory_kind=dedicated", "memory_kind=shared"), "cuda") == dict(info, memory_kind="shared")
rejects(parse, text.replace("memory_kind=dedicated\n", ""), "cuda")
assert parse(text.replace("memory_kind=dedicated", "memory_kind=unknown"), "cuda") == dict(info, memory_kind="unknown")
rejects(parse, text.replace("memory_kind=dedicated", "memory_kind=invalid"), "cuda")
rejects(parse, text, "hip")
rejects(parse, "backend=cuda\ntotal_bytes=0\n", "cuda")
rejects(parse, text + "unknown=1\n", "cuda")
assert parse(text + "packed_tiny=1\n", "cuda")["packed_tiny"] == 1
rejects(parse, text + "packed_tiny=2\n", "cuda")
rejects(parse, text + "packed_unknown=1\n", "cuda")
rejects(parse, text.replace("spill_tiers=tiny,pinned,minimal,compact", "spill_tiers=plain"), "cuda")
native_text = ("backend=cuda\nmemory_kind=dedicated\nspill_tiers=minimal,compact\n"
               f"total_bytes={8192*MIB}\nfree_bytes={7900*MIB}\nmargin_bytes={256*MIB}\n"
               f"tiny={1064*MIB}\nminimal={3640*MIB}\ncompact={5200*MIB}\nplain={7290*MIB}\n")
native = parse(native_text, "cuda", "cuda")
assert "pinned" not in native and native["spill_tiers"] == ["minimal", "compact"]
rejects(parse, native_text, "cuda", "sycl")
rejects(parse, text, "cuda", "cuda")
rejects(parse, native_text.replace("minimal,compact", "tiny,compact"), "cuda")
rejects(parse, native_text.replace("backend=cuda", "backend=hip"), "hip")
assert select(info)["tiny"] == 1228
assert select(dict(info, tiny=1100 * MIB + 1))["tiny"] == 1229
assert select(info, 8192) == select(info)
rejects(select, dict(info, memory_kind="shared"), 8192)
rejects(select, dict(info, memory_kind="unknown"), 8192)
small = dict(info, total_bytes=2048 * MIB, free_bytes=1600 * MIB)
assert set(select(small, 2048)) == {"tiny", "pinned"}
assert set(select(small, archive_correctness=True)) == {"tiny", "pinned"}
rejects(select, dict(small, free_bytes=1228 * MIB), archive_correctness=True)
rejects(select, small)  # A nightly lane cannot quietly omit larger tiers.
rejects(select, info, 2048)  # A large card cannot stand in for a small one.
rejects(select, info, 24576)
rejects(select, dict(small, free_bytes=500 * MIB), 2048)
rejects(select, dict(small, free_bytes=1228 * MIB), 2048)
rejects(select, dict(info, free_bytes=2048 * MIB), 8192)
rejects(select, dict(small, free_bytes=1228 * MIB - 1), 2048)

with tempfile.TemporaryDirectory() as directory, patch.object(sys, "platform", "linux"):
    root = Path(directory)
    args = SimpleNamespace(backend="hip", suite="correctness", archive=True, max_host_ram_gib=2)
    group_info = dict(memory_kind="dedicated", margin_bytes=MIB)
    host = 2 * 1024 * MIB
    probe_calls = []

    def mixed_tier(s2=2*MIB, s3=3*MIB, free=4*MIB, available=host):
        def probe(label, command):
            probe_calls.append(command)
            assert command == ["probe", "hip", "--group-compact-k28"]
            (root / (label + ".log")).write_text(
                f"compact_s2={s2} compact_s3={s3} host_bytes={host} free_bytes={free} host_available_bytes={available}\n")
        return ci["mixed_group_tier"]("probe", args, group_info, root, probe)

    assert mixed_tier() == "compact"
    assert mixed_tier(free=4*MIB - 1) == "auto" and mixed_tier(s2=4*MIB) == "auto"
    assert mixed_tier(available=host - 1) == "auto"
    args.max_host_ram_gib = 1
    assert mixed_tier() == "auto"
    args.max_host_ram_gib = None
    group_info["memory_kind"] = "shared"
    assert mixed_tier() == "auto" and mixed_tier(available=host + 4*MIB) == "compact"
    before = len(probe_calls)
    for args.backend, args.suite, args.archive in (("cuda", "correctness", True), ("hip", "quick", True),
                                                  ("hip", "vram", True), ("hip", "correctness", None)):
        assert mixed_tier() == "auto"
    assert len(probe_calls) == before

    for tier in ("auto", "compact"):
        def run_mixed(label, command, **kwargs):
            if label == "group-mixed-k28":
                assert command.count("--tier") == int(tier == "compact") and "--max-vram" not in command
                if tier == "compact":
                    assert command[command.index("--tier") + 1] == "compact"
                for strength in (2, 3):
                    (root / f"mixed-k28-s{strength}.gplot").write_bytes(bytes([strength]))
            else:
                assert label == "group-mixed-k28-s3-reference"
                (root / "mixed-reference.gplot").write_bytes(bytes([3]))
            assert command[command.index("--max-host-ram") + 1] == "2G"

        baseline = dict(vectors[0], reference_sha256=hashlib.sha256(bytes([2])).hexdigest())
        result = ci["mixed_group_batch"]("binary", baseline, root, ["--max-host-ram", "2G"], run_mixed,
                                         lambda label, plot: plot.read_bytes()[0], tier)
        assert result == dict(tier=tier, rows=[dict(k=28, strength=s, full_proofs_validated=s) for s in (2, 3)])

env = ci["test_environment"]({"PATH": "/bin", "LD_LIBRARY_PATH": "/toolchain",
    "POS2GPU_MAX_VRAM_MB": "2048", "POS2GPU_SKIP_SELFTEST": "1",
    "POS2GPU_ASSERT_VRAM": "0", "POS2GPU_VRAM_MARGIN_MB": "256",
    "XCHPLOT2_MAX_HOST_RAM": "1G", "XCHPLOT2_SYCL_CPU_BENCH": "1", "ACPP_VISIBILITY_MASK": "omp"}, "level_zero")
assert env["PATH"] == "/bin" and env["LD_LIBRARY_PATH"] == "/toolchain"
assert env["ACPP_VISIBILITY_MASK"] == "ze"
assert ci["test_environment"]({}, "opencl")["ACPP_VISIBILITY_MASK"] == "ocl"
assert not any(key.startswith(("XCHPLOT2_", "POS2GPU_")) for key in env)
for budget in ("0", "-1", str(2**34)):
    result = subprocess.run([sys.executable, str(Path(__file__).with_name("gpu-ci.py")), ".",
                             "--backend", "cuda", "--logs", "/invalid-unused-log-path",
                             "--max-host-ram-gib", budget], capture_output=True, text=True)
    assert result.returncode == 2 and "must be a positive integer below" in result.stderr


full_revision = "0123456789abcdef" * 4
for length in (40, 64):
    for dirty in ("", "-dirty"):
        version = f"xchplot2 0.15.0 ({full_revision[:12]}{dirty})"
        inventory = f"xchplot2 0.15.0\nSource: {full_revision[:length]}{dirty}\n"
        ci["check_archive_version"](version, inventory)
        ci["check_archive_version"](version + "\r\n", inventory.replace("\n", "\r\n"))
        ci["check_archive_version"]("driver diagnostic\n" + version, inventory)
        other_status = "" if dirty else "-dirty"
        for stale in (inventory.replace("0.15.0", "0.14.1"), inventory.replace("012345", "fedcba"),
                      f"xchplot2 0.15.0\nSource: {full_revision[:length]}{other_status}\n"):
            rejects(ci["check_archive_version"], version, stale)

# Packaging an existing binary must use its last build stamp, even if the
# checkout has changed in between. The next incremental build refreshes both.
with tempfile.TemporaryDirectory(prefix="xchplot2 revision ") as directory:
    root = Path(directory)
    source = root / "source"
    source.mkdir()
    cmake = Path(__file__).resolve().parents[2] / "cmake"
    git = ["git", "-C", str(source), "-c", "user.name=Fixture", "-c", "user.email=test@example.invalid",
           "-c", "commit.gpgsign=false", "-c", "core.hooksPath=" + (root / "no-hooks").as_posix()]
    subprocess.run([*git, "init", "--quiet"], check=True)
    (source / "CMakeLists.txt").write_text('cmake_minimum_required(VERSION 3.24)\n'
        'project(fixture VERSION 0.15.0 LANGUAGES NONE)\n'
        f'include("{(cmake / "BuildVersion.cmake").as_posix()}")\n'
        'add_custom_target(release_cli)\nadd_dependencies(release_cli xchplot2_version)\n'
        'xchplot2_record_installed_revision(release_cli)\n')
    tracked = source / "tracked"
    tracked.write_text("first\n")
    subprocess.run([*git, "add", "tracked", "CMakeLists.txt"], check=True)
    subprocess.run([*git, "commit", "--quiet", "-m", "first"], check=True)
    build = root / "build"
    subprocess.run(["cmake", "-S", source, "-B", build, "-DCMAKE_BUILD_TYPE=Release"], check=True, stdout=subprocess.DEVNULL)
    archive = build / "fixture.zip"
    archive.touch()
    (build / "BUILDINFO.txt.in").write_text("xchplot2 0.15.0\nSource: @source_revision@\n")
    seal = ["cmake", f"-DCPACK_PACKAGE_FILES={archive.as_posix()}", f"-DCPACK_XCHPLOT2_BUILD_DIR={build.as_posix()}",
            "-P", cmake / "RecordCandidate.cmake"]

    def build_target(target):
        subprocess.run(["cmake", "--build", build, "--config", "Release", "--target", target], check=True, stdout=subprocess.DEVNULL)
        header = (build / "xchplot2-version/BuildVersion.hpp").read_text()
        return next(line.split('"')[1] for line in header.splitlines() if "XCHPLOT2_REVISION" in line)

    def check_revision(expected, revision):
        subprocess.run(["cmake", "--install", build, "--config", "Release", "--prefix", root / "installed"],
                       check=True, stdout=subprocess.DEVNULL)
        subprocess.run(seal, check=True)
        inventory = (build / "BUILDINFO.txt").read_text()
        assert inventory.splitlines() == ["xchplot2 0.15.0", "Source: " + expected]
        ci["check_archive_version"](f"xchplot2 0.15.0 ({revision})", inventory)

    first = subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip()
    tracked.write_text("second\n")
    linked = build_target("release_cli")
    check_revision(first + "-dirty", linked)
    subprocess.run([*git, "commit", "--quiet", "-am", "second"], check=True)
    assert build_target("xchplot2_version") != linked
    check_revision(first + "-dirty", linked)
    check_revision(subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip(), build_target("release_cli"))
    (build / "xchplot2-version/InstalledRevision.txt").write_text(linked + "\n")
    result = subprocess.run(seal, capture_output=True, text=True)
    assert result.returncode != 0 and "identifiable Git revision" in result.stderr

# Reject unusable release scratch before opening an archive or running tests.
with tempfile.TemporaryDirectory() as directory:
    release = Path(__file__).with_name("release.py").resolve()
    root = Path(directory)
    missing = root / "missing"
    result = subprocess.run([sys.executable, release, "unopened.zip", "--scratch", missing],
                            cwd=root, capture_output=True, text=True)
    assert result.returncode == 2 and "--scratch" in result.stderr and missing.name in result.stderr
    assert not missing.exists()
    shm = Path("/dev/shm")
    if sys.platform.startswith("linux") and shm.is_dir() and subprocess.check_output(
            ["stat", "-f", "-c", "%T", "--", shm], text=True).strip() == "tmpfs":
        for options in ([], ["--scratch", shm]):
            result = subprocess.run([sys.executable, release, "unopened.zip", *options],
                                    cwd=shm, capture_output=True, text=True)
            assert result.returncode == 2 and "RAM-backed" in result.stderr and "--scratch" in result.stderr

# Archive qualification must select the packaged binary and reject checksum or
# source/toolchain mismatches before any GPU inventory or executable runs.
with tempfile.TemporaryDirectory(prefix="xchplot2-archive-check-") as directory:
    root = Path(directory)
    build = root / "build"
    build.mkdir()
    buildinfo = b"Source: public-fixture\r\nC++: fixture compiler\r\n"
    (build / "BUILDINFO.txt").write_bytes(buildinfo)
    archive = root / "fixture.zip"
    entry = ci["executable"](Path("fixture/bin/xchplot2"))
    with zipfile.ZipFile(archive, "w") as package:
        package.writestr(entry.as_posix(), "public fixture executable")
    digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    checksum = Path(str(archive) + ".sha256")
    checksum.write_text(f"{digest}  {archive.name}\n")
    inventory_checksum = hashlib.sha256(buildinfo).hexdigest() + "  BUILDINFO.txt\n"
    candidate = build / "candidate.sha256"
    rejects(ci["archive_binary"], archive, build, root / "unbound-build")
    candidate.write_text(checksum.read_text() + inventory_checksum)
    work = root / "extracted"
    work.mkdir()
    binary, metadata = ci["archive_binary"](archive, build, work)
    assert binary == work / entry and binary.is_file()
    assert metadata["name"] == archive.name and metadata["sha256"] == digest
    assert metadata["buildinfo"] == buildinfo.decode("utf-8")
    assert metadata["started_at"] and metadata["platform"]
    runtime = ci["archive_runtime"](env, binary)
    key = "PATH" if os.name == "nt" else "LD_LIBRARY_PATH"
    directory = binary.parent if os.name == "nt" else work / "fixture/lib"
    assert runtime == {key: str(directory) + os.pathsep + env[key]}
    assert ci["archive_runtime"]({}, binary) == {key: str(directory)}
    linux_archive = root / "fixture.tar.gz"
    with tarfile.open(linux_archive, "w:gz") as package:
        package.add(work / "fixture", arcname="fixture")
    linux_digest = hashlib.sha256(linux_archive.read_bytes()).hexdigest()
    linux_checksum = Path(str(linux_archive) + ".sha256")
    linux_checksum.write_text(f"{linux_digest}  {linux_archive.name}\n")
    candidate.write_text(linux_checksum.read_text() + inventory_checksum)
    linux_binary, linux_metadata = ci["archive_binary"](linux_archive, build, root / "linux")
    assert linux_binary == root / "linux" / entry
    assert linux_metadata["sha256"] == linux_digest
    candidate.write_text(checksum.read_text() + inventory_checksum)
    rejects(ci["archive_binary"], linux_archive, build, root / "different-candidate")
    _, matched = ci["archive_binary"](archive, build, root / "same-candidate")
    assert matched["sha256"] == digest
    checksum.write_text(f"{'0' * 64}  {archive.name}\n")
    rejects(ci["archive_binary"], archive, build, root / "bad-checksum")
    assert not (root / "bad-checksum").exists()
    checksum.write_text(f"{digest}  {archive.name}\n")
    (build / "BUILDINFO.txt").write_bytes(buildinfo.replace(b"\r\n", b"\n"))
    rejects(ci["archive_binary"], archive, build, root / "changed-inventory-newlines")
    (build / "BUILDINFO.txt").write_text("Source: different fixture\n")
    rejects(ci["archive_binary"], archive, build, root / "bad-build")
    result = subprocess.run([sys.executable, str(Path(__file__).with_name("gpu-ci.py")), str(build),
                             "--backend", "cuda", "--logs", str(root / "mismatch-logs"),
                             "--archive", str(archive)], capture_output=True, text=True)
    assert result.returncode != 0 and "BUILDINFO.txt does not match" in result.stderr
    assert "Waiting for exclusive GPU test access" not in result.stdout
    assert not (root / "mismatch-logs/inventory.log").exists()
    summary = json.loads((root / "mismatch-logs/summary.json").read_text())
    assert summary["status"] == "failed" and summary["stage"] == "archive"
    assert summary["archive"]["name"] == archive.name
    assert summary["failure"]["type"] == "ValueError" and summary["finished_at"]
    result = subprocess.run([sys.executable, str(Path(__file__).with_name("gpu-ci.py")), str(build),
                             "--backend", "cuda", "--logs", str(root / "logs"),
                             "--binary", str(binary), "--archive", str(archive)],
                            capture_output=True, text=True)
    assert result.returncode == 2 and "not allowed with argument" in result.stderr

# A registered compatibility test needs its unregistered sibling in the archive.
with tempfile.TemporaryDirectory(prefix="xchplot2-qualification-tools-") as directory:
    root = Path(directory).resolve()
    build = root / "build"
    parity = build / "tools/parity"
    sanity = build / "tools/sanity"
    parity.mkdir(parents=True)
    sanity.mkdir(parents=True)
    test, helper, stale = (ci["executable"](parity / name)
                           for name in ("compatibility_test", "compatibility_fixture", "stale_test"))
    for path in (test, helper, stale):
        path.touch()
        path.chmod(0o755)
    for name in ("gpu_ci_info", "hellosycl"):
        ci["executable"](sanity / name).touch()
    for name in ("BUILDINFO.txt", "candidate.sha256"):
        (build / name).touch()
    (parity / "parity-tools.txt").write_text(f"{test.name}\n{helper.name}\n")
    (build / "CTestTestfile.cmake").write_text(
        f'add_test(compatibility_test "{test.as_posix()}")\n'
        f'set_tests_properties(compatibility_test PROPERTIES TIMEOUT "30" '
        f'_CMAKE_TEST_BUILD_DEPENDS "{test.as_posix()}" LABELS "portable")\n')
    script = Path(__file__).resolve().parents[2] / "ci/release/qualification-tools.py"
    archive = root / "qualification.tar.gz"
    subprocess.run([sys.executable, script, build, archive], check=True)
    with tarfile.open(archive) as package:
        assert {name for name in package.getnames() if name.startswith("tools/parity/")} == {
            test.relative_to(build).as_posix(), helper.relative_to(build).as_posix(), "tools/parity/parity-tools.txt"}
        index = package.extractfile("CTestTestfile.cmake").read().decode("utf-8")
        assert test.name in index and build.as_posix() not in index
        assert "_CMAKE_TEST_BUILD_DEPENDS" not in index and 'TIMEOUT "30" LABELS "portable"' in index
    helper.unlink()
    archive.unlink()
    result = subprocess.run([sys.executable, script, build, archive], capture_output=True, text=True)
    assert result.returncode != 0 and f"missing or not runnable: {helper.name}" in result.stderr
    assert not archive.exists()

# Use a real CTest preset and child process, including paths with spaces and
# literal CMake preset macros. The second registered test must be filtered.
with tempfile.TemporaryDirectory(prefix="xchplot2 runtime ") as directory:
    root = Path(directory)
    build = root / "build ${sourceDir}"
    build.mkdir()
    host_env = ci["test_environment"](os.environ, "opencl")
    binary = ci["executable"](root / "package $env{PATH}/bin/xchplot2")
    binary.parent.mkdir(parents=True)
    binary.touch()
    # The boundary command resolves the executable before locating its DLLs.
    # A temporary directory can have a short name or point through a junction.
    runtime = ci["archive_runtime"](host_env, binary.resolve())
    key, value = next(iter(runtime.items()))
    child = root / "check environment.py"
    child.write_text("import os, sys\n"
                     f"assert os.environ[{key!r}] == {value!r}\n"
                     "assert os.environ['ACPP_VISIBILITY_MASK'] == 'ocl' and len(sys.argv) == 1\n", encoding="utf-8")
    test = f"[==[{Path(sys.executable).as_posix()}]==] [==[{child.as_posix()}]==]"
    (build / "CTestTestfile.cmake").write_text(f'add_test(portable {test})\nadd_test(cuda {test} cuda)\n'
                                               'set_tests_properties(cuda PROPERTIES LABELS cuda-required)\n', encoding="utf-8")

    def run_ctest(label, command, env, cwd):
        assert label == "ctest" and env == host_env
        subprocess.run(command, env=env, cwd=cwd, check=True)

    ci["run_ctest"](run_ctest, build, root, root, "opencl", host_env, runtime)
    assert (root / "ctest.xml").is_file() and not (build / "CMakePresets.json").exists()

    boundary = Path(__file__).with_name("vram-tiers.py")
    required_mib = runpy.run_path(str(boundary))["required_mib"]
    assert required_mib("tier needs 1091567617 bytes including margin, only 1 bytes available", "tiny") == 1042
    assert required_mib("tiny: needs 144703488 bytes of VRAM", "tiny") == 138
    assert required_mib("tier needs 100 bytes of host RAM", "tiny") is None
    for options in ([], ["--archive-runtime"], ["--archive-runtime", "--implementation", "cuda"]):
        def run_boundary(command, *, stdout, stderr, env):
            assert command[0].samefile(binary) and command[1] == "bench"
            assert command[command.index("--config") + 1] == os.devnull
            assert env.get(key) == (value if options else os.environ.get(key)) and os.environ.get(key) != value
            margin = 256 if "cuda" in options else 128
            assert command[command.index("--vram-margin") + 1] == f"{margin}M"
            reject = command[command.index("--max-vram") + 1] == f"{margin + 9}M"
            floor = b"tiny: needs 278921216 bytes of VRAM\n" if "cuda" in options else b"including the VRAM buffer\n"
            stdout.write(floor if reject else b"[batch:gpu0] vram: peak 100 MiB\n")
            return subprocess.CompletedProcess(command, int(reject))
        with patch.object(sys, "argv", [str(boundary), str(binary), "0", "--logs", str(root), *options, "tiny:10"]), \
             patch.object(subprocess, "run", run_boundary):
            runpy.run_path(str(boundary), run_name="__main__")
    assert (root / "tiny-rejection.log").is_file()

if os.name == "nt":
    print("Windows qualification lock, archive, runtime paths and VRAM boundary checks passed")
    sys.exit(0)  # The failure-injection executables below use POSIX shebangs.

import fcntl

with tempfile.TemporaryDirectory() as directory:
    path = Path(directory) / "qualification.lock"
    mask = os.umask(0o077)
    try:
        with ci["gpu_lock"](path), path.open("rb") as second:
            assert path.stat().st_mode & 0o777 == 0o444
            try:
                fcntl.flock(second, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                pass
            else:
                raise AssertionError("concurrent GPU qualification acquired the lock")
    finally:
        os.umask(mask)
    with path.open("rb") as second:
        fcntl.flock(second, fcntl.LOCK_EX | fcntl.LOCK_NB)

# Exercise real qualification failure paths without GPU execution.
with tempfile.TemporaryDirectory(prefix="xchplot2-result-check-") as directory:
    root = Path(directory)
    build = root / "build"
    (build / "tools/sanity").mkdir(parents=True)
    commands = root / "commands"
    commands.mkdir()
    inventory = build / "tools/sanity/gpu_ci_info"
    inventory.write_text('''#!/usr/bin/env python3
import os, sys
assert "POS2GPU_ASSERT_VRAM" not in os.environ
if sys.argv[2:] == ["--group-pool-k18"]:
    host = {"group-low-host": 1024**3, "shared-low-host": 2 * 1024**3}.get(os.environ["CI_FAIL"], 3 * 1024**3)
    print(f"pool_bytes=16777217 free_bytes=4294967296 host_available_bytes={host}")
    sys.exit(0)
print(os.environ["CI_INVENTORY"], end="")
sys.exit(7 if os.environ["CI_FAIL"] == "inventory" else 0)
''')
    binary = commands / "xchplot2"
    binary.write_text('''#!/usr/bin/env python3
import json, os, sys
from pathlib import Path
kind = sys.argv[1]
failure = os.environ["CI_FAIL"]
runtime = str(Path(os.environ["CI_CALLS"]).resolve().parent / "lib")
assert os.environ["LD_LIBRARY_PATH"].split(os.pathsep)[0] == runtime
with open(os.environ["CI_CALLS"], "a") as log:
    log.write(json.dumps(sys.argv[1:]) + "\\n")
host_cap_case = (kind == "batch" and "--max-host-ram" in sys.argv
                 and sys.argv[sys.argv.index("--max-host-ram") + 1] == "1M")
if failure == kind and not host_cap_case:
    sys.exit(17)
if kind == "bench" and failure in ("boundary-runtime", "daily", "daily-second-proof"):
    reject = sys.argv[sys.argv.index("-n") + 1] == "1"
    print("including the VRAM buffer" if reject else "[batch:gpu0] vram: peak 100 MiB")
    sys.exit(int(reject))
if kind == "test":
    params = [*sys.argv[2:7], sys.argv[sys.argv.index("-m") + 1]]
    assert "--testnet" not in sys.argv and "-T" not in sys.argv
    (Path(sys.argv[sys.argv.index("-o") + 1]) / sys.argv[sys.argv.index("-N") + 1]).write_bytes(json.dumps(params).encode())
if kind == "batch":
    # Simulate an external memory spike; correctness must still check the plot.
    if (failure not in ("daily", "daily-second-proof") and "--check-vram" in sys.argv
            and sys.argv[sys.argv.index("--check-vram") + 1] == "on"):
        sys.exit(19)
    rows = [line.split() for line in Path(sys.argv[2]).read_text().splitlines()]
    if len(rows) > 1:
        expected = [("28", "2"), ("28", "3")] if rows[0][0] == "28" else [("18", "2"), ("18", "3"), ("20", "3")]
        assert [(row[0], row[1]) for row in rows] == expected
        for k, strength, index, collection, form, group_id, memo, directory, name, count in rows:
            assert form == "gplot-v2-grouped" and directory == "." and count == "1"
            Path(name).write_bytes(json.dumps([k, group_id, strength, index, collection, memo]).encode())
        sys.exit(0)
    row, = rows
    if sys.argv[sys.argv.index("--devices") + 1] == "cpu" and row[4] in ("raw-v2", "gplot-v2"):
        k, strength, index, collection, form, group, memo, directory, name = row
        assert directory == "." and "--max-host-ram" in sys.argv and "--cpu-workers" in sys.argv
        Path(name).write_bytes(json.dumps([k, group, strength, index, collection, memo]).encode())
        sys.exit(0)
    if row[4] == "gplot-v2-grouped":
        assert row[0] == "18" and row[9] == "2" and sys.argv[sys.argv.index("--max-host-ram") + 1] == "2G"
        if "--tier" in sys.argv and sys.argv[sys.argv.index("--tier") + 1] == "compact":
            assert sys.argv[sys.argv.index("--generation-overlap") + 1] == "on"
            Path(row[8]).write_bytes(b"mismatch" if failure == "group-compact-parity" else b"group")
            sys.exit(0)
        Path(row[8]).write_bytes(b"group")
        if "--generation-overlap" in sys.argv:
            assert sys.argv[sys.argv.index("--max-vram") + 1] == "145M"
            auto = sys.argv[sys.argv.index("--generation-overlap") + 1] == "auto"
            if auto and failure == "group-pin-refused":
                print("[grow-gpu-timing] event=host-output-allocation member=0 end_ns=1 status=failed")
            events = (("generation-borrowed", "output-borrowed") if auto and failure in ("group-compact-parity", "correctness", "shared-correctness")
                      else ("generation-packed",))
            if failure == "group-unpacked":
                events = ("generation-tiled",)
            for member in (1, 2):
                for event in events:
                    print(f"[grow-gpu-timing] event={event} member={member} end_ns=1 status=complete")
        sys.exit(0)
    if failure == "correctness":
        assert int(sys.argv[sys.argv.index("--max-vram") + 1].removesuffix("M")) > 0
    if host_cap_case:
        assert sys.argv[sys.argv.index("--tier") + 1] == "tiny"
        budget = 2 if failure == "wrong-host-budget" else 1
        print(f"tier tiny at k={row[0]} needs at least 16777216 bytes (16.00 MiB) of host RAM")
        print(f"The host RAM budget for this worker is {budget << 20} bytes ({budget}.00 MiB)")
        sys.exit(2)
    if "--temp-dir" in sys.argv and Path(sys.argv[sys.argv.index("--temp-dir") + 1]).is_file():
        if sys.argv[sys.argv.index("--max-host-ram") + 1] == "min":
            attempted = Path(sys.argv[sys.argv.index("--temp-dir") + 1]) / "xchplot2-spill-XXXXXX"
            print("unrelated failure" if failure == "spill-rejection" else f"tiny: TempFile: mkstemp({attempted}) failed")
            if failure == "spill-output":
                Path(row[8]).write_bytes(b"unexpected plot")
            sys.exit(1)
    if row[8] == "tiny-replay.gplot":
        assert "--tier" not in sys.argv and "--no-auto-spill" in sys.argv
        assert sys.argv[sys.argv.index("--max-host-ram") + 1] == "2G"
        assert sys.argv[sys.argv.index("--max-vram") + 1] == "2048M"
        print("streaming tier: tiny (" if failure == "replay-bypassed" else "k28 Tiny replay: 4 passes, no spill")
    else:
        tier = sys.argv[sys.argv.index("--tier") + 1]
        print(f"streaming tier: {tier} (")
        if (failure == "correctness" and row[0] == "28" and "--max-host-ram" in sys.argv
                and sys.argv[sys.argv.index("--max-host-ram") + 1] == "min"):
            assert "--no-auto-spill" in sys.argv and "--temp-dir" not in sys.argv
            print("sharing a metadata buffer with the output writer")
        else:
            print("-> disk")
    k, strength, index, meta, format, group_id, memo, directory, name = Path(sys.argv[2]).read_text().split()
    assert format in ("gplot-v2", "raw-v2") and directory == "."
    params = [k, group_id, strength, index, meta, memo]
    corrupt = failure == "parity" or (failure == "vector-parity" and name.startswith("index-collection-max-"))
    Path(name).write_bytes(b"different" if corrupt else json.dumps(params).encode())
if kind == "verify":
    assert "--full" in sys.argv and "--verbose" in sys.argv and sys.argv[sys.argv.index("--trials") + 1] == "100"
    device = sys.argv[sys.argv.index("--devices") + 1]
    assert device in ("cpu", "gpu0")
    if Path(sys.argv[2]).read_bytes()[5:6] == bytes([0xfe]) and (failure, device) != ("accepted-damage", "gpu0"):
        print("[verify] FAILED: Quality chain has no valid full proof")
        sys.exit(2)
    actual_device = "cpu" if failure == "wrong-solver" else device
    print(f"[verify] full proof candidate search: {actual_device}")
    missing_mixed_proof = (failure, Path(sys.argv[2]).name) in (
        ("mixed-second-proof", "mixed-k18-s3.gplot"), ("daily-second-proof", "mixed-k28-s3.gplot"))
    count = 0 if failure == "zero-proofs" or missing_mixed_proof else 2
    if failure != "missing-proofs":
        print(f"[verify] {count} full proofs validated")
''')
    ctest = commands / "ctest"
    ctest.write_text('''#!/usr/bin/env python3
import os, sys
from pathlib import Path
runtime = str(Path(os.environ["CI_CALLS"]).resolve().parent / "lib")
assert runtime not in os.environ.get("LD_LIBRARY_PATH", "").split(os.pathsep)
if os.environ["ACPP_VISIBILITY_MASK"] == "ocl":
    assert sys.argv[sys.argv.index("-LE") + 1] == "^cuda-required$"
else:
    assert "-LE" not in sys.argv
sys.exit(1 if os.environ["CI_FAIL"] == "ctest" else 0)
''')
    smi = commands / "nvidia-smi"
    smi.write_text('#!/bin/sh\nprintf "<process_info><pid>123</pid><used_memory>3062 MiB</used_memory></process_info>\\n"\n')
    for executable in (inventory, binary, ctest, smi):
        executable.chmod(0o755)
    setup_logs = root / "setup"
    result = subprocess.run([sys.executable, str(Path(__file__).with_name("gpu-ci.py")), str(build),
                             "--backend", "cuda", "--logs", str(setup_logs),
                             "--scratch", str(root / "missing")],
        env=dict(os.environ, PATH=str(commands) + os.pathsep + os.environ["PATH"]),
        capture_output=True, text=True)
    summary = json.loads((setup_logs / "summary.json").read_text())
    assert result.returncode != 0 and summary["status"] == "failed" and summary["stage"] == "setup"
    assert summary["failure"] == dict(type="ValueError", message="--scratch must be an existing directory on real disk")
    assert summary["started_at"] and summary["finished_at"] and not (setup_logs / "inventory.log").exists()
    # The fake plotter writes its JSON arguments instead of plot data.
    # Pin these synthetic results too, and exercise real rejection once.
    driver = Path(__file__).resolve().with_name("gpu-ci.py")
    fake_driver = root / "fixture-ci.py"
    fake_driver.write_text(f"""
import hashlib, json, runpy, sys
sys.path.insert(0, {str(driver.parent)!r})
import release
for k in release.PLOT_BASELINES:
    args = [str(k), 'ab' * 32, '2', '0', '0', '00' * 112]
    release.PLOT_BASELINES[k] = hashlib.sha256(json.dumps(args).encode()).hexdigest()
runpy.run_path({str(driver)!r}, run_name="__main__")
""")
    cases = (("reference-drift", "cpu-reference-hash", "RuntimeError", None),
             ("inventory", "inventory", "CalledProcessError", 7),
             ("invalid", "inventory-validation", "ValueError", None),
             ("capacity", "capacity-validation", "ValueError", None),
             ("boundary-runtime", "tiny", "CalledProcessError", 19),
             ("shared-vram", "capacity-validation", "ValueError", None),
             ("shared-physical", "capacity-validation", "ValueError", None),
             ("unknown-vram", "capacity-validation", "ValueError", None),
             ("unknown-quick", "complete", None, None),
             ("devices", "devices", "CalledProcessError", 17),
             ("ctest", "ctest", "CalledProcessError", 1),
             ("test", "cpu-reference", "CalledProcessError", 17),
             ("batch", "tiny", "CalledProcessError", 17),
             ("parity", "tiny-parity", "RuntimeError", None),
             ("replay-bypassed", "tiny-replay-parity", "RuntimeError", None),
             ("verify", "tiny-proofs", "CalledProcessError", 17),
             ("zero-proofs", "tiny-proofs-proof-count", "RuntimeError", None),
             ("missing-proofs", "tiny-proofs-proof-count", "RuntimeError", None),
             ("wrong-solver", "tiny-proofs-proof-count", "RuntimeError", None),
             ("accepted-damage", "index-collection-max-damaged-gpu0", "RuntimeError", None),
             ("mixed-second-proof", "group-mixed-k18-s3-proofs-proof-count", "RuntimeError", None),
             ("daily-second-proof", "group-mixed-k28-s3-proofs-proof-count", "RuntimeError", None),
             ("daily", "complete", None, None),
             ("vector-parity", "index-collection-max-tiny-parity", "RuntimeError", None),
             ("wrong-host-budget", "tiny-host-budget", "RuntimeError", None),
             ("spill-rejection", "index-collection-max-tiny-unusable-spill", "RuntimeError", None),
             ("spill-output", "index-collection-max-tiny-unusable-spill", "RuntimeError", None),
             ("none", "complete", None, None),
             ("opencl", "complete", None, None),
             ("shared-quick", "complete", None, None),
             ("correctness", "complete", None, None),
             ("group-unpacked", "group-off", "RuntimeError", None),
             ("group-always-packed", "group-auto", "RuntimeError", None),
             ("group-pin-refused", "complete", None, None),
             ("group-compact-parity", "group-compact", "RuntimeError", None),
             ("group-low-host", "complete", None, None),
             ("group-low-budget", "complete", None, None),
             ("shared-low-host", "complete", None, None),
             ("shared-correctness", "complete", None, None))
    for failure, stage, error_type, exit_code in cases:
        logs = root / failure
        backend = "opencl" if failure == "opencl" else "cuda"
        fixture = text.replace("backend=cuda", "backend=hip" if failure == "invalid" else f"backend={backend}")
        if failure == "correctness":
            fixture += "".join(f"packed_{tier}=1\n" for tier in ci["TIERS"])
        if failure == "capacity":
            fixture = fixture.replace(f"free_bytes={7900 * MIB}", f"free_bytes={500 * MIB}")
        if failure.startswith("shared-"):
            fixture = fixture.replace("memory_kind=dedicated", "memory_kind=shared")
        if failure.startswith("unknown-"):
            fixture = fixture.replace("memory_kind=dedicated", "memory_kind=unknown")
        suite = ("physical" if failure == "shared-physical" else
                 "vram" if failure in ("capacity", "shared-vram", "unknown-vram", "boundary-runtime", "daily", "daily-second-proof") else
                 "correctness" if failure in ("correctness", "shared-correctness", "shared-low-host", "replay-bypassed")
                 or failure.startswith("group-") else "quick")
        physical_args = ["--physical-vram-mib", "8192"] if suite == "physical" else []
        host_args = ["--max-host-ram-gib", "1"] if failure == "group-low-budget" else []
        result = subprocess.run([sys.executable, str(driver if failure == "reference-drift" else fake_driver), str(build),
                                 "--backend", backend, "--suite", suite,
                                 "--binary", str(binary), "--logs", str(logs), "--scratch", str(root), *physical_args, *host_args],
            env=dict(os.environ, PATH=str(commands) + os.pathsep + os.environ["PATH"],
                     CI_FAIL=failure, CI_INVENTORY=fixture, CI_CALLS=str(root / f"{failure}-calls.jsonl")),
            capture_output=True, text=True)
        summary = json.loads((logs / "summary.json").read_text())
        assert summary["stage"] == stage, result.stdout + result.stderr
        assert summary["status"] == ("failed" if error_type else "passed")
        assert summary["memory_assertion"] == (suite in ("vram", "physical"))
        if failure.startswith("shared-"):
            assert summary["inventory"]["memory_kind"] == "shared"
            assert "cannot measure dedicated GPU allocation peaks" in summary["memory_measurement"]
        if failure.startswith("unknown-"):
            assert summary["inventory"]["memory_kind"] == "unknown"
            assert "could not be verified" in summary["memory_measurement"]
        assert summary["started_at"] and summary["finished_at"]
        assert (result.returncode != 0) == bool(error_type)
        if failure == "reference-drift":
            assert "pinned PoS2 1.0" in summary["failure"]["message"]
        if failure in ("test", "reference-drift"):
            assert "Waiting for exclusive GPU test access" not in result.stdout
            assert not (logs / "inventory.log").exists()
        elif backend == "cuda":
            assert "3062 MiB" in (logs / "nvidia-smi-start.log").read_text()
        else:
            assert not (logs / "nvidia-smi-start.log").exists()
        if error_type:
            assert summary["failure"]["type"] == error_type and summary["failure"]["message"]
            assert "3062 MiB" in (logs / "nvidia-smi-failure.log").read_text()
        if exit_code is not None:
            assert summary["failure"]["exit_code"] == exit_code
            assert summary["failure"]["command"] and (logs / summary["log"]).is_file()
        if failure == "inventory":
            assert (logs / "inventory.txt").read_text().strip() == fixture.strip()
        if failure == "vector-parity":
            assert summary["failure"]["vector"] == "index-collection-max"
            assert [v["status"] for v in summary["vectors"]] == ["passed", "failed", "pending", "pending"]
        if not error_type:
            before, _, after = result.stdout.partition("Waiting for exclusive GPU test access")
            assert "Running strength9-cpu-reference" in before and "Running devices" in after
            assert "Running cpu-reference" in (before if suite == "quick" else after)
            assert "vector" not in summary and len(summary["vectors"]) == len(vectors)
            assert summary["vectors"][0]["k"] == (18 if suite == "quick" else 28)
            assert summary["reference_sha256"] == summary["vectors"][0]["reference_sha256"]
            calls = [json.loads(line) for line in (root / f"{failure}-calls.jsonl").read_text().splitlines()]
            samples = [json.loads(row) for row in (logs / "resources.jsonl").read_text().splitlines()]
            assert any(sample["stage"] == "tiny" and sample["scratch_free_bytes"] > 0 for sample in samples)
            if failure == "group-low-budget":
                assert any(sample["stage"] == "cpu-reference" and sample["max_host_ram"] == "1G" for sample in samples)
                budgets = [call[call.index("--max-host-ram") + 1] for call in calls if call[0] == "batch"]
                assert set(budgets) == {"1G", "min", "1M"}
            mixed_shapes = [(18, 2), (18, 3), (20, 3)] if suite == "quick" else [(28, 2), (28, 3)]
            standalone = [call for call in calls if call[0] == "test" and "--gpu-all" in call]
            assert len(standalone) == int(suite == "correctness")
            if standalone:
                assert standalone[0][1] == "22" and standalone[0][standalone[0].index("--max-vram") + 1] == "190M"
                assert standalone[0][standalone[0].index("-m") + 1] == ""
                assert summary["standalone_full_proofs_validated"] == 2
            references = sum(call[0] == "test" or (call[0] == "batch" and "--cpu-workers" in call) for call in calls)
            assert references == len(vectors) + len(mixed_shapes) - 1 + 2 * len(standalone)
            group_ran = failure in ("correctness", "shared-correctness", "group-pin-refused")
            tier_runs = 9 * len(vectors)  # Five tiers, four with a minimum-RAM case.
            replay = suite == "correctness" and not failure.startswith("shared-") and not host_args
            tier_runs += int(replay)
            device_batches = sum(call[0] == "batch" and "--cpu-workers" not in call for call in calls)
            host_cap_checks = int(suite in ("quick", "correctness"))
            assert sum(sample["stage"] == "tiny-host-budget" for sample in samples) == host_cap_checks
            assert device_batches == tier_runs + 2 + host_cap_checks + (4 if group_ran else 0)
            proof_runs = [call for call in calls if call[0] == "verify"]
            controls = [call for call in proof_runs if Path(call[1]).name == "reference.plot2"]
            assert [call[call.index("--devices") + 1] for call in controls] == ["cpu", "cpu", "gpu0"]
            assert len(proof_runs) == tier_runs + len(mixed_shapes) + int(group_ran) + len(standalone) + len(controls)
            assert summary["vectors"][1]["cpu_full_proofs_validated"] == 2
            assert summary["mixed_groups"]["rows"] == [dict(k=k, strength=s, full_proofs_validated=2)
                                                       for k, s in mixed_shapes]
            if suite == "correctness":
                group = summary["group_handoff"]
                assert group["status"] == ("passed" if failure in ("correctness", "shared-correctness") else "skipped")
                if group_ran:
                    assert group["cap_mib"] == 145 and group["full_proofs_validated"] == 2
            else:
                assert "group_handoff" not in summary
            for vector in summary["vectors"]:
                prefix = "" if vector["name"] == "baseline" else vector["name"] + "-"
                extra = "-shared" if failure == "correctness" and vector["k"] == 28 else "-disk"
                labels = {prefix + tier + suffix for tier in ci["TIERS"]
                          for suffix in (("", extra) if tier in info["spill_tiers"] else ("",))}
                if replay and vector["name"] == "baseline":
                    labels.add("tiny-replay")
                assert vector["status"] == "passed" and set(vector["full_proofs_validated"]) == labels
                assert set(vector["full_proofs_validated"].values()) == {2}
                params = [str(vector["k"]), vector["group_id"], str(vector["strength"]),
                          str(vector["plot_index"]), str(vector["collection"]), vector["memo"]]
                assert vector["reference_sha256"] == hashlib.sha256(json.dumps(params).encode()).hexdigest()
            traced = [call for call in calls if call[0] == "batch" and "--gpu-trace" in call and
                      call[call.index("--gpu-trace") + 1] == "on" and "--tier" in call]
            assert len(traced) == 1 and traced[0][traced[0].index("--tier") + 1] == "tiny"

# Exercise the actual boundary script: missing/oversized driver measurements
# must fail even if the plot command itself succeeds.
with tempfile.TemporaryDirectory(prefix="xchplot2-ci-check-") as directory:
    root = Path(directory)
    fake = root / "xchplot2"
    fake.write_text('''#!/usr/bin/env python3
import os, sys
assert sys.argv[1] == "bench" and sys.argv[sys.argv.index("--devices") + 1] == "0"
assert sys.argv[sys.argv.index("--max-host-ram") + 1] == "2G"
if int(sys.argv[sys.argv.index("--max-vram") + 1].removesuffix("M")) < 138:
    print("tier does not fit, including the VRAM buffer")
    sys.exit(1)
assert sys.argv[sys.argv.index("--check-vram") + 1] == "on"
assert sys.argv[sys.argv.index("-n") + 1] == "3"
peak = os.environ["CI_FAKE_PEAK"]
if peak != "missing":
    print(f"[batch:gpu0] vram: peak {peak} MiB of 2000 free")
''')
    fake.chmod(0o755)
    for peak, success in (("100", True), ("139", False), ("missing", False)):
        result = subprocess.run([str(Path(__file__).with_name("vram-tiers.sh")), str(fake), "0",
                                 "--logs", root / peak, "--max-host-ram", "2G", "--margin-mib", "128", "tiny:10"],
            env=dict(os.environ, CI_FAKE_PEAK=peak), capture_output=True, text=True)
        assert (result.returncode == 0) == success, result.stdout + result.stderr
        assert (root / peak / "tiny-boundary.log").exists()
    assert (root / "100/tiny-rejection.log").exists()
print("GPU CI archive, backend, capacity, rounding, environment, and driver-peak checks passed")
