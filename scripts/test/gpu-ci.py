#!/usr/bin/env python3
"""GPU correctness, production VRAM boundaries, and physical small-card checks."""

import argparse
from contextlib import contextmanager, ExitStack
from datetime import datetime, timezone
import filecmp
import hashlib
import json
import os
import platform
from pathlib import Path
import re
import shutil
import stat
import subprocess
import sys
import tempfile

from release import archive_runtime, check_plot_baseline, extract_archive, file_sha256

MIB = 1 << 20
TIERS = ("tiny", "pinned", "minimal", "compact", "plain")
MASKS = {"cuda": "cuda", "hip": "hip", "level_zero": "ze", "opencl": "ocl"}



@contextmanager
def gpu_lock(path=Path("/tmp/xchplot2-gpu-qualification.lock")):
    if os.name != "nt":
        import fcntl
        flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
        try:
            descriptor = os.open(path, flags)
        except FileNotFoundError:
            # Publish the read-only inode after setting its mode. A restrictive
            # umask or concurrent first use cannot leave another UID locked out.
            with tempfile.NamedTemporaryFile(dir=path.parent) as staged:
                os.fchmod(staged.fileno(), 0o444)
                try:
                    os.link(staged.name, path)
                except FileExistsError:
                    pass
                descriptor = os.open(path, flags)
        try:
            if not stat.S_ISREG(os.fstat(descriptor).st_mode):
                raise ValueError(f"GPU qualification lock must be a regular file: {path}")
            fcntl.flock(descriptor, fcntl.LOCK_EX)
            yield
        finally:
            os.close(descriptor)
        return

    # The global named mutex also covers runners in separate Windows login sessions.
    import ctypes
    from ctypes import wintypes
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.CreateMutexW.argtypes = (ctypes.c_void_p, wintypes.BOOL, wintypes.LPCWSTR)
    kernel.CreateMutexW.restype = wintypes.HANDLE
    kernel.WaitForSingleObject.argtypes = (wintypes.HANDLE, wintypes.DWORD)
    kernel.WaitForSingleObject.restype = wintypes.DWORD
    kernel.ReleaseMutex.argtypes = kernel.CloseHandle.argtypes = (wintypes.HANDLE,)
    mutex = kernel.CreateMutexW(None, False, r"Global\xchplot2-gpu-ci")
    if not mutex:
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        while True:
            status = kernel.WaitForSingleObject(mutex, 1000)
            if status in (0, 0x80):  # acquired, including after a previous owner exited
                break
            if status != 0x102:  # timeout
                raise ctypes.WinError(ctypes.get_last_error())
        try:
            yield
        finally:
            kernel.ReleaseMutex(mutex)
    finally:
        kernel.CloseHandle(mutex)


def executable(path):
    return path.with_suffix(".exe") if os.name == "nt" else path


def plot_vectors(k, *, release_archive=False):
    # Official single-member groups plus raw members at index/collection boundaries.
    baseline = dict(name="baseline", k=k, strength=2, plot_index=0, collection=0,
                    raw=False, group_id="ab" * 32, memo="00" * 112)
    vectors = [baseline, dict(name="index-collection-max", k=18, strength=3, plot_index=65535,
                              collection=255, raw=True, group_id="ff" * 32, memo=bytes(range(255)).hex()),
               dict(name="strength4", k=18, strength=4, plot_index=1, collection=1,
                    raw=True, group_id=bytes(range(32)).hex(), memo="00" * 112),
               dict(baseline, name="strength9", k=18, strength=9, raw=True)]
    if release_archive and k == 28:
        vectors.append(dict(baseline, name="k22", k=22))
    return vectors


def gpu_process_snapshot(logs, label, backend):
    # Optional evidence, not a memory attribution or a qualification gate.
    if backend == "cuda" and shutil.which("nvidia-smi"):
        try:
            with (logs / f"nvidia-smi-{label}.log").open("w") as log:
                subprocess.run(["nvidia-smi", "-q", "-x"], stdout=log,
                               stderr=subprocess.STDOUT, timeout=10, check=False)
        except (OSError, subprocess.TimeoutExpired) as error:
            print(f"GPU process snapshot unavailable: {error}", flush=True)


@contextmanager
def qualification_result(logs, summary):
    def save():
        (logs / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    save()
    try:
        yield
    except (Exception, KeyboardInterrupt, SystemExit) as error:
        summary["status"] = "failed"
        summary["failure"] = dict(type=type(error).__name__, message=str(error))
        if "vector" in summary:
            summary["failure"]["vector"] = summary["vector"]
            for vector in summary["vectors"]:
                if vector["name"] == summary["vector"]:
                    vector["status"] = "failed"
        if isinstance(error, subprocess.CalledProcessError):
            summary["failure"].update(command=error.cmd, exit_code=error.returncode)
        gpu_process_snapshot(logs, "failure", summary["backend"])
        raise
    finally:
        summary["finished_at"] = datetime.now(timezone.utc).isoformat()
        save()


def test_environment(source, backend):
    env = {key: value for key, value in source.items() if not key.startswith(("POS2GPU_", "XCHPLOT2_"))}
    env["ACPP_VISIBILITY_MASK"] = MASKS[backend]
    return env


def parse_inventory(text, backend, implementation=None):
    info = dict(line.split("=", 1) for line in text.splitlines())
    if info.pop("backend") != backend:
        raise ValueError("GPU backend does not match this CI lane")
    memory_kind = info.pop("memory_kind")
    if memory_kind not in ("shared", "dedicated", "unknown"):
        raise ValueError("Invalid GPU memory kind")
    spill_tiers = info.pop("spill_tiers").split(",")
    info = {k: int(v) for k, v in info.items()}
    required = {"total_bytes", "free_bytes", "margin_bytes", "tiny", "minimal", "compact", "plain"}
    packed = {f"packed_{tier}" for tier in TIERS if tier in info}
    if any(info.get(key, 1) != 1 for key in packed):
        raise ValueError("Invalid packed GPU layout")
    if not required <= info.keys() or info.keys() - required - {"pinned"} - packed:
        raise ValueError("Incomplete or unexpected GPU inventory")
    if "pinned" not in info:
        if implementation == "sycl" or backend != "cuda" or not set(spill_tiers) <= {"minimal", "compact"}:
            raise ValueError("Unexpected native CUDA tier inventory")
    elif implementation == "cuda":
        raise ValueError("Expected the native CUDA inventory, got SYCL")
    if any(v <= 0 for v in info.values()) or info["free_bytes"] > info["total_bytes"]:
        raise ValueError("Invalid GPU memory inventory")
    if info["margin_bytes"] % MIB:
        raise ValueError("VRAM margin must be a whole number of MiB")
    if not set(spill_tiers) <= info.keys() & (set(TIERS) - {"plain"}):
        raise ValueError("Invalid spill tier inventory")
    info["spill_tiers"] = spill_tiers
    info["memory_kind"] = memory_kind
    return info


def tier_caps(info, physical_mib=0, *, archive_correctness=False):
    if physical_mib:
        if info["memory_kind"] != "dedicated":
            raise ValueError("Physical VRAM lanes require dedicated device memory")
        if physical_mib not in (2048, 4096, 6144, 8192):
            raise ValueError("Physical lanes require a 2, 4, 6, or 8 GiB card")
        # Allow driver-reserved memory; a capped large card cannot pass this.
        if not physical_mib * MIB * 7 // 8 <= info["total_bytes"] <= (physical_mib + 64) * MIB:
            raise ValueError("Actual GPU capacity does not match the physical CI lane")
    caps = {tier: (info[tier] + MIB - 1) // MIB + info["margin_bytes"] // MIB
            for tier in TIERS if tier in info}
    if physical_mib or archive_correctness:
        caps = {tier: cap for tier, cap in caps.items() if cap * MIB <= info["total_bytes"]}
    if not caps or any(cap * MIB > info["free_bytes"] for cap in caps.values()):
        raise ValueError("Insufficient physical free VRAM for the requested k=28 tiers")
    return caps


def cpu_reference(binary, label, vector, reference, ram_flags, run):
    k, strength = vector["k"], vector["strength"]
    group, index, collection, memo = (vector[p] for p in ("group_id", "plot_index", "collection", "memo"))
    if k == 28 and ram_flags:
        # The public CPU worker admits its complete working set against the
        # same host budget as the GPU cases. The test generator is unbounded.
        manifest = reference.parent / "cpu-reference.tsv"
        form = "raw-v2" if vector["raw"] else "gplot-v2"
        manifest.write_text(f"{k} {strength} {index} {collection} {form} {group} {memo} . {reference.name}\n")
        run(label, [binary, "batch", manifest, "--devices", "cpu", "--cpu-workers", "1",
                    "--compute", "off", "--no-progress", "--config", os.devnull, *ram_flags], cwd=reference.parent)
        return
    run(label, [binary, "test", k, group, strength, index, collection, "-m", memo,
                "-o", reference.parent, "-N", reference.name, "--config", os.devnull]
        + (["--raw"] if vector["raw"] else []))


def mixed_group_tier(probe, args, info, logs, run):
    if not (sys.platform.startswith("linux") and args.backend == "hip" and args.archive and args.suite == "correctness"):
        return "auto"
    run("group-compact-k28", [probe, args.backend, "--group-compact-k28"])
    match = re.search(r"^compact_s2=(\d+) compact_s3=(\d+) host_bytes=(\d+) free_bytes=(\d+) host_available_bytes=(\d+)$",
                      (logs / "group-compact-k28.log").read_text(encoding="utf-8", errors="replace"), re.MULTILINE)
    if not match:
        raise ValueError("Missing grouped Compact memory inventory")
    s2, s3, host, free, available = map(int, match.groups())
    if min(s2, s3, host) <= 0:
        raise ValueError("Invalid grouped Compact memory inventory")
    device = max(s2, s3) + info["margin_bytes"]
    if args.max_host_ram_gib is not None and host > args.max_host_ram_gib * 1024 * MIB:
        return "auto"
    if info["memory_kind"] != "dedicated":
        host += device
    return "compact" if device <= free and host <= available else "auto"


def mixed_group_batch(binary, baseline, work, ram_flags, run, verify, tier="auto"):
    first = (baseline["k"], baseline["strength"], baseline["group_id"])
    rows = [first, (baseline["k"], 3, "cd" * 32)]
    if baseline["k"] == 18:
        rows.append((20, 3, "ef" * 32))
    manifest = work / "mixed-groups.tsv"
    manifest.write_text("".join(
        f"{k} {strength} 0 0 gplot-v2-grouped {group_id} {baseline['memo']} . mixed-k{k}-s{strength}.gplot 1\n"
        for k, strength, group_id in rows))
    run(f"group-mixed-k{baseline['k']}",
        [binary, "batch", manifest, "--compute", "off", "--devices", "gpu0",
         "--workers", "2", "--construction", "incremental", "--member-storage", "compact",
         "--no-progress", "--config", os.devnull, *ram_flags] + (["--tier", tier] if tier != "auto" else []), cwd=work)
    results = []
    for k, strength, group_id in rows:
        case = f"group-mixed-k{k}-s{strength}"
        plot = work / f"mixed-k{k}-s{strength}.gplot"
        if (k, strength, group_id) == first:
            matches = file_sha256(plot) == baseline["reference_sha256"]
        else:
            reference = work / "mixed-reference.gplot"
            cpu_reference(binary, case + "-reference", dict(baseline, k=k, group_id=group_id, strength=strength),
                          reference, ram_flags, run)
            matches = filecmp.cmp(reference, plot, shallow=False)
            reference.unlink()
        if not matches:
            raise RuntimeError(f"{case}: grouped output differs from its single-row CPU reference")
        results.append(dict(k=k, strength=strength, full_proofs_validated=verify(case + "-proofs", plot)))
        plot.unlink()
    return dict(tier=tier, rows=results)


def grouped_handoff(binary, probe, args, info, env, work, logs, run, verify):
    # The ordinary k=18 two-member RAM route fits in 2 GiB. Keep a smaller
    # operator limit and skip this optional route check on a constrained host.
    if args.max_host_ram_gib is not None and args.max_host_ram_gib < 2:
        return dict(status="skipped", reason="host RAM budget below 2 GiB")
    run("group-pool-k18", [probe, args.backend, "--group-pool-k18"])
    match = re.search(r"^pool_bytes=(\d+) free_bytes=(\d+) host_available_bytes=(\d+)$",
                      (logs / "group-pool-k18.log").read_text(encoding="utf-8", errors="replace"), re.MULTILINE)
    if not match:
        raise ValueError("Missing grouped pool memory inventory")
    pool, free, host = map(int, match.groups())
    cap = (pool + info["margin_bytes"] + MIB - 1) // MIB
    # Integrated devices draw their pool and the host working set from the
    # same physical memory. Keep both inside the observed host headroom.
    host_needed = 2 * 1024 * MIB + (cap * MIB if info["memory_kind"] != "dedicated" else 0)
    if cap * MIB > free or host < host_needed:
        return dict(status="skipped", reason="insufficient live memory for the two-member pool case")

    # Rounding the pool up to MiB leaves less room than the additional k=18
    # device output. A fresh RAM batch can use one full host output instead.
    manifest = work / "group-pool.tsv"

    def generate(label, strength, device, *options):
        plot = work / (label + ".gplot")
        manifest.write_text(f"18 {strength} 0 0 gplot-v2-grouped {'ab' * 32} {'00' * 112} . {plot.name} 2\n")
        run(label, [binary, "batch", manifest, "--devices", device,
                   "--compute", "off", "--batch-members", "2", "--construction", "incremental",
                   "--member-storage", "compact", "--workers", "2", "--max-host-ram", "2G",
                   "--destination-temp", "off", "--no-auto-spill", "--no-progress", "--config", os.devnull,
                   *options], env, cwd=work)
        return plot

    result = dict(status="passed", cap_mib=cap)
    reference = generate("group-cpu", 2, "cpu")
    for case in ("off", "auto"):
        label = "group-" + case
        plot = generate(label, 2, "gpu0", "--tier", "pool", "--generation-overlap", case,
                        "--max-vram", f"{cap}M", "--phase-timing", "on")
        if not filecmp.cmp(reference, plot, shallow=False):
            raise RuntimeError(f"{label}: grouped bytes differ from the CPU reference")
        trace = (logs / f"{label}.log").read_text(encoding="utf-8", errors="replace")
        events = re.findall(r"^\[grow-gpu-timing\] event=([\w-]+) member=(\d+) .*? status=(\w+)",
                            trace, re.MULTILINE)
        if case == "off" and any(event == "host-output-allocation" for event, _, _ in events):
            raise RuntimeError(f"{label}: overlap off attempted a host output slot")
        pin_failed = case == "auto" and ("host-output-allocation", "0", "failed") in events
        # Compact pool members use packed tiles when there is no borrowed host slot.
        expected = ("generation-packed",) if case == "off" or pin_failed else ("generation-borrowed", "output-borrowed")
        routes = [(event, member, status) for event, member, status in events
                  if event.startswith("generation-") or event == "output-borrowed"]
        if sorted(routes) != sorted((event, member, "complete") for event in expected for member in ("1", "2")):
            raise RuntimeError(f"{label}: expected {' and '.join(expected)} for both members")
        if case == "auto":
            if pin_failed:
                result.update(status="skipped", reason="host slot allocation refused")
            result["full_proofs_validated"] = verify("group-proofs", plot)
    # A streaming GPU returns tiles synchronously. It can hash the sealed
    # first member while generating the second without another device slot.
    plot = generate("group-compact", 2, "gpu0", "--tier", "compact", "--generation-overlap", "on")
    if not filecmp.cmp(reference, plot, shallow=False):
        raise RuntimeError("group-compact: grouped bytes differ from the CPU reference")
    if "pinned" not in info:
        # The first member exceeds its 60-row Tiny T2 staging estimate.
        # The producer must retain every match on the bounded retry.
        reference = generate("group-strength11-cpu", 11, "cpu")
        plot = generate("group-strength11-tiny", 11, "gpu0", "--tier", "tiny", "--generation-overlap", "off")
        if not filecmp.cmp(reference, plot, shallow=False):
            raise RuntimeError("group-strength11-tiny: grouped bytes differ from the CPU reference")
        result["strength11_tiny_full_proofs_validated"] = verify("group-strength11-tiny-proofs", plot)
    return result


def archive_binary(archive, build, work):
    package, digest = extract_archive(archive, work)
    candidate = build / "candidate.sha256"
    records = [line.split(maxsplit=1) for line in candidate.read_text().splitlines()] if candidate.is_file() else []
    if len(records) != 2 or records[0] != [digest, archive.name]:
        raise ValueError("Archive does not match the qualification build's candidate checksum")
    buildinfo = (build / "BUILDINFO.txt").read_bytes()
    if not buildinfo or records[1] != [hashlib.sha256(buildinfo).hexdigest(), "BUILDINFO.txt"]:
        raise ValueError("BUILDINFO.txt does not match the qualification build's inventory checksum")
    binary = executable(package / "bin/xchplot2")
    if not binary.is_file():
        raise ValueError(f"Archive has no {binary.name} executable for this platform")
    metadata = dict(name=archive.name, sha256=digest, buildinfo=buildinfo.decode("utf-8"),
                    started_at=datetime.now(timezone.utc).isoformat(), platform=platform.platform())
    return binary, metadata


def check_archive_version(version, buildinfo):
    rows = re.findall(r"^(xchplot2 \S+) \(([0-9a-f]{12,64})(-dirty)?\)\r?$", version, re.MULTILINE)
    source = re.search(r"^Source: ([0-9a-f]{40}|[0-9a-f]{64})(-dirty)?\r?$", buildinfo, re.MULTILINE)
    if len(rows) == 1 and source:
        release, revision, dirty = rows[0]
        if buildinfo.splitlines()[0] == release and source[1].startswith(revision) and (source[2] or "") == dirty:
            return
    raise ValueError(f"Packaged CLI version {version.strip()!r} does not match BUILDINFO.txt")


def record_resources(logs, label, command, scratch):
    # Keep physical admission evidence alongside the private qualification log.
    # A mount or memory probe failure must not mask the command's own result.
    args = [str(value) for value in command]
    record = dict(stage=label, time=datetime.now(timezone.utc).isoformat())
    for i, flag in enumerate(args[:-1]):
        if flag in ("--max-host-ram", "--max-vram", "--reserve-ram", "--temp-dir", "--drain-slots"):
            record[flag[2:].replace("-", "_")] = args[i + 1]
    try:
        record["scratch_free_bytes"] = shutil.disk_usage(scratch).free
    except OSError:
        pass
    if sys.platform.startswith("linux"):
        try:
            item = re.search(r"^MemAvailable:\s+(\d+) kB$", Path("/proc/meminfo").read_text(), re.MULTILINE)
            if item:
                record["host_available_bytes"] = int(item[1]) * 1024
        except OSError:
            pass
    with (logs / "resources.jsonl").open("a", encoding="utf-8") as out:
        out.write(json.dumps(record) + "\n")


def run_ctest(run, build, logs, scratch, backend, host_env, runtime):
    options = ["--output-on-failure", "--no-tests=error", "--parallel", "1", "--timeout", "900",
               "--output-junit", logs / "ctest.xml"]
    if backend != "cuda":
        options += ["-LE", "^cuda-required$"]
    if not runtime:
        run("ctest", ["ctest", "--test-dir", build, *options], host_env)
        return
    # CTest may link to a different OpenSSL than the archive. Start it with
    # the host loader path and apply the archive path when it launches tests.
    with tempfile.TemporaryDirectory(prefix=".gpu-ctest-", dir=scratch) as directory:
        # Paths can contain dollars that a CMake preset would expand as macros.
        build_dir = build.as_posix().replace("$", "${dollar}")
        test_env = {key: value.replace("$", "${dollar}") for key, value in runtime.items()}
        preset = {
            "version": 3,
            "configurePresets": [dict(name="archive", binaryDir=build_dir)],
            "testPresets": [dict(name="archive", configurePreset="archive", environment=test_env)],
        }
        (Path(directory) / "CMakePresets.json").write_text(json.dumps(preset), encoding="utf-8")
        run("ctest", ["ctest", "--preset", "archive", *options], host_env, cwd=directory)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("build", type=Path)
    artifact = parser.add_mutually_exclusive_group()
    artifact.add_argument("--binary", type=Path, help="Test an extracted release executable")
    artifact.add_argument("--archive", type=Path, help="Qualify a native .zip or .tar.gz with its matching release build")
    parser.add_argument("--backend", choices=MASKS, required=True)
    parser.add_argument("--implementation", choices=("sycl", "cuda"),
                        help="Require this plotter implementation (default: infer from the matching GPU probe)")
    parser.add_argument("--suite", choices=("quick", "correctness", "vram", "physical"), default="quick")
    parser.add_argument("--physical-vram-mib", type=int, default=0)
    parser.add_argument("--logs", type=Path, required=True)
    parser.add_argument("--scratch", type=Path, default=Path.cwd(),
                        help="Existing directory on real disk for plots and spill files")
    parser.add_argument("--max-host-ram-gib", type=int,
                        help="Explicit host RAM budget for boundary and normal tier plots; spill cases use min")
    args = parser.parse_args()
    if args.max_host_ram_gib is not None and not 0 < args.max_host_ram_gib < 2**34:
        parser.error("--max-host-ram-gib must be a positive integer below 2**34")
    if (args.suite == "physical") != bool(args.physical_vram_mib):
        parser.error("--physical-vram-mib is required only for the physical suite")
    build, logs = args.build.resolve(), args.logs.resolve()
    logs.mkdir(parents=True, exist_ok=True)
    strict_memory = args.suite in ("vram", "physical")
    summary = dict(backend=args.backend, suite=args.suite, status="running", stage="setup",
                   memory_assertion=strict_memory,
                   started_at=datetime.now(timezone.utc).isoformat(), platform=platform.platform(),
                   build=str(build),
                   host_ram_policy=dict(max_host_ram_gib=args.max_host_ram_gib, spill_cases="min"),
                   memory_measurement="watchdog samples device-wide free-memory deltas; other processes can contribute")
    with qualification_result(logs, summary):
        host_env = test_environment(os.environ, args.backend)
        ram_flags = ["--max-host-ram", f"{args.max_host_ram_gib}G"] if args.max_host_ram_gib is not None else []
        scratch = args.scratch.resolve()
        if not scratch.is_dir():
            raise ValueError("--scratch must be an existing directory on real disk")
        (logs / "resources.jsonl").write_text("", encoding="utf-8")
        host_env["TMPDIR"] = str(scratch)
        if os.name == "nt":
            host_env["TEMP"] = host_env["TMP"] = str(scratch)
        binary = args.binary.resolve() if args.binary else executable(build / "tools/xchplot2/xchplot2")
        probe = executable(build / "tools/sanity/gpu_ci_info")

        def run(label, command, run_env=None, cwd=None, expect_error=None):
            summary["stage"] = label
            summary["log"] = f"{label}.log"
            print(f"Running {label}", flush=True)
            record_resources(logs, label, command, scratch)
            with (logs / f"{label}.log").open("w") as log:
                result = subprocess.run([str(v) for v in command], env=run_env or env, cwd=cwd,
                                        stdout=log, stderr=subprocess.STDOUT, check=expect_error is None)
            if expect_error and (not result.returncode or expect_error not in (logs / f"{label}.log").read_text(encoding="utf-8", errors="replace")):
                raise RuntimeError(f"{label}: expected rejection containing '{expect_error}'")

        def verify(label, plot, device="gpu0", expect_error=None):
            run(label, [binary, "verify", plot, "--full", "--trials", "100", "--devices", device,
                        "--verbose", "--config", os.devnull], expect_error=expect_error)
            if expect_error:
                return
            summary["stage"] = f"{label}-proof-count"
            trace = (logs / f"{label}.log").read_text(encoding="utf-8", errors="replace")
            counts = re.findall(r"^\[verify\] ([0-9]+) full proofs validated$", trace, re.MULTILINE)
            if len(counts) != 1 or int(counts[0]) == 0:
                raise RuntimeError(f"{label}: missing or zero validated full proofs")
            if f"[verify] full proof candidate search: {device}" not in trace.splitlines():
                raise RuntimeError(f"{label}: full proof candidate search did not run on {device}")
            return int(counts[0])

        with ExitStack() as resources:
            if args.archive:
                summary["stage"] = "archive"
                archive_directory = resources.enter_context(tempfile.TemporaryDirectory(prefix=".gpu-archive-", dir=scratch))
                summary["archive"] = dict(name=args.archive.name, path=str(args.archive.resolve()))
                binary, archive_metadata = archive_binary(args.archive.resolve(), build, Path(archive_directory))
                summary["archive"] = archive_metadata
            runtime = archive_runtime(host_env, binary) if args.archive or args.binary else {}
            env = {**host_env, **runtime}
            if args.archive:
                run("archive-version", [binary, "--version"])
                check_archive_version((logs / "archive-version.log").read_text(encoding="utf-8"),
                                      archive_metadata["buildinfo"])
            k = 18 if args.suite == "quick" else 28
            vectors = plot_vectors(k, release_archive=args.archive is not None)
            summary.update(k=k, vectors=[dict(vector, status="pending") for vector in vectors])
            references = Path(resources.enter_context(tempfile.TemporaryDirectory(prefix=".gpu-references-", dir=scratch)))

            def prepare_reference(vector):
                name = vector["name"]
                prefix = "" if name == "baseline" else name + "-"
                directory = references / name
                directory.mkdir()
                reference = directory / ("reference.plot2" if vector["raw"] else "reference.gplot")
                cpu_reference(binary, f"{prefix}cpu-reference", vector, reference, ram_flags, run)
                summary["stage"] = f"{prefix}cpu-reference-hash"
                vector["reference_sha256"] = file_sha256(reference)
                if name in ("baseline", "k22"):
                    check_plot_baseline(vector["k"], vector["reference_sha256"])
                if name == "baseline":
                    summary["reference_sha256"] = vector["reference_sha256"]
                return reference

            # Unpacking, version checks and small CPU vectors do not need a
            # GPU slot. Keep k28 inside the lock to avoid overlapping the
            # large host allocation with another runner's memory checks.
            prepared = {}
            for vector in summary["vectors"]:
                if vector["k"] < 28:
                    summary["vector"] = vector["name"]
                    prepared[vector["name"]] = prepare_reference(vector)
                    summary.pop("vector")
            summary.pop("log", None)
            summary["stage"] = "gpu-lock"
            (logs / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
            print("Waiting for exclusive GPU test access", flush=True)
            resources.enter_context(gpu_lock())
            gpu_process_snapshot(logs, "start", args.backend)
            summary["stage"] = "inventory"
            summary["log"] = "inventory.log"
            with (logs / "inventory.log").open("w") as log:
                result = subprocess.run([str(probe), args.backend],
                                        env=env, text=True, stdout=subprocess.PIPE, stderr=log, check=False)
            (logs / "inventory.txt").write_text(result.stdout)
            result.check_returncode()
            summary["stage"] = "inventory-validation"
            info = parse_inventory(result.stdout, args.backend, args.implementation)
            native = "pinned" not in info
            summary["implementation"] = "cuda" if native else "sycl"
            summary["inventory"] = info
            summary["stage"] = "capacity-validation"
            if info["memory_kind"] != "dedicated":
                summary["memory_measurement"] = ("shared host-memory counters cannot measure dedicated GPU allocation peaks"
                    if info["memory_kind"] == "shared" else "GPU memory topology could not be verified")
                if strict_memory:
                    raise ValueError("Strict VRAM suites require verified dedicated device memory; use quick or correctness for this GPU")
            archive_correctness = args.archive is not None and args.suite == "correctness"
            caps = tier_caps(info, args.physical_vram_mib, archive_correctness=archive_correctness) if args.suite != "quick" else {}
            tiers = list(caps) if caps else [tier for tier in TIERS if tier in info]
            if archive_correctness:
                summary["tiers_exceeding_device_capacity"] = [tier for tier in TIERS if tier in info and tier not in caps]
            summary["tiers"] = tiers
            (logs / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
            run("devices", [binary, "devices", "--config", os.devnull])
            run_ctest(run, build, logs, scratch, args.backend, host_env, runtime)
            if caps and strict_memory:
                specs = [f"{tier}:{cap - info['margin_bytes'] // MIB}" for tier, cap in caps.items()]
                command = [sys.executable, Path(__file__).with_name("vram-tiers.py"), binary, "0",
                           "--margin-mib", str(info["margin_bytes"] // MIB), "--logs", logs / "boundaries", *ram_flags]
                if native:
                    command.extend(["--implementation", "cuda"])
                if runtime:
                    command.append("--archive-runtime")
                run("vram-boundaries", [*command, *specs], host_env)

            with tempfile.TemporaryDirectory(prefix=".gpu-ci-", dir=scratch) as directory:
                work = Path(directory)
                for vector in summary["vectors"]:
                    summary["vector"] = vector["name"]
                    vector["status"] = "running"
                    prefix = "" if vector["name"] == "baseline" else vector["name"] + "-"
                    extension = ".plot2" if vector["raw"] else ".gplot"
                    reference = prepared.pop(vector["name"], None) or prepare_reference(vector)
                    vector["full_proofs_validated"] = {}
                    (logs / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
                    for tier in tiers:
                        # At its k28 floor the packed layout must keep every table
                        # visible to the GPU. Its minimum-RAM case shares a writer
                        # slot. The smaller reference vectors still require real spill.
                        packed = vector["k"] == 28 and info.get(f"packed_{tier}")
                        variants = [""]
                        if packed and tier != "plain":
                            variants.append("-shared")
                        elif tier in info["spill_tiers"]:
                            variants.append("-disk")
                        # Exercise automatic selection separately from the
                        # ordinary Tiny floor and the explicit spill policy.
                        if (args.suite == "correctness" and vector["name"] == "baseline" and tier == "tiny"
                                and args.backend in ("cuda", "hip", "level_zero") and info["memory_kind"] == "dedicated"
                                and info["free_bytes"] >= 2048 * MIB
                                and (args.max_host_ram_gib is None or args.max_host_ram_gib >= 2)):
                            variants.append("-replay")
                        for variant in variants:
                            shared = variant == "-shared"
                            spill = variant == "-disk"
                            replay = variant == "-replay"
                            label = prefix + tier + variant
                            plot = work / (label + extension)
                            manifest = work / "manifest.tsv"
                            manifest.write_text(
                                f"{vector['k']} {vector['strength']} {vector['plot_index']} "
                                f"{vector['collection']} {'raw-v2' if vector['raw'] else 'gplot-v2'} "
                                f"{vector['group_id']} {vector['memo']} . {plot.name}\n")
                            command = [binary, "batch", manifest, "--devices", "0",
                                       "--verbose", "--no-progress", "--config", os.devnull,
                                       "--check-vram", "on" if strict_memory else "off"]
                            if replay:
                                command += ["--max-vram", "2048M", "--max-host-ram", "2G", "--no-auto-spill"]
                            else:
                                command += ["--tier", tier]
                                if shared or args.suite in ("correctness", "vram"):
                                    command += ["--max-vram", f"{caps[tier]}M"]
                            if vector["name"] == "strength9" and tier == "tiny" and not spill:
                                command += ["--gpu-trace", "on"]
                            if label == "tiny" and args.suite in ("quick", "correctness"):
                                run("tiny-host-budget", [*command, "--max-host-ram", "1M"], env, cwd=work,
                                    expect_error=f"The host RAM budget for this worker is {MIB} bytes (1.00 MiB)")
                                trace = (logs / "tiny-host-budget.log").read_text(encoding="utf-8", errors="replace")
                                if native:
                                    floor = re.search(r"^\s*tiny: needs (\d+) bytes \(\d+\.\d{2} MiB\) of host RAM$",
                                                      trace, re.MULTILINE)
                                else:
                                    floor = re.search(rf"\btier tiny at k={vector['k']} needs at least (\d+) bytes "
                                                      r"\(\d+\.\d{2} MiB\) of host RAM\b", trace)
                                if not floor or int(floor[1]) <= MIB or plot.exists():
                                    raise RuntimeError("tiny-host-budget: expected host-RAM rejection before plotting")
                            if shared:
                                command += ["--max-host-ram", "min", "--no-auto-spill"]
                            elif spill:
                                command += ["--max-host-ram", "min", "--temp-dir", work]
                            elif vector["name"] == "index-collection-max" and tier == ("minimal" if native else "tiny") and tier in info["spill_tiers"]:
                                # The manifest is a regular file. Only a plan routing tables to disk needs a directory.
                                command += ["--temp-dir", manifest, "--no-auto-spill"]
                                run(f"{label}-unusable-spill", [*command, "--max-host-ram", "min"], env, cwd=work,
                                    expect_error=str(Path(manifest.name) / "xchplot2-spill-"))
                                if plot.exists():
                                    raise RuntimeError(f"{label}: unusable spill directory produced a plot")
                                command += ram_flags or ["--max-host-ram", "2G"]
                            elif not replay:
                                command += ram_flags
                            run(label, command, env, cwd=work)
                            summary["stage"] = f"{label}-parity"
                            trace = (logs / f"{label}.log").read_text(encoding="utf-8", errors="replace")
                            if replay:
                                if not re.search(r"k28 Tiny replay: .*no spill", trace):
                                    raise RuntimeError(f"{label}: expected diskless k28 Tiny replay")
                            elif f"streaming tier: {tier} (" not in trace:
                                raise RuntimeError(f"{label}: requested GPU tier did not run")
                            if shared and "sharing a metadata buffer with the output writer" not in trace:
                                raise RuntimeError(f"{label}: the packed writer did not share its host slot")
                            if spill:
                                if native:
                                    spilled = re.search(rf"^\S+ {tier} spill: [1-9]\d* MiB temporary space, "
                                                        r"\d+ MiB resident host RAM$", trace, re.MULTILINE)
                                else:
                                    spilled = "-> disk" in trace or "-> mmap" in trace
                                if not spilled:
                                    raise RuntimeError(f"{label}: no disk spill was exercised")
                            if not filecmp.cmp(reference, plot, shallow=False):
                                actual = file_sha256(plot)
                                raise RuntimeError(
                                    f"{label}: plot bytes differ from the CPU reference; "
                                    f"expected {reference.stat().st_size} bytes, SHA256 {vector['reference_sha256']}; "
                                    f"got {plot.stat().st_size} bytes, SHA256 {actual}")
                            vector["full_proofs_validated"][label] = verify(f"{label}-proofs", plot)
                            plot.unlink()
                    if vector["name"] == "index-collection-max":
                        vector["cpu_full_proofs_validated"] = verify(prefix + "cpu-proofs", reference, "cpu")
                        # The raw-v2 header has an all-ff group ID after the magic and version.
                        # Give the intact chunks a different identity so only full proofs fail.
                        with reference.open("r+b") as source:
                            source.seek(5)
                            source.write(b"\xfe")
                        for device in ("cpu", "gpu0"):
                            verify(prefix + "damaged-" + device, reference, device,
                                   expect_error="Quality chain has no valid full proof")
                    reference.unlink()
                    vector["status"] = "passed"
                summary.pop("vector")
                if args.suite == "correctness":
                    # k22 fits Tiny but exceeds the default streaming tier at this cap.
                    # A small shape also keeps the one-shot host allocations bounded.
                    base = [binary, "test", 22, vectors[0]["group_id"], 2, 0, 0, "-m", "",
                            "-o", work, "--config", os.devnull]
                    reference, plot = work / "standalone-reference.gplot", work / "standalone-capped.gplot"
                    run("standalone-reference", [*base, "-N", reference.name])
                    options = ["320M", "--gpu-trace", "on"] if native else ["190M"]
                    run("standalone-capped", [*base, "--gpu-all", "--max-vram", *options, "-N", plot.name])
                    if native:
                        trace = (logs / "standalone-capped.log").read_text(encoding="utf-8", errors="replace")
                        if not any(f"streaming tier: {tier} (standalone)" in trace for tier in tiers):
                            raise RuntimeError("capped standalone GPU test did not exercise a native streaming tier")
                    summary["stage"] = "standalone-capped-parity"
                    if not filecmp.cmp(reference, plot, shallow=False):
                        raise RuntimeError("capped standalone GPU output differs from the CPU reference")
                    summary["standalone_full_proofs_validated"] = verify("standalone-capped-proofs", plot)
                    reference.unlink()
                    plot.unlink()
                if args.suite in ("quick", "correctness", "vram"):
                    mixed_tier = mixed_group_tier(probe, args, info, logs, run)
                    summary["mixed_groups"] = mixed_group_batch(binary, summary["vectors"][0], work, ram_flags,
                                                               run, verify, mixed_tier)
                if args.suite == "correctness":
                    summary["group_handoff"] = grouped_handoff(
                        binary, probe, args, info, env, work, logs, run, verify)
                if args.suite == "physical":
                    # No software cap: exercise automatic selection on the real card.
                    run("physical-auto", [binary, "bench", "--devices", "0", "-k", "28", "-n", "3",
                                          "--warmup", "0", "--keep", "--out", work, "--config", os.devnull,
                                          "--check-vram", "on", *ram_flags])
                    summary["stage"] = "physical-auto-plots"
                    plots = sorted(work.glob("bench-*.gplot"))
                    if len(plots) != 3:
                        raise RuntimeError("Physical auto-tier run did not produce three plots")
                    for i, plot in enumerate(plots):
                        verify(f"physical-auto-proofs-{i}", plot)
            summary.update(status="passed", stage="complete")
            summary.pop("log", None)
            (logs / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
            print(f"PASS: {args.backend} {args.suite}; {len(tiers)} tiers, "
                  f"{len(summary['vectors'])} vectors, CPU byte parity and full proofs", flush=True)


if __name__ == "__main__":
    main()
