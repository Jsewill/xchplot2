#!/usr/bin/env python3
"""GPU correctness, production VRAM boundaries, and physical small-card checks."""

import argparse
from contextlib import contextmanager, nullcontext
from datetime import datetime, timezone
import fcntl
import filecmp
import hashlib
import json
import os
import platform
from pathlib import Path
import re
import shutil
import subprocess
import tempfile

from release import extract_archive

MIB = 1 << 20
TIERS = ("tiny", "pinned", "minimal", "compact", "plain")
MASKS = {"cuda": "cuda", "hip": "hip", "level_zero": "ze"}


def plot_vectors(k):
    # Official single-member groups plus raw members at index/collection boundaries.
    return [dict(name="baseline", k=k, strength=2, plot_index=0, collection=0,
                 raw=False, group_id="ab" * 32, memo="00" * 112),
            dict(name="index-collection-max", k=18, strength=3, plot_index=65535, collection=255,
                 raw=True, group_id="ff" * 32, memo=bytes(range(255)).hex()),
            dict(name="strength4", k=18, strength=4, plot_index=1, collection=1,
                 raw=True, group_id=bytes(range(32)).hex(), memo="00" * 112)]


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


def parse_inventory(text, backend):
    info = dict(line.split("=", 1) for line in text.splitlines())
    if info.pop("backend") != backend:
        raise ValueError("GPU backend does not match this CI lane")
    memory_kind = info.pop("memory_kind")
    if memory_kind not in ("shared", "dedicated"):
        raise ValueError("Invalid GPU memory kind")
    spill_tiers = info.pop("spill_tiers").split(",")
    info = {k: int(v) for k, v in info.items()}
    required = {"total_bytes", "free_bytes", "margin_bytes", "tiny", "minimal", "compact", "plain"}
    if not required <= info.keys() or info.keys() - required - {"pinned"}:
        raise ValueError("Incomplete or unexpected GPU inventory")
    if any(v <= 0 for v in info.values()) or info["free_bytes"] > info["total_bytes"]:
        raise ValueError("Invalid GPU memory inventory")
    if info["margin_bytes"] % MIB:
        raise ValueError("VRAM margin must be a whole number of MiB")
    if not set(spill_tiers) <= info.keys() & (set(TIERS) - {"plain"}):
        raise ValueError("Invalid spill tier inventory")
    info["spill_tiers"] = spill_tiers
    info["memory_kind"] = memory_kind
    return info


def tier_caps(info, physical_mib=0):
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
    fits = {tier: cap for tier, cap in caps.items() if cap * MIB <= info["free_bytes"]}
    if not fits or (not physical_mib and fits != caps):
        raise ValueError("Insufficient physical free VRAM for the requested k=28 tiers")
    return fits


def grouped_handoff(binary, probe, args, info, env, work, logs, run, verify):
    if "pinned" not in info:
        return dict(status="skipped", reason="grouped construction requires the SYCL build")
    # The ordinary k=18 two-member RAM route fits in 2 GiB. Keep a smaller
    # operator limit and skip this optional route check on a constrained host.
    if args.max_host_ram_gib is not None and args.max_host_ram_gib < 2:
        return dict(status="skipped", reason="host RAM budget below 2 GiB")
    run("group-pool-k18", [probe, args.backend, "--group-pool-k18"])
    match = re.search(r"^pool_bytes=(\d+) free_bytes=(\d+) host_available_bytes=(\d+)$",
                      (logs / "group-pool-k18.log").read_text(), re.MULTILINE)
    if not match:
        raise ValueError("Missing grouped pool memory inventory")
    pool, free, host = map(int, match.groups())
    cap = (pool + info["margin_bytes"] + MIB - 1) // MIB
    # Integrated devices draw their pool and the host working set from the
    # same physical memory. Keep both inside the observed host headroom.
    host_needed = 2 * 1024 * MIB + (cap * MIB if info["memory_kind"] == "shared" else 0)
    if cap * MIB > free or host < host_needed:
        return dict(status="skipped", reason="insufficient live memory for the two-member pool case")

    # Rounding the pool up to MiB leaves less room than the additional k=18
    # device output. A fresh RAM batch can use one full host output instead.
    manifest = work / "group-pool.tsv"
    reference = work / "group-cpu.gplot"
    result = dict(status="passed", cap_mib=cap)
    for case in ("cpu", "off", "auto"):
        label = "group-" + case
        plot = work / (label + ".gplot")
        manifest.write_text(f"18 2 0 0 gplot-v2-grouped {'ab' * 32} {'00' * 112} . {plot.name} 2\n")
        command = [binary, "batch", manifest, "--devices", "cpu" if case == "cpu" else "gpu0",
                   "--compute", "off", "--batch-members", "2", "--construction", "incremental",
                   "--member-storage", "compact", "--workers", "2", "--max-host-ram", "2G",
                   "--destination-temp", "off", "--no-auto-spill", "--no-progress", "--config", "/dev/null"]
        if case != "cpu":
            command += ["--tier", "pool", "--generation-overlap", case, "--max-vram", f"{cap}M", "--phase-timing", "on"]
        run(label, command, env, cwd=work)
        if case == "cpu":
            continue
        if not filecmp.cmp(reference, plot, shallow=False):
            raise RuntimeError(f"{label}: grouped bytes differ from the CPU reference")
        trace = (logs / f"{label}.log").read_text()
        events = re.findall(r"^\[grow-gpu-timing\] event=([\w-]+) member=(\d+) .*? status=(\w+)",
                            trace, re.MULTILINE)
        if case == "off" and any(event == "host-output-allocation" for event, _, _ in events):
            raise RuntimeError(f"{label}: overlap off attempted a host output slot")
        pin_failed = case == "auto" and ("host-output-allocation", "0", "failed") in events
        expected = ("generation-tiled",) if case == "off" or pin_failed else ("generation-borrowed", "output-borrowed")
        routes = [(event, member, status) for event, member, status in events
                  if event.startswith("generation-") or event == "output-borrowed"]
        if sorted(routes) != sorted((event, member, "complete") for event in expected for member in ("1", "2")):
            raise RuntimeError(f"{label}: expected {' and '.join(expected)} for both members")
        if case == "auto":
            if pin_failed:
                result.update(status="skipped", reason="host slot allocation refused")
            result["full_proofs_validated"] = verify("group-proofs", plot)
    return result


def archive_binary(archive, build, work):
    package, digest = extract_archive(archive, work)
    candidate = build / "candidate.sha256"
    if candidate.exists() and candidate.read_text().split() != [digest, archive.name]:
        raise ValueError("Archive does not match the retained qualification tools' candidate checksum")
    buildinfo = (package / "BUILDINFO.txt").read_bytes()
    if not buildinfo or (build / "BUILDINFO.txt").read_bytes() != buildinfo:
        raise ValueError("Archive BUILDINFO.txt does not match the inventory/parity build")
    binary = package / "bin/xchplot2"
    if not binary.is_file():
        raise ValueError("Archive has no Linux bin/xchplot2 executable")
    metadata = dict(name=archive.name, sha256=digest, buildinfo=buildinfo.decode("utf-8"),
                    started_at=datetime.now(timezone.utc).isoformat(), platform=platform.platform())
    return binary, metadata


def archive_environment(source, binary):
    runtime = str(binary.parent.parent / "lib")
    return dict(source, LD_LIBRARY_PATH=runtime + (os.pathsep + source["LD_LIBRARY_PATH"]
                                                  if source.get("LD_LIBRARY_PATH") else ""))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("build", type=Path)
    artifact = parser.add_mutually_exclusive_group()
    artifact.add_argument("--binary", type=Path, help="Test an extracted release executable")
    artifact.add_argument("--archive", type=Path, help="Qualify an archive using its matching packaged build")
    parser.add_argument("--backend", choices=MASKS, required=True)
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
        env = test_environment(os.environ, args.backend)
        ram_flags = ["--max-host-ram", f"{args.max_host_ram_gib}G"] if args.max_host_ram_gib is not None else []
        scratch = args.scratch.resolve()
        if not scratch.is_dir():
            raise ValueError("--scratch must be an existing directory on real disk")
        env["TMPDIR"] = str(scratch)
        binary = args.binary.resolve() if args.binary else build / "tools/xchplot2/xchplot2"

        def run(label, command, run_env=None, cwd=None, expect_error=None):
            summary["stage"] = label
            summary["log"] = f"{label}.log"
            print(f"Running {label}", flush=True)
            with (logs / f"{label}.log").open("w") as log:
                result = subprocess.run([str(v) for v in command], env=run_env or env, cwd=cwd,
                                        stdout=log, stderr=subprocess.STDOUT, check=expect_error is None)
            if expect_error and (not result.returncode or expect_error not in (logs / f"{label}.log").read_text()):
                raise RuntimeError(f"{label}: expected rejection containing '{expect_error}'")

        def verify(label, plot):
            run(label, [binary, "verify", plot, "--full", "--trials", "100", "--config", "/dev/null"])
            summary["stage"] = f"{label}-proof-count"
            counts = re.findall(r"^\[verify\] ([0-9]+) full proofs validated$",
                                (logs / f"{label}.log").read_text(), re.MULTILINE)
            if len(counts) != 1 or int(counts[0]) == 0:
                raise RuntimeError(f"{label}: missing or zero validated full proofs")
            return int(counts[0])

        # ponytail: one GPU suite per host; use per-device locks for a larger fleet.
        summary["stage"] = "gpu-lock"
        lock = os.open("/tmp/xchplot2-gpu-ci.lock", os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
        with os.fdopen(lock, "w"), (tempfile.TemporaryDirectory(prefix=".gpu-archive-", dir=scratch)
                                   if args.archive else nullcontext()) as archive_directory:
            if args.archive:
                summary["stage"] = "archive"
                summary["archive"] = dict(name=args.archive.name, path=str(args.archive.resolve()))
                binary, archive_metadata = archive_binary(args.archive.resolve(), build, Path(archive_directory))
                env = archive_environment(env, binary)
                summary["archive"] = archive_metadata
            print("Waiting for exclusive GPU test access", flush=True)
            fcntl.flock(lock, fcntl.LOCK_EX)
            gpu_process_snapshot(logs, "start", args.backend)
            summary["stage"] = "inventory"
            summary["log"] = "inventory.log"
            with (logs / "inventory.log").open("w") as log:
                result = subprocess.run([str(build / "tools/sanity/gpu_ci_info"), args.backend],
                                        env=env, text=True, stdout=subprocess.PIPE, stderr=log, check=False)
            (logs / "inventory.txt").write_text(result.stdout)
            result.check_returncode()
            summary["stage"] = "inventory-validation"
            info = parse_inventory(result.stdout, args.backend)
            summary["inventory"] = info
            summary["stage"] = "capacity-validation"
            if info["memory_kind"] == "shared":
                summary["memory_measurement"] = "shared host-memory counters cannot measure dedicated GPU allocation peaks"
                if strict_memory:
                    raise ValueError("Strict VRAM suites require dedicated device memory; use quick or correctness for shared-memory GPUs")
            caps = tier_caps(info, args.physical_vram_mib) if args.suite != "quick" else {}
            tiers = list(caps) if caps else [tier for tier in TIERS if tier in info]
            k = 18 if args.suite == "quick" else 28
            summary.update(k=k, tiers=tiers)
            summary["vectors"] = [dict(vector, status="pending") for vector in plot_vectors(k)]
            (logs / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
            run("devices", [binary, "devices", "--config", "/dev/null"])
            run("ctest", ["ctest", "--test-dir", build, "--output-on-failure", "--no-tests=error",
                          "--parallel", "1", "--timeout", "900", "--output-junit", logs / "ctest.xml"])
            if caps and strict_memory:
                specs = [f"{tier}:{cap - info['margin_bytes'] // MIB}" for tier, cap in caps.items()]
                run("vram-boundaries", [Path(__file__).with_name("vram-tiers.sh"), binary, "0",
                                        "--margin-mib", str(info["margin_bytes"] // MIB),
                                        "--logs", logs / "boundaries", *ram_flags, *specs])

            with tempfile.TemporaryDirectory(prefix=".gpu-ci-", dir=scratch) as directory:
                work = Path(directory)
                for vector in summary["vectors"]:
                    summary["vector"] = vector["name"]
                    vector["status"] = "running"
                    prefix = "" if vector["name"] == "baseline" else vector["name"] + "-"
                    extension = ".plot2" if vector["raw"] else ".gplot"
                    reference = work / ("reference" + extension)
                    run(f"{prefix}cpu-reference",
                        [binary, "test", vector["k"], vector["group_id"], vector["strength"],
                         vector["plot_index"], vector["collection"], "-m", vector["memo"],
                         "-o", work, "-N", reference.name, "--config", "/dev/null"]
                        + (["--raw"] if vector["raw"] else []))
                    summary["stage"] = f"{prefix}cpu-reference-hash"
                    with reference.open("rb") as source:
                        vector["reference_sha256"] = hashlib.file_digest(source, "sha256").hexdigest()
                    if vector["name"] == "baseline":
                        summary["reference_sha256"] = vector["reference_sha256"]
                    vector["full_proofs_validated"] = {}
                    (logs / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
                    for tier in tiers:
                        for spill in (False, True) if tier in info["spill_tiers"] else (False,):
                            label = prefix + tier + ("-disk" if spill else "")
                            plot = work / (label + extension)
                            manifest = work / "manifest.tsv"
                            manifest.write_text(
                                f"{vector['k']} {vector['strength']} {vector['plot_index']} "
                                f"{vector['collection']} {'raw-v2' if vector['raw'] else 'gplot-v2'} "
                                f"{vector['group_id']} {vector['memo']} . {plot.name}\n")
                            command = [binary, "batch", manifest, "--devices", "0", "--tier", tier,
                                       "--verbose", "--no-progress", "--config", "/dev/null",
                                       "--check-vram", "on" if strict_memory else "off"]
                            if args.suite in ("correctness", "vram"):
                                command += ["--max-vram", f"{caps[tier]}M"]
                            if spill:
                                command += ["--max-host-ram", "min", "--temp-dir", work]
                            elif vector["name"] == "index-collection-max" and tier == "tiny" and tier in info["spill_tiers"]:
                                # The manifest is a regular file. Only a plan routing tables to disk needs a directory.
                                command += ["--temp-dir", manifest, "--no-auto-spill"]
                                run(f"{label}-unusable-spill", [*command, "--max-host-ram", "min"], env, cwd=work,
                                    expect_error="no spill file can be created")
                                command += ram_flags or ["--max-host-ram", "2G"]
                            else:
                                command += ram_flags
                            run(label, command, env, cwd=work)
                            summary["stage"] = f"{label}-parity"
                            trace = (logs / f"{label}.log").read_text()
                            if f"streaming tier: {tier} (" not in trace:
                                raise RuntimeError(f"{label}: requested GPU tier did not run")
                            if spill and "-> disk" not in trace and "-> mmap" not in trace:
                                raise RuntimeError(f"{label}: no disk spill was exercised")
                            if not filecmp.cmp(reference, plot, shallow=False):
                                with plot.open("rb") as source:
                                    actual = hashlib.file_digest(source, "sha256").hexdigest()
                                raise RuntimeError(
                                    f"{label}: plot bytes differ from the CPU reference; "
                                    f"expected {reference.stat().st_size} bytes, SHA256 {vector['reference_sha256']}; "
                                    f"got {plot.stat().st_size} bytes, SHA256 {actual}")
                            vector["full_proofs_validated"][label] = verify(f"{label}-proofs", plot)
                            plot.unlink()
                    reference.unlink()
                    vector["status"] = "passed"
                summary.pop("vector")
                if args.suite == "correctness":
                    summary["group_handoff"] = grouped_handoff(
                        binary, build / "tools/sanity/gpu_ci_info", args, info, env, work, logs, run, verify)
                if args.suite == "physical":
                    # No software cap: exercise automatic selection on the real card.
                    run("physical-auto", [binary, "bench", "--devices", "0", "-k", "28", "-n", "3",
                                          "--warmup", "0", "--keep", "--out", work, "--config", "/dev/null",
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
