#!/usr/bin/env python3
"""Compare two local builds through publication of the same synthetic groups."""

import argparse
import hashlib
import json
import os
from pathlib import Path
from statistics import median
import subprocess
import tempfile
import time


# First input and CPU reference from guides/verify-and-bench.md.
FIRST_ID = int("0123456789abcdef" * 4, 16)
TEN_MEMBER_SHA256 = "842f1abc52271cc60aebb47e79f48feb753a067b96f34920eb0a4cd325a755b4"


def run(binary, directory, *args):
    result = subprocess.run([binary, *args, "--config", os.devnull], cwd=directory,
                            capture_output=True, text=True)
    if result.returncode:
        raise SystemExit(f"{binary} {args[0]} failed\n{result.stderr.rstrip()}")
    return result.stdout


def measure(binary, directory, args, options, reference):
    files = [directory / f"group-{i}.gplot" for i in range(args.groups)]
    job = directory / "job.tsv"
    with job.open("x", encoding="utf-8") as stream:
        for i, path in enumerate(files):
            print(f'{args.k} {args.strength} 0 0 gplot-v2-grouped {FIRST_ID + i:064x} "" "." {path.name} {args.members}',
                  file=stream)

    start = time.perf_counter()
    run(binary, directory, "batch", job.name, "--compute", "off", "--no-progress", *options)
    elapsed = time.perf_counter() - start

    # Verify each distinct input with the baseline CPU verifier once. Every
    # subsequent run must publish exactly the same bytes, including the index.
    for i, path in enumerate(files):
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if i == 0 and (args.k, args.strength, args.members) == (28, 2, 10) and digest != TEN_MEMBER_SHA256:
            raise SystemExit(f"{binary}: first group differs from the CPU reference ({digest})")
        if i not in reference:
            sample = json.loads(run(args.baseline, directory, "verify", path.name, "--devices", "cpu",
                                    "--full", "--trials", "12", "--json"))
            if not (sample["status"] == "verified" and sample["trials"] == 12
                    and sample["members_sampled"] == sample["member_count"] == args.members
                    and sample["quality_chains"] == sample["full_proofs_validated"]
                    and sample["min_full_proofs_per_member"] > 0):
                raise SystemExit(f"{path.name}: incomplete proof verification ({sample})")
            reference[i] = digest
        if digest != reference[i]:
            raise SystemExit(f"{binary}: {path.name} differs from the baseline ({digest} != {reference[i]})")
    return elapsed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("directory", type=Path, help="existing directory on the storage device under test")
    parser.add_argument("--members", type=int, default=10, help="members per file")
    parser.add_argument("--groups", type=int, default=1, help="distinct files queued in one batch process")
    parser.add_argument("--repeats", type=int, default=3, help="runs per build, alternating launch order")
    parser.add_argument("-k", type=int, default=28)
    parser.add_argument("-s", "--strength", type=int, default=2)
    parser.add_argument("--devices", default="gpu0")
    parser.add_argument("--workers")
    parser.add_argument("--max-vram")
    parser.add_argument("--max-host-ram")
    parser.add_argument("--tier")
    parser.add_argument("--construction")
    parser.add_argument("--batch-members")
    args = parser.parse_args()
    if min(args.members, args.groups, args.repeats) < 1:
        parser.error("members, groups and repeats must be positive")
    for binary in (args.baseline, args.candidate):
        if not binary.is_file() or not os.access(binary, os.X_OK):
            parser.error(f"missing executable: {binary}")
    args.baseline = args.baseline.resolve()
    args.candidate = args.candidate.resolve()
    if not args.directory.is_dir():
        parser.error(f"missing output directory: {args.directory}")
    options = []
    for name in ("devices", "workers", "max_vram", "max_host_ram", "tier", "construction", "batch_members"):
        value = getattr(args, name)
        if value is not None:
            options.extend(["--" + name.replace("_", "-"), value])
    count = args.groups * args.members
    print(f"k{args.k} strength {args.strength}, {args.groups} × {args.members} members, {' '.join(options)}", flush=True)
    reference = {}
    times = {"baseline": [], "candidate": []}
    for cycle in range(args.repeats):
        for name in (times if cycle % 2 == 0 else reversed(times)):
            with tempfile.TemporaryDirectory(prefix="group-compare-", dir=args.directory) as work:
                elapsed = measure(getattr(args, name), Path(work), args, options, reference)
            times[name].append(elapsed)
            print(f"{name:9} {cycle + 1}  {elapsed:.3f} s  {elapsed / count:.4f} s/member  verified", flush=True)
    before, after = median(times["baseline"]), median(times["candidate"])
    print(f"Median  {before:.3f} → {after:.3f} s  {before / count:.4f} → {after / count:.4f} s/member  "
          f"throughput {before / after - 1:+.2%}")


if __name__ == "__main__":
    main()
