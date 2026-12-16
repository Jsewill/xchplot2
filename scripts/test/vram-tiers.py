#!/usr/bin/env python3
"""Check the production VRAM tier boundary and the independent driver peak."""
import argparse
import os
from pathlib import Path
import re
import subprocess
import tempfile

from release import archive_runtime


def required_mib(trace, tier):
    # A rejection can come from device selection or the admitted worker.
    match = re.search(r"tier needs (\d+) bytes including margin", trace)
    if not match:
        match = re.search(rf"(?:{tier}: )?needs (\d+) bytes(?: \(\d+\.\d{{2}} MiB\))? "
                          r"(?:of VRAM|including the VRAM buffer)", trace)
    return (int(match[1]) + (1 << 20) - 1) >> 20 if match else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("device")
    parser.add_argument("--implementation", choices=("sycl", "cuda"), default="sycl")
    parser.add_argument("--margin-mib", type=int)
    parser.add_argument("--logs", type=Path)
    parser.add_argument("--max-host-ram")
    parser.add_argument("--archive-runtime", action="store_true",
                        help="Use the extracted binary's runtime for plotter processes")
    parser.add_argument("tiers", metavar="tier:peak-MiB", nargs="*")
    args = parser.parse_intermixed_args()
    native = args.implementation == "cuda"
    if args.margin_mib is None:
        args.margin_mib = 256 if native else 128
    if not 0 <= args.margin_mib < 10**7:
        parser.error("invalid buffer MiB")
    defaults = ["tiny", "minimal", "compact", "plain"] if native else ["tiny", "pinned", "minimal", "compact", "plain"]
    tiers = args.tiers or defaults
    binary = args.binary.resolve()
    plotter_env = os.environ.copy()
    if args.archive_runtime:
        plotter_env.update(archive_runtime(plotter_env, binary))
    with tempfile.TemporaryDirectory(prefix="xchplot2-boundary-") as scratch:
        logs = args.logs or Path(scratch)
        logs.mkdir(parents=True, exist_ok=True)
        for spec in tiers:
            tier, _, peak = spec.partition(":")
            if tier not in defaults or (args.tiers and not re.fullmatch(r"[1-9][0-9]{0,6}", peak)):
                parser.error(f"invalid tier:peak-MiB: {spec}")
            command = [binary, "bench", "--vram-margin", f"{args.margin_mib}M", "--check-vram", "on",
                       "--devices", args.device, "--tier", tier, "-k", "28", "--warmup", "0",
                       "--out", scratch, "--config", os.devnull]
            if args.max_host_ram:
                command += ["--max-host-ram", args.max_host_ram]
            if not peak:
                # The sort workspace depends on the actual backend and GPU.
                # Ask the production allocator instead of hardcoding thresholds.
                probe = subprocess.run([*command, "--max-vram", "1M", "-n", "1"], env=plotter_env,
                                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
                floor = required_mib(probe.stdout, tier)
                if not probe.returncode or not floor or floor <= args.margin_mib:
                    raise SystemExit(f"{probe.stdout}\nCould not determine the {tier} VRAM floor")
                peak = floor - args.margin_mib
            cap = int(peak) + args.margin_mib
            print(f"Checking {tier} at {cap} MiB free (peak {peak} + buffer {args.margin_mib})", flush=True)
            for reject in (False, True):
                log = logs / f"{tier}-{'rejection' if reject else 'boundary'}.log"
                case = ["--max-vram", f"{cap - 1}M", "-n", "1"] if reject else ["--max-vram", f"{cap}M", "-n", "3", "--verbose"]
                with log.open("wb") as output:
                    result = subprocess.run([*command, *case], env=plotter_env, stdout=output, stderr=subprocess.STDOUT)
                trace = log.read_text(encoding="utf-8", errors="replace")
                if reject:
                    floor = required_mib(trace, tier)
                    rejected = floor == cap if floor else not native and "including the VRAM buffer" in trace
                    if not result.returncode or not rejected:
                        raise SystemExit(f"{trace}\nExpected a VRAM-floor rejection for {tier}")
                else:
                    samples = re.findall(r"^\S+\s+vram: peak\s+(\d+(?:\.\d+)?)\s+MiB\b", trace, re.MULTILINE)
                    if result.returncode or not samples or any(not 0 < float(value) <= cap for value in samples):
                        raise SystemExit(f"{trace}\nExpected {tier} to succeed with a measured driver peak within {cap} MiB")
    print("All requested GPU tier boundaries passed.")


if __name__ == "__main__":
    main()
