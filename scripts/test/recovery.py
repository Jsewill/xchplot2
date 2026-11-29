#!/usr/bin/env python3
"""Check process cancellation and durable recovery with real CPU plots."""
import ctypes
import filecmp
import hashlib
import json
import os
from pathlib import Path
import queue
import shlex
import signal
import subprocess
import sys
import tempfile
import threading
import time


def check_test_interruption(binary, out, cancel_signal):
    destination = out / "diagnostic plot"
    args = [binary, "test", "22", "ab" * 32, "--out", str(destination), "--config", os.devnull]
    with subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding="utf-8",
                          creationflags=subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0) as process:
        try:
            deadline = time.monotonic() + 30
            while not destination.is_dir():
                assert process.poll() is None and time.monotonic() < deadline, "diagnostic plot did not start"
                time.sleep(0.01)
            process.send_signal(cancel_signal)
            stdout, stderr = process.communicate(timeout=180)
        finally:
            if process.poll() is None:
                process.kill()
    assert process.returncode == 4 and "Wrote:" not in stdout and not list(destination.iterdir()), (stdout, stderr)


def check_bench_interruption(binary, out, cancel_signal):
    for keep, pass_number in ((False, 1), (True, 1), (True, 2)):
        destination = out / f"bench é-{keep}-{pass_number}"
        destination.mkdir()
        unrelated = destination / "unrelated.gplot"
        unrelated.write_bytes(b"preserve")
        path = out / "bench.log"
        count = 8
        args = [binary, "bench", "--config", os.devnull, "-k", "20", "-n", str(count), "--warmup", "0",
                "--devices", "cpu", "--cpu-workers", "1", "-M", "min", "--verbose", "--no-progress", "--compute-only", "--json",
                "-o", str(destination)]
        if keep:
            args.append("--keep")
        with path.open("w", encoding="utf-8") as log:
            process = subprocess.Popen(args, stdout=subprocess.PIPE, stderr=log, text=True, encoding="utf-8",
                creationflags=subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0)
            try:
                deadline = time.monotonic() + 90
                while path.read_text(encoding="utf-8", errors="replace").count(" plot 0 done: ") < pass_number:
                    assert process.poll() is None and time.monotonic() < deadline, path.read_text(encoding="utf-8")
                    time.sleep(0.01)
                process.send_signal(cancel_signal)
                stdout, _ = process.communicate(timeout=180)
            finally:
                if process.poll() is None:
                    process.kill()
                    process.wait()
        detail = path.read_text(encoding="utf-8")
        assert process.returncode == 4 and not stdout and "[bench] interrupted after " in detail, detail
        assert "[bench] FAILED" not in detail and unrelated.read_bytes() == b"preserve", detail
        completed = [line.rsplit(" done: ", 1)[1] for line in detail.splitlines() if " done: bench-" in line]
        assert (pass_number - 1) * count < len(completed) < pass_number * count, completed
        expected = completed[:count] if pass_number == 2 and "compute+cache uses" not in detail else completed
        kept = [Path(line.removeprefix("[bench] kept ")) for line in detail.splitlines() if line.startswith("[bench] kept ")]
        assert set(kept) == {destination / name for name in expected if keep}, detail
        assert set(destination.iterdir()) == {unrelated, *kept}, detail


def check_publication_paths(binary, out, row, common):
    work = out / "publication paths"
    work.mkdir()
    manifest = work / ("m" * 250)
    batch = [binary, "batch", str(manifest), *common]

    def write_rows(fmt, outputs):
        form = row.replace("gplot-v2", fmt)
        tail = " 1" if fmt == "gplot-v2-grouped" else ""
        manifest.write_text("".join(f"{form} {json.dumps(str(p.parent), ensure_ascii=False)} "
                                    f"{json.dumps(p.name)}{tail}\n" for p in outputs), encoding="utf-8")

    for fmt in ("gplot-v2", "raw-v2", "gplot-v2-grouped"):
        target = work / "group"
        conflicts = [work / "group.partial"]
        if fmt == "gplot-v2-grouped":
            conflicts.extend([work / "group.external", work / "group.external" / "member",
                              work / ("group.external.retired-" + "a" * 64)])
        for conflict in conflicts:
            for outputs in ((target, conflict), (conflict, target)):
                write_rows(fmt, outputs)
                result = subprocess.run(batch, capture_output=True, text=True, encoding="utf-8", timeout=30)
                assert result.returncode == 2 and not result.stdout and set(work.iterdir()) == {manifest}, result
        # The ordinary writer and raw-member writer can use a full filename
        # component even when an appended .partial would exceed the limit.
        if fmt != "gplot-v2-grouped":
            long_output = work / ("p" * 250)
            write_rows(fmt, [long_output])
            subprocess.run(batch, check=True, capture_output=True, timeout=90)
            stamp = long_output.stat().st_mtime_ns
            subprocess.run([*batch, "--resume", "--max-host-ram", "1"], check=True, capture_output=True, timeout=30)
            assert long_output.stat().st_mtime_ns == stamp and set(work.iterdir()) == {manifest, long_output}
            subprocess.run([binary, "verify", str(long_output), "--full", "--trials", "100",
                            "--config", os.devnull], check=True, capture_output=True, timeout=90)
            long_output.unlink()


def main(cancel_signal):
    windows = os.name == "nt"
    label = "Windows Ctrl-Break" if windows else signal.Signals(cancel_signal).name
    binary = str(Path(sys.argv[1]).resolve())
    # Public BLS12-381 generator; all keys and plots in this check are disposable.
    farmer = "97f1d3a73197d7942695638c4fa9ac0fc3688c4f9774b905a14e3a3f171bac586c55e83ff97a1aeffb3af00adb22c6bb"
    allocated_console = False
    if windows:
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        allocated_console = kernel.AllocConsole()
        if not allocated_console and ctypes.get_last_error() != 5:
            raise ctypes.WinError(ctypes.get_last_error())
    try:
        with tempfile.TemporaryDirectory(prefix="xchplot2 recovery é-") as directory:
            out = Path(directory)
            # These checks exercise local CPU plotting with its ordinary defaults.
            os.environ["XDG_CONFIG_HOME"] = str(out / "empty-compute-settings")
            args = [binary, "plot", "--config", os.devnull, "-k", "22", "-n", "12",
                    "-f", farmer, "--pool-ph", "42" * 32, "-o", str(out),
                    "--devices", "cpu", "--cpu-workers", "2", "--quiet", "--no-progress"]
            with (out / "check.log").open("w", encoding="utf-8") as log:
                def run(command, check=True):
                    return subprocess.run(command, stdout=subprocess.PIPE, stderr=log, text=True,
                                          encoding="utf-8", check=check, timeout=180)

                process = subprocess.Popen(args, stdout=subprocess.PIPE, stderr=log, text=True,
                    encoding="utf-8", creationflags=subprocess.CREATE_NEW_PROCESS_GROUP if windows else 0)
                first_line = queue.Queue()
                threading.Thread(target=lambda: first_line.put(process.stdout.readline()), daemon=True).start()
                try:
                    first = first_line.get(timeout=90)
                    log.flush()
                    assert first, ("No output was published before exit",
                                   (out / "check.log").read_text(encoding="utf-8"))
                    process.send_signal(cancel_signal)
                    rest = process.communicate(timeout=180)[0]
                finally:
                    if process.poll() is None:
                        process.kill()
                        process.wait()
                paths = (first + rest).splitlines()
                assert process.returncode == 4 and 0 < len(paths) < 12, (process.returncode, paths)
                assert {Path(p) for p in paths} == set(out.glob("*.gplot"))
                job, = out.glob("xchplot2-job-*.tsv")
                saved = job.read_bytes()
                entries = [shlex.split(line) for line in saved.decode("utf-8").splitlines()
                           if not line.startswith("#")]
                expected = {str(Path(e[7]) / e[8]) for e in entries}
                hashes = {p: hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in paths}
                missing = out / "misspelled-job.tsv"
                mistaken = run(args + ["--resume", "--manifest", str(missing)], check=False)
                assert mistaken.returncode == 2 and not mistaken.stdout and not missing.exists()
                assert {str(p) for p in out.glob("*.gplot")} == set(paths) and job.read_bytes() == saved
                job.rename(missing)
                mistaken = run(args + ["--resume"], check=False)
                assert mistaken.returncode == 2 and not mistaken.stdout and not list(out.glob("xchplot2-job-*.tsv"))
                assert {str(p) for p in out.glob("*.gplot")} == set(paths) and missing.read_bytes() == saved
                missing.rename(job)
                result = run(args + ["--resume"])
                assert set(result.stdout.splitlines()) == expected
                assert job.read_bytes() == saved
                assert all(hashlib.sha256(Path(p).read_bytes()).hexdigest() == h for p, h in hashes.items())
                print(f"{label}: drained current plots; resume preserved keys and completed files")

                failed = sorted(expected)[0]
                Path(failed).unlink()
                Path(failed).mkdir()  # force a real publication failure
                result = run(args + ["--resume"], check=False)
                assert result.returncode == 3 and set(result.stdout.splitlines()) == expected - {failed}
                assert not list(out.glob("*.partial.*"))
                Path(failed).rmdir()
                run(args + ["--resume"])
                assert job.read_bytes() == saved
                run([binary, "verify", failed, "--full", "--trials", "100", "--config", os.devnull])
                print(f"{label} publication failure: correct status, partial cleanup, recovery, and full proofs")
                for sample in ([], ["--full"]):
                    verifier = subprocess.Popen([binary, "verify", failed, *sample, "--trials", "1000000", "--verbose",
                        "--config", os.devnull], stderr=subprocess.PIPE, stdout=log, text=True, encoding="utf-8",
                        creationflags=subprocess.CREATE_NEW_PROCESS_GROUP if windows else 0)
                    started = queue.Queue()
                    threading.Thread(target=lambda: started.put(verifier.stderr.readline()), daemon=True).start()
                    try:
                        assert "random challenges" in started.get(timeout=30)
                        time.sleep(0.25)
                        verifier.send_signal(cancel_signal)
                        detail = verifier.communicate(timeout=30)[1]
                        assert verifier.returncode == 4 and "[verify] interrupted" in detail and "[verify] OK" not in detail, detail
                    finally:
                        if verifier.poll() is None:
                            verifier.kill()
                            verifier.wait()
                print(f"{label} verification: first signal stopped quality and full proof trials")
                check_test_interruption(binary, out, cancel_signal)
                print(f"{label} diagnostic: interrupted before publication")
                check_bench_interruption(binary, out, cancel_signal)
                print(f"{label} benchmark: incomplete passes cleaned up and reported retained plots")

                pool_pk = out / "pool public key"
                result = run([binary, "plot", "--config", os.devnull, "-k", "18", "-n", "2",
                    "-f", farmer, "-p", farmer, "-o", str(pool_pk), "--devices", "cpu",
                    "--cpu-workers", "2", "--quiet", "--no-progress"])
                assert len(result.stdout.splitlines()) == 2
                for path in result.stdout.splitlines():
                    run([binary, "verify", path, "--full", "--trials", "100", "--config", os.devnull])
                print(f"{label} keygen: pool public key memos and parallel CPU plotting passed")

                if windows or cancel_signal == signal.SIGINT:
                    job, = pool_pk.glob("xchplot2-job-*.tsv")
                    original = job.read_text(encoding="utf-8")
                    memo = shlex.split(next(line for line in original.splitlines() if line and not line.startswith("#")))[6]
                    damaged = memo[:-1] + format(int(memo[-1], 16) ^ 1, "x")
                    job.write_text("\n  # recovery copy\n" + original.replace(memo, damaged, 1), encoding="utf-8")
                    def outputs():
                        return {path: (path.stat().st_ino, path.stat().st_mtime_ns, hashlib.sha256(path.read_bytes()).digest())
                                for path in pool_pk.glob("*.gplot")}
                    before = outputs()
                    common = ["--config", os.devnull, "--devices", "cpu", "--cpu-workers", "2", "--quiet", "--no-progress"]
                    for command in ([binary, "plot", "-k", "18", "-n", "2", "-f", farmer, "-p", farmer, "-o", str(pool_pk)],
                                    [binary, "batch", str(job)]):
                        assert run(command + ["--resume", *common], check=False).returncode == 2
                        assert outputs() == before
                    # A user-authored manifest can describe synthetic identities.
                    # Its output still cannot replace an intact unrelated plot.
                    handmade = out / "synthetic.tsv"
                    handmade.write_text("\n".join(line for line in job.read_text(encoding="utf-8").splitlines()
                                                  if line and not line.startswith("#")) + "\n", encoding="utf-8")
                    assert run([binary, "batch", str(handmade), "--resume", *common], check=False).returncode == 3
                    assert outputs() == before
                    job.write_text(original, encoding="utf-8")
                    row = next(line for line in job.read_text(encoding="utf-8").splitlines()
                               if line and not line.startswith("#")).rsplit(' "', 2)[0]
                    check_publication_paths(binary, out, row, common)
                    work = out / "batch limits"
                    work.mkdir()
                    manifest = work / "limits.tsv"
                    names = [f"member-{i}.gplot" for i in range(7)]
                    manifest.write_text("".join(
                        f"{row} {json.dumps(str(work), ensure_ascii=False)} {json.dumps(name)}\n"
                        for name in names), encoding="utf-8")
                    command = [binary, "batch", str(manifest), "--config", os.devnull,
                               "--devices", "cpu", "--cpu-workers", "2", "--quiet", "--no-progress"]
                    # Both formats accept arbitrary output filenames. No output
                    # may replace a different file or the manifest it came from.
                    foreign = work / "private backup"
                    foreign.write_bytes(b"preserve this file\n")
                    for raw in (False, True):
                        form = row.replace("gplot-v2", "raw-v2") if raw else row
                        collision = work / "collision.tsv"
                        target = work / "new member.tsv"
                        collision.write_text(f'{form} {json.dumps(str(work), ensure_ascii=False)} "{target.name}"\n',
                                             encoding="utf-8")
                        run([binary, "batch", str(collision), *common])
                        before = target.stat()
                        run([binary, "batch", str(collision), "--resume", *common, "--max-host-ram", "1"])
                        assert target.stat().st_mtime_ns == before.st_mtime_ns
                        target.unlink()
                        for target in (foreign, collision, job):
                            collision.write_text(f'{form} {json.dumps(str(target.parent), ensure_ascii=False)} '
                                                 f'{json.dumps(target.name)}\n', encoding="utf-8")
                            contents = target.read_bytes()
                            for resume in ([], ["--resume"]):
                                code = run([binary, "batch", str(collision), *common, *resume], check=False).returncode
                                assert code == (2 if target == collision else 3) and target.read_bytes() == contents
                        if not windows:
                            alias = work / "manifest-link"
                            os.link(collision, alias)
                            collision.write_text(f'{form} {json.dumps(str(work), ensure_ascii=False)} "{alias.name}"\n',
                                                 encoding="utf-8")
                            contents = collision.read_bytes()
                            assert run([binary, "batch", str(collision), *common], check=False).returncode == 2
                            assert alias.read_bytes() == contents == collision.read_bytes()
                            alias.unlink()
                    assert run(command + ["--max-host-ram", "1"], check=False).returncode != 0
                    diagnostic = run(command + ["--sycl-cpu-test", "on", "--max-host-ram", "1G"], check=False)
                    log.flush()
                    assert diagnostic.returncode == 2 and "Use the native CPU plotter" in (
                        out / "check.log").read_text(encoding="utf-8")
                    assert not list(work.glob("*.gplot"))
                    # These private group files block publication after admission.
                    # Whichever worker claims the first row must see a writer failure.
                    for name in names[:2]:
                        (work / (name + ".partial")).write_bytes(b"pending group")
                    failed = run(command + ["--no-continue-on-error"], check=False)
                    assert failed.returncode == 3 and not failed.stdout.strip(), failed
                    assert not any((work / name).exists() for name in names[2:])
                    continued = run(command + ["--continue-on-error", "--max-host-ram", "256M"], check=False)
                    assert continued.returncode == 3
                    assert {p.name for p in work.glob("*.gplot") if p.is_file()} == set(names[2:])
                    assert all((work / (name + ".partial")).read_bytes() == b"pending group" for name in names[:2])
                    run([binary, "verify", str(work / names[-1]), "--full", "--trials", "100",
                         "--config", os.devnull])
                    assert not list(work.glob("*.partial.*"))
                    print(f"{label} CPU batch: RAM cap and stop/continue after publication failure passed")

                    mixed = work / "mixed.tsv"
                    rows = [(18, 2, "ab" * 32), (20, 3, "cd" * 32), (18, 2, "ef" * 32)]
                    mixed.write_text("".join(
                        f'{k} {strength} 0 0 gplot-v2 {group_id} {memo} '
                        f'{json.dumps(str(work), ensure_ascii=False)} mixed-{i}.gplot\n'
                        for i, (k, strength, group_id) in enumerate(rows)), encoding="utf-8")
                    mixed_paths = [work / f"mixed-{i}.gplot" for i in range(len(rows))]
                    command = [binary, "batch", str(mixed), *common, "--max-host-ram", "min"]
                    run(command)
                    assert set(work.glob("mixed-*.gplot")) == set(mixed_paths)
                    for (k, strength, group_id), plot in zip(rows, mixed_paths):
                        reference = work / ("ref-" + plot.name)
                        run([binary, "test", str(k), group_id, str(strength), "0", "0", "-m", memo,
                             "-o", str(work), "-N", reference.name, "--config", os.devnull])
                        assert filecmp.cmp(plot, reference, shallow=False), plot
                        run([binary, "verify", str(plot), "--full", "--trials", "100", "--config", os.devnull])
                    print(f"{label} mixed CPU batch: all three rows match their single-row references")
                    # Skip nonadjacent rows without renumbering the pending
                    # work; budget and callbacks apply once to each original row.
                    mixed_paths[1].unlink()
                    resumed = subprocess.run([binary, "batch", str(mixed), "--resume", "--config", os.devnull,
                        "--devices", "cpu", "--cpu-workers", "1", "--verbose", "--progress"],
                        capture_output=True, text=True, encoding="utf-8", check=True, timeout=180)
                    assert "skipping plot 0:" in resumed.stderr and "skipping plot 2:" in resumed.stderr
                    assert "plot 1 done:" in resumed.stderr
                    assert "plot 3/3 done (100.0%, 2 skipped," in resumed.stderr

                    for label_order, sizes in (("middle", (18, 22, 18)), ("first", (22, 22, 18)), ("last", (18, 18, 22))):
                        files = [work / f"{label_order}-{i}.gplot" for i in range(len(sizes))]
                        mixed.write_text("".join(f'{k} 2 0 0 gplot-v2 {"ab" * 32} {memo} '
                            f'{json.dumps(str(work), ensure_ascii=False)} {path.name}\n' for k, path in zip(sizes, files)),
                            encoding="utf-8")
                        args = [binary, "batch", str(mixed), "--config", os.devnull, "--devices", "cpu",
                                "--cpu-workers", "1", "--max-host-ram", "165M", "--progress"]
                        assert run(args, check=False).returncode == 2
                        assert [path.exists() for path in files] == [i < sizes.index(22) for i in range(len(files))]
                        continued = subprocess.run([*args, "--resume", "--continue-on-error"], capture_output=True,
                            text=True, encoding="utf-8", timeout=180)
                        assert continued.returncode == 3 and f"failed {sizes.count(22)}" in continued.stderr, continued
                        for i, (k, path) in enumerate(zip(sizes, files)):
                            if k == 22:
                                assert f"plot {i} FAILED ({path.name})" in continued.stderr and not path.exists()
                            else:
                                assert filecmp.cmp(path, mixed_paths[0], shallow=False)
                    print(f"{label} mixed CPU admission: refused rows retained their indices and runnable rows completed")

                if windows:
                    bench = out / "benchmark é"
                    result = run([binary, "bench", "--config", os.devnull, "-k", "18", "-n", "1",
                                  "--warmup", "0", "--cpu", "--cpu-workers", "1", "--keep",
                                  "--compute-only", "--json", "-o", str(bench)])
                    passes = [row["label"] for row in json.loads(result.stdout)["passes"]]
                    assert passes in (["end-to-end", "compute+cache"], ["end-to-end", "ramdisk"]), passes
                    log.flush()
                    output = (out / "check.log").read_text(encoding="utf-8")
                    kept = [line.removeprefix("[bench] kept ") for line in output.splitlines()
                            if line.startswith("[bench] kept ")]
                    assert len(kept) == (2 if passes[1] == "compute+cache" else 1), kept
                    assert {Path(p) for p in kept} == set(bench.glob("*.gplot"))
                    if passes[1] == "compute+cache":
                        assert "disk overhead unavailable" in output
                    print(f"Windows benchmark {passes[1]} and retained Unicode paths passed")
    finally:
        if allocated_console:
            kernel.FreeConsole()


if __name__ == "__main__":
    for cancel_signal in ([signal.CTRL_BREAK_EVENT] if os.name == "nt"
                          else [signal.SIGINT, signal.SIGTERM]):
        main(cancel_signal)
