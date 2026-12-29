#!/usr/bin/env python3
"""Check process cancellation and durable recovery with real CPU plots."""
import argparse
import ctypes
import errno
import filecmp
import hashlib
import json
import os
from pathlib import Path
import queue
import re
import runpy
import shlex
import shutil
import signal
import stat
import subprocess
import sys
import tempfile
import threading
import time

fixtures = runpy.run_path(str(Path(__file__).with_name("group_fixtures.py")))
inspection_path = fixtures["inspection_path"]


def output_entries(directory):
    entries = set(directory.iterdir())
    lock = directory / ".xchplot2.directory.lock"
    if os.name == "nt" and lock in entries:
        fixtures["check_directory_lock"](lock)
        entries.remove(lock)
    return entries


def check_public_plot_names(binary, root, farmer):
    parent = root / "unrelated parent"
    parent.mkdir()
    (parent / ".xchplot2").mkdir()
    directory = parent / "named plots"
    directory.mkdir()
    seed = "a5" * 32
    config = ["--config", os.devnull]
    cpu = ["--devices", "cpu", "--compute", "off", "--quiet", *config]

    def run(*args, code=0, error=None, cwd=None):
        result = subprocess.run([str(binary), *map(str, args)], capture_output=True, text=True,
                                encoding="utf-8", timeout=90, cwd=cwd)
        assert result.returncode == code, (args, result)
        if error is not None:
            assert error in result.stderr, result
        return result.stdout.strip()

    def plot(collection, *args):
        return run("plot", "-k", 18, "-f", farmer, "-p", farmer, "-S", seed, "-o", directory,
                   "--collection", collection, *cpu, *args)

    original = Path(plot(0))
    group = original.read_bytes()[5:37].hex()
    assert original.name == f"plot-k18-{group}.gplot"
    other = Path(plot(7))
    assert re.fullmatch(f"gplot-{group}-s02-m007-x00001-" + r"\d{4}(?:-\d{2}){4}\.gplot", other.name)
    assert other.read_bytes()[41] == 7 and original.read_bytes()[41] == 0
    group_file = Path(plot(7, "--group-members", 2, "--workers", 1, "-M", "512M"))
    assert re.fullmatch(f"gplot-{group}-s02-m007-x00002-" + r"\d{4}(?:-\d{2}){4}\.gplot", group_file.name)
    assert int.from_bytes(group_file.read_bytes()[39:41], "little") == 2
    sample = json.loads(run("verify", group_file, "--devices", "cpu", "--full", "--json", *config))
    assert sample["status"] == "verified" and sample["trials"] == 100
    assert sample["members_sampled"] == sample["member_count"] == 2
    assert sample["quality_chains"] == sample["full_proofs_validated"] >= 2 * sample["min_full_proofs_per_member"] > 0

    # The directory itself can exceed MAX_PATH, independently of the name
    # of the plot inside it. Check the scan and its next incremental lookup.
    deep = root / ("d" * 130) / ("e" * 130)
    inspection_path(deep).mkdir(parents=True)
    shutil.copyfile(group_file, inspection_path(deep / "two.gplot"))
    checks = json.loads(run("doctor", deep, "--no-live", "--json", *config))["checks"]
    storage, = (item for item in checks if item["name"] == "Storage")
    assert storage["status"] != "error" and deep.name in storage["detail"], storage
    history = root / "deep cache"
    history.mkdir()
    scan = ["verify", deep, "--recursive", "--incremental", history, "--json", "--devices", "cpu", *config]
    first = json.loads(run(*scan))
    repeat = json.loads(run(*scan))
    assert first["verified"] == 1 and first["inventory_status"] == "recorded", first
    assert repeat["cached"] == 1 and repeat["inventory_status"] == "compared", repeat

    # Repeat the seeded job using an earlier recorded publication minute.
    other_job, = (p for p in directory.glob("xchplot2-job-*.tsv") if other.name in p.read_text(encoding="utf-8"))
    previous = other.with_name(other.name[:-22] + "2000-01-02-03-04.gplot")
    previous_saved = other_job.read_bytes().replace(other.name.encode(), previous.name.encode())
    other_job.write_bytes(previous_saved)
    other.rename(previous)
    assert Path(plot(7)) == previous and other_job.read_bytes() == previous_saved
    other = previous

    # A saved job's basename is a locator. Retain old manifests and recover
    # its actual public file even when another collection occupies that name.
    manifest, = (p for p in directory.glob("xchplot2-job-*.tsv") if original.name in p.read_text(encoding="utf-8"))
    old_name = "plot-k18-" + hashlib.sha256(bytes.fromhex(group) + bytes(3)).hexdigest() + ".gplot"
    saved = manifest.read_bytes().replace(original.name.encode(), old_name.encode())
    manifest.write_bytes(saved)
    renamed = directory / "arbitrary public name"
    original.rename(renamed)
    decoy = directory / old_name
    shutil.copyfile(other, decoy)
    before = {p: (p.stat().st_ino, p.stat().st_mtime_ns, hashlib.sha256(p.read_bytes()).digest())
              for p in (renamed, other, decoy)}
    assert Path(plot(0, "--resume", "--manifest", manifest)) == renamed
    run("batch", manifest, "--resume", *cpu)
    assert manifest.read_bytes() == saved and not original.exists()
    assert all((p.stat().st_ino, p.stat().st_mtime_ns, hashlib.sha256(p.read_bytes()).digest()) == held
               for p, held in before.items())
    run("verify", renamed, "--full", "--trials", 100, *config)
    run("verify", original, *config, code=2, error="Plot file not found:")
    run("verify", directory, *config, code=2, error="Expected a regular plot file:")
    damaged = parent / "truncated.gplot"
    damaged.write_bytes(b"PoS2")
    run("verify", damaged, *config, code=2, error="truncated plot header/chunk layout")
    scan = parent / "farm scan"
    cache = parent / "verification history"
    cache.mkdir()
    (scan / "disk").mkdir(parents=True)
    first = scan / "disk" / "renamed.gplot"
    second = scan / "next.GPLOT"
    shutil.copyfile(renamed, first)
    shutil.copyfile(other, second)
    (scan / "ignored.gplot.partial").write_bytes(b"PoS2")
    hidden = scan / ".xchplot2" / "work"
    hidden.mkdir(parents=True)
    (hidden / "unpublished.gplot").write_bytes(b"PoS2")
    for root in (hidden.parent, hidden):
        run("verify", root, "--recursive", *config, code=2, error="private xchplot2 workspace")
    if os.name != "nt":
        loop = scan / "disk" / "loop"
        loop.symlink_to(scan, target_is_directory=True)
        linked_cache = parent / "linked cache"
        linked_cache.symlink_to(cache, target_is_directory=True)
        for suffix in ("", "/", "/."):
            run("verify", str(loop) + suffix, "--recursive", *config, code=2, error="verify --recursive needs a directory")
            run("verify", scan, "--recursive", "--incremental", str(linked_cache) + suffix,
                *config, code=2, error="--incremental needs an existing private directory")

    def check_scan(*args, code=0, cwd=None):
        target = scan if cwd is None else scan.relative_to(cwd)
        return json.loads(run("verify", target, "--recursive", "--json", "--devices", "cpu",
                              "--incremental", cache, *args, *config, code=code, cwd=cwd))

    def check_unavailable_cache():
        unavailable = check_scan(code=4)
        assert unavailable["history_error"] and unavailable["inventory_status"] == "unavailable", unavailable
        assert not unavailable["verified"] and not unavailable["cached"] and not unavailable["failed"], unavailable
        problem, = unavailable["results"]
        assert problem["status"] == "history-unavailable" and Path(problem["path"]) == cache

    initial = check_scan()
    assert initial["verified"] == 2 and initial["inventory_status"] == "recorded"
    assert all(r["members_sampled"] == r["member_count"] == 1 for r in initial["results"])
    repeat = check_scan()
    assert repeat["cached"] == 2 and repeat["inventory_status"] == "compared"
    offline_cache = cache.rename(parent / "offline cache")
    check_unavailable_cache()
    assert not cache.exists()
    offline_cache.rename(cache)
    inventory, = cache.glob("members-v1-*")
    # A private cache can be inside the tree. Its own new records must
    # not be mistaken for plots arriving during verification.
    nested = scan / "cache"
    nested.mkdir()
    for trials in (120, 121):
        fresh = json.loads(run("verify", scan, "--recursive", "--incremental", nested,
                               "--json", "--devices", "cpu", "--trials", trials, *config))
        assert fresh["verified"] == 2 and not fresh["inconclusive"], fresh
    if os.name != "nt":
        mode = stat.S_IMODE(cache.stat().st_mode)
        try:
            cache.chmod(0o500)
            if not os.access(cache, os.W_OK):
                readonly = check_scan("--trials", 132)
                assert readonly["verified"] == 2 and readonly["inventory_status"] == "compared"
                warning, = [row for row in readonly["results"] if row["status"] == "cache-write-failed"]
                assert Path(warning["path"]) == cache and "free space" in warning["detail"], warning
        finally:
            cache.chmod(mode)
    if os.name != "nt":
        # Being able to stat the directory does not imply that the history
        # can be looked up or opened. Neither failure should start a scan.
        for blocked, access in ((cache, os.X_OK), (inventory, os.R_OK)):
            mode = stat.S_IMODE(blocked.stat().st_mode)
            try:
                blocked.chmod(0)
                if not os.access(blocked, access):
                    check_unavailable_cache()
            finally:
                blocked.chmod(mode)
    dotted = json.loads(run("verify", str(scan) + "/.", "--recursive", "--json",
                            "--incremental", str(cache) + "/", *config))
    assert dotted["cached"] == 2 and dotted["inventory_status"] == "compared", dotted
    run("verify", scan, "--recursive", "--incremental", cache, *config, error="0 missing members")
    assert check_scan("--idle-only")["cached"] == 2
    run("verify", first, "--idle-only", *config, code=1, error="requires --recursive")
    assert check_scan("--no-incremental")["verified"] == 2
    checks = parent / "checks.toml"
    checks.write_text("[verify]\nrecursive = true\nincremental = " + json.dumps(cache.as_posix(), ensure_ascii=False) + "\n", encoding="utf-8")
    fresh = json.loads(run("verify", scan, "--config", checks, "--json", "--no-incremental"))
    assert fresh["verified"] == 2 and not fresh["cached"] and fresh["inventory_status"] == "disabled", fresh
    single = json.loads(run("verify", first, "--config", checks, "--json", "--no-recursive"))
    assert single["status"] == "verified" and "results" not in single
    inventory_bytes = inventory.read_bytes()
    def replace_with_legacy_hint(path):
        data = path.read_bytes()[:36]
        old = path.with_name("v2-" + path.name[3:])
        old.write_bytes(data + hashlib.sha256(old.name.encode() + data).digest())
        path.unlink()
        return old

    # A legacy sample from a single file covered its one member.
    before_upgrade = next(cache.glob("v3-*"))
    legacy = replace_with_legacy_hint(before_upgrade)
    assert check_scan()["cached"] == 2 and not before_upgrade.exists()
    legacy.unlink()
    assert check_scan()["verified"] == 1
    saved_check = next(cache.glob("v3-*"))
    record = saved_check.read_bytes()
    saved_check.write_bytes(bytes([record[0] ^ 1]) + record[1:])
    repeated = check_scan()
    assert repeated["cached"] == repeated["verified"] == 1, repeated
    assert saved_check.read_bytes() == record and check_scan()["cached"] == 2
    saved_check.write_bytes(record[:42])
    assert check_scan()["verified"] == 1 and saved_check.read_bytes() == record
    assert check_scan()["cached"] == 2
    unrelated = b"x" * len(record)
    saved_check.write_bytes(unrelated)
    assert check_scan()["verified"] == 1 and saved_check.read_bytes() == unrelated
    if os.name != "nt":
        saved_check.write_bytes(record[:42])
        other_link = parent / "other check"
        os.link(saved_check, other_link)
        assert check_scan()["verified"] == 1 and saved_check.samefile(other_link)
        assert other_link.read_bytes() == record[:42]
        saved_check.unlink()
        saved_check.symlink_to(other_link)
        assert check_scan()["verified"] == 1 and saved_check.is_symlink()
        assert other_link.read_bytes() == record[:42]
        saved_check.unlink()
    assert not list(cache.glob("*.partial.*"))
    saved_check.write_bytes(record)
    assert check_scan("--full")["verified"] == 2
    assert check_scan("--full", "-n", 120)["verified"] == 2
    assert inventory.read_bytes() == inventory_bytes
    # Rename after the corruption checks. A rename can change ctime and
    # leave obsolete verification records alongside the two active ones.
    public = scan / ".xchplot2-farm"
    public.mkdir()
    moved = first.rename(public / first.name)
    relocated = check_scan()
    assert not relocated["missing_members"] and relocated["cached"] + relocated["verified"] == 2
    moved.rename(first)
    check_scan()
    # A scheduled scan can use another working directory. The same root
    # still has the same inventory and absolute last known locations.
    assert check_scan(cwd=parent)["cached"] == 2
    assert inventory.read_bytes() == inventory_bytes
    missing_disk = parent / "offline"
    first.parent.rename(missing_disk)
    for _ in range(2):
        absent = check_scan(code=2)
        assert absent["inventory_status"] == "compared", absent
        assert absent["missing"] == 1 and absent["failed"] == 0 and inventory.read_bytes() == inventory_bytes, absent
        assert any(row["status"] == "missing" and Path(row["path"]) == first for row in absent["results"]), absent
    duplicate = scan / "duplicate.gplot"
    shutil.copyfile(second, duplicate)
    overlap = check_scan(code=2)
    assert overlap["inventory_status"] == "compared" and overlap["duplicates"] == 1, overlap
    assert overlap["missing_members"] == 1 and inventory.read_bytes() == inventory_bytes, overlap
    assert any(row["status"] == "missing" and Path(row["path"]) == first for row in overlap["results"])
    duplicate.unlink()
    # A healthy drive keeps filling while the other drive is disconnected.
    # Growing a group adds members even though its basename has not changed.
    shutil.copyfile(group_file, second)
    assert check_scan(code=2)["missing"] == 1
    # Older results for a group gave no assurance that every member was sampled.
    group_hint, = (p for p in cache.glob("v3-*") if p.read_bytes()[34:36] == b"\x02\x00")
    old_group = replace_with_legacy_hint(group_hint)
    upgraded = check_scan(code=2)
    checked, = (r for r in upgraded["results"] if r["status"] == "verified")
    assert checked["members_sampled"] == checked["member_count"] == 2
    assert old_group.is_file() and group_hint.is_file() and check_scan(code=2)["cached"] == 1
    expanded = inventory.read_bytes()
    assert expanded != inventory_bytes
    shutil.copyfile(other, second)
    for _ in range(2):
        losses = check_scan(code=2)
        assert losses["missing"] == 2 and inventory.read_bytes() == expanded, losses
        assert losses["missing_members"] == 2, losses
        assert {Path(row["path"]) for row in losses["results"] if row["status"] == "missing"} == {first, second}
    missing_disk.rename(first.parent)
    first = first.rename(first.with_name("restored elsewhere.gplot"))
    remaining = check_scan(code=2)
    assert remaining["missing"] == 1 and any(row["status"] == "missing" and Path(row["path"]) == second
                                              for row in remaining["results"]), remaining
    row, = [r for r in remaining["results"] if r["status"] == "missing"]
    assert remaining["missing_members"] == 1 and len(row["member_zero_id"]) == 64, remaining
    assert row["missing_ranges"] == [{"first": 1, "count": 1}] and "Missing member 1 of " in row["detail"], row
    second.unlink()
    gone = check_scan(code=2)
    row, = [r for r in gone["results"] if r["status"] == "missing"]
    assert gone["missing"] == 1 and gone["missing_members"] == 2, gone
    assert row["missing_ranges"] == [{"first": 0, "count": 2}] and "Missing members 0-1 of " in row["detail"], row
    shutil.copyfile(group_file, second)
    recovered = check_scan()
    assert recovered["missing"] == recovered["missing_members"] == 0, recovered
    # A recovered prefix can move to another drive before the remaining
    # member has returned. Remember both locations if it goes missing again.
    second.unlink()
    recovered_part = first.parent / "recovered.gplot"
    shutil.copyfile(other, recovered_part)
    assert check_scan(code=2)["missing_members"] == 1
    recovered_part.unlink()
    gone = check_scan(code=2)
    missing_paths = {Path(r["path"]): r["missing_ranges"] for r in gone["results"] if r["status"] == "missing"}
    assert missing_paths == {recovered_part: [{"first": 0, "count": 1}], second: [{"first": 1, "count": 1}]}, gone
    shutil.copyfile(group_file, second)
    assert check_scan()["missing_members"] == 0
    restored = inventory.read_bytes()
    assert restored != inventory_bytes
    inventory.write_bytes(restored[:64])
    check_unavailable_cache()
    assert inventory.read_bytes() == restored[:64]
    inventory.write_bytes(restored[:-1])
    damaged_inventory = check_scan(code=4)
    assert damaged_inventory["inventory_status"] == "unavailable"
    assert damaged_inventory["history_error"] and not damaged_inventory["missing"] and inventory.read_bytes() == restored[:-1]
    inventory.write_bytes(restored)
    # The reader cannot decide whether a different header version is
    # damaged. Continue the scan, keeping the last complete inventory.
    for magic in (b"PoS2", b"pos2"):
        foreign = magic + b"\xff" + renamed.read_bytes()[5:]
        first.write_bytes(foreign)
        result = json.loads(run("verify", first, "--json", *config, code=4, error="Keep the file"))
        assert result["status"] == "unsupported-format" and "version 255" in result["detail"]
        mixed = check_scan(code=4)
        assert mixed["inventory_status"] == "partial" and mixed["unconfirmed_members"] == 1
        assert mixed["inconclusive"] == mixed["cached"] == 1 and not mixed["failed"]
        assert any(row["status"] == "unsupported-format" and Path(row["path"]) == first for row in mixed["results"])
        assert inventory.read_bytes() == restored and first.read_bytes() == foreign
    shutil.copyfile(other, scan / "overlap.gplot")
    shutil.copyfile(damaged, first)
    batch = check_scan(code=2)
    assert batch["inventory_status"] == "partial" and batch["missing_members"] == 0, batch
    assert batch["unconfirmed_members"] == 1, batch
    uncertain, = [row for row in batch["results"] if row["status"] == "unconfirmed"]
    assert Path(uncertain["path"]) == first and "missing_ranges" not in uncertain, uncertain
    assert uncertain["unconfirmed_ranges"] == [{"first": 0, "count": 1}], uncertain
    run("verify", scan, "--recursive", "--incremental", cache, *config, code=2, error="1 unconfirmed member")
    assert batch["duplicates"] == batch["failed"] == batch["cached"] == 1, batch
    assert len(batch["results"]) == 4 and not batch["interrupted"] and inventory.read_bytes() == restored
    run("verify", renamed, "--incremental", cache, *config, code=1, error="requires --recursive")
    assert json.loads(run("verify", damaged, "--json", *config, code=2))["status"] == "failed"
    run("verify", cache, "--recursive", *config, code=4, error="No .gplot")
    empty = json.loads(run("verify", cache, "--recursive", "--incremental", cache, "--json", *config, code=4))
    assert empty["inventory_status"] == "empty"
    scratch = parent / "bounded scratch"
    bounded = parent / "bounded output"
    scratch.mkdir()
    bounded.mkdir()
    limited = ["plot", "-k", 18, "-f", farmer, "-p", farmer, "-S", seed, "-o", bounded,
               "--group-members", 3, "--temp-dir", scratch, *cpu]
    automatic = Path(run(*limited, "--scratch-write-limit", 0))
    assert automatic.is_file() and not output_entries(scratch)
    external = [*limited, "--collection", 2, "--construction", "external"]
    run(*external, "--scratch-write-limit", 1, code=2, error="--scratch-write-limit")
    assert list(bounded.glob("*.gplot")) == [automatic] and not output_entries(scratch)
    resumed = Path(run(*external, "--resume", "--scratch-write-limit", "100MiB"))
    assert resumed != automatic and resumed.is_file() and not output_entries(scratch)
    run("verify", resumed, "--full", "--devices", "cpu", *config)
    # With the seed the CLI can also reconstruct a missing private manifest.
    # The newly recorded locator may already have been renamed on disk.
    backup = manifest.rename(parent / "saved private manifest")
    assert Path(plot(0, "--resume")) == renamed and not original.exists()
    assert manifest.exists() and backup.read_bytes() == saved
    manifest.unlink()
    backup.rename(manifest)
    if os.name == "nt":
        # A writable handle on an actual group must still inhibit discovery.
        with renamed.open("r+b"):
            run("batch", manifest, "--resume", *cpu, code=2, error=str(renamed))
            assert not original.exists() and hashlib.sha256(renamed.read_bytes()).digest() == before[renamed][2]
            # An independent missing row can proceed alongside the open group
            # and a redirected diagnostic whose opening text resembles the magic.
            independent = directory / "independent group"
            single = parent / "independent.tsv"
            single.write_text(f'18 2 0 0 gplot-v2 {"db" * 32} {"00" * 112} '
                              f'{json.dumps(str(directory), ensure_ascii=False)} "{independent.name}"\n', encoding="utf-8")
            with (directory / "active.log").open("w", encoding="utf-8") as log:
                log.write("PoS2 diagnostic output\n" * 4)
                log.flush()
                run("batch", single, "--resume", *cpu)
            assert independent.read_bytes()[5:37].hex() == "db" * 32
            run("verify", independent, "--full", "--trials", 100, *config)
        run("batch", manifest, "--resume", *cpu)
    if os.name == "posix" and os.geteuid() != 0:
        closed = directory / "unreadable folder"
        closed.mkdir()
        hidden = renamed.rename(closed / "unknown name")
        closed.chmod(0)
        try:
            run("batch", manifest, "--resume", *cpu, code=2, error="restore read access")
        finally:
            closed.chmod(0o700)
            hidden.rename(renamed)
    duplicate = directory / "second matching public copy"
    shutil.copyfile(renamed, duplicate)
    run("batch", manifest, "--resume", *cpu, code=2)
    assert duplicate.read_bytes() == renamed.read_bytes() and manifest.read_bytes() == saved

    # Raw members carry their member index on disk, including nonzero
    # indices. Two names and the explicit caller override can coexist.
    members = []
    for index in (0, 1):
        raw = Path(run("test", 18, group, 2, index, 7, "--raw", "--no-gpu-all", "-o", directory, *config).removeprefix("Wrote: "))
        assert raw.name == f"plot-{group}-s02-m007-i{index:05d}.plot2"
        assert int.from_bytes(raw.read_bytes()[39:41], "little") == index
        members.append(raw)
    # Files in the parent are always checked before those in its subdirectory.
    for group_first in (False, True):
        overlap = parent / ("group first" if group_first else "members first")
        later = overlap / "later"
        later.mkdir(parents=True)
        combined = (overlap if group_first else later) / "group.gplot"
        shutil.copyfile(group_file, combined)
        expected = set()
        for member in members:
            copy = (later if group_first else overlap) / member.with_suffix(".gplot").name
            shutil.copyfile(member, copy)
            expected.add((copy, combined) if group_first else (combined, copy))
        report = json.loads(run("verify", overlap, "--recursive", "--json", *config, code=2))
        pairs = {(Path(r["path"]), Path(r["detail"])) for r in report["results"] if r["status"] == "duplicate"}
        assert pairs == expected and report["duplicates"] == len(expected) and not report["failed"], report
    custom = Path(run("test", 18, group, 2, 1, 7, "--raw", "--no-gpu-all", "-o", directory,
                      "--out-name", "caller chosen output", *config).removeprefix("Wrote: "))
    assert custom.name == "caller chosen output" and custom.read_bytes() == raw.read_bytes()
    # An empty memo and a nonzero raw member index can also look like a
    # damaged group header. Locate the actual group regardless of suffix.
    single = parent / "single.tsv"
    target = directory / "single.gplot"
    single.write_text(f'18 2 0 7 gplot-v2 {group} "" {json.dumps(str(directory), ensure_ascii=False)} {target.name}\n',
                      encoding="utf-8")
    run("batch", single, "--resume", *cpu)
    moved = target.rename(directory / "single.plot2")
    complete = moved.read_bytes()
    run("batch", single, "--resume", *cpu)
    if os.name == "nt":
        # A writable raw member still has a recognizable raw index.
        with raw.open("r+b"):
            run("batch", single, "--resume", *cpu)
    assert not target.exists() and moved.read_bytes() == complete and custom.read_bytes() == raw.read_bytes()
    # A changed group signature alone must not make its identity disappear.
    damaged = b"pos2" + complete[4:]
    moved.write_bytes(damaged)
    if os.name == "nt":
        with moved.open("r+b"):
            run("batch", single, "--resume", *cpu, code=2, error=str(moved))
            assert not target.exists() and moved.read_bytes() == damaged
    run("batch", single, "--resume", *cpu, code=2, error="unrecognized header")
    assert not target.exists() and moved.read_bytes() == damaged
    print("PASS official plot names, independent collections, saved and renamed outputs, misleading names and raw member indices")
    return group_file


def windows_filesystem(file):
    import msvcrt
    name = ctypes.create_unicode_buffer(32)
    handle = ctypes.c_void_p(msvcrt.get_osfhandle(file.fileno()))
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    if kernel.GetVolumeInformationByHandleW(handle, None, 0, None, None, None, name, len(name)):
        return name.value
    assert ctypes.get_last_error() in (1, 50, 87)
    return ""


def windows_legacy_file_id(file):
    import msvcrt
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    handle = ctypes.c_void_p(msvcrt.get_osfhandle(file.fileno()))
    file_id = ctypes.create_string_buffer(24)  # FILE_ID_INFO
    if kernel.GetFileInformationByHandleEx(handle, 18, file_id, len(file_id)):
        return False
    assert ctypes.get_last_error() in (1, 50, 87)
    return True


def check_verify_interruption(binary, plot, cancel_signal):
    def interrupt_sample(target):
        verifier = subprocess.Popen([binary, "verify", *target, "--trials", "1000000", "--progress",
            "--json", "--config", os.devnull], stderr=subprocess.PIPE, stdout=subprocess.PIPE, text=True, encoding="utf-8",
            creationflags=subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0)
        started = queue.Queue()
        messages = []

        def read_verifier():
            # Wait for the open file's member count, not the earlier announcement.
            with verifier.stderr as stream:
                for line in stream:
                    messages.append(line)
                    if line.startswith("[verify] 0/1000000 trials "):
                        started.put(True)
            started.put(False)

        reader = threading.Thread(target=read_verifier)
        reader.start()
        try:
            assert started.get(timeout=30), "".join(messages)
            time.sleep(0.25)
            verifier.send_signal(cancel_signal)
            verifier.wait(timeout=30)
        finally:
            if verifier.poll() is None:
                verifier.kill()
                verifier.wait()
            reader.join()
        detail = "".join(messages)
        assert verifier.returncode == 4 and "[verify] OK" not in detail, detail
        with verifier.stdout as stream:
            report = json.load(stream)
        if "--recursive" in target:
            assert report["interrupted"] and not report["failed"] and not report["verified"], report
            report, = report["results"]
            assert report["trials"] < report["requested_trials"] == 1000000, report
        else:
            assert "[verify] interrupted" in detail, detail
            assert report["min_full_proofs_per_member"] == report["full_proofs_validated"], report
        assert report["status"] == "interrupted" and report["member_count"] == 1, report
        return report

    with tempfile.TemporaryDirectory() as folder:
        directory = Path(folder)
        cache = directory / "cache"
        cache.mkdir()
        member = directory / "one.gplot"
        shutil.copyfile(plot, member)
        for sample in ([], ["--full"]):
            interrupt_sample([plot, *sample])
            row = interrupt_sample([directory, "--recursive", "--incremental", cache, *sample])
            assert Path(row["path"]) == member and not list(cache.iterdir()), row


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
    assert process.returncode == 4 and "Wrote:" not in stdout and not output_entries(destination), (stdout, stderr)


def publication_sync_environment(out):
    # Installed-build tests have a C compiler. The archive smoke suite also
    # runs on machines without one.
    if not sys.platform.startswith("linux") or not shutil.which("cc"):
        return
    library = out / "publication-sync.so"
    source = r"""
#define _GNU_SOURCE
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <linux/magic.h>
#include <pthread.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <sys/statfs.h>
#include <sys/syscall.h>
#include <sys/xattr.h>
#include <unistd.h>

static _Thread_local int synced_for_close = -1;

int fallocate(int fd, int mode, off_t offset, off_t bytes)
{
    const char *directory = getenv("GROUP_QUOTA");
    if (directory && mode == FALLOC_FL_KEEP_SIZE) {
        char link[64], path[4096];
        snprintf(link, sizeof(link), "/proc/self/fd/%d", fd);
        ssize_t length = readlink(link, path, sizeof(path) - 1);
        if (length >= 0) {
            path[length] = 0;
            if (!strncmp(path, directory, strlen(directory)) && path[strlen(directory)] == '/') {
                errno = EDQUOT;
                return -1;
            }
        }
    }
    int (*original)(int, int, off_t, off_t) = dlsym(RTLD_NEXT, "fallocate");
    return original(fd, mode, offset, bytes);
}

int renameat2(int from, const char *old, int to, const char *name, unsigned flags)
{
    const char *parent = getenv("NO_GROUP_RENAME");
    if (parent && (flags & RENAME_NOREPLACE) && !strncmp(name, parent, strlen(parent)) &&
        name[strlen(parent)] == '/') {
        const char *leaf = strrchr(old, '/');
        if (leaf && (!strncmp(leaf, "/.xchplot2-index-", 17) || !strncmp(leaf, "/.partial.", 10) ||
                     !strncmp(leaf, "/plot.partial.", 14))) {
            errno = EOPNOTSUPP;
            return -1;
        }
    }
    return syscall(SYS_renameat2, from, old, to, name, flags);
}

int fsetxattr(int fd, const char *name, const void *value, size_t size, int flags)
{
    if (getenv("NO_GROUP_RECEIPT") && !strcmp(name, "user.xchplot2.group-move")) {
        errno = EOPNOTSUPP;
        return -1;
    }
    return syscall(SYS_fsetxattr, fd, name, value, size, flags);
}

int unlinkat(int dir, const char *name, int flags)
{
    const char *boundary = getenv("STOP_MARKER_UNLINK");
    struct stat held;
    int marker = boundary && !flags && !strncmp(name, ".partial.", 9) &&
        !fstatat(dir, name, &held, AT_SYMLINK_NOFOLLOW) && held.st_nlink == 2 && held.st_size > 0;
    if (marker && !strcmp(boundary, "before")) _exit(86);
    if (marker && !strcmp(boundary, "error")) { errno = EIO; return -1; }
    int result = syscall(SYS_unlinkat, dir, name, flags);
    if (marker && !result && !strcmp(boundary, "after")) _exit(86);
    return result;
}

static int named_plot(int fd, const char *path)
{
    struct stat held, named;
    return path && !fstat(fd, &held) && !stat(path, &named) &&
        held.st_dev == named.st_dev && held.st_ino == named.st_ino;
}

ssize_t read(int fd, void *data, size_t count)
{
    if (named_plot(fd, getenv("VERIFY_INTERRUPT_INDEX")) && lseek(fd, 0, SEEK_CUR) > 4096) {
        unsetenv("VERIFY_INTERRUPT_INDEX");
        raise(SIGINT);
    }
    // Replace the name after the reader opens the original group.
    const char *plot = getenv("VERIFY_REPLACE");
    if (named_plot(fd, plot) && !lseek(fd, 0, SEEK_CUR)) {
        const char *directory = getenv("VERIFY_DIRECTORY");
        const char *history = getenv("VERIFY_HISTORY");
        if (history) {
            if (rename(history, getenv("VERIFY_ARRIVAL"))) _exit(90);
            unsetenv("VERIFY_REPLACE");
        } else if (directory) {
            if (rename(directory, getenv("VERIFY_ARRIVAL")) || mkdir(directory, 0700)) _exit(90);
            unsetenv("VERIFY_REPLACE");
        } else if (rename(getenv("VERIFY_ARRIVAL"), plot)) _exit(90);
    }
    // Keep the identity readable. Fail a group index or raw chunk length.
    if (named_plot(fd, getenv("RESUME_READ_FAULT")) && lseek(fd, 0, SEEK_CUR) > 4096) {
        errno = EIO;
        return -1;
    }
    return syscall(SYS_read, fd, data, count);
}

int fstatfs(int fd, struct statfs *info)
{
    int result = syscall(SYS_fstatfs, fd, info);
    if (!result && named_plot(fd, getenv("NFS_REPAIR_PLOT"))) info->f_type = NFS_SUPER_MAGIC;
    return result;
}

int flock(int fd, int operation)
{
    if ((operation & LOCK_EX) && named_plot(fd, getenv("NFS_REPAIR_PLOT"))) {
        if ((fcntl(fd, F_GETFL) & O_ACCMODE) != O_RDWR) { errno = EBADF; return -1; }
        fprintf(stderr, "observed writable NFS plot lock\n");
        if (getenv("NFS_LOCK_FAIL")) { errno = ENOLCK; return -1; }
    }
    const char *parent = getenv("FARM_OUTPUT_RACE");
    struct stat held, directory;
    if (parent && (operation & LOCK_EX) && !fstat(fd, &held) && S_ISDIR(held.st_mode) &&
        !stat(parent, &directory) && held.st_dev == directory.st_dev && held.st_ino == directory.st_ino) {
        const char *source = getenv("FARM_OUTPUT_RACE_SOURCE");
        if (source) {
            if (renameat(AT_FDCWD, source, fd, "operator archive")) _exit(90);
            return syscall(SYS_flock, fd, operation);
        }
        int out = openat(fd, "grow-group-00000000000000000000.gplot", O_CREAT | O_EXCL | O_WRONLY, 0600);
        static const char contents[] = "competing output";
        if (out < 0 || write(out, contents, sizeof(contents) - 1) != sizeof(contents) - 1 || close(out)) _exit(90);
    }
    return syscall(SYS_flock, fd, operation);
}

int pthread_create(pthread_t *thread, const pthread_attr_t *attr, void *(*fn)(void *), void *arg)
{
    static unsigned attempt;
    const char *fail = getenv("BATCH_THREAD_REFUSAL");
    if (fail && syscall(SYS_gettid) == getpid()) {
        fprintf(stderr, "batch thread attempt %u\n", ++attempt);
        const unsigned long first = strtoul(fail, NULL, 10);
        if (attempt == first || (first && attempt > first && getenv("BATCH_THREAD_PERSISTENT")))
            return getenv("BATCH_THREAD_DENIED") ? EPERM : EAGAIN;
    }
    int (*original)(pthread_t *, const pthread_attr_t *, void *(*)(void *), void *) = dlsym(RTLD_NEXT, "pthread_create");
    return original(thread, attr, fn, arg);
}

int fsync(int fd)
{
    struct stat directory, held, plot;
    if (getenv("VERIFY_INTERRUPT_HISTORY") && !fstat(fd, &held) && S_ISREG(held.st_mode)) {
        int result = syscall(SYS_fsync, fd);
        unsetenv("VERIFY_INTERRUPT_HISTORY");
        raise(SIGINT);
        return result;
    }
    const char *parent = getenv("SYNC_DIRECTORY"), *path = getenv("SYNC_PLOT");
    if (!parent || !path || fstat(fd, &held) || !S_ISDIR(held.st_mode) ||
        stat(parent, &directory) || directory.st_dev != held.st_dev || directory.st_ino != held.st_ino)
        return syscall(SYS_fsync, fd);
    int present = stat(path, &plot);
    if (getenv("SYNC_ABSENT") ? (!present || errno != ENOENT) : (present || !S_ISREG(plot.st_mode)))
        return syscall(SYS_fsync, fd);
    static const char marker[] = "observed plot directory sync\n";
    (void)write(STDERR_FILENO, marker, sizeof(marker) - 1);
    const char *arrival = getenv("SYNC_ARRIVAL");
    if (arrival && access(arrival, F_OK) == 0) {
        int result = syscall(SYS_fsync, fd);
        if (!result && rename(arrival, getenv("SYNC_NEW_PLOT"))) _exit(90);
        return result;
    }
    if (getenv("SYNC_FAIL")) { errno = EIO; return -1; }
    int result = syscall(SYS_fsync, fd);
    if (!result && getenv("SYNC_FAIL_CLOSE")) synced_for_close = fd;
    return result;
}

int close(int fd)
{
    int result = syscall(SYS_close, fd);
    if (fd == synced_for_close) {
        synced_for_close = -1;
        if (!result) { errno = EIO; return -1; }
    }
    return result;
}

int syncfs(int fd)
{
    if (getenv("SYNCFS_FAIL")) { errno = EIO; return -1; }
    return syscall(SYS_syncfs, fd);
}

size_t fwrite(const void *data, size_t size, size_t count, FILE *stream)
{
    const char *directory = getenv("BENCH_WRITE_FAULT"), *fault = getenv("BENCH_WRITE_ERRNO");
    if (directory && fault && size && count) {
        char fd[64], path[4096];
        snprintf(fd, sizeof(fd), "/proc/self/fd/%d", fileno(stream));
        ssize_t length = readlink(fd, path, sizeof(path) - 1);
        if (length > 0) {
            path[length] = 0;
            size_t prefix = strlen(directory);
            if (!strncmp(path, directory, prefix) && !strncmp(path + prefix, "/.partial.", 10)) {
                errno = atoi(fault);
                return 0;
            }
        }
    }
    size_t (*original)(const void *, size_t, size_t, FILE *) = dlsym(RTLD_NEXT, "fwrite");
    return original(data, size, count, stream);
}

int remove(const char *path)
{
    const char *directory = getenv("BENCH_REMOVE_FAULT");
    if (directory && !strncmp(path, directory, strlen(directory)) &&
        !strncmp(path + strlen(directory), "/bench-", 7)) { errno = EROFS; return -1; }
    int (*original)(const char *) = dlsym(RTLD_NEXT, "remove");
    return original(path);
}
"""
    subprocess.run(["cc", "-shared", "-fPIC", "-x", "c", "-", "-o", library, "-ldl"],
                   input=source, text=True, check=True, capture_output=True)
    # LD_PRELOAD splits paths at spaces. The suite deliberately uses a
    # destination with spaces and non-ASCII characters.
    return dict(LD_PRELOAD=library.name, LD_LIBRARY_PATH=str(out) +
                (os.pathsep + os.environ["LD_LIBRARY_PATH"] if os.environ.get("LD_LIBRARY_PATH") else ""))


def check_verify_move(binary, out, source, other, probe):
    # The outer directory has already been enumerated when the reader
    # opens the anchor. Move a plot from the unvisited child into it.
    root = out / "moving plots"
    middle = root / "first"
    last = middle / "last"
    last.mkdir(parents=True)
    anchor = middle / "anchor.gplot"
    before, after = last / "moving.gplot", root / "arrived.gplot"
    shutil.copyfile(source, anchor)
    shutil.copyfile(other, before)
    cache = out / "moving cache"
    cache.mkdir()
    scan = [binary, "verify", root, "--recursive", "--incremental", cache, "--devices", "cpu",
            "--config", os.devnull, "--json"]
    subprocess.run(scan, check=True, capture_output=True, timeout=90)
    history, = cache.glob("members-v1-*")
    saved = history.read_bytes()
    # Also exercise filesystems with coarse directory timestamps.
    for directory in (root, last):
        os.utime(directory, (1_500_000_000, 1_500_000_000))
    result = subprocess.run([*scan, "--trials", "121"], capture_output=True, timeout=90,
                            env=dict(probe, VERIFY_REPLACE=str(anchor), VERIFY_HISTORY=str(before),
                                     VERIFY_ARRIVAL=str(after)))
    report = json.loads(result.stdout)
    assert result.returncode == 4 and report["inventory_status"] == "partial", report
    assert report["unconfirmed_members"] == 1 and not report["missing_members"] and not report["failed"], report
    assert history.read_bytes() == saved and after.is_file() and not before.exists()
    report = json.loads(subprocess.run(scan, check=True, capture_output=True, timeout=90).stdout)
    assert report["verified"] + report["cached"] == 2 and not report["missing_members"], report


def check_verify_index_interruption(binary, out, grouped, probe):
    directory = out / "interrupted group"
    directory.mkdir()
    plot = directory / "two.gplot"
    shutil.copyfile(grouped, plot)
    for target in ([plot], [directory, "--recursive"]):
        result = subprocess.run([binary, "verify", *target, "--devices", "cpu", "--config", os.devnull, "--json"],
                                env=dict(probe, VERIFY_INTERRUPT_INDEX=str(plot)), timeout=90,
                                capture_output=True, text=True, encoding="utf-8")
        assert result.returncode == 4, result
        report = json.loads(result.stdout)
        if "--recursive" in target:
            assert report["interrupted"] and not report["failed"], report
            report, = report["results"]
        assert report["status"] == "interrupted" and not report["trials"] and report["member_count"] == 2, report


def check_verify_replacement(binary, out, source, probe):
    directory = out / "verification replacement"
    directory.mkdir()
    cache = out / "verification cache"
    cache.mkdir()
    plot = directory / "sample.gplot"
    # Keep the competing file out of the live directory enumeration. Its
    # removal would make the report depend on readdir order.
    arrival = out / "incoming"
    env = dict(probe, VERIFY_REPLACE=str(plot), VERIFY_ARRIVAL=str(arrival))
    for recursive in (False, True):
        shutil.copyfile(source, plot)
        arrival.write_bytes(b"PoS2")
        target = [directory, "--recursive", "--incremental", cache] if recursive else [plot]
        result = subprocess.run([binary, "verify", *target, "--config", os.devnull, "--devices", "cpu", "--json"],
                                env=env, capture_output=True, text=True, encoding="utf-8", timeout=90)
        assert result.returncode == 2 and plot.read_bytes() == b"PoS2", result
        report = json.loads(result.stdout)
        if recursive:
            assert report["failed"] == 1 and not report["verified"] and not list(cache.iterdir()), report
            report, = report["results"]
        assert report["status"] == "failed" and "Plot changed while checking it" in report["detail"], report

    # Changing the cache must not redirect writes. Losing the scan root
    # invalidates the walk even when no persistent cache is requested.
    for changed in (cache, directory):
        shutil.copyfile(source, plot)
        target = [directory, "--recursive"]
        if changed == cache:
            target.extend(["--incremental", cache])
        result = subprocess.run([binary, "verify", *target, "--config", os.devnull, "--devices", "cpu", "--json"],
                                env=dict(env, VERIFY_DIRECTORY=str(changed), VERIFY_ARRIVAL=str(changed) + ".old"),
                                capture_output=True, text=True, encoding="utf-8", timeout=90)
        report = json.loads(result.stdout)
        assert not list(changed.iterdir()), report
        if changed == cache:
            assert result.returncode == 4 and report["verified"] == 1 and not report["failed"], report
            assert report["history_error"] and report["inventory_status"] == "unavailable", report
        else:
            assert result.returncode == 2 and any(Path(row["path"]) == directory and row["status"] == "failed"
                                                 for row in report["results"]), report

    # Only publication of a changed inventory needs a directory barrier.
    shutil.copyfile(source, plot)
    failure = dict(probe, SYNC_DIRECTORY=str(cache), SYNC_PLOT=str(plot), SYNC_FAIL="1")
    scan = [binary, "verify", directory, "--recursive", "--incremental", cache, "--config", os.devnull, "--json"]
    result = subprocess.run(scan, env=failure, capture_output=True, text=True, encoding="utf-8", timeout=90)
    report = json.loads(result.stdout)
    assert result.returncode == 4 and report["history_error"] and not report["failed"], report
    assert report["inventory_status"] == "unavailable" and report["verified"] == 1, report
    assert any(r["status"] == "history-unavailable" and "sync verification history directory" in r["detail"]
               for r in report["results"]), report
    repeat = subprocess.run([*scan, "--trials", "120"], env=failure, capture_output=True, text=True,
                            encoding="utf-8", timeout=90)
    report = json.loads(repeat.stdout)
    assert repeat.returncode == 0 and report["verified"] == 1 and report["inventory_status"] == "compared", report
    assert "observed plot directory sync" not in repeat.stderr and plot.read_bytes() == source.read_bytes()

    # Stop after the new inventory was flushed but before it becomes current.
    history, = cache.glob("members-v1-*")
    previous = history.read_bytes()
    renamed = plot.rename(directory / "new name.gplot")
    stopped = subprocess.run(scan, env=dict(probe, VERIFY_INTERRUPT_HISTORY="1"), capture_output=True,
                             text=True, encoding="utf-8", timeout=90)
    report = json.loads(stopped.stdout)
    assert stopped.returncode == 4 and report["interrupted"] and report["inventory_status"] == "skipped", report
    assert not report["history_error"] and history.read_bytes() == previous and not list(cache.glob("*.partial.*"))
    renamed.rename(plot)

    # A history file that disappears mid-scan must not silently turn this
    # into an initial scan and publish a new baseline.
    moved = subprocess.run([*scan, "--trials", "121"], env=dict(env, VERIFY_HISTORY=str(history)),
                           capture_output=True, text=True, encoding="utf-8", timeout=90)
    report = json.loads(moved.stdout)
    assert moved.returncode == 4 and report["history_error"] and not report["failed"], report
    assert not history.exists() and arrival.read_bytes() == previous


def check_batch_helper_startup(binary, out, probe):
    # A single row runs on the caller even when several NUMA nodes are available.
    for fmt in ("gplot-v2", "raw-v2"):
        manifest = out / f"helper-{fmt}.tsv"
        manifest.write_text(f'18 2 0 0 {fmt} {"ab" * 32} {"00" * 112} . member\n', encoding="utf-8")

        def run(refusal, denied=False):
            directory = out / f"helper-{fmt}-{refusal}{'-denied' if denied else ''}"
            directory.mkdir()
            env = dict(probe, BATCH_THREAD_REFUSAL=refusal, BATCH_THREAD_PERSISTENT="1")
            if denied:
                env["BATCH_THREAD_DENIED"] = "1"
            result = subprocess.run([binary, "batch", manifest, "--config", os.devnull, "--compute", "off",
                                     "--devices", "cpu", "--no-progress", "--verbose"], env=env, cwd=directory,
                                    capture_output=True, text=True, encoding="utf-8", timeout=90)
            return result, directory / "member"

        healthy, expected = run("0")
        writer, generating, cpu = healthy.stderr.partition("[batch:cpu] generating ")
        assert healthy.returncode == 0 and expected.is_file() and generating, healthy
        assert "batch thread attempt " in writer, healthy
        # Exercise an empty and a partially started pool or CPU team when
        # available. A one-lane CPU grant needs no generation helpers.
        for output, code in ((writer, 2), (cpu, 3)):
            attempts = re.findall(r"batch thread attempt (\d+)", output)[:2]
            if not attempts:
                continue
            for attempt in attempts:
                reduced, plot = run(attempt)
                assert reduced.returncode == 0 and f"batch thread attempt {attempt}\n" in reduced.stderr, reduced
                assert filecmp.cmp(plot, expected, shallow=False), reduced
            failed, plot = run(attempts[-1], denied=True)
            assert failed.returncode == code and os.strerror(errno.EPERM) in failed.stderr and not plot.exists(), failed
    print("CPU and writer thread limits preserved both plot formats", flush=True)


def check_bench_helper_startup(binary, out, probe):
    # Fit one worker even on a multi-node host. Find the first helper for
    # each team in the disk pass without assuming a fixed writer pool size.
    args = [binary, "bench", "--config", os.devnull, "-k", "20", "-n", "1", "--warmup", "0",
            "--devices", "cpu", "--cpu-workers", "1", "-M", "256M", "--no-progress",
            "--phase-timing", "on", "--compute-only", "-o", out]

    def run(refusal, *extra):
        result = subprocess.run([*args, *extra], env=dict(probe, BATCH_THREAD_REFUSAL=refusal),
                                capture_output=True, text=True, encoding="utf-8", timeout=90)
        assert result.returncode == 0 and result.stderr.count("[cpu-tables]") == 2, result
        return result.stderr

    healthy = run("0", "--verbose")
    disk = healthy.partition("[bench] steady-state:")[0]
    _, generating, cpu = disk.partition("[batch:cpu] generating ")
    generation, timed, sorting = cpu.partition("[cpu-tables]")
    assert generating and timed, healthy
    for phase in (generation, sorting):
        helper = re.search(r"batch thread attempt (\d+)", phase)
        if not helper:  # A one-lane grant needs no helpers.
            continue
        # Refuse only one helper, leaving the RAM pass unaffected. The
        # comparison must also work without verbose or JSON stage timing.
        reduced = run(helper[1])
        assert f"batch thread attempt {helper[1]}\n" in reduced and "disk overhead unavailable" in reduced, reduced
        if phase == generation:
            lanes = re.findall(r"\[cpu-tables\] .*lanes=(\d+)", reduced)
            assert lanes[0] == "1" and int(lanes[1]) > 1, reduced


def check_batch_thread_startup(binary, out, probe):
    manifest = out / "worker-team.tsv"
    manifest.write_text("".join(f'18 2 0 0 gplot-v2 {bytes([i + 1] * 32).hex()} {"00" * 112} . m{i}.gplot\n'
                                for i in range(3)), encoding="utf-8")

    def run(refusal, denied=False):
        directory = out / f"worker-team-{refusal}{'-denied' if denied else ''}"
        directory.mkdir()
        env = dict(probe, BATCH_THREAD_REFUSAL=str(refusal), BATCH_THREAD_PERSISTENT="1")
        if denied:
            env["BATCH_THREAD_DENIED"] = "1"
        result = subprocess.run([binary, "batch", manifest, "--config", os.devnull, "--compute", "off",
                                 "--devices", "cpu", "--cpu-workers", "2", "--no-progress", "--verbose"],
                                env=env, cwd=directory,
                                capture_output=True, text=True, encoding="utf-8", timeout=90)
        return result, sorted(directory.glob("*.gplot"))

    healthy, plots = run(0)
    assert healthy.returncode == 0 and len(plots) == 3, healthy
    # The compression pool starts before the batch team. Discover its size
    # on this machine, and exercise the first and second team arrivals.
    _, multi, startup = healthy.stderr.partition("[batch] multi-device:")
    if not multi:  # CPU admission may allow only one worker.
        return
    attempts = [line.split()[-1] for line in startup.splitlines() if line.startswith("batch thread attempt ")]
    assert len(attempts) >= 2, healthy
    for attempt in attempts[:2]:
        reduced, retried = run(attempt)
        assert reduced.returncode == 0 and "Continuing with one CPU worker" in reduced.stderr, reduced
        assert len(retried) == len(plots) and all(filecmp.cmp(a, b, shallow=False)
                                                  for a, b in zip(plots, retried)), reduced
        failed, outputs = run(attempt, denied=True)
        assert failed.returncode == 2 and f"batch thread attempt {attempt}\n" in failed.stderr, failed
        assert os.strerror(errno.EPERM) in failed.stderr and not outputs, failed
    print("Batch worker startup recovered from a thread limit and stopped safely on other errors", flush=True)


def check_fill_thread_startup(binary, out, farmer, probe):
    def run(construction, refusal, denied=False):
        farm = out / f"fill-threads-{construction}-{refusal}{'-denied' if denied else ''}"
        farm.mkdir()
        env = dict(probe, BATCH_THREAD_REFUSAL=str(refusal), BATCH_THREAD_PERSISTENT="1")
        if denied:
            env["BATCH_THREAD_DENIED"] = "1"
        result = subprocess.run([binary, "fill", "--directory-only", farm, "--config", os.devnull, "--compute", "off",
                                 "--devices", "cpu", "--workers", "2", "-M", "512M", "-k", "18",
                                 "-f", farmer, "--pool-ph", "42" * 32, "-S", "ab" * 32,
                                 "--group-members", "3", "--max-groups", "1", "--max-total-members", "3",
                                 "--capacity-bytes", "128M", "--leave-free", "0", "--destination-temp", "off",
                                 "--construction", construction, "--window-bytes", "64K", "--checkpoint-bytes", "64K",
                                 "--no-progress", "--verbose"], env=env, capture_output=True, text=True, timeout=90)
        return result, list(farm.glob("*.gplot"))

    healthy, expected = run("incremental", 0)
    assert healthy.returncode == 0 and len(expected) == 1, healthy
    # The owner and progress reporter start first. The last three main-thread
    # launches before generation are two codec helpers and the drive writer.
    startup, generating, _ = healthy.stderr.partition("generating cpu member")
    attempts = [line.split()[-1] for line in startup.splitlines() if line.startswith("batch thread attempt ")]
    assert generating and len(attempts) >= 3, healthy
    for construction, refusals in (("incremental", attempts[-3:]), ("merged", attempts[-3:-2])):
        for refusal in refusals:
            reduced, outputs = run(construction, refusal)
            assert reduced.returncode == 0 and f"batch thread attempt {refusal}\n" in reduced.stderr, reduced
            assert len(outputs) == 1 and filecmp.cmp(outputs[0], expected[0], shallow=False), reduced
    for refusal in attempts[-2:]:
        failed, outputs = run("incremental", refusal, denied=True)
        assert failed.returncode == 2 and os.strerror(errno.EPERM) in failed.stderr and not outputs, failed
    print("Thread-limited fill preserved incremental and merged group bytes", flush=True)


def check_publication_sync(binary, out, farmer, probe):
    bench = out / "bench cleanup"
    bench.mkdir()
    unrelated = bench / "unrelated"
    unrelated.write_bytes(b"preserve")
    command = [binary, "bench", "--config", os.devnull, "--devices", "cpu", "--cpu-workers", "1",
               "--warmup", "0", "-k", "18", "-n", "1", "-o", bench, "--no-progress", "--json"]
    for keep in ([], ["--keep"]):
        failed = subprocess.run([*command, *keep], env=dict(probe, SYNC_DIRECTORY=str(bench), SYNC_PLOT=str(unrelated), SYNC_FAIL="1"),
                                capture_output=True, text=True, timeout=90)
        assert failed.returncode == 2 and not failed.stdout and "plot publication directory" in failed.stderr, failed
        assert list(bench.iterdir()) == [unrelated] and unrelated.read_bytes() == b"preserve"
    for error in (errno.ENOSPC, errno.EDQUOT):
        failed = subprocess.run(command, env=dict(probe, BENCH_WRITE_FAULT=str(bench), BENCH_WRITE_ERRNO=str(error)),
                                capture_output=True, text=True, timeout=90)
        assert failed.returncode == 2 and not failed.stdout and os.strerror(error) in failed.stderr, failed
        assert str(bench / ".partial.") in failed.stderr and list(bench.iterdir()) == [unrelated]
    failed = subprocess.run(command, env=dict(probe, BENCH_REMOVE_FAULT=str(bench)), capture_output=True, text=True, timeout=90)
    retained, = bench.glob("bench-*.gplot")
    assert failed.returncode == 2 and not failed.stdout and "cannot remove " + str(retained) in failed.stderr, failed
    assert unrelated.read_bytes() == b"preserve"
    def stamp(path):
        info = path.stat()
        return (info.st_ino, info.st_mtime_ns, hashlib.sha256(path.read_bytes()).digest())
    marker = "observed plot directory sync"
    for fmt in ("gplot-v2", "raw-v2", "gplot-v2-grouped"):
        directory = out / fmt
        directory.mkdir()
        plot = directory / "member"
        manifest = out / (fmt + ".tsv")  # manifest persistence cannot flush the plot directory
        def row(name):
            tail = " 1" if fmt == "gplot-v2-grouped" else ""
            return f'18 2 0 0 {fmt} {"ab" * 32} {"00" * 112} {json.dumps(str(directory), ensure_ascii=False)} "{name}"{tail}\n'
        env = dict(probe, SYNC_DIRECTORY=str(directory), SYNC_PLOT=str(plot))
        faulty = dict(env, SYNC_FAIL="1")
        batch = [binary, "batch", str(manifest), "--config", os.devnull, "--devices", "cpu", "--compute", "off", "--no-progress"]
        if fmt == "gplot-v2-grouped":
            batch.extend(["--destination-temp", "off"])
        def run(environment, resume=True):
            return subprocess.run([*batch, *(["--resume"] if resume else [])], env=environment, capture_output=True,
                                  text=True, encoding="utf-8", timeout=90)
        close_plot = directory / "late-close"
        late_close = dict(env, SYNC_PLOT=str(close_plot), SYNC_FAIL_CLOSE="1")
        for target, fault, operation in ((plot, faulty, "sync"), (close_plot, late_close, "close")):
            manifest.write_text(row(target.name), encoding="utf-8")
            for resume in (False, True):
                failed = run(fault, resume)
                assert failed.returncode != 0 and marker in failed.stderr and not failed.stdout, failed
                assert str(directory) in failed.stderr and "publication directory" in failed.stderr, failed
                assert operation + " " in failed.stderr, failed
                assert "skipped 1" not in failed.stderr and "new durable members" not in failed.stderr, failed
                if not resume:
                    saved = stamp(target)
                assert stamp(target) == saved
            if target == plot and fmt != "gplot-v2-grouped":
                # Preserve the format, identity and memo but damage the payload.
                with plot.open("r+b") as stream:
                    stream.truncate(plot.stat().st_size - 1)
                damaged = stamp(plot)
                nfs = dict(env, NFS_REPAIR_PLOT=str(plot))
                failed = run(dict(nfs, NFS_LOCK_FAIL="1"))
                assert failed.returncode == 3 and "lock plot destination for replacement" in failed.stderr, failed
                assert "already in use" not in failed.stderr and stamp(plot) == damaged
                repaired = run(nfs)
                assert repaired.returncode == 0 and "observed writable NFS plot lock" in repaired.stderr, repaired
                assert stamp(plot)[2] == saved[2]
        # All of these names preceded the same barrier. Preserve their files
        # and pay for only one directory sync on a fully completed resume.
        siblings = [directory / f"member-{i}" for i in range(4)]
        for path in siblings:
            shutil.copyfile(plot, path)
        manifest.write_text("".join(row(p.name) for p in [plot, *siblings]), encoding="utf-8")
        before = [stamp(p) for p in [plot, *siblings]]
        healthy = run(env)
        assert healthy.returncode == 0 and healthy.stderr.count(marker) == 1 and "skipped 5" in healthy.stderr, healthy
        assert [stamp(p) for p in [plot, *siblings]] == before
        if fmt != "gplot-v2-grouped":
            # Read errors must not turn a complete file into a repair job.
            unreadable = dict(env, RESUME_READ_FAULT=str(plot))
            checked = subprocess.run([binary, "verify", plot, "--config", os.devnull, "--json"], env=unreadable,
                                     capture_output=True, text=True, encoding="utf-8", timeout=90)
            problem = json.loads(checked.stdout)
            assert checked.returncode == 2 and problem["status"] == "failed", problem
            assert "Cannot read plot " + str(plot) in problem["detail"] and "truncated" not in problem["detail"], problem
            failed = run(unreadable)
            assert failed.returncode == 3 and "Cannot read plot for resume: " + str(plot) in failed.stderr, failed
            failed = run(dict(env, RESUME_READ_FAULT=str(siblings[-1])))
            assert failed.returncode == 3 and failed.stderr.count(marker) == 1 and "skipped 4" in failed.stderr, failed
            assert "Cannot read plot for resume: " + str(siblings[-1]) in failed.stderr, failed
            failed = subprocess.run([*batch, "--resume", "--continue-on-error"], env=unreadable,
                                    capture_output=True, text=True, timeout=90)
            assert failed.returncode == 3 and "skipped 4" in failed.stderr and str(plot) in failed.stderr, failed
            assert [stamp(p) for p in [plot, *siblings]] == before
            failed = subprocess.run([*batch, "--resume", "--continue-on-error"], env=faulty,
                                    capture_output=True, text=True, timeout=90)
            assert failed.returncode == 3 and failed.stderr.count(marker) == 1 and not failed.stdout, failed
        # Publish a matching pending row after the first directory sync.
        # Group ownership rejects the exchange. An ordinary worker that can
        # reuse the new file cannot inherit the earlier snapshot's barrier.
        arrival = directory / "incoming"
        siblings[-1].rename(arrival)
        if fmt != "gplot-v2-grouped":
            failed = run(dict(env, SYNC_ARRIVAL=str(arrival), SYNC_NEW_PLOT=str(siblings[-1]),
                              RESUME_READ_FAULT=str(siblings[-1])))
            assert failed.returncode == 3 and "skipped 4" in failed.stderr, failed
            assert "Cannot read plot for resume: " + str(siblings[-1]) in failed.stderr and stamp(siblings[-1]) == before[-1], failed
            siblings[-1].rename(arrival)
        failed = run(dict(faulty, SYNC_ARRIVAL=str(arrival), SYNC_NEW_PLOT=str(siblings[-1])))
        if fmt == "gplot-v2-grouped":
            assert failed.returncode == 2 and not failed.stdout, failed
            assert str(siblings[-1]) in failed.stderr and "move any unrelated file aside" in failed.stderr, failed
        else:
            assert failed.returncode == 3 and failed.stderr.count(marker) == 2 and "skipped 4" in failed.stderr, failed
        assert stamp(siblings[-1]) == before[-1]
        assert run(env).returncode == 0
        if fmt == "gplot-v2-grouped":
            # A full-length name is published from a separate private
            # directory. The public name survives a failed source-dir sync.
            name = "p" * (os.pathconf(directory, "PC_NAME_MAX") - len(".gplot")) + ".gplot"
            long_plot = directory / name
            private = directory / f".xchplot2-work-{os.geteuid()}" / name
            manifest.write_text(row(name), encoding="utf-8")
            env = dict(probe, SYNC_DIRECTORY=str(private), SYNC_PLOT=str(long_plot))
            faulty = dict(env, SYNC_FAIL="1")
            for resume in (False, True):
                failed = run(faulty, resume)
                assert failed.returncode != 0 and marker in failed.stderr and not failed.stdout, failed
                assert str(private) in failed.stderr and "publication directory" in failed.stderr, failed
                if not resume:
                    saved = stamp(long_plot)
                assert stamp(long_plot) == saved
            # The single-member file also matches an ordinary manifest.
            manifest.write_text(row(name).replace(fmt, "gplot-v2", 1).removesuffix(" 1\n") + "\n", encoding="utf-8")
            ordinary = subprocess.run([*batch[:-2], "--resume"], env=faulty, capture_output=True, text=True, timeout=90)
            assert ordinary.returncode == 3 and marker in ordinary.stderr and not ordinary.stdout, ordinary
            manifest.write_text(row(name), encoding="utf-8")
            healthy = run(env)
            assert healthy.returncode == 0 and healthy.stderr.count(marker) == 1 and stamp(long_plot) == saved, healthy
            if os.geteuid():
                legacy = directory / ".xchplot2-work"
                legacy.mkdir(mode=0)
                try:
                    manifest.write_text(row(name).replace(fmt, "gplot-v2", 1).removesuffix(" 1\n") + "\n", encoding="utf-8")
                    command = [*batch[:-2], "--resume"]
                    failed = subprocess.run(command, env=dict(probe, SYNCFS_FAIL="1"), capture_output=True, text=True, timeout=90)
                    assert failed.returncode == 3 and "sync filesystem for legacy group publication" in failed.stderr, failed
                    skipped = subprocess.run(command, env=probe, capture_output=True, text=True, timeout=90)
                    assert skipped.returncode == 0 and "skipped 1" in skipped.stderr and stamp(long_plot) == saved, skipped
                    refused = subprocess.run(batch[:-2], env=probe, capture_output=True, text=True, timeout=90)
                    assert refused.returncode and stamp(long_plot) == saved, refused
                finally:
                    legacy.chmod(0o700)
                    legacy.rmdir()
    # A resumed grow and a completed farm inherit the same published files.
    # A read-only farm preview does not acknowledge any new publication.
    runtime = ["--config", os.devnull, "--devices", "cpu", "--compute", "off", "--no-progress",
               "--destination-temp", "off", "--construction", "incremental", "-j", "1", "--window-bytes", "64K"]
    group = out / "gplot-v2-grouped" / "member"
    # A failed hide can leave only the private name. Its inode must stay
    # untouched as long as the filesystem still refuses the hide's barrier.
    growing = group.with_name("growing.gplot")
    partial = growing.with_name(growing.name + ".partial")
    growing.write_bytes(group.read_bytes())  # Growth requires unshared extents.
    before = stamp(growing)
    grow = [binary, "grow", growing, "--max-members", "2", *runtime]
    env = dict(probe, SYNC_DIRECTORY=str(growing.parent), SYNC_PLOT=str(partial), SYNC_FAIL="1")
    for attempt in range(2):
        failed = subprocess.run(grow, env=env, capture_output=True, text=True, timeout=90)
        assert failed.returncode != 0 and marker in failed.stderr and not growing.exists() and stamp(partial) == before, failed
    subprocess.run(grow, check=True, capture_output=True, timeout=90)
    assert not partial.exists() and growing.stat().st_ino == before[0]
    farm = out / "completed farm"
    farm.mkdir()
    fresh = subprocess.run([binary, "fill", "--directory-only", farm, *runtime, "-k", "18", "-f", farmer, "--pool-ph", "42" * 32,
                            "-S", "ab" * 32, "--group-members", "1", "--max-groups", "4", "--max-total-members", "4",
                            "--capacity-bytes", "32M", "--headroom-bytes", "0"], capture_output=True, check=True, timeout=90)
    plots = sorted(farm.glob("*.gplot"))
    assert len(plots) == 4, fresh
    for command, files in (([binary, "grow", group, "--max-members", "1", *runtime], [group]),
                           ([binary, "fill", farm, "--resume", *runtime], plots)):
        env = dict(probe, SYNC_DIRECTORY=str(files[0].parent), SYNC_PLOT=str(files[0]))
        faulty = dict(env, SYNC_FAIL="1")
        failed = subprocess.run(command, env=faulty, capture_output=True, text=True, timeout=90)
        assert failed.returncode != 0 and marker in failed.stderr and not failed.stdout, failed
        if files == plots:
            preview = subprocess.run([binary, "plan", farm, "--json", "--config", os.devnull], env=faulty,
                                     capture_output=True, text=True, timeout=90)
            assert preview.returncode == 0 and marker not in preview.stderr, preview
        before = [stamp(p) for p in files]
        healthy = subprocess.run(command, env=env, capture_output=True, text=True, timeout=90)
        assert healthy.returncode == 0 and healthy.stderr.count(marker) == 1, healthy
        assert set(healthy.stdout.splitlines()) == {str(p) for p in files} and [stamp(p) for p in files] == before
    print("Directory sync and close failures, concurrent publication and durable batch, grow and fill resume passed", flush=True)


def check_bench_interruption(binary, out, cancel_signal):
    for keep, pass_number, mutation in ((False, 1, None), (True, 1, None), (True, 2, None),
                                        (False, 1, "reuse"), (True, 1, "replace"), (True, 1, "rewrite")):
        destination = out / f"bench é-{keep}-{pass_number}-{mutation}"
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
        changed_output = mutation in ("replace", "rewrite")
        with path.open("w", encoding="utf-8") as log:
            process = subprocess.Popen(args, stdout=subprocess.PIPE, stderr=log, text=True, encoding="utf-8",
                creationflags=subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0)
            try:
                deadline = time.monotonic() + 90
                while path.read_text(encoding="utf-8", errors="replace").count(" plot 0 done: ") < pass_number:
                    assert process.poll() is None and time.monotonic() < deadline, path.read_text(encoding="utf-8")
                    time.sleep(0.01)
                if mutation:
                    name = next(line.rsplit(" done: ", 1)[1] for line in path.read_text(encoding="utf-8").splitlines()
                                if " done: bench-" in line)
                    changed = destination / name
                    marker = b"preserve changed file"
                    if mutation == "reuse":
                        # The completed temporary name is free before the next file
                        # finishes. A later occupant belongs to the caller.
                        with changed.open("xb") as plot:
                            plot.write(marker)
                    else:
                        before = changed.stat()
                    if mutation == "replace":
                        # A replacement may reuse a FAT directory slot as well as its size and write time.
                        changed.rename(out / "saved benchmark plot")
                        with changed.open("wb") as plot:
                            plot.write(marker)
                            plot.truncate(before.st_size)
                        os.utime(changed, ns=(before.st_atime_ns, before.st_mtime_ns))
                        after = changed.stat()
                        assert after.st_size == before.st_size and after.st_mtime_ns == before.st_mtime_ns
                    elif mutation == "rewrite":
                        with changed.open("rb") as plot:
                            prefix = plot.read(len(marker))
                            filesystem = windows_filesystem(plot) if os.name == "nt" else ""
                            guarded = os.name == "nt" and (filesystem not in ("NTFS", "ReFS") or windows_legacy_file_id(plot))
                        if guarded:
                            # First reproduce a natural equal-length edit with an unchanged FAT timestamp.
                            if filesystem in ("FAT", "FAT32"):
                                control = destination / "timestamp control"
                                for attempt in range(4):
                                    control.write_bytes(b"original")
                                    stamp = control.stat().st_mtime_ns
                                    with control.open("r+b") as unprotected:
                                        unprotected.write(b"modified")
                                    if control.stat().st_mtime_ns == stamp:
                                        break
                                assert control.stat().st_mtime_ns == stamp and control.read_bytes() == b"modified"
                                control.unlink()
                            kernel = ctypes.WinDLL("kernel32", use_last_error=True)
                            kernel.CreateFileW.restype = ctypes.c_void_p
                            writer = kernel.CreateFileW(str(changed), 0x40000000, 7, None, 3, 0, None)
                            if writer != ctypes.c_void_p(-1).value:
                                kernel.CloseHandle(ctypes.c_void_p(writer))
                                raise AssertionError("FAT benchmark admitted a writer to its published output")
                            assert ctypes.get_last_error() == 32  # ERROR_SHARING_VIOLATION
                            with changed.open("rb") as plot:
                                assert plot.read(len(marker)) == prefix
                            changed_output = False
                        else:
                            with changed.open("r+b") as plot:
                                plot.write(marker)
                            # Keep the integer second as well as the object and length.
                            offset = 100_000_000 if before.st_mtime_ns % 1_000_000_000 < 500_000_000 else -100_000_000
                            os.utime(changed, ns=(before.st_atime_ns, before.st_mtime_ns + offset))
                            after = changed.stat()
                            assert os.path.samestat(before, after) and after.st_size == before.st_size
                            assert after.st_mtime_ns == before.st_mtime_ns + offset
                process.send_signal(cancel_signal)
                stdout, _ = process.communicate(timeout=180)
            finally:
                if process.poll() is None:
                    process.kill()
                    process.wait()
        detail = path.read_text(encoding="utf-8")
        assert process.returncode == (2 if changed_output else 4) and not stdout and "[bench] interrupted after " in detail, detail
        assert "[bench] FAILED" not in detail and unrelated.read_bytes() == b"preserve", detail
        completed = [line.rsplit(" done: ", 1)[1] for line in detail.splitlines() if " done: bench-" in line]
        assert (pass_number - 1) * count < len(completed) < pass_number * count, completed
        expected = completed[:count] if pass_number == 2 and "compute+cache uses" not in detail else completed
        kept = [Path(line.removeprefix("[bench] kept ")) for line in detail.splitlines() if line.startswith("[bench] kept ")]
        expected_kept = {destination / name for name in expected if keep}
        if changed_output:
            expected_kept.remove(changed)
            assert "[bench] preserving changed output: " + str(changed) in detail, detail
        assert set(kept) == expected_kept, detail
        remaining = {unrelated, *kept}
        if changed_output or mutation == "reuse":
            with changed.open("rb") as plot:
                assert plot.read(len(marker)) == marker
            remaining.add(changed)
        assert output_entries(destination) == remaining, detail


def check_publication_paths(binary, out, row, common):
    directory = out / "publication paths"
    work = inspection_path(directory)
    work.mkdir()
    manifest = work / ("m" * 250)
    batch = [binary, "batch", str(directory / manifest.name), *common]

    def write_rows(fmt, outputs, members=1):
        form = row.replace("gplot-v2", fmt)
        tail = f" {members}" if fmt == "gplot-v2-grouped" else ""
        manifest.write_text("".join(f"{form} {json.dumps(str(directory / p.parent.relative_to(work)), ensure_ascii=False)} "
                                    f"{json.dumps(p.name, ensure_ascii=False)}{tail}\n" for p in outputs), encoding="utf-8")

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
                assert result.returncode == 2 and not result.stdout and output_entries(work) == {manifest}, result
        # The ordinary writer and raw-member writer can use a full filename
        # component even when an appended .partial would exceed the limit.
        if fmt != "gplot-v2-grouped":
            long_output = work / ("p" * 250)
            write_rows(fmt, [long_output])
            subprocess.run(batch, check=True, capture_output=True, timeout=90)
            stamp = long_output.stat().st_mtime_ns
            subprocess.run([*batch, "--resume", "--max-host-ram", "1"], check=True, capture_output=True, timeout=30)
            assert long_output.stat().st_mtime_ns == stamp and output_entries(work) == {manifest, long_output}
            subprocess.run([binary, "verify", str(directory / long_output.name), "--full", "--trials", "100",
                            "--config", os.devnull], check=True, capture_output=True, timeout=90)
            long_output.unlink()

    # Exercise the real group preflight, construction checkpoint, ordinary
    # replacement guard, and no-copy rename at the native component limit.
    group = "gplot-v2-grouped"
    grouped_batch = [*batch, "--destination-temp", "off", "--compute", "off"]
    workers = grouped_batch.index("--cpu-workers")
    del grouped_batch[workers:workers + 2]
    first, long_ascii = work / "first.gplot", work / ("g" * 244 + ".gplot")
    write_rows(group, [first, long_ascii], members=2)
    subprocess.run(grouped_batch, check=True, capture_output=True, timeout=90)
    assert first.read_bytes() == long_ascii.read_bytes()
    expected = hashlib.sha256(first.read_bytes()).digest()
    stamps = [p.stat().st_mtime_ns for p in (first, long_ascii)]
    subprocess.run([*grouped_batch, "--resume"], check=True, capture_output=True, timeout=60)
    assert stamps == [p.stat().st_mtime_ns for p in (first, long_ascii)]
    first.unlink()
    subprocess.run([*grouped_batch, "--resume"], check=True, capture_output=True, timeout=90)
    assert hashlib.sha256(first.read_bytes()).digest() == expected and long_ascii.stat().st_mtime_ns == stamps[1]
    first.unlink()

    nested = work / "renamed plots"
    nested.mkdir()
    renamed = long_ascii.rename(nested / "operator label")
    write_rows(group, [long_ascii], members=2)
    subprocess.run([*grouped_batch, "--resume"], check=True, capture_output=True, timeout=60)
    assert not long_ascii.exists() and renamed.stat().st_mtime_ns == stamps[1]
    reserved = work / "grow-farm.notes"
    write_rows(group, [reserved], members=2)
    protected = subprocess.run([*grouped_batch, "--resume"], capture_output=True, timeout=60)
    assert protected.returncode == 2 and b"reserved for farming job recovery" in protected.stderr and not reserved.exists()

    # This manual manifest requests both a farmable group and its raw member.
    # Only the farmable row can follow the completed group's new locator.
    raw = work / "assembly input"
    write_rows("gplot-v2", [first])
    farmable = manifest.read_text(encoding="utf-8")
    write_rows("raw-v2", [raw])
    mixed = farmable + manifest.read_text(encoding="utf-8")
    manifest.write_text(mixed, encoding="utf-8")
    subprocess.run([*batch, "--resume"], check=True, capture_output=True, timeout=90)
    raw_bytes = raw.read_bytes()
    assert raw_bytes.startswith(b"pos2") and not first.exists() and hashlib.sha256(renamed.read_bytes()).digest() == expected
    moved_raw = raw.rename(nested / "spare assembly input")
    subprocess.run([*batch, "--resume"], check=True, capture_output=True, timeout=90)
    assert raw.read_bytes() == moved_raw.read_bytes() == raw_bytes and not first.exists()
    # Reject a collision in the original rows even though the first group
    # could otherwise be located elsewhere.
    manifest.write_text(mixed.replace(f'"{raw.name}"', f'"{first.name}.partial"'), encoding="utf-8")
    conflict = subprocess.run([*batch, "--resume"], capture_output=True, timeout=60)
    assert conflict.returncode == 2 and not first.exists() and not first.with_name(first.name + ".partial").exists()
    assert renamed.stat().st_mtime_ns == stamps[1] and raw.read_bytes() == raw_bytes
    raw.unlink()
    shutil.rmtree(nested)

    limit = 255 if os.name == "nt" else os.pathconf(work, "PC_NAME_MAX")
    unit = 1 if os.name == "nt" else len("é".encode())
    count, extra = divmod(limit - len(".gplot"), unit)
    target = work / ("é" * count + "x" * extra + ".gplot")
    write_rows(group, [target], members=2)
    stopped = subprocess.run(grouped_batch, capture_output=True, timeout=90,
                             env=dict(os.environ, XCHPLOT2_GROW_FAILPOINT="publication-ready"))
    assert stopped.returncode == 86 and not target.exists(), stopped
    private, = work.glob(".xchplot2-work-*")
    checkpoint = private / target.name / "group.partial"
    before = checkpoint.stat()
    assert hashlib.sha256(checkpoint.read_bytes()).digest() == expected
    for fmt in ("gplot-v2", "raw-v2", group):
        for paths in ((target, checkpoint), (checkpoint, target), (checkpoint,)):
            write_rows(fmt, paths)
            refused = subprocess.run(batch, capture_output=True, timeout=60)
            assert refused.returncode == 2 and output_entries(work) == {manifest, private} and checkpoint.is_file(), refused
    for fmt in ("gplot-v2", "raw-v2"):
        # NTFS spellings of a hidden target still refer to the same private file.
        write_rows(fmt, [target.with_name(target.name.upper()) if os.name == "nt" else target])
        refused = subprocess.run(batch, capture_output=True, timeout=90)
        assert refused.returncode == 3 and b"Group construction is pending" in refused.stderr, refused
    write_rows(group, [target], members=2)
    subprocess.run([*grouped_batch, "--resume"], check=True, capture_output=True, timeout=90)
    assert output_entries(work) == {manifest, private, target} and not checkpoint.parent.exists()
    assert (target.stat().st_ino, target.stat().st_mtime_ns) == (before.st_ino, before.st_mtime_ns)
    assert hashlib.sha256(target.read_bytes()).digest() == expected


def check_manifest_owner(args, job):
    def resume(*extra):
        return subprocess.run([*args, "--resume", *extra], capture_output=True, text=True, encoding="utf-8", timeout=90)

    saved = job.read_bytes()
    try:
        job.write_bytes(b"invalid manifest\n")
        for options in ((), ("--manifest", job)):
            refused = resume(*options)
            assert refused.returncode == 2 and f"{job}: manifest line 1:" in refused.stderr, refused
    finally:
        job.write_bytes(saved)
    # A different manifest can stop discovery before the requested job is
    # identified. Keep both records intact and allow explicit selection.
    older = job.with_name("xchplot2-job-older.tsv")
    legacy = b'28 2 0 0 raw-v1 ' + b"bd" * 32 + b' "" . unused.plot2\n'
    # An elevated Windows process can create files owned by Administrators.
    # Discovery correctly ignores those. Start with a real user-owned job.
    with tempfile.TemporaryDirectory(dir=job.parent) as destination:
        other = args.copy()
        other[other.index("-o") + 1] = destination
        other[other.index("-n") + 1] = "1"
        subprocess.run([*other, "--manifest", older], check=True, capture_output=True, timeout=90)
    assert older.is_file()
    try:
        older.write_bytes(legacy)
        refused = resume()
        assert refused.returncode == 2 and not refused.stdout, refused
        assert f"{older}: manifest line 1:" in refused.stderr and "--manifest FILE" in refused.stderr, refused
        assert resume("--manifest", job).returncode == 0
        assert older.read_bytes() == legacy and job.read_bytes() == saved
    finally:
        older.unlink()
    if os.name != "posix":
        return
    if os.geteuid():
        mode = job.stat().st_mode & 0o777
        try:
            job.chmod(0)
            refused = resume()
            assert refused.returncode == 2 and "cannot open manifest" in refused.stderr, refused
        finally:
            job.chmod(mode)
        return
    foreign = job.with_name("xchplot2-job-other.tsv")
    try:
        foreign.write_bytes(b"invalid manifest\n")
        foreign.chmod(0o600)
        try:
            os.chown(foreign, 65534, -1)
        except OSError as error:
            if error.errno not in (errno.EPERM, errno.EINVAL, errno.ENOTSUP):
                raise
            return  # Some containers map only the test user.
        assert resume().returncode == 0
        assert resume("--manifest", foreign).returncode == 2
    finally:
        foreign.unlink()


def check_ordinary_gpu_recovery(binary, out, farmer):
    # Hide GPUs so the real admission boundary fails without resetting a device.
    directory = out / "farmer's $plots"
    directory.mkdir()
    env = dict(os.environ, ACPP_VISIBILITY_MASK="omp", CUDA_VISIBLE_DEVICES="",
               XDG_CONFIG_HOME=str(directory / "empty-config"))

    def run(*args, status=0):
        result = subprocess.run(args, env=env, text=True, capture_output=True, timeout=90)
        assert result.returncode == status, (args, result.stdout, result.stderr)
        return result

    native_cpu = ["--strategy", "work-queue", "--tier", "auto"]
    sycl = "--sycl-cpu-test" in run(binary, "batch", "--help-all").stdout
    if sycl:
        native_cpu += ["--sycl-cpu-test", "off"]

    def retry(failure, manifest, host_limit=("--max-host-ram", "536870912")):
        line, = (line for line in failure.stderr.splitlines() if "To resume this job on the CPU, run " in line)
        args = shlex.split(line.split(", run ", 1)[1])
        assert args == [str(binary), "batch", "--resume", "--devices", "cpu", *native_cpu, "--cpu-workers", "auto",
                        *host_limit, "--config", str(config), "--reserve-ram", "64M", "--", str(manifest)], args
        run(*args)

    config = out / "plot limits.toml"
    config.write_text('[defaults]\nk=18\ndevices="cpu"\n[compute]\nlend-when="idle"\n[plot]\nmax-vram="2G"\n', encoding="utf-8")
    run(binary, "devices", "--config", config)
    config.write_text("[defaults]\nk=invalid\n", encoding="utf-8")
    assert "invalid value for --k" in run(binary, "devices", "--config", config, status=1).stderr
    config.write_text('[plot]\nmax-vram="2G"\n[batch]\nvram-margin="128M"\n', encoding="utf-8")
    capped = out / "capped"
    capped.mkdir()
    limits = ["--config", config, "--devices", "cpu", "--max-host-ram", "8M", "--tier", "compact",
              "--reserve-ram", "256M", "--vram-margin", "64M", "--max-vram", "1G", "--host-guard", "off"]
    failed = run(binary, "plot", *limits, "-k", "18", "-n", "1", "-f", farmer, "--pool-ph", "42" * 32, "-o", capped, status=2)
    saved, = capped.glob("xchplot2-job-*.tsv")
    for failure in (failed, run(binary, "batch", *limits, saved, status=2)):
        line, = (line for line in failure.stderr.splitlines() if "To resume this job, run " in line)
        args = shlex.split(line.split(", run ", 1)[1])
        assert args[-2:] == ["--", str(saved)]
        for key, value in zip(limits[::2], limits[1::2]):
            assert args[args.index(key) + 1] == ("8388608" if key == "--max-host-ram" else str(value)), args
    defaults = '[batch]\ncpu-workers = "off"\nstrategy = "pipeline"\ntier = "pool"\n'
    if sycl:
        defaults += 'sycl-cpu-test = "on"\n'
    config.write_text(defaults, encoding="utf-8")
    # A malformed pipeline remains a usage error. A valid team whose devices
    # disappeared can resume the same job on the CPU without the GPU cap.
    pipeline = [binary, "batch", saved, "--config", config, "--tier", "auto", "--strategy", "pipeline",
                "--quiet", "--reserve-ram", "64M", "--max-vram", "1M", "--devices"]
    invalid = run(*pipeline, "gpu0", status=2)
    assert "requires 2 or 3 device ids" in invalid.stderr and "To resume this job, run " in invalid.stderr
    retry(run(*pipeline, "gpu0,gpu1", status=2), saved, host_limit=())
    assert len(list(capped.glob("*.gplot"))) == 1
    options = ["--config", config, "--compute", "off", "--quiet", "--max-host-ram", "512M", "--reserve-ram", "64M"]
    failure = run(binary, "plot", *options, "-k", "18", "-n", "2", "-f", farmer, "--pool-ph", "42" * 32,
                  "-o", directory, status=2)
    manifest, = directory.glob("xchplot2-job-*.tsv")
    assert not list(directory.glob("*.gplot"))
    retry(failure, manifest)
    first, second = sorted(directory.glob("*.gplot"))
    original = (first.stat().st_ino, first.stat().st_mtime_ns, first.read_bytes())
    missing = second.read_bytes()
    second.unlink()
    failure = run(binary, "batch", manifest, *options, *native_cpu, "--devices", "gpu", "--resume", "--continue-on-error", status=3)
    retry(failure, manifest)
    assert original == (first.stat().st_ino, first.stat().st_mtime_ns, first.read_bytes()) and second.read_bytes() == missing


def check_recovery(binary, scratch, cancel_signal):
    windows = os.name == "nt"
    label = "Windows Ctrl-Break" if windows else signal.Signals(cancel_signal).name
    # Public BLS12-381 generator; all keys and plots in this check are disposable.
    farmer = "97f1d3a73197d7942695638c4fa9ac0fc3688c4f9774b905a14e3a3f171bac586c55e83ff97a1aeffb3af00adb22c6bb"
    allocated_console = False
    if windows:
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        allocated_console = kernel.AllocConsole()
        if not allocated_console and ctypes.get_last_error() != 5:
            raise ctypes.WinError(ctypes.get_last_error())
    try:
        with tempfile.TemporaryDirectory(prefix="xchplot2 recovery é-", dir=inspection_path(scratch)) as directory:
            out = scratch / Path(directory).name
            # These checks exercise local CPU plotting with its ordinary defaults.
            os.environ["XDG_CONFIG_HOME"] = str(out / "empty-compute-settings")
            if sys.platform == "linux" and cancel_signal == signal.SIGINT:
                check_ordinary_gpu_recovery(binary, out, farmer)
            args = [binary, "plot", "--config", os.devnull, "-k", "22", "-n", "12",
                    "-f", farmer, "--pool-ph", "42" * 32, "-o", str(out),
                    "--devices", "cpu", "--cpu-workers", "2", "--quiet", "--no-progress"]
            with (out / "check.log").open("w", encoding="utf-8") as log:
                def run(command, check=True):
                    return subprocess.run(command, stdout=subprocess.PIPE, stderr=log, text=True,
                                          encoding="utf-8", check=check, timeout=180)

                process = subprocess.Popen(args, stdout=subprocess.PIPE, stderr=log, text=True,
                    encoding="utf-8", creationflags=subprocess.CREATE_NEW_PROCESS_GROUP if windows else 0)
                published = queue.Queue()
                paths = []

                def read_paths():
                    # A single read can buffer paths from both workers. Keep
                    # draining the same text stream after cancellation.
                    with process.stdout as stream:
                        for line in stream:
                            paths.append(line.rstrip("\n"))
                            if len(paths) == 1:
                                published.put(True)
                    published.put(False)

                reader = threading.Thread(target=read_paths)
                reader.start()
                try:
                    first = published.get(timeout=90)
                    log.flush()
                    assert first, ("No output was published before exit",
                                   (out / "check.log").read_text(encoding="utf-8"))
                    process.send_signal(cancel_signal)
                    process.wait(timeout=180)
                finally:
                    if process.poll() is None:
                        process.kill()
                        process.wait()
                    reader.join()
                assert process.returncode == 4 and 0 < len(paths) < 12, (process.returncode, paths)
                assert {Path(p) for p in paths} == set(out.glob("*.gplot")), paths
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
                readonly = None
                if windows:
                    # Confirm recovery still works with only read access to a
                    # completed plot on local NTFS's write-through namespace.
                    candidate = Path(paths[0])
                    with candidate.open("rb") as held:
                        fsname = windows_filesystem(held)
                    if fsname == "NTFS" and kernel.GetDriveTypeW(str(candidate.anchor)) != 4:
                        readonly = (candidate, candidate.stat().st_mode)
                        candidate.chmod(0o400)
                try:
                    result = run(args + ["--resume"])
                finally:
                    if readonly:
                        readonly[0].chmod(readonly[1])
                assert set(result.stdout.splitlines()) == expected
                assert job.read_bytes() == saved
                assert all(hashlib.sha256(Path(p).read_bytes()).hexdigest() == h for p, h in hashes.items())
                check_manifest_owner(args, job)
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
                check_verify_interruption(binary, failed, cancel_signal)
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
                    grouped = check_public_plot_names(binary, out, farmer)
                    check_publication_paths(binary, out, row, common)
                    preload = publication_sync_environment(out)
                    if preload:
                        probe = dict(os.environ, **preload)
                        one, two = pool_pk.glob("*.gplot")
                        check_verify_index_interruption(binary, out, grouped, probe)
                        check_verify_replacement(binary, out, one, probe)
                        check_verify_move(binary, out, one, two, probe)
                        check_batch_helper_startup(binary, out, probe)
                        check_bench_helper_startup(binary, out, probe)
                        check_batch_thread_startup(binary, out, probe)
                        check_fill_thread_startup(binary, out, farmer, probe)
                        check_publication_sync(binary, out, farmer, probe)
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
                    # Keep the occupied private job in a destination without
                    # any matching publications that resume could use.
                    other_job = work / "other private job.tsv"
                    shutil.copy2(job, other_job)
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
                        for target in (foreign, collision, other_job):
                            collision.write_text(f'{form} {json.dumps(str(target.parent), ensure_ascii=False)} '
                                                 f'{json.dumps(target.name)}\n', encoding="utf-8")
                            contents = target.read_bytes()
                            occupied = target.stat()
                            for resume in ([], ["--resume"]):
                                code = run([binary, "batch", str(collision), *common, *resume], check=False).returncode
                                assert code == (2 if target == collision else 3) and target.read_bytes() == contents
                                assert (target.stat().st_ino, target.stat().st_mtime_ns) == (occupied.st_ino, occupied.st_mtime_ns)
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
                    help_text = subprocess.check_output([binary, "--help-all", "--config", os.devnull],
                                                        stderr=subprocess.STDOUT, text=True, encoding="utf-8")
                    if "--sycl-cpu-test" in help_text:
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
                    command = [binary, "batch", str(mixed), "--config", os.devnull, "--devices", "cpu",
                               "--cpu-workers", "2", "--max-host-ram", "min", "--progress"]
                    plotted = subprocess.run(command, capture_output=True, text=True, encoding="utf-8", check=True, timeout=180)
                    first, second, last = [line for line in plotted.stderr.splitlines() if "progress: plot" in line]
                    for line in (first, second):
                        assert "batch ETA pending" in line and "s/plot avg" in line and "TiB/s" in line, line
                    assert "plot 3/3 done (100.0%" in last and "batch ETA ~0s" in last, last
                    assert set(work.glob("mixed-*.gplot")) == set(mixed_paths)
                    controls = out / "independent mixed-row references"
                    controls.mkdir()
                    for (k, strength, group_id), plot in zip(rows, mixed_paths):
                        reference = controls / ("ref-" + plot.name)
                        run([binary, "test", str(k), group_id, str(strength), "0", "0", "-m", memo,
                             "-o", str(controls), "-N", reference.name, "--config", os.devnull])
                        assert filecmp.cmp(plot, reference, shallow=False), plot
                        run([binary, "verify", str(plot), "--full", "--trials", "100", "--config", os.devnull])
                    print(f"{label} mixed CPU batch: all three rows match their single-row references")
                    # Skip nonadjacent rows without renumbering the pending
                    # work; budget and callbacks apply once to each original row.
                    mixed_paths[1].unlink()
                    resume = [binary, "batch", str(mixed), "--resume", "--config", os.devnull,
                              "--devices", "cpu", "--cpu-workers", "1", "--verbose", "--progress"]
                    resumed = subprocess.run(resume,
                        capture_output=True, text=True, encoding="utf-8", check=True, timeout=180)
                    assert "skipping plot 0:" in resumed.stderr and "skipping plot 2:" in resumed.stderr
                    assert "plot 1 done:" in resumed.stderr
                    first, second, last = [line for line in resumed.stderr.splitlines() if "progress: plot" in line]
                    for line in (first, second):
                        assert "batch ETA pending" in line and "s/plot avg" not in line and "TiB/s" not in line, line
                    assert "plot 3/3 done (100.0%, 2 skipped," in last and "s/plot avg" in last and "batch ETA ~0s" in last, last
                    existing = subprocess.run(resume,
                        capture_output=True, text=True, encoding="utf-8", check=True, timeout=180)
                    assert "plot 3/3 done (100.0%, 3 skipped, batch ETA ~0s)" in existing.stderr, existing
                    assert "s/plot avg" not in existing.stderr and "TiB/s" not in existing.stderr, existing
                    elapsed = re.search(r"wrote 0 plots in (\S+) s; skipped 3", existing.stderr)
                    assert elapsed and float(elapsed[1]) > 0, existing

                    for label_order, sizes in (("middle", (18, 22, 18)), ("first", (22, 22, 18)), ("last", (18, 18, 22))):
                        destination = out / ("mixed admission " + label_order)
                        destination.mkdir()
                        files = [destination / f"{label_order}-{i}.gplot" for i in range(len(sizes))]
                        mixed.write_text("".join(f'{k} 2 0 0 gplot-v2 {"ab" * 32} {memo} '
                            f'{json.dumps(str(destination), ensure_ascii=False)} {path.name}\n' for k, path in zip(sizes, files)),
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
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("--scratch", type=Path, default=Path.cwd(), help="existing directory on real disk")
    args = parser.parse_args()
    if not args.scratch.is_dir():
        parser.error("--scratch must be an existing directory on disk")
    for cancel_signal in ([signal.CTRL_BREAK_EVENT] if os.name == "nt"
                          else [signal.SIGINT, signal.SIGTERM]):
        check_recovery(str(args.binary.resolve()), args.scratch.resolve(), cancel_signal)
