#!/usr/bin/env python3
"""Exercise installed group commands, saved jobs, read-only plans and recovery."""
import argparse
import ctypes
import errno
import hashlib
import json
import math
import os
from pathlib import Path
import re
import runpy
import shlex
import shutil
import signal
import struct
import subprocess
import sys
import tempfile
import time

# Other test harnesses also load this script by its file path.
fixtures = runpy.run_path(str(Path(__file__).with_name("group_fixtures.py")))
DashboardScreen = fixtures["DashboardScreen"]
FARMER = fixtures["FARMER"]
POOL = fixtures["POOL"]
SEED = fixtures["SEED"]
HEADER = fixtures["HEADER"]
FARMING_PLOT_KEY = fixtures["FARMING_PLOT_KEY"]
COMPUTE_FARMING_PLOT_KEY = fixtures["COMPUTE_FARMING_PLOT_KEY"]
farming_plan_rows = fixtures["farming_plan_rows"]
header = fixtures["header"]
inspection_path = fixtures["inspection_path"]
local_reader = fixtures["local_reader"]
private_record = fixtures["private_record"]
pos1_source = fixtures["pos1_source"]
replot_rpc_fixture = fixtures["replot_rpc_fixture"]

# Controls that start idle jobs select devices afresh and have no --devices
# option. Use the same CPU-only host for their output checks as for previews.
CPU_ENVIRONMENT = {"ACPP_VISIBILITY_MASK": "omp", "CUDA_VISIBLE_DEVICES": ""}


def check_quiet_plot_warning(result, command):
    # These fixtures use a pool contract or resume a saved contract job.
    # Quiet mode retains compatibility and deletion warnings.
    expected = [f"[{command}] WARNING: This format works on testnet11. These plots will not be valid on Chia mainnet."]
    expected.append("PoS2 requires a v2 Plot NFT, even for self-pooling. Check current.version with chia plotnft inspect -i ID on the wallet machine.")
    if command in ("fill", "resume"):
        expected.append("Replotting can permanently delete old plots. Keep mainnet plots out of replot jobs.")
    assert result.stderr.splitlines() == expected, result.stderr


def available_cpu_node(devices):
    nodes = re.findall(r"\[(cpu\d+)\]", devices)
    if len(nodes) > 1 and hasattr(os, "sched_getaffinity"):
        cpu = min(os.sched_getaffinity(0))
        for node in Path(f"/sys/devices/system/cpu/cpu{cpu}").glob("node[0-9]*"):
            selector = "cpu" + node.name[4:]
            if selector in nodes:
                return selector
    return nodes[0]


def digest(path):
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def construction_grants(log):
    return [dict(field.split("=", 1) for field in shlex.split(row)[1:])
            for row in log.splitlines() if row.startswith("[grow-controller-timing] phase=grant ")]


def check_other_format_diagnosis(run, directory, record, *, replot=False):
    report = json.loads(run("doctor", directory, "--json").stdout)
    saved, = (row for row in report["checks"] if row["name"] == "Saved job")
    detail = saved["detail"]
    assert report["plot_format"] == "pos2-1.0" and saved["status"] == "warning", saved
    assert "example-9" in detail and report["plot_format"] in detail, detail
    assert "--inspect" not in detail and "--metadata-only" in detail, detail
    assert "example-9" in run("doctor", directory, "--quiet").stdout
    if os.name != "nt":
        command = shlex.split(detail.split("Inspect the saved settings with ")[1])[1:]
        assert command == ["plan", "--metadata-only", *([] if replot else ["--manifest"]), str(record)]
        inspected = json.loads(run(*command, "--json").stdout)
        assert inspected["plot_format"] == "example-9"
        assert not inspected["plot_format_supported" if replot else "plan_compatible"]


def rewrite_plan(record, *, producer=None, legacy=False, model=None, schema=None, request_allowance=None):
    body = record[:-65]
    assert record[-65:] == hashlib.sha256(body).hexdigest().encode() + b"\n"
    rows = farming_plan_rows(body)
    if legacy or schema is not None:
        rows[0] = rows[0].replace(b"-v14 pos2-1.0 ", b"-v", 1)
    header = re.fullmatch(rb"ordinary-group-farming-v(?:14 pos2-1\.0 )?(11-policy-)?([6789]|10)\n", rows[0])
    assert header, rows[0]
    version = int(header[2])
    assert not legacy or schema is None, "choose one fixture schema"
    target = 5 if legacy else schema if schema is not None else version
    assert 5 <= target <= version, "unsupported fixture downgrade"
    if producer is not None:
        rows[1] = json.dumps(producer).encode() + b"\n"
    if model is not None:
        rows[2] = json.dumps(model).encode() + b"\n"
    metadata = rows[8].split()
    assert len(metadata) == 2 and metadata[1] in (b"0", b"1")
    config = 10 + (5 if metadata[1] == b"1" else 0)
    if header[1] and (legacy or schema is not None):
        # One shared writer has the same service bound under the old model.
        # A mixed schedule with an opaque writer has no equivalent downgrade.
        estimate = config + 1 + (version >= 7) + (version >= 8)
        if version >= 9:
            estimate += 2 + int(rows[estimate + 1])
        if version >= 10:
            estimate += 1 + int(shlex.split(rows[estimate].decode())[2])
        def old_storage(index):
            fields = rows[index].split()
            mask = int(fields[0])
            if mask & 512:
                assert fields[-1] in (b"0", b"1")
                rows[index] = b" ".join([str(mask - 512).encode(), *fields[1:-1]]) + b"\n"
        old_storage(estimate + 3)
        cursor = estimate + 4
        resources = set()
        for _ in range(int(rows[estimate + 2])):
            resources.add(shlex.split(rows[cursor].decode())[3])
            old_storage(cursor + 3)
            cursor += 5
            if version >= 7:
                cursor += 1 + 3 * int(rows[cursor].split()[2])
            if version >= 8:
                cursor += 1
            if version >= 9:
                cursor += 2 + int(rows[cursor].split()[-1])
        assert cursor == len(rows) and len(resources) == 1, "partial storage topology cannot become a historical fixture"
        rows[0] = f"ordinary-group-farming-v{version}\n".encode()
        if model is None:
            rows[2] = (b'"group-farming-5"\n' if version >= 8 else b'"group-farming-4"\n' if version == 7 else b'"group-farming-3"\n')
    if version >= 10 and target < 10:
        scratch = config + 5 + int(rows[config + 4])
        roots = int(shlex.split(rows[scratch].decode())[2])
        del rows[scratch:scratch + 1 + roots]
        rows[0] = b"ordinary-group-farming-v9\n"
        version = 9
    if version >= 9 and target < 9:
        owner = rows[config + 3].split()
        assert len(owner) == 3 and owner[1:] == [b"0", b"0"], "v9 topology/scratch policy has no older representation"
        ancestry = int(rows[config + 4])
        estimate = config + 5 + ancestry
        count = int(rows[estimate + 2])
        flattened = rows[:config + 3] + rows[estimate:estimate + 4]
        cursor = estimate + 4
        for _ in range(count):
            cohorts = int(rows[cursor + 5].split()[2])
            control = cursor + 6 + 3 * cohorts
            flattened.extend(rows[cursor:control + 1])
            membership = shlex.split(rows[control + 1].decode())
            assert membership == ["member", "0", "0", "", "0", "0", "1"], "detached obligations cannot become an older fixture"
            assert rows[control + 2] == rows[config], "frozen grant service parameters cannot become an older fixture"
            cursor = control + 4  # membership, config, and run-length grant rows
        assert cursor == len(rows), "unexpected v9 rows during fixture conversion"
        rows = flattened
        rows[0] = b"ordinary-group-farming-v8\n"
        version = 8
    if target < 7 and version >= 7:
        identity = shlex.split(rows[config + 1].decode())
        assert identity[:2] == rows[config].decode().split()[:2] and not identity[2], "revised identities cannot become a legacy fixture"
        estimate = config + 2
        if version >= 8:
            assert shlex.split(rows[estimate].decode())[0] == "active", "job controls cannot become a legacy fixture"
            estimate += 1
        count = int(rows[estimate + 2])
        flattened = rows[:config + 1] + rows[estimate:estimate + 4]
        cursor = estimate + 4
        for _ in range(count):
            flattened.extend(rows[cursor:cursor + 5])
            first, _, cohorts = rows[cursor + 5].split()
            assert first == b"0" and cohorts == b"0", "parameter cohorts cannot become a legacy fixture"
            cursor += 6
            if version >= 8:
                assert shlex.split(rows[cursor].decode())[0] == "active", "destination controls cannot become a legacy fixture"
                cursor += 1
        assert cursor == len(rows), "unexpected ordinary plan rows during legacy conversion"
        rows = flattened
        rows[0] = b"ordinary-group-farming-v6\n"
        rows[2] = b'"group-farming-3"\n'
        keys, representation = rows[3].split(b" ", 1)
        assert keys == b'"directory-farming-keys-2"'
        rows[3] = b'"directory-farming-keys-1" ' + representation
        version = 6
    if target == 5:
        if metadata[1] == b"1":
            # v5 metadata ends after its assumptions row. A calibrated v6
            # profile has no legacy representation and must not lose scope.
            assert rows[13] == b"0\n", "scoped calibration cannot become a legacy fixture"
            del rows[13]
        rows[0] = b"ordinary-group-farming-v5\n"
        del rows[3]  # v6 key-derivation and numeric compatibility row
    if request_allowance is not None:
        assert target >= 8 and request_allowance >= 0, "request allowances require the v8 fixture contract"
        control = shlex.split(rows[config + 2].decode())
        assert len(control) == 4
        control[2] = str(request_allowance)
        rows[config + 2] = ('"' + control[0] + '" ' + ' '.join(control[1:]) + '\n').encode()
    rewritten = b"".join(rows)
    return rewritten + hashlib.sha256(rewritten).hexdigest().encode() + b"\n"


def snapshot(root, *, observations=True):
    result = {str(p.relative_to(root)): (p.stat().st_mode, p.stat().st_size, p.stat().st_mtime_ns,
                                       digest(p) if p.is_file() else None)
              for p in root.rglob("*")}
    if not observations:
        records = {
            "grow-farm.progress": (b"ordinary-group-farming-progress-v1\n", b"ordinary-group-farming-progress-v2\n"),
            "grow-farm.owner": (b"ordinary-group-farming-owner-v1\n", b"ordinary-group-farming-owner-v2\n"),
            "grow-farm.heartbeat": (b"ordinary-group-farming-heartbeat-v1\n", b"ordinary-group-farming-heartbeat-v2\n"),
        }
        for base, headers in records.items():
            for name in (base, ".xchplot2/" + base):
                observation = root / name
                if observation.is_file():
                    record = observation.read_bytes()
                    assert not observation.is_symlink() and record.startswith(headers)
                    assert record[-65:] == hashlib.sha256(record[:-65]).hexdigest().encode() + b"\n"
                    if os.name != "nt":
                        assert observation.stat().st_mode & 0o777 == 0o600
                    del result[str(Path(name))]
        # An atomic observation replacement updates its parent directory too.
        # All other names, file bytes and private permissions remain checked.
        if ".xchplot2" in result:
            result[".xchplot2"] = (result[".xchplot2"][0], None, None, None)
    return result


def check_dashboard(binary, root):
    directory = root / "dashboard farm"
    directory.mkdir()
    runtime = ["--compute", "off", "-d", "cpu", "-M", "512M", "-j", "1"]
    def command(name, *args):
        return [str(binary), name, "--config", os.devnull, str(directory), *map(str, args)]

    limits = ["-f", FARMER, "--pool-ph", POOL, "--seed", SEED, "-k", "18",
              "--group-members", "2", "--max-groups", "1", "--max-total-members", "2",
              "--capacity-bytes", "32M", "--leave-free", "0"]
    result = subprocess.run(command("fill", "--directory-only", *limits, *runtime, "--tui", "--json", "--phase-timing", "on"),
                            capture_output=True, check=True, timeout=90)
    metrics = json.loads(result.stdout.splitlines()[-1])
    grant, = construction_grants(result.stderr.decode())
    published, = directory.glob("*.gplot")
    group, _, _, _, collection, _ = header(published)
    assert Path(grant["target"]).samefile(directory) and int(grant["ordinal"]) == 0, grant
    assert grant["group_id"] == group and int(grant["collection"]) == collection, grant
    assert grant["construction"] in ("incremental", "staged", "merged", "external"), grant
    assert 0 < int(grant["batch_limit"]) <= int(grant["members"]), grant
    assert b"\x1b" not in result.stdout + result.stderr
    assert metrics["new_durable_members"] == 2 and metrics["inherited_members"] == 0, metrics
    assert 0 < metrics["first_new_publication_seconds"] <= metrics["last_new_publication_seconds"]
    assert metrics["seconds_per_new_durable_member"] > 0
    assert metrics["elapsed_seconds"] >= metrics["last_new_publication_seconds"]
    assert abs(metrics["elapsed_seconds_per_new_durable_member"] * 2 - metrics["elapsed_seconds"]) < 0.000002
    result = subprocess.run(command("fill", "-r", *runtime, "--json"),
                            capture_output=True, check=True, timeout=90)
    metrics = json.loads(result.stdout.splitlines()[-1])
    assert metrics["new_durable_members"] == 0 and metrics["inherited_members"] == 2, metrics
    assert metrics["elapsed_seconds"] > 0 and metrics["elapsed_seconds_per_new_durable_member"] is None
    assert all(metrics[name] is None for name in ("first_new_publication_seconds", "last_new_publication_seconds",
                                                   "seconds_per_new_durable_member", "plan_comparison", "schedule_comparison"))

    private = root / "dashboard private publication"
    private.mkdir()
    fill = [str(binary), "fill", "--directory-only", "--config", os.devnull, str(private)]
    interrupted = subprocess.run([*fill, *limits, *runtime, "--construction", "staged", "--quiet"],
                                 capture_output=True, timeout=90, env=dict(os.environ, XCHPLOT2_GROW_FAILPOINT="publication-ready"))
    assert interrupted.returncode == 86 and len(list(private.glob("*.gplot.partial"))) == 1, interrupted.stderr
    for inspection in ([], ["--inspect"]):
        interrupted_status = json.loads(subprocess.check_output([binary, "status", private, "--config", os.devnull, *inspection, "--json"]))
        lane, = interrupted_status["destinations"]
        assert lane["reason"] == "total-member-limit" and lane["pending_files"] == 1 and not lane["completed_files"], lane
        assert interrupted_status["diagnosis"]["status"] == lane["diagnosis"]["status"] == "stale-owner", lane
        if inspection:
            recovery = interrupted_status["controller_recovery"]
            assert recovery["status"] == "check-original" and recovery["held_locks"] == 0, recovery
            assert recovery["unfinished_work_observed"] and "fill --resume" in recovery["guidance"], recovery
    result = subprocess.run([*fill, "--resume", *runtime, "--construction", "staged", "--json"],
                            capture_output=True, check=True, timeout=90)
    recovered = json.loads(result.stdout.splitlines()[-1])
    assert recovered["new_durable_members"] == 2 and recovered["inherited_members"] == 0, recovered

    if sys.platform != "linux":
        return
    import fcntl
    import pty
    import select
    import termios
    before = snapshot(directory)
    primary, terminal = pty.openpty()
    initial = termios.tcgetattr(terminal)
    fcntl.ioctl(terminal, termios.TIOCSWINSZ, struct.pack("HHHH", 24, 90, 0, 0))
    def foreground():
        os.setsid()
        fcntl.ioctl(0, termios.TIOCSCTTY, 0)

    process = subprocess.Popen(command("status", "--tui"), stdin=terminal, stderr=terminal,
                               stdout=subprocess.PIPE, env={**os.environ, "TERM": "xterm", "NO_COLOR": "1"},
                               preexec_fn=foreground)
    try:
        def until(marker, *, whole_frame=False):
            screen = DashboardScreen() if whole_frame else None
            received = bytearray()
            deadline = time.monotonic() + 15
            while marker not in received:
                left = deadline - time.monotonic()
                assert left > 0 and select.select([primary], [], [], left)[0], (marker, bytes(received))
                data = os.read(primary, 8192)
                if screen is None:
                    received.extend(data)
                else:
                    screen.update(data)
                    received = screen.visible()
            return received

        opening = until(b"q Close")
        assert b"\x1b[?1049h" in opening and b"2 saved members" in opening, opening
        assert b"Saved job" in opening and b"Fill complete. Member limit reached." in opening, opening
        assert b"Check files on disk with --inspect" in opening, opening
        os.write(primary, b"2")
        until(b"Reading or limit")
        os.write(primary, b"5")
        ledger = until(b"Basis")
        assert b"Farm ledger" in ledger and b"Saved progress" in ledger and b"Missing" in ledger, ledger
        os.write(primary, b"o")
        observations = until(b"Saved farm progress")
        assert b"Farm observations" in observations and b"Plan and limits" in observations, observations
        assert b"Harvester log" not in observations and b"Within deadline" not in observations, observations
        os.write(primary, b"/saved farm progress\n")
        until(b"1 match")
        os.write(primary, b"\r")
        until(b"unavailable.")
        os.write(primary, b"\r")
        until(b"1 match")
        os.write(primary, b"d")
        until(b"Basis")
        os.write(primary, b"o")
        until(b"1 match")
        os.write(primary, b"4")
        until(b"Plot activity")
        os.write(primary, b"6")
        until(b"No current issues reported.")
        offline = directory.rename(root / "temporarily offline")
        try:
            unavailable = until(b"Retrying automatically")
            assert b"Status unavailable" in unavailable and b"No current issues reported." not in unavailable, unavailable
        finally:
            offline.rename(directory)
        until(b"No current issues reported.")
        os.write(primary, b"1")
        until(b"[Operations]")
        os.write(primary, b"?")
        until(b"Dashboard help")
        os.write(primary, b"a")
        until(b"xchplot2 compute")
        os.write(primary, b"3")
        until(b"[Workers]")
        os.write(primary, b"t")
        until(b"Appearance")
        os.write(primary, b"e4\r")
        until(b"BROWSE")
        os.write(primary, b"t")
        until(b"> 4  Light")
        os.write(primary, b"i1\r")
        until(b"[Workers]")
        fcntl.ioctl(terminal, termios.TIOCSWINSZ, struct.pack("HHHH", 24, 40, 0, 0))
        os.write(primary, b"\t")
        narrow_navigation = until(b"Tab  Next view")
        assert b"[Plot activity]" in narrow_navigation, narrow_navigation
        os.write(primary, b"1")
        until(b"Fill complete. Member limit reached.")
        os.write(primary, b"4")
        until(b"[Plot activity]")
        os.write(primary, b"/absent-worker\n")
        until(b"No matching rows")
        os.write(primary, b"/\n")
        os.write(primary, b"q")
        until(b"\x1b[?1049l")
        stdout, _ = process.communicate(timeout=15)
        assert process.returncode == 0 and not stdout, (process.returncode, stdout)
        assert termios.tcgetattr(terminal) == initial
        fcntl.ioctl(terminal, termios.TIOCSWINSZ, struct.pack("HHHH", 24, 132, 0, 0))
        process = subprocess.Popen(command("plan", *runtime, "--tui"), stdin=terminal, stderr=terminal,
                                   stdout=subprocess.PIPE, env={**os.environ, "TERM": "xterm"}, preexec_fn=foreground)
        preview = until(b"q Close")
        assert b"read-only preview" in preview and b"Space budget" in preview and b"Lookup bound" in preview, preview
        assert b"Job review" in preview and b"Selection" in preview and b"Enter Details" in preview, preview
        assert re.search(rb"Lookup bound[^\r\n]{0,60}(?:ms| s)", preview), preview
        assert b"Fill complete" in preview and b"Estimated time left" not in preview and b"How to start" not in preview, preview
        assert not re.search(rb"\d+\.\d{10,} s", preview), preview
        os.write(primary, b"2")
        until(b"Resource reading")
        os.write(primary, b"5")
        ledger = until(b"Groups vs plan")
        assert b"Farm ledger" in ledger and b"Basis" in ledger, ledger
        os.write(primary, b"\r")
        detail = until(b"Back to list", whole_frame=True)
        assert b"Destination details" in detail and b"Captured on open" in detail, detail
        for label in (b"On disk", b"Planned"):
            assert re.search(label + rb" +1 group / 2 members", detail), detail
        os.write(primary, b"q")
        process.communicate(timeout=15)
        assert process.returncode == 0 and termios.tcgetattr(terminal) == initial

        held = root / "dashboard on hold"
        held.mkdir()
        setup = subprocess.run([binary, "fill", held, "--directory-only", "--config", os.devnull, *limits, *runtime], capture_output=True,
                               env=dict(os.environ, XCHPLOT2_GROW_FAILPOINT="farm-plan-published"), timeout=90)
        assert setup.returncode == 86, setup.stderr
        subprocess.run([binary, "pause", held, "--config", os.devnull, "--policy-only"], check=True, capture_output=True)
        process = subprocess.Popen([binary, "plan", held, "--config", os.devnull, *runtime, "--tui"], stdin=terminal,
                                   stderr=terminal, stdout=subprocess.PIPE, env={**os.environ, "TERM": "xterm"},
                                   preexec_fn=foreground)
        preview = until(b"q Close")
        assert b"Paused" in preview and b"How to start" not in preview, preview
        os.write(primary, b"6")
        issues = until(b"Job on hold")
        assert b"No current issues" not in issues, issues
        os.write(primary, b"\r")
        assert b"--policy-only" in until(b"Back to list", whole_frame=True)
        os.write(primary, b"q")
        process.communicate(timeout=15)
        assert process.returncode == 0 and termios.tcgetattr(terminal) == initial

        # A sealed replacement is no longer missing, but an interrupted
        # repair must still appear in Actions when no ledger row warns.
        original, = private.glob("*.gplot")
        original.unlink()
        pending = subprocess.run([*fill, *runtime, "--repair-only"], capture_output=True, timeout=90,
                                 env=dict(os.environ, XCHPLOT2_GROW_FAILPOINT="publication-ready"))
        assert pending.returncode == 86, pending.stderr
        private_before = snapshot(private)
        process = subprocess.Popen([binary, "plan", private, "--config", os.devnull, *runtime, "--tui"], stdin=terminal,
                                   stderr=terminal, stdout=subprocess.PIPE, env={**os.environ, "TERM": "xterm"},
                                   preexec_fn=foreground)
        until(b"q Close")
        os.write(primary, b"6")
        issues = until(b"Interrupted group on")
        assert b"No current issues" not in issues, issues
        os.write(primary, b"\r")
        assert b"--repair-only" in until(b"Back to list", whole_frame=True)
        os.write(primary, b"q")
        process.communicate(timeout=15)
        assert process.returncode == 0 and termios.tcgetattr(terminal) == initial
        assert snapshot(private) == private_before

        blocked = root / "dashboard limited CPU"
        blocked.mkdir()
        fcntl.ioctl(terminal, termios.TIOCSWINSZ, struct.pack("HHHH", 24, 40, 0, 0))
        process = subprocess.Popen([str(binary), "plan", str(blocked), "--config", os.devnull, *runtime,
                                    "-k", "28", "--max-groups", "1", "--capacity-bytes", "4G", "--leave-free", "0", "--tui"],
                                   stdin=terminal, stderr=terminal, stdout=subprocess.PIPE,
                                   env={**os.environ, "TERM": "xterm", "NO_COLOR": "1"}, preexec_fn=foreground)
        preview = until(b"q Close")
        # The renderer positions each cell with an absolute column escape.
        banner = re.search(rb"\x1b\[(\d+)Gxchplot2\x1b\[(\d+)GTEST ONLY\x1b\[(\d+)Gplan\x1b\[(\d+)GBlocked", preview)
        assert banner, preview
        starts = list(map(int, banner.groups()))
        for left, label, right in zip(starts, ("xchplot2", "TEST ONLY", "plan"), starts[1:]):
            assert left + len(label) + 2 <= right, preview
        assert starts[-1] + len("Blocked") <= 40, preview
        assert b"> Local CPU needs " in preview and b"Estimated time left" not in preview, preview
        os.write(primary, b"6")
        issues = until(b"Local CPU")
        assert b"Checks and waits" in issues and b"No current issues" not in issues, issues
        os.write(primary, b"\r")
        assert b"--max-host-ram" in until(b"Back to list", whole_frame=True)
        os.write(primary, b"q")
        process.communicate(timeout=15)
        assert process.returncode == 2 and termios.tcgetattr(terminal) == initial and not list(blocked.iterdir())

        peer = root / "dashboard second drive"
        peer.mkdir()
        fcntl.ioctl(terminal, termios.TIOCSWINSZ, struct.pack("HHHH", 24, 80, 0, 0))
        process = subprocess.Popen([str(binary), "plan", str(blocked), str(peer), "--config", os.devnull, *runtime,
                                    "-k", "18", "--max-total-members", "1", "--capacity-bytes", "32M",
                                    "--farming-memory-bytes", "1", "--tui", "--tui-layout", "explorer"], stdin=terminal, stderr=terminal,
                                   stdout=subprocess.PIPE, env={**os.environ, "TERM": "xterm", "NO_COLOR": "1"},
                                   preexec_fn=foreground)
        preview = until(b"q Close")
        assert b"BROWSE" in preview and b"Blocked" in preview and b"--alternative memory" in preview, preview
        os.write(primary, b"5")
        ledger = until(b"to check", whole_frame=True)
        assert b"Drive map" in ledger and b"! Check" in ledger and b"0 done   0 to check" in ledger, ledger
        os.write(primary, b"6")
        until(b"Checks and waits")
        os.write(primary, b"\r")
        detail = until(b"Back to list", whole_frame=True)
        assert b"--alternative memory" in detail and b"--alternative capacity" not in detail, detail
        os.write(primary, b"\r")
        until(b"Checks and waits")
        os.write(primary, b"a")
        setup = until(b"This fill uses local compute.")
        assert b"compute join" not in setup, setup
        os.write(primary, b"q")
        process.communicate(timeout=15)
        assert process.returncode == 2 and termios.tcgetattr(terminal) == initial
        assert not list(blocked.iterdir()) and not list(peer.iterdir())
    finally:
        if process.poll() is None:
            process.kill()
            process.wait(timeout=15)
        os.close(primary)
        os.close(terminal)
    assert snapshot(directory) == before, "dashboard changed a saved farm"
    print("PASS durable member accounting, redirected output, terminal navigation, resize and read-only detach", flush=True)
    for mode in ("terminal", "redirected", "detach"):
        target = root / ("dashboard owner's $plots" if mode == "detach" else "dashboard fill " + mode)
        target.mkdir()
        program = str(binary)
        if mode == "detach":
            alias = root / "plotter's binary\x1b\n"
            alias.symlink_to(binary)
            program = "./" + alias.name
        fill_limits = ["-k", "20", "--group-members", "1", "--max-groups", "8",
                       "--max-total-members", "8", "--capacity-bytes", "128M", "--leave-free", "0"]
        if mode == "terminal":
            fill_limits.extend(["--farming-reader", "sparse"])
        selector = ["--directory-only", str(target)]
        if mode == "redirected":
            review = root / "dashboard saved preview.plan"
            subprocess.run([program, "plan", str(target), "--config", os.devnull, *runtime, *fill_limits, "--save-plan", str(review)],
                           capture_output=True, check=True, timeout=90)
            selector = ["--from-plan", str(review)]
        primary, terminal = pty.openpty()
        initial = termios.tcgetattr(terminal)
        columns, rows = {"terminal": (168, 40), "redirected": (120, 24), "detach": (80, 24)}[mode]
        fcntl.ioctl(terminal, termios.TIOCSWINSZ, struct.pack("HHHH", rows, columns, 0, 0))
        with tempfile.TemporaryFile() as paths:
            display = [] if mode == "detach" else ["--tui"]
            process = subprocess.Popen([program, "fill", *selector, "--config", os.devnull, *map(str, limits),
                                        *runtime, *fill_limits, *display],
                                       cwd=root, stdin=terminal, stderr=terminal, stdout=paths if mode == "redirected" else terminal,
                                       env={**os.environ, "TERM": "xterm-256color", "COLORTERM": "truecolor" if mode == "terminal" else "",
                                            "NO_COLOR": "1" if mode == "detach" else ""}, preexec_fn=foreground)
            try:
                data = bytearray()
                deadline = time.monotonic() + 120
                streaming = detached = viewed_farm = False
                if mode == "detach":
                    data.extend(until(b"Press Enter on an empty line to open the dashboard."))
                    assert b"\x1b[?1049h" not in data and termios.tcgetattr(terminal) == initial
                    os.write(primary, b"not a dashboard command\n\n")
                while time.monotonic() < deadline:
                    if select.select([primary], [], [], 0.1)[0]:
                        data.extend(os.read(primary, 32768))
                    elif process.poll() is not None:
                        break
                    if mode == "redirected" and paths.tell() and process.poll() is None:
                        streaming = True
                    if mode == "terminal" and not viewed_farm and b"q Detach" in data and any(target.glob("*.gplot")):
                        os.write(primary, b"5o")
                        viewed_farm = True
                    if mode != "terminal" and not detached and b"\x1b[?1049h" in data and any(target.glob("*.gplot")):
                        os.write(primary, b"q")
                        detached = True
                assert process.poll() == 0 and termios.tcgetattr(terminal) == initial, bytes(data[-4000:])
                enter, leave = b"\x1b[?1049h", b"\x1b[?1049l"
                assert data.count(enter) == data.count(leave) == 1, (mode, bytes(data[-4000:]))
                dashboard = bytes(data).split(enter, 1)[1].split(leave, 1)[0]
                assert b"Operations" in dashboard and b"q Detach" in dashboard, dashboard
                if mode == "terminal":
                    assert b"Sparse harvester estimate" in dashboard and b"Group sizing" in dashboard, dashboard
                labels = (b"Per new member", b"Members on disk", b"Groups published")
                assert all(label in dashboard for label in labels) and b"up to 8" in dashboard, dashboard
                assert b"% of member limit" in dashboard and b"% complete" not in dashboard, dashboard
                assert all(stage in dashboard for stage in (b"Generate", b"Transfer", b"Assembly", b"Publish")), dashboard
                assert b"Local only" in dashboard, dashboard
                assert dashboard.count(b"\x1b[H") == 1 and b"\x1b[2J" not in dashboard
                sgr = re.findall(rb"\x1b\[([\d;:]*)m", dashboard)
                if mode == "detach":
                    assert not sgr and b"1 [Operations]" in dashboard and b"6 Actions" in dashboard, dashboard
                    assert b"Enter Details" in dashboard and b"? Help" in dashboard, dashboard
                else:
                    depth = b";2;" if mode == "terminal" else b";5;"
                    assert any(depth in parameters for parameters in sgr), mode
                    # The three metrics have distinct cells on one physical row.
                    # Rendering may position those cells with spaces or a horizontal cursor address.
                    for row in re.split(rb"\r+\n|\x1b\[[\d;]*H", dashboard):
                        if all(label in row for label in labels):
                            cells = bytearray(b" " * columns)
                            cursor = 0
                            for part in re.split(rb"(\x1b\[[\d;:]*[GKJm])", row):
                                if part.startswith(b"\x1b["):
                                    if part.endswith(b"G"):
                                        cursor = int(part[2:-1] or b"1") - 1
                                    elif part.endswith(b"2K"):
                                        cells[:] = b" " * columns
                                else:
                                    cells[cursor:cursor + len(part)] = part
                                    cursor += len(part)
                            positions = [cells.index(label) for label in labels]
                            assert positions[0] < columns // 4 and positions[-1] + len(labels[-1]) <= columns
                            assert all(b - a >= columns // 5 for a, b in zip(positions, positions[1:])), cells
                            break
                    else:
                        raise AssertionError("wide dashboard split its three metric labels across terminal rows")
                normal = bytes(data).split(leave)[1]
                assert b"8 new durable members" in normal, normal
                assert data.count(b"Plotting continues in this terminal.") == (mode != "terminal"), normal
                if detached:
                    hint, = re.findall(rb"Reattach from another terminal with\r*\n  ([^\r\n]+)\r*\n", normal)
                expected = {os.fsencode(path) for path in target.glob("*.gplot")}
                assert len(expected) == 8
                if mode == "redirected":
                    paths.seek(0)
                    published = paths.read().splitlines()
                    assert streaming and len(published) == 8 and set(published) == expected, published
                    assert detached and shlex.split(os.fsdecode(hint))[1:] == [
                        "status", "--manifest", str(private_record(target, "grow-farm.plan")), "--tui"], normal
                else:
                    published = [path for line in normal.splitlines() if (path := line.removeprefix(b"\x1b[K")) in expected]
                    if mode == "detach":
                        assert detached and len(published) >= 2, normal
                        assert b"\x1b" not in hint, hint
                        words = subprocess.check_output(["bash", "-c", "printf '%s\\0' " + os.fsdecode(hint)], cwd=root.parent)
                        executable, *arguments = map(os.fsdecode, words.split(b"\0")[:-1])
                        assert Path(executable).is_absolute() and Path(executable).samefile(binary), hint
                        assert arguments == ["status", str(target), "--tui"], hint
                        process = subprocess.Popen(["bash", "-c", "exec " + os.fsdecode(hint)], cwd=root.parent,
                                                   stdin=terminal, stderr=terminal, stdout=subprocess.PIPE,
                                                   env={**os.environ, "TERM": "xterm", "NO_COLOR": "1"}, preexec_fn=foreground)
                        reopened = until(b"q Close")
                        assert b"8 saved members" in reopened, reopened
                        os.write(primary, b"q")
                        stdout, _ = process.communicate(timeout=15)
                        assert process.returncode == 0 and not stdout and termios.tcgetattr(terminal) == initial
                    else:
                        assert len(published) == 1, normal
            finally:
                if process.poll() is None:
                    process.kill()
                    process.wait(timeout=15)
                os.close(primary)
                os.close(terminal)
    # Both named groups belong to the same exact target and share the foreground screen.
    exact = root / "dashboard fixed target"
    primary, terminal = pty.openpty()
    fcntl.ioctl(terminal, termios.TIOCSWINSZ, struct.pack("HHHH", 24, 100, 0, 0))
    process = subprocess.Popen([str(binary), "plot", "-k", "20", "-f", FARMER, "--pool-ph", POOL, "--seed", SEED,
                                "-n", "2", "--group-members", "4", "--batch-members", "1", "-o", str(exact),
                                *runtime, "--tui", "--config", os.devnull], stdin=terminal, stderr=terminal,
                               stdout=subprocess.PIPE, env={**os.environ, "TERM": "xterm", "NO_COLOR": "1"},
                               preexec_fn=foreground)
    try:
        fixed = until(b" / 8")
        deadline = time.monotonic() + 120
        while time.monotonic() < deadline:
            if select.select([primary], [], [], 0.1)[0]:
                fixed.extend(os.read(primary, 32768))
            elif process.poll() is not None:
                break
        assert process.poll() is not None, "fixed dashboard did not finish"
        stdout, _ = process.communicate(timeout=15)
        assert process.returncode == 0 and b"\x1b" not in stdout, stdout
        assert b"NOT FOR MAINNET" in fixed
        assert fixed.index(b"will not be valid on Chia mainnet") < fixed.index(b"\x1b[?1049h")
        assert b"% complete" in fixed and b"% of member limit" not in fixed and b"up to 8" not in fixed, fixed
        assert fixed.count(b"\x1b[?1049h") == fixed.count(b"\x1b[?1049l") == 1
        written = set(exact.glob("*.gplot"))
        assert len(written) == 2 and all(header(path)[3] == 4 for path in written)
        assert set(map(os.fsencode, written)) == set(stdout.splitlines())
    finally:
        if process.poll() is None:
            process.kill()
            process.wait(timeout=15)
        os.close(primary)
        os.close(terminal)
    print("PASS foreground fill dashboard, bounded and fixed targets, streamed paths, detach and final summary", flush=True)


def replot_artifacts(directory, job_id):
    return private_record(directory, f"replot-{job_id}")


def check_group_publication_support(run, verify, root, probe):
    scratch = root / "publication scratch"
    scratch.mkdir()
    runtime = ["--devices", "cpu", "--compute", "off", "-j", 1, "--batch-members", 1,
               "--window-bytes", "64K", "--destination-temp", "off", "-t", scratch, "--temp-capacity-bytes", "64M"]
    fresh = ["--directory-only", "-k", 18, "--group-members", 3, "--max-groups", 1, "--max-total-members", 3,
             "--capacity-bytes", "64M", "--leave-free", 0, "-f", FARMER, "--pool-ph", POOL, "-S", SEED]
    for mode in ("incremental", "staged", "merged"):
        job = root / f"quota at reservation {mode}"
        job.mkdir()
        result = run("fill", job, *runtime, *fresh, "--construction", mode,
                     environment=dict(probe, GROUP_QUOTA=str(job)), code=2)
        assert "storage quota" in result.stderr and str(job) in result.stderr, result.stderr
        assert not list(job.glob("*.gplot"))
        run("fill", job, "--resume", *runtime, "--construction", mode)
        verify(next(job.glob("*.gplot")))
    for mode in ("external", "auto"):
        job = root / f"unsupported retirement {mode}"
        job.mkdir()
        fault = dict(probe, NO_GROUP_RENAME=str(job))
        result = run("fill", job, *runtime, *fresh, "--construction", mode, environment=fault,
                     code=2 if mode == "external" else 0)
        assert not list(job.rglob("checkpoint")) and not list(scratch.iterdir())
        if mode == "external":
            assert "exclusive directory rename" in result.stderr and str(job) in result.stderr
            assert not list(job.glob("*.gplot*"))
            # Restore support, interrupt a real handoff and then remove the
            # capability. A different requested mode cannot abandon that owner.
            run("fill", job, "--resume", *runtime, "--construction", mode, point="external-handoff-before-retirement", code=86)
            checkpoint, = job.rglob("checkpoint")
            saved = checkpoint.stat().st_ino, digest(checkpoint)
            refused = run("fill", job, "--resume", *runtime, "--construction", "auto", environment=fault, code=2)
            assert "restore exclusive rename" in refused.stderr and (checkpoint.stat().st_ino, digest(checkpoint)) == saved
            run("fill", job, "--resume", *runtime)
            assert not checkpoint.exists()
        verify(next(job.glob("*.gplot")))
    for boundary in ("before", "after", "error"):
        job = root / f"bootstrap {boundary} unlink"
        job.mkdir()
        fault = dict(probe, NO_GROUP_RENAME=str(job))
        run("fill", job, *runtime, *fresh, "--construction", "incremental", code=2 if boundary == "error" else 86,
            environment=dict(fault, STOP_MARKER_UNLINK=boundary))
        marker, = job.glob("*.gplot.partial")
        assert marker.stat().st_nlink == (1 if boundary == "after" else 2)
        extra = job / ".partial.xyz123"
        os.link(marker, extra)
        saved = marker.read_bytes()
        run("fill", job, "--resume", *runtime, environment=fault, code=2)
        assert extra.samefile(marker) and marker.read_bytes() == saved
        extra.unlink()
        run("fill", job, "--resume", *runtime, environment=fault)
        assert not marker.exists() and not list(job.glob(".partial.*"))
        verify(next(job.glob("*.gplot")))


def check_farm_scratch_recovery(run, verify, root, runtime):
    policy, override = root / "policy scratch", root / "checkpoint scratch"
    moved = root / "offline scratch"
    policy.mkdir()
    override.mkdir()
    external = [*runtime, "--construction", "external", "--batch-members", 1]
    limits = ["--directory-only", "-k", 18, "--group-members", 3, "--max-groups", 1, "--max-total-members", 3,
              "--capacity-bytes", "32M", "--leave-free", 0, "--temp-capacity-bytes", "64M"]
    for offline in (False, True):
        job = root / ("offline scratch policy" if offline else "mounted scratch policy")
        job.mkdir()
        if not offline:
            for command in ("plan", "fill"):
                rejected = run(command, job, *limits, *runtime, "--destination-temp", "off",
                               "-f", FARMER, "--pool-ph", POOL, "-S", SEED, code=2)
                assert "--temp-capacity-bytes requires --temp-dir" in rejected.stderr and not list(job.iterdir()), rejected
        run("fill", job, *limits, *external, "-t", policy, "-f", FARMER, "--pool-ph", POOL, "-S", SEED,
            point="farm-plan-published", code=86)
        run("fill", job, "--resume", *external, "-t", override, point="external-run-after-checkpoint", code=86)
        assert list(override.rglob("run-*")) and not list(policy.iterdir())
        if offline:
            policy.rename(moved)
        else:
            refused = run("fill", job, "--resume", *runtime, "-t", policy, code=2)
            assert "saved scratch directory was not supplied" in refused.stderr
            original = snapshot(override)
            for selection in ([], ["--destination-temp", "off"]):
                limited = run("fill", job, "--resume", *runtime, *selection, "--temp-capacity-bytes", 1, code=2)
                assert "--temp-capacity-bytes limit is 1" in limited.stderr and str(override) in limited.stderr, limited
                assert snapshot(override) == original
        try:
            hidden = root / "offline checkpoint"
            override.rename(hidden)
            try:
                original = snapshot(hidden)
                run("fill", job, "--resume", *runtime, code=2)
                assert snapshot(hidden) == original and not override.exists() and not list(job.glob("*.gplot"))
            finally:
                hidden.rename(override)
            options = [] if offline else ["--destination-temp", "off", "--temp-capacity-bytes", "64M"]
            run("fill", job, "--resume", *runtime, *options)
            verify(next(job.glob("*.gplot")))
            assert not list(override.iterdir()) and not list((moved if offline else policy).iterdir())
        finally:
            if offline:
                moved.rename(policy)

    # A pending group can own a one-run scratch override absent from the
    # policy. A byte-for-byte copy is not the original directory.
    job = root / "remounted scratch"
    job.mkdir()
    run("fill", job, *limits, *external, "-t", policy, "-f", FARMER, "--pool-ph", POOL, "-S", SEED,
        point="farm-plan-published", code=86)
    run("fill", job, "--resume", *external, "-t", override, point="external-run-after-checkpoint", code=86)
    override.rename(moved)
    override.mkdir()
    copied = root / "copied scratch"
    shutil.copytree(moved, copied)
    original, duplicate = snapshot(moved), snapshot(copied)
    rejected = run("fill", job, "--resume", *runtime, "-t", copied, code=2)
    assert str(override) in rejected.stderr and "--temp-dir" in rejected.stderr, rejected
    assert not list(job.glob("*.gplot")) and not list(override.iterdir())
    assert snapshot(copied) == duplicate and snapshot(moved) == original
    run("fill", job, "--update", *external, "-t", moved, point="farm-plan-published", code=86)
    status = json.loads(run("status", job, "--inspect", "--json").stdout)
    assert status["inspection_complete"] and status["destinations"][0]["pending_files"] == 1, status
    assert snapshot(moved) == original
    run("fill", job, "--resume", *runtime)
    verify(next(job.glob("*.gplot")))
    assert snapshot(copied) == duplicate and not list(moved.iterdir()) and not list(override.iterdir())
    moved.rmdir()

    job = root / "offline scratch controls"
    job.mkdir()
    run("fill", job, *limits, *external, "-t", policy, "-f", FARMER, "--pool-ph", POOL, "-S", SEED,
        point="farm-plan-published", code=86)
    policy.rename(moved)
    try:
        unavailable = run("fill", job, "--resume", *external, code=2)
        assert "scratch directory is unavailable" in unavailable.stderr
        for action, intent in (("pause", "paused"), ("drain", "draining"), ("resume", "active"), ("retire", "retired")):
            saved = run(action, job, "--policy-only", "--quiet")
            assert not saved.stderr
            assert json.loads(run("status", job, "--json").stdout)["control"] == intent
            assert not policy.exists() and not list(moved.iterdir()) and not list(job.glob("*.gplot*"))
    finally:
        moved.rename(policy)

    lanes = [root / "pinned scratch lane", root / "fresh scratch lane"]
    for lane in lanes:
        lane.mkdir()
    run("fill", *lanes, *limits, *external, "--farming-max-eligible-groups", 2, "-t", policy,
        "-f", FARMER, "--pool-ph", POOL, "-S", SEED, point="farm-plan-published", code=86)
    run("pause", lanes[0], "--destination", lanes[1], "--policy-only", "--quiet")
    run("fill", *lanes, "--resume", *external, "-t", override, point="external-run-after-checkpoint", code=86)
    run("resume", lanes[0], "--destination", lanes[1], "--policy-only", "--quiet")
    policy.rename(moved)
    policy.mkdir()  # An unmounted scratch disk can leave its mountpoint visible.
    try:
        refused = run("fill", *lanes, "--resume", *external, code=2)
        assert "scratch directory was replaced" in refused.stderr
        verify(next(lanes[0].glob("*.gplot")))
        assert not list(lanes[1].glob("*.gplot*")) and not list(override.iterdir()) and not list(policy.iterdir())
    finally:
        policy.rmdir()
        moved.rename(policy)
    run("fill", *lanes, "--resume", *external)
    verify(next(lanes[1].glob("*.gplot")))
    check_retired_external_owner(run, verify, root, runtime)

    # Only the left destination is a writer now. Its pending checkpoint
    # still owns scratch on the retired drive at its new mountpoint.
    active, retired, remounted = [root / ("scratch peer " + name) for name in ("A", "B", "C")]
    active.mkdir()
    retired.mkdir()
    run("fill", active, retired, *limits, *external, "-t", retired,
        "-f", FARMER, "--pool-ph", POOL, "-S", SEED, point="farm-plan-published:2", code=86)
    run("pause", active, "--destination", retired, "--policy-only")
    run("fill", active, "-r", *external, "-t", retired, point="external-run-after-checkpoint", code=86)
    assert list(retired.rglob("run-*"))
    run("pause", active, "--destination", active, "--policy-only")
    run("retire", active, "--destination", retired, "--policy-only")
    run("fill", active, "-r", *external, "-t", retired)
    status = json.loads(run("status", active, "--inspect", "--json").stdout)
    assert status["destinations"][1]["detached_reclaimed"]
    retired.rename(remounted)
    history = snapshot(remounted / ".xchplot2")
    run("resume", active, "--destination", active, "--policy-only")
    run("fill", active, remounted, "--resume", *external, "-t", remounted)
    assert not retired.exists() and snapshot(remounted / ".xchplot2") == history
    assert not list(remounted.rglob("run-*")) and not list(remounted.glob("*.gplot*"))
    verify(next(active.glob("*.gplot")))

    auto_job = root / "automatic scratch recovery"
    auto_job.mkdir()
    run("fill", auto_job, *limits, *runtime, "-t", policy, "-f", FARMER, "--pool-ph", POOL,
        point="farm-plan-published", code=86)
    policy.rename(moved)
    policy.mkdir()
    try:
        view = json.loads(run("plan", auto_job, *runtime, "--json").stdout)
        assert Path(view["unavailable_scratch"]) == policy and not list(auto_job.glob("*.gplot"))
        run("fill", auto_job, *runtime)
        verify(next(auto_job.glob("*.gplot")))
        assert not list(policy.iterdir()) and not list(moved.iterdir())
    finally:
        policy.rmdir()
        moved.rename(policy)


def check_retired_external_owner(run, verify, root, runtime):
    # Interrupt before an optional filesystem receipt can replace the terminal checkpoint.
    job = root / "retained external assignment"
    scratch = root / "retained assignment scratch"
    job.mkdir()
    scratch.mkdir()
    external = [*runtime, "--construction", "external", "--batch-members", 1,
                "-t", scratch, "--temp-capacity-bytes", "64M"]
    run("fill", "--directory-only", job, "-k", 18, "-f", FARMER, "--pool-ph", POOL, "-S", SEED, "--group-members", 1,
        "--max-groups", 1, "--max-total-members", 1, "--capacity-bytes", "32M", "--leave-free", 0,
        *external, point="external-handoff-retired", code=86)
    run("fill", job, "--resume", *external)
    published, = job.glob("*.gplot")
    expected = digest(published)
    operator_name = job / "operator kept this group"
    published.rename(operator_name)
    inspected = json.loads(run("status", job, "--inspect", "--json").stdout)
    assert inspected["inspection_complete"] and inspected["destinations"][0]["completed_members"] == 1
    saved = root / "preserved original outside the assignment"
    operator_name.rename(saved)
    repaired = json.loads(run("fill", job, "--resume", *external, "--json").stdout.splitlines()[-1])
    recovered, = job.glob("*.gplot")
    assert repaired["generated_members"] == 1 and digest(recovered) == digest(saved) == expected
    verify(recovered)

    # A literal manifest filename resembling an old farm work key has no directory grant.
    literal = root / "literal external target"
    literal.mkdir()
    lookalike = literal / ("grow-group-" + "0" * 20 + ".gplot")
    group, k, strength, members, collection, memo = header(recovered)
    manifest = root / "literal external.tsv"
    manifest.write_text(f"{k} {strength} 0 {collection} gplot-v2-grouped {group} {memo} "
                        f"{json.dumps(str(literal), ensure_ascii=False)} {lookalike.name} {members}\n", encoding="utf-8")
    named = ["batch", manifest, *external]
    run(*named, point="external-handoff-retired", code=86)
    run(*named, "--resume")
    original = root / "preserved literal external object"
    lookalike.rename(original)
    shutil.copyfile(original, lookalike)
    refused = run("grow", lookalike, "--max-members", members + 1, *external, code=2)
    assert f"cannot verify the file identity of {lookalike}" in refused.stderr, refused.stderr
    assert digest(lookalike) == digest(original) == expected


def watch_status(command, log, *selectors, after_first=None, timeout=30):
    with log.open("w", encoding="utf-8") as output:
        watcher = subprocess.Popen(command("status", *selectors, "--watch", "--json"), stdout=output, stderr=subprocess.STDOUT,
                                   creationflags=subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0)
        try:
            deadline = time.monotonic() + timeout
            needed = 2
            while True:
                samples = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines() if line.startswith("{") and line.endswith("}")]
                if samples and after_first is not None:
                    after_first(samples[0])
                    after_first = None
                    needed = len(samples) + 1
                if len(samples) >= needed:
                    break
                assert watcher.poll() is None and time.monotonic() < deadline, log.read_text(encoding="utf-8")
                time.sleep(0.05)
            watcher.send_signal(signal.CTRL_BREAK_EVENT if os.name == "nt" else signal.SIGINT)
            assert watcher.wait(timeout=30) == 4, log.read_text(encoding="utf-8")
        finally:
            if watcher.poll() is None:
                watcher.kill()
                watcher.wait(timeout=30)
    return samples


def check_web_status(command, log, *selectors, parent=None, refresh=False):
    option = ["--web"] if parent is None else ["--web-dir", parent]
    with log.open("w", encoding="utf-8") as output:
        watcher = subprocess.Popen(command("status", *selectors, *option), stdout=output, stderr=subprocess.STDOUT,
                                   creationflags=subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0)
        try:
            deadline = time.monotonic() + 30
            while True:
                message = log.read_text(encoding="utf-8")
                opened = re.search(r"\[status\] Open (.+?index\.html) in a local browser", message)
                if opened:
                    break
                assert watcher.poll() is None and time.monotonic() < deadline, message
                time.sleep(0.05)
            page = Path(opened[1])
            if parent is not None:
                assert page.parent.parent.resolve() == parent.resolve()
            if refresh:
                initial = page.stat().st_mtime_ns
                while page.stat().st_mtime_ns == initial:
                    assert watcher.poll() is None and time.monotonic() < deadline, log.read_text(encoding="utf-8")
                    time.sleep(0.1)
            html = page.read_text(encoding="utf-8")
            assert "Read-only" in html and 'http-equiv="refresh"' in html and "Page updated" in html
            assert "will not be valid on Chia mainnet" in html
            assert "default-src 'none'" in html and "<script" not in html and "<form" not in html
            if os.name != "nt":
                assert page.parent.stat().st_mode & 0o077 == 0
                assert page.stat().st_mode & 0o077 == 0
            watcher.send_signal(signal.CTRL_BREAK_EVENT if os.name == "nt" else signal.SIGINT)
            assert watcher.wait(timeout=30) == 4, log.read_text(encoding="utf-8")
            assert not page.parent.exists()
            return html
        finally:
            if watcher.poll() is None:
                watcher.kill()
                watcher.wait(timeout=30)


def check_farm_replica_budget(run, verify, root):
    # A replica occupies space on each destination. The controller retains
    # one job, so a large farm must still start at the quoted RAM limit.
    paths = [root / f"replica-{i}" for i in range(64)]
    for path in paths:
        path.mkdir()
    runtime = ["--compute", "off", "-d", "cpu", "-j", 1, "--construction", "incremental",
               "--destination-temp", "off", "--window-bytes", "64K", "--checkpoint-bytes", "64K",
               "--batch-members", 1, "--directory-only"]
    fresh = ["-k", 18, "--farming-max-eligible-groups", 4, "--group-members", 1, "--max-groups", 1,
             "--max-total-members", 1, "--capacity-bytes", "2G", "--leave-free", 0,
             "-f", FARMER, "--pool-ph", POOL, "-S", SEED]
    preview = json.loads(run("plan", *paths, *runtime, *fresh, "-M", "512M", "--json").stdout)
    limit = f"{((preview['construction_minimum_bytes'] + (1 << 20) - 1) >> 20) + 1}M"
    # Windows archive checks run the group suite on the same volume while
    # these two commands flush progress on all 64 destinations.
    timeout = 360 if os.name == "nt" else 180
    run("fill", *paths, *runtime, *fresh, "-M", limit, point="published", code=86, timeout=timeout)
    run("drain", paths[0], "--policy-only", "--quiet")
    run("fill", *paths, *runtime, "--resume", "-M", limit, timeout=timeout)
    published, = (plot for path in paths for plot in path.glob("*.gplot"))
    verify(published)


def check_refused_extension(directory, expected, command):
    # Windows can lock a new destination before rejecting the extension.
    # Previews must leave it untouched, including any lock already present.
    current = snapshot(directory)
    lock = ".xchplot2.directory.lock"
    if os.name == "nt" and command == "fill" and lock in current.keys() - expected.keys():
        fixtures["check_directory_lock"](directory / lock)
        expected = {**expected, lock: current[lock]}
    assert current == expected, (command, directory, current, expected)
    return current


def check_extension_collisions(run, verify, root, runtime):
    # Reproduce an expansion on another copy of the same seeded job. A
    # matching file on any participating drive still owns its identity.
    additions = []
    for i in range(2):
        original, added = root / f"original {i}", root / f"added {i}"
        original.mkdir()
        added.mkdir()
        run("fill", "--directory-only", original, *runtime, "-k", 18, "-f", FARMER, "--pool-ph", POOL, "-S", SEED,
            "--group-members", 1, "--max-groups", 2, "--max-total-members", 2,
            "--capacity-bytes", "64M", "--leave-free", 0, "--quiet")
        extension = [original, added, *runtime, "--farming-max-eligible-groups", 8]
        additions.append(added)
        if not i:
            run("fill", "--directory-only", "--extend", *extension, "--quiet")
    expected = sorted(additions[0].glob("*.gplot"), key=lambda p: header(p)[4])
    assert len(expected) == 2
    review = root / "unoccupied extension.plan"
    run("plan", *extension, "--save-plan", review)
    for source, destination in zip(expected, [added, original]):
        archive = destination / "archived group"
        shutil.copyfile(source, archive)
        added_files = snapshot(added)
        for command in (["plan", *extension], ["fill", "--directory-only", "--extend", *extension],
                        ["fill", "--from-plan", review, *runtime]):
            before = snapshot(original, observations=False)
            refusal = run(*command, code=2)
            assert "already has a matching group" in refusal.stderr and str(archive) in refusal.stderr, refusal
            added_files = check_refused_extension(added, added_files, command[0])
            after = snapshot(original, observations=False)
            if "--extend" in command:
                # The coordinator records an unsuccessful policy request.
                for record in after.keys() - before.keys():
                    assert re.fullmatch(r"grow-farm\.update(\.lock|-[0-9a-f]{64}\.(request|accepted|refused))",
                                        Path(record).name), record
                    del after[record]
            assert after == before
        run("pause", original, "--policy-only", "--quiet")
        paused = root / "paused extension.plan"
        refusal = run("plan", *extension, "--save-plan", paused, code=2)
        assert str(archive) in refusal.stderr and not paused.exists()
        run("resume", original, "--policy-only", "--quiet")
        archive.unlink()
    run("fill", "--from-plan", review, *runtime, "--quiet")
    assert sorted(digest(p) for p in added.glob("*.gplot")) == sorted(map(digest, expected))
    verify(next(added.glob("*.gplot")))

    # A wider limit on the same drive also admits fresh identities. Review
    # with an empty archive, then hide a matching file before applying it.
    limited, extra = root / "one group", root / "independent addition"
    limited.mkdir()
    extra.mkdir()
    run("fill", "--directory-only", limited, *runtime, "-k", 18, "-f", FARMER, "--pool-ph", POOL, "-S", SEED,
        "--group-members", 1, "--max-groups", 1, "--max-total-members", 1,
        "--capacity-bytes", "64M", "--leave-free", 0, "--quiet")
    limits = [limited, *runtime, "--max-groups", 2, "--max-total-members", 2, "--farming-max-eligible-groups", 8]
    review = root / "wider limit.plan"
    run("plan", *limits, "--save-plan", review)
    plan = private_record(limited, "grow-farm.plan")
    previous = plan.read_bytes()
    archive = limited / "archive"
    archive.mkdir()
    second = max(original.glob("*.gplot"), key=lambda p: header(p)[4])
    copy = archive / "renamed"
    shutil.copyfile(second, copy)
    commands = (["plan", *limits], ["fill", "--update", *limits], ["fill", "--from-plan", review, *runtime])
    if os.name == "posix" and os.geteuid() != 0:
        archive.chmod(0)
        try:
            for command in commands:
                refused = run(*command, code=2)
                assert str(archive) in refused.stderr and plan.read_bytes() == previous, refused
        finally:
            archive.chmod(0o700)
    for command in commands:
        refused = run(*command, code=2)
        assert str(copy) in refused.stderr and plan.read_bytes() == previous, refused

    # With the original one-group limit, the next ordinal on this completed
    # lane is only a placeholder. A different drive can start independently.
    run("fill", "--directory-only", "--extend", limited, extra, *runtime, "--farming-max-eligible-groups", 8, "--quiet")
    added_file, = extra.glob("*.gplot")
    assert len(list(limited.glob("*.gplot"))) == 1 and digest(copy) == digest(second) != digest(added_file)
    verify(added_file)


def check_external_expansion(run, verify, root, runtime):
    # Existing files can be finished from checkpoints. A newly attached
    # drive needs a fresh scratch grant before the expansion is committed.
    old, new, temp = (root / name for name in ("original drive", "extra drive", "extra scratch"))
    for directory in (old, new, temp):
        directory.mkdir()
    run("fill", old, *runtime, "-k", 18, "-f", FARMER, "--pool-ph", POOL, "-S", SEED,
        "--group-members", 2, "--farming-future-filter-bits", 0, "--farming-max-eligible-groups", 2,
        "--max-groups", 2, "--max-total-members", 3, "--capacity-bytes", "32M", "--leave-free", 0,
        "--temp-dir", temp, "--destination-temp", "off", "--scratch-write-limit", "64KiB/day", "--quiet")
    original = private_record(old, "grow-farm.plan")
    before = digest(original)
    request = [old, new, *runtime, "--construction", "external", "--batch-members", 1,
               "--destination-temp", "off", "--farming-max-eligible-groups", 4]
    preview = root / "extension.plan"
    new_files = {}
    for extra, hint in (([], "--temp-dir"),
                        (["--temp-dir", temp, "--scratch-write-limit", "unlimited", "--temp-capacity-bytes", "64KiB"], "--temp-capacity-bytes"),
                        (["--temp-dir", temp], "--scratch-write-limit"),
                        (["--temp-dir", temp, "--scratch-write-limit", "64KiB"], "--scratch-write-limit")):
        refused = run("plan", *request, *extra, "--save-plan", preview, code=2)
        assert hint in refused.stderr and not preview.exists(), refused.stderr
        check_refused_extension(new, new_files, "plan")
        refused = run("fill", "--extend", *request, *extra, "--quiet", code=2)
        assert hint in refused.stderr, refused.stderr
        new_files = check_refused_extension(new, new_files, "fill")
        assert digest(original) == before and not any(temp.iterdir())
    enough = [*request, "--temp-dir", temp, "--temp-capacity-bytes", "32MiB", "--scratch-write-limit", "unlimited"]
    run("plan", *enough, "--save-plan", preview)
    run("fill", "--extend", *enough, "--quiet")
    assert digest(original) == digest(private_record(new, "grow-farm.plan")) != before
    verify(next(new.glob("*.gplot")))

    # A small fresh grant can fit even though the original drive needs a
    # larger saved grant. Check both jobs before writing a new revision.
    started, extra, scratch, other = (root / name for name in
                                      ("interrupted", "empty", "held scratch", "other scratch"))
    for directory in (started, extra, scratch, other):
        directory.mkdir()
    common = [*runtime, "--batch-members", 1, "--destination-temp", "off"]
    run("fill", started, *common, "-k", 18, "-f", FARMER, "--pool-ph", POOL, "-S", SEED,
        "--group-members", 3, "--farming-future-filter-bits", 0, "--farming-max-eligible-groups", 2,
        "--max-groups", 2, "--max-total-members", 6, "--capacity-bytes", "32M", "--leave-free", 0,
        "--construction", "external", "--temp-dir", scratch, "--temp-capacity-bytes", "32M",
        point="external-run-after-checkpoint", code=86)
    request = [started, extra, *common, "--farming-max-eligible-groups", 4]
    plan = private_record(started, "grow-farm.plan")
    before = digest(plan), snapshot(scratch)
    extra_files = {}
    for mode in ("auto", "external"):
        for selected, limit, hint in ((other, "32M", "--temp-dir"), (scratch, "3M", "--temp-capacity-bytes")):
            options = [*request, "--construction", mode, "--temp-dir", selected, "--temp-capacity-bytes", limit]
            for action in (["plan"], ["fill", "--extend"]):
                refused = run(*action, *options, "--quiet", code=2)
                assert hint in refused.stderr, refused.stderr
                extra_files = check_refused_extension(extra, extra_files, action[0])
                assert (digest(plan), snapshot(scratch)) == before and not any(other.iterdir())
    # The same capacity can be used again after the interrupted group completes.
    enough = [*request, "--construction", "external", "--temp-dir", scratch, "--temp-capacity-bytes", "32M"]
    run("plan", *enough, "--quiet")
    run("fill", "--extend", *enough, "--quiet")
    verify(next(started.glob("*.gplot")))
    verify(next(extra.glob("*.gplot")))

    # A completed group can leave unrelated data behind in a retired
    # scratch directory. It still counts against the next writer's cap.
    done, empty, held = (root / name for name in ("finished group", "new drive", "preserved scratch"))
    for directory in (done, empty, held):
        directory.mkdir()
    run("fill", done, *common, "-k", 18, "-f", FARMER, "--pool-ph", POOL, "-S", SEED,
        "--group-members", 3, "--farming-future-filter-bits", 0, "--farming-max-eligible-groups", 2,
        "--max-groups", 2, "--max-total-members", 6, "--capacity-bytes", "32M", "--leave-free", 0,
        "--construction", "external", "--temp-dir", held, "--temp-capacity-bytes", "32M",
        point="external-handoff-retired", code=86)
    namespace, = (p for p in held.iterdir() if p.is_dir())
    preserved = namespace / "preserved"
    preserved.write_bytes(os.urandom(32768))
    request = [done, empty, *common, "--construction", "auto", "--farming-max-eligible-groups", 4, "-t", held]
    plan = private_record(done, "grow-farm.plan")
    empty_files = {}
    for published in (False, True):
        if published:
            run("fill", done, "--resume", *common, "--construction", "auto", "-t", held, "--quiet")
            assert list(done.glob("*.gplot")) and preserved.is_file()
        before = digest(plan), snapshot(held)
        for action in (["plan"], ["fill", "--extend"]):
            refused = run(*action, *request, "--temp-capacity-bytes", "1K", "--quiet", code=2)
            assert str(held) in refused.stderr and "--temp-capacity-bytes" in refused.stderr, refused.stderr
            empty_files = check_refused_extension(empty, empty_files, action[0])
            assert (digest(plan), snapshot(held)) == before
    run("fill", "--extend", *request, "--temp-capacity-bytes", "32M", "--quiet")
    assert snapshot(held) == before[1]
    verify(next(empty.glob("*.gplot")))


def check_farm_guided_plans(run, command, verify, root):
    directory = root / "guided ' farm"
    directory.mkdir()
    runtime = ["--compute", "off", "-d", "cpu", "-M", "512M", "-j", 1,
               "--window-bytes", "64K", "--checkpoint-bytes", "64K"]
    admission = [directory, "--compute", "off", "--backend", "cpu", "--workers", 1,
                 "--construction", "incremental", "--group-members", 1, "--max-groups", 1,
                 "--max-total-members", 1, "--leave-free", 0, "--window-bytes", "64K"]
    unavailable = [directory, "--compute", "off", "-k", 18, "-M", "512M", "--capacity-bytes", "64M",
                   "--max-total-members", 1, "--leave-free", 0]
    for selection in (["--devices", "gpu987"], ["--backend", "gpu", "--device", 987],
                      ["--devices", "pci:ffff:ff:1f.7"]):
        review = root / "blocked GPU.plan"
        for action in (["plan"], ["fill", "--plan-only"]):
            result = run(*action, *unavailable, *selection, "--save-plan", review, "--json", code=2,
                         environment=CPU_ENVIRONMENT)
            blocked = json.loads(result.stdout)
            assert blocked["farming_feasible"] and not blocked["feasible"] and not review.exists(), blocked
            assert blocked["gpu_inventory"] == "unavailable" and blocked["construction_ram"] == "unassessed"
            assert "GPU" in blocked["infeasibility_reason"] and "--devices cpu" in blocked["construction_next"]
            assert "devices -v" not in blocked["infeasibility_reason"] and "devices -v" in blocked["construction_next"]
        failed = run("fill", "--directory-only", *unavailable, *selection, "-f", FARMER, "--pool-ph", POOL,
                     code=2, environment=CPU_ENVIRONMENT)
        assert (failed.stdout + failed.stderr).count("devices -v") == 1 and not list(directory.iterdir()), failed
    for k, cap, space in ((18, "16M", "64M"), (28, "160M", "4G")):
        bounded = [*admission, "-k", k, "-M", cap, "--capacity-bytes", space]
        for action in (("plan",), ("fill", "--plan-only")):
            plan = json.loads(run(*action, *bounded, "--json", code=2).stdout)
            assert plan["farming_feasible"] and not plan["feasible"] and plan["construction_ram"] == "insufficient", plan
            assert plan["construction_minimum_bytes"] > plan["construction_budget_bytes"] == int(cap[:-1]) << 20
            assert plan["construction_budget_source"] == "--max-host-ram" and "cpu_generation_passes" not in plan
            assert "--max-host-ram" in plan["infeasibility_reason"]
        guidance = run("plan", *bounded, "-v", code=2).stdout
        assert "construction is blocked" in guidance and "raise --max-host-ram" in guidance
        assert "raise --max-host-ram" in plan["construction_next"] and "MiB" in plan["infeasibility_reason"]
        if k == 18:
            # The codec allocation grows with the host limit. Following the
            # recommendation must not trigger another request for more RAM.
            hint = re.search(r"raise --max-host-ram to (\d+M)", guidance)
            assert hint, guidance
            retry = [*admission, "-k", k, "--capacity-bytes", space, "--json"]
            advised = json.loads(run("plan", *retry, "-M", hint[1]).stdout)
            assert advised["feasible"] and advised["construction_ram"] == "minimum-fits", advised
            minimum = int(re.search(r"\((\d+) bytes\)", plan["infeasibility_reason"])[1])
            assert json.loads(run("plan", *retry, "-M", minimum).stdout)["feasible"]
            assert json.loads(run("plan", *retry, "-M", minimum - 1, code=2).stdout)["construction_ram"] == "insufficient"
    fits = json.loads(run("plan", *admission, "-k", 18, "-M", "512M", "--capacity-bytes", "64M", "--json").stdout)
    assert fits["farming_feasible"] and fits["feasible"] and fits["construction_ram"] == "minimum-fits", fits
    assert fits["cpu_generation_passes"] == 1 and "cpu_single_pass_bytes" not in fits
    # Use the reported limit for the next preview, including any extra
    # codec RAM. Small CI runners can have less than one k28 worker free.
    local = [*admission, "-k", 28, "--capacity-bytes", "4G", "--member-storage", "compact"]
    preview = json.loads(run("plan", *local, "-M", "3456M", "--json", code=(0, 2)).stdout)
    if preview["construction_ram"] == "minimum-fits":
        assert preview["cpu_generation_passes"] == 3, preview
        target = preview["cpu_single_pass_bytes"]
        assert target > 3840 << 20 and target % (1 << 20) == 0
        human = run("plan", *local, "-M", "3456M").stdout
        assert "3 passes" in human and f"{(target + (1 << 20) - 1) >> 20} MiB including assembly" in human
        for limit, passes in ((target - 1, 2), (target, 1)):
            retry = json.loads(run("fill", "--plan-only", *local, "-M", limit, "--json", code=(0, 2)).stdout)
            if retry["construction_budget_bytes"] == limit:
                assert retry["cpu_generation_passes"] == passes, retry
            else:
                assert retry["construction_budget_source"] == "available host memory"
    else:
        assert preview["construction_budget_source"] == "available host memory", preview
    # Selecting one CPU node must leave the same RAM available as a direct
    # CPU job. Neither an explicit thread cap nor an unusable GPU can force
    # a private transport partition that makes an otherwise viable job fail.
    node = available_cpu_node(run("devices", environment=CPU_ENVIRONMENT).stdout)
    direct = [directory, "--compute", "off", "--capacity-bytes", "4G",
              "--group-members", 1, "--max-total-members", 1, "--leave-free", 0, "--workers", 1,
              "--max-vram", "1M", "--member-storage", "compact", "--json"]
    small = [*direct, "-M", "3456M"]
    for selection in (["-d", node], ["-d", node, "--offer-ram", "4G"], ["-d", "all"], ["-d", node, "-s", 17],
                      ["--offer-cpus", 1], ["--offer-cpus", 1, "-k", 28], ["--offer-vram", "1M"]):
        quote = json.loads(run("plan", *small, *selection, code=(0, 2), environment=CPU_ENVIRONMENT).stdout)
        if quote["construction_budget_source"] == "available host memory":
            continue
        assert quote["construction_budget_bytes"] == 3456 << 20 and quote["cpu_generation_passes"] == 3, quote
    limited = json.loads(run("plan", *small, "-d", node, "--offer-ram", "1G",
                             code=2, environment=CPU_ENVIRONMENT).stdout)
    assert limited["construction_ram"] == "insufficient", limited
    hint = re.search(r"raise --offer-ram to (\d+M)", limited["construction_next"])
    assert hint, limited
    if limited["construction_budget_source"] == "--offer-ram":
        assert limited["construction_budget_bytes"] == 1 << 30
        retry = json.loads(run("plan", *small, "-d", node, "--offer-ram", hint[1],
                               code=(0, 2), environment=CPU_ENVIRONMENT).stdout)
        if retry["construction_budget_source"] != "available host memory":
            assert retry["feasible"] and retry["cpu_generation_passes"] == 3, retry
            assert retry["cpu_single_pass_offer_bytes"] > retry["construction_minimum_bytes"]
    # More host RAM must not turn an eligible CPU into a separate worker
    # whose receive buffers leave the writer short of RAM.
    for extra in (["--offer-cpus", 1], ["-d", node, "--offer-ram", "4G"]):
        quote = json.loads(run("plan", *direct, "-M", "5G", *extra, code=(0, 2), environment=CPU_ENVIRONMENT).stdout)
        if quote["construction_budget_source"] != "available host memory":
            assert quote["construction_budget_bytes"] == 5 << 30 and quote["cpu_generation_passes"] == 1, quote
    assert not list(directory.iterdir())
    # A compact CPU producer shares the job limit with the group writer.
    # Quoting a larger limit must not move the minimum for the same work.
    shared = [*local, "--construction", "auto", "--window-bytes", "16M", "--json"]
    minimum = None
    for limit, passes in ((3200, None), (3456, 3), (3712, 2), (4096, 1), (5120, 1)):
        quote = json.loads(run("plan", *shared, "-M", f"{limit}M", code=(0, 2)).stdout)
        if minimum is None:
            minimum = quote["construction_minimum_bytes"]
            assert 3200 << 20 < minimum < 3456 << 20, quote
        assert quote["construction_minimum_bytes"] == minimum, quote
        if quote["construction_budget_bytes"] == limit << 20:
            assert quote.get("cpu_generation_passes") == passes, quote
            if passes and passes > 1:
                assert quote["cpu_single_pass_bytes"] <= 4096 << 20, quote
    # A manually widened assembly window still has to fit.
    wide = json.loads(run("plan", *shared, "--window-bytes", "64M", "-M", "4G", code=(0, 2)).stdout)
    if wide["construction_budget_bytes"] == 4 << 30:
        assert wide["cpu_generation_passes"] == 2 and wide["cpu_single_pass_bytes"] > 4 << 30, wide
    if os.name != "nt":
        # The printed command should run verbatim with side-by-side installs,
        # quoted paths and command-line overrides of the user's [fill] defaults.
        program = directory.parent / "user's xchplot2-cuda"
        program.symlink_to(command("plan")[0])
        for verb in ("plan", "fill", "verify", "bench"):
            help_text = subprocess.check_output([program, verb, "--help"], text=True)
            assert shlex.split(help_text.splitlines()[0])[:3] == ["Usage:", str(program), verb], help_text
        config = root / "user's settings.toml"
        config.write_text('[fill]\npaths-from = "unrelated.list"\npace = "1/day"\nio-overlap = "off"\n'
                          'max-vram = "1G"\nharvester = "missing-profile.json"\n')
        review = root / "user's plan"
        overrides = ["--config", config, "--max-vram", "0", "--vram-margin", "0",
                     "--pace", "unlimited", "--io-overlap", "on", "--checkpoint-bytes", "auto", "--harvester", "off"]
        preview = subprocess.run([program, "fill", "--plan-only", *map(str, admission), "-k", "18", "-M",
                                  "512M", "--capacity-bytes", "64M", "--save-plan", review, *map(str, overrides)],
                                 check=True, text=True, capture_output=True, timeout=60)
        argv = shlex.split(next(line[6:] for line in preview.stdout.splitlines() if line.startswith("Next: ")))
        assert argv[:4] == [str(program), "fill", "--from-plan", str(review)]
        for flag, value in zip(overrides[::2], overrides[1::2]):
            assert argv[argv.index(flag) + 1] == str(value), argv
        subprocess.run([*argv[:-4], "--plan-only"], check=True, text=True, capture_output=True, timeout=60)
        # A CPU-only preview must not pin future pool work to the CPU. Local
        # monitoring uses the selected installation and the reviewed limits.
        config.write_text('[fill]\nresume = true\nharvester = "missing-profile.json"\n')
        local = ["--harvester", "local", "--chia-root", root / "reader's root",
                 "--chia-executable", root / "missing-chia", "--backend", "auto"]
        preview = run("plan", *unavailable, "--config", config, "--no-resume", *local,
                      "--compute", "auto", "--compute-directory", root / "reader preview pool",
                      "--farming-memory-bytes", 1, "--alternative", "memory", "--save-plan", root / "local.plan",
                      environment=CPU_ENVIRONMENT)
        argv = shlex.split(next(line[6:] for line in preview.stdout.splitlines() if line.startswith("Next: ")))
        assert "--no-resume" in argv, argv
        for flag, value in zip(local[::2], local[1::2]):
            assert argv[argv.index(flag) + 1] == str(value), argv
        replay = json.loads(run(*argv[1:-4], "--plan-only", "--json", environment=CPU_ENVIRONMENT).stdout)
        assert replay["feasible"] and replay["memory_bytes"] == replay["required_reader_memory_bytes"], replay
        refused = run(*argv[1:-4], "--plan-only", "--farming-memory-bytes", 1, code=2, environment=CPU_ENVIRONMENT)
        assert "--farming-memory-bytes differs" in refused.stderr
        # The saved layout contains an imported profile. It should not
        # depend on that file or pick up an unrelated configured local reader.
        config.write_text('[fill]\nreplot = true\nharvester = "local"\nchia-root = "unused root"\nchia-executable = "unused chia"\n')
        profile = root / "portable reader.json"
        run("plan", "--farming-cores", 3, "--save-profile", profile)
        preview = run("fill", "--plan-only", *unavailable, "-d", "cpu", "--config", config, "--no-replot",
                      "--harvester", profile, "--save-plan", root / "imported.plan")
        argv = shlex.split(next(line[6:] for line in preview.stdout.splitlines() if line.startswith("Next: ")))
        assert "--no-replot" in argv and argv[argv.index("--harvester") + 1] == "off" and str(profile) not in argv, argv
        profile.rename(root / "offline reader.json")
        replay = json.loads(run(*argv[1:-4], "--plan-only", "--json").stdout)
        assert replay["feasible"] and replay["harvester_cores"] == 3, replay
        refused = run(*argv[1:-4], "--plan-only", "--chia-root", root, code=2)
        assert "--harvester local" in refused.stderr
        paced = run(*argv[1:-4], "--plan-only", "--pace", "transition").stdout
        assert "--chia-root" in paced and "--chia-executable" in paced
        assert not list(directory.iterdir())
    # A fresh automatic fill on a CPU-only host must price the same local
    # producer, even if the single NUMA node needs no private worker service.
    pool = root / "CPU-only preview pool"
    # A default fill keeps the listener when it fits. Following the CPU
    # recommendation should buy a single pass without disabling the pool.
    automatic_compact = [*shared, "--compute", "auto", "--compute-directory", pool]
    pooled = json.loads(run("plan", *automatic_compact, "-M", "3456M", "--json",
                            code=(0, 2), environment=CPU_ENVIRONMENT).stdout)
    if pooled["construction_ram"] == "minimum-fits":
        direct = json.loads(run("plan", *shared, "-M", "3456M", environment=CPU_ENVIRONMENT).stdout)
        broker = pooled["cpu_broker_bytes"]
        assert broker > 0 and pooled["cpu_single_pass_bytes"] == direct["cpu_single_pass_bytes"] + broker
        assert pooled["construction_minimum_bytes"] == direct["construction_minimum_bytes"]
        for limit, passes in ((pooled["cpu_single_pass_bytes"] - 1, 2), (pooled["cpu_single_pass_bytes"], 1)):
            retry = json.loads(run("fill", "--plan-only", *automatic_compact, "-M", limit,
                                   code=(0, 2), environment=CPU_ENVIRONMENT).stdout)
            if retry["construction_budget_bytes"] == limit:
                assert retry["cpu_generation_passes"] == passes, retry
    assert not pool.exists() and not list(directory.iterdir())
    automatic = [directory, "--compute-directory", pool, "--max-total-members", 1, "--workers", 1,
                 "--member-storage", "raw", "-k", 18, "--capacity-bytes", "64M", "-M", "16M"]
    for compute in ([], ["--compute", "off"]):
        for action in (["plan"], ["fill", "--plan-only"]):
            plan = json.loads(run(*action, *automatic, *compute, "--json", code=2, environment=CPU_ENVIRONMENT).stdout)
            assert plan["farming_feasible"] and not plan["feasible"] and plan["construction_ram"] == "insufficient", plan
        refused = run("fill", "--directory-only", *automatic, *compute, "-f", FARMER, "--pool-ph", POOL, "--seed", SEED,
                      code=2, environment=CPU_ENVIRONMENT)
        assert "--max-host-ram" in refused.stderr and not list(directory.iterdir()) and not pool.exists()
    remote = json.loads(run("plan", *automatic, "-k", 28, "-M", "256M", "--capacity-bytes", "4G",
                            "--json", environment=CPU_ENVIRONMENT).stdout)
    assert remote["feasible"] and remote["construction_ram"] == "local-insufficient" and not pool.exists(), remote
    guidance = run("plan", *automatic, "-k", 28, "-M", "256M", "--capacity-bytes", "4G", environment=CPU_ENVIRONMENT).stdout
    assert "needs a pool worker or more local RAM" in guidance and "compute join" in guidance and not pool.exists()
    if sys.platform.startswith("linux"):
        import resource

        def cap_memory(which):
            soft, hard = resource.getrlimit(which)
            ceiling = min(value for value in (2 << 30, soft, hard) if value != resource.RLIM_INFINITY)
            resource.setrlimit(which, (ceiling, ceiling))

        options = [*admission, "-k", 28, "--capacity-bytes", "4G", "--json"]
        for which in (resource.RLIMIT_AS, resource.RLIMIT_DATA):
            for action in (["plan"], ["plan", "--max-host-ram", "16G"], ["fill", "--plan-only"],
                           ["fill", "--directory-only", "-f", FARMER, "--pool-ph", POOL, "--seed", SEED]):
                result = subprocess.run(command(*action, *options), preexec_fn=lambda: cap_memory(which),
                                        capture_output=True, text=True, encoding="utf-8", timeout=60)
                assert result.returncode == 2, (which, action, result.stdout, result.stderr)
                plan = json.loads(result.stdout)
                assert plan["farming_feasible"] and plan["construction_ram"] == "insufficient", plan
                assert "available host memory" in plan["infeasibility_reason"]
                assert not list(directory.rglob("grow-farm.plan*"))
    assert not list(directory.iterdir())
    blocked_fill = root / "raw construction RAM"
    blocked_fill.mkdir()
    raw = [blocked_fill, *admission[1:], "-k", 18, "--member-storage", "raw", "--capacity-bytes", "64M",
           "-f", FARMER, "--pool-ph", POOL, "--seed", SEED]
    result = run("fill", "--directory-only", *raw, "-M", "16M", "--quiet", code=2)
    assert "--max-host-ram" in result.stderr and not list(blocked_fill.rglob("grow-farm.plan*"))
    run("fill", "--directory-only", *raw, "-M", "512M", "--quiet")
    verify(next(blocked_fill.glob("*.gplot")))
    # External construction also pays for scratch readers and the write
    # queue. A wider group can need more readers even with one CPU worker.
    for storage, count in (("raw", 1), ("compact", 6)):
        external = root / f"external {storage}"
        scratch = root / f"external scratch {storage}"
        external.mkdir()
        scratch.mkdir()
        job = [external, "--compute", "off", "-d", node, "--workers", 1, "-k", 18, "--capacity-bytes", "64M",
               "--group-members", count, "--max-total-members", count, "--max-groups", 1, "--leave-free", 0,
               "--member-storage", storage, "--window-bytes", "4M", "--construction", "external",
               "--temp-dir", scratch, "--temp-capacity-bytes", "128M", "--destination-temp", "off",
               "-f", FARMER, "--pool-ph", POOL, "-S", SEED]
        quote = json.loads(run("plan", *job, "-M", "100M", "--json", code=2).stdout)
        assert quote["construction_ram"] == "insufficient", quote
        hint = re.search(r"raise --max-host-ram to (\d+M)", quote["construction_next"])
        assert hint and hint[0] in run("fill", "--directory-only", *job, "-M", "100M", code=2).stderr, quote
        assert not list(external.iterdir()) and not list(scratch.iterdir())
        run("fill", "--directory-only", *job, "-M", hint[1], "--quiet")
        published, = external.glob("*.gplot")
        verify(published)
    # Both independent limits can be too low. Quote them together and
    # admit a real member at the recommended values.
    capped = root / "limited generation"
    capped.mkdir()
    job = [capped, "--compute", "off", "-d", node, "--workers", 1, "-k", 18, "--capacity-bytes", "64M",
           "--group-members", 1, "--max-total-members", 1, "--leave-free", 0, "-f", FARMER, "--pool-ph", POOL, "-S", SEED]
    blocked = run("fill", "--directory-only", *job, "-M", "160M", "--offer-ram", "8M", code=2)
    assert not list(capped.iterdir())
    suggestions = dict(re.findall(r"raise (--[a-z-]+) to (\d+M)", blocked.stderr))
    assert suggestions.keys() == {"--max-host-ram", "--offer-ram"}, blocked
    run("fill", "--directory-only", *job, "--max-host-ram", suggestions["--max-host-ram"], "--offer-ram", suggestions["--offer-ram"])
    verify(next(capped.glob("*.gplot")))
    # A loaded local reader on the destination must not take the RAM that
    # admits the only available CPU producer. The idle log needs no RPC.
    monitored = root / "tight monitored fill"
    reader = root / "tight fill reader"
    installed = reader / "bin"
    monitored.mkdir(); installed.mkdir(parents=True)
    (reader / "config").mkdir(); (reader / "log").mkdir()
    (reader / "log/debug.log").touch()
    (reader / "config/config.yaml").write_text(
        "self_hostname: localhost\nharvester:\n  num_threads: 1\n  plot_directories:\n  - " +
        json.dumps(str(monitored)) + "\n  logging:\n    log_filename: log/debug.log\n", encoding="utf-8")
    shutil.copy2(sys.executable, installed / ("chia.exe" if os.name == "nt" else "chia"))
    environment = {"CHIA_ROOT": str(reader), "PATH": str(installed) + os.pathsep + os.environ["PATH"]}
    run("fill", "--directory-only", monitored, *admission[1:], "-k", 24, "-M", "784M", "--capacity-bytes", "256M",
        "-f", FARMER, "--pool-ph", POOL, "--seed", SEED, "--quiet", environment=environment)
    verify(next(monitored.glob("*.gplot")))
    check_farm_replica_budget(run, verify, root)
    check_farm_scratch_recovery(run, verify, root, runtime)
    fresh = root / "fresh resource limits"
    fresh.mkdir()
    for args, code in ((["fill", fresh, *runtime, "-k", 18, "--max-total-members", 1], 2),
                       (["plot", "-k", 18, "-o", fresh], 1)):
        missing = run(*args, code=code).stderr
        assert "-f FARMER_KEY -c POOL_ADDRESS" in missing and "--seed" not in missing
        assert "chia keys show" in missing and "chia plotnft show" in missing
        farmer = run(*args, "--pool-ph", POOL, code=code).stderr
        assert "-f FARMER_KEY" in farmer and "-c POOL_ADDRESS" not in farmer, farmer
        contract = run(*args, "-f", FARMER, code=code).stderr
        assert "-c POOL_ADDRESS" in contract and "--pool-ph" in contract and "-f FARMER_KEY" not in contract, contract
        assert not list(fresh.iterdir())
    mistaken = root / "file instead of destination"
    mistaken.write_bytes(b"unrelated file")
    mistake = run("plan", mistaken, code=2)
    assert "opened as a saved preview" in mistake.stderr and str(mistaken) in mistake.stderr and "--save-plan" in mistake.stderr
    assert mistaken.read_bytes() == b"unrelated file"
    capped = [fresh, *runtime, "-k", 28, "--max-total-members", 1, "--capacity-bytes", "4M"]
    assert "no members forecast to fit" in run("plan", *capped).stdout
    assert "--capacity-bytes" in json.loads(run("plan", *capped, "--json").stdout)["construction_next"]
    no_room = run("plan", fresh, *runtime, "--leave-free", shutil.disk_usage(fresh).total + (128 << 20), code=2)
    assert str(fresh) in no_room.stderr and "--leave-free" in no_room.stderr and "Free space" in no_room.stderr
    assert Path(no_room.args[0]).name in no_room.stderr and " plan --replot." in no_room.stderr
    assert not list(fresh.iterdir())
    if sys.platform.startswith("linux") and os.access("/dev/shm", os.W_OK):
        # Exercise different filesystem capacities without filling either one.
        with tempfile.TemporaryDirectory(dir="/dev/shm", prefix="xchplot2-full-drive-") as mounted:
            smaller = Path(mounted)
            # Other jobs can release space in /dev/shm between preview and
            # restart. Keep this drive below the threshold for the whole test.
            ceiling = shutil.disk_usage(smaller).total
            if ceiling + (128 << 20) < shutil.disk_usage(fresh).free and smaller.stat().st_dev != fresh.stat().st_dev:
                mixed = [smaller, fresh, *runtime, "-k", 18, "--group-members", 1, "--max-total-members", 1,
                         "--max-groups", 1, "--destination-temp", "off", "--leave-free", ceiling + (16 << 20)]
                preview = json.loads(run("plan", *mixed, "--json").stdout)
                assert preview["required_destinations"] == 1
                skipped, = preview["skipped_full_destinations"]
                assert Path(skipped["directory"]) == smaller and skipped["available_bytes"] < skipped["leave_free_bytes"]
                review = root / "one available drive.plan"
                run("plan", *mixed, "--save-plan", review)
                assert "Skipped" in run("fill", "--directory-only", *mixed, "-f", FARMER, "--pool-ph", POOL).stderr
                verify(next(fresh.glob("*.gplot")))
                run("fill", *mixed)
                assert not list(smaller.iterdir())
    # The historical allocation fixture below needs one collection slot per family.
    limits = ["--directory-only", "-k", 18, "--group-members", 2, "--farming-future-filter-bits", 0, "--max-groups", 2,
              "--max-total-members", 3, "--capacity-bytes", "32M", "--leave-free", 0,
              "--destination-temp", "off"]
    for command_prefix in (["plan"], ["fill", "--plan-only"], ["fill"]):
        options = [*command_prefix, directory, *runtime, *limits, "-f", FARMER, "--pool-ph", POOL,
                   "--farming-max-eligible-groups", 2, "--construction", "external", "--json"]
        assert "--temp-dir" in run(*options, code=2).stderr
        assert "scratch" in run(*options, "--temp-dir", root / "missing", code=2).stderr
        saved = root / "insufficient scratch.plan"
        save = [] if command_prefix == ["fill"] else ["--save-plan", saved]
        refused = run(*options, "--temp-dir", root, "--temp-capacity-bytes", "64KiB", *save, code=2)
        assert "--temp-capacity-bytes" in refused.stderr and "--construction auto" in refused.stderr
        assert "--max-host-ram" not in refused.stderr and not saved.exists() and not any(directory.iterdir())
        for allowance in ("64KiB", "64KiB/day"):
            refused = run(*options, "--temp-dir", root, "--scratch-write-limit", allowance, *save, code=2)
            assert "--scratch-write-limit" in refused.stderr and "65536 bytes remain" in refused.stderr
            assert "--construction incremental" in refused.stderr and not saved.exists()
            assert ("entire daily limit" in refused.stderr) == allowance.endswith("/day")
        if command_prefix != ["fill"]:
            assert json.loads(run(*options, "--temp-dir", root).stdout)["farming_plan"]
        assert not any(directory.iterdir())
    check_extension_collisions(run, verify, root, runtime)
    check_external_expansion(run, verify, root, ["--directory-only", *runtime])
    for mode in (["--scratch-write-limit", 0], ["--construction", "incremental"]):
        forecast = json.loads(run("plan", *unavailable, *mode, "--temp-dir", root, "--json").stdout)["completion_forecast"]
        assert "scratch I/O" not in forecast["unmeasured_costs"], forecast
    serial = root / "reused scratch"
    serial.mkdir()
    result = json.loads(run("fill", "--directory-only", serial, *runtime, "-k", 18, "-f", FARMER, "--pool-ph", POOL, "-S", SEED,
                            "--construction", "external", "--batch-members", 1, "--group-members", 3,
                            "--max-groups", 3, "--max-total-members", 9, "--farming-max-eligible-groups", 3,
                            "--farming-future-filter-bits", 0, "--generation-overlap", "off",
                            "--capacity-bytes", "32M", "--leave-free", 0, "--destination-temp", "off",
                            "--temp-dir", root, "--temp-capacity-bytes", "3M", "--scratch-write-limit", "64M",
                            "--json").stdout.splitlines()[-1])
    assert result["members"] == 9 and 0 < result["scratch_peak_bytes"] <= 3 << 20, result
    without_scratch = root / "write-limited farm"
    without_scratch.mkdir()
    result = json.loads(run("fill", "--directory-only", without_scratch, *runtime, "-k", 18, "-f", FARMER, "--pool-ph", POOL,
                            "--group-members", 3, "--max-total-members", 3, "--batch-members", 1,
                            "--temp-dir", root, "--scratch-write-limit", 0, "--json").stdout.splitlines()[-1])
    assert result["members"] == 3 and result["scratch_peak_bytes"] == 0, result
    assert "--scratch-write-limit" in result["construction_choice_reason"], result
    verify(next(without_scratch.glob("*.gplot")))

    # This allowance covers the staged runs, but not an unnecessary second
    # copy. The final batch stays in RAM and the packer reads each run once.
    direct_pack = root / "direct pack"
    direct_pack.mkdir()
    result = json.loads(run("fill", "--directory-only", direct_pack, *runtime, "-k", 18, "-f", FARMER, "--pool-ph", POOL,
                            "-S", SEED, "--group-members", 6, "--max-total-members", 6, "--batch-members", 2,
                            "--temp-dir", root, "--scratch-write-limit", "9MiB", "--json").stdout.splitlines()[-1])
    assert result["members"] == 6 and result["staged_batches"] == 2 and result["merge_passes"] == 0, result
    assert 0 < result["read_bytes"] < result["final_bytes"], result
    verify(next(direct_pack.glob("*.gplot")))

    scratch_job, scratch = root / "scratch-restricted farm", root / "separate scratch"
    scratch_job.mkdir()
    scratch.mkdir()
    scratch_review = root / "scratch-restricted.plan"
    external = [*runtime, "--construction", "external", "--batch-members", 1]
    roots = [scratch, scratch]
    if os.name != "nt":
        alias = root / "scratch alias"
        alias.symlink_to(scratch, target_is_directory=True)
        roots.append(alias)
    run("plan", scratch_job, *limits, "--group-members", 3, "--max-groups", 1, *external, "--temp-dirs", *roots, "--temp-capacity-bytes", "64M",
        "--save-plan", scratch_review)
    daily = ["--scratch-write-limit", "1GiB/day"]
    run("fill", scratch_review, *external, *daily, "-f", FARMER, "--pool-ph", POOL, "-S", SEED,
        point="farm-plan-published", code=86)
    fresh = json.loads(run("plan", scratch_job, *external, "--json").stdout)
    assert fresh["scratch_write_limit_bytes"] == fresh["scratch_write_remaining_bytes"] == 1 << 30
    excluded, empty_review = root / "excluded scratch offer", root / "no scratch.plan"
    excluded.mkdir()
    run("plan", scratch_job, *runtime, "--temp-dir", excluded, "--exclude-destination", excluded, "--save-plan", empty_review)
    assert br'\"off\" 67108864 0' in empty_review.read_bytes().splitlines()
    offline = root / "original scratch"
    scratch.rename(offline)
    scratch.mkdir()
    try:
        assert "scratch directory was replaced" in run("fill", "-r", scratch_job, *external, code=2).stderr
        assert "scratch directory was replaced" in run("fill", "-r", scratch_job, *external, "--temp-dir", scratch, code=2).stderr
        assert not any(scratch.iterdir()) and not list(scratch_job.glob("*.gplot*"))
    finally:
        scratch.rmdir()
        offline.rename(scratch)
    run("fill", "-r", scratch_job, *external, point="external-run-after-checkpoint", code=86)
    assert list(scratch.rglob("run-*")) and not list(scratch_job.rglob("run-*"))
    config = root / "scratch allowance.toml"
    config.write_text('[plan]\nscratch-write-limit = "1GiB/day"\n[fill]\nscratch-write-limit = "1GiB/day"\n', encoding="utf-8")
    configured = ["--config", config]
    def allowance(options, limit=1 << 30):
        record = json.loads(run("plan", scratch_job, *external, *options, "--json").stdout)
        assert record["scratch_write_limit_bytes"] == limit and record["scratch_write_window"] == "24h"
        return record["scratch_write_remaining_bytes"]
    left = allowance(daily)
    assert 0 < left < (1 << 30) and allowance(configured) == allowance([]) == left
    assert allowance([*configured, "--scratch-write-limit", "2GiB/day"], 2 << 30) == left + (1 << 30)
    unbounded = json.loads(run("plan", scratch_job, *external, "--scratch-write-limit", "unlimited", "--json").stdout)
    assert "scratch_write_limit_bytes" not in unbounded and allowance([]) == left
    # The interrupted writer reserved credit for its final batch. Lower
    # the window to exactly that charge and interrupt the scheduled retry.
    check_waiting_fill(command, root / "daily limit.log", "Daily scratch limit", "fill", scratch_job,
                       *external, "--scratch-write-limit", f"{(1 << 30) - left}/day")
    assert allowance([], (1 << 30) - left) == 0 and allowance(daily) == left and not list(scratch_job.glob("*.gplot"))
    run("fill", scratch_job, *external, *configured)
    verify(next(scratch_job.glob("*.gplot")))
    assert 0 < allowance([]) < left
    constrained = [*limits, "--farming-memory-bytes", 1]
    before = snapshot(directory)
    variants = root / "guided resource variants"
    variants.mkdir()
    # A lower cap must be possible on at least one destination, regardless of the total.
    single = run("plan", directory, variants, *runtime, *constrained, "--max-total-members", 1,
                 "--farming-max-eligible-groups", 2, code=2).stdout
    assert "plan --alternative memory DIR" in single and "--alternative capacity" not in single, single
    baseline = json.loads(run("plan", directory, *constrained, "--json", code=2).stdout)
    assert not baseline["feasible"] and {item["name"] for item in baseline["model_alternatives"]} >= {"memory", "eligible-groups"}
    partial = root / "still constrained.plan"
    incomplete = json.loads(run("plan", directory, *constrained, "--alternative", "memory",
                                "--save-plan", partial, "--json", code=2).stdout)
    assert not incomplete["feasible"] and incomplete["saved_preview"] == "" and not partial.exists()
    guidance = run("plan", directory, *constrained, "--alternative", "memory", code=2).stdout
    assert "plan --alternative memory,eligible-groups DIR" in guidance, guidance
    for name in ("", "unknown", "memory,", "memory,memory", "capacity,memory"):
        run("plan", directory, *constrained, "--alternative", name, "--save-plan", partial, code=2)
        assert not partial.exists() and snapshot(directory) == before
    review = root / "guided resources.plan"
    selection = [directory, *constrained, "--alternative", "memory,eligible-groups"]
    guidance = run("plan", *selection).stdout
    assert "--save-plan FILE" in guidance and "fill --from-plan" in guidance and "Saving a plan is optional" not in guidance
    selected = json.loads(run("plan", *selection, "--save-plan", review, "--json").stdout)
    assert selected["feasible"] and selected["selected_alternative"] == "memory,eligible-groups"
    assert selected["alternative_before"]["memory_bytes"] == 1
    assert selected["alternative_after"]["memory_bytes"] >= selected["reader_memory_bytes"]
    assert selected["alternative_after"]["max_eligible_groups"] >= selected["certified_max_eligible_groups"]
    assert snapshot(directory) == before and SEED not in review.read_text(encoding="utf-8")
    # The complete joint model supplies the storage service bound; use its
    # response rather than assuming the test filesystem has a fixed latency.
    deadline_ms = int(selected["response_bound_seconds"] * 1000) + 1
    for name, options in (
            ("deadline", ["--farming-deadline-ms", 1]),
            ("cpu-cores", ["--farming-cores", 1, "--farming-deadline-ms", deadline_ms]),
            ("lookup-workers", ["--farming-cores", 1, "--farming-lookup-workers", 1,
                                "--farming-deadline-ms", deadline_ms])):
        alternative = root / f"guided {name}.plan"
        offered = json.loads(run("plan", variants, *limits, "--farming-max-eligible-groups", 2,
                                 *options, "--alternative", name, "--save-plan", alternative, "--json").stdout)
        prior, following = offered["alternative_before"], offered["alternative_after"]
        assert offered["feasible"] and offered["selected_alternative"] == name
        assert prior["files"] == following["files"] and prior["members"] == following["members"]
        assert prior["memory_bytes"] == following["memory_bytes"] and prior["max_eligible_groups"] == following["max_eligible_groups"]
        if name == "deadline":
            assert following["deadline_seconds"] > prior["deadline_seconds"]
        else:
            assert following["harvester_cores"] > prior["harvester_cores"]
            assert following["deadline_seconds"] == prior["deadline_seconds"]
        if name == "lookup-workers":
            assert following["lookup_workers"] > prior["lookup_workers"]
            assert following["required_reader_memory_bytes"] > prior["required_reader_memory_bytes"]
            tight = [variants, *constrained, "--farming-max-eligible-groups", 2, *options]
            guidance = run("plan", *tight, "--alternative", "memory,lookup-workers", code=2).stdout
            assert "plan --alternative lookup-workers,memory DIR" in guidance, guidance
            run("plan", *tight, "--alternative", "lookup-workers,memory")
        else:
            assert following["lookup_workers"] == prior["lookup_workers"]
        assert not list(variants.iterdir()) and SEED not in alternative.read_text(encoding="utf-8")
    held = root / "guided original directory"
    directory.rename(held)
    directory.mkdir()
    try:
        run("fill", review, "-f", FARMER, "--pool-ph", POOL, "--seed", SEED, *runtime, code=2)
        assert not list(directory.iterdir()), "a guided preview adopted a replacement native directory"
    finally:
        directory.rmdir()
        held.rename(directory)
    run("fill", review, "-f", FARMER, "--pool-ph", POOL, "--seed", SEED, *runtime, "--quiet")
    reviewed_status = json.loads(run("status", review, "--inspect", "--json").stdout)
    assert reviewed_status["inspection_complete"] and reviewed_status["destinations"][0]["completed_members"] == 3
    paths = list(directory.glob("*.gplot"))
    assert sorted(header(path)[3] for path in paths) == [1, 2]
    hashes = {path: digest(path) for path in paths}
    for path in paths:
        verify(path)

    capacity_dir = root / "guided capacity"
    capacity_dir.mkdir()
    capacity_options = [*limits, "--group-members", 1, "--max-groups", 8, "--max-total-members", 8,
                        "--farming-max-eligible-groups", 3]
    capacity_baseline = json.loads(run("plan", capacity_dir, *capacity_options, "--json", code=2).stdout)
    assert "plan --alternative capacity DIR" in run("plan", capacity_dir, *capacity_options, code=2).stdout
    capacity_review = root / "guided capacity.plan"
    capacity = json.loads(run("plan", capacity_dir, *capacity_options, "--alternative", "capacity",
                              "--save-plan", capacity_review, "--json").stdout)
    assert capacity["feasible"] and capacity["capacity_search"] == "bounded-interval-refinement"
    assert capacity["capacity_member_cap"] == capacity["alternative_after"]["members"] == 3
    assert capacity["farming_profile"] == capacity_baseline["farming_profile"]
    assert capacity["alternative_after"]["members"] < capacity["alternative_before"]["members"]
    for field in ("memory_bytes", "max_eligible_groups", "harvester_cores", "lookup_workers", "deadline_seconds"):
        assert capacity["alternative_after"][field] == capacity["alternative_before"][field]
    assert not list(capacity_dir.iterdir())
    run("fill", capacity_review, "-f", FARMER, "--pool-ph", POOL, "--seed", SEED, *runtime, "--quiet")
    assert sum(header(path)[3] for path in capacity_dir.glob("*.gplot")) == capacity["alternative_after"]["members"]
    completed_capacity = snapshot(capacity_dir)
    run("fill", capacity_review, "-f", FARMER, "--pool-ph", POOL, "--seed", SEED, *runtime, "--quiet", code=2)
    assert snapshot(capacity_dir) == completed_capacity, "a stale capacity preview changed committed work"

    before = snapshot(directory)
    upgrade = root / "farm-upgrade.plan"
    if os.name != "nt":
        import fcntl
        descriptor = os.open(directory, os.O_RDONLY)
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
            busy = run("plan", directory, "--upgrade-job", "--save-plan", upgrade, code=2)
            assert "requires the running fill to stop" in busy.stdout + busy.stderr and not upgrade.exists()
        finally:
            os.close(descriptor)
        assert snapshot(directory) == before
    guidance = run("plan", directory, "--upgrade-job").stdout
    assert "--save-plan FILE" in guidance and "fill --from-plan" in guidance
    upgraded = json.loads(run("plan", directory, "--upgrade-job", "--save-plan", upgrade, "--json").stdout)
    assert upgraded["feasible"] and upgraded["metadata_upgrade"]
    assert upgraded["manifest_reserved_bytes"] >= upgraded["original_manifest_reserved_bytes"]
    assert upgraded["update_reserved_bytes"] and upgraded["progress_reserved_bytes"]
    assert snapshot(directory) == before and all(digest(path) == value for path, value in hashes.items())
    metadata = json.loads(run("plan", "--metadata-only", "--manifest", private_record(directory, "grow-farm.plan"),
                              "--json", cwd=root).stdout)
    recovery = metadata["recovery"]
    assert recovery["metadata_upgrade_review_supported"] and not recovery["metadata_upgrade_applied"]
    assert recovery["saved_sealed_files"] <= len(paths) and recovery["upgrade_review_command"] and recovery["apply_review_command"]
    assert recovery["remaining_scope"] == "saved-extents-include-unstarted-forecast-not-live-completion"
    inspected = json.loads(run("status", directory, "--inspect", "--json").stdout)
    assert inspected["destinations"][0]["completed_files"] == len(paths)
    apply = ["fill", "--from-plan", upgrade, "--no-plan-only"]
    if os.name != "nt":
        assert shlex.split(recovery["upgrade_review_command"])[-3] == str(private_record(directory, "grow-farm.plan"))
        apply = shlex.split(recovery["apply_review_command"])[1:]
    settings = root / "preview by default.toml"
    settings.write_text("[fill]\nplan-only = true\nresume = true\n", encoding="utf-8")
    run(*apply, "--config", settings, *runtime, "--quiet")
    assert all(digest(path) == value for path, value in hashes.items())
    before = snapshot(directory)
    run("fill", upgrade, *runtime, code=2)
    assert snapshot(directory) == before, "a stale metadata-upgrade preview changed its source policy"

    # Build an older stopped fixture from the acknowledged completed policy.
    # v8 has no owner/grant schema; removing its v9-only progress observation
    # avoids inventing a matching old-policy observation or weakening guards.
    manifest = private_record(directory, "grow-farm.plan")
    current = manifest.read_bytes()
    assert rewrite_plan(current) == current
    manifest.write_bytes(rewrite_plan(current, schema=8, request_allowance=0))
    private_record(directory, "grow-farm.progress").unlink()
    native = directory.stat().st_dev, directory.stat().st_ino
    plot_native = {path: (path.stat().st_dev, path.stat().st_ino, path.stat().st_mode) for path in paths}
    before = snapshot(directory)
    older = json.loads(run("plan", "--metadata-only", "--manifest", manifest, "--json").stdout)
    assert older["schema_version"] == 8 and older["update_reserved_bytes"] == 0 and older["owner_reserved_bytes"] == 0
    older_review = root / "older request allowance upgrade.plan"
    reviewed_upgrade = json.loads(run("plan", directory, "--upgrade-job", "--save-plan", older_review, "--json").stdout)
    assert reviewed_upgrade["metadata_upgrade"] and reviewed_upgrade["original_update_reserved_bytes"] == 0
    assert reviewed_upgrade["original_owner_reserved_bytes"] == 0
    assert reviewed_upgrade["update_reserved_bytes"] and reviewed_upgrade["owner_reserved_bytes"]
    assert snapshot(directory) == before and SEED not in older_review.read_text(encoding="utf-8")
    run("fill", older_review, *runtime, "--quiet")
    applied_upgrade = json.loads(run("plan", "--metadata-only", "--manifest", manifest, "--json").stdout)
    # Upgrading restores the policy for this destination. Storage with hidden
    # backing records the same v10 policy inside its v11 storage schema.
    previous_header = current.split(b"\n", 1)[0].replace(b"-v14 pos2-1.0 ", b"-v", 1)
    schemas = {b"ordinary-group-farming-v10": 10, b"ordinary-group-farming-v11-policy-10": 11}
    assert manifest.read_bytes().split(b"\n", 1)[0] == previous_header
    assert applied_upgrade["schema_version"] == schemas[previous_header]
    assert applied_upgrade["update_reserved_bytes"] and applied_upgrade["owner_reserved_bytes"]
    assert SEED in manifest.read_text(encoding="utf-8") and manifest.stat().st_nlink == 1
    if os.name != "nt":
        assert manifest.stat().st_mode & 0o777 == 0o600
    assert (directory.stat().st_dev, directory.stat().st_ino) == native
    assert all((path.stat().st_dev, path.stat().st_ino, path.stat().st_mode) == plot_native[path]
               and digest(path) == value for path, value in hashes.items())
    for schema in (6, 5):
        compatible_fixture = root / ("converted schema " + str(schema) + ".plan")
        converted = rewrite_plan(current, schema=schema)
        compatible_fixture.write_bytes(converted)
        compatible_fixture.chmod(0o600)
        inspected = json.loads(run("plan", "--metadata-only", "--manifest", compatible_fixture, "--json").stdout)
        assert inspected["schema_version"] == schema and compatible_fixture.read_bytes() == converted

    legacy_dir = root / "guided legacy ' checkpoint"
    legacy_dir.mkdir()
    run("fill", legacy_dir, *limits, "--max-groups", 1, "--max-total-members", 1,
        "--seed", SEED, "-f", FARMER, "--pool-ph", POOL, *runtime, "--construction", "incremental",
        point="initialized", code=86)
    partial = next(legacy_dir.glob("*.gplot.partial"))
    target = partial.with_suffix("")
    assert not target.exists()
    original = partial.read_bytes()
    producer = json.loads(run("plan", "--metadata-only", "--manifest", private_record(legacy_dir, "grow-farm.plan"), "--json").stdout)["producer_build"]
    foreign = "guided-legacy-original"
    changed = bytearray(original)
    marker = b"XCHPLOT2GROWv1".ljust(16, b"\0")
    cursor = changed.find(marker)
    converted = False
    # Use the same valid-record conversion as the cross-build checkpoint
    # fixture: retain native ownership, switch the schema, clear its compatible
    # extension, replace only provenance, and recompute the record checksum.
    while cursor >= 0:
        record = bytearray(changed[cursor:cursor + 1024])
        if len(record) == 1024 and hashlib.sha256(record[:-32]).digest() == record[-32:]:
            build = record.find(producer.encode())
            compatibility = record.find(b"ordinary-group-construction-1")
            assert build >= 0 and compatibility >= 0
            struct.pack_into("<I", record, 24, 1)
            record[build:build + 64] = foreign.encode().ljust(64, b"\0")
            extension = 64 + hashlib.sha256().digest_size
            record[compatibility:compatibility + extension] = b"\0" * extension
            record[-32:] = hashlib.sha256(record[:-32]).digest()
            changed[cursor:cursor + len(record)] = record
            converted = True
        cursor = changed.find(marker, cursor + len(marker))
    assert converted
    partial.write_bytes(changed)
    blocked_review = root / "blocked legacy upgrade.plan"
    before = snapshot(legacy_dir)
    blocked = json.loads(run("status", legacy_dir, "--inspect", "--json", code=2).stdout)
    assert not blocked["inspection_complete"]
    blocked_destination = blocked["destinations"][0]
    recovery = blocked_destination["recovery"]
    assert blocked_destination["status"] == "legacy-checkpoint-blocked" and blocked_destination["blocked_checkpoint_engine"] == "growth"
    assert recovery["required_original_build"] == foreign and recovery["blocked_checkpoint_path"] == str(target)
    assert recovery["original_drain_command_if_supported"] and not recovery["metadata_upgrade_applied"]
    refused = json.loads(run("plan", legacy_dir, "--upgrade-job", "--save-plan", blocked_review, "--json", code=2).stdout)
    assert refused["farming_status"] and not blocked_review.exists() and snapshot(legacy_dir) == before
    partial.write_bytes(original)
    resumed = run("fill", legacy_dir, "--resume", *runtime, "--quiet")
    published, = [Path(line) for line in resumed.stdout.splitlines()]
    assert published.parent == legacy_dir and header(published)[3] == 1 and not partial.exists()
    verify(published)
    print("PASS selectable resource/capacity previews, native bindings, fenced metadata upgrade and stale-policy refusal", flush=True)


def check_farm_revised_limits(run, verify, root, runtime):
    # A surviving writer keeps its original independent allocation, but
    # newly started groups still have to obey the lower job limit on resume.
    for scenario in ("started", "new", "short"):
        a, b = (root / f"{scenario} member {name}" for name in ("a", "b"))
        a.mkdir()
        b.mkdir()
        options = [*runtime, "--destination-temp", "off"]
        initial = [a, b, "--directory-only", *options, "-k", 18, "--group-members", 3, "--max-groups", 1,
                   "--capacity-bytes", "64M", "--leave-free", 0, "-S", SEED, "-f", FARMER, "--pool-ph", POOL]
        if scenario == "short":
            run("fill", *initial, "--max-total-members", 1)
        else:
            run("fill", *initial, "--max-total-members", 3, code=86,
                point="published" if scenario == "started" else "farm-plan-published:2")
            if scenario == "started" and not list(a.glob("*.partial")):
                a, b = b, a
        run("pause", a, "--policy-only", "--quiet")
        if scenario == "short":
            run("fill", a, *options, "--max-groups", 2, "--max-total-members", 4)
        b.rename(root / f"{scenario} absent member")
        run("retire", a, "--destination", b, "--quiet", code=(0, 2))
        if scenario == "short":
            # One short completed group is the entire newly allowed prefix.
            preview = json.loads(run("plan", a, *options, "--max-groups", 1, "--json").stdout)
            forecast = preview["completion_forecast"]
            assert forecast["remaining_members"] == forecast["remaining_member_limit"] == 0, forecast
            continue
        run("fill", a, *options, "--max-total-members", 2, "--quiet")
        run("resume", a, "--policy-only", "--quiet")
        expected = 3 if scenario == "started" else 2
        if scenario == "new":
            run("fill", a, *options, "--resume", point="published", code=86)
        forecast = json.loads(run("plan", a, *options, "--json").stdout)["completion_forecast"]
        assert forecast["remaining_members"] == forecast["remaining_member_limit"] == expected, forecast
        run("fill", a, *options, "--resume")
        plot, = a.glob("*.gplot")
        assert header(plot)[3] == expected
        verify(plot)


def check_farm_membership_lifecycle(run, command, verify, root):
    runtime = ["--compute", "off", "-d", "cpu", "-M", "512M", "-j", 1,
               "--construction", "incremental", "--batch-members", 1,
               "--window-bytes", "64K", "--checkpoint-bytes", "64K"]
    directory = root / "independent allocation grant"
    directory.mkdir()
    first, second, offline = (directory / name for name in ("first", "second", "offline second"))
    first.mkdir()
    second.mkdir()
    options = [first, second, "-k", 18, "--strength", 4, "--group-members", 8, "--max-groups", 1,
               "--max-total-members", 8, "--leave-free", 0, "--destination-temp", "off"]
    forecast = json.loads(run("plan", *options, *runtime, "--capacity-bytes", "16M", "--json").stdout)
    full = next(item for item in forecast["destinations"] if item["directory"] == str(second))
    assert full["forecast_members"] == full["group_members"] == 8, full
    # The encoded group fits one byte below its eight-member forecast. Both
    # directories share a filesystem and each needs its own metadata reserve.
    plot_budget = full["group_bytes"] - 1
    for _ in range(3):
        capacity = 2 * (plot_budget + forecast["manifest_reserved_bytes"])
        assessed = json.loads(run("plan", *options, *runtime, "--capacity-bytes", capacity, "--json").stdout)
        if assessed["manifest_reserved_bytes"] == forecast["manifest_reserved_bytes"]:
            break
        forecast = assessed
    else:
        raise AssertionError("beyond-forecast fixture metadata reservation did not settle")
    # Execute the exact reviewed grant. A separately prepared keyed job may
    # cross a metadata allocation boundary and start with a different forecast.
    grant_plan = root / "initial allocation grant.plan"
    run("plan", *options, *runtime, "--capacity-bytes", capacity, "--save-plan", grant_plan)
    run("fill", "--from-plan", grant_plan, "--seed", SEED, "-f", FARMER, "--pool-ph", POOL, *runtime,
        "--quiet", point="initialized", code=86)
    original = private_record(first, "grow-farm.plan").read_bytes()
    prepared = json.loads(run("plan", "--metadata-only", "--manifest", private_record(first, "grow-farm.plan"), "--json").stdout)
    initial = next(item for item in prepared["destinations"] if item["directory"] == str(second))
    assert initial["forecast_members"] == 7 and initial["allocation_grant_members"] == 8, initial
    offline_outputs = {path.name: digest(path) for path in [*first.glob("*.gplot"), *first.glob("*.gplot.partial")]}
    first.rename(offline)
    try:
        run("fill", "--resume", "--allow-missing", second, *runtime, "--quiet", code=4)
        completed = sum(header(path)[3] for path in second.glob("*.gplot"))
        assert initial["forecast_members"] < completed <= initial["allocation_grant_members"], (initial, completed)
        assert private_record(second, "grow-farm.plan").read_bytes() == original
        assert private_record(offline, "grow-farm.plan").read_bytes() == original
        status = json.loads(run("status", second, "--inspect", "--json", code=2).stdout)
        observed = next(item for item in status["destinations"] if item["directory"] == str(second))
        assert observed["completed_members"] == completed and observed["allocation_grant_members"] == initial["allocation_grant_members"]
        assert {path.name: digest(path) for path in [*offline.glob("*.gplot"), *offline.glob("*.gplot.partial")]} == offline_outputs, "an absent member's outputs changed"
    finally:
        offline.rename(first)
    run("fill", "--resume", second, *runtime, "--quiet")
    assert private_record(first, "grow-farm.plan").read_bytes() == private_record(second, "grow-farm.plan").read_bytes()
    for path in [*first.glob("*.gplot"), *second.glob("*.gplot")]:
        verify(path)
    progress_review = root / "beyond forecast saved progress.plan"
    current = json.loads(run("plan", second, "--save-plan", progress_review, "--json").stdout)
    saved_progress = json.loads(run("plan", "--metadata-only", progress_review, "--json").stdout)
    assert saved_progress["recovery"]["saved_unsealed_members"] == 0
    admitted = sum(item["admitted_members"] for item in saved_progress["destinations"])
    actual = sum(header(path)[3] for destination in (first, second) for path in destination.glob("*.gplot"))
    assert admitted == actual
    saved_available = next(item for item in saved_progress["destinations"] if item["directory"] == str(second))
    current_available = next(item for item in current["destinations"] if item["directory"] == str(second))
    assert saved_available["count_scope"] == current_available["count_scope"] == "layout-forecast"
    assert saved_available["forecast_members"] == current_available["forecast_members"], (saved_available, current_available)
    assert saved_available["admitted_members"] == sum(header(path)[3] for path in second.glob("*.gplot")) >= completed

    retired = root / "retired member returns"
    retired.mkdir()
    survivor, member, absent = (retired / name for name in ("survivor", "retiring", "absent retiring"))
    survivor.mkdir()
    member.mkdir()
    run("fill", "--directory-only", survivor, member, "-k", 18, "--group-members", 1, "--max-groups", 1,
        "--max-total-members", 1, "--capacity-bytes", "32M", "--leave-free", 0,
        "--seed", SEED, "-f", FARMER, "--pool-ph", POOL, *runtime, "--quiet")
    member_output = next(member.glob("*.gplot"))
    member_hash = digest(member_output)
    old_replica = private_record(member, "grow-farm.plan").read_bytes()
    member.rename(absent)
    try:
        run("retire", survivor, "--destination", member, "--quiet", code=(0, 2))
        metadata = json.loads(run("plan", "--metadata-only", "--manifest", private_record(survivor, "grow-farm.plan"), "--json").stdout)
        removed = next(item for item in metadata["destinations"] if item["directory"] == str(member))
        assert metadata["required_destinations"] == 1 and removed["membership"] == "detached"
        assert removed["retained_obligation"] and not removed["detached_acknowledged"]
        detached_revision = metadata["revision"]
        previous_revision = detached_revision
        for _ in range(3):
            run("fill", survivor, *runtime, "--quiet")
            current = json.loads(run("plan", "--metadata-only", "--manifest", private_record(survivor, "grow-farm.plan"), "--json").stdout)
            assert current["revision"] > previous_revision and current["required_destinations"] == 1
            for field in ("manifest_reserved_bytes", "update_reserved_bytes", "progress_reserved_bytes", "owner_reserved_bytes"):
                assert current[field] == metadata[field], "independent continuation changed a saved metadata grant"
            previous_revision = current["revision"]
            retained = next(item for item in current["destinations"] if item["directory"] == str(member))
            assert retained["membership"] == "detached" and retained["retained_obligation"]
            assert retained["allocation_grant_members"] == removed["allocation_grant_members"]
            assert private_record(absent, "grow-farm.plan").read_bytes() == old_replica
        assert previous_revision > detached_revision
        detached_review = root / "detached member.plan"
        run("plan", survivor, "--save-plan", detached_review)
        member.mkdir()
        foreign = member / "grow-farm.plan"
        foreign.write_bytes(b"foreign bookkeeping at a detached mountpoint")
        try:
            run("fill", detached_review, *runtime, "--quiet")
            assert list(member.iterdir()) == [foreign] and foreign.read_bytes() == b"foreign bookkeeping at a detached mountpoint"
        finally:
            foreign.unlink()
            member.rmdir()
    finally:
        absent.rename(member)
    run("fill", survivor, *runtime, "--quiet")
    returned = json.loads(run("status", survivor, "--inspect", "--json").stdout)
    removed = next(item for item in returned["destinations"] if item["directory"] == str(member))
    assert returned["required_destinations"] == 1 and removed["membership"] == "detached"
    assert removed["detached_acknowledged"] and not removed["retained_obligation"]
    assert list(member.glob("*.gplot")) == [member_output] and digest(member_output) == member_hash
    run("fill", member, "--resume", *runtime, "--quiet", code=(0, 2))
    assert list(member.glob("*.gplot")) == [member_output] and digest(member_output) == member_hash

    for _ in range(3):
        run("fill", survivor, *runtime, "--quiet")
        frozen = json.loads(run("plan", "--metadata-only", "--manifest", private_record(survivor, "grow-farm.plan"), "--json").stdout)
        removed = next(item for item in frozen["destinations"] if item["directory"] == str(member))
        if removed["detached_reclaimed"]:
            break
    else:
        raise AssertionError("returned retirement did not reach its acknowledged reclamation boundary")
    frozen_quota = removed["capacity_bytes"]
    frozen_metadata = snapshot(member)
    # The only mounted copy belongs to a retired drive. It can identify
    # the missing peer, but cannot accept work or coordinate an update.
    offline_survivor = retired / "offline survivor"
    survivor.rename(offline_survivor)
    try:
        for verb in ("plan", "fill"):
            message = run(verb, member, *runtime, code=2).stderr
            assert "Retired drives" in message and "Reconnect" in message and str(survivor) in message, message
        partial = run("fill", member, "--resume", "--allow-missing", *runtime, "--json", code=4)
        totals = json.loads(partial.stdout.splitlines()[-1])
        assert totals["stop_reason"] == "pending-replicas" and totals["members"] == 0
        assert not survivor.exists() and snapshot(member) == frozen_metadata
    finally:
        offline_survivor.rename(survivor)
    member.rename(absent)
    added = [retired / ("added allocation member " + str(index)) for index in range(4)]
    for path in added:
        path.mkdir()
    try:
        run("fill", "--directory-only", "--extend", survivor, *added, "--farming-max-eligible-groups", 8, *runtime, "--quiet")
        grown = json.loads(run("plan", "--metadata-only", "--manifest", private_record(survivor, "grow-farm.plan"), "--json").stdout)
        assert grown["manifest_reserved_bytes"] > frozen["manifest_reserved_bytes"]
        still_retired = next(item for item in grown["destinations"] if item["directory"] == str(member))
        assert still_retired["capacity_bytes"] == frozen_quota and still_retired["detached_reclaimed"]
        assert snapshot(absent) == frozen_metadata, "active membership growth expanded a retired member's frozen metadata"
    finally:
        absent.rename(member)
    run("fill", "--resume", survivor, *runtime, "--quiet")
    assert snapshot(member) == frozen_metadata and digest(member_output) == member_hash
    returned = json.loads(run("plan", "--metadata-only", "--manifest", private_record(survivor, "grow-farm.plan"), "--json").stdout)
    still_retired = next(item for item in returned["destinations"] if item["directory"] == str(member))
    assert still_retired["capacity_bytes"] == frozen_quota and still_retired["membership"] == "detached"
    for destination in added:
        path, = destination.glob("*.gplot")
        assert header(path)[3] == 1
        verify(path)

    # An offline retired writer keeps its grants. The surviving drive can
    # finish at a lower member limit with unstarted grants still on record.
    original = [root / "lowered survivor a", root / "lowered survivor b"]
    for destination in original:
        destination.mkdir()
    run("fill", "--directory-only", *original, *runtime, "-k", 18, "--group-members", 1, "--max-groups", 3, "--max-total-members", 3,
        "--capacity-bytes", "64M", "--leave-free", 0, "--destination-temp", "off", "--seed", SEED, "-f", FARMER,
        "--pool-ph", POOL, "--quiet", point="publication-renamed", code=86)
    survivor = next(destination for destination in original if list(destination.glob("*.gplot")))
    peer = next(destination for destination in original if destination != survivor)
    run("pause", survivor, "--policy-only", "--quiet")
    offline = peer.rename(root / "absent lowered peer")
    try:
        run("retire", survivor, "--destination", peer, "--quiet", code=(0, 2))
        run("fill", survivor, *runtime, "--max-total-members", 1, "--quiet")
        run("resume", survivor, "--policy-only", "--quiet")
        preview = json.loads(run("plan", survivor, *runtime, "--json").stdout)
        forecast = preview["completion_forecast"]
        assert forecast["source"] == "complete" and forecast["remaining_members"] == forecast["remaining_member_limit"] == 0, forecast
        for inspection in ([], ["--inspect"]):
            status = json.loads(run("status", survivor, *inspection, "--json", code=2).stdout)
            lane, = (d for d in status["destinations"] if d["membership"] == "member")
            assert status["required_destinations"] == 1 and status["diagnosis"]["status"] == lane["status"] == "complete"
            assert lane["reason"] == "total-member-limit" and lane["completed_members"] == 1 < lane["admitted_members"]
    finally:
        offline.rename(peer)

    check_farm_revised_limits(run, verify, root, runtime)

    controlled = root / "resume starts idle work"
    controlled.mkdir()
    run("fill", "--directory-only", controlled, "-k", 18, "--group-members", 1, "--max-groups", 1,
        "--max-total-members", 1, "--capacity-bytes", "32M", "--leave-free", 0,
        "--seed", SEED, "-f", FARMER, "--pool-ph", POOL, *runtime, "--quiet")
    existing = next(controlled.glob("*.gplot"))
    existing_hash = digest(existing)
    run("pause", controlled, "--quiet")
    run("fill", controlled, "--max-groups", 2, "--max-total-members", 2, *runtime, "--quiet")
    run("resume", controlled, "--policy-only", "-M", "512M", "--quiet")
    assert list(controlled.glob("*.gplot")) == [existing] and digest(existing) == existing_hash
    run("pause", controlled, "--quiet")
    # AdaptiveCpp loads plugins before applying its mask. Keep runtime errors
    # but exclude optional driver warnings from both exact stderr checks.
    control_environment = dict(CPU_ENVIRONMENT, ACPP_DEBUG_LEVEL="1")
    # Resume starts the default construction workspace; the earlier fill's
    # small window/checkpoint overrides are not saved execution settings.
    resumed = run("resume", controlled, "-M", "2G", "--quiet", environment=control_environment)
    check_quiet_plot_warning(resumed, "resume")
    paths = sorted(controlled.glob("*.gplot"))
    assert sum(header(path)[3] for path in paths) == 2 and digest(existing) == existing_hash
    for path in paths:
        verify(path)

    # Retiring an idle drive can finish a partially constructed group.
    partial = root / "retire unfinished group"
    partial.mkdir()
    run("fill", "--directory-only", partial, *runtime, "-k", 18,
        "--group-members", 3, "--max-groups", 1, "--max-total-members", 3, "--capacity-bytes", "32M", "--leave-free", 0,
        "--seed", SEED, "-f", FARMER, "--pool-ph", POOL, "--quiet", point="published", code=86)
    assert not list(partial.glob("*.gplot")) and list(partial.glob("*.gplot.partial"))
    retired = run("retire", partial, "-M", "2G", "--quiet", environment=control_environment)
    check_quiet_plot_warning(retired, "retire")
    completed, = partial.glob("*.gplot")
    assert header(completed)[3] == 3
    verify(completed)

    terminal_added = root / "terminal add candidate"
    terminal_added.mkdir()
    terminal_review = root / "terminal earlier expansion.plan"
    run("plan", controlled, terminal_added, "--farming-max-eligible-groups", 8, "--save-plan", terminal_review)

    run("retire", controlled, "--quiet")
    terminal = json.loads(run("status", controlled, "--inspect", "--json").stdout)
    assert terminal["required_destinations"] == 0
    terminal_member = terminal["destinations"][0]
    assert terminal_member["membership"] == "detached" and terminal_member["detached_acknowledged"] and terminal_member["detached_reclaimed"]
    frozen_terminal = snapshot(controlled)
    for action in ("pause", "drain", "resume", "retire"):
        run(action, controlled, "--policy-only", "--quiet")
        assert snapshot(controlled) == frozen_terminal, "terminal policy-only control changed frozen retirement evidence"
    run("resume", controlled, "-M", "2G", "--quiet")
    assert snapshot(controlled) == frozen_terminal, "terminal resume reactivated retired membership or rewrote its evidence"
    rejected_review = root / "terminal rejected expansion.plan"
    run("plan", controlled, terminal_added, "--save-plan", rejected_review, code=2)
    run("fill", "--directory-only", "--extend", controlled, terminal_added, *runtime, "--quiet", code=2)
    run("fill", "--from-plan", terminal_review, *runtime, "--quiet", code=2)
    assert not rejected_review.exists() and not list(terminal_added.iterdir())
    assert snapshot(controlled) == frozen_terminal, "terminal extension changed frozen retirement evidence"
    print("PASS offline grants beyond forecast, detached-member ancestry/return and resume start/policy-only behavior", flush=True)


def check_farm_v8_retirement(run, command, verify, root, legacy_run=None):
    directory = root / "older missing retirement"
    directory.mkdir()
    first, second, offline = (directory / name for name in ("remaining", "missing", "offline missing"))
    first.mkdir()
    second.mkdir()
    runtime = ["--compute", "off", "-d", "cpu", "-M", "512M", "-j", 1,
               "--construction", "incremental", "--batch-members", 1,
               "--window-bytes", "64K", "--checkpoint-bytes", "64K"]
    create = ["fill", "--directory-only", first, second, "-k", 18, "--group-members", 1, "--max-groups", 1,
              "--max-total-members", 1, "--capacity-bytes", "32M", "--leave-free", 0,
              "--seed", SEED, "-f", FARMER, "--pool-ph", POOL, *runtime, "--quiet"]
    if legacy_run:
        legacy_run(*create)
    else:
        run(*create, "--destination-temp", "off")
        # The installed suite has one producer. Capture its complete native
        # policy, then encode the representable older contract; private
        # qualification supplies the actual older executable instead.
        prepared = root / "older retirement preparation.plan"
        run("plan", first, "--upgrade-job", "--save-plan", prepared)
        run("fill", prepared, *runtime, "--quiet")
        original = rewrite_plan(private_record(first, "grow-farm.plan").read_bytes(), schema=8)
        # Original v8 extent publications can finish files after the initial
        # future-policy boundary. Reproduce that real producer's sealed prefix
        # without treating completed files as a newer future-policy request.
        rows = farming_plan_rows(original[:-65])
        config = 10 + (5 if rows[8].split()[1] == b"1" else 0)
        identity = shlex.split(rows[config + 1].decode())
        assert not identity[2]
        rows[config + 1] = (identity[0] + " " + identity[1] + ' "" 1\n').encode()
        cursor = config + 7
        for _ in range(int(rows[config + 5])):
            first_file, _, cohorts = rows[cursor + 5].split()
            assert first_file == b"0" and cohorts == b"0"
            rows[cursor + 5] = b"0 0 0\n"
            cursor += 7
        assert cursor == len(rows)
        body = b"".join(rows)
        original = body + hashlib.sha256(body).hexdigest().encode() + b"\n"
        for destination in (first, second):
            private_record(destination, "grow-farm.plan").write_bytes(original)
            private_record(destination, "grow-farm.progress").unlink()
    manifest = private_record(first, "grow-farm.plan")
    source = json.loads(run("plan", "--metadata-only", "--manifest", manifest, "--json").stdout)
    assert source["schema_version"] == 8 and source["required_destinations"] == 2
    original_quota = {item["directory"]: item["capacity_bytes"] for item in source["destinations"]}
    old_missing = snapshot(second)
    hashes = {path: digest(path) for destination in (first, second) for path in destination.glob("*.gplot")}
    second.rename(offline)
    try:
        run("retire", first, "--destination", second, "--quiet", code=(0, 2))
        retired = json.loads(run("plan", "--metadata-only", "--manifest", manifest, "--json").stdout)
        assert retired["schema_version"] == 9 and retired["required_destinations"] == 1
        assert retired["manifest_reserved_bytes"] == source["manifest_reserved_bytes"] and retired["owner_reserved_bytes"] == 0
        assert all(item["capacity_bytes"] == original_quota[item["directory"]] for item in retired["destinations"])
        removed = next(item for item in retired["destinations"] if item["directory"] == str(second))
        assert removed["membership"] == "detached" and removed["retained_obligation"] and not removed["detached_acknowledged"]
        assert snapshot(offline) == old_missing, "legacy missing retirement rewrote the unfenced source"
        inspected = json.loads(run("status", first, "--inspect", "--json", code=(0, 2)).stdout)
        assert inspected["required_destinations"] == 1
        assert next(item for item in inspected["destinations"] if item["directory"] == str(second))["membership"] == "detached"
    finally:
        offline.rename(second)
    for _ in range(3):
        run("retire", first, "--destination", second, "--quiet", code=(0, 2))
        returned = json.loads(run("plan", "--metadata-only", "--manifest", manifest, "--json").stdout)
        removed = next(item for item in returned["destinations"] if item["directory"] == str(second))
        if removed["detached_acknowledged"] and removed["detached_reclaimed"]:
            break
    else:
        raise AssertionError("older retired native source did not reach acknowledgement and reclamation")
    assert returned["required_destinations"] == 1 and removed["membership"] == "detached"
    assert all(digest(path) == value for path, value in hashes.items())
    for path in hashes:
        verify(path)
    print("PASS older v8 missing-member retirement retains original grants and fences native return", flush=True)


def check_updated_group_repair(run, verify, root, runtime):
    # The first group under new settings is missing. Its surviving sibling
    # shares a family number with the older group, but not its identity.
    directory = root / "repair across settings"
    directory.mkdir()
    run("fill", "--directory-only", directory, *runtime, "-k", 18, "--group-members", 1, "--max-total-members", 1,
        "--max-groups", 1, "--headroom-bytes", 0, "--capacity-bytes", "64M", "--seed", SEED,
        "--pool-ph", POOL, "-f", FARMER, "--quiet")
    first, = directory.glob("*.gplot")
    run("fill", directory, *runtime, "--update", "--strength", 3, "--farming-max-eligible-groups", 4,
        "--max-total-members", 3, "--max-groups", 3, "--quiet")
    second, third = sorted(set(directory.glob("*.gplot")) - {first}, key=lambda path: header(path)[4])
    assert header(first)[0] != header(second)[0] == header(third)[0]
    assert header(second)[4] != header(third)[4]
    expected = sorted(digest(path) for path in (first, second, third))
    second.unlink()
    inspected = json.loads(run("status", directory, "--inspect", "--json").stdout)
    assert inspected["inspection_complete"] and inspected["destinations"][0]["missing_files"] == 1
    preview = json.loads(run("plan", directory, *runtime, "--repair-only", "--json").stdout)
    assert preview["destinations"][0]["missing_members"] == 1
    run("fill", directory, *runtime, "--repair-only", "--quiet")
    assert sorted(digest(path) for path in directory.glob("*.gplot")) == expected
    verify(third)

    # The selected original can itself occupy the member-based work path.
    group, _, _, _, collection, _ = header(first)
    member = hashlib.sha256(bytes.fromhex(group) + bytes([0, 0, collection])).hexdigest()
    suspect = first.rename(directory / f"grow-group-{0:020d}-p{member}.gplot")
    with suspect.open("r+b") as stream:
        stream.truncate(2048)
    damaged = digest(suspect)
    repair = [directory, *runtime, "--repair-damaged", suspect]
    preview = json.loads(run("plan", *repair, "--json").stdout)
    backup = Path(preview["repair_backup"])
    assert digest(suspect) == damaged and not backup.exists()
    run("fill", *repair, point="initialized", code=86)
    assert digest(backup) == damaged and not suspect.exists()
    run("fill", directory, *runtime, "--repair-only", "--quiet")
    assert digest(backup) == damaged and sorted(digest(p) for p in directory.glob("*.gplot")) == expected


def copy_farm_destination(source, target):
    if os.name == "nt":
        # Relocated job records retain their owner and protected ACLs.
        result = subprocess.run(["robocopy", source, target, "/E", "/COPY:DATSO", "/R:0", "/W:0"],
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        assert result.returncode == 1, (result.returncode, result.stdout)
    else:
        shutil.copytree(source, target)


def check_move_with_update(run, root):
    runtime = ["--compute", "off", "-d", "cpu", "-M", "512M", "-j", 1, "--directory-only", "--no-progress"]
    a, b, c, offline = (root / ("move queued " + name) for name in ("a", "b", "c", "offline"))
    a.mkdir()
    b.mkdir()
    run("fill", a, b, "-f", FARMER, "--pool-ph", POOL, "-S", SEED, "-k", 18, "--group-members", 1,
        "--max-groups", 1, "--max-total-members", 1, "--capacity-bytes", "64M", "--leave-free", 0,
        *runtime, point="farm-plan-published:2", code=86)
    copy_farm_destination(a, c)
    a.rename(offline)
    unchanged = snapshot(offline)
    request = json.loads(run("fill", b, "--update", "--max-groups", 2, *runtime, "--json").stdout)
    assert request["status"] == "queued", request
    move = [b, "--relocate", a, c, *runtime]
    before = [snapshot(p) for p in (b, c)]
    review = root / "queued move.plan"
    for args in (["plan", *move, "--save-plan", review], ["fill", "--resume", *move]):
        blocked = run(*args, code=2)
        assert "--cancel-update" in blocked.stderr, blocked
        assert not review.exists() and before == [snapshot(p) for p in (b, c)]

    # Older writers could stage every new replica before discovering an
    # update. Recreate this ordering, then cancel without starting a writer.
    saved = list((b / ".xchplot2").glob("grow-farm.update-" + request["request_id"] + ".*"))
    assert saved
    for record in saved:
        record.rename(root / record.name)
    if os.name != "nt":
        import fcntl
        with private_record(b, "grow-farm.update.lock").open("rb") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            blocked = run("fill", "--resume", *move, code=2)
            assert "control request locks" in blocked.stderr, blocked
            assert all(not private_record(p, "grow-farm.plan.next").exists() for p in (b, c))
    run("fill", "--resume", *move, point="farm-plan-all-staged", code=86)
    for record in saved:
        (root / record.name).rename(record)
    plans = [private_record(p, "grow-farm.plan.next") for p in (b, c)]
    staged = [digest(p) for p in plans]
    status = json.loads(run("status", b, "--json", code=(0, 2)).stdout)
    assert status["update_status"] == "queued" and "--cancel-update" in status["diagnosis"]["next_safe_action"], status
    if os.name != "nt":
        with private_record(c, "grow-farm.update.lock").open("rb") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            assert "Nothing was cancelled" in run("fill", b, "--cancel-update", code=2).stderr
    cancelled = json.loads(run("fill", b, "--cancel-update", "--json").stdout)
    assert cancelled["status"] == "cancelled" and cancelled["all_members_available"], cancelled
    assert staged == [digest(p) for p in plans] and not list(c.glob("*.gplot"))
    run("fill", b, "--resume", *runtime)
    assert all(not p.exists() for p in plans) and snapshot(offline) == unchanged
    for path in (b, c):
        state = json.loads(run("status", path, "--inspect", "--json").stdout)
        assert state["update_status"] == "cancelled", state
        assert len(list(path.glob("*.gplot"))) == 1


def check_farm_updates(run, command, verify, root):
    check_move_with_update(run, root)
    directory = root / "future policy"
    directory.mkdir()
    runtime = ["--compute", "off", "-d", "cpu", "-M", "512M", "-j", 1,
               "--window-bytes", "64K", "--checkpoint-bytes", "64K"]
    check_updated_group_repair(run, verify, root, runtime)
    staged = [root / name for name in ("staged left", "staged right")]
    for drive in staged:
        drive.mkdir()
    run("fill", "--directory-only", *staged, *runtime, "-k", 18, "--group-members", 1, "--max-groups", 1, "--max-total-members", 1,
        "--capacity-bytes", "32M", "--leave-free", 0, "--destination-temp", "off",
        "--seed", SEED, "-f", FARMER, "--pool-ph", POOL, point="farm-plan-all-staged", code=86)
    run("pause", staged[0])
    assert json.loads(run("status", staged[1], "--json").stdout)["control"] == "paused"
    assert not any(list(drive.glob("*.gplot")) for drive in staged)
    run("resume", staged[1], "--policy-only")
    other_job = json.loads(run("status", staged[0], "--json").stdout)
    assert other_job["control"] == "active"
    unused = root / "other reviewed destination"
    unused.mkdir()
    unstarted = root / "two unstarted destinations.plan"
    run("plan", directory, unused, "-k", 18, "--group-members", 2, "--max-total-members", 2,
        "--max-groups", 1, "--capacity-bytes", "32M", "--save-plan", unstarted)
    assert json.loads(run("status", unstarted, "--json").stdout)["status"] == "not-started"
    assert not run("status", unstarted, "--quiet").stdout
    run("fill", "--directory-only", directory, *runtime, "-k", 18, "--group-members", 2,
        "--max-groups", 1, "--max-total-members", 2, "--capacity-bytes", "32M", "--headroom-bytes", 0,
        "--seed", SEED, "-f", FARMER, "--pool-ph", POOL, "--quiet")
    original = next(directory.glob("*.gplot"))
    original_hash = digest(original)
    before = snapshot(directory)
    for action in (["pause", directory, "--policy-only"], ["fill", directory, "--cancel-update"]):
        refused = run(*action, "--if-scope", other_job["control_scope"], code=2)
        assert "Refresh its status" in refused.stderr and snapshot(directory) == before, refused
    for selector in (("status", unstarted), ("plan", "--status", "--from-plan", unstarted)):
        unrelated = json.loads(run(*selector, "--inspect", "--json", code=2).stdout)
        assert not unrelated["inspection_complete"] and unrelated["status"] == "unavailable"
        assert "different job" in unrelated["diagnosis"]["condition"] and not list(unused.iterdir())
        assert {item["directory"]: item["status"] for item in unrelated["destinations"]} == {
            str(directory): "different-job", str(unused): "not-started"}
    status = json.loads(run("status", directory, "--json").stdout)
    assert status["read_only"] and status["inspection_complete"] and status["update_status"] == "none"
    assert status["inspection_kind"] == "saved-progress" and status["live_writer_health_checked"]
    assert status["destinations"][0]["owner"]["status"] == "stopped"
    assert not status["destinations"][0]["owner"]["lock_held"]
    assert status["destinations"][0]["completed_files"] == 1 and status["destinations"][0]["completed_members"] == 2
    assert status["diagnosis"]["status"] == status["destinations"][0]["status"] == "complete"
    human = run("status", directory).stdout
    assert status["diagnosis"]["condition"] in human and "Member limit reached" in human and "2 saved members" in human
    assert "Membership:" not in human and "not-queried" not in human and "--verbose" in human
    assert not run("status", directory, "--quiet").stdout
    detail = run("status", directory, "--verbose").stdout
    assert "Membership:" in detail and "1 file, 2 members" in detail and "local time" in detail, detail
    assert "Unix milliseconds" not in detail and "Unix seconds" not in detail
    assert status["diagnosis"]["next_safe_action"] == "No action needed for this fill."
    assert "controller_recovery" not in status
    inspected = json.loads(run("status", directory, "--inspect", "--json").stdout)
    assert inspected["controller_recovery"]["status"] == "complete"
    assert "Controller recovery:" in run("status", directory, "--inspect").stdout
    assert snapshot(directory) == before
    status_review = root / "status.plan"
    run("plan", directory, "--save-plan", status_review)
    selected = json.loads(run("status", "--from-plan", status_review, "--json").stdout)
    assert Path(selected["job_directory"]).samefile(directory)
    assert selected["control_scope"] == status["control_scope"] and selected["job_id"] == status["job_id"]
    offline = root / "offline future policy"
    directory.rename(offline)
    try:
        status = json.loads(run("plan", "--status", status_review, "--json", code=2).stdout)
        assert status["read_only"] and not status["inspection_complete"] and status["status"] == "unavailable"
        assert "job_directory" not in status and "control_scope" not in status
    finally:
        offline.rename(directory)
    assert snapshot(directory) == before
    if os.name != "nt":
        import fcntl
        fd = os.open(directory, os.O_RDONLY)
        with original.open("rb") as output:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                fcntl.flock(output, fcntl.LOCK_EX | fcntl.LOCK_NB)
                locked = json.loads(run("fill", "--status", directory, "--json").stdout)
                assert locked["inspection_complete"] and locked["diagnosis"]["status"] == "complete"
                with private_record(directory, "grow-farm.owner").open("rb") as owner:
                    fcntl.flock(owner, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    held = json.loads(run("status", directory, "--json").stdout)
                    assert held["destinations"][0]["owner"]["lock_held"] and held["diagnosis"]["status"] == "owner-unconfirmed"
                    inspected = json.loads(run("status", directory, "--inspect", "--json", code=(0, 2)).stdout)
                    recovery = inspected["controller_recovery"]
                    assert recovery["status"] == "writer-present" and recovery["held_locks"] == 1, recovery
                run("plan", directory, "--json")
            finally:
                os.close(fd)
        assert snapshot(directory) == before, "inspection under writer locks changed saved data"
    run("plan", directory, "--capacity-bytes", 1, "--json", code=2)
    assert snapshot(directory) == before, "refused storage preview changed saved work"
    lowered = json.loads(run("plan", directory, "--max-total-members", 1, "--json").stdout)
    assert lowered["feasible"] and lowered["destinations"][0]["members"] >= header(original)[3]
    assert "fill with the same destinations and limits" in run("plan", directory, "--max-total-members", 1).stdout
    assert snapshot(directory) == before, "lower future target preview changed saved work"
    run("fill", directory, "--max-total-members", 1, *runtime, "--quiet")
    assert digest(original) == original_hash and list(directory.glob("*.gplot")) == [original]
    run("fill", directory, "--max-total-members", 2, *runtime, "--quiet")
    before = snapshot(directory)
    run("fill", "-r", directory, *runtime, "--strength", 3, code=2)
    assert snapshot(directory) == before

    # Save a future parameter set while the old limits leave no new groups,
    # then grow the allowance in a separate revision.
    run("fill", "--update", directory, "--group-members", 3, "--strength", 3,
        "--farming-max-eligible-groups", 2, *runtime, "--quiet")
    assert digest(original) == original_hash
    before = snapshot(directory)

    review = root / "revised future.plan"
    planned = json.loads(run("plan", directory, "--capacity-bytes", "64M", "--headroom-bytes", "1M",
                             "--group-members", 3, "--strength", 3, "--max-groups", 2, "--max-total-members", 5,
                             "--farming-max-eligible-groups", 2, "--save-plan", review, "--json").stdout)
    assert planned["feasible"] and planned["model"] in ("group-farming-5", "group-farming-6")
    assert planned["destinations"][0]["files"] == 2 and planned["destinations"][0]["members"] == 5
    assert planned["destinations"][0]["group_members"] == 3
    assert json.loads(run("plan", "--assess-jobs", review, "--json").stdout)["feasible"]
    for action in ("pause", "resume", "retire", "drain"):
        for selector in ((review,), ("-F", review), ("--from-plan", review)):
            refused = run(action, *selector, "--policy-only", code=2)
            assert "job destination" in refused.stderr, refused
    for selector in ((review,), ("--from-plan", review), (directory,), ("--manifest", private_record(directory, "grow-farm.plan")),
                     (directory, "--update"), (directory, "--extend"), (directory, "--cancel-update"),
                     ("--relocate", directory, unused)):
        for action in (("plan",), ("fill", "--plan-only"), ("fill",)):
            refused = run(*action, "--no-resume", *selector, *runtime, code=2)
            assert "--no-resume" in refused.stderr, refused
    for action in ("--update", "--cancel-update"):
        refused = run("fill", "--replot", action, directory, code=2)
        assert "--replot requires" in refused.stderr, refused
    assert snapshot(directory) == before and SEED not in review.read_text(encoding="utf-8")
    replay = json.loads(run("fill", "--from-plan", review, *runtime, "--plan-only", "--json").stdout)
    assert replay["fill_scope"] == planned["fill_scope"]
    assert planned["existing_job"] and planned["job_id"] == selected["job_id"] == replay["job_id"]
    run("fill", review, *runtime, "--quiet", "--if-scope", planned["fill_scope"], point="farm-plan-all-staged", code=86)
    assert digest(original) == original_hash and private_record(directory, "grow-farm.plan.next").is_file()
    def diagnose_job():
        unchanged = snapshot(directory)
        report = json.loads(run("doctor", directory, "--json").stdout)
        assert report["plot_format"] == "pos2-1.0"
        assert snapshot(directory) == unchanged, "doctor changed saved work"
        saved, = (row for row in report["checks"] if row["name"] == "Saved job")
        return saved

    pending = diagnose_job()
    assert pending["status"] == "warning" and "revision is pending" in pending["detail"], pending
    staged = private_record(directory, "grow-farm.plan.next")
    intact = staged.read_bytes()
    try:
        staged.write_bytes(intact[:-1])
        damaged = diagnose_job()
        assert damaged["status"] == "warning" and "checksum" in damaged["detail"], damaged
    finally:
        staged.write_bytes(intact)
    recovery = json.loads(run("fill", "-r", directory, *runtime, "--plan-only", "--json").stdout)
    assert recovery["existing_job"] and recovery["job_id"] == selected["job_id"]
    run("fill", "-r", directory, *runtime, "--quiet", "--if-scope", recovery["fill_scope"])
    clean = diagnose_job()
    assert clean["status"] == "info" and "Saved fill" in clean["detail"], clean
    added_plot, = set(directory.glob("*.gplot")) - {original}
    paths = [original, added_plot]
    assert [header(path)[2:4] for path in paths] == [(2, 2), (3, 3)]
    assert digest(original) == original_hash
    verify(paths[1])
    status = json.loads(run("fill", "--status", directory, "--json").stdout)
    assert status["destinations"][0]["completed_members"] == 5 and status["future_strength"] == 3
    before = snapshot(directory)
    run("fill", review, *runtime, code=2)
    assert snapshot(directory) == before, "stale revision preview changed a newer job"

    saved_hashes = [digest(path) for path in paths]
    # Refused requests remain inspectable and can be replaced deliberately.
    run("fill", "--update", directory, "--capacity-bytes", 1, *runtime, code=2)
    status = json.loads(run("plan", "--status", directory, "--json").stdout)
    assert status["update_status"] == "refused" and status["update_reason"]
    run("fill", "--update", directory, "--capacity-bytes", "72M", *runtime, "--quiet")
    status = json.loads(run("plan", "--status", directory, "--json").stdout)
    assert status["update_status"] == "applied" and status["destinations"][0]["completed_members"] == 5
    assert [digest(path) for path in paths] == saved_hashes
    if os.name != "nt":
        fd = os.open(directory, os.O_RDONLY)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            update = ["fill", "--update", directory, "--capacity-bytes", "80M", *runtime, "--json"]
            preview = json.loads(run(*update, "--plan-only").stdout)
            later = ["fill", "--update", directory, "--capacity-bytes", "84M", *runtime, "--json"]
            reviewed = json.loads(run(*later, "--plan-only").stdout)
            queued = json.loads(run(*update, "--if-scope", preview["fill_scope"]).stdout)
            assert queued["status"] == "queued"
            assert "fill_scope" not in json.loads(run(*later, "--plan-only").stdout)
            refused = run(*later, "--if-scope", reviewed["fill_scope"], code=2)
            assert "update is pending" in refused.stderr, refused
            waiting = json.loads(run("plan", "--status", directory, "--json").stdout)
            assert waiting["update_status"] == waiting["diagnosis"]["status"] == "queued"
            assert status["control_scope"] != waiting["control_scope"]
            refused = run("fill", "--cancel-update", directory, "--if-scope", status["control_scope"], code=2)
            assert "pending requests changed" in refused.stderr, refused
            for operation in ("plan", "fill"):
                assert "update is pending" in run(operation, directory, "--repair-only", *runtime, code=2).stderr
            assert json.loads(run("status", directory, "--json").stdout)["update_status"] == "queued"
            with private_record(directory, "grow-farm.update.lock").open("rb") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                refused = run("fill", "--cancel-update", directory, "--json", code=2)
                assert "Nothing was cancelled" in refused.stderr and not refused.stdout, refused
            assert json.loads(run("status", directory, "--json").stdout)["update_status"] == "queued"
            cancelled = run("fill", "--cancel-update", directory, "--if-scope", waiting["control_scope"], "--json")
            assert json.loads(cancelled.stdout)["status"] == "cancelled" and not cancelled.stderr, cancelled
            assert json.loads(run("fill", "--cancel-update", directory, "--json").stdout)["status"] == "none"
            cancelled = json.loads(run("status", directory, "--json").stdout)
            assert cancelled["update_status"] == "cancelled"
            assert next(record for record in cancelled["updates"] if record["id"] == queued["request_id"])["status"] == "cancelled"
        finally:
            os.close(fd)
    empty = root / "no mounted descendants"
    empty.mkdir()
    refused = run("plan", "--discover-drives", empty, "--json", code=2)
    assert "no eligible drives found" in refused.stdout + refused.stderr and not list(empty.iterdir())

    added = root / "added future policy"
    added.mkdir()
    extension = ["fill", "--extend", directory, added, "--farming-max-eligible-groups", 4, *runtime]
    preview = json.loads(run(*extension, "--plan-only", "--json").stdout)
    if preview.get("system_destinations"):
        assert len(preview["system_destinations"]) == 1 and added.samefile(preview["system_destinations"][0])
        before = snapshot(directory)
        refused = run(*extension, code=2)
        assert "--directory-only" in refused.stderr and snapshot(directory) == before and not list(added.iterdir())
    extension += ["--if-scope", preview["fill_scope"]]
    # Even an empty folder at the same path can now belong to a different drive.
    original_folder = added.rename(root / "reviewed extension")
    added.mkdir()
    before = snapshot(directory)
    refused = run(*extension, code=2)
    assert "changed after preview" in refused.stderr and snapshot(directory) == before and not list(added.iterdir())
    added.rmdir()
    original_folder.rename(added)
    run(*extension, "--quiet", point="farm-plan-all-staged", code=86)
    assert list(private_record(directory, "grow-farm.plan").parent.glob("grow-farm.update-*.request"))
    recovery = json.loads(run("fill", "-r", added, *runtime, "--plan-only", "--json").stdout)
    assert recovery["job_id"] == selected["job_id"]
    run("fill", "-r", added, *runtime, "--quiet", "--if-scope", recovery["fill_scope"])
    applied = json.loads(run("status", added, "--json").stdout)
    assert applied["update_status"] == "applied" and any(record["status"] == "applied" for record in applied["updates"])
    assert [digest(path) for path in paths] == saved_hashes
    additions = list(added.glob("*.gplot"))
    assert sorted(header(path)[2:4] for path in additions) == [(3, 2), (3, 3)]
    assert digest(private_record(directory, "grow-farm.plan")) == digest(private_record(added, "grow-farm.plan"))
    verify(additions[0])
    status_review = root / "expanded status.plan"
    run("plan", added, "--save-plan", status_review)
    before = (snapshot(directory), snapshot(added))
    directory.rename(offline)
    try:
        status = json.loads(run("fill", "--status", status_review, "--json", code=2).stdout)
        assert not status["inspection_complete"] and not status["destinations"][0]["available"]
        assert not status["live_writer_health_checked"] and not status["destinations"][0]["owner"]["checked"]
        assert status["destinations"][0]["owner"]["status"] == "unavailable"
        assert status["destinations"][1]["owner"]["checked"] and status["destinations"][1]["owner"]["status"] == "stopped"
        assert status["destinations"][1]["completed_members"] == 5
        assert status["diagnosis"]["status"] == "unavailable" and status["destinations"][1]["diagnosis"]["status"] == "complete"
    finally:
        offline.rename(directory)
    assert (snapshot(directory), snapshot(added)) == before

    protected = {path: digest(path) for path in [*paths, *additions]}
    for action, intent in (("pause", "paused"), ("drain", "draining")):
        run(action, directory, "--quiet")
        controlled = json.loads(run("status", added, "--json").stdout)
        assert controlled["control"] == intent
        run("resume", added, "--quiet")
        assert json.loads(run("status", directory, "--json").stdout)["control"] == "active"
        run(action, directory, "--destination", added, "--quiet")
        controlled = json.loads(run("status", directory, "--json").stdout)
        by_directory = {entry["directory"]: entry for entry in controlled["destinations"]}
        assert controlled["control"] == "active" and by_directory[str(added)]["status"] == intent
        assert controlled["diagnosis"]["status"] == intent and "--destination" in controlled["diagnosis"]["next_safe_action"]
        assert by_directory[str(directory)]["status"] != intent
        run("resume", directory, "--destination", added, "--quiet")
        assert {path: digest(path) for path in protected} == protected, "idle lifecycle command changed completed plots"
    run("fill", directory, *runtime, "--quiet")
    assert {path: digest(path) for path in protected} == protected, "repeat fill regenerated completed work"
    deep = json.loads(run("status", added, "--inspect", "--json").stdout)
    assert deep["inspection_kind"] == "construction" and deep["inspection_complete"]
    assert deep["diagnosis"]["status"] == "complete" and "inspected" in deep["diagnosis"]["evidence"]
    progress = private_record(Path(deep["destinations"][-1]["directory"]), "grow-farm.progress")
    held = root / "unavailable final drive observation"
    progress.rename(held)
    try:
        unknown = json.loads(run("status", directory, "--json", code=2).stdout)
        assert not unknown["destinations"][-1]["observation_available"] and unknown["destinations"][0]["status"] == "complete"
        assert unknown["diagnosis"]["status"] == "observations-unavailable" and "--inspect" in unknown["diagnosis"]["next_safe_action"]
        partial = run("status", directory, code=2).stdout
        assert "Partial counts" in partial and partial.count(unknown["diagnosis"]["next_safe_action"]) == 1
        assert deep["destinations"][-1]["directory"] in partial
    finally:
        held.rename(progress)
    watched_before = snapshot(directory), snapshot(added)
    samples = watch_status(command, root / "status-watch.log", added)
    check_web_status(command, root / "status-web.log", added, parent=root)
    absent = root / "unmounted share"
    assert "existing private directory" in run("status", added, "--web-dir", absent, code=2).stderr
    assert not absent.exists()
    assert all(sample["read_only"] and sample["inspection_kind"] == "saved-progress" for sample in samples)
    assert (snapshot(directory), snapshot(added)) == watched_before, "status watch mutated saved work"
    run("retire", directory, "--destination", added, "--quiet")
    retired = json.loads(run("status", directory, "--json").stdout)
    by_directory = {entry["directory"]: entry for entry in retired["destinations"]}
    assert by_directory[str(added)]["membership"] == "detached" and by_directory[str(added)]["control"] == "retired"
    assert by_directory[str(directory)]["membership"] == "member" and by_directory[str(directory)]["control"] == "active"
    assert {path: digest(path) for path in protected} == protected, "retirement removed or rewrote a completed plot"

    progressing = root / "progress-only review"
    progressing.mkdir()
    run("fill", "--directory-only", progressing, *runtime, "-k", 18, "--construction", "incremental", "--batch-members", 1,
        "--group-members", 3, "--max-groups", 1, "--max-total-members", 3, "--capacity-bytes", "32M", "--leave-free", 0,
        "--seed", SEED, "-f", FARMER, "--pool-ph", POOL, "--quiet", point="published", code=86)
    active = next(progressing.glob("*.gplot.partial"))
    assert not list(progressing.glob("*.gplot"))
    assert header(active)[3] < 3
    progress_review = root / "progress-tolerant.plan"
    private_forecast = json.loads(run("plan", progressing, "--save-plan", progress_review, "--json").stdout)["completion_forecast"]
    assert private_forecast["remaining_members"] == 3
    assert 0 < header(active)[3] <= private_forecast["committed_remaining_members"] <= 3
    assert progress_review.read_text(encoding="utf-8").startswith("ordinary-group-farming-preview-v2\n")
    continued = run("fill", "-r", progressing, *runtime, "--quiet")
    active, = [Path(line) for line in continued.stdout.splitlines()]
    assert active.parent == progressing
    completed_hash = digest(active)
    assert header(active)[3] == 3
    run("fill", progress_review, *runtime, "--quiet")
    assert digest(active) == completed_hash and list(progressing.glob("*.gplot")) == [active], "progress-only review rebase changed completed plots"

    live_cases = [("active future policy", False, False), ("refused active policy", True, False)]
    if os.name != "nt":
        live_cases.append(("active after retirement", False, True))
    for label, refused_update, after_retirement in live_cases:
        live = root / label
        live.mkdir()
        live_log = root / (label + ".log")
        construction = [*runtime, "--construction", "incremental", "--batch-members", 1]
        policy = ["-k", 18, "--strength", 2, "--group-members", 8, "--max-groups", 2,
                  "--max-total-members", 11, "--capacity-bytes", "128M", "--headroom-bytes", 0,
                  "--farming-max-eligible-groups", 4, "--seed", SEED, "-f", FARMER, "--pool-ph", POOL]
        if after_retirement:
            # Removing the first lane changes the live worker's index.
            retired = root / "retired before active policy"
            retired.mkdir()
            run("fill", "--directory-only", retired, live, *construction, *policy, point="farm-plan-published:2", code=86)
            run("retire", live, "--destination", retired, "--policy-only")
            policy = ["--resume"]
        with live_log.open("w", encoding="utf-8") as output:
            process = subprocess.Popen(command("fill", "--directory-only", live, *construction, *policy, "--json"),
                                       stdout=output, stderr=subprocess.STDOUT)
            try:
                stopped = False
                deadline = time.monotonic() + 30
                started = False
                while process.poll() is None and time.monotonic() < deadline:
                    for path in live.glob("*.gplot.partial"):
                        try:
                            started = header(path)[3] > 0
                        except (OSError, AssertionError, struct.error):
                            pass  # A header being committed is not yet a stable active group.
                    if started:
                        break
                    time.sleep(0.01)
                assert process.poll() is None and started, live_log.read_text(encoding="utf-8")
                if os.name != "nt":
                    process.send_signal(signal.SIGSTOP)
                    stopped = True
                    attached = run("fill", live, *runtime, "--json", code=(0, 2))
                    attached_status = json.loads(attached.stdout.splitlines()[-1])
                    assert attached_status["farming_status"] and attached_status["read_only"] and attached_status["live_writer_health_checked"]
                    owner = next(row["owner"] for row in attached_status["destinations"] if row["directory"] == str(live))
                    assert owner["lock_held"] and owner["local_process_proven"] and owner["status"] in ("live", "unresponsive-owner")
                    if after_retirement:
                        # Startup acknowledges retirement before the first claim.
                        retired_before = snapshot(retired)
                request = run("fill", "--update", live, "--group-members", 3, "--strength", 3,
                              "--max-groups", 3, "--max-total-members", 11 if refused_update else 14,
                              "--capacity-bytes", 1 if refused_update else "128M", *runtime, "--json",
                              code=(0, 2) if refused_update else 0)
                # An update can be queued or settled before the requester returns.
                # The active fill must finish under the resulting policy.
                if request.returncode:
                    assert "completed plots, active reservations and recovery metadata" in request.stderr
                else:
                    assert '"status":"queued"' in request.stdout or '"farming_plan":true' in request.stdout
                if stopped and not refused_update:
                    first_request = json.loads(request.stdout)["request_id"]
                    second_request = json.loads(run("fill", "--update", live, "--leave-free", "1M", *runtime, "--json").stdout)
                    repeated = json.loads(run("fill", "--update", live, "--leave-free", "1M", *runtime, "--json").stdout)
                    assert second_request["status"] == "queued" and repeated["request_id"] == second_request["request_id"]
                    waiting = json.loads(run("status", live, "--json").stdout)
                    receipts = {record["id"]: record for record in waiting["updates"]}
                    assert receipts[first_request]["status"] == "superseded" and receipts[second_request["request_id"]]["status"] == "accepted"
                if stopped:
                    # Retain the request lock while the writer reaches its next
                    # checkpoint. A temporary mailbox owner must not end the fill.
                    with private_record(live, "grow-farm.update.lock").open("rb") as mailbox:
                        fcntl.flock(mailbox, fcntl.LOCK_EX | fcntl.LOCK_NB)
                        process.send_signal(signal.SIGCONT)
                        stopped = False
                        try:
                            process.wait(timeout=2)
                        except subprocess.TimeoutExpired:
                            pass
                        else:
                            raise AssertionError("fill exited while the update mailbox was locked")
                assert process.wait(timeout=180) == 0, live_log.read_text(encoding="utf-8")
            finally:
                if stopped and process.poll() is None:
                    process.send_signal(signal.SIGCONT)
                if process.poll() is None:
                    process.terminate()
                    process.wait(timeout=30)
        paths = list(live.glob("*.gplot"))
        expected = [(2, 8), (2, 3)] if refused_update else [(2, 8), (3, 3), (3, 3)]
        assert sorted(header(path)[2:4] for path in paths) == sorted(expected), live_log.read_text(encoding="utf-8")
        status = json.loads(run("fill", "--status", live, "--json").stdout)
        assert status["update_status"] == ("refused" if refused_update else "applied")
        active = next(row for row in status["destinations"] if row["directory"] == str(live))
        assert active["completed_members"] == (11 if refused_update else 14)
        if after_retirement:
            assert snapshot(retired) == retired_before
        assert any(record["status"] == ("refused" if refused_update else "applied") for record in status["updates"])
        if refused_update:
            assert status["update_reason"]
        for path in paths:
            verify(path)
    print("PASS resizing, future parameter cohorts, live updates, refusal/cancellation, read-only status and revision recovery", flush=True)


def check_unavailable_partial(run, verify, root):
    directory = root / "unavailable first partial"
    members = [directory / name for name in ("left", "right")]
    for lane in members:
        lane.mkdir(parents=True)
    runtime = ["--compute", "off", "-d", "cpu", "-M", "512M", "-j", 1,
               "--construction", "incremental", "--destination-temp", "on", "--batch-members", 1]
    run("fill", "--directory-only", *members, *runtime, "-k", 18, "--group-members", 2, "--max-total-members", 2, "--max-groups", 1,
        "--capacity-bytes", "64M", "--leave-free", 0, "-f", FARMER, "--pool-ph", POOL, "-S", SEED,
        point="initialized", code=86)
    partial, = directory.glob("*/*.gplot.partial")
    owner = partial.parent
    available, = [member for member in members if member != owner]
    offline = directory / "offline"
    owner.rename(offline)
    before = snapshot(offline)
    try:
        paused = run("fill", "-r", "--allow-missing", available, *runtime, "--json", code=4)
        records = [json.loads(row) for row in paused.stdout.splitlines() if row.startswith("{")]
        action = next(row["next_action"] for row in records if row.get("farming_plan"))
        assert "temporary space" in action and "work already in progress" in action and "--allow-missing" in action, action
        totals = records[-1]
        assert totals["stop_reason"] == "pending-replicas" and totals["members"] == 0
        assert snapshot(offline) == before and not owner.exists() and not list(available.glob("*.gplot*"))
    finally:
        offline.rename(owner)
    run("fill", "-r", available, *runtime, "--quiet")
    assert all(header(next(member.glob("*.gplot")))[3] == 2 for member in members)

    # A published checkpoint within a repair is not a complete replacement.
    # Unavailable shared scratch must not shorten the saved group.
    original, = available.glob("*.gplot")
    expected = digest(original)
    original.unlink()

    def check_repair_wait():
        for command in (("status", "--inspect"), ("plan", *runtime, "--repair-only")):
            report = json.loads(run(*command, available, "--json", code=2).stdout)
            action = next(row["next_action"] for row in report["destinations"] if row["directory"] == str(available))
            assert "Reconnect" in action and "temporary space" in action and "--allow-missing" not in action

    owner.rename(offline)
    try:
        check_repair_wait()
    finally:
        offline.rename(owner)
    run("fill", available, "--repair-only", *runtime, point="published", code=86)
    partial, = available.glob("*.gplot.partial")
    assert header(partial)[3] == 1
    prefix = digest(partial)
    owner.rename(offline)
    try:
        check_repair_wait()
        for mode in ("--repair-only", "--resume"):
            run("fill", available, mode, "--allow-missing", *runtime, "--quiet", code=4)
            assert not list(available.glob("*.gplot")) and digest(partial) == prefix
    finally:
        offline.rename(owner)
    run("fill", available, "--repair-only", *runtime, "--quiet")
    rebuilt, = available.glob("*.gplot")
    assert digest(rebuilt) == expected and not partial.exists()
    verify(rebuilt)

    paused = root / "paused partial publication"
    paused.mkdir()
    run("fill", "--directory-only", paused, *runtime, "-k", 18, "--group-members", 3, "--max-total-members", 3, "--max-groups", 1,
        "--capacity-bytes", "64M", "--leave-free", 0, "-f", FARMER, "--pool-ph", POOL, "-S", SEED,
        point="published", code=86)
    private, = paused.glob("*.gplot.partial")
    public = private.with_suffix("")
    assert not public.exists() and header(private)[3] == 1
    run("pause", paused, "--policy-only")
    for published in (False, True):
        if published:
            # Older writers could leave a readable prefix under its final name before its extent was sealed.
            private.rename(public)
        audit = ["fill", paused, "--resume", *runtime]
        assert run(*audit, "--quiet").stdout.splitlines() == ([str(public)] if published else [])
        report = json.loads(run(*audit, "--json").stdout.splitlines()[-1])
        assert report["new_durable_members"] == 0 and report["inherited_members"] == int(published), report
        assert public.exists() == published and private.exists() != published
    verify(public)


def check_paused_destination(run, verify, root):
    for mode, point in (("external", "external-run-after-checkpoint"), ("incremental", "published")):
        left, right, scratch = [root / (mode + " paused " + name) for name in ("left", "right", "scratch")]
        for directory in (left, right, scratch):
            directory.mkdir()
        runtime = ["--compute", "off", "-d", "cpu", "-M", "512M", "-j", 1, "--batch-members", 1,
                   "--construction", mode, "--destination-temp", "off", "-t", scratch, "--temp-capacity-bytes", "64M"]
        run("fill", "--directory-only", left, right, *runtime, "-k", 18, "--group-members", 3, "--max-total-members", 3,
            "--max-groups", 1, "--capacity-bytes", "64M", "--leave-free", 0, "-f", FARMER, "--pool-ph", POOL,
            "-S", SEED, point="farm-plan-published", code=86)
        if mode == "incremental":
            active = json.loads(run("status", left, "--json", code=(0, 2)).stdout)
            run("drain", left, "--policy-only", "--quiet", "--if-scope", active["control_scope"])
            draining = run("plan", left, *runtime).stdout
            assert "Plan: draining" in draining and "Next:" not in draining and "After resuming:" in draining, draining
            report = json.loads(run("plan", left, *runtime, "--json").stdout)
            assert report["control"] == "draining" and all(d["control"] == "draining" for d in report["destinations"])
            refused = run("resume", left, "--policy-only", "--if-scope", active["control_scope"], code=2)
            assert "Refresh its status" in refused.stderr, refused
            status = json.loads(run("status", right, "--json", code=(0, 2)).stdout)
            run("resume", left, "--policy-only", "--quiet", "--if-scope", status["control_scope"])
        status = json.loads(run("status", left, "--json", code=(0, 2)).stdout)
        run("pause", left, "--destination", right, "--policy-only", "--quiet", "--if-scope", status["control_scope"])
        partial_plan = run("plan", left, *runtime).stdout
        assert "partly on hold" in partial_plan and "Next:" in partial_plan and "--destination" in partial_plan, partial_plan
        run("pause", left, "--policy-only", "--quiet")
        held = run("plan", left, *runtime).stdout
        assert "Plan: paused" in held and "Next:" not in held and "After resuming:" in held, held
        report = json.loads(run("plan", left, *runtime, "--json").stdout)
        actions = {Path(lane["directory"]): lane["next_action"] for lane in report["destinations"]}
        assert report["control"] == "paused" and all(d["control"] == "paused" for d in report["destinations"])
        assert "--destination" not in actions[left] and actions[left].count("--policy-only") == 1, actions
        assert "--destination" in actions[right] and actions[right].count("--policy-only") == 2, actions
        run("resume", left, "--policy-only", "--quiet")
        run("fill", left, "--resume", *runtime, "--quiet", point=point, code=86)
        partial, = left.glob("*.gplot.partial")
        visible = mode == "incremental"
        if visible:
            # A legacy writer may have exposed its first member before the extent was sealed.
            partial = partial.rename(partial.with_suffix(""))
            assert header(partial)[3] == 1
        run("pause", left, "--destination", left, "--policy-only", "--quiet")
        run("resume", left, "--destination", right, "--policy-only", "--quiet")
        protected = [path for base in (left, scratch) for path in base.rglob("*")
                     if path.is_file() and ".xchplot2" not in path.relative_to(base).parts]
        assert partial in protected and (visible or list(scratch.rglob("run-*")))
        def stamp(path):
            info = path.stat()
            return info.st_ino, info.st_size, info.st_mtime_ns, digest(path)
        before = {path: stamp(path) for path in protected}
        result = run("fill", left, "--resume", *runtime, "--json")
        totals = json.loads(result.stdout.splitlines()[-1])
        assert totals["new_durable_members"] == 3 and totals["inherited_members"] == int(visible), totals
        assert {path: stamp(path) for path in protected} == before
        right_plot, = right.glob("*.gplot")
        assert header(right_plot)[3] == 3
        paths = run("fill", left, "--resume", *runtime, "--quiet").stdout.splitlines()
        assert set(paths) == {str(right_plot)} | ({str(partial)} if visible else set()), paths
        status = json.loads(run("status", left, "--inspect", "--json").stdout)
        lanes = {Path(lane["directory"]): lane for lane in status["destinations"]}
        assert status["inspection_complete"] and lanes[left]["control"] == "paused" and lanes[left]["pending_files"] == 1
        assert lanes[right]["completed_members"] == 3 and lanes[right]["pending_files"] == 0
        assert status["diagnosis"]["status"] == "paused" and lanes[right]["diagnosis"]["status"] == "complete"
        verify(right_plot)
        right_stamp = stamp(right_plot)
        run("resume", left, "--destination", left, "--policy-only", "--quiet")
        run("fill", left, "--resume", *runtime, "--quiet")
        left_plot, = left.glob("*.gplot")
        assert header(left_plot)[3] == 3 and stamp(right_plot) == right_stamp
        verify(left_plot)
        status = json.loads(run("status", left, "--inspect", "--json").stdout)
        assert all(lane["pending_files"] == 0 and lane["completed_members"] == 3 for lane in status["destinations"])


def check_farm_remounts(run, verify, root, runtime):
    keys = ["-f", FARMER, "--pool-ph", POOL, "-S", SEED]
    limits = ["-k", 18, "--group-members", 1, "--max-groups", 1, "--max-total-members", 1,
              "--capacity-bytes", "64M", "--leave-free", 0, "--directory-only"]
    a, b, c = (root / name for name in ("remount a", "remount b", "remount c"))
    a.mkdir()
    b.mkdir()
    run("fill", a, b, *keys, *limits, *runtime)
    original = [digest(next(d.glob("*.gplot"))) for d in (a, b)]
    b.rename(c)
    review = root / "rebound.plan"
    before = [snapshot(d) for d in (a, c)]
    for options in ([a, c, "--save-plan", review], [review]):
        report = json.loads(run("plan", *options, *runtime, "--json").stdout)
        assert [row["directory"] for row in report["destinations"]] == [str(a), str(c)]
    assert [snapshot(d) for d in (a, c)] == before
    run("fill", review, *runtime)

    # One selector must find both owners after exchanging mount points.
    previous = json.loads(run("status", a, "--json", code=(0, 2)).stdout)
    a.rename(b)
    c.rename(a)
    refused = run("pause", a, "--destination", a, "--policy-only", "--if-scope", previous["control_scope"], code=2)
    assert "Refresh its status" in refused.stderr, refused
    run("pause", a, "--destination", a, "--policy-only")
    status = json.loads(run("status", a, "--inspect", "--json").stdout)
    assert [(d["directory"], d["control"]) for d in status["destinations"]] == [
        (str(b), "active"), (str(a), "paused")]
    run("resume", b, "--destination", a, "--policy-only", "--if-scope", status["control_scope"])
    run("fill", a, "-r", "--allow-missing", *runtime)
    assert [digest(next(d.glob("*.gplot"))) for d in (b, a)] == original

    if sys.platform == "linux":
        # A former member can have a new writer. Its directory lock must
        # not keep the active member restarting at every policy boundary.
        import fcntl

        retired, live = root / "retired drive", root / "active drive"
        retired.mkdir()
        live.mkdir()
        run("fill", retired, live, *keys, *limits, *runtime)
        active = json.loads(run("status", live, "--json").stdout)
        run("retire", live, "--destination", retired, "--policy-only", "--quiet", "--if-scope", active["control_scope"])
        run("fill", live, "-r", *runtime)
        previous = snapshot(retired)
        fd = os.open(retired, os.O_RDONLY)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            run("fill", live, "--update", "--max-groups", 2, "--max-total-members", 2, *runtime, timeout=30)
        finally:
            os.close(fd)
        assert len(list(live.glob("*.gplot"))) == 2 and snapshot(retired) == previous

    if os.name == "posix" and os.geteuid() != 0:
        # A mounted drive can still be unavailable for inventory. Rechecking
        # its mount must not preempt admitted work on the other drive.
        bad, good = root / "inaccessible drive", root / "healthy peer"
        bad.mkdir()
        good.mkdir()
        run("fill", bad, good, *keys, *limits, *runtime, point="farm-plan-published:2", code=86)
        blocked = bad / "temporarily unreadable"
        blocked.mkdir()
        blocked.chmod(0)
        try:
            # A refresh is optional on plain fill, never on an explicitly
            # requested change. Neither may revise a partial inventory.
            before = private_record(good, "grow-farm.plan").read_bytes()
            refused = run("plan", good, "--max-total-members", 2, *runtime, code=2)
            assert str(blocked) in refused.stderr
            preview = json.loads(run("plan", good, *runtime, "--json", code=2).stdout)
            action = preview["next_action"]
            assert str(blocked) in action and "--allow-missing" in action and "temporary space" not in action, action
            intact = snapshot(good)
            for strict in ("--resume", "--repair-only"):
                refused = run("fill", good, strict, *runtime, code=2, timeout=30)
                assert str(blocked) in refused.stderr and snapshot(good) == intact, refused
            started = run("fill", good, "--directory-only", *runtime, point="initialized", code=86, timeout=30)
            assert str(blocked) in started.stderr and private_record(good, "grow-farm.plan").read_bytes() == before
            result = run("fill", good, "-r", "--allow-missing", *runtime, code=4, timeout=30)
            assert str(blocked) in result.stderr and not list(bad.glob("*.gplot"))
            published, = good.glob("*.gplot")
            verify(published)
        finally:
            blocked.chmod(0o700)
        run("fill", good, "-r", *runtime)
        verify(next(bad.glob("*.gplot")))

    # A policy handoff can finish while a paused external checkpoint still
    # names its old directory. A second process must be able to resume it.
    scratch = root / "remount scratch"
    scratch.mkdir()
    external = [*runtime, "--construction", "external", "-t", scratch, "--temp-capacity-bytes", "64M"]
    for mode in ("automatic", "paused", "interrupted"):
        old, current = root / (mode + " old"), root / (mode + " moved")
        old.mkdir()
        run("fill", old, *keys, *limits, "--group-members", 3, "--max-total-members", 3, *external,
            point="external-run-after-checkpoint", code=86)
        if mode == "paused":
            run("pause", old, "--policy-only")
        old.rename(current)
        if mode == "automatic":
            run("plan", current, *external, "--capacity-bytes", "65M")
            run("fill", current, *external)
        else:
            handoff = dict(point="farm-plan-published", code=86) if mode == "interrupted" else {}
            relocate = ["fill", current, "-r", "--relocate", old, current, *external]
            preview = json.loads(run(*relocate, "--plan-only", "--json").stdout)
            run(*relocate, "--if-scope", preview["fill_scope"], **handoff)
            lane, = json.loads(run("status", current, "--inspect", "--json").stdout)["destinations"]
            assert lane["pending_files"] == 1 and lane["directory"] == str(current), lane
            if mode == "paused":
                run("resume", current, "--policy-only")
        run("fill", current, "-r", *external)
        plot, = current.glob("*.gplot")
        assert not old.exists() and header(plot)[3] == 3
        verify(plot)


def check_farm_remount_previews(run, verify, root, runtime):
    a, b, c, d = (root / ("preview " + name) for name in "abcd")
    a.mkdir()
    b.mkdir()
    run("fill", a, b, "-f", FARMER, "--pool-ph", POOL, "-S", SEED, "-k", 18,
        "--group-members", 1, "--max-groups", 1, "--max-total-members", 1,
        "--capacity-bytes", "64M", "--leave-free", 0, "--directory-only", *runtime,
        point="farm-plan-published:2", code=86)

    # Neither saved directory can locate the other drive after both move.
    a.rename(c)
    b.rename(d)
    review = root / "both drives moved.plan"
    run("plan", c, d, "--save-plan", review, *runtime)
    for selector in ([review], ["--from-plan", review]):
        status = json.loads(run("status", *selector, "--inspect", "--json").stdout)
        assert status["inspection_complete"]
        assert [lane["directory"] for lane in status["destinations"]] == [str(c), str(d)]
    # The second member can still identify the first without its local plan.
    local = private_record(c, "grow-farm.plan")
    parked = local.rename(root / "first member policy copy")
    try:
        status = json.loads(run("status", review, "--inspect", "--json").stdout)
        assert status["inspection_complete"]
        plan = json.loads(run("plan", review, *runtime, "--json").stdout)
        for report in (status, plan):
            assert [lane["directory"] for lane in report["destinations"]] == [str(c), str(d)]
            assert all(lane["available"] for lane in report["destinations"])
        assert not local.exists()
    finally:
        parked.rename(local)
    c.rename(a)
    d.rename(b)

    run("retire", a, "--destination", b, "--policy-only")
    run("fill", a, "-r", *runtime, point="initialized", code=86)
    # A retired drive keeps the parent revision after the active drive
    # commits its new path. Only the new policy owns the writer's progress.
    before = snapshot(b)
    a.rename(d)
    run("fill", d, *runtime)
    report = json.loads(run("status", d, "--inspect", "--json").stdout)
    live, retired = report["destinations"]
    assert report["inspection_complete"] and live["completed_members"] == 1 and retired["detached_reclaimed"]
    run("fill", d, "-r", *runtime)
    assert snapshot(b) == before
    d.rename(a)

    # A retired drive can move without changing its committed history.
    b.rename(c)
    before = snapshot(c)
    review = root / "retired drive moved.plan"
    for options in ([a, c, "--max-total-members", 2, "--save-plan", review], [review]):
        report = json.loads(run("plan", *options, *runtime, "--json").stdout)
        live, retired = report["destinations"]
        assert live["directory"] == str(a) and live["available"]
        assert retired["membership"] == "detached" and retired["detached_reclaimed"]
    absent = c.rename(root / "retired drive offline")
    try:
        report = json.loads(run("plan", review, *runtime, "--json").stdout)
        live, retired = report["destinations"]
        assert live["directory"] == str(a) and live["available"]
        assert retired["membership"] == "detached" and not retired["available"]
    finally:
        absent.rename(c)

    # Reusing the old mount must leave the refreshed policy readable.
    a.rename(b)
    run("fill", b, *runtime, point="farm-plan-published", code=86)
    for options, code in ((["status", b, "--inspect"], 2), (["plan", b, *runtime], 0)):
        report = json.loads(run(*options, "--json", code=code).stdout)
        live, retired = report["destinations"]
        assert report["required_destinations"] == 1 and live["directory"] == str(b) and live["available"]
        assert retired["membership"] == "detached" and not retired["available"]
    assert snapshot(c) == before

    # A limit change still selects the live drive and leaves the retired
    # drive's policy untouched, including across a second interruption.
    review = root / "reused mount.plan"
    limits = ["--max-groups", 2, "--max-total-members", 2]
    for options in ([b, *limits, "--save-plan", review], [review]):
        report = json.loads(run("plan", *options, *runtime, "--json").stdout)
        live, retired = report["destinations"]
        assert live["directory"] == str(b) and live["available"]
        assert retired["membership"] == "detached" and not retired["available"]
    joint = json.loads(run("plan", "--assess-jobs", review, "--json").stdout)
    assert joint["offline_destinations"] == 1
    run("fill", b, *limits, *runtime, point="initialized", code=86)
    run("fill", b, "-r", *runtime)
    outputs = list(b.glob("*.gplot"))
    assert len(outputs) == 2 and snapshot(c) == before
    for output in outputs:
        verify(output)


def check_farm_staggered_return(run, command, verify, root, runtime):
    first, second, away = (root / ("swap " + name) for name in "abc")
    retired = root / "swap retired"
    first.mkdir()
    second.mkdir()
    retired.mkdir()
    run("fill", first, second, retired, "-f", FARMER, "--pool-ph", POOL, "-S", SEED, "-k", 18,
        "--group-members", 1, "--max-groups", 1, "--max-total-members", 1,
        "--capacity-bytes", "64M", "--leave-free", 0, "--directory-only", *runtime,
        point="farm-plan-published:3", code=86)
    run("pause", first, "--policy-only")
    run("retire", first, "--destination", retired, "--policy-only")
    run("fill", first, "-r", *runtime)
    before = snapshot(retired)
    run("resume", first, "--policy-only")
    # A detached drive occupying a missing member's path is not a
    # selector for that member. Reject even a queued retirement.
    first.rename(away)
    retired.rename(first)
    try:
        unchanged = [snapshot(p) for p in (first, second, away)]
        refused = run("retire", second, "--destination", first, "--policy-only", code=2)
        assert "distinct paths" in refused.stderr, refused
        assert [snapshot(p) for p in (first, second, away)] == unchanged
    finally:
        first.rename(retired)
        away.rename(first)
    # A newly named control target can identify a returning drive, but
    # cannot select another job or extend this one.
    second.rename(away)
    try:
        run("pause", first, "--destination", away, "--policy-only")
        run("resume", "--manifest", private_record(first, "grow-farm.plan"),
            "--destination", away, "--policy-only")
        unchanged = [snapshot(p) for p in (first, retired, away)]
        unrelated = root / "unrelated control"
        unrelated.mkdir()
        refused = run("pause", first, "--destination", unrelated, "--policy-only", code=2)
        assert "does not belong" in refused.stderr and not list(unrelated.iterdir())
        assert [snapshot(p) for p in (first, retired, away)] == unchanged
    finally:
        away.rename(second)
    run("pause", first, "--destination", second, "--policy-only")
    first.rename(away)
    second.rename(first)
    report = json.loads(run("status", first, "--inspect", "--json", code=2).stdout)
    paused, = [drive for drive in report["destinations"] if drive["available"] and drive["membership"] == "member"]
    assert paused["control"] == "paused" and "distinct paths" in paused["next_action"]
    assert "--destination" not in paused["next_action"]
    refused = run("resume", first, "--destination", first, "--policy-only", code=2)
    assert "distinct paths" in refused.stderr

    check_wait_dashboard(command("fill", first, "--directory-only", *runtime, "--tui"), disconnect=first)
    # No discovery root or second CLI selector. The running coordinator
    # still knows where to look for the displaced drive.
    log = root / "staggered return.log"
    with log.open("w", encoding="utf-8") as errors:
        process = subprocess.Popen(command("fill", first, "--directory-only", *runtime), stderr=errors,
                                   stdout=subprocess.DEVNULL, env=dict(os.environ, XCHPLOT2_GROW_FAILPOINT="initialized"))
        def wait_for(message):
            deadline = time.monotonic() + 30
            while message not in log.read_text(encoding="utf-8"):
                assert process.poll() is None and time.monotonic() < deadline, log.read_text(encoding="utf-8")
                time.sleep(0.05)

        try:
            wait_for("waiting for saved drives")
            if os.name != "nt":
                # A historical copy cannot replace the last active member.
                offline = first.rename(root / "swap offline")
                wait_for("waiting for a saved drive to return")
                offline.rename(first)
            away.rename(second)
            assert process.wait(timeout=30) == 86, log.read_text(encoding="utf-8")
        finally:
            if process.poll() is None:
                process.terminate()
                process.wait(timeout=30)
    run("resume", first, "--destination", first, "--policy-only")
    run("fill", first, "-r", *runtime)
    assert snapshot(retired) == before
    for drive in (first, second):
        plot, = drive.glob("*.gplot")
        verify(plot)


def check_farm_returning_drives(run, command, verify, root):
    check_unavailable_partial(run, verify, root)
    check_paused_destination(run, verify, root)
    # Independent offline grants require a policy without shared scratch.
    runtime = ["--compute", "off", "-d", "cpu", "-M", "512M", "-j", 2,
               "--construction", "incremental", "--batch-members", 1,
               "--window-bytes", "64K", "--checkpoint-bytes", "64K", "--destination-temp", "off"]

    check_farm_remounts(run, verify, root, runtime)
    check_farm_remount_previews(run, verify, root, runtime)
    check_farm_staggered_return(run, command, verify, root, runtime)
    members = [root / "excluded resume a", root / "excluded resume b"]
    for member in members:
        member.mkdir()
    run("fill", "--directory-only", *members, "-f", FARMER, "--pool-ph", POOL, "--seed", SEED, "-k", 18,
        "--group-members", 1, "--max-groups", 1, "--max-total-members", 1,
        "--capacity-bytes", "64M", "--headroom-bytes", 0, *runtime, point="initialized", code=86)
    original = [snapshot(member) for member in members]
    for operation in ("plan", "fill"):
        refused = run(operation, *members, "--exclude-destination", members[1], *runtime, "--json", code=2)
        assert "excluded destination belongs to the saved farming job" in refused.stderr
        assert [snapshot(member) for member in members] == original
    run("fill", members[0], *runtime)
    separate = root / "independent ordinal zero"
    separate.mkdir()
    run("fill", "--directory-only", separate, "-f", FARMER, "--pool-ph", POOL, "--seed", "bb" * 32, "-k", 18,
        "--group-members", 1, "--max-groups", 1, "--max-total-members", 1,
        "--capacity-bytes", "64M", "--headroom-bytes", 0, *runtime)
    names = set()
    for destination in [*members, separate]:
        plot, = destination.glob("*.gplot")
        group, _, strength, count, collection, _ = header(plot)
        assert count == 1 and re.fullmatch(
            rf"gplot-{group}-s{strength:02d}-m{collection:03d}-x{count:05d}-\d{{4}}-\d{{2}}-\d{{2}}-\d{{2}}-\d{{2}}\.gplot", plot.name)
        names.add(plot.name)
    assert len(names) == 3
    plot, = separate.glob("*.gplot")
    # Even an empty or malformed scratch holder must reach the checkpoint
    # inspection. It cannot be ruled out by the public header scan.
    for suffix in (".external", ".external.retired-invalid"):
        holder = plot.with_name(plot.name + suffix)
        holder.mkdir()
        before = snapshot(separate)
        try:
            inspected = json.loads(run("status", separate, "--inspect", "--json", code=2).stdout)
            assert not inspected["inspection_complete"]
            run("plan", separate, *runtime, code=2)
            assert snapshot(separate) == before
        finally:
            holder.rmdir()
    nested = separate / "reader subdirectory"
    nested.mkdir()
    unrelated = nested / "independent.gplot"
    shutil.copyfile(next(members[0].glob("*.gplot")), unrelated)
    archive = nested / "family.external"
    archive.mkdir()
    (archive / "checkpoint").write_bytes(b"an unrelated checkpoint")
    for renamed in (nested / "reader label", archive / "family archive", separate / f"grow-group-{2:020d}-{'0' * 64}.gplot"):
        plot.rename(renamed)
        try:
            report = json.loads(run("status", separate, "--inspect", "--json").stdout)
            lane, = report["destinations"]
            assert report["inspection_complete"] and lane["completed_files"] == lane["completed_members"] == 1
            assert lane["missing_files"] == 0
            assert run("fill", separate, *runtime, "--quiet").stdout.splitlines() == [str(renamed)]
            duplicate = separate / "second copy"
            shutil.copyfile(renamed, duplicate)
            try:
                blocked = json.loads(run("status", separate, "--inspect", "--json", code=2).stdout)["destinations"][0]
                assert "multiple public groups" in blocked["reason"]
                assert str(duplicate) in blocked["reason"] and str(renamed) in blocked["reason"]
                assert "multiple public groups" in run("fill", separate, *runtime, "--quiet", code=2).stderr
            finally:
                duplicate.unlink()
            verify(renamed)
        finally:
            renamed.rename(plot)
    ordinary = root / "saved ordinary publication"
    ordinary_child = ordinary / "saved elsewhere"
    ordinary_child.mkdir(parents=True)
    manifest = root / "saved ordinary job.tsv"
    cpu = ["--compute", "off", "--devices", "cpu", "-M", "512M", "--quiet"]
    output = Path(run("plot", "-k", 18, "-f", FARMER, "--pool-ph", POOL, "--seed", SEED,
                      "-o", ordinary, "--manifest", manifest, *cpu).stdout.strip())
    explicit = root / "handwritten ordinary output.tsv"
    explicit.write_text("".join(line for line in manifest.read_text(encoding="utf-8").splitlines(keepends=True)
                                if line.strip() and not line.lstrip().startswith("#")), encoding="utf-8")
    expected, ordinary_expected = digest(plot), digest(output)
    for label in ("plot.partial.ABC123", ".partial.aB12X9", "grow-farm.notes", ".xchplot2-stage-seaside.building"):
        renamed = plot.rename(nested / label)
        relocated = output.rename(ordinary_child / label)
        try:
            status = json.loads(run("status", separate, "--inspect", "--json", code=2).stdout)
            reason = status["destinations"][0]["reason"]
            assert not status["inspection_complete"] and str(renamed) in reason and "unused .gplot name" in reason
            assert str(renamed) in run("fill", separate, *runtime, "--quiet", code=2).stderr
            for job in (manifest, explicit):
                refusal = run("batch", job, "--resume", *cpu, code=2)
                assert str(relocated) in refusal.stderr and "resume its original job" in refusal.stderr
            assert not plot.exists() and not output.exists() and digest(renamed) == expected and digest(relocated) == ordinary_expected
        finally:
            renamed.rename(plot)
            relocated.rename(output)
    relocated = output.rename(ordinary_child / "my completed group")
    original_stamp = relocated.stat().st_mtime_ns
    run("batch", explicit, "--resume", *cpu)
    assert not output.exists() and relocated.stat().st_mtime_ns == original_stamp and digest(relocated) == ordinary_expected
    old_contents = b"unrelated contents at the original locator\n"
    output.write_bytes(old_contents)
    occupied = output.stat()
    run("batch", explicit, "--resume", *cpu)
    duplicate = ordinary_child / "second completed copy"
    shutil.copyfile(relocated, duplicate)
    refused = run("batch", explicit, "--resume", *cpu, code=2)
    assert "multiple public groups" in refused.stderr and str(duplicate) in refused.stderr and str(relocated) in refused.stderr
    assert output.read_bytes() == old_contents and (output.stat().st_ino, output.stat().st_mtime_ns) == (occupied.st_ino, occupied.st_mtime_ns)
    assert digest(duplicate) == digest(relocated) == ordinary_expected and relocated.stat().st_mtime_ns == original_stamp
    duplicate.unlink()
    output.unlink()
    # A fresh handwritten job still writes the exact pathname it requests.
    run("batch", explicit, *cpu)
    assert digest(output) == digest(relocated) == ordinary_expected
    orphan = nested / "plot.partial.ABC123"
    for source in (unrelated, plot):
        shutil.copyfile(source, orphan)
        try:
            status = json.loads(run("status", separate, "--inspect", "--json").stdout)
            assert status["inspection_complete"] and status["destinations"][0]["completed_files"] == 1
            assert run("fill", separate, *runtime, "--quiet").stdout.splitlines() == [str(plot)]
            assert digest(orphan) == digest(source)
        finally:
            orphan.unlink()
    # A sealed older sibling checkpoint and a user rename can have identical
    # bytes. Preserve the ambiguous file and let its owner resolve the name.
    for ambiguous in (nested / "family.partial", nested / "archive.gplot.partial", nested / "archive.plot2.partial"):
        plot.rename(ambiguous)
        try:
            before = snapshot(nested)
            report = json.loads(run("status", separate, "--inspect", "--json", code=2).stdout)
            lane, = report["destinations"]
            assert "unused .gplot name" in lane["reason"] and str(ambiguous) in lane["reason"]
            refused = run("fill", separate, *runtime, "--quiet", code=2)
            assert "resume the original writer" in refused.stderr and str(ambiguous) in refused.stderr
            assert snapshot(nested) == before and not plot.exists() and not ambiguous.with_suffix("").exists()
        finally:
            ambiguous.rename(plot)
    sibling = plot.with_name(plot.name + ".partial")
    original = digest(plot)
    try:
        sibling.write_bytes(b"unrelated notes")
        report = json.loads(run("status", separate, "--inspect", "--json").stdout)
        lane, = report["destinations"]
        assert report["inspection_complete"] and lane["completed_files"] == lane["completed_members"] == 1
        assert run("fill", separate, *runtime, "--quiet").stdout.splitlines() == [str(plot)]
        assert sibling.read_bytes() == b"unrelated notes" and digest(plot) == original
        sibling.write_bytes(b"Po")
        run("status", separate, "--inspect", "--json", code=2)
        run("fill", separate, *runtime, "--quiet", code=2)
        assert sibling.read_bytes() == b"Po" and digest(plot) == original
    finally:
        sibling.unlink()
    if os.name == "posix" and os.geteuid() != 0:
        hidden = nested / "plot under temporarily unreadable directory"
        plot.rename(hidden)
        nested.chmod(0)
        try:
            report = json.loads(run("status", separate, "--inspect", "--json", code=2).stdout)
            lane, = report["destinations"]
            assert not report["inspection_complete"] and lane["status"] == "inspection-incomplete"
            assert str(nested) in lane["next_action"] and not plot.exists()
            refused = run("fill", separate, *runtime, "--quiet", code=2)
            assert str(nested) in refused.stderr and not plot.exists()
        finally:
            nested.chmod(0o700)
            hidden.rename(plot)
    moved, = members[1].glob("*.gplot")
    elsewhere = members[0] / "from the second destination"
    moved.rename(elsewhere)
    try:
        report = json.loads(run("status", members[0], "--inspect", "--json").stdout)
        owner = next(row for row in report["destinations"] if Path(row["directory"]) == members[1])
        assert owner["status"] == "misplaced-outputs" and owner["completed_members"] == 1
        assert owner["missing_files"] == 0 and str(elsewhere) in owner["reason"] and str(members[1]) in owner["next_action"]
        resumed = run("fill", members[0], *runtime, "--quiet")
        assert str(elsewhere) in resumed.stderr and not moved.exists()
        verify(elsewhere)
    finally:
        elsewhere.rename(moved)

    external, scratch = (root / name for name in ("excluded scratch owner", "excluded scratch"))
    external.mkdir()
    scratch.mkdir()
    run("fill", "--directory-only", external, "-f", FARMER, "--pool-ph", POOL, "--seed", SEED, "-k", 18,
        "--group-members", 3, "--max-groups", 1, "--max-total-members", 3, *runtime, "--construction", "external",
        "--capacity-bytes", "64M", "--headroom-bytes", 0, "--temp-dir", scratch, "--temp-capacity-bytes", "64M",
        point="external-run-after-checkpoint", code=86)
    original = [snapshot(external), snapshot(scratch)]
    assert list(scratch.rglob("run-*"))
    for operation in ("plan", "fill"):
        refused = run(operation, external, "--exclude-destination", scratch, "--json", code=2)
        assert "excluded destination owns scratch" in refused.stderr
        assert [snapshot(external), snapshot(scratch)] == original

    # A copied external checkpoint does not authorize removal or regeneration
    # of a sealed group stored alongside it by the operator.
    checkpoint, = external.rglob("checkpoint")
    marker = archive / "checkpoint"
    previous = marker.read_bytes()
    stored = archive / "finished group"
    shutil.copyfile(checkpoint, marker)
    plot.rename(stored)
    try:
        before = snapshot(archive)
        report = json.loads(run("status", separate, "--inspect", "--json", code=2).stdout)
        lane, = report["destinations"]
        assert "inside an external checkpoint" in lane["reason"] and str(stored) in lane["reason"]
        refused = run("fill", separate, *runtime, "--quiet", code=2)
        assert "return it to a public path" in refused.stderr and snapshot(archive) == before and not plot.exists()
    finally:
        stored.rename(plot)
        marker.write_bytes(previous)

    def wait_for(test, process, log):
        deadline = time.monotonic() + 90
        while time.monotonic() < deadline:
            if test():
                return
            assert process.poll() is None, log.read_text(encoding="utf-8")
            time.sleep(0.05)
        raise AssertionError(("returning-drive deadline", log.read_text(encoding="utf-8")))

    for dynamic in ((False,) if os.name == "nt" else (False, True)):
        directory = root / ("drive lost during fill" if dynamic else "drive missing at start")
        directory.mkdir()
        first, second, offline = (directory / name for name in ("a", "b", "a-offline"))
        first.mkdir()
        second.mkdir()
        logs = ["--harvester-log", first, directory / "first reader.log",
                "--harvester-log", second, directory / "second reader.log"]
        placeholder = dynamic or os.name == "nt"
        foreign = first / "grow-farm.plan"
        foreign_plan = private_record(separate, "grow-farm.plan").read_bytes()
        create = ["fill", "--directory-only", first, second, "-f", FARMER, "--pool-ph", POOL, "--seed", SEED,
                  "-k", 18, "--group-members", 4, "--max-groups", 2, "--max-total-members", 8,
                  "--farming-max-eligible-groups", 8, "--capacity-bytes", "64M", "--leave-free", 0, *runtime, *logs]
        if dynamic:
            # Keep the first committed member visible long enough to disconnect
            # the drive mid-group, even on a fast CPU and a RAM filesystem.
            create.extend(["--pace", "4/s"])
        else:
            run(*create, point="initialized", code=86)
            first.rename(offline)
            if placeholder:
                first.mkdir()
                foreign.write_bytes(foreign_plan)
            create = ["fill", second, *runtime, *logs]
        log = directory / "coordinator.log"
        reported = directory / "coordinator-paths.log"
        with log.open("w", encoding="utf-8") as errors, reported.open("w", encoding="utf-8") as output:
            process = subprocess.Popen(command(*create, "--quiet"), stdout=output, stderr=errors)
            stopped = False
            try:
                if dynamic:
                    def active_started():
                        try:
                            if not any(header(path)[3] > 0 for path in first.glob("*.gplot.partial")):
                                return False
                            observed = json.loads(run("status", second, "--json", code=(0, 2)).stdout)
                            return len(observed["destinations"]) == 2 and all(
                                item["owner"]["status"] == "live" and item["owner"]["local_process_proven"]
                                for item in observed["destinations"])
                        except (OSError, AssertionError, ValueError, struct.error):
                            return False
                    wait_for(active_started, process, log)
                    process.send_signal(signal.SIGSTOP)
                    stopped = True
                    stopped_pid, stopped_status = os.waitpid(process.pid, os.WUNTRACED)
                    assert stopped_pid == process.pid and os.WIFSTOPPED(stopped_status)
                    first.rename(offline)
                    first.mkdir()
                    foreign.write_bytes(foreign_plan)
                    process.send_signal(signal.SIGCONT)
                    stopped = False
                old_plan = private_record(offline, "grow-farm.plan").read_bytes()

                def finished_available():
                    status = json.loads(run("status", second, "--json", code=(0, 2)).stdout)
                    available = next(item for item in status["destinations"] if item["directory"] == str(second))
                    return available["completed_members"] == 8

                wait_for(finished_available, process, log)
                assert process.poll() is None, log.read_text(encoding="utf-8")
                assert private_record(offline, "grow-farm.plan").read_bytes() == old_plan
                assert private_record(second, "grow-farm.plan").read_bytes() == old_plan, "offline progress rewrote the global policy"
                if placeholder:
                    assert list(first.iterdir()) == [foreign] and foreign.read_bytes() == foreign_plan
                else:
                    assert not first.exists(), "missing mountpoint was recreated"
                assert [header(path)[3] for path in sorted(second.glob("*.gplot"))] == [4, 4]
                if placeholder:
                    foreign.unlink()
                    first.rmdir()
                offline.rename(first)
                assert process.wait(timeout=180) == 0, log.read_text(encoding="utf-8")
            finally:
                if stopped and process.poll() is None:
                    process.send_signal(signal.SIGCONT)
                if process.poll() is None:
                    process.terminate()
                    process.wait(timeout=30)
        status = json.loads(run("status", second, "--inspect", "--max-host-ram", "64M", "--json").stdout)
        assert status["inspection_complete"] and [item["completed_members"] for item in status["destinations"]] == [8, 8]
        assert private_record(first, "grow-farm.plan").read_bytes() == private_record(second, "grow-farm.plan").read_bytes()
        paths = sorted([*first.glob("*.gplot"), *second.glob("*.gplot")])
        returned = [Path(line) for line in reported.read_text(encoding="utf-8").splitlines()]
        assert sorted(returned) == paths, (returned, paths)
        for path in paths:
            verify(path)
    print("PASS missing and returning destinations preserve policy, healthy progress, identity and full proofs", flush=True)


def check_empty_capacity_probe(run, root, keys, construction):
    # A user file and an empty target left by an older writer can have the
    # same name. Neither can establish an assignment on its own.
    probe_dirs = [root / "probe capacity a", root / "probe capacity b"]
    probe_scratch = root / "probe scratch"
    for directory in [*probe_dirs, probe_scratch]:
        directory.mkdir()
    probe_options = ["-k", 18, *construction, "--construction", "external", "--compute", "off",
                     "--batch-members", 1, "--group-members", 3, "--max-groups", 3,
                     "--max-total-members", 9, "--capacity-bytes", 7000000, "--temp-dir", probe_scratch,
                     "--temp-capacity-bytes", "64M", "-M", "2G", "--json"]
    run("fill", "--directory-only", *probe_dirs, *probe_options, *keys, "--seed", SEED)
    before = json.loads(run("status", probe_dirs[0], "--inspect", "--json").stdout)["destinations"]
    closed = before[0]
    assert closed["reason"] == "capacity" and closed["completed_files"] < closed["allocation_grant_files"]
    assert closed["diagnosis"]["status"] == "complete" and closed["diagnosis"]["condition"] == "Capacity reached."
    prefix = f"grow-group-{closed['completed_files']:020d}"
    placeholders = list(probe_dirs[0].glob(prefix + "*.gplot.partial"))
    assert len(placeholders) <= 1
    placeholder = placeholders[0] if placeholders else probe_dirs[0] / (prefix + ".gplot.partial")
    if not placeholders:
        placeholder.touch()
    stamp = placeholder.stat()
    assert stamp.st_size == 0
    run("plan", "--resume", probe_dirs[0], "--json")
    resumed = json.loads(run("fill", "--resume", *probe_dirs, *probe_options).stdout.splitlines()[-1])
    after = json.loads(run("status", probe_dirs[0], "--inspect", "--json").stdout)["destinations"]
    assert resumed["generated_members"] == 0
    assert [(item["completed_files"], item["completed_members"], item["pending_files"]) for item in after] == [
        (item["completed_files"], item["completed_members"], 0) for item in before]
    assert placeholder.stat().st_ino == stamp.st_ino and placeholder.stat().st_size == 0
    run("plan", probe_dirs[0], "--capacity-bytes", "16M", "--json")
    unexpected = probe_dirs[0] / f"grow-group-{closed['allocation_grant_files']:020d}.gplot.partial"
    unexpected.touch(exist_ok=False)
    run("plan", "--resume", probe_dirs[0], "--json")
    assert unexpected.stat().st_size == 0
    placeholder.write_bytes(b"occupied")
    run("plan", "--resume", probe_dirs[0], "--json")
    assert placeholder.read_bytes() == b"occupied"
    placeholder.write_bytes(b"")
    unexpected.write_bytes(b"occupied")
    run("retire", probe_dirs[0], "--destination", probe_dirs[0], "--quiet")
    status = json.loads(run("status", probe_dirs[0], "--inspect", "--json").stdout)
    assert status["inspection_complete"]
    retired = status["destinations"][0]
    assert retired["detached_reclaimed"] and retired["completed_members"] == closed["completed_members"]
    assert placeholder.stat().st_ino == stamp.st_ino and not placeholder.stat().st_size
    assert unexpected.read_bytes() == b"occupied"
    print("PASS capacity-stop recovery and retirement preserve unclaimed files", flush=True)


def check_repair_forecasts(run, root):
    directory = root / "repair forecasts"
    directory.mkdir()
    fill = ["fill", "--directory-only", directory, "--compute", "off", "-d", "cpu", "-j", 1, "-M", "512M",
            "--window-bytes", "64K", "--checkpoint-bytes", "64K", "--destination-temp", "off"]
    # The group limit is tighter than the member limit. Space for more
    # members must never make an audited survivor look like future work.
    run(*fill, "-f", FARMER, "--pool-ph", POOL, "-S", SEED, "-k", 18, "--group-members", 1,
        "--max-groups", 3, "--max-total-members", 8, "--capacity-bytes", "48M", "--leave-free", 0,
        point="farm-group-sealed", code=86)
    # Observe publication order. Filenames do not encode group ordinals.
    first, = directory.glob("*.gplot")
    start = digest(first)
    run(*fill, point="farm-group-sealed", code=86)
    prefix = {digest(path) for path in directory.glob("*.gplot")}
    assert len(prefix) == 2 and start in prefix
    run(*fill)
    original = {digest(path) for path in directory.glob("*.gplot")}
    last, = original - prefix
    for args, missing in (([], [start]), (["--repair-only"], [start, last])):
        current = {digest(path): path for path in directory.glob("*.gplot")}
        for identity in missing:
            current[identity].unlink()
        result = run(*fill, *args, "--phase-timing", "on", "--json")
        plan, totals = map(json.loads, result.stdout.splitlines())
        assert plan["completion_forecast"]["remaining_members"] == len(missing), plan
        assert totals["new_durable_members"] == len(missing), totals
        forecasts = re.findall(r"forecast_remaining_members=(\d+) forecast_rollover_members=(\d+)", result.stderr)
        assert forecasts == [(str(n), str(n - 1)) for n in range(len(missing), 0, -1)], result.stderr
        assert {digest(path) for path in directory.glob("*.gplot")} == original


def check_repair_only(run, verify, root):
    check_repair_forecasts(run, root)
    directory = root / "repair without growing"
    directory.mkdir()
    runtime = ["--compute", "off", "--backend", "cpu", "--workers", 1, "-M", "512M",
               "--construction", "incremental", "--window-bytes", "64K", "--checkpoint-bytes", "64K",
               "--destination-temp", "off"]
    fill = ["fill", "--directory-only", directory, *runtime]
    run(*fill, "--repair-only", code=2)
    assert not list(directory.iterdir())

    # Simulate a stopped fill that still has room for three new groups.
    run(*fill, "-f", FARMER, "--pool-ph", POOL, "-S", SEED, "-k", 18, "--group-members", 1,
        "--max-groups", 4, "--max-total-members", 4, "--capacity-bytes", "64M", "--leave-free", 0,
        point="farm-group-sealed", code=86)
    original, = directory.glob("*.gplot")
    expected = digest(original)
    original.unlink()
    before = snapshot(directory)
    for incompatible in ("--replot", "--no-resume", "--update"):
        assert "--repair-only" in run(*fill, "--repair-only", incompatible, code=2).stderr
    settings = root / "repair settings.toml"
    export = root / "ordinary.plan"
    settings.write_text('[plan]\nsave-plan = "ordinary.plan"\nreplot=true\ndiscover-farm=true\n', encoding="utf-8")
    preview = json.loads(run("plan", directory, *runtime, "--repair-only", "--json", "--config", settings, cwd=root).stdout)
    assert preview["repair_only"] and preview["destinations"][0]["missing_members"] == 1, preview
    assert "--repair-only" in run("plan", directory, *runtime, "--repair-only", "--save-plan", export, code=2).stderr
    assert not export.exists()
    assert snapshot(directory) == before

    run(*fill, "--repair-only", point="publication-ready", code=86)
    # A pending replacement already occupies its sealed ordinal. It no longer
    # looks missing, but continuing a normal fill would also start new groups.
    status = json.loads(run("status", directory, "--inspect", "--json").stdout)
    lane, = status["destinations"]
    assert lane["pending_files"] == 1 and lane["missing_files"] == 0, lane
    action = lane["next_action"]
    assert "--repair-only" in action and str(directory) in action and status["diagnosis"]["next_safe_action"] == action
    for options in ([], ["--repair-only"]):
        preview = json.loads(run("plan", directory, *runtime, *options, "--json").stdout)
        assert preview["destinations"][0]["next_action"] == action, preview
    report = run(*fill, "--repair-only").stderr
    assert "finish the interrupted group" in report and "Repair complete" in report, report
    rebuilt, = directory.glob("*.gplot")
    assert digest(rebuilt) == expected
    verify(rebuilt)
    written = rebuilt.stat().st_mtime_ns
    # Nothing needs generation, even though there is capacity to grow.
    idle = json.loads(run("plan", directory, *runtime, "--repair-only", "-M", "16M", "--json").stdout)
    assert idle["feasible"] and idle["completion_forecast"]["remaining_members"] == 0
    assert idle["existing_job"] and idle["job_id"] == status["job_id"]
    run(*fill, "--repair-only", "-M", "16M", "--if-scope", idle["fill_scope"])
    assert list(directory.glob("*.gplot")) == [rebuilt] and rebuilt.stat().st_mtime_ns == written

    # Identification comes from the sealed membership and memo even
    # when a farmer has renamed the file and lost most of its payload.
    nested = directory / "relocated files"
    nested.mkdir()
    suspect = nested / "renamed by farmer.gplot"
    rebuilt.rename(suspect)
    with suspect.open("r+b") as stream:
        stream.truncate(1024)
    damaged = digest(suspect)
    status = json.loads(run("status", directory, "--inspect", "--json", code=2).stdout)
    action = status["destinations"][0]["next_action"]
    assert str(suspect) in action and "--repair-damaged" in action and "--repair-only" in action, action
    if os.name != "nt":
        assert f"'{directory}' '--repair-damaged' '{suspect}'" in action, action
    outside = root / "same group on a different drive.gplot"
    shutil.copyfile(suspect, outside)
    for scope in ([], ["--destination", directory]):
        run("pause", directory, *scope, "--policy-only", "--quiet")
        for command in ("plan", "fill"):
            blocked = run(command, directory, *runtime, "--repair-damaged", suspect, code=2)
            assert "--policy-only" in blocked.stderr and "--repair-damaged" in blocked.stderr, blocked
            assert ("--destination" in blocked.stderr) == bool(scope), blocked
            assert digest(suspect) == damaged and not list((directory / ".xchplot2").glob("preserved-*.backup"))
        run("resume", directory, *scope, "--policy-only", "--quiet")
    before = snapshot(directory)
    plan = ["plan", directory, *runtime, "--repair-damaged"]
    assert "matched" in run(*plan, outside, code=2).stderr
    assert "one" in run(*plan, suspect, "--repair-damaged", outside, code=2).stderr
    preview = json.loads(run(*plan, suspect, "--json", "--config", settings, cwd=root).stdout)
    assert not export.exists()
    assert preview["repair_only"] and Path(preview["repair_damaged"]).samefile(suspect), preview
    action = preview["destinations"][0]["next_action"]
    assert "--repair-damaged" in action and str(suspect) in action, action
    backup = Path(preview["repair_backup"])
    assert backup.parent.samefile(directory / ".xchplot2") and not backup.exists()
    assert snapshot(directory) == before
    if sys.platform.startswith("linux"):
        import resource
        old = resource.getrlimit(resource.RLIMIT_FSIZE)
        try:
            resource.setrlimit(resource.RLIMIT_FSIZE, (512 * 1024, old[1]))
            limited = run(*plan, suspect, code=2)
            assert "preserve the original" in limited.stderr, limited
        finally:
            resource.setrlimit(resource.RLIMIT_FSIZE, old)
        assert snapshot(directory) == before
    backup.write_bytes(b"keep this backup")
    assert "previous backup" in run(*fill, "--repair-damaged", suspect, code=2).stderr
    assert digest(suspect) == damaged and backup.read_bytes() == b"keep this backup"
    backup.unlink()
    refused = run(*fill, "--repair-damaged", suspect, "-M", "16M", code=2)
    assert "--max-host-ram" in refused.stderr and digest(suspect) == damaged and not backup.exists()
    # The same bytes at the same path can belong to a replacement file.
    outside.replace(suspect)
    refused = run(*fill, "--repair-damaged", suspect, "--if-scope", preview["fill_scope"], code=2)
    assert "changed after preview" in refused.stderr and digest(suspect) == damaged and not backup.exists()
    current = json.loads(run(*fill, "--repair-damaged", suspect, "--plan-only", "--json").stdout)
    run(*fill, "--repair-damaged", suspect, "--if-scope", current["fill_scope"], point="farm-damaged-preserved", code=86)
    assert digest(backup) == damaged and not suspect.exists()
    assert "--repair-only" in run(*fill, "--repair-damaged", suspect, code=2).stderr
    assert "Repair complete" in run(*fill, "--repair-only").stderr
    restored, = directory.glob("*.gplot")
    assert digest(restored) == expected and digest(backup) == damaged
    verify(restored)
    for _ in range(2):
        run(*fill, point="farm-group-sealed", code=86)
    assert len(list(directory.glob("*.gplot"))) == 3
    assert digest(backup) == damaged

    # Repair an earlier gap as well, leaving the healthy group intact.
    other, healthy = (p for p in directory.glob("*.gplot") if p != restored)
    intact = digest(healthy), healthy.stat().st_mtime_ns
    expected_other = digest(other)
    restored.unlink()
    # Two healthy groups follow the gap. Only its replacement and one new
    # member can fit, regardless of the amount of free space on the drive.
    forecast = json.loads(run("plan", directory, *runtime, "--json").stdout)["completion_forecast"]
    assert forecast["committed_remaining_members"] == 1, forecast
    assert forecast["remaining_members"] == forecast["remaining_member_limit"] == 2, forecast
    assert forecast["remaining_members_at_observed_sizes"] == [2, 2], forecast
    with other.open("r+b") as stream:
        stream.truncate(2048)
    damaged_other = digest(other)
    report = run(*fill, "--repair-damaged", other).stderr
    assert "Original preserved at" in report and "Repair complete" in report, report
    replacements = [p for p in directory.glob("*.gplot") if p != healthy]
    assert len(replacements) == 2 and {digest(p) for p in replacements} == {expected_other, expected}
    assert (digest(healthy), healthy.stat().st_mtime_ns) == intact
    assert {digest(p) for p in backup.parent.glob("preserved-*.backup")} == {damaged, damaged_other}
    for replacement in replacements:
        verify(replacement)

    # A new, unsealed group uses the same workspace a repair would need.
    # Follow the suggested resume and check that it also revisits the gap.
    run(*fill, "--resume", point="initialized", code=86)
    healthy.unlink()
    status = json.loads(run("status", directory, "--inspect", "--json").stdout)
    lane, = status["destinations"]
    assert lane["pending_files"] == lane["missing_files"] == 1, lane
    action = lane["next_action"]
    assert "--resume" in action and str(directory) in action and "--repair-only" not in action, action
    preview = json.loads(run("plan", directory, *runtime, "--json").stdout)
    assert preview["destinations"][0]["next_action"] == action, preview
    before = snapshot(directory, observations=False)
    assert action in run(*fill, "--repair-only", code=2).stderr
    assert snapshot(directory, observations=False) == before
    report = run(*fill, "--resume").stderr
    assert "finish the interrupted group before rebuilding" in report, report
    plots = list(directory.glob("*.gplot"))
    assert len(plots) == 4
    recovered, = (plot for plot in plots if digest(plot) == intact[0])
    verify(recovered)

    # Removing an earlier drive from the active writers must not change
    # which drive owns the file selected for repair.
    pair = [root / name for name in ("first repair drive", "second repair drive")]
    for drive in pair:
        drive.mkdir()
    run("fill", "--directory-only", *pair, *runtime, "-f", FARMER, "--pool-ph", POOL, "-S", SEED, "-k", 18, "--group-members", 1,
        "--max-groups", 1, "--max-total-members", 1, "--capacity-bytes", "64M", "--leave-free", 0)
    first, second = pair
    plot, = second.glob("*.gplot")
    expected = digest(plot)
    with plot.open("r+b") as stream:
        stream.truncate(2048)
    damaged = digest(plot)
    offline = root / "first drive disconnected"
    first.rename(offline)
    before = snapshot(offline)
    try:
        for selector in (["--repair-only"], ["--repair-damaged", plot]):
            blocked = run("fill", second, *runtime, *selector, code=2)
            assert selector[0] in blocked.stderr and "--allow-missing" in blocked.stderr, blocked
            if len(selector) > 1:
                assert str(plot) in blocked.stderr, blocked
            assert digest(plot) == damaged
        result = run("fill", second, *runtime, "--repair-damaged", plot, "--resume", "--allow-missing", code=4)
        assert "Repair incomplete" in result.stderr, result
        assert snapshot(offline) == before and not first.exists()
        backup, = (second / ".xchplot2").glob("preserved-*.backup")
        assert digest(backup) == damaged
        rebuilt, = second.glob("*.gplot")
        assert digest(rebuilt) == expected
        verify(rebuilt)
        # An offline member may still need repairs, even if every group
        # we can inspect is present. Do not forecast a completed fill.
        preview = json.loads(run("plan", second, *runtime, "--repair-only", "--json", code=2).stdout)
        resumed = run("fill", second, *runtime, "--repair-only", "--resume", "--allow-missing", "--json", code=4)
        totals = [json.loads(row) for row in resumed.stdout.splitlines() if row.startswith("{")][-1]
        assert totals["stop_reason"] == "pending-replicas"
        for report in (preview, totals):
            forecast = report["completion_forecast"]
            assert forecast["waiting"] and forecast["seconds"] is None and forecast["source"] != "complete", forecast
    finally:
        offline.rename(first)
    assert "Repair complete" in run("fill", first, *runtime, "--repair-only").stderr


def check_repair_grants(run, verify, root):
    runtime = ["--compute", "off", "--devices", "cpu", "-j", 1, "-M", "512M",
               "--construction", "incremental", "--batch-members", 1, "--destination-temp", "off",
               "--window-bytes", "64K", "--checkpoint-bytes", "64K"]
    # A partially built new group cannot spend an earlier group's space.
    directory = root / "repair before growth"
    directory.mkdir()
    options = [directory, *runtime, "-k", 18, "--group-members", 2,
               "--max-total-members", 4, "--max-groups", 2, "--leave-free", 0]
    forecast = json.loads(run("plan", *options, "--capacity-bytes", "16M", "--json").stdout)
    capacity = forecast["manifest_reserved_bytes"] + 2 * forecast["destinations"][0]["group_bytes"] + 1000
    run("fill", "--directory-only", *options, "--capacity-bytes", capacity, "-f", FARMER, "--pool-ph", POOL, "-S", "bb" * 32,
        point="initialized:3", code=86)
    first, = directory.glob("*.gplot")
    expected = digest(first)
    first.rename(root / "first seal")
    run("fill", directory, *runtime, "--resume")
    groups = {header(p)[3]: p for p in directory.glob("*.gplot")}
    assert sorted(groups) == [1, 2] and digest(groups[2]) == expected
    verify(groups[1])

    # The same width can end up just above or below its estimate. Exercise
    # both cases with a grant one byte below the eight-member forecast.
    for seed, count in (("be" * 32, 8), (SEED, 7)):
        directory = root / f"tight repair {count}"
        directory.mkdir()
        options = [directory, *runtime, "-k", 18, "--strength", 4, "--group-members", 8,
                   "--max-total-members", 8, "--max-groups", 1, "--leave-free", 0]
        forecast = json.loads(run("plan", *options, "--capacity-bytes", "16M", "--json").stdout)
        metadata = forecast["manifest_reserved_bytes"]
        capacity = metadata + forecast["destinations"][0]["group_bytes"] - 1
        review = root / f"tight {count}.plan"
        run("plan", *options, "--capacity-bytes", capacity, "--save-plan", review)
        run("fill", "--from-plan", review, *runtime, "-f", FARMER, "--pool-ph", POOL, "--seed", seed)
        original, = directory.glob("*.gplot")
        assert header(original)[3] == count
        expected = digest(original)
        size = original.stat().st_size
        if count == 7 and sys.platform.startswith("linux"):
            # A budget that holds an existing plot still needs space for
            # the checkpoint if the plot disappears after review.
            final_only = metadata + max(size, original.stat().st_blocks * 512)
            exact = root / "final only.plan"
            run("plan", directory, *runtime, "--capacity-bytes", final_only, "--save-plan", exact)
        original.rename(root / f"preserved {count}")
        if count == 7:
            plan = private_record(directory, "grow-farm.plan")
            before = plan.read_bytes()
            if sys.platform.startswith("linux"):
                import resource
                replay = run("fill", "--from-plan", exact, *runtime, code=2)
                assert "rebuild missing groups" in replay.stderr and plan.read_bytes() == before, replay
                refused = run("plan", directory, *runtime, "--capacity-bytes", final_only, code=2)
                assert "rebuild missing groups" in refused.stderr, refused
                old = resource.getrlimit(resource.RLIMIT_FSIZE)
                try:
                    for limit in (size // 2, final_only - metadata):
                        resource.setrlimit(resource.RLIMIT_FSIZE, (limit, old[1]))
                        for operation in (["plan", "--repair-only"], ["fill", "--update", "--capacity-bytes", "32M"]):
                            refused = run(*operation, directory, *runtime, code=2)
                            assert "file-size limit" in refused.stderr and plan.read_bytes() == before, refused
                finally:
                    resource.setrlimit(resource.RLIMIT_FSIZE, old)
            # The last completed observation can protect a replacement
            # larger than its estimate. A new checkpoint cannot free it.
            for limit in (metadata + size - 1, 1 << 20):
                if limit == 1 << 20:
                    run("fill", directory, *runtime, "--repair-only", point="initialized", code=86)
                for command in (["plan"], ["fill", "--update"]):
                    refused = run(*command, directory, *runtime, "--capacity-bytes", limit, code=2)
                    assert "rebuild missing groups" in refused.stderr and plan.read_bytes() == before, refused
        run("fill", directory, *runtime, "--quiet")
        restored, = directory.glob("*.gplot")
        assert digest(restored) == expected
        if count == 8:
            if sys.platform.startswith("linux"):
                charge = max(restored.stat().st_size, restored.stat().st_blocks * 512)
            with restored.open("r+b") as stream:
                stream.truncate(2048)
            suspect = digest(restored)
            repair = [directory, *runtime, "--repair-damaged", restored]
            preview = json.loads(run("plan", *repair, "--json").stdout)
            if sys.platform.startswith("linux"):
                import resource
                old = resource.getrlimit(resource.RLIMIT_FSIZE)
                try:
                    resource.setrlimit(resource.RLIMIT_FSIZE, (charge, old[1]))
                    for operation in ("plan", "fill"):
                        refused = run(operation, *repair, code=2)
                        assert "file-size limit" in refused.stderr and digest(restored) == suspect, refused
                        assert not Path(preview["repair_backup"]).exists()
                finally:
                    resource.setrlimit(resource.RLIMIT_FSIZE, old)
            run("fill", *repair)
            assert digest(Path(preview["repair_backup"])) == suspect
            restored, = directory.glob("*.gplot")
            assert digest(restored) == expected
        verify(restored)

    if sys.platform.startswith("linux"):
        # Only the active drive needs to fit under this process's file limit.
        import resource
        paused, active = root / "paused repairs", root / "active repairs"
        paused.mkdir()
        active.mkdir()
        run("fill", "--directory-only", paused, *runtime, "-k", 18, "-f", FARMER, "--pool-ph", POOL, "-S", SEED,
            "--group-members", 7, "--max-groups", 1, "--max-total-members", 7,
            "--capacity-bytes", "64M", "--leave-free", 0)
        run("fill", "--directory-only", "--extend", paused, active, *runtime, "--group-members", 1,
            "--max-total-members", 1, "--farming-max-eligible-groups", 8)
        run("pause", paused, "--destination", paused, "--policy-only")
        for lane in (paused, active):
            original, = lane.glob("*.gplot")
            original.rename(root / f"{lane.name}.saved")
        old = resource.getrlimit(resource.RLIMIT_FSIZE)
        try:
            resource.setrlimit(resource.RLIMIT_FSIZE, (3000000, old[1]))
            run("plan", paused, *runtime, "--repair-only")
            run("fill", paused, *runtime, "--repair-only", code=4)
        finally:
            resource.setrlimit(resource.RLIMIT_FSIZE, old)
        replacement, = active.glob("*.gplot")
        assert digest(replacement) == digest(root / f"{active.name}.saved") and not list(paused.glob("*.gplot"))
        verify(replacement)


def check_missing_sealed_groups(run, verify, root):
    check_repair_grants(run, verify, root)
    check_repair_only(run, verify, root)
    directory = root / "missing sealed plots"
    directory.mkdir()
    runtime = ["--compute", "off", "--backend", "cpu", "--workers", 1, "-M", "512M"]
    fill = ["fill", "--directory-only", directory, *runtime]
    run(*fill, "-f", FARMER, "--pool-ph", POOL, "-S", SEED, "-k", 18, "--group-members", 2,
        "--max-groups", 3, "--max-total-members", 5, "--capacity-bytes", "64M", "--leave-free", 0, "--destination-temp", "off", "--quiet")
    plots = sorted(directory.glob("*.gplot"), key=lambda path: (-header(path)[3], header(path)[0:2]))
    assert len(plots) == 3
    expected = sorted(digest(path) for path in plots)
    plan = private_record(directory, "grow-farm.plan")
    identity = plan.read_bytes()
    job = json.loads(run("status", directory, "--json").stdout)["job_id"]

    def inspect(missing_files, missing_members):
        before = snapshot(directory)
        result = json.loads(run("status", directory, "--inspect", "--json").stdout)
        lane, = result["destinations"]
        assert result["job_id"] == job and result["inspection_complete"] and lane["completed_files"] == 3 - missing_files, lane
        assert (lane["admitted_files"], lane["admitted_members"]) == (3, 5), lane
        assert (lane["missing_files"], lane["missing_members"]) == (missing_files, missing_members), lane
        assert lane["completed_members"] == 5 - missing_members, lane
        assert result["diagnosis"]["status"] == ("missing-outputs" if missing_files else "complete"), result["diagnosis"]
        if missing_files:
            assert lane["status"] == "missing-outputs" and "--policy-only" in lane["next_action"], lane
            assert str(directory) in lane["next_action"] and "--repair-only" in lane["next_action"], lane
        for preview in (["plan", directory], ["fill", directory, "--plan-only"]):
            planned = json.loads(run(*preview, *runtime, "--json").stdout)["destinations"][0]
            assert (planned["missing_files"], planned["missing_members"]) == (missing_files, missing_members)
            if missing_files:
                assert planned["next_action"] == lane["next_action"]
        assert snapshot(directory) == before

    # A proof-valid public group with the saved identity still needs every sealed member.
    group, k, strength, count, collection, memo = header(plots[1])
    assert count == 2
    shorter, manifest = root / "shorter.gplot", root / "shorter.tsv"
    manifest.write_text(f"{k} {strength} 0 {collection} gplot-v2-grouped {group} {memo} "
                        f"{json.dumps(str(root), ensure_ascii=False)} {shorter.name} 1\n", encoding="utf-8")
    run("batch", manifest, *runtime, "--quiet")
    verify(shorter)
    shutil.copyfile(shorter, plots[1])
    refusal = "published farming membership differs from its saved seal"
    before = snapshot(directory)
    status = json.loads(run("status", directory, "--inspect", "--json", code=2).stdout)
    assert not status["inspection_complete"] and status["diagnosis"]["blocking"]
    assert status["destinations"][0]["reason"] == refusal
    assert refusal in run("plan", directory, *runtime, "--json", code=2).stderr
    assert snapshot(directory) == before
    protected = snapshot(directory, observations=False)
    assert refusal in run(*fill, "--quiet", code=2).stderr
    assert refusal in run(*fill, "--repair-only", "--quiet", code=2).stderr
    assert snapshot(directory, observations=False) == protected

    assert status["destinations"][0]["inspection_path"] == str(plots[1])
    assert "move it outside the destination" in status["destinations"][0]["next_action"]

    # A second valid copy cannot fill the missing ordinal, regardless of its name.
    plots[1].unlink()
    foreign = directory / "copy for another ordinal.gplot"
    shutil.copyfile(plots[0], foreign)
    verify(foreign)
    before = snapshot(directory)
    for operation in (["plan", directory], ["fill", directory, "--plan-only"]):
        refusal = run(*operation, *runtime, "--json", code=2).stderr
        assert "identity" in refusal and str(foreign) in refusal
    assert snapshot(directory) == before
    foreign.rename(root / "preserved foreign.gplot")
    damaged = directory / "truncated backup"
    with shorter.open("rb") as stream:
        damaged.write_bytes(stream.read(HEADER.size + 1))
    before = snapshot(directory, observations=False)
    for command in (["plan", directory], ["fill", directory]):
        refusal = run(*command, *runtime, "--quiet", code=2).stderr
        assert "truncated group memo" in refusal and str(damaged) in refusal and "from backup" in refusal
    assert snapshot(directory, observations=False) == before
    damaged.rename(root / "preserved damaged.gplot")
    plots[1].write_bytes(b"unrelated file with the old plot name")
    inspect(1, 2)
    archive = directory / "operator archive"
    archive.mkdir()
    lookalike = plots[1].rename(archive / plots[1].name)
    inspect(1, 2)
    # A surviving group can carry the missing group's old filename. Count its
    # own verified assignment and keep the missing job available for recovery.
    plots[0].rename(plots[1])
    inspect(1, 2)
    plots[1].rename(plots[0])
    survivors = {p: (p.stat().st_ino, p.stat().st_mtime_ns) for p in (plots[0], plots[2])}
    # Never accept another valid group's bytes under the missing group's name.
    shutil.copyfile(plots[0], plots[1])
    wrong = digest(plots[1])
    run(*fill, "--quiet", code=2)
    assert digest(plots[1]) == wrong and plan.read_bytes() == identity
    plots[1].unlink()
    # A sealed assignment can be regenerated, but it does not own a new
    # operator file at its old construction path.
    member = hashlib.sha256(bytes.fromhex(group) + bytes([0, 0, collection])).hexdigest()
    obstacles = [directory / f"grow-group-{ordinal:020d}-p{member}.gplot.partial" for ordinal in range(3)]
    for obstacle in obstacles:
        obstacle.write_bytes(b"keep")
    refusal = run(*fill, "--quiet", code=2).stderr
    assert "Move that file aside" in refusal and any(str(obstacle) in refusal for obstacle in obstacles), refusal
    assert all(obstacle.read_bytes() == b"keep" for obstacle in obstacles)
    for obstacle in obstacles:
        obstacle.unlink()
    run(*fill, "--quiet", point="initialized", code=86)
    run(*fill, "--quiet")
    assert lookalike.read_bytes() == b"unrelated file with the old plot name"
    assert {p: (p.stat().st_ino, p.stat().st_mtime_ns) for p in survivors} == survivors
    plots = list(directory.glob("*.gplot"))
    assert sorted(digest(p) for p in plots) == expected

    for path in plots:
        path.unlink()
    inspect(3, 5)
    # Missing files still need space under the settings of their original
    # groups, even if later plots will have different sizes.
    saved = plan.read_bytes()
    allowance = json.loads(run("plan", directory, *runtime, "--json").stdout)["manifest_reserved_bytes"] + (1 << 20)
    reduced = [directory, *runtime, "--capacity-bytes", allowance, "--group-members", 1]
    review = root / "insufficient repair.plan"
    for operation in (["plan", *reduced, "--save-plan", review], ["fill", *reduced, "--plan-only"],
                      ["fill", *reduced]):
        refused = run(*operation, code=2)
        assert "rebuild missing groups" in refused.stderr and "--capacity-bytes" in refused.stderr, refused
        assert plan.read_bytes() == saved and not review.exists() and not list(directory.glob("*.gplot"))
    run(*fill, "--repair-only", "--quiet")
    inspect(0, 0)
    assert sorted(digest(p) for p in directory.glob("*.gplot")) == expected
    for path in directory.glob("*.gplot"):
        verify(path)
    first, second = root / "held drive", root / "healthy drive"
    first.mkdir()
    second.mkdir()
    run("fill", "--directory-only", first, second, *runtime, "-f", FARMER, "--pool-ph", POOL, "-S", SEED, "-k", 18,
        "--group-members", 1, "--max-groups", 1, "--max-total-members", 1, "--capacity-bytes", "32M",
        "--leave-free", 0, "--destination-temp", "off", "--quiet")
    held, = first.glob("*.gplot")
    rebuilt, = second.glob("*.gplot")
    backup = root / "held original.gplot"
    held.rename(backup)
    healthy_digest = digest(rebuilt)
    rebuilt.unlink()
    run("pause", first, "--destination", first, "--policy-only", "--quiet")
    pending = run("fill", second, *runtime, "--repair-only", code=4)
    assert "Repair incomplete" in pending.stderr and "--inspect" in pending.stderr
    rebuilt, = second.glob("*.gplot")
    assert not held.exists() and digest(rebuilt) == healthy_digest
    state = json.loads(run("status", second, "--inspect", "--json").stdout)
    held_status = next(item for item in state["destinations"] if item["directory"] == str(first))
    assert held_status["status"] == "paused" and held_status["missing_files"] == 1
    assert "--destination" in held_status["next_action"] and str(first) in held_status["next_action"]
    assert "--policy-only" in held_status["next_action"] and "--repair-only" in held_status["next_action"]
    preview = json.loads(run("plan", second, *runtime, "--repair-only", "--json").stdout)
    assert next(row["next_action"] for row in preview["destinations"] if row["directory"] == str(first)) == held_status["next_action"]
    away = root / "healthy farm offline"
    second.rename(away)
    try:
        for command in (("status", "--inspect"), ("plan", *runtime, "--repair-only")):
            report = json.loads(run(*command, first, "--json", code=2).stdout)
            action = next(row["next_action"] for row in report["destinations"] if row["directory"] == str(first))
            assert "--policy-only" in action and "--allow-missing" in action and "--repair-only" in action
    finally:
        away.rename(second)
    backup.rename(held)
    original = held.stat()
    run("resume", first, "--destination", first, "--policy-only", "--quiet")
    run("fill", second, *runtime, "--quiet")
    assert (held.stat().st_ino, held.stat().st_mtime_ns) == (original.st_ino, original.st_mtime_ns)
    verify(held)
    verify(rebuilt)

    away = root / "held farm offline"
    first.rename(away)
    try:
        first.mkdir()
        (first / "unrelated.txt").write_text("replacement mount", encoding="utf-8")
        replacement = snapshot(first)
        available = snapshot(second)
        report = json.loads(run("status", second, "--inspect", "--json", code=2).stdout)
        missing = next(item for item in report["destinations"] if item["directory"] == str(first))
        assert not missing["available"] and "missing_files" not in missing and "different directory" in missing["reason"]
        assert "--allow-missing" in missing["next_action"] and str(second) in missing["next_action"]
        plan = run("plan", second, *runtime, code=2)
        assert "--allow-missing" in plan.stdout and str(second) in plan.stdout
        assert snapshot(first) == replacement and snapshot(second) == available
        run("fill", "--resume", "--allow-missing", second, *runtime, "--quiet", code=4)
        assert snapshot(first) == replacement
    finally:
        if first.exists():
            first.rename(root / "preserved replacement mount")
        away.rename(first)
    run("fill", second, *runtime, "--quiet")
    assert (held.stat().st_ino, held.stat().st_mtime_ns) == (original.st_ino, original.st_mtime_ns)
    print("PASS missing group recovery, foreign and damaged output refusal, held restoration and independent healthy-drive work", flush=True)


def check_configured_destinations(run, root):
    area = root / "configured farm discovery"
    area.mkdir()
    healthy, absent = area / "operator's healthy drive", area / "absent drive"
    healthy.mkdir()
    config = area / "config.yaml"
    def configure(paths):
        config.write_text("harvester:\n  plot_directories:\n" + "".join(
            "    - " + json.dumps(str(path), ensure_ascii=False) + "\n" for path in paths), encoding="utf-8")

    runtime = ["--devices", "cpu", "--compute", "off", "-M", "512M", "--workers", 1]
    limits = ["-k", 18, "--group-members", 1, "--max-groups", 1, "--max-total-members", 1,
              "--capacity-bytes", "32M", "--leave-free", 0]
    configured = ["--farm-config", config, *runtime]
    unchanged = snapshot(healthy)
    # A default list can name an existing job. Naming a different directory
    # must never silently extend that job or start work on the saved drives.
    selected, previous = area / "one drive", area / "previous job"
    selected.mkdir()
    previous.mkdir()
    keys = ["-f", FARMER, "--pool-ph", POOL, "--seed", SEED]
    settings = area / "default destinations.toml"
    # A fill-only override leaves migration defaults in the config for next
    # time. Explicitly asking for a migration reader still needs a migration.
    settings.write_text('[fill]\nreplot = true\nchia-root = "unused root"\nchia-executable = "unused chia"\n'
                        'farm-adapter = "chia"\nfarm-adapter-timeout-ms = 4000\nresource-setting = "unused"\n')
    ordinary = ["fill", "--no-replot", "--plan-only", "--config", settings, *runtime, *limits, selected]
    assert json.loads(run(*ordinary, "--json").stdout)["feasible"] and not list(selected.iterdir())
    assert "--farm-adapter" in run(*ordinary, "--farm-adapter", "chia", code=2).stderr
    assert "--chia-root" in run(*ordinary, "--chia-root", area, code=2).stderr
    paths = area / "existing.list"
    paths.write_text(str(previous) + "\n", encoding="utf-8")
    settings.write_text('[defaults]\npaths-from = "existing.list"\n', encoding="utf-8")
    defaults = ["--config", settings, *runtime, *limits]
    run("fill", *defaults, *keys, "--quiet", cwd=area)
    saved = snapshot(previous)
    assert list(previous.glob("*.gplot"))
    for selectors, data in [([selected], None), (["--directory-only", "--", selected], None),
                            (["--paths0-from", "-"], str(selected) + "\0")]:
        preview = json.loads(run("fill", "--plan-only", "--no-resume", *defaults, "--json", *selectors,
                                 cwd=area, input=data).stdout)
        assert [d["directory"] for d in preview["destinations"]] == [str(selected)], preview
    run("fill", "--directory-only", selected, *defaults, *keys, "--no-resume", "--quiet", cwd=area)
    assert list(selected.glob("*.gplot")) and snapshot(previous) == saved
    assert snapshot(healthy) == unchanged
    # From inside a saved member an unrelated exclusion must not remove
    # the implicit selector. A migration-only option still needs a review.
    run("fill", "--resume", "--exclude-destination", previous, *runtime, "--quiet", cwd=selected)
    for option, value in (("--replot-confirmation", "directory"), ("--replot-verification", "strict"),
                          ("--replot-max-source-files", 1)):
        refused = run("fill", selected, "--plan-only", *runtime, option, value, code=2)
        assert "requires --replot or a saved migration" in refused.stderr, refused.stderr

    # Run the printed handoff with a real configuration. Both the reviewed
    # layout and the execution choices differ from the defaults.
    handoff = area / "handoff"
    handoff.mkdir()
    scratch = area / "chosen scratch"
    scratch.mkdir()
    recipe = area / "job.plan"
    settings.write_text("[defaults]\ndiscover-farm=false\nwatch=true\ninspect=true\ntimeout-ms=180000\n"
                        f"exclude-destination = {json.dumps(str(previous), ensure_ascii=False)}\n"
                        "compute-broker=auto\nmax-host-ram=min\ntemp-dir=absent\n"
                        "k=20\nstrength=3\ncollection=5\ngroup-members=2\nmax-groups=2\nmax-total-members=2\n"
                        "capacity-bytes=64M\nheadroom-bytes=1M\nfarming-reader=cached\nfarming-wake-ms=1000\n"
                        "[fill]\nplan-only=true\nsave-plan=other.plan\npool-ph=" + POOL + "\n",
                        encoding="utf-8-sig")
    workspace = ["-t", scratch, "--temp-capacity-bytes", "64M", "--destination-temp", "off",
                 "-s", 2, "-g", 0, "--farming-reader", "stateless", "--farming-wake-ms", 0]
    saved_plan = run("plan", handoff, *defaults, "--save-plan", recipe, *workspace).stdout
    args = ["fill", "-F", recipe, "--no-plan-only", *defaults, *workspace]
    if os.name != "nt":
        line = next(line for line in saved_plan.splitlines() if line.startswith("Next: "))
        suggested = shlex.split(line.removeprefix("Next: "))
        assert suggested[-4:] == ["-f", "FARMER_KEY", "-c", "POOL_ADDRESS"]
        args = suggested[1:-4]
        assert "--no-plan-only" in args
        assert args[args.index("--temp-dir") + 1] == str(scratch.resolve())
        assert args[args.index("--temp-capacity-bytes") + 1] == str(64 << 20)
        assert args[args.index("--destination-temp") + 1] == "off"
        assert args[args.index("--capacity-bytes") + 1] == str(32 << 20)
        assert args[args.index("--leave-free") + 1] == "0"
        assert args[args.index("--farming-wake-ms") + 1] == "0"
    contract = "txch1gfpyysjzgfpyysjzgfpyysjzgfpyysjzgfpyysjzgfpyysjzgfpq443tqx"
    # The suggested command explicitly starts work. A user who omits
    # that override still gets the configured preview, even from a file.
    for selector in (["--from-plan", recipe], [recipe]):
        preview = run("fill", *selector, *defaults, *workspace, "-f", FARMER, "-c", contract)
        assert "Next:" in preview.stdout and not list(handoff.iterdir())
        conflict = run("fill", *selector, *defaults, *workspace, "--save-plan", area / "duplicate.plan", code=2)
        assert "--save-plan and --from-plan" in conflict.stderr, conflict
    conflict = run("fill", "--from-plan", recipe, *runtime, "--capacity-bytes", "64M", "-f", FARMER, "-c", contract, code=2)
    assert "--capacity-bytes differs from the saved preview" in conflict.stderr and not list(handoff.glob("*.gplot"))
    # A saved selector fixes the layout, but still honors protections added
    # after the preview. Neither output nor scratch can be dropped silently.
    for protected in (handoff, scratch):
        rejected = run(*args, "--exclude-destination", protected, "-f", FARMER, "-c", contract, code=2)
        assert "excluded" in rejected.stderr and str(protected) in rejected.stderr, rejected.stderr
        assert not list(handoff.iterdir()) and not list(scratch.iterdir())
    run(*args, "-f", FARMER, "-c", contract)
    assert len(list(handoff.glob("*.gplot"))) == 1 and snapshot(previous) == saved
    manifest = private_record(handoff, "grow-farm.plan")
    settings.write_text("[fill]\nexclude-destination = " + json.dumps(str(previous), ensure_ascii=False) + "\n", encoding="utf-8")
    for selection in ([handoff], ["--manifest", manifest]):
        run("fill", "--resume", *selection, "--config", settings, *runtime, "-f", FARMER, "-c", contract)
    settings.write_text("[fill]\nexclude-destination = " + json.dumps(str(handoff), ensure_ascii=False) + "\n", encoding="utf-8")
    rejected = run("fill", "--resume", "--manifest", manifest, "--config", settings, *runtime,
                   "-f", FARMER, "-c", contract, code=2)
    assert "excluded" in rejected.stderr and str(handoff) in rejected.stderr, rejected.stderr
    unchanged_job = snapshot(handoff)
    for action in ("resume", "retire"):
        rejected = run(action, "--manifest", manifest, "--config", settings, code=2)
        assert "excluded" in rejected.stderr and str(handoff) in rejected.stderr, rejected.stderr
        assert snapshot(handoff) == unchanged_job
    completed = run("plan", handoff, *runtime).stdout
    assert "Plan: complete" in completed and "No additional members" in completed and "Next:" not in completed, completed
    assert "0.00 s to final publication" not in completed, completed
    update = run("plan", handoff, *runtime, "--update", "--max-total-members", 1).stdout
    assert "Next:" in update and "Plan: complete" not in update, update

    # An empty plot path must never fall back to the reader's data directory.
    reader = area / "reader data"
    reader.mkdir()
    configure(["", healthy])
    for command in ("plan", "fill"):
        refused = run(command, *configured, *limits, "-f", FARMER, "--pool-ph", POOL, code=2,
                      environment={"CHIA_ROOT": str(reader)})
        assert "empty plot directory" in refused.stderr and "harvester.plot_directories" in refused.stderr
    assert not list(reader.iterdir()) and snapshot(healthy) == unchanged

    # A file in a directory list cannot switch the job to a saved plan or inventory.
    preview_file = area / "reviewed farm.plan"
    run("plan", healthy, *runtime, *limits, "--save-plan", preview_file)
    for selection in ([preview_file], ["--from-plan", preview_file], ["--directory-only", "-F", preview_file],
                      ["--directory-only", preview_file, "--no-directory-only"]):
        plan = json.loads(run("fill", "--plan-only", *runtime, *selection, "--json").stdout)
        assert [d["directory"] for d in plan["destinations"]] == [str(healthy)]
    for selection, paths in (([preview_file, "--directory-only"], None), (["--paths-from", "-"], f"{preview_file}\n"),
                             (["--paths0-from", "-"], f"{preview_file}\0")):
        refused = run("fill", *selection, *runtime, "-f", FARMER, "--pool-ph", POOL, input=paths, code=2)
        assert str(preview_file) in refused.stderr and "--from-plan" in refused.stderr
        refused = run("plan", "--replot", "--no-discover-farm", *selection, *runtime, input=paths, code=2)
        assert str(preview_file) in refused.stderr and "--replot-inventory" in refused.stderr
    for selector, reason in ((["--discover-drives", healthy], "omit saved previews"),
                             (["--farm-config", config], "require a new plan")):
        refused = run("plan", preview_file, *selector, *runtime, code=2)
        assert reason in refused.stderr
    assert snapshot(healthy) == unchanged

    configure([absent, healthy, absent])
    for extra, reason in (([], "unavailable"), (["--exclude-destination", absent], "excluded")):
        preview = json.loads(run("plan", *configured, *limits, *extra, "--json").stdout)
        assert [d["directory"] for d in preview["destinations"]] == [str(healthy)]
        skipped, = preview["skipped_destinations"]
        assert skipped["directory"] == str(absent) and reason in skipped["reason"]
    human = run("plan", *configured, *limits).stdout
    assert "Skipped " + str(absent) in human and "unavailable" in human
    for command in ("plan", "fill"):
        for selection in ((healthy, absent), (absent, "--farm-config", config)):
            refused = run(command, *selection, *limits, *runtime, "-f", FARMER, "--pool-ph", POOL, code=2)
            assert str(absent) in refused.stderr and "original path" in refused.stderr
            if os.name != "nt":
                next_plan = shlex.split(refused.stderr.split("To preview just the available directories, run ", 1)[1])
                assert next_plan == [refused.args[0], "plan", "--directory-only", "--", str(healthy)]
                assert json.loads(run("plan", *limits, *runtime, "--json", *next_plan[2:]).stdout)["required_destinations"] == 1
    for selection in (["--inventory"], ["--replot", "--exclude-destination", absent]):
        refused = run("plan", *selection, "--farm-config", config, "--json", code=2)
        assert str(absent) in refused.stderr and "complete farm workload" in refused.stderr
    configure([absent])
    refused = run("plan", *configured, *limits, "--json", code=2)
    assert "no eligible farm directories" in refused.stderr and str(absent) in refused.stderr
    assert not absent.exists() and snapshot(healthy) == unchanged

    fresh = area / "available configured destination"
    fresh.mkdir()
    configure([absent, fresh])
    completed = run("fill", *configured, *limits, "-f", FARMER, "--pool-ph", POOL, "-S", SEED)
    assert "Skipped " + str(absent) in completed.stderr and not absent.exists()
    plot, = fresh.glob("*.gplot")
    assert header(plot)[3] == 1

    absent.mkdir()
    configure([absent, healthy])
    run("fill", "--directory-only", healthy, absent, *runtime, *limits, "-f", FARMER, "--pool-ph", POOL, "-S", SEED,
        point="initialized", code=86)
    parked = area / "disconnected saved member"
    absent.rename(parked)
    try:
        saved = private_record(healthy, "grow-farm.plan").read_bytes()
        plan = json.loads(run("plan", *configured, "--json", code=2).stdout)
        assert plan["required_destinations"] == 2 and not plan["skipped_destinations"]
        assert {d["directory"]: d["available"] for d in plan["destinations"]} == {str(healthy): True, str(absent): False}
        refused = run("fill", *configured, "--exclude-destination", absent, code=2)
        assert "excluded destination belongs to the saved farming job" in refused.stderr and str(absent) in refused.stderr
        assert private_record(healthy, "grow-farm.plan").read_bytes() == saved and not absent.exists()
    finally:
        parked.rename(absent)
    print("PASS configured drive discovery, explicit recovery choices and retained offline reservations", flush=True)


def check_farming_policies(run, root):
    destination = root / "policy preview"
    destination.mkdir()
    runtime = ["--backend", "cpu", "--compute", "auto", "--compute-directory", root / "policy pool", "-M", "512M", "-j", 1]
    options = [destination, *runtime, "-k", 28, "--max-groups", 1, "--capacity-bytes", "2G",
               "--leave-free", 0, "--harvester", "off", "--collection", 255]
    default = json.loads(run("plan", *options, "--json").stdout)
    assert (default["objective"], default["standby_seconds"], default["wake_ms"]) == ("auto", 900, 0)
    granted = json.loads(run("plan", *options, "--group-members", 10, "--json").stdout)
    lane = granted["destinations"][0]
    assert lane["allocation_grant_members"] > lane["admitted_members"]
    cpu = granted["cpu_work_seconds_per_sp"]
    io = granted["io_work_seconds_per_sp"]
    interval = granted["challenge_seconds"]
    assert math.isclose(granted["expected_cpu_utilization"], cpu / (granted["harvester_cores"] * interval))
    assert math.isclose(granted["expected_worker_utilization"], (cpu + io) / (granted["lookup_workers"] * interval))
    assert "estimated_unused_bytes" not in granted["group_sizing"], "an explicit group limit is not a shortage"

    # Additional reader RAM alone would allow the larger layout. The example
    # must be repeatable without changing the original profile or the plan.
    reader = root / "limited reader.json"
    reader.write_text(json.dumps(dict(default["farming_profile"], memory_bytes=90 << 20,
                                      lookup_memory_per_member=40 << 20, filter_bits=1, future_filter_bits=0)))
    trial = [destination, *runtime, "--harvester", reader, "-k", 28, "--capacity-bytes", "4G", "--leave-free", 0]
    plain = json.loads(run("plan", *trial, "--json").stdout)
    compared = json.loads(run("plan", *trial, "--compare", "--json").stdout)
    assert plain["destinations"] == compared["destinations"] and plain["destinations"][0]["members"] == 1
    assert plain["farming_profile"]["memory_bytes"] == compared["farming_profile"]["memory_bytes"] == 90 << 20
    sizing = plain["group_sizing"]
    assert sizing["destinations_with_unused_space"] == 1 and sizing["estimated_unused_bytes"] > 2 << 30
    assert "reader_example" not in sizing["larger_layout"]
    larger = compared["group_sizing"]["larger_layout"]
    assert larger["members"] == 4 and "working memory" in larger["reason"]
    needed = larger["reader_example"]["reader_memory_bytes"]
    assert needed == larger["reader_memory_bytes"]
    expanded = json.loads(run("plan", *trial, "--farming-memory-bytes", needed, "--json").stdout)
    assert expanded["destinations"][0]["members"] == larger["members"]
    assert "estimated_unused_bytes" not in expanded["group_sizing"]
    assert "initial layout leaves" in run("fill", *trial, "--plan-only").stdout
    detail = run("plan", *trial, "--compare").stdout
    assert "larger layout" in detail and f"{needed / (1 << 20):.2f} MiB of reader RAM" in detail and "1 bit at planning" in detail
    # Reaching the file count still permits a wider group on that disk. A
    # member limit is different. Show only the settings that need changing.
    single = [*trial, "--max-groups", 1, "--compare"]
    narrow = run("plan", *single, "--farming-memory-bytes", needed - 1).stdout
    assert f"--farming-memory-bytes {needed}" in narrow and f"{needed - 1} bytes" in narrow
    assert "--farming-cores" not in narrow and "--farming-lookup-workers" not in narrow
    capped = json.loads(run("plan", *single, "--max-total-members", 1, "--json").stdout)
    assert "estimated_unused_bytes" not in capped["group_sizing"]
    assert "plan DIR --compare" in run("fill", *trial, "--plan-only", "--compare", code=2).stderr
    assert not list(destination.iterdir())
    assert "Farming policy: auto" in run("plan", *options).stdout
    assert default["reader"] == "stateless" and default["index_bytes"] == (32 << 20)
    sparse_plan = root / "sparse.plan"
    fresh = json.loads(run("plan", *options, "--farming-reader", "sparse", "--save-plan", sparse_plan, "--json").stdout)
    replay = json.loads(run("fill", "--plan-only", "--from-plan", sparse_plan, *runtime, "--json").stdout)
    for report in (fresh, replay):
        assert report["reader"] == report["farming_profile"]["reader"] == "sparse"
        assert report["index_bytes"] == report["reader_checkpoint_bytes"] == 16400
        assert report["reader_assessed_checkpoint_bytes"] == report["reader_checkpoint_bytes"]
        assert report["reader_memory_bytes"] < default["reader_memory_bytes"]
    assert "--farming-reader" in run("plan", sparse_plan, "--farming-reader", "cached", code=2).stderr
    assert "cannot hold every index" in run("plan", *options, "--farming-reader", "sparse",
                                             "--farming-index-cache-bytes", 16399).stdout
    # The one forecast file fits the cache, but the next reserved file does not.
    growing = [destination, *runtime, "-k", 28, "--capacity-bytes", "2G", "--leave-free", 0,
               "--group-members", 10, "--harvester", "off", "--farming-reader", "sparse"]
    cold = json.loads(run("plan", *growing, "--farming-index-cache-bytes", 16400, "--json").stdout)
    warm = json.loads(run("plan", *growing, "--farming-index-cache-bytes", 32800, "--json").stdout)
    assert cold["destinations"][0]["files"] == 1 and cold["destinations"][0]["allocation_grant_files"] == 2
    assert cold["reader_checkpoint_bytes"] == 16400 and cold["reader_assessed_checkpoint_bytes"] == 32800
    assert cold["response_bound_seconds"] > warm["response_bound_seconds"]
    assert "cannot hold every index" in run("plan", *growing, "--farming-index-cache-bytes", 16400).stdout
    assert "retains all checkpoints" in run("plan", *growing, "--farming-index-cache-bytes", 32800).stdout
    # Three single-member files need two independent IDs at one filter bit.
    limited = [destination, *runtime, "-k", 28, "--group-members", 1, "--max-total-members", 3,
               "--leave-free", 0, "--capacity-bytes", "4G", "--harvester", "off",
               "--farming-filter-bits", 8, "--farming-future-filter-bits", 1]
    lookup_review = root / "two lookups.plan"
    lookup = json.loads(run("plan", *limited, "--save-plan", lookup_review, "--json").stdout)
    assert lookup["max_eligible_groups"] == lookup["certified_max_eligible_groups"] == 2, lookup
    assert "2 group lookups" in run("plan", *limited).stdout
    replay = json.loads(run("fill", "--plan-only", "--from-plan", lookup_review, *runtime, "--json").stdout)
    assert replay["max_eligible_groups"] == replay["certified_max_eligible_groups"] == 2
    strict = json.loads(run("plan", *limited, "--farming-max-eligible-groups", 1, "--json", code=2).stdout)
    assert not strict["feasible"] and strict["max_eligible_groups"] == 1

    # A second file would exceed the lookup limit. A normal restart must
    # still be able to build the first file under its saved allowance.
    repeat = root / "reader-limited restart"
    repeat.mkdir()
    constrained = [repeat, *runtime, "-k", 28, "--capacity-bytes", "4G", "--leave-free", 0,
                   "--max-total-members", 2, "--harvester", "off", "--farming-filter-bits", 8,
                   "--farming-future-filter-bits", 0, "--farming-max-eligible-groups", 1,
                   "--farming-chain-us-per-member", 5000000]
    run("fill", "--directory-only", *constrained, "-f", FARMER, "--pool-ph", POOL, "-S", SEED, point="farm-plan-published", code=86)
    manifest = private_record(repeat, "grow-farm.plan")
    saved = manifest.read_bytes()
    original = json.loads(run("plan", repeat, *runtime, "--json").stdout)
    assert original["feasible"] and original["destinations"][0]["files"] == 1
    expanded = json.loads(run("plan", repeat, *runtime, "--update", "--json", code=2).stdout)
    assert not expanded["feasible"] and expanded["destinations"][0]["files"] == 2
    assert "configured limit is 1" in run("fill", repeat, *runtime, "--update", code=2).stderr
    assert manifest.read_bytes() == saved and not private_record(repeat, "grow-farm.plan.next").exists()
    restarted = run("fill", repeat, *runtime, point="farm-plan-all-staged", code=86)
    assert "Rechecking the saved layout" in restarted.stderr and manifest.read_bytes() == saved

    for policy in ("auto", "idle", "latency", "energy"):
        args = [*options, "--farming-objective", policy, "--farming-standby-seconds", 1800, "--farming-wake-ms", 250]
        plan = root / f"{policy}.plan"
        fresh = json.loads(run("plan", *args, "--save-plan", plan, "--json").stdout)
        original = plan.read_bytes()
        for command in (("plan",), ("fill", "--plan-only")):
            loaded = json.loads(run(*command, "--from-plan", plan, *runtime, "--json").stdout)
            for result in (fresh, loaded):
                assert result["objective"] == result["farming_profile"]["objective"] == policy
                assert result["standby_seconds"] == 1800 and result["wake_ms"] == 250
                assert result["collection_start"] == 255 and result["strength"] == 2
            assert loaded["hdd_idle_estimates"] == fresh["hdd_idle_estimates"]
        assert original == plan.read_bytes()
    disabled = json.loads(run("plan", *options, "--farming-standby-seconds", 0, "--json").stdout)
    assert disabled["hdd_idle_estimates"] == []
    assert "auto, idle, latency or energy" in run("plan", *options, "--farming-objective", "other", code=2).stderr
    rejected = run("plan", *options, "--farming-standby-seconds", 0, "--farming-wake-ms", 1, code=2)
    assert "--farming-wake-ms" in rejected.stderr
    # A local reader can refresh hardware data, but cannot tell us which
    # reader cache, standby policy or filter horizon was chosen for a saved job.
    chia = root / "policy reader"
    (chia / "config").mkdir(parents=True)
    (chia / "config/config.yaml").write_text("self_hostname: localhost\nharvester:\n  num_threads: 2\n", encoding="utf-8")
    local = ["--harvester", "local", "--chia-root", chia, "--chia-executable", root / "missing-chia"]
    plan = root / "local policy.plan"
    observed = [destination, *runtime, *local, "--leave-free", 0, "--capacity-bytes", "2G", "--max-groups", 1, "--json"]
    assert json.loads(run("plan", *observed).stdout)["objective"] == "auto"
    run("plan", *observed, "--farming-objective", "idle", "--farming-wake-ms", 750,
        "--farming-standby-seconds", 600, "--farming-filter-bits", 6, "--farming-reader", "sparse",
        "--farming-index-cache-bytes", 32768, "--save-plan", plan)
    replay = ["--from-plan", plan, *runtime, *local, "--json"]
    result = json.loads(run("fill", "--plan-only", *replay).stdout)
    assert (result["objective"], result["standby_seconds"], result["wake_ms"], result["filter_bits"]) == ("idle", 600, 750, 6)
    assert result["reader"] == "sparse" and result["index_cache_bytes"] == 32768
    for flag, value in (("--farming-objective", "auto"), ("--farming-wake-ms", 0), ("--farming-standby-seconds", 900),
                        ("--farming-reader", "stateless"), ("--farming-index-cache-bytes", 16384)):
        assert flag in run("plan", *replay, flag, value, code=2).stderr
    assert not list(destination.iterdir()) and not (root / "policy pool").exists()


def check_collection_sequence(run, root):
    destination = root / "numbered collections"
    destination.mkdir()
    saved = root / "numbered.plan"
    runtime = ["--devices", "cpu", "--compute", "off", "--workers", 2, "--max-host-ram", "512M"]
    options = ["-k", 18, "--collection", 254, "--group-members", 2, "--farming-max-eligible-groups", 3,
               "--capacity-bytes", "64M", "--leave-free", 0, *runtime]
    plan = json.loads(run("plan", destination, *options, "--max-groups", 2, "--max-total-members", 4,
                          "--save-plan", saved, "--json").stdout)
    assert plan["collection_order"] == "consecutive" and plan["collection_start"] == 254, plan
    started = run("fill", saved, "-f", FARMER, "--pool-ph", POOL, *runtime, "--verbose")
    progress = [line for line in started.stderr.splitlines() if " cpu member " in line]
    assert progress and all("grow-group-" not in line and " member 0" not in line for line in progress), progress
    assert any("group 1: generating cpu member 1" in line for line in progress), progress
    assert "Member limit reached." in started.stderr and "total-member-limit" not in started.stderr, started.stderr

    def published(directory=destination):
        plots = {}
        for path in directory.glob("*.gplot"):
            family, k, strength, members, collection, _ = header(path)
            assert k == 18 and strength == 2 and collection not in plots
            plots[collection] = (family, members, path.stat().st_mtime_ns)
        return plots

    first = published()
    assert set(first) == {254, 255}, first
    run("fill", destination, "--extend", "--max-groups", 4, "--max-total-members", 8, *runtime)
    after = published()
    assert set(after) == {254, 255, 0, 1} and all(after[c] == first[c] for c in first), after
    assert len({family for family, _, _ in after.values()}) == 1 and all(p[1] == 2 for p in after.values()), after
    run("fill", destination, *runtime)
    assert published() == after, "resume replaced a completed collection"
    added = run("fill", destination, "--update", "--group-members", 1, "--max-groups", 5, "--max-total-members", 9,
                *runtime, "--verbose")
    assert "1 new durable member in " in added.stderr and "1 new durable members" not in added.stderr, added.stderr
    revised = published()
    assert revised.keys() - after.keys() == {2} and revised[2][1] == 1 and all(revised[c] == after[c] for c in after), revised
    run("fill", destination, "--update", "--collection", 50, "--max-groups", 6, "--max-total-members", 10, *runtime)
    rebased = published()
    assert rebased.keys() - revised.keys() == {50} and all(rebased[c] == revised[c] for c in revised), rebased

    primary, second, third = (root / f"numbered lane {i}" for i in range(3))
    for lane in (primary, second, third):
        lane.mkdir()
    run("fill", primary, "--directory-only", *options, "--max-groups", 2, "--max-total-members", 4, "-f", FARMER, "--pool-ph", POOL)
    before = published(primary)
    expansion = root / "numbered expansion.plan"
    review = json.loads(run("plan", primary, second, third, "--max-groups", 3, "--max-total-members", 6,
                            "--save-plan", expansion, "--json", *runtime).stdout)
    assert review["feasible"] and len({d["resource"] for d in review["destinations"]}) == 1, review
    run("fill", expansion, *runtime)
    assert set(before) == {254, 255} and all(published(primary)[c] == before[c] for c in before)
    for d in review["destinations"]:
        lane = Path(d["directory"])
        old = before.keys() if lane == primary else set()
        expected = {d["resource_rank"] + i * d["resource_lanes"] for i in range(d["files"] - len(old))}
        assert published(lane).keys() - old == expected, d
    # Resume and inspection must match every collection against its original
    # family and memo, including the wrap at 255 and the new policy cohort.
    before = {path: digest(path) for path in destination.glob("*.gplot")}
    report = json.loads(run("status", destination, "--inspect", "--json").stdout)
    lane, = report["destinations"]
    assert report["inspection_complete"] and lane["completed_files"] == len(rebased) and not lane["missing_files"]
    run("fill", destination, "--resume", *runtime)
    assert published() == rebased and {path: digest(path) for path in before} == before


def interrupt_paced_fill(command, log, pace, *args):
    check_waiting_fill(command, log, f"Pacing {pace}", *args, "--pace", pace)


def check_waiting_fill(command, log, message, *args, inspect=None, expected_error=None):
    with log.open("w", encoding="utf-8") as output:
        process = subprocess.Popen(command(*args), stdout=output, stderr=output,
                                   creationflags=subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0)
        try:
            until = time.monotonic() + 60
            while message not in log.read_text(encoding="utf-8"):
                assert process.poll() is None and time.monotonic() < until, log.read_text(encoding="utf-8")
                time.sleep(0.05)
            if inspect:
                inspect()
            if expected_error:
                assert process.wait(timeout=30) == 2 and expected_error in log.read_text(encoding="utf-8")
            else:
                process.send_signal(signal.CTRL_BREAK_EVENT if os.name == "nt" else signal.SIGINT)
                assert process.wait(timeout=30) != 0
        finally:
            if process.poll() is None:
                process.kill()
                process.wait()
    assert SEED not in log.read_text(encoding="utf-8").lower()


def check_fill_pace(run, command, verify, root):
    # The rate is shared by both drives. The first group starts immediately,
    # and a long wait must still accept Ctrl-C and leave a resumable job.
    drives = [root / "paced A", root / "paced B"]
    for drive in drives:
        drive.mkdir()
    runtime = ["--compute", "off", "-d", "cpu", "-M", "512M", "-j", 2, "--no-progress"]
    create = ["fill", "--directory-only", *drives, *runtime, "-k", 18, "--group-members", 1, "--max-groups", 2,
              "--max-total-members", 2, "--capacity-bytes", "48M", "--leave-free", 0,
              "--destination-temp", "off", "-f", FARMER, "--pool-ph", POOL, "--seed", SEED]

    def wait_for_pace(expected, *options):
        until = time.monotonic() + 30
        while True:
            observed = run("status", drives[0], *options, "--json", code=(0, 2))
            status = json.loads(observed.stdout)
            lanes = status["destinations"]
            assert len(lanes) == len(drives) and status["read_only"], status
            if observed.returncode == 2:
                # A live controller can replace the progress file during either read.
                reasons = [d["reason"] for d in lanes if d["status"] == "inspection-incomplete"]
                assert not status["inspection_complete"] and reasons and all(reason in (
                    "farming progress changed while loading",
                    "saved progress changed during status; retry the observation",
                ) for reason in reasons), status
            elif tuple(d["diagnosis"]["status"] for d in lanes) == expected:
                assert status["inspection_complete"], status
                return status
            assert time.monotonic() < until, status
            time.sleep(0.2)

    def pause_peer():
        run("pause", drives[0], "--destination", drives[1], "--policy-only")
        # The coordinator should explain why the remaining drive is idle.
        wait_for_pace(("pacing", "paused"))
        page = check_web_status(command, root / "paused-web.log", drives[0], "--inspect", parent=root, refresh=True)
        actions = page.partition('<section id="actions">')[2].partition("</section>")[0]
        assert "Controller recovery" in page and "resume" in actions and "--destination" in actions and "paced B" in actions, actions

    check_waiting_fill(command, root / "paced.log", "Pacing 1/day", *create, "--pace", "1/day", inspect=pause_peer)
    run("resume", drives[0], "--destination", drives[1], "--policy-only")
    published, = [p for drive in drives for p in drive.glob("*.gplot")]
    original = digest(published)
    fallback = run("fill", drives[0], *runtime, "--pace", "transition", "--chia-root", root / "missing node", timeout=60)
    assert "continuing at full speed" in fallback.stderr and "Pacing " not in fallback.stderr
    assert digest(published) == original and all(len(list(d.glob("*.gplot"))) == 2 for d in drives)
    for drive in drives:
        verify(next(drive.glob("*.gplot")))

    # Rebuilding lost groups is productive work even without any new
    # capacity. A duration must space those admissions across both drives.
    paths = [p for drive in drives for p in drive.glob("*.gplot")]
    expected = sorted(digest(p) for p in paths)
    for i, path in enumerate(paths):
        path.rename(root / f"paced backup {i}")
    repair = ["fill", drives[0], *runtime, "--repair-only"]

    def inspect_repair():
        checked = wait_for_pace(("pacing", "pacing"), "--inspect")
        assert checked["diagnosis"]["status"] == "pacing"
        assert sum(d["missing_files"] for d in checked["destinations"]) == 3
        assert all("--repair-only" not in d["next_action"] for d in checked["destinations"])

    check_waiting_fill(command, root / "paced repair.log", "Pacing 1d", *repair, "--pace", "1d", inspect=inspect_repair)
    # A replacement may have a new publication timestamp in its name.
    restored, = [p for drive in drives for p in drive.glob("*.gplot")]
    assert digest(restored) in expected
    run(*repair, "--pace", "unlimited", timeout=60)
    assert sorted(digest(p) for drive in drives for p in drive.glob("*.gplot")) == expected

    # A backup restored at the selected path while the earlier gap is
    # repaired must not become the target of a new repair on replan.
    selected, = (p for p in restored.parent.glob("*.gplot") if p != restored)
    peer, = (d for d in drives if d != restored.parent)
    backup = root / "returned while waiting.gplot"
    shutil.copyfile(selected, backup)
    good = digest(backup), backup.stat().st_ino
    restored.unlink()
    with selected.open("r+b") as stream:
        stream.truncate(2048)

    def restore_while_waiting():
        backup.replace(selected)
        run("pause", restored.parent, "--destination", peer, "--policy-only")

    check_waiting_fill(command, root / "restored during repair.log", "Pacing 1/day", "fill", restored.parent,
                       *runtime, "--repair-damaged", selected, "--pace", "1/day",
                       inspect=restore_while_waiting, expected_error="selected file changed")
    assert (digest(selected), selected.stat().st_ino) == good
    assert not list((restored.parent / ".xchplot2").glob("preserved-*.backup"))


def check_system_destination(run, verify, root):
    directory = root / "unmounted parent"
    directory.mkdir()
    runtime = ["--compute", "off", "-d", "cpu", "-M", "512M", "-j", 1]
    options = [*runtime, "-k", 18, "--group-members", 1, "--max-groups", 1, "--max-total-members", 1,
               "--capacity-bytes", "64M", "--leave-free", 0, "-f", FARMER, "--pool-ph", POOL]
    target = str(directory) + os.sep
    plan = json.loads(run("plan", target, *options, "--json").stdout)
    preview = json.loads(run("fill", target, *options, "--plan-only", "--json").stdout)
    assert plan.get("system_destinations") == preview.get("system_destinations")
    system = Path(os.environ["SystemRoot"]) if os.name == "nt" else Path("/")
    if directory.stat().st_dev == system.stat().st_dev:
        assert plan.get("system_destinations"), "a folder on the system volume must be identified"
    if plan.get("system_destinations"):
        selected, = plan["system_destinations"]
        assert directory.samefile(selected)
        text = run("plan", target, *options)
        assert "system filesystem" in (text.stdout + text.stderr).lower()
        blocked = run("fill", target, *options, code=2)
        assert "--directory-only" in blocked.stderr and "--discover-drives" in blocked.stderr, blocked
        assert not list(directory.iterdir()), "refusing an unreviewed fallback must not start a job"
        run("fill", target, "--directory-only", *options)
    else:
        # A test workspace on a dedicated volume must still work as a literal directory.
        run("fill", target, *options)
    plot, = directory.glob("*.gplot")
    verify(plot)
    before = digest(plot), plot.stat().st_mtime_ns
    run("fill", directory, *runtime)
    assert (digest(plot), plot.stat().st_mtime_ns) == before


def check_fill_permissions(run, verify, root):
    if sys.platform != "linux":
        return
    parent = root / "limited user"
    destination = parent / "pos2-plots"
    destination.mkdir(parents=True)
    settings = {"HOME": str(root), "CHIA_ROOT": ""}
    args = ["fill", str(destination) + "/", "--compute", "off", "-d", "cpu", "-M", "512M", "-j", 2,
            "-k", 18, "--group-members", 1, "--max-groups", 1, "--leave-free", 0,
            "-f", FARMER, "--pool-ph", POOL, "--seed", SEED]
    try:
        parent.chmod(0o600)
        if not os.access(parent, os.X_OK):
            denied = run(*args, code=2, environment=settings)
            assert str(destination) in denied.stderr and "parent directory" in denied.stderr, denied.stderr
        # The account can reach a known destination without being able
        # to enumerate unrelated directories owned by another user.
        parent.chmod(0o100)
        checks = json.loads(run("doctor", destination, "--json", environment=settings).stdout)["checks"]
        config, = (row for row in checks if row["name"] == "Chia config")
        assert config["status"] == "info" and "fill DIR" in config["detail"], config
        run(*args, "--directory-only", environment=settings)
        plot, = destination.glob("*.gplot")
        verify(plot)
    finally:
        parent.chmod(0o700)


def check_farm(run, command, verify, work):
    # The combined suite also leaves interrupted grouped jobs in the workspace.
    root = work / "farm"
    root.mkdir()
    check_system_destination(run, verify, root)
    check_fill_permissions(run, verify, root)
    check_fill_pace(run, command, verify, root)
    check_collection_sequence(run, root)
    check_configured_destinations(run, root)
    check_missing_sealed_groups(run, verify, root)
    check_farm_guided_plans(run, command, verify, root)
    check_farm_membership_lifecycle(run, command, verify, root)
    check_farm_v8_retirement(run, command, verify, root)
    check_farm_updates(run, command, verify, root)
    check_farm_returning_drives(run, command, verify, root)


def check_grouped_failure_recovery(binary, run, verify, root, keys):
    directory = root / "collection plots"
    plot = ["plot", "-k", 18, *keys, "-o", directory, "--group-members", 2]
    local = ["--devices", "cpu", "--compute", "off", "--workers", "1", "--max-host-ram", "536870912", "--quiet"]
    previous = Path(run(*plot, "--collection", 6, *local).stdout.strip())
    before = digest(previous), previous.stat().st_mtime_ns
    job = root / "farmer's saved collection.tsv"
    scratch = root / "external $scratch"
    scratch.write_bytes(b"occupied")
    runtime = [*local, "--construction", "external", "--temp-dir", scratch, "--temp-capacity-bytes", "128M"]
    failed_plot = run(*plot, "--collection", 7, "--manifest", job, *runtime, code=2)
    saved = job.read_bytes()
    row, = (shlex.split(line) for line in saved.decode("utf-8").splitlines() if line and not line.startswith("#"))
    target = directory / row[8]
    assert row[3] == "7" and row[9] == "2" and set(directory.glob("*.gplot")) == {previous}
    failed_batch = run("batch", job, "--resume", *runtime, code=2)
    limited = run("batch", job, "--resume", *local, "--capacity-bytes", 1, code=3)

    def retry(failure):
        assert not failure.stdout and "Collection 7: confirmed 0 of 1 requested group file" in failure.stderr, failure
        line, = (line for line in failure.stderr.splitlines() if "To resume this job, run " in line)
        command = line.split("To resume this job, run ", 1)[1]
        if os.name == "nt":
            # The PowerShell call operator and doubled apostrophes in literal arguments.
            assert command.startswith("& "), command
            command = command[2:].replace("''", "'\\''")
        args = shlex.split(command)
        assert Path(args[0]) == binary and args[1:3] == ["batch", "--resume"] and args[-2:] == ["--", str(job)], args
        return args

    assert "capacity stopped" in limited.stderr and "--capacity-bytes" in retry(limited)
    assert scratch.read_bytes() == b"occupied" and not target.exists()
    scratch.unlink()
    scratch.mkdir()
    run("batch", job, "--resume", *runtime, "--batch-members", 1, point="external-run-after-checkpoint", code=86)
    partial = Path(str(target) + ".partial")
    checkpoint = Path(str(target) + ".external") / "checkpoint"
    held = partial.rename(root / "original partial")
    shutil.copyfile(held, partial)
    protected = {path: digest(path) for path in (job, checkpoint, held, partial)}

    def manifest_row(name, output):
        manifest = root / name
        fields = [*row[:7], json.dumps(str(output), ensure_ascii=False), json.dumps(row[8], ensure_ascii=False), row[9]]
        manifest.write_text(" ".join(fields) + "\n", encoding="utf-8")
        return manifest

    relative = manifest_row("relative.tsv", directory.name)
    for command in (("batch", relative), (*plot, "--collection", 7, "--manifest", job)):
        failure = run(*command, "--resume", *runtime, cwd=root, code=2)
        assert str(partial) in failure.stderr and "after a remount" in failure.stderr, failure
        assert "new private manifest" in failure.stderr and "without --resume" in failure.stderr, failure
        assert "return to the original working directory and run " in failure.stderr, failure
        assert "To resume this job, run " not in failure.stderr, failure
    fresh = root / "new destination"
    fresh.mkdir()
    run("batch", manifest_row("restart.tsv", fresh.resolve()), *local)
    assert {path: digest(path) for path in protected} == protected
    partial.unlink()
    held.rename(partial)
    for failure in (failed_plot, failed_batch):
        assert str(scratch) in failure.stderr, failure
        args = retry(failure)
        for key, value in (("--devices", "cpu"), ("--construction", "external"), ("--temp-dir", str(scratch)),
                           ("--workers", "1"), ("--max-host-ram", "536870912"), ("--compute", "off")):
            assert args[args.index(key) + 1] == value, args
        subprocess.run(args, check=True, capture_output=True, timeout=180)
    assert set(directory.glob("*.gplot")) == {previous, target} and job.read_bytes() == saved
    assert digest(fresh / target.name) == digest(target)
    assert (digest(previous), previous.stat().st_mtime_ns) == before
    group, _, _, members, collection, memo = header(target)
    assert (group, members, collection, memo) == (row[5], 2, 7, row[6])
    verify(target)


def check_plot_membership_recovery(run, root, keys):
    enrollment = root / "resume enrollment"
    plain = ["plot", "-k", 18, *keys, "--devices", "cpu", "-M", "512M", "--compute-directory", enrollment, "--quiet"]
    shared = root / "local grouped recovery"
    local = [*plain, "-o", shared, "--group-members", 1, "--construction", "auto", "--compute", "off"]
    first = Path(run(*local, "-S", SEED).stdout.strip())
    first_job, = shared.glob("*.tsv")
    second = Path(run(*local, "-S", "bb" * 32).stdout.strip())
    second_job, = set(shared.glob("*.tsv")) - {first_job}
    saved_first = first_job.read_bytes()
    first_job.unlink()
    before = snapshot(shared)
    assert Path(run(*local, "-S", SEED, "--resume").stdout.strip()) == first
    assert first != second and first_job.read_bytes() == saved_first
    first_job.unlink()
    assert snapshot(shared) == before
    # A rebuilt manifest needs the actual publication name even if the
    # original minute has passed. A rename makes that difference deterministic.
    moved = first.rename(shared / "another publication.gplot")
    assert Path(run(*local, "-S", SEED, "--resume").stdout.strip()) == moved
    restored = first_job.read_bytes()
    assert restored == saved_first.replace(first.name.encode(), moved.name.encode())
    moved.rename(first)
    assert Path(run(*local, "-S", SEED, "--resume").stdout.strip()) == first
    assert first_job.read_bytes() == restored
    first_job.unlink()
    saved = second_job.read_bytes()
    local_header = b"# xchplot2 seed-scope local\n"
    assert local_header in saved
    second_job.write_bytes(saved.replace(local_header, b""))
    assert "restore the original manifest" in run(*local, "-S", SEED, "--resume", code=2).stderr
    assert not first_job.exists() and first.is_file() and second.is_file()
    originals = []
    for name, seed in (("unseeded", []), ("seeded", ["-S", SEED])):
        directory = root / ("ordinary " + name)
        args = [*plain, "-o", directory, *seed]
        output = Path(run(*args).stdout.strip())
        manifest, = directory.glob("*.tsv")
        originals.append((args, output, manifest))
    run("compute", "create", "--directory", enrollment, "--no-start", "--discovery", "off")
    for args, output, manifest in originals:
        before = snapshot(output.parent)
        for selection in ([], ["--group-members", 1, "--manifest", manifest, "--cpu-workers", 1]):
            assert Path(run(*args, "--resume", *selection).stdout.strip()) == output
            assert snapshot(output.parent) == before
        refused = run(*args, "--resume", "--workers", 1, code=2)
        assert "require a grouped manifest" in refused.stderr and snapshot(output.parent) == before
        expected, saved = digest(output), manifest.read_bytes()
        output.unlink()
        assert Path(run(*args, "--resume").stdout.strip()) == output
        assert digest(output) == expected and manifest.read_bytes() == saved

    args, ordinary, original_job = originals[-1]
    membership = json.loads(run("compute", "status", "--directory", enrollment, "--json").stdout)
    run("compute", "plotting", "remove-pool", membership["pool_id"], "--directory", enrollment)
    scoped = Path(run(*args, "--group-members", 1, "--construction", "auto").stdout.strip())
    assert scoped != ordinary
    scoped_job, = set(scoped.parent.glob("*.tsv")) - {original_job}
    before = snapshot(scoped.parent)
    for selection in ([], ["--group-members", 1], ["--construction", "auto"],
                      ["--group-members", 1, "--construction", "auto"]):
        assert "multiple matching jobs" in run(*args, *selection, "--resume", code=2).stderr
    assert snapshot(scoped.parent) == before
    for output, job in ((ordinary, original_job), (scoped, scoped_job)):
        for count in ([], ["--group-members", 1]):
            assert Path(run(*args, *count, "--manifest", job, "--resume").stdout.strip()) == output
            assert snapshot(scoped.parent) == before

    # Use the supplied seed after changing both executor and enrollment.
    another = ["--compute", "off", "--compute-directory", root / "absent enrollment"]
    expected = digest(scoped)
    scoped.unlink()
    assert Path(run(*args, *another, "--manifest", scoped_job, "--resume").stdout.strip()) == scoped
    assert digest(scoped) == expected
    before = snapshot(scoped.parent)
    run(*args, *another, "-S", "bb" * 32, "--manifest", scoped_job, "--resume", code=2)
    assert snapshot(scoped.parent) == before

    saved = scoped_job.read_text(encoding="utf-8")
    owner_header = next(line for line in saved.splitlines() if line.startswith("# xchplot2 seed-owner-hex "))
    scoped_job.write_text(saved.replace(owner_header, "# xchplot2 seed-owner-hex 7374616c65"), encoding="utf-8")
    before = snapshot(scoped.parent)
    for recovery in ([], ["--resume"]):
        run(*args, "--group-members", 1, "--construction", "auto", "--manifest", scoped_job, *recovery, code=2)
        assert snapshot(scoped.parent) == before

    # Older scoped jobs have no owner comment. The original setup or the
    # manifest itself can establish their identities when running locally.
    scoped_job.write_text("".join(line for line in saved.splitlines(keepends=True)
                                  if not line.startswith("# xchplot2 seed-owner-hex ")), encoding="utf-8")
    assert Path(run(*args, "--compute", "off", "--manifest", scoped_job, "--resume").stdout.strip()) == scoped
    assert Path(run(*plain, "-o", scoped.parent, *another, "--manifest", scoped_job, "--resume").stdout.strip()) == scoped
    assert digest(scoped) == expected
    print("PASS saved plot identity across enrollment, storage owners and executors", flush=True)


def check_physical_plot_paths(run, root, keys):
    physical, lexical = root / "physical parent", root / "lexical parent"
    (physical / "child").mkdir(parents=True)
    lexical.mkdir()
    link = lexical / "link"
    if os.name == "nt":
        # Directory junctions work for an ordinary Windows account.
        subprocess.run(["cmd.exe", "/d", "/c", "mklink", "/J", "link", r"..\physical parent\child"],
                       cwd=lexical, check=True, capture_output=True)
    else:
        link.symlink_to(physical / "child", target_is_directory=True)
    parent = link / ".."
    expected, other = (physical, lexical) if parent.samefile(physical) else (lexical, physical)
    assert parent.samefile(expected)
    runtime = ["--compute", "off", "--devices", "cpu", "-M", "512M", "--quiet"]
    for fmt, grouped, suffix in (("gplot-v2", [], ""), ("gplot-v2-grouped", ["--construction", "auto"], " 1")):
        dest = parent / fmt
        path = Path(run("plot", "-k", 18, *keys, "-S", SEED, "-o", dest, *grouped, *runtime).stdout.strip())
        assert (expected / fmt / path.name).is_file() and not (other / fmt).exists()
        group, k, strength, _, collection, memo = header(path)
        manifest = root / (fmt + ".tsv")
        manifest.write_text(f'{k} {strength} 0 {collection} {fmt} {group} "{memo}" '
                            f'{json.dumps(str(dest), ensure_ascii=False)} "batch.gplot"{suffix}\n', encoding="utf-8")
        run("batch", manifest, *runtime)
        assert digest(expected / fmt / "batch.gplot") == digest(path) and not (other / fmt).exists()
    job = expected / "farm"
    job.mkdir()
    options = ["-k", 18, "--group-members", 1, "--max-groups", 1, "--max-total-members", 1,
               "--capacity-bytes", "32M", "--headroom-bytes", 0]
    review = json.loads(run("plan", parent / "farm", *options, "--json").stdout)
    assert [entry["directory"] for entry in review["destinations"]] == [str(job)]
    run("fill", "--directory-only", parent / "farm", *options, *keys, "-S", SEED, *runtime, "-j", 1, "--window-bytes", "64K")
    assert len(list(job.glob("*.gplot"))) == 1 and not (other / "farm").exists()
    moved = expected / "moved farm"
    job.rename(moved)
    relocation = json.loads(run("plan", "--relocate", parent / "farm", moved, "--json").stdout)
    assert relocation["feasible"] and relocation["destinations"][0]["directory"] == str(moved)
    if os.name == "nt":
        return
    (lexical / "file").touch()
    (lexical / "dangling").symlink_to(lexical / "offline", target_is_directory=True)
    for name in ("file", "dangling", "missing"):
        invalid = lexical / name / ".." / "uncreated"
        run("plot", "-k", 18, *keys, "-S", SEED, "-o", invalid, *runtime, code=2)
        run("plan", moved, "--exclude-destination", invalid, "--json", code=2)
        run("plan", "--relocate", lexical / name / ".." / "farm", moved, "--json", code=2)
        assert not (lexical / "uncreated").exists()
    copied = expected / "copied farm"
    moved.rename(job)
    binding = job / ".xchplot2" / "grow-farm.directory"
    if sys.platform == "linux" and binding.parent.is_dir() and not binding.exists():
        # A farm relocated from owner-only FAT onto a native filesystem keeps
        # its bound marker. Use the identity from its completed durable grant.
        progress = farming_plan_rows(private_record(job, "grow-farm.progress").read_bytes())
        assert progress[0] == b"ordinary-group-farming-progress-v2\n"
        _, _, identity, _ = shlex.split(progress[2].decode("ascii"))
        binding.write_text(f"native {identity}\n{identity}", encoding="ascii")
        binding.chmod(0o600)
        run("fill", job, "-r", *runtime)
    shutil.copytree(job, copied)
    group, = copied.glob("*.gplot")
    original = digest(group)
    run("fill", "-r", "--relocate", job, copied, *runtime, code=2)
    job.rename(moved)
    run("fill", copied, "-r", *runtime, code=2)
    copied_binding = copied / ".xchplot2" / "grow-farm.directory"
    if copied_binding.is_file():
        prior = copied_binding.read_bytes()
        run("fill", copied, "-r", "--relocate", job, copied, *runtime, point="farm-plan-all-staged", code=86)
        assert copied_binding.read_bytes() == prior and digest(group) == original
        assert private_record(copied, "grow-farm.plan.next").is_file()
    run("fill", copied, "-r", "--relocate", job, copied, *runtime)
    run("fill", copied, "-r", *runtime)
    assert digest(group) == original


def check_plot_collection_set(run, verify, root):
    destination = root / "manual sets"
    args = ["-k", 18, "-f", FARMER, "--pool-ph", POOL, "--devices", "cpu", "--compute", "off",
            "--group-members", 2, "--workers", 2, "--max-host-ram", "512M", "-o", destination]
    named = [*args, "--collection-set", "drive-A"]
    first = run("plot", *named, "-n", 2, "--collection", 254)
    second = run("plot", *named)
    files = [Path(line) for line in (first.stdout + second.stdout).splitlines()]
    rows = [header(path) for path in files]
    assert len({row[0] for row in rows}) == len({row[-1] for row in rows}) == 1
    assert [row[4] for row in rows] == [254, 255, 0]
    for path in files:
        verify(path)
    before = [digest(path) for path in files]
    run("plot", *named, "--resume")
    assert "already reserved" in run("plot", *named, "--collection", 255, code=2).stderr
    assert "different keys" in run("plot", *named, "-s", 3, code=2).stderr
    run("plot", *named, "--seed", SEED, code=1)
    run("plot", *named, "-n", 257, code=1)
    run("plot", *args, "--collection-set", "../bad", code=2)
    # A lost tail must not rewind --resume or release its collection even
    # if the published plots have already moved to a different machine.
    job = Path(re.search(r"saved job: (.*?\.tsv) \(", second.stderr)[1])
    original = job.read_bytes()
    reservation = job.with_suffix(".reservation")
    if os.name != "nt":
        assert not reservation.stat().st_mode & 0o077
        reservation.chmod(0o640)
        try:
            exposed = run("plot", *named, "--resume", code=2)
            assert str(reservation) in exposed.stderr and "--manifest FILE" not in exposed.stderr
        finally:
            reservation.chmod(0o600)
    job.rename(job.with_suffix(".aside"))
    resumed = run("plot", *named, "--resume")
    assert "Restored missing job manifest" in resumed.stderr and Path(resumed.stdout.strip()) == files[-1]
    assert job.read_bytes() == original
    older = job.with_name("job-0.tsv")
    intact = older.read_bytes()
    cut = b"".join(intact.splitlines(keepends=True)[:-1])
    older.write_bytes(cut)
    failed = run("plot", *named, code=2)
    assert "Move that manifest aside" in failed.stderr and older.read_bytes() == cut
    incomplete = run("batch", older, "--resume", "--devices", "cpu", code=(1, 2))
    assert "incomplete collection manifest" in incomplete.stderr
    older.rename(older.with_suffix(".aside"))
    run("plot", *named, "--resume")
    assert older.read_bytes() == intact
    receipt = reservation.read_bytes()
    reservation.write_bytes(receipt[:-1])
    assert "Restore the original" in run("plot", *named, code=2).stderr
    reservation.write_bytes(receipt)
    # Rolling back both records cannot hide a header in the selected tree.
    job.rename(job.with_suffix(".saved"))
    reservation.rename(job.with_suffix(".sealed"))
    nested = destination / ".xchplot2-farm"
    nested.mkdir()
    renamed = files[-1].rename(nested / "moved.gplot")
    assert "already in use" in run("plot", *named, code=2).stderr
    if os.name == "nt":
        # The shared identity still occupies the missing collection even
        # when a writer prevents a pin or the group signature is damaged.
        with renamed.open("r+b") as stream:
            assert "collection 0 is already in use" in run("plot", *named, code=2).stderr
            stream.write(b"pos2")
            stream.flush()
            assert "collection 0 is already in use" in run("plot", *named, code=2).stderr
            stream.seek(0)
            stream.write(b"PoS2")
    renamed.rename(files[-1])
    job.with_suffix(".saved").rename(job)
    job.with_suffix(".sealed").rename(reservation)
    # An upgraded installation must not seal a truncated older manifest
    # before matching its contents against the existing plots.
    seal = older.with_suffix(".reservation")
    seal.unlink()
    legacy = [line for line in intact.splitlines(keepends=True) if not line.startswith(b"# xchplot2 collection-rows")]
    older.write_bytes(b"".join(legacy[:-1]))
    assert "already in use" in run("plot", *named, code=2).stderr and not seal.exists()
    older.write_bytes(b"".join(legacy))
    run("plot", *named, "--resume")
    assert seal.is_file() and older.read_bytes() == b"".join(legacy)
    assert before == [digest(path) for path in files]
    fourth = header(Path(run("plot", *args, "--collection-set", "drive-a").stdout.strip()))
    assert fourth[0] == rows[0][0] and fourth[4] == 1
    separate = header(Path(run("plot", *args, "--collection-set", "drive-B").stdout.strip()))
    assert separate[0] != rows[0][0] and separate[4] == 0
    if os.name == "nt":
        # An active writer on collection 254 blocks neither another
        # collection in this set nor the same number in another group.
        with files[0].open("r+b"):
            run("plot", *named, "--resume")
            run("plot", *args, "--collection-set", "drive-B", "--resume")
    print("PASS manual collection sets, wrap, distinct keys, collision refusal and resume", flush=True)


def check_plot_nft_inputs(run, verify, root):
    # Chia RewardPuzzle for a synthetic launcher ID of 32 0x11 bytes, encoded by Chia's encode_puzzle_hash.
    puzzle = "c85791d51a3f0e0d8905f8157f6b2155378cdbad47946e58c51f45825a0745a2"
    address = "xch1epter4g68u8qmzg9lq2h76ep25mcekadg72xukx9razcyks8gk3qaq3mw4"
    testnet = "txch1epter4g68u8qmzg9lq2h76ep25mcekadg72xukx9razcyks8gk3qs8kd0x"
    for command in ("plot", "fill"):
        for option in ("--help", "--help-all"):
            help_text = run(command, option).stdout
            assert "v2 Plot NFT" in help_text and "v1 or v2" not in help_text and "chia plotnft inspect -i" in help_text
            assert "legacy tests only" in help_text and "-p POOL_KEY" not in help_text
            assert "testnet11" in help_text and "will not be valid on Chia mainnet" in help_text
    options = ["-k", 18, "-f", FARMER, "--seed", SEED, "--devices", "cpu", "--compute", "off",
               "--workers", 2, "--max-host-ram", "512M", "--quiet"]
    plots = []
    for flag, value in (("-c", address), ("--pool-contract-address", testnet),
                        ("--pool-ph", puzzle), ("--pool-ph", "0x" + puzzle)):
        output = root / f"plot nft {len(plots)}"
        result = run("plot", *options, flag, value, "-o", output)
        check_quiet_plot_warning(result, "plot")
        assert "WARNING" not in result.stdout
        plot = Path(result.stdout.strip())
        assert header(plot)[-1].startswith(puzzle)
        plots.append(digest(plot))
    assert len(set(plots)) == 1
    verify(plot)
    og_job = root / "legacy OG test.tsv"
    og = run("plot", *options, "-p", FARMER, "-o", root / "legacy OG test", "--manifest", og_job)
    replay = run("batch", og_job, "--resume", "--devices", "cpu", "--quiet")
    for result in (og, replay):
        assert "OG pool keys are for legacy tests only" in result.stderr and "v2 Plot NFT" in result.stderr
    # The same launcher with Chia's v1 puzzle, a 3600-second delay and 32 0x22 bytes as the delayed hash.
    legacy_hash = "bb39c91aa00797c87ec5e4712bbe688d454b039690e3c26bb23aacf96eb52528"
    legacy_address = "txch1hvuujx4qq7tuslk9u3cjh0ng34z5kqukjr3uy6aj82k0jm44y55qpataw7"
    legacy = Path(run("plot", *options, "-c", legacy_address, "-o", root / "v1 testnet").stdout.strip())
    assert header(legacy)[-1].startswith(legacy_hash) and digest(legacy) != plots[0]
    verify(legacy)
    config = root / "plot nft.toml"
    config.write_text(f'[fill]\npool-ph = "0x{puzzle}"\n', encoding="utf-8")
    job = root / "plot nft fill"
    job.mkdir()
    filled = run("fill", "--directory-only", job, *options, "--config", config, "--max-total-members", 1)
    check_quiet_plot_warning(filled, "fill")
    published, = job.glob("*.gplot")
    assert header(published)[-1].startswith(puzzle)
    before = digest(published)
    run("fill", job, "--compute", "off", "-c", address)
    assert digest(published) == before
    for malformed in ("0x" + puzzle[:-2], "0x0x" + puzzle, "0x" + puzzle[:-1] + "z"):
        run("plot", *options, "--pool-ph", malformed, "-o", root / "bad pool hash", code=(1, 2))
    assert not list((root / "bad pool hash").glob("*.gplot"))


def check(binary, root, reference=None, suite="all"):
    counter = 0

    def command(*args):
        return [str(binary), str(args[0]), "--config", os.devnull, *map(str, args[1:])]

    def run(*args, code=0, point=None, input=None, cwd=None, timeout=180, environment=None):
        nonlocal counter
        env = dict(os.environ)
        if environment:
            env.update(environment)
        env.pop("XCHPLOT2_GROW_FAILPOINT", None)
        if point:
            env["XCHPLOT2_GROW_FAILPOINT"] = point
        result = subprocess.run(command(*args), capture_output=True, text=True, encoding="utf-8", env=env,
                                input=input, cwd=cwd, timeout=timeout)
        counter += 1
        (root / f"{counter:03d}.log").write_text(result.stdout + result.stderr, encoding="utf-8")
        assert SEED not in result.stdout + result.stderr, "private seed exposed in diagnostics"
        assert result.returncode in ((code,) if isinstance(code, int) else code), (args, result.returncode, result.stdout, result.stderr)
        return result

    def verify(path):
        result = run("verify", path, "--full", "--trials", 100)
        found = re.search(r"(\d+) full proofs validated", (result.stdout + result.stderr).lower())
        assert found and int(found[1]) > 0, result

    if suite == "farm":
        check_farm(run, command, verify, root)
        return

    check_plot_collection_set(run, verify, root)
    check_plot_nft_inputs(run, verify, root)
    check_farm_exports(run, root)
    keys = ["-f", FARMER, "--pool-ph", POOL]
    check_physical_plot_paths(run, root, keys)
    construction = ["-d", "cpu", "-M", "512M", "-j", 2,
                    "--window-bytes", "64K", "--checkpoint-bytes", "64K",
                    "--capacity-bytes", "64M", "--headroom-bytes", 0]
    forecast_cache = root / "forecast cache"
    forecast_env = {("LOCALAPPDATA" if os.name == "nt" else "XDG_CACHE_HOME"): str(forecast_cache)}
    forecast_args = ["--compute", "off", *construction, "-k", 18, "--group-members", 1]
    config_preview = root / "config preview"
    config_preview.mkdir()
    settings = root / "preview.toml"
    preview = ["fill", config_preview, "--plan-only", *keys, "--max-groups", 1,
               "--max-total-members", 1, *forecast_args, "--json", "--config", settings]
    settings.write_text("", encoding="utf-8")
    run(*preview)
    assert not list(config_preview.iterdir())
    for malformed, reason in ((f"[fill]\nharvester-log={json.dumps(str(config_preview), ensure_ascii=False)}", "two separate paths"),
                              ("[fill]\nrelocate=old\nplan-only=true", "two separate paths"),
                              ("[verify]\nfull=possibly", "boolean"), ("[plot]\ngroupp-members=1", "unknown configuration option")):
        settings.write_text(malformed, encoding="utf-8")
        result = run(*preview, code=1)
        assert str(settings) in result.stderr and reason in result.stderr and not list(config_preview.iterdir()), result
    def forecast_rows(*args):
        return [json.loads(line) for line in run(*args, "--json", environment=forecast_env).stdout.splitlines() if line.startswith("{")]
    for attempt in range(3):
        directory = root / f"forecast {attempt}"
        directory.mkdir()
        limits = ["--max-groups", 2, "--max-total-members", 2]
        normal = forecast_rows("plan", directory, *forecast_args, *limits)[0]
        preview = normal["completion_forecast"]
        assert "hardware_comparison" not in normal and "observed_configurations" not in normal
        assert "observed_ram_changes" not in normal
        assert "observed_thread_changes" not in normal
        assert "observed_scratch_changes" not in normal
        compared = forecast_rows("plan", directory, *forecast_args, *limits, "--compare")[0]
        comparison = compared["hardware_comparison"]
        profiles = compared["observed_configurations"]
        assert not compared["observed_ram_changes"], "one RAM limit cannot establish the benefit of a second limit"
        assert not compared["observed_thread_changes"], "one CPU allowance cannot establish the benefit of a second limit"
        assert not compared["observed_scratch_changes"], "an unused scratch offer cannot establish a time saving"
        if attempt:
            assert len(profiles) == 1 and profiles[0]["samples"] == attempt, profiles
            assert profiles[0]["cpu_threads"] == 2 and profiles[0]["active_destinations"] == 1
            assert 0 < profiles[0]["seconds_per_member_low"] <= profiles[0]["seconds_per_member_high"]
            smaller = ["384M" if value == "512M" else value for value in forecast_args]
            changed = forecast_rows("plan", directory, *smaller, *limits, "--compare")[0]
            assert changed["observed_configurations"] == profiles and changed["hardware_comparison"] is None, changed
            assert not changed["observed_ram_changes"], "untested limits should not get time savings"
            assert comparison["samples"] == attempt and comparison["minimum_seconds_per_member"] > 0, comparison
            assert comparison["minimum_seconds_per_member_high"] >= comparison["minimum_seconds_per_member"]
            assert comparison["double_capacity"] and all(
                0 < option["minimum_seconds_per_member"] <= comparison["minimum_seconds_per_member"]
                for option in comparison["double_capacity"]), comparison
            for option in comparison["double_capacity"]:
                assert option["minimum_seconds_per_member"] <= option["minimum_seconds_per_member_high"] <= comparison["minimum_seconds_per_member_high"]
                if "seconds_saved_low" in option:
                    assert 0 <= option["seconds_saved_low"] <= option["seconds_saved_high"]
                    assert 0 <= option["percent_saved_low"] <= option["percent_saved_high"] <= 50
                    assert 0 < option["estimated_seconds_low"] <= option["estimated_seconds_high"]
            comparison_text = run("plan", directory, *forecast_args, *limits, "--compare", environment=forecast_env).stdout
            assert "matching fill" in comparison_text and "Double generation and delivery" in comparison_text, comparison_text
            assert "Estimated completion" in comparison_text and "local time if started now" in comparison_text
            paced = forecast_rows("fill", "--plan-only", directory, *forecast_args, *limits, "--pace", "1/day")[0]
            assert paced["completion_forecast"]["paced"] and not preview["paced"]
            assert paced["completion_forecast"]["estimated_completion_local"] is None
        else:
            assert comparison is None and not profiles
        # The second invocation may start in a different minute.
        equivalent = forecast_rows("fill", "--plan-only", directory, *forecast_args, *limits)[0]["completion_forecast"]
        for estimate in (preview, equivalent):
            finish = estimate.pop("estimated_completion_local")
            if attempt:
                assert re.fullmatch(r"\d{4}-\d{2}-\d{2} \d{2}:\d{2}", finish)
            else:
                assert finish is None
        assert equivalent == preview
        assert preview["remaining_members"] == preview["remaining_member_limit"] == 2
        if attempt == 0:
            assert preview["seconds"] is None and not forecast_cache.exists()
        else:
            assert preview["source"] == "previous-fills" and preview["seconds_per_durable_member"] > 0
            assert preview["construction_history"]["auto"]["samples"] == attempt
        if attempt == 2:
            assert 0 < preview["seconds_low"] <= preview["seconds"] <= preview["seconds_high"]
            longer = forecast_rows("plan", directory, *forecast_args, "--max-groups", 4, "--max-total-members", 4)
            assert longer[0]["completion_forecast"]["source"] == "previous-fills-scaled-by-member-count"
            paced = root / "paced forecast"
            paced.mkdir()
            finished = forecast_rows("fill", "--directory-only", paced, *keys, *forecast_args, *limits, "--pace", "2/s")[-1]
            assert finished["new_durable_members"] == 2
            assert finished["plan_comparison"] is None and finished["schedule_comparison"] is None, finished
            after = forecast_rows("plan", directory, *forecast_args, *limits, "--compare")[0]
            assert after["hardware_comparison"]["samples"] == attempt
            assert after["observed_configurations"] == profiles
            assert after["completion_forecast"]["construction_history"]["auto"]["samples"] == attempt
            # Keep the equipment profile but remove this fixture's short-lived
            # timings. A fair comparison requires an identifiable controller.
            recent, = forecast_cache.rglob("fill-v1")
            held = recent.with_suffix(".held")
            recent.rename(held)
            try:
                older = forecast_rows("plan", directory, *forecast_args, *limits)[0]["completion_forecast"]
                assert not older["construction_history"]["auto"]["samples"] and not older["faster_observed_policy"]
                if preview["local_hardware_history"]["samples"] == attempt:
                    assert older["source"] == "local-hardware-history" and older["seconds_low"] > 0, older
                    assert older["seconds_low"] <= older["seconds"] <= older["seconds_high"]
                else:
                    assert older["seconds"] is None
                cold = forecast_rows("plan", directory, *smaller, *limits)[0]["completion_forecast"]
                assert cold["seconds"] is None and not cold["local_hardware_history"]["samples"]
                assert not recent.exists(), "a hardware estimate rewrote the short-term timing cache"
            finally:
                held.rename(recent)
            break
        finished = forecast_rows("fill", "--directory-only", directory, *keys, *forecast_args, *limits)[-1]
        assert finished["new_durable_members"] == 2 and finished["completion_forecast"]["seconds"] == 0
        resumed = forecast_rows("fill", "--resume", directory, *forecast_args)[-1]
        assert resumed["new_durable_members"] == 0 and resumed["inherited_members"] == 2
        complete = run("plan", directory, *forecast_args, "--compare", "--no-tui", environment=forecast_env).stdout
        assert "No additional members are needed" in complete and "Complete a fill" not in complete
    for subcommand in [("plan",), ("plot",), ("fill",), ("status",), ("pause",), ("drain",), ("resume",), ("retire",), ("grow",), ("batch",),
                       ("bench",), ("test",), ("doctor",), ("verify",), ("devices",), ("parity-check",), ("completions",),
                       ("compute",), ("compute", "broker"), ("compute", "join"),
                       *(("compute", command) for command in ("create", "invite", "leave", "plotting", "configure", "status"))]:
        assert "Usage:" in run(*subcommand, "--help").stdout + (root / f"{counter:03d}.log").read_text(encoding="utf-8")

    devices = run("devices").stdout
    assert "Host CPU plotter" in devices and "backend=" not in devices
    gpu_rows = [line for line in devices.splitlines() if "MiB VRAM" in line]
    for row in gpu_rows:
        ordinal = re.match(r"\s*\[(\d+)\]", row)
        selector = re.search(r"--devices gpu(\d+)\b", row)
        assert ordinal and selector and ordinal[1] == selector[1], row
    assert ("System monitors can number GPUs differently" in devices) == (len(gpu_rows) > 1)
    cpu_devices = [line for line in run("devices", "-v").stdout.splitlines() if "Host CPU plotter" in line]
    assert cpu_devices and all("backend=native" in line for line in cpu_devices)
    run("bench", "-k", 18, "-n", 1, "--devices", "cpu", "--pipeline-plot", "--check-vram", "on",
        "-o", root, code=2)
    quiet_devices = run("devices", "-q").stdout
    assert "Host CPU plotter" in quiet_devices and "Visible devices" not in quiet_devices
    run("devices", "-q", "-v", code=1)

    # A structural legacy header is sufficient for inventory, but is not a
    # complete proof fixture. Opaque entries stay visible and protected.
    inventory_root = root / "existing farm"
    (inventory_root / "nested").mkdir(parents=True)
    legacy = (b"Proof of Space Plot" + bytes.fromhex("12" * 32) + bytes([18]) +
              struct.pack(">H", 4) + b"v1.0" + struct.pack(">H", 112) +
              bytes.fromhex(POOL) + bytes.fromhex(FARMER) + bytes.fromhex("9a" * 32))
    first_table = len(legacy) + 80
    legacy += b"".join(struct.pack(">Q", first_table + 8 * i) for i in range(10)) + bytes(128)
    (inventory_root / "legacy with spaces.plot").write_bytes(legacy)
    (inventory_root / "nested" / "unknown.plot2").write_bytes(b"unknown container")
    for name in (".xchplot2-work-42", ".xchplot2-index-1rJ2k3"):
        private = inventory_root / name
        private.mkdir()
        (private / "private.plot").write_bytes(legacy)
    inventory_before = snapshot(inventory_root)
    inventory_file = root / "inventory.plan"
    inventory_text = run("plan", "--inventory", inventory_root, "-M", "128M",
                         "--farm-adapter-timeout-ms", 120000,
                         "--save-plan", inventory_file, "--json").stdout
    catalog = json.loads(inventory_text)
    assert catalog["kind"] == "farm-inventory" and catalog["complete"]
    assert len(catalog["roots"]) == 1 and len(catalog["plots"]) == 2
    entries = {entry["relative_path"]: entry for entry in catalog["plots"]}
    assert entries["legacy with spaces.plot"]["header_validated"]
    assert entries["legacy with spaces.plot"]["algorithm"] == "pos1"
    assert entries["nested/unknown.plot2"]["status"] == "protected"
    assert all(entry["workload_id"] for entry in entries.values())
    assert all(not resource["capacity_known"] for resource in catalog["farm_resources"]["resources"])
    assert all(workload["cost"] == "unknown" for workload in catalog["farm_resources"]["workloads"])
    preparation = catalog["resource_preparation"]
    assert preparation["assessment_required"] and preparation["missing"]
    assert {fact["path"] for fact in preparation["facts"] if fact["basis"] == "observed"} >= {
        "local.logical_cpus", "local.available_memory_bytes"}
    assert any(item["path"] == "farm_resources.native.cohorts" for item in preparation["missing"])
    assert catalog["farm_resources"]["native"]["source_resources"]
    assert not catalog["farm_resources"]["native"]["output_resources"]
    assert all(workload["decoder"] == "unknown" for workload in catalog["farm_resources"]["workloads"])
    assert "9a" * 32 not in inventory_text and json.loads(inventory_file.read_text(encoding="utf-8")) == catalog
    # Resource-only inputs and whole inventories both reuse exact declarations;
    # diagnostic OS snapshots never replace capacities or cost flags.
    declared_resources = json.loads(json.dumps(catalog["farm_resources"]))
    declared_resources["source"] = "operator-declared-test-scope"
    declared_resources["resources"][0]["capacity"] = 7
    declared_resources["resources"][0]["capacity_known"] = True
    resource_file = root / "declared-resources.json"
    resource_file.write_text(json.dumps(declared_resources), encoding="utf-8")
    reused_file = root / "reused-inventory.plan"
    reused = json.loads(run("plan", "--inventory", inventory_root, "-M", "128M",
                            "--harvester", resource_file, "--save-plan", reused_file, "--json").stdout)
    assert reused["farm_resources"] == declared_resources
    assert any(fact["path"] == "farm_resources" and fact["basis"] == "declared"
               for fact in reused["resource_preparation"]["facts"])
    reused_again = json.loads(run("plan", "--inventory", inventory_root, "-M", "128M",
                                  "--harvester", reused_file, "--json").stdout)
    assert reused_again["farm_resources"] == declared_resources and reused_again["resource_preparation"]["missing"]
    saved_inventory = inventory_file.read_bytes(), inventory_file.stat().st_mtime_ns
    run("plan", "--inventory", inventory_root, "--save-plan", inventory_file, code=2)
    assert (inventory_file.read_bytes(), inventory_file.stat().st_mtime_ns) == saved_inventory
    assert not run("plan", "--inventory", inventory_root, "--quiet").stdout
    run("plan", "--inventory", code=2)
    run("fill", "--inventory", inventory_root, code=2)
    run("plan", "--inventory", inventory_root, "--metadata-only", code=2)
    for timeout in (0, 3600001):
        run("plan", "--inventory", inventory_root, "--farm-adapter-timeout-ms", timeout, code=2)
    run("plan", "--inventory", inventory_root, "--farm-adapter-timeout-ms", code=2)
    assert not run("plan", "--inventory", inventory_root, "--farm-adapter-timeout-ms", 3600000, "--quiet").stdout
    unrelated = run("plan", inventory_root, "--farm-adapter-timeout-ms", 120000, code=2)
    assert "requires inventory" in unrelated.stdout + unrelated.stderr
    run("grow", inventory_root / "legacy with spaces.plot", "--farm-adapter-timeout-ms", 120000, code=2)
    for mode in ("--status", "--metadata-only", "--calibrate"):
        run("plan", mode, inventory_file, "--farm-adapter-timeout-ms", 120000, code=2)
    program = "xchplot2-cuda" if Path(binary).name == "xchplot2-cuda" else "xchplot2"
    (root / "pool-index.json").write_text("[]", encoding="utf-8")
    for shell in ("bash", "zsh", "fish"):
        completions = run("completions", shell).stdout
        assert "farm-adapter-timeout-ms" in completions
        prefix = "-l " if shell == "fish" else "--"
        assert all(prefix + name in completions for name in ("directory-only", "no-directory-only", "no-resume", "no-incremental",
            "idle-only", "no-idle-only", "scratch-write-limit", "replot-objective", "web", "web-dir", "compare"))
        if shell == "bash" and os.name != "nt" and shutil.which("bash"):
            assert f"complete -F _{program} {program}\n" in completions
            complete = completions + r'''
COMP_WORDS=(xchplot2 "$@")
COMP_CWORD=$#
_xchplot2
printf '%s\n' "${COMPREPLY[@]}"
'''.replace("xchplot2", program)
            for words, expected in ((["doctor", "--no-liv"], ["--no-live"]),
                                    (["doctor", "--inspe"], ["--inspect"]),
                                    (["doctor", "--compute-di"], ["--compute-directory"]),
                                    (["status", "--from-p"], ["--from-plan"]),
                                    (["pause", "--from-p"], ["--from-plan"]),
                                    (["drain", "--from-p"], ["--from-plan"]),
                                    (["resume", "--from-p"], ["--from-plan"]),
                                    (["retire", "--from-p"], []),
                                    (["retire", "--destina"], ["--destination"]),
                                    (["resume", "--exclude-d"], ["--exclude-destination"]),
                                    (["pause", "--exclude-d"], []),
                                    (["pause", "--replot"], []),
                                    (["verify", "--no-inc"], ["--no-incremental"]),
                                    (["market", "earn", "--devices", "gpu0"], ["gpu0"]),
                                    (["market", "estimate", "-d", "gpu1"], ["gpu1"]),
                                    (["market", "find", "--directory", "pool-ind"], ["pool-index.json"]),
                                    (["market", "save", "nearby", "--directory", "pool-ind"], ["pool-index.json"]),
                                    (["compute", "discover", "--directory", "pool-ind"], []),
                                    (["compute", "join", "--dev"], ["--device"]),
                                    (["compute", "join", "--farmer"], []),
                                    (["compute", "join", "--offer-backend", "gp"], ["gpu"]),
                                    (["compute", "join", "--harvester", "lo"], ["local"]),
                                    (["compute", "join", "--harvester", "of"], []),
                                    (["compute", "join", "--harvester", "pool-ind"], []),
                                    (["plan", "--harvester", "of"], ["off"]),
                                    (["fill", "--harvester", "pool-ind"], ["pool-index.json"]),
                                    (["plan", "--directory-o"], ["--directory-only"]),
                                    (["plan", "--no-res"], ["--no-resume"]),
                                    (["plan", "--scratch-write-limit", "0"], ["0"]),
                                    (["bench", "--devices", "gpu0"], ["gpu0"]),
                                    (["bench", "--cpu-workers", "ma"], ["max"]),
                                    (["bench", "--comp"], ["--compute-only"]),
                                    (["bench", "--replot"], []),
                                    (["fill", "--cpu-w"], []),
                                    (["fill", "--work"], ["--workers"]),
                                    (["fill", "--status", "--web-d"], ["--web-dir"]),
                                    (["fill", "--directory-only", "plots", "--no-res"], ["--no-resume"]),
                                    (["fill", "--scratch-write-limit", "un"], ["unlimited"]),
                                    (["fill", "--no-directory-o"], ["--no-directory-only"]),
                                    (["fill", "--directory-only", "--", "--directory-o"], [])):
                answer = subprocess.run(["bash", "-s", "--", *words], input=complete, cwd=root,
                                        text=True, capture_output=True, check=True, timeout=5)
                assert answer.stdout.split() == expected, (words, answer.stdout)
        if shell == "fish":
            assert not re.search(r" -[ls]\s+(?:-|$)", completions, re.MULTILINE), "fish completion has an unnamed option"
            if os.name != "nt" and shutil.which("fish"):
                for words, expected in (("market find --directory pool-ind", ["pool-index.json"]),
                                        ("status --from-p", ["--from-plan"]),
                                        ("resume --from-p", ["--from-plan"]),
                                        ("drain --from-p", ["--from-plan"]),
                                        ("retire --from-p", []),
                                        ("compute pause --from-p", []),
                                        ("compute discover --directory pool-ind", []),
                                        ("compute join --harvester lo", ["local"]),
                                        ("compute join --harvester pool-ind", [])):
                    answer = subprocess.run(["fish", "--no-config", "-c",
                                             'set -g fish_complete_path; source -; complete -C "$argv[1]"',
                                             f"{program} {words}"], input=completions, cwd=root,
                                            text=True, capture_output=True, check=True, timeout=5)
                    assert [line.split("\t")[0] for line in answer.stdout.splitlines()] == expected, (words, answer.stdout)
        if shell == "zsh" and os.name != "nt" and shutil.which("zsh"):
            subprocess.run(["zsh", "-fn"], input=completions, cwd=root, text=True, check=True, timeout=5)
    unprojected = root / "unprojected-migration.plan"
    run("plan", inventory_root, "--replot", inventory_file, "--save-plan", unprojected,
        "--compute", "off", code=2)
    assert not unprojected.exists() and snapshot(inventory_root) == inventory_before
    print("PASS public farm inventory, observed preparation, exact declaration reuse and read-only migration rejection", flush=True)

    # Small synthetic plots exercise reporting, not farming performance.
    bench_dir = root / "benchmark"
    bench_dir.mkdir()
    bench = ["bench", "-k", 18, "-n", 1, "--warmup", 0, "-d", available_cpu_node(devices), "--cpu-workers", 1,
             "-o", bench_dir, "--target-size", "0.01", "--json"]
    measured = run(*bench)
    detailed = run(*bench, "-v", "--no-progress", "--max-vram", "1GiB")
    quiet = run(*bench, "-q", "--progress")
    reports = [json.loads(result.stdout) for result in (measured, detailed, quiet)]
    assert [report["max_vram_bytes"] for report in reports] == [None, 1 << 30, None]
    assert f"{reports[0]['gpu_build']} build, k18 strength 2" in detailed.stderr
    assert "without group assembly" in detailed.stderr and "pipeline: cpu" in detailed.stderr
    assert re.search(r"Estimated space for 1 plot before compression: 1\.\d+ MiB", detailed.stderr), detailed.stderr
    assert "Estimated space for" not in measured.stderr
    assert all(report.keys() == reports[0].keys() for report in reports)
    assert all(report["passes"][0].keys() == reports[0]["passes"][0].keys() for report in reports)
    for report in reports:
        assert report["gpu_build"] in ("cuda", "sycl")
        assert report["plot_format"] == "pos2-1.0"
        times = report["passes"][0]["workers"][0]["stage_seconds_per_plot"]
        assert times["generation"] > 0 and times["compression"] > 0 and times["output_slot_wait"] == 0, times
        assert times["transfer_wait"] == 0, times
        writer = times["export_sort"] + times["compression"] + times["publication"]
        assert abs(writer - times["writer"]) <= writer * 0.00002, times
        total = times["generation"] + times["writer"]
        assert abs(total - times["modeled_minimum"]) <= total * 0.00002, times
        model = report["passes"][0]["modeled_seconds_per_plot"]
        assert abs(model["baseline"] - total) <= total * 0.00002, model
        for stage in ("generation", "export_sort", "compression", "publication"):
            expected = total - times[stage] / 2
            assert abs(model[f"double_{stage}"] - expected) <= total * 0.00002, model
    assert "twice the speed" in detailed.stderr and "twice the speed" not in measured.stderr
    assert "sequential" in detailed.stderr and "sequential" not in measured.stderr
    assert "progress:" not in measured.stderr and "per-plot spread:" not in measured.stderr
    assert "per-plot spread:" in detailed.stderr and "progress:" not in detailed.stderr
    assert "progress:" in quiet.stderr and "steady-state:" in quiet.stderr and "warmup:" not in quiet.stderr
    assert all("test-only" in result.stderr and "test-size rate" in result.stderr for result in (measured, detailed, quiet))
    # With one plot each, the later worker finishes outside the steady window.
    # A CPU or memory limit can leave just one worker on either pass.
    short = bench.copy()
    short[short.index("--cpu-workers") + 1] = 2
    comparison = run(*short, "--compute-only", "-v")
    if "[tmpfs]" in comparison.stderr or "[ramdisk]" in comparison.stderr:
        assert " MiB estimated for RAM-disk output" in comparison.stderr, comparison.stderr
    first, second = json.loads(comparison.stdout)["passes"]
    assert "LOWER BOUND" not in comparison.stderr and "every worker busy" not in comparison.stderr
    for label, summary in (("[bench] steady-state:", first), ("[bench] end-to-end:", first),
                           ("estimated write time", first), ("[bench] compute-only:", second)):
        line = next(line for line in comparison.stderr.splitlines() if label in line)
        workers = summary["workers"]
        counted = sum(worker["measured"] for worker in workers)
        assert summary["workers_unmeasured"] == len(workers) - counted, summary
        if counted < len(workers):
            assert f"[rate from {counted} of {len(workers)} workers]" in line, line
        else:
            assert "[rate from " not in line, line
    if first["workers_unmeasured"] or second["workers_unmeasured"]:
        assert "disk overhead unavailable" in comparison.stderr, comparison
    # The suggested RAM limit must be usable as printed on this host.
    too_small = run(*bench, "-M", "1M", code=2)
    retry = re.search(r"try --max-host-ram (\d+M)", too_small.stderr)
    assert retry, too_small.stderr
    for limit in ("min", retry[1]):
        report = json.loads(run(*bench, "--max-host-ram", limit).stdout)
        assert report["queue_plots"] == 1 and len(report["passes"][0]["workers"]) == 1, report
    if hasattr(os, "sched_getaffinity"):
        inherited = os.sched_getaffinity(0)
        try:
            os.sched_setaffinity(0, {min(inherited)})
            cpu_rows = [line for line in run("devices", "-v").stdout.splitlines() if "[cpu" in line]
            assert len(cpu_rows) == 1 and re.search(r"\b1 threads?\b", cpu_rows[0]), cpu_rows
            for count in ("auto", "max"):
                restricted = bench.copy()
                restricted[restricted.index("-d") + 1] = "cpu"
                restricted[restricted.index("--cpu-workers") + 1] = count
                report = json.loads(run(*restricted).stdout)
                assert report["queue_plots"] == 1 and len(report["passes"][0]["workers"]) == 1, report
        finally:
            os.sched_setaffinity(0, inherited)
    output_entries = runpy.run_path(str(Path(__file__).with_name("recovery.py")))["output_entries"]
    assert not output_entries(bench_dir)
    print("PASS command help, CPU affinity, inventory and benchmark verbosity, independent progress and JSON fields", flush=True)

    preview = root / "preview"
    preview_peer = root / "preview peer"
    preview.mkdir()
    preview_peer.mkdir()
    options = [preview, preview_peer, "-k", 18, "--group-members", 2, "--max-total-members", 3, *construction]
    before = snapshot(preview), snapshot(preview_peer)
    single = [preview, "--group-members", 1, "--max-total-members", 1,
              "--max-groups", 1, "--capacity-bytes", "2G", "--headroom-bytes", 0]
    farming_size = run("plan", *single).stdout
    assert "k28" in farming_size and "test only" not in farming_size
    assert "supplied directory is the destination" in farming_size and "--discover-drives DIR" in farming_size
    if "System filesystem:" in farming_size:
        assert "--directory-only" in farming_size and "--leave-free" in farming_size
        farming_size = run("plan", *single, "--directory-only").stdout
    assert binary.name in farming_size and " fill with the same destinations" in farming_size and "Saving a plan is optional" in farming_size
    planned = json.loads(run("plan", *options, "--json").stdout)
    filled = json.loads(run("fill", *options, "--plan-only", "--json").stdout)
    assert planned == filled and planned["feasible"]
    assert len(planned["destinations"]) == 2 and all(d["files"] == 2 for d in planned["destinations"])
    logs = ["--harvester-log", preview, root / "first missing.log",
            "--harvester-log", preview_peer, root / "second missing.log"]
    mapped = json.loads(run("plan", *options, *logs, "--json").stdout)
    assert mapped == json.loads(run("fill", *options, *logs, "--plan-only", "--json").stdout) and mapped["feasible"]
    diagnostics = ["--max-vram", "512M", "--vram-margin", "0", "--phase-timing", "off", "--gpu-trace", "off"]
    saved = run("plan", *options, *logs, "--compute", "off", *diagnostics, "--save-plan", root / "reader bindings.plan").stdout
    guidance = next(line for line in saved.splitlines() if line.startswith("Next: "))
    assert "Member limit per destination: 3" in saved and "--compute" in guidance and "off" in guidance
    numbered = run("plan", *options, "--compute", "off", "--collection", 7).stdout
    if len({drive["resource"] for drive in planned["destinations"]}) == 1:
        assert "take turns in one sequence" in numbered and "Collections 7, 9" in numbered and "Collections 8, 10" in numbered, numbered
    else:
        assert numbered.count("Collections 7, 8") == 2, numbered
    if os.name != "nt":
        suggested = shlex.split(guidance.removeprefix("Next: "))
        assert suggested[:3] == [str(binary), "fill", "--from-plan"]
        assert suggested[-4:] == ["-f", "FARMER_KEY", "-c", "POOL_ADDRESS"]
        for option, value in (("--compute", "off"), ("--max-host-ram", str(512 << 20)), ("--workers", "2"),
                              ("--devices", "cpu"), ("--window-bytes", "65536"), ("--checkpoint-bytes", "65536")):
            assert suggested[suggested.index(option) + 1] == value, suggested
        for flag, value in zip(diagnostics[::2], diagnostics[1::2]):
            assert suggested[suggested.index(flag) + 1] == value
        replay = json.loads(run(*suggested[1:-4], "--plan-only", "--json").stdout)
        assert replay["feasible"] and len(replay["destinations"]) == 2
    assert guidance.count("--harvester-log") == 2 and all(str(path) in guidance for path in logs[1::3] + logs[2::3])
    outside = run("plan", *options, "--harvester-log", root, root / "first missing.log", code=2)
    assert "outside the reviewed fill" in outside.stderr
    assert (snapshot(preview), snapshot(preview_peer)) == before, "preview created or changed files"
    if os.name != "nt":
        native = root / os.fsdecode(b"native-byte-\xff")
        unicode_name = root / "native-byte-ÿ"
        native.mkdir()
        unicode_name.mkdir()
        native_options = [native, unicode_name, *options[2:]]
        native_plan = json.loads(run("plan", *native_options, "--json").stdout)
        assert native_plan == json.loads(run("fill", *native_options, "--plan-only", "--json").stdout)
        directories = [d["directory"] for d in native_plan["destinations"]]
        assert str(unicode_name) in directories and {"bytes_hex": os.fsencode(native).hex()} in directories
        assert not any(native.iterdir()) and not any(unicode_name.iterdir())
    for subcommand in [("plan",), ("fill", "--plan-only")]:
        refused = json.loads(run(*subcommand, *options, "--farming-deadline-ms", 1, "--json", code=2).stdout)
        assert not refused["feasible"] and (snapshot(preview), snapshot(preview_peer)) == before
        assert refused["required_reader_memory_bytes"] > 0 and refused["required_max_eligible_groups"] > 0
        assert refused["model_alternatives"] or refused["alternative_search_limited"]
        for alternative in refused["model_alternatives"]:
            assert isinstance(alternative["feasible"], bool) and isinstance(alternative["remaining_reason"], str)
            assert alternative["feasible"] or alternative["remaining_reason"]
    print("PASS plan/fill preview equivalence and no writes on infeasibility", flush=True)

    # A portable profile contains harvester inputs, independent of destination
    # assignments and plotting keys. Offline observations remain unavailable.
    profile_file = root / "harvester profile.json"
    exported = json.loads(run("plan", "--farming-cores", 3, "--farming-memory-bytes", "256M",
                              "--save-profile", profile_file, "--json").stdout)
    assert json.loads(profile_file.read_text(encoding="utf-8")) == exported["farming_profile"]
    assert "destination_candidates" not in exported

    # The public previews must distinguish a cold sizing preference from a
    # measured scope and keep a saved tail and its grant across exact replay.
    check_farming_policies(run, root)
    sizing_destination = root / "k28 sizing"
    sizing_destination.mkdir()
    sizing_pool = root / "sizing compute pool"
    sizing_runtime = ["--backend", "cpu", "--compute", "auto", "--compute-directory", sizing_pool, "-M", "512M", "-j", 1]
    sizing_options = [sizing_destination, *sizing_runtime, "-k", 28, "-s", 2, "--max-groups", 1,
                      "--capacity-bytes", "2G", "--headroom-bytes", 0, "--json"]
    cold_sizing = json.loads(run("plan", *sizing_options).stdout)
    assert cold_sizing["collection_order"] == "consecutive" and cold_sizing["collection_start"] == 0
    numbered = json.loads(run("fill", "--plan-only", *sizing_options, "--collection", 17).stdout)
    assert numbered["collection_order"] == "consecutive" and numbered["collection_start"] == 17
    cold_policy = cold_sizing["group_sizing"]
    destination = cold_sizing["destinations"][0]
    solid_state = destination["known_device"] and destination["nonrotating"]
    known_hdd = destination["known_device"] and not solid_state and not destination["unresolved_backing"]
    if solid_state:
        assert cold_policy["reason"] == "solid-state-model" and "target_members" not in cold_policy
        cold_limit = destination["group_members"]
    elif known_hdd:
        assert cold_policy["reason"] == "hdd-policy" and "target_members" not in cold_policy
        cold_limit = 73
    else:
        assert cold_policy["reason"] == "k28-default" and cold_policy["target_members"] == 72
        assert cold_policy["preferred_members"] == {"min": 71, "max": 73}
        cold_limit = 73
    assert cold_policy["layout_search"] == "complete" and destination["group_members"] < 71
    assert destination["allocation_group_member_limit"] == cold_limit
    assert cold_sizing["completion_forecast"]["remaining_member_limit"] == cold_limit
    assert json.loads(run("fill", "--plan-only", *sizing_options).stdout)["group_sizing"] == cold_policy
    manual_sizing = json.loads(run("plan", *sizing_options, "--group-members", 3).stdout)
    assert manual_sizing["group_sizing"]["reason"] == "explicit"
    assert manual_sizing["destinations"][0]["allocation_group_member_limit"] == 3

    sizing_profile = root / "k28 sizing profile.json"
    sizing_scope = dict(k=28, strength=2, reader=exported["farming_profile"]["reader"],
                        method="pos2-group-reference-reader-gsz-1", margin=2,
                        host_name="fixture", captured_at="2026-11-03T00:00:00Z")
    multi_width = (cold_policy["reason"], cold_limit) if solid_state else ("reader-calibrated", 96)
    single_width = cold_policy["reason"] if solid_state or known_hdd else "k28-default-single-width"
    for coverage, reason, limit in (({"min": 60, "max": 96}, *multi_width),
                                    ({"min": 1, "max": 1}, single_width, cold_limit),
                                    (None, cold_policy["reason"], cold_limit)):
        scope = dict(sizing_scope)
        if coverage:
            scope["sampled_members"] = coverage
        profile = dict(exported["farming_profile"], schema_version=3 if coverage else 2, reader_calibration=scope)
        sizing_profile.write_text(json.dumps(profile), encoding="utf-8")
        sized = json.loads(run("plan", *sizing_options, "--harvester", sizing_profile).stdout)
        assert sized["group_sizing"]["reason"] == reason
        assert sized["group_sizing"].get("sampled_members") == coverage
        assert sized["destinations"][0]["allocation_group_member_limit"] == limit
        assert sized["farming_profile"]["chain_seconds_per_member"] == profile["chain_seconds_per_member"]
    sizing_review = root / "k28 sizing review.plan"
    saved_sizing = json.loads(run("plan", *sizing_options, "--save-plan", sizing_review).stdout)
    sizing_record = sizing_review.read_bytes()
    for mode in (("plan",), ("fill", "--plan-only")):
        replay = json.loads(run(*mode, "--from-plan", sizing_review, *sizing_runtime, "--json").stdout)
        assert replay["group_sizing"]["reason"] == "saved-layout"
        assert "group_count_limited" not in replay["group_sizing"]
        assert replay["destinations"] == saved_sizing["destinations"]
    assert sizing_review.read_bytes() == sizing_record and not list(sizing_destination.iterdir()) and not sizing_pool.exists()

    profile_before = profile_file.read_bytes(), profile_file.stat().st_mtime_ns
    run("plan", "--save-profile", profile_file, code=2)
    assert (profile_file.read_bytes(), profile_file.stat().st_mtime_ns) == profile_before
    destination_profile = root / "destination profile.json"
    destination_export = json.loads(run("plan", *options, "--save-profile", destination_profile, "--json").stdout)
    assert json.loads(destination_profile.read_text(encoding="utf-8")) == destination_export["farming_profile"]
    destination_before = snapshot(preview), snapshot(preview_peer)
    run("plan", *options, "--save-profile", destination_profile, code=2)
    assert (snapshot(preview), snapshot(preview_peer)) == destination_before
    imported = json.loads(run("plan", *options, "--harvester", profile_file, "--json").stdout)
    assert imported["harvester_cores"] == 3 and imported["memory_bytes"] == 256 * 1024 * 1024
    assert imported["farming_profile"] == exported["farming_profile"]
    assert imported["assessment_scope"] == "this-job" and imported["outside_job_workload"] == "unmodeled"
    overridden = json.loads(run("plan", *options, "--harvester", profile_file, "--farming-cores", 2, "--json").stdout)
    assert overridden["harvester_cores"] == overridden["farming_profile"]["harvester_cores"] == 2
    tuned_profile = root / "tuned harvester.json"
    quiet_export = run("plan", "--harvester", profile_file, "--farming-cores", 2,
                       "--save-profile", tuned_profile, "--quiet")
    assert not quiet_export.stdout and not quiet_export.stderr
    assert json.loads(tuned_profile.read_text(encoding="utf-8")) == overridden["farming_profile"]
    profile_config = root / "harvester.toml"
    profile_config.write_text('[defaults]\nconstruction = "auto"\n[plan]\njson = true\nharvester = ' +
                              json.dumps(str(profile_file), ensure_ascii=False) + '\n', encoding="utf-8")
    configured = json.loads(run("plan", *options, "--config", profile_config, "--json").stdout)
    assert configured["farming_profile"] == imported["farming_profile"]
    configured_override = json.loads(run("plan", *options, "--config", profile_config,
                                         "--harvester", tuned_profile, "--json").stdout)
    assert configured_override["farming_profile"] == overridden["farming_profile"]
    chia_root = root / "offline chia"
    (chia_root / "config").mkdir(parents=True)
    (chia_root / "config/config.yaml").write_text("self_hostname: localhost\nharvester:\n  num_threads: 7\n", encoding="utf-8")
    offline_profile = json.loads(run("plan", "--harvester", "local", "--chia-root", chia_root,
                                    "--chia-executable", root / "missing-chia", "--json").stdout)["farming_profile"]
    assert offline_profile["lookup_workers"] == 7 and not offline_profile["inventory_available"]
    assert offline_profile["host_name"] and offline_profile["captured_at"]
    assert "unavailable" in offline_profile["inventory_status"]
    assert (snapshot(preview), snapshot(preview_peer)) == before
    help_text = run("plan", "--help").stdout
    full_help = run("plan", "--help-all").stdout
    assert "--save-plan" in help_text and "--harvester" in help_text and len(help_text) < len(full_help)
    concise = run("plan", *options).stdout
    detailed = run("plan", *options, "-v").stdout
    assert len(concise) < len(detailed) and "--harvester" in concise
    assert "Membership:" not in concise and "Membership:" in detailed
    assert "k18 (test only)" in concise
    assert run("plan", *options, "--progress").stdout == concise
    assert run("plan", *options, "-v", "--no-progress").stdout == detailed
    assert json.loads(run("plan", *options, "-v", "--json").stdout) == planned

    # Save exactly the reviewed assignments, then publish the private job and
    # recover without the preview or keys. A second execution is stale.
    reviewed_profile = dict(exported["farming_profile"])
    reviewed_profile.update(source="manual harvester profile", captured_at="2026-11-03T00:00:00Z",
                            chia_version="fixture version", host_name='harvester é "quoted"',
                            config_status="declared inputs", inventory_status="observed",
                            detected_logical_cpus=8, detected_available_memory_bytes=16 * 1024**3,
                            inventory_available=True, inventory_v1_files=4, inventory_v2_files=5,
                            inventory_v2_members=6, inventory_failed_files=1, inventory_no_key_files=2,
                            assumptions=["Declared CPU allowance", 'Unicode é, quote " and slash \\',
                                         "First line\nSecond line"])
    profile_file.write_text(json.dumps(reviewed_profile, ensure_ascii=False) + "\n", encoding="utf-8")
    review = root / "reviewed farm.plan"
    review_a, review_b = root / "review a", root / "review b"
    review_a.mkdir()
    review_b.mkdir()
    review_options = [review_a, review_b, "--directory-only", *options[2:]]
    review_before = snapshot(review_a), snapshot(review_b)
    constrained = [*review_options, "--harvester", "local", "--chia-root", chia_root,
                   "--chia-executable", root / "missing-chia", "--farming-memory-bytes", "1K", "--json"]
    forecast = json.loads(run("plan", *constrained, code=2).stdout)
    refused = run("fill", *constrained, *keys, "--compute", "off", code=2)
    assert not forecast["feasible"] and forecast["required_reader_memory_bytes"] > forecast["memory_bytes"]
    assert forecast["infeasibility_reason"] in refused.stderr and "inspect plan" in refused.stderr
    assert json.loads(refused.stdout)["infeasibility_reason"] == forecast["infeasibility_reason"]
    collision = root / "infeasible fill with foreign lock"
    collision.mkdir()
    (collision / ".xchplot2.directory.lock").write_bytes(b"foreign contents")
    before_collision = snapshot(collision)
    refused = run("fill", collision, *constrained[2:], *keys, "--compute", "off", code=2)
    assert not json.loads(refused.stdout)["feasible"] and snapshot(collision) == before_collision
    # Linux NFS coordinates through a regular sentinel. These directory-flock
    # probes exercise the local lock, independently of the snapshot on every provider.
    local_flock = False
    if os.name != "nt":
        import fcntl
        fd = os.open(review_a, os.O_RDONLY)
        try:
            local_flock = True
            if sys.platform.startswith("linux"):
                try:
                    info = Path(f"/proc/self/fdinfo/{fd}").read_text().splitlines()
                    mount_id = next((row.split()[1] for row in info if row.startswith("mnt_id:")), "")
                    with open("/proc/self/mountinfo", encoding="utf-8", errors="surrogateescape") as mounts:
                        local_flock = any(row.startswith(mount_id + " ") and
                                          row.split(" - ", 1)[1].split()[0] not in ("nfs", "nfs4") for row in mounts)
                except (FileNotFoundError, PermissionError):
                    local_flock = False
            if local_flock:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                refused = run("fill", *constrained, *keys, "--compute", "off", code=2)
                assert json.loads(refused.stdout)["infeasibility_reason"] == forecast["infeasibility_reason"]
                busy = run("fill", *review_options, *keys, "--compute", "off", code=2)
                assert "already in use by another writer" in busy.stderr
        finally:
            os.close(fd)
    if local_flock:
        probe = runpy.run_path(str(Path(__file__).with_name("recovery.py")))["publication_sync_environment"](root)
        if probe:
            check_group_publication_support(run, verify, root, probe)
            racing = root / "fresh fill race"
            racing.mkdir()
            occupied = racing / "grow-group-00000000000000000000.gplot"
            changed = run("fill", racing, *review_options[2:], *keys, "--seed", SEED, "--compute", "off", "--quiet",
                          environment=dict(probe, FARM_OUTPUT_RACE=str(racing)))
            assert occupied.read_bytes() == b"competing output"
            first, = (Path(line) for line in changed.stdout.splitlines() if header(Path(line))[3] == 2)
            second = root / "fresh identity race"
            second.mkdir()
            incoming = root / "incoming completed group"
            shutil.copyfile(first, incoming)
            refused = run("fill", second, *review_options[2:], *keys, "--seed", SEED, "--compute", "off", code=2,
                          environment=dict(probe, FARM_OUTPUT_RACE=str(second), FARM_OUTPUT_RACE_SOURCE=str(incoming)))
            saved = second / "operator archive"
            assert "already has a matching group" in refused.stderr and str(saved) in refused.stderr
            assert list(second.iterdir()) == [saved] and digest(saved) == digest(first)
    assert (snapshot(review_a), snapshot(review_b)) == review_before
    reviewed = json.loads(run("plan", *review_options, "--harvester", profile_file, "--save-plan", review, "--json").stdout)
    assert reviewed["farming_profile"] == reviewed_profile
    assert review.is_file() and SEED not in review.read_text(encoding="utf-8")
    assert (snapshot(review_a), snapshot(review_b)) == review_before
    saved_review = review.read_bytes()
    run("plan", *review_options, "--save-plan", review, code=2)
    assert review.read_bytes() == saved_review
    # Hold the live CPU and codec allowance constant across the three
    # spellings. Available memory can change between invocations.
    inspect_options = ["--max-host-ram", "512M", "--json"]
    inspected = json.loads(run("plan", review, *inspect_options).stdout)
    assert inspected["group_sizing"]["reason"] == "saved-layout"
    assert inspected["destinations"] == reviewed["destinations"]
    assert inspected["farming_profile"] == reviewed["farming_profile"]
    assert json.loads(run("plan", "--from-plan", review, *inspect_options).stdout) == inspected
    assert json.loads(run("plan", "-F", review, *inspect_options).stdout) == inspected
    if os.name != "nt":
        # Type detection must retain the ordinary saved-plan reader's regular,
        # no-follow input boundary before attempting even a short header read.
        linked_review = root / "linked farm.plan"
        linked_review.symlink_to(review)
        fifo_review = root / "fifo farm.plan"
        os.mkfifo(fifo_review)
        try:
            run("plan", "--from-plan", linked_review, "--json", code=2, timeout=5)
            run("plan", "--from-plan", fifo_review, "--json", code=2, timeout=5)
            assert review.read_bytes() == saved_review
        finally:
            linked_review.unlink()
            fifo_review.unlink()
    joint_single = json.loads(run("plan", "--assess-jobs", review, "--config", profile_config).stdout)
    assert joint_single["joint_assessment"] and joint_single["feasible"]
    assert not joint_single["current_load_checked"] and not joint_single["execution_plan"]
    assert joint_single["assessment_scope"] == "saved-job-forecasts"
    assert joint_single["jobs"][0]["harvester_profile"]["host_name"] == reviewed_profile["host_name"]
    mode_config = root / "inspection.toml"
    mode_config.write_text('[plan]\nmetadata-only = true\nharvester = "unused profile"\njson = true\n', encoding="utf-8")
    assert json.loads(run("plan", review, "--config", mode_config).stdout)["metadata_only"]
    assert json.loads(run("plan", "--assess-jobs", review, "--config", mode_config).stdout)["joint_assessment"]
    mode_config.write_text('[plan]\nmetadata-only = true\nstatus = true\n', encoding="utf-8")
    assert "farm status accepts" in run("plan", review, "--config", mode_config, code=2).stderr
    summary = run("plan", "--assess-jobs", review).stdout
    assert "Saved forecasts only" in summary and "cannot verify unique plot IDs" in summary
    peer = root / "joint peer"
    peer.mkdir()
    peer_review = root / "joint peer.plan"
    run("plan", peer, *options[2:], "--harvester", profile_file, "--save-plan", peer_review, "--json")
    joint = json.loads(run("plan", "--assess-jobs", review, peer_review, "--json", code=2).stdout)
    assert len(joint["jobs"]) == 2 and not joint["feasible"] and joint["certified_max_eligible_groups"] == 2
    assert not joint["plot_uniqueness_checked"] and joint["plot_identity_warning"] in summary
    assert "Omit --seed for independent jobs" in joint["plot_identity_warning"]
    run("plan", "--assess-jobs", review, review, "--json", code=2)
    run("plan", "--assess-jobs", review, "--metadata-only", code=2)
    run("plan", "--assess-jobs", review, "--save-plan", root / "joint mutation.plan", code=2)
    run("plan", "--assess-jobs", review, "--harvester", "local", "--config", profile_config, code=2)
    run("fill", "--assess-jobs", review, code=2)
    assert not (root / "joint mutation.plan").exists() and not list(peer.iterdir())
    offline_review = root / "review b offline"
    review_b.rename(offline_review)
    try:
        metadata = json.loads(run("plan", "--metadata-only", review, "--config", profile_config).stdout)
        assert metadata["metadata_only"] and not metadata["live_readiness_checked"]
        assert metadata["checkpoint_compatibility"] == "not-inspected" and metadata["plan_compatible"]
        assert metadata["farming_profile"] == reviewed_profile
        assert {entry["directory"] for entry in metadata["destinations"]} == {str(review_a), str(review_b)}
        assert "current farming readiness were not checked" in run("plan", "--metadata-only", "-F", review).stdout
        offline_joint = json.loads(run("plan", "--assess-jobs", review, "--json").stdout)
        assert offline_joint["offline_destinations"] == 1
        assert offline_joint["jobs"][0]["members"] == joint_single["jobs"][0]["members"]
        for override in (["--save-plan", root / "metadata mutation.plan"], ["--harvester", "local"],
                         ["--farming-cores", 1], ["--extend"]):
            run("plan", "--metadata-only", review, *override, "--config", profile_config, code=2)
        run("fill", "--metadata-only", review, code=2)
        run("plan", "--metadata-only", code=2)
        assert review.read_bytes() == saved_review and not (root / "metadata mutation.plan").exists()
    finally:
        offline_review.rename(review_b)
    run("plan", review, review_a, "--json", code=2)
    run("plan", review, "--save-profile", root / "invalid profile.json", code=2)
    assert not (root / "invalid profile.json").exists()
    run("fill", "--from-plan", review, "--resume", *keys, *construction, code=2)
    run("fill", "--from-plan", review, *keys, "--farming-cores", 1, *construction, code=2)
    assert (snapshot(review_a), snapshot(review_b)) == review_before
    run("fill", review, *keys, *construction, "--quiet", point="farm-plan-published", code=86)
    run("fill", review, *keys, *construction, code=2)
    recovered_review = run("fill", "-r", review_b, "--compute", "off", "-d", "cpu", "-M", "512M", "--quiet")
    reviewed_paths = [Path(line) for line in recovered_review.stdout.splitlines()]
    assert len(reviewed_paths) == 4 and all(sum(header(p)[3] for p in reviewed_paths if p.parent == d) == 3
                                            for d in (review_a, review_b))
    assert json.loads(run("plan", "--status", "--inspect", review_a, "--config", profile_config).stdout)["inspection_complete"]
    run("plan", "--status", "--inspect", review_a, "--harvester", profile_file, "--config", profile_config, code=2)
    frozen_profile = json.loads(run("plan", review_a, "--json").stdout)["farming_profile"]
    assert frozen_profile == reviewed["farming_profile"]
    completed = snapshot(review_a, observations=False), snapshot(review_b, observations=False)
    run("fill", "-r", review_a, "--compute", "off", "-d", "cpu", "--quiet")
    assert (snapshot(review_a, observations=False), snapshot(review_b, observations=False)) == completed
    read_only_completed = snapshot(review_a), snapshot(review_b)
    # Revised assumptions alone still belong to the saved review. The
    # private job keeps the original snapshot until the review is applied.
    revised_profile = dict(reviewed_profile, assumptions=[*reviewed_profile["assumptions"], "New assumptions"])
    revised_file = root / "revised profile.json"
    revised_file.write_text(json.dumps(revised_profile), encoding="utf-8")
    revised_plan = root / "revised profile.plan"
    for selection in ([review_a, "--harvester", revised_file, "--save-plan", revised_plan],
                      ["--metadata-only", revised_plan], [revised_plan]):
        assert json.loads(run("plan", *selection, "--json").stdout)["farming_profile"] == revised_profile
    assert json.loads(run("plan", review_a, "--json").stdout)["farming_profile"] == frozen_profile
    refreshed = root / "completed job forecast.plan"
    run("plan", "--manifest", private_record(review_a, "grow-farm.plan"), "--save-plan", refreshed, "--json")
    refreshed_joint = json.loads(run("plan", "--assess-jobs", refreshed, "--json").stdout)
    assert refreshed_joint["jobs"][0]["members"] >= sum(header(path)[3] for path in reviewed_paths)
    assert refreshed_joint["jobs"][0]["source_job_digest"] == private_record(review_a, "grow-farm.plan").read_bytes()[-65:-1].decode()
    assert (snapshot(review_a), snapshot(review_b)) == read_only_completed
    for path in reviewed_paths:
        verify(path)
    print("PASS portable profiles, offline detection, saved review execution and private recovery", flush=True)

    # Explicit reader calibration reuses a complete file and keeps the imported
    # harvester snapshot separate from this machine's bounded observations.
    calibration_plot = reviewed_paths[0]
    calibration_before = calibration_plot.stat(), digest(calibration_plot)
    calibrated_file = root / "calibrated harvester.json"
    calibrated = json.loads(run("plan", "--calibrate", "--harvester", profile_file,
                                "--calibration-samples", 2, "--calibration-timeout-ms", 10000,
                                "--save-profile", calibrated_file, "--json", "--", calibration_plot).stdout)
    assert json.loads(calibrated_file.read_text(encoding="utf-8")) == calibrated
    assert calibrated["reader_calibration"] and not calibrated["hardware_qualified"]
    members = header(calibration_plot)[3]
    assert calibrated["sampled_members"] == {"min": members, "max": members}
    measured = calibrated["files"][0]["observations"]
    distinct = measured["phases"]["distinct_lookup"]
    assert distinct["calls"] == 2 and distinct["logical_requested_bytes"] > 0
    assert measured["latency"]["retained_distinct"]["max_ns"] == distinct["max_wall_ns"]
    for latency in measured["latency"].values():
        assert 0 < latency["p50_ns"] <= latency["p95_ns"] == latency["p99_ns"] == latency["max_ns"]
    calibrated_profile = calibrated["farming_profile"]
    scope = calibrated_profile["reader_calibration"]
    assert scope["plot_format"] == calibrated["plot_format"] == "pos2-1.0"
    assert calibrated_profile["schema_version"] == 3 and measured["direct_reads"] is None  # Two samples only.
    assert (scope["k"], scope["strength"]) == header(calibration_plot)[1:3]
    assert scope["sampled_members"] == calibrated["sampled_members"]
    assert scope["reader"] == calibrated_profile["reader"] and scope["method"] == "pos2-group-reference-reader-gsz-1"
    for phase in (measured["phases"]["retained_lookup"], distinct):
        if phase["cpu_measured"]:
            modeled_ns = calibrated_profile["chain_seconds_per_member"] * members * 1e9
            assert round(modeled_ns) >= phase["max_cpu_ns"] * scope["margin"]
    assert scope["host_name"] and scope["captured_at"]
    assert scope["host_name"] != reviewed_profile["host_name"] and scope["captured_at"] != reviewed_profile["captured_at"]
    for field in ("source", "captured_at", "host_name", "chia_version", "config_status", "inventory_status",
                  "detected_logical_cpus", "detected_available_memory_bytes", "inventory_available",
                  "inventory_v1_files", "inventory_v2_files", "inventory_v2_members", "inventory_failed_files", "inventory_no_key_files"):
        assert calibrated_profile[field] == reviewed_profile[field], field
    for field in ("chain_seconds_per_member", "index_seconds_per_entry"):
        assert calibrated_profile[field] >= reviewed_profile[field], field
    imported_calibration = root / "imported calibration.json"
    copied = json.loads(run("plan", "--harvester", calibrated_file, "-k", 18, "-s", 2,
                            "--save-profile", imported_calibration, "--json").stdout)["farming_profile"]
    assert copied == calibrated_profile == json.loads(imported_calibration.read_text(encoding="utf-8"))
    for mismatch in ([], ["-k", 18, "-s", 3], ["-k", 18, "--farming-reader", "cached"]):
        run("plan", "--harvester", calibrated_file, *mismatch, "--json", code=2)
    failed_calibration = root / "failed calibration.json"
    rejected = run("plan", "--calibrate", *keys, "--save-profile", failed_calibration,
                   "--json", "--", root / "missing calibration.gplot", code=2)
    assert "accept only their explicit inputs and controls" in rejected.stderr and not failed_calibration.exists()
    capped = run("plan", "--calibrate", "--calibration-worker", "--calibration-memory-bytes", 1024,
                 "--json", "--", root / "missing calibration.gplot", code=2)
    assert "startup" in capped.stderr and not capped.stdout
    run("plan", "--calibrate", "--calibration-samples", 1024, "--calibration-timeout-ms", 1,
        "--save-profile", failed_calibration, "--json", "--", calibration_plot, code=2)
    assert not failed_calibration.exists()
    after_calibration = calibration_plot.stat()
    before_info, before_digest = calibration_before
    assert (after_calibration.st_dev, after_calibration.st_ino, after_calibration.st_mode, after_calibration.st_size,
            after_calibration.st_mtime_ns, after_calibration.st_ctime_ns, digest(calibration_plot)) == (
            before_info.st_dev, before_info.st_ino, before_info.st_mode, before_info.st_size,
            before_info.st_mtime_ns, before_info.st_ctime_ns, before_digest)
    print("PASS bounded read-only reader calibration, scoped profile import and snapshot provenance", flush=True)

    # Compression admits one more member than the initial forecast. The next
    # candidate exceeds this I/O window; sealing must make resume a no-op.
    capacity_dir = root / "capacity fill"
    capacity_dir.mkdir()
    capacity_options = [capacity_dir, "-k", 18, *construction, "--compute", "off",
                        "--construction", "incremental", "--capacity-bytes", 5110000,
                        "--window-bytes", 1536, "--batch-members", 2]
    capacity_plan = json.loads(run("plan", *capacity_options, "--json").stdout)
    # Preserve the original plot-space boundary, which reserved 8192 bytes for
    # top-level plan copies, while including the private metadata reservation.
    capacity_options += ["--capacity-bytes", 5110000 + capacity_plan["manifest_reserved_bytes"] - 8192]
    capacity_plan = json.loads(run("plan", *capacity_options, "--json").stdout)
    assert capacity_plan["destinations"][0]["members"] == 7
    capacity_fill = run("fill", "--directory-only", *capacity_options, *keys, "--seed", "aa" * 32, "--json")
    capacity_metrics = json.loads(capacity_fill.stdout.splitlines()[-1])
    capacity_path, = capacity_dir.glob("*.gplot")
    assert header(capacity_path)[3] == capacity_metrics["members"] == 8
    assert capacity_metrics["stop_reason"] == "capacity"
    assert capacity_metrics["completion_forecast"]["source"] == "complete"
    assert capacity_metrics["completion_forecast"]["remaining_members"] == 0
    assert capacity_metrics["peak_file_bytes"] <= capacity_metrics["capacity_bytes"]
    completed = snapshot(capacity_dir, observations=False)
    resumed = run("fill", "-r", *capacity_options, "--json")
    resumed_metrics = json.loads(resumed.stdout.splitlines()[-1])
    assert resumed_metrics["generated_members"] == 0 and resumed_metrics["completion_forecast"]["seconds"] == 0
    assert snapshot(capacity_dir, observations=False) == completed, "completed capacity fill retried or changed files"
    verify(capacity_path)
    if sys.platform == "linux":
        # Keep real blocks beyond the verified public EOF. A completed grant
        # must remain readable and resumable when they cannot be used again.
        allocate = ctypes.CDLL(None, use_errno=True).fallocate
        allocate.argtypes = (ctypes.c_int, ctypes.c_int, ctypes.c_int64, ctypes.c_int64)
        with capacity_path.open("r+b") as plot:
            retained = allocate(plot.fileno(), 1, 0, capacity_metrics["capacity_bytes"] + 64 * 1024)
        if retained == 0:
            allocation = capacity_path.stat().st_blocks * 512
            still_complete = json.loads(run("fill", "-r", *capacity_options, "--json").stdout.splitlines()[-1])
            assert still_complete["members"] == 8 and still_complete["generated_members"] == 0
            assert still_complete["peak_file_bytes"] >= allocation and digest(capacity_path) == completed[capacity_path.name][3]
            automatic = json.loads(run("fill", capacity_dir, "-d", "cpu", "-M", "512M", "-j", 1,
                                       "--compute", "off", "--json").stdout.splitlines()[-1])
            assert automatic["members"] == 8 and automatic["generated_members"] == 0
            assert digest(capacity_path) == completed[capacity_path.name][3]
        else:
            assert ctypes.get_errno() in (errno.EOPNOTSUPP, errno.ENOSYS, errno.EINVAL), os.strerror(ctypes.get_errno())
    print("PASS compression top-up, window-limited sealing and unchanged resume", flush=True)

    check_empty_capacity_probe(run, root, keys, construction)

    output = root / "grouped files"
    plot = ["plot", "-k", 18, "-n", 2, *keys, "-o", output,
            "--group-members", 3, "--batch-members", 2, "--construction", "staged",
            *construction, "--quiet"]
    made = run(*plot)
    paths = [Path(line) for line in made.stdout.splitlines()]
    assert len(paths) == 2 and all(header(p)[3] == 3 for p in paths), made
    check_quiet_plot_warning(made, "plot")
    assert header(paths[0])[0] != header(paths[1])[0]
    job, = output.glob("xchplot2-job-*.tsv")
    saved = job.read_bytes()
    rows = [shlex.split(line) for line in saved.decode().splitlines() if line and not line.startswith("#")]
    assert len(rows) == 2 and all(row[4] == "gplot-v2-grouped" and row[9] == "3" for row in rows)
    if os.name != "nt":
        assert job.stat().st_mode & 0o777 == 0o600
    before = {path: digest(path) for path in paths}
    repeated = run(*plot, "--resume")
    assert set(repeated.stdout.splitlines()) == set(map(str, paths))
    assert job.read_bytes() == saved and all(digest(p) == value for p, value in before.items())
    gpu = re.search(r"^\s*\[(\d+)\].*MiB VRAM", devices, re.MULTILINE)
    if gpu:
        # A full RAM batch can start generating the next output while the
        # writer commits this one. Neither the prefetched prefix nor its
        # recovery hash may cross identities if publication is interrupted.
        for case in ("complete", "interrupted"):
            target = root / ("gpu full batch " + case)
            target.mkdir()
            manifest = target / "groups.tsv"
            manifest.write_text("".join(" ".join([*row[:7], json.dumps(str(target), ensure_ascii=False),
                                                  json.dumps(row[8]), row[9]]) + "\n" for row in rows), encoding="utf-8")
            batch = ["batch", manifest, *construction, "--devices", "gpu" + gpu.group(1), "-M", "8G",
                     "--compute", "off", "--batch-members", 3, "--construction", "incremental", "--quiet"]
            if case == "interrupted":
                run(*batch, point="publication-ready", code=86)
                batch.append("--resume")
            run(*batch)
            assert all(digest(target / path.name) == value for path, value in before.items())
    # A batch can choose its final filename, including the suffix used by a
    # migration's private stage. Only the migration journal publishes a stage.
    requested = output / "custom.building"
    custom_job = root / "custom group.tsv"
    custom_job.write_text(" ".join([*rows[0][:7], json.dumps(str(output), ensure_ascii=False),
                                    json.dumps(requested.name), rows[0][9]]) + "\n", encoding="utf-8")
    custom = ["batch", custom_job, "--construction", "staged", "--batch-members", 2, *construction, "--quiet"]
    run(*custom, point="stage-run-committed", code=86)
    index, = output.glob(".xchplot2-work-*")
    partial = inspection_path(index / requested.name / "group.partial")
    assert partial.is_file() and not requested.exists()
    # Earlier versions kept this same unfinished checkpoint under the final name.
    inode = partial.stat().st_ino
    partial.rename(requested)
    run(*custom, "--resume", point="publication-hidden", code=86)
    assert not requested.exists() and partial.stat().st_ino == inode
    run(*custom, "--resume", point="publication-ready", code=86)
    assert digest(partial) == before[output / rows[0][8]] and not requested.exists()
    finished_batch = run(*custom, "--resume", "--no-quiet")
    assert "[batch] wrote 1 file in " in finished_batch.stderr and " s/file)" in finished_batch.stderr
    assert digest(requested) == before[output / rows[0][8]] and requested.stat().st_ino == inode and not partial.exists()
    # batch uses the saved membership even when no group-specific flags are repeated.
    run("batch", job, "--resume", *construction, "--quiet")
    assert all(digest(p) == value for p, value in before.items())
    run(*plot, "--resume", "--group-members", 4, code=2)
    run(*plot, "--group-members", 0, code=1)
    for path in paths:
        verify(path)
    run("grow", paths[1], "--max-members", 4, *construction)
    grown = digest(paths[1]), paths[1].stat().st_ctime_ns
    for recovery in ((*plot, "--resume"), ("batch", job, "--resume", *construction, "--quiet")):
        paths[0].unlink()
        repeated = run(*recovery)
        if requested.exists():
            # This earlier custom manifest intentionally wrote the same group.
            # With the saved locator gone, the one matching file is still usable.
            assert str(requested) in repeated.stdout.splitlines() and not paths[0].exists()
            assert digest(requested) == before[paths[0]]
            requested.rename(root / "completed custom group")
            run(*recovery)
        assert header(paths[1])[3] == 4 and (digest(paths[1]), paths[1].stat().st_ctime_ns) == grown
        assert digest(paths[0]) == before[paths[0]] and job.read_bytes() == saved
    fresh = run(*plot, "--no-quiet")
    assert "6 new durable members" in fresh.stderr and "[plot] wrote 2 files in " in fresh.stderr and " s/file)" in fresh.stderr
    assert not set(fresh.stdout.splitlines()) & set(map(str, paths)), "new jobs reused plot identities"
    print("PASS file counts, membership, private manifests, fresh identities, resume and full proofs", flush=True)

    # A one-member group must match the existing ordinary writer exactly.
    one = root / "one"
    single = root / "single"
    grouped_result = run("plot", "-k", 18, *keys, "-S", SEED, "-o", one,
                         "--group-members", 1, *construction, "--quiet", "--progress")
    grouped_one = Path(grouped_result.stdout.strip())
    assert "members assembled" in grouped_result.stderr
    assert "construction=" not in grouped_result.stderr and "committed " not in grouped_result.stderr
    ordinary_result = run("plot", "-k", 18, *keys, "-S", SEED, "-o", single,
                          "--devices", "cpu", "--cpu-workers", 1, "--quiet")
    ordinary_one = Path(ordinary_result.stdout.strip())
    check_quiet_plot_warning(ordinary_result, "plot")
    assert digest(grouped_one) == digest(ordinary_one)
    explicit = root / "explicit single"
    explicit_one = Path(run("plot", "-k", 18, *keys, "-S", SEED, "-o", explicit,
                            "--group-members", 1, "--compute", "off", "--devices", "cpu", "--cpu-workers", 1, "--quiet").stdout.strip())
    assert explicit_one.name == ordinary_one.name and digest(explicit_one) == digest(ordinary_one)
    explicit_job, = explicit.glob("xchplot2-job-*.tsv")
    assert " gplot-v2 " in explicit_job.read_text(encoding="utf-8")
    ordinary_job, = single.glob("xchplot2-job-*.tsv")
    blocked_output = root / "reserved manifest output"
    refused = run("plot", "-k", 18, *keys, "-o", blocked_output, "--manifest", blocked_output / ".xchplot2",
                  "--devices", "cpu", "--compute", "off", code=2)
    assert "reserved .xchplot2" in refused.stderr and not blocked_output.exists()
    blocked_job = root / "reserved batch output.tsv"
    for fmt, members in (("gplot-v2", ""), ("raw-v2", ""), ("gplot-v2-grouped", " 1")):
        blocked_job.write_text("".join(f'18 2 0 0 {fmt} {rows[0][5]} "" {json.dumps(str(blocked_output), ensure_ascii=False)} '
                                       f'"{name}"{members}\n' for name in ("available.gplot", ".xchplot2")), encoding="utf-8")
        refused = run("batch", blocked_job, "--devices", "cpu", "--compute", "off", "-M", "512M", code=2)
        assert "reserved .xchplot2" in refused.stderr and not blocked_output.exists()
    unused_pool = root / "unused compute state"
    run("batch", ordinary_job, "--resume", "--devices", "cpu", "--compute", "off",
        "--compute-directory", unused_pool, "--quiet")
    assert not unused_pool.exists() and digest(ordinary_one) == digest(grouped_one)
    invalid = run("batch", ordinary_job, "--compute", "invalid", code=2)
    assert "--compute requires auto or off" in invalid.stderr
    check_grouped_failure_recovery(binary, run, verify, root, keys)
    check_plot_membership_recovery(run, root, keys)
    ordinary = ["--devices", "cpu", "--cpu-workers", 1, "--compute", "off", "--quiet"]
    run("grow", ordinary_one, "--max-members", 2, *construction, point="publication-hidden", code=86)
    pending = snapshot(single)
    refused = run("batch", ordinary_job, "--resume", *ordinary, code=3)
    assert "Group construction is pending" in refused.stderr and snapshot(single) == pending
    private_job = root / "direct partial.tsv"
    private_job.write_text(ordinary_job.read_text(encoding="utf-8").replace(ordinary_one.name, ordinary_one.name + ".partial"),
                           encoding="utf-8")
    refused = run("batch", private_job, *ordinary, code=2)
    assert "resume its owning job" in refused.stderr and snapshot(single) == pending
    run("grow", ordinary_one, "--max-members", 2, *construction)
    grown = snapshot(single)
    assert header(ordinary_one)[3] == 2
    resumed = run("plot", "-k", 18, *keys, "-S", SEED, "-o", single, "--resume", *ordinary)
    assert resumed.stdout.strip() == str(ordinary_one) and snapshot(single) == grown
    run("batch", ordinary_job, "--resume", *ordinary)
    refused = run("batch", ordinary_job, *ordinary, code=3)
    assert "Cannot replace a multi-member group" in refused.stderr and snapshot(single) == grown
    verify(ordinary_one)
    if reference:
        group, k, strength, count, meta, memo = header(paths[0])
        fragments = root / "reference fragments"
        fragments.mkdir()
        raw = []
        for member in range(count):
            name = f"{member}.plot2"
            run("test", k, group, strength, member, meta, "--raw", "-m", memo, "-o", fragments, "-N", name)
            raw.append(fragments / name)
        inputs = fragments / "group.inputs"
        inputs.write_text(f"{k} {strength} {meta} {group} {memo}\n" +
                          "".join(json.dumps(str(p), ensure_ascii=False) + "\n" for p in raw), encoding="utf-8")
        canonical = fragments / "canonical.gplot"
        comparison = subprocess.run([str(reference), "assemble-only", str(inputs), str(canonical), "512"],
                                    capture_output=True, text=True, encoding="utf-8", timeout=180)
        assert comparison.returncode == 0, (comparison.stdout, comparison.stderr)
        assert digest(canonical) == digest(paths[0])
    print("PASS ordinary byte parity", flush=True)

    # The native storage adapter must recover every construction engine to the
    # same ordinary bytes. Each failpoint exits a real child process abruptly.
    expected = None
    scratch = root / "engine scratch"
    scratch.mkdir()
    for mode, point in (("incremental", "initialized"), ("incremental", "direct-target-partial"), ("staged", "stage-run-committed"),
                        ("merged", "merge-index-flushed"), ("external", "external-header-flushed")):
        directory = root / (point + " recovered")
        engine = ["plot", "-k", 18, *keys, "-S", SEED, "-o", directory,
                  "--group-members", 3, "--batch-members", 2, "--construction", mode,
                  *construction, "-t", scratch, "--temp-capacity-bytes", "256M", "--quiet"]
        if point == "direct-target-partial":
            # The fresh two-member payload fits in one coalesced Windows output buffer.
            engine[engine.index("--window-bytes") + 1] = "16M"
        run(*engine, point=point, code=86)
        assert not list(directory.glob("*.gplot")), "unfinished group has a public filename"
        partial, = directory.glob("*.gplot.partial")
        if point == "initialized":
            # A competing final name must neither replace nor hide either file.
            final = partial.with_suffix("")
            final.write_bytes(b"occupied publication")
            held = snapshot(directory)
            run(*engine, "--resume", code=2)
            assert snapshot(directory) == held
            final.unlink()
        recovered = Path(run(*engine, "--resume").stdout.strip())
        assert header(recovered)[3] == 3
        assert not list(directory.glob("*.partial"))
        if expected is None:
            expected = digest(recovered)
        assert digest(recovered) == expected, mode
        verify(recovered)
    print("PASS all construction engines recover to identical ordinary bytes and full proofs", flush=True)

    # A finished external build may still need its active or retired checkpoint.
    # Exercise both names when no suffix can fit on the requested filename.
    group, k, strength, count, collection, memo = header(recovered)
    directory = root / "long external group"
    directory.mkdir()
    manifest = root / "long external.tsv"
    limit = 255 if os.name == "nt" else os.pathconf(directory, "PC_NAME_MAX")
    # The retired case also reopens runs under a long user-supplied scratch root.
    segment = "s" * min(90, limit)
    deep_scratch = scratch / segment / segment / segment
    inspection_path(deep_scratch).mkdir(parents=True)
    for initial, point, temp in (("a", "external-pack-initialized-after-checkpoint", scratch),
                                 ("r", "external-handoff-retired", deep_scratch)):
        external = ["batch", manifest, "--construction", "external", "--batch-members", 1, *construction,
                    "-t", temp, "--temp-capacity-bytes", "256M", "--compute", "off", "--quiet"]
        target = directory / (initial * (limit - len(".gplot")) + ".gplot")
        manifest.write_text(f"{k} {strength} 0 {collection} gplot-v2-grouped {group} {memo} "
                            f"{json.dumps(str(directory), ensure_ascii=False)} {target.name} {count}\n", encoding="utf-8")
        run(*external, point=point, code=86)
        index, = directory.glob(".xchplot2-work-*")
        work = inspection_path(index / target.name)
        assert not inspection_path(target).exists() and (work / "group.partial").is_file()
        if point == "external-handoff-retired":
            assert len(list((work / "retired").iterdir())) == 1
        else:
            assert (work / "external" / "checkpoint").is_file()
        run(*external, "--resume")
        assert digest(inspection_path(target)) == expected
        verify(target)
    print("PASS full-length external group names recover before and after checkpoint retirement", flush=True)

    expanded = Path(run("plot", "-k", 18, *keys, "-S", SEED, "-o", root / "resident growth reference",
                        "--group-members", 5, "--batch-members", 5, "--construction", "incremental",
                        *construction, "--quiet").stdout.strip())
    for entrypoint in ("plot", "batch", "grow"):
        for point in ("external-pack-initialized-after-checkpoint", "external-pack-after-checkpoint"):
            directory = root / ("resident " + entrypoint + " " + point)
            terminal = ["plot", "-k", 18, *keys, "-S", SEED, "-o", directory,
                        "--group-members", 3, "--batch-members", 2, "--construction", "external",
                        *construction, "-t", scratch, "--temp-capacity-bytes", "256M", "--quiet"]
            run(*terminal, point=point, code=86)
            assert not list(directory.glob("*.gplot"))
            checkpoint, = directory.glob("*.external/checkpoint")
            assert b"/terminal-1" in checkpoint.read_bytes()
            if entrypoint == "batch":
                manifest, = directory.glob("xchplot2-job-*.tsv")
                terminal = ["batch", manifest, "--construction", "external", "--batch-members", 1,
                            *construction, "-t", scratch, "--temp-capacity-bytes", "256M", "--quiet"]
            if entrypoint == "grow":
                partial, = directory.glob("*.gplot.partial")
                run("grow", partial.with_suffix(""), "--max-members", 5, "--batch-members", 2,
                    *construction, "-t", scratch, "--temp-capacity-bytes", "256M", "--quiet")
            else:
                run(*terminal, "--resume")
            recovered, = directory.glob("*.gplot")
            assert digest(recovered) == (digest(expanded) if entrypoint == "grow" else expected)
            assert not list(directory.glob("*.partial"))
    print("PASS resident final batch recovery, changed batch cap and further growth", flush=True)

    fixed = root / "fixed cohort packing"
    fixed.mkdir()
    fixed_options = ["--compute", "off", "--construction", "external", "--batch-members", 2,
                     "-t", scratch, "--temp-capacity-bytes", "256M", *construction]
    run("fill", "--directory-only", fixed, "-k", 18, *keys, "-S", SEED, "--group-members", 3, "--max-groups", 1,
        "--max-total-members", 3, *fixed_options, "--quiet", point="external-pack-initialized-after-checkpoint", code=86)
    checkpoint, = fixed.glob("*.external/checkpoint")
    assert b"/terminal-1" in checkpoint.read_bytes() and not list(fixed.glob("*.gplot"))
    run("fill", fixed, "--resume", *fixed_options, "--quiet")
    recovered, = fixed.glob("*.gplot")
    assert header(recovered)[3] == 3
    # A new basename or a child directory must not release a farm's
    # published group for standalone mutation.
    shelf = fixed / "selected shelf"
    shelf.mkdir()
    moved = shelf / "user-selected basename"
    recovered.rename(moved)
    held = digest(moved), moved.stat().st_mtime_ns
    refused = run("grow", moved, "--max-members", 4, *construction, code=2)
    assert "saved farming job" in refused.stderr and (digest(moved), moved.stat().st_mtime_ns) == held
    moved.rename(recovered)
    shelf.rmdir()
    owned = snapshot(fixed)
    refused = run("grow", recovered, "--max-members", 4, *construction, code=2)
    assert "saved farming job" in refused.stderr
    group, k, strength, _, meta, memo = header(recovered)
    intruding = root / "farm-owned output.tsv"
    for fmt, extra in (("gplot-v2", ""), ("raw-v2", ""), ("gplot-v2-grouped", " 4")):
        intruding.write_text(f'{k} {strength} 0 {meta} {fmt} {group} "{memo}" '
                             f'{json.dumps(str(fixed), ensure_ascii=False)} "{recovered.name}"{extra}\n', encoding="utf-8")
        refused = run("batch", intruding, "--resume", "--compute", "off", "--devices", "cpu", code=2)
        assert "saved farming job" in refused.stderr
    assert snapshot(fixed) == owned
    independent = Path(run("plot", "-k", 18, *keys, "-o", fixed, *ordinary).stdout.strip())
    # A legacy-looking spelling alone does not make an independent file a
    # farm publication. Its header and the saved assignments decide that.
    renamed_independent = fixed / ("grow-group-" + "0" * 20 + "-" + "ef" * 32 + ".gplot")
    independent.rename(renamed_independent)
    sibling = renamed_independent.with_name(renamed_independent.name + ".partial")
    independent_digest = digest(renamed_independent)
    sibling.write_bytes(b"PoS2")
    run("grow", renamed_independent, "--max-members", 2, *construction, code=2)
    assert digest(renamed_independent) == independent_digest and sibling.read_bytes() == b"PoS2"
    sibling.write_bytes(b"operator notes")
    try:
        if os.name == "nt":
            with sibling.open("r+b"):
                run("grow", renamed_independent, "--max-members", 2, *construction, code=2)
                assert digest(renamed_independent) == independent_digest and sibling.read_bytes() == b"operator notes"
        run("grow", renamed_independent, "--max-members", 2, *construction, point="publication-ready", code=86)
        assert not renamed_independent.exists() and sibling.read_bytes() == b"operator notes"
        run("grow", renamed_independent, "--max-members", 2, *construction)
        assert header(renamed_independent)[3] == 2 and sibling.read_bytes() == b"operator notes"
    finally:
        sibling.unlink()
    renamed_independent.rename(independent)
    run("status", fixed, "--json")
    run("fill", fixed, "--resume", *fixed_options, "--quiet")
    assert digest(recovered) == owned[recovered.name][-1]
    verify(recovered)
    print("PASS fixed farming cohort resumes its resident final batch", flush=True)

    # The final payload is durable before publication. A crash on either side
    # of the rename must resume without exposing a prefix or changing bytes.
    for mode in ("incremental", "staged", "merged", "external"):
        for point in ("publication-ready", "publication-renamed"):
            directory = root / (mode + " " + point)
            publish = ["plot", "-k", 18, *keys, "-S", SEED, "-o", directory,
                       "--group-members", 3, "--batch-members", 2, "--construction", mode,
                       *construction, "-t", scratch, "--temp-capacity-bytes", "256M", "--quiet"]
            run(*publish, point=point, code=86)
            private = point == "publication-ready"
            output, = directory.glob("*.gplot.partial" if private else "*.gplot")
            assert not list(directory.glob("*.gplot" if private else "*.gplot.partial"))
            assert digest(output) == expected
            before_publish = output.stat()
            result = Path(run(*publish, "--resume").stdout.strip())
            after_publish = result.stat()
            assert digest(result) == expected and not list(directory.glob("*.gplot.partial"))
            assert before_publish.st_ino == after_publish.st_ino, "publication copied or replaced the payload"
            assert before_publish.st_mtime_ns == after_publish.st_mtime_ns, "publication rewrote a completed payload"
    print("PASS atomic publication, occupied-name refusal and rename-boundary recovery", flush=True)

    # Direct NUMA and mixed local generation preserve plot identity without
    # requiring enrollment or listeners.
    cpu = available_cpu_node(devices)
    selectors = [cpu]
    if gpu:
        selectors.append("gpu" + gpu.group(1) + "," + cpu)
    for selector in selectors:
        memory = "8G" if "gpu" in selector else "512M"
        local = ["plot", "-k", 18, *keys, "-S", SEED, "-o", root / ("local " + selector),
                 "--group-members", 3, "--batch-members", 2, "--construction", "staged",
                 *construction, "--devices", selector, "-M", memory, "--compute", "off", "--quiet"]
        run(*local, point="stage-run-committed", code=86)
        recovered = Path(run(*local, "--resume").stdout.strip())
        assert digest(recovered) == expected, selector
        verify(recovered)
        manifest, = recovered.parent.glob("xchplot2-job-*.tsv")
        run("batch", manifest, "--resume", *construction, "--devices", selector, "-M", memory, "--compute", "off", "--quiet")
        assert digest(recovered) == expected
    local_before = snapshot(preview), snapshot(preview_peer)
    local_plan = json.loads(run("plan", *options, "--devices", cpu, "--json").stdout)
    assert local_plan["feasible"] and local_plan["devices_requested"] == cpu
    assert not local_plan["completion_forecast"]["pool_capacity_unconfirmed"]
    assert (snapshot(preview), snapshot(preview_peer)) == local_before
    run("plan", *options, "--devices", cpu, "--compute-broker", "127.0.0.1:1", code=2)
    run("plan", *options, "--devices", cpu, "--compute-ca", root / "missing CA", code=2)
    run("plan", *options, "--devices", cpu, "--compute-local", "off", code=2)
    print("PASS local device selection, shared limits, staged recovery and ordinary byte parity", flush=True)

    if sys.platform == "linux":
        import errno
        import fcntl
        clone = root / "reflinked.gplot"
        try:
            with grouped_one.open("rb") as original, clone.open("xb") as target:
                fcntl.ioctl(target, getattr(fcntl, "FICLONE", 0x40049409), original.fileno())
        except OSError as error:
            if error.errno not in (errno.EOPNOTSUPP, errno.ENOTTY, errno.EXDEV, errno.EINVAL):
                raise
        else:
            before = digest(grouped_one)
            for mode in ("incremental", "staged", "merged"):
                refused = run("grow", clone, "--max-members", 2, *construction, "--construction", mode, code=2)
                assert "shared/reflinked target extents" in refused.stderr, refused.stderr
                assert clone.is_file() and not Path(str(clone) + ".partial").exists()
                assert digest(clone) == before == digest(grouped_one)
        finally:
            clone.unlink(missing_ok=True)

    combined, successive = root / "combined.gplot", root / "successive.gplot"
    growing = root / "growing.gplot"
    for copy in (combined, successive, growing):
        with grouped_one.open("rb") as source, copy.open("xb") as target:
            shutil.copyfileobj(source, target)
        shutil.copymode(grouped_one, copy)
    expanded = run("grow", combined, "--max-members", 3, *construction, "--json", "--phase-timing", "on")
    report = json.loads(expanded.stdout)
    grant, = construction_grants(expanded.stderr)
    assert Path(grant["target"]).samefile(combined) and "ordinal" not in grant, grant
    assert report["batches"] == 1 and report["generated_members"] == report["max_batch_members"] == 2, report
    assert report["new_durable_members"] == 2 and report["inherited_members"] == 1, report
    for target in (2, 3):
        run("grow", successive, "--max-members", target, *construction)
    group_id, k, strength, _, meta, memo = header(grouped_one)
    manifest = root / "fresh-three.tsv"
    manifest.write_text(f'{k} {strength} 0 {meta} gplot-v2-grouped {group_id} "{memo}" '
                        f'{json.dumps(str(root), ensure_ascii=False)} "fresh-three.gplot" 3\n', encoding="utf-8")
    fresh = run("batch", manifest, *construction)
    assert "TiB/hour effective" in fresh.stderr, fresh.stderr
    assert digest(combined) == digest(successive) == digest(root / "fresh-three.gplot")
    manifest.write_text(manifest.read_text(encoding="utf-8").replace("fresh-three.gplot", growing.name), encoding="utf-8")
    extension = run("batch", manifest, *construction, "--resume")
    assert digest(growing) == digest(combined)
    assert "2 new durable members" in extension.stderr and "1 inherited member" in extension.stderr, extension.stderr
    assert "including inherited members" in extension.stderr and "TiB/hour effective" not in extension.stderr, extension.stderr
    run("grow", grouped_one, "--max-members", 3, *construction, point="publication-hidden", code=86)
    assert not grouped_one.exists() and Path(str(grouped_one) + ".partial").is_file()
    concise_grow = run("grow", grouped_one, "--max-members", 3, *construction)
    assert "[grow] 3 members" in concise_grow.stderr
    assert "group_size" in concise_grow.stderr and "chia rpc harvester refresh_plots" in concise_grow.stderr
    assert "members assembled" not in concise_grow.stderr and "Buffers:" not in concise_grow.stderr
    assert header(grouped_one)[3] == 3
    verify(grouped_one)
    grown = digest(grouped_one)
    detailed_grow = run("grow", grouped_one, "--max-members", 3, *construction, "-v", "--no-progress")
    assert "Backend:" in detailed_grow.stderr and "Buffers:" in detailed_grow.stderr
    assert "chia rpc harvester refresh_plots" not in detailed_grow.stderr
    assert "members assembled" not in detailed_grow.stderr
    assert digest(grouped_one) == grown
    # The new locator is private during growth. Neither manifest may
    # regenerate the old filename or treat the checkpoint as a publication.
    grouped_job, = one.glob("xchplot2-job-*.tsv")
    for original, saved_job, runtime, target in ((ordinary_one, ordinary_job, ordinary, 3),
                                                 (grouped_one, grouped_job, construction, 4)):
        renamed = original.rename(original.parent / "reader label")
        for point in ("publication-hidden", "publication-ready"):
            run("grow", renamed, "--max-members", target, *construction, point=point, code=86)
            pending = snapshot(original.parent)
            refused = run("batch", saved_job, "--resume", *runtime, code=2)
            assert "Group construction is pending" in refused.stderr and str(renamed) in refused.stderr
            assert not original.exists() and not renamed.exists() and snapshot(original.parent) == pending
        run("grow", renamed, "--max-members", target, *construction)
        finished = snapshot(original.parent)
        run("batch", saved_job, "--resume", *runtime)
        assert not original.exists() and header(renamed)[3] == target and snapshot(original.parent) == finished
    run("grow", root / "missing.gplot", "--max-members", 2, *construction, code=2)
    assert not (root / "missing.gplot").exists()

    # Reject a corrupt saved identity before changing any peer output.
    before = {path: digest(path) for path in paths}
    corrupted = root / "mismatch.tsv"
    rows[0][5] = "cc" * 32
    corrupted.write_text("\n".join(" ".join(json.dumps(word, ensure_ascii=False) if index in (6, 7, 8) else word
                                            for index, word in enumerate(row)) for row in rows) + "\n", encoding="utf-8")
    run("batch", corrupted, "--resume", *construction, code=2)
    assert all(digest(p) == value for p, value in before.items())
    print("PASS existing-file growth and identity audit", flush=True)

    interrupted = root / "interrupted"
    recover = ["plot", "-k", 18, "-n", 2, *keys, "-o", interrupted,
               "--group-members", 3, "--batch-members", 1, "--construction", "staged", *construction, "--quiet"]
    run(*recover, point="stage-run-committed", code=86)
    recovery_job, = interrupted.glob("xchplot2-job-*.tsv")
    recovery_manifest = recovery_job.read_bytes()
    completed = run(*recover, "--resume")
    assert len(completed.stdout.splitlines()) == 2 and recovery_job.read_bytes() == recovery_manifest
    for name in completed.stdout.splitlines():
        assert header(Path(name))[3] == 3
        verify(Path(name))

    cancelled = root / "cancelled"
    cancel_args = ["plot", "-k", 22, "-n", 6, *keys, "-o", cancelled,
                   "--group-members", 2, "--batch-members", 1, "--construction", "staged",
                   *construction, "--capacity-bytes", "256M", "--verbose", "--progress"]
    cancel_log = root / "cancel.log"
    with cancel_log.open("w+") as log:
        process = subprocess.Popen(command(*cancel_args), stdout=subprocess.PIPE, stderr=log, text=True, encoding="utf-8",
                                   creationflags=subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0)
        try:
            deadline = time.monotonic() + 30
            while "files published;" not in cancel_log.read_text(encoding="utf-8"):
                assert process.poll() is None, cancel_log.read_text(encoding="utf-8")
                assert time.monotonic() < deadline, cancel_log.read_text(encoding="utf-8")
                time.sleep(0.01)
            process.send_signal(signal.CTRL_BREAK_EVENT if os.name == "nt" else signal.SIGINT)
            output = process.communicate(timeout=180)[0]
            assert process.returncode == 4, (process.returncode, output, cancel_log.read_text(encoding="utf-8"))
        finally:
            if process.poll() is None:
                process.kill()
                process.wait()
    cancel_job, = cancelled.glob("xchplot2-job-*.tsv")
    cancel_manifest = cancel_job.read_bytes()
    run(*cancel_args, "--resume", "--no-verbose", "--quiet", "--no-progress")
    assert cancel_job.read_bytes() == cancel_manifest
    assert len(list(cancelled.glob("*.gplot"))) == 6
    verify(next(cancelled.glob("*.gplot")))
    print("PASS process cancellation leaves a resumable grouped job", flush=True)

    fill = ["fill", "--directory-only", *options, *keys, "--seed", SEED, "--quiet"]
    produced = run(*fill)
    farm_outputs = [Path(line) for line in produced.stdout.splitlines()]
    actual = sorted([*preview.glob("*.gplot"), *preview_peer.glob("*.gplot")])
    assert sorted(farm_outputs) == actual, (farm_outputs, actual)
    for directory in (preview, preview_peer):
        members = [header(p)[3] for p in actual if p.parent == directory]
        assert sorted(members) == [1, 2], (directory, members, run("status", directory, "--inspect", "--json").stdout)
    assert private_record(preview, "grow-farm.plan").is_file()
    farm_hashes = {p: digest(p) for p in farm_outputs}
    resumed_paths = [Path(line) for line in run(*fill, "-r").stdout.splitlines()]
    assert sorted(resumed_paths) == actual, (resumed_paths, actual)
    assert all(digest(p) == value for p, value in farm_hashes.items())
    for path in farm_outputs:
        verify(path)
    print("PASS interrupted construction, directory fill, saved-plan resume and full proofs", flush=True)

    # An interrupted initial publication must retain its random identity, and
    # either member must locate the complete job without repeated keys/options.
    farm = root / "saved farm"
    farm.mkdir()
    members = [farm / name for name in ("disk a", "disk b", "disk c")]
    for directory in members:
        directory.mkdir()
    a, b, c = members
    initial = ["fill", "--directory-only", *keys, "-k", 18, "--group-members", 2, "--max-total-members", 3,
               "--max-groups", 2, "--farming-max-eligible-groups", 4, *construction,
               "--construction", "incremental", "--destination-temp", "off", "--quiet", "--", a, b]
    run(*initial, point="farm-plan-published", code=86)
    # A compatible creating build is provenance. Establish that source before
    # constructing files so their authoritative journals bind the same policy.
    foreign_producer = "e" * 64
    for directory in (a, b):
        assert not private_record(directory, "grow-farm.progress").exists()
        for name in ("grow-farm.plan", "grow-farm.plan.next"):
            path = private_record(directory, name)
            if path.exists():
                path.write_bytes(rewrite_plan(path.read_bytes(), producer=foreign_producer))
    resume = ["fill", "-r", "-d", "cpu", "-M", "512M", "-j", 2, "--compute", "off", "--quiet"]
    recovered = run(*resume, b)
    farm_paths = [Path(line) for line in recovered.stdout.splitlines()]
    assert len(farm_paths) == 4 and {p.parent for p in farm_paths} == {a, b}
    original_plan = private_record(a, "grow-farm.plan").read_bytes()
    assert original_plan == private_record(b, "grow-farm.plan").read_bytes()
    # The normal executable must still audit saved keys, identities and
    # completed ordinary output files from this compatible source policy.
    metadata = json.loads(run("plan", "--metadata-only", "--manifest", private_record(a, "grow-farm.plan"), "--json").stdout)
    assert metadata["producer_build"] == foreign_producer and metadata["plan_compatible"]
    assert metadata["schema_version"] == 14 and metadata["plot_format"] == "pos2-1.0"
    legacy = root / "legacy foreign farm.plan"
    legacy.write_bytes(rewrite_plan(original_plan, legacy=True))
    legacy_before = snapshot(a), snapshot(b), legacy.read_bytes()
    legacy_metadata = json.loads(run("plan", "--metadata-only", "--manifest", legacy, "--json").stdout)
    assert legacy_metadata["schema_version"] == 5 and not legacy_metadata["plan_compatible"]
    assert legacy_metadata["plot_format"] == metadata["plot_format"]
    assert legacy_metadata["recovery"]["required_original_build"] == foreign_producer
    assert not legacy_metadata["recovery"]["metadata_upgrade_review_supported"]
    refused_legacy = json.loads(run("plan", "--manifest", legacy, "--json", code=2).stdout)
    assert refused_legacy["metadata_only"] and refused_legacy["recovery"]["plan_requires_original_build"]
    blocked_upgrade = root / "foreign legacy upgrade.plan"
    run("plan", "--manifest", legacy, "--upgrade-job", "--save-plan", blocked_upgrade, "--json", code=2)
    assert not blocked_upgrade.exists()
    assert (snapshot(a), snapshot(b), legacy.read_bytes()) == legacy_before
    def checksummed(rows):
        body = b"".join(rows)
        return body + hashlib.sha256(body).hexdigest().encode() + b"\n"

    def quoted(value):
        return b'"' + value.encode().replace(b"\\", b"\\\\").replace(b'"', b'\\"') + b'"'

    rows = farming_plan_rows(original_plan[:-65])
    foreign_format = root / "other plot format.plan"
    other = list(rows)
    other[0] = other[0].replace(b"pos2-1.0", b"example-9")
    foreign_format.write_bytes(checksummed(other))
    unchanged = snapshot(a), snapshot(b), foreign_format.read_bytes()
    inspected = json.loads(run("plan", "--metadata-only", "--manifest", foreign_format, "--json").stdout)
    assert inspected["plot_format"] == "example-9" and not inspected["plan_compatible"]
    assert inspected["recovery"]["kind"] == "matching-plot-format-required"
    assert not inspected["recovery"]["metadata_upgrade_review_supported"]
    blocked = run(*resume, "--manifest", foreign_format, code=2)
    assert "example-9" in blocked.stderr and "pos2-1.0" in blocked.stderr
    assert unchanged == (snapshot(a), snapshot(b), foreign_format.read_bytes())
    assert rows[8].split()[1] == b"1" and rows[13] == b"0\n"
    no_metadata = list(rows)
    no_metadata[8] = no_metadata[8].split()[0] + b" 0\n"
    del no_metadata[9:14]
    multiline = list(rows)
    extra_assumption = 'line one\n0\nline two "quoted" and \\ slash'
    count, _, assumptions = multiline[12].partition(b" ")
    multiline[12] = (str(int(count) + 1).encode() + b" " + assumptions.removesuffix(b"\n") + b" " +
                     quoted(extra_assumption) + b"\n")
    for name, variant in (("without metadata", no_metadata), ("multiline metadata", multiline)):
        variant_path = root / ("legacy " + name + ".plan")
        variant_path.write_bytes(rewrite_plan(checksummed(variant), legacy=True))
        inspected_variant = json.loads(run("plan", "--metadata-only", "--manifest", variant_path, "--json").stdout)
        assert inspected_variant["schema_version"] == 5 and not inspected_variant["plan_compatible"]
        if name == "without metadata":
            assert inspected_variant["farming_profile"] is None
        else:
            assert inspected_variant["farming_profile"]["assumptions"][-1] == extra_assumption
    scoped = list(rows)
    scoped[13] = (b"1 18 2 0 " + quoted(scope["method"]) + b" " + str(scope["margin"]).encode() + b" " +
                  quoted(scope["host_name"]) + b" " + quoted(scope["captured_at"]) + b"\n")
    try:
        rewrite_plan(checksummed(scoped), legacy=True)
    except AssertionError as error:
        assert "scoped calibration" in str(error)
    else:
        raise AssertionError("legacy fixture conversion discarded reader calibration scope")
    unsupported = root / "unsupported model farm.plan"
    unsupported.write_bytes(rewrite_plan(original_plan, model="unknown-farming-model"))
    run("plan", "--metadata-only", "--manifest", unsupported, "--json", code=2)
    for directory in (a, b):
        assert not private_record(directory, "grow-farm.plan.next").exists()
        if os.name != "nt":
            assert private_record(directory, "grow-farm.plan").stat().st_mode & 0o777 == 0o600
    # A worker upgrade or rollback must leave a mismatched job inspectable.
    for directory in (a, b):
        private_record(directory, "grow-farm.plan").write_bytes(foreign_format.read_bytes())
    foreign_before = snapshot(a), snapshot(b)
    check_other_format_diagnosis(run, a, private_record(a, "grow-farm.plan"))
    assert (snapshot(a), snapshot(b)) == foreign_before
    # Rewriting only the producer makes the journal's policy digest foreign.
    # Refuse that incoherent fixture without writes, then restore the exact
    # original plans. Local seals are authoritative and must remain intact.
    for directory in (a, b):
        private_record(directory, "grow-farm.plan").write_bytes(rewrite_plan(original_plan, producer="f" * 64))
    foreign_before = snapshot(a), snapshot(b)
    foreign_progress = run(*resume, b, a, code=2)
    assert "farming progress belongs to a foreign source policy" in foreign_progress.stderr
    assert (snapshot(a), snapshot(b)) == foreign_before
    for directory in (a, b):
        private_record(directory, "grow-farm.plan").write_bytes(original_plan)
    foreign_outputs = {path: digest(path) for path in farm_paths}
    assert set(run(*resume, b, a).stdout.splitlines()) == set(map(str, farm_paths))
    assert all(private_record(directory, "grow-farm.plan").read_bytes() == original_plan for directory in (a, b))
    assert {path: digest(path) for path in farm_paths} == foreign_outputs
    before = snapshot(a, observations=False), snapshot(b, observations=False)
    assert set(run(*resume, "--manifest", private_record(b, "grow-farm.plan")).stdout.splitlines()) == set(map(str, farm_paths))
    assert set(run(*resume, cwd=b).stdout.splitlines()) == set(map(str, farm_paths))
    assert (snapshot(a, observations=False), snapshot(b, observations=False)) == before, "keyless recovery rewrote the saved job or completed plots"
    before = snapshot(a), snapshot(b)
    for path in farm_paths:
        verify(path)
    run(*resume, b, "-S", "cd" * 32, code=2)
    assert (snapshot(a), snapshot(b)) == before
    for changed in (["--max-total-members", 4], ["--max-groups", 3], ["--capacity-bytes", "96M"]):
        run(*resume, b, *changed, code=2)
        assert (snapshot(a), snapshot(b)) == before, "changed extent mutated the saved job"

    candidates = json.loads(run("plan", "--json").stdout)
    assert candidates["destination_candidates"] and isinstance(candidates["destinations"], list)
    for candidate in candidates["destinations"]:
        assert candidate["media"] in ("SSD", "HDD", "unknown")
        if candidate.get("transport") == "NVMe":
            assert candidate["media"] == "SSD"
    paths_file = farm / "destinations.txt"
    paths_file.write_text(f"{b}\n{a}\n", encoding="utf-8")
    selected = json.loads(run("plan", "--paths-from", paths_file, "--json").stdout)
    streamed = json.loads(run("plan", "--paths0-from", "-", "--json", input=f"{a}\0{b}\0").stdout)
    assert selected == streamed and len(selected["destinations"]) == 2
    run("plan", "--paths-from", "-", input="", code=2)
    many = farm / "inventory roots"
    many.mkdir()
    roots = [many / str(i) for i in range(1025)]
    for directory in roots:
        directory.mkdir()
    (roots[-1] / "last.plot").write_bytes(b"unidentified")
    survey = json.loads(run("plan", "--inventory", roots[0], "--paths-from", "-", "-M", "512M", "--json",
                            input="".join(f"{path}\n" for path in roots[1:])).stdout)
    assert [Path(root["path"]) for root in survey["roots"]] == roots
    assert [(plot["root"], plot["relative_path"]) for plot in survey["plots"]] == [(len(roots) - 1, "last.plot")]
    configured = many / "farm.yaml"
    configured.write_text("harvester:\n  plot_directories:\n" + "".join(f"  - {json.dumps(str(path), ensure_ascii=False)}\n" for path in roots), encoding="utf-8")
    survey = json.loads(run("plan", "--inventory", "--farm-config", configured, "-M", "512M", "--json").stdout)
    configured_roots = [Path(root["path"]) for root in survey["roots"]]
    assert configured_roots == sorted(roots, key=str)
    assert [(configured_roots[plot["root"]], plot["relative_path"]) for plot in survey["plots"]] == [(roots[-1], "last.plot")]
    limited = run("fill", "--plan-only", "--directory-only", "--paths0-from", "-", "-M", "16M",
                  input="".join(f"{path}\0" for path in roots), code=2)
    assert "farming destination metadata exceeds --max-host-ram" in limited.stderr
    assert "select fewer destinations" in limited.stderr and str(len(roots)) in limited.stderr
    print("PASS private replicated jobs, path lists and keyless recovery from any member", flush=True)

    # Publication precedes opening the compute connection. Preserve that saved
    # owner namespace when recovery switches to a local producer.
    owned, control = farm / "compute owner", farm / "owner control"
    owned.mkdir()
    control.mkdir()
    owner = "farm-owner"
    owned_options = ["--directory-only", *keys, "-k", 18, "--group-members", 1, "--max-total-members", 1,
                     "--max-groups", 1, *construction, "--quiet"]
    run("fill", *owned_options, "-S", SEED, "--compute-broker", "127.0.0.1:1",
        "--compute-owner-id", owner, "--compute-ca", farm / "unused-ca",
        "--compute-cert", farm / "unused-cert", "--compute-key", farm / "unused-key",
        owned, point="farm-plan-published", code=86)
    owned_path = Path(run(*resume, owned).stdout.strip())
    scoped_seed = hashlib.sha256(b"xchplot2-pool-storage-owner-v1" + bytes.fromhex(SEED) + owner.encode()).hexdigest()
    control_path = Path(run("fill", *owned_options, "--compute", "off", "-S", scoped_seed, control).stdout.strip())
    assert digest(owned_path) == digest(control_path), "changing compute provider changed saved plot identities"
    verify(owned_path)
    print("PASS keyless local recovery preserves the saved compute owner namespace", flush=True)

    offline = farm / "disk b offline"
    b.rename(offline)
    before_a = snapshot(a)
    run(*resume, a, code=2)
    assert snapshot(a) == before_a
    available_before = snapshot(a, observations=False)
    partial = run(*resume, "--allow-missing", a, code=4)
    assert set(partial.stdout.splitlines()) == {str(p) for p in farm_paths if p.parent == a}
    assert f"waiting for destination: {b}" in partial.stderr
    assert snapshot(a, observations=False) == available_before
    unavailable = json.loads(run("plan", "--json", a, code=2).stdout)
    assert [d["available"] for d in unavailable["destinations"]] == [True, False]
    # An empty directory at an absent mountpoint is not the saved volume.
    b.mkdir()
    run(*resume, a, code=2)
    assert not list(b.iterdir())
    foreign = b / "grow-farm.plan"
    foreign.write_bytes(b"another job at the missing drive's mountpoint")
    replaced = snapshot(b)
    run(*resume, "--allow-missing", a, code=4)
    assert snapshot(b) == replaced and snapshot(a, observations=False) == available_before
    foreign.unlink()
    b.rmdir()
    offline.rename(b)
    assert set(run(*resume, a).stdout.splitlines()) == set(map(str, farm_paths))
    print("PASS unavailable members remain pending and replaced mountpoints receive no writes", flush=True)

    # Expansion on shared storage also accounts for the existing family's
    # workload. Completed fixed extents release their unused capacity quota.
    original_hashes = {p: digest(p) for p in farm_paths}
    before = tuple(snapshot(directory) for directory in members)
    expansion_review = farm / "expansion.plan"
    expansion = json.loads(run("plan", c, b, a, "--save-plan", expansion_review, "--json").stdout)
    assert expansion["feasible"] and len(expansion["destinations"]) == 3
    assert tuple(snapshot(directory) for directory in members) == before
    run(*resume, a, c, code=2)
    assert tuple(snapshot(directory) for directory in members) == before
    assert SEED not in expansion_review.read_text(encoding="utf-8")
    run("fill", "-F", expansion_review, "-d", "cpu", "-M", "512M", "-j", 2, "--quiet",
        point="farm-plan-published:2", code=86)
    assert all(digest(p) == value for p, value in original_hashes.items())
    extended = run(*resume, c)
    all_paths = [Path(line) for line in extended.stdout.splitlines()]
    assert len(all_paths) == 6 and {p.parent for p in all_paths} == set(members)
    assert all(digest(p) == value for p, value in original_hashes.items())
    revised = private_record(c, "grow-farm.plan").read_bytes()
    assert revised != original_plan and all(private_record(d, "grow-farm.plan").read_bytes() == revised for d in members)
    identities = {(header(p)[0], header(p)[4], index) for p in all_paths for index in range(header(p)[3])}
    assert len(identities) == sum(header(p)[3] for p in all_paths), "expansion reused an existing plot identity"
    for path in all_paths:
        if path.parent == c:
            verify(path)
    # Independent seals stay in local journals, so the original policy is
    # still the expansion's exact parent after the added drive finishes.
    original_revision = shlex.split(farming_plan_rows(original_plan[:-65])[5].decode("utf-8"))
    expanded_revision = shlex.split(farming_plan_rows(revised[:-65])[5].decode("utf-8"))
    assert int(expanded_revision[1]) == int(original_revision[1]) + 1
    assert expanded_revision[2] == hashlib.sha256(original_plan[:-65]).hexdigest()
    expanded_hashes = {path: digest(path) for path in all_paths}
    private_record(b, "grow-farm.plan").write_bytes(original_plan)
    assert set(run(*resume, b).stdout.splitlines()) == set(map(str, all_paths))
    assert all(private_record(directory, "grow-farm.plan").read_bytes() == revised for directory in members)
    assert {path: digest(path) for path in all_paths} == expanded_hashes

    # Advance through a normal reviewed objective change under the same
    # storage, membership and harvester limits. The original is now an actual
    # non-parent ancestor; an active member cannot roll the current job back.
    lineage_review = farm / "lineage.plan"
    lineage_before = tuple(snapshot(directory) for directory in members)
    lineage = json.loads(run("plan", c, "--farming-objective", "latency", "--save-plan", lineage_review, "--json").stdout)
    assert lineage["feasible"] and lineage["objective"] == "latency"
    assert tuple(snapshot(directory) for directory in members) == lineage_before
    run("fill", "--from-plan", lineage_review, "--compute", "off", "-d", "cpu", "-M", "512M", "-j", 2, "--quiet")
    newer = private_record(c, "grow-farm.plan").read_bytes()
    newer_revision = shlex.split(farming_plan_rows(newer[:-65])[5].decode("utf-8"))
    assert int(newer_revision[1]) == int(expanded_revision[1]) + 1
    assert newer_revision[2] == hashlib.sha256(revised[:-65]).hexdigest()
    assert all(private_record(directory, "grow-farm.plan").read_bytes() == newer for directory in members)
    assert {path: digest(path) for path in all_paths} == expanded_hashes
    revised = newer
    private_record(b, "grow-farm.plan").write_bytes(original_plan)
    ancestor_before = tuple(snapshot(directory) for directory in members)
    run(*resume, b, code=2)
    assert tuple(snapshot(directory) for directory in members) == ancestor_before
    private_record(b, "grow-farm.plan").write_bytes(revised)
    revision_before = tuple(snapshot(directory) for directory in members)
    run("fill", "--from-plan", expansion_review, "-d", "cpu", "--quiet", code=2)
    assert tuple(snapshot(directory) for directory in members) == revision_before
    corrupt = bytearray(revised)
    corrupt[-2] = ord("0") if corrupt[-2] != ord("0") else ord("1")
    private_record(b, "grow-farm.plan").write_bytes(corrupt)
    corrupt_before = tuple(snapshot(directory) for directory in members)
    run(*resume, a, code=2)
    assert tuple(snapshot(directory) for directory in members) == corrupt_before
    private_record(b, "grow-farm.plan").write_bytes(revised)
    print("PASS expansion preserves old plots, accounts for the whole farm and recovers partial publication", flush=True)

    relocated = farm / "disk a moved"
    a.rename(relocated)
    run(*resume, b, code=2)
    before = tuple(snapshot(directory) for directory in (relocated, b, c))
    relocation_review = farm / "relocation.plan"
    moving = json.loads(run("plan", "--relocate", "." + os.sep + a.name + os.sep, relocated.name,
                            "--save-plan", relocation_review, "--json", cwd=farm).stdout)
    assert moving["feasible"] and moving["destinations"][0]["directory"] == str(relocated)
    assert tuple(snapshot(directory) for directory in (relocated, b, c)) == before
    moved = run("fill", "--from-plan", relocation_review, "--compute", "off", "-d", "cpu", "-M", "512M", "--quiet")
    moved_paths = [Path(line) for line in moved.stdout.splitlines()]
    assert len(moved_paths) == 6 and all(p.exists() for p in moved_paths)
    for path, value in original_hashes.items():
        assert digest(relocated / path.name if path.parent == a else path) == value
    assert private_record(relocated, "grow-farm.plan").read_bytes() == private_record(c, "grow-farm.plan").read_bytes()
    run(*resume, c)
    other_job = farm / "different job"
    other_job.mkdir()
    run("fill", "--directory-only", *keys, "-k", 18, "--max-total-members", 1, "--max-groups", 1, *construction, "--quiet", other_job)
    before = snapshot(relocated), snapshot(other_job)
    run("plan", relocated, other_job, code=2)
    assert (snapshot(relocated), snapshot(other_job)) == before
    print("PASS explicit relocation and conflicting-job rejection", flush=True)

    # A copied destination changes native identity. Its control intent and
    # stopped owner must survive interruption while the approved move commits.
    for index, point in enumerate(("farm-control-published", "farm-owner-handoff-heartbeat")):
        run("pause", relocated, "--destination", relocated, "--quiet", "--config", profile_config)
        copied = farm / ("copied native destination " + str(index))
        source = farm / ("offline copy source " + str(index))
        copy_farm_destination(relocated, copied)
        assert copied.stat().st_ino != relocated.stat().st_ino
        relocated.rename(source)
        source_snapshot = snapshot(source)
        copied_hashes = {path.name: digest(path) for path in copied.glob("*.gplot")}
        review_path = farm / ("native handoff " + str(index) + ".plan")
        before = tuple(snapshot(directory) for directory in (copied, b, c))
        review = json.loads(run("plan", "--relocate", relocated, copied, "--save-plan", review_path, "--json").stdout)
        assert review["feasible"] and tuple(snapshot(directory) for directory in (copied, b, c)) == before
        run("fill", "--from-plan", review_path, "--compute", "off", *construction, "--quiet", point=point, code=86)
        pending_before = tuple(snapshot(directory) for directory in (copied, b, c))
        pending = json.loads(run("status", copied, "--json", code=(0, 2)).stdout)
        refused = run("fill", "--cancel-update", copied, code=2)
        assert "destination move" in refused.stderr, refused
        assert tuple(snapshot(directory) for directory in (copied, b, c)) == pending_before
        assert pending["update_status"] != "unavailable", pending
        run(*resume, copied)
        status = json.loads(run("status", copied, "--inspect", "--json").stdout)
        moved = next(item for item in status["destinations"] if item["directory"] == str(copied))
        assert moved["control"] == "paused" and moved["owner"]["status"] == "stopped"
        assert not moved["owner"]["lock_held"] and not moved["owner"]["local_process_proven"]
        assert {path.name: digest(path) for path in copied.glob("*.gplot")} == copied_hashes
        assert snapshot(source) == source_snapshot, "native handoff changed the offline source copy"
        run("resume", copied, "--destination", copied, "--policy-only", "--quiet")
        status = json.loads(run("status", copied, "--json").stdout)
        moved = next(item for item in status["destinations"] if item["directory"] == str(copied))
        assert moved["control"] == "active"
        verify(next(copied.glob("*.gplot")))
        relocated = copied
    print("PASS interrupted native copies preserve controls, owner observations and plot proofs", flush=True)

    # An offline member cannot commit an incomplete preparation. Once the
    # grants are published, its peer may finish only its saved assignments
    # while retaining the exact global policy until both members return.
    # Disable shared scratch so either drive can use its grant independently
    # of which one received the first construction checkpoint.
    for point, mode in (("farm-plan-before-publication", "incremental"), ("farm-plan-all-staged", "incremental"),
                        ("farm-target-prepared", "incremental"), ("farm-target-identified", "incremental"),
                        ("farm-target-identified", "merged"), ("initialized", "incremental")):
        # The explicit merge uses the same bounded I/O windows after a restart.
        recovery = [*resume, "--window-bytes", "64K", "--checkpoint-bytes", "64K"] if mode == "merged" else resume
        interrupted = farm / (point if mode == "incremental" else f"{mode}-{point}")
        interrupted.mkdir()
        left, right = interrupted / "left", interrupted / "right"
        left.mkdir()
        right.mkdir()
        run("fill", "--directory-only", *keys, "-k", 18, "--group-members", 2, "--max-total-members", 1,
            "--max-groups", 1, *construction, "--construction", mode, "--destination-temp", "off",
            "--quiet", left, right, point=point, code=86)
        if point in ("farm-target-prepared", "farm-target-identified"):
            pattern = ".partial.*" if point == "farm-target-prepared" else "*.gplot.partial"
            # Two lanes can prepare concurrently. Take a fully installed identity
            # from whichever lane reached this boundary, regardless of its peer.
            candidates = [path for directory in (left, right) for path in directory.glob(pattern)]
            for marker in candidates:
                if not HEADER.size <= marker.stat().st_size <= HEADER.size + 255:
                    continue
                data = marker.read_bytes()
                magic, version, _, _, _, members, _, offset, memo = HEADER.unpack_from(data)
                if (magic == b"PoS2" and version == (0xf4 if mode == "merged" else 0xf0) and
                    members == 0 and offset == len(data) == HEADER.size + memo):
                    break
            else:
                raise AssertionError(f"missing durable {mode} identity at {point}: {candidates}")
            if point == "farm-target-prepared":
                # POSIX and Windows choose different names for the same
                # unpublished temporary. Either can return on a portable drive.
                name = ".partial.A1b2C3" if os.name == "nt" else ".partial.18446744073709551615"
                alternate = marker.with_name(name)
                with alternate.open("xb") as output:
                    output.write(data)
                prepared = [(path, path.stat().st_ino) for path in (marker, alternate)]
            if marker.parent == left:
                left, right = right, left
        if point == "farm-plan-before-publication":
            # The controller failpoint follows joined staging. Remove one
            # copy to retain recovery coverage for a partially staged job.
            assert private_record(left, "grow-farm.plan.next").read_bytes() == private_record(right, "grow-farm.plan.next").read_bytes()
            private_record(right, "grow-farm.plan.next").unlink()
        pending = interrupted / "offline"
        right.rename(pending)
        before = snapshot(left)
        available_hashes = {}
        if point.startswith("farm-plan-"):
            stopped = run(*recovery, "--allow-missing", left, code=2)
            assert "--allow-missing" not in stopped.stderr and "Reconnect" in stopped.stderr, stopped
            status = json.loads(run("status", left, "--inspect", "--json", code=2).stdout)
            assert "Reconnect" in status["diagnosis"]["next_safe_action"], status["diagnosis"]
            assert all("--allow-missing" not in lane["next_action"] for lane in status["destinations"])
            waiting = run("plan", left, code=2)
            assert "Reconnect" in waiting.stdout and "--allow-missing" not in waiting.stdout, waiting
            preview = json.loads(run("plan", left, "--json", code=2).stdout)
            assert "Reconnect" in preview["next_action"] and "--allow-missing" not in preview["next_action"]
            assert snapshot(left) == before
        else:
            saved_plan = private_record(left, "grow-farm.plan").read_bytes()
            offline_before = snapshot(pending)
            available = run(*recovery, "--allow-missing", left, code=4)
            available_paths = [Path(line) for line in available.stdout.splitlines()]
            assert len(available_paths) == 1 and available_paths[0].parent == left and header(available_paths[0])[3] == 1
            assert sorted(left.glob("*.gplot")) == available_paths and not right.exists()
            assert f"waiting for destination: {right}" in available.stderr
            assert private_record(left, "grow-farm.plan").read_bytes() == saved_plan
            assert not private_record(left, "grow-farm.plan.next").exists()
            assert snapshot(pending) == offline_before, "partial recovery changed an unavailable member"
            available_hashes = {path: digest(path) for path in available_paths}
        pending.rename(right)
        if point == "farm-target-identified":
            # Changing the bytes at the writer's exact original spelling
            # revokes its evidence. Retain both the file and healthy outputs.
            held = interrupted / "original construction header"
            marker.rename(held)
            for occupant in (b"", b"operator notes", data[:4]):
                marker.write_bytes(occupant)
                before = marker.stat()
                refused = run(*recovery, right, code=2)
                assert "occupied by an unverified file" in refused.stderr and str(marker) in refused.stderr
                after = marker.stat()
                assert marker.read_bytes() == occupant and (before.st_ino, before.st_mtime_ns) == (after.st_ino, after.st_mtime_ns)
                assert all(digest(path) == value for path, value in available_hashes.items())
                marker.unlink()
            held.rename(marker)
        if point == "farm-plan-before-publication":
            run(*recovery, right, code=2)  # This member has no recovery copy.
        finished = run(*recovery, left if point == "farm-plan-before-publication" else right)
        paths = [Path(line) for line in finished.stdout.splitlines()]
        assert len(paths) == 2 and all(header(path)[3] == 1 for path in paths)
        assert private_record(left, "grow-farm.plan").read_bytes() == private_record(right, "grow-farm.plan").read_bytes()
        assert not private_record(left, "grow-farm.plan.next").exists() and not private_record(right, "grow-farm.plan.next").exists()
        assert all(digest(path) == value for path, value in available_hashes.items()), "returning member changed healthy completed output"
        if point == "farm-target-prepared":
            # The unpublished temporary is no authority to reuse or remove it.
            assert all(path.read_bytes() == data and path.stat().st_ino == inode for path, inode in prepared)
        if point in ("farm-target-prepared", "farm-target-identified", "initialized"):
            for path in paths:
                verify(path)
        if point == "farm-plan-before-publication":
            # Completed jobs from the top-level layout keep that layout even
            # when an empty private metadata directory is already present.
            private_record(left, "grow-farm.plan").rename(left / "grow-farm.plan")
            mixed = snapshot(left), snapshot(right)
            refused = run(*recovery, left, code=2)
            assert "conflicting metadata layouts" in refused.stdout + refused.stderr
            assert (snapshot(left), snapshot(right)) == mixed, "mixed layouts changed a completed job"
            private_record(right, "grow-farm.plan").rename(right / "grow-farm.plan")
            legacy_before = snapshot(left, observations=False), snapshot(right, observations=False)
            assert set(run(*recovery, right, point="publication-hidden").stdout.splitlines()) == set(map(str, paths))
            assert (snapshot(left, observations=False), snapshot(right, observations=False)) == legacy_before, "legacy completed recovery moved or rewrote records"
            private_record(left, "grow-farm.plan").write_bytes((left / "grow-farm.plan").read_bytes())
            conflict = snapshot(left), snapshot(right)
            for operation in (("plan", left, "--json"), (*recovery, left)):
                refused = run(*operation, code=2)
                assert "both legacy and private farming metadata" in refused.stdout + refused.stderr
            assert (snapshot(left), snapshot(right)) == conflict, "conflicting private/top-level records changed the job"
            private_record(left, "grow-farm.plan").unlink()
    print("PASS staged-job recovery and unfinished partial recovery preserve the saved extent", flush=True)
    if suite == "all":
        check_farm(run, command, verify, root)


def replot_command(binary, name, *args):
    options = list(map(str, args))
    # Standalone inventory and live status both start the Python RPC reader.
    # Construction has its own reviewed grants and default-limit scenarios.
    if name != "doctor" and ("--inventory" in options or "--live" in options) and "-M" not in options and "--max-host-ram" not in options:
        options.extend(["-M", "2G"])
    return [str(binary), name, "--config", os.devnull, *options]


def check_replot_reader_discovery(run, directory, farm, reader, executable, options):
    area = directory / "reader lookup"
    cwd, skipped, installed = (area / name for name in ("working directory", "not executable", "installed CLI"))
    for path in (cwd, skipped, installed):
        path.mkdir(parents=True)
    unexpected = area / "unexpected Chia invocation"
    (cwd / "chia").write_text("#!/bin/sh\n: > " + shlex.quote(str(unexpected)) + "\nexit 91\n", encoding="utf-8")
    (cwd / "chia").chmod(0o700)
    (skipped / "chia").touch(mode=0o600)
    link = installed / "chia"
    link.symlink_to(executable)
    home = area / "account"
    default_root = home / ".chia/mainnet"
    shutil.copytree(reader, default_root)
    environment = {"PATH": os.pathsep.join(("", str(skipped), str(installed))), "HOME": str(home), "CHIA_ROOT": ""}
    before = snapshot(farm)

    def preview(operation, *args, code=0, **overrides):
        return run(operation, "--replot", *options, *args, "--json", code=code, cwd=cwd,
                   environment={**environment, **overrides})

    profile = area / "discovered profile.json"
    setup = json.loads(preview("plan", "--save-profile", profile).stdout)
    assert not setup["resource_preparation"]["missing"], setup
    route, = json.loads(profile.read_text(encoding="utf-8"))["farm_adapters"]["routes"]
    assert Path(route["root"]) == default_root and Path(route["executable"]) == executable, route
    linked_profile = area / "explicit profile.json"
    preview("plan", "--chia-root", "~/.chia/mainnet", "--chia-executable", link, "--save-profile", linked_profile)
    explicit_route, = json.loads(linked_profile.read_text(encoding="utf-8"))["farm_adapters"]["routes"]
    assert explicit_route == route, explicit_route
    link.unlink()
    link.symlink_to(cwd / "chia")
    try:
        review = json.loads(preview("fill", "--plan-only", "--harvester", linked_profile).stdout)
        assert review["feasible"] and review["selected_source_files"] == 1 and not unexpected.exists(), review
    finally:
        link.unlink()
        link.symlink_to(executable)
    missing = area / "missing"
    cases = [
        ((), {"CHIA_ROOT": str(reader), "HOME": str(missing)}),
        (("--chia-root", reader), {"CHIA_ROOT": str(missing)}),
        (("--chia-executable", executable), {"CHIA_ROOT": str(reader), "PATH": str(cwd)}),
        (("--chia-executable", link), {"CHIA_ROOT": str(reader), "PATH": str(cwd)}),
        (("--chia-root", "~/.chia/mainnet"), {"CHIA_ROOT": str(missing)}),
        (("--harvester", profile), {"CHIA_ROOT": str(missing), "PATH": str(cwd)}),
    ]
    for args, overrides in cases:
        review = json.loads(preview("fill", "--plan-only", *args, **overrides).stdout)
        assert review["feasible"] and review["selected_source_files"] == 1, review
    for flag in ("--chia-root", "--chia-executable"):
        failed = preview("plan", flag, missing, code=2)
        assert str(missing) in failed.stderr, failed.stderr
        assert flag in preview("plan", flag, "", code=2).stderr
    custom = preview("plan", "--farm-adapter", "gigahorse", "--harvester", "local", PATH=str(cwd), code=2)
    assert "--chia-executable" in custom.stderr and not unexpected.exists(), custom.stderr

    # PATH can be isolated here. The system package locations can contain a real Chia installation.
    if not any(os.access(path, os.X_OK) for path in ("/usr/bin/chia", "/usr/local/bin/chia")):
        failed = preview("plan", PATH=str(skipped), code=2)
        assert "Could not find the Chia CLI" in failed.stderr and "--chia-executable" in failed.stderr, failed.stderr
        partial = area / "incomplete profile.json"
        setup = json.loads(preview("plan", "--save-profile", partial, PATH=str(skipped)).stdout)
        assert any(need["group"] == "local-reader" for need in setup["resource_preparation"]["missing"])
        assert "farm_adapters" not in json.loads(partial.read_text(encoding="utf-8"))
        local_cli = home / ".local/bin/chia"
        local_cli.parent.mkdir(parents=True)
        local_cli.symlink_to(executable)
        review = json.loads(preview("fill", "--plan-only", PATH="").stdout)
        assert review["feasible"] and review["selected_source_files"] == 1, review
        failed = preview("plan", "--chia-executable", missing, PATH="", code=2)
        assert str(missing) in failed.stderr and not unexpected.exists(), failed.stderr
    clean_home = area / "new account"
    clean_home.mkdir()
    failed = preview("plan", HOME=str(clean_home), PATH=str(skipped), code=2)
    assert str(clean_home / ".chia/mainnet/config/config.yaml") in failed.stderr and "--chia-root" in failed.stderr, failed.stderr
    hint = shlex.split(failed.stderr.rsplit(", use ", 1)[-1])
    assert hint == [failed.args[0], "plan", "--replot", "--no-discover-farm", "DIR"], failed.stderr
    assert snapshot(farm) == before
    return {"PATH": str(installed), "CHIA_ROOT": str(reader)}, {"PATH": str(cwd), "CHIA_ROOT": str(missing)}


def check_farm_exports(run, root):
    area = root / "public exports"
    source, other = area / "source", area / "other farm"
    source.mkdir(parents=True)
    private = other / ".xchplot2"
    private.mkdir(mode=0o700, parents=True)
    old = other / "user profile.json"
    old.write_bytes(b"existing user profile")
    before = snapshot(other)
    survey = area / "survey.plan"
    for args in (("plan", source, "--save-plan", private / "grow-farm.plan.next"),
                 ("plan", source, "--save-plan", source / "grow-replot.review"),
                 ("plan", "--inventory", source, "--save-plan", other / "grow-replot.plan"),
                 ("plan", "--inventory", source, "--save-profile", private / "setup.json", "--save-plan", survey),
                 ("plan", "--save-profile", other / "grow-farm.plan.next"),
                 ("plan", source, "--replot", "--save-profile", other / "grow-replot.review"),
                 ("plan", source, "--replot", "--save-plan", private / "unused.plan")):
        refused = run(*args, code=2)
        assert "reserved" in refused.stderr and snapshot(other) == before
        assert not survey.exists() and not list(source.iterdir())
    run("plan", "--save-profile", old, "--compute", "off", code=2)
    assert snapshot(other) == before
    run("plan", "--inventory", source, "--save-plan", survey, "--quiet")
    assert json.loads(survey.read_text(encoding="utf-8"))["complete"] and not list(source.iterdir())


def check_existing_group_registry(run, directory, legacy, executable, profile, options):
    area = directory / "existing group registry"
    parent, child = area / "plots", area / "plots" / "legacy plots"
    output, producer, reader = area / "destination", area / "producer", area / "reader"
    child.mkdir(parents=True)
    output.mkdir()
    producer.mkdir()
    (reader / "config").mkdir(parents=True)
    (reader / "config/config.yaml").write_text("self_hostname: localhost\nharvester:\n  num_threads: 1\n  plot_directories:\n" +
        "".join("  - " + json.dumps(str(path)) + "\n" for path in (parent, child)), encoding="utf-8")
    adapter = ["--chia-root", reader, "--chia-executable", executable]
    keys = ["-f", FARMER, "--pool-ph", POOL, "-S", SEED]
    run("fill", "--directory-only", producer, *keys, *options, "--collection", 7, "--group-members", 2, "--max-total-members", 2, "--quiet")
    existing = parent / "existing.gplot"
    shutil.copy(next(producer.glob("*.gplot")), existing)
    assert header(existing)[3:5] == (2, 7)
    source = child / "legacy.plot"
    source.write_bytes(legacy)
    originals = snapshot(parent)
    def flags(**values):
        (reader / "fixture.json").write_text(json.dumps({"roots": list(map(str, (parent, child, output))), **values}), encoding="utf-8")
    flags()
    detected_file = area / "observed profile.json"
    run("plan", "--harvester", "local", *adapter, "--save-profile", detected_file, "--quiet")
    detected = json.loads(detected_file.read_text(encoding="utf-8"))
    assert detected["inventory_available"] and detected["inventory_v1_files"] == 1
    assert detected["inventory_v2_files"] == 1 and detected["inventory_v2_members"] == 2
    inventory = area / "saved.inventory"
    for roots in ((parent, child), (child, parent), ("--discover-farm", parent)):
        catalog = json.loads(run("plan", "--inventory", *roots, *adapter, "--json").stdout)
        entries = {(Path(catalog["roots"][p["root"]]["path"]), p["relative_path"]): p for p in catalog["plots"]}
        assert set(entries) == {(parent, existing.name), (child, source.name)} and len(catalog["plots"]) == 2
        assert entries[parent, existing.name]["members"] == 2 and entries[parent, existing.name]["collection"] == 7
        assert all(p.get("alias_of") is None for p in catalog["plots"])
    run("plan", "--inventory", parent, child, *adapter, "--save-plan", inventory)
    local_profile = area / "profile.json"
    declared = json.loads(json.dumps(profile))
    template = declared["farm_resources"]["workloads"][0]
    declared["farm_resources"]["workloads"] = [
        {**template, "id": workload["id"], "plot_count": workload["plot_count"], "format": workload["format"]}
        for workload in catalog["farm_resources"]["workloads"]]
    local_profile.write_text(json.dumps(declared), encoding="utf-8")
    selectors = ["--replot", inventory, "--harvester", local_profile, *adapter, *options, "--replot-delete-ahead", "off"]
    excluded = run("plan", parent, *selectors, "--replot-exclude-root", child, code=2)
    assert "no supported PoS1 retirement candidates" in excluded.stderr
    included = json.loads(run("plan", parent, *selectors, "--replot-source-root", child, "--json").stdout)
    assert included["feasible"] and included["selected_source_files"] == 1 and included["protected_inventory_entries"] == 1
    for packed, field, reported, expected in ((False, "group_size", 1, 2), (False, "meta_group", 6, 7),
                                             (True, "collection", 6, 7)):
        flags(packed_plots=packed, reported_groups={str(existing): {field: reported}})
        rejected = area / "unconfirmed.inventory"
        for command in (("plan", "--inventory", parent, child, *adapter, "--save-plan", rejected),
                        ("plan", parent, *selectors, "--save-plan", rejected)):
            stale = run(*command, code=2)
            assert str(existing) in stale.stderr and "plot_manager_v2.dat" in stale.stderr
            assert f"reader reported {field}={reported}" in stale.stderr and f"header records {expected}" in stale.stderr
            assert not rejected.exists() and snapshot(parent) == originals
    trace = area / "shared reader calls"
    flags(rpc_trace=str(trace))
    run("fill", output, *selectors, *keys, point="replot-controller-authority-durable", code=86)
    # Between target projection and the next registry scan, the same reader
    # confirms both source directories with one version RPC.
    calls = trace.read_text(encoding="utf-8").splitlines()
    start = next(i + 1 for i, call in enumerate(calls[:-1])
                 if call == "full_node get_blockchain_state" and calls[i + 1] == "harvester get_version")
    assert calls[start:calls.index("harvester get_plots", start)] == ["harvester get_version"] * 2, calls
    flags()
    saved = private_record(output, "grow-replot.review")
    raw_before = digest(saved)
    original = snapshot(output)
    for protected, use in ((child, "source"), (output, "destination")):
        refused = run("fill", "--from-plan", saved, *options, "--exclude-destination", protected, code=2)
        assert f"migration {use} is excluded" in refused.stderr and str(protected) in refused.stderr, refused.stderr
        assert source.exists() and snapshot(output) == original
    check_replot_offline_source(run, saved, parent, output)
    control_path = private_record(output, "grow-farm.plan.next")
    refused = run("plan", "--revalidate", "--from-plan", saved, "--harvester", local_profile, *adapter, *options,
                  "--save-plan", control_path, code=2)
    assert "reserved" in refused.stderr and not control_path.exists() and digest(saved) == raw_before
    missing_reader = area / "missing reader"
    for override in (("--chia-executable", missing_reader), ("--farm-adapter", "gigahorse")):
        direct = run("fill", output, *override, *options, code=2)
        explicit = run("fill", "--from-plan", saved, *override, *options, code=2)
        assert direct.stderr == explicit.stderr and "requires inventory" not in direct.stderr
        if override[0] == "--chia-executable":
            assert str(missing_reader) in direct.stderr
        assert digest(saved) == raw_before and snapshot(parent) == originals
    flags(reported_groups={str(existing): {"group_size": 1}})
    successor = area / "unconfirmed successor.plan"
    for command in (("fill", output, "--harvester", local_profile, "--farm-adapter", "chia", *adapter,
                     "--farm-adapter-timeout-ms", 120000, *options),
                    ("plan", "--revalidate", "--from-plan", saved, "--harvester", local_profile, *adapter, *options,
                     "--save-plan", successor)):
        stale = run(*command, code=2)
        assert str(existing) in stale.stderr and "plot_manager_v2.dat" in stale.stderr
        assert not successor.exists() and snapshot(parent) == originals and digest(saved) == raw_before
    flags()
    run("fill", output, "--harvester", local_profile, "--farm-adapter", "chia", *adapter,
        "--farm-adapter-timeout-ms", 120000, *options)
    assert not source.exists() and digest(existing) == originals[existing.name][-1]
    for selector in ((producer,), (output,)):
        refused = run("fill", *selector, "--farm-adapter-timeout-ms", 120000, *options, code=2)
        assert "requires inventory" in refused.stderr


def check_replot_offline_source(run, review, source_root, destination):
    parked = source_root.with_name("offline reviewed source")
    config = parked.with_name("partially available farm.yaml")
    config.write_text("harvester:\n  plot_directories:\n" + "".join(
        "    - " + json.dumps(str(path), ensure_ascii=False) + "\n" for path in (destination, source_root)), encoding="utf-8")
    before = snapshot(destination)
    source_root.rename(parked)
    try:
        refused = run("plan", "--farm-config", config, "--exclude-destination", source_root, code=2)
        assert str(source_root) in refused.stderr and "complete configured farm" in refused.stderr
        assert snapshot(destination) == before and not source_root.exists()
        for substituted in (False, True):
            if substituted:
                source_root.mkdir()
            status = json.loads(run("status", "--from-plan", review, "--json", code=2).stdout)
            detail = next(row for row in status["current_source_root_observations"] if Path(row["path"]) == source_root)
            assert not detail["matches_reviewed_identity"] and all(row["available"] for row in status["replicas"])
            assert "original source volume" in status["diagnosis"]["next_safe_action"] and snapshot(destination) == before
            if substituted:
                assert not list(source_root.iterdir())
    finally:
        if source_root.exists():
            source_root.rmdir()
        parked.rename(source_root)
    restored = json.loads(run("status", "--from-plan", review, "--json").stdout)
    assert all(row["matches_reviewed_identity"] for row in restored["current_source_root_observations"])


def check_external_review_hint(run, refusal, expected):
    assert "This destination has a reviewed migration" in refusal.stderr and "--from-plan" in refusal.stderr
    if os.name != "nt":
        command = shlex.split(refusal.stderr.split("Inspect it with ", 1)[1].split(". To resume", 1)[0])
        assert len(command) == 4 and command[:3] == [refusal.args[0], "status", "--from-plan"] and Path(command[3]).is_file()
        current = json.loads(run(*command[1:], "--json").stdout)
        assert all(current[key] == expected[key] for key in ("origin_review_digest", "active_policy_digest", "journal_revision", "journal_digest"))


def check_replot_changed_source(run, review, source, destination):
    parked = source.parent.with_name("held reviewed source")
    original = digest(source)
    before = json.loads(run("status", "--from-plan", review, "--json").stdout)
    lookup = run("status", destination, "--json", code=2)
    check_external_review_hint(run, lookup, before)
    published = {path: digest(path) for path in destination.glob("*.gplot")}
    assert published
    source.rename(parked)
    try:
        for substituted in (False, True):
            if substituted:
                shutil.copyfile(parked, source)
            unchanged = snapshot(source.parent)
            status = json.loads(run("status", "--from-plan", review, "--json", code=2).stdout)
            record = next(row for row in status["active_sources"] if Path(row["original_path"]) == source)
            issue = record["issue"]
            assert record["current_native_observation"] == "unavailable-or-changed" and str(source) in issue, record
            diagnosis = status["diagnosis"]
            assert not status["inspection_complete"] and diagnosis["status"] == "native-observation-blocked" and diagnosis["blocking"]
            assert "private job records" in status["next_safe_action"] and diagnosis["next_safe_action"] == status["next_safe_action"]
            if substituted:
                assert "file identity and timestamps" in issue and "separate review of the remaining sources" in issue, issue
            else:
                assert record["claim_path"] in issue and "return the original file" in issue and "separate review of the remaining sources" in issue, issue
            assert record["durable_state"] == "active" and status["completed_retirements"] == before["completed_retirements"] == 0
            assert digest(parked) == original and snapshot(source.parent) == unchanged
            refused = run("fill", "--from-plan", review, "--compute", "off", code=2)
            prefix = "[fill] Inspect the reviewed source and private claim paths with "
            hint = next(line for line in refused.stderr.splitlines() if line.startswith(prefix))
            assert shlex.split(hint[len(prefix):]) == [refused.args[0], "status", "--from-plan", str(review), "--live"]
            assert "[fill] FAILED:" in refused.stderr
            if substituted:
                assert str(source) in refused.stderr and "file identity and timestamps" in refused.stderr, refused.stderr
                assert "separate review of the remaining sources" in refused.stderr, refused.stderr
            else:
                assert "cannot open farm file" in refused.stderr and str(source) in refused.stderr, refused.stderr
            assert digest(parked) == original and {path: digest(path) for path in destination.glob("*.gplot")} == published
            assert source.exists() == substituted
            if substituted:
                assert digest(source) == original
    finally:
        if source.exists():
            source.unlink()
        parked.rename(source)


def poll_replot_status(run, *selectors, code=0):
    observed = run("status", *selectors, "--json", code=(code, 2))
    status = json.loads(observed.stdout)
    if status["diagnosis"]["status"] == "snapshot-changing":
        assert observed.returncode == 2 and status["read_only"] and not status["inspection_complete"], status
        assert not status["journal_snapshot_consistent"] and "--watch" in status["next_safe_action"], status
    else:
        assert observed.returncode == code and status["journal_snapshot_consistent"], status
    return status


def check_wait_dashboard(argv, disconnect=None):
    if sys.platform != "linux":
        return
    import fcntl
    import pty
    import select
    import termios

    def foreground():
        os.setsid()
        fcntl.ioctl(0, termios.TIOCSCTTY, 0)

    primary, terminal = pty.openpty()
    initial = termios.tcgetattr(terminal)
    fcntl.ioctl(terminal, termios.TIOCSWINSZ, struct.pack("HHHH", 32, 128, 0, 0))
    process = subprocess.Popen(argv, stdin=terminal, stderr=terminal, stdout=terminal, preexec_fn=foreground,
                               env={**os.environ, "TERM": "xterm", "NO_COLOR": "1"})
    offline = None
    try:
        def until(*markers):
            received = bytearray()
            deadline = time.monotonic() + 120
            while not all(marker in received for marker in markers):
                assert process.poll() is None and time.monotonic() < deadline, (markers, bytes(received[-3000:]))
                if select.select([primary], [], [], 0.2)[0]:
                    received.extend(os.read(primary, 32768))
            return received

        if disconnect:
            received = until(b"Waiting for saved drives to return", b"6 Actions")
            offline = disconnect.rename(disconnect.with_name("offline during wait"))
            received.extend(until(b"Waiting for a saved drive to return"))
        else:
            received = until(b"Waiting for confirmation", b"Awaiting farm", b"Fill retries automatically.",
                             b"Delete ahead", b"6 Actions")
        screen = received.split(b"\x1b[?1049h")
        assert len(screen) == 2 and b"\x1b[?1049l" not in screen[1], "fill left the dashboard while waiting"
        assert b"[fill]" not in screen[1], bytes(screen[1][-3000:])
        assert SEED.encode() not in received.lower()
        if disconnect:
            os.write(primary, b"5")
            until(b"Farm ledger", b"Offline")
            os.write(primary, b"q")
            until(b"\x1b[?1049l", b"Press Enter")
            os.write(primary, b"\r")
            until(b"\x1b[?1049h", b"Offline")
            os.write(primary, b"1")
            until(b"Waiting for a saved drive to return")
            offline.rename(disconnect)
            offline = None
            until(b"Waiting for saved drives to return")
        process.send_signal(signal.SIGINT)
        assert process.wait(timeout=30) != 0
        assert termios.tcgetattr(terminal) == initial
    finally:
        if process.poll() is None:
            process.kill()
            process.wait(timeout=30)
        os.close(primary)
        os.close(terminal)
        if offline:
            offline.rename(disconnect)


def check_replot_confirmation_wait(run, process, review):
    # A current heartbeat distinguishes this coordinator from a stopped owner's
    # last observation. The farmer's replacement list is intentionally empty.
    # The live observation also launches the source and target reader probes
    # while the coordinator is polling the same fixture. Allow the full query
    # budget for this positive check. The bounded timeout is tested separately.
    for options in ((), ("--live", "--compute", "off", "--timeout-ms", 60000)):
        until = time.monotonic() + 120
        while True:
            result = poll_replot_status(run, "--from-plan", review, *options)
            if not result["journal_snapshot_consistent"]:
                assert process.poll() is None and time.monotonic() < until, result
                time.sleep(0.1)
                continue
            wait = result["coordinator"]["wait_reason"]
            current = any(owner["lock_held"] and owner["heartbeat_current"] and owner["activity"] == wait
                          for owner in result["coordinator"]["destinations"])
            # Journal publication has precedence while the active owner
            # replicates a revision. Its heartbeat may still name its last wait.
            if any(replica["publication_pending"] for replica in result["replicas"]):
                assert result["diagnosis"]["status"] == "publication-pending" and result["diagnosis"]["blocking"]
            elif current and wait == "waiting-farming-confirmation":
                break
            elif current and wait == "waiting-host-resources":
                assert result["diagnosis"]["status"] == wait and result["diagnosis"]["blocking"]
                assert "release the constrained resource" in result["next_safe_action"]
            assert process.poll() is None and time.monotonic() < until, result["coordinator"]
            time.sleep(0.1)
        if options:
            assert result["services"]["complete"] and result["services"]["checked"]
        diagnosis = result["diagnosis"]
        assert diagnosis["status"] == result["coordinator"]["wait_reason"] == "waiting-farming-confirmation"
        assert diagnosis["blocking"] and "held owner lock" in diagnosis["evidence"]
        assert "farmer completes plot synchronization" in diagnosis["next_safe_action"]
        assert result["active_published"] and not result["active_ready_history"] and result["completed_retirements"] == 0
        assert result["awaiting_farming_confirmation"] > 0 and result["confirmed_pending_retirement"] == 0
    return result


def check_replot_status_publication(run, command, flags, review, journal, journal_digest):
    # Invalidate each observation during a live reader call, without changing
    # any reviewed data. Stop the simulated publisher after the first watch frame.
    stamp = journal.stat()
    selectors = ("--from-plan", review, "--live", "--compute", "off", "--timeout-ms", 30000)

    def check_changing(status):
        assert status["replot_status"] and status["read_only"] and not status["inspection_complete"], status
        assert status["diagnosis"]["status"] == "snapshot-changing" and not status["journal_snapshot_consistent"], status
        assert status.get("journal_revision") is None and status.get("completed_replacements") is None, status

    def stop_publication(first):
        check_changing(first)
        flags()

    try:
        flags(advancing_journal=str(journal))
        changing = poll_replot_status(run, *selectors, code=2)
        check_changing(changing)
        samples = watch_status(command, review.parent / "journal publication watch.log", *selectors,
                               after_first=stop_publication, timeout=120)
        final = samples[-1]
        assert final["journal_snapshot_consistent"] and final["inspection_complete"], final
        assert final["journal_digest"] == journal_digest and final["active_verified_stage"], final
    finally:
        flags()
        os.utime(journal, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))


def check_external_review_entry(run, root, destination, review):
    original = json.loads(run("status", "--from-plan", review, "--json").stdout)
    initial = snapshot(destination, observations=False)
    for operation in ("plan", "fill", "status"):
        refused = run(operation, destination, code=2)
        check_external_review_hint(run, refused, original)
    assert snapshot(destination, observations=False) == initial
    copied = root / "copied active migration journal"
    (copied / ".xchplot2").mkdir(parents=True, mode=0o700)
    shutil.copy2(private_record(destination, "grow-replot.plan"), private_record(copied, "grow-replot.plan"))
    refusal = run("plan", copied, code=2)
    assert "different native destination" in refusal.stderr and "Inspect it with" not in refusal.stderr


def check_parent_publication(run, area, limits, keys, bind, unmount):
    for point in ("farm-parent-selection-staged", "farm-plan-published"):
        parent = area / point
        scopes = [parent / "first parent", parent / "second parent"] if point == "farm-parent-selection-staged" else [parent]
        slots = [scopes[0] / "left", scopes[-1] / "right"]
        drives = [area / (point + " backing " + name) for name in ("A", "B")]
        state = area / (point + " account")
        account = {"XDG_STATE_HOME": str(state)}
        for slot, drive in zip(slots, drives):
            slot.mkdir(parents=True)
            drive.mkdir()
            bind(drive, slot)
        run("fill", *scopes, *limits, *keys, code=86, environment={**account, "XCHPLOT2_GROW_FAILPOINT": point})
        pending = list((state / "xchplot2" / "farm-parents").glob("*/selection.next"))
        assert len(pending) == len(scopes) and all(not path.with_name("selection").exists() for path in pending)
        assert all(not list(drive.glob("*.gplot")) for drive in drives)
        if point == "farm-parent-selection-staged":
            assert all(not list((drive / ".xchplot2").glob("grow-farm.plan*")) for drive in drives)
            waiting = run("pause", scopes[0], "--policy-only", code=2, environment=account)
            assert "first mounted-drive selection" in waiting.stderr and "retry the original fill" in waiting.stderr
        else:
            assert any(private_record(drive, "grow-farm.plan").is_file() for drive in drives)
        for slot in slots:
            unmount(slot)
        before = {path: path.read_bytes() for path in pending}
        unavailable = run("fill", *scopes, *limits, *keys, code=2, environment=account)
        assert "interrupted" in unavailable.stderr and "--discover-drives" in unavailable.stderr
        assert "--directory-only" in unavailable.stderr and not list(parent.glob("*.gplot"))
        assert all(not list(slot.iterdir()) for slot in slots) and {p: p.read_bytes() for p in pending} == before
        bind(drives[0], slots[0])
        if point == "farm-parent-selection-staged":
            # One unclaimed original must never become a new, smaller job.
            partial = run("plan", *scopes, *limits, "--json", code=2, environment=account)
            assert "interrupted" in partial.stderr and {p: p.read_bytes() for p in pending} == before
        bind(drives[1], slots[1])
        run("fill", *scopes, *limits, *keys, "--quiet", environment=account)
        assert all(p.with_name("selection").is_file() and not p.exists() for p in pending)
        assert all(len(list(drive.glob("*.gplot"))) == 1 for drive in drives)
        for slot in slots:
            unmount(slot)

    # An existing lock file remains writable on its own bind mount. The
    # surrounding private directory cannot publish a new selection on disk.
    parent = area / "account publication failure"
    slot, drive = parent / "selected drive", area / "publication failure backing"
    slot.mkdir(parents=True)
    drive.mkdir()
    bind(drive, slot)
    state = area / "publication failure account"
    record = state / "xchplot2" / "farm-parents" / hashlib.sha256(os.fsencode(parent)).hexdigest()
    for entry in (state, state / "xchplot2", record.parent, record):
        entry.mkdir(mode=0o700)
    original_lock, visible_lock = area / "writable selection lock", record / "lock"
    original_lock.touch(mode=0o600)
    visible_lock.touch(mode=0o600)
    bind(record, record, readonly=True)
    bind(original_lock, visible_lock)
    failed = run("fill", parent, *limits, *keys, code=2, environment={"XDG_STATE_HOME": str(state)})
    assert "Cannot save the mounted-drive selection" in failed.stderr and str(slot) in failed.stderr
    assert "--directory-only" in failed.stderr and not list((drive / ".xchplot2").glob("grow-farm.plan*"))
    assert not list(drive.glob("*.gplot")) and not list(parent.glob("*.gplot"))
    unmount(visible_lock)
    unmount(record)
    unmount(slot)


def check_parent_controls(binary, run, area, limits, keys, bind, unmount):
    parent = area / "management parent"
    member, other = parent / "original", parent / "unrelated"
    disks = [area / ("management medium " + suffix) for suffix in ("A", "B")]
    account = {"XDG_STATE_HOME": str(area / "management account")}
    for path in (member, other, *disks):
        path.mkdir(parents=True)
    bind(disks[0], member)
    run("fill", parent, *limits, *keys, "--quiet", environment=account)
    bind(disks[1], other)
    run("fill", "--directory-only", other, *limits, *keys[:-1], "33" * 32, "--quiet", environment=account)

    def observed(*args, cwd=None):
        return json.loads(run(*args, "--json", cwd=cwd, environment=account).stdout)

    expected = observed("status", member)
    foreign = snapshot(disks[1], observations=False)
    sealed, = member.glob("*.gplot")
    original_hash = digest(sealed)
    for args, cwd in ((("status", parent), None), (("status", parent, "--tui"), None),
                      (("plan", "--status", parent), None), (("status",), parent)):
        result = observed(*args, cwd=cwd)
        assert result["read_only"] and result["job_id"] == expected["job_id"] and result["revision"] == expected["revision"]
        assert [d["directory"] for d in result["destinations"]] == [str(member)]
    for mode in ("--update", "--extend"):
        direct = observed("plan", mode, member, "--compute", "off")
        by_parent = observed("plan", mode, parent, "--compute", "off")
        assert direct["feasible"] and by_parent["feasible"] and by_parent["required_destinations"] == 1
        assert [(d["directory"], d["allocation_grant_members"]) for d in direct["destinations"]] == [
            (d["directory"], d["allocation_grant_members"]) for d in by_parent["destinations"]]
    addition = area / "literal future member"
    addition.mkdir()
    reviewed = observed("plan", "--extend", parent, addition, "--farming-max-eligible-groups", 2, "--compute", "off")
    assert reviewed["feasible"] and {d["directory"] for d in reviewed["destinations"]} == {str(member), str(addition)}
    assert not list(addition.iterdir())
    run("pause", parent, "--destination", member, "--policy-only", "--quiet", environment=account)
    assert observed("status", member)["destinations"][0]["control"] == "paused"
    run("resume", "--destination", member, "--policy-only", "--quiet", cwd=parent, environment=account)
    assert observed("status", parent)["destinations"][0]["control"] == "active"
    assert digest(sealed) == original_hash and snapshot(disks[1], observations=False) == foreign

    # An open dashboard must retain the authenticated job through a swap.
    watch_log = area / "watched parent control.jsonl"
    with watch_log.open("w", encoding="utf-8") as output:
        watcher = subprocess.Popen(replot_command(binary, "status", parent, "--watch", "--json"),
                                   env={**os.environ, **account}, stdout=output, stderr=subprocess.STDOUT)
        def wait_for_frame(predicate):
            deadline = time.monotonic() + 15
            while time.monotonic() < deadline:
                rows = [json.loads(line) for line in watch_log.read_text(encoding="utf-8").splitlines()
                        if line.startswith("{") and line.endswith("}")]
                assert all(row.get("job_id", expected["job_id"]) == expected["job_id"] for row in rows)
                if rows and predicate(rows[-1]):
                    return
                assert watcher.poll() is None
                time.sleep(0.05)
            raise AssertionError("timed out waiting for the saved parent status")
        try:
            wait_for_frame(lambda row: row.get("job_id") == expected["job_id"])
            unmount(member)
            bind(disks[1], member)
            try:
                wait_for_frame(lambda row: row.get("status") == "unavailable" and "different job" in row.get("reason", ""))
            finally:
                unmount(member)
                bind(disks[0], member)
            wait_for_frame(lambda row: row.get("job_id") == expected["job_id"])
        finally:
            watcher.terminate()
            watcher.wait(timeout=15)

    # An unregistered parent cannot pick an unrelated job for management.
    fresh = {"XDG_STATE_HOME": str(area / "unregistered management account")}
    for operation in ("status", "pause"):
        extra = ["--policy-only"] if operation == "pause" else []
        run(operation, parent, *extra, environment=fresh, code=2)
    unmount(member)
    before = snapshot(parent, observations=False)
    for operation in ("status", "pause"):
        extra = ["--policy-only"] if operation == "pause" else []
        refused = run(operation, parent, *extra, environment=account, code=2)
        assert "No original mounted member" in refused.stderr
        unbound = run(operation, parent, *extra, environment=fresh, code=2)
        assert "no saved farming job" in unbound.stderr
    for operation in ("plan", "fill"):
        unbound = run(operation, parent, "--resume", "--compute", "off", environment=fresh, code=2)
        assert "no saved farming job" in unbound.stderr
    assert snapshot(parent, observations=False) == before and not list(member.iterdir())

    bind(disks[0], member, readonly=True)
    assert observed("status", parent)["job_id"] == observed("status", member)["job_id"] == expected["job_id"]
    before = snapshot(disks[0], observations=False)
    for args in (("pause", parent, "--policy-only"), ("fill", parent, "--compute", "off")):
        refused = run(*args, code=2, environment=account)
        assert "read-only" in refused.stderr and str(member) in refused.stderr and "Restore write access" in refused.stderr
    assert snapshot(disks[0], observations=False) == before and snapshot(disks[1], observations=False) == foreign
    unmount(member)
    unmount(other)


def check_saved_parent_selection(binary, run, area, limits, keys):
    left, right = area / "registered parent", area / "second registered parent"
    first, second = left / "first mounted drive", right / "second mounted drive"
    returned = left / "return slot"
    away = area / "offline mount"
    disk_a, disk_b, replacement = [area / ("registered backing " + name) for name in ("A", "B", "replacement")]
    state, readonly_state = area / "selection account", area / "read-only account"
    for path in (first, second, returned, away, disk_a, disk_b, replacement, readonly_state):
        path.mkdir(parents=True)
    account = {"XDG_STATE_HOME": str(state)}
    records = state / "xchplot2" / "farm-parents"
    mounted = []

    def bind(source, target, readonly=False):
        subprocess.run(["mount", "--bind", source, target], check=True)
        mounted.append(target)
        if readonly:
            subprocess.run(["mount", "-o", "remount,bind,ro", target], check=True)

    def unmount(path):
        subprocess.run(["umount", path], check=True)
        mounted.remove(path)

    def move(source, target):
        subprocess.run(["mount", "--move", source, target], check=True)
        mounted.remove(source)
        mounted.append(target)

    def original_unavailable(parent, directory):
        for operation, extra in (("plan", []), ("fill", keys)):
            refused = run(operation, parent, *limits, *extra, code=2, environment=account)
            assert str(directory) in refused.stderr and "No original mounted member" in refused.stderr
            assert "--discover-drives" in refused.stderr and "--directory-only" in refused.stderr

    try:
        bind(left, left, readonly=True)
        bind(readonly_state, readonly_state, readonly=True)
        bind(disk_a, first)
        bind(disk_b, second)
        run("plan", left, right, *limits, "--json", environment=account)
        run("fill", left, right, *limits, "--plan-only", "--json", environment=account)
        assert not records.exists()
        blocked = run("fill", left, *limits, *keys, code=2, environment={"XDG_STATE_HOME": str(readonly_state)})
        assert "private account state" in blocked.stderr and "--directory-only" in blocked.stderr
        assert not list(first.iterdir())
        # The first mount is also an explicitly named destination. It stays
        # identity-bound, even when the test bind mount shares system space.
        selection = json.loads(run("fill", left, right, first, *limits, "--plan-only", "--json", environment=account).stdout)
        assert not selection.get("system_destinations")
        run("fill", left, right, first, *limits, *keys, "--quiet", environment=account)
        selections = sorted(records.glob("*/selection"))
        assert len(selections) == 2 and all(record.stat().st_mode & 0o077 == 0 for record in selections)
        previous = {record: record.read_bytes() for record in selections}
        assert all(SEED.encode() not in data for data in previous.values())

        # With both original mounts absent, neither the read-only parent nor
        # the writable, empty mountpoint becomes a fresh destination.
        unmount(first)
        unmount(second)
        original_unavailable(left, first)
        original_unavailable(right, second)
        assert not list(first.iterdir()) and not list(second.iterdir())
        literal = json.loads(run("plan", "--directory-only", right, *limits, "--json", environment=account).stdout)
        assert {Path(row["directory"]) for row in literal["destinations"]} == {right}

        # A full authentic farm plan on a physically different directory
        # cannot supply the missing native member. An explicitly supplied
        # second parent can still supply a genuine member of the same job.
        private = replacement / ".xchplot2"
        private.mkdir(mode=0o700)
        copied = private / "grow-farm.plan"
        shutil.copy2(private_record(disk_a, "grow-farm.plan"), copied)
        bind(replacement, first)
        untouched = snapshot(replacement)
        original_unavailable(left, first)
        bind(disk_b, second)
        restored = json.loads(run("plan", left, right, "--resume", "--compute", "off", "--json",
                                  code=2, environment=account).stdout)
        assert {Path(row["directory"]): row["available"] for row in restored["destinations"]} == {first: False, second: True}
        assert snapshot(replacement) == untouched and {p: p.read_bytes() for p in selections} == previous
        unmount(second)
        unmount(first)
        bind(disk_a, first)
        bind(disk_b, second)
        restored = json.loads(run("plan", left, right, "--resume", "--compute", "off", "--json", environment=account).stdout)
        assert all(row["available"] for row in restored["destinations"]) and restored["required_destinations"] == 2

        # The running owner announces an inherited file again at its new,
        # usable mountpoint without crediting its members a second time.
        first_plot, = first.glob("*.gplot")
        second_plot, = second.glob("*.gplot")
        signatures = digest(first_plot), digest(second_plot)
        unmount(second)
        paths, errors = area / "returning paths", area / "returning diagnostics"
        with paths.open("w") as output, errors.open("w") as diagnostics:
            owner = subprocess.Popen(replot_command(binary, "fill", left, "--compute", "off", "-d", "cpu", "-M", "512M"),
                                     stdout=output, stderr=diagnostics, env={**os.environ, **account})
            def wait_for(record, line):
                deadline = time.monotonic() + 30
                while line not in record.read_text():
                    assert owner.poll() is None and time.monotonic() < deadline, (paths.read_text(), errors.read_text())
                    time.sleep(0.02)
            try:
                wait_for(paths, str(first_plot) + "\n")
                wait_for(errors, "available reservations are complete; waiting for saved drives")
                move(first, away)
                wait_for(errors, "waiting for a saved drive to return")
                bind(replacement, first)
                bind(disk_b, second)
                wait_for(paths, str(second_plot) + "\n")
                assert owner.poll() is None and snapshot(replacement) == untouched
                move(away, returned)
                assert owner.wait(timeout=60) == 0, errors.read_text()
            finally:
                if owner.poll() is None:
                    owner.terminate()
                    owner.wait(timeout=15)
        moved = returned / first_plot.name
        assert sorted(paths.read_text().splitlines()) == sorted(map(str, (first_plot, moved, second_plot))), paths.read_text()
        assert "2 inherited members, no new publication" in errors.read_text(), errors.read_text()
        assert (digest(moved), digest(second_plot)) == signatures and snapshot(replacement) == untouched
        unmount(first)

        # The peer can identify a genuine remounted member even after loss of
        # that drive's local policy copy. Preview leaves the missing copy absent.
        unmount(returned)
        local = private_record(disk_a, "grow-farm.plan")
        parked = area / "original member policy copy"
        local.rename(parked)
        bind(disk_a, returned)
        try:
            recovered = json.loads(run("plan", left, right, "--resume", "--compute", "off", "--json", environment=account).stdout)
            assert recovered["required_destinations"] == 2 and all(d["available"] for d in recovered["destinations"])
            assert not local.exists() and not list(first.iterdir())
            run("fill", left, right, "--resume", "--compute", "off", "--quiet", environment=account)
            assert local.is_file() and len(list(returned.glob("*.gplot"))) == 1
        finally:
            unmount(returned)
            if not local.exists():
                parked.rename(local)
        copied.unlink()
        private.rmdir()
        bind(replacement, first)
        run("plan", "--discover-drives", left, *limits, "--json", environment=account)
        assert {p: p.read_bytes() for p in selections} == previous and not list(replacement.iterdir())
        run("fill", "--discover-drives", left, *limits, *keys[:-1], "31" * 32, "--quiet", environment=account)
        current = {p: p.read_bytes() for p in selections}
        assert sum(data != previous[p] for p, data in current.items()) == 1 and len(list(first.glob("*.gplot"))) == 1
        refreshed = json.loads(run("plan", left, "--resume", "--compute", "off", "--json", environment=account).stdout)
        assert {Path(row["directory"]) for row in refreshed["destinations"]} == {first}
        assert not list(left.glob("*.gplot")) and not list(right.glob("*.gplot"))
        output, = first.glob("*.gplot")
        proof = run("verify", output, "--full", "--trials", 100, environment=account)
        count = re.search(r"(\d+) full proofs validated", (proof.stdout + proof.stderr).lower())
        assert count and int(count[1]) > 0

        # A different already-initialized disk mounted over the original parent
        # cannot impersonate an intentionally created job at that parent itself.
        unmount(second)
        bind(replacement, right)
        original_unavailable(right, second)
        unmount(right)
        run("fill", "--directory-only", right, *limits, *keys[:-1], "32" * 32, "--quiet", environment=account)
        exact = json.loads(run("plan", right, "--resume", "--compute", "off", "--json", environment=account).stdout)
        assert {Path(row["directory"]) for row in exact["destinations"]} == {right}
        saved_plot = digest(output)
        run("retire", first, "--destination", first, "--quiet", environment=account)
        historical = json.loads(run("plan", left, "--resume", "--compute", "off", "--json", environment=account).stdout)
        assert historical["required_destinations"] == 0 and historical["destinations"][0]["membership"] == "detached"
        assert digest(output) == saved_plot and len(list(first.glob("*.gplot"))) == 1
        history = json.loads(run("status", left, "--json", environment=account).stdout)
        assert history["required_destinations"] == 0 and history["destinations"][0]["membership"] == "detached"
        check_parent_controls(binary, run, area, limits, keys, bind, unmount)
        check_parent_publication(run, area, limits, keys, bind, unmount)
    finally:
        while mounted:
            unmount(mounted[-1])


def check_positional_mounts(binary, directory):
    # The caller owns a private mount namespace. Bind distinct disk-backed
    # directories so mount eligibility and saved identities use the real OS.
    def run(operation, *args, code=0, environment=None, cwd=None):
        result = subprocess.run(replot_command(binary, operation, *args), capture_output=True, text=True, timeout=60,
                                cwd=cwd, env={**os.environ, **(environment or {})})
        assert result.returncode == code, (operation, args, result.stdout, result.stderr)
        return result

    area = directory / "positional mounts"
    parent = area / "farm"
    plain = parent / "ordinary plots"
    first, second = parent / "rack" / "drive A", parent / "drive B"
    offline = area / "ineligible parent"
    locked = offline / "read-only drive"
    for path in (plain, first, second, locked):
        path.mkdir(parents=True)
    mounted = []

    def bind(target, readonly=False):
        backing = area / ("backing-" + str(len(mounted)))
        backing.mkdir()
        subprocess.run(["mount", "--bind", backing, target], check=True)
        mounted.append(target)
        if readonly:
            subprocess.run(["mount", "-o", "remount,bind,ro", target], check=True)

    limits = ["--compute", "off", "--backend", "cpu", "-k", 18, "-M", "512M", "-j", 1,
              "--max-total-members", 1, "--capacity-bytes", "128M", "--leave-free", 0]
    keys = ["-f", FARMER, "--pool-ph", POOL, "--seed", SEED]

    def selected(*args):
        preview = run("plan", *args, *limits, "--quiet", "--json")
        assert not preview.stderr, preview.stderr
        result = json.loads(preview.stdout)
        assert result["feasible"], result
        return {Path(row["directory"]) for row in result["destinations"]}

    try:
        bind(first)
        bind(second)
        bind(locked, readonly=True)
        assert selected(parent) == {first, second}
        preview = json.loads(run("fill", parent, *limits, "--plan-only", "--json").stdout)
        assert {Path(row["directory"]) for row in preview["destinations"]} == {first, second}
        assert selected(plain) == {plain} and selected("--directory-only", parent) == {parent}
        refusal = run("plan", "--directory-only", locked, *limits, code=2)
        assert str(locked) in refusal.stderr and "read-only" in refusal.stderr and "Restore write access" in refusal.stderr
        mixed = json.loads(run("plan", "--directory-only", first, locked, *limits, "--json").stdout)
        assert [item["directory"] for item in mixed["destinations"]] == [str(first)]
        assert mixed["skipped_destinations"] == [{"directory": str(locked), "reason": "read-only mount"}]
        for option, separator in (("--paths-from", b"\n"), ("--paths0-from", b"\0")):
            listing = area / option[2:]
            listing.write_bytes(os.fsencode(parent) + separator)
            assert selected(option, listing) == {parent}
        for operation, extra in (("plan", []), ("fill", keys)):
            failure = run(operation, offline, *limits, *extra, "--verbose", code=2)
            message = failure.stdout + failure.stderr
            assert str(locked) in message and "read-only" in message.lower(), message
            assert list(offline.iterdir()) == [locked]

        # A saved job can be reached through its parent after a new drive
        # appears. Resuming must preserve its original member set.
        filled = run("fill", parent, *limits, *keys)
        assert all(str(drive) in filled.stderr for drive in (first, second)), filled.stderr
        assert all(len(list(drive.glob("*.gplot"))) == 1 for drive in (first, second))
        added = parent / "new drive"
        added.mkdir()
        bind(added)
        resumed = json.loads(run("plan", parent, "--resume", "--compute", "off", "--json").stdout)
        assert {Path(row["directory"]) for row in resumed["destinations"]} == {first, second}
        assert not list(added.iterdir()) and not list(parent.glob("*.gplot"))

        # A direct member predating its child mount remains directly resumable.
        original = area / "saved parent"
        original.mkdir()
        quiet = run("fill", "--directory-only", original, *limits, *keys, "--quiet")
        check_quiet_plot_warning(quiet, "fill")
        later = original / "later drive"
        later.mkdir()
        bind(later)
        old = json.loads(run("plan", original, "--resume", "--compute", "off", "--json").stdout)
        assert {Path(row["directory"]) for row in old["destinations"]} == {original} and not list(later.iterdir())

        # A remembered parent selects its original job even if a second job
        # appears. Without an association the operator must choose the job.
        run("fill", "--directory-only", added, *limits, *keys[:-1], "31" * 32, "--quiet")
        prior = [snapshot(drive) for drive in (first, second, added)]
        old = json.loads(run("plan", parent, "--resume", "--compute", "off", "--json").stdout)
        assert {Path(row["directory"]) for row in old["destinations"]} == {first, second}
        ambiguous = run("fill", parent, "--resume", "--compute", "off", "--quiet", code=2,
                        environment={"XDG_STATE_HOME": str(area / "unbound account")})
        assert "job" in ambiguous.stderr.lower() and [snapshot(drive) for drive in (first, second, added)] == prior
    finally:
        for path in reversed(mounted):
            subprocess.run(["umount", path], check=True)
    check_saved_parent_selection(binary, run, area, limits, keys)


def check_replot_preparation_space(binary, directory, farm, adapter, options):
    # Keep the fixture reader's original directory spelling while controlling
    # the actual bytes available on its filesystem, outside the scanned roots.
    options = list(options)
    headroom = options.index("--headroom-bytes")
    del options[headroom:headroom + 2]
    volume = directory / "replot record volume"
    volume.mkdir()
    subprocess.run(["mount", "-t", "tmpfs", "-o", "size=128m", "tmpfs", volume], check=True)
    try:
        plots = volume / "plots"
        plots.mkdir()
        source = plots / "legacy.plot"
        shutil.copyfile(farm / source.name, source)
        with source.open("r+b") as stream:
            os.posix_fallocate(stream.fileno(), 0, 96 * 1024 * 1024)
        before = digest(source)
        subprocess.run(["mount", "--bind", plots, farm], check=True)
        try:
            def space(wanted):
                with (volume / "ballast").open("wb") as ballast:
                    stat = os.statvfs(volume)
                    os.posix_fallocate(ballast.fileno(), 0, stat.f_bavail * stat.f_frsize - wanted)
                stat = os.statvfs(volume)
                assert stat.f_bavail * stat.f_frsize == wanted

            def call(command, *extra, code, point=None):
                keys = ["-f", FARMER, "--pool-ph", POOL, "-S", SEED] if command == "fill" else []
                proc = subprocess.run(replot_command(binary, command, farm, "--replot", *adapter, *options, *keys, *extra),
                                      capture_output=True, text=True, timeout=180,
                                      env={**os.environ, **({"XCHPLOT2_GROW_FAILPOINT": point} if point else {})})
                assert proc.returncode == code, (proc.returncode, proc.stdout, proc.stderr)
                if "--json" not in extra:
                    return proc.stdout + proc.stderr
                if code != 86:
                    return json.loads(proc.stdout)

            space(0)
            preview = call("plan", "--json", code=2)
            row, = preview["space"]
            required = row["metadata_allocation_allowance_bytes"] + row["initial_private_job_allocation_bytes"]
            assert row["free_bytes"] == 0 and row["initial_private_job_allocation_bytes"] > 0
            refused = call("fill", "--json", code=2)
            message = f"Free at least {required} more bytes"
            assert all(any(message in why for why in result["infeasibility_reasons"]) for result in (preview, refused))
            block = os.statvfs(volume).f_frsize
            space(required - block)
            for command in ("plan", "fill"):
                assert f"Free at least {block} more bytes" in call(command, code=2)
            public = call("plan", "--save-plan", directory / "public record boundary.plan", "--json", code=0)
            assert public["feasible"] and "initial_private_job_allocation_bytes" not in public["space"][0]
            assert not (plots / ".xchplot2").exists() and digest(source) == before
            space(required)
            allowed = call("plan", "--json", code=0)
            assert allowed["feasible"] and allowed["reclaim_before_bytes"] == source.stat().st_blocks * 512
            assert not call("plan", "--json", "--replot-delete-ahead", "off", code=2)["feasible"]
            call("fill", "--json", point="replot-job-prepared", code=86)
            assert private_record(plots, "grow-replot.review").is_file() and digest(source) == before

            def resume_until(point):
                result = subprocess.run(replot_command(binary, "fill", farm), capture_output=True, text=True, timeout=180,
                                        env={**os.environ, "XCHPLOT2_GROW_FAILPOINT": point})
                assert result.returncode == 86, (result.stdout, result.stderr)

            resume_until("replot-controller-authority-durable")
            for action, effective in (("pause", "paused"), ("drain", "draining"), ("resume", "active")):
                subprocess.run(replot_command(binary, action, farm, "--policy-only"), capture_output=True, text=True, timeout=60, check=True)
                status = subprocess.run(replot_command(binary, "status", farm, "--json"),
                                        capture_output=True, text=True, timeout=60, check=True)
                assert json.loads(status.stdout)["effective_control"] == effective and digest(source) == before
            resume_until("replot-removal-cleaned")
            assert private_record(plots, "grow-farm.owner").is_file() and not source.exists() and not list(plots.glob("*.gplot"))
            stat = os.statvfs(volume)
            assert required < 64 << 20 <= stat.f_bavail * stat.f_frsize
        finally:
            subprocess.run(["umount", farm], check=True)
    finally:
        subprocess.run(["umount", volume], check=True)


def replot_cursor_fixture(directory, legacy, executable, options, name, groups=3):
    farm = directory / f"{name} plots"
    farm.mkdir()
    (farm / "legacy.plot").write_bytes(legacy)
    reader = directory / f"{name} reader"
    (reader / "config").mkdir(parents=True)
    (reader / "config/config.yaml").write_text("self_hostname: localhost\nharvester:\n  num_threads: 1\n  plot_directories:\n  - " +
                                              json.dumps(str(farm)) + "\n", encoding="utf-8")
    members = options[options.index("--group-members") + 1]
    args = ["fill", farm, "--replot", "--chia-root", reader, "--chia-executable", executable, *options,
            "--max-groups", groups, "--max-total-members", groups * members, "--replot-delete-ahead", "off", "--replot-verification", "strict",
            "-f", FARMER, "--pool-ph", POOL, "-S", SEED]
    return farm, reader / "fixture.json", args


def check_large_replot_inventory(run, directory, legacy, executable, options):
    farm, registry, args = replot_cursor_fixture(directory, legacy, executable, options, "large inventory", groups=1)
    registry.write_text(json.dumps({"roots": [str(farm)]}), encoding="utf-8")
    # Long names keep the plan above 16 MiB even when the filesystem omits export handles.
    for index in range(18000):
        (farm / f"entry-{index:0128d}").touch()
    before = snapshot(farm)
    inventory = directory / "large inventory.plan"
    catalog = json.loads(run("plan", "--inventory", farm, "-M", "16G", "--save-plan", inventory, "--json").stdout)
    assert len(catalog["plots"]) == 18001, len(catalog["plots"])
    assert inventory.stat().st_size > 16 * 1024 * 1024
    assert snapshot(farm) == before, "large inventory serialization changed its source entries"
    del catalog, before

    # An interrupted handoff must fit the original controller budget, even
    # after the completed migration switches to ordinary fill recovery.
    run(*args, point="replot-job-prepared", code=86)
    ram = options[options.index("-M") + 1]
    resume = [farm, "--devices", "cpu", "--compute", "off", "-M", ram]
    run("fill", *resume)
    report = json.loads(run("status", farm, "-M", ram, "--inspect", "--json").stdout)
    assert report["completed_receipt_chain_verified"] and report["durable_phase"] == "complete"
    output, = farm.glob("*.gplot")
    inherited = digest(output), output.stat().st_mtime_ns
    run("plan", *resume)
    run("fill", *resume)
    assert (digest(output), output.stat().st_mtime_ns) == inherited
    assert not (farm / "legacy.plot").exists() and list(farm.glob("*.gplot")) == [output]


def check_replot_pace(run, command, directory, legacy, executable, options):
    farm, registry, args = replot_cursor_fixture(directory, legacy, executable, options, "paced migration")
    registry.write_text(json.dumps({"roots": [str(farm)]}), encoding="utf-8")
    log = directory / "migration pace.log"

    def inspect():
        probe = ["--live", "--compute", "off", "--timeout-ms", 10000]
        for action, reason, scoped in (("pause", "paused", False), ("drain", "drained", False),
                                       ("resume", "waiting-pace", False), ("pause", "paused", True),
                                       ("resume", "waiting-pace", True)):
            scope = ["--destination", farm] if scoped else []
            run(action, farm, *scope, "--policy-only")
            until = time.monotonic() + 30
            while True:
                current = poll_replot_status(run, farm)
                if current["journal_snapshot_consistent"] and current["coordinator"]["wait_reason"] == reason:
                    assert current["completed_replacements"] == 1 and not current["queued_outputs"]
                    live = poll_replot_status(run, farm, *probe)
                    assert live["live_service_health"] == "prerequisites-observed", live
                    for observed in (current, live):
                        diagnosis = observed["diagnosis"]
                        assert diagnosis["status"] == reason and diagnosis["blocking"] == (action != "resume"), diagnosis
                        if action != "resume":
                            command = diagnosis["next_safe_action"]
                            assert "resume" in command and ("--destination" in command) == scoped, command
                            assert str(farm) in command and observed["next_safe_action"] == command
                    break
                assert time.monotonic() < until, current
                time.sleep(0.1)
        # Resume must announce the countdown again without restarting the schedule.
        assert log.read_text(encoding="utf-8").count("Pacing transition") >= 2

    check_waiting_fill(command, log, "Pacing transition", *args, "--pace", "transition", inspect=inspect)
    first, = farm.glob("*.gplot")
    original = digest(first)
    status = json.loads(run("status", farm, "--json").stdout)
    assert status["completed_replacements"] == 1 and not status["queued_outputs"]
    assert status["coordinator"]["wait_reason"] is None
    finished = run("fill", farm, "--pace", "unlimited", "--progress")
    assert len(list(farm.glob("*.gplot"))) == 3 and digest(first) == original
    totals = [(int(members), int(files)) for members, files in
              re.findall(r"(\d+) members assembled; (\d+) files published", finished.stderr)]
    assert totals and all(files >= 1 for _, files in totals), finished.stderr
    assert totals[-1] == (sum(header(path)[3] for path in farm.glob("*.gplot")), 3), finished.stderr


def check_replot_queue_drain(run, directory, legacy, executable, options):
    farm, registry, args = replot_cursor_fixture(directory, legacy, executable, options, "draining queue")
    registry.write_text(json.dumps({"roots": [str(farm)], "farmer_unloaded": True}), encoding="utf-8")
    run(*args, point="replot-queue-admitted", code=86)
    first, = farm.glob("*.gplot")
    original = digest(first)
    run("drain", farm, "--policy-only")
    registry.write_text(json.dumps({"roots": [str(farm)]}), encoding="utf-8")
    # The first confirmation moves a bare queue reservation to the cursor.
    # Interrupt its adoption before publication and drain it on restart.
    run("fill", farm, "--pace", "1/day", point="replot-queue-adopted", code=86)
    adopted = json.loads(run("status", farm, "--json").stdout)
    assert adopted["effective_control"] == "draining" and adopted["completed_replacements"] == 1
    assert not adopted["queued_outputs"] and adopted["active_verified_stage"] and adopted["active_full_proof_validated"]
    assert adopted["diagnosis"]["status"] == "draining" and "fill" in adopted["next_safe_action"]
    assert shlex.split(adopted["next_safe_action"])[-2:] == ["fill", str(farm)]
    run("fill", farm, "--pace", "1/day", point="replot-receipt-synced", code=86)
    assert len(list(farm.glob("*.gplot"))) == 2 and digest(first) == original
    run("resume", farm, "--policy-only")
    run("fill", farm)
    assert len(list(farm.glob("*.gplot"))) == 3 and digest(first) == original


def check_replot_scratch_wait(run, command, directory, legacy, executable, options):
    external = list(options)
    external[external.index("--construction") + 1] = "external"
    external[external.index("--destination-temp") + 1] = "on"
    # Single-member groups can go directly to the destination without
    # spending scratch credit. Force three external runs per group.
    external[external.index("--group-members") + 1] = 3
    farm, registry, args = replot_cursor_fixture(directory, legacy, executable, external, "scratch paced migration")
    registry.write_text(json.dumps({"roots": [str(farm)]}), encoding="utf-8")
    # Simulate a crash with a durable publication and an unreturned
    # scratch advance. Confirm that the next selection waits before work.
    daily = ["--scratch-write-limit", "1GiB/day"]
    run(*args, *daily, point="replot-job-prepared", code=86)
    run("fill", farm, point="replot-receipt-synced", code=86)
    first, = farm.glob("*.gplot")
    original = digest(first)
    records = Path(os.environ["XDG_STATE_HOME"]) / "xchplot2" / "scratch-writes"
    saved = snapshot(records)
    assert saved
    review = farm / ".xchplot2" / "grow-replot.review"
    metadata = json.loads(run("plan", "--metadata-only", review, "--json").stdout)
    assert metadata["metadata_only"] and "scratch_write_limit_bytes" not in metadata
    rejected = run("fill", farm, "--no-resume", "--scratch-write-limit", "2GiB/day", code=2)
    assert "--no-resume" in rejected.stderr and snapshot(records) == saved

    def inspect():
        until = time.monotonic() + 30
        while True:
            current = poll_replot_status(run, farm)
            if current["diagnosis"]["status"] == "waiting-scratch":
                assert current["coordinator"]["wait_reason"] == "waiting-scratch"
                assert "automatically" in current["diagnosis"]["next_safe_action"]
                return
            assert time.monotonic() < until, current
            time.sleep(0.1)

    check_waiting_fill(command, directory / "migration scratch wait.log", "Daily scratch limit",
                       "fill", farm, "--scratch-write-limit", "128MiB/day", inspect=inspect)
    check_waiting_fill(command, directory / "restored scratch wait.log", "Daily scratch limit",
                       "fill", farm, inspect=inspect)
    assert list(farm.glob("*.gplot")) == [first] and digest(first) == original
    run("fill", farm, *daily)
    assert len(list(farm.glob("*.gplot"))) == 3 and digest(first) == original


def check_replot_receipt_cursor(run, directory, legacy, executable, options):
    farm, registry, args = replot_cursor_fixture(directory, legacy, executable, options, "receipt cursor")
    registry.write_text(json.dumps({"roots": [str(farm)], "farmer_unloaded": True}), encoding="utf-8")
    run(*args, point="replot-queue-published", code=86)
    registry.write_text(json.dumps({"roots": [str(farm)]}), encoding="utf-8")
    run("fill", farm, point="replot-receipt-synced", code=86)
    run("pause", farm, "--policy-only")
    run("fill", farm, point="replot-independent-prefix-consolidated", code=86)
    queued = json.loads(run("status", farm, "--json").stdout)
    output, = queued["queued_outputs"]
    assert queued["journal_snapshot_consistent"] and queued["inspection_complete"] and queued["active_replacement"] is None
    assert output["batch"] == queued["completed_replacements"] == 1 and output["published"] and output["full_proof_validated"] and not output["issue"]
    summary = run("status", farm).stdout
    details = run("status", farm, "--verbose").stdout
    assert "Old plots retired:" in summary and "not-queried" not in summary and "--verbose" in summary
    assert "completed replacement " not in summary and "completed replacement " in details
    assert "next replacement " in details and not run("status", farm, "--quiet").stdout
    run("resume", farm, "--policy-only")
    origin = private_record(farm, "grow-replot.review")
    profile = private_record(Path(queued["controller_authority"]["directory"]), "local-profile.json")
    successor = directory / "receipt cursor successor.plan"
    review = ["plan", "--revalidate", "--from-plan", origin, "--harvester", profile, "--save-plan", successor, "--json"]
    path = Path(output["path"])
    moved = directory / "missing receipt cursor output"
    path.rename(moved)
    try:
        for foreign in (False, True):
            if foreign:
                shutil.copy2(moved, path)
                with path.open("rb+") as replacement:
                    replacement.seek(-1, os.SEEK_END)
                    last = replacement.read(1)
                    replacement.seek(-1, os.SEEK_END)
                    replacement.write(bytes([last[0] ^ 1]))
                modified = digest(path)
            refused = json.loads(run("status", farm, "--json", code=2).stdout)
            assert not refused["inspection_complete"] and refused["queued_outputs"][0]["issue"]
            assert refused["queued_outputs"][0]["issue"] in run("status", farm, code=2).stdout
            run(*review, code=2)
            run("fill", farm, code=2)
            after = json.loads(run("status", farm, "--json", code=2).stdout)
            assert after["journal_digest"] == queued["journal_digest"] and not successor.exists()
            if foreign:
                assert digest(path) == modified
            else:
                assert not path.exists()
    finally:
        if path.exists():
            path.unlink()
        moved.rename(path)
    preview = json.loads(run(*review).stdout)
    assert not preview["activated"] and preview["reviewed_journal_digest"] == queued["journal_digest"]
    run("fill", farm, point="replot-independent-complete", code=86)
    completed = json.loads(run("status", farm, "--json").stdout)
    assert completed["completed_replacements"] == 1 and completed["completed_farmable_replacements"] == 2
    assert completed["inspection_complete"] and completed["destination_completion_chains_verified"]
    assert not completed["queued_outputs"] and completed["active_replacement"] is None and completed["completed_full_proof_validated_groups"] == 2
    path.rename(moved)
    try:
        missing = json.loads(run("status", farm, "--json", code=2).stdout)
        assert not missing["inspection_complete"] and missing["destination_completions"][0]["issue"]
        assert missing["destination_completions"][0]["issue"] in run("status", farm, code=2).stdout
    finally:
        moved.rename(path)
    run("fill", farm)
    finished = json.loads(run("status", farm, "--json").stdout)
    assert finished["completed_replacements"] == finished["completed_full_proof_validated_groups"] == 3
    assert "Groups with a full proof: 3" in run("status", farm).stdout


def check_replot_mixed_group_sizes(run, directory, farm):
    tight, roomy = (directory / name for name in ("tight replacement volume", "roomy replacement volume"))
    mounted = []
    try:
        for volume, size in ((tight, "64m"), (roomy, "2304m")):
            volume.mkdir()
            subprocess.run(["mount", "-t", "tmpfs", "-o", "size=" + size, "tmpfs", volume], check=True)
            mounted.append(volume)
        source = tight / "legacy.plot"
        shutil.copyfile(farm / source.name, source)
        before = digest(source)
        reader = directory / "mixed capacity reader"
        (reader / "config").mkdir(parents=True)
        paths = [str(tight), str(roomy)]
        (reader / "config/config.yaml").write_text("self_hostname: localhost\nharvester:\n  num_threads: 1\n  plot_directories:\n" +
            "".join("  - " + json.dumps(path) + "\n" for path in paths), encoding="utf-8")
        (reader / "fixture.json").write_text(json.dumps({"roots": paths}), encoding="utf-8")
        options = ["--replot", "--chia-root", reader, "--chia-executable", directory / "chia-fixture",
                   "-k", 18, "-M", "2G"]
        preview = json.loads(run(*options, "--leave-free", 0).stdout)
        assert preview["feasible"] and preview["native_request"]["engine"] == "incremental"
        constrained = [batch for batch in preview["batches"] if batch["destination"] == str(tight)]
        normal = [batch for batch in preview["batches"] if batch["destination"] == str(roomy)]
        assert len(constrained) > 1 and all(batch["new_members"] == 1 and batch["workspace_bound_bytes"] < 64 << 20
                                           for batch in constrained)
        assert any(batch["new_members"] > 1 and batch["workspace_bound_bytes"] == 2 << 30 for batch in normal)
        public = json.loads(run(*options, "--leave-free", 0, "--save-plan", directory / "mixed capacity.plan").stdout)
        assert public["feasible"] and all("initial_private_job_allocation_bytes" not in row for row in public["space"])
        for row in preview["space"]:
            batches = [batch for batch in preview["batches"] if batch["destination"] == row["directory"]]
            publication = sum(batch["final_bound_bytes"] + batch["receipt_allocation_allowance_bytes"] for batch in batches)
            records = row["metadata_allocation_allowance_bytes"] + row["initial_private_job_allocation_bytes"]
            peak = max(batch["workspace_bound_bytes"] + batch["receipt_staging_bytes"] for batch in batches)
            assert publication + records + peak <= row["free_bytes"] + row["reclaimable_allocated_bytes"], row
        assert digest(source) == before and list(tight.iterdir()) == [source] and not list(roomy.iterdir())

        # Keep the old plot until its first replacement is farmable. Its actual
        # allocation then makes room for the remaining five members as one file.
        old = roomy / source.name
        shutil.move(source, old)
        with old.open("r+b") as stream:
            os.posix_fallocate(stream.fileno(), 0, 64 << 20)
        space = os.statvfs(roomy)
        headroom = space.f_bavail * space.f_frsize - ((2 << 30) - (16 << 20))
        limited = [*options, "--exclude-destination", tight, "--leave-free", headroom, "--replot-delete-ahead", "off",
                   "--max-groups", 2, "--max-total-members", 6]
        saved = directory / "opening group.plan"
        first = json.loads(run(*limited, "--save-plan", saved).stdout)
        restored = json.loads(run("--from-plan", saved, "-M", "2G").stdout)
        for review in (first, restored):
            assert review["feasible"] and review["reclaim_before_bytes"] == 0
            assert [(row["new_members"], row["source_count"]) for row in review["batches"]] == [(1, 1), (5, 0)]
        assert first["job_id"] == restored["job_id"]
        fixed = json.loads(run(*limited, "--group-members", 3, code=2).stdout)
        assert not fixed["feasible"] and [row["new_members"] for row in fixed["batches"]] == [3, 3]
        assert list(roomy.iterdir()) == [old] and not list(tight.iterdir())
    finally:
        for volume in reversed(mounted):
            subprocess.run(["umount", volume], check=True)


def check_mount_boundaries(binary, directory, options):
    # Called in a private Linux mount namespace. The reviewed source and all
    # mountpoints belong to this test's temporary fixture.
    check_positional_mounts(binary, directory)
    def run(*args, code=0):
        result = subprocess.run(replot_command(binary, "plan", *args, "--json"),
                                capture_output=True, text=True, timeout=180)
        assert result.returncode == code, (args, result.stdout, result.stderr)
        return result

    farm = directory / "old and new plots"
    adapter = ["--chia-root", directory / "reader", "--chia-executable", directory / "chia-fixture"]
    check_replot_mixed_group_sizes(run, directory, farm)
    check_replot_preparation_space(binary, directory, farm, adapter, options)
    output = directory / "mount output"
    alias = directory / "mounted source alias"
    child = farm / "mounted child"
    descendant = child / "protected subdirectory"
    for path in (output, alias, child):
        path.mkdir()
    subprocess.run(["mount", "-t", "tmpfs", "-o", "size=4m", "tmpfs", child], check=True)
    descendant.mkdir()
    marker = descendant / "keep"
    marker.touch()
    capture = ["--inventory", *adapter]
    assert "separate explicit roots" in run(*capture, farm, code=2).stderr
    unknown = run(farm, "--replot", directory / "inventory.plan", "--harvester", directory / "mixed farm.json",
                  *adapter, *options, code=2)
    assert "separate explicit roots" in unknown.stderr
    inventory = directory / "mounted child.inventory"
    for roots in ((child, farm), (farm, child)):
        catalog = json.loads(run(*capture, *roots).stdout)
        assert catalog["network"]["available"]
        assert {(Path(catalog["roots"][p["root"]]["path"]), p["relative_path"]) for p in catalog["plots"]} == {
            (farm, "legacy.plot"), (child, "protected subdirectory/keep")}
    marker.unlink()
    run(*capture, farm, child, "--save-plan", inventory)

    # An alias of the only retirement candidate's parent must also exclude
    # the candidate under its original spelling, without removing inventory.
    subprocess.run(["mount", "--bind", farm, alias], check=True)
    excluded = run(output, "--replot", inventory, "--harvester", directory / "mixed farm.json",
                   *adapter, *options, "--exclude-destination", alias, code=2)
    assert "no supported PoS1 retirement candidates" in excluded.stderr
    subprocess.run(["mount", "-o", "remount,bind,ro", alias], check=True)
    refused = run(alias, "--replot", inventory, "--harvester", directory / "mixed farm.json", *adapter, *options, code=2)
    assert "No writable plot destination" in refused.stderr and str(alias) in refused.stderr and "read-only" in refused.stderr
    # The destination coverage recheck must delegate the child even though
    # this replot invocation selects only the parent as an output directory.
    covered = run(farm, "--replot", inventory, "--harvester", directory / "mixed farm.json",
                  *adapter, *options, "--replot-exclude-root", farm, code=2)
    assert "no supported PoS1 retirement candidates" in covered.stderr
    subprocess.run(["umount", alias], check=True)
    subprocess.run(["mount", "--bind", descendant, alias], check=True)
    kept = json.loads(run(alias, output, "-k", "18", "--max-total-members", "1", "--capacity-bytes", "32M",
                          "--exclude-destination", farm).stdout)
    assert [item["directory"] for item in kept["destinations"]] == [str(output)]
    subprocess.run(["umount", alias], check=True)
    subprocess.run(["umount", child], check=True)
    marker = child / "same-volume"
    marker.touch()
    subprocess.run(["mount", "--bind", child, alias], check=True)
    for roots in ((farm, alias), (alias, farm)):
        catalog = json.loads(run("--inventory", *roots).stdout)
        copies = [plot for plot in catalog["plots"] if plot["relative_path"].endswith(marker.name)]
        assert len(copies) == 2 and all(plot["status"] == "protected" for plot in copies)
        assert sum(plot["alias_of"] is not None for plot in copies) == 1
    subprocess.run(["umount", alias], check=True)
    marker.unlink()

    # A drive can still be farmed after it loses write access. Capture its
    # full inventory again, and protect its old plot even with a separate writer.
    subprocess.run(["mount", "--bind", farm, farm], check=True)
    try:
        subprocess.run(["mount", "-o", "remount,bind,ro", farm], check=True)
        readonly_inventory = directory / "read-only farm.inventory"
        observed = json.loads(run(*capture, farm, "--save-plan", readonly_inventory).stdout)
        assert any(plot["relative_path"] == "legacy.plot" for plot in observed["plots"])
        kept = run(output, "--replot", readonly_inventory, "--harvester", directory / "mixed farm.json",
                   *adapter, *options, code=2)
        assert "No eligible PoS1 plots on writable source drives" in kept.stderr and str(farm) in kept.stderr
        assert "read-only" in kept.stderr and (farm / "legacy.plot").is_file()
    finally:
        subprocess.run(["umount", farm], check=True)


def check_replot(binary, root, reference=None):
    # Protocol fixtures exercise our gates and recovery, not third-party
    # harvester qualification or measured coexistence on a real farm.
    directory = root / "migration"
    directory.mkdir()
    counter = 0
    sync_probe = runpy.run_path(str(Path(__file__).with_name("recovery.py")))["publication_sync_environment"](directory)

    def command(*args):
        return replot_command(binary, *args)

    def run(*args, code=0, point=None, sync_fault=None, sync_absent=False, environment=None, cwd=None):
        nonlocal counter
        env = {**os.environ, **(environment or {})}
        env.pop("XCHPLOT2_GROW_FAILPOINT", None)
        if point:
            env["XCHPLOT2_GROW_FAILPOINT"] = point
        if sync_fault:
            parent, plot = sync_fault
            env.update(sync_probe, SYNC_DIRECTORY=str(parent), SYNC_PLOT=str(plot), SYNC_FAIL="1")
            if sync_absent:
                env["SYNC_ABSENT"] = "1"
        try:
            result = subprocess.run(command(*args), cwd=cwd,
                                    capture_output=True, text=True, encoding="utf-8", env=env, timeout=180)
        except subprocess.TimeoutExpired as error:
            last = (error.stderr or b"").decode("utf-8", errors="replace")
            assert SEED not in last.lower(), "migration diagnostics exposed the private seed"
            raise AssertionError("migration timed out. Last progress messages:\n" + last[-2048:]) from error
        counter += 1
        (directory / f"{counter:03d}.log").write_text(result.stdout + result.stderr, encoding="utf-8")
        assert SEED not in (result.stdout + result.stderr).lower(), "migration diagnostics exposed the private seed"
        assert result.returncode in (code if isinstance(code, tuple) else (code,)), (args, result.returncode, result.stdout, result.stderr)
        return result

    def wait_for_service(*args):
        nonlocal counter
        counter += 1
        log = directory / f"{counter:03d}.log"
        env = dict(os.environ)
        env.pop("XCHPLOT2_GROW_FAILPOINT", None)
        with log.open("w", encoding="utf-8") as output:
            process = subprocess.Popen(command(*args), stdout=output, stderr=output, env=env,
                                       creationflags=subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0)
            try:
                until = time.monotonic() + 60
                while time.monotonic() < until:
                    text = log.read_text(encoding="utf-8")
                    assert process.poll() is None, text
                    if "waiting for farming services" in text:
                        break
                    time.sleep(0.1)
                else:
                    raise AssertionError(("service outage did not enter retry", text))
                process.send_signal(signal.CTRL_BREAK_EVENT if os.name == "nt" else signal.SIGINT)
                assert process.wait(timeout=30) != 0
            finally:
                if process.poll() is None:
                    process.kill()
                    process.wait(timeout=30)
        assert SEED not in log.read_text(encoding="utf-8").lower()
        return text

    def published_output(review_file, reviewed, index=0, status=None):
        # Only live status can name a sealed replacement. Check the result against the approved lane and extent.
        if status is None:
            status = json.loads(run("plan", "--status", "--from-plan", review_file, "--json").stdout)
        if index < len(status["completed_outputs"]):
            output = status["completed_outputs"][index]
            name = output["path"]
        else:
            output = status["active_replacement"]
            name = output["publication_path"]
        assert output["batch"] == index and name and not output["issue"], (index, output)
        path = Path(name)
        lane = reviewed["batches"][index]
        assert path.parent == Path(lane["destination"]) and header(path)[3] == lane["new_members"], path
        return path

    def verified_record_rows(path):
        raw = path.read_bytes()
        assert raw[-65:] == hashlib.sha256(raw[:-65]).hexdigest().encode() + b"\n"
        return farming_plan_rows(raw[:-65])

    def check_receipt_fingerprint(path, output, lane):
        rows = verified_record_rows(path)
        assert rows[0] == b"ordinary-group-replot-receipt-v5\n"
        assert shlex.split(rows[-1].decode()) == [str(int(lane)), digest(output)]

    def private_replot_farm(path):
        return shlex.split(path.read_bytes()[:-65].decode("utf-8"))[8].encode("utf-8")

    def saved_replacement_authority(path, phase=None):
        record = path.read_bytes()
        body = record[:-65]
        assert record[-65:] == hashlib.sha256(body).hexdigest().encode() + b"\n"
        rows = farming_plan_rows(body)
        if phase is not None:
            assert rows[0] in (b"ordinary-group-replot-journal-v1\n", b"ordinary-group-replot-journal-v2\n",
                               b"ordinary-group-replot-journal-v3\n", b"ordinary-group-replot-journal-v4\n",
                               b"ordinary-group-replot-journal-v5\n", b"ordinary-group-replot-journal-v6\n",
                               b"ordinary-group-replot-journal-v7\n", b"ordinary-group-replot-journal-v8\n",
                               b"ordinary-group-replot-journal-v9\n", b"ordinary-group-replot-journal-v10\n")
            if rows[0] in (b"ordinary-group-replot-journal-v1\n", b"ordinary-group-replot-journal-v2\n"):
                return "stamp"
            identities = dict(zip(("verified_stage", "published", "ready"), rows[8:11]))
            identity = identities[phase]
        else:
            assert rows[0] in (b"ordinary-group-replot-receipt-v1\n", b"ordinary-group-replot-receipt-v2\n",
                               b"ordinary-group-replot-receipt-v3\n", b"ordinary-group-replot-receipt-v4\n",
                               b"ordinary-group-replot-receipt-v5\n")
            if rows[0] == b"ordinary-group-replot-receipt-v1\n":
                return "stamp"
            identity = rows[3]
        scheme, filesystem, handle_type, object_id = shlex.split(identity.decode("utf-8"))
        assert scheme in ("0", "1", "2")
        if phase is None:
            assert (scheme != "0") == durable_root, "receipt does not match the fixture filesystem's identity support"
        return "stamp" if scheme == "0" else "owner"

    farm = directory / "old and new plots"
    farm.mkdir()
    reader, executable = local_reader(directory, farm)
    fixture = {"roots": [str(farm)]}

    def flags(**values):
        temporary = reader / "fixture.next"
        temporary.write_text(json.dumps({**fixture, **values}), encoding="utf-8")
        temporary.replace(reader / "fixture.json")

    flags()
    source = farm / "legacy.plot"
    plot_id, legacy = pos1_source(POOL)
    source.write_bytes(legacy)
    source_hash = digest(source)
    adapter = ["--chia-root", reader, "--chia-executable", executable]
    checks = ["doctor", "--live", farm, *adapter, "--json"]
    # Bech32m contract address for the synthetic POOL puzzle hash.
    contract = "txch1gfpyysjzgfpyysjzgfpyysjzgfpyysjzgfpyysjzgfpyysjzgfpq443tqx"
    local = json.loads(run("doctor", *adapter, "-c", contract, "--json").stdout)
    assert any(row["name"] == "Plot NFT" and "--live" in row["detail"] for row in local["checks"]), local
    assert not any(row["name"] == "PoS2 solver" for row in local["checks"])
    missing = json.loads(run("doctor", "--live", "--chia-root", reader, "--chia-executable", directory / "absent",
                             "-c", contract, "--json", code=2).stdout)
    statuses = {row["name"]: row["status"] for row in missing["checks"]}
    assert not missing["ok"] and statuses["Chia config"] == "ok" and statuses["Chia CLI"] == "error", missing
    assert statuses["Plot NFT"] == "warning" and "Harvester" not in statuses, missing
    config_file = reader / "config" / "config.yaml"
    original = config_file.read_text(encoding="utf-8")
    config_file.write_text(original + "selected_network: &selected_network testnet11\nfarmer:\n  selected_network: *selected_network\n"
                           "solver:\n  selected_network: mainnet\n", encoding="utf-8")
    mismatched = run("doctor", "--live", *adapter, code=2).stdout
    assert all(word in mismatched for word in ("testnet11", "mainnet", "solver.selected_network", "restart")), mismatched
    config_file.write_text(original, encoding="utf-8")
    for changes, status, message in (
            ({}, "ok", "solver connection"),
            ({"solver_wrong_network": True}, "error", "genesis"),
            ({"solver_network": "mainnet"}, "error", "solver.selected_network"),
            ({"solver_stopped": True}, "warning", "starting"),
            ({"solver_disconnected": True}, "warning", "farmer.solver_peers"),
            ({"solver_unavailable": True}, "warning", "solver RPC")):
        flags(**changes)
        result = run(*checks, code=2 if status == "error" else 0)
        solver, = (r for r in json.loads(result.stdout)["checks"] if r["name"] == "PoS2 solver")
        assert solver["status"] == status and message in solver["detail"], solver
        assert "private solver error" not in result.stdout and "peer_host" not in result.stdout
    for changes, status, message in (
            ({}, "ok", "v2 Plot NFT"),
            ({"pool_protocol_version": 1}, "error", "v1 Plot NFT"),
            ({"pool_protocol_version": 2, "pool_external": True}, "ok", "v2 Plot NFT"),
            ({"omit_pool_version": True}, "warning", "did not report"),
            ({"pool_mismatch": True}, "error", "no matching contract"),
            ({"pool_protocol_version": 3}, "error", "unsupported")):
        flags(**changes)
        result = run(*checks, "-c", contract, code=2 if status == "error" else 0)
        nft, = (r for r in json.loads(result.stdout)["checks"] if r["name"] == "Plot NFT")
        assert nft["status"] == status and message in nft["detail"], nft
        if changes.get("pool_external"):
            assert "external pool" in nft["detail"] and "pool.example" not in result.stdout
        assert "owner_public_key" not in result.stdout and "authentication_token_timeout" not in result.stdout
    flags()
    listed = json.loads(run(*checks).stdout)
    assert any(row["name"] == "Plot paths" and row["detail"].startswith("1 matched, 0 unlisted")
               for row in listed["checks"]), listed
    inspected = json.loads(run(*checks, "--inspect").stdout)
    assert any(row["name"] == "Plot paths" and row["detail"].startswith("1 matched, 0 unlisted")
               and row["status"] == "info" for row in inspected["checks"]), inspected
    flags(reported_groups={str(source): {"plot_id": "a5" * 32}})
    different = json.loads(run(*checks, "--inspect").stdout)
    assert any(row["name"] == "Harvester mismatch" and "plot ID" in row["detail"]
               for row in different["checks"]), different
    flags(target_only=True)
    unlisted = json.loads(run(*checks).stdout)
    assert any(row["name"] == "Not listed by Chia" and row["detail"] == str(source)
               for row in unlisted["checks"]), unlisted
    flags()
    assert digest(source) == source_hash and not (farm / ".xchplot2").exists()
    inventory_file = directory / "inventory.plan"
    catalog = json.loads(run("plan", "--inventory", farm, *adapter, "--save-plan", inventory_file, "--json").stdout)
    assert catalog["network"]["available"] and len(catalog["plots"]) == 1
    # The test creates all source, destination and scratch directories on the same filesystem.
    durable_root = "durable_identity" in catalog["roots"][0]
    assert catalog["plots"][0]["header_validated"] and catalog["plots"][0]["plot_id"] == plot_id.hex()
    inventory_before = snapshot(farm)
    run("plan", "--inventory", farm, *adapter, "--farm-adapter-timeout-ms", 1, "--json", code=2)
    assert snapshot(farm) == inventory_before, "expired adapter inventory capture changed its source"
    assert snapshot(farm) == inventory_before and digest(source) == source_hash

    profile_file = directory / "mixed farm.json"
    ordinary_reader_file = directory / "ordinary reader profile.json"
    profile = json.loads(run("plan", "--farming-cores", 1, "--farming-memory-bytes", "256M",
                             "--save-profile", ordinary_reader_file, "--json").stdout)["farming_profile"]
    resources = catalog["farm_resources"]
    mib, ram = 1024 * 1024, 2 * 1024 * 1024 * 1024
    phase_cpu = min(2, len(os.sched_getaffinity(0)))
    cpu = next(r["id"] for r in resources["resources"] if r["kind"] == "cpu")
    memory = next(r["id"] for r in resources["resources"] if r["kind"] == "host_memory")
    disks = [r["id"] for r in resources["resources"] if r["kind"] == "storage"]
    for resource in resources["resources"]:
        resource.update(capacity=4 * ram if resource["kind"] == "host_memory" else phase_cpu if resource["kind"] == "cpu" else 1,
                        capacity_known=True, conditional_shared=resource["kind"] != "host_memory")
    resources.update(source="synthetic-protocol-fixture", producer="group-cli.py",
                     gate={"max_age_ms": 5000, "recovery_hold_ms": 0, "recovery_samples": 1,
                           "max_cpu_busy_permille": 950})
    for workload in resources["workloads"]:
        workload.update(format="chiapos-v1", decoder="fixture-reader", decoder_version="fixture-chia-v2",
                        backend="cpu", pool_difficulty="fixture", source="synthetic-protocol-fixture",
                        cost="serialized", bounded=True, scope_complete=True, quality_burst=1, proof_burst=1,
                        future_quality_burst=2, future_proof_burst=2, period_us=100000000, deadline_us=60000000,
                        uses=[{"resource": resource, "required_units": 1, "quality_us": 100, "proof_us": 100,
                               "blocking_us": 100} for resource in [cpu, *disks]] +
                             [{"resource": memory, "resident_units": mib, "transient_units": mib}])

    def demands(bytes_, cpu_lanes=1):
        return [{"resource": resource, "required_units": cpu_lanes if resource == cpu else 1, "work_us": 100, "blocking_us": 100,
                 "period_us": 100000000, "deadline_us": 60000000, "bounded": True} for resource in [cpu, *disks]] + [
                    {"resource": memory, "transient_units": bytes_, "bounded": True}]

    resources["native"] = {"bounded": True, "scope_complete": True, "covers_future_filter": True,
                           "phase_totals_include_controller": True, "host": catalog["host"], "k": 18, "strength": 2,
                           "reader": "stateless", "backend": "cpu", "engine": "incremental",
                           "max_ram_bytes": ram, "max_cpu_threads": 1, "max_batch_members": 1, "max_group_members": 1,
                           "max_construction_us": 120000000, "max_verification_us": 120000000,
                           "verification_cpu_threads": 1, "output_resources": disks, "scratch_resources": [],
                           "source_resources": disks, "construction": demands(ram + 64 * mib, phase_cpu),
                           "verification": demands(ram + 64 * mib, phase_cpu), "supervision": demands(ram, phase_cpu),
                           "cohorts": [{"max_members": 2, "new_farming": demands(mib), "proof_reserve": demands(mib)}]}
    profile["farm_resources"] = resources
    profile_file.write_text(json.dumps(profile), encoding="utf-8")
    options = ["-k", 18, "--group-members", 1, "--max-total-members", 1, "--max-groups", 1,
               "--workers", 1, "--batch-members", 1, "--construction", "incremental", "--destination-temp", "off",
               "--devices", "cpu", "--compute", "off", "-M", ram, "--headroom-bytes", 0,
               "--capacity-bytes", ram + 256 * mib, "--window-bytes", "64K", "--checkpoint-bytes", "64K"]
    available_chia, other_chia = check_replot_reader_discovery(run, directory, farm, reader, executable, options)
    check_large_replot_inventory(run, directory, legacy, executable, options)
    check_replot_pace(run, command, directory, legacy, executable, options)
    check_replot_queue_drain(run, directory, legacy, executable, options)
    check_replot_scratch_wait(run, command, directory, legacy, executable, options)
    check_replot_receipt_cursor(run, directory, legacy, executable, options)
    check_existing_group_registry(run, directory, legacy, executable, profile, options)
    # A fresh job needs no hand-written resource graph. Public preview remains
    # read-only; automatic limits do not promote foreign costs to known bounds.
    automatic = directory / "automatic fill"
    if shutil.which("unshare") and shutil.which("mount") and shutil.which("umount"):
        namespace = ["unshare", "--user", "--map-root-user", "--mount"]
        if subprocess.run([*namespace, "true"], capture_output=True).returncode == 0:
            subprocess.run([*namespace, sys.executable, __file__, "--mount-fixture", binary, directory, *map(str, options)],
                           check=True)
            # The mount vanished on namespace exit. Return the source tree
            # to its initial state for the rest of the migration scenarios.
            (farm / "mounted child").rmdir()
    automatic.mkdir()
    (automatic / "legacy.plot").write_bytes(legacy)
    automatic_reader = directory / "automatic reader"
    (automatic_reader / "config").mkdir(parents=True)
    (automatic_reader / "config/config.yaml").write_text(
        "self_hostname: localhost\nfull_node:\n  exempt_peer_networks: [\"fe80::/10\", 2606:4700:4700::64/128]\n"
        "harvester:\n  farmer_peers:\n  - host: 2001:db8::1\n    port: 8447\n  num_threads: 1\n  plot_directories:\n  - " +
        json.dumps(str(automatic)) + "\n  logging:\n    log_filename: log/debug.log\n", encoding="utf-8")
    (automatic_reader / "fixture.json").write_text(json.dumps({"roots": [str(automatic)]}), encoding="utf-8")
    (automatic_reader / "log").mkdir()
    reader_log = automatic_reader / "log/debug.log"
    reader_log.touch()
    automatic_source = [automatic, "--replot", "--chia-root", automatic_reader, "--chia-executable", executable]
    automatic_limits = [*options, "--group-members", 8, "--max-total-members", 8]
    automatic_args = [*automatic_source, *automatic_limits]
    before = snapshot(farm), snapshot(automatic)
    writer_options = ("--construction", "--destination-temp")
    default_writer = [value for index, value in enumerate(options)
                      if value not in writer_options and (not index or options[index - 1] not in writer_options)]
    for capacity, engine in ((64 * mib, "incremental"), (ram + 256 * mib, "auto")):
        plan = json.loads(run("plan", *automatic_source, *default_writer, "--capacity-bytes", capacity, "--json").stdout)
        batch, = plan["batches"]
        assert plan["feasible"] and plan["native_request"]["engine"] == engine and batch["new_members"] == 1, plan
        if engine == "incremental":
            assert 0 < batch["workspace_bound_bytes"] < capacity - batch["final_bound_bytes"], batch
        else:
            assert batch["workspace_bound_bytes"] == ram, batch
    # Leave grouping, extent, compute and construction at their defaults.
    # The constrained filesystem can hold several independent replacements.
    constrained = [*automatic_source, "-k", 18, "-M", ram, "--leave-free", 0, "--capacity-bytes", 64 * mib]
    automatic_groups = json.loads(run("plan", *constrained, "--json").stdout)
    assert automatic_groups["feasible"] and automatic_groups["native_request"]["engine"] == "incremental"
    assert len(automatic_groups["batches"]) > 1 and all(
        batch["new_members"] == 1 and 0 < batch["workspace_bound_bytes"] < 64 * mib for batch in automatic_groups["batches"])
    limited = json.loads(run("plan", *constrained, "--max-groups", 2, "--json").stdout)
    assert limited["feasible"] and [batch["new_members"] for batch in limited["batches"]] == [1, 1]
    exact = run("plan", *constrained, "--group-members", 2, "--json", code=2)
    assert "No room for a replacement" in exact.stderr and (snapshot(farm), snapshot(automatic)) == before
    automatic_preview = json.loads(run("plan", *automatic_args, "--json").stdout)
    assert automatic_preview["feasible"] and automatic_preview["resource_policy"] == "adaptive", automatic_preview
    review = directory / "idle farming with continuous replacement.plan"
    continuity = json.loads(run("plan", *automatic_args, "--replot-objective", "continuity",
                                "--farming-objective", "idle", "--farming-standby-seconds", 720,
                                "--farming-wake-ms", 500, "--save-plan", review, "--json").stdout)
    reviewed = review.read_bytes()
    replay = json.loads(run("fill", "--plan-only", "--from-plan", review, "--chia-root", automatic_reader,
                            "--chia-executable", executable, "-M", ram, "--json").stdout)
    assert continuity["fill_scope"] == replay["fill_scope"]
    for layout in (continuity, replay):
        assert (layout["objective"], layout["standby_seconds"], layout["wake_ms"]) == ("idle", 720, 500)
    assert review.read_bytes() == reviewed
    projection = continuity["projection"]
    assert continuity["feasible"] and continuity["reclaim_before_bytes"] == projection["early_files"] == 0
    assert projection["first_destination"] == str(automatic) and "Only destination" in projection["opening_reason"], projection
    assert projection["after_ready_files"] == continuity["selected_source_files"] == 1
    assert projection["minimum_retained_or_replaced_source_bytes"] == continuity["selected_source_allocated_bytes"]
    assert projection["peak_early_step"] is None and projection["largest_group_early_bytes"] == 0
    assert 0 < projection["one_member_construction_ram_bytes"] < continuity["native_request"]["ram_bytes"]
    assert projection["handoffs"][-1]["selected_old_files_remaining"] == 0
    drive, = projection["filesystem_dependencies"]
    assert drive["selected_source_files"] == drive["first_step"] == 1
    assert drive["direct_groups"] == len(continuity["batches"])
    assert drive["indirect_groups"] == drive["first_space_shortfall_bytes"] == 0
    assert drive["first_space_shortfall_step"] is None
    assert projection["handoffs"][-1]["confirmed_members"] == sum(b["new_members"] for b in continuity["batches"])
    assert projection["largest_group_workspace_bound_bytes"] == max(b["workspace_bound_bytes"] for b in continuity["batches"])
    assert (snapshot(farm), snapshot(automatic)) == before
    automatic_profile_file = directory / "automatic profile.json"
    automatic_setup = json.loads(run("plan", *automatic_args, "--save-profile", automatic_profile_file, "--json").stdout)
    automatic_profile = json.loads(automatic_profile_file.read_text(encoding="utf-8"))
    assert automatic_profile["farm_resources"]["schema"] == 2
    assert automatic_profile["farm_resources"]["policy"] == "adaptive"
    assert all(not workload["bounded"] and workload["cost"] == "unknown"
               for workload in automatic_profile["farm_resources"]["workloads"])
    assert not automatic_setup["resource_preparation"]["missing"], automatic_setup["resource_preparation"]
    # Refuse a bad contract before persisting the automatic job. A key-free
    # saved review must also report the remedy instead of waiting for health.
    automatic_fixture = automatic_reader / "fixture.json"
    identity = ["-f", FARMER, "--pool-ph", POOL, "-S", SEED]
    automatic_fixture.write_text(json.dumps({"roots": [str(automatic)], "pool_protocol_version": 1}), encoding="utf-8")
    refused = run("fill", *automatic_args, *identity, code=2)
    assert "v1 Plot NFT" in refused.stderr and (snapshot(farm), snapshot(automatic)) == before
    automatic_fixture.write_text(json.dumps({"roots": [str(automatic)], "omit_pool_version": True}), encoding="utf-8")
    refused = run("fill", review, "--chia-root", automatic_reader, "--chia-executable", executable,
                  "-M", ram, "--compute", "off", *identity, code=2)
    assert "did not report the Plot NFT version" in refused.stderr, refused
    assert (snapshot(farm), snapshot(automatic)) == before and review.read_bytes() == reviewed
    automatic_fixture.write_text(json.dumps({"roots": [str(automatic)]}), encoding="utf-8")
    run("fill", automatic, "--replot", *automatic_limits, *identity,
        environment={**available_chia, "CHIA_ROOT": str(automatic_reader)}, point="replot-job-prepared", code=86)
    prepared_automatic = private_record(automatic, "grow-replot.review").read_bytes()
    # Live status on an idle job uses the saved local selection without
    # opening the machine's default pool or acquiring an executor.
    idle = json.loads(run("status", automatic, "--live", "--timeout-ms", 30000, "--json", code=2).stdout)
    assert idle["diagnosis"]["status"] == "history-unknown"
    assert idle["compute"]["scope"] == "saved-job" and idle["compute"]["diagnosis"]["status"] == "disabled", idle["compute"]
    health_log = directory / "automatic-health.log"
    with health_log.open("w", encoding="utf-8") as output:
        process = subprocess.Popen(command("fill", automatic), stdout=output, stderr=output, env={**os.environ, **other_chia})
        def inject_until(message):
            until = time.monotonic() + 120
            while time.monotonic() < until:
                text = health_log.read_text(encoding="utf-8")
                assert process.poll() is None, text
                if any(message in line and "farming lookups are slow" in line and "resume automatically" in line
                       for line in text.splitlines()):
                    return
                # A genuine RAM or CPU shortage can drain construction before
                # our second slow lookup arrives. Let the gate reopen before
                # injecting more slow lookups, or the test itself prevents recovery.
                if message == "protected construction drained" and text.rfind(message) > text.rfind("migration resource admission resumed"):
                    time.sleep(0.05)
                    continue
                with reader_log.open("a", encoding="utf-8") as native_log:
                    native_log.write(time.strftime("%Y-%m-%dT%H:%M:%S") +
                                     ".000 harvester harvester.harvester: INFO 1 plots were eligible for farming. Time: 120.0 s.\n")
                time.sleep(0.05)
            raise AssertionError((message, text))

        try:
            # Slow lookups before admission should explain the wait without starting a replacement.
            inject_until("migration paused")
            assert (automatic / "legacy.plot").is_file() and not list(automatic.glob("*.gplot"))
            private_stage = ".xchplot2/replot-*/stage-0.building"
            assert not any(automatic.glob(private_stage)), "a replacement started while farming was degraded"
            # Once the incremental writer opens its private stage, another slow lookup must drain it.
            until = time.monotonic() + 120
            while not any(automatic.glob(private_stage)):
                assert process.poll() is None and time.monotonic() < until, health_log.read_text(encoding="utf-8")
                time.sleep(0.05)
            inject_until("protected construction drained")
            try:
                status = process.wait(timeout=180)
            except subprocess.TimeoutExpired as error:
                raise AssertionError("protected migration did not finish after the slow observation:\n" +
                                     health_log.read_text(encoding="utf-8")) from error
            assert status == 0, health_log.read_text(encoding="utf-8")
        finally:
            if process.poll() is None:
                process.kill()
                process.wait(timeout=30)
    health = health_log.read_text(encoding="utf-8")
    assert "migration resource admission resumed" in health and SEED not in health, health
    assert private_record(automatic, "grow-replot.review").read_bytes() == prepared_automatic
    assert not (automatic / "legacy.plot").exists() and digest(source) == source_hash
    automatic_output, = automatic.glob("*.gplot")
    run("verify", automatic_output, "--full", "--trials", 100)
    # Handoff sends directory fills to ordinary recovery. A new file identity
    # still needs the saved reader and farmer, even with no retirements left.
    backup = automatic_output.rename(directory / "completed migration backup")
    restored = automatic / "nested groups" / "restored copy.gplot"
    restored.parent.mkdir()
    shutil.copy2(backup, restored)
    assert not restored.samefile(backup)
    before_restore = snapshot(automatic)
    pending = json.loads(run("status", automatic, "--inspect", "--json", code=2).stdout)
    assert pending["durable_phase"] == "complete" and pending["diagnosis"]["status"] == "restore-confirmation-pending"
    assert str(restored) in pending["completed_outputs"][0]["issue"]
    action = pending["next_safe_action"]
    resume = shlex.split(action)[-3:]
    assert resume == ["fill", "--from-plan", str(private_record(automatic, "grow-replot.review"))]
    manifest = private_record(automatic, "grow-farm.plan")
    inspected = json.loads(run("status", "--manifest", manifest, "--inspect", "--json", code=2).stdout)
    assert inspected["diagnosis"]["next_safe_action"] == pending["diagnosis"]["next_safe_action"] == action
    for extra in ([], ["--replot"]):
        refused = run("fill", automatic, *extra, "--devices", "cpu", "--compute", "off", code=2)
        assert action in refused.stderr and str(restored) in refused.stderr, refused
    assert snapshot(automatic) == before_restore
    automatic_fixture.write_text(json.dumps({"roots": [str(automatic), str(restored.parent)]}), encoding="utf-8")
    # This budget covers the controller and farming checks. Generating a
    # member with the default construction workspace would exceed it.
    run(*resume, "--devices", "cpu", "--compute", "off", "-M", "640M")
    confirmed = json.loads(run("status", automatic, "--json").stdout)
    assert confirmed["diagnosis"]["status"] == "migration-complete"
    assert confirmed["completed_outputs"][0]["current_native_observation"] == "matching-confirmed-restore"
    assert confirmed["journal_digest"] == pending["journal_digest"] and confirmed["completed_receipt_chain_verified"]
    run("fill", automatic, "--devices", "cpu", "--compute", "off")
    assert digest(restored) == digest(backup) and not automatic_output.exists() and not (automatic / "legacy.plot").exists()
    flags()
    print("PASS automatic migration limits, live farming pause/recovery, private resume and full proofs", flush=True)
    # The normal fill command owns inventory, private preparation and resume.
    # Configuration discovery is additive; exclusions still count as active
    # farm scope but never receive output, temporary files or source deletion.
    direct = directory / "direct fill O'Brien[2026]"
    excluded = directory / "excluded café 🌱"
    direct.mkdir()
    excluded.mkdir()
    (direct / "legacy.plot").write_bytes(legacy)
    (excluded / "keep.txt").write_text("excluded directory remains unchanged", encoding="utf-8")
    extra_config = directory / "other farmer.yaml"
    escaped = json.dumps(str(excluded), ensure_ascii=False).replace("é", r"\xE9").replace("🌱", r"\U0001F331")
    extra_config.write_text(f"harvester:\n  plot_directories:\n  - {direct}\n  - {escaped}\n", encoding="utf-8")
    flags(roots=[str(farm), str(direct), str(excluded)])
    direct_profile = json.loads(json.dumps(profile))
    direct_catalog = json.loads(run("plan", "--inventory", farm, "--farm-config", extra_config, *adapter, "--json").stdout)
    assert {Path(entry["path"]) for entry in direct_catalog["roots"]} == {farm, direct, excluded}
    direct_profile["farm_resources"]["workloads"] = [
        {**resources["workloads"][0], "id": workload["id"], "plot_count": workload["plot_count"]}
        for workload in direct_catalog["farm_resources"]["workloads"]]
    direct_profile_file = directory / "direct farm.json"
    direct_profile_file.write_text(json.dumps(direct_profile), encoding="utf-8")
    direct_args = [direct, "--replot", "--farm-config", extra_config, "--exclude-destination", farm, excluded,
                   "--harvester", direct_profile_file, *adapter, *options, "--max-groups", 2, "--max-total-members", 2]
    # A crash after publishing just the first review leaves the second drive
    # available for another job. Retrying must not copy private keys into it.
    first, second = directory / "first drive", directory / "other job drive"
    first.mkdir()
    second.mkdir()
    (first / "legacy.plot").write_bytes(legacy)
    (second / "keep.txt").write_bytes((excluded / "keep.txt").read_bytes())
    flags(roots=[str(farm), str(first), str(second)])
    pair_profile = json.loads(json.dumps(direct_profile))
    pair_profile["farm_resources"]["native"]["cohorts"][0]["max_members"] = 8
    pair_file = directory / "pair.json"
    pair_file.write_text(json.dumps(pair_profile), encoding="utf-8")
    run("fill", first, second, "--replot", "--exclude-destination", farm, "--harvester", pair_file,
        *adapter, *options, "--max-groups", 2, "--max-total-members", 2, "-f", FARMER, "--pool-ph", POOL,
        "-S", SEED, point="replot-job-prepared", code=86)
    run("fill", "--directory-only", second, *options, "-f", FARMER, "--pool-ph", POOL, "-S", SEED, point="farm-plan-published", code=86)
    untouched = snapshot(first), snapshot(second)
    refusal = run("fill", first, "--compute", "off", code=2).stderr
    assert "different saved fill job" in refusal and "Keep both jobs intact" in refusal, refusal
    assert shlex.split(refusal.rsplit("check the drive with ", 1)[1])[-2:] == ["status", str(second)], refusal
    assert untouched == (snapshot(first), snapshot(second))
    run("fill", second, "--compute", "off", "--devices", "cpu")
    assert list(second.glob("*.gplot")) and not private_record(second, "grow-replot.review").exists()
    # A crash midway through initial staging leaves a direct review on
    # every destination but no journal at all on the last destination.
    def interrupted_pair(name):
        left, right = directory / f"{name} left", directory / f"{name} right"
        left.mkdir()
        right.mkdir()
        (left / "legacy.plot").write_bytes(legacy)
        (right / "keep.txt").write_bytes((excluded / "keep.txt").read_bytes())
        flags(roots=[str(farm), str(left), str(right)])
        run("fill", left, right, "--replot", "--exclude-destination", farm, "--harvester", pair_file,
            *adapter, *options, "--max-groups", 2, "--max-total-members", 2, "-f", FARMER, "--pool-ph", POOL,
            "-S", SEED, point="replot-journal-all-staged", code=86)
        missing = private_record(right, "grow-replot.plan.next")
        missing.unlink()
        return left, right, missing

    left, right, missing = interrupted_pair("starting")
    other = private_record(right, "grow-replot.review")
    original_review = other.read_bytes()
    other.write_bytes(private_record(first, "grow-replot.review").read_bytes())
    refused = run("fill", left, "--compute", "off", code=2)
    assert "review" in refused.stderr and not missing.exists()
    other.write_bytes(original_review)
    partial = json.loads(run("status", left, "--json").stdout)
    assert partial["replica_publication_pending"] and partial["diagnosis"]["status"] == "publication-pending"
    run("fill", left, "--compute", "off", point="replot-controller-authority-durable", code=86)
    assert private_record(right, "grow-replot.plan").is_file()
    assert digest(left / "legacy.plot") == source_hash

    # A revised policy must still recover the original private job when
    # the controller has not saved its own copy yet.
    left, right, missing = interrupted_pair("revised")
    initial = private_record(left, "grow-replot.review")
    original = initial.read_bytes()
    revised = directory / "partial start successor.plan"
    settings = ["--harvester", pair_file, *adapter, "--max-groups", 2, "--max-total-members", 2]
    before = snapshot(left), snapshot(right)
    run("plan", "--revalidate", "--from-plan", initial, *settings, "--save-plan", revised)
    pending = json.loads(run("status", revised, "--json").stdout)
    assert pending["selected_policy_binding"] == "pending" and pending["diagnosis"]["status"] == "publication-pending"
    assert shlex.split(pending["next_safe_action"])[-3:] == ["fill", "--from-plan", str(revised)]
    assert (snapshot(left), snapshot(right)) == before and not missing.exists()
    run("fill", "--from-plan", revised, *settings, point="replot-controller-authority-durable", code=86)
    current = json.loads(run("status", revised, "--json").stdout)
    assert current["selected_policy_binding"] == "active"
    controller = Path(current["controller_authority"]["directory"])
    assert private_record(controller, "grow-replot.review").read_bytes() == initial.read_bytes() == original
    assert private_record(right, "grow-replot.plan").is_file() and digest(left / "legacy.plot") == source_hash
    flags(roots=[str(farm), str(direct), str(excluded)])
    unchanged = snapshot(farm), snapshot(direct), snapshot(excluded)
    preview = json.loads(run("plan", *direct_args, "--json").stdout)
    assert preview["feasible"] and preview["farming_confirmation"] == "directory"
    assert preview["selected_source_files"] == 1 and preview["protected_inventory_entries"] == 2
    assert preview["reclaim_before_bytes"] == catalog["plots"][0]["identity"]["allocated_bytes"]
    dry = json.loads(run("fill", *direct_args, "--replot-delete-ahead", "auto", "--plan-only", "--json").stdout)
    assert dry["feasible"] and dry["selected_source_files"] == preview["selected_source_files"]
    assert dry["reclaim_before_bytes"] == preview["reclaim_before_bytes"]
    direct_setup = json.loads(run("plan", *direct_args, "--save-profile", directory / "direct setup.json", "--json").stdout)
    guided_command = shlex.split(direct_setup["next_command"])[1:]
    assert guided_command[guided_command.index("--replot-delete-ahead") + 1] == "auto"
    assert "" not in guided_command and "--replot" in guided_command and "--exclude-destination" in guided_command
    guided_command[guided_command.index("--save-plan") + 1] = str(directory / "direct preview.plan")
    guided_preview = json.loads(run(*guided_command, "--json").stdout)
    assert guided_preview["feasible"] and guided_preview["selected_source_files"] == 1
    assert (snapshot(farm), snapshot(direct), snapshot(excluded)) == unchanged
    refused = run("fill", *direct_args, "-f", FARMER, "-p", FARMER, "-S", SEED, code=2)
    assert "cannot be used for PoS2 replacements" in refused.stderr and "-c POOL_ADDRESS" in refused.stderr
    assert (snapshot(farm), snapshot(direct), snapshot(excluded)) == unchanged
    run("fill", *direct_args, "-f", FARMER, "--pool-ph", POOL, "-S", SEED, point="replot-job-prepared", code=86)
    prepared = private_record(direct, "grow-replot.review")
    assert prepared.is_file() and prepared.stat().st_mode & 0o077 == 0 and not private_record(direct, "grow-replot.plan").exists()
    assert digest(direct / "legacy.plot") == source_hash and (snapshot(farm), snapshot(excluded)) == (unchanged[0], unchanged[2])
    # Before a journal exists, the only saved format is inside the private
    # review. Keep its inner and outer checksums valid for this inspection.
    saved_review = prepared.read_bytes()
    body = saved_review[:-65]
    review_body = shlex.split(body.decode())[1].encode()
    prefix = b"ordinary-group-farming-v14 pos2-1.0 "
    other = b"ordinary-group-farming-v14 example-9 "
    assert review_body.count(prefix) == 1
    changed = body.replace(prefix, other).replace(hashlib.sha256(review_body).hexdigest().encode(),
                                                 hashlib.sha256(review_body.replace(prefix, other)).hexdigest().encode())
    prepared.write_bytes(changed + hashlib.sha256(changed).hexdigest().encode() + b"\n")
    foreign_before = snapshot(direct)
    check_other_format_diagnosis(run, direct, prepared, replot=True)
    assert snapshot(direct) == foreign_before
    prepared.write_bytes(saved_review)
    prepared_hash = digest(prepared)
    protected = snapshot(direct)
    controls = directory / "migration controls.toml"
    protections = (
            ("replot-delete-ahead=off", "exceeding the requested --replot-delete-ahead off"),
            ("replot-objective=continuity", "exceeding the requested --replot-delete-ahead off"),
            ("replot-max-source-bytes=1", "--replot-max-source-bytes conflicts"),
            ("replot-verification=strict", "--replot-verification or proof schedule conflicts"),
            ("replot-confirmation=file", "--replot-confirmation conflicts"))
    for policy, detail in protections:
        for selector in (("--from-plan", prepared), (prepared,), (direct,), ("--resume", direct)):
            action = "replot=true\nresume=true\n" if prepared in selector or "--resume" in selector else ""
            controls.write_text(f"[fill]\n{action}{policy}\n", encoding="utf-8")
            blocked = run("fill", *selector, "--config", controls, "--plan-only", "--compute", "off", code=2)
            assert detail in blocked.stderr, (policy, selector, blocked.stderr)
            assert snapshot(direct) == protected
    controls.write_text("[fill]\nreplot-confirmation=directory\nreplot-max-source-bytes=1G\n", encoding="utf-8")
    online = json.loads(run("fill", "--resume", direct, "--config", controls, "--plan-only", "--compute", "off", "--json").stdout)
    assert snapshot(direct) == protected
    controls.write_text("[fill]\nreplot=true\n", encoding="utf-8")
    for operation in ("plan", "fill"):
        repair = run(operation, direct, "--repair-only", "--config", controls, "--compute", "off", code=2)
        assert "--repair-only applies to ordinary saved fills" in repair.stderr, repair.stderr
        assert snapshot(direct) == protected
        for stop in ("--no-resume", "--no-replot"):
            assert stop in run(operation, direct, stop, "--compute", "off", code=2).stderr
            assert snapshot(direct) == protected
        for requested in (("--replot-confirmation", "file"), ("--replot-verification", "strict"),
                          ("--replot-verification", "sampled", "--replot-proof-first-groups", 2),
                          ("--replot-exclude-root", direct), ("--replot-source-root", excluded),
                          ("--replot-max-source-bytes", 1)):
            assert requested[0] in run(operation, *direct_args, *requested, code=2).stderr
            assert snapshot(direct) == protected
        refused = run(operation, *direct_args, "--replot-delete-ahead", "off", code=2)
        assert "exceeding the requested --replot-delete-ahead off" in refused.stderr
        assert digest(prepared) == prepared_hash and digest(direct / "legacy.plot") == source_hash
        assert not private_record(direct, "grow-replot.plan").exists()
    status = json.loads(run("status", direct, "--json").stdout)
    assert status["durable_phase"] == "no-journal-found" and digest(prepared) == prepared_hash
    assert json.loads(run("status", "--json", cwd=direct).stdout)["durable_phase"] == status["durable_phase"]
    dotted = str(direct) + "/./.xchplot2/../.xchplot2/./grow-replot.review"
    assert json.loads(run("status", "--from-plan", dotted, "--json").stdout)["durable_phase"] == status["durable_phase"]
    private_alias = directory / "private metadata alias"
    private_alias.symlink_to(prepared.parent, target_is_directory=True)
    before = snapshot(direct)
    for selector in (prepared.parent, private_alias):
        for operation in (("plan",), ("fill",), ("status",), ("plan", "--status"), ("pause", "--policy-only")):
            refused = run(*operation, selector, code=2)
            assert "reserved .xchplot2" in refused.stderr, (operation, selector, refused.stderr)
            assert snapshot(direct) == before, "private directory selection changed the prepared migration"
    copied = directory / "other job" / ".xchplot2"
    copied.mkdir(mode=0o700, parents=True)
    shutil.copy2(prepared, copied / prepared.name)
    assert "outside its saved destinations" in run("status", "--from-plan", copied / prepared.name, "--json", code=2).stderr
    flags(roots=[str(farm), str(direct), str(excluded)], farmer_unloaded=True)
    direct_alias = directory / "direct alias"
    direct_alias.symlink_to(direct, target_is_directory=True)
    run("status", "--from-plan", direct_alias / ".xchplot2" / prepared.name, "--json", code=2)
    run("fill", "--resume", direct, "--if-scope", online["fill_scope"], "--compute", "off",
        point="replot-journal-all-staged", code=86)
    staged = snapshot(direct)
    refused = run("pause", direct, "--policy-only", "--if-scope", online["fill_scope"], code=2)
    assert "migration or its controls changed" in refused.stderr and snapshot(direct) == staged, refused
    for stop in ("--no-resume", "--no-replot"):
        assert stop in run("fill", direct, stop, "--compute", "off", code=2).stderr
        assert snapshot(direct) == staged
    # Resume must check the same deletion ceiling as fill before publishing
    # a control, even when the coordinator is stopped or the review is named.
    controls.write_text("[fill]\nreplot-delete-ahead=off\n", encoding="utf-8")
    run("pause", direct, "--config", controls)
    paused = snapshot(direct)
    for policy, detail in (*protections, ("replot=false\nreplot-inventory=unused.json", "--no-replot conflicts")):
        controls.write_text(f"[fill]\n{policy}\n", encoding="utf-8")
        blocked = run("resume", "--policy-only", "--config", controls, cwd=direct, code=2)
        assert detail in blocked.stderr, (policy, blocked.stderr)
        assert snapshot(direct) == paused
    for settings, selector in (
            ("[fill]\nreplot-delete-ahead=off\n", ("--from-plan", prepared, "--policy-only")),
            ("reclaim-before-bytes=0\n", (direct,)),
            ("replot-delete-ahead=auto\n[defaults]\nreplot-delete-ahead=off\n", (prepared, "--destination", direct))):
        controls.write_text(settings, encoding="utf-8")
        blocked = run("resume", *selector, "--config", controls, code=2)
        assert "exceeding the requested --replot-delete-ahead off" in blocked.stderr
        assert snapshot(direct) == paused
    stopped = json.loads(run("status", direct, "--json", "--config", controls).stdout)
    journal = private_record(direct, "grow-replot.plan.next")
    selected = json.loads(run("status", "--manifest", journal, "--json").stdout)
    assert selected["control_scope"] == stopped["control_scope"] and Path(selected["review_path"]).samefile(prepared)
    # The all-staged interruption still needs reconciliation. Finishing it
    # will not clear the pause, so show both actions in the right order.
    assert stopped["effective_control"] == "paused" and stopped["diagnosis"]["blocking"]
    assert stopped["diagnosis"]["status"] == "publication-pending", stopped["diagnosis"]
    action = stopped["next_safe_action"]
    assert "--from-plan" in action and "paused" in action and "'resume'" in action, action
    assert action.index("--from-plan") < action.index("'resume'")
    controls.write_text("[fill]\nexclude-destination=" + json.dumps(str(direct), ensure_ascii=False) + "\n", encoding="utf-8")
    blocked = run("resume", "--from-plan", prepared, "--config", controls, code=2)
    assert "excluded" in blocked.stderr and str(direct) in blocked.stderr and snapshot(direct) == paused
    controls.write_text("[defaults]\nreplot-delete-ahead=off\n[fill]\nreplot-delete-ahead=auto\npaths-from=absent.list\n",
                        encoding="utf-8")
    run("resume", direct, "--policy-only", "--config", controls, "--if-scope", stopped["control_scope"])
    check_wait_dashboard(command("fill", direct_alias, "--compute", "off", "--tui"))
    assert digest(direct / "legacy.plot") == source_hash
    waiting_log = directory / "direct waiting.log"
    with waiting_log.open("w", encoding="utf-8") as output:
        waiting = subprocess.Popen(command("fill", direct_alias, "--compute", "off", "--json"), stdout=output, stderr=output)
        try:
            until = time.monotonic() + 120
            while "waiting for farming services" not in waiting_log.read_text(encoding="utf-8"):
                assert waiting.poll() is None, waiting_log.read_text(encoding="utf-8")
                assert time.monotonic() < until, "direct replot did not retain its published replacement while waiting"
                time.sleep(0.1)
            publications = {path: digest(path) for path in direct.glob("*.gplot")}
            assert 1 <= len(publications) <= 2 and digest(direct / "legacy.plot") == source_hash
            status = check_replot_confirmation_wait(run, waiting, prepared)
            controls.write_text("[defaults]\nreplot-delete-ahead=auto\n[fill]\nreclaim-before-bytes=0\n", encoding="utf-8")
            blocked = run("resume", direct, "--config", controls, code=2)
            assert "exceeding the requested --replot-delete-ahead off" in blocked.stderr
            # Directory confirmation lets the next group start while the farmer
            # catches up. Only published batches must have released their stage.
            artifacts = replot_artifacts(direct, status["job_id"])
            published = [status["active_replacement"]["batch"]]
            published.extend(item["batch"] for item in status["queued_outputs"] if item["published"])
            for batch in published:
                stage = artifacts / f"stage-{batch}.building"
                assert not stage.exists(), f"published replacement retained construction scratch: {stage}"
            flags(roots=[str(farm), str(direct), str(excluded)], first_replacement_only=True)
            assert waiting.wait(timeout=120) == 0, waiting_log.read_text(encoding="utf-8")
            assert {path: digest(path) for path in publications} == publications
        finally:
            if waiting.poll() is None:
                waiting.terminate()
                waiting.wait(timeout=30)
    assert not (direct / "legacy.plot").exists() and private_record(direct, "grow-farm.plan").is_file()
    assert not list(direct.rglob("*.building")), "completed migration retained construction scratch"
    direct_paths = list(direct.glob("*.gplot"))
    assert len(direct_paths) == 2 and digest(prepared) == prepared_hash
    for path in direct_paths:
        run("verify", path, "--full", "--trials", 100)
    assert (snapshot(farm), snapshot(excluded)) == (unchanged[0], unchanged[2])
    completed_hashes = {path: digest(path) for path in direct_paths}
    for packed, field, value, reason in ((False, "size", 28, "plot size"),
                                         (False, "meta_group", 212, "collection"),
                                         (True, "group_size", 999, "member count")):
        flags(roots=[str(direct)], packed_plots=packed, reported_groups={str(direct_paths[0]): {field: value}})
        mismatch = json.loads(run("doctor", "--live", "--inspect", direct, *adapter, "--json").stdout)
        assert any(row["name"] == "Harvester mismatch" and reason in row["detail"] for row in mismatch["checks"]), mismatch
        assert any(row["name"] == "Plot paths" and row["detail"].startswith("1 matched, 0 unlisted")
                   for row in mismatch["checks"]), mismatch
    flags(roots=[str(farm), str(direct), str(excluded)], farmer_unavailable=True)
    completed = json.loads(run("plan", direct_alias, "--compute", "off", "--devices", "cpu", "--json").stdout)
    assert completed["migration_managed"] and not completed.get("replot_review")
    run("fill", direct_alias, "--compute", "off", "--devices", "cpu", "--quiet", "--no-replot")
    assert {path: digest(path) for path in direct_paths} == completed_hashes
    flags()
    print("PASS direct replot, discovery, exclusions, read-only preview, private recovery and delayed farming confirmation", flush=True)
    # The durable pending queue can make progress on another directory while
    # one drive is absent. Exercise actual publication/crash recovery and the
    # ordinary causal control mailbox with a stable controller authority.
    queue_dirs = [directory / "queue left", directory / "queue right"]
    for path in queue_dirs:
        path.mkdir()
    queue_source = queue_dirs[0] / "legacy.plot"
    queue_source.write_bytes(legacy)
    queue_reader = directory / "queue reader"
    (queue_reader / "config").mkdir(parents=True)
    (queue_reader / "config/config.yaml").write_text(
        "self_hostname: localhost\nharvester:\n  num_threads: 1\n  plot_directories:\n" +
        "".join("  - " + json.dumps(str(path)) + "\n" for path in queue_dirs), encoding="utf-8")

    def queue_flags(**values):
        temporary = queue_reader / "fixture.next"
        temporary.write_text(json.dumps({"roots": list(map(str, queue_dirs)), **values}), encoding="utf-8")
        temporary.replace(queue_reader / "fixture.json")

    queue_flags()
    queue_adapter = ["--chia-root", queue_reader, "--chia-executable", executable]
    queue_inventory = directory / "queue inventory.plan"
    queue_catalog = json.loads(run("plan", "--inventory", *queue_dirs, *queue_adapter,
                                  "--save-plan", queue_inventory, "--json").stdout)
    queue_profile = json.loads(json.dumps(profile))
    queue_profile["farm_resources"]["workloads"] = [
        {**resources["workloads"][0], "id": workload["id"], "plot_count": workload["plot_count"]}
        for workload in queue_catalog["farm_resources"]["workloads"]]
    queue_profile["farm_resources"]["native"]["cohorts"][0]["max_members"] = 10
    queue_profile_file = directory / "queue profile.json"
    queue_profile_file.write_text(json.dumps(queue_profile), encoding="utf-8")
    queue_review = directory / "queue migration.plan"
    queue_options = [*options, "--max-groups", 5, "--max-total-members", 5]
    queue_plan = json.loads(run("plan", *queue_dirs, "--replot-inventory", queue_inventory,
                               "--harvester", queue_profile_file, *queue_adapter, *queue_options,
                               "--replot-delete-ahead", "off", "--save-plan", queue_review, "--json").stdout)
    assert queue_plan["feasible"] and len(queue_plan["batches"]) == 10
    queue_execute = ["fill", "--from-plan", queue_review, *queue_options]
    run(*queue_execute, "--if-scope", queue_plan["fill_scope"], "--harvester", queue_profile_file, *queue_adapter,
        "-f", FARMER, "--pool-ph", POOL, "-S", SEED, point="replot-controller-authority-durable", code=86)
    # A control can reach a drive before the controller copy is written.
    # Losing that drive must not let another command reuse its sequence.
    run("pause", "--from-plan", queue_review, "--policy-only", point="farm-control-published", code=86)
    first, = (path for path in queue_dirs if private_record(path, "grow-farm.update.controls").exists())
    second, = (path for path in queue_dirs if path != first)
    first_offline, second_offline = directory / "first offline", directory / "second offline"
    first.rename(first_offline)
    second.rename(second_offline)
    detached = run("resume", "--from-plan", queue_review, "--policy-only", code=2)
    assert "Reconnect one original destination" in detached.stderr, detached
    second_offline.rename(second)
    run("resume", "--from-plan", queue_review, "--policy-only")
    first_offline.rename(first)
    conflict = json.loads(run("status", queue_review, "--json").stdout)
    assert conflict["control_conflicts"] == ["control"] and conflict["effective_control"] == "paused"
    assert conflict["diagnosis"]["status"] == "control-conflict", conflict["diagnosis"]
    advice = shlex.split(conflict["next_safe_action"])
    action = advice[advice.index("pause"):advice.index("--policy-only") + 1]
    assert action == ["pause", "--from-plan", str(queue_review), "--policy-only"], advice
    refused = run(*action, "--if-scope", queue_plan["fill_scope"], code=2)
    assert "migration or its controls changed" in refused.stderr, refused
    run(*action, "--if-scope", conflict["control_scope"])
    resolved = json.loads(run("status", queue_review, "--json").stdout)
    assert not resolved["control_conflicts"] and resolved["effective_control"] == "paused"
    assert resolved["control_scope"] != conflict["control_scope"]
    resume = ["resume", "--from-plan", queue_review, "--policy-only"]
    refused = run(*resume, "--if-scope", conflict["control_scope"], code=2)
    assert "migration or its controls changed" in refused.stderr, refused
    run(*resume, "--if-scope", resolved["control_scope"])
    parked = queue_dirs[0].with_name("queue left offline")
    queue_dirs[0].rename(parked)
    queue_flags(farmer_unloaded=True)
    queue_dirs[0].mkdir()
    foreign = queue_dirs[0] / "grow-replot.plan"
    foreign.write_bytes(b"foreign legacy metadata")
    status = run("status", queue_review, "--json", code=2)
    assert "will not be valid on Chia mainnet" not in status.stderr
    assert status.stdout, ("unavailable migration status returned no JSON", status.stderr)
    unavailable = json.loads(status.stdout)
    assert unavailable["controller_authority"]["available"] and not unavailable["replicas"][0]["available"]
    assert list(queue_dirs[0].iterdir()) == [foreign] and foreign.read_bytes() == b"foreign legacy metadata"
    started = run(*queue_execute, point="replot-queue-admitted", code=86)
    assert started.stderr.count("will not be valid on Chia mainnet") == 1
    assert "permanently delete old plots" in started.stderr and "WARNING" not in started.stdout
    admitted, = json.loads(run("status", queue_review, "--json", code=2).stdout)["queued_outputs"]
    assert admitted["path"] is None and admitted["current_native_observation"] == "construction-reserved"
    assert Path(queue_plan["batches"][admitted["batch"]]["destination"]) == queue_dirs[1]
    assert list(queue_dirs[0].iterdir()) == [foreign] and foreign.read_bytes() == b"foreign legacy metadata"
    foreign.unlink()
    queue_dirs[0].rmdir()
    # Job-wide drain must let the admitted replacement finish even while
    # the drive at the receipt cursor remains offline.
    run("drain", "--from-plan", queue_review, "--policy-only")
    for point in ("replot-queue-verified", "replot-queue-publication-renamed", "replot-queue-published"):
        run(*queue_execute, point=point, code=86)
        assert digest(parked / "legacy.plot") == source_hash and not queue_dirs[0].exists()
        if point == "replot-queue-verified":
            parked.rename(queue_dirs[0])
            draining = json.loads(run("status", queue_review, "--json").stdout)
            assert shlex.split(draining["next_safe_action"])[-3:] == ["fill", "--from-plan", str(queue_review)], draining["diagnosis"]
            queue_dirs[0].rename(parked)
            artifacts = replot_artifacts(queue_dirs[1], queue_plan["job_id"])
            stage = artifacts / f"stage-{admitted['batch']}.building"
            queued_rows = verified_record_rows(private_record(queue_dirs[1], "grow-replot.plan"))
            assert queued_rows[0] == b"ordinary-group-replot-journal-v10\n"
            assert shlex.split(queued_rows[-2].decode()) == [""]
            assert shlex.split(queued_rows[-1].decode()) == [digest(stage)]
        if sync_probe and point == "replot-queue-publication-renamed":
            queued_file, = queue_dirs[1].glob("*.gplot")
            before = json.loads(run("status", queue_review, "--json", code=2).stdout)
            failed = run(*queue_execute, code=2, sync_fault=(queue_dirs[1], queued_file))
            assert "observed plot directory sync" in failed.stderr and "migration publication directory" in failed.stderr, failed
            after = json.loads(run("status", queue_review, "--json", code=2).stdout)
            assert before["journal_digest"] == after["journal_digest"] and not after["queued_outputs"][0]["published"]
            assert digest(parked / "legacy.plot") == source_hash and not queue_dirs[0].exists()
    run("resume", "--from-plan", queue_review, "--policy-only")
    queue_log = directory / "queue waiting.log"

    def queue_status():
        return poll_replot_status(run, queue_review, code=0 if queue_dirs[0].exists() else 2)

    def await_queue(process, predicate, timeout=120):
        until = time.monotonic() + timeout
        while time.monotonic() < until:
            assert process.poll() is None, queue_log.read_text(encoding="utf-8")
            value = queue_status()
            if value["journal_snapshot_consistent"] and predicate(value):
                return value
            time.sleep(0.2)
        raise AssertionError(("migration state did not converge", value, queue_log.read_text(encoding="utf-8")))

    with queue_log.open("w", encoding="utf-8") as output:
        process = subprocess.Popen(command(*queue_execute), stdout=output, stderr=output,
                                   creationflags=subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0)
        try:
            state = await_queue(process, lambda value: len(value["queued_outputs"]) == 2 and
                                all(item["published"] for item in value["queued_outputs"]))
            assert state["controller_authority"]["available"] and state["pending_output_limit"] == 3
            healthy_hashes = {path: digest(path) for path in queue_dirs[1].glob("*.gplot")}
            assert len(healthy_hashes) == 2 and digest(parked / "legacy.plot") == source_hash
            run("pause", "--from-plan", queue_review, "--if-scope", state["control_scope"])
            await_queue(process, lambda value: value["effective_control"] == "paused")
            process.send_signal(signal.CTRL_BREAK_EVENT if os.name == "nt" else signal.SIGINT)
            assert process.wait(timeout=30) != 0
        finally:
            if process.poll() is None:
                process.kill()
                process.wait(timeout=30)
    stopped = queue_status()
    assert stopped["effective_control"] == "paused" and not queue_dirs[0].exists()
    run("resume", "--from-plan", queue_review, "--policy-only")
    # A reviewed successor must retain independent recovery too. Review and
    # activate it with every original root present, then lose the same drive
    # again while the two published queue entries remain owned by the job.
    parked.rename(queue_dirs[0])
    queue_flags()
    queue_config = queue_reader / "config/config.yaml"
    queue_config.write_text(queue_config.read_text(encoding="utf-8").replace("num_threads: 1", "num_threads: 2"), encoding="utf-8")
    queue_successor = directory / "queue successor.plan"
    queue_authority = Path(stopped["controller_authority"]["directory"])
    queue_before = tuple(snapshot(path) for path in [*queue_dirs, queue_authority])
    recovery = json.loads(run("status", queue_review, "--inspect", "--json").stdout)["controller_recovery"]
    assert recovery["status"] == "migration" and "original migration controller" in recovery["guidance"], recovery
    if os.name != "nt":
        import fcntl
        with private_record(queue_authority, "grow-farm.owner").open("rb") as owner:
            fcntl.flock(owner, fcntl.LOCK_EX | fcntl.LOCK_NB)
            held = json.loads(run("status", queue_review, "--inspect", "--json").stdout)
            assert held["controller_recovery"]["status"] == "writer-present" and held["controller_recovery"]["held_locks"] == 1
            assert held["diagnosis"]["status"] == "owner-unconfirmed" and "writer to exit" in held["next_safe_action"], held["diagnosis"]
    other_account = directory / "other controller"
    account = {"LOCALAPPDATA" if os.name == "nt" else "XDG_STATE_HOME": str(other_account)}
    report = json.loads(run("doctor", queue_dirs[1], "--json", environment=account).stdout)
    saved, = (row for row in report["checks"] if row["name"] == "Saved job")
    assert saved["status"] == "warning" and "original controller" in saved["detail"], saved
    remote = run("resume", "--from-plan", queue_review, "--policy-only", environment=account, code=2)
    assert "original controller" in remote.stderr, remote.stderr
    assert not other_account.exists() and tuple(snapshot(path) for path in [*queue_dirs, queue_authority]) == queue_before
    successor = json.loads(run("plan", "--revalidate", "--from-plan", queue_review, "--harvester", queue_profile_file,
                               *queue_adapter, *queue_options, "--save-plan", queue_successor, "--json").stdout)
    assert not successor["activated"] and tuple(snapshot(path) for path in [*queue_dirs, queue_authority]) == queue_before
    queue_origin = queue_review
    queue_review = queue_successor
    run("pause", "--from-plan", queue_origin, "--policy-only")
    pending = json.loads(run("status", "--from-plan", queue_review, "--json").stdout)
    assert pending["effective_control"] == "paused" and pending["selected_policy_binding"] == "pending"
    assert shlex.split(pending["next_safe_action"])[-3:] == ["fill", "--from-plan", str(queue_review)], pending["next_safe_action"]
    refused = run("resume", "--from-plan", queue_review, "--policy-only", code=2)
    assert pending["next_safe_action"] in refused.stderr, refused.stderr
    queue_execute = ["fill", "--from-plan", queue_review, *queue_options]
    run(*queue_execute, "--harvester", queue_profile_file, *queue_adapter, point="replot-policy-activated", code=86)
    assert {path: digest(path) for path in healthy_hashes} == healthy_hashes and digest(queue_source) == source_hash
    held = json.loads(run("status", "--from-plan", queue_review, "--json").stdout)
    assert held["effective_control"] == "paused" and held["selected_policy_binding"] == "active"
    assert shlex.split(held["next_safe_action"])[-3:] == ["resume", "--from-plan", str(queue_review)], held["next_safe_action"]
    paused = tuple(snapshot(path) for path in [*queue_dirs, queue_authority])
    for action, extra in (("resume", []), ("resume", ["--policy-only"]), ("drain", ["--policy-only"])):
        refused = run(action, "--from-plan", queue_origin, *extra, code=2)
        after = json.loads(run("status", "--from-plan", queue_review, "--json").stdout)
        assert after["effective_control"] == "paused", after["effective_control"]
        assert "--from-plan" in refused.stderr and successor["successor_digest"] in refused.stderr, refused.stderr
        assert tuple(snapshot(path) for path in [*queue_dirs, queue_authority]) == paused
    run("resume", "--from-plan", queue_review, "--policy-only")
    queue_dirs[0].rename(parked)
    # A healthy directory must continue past the pending-output limit while
    # its peer stays absent, including crashes between readiness and the
    # durable completion that releases the queue slot.
    queue_flags()
    for point in ("replot-queue-ready", "replot-independent-receipt-synced", "replot-independent-complete"):
        run(*queue_execute, point=point, code=86)
        assert not queue_dirs[0].exists() and digest(parked / "legacy.plot") == source_hash
        assert {path: digest(path) for path in healthy_hashes} == healthy_hashes
        progress = queue_status()
        assert progress["unconfirmed_outputs"] == progress["awaiting_farming_confirmation"]
        if point == "replot-independent-receipt-synced":
            queued = next(item for item in progress["queued_outputs"] if item["ready"])
            lane_receipt = replot_artifacts(queue_dirs[1], queue_plan["job_id"]) / f"completion-{queued['batch']}"
            check_receipt_fingerprint(lane_receipt, Path(queued["path"]), lane=True)

    # Finish the previously admitted queue without waiting. The next fresh
    # group on the healthy drive must then be paced while the cursor is away.
    def inspect_independent_pace():
        until = time.monotonic() + 30
        while True:
            state = queue_status()
            if state["journal_snapshot_consistent"] and state["coordinator"]["wait_reason"] == "waiting-pace":
                assert not state["replicas"][0]["available"] and not state["queued_outputs"], state
                assert state["destination_completions"][1]["completed_files"] == len(healthy_hashes) + 1, state
                return
            assert time.monotonic() < until, state
            time.sleep(0.2)

    check_waiting_fill(command, directory / "queue pace.log", "Pacing 1/day", *queue_execute,
                       "--pace", "1/day", inspect=inspect_independent_pace)
    with queue_log.open("a", encoding="utf-8") as output:
        process = subprocess.Popen(command(*queue_execute), stdout=output, stderr=output,
                                   creationflags=subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0)
        try:
            completed = await_queue(process, lambda value: value["destination_completions"][1]["completed_files"] == 5)
            assert completed["completed_farmable_replacements"] == 5
            assert completed["unconfirmed_outputs"] <= completed["pending_output_limit"]
            assert not queue_dirs[0].exists() and digest(parked / "legacy.plot") == source_hash
            healthy_hashes = {path: digest(path) for path in queue_dirs[1].glob("*.gplot")}
            assert len(healthy_hashes) == 5
            detail = run("status", queue_review, "--verbose", code=2).stdout
            assert all(path.name in detail for path in healthy_hashes), detail
            queue_flags(farmer_unloaded=True)
            parked.rename(queue_dirs[0])
            bounded = await_queue(process, lambda value: value["unconfirmed_outputs"] == value["pending_output_limit"] and
                                  value["active_published"] and all(item["published"] for item in value["queued_outputs"]))
            assert bounded["outstanding_predelete_bytes"] == 0 and digest(queue_source) == source_hash
            assert bounded["awaiting_farming_confirmation"] == bounded["pending_output_limit"]
            assert bounded["replacement_groups"] >= completed["completed_farmable_replacements"] + bounded["awaiting_farming_confirmation"]
            assert sum(len(list(path.glob("*.gplot"))) for path in queue_dirs) == 8
            run("drain", "--from-plan", queue_review)
            await_queue(process, lambda value: value["effective_control"] == "draining")
            assert {path: digest(path) for path in healthy_hashes} == healthy_hashes
            run("pause", "--from-plan", queue_review)

            def all_paused(value):
                owners = value["coordinator"]["destinations"]
                return (value["effective_control"] == "paused" and len(owners) == len(queue_dirs) and
                        all(owner["lock_held"] and owner["control_acknowledged"] for owner in owners))

            await_queue(process, all_paused)
            if os.name != "nt":
                # Lose both drives while work is paused. The controller must
                # reacquire each original writer and keep the pause in force.
                offline = [parked, directory / "queue right offline"]
                for path, saved in zip(queue_dirs, offline):
                    path.rename(saved)
                await_queue(process, lambda value: value["coordinator"]["wait_reason"] == "waiting-drive")
                for path, saved in zip(queue_dirs, offline):
                    saved.rename(path)
                await_queue(process, all_paused)
                assert digest(queue_source) == source_hash
                assert {path: digest(path) for path in healthy_hashes} == healthy_hashes
            process.send_signal(signal.CTRL_BREAK_EVENT if os.name == "nt" else signal.SIGINT)
            assert process.wait(timeout=30) != 0
        finally:
            if process.poll() is None:
                process.kill()
                process.wait(timeout=30)
    run("resume", "--from-plan", queue_review, "--policy-only")
    queue_flags()
    run(*queue_execute, point="replot-independent-prefix-consolidated", code=86)
    run(*queue_execute)
    assert not queue_source.exists() and all(private_record(path, "grow-farm.plan").exists() for path in queue_dirs)
    assert {path: digest(path) for path in healthy_hashes} == healthy_hashes
    for path in queue_dirs:
        assert len(list(path.glob("*.gplot"))) == 5
        for output in path.glob("*.gplot"):
            run("verify", output, "--full", "--trials", 100)
    print("PASS bounded migration queue, publication crash recovery, missing/returning drives, controls and full proofs", flush=True)
    # Complete the same synthetic envelope through guided stable-ID settings.
    # Its deliberately supplied bounds are fixture declarations, never local
    # OS measurements or inferred proof/queue service costs.
    setup_file = directory / "partial guided profile.json"
    setup_options = [*options, "--max-total-members", resources["native"]["cohorts"][0]["max_members"],
                     "--farming-cores", 1, "--farming-memory-bytes", "256M"]
    cpu_setting = f"resources[{cpu}].capacity={phase_cpu},capacity_known=true,conditional_shared=true"
    inventory_profile_file = directory / "ordinary reader and inventory profile.json"
    ordinary_inventory = json.loads(run("plan", "--inventory", farm, "--harvester", ordinary_reader_file,
                                        "--save-profile", inventory_profile_file, "--json").stdout)
    inventory_profile = json.loads(inventory_profile_file.read_text(encoding="utf-8"))
    assert inventory_profile["farming_profile"]["memory_bytes"] == profile["memory_bytes"]
    assert all(not resource["capacity_known"] for resource in ordinary_inventory["farm_resources"]["resources"])
    # A deliberately unbound third-party reader keeps resource-only setup independent of any installed Chia CLI.
    unbound_reader = ["--farm-adapter", "gigahorse"]
    setup = json.loads(run("plan", farm, "--replot", inventory_file, *setup_options, *unbound_reader, "--harvester", ordinary_reader_file,
                           "--resource-setting", cpu_setting, "--save-profile", setup_file, "--replot-objective", "efficient",
                           "--scratch-write-limit", "1GiB/day", "--json").stdout)
    assert setup["migration_setup"] and setup["feasible"] is None and setup["assessment_required"]
    assert setup["resource_preparation"]["missing"]
    continue_setup = shlex.split(setup["continue_setup_command"])
    for generated in (continue_setup, shlex.split(setup["next_command"])):
        assert generated[generated.index("--replot-objective") + 1] == "efficient"
        assert generated[generated.index("--scratch-write-limit") + 1] == str(1 << 30) + "/day"
    assert continue_setup[continue_setup.index("--harvester") + 1] == str(setup_file)
    assert continue_setup[continue_setup.index("--max-total-members") + 1] == str(resources["native"]["cohorts"][0]["max_members"])
    assert not any(setting.startswith(f"resources[{cpu}].") for setting in setup["resource_preparation"]["resource_settings"])
    assert any(fact["basis"] == "observed" and fact["path"] == "local.available_memory_bytes"
               for fact in setup["resource_preparation"]["facts"])
    saved_setup = setup_file.read_bytes(), setup_file.stat().st_mtime_ns
    reader_inputs = json.loads(setup_file.read_text(encoding="utf-8"))["farming_profile"]
    for field in ("memory_bytes", "harvester_cores", "lookup_workers", "reader", "index_cache_bytes",
                  "chain_seconds_per_member", "index_seconds_per_entry", "assumptions"):
        assert reader_inputs[field] == profile[field]
    guarded_setup = snapshot(farm)
    invalid_setup = directory / "invalid guided profile.json"
    run("plan", farm, "--replot", inventory_file, *setup_options, "--harvester", setup_file,
        "--resource-setting", "resources[invented-capacity].capacity=999,capacity_known=true",
        "--save-profile", invalid_setup, code=2)
    assert not invalid_setup.exists() and snapshot(farm) == guarded_setup

    def setting_fields(target, values):
        return target + "." + ",".join(f"{name}={str(value).lower() if isinstance(value, bool) else value}"
                                       for name, value in values.items())

    settings = [setting_fields("profile", {name: resources[name] for name in ("source", "producer", "captured_at")}),
                setting_fields("gate", resources["gate"])]
    for resource in resources["resources"]:
        settings.append(setting_fields(f"resources[{resource['id']}]", {
            name: resource[name] for name in ("capacity", "capacity_known", "conditional_shared", "telemetry_required")}))
    for workload in resources["workloads"]:
        settings.append(setting_fields(f"workloads[{workload['id']}]", {
            name: value for name, value in workload.items() if name not in ("id", "plot_count", "uses")}))
        for use in workload["uses"]:
            settings.append(setting_fields(f"workloads[{workload['id']}].uses[{use['resource']}]", {
                name: value for name, value in use.items() if name != "resource"}))
    native = resources["native"]
    settings.append(setting_fields("native", {name: value for name, value in native.items() if not isinstance(value, (list, dict))}))
    for name in ("output_resources", "source_resources"):
        settings.append(setting_fields("native", {name: "|".join(native[name])}))
    for name in ("construction", "verification", "supervision"):
        for demand in native[name]:
            settings.append(setting_fields(f"native.{name}[{demand['resource']}]", {
                name: value for name, value in demand.items() if name != "resource"}))
    for cohort in native["cohorts"]:
        for name in ("new_farming", "proof_reserve"):
            for demand in cohort[name]:
                settings.append(setting_fields(f"native.cohorts[{cohort['max_members']}].{name}[{demand['resource']}]", {
                    name: value for name, value in demand.items() if name != "resource"}))
    guided_profile_file = directory / "completed guided profile.json"
    guided = json.loads(run("plan", farm, "--replot", inventory_file, *setup_options, *unbound_reader, "--harvester", setup_file,
                            *(argument for setting in settings for argument in ("--resource-setting", setting)),
                            "--save-profile", guided_profile_file, "--json").stdout)
    assert not guided["resource_preparation"]["resource_settings"]
    assert all(need["group"] == "local-reader" for need in guided["resource_preparation"]["missing"])
    assert (setup_file.read_bytes(), setup_file.stat().st_mtime_ns) == saved_setup and snapshot(farm) == guarded_setup
    assert "farm_adapters" not in json.loads(guided_profile_file.read_text(encoding="utf-8"))
    # This generated policy supplies the ordinary execution/recovery path below;
    # the existing explicit CLI reader selection remains its local authority.
    profile_file = guided_profile_file
    bound_profile_file = directory / "saved local reader selection.json"
    bound = json.loads(run("plan", farm, "--replot", inventory_file, *setup_options, *adapter,
                           "--harvester", guided_profile_file, "--save-profile", bound_profile_file, "--json").stdout)
    bound_profile = json.loads(bound_profile_file.read_text(encoding="utf-8"))
    assert not bound["resource_preparation"]["missing"] and bound_profile["farm_adapters"]["routes"][0]["executable"] == str(executable)
    bound_review_file = directory / "guided local reader review.plan"
    bound_review = json.loads(run("plan", farm, "--replot", inventory_file, *options, "--harvester", bound_profile_file,
                                  "--save-plan", bound_review_file, "--json").stdout)
    assert bound_review["feasible"] and '"farm_adapters"' not in bound_review_file.read_text(encoding="utf-8")
    assert "farm_adapters" not in catalog and snapshot(farm) == guarded_setup
    gpu_setup_options = list(setup_options)
    selected = gpu_setup_options.index("--devices")
    del gpu_setup_options[selected:selected + 2]
    gpu_setup = json.loads(run("plan", farm, "--replot", inventory_file, *gpu_setup_options,
                               "--harvester", ordinary_reader_file, "--backend", "gpu", "--device", 7, "--tier", "compact",
                               "--save-profile", directory / "unqualified gpu setup.json", "--json").stdout)
    for field in ("next_command", "continue_setup_command"):
        next_arguments = shlex.split(gpu_setup[field])
        assert next_arguments[next_arguments.index("--device") + 1] == "7"
        assert next_arguments[next_arguments.index("--tier") + 1] == "compact"
    assert gpu_setup["feasible"] is None and not gpu_setup["farm_resources"]["native"]["max_gpu_bytes"]
    assert snapshot(farm) == guarded_setup, "unqualified GPU setup started work or changed the farm"
    keys = ["-f", FARMER, "--pool-ph", POOL, "-S", SEED]
    external_profile = json.loads(json.dumps(profile))
    external_profile["farm_resources"]["native"].update(engine="external", scratch_resources=disks)
    external_file = directory / "external profile.json"
    external_file.write_text(json.dumps(external_profile), encoding="utf-8")
    external_options = list(options)
    external_options[external_options.index("--construction") + 1] = "external"
    external_options[external_options.index("--destination-temp") + 1] = "on"
    external_scratch = directory / "external migration scratch"
    external_scratch.mkdir()
    external_options += ["--temp-dir", external_scratch]
    guarded = snapshot(farm)
    external_review = directory / "positive-credit external.plan"
    positive_credit = catalog["plots"][0]["identity"]["allocated_bytes"]
    for name, declarations in (("raw", resources), ("wrapped", {"farm_resources": resources})):
        reusable_profile = directory / f"{name} resource declarations.json"
        reusable_profile.write_text(json.dumps(declarations), encoding="utf-8")
        reusable = json.loads(run("plan", farm, "--replot", inventory_file, "--harvester", reusable_profile,
                                  *adapter, *options, "--json").stdout)
        assert reusable["feasible"] and reusable["selected_source_allocated_bytes"] == positive_credit
        run("plan", farm, "--harvester", reusable_profile, *options, code=2)
        assert snapshot(farm) == guarded, "resource-only profile reuse changed the farm"
    malformed_reader = directory / "malformed combined reader profile.json"
    malformed_profile = json.loads(json.dumps(profile))
    malformed_profile["model"] = "wrong"
    malformed_reader.write_text(json.dumps(malformed_profile), encoding="utf-8")
    run("plan", farm, "--replot", inventory_file, "--harvester", malformed_reader, *adapter, *options, code=2)
    assert snapshot(farm) == guarded, "malformed ordinary reader inputs changed the farm"
    scratch_guarded = snapshot(external_scratch)
    accepted = json.loads(run("plan", farm, "--replot", inventory_file, "--harvester", external_file,
                              *adapter, *external_options, "--replot-delete-ahead", positive_credit,
                              "--save-plan", external_review, "--json").stdout)
    assert accepted["feasible"] and accepted["reclaim_before_bytes"] == positive_credit and snapshot(farm) == guarded
    assert accepted["projection"]["largest_group_scratch_grant_bytes"] > 0, accepted["projection"]
    assert snapshot(external_scratch) == scratch_guarded
    replot_config = directory / "fresh replot defaults.toml"
    replot_config.write_text("[plan]\nreplot-delete-ahead=1G\n[fill]\nreclaim-before-bytes=0\n", encoding="utf-8")
    external_assessment = ["plan", "--from-plan", external_review, "--config", replot_config, "--harvester", external_file,
                           *adapter, *external_options, "--json"]
    metadata_directory = farm / ".xchplot2"
    assert not metadata_directory.exists()
    absent_metadata = json.loads(run(*external_assessment).stdout)
    assert absent_metadata["feasible"] and absent_metadata["reclaim_before_bytes"] == positive_credit
    for allowance in ("64KiB", "64KiB/day"):
        limited = ["--scratch-write-limit", allowance]
        refused = json.loads(run(*external_assessment, *limited, code=2).stdout)
        assert not refused["feasible"] and any("--scratch-write-limit" in reason for reason in refused["infeasibility_reasons"]), refused
        blocked = run("fill", external_review, *keys, "--harvester", external_file, *adapter, *external_options, *limited, code=2)
        assert "--scratch-write-limit" in blocked.stderr, blocked.stderr
        assert snapshot(farm) == guarded and snapshot(external_scratch) == scratch_guarded
    blocked = run("fill", external_review, "--config", replot_config, "--harvester", external_file,
                  *adapter, *external_options, code=2)
    assert "exceeding the requested --replot-delete-ahead off" in blocked.stderr
    assert not metadata_directory.exists()
    assert absent_metadata["batches"] == accepted["batches"]
    assert snapshot(farm) == guarded and snapshot(external_scratch) == scratch_guarded
    metadata_directory.mkdir(mode=0o700)
    orphan = metadata_directory / "orphan-bookkeeping-fixture"
    try:
        empty_before = snapshot(farm), snapshot(external_scratch)
        empty_metadata = json.loads(run(*external_assessment).stdout)
        assert empty_metadata["feasible"] and empty_metadata["reclaim_before_bytes"] == positive_credit
        assert empty_metadata["batches"] == accepted["batches"]
        assert (snapshot(farm), snapshot(external_scratch)) == empty_before
        with orphan.open("xb") as stream:
            stream.write(b"preserve owned orphan bookkeeping")
        orphan.chmod(0o600)
        orphaned_before = snapshot(farm), snapshot(external_scratch)
        orphaned_metadata = json.loads(run(*external_assessment, code=2).stdout)
        assert not orphaned_metadata["feasible"]
        assert any("bookkeeping without its saved job" in reason for reason in orphaned_metadata["infeasibility_reasons"])
        assert (snapshot(farm), snapshot(external_scratch)) == orphaned_before, "saved external review changed orphan bookkeeping or scratch"
    finally:
        orphan.unlink(missing_ok=True)
        metadata_directory.rmdir()
    assert snapshot(farm) == guarded and snapshot(external_scratch) == scratch_guarded
    run("fill", external_review, "--harvester", external_file, *adapter, *external_options, *keys,
        "--temp-capacity-bytes", 1, code=2)
    assert snapshot(farm) == guarded and not private_record(farm, "grow-replot.plan").exists(), "joint scratch refusal claimed a source or published a journal"
    temporary_profile = json.loads(json.dumps(profile))
    temporary_profile["farm_resources"]["native"]["scratch_resources"] = disks
    temporary_file = directory / "temporary profile.json"
    temporary_file.write_text(json.dumps(temporary_profile), encoding="utf-8")
    valid_temp, invalid_temp = directory / "temporary directory", directory / "temporary regular file"
    valid_temp.mkdir()
    invalid_temp.write_text("not a directory", encoding="utf-8")
    bad_temp_review = directory / "invalid temporary.plan"
    invalid = json.loads(run("plan", farm, "--replot", inventory_file, "--harvester", temporary_file,
                             *adapter, *options, "--temp-dir", invalid_temp, "--replot-delete-ahead", 1,
                             "--json", code=2).stdout)
    assert any("cannot inspect scratch/destination directory" in reason for reason in invalid["infeasibility_reasons"])
    invalid_saved = json.loads(run("plan", farm, "--replot", inventory_file, "--harvester", temporary_file, *adapter, *options,
                                   "--temp-dir", invalid_temp, "--replot-delete-ahead", 1, "--save-plan", bad_temp_review,
                                   "--json", code=2).stdout)
    assert invalid_saved["infeasibility_reasons"] == invalid["infeasibility_reasons"] and not invalid_saved["saved_plan"]
    assert not bad_temp_review.exists() and snapshot(farm) == guarded
    temporary_review = directory / "valid temporary.plan"
    valid = json.loads(run("plan", farm, "--replot", inventory_file, "--harvester", temporary_file,
                           *adapter, *options, "--temp-dir", str(valid_temp) + "/.", "--replot-delete-ahead", 1,
                           "--save-plan", temporary_review, "--json").stdout)
    assert valid["feasible"] and valid["native_request"]["scratch_resources"] == disks
    assert json.loads(run("plan", temporary_review, "--harvester", temporary_file, *adapter, *options,
                          "--temp-dir", str(valid_temp) + "/", "--json").stdout)["feasible"]
    (valid_temp / "child").mkdir()
    linked_scratch = directory / "linked temporary"
    linked_scratch.symlink_to(valid_temp / "child", target_is_directory=True)
    refused = json.loads(run("plan", temporary_review, "--harvester", temporary_file, *adapter, *options,
                             "--temp-dir", linked_scratch / "..", "--json", code=2).stdout)
    assert any("cannot inspect scratch/destination directory" in reason for reason in refused["infeasibility_reasons"])
    imported = json.loads(run("plan", temporary_review, "--harvester", temporary_file, *adapter, *options,
                              "--temp-dir", invalid_temp, "--json", code=2).stdout)
    assert any("cannot inspect scratch/destination directory" in reason for reason in imported["infeasibility_reasons"])
    run("fill", temporary_review, "--harvester", temporary_file, *adapter, *options, "--temp-dir", invalid_temp, *keys, code=2)
    assert snapshot(farm) == guarded, "invalid temporary root changed the farm before predelete admission"
    temporary_before = snapshot(valid_temp), snapshot(external_scratch), digest(temporary_review)
    unreviewed = json.loads(run("plan", temporary_review, "--harvester", temporary_file, *adapter, *options,
                               "--temp-dir", external_scratch, "--json", code=2 if durable_root else 0).stdout)
    if durable_root:
        assert any("keep the reviewed scratch scope" in reason for reason in unreviewed["infeasibility_reasons"])
        run("fill", temporary_review, "--harvester", temporary_file, *adapter, *options,
            "--temp-dir", external_scratch, *keys, code=2)
    else:
        assert unreviewed["feasible"] and unreviewed["native_request"]["scratch_resources"] == disks
    assert snapshot(farm) == guarded and not private_record(farm, "grow-replot.plan").exists()
    assert (snapshot(valid_temp), snapshot(external_scratch), digest(temporary_review)) == temporary_before
    protected_root = directory / "protected old plots"
    protected_root.mkdir()
    protected_source = protected_root / "protected.plot"
    id_start = len(b"Proof of Space Plot")
    protected_id = hashlib.sha256(bytes.fromhex(POOL + FARMING_PLOT_KEY)).digest()
    protected_source.write_bytes(legacy[:id_start] + protected_id + legacy[id_start + len(plot_id):])
    protected_before = snapshot(protected_root)
    flags(roots=[str(farm), str(protected_root)], legacy_plot_public_keys={str(protected_source): FARMING_PLOT_KEY})
    scoped_inventory_file = directory / "selected and protected.inventory"
    scoped_catalog = json.loads(run("plan", "--inventory", farm, protected_root, *adapter,
                                    "--save-plan", scoped_inventory_file, "--json").stdout)
    scoped_profile = json.loads(json.dumps(profile))
    scoped_counts = {w["id"]: w["plot_count"] for w in scoped_catalog["farm_resources"]["workloads"]}
    for workload in scoped_profile["farm_resources"]["workloads"]:
        workload["plot_count"] = scoped_counts[workload["id"]]
    scoped_profile_file = directory / "selected and protected profile.json"
    scoped_profile_file.write_text(json.dumps(scoped_profile), encoding="utf-8")
    scoped = json.loads(run("plan", farm, "--replot", scoped_inventory_file, "--harvester", scoped_profile_file,
                            *adapter, *options, "--replot-source-root", farm, "--replot-exclude-root", protected_root,
                            "--replot-max-source-files", 1, "--replot-max-source-bytes", positive_credit, "--json").stdout)
    protected_plot = next(p for p in scoped_catalog["plots"] if scoped_catalog["roots"][p["root"]]["path"] == str(protected_root))
    assert scoped["feasible"] and scoped["selected_source_files"] == scoped["protected_inventory_entries"] == 1
    alias_directory = directory / "source selectors"
    alias_directory.mkdir()
    link = alias_directory / "link"
    link.symlink_to(protected_root, target_is_directory=True)
    excluded = link / ".." / protected_root.name
    for option in ("--exclude-destination", "--replot-exclude-root"):
        selected = json.loads(run("plan", farm, "--replot", scoped_inventory_file, "--harvester", scoped_profile_file,
                                  *adapter, *options, option, excluded, "--json").stdout)
        assert selected["selected_source_files"] == 1
        assert selected["protected_allocated_bytes"] == protected_plot["identity"]["allocated_bytes"]
    assert scoped["selected_source_allocated_bytes"] == positive_credit
    assert scoped["protected_allocated_bytes"] == protected_plot["identity"]["allocated_bytes"]
    assert snapshot(protected_root) == protected_before and snapshot(farm) == guarded
    link.unlink()
    alias_directory.rmdir()
    protected_source.unlink()
    protected_root.rmdir()
    flags()
    review_file = directory / "migration.plan"
    before = snapshot(farm)
    selection = ["--replot-source-root", farm, "--replot-max-source-files", 1,
                 "--replot-max-source-bytes", positive_credit]
    for selectors in (["--replot-source-root", directory / "unreviewed root"],
                      ["--replot-exclude-root", farm], ["--replot-max-source-bytes", 1]):
        run("plan", farm, "--replot", inventory_file, "--harvester", profile_file,
            *adapter, *options, *selectors, "--json", code=2)
        assert snapshot(farm) == before, "source selection refusal changed the farm"
    review = json.loads(run("plan", farm, "--replot", inventory_file, "--harvester", profile_file,
                            *adapter, *options, *selection, "--replot-verification", "strict",
                            "--replot-confirmation", "file", "--replot-delete-ahead", "off",
                            "--save-plan", review_file, "--json").stdout)
    assert review["replot_review"] and review["feasible"] and not review["live_readiness_checked"]
    assert review["reclaim_before_bytes"] == 0 and review["farming_value_preserved"] is None
    assert "Delete ahead is off" in run("plan", "--metadata-only", review_file).stdout
    assert "Delete ahead is off" in run("status", review_file).stdout
    assert review["plot_format"] == "pos2-1.0" and review["plot_format_supported"]
    foreign_review = directory / "different plot format.plan"
    body = review_file.read_bytes()[:-65]
    format_prefix = b"ordinary-group-farming-v14 pos2-1.0 "
    assert body.count(format_prefix) == 1
    body = body.replace(format_prefix, b"ordinary-group-farming-v14 example-9 ")
    foreign_review.write_bytes(body + hashlib.sha256(body).hexdigest().encode() + b"\n")
    inspected = json.loads(run("plan", "--metadata-only", foreign_review, "--json").stdout)
    assert inspected["plot_format"] == "example-9" and not inspected["plot_format_supported"]
    assert not inspected["next_command"] and "matching build" in inspected["next_safe_action"]
    blocked = run("fill", "--from-plan", foreign_review, code=2)
    assert "example-9" in blocked.stderr and "pos2-1.0" in blocked.stderr
    assert len(review["sources"]) == len(review["batches"]) == 1 and snapshot(farm) == before
    assert review["inventory_entries"] == len(catalog["plots"]) and review["selected_source_files"] == 1
    assert review["selected_source_allocated_bytes"] == positive_credit
    assert review["protected_inventory_entries"] == review["protected_allocated_bytes"] == 0
    assert review["verification_policy"]["mode"] == "strict" and review["batches"][0]["full_proof_required"]
    legacy_review = directory / "legacy strict migration.plan"
    legacy_rows = farming_plan_rows(review_file.read_bytes()[:-65])
    assert legacy_rows[0] == b"ordinary-group-replot-review-v7\n" and legacy_rows.pop() == b"0\n"
    # Exercise the current reader against an original review that allowed the
    # historical publication name, including its interruption before receipt.
    legacy_rows[0] = b"ordinary-group-replot-review-v3\n"
    historical_body = b"".join(legacy_rows)
    review_file.write_bytes(historical_body + hashlib.sha256(historical_body).hexdigest().encode() + b"\n")
    if durable_root:
        legacy_rows[0] = b"ordinary-group-replot-review-v2\n"
    else:
        assert legacy_rows[-3:-1] == [b"0\n", b"0\n"]
        del legacy_rows[-3:-1]  # v1 has no scratch or owner rows.
        legacy_rows[0] = b"ordinary-group-replot-review-v1\n"
    legacy_body = b"".join(legacy_rows[:-1])
    legacy_review.write_bytes(legacy_body + hashlib.sha256(legacy_body).hexdigest().encode() + b"\n")
    legacy_metadata = json.loads(run("plan", "--from-plan", legacy_review, "--json").stdout)
    assert legacy_metadata["verification_policy"]["mode"] == "strict"
    assert legacy_metadata["batches"][0]["full_proof_required"] and snapshot(farm) == before
    # A later ordinary fill can host workers without changing this saved local review.
    fill_host, fill_pool = directory / "first fill host", directory / "first fill pool"
    fill_host.mkdir()
    run("fill", "--directory-only", fill_host, *options, *keys, "--compute", "auto", "--compute-directory", fill_pool, "--quiet")
    assert (fill_pool / "profile").is_file()
    current = json.loads(run("plan", "--from-plan", legacy_review, "--compute-directory", fill_pool,
                             "--compute", "auto", "--compute-local", "on", "--offer-cpus", 0, "--json").stdout)
    assert current["feasible"] and current["batches"] == legacy_metadata["batches"] and snapshot(farm) == before
    unreserved = json.loads(run("plan", "--from-plan", legacy_review, "--compute-directory", fill_pool,
                                "--compute-broker", "auto", "--json", code=2).stdout)
    assert "selected compute worker has no reviewed physical service reservation" in unreserved["infeasibility_reasons"]
    final = Path(legacy_metadata["batches"][0]["path"])
    assignment, = review["batches"]
    assert assignment["path"] is None and Path(assignment["destination"]) == farm
    assert assignment["ordinal"] == 0 and assignment["new_members"] == 1
    assert Path(legacy_metadata["batches"][0]["destination"]) == final.parent == farm
    assert final.suffix == ".gplot" and review["job_id"] in final.name
    assert SEED not in review_file.read_text(encoding="utf-8")
    # Compatible old records may contain trailing whitespace. A successor must
    # retain the exact original checksummed body, rather than canonicalizing it.
    review_body = review_file.read_bytes()[:-65] + b"\n"
    review_file.write_bytes(review_body + hashlib.sha256(review_body).hexdigest().encode() + b"\n")
    saved_review = review_file.read_bytes(), review_file.stat().st_mtime_ns
    status_options = ["plan", "--status", "--from-plan", review_file]
    unstarted = json.loads(run(*status_options, "--json").stdout)
    assert unstarted["diagnosis"]["status"] == "history-unknown" and unstarted["live_service_health"] == "not-queried"
    unbound = json.loads(run(*status_options, "--live", "--compute", "off", "--json", code=2, environment=available_chia).stdout)
    assert not unbound["services"]["checked"] and "no trusted local reader binding" in unbound["services"]["diagnosis"]["condition"]
    public_live = json.loads(run(*status_options, "--live", "--compute", "off", "--farm-adapter", "chia", *adapter,
                                 "--timeout-ms", 10000, "--json", code=2).stdout)
    assert public_live["diagnosis"]["status"] == "history-unknown" and public_live["services"]["checked"]
    assert not public_live["services"]["complete"] and public_live["services"]["diagnosis"]["status"] == "partial"
    assert next(row for row in public_live["services"]["readers"] if row["role"] == "target")["status"] == "network-observed"
    assert snapshot(farm) == before and (review_file.read_bytes(), review_file.stat().st_mtime_ns) == saved_review
    execute = ["fill", review_file, "--harvester", profile_file, *adapter, *options]
    for controls in (["--replot-verification", "structural"], ["--replot-proof-first-groups", 1]):
        run(*execute, *keys, *controls, code=2)
        run("plan", "--status", "--from-plan", review_file, *controls, "--json", code=2)
        assert snapshot(farm) == before, "execution-time verification override changed the saved review"
    run("plan", farm, "--replot", inventory_file, "--harvester", profile_file, *adapter, *options,
        "--replot-verification", "sampled", "--replot-proof-first-groups", 0, "--replot-proof-every-groups", 0, code=2)
    assert snapshot(farm) == before
    public_only = run("fill", "--from-plan", review_file, *options, *keys, code=2, environment=available_chia)
    assert "permanently delete old plots" in public_only.stderr
    assert "original local reader" in public_only.stderr and "--chia-executable" in public_only.stderr, public_only.stderr
    assert snapshot(farm) == before
    for failure in ("farmer_unavailable", "solver_unavailable", "farmer_disconnected", "solver_stopped", "node_mismatch"):
        flags(**{failure: True})
        wait_for_service(*execute, *keys)
        assert snapshot(farm) == before and not private_record(farm, "grow-replot.plan").exists()
    for failure in ("pool_external", "pool_mismatch"):
        flags(**{failure: True})
        unavailable = run(*execute, *keys, code=2)
        assert snapshot(farm) == before and not private_record(farm, "grow-replot.plan").exists()
        if failure == "pool_external":
            assert "pool" in (unavailable.stdout + unavailable.stderr).lower()
        else:
            assert "Plot NFT" in unavailable.stderr and "chia plotnft show" in unavailable.stderr
    for change, reason in (({"pool_protocol_version": 1}, "v1 Plot NFT"),
                           ({"omit_pool_version": True}, "did not report the Plot NFT version")):
        flags(**change)
        refused = run(*execute, *keys, code=2)
        assert reason in refused.stderr and "chia plotnft inspect" in refused.stderr, refused
        assert snapshot(farm) == before and not private_record(farm, "grow-replot.plan").exists()
    flags()
    for name in ("farmer_version", "solver_version"):
        flags(**{name: "changed-service-version"})
        drift = run(*execute, *keys, code=2)
        assert "service version changed since review" in drift.stdout + drift.stderr and snapshot(farm) == before
    flags()
    staged = run(*execute, *keys, point="replot-journal-all-staged", code=86)
    assert "v2 Plot NFT" in staged.stderr
    # Reproduce an older preparing journal that preceded its local bindings.
    # Reviewing a successor must not create its directory or activate policy.
    assert private_record(farm, "grow-replot.plan.next").is_file()
    preparing_artifacts = replot_artifacts(farm, review["job_id"])
    assert [path.name for path in preparing_artifacts.iterdir()] == ["local-bindings"]
    (preparing_artifacts / "local-bindings").unlink()
    preparing_artifacts.rmdir()
    staged_private = snapshot(farm)
    assert not preparing_artifacts.exists()
    preparing_before = staged_private, snapshot(external_scratch), review_file.read_bytes(), review_file.stat().st_mtime_ns
    preparing_successor = directory / "preparing journal successor.plan"
    prepared_review = json.loads(run("plan", "--revalidate", "--from-plan", review_file, "--harvester", profile_file,
                                    *adapter, *options, "--save-plan", preparing_successor, "--json").stdout)
    assert prepared_review["replot_revalidation"] and not prepared_review["activated"] and preparing_successor.is_file()
    preparing_status = json.loads(run("plan", "--status", "--from-plan", preparing_successor, "--json").stdout)
    assert preparing_status["durable_phase"] == "preparing" and preparing_status["selected_policy_binding"] == "pending"
    assert not preparing_artifacts.exists() and digest(source) == source_hash
    assert (snapshot(farm), snapshot(external_scratch), review_file.read_bytes(), review_file.stat().st_mtime_ns) == preparing_before
    run(*execute, "-f", FARMER, "--pool-pk", FARMER, "-S", SEED, code=2)
    assert snapshot(farm) == staged_private, "different supplied pool route changed a prepared NFT journal"
    flags()
    # Continue through the original review; the saved preparing successor was
    # only inspected and remains unactivated.
    run(*execute, *keys, point="replot-journal-one-published", code=86)
    assert digest(source) == source_hash and not private_record(farm, "grow-farm.plan").exists()
    saved_work = replot_artifacts(farm, review["job_id"]) / "stage-0.building.external"
    saved_work.mkdir(mode=0o700)
    partial_before = snapshot(farm)
    partial_review = run("plan", "--revalidate", "--from-plan", review_file, "--harvester", profile_file,
                         *adapter, *options, "--save-plan", directory / "must-not-review-partial.plan", code=2)
    assert "retained construction lacks its exact stage target" in partial_review.stdout + partial_review.stderr
    assert snapshot(farm) == partial_before and saved_work.is_dir()
    assert digest(source) == source_hash and not (directory / "must-not-review-partial.plan").exists()
    saved_work.rmdir()
    prepared_farm = private_replot_farm(private_record(farm, "grow-replot.plan"))
    prepared_source = snapshot(farm)[source.name]
    for failure in ("farmer_disconnected", "solver_stopped"):
        flags(**{failure: True})
        wait_for_service(*execute)
        # Resuming can publish the staged journal and establish its controller
        # and owner observations while the original farming services recover.
        assert private_replot_farm(private_record(farm, "grow-replot.plan")) == prepared_farm
        assert snapshot(farm)[source.name] == prepared_source and not final.exists()
        assert not list(preparing_artifacts.glob("stage-*.building*")) and not private_record(farm, "grow-farm.plan").exists()
        waiting_status = json.loads(run("status", review_file, "--json").stdout)
        assert waiting_status["durable_phase"] == "preparing" and not waiting_status["completed_retirements"]
        assert waiting_status["active_sources"][0]["durable_state"] == "active"
    flags()
    run("fill", farm, "--resume", "--compute", "off", "--devices", "cpu", code=2)
    guarded = snapshot(farm)
    named = run("plot", "-k", 18, "-n", 1, *keys, "-o", farm, "--group-members", 1,
                "--devices", "cpu", "--compute", "off", "-M", ram, code=2)
    assert "migration-managed directory" in named.stdout + named.stderr
    named = run("plot", "-k", 18, "-n", 1, *keys, "-o", directory / "unmanaged output",
                "--manifest", farm / "intruding-job.tsv", "--group-members", 1,
                "--devices", "cpu", "--compute", "off", "-M", ram, code=2)
    assert "migration-managed directory" in named.stdout + named.stderr
    manifest = directory / "guarded batch.tsv"
    manifest.write_text("18 2 0 0 gplot-v2-grouped " + "12" * 32 + " " +
                        (POOL + FARMER + "9a" * 32) + " " + json.dumps(str(farm), ensure_ascii=False) +
                        ' "ordinary.gplot" 1\n', encoding="utf-8")
    batched = run("batch", manifest, "--devices", "cpu", "--compute", "off", "-M", ram, code=2)
    assert "migration-managed directory" in batched.stdout + batched.stderr
    for fmt in ("gplot-v2", "raw-v2"):
        ordinary_job = directory / f"guarded {fmt}.tsv"
        ordinary_job.write_text(manifest.read_text(encoding="utf-8").replace("gplot-v2-grouped", fmt).replace('.gplot" 1', '.gplot"'),
                                encoding="utf-8")
        batched = run("batch", ordinary_job, "--resume", "--devices", "cpu", "--compute", "off", code=2)
        assert "migration-managed directory" in batched.stderr
        guarded_job = ordinary_job.read_text(encoding="utf-8").replace(json.dumps(str(farm), ensure_ascii=False),
                                                                     json.dumps(str(directory), ensure_ascii=False))
        # A historical spelling outside the managed directory is available to an ordinary batch.
        ordinary_hash = None
        for suffix in (".gplot", ".plot2"):
            orphan = (directory / final.name).with_suffix(suffix)
            assert not orphan.exists()
            ordinary_job.write_text(guarded_job.replace("ordinary.gplot", orphan.name), encoding="utf-8")
            run("batch", ordinary_job, "--devices", "cpu", "--compute", "off")
            produced = digest(orphan)
            assert orphan.stat().st_size > 0 and (ordinary_hash is None or produced == ordinary_hash)
            ordinary_hash = produced
            orphan.unlink()
    rollover_reference = reference.with_name("xchplot2_grow") if reference else None
    if rollover_reference and rollover_reference.is_file():
        rolled = subprocess.run([str(rollover_reference), str(farm), "--resume", "-k", "18", *keys,
                                 "--group-members", "1", "--max-host-ram", str(ram)], capture_output=True,
                                text=True, encoding="utf-8", timeout=5)
        (directory / "guarded-rollover.log").write_text(rolled.stdout + rolled.stderr, encoding="utf-8")
        assert rolled.returncode == 1 and "migration-managed directory" in rolled.stdout + rolled.stderr
    assert snapshot(farm) == guarded, "another group entrypoint changed the active migration"
    run(*execute, point="replot-replacement-verified", code=86)
    assert digest(source) == source_hash and not final.exists()
    destination_bindings, = farm.glob(".xchplot2/replot-*/local-bindings")
    assert destination_bindings.stat().st_mode & 0o777 == 0o600
    assert not list(farm.glob(".xchplot2-stage-*")) and not list(farm.glob(".xchplot2-replot-*"))
    before_status = snapshot(farm)
    flags(farmer_unavailable=True, solver_unavailable=True)
    status = json.loads(run("fill", "--status", "--from-plan", review_file, "--json").stdout)
    assert status["durable_phase"] == "replacing" and status["active_verified_stage"]
    assert status["active_full_proof_validated"] and status["active_replacement"]["full_proof_validated"]
    assert status["live_service_health"] == "not-queried" and status["blocking_reason"] is None
    assert snapshot(farm) == before_status
    authority = Path(status["controller_authority"]["directory"])
    local_bindings = private_record(authority, "local-bindings")
    assert status["controller_authority"]["available"] and local_bindings.stat().st_mode & 0o777 == 0o600

    def migration_snapshot():
        return snapshot(farm), snapshot(authority)

    before_status = migration_snapshot()
    live_status_options = [*status_options, "--live", "--compute", "off", "--timeout-ms", 10000]
    for failure, role in (("farmer_unavailable", "farmer"), ("solver_unavailable", "solver"), ("solver_stopped", "solver")):
        flags(**{failure: True})
        unavailable = json.loads(run(*live_status_options, "--json", code=2).stdout)
        assert unavailable["read_only"] and not unavailable["inspection_complete"] and unavailable["diagnosis"]["blocking"]
        assert role in unavailable["blocking_reason"] and unavailable["services"]["diagnosis"]["status"] == "unavailable"
        assert "--max-host-ram" not in unavailable["services"]["diagnosis"]["next_safe_action"]
        assert unavailable["compute"]["diagnosis"]["status"] == "disabled" and migration_snapshot() == before_status
    flags()
    live_status = json.loads(run(*live_status_options, "--json", environment=other_chia).stdout)
    assert any("v2 Plot NFT" in row["reason"] for row in live_status["services"]["readers"] if row["role"] == "target")
    assert live_status["inspection_complete"] and live_status["live_service_health"] == "prerequisites-observed"
    assert live_status["diagnosis"]["status"] == "live-prerequisites-observed" and live_status["blocking_reason"] is None
    assert "farming confirmation policy" in live_status["services"]["diagnosis"]["unknowns"]
    for pool_flags, version_message in (({"pool_protocol_version": 1}, "v1 Plot NFT"),
                                        ({"omit_pool_version": True}, "did not report the Plot NFT version")):
        flags(**pool_flags)
        pool_status = json.loads(run(*live_status_options, "--json", environment=other_chia, code=2).stdout)
        target_entry = next(row for row in pool_status["services"]["readers"] if row["role"] == "target")
        assert target_entry["status"] == "unavailable" and version_message in target_entry["reason"]
        assert pool_status["diagnosis"]["blocking"] and "chia plotnft inspect" in target_entry["reason"]
    flags()
    check_replot_status_publication(run, command, flags, review_file, private_record(farm, "grow-replot.plan"), status["journal_digest"])
    assert migration_snapshot() == before_status, "observing a busy migration changed saved progress or native objects"
    human_status = run(*live_status_options).stdout
    assert live_status["diagnosis"]["condition"] in human_status and live_status["diagnosis"]["next_safe_action"] in human_status
    limited = json.loads(run(*live_status_options, "-M", "192M", "--json", code=2).stdout)
    assert not limited["inspection_complete"] and "memory grant is too small" in limited["services"]["diagnosis"]["condition"]
    assert "--max-host-ram" in limited["services"]["diagnosis"]["next_safe_action"] and migration_snapshot() == before_status
    flags(rpc_delay_seconds=5)
    began = time.monotonic()
    timed_out = json.loads(run(*status_options, "--live", "--compute", "off", "--timeout-ms", 100, "--json", code=2).stdout)
    assert time.monotonic() - began < 2 and not timed_out["inspection_complete"]
    assert "budget" in timed_out["services"]["diagnosis"]["condition"] and migration_snapshot() == before_status
    assert "--timeout-ms 180000" in timed_out["services"]["diagnosis"]["next_safe_action"]
    flags(farmer_unavailable=True, solver_unavailable=True)
    verified_authority = saved_replacement_authority(private_record(authority, "grow-replot.plan"), "verified_stage")
    assert status["active_replacement"]["current_native_observation"] == f"matching-verified-stage-native-{verified_authority}"
    assert migration_snapshot() == before_status, "status changed saved progress or native objects"
    samples = watch_status(command, directory / "migration-status-watch.log", "--from-plan", review_file)
    check_web_status(command, directory / "migration-status-web.log", "--from-plan", review_file)
    assert all(sample["replot_status"] and sample["durable_phase"] == "replacing" and sample["active_verified_stage"] and
               sample["live_service_health"] == "not-queried" for sample in samples)
    assert migration_snapshot() == before_status, "migration status watch changed saved progress or native objects"
    flags()
    run("fill", "--from-plan", review_file, "--chia-executable", directory / "missing-reader", *options, code=2)
    assert migration_snapshot() == before_status, "explicit local override was ignored or changed progress on refusal"
    saved_local = local_bindings.read_bytes()
    local_bindings.chmod(0o644)
    private_before = migration_snapshot()
    private_refusal = run("fill", "--from-plan", review_file, *options, code=2)
    assert "owner-only permissions" in private_refusal.stdout + private_refusal.stderr and migration_snapshot() == private_before
    local_bindings.chmod(0o600)
    local_rows = saved_local[:-65].decode().splitlines(keepends=True)
    local_identity = shlex.split(local_rows[1])
    local_identity[2] = "foreign-host-fixture"
    local_rows[1] = " ".join(json.dumps(value) for value in local_identity) + "\n"
    foreign_body = "".join(local_rows).encode()
    local_bindings.write_bytes(foreign_body + hashlib.sha256(foreign_body).hexdigest().encode() + b"\n")
    foreign_before = migration_snapshot()
    foreign_refusal = run("fill", "--from-plan", review_file, *options, code=2)
    assert "another host or user" in foreign_refusal.stdout + foreign_refusal.stderr and migration_snapshot() == foreign_before
    replacement = directory / "explicit foreign-default replacement.plan"
    revised = run("plan", "--revalidate", "--from-plan", review_file, "--harvester", profile_file,
                  "--farm-adapter", "chia", *adapter, *options, "--save-plan", replacement,
                  "--max-vram", "0", "--vram-margin", "128M")
    activate = shlex.split(revised.stdout.splitlines()[-1])
    assert activate[:4] == [str(binary), "fill", "--from-plan", str(replacement)]
    assert activate[activate.index("--max-vram") + 1] == "0" and activate[activate.index("--vram-margin") + 1] == "128M"
    assert migration_snapshot() == foreign_before, "explicit local binding review trusted or changed foreign defaults"
    local_bindings.write_bytes(saved_local)
    before_status = migration_snapshot()
    stale_successor = directory / "stale successor.plan"
    stale = json.loads(run("plan", "--revalidate", "--from-plan", review_file, "--harvester", profile_file,
                           *adapter, *options, "--save-plan", stale_successor, "--json").stdout)
    assert not stale["activated"] and migration_snapshot() == before_status
    assert SEED not in stale_successor.read_text(encoding="utf-8")
    successor_metadata = json.loads(run("plan", "--from-plan", stale_successor, "--json").stdout)
    assert successor_metadata["saved_successor"] and successor_metadata["metadata_only"] and successor_metadata["feasible"] is None
    assert successor_metadata["selected_policy_digest"] == stale["successor_digest"]
    assert successor_metadata["reviewed_journal_digest"] == stale["reviewed_journal_digest"] and migration_snapshot() == before_status
    flags(legacy_plot_public_keys={str(source): FARMING_PLOT_KEY})
    imported_mismatch = run("fill", "--from-plan", stale_successor, "--harvester", profile_file, *adapter, *options, code=2)
    assert "original public key" in imported_mismatch.stdout + imported_mismatch.stderr
    assert migration_snapshot() == before_status, "unverified imported source metadata activated a policy or changed saved local defaults"
    flags()
    # Saved private defaults restore the accepted local profile and reader;
    # no keys, --harvester or installed-reader flags are repeated.
    execute = ["fill", "--from-plan", review_file, *options]
    staged, = farm.glob(".xchplot2/replot-*/stage-*.building")
    guarded = migration_snapshot()
    direct = run("grow", staged, "--max-members", 2, "--devices", "cpu", "--compute", "off", "-M", ram, code=2)
    assert "migration-managed directory" in direct.stdout + direct.stderr
    assert migration_snapshot() == guarded, "direct growth changed an active migration's sealed stage"
    staged_group, staged_k, staged_strength, _, staged_meta, staged_memo = header(staged)
    for index, reserved in enumerate((farm / ".xchplot2", staged.parent)):
        assert reserved.is_dir()
        raw_manifest = directory / f"reserved raw batch-{index}.tsv"
        raw_manifest.write_text(f"{staged_k} {staged_strength} 0 {staged_meta} raw-v2 {staged_group} {staged_memo} " +
                                json.dumps(str(reserved), ensure_ascii=False) + ' "ordinary.plot2"\n', encoding="utf-8")
        for operation in (
                ("plan", reserved, *options),
                ("fill", reserved, *keys, *options),
                ("status", reserved),
                ("pause", reserved, "--policy-only"),
                ("plot", "-k", 18, "-n", 1, *keys, "-o", reserved,
                 "--devices", "cpu", "--compute", "off", "-M", ram),
                ("batch", raw_manifest, "--devices", "cpu", "--compute", "off", "-M", ram)):
            refused = run(*operation, code=2)
            diagnostic = refused.stdout + refused.stderr
            assert "reserved .xchplot2" in diagnostic, (operation[0], reserved, diagnostic)
            assert migration_snapshot() == guarded, "a reserved directory selection changed migration bookkeeping"
    run(*execute, point="replot-replacement-published", code=86)
    check_external_review_entry(run, directory, farm, review_file)
    replacement_hash = digest(final)
    if sync_probe:
        for parent, operation in ((staged.parent, "migration staging directory"), (farm, "migration publication directory")):
            failed = run(*execute, code=2, sync_fault=(parent, final))
            assert "observed plot directory sync" in failed.stderr and operation in failed.stderr, failed
            assert digest(source) == source_hash and digest(final) == replacement_hash
    before_status = migration_snapshot()
    renamed_status = json.loads(run("plan", "--status", "--from-plan", review_file, "--json").stdout)
    assert renamed_status["journal_digest"] == stale["reviewed_journal_digest"] and not renamed_status["active_published"]
    assert renamed_status["active_replacement"]["current_native_observation"] == "verified-object-renamed-publication-pending"
    assert migration_snapshot() == before_status, "renamed replacement status changed saved progress or native objects"
    # Native publication precedes the durable published stamp. Preserve that
    # supported rename recovery, then advance the journal before testing stale
    # successor refusal; readiness has not yet been acknowledged.
    # A pre-receipt rename from an older executable is still authorized by
    # the verified stage. Refuse conflicting names, then recover the same inode.
    legacy_final = final.with_suffix(".plot2")
    final.rename(legacy_final)
    old_inode = legacy_final.stat().st_ino
    final.write_bytes(b"occupied")
    before_conflict = migration_snapshot()
    observation = json.loads(run("plan", "--status", "--from-plan", review_file, "--json", code=2).stdout)
    assert not observation["inspection_complete"] and "both migration publication names" in observation["active_replacement"]["issue"]
    assert migration_snapshot() == before_conflict
    conflict = run(*execute, code=2)
    assert "both migration publication names" in conflict.stderr
    assert final.read_bytes() == b"occupied" and digest(legacy_final) == replacement_hash and digest(source) == source_hash
    final.unlink()
    flags(historical_discovery=True)
    run(*execute, point="replot-journal-one-published", code=86)
    flags()
    assert not legacy_final.exists() and final.stat().st_ino == old_inode
    before_status = migration_snapshot()
    published_status = json.loads(run("plan", "--status", "--from-plan", review_file, "--json").stdout)
    assert published_status["active_published"] and not published_status["active_ready_history"]
    # The controller committed before the destination replica at this crash
    # boundary; status must use that newer authority for its native evidence.
    assert published_status["replica_publication_pending"]
    published_authority = saved_replacement_authority(private_record(authority, "grow-replot.plan"), "published")
    assert published_status["active_replacement"]["current_native_observation"] == f"matching-published-native-{published_authority}"
    assert published_status["journal_digest"] != stale["reviewed_journal_digest"] and digest(final) == replacement_hash
    assert migration_snapshot() == before_status, "published replacement status changed saved progress or native objects"
    if sync_probe:
        failed = run(*execute, code=2, sync_fault=(farm, final))
        assert "observed plot directory sync" in failed.stderr and "migration publication directory" in failed.stderr, failed
        assert digest(source) == source_hash and digest(final) == replacement_hash
    guarded = migration_snapshot()
    stale_attempt = run("fill", "--from-plan", stale_successor, *options, code=2)
    assert "advanced after this successor was reviewed" in stale_attempt.stdout + stale_attempt.stderr
    assert migration_snapshot() == guarded, "stale unactivated successor changed progress"
    stale_status = json.loads(run("plan", "--status", "--from-plan", stale_successor, "--json").stdout)
    assert stale_status["selected_policy_binding"] == "stale-boundary"
    refused = run("resume", "--from-plan", stale_successor, "--policy-only", code=2)
    assert "--revalidate" in refused.stderr and migration_snapshot() == guarded, refused.stderr
    assert stale_status["reviewed_journal_digest"] == stale["reviewed_journal_digest"] != stale_status["journal_digest"]
    assert migration_snapshot() == guarded, "stale successor status changed progress"
    immutable = run("grow", final, "--max-members", 2, "--devices", "cpu", "--compute", "off", "-M", ram, code=2)
    assert "published migration groups are immutable" in immutable.stdout + immutable.stderr
    assert migration_snapshot() == guarded, "direct growth changed an immutable migration publication"

    # A real sealed replacement must remain intact during both retryable
    # outages and permanent mismatches. Saved reviews cannot bypass live checks.
    for failure in ("unloaded", "wrong_key", "conflicting_group_id", "inactive", "stale", "farmer_disconnected", "farmer_unloaded",
                    "farmer_syncing", "farmer_mismatch", "solver_stopped", "solver_disconnected", "pool_external"):
        flags(**{failure: True})
        if failure in ("wrong_key", "conflicting_group_id", "inactive", "pool_external"):
            run(*execute, code=2)
        else:
            wait_for_service(*execute)
        assert digest(source) == source_hash and digest(final) == replacement_hash
        assert not private_record(farm, "grow-farm.plan").exists()
    flags(packed_plots=True)
    run(*execute, point="replot-replacement-ready", code=86)
    offline = farm.with_name("historical publication offline")
    farm.rename(offline)
    try:
        fenced = run(*execute, code=2)
        assert "reconnect the historical migration destination" in fenced.stderr
        assert digest(offline / source.name) == source_hash and digest(offline / final.name) == replacement_hash
    finally:
        offline.rename(farm)
    run(*execute, point="replot-retirement-intent", code=86)
    assert digest(source) == source_hash
    flags(farmer_disconnected=True)
    wait_for_service(*execute)
    assert source.exists() and digest(source) == source_hash and digest(final) == replacement_hash
    flags(inactive=True)
    run(*execute, code=2)
    assert source.exists() and digest(source) == source_hash, "resumed intent hid the source without fresh readiness"
    flags()
    run(*execute, point="replot-source-renamed", code=86)
    assert not source.exists()
    if sync_probe:
        claim, = farm.glob(".xchplot2-retire-*/source-*")
        failed = run(*execute, code=2, sync_fault=(claim.parent, claim))
        assert "sync retirement claim" in failed.stderr and digest(claim) == source_hash, failed
    run(*execute, point="replot-retirement-claimed", code=86)
    claimed_status = json.loads(run("plan", "--status", "--from-plan", review_file, "--json").stdout)
    assert claimed_status["active_sources"][0]["current_native_observation"] == "exact-claimed-object-present"
    updated_profile = json.loads(profile_file.read_text(encoding="utf-8"))
    for resource in updated_profile["farm_resources"]["resources"]:
        if resource["kind"] == "host_memory":
            resource["capacity"] += ram
    updated_file = directory / "updated local farm.json"
    updated_file.write_text(json.dumps(updated_profile), encoding="utf-8")
    (reader / "config" / "config.yaml").write_text("self_hostname: localhost\nharvester:\n  num_threads: 2\n", encoding="utf-8")
    guarded = migration_snapshot()
    run(*execute, code=2)
    assert migration_snapshot() == guarded, "unreviewed reader drift changed a claimed source"
    successor_file = directory / "active successor.plan"
    successor = json.loads(run("plan", "--revalidate", "--from-plan", review_file, "--harvester", updated_file,
                               *adapter, *options, "--farm-adapter-timeout-ms", 120000, "--save-plan", successor_file, "--json").stdout)
    assert not successor["activated"] and migration_snapshot() == guarded and SEED not in successor_file.read_text(encoding="utf-8")
    execute = ["fill", "--from-plan", successor_file, "--harvester", updated_file, *adapter, *options]
    run(*execute, point="replot-policy-durable", code=86)
    activated = migration_snapshot()
    guidance = run("plan", farm, code=2)
    assert "saved successor matching active policy " + successor["successor_digest"] in guidance.stderr
    assert "To resume that reviewed job" not in guidance.stderr and migration_snapshot() == activated
    run("fill", "--from-plan", review_file, *options, code=2)
    assert migration_snapshot() == activated, "original review dropped an active successor policy"
    active_status = json.loads(run("plan", "--status", "--from-plan", successor_file, "--json").stdout)
    assert active_status["active_policy_digest"] == successor["successor_digest"]
    assert active_status["origin_review_digest"] == successor["origin_review_digest"]
    assert active_status["selected_policy_binding"] == "active"
    origin_status = json.loads(run("plan", "--status", "--from-plan", review_file, "--json").stdout)
    assert origin_status["selected_policy_binding"] == "origin-with-active-successor"
    # The real activation-before-defaults crash retains the old local file.
    # A single route can bind the successor's embedded policy without reusing
    # that stale profile; then an explicit accepted profile is saved again.
    run("fill", "--from-plan", successor_file, *options, "--farm-adapter-timeout-ms", 120000, point="replot-before-unlink", code=86)
    run(*execute, point="replot-before-unlink", code=86)
    execute = ["fill", "--from-plan", successor_file, *options]
    run(*execute, point="replot-before-unlink", code=86)
    claims = list(farm.glob(".xchplot2-retire-*/**/*"))
    assert any(p.is_file() and digest(p) == source_hash for p in claims), "claim disappeared before unlink"
    flags(solver_stopped=True)
    wait_for_service(*execute)
    assert any(p.is_file() and digest(p) == source_hash for p in claims), "stopped solver removed a claimed source"
    flags(inactive=True)
    run(*execute, code=2)
    assert any(p.is_file() and digest(p) == source_hash for p in claims), "network refusal removed the claimed source"
    flags()
    if sync_probe:
        reviewed_status = ("plan", "--status", "--from-plan", successor_file, "--json")
        before = json.loads(run(*reviewed_status).stdout)
        removal = claim.parent / ".xchplot2-work"
        for _ in range(2):
            failed = run(*execute, code=2, sync_fault=(removal, removal / ("apply-" + claim.name)), sync_absent=True)
            assert "sync retired source directory" in failed.stderr and not source.exists() and not claim.exists(), failed
            status = json.loads(run(*reviewed_status).stdout)
            assert status["journal_digest"] == before["journal_digest"] and status["completed_retirements"] == 0
            assert digest(final) == replacement_hash
        parked = directory / "original private retirement directory"
        claim.parent.rename(parked)
        try:
            claim.parent.mkdir(mode=0o700)
            failed = run(*execute, code=2)
            assert "private claim directory changed" in failed.stderr, failed
            status = json.loads(run(*reviewed_status, code=2).stdout)
            assert status["journal_digest"] == before["journal_digest"] and status["completed_retirements"] == 0
            assert digest(final) == replacement_hash
        finally:
            claim.parent.rmdir()
            parked.rename(claim.parent)
    else:
        run(*execute, point="replot-source-unlinked", code=86)
    for point in ("replot-removal-cleaned", "replot-receipt-synced", "replot-handoff-all-staged",
                  "replot-handoff-one-published", "replot-handoff-complete"):
        run(*execute, point=point, code=86)
        assert digest(final) == replacement_hash
        if point == "replot-receipt-synced":
            # Destination completion precedes the sequential receipt. The
            # active source must remain inspectable without being counted twice.
            report = json.loads(run("status", successor_file, "--json").stdout)
            assert report["completed_retirements"] == report["completed_farmable_replacements"] == 1
            assert report["confirmed_pending_retirement"] == 0 and report["active_sources"]
            summary = run("status", successor_file).stdout
            assert "Old plots retired: 1 of 1." in summary and "0 finishing retirement" in summary
        if point in ("replot-handoff-all-staged", "replot-handoff-one-published"):
            before = migration_snapshot()
            for name in ("plan", "status", "fill"):
                hint = run(name, farm, code=2).stderr
                assert "saved successor matching active policy " + successor["successor_digest"] in hint, hint
                assert "status" in hint and "--from-plan" in hint and "To resume that reviewed job" not in hint
            assert migration_snapshot() == before
        if point == "replot-handoff-complete":
            handed = json.loads(run("status", farm, "--json").stdout)
            assert handed["diagnosis"]["status"] == "complete", handed["diagnosis"]
            assert not handed["destinations"][0]["owner"]["lock_held"]
            assert handed["destinations"][0]["reason"] == "fixed-assignment"
    run(*execute)
    assert not source.exists() and private_record(farm, "grow-farm.plan").is_file() and private_record(farm, "grow-replot.plan").is_file()
    assert (review_file.read_bytes(), review_file.stat().st_mtime_ns) == saved_review
    for name in ("grow-farm.plan", "grow-replot.plan"):
        assert private_record(farm, name).stat().st_mode & 0o777 == 0o600
    proof = run("verify", final, "--full", "--trials", 100)
    found = re.search(r"(\d+) full proofs validated", (proof.stdout + proof.stderr).lower())
    assert found and int(found[1]) > 0
    group, k, strength, count, meta, memo = header(final)
    assert count == 1
    run("fill", farm, "--resume", "--devices", "cpu", "--compute", "off", "-M", ram, "--quiet")
    assert digest(final) == replacement_hash and list(farm.glob("*.gplot")) == [final]
    # Old receipts bind the original native stamp. A basename cannot recover
    # a changed stamp without the whole-file fingerprint saved by newer reviews.
    handoff_status = ["status", "--manifest", private_record(farm, "grow-farm.plan"), "--inspect"]
    handoff = json.loads(run(*handoff_status, "--json").stdout)
    assert handoff["inspection_complete"] and handoff["diagnosis"]["status"] == "complete"
    assert handoff["destinations"][0]["reason"] == "fixed-assignment"
    completed = json.loads(run("status", review_file, "--json").stdout)["completed_outputs"][0]
    saved_stamp = completed["saved_replacement_stamp"]
    first = hashlib.sha256(bytes.fromhex(group) + bytes((0, 0, meta))).hexdigest()
    foreign = farm / f"grow-group-{0:020d}-p{first}.gplot"
    held = directory / "held migration replacement"
    final.rename(held)
    try:
        for path in (None, foreign, final):
            if path == foreign:
                held.rename(path)
            elif path == final:
                foreign.rename(path)
            surviving = snapshot(farm)
            reason = "migration replacement missing"
            if path:
                entries = json.loads(run("plan", "--inventory", farm, "--json").stdout)["plots"]
                native, = [entry["identity"] for entry in entries if entry["relative_path"] == path.name]
                assert all(native[key] == value for key, value in saved_stamp.items() if key not in ("ctime", "ctime_ns"))
                reason = "older migration has no content fingerprint" if any(native[key] != saved_stamp[key] for key in ("ctime", "ctime_ns")) else ""
            check = json.loads(run(*handoff_status, "--json", code=2 if reason else 0).stdout)
            assert check["inspection_complete"] == (not reason)
            if reason:
                lane, = check["destinations"]
                assert reason in lane["reason"] and (str(path) in lane["reason"] if path else Path(lane["inspection_path"]) == farm)
                if path:
                    assert "filesystem checkpoint" in lane["reason"] and "different destination" in lane["reason"]
                assert reason in run(*handoff_status, code=2).stdout
                for action in ("plan", "fill"):
                    refused = run(action, farm, "--devices", "cpu", "--compute", "off", "-M", ram, "--quiet", code=2)
                    assert reason in refused.stderr, refused
            assert snapshot(farm) == surviving and digest(path or held) == replacement_hash
            assert not source.exists()
    finally:
        if not final.exists():
            (foreign if foreign.exists() else held).rename(final)
    if reference:
        fragments = directory / "reference fragments"
        fragments.mkdir()
        raw = fragments / "0.plot2"
        run("test", k, group, strength, 0, meta, "--raw", "-m", memo, "-o", fragments, "-N", raw.name)
        inputs = fragments / "group.inputs"
        inputs.write_text(f"{k} {strength} {meta} {group} {memo}\n" + json.dumps(str(raw), ensure_ascii=False) + "\n", encoding="utf-8")
        canonical = fragments / "canonical.gplot"
        comparison = subprocess.run([str(reference), "assemble-only", str(inputs), str(canonical), "512"],
                                    capture_output=True, text=True, encoding="utf-8", timeout=180)
        assert comparison.returncode == 0, (comparison.stdout, comparison.stderr)
        assert digest(canonical) == replacement_hash
    print("PASS reviewed migration, fresh readiness refusals, crash recovery, immutable handoff and full proofs", flush=True)

    # Review another policy after an immutable completed prefix. Both policy
    # and ordinary progress revisions must recover across destination replicas.
    chain_old = directory / "successor chain old"
    chain_destinations = [directory / "successor chain left", directory / "successor chain right"]
    for path in [chain_old, *chain_destinations]:
        path.mkdir()
    chain_sources = [chain_old / "first.plot", chain_old / "second.plot"]
    chain_sources[0].write_bytes(legacy)
    chain_sources[1].write_bytes(legacy[:id_start] + protected_id + legacy[id_start + len(plot_id):])
    chain_reader = directory / "successor chain reader"
    (chain_reader / "config").mkdir(parents=True)
    chain_config = chain_reader / "config" / "config.yaml"

    def chain_threads(threads):
        chain_config.write_text(f"self_hostname: localhost\nharvester:\n  num_threads: {threads}\n", encoding="utf-8")

    chain_threads(1)
    (chain_reader / "fixture.json").write_text(json.dumps({
        "roots": list(map(str, [chain_old, *chain_destinations])),
        "legacy_plot_public_keys": {str(chain_sources[1]): FARMING_PLOT_KEY}}), encoding="utf-8")
    # Delay the first publication's confirmation once. Later, on request,
    # let registry scope validation succeed and fail only the unload query.
    chain_executable = directory / "successor chain chia"
    chain_outputs = " ".join(shlex.quote(str(path)) + "/*.gplot" for path in chain_destinations)
    chain_executable.write_text(
        '#!/bin/sh\n'
        'if [ "$4/$5" = farmer/get_harvesters ] && [ ! -f "$2/delayed" ]; then\n'
        f'    for output in {chain_outputs}; do\n'
        '        if [ -f "$output" ]; then : > "$2/delayed"; exit 1; fi\n'
        '    done\n'
        'fi\n'
        'if [ "$4/$5" = harvester/get_plots ] && [ -f "$2/check-unload" ] && [ ! -f "$2/outage" ]; then\n'
        '    if [ -f "$2/scope-checked" ]; then : > "$2/outage"; exit 1; fi\n'
        '    : > "$2/scope-checked"\n'
        'fi\n'
        'exec ' + shlex.quote(str(executable)) + ' "$@"\n', encoding="utf-8")
    chain_executable.chmod(0o700)
    chain_adapter = ["--chia-root", chain_reader, "--chia-executable", chain_executable]
    chain_inventory = directory / "successor chain inventory.plan"
    chain_catalog = json.loads(run("plan", "--inventory", chain_old, *chain_adapter,
                                   "--save-plan", chain_inventory, "--json").stdout)
    chain_profile = json.loads(json.dumps(profile))
    for workload in chain_profile["farm_resources"]["workloads"]:
        workload["plot_count"] = len(chain_catalog["plots"])
        for use in workload["uses"]:
            if use["resource"] == cpu:
                use.update(quality_us=1000000, proof_us=1000000)
    # Both builds fit while at most one member is farmed. Once both are
    # visible, supervision fits the deadline and another build would miss it.
    # Only the second batch requires a proof under the saved policy. Its
    # future-filter deadline requires the first batch's sources to unload.
    chain_native = chain_profile["farm_resources"]["native"]
    chain_native["cohorts"] = [{"max_members": count, "new_farming": demands(mib), "proof_reserve": demands(mib)}
                               for count in (1, 2)]
    for phase, work in ((chain_native["construction"], 55000000), (chain_native["verification"], 57000000),
                        (chain_native["cohorts"][-1]["new_farming"], 10000000)):
        for demand in phase:
            if demand["resource"] == cpu:
                demand["work_us"] = work
    chain_profile_file = directory / "successor chain profile.json"
    chain_profile_file.write_text(json.dumps(chain_profile), encoding="utf-8")
    chain_options = list(options)
    chain_review_file = directory / "successor chain origin.plan"
    chain_before = tuple(snapshot(path) for path in [chain_old, *chain_destinations])
    sampled = json.loads(run("plan", *chain_destinations, "--replot", chain_inventory, "--harvester", chain_profile_file,
                             *chain_adapter, *chain_options, "--replot-verification", "sampled", "--json").stdout)
    assert sampled["verification_policy"]["first_groups"] == 1 and sampled["verification_policy"]["every_groups"] == 0
    assert [batch["full_proof_required"] for batch in sampled["batches"]] == [True, False]
    chain_review = json.loads(run("plan", *chain_destinations, "--replot", chain_inventory, "--harvester", chain_profile_file,
                                  *chain_adapter, *chain_options, "--replot-verification", "sampled",
                                  "--replot-proof-first-groups", 0, "--replot-proof-every-groups", 2,
                                  "--save-plan", chain_review_file, "--json").stdout)
    assert [batch["full_proof_required"] for batch in chain_review["batches"]] == [False, True]
    assert tuple(snapshot(path) for path in [chain_old, *chain_destinations]) == chain_before
    assert [batch["source_count"] for batch in chain_review["batches"]] == [2, 0]
    assert {Path(batch["destination"]) for batch in chain_review["batches"]} == set(chain_destinations)
    assert all(batch["path"] is None and batch["ordinal"] == 0 and batch["new_members"] > 0
               for batch in chain_review["batches"])
    replicas = [private_record(Path(item["directory"]), "grow-replot.plan") for item in chain_review["space"]]
    run("fill", "--from-plan", chain_review_file, "--harvester", chain_profile_file, *chain_adapter, *chain_options, *keys,
        point=f"replot-journal-one-published:{len(replicas)}", code=86)

    def chain_private_farms():
        return [private_replot_farm(path) for path in replicas]

    private_farm = chain_private_farms()[0]
    assert all(body == private_farm for body in chain_private_farms()), "preparation replicas disagree on private identity"
    chain_threads(2)
    chain_first_profile = directory / "successor chain first profile.json"
    chain_first_profile.write_text(json.dumps(chain_profile), encoding="utf-8")
    chain_first_file = directory / "successor chain first.plan"
    before = tuple(snapshot(path) for path in [chain_old, *chain_destinations])
    chain_first = json.loads(run("plan", "--revalidate", "--from-plan", chain_review_file, "--harvester", chain_first_profile,
                                 *chain_adapter, *chain_options, "--save-plan", chain_first_file, "--json").stdout)
    assert tuple(snapshot(path) for path in [chain_old, *chain_destinations]) == before
    pending = json.loads(run("plan", "--status", "--from-plan", chain_first_file, "--json").stdout)
    assert pending["selected_policy_binding"] == "pending" and pending["reviewed_journal_digest"] == pending["journal_digest"]
    run("fill", "--from-plan", chain_first_file, "--harvester", chain_first_profile, *chain_adapter, *chain_options,
        point="replot-policy-activated", code=86)
    delayed = run("fill", "--from-plan", chain_first_file, *chain_options, point="replot-receipt-synced", code=86)
    assert (chain_reader / "delayed").is_file() and "waiting for farming services" in delayed.stderr, delayed.stderr
    waiting = json.loads(run("plan", "--status", "--from-plan", chain_first_file, "--json").stdout)
    assert not waiting["queued_outputs"], "queued a proof before the old workload could unload"
    first_published = published_output(chain_first_file, chain_review, status=waiting)
    receipt = replot_artifacts(first_published.parent, chain_review["job_id"]) / "receipt-0"
    receipt_bytes, prefix_hash = receipt.read_bytes(), digest(first_published)
    check_receipt_fingerprint(receipt, first_published, lane=False)
    # Receipt publication precedes prefix advancement. Here the next journal
    # update is exactly complete_replot_batch; stop after the controller and
    # every destination replica commit.
    (chain_reader / "check-unload").touch()
    retried = run("fill", "--from-plan", chain_first_file, *chain_options,
                  point=f"replot-journal-one-published:{len(replicas) + 1}", code=86)
    assert (chain_reader / "outage").is_file() and "waiting for farming services" in retried.stderr, retried.stderr
    prefix = json.loads(run("plan", "--status", "--from-plan", chain_first_file, "--json").stdout)
    assert prefix["completed_replacements"] == 1 and prefix["completed_retirements"] == len(chain_sources)
    assert prefix["completed_receipt_chain_verified"] and not prefix["replica_publication_pending"]
    completed_output, = prefix["completed_outputs"]
    assert not completed_output["full_proof_validated"] and prefix["completed_full_proof_validated_groups"] == 0
    assert completed_output["current_native_observation"] == f"matching-saved-native-{saved_replacement_authority(receipt)}"
    next_destination = Path(chain_review["batches"][1]["destination"])
    assert not list(next_destination.glob(".xchplot2/replot-*/stage-*.building"))
    assert receipt.read_bytes() == receipt_bytes and digest(first_published) == prefix_hash
    assert all(body == private_farm for body in chain_private_farms()), "completed prefix changed private farm identity"

    chain_threads(3)
    chain_second_profile = directory / "successor chain second profile.json"
    chain_second_profile.write_text(json.dumps(chain_profile), encoding="utf-8")
    chain_second_file = directory / "successor chain second.plan"
    before = tuple(snapshot(path) for path in [chain_old, *chain_destinations])
    chain_second = json.loads(run("plan", "--revalidate", "--from-plan", chain_first_file, "--harvester", chain_second_profile,
                                  *chain_adapter, *chain_options, "--replot-verification", "strict",
                                  "--save-plan", chain_second_file, "--json").stdout)
    assert chain_second["verification_policy"]["mode"] == "strict"
    assert chain_second["parent_policy_digest"] == chain_first["successor_digest"]
    assert chain_second["origin_review_digest"] == chain_first["origin_review_digest"] and chain_second["completed_replacements"] == 1
    successor_text = chain_second_file.read_text(encoding="utf-8")
    assert successor_text.count("ordinary-group-replot-review-v") == 1
    embedded_origin = shlex.split(farming_plan_rows(chain_second_file.read_bytes()[:-65])[1].decode("utf-8"))[0].encode("utf-8")
    assert embedded_origin == chain_review_file.read_bytes()[:-65]
    assert hashlib.sha256(embedded_origin).hexdigest() == chain_second["origin_review_digest"]
    assert tuple(snapshot(path) for path in [chain_old, *chain_destinations]) == before
    # Revalidation of a successor also checks the completed prefix. An
    # unloaded, byte-identical restore must wait for exact confirmation
    # before it can replace the current policy, regardless of its name.
    retained = first_published.rename(directory / "successor original")
    unregistered = first_published.with_name("restored while controller was stopped")
    try:
        shutil.copy2(retained, unregistered)
        text = wait_for_service("fill", "--from-plan", chain_second_file, "--harvester", chain_second_profile,
                                *chain_adapter, *chain_options)
        assert "has not loaded the restored file" in text and str(unregistered) in text, text
        assert receipt.read_bytes() == receipt_bytes and digest(unregistered) == prefix_hash
    finally:
        unregistered.unlink(missing_ok=True)
        retained.rename(first_published)
    # Publish the authority and first destination, leaving the other replica
    # staged so both old and new published destination records are exercised.
    run("fill", "--from-plan", chain_second_file, "--harvester", chain_second_profile, *chain_adapter, *chain_options,
        point="replot-journal-one-published:2", code=86)
    partial = json.loads(run("plan", "--status", "--from-plan", chain_second_file, "--json").stdout)
    assert partial["selected_policy_binding"] == "active" and partial["replica_publication_pending"]
    assert len({replica["published_digest"] for replica in partial["replicas"]}) > 1
    assert partial["completed_replacements"] == 1 and receipt.read_bytes() == receipt_bytes
    before = tuple(snapshot(path) for path in [chain_old, *chain_destinations])
    for prior in (chain_review_file, chain_first_file):
        run("fill", "--from-plan", prior, *chain_options, code=2)
        assert tuple(snapshot(path) for path in [chain_old, *chain_destinations]) == before, "prior policy changed a partially published successor"
    prior_status = json.loads(run("plan", "--status", "--from-plan", chain_first_file, "--json").stdout)
    assert prior_status["selected_policy_binding"] == "different-active-policy"
    run("fill", "--from-plan", chain_second_file, "--harvester", chain_second_profile, *chain_adapter, *chain_options,
        point="replot-journal-one-published", code=86)
    reconciled = json.loads(run("plan", "--status", "--from-plan", chain_second_file, "--json").stdout)
    assert not reconciled["replica_publication_pending"] and reconciled["active_policy_digest"] == chain_second["successor_digest"]
    assert receipt.read_bytes() == receipt_bytes and digest(first_published) == prefix_hash
    assert all(body == private_farm for body in chain_private_farms()), "successor policy changed saved keys or fixed assignments"
    run("fill", "--from-plan", chain_second_file, "--harvester", chain_second_profile, *chain_adapter, *chain_options)
    chain_complete = json.loads(run("plan", "--status", "--from-plan", chain_second_file, "--json").stdout)
    assert chain_complete["durable_phase"] == "complete" and chain_complete["completed_receipt_chain_verified"]
    assert [output["full_proof_validated"] for output in chain_complete["completed_outputs"]] == [False, True]
    assert chain_complete["completed_full_proof_validated_groups"] == 1
    assert not any(path.exists() for path in chain_sources)
    assert receipt.read_bytes() == receipt_bytes and digest(first_published) == prefix_hash
    assert all(body == private_farm for body in chain_private_farms())
    for index in range(len(chain_review["batches"])):
        output = published_output(chain_second_file, chain_review, index, chain_complete)
        proof = run("verify", output, "--full", "--trials", 100)
        found = re.search(r"(\d+) full proofs validated", (proof.stdout + proof.stderr).lower())
        assert found and int(found[1]) > 0
    backup = first_published.rename(directory / "successor backup")
    shutil.copy2(backup, first_published)
    for prior in (chain_review_file, chain_first_file):
        pending = json.loads(run("status", "--from-plan", prior, "--json", code=2).stdout)
        assert pending["diagnosis"]["status"] == "restore-confirmation-pending"
        assert chain_second["successor_digest"] in pending["next_safe_action"] and str(prior) not in pending["next_safe_action"]
    selected = json.loads(run("status", "--from-plan", chain_second_file, "--json", code=2).stdout)
    assert shlex.split(selected["next_safe_action"])[-3:] == ["fill", "--from-plan", str(chain_second_file)]
    print("PASS repeated reviewed successors preserve completed receipts and private identity across interrupted replica publication", flush=True)

    # Journal progress alone does not bind an unfinished engine checkpoint.
    for engine, initial_point, advance_point, active_point in (
            ("incremental", "marked", "direct-committed", "finalizing"),
            ("staged", "stage-run-committed", "stage-pack-committed", "stage-tail-committed"),
            ("merged", "merge-run-committed", "merge-pack-committed", "merge-layout-ready-committed"),
            ("external", "external-pack-initialized-after-checkpoint", "external-pack-after-checkpoint", "external-ready-after-checkpoint")):
        partial_farm = directory / ("partial successor " + engine)
        partial_farm.mkdir()
        partial_source = partial_farm / "legacy.plot"
        partial_source.write_bytes(legacy)
        partial_reader = directory / ("partial reader " + engine)
        (partial_reader / "config").mkdir(parents=True)
        partial_config = partial_reader / "config" / "config.yaml"

        def partial_threads(threads):
            partial_config.write_text(f"self_hostname: localhost\nharvester:\n  num_threads: {threads}\n", encoding="utf-8")

        partial_threads(1)
        (partial_reader / "fixture.json").write_text(json.dumps({"roots": [str(partial_farm)]}), encoding="utf-8")
        partial_adapter = ["--chia-root", partial_reader, "--chia-executable", executable]
        partial_inventory = directory / (engine + " partial inventory.plan")
        run("plan", "--inventory", partial_farm, *partial_adapter, "--save-plan", partial_inventory, "--json")
        partial_profile = json.loads(json.dumps(profile))
        partial_profile["farm_resources"]["native"].update(engine=engine, scratch_resources=disks if engine == "external" else [])
        partial_profile_file = directory / (engine + " partial profile.json")
        partial_profile_file.write_text(json.dumps(partial_profile), encoding="utf-8")
        partial_options = list(external_options if engine == "external" else options)
        partial_options[partial_options.index("--construction") + 1] = engine
        partial_origin = directory / (engine + " partial origin.plan")
        partial_review = json.loads(run("plan", partial_farm, "--replot", partial_inventory, "--harvester", partial_profile_file,
                                        *partial_adapter, *partial_options, "--save-plan", partial_origin, "--json").stdout)
        run("fill", "--from-plan", partial_origin, "--harvester", partial_profile_file, *partial_adapter, *partial_options, *keys,
            point=initial_point, code=86)
        initial_status = json.loads(run("plan", "--status", "--from-plan", partial_origin, "--json").stdout)
        assert not initial_status["active_verified_stage"] and not initial_status["active_published"]
        private_path = private_record(partial_farm, "grow-replot.plan")
        partial_private_farm = private_replot_farm(private_path)
        partial_threads(2)
        partial_successor = directory / (engine + " partial successor.plan")
        before = snapshot(partial_farm)
        run("plan", "--revalidate", "--from-plan", partial_origin, "--harvester", partial_profile_file,
            *partial_adapter, *partial_options, "--save-plan", partial_successor, "--json")
        assert snapshot(partial_farm) == before and partial_source.read_bytes() == legacy
        assert partial_successor.read_bytes().startswith(b"ordinary-group-replot-revalidation-v2\n")
        evidence = shlex.split(farming_plan_rows(partial_successor.read_bytes()[:-65])[-1].decode("utf-8"))
        assert evidence[1] == engine and len(evidence[2]) == len(evidence[3]) == 64
        wrong_engine = json.loads(json.dumps(partial_profile))
        wrong_engine["farm_resources"]["native"]["engine"] = "staged" if engine != "staged" else "incremental"
        wrong_profile = directory / (engine + " wrong engine.json")
        wrong_profile.write_text(json.dumps(wrong_engine), encoding="utf-8")
        rejected_review = directory / (engine + " rejected successor.plan")
        run("plan", "--revalidate", "--from-plan", partial_origin, "--harvester", wrong_profile,
            *partial_adapter, *partial_options, "--save-plan", rejected_review, code=2)
        assert not rejected_review.exists() and snapshot(partial_farm) == before

        # Resume the origin only to another durable engine checkpoint. The
        # reviewed private journal stays unchanged, so its digest is insufficient.
        partial_threads(1)
        run("fill", "--from-plan", partial_origin, "--harvester", partial_profile_file, *partial_adapter, *partial_options,
            point=advance_point, code=86)
        advanced = json.loads(run("plan", "--status", "--from-plan", partial_origin, "--json").stdout)
        assert advanced["journal_digest"] == initial_status["journal_digest"] and not advanced["active_verified_stage"]
        assert private_replot_farm(private_path) == partial_private_farm
        partial_threads(2)
        before = snapshot(partial_farm)
        stale = run("fill", "--from-plan", partial_successor, "--harvester", partial_profile_file,
                    *partial_adapter, *partial_options, code=2)
        assert "checkpoint or native stage changed" in stale.stdout + stale.stderr and snapshot(partial_farm) == before
        current_successor = directory / (engine + " current partial successor.plan")
        current = json.loads(run("plan", "--revalidate", "--from-plan", partial_origin, "--harvester", partial_profile_file,
                                  *partial_adapter, *partial_options, "--save-plan", current_successor, "--json").stdout)
        assert snapshot(partial_farm) == before
        run("fill", "--from-plan", current_successor, "--harvester", partial_profile_file, *partial_adapter, *partial_options,
            point="replot-policy-activated", code=86)
        activated = json.loads(run("plan", "--status", "--from-plan", current_successor, "--json").stdout)
        engine_before = snapshot(partial_farm)
        run("fill", "--from-plan", current_successor, *partial_options, point=active_point, code=86)
        progressing = json.loads(run("plan", "--status", "--from-plan", current_successor, "--json").stdout)
        assert progressing["journal_digest"] == activated["journal_digest"] and snapshot(partial_farm) != engine_before
        assert progressing["active_policy_digest"] == current["successor_digest"] and private_replot_farm(private_path) == partial_private_farm
        run("fill", "--from-plan", current_successor, *partial_options)
        assert not partial_source.exists() and private_replot_farm(private_path) == partial_private_farm
        output = published_output(current_successor, partial_review)
        proof = run("verify", output, "--full", "--trials", 100)
        found = re.search(r"(\d+) full proofs validated", (proof.stdout + proof.stderr).lower())
        assert found and int(found[1]) > 0
    print("PASS unfinished checkpoints bind successors and continue after reviewed activation", flush=True)

    # Source and target implementations use distinct explicit local routes.
    # The old route deliberately has no compatible target full-node interface.
    routed_farm = directory / "routed farm"
    routed_farm.mkdir()
    routed_source = routed_farm / "legacy.plot"
    routed_source.write_bytes(legacy)
    route_specs = []
    for name, kind, extra in (("old-gh", "gigahorse", {"source_only": True, "version": "fixture-gh-v1"}),
                              ("new-chia", "chia", {"target_only": True, "pool_external": True, "pool_protocol_version": 2})):
        config = directory / name
        (config / "config").mkdir(parents=True)
        (config / "config" / "config.yaml").write_text("self_hostname: localhost\nharvester:\n  num_threads: 1\n", encoding="utf-8")
        (config / "fixture.json").write_text(json.dumps({"roots": [str(routed_farm)], **extra}), encoding="utf-8")
        route_specs.append({"id": name, "kind": kind, "root": str(config), "executable": str(executable),
                            "source_roots": [str(routed_farm)] if name == "old-gh" else []})
    routed_profile = json.loads(json.dumps(profile))
    routed_profile["farm_adapters"] = {"schema": 1, "target_route": "new-chia", "routes": route_specs}
    routed_profile["farm_resources"]["native"].update(min_pool_difficulty=17, pool_protocol_version=2, engine="external", scratch_resources=disks)
    routed_file = directory / "routed profile.json"
    routed_file.write_text(json.dumps(routed_profile), encoding="utf-8")
    routed_inventory = directory / "routed inventory.plan"
    observed = json.loads(run("plan", "--inventory", routed_farm, "--harvester", routed_file,
                              "--save-plan", routed_inventory, "--json").stdout)
    assert observed["plots"][0]["harvester"] == "old-gh" and observed["network"]["target_route"] == "new-chia"
    routed_review = directory / "routed migration.plan"
    reviewed = json.loads(run("plan", routed_farm, "--replot", routed_inventory, "--harvester", routed_file,
                              *external_options, "--replot-delete-ahead", observed["plots"][0]["identity"]["allocated_bytes"], "--save-plan", routed_review, "--json").stdout)
    assert reviewed["feasible"] and reviewed["reclaim_before_bytes"] > 0
    before = snapshot(routed_farm)
    run("fill", routed_review, *keys, "--harvester", routed_file, *external_options, "--temp-capacity-bytes", 1, code=2)
    assert snapshot(routed_farm) == before and not private_record(routed_farm, "grow-replot.plan").exists()
    target_fixture = Path(route_specs[1]["root"]) / "fixture.json"
    target_original = target_fixture.read_bytes()
    # Each registry responds within four seconds, but together they exceed the
    # shared observation window. Preserve the sources and tell the operator why.
    fixtures = [Path(spec["root"]) / "fixture.json" for spec in route_specs]
    originals = [fixture.read_bytes() for fixture in fixtures]
    try:
        for fixture, original in zip(fixtures, originals):
            fixture.write_text(json.dumps({**json.loads(original), "delayed_endpoint": "get_plots",
                                           "rpc_delay_seconds": 2.7}), encoding="utf-8")
        narrow = run("fill", routed_review, *keys, "--harvester", routed_file, *external_options,
                     "--farm-adapter-timeout-ms", 4000, code=2)
        assert "observations did not fit together within 4000 ms" in narrow.stderr
        assert "--farm-adapter-timeout-ms" in narrow.stderr and snapshot(routed_farm) == before
    finally:
        for fixture, original in zip(fixtures, originals):
            fixture.write_bytes(original)
    for change in ({"pool_difficulty": 16}, {"pool_protocol_version": 1}, {"pool_uninitialized": True}):
        target_fixture.write_text(json.dumps({**json.loads(target_original), **change}), encoding="utf-8")
        rejected_pool = run("fill", routed_review, *keys, "--harvester", routed_file, *external_options, code=2)
        failure = (rejected_pool.stdout + rejected_pool.stderr).lower()
        assert ("pool" in failure or (change.get("pool_uninitialized") and "integer" in failure)) and snapshot(routed_farm) == before
        if "pool_protocol_version" in change:
            assert "chia plotnft inspect" in failure
    target_fixture.write_bytes(target_original)
    run("fill", routed_review, *keys, *adapter, *external_options, code=2)
    assert snapshot(routed_farm) == before, "saved public route IDs authorized a missing local adapter profile"
    swapped = json.loads(json.dumps(routed_profile))
    swapped["farm_adapters"]["target_route"] = "old-gh"
    wrong_route = directory / "wrong route.json"
    wrong_route.write_text(json.dumps(swapped), encoding="utf-8")
    run("fill", routed_review, *keys, "--harvester", wrong_route, *external_options, code=2)
    assert snapshot(routed_farm) == before, "changed target route wrote before rejecting the saved binding"
    uncovered = json.loads(json.dumps(routed_profile))
    uncovered["farm_adapters"]["routes"][0]["source_roots"] = []
    wrong_route.write_text(json.dumps(uncovered), encoding="utf-8")
    run("fill", routed_review, *keys, "--harvester", wrong_route, *external_options, code=2)
    assert snapshot(routed_farm) == before, "missing source route wrote before rejection"
    donor = directory / "independent output"
    donor.mkdir()
    run("plot", "-k", 18, "-n", 1, "--group-members", 1, "-f", FARMER, "--pool-ph", POOL, "-S", "cd" * 32,
        "-o", donor, "--devices", "cpu", "--compute", "off", "-M", ram)
    unrelated_output, = donor.glob("*.gplot")
    unrelated_hash = digest(unrelated_output)
    run("fill", routed_review, *keys, "--harvester", routed_file, *external_options,
        point="replot-replacement-verified", code=86)
    sealed = json.loads(run("status", routed_review, "--json").stdout)["active_replacement"]
    stage, publication = Path(sealed["stage_path"]), Path(sealed["publication_path"])
    assert stage.is_file() and not publication.exists() and publication.parent == routed_farm
    journal = verified_record_rows(private_record(routed_farm, "grow-replot.plan"))
    assert journal[0] == b"ordinary-group-replot-journal-v10\n"
    assert shlex.split(journal[-1].decode()) == [digest(stage)] and digest(stage) != unrelated_hash
    shutil.copy2(unrelated_output, publication)
    collision = json.loads(run("status", routed_review, "--json", code=2).stdout)
    assert "stage and publication both exist" in collision["active_replacement"]["issue"]
    assert digest(publication) == unrelated_hash and digest(stage) != unrelated_hash and digest(routed_source) == source_hash
    publication.unlink()
    run("fill", routed_review, "--harvester", routed_file, *external_options,
        point="replot-replacement-published", code=86)
    routed_final = published_output(routed_review, reviewed)
    routed_hash = digest(routed_final)
    group_id, _, strength, members, collection, _ = header(routed_final)
    prefix = f"gplot-{group_id}-s{strength:02d}-m{collection:03d}-x{members:05d}-"
    assert re.fullmatch(re.escape(prefix) + r"\d{4}(?:-\d{2}){4}\.gplot", routed_final.name)
    canonical_name = routed_final
    routed_final = routed_final.rename(routed_farm / "operator kept this replacement")
    assert published_output(routed_review, reviewed) == routed_final
    # A second copy matches the entire header and bytes, but cannot choose which
    # physical object is the one whose verified identity authorizes retirement.
    duplicate = routed_farm / "duplicate copy.gplot"
    shutil.copy2(routed_final, duplicate)
    duplicated = json.loads(run("status", routed_review, "--json", code=2).stdout)
    assert "multiple public groups match" in duplicated["active_replacement"]["issue"]
    assert digest(duplicate) == digest(routed_final) == routed_hash and digest(routed_source) == source_hash
    duplicate.unlink()
    # Keep the size, header and exact mtime. Only the stored content fingerprint
    # distinguishes this mutation from the authorized object's metadata change.
    times = routed_final.stat()
    with routed_final.open("r+b") as output:
        output.seek(-1, os.SEEK_END)
        tail = output.read(1)
        output.seek(-1, os.SEEK_END)
        output.write(bytes([tail[0] ^ 1]))
    os.utime(routed_final, ns=(times.st_atime_ns, times.st_mtime_ns))
    changed = json.loads(run("status", routed_review, "--json", code=2).stdout)
    assert "replacement bytes have changed" in changed["active_replacement"]["issue"]
    assert digest(routed_source) == source_hash and digest(routed_final) != routed_hash
    with routed_final.open("r+b") as output:
        output.seek(-1, os.SEEK_END)
        output.write(tail)
    os.utime(routed_final, ns=(times.st_atime_ns, times.st_mtime_ns))
    assert published_output(routed_review, reviewed) == routed_final
    # A different real group's bytes at the canonical name never satisfy the
    # assignment. Keep it outside the emulated farmer's catalog during resume.
    shutil.copy2(unrelated_output, canonical_name)
    assert published_output(routed_review, reviewed) == routed_final
    assert digest(canonical_name) == unrelated_hash and digest(routed_source) == source_hash
    canonical_name.unlink()
    registered = {"registered_replacements": [str(routed_final)]}
    target_fixture.write_text(json.dumps({**json.loads(target_original), **registered}), encoding="utf-8")
    old_fixture = Path(route_specs[0]["root"]) / "fixture.json"
    original_fixture = old_fixture.read_bytes()
    try:
        old_fixture.write_text(json.dumps({"roots": [str(routed_farm)], "version": "fixture-gh-v1", **registered}), encoding="utf-8")
        doubled = run("fill", routed_review, "--harvester", routed_file, *external_options, code=2)
        assert "outside the reviewed reader/catalog scope" in doubled.stdout + doubled.stderr
        assert routed_source.exists() and digest(routed_final) == routed_hash
    finally:
        old_fixture.write_bytes(original_fixture)
    execute_routed = ["fill", routed_review, "--harvester", routed_file, *external_options]
    run(*execute_routed, point="replot-replacement-ready", code=86)
    ready = json.loads(run("status", routed_review, "--json").stdout)
    assert ready["active_ready_history"] and ready["completed_retirements"] == 0 and digest(routed_source) == source_hash
    restored = replot_artifacts(routed_farm, reviewed["job_id"]) / "restored-0"
    assert not restored.exists()
    prior_binding = None
    for attempt in (1, 2):
        retained = routed_final.rename(directory / f"retained verified object {attempt}")
        routed_final = routed_farm / f"operator restored this copy {attempt}"
        shutil.copy2(retained, routed_final)
        times = retained.stat()
        os.utime(routed_final, ns=(times.st_atime_ns, times.st_mtime_ns + attempt * 3_000_000_000))
        assert not retained.samefile(routed_final) and digest(routed_final) == routed_hash
        acknowledged = {**json.loads(target_original), "registered_replacements": [str(routed_final)]}
        target_fixture.write_text(json.dumps(acknowledged), encoding="utf-8")
        pending = json.loads(run("status", routed_review, "--json", code=2).stdout)
        issue = pending["active_replacement"]["issue"]
        assert pending["diagnosis"]["status"] == "restore-confirmation-pending" and pending["completed_retirements"] == 0
        assert str(routed_final) in issue and "Resume fill" in issue
        assert (b"".join(verified_record_rows(restored)) if restored.exists() else None) == prior_binding
        if attempt == 1:
            with routed_final.open("r+b") as output:
                output.seek(-1, os.SEEK_END)
                tail = output.read(1)
                output.seek(-1, os.SEEK_END)
                output.write(bytes([tail[0] ^ 1]))
            refused = run(*execute_routed, code=2)
            assert "replacement bytes have changed" in refused.stderr and str(routed_final) in refused.stderr, refused
            assert not restored.exists() and digest(routed_source) == source_hash
            with routed_final.open("r+b") as output:
                output.seek(-1, os.SEEK_END)
                output.write(tail)
            for missing in ("harvester_unloaded", "farmer_unloaded"):
                target_fixture.write_text(json.dumps({**acknowledged, missing: True}), encoding="utf-8")
                wait_for_service(*execute_routed)
                assert not restored.exists() and digest(routed_source) == source_hash
            target_fixture.write_text(json.dumps(acknowledged), encoding="utf-8")
        run(*execute_routed, point="replot-restored-binding-durable", code=86)
        rows = verified_record_rows(restored)
        assert rows[0] == b"ordinary-group-replot-restored-v1\n"
        assert shlex.split(rows[1].decode()) == [ready["origin_review_digest"], reviewed["job_id"], "0", routed_hash]
        stamp = list(map(int, rows[2].split()))
        assert stamp[2] == routed_final.stat().st_size
        if os.name != "nt":
            assert stamp[1] == routed_final.stat().st_ino and restored.stat().st_mode & 0o777 == 0o600
        body = b"".join(rows)
        accepted = json.loads(run("status", routed_review, "--json").stdout)
        assert accepted["active_replacement"]["current_native_observation"] == "matching-confirmed-restore"
        assert body != prior_binding and published_output(routed_review, reviewed, status=accepted) == routed_final
        assert digest(routed_source) == source_hash and digest(routed_final) == digest(retained) == routed_hash
        if attempt == 1:
            run(*execute_routed, point="replot-retirement-intent", code=86)
            assert b"".join(verified_record_rows(restored)) == body and digest(routed_source) == source_hash
        prior_binding = body
    run(*execute_routed, point="replot-receipt-synced", code=86)
    verified = replot_artifacts(routed_farm, reviewed["job_id"]) / "receipt-0"
    check_receipt_fingerprint(verified, routed_final, lane=False)
    run("fill", routed_review, "--harvester", routed_file, *external_options)
    assert published_output(routed_review, reviewed) == routed_final
    assert not routed_source.exists() and digest(routed_final) == replacement_hash
    assert private_record(routed_farm, "grow-farm.plan").is_file()
    output_stamp = routed_final.stat()
    ordinary = json.loads(run("status", routed_farm, "--inspect", "--json").stdout)
    assert ordinary["inspection_complete"] and len(ordinary["destinations"]) == 1
    run("fill", routed_farm, "--devices", "cpu", "--compute", "off", "-M", ram, "--quiet")
    assert os.path.samestat(output_stamp, routed_final.stat()) and digest(routed_final) == replacement_hash
    assert not canonical_name.exists()
    shelf = routed_farm / "operator archive"
    shelf.mkdir()
    ambiguous = shelf / "archive.gplot.partial"
    routed_final.rename(ambiguous)
    try:
        reviewed_status = json.loads(run("status", routed_review, "--json", code=2).stdout)
        completed, = reviewed_status["completed_outputs"]
        saved = private_record(routed_farm, "grow-farm.plan")
        ordinary_status = json.loads(run("status", "--manifest", saved, "--inspect", "--json", code=2).stdout)
        lane, = ordinary_status["destinations"]
        for reason in (completed["issue"], lane["reason"]):
            assert str(ambiguous) in reason and "unused .gplot name" in reason and "original writer" in reason
        assert digest(ambiguous) == replacement_hash and not ambiguous.with_suffix("").exists()
    finally:
        ambiguous.rename(routed_final)
        shelf.rmdir()
    if os.name == "posix" and os.geteuid() != 0:
        denied = routed_farm / "temporarily unreadable replacement directory"
        denied.mkdir()
        held = denied / "operator group"
        routed_final.rename(held)
        denied.chmod(0)
        try:
            saved = private_record(routed_farm, "grow-farm.plan")
            report = json.loads(run("status", "--manifest", saved, "--inspect", "--json", code=2).stdout)
            lane, = report["destinations"]
            assert not report["inspection_complete"] and "cannot establish" in lane["reason"]
            assert str(denied) in lane["next_action"]
            refused = run("fill", routed_farm, "--resume", "--devices", "cpu", "--compute", "off", "-M", ram, "--quiet", code=2)
            assert str(denied) in refused.stderr and not canonical_name.exists()
        finally:
            denied.chmod(0o700)
            held.rename(routed_final)
            denied.rmdir()
        assert digest(routed_final) == replacement_hash
    print("PASS distinct source/target adapters, initialized RewardPuzzle v2 pooling, external positive credit and reviewed difficulty/protocol gates", flush=True)

    # Mutate only the old reader while this invocation constructs its real
    # replacement, or after it claims the old object. A restart-only preflight
    # cannot detect the first event and target-only leases cannot detect either.
    for when in ("published", "claimed"):
        for change in (("config", "version", "population", "replacement") if when == "published" else
                       ("config", "version", "population", "target_population", "replacement")):
            guarded_farm = directory / f"source guard {when} {change}"
            guarded_farm.mkdir()
            guarded_source = guarded_farm / "legacy.plot"
            guarded_source.write_bytes(legacy)
            guarded_hash = digest(guarded_source)
            guarded_routes = []
            for spec in route_specs:
                config = directory / f"{when} {change} {spec['id']}"
                (config / "config").mkdir(parents=True)
                (config / "config" / "config.yaml").write_text("self_hostname: localhost\nharvester:\n  num_threads: 1\n", encoding="utf-8")
                is_source = spec["id"] == "old-gh"
                settings = {"roots": [str(guarded_farm)], "source_only" if is_source else "target_only": True}
                if is_source:
                    settings["version"] = "fixture-gh-v1"
                (config / "fixture.json").write_text(json.dumps(settings), encoding="utf-8")
                guarded_routes.append({**spec, "root": str(config), "source_roots": [str(guarded_farm)] if is_source else []})
            guarded_profile = json.loads(json.dumps(profile))
            guarded_profile["farm_adapters"] = {"schema": 1, "target_route": "new-chia", "routes": guarded_routes}
            guarded_file = directory / f"source guard {when} {change}.json"
            guarded_file.write_text(json.dumps(guarded_profile), encoding="utf-8")
            guarded_inventory = directory / f"source guard {when} {change}.inventory"
            run("plan", "--inventory", guarded_farm, "--harvester", guarded_file, "--save-plan", guarded_inventory, "--json")
            guarded_review = directory / f"source guard {when} {change}.plan"
            policy = ["--replot-confirmation", "directory", "--replot-delete-ahead", "off"] if change == "replacement" else []
            planned = json.loads(run("plan", guarded_farm, "--replot", guarded_inventory, "--harvester", guarded_file,
                                     *options, *policy, "--save-plan", guarded_review, "--json").stdout)
            assert planned["feasible"]
            target = Path(guarded_routes[1]["root"])
            settings = json.loads((target / "fixture.json").read_text(encoding="utf-8"))
            settings["mutate_source"] = {"when": when, "change": change, "root": guarded_routes[0]["root"], "source": str(guarded_source)}
            (target / "fixture.json").write_text(json.dumps(settings), encoding="utf-8")
            refused = run("fill", guarded_review, "--harvester", guarded_file, *options, *keys, code=2)
            assert (target / "source-mutated").read_text(encoding="utf-8") == change
            failure = (refused.stdout + refused.stderr).lower()
            if change == "replacement":
                preserved, = guarded_farm.glob("*.saved")
                replacement = preserved.with_suffix(".gplot")
                saved_digest = digest(preserved)
                assert planned["batches"][0]["path"] is None and not list(guarded_farm.glob("*.gplot")), failure
                assert str(replacement) in refused.stderr or str(preserved) in refused.stderr, failure
                assert any(text in failure for text in ("moved or changed while checking farming", "has not loaded",
                                                        "cannot find the verified replacement", "expected regular file")), failure
                status = json.loads(run("plan", "--status", "--from-plan", guarded_review, "--json").stdout)
                assert status["completed_retirements"] == 0 and published_output(guarded_review, planned, status=status) == preserved
            else:
                assert "reader" in failure or "scope" in failure, failure
            claims = list(guarded_farm.glob(".xchplot2-retire-*/source-*"))
            if when == "published":
                assert guarded_source.exists() and digest(guarded_source) == guarded_hash and not claims
            else:
                assert not guarded_source.exists() and len(claims) == 1 and digest(claims[0]) == guarded_hash
                if change == "replacement":
                    claim, = claims
                    private_job = directory / "claimed source intrusion.tsv"
                    private_job.write_text(f'18 2 0 0 raw-v2 {"12" * 32} "" {json.dumps(str(claim.parent), ensure_ascii=False)} "{claim.name}"\n',
                                           encoding="utf-8")
                    before = snapshot(claim.parent)
                    refusal = run("batch", private_job, "--devices", "cpu", "--compute", "off", code=2)
                    assert "manifest line 1: output directory is in the reserved .xchplot2 metadata or group workspace directories" in refusal.stderr, refusal.stderr
                    assert digest(claim) == guarded_hash and snapshot(claim.parent) == before, "raw batch changed a private retirement claim"
            assert not private_record(guarded_farm, "grow-farm.plan").exists()
            if change == "replacement":
                # Restart must check the new name with the live reader before releasing this specific source.
                resume = ["fill", guarded_review, "--harvester", guarded_file, *options]
                held_source = guarded_source if when == "published" else claims[0]
                unregistered = run(*resume, code=2)
                assert str(preserved) in unregistered.stderr and "unused .gplot name" in unregistered.stderr, unregistered
                assert digest(held_source) == guarded_hash and digest(preserved) == saved_digest
                settings["registered_replacements"] = [str(preserved)]
                if when == "published":
                    (target / "fixture.json").write_text(json.dumps({**settings, "farmer_unloaded": True}), encoding="utf-8")
                    wait_for_service(*resume)
                    assert digest(held_source) == guarded_hash and digest(preserved) == saved_digest
                (target / "fixture.json").write_text(json.dumps(settings), encoding="utf-8")
                partial = preserved.with_name(preserved.name + ".partial")
                partial_bytes = b"unrelated operator file\n"
                with partial.open("xb") as stream:
                    stream.write(partial_bytes)
                partial_stamp = partial.stat()
                pending = json.loads(run("status", guarded_review, "--json").stdout)
                assert pending["inspection_complete"] and pending["completed_retirements"] == 0
                assert published_output(guarded_review, planned, status=pending) == preserved
                assert partial.read_bytes() == partial_bytes and digest(held_source) == guarded_hash
                run(*resume)
                complete = json.loads(run("status", guarded_review, "--json").stdout)
                assert complete["inspection_complete"] and complete["completed_retirements"] == 1
                assert published_output(guarded_review, planned, status=complete) == preserved
                assert not guarded_source.exists() and not list(guarded_farm.glob(".xchplot2-retire-*/source-*"))
                assert digest(preserved) == saved_digest
                proofs = run("verify", preserved, "--full", "--trials", 100)
                assert re.search(r"[1-9]\d* full proofs validated", proofs.stdout + proofs.stderr)
                assert os.path.samestat(partial_stamp, partial.stat()) and partial.read_bytes() == partial_bytes
                partial.unlink()
            if when == "published" and change == "version":
                old_fixture = Path(guarded_routes[0]["root"]) / "fixture.json"
                restored_reader = json.loads(old_fixture.read_text(encoding="utf-8"))
                restored_reader["version"] = "fixture-gh-v1"
                old_fixture.write_text(json.dumps(restored_reader), encoding="utf-8")
                check_replot_changed_source(run, guarded_review, guarded_source, guarded_farm)
    print("PASS source reader checks and mapped replacement preservation before claim and unlink", flush=True)

    # A native plots-remove operation rewrites YAML as well as unloading the
    # source directory. Preserve the replacement directory and every other
    # setting, for distinct readers and one shared source/target Chia reader.
    for shared in (False, True):
        name = "shared" if shared else "distinct"
        old = directory / f"{name} unload old"
        destination = directory / f"{name} unload target"
        old.mkdir()
        destination.mkdir()
        old_source = old / "legacy.plot"
        old_source.write_bytes(legacy)
        old_hash = digest(old_source)
        old_reader = directory / f"{name} unload reader"
        new_reader = old_reader if shared else directory / f"{name} unload target reader"
        for config in {old_reader, new_reader}:
            (config / "config").mkdir(parents=True)

        def config_text(roots, rewritten=False):
            dirs = ("  plot_directories:\n" + "".join("  - " + json.dumps(str(path)) + "\n" for path in roots)) if roots else "  plot_directories: []\n"
            if rewritten:
                return "harvester:\n  num_threads: 1\n" + dirs + "self_hostname: localhost\n"
            return "# initial conventional config\nself_hostname: &self_hostname \"localhost\"\nharvester:\n  num_threads: 1\n" + dirs

        original_config = config_text([old, destination] if shared else [old])
        (old_reader / "config" / "config.yaml").write_text(original_config, encoding="utf-8")
        old_settings = {"roots": [str(old), str(destination)] if shared else [str(old)]}
        if not shared:
            old_settings.update(source_only=True, version="fixture-gh-v1")
            (new_reader / "config" / "config.yaml").write_text(config_text([destination]), encoding="utf-8")
            (new_reader / "fixture.json").write_text(json.dumps({"roots": [str(destination)], "target_only": True}), encoding="utf-8")
        (old_reader / "fixture.json").write_text(json.dumps(old_settings), encoding="utf-8")
        unload_routes = [{"id": "new-chia" if shared else "old-gh", "kind": "chia" if shared else "gigahorse",
                          "root": str(old_reader), "executable": str(executable),
                          "source_roots": [str(old), str(destination)] if shared else [str(old)]}]
        if not shared:
            unload_routes.append({"id": "new-chia", "kind": "chia", "root": str(new_reader), "executable": str(executable),
                                  "source_roots": [str(destination)]})
        unload_profile = json.loads(json.dumps(profile))
        unload_profile["farm_adapters"] = {"schema": 1, "target_route": "new-chia", "routes": unload_routes}
        unload_file = directory / f"{name} unload profile.json"
        unload_file.write_text(json.dumps(unload_profile), encoding="utf-8")
        unload_inventory = directory / f"{name} unload inventory.plan"
        unload_catalog = json.loads(run("plan", "--inventory", old, destination, "--harvester", unload_file,
                                        "--save-plan", unload_inventory, "--json").stdout)
        assert unload_catalog["retirement_readers"]
        unload_review = directory / f"{name} unload migration.plan"
        planned = json.loads(run("plan", destination, "--replot", unload_inventory, "--harvester", unload_file,
                                 *options, "--save-plan", unload_review, "--json").stdout)
        assert planned["feasible"]
        after = config_text([destination] if shared else [], rewritten=True)
        # Public review alone cannot authorize a changed reader context.
        (old_reader / "config" / "config.yaml").write_text(after, encoding="utf-8")
        run("fill", unload_review, "--harvester", unload_file, *options, *keys, code=2)
        assert old_source.exists() and digest(old_source) == old_hash and not private_record(destination, "grow-replot.plan").exists()
        (old_reader / "config" / "config.yaml").write_text(original_config, encoding="utf-8")
        run("fill", unload_review, "--harvester", unload_file, *options, *keys, point="replot-retirement-intent", code=86)
        assert old_source.exists() and digest(old_source) == old_hash
        (old_reader / "config" / "config.yaml").write_text(after, encoding="utf-8")
        (old_reader / "fixture.json").write_text(json.dumps({**old_settings, "roots": [str(destination)] if shared else []}), encoding="utf-8")
        run("fill", unload_review, "--harvester", unload_file, *options)
        final_unload = published_output(unload_review, planned)
        assert not old_source.exists() and digest(final_unload) == replacement_hash and private_record(destination, "grow-farm.plan").is_file()
    print("PASS durable reviewed source-directory removal with distinct and shared target configurations", flush=True)

    # Resource-only bootstrap: actual disk space is ample. Complete serialized
    # CPU envelopes fit separately; their simultaneous response does not fit.
    resource_farm = directory / "resource-only migration"
    resource_farm.mkdir()
    resource_source = resource_farm / "legacy.plot"
    resource_source.write_bytes(legacy)
    resource_reader = directory / "resource-only reader"
    (resource_reader / "config").mkdir(parents=True)
    (resource_reader / "config" / "config.yaml").write_text("self_hostname: localhost\nharvester:\n  num_threads: 1\n", encoding="utf-8")
    (resource_reader / "fixture.json").write_text(json.dumps({"roots": [str(resource_farm)]}), encoding="utf-8")
    resource_adapter = ["--chia-root", resource_reader, "--chia-executable", executable]
    resource_inventory = directory / "resource-only inventory.plan"
    resource_catalog = json.loads(run("plan", "--inventory", resource_farm, *resource_adapter,
                                      "--save-plan", resource_inventory, "--json").stdout)
    resource_profile = json.loads(json.dumps(profile))
    for workload in resource_profile["farm_resources"]["workloads"]:
        for use in workload["uses"]:
            if use["resource"] == cpu:
                use.update(quality_us=10000000, proof_us=10000000)
    for phase in ("construction", "verification"):
        for demand in resource_profile["farm_resources"]["native"][phase]:
            if demand["resource"] == cpu:
                demand["work_us"] = 55000000
    resource_file = directory / "resource-only profile.json"
    resource_file.write_text(json.dumps(resource_profile), encoding="utf-8")
    before = snapshot(resource_farm)
    refused = json.loads(run("plan", resource_farm, "--replot", resource_inventory, "--harvester", resource_file,
                            *resource_adapter, *options, "--replot-verification", "strict", "--replot-delete-ahead", "off", "--json", code=2).stdout)
    assert not refused["feasible"] and any("response-deadline-exceeded" in reason for reason in refused["infeasibility_reasons"])
    refused_file = directory / "infeasible resource review.plan"
    refused_saved = json.loads(run("plan", resource_farm, "--replot", resource_inventory, "--harvester", resource_file,
                                  *resource_adapter, *options, "--replot-verification", "strict", "--replot-delete-ahead", "off",
                                  "--save-plan", refused_file, "--json", code=2).stdout)
    assert refused_saved["infeasibility_reasons"] == refused["infeasibility_reasons"] and not refused_saved["saved_plan"]
    assert not refused_file.exists() and snapshot(resource_farm) == before, "infeasible saved review changed the farm"
    resource_credit = resource_catalog["plots"][0]["identity"]["allocated_bytes"]
    resource_review = directory / "resource-only migration.plan"
    reviewed_resource = json.loads(run("plan", resource_farm, "--replot", resource_inventory, "--harvester", resource_file,
                                      *resource_adapter, *options,
                                      "--replot-verification", "strict", "--save-plan", resource_review, "--json").stdout)
    assert reviewed_resource["feasible"] and reviewed_resource["reclaim_before_bytes"] == resource_credit and snapshot(resource_farm) == before
    assert reviewed_resource["projection"]["peak_early_step"] == 1
    assert reviewed_resource["projection"]["largest_group_early_bytes"] == resource_credit
    assert reviewed_resource["projection"]["minimum_retained_or_replaced_source_bytes"] == 0
    assert shutil.disk_usage(resource_farm).free > ram + 256 * mib, "resource-only fixture unexpectedly depends on disk pressure"
    assert reviewed_resource["batches"][0]["path"] is None
    resource_fill = ["fill", resource_review, "--harvester", resource_file, *resource_adapter, *options]
    if sync_probe:
        fault = dict(sync_probe, NO_GROUP_RENAME=str(resource_farm), NO_GROUP_RECEIPT="1")
        blocked = run(*resource_fill, *keys, environment=fault, point="replot-retirement-intent", code=2)
        assert "user extended attributes and hard links" in blocked.stderr and resource_source.read_bytes() == legacy
    run(*resource_fill, *([] if sync_probe else keys), point="replot-source-unlinked", code=86)
    assert not resource_source.exists() and not list(resource_farm.glob("*.gplot"))
    assert not list(resource_farm.glob(".xchplot2/replot-*/stage-*.building")), "resource-only predelete followed construction instead of enabling it"
    unlinked = json.loads(run("plan", "--status", "--from-plan", resource_review, "--json").stdout)
    assert unlinked["active_sources"][0]["durable_state"] == "claimed"
    assert unlinked["active_sources"][0]["current_native_observation"] == "original-and-claim-absent"
    assert unlinked["outstanding_predelete_bytes"] == unlinked["predelete_limit_bytes"] == resource_credit
    resource_private_farm = private_replot_farm(private_record(resource_farm, "grow-replot.plan"))
    # Review a changed native phase envelope after unlink but before retirement
    # is recorded. The old workload bounds remain; current unconfirmed demand
    # still fits, while the original physical deletion debt cannot disappear.
    unlinked_profile = json.loads(json.dumps(resource_profile))
    for phase in ("construction", "verification"):
        original_work = next(demand["work_us"] for demand in profile["farm_resources"]["native"][phase] if demand["resource"] == cpu)
        for demand in unlinked_profile["farm_resources"]["native"][phase]:
            if demand["resource"] == cpu:
                demand["work_us"] = original_work
    unlinked_profile_file = directory / "unlinked successor profile.json"
    unlinked_profile_file.write_text(json.dumps(unlinked_profile), encoding="utf-8")
    unlinked_successor_file = directory / "unlinked successor.plan"
    before = snapshot(resource_farm)
    unlinked_successor = json.loads(run("plan", "--revalidate", "--from-plan", resource_review, "--harvester", unlinked_profile_file,
                                       *resource_adapter, *options, "--save-plan", unlinked_successor_file, "--json").stdout)
    assert snapshot(resource_farm) == before and not unlinked_successor["activated"]
    run("fill", "--from-plan", unlinked_successor_file, "--harvester", unlinked_profile_file, *resource_adapter, *options,
        point="replot-policy-activated", code=86)
    debt = json.loads(run("plan", "--status", "--from-plan", unlinked_successor_file, "--json").stdout)
    assert debt["selected_policy_binding"] == "active" and debt["active_sources"][0]["durable_state"] == "claimed"
    assert debt["outstanding_predelete_bytes"] == debt["predelete_limit_bytes"] == resource_credit
    assert private_replot_farm(private_record(resource_farm, "grow-replot.plan")) == resource_private_farm
    before = snapshot(resource_farm)
    run("fill", "--from-plan", resource_review, *options, code=2)
    assert snapshot(resource_farm) == before, "original review changed an activated unlink-before-retirement successor"
    run("fill", "--from-plan", unlinked_successor_file, *options)
    complete = json.loads(run("plan", "--status", "--from-plan", unlinked_successor_file, "--json").stdout)
    resource_final = published_output(unlinked_successor_file, reviewed_resource, status=complete)
    assert digest(resource_final) == replacement_hash and private_record(resource_farm, "grow-farm.plan").is_file()
    assert complete["outstanding_predelete_bytes"] == 0 and complete["completed_receipt_chain_verified"]
    assert private_replot_farm(private_record(resource_farm, "grow-replot.plan")) == resource_private_farm
    resource_receipt = replot_artifacts(resource_final.parent, reviewed_resource["job_id"]) / "receipt-0"
    completed_output, = complete["completed_outputs"]
    assert completed_output["current_native_observation"] == f"matching-saved-native-{saved_replacement_authority(resource_receipt)}"
    assert shlex.split(resource_receipt.read_bytes()[:-65].decode("utf-8"))[1] == unlinked_successor["origin_review_digest"]
    proof = run("verify", resource_final, "--full", "--trials", 100)
    found = re.search(r"(\d+) full proofs validated", (proof.stdout + proof.stderr).lower())
    assert found and int(found[1]) > 0
    print("PASS resource-only predelete despite ample disk, exact source unload, post-unlink recovery, byte parity and full proofs", flush=True)

    # Routine migration does not need an expensive proof-phase reservation.
    # Explicit pre-delete debt still authorizes removal before construction;
    # structural success cannot claim that the removed plot is recoverable.
    structural_farm = directory / "structural predelete migration"
    structural_farm.mkdir()
    structural_source = structural_farm / "legacy.plot"
    structural_source.write_bytes(legacy)
    structural_reader = directory / "structural predelete reader"
    (structural_reader / "config").mkdir(parents=True)
    (structural_reader / "config" / "config.yaml").write_text("self_hostname: localhost\nharvester:\n  num_threads: 1\n", encoding="utf-8")
    (structural_reader / "fixture.json").write_text(json.dumps({"roots": [str(structural_farm)]}), encoding="utf-8")
    structural_adapter = ["--chia-root", structural_reader, "--chia-executable", executable]
    structural_inventory = directory / "structural predelete inventory.plan"
    structural_catalog = json.loads(run("plan", "--inventory", structural_farm, *structural_adapter,
                                        "--save-plan", structural_inventory, "--json").stdout)
    structural_profile = json.loads(json.dumps(resource_profile))
    for field in ("verification", "max_verification_us", "verification_cpu_threads"):
        structural_profile["farm_resources"]["native"].pop(field)
    structural_profile_file = directory / "structural without proof grant.json"
    structural_profile_file.write_text(json.dumps(structural_profile), encoding="utf-8")
    structural_credit = structural_catalog["plots"][0]["identity"]["allocated_bytes"]
    structural_review = directory / "structural predelete migration.plan"
    before = snapshot(structural_farm)
    no_credit = json.loads(run("plan", structural_farm, "--replot", structural_inventory, "--harvester", structural_profile_file,
                              *structural_adapter, *options, "--replot-delete-ahead", "off", "--json", code=2).stdout)
    assert not no_credit["feasible"] and snapshot(structural_farm) == before
    planned = json.loads(run("plan", structural_farm, "--replot", structural_inventory, "--harvester", structural_profile_file,
                             *structural_adapter, *options, "--replot-delete-ahead", structural_credit,
                             "--save-plan", structural_review, "--json").stdout)
    assert planned["feasible"] and planned["verification_policy"]["mode"] == "structural"
    assert not planned["batches"][0]["full_proof_required"] and snapshot(structural_farm) == before
    strict_without_grant = json.loads(run("plan", structural_farm, "--replot", structural_inventory, "--harvester", structural_profile_file,
                                          *structural_adapter, *options, "--replot-delete-ahead", structural_credit,
                                          "--replot-verification", "strict", "--json", code=2).stdout)
    assert not strict_without_grant["feasible"] and snapshot(structural_farm) == before
    run("fill", structural_review, "--harvester", structural_profile_file, *structural_adapter, *options, *keys,
        point="replot-source-unlinked", code=86)
    assert planned["batches"][0]["path"] is None
    assert not structural_source.exists() and not list(structural_farm.glob("*.gplot"))
    assert not list(replot_artifacts(structural_farm, planned["job_id"]).glob("stage-*.building"))
    debt_before = snapshot(structural_farm)
    debt_status = json.loads(run("plan", "--status", "--from-plan", structural_review, "--json").stdout)
    assert debt_status["outstanding_predelete_bytes"] == structural_credit and debt_status["active_full_proof_validated"] is None
    assert snapshot(structural_farm) == debt_before, "structural predelete status changed recovery state"
    private_dir = structural_farm / f".xchplot2-retire-{planned['job_id']}"
    parked = directory / "predelete private retirement directory"
    private_dir.rename(parked)
    try:
        refused = run("fill", structural_review, *options, code=2)
        assert not list(structural_farm.glob("*.gplot")), refused
        status = json.loads(run("plan", "--status", "--from-plan", structural_review, "--json", code=2).stdout)
        assert status["journal_digest"] == debt_status["journal_digest"] and status["completed_retirements"] == 0
        assert status["outstanding_predelete_bytes"] == structural_credit
    finally:
        parked.rename(private_dir)
    # This reviewed job has no private review in the destination. Both
    # steps for clearing a job and drive pause must select the same plan.
    scoped = ["--destination", planned["batches"][0]["destination"]]
    run("pause", structural_review, "--policy-only")
    run("pause", structural_review, *scoped, "--policy-only")
    held = json.loads(run("status", structural_review, "--json").stdout)
    drive, job = held["next_safe_action"].split(" then ")
    selected = ["resume", "--from-plan", str(structural_review)]
    assert shlex.split(drive)[-6:] == [*selected, *scoped, "--policy-only"], drive
    assert shlex.split(job)[-3:] == selected, job
    run(*selected, *scoped, "--policy-only")
    run(*selected, "--policy-only")
    # The claim alone requires a replacement, even before stage creation.
    run("drain", structural_review, "--destination", planned["batches"][0]["destination"], "--policy-only")
    run("fill", structural_review, *options, "--pace", "1/day", point="replot-replacement-verified", code=86)
    verified = json.loads(run("plan", "--status", "--from-plan", structural_review, "--json").stdout)
    assert verified["coordinator"]["destinations"][0]["effective_control"] == "draining"
    assert shlex.split(verified["next_safe_action"])[-3:] == ["fill", "--from-plan", str(structural_review)]
    assert verified["active_verified_stage"] and verified["active_full_proof_validated"] is False
    assert verified["active_replacement"]["full_proof_validated"] is False
    run("fill", structural_review, *options)
    structural_complete = json.loads(run("plan", "--status", "--from-plan", structural_review, "--json").stdout)
    assert structural_complete["completed_receipt_chain_verified"] and structural_complete["outstanding_predelete_bytes"] == 0
    assert structural_complete["completed_full_proof_validated_groups"] == 0
    assert structural_complete["completed_outputs"][0]["full_proof_validated"] is False
    structural_final = published_output(structural_review, planned, status=structural_complete)
    assert digest(structural_final) == replacement_hash and private_record(structural_farm, "grow-farm.plan").is_file()
    assert not (structural_farm / "grow-replot.plan").exists() and not (structural_farm / "grow-farm.plan").exists()
    print("PASS default structural migration without a proof grant, explicit predelete interruption/resume and truthful saved evidence", flush=True)

    # A PoS1 OG file can be a source. Only the replacement needs a v2 Plot NFT.
    og_farm = directory / "OG migration"
    og_farm.mkdir()
    og_source = og_farm / "legacy.plot"
    og_source.write_bytes(pos1_source(FARMER)[1])
    og_reader = directory / "OG reader"
    (og_reader / "config").mkdir(parents=True)
    (og_reader / "config" / "config.yaml").write_text("self_hostname: localhost\nharvester:\n  num_threads: 1\n", encoding="utf-8")
    (og_reader / "fixture.json").write_text(json.dumps({"roots": [str(og_farm)], "og_source": True}), encoding="utf-8")
    og_adapter = ["--chia-root", og_reader, "--chia-executable", executable]
    og_inventory = directory / "OG inventory.plan"
    run("plan", "--inventory", og_farm, *og_adapter, "--save-plan", og_inventory, "--json")
    og_review = directory / "OG migration.plan"
    reviewed_og = json.loads(run("plan", og_farm, "--replot", og_inventory, "--harvester", profile_file,
                                *og_adapter, *options, "--save-plan", og_review, "--json").stdout)
    og_execute = ["fill", og_review, "--harvester", profile_file, *og_adapter, *options]
    untouched = snapshot(og_farm)
    refused = run(*og_execute, "-f", FARMER, "--pool-pk", FARMER, "-S", SEED, code=2)
    assert "cannot be used for PoS2 replacements" in refused.stderr and snapshot(og_farm) == untouched
    run(*og_execute, *keys)
    og_final = published_output(og_review, reviewed_og)
    assert not og_source.exists() and header(og_final)[5].startswith(POOL + FARMER)
    proof = run("verify", og_final, "--full", "--trials", 100)
    found = re.search(r"(\d+) full proofs validated", (proof.stdout + proof.stderr).lower())
    assert found and int(found[1]) > 0
    print("PASS refused OG replacement, migrated a PoS1 OG source to a v2 Plot NFT and checked full proofs", flush=True)

    # A real saved pool and embedded CPU executor use the same migration
    # controller. These declared protocol fixtures do not measure farm load.
    cpus = len(os.sched_getaffinity(0))
    if cpus < 4:
        print("SKIP protected compute migration: insufficient inherited CPU lanes for the complete concurrent fixture reservations", flush=True)
        return
    compute_farm = directory / "compute migration"
    compute_farm.mkdir()
    compute_source = compute_farm / "legacy.plot"
    compute_source.write_bytes(legacy)
    compute_reader = directory / "compute reader"
    (compute_reader / "config").mkdir(parents=True)
    (compute_reader / "config" / "config.yaml").write_text("self_hostname: localhost\nharvester:\n  num_threads: 1\n", encoding="utf-8")
    (compute_reader / "fixture.json").write_text(json.dumps({"roots": [str(compute_farm)],
                                                            "plot_public_key": COMPUTE_FARMING_PLOT_KEY}), encoding="utf-8")
    compute_adapter = ["--chia-root", compute_reader, "--chia-executable", executable]
    compute_inventory = directory / "compute inventory.plan"
    compute_catalog = json.loads(run("plan", "--inventory", compute_farm, *compute_adapter,
                                     "--save-plan", compute_inventory, "--json").stdout)
    membership = directory / "migration ' compute é membership"
    run("compute", "create", "--no-start", "--directory", membership, "--name", "protected migration fixture")
    # Leave saved caps unset so command limits can exercise the reviewed
    # physical envelope without additional membership limits.
    run("compute", "configure", "--directory", membership, "--interface", "lo", "--discovery", "off",
        "--offer-backend", "cpu", "--offer-cpus", 0, "--offer-ram", 0, "--max-brokers", 16)
    import ssl
    credentials = membership / "credentials.pem"
    if not credentials.exists():
        credentials = membership / "cert.pem"
    certificate = re.search(r"-----BEGIN CERTIFICATE-----.*?-----END CERTIFICATE-----",
                            credentials.read_text(encoding="utf-8"), re.S).group()
    identity = hashlib.sha256(ssl.PEM_cert_to_DER_cert(certificate)).hexdigest()
    compute_profile = json.loads(json.dumps(profile))
    compute_resources = compute_profile["farm_resources"]
    for resource in compute_resources["resources"]:
        if resource["kind"] == "cpu":
            resource["capacity"] = cpus
    for workload, current in zip(compute_resources["workloads"], compute_catalog["farm_resources"]["workloads"]):
        workload.update(id=current["id"], plot_count=current["plot_count"])
    native = compute_resources["native"]
    native.update(engine="external", max_ram_bytes=2 * ram, max_batch_members=2, max_group_members=2,
                  scratch_resources=disks, construction=demands(2 * ram + 64 * mib, phase_cpu),
                  verification=demands(2 * ram + 64 * mib, phase_cpu),
                  compute_owner_identity=identity, compute_broker_identity=identity, compute_broker_host=compute_catalog["host"])
    native["compute_services"] = demands(192 * mib)
    native["compute_services"][-1].update(resident_units=128 * mib, transient_units=64 * mib)
    native["compute_workers"] = [{"tls_identity": identity, "host": compute_catalog["host"], "gpu_identity": "",
                                  "cpu_threads": 2, "slots": 1, "host_bytes": ram // 2, "gpu_bytes": 0,
                                  "standing_host_bytes": 256 * mib, "standing_gpu_bytes": 0,
                                  "allowed_kinds": ["generate-cpu", "encode"],
                                  "reservation": [{"resource": cpu, "reserved_units": 2, "bounded": True},
                                                  {"resource": memory, "resident_units": 256 * mib,
                                                   "transient_units": ram // 2 - 256 * mib, "bounded": True}]}]
    compute_file = directory / "protected compute profile.json"
    compute_file.write_text(json.dumps(compute_profile), encoding="utf-8")
    compute_options = list(external_options)
    for key, value in (("--compute", "auto"), ("--group-members", 2), ("--max-total-members", 2),
                       ("--batch-members", 2), ("-M", 2 * ram), ("--capacity-bytes", 2 * ram + 256 * mib)):
        compute_options[compute_options.index(key) + 1] = value
    compute_options += ["--compute-directory", membership, "--compute-owner-id", "protected-migration-owner",
                        "--offer-ram", "1G", "--offer-cpus", 2, "--offer-slots", 1,
                        "--offer-backend", "cpu", "--compute-codec-ram", "64M", "--compute-inflight", 1,
                        "--compute-timeout-ms", 120000]
    remote_setup_file = directory / "remote selection.json"
    remote_setup = json.loads(run("plan", compute_farm, "--replot", compute_inventory, "--harvester", compute_file,
                                  *compute_adapter, *options, "--compute", "auto", "--compute-directory", membership,
                                  "--compute-local", "off", "--compute-broker", "127.0.0.1:1",
                                  "--max-vram", "0", "--vram-margin", "128M", "--gpu-trace", "off",
                                  "--save-profile", remote_setup_file, "--json").stdout)
    for field in ("continue_setup_command", "next_command"):
        selected = shlex.split(remote_setup[field])
        assert selected[0] == str(binary)
        for key, value in (("--max-vram", "0"), ("--vram-margin", "128M"), ("--gpu-trace", "off"),
                           ("--compute-directory", str(membership)), ("--compute-local", "off"),
                           ("--compute-broker", "127.0.0.1:1")):
            assert selected[selected.index(key) + 1] == value
    continued = shlex.split(remote_setup["continue_setup_command"])[1:]
    continued[continued.index("--save-profile") + 1] = str(directory / "remote continued.json")
    remote_continued = json.loads(run(*continued, "--json").stdout)
    continued_options = shlex.split(remote_continued["next_command"])
    assert continued_options[continued_options.index("--compute-local") + 1] == "off"
    assert json.loads(remote_setup_file.read_text())["compute_settings"]["options"]["--compute-directory"] == str(membership)
    ordinary = directory / "ordinary shared scheduler"
    ordinary.mkdir()
    # The two-thread offer is a ceiling. Ordinary generation fits it to the
    # job's one shared thread. Reviewed migration has a separate worker grant.
    ordinary_plan = json.loads(run("plan", ordinary, *compute_options, "--json").stdout)
    assert ordinary_plan["feasible"]
    assert not list(ordinary.iterdir()), "ordinary plan preview changed its destination"
    compute_review = directory / "protected compute.plan"
    before = snapshot(compute_farm)
    uncovered_profile = json.loads(json.dumps(compute_profile))
    for field in ("compute_owner_identity", "compute_broker_identity", "compute_broker_host", "compute_services", "compute_workers"):
        uncovered_profile["farm_resources"]["native"].pop(field)
    uncovered_file = directory / "uncovered compute profile.json"
    uncovered_file.write_text(json.dumps(uncovered_profile), encoding="utf-8")
    uncovered = json.loads(run("plan", compute_farm, "--replot", compute_inventory, "--harvester", uncovered_file,
                              *compute_adapter, *compute_options, "--json", code=2).stdout)
    assert not uncovered["feasible"] and any("compute worker has no reviewed physical service reservation" in reason
                                            for reason in uncovered["infeasibility_reasons"])
    assert snapshot(compute_farm) == before
    compute_credit = compute_catalog["plots"][0]["identity"]["allocated_bytes"]
    saved_compute_file = directory / "saved compute selection.json"
    compute_setup = json.loads(run("plan", compute_farm, "--replot", compute_inventory, "--harvester", compute_file,
                                  *compute_adapter, *compute_options, "--reclaim-before-bytes", compute_credit,
                                  "--save-profile", saved_compute_file, "--json").stdout)
    continued = shlex.split(compute_setup["next_command"])[1:]
    assert continued[continued.index("--replot-delete-ahead") + 1] == str(compute_credit)
    continued[continued.index("--save-plan") + 1] = str(compute_review)
    cpu_node = available_cpu_node(run("devices").stdout)
    conflict = run(*continued, "--devices", cpu_node, "--compute-local", "off", "--json", code=2)
    assert "conflicts with selected local devices" in conflict.stderr and not compute_review.exists()
    reviewed_compute = json.loads(run(*continued, "--devices", cpu_node, "--json").stdout)
    assert reviewed_compute["feasible"] and reviewed_compute["native_request"]["compute_enabled"] and snapshot(compute_farm) == before
    assert str(membership) not in compute_review.read_text(), "portable review contains private compute connection settings"
    raised_offer = list(compute_options)
    raised_offer[raised_offer.index("--offer-ram") + 1] = "2G"
    capped = json.loads(run("plan", "--from-plan", compute_review, "--harvester", compute_file,
                           *compute_adapter, *raised_offer, "--json").stdout)
    assert capped["feasible"] and 0 < capped["native_request"]["compute_offer_ram_bytes"] <= native["compute_workers"][0]["host_bytes"]
    assert snapshot(compute_farm) == before, "adaptive compute preview changed its destination"
    huge_offer = list(compute_options)
    huge_offer[huge_offer.index("--offer-cpus") + 1] = 1025
    refused_huge = run("fill", compute_review, "--harvester", compute_file, *compute_adapter, *huge_offer, *keys, code=2)
    assert "--offer-cpus must be between 0 and 1024" in refused_huge.stdout + refused_huge.stderr
    assert snapshot(compute_farm) == before and not private_record(compute_farm, "grow-replot.plan").exists()
    bad_offer = list(compute_options)
    bad_offer[bad_offer.index("--offer-ram") + 1] = "128M"
    refusal = run("fill", compute_review, "--harvester", compute_file, *compute_adapter, *bad_offer, *keys, code=2)
    assert "infeasible under the current execution binding" in refusal.stdout + refusal.stderr
    assert snapshot(compute_farm) == before and not private_record(compute_farm, "grow-replot.plan").exists(), "bad local offer claimed a source before executor admission"
    execute = shlex.split(reviewed_compute["next_command"])[1:]
    assert execute[execute.index("--devices") + 1] == cpu_node
    assert "--replot-delete-ahead" not in execute and "--reclaim-before-bytes" not in execute
    run(*execute, *keys, point="replot-local-bindings-durable", code=86)
    assert not private_record(compute_farm, "grow-replot.plan").exists()
    replot_artifacts(compute_farm, reviewed_compute["job_id"]).joinpath("local-bindings").unlink()
    run(*execute, *keys, point="replot-local-bindings-durable", code=86)
    unrelated = private_record(compute_farm, "unrelated")
    unrelated.write_text("preserve unrelated bookkeeping", encoding="utf-8")
    stopped = snapshot(compute_farm)
    resume_compute = ["fill", compute_review]
    if not durable_root:
        # Without export handles the portable review cannot restore its scratch paths.
        resume_compute += ["--temp-dir", external_scratch, "--destination-temp", "on"]
    refusal = run(*resume_compute, *keys, code=2)
    assert "unrelated bookkeeping" in refusal.stdout + refusal.stderr, refusal.stdout + refusal.stderr
    assert snapshot(compute_farm) == stopped
    unrelated.unlink()
    run(*resume_compute, *keys, point="replot-journal-all-staged", code=86)
    # Resume from the private local binding with neither the reusable profile
    # nor any compute flags, even though enrollment is outside the default path.
    run(*resume_compute, "--devices", cpu_node, point="replot-replacement-verified", code=86)
    run(*resume_compute)
    compute_final = published_output(compute_review, reviewed_compute)
    assert not compute_source.exists() and header(compute_final)[3] == 2
    proof = run("verify", compute_final, "--full", "--trials", 100)
    found = re.search(r"(\d+) full proofs validated", (proof.stdout + proof.stderr).lower())
    assert found and int(found[1]) > 0
    if reference:
        group, k, strength, count, meta, memo = header(compute_final)
        raw_directory = directory / "compute reference fragments"
        raw_directory.mkdir()
        raw = []
        for index in range(count):
            path = raw_directory / f"{index}.plot2"
            run("test", k, group, strength, index, meta, "--raw", "-m", memo, "-o", raw_directory, "-N", path.name)
            raw.append(path)
        inputs = raw_directory / "group.inputs"
        inputs.write_text(f"{k} {strength} {meta} {group} {memo}\n" +
                          "".join(json.dumps(str(path), ensure_ascii=False) + "\n" for path in raw), encoding="utf-8")
        canonical = raw_directory / "canonical.gplot"
        comparison = subprocess.run([str(reference), "assemble-only", str(inputs), str(canonical), "512"],
                                    capture_output=True, text=True, encoding="utf-8", timeout=180)
        assert comparison.returncode == 0, (comparison.stdout, comparison.stderr)
        assert digest(canonical) == digest(compute_final), "protected compute migration differs from the independent assembler"
    print("PASS saved-pool protected migration, adaptive offer caps, complete worker reservations, preclaim refusal, owner-key recovery, real multi-member contributions and full proofs", flush=True)
    # The same enrolled service also needs no manual graph or codec estimate
    # when starting an automatic job with the default execution limits.
    automatic_compute = directory / "automatic compute migration"
    automatic_compute.mkdir()
    (automatic_compute / "legacy.plot").write_bytes(legacy)
    (compute_reader / "fixture.json").write_text(json.dumps({"roots": [str(automatic_compute)],
                                                            "plot_public_key": COMPUTE_FARMING_PLOT_KEY}), encoding="utf-8")
    (compute_reader / "config/config.yaml").write_text(
        "self_hostname: localhost\nharvester:\n  num_threads: 1\n  plot_directories:\n  - " +
        json.dumps(str(automatic_compute)) + "\n", encoding="utf-8")
    automatic_options = [automatic_compute, "--replot", *compute_adapter, "-k", 18,
                         "--group-members", 1, "--max-total-members", 1, "--max-groups", 1, "--headroom-bytes", 0,
                         "--compute-directory", membership, "--offer-backend", "cpu",
                         "--compute-owner-id", "protected-migration-owner"]
    automatic_preview = json.loads(run("plan", *automatic_options, "--json").stdout)
    assert automatic_preview["resource_policy"] == "adaptive" and automatic_preview["feasible"], automatic_preview
    automatic_file = directory / "automatic compute profile.json"
    automatic_setup = json.loads(run("plan", *automatic_options, "--save-profile", automatic_file, "--json").stdout)
    assert not automatic_setup["resource_preparation"]["missing"], automatic_setup["resource_preparation"]
    run("fill", *automatic_options, *keys, point="replot-job-prepared", code=86)
    run("fill", automatic_compute, "--devices", cpu_node)
    automatic_output, = automatic_compute.glob("*.gplot")
    assert not (automatic_compute / "legacy.plot").exists()
    run("verify", automatic_output, "--full", "--trials", 100)
    print("PASS automatic enrolled-compute setup, default limits, saved selections and full proofs", flush=True)

    fresh = directory / "first replot"
    fresh.mkdir()
    old = fresh / "legacy.plot"
    old.write_bytes(legacy)
    (compute_reader / "fixture.json").write_text(json.dumps({"roots": [str(fresh)],
                                                            "plot_public_key": FARMING_PLOT_KEY}), encoding="utf-8")
    (compute_reader / "config/config.yaml").write_text(
        "self_hostname: localhost\nharvester:\n  num_threads: 1\n  plot_directories:\n  - " +
        json.dumps(str(fresh)) + "\n", encoding="utf-8")
    enrollment = directory / "first replot pool"
    fresh_options = ["--replot", *compute_adapter, "-k", 18, "--group-members", 1, "--max-total-members", 1,
                     "--max-groups", 1, "--headroom-bytes", 0, "--compute-directory", enrollment]
    for extra, shared in (([], True), (["--compute", "off"], False), (["--replot-verification", "structural"], False)):
        preview = json.loads(run("plan", *fresh_options, *extra, "--json").stdout)
        assert preview["feasible"] and preview["automatic_replot_pool"] == shared, preview
        loss = preview["projection"]["worker_loss"]
        assert loss["local_generation"] and not loss["remote_broker"], loss
        assert loss["reviewed_generation_hosts"] == (None if shared else 1), loss
        assert ("local CPU" in loss["description"]) == shared
        assert preview["verification_policy"]["mode"] == ("strict" if shared else "structural")
        assert not enrollment.exists() and old.read_bytes() == legacy
    run("fill", *fresh_options, *keys, point="replot-job-prepared", code=86)
    assert enrollment.is_dir() and old.read_bytes() == legacy
    shared = run("fill", fresh, point="replot-journal-all-staged", code=86)
    assert "xchplot2 compute join" in shared.stderr, shared.stderr
    # Resume after losing the broker. Keep the proof schedule and local
    # plot identity even though this execution uses no worker reservations.
    enrollment.rename(directory / "disconnected pool")
    run("fill", fresh, "--compute", "off")
    replacement, = fresh.glob("*.gplot")
    assert not old.exists()
    run("verify", replacement, "--full", "--trials", 100)
    print("PASS first replot offers a pool, preserves local identity and resumes with proof checks", flush=True)

    # After the final receipt, handoff and a later restore still need the
    # reviewed reader and farmer. Neither needs the generation pool.
    enrollment = directory / "completed replot pool"
    limits = ["-M", "2G", "--workers", 1, "--batch-members", 1, "--window-bytes", "64K",
              "--checkpoint-bytes", "64K", "--construction", "incremental", "--destination-temp", "off"]
    pooled, registry, start = replot_cursor_fixture(
        directory, legacy, executable, ["-k", 18, "--group-members", 1, "--headroom-bytes", 0,
                                        "--compute-directory", enrollment, *limits], "completed replot", groups=1)
    registry.write_text(json.dumps({"roots": [str(pooled)]}), encoding="utf-8")
    run(*start, point="replot-job-prepared", code=86)
    run("compute", "configure", "--directory", enrollment, "--interface", "lo", "--discovery", "off")
    shared = run("fill", pooled, *limits, point="replot-replacements-complete", code=86)
    assert "xchplot2 compute join" in shared.stderr and not (pooled / "legacy.plot").exists(), shared.stderr
    output, = pooled.glob("*.gplot")
    review = private_record(pooled, "grow-replot.review")
    enrollment.rename(directory / "retired replot pool")
    run("fill", "--from-plan", review, point="replot-handoff-one-published", code=86)
    # The new revision says complete even before its final replicas have
    # been published. Neither entry point should switch to ordinary fill yet.
    run("fill", pooled, point="replot-journal-all-staged:2", code=86)
    for selector in ([pooled], ["--from-plan", review]):
        pending = json.loads(run("status", *selector, "--inspect", "--json").stdout)
        assert pending["durable_phase"] == "complete" and pending["replica_publication_pending"]
        assert pending["controller_recovery"]["status"] == "migration"
        assert pending["diagnosis"]["status"] == "publication-pending" and pending["diagnosis"]["blocking"]
        resume = shlex.split(pending["next_safe_action"])[-3:]
        assert resume == ["fill", "--from-plan", str(review)], pending["next_safe_action"]
    # Restart from the controller while the destination's final revision
    # is offline. No later phase change will reconcile it automatically.
    controller = Path(pending["controller_authority"]["directory"])
    controller_review = private_record(controller, "grow-replot.review")
    saved_drive = pooled.rename(directory / "completed drive offline")
    assert private_record(saved_drive, "grow-replot.plan.next").exists()
    handoff_log = directory / "handoff reconnect.log"
    with handoff_log.open("w", encoding="utf-8") as log:
        process = subprocess.Popen(command("fill", "--from-plan", controller_review), stdout=log, stderr=log)
        try:
            until = time.monotonic() + 60
            while True:
                assert process.poll() is None, handoff_log.read_text(encoding="utf-8")
                current = poll_replot_status(run, "--from-plan", controller_review, code=2)
                if current["journal_snapshot_consistent"] and current["coordinator"]["wait_reason"] == "waiting-handoff-drives":
                    break
                assert time.monotonic() < until, current
                time.sleep(0.2)
            saved_drive.rename(pooled)
            assert process.wait(timeout=100) == 0, handoff_log.read_text(encoding="utf-8")
        finally:
            if process.poll() is None:
                process.kill()
                process.wait(timeout=30)
    assert not private_record(pooled, "grow-replot.plan.next").exists()
    assert not enrollment.exists()
    manifest = private_record(pooled, "grow-farm.plan")
    saved = review.read_bytes(), manifest.read_bytes()
    backup = output.rename(directory / "pooled migration backup")
    shutil.copy2(backup, output)
    pending = json.loads(run("status", pooled, "--inspect", "--json", code=2).stdout)
    assert pending["diagnosis"]["status"] == "restore-confirmation-pending"
    resume = shlex.split(pending["next_safe_action"])[-3:]
    assert resume == ["fill", "--from-plan", str(review)]
    run(*resume)
    confirmed = json.loads(run("status", pooled, "--json", "--live", "--timeout-ms", 30000).stdout)
    assert confirmed["compute"]["diagnosis"]["status"] == "not-needed", confirmed["compute"]
    assert confirmed["diagnosis"]["status"] == "migration-complete" and confirmed["completed_receipt_chain_verified"]
    assert confirmed["journal_digest"] == pending["journal_digest"]
    assert confirmed["completed_outputs"][0]["current_native_observation"] == "matching-confirmed-restore"
    assert not enrollment.exists() and saved == (review.read_bytes(), manifest.read_bytes()) and digest(output) == digest(backup)
    print("PASS restored a completed migration after losing its generation pool", flush=True)


def check_compute(binary, root):
    # Reuse the established TLS and process lifecycle fixtures.
    import importlib.util
    spec = importlib.util.spec_from_file_location("group_pool_test", Path(__file__).with_name("group-pool-test.py"))
    pool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pool)
    ca, identities = pool.certificates(root / "tls")
    broker_port, worker_port = pool.port(), pool.port()
    endpoint, worker_endpoint = f"127.0.0.1:{broker_port}", f"127.0.0.1:{worker_port}"
    processes = []

    def verify(path, trials):
        result = pool.run([binary, "verify", path, "--full", "--trials", trials, "--config", os.devnull])
        proof = re.search(r"(\d+) full proofs validated", (result.stdout + result.stderr).lower())
        assert proof and int(proof[1]) > 0

    def start(args, name, *, separate_stdout=False):
        process = pool.Process([binary, *args, "--config", os.devnull], root / (name + ".log"),
                               separate_stdout=separate_stdout)
        processes.append(process)
        return process

    try:
        cert, key = identities["broker"]
        broker = start(["compute", "broker", "--listen", endpoint, "--tls-ca", ca,
                        "--tls-cert", cert, "--tls-key", key], "broker")
        pool.wait_listener(broker, broker_port)
        cert, key = identities["worker-a"]
        worker = start(["compute", "join", "--broker", endpoint, "--listen", worker_endpoint,
                        "--advertise", worker_endpoint, "--ca", ca, "--cert", cert, "--key", key,
                        "--offer-cpus", 2, "--offer-slots", 2, "--offer-ram", 1024 * 1024 * 1024,
                        "--generation-threads", 1, "--offer-backend", "cpu"], "worker")
        pool.wait_listener(worker, worker_port)
        common = ["plot", "-k", 18, "-n", 1, "-f", FARMER, "--pool-ph", POOL,
                  "--group-members", 3, "--backend", "cpu", "--max-host-ram", "512M", "--workers", 2,
                  "--window-bytes", "64K", "--checkpoint-bytes", "64K", "--quiet"]
        staged = [*common, "--construction", "staged", "--batch-members", 2]
        owners = []
        for owner in ("owner-a", "owner-b"):
            cert, key = identities[owner]
            network = ["--compute-broker", endpoint, "--compute-owner-id", owner,
                       "--compute-ca", ca, "--compute-cert", cert, "--compute-key", key,
                       "--compute-inflight", 2, "--compute-codec-ram", 0, "--compute-timeout-ms", 120000]
            owners.append((owner, network, start([*staged, "-S", SEED, "-o", root / owner, *network], owner, separate_stdout=True)))
        paths = []
        for owner, network, process in owners:
            path = Path(process.finish().strip())
            assert path.is_file() and header(path)[3] == 3
            paths.append(path)
            scoped = hashlib.sha256(b"xchplot2-pool-storage-owner-v1" + bytes.fromhex(SEED) + owner.encode()).hexdigest()
            result = pool.run([binary, *staged, "-S", scoped, "-o", root / (owner + "-local"), "--config", os.devnull])
            local = Path(result.stdout.strip())
            assert digest(local) == digest(path), "remote group differs from local construction"
            verify(path, 100)
        assert header(paths[0])[0] != header(paths[1])[0], "owners reused a group identity"
        print("PASS two simultaneous plotting owners share one compute worker, byte parity and full proofs", flush=True)
        fresh = [binary, *common, "--construction", "incremental", "--batch-members", 3,
                 "-S", SEED, "-o", root / "remote recovered", *network, "--config", os.devnull]
        pool.run(fresh, point="direct-committed", code=86)
        recovered = Path(pool.run([*fresh, "--resume"]).stdout.strip())
        assert digest(recovered) == digest(local), "recovered packed batch differs from local construction"
        print("PASS interrupted packed compute batch recovers to the ordinary group bytes", flush=True)
        baseline, destination, scratch = (root / name for name in ("capacity reference", "remote capacity", "remote scratch"))
        for directory in (baseline, destination, scratch):
            directory.mkdir()
        options = ["-k", 22, "-f", FARMER, "--pool-ph", POOL, "--group-members", 1, "--leave-free", 0,
                   "--construction", "external", "--temp-dir", scratch, "--temp-capacity-bytes", "128M",
                   "--window-bytes", "64K", "--checkpoint-bytes", "64K", "-M", "1G", "-j", 2,
                   "--backend", "cpu", "--json", "--config", os.devnull]
        pool.run([binary, "fill", "--directory-only", baseline, *options, "--seed", scoped, "--compute", "off",
                  "--capacity-bytes", "64M", "--max-groups", 1, "--max-total-members", 1])
        reference, = baseline.rglob("*.gplot")
        result = pool.run([binary, "fill", "--directory-only", destination, *options, "--seed", SEED, *network, "--compute-local", "off",
                           "--capacity-bytes", reference.stat().st_size * 3 // 2, "--max-groups", 2, "--max-total-members", 2])
        report = json.loads(result.stdout.splitlines()[-1])
        assert report["members"] == report["generated_members"] == report["pool_partial_capacity_probes"] == 1, report
        plot, = destination.rglob("*.gplot")
        assert digest(plot) == digest(reference)
        print("PASS remote capacity probes preserve the published prefix across group rollover", flush=True)
        # A remote worker can fill the next group's RAM pocket while the only
        # destination is writing. The default scratch policy still grants each
        # output; incremental assembly does not use the scratch it permits.
        series = ["--directory-only", "-k", 22, "-f", FARMER, "--pool-ph", POOL, "--seed", SEED,
                  "--group-members", 1,
                  "--batch-members", 1, "--leave-free", 0, "--max-groups", 3, "--max-total-members", 3,
                  "--capacity-bytes", "192M", "--construction", "incremental",
                  "--window-bytes", "64K", "--checkpoint-bytes", "64K", "-M", "1G", "-j", 2,
                  "--compute-output", "packed", "--backend", "cpu", "--compute-local", "off", *network,
                  "--json", "--config", os.devnull]
        def intervals(log, phase):
            return [(int(begin), int(end)) for begin, end in
                    re.findall(r"phase=" + phase + r" [^\n]*?begin_ns=(\d+) end_ns=(\d+)", log)]

        mixed_series = series.copy()
        local_option = mixed_series.index("--compute-local")
        del mixed_series[local_option:local_option + 2]
        mixed_series[mixed_series.index("-M") + 1] = "1536M"
        mixed_series += ["--offer-ram", "512M", "--offer-cpus", 1]
        hashes = []
        for name, command in (("serial", [*series, "--generation-overlap", "off"]),
                              ("overlap", series), ("mixed", mixed_series)):
            target = root / ("ram-series-" + name)
            target.mkdir()
            process = pool.Process([binary, "fill", target, *command, "--phase-timing", "on"], root / (target.name + ".log"))
            processes.append(process)
            log = process.finish()
            report = json.loads(log.splitlines()[-1])
            assert report["members"] == report["generated_members"] == report["pool_packed_members"] == 3
            assert report["peak_active_destinations"] == report["writer_groups"] == 1
            if name != "mixed":
                # Two slots on this one remote worker still share its delivery path.
                assert "phase=future_packed_grant " not in log, log
            paths = list(target.rglob("*.gplot"))
            assert len(paths) == 3
            hashes.append({header(path): digest(path) for path in paths})
            assert len(hashes[-1]) == len(paths)
            writes, publications, receives = (intervals(log, phase) for phase in ("fresh_payload", "publish", "ram_successor_receive"))
            assert len(writes) == len(publications) == 3
            assert all(writes[i][1] <= publications[i][0] <= publications[i][1] <= writes[i + 1][0] for i in range(2))
            if name != "serial":
                mixed = name == "mixed"
                grants = re.findall(r"phase=ram_successor_grant owner=0 group_id=\w+ members=1 scratch_pool=1[^\n]*"
                                    rf"immediate_remote={int(mixed)}\b", log)
                assert len(grants) == len(receives), log
                if mixed:
                    assert 0 < report["pool_offered_ram_bytes"] <= 512 << 20, report
                    assert report["generation_overlap_members"] <= len(receives), report
                else:
                    assert grants and report["generation_overlap_members"] == len(receives), log
                    rollover_sizes = [int(value) for value in re.findall(r"phase=ram_successor_grant [^\n]*?output_bytes=(\d+)", log)]
                if report["generation_overlap_members"]:
                    assert any(start <= receiving < end for start, end in writes for receiving, _ in receives)
                assert report["peak_modeled_bytes"] <= (1536 if mixed else 1024) << 20 and report["scratch_peak_bytes"] == 0
                for path in paths:
                    verify(path, 100)
            else:
                assert not receives and not report["generation_overlap_members"]
        assert hashes[0] == hashes[1] == hashes[2], "prefetched RAM successors differ from ordinary publication"
        print("PASS default scratch policy and mixed compute preserve ordered byte-identical RAM rollover", flush=True)
        if sys.platform == "linux":
            import resource
            target = root / "ram-series-file-limit"
            target.mkdir()
            # Either file fits on its own. Charging the predecessor to the
            # successor's single-file ceiling would forbid all overlap.
            ceiling = max(rollover_sizes) + 4096
            command = [binary, "fill", target, *series, "--destination-temp", "off", "--phase-timing", "on"]
            result = subprocess.run([str(arg) for arg in command], capture_output=True, text=True, timeout=180,
                                    preexec_fn=lambda: resource.setrlimit(resource.RLIMIT_FSIZE, (ceiling, ceiling)))
            assert result.returncode == 0, result.stderr
            report = json.loads(result.stdout.splitlines()[-1])
            assert report["generation_overlap_members"] and report["new_durable_members"] == 3, report
            assert {header(path): digest(path) for path in target.glob("*.gplot")} == hashes[0]
        peers = [root / ("ram-peer-" + str(i)) for i in range(2)]
        for peer in peers:
            peer.mkdir()
        reference_peers = [root / ("ram-peer-reference-" + str(i)) for i in range(2)]
        for peer in reference_peers:
            peer.mkdir()
        no_scratch = [*series, "--destination-temp", "off"]
        pool.run([binary, "fill", *reference_peers, *no_scratch, "--generation-overlap", "off"])
        process = pool.Process([binary, "fill", *peers, *no_scratch, "--phase-timing", "on"], root / "ram-peers.log")
        processes.append(process)
        log = process.finish()
        report = json.loads(log.splitlines()[-1])
        assert report["members"] == report["generated_members"] == report["pool_packed_members"] == 6
        assert report["peak_modeled_bytes"] <= 1 << 30 and report["scratch_peak_bytes"] == 0
        # The fixture's two directories share one physical writer. Both ready
        # lanes must have a foreground grant before either gets its next group.
        assert report["destinations"] == report["peak_active_destinations"] == 2 and report["writer_groups"] == 1
        grants = [row for row in log.splitlines() if row.startswith("[grow-controller-timing] phase=grant ")]
        assert len(grants) == 6 and all(any(peer.name in row for row in grants[:2]) for peer in peers)
        writes, publications = [], []
        for peer, reference_peer in zip(peers, reference_peers):
            lane = "\n".join(row for row in log.splitlines() if peer.name in row)
            writes.append(intervals(lane, "fresh_payload"))
            publications.append(intervals(lane, "publish"))
            assert len(writes[-1]) == len(publications[-1]) == 3
            assert all(writes[-1][i][1] <= publications[-1][i][0] <= publications[-1][i][1] <= writes[-1][i + 1][0]
                       for i in range(2))
            outputs = sorted(peer.glob("*.gplot"), key=header)
            ordinary = sorted(reference_peer.glob("*.gplot"), key=header)
            assert len(outputs) == len(ordinary) == 3
            for path, reference_path in zip(outputs, ordinary):
                assert digest(path) == digest(reference_path)
                verify(path, 100)
        # A fast writer may have no measured service left when the other lane
        # relinquishes its receive slot. Any optional input still belongs to
        # the interval between the start of its predecessor and its own write.
        receives = re.findall(r"phase=ram_successor_receive owner=(\d+) begin_ns=(\d+) end_ns=(\d+)", log)
        assert report["generation_overlap_members"] == len(receives)
        for owner, begin, end in receives:
            assert int(owner) < len(peers)
            lane = writes[int(owner)]
            assert any(lane[i][0] <= int(begin) < int(end) <= lane[i + 1][0] for i in range(len(lane) - 1))
        # With task storage bounded by the codec window, 120 MiB holds the
        # writer and one successor. At 96 MiB the same files must run serially.
        for budget, expected in ((120, 1), (96, 0)):
            limited = root / f"ram-limited-{budget}"
            limited.mkdir()
            result = pool.run([binary, "fill", limited, *series, "-M", f"{budget}M",
                               "--max-groups", 2, "--max-total-members", 2])
            report = json.loads(result.stdout.splitlines()[-1])
            assert report["members"] == report["generated_members"] == report["new_durable_members"] == 2
            assert report["peak_modeled_bytes"] <= budget << 20 and report["scratch_peak_bytes"] == 0, report
            assert report["generation_overlap_batches"] == report["generation_overlap_members"] == expected, report
            files = {header(path): digest(path) for path in limited.glob("*.gplot")}
            assert len(files) == 2 and files.items() <= hashes[0].items()
        print("PASS ready peer priority, ordered RAM successors on busy lanes and constrained-RAM fallback", flush=True)
        wide = common.copy()
        wide[wide.index("--group-members") + 1] = 65
        wide[wide.index("--max-host-ram") + 1] = "1G"
        wide[wide.index("--window-bytes") + 1] = "1M"
        wide[wide.index("--checkpoint-bytes") + 1] = "32M"
        path = Path(pool.run([binary, *wide, "--construction", "external", "--temp-dir", scratch,
                              "--batch-members", 65, "-S", SEED, "-o", root / "wide contributions",
                              *network, "--compute-local", "off", "--config", os.devnull], timeout=360).stdout.strip())
        assert header(path)[3] == 65
        verify(path, 16)
        print("PASS external compute groups spanning the contribution run limit", flush=True)
    except Exception:
        # A plotting owner's timeout alone cannot distinguish an idle worker,
        # a failed broker and a delivery that stalled after admission.
        for name in ("broker", "worker"):
            path = root / (name + ".log")
            if path.is_file():
                print(f"Direct compute {name}:\n" + path.read_text(encoding="utf-8", errors="replace")[-4096:],
                      file=sys.stderr, flush=True)
        raise
    finally:
        for process in reversed(processes):
            process.stop()


def check_automatic_compute(binary, root, worker_binary=None):
    """Saved membership, embedded brokers, discovery and shared executors."""
    import socket

    directory = root / "automatic-compute"
    directory.mkdir()
    states = {name: directory / name for name in ("first", "second", "worker")}
    processes = []
    counter = 0

    def command(name, *args):
        program = worker_binary if name == "worker" and worker_binary else binary
        return [str(program), *map(str, args), "--config", os.devnull]

    def environment(name):
        env = dict(os.environ)
        env["XDG_CONFIG_HOME"] = str(states[name])
        env.pop("XCHPLOT2_GROW_FAILPOINT", None)
        return env

    def run(name, *args, code=0):
        nonlocal counter
        result = subprocess.run(command(name, *args), env=environment(name), capture_output=True, text=True, encoding="utf-8", timeout=180)
        counter += 1
        (directory / f"{counter:03d}.log").write_text(result.stdout + result.stderr, encoding="utf-8")
        assert result.returncode == code, (args, result.returncode, result.stdout, result.stderr)
        assert "PRIVATE KEY" not in result.stdout + result.stderr
        return result

    def start(name, label, *args):
        path = directory / (label + ".log")
        stream = path.open("w")
        process = subprocess.Popen(command(name, *args), env=environment(name), stdout=stream, stderr=subprocess.STDOUT)
        processes.append((process, stream, path))
        return process, path

    def finish(process, path, service=None):
        deadline = time.monotonic() + 180
        while process.poll() is None:
            if service:
                required, log = service
                assert required.poll() is None, log.read_text(encoding="utf-8")
            if time.monotonic() >= deadline:
                raise subprocess.TimeoutExpired(process.args, 180)
            time.sleep(0.1)
        result = process.returncode
        output = path.read_text(encoding="utf-8")
        assert result == 0, (result, output)
        paths = [Path(line) for line in output.splitlines() if line.endswith(".gplot")]
        assert paths and all(p.is_file() for p in paths), output
        return paths

    def stop(process):
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=10)

    keys = ["-f", FARMER, "--pool-ph", POOL]
    limits = ["--devices", "cpu", "--max-host-ram", "1G", "--workers", 2,
              "--window-bytes", "64K", "--checkpoint-bytes", "64K",
              "--compute-timeout-ms", 60000, "--quiet"]
    plot = ["plot", "-k", 18, *keys, *limits]
    try:
        run("first", "compute", "create", "--no-start", "--name", "storage A")
        for name in ("second", "worker"):
            invitation = directory / (name + ".invite")
            run("first", "compute", "invite", invitation, "--name", name)
            if name == "second":
                run(name, "compute", "plotting", "add-pool", "--invitation", invitation)
            if os.name != "nt":
                assert invitation.stat().st_mode & 0o777 == 0o600
        for name in ("first", "second"):
            run(name, "compute", "configure", "--interface", "lo", "--offer-backend", "cpu",
                "--offer-cpus", 1, "--offer-ram", "512M")
        # A saved listener must also work when concurrent jobs share one executor.
        with socket.socket() as port_socket:
            port_socket.bind(("127.0.0.1", 0))
            worker_port = port_socket.getsockname()[1]
        run("first", "compute", "configure", "--worker-port", worker_port)
        refused = run("second", "compute", "join", "--max-brokers", 128, code=1)
        assert "reduce --max-brokers or increase --offer-ram" in refused.stderr, refused
        subscription = json.loads(run("second", "compute", "status", "--json").stdout)
        assert subscription["plotting_source"] and subscription["defaults"]["broker"] == "auto"
        preview = directory / "preview"
        preview.mkdir()
        before = {name: snapshot(state) for name, state in states.items()}
        automatic_profile = directory / "harvester.json"
        exported = run("first", "plan", "--save-profile", automatic_profile, "-M", "16M", "--quiet")
        assert automatic_profile.is_file() and not exported.stdout and not exported.stderr
        assert all(snapshot(states[name]) == saved for name, saved in before.items()), "profile export changed compute settings"
        plan_options = [preview, "-k", 18, "--group-members", 2, "--max-total-members", 3,
                        "--capacity-bytes", "64M", "--headroom-bytes", 0, *limits, "--json"]
        plan = run("first", "plan", *plan_options)
        dry_fill = run("first", "fill", *plan_options, "--plan-only")
        assert json.loads(plan.stdout) == json.loads(dry_fill.stdout)
        assert not plan.stderr and not dry_fill.stderr
        assert not list(preview.iterdir()) and all(snapshot(states[name]) == saved for name, saved in before.items())
        automatic_review = directory / "automatic.plan"
        run("first", "plan", *plan_options, "--save-plan", automatic_review)
        assert automatic_review.is_file() and not list(preview.iterdir())
        assert all(snapshot(states[name]) == saved for name, saved in before.items()), "saved review started compute services"

        # No worker or dedicated broker is running: a normal plot still works.
        made = run("first", *plot, "--max-host-ram", "512M", "--checkpoint-bytes", "auto",
                   "-S", SEED, "-o", directory / "local")
        output = Path(made.stdout.strip())
        assert output.is_file() and header(output)[3] == 1
        check_quiet_plot_warning(made, "plot")
        profile = (states["first"] / "xchplot2/compute/profile").read_text(encoding="utf-8").splitlines()
        node = shlex.split(profile[1])[1]
        scoped = hashlib.sha256(b"xchplot2-pool-storage-owner-v1" + bytes.fromhex(SEED) + node.encode()).hexdigest()
        local = Path(run("first", *plot, "--compute", "off", "-S", scoped, "-o", directory / "reference").stdout.strip())
        assert digest(local) == digest(output), "automatic local executor changed plot bytes"
        # With no construction options, enrollment alone must still select shared plotting.
        for count, name in (([], "implicit"), (["--group-members", 1], "explicit")):
            single = directory / name
            enrolled = run("first", "plot", "-k", 18, *keys, *count, "--devices", "cpu", "-M", "1G",
                           "-S", SEED, "-o", single, "--quiet")
            assert digest(Path(enrolled.stdout.strip())) == digest(local)
            job, = single.glob("xchplot2-job-*.tsv")
            assert " gplot-v2-grouped " in job.read_text(encoding="utf-8")
        run("first", "grow", output, "--max-members", 3, *limits)
        assert header(output)[3] == 3
        run("first", "verify", output, "--full", "--trials", 100)
        filled = run("first", "fill", "--from-plan", automatic_review, *keys, "-S", SEED, *limits)
        fill_paths = [Path(line) for line in filled.stdout.splitlines() if line.endswith(".gplot")]
        assert len(fill_paths) == 2 and sum(header(path)[3] for path in fill_paths) == 3, filled
        print("PASS saved enrollment, read-only plans and automatic local plot/fill/grow", flush=True)

        # Both storage machines broker their own work; a worker can arrive later.
        jobs = [start(name, name + "-remote", *plot, "--group-members", 3, "-S", SEED,
                      "--compute-local", "off", "-o", directory / (name + "-remote"))
                for name in ("first", "second")]
        time.sleep(0.5)
        assert all(process.poll() is None for process, _ in jobs), [path.read_text(encoding="utf-8") for _, path in jobs]
        worker, worker_log = start("worker", "shared-worker", "compute", "join", directory / "worker.invite",
                                   "--interface", "lo", "--offer-backend", "cpu", "--offer-cpus", 1,
                                   "--offer-ram", "512M", "--max-brokers", 16, "--worker-port", 0)
        remote_paths = [finish(process, path, (worker, worker_log))[0] for process, path in jobs]
        assert all(header(path)[3] == 3 for path in remote_paths)
        assert header(remote_paths[0])[0] != header(remote_paths[1])[0]
        assert worker.poll() is None, worker_log.read_text(encoding="utf-8")
        for path in remote_paths:
            run("first", "verify", path, "--full", "--trials", 100)
        remote = run("first", *plot, "--group-members", 1, "--compute-local", "off",
                     "-S", SEED, "-o", directory / "remote single")
        assert digest(Path(remote.stdout.strip())) == digest(local)
        print("PASS worker arrival and one worker shared by two automatic brokers", flush=True)

        mixed = directory / "mixed local and enrolled fill"
        mixed.mkdir()
        mixed_plan = directory / "mixed.plan"
        cpu_node = available_cpu_node(run("first", "devices").stdout)
        mixed_limits = list(limits)
        mixed_limits[mixed_limits.index("--devices") + 1] = cpu_node
        review = run("first", "plan", mixed, *plan_options[1:], "--devices", cpu_node, "--save-plan", mixed_plan)
        assert json.loads(review.stdout)["devices_requested"] == cpu_node and not list(mixed.iterdir())
        made = run("first", "fill", "--from-plan", mixed_plan, *keys, "-S", SEED, *mixed_limits)
        mixed_paths = [Path(line) for line in made.stdout.splitlines() if line.endswith(".gplot")]
        assert sorted(map(digest, mixed_paths)) == sorted(map(digest, fill_paths))
        print("PASS selected local NUMA and enrolled worker fill with matching CPU bytes", flush=True)

        # A saved dedicated broker replaces the per-job broker.
        with socket.socket() as port_socket:
            port_socket.bind(("127.0.0.1", 0))
            port = port_socket.getsockname()[1]
        broker, broker_log = start("first", "dedicated-broker", "compute", "broker", "--listen", f"127.0.0.1:{port}")
        # A remote-only owner with a dedicated broker needs no LAN discovery.
        run("second", "compute", "configure", "--broker", f"127.0.0.1:{port}",
            "--interface", f"xch-no-if-{port}")
        result = run("second", *plot, "--compute-local", "off", "-o", directory / "dedicated", "--no-quiet", "-v")
        assert "Using broker 127.0.0.1:" in result.stderr and "Automatic broker" not in result.stderr
        assert "LAN discovery" not in result.stderr, result.stderr
        run("second", "compute", "configure", "--interface", "lo")
        assert Path(result.stdout.strip()).is_file()
        assert broker.poll() is None, broker_log.read_text(encoding="utf-8")
        # A worker can return packed members when its live grant cannot admit
        # a whole encoded group. The forecast must credit the output it delivered.
        output_limits = [*limits, "--no-quiet", "--json", "-k", 18, "--construction", "incremental",
                         "--compute-local", "off", "--group-members", 2, "--max-total-members", 2,
                         "--max-groups", 1, "--capacity-bytes", "32M", "--leave-free", 0]
        samples = {"packed": 0, "encoded": 0}
        hashes = []
        for form in ("packed", "encoded"):
            target = directory / ("output " + form)
            target.mkdir()
            made = run("second", "fill", "--directory-only", target, *output_limits, "--compute-output", form, *keys, "-S", SEED)
            metrics = json.loads(made.stdout.splitlines()[-1])
            assert metrics["new_durable_members"] == 2 and metrics["pool_wire_output_bytes"], metrics
            assert not metrics["pool_local_direct_tasks"] and not metrics["pool_local_fallbacks"], metrics
            if metrics["pool_fresh_groups"]:
                assert form == "encoded" and metrics["pool_fresh_groups"] == 1, metrics
                assert metrics["pool_contribution_members"] == 2 and not metrics["pool_packed_members"], metrics
                samples["encoded"] += 1
            else:
                assert metrics["pool_packed_members"] == 2 and not metrics["pool_contribution_members"], metrics
                samples["packed"] += 1
            output, = target.glob("*.gplot")
            hashes.append(digest(output))
        assert hashes[0] == hashes[1], "worker output format changed the published group"
        proof = run("second", "verify", output, "--full", "--trials", 100)
        assert re.search(r"[1-9]\d* full proofs validated", (proof.stdout + proof.stderr).lower()), proof
        preview = directory / "output comparison"
        preview.mkdir()
        prediction = json.loads(run("second", "plan", preview, *output_limits).stdout)["completion_forecast"]
        outputs = prediction["incremental_worker_output_history"]
        assert {form: rate["samples"] for form, rate in outputs.items()} == samples, outputs
        assert all(rate["fast_seconds_per_member"] > 0 for rate in outputs.values() if rate["samples"]), outputs
        if samples["encoded"]:
            assert prediction["source"] == "observed-worker-output-range", prediction
            assert 0 < prediction["seconds_low"] <= prediction["seconds"] <= prediction["seconds_high"], prediction
        else:
            assert prediction["source"] == "unmeasured" and prediction["seconds"] is None, prediction
        changed = run("second", "plan", preview, *output_limits, "--compute-timeout-ms", 30000)
        other = json.loads(changed.stdout)["completion_forecast"]["incremental_worker_output_history"]
        assert all(not other[form]["samples"] for form in ("packed", "encoded")), other
        assert not list(preview.iterdir())
        print("PASS pooled preflight credits the delivered worker output and preserves plot bytes", flush=True)

        explicit = [*plot, "--compute-owner-id", "storage-test", "--compute-local", "off",
                    "-S", SEED, "-o", directory / "explicit-owner"]
        owned = Path(run("second", *explicit).stdout.strip())
        before = digest(owned)
        assert Path(run("second", *explicit, "--resume").stdout.strip()) == owned
        assert digest(owned) == before
        scoped_owner = hashlib.sha256(b"xchplot2-pool-storage-owner-v1" + bytes.fromhex(SEED) + b"storage-test").hexdigest()
        reference = Path(run("second", *plot, "--compute", "off", "-S", scoped_owner,
                             "-o", directory / "explicit-reference").stdout.strip())
        assert digest(reference) == before, "explicit owner namespace was not preserved"
        # Kill a frozen worker while the owner is waiting on its lease. A new
        # process with the same enrolled identity takes over after expiration.
        # Give its member transfers the ordinary socket timeout once it reconnects.
        if os.name == "nt":
            worker.kill()
            worker.wait(timeout=10)
        else:
            worker.send_signal(signal.SIGSTOP)
        recovering, recovering_log = start("second", "worker-restart", *plot, "--group-members", 3, "-S", SEED,
                                            "--compute-local", "off", "-o", directory / "worker-restart")
        time.sleep(0.3)
        assert recovering.poll() is None, recovering_log.read_text(encoding="utf-8")
        if worker.poll() is None:
            worker.kill()
            worker.wait(timeout=10)
        worker, worker_log = start("worker", "restarted-worker", "compute", "join")
        recovered = finish(recovering, recovering_log, (worker, worker_log))[0]
        assert digest(recovered) == digest(remote_paths[1]), "worker loss changed the recovered group"
        stop(worker)
        stop(broker)
        # A dedicated broker outage still permits the configured local
        # executor to finish through the existing bounded fallback.
        fallback = run("second", *plot, "--compute-socket-timeout-ms", 1000,
                       "-o", directory / "broker-outage")
        run("second", "verify", Path(fallback.stdout.strip()), "--full", "--trials", 100)
        run("second", "compute", "configure", "--broker", "auto")
        print("PASS worker replacement and local progress during dedicated broker outage", flush=True)

        # Concurrent local jobs can each finish within the machine's generation budget.
        same_host = [start("first", f"same-host-{i}", *plot, "--group-members", 3, "-n", 2,
                           "-o", directory / f"same-host-{i}") for i in range(2)]
        for process, path in same_host:
            assert len(finish(process, path)) == 2
        print("PASS dedicated broker selection and concurrent local plotting jobs", flush=True)
    except Exception:
        # Temporary fixture directories are removed on failure. Preserve the
        # broker, worker and owner diagnostics in the install/release job log.
        for process, stream, path in processes:
            try:
                stream.flush()
                print(f"Automatic compute process {path.name} (exit={process.poll()}):\n" +
                      path.read_text(encoding="utf-8", errors="replace"), file=sys.stderr, flush=True)
            except OSError as error:
                print(f"Cannot read process log {path.name}:", error, file=sys.stderr, flush=True)
        raise
    finally:
        for process, stream, _ in reversed(processes):
            stop(process)
            stream.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--compute", action="store_true", help="also test authenticated loopback compute sharing (needs openssl)")
    parser.add_argument("--automatic-compute", action="store_true", help="test saved enrollment and automatic LAN compute over loopback")
    parser.add_argument("--worker-binary", type=Path, help="use a second build for the automatically enrolled worker")
    parser.add_argument("--scratch", type=Path, default=Path.cwd(), help="existing directory on real disk")
    suites = ["all", "groups", "farm"]
    if sys.platform == "linux":
        suites.extend(("replot", "compute"))
    parser.add_argument("--suite", choices=suites, default="all",
                        help="select grouping, farm recovery, Linux replotting or direct and automatic compute")
    args = parser.parse_args()
    if args.suite in ("farm", "replot") and (args.compute or args.automatic_compute):
        parser.error("--compute and --automatic-compute apply to grouped plotting")
    if args.suite == "compute":
        args.compute = args.automatic_compute = True
    if args.suite in ("farm", "compute") and args.reference:
        parser.error("--reference applies to grouped plotting and replotting")
    if args.worker_binary and not args.automatic_compute:
        parser.error("--worker-binary requires --automatic-compute or --suite compute")
    allocated_console = False
    if os.name == "nt":
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        allocated_console = kernel.AllocConsole()
        if not allocated_console and ctypes.get_last_error() != 5:
            raise ctypes.WinError(ctypes.get_last_error())
    try:
        scratch = args.scratch.resolve()
        # Give Python a removable tree even when Windows long paths are disabled.
        with tempfile.TemporaryDirectory(prefix="xchplot2 group é-", dir=inspection_path(scratch)) as temporary:
            work = scratch / Path(temporary).name
            os.environ["XDG_CONFIG_HOME"] = str(Path(work) / "empty-compute-settings")
            os.environ["XDG_STATE_HOME"] = str(Path(work) / "migration-state")
            os.environ["XDG_CACHE_HOME"] = str(Path(work) / "performance-cache")
            if os.name == "nt":
                local_data = Path(work) / "local-app-data"
                local_data.mkdir()
                os.environ["LOCALAPPDATA"] = str(local_data)
            binary = args.binary.resolve()
            reference = args.reference.resolve() if args.reference else None
            if args.suite in ("all", "groups"):
                check_dashboard(binary, work)
            if args.suite in ("all", "groups", "farm"):
                check(binary, work, reference, args.suite)
            if sys.platform == "linux" and args.suite in ("all", "replot"):
                check_replot(binary, work, reference)
            if args.compute:
                check_compute(binary, work)
            if args.automatic_compute:
                worker_binary = args.worker_binary.resolve() if args.worker_binary else None
                check_automatic_compute(binary, work, worker_binary)
    finally:
        if allocated_console:
            kernel.FreeConsole()



if __name__ == "__main__":
    if sys.argv[1:2] == ["--mount-fixture"]:
        check_mount_boundaries(Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4:])
    elif sys.argv[1:2] == ["--replot-rpc-fixture"]:
        replot_rpc_fixture(sys.argv[2:])
    else:
        main()
