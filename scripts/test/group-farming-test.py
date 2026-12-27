#!/usr/bin/env python3
"""Directory farming plans, ordinary-file parity, bounded fill and saved recovery."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import runpy
import shlex
import struct
import subprocess
import tempfile


# Disposable test identities, shared with group-rollover-test.py.
FARMER = "97f1d3a73197d7942695638c4fa9ac0fc3688c4f9774b905a14e3a3f171bac586c55e83ff97a1aeffb3af00adb22c6bb"
SEED = "aa" * 32
OTHER_SEED = "bb" * 32
POOL = "42" * 32
HEADER = struct.Struct("<4sB32sBBHBQB")
_farming_fixtures = None


def farming_fixtures():
    global _farming_fixtures
    if _farming_fixtures is None:
        _farming_fixtures = runpy.run_path(str(Path(__file__).with_name("group-cli.py")))
    return _farming_fixtures


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def farming_copy(path):
    assert not path.is_symlink() and path.is_file(), path
    value = path.read_bytes()
    assert len(value) >= 65 and value.endswith(b"\n"), path
    assert hashlib.sha256(value[:-65]).hexdigest().encode() == value[-65:-1], path
    assert path.stat().st_mode & 0o777 == 0o600 and path.stat().st_nlink == 1, path
    return value


def run(command, code=0, point=None, **kwargs):
    env = dict(os.environ)
    env.pop("XCHPLOT2_GROW_FAILPOINT", None)
    if point:
        env["XCHPLOT2_GROW_FAILPOINT"] = point
    kwargs.setdefault("timeout", 180)
    result = subprocess.run([str(value) for value in command], capture_output=True,
                            text=True, env=env, **kwargs)
    output = result.stdout + result.stderr
    assert all(seed not in output for seed in (SEED, OTHER_SEED)), "seed exposed in diagnostics"
    assert result.returncode == code, (result.returncode, result.stdout, result.stderr)
    return result


def reports(result):
    return [json.loads(line) for line in result.stdout.splitlines() if line.startswith("{")]


def plan(result):
    values = [value for value in reports(result) if value.get("farming_plan")]
    assert len(values) == 1, result.stdout
    value = values[0]
    assert not any(name.startswith(("trace_", "validation_")) for name in value), value
    assert "deadline_risk" not in value and "tail_seconds" not in value, value
    current = value.get("extent_assessment", value)
    assert value["required_max_eligible_groups"] == current["certified_max_eligible_groups"], value
    assert value["required_response_seconds"] == current["response_bound_seconds"], value
    if "extent_assessment" not in value:
        assert value["required_reader_memory_bytes"] == value["reader_memory_bytes"], value
    if value["feasible"]:
        assert 0 <= value["response_bound_seconds"] <= min(value["deadline_seconds"], value["challenge_seconds"]), value
        assert value["certified_max_eligible_groups"] <= value["max_eligible_groups"], value
        assert 0 <= value["required_reader_memory_bytes"] <= value["memory_bytes"], value
        assert 0 <= value["required_max_eligible_groups"] <= value["max_eligible_groups"], value
        assert 0 <= value["required_response_seconds"] <= min(value["deadline_seconds"], value["challenge_seconds"]), value
    else:
        assert value["infeasibility_reason"], value
    return value


def frozen_plan(value):
    # The source label changes on resume; the saved inputs and initial layout
    # stay fixed while live extent admission and its required resources have
    # their own assessment, checked against the declarations by plan().
    result = {name: field for name, field in value.items() if name not in (
        "extent_assessment", "profile_input", "group_sizing", "completion_forecast", "required_reader_memory_bytes",
        "required_max_eligible_groups", "required_response_seconds")}
    result["destinations"] = [{name: field for name, field in lane.items()
                               if name not in ("admitted_files", "admitted_members", "sealed_files", "fill_stop")}
                              for lane in value["destinations"]]
    return result


def same_saved_plan(previous, current, *, gpu_idle=False):
    # A resumed layout is loaded rather than selected again. An idle
    # resume doesn't need the newly requested GPU to be present.
    return current == {**previous, "profile_input": "saved job", "group_sizing": {"reason": "saved-layout"},
                       "gpu_inventory": "deferred" if gpu_idle else previous["gpu_inventory"],
                       "completion_forecast": current["completion_forecast"]}


def check_resumed_fill(forecast, result):
    # A resumed writer prices its actual remaining work after recovery.
    # The preview's estimate for a new job isn't part of its saved layout.
    expected = frozen_plan(forecast)
    if expected["construction_ram"] == "minimum-fits":
        assert expected["construction_minimum_bytes"] <= expected["construction_budget_bytes"]
        assert expected["construction_budget_source"] == "--max-host-ram"
        assert expected["cpu_generation_passes"] == 1
        for name in ("construction_minimum_bytes", "construction_budget_bytes", "construction_budget_source",
                     "cpu_generation_passes"):
            del expected[name]
        expected["construction_ram"] = "unassessed"
    for lane in expected["destinations"]:
        lane.update(missing_files=0, missing_members=0)
    assert frozen_plan(plan(result)) == expected


def metrics(result):
    value = reports(result)[-1]
    assert not value.get("farming_plan"), result.stdout
    return value


def outputs(directory):
    def membership(path):
        group, _, _, count, collection, _ = header(path)
        return -count, collection, group
    return sorted(directory.glob("*.gplot"), key=membership)


def farming_record(directory, name="grow-farm.plan"):
    return directory / ".xchplot2" / name


def progress_record(path):
    lines = [row.removesuffix(b"\n") for row in farming_fixtures()["farming_plan_rows"](farming_copy(path)[:-65])]
    assert lines[0] in (b"ordinary-group-farming-progress-v1", b"ordinary-group-farming-progress-v2"), path
    version = int(lines[0][-1:])
    assert shlex.split(lines[1].decode()) == ["group-farming-5", "directory-farming-keys-2"], path
    binding = shlex.split(lines[2].decode())
    assert len(binding) == 4 and all(binding), path
    assert all(re.fullmatch(r"[0-9a-fA-F]{64}", binding[index]) for index in (0, 1, 3)), path
    fields = lines[3].split()
    assert len(fields) == 6 and all(value.isdigit() for value in fields), path
    revision, policy, sequence, capacity, allowance, headroom = map(int, fields)
    assert revision and sequence and policy <= revision and allowance <= capacity, path

    def extents(index):
        row = shlex.split(lines[index].decode())
        assert len(row) == 3 and row[0].isdigit() and row[2].isdigit(), path
        sealed, count = int(row[0]), int(row[2])
        values = tuple(map(int, lines[index + 1].split()))
        assert len(values) == count and sealed <= count <= 262144 and all(0 < value <= 65535 for value in values), path
        assert row[1] in ("", "capacity", "farming-limit", "group-limit", "total-member-limit", "metadata-capacity"), path
        return sealed, row[1], values

    granted_sealed, granted_stop, granted = extents(4)
    sealed, stop, admitted = extents(6)
    assert granted_sealed <= sealed and len(admitted) <= len(granted), path
    assert not stop or sealed == len(admitted), path
    assert version >= 2 or len(admitted) == len(granted) or stop, path
    assert not granted_stop or (granted_stop == stop and granted_sealed == sealed and (version >= 2 or granted == admitted)), path
    for file, members in enumerate(admitted):
        assert members <= granted[file], path
        assert file >= granted_sealed or members == granted[file], path
        assert version >= 2 or file < sealed or members == granted[file], path
    assignments = int(lines[8])
    assert 0 <= assignments <= 1025 and bool(assignments) == bool(granted), path
    assert len(lines) == 10 + assignments, path
    previous = None
    for row in lines[9:9 + assignments]:
        values = row.split()
        assert len(values) == 12 and all(value.isdigit() for value in values), path
        first, resources, resource, epoch, k, strength, schedule, slots, bits, meta, rank, lanes = map(int, values)
        assert first < len(granted) and (first == 0 if previous is None else first > previous), path
        assert 0 < resources and resource < resources and epoch < revision, path
        assert 18 <= k <= 28 and k % 2 == 0 and 2 <= strength <= min(17, k - 3), path
        assert bits <= 8 and 0 < slots <= 1 << bits and meta <= 255 and 0 < lanes and rank < lanes, path
        previous = first
    summary = shlex.split(lines[-1].decode())
    assert len(summary) == 7 and summary[1] and (not summary[0] or summary[0].isdigit()), path
    assert all(value.isdigit() for value in summary[2:]), path
    completed, members, pending, charged, reserved = map(int, summary[2:])
    assert completed <= sealed and members == sum(admitted[:completed]) and pending <= len(admitted) - completed, path
    assert charged + reserved <= capacity, path
    immutable = (tuple(lines[:3]), tuple(fields[:2] + fields[3:]), tuple(lines[4:-1]))
    return {"immutable": immutable, "sequence": sequence, "binding": tuple(binding), "version": version,
            "source_revision": revision, "sealed": sealed, "admitted": admitted, "granted": granted, "summary": summary}


def observation_binding(metadata, binding, source_revision=None):
    manifest = metadata / "grow-farm.plan"
    rows = farming_fixtures()["farming_plan_rows"](farming_copy(manifest)[:-65])
    assert re.fullmatch(rb"ordinary-group-farming-v(?:14 pos2-1\.0 )?(?:11-policy-)?(?:8|9|10)\n", rows[0]), manifest
    job = shlex.split(rows[5].decode())
    assert binding[:2] == (job[0], shlex.split(rows[4].decode())[0]), manifest
    if source_revision is not None:
        assert source_revision <= int(job[1]), manifest
    directory = metadata.parent if metadata.name == ".xchplot2" else metadata
    for index, row in enumerate(rows):
        tokens = shlex.split(row.decode())
        if len(tokens) == 4 and tokens[0] == str(directory):
            assert binding[2] == shlex.split(rows[index + 1].decode())[0], manifest
            return
    raise AssertionError(("observation lacks its saved native destination", directory))


def owner_observations(metadata):
    owner, heartbeat = metadata / "grow-farm.owner", metadata / "grow-farm.heartbeat"
    if not owner.is_file():
        assert not heartbeat.exists(), heartbeat
        return {}
    record = farming_copy(owner)
    assert len(record) <= 4096, owner
    lines = [row.removesuffix(b"\n") for row in farming_fixtures()["farming_plan_rows"](record[:-65])]
    assert len(lines) == 3 and lines[0] in (b"ordinary-group-farming-owner-v1", b"ordinary-group-farming-owner-v2"), owner
    binding = shlex.split(lines[1].decode())
    process = shlex.split(lines[2].decode())
    assert len(binding) == 4 and all(binding) and all(re.fullmatch(r"[0-9a-fA-F]{64}", binding[index]) for index in (0, 1, 3)), owner
    assert len(process) == (6 if lines[0].endswith(b"v2") else 5) and process[3].isdigit() and int(process[3]) > 0, owner
    assert all(len(value.encode()) <= 256 for value in (*binding[2:3], *process[:3], process[4])), owner
    if len(process) == 6:
        assert re.fullmatch(r"-?\d+", process[5]) and int(process[5]) >= -1, owner
    observation_binding(metadata, tuple(binding[:3]))
    result = {str(owner): ("owner", tuple(binding[:3]))}
    if heartbeat.exists():
        record = farming_copy(heartbeat)
        assert len(record) <= 4096, heartbeat
        lines = [row.removesuffix(b"\n") for row in farming_fixtures()["farming_plan_rows"](record[:-65])]
        assert len(lines) == 2 and lines[0] == b"ordinary-group-farming-heartbeat-v1", heartbeat
        values = shlex.split(lines[1].decode())
        assert len(values) == 5 and values[0] == binding[3] and re.fullmatch(r"[0-9a-fA-F]{64}", values[1]), heartbeat
        assert all(value.isdigit() and int(value) > 0 for value in values[2:4]) and values[4] in ("running", "stopped"), heartbeat
        result[str(heartbeat)] = ("heartbeat", tuple(binding[:3]), values[1])
    return result


def snapshot(directories, *, observations=True):
    result = {}
    for directory in directories:
        for path in directory.rglob("*"):
            status = path.lstat()
            result[str(path)] = (digest(path) if path.is_file() else None,
                                 status.st_size, status.st_mtime_ns, status.st_ino,
                                 status.st_mode, os.readlink(path) if path.is_symlink() else None)
    if not observations:
        for directory in directories:
            for metadata in (directory, directory / ".xchplot2"):
                if not metadata.is_dir():
                    continue
                progress = metadata / "grow-farm.progress"
                mutable = False
                if progress.is_file():
                    observed = progress_record(progress)
                    observation_binding(metadata, observed["binding"][:3], observed["source_revision"])
                    result[str(progress)] = ("progress", observed["immutable"])
                    mutable = True
                owners = owner_observations(metadata)
                result.update(owners)
                mutable = mutable or bool(owners)
                if mutable and metadata != directory and str(metadata) in result:
                    stamp = result[str(metadata)]
                    result[str(metadata)] = (stamp[0], None, None, *stamp[3:])
    return result


def header(path):
    with path.open("rb") as stream:
        magic, version, group, k, strength, count, meta, index, memo_size = HEADER.unpack(
            stream.read(HEADER.size))
        memo = stream.read(memo_size)
    assert (magic, version, k, strength) == (b"PoS2", 2, 18, 2), path
    assert count and HEADER.size + memo_size < index < path.stat().st_size, path
    assert path.stat().st_mode & 0o777 == 0o600 and path.stat().st_nlink == 1, path
    return group.hex(), k, strength, count, meta, memo.hex()


def charge(path):
    return max(path.stat().st_size, path.stat().st_blocks * 512)


def occupied_bytes(directories):
    # Files retain the existing logical/allocation charge; private metadata
    # directories add their actual allocation without charging the farm roots.
    return sum(charge(path) if path.is_file() else path.stat().st_blocks * 512
               for directory in directories for path in directory.rglob("*"))


def bounded(result, directories, maximum_ram):
    assert result["peak_modeled_bytes"] <= maximum_ram, result
    assert result["peak_file_bytes"] <= result["capacity_bytes"], result
    actual = occupied_bytes(directories)
    assert actual <= result["capacity_bytes"], (actual, result)
    assert actual <= result["accounted_file_bytes"] <= result["capacity_bytes"], (actual, result)


def memberships(directories, forecast, expected=None, historical=False):
    identities = set()
    families = {}
    counts = []
    for lane, directory in enumerate(directories):
        files = outputs(directory)
        lane_counts = []
        for path in files:
            group, _, _, count, meta, _ = header(path)
            first = hashlib.sha256(bytes.fromhex(group) + bytes((0, 0, meta))).hexdigest()
            cni = rf"gplot-{group}-s02-m{meta:03d}-x{count:05d}-\d{{4}}-\d{{2}}-\d{{2}}-\d{{2}}-\d{{2}}\.gplot"
            legacy = rf"grow-group-\d{{20}}(?:-p{first})?\.gplot"
            assert re.fullmatch(cni, path.name) or (historical and re.fullmatch(legacy, path.name)), path
            assert count <= forecast["destinations"][lane]["group_members"], (path, count, forecast)
            for member in range(count):
                identity = (group, meta, member)
                assert identity not in identities, "farming files duplicate a member identity"
                identities.add(identity)
            families.setdefault(group, []).append(meta)
            lane_counts.append(count)
        counts.append(lane_counts)
    for values in families.values():
        assert len(values) == len(set(values)), "shared family reused a collection number"
        for bits in (forecast["filter_bits"], forecast["future_filter_bits"]):
            assert len(values) == len({meta & ((1 << bits) - 1) for meta in values}), \
                "shared family collection numbers alias under a forecast filter"
    if expected is not None:
        assert counts == expected, (counts, expected, forecast)
    return counts, families


def canonical(args, path, work):
    group, k, strength, count, meta, memo = header(path)
    work.mkdir(mode=0o700)
    raw = []
    for member in range(count):
        name = f"{member}.plot2"
        run([args.plotter, "test", k, group, strength, member, meta, 0,
             "--raw", "--out", work, "--out-name", name, "--memo", memo,
             "--config", os.devnull])
        raw.append(work / name)
    inputs = work / "group.inputs"
    inputs.write_text(f"{k} {strength} {meta} {group} {memo}\n" +
                      "".join(json.dumps(str(fragment)) + "\n" for fragment in raw))
    reference = work / "reference.gplot"
    run([args.reference, "assemble-only", inputs, reference, 512])
    assert digest(path) == digest(reference), "planned file differs from independent ordinary assembly"
    proof = run([args.plotter, "verify", path, "--full", "--trials", 100,
                 "--config", os.devnull])
    proof_output = proof.stdout + proof.stderr
    validated = re.search(r"(\d+) full proofs validated", proof_output.lower())
    assert validated and int(validated.group(1)) > 0, proof_output
    (work / "proof.log").write_text(proof_output)
    return {"members": count, "collection": meta, "sha256": digest(path),
            "full_proofs_validated": int(validated.group(1))}


def saved_external_pairs(args, root, references, results, construction):
    keys = ["--seed", SEED, "--farmer-pk", FARMER, "--pool-ph", POOL]

    def identity(ordinal, seed=SEED):
        # This fixture has one resource/lane and a fixed collection, so each ordinal
        # is its own family. Derive through the existing reference key boundary.
        farming_seed = hashlib.sha256(b"xchplot2 directory farming v1" + bytes.fromhex(seed)).digest()
        subseed = hashlib.sha256(farming_seed + ordinal.to_bytes(8, "little")).hexdigest()
        return run([args.reference, "prepare", 18, 2, 0, 1],
                   input=f"{subseed} {FARMER} {POOL}\n").stdout.splitlines()[0].split()

    def stage(directory, scratch, ordinal, count, point=None, seed=SEED):
        group, memo = identity(ordinal, seed)
        path = directory / f"grow-group-{ordinal:020d}.gplot"
        command = [args.grow, path, *construction, "--collection", 0,
                   "--group-id", group, "--memo", memo, "--construction", "external",
                   "--temp-dir", scratch, "--max-members", count + 1,
                   "--batch-members", 1]
        run(command, 86, point or (f"external-run-after-checkpoint:{count}" if count else
                                  "external-initialized-after-checkpoint"))
        return path

    def fixture(name, prior=2, following=1, groups=2, point=None, seed=SEED):
        parent = root / name
        parent.mkdir(mode=0o700)
        directory = parent / "outputs é"
        directory.mkdir(mode=0o700)
        scratch = [parent / f"scratch-{ordinal}" for ordinal in range(groups)]
        for path in scratch:
            path.mkdir(mode=0o700)
        command = [args.grow, directory, *keys, *construction, "--collection", 0,
                   "--group-members", 2, "--max-groups", groups, "--max-total-members", groups * 2,
                   "--farming-max-eligible-groups", groups, "--construction", "external",
                   "--temp-dir", scratch[0], "--batch-members", prior]
        run(command, 86, "farm-plan-published")
        forecast = plan(run([*command, "--resume", "--plan-only"]))
        lane, = forecast["destinations"]
        assert [lane[key] for key in ("resource", "resource_rank", "resource_lanes", "collection_slots")] == [0, 0, 1, 1]
        # Create the two historical checkpoint files with their exact paths.
        # Attach the fixture's saved plan after the standalone writers exit.
        metadata = farming_record(directory).parent
        parked = parent / "saved farm metadata"
        metadata.rename(parked)
        try:
            stage(directory, scratch[0], 0, prior)
            next_path = stage(directory, scratch[1], 1, following, point, seed)
            if groups == 3:
                stage(directory, scratch[2], 2, 1)
        finally:
            parked.rename(metadata)
        resume = [*command, "--resume"]
        for path in scratch[1:]:
            resume += ["--temp-dir", path]
        return directory, scratch, next_path, resume

    def reject_unchanged(command, directories):
        before = snapshot(directories)
        run(command, 1)
        assert snapshot(directories) == before, "saved-pair rejection modified owned files"

    for following in (1, 0):
        name = "external-pair-" + ("partial" if following else "empty")
        directory, scratch, next_path, command = fixture(name, following=following)
        work = [directory, *scratch]
        manifest = farming_record(directory, "grow-farm.plan")
        original_plan = digest(manifest)
        before = snapshot(work)
        assert plan(run([*command, "--plan-only"]))["feasible"]
        assert snapshot(work) == before, "saved-pair preview modified owned files"
        reject_unchanged([*command, "--max-total-members", 2], work)
        reject_unchanged([*command, "--max-groups", 1], work)
        capacity = occupied_bytes([directory]) - 1
        reject_unchanged([*command, "--capacity-bytes", capacity], work)

        def next_snapshot():
            return {path: stamp for path, stamp in snapshot(work).items()
                    if Path(path) == next_path or path.startswith(str(next_path) + ".external") or
                    Path(path).is_relative_to(scratch[1])}

        untouched_next = next_snapshot()
        run(command, 86, "external-published-after-checkpoint")
        assert next_snapshot() == untouched_next, "resume changed the successor before publishing its prior group"
        recovered = run(command)
        assert digest(manifest) == original_plan
        bounded(metrics(recovered), [directory], args.max_ram)
        memberships([directory], plan(recovered), [[2, 2]], historical=True)
        assert metrics(recovered)["generated_members"] == 2 - following, "resume regenerated a committed external prefix"
        assert all(not list(path.iterdir()) for path in scratch), "saved-pair resume retained owned scratch"
        for ordinal, path in enumerate(outputs(directory)):
            results["parity"].append({"case": name, "file": ordinal,
                **canonical(args, path, references / f"{name}-{ordinal}")})
        before = snapshot(work)
        idle = run(command)
        assert metrics(idle)["generated_members"] == 0 and snapshot(work) == before
        results["recovery"].append({"case": name, "members": metrics(recovered)["members"]})

    for name, options in (
            ("external-pair-partial-prior", {"prior": 1}),
            ("external-pair-finishing-next", {"point": "external-pack-initialized-after-checkpoint"}),
            ("external-pair-wrong-next-identity", {"seed": OTHER_SEED}),
            ("external-pair-third-pending", {"groups": 3, "following": 2})):
        directory, scratch, _, command = fixture(name, **options)
        reject_unchanged(command, [directory, *scratch])
        results["rejections"].append(name)
    print("PASS consecutive external saved-pair audit, prior-first recovery and bounds", flush=True)

    for fault in ("missing-checkpoint", "replaced-partial"):
        directory, scratch, _, command = fixture(fault)
        run(command, 86, "external-published-after-checkpoint")
        target = directory / f"grow-group-{0:020d}.gplot"
        if fault == "missing-checkpoint":
            target.with_suffix(".gplot.external").rename(directory.parent / "saved checkpoint")
        else:
            partial = target.with_suffix(".gplot.partial")
            original = partial.rename(directory.parent / "saved partial")
            partial.write_bytes(original.read_bytes())
            partial.chmod(0o600)
        reject_unchanged([*command, "--plan-only"], [directory, *scratch])
        reject_unchanged(command, [directory, *scratch])
        results["rejections"].append(fault)
    print("PASS sealed partial requires its own external checkpoint and file identity", flush=True)


def compatible_builds(original, replacement, root, maximum_ram):
    """Use genuinely different producers with the same explicit farm semantics."""
    root.mkdir(mode=0o700)
    original_job, replacement_job = root / "original job", root / "replacement job"
    original_job.mkdir(mode=0o700)
    replacement_job.mkdir(mode=0o700)
    limits = ["--k", 18, "--strength", 2, "--backend", "cpu", "--max-host-ram", maximum_ram,
              "--workers", 2, "--window-bytes", 65536, "--checkpoint-bytes", 65536,
              "--capacity-bytes", 100000000, "--headroom-bytes", 0, "--construction", "incremental"]
    policy = ["--group-members", "auto", "--max-total-members", 1, "--max-groups", 1]
    keys = ["--farmer-pk", FARMER, "--pool-ph", POOL]
    run([original, original_job, *limits, *policy, *keys, "--seed", SEED])
    run([replacement, replacement_job, *limits, *policy, *keys, "--seed", OTHER_SEED])
    # This compatibility fixture deliberately accepts either producer layout.
    # Ordinary new-job cases below require the private path explicitly.
    manifests = []
    for directory in (original_job, replacement_job):
        copies = [path for path in (farming_record(directory), directory / "grow-farm.plan") if path.is_file()]
        assert len(copies) == 1, (directory, copies)
        manifests.append(copies[0])
    records = [farming_copy(path) for path in manifests]
    producers = [json.loads(record.splitlines()[1]) for record in records]
    assert producers[0] != producers[1], "compatibility fixture requires different source build identities"
    assert all(re.match(rb"ordinary-group-farming-v14 pos2-1\.0 (?:11-policy-)?(?:[6-9]|10)\n", record) for record in records)

    def stable_snapshot():
        return snapshot([original_job, replacement_job], observations=False)

    def progress_snapshot():
        result = {}
        for manifest in manifests:
            path = manifest.with_name("grow-farm.progress")
            if not path.is_file():
                continue
            observed = progress_record(path)
            assert observed["summary"][0].isdigit() and observed["summary"][1], path
            result[path] = (observed["immutable"], observed["sequence"])
        return result

    before = stable_snapshot()
    observations = progress_snapshot()
    resumed = run([replacement, original_job, "--resume", *limits, *policy])
    assert metrics(resumed)["generated_members"] == 0
    assert stable_snapshot() == before, "compatible build changed stable completed files, native roots or observation bindings"
    current_observations = progress_snapshot()
    for path, (immutable, sequence) in observations.items():
        assert path in current_observations and current_observations[path][0] == immutable
        assert current_observations[path][1] >= sequence, "compatible build rewound local progress observation"
    assert farming_copy(manifests[0]) == records[0], "compatible build rewrote provenance or canonical digest"

    # Construction has its own compatibility contract, independent of the
    # farming manifest. Older producers retain their exact-build guard; new
    # formats must actually recover across the distinct compatible producers.
    pending = root / "pending.gplot"
    pending_options = [pending, *limits, "--group-id", "ab" * 32, "--memo", "00" * 112,
                       "--max-members", 1]
    run([original, *pending_options], 86, "initialized")
    saved = pending.read_bytes()
    marker = b"XCHPLOT2GROWv1".ljust(16, b"\0")
    offset = saved.find(marker)
    formats = set()
    while offset >= 0:
        record = saved[offset:offset + 1024]
        if len(record) == 1024 and hashlib.sha256(record[:-32]).digest() == record[-32:]:
            formats.add(struct.unpack_from("<I", record, 24)[0])
        offset = saved.find(marker, offset + len(marker))
    assert len(formats) == 1 and formats <= {1, 2}, "interruption has no supported construction checkpoint"
    checkpoint_format = formats.pop()
    if checkpoint_format == 1:
        before = snapshot([root])
        refused = run([replacement, *pending_options, "--resume"], 1)
        assert "original exact build" in refused.stderr, refused.stderr
        assert snapshot([root]) == before, "legacy checkpoint refusal modified pending data"
        run([original, *pending_options, "--resume"])
    else:
        expected = root / "construction-reference.gplot"
        run([original, expected, *pending_options[1:]])
        run([replacement, *pending_options, "--resume"])
        assert digest(pending) == digest(expected), "compatible construction recovery changed canonical output bytes"
    completed = digest(pending)
    ordinary = run([replacement, *pending_options, "--resume"])
    assert metrics(ordinary)["generated_members"] == 0 and digest(pending) == completed
    print("PASS compatible completed-job recovery, canonical provenance and construction compatibility policy", flush=True)
    return {"original_producer": producers[0], "replacement_producer": producers[1],
            "construction_checkpoint_format": checkpoint_format,
            "original_binary": digest(original), "replacement_binary": digest(replacement)}


def check(args, root):
    results = {"backend": args.backend, "plans": [], "parity": [], "recovery": [], "rejections": []}
    if args.replacement_grow:
        results["compatibility"] = compatible_builds(args.grow, args.replacement_grow, root / "compatible builds", args.max_ram)
    keys = ["--seed", SEED, "--farmer-pk", FARMER, "--pool-ph", POOL]
    construction = ["--k", 18, "--strength", 2, "--backend", args.backend,
                    "--max-host-ram", args.max_ram, "--window-bytes", 65536,
                    "--checkpoint-bytes", 65536, "--workers", 2, "--batch-members", 2,
                    "--capacity-bytes", 100000000, "--headroom-bytes", 0]

    def directories(name, count=1):
        parent = root / name
        parent.mkdir(mode=0o700)
        value = [parent / f"drive {index} é" for index in range(count)]
        for directory in value:
            directory.mkdir(mode=0o700)
        return value

    def options(value):
        command = [value[0]]
        for directory in value[1:]:
            command += ["--destination", directory]
        return command

    # A keyless preview checks an explicitly requested GPU without
    # creating a job. The same layout can be previewed with a local CPU.
    preview = directories("preview", 2)
    preview_command = [args.grow, *options(preview), "--plan-only", "--k", 18,
                       "--group-members", 2, "--max-total-members", 5,
                       "--capacity-bytes", 100000000, "--headroom-bytes", 0]
    before = snapshot(preview)
    blocked = plan(run([*preview_command, "--backend", "gpu", "--device", 2147483647], 2))
    assert not blocked["feasible"] and blocked["farming_feasible"] and blocked["gpu_inventory"] == "unavailable"
    assert "--devices cpu" in blocked["construction_next"] and snapshot(preview) == before
    forecast = plan(run([*preview_command, "--backend", "cpu"]))
    assert snapshot(preview) == before and all(not list(directory.iterdir()) for directory in preview)
    assert forecast["destinations"][0]["resource"] == forecast["destinations"][1]["resource"], forecast
    assert sum(lane["capacity_bytes"] for lane in forecast["destinations"]) <= 100000000, forecast
    assert all(lane["group_members"] == 2 and lane["members"] == 5 for lane in forecast["destinations"]), forecast
    results["plans"].append({"case": "keyless same-resource shared-capacity preview", **forecast})

    orphaned = directories("orphaned-metadata", 2)
    reserved = orphaned[0] / ".xchplot2"
    reserved.mkdir(mode=0o700)
    (reserved / "retained-bookkeeping").write_bytes(b"preserve this unfinished job")
    orphaned_command = [args.grow, *options(orphaned), *keys, *construction,
                        "--group-members", 1, "--max-total-members", 1, "--max-groups", 1]
    before = snapshot(orphaned)
    for extra in (["--plan-only"], []):
        refused = run([*orphaned_command, *extra], 1)
        assert "bookkeeping without its saved job" in refused.stdout + refused.stderr
        assert snapshot(orphaned) == before, "orphaned metadata refusal changed a destination"
    results["rejections"].append("orphaned private bookkeeping preserved before preview and apply")

    # Fixed layout makes these quantitative comparisons about reader work,
    # rather than asserting a particular heuristic's chosen group size.
    profiles = directories("profiles")
    profile_command = [args.grow, profiles[0], "--plan-only", "--k", 18,
                       "--group-members", 16, "--capacity-bytes", 1000000000,
                       "--headroom-bytes", 0]
    low = plan(run([*profile_command, "--farming-cores", 1,
                    "--farming-filter-bits", 9, "--farming-future-filter-bits", 9]))
    cores = plan(run([*profile_command, "--farming-cores", 8,
                      "--farming-filter-bits", 9, "--farming-future-filter-bits", 9]))
    filtered = plan(run([*profile_command, "--farming-cores", 1,
                         "--farming-filter-bits", 10, "--farming-future-filter-bits", 10]))
    workers = plan(run([*profile_command, "--farming-cores", 1, "--farming-lookup-workers", 8,
                        "--farming-filter-bits", 9, "--farming-future-filter-bits", 9]))
    faster = plan(run([*profile_command, "--farming-cores", 1, "--farming-chain-us-per-member", 1000,
                       "--farming-filter-bits", 9, "--farming-future-filter-bits", 9]))
    cached = plan(run([*profile_command, "--farming-cores", 1,
                       "--farming-filter-bits", 9, "--farming-future-filter-bits", 9,
                       "--farming-reader", "cached", "--farming-index-cache-bytes", 268435456]))
    assert 0 < cores["expected_cpu_utilization"] < low["expected_cpu_utilization"], (low, cores)
    assert 0 < filtered["expected_cpu_utilization"] < low["expected_cpu_utilization"], (low, filtered)
    assert 0 < workers["expected_worker_utilization"] < low["expected_worker_utilization"], (low, workers)
    assert 0 < faster["expected_cpu_utilization"] < low["expected_cpu_utilization"], (low, faster)
    assert cached["expected_cpu_utilization"] < low["expected_cpu_utilization"], (low, cached)
    assert cached["reader"] == "cached" and cached["index_cache_bytes"] > 0, cached
    for value in (low, cores, filtered, workers, faster, cached):
        lane = value["destinations"][0]
        assert lane["members"] >= lane["files"] > 0 and lane["group_members"] == 16, value
        assert value["feasible"] and math.isfinite(value["expected_cpu_utilization"]), value
    assert not list(profiles[0].iterdir())
    results["plans"].extend({"case": name, **value} for name, value in
                            (("single core", low), ("shared CPU budget", cores),
                             ("stronger filter", filtered), ("lookup worker budget", workers),
                             ("faster individual core", faster), ("persistent index cache", cached)))
    print("PASS keyless plans, shared capacity and quantitative reader-profile sensitivity", flush=True)

    # Neither preference may turn a response deadline into a soft objective.
    # The invalid GPU selection proves refusal precedes backend startup too.
    for objective in ("energy", "latency"):
        refused = directories("infeasible-" + objective, 2)
        command = [args.grow, *options(refused), *keys, *construction,
                   "--group-members", 1, "--max-total-members", 1,
                   "--farming-objective", objective, "--farming-deadline-ms", 1,
                   "--backend", "gpu", "--device", 2147483647]
        before = snapshot(refused)
        preview = plan(run([*command, "--plan-only"], 1))
        applied = plan(run(command, 1))
        assert not preview["feasible"] and applied == preview, (preview, applied)
        assert snapshot(refused) == before and all(not list(directory.iterdir()) for directory in refused)
        results["rejections"].append("infeasible " + objective + " preview/apply precedes publication and backend")

    # A farming option explicitly opts a fixed-N single directory into the
    # planner; the legacy fixed-N case below still has no farming options.
    opted = directories("fixed-planner-opt-in")
    opted_command = [args.grow, *options(opted), *construction, "--group-members", 2,
                     "--max-total-members", 1, "--max-groups", 1,
                     "--farming-objective", "latency", "--farming-cpu-work-weight", 2,
                     "--farming-io-work-weight", 3, "--farming-max-eligible-groups", 2]
    opted_preview = plan(run([*opted_command, "--plan-only"]))
    opted_result = run([*opted_command, *keys])
    assert plan(opted_result) == opted_preview and farming_record(opted[0], "grow-farm.plan").exists()
    assert opted_preview["objective"] == "latency" and opted_preview["cpu_work_weight"] == 2
    assert opted_preview["io_work_weight"] == 3 and opted_preview["max_eligible_groups"] == 2
    before = snapshot(opted)
    for changed in (["--farming-objective", "energy"], ["--farming-cpu-work-weight", 3],
                    ["--farming-io-work-weight", 4], ["--farming-max-eligible-groups", 3]):
        run([*opted_command, *keys, "--resume", *changed], 1)
        assert snapshot(opted) == before
    omitted = [args.grow, *options(opted), *keys, *construction, "--group-members", 2,
               "--max-total-members", 1, "--max-groups", 1, "--resume"]
    repeated = run([*omitted, "--backend", "gpu", "--device", 2147483647])
    assert same_saved_plan(opted_preview, plan(repeated), gpu_idle=True)
    assert metrics(repeated)["generated_members"] == 0
    assert snapshot(opted) == before
    run([*omitted, "--group-members", 3], 1)
    assert snapshot(opted) == before
    results["recovery"].append("fixed-N planner opt-in and frozen objective/weights/eligible-group limit")

    pending = directories("single-pending-fixed-plan")
    pending_command = [args.grow, *options(pending), *keys, *construction,
                       "--group-members", 2, "--max-total-members", 1, "--max-groups", 1]
    run([*pending_command, "--farming-objective", "latency"], 86, "farm-plan-before-publication")
    before = snapshot(pending)
    run([*pending_command, "--resume", "--group-members", 3], 1)
    assert snapshot(pending) == before, "pending saved protocol was modified by mismatching fixed N"
    recovered = run([*pending_command, "--resume"])
    assert plan(recovered)["objective"] == "latency" and header(outputs(pending[0])[0])[3] == 1
    assert farming_record(pending[0], "grow-farm.plan").exists() and not farming_record(pending[0], "grow-farm.plan.next").exists()
    results["recovery"].append("published and pending fixed-N farm resumes retain omitted saved farming options")

    # Each extra family would fit separately, but the simultaneous requested
    # extensions must count against the same physical resource together.
    joint = directories("joint-family-constraint", 2)
    joint_command = [args.grow, *options(joint), *keys, *construction,
                     "--group-members", 1, "--collection", 0,
                     "--max-total-members", 1, "--max-groups", 2,
                     "--farming-max-eligible-groups", 3]
    original = plan(run(joint_command))
    assert original["certified_max_eligible_groups"] == 2, original
    # A read-only admission forecast must find the same published members
    # as the writer, regardless of what the owner named the files.
    outputs(joint[0])[0].rename(joint[0] / "renamed.gplot")
    before = snapshot(joint)
    preview = plan(run([*joint_command, "--resume", "--max-total-members", 2, "--plan-only"], 1))
    applied = plan(run([*joint_command, "--resume", "--max-total-members", 2,
                        "--backend", "gpu", "--device", 2147483647], 1))
    assert preview["gpu_inventory"] == "not-required"
    assert not applied["feasible"] and applied == {**preview, "gpu_inventory": "deferred"}, (preview, applied)
    assert applied["extent_assessment"]["certified_max_eligible_groups"] == 4, applied
    assert snapshot(joint) == before and all(len(outputs(directory)) == 1 for directory in joint)
    results["rejections"].append("joint shared-resource new-family extensions exceed the frozen eligible-group limit")
    print("PASS hard-deadline refusal, fixed-N planner opt-in and joint family admission", flush=True)

    # Omitting group-members selects the new directory default. Its actual
    # output must follow the reported plan and ordinary upstream file format.
    single = directories("automatic-single")
    single_command = [args.grow, *options(single), *keys, *construction,
                      "--max-total-members", 3, "--max-groups", 3]
    first = run(single_command)
    single_plan = plan(first)
    bounded(metrics(first), single, args.max_ram)
    counts, _ = memberships(single, single_plan)
    assert sum(counts[0]) == 3 and farming_record(single[0], "grow-farm.plan").is_file()
    assert farming_record(single[0], "grow-farm.plan").stat().st_mode & 0o777 == 0o600
    assert SEED in farming_record(single[0], "grow-farm.plan").read_text()
    nested = single[0] / "reader subdirectory"
    nested.mkdir()
    try:
        for directory in (single[0], nested):
            before = snapshot(single)
            refused = run([args.grow, directory, "--seed", OTHER_SEED, "--farmer-pk", FARMER, "--pool-ph", POOL,
                           *construction, "--group-members", 1, "--max-total-members", 1], code=1)
            assert "saved farming job" in refused.stderr and snapshot(single) == before
    finally:
        nested.rmdir()

    automatic = directories("automatic-multiple", 2)
    automatic_result = run([args.grow, *options(automatic), *keys, *construction,
                            "--max-total-members", 3, "--max-groups", 3])
    automatic_plan = plan(automatic_result)
    automatic_counts, _ = memberships(automatic, automatic_plan)
    assert all(sum(lane) == 3 for lane in automatic_counts)
    bounded(metrics(automatic_result), automatic, args.max_ram)

    # Existing fixed-size single-directory rollover remains the old protocol.
    legacy = directories("legacy-fixed")
    old = run([args.grow, *options(legacy), *keys, *construction,
               "--group-members", 2, "--max-total-members", 3])
    assert not any(value.get("farming_plan") for value in reports(old))
    assert [header(path)[3] for path in outputs(legacy[0])] == [2, 1]
    assert not farming_record(legacy[0], "grow-farm.plan").exists()
    assert not (legacy[0] / "grow-farm.plan").exists()
    assert farming_record(legacy[0], "grow-rollover.extent").is_file()
    explicit_file = root / "explicit.gplot"
    file_result = run([args.grow, explicit_file, *keys, *construction, "--max-members", 1])
    assert not any(value.get("farming_plan") for value in reports(file_result))
    assert header(explicit_file)[3] == 1
    results["recovery"].append("explicit file and legacy fixed rollover preserve their protocols")

    # Multiple directories use planned rollover even with an explicit file
    # size. On one resource, shared families must have unique collection numbers.
    multiple = directories("multiple", 2)
    command = [args.grow, *options(multiple), *keys, *construction,
               "--group-members", 2, "--max-total-members", 5, "--max-groups", 3]
    grown = run(command)
    saved_plan = plan(grown)
    bounded(metrics(grown), multiple, args.max_ram)
    counts, families = memberships(multiple, saved_plan, [[2, 2, 1], [2, 2, 1]])
    assert saved_plan["destinations"][0]["resource"] == saved_plan["destinations"][1]["resource"]
    if saved_plan["destinations"][0]["collection_slots"] > 1:
        assert any(len(values) > 1 for values in families.values()), "planned shared families were not emitted"
    for directory in multiple:
        assert set(directory.iterdir()) == {*outputs(directory), directory / ".xchplot2"}
        assert set((directory / ".xchplot2").iterdir()) == {farming_record(directory)}
        assert (directory / ".xchplot2").stat().st_mode & 0o777 == 0o700
        assert farming_record(directory, "grow-farm.plan").read_bytes() == farming_record(multiple[0], "grow-farm.plan").read_bytes()
    before = snapshot(multiple)
    repeated = run([*command, "--resume", "--backend", "gpu", "--device", 2147483647])
    assert metrics(repeated)["generated_members"] == 0 and snapshot(multiple) == before
    assert same_saved_plan(saved_plan, plan(repeated), gpu_idle=True)
    results["recovery"].append("planned multi-group fill, terminal partial and producer-free no-op")

    # Preview and apply must reserve the same manifest space. Resume with no
    # remaining capacity must also stay idle when a scratch pool is present.
    for scratch_enabled in (False, True):
        mode = "scratch" if scratch_enabled else "no-scratch"
        boundary = directories("exact-capacity-" + mode, 2)
        scratch = root / ("scratch-" + mode)
        scratch.mkdir(mode=0o700)
        extra = ["--temp-dir", scratch] if scratch_enabled else []
        boundary_command = [args.grow, *options(boundary), *construction, *extra,
                            "--group-members", 1, "--max-total-members", 1,
                            "--max-groups", 1, "--construction", "incremental"]
        preview = plan(run([*boundary_command, "--plan-only"]))
        applied = run([*boundary_command, *keys])
        assert plan(applied) == preview, "keyless preview differs from applied plan"
        before = snapshot(boundary)
        exact_capacity = occupied_bytes(boundary)
        idle = run([*boundary_command, *keys, "--resume", "--capacity-bytes", exact_capacity,
                    "--max-total-members", 3, "--max-groups", 3,
                    "--backend", "gpu", "--device", 2147483647])
        assert metrics(idle)["generated_members"] == 0 and metrics(idle)["stop_reason"] == "capacity"
        bounded(metrics(idle), boundary, args.max_ram)
        assert snapshot(boundary) == before and not list(scratch.iterdir())
        for changed in (["--k", 20], ["--strength", 3]):
            run([*boundary_command, "--plan-only", *changed], 1)
            assert snapshot(boundary) == before, "incompatible preview changed outputs"

        # Resume one completed lane beside one unfinished lane. The completed
        # lane needs no engine, including when a scratch pool is available.
        mixed = directories("idle-active-" + mode, 2)
        mixed_command = [args.grow, *options(mixed), *construction, *extra,
                         "--group-members", 1, "--max-total-members", 1,
                         "--max-groups", 1, "--construction", "incremental"]
        mixed_plan = plan(run([*mixed_command, "--plan-only"]))
        run([*mixed_command, *keys], 86, "publication-renamed")
        completed = {path: digest(path) for directory in mixed for path in outputs(directory)
                     if path.read_bytes()[4] == 2}
        assert len(completed) == 1
        result = run([*mixed_command, *keys, "--resume"])
        bounded(metrics(result), mixed, args.max_ram)
        assert same_saved_plan(mixed_plan, plan(result))
        assert all(digest(path) == saved for path, saved in completed.items())
        assert metrics(result)["generated_members"] > 0
        assert not list(scratch.iterdir())
        results["recovery"].append("preview, exact capacity and idle lane with " + mode)

    limited = directories("capacity", 2)
    capacity = occupied_bytes(multiple) - min(charge(outputs(directory)[-1]) for directory in multiple)
    limited_result = run([args.grow, *options(limited), *keys, *construction,
                          "--group-members", 2, "--max-total-members", 5,
                          "--max-groups", 3, "--capacity-bytes", capacity])
    limited_metrics = metrics(limited_result)
    bounded(limited_metrics, limited, args.max_ram)
    assert limited_metrics["members"] < sum(sum(lane) for lane in counts), limited_metrics
    assert limited_metrics["stop_reason"] == "capacity", limited_metrics
    before = snapshot(limited)
    stopped = run([args.grow, *options(limited), *keys, *construction,
                   "--group-members", 2, "--max-total-members", 5,
                   "--max-groups", 3, "--capacity-bytes", capacity, "--resume"])
    assert metrics(stopped)["stop_reason"] == "capacity" and snapshot(limited) == before
    results["rejections"].append("shared aggregate capacity includes immutable plan and completed files")

    references = root / "references"
    references.mkdir(mode=0o700)
    for lane, directory in enumerate([*single, *automatic, *multiple, *limited]):
        for ordinal, path in enumerate(outputs(directory)):
            results["parity"].append({"lane": lane, "file": ordinal,
                                       **canonical(args, path, references / f"{lane}-{ordinal}")})
    print("PASS planned ordinary files, independent CPU byte parity and full proofs", flush=True)

    # Save a partial job, then change plotting RAM and available filesystem
    # space. The immutable plan must survive while the last file can extend.
    partial = directories("partial", 2)
    partial_command = [args.grow, *options(partial), *keys, *construction,
                       "--group-members", 2, "--collection", 0, "--farming-max-eligible-groups", 16,
                       "--max-total-members", 1, "--max-groups", 2]
    initial = run(partial_command)
    initial_plan = plan(initial)
    manifest = farming_record(partial[0], "grow-farm.plan")
    saved_manifest = digest(manifest), manifest.stat().st_mtime_ns
    bounded_ram = min(args.max_ram, 268435456)
    unrelated = root / "unrelated-allocation"
    with unrelated.open("xb") as stream:
        stream.write(b"x" * 1048576)
        stream.flush()
        os.fsync(stream.fileno())
    continued = run([*partial_command, "--resume", "--max-total-members", 3,
                     "--max-host-ram", bounded_ram, "--capacity-bytes", 90000000])
    assert frozen_plan(plan(continued)) == frozen_plan(initial_plan)
    assert plan(continued)["extent_assessment"]["feasible"], continued.stdout
    assert metrics(continued)["farming_certified_max_eligible_groups"] == 4, continued.stdout
    assert metrics(continued)["farming_response_bound_seconds"] <= min(initial_plan["deadline_seconds"], initial_plan["challenge_seconds"])
    assert (digest(manifest), manifest.stat().st_mtime_ns) == saved_manifest
    memberships(partial, initial_plan, [[2, 1], [2, 1]])
    bounded(metrics(continued), partial, bounded_ram)
    for lane, directory in enumerate(partial):
        for ordinal, path in enumerate(outputs(directory)):
            results["parity"].append({"case": "partial continuation", "lane": lane, "file": ordinal,
                                       **canonical(args, path, references / f"partial-{lane}-{ordinal}")})
    results["recovery"].append("shared-resource frozen layout extends partial files and new families beyond forecast")

    # Every saved output is audited before an earlier lane can grow.
    last = outputs(partial[-1])[-1]
    renamed = last.rename(last.with_name("extended group.gplot"))
    try:
        before = snapshot(partial)
        blocked = run([args.plotter, "grow", renamed, "--max-members", 4, *construction], 2)
        assert "saved farming job" in blocked.stderr and snapshot(partial) == before, blocked.stderr
    finally:
        renamed.rename(last)
    continuation = [*partial_command, "--resume", "--max-total-members", 4]
    for extra in (["--seed", OTHER_SEED], ["--farming-cores", initial_plan["harvester_cores"] + 1],
                  ["--farming-lookup-workers", initial_plan["lookup_workers"] + 1],
                  ["--farming-memory-bytes", initial_plan["memory_bytes"] + 1],
                  ["--farming-chain-us-per-member", 1000], ["--farming-index-ns-per-entry", 100],
                  ["--farming-reader", "cached"], ["--group-members", 3],
                  ["--collection", 7]):
        before = snapshot(partial)
        run([*continuation, *extra], 1)
        assert snapshot(partial) == before, "incompatible resume mutated a saved output"
    before = snapshot(partial)
    reordered = run([args.grow, *options(list(reversed(partial))), *keys, *construction,
                     "--group-members", 2, "--max-total-members", 3, "--resume"])
    assert frozen_plan(plan(reordered)) == frozen_plan(initial_plan)
    assert snapshot(partial) == before, "reordered destinations mutated outputs"
    late = outputs(partial[-1])[-1]
    with late.open("r+b") as stream:
        original = stream.read(1)
        stream.seek(0)
        stream.write(b"!")
    before = snapshot(partial)
    run(continuation, 1)
    assert snapshot(partial) == before, "late corruption was detected after an earlier mutation"
    with late.open("r+b") as stream:
        stream.write(original)
    saved = manifest.read_bytes()
    manifest.write_bytes(b"!" + saved[1:])
    before = snapshot(partial)
    run(continuation, 1)
    assert snapshot(partial) == before, "invalid plan changed output files"
    manifest.write_bytes(saved)
    results["rejections"].extend(["changed keys/profile/layout", "changed destination order",
                                  "late corrupt output before mutation", "corrupt plan checksum"])

    existing_charge = occupied_bytes(partial)
    before = snapshot(partial)
    run([*continuation, "--capacity-bytes", existing_charge - 1], 1)
    assert snapshot(partial) == before, "lowered capacity below saved charges changed outputs"
    narrow_capacity = existing_charge + sum(charge(outputs(directory)[0]) for directory in partial)
    prior_hashes = {path: digest(path) for directory in partial for path in outputs(directory)}
    narrowed = run([*continuation, "--max-total-members", 7, "--max-groups", 4,
                    "--capacity-bytes", narrow_capacity])
    narrowed_metrics = metrics(narrowed)
    bounded(narrowed_metrics, partial, args.max_ram)
    assert narrowed_metrics["capacity_bytes"] <= narrow_capacity, narrowed_metrics
    assert 6 <= narrowed_metrics["members"] < 14, narrowed_metrics
    assert narrowed_metrics["stop_reason"] == "capacity", narrowed_metrics
    assert frozen_plan(plan(narrowed)) == frozen_plan(initial_plan) and digest(manifest) == hashlib.sha256(saved).hexdigest()
    for lane, directory in enumerate(partial):
        for ordinal, path in enumerate(outputs(directory)):
            if prior_hashes.get(path) != digest(path):
                results["parity"].append({"case": "narrow capacity rollover", "lane": lane, "file": ordinal,
                                           **canonical(args, path, references / f"narrow-{lane}-{ordinal}")})
    before = snapshot(partial)
    unchanged = run([*continuation, "--max-total-members", 7, "--max-groups", 4,
                     "--capacity-bytes", narrow_capacity])
    assert metrics(unchanged)["stop_reason"] == "capacity" and snapshot(partial) == before
    results["rejections"].extend(["resume cap below existing charges", "narrow aggregate continuation across rollover"])
    print("PASS immutable layout resume and complete pre-mutation audits", flush=True)

    # The ordinary in-file durability protocols remain responsible for live
    # progress. Resume each interrupted stage using the same saved farm plan.
    for point in ("stage-run-committed", "stage-pack-committed", "published:2"):
        interrupted = directories(point.replace(":", "-"), 2)
        recovery_command = [args.grow, *options(interrupted), *keys, *construction,
                            "--group-members", 2, "--max-total-members", 3,
                            "--max-groups", 2, "--batch-members", 1,
                            "--construction", "staged" if point.startswith("stage-") else "incremental"]
        run(recovery_command, 86, point)
        manifest = farming_record(interrupted[0], "grow-farm.plan")
        original_plan = digest(manifest)
        recovered = run([*recovery_command, "--resume"])
        assert digest(manifest) == original_plan
        bounded(metrics(recovered), interrupted, args.max_ram)
        memberships(interrupted, plan(recovered), [[2, 1], [2, 1]])
        # Same seed, resource and layout give the same ordinary files as the
        # independently checked earlier multi-directory run.
        for lane, directory in enumerate(interrupted):
            for ordinal, path in enumerate(outputs(directory)):
                control = outputs(multiple[lane])[ordinal]
                if header(control) == header(path):
                    assert digest(path) == digest(control), (point, lane, ordinal)
                else:
                    results["parity"].append({"point": point, "lane": lane, "file": ordinal,
                                               **canonical(args, path, references / f"{point.replace(':', '-')}-{lane}-{ordinal}")})
        before = snapshot(interrupted)
        idle = run([*recovery_command, "--resume"])
        assert metrics(idle)["generated_members"] == 0 and snapshot(interrupted) == before
        results["recovery"].append({"point": point, "members": metrics(recovered)["members"]})
    print("PASS staged, packing and ordinary publication interruption recovery", flush=True)

    saved_external_pairs(args, root, references, results, construction)

    for point in ("farm-plan-before-publication", "farm-plan-all-staged", "farm-plan-published"):
        interrupted = directories(point, 2)
        recovery_command = [args.grow, *options(interrupted), *keys, *construction,
                            "--group-members", 2, "--max-total-members", 1, "--max-groups", 1]
        run(recovery_command, 86, point)
        assert all(not outputs(directory) for directory in interrupted), "plan publication started plotting early"
        published = farming_record(interrupted[0], "grow-farm.plan")
        if point != "farm-plan-published":
            pending = farming_record(interrupted[0], "grow-farm.plan.next")
            assert pending.is_file() and SEED in pending.read_text()
            assert pending.stat().st_mode & 0o777 == 0o600
            assert not published.exists()
        else:
            assert published.is_file() and farming_record(interrupted[1], "grow-farm.plan.next").read_bytes() == published.read_bytes()
        if point == "farm-plan-all-staged":
            copies = [farming_copy(farming_record(directory, "grow-farm.plan.next")) for directory in interrupted]
            assert all(value == copies[0] for value in copies), "all-staged barrier omitted a complete plan replica"
        recovered = run([*recovery_command, "--resume"])
        assert all(farming_record(directory, "grow-farm.plan").read_bytes() == published.read_bytes() and
                   not farming_record(directory, "grow-farm.plan.next").exists() for directory in interrupted)
        memberships(interrupted, plan(recovered), [[1], [1]])
        bounded(metrics(recovered), interrupted, args.max_ram)
        for lane, directory in enumerate(interrupted):
            results["parity"].append({"point": point, "lane": lane,
                                       **canonical(args, outputs(directory)[0], references / f"{point}-{lane}")})
        results["recovery"].append({"point": point, "members": metrics(recovered)["members"]})
    print("PASS durable farming-plan publication interruption recovery", flush=True)

    for point in ("farm-extent-all-staged", "farm-extent-one-published", "farm-extent-published"):
        interrupted = directories(point, 2)
        recovery_command = [args.plotter, "fill", *interrupted, "--compute", "off", "--json", *keys, *construction,
                            "--max-total-members", 2, "--max-groups", 2, "--destination-temp", "off"]
        forecast = plan(run([*recovery_command, "--plan-only"]))
        assert forecast["fill_policy"] == "capacity-with-joint-admission", forecast
        published = [farming_record(directory, "grow-farm.plan") for directory in interrupted]
        # Retain the original replicated v8 extent-publication contract. Stop
        # after both initial copies exist but before construction, then encode
        # the qualified older fixture without dropping any identity or extent.
        run(recovery_command, 86, "farm-plan-published:2")
        initial = [farming_copy(path) for path in published]
        assert all(value == initial[0] for value in initial) and not any(outputs(path) for path in interrupted)
        legacy = farming_fixtures()["rewrite_plan"](initial[0], schema=8)
        for path in published:
            path.write_bytes(legacy)
        legacy_command = [*recovery_command, "--resume"]
        run(legacy_command, 86, point)
        pending = [farming_record(directory, "grow-farm.plan.next") for directory in interrupted]
        current = [farming_copy(path) for path in published]
        if point == "farm-extent-all-staged":
            staged = [farming_copy(path) for path in pending]
            assert all(value == current[0] for value in current), "extent staging replaced a published parent early"
            assert all(value == staged[0] for value in staged) and staged[0] != current[0], \
                "extent all-staged barrier omitted the same complete revision on every destination"
        elif point == "farm-extent-one-published":
            assert not pending[0].exists() and farming_copy(pending[1]) == current[0]
            assert current[0] != current[1], "extent interruption did not preserve its unpublished parent replica"
        else:
            assert all(value == current[0] for value in current) and all(not path.exists() for path in pending)
        recovered = run(legacy_command)
        check_resumed_fill(forecast, recovered)
        copies = [farming_copy(path) for path in published]
        assert all(value == copies[0] for value in copies) and all(not path.exists() for path in pending)
        bounded(metrics(recovered), interrupted, args.max_ram)
        counts, _ = memberships(interrupted, plan(recovered))
        assert all(sum(lane) == 2 for lane in counts), counts
        for lane, directory in enumerate(interrupted):
            for ordinal, path in enumerate(outputs(directory)):
                results["parity"].append({"point": point, "lane": lane, "file": ordinal,
                                           **canonical(args, path, references / f"{point}-{lane}-{ordinal}")})
        before = snapshot(interrupted, observations=False)
        idle = run(legacy_command)
        assert metrics(idle)["generated_members"] == 0 and snapshot(interrupted, observations=False) == before
        results["recovery"].append({"point": point, "schema": 8, "members": metrics(recovered)["members"]})
    print("PASS legacy replicated capacity-extent interruption recovery and ordinary parity", flush=True)

    for point in ("farm-progress-staged", "farm-progress-renamed", "farm-progress-published", "published"):
        interrupted = directories("local-" + point, 2)
        recovery_command = [args.plotter, "fill", *interrupted, "--compute", "off", "--json", *keys, *construction,
                            "--construction", "incremental", "--max-total-members", 2, "--max-groups", 2]
        forecast = plan(run([*recovery_command, "--plan-only"]))
        run(recovery_command, 86, "farm-plan-published:2")
        published = [farming_record(directory, "grow-farm.plan") for directory in interrupted]
        originals = [farming_copy(path) for path in published]
        assert all(re.match(rb"ordinary-group-farming-v14 pos2-1\.0 (?:11-policy-)?10\n", record) and record == originals[0] for record in originals)
        continuation = [*recovery_command, "--resume"]
        committed = {}
        if point in ("farm-progress-renamed", "farm-progress-published"):
            # Replace an existing journal after native work has committed;
            # the staged case above also covers first journal creation.
            run(continuation, 86, "publication-renamed")
            committed = {path: (digest(path), path.stat().st_ino)
                         for directory in interrupted for path in outputs(directory)}
            assert committed, "native publication interruption committed no ordinary file"
            run(continuation, 86, point)
        else:
            run(continuation, 86, point)
        assert all((digest(path), path.stat().st_ino) == saved for path, saved in committed.items())
        assert [farming_copy(path) for path in published] == originals, "local progress interruption republished the global grant"
        assert all(not farming_record(directory, "grow-farm.plan.next").exists() for directory in interrupted)
        pending = [farming_record(directory, "grow-farm.progress.next") for directory in interrupted]
        if point == "farm-progress-staged":
            assert any(path.is_file() for path in pending), "local journal staging left no durable replacement"
        observed = [progress_record(path) for directory in interrupted
                    for path in (farming_record(directory, "grow-farm.progress"), farming_record(directory, "grow-farm.progress.next"))
                    if path.is_file()]
        assert observed and all(item["version"] == 2 for item in observed)
        recovered = run(continuation)
        assert all((digest(path), path.stat().st_ino) == saved for path, saved in committed.items())
        check_resumed_fill(forecast, recovered)
        assert [farming_copy(path) for path in published] == originals, "local journal recovery republished the global grant"
        assert all(not path.exists() for path in pending)
        bounded(metrics(recovered), interrupted, args.max_ram)
        counts, _ = memberships(interrupted, plan(recovered))
        assert all(sum(lane) == 2 for lane in counts), counts
        for lane, directory in enumerate(interrupted):
            journal = progress_record(farming_record(directory, "grow-farm.progress"))
            assert journal["version"] == 2 and int(journal["summary"][3]) == sum(counts[lane])
            for ordinal, path in enumerate(outputs(directory)):
                results["parity"].append({"point": point, "schema": 10, "lane": lane, "file": ordinal,
                    **canonical(args, path, references / f"local-{point}-{lane}-{ordinal}")})
        before = snapshot(interrupted, observations=False)
        idle = run(continuation)
        assert metrics(idle)["generated_members"] == 0 and snapshot(interrupted, observations=False) == before
        results["recovery"].append({"point": point, "schema": 10, "members": metrics(recovered)["members"]})
    print("PASS independent journal/native interruption recovery, bounded observations and ordinary parity", flush=True)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("grow", type=Path)
    parser.add_argument("plotter", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("--backend", choices=("cpu", "gpu", "auto"), default="cpu")
    parser.add_argument("--max-host-ram", dest="max_ram", type=int, default=536870912)
    parser.add_argument("--work-dir", type=Path)
    parser.add_argument("--results", type=Path)
    parser.add_argument("--replacement-grow", type=Path,
                        help="also check a compatible reference build with a different source identity")
    args = parser.parse_args()
    for name in ("grow", "plotter", "reference"):
        setattr(args, name, getattr(args, name).resolve())
    if args.replacement_grow:
        args.replacement_grow = args.replacement_grow.resolve()
    if args.work_dir:
        directory = args.work_dir.resolve()
        directory.mkdir(mode=0o700)
        results = check(args, directory)
        destination = args.results or directory / "results.json"
        destination.write_text(json.dumps(results, indent=2) + "\n")
    else:
        with tempfile.TemporaryDirectory(prefix="xchplot2-grow-farming-") as temporary:
            results = check(args, Path(temporary))
        if args.results:
            args.results.write_text(json.dumps(results, indent=2) + "\n")
    print("directory farming plans, ordinary parity, bounds and recovery checks passed")


if __name__ == "__main__":
    main()
