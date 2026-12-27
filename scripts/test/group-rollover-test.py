#!/usr/bin/env python3
"""Key-derived rollover, aggregate capacity, private outputs and durable resume."""

import argparse
import fcntl
from functools import cache
import hashlib
import json
import os
import re
from pathlib import Path
import shutil
import struct
import subprocess
import tempfile


# Public BLS12-381 generator and disposable deterministic test keys, as in the
# existing group and CLI recovery checks. No user key material is needed.
FARMER = "97f1d3a73197d7942695638c4fa9ac0fc3688c4f9774b905a14e3a3f171bac586c55e83ff97a1aeffb3af00adb22c6bb"
SEED = "aa" * 32
POOL = "42" * 32
HEADER = struct.Struct("<4sB32sBBHBQB")


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def run(command, code=0, point=None, **kwargs):
    env = dict(os.environ)
    env.pop("XCHPLOT2_GROW_FAILPOINT", None)
    if point:
        env["XCHPLOT2_GROW_FAILPOINT"] = point
    result = subprocess.run([str(arg) for arg in command], capture_output=True,
                            text=True, env=env, **kwargs)
    assert result.returncode == code, (result.returncode, result.stdout, result.stderr)
    assert SEED not in result.stdout + result.stderr, "private seed exposed in output"
    return result


def report(result):
    return json.loads(result.stdout.splitlines()[-1])


@cache
def expected_group(reference, ordinal):
    subseed = hashlib.sha256(bytes.fromhex(SEED) + ordinal.to_bytes(8, "little")).hexdigest()
    rows = run([reference, "prepare", 18, 2, 7, 1], input=f"{subseed} {FARMER} {POOL}\n").stdout.splitlines()
    return tuple(rows[0].split()), rows[1]


def outputs(args, directory):
    files = list(directory.glob("*.gplot"))
    # The normal prefix and the missing-interior control can differ by one
    # ordinal. Read the actual identities before assigning their test order.
    order = {expected_group(args.reference, i)[0][0]: i for i in range(len(files) + 1)}
    def ordinal(path):
        with path.open("rb") as file:
            return order[HEADER.unpack(file.read(HEADER.size))[2].hex()]
    return sorted(files, key=ordinal)


def snapshot(directory):
    return {path.name: (digest(path), path.stat().st_size, path.stat().st_mtime_ns,
                        path.stat().st_ino) for path in directory.glob("*.gplot")}


def clone(source, target):
    target.mkdir(mode=0o700)
    for path in source.glob("*.gplot"):
        # Reflinks would exercise the shared-extent guard rather than rollover.
        copy = target / path.name
        with path.open("rb") as old, copy.open("xb") as new:
            shutil.copyfileobj(old, new, 1048576)
            new.flush()
            os.fsync(new.fileno())
        copy.chmod(0o600)
    return target


def check_memberships(args, directory, historical=False):
    counts = []
    ids = []
    for ordinal, path in enumerate(outputs(args, directory)):
        with path.open("rb") as file:
            magic, version, group, k, strength, count, meta, index, memo_size = HEADER.unpack(
                file.read(HEADER.size))
            memo = file.read(memo_size)
        assert (magic, version, k, strength, meta) == (b"PoS2", 2, 18, 2, 7)
        assert 0 < count <= 2 and HEADER.size + memo_size < index < path.stat().st_size
        # Match the production C ABI's documented base_seed || idx_le_u64
        # derivation, then ask its existing group tool for the identity.
        expected, first = expected_group(args.reference, ordinal)
        assert (group.hex(), memo.hex()) == expected, "rollover identity differs from key derivation"
        cni = rf"gplot-{group.hex()}-s02-m007-x{count:05d}-\d{{4}}-\d{{2}}-\d{{2}}-\d{{2}}-\d{{2}}\.gplot"
        assert re.fullmatch(cni, path.name) or (historical and path.name in (
            f"grow-group-{ordinal:020d}.gplot", f"grow-group-{ordinal:020d}-p{first}.gplot")), path
        assert path.stat().st_mode & 0o777 == 0o600
        assert path.stat().st_nlink == 1
        ids.append(group)
        counts.append(count)
    assert len(set(ids)) == len(ids), "rollover duplicated a group identity"
    metadata = directory / ".xchplot2"
    expected = {*outputs(args, directory), metadata}
    index = directory / f".xchplot2-work-{os.geteuid()}"
    if index.is_dir():
        assert not any(index.iterdir()), "completed rollover still has a pending filename claim"
        expected.add(index)
    assert set(directory.iterdir()) == expected
    extent = metadata / "grow-rollover.extent"
    assert extent.is_file() and extent.stat().st_mode & 0o777 == 0o600
    record = extent.read_bytes()
    assert hashlib.sha256(record[:-65]).hexdigest().encode() == record[-65:-1]
    assert SEED.encode() not in record
    return counts


def check_bounded(args, metrics):
    assert metrics["rollover"] is True
    assert metrics["accounted_file_bytes"] <= metrics["capacity_bytes"], metrics
    assert metrics["peak_file_bytes"] <= metrics["capacity_bytes"], metrics
    assert metrics["peak_modeled_bytes"] <= args.max_ram, metrics
    if args.backend == "cpu":
        assert metrics["generation_overlap_batches"] == 0, metrics


def check_canonical(args, path, work):
    with path.open("rb") as file:
        _, _, group, _, _, count, _, _, memo_size = HEADER.unpack(file.read(HEADER.size))
        memo = file.read(memo_size).hex()
    work.mkdir(mode=0o700)
    raw = []
    for member in range(count):
        name = f"{member}.plot2"
        run([args.plotter, "test", 18, group.hex(), 2, member, 7, 0,
             "--raw", "--out", work, "--out-name", name, "--memo", memo,
             "--config", os.devnull])
        raw.append(work / name)
    inputs = work / "group.inputs"
    inputs.write_text(f"18 2 7 {group.hex()} {memo}\n" +
                      "".join(json.dumps(str(p)) + "\n" for p in raw))
    reference = work / "reference.gplot"
    run([args.reference, "assemble-only", inputs, reference, 512])
    assert digest(path) == digest(reference), "rollover bytes differ from normal assembly"
    proof = run([args.plotter, "verify", path, "--full", "--trials", 32,
                 "--config", os.devnull])
    assert "full proofs validated" in (proof.stdout + proof.stderr).lower()
    (work / "proof.log").write_text(proof.stdout + proof.stderr)
    return count, digest(path)


def check_pending_pairs(args, root):
    common = [args.grow, "--group-members", 2, "--seed", SEED,
              "--farmer-pk", FARMER, "--pool-ph", POOL, "--k", 18,
              "--strength", 2, "--collection", 7, "--backend", "cpu",
              "--batch-members", 2, "--workers", 2, "--max-host-ram", args.max_ram,
              "--capacity-bytes", 67108864, "--construction", "external"]
    root.mkdir(mode=0o700)

    def stage_next(directory, scratch, ordinal, point, identity_ordinal=None, count=1):
        index = ordinal if identity_ordinal is None else identity_ordinal
        subseed = hashlib.sha256(bytes.fromhex(SEED) + index.to_bytes(8, "little")).hexdigest()
        identity = run([args.reference, "prepare", 18, 2, 7, 1],
                       input=f"{subseed} {FARMER} {POOL}\n").stdout.splitlines()[0].split()
        if point == "external-run-after-checkpoint":
            point += f":{count}"
        run([args.grow, directory / f"grow-group-{ordinal:020d}.gplot", "--group-id", identity[0],
             "--memo", identity[1], "--k", 18, "--strength", 2, "--collection", 7,
             "--max-members", count + 1, "--batch-members", 1, "--construction", "external",
             "--temp-dir", scratch, "--backend", "cpu", "--workers", 1,
             "--capacity-bytes", 33554432, "--max-host-ram", args.max_ram], code=86, point=point)

    def saved(case, members=2, next_point="external-run-after-checkpoint", wrong=False, third=False):
        work = root / case
        work.mkdir(mode=0o700)
        directory = work / "outputs"
        directory.mkdir(mode=0o700)
        current = work / "current-scratch"
        current.mkdir(mode=0o700)
        future = work / "next-scratch"
        future.mkdir(mode=0o700)
        # The extra unstarted member keeps the acknowledged prefix at a run
        # checkpoint before the terminal batch can pack directly to the target.
        stage_next(directory, current, 0, "external-run-after-checkpoint", count=members)
        stage_next(directory, future, 1, next_point, 9 if wrong else None)
        if third:
            extra = work / "third-scratch"
            extra.mkdir(mode=0o700)
            stage_next(directory, extra, 2, "external-run-after-checkpoint")
        return directory, current, future

    def tree(work):
        return {str(path.relative_to(work)): (digest(path), path.stat().st_size,
                                             path.stat().st_mtime_ns, path.stat().st_ino)
                for path in work.rglob("*") if path.is_file()}

    reference = root / "reference"
    reference.mkdir(mode=0o700)
    run([*common, reference, "--max-total-members", 4, "--construction", "incremental"])
    expected = [digest(path) for path in outputs(args, reference)]
    checked = []
    for case, next_point, acknowledged in (
            ("partial", "external-run-after-checkpoint", 1),
            ("empty", "external-initialized-after-checkpoint", 0)):
        directory, current, future = saved(case, next_point=next_point)
        result = report(run([*common, directory, "--resume", "--max-total-members", 4,
                             "--temp-dir", current, "--temp-dir", future, "--workers", 1]))
        assert result["generated_members"] == 2 - acknowledged, result
        assert result["groups"] == 2 and result["members"] == 4 and result["recovered"], result
        assert result["peak_modeled_bytes"] <= args.max_ram, result
        assert result["accounted_file_bytes"] <= result["capacity_bytes"], result
        assert check_memberships(args, directory, historical=True) == [2, 2]
        assert [digest(path) for path in outputs(args, directory)] == expected
        checked.append(case + " adjacent durable successor resumes after full pending prefix")
    for case, options in (
            ("incomplete-prior", {"members": 1}),
            ("packing-next", {"next_point": "external-pack-initialized-after-checkpoint"}),
            ("wrong-next-identity", {"wrong": True}),
            ("third-pending", {"third": True})):
        directory, current, future = saved(case, **options)
        before = tree(directory.parent)
        run([*common, directory, "--resume", "--max-total-members", 6,
             "--temp-dir", current, "--temp-dir", future], code=1)
        assert tree(directory.parent) == before, "invalid pending pair changed acknowledged outputs or scratch"
        checked.append(case + " rejected before mutation")
    return checked


def check_short_prefix(args, directory):
    # With this seed and collection the 83-member index cannot be encoded.
    # A 128-member group does fit, so a wider append can cross that boundary.
    directory.mkdir(mode=0o700)
    common = [args.grow, directory, "--group-members", 128, "--seed", SEED,
              "--farmer-pk", FARMER, "--pool-ph", POOL, "--k", 18,
              "--strength", 2, "--collection", 7, "--backend", args.backend,
              "--construction", "incremental", "--workers", 2, "--max-host-ram", args.max_ram,
              "--window-bytes", 1048576, "--capacity-bytes", 256 * 1024 * 1024]
    first = report(run([*common, "--max-total-members", 82]))
    assert first["members"] == 82 and first["groups"] == 1, first
    before = digest(outputs(args, directory)[0])
    resume = [*common, "--resume", "--max-total-members", 129]
    short = report(run([*resume, "--batch-members", 1]))
    assert short["members"] == 82 and short["groups"] == 1 and short["stop_reason"] == "format-limit", short
    assert [digest(path) for path in outputs(args, directory)] == [before]
    completed = report(run([*resume, "--batch-members", 128]))
    assert completed["members"] == 129 and completed["groups"] == 2 and completed["generated_members"] == 47, completed
    assert report(run(resume))["generated_members"] == 0


def check(args, root):
    common = [args.grow, "--group-members", 2, "--seed", SEED,
              "--farmer-pk", FARMER, "--pool-ph", POOL, "--k", 18,
              "--strength", 2, "--collection", 7, "--backend", args.backend,
              "--batch-members", 2, "--workers", 2, "--max-host-ram", args.max_ram,
              "--capacity-bytes", 67108864]
    results = {"backend": args.backend, "parity": [], "recovery": [], "rejections": []}

    def memberships(directory):
        return check_memberships(args, directory)

    def bounded(metrics):
        check_bounded(args, metrics)

    main = root / "partial-then-resume"
    main.mkdir(mode=0o700)
    first = report(run([*common, main, "--max-total-members", 3]))
    bounded(first)
    assert memberships(main) == [2, 1]
    preserved = snapshot(main)
    resumed = report(run([*common, main, "--max-total-members", 5, "--resume"]))
    bounded(resumed)
    assert memberships(main) == [2, 2, 1]
    assert snapshot(main)[outputs(args, main)[0].name] == preserved[outputs(args, main)[0].name]
    before = snapshot(main)
    repeat = report(run([*common, main, "--max-total-members", 5, "--resume"]))
    bounded(repeat)
    assert snapshot(main) == before, "completed resume changed output"
    idle = report(run([*common, main, "--max-total-members", 5, "--resume",
                       "--backend", "gpu", "--device", 2147483647]))
    assert idle["mode"] == "idle" and idle["generated_members"] == 0, idle
    assert idle["read_bytes"] > 0 and idle["written_bytes"] == 0, "read-only rollover audit is missing from I/O metrics"
    assert snapshot(main) == before, "unavailable-GPU no-op changed output"
    results["recovery"].extend(["partial last group extends", "completed groups preserved", "no-op resume"])
    results["recovery"].append("completed resume needs no GPU")

    # Compare each completed ordinary group to the existing raw-member writer
    # and direct assembler, then exercise the unmodified reader with full proofs.
    references = root / "references"
    references.mkdir(mode=0o700)
    for ordinal, path in enumerate(outputs(args, main)):
        count, sha256 = check_canonical(args, path, references / str(ordinal))
        results["parity"].append({"group": ordinal, "members": count, "sha256": sha256})
    print("PASS rollover key derivation, byte parity and full proofs", flush=True)

    # Exact aggregate capacity cannot admit another member and must preserve
    # already completed output, including a partial final file.
    limited = clone(main, root / "capacity")
    cap = sum(max(p.stat().st_size, p.stat().st_blocks * 512) for p in outputs(args, limited))
    before = snapshot(limited)
    stopped = report(run([*common, limited, "--resume", "--max-total-members", 6,
                          "--capacity-bytes", cap]))
    assert stopped["stop_reason"] == "capacity" and stopped["members"] == 5, stopped
    bounded(stopped)
    assert snapshot(limited) == before and memberships(limited) == [2, 2, 1]
    results["rejections"].append("aggregate capacity preserves every output")

    # Invalid requests must be rejected before any existing output changes.
    before = snapshot(main)
    for options in [["--seed", "bb" * 32], ["--collection", 8],
                    ["--group-members", 3],
                    ["--max-host-ram", 16777216, "--window-bytes", 33554432],
                    ["--max-total-members", 4]]:
        run([*common, main, "--resume", *options], 1)
        assert snapshot(main) == before, "rejected rollover request changed output"
    run([*common, main], 1)
    directory = os.open(main, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(directory, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run([*common, main, "--resume", "--max-total-members", 6], 1)
    finally:
        os.close(directory)
    assert snapshot(main) == before
    results["rejections"].extend(["wrong identity", "RAM", "member limit", "occupied output", "directory lock"])

    hole = clone(main, root / "hole")
    outputs(args, hole)[1].unlink()
    before = snapshot(hole)
    run([*common, hole, "--resume", "--max-total-members", 6], 1)
    assert snapshot(hole) == before
    results["rejections"].append("missing group ordinal")

    # The last known assignment stays reserved even if no later file survives
    # to expose the gap. Its original can be restored under any public name.
    last = outputs(args, main)[-1]
    held = root / "temporarily unavailable group"
    last.rename(held)
    try:
        denied = run([*common, main, "--resume", "--max-total-members", 6], 1)
        assert "previously published rollover group is missing" in denied.stderr and not last.exists()
    finally:
        held.rename(last)
    # A legacy checkpoint's embedded member ID identifies the group, but the
    # claimed ordinal must also agree with the key-derived saved assignment.
    _, first_member = expected_group(args.reference, 2)
    wrong_slot = main / f"grow-group-{17:020d}-p{first_member}.gplot.partial"
    last.rename(wrong_slot)
    try:
        intact = digest(wrong_slot)
        refused = run([*common, main, "--resume", "--max-total-members", 6], 1)
        assert str(wrong_slot) in refused.stderr and "different ordinal" in refused.stderr
        assert digest(wrong_slot) == intact and not wrong_slot.with_suffix("").exists()
    finally:
        wrong_slot.rename(last)
    for i, label in enumerate((f"grow-group-{17:020d}-p{'00' * 32}.gplot",
                               last.name.split("-x")[0] + "-x00001-2010-02-03-04-05.gplot")):
        renamed_dir = clone(main, root / f"renamed rollover {i}")
        previous = outputs(args, renamed_dir)[-1]
        renamed = renamed_dir / label
        previous.rename(renamed)
        interrupted = [*common, renamed_dir, "--resume", "--max-total-members", 6]
        run(interrupted, 86, "publication-ready")
        recovered = report(run(interrupted))
        assert recovered["members"] == 6 and recovered["generated_members"] == 0 and not previous.exists()
        assert check_canonical(args, renamed, references / f"renamed-last-{i}")[0] == 2

    # An older directory can be reconstructed from a finite key range even
    # when all surviving names are arbitrary. A lone high ordinal establishes
    # neither absence of the earlier assignments nor permission to replace them.
    sparse = root / "legacy unresolved range"
    sparse.mkdir(mode=0o700)
    survivor = sparse / "operator label"
    shutil.copyfile(last, survivor)
    before = digest(survivor)
    assert "--max-groups" in run([*common, sparse, "--resume"], 1).stderr
    assert "sequence has a hole" in run([*common, sparse, "--resume", "--max-groups", 3], 1).stderr
    assert set(sparse.iterdir()) == {survivor} and digest(survivor) == before
    results["recovery"].extend(["saved terminal assignment stays reserved", "renamed partial resumes", "legacy finite-range recovery"])

    linked = clone(main, root / "symlink")
    first_path = outputs(args, linked)[0]
    first_path.unlink()
    first_path.symlink_to(outputs(args, main)[0])
    before = snapshot(main)
    run([*common, linked, "--resume", "--max-total-members", 6], 1)
    assert first_path.is_symlink() and snapshot(main) == before
    results["rejections"].append("symlink target preserved")

    group_limit = root / "group-limit"
    group_limit.mkdir(mode=0o700)
    limited_groups = report(run([*common, group_limit, "--max-groups", 1,
                                  "--max-total-members", 3]))
    bounded(limited_groups)
    assert limited_groups["groups"] == 1 and limited_groups["members"] == 2
    assert memberships(group_limit) == [2]
    completed = outputs(args, group_limit)[0]
    before = digest(completed), completed.stat().st_mtime_ns
    pending_command = [*common, group_limit, "--resume", "--max-groups", 2,
                       "--max-total-members", 4]
    run(pending_command, 86, "direct-target-partial")
    assert (digest(completed), completed.stat().st_mtime_ns) == before
    resumed_group = report(run(pending_command))
    bounded(resumed_group)
    assert memberships(group_limit) == [2, 2]
    assert (digest(completed), completed.stat().st_mtime_ns) == before
    assert all(digest(left) == digest(right) for left, right in zip(outputs(args, group_limit), outputs(args, main)))
    results["recovery"].append("pending later group resumes after file limit is raised")

    interrupted = root / "interrupted"
    interrupted.mkdir(mode=0o700)
    command = [*common, interrupted, "--max-groups", 2, "--max-total-members", 4]
    run(command, 86, "publication-ready:2")
    completed = outputs(args, interrupted)[0]
    before = digest(completed), completed.stat().st_mtime_ns
    recovered = report(run([*command, "--resume"]))
    bounded(recovered)
    assert memberships(interrupted) == [2, 2]
    assert (digest(completed), completed.stat().st_mtime_ns) == before
    assert all(digest(left) == digest(right) for left, right in zip(outputs(args, interrupted), outputs(args, main)))
    results["recovery"].append("interruption during later group publication")

    # Finishing an already encoded payload must not initialize a producer.
    finalizing = root / "payload-complete"
    finalizing.mkdir(mode=0o700)
    command = [*common, finalizing, "--max-groups", 1, "--max-total-members", 2,
               "--construction", "incremental"]
    run(command, 86, "payload")
    finalized = report(run([*command, "--resume", "--backend", "gpu",
                            "--device", 2147483647]))
    bounded(finalized)
    assert finalized["mode"] == "idle" and finalized["generated_members"] == 0, finalized
    assert finalized["encode_chunks"] == 0, finalized
    assert memberships(finalizing) == [2]
    assert digest(outputs(args, finalizing)[0]) == digest(outputs(args, main)[0])
    results["recovery"].append("payload-complete recovery needs no GPU")
    results["recovery"].extend(check_pending_pairs(args, root / "pending-pairs"))
    if args.backend == "cpu":
        check_short_prefix(args, root / "short-prefix")
        results["recovery"].append("a short index-limited prefix can grow before rollover")
    print("PASS rollover limits, rejection preservation and interrupted resume", flush=True)
    (root / "results.json").write_text(json.dumps(results, indent=2) + "\n")


def check_mode(args, root, mode):
    construction, storage = mode.split("-", 1)
    common = [args.grow, "--group-members", 2, "--seed", SEED,
              "--farmer-pk", FARMER, "--pool-ph", POOL, "--k", 18,
              "--strength", 2, "--collection", 7, "--backend", args.backend,
              "--batch-members", 1, "--workers", 2, "--max-host-ram", args.max_ram,
              "--capacity-bytes", 67108864, "--construction", construction,
              "--member-storage", storage]
    if construction == "merged":
        common += ["--window-bytes", 65536, "--checkpoint-bytes", 1048576]
    results = {"mode": mode, "backend": args.backend, "parity": [], "recovery": [], "rejections": []}
    main = root / "complete"
    main.mkdir(mode=0o700)
    complete = report(run([*common, main, "--max-total-members", 4]))
    check_bounded(args, complete)
    assert complete["staged_batches"] > 0 and complete["staging_fallbacks"] == 0, complete
    assert complete["member_storage"] == storage and complete["construction_requested"] == construction, complete
    assert check_memberships(args, main) == [2, 2]
    expected = [digest(path) for path in outputs(args, main)]
    references = root / "references"
    references.mkdir(mode=0o700)
    for ordinal, path in enumerate(outputs(args, main)):
        count, sha256 = check_canonical(args, path, references / str(ordinal))
        results["parity"].append({"group": ordinal, "members": count, "sha256": sha256})

    # Reuse a completed prior group for every interrupted second-group case.
    # The exact total limit is already reached by committed staged coverage;
    # publication must still run, without creating or regenerating any member.
    prior = root / "prior"
    clone(main, prior)
    outputs(args, prior)[1].unlink()
    points = [("stage-run-flushed:2", 1), ("stage-run-committed:2", 0),
              ("stage-pack-committed", 0), ("stage-compact-partial", 0),
              ("stage-final-header-partial", 0), ("stage-retired", 0),
              ("stage-published", 0)]
    if construction == "merged":
        points = [("merge-run-flushed:2", 1), ("merge-run-committed:2", 0),
                  ("merge-pack-committed", 0),
                  ("merge-layout-partial", 0), ("merge-final-header-partial", 0),
                  ("merge-retired", 0), ("merge-published", 0)]
    for point, generated in points:
        directory = clone(prior, root / ("recovery-" + point.replace(":", "-")))
        preserved = snapshot(directory)
        command = [*common, directory, "--resume", "--max-total-members", 4]
        run(command, 86, point)
        assert snapshot(directory)[outputs(args, directory)[0].name] == preserved[outputs(args, directory)[0].name]
        resume = [*command, "--construction", "incremental"]
        if not generated:
            resume += ["--backend", "gpu", "--device", 2147483647]
        recovered = report(run(resume))
        check_bounded(args, recovered)
        assert recovered["generated_members"] == generated and recovered["members"] == 4, recovered
        if not generated:
            assert recovered["mode"] == "idle", recovered
        assert check_memberships(args, directory) == [2, 2]
        assert snapshot(directory)[outputs(args, directory)[0].name] == preserved[outputs(args, directory)[0].name]
        assert [digest(path) for path in outputs(args, directory)] == expected, point
        before = snapshot(directory)
        repeated = report(run(resume))
        assert repeated["generated_members"] == 0 and snapshot(directory) == before, repeated
        results["recovery"].append({"point": point, "generated_members": generated})

    # Leave the final group partial, then allow ordinary exact growth while
    # refusing the larger simultaneous compressed-run/canonical-tail workspace.
    partial = clone(prior, root / "partial")
    report(run([*common, partial, "--resume", "--max-total-members", 3,
                "--construction", "incremental"]))
    preserved = snapshot(partial)
    cap = sum(max(path.stat().st_size, path.stat().st_blocks * 512) for path in outputs(args, main)) + 1048576
    fallback = report(run([*common, partial, "--resume", "--max-total-members", 4,
                           "--capacity-bytes", cap]))
    check_bounded(args, fallback)
    if construction == "staged":
        assert fallback["staging_fallbacks"] > 0 and fallback["members"] == 4, fallback
        results["recovery"].append("aggregate capacity falls back to exact growth")
    else:
        assert fallback["stop_reason"] == "capacity" and fallback["members"] == 3, fallback
        assert snapshot(partial) == preserved, "merged capacity rejection changed ordinary prefix"
        restored = report(run([*common, partial, "--resume", "--max-total-members", 4]))
        assert restored["members"] == 4, restored
        results["recovery"].append("merged aggregate capacity preserves prefix; larger cap extends it")
    assert check_memberships(args, partial) == [2, 2]
    assert snapshot(partial)[outputs(args, partial)[0].name] == preserved[outputs(args, partial)[0].name]
    assert [digest(path) for path in outputs(args, partial)] == expected

    cap = sum(max(path.stat().st_size, path.stat().st_blocks * 512) for path in outputs(args, partial))
    before = snapshot(partial)
    stopped = report(run([*common, partial, "--resume", "--max-total-members", 5,
                          "--capacity-bytes", cap]))
    check_bounded(args, stopped)
    assert stopped["stop_reason"] == "capacity" and stopped["members"] == 4, stopped
    assert check_memberships(args, partial) == [2, 2] and snapshot(partial) == before
    results["rejections"].append("exact aggregate capacity preserves completed groups")
    print(f"PASS {mode} rollover parity, exact-limit publication, persisted recovery and capacity checks", flush=True)
    (root / "results.json").write_text(json.dumps(results, indent=2) + "\n")


def checks(args, root):
    if args.modes == ["default"]:
        check(args, root)
        return
    for mode in args.modes:
        directory = root / mode
        directory.mkdir(mode=0o700)
        if mode == "default":
            check(args, directory)
        else:
            check_mode(args, directory, mode)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("grow", type=Path)
    parser.add_argument("plotter", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("--backend", choices=("cpu", "gpu"), default="cpu")
    parser.add_argument("--max-host-ram", dest="max_ram", type=int, default=536870912)
    parser.add_argument("--work-dir", type=Path)
    parser.add_argument("--modes", nargs="+", choices=("default", "staged-raw", "staged-compact", "merged-raw", "merged-compact"),
                        default=["default"], help="opt-in retained-member and same-file staging integration checks")
    args = parser.parse_args()
    for name in ("grow", "plotter", "reference"):
        setattr(args, name, getattr(args, name).resolve())
    if args.work_dir:
        args.work_dir = args.work_dir.resolve()
        args.work_dir.mkdir(mode=0o700)
        checks(args, args.work_dir)
    else:
        with tempfile.TemporaryDirectory(prefix="xchplot2-grow-rollover-") as temporary:
            checks(args, Path(temporary))


if __name__ == "__main__":
    main()
