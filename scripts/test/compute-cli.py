#!/usr/bin/env python3
"""Installed compute membership, live control and user-service integration."""

import argparse
from contextlib import ExitStack, contextmanager
import hashlib
import http.client
import importlib.util
import json
import os
from pathlib import Path
import re
import runpy
import shlex
import shutil
import signal
import socket
import socketserver
import subprocess
import sys
import tempfile
import threading
import time
import xml.etree.ElementTree as ET


sys.dont_write_bytecode = True
fixtures = runpy.run_path(str(Path(__file__).with_name("group_fixtures.py")))
DashboardScreen = fixtures["DashboardScreen"]
header = fixtures["header"]
spec = importlib.util.spec_from_file_location("group_pool_test", Path(__file__).with_name("group-pool-test.py"))
pool = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pool)


def check_lending_admission(worker, idle_only=False):
    state = (worker["admission"], worker.get("hold_reason"))
    active, capacity = worker["active"]["cpus"], worker["capacity"]["cpus"]
    assert worker["authenticated"] and 0 <= active <= capacity, worker
    if state == ("paused", "waiting-for-idle"):
        assert idle_only, worker
    elif state == ("accepting", None):
        assert capacity > 0, worker
    else:
        # Under pressure the worker retains only its already committed CPUs.
        assert state == ("paused", "resource-availability") and capacity == active, worker


def observe_worker(run, name, address, *options, ready=None):
    result = run(name, "status", "--worker", address, *options, "--json", "--timeout-ms", 2000, code=(0, 1))
    assert result.stdout.strip(), (result.returncode, result.stderr)
    report = json.loads(result.stdout)
    assert report["configured"] is True and not report["brokers"], report
    if result.returncode == 1:
        # A worker can be listening before its first authenticated status request completes.
        assert not report["workers"] and len(report["errors"]) == 1, report
        error = report["errors"][0]
        assert error["role"] == "worker" and error["endpoint"] == address and error["message"] in (
            "cannot connect to network endpoint", "network operation timed out", "status time budget exhausted"), report
        return None
    assert not report["errors"] and len(report["workers"]) == 1, report
    worker = report["workers"][0]
    assert worker["authenticated"] is True and worker["endpoint"] == address, worker
    return worker if ready is None or worker[ready] else None


def group_contains_member(path, member_ids):
    group, _, _, count, collection, _ = header(path)
    group_id = bytes.fromhex(group)
    return any(hashlib.sha256(group_id + index.to_bytes(2, "big") + bytes([collection])).hexdigest() in member_ids
               for index in range(count))


def check_desktop_help(binary, root):
    # Desktop commands should name the same executable as compute, including
    # when a user has installed both CPU and CUDA versions.
    if os.name != "nt":
        alias = root / "user's xchplot2-cuda"
        alias.symlink_to(binary)
        binary = alias
    usage = pool.run([binary, "compute", "status", "--help", "--config", os.devnull]).stdout.splitlines()[0]
    program = usage.removeprefix("Usage: ").removesuffix(" compute status [OPTIONS]")
    if os.name != "nt":
        assert shlex.split(program) == [str(binary)], usage
    for command in ("practice", "phone", "market"):
        help_text = pool.run([binary, command, "--help"]).stdout
        assert f"Usage: {program} {command} " in help_text, help_text
        assert pool.run([binary, command, "--help-all", "--config", os.devnull]).stdout == help_text
        error = pool.run([binary, command, "--unknown"], code=1).stderr
        assert f"{program} {command}" in error, error
        if command == "phone":
            assert "Unknown or repeated option --unknown" in error, error
    target = root / "unused.gplot"
    assert "Usage:" in pool.run([binary, "practice", "--keep", target, "-h"]).stdout
    assert not target.exists()
    assert "Usage:" in pool.run([binary, "phone", "--address", "127.0.0.1", "--help"]).stdout
    for args in ([], ["--address", "127.0.0.1"], ["--address", "192.168.1.20"]):
        error = pool.run([binary, "phone", *args, "--broker", "100.64.0.1:18444"], code=1).stderr
        assert "--address" in error and "VPN" in error, error
    for address in ("100.63.255.255", "100.128.0.0", "203.0.113.1"):
        error = pool.run([binary, "phone", "--address", address], code=1).stderr
        assert "private IPv4" in error, error
    assert f"{program} market demo" in pool.run([binary, "market"]).stdout
    estimate = pool.run([binary, "market", "estimate", "--help"]).stdout
    assert pool.run([binary, "market", "estimate", "--help-all"]).stdout == estimate
    assert f"Usage: {program} market estimate " in estimate, estimate
    assert f"Example: {program} market estimate " in estimate, estimate


def check_browser_worker(request, root, path, session):
    # Use the embedded WebAssembly, a real enrollment and the normal
    # remote-only check. Keep this fixture small enough for host CI.
    assert b"sendFrame" in request(path + "producer.js")
    request(path + "lend/status", code=403, data=b"")
    token = json.loads(request(path + "lend/small", data=b""))["token"]
    request(path + "lend/small", code=409, data=b"")
    request(path + "lend/status", code=403, data=b"", token=token + "1")

    def wait(condition, timeout=20):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            worker = json.loads(request(path + "lend/status", data=b"", token=token))
            assert not worker["full"] and "code" not in worker, worker
            view = json.loads(request("/state"))
            assert view["result"].get("stage") != "failed", view["result"]
            if condition(worker, view):
                return worker, view
            assert worker["active"], worker
            time.sleep(.1)
        raise AssertionError((worker, view))

    worker, view = wait(lambda w, v: w["request"] in v["pending"])
    assert worker["pool"] == view["pool"]
    request("/deny/" + worker["request"], data=b"", session=session)
    declined, _ = wait(lambda w, v: not w["active"])
    assert "declined" in declined["error"], declined
    previous = token
    token = json.loads(request(path + "lend/small", data=b""))["token"]
    request(path + "lend/status", code=403, data=b"", token=previous)
    worker, view = wait(lambda w, v: w["request"] in v["pending"])
    request("/approve/" + worker["request"], data=b"", session=session)
    wait(lambda w, v: w["connected"] and v["accepting"] and v["browser_worker"])
    assert b"Allow k28" in request("/test/28", data=b"", session=session, code=409)
    request("/test/18", data=b"", session=session)

    # The real page streams each frame from a dedicated Worker. Use
    # stdout as the pipe here so the CLI test needs no browser install.
    loader = root / "worker.cjs"
    loader.write_bytes(request(path + "plotter.js"))
    wasm = root / "plotter.wasm"
    wasm.write_bytes(request(path + "plotter.wasm"))
    script = r'''
globalThis.self = globalThis;
self.location = {href:"file:///worker.js"};
const plotter = require(process.argv[2]);
const wasmBinary = require("fs").readFileSync(process.argv[3]);
const instantiateWasm = (imports, ready) => {
    const wasm = new WebAssembly.Module(wasmBinary);
    ready(new WebAssembly.Instance(wasm, imports), wasm);
};
plotter({instantiateWasm, sendFrame(frame) {
    const prefix = Buffer.alloc(4);
    prefix.writeUInt32LE(frame.length);
    process.stdout.write(prefix);
    process.stdout.write(Buffer.from(frame));
}}).then(m => { process.exitCode = m.callMain(["lend","18","2",process.argv[4]]); });
'''
    uploaded = 0
    for serial in range(1, 4):
        worker, view = wait(lambda w, v: w.get("task", {}).get("id") == serial)
        progress = view["result"]
        assert progress["stage"] == "working" and progress["members"] == 3 and progress["elapsed"] >= 0
        assert 0 <= progress["accepted"] < serial
        task = worker["task"]
        assert task["k"] == 18 and task["strength"] == 2
        assert "plot" not in view["lender"].get("task", {})
        result = subprocess.run(["node", "-", loader, wasm, task["plot"]], input=script.encode(),
                                stdout=subprocess.PIPE, check=True, timeout=30)
        data = result.stdout
        upload = path + f"lend/{serial}/"
        request(upload + "1", data=bytes(12), code=409, token=token)
        seq = 0
        while data:
            size = int.from_bytes(data[:4], "little")
            assert 12 <= size <= len(data) - 4
            request(upload + str(seq), data=data[4:4 + size], token=token)
            uploaded += size
            seq += 1
            data = data[4 + size:]
        assert seq
    # Proof verification and the broker's next free-slot report are independent.
    # Start the second check only when the dashboard would enable its button.
    worker, view = wait(lambda w, v: w["sent"] == 3 and v["result"].get("stage") == "verified"
                        and v["accepting"], 60)
    assert worker["uploaded_bytes"] == view["lender"]["uploaded_bytes"] == uploaded > 0
    assert view["result"]["members"] == 3 and view["result"]["proofs"] and not view["large"]
    # A guided check has no alternate worker. Closing its tab should
    # release the check without waiting for the compute timeout.
    request("/test/18", data=b"", session=session)
    _, again = wait(lambda w, v: "task" in w)
    assert again["result"]["accepted"] == 0 and again["delivered"] == 3
    request("/disconnect", data=b"", session=session)
    assert not json.loads(request(path + "lend/status", data=b"", token=token))["active"]
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        result = json.loads(request("/state"))["result"]
        if result.get("stage") == "failed":
            break
        time.sleep(.1)
    assert result["stage"] == "failed" and "Start lending" in result["error"], result


def check_session_firewall(run):
    """An active phone or controller listener need not have a saved pool."""
    local = "100.88.1.1"
    peer = "100.88.1.2"
    ports = ("--listen", f"{local}:18448", "--listen", f"{local}:18449")
    args = ("--from", peer, *ports)
    def preview(*options, code=0):
        return run("authority", "firewall", *options, code=code).stdout

    text = preview("--firewall", "ufw", *args)
    for port in (18448, 18449):
        rule = f"allow in proto tcp from {peer} to {local} port {port}"
        assert f"sudo ufw {rule}\n" in text and f"sudo ufw delete {rule}" in text
    assert "5353" not in text and "any" not in text
    text = preview("--firewall", "windows", *args)
    assert text.count("New-NetFirewallRule -Name") == 2 and text.count("Remove-NetFirewallRule -Name") == 2
    assert f"-RemoteAddress '{peer}' -LocalAddress '{local}'" in text
    text = preview("--firewall", "firewalld", "--zone", "home", "--listen", "[fd42::1]:18462", "--from", "fd42::2")
    assert 'source address="fd42::2" destination address="fd42::1" port port="18462"' in text
    assert "--remove-rich-rule" in text and "--permanent" not in text
    for invalid in (("--role", "both", *args), ("--discovery", "on", *args),
                    ("--from", "10.2.3.4/24", *ports), ("--from", "fd42::1", *ports),
                    ("--from", "100.128.0.1", *ports), ("--from", peer, "--listen", "0.0.0.0:18462"),
                    ("--from", peer, "--listen", "100.63.0.1:18462"), ("--from", peer, "--listen", "example.org:80"),
                    ("--from", peer, "--listen", "192.168.1.2:0")):
        assert not preview("--firewall", "ufw", *invalid, code=1)


def check_practice(binary, root):
    # The fixed sample must match the file offered by the browser demo.
    target = root / "practice.gplot"
    saved = pool.run([binary, "practice", "--keep", target])
    assert "Practice passed" in saved.stdout
    assert pool.digest(target) == "5451f4350f9020b2e09dc4120c2b612e042162c94a50a216038c1817a89c3caa"
    target.write_bytes(b"already here")
    error = pool.run([binary, "practice", "--keep", target], code=1).stderr
    assert "[practice]" in error and "[phone]" not in error and "new filename" in error, error
    assert target.read_bytes() == b"already here"

    port = pool.port()
    origin = f"http://127.0.0.1:{port}"
    apk = root / "test.apk"
    apk.write_bytes(b"PK\x03\x04AndroidManifest.xml")
    phone = pool.Process([binary, "phone", "--address", "127.0.0.1", "--port", port, "--apk", apk, "--json"],
                         root / "phone.log", separate_stdout=True)

    def request(path, code=200, data=None, session=None, token=None):
        headers = {"Origin": origin, "Content-Type": "application/octet-stream"}
        if session:
            headers["X-Switchboard"] = session
        if token:
            headers["X-Lending"] = token
        connection = http.client.HTTPConnection("127.0.0.1", port, timeout=60)
        try:
            connection.request("GET" if data is None else "POST", path, data, headers)
            response = connection.getresponse()
            assert response.status == code, (path, response.status)
            assert response.getheader("Referrer-Policy") == "no-referrer"
            return response.read()
        finally:
            connection.close()

    try:
        pool.wait_listener(phone, port)
        state = json.loads(request("/state"))
        assert state["managed"] and state["count"] == 0 and state["url"].startswith(origin + "/")
        path = state["url"][len(origin):]
        assert path != "/" and path.endswith("/")
        page = request(path)
        assert b'rel="noopener noreferrer"' in page and b'referrerpolicy="no-referrer"' in page
        assert b"github.com" not in page
        assert b"<svg" in request("/qr.svg")
        assert request(path + "plotter.wasm").startswith(b"\x00asm")
        request("/jobs", code=404)
        request(path + "state", code=404)
        request("/stop", code=404, data=b"")
        request("/stop", code=404, data=b"", session=origin + "/previous/")
        setup = json.loads(request(path + "jobs"))
        for section in (setup, setup["android"]):
            assert "listener" not in section and "local_broker" not in section
        assert setup["android"]["version"] == json.loads(pool.run([binary, "--version", "--json"]).stdout)["version"]
        assert setup["check_timeout_ms"] > (60 + 240) * 1000  # upload and proof verification
        assert setup["apk"] == state["digest"] == pool.digest(apk)
        assert request(path + "xchplot2-android.apk") == apk.read_bytes()
        if shutil.which("node"):
            # Exercise the embedded phone page even when the test broker could not start.
            script = "const setup = " + json.dumps(setup) + ";\n" + r'''
const assert = require("assert");
const version = setup.android.version;
setup.android = {version, broker:"", note:"Test pool unavailable"};
const navigator = {userAgent:"Android"}, window = {Worker:true, WebAssembly:true};
const fields = {pool:{hidden:true}, lending:{hidden:true}, install:{hidden:true}, message:{classList:{toggle(){}}}};
const document = {addEventListener(){}, getElementById:id => fields[id] ||= {},
    querySelectorAll:() => [], querySelector:() => ({value:18})};
const external = [];
const fetch = async path => {
    if (path === "jobs") return {ok:true, json:async () => setup};
    if (!path.startsWith("verify/")) external.push(path);
    return new Promise(() => {});
};
let deadline;
const setTimeout = (_, ms) => { deadline = ms; };
''' + request(path + "lending.js").decode() + request(path + "app.js").decode() + r'''
setImmediate(async () => {
    assert(!fields.pool.hidden && !fields.install.hidden && fields.pair.hidden);
    assert(!fields["local-apk"].hidden && fields["worker-apk"].hidden);
    setup.android.broker = "192.168.1.20:18444";
    setup.android.managed = true;
    await connect();
    assert(!fields.pair.hidden && !fields["local-apk"].hidden && fields["worker-apk"].hidden);
    setup.android.broker = "";
    setup.apk = null;
    await connect();
    assert(fields.pool.hidden && fields.install.hidden);
    verify({k:18, worker:{terminate(){}}, upload:{}}, {file:{byteLength:setup.jobs[18].bytes}});
    assert.strictEqual(deadline, setup.check_timeout_ms);
    // An existing pool can have an app-only host and no practice files.
    navigator.userAgent = "iPhone";
    setup.android = {version, broker:"192.168.1.20:18444", managed:false, lending:false};
    setup.jobs = {};
    await connect();
    assert(fields.practice.hidden && fields.lending.hidden && fields.install.hidden);
    assert(fields.intro.textContent.includes("phone --broker " + setup.android.broker));
    setup.android = {version, broker:"100.80.0.21:18444", shared:true, managed:false, lending:false};
    await connect();
    assert(fields.intro.textContent.includes("--address YOUR_VPN_IP --broker " + setup.android.broker));
    setup.android.lending = true;
    window.WebAssembly = false;
    await connect();
    assert(fields.intro.textContent.includes("WebAssembly"));
    fields.practice.before = () => {};
    for (const device of ["Android 9; arm64", "Android 12; x86_64", "Android 11; armv7l"]) {
        navigator.userAgent = device;
        await connect();
        assert(fields.install.hidden);
    }
    navigator.userAgent = "Android 10; K"; // Chrome's reduced user agent
    setup.android.version = version + "/../other";
    await connect();
    assert(fields.install.hidden);
    setup.android.version = version;
    await connect();
    assert(fields.pairing.textContent.includes("Use private VPN"));
    assert(!fields.install.hidden && !fields["worker-apk"].hidden && fields["local-apk"].hidden);
    assert(!fields["worker-download"]?.href);
    fields.install.open = true;
    fields.install.ontoggle();
    assert.strictEqual(fields["worker-download"].href,
        "https://github.com/Jsewill/xchplot2/releases/download/v" + version +
        "/xchplot2-" + version + "-android-arm64-worker.apk");
    assert.deepStrictEqual(external, []);
});
'''
            subprocess.run(["node", "-"], input=script, text=True, check=True, timeout=5)
        sample = setup["jobs"]["18"]
        request(path + "verify/18", code=400, data=b"short")
        request(path + "verify/18", code=422, data=bytes(sample["bytes"]))
        assert json.loads(request("/state"))["browser"] is None
        manifest = root / "phone.tsv"
        manifest.write_text(f"18 2 0 0 gplot-v2 {sample['group']} {'00' * 112} . phone.gplot\n", encoding="ascii")
        subprocess.run([binary, "batch", manifest, "--devices", "cpu", "--compute", "off", "--config", os.devnull],
                       check=True, cwd=root, timeout=60, capture_output=True)
        output = root / "phone.gplot"
        checked = json.loads(request(path + "verify/18", data=output.read_bytes()))
        assert checked["digest"] == pool.digest(output) and checked["proofs"] > 0
        assert checked == json.loads(request("/state"))["browser"]
        error = request(path + "verify/18", code=422, data=bytes(sample["bytes"]))
        failed = json.loads(request("/state"))
        assert failed["browser"] is None and failed["browser_error"] == error.decode()
        if shutil.which("node"):
            assert setup["android"]["lending"]
            check_browser_worker(request, root, path, state["url"])
        request("/stop", data=b"", session=state["url"])
        record = json.loads(phone.finish(timeout=30))
        assert record["listener"] == f"127.0.0.1:{port}" and record["url"] == state["url"]
        assert record["local_broker"] == state["broker"] and state["broker"].startswith("127.0.0.1:")
    finally:
        phone.stop()

    # An existing broker is just a pairing address until a phone asks to
    # join it. The session neither contacts this address nor starts a broker.
    port = pool.port()
    origin = f"http://127.0.0.1:{port}"
    broker = "192.168.1.20:18444"
    phone = pool.Process([binary, "phone", "--address", "127.0.0.1", "--port", port, "--broker", broker, "--json"],
                         root / "existing-phone.log", separate_stdout=True)
    try:
        pool.wait_listener(phone, port)
        state = json.loads(request("/state"))
        assert not state["managed"] and state["broker"] == broker
        request("/stop", data=b"", session=state["url"])
        record = json.loads(phone.finish(timeout=30))
        assert record["listener"] == f"127.0.0.1:{port}" and "local_broker" not in record
    finally:
        phone.stop()
    print("PASS offline practice and isolated phone session", flush=True)


def check_market(binary, root):
    # No wallet or node is needed to try either route. Both ends of the
    # order must work in the installed binary with no extra scripts.
    for args, route in (([], "private pool"), (["--direct"], "Direct connection")):
        result = pool.run([binary, "market", "demo", *args])
        assert route in result.stdout and "Simulated funds" in result.stdout
        assert re.search(r"Verified [1-9][0-9]* full proofs", result.stdout), result.stdout
        assert "Receipt accepted" in result.stdout and "No wallet was accessed" in result.stdout
        assert "xchplot2://" not in result.stdout + result.stderr
    check = [binary, "market", "--network", "simulator", "earn", "--check"]
    for profile in ("two words", "a" * 49):
        error = pool.run([*check, "--profile", profile], code=1)
        assert "Choose a short profile name" in error.stderr and "estimate" not in error.stdout, error
    check.append("--profile=-desk")
    result = pool.run(check).stdout
    assert "No offer was listed" in result and "market --network simulator --profile=-desk estimate" in result, result
    # A resource check can show the next command without opening the node.
    paths = ["--chia-executable", str(root / "user's chia"), "--chia-root", str(root / "test node")]
    result = pool.run([*check, *paths]).stdout
    hint = result.split("Estimate your costs with ")[1].strip().removesuffix(".")
    if os.name == "nt":
        assert "user''s chia'" in hint and "test node'" in hint, hint
    else:
        assert shlex.split(hint) == [str(binary), "market", "--network", "simulator", "--profile=-desk",
                                     *paths, "estimate"], hint
    error = pool.run([*check, "--max-host-ram", "1M"], code=1)
    assert "CPU worker needs" in error.stderr and "Provider link" not in error.stdout
    pool.run([binary, "market", "earn", "--check", "--network", "mainnet"], code=1)
    pricing = [binary, "market", "estimate", "--seconds-per-member", 45, "--group-members", 2,
               "--file-bytes", 2_000_000_000, "--watts", 250, "--idle-watts", 50, "--kwh-price", "0.18",
               "--cost-per-hour", "0.36", "--cost-per-gb", "0.01", "--wait-seconds", 10,
               "--margin", 20, "--asset-value", 1]
    floor = pool.run(pricing).stdout
    assert "No selling price suggested" in floor and "--price " not in floor, floor
    price = pool.run([*pricing, "--upload-mbps", 100, "--price", "0.02"]).stdout
    assert "130.000 s/member" in price and "0.04755 per file" in price, price
    assert "below cost" in price and "--price 0.02971875" in price, price
    cat = pool.run([*pricing, "--upload-mbps", 100, "--asset", "46" * 32]).stdout
    assert "0.03 CAT/member" in cat and "--price 0.03" in cat, cat
    pool.run([*pricing, "--sample"], code=1)
    sample = root / "temporary sample"
    sample.mkdir()
    test = [binary, "market", "--network", "simulator", "estimate", "--sample", "--temp-dir", sample]
    result = pool.run([*test, "--group-members", 2, "--max-host-ram", "512M"]).stdout
    assert "measured" in result and "k18" in result and not any(sample.iterdir()), result
    pool.run([*test, "--max-host-ram", "1M"], code=1)
    assert not any(sample.iterdir())
    print("PASS test-coin demo, relay, cost estimates, local sampling and provider admission", flush=True)


def check_without_account_directory(binary, root):
    work = root / "no account compute directory"
    work.mkdir()
    farm = work / "farm"
    farm.mkdir()
    env = dict(os.environ)
    for key in ("HOME", "XDG_CONFIG_HOME", "XDG_STATE_HOME", "APPDATA", "LOCALAPPDATA"):
        env.pop(key, None)

    def run(*args, code=0, environment=env):
        result = subprocess.run([str(binary), *map(str, args), "--config", os.devnull],
                                cwd=work, env=environment, capture_output=True, text=True, encoding="utf-8", timeout=90)
        assert result.returncode == code, (args[0], result.returncode, result.stderr)
        return result

    options = [farm, "-k", 18, "--group-members", 1, "--collection", 0, "--max-total-members", 1,
               "--max-groups", 1, "--capacity-bytes", "32M", "--leave-free", 0, "--destination-temp", "off",
               "--backend", "cpu", "--max-host-ram", "512M", "--workers", 1, "--window-bytes", "64K",
               "--checkpoint-bytes", "64K"]
    for args in ((), ("--compute", "off"), ("--compute-directory", work / "missing")):
        assert json.loads(run("plan", *options, *args, "--json").stdout)["feasible"]
    assert json.loads(run("compute", "status", "--json").stdout) == {"configured": False}
    for action in (("create", "--no-start"), ("join", "--discovery", "off")):
        assert "--directory" in run("compute", *action, code=1).stderr
    assert set(work.iterdir()) == {farm}
    assert "--compute-local off requires a selected plotting pool" in run(
        "plan", *options, "--compute-local", "off", code=2).stderr
    run("fill", "--directory-only", *options, "-f", pool.FARMER, "--pool-ph", pool.POOL, "-S", pool.SEED, "--quiet")
    group, = farm.glob("*.gplot")
    proof = run("verify", group, "--full", "--trials", 100)
    matched = re.search(r"(\d+) full proofs validated", (proof.stdout + proof.stderr).lower())
    assert matched and int(matched[1]) > 0 and set(work.iterdir()) == {farm}

    enrollment = work / "plotter's enrollment"
    run("compute", "create", "--directory", enrollment, "--no-start", "--discovery", "off")
    run("compute", "members", "--directory", enrollment)
    discovered = run("compute", "discover", "--directory", enrollment.name, "--interface", "lo", "--timeout-ms", 100, "-v").stdout
    selected = json.loads(run("compute", "status", "--directory", enrollment, "--json").stdout)["pool_id"]
    assert f"Pool {selected}" in discovered, discovered
    join, plot = (line.strip() for line in discovered.splitlines() if " compute " in line and selected in line)
    # A job can host this pool itself, but a standalone worker cannot
    # register without a broker address when discovery is disabled.
    assert "Replace HOST:PORT" in discovered and "--broker HOST:PORT" in join and "--broker" not in plot, discovered
    (enrollment / "profile").write_bytes(b"invalid enrollment")
    checks = json.loads(run("doctor", "--compute-directory", enrollment.name, "--json").stdout)["checks"]
    warning, = (check for check in checks if check["name"] == "Compute")
    assert warning["status"] == "warning" and "invalid saved pool profile" in warning["detail"], warning
    inspect = warning["detail"].split("Check the pool with ")[1]
    if os.name == "nt":
        path = str(enrollment).replace("'", "''")
        for command in (join, plot, inspect):
            assert command.startswith("& '") and f"--directory '{path}'" in command, command
    else:
        suffix = ["--directory", str(enrollment), "--interface", "lo"]
        assert shlex.split(join) == [str(binary), "compute", "join", "--pool", selected, "--broker", "HOST:PORT", *suffix], join
        assert shlex.split(plot) == [str(binary), "compute", "plotting", "add-pool", selected, *suffix], plot
        assert shlex.split(inspect) == [str(binary), "compute", "status", "--directory", str(enrollment)], inspect
    rejected = run("plan", *options, "--compute-directory", enrollment, "--json", code=2)
    assert "invalid saved pool profile" in rejected.stderr and not rejected.stdout
    relative = dict(env, XDG_CONFIG_HOME=".config", LOCALAPPDATA=".config", HOME=".")
    config = work / ".config"
    trap = config / "xchplot2" / "compute"
    trap.parent.mkdir(parents=True)
    enrollment.rename(trap)
    configured = dict(env, XDG_CONFIG_HOME=str(config))
    fallback = dict(env, XDG_CONFIG_HOME=".config", LOCALAPPDATA=str(config), HOME=str(work))
    for active in (configured, fallback):
        assert "invalid saved pool profile" in run("plan", *options, code=2, environment=active).stderr
    assert json.loads(run("plan", *options, "--compute", "off", "--json", environment=configured).stdout)["feasible"]
    assert json.loads(run("plan", *options, "--json", environment=relative).stdout)["feasible"]
    print("PASS standalone planning and fill without an account configuration directory", flush=True)


def check_first_fill_compute_room(binary, root):
    local, automatic = (root / name for name in ("unpartitioned-local", "unpartitioned-first-fill"))
    local.mkdir()
    automatic.mkdir()
    enrollment = root / "unpartitioned-account"
    options = ["-k", 22, "--group-members", 1, "--max-groups", 1, "--max-total-members", 1,
               "--capacity-bytes", "128M", "--leave-free", 0, "--batch-members", 1, "--backend", "cpu",
               "--workers", 1, "--window-bytes", "64K", "--checkpoint-bytes", "64K", "--config", os.devnull,
               "--compute-directory", enrollment, "-f", pool.FARMER, "--pool-ph", pool.POOL, "-S", pool.SEED]
    # The smaller grant leaves room for a broker but not a local k22 producer.
    local_budget, remote_budget = "360M", "224M"
    for budget, status in ((local_budget, "minimum-fits"), (remote_budget, "local-insufficient")):
        plan = json.loads(pool.run([binary, "plan", automatic, *options, "-M", budget, "--json"]).stdout)
        assert plan["feasible"] and plan["construction_ram"] == status, plan
        if status == "local-insufficient":
            assert not plan["infeasibility_reason"] and "compute join" in plan["construction_next"], plan
    strict = json.loads(pool.run([binary, "plan", automatic, *options, "-M", remote_budget, "--compute-local", "off", "--json"]).stdout)
    assert strict["feasible"] and strict["construction_ram"] == "unassessed", strict
    assert not enrollment.exists() and not list(automatic.iterdir())
    pool.run([binary, "fill", "--directory-only", local, *options, "-M", local_budget, "--compute", "off"])
    result = pool.run([binary, "fill", "--directory-only", automatic, *options, "-M", local_budget, "--compute-timeout-ms", 5000, "--verbose"])
    assert "No local pool executor fits" in result.stderr and "Automatic broker on port" not in result.stderr, result
    path, = automatic.glob("*.gplot")
    reference, = local.glob("*.gplot")
    assert enrollment.is_dir() and pool.digest(path) == pool.digest(reference)
    proof = pool.run([binary, "verify", path, "--full", "--trials", 100, "--config", os.devnull])
    assert re.search(r"[1-9]\d* full proofs validated", (proof.stdout + proof.stderr).lower()), proof
    print("PASS first-fill native CPU fallback, read-only local and remote-only admission, seed parity and full proofs", flush=True)


def check_first_fill_late_worker(binary, root, until):
    account = root / "late-join-account"
    owner = account / "xchplot2" / "compute"
    worker = root / "late-join-worker"
    targets = [root / f"late-join-drive-{i}" for i in range(4)]
    for target in targets:
        target.mkdir()
    # Several ready destinations compete for one private CPU before the lender starts.
    command = [binary, "fill", "--directory-only", *targets, "-k", 20, "-f", pool.FARMER, "--pool-ph", pool.POOL, "-S", pool.SEED,
               "--backend", "cpu", "--workers", 4, "--offer-cpus", 1, "--offer-ram", "1G", "-M", "2G",
               "--compute-inflight", 4, "--group-members", 2, "--max-groups", 4, "--max-total-members", 8,
               "--capacity-bytes", "128M", "--leave-free", 0, "--destination-temp", "off", "--window-bytes", "64K",
               "--checkpoint-bytes", "64K", "--phase-timing", "on", "--verbose", "--json", "--config", os.devnull]
    with ExitStack() as cleanup:
        with ExitStack() as affinity:
            if hasattr(os, "sched_getaffinity"):
                inherited = os.sched_getaffinity(0)
                os.sched_setaffinity(0, {min(inherited)})
                affinity.callback(os.sched_setaffinity, 0, inherited)
            fill = pool.Process(command, root / "late-join-fill.log", extra_env={"XDG_CONFIG_HOME": str(account)})
        cleanup.callback(fill.stop)

        def local_publications():
            log = fill.log.read_text(encoding="utf-8", errors="replace")
            assert fill.process.poll() is None, log[-6000:]
            if sum(1 for target in targets for _ in target.glob("*.gplot")) >= 3:
                return re.search(r"Automatic broker on port (\d+)", log)

        port = until(local_publications, timeout=90)[1]
        address = f"127.0.0.1:{port}"
        snapshot = pool.run([binary, "compute", "status", "--directory", owner, "--broker", address,
                             "--json", "--timeout-ms", 2000, "--config", os.devnull])
        broker, = json.loads(snapshot.stdout)["brokers"]
        assert broker["authenticated"] and not broker["workers"], broker
        worker_port = pool.port()
        endpoint = f"127.0.0.1:{worker_port}"
        lender = pool.Process([binary, "compute", "join", "--directory", worker, "--broker", address, "--listen", endpoint,
                               "--discovery", "off", "--interface", "lo", "--offer-backend", "cpu", "--offer-cpus", 1,
                               "--offer-ram", "1G", "--config", os.devnull], root / "late-join-worker.log")
        cleanup.callback(lender.stop)
        pool.wait_listener(lender, worker_port)
        until(lambda: "Registered with 1 broker" in lender.log.read_text())
        observed = pool.run([binary, "compute", "status", "--directory", worker, "--worker", endpoint,
                             "--json", "--timeout-ms", 2000, "--config", os.devnull])
        peer, = json.loads(observed.stdout)["workers"]
        assert peer["authenticated"] and peer["endpoint"] == endpoint, peer
        delivery = f"[grow-pool-task] worker={peer['identity']} instance={peer['instance']} "
        network_members = re.compile(re.escape(delivery) + r"[^\n]* local_direct=0 [^\n]* member_ids=([0-9a-f,]+)$", re.M)

        def remote_publication():
            log = fill.log.read_text(encoding="utf-8", errors="replace")
            delivered = {member for batch in network_members.findall(log) for member in batch.split(",")}
            if delivered:
                for target in targets:
                    for path in target.glob("*.gplot"):
                        if group_contains_member(path, delivered):
                            return path
            assert lender.process.poll() is None, lender.log.read_text()
            assert fill.process.poll() is None, log[-6000:]

        path = until(remote_publication, timeout=90)
        proof = pool.run([binary, "verify", path, "--full", "--trials", 100, "--config", os.devnull])
        assert re.search(r"[1-9]\d* full proofs validated", (proof.stdout + proof.stderr).lower()), proof
    print("PASS a late worker joins the original first-fill broker after local publications and delivers a verified member", flush=True)


def check_first_fill_plot_routes(binary, root, enrollment, pool_id):
    selection = ["--devices", "cpu", "--compute-directory", enrollment, "--max-host-ram", "512M", "--config", os.devnull]
    keys = ["-k", 18, "--collection", 0, "-f", pool.FARMER, "--pool-ph", pool.POOL, "-S", pool.SEED]
    for layout in ("single", "group"):
        expected = None
        for mode in ("off", "auto"):
            directory = root / f"first-fill-{layout}-{mode}"
            directory.mkdir()
            manifest = directory / "job.tsv"
            settings = [*selection]
            if mode == "off":
                settings += ["--compute", "off"]
            if layout == "single":
                settings += ["--cpu-workers", 1]
                group = []
            else:
                settings += ["--workers", 1, "--window-bytes", "64K", "--checkpoint-bytes", "64K", "-t", directory]
                group = ["--group-members", 1]
            pool.run([binary, "plot", "-o", directory, "--manifest", manifest, *keys, *group, *settings])
            output, = directory.glob("*.gplot")
            # Seed/owner attribution comes from the plot bytes. A cpos group
            # name also contains the UTC minute in which its job was created.
            result = pool.digest(output)
            if mode == "off":
                expected = result
                continue
            assert result == expected, (layout, result, expected)
            output.unlink()
            pool.run([binary, "batch", manifest, *settings])
            assert pool.digest(output) == expected, layout
    grown = []
    for mode in ("off", "auto"):
        directory = root / f"first-fill-group-{mode}"
        output, = directory.glob("*.gplot")
        original_bytes = output.stat().st_size
        pool.run([binary, "grow", output, "--max-members", 2, "--workers", 1, "-t", directory,
                  "--window-bytes", "64K", "--checkpoint-bytes", "64K", "--compute", mode, *selection])
        assert output.stat().st_size > original_bytes
        grown.append(pool.digest(output))
    assert grown[0] == grown[1]
    command = [binary, "compute", "plotting"]
    account = ["--directory", enrollment, "--config", os.devnull]
    pool.run([*command, "add-pool", pool_id, *account])
    directory = root / "first-fill-withdrawn"
    directory.mkdir()
    single = [binary, "plot", "-o", directory, *keys, *selection, "--cpu-workers", 1]
    selected = pool.run(single, code=2)
    assert "group construction uses --workers" in selected.stderr, selected
    pool.run([*command, "remove-pool", pool_id, *account])
    pool.run(single)
    original, = (root / "first-fill-single-off").glob("*.gplot")
    assert pool.digest(directory / original.name) == pool.digest(original)
    print("PASS first-fill pool preserves ordinary plot routing, seeded output, manifest replay and local growth", flush=True)


def check_unselected_seed_scopes(binary, root):
    def produce(command, name, enrollment, *options, code=0):
        directory = root / (command + "-" + name)
        directory.mkdir(exist_ok=True)
        target = ["-o", directory] if command == "plot" else [
            directory, "--directory-only", "--max-total-members", 1, "--max-groups", 1, "--capacity-bytes", "32M", "--leave-free", 0]
        backend = [] if "--devices" in options else ["--backend", "cpu"]
        result = pool.run([binary, command, *target, "--group-members", 1, "-k", 18, "--collection", 0,
                           "-f", pool.FARMER, "--pool-ph", pool.POOL, "-S", pool.SEED, *backend,
                           "--compute-directory", enrollment, "--workers", 1, "--max-host-ram", "512M",
                           "--window-bytes", "64K", "--checkpoint-bytes", "64K", "--verbose", "--config", os.devnull, *options],
                          code=code)
        assert "Automatic broker on port" not in result.stderr, result
        if code:
            return result.stderr
        output, = directory.glob("*.gplot")
        return output

    nodes = []
    for name in ("seed-owner-a", "seed-owner-b"):
        enrollment = root / name
        cmd = [binary, "compute"]
        args = ["--directory", enrollment, "--config", os.devnull]
        pool.run([*cmd, "create", "--no-start", "--discovery", "off", *args])
        member = json.loads(pool.run([*cmd, "status", "--json", *args]).stdout)
        pool.run([*cmd, "plotting", "remove-pool", member["pool_id"], *args])
        nodes.append((enrollment, member["node_id"]))
    (first, owner), (second, other) = nodes
    absent = root / "uninitialized membership"
    for command in ("fill", "plot"):
        scoped = produce(command, "first", first)
        peer = produce(command, "second", second)
        assert pool.digest(peer) != pool.digest(scoped)
        assert pool.digest(produce(command, "override", second, "--compute-owner-id", owner)) == pool.digest(scoped)
        for mode, selection in (("auto", ["--devices", "cpu0"]), ("off", [])):
            options = ["--compute", mode, *selection, "--compute-owner-id"]
            output = produce(command, mode, absent, *options, owner)
            assert pool.digest(output) == pool.digest(scoped)
            assert pool.digest(produce(command, mode + "-peer", absent, *options, other)) == pool.digest(peer)
            retry = ["--resume"]
            if command == "plot":
                manifest, = output.parent.glob("*.tsv")
                retry += ["--manifest", manifest]
            stamp = output.stat().st_mtime_ns
            assert produce(command, mode, absent, *options, owner, *retry) == output
            refused = produce(command, mode, absent, *options, other, *retry, code=2)
            assert ("manifest does not match" if command == "plot" else "--compute-owner-id differs") in refused
            assert output.stat().st_mtime_ns == stamp and not absent.exists()
        legacy = produce(command, "legacy", first, "--compute", "off")
        assert pool.digest(legacy) != pool.digest(scoped)
        stamp = legacy.stat().st_mtime_ns
        assert produce(command, "legacy", first, "--resume") == legacy and legacy.stat().st_mtime_ns == stamp
        if command == "plot":
            manifest, = legacy.parent.glob("*.tsv")
            assert produce(command, "legacy", first, "--resume", "--manifest", manifest) == legacy
        assert produce(command, "first", first, "--resume") == scoped
    print("PASS fixed-seed storage owners and saved grouped plot/fill recovery after withdrawing all pools", flush=True)


def check_broker_signals(command, root):
    # Windows delivers Ctrl-Break to the console handler, not the C signal handler.
    for event in ([signal.CTRL_BREAK_EVENT] if os.name == "nt" else [signal.SIGINT, signal.SIGHUP]):
        port = pool.port()
        args = command("authority", "broker", "--listen", f"127.0.0.1:{port}", "--discovery", "off")
        broker = pool.Process(args, root / f"broker-signal-{event}.log",
                              creationflags=subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0)
        try:
            pool.wait_listener(broker, port)
            broker.process.send_signal(event)
            assert "cancel requested" in broker.finish(timeout=10)
        finally:
            broker.stop()
    print("PASS foreground broker stops after a single cancellation", flush=True)


def check(binary, root, service_manager=False):
    services = []
    manager_cleanup = ExitStack()
    worker_address = None
    sequence = 0
    directories = {name: root / name for name in ("authority", "worker", "owner")}

    def command(name, *args, config=os.devnull):
        return [str(binary), "compute", *map(str, args), "--directory", str(directories[name]), "--config", str(config)]

    def run(name, *args, code=0, env=None, config=os.devnull):
        nonlocal sequence
        result = subprocess.run(command(name, *args, config=config), capture_output=True, text=True, encoding="utf-8", timeout=30, env=env)
        sequence += 1
        (root / f"{sequence:03d}.log").write_text(result.stdout + result.stderr, encoding="utf-8")
        expected = (code,) if isinstance(code, int) else code
        assert result.returncode in expected, (args, result.returncode, result.stdout, result.stderr)
        assert "PRIVATE KEY" not in result.stdout + result.stderr
        return result

    def status(name, *args):
        return json.loads(run(name, "status", *args, "--json", "--timeout-ms", 2000).stdout)

    def until(check, timeout=20):
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            value = check()
            if value:
                return value
            time.sleep(0.1)
        raise AssertionError("compute state did not converge")

    def launch(name, *args, env=None, config=os.devnull):
        process = pool.Process(command(name, *args, config=config), root / f"{name}-{len(services)}.log", extra_env=env)
        services.append(process)
        return process

    def start(name, *args, port, config=os.devnull):
        process = launch(name, *args, config=config)
        pool.wait_listener(process, port)
        return process

    def pairing(process, creator, address, machine, purpose):
        def registered():
            assert process.process.poll() is None, process.log.read_text()
            listing = json.loads(run(creator, "approve", "--broker", address, "--json").stdout)
            return next((item for item in listing["pending"] if item["name"] == machine and item["purpose"] == purpose), None)
        item = until(registered)
        display = until(lambda: re.search(r"Pairing code: ([0-9A-Z-]+)", process.log.read_text()))
        assert item["request"] in process.log.read_text() and "code" not in item and display[1] not in json.dumps(item)
        return display[1]

    if sys.platform == "linux":
        import fcntl
        import pty
        import select
        import struct
        import termios

        screens = {}

        def open_terminal():
            master, terminal = pty.openpty()
            fcntl.ioctl(terminal, termios.TIOCSWINSZ, struct.pack("HHHH", 24, 100, 0, 0))
            screens[master] = DashboardScreen()
            return master, terminal

        def foreground():
            os.setsid()
            fcntl.ioctl(0, termios.TIOCSCTTY, 0)

        def screen(master, *markers, whole_frame=False, any_marker=(), wrapped_command=b""):
            received = bytearray()
            deadline = time.monotonic() + 20
            while True:
                frame = screens[master].visible() if whole_frame else received
                if (all(marker in frame for marker in markers) and (not any_marker or any(m in frame for m in any_marker))
                        and (not wrapped_command or b"".join(wrapped_command.split()) in b"".join(frame.split()))):
                    return frame
                left = deadline - time.monotonic()
                assert left > 0 and select.select([master], [], [], left)[0], (
                    [marker for marker in markers if marker not in frame], any_marker, wrapped_command, bytes(frame[-4000:]))
                data = os.read(master, 8192)
                screens[master].update(data)
                received.extend(data)

        def check_pool_command(master, owner, action, options=""):
            # A wrapped path can span terminal reads. Wait for the whole command.
            expected = f"'{binary}' compute {action} --directory '{directories[owner]}'{options}"
            screen(master, whole_frame=True, wrapped_command=expected.encode())

        @contextmanager
        def worker_observer(arguments, environment=None):
            master, terminal = open_terminal()
            initial = termios.tcgetattr(terminal)
            child = subprocess.Popen(arguments, stdin=terminal, stderr=terminal, stdout=subprocess.PIPE, preexec_fn=foreground,
                                     env={**(os.environ if environment is None else environment), "TERM": "xterm", "NO_COLOR": "1"})
            try:
                yield master, child
            finally:
                if child.poll() is None:
                    child.terminate()
                child.wait(timeout=10)
                try:
                    assert termios.tcgetattr(terminal) == initial
                finally:
                    child.stdout.close()
                    os.close(master)
                    os.close(terminal)

    def first_service_starts(environment=None):
        directories["setup-broker"] = root / "setup broker"
        directories["offline-worker"] = root / "offline-worker"
        try:
            with ExitStack() as sockets:
                occupied = sockets.enter_context(socket.socket())
                occupied.bind(("127.0.0.1", 0))
                port = occupied.getsockname()[1]
                occupied.listen()
                if socket.has_ipv6:
                    ipv6 = sockets.enter_context(socket.socket(socket.AF_INET6))
                    ipv6.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 1)
                    ipv6.bind(("::1", port))
                    ipv6.listen()
                failed = run("setup-broker", "create", "--name", "storage-a", "--broker-port", port,
                             "--discovery", "off", "--interface", "lo", env=environment, code=1)
                assert f"[::]:{port}" in failed.stderr and "choose an available port" in failed.stderr, failed
                assert "compute create --directory" in failed.stderr and str(directories["setup-broker"]) in failed.stderr
                if os.name != "nt":
                    assert shlex.split(failed.stderr.split("Retry broker startup with ")[1]) == command("setup-broker", "create")
                assert "compute join" not in failed.stdout and "compute invite" not in failed.stdout
                if socket.has_ipv6:
                    ipv6.close()
                    run("setup-broker", "create", env=environment)
                    running = status("setup-broker")
                    assert running["defaults"]["broker"] == f"[::1]:{port}" and running["brokers"][0]["authenticated"], running
                    run("setup-broker", "create", env=environment)
                    assert status("setup-broker")["defaults"]["broker"] == f"[::1]:{port}"
                    staged = pool.port()
                    run("setup-broker", "configure", "--broker-port", staged)
                    assert status("setup-broker", "--broker", f"[::1]:{port}")["defaults"]["broker"] == f"[::1]:{staged}"
                    run("setup-broker", "create", "--no-start", "--broker-port", port)
                    run("setup-broker", "service", "stop", "--role", "broker", env=environment)
            instructions = run("setup-broker", "create", env=environment).stdout
            plotter = status("setup-broker")
            assert plotter["defaults"]["broker"] == f"127.0.0.1:{port}" and plotter["defaults"]["broker_port"] == port
            assert plotter["name"] == "storage-a" and plotter["brokers"][0]["authenticated"]
            assert "compute invite FILE --name NAME --directory" in instructions
            assert f"xchplot2 compute join FILE --broker HOST:{port}" in instructions and "127.0.0.1" not in instructions
            assert "replace FILE with --pool " + plotter["pool_id"] in instructions and "compute join --pool" not in instructions
            if os.name != "nt":
                invite = next(line for line in instructions.splitlines() if "compute invite" in line)
                assert shlex.split(invite) == [str(binary), "compute", "invite", "FILE", "--name", "NAME",
                                                "--directory", str(directories["setup-broker"])]
            invitation = root / "offline worker.invite"
            issued = run("setup-broker", "invite", invitation, "--name", "offline-worker").stdout
            assert f"xchplot2 compute join 'offline worker.invite' --broker HOST:{port}" in issued, issued
            quiet = run("setup-broker", "create", "--quiet", env=environment).stdout
            assert "compute join" not in quiet and "compute invite" not in quiet
            run("setup-broker", "service", "start", "--role", "broker", env=environment)
            if socket.has_ipv6:
                run("setup-broker", "service", "stop", "--role", "broker", env=environment)
                with socket.socket() as occupied:
                    occupied.bind(("127.0.0.1", 0))
                    port = occupied.getsockname()[1]
                    occupied.listen()
                    run("setup-broker", "configure", "--broker-port", port)
                    run("setup-broker", "service", "start", "--role", "broker", env=environment)
                    running = status("setup-broker")
                    assert running["defaults"]["broker"] == f"[::1]:{port}" and running["brokers"][0]["authenticated"], running
            new_port = pool.port()
            for stage in (("create", "--no-start"), ("configure",)):
                run("setup-broker", *stage, "--broker-port", new_port)
                run("setup-broker", "create", env=environment)
                running = status("setup-broker")
                assert running["defaults"]["broker"] == f"127.0.0.1:{new_port}" and running["brokers"][0]["authenticated"], running
                new_port = pool.port()
            if environment:
                previous_calls = calls.read_bytes()
                rejected = run("setup-broker", "create", "--name", "storage-b", "--broker-port", new_port, env=environment, code=1)
                assert "--name must match" in rejected.stderr and calls.read_bytes() == previous_calls
                assert status("setup-broker")["defaults"] == running["defaults"]
                unavailable = dict(environment, PATH=str(root / "missing-manager"))
                failed = run("setup-broker", "create", "--broker-port", new_port, env=unavailable, code=1)
                assert "compute create --directory" in failed.stderr and "compute join" not in failed.stdout
                run("setup-broker", "create", env=environment)
                running = status("setup-broker")
                assert running["defaults"]["broker"] == f"127.0.0.1:{new_port}" and running["brokers"][0]["authenticated"], running
            run("setup-broker", "create", "--no-start", "--discovery", "on")
            instructions = run("setup-broker", "create", env=environment).stdout
            advertised_port = running["defaults"]["broker"].rsplit(":", 1)[1]
            join = "xchplot2 compute join --pool " + plotter["pool_id"]
            assert join + "\n" in instructions and "compute invite" not in instructions
            assert f"{join} --broker HOST:{advertised_port}\n" in instructions, instructions
            def advertised():
                rows = json.loads(run("setup-broker", "discover", "--interface", "lo", "--timeout-ms", 1500, "--json").stdout)["pools"]
                return any(p["pool_id"] == plotter["pool_id"] and p["advertised"] for p in rows)
            until(advertised)

            instructions = run("setup-broker", "create", "--broker-policy", "invite", env=environment).stdout
            assert "compute invite FILE --name NAME" in instructions and "xchplot2 compute join FILE" in instructions
            assert "compute join --pool" not in instructions
            assert f"compute join FILE --broker HOST:{advertised_port}\n" in instructions, instructions
            run("setup-broker", "service", "stop", "--role", "broker", env=environment)
            run("setup-broker", "configure", "--discovery", "off", "--broker", "[2001:db8::123]:18444")
            issued = run("setup-broker", "invite", invitation, "--name", "offline-worker").stdout
            assert "compute join 'offline worker.invite' --broker '[2001:db8::123]:18444'" in issued, issued
            with socket.socket() as occupied:
                occupied.bind(("127.0.0.1", 0))
                occupied.listen()
                endpoint = f"127.0.0.1:{occupied.getsockname()[1]}"
                failed = run("offline-worker", "join", "--background", invitation, "--listen", endpoint, "--discovery", "off",
                             "--offer-backend", "cpu", "--offer-cpus", 1, "--offer-ram", "512M", "--quiet", env=environment, code=1)
                assert endpoint in failed.stderr and "choose an available port" in failed.stderr and not failed.stdout, failed
                assert "compute join --background --directory" in failed.stderr and str(directories["offline-worker"]) in failed.stderr
                if os.name != "nt":
                    assert shlex.split(failed.stderr.split("Retry with ")[1]) == command("offline-worker", "join", "--background")
                for action in ("start", "restart"):
                    failed = run("offline-worker", "service", action, "--quiet", env=environment, code=1)
                    assert endpoint in failed.stderr and f"compute service {action} --role worker" in failed.stderr
            joined = run("offline-worker", "join", "--background", env=environment)
            missing = run("offline-worker", "service", "status", "--role", "broker", env=environment, code=1)
            assert "compute service install --role broker" in missing.stderr, missing
            assert "LAN discovery is off" in joined.stderr and "compute join --background --pool" in joined.stderr, joined
            if os.name != "nt":
                assert shlex.split(missing.stderr.split("To install it, run ")[1]) == command(
                    "offline-worker", "service", "install", "--role", "broker")
                assert shlex.split(joined.stderr.splitlines()[-1]) == command(
                    "offline-worker", "join", "--background", "--pool", plotter["pool_id"], "--broker", "HOST:PORT")
            assert "Broker: no address configured, LAN discovery off" in run("offline-worker", "status").stdout
            own = status("offline-worker", "--worker", endpoint)
            assert own["plot_format"] == "pos2-1.0"
            assert own["workers"][0]["generation_compatible"] and own["workers"][0]["codec_compatible"]
            assert own["worker_lifetime"] == "background" and own["workers"][0]["node_id"] == own["node_id"] and not own["brokers"]
            instance = own["workers"][0]["instance"]
            local = status("offline-worker")
            assert not local["defaults"]["discovery"] and not local["brokers"] and [w["instance"] for w in local["workers"]] == [instance], local
            for action, state in (("pause", "paused"), ("drain", "drained"), ("resume", "accepting")):
                change = json.loads(run("offline-worker", action, "--json", "--timeout-ms", 2000).stdout)
                assert change["changed"] == 1 and change["workers"][0]["instance"] == instance, change
                if action == "resume":
                    check_lending_admission(change["workers"][0])
                else:
                    assert change["workers"][0]["admission"] == state, change
            pinned = json.loads(run("offline-worker", "pause", "--worker", f"127.0.0.1:{pool.port()}",
                                    "--timeout-ms", 1000, "--json", code=1).stdout)
            assert not pinned["changed"] and not pinned["workers"], pinned
            receipt = directories["offline-worker"] / "worker-endpoint"
            saved_listener = receipt.read_bytes()
            try:
                receipt.write_bytes(saved_listener.replace(instance.encode(), b"0" * 64))
                stale = json.loads(run("offline-worker", "pause", "--timeout-ms", 2000, "--json", code=1).stdout)
                assert not stale["changed"] and not stale["workers"] and any("instance changed" in e["message"] for e in stale["errors"]), stale
                check_lending_admission(status("offline-worker", "--worker", endpoint)["workers"][0])
            finally:
                receipt.write_bytes(saved_listener)
            if sys.platform == "linux":
                with worker_observer(command("offline-worker", "status", "--tui"), environment) as (master, observer):
                    screen(master, b"Waiting for broker", b"Worker endpoint", b"q Close", whole_frame=True)
                    os.write(master, b"q")
                    assert observer.wait(timeout=5) == 0 and not observer.stdout.read()
                assert status("offline-worker", "--worker", endpoint)["workers"][0]["instance"] == own["workers"][0]["instance"]
            run("offline-worker", "configure", "--worker-port", 0, "--interface", "lo")
            run("offline-worker", "service", "restart", env=environment)
            own = status("offline-worker", "--worker", endpoint)
            assert own["defaults"]["worker_port"] == 0 and own["workers"][0]["endpoint"] == endpoint
            invalid = run("offline-worker", "join", "--background", "--listen", "127.0.0.1:0", env=environment, code=1)
            assert "nonzero port" in invalid.stderr
            port = endpoint.rsplit(":", 1)[1]
            def firewall(*args, code=0):
                return run("offline-worker", "firewall", *args, "--quiet", code=code).stdout
            worker = ("--role", "worker", "--from", "127.0.0.1")
            assert firewall("--firewall", "ufw", *worker).strip() == f"sudo ufw allow in on lo proto tcp from 127.0.0.1 to 127.0.0.1 port {port}"
            assert not firewall("--firewall", "ufw", "--role", "worker", "--from", "::1", code=1)
            rules = firewall("--firewall", "firewalld", "--zone", "test", *worker)
            assert rules.count(f'destination address="127.0.0.1" port port="{port}" protocol="tcp"') == 2
            rules = firewall("--firewall", "windows", "--role", "both", "--from", "127.0.0.1", "--interface", "Plot LAN")
            assert rules.count("New-NetFirewallRule") == 2 and rules.count("-InterfaceAlias 'Plot LAN'") == 2
            assert f"-LocalPort {port} -RemoteAddress '127.0.0.1' -LocalAddress '127.0.0.1'" in rules
            assert f"-LocalPort {own['defaults']['broker_port']} -RemoteAddress '127.0.0.1' -InterfaceAlias" in rules
        finally:
            # Each generated service is owned by a disposable node ID.
            for name, role in (("offline-worker", "worker"), ("setup-broker", "broker")):
                if directories[name].exists():
                    run(name, "service", "remove", "--role", role, env=environment)
        print("PASS first broker and worker bind failures, retry, running service reuse and offline worker startup", flush=True)

    def managed_service():
        # The service name contains this disposable node's random stable ID.
        # Always remove it, including when registration succeeds but start fails.
        try:
            run("authority", "service", "install")
            node = status("authority")["node_id"]

            def worker_instance(previous=None):
                return next((w["instance"] for w in status("owner")["workers"]
                             if w["node_id"] == node and w["instance"] != previous), None)

            instance = until(worker_instance)
            for mode in ((), ("--background",)):
                run("authority", "join", *mode, "--listen", broker_address, code=1)
                assert worker_instance() == instance and status("authority")["worker_lifetime"] == "background"
            run("authority", "service", "start")
            assert until(worker_instance) == instance
            for _ in range(3):
                for action in ("status", "stop", "start", "restart"):
                    run("authority", "service", action)
                instance = until(lambda: worker_instance(instance))
        except Exception:
            try:
                result = run("authority", "service", "status")
                print("Service status after failure:\n" + result.stdout + result.stderr, file=sys.stderr, flush=True)
            except Exception as error:
                print("Cannot inspect service after failure:", error, file=sys.stderr, flush=True)
            raise
        finally:
            run("authority", "service", "remove")
        print("PASS native user service worker startup, control and removal", flush=True)

    try:
        directories["service-settings"] = root / "broker service settings"
        home = root / "service config"
        environment = dict(os.environ, XDG_CONFIG_HOME=str(home), APPDATA=str(home))
        config_dir = home / "xchplot2"
        config_dir.mkdir(parents=True)
        with socket.socket() as occupied:
            occupied.bind(("127.0.0.1", 0))
            occupied.listen()
            (config_dir / "config.toml").write_text(
                f'[compute.broker]\nlisten = "127.0.0.1:{occupied.getsockname()[1]}"\n', encoding="utf-8")
            port = pool.port()
            run("service-settings", "create", "--no-start", "--broker-port", port, "--discovery", "off", "--interface", "lo", env=environment)
            definition = run("service-settings", "service", "print", "--role", "broker", env=environment).stdout
            if os.name == "nt":
                action = ET.fromstring(definition).find(".//{*}Exec")
                args = subprocess.list2cmdline([action.findtext("{*}Command")]) + " " + action.findtext("{*}Arguments")
            else:
                action = next(line.removeprefix("ExecStart=") for line in definition.splitlines() if line.startswith("ExecStart="))
                args = [arg.replace("%%", "%").replace("$$", "$") for arg in shlex.split(action)]
            with subprocess.Popen(args, env=environment, stdout=subprocess.PIPE, stderr=subprocess.STDOUT) as service:
                def ready():
                    assert service.poll() is None, service.stdout.read().decode(errors="replace")
                    with socket.socket() as probe:
                        return probe.connect_ex(("127.0.0.1", port)) == 0
                try:
                    until(ready)
                    assert status("service-settings", "--broker", f"127.0.0.1:{port}")["brokers"][0]["authenticated"]
                finally:
                    service.terminate()
                    service.wait(timeout=10)
        for name in ("create", "join", "leave", "plotting", "members", "revoke", "renew-request", "renew-sign", "renew-import", "policy-export", "policy-import",
                     "discover", "approve", "deny", "status", "pause", "drain", "resume", "service", "firewall"):
            assert "Usage:" in run("authority", name, "--help").stdout
        for name, advanced in (("join", "--max-task-bytes"), ("broker", "--max-tasks")):
            common = run("authority", name, "--help").stdout
            detailed = run("authority", name, "--help-all").stdout
            assert "--verbose" in common and advanced not in common and advanced in detailed
        assert not status("authority")["configured"]
        check_session_firewall(run)
        assert not status("authority")["configured"]
        check_desktop_help(binary, root)
        check_practice(binary, root)
        check_market(binary, root)
        check_without_account_directory(binary, root)
        check_first_fill_compute_room(binary, root)
        check_first_fill_late_worker(binary, root, until)
        check_unselected_seed_scopes(binary, root)
        initialized = run("authority", "create", "--no-start", "--name", "authority", "--quiet")
        assert "Created pool" in initialized.stdout and "Plot, fill" not in initialized.stdout
        created = status("authority")
        assert created["worker_lifetime"] == "stopped" and created["plotting_source"], created
        original_node = created["node_id"]
        assert "Pool " in run("authority", "create", "--no-start", "--quiet").stdout
        create_config = root / "create.toml"
        create_config.write_text('[compute.create]\nname="other"\n', encoding="utf-8")
        rejected = run("authority", "create", "--no-start", "--broker-policy", "invite", config=create_config, code=1)
        assert "--name must match the saved name (authority)" in rejected.stderr and "separate --directory" in rejected.stderr
        run("authority", "create", "--no-start", "--name", "authority", config=create_config)
        assert status("authority") == created
        run("authority", "create", "--no-start", "--offer-backend", "invalid", code=1)
        assert status("authority")["node_id"] == original_node
        directories["setup-plotter"] = root / "setup-plotter"
        run("setup-plotter", "create", "--no-start", "--name", "new-plotter", "--offer-cpus", 1, "--offer-ram", "512M", "--offer-backend", "cpu", "--worker-port", 18445)
        assert status("setup-plotter")["configured"]
        assert status("setup-plotter")["defaults"]["worker_port"] == 18445
        before = (directories["setup-plotter"] / "profile").read_bytes()
        rendered = run("setup-plotter", "firewall", "--firewall", "firewalld", "--zone", "FedoraServer",
                       "--from", "10.1.10.20/32", "--role", "broker", "--discovery", "off").stdout
        rule = 'rule family="ipv4" source address="10.1.10.20/32" port port="18444" protocol="tcp" accept'
        assert f"sudo firewall-cmd --zone=FedoraServer --add-rich-rule='{rule}'" in rendered
        assert f"sudo firewall-cmd --zone=FedoraServer --permanent --add-rich-rule='{rule}'" in rendered
        rendered = run("setup-plotter", "firewall", "--firewall", "ufw", "--interface", "eth0",
                       "--from", "2001:db8::/64", "--role", "worker", "--discovery", "on").stdout
        assert "sudo ufw allow in on eth0 proto tcp from 2001:db8::/64 to any port 18445" in rendered
        assert "sudo ufw allow in on eth0 proto udp from 2001:db8::/64 to any port 5353" in rendered
        windows = run("setup-plotter", "firewall", "--firewall", "windows", "--interface", "Jen's ‘LAN’",
                      "--from", "10.1.10.20", "--role", "worker", "--discovery", "on").stdout
        assert windows.count("New-NetFirewallRule") == 2 and "-LocalPort 18445" in windows and "-LocalPort 5353" in windows
        assert windows.count("-RemoteAddress '10.1.10.20' -InterfaceAlias 'Jen''s ‘‘LAN’’'") == 2
        assert not run("setup-plotter", "firewall", "--firewall", "windows", "--from", "10.1.10.20",
                       "--interface", "Ether*", code=1).stdout
        for invalid in ("10.0.0.1/33", "2001:db8::/129", "peer.example", "10.0.0.1;echo bad", "fe80::1%eth0"):
            assert not run("setup-plotter", "firewall", "--firewall", "ufw", "--from", invalid, code=1).stdout
        assert not run("setup-plotter", "firewall", "--firewall", "firewalld", "--from", "10.0.0.1", code=1).stdout
        for setting, value in (("--broker-port", 0), ("--worker-port", 65536), ("--worker-port", 18444)):
            run("setup-plotter", "configure", setting, value, code=1)
        assert (directories["setup-plotter"] / "profile").read_bytes() == before
        files = set(directories["setup-plotter"].iterdir())
        run("setup-plotter", "join", "--tls-timeout-ms", 3600001, code=1)
        assert set(directories["setup-plotter"].iterdir()) == files
        assert (directories["setup-plotter"] / "profile").read_bytes() == before
        print("PASS source-scoped literal firewall commands, IPv6, input rejection and read-only rendering", flush=True)
        for name in ("worker", "owner"):
            invitation = root / (name + ".invite")
            run("authority", "invite", invitation, "--name", name)
            if name == "owner":
                run(name, "plotting", "add-pool", "--invitation", invitation)
            else:
                port = pool.port()
                rejected = run(name, "join", invitation, "--discovery", "off", "--broker", f"127.0.0.1:{pool.port()}", code=1)
                enrolled = status(name)
                assert "Enrollment is saved" in rejected.stderr and enrolled["pool_id"] == created["pool_id"]
                assert enrolled["worker_lifetime"] == "stopped" and enrolled["defaults"]["broker"] == "auto", enrolled
                listing = run(name, "discover", "--interface", "lo", "--timeout-ms", 100).stdout
                for action in ("join --pool", "plotting add-pool"):
                    assert f"compute {action} {created['pool_id']} --broker HOST:PORT" in listing, listing
                new = start(name, "join", invitation, "--offer-backend", "cpu", "--offer-cpus", 1,
                            "--offer-ram", "512M", "--listen", f"127.0.0.1:{port}", "--discovery", "off", port=port)
                if os.name != "nt":
                    hint = next(line for line in new.log.read_text(encoding="utf-8").splitlines() if " compute join " in line)
                    assert shlex.split(hint) == command(name, "join", "--pool", created["pool_id"], "--broker", "HOST:PORT")
                # An interrupted foreground selection retains its explicit bind address.
                configured_port = pool.port()
                new.process.kill()
                assert new.process.wait(timeout=10) != 0
                changed = run(name, "configure", "--worker-port", configured_port)
                assert f"127.0.0.1:{port} takes precedence" in changed.stdout and "compute leave" in changed.stdout, changed.stdout
                assert status(name)["defaults"]["worker_port"] == configured_port
                restored = start(name, "join", port=port)
                run(name, "leave")
                restored.finish()
        refused = run("worker", "join", root / "owner.invite", code=1)
        assert "differs from this machine's saved compute enrollment" in refused.stderr
        broker_port, worker_port = pool.port(), pool.port()
        broker_address, worker_address = f"127.0.0.1:{broker_port}", f"127.0.0.1:{worker_port}"
        for name in ("authority", "worker", "owner"):
            run(name, "configure", "--discovery", "off", "--broker", broker_address,
                "--offer-backend", "cpu", "--offer-cpus", 2, "--offer-ram", "1G", "--max-brokers", 32,
                "--broker-port", broker_port, "--interface", "lo")
        run("worker", "configure", "--worker-port", worker_port)
        assert not run("authority", "firewall", "--firewall", "ufw", "--role", "worker", "--from", "127.0.0.1", code=1).stdout
        config = root / "verbose.toml"
        config.write_text('[defaults]\nverbose=true\nquiet=false\nk=28\ndevices="cpu"\n[compute]\nlend-when="idle"\n', encoding="utf-8")
        assert "Usage:" in run("authority", "service", "--help", config=config).stdout
        common = run("authority", "status").stdout
        detailed = run("authority", "status", config=config).stdout
        assert "Machine: authority" in common and "Node:" not in common and "Offered defaults:" not in common
        assert "Node:" in detailed and "Certificate expires:" in detailed and "Offered defaults:" in detailed
        assert run("authority", "status", "--no-verbose", config=config).stdout == common
        quiet = run("authority", "status", "--no-verbose", "-q", config=config).stdout
        assert "No authenticated live services" in quiet and "Machine:" not in quiet
        assert run("authority", "status", "-q", config=config).stdout == quiet
        conflict = run("authority", "status", "-q", "-v", config=config, code=1)
        assert "mutually exclusive" in conflict.stderr, conflict
        assert status("authority") == json.loads(run("authority", "status", "--json", config=config).stdout)
        assert run("authority", "status", "--json", "--no-json").stdout == common
        roster = run("authority", "members").stdout
        assert " active authority" in roster and "Policy generation:" not in roster
        assert run("authority", "members", "-q").stdout == roster
        assert run("authority", "members", "--json", "--no-json").stdout == roster
        registry = json.loads(run("authority", "members", "--json").stdout)
        assert registry["can_invite"] and registry["policy_generation"]
        assert any(row["node_id"] == registry["node_id"] and row["name"] == "authority"
                   and not row["revoked"] for row in registry["members"])
        assert all(set(row) == {"name", "node_id", "revoked"} for row in registry["members"])
        assert "Policy generation:" in run("authority", "members", config=config).stdout
        print("PASS concise/verbose/quiet output, configuration overrides and invariant JSON status", flush=True)
        check_broker_signals(command, root)
        worker_args = ("join", "--offer-slots", 1, "--generation-threads", 1,
                       "--max-frame-bytes", "64K", "--max-task-bytes", "16M", "--quiet", "--no-quiet")
        worker = start("worker", *worker_args, root / "worker.invite", port=worker_port)
        until(lambda: "Waiting for an authenticated broker connection. Check broker availability, network and firewall settings."
              in worker.log.read_text(encoding="utf-8"))
        authority_broker = start("authority", "broker", "--worker-ms", 3000, "--pairing", "on",
                                 "--lease-ms", 3000, "--verbose", "--no-verbose", port=broker_port)
        with socket.socket() as stalled:
            stalled.bind(("127.0.0.1", 0))
            stalled.listen()
            slow = f"localhost:{stalled.getsockname()[1]}"
            routes = json.loads(run("authority", "status", "--broker", slow, "--broker", broker_address,
                                    "--timeout-ms", 500, "--json").stdout)
            assert [entry["endpoint"] for entry in routes["brokers"]] == [broker_address] and routes["errors"], routes
        aliases = status("authority", "--broker", broker_address, "--broker", f"localhost:{broker_port}")
        assert len(aliases["brokers"]) == 1, aliases
        if socket.has_ipv6:
            shared_port = pool.port()
            ipv4, ipv6 = f"127.0.0.1:{shared_port}", f"[::1]:{shared_port}"
            first = start("authority", "broker", "--listen", ipv4, "--discovery", "off", port=shared_port)
            second = launch("authority", "broker", "--listen", ipv6, "--discovery", "off")
            try:
                def ipv6_ready():
                    assert second.process.poll() is None, second.log.read_text()
                    with socket.socket(socket.AF_INET6) as probe:
                        return probe.connect_ex(("::1", shared_port)) == 0
                until(ipv6_ready)
                distinct = status("authority", "--broker", ipv4, "--broker", ipv6)
                assert f"broker listening on {ipv6}" in second.log.read_text(encoding="utf-8")
                assert {entry["endpoint"] for entry in distinct["brokers"]} == {ipv4, ipv6}, distinct
                directories["routed-worker"] = root / "routed-worker"
                run("routed-worker", "create", "--no-start", "--discovery", "off", "--join-policy", "invite")
                invitation = root / "routed.invite"
                run("authority", "invite", invitation, "--name", "routed worker")
                run("routed-worker", "plotting", "add-pool", "--invitation", invitation, "--join-policy", "invite")
                run("routed-worker", "plotting", "add-pool", "--broker", ipv4, "--discovery", "off")
                port = pool.port()
                routed = start("routed-worker", "join", "--broker", ipv6, "--listen", f"0.0.0.0:{port}",
                               "--discovery", "off", "--offer-backend", "cpu", "--offer-cpus", 1, "--offer-ram", "512M", port=port)
                try:
                    record = until(lambda: next(iter(status("authority", "--broker", ipv6)["workers"]), None))
                    assert record["endpoint"] == f"127.0.0.1:{port}", record
                    assert status("routed-worker", "--worker", record["endpoint"])["workers"][0]["instance"] == record["instance"]
                    until(lambda: "Registered with " in routed.log.read_text())
                    second.stop()
                    first.stop()
                    until(lambda: "Retrying the configured broker addresses." in routed.log.read_text())
                finally:
                    routed.stop()
            finally:
                second.stop()
                first.stop()
        policies = ("open", "approve", "code", "invite")
        saved = status("authority")["defaults"]
        assert saved["broker_policy"] == saved["join_policy"] == "open"
        profile = directories["authority"] / "profile"
        before = profile.read_bytes()
        for option in ("--timeout-ms", "--idle-ms"):
            run("authority", "broker", "--listen", f"127.0.0.1:{pool.port()}", "--broker-policy", "invite",
                option, 3600001, code=1)
            assert profile.read_bytes() == before
        directories["bad-offer"] = root / "bad-offer"
        run("bad-offer", "join", "--broker", broker_address, "--offer-backend", "invalid", code=1)
        assert not directories["bad-offer"].exists()
        run("bad-offer", "join", "--background", root / "worker.invite", "--offer-cpus", 1, "--generation-threads", 2, code=1)
        assert not directories["bad-offer"].exists()
        run("bad-offer", "join", root / "worker.invite", "--tls-timeout-ms", 3600001, "--discovery", "off", code=1)
        assert not directories["bad-offer"].exists()
        directories["open-worker"] = root / "open-worker"
        open_worker_port = pool.port()
        open_worker = start("open-worker", "join", "--broker", broker_address, "--listen", f"127.0.0.1:{open_worker_port}",
                            "--offer-backend", "cpu", "--offer-cpus", 1, "--offer-ram", "512M", "--discovery", "off", port=open_worker_port)
        enrollment = status("open-worker")
        node = enrollment["node_id"]
        assert enrollment["worker_lifetime"] == "foreground" and not enrollment["plotting_source"], enrollment
        assert enrollment["defaults"]["worker_port"] == 0
        def registered_instance():
            return next((w["instance"] for w in status("authority")["workers"] if w["node_id"] == node), None)
        instance = until(registered_instance)
        # A short roster limits automatic worker checks, not checks of explicit addresses.
        def limited_roster():
            report = status("authority", "--broker", broker_address, "--limit", 1)
            return report if report["brokers"][0]["summary"]["workers"] > 1 else None
        limited = until(limited_roster)
        assert limited["brokers"][0]["truncated"] and limited["worker_routes_partial"], limited
        assert not limited["broker_routes_partial"] and not limited["errors"] and len(limited["workers"]) == 1, limited
        notice = run("authority", "status", "--broker", broker_address, "--limit", 1).stderr
        assert "--limit" in notice and "--worker HOST:PORT" in notice, notice
        targeted = status("authority", "--broker", broker_address, "--limit", 1, "--worker", worker_address)
        assert targeted["brokers"][0]["truncated"] and not targeted["worker_routes_partial"], targeted
        assert [w["endpoint"] for w in targeted["workers"]] == [worker_address], targeted
        profile = directories["open-worker"] / "profile"
        before = profile.read_bytes()
        for args in (("--tls-timeout-ms", 3600001), ("--max-frame-bytes", "65M", "--max-task-bytes", "128M"),
                     ("--offer-backend", "gpu", "--device", 2147483647, "--offer-vram", "2G"),
                     ("--tier", "unknown"), ("--listen", broker_address), ("--background", "--listen", broker_address)):
            rejected = run("open-worker", "join", *args, code=1)
            if args[0] == "--tier":
                assert "--tier expects" in rejected.stderr and "compact" in rejected.stderr, rejected
            assert profile.read_bytes() == before and open_worker.process.poll() is None
            assert registered_instance() == instance
        assert "Pairing code:" not in open_worker.log.read_text()
        run("open-worker", "leave")
        open_worker.finish()
        run("open-worker", "leave")
        stopped = status("open-worker")
        assert stopped["node_id"] == node and stopped["worker_lifetime"] == "stopped" and not stopped["plotting_source"]
        assert stopped["worker_lend_when"] is None, stopped
        assert stopped["defaults"]["cpus"] == stopped["defaults"]["host_bytes"] == 0, stopped
        run("open-worker", "configure", "--offer-cpus", 4, "--offer-ram", "1G", "--max-brokers", 2)
        lend_config = root / "lend.toml"
        lend_config.write_text('[compute.join]\nlend-when = "idle"\n', encoding="utf-8")
        for offer, default, args, effective, brokers in ((1, "idle", ("--lend-when", "available", "--max-brokers", 8), "idle", 8),
                                                         (3, "available", ("--max-brokers", 1), "idle", 1),
                                                         (3, "available", ("--lend-when", "available"), "available", 2)):
            address = f"127.0.0.1:{open_worker_port}"
            run("open-worker", "configure", "--lend-when", default)
            session = start("open-worker", "join", "--listen", address, "--offer-cpus", offer,
                            "--offer-backend", "cpu", *args, port=open_worker_port, config=lend_config)
            observed = status("open-worker", "--worker", address)
            assert observed["defaults"]["cpus"] == 4 and observed["defaults"]["lend_when"] == default, observed
            assert observed["defaults"]["max_brokers"] == 2 and observed["workers"][0]["broker_limit"] == brokers, observed
            assert observed["worker_lend_when"] == effective, observed
            lending = observed["workers"][0]
            assert lending["hardware"]["partition"]["cpus"] == offer and 0 <= lending["capacity"]["cpus"] <= offer, lending
            check_lending_admission(lending, idle_only=effective == "idle")
            assert "Selected worker lending policy: " + effective in run("open-worker", "status", "--worker", address, "-v").stdout
            run("open-worker", "leave")
            session.finish()
        profile = (directories["open-worker"] / "profile").read_bytes()
        credentials = directories["open-worker"] / "credentials.pem"
        tls = ["--ca", directories["open-worker"] / "ca.pem", "--cert", credentials, "--key", credentials]
        direct_args = ["join", *tls, "--broker", broker_address, "--listen", address]
        direct = start("open-worker", *direct_args, port=open_worker_port)
        try:
            direct_offer = status("open-worker", "--worker", address)["workers"][0]
            assert not direct_offer["durable_control"] and all(direct_offer["hardware"]["partition"][key] > 0 for key in ("cpus", "host_bytes")), direct_offer
            direct_status = ["status", "--worker", address, *tls, "--tui"]
            report = json.loads(run("authority", *direct_status, "--json").stdout)
            assert report["credentials"] == "direct-tls" and not report["errors"] and "pool_id" not in report["workers"][0]
            assert report["plot_format"] == "pos2-1.0" and report["workers"][0]["generation_compatible"]
            assert report["workers"][0]["codec_compatible"]
            assert report["workers"][0]["instance"] == direct_offer["instance"]
            progress = report["workers"][0]["progress"]
            assert progress == direct_offer["progress"] and progress["since"] == "worker-start", progress
            assert progress["accepted_members"] == progress["accepted_chunks"] == progress["payload_bytes"] == 0, progress
            if sys.platform == "linux":
                with worker_observer(command("authority", *direct_status)) as (master, observer):
                    screen(master, b"Direct TLS", b"Worker endpoint", b"q Close", whole_frame=True)
                    os.write(master, b"q")
                    assert observer.wait(timeout=5) == 0 and not observer.stdout.read()
            assert (directories["open-worker"] / "profile").read_bytes() == profile
        finally:
            direct.stop()
        if sys.platform == "linux":
            # A normal status command may open a broker or emit JSON. The
            # printed observer should always reopen the detached worker.
            observer_home = root / "observer settings"
            (observer_home / "xchplot2").mkdir(parents=True)
            (observer_home / "xchplot2/config.toml").write_text("[compute.status]\nbroker=auto\njson=true\n")
            observer_env = dict(os.environ, XDG_CONFIG_HOME=str(observer_home))
            with worker_observer(command("open-worker", *direct_args, "--tui")) as (view, detached):
                screen(view, b"Worker resources", b"q Detach", whole_frame=True)
                os.write(view, b"q")
                notice = screen(view, b"compute status --tui", b"--key ", str(credentials).encode()).decode()
                reopen = shlex.split(next(line.strip() for line in notice.splitlines() if "compute status --tui" in line))
                assert "--directory" not in reopen and reopen[reopen.index("--worker") + 1] == address
                with worker_observer(reopen, observer_env) as (observing, observer):
                    screen(observing, b"Direct TLS", b"Worker endpoint", b"q Close", whole_frame=True)
                    os.write(observing, b"\x03")
                    assert observer.wait(timeout=5) == 0 and detached.poll() is None
                os.write(view, b"\x03")
                assert detached.wait(timeout=10) == 0
        occupied = run("open-worker", "join", "--offer-backend", "cpu", "--listen", broker_address, code=1)
        assert broker_address in occupied.stderr and "choose an available port" in occupied.stderr, occupied
        for broker_mode in policies:
            if broker_mode != "open":
                run("authority", "configure", "--broker-policy", broker_mode)
            for join_mode in policies:
                name = f"{broker_mode}-{join_mode}"
                directories[name] = root / name
                mode = max((broker_mode, join_mode), key=policies.index)
                args = ["plotting", "add-pool", "--name", name, "--broker", broker_address]
                if join_mode != "open":
                    args.extend(["--join-policy", join_mode])
                if mode == "invite":
                    assert "invitation" in run(name, *args, code=1).stderr and not directories[name].exists()
                    continue
                joining = launch(name, *args)
                if mode != "open":
                    def pending():
                        items = json.loads(run("authority", "approve", "--broker", broker_address, "--json").stdout)["pending"]
                        return next((item for item in items if item["name"] == name), None)
                    request = until(pending)
                    assert request["policy"] == mode and not directories[name].exists()
                    if name == "open-approve":
                        listing = run("authority", "approve", "--broker", broker_address).stdout
                        for action in ("approve", "deny"):
                            hint = next(line for line in listing.splitlines() if f"compute {action} REQUEST" in line)
                            assert "--directory" in hint and f"--broker '{broker_address}'" in hint, hint
                            if os.name != "nt":
                                assert shlex.split(hint) == [str(binary), "compute", action, "REQUEST",
                                                              "--directory", str(directories["authority"]),
                                                              "--broker", broker_address], hint
                    credential = request["request"]
                    if mode == "code":
                        run("authority", "approve", credential, "--broker", broker_address, code=1)
                        credential = until(lambda: re.search(r"Pairing code: ([0-9A-Z-]+)", joining.log.read_text()))[1]
                    run("authority", "approve", credential, "--broker", broker_address)
                output = joining.finish(timeout=15)
                assert ("Pairing code:" in output) == (mode == "code")
                assert status(name)["defaults"]["join_policy"] == join_mode
        private_invite = root / "private-only.invite"
        run("authority", "invite", private_invite, "--name", "private-only")
        directories["private-only"] = root / "private-only"
        run("private-only", "plotting", "add-pool", "--invitation", private_invite, "--join-policy", "invite")
        assert status("private-only")["defaults"]["join_policy"] == "invite"
        run("authority", "configure", "--broker-policy", "open")
        print("PASS open defaults and all broker/join policy combinations on a running broker", flush=True)
        until(lambda: "accepting plotting work." in worker.log.read_text(encoding="utf-8"))
        primary_worker = until(lambda: observe_worker(run, "owner", worker_address))
        worker_node = primary_worker["node_id"]
        assert primary_worker["broker_limit"] == 32
        common = run("owner", "status", "--worker", worker_address).stdout
        detailed = run("owner", "status", "--worker", worker_address, "-v").stdout
        quiet = run("owner", "status", "--worker", worker_address, "-q").stdout
        assert "Worker " + worker_address in common and "host bytes" not in common
        assert "host bytes" in detailed and "Brokers:" in detailed
        assert "Worker " + worker_address in quiet and "Machine:" not in quiet
        assert "Sent since worker start: 0 members, 0 payload bytes" in common and "Sent since" not in quiet
        assert "in flight" in detailed and "in flight" not in common
        assert "belongs to another machine" in run("owner", "pause", "--worker", worker_address, code=1).stderr
        paused = json.loads(run("worker", "pause", "--worker", worker_address, "--json").stdout)
        assert paused["changed"] == 1 and paused["workers"][0]["admission"] == "paused"
        assert "progress" not in paused["workers"][0]
        if sys.platform == "linux":
            # A known worker acknowledges controls after it saves the new intent.
            control = directories["worker"] / "worker-control"
            paused_intent = control.read_bytes()
            with (directories["worker"] / "membership.lock").open("rb") as lock:
                # The local listener is also visible via the broker. Its save
                # can take longer than an individual discovery route's budget.
                fcntl.flock(lock, fcntl.LOCK_EX)
                release = threading.Timer(3.75, fcntl.flock, (lock, fcntl.LOCK_UN))
                release.start()
                try:
                    result = json.loads(run("worker", "resume", "--timeout-ms", 5000, "--json").stdout)
                finally:
                    release.join()
                assert result["brokers"] and result["changed"] == 1 and not result["errors"], result
                check_lending_admission(result["workers"][0])
                active_intent = control.read_bytes()
                assert active_intent != paused_intent

                fcntl.flock(lock, fcntl.LOCK_EX)
                try:
                    result = json.loads(run("worker", "pause", "--worker", worker_address,
                                            "--timeout-ms", 500, "--json", code=1).stdout)
                    error, = result["errors"]
                    assert not result["changed"] and error["endpoint"] == worker_address, result
                    assert "timed out" in error["message"] and "Check compute status" in error["message"], result
                    # The suggested check must work while the save is still
                    # blocked. New work is held until the intent is committed.
                    pending = status("worker", "--worker", worker_address)["workers"][0]
                    assert pending["admission"] == "paused" and pending["hold_reason"] == "operator-control", pending
                    retry = json.loads(run("worker", "resume", "--worker", worker_address, "--json", code=1).stdout)
                    busy, = retry["errors"]
                    assert not retry["changed"] and "change is in progress" in busy["message"], retry
                    assert control.read_bytes() == active_intent
                finally:
                    fcntl.flock(lock, fcntl.LOCK_UN)
            def saved_pause():
                if control.read_bytes() != paused_intent:
                    return False
                live = observe_worker(run, "worker", worker_address)
                return live and live["admission"] == "paused" and live.get("hold_reason") == "operator-control"
            assert until(saved_pause)

        output = root / "plots"
        plot = pool.Process([binary, "plot", "-k", 18, "--group-members", 3, "-f", pool.FARMER,
                             "--pool-ph", pool.POOL, "-S", pool.SEED, "-o", output,
                             "--devices", "cpu", "--compute-directory", directories["owner"],
                             "--compute-local", "off", "--max-host-ram", "512M", "--workers", 2,
                             "--window-bytes", "64K", "--checkpoint-bytes", "64K", "--quiet", "--config", os.devnull],
                            root / "owner-plot.log")
        services.append(plot)
        def queued_jobs():
            value = status("owner", "--broker", broker_address)
            return value if any(b["summary"]["queued"] for b in value["brokers"]) else None

        queued = until(queued_jobs)
        jobs = queued["brokers"][0]["jobs"]
        assert any(job["state"] == "queued" and job["waiting"] == "worker_paused" and job["kind"] == "generate-cpu" for job in jobs), jobs
        encoded = json.dumps(queued)
        assert pool.SEED not in encoded and "lease_token" not in encoded and "owner_nonce" not in encoded
        run("worker", "resume", "--worker", worker_address)
        plot.finish(timeout=180)
        paths = list(output.glob("*.gplot"))
        assert len(paths) == 1, paths
        proof = pool.run([binary, "verify", paths[0], "--full", "--trials", 100, "--config", os.devnull])
        match = re.search(r"(\d+) full proofs validated", (proof.stdout + proof.stderr).lower())
        assert match and int(match[1]), proof
        drained = json.loads(run("worker", "drain", "--worker", worker_address, "--json").stdout)
        assert drained["workers"][0]["admission"] == "drained"
        run("worker", "resume", "--worker", worker_address)
        print("PASS authenticated live jobs/resources, own-worker controls, queued resume and full proofs", flush=True)

        for name in ("second", "relay", "fresh", "fill-owner", "visitor"):
            directories[name] = root / name
        run("second", "create", "--no-start", "--name", "second")
        second_port, second_worker = pool.port(), pool.port()
        second_address = f"127.0.0.1:{second_port}"
        run("second", "configure", "--broker", second_address, "--interface", "lo", "--discovery", "on")
        relay_invite = root / "relay.invite"
        run("second", "invite", relay_invite, "--name", "relay")
        run("relay", "plotting", "add-pool", "--invitation", relay_invite, "--interface", "lo")
        second_broker = start("relay", "broker", "--listen", second_address, port=second_port)
        run("relay", "plotting", "add-pool", "--broker", second_address)
        second_pool = status("second", "--broker", second_address)["pool_id"]
        def advertised():
            result = run("visitor", "discover", "--interface", "lo", "--timeout-ms", 1500, "--json")
            return next((p for p in json.loads(result.stdout)["pools"] if p["pool_id"] == second_pool), None)
        assert any(b["pairing"] and b["broker_policy"] == "open" for b in until(advertised)["brokers"]) and not directories["visitor"].exists()
        issuer_port = pool.port()
        signer = start("second", "broker", "--listen", f"127.0.0.1:{issuer_port}", port=issuer_port)
        if os.name != "nt":
            # An explicit scan can see a pool that the following join or
            # add-pool won't discover. Keep the saved route policy intact.
            directory = directories["direct-listing"] = root / "direct listing"
            run("direct-listing", "create", "--no-start", "--discovery", "off", "--join-policy", "invite")

            def direct_examples():
                listing = run("direct-listing", "discover", "--interface", "lo", "--timeout-ms", 1500).stdout
                return [shlex.split(line) for line in listing.splitlines()
                        if " compute " in line and " --broker " in line and "--broker HOST:PORT" not in line]

            private_join, private_add = until(direct_examples)
            assert private_join[1:4] == ["compute", "join", "FILE"], private_join
            assert private_add[1:6] == ["compute", "plotting", "add-pool", "--invitation", "FILE"], private_add
            run("direct-listing", "configure", "--join-policy", "open")
            join, add = until(direct_examples)
            route = join[join.index("--broker") + 1]
            assert route in (second_address, f"127.0.0.1:{issuer_port}"), join
            suffix = ["--broker", route, "--directory", str(directory), "--interface", "lo"]
            assert join == [str(binary), "compute", "join", "--pool", second_pool, *suffix], join
            assert add == [str(binary), "compute", "plotting", "add-pool", second_pool, *suffix], add
            pool.run([*add, "--config", os.devnull])
            selected = status("direct-listing")
            assert not selected["defaults"]["discovery"] and any(
                row["pool_id"] == second_pool and row["plotting_source"] for row in selected["additional_pools"]), selected
            # Reuse the saved route while it exists. With the route cleared,
            # this enrollment still needs an address, but no invitation.
            assert not direct_examples()
            run("direct-listing", "configure", "--pool", second_pool, "--broker", "auto")
            join, add = until(direct_examples)
            assert join[1:5] == ["compute", "join", "--pool", second_pool], join
            assert add[1:5] == ["compute", "plotting", "add-pool", second_pool], add
            assert join[5:] == add[5:] and join[6] in (second_address, f"127.0.0.1:{issuer_port}"), join
        directories["relayed-open"] = root / "relayed-open"
        run("relayed-open", "plotting", "add-pool", "--broker", second_address)
        assert status("relayed-open")["pool_id"] == second_pool
        directories["discovered-open"] = root / "discovered-open"
        port = pool.port()
        discovered = start("discovered-open", "join", "--interface", "lo", "--offer-backend", "cpu", "--offer-ram", "512M",
                           "--offer-cpus", 1, "--listen", f"127.0.0.1:{port}", port=port)
        assert status("discovered-open")["pool_id"] == second_pool and "Pairing code:" not in discovered.log.read_text()
        if sys.platform == "linux":
            # Interrupt the browser before a control request can reach the saved listener.
            for action in ("discover", "status", "pause", "drain"):
                scan = launch("discovered-open", action, "--verbose", "--timeout-ms", 60000)
                until(lambda: "Waiting for LAN announcements" in scan.log.read_text())
                scan.process.send_signal(signal.SIGINT)
                assert "discovery cancelled" in scan.finish(code=1, timeout=5)
            live = f"127.0.0.1:{port}"
            check_lending_admission(observe_worker(run, "discovered-open", live))
            # Stop on a second route after an acknowledged pause, or on
            # the first route before a resume. Keep the JSON result accurate.
            with socket.socket() as stalled:
                stalled.bind(("127.0.0.1", 0))
                stalled.listen()
                stalled.settimeout(10)
                slow = f"127.0.0.1:{stalled.getsockname()[1]}"
                for action, first, last, changed in (("pause", live, slow, 1), ("resume", slow, live, 0)):
                    args = command("discovered-open", action, "--worker", first, "--worker", last, "--json")
                    request = pool.Process(args, root / f"cancel-{action}.log", separate_stdout=True)
                    services.append(request)
                    with stalled.accept()[0]:
                        request.process.send_signal(signal.SIGINT)
                    result = json.loads(request.finish(code=0 if changed else 1, timeout=5))
                    assert result["changed"] == changed and len(result["workers"]) == changed, result
                    assert observe_worker(run, "discovered-open", live)["hold_reason"] == "operator-control"
            run("discovered-open", "resume", "--worker", live)
        discovered.stop()
        # A secondary plotting subscription and the machine lending to it
        # have independent discovery settings. Neither needs a direct route.
        name = "secondary-status"
        directories[name] = root / name
        run(name, "create", "--no-start", "--discovery", "off", "--interface", "lo")
        local_id = status(name)["pool_id"]
        invitation = root / "secondary-status.invite"
        run("second", "invite", invitation, "--name", name)
        run(name, "plotting", "add-pool", "--invitation", invitation, "--discovery", "off")

        def secondary_brokers(*selection):
            report = status(name, *selection)
            assert report["discovery"] == "LAN discovery active", report
            return {broker["pool_id"] for broker in report["brokers"]}

        for discovery in ("on", "off"):
            port = pool.port()
            address = f"127.0.0.1:{port}"
            lender = start(name, "join", "--pool", second_pool, "--interface", "lo", "--discovery", discovery,
                           "--listen", address, "--offer-backend", "cpu", "--offer-cpus", 1, "--offer-ram", "512M", port=port)
            if discovery == "on":
                until(lambda: observe_worker(run, name, address, ready="healthy_brokers"))
            assert until(secondary_brokers) == {second_pool}
            assert until(lambda: secondary_brokers("--pool", second_pool)) == {second_pool}
            assert not status(name, "--pool", local_id)["brokers"]
            run(name, "plotting", "remove-pool", second_pool)
            if discovery == "on":
                assert until(secondary_brokers) == {second_pool}
            else:
                # Removing the plotting source leaves the worker's opt-out in force.
                for selection in ((), ("--pool", second_pool)):
                    report = status(name, *selection)
                    assert not report["brokers"] and report["discovery"] == "discovery disabled", report
            run(name, "leave")
            lender.finish()
            assert not status(name)["brokers"]
            if discovery == "on":
                run(name, "plotting", "add-pool", second_pool, "--discovery", "on", "--interface", "lo")
        print("PASS secondary worker discovery, independent plotting settings and excluded pools", flush=True)
        # This machine has finished an ordinary fill but has never chosen a pool for lending.
        directories["former-plotter"] = root / "unpartitioned-account"
        former = status("former-plotter")
        assert former["plotting_scope"] == "ordinary-fill" and not former["worker_pool_id"], former
        run("former-plotter", "leave")
        run("former-plotter", "worker")  # An old service unit can still dispatch after lending was disabled.
        assert not status("former-plotter")["worker_pool_id"], "inactive lifecycle commands selected a lending pool"
        refused = run("former-plotter", "join", "--interface", "lo", "--join-policy", "invite", code=1)
        assert "private invitation" in refused.stderr and not status("former-plotter")["worker_pool_id"], refused
        # Discover the sole live pool, then explicitly choose the offline primary. Its next
        # plain join must preserve that choice even though the other pool is still advertising.
        for expected_pool, selection in ((second_pool, []), (former["pool_id"], ["--pool", former["pool_id"]]),
                                         (former["pool_id"], [])):
            port = pool.port()
            address = f"127.0.0.1:{port}"
            lender = start("former-plotter", "join", *selection, "--interface", "lo", "--listen", address,
                           "--offer-backend", "cpu", "--offer-cpus", 1, "--offer-ram", "512M", port=port)
            remote = expected_pool == second_pool
            observed = until(lambda: observe_worker(run, "former-plotter", address, ready="healthy_brokers" if remote else None))
            assert observed["pool_id"] == expected_pool and bool(observed["healthy_brokers"]) == remote, observed
            run("former-plotter", "leave")
            lender.finish()
        print("PASS first lending after a fill, private invitation policy and saved offline worker choice", flush=True)
        run("second", "configure", "--broker-policy", "code")
        directories["relayed-code"] = root / "relayed-code"
        guarded = launch("relayed-code", "plotting", "add-pool", "--name", "guarded", "--broker", second_address)
        code = pairing(guarded, "second", second_address, "guarded", "plotter")
        run("second", "approve", code, "--broker", second_address)
        guarded.finish(timeout=15)
        run("second", "configure", "--broker-policy", "invite")
        directories["relayed-invite"] = root / "relayed-invite"
        assert "invitation" in run("relayed-invite", "plotting", "add-pool", "--broker", second_address, code=1).stderr
        assert not directories["relayed-invite"].exists()
        run("second", "configure", "--broker-policy", "open")
        run("relay", "configure", "--broker-policy", "code")
        if sys.platform == "linux":
            with worker_observer(command("visitor", "join", "--tui", "--interface", "lo", "--pool", second_pool)) as (view, picker):
                screen(view, b"Varies by broker", b"Request to join", b"approval or a pairing code", whole_frame=True)
                os.write(view, b"q")
                assert picker.wait(timeout=5) == 1 and not directories["visitor"].exists()
        signer.stop()
        extra_port = pool.port()
        announcement = start("authority", "broker", "--discovery", "on", "--interface", "lo",
                             "--listen", f"localhost:{extra_port}", port=extra_port)
        choices = run("visitor", "plotting", "add-pool", "--interface", "lo", code=1)
        assert "--pool ID" in choices.stderr and second_pool[:12] in choices.stderr and not directories["visitor"].exists(), choices
        first_pool = status("authority", "--broker", broker_address)["pool_id"]
        def listed():
            result = run("visitor", "discover", "--interface", "lo", "--json", "--timeout-ms", 1500)
            listing = json.loads(result.stdout)
            assert not listing["broker_routes_partial"], listing
            rows = {p["pool_id"]: p for p in listing["pools"]}
            return rows if first_pool in rows and second_pool in rows else None
        rows = until(listed)
        assert all(rows[i]["advertised"] and rows[i]["selectable"] and not rows[i]["enrolled"] for i in (first_pool, second_pool))
        assert "interactive terminal" in run("visitor", "join", "--tui", "--interface", "lo", code=1).stderr
        assert not directories["visitor"].exists()
        if sys.platform == "linux":
            for action in ("discover", "cancel", "invitation", "private-plotter", "worker", "departure"):
                directories["picker"] = root / ("picker-" + action)
                port = pool.port()
                args = {"discover": ["discover"], "departure": ["discover"], "cancel": ["join", "--background"],
                        "invitation": ["join", "--join-policy", "invite"],
                        "private-plotter": ["plotting", "add-pool", "--join-policy", "invite"],
                        "worker": ["join", "--offer-backend", "cpu", "--offer-cpus", 1, "--offer-ram", "512M", "--listen", f"127.0.0.1:{port}"]}[action]
                master, terminal = open_terminal()
                picker = subprocess.Popen(command("picker", *args, "--tui", "--interface", "lo"), stdin=terminal,
                                          stderr=terminal, stdout=subprocess.PIPE, env={**os.environ, "TERM": "xterm"}, preexec_fn=foreground)
                try:
                    title = b"Find a compute pool" if action in ("discover", "departure") else (
                        b"Add a pool for plotting" if action == "private-plotter" else
                        b"Lend in the background" if action == "cancel" else b"Lend this machine")
                    page = screen(master, title, b"Access", b"LAN announcement", b"i ID/address", b"q Cancel",
                                  first_pool[:12].encode(), second_pool[:12].encode(), whole_frame=True)
                    assert first_pool.encode() not in page and second_pool.encode() not in page, page
                    if action in ("discover", "departure"):
                        assert b"Enter Print pool ID" in page, page
                    elif action == "cancel":
                        assert b"now and at login" in page, page
                    elif action in ("invitation", "private-plotter"):
                        assert b"Invitation only" in page and b"Enter How to join" in page, page
                        os.write(master, b"\r")
                        use = "plotting add-pool --invitation FILE" if action == "private-plotter" else "join FILE --tui"
                        check_pool_command(master, "picker", use, " --interface 'lo' --join-policy invite")
                        os.write(master, b"q")
                        assert picker.wait(timeout=5) == 1 and not directories["picker"].exists()
                        continue
                    os.write(master, b"i")
                    page = screen(master, b"Full pool ID", b"Announced broker", whole_frame=True,
                                  any_marker=(first_pool.encode(), second_pool.encode()))
                    if action == "cancel":
                        os.write(master, b"\x1b")
                        assert picker.wait(timeout=5) == 1 and not directories["picker"].exists()
                        continue
                    target = second_pool if action == "discover" else first_pool
                    order = sorted((first_pool, second_pool), key=lambda pool_id: page.index(pool_id[:12].encode()))
                    selected, = [pool_id for pool_id in order if pool_id.encode() in page]
                    other = next(pool_id for pool_id in order if pool_id != target)
                    # Even an initially selected target must be reachable by an actual arrow-key move.
                    for choice in ([other, target] if selected == target else [target]):
                        os.write(master, b"\x1b[A" if choice == order[0] else b"\x1b[B")
                        screen(master, choice.encode(), whole_frame=True)
                    if action == "departure":
                        announcement.stop()
                        screen(master, b"The selected pool disappeared", whole_frame=True)
                        # Enter on the missing pool must leave the picker open for a new selection.
                        os.write(master, b"\r")
                        os.write(master, b"\x1b[B")
                        target = second_pool
                        screen(master, target.encode(), whole_frame=True)
                    os.write(master, b"\r")
                    if action in ("discover", "departure"):
                        assert picker.communicate(timeout=5) == (target.encode() + b"\n", None)
                        assert picker.returncode == 0 and not directories["picker"].exists()
                    else:
                        def selected_worker():
                            assert picker.poll() is None, picker.returncode
                            if not (directories["picker"] / "profile").exists():
                                return None
                            return observe_worker(run, "picker", f"127.0.0.1:{port}", ready="healthy_brokers")
                        assert until(selected_worker)["pool_id"] == target
                finally:
                    if picker.poll() is None:
                        picker.terminate()
                        picker.wait(timeout=10)
                    picker.stdout.close()
                    os.close(master)
                    os.close(terminal)
        denied = launch("visitor", "plotting", "add-pool", "--name", "visitor", "--interface", "lo", "--pool", second_pool[:12])
        code = pairing(denied, "second", second_address, "visitor", "plotter")
        denied.stop()
        announcement.stop()
        denied = launch("visitor", "plotting", "add-pool", "--name", "visitor", "--broker", second_address)
        assert pairing(denied, "second", second_address, "visitor", "plotter") == code
        run("relay", "approve", code, "--broker", second_address, code=1)
        pending = json.loads(run("second", "approve", "--broker", second_address, "--json").stdout)
        assert pending["pool_id"] == json.loads(run("second", "members", "--json").stdout)["pool_id"]
        item, = pending["pending"]
        run("second", "approve", item["request"], "--broker", second_address, code=1)
        run("second", "deny", item["request"], "--broker", second_address)
        assert "declined" in denied.finish(code=1) and not directories["visitor"].exists()
        worker_options = ("join", "--offer-backend", "cpu", "--offer-ram", "512M", "--offer-cpus", 1,
                          "--listen", f"127.0.0.1:{second_worker}", "--name", "fresh", "--interface", "lo")
        second_process = launch("fresh", *worker_options)
        code = pairing(second_process, "second", second_address, "fresh", "worker")
        assert not directories["fresh"].exists()
        run("second", "approve", code.lower().replace("-", ""))
        pool.wait_listener(second_process, second_worker)
        worker_endpoint = f"127.0.0.1:{second_worker}"
        fresh_identity = status("fresh", "--worker", worker_endpoint)["workers"][0]["identity"]

        def secondary_offer(admission=None):
            broker, = status("second", "--broker", second_address)["brokers"]
            return next((w for w in broker["workers"] if w["identity"] == fresh_identity and
                         (admission is None or w["admission"] == admission)), None)

        def leave_secondary(process):
            run("fresh", "leave")
            process.finish()
            until(lambda: secondary_offer() is None)

        leave_secondary(second_process)
        second_process = start("fresh", *worker_options, port=second_worker)
        assert "Pairing code:" not in second_process.log.read_text()
        until(secondary_offer)
        fitted = status("fresh", "--worker", worker_endpoint)["workers"][0]
        assert 0 < fitted["broker_limit"] < 128, fitted
        first_invite = root / "first-fill.invite"
        run("authority", "invite", first_invite, "--name", "fill-owner")
        rejected = run("fill-owner", "plotting", "add-pool", "--invitation", first_invite, "--broker", second_address,
                       "--discovery", "off", code=1)
        enrolled = status("fill-owner")
        assert "cannot authenticate broker" in rejected.stderr and "Using pool" not in rejected.stdout
        assert enrolled["pool_id"] == first_pool and not enrolled["plotting_source"] and enrolled["defaults"]["broker"] == "auto", enrolled
        run("fill-owner", "plotting", "add-pool", "--invitation", first_invite, "--broker", broker_address)
        run("fill-owner", "configure", "--discovery", "off")
        primary = status("fill-owner")
        run("worker", "pause", "--worker", worker_address)
        destination = root / "two-pool-fill"
        destination.mkdir()
        def fill_command(destination, owner, members=2, remote_only=True, selection=("--devices", "cpu")):
            return [binary, "fill", "--directory-only", destination, "-k", "18", "--group-members", str(members), "--max-groups", "1",
                    "--max-total-members", str(members), "--capacity-bytes", "32M", "--leave-free", "0",
                    "-f", pool.FARMER, "--pool-ph", pool.POOL, "-S", pool.SEED, *selection,
                    *(["--compute-directory", directories[owner]] if owner else []),
                    *(["--compute-local", "off", "-M", "512M"] if remote_only else []),
                    "--window-bytes", "64K", "--checkpoint-bytes", "64K", "--json", "--config", os.devnull]

        def worker_dashboard():
            owner, lender = "operations-owner", "operations-worker"
            worker_home = root / lender
            directories[owner], directories[lender] = root / owner, worker_home / "xchplot2" / "compute"
            directories[lender].parent.mkdir(parents=True)
            broker_port, worker_port = pool.port(), pool.port()
            address, endpoint = f"127.0.0.1:{broker_port}", f"127.0.0.1:{worker_port}"
            run(owner, "create", "--no-start", "--discovery", "off", "--interface", "lo")
            run(owner, "configure", "--broker", address)
            def broker_service():
                return start(owner, "broker", "--listen", address, "--discovery", "off", "--interface", "lo", port=broker_port)
            server = broker_service()
            invite = root / "operations-worker.invite"
            run(owner, "invite", invite, "--name", lender)
            pool_id = status(owner)["pool_id"]
            wrong_id = ("1" if pool_id[0] == "0" else "0") + pool_id[1:]
            assert "invitation belongs to a different pool" in run(lender, "join", invite, "--pool", wrong_id,
                "--broker", address, "--tui", code=1).stderr
            assert "--broker auto cannot be combined" in run(lender, "join", "--tui", "--broker", "auto",
                "--broker", address, code=1).stderr
            assert not directories[lender].exists()
            for mode in ("invitation", "picker", "direct", "no-keyboard", "quiet"):
                routes = [] if mode == "picker" else ["--broker", address]
                if mode == "invitation": routes.insert(0, invite)
                if mode == "quiet": routes.append("--quiet")
                listener = ["--worker-port", 0] if mode == "direct" else ["--listen", endpoint]
                master, terminal = open_terminal()
                initial = termios.tcgetattr(terminal)
                with (root / ("worker-operations-" + mode + ".log")).open("w+b") as output:
                    display = [] if mode == "direct" else ["--tui"]
                    worker = subprocess.Popen(command(lender, "join", *routes, *display, "--pool", pool_id, *listener,
                        "--offer-cpus", 1, "--offer-ram", "512M", "--offer-backend", "cpu", "--discovery", "off"),
                        stdin=subprocess.DEVNULL if mode == "no-keyboard" else terminal, stderr=terminal,
                        stdout=output if mode == "direct" else terminal,
                        env={**os.environ, "TERM": "xterm", "NO_COLOR": "1", "XDG_CONFIG_HOME": str(worker_home)},
                        preexec_fn=None if mode == "no-keyboard" else foreground)
                    try:
                        if mode == "direct":
                            notice = screen(master, f"kill -USR1 {worker.pid}".encode())
                            assert b"\x1b[?1049h" not in notice and termios.tcgetattr(terminal) == initial
                            os.kill(worker.pid, signal.SIGUSR1)
                        if mode in ("no-keyboard", "quiet"):
                            assert until(lambda: observe_worker(run, lender, endpoint, ready="healthy_brokers"))["pool_id"] == pool_id
                            if mode == "quiet":
                                assert not select.select([master], [], [], 0)[0], "quiet worker wrote terminal output"
                            else:
                                assert b"\x1b" not in screen(master, b"Registered with 1 broker")
                        else:
                            if mode == "picker":
                                screen(master, b"Lend this machine", b"Enter Start lending",
                                       pool_id[:12].encode(), whole_frame=True)
                                os.write(master, b"i")
                                screen(master, b"Full pool ID", pool_id.encode(), whole_frame=True)
                                os.write(master, b"\r")
                            screen(master, b"Registered", b"1 broker", b"In flight", b"Worker resources", b"CPU offer", whole_frame=True)
                            target = root / ("worker-operations-" + mode)
                            target.mkdir()
                            result = pool.run([*fill_command(target, owner), "--compute-output", "packed", "--workers", 1])
                            report, = [item for row in result.stdout.splitlines() if row.startswith("{") and "pool_wire_output_bytes" in (item := json.loads(row))]
                            assert report["pool_packed_members"] == 2 and report["pool_wire_output_bytes"] > 0, report
                            payload = report["pool_wire_output_bytes"]
                            display_size = f"{payload / (1 << 20):.2f} MiB".encode()
                            frame = screen(master, b"2 members", display_size, b"Sent ", whole_frame=True)
                            assert re.search(rb"Sent [12] members?", frame), frame
                            assert b"0 chunks" not in frame and b"0 codec chunks" not in frame and str(payload).encode() not in frame, frame
                            os.write(master, b"2")
                            activity = screen(master, b"Worker activity", b"Accepted ", b"Session payload",
                                              display_size, whole_frame=True)
                            assert str(payload).encode() not in activity, activity
                            if mode == "direct":
                                live = until(lambda: next(iter(status(owner, "--broker", address)["workers"]), None))
                                worker_address = live["endpoint"]
                                progress = live["progress"]
                                assert progress["accepted_members"] == progress["sent_cpu_members"] == 2, progress
                                assert progress["sent_gpu_members"] == progress["active_members"] == progress["sent_chunks"] == 0, progress
                                assert progress["incomplete_members"] == progress["incomplete_chunks"] == progress["failed_tasks"] == 0, progress
                                assert progress["payload_bytes"] == payload, progress
                                plain = run(owner, "status", "--worker", worker_address).stdout
                                assert f"Sent since worker start: 2 members, {payload} payload bytes" in plain, plain
                                output.seek(0)
                                lines = output.read()
                                assert b"Registered with 1 broker" in lines and b"\x1b" not in lines, lines
                                assert sum(map(int, re.findall(rb"Sent results for (\d+) members?", lines))) == 2, lines
                                os.write(master, b"1")
                                screen(master, b"In flight", whole_frame=True)
                                server.stop()
                                screen(master, b"Reconnecting", b"0 brokers", whole_frame=True)
                                server = broker_service()
                                screen(master, b"Registered", b"1 broker", whole_frame=True)
                                os.write(master, b"q")
                                notice = screen(master, b"\x1b[?1049l", b"compute status --tui", str(directories[lender]).encode()).decode()
                                printed = next(line.strip() for line in notice.splitlines() if "compute status --tui" in line)
                                reopen = shlex.split(printed)
                                assert Path(reopen[0]).samefile(binary) and reopen[1:4] == ["compute", "status", "--tui"], notice
                                assert "--worker" not in reopen
                                assert Path(reopen[reopen.index("--directory") + 1]).samefile(directories[lender])
                                assert worker.poll() is None and termios.tcgetattr(terminal) == initial
                                assert "Press Enter here to reopen" in notice and f"kill -USR1 {worker.pid}" in notice, notice
                                os.write(master, b"ordinary input\n\n")
                                screen(master, b"\x1b[?1049h", b"Worker resources")
                                os.write(master, b"2")
                                screen(master, b"Worker activity", whole_frame=True)
                                os.write(master, b"q")
                                screen(master, b"compute status --tui")
                                os.kill(worker.pid, signal.SIGUSR1)
                                screen(master, b"\x1b[?1049h", b"Worker activity")
                                os.write(master, b"q")
                                screen(master, b"compute status --tui")
                                assert termios.tcgetattr(terminal) == initial
                                with worker_observer(command(owner, "status", "--broker", address, "--tui")) as (view, observer):
                                    screen(view, b"Pool broker", b"Validated deliveries", b"Generation members", whole_frame=True)
                                    os.write(view, b"q")
                                    assert observer.wait(timeout=5) == 0 and not observer.stdout.read()
                                receipt = directories[lender] / "worker-endpoint"
                                saved_listener = receipt.read_bytes()
                                try:
                                    receipt.write_text("interrupted listener record\n")
                                    with worker_observer(reopen, observer_env) as (view, observer):
                                        screen(view, b"Registered", b"2 members", b"Worker endpoint", whole_frame=True)
                                        os.write(view, b"q")
                                        assert observer.wait(timeout=5) == 0
                                finally:
                                    receipt.write_bytes(saved_listener)
                                with socket.socket() as slow:
                                    slow.bind(("127.0.0.1", 0))
                                    slow.listen()
                                    stale = f"127.0.0.1:{slow.getsockname()[1]}"
                                    with worker_observer(command(owner, "status", "--worker", stale, "--timeout-ms", 60000, "--tui")) as (view, observer):
                                        screen(view, b"Authenticating worker")
                                        os.write(view, b"q")
                                        assert observer.wait(timeout=3) == 0 and not observer.stdout.read()
                                for arguments, close in ((command(owner, "status", "--worker", worker_address, "--tui"), b"q"),
                                                         (reopen, b"\x03")):
                                    if close == b"\x03": server.stop()
                                    with worker_observer(arguments) as (view, observer):
                                        if close == b"\x03":
                                            screen(view, b"Reconnecting", b"0 brokers", b"2 members", whole_frame=True)
                                            server = broker_service()
                                        screen(view, b"Registered", b"In flight", b"2 members", display_size, b"q Close", whole_frame=True)
                                        os.write(view, b"2")
                                        activity = screen(view, b"Worker activity", b"Worker accepted", display_size, whole_frame=True)
                                        assert not re.search(rb"Sent [12] members?", activity), activity
                                        if close == b"\x03":
                                            os.write(view, b"1")
                                            run(lender, "pause", "--worker", worker_address)
                                            screen(view, b"Paused", b"by operator", whole_frame=True)
                                            run(lender, "resume", "--worker", worker_address)
                                            os.write(master, b"\x03")
                                            assert worker.wait(timeout=15) == 0
                                            lost = screen(view, b"Worker unavailable", b"Retrying ", whole_frame=True)
                                            assert b"In flight" not in lost and display_size not in lost, lost
                                            replacement = launch(lender, "join", "--broker", address, "--worker-port", 0,
                                                                 "--offer-cpus", 1, "--offer-ram", "512M", "--offer-backend", "cpu")
                                            try:
                                                screen(view, b"Registered", b"0 members", whole_frame=True)
                                                os.write(view, b"2")
                                                screen(view, b"Worker restarted", b"0 members", whole_frame=True)
                                                os.write(view, close)
                                                assert observer.wait(timeout=5) == 0 and replacement.process.poll() is None
                                            finally:
                                                replacement.stop()
                                        else:
                                            os.write(view, close)
                                            assert observer.wait(timeout=5) == 0 and worker.poll() is None
                                            same = until(lambda: observe_worker(run, lender, worker_address, ready="healthy_brokers"))
                                            assert same["instance"] == live["instance"], same
                                        assert not observer.stdout.read()
                        if worker.poll() is None:
                            if mode == "no-keyboard": worker.terminate()
                            else: os.write(master, b"\x03")
                        assert worker.wait(timeout=15) == 0 and termios.tcgetattr(terminal) == initial
                        if mode in ("invitation", "picker"):
                            final = screen(master, b"Worker stopped. Sent ", b"result payload bytes.")
                            assert final.index(b"\x1b[?1049l") < final.index(b"Worker stopped.")
                        assert status(lender)["worker_lifetime"] == "stopped"
                    finally:
                        if worker.poll() is None:
                            worker.terminate()
                            worker.wait(timeout=15)
                        os.close(master)
                        os.close(terminal)
            server.stop()
            print("PASS foreground worker Operations, authenticated delivery, reconnect, detach and Ctrl-C", flush=True)

        def broker_dashboard():
            owner, lender = "dashboard-broker", "dashboard-lender"
            directories[owner], directories[lender] = root / owner, root / lender
            broker_port, worker_port = pool.port(), pool.port()
            address, endpoint = f"127.0.0.1:{broker_port}", f"127.0.0.1:{worker_port}"
            run(owner, "create", "--no-start", "--discovery", "off", "--interface", "lo")
            run(owner, "configure", "--broker", address)
            def serve():
                return start(owner, "broker", "--listen", address, "--discovery", "off", "--interface", "lo", port=broker_port)
            server = serve()
            with worker_observer(command(owner, "status", "--tui", "--broker", address)) as (view, observer):
                empty = screen(view, b"No workers registered", b"Add a worker", b"private invitation", whole_frame=True)
                assert b"xchplot2 compute join --tui" not in empty, empty
                os.write(view, b"2")
                screen(view, b"Registered workers", b"private invitation", whole_frame=True)
                os.write(view, b"a")
                screen(view, f"xchplot2 compute join FILE --broker HOST:{broker_port}".encode(), b"Replace HOST with", whole_frame=True)
                os.write(view, b"q")
                assert observer.wait(timeout=4) == 0
            invite = root / "broker-screen.invite"
            run(owner, "invite", invite, "--name", lender)
            worker = start(lender, "join", invite, "--broker", address, "--listen", endpoint, "--offer-cpus", 1,
                           "--offer-ram", "512M", "--offer-backend", "cpu", "--discovery", "off", port=worker_port)
            until(lambda: observe_worker(run, lender, endpoint, ready="healthy_brokers"))
            run(lender, "configure", "--broker", address, "--discovery", "off")
            assert "cannot be combined" in run(owner, "status", "--broker", "auto", "--broker", address, code=1).stderr
            assert "saved enrollment" in run(owner, "status", "--broker", "auto", "--ca", "unused", code=1).stderr
            directories["empty-broker-selection"] = root / "empty-broker-selection"
            run("empty-broker-selection", "create", "--no-start", "--discovery", "off")
            missing = json.loads(run("empty-broker-selection", "status", "--broker", "auto", "--json", code=1).stdout)
            assert not missing["brokers"] and "No saved or advertised broker" in missing["errors"][0]["message"], missing
            run(lender, "pause", "--worker", endpoint)
            with worker_observer(command(lender, "status", "--tui", "--worker", endpoint)) as (view, observer):
                screen(view, b"Paused", b"New work on hold", b"xchplot2 compute resume", whole_frame=True)
                os.write(view, b"q")
                assert observer.wait(timeout=5) == 0
            target = root / "broker-screen-fill"
            target.mkdir()
            plotting = subprocess.Popen(fill_command(target, owner), stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            try:
                until(lambda: status(owner, "--broker", address)["brokers"][0]["summary"]["queued"])
                pool_id = status(owner, "--broker", address)["pool_id"]
                initial = status(owner, "--broker", "auto", "--pool", pool_id[:12], "--limit", 1)["brokers"][0]
                assert initial["owners"] and initial["capacity"]["held_workers"] == 1 and initial["capacity"]["open_slots"] == 0, initial
                assert initial["workers"][0]["generation_compatible"] and initial["workers"][0]["codec_compatible"]
                assert initial["validated_deliveries"]["generation_members"] == 0 and "s/member" not in json.dumps(initial)
                dead = f"127.0.0.1:{pool.port()}"
                with worker_observer(command(owner, "status", "--tui", "--broker", address, "--broker", dead, "--broker", address)) as (view, observer):
                    frame = screen(view, b"Broker 1/2", b"Work queued", b"1 held", b"Validated deliveries",
                                   b"Work on hold", b"Open 2 Workers", whole_frame=True)
                    assert re.search(rb"Generation members +0", frame), frame
                    os.write(view, b"a")
                    setup = screen(view, b"On the lending machine", b"xchplot2 compute join", whole_frame=True)
                    assert b"Change enrollment policy" not in setup and address.encode() not in setup.split(b"xchplot2 compute join", 1)[1].splitlines()[0], setup
                    os.write(view, b"a")
                    os.write(view, b"2")
                    screen(view, b"paused", endpoint.encode(), whole_frame=True)
                    os.write(view, b"3")
                    screen(view, b"queued", b"worker is paused", b"compute status", whole_frame=True)
                    os.write(view, b"]")
                    lost = screen(view, b"Broker 2/2", b"Broker unavailable", whole_frame=True)
                    assert b"Validated deliveries" not in lost and b"Worker admission" not in lost, lost
                    os.write(view, b"[1")
                    screen(view, b"Broker 1/2", b"1 held", b"Work queued", whole_frame=True)
                    run(lender, "resume", "--worker", endpoint)
                    stdout, stderr = plotting.communicate(timeout=120)
                    assert plotting.returncode == 0, (stdout, stderr)
                    frame = screen(view, b"s/member", b"1 ready", whole_frame=True)
                    assert re.search(rb"Generation members +2", frame) and re.search(rb"Codec chunks +0", frame), frame
                    reading = status(owner, "--broker", address)["brokers"][0]
                    totals = reading["validated_deliveries"]
                    assert totals["since"] == "broker-start" and totals["generation_members"] == 2 and totals["payload_bytes"] > 0, totals
                    plain = run(owner, "status", "--broker", address, "--tui").stdout
                    assert "2 generation members" in plain and "Worker capacity" in plain and "s/member" not in plain, plain
                    assert "Validated since" not in run(owner, "status", "--broker", address, "--tui", "--quiet").stdout
                    run(lender, "pause", "--worker", endpoint)
                    screen(view, b"No workers accepting work", b"1 held", whole_frame=True)
                    run(lender, "resume", "--worker", endpoint)
                    server.stop()
                    lost = screen(view, b"Broker unavailable", b"Retrying", whole_frame=True)
                    assert b"s/member" not in lost and b"Generation members" not in lost, lost
                    server = serve()
                    ready = screen(view, b"Validated deliveries", b"1 ready", whole_frame=True)
                    assert re.search(rb"Generation members +0", ready) and b"s/member" not in ready, ready
                    screen(view, b"0 members in ", b"1 ready", whole_frame=True)
                    os.write(view, b"\x03")
                    assert observer.wait(timeout=4) == 0 and not observer.stdout.read()
                for route in (command(owner, "status", "--tui"), command(lender, "status", "--broker", "auto", "--tui")):
                    with worker_observer(route) as (view, observer):
                        screen(view, b"Pool broker", b"Validated deliveries", whole_frame=True)
                        os.write(view, b"q")
                        assert observer.wait(timeout=4) == 0
                one = run(owner, "status", "--tui", "--broker", address, "--json")
                assert "\x1b" not in one.stdout + one.stderr and len(json.loads(one.stdout)["brokers"]) == 1
            finally:
                if plotting.poll() is None: plotting.kill()
                plotting.communicate(timeout=15)
                worker.stop()
                server.stop()
            print("PASS broker observer admission, queue, validated generation pace, switching, restart and one-shot output", flush=True)

        if sys.platform == "linux":
            worker_dashboard()
            broker_dashboard()
        invalid = root / "invalid-owner-transport"
        invalid.mkdir()
        for preview in (["--plan-only"], []):
            for option, value, reason in (("--compute-socket-timeout-ms", 3600001, "timeout"),
                                          ("--compute-frame-bytes", (16 << 20) + 1, "frame")):
                refused = pool.run([*fill_command(invalid, "fill-owner"), *preview, option, value], code=2)
                assert reason in refused.stderr and not list(invalid.iterdir()), refused
        # Observe the actual generation request from a storage owner with no usable local GPU.
        for label, selection, kind in (("all", ("--devices", "all"), "generate"), ("gpu", ("--devices", "gpu"), "generate-gpu"),
                                       ("cpu-node", ("--devices", "cpu0"), "generate-cpu"), ("default", (), "generate")):
            name = "selector-" + label
            folder = root / name
            folder.mkdir()
            owner = pool.Process([*fill_command(folder, "fill-owner", 1, remote_only=False, selection=selection),
                                  "--compute-broker", broker_address, "--compute-owner-id", name, "--offer-ram", "16M",
                                  "--construction", "staged", "--compute-output", "packed", "--compute-frame-bytes", "4K",
                                  "--compute-timeout-ms", 10000, "-M", "512M", "-j", 1],
                                 root / (name + ".log"), extra_env={"ACPP_VISIBILITY_MASK": "omp", "CUDA_VISIBLE_DEVICES": ""})
            services.append(owner)
            def generation_request():
                assert owner.process.poll() is None, owner.log.read_text()
                return next((job for broker in status("owner", "--broker", broker_address)["brokers"]
                             for job in broker["jobs"] if job["owner_id"] == name and job["state"] == "queued"), None)
            request = until(generation_request)
            assert request["kind"] == kind, request
            if label == "gpu":
                report = json.loads(pool.run([binary, "status", folder, "--live", "--json", "--config", os.devnull]).stdout)["compute"]
                assert report["scope"] == "active-job" and report["generation_backend"] == "gpu", report
                assert report["brokers_observed"] == 1 and not report["compatible_accepting_generation_workers"], report
            owner.stop()
        fill = pool.Process([*fill_command(destination, "fill-owner"), "--quiet"], root / "two-pool-fill.log")
        services.append(fill)

        def primary_queue():
            assert fill.process.poll() is None, fill.log.read_text(encoding="utf-8", errors="replace")
            # A cancelled selector can still be leaving the queue. Wait for
            # this fill's own ephemeral owner on its saved route.
            return next((job for broker in status("fill-owner")["brokers"] if broker["pool_id"] == first_pool
                         for job in broker["jobs"] if job["state"] == "queued" and
                         job["owner_id"].startswith(primary["node_id"] + "-")), None)

        try:
            request = until(primary_queue)
        except AssertionError:
            print("Two-pool fill published its plan:", (destination / ".xchplot2" / "grow-farm.plan").is_file(),
                  file=sys.stderr, flush=True)
            raise
        assert request["kind"] == "generate-cpu" and request["waiting"] == "worker_paused", request
        joining = launch("fill-owner", "plotting", "add-pool", "--name", "fill-owner", "--broker", second_address)
        code = pairing(joining, "second", second_address, "fill-owner", "plotter")
        run("second", "approve", code, "--broker", second_address)
        joining.finish()
        run("fill-owner", "plotting", "add-pool", "--broker", second_address)
        combined = status("fill-owner")
        assert combined["node_id"] == primary["node_id"] and [p["pool_id"] for p in combined["additional_pools"]] == [second_pool]
        assert {b["pool_id"] for b in combined["brokers"]} == {primary["pool_id"], second_pool}, combined
        assert {w["pool_id"] for w in combined["workers"]} == {primary["pool_id"], second_pool}, combined
        # Missing Chia is a separate error. The live compute check should
        # still cover the plotter's two selected pools and shared workers.
        health = pool.run([binary, "doctor", "--live", "--compute-directory", directories["fill-owner"],
                           "--chia-root", root / "no-chia-here", "--json", "--config", os.devnull], code=2)
        compute, = (check for check in json.loads(health.stdout)["checks"] if check["name"] == "Compute")
        assert "Brokers reached 2." in compute["detail"] and "Accepting generation" in compute["detail"], compute
        reports = [json.loads(line) for line in fill.finish(timeout=180).splitlines() if line.startswith("{")]
        report, = [r for r in reports if "pool_packed_members" in r]
        assert report["pool_packed_members"] + report["pool_contribution_members"] >= 2, report
        assert report["pool_local_fallbacks"] == report["pool_local_direct_tasks"] == 0, report
        assert status("worker", "--worker", worker_address)["workers"][0]["admission"] == "paused"
        path, = destination.glob("*.gplot")
        proof = pool.run([binary, "verify", path, "--full", "--trials", 100, "--config", os.devnull])
        assert re.search(r"[1-9]\d* full proofs validated", (proof.stdout + proof.stderr).lower()), proof
        assert combined["plotting_source"] and combined["additional_pools"][0]["plotting_source"]
        assert combined["plotting_scope"] == combined["additional_pools"][0]["plotting_scope"] == "all", combined
        pool_config = root / "pool-default.toml"
        pool_config.write_text(f'[compute.plotting.remove-pool]\npool="{second_pool}"\n')
        run("fill-owner", "plotting", "remove-pool", "--pool", first_pool, config=pool_config)
        detached = status("fill-owner")
        assert not detached["plotting_source"] and detached["additional_pools"][0]["plotting_source"], detached
        assert detached["plotting_scope"] == "none" and detached["additional_pools"][0]["plotting_scope"] == "all", detached
        assert detached["node_id"] == combined["node_id"] and detached["worker_pool_id"] == combined["worker_pool_id"]

        # Start with a paused secondary as the only selected source, then
        # reselect the owner's primary solely through its changed discovery settings.
        directories["discovery-owner"] = root / "discovery-owner"
        for authority, arguments in (("second", ()), ("authority", ("--broker", broker_address))):
            invitation = root / (authority + "-discovery-owner.invite")
            run(authority, "invite", invitation, "--name", "discovery-owner")
            run("discovery-owner", "plotting", "add-pool", "--invitation", invitation, "--discovery", "off", *arguments)
        run("discovery-owner", "plotting", "remove-pool", second_pool)
        discovery_target = root / "reselected-primary-fill"
        discovery_target.mkdir()
        discovery_fill = pool.Process([*fill_command(discovery_target, "discovery-owner", 1),
                                       "--compute-owner-id", "reselect-primary", "--compute-timeout-ms", "20000"],
                                      root / "reselected-primary-fill.log")
        services.append(discovery_fill)
        until(lambda: any(job["state"] == "queued" and job["owner_id"] == "reselect-primary"
                          for b in status("owner", "--broker", broker_address)["brokers"] for job in b["jobs"]))
        run("discovery-owner", "plotting", "add-pool", second_pool, "--discovery", "on", "--interface", "lo")
        reports = [json.loads(line) for line in discovery_fill.finish(timeout=180).splitlines() if line.startswith("{")]
        report, = [r for r in reports if "pool_packed_members" in r]
        assert report["pool_packed_members"] + report["pool_contribution_members"] == 1 and not report["pool_local_fallbacks"], report
        path, = discovery_target.glob("*.gplot")
        proof = pool.run([binary, "verify", path, "--full", "--trials", 100, "--config", os.devnull])
        assert re.search(r"[1-9]\d* full proofs validated", (proof.stdout + proof.stderr).lower()), proof
        print("PASS running fill discovers a reselected primary and verifies its remote output", flush=True)

        run("fill-owner", "plotting", "add-pool", first_pool[:12])
        assert status("fill-owner")["plotting_source"]
        run("worker", "resume", "--worker", worker_address)
        # Resume updates the worker first. Wait for each broker's offer before
        # starting a short job that expects both workers to contribute.
        def primary_accepting():
            broker, = status("authority", "--broker", broker_address)["brokers"]
            return any(w["identity"] == primary_worker["identity"] and w["admission"] == "accepting"
                       for w in broker["workers"])

        until(primary_accepting)
        until(lambda: secondary_offer("accepting"))
        target = root / "both-pools-active"
        target.mkdir()
        both = pool.Process([*fill_command(target, "fill-owner", 8, selection=("--devices", "all")), "--construction", "staged",
                             "--compute-output", "packed", "--compute-inflight", 2, "--workers", 2, "--phase-timing", "on"],
                            root / "both-pools-active.log")
        services.append(both)
        deliveries = both.finish()
        workers_used = set(re.findall(r"\[grow-pool-task\] worker=(\S+)\s", deliveries))
        expected_workers = {primary_worker["identity"], fitted["identity"]}
        assert primary_worker["capacity"]["slots"] == fitted["capacity"]["slots"] == 1
        assert workers_used == expected_workers, (workers_used, expected_workers, deliveries)
        report, = [r for line in deliveries.splitlines() if line.startswith("{") and "pool_packed_members" in (r := json.loads(line))]
        assert report["pool_packed_members"] == 8 and report["pool_peak_active_generation"] >= 2, report
        until(lambda: "Sent results for " in worker.log.read_text())
        assert "result payload bytes" not in worker.log.read_text()
        path, = target.glob("*.gplot")
        proof = pool.run([binary, "verify", path, "--full", "--trials", 100, "--config", os.devnull])
        assert re.search(r"[1-9]\d* full proofs validated", (proof.stdout + proof.stderr).lower()), proof
        print("PASS overlapping generation from two independently authenticated pools in one fill", flush=True)
        run("worker", "pause", "--worker", worker_address)
        target = root / "local-owner"
        target.mkdir()
        direct = pool.run(fill_command(target, "authority", remote_only=False))
        report, = [r for line in direct.stdout.splitlines() if line.startswith("{") and "pool_packed_members" in (r := json.loads(line))]
        assert report["pool_local_direct_tasks"] > 0 and not report["pool_wire_output_bytes"], report
        registry = status("authority")["workers"]
        assert all(w["node_id"] != original_node for w in registry), registry
        path, = target.glob("*.gplot")
        proof = pool.run([binary, "verify", path, "--full", "--trials", 100, "--config", os.devnull])
        assert re.search(r"[1-9]\d* full proofs validated", (proof.stdout + proof.stderr).lower()), proof
        print("PASS automatic in-process generation on the broker host, zero worker payload traffic and full proofs", flush=True)
        directories["unenrolled"] = root / "unenrolled"
        local_only = root / "fresh-local"
        local_only.mkdir()
        limits = fill_command(local_only, "unenrolled", 1, remote_only=False, selection=("--backend", "cpu"))
        for command_name in ("plan", "fill"):
            preview = limits.copy()
            preview[1] = command_name
            assert json.loads(pool.run([*preview, "--plan-only", "-M", "512M"]).stdout)["feasible"]
        for label, extra in (("off", ["--compute", "off", "-M", "512M"]), ("low", ["-M", "160M"])):
            folder = local_only / label
            folder.mkdir()
            result = pool.run([*fill_command(folder, "unenrolled", remote_only=False, selection=("--backend", "cpu")),
                               "--workers", 1, "--verbose", *extra])
            assert "Automatic broker on port" not in result.stderr and list(folder.glob("*.gplot")), result
        assert not directories["unenrolled"].exists()

        # Use the ordinary account location. The owner's small offer leaves real CPU
        # generation queued until a different machine enrolls in this job's pool.
        account = root / "fresh-fill-account"
        directories["fresh-fill"] = account / "xchplot2" / "compute"
        directories["late-lender"] = root / "late-lender"
        destination = root / "fresh-fill"
        destination.mkdir()
        job = pool.Process([*fill_command(destination, None, remote_only=False, selection=("--backend", "cpu")),
                            "--offer-ram", "16M", "--max-host-ram", "512M", "--workers", 1,
                            "--compute-frame-bytes", "4K", "--compute-timeout-ms", 45000, "--verbose", "--progress"],
                           root / "fresh-fill.log", extra_env={"XDG_CONFIG_HOME": str(account)})
        services.append(job)

        def job_broker():
            log = job.log.read_text()
            assert job.process.poll() is None, log
            return re.search(r"Automatic broker on port (\d+)", log)

        port = int(until(job_broker)[1])
        address = f"127.0.0.1:{port}"
        def first_queued():
            assert job.process.poll() is None, job.log.read_text()
            snapshot = status("fresh-fill", "--broker", address)
            if any(task["state"] == "queued" for broker in snapshot["brokers"] for task in broker["jobs"]):
                return snapshot

        first = until(first_queued)
        until(lambda: "No registered workers. Run xchplot2 compute join" in job.log.read_text())
        assert first["plotting_source"] and first["plotting_scope"] == "ordinary-fill" and first["worker_lifetime"] == "stopped", first
        rows = json.loads(run("fresh-fill", "discover", "--interface", "lo", "--timeout-ms", 100, "--json").stdout)["pools"]
        row, = [item for item in rows if item["pool_id"] == first["pool_id"]]
        assert row["plotting_source"] and row["plotting_scope"] == "ordinary-fill" and not row["worker_default"], row
        fill_compute = json.loads(pool.run([binary, "status", destination, "--live", "--json", "--config", os.devnull]).stdout)["compute"]
        assert fill_compute["scope"] == "active-job" and fill_compute["generation_backend"] == "cpu", fill_compute
        assert fill_compute["brokers_observed"] == 1 and fill_compute["registered_workers"] == 0, fill_compute
        assert fill_compute["diagnosis"]["status"] == "no-workers" and "compute join" in fill_compute["diagnosis"]["next_safe_action"], fill_compute
        broker, = first["brokers"]
        assert broker["authenticated"] and broker["pool_id"] == first["pool_id"], broker
        if os.name != "nt":
            for name in ("credentials.pem", "authority.key"):
                assert (directories["fresh-fill"] / name).stat().st_mode & 0o777 == 0o600
        lender_port = pool.port()
        lender = start("late-lender", "join", "--broker", address, "--listen", f"127.0.0.1:{lender_port}",
                       "--offer-backend", "cpu", "--offer-cpus", 1, "--offer-ram", "512M", "--max-brokers", 1,
                       "--discovery", "on", "--interface", "lo", "--verbose", port=lender_port)
        completed = job.finish()
        report, = [r for line in completed.splitlines() if line.startswith("{") and
                   "pool_wire_output_bytes" in (r := json.loads(line))]
        assert report["pool_wire_output_bytes"] and not report["pool_local_direct_tasks"], report
        with socket.socket() as probe:
            probe.settimeout(1)
            assert probe.connect_ex(("127.0.0.1", port)) != 0, "broker still listening after fill"
        until(lambda: "Waiting to reconnect." in lender.log.read_text())
        activity = lender.log.read_text()
        members = report["pool_packed_members"] + report["pool_contribution_members"]
        assert members == 2, report
        def check_worker_output(text, count, payload):
            accepted = sum(map(int, re.findall(r"Accepted work for (\d+) members?\b", text)))
            sent = sum(map(int, re.findall(r"Sent results for (\d+) members?\b", text)))
            assert sent == count and accepted >= sent, text
            if accepted > sent:
                assert re.search(r"\b[1-9]\d* accepted tasks? ended before the full result was sent\.", text), text
            assert sum(map(int, re.findall(r"Sent (\d+) result payload bytes", text))) == payload, text
            assert "\x1b" not in text
        check_worker_output(activity, members, report["pool_wire_output_bytes"])
        after_loss = activity.split("Waiting to reconnect.", 1)[1]
        assert "A broker started by fill closes when its job ends." in after_loss
        assert "Discovering available brokers for this pool" in after_loss
        reused = run("fresh-fill", "create", "--no-start")
        assert f"Pool {first['pool_id']} ({first['name']})." in reused.stdout
        next_port = pool.port()
        while next_port == port:
            next_port = pool.port()
        next_address = f"127.0.0.1:{next_port}"
        replacement = start("fresh-fill", "broker", "--listen", next_address, "--discovery", "on", "--interface", "lo", port=next_port)
        # The disconnected direct route can retain the only registration slot for 30 seconds.
        until(lambda: "Registered with 1 broker" in lender.log.read_text().split("Waiting to reconnect.", 1)[1], timeout=45)
        def check_incremental_output(report, allow_fresh):
            assert report["new_durable_members"] == 2 and report["pool_wire_output_bytes"], report
            assert not report["pool_local_direct_tasks"] and not report["pool_local_fallbacks"], report
            delivered = (report["pool_packed_members"], report["pool_contribution_members"], report["pool_fresh_groups"])
            assert delivered == (2, 0, 0) or (allow_fresh and delivered == (0, 2, 1)), report

        # Prefer one encoded group. A narrower worker grant can deliver the two members separately.
        offset = len(lender.log.read_text())
        encoded = root / "worker-encoded"
        encoded.mkdir()
        made = pool.run([*fill_command(encoded, "fresh-fill"), "--compute-broker", next_address,
                         "--workers", 1, "--batch-members", 2, "--construction", "incremental", "--compute-output", "encoded"])
        whole, = [r for line in made.stdout.splitlines() if line.startswith("{") and "pool_fresh_groups" in (r := json.loads(line))]
        check_incremental_output(whole, allow_fresh=True)
        replacement.stop()
        until(lambda: "Waiting to reconnect." in lender.log.read_text()[offset:])
        check_worker_output(lender.log.read_text()[offset:], 2, whole["pool_wire_output_bytes"])
        run("late-lender", "leave")
        lender.finish()
        reference, = (local_only / "off").glob("*.gplot")
        expected = pool.digest(reference)
        remote, = destination.glob("*.gplot")
        whole_plot, = encoded.glob("*.gplot")
        assert pool.digest(remote) == pool.digest(whole_plot) == expected
        proof = pool.run([binary, "verify", remote, "--full", "--trials", 100, "--config", os.devnull])
        assert re.search(r"[1-9]\d* full proofs validated", (proof.stdout + proof.stderr).lower()), proof

        def check_late_output():
            # Start the fill before its only worker so that the first capacity
            # observation cannot accidentally decide the requested output format.
            late_port = pool.port()
            late_address = f"127.0.0.1:{late_port}"
            late_broker = start("fresh-fill", "broker", "--listen", late_address, "--discovery", "off", port=late_port)
            invite = root / "late-output.invite"
            run("fresh-fill", "invite", invite, "--name", "late output worker")
            directories["output-lender"] = root / "output-lender"
            for form, width in (("packed", 2), ("encoded", 2), ("encoded", 1)):
                target = root / f"late-{form}-{width}"
                target.mkdir()
                arguments = [*fill_command(target, "fresh-fill"), "--compute-broker", late_address,
                             "--workers", 2, "--batch-members", 2, "--construction", "incremental",
                             "--compute-output", form, "--compute-timeout-ms", 45000]
                job = pool.Process(arguments, target.with_suffix(".log"))
                services.append(job)

                def queued_without_worker():
                    assert job.process.poll() is None, job.log.read_text()
                    broker, = status("fresh-fill", "--broker", late_address)["brokers"]
                    assert broker["authenticated"] and not broker["workers"], broker
                    return [task for task in broker["jobs"] if task["state"] == "queued" and task["waiting"] == "no_workers"]

                queued = until(queued_without_worker)
                if form == "encoded":
                    assert [task["work_units"] for task in queued] == [2], queued
                if sys.platform == "linux" and width == 2:
                    # Packed work waits in a producer, encoded work can wait
                    # on a writer. Both must stop before the broker deadline.
                    job.process.send_signal(signal.SIGINT)
                    job.finish(code=4, timeout=8)
                    until(lambda: all(task["state"] == "finished" for task in
                                      status("fresh-fill", "--broker", late_address)["brokers"][0]["jobs"]))
                    assert not list(target.glob("*.gplot"))
                    job = pool.Process([*arguments, "--resume"], target.with_suffix(".resumed.log"))
                    services.append(job)
                    until(queued_without_worker)
                offered_port = pool.port()
                offered = start("output-lender", "join", invite, "--broker", late_address, "--discovery", "off",
                                "--listen", f"127.0.0.1:{offered_port}", "--offer-cpus", 1, "--offer-ram", "512M",
                                "--offer-backend", "cpu", "--max-brokers", 1, "--max-batch-members", width, port=offered_port)
                report = json.loads(job.finish().splitlines()[-1])
                check_incremental_output(report, allow_fresh=form == "encoded" and width == 2)
                output, = target.glob("*.gplot")
                assert pool.digest(output) == expected
                proof = pool.run([binary, "verify", output, "--full", "--trials", 100, "--config", os.devnull])
                assert re.search(r"[1-9]\d* full proofs validated", (proof.stdout + proof.stderr).lower()), proof
                run("output-lender", "leave")
                offered.finish()
                until(lambda: not status("fresh-fill", "--broker", late_address)["brokers"][0]["workers"])
            late_broker.stop()
            print("PASS queued worker output preferences, narrow batch fallback and full CPU byte parity", flush=True)

        check_late_output()

        directories["first-local"] = root / "first-local"
        for owner, extra in (("first-local", []), ("fresh-fill", ["--offer-ram", "256M"])):
            target = root / (owner + "-local-output")
            target.mkdir()
            args = fill_command(target, owner, remote_only=False, selection=("--backend", "cpu"))
            result = pool.run([*args, "--max-host-ram", "512M", *extra])
            if extra:
                report, = [r for line in result.stdout.splitlines() if line.startswith("{") and "pool_offered_ram_bytes" in (r := json.loads(line))]
                assert 0 < report["pool_offered_ram_bytes"] <= 256 << 20 and report["pool_local_direct_tasks"] > 0, report
            plot, = target.glob("*.gplot")
            assert pool.digest(plot) == expected
        assert status("first-local")["plotting_source"]
        assert status("fresh-fill")["node_id"] == first["node_id"]
        print("PASS first fill, late worker, job broker shutdown and repeat local byte parity", flush=True)
        check_first_fill_plot_routes(binary, root, directories["first-local"], status("first-local")["pool_id"])
        directories["capped-fallback"] = root / "capped-fallback"
        run("capped-fallback", "create", "--no-start", "--discovery", "off", "--offer-cpus", "1", "--offer-ram", "16M")
        capped_port = pool.port()
        capped_address = f"127.0.0.1:{capped_port}"
        run("capped-fallback", "configure", "--broker", capped_address)
        capped_id = json.loads(run("capped-fallback", "discover", "--json").stdout)["pools"][0]["pool_id"]
        # Reusing a saved direct route also works when the broker is offline.
        run("capped-fallback", "plotting", "add-pool", "--pool", capped_id, "--broker", capped_address)
        run("capped-fallback", "plotting", "add-pool", "--broker", capped_address)
        for budget, selector in (("512M", ("--devices", "cpu0")), ("160M", ("--backend", "cpu"))):
            target = root / ("bounded-private-" + budget)
            target.mkdir()
            args = fill_command(target, "capped-fallback", 1, remote_only=False, selection=selector)
            rejected = pool.run([*args, "--workers", "4", "-M", budget, "--construction", "staged",
                                 "--compute-timeout-ms", 1000, "--compute-socket-timeout-ms", 250,
                                 "--compute-frame-bytes", "4K", "--compute-inflight", 1, "--verbose", "--no-json"], code=2)
            if budget == "512M":
                grants = re.findall(r"Local producers:.*?, (\d+) shared buffer bytes, (\d+) shared CPU threads", rejected.stderr)
                assert "continuing with local compute" in rejected.stderr and set(grants) == {(str(16 << 20), "1")}, rejected.stderr
            else:
                assert "local generation cannot fit a member within --offer-ram and --max-host-ram" in rejected.stderr, rejected.stderr
            assert not list(target.glob("*.gplot"))
        run("capped-fallback", "plotting", "remove-pool", capped_id)
        unselected = root / "no-source-ceiling"
        unselected.mkdir()
        rejected = pool.run([*fill_command(unselected, "capped-fallback", 1, remote_only=False, selection=("--backend", "cpu")),
                             "--workers", 4, "-M", "512M", "--compute-frame-bytes", "4K"], code=2)
        assert "local generation cannot fit a member within --offer-ram" in rejected.stderr, rejected.stderr
        run("capped-fallback", "plotting", "add-pool", capped_id)
        run("capped-fallback", "configure", "--offer-ram", "256M", "--max-brokers", 1)
        allowed = root / "bounded-private"
        allowed.mkdir()
        args = fill_command(allowed, "capped-fallback", 1, remote_only=False, selection=("--devices", "cpu0"))
        completed = pool.run([*args, "--workers", "4", "-M", "512M", "--compute-frame-bytes", "4K",
                              "--compute-socket-timeout-ms", 250, "--compute-timeout-ms", 3000, "--construction", "staged"])
        report, = [r for line in completed.stdout.splitlines() if line.startswith("{") and "pool_offered_ram_bytes" in (r := json.loads(line))]
        assert 0 < report["pool_offered_ram_bytes"] <= 256 << 20 and report["pool_local_direct_tasks"], report
        plot, = allowed.glob("*.gplot")
        proof = pool.run([binary, "verify", plot, "--full", "--trials", 100, "--config", os.devnull])
        assert re.search(r"[1-9]\d* full proofs validated", (proof.stdout + proof.stderr).lower()), proof
        capped_broker = start("capped-fallback", "broker", "--listen", capped_address, "--discovery", "off",
                              "--pairing", "off", port=capped_port)
        second_invite = root / "fallback-worker.invite"
        run("second", "invite", second_invite, "--name", "capped-fallback")
        before = (directories["capped-fallback"] / "profile").read_bytes()
        rejected = run("capped-fallback", "join", second_invite, "--broker", capped_address, code=1)
        assert "cannot authenticate broker" in rejected.stderr and (directories["capped-fallback"] / "profile").read_bytes() == before
        unselected = status("capped-fallback", "--pool", second_pool)
        assert not unselected["plotting_source"] and unselected["defaults"]["broker"] == "auto", unselected
        run("capped-fallback", "plotting", "add-pool", "--invitation", second_invite, "--broker", second_address)
        run("capped-fallback", "plotting", "remove-pool", second_pool)
        profile = directories["capped-fallback"] / "profile"
        before = profile.read_bytes()
        for operation in (("plotting", "add-pool"), ("join",)):
            for selector in (capped_id, capped_id[:12]):
                rejected = run("capped-fallback", *operation, "--pool", selector, "--broker", second_address, code=1)
                assert "cannot authenticate broker" in rejected.stderr and profile.read_bytes() == before, rejected.stderr
        second_profile = directories["capped-fallback"] / ("pool-" + second_pool) / "profile"
        second_before = second_profile.read_bytes()
        for selection in (("plotting", "add-pool", "--invitation", second_invite), ("join", second_invite, "--pool", second_pool)):
            rejected = run("capped-fallback", *selection, "--broker", capped_address, code=1)
            assert "cannot authenticate broker" in rejected.stderr and profile.read_bytes() == before, rejected.stderr
            assert second_profile.read_bytes() == second_before
        rejected = run("capped-fallback", "join", "--pool", capped_id, "--broker", capped_address,
                       "--broker", second_address, "--max-brokers", 2, code=1)
        assert "cannot authenticate broker" in rejected.stderr and profile.read_bytes() == before, rejected.stderr
        alternate = f"localhost:{capped_port}"
        run("capped-fallback", "plotting", "add-pool", "--pool", capped_id, "--broker", alternate)
        assert status("capped-fallback", "--pool", capped_id)["defaults"]["broker"] == alternate
        run("capped-fallback", "plotting", "add-pool", "--pool", capped_id, "--broker", capped_address)
        lender_port = pool.port()
        lender_address = f"127.0.0.1:{lender_port}"
        run("capped-fallback", "configure", "--pool", second_pool, "--broker", capped_address)
        for operation in (("plotting", "add-pool"), ("join",)):
            ambiguous = run("capped-fallback", *operation, "--broker", capped_address, code=1)
            assert "--pool ID" in ambiguous.stderr, ambiguous
        offline = f"127.0.0.1:{pool.port()}"
        run("capped-fallback", "configure", "--pool", second_pool, "--broker", offline, "--max-brokers", 3)
        run("capped-fallback", "plotting", "add-pool", "--broker", offline)
        run("capped-fallback", "plotting", "remove-pool", second_pool)
        lender = start("capped-fallback", "join", "--broker", offline, "--broker", second_address, "--broker", second_address,
                       "--listen", lender_address, "--advertise", lender_address, "--offer-cpus", 1,
                       "--offer-backend", "cpu", "--offer-ram", "256M", "--discovery", "off", port=lender_port)
        selected = until(lambda: next((worker for worker in status("capped-fallback", "--pool", second_pool)["workers"]
                                       if worker["endpoint"] == lender_address), None))
        assert selected["pool_id"] == second_pool, selected
        assert any(worker["instance"] == selected["instance"] for worker in status("capped-fallback")["workers"])
        assert all(worker["instance"] != selected["instance"] for worker in status("capped-fallback", "--pool", capped_id)["workers"])
        for action, state in (("pause", "paused"), ("drain", "drained"), ("resume", "accepting")):
            change = json.loads(run("capped-fallback", action, "--json", "--timeout-ms", 2000).stdout)
            assert change["changed"] == 1 and change["workers"][0]["instance"] == selected["instance"], change
            if action == "resume":
                check_lending_admission(change["workers"][0])
            else:
                assert (change["workers"][0]["admission"], change["workers"][0]["hold_reason"]) == (state, "operator-control"), change
        pinned = json.loads(run("capped-fallback", "pause", "--broker", offline, "--json", "--timeout-ms", 100, code=1).stdout)
        assert not pinned["changed"] and not pinned["workers"], pinned
        assert any("no reachable worker" in error["message"] for error in pinned["errors"]), pinned
        run("capped-fallback", "leave")
        lender.finish()
        assert any(entry["endpoint"] == second_address for entry in status("capped-fallback", "--pool", second_pool)["brokers"])
        run("capped-fallback", "configure", "--pool", second_pool, "--broker", second_address, "--max-brokers", 1)

        def lend_to_second():
            lender = start("capped-fallback", "join", "--pool", second_pool, "--broker", f"localhost:{second_port}",
                           "--listen", lender_address, "--advertise", lender_address, "--offer-cpus", 1,
                           "--offer-backend", "cpu", "--offer-ram", "256M", "--max-frame-bytes", "4K",
                           "--max-task-bytes", "16M", "--discovery", "off", port=lender_port)
            until(lambda: observe_worker(run, "capped-fallback", lender_address, ready="healthy_brokers"))
            return lender

        def start_fill(folder, owner, members, remote_only, selection, *extra):
            folder = root / folder
            folder.mkdir()
            process = pool.Process([*fill_command(folder, owner, members, remote_only, selection),
                                    "--construction", "staged", "--compute-output", "packed", "--compute-frame-bytes", "4K",
                                    "--batch-members", 1, "-j", 1, "--phase-timing", "on", *extra], folder.with_suffix(".log"))
            services.append(process)
            return process

        def check_primary_removal():
            owner, lender = "withdraw-owner", "withdraw-lender"
            directories[owner], directories[lender] = root / owner, root / lender
            run(owner, "create", "--no-start", "--discovery", "off", "--interface", "lo")
            invite = root / "withdraw.invite"
            run(owner, "invite", invite, "--name", lender)
            pool_id = status(owner)["pool_id"]
            # Only the lender gets an explicit route. The fill hosts its own automatic broker.
            job = start_fill("withdraw-fill", owner, 1, True, ("--devices", "cpu"), "--verbose", "--compute-timeout-ms", 45000)
            port = until(lambda: re.search(r"Automatic broker on port (\d+)", job.log.read_text()))[1]
            address = f"127.0.0.1:{port}"
            worker = launch(lender, "join", invite, "--broker", address, "--discovery", "off", "--listen", f"127.0.0.1:{pool.port()}",
                            "--offer-backend", "cpu", "--offer-cpus", 1, "--offer-ram", "512M",
                            env={"XCHPLOT2_GROW_FAILPOINT": "worker-generation-paused"})
            pool.wait_stopped(worker)
            # The first packed frame has arrived. Check the lease on the original broker
            # while status also waits for its bounded probe of the stopped worker.
            run(owner, "plotting", "remove-pool", pool_id)
            snapshot = status(owner, "--broker", address)
            task, = snapshot["brokers"][0]["jobs"]
            assert not snapshot["plotting_source"] and task["state"] == "running", snapshot
            worker.process.send_signal(signal.SIGCONT)
            worker.suspended = False
            output = job.finish(timeout=30)
            delivery = f"[grow-pool-task] worker={task['worker_identity']} instance={task['worker_instance']} "
            member = re.search(re.escape(delivery) + r"[^\n]* local_direct=0 [^\n]* member_ids=([0-9a-f]{64})$", output, re.M)
            path, = (root / "withdraw-fill").glob("*.gplot")
            assert member and group_contains_member(path, {member[1]}), output
            run(lender, "leave")
            worker.finish()
            print("PASS withdrawing the automatic primary pool preserves an accepted worker delivery", flush=True)

        if sys.platform == "linux":
            check_primary_removal()

        # A worker from this machine serves real work for the other pool throughout
        # the first pool's timeout and the owner's transition to private generation.
        run("fresh", "pause", "--worker", f"127.0.0.1:{second_worker}")
        lender = lend_to_second()
        direct = start_fill("fallback-while-lending", "capped-fallback", 1, False, ("--devices", "cpu0"),
                            "-M", "512M", "--compute-timeout-ms", 2000, "--verbose")
        until(lambda: "Waiting for this machine's current compute reservation" in direct.log.read_text())
        assert "continuing with local compute" in direct.log.read_text()
        borrowed = start_fill("other-pool-borrower", "second", 1, True, ("--devices", "cpu"), "--compute-broker", second_address)
        borrowed_output = borrowed.finish()
        assert "local_direct=0" in borrowed_output and not list((root / "fallback-while-lending").glob("*.gplot"))
        assert direct.process.poll() is None and "Local producers:" not in direct.log.read_text()
        run("capped-fallback", "leave")
        lender.finish()
        output = direct.finish()
        assert "local_device=cpu0" in output, output
        run("fresh", "resume", "--worker", f"127.0.0.1:{second_worker}")
        run("capped-fallback", "plotting", "remove-pool", capped_id)
        run("capped-fallback", "configure", "--offer-cpus", 1, "--offer-ram", "1G")
        native = start_fill("no-source-handoff", "capped-fallback", 8, False, ("--backend", "cpu"), "-k", 20,
                            "-M", "194M", "-j", 4, "--capacity-bytes", "128M", "--verbose")
        until(lambda: "phase=append " in native.log.read_text())
        lender = lend_to_second()
        until(lambda: "Waiting for this machine's current compute reservation" in native.log.read_text())
        assert native.process.poll() is None
        run("capped-fallback", "leave")
        lender.finish()
        assert "Local producers:" not in native.finish()
        path, = (root / "no-source-handoff").glob("*.gplot")
        proof = pool.run([binary, "verify", path, "--full", "--trials", 100, "--config", os.devnull])
        assert re.search(r"[1-9]\d* full proofs validated", (proof.stdout + proof.stderr).lower()), proof
        run("capped-fallback", "plotting", "add-pool", capped_id)
        run("capped-fallback", "configure", "--offer-cpus", 1, "--offer-ram", "256M")

        # The listener's 256 MiB can produce k20 and k22, but not k24.
        # It lends to another owner, drains, then advertises again.
        embedded_port = pool.port()
        embedded_address = f"127.0.0.1:{embedded_port}"
        embedded = start_fill("embedded-handoff", "capped-fallback", 1, False, ("--backend", "cpu"), "-k", 24,
                              "--capacity-bytes", "128M", "-M", "1G", "-j", 2, "--compute-broker", capped_address,
                              "--compute-listen", embedded_address, "--compute-advertise", embedded_address,
                              "--offer-ram", "256M", "--offer-cpus", 1, "--offer-backend", "cpu", "--verbose")
        def embedded_worker(previous=None):
            assert embedded.process.poll() is None, embedded.log.read_text()
            return next((w for w in status("capped-fallback", "--broker", capped_address)["workers"]
                         if w["instance"] != previous), None)
        peer = until(embedded_worker)
        for active in (False, True):
            if active:
                borrowed = start_fill("embedded-borrower", "capped-fallback", 1, True, ("--devices", "cpu"),
                                      "-k", 20, "--compute-broker", capped_address)
                delivery = f"[grow-pool-task] worker={peer['identity']} instance={peer['instance']} "
                remote_task = re.compile(re.escape(delivery) + r"[^\n]* local_direct=0 ")

                def accepted_or_delivered():
                    # A short task can finish between worker status requests.
                    assert embedded.process.poll() is None, embedded.log.read_text()
                    code = borrowed.process.poll()
                    log = borrowed.log.read_text(encoding="utf-8", errors="replace")
                    if code in (None, 0) and remote_task.search(log):
                        return True
                    assert code is None, (borrowed.log, code, log[-6000:])
                    worker = observe_worker(run, "capped-fallback", embedded_address, "--pool", capped_id, ready="accepted_tasks")
                    return worker and worker["instance"] == peer["instance"]

                until(accepted_or_delivered)
            lender = lend_to_second()
            assert not embedded_worker()
            if active:
                output = borrowed.finish()
                assert remote_task.search(output), output
            run("capped-fallback", "leave")
            lender.finish()
            peer = until(lambda: embedded_worker(peer["instance"]))
        embedded.stop()
        assert "local_direct=1" not in embedded.log.read_text()
        capped_broker.stop()
        print("PASS bounded local fallback, inter-pool lending, embedded drain and local worker recovery", flush=True)
        blocked = root / "disabled-compute"
        blocked.mkdir()
        rejected = pool.run([*fill_command(blocked, "unenrolled", remote_only=False, selection=("--backend", "cpu")),
                             "--compute", "off", "--compute-local", "off"], code=2)
        assert "no member producer" in rejected.stderr and not list(blocked.iterdir())
        for selector in (("--devices", "cpu0"), ("--devices", "gpu0"), ("--device", "0")):
            rejected = pool.run([*fill_command(blocked, "fill-owner", selection=selector), "--plan-only"], code=2)
            assert "conflicts with selected local devices" in rejected.stderr
        run("fill-owner", "configure", "--offer-backend", "cpu")
        pooled = fill_command(blocked, "fill-owner", remote_only=False, selection=("--backend", "gpu"))
        pool.run([*pooled, "--offer-backend", "auto", "--plan-only", "-M", "512M"])
        rejected = pool.run([*pooled, "--offer-backend", "gpu", "--plan-only", "-M", "512M"], code=2)
        assert "conflicts with the configured worker backend" in rejected.stderr and not list(blocked.iterdir())
        run("fill-owner", "configure", "--offer-backend", combined["defaults"]["backend"])
        preview = root / "no-sources"
        preview.mkdir()
        def dry(profile, command="fill"):
            args = fill_command(preview, profile, remote_only=False, selection=("--backend", "cpu"))
            args[1] = command
            return pool.run([*args, "--plan-only", "--max-host-ram", "160M"])
        dry("unenrolled")
        dry("open-worker")
        for command_name in ("fill", "plan"):
            limited_preview = json.loads(dry("fill-owner", command_name).stdout)
            assert limited_preview["feasible"] and not limited_preview["completion_forecast"]["pool_capacity_unconfirmed"]
        assert not list(preview.iterdir())
        saved = root / "low-memory.plan"
        plan = fill_command(preview, "fill-owner", remote_only=False, selection=("--backend", "cpu"))
        plan[1] = "plan"
        limited = ["--backend", "cpu", "--workers", "1", "-M", "160M"]
        pool.run([*plan, *limited, "--save-plan", saved])
        pool.run([binary, "fill", "--from-plan", saved, "-f", pool.FARMER, "--pool-ph", pool.POOL, "-S", pool.SEED,
                  "--compute-directory", directories["fill-owner"], "--window-bytes", "64K", "--checkpoint-bytes", "64K",
                  "--config", os.devnull, *limited])
        native = root / "low-memory-direct"
        native.mkdir()
        pool.run([*fill_command(native, "fill-owner", remote_only=False, selection=("--backend", "cpu")), *limited])
        path, = preview.glob("*.gplot")
        expected, = native.glob("*.gplot")
        assert pool.digest(path) == pool.digest(expected)
        target = root / "first-pool-during-fill"
        target.mkdir()
        run("fill-owner", "plotting", "remove-pool", first_pool)
        run("fill-owner", "plotting", "remove-pool", second_pool)
        if sys.platform == "linux":
            for reply in (b"\x03", b"\n", b" 2 \n"):
                with worker_observer(command("fill-owner", "plotting", "add-pool", "--discovery", "off")) as (master, picker):
                    listing = screen(master, b"Pool number")
                    second_row = re.search(rb"(?m)^  2\. .*?  ([0-9a-f]{12})  ", listing)
                    assert second_row, listing
                    for typo in (b"99\n", b"2x\n"):
                        os.write(master, typo)
                        screen(master, b"Enter a number from 1 to 2", b"Pool number")
                    os.write(master, reply)
                    selected = reply.strip() == b"2"
                    assert picker.wait(timeout=5) == (0 if selected else 1)
                    saved = status("fill-owner")
                    enabled = [p["pool_id"] for p in [saved, *saved["additional_pools"]] if p["plotting_source"]]
                    if selected:
                        assert len(enabled) == 1 and enabled[0].startswith(second_row[1].decode()), saved
                        run("fill-owner", "plotting", "remove-pool", enabled[0])
                    else:
                        assert not enabled and {b["pool_id"] for b in saved["brokers"]} == {saved["worker_pool_id"]}, saved
        continuing = root / "unusable-first-pool"
        continuing.mkdir()
        local_fill = pool.Process([*fill_command(continuing, "fill-owner", 8, remote_only=False, selection=("--backend", "cpu")),
                                   "-k", "20", "--workers", "1", "--max-host-ram", "200M", "--capacity-bytes", "128M",
                                   "--construction", "staged", "--batch-members", "1", "--phase-timing", "on",
                                   "--compute-inflight", "0", "--verbose", "--no-json"], root / "unusable-first-pool.log")
        services.append(local_fill)
        until(lambda: "phase=append " in local_fill.log.read_text())
        run("fill-owner", "plotting", "add-pool", first_pool)
        output = local_fill.finish(timeout=180)
        assert "invalid network compute concurrency" in output and "recovering the saved job at a construction boundary" not in output
        path, = continuing.glob("*.gplot")
        proof = pool.run([binary, "verify", path, "--full", "--trials", 100, "--config", os.devnull])
        assert re.search(r"[1-9]\d* full proofs validated", (proof.stdout + proof.stderr).lower()), proof
        run("fill-owner", "plotting", "remove-pool", first_pool)
        # The secondary broker first has an accepting worker whose RAM cannot hold k20.
        leave_secondary(second_process)
        second_process = start("fresh", *worker_options, "--offer-ram", "64M", "--discovery", "off", "--broker", second_address, port=second_worker)
        undersized = until(lambda: secondary_offer("accepting"))
        assert 0 < undersized["capacity"]["host_bytes"] <= 64 << 20, undersized
        # Only the named secondary broker can supply this job's first remote member.
        run("fill-owner", "configure", "--pool", second_pool, "--broker", f"localhost:{second_port}")
        # Leave small groups available until a real replacement contribution is published.
        first = pool.Process([*fill_command(target, "fill-owner", remote_only=False, selection=("--backend", "cpu")),
                              "-k", "20", "--workers", "1", "--max-host-ram", "1G", "--max-groups", 24,
                              "--max-total-members", 48, "--capacity-bytes", "512M",
                              "--construction", "staged", "--batch-members", "1", "--compute-inflight", 1,
                              "--compute-timeout-ms", 3000, "--phase-timing", "on", "--no-json"],
                             root / "first-pool.log")
        services.append(first)
        until(lambda: "phase=append " in first.log.read_text())
        run("fill-owner", "configure", "--offer-ram", "32M")
        run("fill-owner", "plotting", "add-pool", second_pool)
        completed = first.log.read_text().count("phase=append ")
        until(lambda: first.log.read_text().count("phase=append ") >= completed + 2)
        assert "recovering the saved job at a construction boundary" not in first.log.read_text()
        leave_secondary(second_process)
        second_process = start("fresh", *worker_options, "--discovery", "off", "--broker", second_address,
                               "--quiet", port=second_worker)
        def replacement_offer():
            worker = secondary_offer("accepting")
            if worker and worker["instance"] != undersized["instance"] and worker["capacity"]["host_bytes"] > 64 << 20:
                return worker
        replacement = until(replacement_offer)
        delivery = f"[grow-pool-task] worker={fitted['identity']} instance={replacement['instance']} "
        member_ids = re.compile(re.escape(delivery) + r"[^\n]* member_ids=([0-9a-f]{64}(?:,[0-9a-f]{64})*)\b")

        def published_remote_group():
            log = first.log.read_text(encoding="utf-8", errors="replace")
            delivered = {member for batch in member_ids.findall(log) for member in batch.split(",")}
            if delivered:
                # fill prints each public path on its own line after publication.
                for line in log.splitlines():
                    path = Path(line)
                    if path.parent != target:
                        continue
                    if group_contains_member(path, delivered):
                        return path
            assert first.process.poll() is None, log[-6000:]

        def control_replacement(action):
            change = json.loads(run("fresh", action, "--worker", worker_endpoint, "--json").stdout)
            worker, = change["workers"]
            assert change["changed"] == 1 and worker["identity"] == fresh_identity, change
            assert worker["instance"] == replacement["instance"], change
            if action == "resume":
                check_lending_admission(worker)
                offered = until(lambda: secondary_offer("accepting"))
                assert offered["instance"] == worker["instance"], offered
            else:
                assert (worker["admission"], worker["hold_reason"]) == ("paused", "operator-control"), worker

        path = until(published_remote_group, timeout=60)
        control_replacement("pause")
        output = first.finish(code=2)
        assert "using newly selected compute pools" in output and "continuing with local compute" in output, output[-4000:]
        assert "local generation cannot fit a member within --offer-ram" in output, output[-4000:]
        proof = pool.run([binary, "verify", path, "--full", "--trials", 100, "--config", os.devnull])
        assert re.search(r"[1-9]\d* full proofs validated", (proof.stdout + proof.stderr).lower()), proof
        control_replacement("resume")
        run("fill-owner", "configure", "--pool", second_pool, "--broker", second_address)
        run("fill-owner", "configure", "--offer-ram", combined["defaults"]["host_bytes"])
        # An authenticated admission hold returns unstarted work to the native owner before its task deadline.
        run("fill-owner", "plotting", "remove-pool", second_pool)
        recovered = root / "returning-worker"
        recovered.mkdir()
        resumed = pool.Process([*fill_command(recovered, "fill-owner", remote_only=False, selection=("--backend", "cpu")),
                                "-k", 20, "--workers", 1, "-M", "244M", "--max-groups", 24, "--max-total-members", 48,
                                "--capacity-bytes", "512M", "--construction", "staged", "--batch-members", 1,
                                "--compute-output", "packed", "--compute-timeout-ms", 90000, "--phase-timing", "on", "--no-json"],
                               root / "returning-worker.log")
        services.append(resumed)

        def progress_after(start, *markers):
            log = resumed.log.read_text(encoding="utf-8", errors="replace")
            for marker in markers:
                at = log.find(marker, start)
                if at < 0:
                    assert resumed.process.poll() is None, log[-6000:]
                    return
                start = at + len(marker)
            return start

        local = until(lambda: progress_after(0, "phase=append "))
        run("fill-owner", "plotting", "add-pool", second_pool)
        # A temporary CPU hold can cause a fallback before the first delivery.
        # Only count a fallback after this worker has contributed to this fill.
        delivered = until(lambda: progress_after(local, "using newly selected compute pools", delivery), timeout=60)
        control_replacement("pause")
        fallback = until(lambda: progress_after(delivered, "continuing with local compute", "phase=append "), timeout=45)
        control_replacement("resume")
        until(lambda: progress_after(fallback, delivery), timeout=45)
        pool.run([binary, "drain", recovered, "--config", os.devnull, "--quiet"])
        resumed.finish()
        print("PASS live pool attachment, worker return after local fallback, zero-source budget and full proofs", flush=True)
        # The selected pool is already present at startup. Its receiver cannot fit,
        # but native construction can, with this enrolled owner's original seed scope.
        limited = ["-k", "20", "--workers", "1", "--max-host-ram", "194M", "--capacity-bytes", "128M",
                   "--construction", "staged", "--batch-members", "1"]
        cold, native, strict = (root / name for name in ("cold-selected", "cold-native", "cold-remote-only"))
        for folder in (cold, native, strict):
            folder.mkdir()
        reference = fill_command(native, "unenrolled", 8, remote_only=False, selection=("--backend", "cpu"))
        reference[reference.index("-S") + 1] = hashlib.sha256(
            b"xchplot2-pool-storage-owner-v1" + bytes.fromhex(pool.SEED) + combined["node_id"].encode()).hexdigest()
        pool.run([*reference, *limited, "--compute", "off"])
        pool.run([*fill_command(cold, "fill-owner", 8, remote_only=False, selection=("--backend", "cpu")), *limited])
        path, = cold.glob("*.gplot")
        expected, = native.glob("*.gplot")
        assert pool.digest(path) == pool.digest(expected)
        proof = pool.run([binary, "verify", path, "--full", "--trials", 100, "--config", os.devnull])
        assert re.search(r"[1-9]\d* full proofs validated", (proof.stdout + proof.stderr).lower()), proof
        rejected = pool.run([*fill_command(strict, "fill-owner", 8), *limited], code=2)
        assert "--max-host-ram" in rejected.stderr and not list(strict.glob("*.gplot"))
        print("PASS low-RAM enrolled fill, native seed parity, full proofs and remote-only refusal", flush=True)
        # At k22 the compact receiver needs about 210 MiB and local CPU
        # generation needs about 235 MiB. Keep the cap between them.
        limited = ["-k", "22", "--workers", "1", "--max-host-ram", "224M", "--capacity-bytes", "128M",
                   "--construction", "incremental", "--batch-members", "1"]
        cold, native, strict = (root / name for name in ("cold-large", "cold-large-native", "cold-large-remote"))
        for folder in (cold, native, strict):
            folder.mkdir()
        rejected = pool.run([*fill_command(native, "unenrolled", 1, remote_only=False, selection=("--backend", "cpu")),
                             *limited, "--compute", "off"], code=2)
        assert "--max-host-ram" in rejected.stderr and not list(native.glob("*.gplot"))
        pool.run([*fill_command(strict, "fill-owner", 1), *limited])
        delivered = pool.run([*fill_command(cold, "fill-owner", 1, remote_only=False, selection=("--backend", "cpu")), *limited])
        path, = cold.glob("*.gplot")
        expected, = strict.glob("*.gplot")
        report, = [r for line in delivered.stdout.splitlines() if line.startswith("{") and "pool_wire_output_bytes" in (r := json.loads(line))]
        assert report["pool_wire_output_bytes"] and pool.digest(path) == pool.digest(expected)
        proof = pool.run([binary, "verify", path, "--full", "--trials", 100, "--config", os.devnull])
        assert re.search(r"[1-9]\d* full proofs validated", (proof.stdout + proof.stderr).lower()), proof
        print("PASS low-RAM enrolled fill with remote generation, byte parity and full proofs", flush=True)
        assert not any(event in second_process.log.read_text() for event in
                       ("Registered with ", "Accepted work for ", "Sent results for ", "result payload bytes"))
        second_process.stop()
        print("PASS LAN pool choice, relayed approval, decline and retry, reconnect and adding a second pool to a queued fill with full proofs", flush=True)

        if sys.platform == "linux":
            run("authority", "configure", "--discovery", "on", "--join-policy", "invite")
            # The only available worker belongs to a pool this plotting machine has never enrolled in.
            assert second_pool not in {p["pool_id"] for p in status("authority")["additional_pools"]}
            second_process = start("fresh", *worker_options, "--broker", second_address, port=second_worker)
            until(lambda: secondary_offer("accepting"))
            discovered = root / "dashboard-discovered-pool"
            discovered.mkdir()
            with worker_observer([*fill_command(discovered, "authority"), "--tui"]) as (view, fill):
                screen(view, b"b Find pools", whole_frame=True)
                until(queued_jobs)
                os.write(view, b"3")
                screen(view, b"Workers and pools", whole_frame=True)
                os.write(view, b"q")
                screen(view, b"Press Enter here to reopen", f"kill -USR1 {fill.pid}".encode())
                # A partial command typed before the signal must not enter the restored view.
                os.write(view, b"q")
                os.kill(fill.pid, signal.SIGUSR1)
                screen(view, b"\x1b[?1049h", b"Workers and pools")
                os.write(view, b"q")
                screen(view, b"Press Enter here to reopen")
                os.write(view, b"\n")
                screen(view, b"\x1b[?1049h", b"Workers and pools")
                os.write(view, b"b")
                page = screen(view, b"Manage plotting pools", b"Plotting", b"s Stop using",
                              first_pool[:12].encode(), second_pool[:12].encode(), whole_frame=True)
                move = b"j" if page.index(first_pool[:12].encode()) < page.index(second_pool[:12].encode()) else b"k"
                os.write(view, b"i")
                screen(view, first_pool.encode(), b"--broker HOST:PORT", b"--directory", whole_frame=True)
                os.write(view, b"i")
                os.write(view, move)
                screen(view, b"Open Details for the private invitation command.", whole_frame=True)
                os.write(view, b"\r")
                screen(view, b"Manage this pool", b"--invitation", b"--directory", b"On the lending machine", whole_frame=True)
                check_pool_command(view, "authority", "plotting add-pool --invitation FILE")
                run("authority", "configure", "--join-policy", "open")
                os.write(view, b"\r")
                screen(view, b"s Request access", whole_frame=True)
                os.write(view, b"s")
                page = screen(view, b"Pairing code:", b"compute approve", whole_frame=True)
                code = re.search(rb"Pairing code:\s*([A-Z0-9-]+)", page)[1].decode()
                run("second", "approve", code, "--broker", second_address)
                data, _ = fill.communicate(timeout=180)
                assert fill.returncode == 0, data
            selected = status("authority")
            assert selected["plotting_source"] and any(p["pool_id"] == second_pool and p["plotting_source"]
                for p in selected["additional_pools"]), selected
            report, = [item for line in data.splitlines() if line.startswith(b"{") and "pool_packed_members" in (item := json.loads(line))]
            assert report["pool_packed_members"] + report["pool_contribution_members"] == 2, report
            assert report["pool_local_fallbacks"] == report["pool_local_direct_tasks"] == 0, report
            path, = discovered.glob("*.gplot")
            proof = pool.run([binary, "verify", path, "--full", "--trials", 100, "--config", os.devnull])
            assert re.search(r"[1-9]\d* full proofs validated", (proof.stdout + proof.stderr).lower()), proof
            run("authority", "plotting", "remove-pool", second_pool)
            second_process.stop()
            print("PASS reopened a queued fill, discovered a new pool, enrolled from the dashboard and verified its deliveries", flush=True)
            destination = root / "dashboard-fill"
            destination.mkdir()
            master, terminal = open_terminal()
            with (root / "dashboard-fill.jsonl").open("w+") as output:
                dashboard = subprocess.Popen([*fill_command(destination, "authority"), "--tui"], stdin=terminal, stderr=terminal,
                                            stdout=output, env={**os.environ, "TERM": "xterm"}, preexec_fn=foreground)
                try:
                    until(queued_jobs)
                    directories["tui-worker"] = root / "tui-worker"
                    port = pool.port()
                    os.write(master, b"a")
                    screen(master, b"Add a worker", b"Change enrollment policy   open", b"m  Show background command", whole_frame=True)
                    os.write(master, b"p")
                    screen(master, b"Choose the minimum")
                    os.write(master, b"i")
                    screen(master, b"Change enrollment policy   invite", b"join FILE", b"--directory", whole_frame=True)
                    check_pool_command(master, "authority", "invite FILE --name NAME")
                    os.write(master, b"p")
                    screen(master, b"Choose the minimum")
                    os.write(master, b"o")
                    screen(master, b"Change enrollment policy   open", whole_frame=True)
                    os.write(master, b"m")
                    screen(master, b"--background", b"Starts now and at login.", b"m  Show foreground command", whole_frame=True)
                    os.write(master, b"m")
                    screen(master, b"m  Show background command", whole_frame=True)
                    os.write(master, b"b")
                    screen(master, b"Manage plotting pools", b"Default pool for lending", second_pool[:12].encode(), whole_frame=True)
                    # The original broker started without advertising. Its saved
                    # route needs the full ID until another broker announces.
                    os.write(master, b"\r")
                    screen(master, b"Manage this pool", b"xchplot2 compute join --pool", first_pool.encode(),
                           f"--broker HOST:{broker_port}".encode(), b"Enter Back", whole_frame=True)
                    extra_port = pool.port()
                    announcement = start("authority", "broker", "--discovery", "on", "--interface", "lo",
                                         "--listen", f"localhost:{extra_port}", port=extra_port)
                    def announced_primary():
                        screen(master, b"Manage this pool", b"xchplot2 compute join --pool", first_pool[:12].encode(),
                               b"connect directly", f"--broker HOST:{extra_port}".encode(), b"Enter Back", whole_frame=True)
                    # The open details follow the same ID as discovery catches up.
                    announced_primary()
                    os.write(master, b"s")
                    screen(master, b"Stopped using pool")
                    assert not status("authority")["plotting_source"]
                    os.write(master, b"b")
                    screen(master, b"Manage plotting pools", first_pool[:12].encode(), whole_frame=True)
                    os.write(master, b"\r")
                    announced_primary()
                    os.write(master, b"s")
                    screen(master, b"Now using pool", b"Change enrollment policy   open", whole_frame=True)
                    assert status("authority")["plotting_source"]
                    announcement.stop()
                    os.write(master, b"p")
                    screen(master, b"Choose the minimum")
                    os.write(master, b"a")
                    screen(master, b"Change enrollment policy   approve", whole_frame=True)
                    directories["tui-plotter"] = root / "tui-plotter"
                    joining = launch("tui-plotter", "plotting", "add-pool", "--name", "dashboard-plotter", "--broker", broker_address)
                    screen(master, b"dashboard-plotter")
                    # A second pool's setup must not operate the primary pool's signer.
                    run("authority", "plotting", "add-pool", second_pool)
                    os.write(master, b"3")
                    screen(master, b"Workers and pools", whole_frame=True)
                    os.write(master, b"/" + second_pool[:12].encode() + b"\r")
                    screen(master, b"Filter  " + second_pool[:12].encode(), b"Pool details", whole_frame=True)
                    os.write(master, b"a")
                    screen(master, b"Add a worker", second_pool[:12].encode(), b"compute approve", whole_frame=True)
                    os.write(master, b"pm")
                    page = screen(master, b"m  Show foreground command", b"compute approve", whole_frame=True)
                    assert b"Change enrollment policy" not in page and b"p Policy" not in page and b"dashboard-plotter" not in page, page
                    run("authority", "plotting", "remove-pool", second_pool)
                    page = screen(master, b"no longer in the active list", whole_frame=True)
                    assert b"dashboard-plotter" not in page and b"p Policy" not in page, page
                    os.write(master, b"1")
                    screen(master, b"pending compute pairing", whole_frame=True)
                    os.write(master, b"a")
                    screen(master, b"dashboard-plotter", b"Change enrollment policy   approve", whole_frame=True)
                    os.write(master, b"\r")
                    screen(master, b"Approve this machine?")
                    os.write(master, b"y")
                    joining.finish(timeout=15)
                    os.write(master, b"p")
                    screen(master, b"Choose the minimum")
                    os.write(master, b"c")
                    screen(master, b"Change enrollment policy   code", whole_frame=True)
                    assert status("authority")["defaults"]["broker_policy"] == "code"
                    os.write(master, b"a")
                    dashboard_worker = launch("tui-worker", "join", "--broker", broker_address, "--name", "dashboard-worker",
                                    "--offer-backend", "cpu", "--offer-cpus", 1, "--offer-ram", "512M", "--listen", f"127.0.0.1:{port}", "--discovery", "off")
                    code = pairing(dashboard_worker, "authority", broker_address, "dashboard-worker", "worker")
                    screen(master, b"pending compute pairing")
                    os.write(master, b"a")
                    screen(master, b"dashboard-worker")
                    os.write(master, b"\r")
                    screen(master, b"Enter the pairing code")
                    os.write(master, code.encode() + b"\r")
                    pool.wait_listener(dashboard_worker, port)
                    os.write(master, b"q")
                    screen(master, b"\x1b[?1049l")
                    assert dashboard.wait(timeout=180) == 0
                    output.seek(0)
                    report, = [r for line in output if line.startswith("{") and "pool_packed_members" in (r := json.loads(line))]
                    assert report["pool_packed_members"] + report["pool_contribution_members"] >= 2, report
                    assert report["pool_local_fallbacks"] == report["pool_local_direct_tasks"] == 0, report
                    path, = destination.glob("*.gplot")
                    proof = pool.run([binary, "verify", path, "--full", "--trials", 100, "--config", os.devnull])
                    assert re.search(r"[1-9]\d* full proofs validated", (proof.stdout + proof.stderr).lower()), proof
                    dashboard_worker.stop()
                finally:
                    if dashboard.poll() is None:
                        dashboard.kill()
                        dashboard.wait(timeout=15)
                    os.close(master)
                    os.close(terminal)
            run("authority", "configure", "--discovery", "off")
            print("PASS live dashboard approval, worker delivery and independently verified fill", flush=True)
        second_broker.stop()
        run("worker", "resume", "--worker", worker_address)

        # Replace one enrolled leaf without changing its stable storage namespace.
        before = primary_worker["identity"]
        request, replacement = root / "renew.request", root / "renew.response"
        run("worker", "renew-request", request)
        before_failed_export = (directories["authority"] / "credentials.pem").read_bytes()
        run("authority", "renew-sign", request, root / "missing-export-dir" / "renew.response", code=1)
        assert (directories["authority"] / "credentials.pem").read_bytes() == before_failed_export
        assert status("worker", "--worker", worker_address)["workers"][0]["identity"] == before
        run("authority", "invite", root / "after-export-failure.invite", "--name", "new member")
        run("authority", "renew-sign", request, replacement)
        run("worker", "renew-import", replacement)
        worker.stop()
        worker = start("worker", *worker_args, root / "worker.invite", port=worker_port)
        renewed = until(lambda: observe_worker(run, "worker", worker_address))
        assert renewed["node_id"] == worker_node
        assert renewed["identity"] != before
        # Repeating the same foreground selection keeps the original worker instance.
        result = run("worker", *worker_args, root / "worker.invite")
        assert "Already lending" in result.stdout and worker.process.poll() is None, result
        assert status("worker", "--worker", worker_address)["workers"][0]["instance"] == renewed["instance"]
        run("authority", "revoke", worker_node)
        policy = root / "policy"
        run("authority", "policy-export", policy)
        run("owner", "policy-import", policy)
        rejected = subprocess.run(command("owner", "status", "--worker", worker_address, "--json"),
                                  capture_output=True, text=True, encoding="utf-8", timeout=15)
        rejection = json.loads(rejected.stdout)
        assert not rejection["workers"] and rejection["errors"], rejection
        print("PASS installed renewal preserves identity, duplicate executor fencing and propagated revocation", flush=True)

        if os.name == "nt":
            printed = run("authority", "service", "print").stdout
            task = ET.fromstring(printed.encode("utf-8"))
            # Registration passes the same XML to Task Scheduler as a BSTR.
            ET.fromstring(printed.encode("utf-16"))
            ns = {"t": "http://schemas.microsoft.com/windows/2004/02/mit/task"}
            assert task.findtext("t:Actions/t:Exec/t:Command", namespaces=ns) == str(binary)
            arguments = task.findtext("t:Actions/t:Exec/t:Arguments", namespaces=ns)
            ordinary = str(directories["authority"])
            verbatim = "\\\\?\\UNC\\" + ordinary[2:] if ordinary.startswith("\\\\") else "\\\\?\\" + ordinary
            assert arguments in {f'compute service run --directory "{path}" --config NUL'
                                 for path in (ordinary, verbatim)}, arguments
            assert task.findtext("t:Principals/t:Principal/t:LogonType", namespaces=ns) == "InteractiveToken"
            assert task.findtext("t:Principals/t:Principal/t:RunLevel", namespaces=ns) == "LeastPrivilege"
            assert task.findtext("t:Settings/t:ExecutionTimeLimit", namespaces=ns) == "PT0S"
            assert 1 <= int(task.findtext("t:Settings/t:RestartOnFailure/t:Count", namespaces=ns)) <= 255
            directories["verbatim-authority"] = Path(verbatim)
            original = run("authority", "service", "print", "--role", "broker").stdout
            extended = run("verbatim-authority", "service", "print", "--role", "broker").stdout
            assert ET.fromstring(extended).findtext(".//{*}Arguments") == ET.fromstring(original).findtext(".//{*}Arguments")
            # Let TemporaryDirectory remove the deep tree even with Win32 long paths disabled.
            parent = str(root)
            if not parent.startswith("\\\\?\\"):
                parent = "\\\\?\\UNC\\" + parent[2:] if parent.startswith("\\\\") else "\\\\?\\" + parent
            with tempfile.TemporaryDirectory(dir=parent) as temporary:
                ordinary = "\\\\" + temporary[8:] if temporary.startswith("\\\\?\\UNC\\") else temporary[4:]
                segment = "service é & 東京 " * 9 + "pool"
                suffix = Path(segment) / segment
                enrollment = Path(ordinary) / suffix
                assert len(str(enrollment).encode("utf-16-le")) // 2 > 260
                directories["long-service"] = enrollment
                run("long-service", "create", "--no-start", "--discovery", "off")
                task = ET.fromstring(run("long-service", "service", "print").stdout.encode("utf-8"))
                arguments = task.findtext("t:Actions/t:Exec/t:Arguments", namespaces=ns)
                assert arguments in {f'compute service run --directory "{path}" --config NUL'
                                     for path in (enrollment, Path(temporary) / suffix)}, arguments
            print("PASS Windows task XML, Unicode executable/membership arguments and user context", flush=True)
            if service_manager:
                first_service_starts()
                managed_service()
                authority_broker.stop()
                try:
                    run("authority", "service", "install", "--role", "broker")
                    until(lambda: status("owner")["brokers"])
                    run("authority", "service", "restart", "--role", "broker")
                    assert until(lambda: status("owner")["brokers"])[0]["authenticated"]
                finally:
                    run("authority", "service", "remove", "--role", "broker")
                print("PASS native broker service restart and authenticated reconnect", flush=True)
            return

        # Start the exact generated ExecStart, coalesce repeated starts, and
        # keep all units and processes owned by this test.
        environment = dict(os.environ)
        environment["XDG_CONFIG_HOME"] = str(root / "user config with % and $ characters")
        fake = root / "manager-bin"
        fake.mkdir()
        calls = root / "manager.jsonl"
        manager = fake / "systemctl"
        managed = {}

        class ManagerRequest(socketserver.StreamRequestHandler):
            def handle(self):
                # A service startup test can cancel the helper between the
                # loopback connect and its first command.
                request = self.rfile.readline()
                if not request:
                    return
                arguments, mode = json.loads(request)
                with calls.open("a") as output:
                    output.write(json.dumps(arguments) + "\n")
                action, *units = [arg for arg in arguments if not arg.startswith("--")]
                result = 0
                if units:
                    unit, = units
                    child = managed.get(unit)
                    if action in ("stop", "disable", "restart") and child:
                        child.stop()
                    if action == "is-active" and (not child or child.process.poll() is not None):
                        result = 3
                    if action in ("start", "restart") or (action == "enable" and "--now" in arguments):
                        if mode == "fail":
                            result = 1
                        elif mode != "delay" and (not child or child.process.poll() is not None):
                            path = Path(environment["XDG_CONFIG_HOME"]) / "systemd/user" / unit
                            start = next(line.removeprefix("ExecStart=") for line in path.read_text().splitlines()
                                         if line.startswith("ExecStart="))
                            args = [arg.replace("%%", "%").replace("$$", "$") for arg in shlex.split(start)]
                            process = pool.Process(args, root / f"{unit}-{len(services)}.log", extra_env=environment)
                            services.append(process)
                            managed[unit] = process
                self.wfile.write(str(result).encode())

        # Only the fake systemctl needs this socket. Keep it out of TCP
        # discovery and independent of the length of the scratch path.
        manager_dir = manager_cleanup.enter_context(tempfile.TemporaryDirectory(prefix="xchplot2-manager-"))
        manager_socket = manager_cleanup.enter_context(fixtures["unix_listener_path"](manager_dir, "systemctl.sock"))
        manager_server = manager_cleanup.enter_context(socketserver.UnixStreamServer(manager_socket, ManagerRequest))
        threading.Thread(target=manager_server.serve_forever, daemon=True).start()
        manager_cleanup.callback(manager_server.shutdown)
        manager.write_text("#!" + sys.executable + "\nimport json, os, socket, sys\n"
                           "with socket.socket(socket.AF_UNIX) as client:\n"
                           f"    os.chdir({manager_dir!r})\n"
                           "    client.connect('systemctl.sock')\n"
                           "    client.sendall((json.dumps([sys.argv[1:], os.getenv('SERVICE_START')]) + '\\n').encode())\n"
                           "    sys.exit(int(client.recv(64)))\n")
        manager.chmod(0o700)
        environment["PATH"] = str(fake) + os.pathsep + environment["PATH"]
        printed = run("authority", "service", "print", env=environment).stdout
        assert "Type=exec" in printed and "Restart=on-failure" in printed and " compute service run " in printed
        assert run("authority", "service", "print", "-q", env=environment).stdout == printed
        assert run("authority", "service", "print", env=environment, config=config).stdout == printed
        assert not calls.exists()
        installed = run("authority", "service", "install", env=environment)
        assert shlex.split(installed.stdout.splitlines()[-1]) == command("authority", "status", "--verbose"), installed
        units = list((Path(environment["XDG_CONFIG_HOME"]) / "systemd/user").glob("*.service"))
        assert len(units) == 1 and units[0].read_text() == printed
        for action in ("start", "status", "stop", "restart"):
            run("authority", "service", action, env=environment)
        run("authority", "service", "status", "-v", env=environment)
        run("authority", "service", "status", "-q", env=environment)
        run("authority", "service", "stop", "-q", env=environment)
        run("authority", "service", "remove", env=environment)
        assert not units[0].exists()
        recorded = [json.loads(line) for line in calls.read_text().splitlines()]
        assert all(call[:2] == ["--user", "--no-pager"] for call in recorded)
        assert recorded[1][2:] == ["enable", "--now", units[0].name]
        assert ["--user", "--no-pager", "is-active", units[0].name] in recorded
        assert ["--user", "--no-pager", "status", units[0].name] in recorded
        assert ["--user", "--no-pager", "--quiet", "stop", units[0].name] in recorded
        assert recorded[-2][2:] == ["disable", "--now", units[0].name]
        # Refuse to overwrite a unit supplied by the user.
        units[0].write_text("[Service]\nExecStart=/bin/true\n")
        run("authority", "service", "install", env=environment, code=1)
        assert units[0].read_text() == "[Service]\nExecStart=/bin/true\n"
        print("PASS generated user service, exact manager actions and unrelated-unit preservation", flush=True)
        lender = start("open-worker", "join", "--listen", f"127.0.0.1:{open_worker_port}", "--offer-backend", "cpu",
                       "--offer-cpus", 1, "--offer-ram", "512M", port=open_worker_port)
        try:
            previous = until(registered_instance)
            profile = directories["open-worker"] / "profile"
            saved = profile.read_bytes()
            run("open-worker", "join", "--background", env=dict(environment, SERVICE_START="fail"), code=1)
            assert profile.read_bytes() == saved
            assert until(lambda: (instance := registered_instance()) and instance != previous)
            assert lender.process.poll() is None
            port = pool.port()
            endpoint = f"127.0.0.1:{port}"
            for occupied in (True, False):
                previous = registered_instance()
                offset = len(calls.read_text().splitlines())
                join = launch("open-worker", "join", "--background", "--listen", endpoint,
                              env=dict(environment, SERVICE_START="delay"))
                until(lambda: any("enable" in json.loads(line) for line in calls.read_text().splitlines()[offset:]))
                if occupied:
                    # The manager accepted the command. Another process takes
                    # the port before it starts the service's executable.
                    with socket.socket() as competitor:
                        competitor.bind(("127.0.0.1", port))
                        competitor.listen()
                        child = launch("open-worker", "service", "run")
                        assert "cannot bind" in child.finish(code=1)
                        detail = join.finish(code=1)
                        assert "failed during startup" in detail and endpoint in detail and "choose an available port" in detail
                    assert profile.read_bytes() == saved and lender.process.poll() is None
                    assert until(lambda: (instance := registered_instance()) and instance != previous)
                else:
                    child = launch("open-worker", "service", "run")
                    join.finish()
                    lender.finish()
                    assert status("open-worker", "--worker", endpoint)["worker_lifetime"] == "background"
                    run("open-worker", "leave", env=environment)
                    child.finish()
        finally:
            lender.stop()
        run("setup-plotter", "configure", "--offer-cpus", 2, env=environment)
        assert status("setup-plotter")["defaults"]["broker"] == "auto"
        assert not list(units[0].parent.glob("*-broker-*.service"))
        first_service_starts(environment)
        directories["legacy-broker"] = root / "legacy-broker"
        port = pool.port()
        run("legacy-broker", "create", "--no-start", "--broker-port", port, "--discovery", "off", "--interface", "lo")
        node = status("legacy-broker")["node_id"]
        unit = units[0].parent / f"xchplot2-compute-broker-{node}.service"
        printed = run("legacy-broker", "service", "print", "--role", "broker", env=environment).stdout
        unit.write_text(printed.replace("compute broker --service", "compute broker"))
        run("legacy-broker", "service", "start", "--role", "broker", env=environment)
        assert status("legacy-broker", "--broker", f"127.0.0.1:{port}")["brokers"][0]["authenticated"]
        run("legacy-broker", "service", "restart", "--role", "broker", env=environment)
        run("legacy-broker", "service", "stop", "--role", "broker", env=environment)
        # Start the original definition at login, outside a CLI startup request.
        subprocess.run([manager, "--user", "--no-pager", "start", unit.name], check=True, env=environment)
        previous = managed[unit.name]
        pool.wait_listener(previous, port)
        run("legacy-broker", "create", env=environment)
        run("legacy-broker", "service", "start", "--role", "broker", env=environment)
        assert managed[unit.name] is previous and previous.process.poll() is None
        run("legacy-broker", "service", "stop", "--role", "broker", env=environment)
        # The manager accepts the new definition. A foreground broker takes
        # the port before the first marked service process starts.
        offset = len(calls.read_text().splitlines())
        create = launch("legacy-broker", "create", env=dict(environment, SERVICE_START="delay"))
        until(lambda: any("enable" in json.loads(line) for line in calls.read_text().splitlines()[offset:]))
        foreground_broker = start("legacy-broker", "broker", port=port)
        try:
            assert create.process.poll() is None, create.log.read_text()
            subprocess.run([manager, "--user", "--no-pager", "start", unit.name], check=True, env=environment)
            failed = create.finish(code=1)
            assert f"[::]:{port}" in failed and "compute create --directory" in failed and "compute join" not in failed
        finally:
            foreground_broker.stop()
            run("legacy-broker", "service", "remove", "--role", "broker", env=environment)
        print("PASS installed legacy broker startup, login reuse and foreground broker isolation", flush=True)
        directories["setup-worker"] = root / "setup-worker"
        invitation = root / "setup-worker.invite"
        run("authority", "invite", invitation, "--name", "setup-worker")
        run("setup-worker", "join", "--background", invitation, "--offer-backend", "cpu", "--offer-cpus", 1, "--offer-ram", "512M",
            "--max-brokers", 5, "--discovery", "off", env=environment)
        initial_worker = status("setup-worker")
        assert initial_worker["defaults"]["worker_port"] == 18445
        assert initial_worker["defaults"]["max_brokers"] == created["defaults"]["max_brokers"]
        previous_calls = len(calls.read_text().splitlines())
        offer_config = root / "offer.toml"
        offer_config.write_text("[compute.join]\noffer-cpus=4\n", encoding="utf-8")
        run("setup-worker", "join", "--background", invitation, "--offer-cpus", 1, env=environment, config=offer_config)
        repeated = [json.loads(line) for line in calls.read_text().splitlines()[previous_calls:]]
        assert not any("stop" in action or "restart" in action for action in repeated)
        previous_calls = len(calls.read_text().splitlines())
        profile = (directories["setup-worker"] / "profile").read_bytes()
        for option, value in (("--generation-threads", 2), ("--max-frame-bytes", 1), ("--max-task-bytes", 256),
                              ("--max-batch-members", 0), ("--tls-timeout-ms", 0), ("--tls-timeout-ms", 3600001),
                              ("--offer-ram", "1M"), ("--max-brokers", 0)):
            run("setup-worker", "join", "--background", option, value, env=environment, code=1)
            assert (directories["setup-worker"] / "profile").read_bytes() == profile
            assert len(calls.read_text().splitlines()) == previous_calls
        rejected = run("setup-worker", "join", "--background", root / "worker.invite", env=environment, code=1)
        assert "differs from this machine" in rejected.stderr and len(calls.read_text().splitlines()) == previous_calls
        assert status("setup-worker")["node_id"] == initial_worker["node_id"]
        run("setup-worker", "join", "--background", "--offer-cpus", 2, "--worker-port", 0, env=environment)
        assert status("setup-worker")["node_id"] == initial_worker["node_id"]
        assert status("setup-worker")["defaults"]["worker_port"] == 0
        worker_units = [path for path in units[0].parent.glob("*.service") if path != units[0]]
        assert len(worker_units) == 1
        setup_calls = [json.loads(line) for line in calls.read_text().splitlines()]
        assert ["--user", "--no-pager", "enable", "--now", worker_units[0].name] in setup_calls
        assert ["--user", "--no-pager", "stop", worker_units[0].name] in setup_calls
        second_invitation = root / "setup-second.invite"
        run("second", "invite", second_invitation, "--name", "setup-worker")
        run("setup-worker", "plotting", "add-pool", "--invitation", second_invitation)
        run("setup-worker", "configure", "--pool", second_pool, "--broker", second_address)
        offline = json.loads(run("setup-worker", "discover", "--json").stdout)["pools"]
        assert {p["pool_id"] for p in offline} == {first_pool, second_pool}
        assert all(p["enrolled"] and p["selectable"] and not p["advertised"] for p in offline)
        assert [p["pool_id"] for p in offline if p["worker_default"]] == [first_pool]
        assert [p["pool_id"] for p in offline if p["plotting_source"]] == [second_pool]
        calls_before = len(calls.read_text().splitlines())
        run("setup-worker", "join", "--background", "--pool", second_pool, "--offer-cpus", 1, env=environment)
        switched = status("setup-worker")
        assert switched["worker_pool_id"] == second_pool and switched["node_id"] == initial_worker["node_id"]
        assert switched["defaults"]["cpus"] == switched["defaults"]["host_bytes"] == 0
        original_route = switched["defaults"]["broker"]
        run("setup-worker", "configure", "--broker", "auto", "--offer-slots", 2, "--offer-cpus", 1, "--offer-ram", "512M")
        assert status("setup-worker", "--pool", first_pool)["defaults"]["broker"] == original_route
        assert status("setup-worker", "--pool", second_pool)["defaults"]["broker"] == "auto"
        run("setup-worker", "configure", "--pool", second_pool[:12], "--broker", second_address)
        run("setup-worker", "join", "--background", "--pool", second_pool, env=environment)
        changes = [json.loads(line) for line in calls.read_text().splitlines()[calls_before:]]
        assert changes.count(["--user", "--no-pager", "stop", worker_units[0].name]) == 1
        assert set(units[0].parent.glob("*.service")) == {units[0], worker_units[0]}
        test_port = pool.port()
        address = f"127.0.0.1:{test_port}"
        selected = launch("setup-worker", "join", "--listen", address, "--offer-ram", "2G", "--offer-cpus", 3,
                          "--offer-slots", 0, env=environment)
        try:
            # A replacement reserves its port before the previous worker has
            # finished. The new executor announces readiness after the handoff.
            until(lambda: f"Worker listening on port {test_port}:" in selected.log.read_text(encoding="utf-8"))
            own = status("setup-worker", "--worker", address)
            worker = own["workers"][0]
            assert own["pool_id"] == worker["pool_id"] == second_pool and worker["broker_limit"] == 5, own
            # The enrolled limits cap the CLI offer. CPU and RAM available for
            # new tasks can fall further while other software uses the machine.
            partition = worker["hardware"]["partition"]
            assert (partition["cpus"], partition["slots"], partition["host_bytes"]) == (1, 2, 512 << 20), worker
            assert all(0 <= worker["capacity"][resource] <= partition[resource] for resource in ("cpus", "slots", "host_bytes")), worker
            paused = json.loads(run("setup-worker", "pause", "--worker", address, "--json").stdout)["workers"][0]
            assert (paused["admission"], paused["hold_reason"]) == ("paused", "operator-control"), paused
            resumed = json.loads(run("setup-worker", "resume", "--worker", address, "--pool", second_pool[:12], "--json").stdout)["workers"][0]
            assert "not lending to that pool" in run("setup-worker", "leave", "--pool", first_pool).stdout
            for observation in (resumed, status("setup-worker", "--worker", address)["workers"][0]):
                assert observation["pool_id"] == second_pool
                check_lending_admission(observation)
        finally:
            selected.stop()
        run("setup-worker", "join", "--background", "--pool", first_pool[:12], env=environment)
        assert status("setup-worker")["worker_pool_id"] == first_pool
        run("setup-worker", "service", "remove", env=environment)
        assert not worker_units[0].exists()
        directories["background"] = root / "background"
        setup = launch("background", "join", "--background", "--join-policy", "code", "--name", "background", "--broker", broker_address,
                       "--offer-backend", "cpu", "--offer-cpus", 1, "--offer-ram", "512M", env=environment)
        code = pairing(setup, "authority", broker_address, "background", "worker")
        run("authority", "approve", code, "--broker", broker_address)
        setup.finish()
        saved = status("background")
        assert saved["defaults"]["cpus"] == saved["defaults"]["host_bytes"] == 0 and saved["worker_lifetime"] == "background"
        unit, = [path for path in units[0].parent.glob("*.service") if path != units[0]]
        assert ["--user", "--no-pager", "enable", "--now", unit.name] in [json.loads(line) for line in calls.read_text().splitlines()]
        run("background", "service", "remove", env=environment)
        print("PASS combined worker enrollment, configuration, service startup and idempotent setup", flush=True)
        if service_manager:
            managed_service()
    except Exception:
        for service in services:
            try:
                print(f"Process log: {service.log.name} (exit {service.process.poll()})\n" +
                      service.log.read_text(encoding="utf-8", errors="replace"), file=sys.stderr, flush=True)
            except OSError as error:
                print(f"Cannot read process log {service.log.name}:", error, file=sys.stderr, flush=True)
        queries = [("owner", ())]
        if "fill-owner" in directories:
            queries.append(("fill-owner", ()))
        if worker_address:
            queries.append(("worker", ("--worker", worker_address)))
        for name, arguments in queries:
            try:
                print(f"{name.capitalize()} compute status after failure:\n" + json.dumps(status(name, *arguments)),
                      file=sys.stderr, flush=True)
            except Exception as error:
                print(f"Cannot inspect {name} compute state after failure:", error, file=sys.stderr, flush=True)
        raise
    finally:
        manager_cleanup.close()
        for service in reversed(services):
            service.stop()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("--scratch", type=Path, default=Path.cwd())
    parser.add_argument("--service-manager", action="store_true",
                        help="exercise the native user service manager and remove the disposable identity's service")
    args = parser.parse_args()
    args.scratch.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="compute cli é-", dir=args.scratch) as directory:
        os.environ["XDG_CACHE_HOME"] = str(Path(directory).resolve() / "performance-cache")
        check(args.binary.resolve(), Path(directory).resolve(), args.service_manager)


if __name__ == "__main__":
    main()
