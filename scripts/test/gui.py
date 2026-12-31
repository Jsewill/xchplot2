#!/usr/bin/env python3
"""Run a packaged Linux window and its matching controller on a disposable display."""
import argparse
from contextlib import contextmanager, suppress
import http.client
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import tempfile
import time

from group_fixtures import FARMER, POOL, SEED, local_reader, pos1_source


def check_scope(binary, root):
    """A reviewed path must not silently retarget a replacement disk or revision."""
    def run(*args, success=True):
        result = subprocess.run([binary, *args, "--json"], capture_output=True, timeout=60)
        assert (result.returncode == 0) == success, (args[0], result.stderr[-1200:])
        return result

    directory = root / "swap a drive"
    directory.mkdir()
    args = ["fill", directory, "--no-replot", "--farmer-pk", FARMER, "--pool-ph", POOL, "--devices", "cpu",
            "--compute", "off", "--k", "18", "--group-members", "2", "--max-groups", "2"]
    scope = json.loads(run(*args, "--plan-only").stdout)["fill_scope"]
    assert len(scope) == 64
    actual = directory.rename(root / "offline")
    directory.mkdir()
    run(*args, "--if-scope", scope, success=False)
    assert not list(directory.iterdir())
    directory.rmdir()
    actual.rename(directory)
    result = run(*args, "--if-scope", scope, "--progress-json")
    frames = [json.loads(line[1:]) for line in result.stderr.split(b"\n") if line.startswith(b"\x1e")]
    assert frames and frames[-1]["files"] == 2 and frames[-1]["members"] == 4
    assert len(list(directory.glob("*.gplot"))) == 2

    saved = json.loads(run("status", directory).stdout)
    assert frames[-1]["jobId"] == saved["job_id"]
    revision = saved["control_scope"]
    run("pause", directory, "--policy-only", "--if-scope", revision)
    run("resume", directory, "--policy-only", "--if-scope", revision, success=False)
    status = json.loads(run("status", directory).stdout)
    assert status["control"] == "paused" and status["control_scope"] != revision
    run("resume", directory, "--policy-only", "--if-scope", status["control_scope"])
    assert json.loads(run("status", directory).stdout)["control"] == "active"


class Window:
    def __init__(self, port, binary):
        self.port = port
        self.session = ""
        options = {"webkitgtk:browserOptions": {"binary": str(binary), "args": []}}
        response = self.call("POST", "/session", {"capabilities": {"alwaysMatch": options}})
        self.session = "/session/" + response["sessionId"]

    def call(self, method, path, data=None):
        connection = http.client.HTTPConnection("127.0.0.1", self.port, timeout=45)
        try:
            connection.request(method, self.session + path, json.dumps(data) if data is not None else None,
                               {"Content-Type": "application/json"})
            response = connection.getresponse()
            value = json.loads(response.read())["value"]
            assert response.status < 400, (path, value)
            return value
        finally:
            connection.close()

    def js(self, script, *args):
        return self.call("POST", "/execute/sync", {"script": script, "args": args})

    def wait(self, check, timeout=20):
        until = time.monotonic() + timeout
        while time.monotonic() < until:
            if check():
                return
            time.sleep(0.08)
        raise AssertionError(self.js("return document.body.innerText.slice(-1100)"))

    def expect(self, text, timeout=20):
        self.wait(lambda: self.js("return document.body.innerText.includes(arguments[0])", text), timeout)

    def click(self, label, scope="dialog"):
        self.wait(lambda: self.js("""
            const buttons = Array.from(document.querySelectorAll(arguments[1]+' button'));
            const node = buttons.find(b => !b.disabled && b.getClientRects().length &&
                (b.innerText.trim().split('\\n')[0] === arguments[0] || b.getAttribute('aria-label') === arguments[0]));
            if (!node) return false;
            node.click();
            return true
        """, label, scope))

    def disclose(self, label):
        assert self.js("""
            const summary = [...document.querySelectorAll('dialog details > summary')]
                .find(n => n.getClientRects().length && n.innerText.trim().startsWith(arguments[0]));
            if (!summary) return false;
            if (!summary.parentElement.open) summary.click();
            return summary.parentElement.open;
        """, label), label

    def enter(self, fields):
        for key, value in fields.items():
            assert self.js("""
                const node = document.getElementById('field-' + arguments[0]);
                if (!node || node.disabled) return false;
                // Open outer disclosures first, just as a user must.
                const closed = [];
                for (let p = node.parentElement; p; p = p.parentElement) {
                    if (p.matches('details:not([open])')) closed.unshift(p);
                }
                for (const section of closed) {
                    const summary = section.querySelector(':scope > summary');
                    if (!summary?.getClientRects().length) return false;
                    summary.click();
                }
                if (!node.getClientRects().length) return false;
                node.value = arguments[1];
                node.dispatchEvent(new Event(node.tagName === 'SELECT' ? 'change' : 'input', {bubbles:true}));
                return node.value === arguments[1]
            """, key, str(value)), key

    def action(self, name):
        self.click("Find a feature", "body")
        self.expect("Search by goal")
        assert self.js("""
            const field = Array.from(document.querySelectorAll('dialog .row code')).find(n=>n.innerText===arguments[0]);
            if (!field) return false;
            field.closest('button').click();
            return true
        """, name), name
        self.wait(lambda: self.js("return !!document.querySelector('dialog form')"))


@contextmanager
def controller(binaries, root, env=None):
    """Keep test jobs and the controller separate from an installed farm."""
    data = root / "data"
    os.environ.update(env or {}, HOME=str(root), XDG_CONFIG_HOME=str(root / "config"),
                      XDG_DATA_HOME=str(data), XDG_CACHE_HOME=str(root / "cache"),
                      XDG_STATE_HOME=str(root / "state"), GDK_BACKEND="x11", GDK_SCALE="1",
                      WEBKIT_DISABLE_DMABUF_RENDERER="1")
    process = subprocess.Popen([binaries / "xchplot2-controller", "serve", "--foreground"],
                               cwd=root, start_new_session=True)
    try:
        deadline = time.monotonic() + 10
        while not any(data.glob("xchplot2/gui/*/controller.json")):
            if process.poll() is not None or time.monotonic() >= deadline:
                raise RuntimeError("The disposable GUI controller did not start")
            time.sleep(0.05)
        yield
    finally:
        with suppress(ProcessLookupError):
            os.killpg(process.pid, signal.SIGTERM)
        process.wait(timeout=10)


@contextmanager
def launch(binary):
    # WebKitWebDriver opens the real Tauri window. It never starts a browser.
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    driver = subprocess.Popen(["WebKitWebDriver", "--host=127.0.0.1", f"--port={port}"],
                              env=dict(os.environ, TAURI_WEBVIEW_AUTOMATION="true"), start_new_session=True)
    try:
        deadline = time.monotonic() + 10
        while driver.poll() is None:
            try:
                app = Window(port, binary)
                break
            except ConnectionRefusedError:
                if time.monotonic() >= deadline:
                    raise
                time.sleep(0.1)
        else:
            raise RuntimeError("The native window driver stopped")
        try:
            app.expect("Farm overview")
            app.js("""
                window.testErrors=[];
                window.addEventListener('error', e=>window.testErrors.push(e.message));
                window.addEventListener('unhandledrejection', e=>window.testErrors.push(String(e.reason)));
            """)
            yield app
            errors = app.js("return window.testErrors")
            assert not errors, errors
        finally:
            app.call("DELETE", "")
    finally:
        driver.terminate()
        driver.wait(timeout=10)
        # WebKit can still be flushing localStorage after session deletion.
        # Wait for this test's WebKit processes before removing their profile.
        with suppress(ProcessLookupError):
            deadline = time.monotonic() + 5
            while time.monotonic() < deadline:
                os.killpg(driver.pid, 0)
                time.sleep(0.05)
            os.killpg(driver.pid, signal.SIGTERM)


def check_catalog(app, build):
    operations = json.loads((Path(__file__).parents[2] / "gui/catalog.json").read_text(encoding="utf-8"))["operations"]

    def field_names(visible=False):
        controls = app.js("""
            return [...document.querySelectorAll("dialog form :is(input, select, textarea)[id^=field-]")]
                .filter(n => !arguments[0] || (!n.closest('details:not([open])') && n.getClientRects().length))
                .map(n => n.id.slice(6))
        """, visible)
        assert len(controls) == len(set(controls)), name
        return set(controls)

    def check_setup():
        controls = field_names()
        shown = app.js("""
            return [...document.querySelectorAll('dialog form input, dialog form select, dialog form textarea')]
                .filter(n => !n.closest('details:not([open])') && n.getClientRects().length).map(n => n.id || n.type)
        """)
        assert len(shown) <= 8, (name, shown)
        # Common options and manual pool entry sit outside More settings.
        for label in app.js("""
            return [...document.querySelectorAll('dialog form details > summary')]
                .filter(n => !n.parentElement.parentElement.closest('details:not([open])') && n.getClientRects().length)
                .map(n => n.innerText.trim())
        """):
            app.disclose(label)
        if app.js("return document.querySelectorAll('dialog form details.more > details').length > 1"):
            app.click("Expand all")
        reached = field_names(visible=True)
        assert reached == controls, (name, controls - reached)
        if len(controls) > 2:
            check_search(controls)
        return controls

    def check_search(controls):
        key = "max-groups" if name == "fill" else next(k for k in operation["keys"] if k in controls)
        app.click("Find a setting")
        assert app.js("""
            const input = document.querySelector('dialog input[type=search]');
            if (!input?.getClientRects().length) return false;
            input.value = arguments[0];
            input.dispatchEvent(new Event('input', {bubbles:true}));
            return true;
        """, "--" + key), name
        matches = field_names(visible=True)
        assert key in matches and matches < controls, (name, key, matches)
        if name == "fill":
            app.enter({key: 2})
        app.click("Back to setup")
        assert field_names() == controls, name
        if name == "fill":
            app.disclose("Drive and compute options")
            assert app.js("return document.getElementById('field-max-groups').value === '2'")

    for name, operation in operations.items():
        app.action(name)
        if name == "market hire":
            controls = set()
            for mode in ("Help a running fill", "Buy complete files"):
                app.click(mode)
                current = check_setup()
                assert ("payment" in current) == (mode == "Buy complete files")
                controls.update(current)
        elif name == "compute firewall":
            controls = check_setup()
            assert "role" in controls and "listen" not in controls
            app.click("Specific ports")
            exact = check_setup()
            assert "listen" in exact and exact.isdisjoint({"directory", "role", "discovery"})
            controls.update(exact)
            listeners = "192.168.1.20:18448\n192.168.1.20:18449"
            app.enter({"listen": listeners})
            app.click("Saved pool")
            assert "listen" not in field_names()
            app.click("Specific ports")
            assert app.js("return document.getElementById('field-listen').value") == listeners
        else:
            controls = check_setup()
        expected = set(operation["keys"] + operation.get("pos", []))
        if build["gpu_build"] == "cuda":
            expected.discard("sycl-cpu-test")
            assert "sycl-cpu-test" not in controls
        if "tier" in controls:
            tiers = app.js("return Array.from(document.getElementById('field-tier').options, i=>i.value).filter(Boolean)")
            assert set(tiers) <= set(build["tiers"].split()), (name, tiers)
        if name in ("fill", "plan"):
            # The form represents --replot with a pair of task cards.
            for mode in ("Replot", "Use free space"):
                app.click(mode)
                assert app.js("""
                    return document.querySelector('dialog [aria-label="Plotting mode"] [aria-pressed=true]')
                        ?.getAttribute("aria-label") === arguments[0]
                """, mode)
            controls.add("replot")
        assert expected <= controls, (name, expected - controls)
        app.click("Close dialog")
    print(f"Checked setup and settings access in {len(operations)} command forms")


def check_farm_invitation(app):
    app.click("Connect to a farm", "main")
    app.expect("Farm invitation")
    # The first keystroke used to replace the textarea and drop keyboard focus.
    assert app.js("""
        const field = document.getElementById("invitation");
        field.focus();
        field.value = 'h';
        field.dispatchEvent(new Event('input', {bubbles:true}));
        return Promise.resolve().then(() => document.activeElement === field && field.value === 'h');
    """)
    app.click("Close dialog")
    app.click("Connect to a farm", "main")
    app.expect("Farm invitation")
    assert app.js("return document.getElementById('invitation').value === ''")
    app.click("Close dialog")


def check_new_farm(app):
    # The farm entry point should let the user choose a scope before any
    # native picker. A modal folder dialog would block these interactions.
    app.click("Fill my farm", "main")
    app.expect("Add folder")
    app.expect("Include Chia’s plot folders")
    state = """
        const active = document.querySelector('dialog [aria-label="Plotting mode"] [aria-pressed=true]');
        const source = document.querySelector('dialog section[aria-label="Destinations"] input[type=checkbox]');
        return [active?.getAttribute("aria-label"), source?.checked]
    """
    assert app.js(state) == ["Use free space", False]
    app.click("Review fill")
    app.expect("Add a folder, include Chia")
    app.click("Replot")
    assert app.js(state) == ["Replot", True]
    app.expect("Find drives under a parent folder")
    app.enter({"replot-delete-ahead": "limit"})
    assert app.js("return !document.getElementById('field-replot-delete-ahead-size').checkValidity()")
    app.enter({"replot-delete-ahead-size": "   "})
    app.click("Rehearse replot")
    app.expect("Enter an early deletion limit")
    app.enter({"replot-delete-ahead-size": "0"})
    app.enter({"replot-delete-ahead-size": "0.5GiB", "replot-max-source-files": "2",
               "folders": "/test/A\n/test/B"})
    app.js("document.getElementById('field-folders').closest('details').open=false")
    app.click("Remove /test/A")
    app.click("Use free space")
    assert app.js(state) == ["Use free space", False]
    assert not app.js("return document.getElementById('field-replot-max-source-files').value")
    app.click("Replot")
    assert app.js("return document.getElementById('field-replot-max-source-files').value") == "2"
    assert app.js("return document.getElementById('field-replot-delete-ahead-size').value") == "0.5GiB"
    app.enter({"replot-delete-ahead": "off"})
    assert not app.js("return !!document.getElementById('field-replot-delete-ahead-size')")
    app.expect("Keep each old plot until its replacement is ready")
    assert app.js("return document.getElementById('field-folders').value") == "/test/B"
    app.js("document.querySelector('dialog section[aria-label=Destinations] input[type=checkbox]').click()")
    assert app.js(state) == ["Replot", False]
    app.enter({"farm-config": "/test/farm/config.yaml"})
    assert app.js(state) == ["Replot", True]
    assert app.js("return document.getElementById('field-discover-farm').disabled")
    app.enter({"farm-config": ""})
    assert app.js(state) == ["Replot", False]
    app.click("Remove /test/B")
    app.click("Rehearse replot")
    app.expect("Add a folder, include Chia")
    app.click("Cancel")


def confirm_system_drive(app):
    if app.js("return document.querySelector('dialog').innerText.includes('I want to use space on the system drive.')"):
        app.expect("share space with your operating system")
        assert app.js("return !!document.querySelector('dialog .form-foot button.warning:disabled')")
        app.js("""
            const label = [...document.querySelectorAll('dialog label.check')].find(
                label => label.innerText.includes('I want to use space on the system drive.'));
            label.querySelector('input').click();
        """)


def check_fill(app, directory):
    directory.mkdir()
    app.action("fill")
    app.click("Use a puzzle hash instead")
    assert app.js("return !!document.getElementById('field-pool-ph').getClientRects().length")
    app.enter({"folders": directory, "k": 18, "farmer-pk": FARMER, "pool-ph": POOL,
               "compute": "off", "devices": "cpu", "max-groups": 2, "group-members": 2})
    app.click("Review fill")
    app.expect("Start fill")
    assert not list(directory.glob("*.gplot"))
    confirm_system_drive(app)
    app.click("Start fill")
    app.expect("Open job", 60)
    assert len(list(directory.glob("*.gplot"))) == 2
    app.click("Open job")
    app.expect("Group limit reached")
    app.click("Close dialog")


def check_replot(app, root):
    farm = root / "disposable migration"
    farm.mkdir()
    reader, executable = local_reader(root, farm)
    (reader / "fixture.json").write_text(json.dumps({"roots": [str(farm)]}), encoding="utf-8")
    source = farm / "legacy.plot"
    source.write_bytes(pos1_source(POOL)[1])
    app.action("fill")
    app.click("Replot")
    app.enter({"folders": farm, "chia-root": reader, "chia-executable": executable,
               "farmer-pk": FARMER, "pool-ph": POOL, "seed": SEED, "k": 18,
               "group-members": 1, "compute": "off", "devices": "cpu", "max-total-members": 1,
               "max-groups": 1, "max-host-ram": "2G", "replot-delete-ahead": "off", "replot-verification": "strict"})
    # A refused rehearsal must explain the limit and let the operator
    # correct it without re-entering the selected farm or authorizing deletion.
    app.enter({"construction": "external", "scratch-write-limit": "64KiB"})
    app.click("Rehearse replot")
    app.expect("Before you can replot")
    app.expect("--scratch-write-limit")
    assert source.is_file() and not list(farm.glob("*.gplot"))
    app.click("Edit request")
    app.enter({"construction": "auto", "scratch-write-limit": ""})
    app.click("Rehearse replot")
    app.expect("Authorize replot")
    assert source.is_file() and not list(farm.glob("*.gplot"))
    assert app.js("return !!document.querySelector('dialog button.warning:disabled')")
    app.js("document.querySelector('dialog .check input').click()")
    app.click("Authorize replot")
    app.expect("Open job", 90)
    assert not source.exists() and len(list(farm.glob("*.gplot"))) == 1
    app.click("Open job")
    app.expect("The migration is complete")
    app.click("Close dialog")
    app.click("Drives", "nav")
    app.expect("1 / 1 members")


def check_lending(app, directory, invitation, worker, pool):
    """Register a foreground CPU worker and check both directions over loopback."""
    with socket.socket() as server, socket.socket() as listener:
        server.bind(("127.0.0.1", 0))
        listener.bind(("127.0.0.1", 0))
        broker = f"127.0.0.1:{server.getsockname()[1]}"
        endpoint = f"127.0.0.1:{listener.getsockname()[1]}"

    app.action("compute broker")
    app.enter({"directory": directory, "listen": broker, "interface": "lo", "discovery": "off"})
    app.click("Continue")
    app.click("Start a broker")
    app.expect("Network-compute broker listening on " + broker)
    app.click("Close dialog")

    app.click("This device", "main")
    app.click("Choose limits & join", "main")
    app.expect("Volunteer pool")
    app.expect("Switchboard")
    app.expect("Find paid pools")
    app.disclose("More settings")
    app.enter({"directory": directory, "interface": "lo"})
    app.click("Find pools")
    app.expect("Search again")
    # Other active pools can be advertising on the same test host.
    assert app.js("""
        const rows = document.querySelectorAll('dialog form button.row[aria-pressed=false]');
        return [...rows].some(row => row.innerText.includes('Saved') && row.innerText.includes(arguments[0]))
            && !document.getElementById('field-pool').value;
    """, pool[:12])
    app.enter({"directory": worker, "listen": endpoint, "discovery": "off"})
    app.disclose("Enter a pool ID, address or invitation")
    app.enter({"invitation": invitation, "broker": broker})
    app.disclose("Resource limits")
    app.enter({"offer-backend": "cpu", "offer-cpus": 1, "offer-ram": "512M"})
    app.click("Continue")
    app.expect("This session only")
    assert app.js("""
        const review = document.querySelector('dialog dl.params');
        return review && ['Invitation', 'CPU threads', '512M', 'This session only']
            .every(item => review.innerText.includes(item));
    """)
    app.click("Start lending")
    app.expect("Registered with 1 broker")
    app.click("Close dialog")
    app.expect("Lending this computer")

    app.click("Check by address", "main")
    app.wait(lambda: app.js("return !!document.getElementById('field-broker')"))
    app.enter({"directory": directory, "broker": broker})
    app.click("Continue")
    app.expect("Registrations · 1")
    app.disclose("Registrations")
    app.expect(endpoint)
    app.click("Check return path")
    assert app.js("return document.getElementById('field-worker').value") == endpoint
    assert app.js("return document.getElementById('field-directory').value") == str(directory)
    app.click("Continue")
    app.expect("Connected brokers · 1 of 1")
    app.click("Close dialog")

    app.click("Stop this session", "main")
    app.expect("Stop this lending session")
    app.click("Stop lending")
    app.expect("Stopped")
    app.click("Start a broker", "main")
    app.click("Stop safely")
    app.expect("Stop safely?")
    app.click("Stop safely")
    app.expect("0 open")


def check_compute(app, binary, root):
    """Check enrollment, lending and revocation without installing a user service."""
    directory = root / "test pool"
    invitation = root / "worker.invite"

    def registry():
        output = subprocess.check_output([binary, "compute", "members", "--directory", directory, "--json"],
                                         timeout=20)
        return json.loads(output)

    def worker():
        current = registry()
        member, = [row for row in current["members"] if row["name"] == "spare machine"]
        assert member["node_id"] != current["node_id"]
        return member

    app.click("Workers", "nav")
    app.click("Add worker", "main")
    app.click("Set up before first fill", "main")
    app.wait(lambda: app.js("return !!document.getElementById('field-start')"))
    assert app.js("return document.getElementById('field-start').value === 'no'")
    assert app.js("return document.getElementById('field-broker-policy').value === 'approve'")
    app.enter({"directory": directory, "discovery": "off", "interface": "lo", "name": "test host"})
    app.click("Continue")
    app.click("Create a volunteer pool")
    app.expect("Created pool ")
    app.click("Close dialog")

    app.action("compute invite")
    app.enter({"directory": directory, "exportFile": invitation, "name": "spare machine"})
    app.click("Continue")
    app.click("Issue an invitation")
    app.expect("Created a private invitation")
    assert invitation.is_file()
    original = worker()
    assert not original["revoked"]
    app.click("Close dialog")
    pool = registry()["pool_id"]
    check_lending(app, directory, invitation, root / "temporary worker", pool)

    app.action("compute members")
    app.enter({"directory": directory})
    app.click("Continue")
    app.expect("Signed member list")
    app.click("Review revocation")
    app.wait(lambda: app.js("return !!document.getElementById('field-nodeId')"))
    assert app.js("return document.getElementById('field-nodeId').value") == original["node_id"]
    assert app.js("return document.getElementById('field-directory').value") == str(directory)
    app.click("Continue")
    app.wait(lambda: app.js("return !!document.querySelector('dialog button.warning:disabled')"))
    assert worker() == original
    app.js("document.querySelector('dialog .check input').click()")
    app.click("Revoke a membership")
    app.expect("Revoked member " + original["node_id"])
    assert worker() == {**original, "revoked": True}
    app.click("Close dialog")
    # Only a pool assigned to plotting belongs in Remove. An enrolled
    # pool becomes available to Add again once it has been removed.
    for action, confirm, result in (
        ("remove-pool", "Remove a pool from plotting", "Removed pool "),
        ("add-pool", "Use a pool for plotting", "Using pool "),
    ):
        app.action("compute plotting " + action)
        app.enter({"directory": directory})
        app.click("Find pools")
        app.expect("Search again")
        assert app.js("""
            const rows = [...document.querySelectorAll('dialog form button.row[aria-pressed=false]')]
                .filter(row => row.innerText.includes(arguments[0]));
            if (rows.length !== 1 || rows[0].disabled) return false;
            rows[0].click();
            return true;
        """, pool[:12])
        selected = app.js("return document.getElementById('field-poolId').value")
        assert selected == pool
        app.click("Continue")
        app.click(confirm)
        app.expect(result + pool)
        app.click("Close dialog")
    print("Volunteer pool setup, registration, return path, stop, revocation and plotting selection passed")


def check_phone(app):
    """Start a browser worker and control its check entirely inside the app."""
    with socket.socket() as available:
        available.bind(("127.0.0.1", 0))
        port = available.getsockname()[1]
    app.action("phone")
    app.enter({"address": "127.0.0.1", "port": port})
    app.click("Show QR code")
    app.click("Start phone session")
    app.expect("Waiting for a request from the phone.")

    origin = f"http://127.0.0.1:{port}"

    def request(path, token=None):
        connection = http.client.HTTPConnection("127.0.0.1", port, timeout=15)
        try:
            if path == "/state":
                connection.request("GET", path)
            else:
                headers = {"Content-Type": "application/octet-stream", "Origin": origin}
                if token:
                    headers["X-Lending"] = token
                connection.request("POST", path, b"", headers)
            response = connection.getresponse()
            assert response.status == 200, response.status
            return json.loads(response.read())
        finally:
            connection.close()

    state = request("/state")
    assert state["managed"] and state["url"].startswith(origin + "/")
    path = state["url"][len(origin):] + "lend/"
    token = request(path + "small")["token"]
    app.expect("Match the pool and request IDs")
    app.expect("Request " + request(path + "status", token)["request"])
    app.click("Approve")
    app.click("Run k18 check")
    app.expect("Plotting k18 on the phone")
    app.expect("0 of 3 members received")
    app.click("Cancel check")
    app.expect("Check cancelled")
    app.click("Disconnect browser")
    app.click("Stop safely")
    app.expect("Stop safely?")
    app.click("Stop safely")

    def closed():
        with socket.socket() as connection:
            connection.settimeout(1)
            return connection.connect_ex(("127.0.0.1", port)) != 0

    app.wait(closed)
    print("Phone approval, live plotting status, cancellation and shutdown passed")


def check_window_lifecycle(binaries, root):
    """Closing the window must leave the controller and its writer in place."""
    directory = root / "background fill"
    directory.mkdir()
    launcher = binaries / "xchplot2-gui"

    def snapshot():
        return json.loads(subprocess.check_output([binaries / "xchplot2-controller", "status"], timeout=10))

    with controller(binaries, root):
        with launch(launcher) as app:
            app.click("Settings", "body")
            app.click("Add or update shortcut", "main")
            backend = snapshot()["build"]["gpu_build"]
            shortcut = root / f"data/applications/xchplot2-{backend}.desktop"
            app.wait(shortcut.is_file)
            entry = shortcut.read_text(encoding="utf-8")
            assert "Terminal=false" in entry and str(launcher) in entry
            assert f"Name=xchplot2 ({backend.upper()})" in entry.splitlines()
            app.action("fill")
            app.enter({"folders": directory, "k": 18, "farmer-pk": FARMER, "pool-ph": POOL, "compute": "off",
                       "devices": "cpu", "max-groups": 3, "group-members": 1, "pace": "15s"})
            app.click("Review fill")
            app.expect("Start fill")
            confirm_system_drive(app)
            app.click("Start fill")
            app.wait(lambda: any(directory.glob("*.gplot")), timeout=60)
            writer, = [task for task in snapshot()["tasks"] if task["command"] == "fill"]
            assert writer["phase"] == "running"
        with launch(launcher) as app:
            # The live feed has labels, never the authority to change that drive.
            app.wait(lambda: app.js("""
                const bay = document.querySelector('[aria-label="Farm map"] button.bay');
                if (!bay || !bay.getAttribute('aria-label').includes('background fill')) return false;
                bay.click();
                return true;
            """))
            app.expect("Published groups")
            app.expect("This label is for monitoring")
            assert app.js("return !document.querySelector('dialog').innerText.includes('Pause drive')")
            app.click("Close dialog")
            # Check the live feed while the paced job is still running. Its
            # final farm summary can be correct even if the first reading stuck.
            app.wait(lambda: app.js("""
                const meter = document.querySelector('[aria-label="Published work"]');
                const percent = Number(meter?.getAttribute('aria-valuenow'));
                return percent > 50 && percent < 100;
            """), timeout=60)
            app.wait(lambda: len(list(directory.glob("*.gplot"))) == 3, timeout=75)
            app.wait(lambda: app.js("return document.body.innerText.toLowerCase().includes('fill complete')"))
            report = snapshot()
            finished, = [task for task in report["tasks"] if task["command"] == "fill"]
            assert finished["id"] == writer["id"] and finished["phase"] == "done"
            job, = report["farms"]
            assert job["summary"]["files"] == 3 and job["summary"]["members"] == 3
            assert job["summary"]["state"] == "complete"
            app.wait(lambda: app.js("""
                const bay = document.querySelector('[aria-label="Farm map"] button.bay');
                if (!bay || !bay.getAttribute('aria-label').includes('Complete')) return false;
                bay.click();
                return true;
            """))
            app.expect("Verify drive")
            app.click("Close dialog")
    print("Application menu, detached writer, window relaunch and completed farm passed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("package", type=Path)
    args = parser.parse_args()
    binaries = args.package.resolve() / "bin"
    with tempfile.TemporaryDirectory(prefix="xchplot2 GUI ") as work:
        root = Path(work)
        with controller(binaries, root), launch(binaries / "xchplot2-gui") as app:
            check_scope(binaries / "xchplot2", root)
            build = json.loads(subprocess.check_output([binaries / "xchplot2", "--version", "--json"], timeout=10))
            assert build["group_commands"]
            check_farm_invitation(app)
            check_new_farm(app)
            check_catalog(app, build)
            check_compute(app, binaries / "xchplot2", root)
            check_fill(app, root / "plots")
            check_replot(app, root)
            check_phone(app)
        print("Drive review, live progress, scoped controls, fill, replot and saved jobs passed")
        session = root / "second install"
        session.mkdir()
        check_window_lifecycle(binaries, session)


if __name__ == "__main__":
    main()
