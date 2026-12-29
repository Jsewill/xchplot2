#!/usr/bin/env python3
"""Check the packaged controller's HTTPS viewer and operator in WebKit MiniBrowser on Linux."""

import argparse
from contextlib import contextmanager, suppress
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import tempfile
import time
from urllib.parse import urlsplit

from group_fixtures import FARMER, POOL
from gui import Window, check_scope, confirm_system_drive, controller, launch


class Browser(Window):
    def __init__(self, port):
        self.port = port
        self.session = ""
        # Only this disposable MiniBrowser session accepts the loopback test certificate.
        options = {"browserName": "MiniBrowser", "acceptInsecureCerts": True}
        response = self.call("POST", "/session", {"capabilities": {"alwaysMatch": options}})
        self.session = "/session/" + response["sessionId"]

    def request_access(self, link, role, same_tab):
        url = urlsplit(link)
        page = url._replace(fragment="").geturl()
        if not url.port or page != f"https://127.0.0.1:{url.port}/" or not url.fragment.startswith("pair="):
            raise AssertionError("Expected a loopback HTTPS invitation")
        try:
            if same_tab:
                # Only the fragment changes. A full page load would hide a missing hashchange listener.
                assert self.js("return location.href") == page
                self.js("window.samePage = true; location.hash = arguments[0]", url.fragment)
            else:
                self.call("POST", "/url", {"url": link})
            self.expect("Name this device")
            self.expect("Private invitation received")
            assert self.js("return !location.hash && !window.__TAURI_INTERNALS__")
            if same_tab:
                assert self.js("return window.samePage")
                self.click("Review or change")
                assert self.js("return document.getElementById('invitation').value === arguments[0]", link)
            assert self.js("return document.querySelector('input[name=access]:checked').value") == "viewer"
            self.js("""
                const field = document.getElementById('name');
                field.value = 'Example tablet';
                field.dispatchEvent(new Event('input', {bubbles:true}));
            """)
            if role == "operator":
                self.js("document.querySelector('input[value=operator]').click()")
            self.click("Request access")
            self.expect("Match this request")
        except AssertionError:
            # WebDriver errors and the invitation form can contain the private link.
            raise AssertionError(f"Could not request {role} access") from None


@contextmanager
def browser():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    driver = subprocess.Popen(["WebKitWebDriver", "--host=127.0.0.1", f"--port={port}"],
                              start_new_session=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        deadline = time.monotonic() + 10
        while driver.poll() is None:
            try:
                app = Browser(port)
                break
            except ConnectionRefusedError:
                if time.monotonic() >= deadline:
                    raise
                time.sleep(0.1)
        else:
            raise RuntimeError("The browser driver stopped")
        try:
            yield app
        finally:
            app.call("DELETE", "")
    finally:
        driver.terminate()
        driver.wait(timeout=10)
        # Let WebKit finish writing its temporary profile before removing it.
        with suppress(ProcessLookupError):
            deadline = time.monotonic() + 5
            while time.monotonic() < deadline:
                os.killpg(driver.pid, 0)
                time.sleep(0.05)
            os.killpg(driver.pid, signal.SIGTERM)


def approve(app, cli, role):
    request, = json.loads(cli("access"))["devices"]
    assert request["name"] == "Example tablet" and request["role"] == role and not request["approved"]
    app.expect(request["id"])
    assert not app.js("return !!document.querySelector('[aria-label=\"Shared job map\"]')")
    assert not app.js("return !!document.querySelector('.remote-status')")
    cli("approve", request["id"], *(["--operator"] if role == "operator" else []))
    return request["id"]


def check_summary(app, role, job, farm):
    app.expect("Viewing only" if role == "viewer" else "Pause")
    app.expect("Practice farm")
    app.expect("4 members")
    app.expect("Active")
    assert app.js("""
        return Promise.all(['900 16px Barlow', '400 16px "Fira Mono"'].map(async font => {
            const faces = await document.fonts.load(font);
            return faces.length > 0 && faces.every(face => face.status === 'loaded');
        })).then(results => results.every(Boolean));
    """), "The paired view must serve its own fonts"
    app.click("Drive totals", "main")
    app.expect("Drive names and locations stay on the plotting computer")
    app.click("Plotter totals", "main")
    app.expect("groups published")
    app.click("Compute totals", "main")
    app.expect("Check Workers on the plotting computer")
    app.click("Compute totals", "main")
    buttons = app.js("return Array.from(document.querySelectorAll('.remote-status button'), b => b.innerText.trim())")
    assert buttons == ([] if role == "viewer" else ["Pause", "Drain", "Resume"])
    assert app.js("return arguments[0].every(s => !document.body.innerText.includes(s))",
                  [job, farm.name, str(farm.parent)])


def revoke(app, cli, device):
    cli("revoke", device)
    app.expect("Access ended")
    assert not app.js("return !!document.querySelector('[aria-label=\"Shared job map\"]')")
    assert not app.js("return !!document.querySelector('.remote-status')")
    assert not json.loads(cli("access"))["devices"]


def prepare(owner, folder, cert, key):
    folder.mkdir()
    owner.action("fill")
    owner.enter({"folders": folder, "k": 18, "farmer-pk": FARMER, "pool-ph": POOL,
                 "compute": "off", "devices": "cpu", "max-groups": 1, "group-members": 2})
    owner.click("Review fill")
    owner.expect("Allow a paired operator to start this fill once")
    owner.js("document.querySelector('dialog .check input').click()")
    confirm_system_drive(owner)
    owner.click("Prepare for one start")
    owner.click("Connect operator")
    owner.expect("Also allow web browsers")
    owner.disclose("Need the Android app?")
    owner.wait(lambda: owner.js("""
        const code = document.querySelector('dialog img[alt="Download the Android farm app from GitHub"]');
        return code && code.complete && code.naturalWidth > 0;
    """))
    assert not owner.js("return !!document.querySelector('dialog textarea[readonly]')")
    owner.js("document.querySelector('dialog .check input').click()")
    owner.expect("TLS key file")
    owner.js("""
        for (const [name, value] of Object.entries(arguments[0])) {
            const field = document.getElementById(name);
            field.value = value;
            field.dispatchEvent(new Event('input', {bubbles:true}));
        }
    """, {"local-address": "127.0.0.1:0", "cert": str(cert), "key": str(key)})
    owner.click("Create invitation")
    owner.expect("Copy invitation")
    owner.disclose("Can’t connect?")
    owner.expect("Only this computer can reach that address.")
    return owner.js("return document.querySelector('dialog textarea[readonly]').value")


def check_start(binaries, cli, folder, cert, key, replace):
    # An owner must be able to close the native window without starting the job.
    with launch(binaries / "xchplot2-gui") as owner:
        link = prepare(owner, folder, cert, key)
    access = json.loads(cli("access"))
    assert access["prepared"] and access["web"]

    def phase():
        return next(t["phase"] for t in json.loads(cli("status"))["tasks"] if t["id"] == access["scope"])

    with browser() as app:
        app.request_access(link, "operator", same_tab=False)
        operator = approve(app, cli, "operator")
        app.click("Start approved fill", "body")
        app.expect("One owner-approved fill")
        assert phase() == "ready" and not list(folder.iterdir())
        if replace:
            offline = folder.rename(folder.with_name("original drive"))
            folder.mkdir()
        app.click("Start on New fill")
        outcome = "Needs attention" if replace else "Complete"
        app.expect(outcome, 60)
        assert phase() == ("failed" if replace else "done")
        if replace:
            assert not list(offline.iterdir()) and not list(folder.iterdir())
        else:
            assert len(list(folder.glob("*.gplot"))) == 1
        app.call("POST", "/refresh", {})
        app.expect(outcome)
        assert not app.js("return document.body.innerText.includes('Start approved fill')")
        revoke(app, cli, operator)
    cli("private")


def exercise(binaries, root):
    def cli(*args):
        return subprocess.check_output([binaries / "xchplot2-controller", *args], text=True, timeout=15).strip()

    key, cert = root / "key.pem", root / "cert.pem"
    subprocess.run(["openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-days", "1",
                    "-subj", "/CN=127.0.0.1", "-addext", "subjectAltName=IP:127.0.0.1", "-keyout", key,
                    "-out", cert], check=True, stderr=subprocess.DEVNULL, timeout=15)
    engine = binaries / "xchplot2"
    check_scope(engine, root)
    farm = root / "swap a drive"
    job = cli("open", farm).split()[-1]
    link = cli("share", job, "Practice farm", "127.0.0.1:0", "--web", cert, key)
    with browser() as app:
        app.request_access(link, "viewer", same_tab=False)
        viewer = approve(app, cli, "viewer")
        check_summary(app, "viewer", job, farm)
        app.call("POST", "/refresh", {})
        check_summary(app, "viewer", job, farm)
        revoke(app, cli, viewer)
        app.call("POST", "/refresh", {})
        app.expect("Access ended")
        app.request_access(cli("invite"), "operator", same_tab=True)
        operator = approve(app, cli, "operator")
        check_summary(app, "operator", job, farm)
        # Lose the reply to a real pause and interrupt the receipt lookup too.
        # The event stream must reconcile it without replaying the original action.
        app.js("""
            const fetch = window.fetch.bind(window);
            window.deliveries = {writes: 0, reads: 0, connected: false};
            window.fetch = async (path, options) => {
                if (path === '/api/action') {
                    const kind = JSON.parse(options.body).kind;
                    if (kind === 'control') {
                        deliveries.writes++;
                        await fetch(path, options);
                        throw Error('Interrupted reply');
                    }
                    if (kind === 'outcome') {
                        deliveries.reads++;
                        if (!deliveries.connected) throw Error('Reconnecting');
                    }
                }
                return fetch(path, options);
            };
        """)
        app.click("Pause", "body")
        app.click("Pause on Practice farm")
        app.expect("Checking your last request")
        assert app.js("return !document.querySelector('.remote-status button:enabled')")
        app.js("deliveries.connected = true")
        app.wait(lambda: app.js("return deliveries.reads > 1 && !document.body.innerText.includes('Checking your last request')"))
        app.expect("Paused")
        assert app.js("return deliveries.writes") == 1
        status = json.loads(subprocess.check_output([engine, "status", farm, "--json"], timeout=15))
        assert status["job_id"] == job and status["control"] == "paused"
        revoke(app, cli, operator)
    cli("private")
    check_start(binaries, cli, root / "replacement drive", cert, key, replace=True)
    check_start(binaries, cli, root / "new drive", cert, key, replace=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("package", type=Path)
    args = parser.parse_args()
    binaries = args.package.resolve() / "bin"
    with tempfile.TemporaryDirectory(prefix="xchplot2 access ") as work:
        root = Path(work)
        with controller(binaries, root):
            exercise(binaries, root)
    print("Browser pairing, viewer reload, operator pause, one-time starts and revocation passed over loopback HTTPS")


if __name__ == "__main__":
    main()
