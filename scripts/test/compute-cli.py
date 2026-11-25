#!/usr/bin/env python3
"""Installed compute membership, live control and user-service integration."""

import argparse
import importlib.util
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time
import xml.etree.ElementTree as ET


sys.dont_write_bytecode = True
spec = importlib.util.spec_from_file_location("group_pool_test", Path(__file__).with_name("group-pool-test.py"))
pool = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pool)


def check(binary, root, service_manager=False):
    services = []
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
        assert result.returncode == code, (args, result.returncode, result.stdout, result.stderr)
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

    def launch(name, *args, env=None):
        process = pool.Process(command(name, *args), root / f"{name}-{len(services)}.log", extra_env=env)
        services.append(process)
        return process

    def start(name, *args, port):
        process = launch(name, *args)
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

        def open_terminal():
            master, terminal = pty.openpty()
            fcntl.ioctl(terminal, termios.TIOCSWINSZ, struct.pack("HHHH", 24, 100, 0, 0))
            return master, terminal

        def foreground():
            os.setsid()
            fcntl.ioctl(0, termios.TIOCSCTTY, 0)

        def screen(master, *markers):
            received = bytearray()
            deadline = time.monotonic() + 20
            while not all(marker in received for marker in markers):
                left = deadline - time.monotonic()
                assert left > 0 and select.select([master], [], [], left)[0], (markers, bytes(received[-1500:]))
                received.extend(os.read(master, 8192))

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
        for name in ("setup", "members", "revoke", "renew-request", "renew-sign", "renew-import", "policy-export", "policy-import",
                     "discover", "approve", "deny", "status", "pause", "drain", "resume", "service", "firewall"):
            assert "Usage:" in run("authority", name, "--help").stdout
        for name, advanced in (("worker", "--max-task-bytes"), ("broker", "--max-tasks")):
            common = run("authority", name, "--help").stdout
            detailed = run("authority", name, "--help-all").stdout
            assert "--verbose" in common and advanced not in common and advanced in detailed
        assert not status("authority")["configured"]
        initialized = run("authority", "init", "--name", "authority", "--quiet")
        assert "Created pool" in initialized.stdout and "Plot, fill" not in initialized.stdout
        original_node = status("authority")["node_id"]
        assert "Shared compute is configured" in run("authority", "setup", "--broker", "auto", "--quiet").stdout
        assert status("authority")["node_id"] == original_node
        run("authority", "setup", "--backend", "invalid", code=1)
        assert status("authority")["node_id"] == original_node
        directories["setup-plotter"] = root / "setup-plotter"
        run("setup-plotter", "setup", "--name", "new-plotter", "--cpus", 1, "--host-bytes", "512M", "--backend", "cpu", "--broker", "auto")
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
        for invalid in ("10.0.0.1/33", "2001:db8::/129", "peer.example", "10.0.0.1;echo bad", "fe80::1%eth0"):
            assert not run("setup-plotter", "firewall", "--firewall", "ufw", "--from", invalid, code=1).stdout
        assert not run("setup-plotter", "firewall", "--firewall", "firewalld", "--from", "10.0.0.1", code=1).stdout
        for setting, value in (("--broker-port", 0), ("--worker-port", 65536), ("--worker-port", 18444)):
            run("setup-plotter", "configure", setting, value, code=1)
        assert (directories["setup-plotter"] / "profile").read_bytes() == before
        print("PASS source-scoped literal firewall commands, IPv6, input rejection and read-only rendering", flush=True)
        for name in ("worker", "owner"):
            invitation = root / (name + ".invite")
            run("authority", "invite", invitation, "--name", name)
            if name == "owner":
                run(name, "join", invitation)
            else:
                port = pool.port()
                new = start(name, "worker", "--join", invitation, "--backend", "cpu", "--cpus", 1,
                            "--host-bytes", "512M", "--listen", f"127.0.0.1:{port}", "--discovery", "off",
                            "--broker", f"127.0.0.1:{pool.port()}", port=port)
                new.stop()
        refused = run("worker", "worker", "--join", root / "owner.invite", code=1)
        assert "differs from this machine's saved compute enrollment" in refused.stderr
        broker_port, worker_port = pool.port(), pool.port()
        broker_address, worker_address = f"127.0.0.1:{broker_port}", f"127.0.0.1:{worker_port}"
        for name in ("authority", "worker", "owner"):
            run(name, "configure", "--discovery", "off", "--broker", broker_address,
                "--backend", "cpu", "--cpus", 2, "--host-bytes", "1G", "--max-brokers", 32,
                "--broker-port", broker_port, "--interface", "lo")
        run("worker", "configure", "--worker-port", worker_port)
        assert not run("authority", "firewall", "--firewall", "ufw", "--role", "worker", "--from", "127.0.0.1", code=1).stdout
        config = root / "verbose.toml"
        config.write_text("[defaults]\nverbose=true\nquiet=false\n", encoding="utf-8")
        assert "Usage:" in run("authority", "service", "--help", config=config).stdout
        common = run("authority", "status").stdout
        detailed = run("authority", "status", config=config).stdout
        assert "Machine: authority" in common and "Node:" not in common and "Offered defaults:" not in common
        assert "Node:" in detailed and "Certificate expires:" in detailed and "Offered defaults:" in detailed
        assert run("authority", "status", "--no-verbose", config=config).stdout == common
        quiet = run("authority", "status", "--no-verbose", "-q", config=config).stdout
        assert "No authenticated live services" in quiet and "Machine:" not in quiet
        run("authority", "status", "-q", config=config, code=1)
        assert status("authority") == json.loads(run("authority", "status", "--json", config=config).stdout)
        assert run("authority", "status", "--json", "--no-json").stdout == common
        roster = run("authority", "members").stdout
        assert " active authority" in roster and "Policy generation:" not in roster
        assert run("authority", "members", "-q").stdout == roster
        assert "Policy generation:" in run("authority", "members", config=config).stdout
        print("PASS concise/verbose/quiet output, configuration overrides and invariant JSON status", flush=True)
        worker_args = ("worker", "--slots", 1, "--generation-threads", 1,
                       "--max-frame-bytes", "64K", "--max-task-bytes", "16M", "--quiet", "--no-quiet")
        worker = start("worker", *worker_args, "--join", root / "worker.invite", port=worker_port)
        until(lambda: "Waiting for an authenticated broker connection." in worker.log.read_text(encoding="utf-8"))
        broker = start("authority", "broker", "--worker-ms", 3000, "--pairing", "on",
                       "--lease-ms", 3000, "--verbose", "--no-verbose", port=broker_port)
        policies = ("open", "approve", "code", "invite")
        saved = status("authority")["defaults"]
        assert saved["broker_policy"] == saved["join_policy"] == "open"
        directories["open-helper"] = root / "open-helper"
        helper_port = pool.port()
        auto_helper = start("open-helper", "worker", "--broker", broker_address, "--listen", f"127.0.0.1:{helper_port}",
                            "--backend", "cpu", "--cpus", 1, "--host-bytes", "512M", "--discovery", "off", port=helper_port)
        node = status("open-helper")["node_id"]
        until(lambda: any(w["node_id"] == node for w in status("authority")["workers"]))
        assert "Pairing code:" not in auto_helper.log.read_text()
        auto_helper.stop()
        for broker_mode in policies:
            if broker_mode != "open":
                run("authority", "configure", "--broker-policy", broker_mode)
            for join_mode in policies:
                name = f"{broker_mode}-{join_mode}"
                directories[name] = root / name
                mode = max((broker_mode, join_mode), key=policies.index)
                args = ["join", "--name", name, "--broker", broker_address]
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
        run("private-only", "join", private_invite, "--join-policy", "invite")
        assert status("private-only")["defaults"]["join_policy"] == "invite"
        run("authority", "configure", "--broker-policy", "open")
        print("PASS open defaults and all broker/join policy combinations on a running broker", flush=True)
        until(lambda: "accepting plotting work." in worker.log.read_text(encoding="utf-8"))
        live = until(lambda: (value if (value := status("owner", "--worker", worker_address))["workers"] else None))
        worker_node = live["workers"][0]["node_id"]
        assert live["workers"][0]["broker_limit"] == 32
        common = run("owner", "status", "--worker", worker_address).stdout
        detailed = run("owner", "status", "--worker", worker_address, "-v").stdout
        quiet = run("owner", "status", "--worker", worker_address, "-q").stdout
        assert "Worker " + worker_address in common and "host bytes" not in common
        assert "host bytes" in detailed and "Brokers:" in detailed
        assert "Worker " + worker_address in quiet and "Machine:" not in quiet
        run("owner", "pause", "--worker", worker_address, code=1)
        paused = json.loads(run("worker", "pause", "--worker", worker_address, "--json").stdout)
        assert paused["changed"] == 1 and paused["workers"][0]["admission"] == "paused"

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
        assert any(job["state"] == "queued" and job["waiting"] == "worker_paused" for job in jobs), jobs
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
        run("second", "init", "--name", "second")
        second_port, second_worker = pool.port(), pool.port()
        second_address = f"127.0.0.1:{second_port}"
        run("second", "configure", "--broker", second_address, "--interface", "lo", "--discovery", "on")
        relay_invite = root / "relay.invite"
        run("second", "invite", relay_invite, "--name", "relay")
        run("relay", "join", relay_invite, "--broker", second_address, "--interface", "lo")
        second_broker = start("relay", "broker", "--listen", second_address, port=second_port)
        second_pool = status("second", "--broker", second_address)["pool_id"]
        def advertised():
            result = run("visitor", "discover", "--interface", "lo", "--timeout-ms", 1500, "--json")
            return next((p for p in json.loads(result.stdout)["pools"] if p["pool_id"] == second_pool), None)
        assert any(b["pairing"] and b["broker_policy"] == "open" for b in until(advertised)["brokers"]) and not directories["visitor"].exists()
        issuer_port = pool.port()
        signer = start("second", "broker", "--listen", f"127.0.0.1:{issuer_port}", port=issuer_port)
        directories["relayed-open"] = root / "relayed-open"
        run("relayed-open", "join", "--broker", second_address)
        assert status("relayed-open")["pool_id"] == second_pool
        directories["discovered-open"] = root / "discovered-open"
        port = pool.port()
        discovered = start("discovered-open", "worker", "--interface", "lo", "--backend", "cpu", "--host-bytes", "512M",
                           "--cpus", 1, "--listen", f"127.0.0.1:{port}", port=port)
        assert status("discovered-open")["pool_id"] == second_pool and "Pairing code:" not in discovered.log.read_text()
        discovered.stop()
        run("second", "configure", "--broker-policy", "code")
        directories["relayed-code"] = root / "relayed-code"
        guarded = launch("relayed-code", "join", "--name", "guarded", "--broker", second_address)
        code = pairing(guarded, "second", second_address, "guarded", "plotter")
        run("second", "approve", code, "--broker", second_address)
        guarded.finish(timeout=15)
        run("second", "configure", "--broker-policy", "invite")
        directories["relayed-invite"] = root / "relayed-invite"
        assert "invitation" in run("relayed-invite", "join", "--broker", second_address, code=1).stderr
        assert not directories["relayed-invite"].exists()
        run("second", "configure", "--broker-policy", "open")
        signer.stop()
        run("relay", "configure", "--broker-policy", "code")
        extra_port = pool.port()
        announcement = start("authority", "broker", "--discovery", "on", "--interface", "lo",
                             "--listen", f"127.0.0.1:{extra_port}", port=extra_port)
        choices = run("visitor", "join", "--interface", "lo", code=1)
        assert "--pool ID" in choices.stderr and second_pool[:12] in choices.stderr and not directories["visitor"].exists(), choices
        first_pool = status("authority", "--broker", broker_address)["pool_id"]
        def listed():
            result = run("visitor", "worker", "--list-pools", "--interface", "lo", "--json", "--timeout-ms", 1500)
            rows = {p["pool_id"]: p for p in json.loads(result.stdout)["pools"]}
            return rows if first_pool in rows and second_pool in rows else None
        rows = until(listed)
        assert all(rows[i]["advertised"] and rows[i]["selectable"] and not rows[i]["enrolled"] for i in (first_pool, second_pool))
        assert "interactive terminal" in run("visitor", "worker", "--tui", "--interface", "lo", code=1).stderr
        assert not directories["visitor"].exists()
        if sys.platform == "linux":
            for action in ("discover", "cancel", "worker", "departure"):
                directories["picker"] = root / ("picker-" + action)
                port = pool.port()
                args = {"discover": ["discover"], "departure": ["discover"], "cancel": ["setup", "--role", "worker"],
                        "worker": ["worker", "--backend", "cpu", "--cpus", 1, "--host-bytes", "512M", "--listen", f"127.0.0.1:{port}"]}[action]
                master, terminal = open_terminal()
                picker = subprocess.Popen(command("picker", *args, "--tui", "--interface", "lo"), stdin=terminal,
                                          stderr=terminal, stdout=subprocess.PIPE, env={**os.environ, "TERM": "xterm"}, preexec_fn=foreground)
                try:
                    screen(master, first_pool[:12].encode(), second_pool[:12].encode())
                    if action == "cancel":
                        os.write(master, b"\x1b")
                        assert picker.wait(timeout=5) == 1 and not directories["picker"].exists()
                        continue
                    target = second_pool if action == "discover" else first_pool
                    os.write(master, b"\x1b[A" if target == min(first_pool, second_pool) else b"\x1b[B")
                    screen(master, target.encode())
                    if action == "departure":
                        announcement.stop()
                        screen(master, b"The selected pool disappeared")
                        os.write(master, b"\r")
                        screen(master, b"The selected pool disappeared")
                        os.write(master, b"\x1b[B")
                        target = second_pool
                        screen(master, target.encode())
                    os.write(master, b"\r")
                    if action in ("discover", "departure"):
                        assert picker.communicate(timeout=5) == (target.encode() + b"\n", None)
                        assert picker.returncode == 0 and not directories["picker"].exists()
                    else:
                        def selected_worker():
                            if not (directories["picker"] / "profile").exists():
                                return None
                            snapshot = status("picker", "--worker", f"127.0.0.1:{port}")
                            return snapshot if snapshot["workers"] and snapshot["workers"][0]["healthy_brokers"] else None
                        assert until(selected_worker)["pool_id"] == target
                finally:
                    if picker.poll() is None:
                        picker.terminate()
                        picker.wait(timeout=10)
                    picker.stdout.close()
                    os.close(master)
                    os.close(terminal)
        denied = launch("visitor", "join", "--name", "visitor", "--interface", "lo", "--pool", second_pool[:12])
        code = pairing(denied, "second", second_address, "visitor", "plotter")
        denied.stop()
        announcement.stop()
        denied = launch("visitor", "join", "--name", "visitor", "--broker", second_address)
        assert pairing(denied, "second", second_address, "visitor", "plotter") == code
        run("relay", "approve", code, "--broker", second_address, code=1)
        item, = json.loads(run("second", "approve", "--broker", second_address, "--json").stdout)["pending"]
        run("second", "approve", item["request"], "--broker", second_address, code=1)
        run("second", "deny", item["request"], "--broker", second_address)
        assert "declined" in denied.finish(code=1) and not directories["visitor"].exists()
        worker_options = ("worker", "--backend", "cpu", "--host-bytes", "512M", "--cpus", 1,
                          "--listen", f"127.0.0.1:{second_worker}", "--name", "fresh", "--interface", "lo")
        helper = launch("fresh", *worker_options)
        code = pairing(helper, "second", second_address, "fresh", "worker")
        assert not directories["fresh"].exists()
        run("second", "approve", code.lower().replace("-", ""))
        pool.wait_listener(helper, second_worker)
        helper.stop()
        helper = start("fresh", *worker_options, port=second_worker)
        assert "Pairing code:" not in helper.log.read_text()
        until(lambda: status("second", "--broker", second_address)["workers"])
        fitted = status("fresh", "--worker", f"127.0.0.1:{second_worker}")["workers"][0]
        assert 0 < fitted["broker_limit"] < 128, fitted
        first_invite = root / "first-fill.invite"
        run("authority", "invite", first_invite, "--name", "fill-owner")
        run("fill-owner", "join", first_invite, "--broker", broker_address)
        run("fill-owner", "configure", "--discovery", "off")
        primary = status("fill-owner")
        run("worker", "pause", "--worker", worker_address)
        destination = root / "two-pool-fill"
        destination.mkdir()
        def fill_command(destination, owner):
            return [binary, "fill", destination, "-k", "18", "--group-members", "2", "--max-groups", "1",
                    "--max-total-members", "2", "--capacity-bytes", "32M", "--leave-free", "0",
                    "-f", pool.FARMER, "--pool-ph", pool.POOL, "-S", pool.SEED, "--devices", "cpu",
                    "--compute-directory", directories[owner], "--compute-local", "off", "-M", "512M",
                    "--window-bytes", "64K", "--checkpoint-bytes", "64K", "--json", "--config", os.devnull]
        fill = pool.Process([*fill_command(destination, "fill-owner"), "--quiet"], root / "two-pool-fill.log")
        services.append(fill)
        until(queued_jobs)
        joining = launch("fill-owner", "join", "--name", "fill-owner", "--broker", second_address)
        code = pairing(joining, "second", second_address, "fill-owner", "plotter")
        run("second", "approve", code, "--broker", second_address)
        joining.finish()
        run("fill-owner", "join", "--broker", second_address)
        combined = status("fill-owner")
        assert combined["node_id"] == primary["node_id"] and [p["pool_id"] for p in combined["additional_pools"]] == [second_pool]
        assert {b["pool_id"] for b in combined["brokers"]} == {primary["pool_id"], second_pool}, combined
        assert {w["pool_id"] for w in combined["workers"]} == {primary["pool_id"], second_pool}, combined
        reports = [json.loads(line) for line in fill.finish(timeout=180).splitlines() if line.startswith("{")]
        report, = [r for r in reports if "pool_packed_members" in r]
        assert report["pool_packed_members"] + report["pool_contribution_members"] >= 2, report
        assert report["pool_local_fallbacks"] == report["pool_local_direct_tasks"] == 0, report
        assert status("worker", "--worker", worker_address)["workers"][0]["admission"] == "paused"
        path, = destination.glob("*.gplot")
        proof = pool.run([binary, "verify", path, "--full", "--trials", 100, "--config", os.devnull])
        assert re.search(r"[1-9]\d* full proofs validated", (proof.stdout + proof.stderr).lower()), proof
        helper.stop()
        print("PASS LAN pool choice, relayed approval, decline and retry, reconnect and adding a second pool to a queued fill with full proofs", flush=True)

        if sys.platform == "linux":
            run("authority", "configure", "--discovery", "on")
            destination = root / "dashboard-fill"
            destination.mkdir()
            master, terminal = open_terminal()
            with (root / "dashboard-fill.jsonl").open("w+") as output:
                dashboard = subprocess.Popen([*fill_command(destination, "authority"), "--tui"], stdin=terminal, stderr=terminal,
                                            stdout=output, env={**os.environ, "TERM": "xterm"}, preexec_fn=foreground)
                try:
                    until(queued_jobs)
                    directories["tui-helper"] = root / "tui-helper"
                    port = pool.port()
                    os.write(master, b"a")
                    screen(master, b"Broker enrollment: open")
                    os.write(master, b"b")
                    screen(master, b"Choose a pool for the helper", second_pool[:12].encode())
                    os.write(master, b"\r")
                    screen(master, b"xchplot2 compute worker --pool", second_pool.encode())
                    os.write(master, b"\r")
                    screen(master, b"Broker enrollment: open")
                    os.write(master, b"p")
                    screen(master, b"Choose the minimum")
                    os.write(master, b"a")
                    screen(master, b"Broker enrollment: approve")
                    directories["tui-plotter"] = root / "tui-plotter"
                    joining = launch("tui-plotter", "join", "--name", "dashboard-plotter", "--broker", broker_address)
                    screen(master, b"dashboard-plotter")
                    os.write(master, b"\r")
                    screen(master, b"Approve this machine?")
                    os.write(master, b"y")
                    joining.finish(timeout=15)
                    os.write(master, b"p")
                    screen(master, b"Choose the minimum")
                    os.write(master, b"c")
                    screen(master, b"Broker enrollment: code")
                    assert status("authority")["defaults"]["broker_policy"] == "code"
                    os.write(master, b"a")
                    helper = launch("tui-helper", "worker", "--broker", broker_address, "--name", "dashboard-helper",
                                    "--backend", "cpu", "--cpus", 1, "--host-bytes", "512M", "--listen", f"127.0.0.1:{port}", "--discovery", "off")
                    code = pairing(helper, "authority", broker_address, "dashboard-helper", "worker")
                    screen(master, b"pending compute pairing")
                    os.write(master, b"a")
                    screen(master, b"dashboard-helper")
                    os.write(master, b"\r")
                    screen(master, b"Enter the pairing code")
                    os.write(master, code.encode() + b"\r")
                    pool.wait_listener(helper, port)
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
                    helper.stop()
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
        before = live["workers"][0]["identity"]
        request, replacement = root / "renew.request", root / "renew.response"
        run("worker", "renew-request", request)
        run("authority", "renew-sign", request, replacement)
        run("worker", "renew-import", replacement)
        worker.stop()
        worker = start("worker", *worker_args, "--join", root / "worker.invite", port=worker_port)
        renewed = until(lambda: (value if (value := status("worker", "--worker", worker_address))["workers"] else None))
        assert renewed["workers"][0]["node_id"] == worker_node
        assert renewed["workers"][0]["identity"] != before
        # A second service for the renewed stable identity cannot offer capacity.
        result = subprocess.run(command("worker", "worker", "--listen", f"127.0.0.1:{pool.port()}"),
                                capture_output=True, text=True, encoding="utf-8", timeout=15)
        assert result.returncode != 0 and "already offers" in result.stderr, result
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
            assert "compute worker --directory" in arguments and str(directories["authority"]) in arguments
            assert task.findtext("t:Principals/t:Principal/t:LogonType", namespaces=ns) == "InteractiveToken"
            assert task.findtext("t:Principals/t:Principal/t:RunLevel", namespaces=ns) == "LeastPrivilege"
            assert task.findtext("t:Settings/t:ExecutionTimeLimit", namespaces=ns) == "PT0S"
            assert 1 <= int(task.findtext("t:Settings/t:RestartOnFailure/t:Count", namespaces=ns)) <= 255
            print("PASS Windows task XML, Unicode executable/membership arguments and user context", flush=True)
            if service_manager:
                managed_service()
                broker.stop()
                try:
                    run("authority", "service", "install", "--role", "broker")
                    until(lambda: status("owner")["brokers"])
                    run("authority", "service", "restart", "--role", "broker")
                    assert until(lambda: status("owner")["brokers"])[0]["authenticated"]
                finally:
                    run("authority", "service", "remove", "--role", "broker")
                print("PASS native broker service restart and authenticated reconnect", flush=True)
            return

        # Exercise real publication/removal and exact manager argv without changing
        # the invoking user's systemd state. A generated unit is also printable.
        environment = dict(os.environ)
        environment["XDG_CONFIG_HOME"] = str(root / "user config with % and $ characters")
        fake = root / "manager-bin"
        fake.mkdir()
        calls = root / "manager.jsonl"
        manager = fake / "systemctl"
        manager.write_text("#!" + sys.executable + "\nimport json, sys\nfrom pathlib import Path\n"
                           f"with Path({str(calls)!r}).open('a') as out: out.write(json.dumps(sys.argv[1:]) + '\\n')\n")
        manager.chmod(0o700)
        environment["PATH"] = str(fake) + os.pathsep + environment["PATH"]
        printed = run("authority", "service", "print", env=environment).stdout
        assert "Type=exec" in printed and "Restart=on-failure" in printed and " compute worker " in printed
        assert run("authority", "service", "print", "-q", env=environment).stdout == printed
        assert run("authority", "service", "print", env=environment, config=config).stdout == printed
        assert not calls.exists()
        run("authority", "service", "install", env=environment)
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
        run("setup-plotter", "setup", "--cpus", 2, env=environment)
        assert status("setup-plotter")["defaults"]["broker"] == "auto"
        assert not list(units[0].parent.glob("*-broker-*.service"))
        directories["setup-broker"] = root / "setup-broker"
        run("setup-broker", "setup", "--broker-port", 23456, "--worker-port", 23457, env=environment)
        plotter = status("setup-broker")
        assert plotter["defaults"]["broker"] == "127.0.0.1:23456"
        assert plotter["defaults"]["broker_port"] == 23456 and plotter["defaults"]["worker_port"] == 23457
        broker_units = [path for path in units[0].parent.glob("*.service") if "-broker-" in path.name]
        assert len(broker_units) == 1 and " compute broker " in broker_units[0].read_text()
        run("setup-broker", "configure", "--broker-port", 23458)
        assert status("setup-broker")["defaults"]["broker"] == "127.0.0.1:23458"
        run("setup-broker", "service", "remove", "--role", "broker", env=environment)
        assert not broker_units[0].exists()
        directories["setup-worker"] = root / "setup-worker"
        invitation = root / "setup-worker.invite"
        run("authority", "invite", invitation, "--name", "setup-worker")
        run("setup-worker", "setup", invitation, "--backend", "cpu", "--cpus", 1, "--host-bytes", "512M",
            "--discovery", "off", env=environment)
        helper = status("setup-worker")
        previous_calls = len(calls.read_text().splitlines())
        run("setup-worker", "setup", invitation, "--cpus", 1, env=environment)
        repeated = [json.loads(line) for line in calls.read_text().splitlines()[previous_calls:]]
        assert not any("restart" in action for action in repeated)
        previous_calls = len(calls.read_text().splitlines())
        rejected = run("setup-worker", "setup", root / "worker.invite", env=environment, code=1)
        assert "differs from this machine" in rejected.stderr and len(calls.read_text().splitlines()) == previous_calls
        assert status("setup-worker")["node_id"] == helper["node_id"]
        run("setup-worker", "setup", "--cpus", 2, "--worker-port", 0, env=environment)
        assert status("setup-worker")["node_id"] == helper["node_id"]
        assert status("setup-worker")["defaults"]["worker_port"] == 0
        helper_units = [path for path in units[0].parent.glob("*.service") if path != units[0]]
        assert len(helper_units) == 1
        setup_calls = [json.loads(line) for line in calls.read_text().splitlines()]
        assert ["--user", "--no-pager", "enable", "--now", helper_units[0].name] in setup_calls
        assert ["--user", "--no-pager", "restart", helper_units[0].name] in setup_calls
        second_invitation = root / "setup-second.invite"
        run("second", "invite", second_invitation, "--name", "setup-worker")
        run("setup-worker", "join", second_invitation, "--broker", second_address)
        offline = json.loads(run("setup-worker", "worker", "--list-pools", "--json").stdout)["pools"]
        assert {p["pool_id"] for p in offline} == {first_pool, second_pool}
        assert all(p["enrolled"] and p["selectable"] and not p["advertised"] for p in offline)
        assert [p["pool_id"] for p in offline if p["worker_default"]] == [first_pool]
        calls_before = len(calls.read_text().splitlines())
        run("setup-worker", "setup", "--role", "worker", "--pool", second_pool, "--cpus", 1, env=environment)
        switched = status("setup-worker")
        assert switched["worker_pool_id"] == second_pool and switched["node_id"] == helper["node_id"]
        assert switched["defaults"]["cpus"] == 1 and switched["defaults"]["host_bytes"] == 512 << 20
        run("setup-worker", "setup", "--role", "worker", "--pool", second_pool, env=environment)
        changes = [json.loads(line) for line in calls.read_text().splitlines()[calls_before:]]
        assert changes.count(["--user", "--no-pager", "restart", helper_units[0].name]) == 1
        assert set(units[0].parent.glob("*.service")) == {units[0], helper_units[0]}
        test_port = pool.port()
        address = f"127.0.0.1:{test_port}"
        selected = start("setup-worker", "worker", "--listen", address, port=test_port)
        try:
            own = status("setup-worker", "--worker", address)
            assert own["pool_id"] == second_pool and own["workers"][0]["capacity"]["cpus"] == 1, own
            assert json.loads(run("setup-worker", "pause", "--worker", address, "--json").stdout)["workers"][0]["admission"] == "paused"
            assert json.loads(run("setup-worker", "resume", "--worker", address, "--pool", second_pool[:12], "--json").stdout)["workers"][0]["admission"] == "accepting"
            duplicate = run("setup-worker", "worker", "--pool", first_pool, "--broker", broker_address, code=1)
            assert "already" in duplicate.stderr
        finally:
            selected.stop()
        run("setup-worker", "setup", "--role", "worker", "--pool", first_pool[:12], env=environment)
        assert status("setup-worker")["worker_pool_id"] == first_pool
        run("setup-worker", "service", "remove", env=environment)
        assert not helper_units[0].exists()
        directories["background"] = root / "background"
        setup = launch("background", "setup", "--role", "worker", "--join-policy", "code", "--name", "background", "--broker", broker_address,
                       "--backend", "cpu", "--cpus", 1, "--host-bytes", "512M", env=environment)
        code = pairing(setup, "authority", broker_address, "background", "worker")
        run("authority", "approve", code, "--broker", broker_address)
        setup.finish()
        saved = status("background")
        assert saved["defaults"]["cpus"] == 1 and saved["defaults"]["host_bytes"] == 512 << 20
        unit, = [path for path in units[0].parent.glob("*.service") if path != units[0]]
        assert ["--user", "--no-pager", "enable", "--now", unit.name] in [json.loads(line) for line in calls.read_text().splitlines()]
        run("background", "service", "remove", env=environment)
        print("PASS combined helper enrollment, configuration, service startup and idempotent setup", flush=True)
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
