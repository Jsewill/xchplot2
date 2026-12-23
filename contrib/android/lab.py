#!/usr/bin/env python3
"""Run one disposable phone test pool. Only the APK download listens on LAN HTTP."""

import argparse
import contextlib
import hashlib
import ipaddress
import json
import os
from pathlib import Path
import re
import secrets
import shutil
import signal
import subprocess
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


DESK = "127.0.0.1:18448"
BROKER_PORT = 18449
APK = "xchplot2-android.apk"
MIB = 1 << 20
# SHA-256 of the same synthetic manifest generated locally by the CPU plotter.
# k28 uses the single-member reference in scripts/test/apple-silicon.sh.
CHECKS = {
    18: (3, "e2237d6e77b42ffa86e6466cc91a2d15134798f6ad8658593e39c52cd0a2b4a3"),
    22: (3, "d620814b5051db78f6a27c8fa5f599e7e0e684310351c427ab36562addf8ddd9"),
    28: (1, "b9f895c47bd29855f47ec5d6668dfa035f5eefbb138fbe06cc089c86a42a1336"),
}


def check_memory(k):
    memory = Path("/proc/meminfo").read_text()
    available = int(re.search(r"MemAvailable:\s+(\d+)", memory)[1]) // 1024
    if available < (6656 if k == 28 else 1024):
        raise ValueError("Free some RAM on the computer before running this check.")
    if shutil.disk_usage("/dev/shm").free < (1536 if k == 28 else 128) * MIB:
        raise ValueError("The computer’s RAM drive is too full. Free space in /dev/shm.")


def terminate(process):
    if process.poll() is None:
        process.terminate()
        try:
            process.wait(6)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


class Lab:
    """One operator, one isolated broker, at most one manually started test."""

    def __init__(self, root, binary, address, apk):
        self.root = root
        self.binary = binary
        self.broker = f"{address}:{BROKER_PORT}"
        self.directory = str(root / "compute")
        self.env = dict(os.environ, HOME=str(root), XDG_RUNTIME_DIR=str(root),
                        XDG_CONFIG_HOME=str(root / "config"), XDG_CACHE_HOME=str(root / "cache"))
        self.apk = apk.read_bytes()
        self.digest = hashlib.sha256(self.apk).hexdigest()
        self.download = "/" + secrets.token_urlsafe(20) + "/" + APK
        self.url = f"http://{address}:18448{self.download}"
        self.qr = subprocess.run(["qrencode", "-t", "PNG", "-s", "8", "-o", "-", self.url],
                                 check=True, stdout=subprocess.PIPE).stdout
        self.page = Path(__file__).with_name("desk.html").read_bytes()
        self.stopping = threading.Event()
        self.cancel = threading.Event()
        self.lock = threading.Lock()
        self.result = {}
        self.job = None
        self.verified = set()
        self.approved = False

    def compute(self, *args):
        command = [self.binary, "compute", *args, "--directory", self.directory,
                   "--broker", self.broker, "--json"]
        result = subprocess.run(command, env=self.env, cwd=self.root, timeout=6,
                                check=True, capture_output=True)
        return json.loads(result.stdout)

    def pool(self):
        data = self.compute("status", "--timeout-ms", "2000")
        brokers = data.get("brokers", [])
        if len(brokers) != 1 or not brokers[0].get("authenticated"):
            raise ValueError("Waiting for the test broker. Check the terminal if this continues.")
        return brokers[0]

    def pending(self):
        return [entry["request"] for entry in self.compute("approve")["pending"]
                if entry["purpose"] == "worker" and entry["name"] == "Android"
                and entry["policy"] == "approve" and re.fullmatch("[a-f0-9]{12}", entry["request"])]

    def state(self):
        broker = self.pool()
        workers = broker["workers"]
        one = workers[0] if len(workers) == 1 else None
        result = self.result.copy()
        if result.get("stage") == "working":
            result["elapsed"] = int(time.monotonic() - result.pop("started"))
            result["active"] = any(job["kind"] == "generate-cpu" and job["k"] == result["k"]
                                   and job["state"] == "running" for job in broker["jobs"])
        return dict(broker=self.broker, pool=broker["pool_id"][:12], url=self.url, digest=self.digest,
                    pending=self.pending(), count=len(workers), result=result, approved=self.approved,
                    delivered=broker["validated_deliveries"]["generation_members"],
                    accepting=bool(one and one["admission"] == "accepting"),
                    large=bool(one and one["identity"] in self.verified
                               and one["capacity"]["host_bytes"] >= 3072 * MIB))

    def action(self, action):
        with self.lock:
            if self.stopping.is_set():
                raise ValueError("The lab has closed.")
            if action == "stop":
                self.stopping.set()
                return
            if action == "cancel":
                self.cancel.set()
                return
            if self.job and self.job.is_alive():
                raise ValueError("A check is still in progress.")
            if re.fullmatch("(approve|deny)/[a-f0-9]{12}", action):
                decision, request = action.split("/")
                if request not in self.pending():
                    raise ValueError("The request expired. Tap Pair phone again.")
                if decision == "approve" and self.pool()["workers"]:
                    raise ValueError("Stop lending on the other phone before approving a new one.")
                self.compute(decision, request)
                if decision == "approve":
                    self.approved = True
                self.result = {}
                return
            if action not in ("test/18", "test/22", "test/28"):
                raise ValueError("Unknown control.")
            k = int(action.split("/")[1])
            check_memory(k)
            pool = self.pool()
            if len(pool["workers"]) != 1 or pool["workers"][0]["admission"] != "accepting":
                raise ValueError("Start lending on exactly one phone before running a check.")
            worker = pool["workers"][0]
            if k == 28 and (worker["identity"] not in self.verified
                            or worker["capacity"]["host_bytes"] < 3072 * MIB):
                raise ValueError("Pass a small check first. Then stop lending and select 3.5 GiB.")
            self.result = dict(stage="working", k=k, started=time.monotonic())
            self.cancel.clear()
            self.job = threading.Thread(target=self.test, args=(k, pool))
            self.job.start()

    def run(self, cwd, timeout, *args):
        with tempfile.TemporaryFile(dir=cwd) as stdout, tempfile.TemporaryFile(dir=cwd) as stderr:
            process = subprocess.Popen([self.binary, *args, "--config", "/dev/null"],
                                       cwd=cwd, env=self.env, stdout=stdout, stderr=stderr)
            deadline = time.monotonic() + timeout
            try:
                while process.poll() is None:
                    if self.cancel.is_set():
                        raise ValueError("Check cancelled. Your phone is still paired.")
                    if self.stopping.wait(0.15) or time.monotonic() > deadline:
                        raise ValueError("Timed out. Check that the phone is still lending on Wi-Fi.")
                if process.returncode:
                    stderr.seek(0)
                    print(stderr.read(8192).decode(errors="replace"), flush=True)
                    raise ValueError("The check stopped. Check Wi-Fi, phone power and RAM, then try again.")
                stdout.seek(0)
                return stdout.read(65536)
            finally:
                terminate(process)

    def test(self, k, before):
        count, digest = CHECKS[k]
        try:
            with tempfile.TemporaryDirectory(dir=self.root) as directory:
                work = Path(directory)
                (work / "out").mkdir()
                plot = work / "out/phone.gplot"
                (work / "manifest.tsv").write_text(
                    f"{k} 2 0 0 gplot-v2-grouped {'ab' * 32} {'00' * 112} out phone.gplot {count}\n")
                start = time.monotonic()
                timeout = 720 if k == 28 else 60
                self.run(work, timeout + 20, "batch", "manifest.tsv", "--devices", "cpu",
                         "--max-host-ram", "4G" if k == 28 else "512M", "--workers", "2",
                         "--window-bytes", "64K", "--checkpoint-bytes", "64K", "--no-progress",
                         "--compute-directory", self.directory, "--compute-broker", self.broker,
                         "--compute-local", "off", "--compute-timeout-ms", str(timeout * 1000))
                seconds = round(time.monotonic() - start, 2)
                self.result = dict(stage="checking", k=k)
                after = self.pool()
                first, last = before["validated_deliveries"], after["validated_deliveries"]
                if (len(after["workers"]) != 1 or
                        after["workers"][0]["instance"] != before["workers"][0]["instance"] or
                        last["generation_members"] - first["generation_members"] != count):
                    raise ValueError("The worker changed. Keep just one phone lending through verification.")
                with plot.open("rb") as file:
                    if hashlib.file_digest(file, "sha256").hexdigest() != digest:
                        raise ValueError("The result differs from the desktop CPU reference. Stop and report this.")
                proof = json.loads(self.run(work, 240, "verify", str(plot), "--devices", "cpu",
                                            "--full", "--trials", "32", "--json"))
                proofs = proof["full_proofs_validated"]
                if proof["status"] != "verified" or proofs <= 0:
                    raise ValueError("No full proofs verified. Repeat the check before proceeding.")
                self.verified.add(before["workers"][0]["identity"])
                result = dict(stage="verified", k=k, members=count, proofs=proofs, seconds=seconds,
                              size=last["payload_bytes"] - first["payload_bytes"])
        except ValueError as error:
            result = dict(stage="failed", k=k, error=str(error))
        except (OSError, subprocess.SubprocessError, KeyError, TypeError, IndexError) as error:
            print(f"Check failed: {error}", flush=True)
            result = dict(stage="failed", k=k, error="Check the computer’s test log and reconnect the phone.")
        self.result = result

    def serve(self, address):
        command = [self.binary, "compute"]
        options = dict(cwd=self.root, env=self.env)
        subprocess.run([*command, "create", "--name", "Switchboard", "--directory", self.directory,
                        "--no-start", "--broker-policy", "approve", "--broker-port", str(BROKER_PORT),
                        "--discovery", "off"], check=True, **options)
        with contextlib.ExitStack() as stack:
            for host in dict.fromkeys(("127.0.0.1", address)):
                server = stack.enter_context(ThreadingHTTPServer((host, 18448), Handler))
                server.lab = self
                threading.Thread(target=server.serve_forever, daemon=True).start()
                stack.callback(server.shutdown)
            broker = subprocess.Popen([*command, "broker", "--directory", self.directory,
                                       "--listen", self.broker, "--discovery", "off", "--pairing", "on"],
                                      **options)
            stack.callback(terminate, broker)
            print(f"Open http://{DESK}/ on this computer. Press Ctrl+C to close the lab.", flush=True)
            try:
                while not self.stopping.wait(0.5):
                    if broker.poll() is not None:
                        raise SystemExit("The broker exited. Check the address and port 18449.")
            finally:
                with self.lock:
                    self.stopping.set()
                if self.job:
                    self.job.join()


class Handler(BaseHTTPRequestHandler):
    # Keep downloads and operator controls on separate interfaces. No filesystem routing.
    def log_message(self, *args):
        pass

    def setup(self):
        super().setup()
        self.connection.settimeout(15)

    def reply(self, status, content=b"", kind="text/plain"):
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(content)))
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Content-Security-Policy", "default-src 'none'; frame-ancestors 'none'; "
                         "img-src 'self'; connect-src 'self'; style-src 'unsafe-inline'; script-src 'unsafe-inline'")
        if kind == "application/vnd.android.package-archive":
            self.send_header("Content-Disposition", f'attachment; filename="{APK}"')
        self.end_headers()
        self.wfile.write(content)

    def local(self):
        return self.server.server_address[0] == "127.0.0.1" and self.headers.get("Host") == DESK

    def do_GET(self):
        lab = self.server.lab
        if self.path == lab.download and self.headers.get("Host") == self.server_address():
            return self.reply(200, lab.apk, "application/vnd.android.package-archive")
        if self.local():
            if self.path == "/":
                return self.reply(200, lab.page, "text/html; charset=utf-8")
            if self.path == "/qr.png":
                return self.reply(200, lab.qr, "image/png")
            if self.path == "/state":
                return self.handle_control(lab.state)
        self.reply(404)

    def server_address(self):
        host, port = self.server.server_address
        return f"{host}:{port}"

    def do_POST(self):
        if (not self.local() or self.headers.get("Origin") != f"http://{DESK}" or
                self.headers.get("X-Switchboard") != "local"):
            return self.reply(403)
        self.handle_control(lambda: self.server.lab.action(self.path[1:]))

    def handle_control(self, fn):
        try:
            self.reply(200, json.dumps(fn()).encode(), "application/json")
        except ValueError as error:
            self.reply(409, str(error).encode())
        except (OSError, subprocess.SubprocessError, KeyError, TypeError):
            self.reply(503, b"Waiting for the local broker. Check the computer if this continues.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--xchplot2", type=Path, required=True)
    parser.add_argument("--apk", type=Path, default=Path("build/android/artifacts") / APK)
    parser.add_argument("--address", default="127.0.0.1", help="This computer's private IPv4 address")
    args = parser.parse_args()
    host = ipaddress.IPv4Address(args.address)
    allowed = ("10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16", "127.0.0.1/32")
    if not any(host in ipaddress.IPv4Network(net) for net in allowed):
        parser.error("Use the computer's private LAN address or 127.0.0.1 for an emulator.")
    if not shutil.which("qrencode"):
        parser.error("Install qrencode to create the APK download code.")
    if not args.xchplot2.is_file() or not os.access(args.xchplot2, os.X_OK):
        parser.error("Supply the path to the xchplot2 executable with --xchplot2.")
    if not args.apk.is_file():
        parser.error("Build the test app first or supply its path with --apk.")
    os.umask(0o077)
    with tempfile.TemporaryDirectory(prefix="xchplot2-phone-", dir="/dev/shm") as folder:
        lab = Lab(Path(folder), args.xchplot2.resolve(strict=True), str(host), args.apk)
        for sig in (signal.SIGINT, signal.SIGTERM):
            signal.signal(sig, lambda *_: lab.stopping.set())
        lab.serve(str(host))


if __name__ == "__main__":
    main()
