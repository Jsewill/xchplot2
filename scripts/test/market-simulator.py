#!/usr/bin/env python3
"""Exercise the installed market CLI against Chia SpendSim, never a wallet.

Developer check on Linux with chia-blockchain, clvm_tools_rs and the Chia
test dependencies. Both the node bridge and the pool use this machine only.
"""

import argparse
import asyncio
from contextlib import asynccontextmanager
from decimal import Decimal
import json
import os
from pathlib import Path
import re
import runpy
import shlex
import shutil
import signal
import socket
import sys
import tempfile
import time


# The test copies this script into a private folder as the Chia CLI stand-in.
# Only an explicit --root-path points it to the in-process simulator.
def rpc(command):
    assert command[0] == "--root-path" and command[2:4] == ["rpc", "full_node"]
    with socket.socket(socket.AF_UNIX) as client:
        client.settimeout(15)
        os.chdir(command[1])
        client.connect("sim.sock")
        client.sendall(json.dumps([command[4], json.loads(command[5])]).encode() + b"\n")
        result = client.makefile("rb").readline()
        sys.stdout.buffer.write(result)
        if not json.loads(result)["success"]:
            sys.exit("Simulator rejected request")


if __name__ == "__main__" and sys.argv[1:2] == ["--root-path"]:
    rpc(sys.argv[1:])
    sys.exit(0)


from chia._tests.util.spend_sim import sim_and_client
from chia.consensus.default_constants import DEFAULT_CONSTANTS
from chia.types.blockchain_format.program import Program
from chia.types.coin_spend import make_spend
from chia.types.mempool_inclusion_status import MempoolInclusionStatus
from chia.util.bech32m import decode_puzzle_hash, encode_puzzle_hash
from chia.wallet.cat_wallet.cat_utils import (
    CAT_MOD,
    SpendableCAT,
    construct_cat_puzzle,
    unsigned_spend_bundle_for_spendable_cats,
)
from chia.wallet.lineage_proof import LineageProof
from chia.wallet.puzzles.tails import GenesisById
from chia_rs import AugSchemeMPL, G2Element, SpendBundle
from chia_rs.sized_bytes import bytes32
from chia_rs.sized_ints import uint64
from clvm_tools_rs import compile as compile_clvm


fixtures = runpy.run_path(str(Path(__file__).with_name("group_fixtures.py")))
ACS = Program.to(1)
ORIGIN = ACS.get_tree_hash()
BUYER = bytes32(b"b" * 32)
SELLER = bytes32(b"s" * 32)
FARMER = bytes(AugSchemeMPL.key_gen(b"f" * 32).get_g1()).hex()
POOL = encode_puzzle_hash(bytes32(b"p" * 32), "txch")
TESTNET11 = bytes32.from_hexstr("37a90eb5185a9c4439a91ddc98bbadce7b4feba060d50116a067de66bf236615")


def address(puzzle):
    return encode_puzzle_hash(puzzle, "txch")


class Chain:
    def __init__(self, sim, client):
        self.sim = sim
        self.client = client
        self.invoice_lookups = []
        self.submitted = []
        self.errors = []
        self.network = "simulator0"
        self.synced = True
        self.rates = [0, 0, 0]
        self.fee_quotes = []
        self.lock = asyncio.Lock()
        self.before_coin_read = None
        self.hide_coin = None
        self.non_transaction_blocks = 0
        self.hold_spend = False
        self.wait_for_block = False
        self.held = None

    async def farm(self, count=1):
        for _ in range(count):
            self.sim.pass_time(uint64(10))
            await self.sim.farm_block()

    async def push(self, bundle):
        status, error = await self.client.push_tx(bundle)
        assert status == MempoolInclusionStatus.SUCCESS, (status, error)
        await self.farm()

    async def coins(self, ph):
        return [r.coin for r in await self.client.get_coin_records_by_puzzle_hash(
            ph, include_spent_coins=False
        )]

    async def source(self):
        await self.sim.farm_block(ORIGIN)
        return (await self.coins(ORIGIN))[0]

    async def transfer(self, coin, ph, amount):
        conditions = [[51, ph, amount]]
        if coin.amount != amount:
            conditions.append([51, ORIGIN, coin.amount - amount])
        await self.push(SpendBundle([make_spend(coin, ACS, Program.to(conditions))], G2Element()))

    async def fund(self, inner, amount, cat=None, confirm=True):
        if cat is None:
            parent = await self.source()
            await self.transfer(parent, inner, amount)
            ph = inner
        else:
            origin, tail = cat
            asset = tail.get_tree_hash()
            eve_ph = construct_cat_puzzle(CAT_MOD, asset, ACS).get_tree_hash()
            await self.transfer(origin, eve_ph, amount)
            eve, = await self.coins(eve_ph)
            solution = GenesisById.solve([], {})
            data = Program.to([[51, inner, amount], [51, 0, -113, tail, solution]])
            spendable = SpendableCAT(eve, asset, ACS, data, lineage_proof=LineageProof(),
                                     limitations_program_reveal=tail, limitations_solution=solution)
            await self.push(unsigned_spend_bundle_for_spendable_cats(CAT_MOD, [spendable]))
            parent = eve
            ph = construct_cat_puzzle(CAT_MOD, asset, inner).get_tree_hash_precalc(inner)
        if confirm:
            await self.farm(6)
        return next(coin for coin in await self.coins(ph)
                    if coin.parent_coin_info == parent.name() and coin.amount == amount)

    async def call(self, method, args):
        if method == "get_fee_estimate":
            assert args["target_times"] == [60, 300, 3600]
            assert args["cost"] == 1_000_000
            rates = self.fee_quotes.pop(0) if self.fee_quotes else self.rates
            return dict(full_node_synced=self.synced, target_times=args["target_times"],
                        estimates=[args["cost"] * rate for rate in rates])
        if method == "get_network_info":
            return dict(network_name=self.network, network_prefix="txch",
                        genesis_challenge=self.sim.defaults.GENESIS_CHALLENGE.hex())
        if method == "get_blockchain_state":
            height = self.sim.get_height()
            peak = {"height": height, "timestamp": self.sim.timestamp}
            if self.non_transaction_blocks:
                peak = {"height": height + self.non_transaction_blocks, "timestamp": None,
                        "prev_transaction_block_height": height}
            return {"blockchain_state": {"sync": {"synced": self.synced, "sync_mode": False},
                                         "peak": peak}}
        if method == "get_block_record_by_height":
            assert args["height"] == self.sim.get_height()
            return {"block_record": {"height": self.sim.get_height(), "timestamp": self.sim.timestamp}}
        if method == "get_coin_records_by_puzzle_hash":
            if self.before_coin_read is not None:
                await self.before_coin_read()
            rows = await self.client.get_coin_records_by_puzzle_hash(
                bytes32.from_hexstr(args["puzzle_hash"]), include_spent_coins=True)
            return {"coin_records": [r.to_json_dict() for r in rows if r.coin != self.hide_coin]}
        if method == "get_coin_records_by_puzzle_hashes":
            hashes = [bytes32.from_hexstr(h) for h in args["puzzle_hashes"]]
            self.invoice_lookups.append(hashes)
            rows = await self.client.get_coin_records_by_puzzle_hashes(hashes, include_spent_coins=True)
            # A full node need not return the records in invoice order.
            rows = sorted(rows, key=lambda r: hashes.index(r.coin.puzzle_hash), reverse=True)
            return {"coin_records": [r.to_json_dict() for r in rows if r.coin != self.hide_coin]}
        if method == "get_coin_records_by_parent_ids":
            rows = await self.client.get_coin_records_by_parent_ids(
                [bytes32.from_hexstr(b) for b in args["parent_ids"]], include_spent_coins=True)
            return {"coin_records": [r.to_json_dict() for r in rows]}
        if method == "get_puzzle_and_solution":
            spend = await self.client.get_puzzle_and_solution(bytes32.from_hexstr(args["coin_id"]), args["height"])
            return {"coin_solution": spend.to_json_dict()}
        if method == "get_mempool_items_by_coin_name":
            coin = bytes32.from_hexstr(args["coin_name"])
            items = self.sim.mempool_manager.mempool.get_items_by_coin_id(coin)
            return {"mempool_items": [item.to_json_dict() for item in items]}
        if method == "push_tx":
            bundle = SpendBundle.from_json_dict(args["spend_bundle"])
            if self.hold_spend:
                self.held = bundle
                return {"status": "PENDING"}
            if self.wait_for_block:
                status, reason = await self.client.push_tx(bundle)
                assert status == MempoolInclusionStatus.SUCCESS, (status, reason)
            else:
                await self.push(bundle)
                await self.farm(6)
            self.submitted.append(bundle)
            return {"status": "SUCCESS"}
        raise AssertionError(f"Unexpected RPC {method}")

    async def handle(self, reader, writer):
        try:
            method, args = json.loads(await reader.readline())
            async with self.lock:
                result = {"success": True, **await self.call(method, args)}
        except Exception as error:
            self.errors.append(error)
            result = {"success": False}
        writer.write(json.dumps(result).encode() + b"\n")
        await writer.drain()
        writer.close()
        await writer.wait_closed()


class Lab:
    def __init__(self, folder, exe, chain):
        self.folder = folder
        self.exe = exe
        self.chain = chain
        self.network = "testnet11" if chain.network == "testnet11" else "simulator"
        self.shim = folder / "simulator"
        shutil.copyfile(__file__, self.shim)
        self.shim.chmod(0o700)
        self.env = {**os.environ, "HOME": str(folder), "CHIA_ROOT": str(folder),
                    "XDG_STATE_HOME": str(folder), "XDG_CONFIG_HOME": str(folder),
                    "TMPDIR": str(folder), "PYTHONDONTWRITEBYTECODE": "1"}
        self.children = []

    async def start(self, profile, *args, answers=None, interactive=False):
        cmd = [str(self.exe), "market", "--network", self.network, "--profile", profile,
               "--chia-executable", str(self.shim), "--chia-root", str(self.folder), *map(str, args)]
        if answers is not None:
            cmd = ["script", "--quiet", "--return", "--flush", "--echo", "never",
                   "--command", shlex.join(cmd), "/dev/null"]
        proc = await asyncio.create_subprocess_exec(*cmd, cwd=self.folder, env=self.env,
            stdin=asyncio.subprocess.PIPE if answers is not None else asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT)
        self.children.append(proc)
        if answers is not None:
            proc.stdin.write(("\n".join(map(str, answers)) + "\n").encode())
            await proc.stdin.drain()
            if not interactive:
                proc.stdin.close()
        return proc

    async def finish(self, proc, expect=0):
        timeout = 480 if self.network == "testnet11" else 75
        output = (await asyncio.wait_for(proc.communicate(), timeout))[0].decode(errors="replace")
        assert proc.returncode == expect, (proc.returncode, output)
        return output

    async def run(self, *args, expect=0):
        return await self.finish(await self.start(*args), expect)

    async def event(self, proc, event):
        async def next_event():
            while line := await proc.stdout.readline():
                if line.startswith(b"\x1e"):
                    report = json.loads(line[1:])
                    if report.get("event") == event:
                        assert report["market"] and report["network"] == self.network
                        return report
                else:
                    assert b"Send to" not in line and b"Provider link" not in line
            raise AssertionError(f"Missing {event} event")

        return await asyncio.wait_for(next_event(), 45)

    async def read(self, proc, fragment):
        lines = []
        while True:
            line = (await asyncio.wait_for(proc.stdout.readline(), 45)).decode(errors="replace")
            assert line, lines
            lines.append(line)
            if fragment in line:
                return line.split(fragment)[1].strip()

    async def stop(self):
        for child in self.children:
            if child.returncode is None:
                child.terminate()
                # A failed assertion may leave verbose output in a pipe.
                # Drain it so the process can finish its cancellation.
                try:
                    await asyncio.wait_for(child.communicate(), 15)
                except TimeoutError:
                    if child.returncode is None:
                        child.kill()
                    await child.communicate()

    async def interrupt(self, proc):
        proc.send_signal(signal.SIGINT)
        await self.finish(proc, expect=130)

    async def pause_provider(self, proc):
        proc.send_signal(signal.SIGINT)
        assert "Provider stopped" in await self.finish(proc)

    async def order_id(self, label, role="buyer"):
        status = await self.run(label, "status")
        match = re.search(r"([a-f0-9]{12}) · " + role, status)
        assert match, status
        return match.group(1)

    async def begin(self, label, count, wallet=False, seller_args=(), cat=None, buyer_args=()):
        dest = self.folder / f"order {label}"
        dest.mkdir()
        asset = "XCH" if cat is None else cat[1].get_tree_hash().hex()
        unit = "0.000000000123" if cat is None else "0.123"
        seller = await self.start(label, "earn", "--asset", asset, "--price", unit, "--payout", address(SELLER),
                                  "--max-members", count, *(["--allow-wallet"] if wallet else []), *seller_args)
        link = await self.read(seller, "Provider link")
        buyer = await self.start(label, "hire", link, "-n", count, "--asset", asset,
                                 "--budget", "0.000000001" if cat is None else "1",
                                 "-f", FARMER, "-c", POOL, "--refund", address(BUYER), "-o", dest,
                                 "--payment", "wallet" if wallet else "escrow", *buyer_args)
        invoice = decode_puzzle_hash(await self.read(buyer, "Send to"))
        return buyer, seller, await self.order_id(label), invoice, dest

    async def full_size(self):
        too_small = await self.run(
            "full", "earn", "--price", "0.01", "--payout", address(SELLER), "--listen", "127.0.0.1:0",
            "--max-host-ram", "2GiB", expect=1)
        assert "CPU worker needs" in too_small and "Provider link" not in too_small, too_small
        print("PASS insufficient RAM refused before advertising a price", flush=True)
        buyer, seller, order, invoice, dest = await self.begin(
            "full", 1, seller_args=("--listen", "127.0.0.1:0", "--max-host-ram", "min"),
            buyer_args=("--max-fee", "0.0005"))
        coin = await self.chain.fund(invoice, 500_000_123)
        try:
            result = await self.finish(buyer)
        except Exception:
            if seller.returncode is None:
                seller.terminate()
            print("Provider diagnostic", (await seller.communicate())[0].decode(errors="replace"), flush=True)
            raise
        await self.finish(seller)
        match = re.search(r"Verified (\d+) full proofs", result)
        assert match and int(match[1]) > 0, result
        plot, = dest.glob("*.gplot")
        with plot.open("rb") as stream:
            header = stream.read(163)
        assert header[:5] == b"PoS2\x02" and header[37:42] == b"\x1c\x02\x01\x00\x00"
        assert header[51:83] == decode_puzzle_hash(POOL) and header[83:131] == bytes.fromhex(FARMER)
        assert "Submitted" in await self.run("full", "settle", order, "--submit")
        outputs = await self.chain.client.get_coin_records_by_parent_ids([coin.name()])
        balances = {r.coin.puzzle_hash: r.coin.amount for r in outputs}
        assert balances[SELLER] == 123 and 0 < balances[BUYER] < 500_000_000
        print(f"PASS k28 · {plot.stat().st_size} bytes · {match[1]} proofs · simulated testnet11 payment", flush=True)

    async def fee_order(self, label, *, use_cat=False, wallet=False, undo=False, allowance_only=False):
        """Price actual XCH and CAT closes, including the buyer's fee change."""
        cat = None
        seller_ph, buyer_ph = SELLER, BUYER
        if use_cat:
            origin = await self.chain.source()
            tail = GenesisById.construct([Program.to(origin.name())])
            cat = (origin, tail)

            def outer(inner):
                return construct_cat_puzzle(CAT_MOD, tail.get_tree_hash(), inner).get_tree_hash_precalc(inner)

            seller_ph, buyer_ph = outer(SELLER), outer(BUYER)
        cap = 800_000_000
        self.chain.rates = [9, 6, 5]
        buyer, seller, order, invoice, dest = await self.begin(
            label, 1, cat=cat, wallet=wallet, buyer_args=("--max-fee", "0.0008"))
        before = len(self.chain.submitted)
        if use_cat:
            reconnect = not wallet and not undo
            if reconnect:
                await self.pause_provider(seller)
            # Keep the CAT genesis coin separate from the TXCH allowance.
            await self.chain.sim.farm_block(ORIGIN)
            parent = next(c for c in await self.chain.coins(ORIGIN) if c != origin and c.amount > cap)
            await self.chain.transfer(parent, invoice, cap)
            note, = await self.chain.coins(invoice)
            if not allowance_only:
                await self.chain.farm(6)
                if reconnect:
                    paused = await self.finish(buyer, expect=1)
                    assert "Could not confirm the saved reservation" in paused and "Send to" not in paused, paused
                    seller = await self.start(label, "earn", "--price", "0.123", "--payout", address(SELLER),
                                              "--asset", tail.get_tree_hash().hex())
                    link = await self.read(seller, "Provider link")
                    buyer = await self.start(label, "resume", order, "--link", link)
                invoice = decode_puzzle_hash(await self.read(buyer, "Send to"))
                assert invoice != note.puzzle_hash
                if reconnect:
                    await self.interrupt(buyer)
                    buyer = await self.start(label, "resume", order)
                    resumed = decode_puzzle_hash(await self.read(buyer, "Send to"))
                    assert resumed == invoice, "The allowance must not be requested twice"
        if not allowance_only:
            deposit = await self.chain.fund(invoice, 123 if use_cat else 123 + cap, cat, confirm=not undo)
        if undo:
            await self.read(buyer, "to undo, run")
        else:
            assert "provider acknowledged file" in await self.finish(buyer)
            await self.finish(seller)
        verb = "undo" if undo else "settle"
        review = await self.run(label, verb, order)
        speed = "fast" if undo else "standard"
        assert "Preview only" in review and f"{speed} ·" in review, review
        assert "Network fee" in review and "cost units" in review, review
        over = await self.run(label, verb, order, "--fee", "0.000800000001", "--submit", expect=1)
        assert "exceeds" in over and len(self.chain.submitted) == before, over
        # A stale preview cannot raise either the price or the fee cap.
        self.chain.rates = [95, 90, 85]
        high = await self.run(label, verb, order, "--submit", expect=1)
        assert "exceeds" in high and len(self.chain.submitted) == before, high
        self.chain.rates = [10, 7, 6]
        result = await self.run(label, verb, order, "--submit")
        assert "Submitted" in result and len(self.chain.submitted) == before + 1, result
        match = re.search(r"Network fee +([0-9.]+) TXCH · .* · (\d+) cost units", result)
        assert match, result
        fee = int(Decimal(match[1]) * 10**12)
        assert 0 < fee < cap and fee >= int(match[2]) * (10 if undo else 7), result
        if undo:
            assert "deposit was returned" in await self.finish(buyer)
            await self.pause_provider(seller)
            assert not list(dest.glob("*.gplot"))

        async def balances(coin):
            outputs = await self.chain.client.get_coin_records_by_parent_ids([coin.name()], include_spent_coins=True)
            return {r.coin.puzzle_hash: r.coin.amount for r in outputs}

        if use_cat:
            assert await balances(note) == {BUYER: cap - fee}
            if not allowance_only:
                assert await balances(deposit) == {buyer_ph if undo else seller_ph: 123}
        elif undo:
            assert await balances(deposit) == {BUYER: cap + 123 - fee}
        else:
            assert await balances(deposit) == {BUYER: cap - fee, SELLER: 123}
        status = await self.run(label, "status", order, "--chain")
        assert f"network fee {match[1]} TXCH" in status, status
        self.chain.rates = [0, 0, 0]
        print(f"PASS {label} · {fee} mojos · exact outputs, cap, repricing and change", flush=True)

    async def fee_limits(self):
        """No payment instructions when either participant can't close the order."""
        label = "fee-limits"
        seller = await self.start(label, "earn", "--price", "0.000000000123", "--payout", address(SELLER))
        link = await self.read(seller, "Provider link")
        base = ["hire", link, "--budget", "0.000000000123"]
        self.chain.rates = [9, 6, 5]
        preview = await self.run(label, *base, "--preview")
        assert "0.000288 TXCH maximum" in preview and "Wallet fees" in preview, preview
        estimate = json.loads(await self.run(label, *base, "--preview", "--json"))
        assert estimate["liveFees"] and not estimate["ready"]
        before = len(self.chain.submitted)
        too_low = await self.run(label, *base, "--max-fee", "0.00001", "--preview", expect=1)
        assert "below the current" in too_low and "Send to" not in too_low, too_low
        self.chain.fee_quotes = [[9, 6, 5], [26, 24, 20]]
        dest = self.folder / "fee rise"
        dest.mkdir()
        refused = await self.run(label, *base, "-o", dest, "-f", FARMER, "-c", POOL,
                                 "--refund", address(BUYER), expect=1)
        assert "estimates higher fees" in refused and "Send to" not in refused, refused
        assert not list(dest.iterdir()) and len(self.chain.submitted) == before
        await self.pause_provider(seller)
        self.chain.rates = [0, 0, 0]
        print("PASS allowance · both nodes check costs before funding", flush=True)

    async def closing_deadline(self):
        """The chain can advance between the review and the final keystroke."""
        label = "closing-deadline"
        self.chain.rates = [8, 6, 5]
        buyer, seller, order, invoice, _ = await self.begin(
            label, 1, buyer_args=("--max-fee", "0.0003"))
        coin = await self.chain.fund(invoice, 300_000_123)
        await self.finish(buyer)
        await self.finish(seller)
        self.chain.sim.pass_time(uint64(int(time.time()) + 30 * 3600 - 120 - self.chain.sim.timestamp))
        await self.chain.farm()
        preview = await self.run(label, "settle", order)
        assert "fast ·" in preview, preview
        closing = await self.start(label, answers=["5", "2", "2"], interactive=True)
        await self.read(closing, "Network fee")
        self.chain.sim.pass_time(uint64(300))
        await self.chain.farm()
        before = len(self.chain.submitted)
        closing.stdin.write(b"yes\n")
        await closing.stdin.drain()
        result = await self.finish(closing, expect=1)
        assert "deadline passed during review" in result and len(self.chain.submitted) == before, result
        paid = await self.run(label, "refund", order, "--fee", "0.0002", "--submit")
        assert "Submitted" in paid and "manual" in paid, paid
        outputs = await self.chain.client.get_coin_records_by_parent_ids([coin.name()])
        assert [(r.coin.puzzle_hash, r.coin.amount) for r in outputs] == [(BUYER, 100_000_123)]
        self.chain.rates = [0, 0, 0]
        print("PASS deadline · priority and final review use chain time, buyer receives exact fee-adjusted refund",
              flush=True)

    async def farm_command(self, *args):
        proc = await asyncio.create_subprocess_exec(str(self.exe), *map(str, args),
            "--config", os.devnull, cwd=self.folder, env=self.env, stdin=asyncio.subprocess.DEVNULL, limit=1 << 20,
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT)
        self.children.append(proc)
        return proc

    async def start_farm(self, label, *options, pace="24/min", groups=4, members=3, remote=False):
        dest = self.folder / f"fill {label}"
        dest.mkdir()
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            port = probe.getsockname()[1]
        enrollment = self.folder / f"owner-{label}"
        await self.finish(await self.farm_command("compute", "create", "--no-start",
            "--interface", "lo", "--discovery", "off", "--broker-port", port, "--directory", enrollment))
        full = self.network == "testnet11"
        compute = ("--compute-local", "off", "--compute-timeout-ms", 360000 if full else 45000) if remote else (
            "--backend", "cpu", "--offer-cpus", 1)
        farm = await self.farm_command("fill", "--directory-only", dest, "-k", 28 if full else 18, "-f", FARMER, "-c", POOL,
            "-S", "aa" * 32, "--group-members", members, "--max-total-members", members * groups, "--max-groups", groups,
            "--capacity-bytes", "4G" if full else "64M", "--leave-free", 0, "--pace", pace, "-M", "3G" if full else "1G",
            "--window-bytes", "4M" if full else "64K", "--checkpoint-bytes", "8M" if full else "64K",
            "--workers", 2, *compute, "--compute-directory", enrollment, "--verbose", *options)
        if remote:
            listening = await self.read(farm, "Automatic broker on port")
            return dest, farm, int(listening.split()[0])
        # The first complete group predates the buyer and its deposit.
        for _ in range(300):
            if farm.returncode is not None:
                raise AssertionError((await farm.communicate())[0])
            if list(dest.glob("*.gplot")):
                return dest, farm, port
            await asyncio.sleep(.05)
        raise AssertionError("The ordinary fill did not publish the first group")

    async def hired(self, label="hired", *options):
        """Only verified, accepted members of this fill can earn a receipt."""
        seller = await self.start(label, "earn", "--price", "0.000000000123",
            "--payout", address(SELLER), "--max-members", 2, "--listen", "127.0.0.1:0", "--auto-settle")
        link = await self.read(seller, "Provider link")
        dest, farm, _ = await self.start_farm(label, *options)
        purchase = ("hire", link, "--fill", dest, "--members", 2, "--budget", "0.000000000246")
        assert "Preview only" in await self.run(label, *purchase, "--preview")
        before = len(self.chain.submitted)
        buyer = await self.start(label, *purchase, "--refund", address(BUYER))
        invoice = decode_puzzle_hash(await self.read(buyer, "Send to"))
        deposit = await self.chain.fund(invoice, 246)
        result = await self.finish(buyer)
        assert result.count("fill accepted member") == 2, result
        await self.finish(seller)
        activity = await self.finish(farm)
        assert activity.count("Accepted hired member") == 2, activity
        paths = list(dest.glob("*.gplot"))
        assert len(paths) == 4 and len(self.chain.submitted) == before + 1
        for path in paths:
            await self.verify_farm_group(path, 3)
        rows = await self.chain.client.get_coin_records_by_parent_ids([deposit.name()])
        assert [(r.coin.puzzle_hash, r.coin.amount) for r in rows] == [(SELLER, 246)]
        assert not list(self.folder.rglob("slot-*"))
        print(f"PASS {label} · live fill, ten local + two hired members, four complete groups, one payout", flush=True)

    async def verify_farm_group(self, path, members):
        with path.open("rb") as f:
            header = f.read(131)
        assert header[:5] == b"PoS2\x02" and int.from_bytes(header[39:41], "little") == members
        assert header[51:83] == decode_puzzle_hash(POOL) and header[83:131] == bytes.fromhex(FARMER)
        proc = await self.farm_command("verify", path, "--full", "--trials", 64, "--devices", "cpu", "--json")
        output = await self.finish(proc)
        report, = [json.loads(line) for line in output.splitlines() if line.startswith("{")]
        assert report["status"] == "verified" and report["min_full_proofs_per_member"] > 0, report
        return report

    async def remote_hired(self, label="remote-only", *options, volunteer=False, relay=None, pause_receiver=False):
        """A queued job takes the first available worker, without paying twice."""
        full = self.network == "testnet11"
        n = 1 if full else 2
        extra = ("--max-host-ram", "min") if full else ()
        if relay:
            # Keep the offer and simulated order inside a new invitation-only room.
            await self.run(label, "room", "short-test", relay)
        route = ("--pool", "short-test", "--relay-only") if relay else ("--listen", "127.0.0.1:0")
        seller = await self.start(label, "earn", "--price", "0.000000000123", "--max-members", n,
            "--payout", address(SELLER), *route, "--continuous", *extra)
        if relay:
            link = "short-test"
            provider = await self.read(seller, "Provider  ")
            await self.read(seller, "Joining pool at ")
            for _ in range(12):
                if provider in await self.run(label, "offers", link):
                    break
                await asyncio.sleep(0.2)
            else:
                raise AssertionError("Provider did not join the private room")
            assert provider not in await self.run(label, "offers", relay)
        else:
            link = await self.read(seller, "Provider link")
        dest, farm, port = await self.start_farm(label, *options, groups=1, members=n, pace="unlimited", remote=True)
        allowance = ("--max-fee", "0.0005") if full else ()
        buyer = await self.start(label, "hire", link, "--fill", dest, "--members", n, "--budget", "0.000000000246",
            "--refund", address(BUYER), *allowance, *(["--relay-only"] if relay else []))
        invoice = decode_puzzle_hash(await self.read(buyer, "Send to"))
        before = len(self.chain.submitted)
        if volunteer:
            with socket.socket() as probe:
                probe.bind(("127.0.0.1", 0))
                endpoint = f"127.0.0.1:{probe.getsockname()[1]}"
            invite = self.folder / f"{label}.invite"
            await self.finish(await self.farm_command("compute", "invite", invite, "--name", "volunteer",
                "--directory", self.folder / f"owner-{label}"))
            worker = await self.farm_command("compute", "join", invite, "--directory", self.folder / f"lender-{label}",
                "--broker", f"127.0.0.1:{port}", "--listen", endpoint, "--interface", "lo", "--discovery", "off",
                "--offer-backend", "cpu", "--offer-ram", "1G", "--offer-cpus", 1)
            await self.read(worker, "Registered with 1 broker")
            activity = await self.finish(farm)
            if worker.returncode is None:
                worker.send_signal(signal.SIGINT)
            await self.finish(worker)
        if pause_receiver:
            # A resource wait drops the generation receiver while the same
            # live controller still owns the destination. Hide its registration
            # without releasing the farm lock or assigning any member.
            active, = (self.folder / "xchplot2/market").glob(f"fill-*-{farm.pid}/active")
            paused = active.rename(active.with_name("paused"))
        deposit = await self.chain.fund(invoice, 123 * n + (500_000_000 if full else 0))
        if pause_receiver:
            await self.read(buyer, "Waiting for it to accept hired workers again")
            order = await self.order_id(label)
            await self.interrupt(buyer)
            preview = await self.run(label, "hire", link, "--fill", dest, "--budget", "1", "--preview", expect=1)
            assert "not accepting hired workers" in preview, preview
            buyer = await self.start(label, "resume", order)
            await self.read(buyer, "Waiting for it to accept hired workers again")
            assert not list(active.parent.glob("slot-*")) and len(self.chain.submitted) == before
            paused.rename(active)
        if not volunteer:
            activity = await self.finish(farm)
        result = await self.finish(buyer)
        await self.read(seller, "Ready for the next prepaid order")
        await self.pause_provider(seller)
        paid = 0 if volunteer else n
        assert result.count("fill accepted member") == paid, result
        assert activity.count("Accepted hired member") == paid, activity
        assert len(self.chain.submitted) == before + 1
        path, = dest.glob("*.gplot")
        report = await self.verify_farm_group(path, n)
        rows = await self.chain.client.get_coin_records_by_parent_ids([deposit.name()])
        balances = {r.coin.puzzle_hash: r.coin.amount for r in rows}
        assert balances.get(SELLER, 0) == paid * 123, rows
        if full:
            assert 0 < balances[BUYER] < 500_000_000
        else:
            assert balances.get(BUYER, 0) == (n - paid) * 123, rows
        assert not list(self.folder.rglob("slot-*"))
        print(f"PASS {label} · {paid} paid, {n - paid} free · {path.stat().st_size} bytes · "
              f"{report['min_full_proofs_per_member']}+ proofs per member · one settlement", flush=True)

    async def finish_before_delivery(self, disconnect=False, pause_fill=False, missing_drive=False):
        """Close unused deposits on early completion, reassignment or a stopped fill."""
        label = "paused-farm" if pause_fill else "offline-seller" if disconnect else "early-farm"
        if missing_drive:
            label = "missing-drive"
        terms = ("earn", "--price", "0.000000000123", "--payout", address(SELLER),
                 "--max-members", 2, "--listen", "127.0.0.1:0", "--continuous")
        seller = await self.start(label, *terms)
        link = await self.read(seller, "Provider link")
        dest, farm, _ = await self.start_farm(label, groups=2, pace="10/min" if disconnect else "1/s")
        purchase = ("hire", link, "--fill", dest, "--members", 2, "--budget", "0.000000000246")
        buyer = await self.start(label, *purchase, "--refund", address(BUYER))
        invoice = decode_puzzle_hash(await self.read(buyer, "Send to"))
        if not disconnect:
            activity = await self.finish(farm)
        if missing_drive:
            # No receiver and no mount is not evidence that the original job
            # finished. The buyer must retain the option to resume.
            detached = dest.rename(dest.with_name("disconnected"))
        before = len(self.chain.submitted)
        deposit = await self.chain.fund(invoice, 246)
        if missing_drive:
            paused = await self.finish(buyer, expect=1)
            order = await self.order_id(label)
            assert "mount changed" in paused and f"resume {order}" in paused, paused
            assert "fill ended" not in paused and len(self.chain.submitted) == before, paused
            detached.rename(dest)
            stopped = await self.run(label, "resume", order, expect=1)
            assert "The fill stopped" in stopped and str(dest) in stopped, stopped
            await self.run(label, "cancel", order)
        elif disconnect:
            await self.read(buyer, "Waiting for fill")
            await self.pause_provider(seller)
            if pause_fill:
                farm.send_signal(signal.SIGINT)
                activity = await self.finish(farm, expect=4)
                assert "--resume" in activity, activity
            else:
                activity = await self.finish(farm)
                assert "Returning member" in activity and "compute pool" in activity, activity
            failed = await self.finish(buyer, expect=1)
            assert "paused" in failed and "accepted member" not in failed, failed
            order = await self.order_id(label)
            assert f"cancel {order}" in failed and f"resume {order}" not in failed, failed
            if pause_fill:
                assert "fill ended" in failed, failed
            else:
                assert "can reassign member" in failed, failed
                status = await self.run(label, "status", order)
                assert "if the same fill still needs this member, run" in status.lower(), status
                assert f"resume {order}" in status and f"cancel {order}" in status, status
            assert len(self.chain.submitted) == before
            seller = await self.start(label, *terms)
            link = await self.read(seller, "Provider link")
            await self.run(label, "cancel", order, "--link", link)
        else:
            closed = await self.finish(buyer)
            assert "stopped because the fill ended" in closed and "0 accepted members" in closed, closed
        if not pause_fill:
            assert "Accepted hired" not in activity and len(list(dest.glob("*.gplot"))) == 2, activity
        await self.read(seller, "Ready for the next prepaid order")
        await self.pause_provider(seller)
        rows = await self.chain.client.get_coin_records_by_parent_ids([deposit.name()])
        assert [(r.coin.puzzle_hash, r.coin.amount) for r in rows] == [(BUYER, 246)], rows
        assert len(self.chain.submitted) == before + 1
        print(f"PASS {label} · no paid members, full unused deposit returned", flush=True)

    async def fill_ends_before_cat(self):
        label = "ended-cat"
        asset = "ab" * 32
        seller = await self.start(label, "earn", "--asset", asset, "--price", "0.123", "--payout", address(SELLER))
        link = await self.read(seller, "Provider link")
        dest, farm, _ = await self.start_farm(label, groups=2, pace="1/s")
        buyer = await self.start(label, "hire", link, "--fill", dest, "--asset", asset,
                                 "--budget", "0.123", "--max-fee", "0.0008", "--refund", address(BUYER))
        allowance = decode_puzzle_hash(await self.read(buyer, "Send to"))
        order = await self.order_id(label)
        before = len(self.chain.submitted)
        activity = await self.finish(farm)
        assert "Accepted hired" not in activity, activity
        await self.chain.fund(allowance, 800_000_000)
        paused = await self.finish(buyer, expect=1)
        retry = await self.run(label, "resume", order, expect=1)
        for result in (paused, retry):
            assert "Send to" not in result and "Do not send the CAT" in result, result
            for step in (f"status {order} --chain", f"cancel {order}", f"refund {order}"):
                assert step in result, result
        assert "stopped" in await self.run(label, "cancel", order)
        assert "Refund available from" in await self.run(label, "refund", order)
        assert len(self.chain.submitted) == before
        await self.pause_provider(seller)
        print("PASS fill ended after allowance · no CAT invoice, allowance still reviewable", flush=True)

    async def continuous(self):
        """The seller may keep working, but every buyer pays a separate bounded deposit."""
        profile = "standing"
        before = len(self.chain.submitted)
        self.chain.rates = [8, 6, 5]
        quote = ("earn", "--price", "0.000000000123", "--payout", address(SELLER),
                 "--group-members", 2, "--max-members", 4, "--listen", "127.0.0.1:0")
        unsafe = await self.run(profile, *quote, "--continuous", "--allow-wallet", expect=1)
        assert "--allow-wallet" in unsafe and "Provider link" not in unsafe, unsafe

        async def sale(link, name, files):
            dest = self.folder / name
            dest.mkdir()
            buyer = await self.start(name, "hire", link, "-n", files, "--budget", "0.000000001",
                "--max-fee", "0.0003", "--group-members", 2, "-f", FARMER, "-c", POOL,
                "--refund", address(BUYER), "-o", dest)
            invoice = decode_puzzle_hash(await self.read(buyer, "Send to"))
            coin = await self.chain.fund(invoice, 300_000_000 + files * 246)
            result = await self.finish(buyer)
            assert result.count("provider acknowledged file") == files, result
            assert len(list(dest.glob("*.gplot"))) == files
            return coin

        async def paid(deposit, amount):
            rows = await self.chain.client.get_coin_records_by_parent_ids([deposit.name()], include_spent_coins=True)
            balances = {r.coin.puzzle_hash: r.coin.amount for r in rows}
            assert balances[SELLER] == amount and 0 < balances[BUYER] < 300_000_000, balances

        seller = await self.start(profile, *quote, "--continuous")
        link = await self.read(seller, "Provider link")
        self.chain.wait_for_block = True
        first = await sale(link, "first-customer", 2)
        await self.read(seller, "waiting for payout confirmation")
        assert "busy" in await self.run("second-customer", "offers", link)
        assert len(self.chain.submitted) == before + 1
        await self.pause_provider(seller)
        refused = await self.run(profile, *quote, expect=1)
        assert "with --continuous" in refused and "Provider link" not in refused, refused
        restarted = await self.start(profile, *quote, "--continuous")
        link = await self.read(restarted, "Provider link")
        await self.read(restarted, "waiting for payout confirmation")
        assert "busy" in await self.run("second-customer", "offers", link)
        assert len(self.chain.submitted) == before + 1, "Restart submitted a second payout"
        self.chain.wait_for_block = False
        async with self.chain.lock:
            await self.chain.farm(6)
        await self.read(restarted, "Ready for the next prepaid order")
        await paid(first, 492)
        second = await sale(link, "second-customer", 2)
        await self.read(restarted, "Ready for the next prepaid order")
        await paid(second, 492)
        await self.pause_provider(restarted)
        assert len(self.chain.submitted) == before + 2
        self.chain.rates = [0, 0, 0]
        print("PASS continuous · two funded buyers, one payout each, restart during confirmation", flush=True)

    async def pending_fee(self):
        label = "pending"
        self.chain.rates = [8, 6, 5]
        cap = 300_000_000
        buyer, seller, order, invoice, _ = await self.begin(
            label, 1, buyer_args=("--max-fee", "0.0003"))
        coin = await self.chain.fund(invoice, cap + 123)
        assert "provider acknowledged file" in await self.finish(buyer)
        await self.finish(seller)
        before = len(self.chain.submitted)
        self.chain.wait_for_block = True
        cmd = ("settle", order, "--coin", coin.name().hex())
        first = await self.run(label, *cmd, "--submit")
        assert "Submitted" in first and "standard ·" in first, first
        status = await self.run(label, "status", order, "--chain")
        assert "Pending on your node" in status and "Settled" not in status, status
        again = await self.run(label, *cmd, "--submit")
        assert "Already pending" in again and len(self.chain.submitted) == before + 1, again
        decline = await self.finish(await self.start(label, answers=["5", "2", "2", "yes", "no"]))
        assert "Nothing submitted" in decline and len(self.chain.submitted) == before + 1, decline
        low = await self.run(label, *cmd, "--fee", "0.00018", "--submit", expect=1)
        assert "replacement needs" in low and len(self.chain.submitted) == before + 1, low
        self.chain.wait_for_block = False
        preview = await self.run(label, *cmd, "--fee", "fast")
        assert "Replacing the pending" in preview and "Preview only" in preview, preview
        result = await self.run(label, *cmd, "--fee", "fast", "--submit")
        assert "Submitted" in result and "fast ·" in result, result
        assert len(self.chain.submitted) == before + 2
        paid = await self.chain.client.get_coin_records_by_parent_ids([coin.name()], include_spent_coins=True)
        assert len(paid) == 2 and {r.coin.puzzle_hash for r in paid} == {SELLER, BUYER}
        assert sum(r.coin.amount for r in paid if r.coin.puzzle_hash == SELLER) == 123
        status = await self.run(label, "status", order, "--chain")
        assert "Settled" in status and "Pending on your node" not in status, status
        self.chain.rates = [0, 0, 0]
        print("PASS mempool · pending detected, duplicate skipped, replacement paid exactly once", flush=True)

    async def community(self):
        label = "community"
        empty = await self.run(label, "find", "--saved-only")
        assert "No saved names" in empty and "save NAME -" in empty, empty
        invalid = await self.run(label, "find", "--interface", "eth0", expect=1)
        assert "loopback interface" in invalid and "No pools found" not in invalid, invalid
        second = await self.start("second", "pool", "--public", "--discovery", "on",
                                  "--name", "Orchard", "--interface", "lo")
        other = await self.read(second, "Pool link")
        first = await self.start("first", "pool", "--public", "--peer", other)
        seed = await self.read(first, "Pool link")
        private = await self.start("private", "pool")
        invitation = await self.read(private, "Pool link")
        nearby = await self.run(label, "find", "--interface", "lo")
        assert "Orchard" in nearby and other in nearby and seed not in nearby and invitation not in nearby, nearby
        await self.run(label, "save", "friends", invitation)
        await self.run(label, "save", "orchard-backup", invitation)
        saved = await self.run(label, "find", "--saved-only")
        assert "friends" in saved and "orchard-backup" in saved and invitation.split("#")[-1] not in saved, saved
        assert "Orchard" not in saved and other not in saved, saved
        await self.run(label, "forget", "orchard-backup")
        check = await self.run(label, "check", "friends")
        assert "64 KiB verified" in check and invitation.split("#")[-1] not in check, check
        await self.run(label, "save", "friends", other, expect=1)
        assert "No providers" in await self.run(label, "offers", "friends")
        await self.run(label, "forget", "friends")
        await self.run(label, "offers", "friends", expect=1)
        await self.run(label, "save", "hidden", "--directory", invitation, expect=1)
        file = self.folder / "directory.json"
        file.write_text(json.dumps({"network": "simulator", "pools": [{"name": "First", "link": seed}]}))
        await self.run(label, "save", "cluster", "--directory", file)
        live = await self.run(label, "find", "--public")
        assert seed in live and other in live and "Introduced" in live, live
        check = await self.run(label, "check", "--public")
        assert "64 KiB verified" in check and "ID " in check, check
        file.unlink()
        saved = await self.run(label, "find", "--saved-only")
        assert "cluster · Community directory" in saved and "No saved names" not in saved, saved
        assert "unavailable" not in saved and "Orchard" not in saved, saved
        first.terminate()
        await first.communicate()
        cached = await self.run(label, "find", "--public")
        assert other in cached and seed not in cached and "Recent" in cached, cached
        print("PASS isolated paid LAN · private names · live introductions survive loss of directory and seed", flush=True)
        await self.order(label, public=True)
        room = await self.run(label, "room", "barn")
        invitation = room.split("Room link")[-1].strip()
        assert invitation.startswith("xchplot2://room/") and "#" in invitation
        await self.run(label, "save", "room-dir", "--directory", invitation, expect=1)
        await self.run("room-buyer", "save", "invitation", invitation)
        await self.order("room-buyer", "invitation")
        await self.run(label, "forget", "cluster")
        await self.run(label, "find", "--public", expect=1)
        await self.run(label, "forget", "barn")
        await self.run("room-buyer", "forget", "invitation")
        assert "buyer" in await self.run("room-buyer", "status")
        print("PASS public buying and selling without addresses · private room on public relay · saved orders remain", flush=True)

    async def pool_failover(self):
        label = "moved-provider"
        relays = {}
        for name in ("east", "west"):
            proc = await self.start(name, "pool", "--public")
            link = await self.read(proc, "Pool link")
            relays[link.split("/")[3]] = proc
            await self.run(label, "save", name, "--directory", link)
        result = await self.order(label, public=True, relays=relays)
        assert "Reconnected to the same provider" in result, result
        print("PASS original relay stopped after reservation · same provider and invoice · one payment", flush=True)

    async def relay_limits(self):
        label = "limit"
        first = await self.start(label, "pool", "--public", "--relay-limit", "8MiB")
        link = await self.read(first, "Pool link")
        await self.order("metered", link, relay_only=True)
        first.send_signal(signal.SIGINT)
        tail = await self.finish(first)
        billed = re.search(r"([0-9]+) bytes charged", tail)
        assert billed and 1_000_000 < int(billed[1]) < 8 << 20, tail
        second = await self.start(label, "pool", "--public")
        status = await self.read(second, "UTC ·")
        assert f"{billed[1]} bytes charged" in status, status
        second_link = await self.read(second, "Pool link")
        assert second_link.split("/")[-1] == link.split("/")[-1]
        direct = await self.order("direct-path", second_link)
        second.send_signal(signal.SIGINT)
        detail = await self.finish(second)
        after = int(re.search(r"([0-9]+) bytes charged", detail)[1])
        sent = after - int(billed[1])
        if "Transfer · direct encrypted connection" in direct:
            assert 0 < sent < 128 << 10, (sent, direct)
        else:
            assert "Continuing over the encrypted relay" in direct and sent > 1_000_000, (sent, direct)
        print(f"PASS delivery path · relay-only {billed[1]} bytes · automatic {sent} bytes through relay", flush=True)
        second = await self.start(label, "pool", "--public")
        second_link = await self.read(second, "Pool link")
        tiny = await self.start("limit-tiny", "pool", "--public", "--relay-limit", "10KiB")
        small = await self.read(tiny, "Pool link")
        await self.start("limit-offer", "earn", "--pool", small,
                         "--price", "0.01", "--payout", address(SELLER))
        for _ in range(25):
            if "per member" in await self.run(label, "offers", small):
                break
            await asyncio.sleep(0.2)
        reject = await self.run(label, "hire", small, "--preview", "--budget", "0.1", expect=1)
        assert "room to relay" in reject and "Send to" not in reject, reject
        seed = await self.start("introduce-only", "pool", "--public", "--peer", second_link, "--relay-limit", "0")
        link = await self.read(seed, "Pool link")
        live = await self.run(label, "find", "--public", "--directory", link)
        assert second_link in live and link not in live, live
        assert "only making introductions" in await self.run(label, "offers", link, expect=1)
        print("PASS relay allowance survived restart · over-budget hire stopped before deposit · discovery stayed available",
              flush=True)

    async def shared(self):
        board = await self.start("public", "pool", "--public")
        link = await self.read(board, "Pool link")
        base = ["earn", "--pool", link, "--price", "0.000000000123"]
        error = await self.run("unsafe", *base, "--payout", address(SELLER), "--allow-wallet", expect=1)
        assert "prepaid" in error, error
        idle = await self.start("idle", *base, "--payout", address(SELLER))
        await self.read(idle, "Joining pool")
        for _ in range(20):
            if "per member" in await self.run("public", "offers", link):
                break
            await asyncio.sleep(0.1)
        else:
            raise AssertionError("Provider never appeared in the pool")
        await asyncio.wait_for(self.pause_provider(idle), 4)
        for _ in range(20):
            if "per member" not in await self.run("public", "offers", link):
                break
            await asyncio.sleep(0.1)
        else:
            raise AssertionError("The pool still advertises a paused provider")
        print("PASS idle provider paused and disappeared from public offers", flush=True)
        await self.split_order(link, base)
        await self.split_order(link, base, fill=True)

    async def split_order(self, link, base, fill=False):
        label = "public-fill" if fill else "public"
        providers = [SELLER, bytes32(b"t" * 32)]
        sellers = [await self.start(f"public-{i}", *base, "--auto-settle", "--payout", address(p))
                   for i, p in enumerate(providers)]
        for seller in sellers:
            await self.read(seller, "Joining pool")
        for _ in range(24):
            listing = await self.run("public", "offers", link)
            if listing.count("per member") == 2:
                break
            await asyncio.sleep(0.1)
        assert listing.count("per member") == 2, listing
        request = ["hire", link, "--budget", "0.000000000369"]
        if fill:
            dest, farm, _ = await self.start_farm(label, groups=1, members=2, pace="unlimited", remote=True)
            request.extend(["--fill", dest])
            units = "--members"
        else:
            units = "-n"
        reject = await self.run(label, *request, link, units, 3, "--preview", expect=1)
        assert "2 of 3" in reject, reject
        quote = await self.run(label, *request, units, 2, "--preview")
        assert "providers  2" in quote and "0.000000000246 TXCH" in quote, quote
        menu = await self.start(label, answers=[*(["8", dest] if fill else ["2"]), link, "", "2", "no"])
        shown = await self.finish(menu)
        assert "providers  2" in shown and "0.000000000246 TXCH plotting price" in shown, shown
        assert "Send to" not in shown
        if not fill:
            dest = self.folder / "public output"
            dest.mkdir()
            request.extend(["-f", FARMER, "-c", POOL, "-o", dest])
        rejected = await self.run(label, *request, units, 2, "--refund", address(providers[1]), expect=1)
        assert "provider payout" in rejected and "Send to" not in rejected, rejected
        assert "No orders" in await self.run(label, "status")
        buyer = await self.start(label, *request, units, 2, "--refund", address(BUYER))
        invoices = [decode_puzzle_hash(await self.read(buyer, "Send to")) for _ in sellers]
        assert len(set(invoices)) == 2
        async with self.chain.lock:
            coins = [await self.chain.fund(inner, 123) for inner in invoices]
        result = await self.finish(buyer)
        if fill:
            assert result.count("fill accepted member 1 of 1") == 2, result
            activity = await self.finish(farm)
            assert activity.count("Accepted hired member") == 2, activity
            path, = dest.glob("*.gplot")
            await self.verify_farm_group(path, 2)
        else:
            assert result.count("provider acknowledged file 1") == 2, result
            assert len(list(dest.glob("*.gplot"))) == 2
        for seller in sellers:
            result = await self.finish(seller)
            assert "Submitted" in result, result
        outputs = await self.chain.client.get_coin_records_by_parent_ids([c.name() for c in coins])
        assert len(outputs) == 2
        assert {r.coin.puzzle_hash: r.coin.amount for r in outputs} == dict.fromkeys(providers, 123)
        print(f"PASS {label} · one budget, two providers, two confirmed direct payouts", flush=True)

    async def expired(self):
        # Reuse a tested invoice with a fresh simulator coin. Advancing only
        # SpendSim's clock exercises the deadline independently of the CLI.
        original, = self.chain.submitted[0].coin_spends
        coin = await self.chain.fund(original.coin.puzzle_hash, original.coin.amount)
        puzzle = Program.from_bytes(bytes(original.puzzle_reveal))
        solution = Program.to([0, 0, bytes32.zeros, coin.amount, 0])
        refund = SpendBundle([make_spend(coin, puzzle, solution)], G2Element())
        status, reason = await self.chain.client.push_tx(refund)
        assert status != MempoolInclusionStatus.SUCCESS and "ASSERT_SECONDS_ABSOLUTE" in str(reason), reason
        self.chain.sim.pass_time(uint64(2 * 86400))
        await self.chain.farm()
        # The user's wall clock has not moved. A non-transaction peak must
        # still pick the last transaction block's time.
        self.chain.non_transaction_blocks = 1
        result = await self.run("escrow", "refund", await self.order_id("escrow"),
                                "--coin", coin.name().hex(), "--submit")
        assert "Submitted" in result, result
        self.chain.non_transaction_blocks = 0
        outputs = await self.chain.client.get_coin_records_by_parent_ids([coin.name()])
        assert [(r.coin.puzzle_hash, r.coin.amount) for r in outputs] == [(BUYER, coin.amount)]
        print("PASS chain clock · no early refund, full buyer refund after expiry", flush=True)

    async def undo(self, use_cat=False):
        label = "undo-cat" if use_cat else "undo"
        cat = None
        target = BUYER
        if use_cat:
            origin = await self.chain.source()
            tail = GenesisById.construct([Program.to(origin.name())])
            cat = (origin, tail)
            target = construct_cat_puzzle(CAT_MOD, tail.get_tree_hash(), BUYER).get_tree_hash_precalc(BUYER)
        buyer, seller, order, invoice, dest = await self.begin(label, 1, cat=cat)
        coin = await self.chain.fund(invoice, 123, cat, confirm=False)
        # The confirmation count alone would let the worker start. The
        # latest transaction block is still within the buyer's undo window.
        self.chain.non_transaction_blocks = 6
        await self.read(buyer, "to undo, run")
        assert "Buyer can undo" in await self.run(label, "status", order, "--chain")
        before = len(self.chain.submitted)
        preview = await self.run(label, "undo", order)
        assert "Preview only" in preview and address(BUYER) in preview, preview
        assert "Submitted" not in await self.run(label, "refund", order, "--submit")
        assert before == len(self.chain.submitted)
        self.chain.non_transaction_blocks = 0
        await self.chain.farm(2)
        if use_cat:
            result = await self.run(label, "undo", order, "--submit")
        else:
            result = await self.finish(await self.start(label, answers=["5", "1", "6", "yes"]))
        assert "Submitted" in result, result
        result = await self.finish(buyer)
        assert "deposit was returned" in result and "files accepted" not in result, result
        await self.pause_provider(seller)
        assert not list(dest.glob("*.gplot"))
        outputs = await self.chain.client.get_coin_records_by_parent_ids([coin.name()])
        assert [(r.coin.puzzle_hash, r.coin.amount) for r in outputs] == [(target, 123)]
        assert "Submitted" not in await self.run(label, "undo", order, "--submit")
        assert len(self.chain.submitted) == before + 1
        print(f"PASS {label} · signed return, no file started, repeated undo safe", flush=True)

    async def undo_cutoff(self):
        label = "cutoff"
        buyer, seller, order, invoice, dest = await self.begin(label, 1)
        await self.chain.fund(invoice, 123, confirm=False)
        await self.chain.farm(2)
        self.chain.hold_spend = True
        result = await self.run(label, "undo", order, "--submit", expect=1)
        self.chain.hold_spend = False
        assert "not accepted" in result and self.chain.held is not None, result
        await self.chain.farm()
        status, reason = await self.chain.client.push_tx(self.chain.held)
        assert status != MempoolInclusionStatus.SUCCESS and "ASSERT_BEFORE_HEIGHT" in str(reason), reason
        result = await self.run(label, "undo", order, "--submit")
        assert "undo window closed" in result and "Submitted" not in result, result
        await self.chain.farm(3)
        assert "Verified" in await self.finish(buyer)
        await self.finish(seller)
        assert len(list(dest.glob("*.gplot"))) == 1
        assert "Submitted" in await self.run(label, "settle", order, "--submit")
        print("PASS undo cutoff · late spend rejected by consensus and provider paid after delivery", flush=True)

    async def undo_at_prompt(self, late=False):
        label = "late" if late else "interactive"
        seller = await self.start(label, "earn", "--price", "0.000000000123", "--payout", address(SELLER))
        link = await self.read(seller, "Provider link")
        dest = self.folder / label
        dest.mkdir()
        buyer = await self.start(label, answers=[
            "2", link, "", "yes", FARMER, POOL, address(BUYER), dest, "yes"], interactive=True)
        invoice = decode_puzzle_hash(await self.read(buyer, "Send to"))
        before = len(self.chain.submitted)
        coin = await self.chain.fund(invoice, 123, confirm=False)
        await self.read(buyer, "Type undo and press Enter")
        if late:
            await self.chain.farm(6)
        buyer.stdin.write(b"undo\n")
        await buyer.stdin.drain()
        if late:
            buyer.stdin.close()
            result = await self.finish(buyer, expect=1)
            assert "undo window closed" in result and "Nothing submitted" in result, result
            assert len(self.chain.submitted) == before
            assert not list(dest.glob("*.gplot"))
            await self.pause_provider(seller)
            print("PASS late terminal undo · no stale spend or unintended plotting", flush=True)
            return
        await self.read(buyer, "Submitted")
        buyer.stdin.close()
        assert "deposit was returned" in await self.finish(buyer)
        await self.pause_provider(seller)
        assert not list(dest.glob("*.gplot"))
        assert len(self.chain.submitted) == before + 1
        outputs = await self.chain.client.get_coin_records_by_parent_ids([coin.name()])
        assert [(r.coin.puzzle_hash, r.coin.amount) for r in outputs] == [(BUYER, 123)]
        print("PASS terminal · undo in place while the buyer waits for confirmation", flush=True)

    async def duplicate_deposit(self):
        label = "duplicate"
        buyer, seller, order, invoice, dest = await self.begin(label, 1)
        await self.interrupt(buyer)
        first = await self.chain.fund(invoice, 123, confirm=False)
        second = await self.chain.fund(invoice, 123, confirm=False)
        assert first.name() != second.name()
        before = len(self.chain.submitted)
        result = await self.run(label, "resume", order, expect=1)
        assert "Several deposits" in result and "Send to" not in result, result
        result = await self.run(label, "undo", order, "--submit", expect=1)
        assert "Nothing submitted" in result and all(c.name().hex() in result for c in (first, second)), result
        assert len(self.chain.submitted) == before
        result = await self.run(label, "undo", order, "--coin", second.name().hex(), "--submit")
        assert "Submitted" in result and len(self.chain.submitted) == before + 1
        result = await self.run(label, "resume", order)
        assert "Send to" not in result and "Verified" in result, result
        await self.finish(seller)
        assert len(list(dest.glob("*.gplot"))) == 1
        assert "Submitted" in await self.run(label, "settle", order, "--submit")
        rows = await self.chain.client.get_coin_records_by_parent_ids([first.name(), second.name()])
        assert len(rows) == 2
        assert {row.coin.parent_coin_info: row.coin.puzzle_hash for row in rows} == {
            first.name(): SELLER, second.name(): BUYER}
        print("PASS duplicate · selected return, original pays once, no second payment prompt", flush=True)

    async def partial(self):
        buyer, seller, order, invoice, dest = await self.begin("partial", 3)
        coin = await self.chain.fund(invoice, 369)
        await self.read(buyer, "provider acknowledged file 1")
        await self.interrupt(buyer)
        # A stopped buyer must still be able to release the unearned amount
        # after the provider has started, or even finished, the next file.
        result = await self.run("partial", "cancel", order)
        assert "stopped" in result, result
        assert len(list(dest.glob("*.gplot"))) == 1
        result = await self.run("partial", "settle", order, "--submit")
        assert "Submitted" in result, result
        outputs = await self.chain.client.get_coin_records_by_parent_ids([coin.name()])
        assert {r.coin.puzzle_hash: r.coin.amount for r in outputs} == {SELLER: 123, BUYER: 246}
        if seller.returncode is None:
            seller.terminate()
            await seller.wait()
        print("PASS partial escrow close pays only accepted work and returns change", flush=True)

    async def resume_wallet(self):
        buyer, seller, order, invoice, dest = await self.begin("resume", 1, wallet=True)
        await self.interrupt(buyer)
        plot, = dest.glob("*.gplot")
        original = plot.read_bytes()
        mounted = dest.with_name("unmounted")
        dest.rename(mounted)
        dest.mkdir()
        # The same path on a different disk is unsafe even if the file matches.
        plot.write_bytes(original)
        error = await self.run("resume", "resume", order, expect=1)
        assert "mount changed" in error and "Send to" not in error and plot.read_bytes() == original, error
        plot.unlink()
        dest.rmdir()
        mounted.rename(dest)
        changed = original[:-1] + bytes([original[-1] ^ 1])
        plot.write_bytes(changed)
        error = await self.run("resume", "resume", order, expect=1)
        assert "signed delivery" in error and "Send to" not in error and plot.read_bytes() == changed, error
        plot.write_bytes(original)
        duplicate = dest / "duplicate.gplot"
        duplicate.write_bytes(original)
        error = await self.run("resume", "resume", order, expect=1)
        assert "Multiple copies" in error and "Send to" not in error, error
        assert str(plot) in error and str(duplicate) in error, error
        assert plot.read_bytes() == duplicate.read_bytes() == original
        duplicate.unlink()
        partial = plot.rename(dest / "unfinished.part")
        error = await self.run("resume", "resume", order, expect=1)
        assert "needs a .gplot extension" in error and "Send to" not in error, error
        moved = partial.rename(dest / "renamed.gplot")
        # A neighboring file, even one at the old name, must never be replaced.
        plot.write_bytes(b"unrelated data")
        duplicate.write_bytes(original)
        error = await self.run("resume", "resume", order, expect=1)
        assert "Multiple copies" in error and "Send to" not in error, error
        duplicate.unlink()
        coin = await self.chain.fund(invoice, 123, confirm=False)
        buyer = await self.start("resume", "resume", order)
        output = []
        while True:
            line = (await asyncio.wait_for(buyer.stdout.readline(), 30)).decode()
            assert line, output
            output.append(line)
            if "payment detected" in line:
                break
        assert "Send to" not in "".join(output), output
        await self.interrupt(buyer)
        self.chain.hide_coin = coin
        missing = await self.run("resume", "resume", order, expect=1)
        assert "disappeared" in missing and "Send to" not in missing, missing
        self.chain.hide_coin = None
        await self.chain.farm(6)
        result = await self.run("resume", "resume", order)
        assert "provider acknowledged file" in result and "Send to" not in result
        assert "Submitted" in await self.run("resume", "settle", order, "--submit")
        assert set(dest.iterdir()) == {moved, plot}
        assert moved.read_bytes() == original and plot.read_bytes() == b"unrelated data"
        await self.finish(seller)
        print("PASS changed folder, duplicate and changed delivery refused, renamed file resumed without another payment", flush=True)

    async def wallet_invoices(self):
        label = "invoices"
        buyer, seller, order, first, dest = await self.begin(label, 2, wallet=True)
        first_coin = await self.chain.fund(first, 123)
        second = decode_puzzle_hash(await self.read(buyer, "Send to"))
        assert first != second
        second_coin = await self.chain.fund(second, 123)
        await self.finish(buyer)
        await self.finish(seller)
        assert len(list(dest.glob("*.gplot"))) == 2
        before = len(self.chain.submitted)
        lookups = len(self.chain.invoice_lookups)
        result = await self.run(label, "settle", order, "--coin", second_coin.name().hex(), "--submit")
        assert "Submitted" in result and self.chain.invoice_lookups[lookups:] == [[first, second]], result
        assert self.chain.submitted[-1].coin_spends[0].coin == second_coin
        result = await self.run(label, "settle", order, "--submit")
        assert "Submitted" in result and "Settled" in result and len(self.chain.submitted) == before + 2, result
        assert self.chain.submitted[-1].coin_spends[0].coin == first_coin
        status = await self.run(label, "status", order, "--chain")
        assert status.count("Settled") == 4, status  # both profiles on the same computer
        print("PASS wallet order · separate payments matched by invoice in one lookup, no double settlement", flush=True)

    async def lost_final_reply(self, wallet=False, fill=False, partial=False):
        self.chain.rates = [9, 6, 5]
        if fill:
            label = "lost-fill"
            staging = self.folder / "temporary members"
            staging.mkdir()
            seller = await self.start(label, "earn", "--price", "0.000000000123",
                                      "--payout", address(SELLER), "--auto-settle")
            link = await self.read(seller, "Provider link")
            dest, farm, _ = await self.start_farm(label, groups=1, members=1, pace="unlimited", remote=True)
            buyer = await self.start(label, "hire", link, "--fill", dest, "--temp-dir", staging,
                                     "--budget", "0.000000000123", "--refund", address(BUYER))
            invoice = decode_puzzle_hash(await self.read(buyer, "Send to"))
            order = await self.order_id(label)
        else:
            label = "lost-partial" if partial else "lost-wallet" if wallet else "lost"
            buyer, seller, order, invoice, dest = await self.begin(
                label, 2 if partial else 1, wallet=wallet, seller_args=("--auto-settle",))
        journal, = (self.folder / f"xchplot2/market/Simulator-buyer-{label}").glob(f"{order}*.json")
        allowance = json.loads(journal.read_text())["request"]["body"]["fee_allowance"]
        assert allowance == 288_000_000

        async def disconnect():
            # The provider checks the coin after receiving the buyer's
            # signature, before acknowledging it. Drop the buyer here.
            record = json.loads(journal.read_text())
            if record["completed"] and not record["local"]["delivered_receipts"]:
                self.chain.before_coin_read = None
                buyer.kill()
                await buyer.wait()

        self.chain.before_coin_read = disconnect
        unused = 123 if partial else 0
        coin = await self.chain.fund(invoice, 123 + unused + allowance)
        await self.finish(buyer, expect=-signal.SIGKILL)
        if partial:
            await self.read(seller, "files authorized  1/2")
            await self.pause_provider(seller)
            await self.run(label, "cancel", order, "--provider")
            closing = await self.run(label, "settle", order, "--submit")
        else:
            closing = await self.finish(seller)
        assert "Submitted" in closing and "standard ·" in closing, closing
        outputs = await self.chain.client.get_coin_records_by_parent_ids([coin.name()])
        amounts = {r.coin.puzzle_hash: r.coin.amount for r in outputs}
        assert amounts[SELLER] == 123 and unused < amounts[BUYER] < unused + allowance
        if fill:
            assert "Accepted hired member" in await self.finish(farm)
            staging.rename(self.folder / "disconnected staging drive")
        result = await self.run(label, "resume", order)
        expected = "confirmed settlement" if partial else "full payout is confirmed"
        assert expected in result and "Send to" not in result, result
        assert len(list(dest.glob("*.gplot"))) == 1
        status = await self.run(label, "status")
        assert "receipts acknowledged  1" in status, status
        if partial:
            assert "buyer · stopped" in status and "Continue with" not in status, status
        self.chain.rates = [0, 0, 0]
        print(f"PASS {label} final reply · buyer recovered from a confirmed payout with provider offline", flush=True)

    async def unacknowledged(self):
        buyer, seller, order, _, dest = await self.begin("stop", 3, wallet=True)
        await self.interrupt(buyer)
        await self.run("stop", "cancel", order)
        assert "unacknowledged" in await self.finish(seller)
        assert len(list(dest.glob("*.gplot"))) == 1
        print("PASS provider stopped automatically after one unacknowledged delivery", flush=True)

    async def cancel_before_fetch(self):
        for label, mode in [("stop-before-fetch", "--auto-settle"), ("stop-confirming", "--continuous"),
                            ("stop-manual", None)]:
            buyer, seller, order, invoice, dest = await self.begin(label, 1, seller_args=(mode,) if mode else ())
            if mode == "--auto-settle":
                review = await self.finish(await self.start(label, answers=["5", "1", "4", "no"]))
                assert "Ctrl+C" in review and "automatically settle" in review, review
                review = await self.finish(await self.start(label, answers=["5", "2", "4", "no"]))
                assert "Pause earn" in review, review
            await self.interrupt(buyer)
            # Neither party has seen this payment yet. Cancelling must still
            # let an automatic seller return it after confirmation.
            before = len(self.chain.submitted)
            continuous = mode == "--continuous"
            deposit = await self.chain.fund(invoice, 123, confirm=mode == "--auto-settle")
            if not mode:
                buyer = await self.start(label, "resume", order)
                await self.read(buyer, "payment detected")
                await self.interrupt(buyer)
                await self.chain.farm(6)
            # A failed lookup isn't evidence of an empty invoice. Only a
            # manual seller can stop now and check the deposit later.
            self.chain.synced = False
            try:
                result = await self.run(label, "cancel", order, expect=1 if mode else 0)
                if mode:
                    assert "cancellation unconfirmed" in result and f"cancel {order}" in result, result
                    await self.read(seller, "cancellation pending")
                    status = await self.run(label, "status", order)
                    assert "buyer · awaiting deposit" in status and "provider · awaiting deposit" in status, status
                    resume = next(line.split("Continue with ")[1] for line in status.splitlines() if "Continue with " in line)
                    assert shlex.split(resume) == [str(self.exe), "market", "--network", self.network, "--profile", label,
                                                   "--chia-executable", str(self.shim), "--chia-root", str(self.folder),
                                                   "resume", order], resume
                    assert f"Use {resume.rsplit(' resume ', 1)[0]} status {order} --chain" in status, status
                else:
                    assert "stopped" in result, result
                assert len(self.chain.submitted) == before
                if continuous:
                    await self.pause_provider(seller)
            finally:
                self.chain.synced = True
            route = ()
            if continuous:
                seller = await self.start(label, "earn", "--price", "0.000000000123", "--payout", address(SELLER),
                                          mode, "--max-members", 1, "--listen", "127.0.0.1:0")
                await self.read(seller, "Resuming order")
                route = ("--link", await self.read(seller, "Provider link"))
            if mode:
                stop = await self.start(label, "cancel", order, *route)
                if continuous:
                    await self.read(stop, "waiting for the provider's node")
                    assert len(self.chain.submitted) == before
                    await self.chain.farm(6)
                assert "stopped" in await self.finish(stop)
                await self.read(seller, "Ready for the next prepaid order" if continuous else "Submitted")
            await self.pause_provider(seller)
            if not mode:
                assert "Submitted" in await self.run(label, "settle", order, "--submit")
            rows = await self.chain.client.get_coin_records_by_parent_ids([deposit.name()])
            assert [(r.coin.puzzle_hash, r.coin.amount) for r in rows] == [(BUYER, 123)]
            assert len(self.chain.submitted) == before + 1 and not list(dest.glob("*.gplot"))
        print("PASS cancelled before fetch · unsynced seller retry and manual stop returned payment once", flush=True)

    async def cancel_during_confirmation(self, returned=False, duplicate=False):
        label = "stop-duplicate" if duplicate else "stop-returned" if returned else "stop-delayed"
        buyer, seller, order, invoice, dest = await self.begin(label, 1, seller_args=("--continuous",))
        await self.interrupt(buyer)
        before = len(self.chain.submitted)
        deposit = await self.chain.fund(invoice, 123, confirm=False)
        payments = [deposit.name()]
        buyer = await self.start(label, "resume", order)
        await self.read(buyer, "payment detected")
        await self.interrupt(buyer)
        if returned or duplicate:
            # Undo in another terminal leaves the original buyer journal
            # pointing at the now spent payment.
            assert "Submitted" in await self.run(label, "undo", order, "--submit")
            if duplicate:
                # Another transfer arrives while the buyer still remembers
                # the returned coin. Neither side may switch to the new one.
                extra = await self.chain.fund(invoice, 123, confirm=False)
                payments.append(extra.name())
                result = await self.run(label, "cancel", order, expect=1)
                assert "cancellation unconfirmed" in result and f"status {order} --chain" in result, result
                status = await self.run(label, "status", order, "--chain")
                assert "Several deposits" in status and f"undo {order} --coin {extra.name().hex()}" in status, status
                assert "provider · awaiting deposit" in status, status
                result = await self.run(label, "resume", order, expect=1)
                assert "Several deposits" in result and "Send to" not in result, result
                assert len(self.chain.submitted) == before + 1
                assert "Submitted" in await self.run(label, "undo", order, "--coin", extra.name().hex(), "--submit")
            stop = await self.start(label, "cancel", order)
        else:
            # Only the buyer has seen this payment. A lagging provider
            # must keep the reservation until its own node catches up.
            self.chain.hide_coin = deposit
            try:
                stop = await self.start(label, "cancel", order)
                await self.read(stop, "waiting for the provider's node")
                assert len(self.chain.submitted) == before
                status = await self.run(label, "status", order)
                assert "buyer · payment detected" in status and "provider · awaiting deposit" in status, status
            finally:
                self.chain.hide_coin = None
            await self.chain.farm(6)
        assert "stopped" in await self.finish(stop)
        await self.read(seller, "Ready for the next prepaid order")
        await self.pause_provider(seller)
        rows = await self.chain.client.get_coin_records_by_parent_ids(payments)
        assert {r.coin.parent_coin_info: (r.coin.puzzle_hash, r.coin.amount) for r in rows} == {
            payment: (BUYER, 123) for payment in payments}
        assert len(self.chain.submitted) == before + len(payments) and not list(dest.glob("*.gplot"))
        print(f"PASS {label} · cancelled after detecting payment, deposits returned and no plotting", flush=True)

    async def pause_during_fetch(self, cancel=False):
        label = "pause-cancel" if cancel else "pause"
        buyer, provider, order, invoice, dest = await self.begin(
            label, 1, seller_args=("--continuous",) if cancel else ())
        await self.interrupt(buyer)
        deposit = await self.chain.fund(invoice, 123)
        waiting = asyncio.Event()
        release = asyncio.Event()
        reads = 0

        async def hold_provider():
            nonlocal reads
            reads += 1
            # The buyer sees the funding first. Pause the provider's independent
            # confirmation so the buyer is waiting for its first file.
            if reads == 2:
                waiting.set()
                await asyncio.wait_for(release.wait(), 8)

        self.chain.before_coin_read = hold_provider
        try:
            pending = await self.start(label, "resume", order)
            await asyncio.wait_for(waiting.wait(), 12)
            await asyncio.wait_for(self.interrupt(pending), 4)
            assert not list(dest.glob("*.gplot"))
        finally:
            self.chain.before_coin_read = None
            release.set()
        await self.read(provider, "plotting file")
        if cancel:
            await self.run(label, "cancel", order)
            stopped = await self.finish(provider)
            assert "unacknowledged" in stopped and "Ready for the next" not in stopped, stopped
            outputs = await self.chain.client.get_coin_records_by_parent_ids([deposit.name()])
            assert {r.coin.puzzle_hash: r.coin.amount for r in outputs} == {BUYER: 123}
            print("PASS continuous · unacknowledged delivery halted work, full deposit returned", flush=True)
            return
        result = await self.run(label, "resume", order)
        assert "provider acknowledged file" in result and "Send to" not in result, result
        assert "plotting file" not in await self.finish(provider)
        assert len(list(dest.glob("*.gplot"))) == 1
        assert "Submitted" in await self.run(label, "settle", order, "--submit")
        print("PASS interrupted fetch resumed with one plot, one deposit and one receipt", flush=True)

    async def delayed_confirmation(self):
        label = "delayed"
        buyer, seller, order, invoice, dest = await self.begin(label, 1)
        await self.interrupt(buyer)
        coin = await self.chain.fund(invoice, 123)
        lookups = 0

        async def delayed():
            nonlocal lookups
            lookups += 1
            # The first lookup is the buyer's, the second the provider's.
            self.chain.hide_coin = coin if lookups == 2 else None

        self.chain.before_coin_read = delayed
        try:
            buyer = await self.start(label, "resume", order)
            await self.read(buyer, "Waiting for the provider's node")
            assert not list(dest.iterdir())
            result = await self.finish(buyer)
            assert "provider acknowledged file" in result and "Send to" not in result, result
        finally:
            self.chain.before_coin_read = None
            self.chain.hide_coin = None
        assert (await self.finish(seller)).count("plotting file") == 1
        assert "Submitted" in await self.run(label, "settle", order, "--submit")
        print("PASS provider node caught up without a second payment or premature work", flush=True)

    async def interrupted_transfer(self):
        # The relay only connects two local test processes. Close the first
        # stream carrying a file, after several TLS records have passed.
        dropped = False
        lengths = []

        async def relay(buyer, down):
            nonlocal dropped
            provider, up = await asyncio.open_connection("127.0.0.1", seller_port)

            async def requests():
                while data := await buyer.read(65536):
                    up.write(data)
                    await up.drain()
                up.close()

            outgoing = asyncio.create_task(requests())
            count = 0
            try:
                while data := await provider.read(16384):
                    down.write(data)
                    await down.drain()
                    count += len(data)
                    if count >= 256 * 1024 and not dropped:
                        dropped = True
                        break
            except ConnectionError:
                pass
            finally:
                if count > 128 * 1024:
                    lengths.append(count)
                down.close()
                up.close()
                outgoing.cancel()
                await asyncio.gather(outgoing, return_exceptions=True)

        with socket.socket() as reserved:
            reserved.bind(("127.0.0.1", 0))
            seller_port = reserved.getsockname()[1]
            server = await asyncio.start_server(relay, host="127.0.0.1", port=0)
        async with server:
            buyer, seller, order, invoice, dest = await self.begin("transfer", 1, seller_args=(
                "--listen", f"127.0.0.1:{seller_port}", "--advertise", f"127.0.0.1:{server.sockets[0].getsockname()[1]}"))
            await self.chain.fund(invoice, 123)
            result = await self.finish(buyer)
            served = await self.finish(seller)
        plot, = dest.glob("*.gplot")
        assert dropped and re.search(r"Resuming after [1-9][0-9]* of", result), result
        assert len(lengths) == 2 and lengths[1] < plot.stat().st_size, lengths
        assert served.count("plotting file") == 1 and "files authorized  1/1" in served, served
        assert "Submitted" in await self.run("transfer", "settle", order, "--submit")
        print("PASS disconnected file transfer continued at the verified order offset without replotting", flush=True)

    async def move_provider(self):
        buyer, seller, order, invoice, dest = await self.begin("move", 1, wallet=True)
        await self.interrupt(buyer)
        await self.pause_provider(seller)
        paused = await self.run("move", "resume", order, expect=1)
        assert "Could not confirm the saved reservation" in paused and "Send to" not in paused, paused
        args = ["earn", "--allow-wallet", "--price", "0.000000000123", "--payout", address(SELLER)]
        other = await self.start("other", *args)
        wrong = await self.read(other, "Provider link")
        error = await self.run("move", "resume", order, "--link", wrong, expect=1)
        assert "identity changed" in error, error
        await self.pause_provider(other)
        restarted = await self.start("move", *args)
        link = await self.read(restarted, "Provider link")
        await self.chain.fund(invoice, 123)
        result = await self.finish(await self.start("move", answers=["5", "1", "5", link]))
        assert "provider acknowledged file" in result and "Send to" not in result, result
        assert "plotting file" not in await self.finish(restarted)
        assert "Submitted" in await self.run("move", "settle", order, "--submit")
        assert len(list(dest.glob("*.gplot"))) == 1
        print("PASS route change · same provider resumed on another port, other identity refused", flush=True)

    async def release(self):
        buyer, seller, order, invoice, dest = await self.begin("release", 1)
        await self.interrupt(buyer)
        resumed = await self.start("release", "resume", order)
        assert decode_puzzle_hash(await self.read(resumed, "Send to")) == invoice
        await self.interrupt(resumed)
        await self.pause_provider(seller)
        paused = await self.run("release", "resume", order, expect=1)
        assert "Could not confirm the saved reservation" in paused and "Send to" not in paused, paused
        # A payment sent from the original invoice can still arrive.
        # The provider must be able to return it without plotting.
        coin = await self.chain.fund(invoice, 123)
        assert "Provider stopped" in await self.run("release", "cancel", order, "--provider")
        assert "Submitted" in await self.run("release", "settle", order, "--submit")
        outputs = await self.chain.client.get_coin_records_by_parent_ids([coin.name()])
        assert [(r.coin.puzzle_hash, r.coin.amount) for r in outputs] == [(BUYER, 123)]
        assert not list(dest.glob("*.gplot"))
        print("PASS provider cancellation returned a stranded deposit before expiry", flush=True)

    async def guided(self):
        label = "guided"
        cost = ["4", "100", "250", "0.15", "no", "20", "25"]
        for args, choices in ((["estimate"], [""]), ([], ["7", ""])):
            result = await self.finish(await self.start(label, *args, answers=[*choices, *cost]))
            assert "Suggested rate" in result and "Provider link" not in result, result
        result = await self.finish(await self.start(label, answers=[
            "3", "", "continuous", "4", "2", "", "", *cost, "", address(SELLER), "", "no"]))
        assert "Suggested rate" in result and "resets after each confirmed payout" in result, result
        assert "up to 2 per file" in result and "Provider link" not in result, result
        for answer, scope in (("", "private"), ("public", "public")):
            decline = await self.finish(await self.start(label, answers=["4", answer, "no"]))
            assert f"{scope} pool?" in decline.lower() and "Pool link" not in decline, decline
        seller = await self.start(label, answers=[
            "3", "typo", "", "", "", "0.000000000123", address(SELLER), "not-a-link", "", "yes"])
        link = await self.read(seller, "Provider link")
        preview = await self.start(label, answers=["2", link, "", "no"])
        summary = await self.finish(preview)
        assert "0.000000000123 TXCH plotting price" in summary and "Send to" not in summary
        assert "No orders" in await self.run(label, "status")
        dest = self.folder / "guided output"
        dest.mkdir()
        buyer = await self.start(label, answers=["2", link, "", "yes", FARMER, POOL, address(BUYER), dest, "yes"])
        await self.read(buyer, "Wallet amount")
        payment = await self.read(buyer, "Send to")
        invoice = decode_puzzle_hash(payment)
        assert invoice not in (BUYER, SELLER, decode_puzzle_hash(POOL))
        while True:
            line = (await asyncio.wait_for(buyer.stdout.readline(), 10)).decode()
            assert line and "txch1" not in line, line
            if "Ctrl+C pauses" in line:
                break
        assert not list(dest.iterdir())
        await self.chain.fund(invoice, 123)
        result = await self.finish(buyer)
        assert "provider acknowledged file" in result
        await self.finish(seller)
        before = len(self.chain.submitted)
        review = await self.finish(await self.start(label, answers=["5", "2", "2", "no"]))
        assert "Nothing submitted" in review and len(self.chain.submitted) == before, review
        payment = await self.finish(await self.start(label, answers=["5", "2", "2", "yes"]))
        assert "Submitted" in payment and len(self.chain.submitted) == before + 1, payment
        history = await self.finish(await self.start(label, answers=["5", "1", "1"]))
        assert "Settled" in history, history
        assert len(list(dest.glob("*.gplot"))) == 1
        print("PASS terminal menus · declined preview reserved nothing, confirmed order paid provider", flush=True)

    async def incorrect(self):
        buyer, seller, order, invoice, dest = await self.begin("refund", 1, seller_args=("--continuous",))
        coin = await self.chain.fund(invoice, 122)
        assert "does not match" in await self.finish(buyer, expect=1)
        assert not list(dest.glob("*.gplot"))
        before = len(self.chain.submitted)
        assert "cancellation unconfirmed" in await self.run("refund", "cancel", order, expect=1)
        self.chain.wait_for_block = True
        try:
            result = await self.finish(await self.start("refund", answers=["5", "1", "2", "yes"]))
        finally:
            self.chain.wait_for_block = False
        assert "Submitted" in result, result
        await self.chain.farm()
        assert "cancellation unconfirmed" in await self.run("refund", "cancel", order, expect=1)
        await self.chain.farm(6)
        outputs = await self.chain.client.get_coin_records_by_parent_ids([coin.name()])
        assert [(r.coin.puzzle_hash, r.coin.amount) for r in outputs] == [(BUYER, 122)]
        # The returned transfer still prevents the buyer from being invoiced
        # again. The provider can release the reservation without another spend.
        retry = await self.run("refund", "resume", order, expect=1)
        assert "does not match" in retry and "Send to" not in retry, retry
        assert "stopped" in await self.run("refund", "cancel", order)
        await self.read(seller, "Ready for the next prepaid order")
        await self.pause_provider(seller)
        assert len(self.chain.submitted) == before + 1 and not list(dest.glob("*.gplot"))
        print("PASS mistaken deposit returned before expiry without starting work", flush=True)

    async def order(self, label, board=None, wallet=False, use_cat=False, public=False, relay_only=False, relays=None):
        app = not (wallet or board or public)
        asset = "XCH"
        unit = "0.000000000123"
        cap = "0.000000000246"
        cat = None
        if use_cat:
            origin = await self.chain.source()
            tail = GenesisById.construct([Program.to(origin.name())])
            cat = (origin, tail)
            asset = tail.get_tree_hash().hex()
            unit = "0.123"
            cap = "0.246"
        seller = await self.start(label, "earn", "--price", unit, "--payout", address(SELLER),
            "--max-members", 2, "--group-members", 2, "--asset", asset,
            *(["--pool", board] if board else []), *(["--allow-wallet"] if wallet else []),
            *(["--public"] if public else []), *(["--progress-json"] if app else []))
        if board or public:
            route = await self.read(seller, "Joining pool at ")
            link = "--public" if public else board
            for _ in range(12):
                if "per member" in await self.run(label, "offers", link):
                    break
                await asyncio.sleep(0.12)
        elif app:
            event = await self.event(seller, "invitation")
            assert event["kind"] == "provider"
            link = event["link"]
        else:
            link = await self.read(seller, "Provider link")
        dest = self.folder / f"plots with spaces {label}"
        dest.mkdir()
        purchase = ["hire", link, "--group-members", "2", "--collection", "7",
                    "--asset", asset, "--payment", "wallet" if wallet else "escrow"]
        if relay_only:
            purchase.append("--relay-only")
        preview = await self.run(label, *purchase, "--budget", cap, "--preview")
        assert "Preview only" in preview, preview
        if wallet:
            assert "Pay each file separately" in preview and "Total to deposit" not in preview, preview
        elif use_cat:
            assert re.search(r"Total to deposit +0\.246 CAT ", preview), preview
        rejected = await self.run(label, *purchase, "--budget", unit, "--preview", expect=1)
        assert "budget" in rejected, rejected
        before = len(self.chain.submitted)
        terms = [*purchase, "--budget", cap, "-f", FARMER, "-c", POOL,
                 "--refund", address(BUYER), "-o", dest]
        if not board and not public:
            # The app consumes structured terms. A refreshed offer can have a
            # new expiry but a changed order must require a fresh decision.
            listing = json.loads(await self.run(label, "offers", link, "--json"))
            provider, = listing["offers"]
            assert provider["price"] == unit and link not in json.dumps(listing)
            report = json.loads(await self.run(label, *terms, "--preview", "--json"))
            assert report["price"] == cap and report["liveFees"] and report["ready"]
            assert report["providers"][0]["id"] == provider["id"]
            assert link not in json.dumps(report)
            terms.extend(["--if-quote", report["quote"]])
            changed = terms.copy()
            changed[changed.index("--collection") + 1] = "8"
            rejected = await self.run(label, *changed, expect=1)
            assert "Nothing was reserved" in rejected, rejected
            assert not list(dest.iterdir()) and len(self.chain.submitted) == before
        buyer = await self.start(label, *terms, *(["--progress-json"] if app else []))
        if app:
            payment = await self.event(buyer, "invoice")
            assert payment["amount"] == cap and payment["invoice"] == 1
            assert payment["profile"] == label and link not in json.dumps(payment)
            invoice = decode_puzzle_hash(payment["send"])
        else:
            invoice = decode_puzzle_hash(await self.read(buyer, "Send to"))
        assert bool(list(dest.glob("*.gplot"))) == wallet
        if relays:
            first = relays[route.split()[0]]
            first.terminate()
            await first.communicate()
        deposit = await self.chain.fund(invoice, 246, cat)
        try:
            result = await self.finish(buyer)
        except Exception:
            if seller.returncode is None:
                seller.terminate()
            detail = (await seller.communicate())[0].decode(errors="replace")
            print("Provider diagnostic", detail, flush=True)
            raise
        assert "provider acknowledged file" in result, result
        delivered = result
        if relay_only:
            assert "direct encrypted connection" not in delivered and "directly from the provider" not in delivered, delivered
        await self.finish(seller)
        path, = dest.glob("*.gplot")
        data = path.read_bytes()
        assert data[:5] == b"PoS2\x02" and data[39:42] == b"\x02\x00\x07"
        assert data[51:83] == decode_puzzle_hash(POOL) and data[83:131] == bytes.fromhex(FARMER)
        assert not list(dest.glob("*.part"))
        status = await self.run(label, "status")
        assert f"2 members per file · {unit} " in status, status
        match = re.search(r"([a-f0-9]{12}) · provider", status)
        assert match, status
        order_id = match.group(1)
        journal = json.loads(await self.run(label, "status", order_id, "--json"))
        assert {row["role"] for row in journal["orders"]} == {"buyer", "provider"}
        assert all(row["authorized"] == cap and row["accepted"] == 1 for row in journal["orders"])
        assert link == "--public" or link not in json.dumps(journal)
        preview = await self.run(label, "settle", order_id)
        assert "Preview only" in preview and len(self.chain.submitted) == before
        early = await self.run(label, "refund", order_id, "--submit")
        assert "Refund available" in early and len(self.chain.submitted) == before
        if app or use_cat:
            chain = json.loads(await self.run(label, "status", order_id, "--chain", "--json"))
            assert chain["chain"] and link not in json.dumps(chain)
            assert any(row["coin"] == deposit.name().hex()
                       for order in chain["orders"] for payment in order["invoices"] for row in payment["deposits"])
            action = ("settle", order_id, "--json")
            review = json.loads(await self.run(label, *action))
            assert review["market"] and review["settlement"] == "payout" and len(review["transactions"]) == 1
            refused = await self.run(label, *action, "--submit", "--if-quote", "00" * 32, expect=1)
            assert "Nothing was submitted" in refused and len(self.chain.submitted) == before
            result = json.loads(await self.run(label, *action, "--submit", "--if-quote", review["quote"]))
            assert len(result["submitted"]) == 1
        else:
            result = await self.run(label, "settle", order_id, "--submit")
            assert "Submitted" in result, result
        assert len(self.chain.submitted) == before+1
        funding, = self.chain.submitted[-1].coin_spends
        assert funding.coin == deposit
        result = await self.run(label, "settle", order_id, "--submit")
        assert "Settled" in result and len(self.chain.submitted) == before+1, result
        outputs = await self.chain.client.get_coin_records_by_parent_ids([deposit.name()])
        payee = construct_cat_puzzle(CAT_MOD, tail.get_tree_hash(), SELLER).get_tree_hash_precalc(SELLER) if use_cat else SELLER
        assert [(r.coin.puzzle_hash, r.coin.amount) for r in outputs] == [(payee, 246)]
        print(f"PASS {label} · plots, memo, signed amount, confirmed spend and retry", flush=True)
        return delivered


@asynccontextmanager
async def lab_for(exe, full_size=False):
    defaults = DEFAULT_CONSTANTS
    if full_size:
        defaults = defaults.replace(GENESIS_CHALLENGE=TESTNET11, AGG_SIG_ME_ADDITIONAL_DATA=TESTNET11)
    with tempfile.TemporaryDirectory(prefix="xchplot2-market-") as directory, \
            fixtures["unix_listener_path"](directory, "sim.sock") as address:
        folder = Path(directory)
        async with sim_and_client(defaults=defaults) as (sim, client):
            sim.pass_time(uint64(int(time.time())))
            chain = Chain(sim, client)
            if full_size:
                chain.network = "testnet11"
            lab = Lab(folder, exe, chain)
            server = await asyncio.start_unix_server(chain.handle, path=address)
            async with server:
                try:
                    yield lab
                finally:
                    await lab.stop()
                    if chain.errors:
                        raise chain.errors[0]


async def main(exe, full_size):
    for name in ["settlement", "network_fee"]:
        puzzle = Path(__file__).resolve().parents[2] / "tools" / "market" / f"{name}.clsp"
        assert compile_clvm(puzzle.read_text(), []) == puzzle.with_suffix(".hex").read_text().strip()
    if full_size:
        async with lab_for(exe.resolve(), True) as lab:
            await lab.full_size()
            await lab.remote_hired("k28-remote")
        return
    async with lab_for(exe.resolve()) as lab:
        lab.chain.network = "wrong"
        result = await lab.run("wrong", "status", "--chain", expect=1)
        assert "Wrong Chia network" in result, result
        lab.chain.network = "simulator0"
        lab.chain.synced = False
        result = await lab.run("wrong", "status", "--chain", expect=1)
        assert "finish syncing" in result, result
        lab.chain.synced = True
        print("PASS wrong network and unsynced node refused", flush=True)
        await lab.order("escrow")
        await lab.community()
        await lab.pool_failover()
        await lab.relay_limits()
        await lab.hired()
        test_pool = await lab.start("remote-relay", "pool", "--public")
        await lab.remote_hired(relay=await lab.read(test_pool, "Pool link"))
        await lab.remote_hired("volunteer-first", volunteer=True)
        await lab.remote_hired("waiting-receiver", pause_receiver=True)
        await lab.finish_before_delivery()
        await lab.finish_before_delivery(missing_drive=True)
        await lab.finish_before_delivery(disconnect=True)
        await lab.finish_before_delivery(disconnect=True, pause_fill=True)
        await lab.fill_ends_before_cat()
        pool = await lab.start("board", "pool")
        board = await lab.read(pool, "Pool link")
        await lab.order("cat", board, use_cat=True)
        await lab.order("wallet", wallet=True)
        await lab.undo()
        await lab.undo(use_cat=True)
        await lab.undo_cutoff()
        await lab.undo_at_prompt()
        await lab.undo_at_prompt(late=True)
        await lab.duplicate_deposit()
        await lab.partial()
        await lab.resume_wallet()
        await lab.wallet_invoices()
        await lab.lost_final_reply()
        await lab.lost_final_reply(wallet=True)
        await lab.lost_final_reply(fill=True)
        await lab.lost_final_reply(partial=True)
        await lab.unacknowledged()
        await lab.cancel_before_fetch()
        await lab.cancel_during_confirmation()
        await lab.cancel_during_confirmation(returned=True)
        await lab.cancel_during_confirmation(duplicate=True)
        await lab.pause_during_fetch()
        await lab.pause_during_fetch(cancel=True)
        await lab.delayed_confirmation()
        await lab.interrupted_transfer()
        await lab.move_provider()
        await lab.release()
        await lab.guided()
        await lab.incorrect()
        await lab.fee_order("fee-xch")
        await lab.fee_order("fee-cat", use_cat=True)
        await lab.fee_order("fee-wallet", use_cat=True, wallet=True)
        await lab.fee_order("fee-undo", undo=True)
        await lab.fee_order("fee-cat-undo", use_cat=True, undo=True)
        await lab.fee_order("fee-allowance", use_cat=True, undo=True, allowance_only=True)
        await lab.pending_fee()
        await lab.fee_limits()
        await lab.continuous()
        await lab.shared()
        await lab.expired()
    async with lab_for(exe.resolve()) as lab:
        await lab.closing_deadline()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("exe", type=Path)
    parser.add_argument("--k28", action="store_true", help="Run one full-size CPU order using testnet11 constants")
    args = parser.parse_args()
    asyncio.run(main(args.exe, args.k28))
