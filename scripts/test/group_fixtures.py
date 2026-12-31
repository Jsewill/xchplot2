"""Shared grouped-plot fixtures and the local Chia RPC test executable."""
import codecs
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import stat
import struct
import sys
import time

# Public BLS12-381 generator; all keys and output in this check are disposable.
FARMER = "97f1d3a73197d7942695638c4fa9ac0fc3688c4f9774b905a14e3a3f171bac586c55e83ff97a1aeffb3af00adb22c6bb"
POOL = "42" * 32
SEED = "ab" * 32
HEADER = struct.Struct("<4sB32sBBHBQB")
# Public key from the pinned keygen code for SEED's directory-farming family 0,
# FARMER and POOL. The RPC fixture still checks each generated group's ID.
FARMING_PLOT_KEY = "8c31b3cca1d31b09bb0172b7654cb2ad9beaef7ae15d59a5e7131aa9162dc966350306c2e8a7096902dac1905c821ddc"
# The same pinned derivation after compute_owner_seed for the fixture's
# protected-migration-owner namespace; both public keys are checked by group ID.
COMPUTE_FARMING_PLOT_KEY = "88485b2103714b3791ae725a4d3049de6cbf83fb6b56c5c788801fd5a4405a8e3b29e057024d59691cb755be061edd93"


@contextmanager
def unix_listener_path(folder, name):
    """Bind inside the private fixture directory, even under a long TMPDIR."""
    path = os.path.join(folder, name)
    if sys.platform != "linux" or len(os.fsencode(path)) < 108:
        yield path
        return
    # Only the server needs this alias. The one-shot client opens the socket
    # relative to the same directory without inheriting a file descriptor.
    fd = os.open(folder, os.O_RDONLY | os.O_DIRECTORY)
    try:
        yield f"/proc/self/fd/{fd}/{name}"
    finally:
        os.close(fd)


class DashboardScreen:
    """Apply the cursor and erase sequences emitted by DashboardTerminal.present."""

    def __init__(self):
        self.rows = [""] * 24
        self.row = self.column = 0
        self.decoder = codecs.getincrementaldecoder("utf-8")("replace")
        self.pending = ""

    def update(self, data):
        text = self.pending + self.decoder.decode(data)
        self.pending = ""
        index = 0
        while index < len(text):
            char = text[index]
            index += 1
            if char == "\x1b":
                control = re.match(r"\[([?0-9;]*)([@-~])", text[index:])
                if not control:
                    self.pending = text[index - 1:]
                    break
                index += control.end()
                params, command = control.groups()
                if (params, command) == ("?1049", "h"):
                    self.rows = [""] * len(self.rows)
                    self.row = self.column = 0
                elif command == "H":
                    row, _, column = params.partition(";")
                    self.row = min(len(self.rows), int(row or 1)) - 1
                    self.column = int(column or 1) - 1
                elif command == "G":
                    self.column = int(params or 1) - 1
                elif command in ("J", "K"):
                    self.rows[self.row] = "" if params == "2" else self.rows[self.row][:self.column]
                    if command == "J":
                        self.rows[self.row + 1:] = [""] * (len(self.rows) - self.row - 1)
            elif char == "\r":
                self.column = 0
            elif char == "\n":
                self.row = min(len(self.rows) - 1, self.row + 1)
            elif char.isprintable():
                line = self.rows[self.row].ljust(self.column)
                self.rows[self.row] = line[:self.column] + char + line[self.column + 1:]
                self.column += 1

    def visible(self):
        return "\n".join(self.rows).encode()


def header(path):
    with path.open("rb") as stream:
        magic, version, group, k, strength, count, meta, index, memo_size = HEADER.unpack(stream.read(HEADER.size))
        memo = stream.read(memo_size)
    assert magic == b"PoS2" and version == 2 and count, path
    assert HEADER.size + memo_size < index < path.stat().st_size, path
    # Windows private ACLs are checked by the native file and membership fixtures.
    if os.name != "nt":
        assert path.stat().st_mode & 0o777 == 0o600, path
    return group.hex(), k, strength, count, meta, memo.hex()


def farming_plan_rows(body):
    # std::quoted permits literal newlines inside metadata strings. Preserve
    # complete serializer rows rather than treating those as row boundaries.
    rows = []
    start = 0
    quoted = escaped = False
    for offset, byte in enumerate(body):
        if quoted:
            if escaped:
                escaped = False
            elif byte == ord("\\"):
                escaped = True
            elif byte == ord('"'):
                quoted = False
        elif byte == ord('"'):
            quoted = True
        elif byte == ord("\n"):
            rows.append(body[start:offset + 1])
            start = offset + 1
    assert not quoted and start == len(body), "incomplete farming fixture row"
    return rows


def inspection_path(path):
    """Use the native long name for fixture I/O while the CLI receives its ordinary spelling."""
    if os.name != "nt":
        return path
    name = str(path.absolute())
    if name.startswith(("\\\\?\\", "\\\\.\\")):
        return path
    return Path("\\\\?\\UNC\\" + name[2:] if name.startswith("\\\\") else "\\\\?\\" + name)


def check_directory_lock(lock):
    info = lock.lstat()
    assert stat.S_ISREG(info.st_mode) and info.st_nlink == 1 and info.st_size == 0, lock
    assert not info.st_file_attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT, lock


def private_record(directory, name):
    return directory / ".xchplot2" / name


def local_reader(directory, farm):
    reader = directory / "reader"
    (reader / "config").mkdir(parents=True)
    (reader / "config" / "config.yaml").write_text("self_hostname: localhost\nharvester:\n  num_threads: 1\n  plot_directories:\n  - " +
                                                  json.dumps(str(farm)) + "\n", encoding="utf-8")
    executable = directory / "chia-fixture"
    executable.write_text("#!/bin/sh\nexec " + shlex.quote(sys.executable) + " " +
                          shlex.quote(str(Path(__file__).resolve())) + ' "$@"\n', encoding="utf-8")
    executable.chmod(0o700)
    return reader, executable


def pos1_source(route):
    plot_id = hashlib.sha256(bytes.fromhex(route + FARMER)).digest()
    memo = bytes.fromhex(route + FARMER + "9a" * 32)
    legacy = (b"Proof of Space Plot" + plot_id + bytes([18]) + struct.pack(">H", 4) + b"v1.0" +
              struct.pack(">H", len(memo)) + memo)
    first_table = len(legacy) + 80
    legacy += b"".join(struct.pack(">Q", first_table + 8 * i) for i in range(10)) + bytes(128)
    return plot_id, legacy


def replot_rpc_fixture(args):
    """Typed local RPC fixture; no running farmer or network is contacted."""
    assert len(args) in (5, 6) and args[0] == "--root-path" and args[2] == "rpc", args
    root = Path(args[1])
    fixture = json.loads((root / "fixture.json").read_text(encoding="utf-8"))
    service, endpoint = args[3:5]
    if fixture.get("rpc_delay_seconds") and fixture.get("delayed_endpoint", endpoint) == endpoint:
        time.sleep(fixture["rpc_delay_seconds"])
    if fixture.get("rpc_trace"):
        with Path(fixture["rpc_trace"]).open("a", encoding="utf-8") as trace:
            print(service, endpoint, file=trace)
    assert service in ("harvester", "full_node", "farmer", "solver"), service
    assert service == "harvester" or not fixture.get("source_only"), "source reader used as a target service"
    if service == "harvester" and endpoint == "get_version" and fixture.get("advancing_journal"):
        journal = Path(fixture["advancing_journal"])
        stamp = journal.stat()
        os.utime(journal, ns=(stamp.st_atime_ns, stamp.st_mtime_ns + 1_000_000_000))
    mutation = fixture.get("mutate_source")
    if mutation and not (root / "source-mutated").exists():
        source = Path(mutation["source"])
        claims = list(source.parent.glob(".xchplot2-retire-*/source-*"))
        published = list(source.parent.glob("*.gplot"))
        trigger = ((mutation["when"] == "published" and endpoint == "get_plots" and published) or
                   (mutation["when"] == "claimed" and endpoint == "get_harvesters_summary" and claims))
        if mutation["change"] == "replacement":
            # Omit the mapped object from a late registry reply after the
            # controller has durably authorized this specific retirement.
            journal = private_record(source.parent, "grow-replot.plan")
            trigger = False
            if published and endpoint == "get_plots" and journal.is_file():
                rows = farming_plan_rows(journal.read_bytes())
                state = b"1 1 0" if mutation["when"] == "published" else b"1 2 0"
                # Version 7 binds both pending states to the original directories.
                recorded = rows[0] in (b"ordinary-group-replot-journal-v8\n", b"ordinary-group-replot-journal-v9\n",
                                       b"ordinary-group-replot-journal-v10\n")
                binding = rb' "[0-9a-f]{64}"' if recorded or rows[0] == b"ordinary-group-replot-journal-v7\n" else b""
                if recorded and mutation["when"] == "claimed":
                    binding += b" 0"
                trigger = re.fullmatch(state + binding, rows[3].rstrip(b"\n")) is not None
        if trigger:
            old_root = Path(mutation["root"])
            old_fixture = old_root / "fixture.json"
            old = json.loads(old_fixture.read_text(encoding="utf-8"))
            if mutation["change"] == "replacement":
                replacement, = published
                replacement.rename(replacement.with_suffix(".saved"))
            elif mutation["change"] == "config":
                config = old_root / "config" / "config.yaml"
                text = config.read_text(encoding="utf-8")
                assert "num_threads: 1" in text
                config.write_text(text.replace("num_threads: 1", "num_threads: 2"), encoding="utf-8")
            elif mutation["change"] == "version":
                old["version"] = "fixture-gh-v2"
                old_fixture.write_text(json.dumps(old), encoding="utf-8")
            elif mutation["change"] == "target_population":
                # Native harvester discovery precedes completed farmer sync.
                # The farmer registry and its generation intentionally stay
                # unchanged until the controller's fresh native route fence.
                fixture["native_arrival"] = str(root / "unreviewed-native.plot2")
                (root / "fixture.json").write_text(json.dumps(fixture), encoding="utf-8")
            else:
                assert mutation["change"] == "population"
                arrival = old_root / "unreviewed-arrival"
                arrival.mkdir()
                (arrival / "new.plot").write_bytes((source if source.exists() else claims[0]).read_bytes())
                old["roots"].append(str(arrival))
                old_fixture.write_text(json.dumps(old), encoding="utf-8")
            (root / "source-mutated").write_text(mutation["change"], encoding="utf-8")
    if endpoint == "get_version":
        if fixture.get(service + "_unavailable"):
            raise SystemExit(1)
        result = {"version": fixture.get(service + "_version", fixture.get("version", "fixture-chia-v2"))}
    elif endpoint == "get_network_info":
        if service == "solver" and fixture.get("solver_unavailable"):
            print("private solver error")
            raise SystemExit(1)
        result = {"network_name": fixture.get("solver_network", "simulator0") if service == "solver" else "simulator0",
                  "genesis_challenge": ("b1" if service == "solver" and fixture.get("solver_wrong_network") else "a1") * 32}
    elif endpoint == "get_connections":
        assert service in ("harvester", "full_node", "farmer", "solver")
        peers = []
        if service == "harvester" and not fixture.get("farmer_disconnected"):
            peers = [(3, 0, 8447, 8447, "11")]
        elif service == "farmer":
            if not fixture.get("farmer_disconnected"):
                peers.append((2, 8447, 0, 61934, "33"))
            peers.append((1, 8447, 8445 if fixture.get("node_mismatch") else 8444, 8444, "44"))
            if not fixture.get("solver_disconnected"):
                peers.append((8, 8447, 8666, 8666, "55"))
        elif service == "full_node":
            peers = [(3, 8444, 8447, 61935, "22")]
        elif service == "solver" and not fixture.get("solver_disconnected"):
            peers = [(3, 8666, 8449 if fixture.get("solver_mismatch") else 8447, 61936, "22")]
        result = {"connections": [{"type": role, "local_port": local, "peer_server_port": remote,
                                  "peer_port": port, "peer_host": "127.0.0.1", "node_id": node * 32,
                                  "creation_time": 1.25, "last_message_time": 0}
                                 for role, local, remote, port, node in peers]}
    elif endpoint == "get_state":
        assert service == "solver"
        result = {"started": not fixture.get("solver_stopped")}
    elif endpoint == "get_pool_state":
        assert service == "farmer"
        pool = "99" * 32 if fixture.get("pool_mismatch") else POOL
        result = {"pool_state": [{"p2_singleton_puzzle_hash": pool,
                                 "current_difficulty": None if fixture.get("pool_uninitialized") else fixture.get("pool_difficulty", 17),
                                 "authentication_token_timeout": 5,
                                 "pool_config": {"p2_singleton_puzzle_hash": pool,
                                                 "launcher_id": "11" * 32, "target_puzzle_hash": "22" * 32,
                                                 "owner_public_key": FARMER, "version": fixture.get("pool_protocol_version", 2),
                                                 "pool_url": "https://pool.example" if fixture.get("pool_external") else ""}}]}
        if fixture.get("omit_pool_version"):
            del result["pool_state"][0]["pool_config"]["version"]
    elif endpoint == "get_constants":
        assert service == "full_node"
        result = {"constants": {"GENESIS_CHALLENGE": "a1" * 32, "HARD_FORK2_HEIGHT": 100,
                                "MIN_PLOT_STRENGTH": 2, "MAX_PLOT_STRENGTH": 17, "PLOT_SIZE_V2": 18,
                                "PLOT_V1_PHASE_OUT_EPOCH_BITS": 8, "EPOCH_BLOCKS": 4608,
                                "SUB_SLOT_TIME_TARGET": 600, "SLOT_BLOCKS_TARGET": 32,
                                "NUMBER_ZERO_BITS_PLOT_FILTER_V2": 9,
                                "PLOT_FILTER_V2_RELATIVE_HEIGHT": [90, 80, 70, 60, 50, 40, 30, 20, 10]}}
    elif endpoint == "get_blockchain_state":
        assert service == "full_node"
        height = 99 if fixture.get("inactive") else 101
        result = {"blockchain_state": {"sync": {"synced": True, "sync_mode": False},
                  "peak": {"height": height, "prev_transaction_block_height": height - 1,
                           "timestamp": 0 if fixture.get("stale") else int(time.time())}}}
    elif endpoint in ("get_plots", "get_harvesters", "get_harvesters_summary"):
        assert service == ("harvester" if endpoint == "get_plots" else "farmer")
        plots = []
        for directory in map(Path, fixture["roots"]):
            for path in ([] if fixture.get("target_only") else sorted(directory.glob("*.plot"))):
                with path.open("rb") as stream:
                    assert stream.read(19) == b"Proof of Space Plot"
                    plot_id = stream.read(32).hex()
                    size = stream.read(1)[0]
                stat = path.stat()
                plots.append({"filename": str(path), "plot_id": plot_id, "size": size,
                              "file_size": stat.st_size, "time_modified": int(stat.st_mtime),
                              "pool_contract_puzzle_hash": None if fixture.get("og_source") else POOL,
                              "pool_public_key": FARMER if fixture.get("og_source") else None,
                              "plot_public_key": fixture.get("legacy_plot_public_keys", {}).get(str(path), FARMER)})
            if fixture.get("unloaded") or fixture.get("source_only") or (endpoint == "get_plots" and fixture.get("harvester_unloaded")):
                continue
            replacements = sorted(directory.glob("*.gplot"))
            if fixture.get("historical_discovery"):
                replacements.extend(sorted(directory.glob("*.plot2")))
            # A reader may explicitly register an operator-chosen filename.
            replacements.extend(path for path in map(Path, fixture.get("registered_replacements", []))
                                if path.parent == directory and path.is_file())
            for path in replacements[:1] if fixture.get("first_replacement_only") else replacements:
                group, _, strength, members, meta, memo = header(path)
                pooled = len(memo) == 224
                assert pooled or len(memo) == 256
                route_bytes = 64 if pooled else 96
                route = memo[:route_bytes]
                assert route == (POOL if pooled else FARMER) and memo[route_bytes:route_bytes + 96] == FARMER
                plot_key = fixture.get("plot_public_key", FARMING_PLOT_KEY)
                expected = hashlib.sha256(bytes([strength]) + bytes.fromhex(plot_key + route)).hexdigest()
                assert group == expected, "fixture's public key no longer matches the seeded family"
                stat = path.stat()
                plots.append({"filename": str(path), "plot_id": group, "size": 0x80 | strength,
                              "file_size": stat.st_size, "time_modified": int(stat.st_mtime),
                              "pool_contract_puzzle_hash": route if pooled else None, "pool_public_key": None if pooled else route,
                              "plot_public_key": FARMER if fixture.get("wrong_key") else plot_key,
                              "group_size": members, "collection": meta})
        if endpoint == "get_plots":
            if fixture.get("native_arrival"):
                plots.append({"filename": fixture["native_arrival"], "plot_id": "9f" * 32})
            result = {"plots": plots, "failed_to_open_filenames": [], "not_found_filenames": []}
        else:
            if fixture.get("farmer_unloaded"):
                plots = [plot for plot in plots if plot["size"] < 0x80]
            if fixture.get("farmer_wrong_key"):
                for plot in plots:
                    if plot["size"] >= 0x80:
                        plot["plot_public_key"] = FARMER
            if fixture.get("farmer_wrong_group"):
                for plot in plots:
                    if plot["size"] >= 0x80:
                        plot["group_size"] += 1
            result = {"harvesters": [{"connection": {"node_id": ("66" if fixture.get("farmer_mismatch") else "33") * 32,
                                                     "host": "127.0.0.1", "port": 61934},
                                       "syncing": {} if fixture.get("farmer_syncing") else None,
                                       "last_sync_time": 0 if fixture.get("farmer_zero_sync") else 1.25,
                                       "plots": len(plots) if endpoint == "get_harvesters_summary" else plots}]}
        for plot in plots:
            if "size" not in plot:
                continue
            if fixture.get("packed_plots"):
                plot.update(compression_level=0, plot_index=0, meta_group=plot.pop("collection", 0),
                            group_size=plot.get("group_size", 1))
            elif plot["size"] < 0x80:
                plot.update(compression_level=0, group_plot_id=None, strength=None, meta_group=None, group_size=None)
            else:
                plot.update(group_plot_id=plot["plot_id"], strength=plot["size"] & 0x7f,
                            meta_group=plot.pop("collection"), plot_id=None, size=None, compression_level=None)
                if fixture.get("conflicting_group_id"):
                    plot["plot_id"] = "a5" * 32
            plot.update(fixture.get("reported_groups", {}).get(plot["filename"], {}))
    else:
        raise AssertionError(endpoint)
    print(json.dumps({"success": True, **result}))


if __name__ == "__main__":
    replot_rpc_fixture(sys.argv[1:])
