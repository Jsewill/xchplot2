"""Embedded read loop for a virtualenv installation of the Chia CLI."""

import asyncio
import base64
import hashlib
import json
import sys
from importlib.metadata import distribution
from pathlib import Path


def installed_launcher(executable):
    # Leave wrappers, edited launchers and other packages to the CLI path.
    dist = distribution("chia-blockchain")
    if not any(e.group == "console_scripts" and e.name == "chia" and e.value == "chia.cmds.chia:main"
               for e in dist.entry_points):
        return False
    for record in dist.files or ():
        if record.name == "chia" and record.hash and record.hash.mode == "sha256" and (
                record.locate().resolve() == executable):
            digest = hashlib.sha256(executable.read_bytes()).digest()
            return base64.urlsafe_b64encode(digest).decode().rstrip("=") == record.hash.value
    return False


async def read_node(root):
    from chia.cmds.rpc import call_rpc_service_endpoint
    from chia.util.config import load_config

    for request in sys.stdin.buffer:
        method, body = json.loads(request)
        if not method.startswith("get_"):
            raise ValueError("Expected a full-node read")
        # Keep the imports warm, but read the current configuration and open
        # the same authenticated client as 'chia rpc full_node' on every call.
        config = load_config(root, "config.yaml")
        result = await call_rpc_service_endpoint("full_node", method, body, config, root)
        print(json.dumps(result, separators=(",", ":")), flush=True)


if __name__ == "__main__":
    if not installed_launcher(Path(sys.argv[1])):
        sys.exit(1)
    from chia.util.default_root import resolve_root_path

    asyncio.run(read_node(Path(sys.argv[2]) if len(sys.argv) == 3 else resolve_root_path(override=None)))
