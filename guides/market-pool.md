# Host a Testnet11 compute pool

To buy or sell, [use an existing pool](paid-compute.md#try-switchboard).
To work privately with friends, run `xchplot2 market room orchard` and
share the invitation. Neither requires a new server.

Host a pool if you want to provide introductions and relay encrypted
traffic for others. The server needs a reachable TCP port and bandwidth
in both directions. It needs no GPU, Chia installation, wallet or farm
keys. Only buyers and sellers run the plotting and payment software.

## Start a pool on your computer

Run `xchplot2 market pool` for a private pool. Share its **Pool link**
only with participants. Leave the terminal open. Press **Ctrl+C** to
stop. Use the same profile to keep the pool's identity.

To advertise a **public** pool on your LAN, run

```bash
xchplot2 market pool --public --discovery on --name Orchard
```

On a second computer, run `xchplot2 market find`. Select the matching
name and ID in **Find paid compute**, then choose **Check the relay**.
If discovery is unavailable, paste the link into `xchplot2 market check -`.
For a multi-interface host, select `--listen IP:PORT` and use
`--interface NAME` to restrict announcements. Allow inbound TCP to the
chosen port on the host, normally 18460. Keep volunteer brokers private.

## Run a dedicated Linux relay

The small relay executable builds independently with Rust, Cargo, CMake
and a C/C++ toolchain. From the repository root, run

```bash
cargo build --release --locked --manifest-path keygen-rs/Cargo.toml \
  --features relay --bin xchplot2-relay
```

For a private foreground trial, replace the example IP with an address
on your server. If a router forwards the port, add `--advertise IP:PORT`
with the address clients can reach.

```bash
keygen-rs/target/release/xchplot2-relay --listen 192.0.2.10:18460 \
  --state "$HOME/.local/state/xchplot2-relay" --relay-limit 2GiB
```

The owner can read the invitation in `testnet11/pool.link` under the
state directory. Treat a private link like a password. Back up the
entire directory privately. Losing the identity changes the fingerprint
that clients check.

### Start at boot with systemd

The [example service](../contrib/relay/xchplot2-relay.service) hosts a
**public** pool and binds to loopback until you edit it. These commands
assume a new installation on Ubuntu 24.04. Stop any foreground relay
using the same port first.

```bash
sudo install -m 0755 keygen-rs/target/release/xchplot2-relay /usr/local/bin/
sudo install -m 0644 contrib/relay/journald@xchplot2-relay.conf /etc/systemd/
sudo install -m 0644 contrib/relay/xchplot2-relay.service /etc/systemd/system/
sudoedit /etc/systemd/system/xchplot2-relay.service
```

Replace `127.0.0.1` in `ExecStart` with the server's address. Check the
32 GiB allowance against your provider's transfer plan. Save, then run

```bash
sudo systemd-analyze verify /etc/systemd/system/xchplot2-relay.service
sudo systemctl daemon-reload
sudo systemctl enable --now xchplot2-relay
sudo systemctl status xchplot2-relay
sudo cat /var/lib/xchplot2-relay/testnet11/pool.link
```

Test from a different network with `xchplot2 market check -` before
sharing the public link. A successful check transfers 64 KiB and verifies
the acknowledgment. An empty offer list is normal until someone joins.

To read the relay log, run
`sudo journalctl --namespace=xchplot2-relay -u xchplot2-relay`. To stop
hosting and disable startup, run `sudo systemctl disable --now xchplot2-relay`.
Keep the state directory if you plan to reopen the same pool.

## Resource limits

- The relay accepts up to 128 live client sockets and 64 new connections
  per second. Each IPv4 address or IPv6 /64 gets at most 32 of each.
  A matched buyer and seller count as two sockets. Up to 64 sellers
  can wait for work. Listings expire unless the seller reconnects.
- A connection has 15 seconds for initial negotiation and its request.
  The pool checks the length before allocating a body. Requests are
  limited to 8 KiB, the full listing to 256 KiB. Each transfer streams
  through a 64 KiB application buffer per direction. Two minutes without
  progress in either direction closes the pair.
- The sample service runs as a separate user, with a 256 MiB memory
  ceiling and no swap. It does not log visits. Its
  [journal policy](../contrib/relay/journald@xchplot2-relay.conf)
  rotates in memory with a 4 MiB target. It applies only to this relay.
- `--relay-limit` counts forwarded bytes in both directions, including
  the inner encrypted connection. It resets at the start of a UTC month.
  Leave room for introductions, network overhead and other traffic.
  Check the host's transfer meter for billable usage.

The relay records usage in advance in 16 MiB increments. A clean stop
records the exact count. A crash can cost up to one unused increment.
The service remembers a chosen limit across restarts. Lowering it does
not erase usage. When the allowance runs out, the pool still introduces
other pools. An active transfer can stop. Buyers should resume their
existing order with the original seller and avoid paying again.

## Share a community directory

Use the [project list](../site/market.json) as an example. Include
only consenting, reachable public pools. A public link starts with
`xchplot2://pool/` and has **no** `#` or secret. Don't publish a room,
a direct link, private state or an invitation. A directory is a starting
list, not a guarantee of availability or seller quality.

Serve uncompressed JSON over HTTPS without redirects, or share a local
file. Use `network` set to `testnet11` and a `pools` array of up to 64
entries, each with a `name` and `link`. Keep the file under 128 KiB.
To connect to a community, try its list once, then save it if you like.

```bash
xchplot2 market find --public --directory ./market.json
xchplot2 market save community --directory ./market.json
```

Saved directories replace the default project list in public searches.
Use `xchplot2 market forget community` to remove this one. A public pool
can also introduce up to eight other pools with repeated `--peer LINK`
options. Clients follow only one level of introductions.
