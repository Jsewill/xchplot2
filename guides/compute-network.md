# Connect workers across a network

Use discovery on the same LAN. Use a direct broker address across subnets
or [over a private VPN](#connect-over-a-private-vpn).

## Discover a broker or connect by address

Run `xchplot2 compute discover` on a worker or plotting host to see nearby
pools and saved memberships before enrolling. It shows each advertised
machine name, pool ID and address. Use `--interface NAME` to select a network, `-v` for full pool IDs or
`--json` for scripts. Seeing an announcement does not enroll the machine.

You can run this scan even with automatic discovery off. For a new pool,
the suggested commands then include `--broker` to save the address without
turning discovery on. For an invitation-only pool, replace `FILE` with the
invitation from the pool operator.

LAN discovery uses mDNS/DNS-SD on active multicast interfaces. It excludes
loopback and point-to-point VPNs unless selected explicitly. Wildcard listeners
accept the selected networks plus loopback. Interface changes are refreshed
automatically. IPv4 and IPv6 are supported. Write IPv6 endpoints as
`[address]:port`, with a scope on link-local addresses such as
`[fe80::1234%enp3s0]:18444`. On Windows, select an adapter by its name or
interface index. `lo` selects loopback on either platform.

| Goal | Command |
|---|---|
| Select two interfaces, using their names on this machine | `xchplot2 compute configure --interface enp3s0 --interface wg0` |
| Restore automatic selection | `xchplot2 compute configure --interface auto` |

On busy networks, `compute discover` and `compute status` tell you when a
list is incomplete. Narrow the search with `compute discover --interface NAME`
or connect directly with `compute join --broker HOST:PORT`. With a partial
list, you choose a pool even if only one match is visible. For a script,
pass the full ID from `compute discover --verbose` to `--pool`. In JSON,
`broker_routes_partial` marks an incomplete list of broker addresses.

Discovery stays on the local link. If a worker cannot find a running
`fill`, select the pool in **Workers** on the plotting machine and press
**a**. Run the command with `--broker` on the worker. Replace `HOST` with
the plotting machine's LAN address. Press **Enter** on the pool to check
its port, which can change between jobs.

When broker pairing is off, include a
[private invitation](compute.md#set-enrollment-policy) on the first join.

### Connect over a private VPN

Use a trusted VPN that routes traffic both ways. Substitute the VPN addresses
assigned to the plotting host (`100.80.0.20`) and worker (`100.80.0.21`).
Replace `wg0` with the VPN adapter name on each machine. `--interface`
controls sharing and discovery. The operating system chooses the outgoing route.

**On the plotting host**, create a pool before the first fill.

```bash
xchplot2 compute create --no-start --interface wg0 --broker-policy approve
```

For an existing per-job pool, check the [enrollment policy](compute.md#set-enrollment-policy)
and run `xchplot2 compute configure --interface wg0 --discovery on` before
the next fill. Repeat `--interface` to keep sharing on a LAN adapter too.

Start `fill`. In **3 Workers**, select the pool and press **Enter** for
this job's TCP port. Leave discovery on here for new pairing requests.
Workers can use the address directly even if multicast cannot cross the VPN.

**On the worker**, replace `PORT` with that port and leave the command running.

```bash
xchplot2 compute join --broker 100.80.0.20:PORT --interface wg0 --listen 100.80.0.21:18445 --discovery off
```

In **Workers**, press **a** and approve the matching request. Registration
confirms that the worker reached the broker. For deliveries, the plotting
host must [connect back](#check-the-firewall-and-return-path) on TCP 18445.
Keep both ports private.

- **Android worker app** — Select [Use private VPN](../contrib/android/README.md#use-a-private-vpn)
  before pairing. Allow the same return connection to the phone on TCP 18445.
- **Phone browser** — [Host the phone page](phone.md#use-a-private-vpn) on
  the plotting computer. The phone connects to the printed page port.
  The computer runs the worker and connects to the broker.

### Run a dedicated broker

Run `xchplot2 compute broker` on the enrolled machine that will coordinate
work. The default TCP port is 18444. Leave the broker running.

For a fixed port on the VPN above, start this broker on the plotting host
before the fill. This enables direct pairing without advertising the broker.

```bash
xchplot2 compute broker --listen 100.80.0.20:18444 --interface wg0 --discovery off --pairing on
```

Add `--compute-broker 100.80.0.20:18444` to `fill` and use `18444` for
`PORT` on the worker. To review pending requests, run
`xchplot2 compute approve --broker 100.80.0.20:18444` on the pool creator's
machine. Repeat with the matching request ID after `approve`.

To save this broker for later, run `xchplot2 compute configure --broker 100.80.0.20:18444`
on the plotting host. Add `--pool ID` to select a different enrollment.
Restore automatic selection with `xchplot2 compute configure --broker auto`.

`compute join --broker HOST:PORT` can repeat direct addresses and also
browse discovered brokers. When IPv4 and IPv6 both reach the same broker,
the worker counts it once and keeps its working plot-data address. A newly
discovered broker can use the remaining capacity. With `--discovery off`,
a standalone worker needs a direct broker. Brokers and workers accept `--listen`.
The worker also accepts `--advertise`. Save predictable ports with
`compute configure --broker-port 18444 --worker-port 18445`, then restart
the affected services. On a machine with no saved compute enrollment, a
foreground join chooses an available port and a background join defaults to
TCP 18445. A machine with an existing enrollment keeps its configured worker
port, including `0` for an available port. Use `--worker-port 18445` when a
firewall rule requires the same port across logins. Ordinary local generation needs no
worker listener. Changing a local dedicated broker port updates its matching saved
loopback route. Update explicit routes on remote machines to use the new port.
Older compute profiles default to TCP 18444 for the broker and an available
port for the worker. Set `--worker-port 0` to select an available worker port.
Embedded brokers choose available ports. A plotting job's
`--compute-listen` option sets the local worker listener only.
The current build reads older compute profiles automatically. Newly saved
profiles include listener ports and require a build that supports them.
Pools created by a first fill record the local seed namespace and whether
this machine has chosen a pool for lending. New first-fill profiles use
format 10. Use this build or a newer compatible build to reopen them.

### Choose the interface for plotting traffic

On a host with separate management and plotting links, the broker handles
leases. The plotting host connects to the worker's advertised address for
plot data. For example, with `10.10.10.2` on the plotting host and
`10.10.10.1` on the GPU worker, these commands use the dedicated link.

On the plotting host, start the broker.

```bash
xchplot2 compute broker --listen 10.10.10.2:18444 --discovery off
```

On an enrolled GPU worker, connect to that broker and advertise the return address.

```bash
xchplot2 compute join --broker 10.10.10.2:18444 --listen 10.10.10.1:18445 \
  --advertise 10.10.10.1:18445 --discovery off --offer-backend gpu
```

Use `--compute-broker 10.10.10.2:18444` on the plotting job. An existing
broker can also stay on its management address. In that case use its address
for both broker options and keep the worker listener and advertisement on
the dedicated link. The plotting host must be able to reach the advertised
worker port.

To see why a worker received a plotting task, start `compute broker` with
`--phase-timing on`. The log shows the output format, selected worker,
estimated delivery time and reason for each generation grant. This covers
groups assembled in RAM and groups built from HDD scratch.

A worker using explicit `--ca`, `--cert` and `--key` files runs in the
foreground. Enroll the machine with `compute join` to use `--background`.
With explicit TLS credentials, a broker or worker accepts connections on its
bound address. Use `--interface NAME` to restrict a wildcard listener to
selected interfaces plus loopback. LAN discovery and pairing require saved
enrollment.
When `--listen` specifies a hostname, the listener binds the available
local addresses for that name on the same port. Discovery advertises the
bound routes on the selected interfaces.
For a wildcard worker listener, registration uses a bound address on the
interface leading to the broker, including when the two listeners use different
address families. If that interface has only link-local IPv6, a plotting host
on the same link selects its own interface and checks the worker's certificate.
Use `--advertise HOST:PORT` for a separate plotting link. On a link-local-only
LAN with older builds, supply an advertised address scoped for the plotting host.

### Check the firewall and return path

Allow inbound TCP from the intended peers. Only multicast discovery needs
UDP 5353. Preview [private VPN](#connect-over-a-private-vpn) rules without
changing any settings.

```bash
# On the plotting host running the broker
xchplot2 compute firewall --listen 100.80.0.20:18444 --from 100.80.0.21 --firewall ufw
# On the worker
xchplot2 compute firewall --listen 100.80.0.21:18445 --from 100.80.0.20 --firewall ufw
```

Use `--firewall windows` on Windows. For an embedded broker, substitute
the current job's port. Without `--listen`, `compute firewall` uses its saved
listeners, inbound role (`broker`, `worker`, or `both`) and the peer addresses
or LAN subnet you permit. A worker's saved `compute join --listen HOST:PORT`
takes precedence over `--worker-port` across restarts. To switch back to the
configured default, run `compute leave` and then `compute join`. Add
`--background` to the join command to run the worker in the background. A specific
bind address limits the worker TCP rules to that address and its address
family. Regenerate the rules if a listener hostname changes address.

```bash
# Broker host with its LAN interface in the FedoraServer zone
xchplot2 compute firewall --firewall firewalld --zone FedoraServer --role broker --from 192.168.1.0/24
# Worker host using UFW on enp3s0
xchplot2 compute firewall --firewall ufw --interface enp3s0 --role worker --from 192.168.1.0/24
```

On Windows, `compute firewall --firewall windows --role worker --from 192.168.1.0/24`
prints source-scoped PowerShell rules. Add `--interface "Ethernet 2"` to limit
them to a named adapter. When the saved configuration uses an interface index
or `lo`, the command prints the corresponding Windows adapter alias. Review
the commands and run them in an elevated shell.
The firewalld commands add both
runtime and permanent rules. The UFW commands use the selected or saved
interfaces. Use `--discovery off` for direct routes without mDNS, and repeat
`--from` for additional IPv4 or IPv6 peers. Use `firewall-cmd --get-active-zones`
to find the zone assigned to the LAN interface. Select the VPN interface when
allowing connections over a VPN. For rule management, see the
[firewalld rich-rule reference](https://firewalld.org/documentation/man-pages/firewalld.richlanguage.html)
and [UFW manual](https://manpages.ubuntu.com/manpages/jammy/man8/ufw.8.html).

### Find local compute settings

The saved setup is in `$XDG_CONFIG_HOME/xchplot2/compute`, falling back to
`$HOME/.config/xchplot2/compute`; Windows instead defaults to
`%LOCALAPPDATA%\xchplot2\compute` when `XDG_CONFIG_HOME` is unset.
If neither account path is absolute, planning and plotting use local resources by default.
`compute ... --directory DIR` or plotting's
`--compute-directory DIR` selects another setup. Pool credentials and
exported invitations require a location that enforces owner-only access.
You can keep the default setup when your plot destination is a shared volume.
Preserve the setup for recovery:
the stable node identity scopes fixed seeds, so the same supplied seed on two
enrolled plotting machines creates different plot identities. New scoped
plot manifests record their storage owner so `plot --resume` can check a
supplied seed after changing compute setups. To recover an older scoped
manifest after losing its setup, use `batch FILE --resume` or omit `--seed`
and select the original file with `plot --resume --manifest FILE`.

[Command reference](../REFERENCE.md)
