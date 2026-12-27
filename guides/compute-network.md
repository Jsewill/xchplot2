# Connect workers across a network

Use discovery for machines on the same LAN. Use a broker address when discovery cannot cross a subnet or you want to select a particular network link.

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
loopback and point-to-point VPNs unless selected explicitly. Sharing listeners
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

For a dedicated broker, use `xchplot2 compute join --broker HOST:PORT`. When broker
pairing is off, include a [private invitation](compute.md#set-enrollment-policy)
on the first join. On a point-to-point VPN or an interface
without multicast support, also select the worker interface so it can receive
plotting requests, for example `xchplot2 compute join --broker HOST:PORT --interface wg0`.

### Run a dedicated broker

Run `xchplot2 compute broker` on the enrolled machine that will coordinate
work. The default TCP port is 18444. Leave the broker running.

On each participating machine, substitute the broker's address and port.

```bash
xchplot2 compute configure --broker 192.168.1.10:18444
```

To return a plotting host to automatic broker selection later, run
`xchplot2 compute configure --broker auto` on that host.

`compute join --broker HOST:PORT` can repeat direct addresses and also
browse discovered brokers. When IPv4 and IPv6 both reach the same broker,
the worker counts it once and keeps its working plot-data address. A newly
discovered broker can use the remaining capacity. With `--discovery off`,
a standalone worker needs a direct broker. Broker and worker `--listen` / `--advertise`
options override saved listener settings. Save predictable ports with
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
Embedded per-job brokers choose available ports. Use a persistent broker
when a firewall rule requires a fixed port.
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

Firewalls must permit the chosen TCP listeners and UDP 5353 when discovery is
enabled. On each machine, `compute firewall` prints commands for its saved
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
