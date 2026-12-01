# Security Policy

## Reporting a vulnerability

Email **<abraham.sewill@proton.me>** with a description of the issue and
steps to reproduce. Please do not open a public GitHub issue for
security-sensitive reports.

## Scope — what counts for a plotter

xchplot2 is a client-side plot builder. It handles:

- Farmer and pool public keys provided on the command line.
- Optional `--seed` entropy that derives per-plot subseeds; a weak
  or reused seed lets an attacker who observes plot IDs correlate
  plots to the same master key.
- BLS key parsing via the
  [`chia-bls` Rust crate](https://crates.io/crates/chia-bls) through
  `keygen-rs`.
- Per-plot private keys, included in plot memos and saved job manifests.
- Large file writes into caller-supplied output directories.
- Compute pool identities, TLS connections and LAN discovery. An ordinary
  `fill` can create a pool and advertise its broker while plotting.

Without `--seed`, plot seeds come from the operating system's cryptographic
random number generator.

`plot` saves identities before starting, including for unseeded jobs. The
`xchplot2-job-*.tsv` files contain the memo and its private plot key material;
they are intended persistent recovery data. `--manifest` selects another
path, and `batch` can read the same format. Keep manifests and plot memos
private; redact them before sharing logs or reproductions. Retain a manifest
while recovery may be needed. Deleting it can prevent recovery of an unseeded
job's identities.

Each `fill` job saves its plot seed, farmer and pool identity, and recovery
settings. On destinations with owner-only access, the copies live in
`.xchplot2/grow-farm.plan` and, during updates, `grow-farm.plan.next`.
When the destination cannot protect private records, the account that
started the job keeps them in its private state directory. The destination
holds a small `.xchplot2` locator. Back up the account state with the
plots so the job can resume. The same permission check applies to automatic
`plot` manifests. Existing jobs retain their original record locations.
Protect all copies, migration journals, and local reader bindings.
See [directory recovery](REFERENCE.md#grouped-plotting-and-drive-filling).

New manifests and their publication temporaries use owner-only permissions
on Linux and protected owner-only ACLs on Windows. Farm revisions may replace
copies of the same job after validation; another job's manifest is never
replaced. Report permission, disclosure, or publication failures through the
channel above.
See [plotting and recovery](REFERENCE.md#plotting-and-recovery) for behavior.

The default `open` policy lets a machine that can reach an enrollment-enabled
broker join automatically. To require approval before the first worker joins
a new plotting host, run `xchplot2 compute create --no-start --broker-policy
approve` before its first fill. Use `--compute off` to keep a job local.

Only the pool creator holds the signing key. With the code pairing policy, the
applicant generates its private key locally and sends a signed public-key
request over TLS to the selected broker. Enter the applicant's one-time code
on the pool creator. The signed request binds a hash of the code to the pool,
machine name, purpose, public key and expiry. Before installing its membership,
the applicant checks the creator's signature and proof that the creator received
the code. A dedicated broker can relay the exchange using its own enrollment.
The enrollment connection
accepts only pairing messages. Work and control connections require mutual
TLS and follow the pool's membership policy.

Protect saved enrollments and private invitation files. A file invitation
contains one machine's private key. Issue one per machine and delete
transferred copies after joining. A plotting machine enrolled in several pools
authenticates each broker and its workers with that pool's credentials. Its
private keys and signed membership policies stay separate. Workers receive task
identities and bounded fragment/codec data. Storage paths, seeds and private
plot memos stay on the plotting host. Trust enrolled workers
to compute correctly; bounded parsing is not verification of every result's
mathematical provenance. See [shared compute](REFERENCE.md#shared-compute)
for interface selection, credential renewal and signed revocation policies.
Revocation is not instantaneous on disconnected machines: they must receive
the newer signed policy by reconnecting to an updated peer or importing it.
A renewed certificate preserves the stable node ID; a revoked node cannot
renew itself back into the pool.

Relevant threat model items we want to hear about:

- **Key handling:** any path where farmer/pool key bytes or the
  master seed or private plot keys leak beyond their intended memo/manifest
  storage, including through logs, temporary-file permissions, or crash dumps.
- **File-path handling:** any way a crafted `-o` / `out_dir` / memo
  string escapes the intended output directory or overwrites files
  outside it (path traversal, symlink races). This includes races around temporary files and atomic publication.
- **Manifest parsing:** malformed `batch` manifests that cause
  out-of-bounds reads, arbitrary allocation, or unchecked sign
  conversion.
- **Shared compute:** authentication or lease-fencing bypasses, cross-owner
  task substitution, unbounded network allocations, interface restrictions
  bypassed, or private enrollment material disclosed.
- **Build-time supply chain:** tampering paths in
  `scripts/install-deps.sh`, `Containerfile`, `compose.yaml`, or
  the FetchContent targets (pos2-chip, AdaptiveCpp, mdns).

## Explicitly out of scope

- Proof-of-space soundness and the v2 PoS algorithm itself —
  report those upstream in
  [`pos2-chip`](https://github.com/Chia-Network/pos2-chip).
- Consensus, farming, or wallet behavior — those belong in
  [`chia-blockchain`](https://github.com/Chia-Network/chia-blockchain)
  and [`chia_rs`](https://github.com/Chia-Network/chia_rs).
- Performance regressions on exotic GPUs — file as a normal bug.

## Response

Acknowledgement within a week. Fixes for in-scope issues land on
`main` (and the `cuda-only` branch if applicable) with credit in the
commit message unless you prefer otherwise.
