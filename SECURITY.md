# Security policy

## Reporting a vulnerability

Email **<abraham.sewill@proton.me>** privately with the affected version, the impact and steps to reproduce using disposable data. Redact seeds, private invitation files, credentials and plot memos from anything you share. Use a normal issue for a performance regression. [Report a non-security bug](CONTRIBUTING.md#reporting-bugs)

## Scope — what counts for a plotter

Report unintended disclosure of plot or enrollment keys, writes outside selected directories, unsafe parsing of manifests or peer messages, authentication or lease-fencing failures, and build dependency tampering. The plotting CLI parses public BLS keys through `keygen-rs` and `chia-bls`. Its trusted inputs and private state extend beyond the finished plots. [Chia BLS library](https://crates.io/crates/chia-bls)

### Protect job and plot identities

| Data | How to handle it |
|---|---|
| Farmer public key and pool identity | Supply only the public values requested by the plotter. Keep your wallet recovery phrase private. |
| Plot seed | Omit `--seed` for independent jobs so each gets fresh randomness from the OS. Protect an explicit seed. A weak or reused seed can let observers correlate plot identities. Reusing one with the same owner, keys and layout can duplicate plots. |
| Plot memo and `xchplot2-job-*.tsv` | Both contain private plot keys. Keep the manifest while you may need to resume an unseeded job. Protect backups and redact both from reports. |
| `.xchplot2` records and account state | Back up the records on the destination and the account state on the plotting host. A destination that cannot protect private data may hold only a locator. Keep migration journals and reader bindings with the job. |
| Compute invitation files | Each file carries one machine’s private key. Issue one per machine, transfer it privately and remove transferred copies after enrollment. |

A `fill` stores its seed, farmer and pool identity, and recovery settings. On a destination with owner-only storage these live in `.xchplot2/grow-farm.plan` and, during revision, `grow-farm.plan.next`. Otherwise the starting account holds the private records. New manifests and publication temporaries use owner-only Linux permissions or a protected owner-only Windows ACL. Existing jobs retain their recorded locations. [Back up or resume a fill](guides/fill.md#locate-and-back-up-job-records)

### Choose who can join a compute pool

The default `open` policy admits any machine that can reach an enrollment-enabled broker. To require approval, run `xchplot2 compute create --no-start --broker-policy approve` before the first ordinary fill. Use `--compute off` to keep that job local. [Enrollment policies](guides/compute.md#set-enrollment-policy)

Only the pool creator holds the signing key. With code pairing, the applicant generates its key locally and sends a signed, expiring request over TLS. Before installing its membership it checks the creator’s signature and proof of receipt of the one-time code. A dedicated broker can relay pairing. Work and control connections use mutual TLS and the signed membership policy.

A worker receives a task identity and bounded fragment or codec data. The plotting machine retains the destination paths, seeds and private plot memos. Enroll machines you trust to compute correctly. A plotting machine in multiple pools uses separate credentials for each. Revocation reaches disconnected machines when they receive the updated policy. A renewed certificate keeps the same node ID. A revoked node cannot renew its own access. [Renew or revoke a membership](guides/compute.md#renew-or-revoke-a-membership)

### Try paid compute with test coins

The [paid market](guides/paid-compute.md) is experimental. Its payment
contracts have not been independently audited. Use Testnet11 with test
assets only. Keep private links, profile backups and order records out
of logs and public reports. Neither the seller nor the pool needs the
buyer's plotting keys, and no one needs a wallet seed.

Public listings reveal the seller's price, provider ID and payout address.
A relay sees IP addresses, timing and transfer sizes. Either party can
use `--relay-only` to skip direct connections. Compare invitations over a
trusted channel. Inclusion in a directory does not endorse a seller.
Proof sampling can miss bad data. A buyer can withhold a receipt for
the latest delivery. Start with one member and review the fee allowance.
See the [operator limits](guides/market-pool.md#resource-limits) before
putting a relay on the internet.

## Explicitly out of scope

| Issue | Where to report it |
|---|---|
| Proof-of-space soundness or the PoS2 algorithm | [pos2-chip](https://github.com/Chia-Network/pos2-chip) |
| Chia consensus, wallet or farmer behavior | [chia-blockchain](https://github.com/Chia-Network/chia-blockchain) or [chia_rs](https://github.com/Chia-Network/chia_rs) |
| Performance or ordinary device compatibility | [xchplot2 issues](https://github.com/Jsewill/xchplot2/issues) |

## Response

We acknowledge security reports within a week. Fixes for both builds land on `main`. We credit reporters in the commit unless they ask otherwise.
