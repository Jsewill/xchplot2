# Configure readers and farming resources

> [!WARNING]
> Use test readers and test plots only. This plot format will not be valid
> on mainnet. Keep mainnet plot directories out of every replot profile.

Use this guide for a replot with multiple readers, remote service hosts, or resources that automatic discovery cannot measure. A local Chia replot normally uses the installed services and conservative limits.

[Start an ordinary replot](replot.md#start-a-replot) · [Measure harvester performance](farm-layout.md)

## Select a reader

`--farm-adapter chia|gigahorse|drchia` selects the installed reader interface.
The default is Chia. If you set `--chia-executable`, use the CLI belonging
to that reader. Each source phase captures
and fences a coherent bounded reader registry for the selected batch. After
construction and verification, migration refreshes source metadata before
retirement and checks each reviewed source and target reader's loaded scope
before each claim and unlink. Unexpected arrivals stop retirement. Reader,
configuration or reported version changes invalidate the review, apart from
the reviewed source-directory removal described below. DrChia builds
without a version RPC record explicitly labelled CLI version provenance instead;
that is not an independently reported running-service version. Unloaded ordinary
files record the selected reader's route context separately from their public
header identity; this does not claim that the reader loaded or decoded them.
Native source claims retain the exact reviewed object across interruption and recovery.
Registry calls, catalog traversal and native object reads have explicit time,
memory and output limits. Retirement requires no vendor proof checker or GPU
reconstruction of the old plot.

`--farm-adapter-timeout-ms N` sets the operation timeout for native readers and
farming services during inventory and migration. By default, a whole snapshot
has three minutes and each individual RPC has up to 30 seconds. A single
snapshot may start the installed Chia CLI many times to check the farmer,
harvester, full node and solver. An explicit value (`1..3600000` milliseconds)
gives every RPC the time remaining in that shared budget. The background
farming-health check uses the same limits.
File catalog checks have a separate allowance based on the number of entries.
If a farming service times out during a protected `fill`, the job retains its
work and retries. Check that the service responds. If it is healthy and the
snapshot needs longer, increase the limit. Supply it again when revalidating
or resuming a saved review. The farming response deadline, process resource
limits and checks before retirement still apply.

### Route old and new plots to different readers

For different source and replacement readers, add a `farm_adapters` object
beside `farm_resources` in the local `--harvester` profile:

```json
{
  "schema": 1,
  "target_route": "new-chia",
  "routes": [
    {"id": "old-gigahorse", "kind": "gigahorse",
     "root": "/home/farmer/.chia/gigahorse", "executable": "/opt/gigahorse/chia",
     "source_roots": ["/disk-a/plots"]},
    {"id": "new-chia", "kind": "chia",
     "root": "/home/farmer/.chia/test-farm", "executable": "/opt/chia/bin/chia",
     "source_roots": []}
  ]
}
```

Each source root must match one explicit route. Pass this local profile during
inventory, review and execution; saved public plans do not authorize executable
paths. The resource declarations must also match the saved review on resume.
An unexpected loaded plot stops progress until the catalog and workload are
reviewed again. During execution, only the catalog and replacements already
published by the private journal may appear in those readers' loaded registries.
For existing PoS2 plots, each reader-reported member count and collection must
match the on-disk header. Older readers can omit these fields for existing
plots. To confirm a new multi-member replacement, the farmer must report its
exact member count. If Chia retained old metadata after a group grew, refresh
its cached prover before repeating inventory or resuming migration.
Explicitly classified metadata artifacts remain protected; a reader reporting
one as a loaded plot contradicts its zero-workload classification and is refused.

### Connect to remote services

For authenticated remote services, a route can also declare `host` and
`services`, keyed by `harvester`, `farmer`, `full_node` and `solver`. Each service
entry supplies an absolute local `root` containing its existing private-CA CLI
configuration, `rpc_host` matching that configuration's `self_hostname`, and
`host` naming its physical resource host. Harvester, full-node and solver entries
also supply `node_id`, the service TLS identity seen by the farmer, and
`farmer_node_id`, the reciprocal farmer identity seen by that service. The
farmer's public and private connection identities can differ. These local
bindings select the authenticated contexts; a saved public plan imports none of
the executable paths or authentication authority.

Replacement and source paths must identify the same accessible native files for
the controller and selected harvester, such as an explicitly shared filesystem
with matching paths. RPC supplies public loaded metadata, not remote native
inode attestation. A matching pathname on an unrelated remote filesystem does
not establish the controller's exact replacement. Configure the actual shared
file namespace and physical storage/resource mappings before review.

### Declare a farm resource budget

The following declaration workflow is for manually reviewed resource envelopes.
It is optional for new migrations using automatic limits. A supplied schema 1
resource profile keeps this mode. Explicit `--resource-setting` declarations
also select it when starting without an automatic profile; incomplete
declarations are not silently promoted to guarantees.

The inventory contains an editable `farm_resources` template and a separate
`resource_preparation` checklist. Preparation generates local source filesystem
and drive aliases, CPU/RAM resources for selected physical service hosts, and
only the workload edges established by those bindings. Supported public format
parameters and selected reader/version provenance are filled when observed.
It does not select destination or scratch paths or invent capacities and costs.
The checklist groups missing declarations by purpose and gives their field
paths and required inputs. Every fact identifies its source and scope as
observed, declared or unknown. Migration setup uses the process's CPU affinity,
CPU bandwidth limits and available memory to establish local hardware ceilings.
Configured lookup threads and live free-memory snapshots do not establish
another service's workload bounds.
Saved quality-reader calibration includes the smallest and largest sampled
group membership when known. The Farm view shows when a requested group
size lies outside that range. Older profiles without a known sample range
show unknown coverage. Worst-case queues and the full-proof solver reserve
require separate inputs.
Profiles with a measured membership range use schema 3. Profiles that also
carry filesystem-specific storage measurements use schema 4. Use a build
that supports the profile schema to read it or its saved plans.

Reader measurements apply to the plot format used for calibration.
Older measurements without a format label apply to `pos2-1.0`.
If a profile reports a different format, repeat the calibration with
compatible plots or omit the profile to use automatic estimates.

### Build a resource profile

For a local setup, start with the controller, selected Chia services and source
files on the same physical host. Inventory all source and existing destination
data with the command above. The generated CPU/RAM nodes share that host; source
storage nodes share any observed drive aliases. An unrecognized data file gets
only its known storage edge until its decoder/service topology is declared.
For example, the generated local memory node has this shape; retain its actual
host and ID from the inventory:

```json
{
  "id": "memory:<observed-host>",
  "host": "<observed-host>",
  "kind": "host_memory",
  "capacity": 0,
  "capacity_known": false,
  "conditional_shared": false,
  "telemetry_required": false,
  "aliases": []
}
```

The zero capacity and false flags are deliberately unknown placeholders.
Use `--save-profile` during inventory or migration setup to retain reusable
declarations and explicitly selected local reader bindings:

```bash
xchplot2 plan --inventory /disk-a/plots /disk-b/plots \
  --chia-root /home/farmer/.chia/test-farm --chia-executable /opt/chia/bin/chia \
  --save-plan inventory.plan --save-profile farm-setup.json
xchplot2 plan /disk-a/plots --replot inventory.plan --harvester farm-setup.json \
  --save-profile migration-setup.json
```

Setup gathers selected destination/scratch resources and execution settings,
retains completed declarations, and prints remaining `--resource-setting`
templates plus the next command. Replace their uppercase placeholders with
reviewed values. For example, using the actual resource ID from the report:

```bash
xchplot2 plan /disk-a/plots --replot inventory.plan \
  --harvester migration-setup.json \
  --resource-setting 'resources[memory:HOST_ID].capacity=8589934592,capacity_known=true' \
  --save-profile migration-setup-next.json
```

Memory fields use bytes, service capacities use parallel lanes, and service,
queue, period and deadline bounds use microseconds. Selectors address stable
resource/workload IDs; settings cannot create physical resources, alter catalog
counts or select reader executables. JSON exposes `resource_settings`,
`settings_limited`, `continue_setup_command` and `next_command`. Setup exports
can remain incomplete and are not executable migration reviews. Once complete,
use the profile with `fill --replot`, or preview and optionally save a review
with `plan --replot --save-plan`. `fill --replot` also accepts the same
`--resource-setting` declarations. An ordinary
harvester profile can also seed automatic setup; adding explicit resource
declarations selects the reviewed workflow above. Keep profiles containing
`farm_adapters` or `compute_settings` private and local to the
machine where their executable and configuration paths are authorized.

### Review an existing resource profile

You can also edit the existing `farm_resources` object in a copy of the inventory
using the checklist: declare offered CPU/RAM/storage capacity, existing service and
whole-queue bounds, output/scratch mappings, whole-file construction bounds,
supervision for structural checks and replacement farming/full-proof cohorts.
Add proof verification bounds when selecting sampled or strict migration checks.
If a decoder or solver uses a GPU or another host, add its physical resources
and complete service/network demands. A local topology does not exempt those workloads.
Keep the original observations for comparison and save the completed copy as
`farm-resources.json`. Reuse the declarations during another inventory without
reentering the resource graph:

```bash
xchplot2 plan --inventory /disk-a/plots /disk-b/plots \
  --chia-root /home/farmer/.chia/test-farm --chia-executable /opt/chia/bin/chia \
  --harvester farm-resources.json --save-plan refreshed-inventory.plan --json
```

This copies the saved declarations unchanged, checks inventory counts and
reports physical binding differences beside the new observations. It does not
requalify the declared bounds. Review still checks the concrete migration and
every resource phase. A completed resource-only file or inventory within the
profile input size and parsing limits can also be supplied through
`--harvester FILE`. For a large catalog, copy its completed `farm_resources`
object into a standalone resource file, retaining any needed `farming_profile`
and `farm_adapters` objects beside it. Use the existing
[harvester profile workflow](farm-layout.md#size-groups-for-your-harvester) when supplying reader model inputs
or quality calibration for the intended PoS2 reader. Keep each inventory entry's
`workload_id` consistent with the profile's counts. Opaque data also needs a
workload reservation unless explicitly classified as `non-plot` with a reason.
That classification never makes the file a retirement candidate.

| Profile part | Required scope |
| --- | --- |
| `resources` | Physical host, CPU, host memory, GPU compute and memory, storage, controllers, network and solvers actually shared by the work. Aliases identify one resource, not extra capacity. Memory capacities are bytes; other capacities are concurrent service lanes. |
| `workloads` | Format, decoder/version, backend, pool difficulty, current and future quality/full-proof bursts, response deadline, provenance and complete resource costs for each existing cohort. |
| `uses` | Resident and transient memory, full carried-in queue bounds, and either explicit reserved lanes or bounded service times. Service times are microseconds; memory use is bytes. |
| `native` | Bounds for construction, structural supervision and selected proof checks, physical output/scratch/source mappings, controller and RPC supervision, and increasing member cohorts with separate new-farming and full-proof reserves. |
| `gate` | Maximum telemetry age and the recovery interval/sample count required before admitting work again. |

### Map services, storage and workers to hardware

`native.service_hosts` maps service roles to their physical resource hosts;
omitted roles use `native.host`. These labels must match the local adapter
bindings. For external pooling, set `native.min_pool_difficulty` to the lowest
difficulty covered by the full-solver envelope and `native.pool_protocol_version`
to `2` for the [v2 Plot NFT](plot.md#choose-the-right-plot-nft).
A live difficulty below that floor, or a different
protocol, stops further retirement. Higher difficulty remains within the
reviewed arrival bound. For a self-pooling v2 Plot NFT, leave both values zero.

Additional loaded farmer-side harvesters require reviewed aggregate workloads with
`external_service_node_id`, `external_service_host`, `plot_count` bounding loaded
files, and `external_service_members` bounding their full member population.
Their costs cover the receiver host and the shared farmer/solver resources.
These unscanned service reservations remain charged throughout migration and
cannot be retired as inventoried files. Unknown receivers or populations beyond
the reviewed bounds stop progress.

Unknown costs or capacities block admission. Declared reservations must cover
the entire workload; changing a flag to `bounded` does not measure that bound.
Partial-proof calibration does not supply a full-proof solver reserve. GPU
names and ordinals cannot identify an adapter. `devices --verbose` reports the
PCI identity when CUDA, HIP, Level Zero, or OpenCL exposes it. A shared GPU needs a
complete conditional service envelope; it has no guaranteed preemption or
isolation from another application's queues. Imported remote resource profiles
can support forecasts but do not grant control over remote services.

Native envelopes must explicitly cover future filters and the controller's
memory in each phase (`covers_future_filter` and
`phase_totals_include_controller`). Construction, verification and RPC
supervision run sequentially. Mandatory structural checks use the
`native.supervision` CPU, RAM and storage envelope and an isolated worker
restricted to one CPU, with memory and time limits. Selected full-proof checks
also require `native.verification` and `max_verification_us` bounds;
`verification_cpu_threads` defaults to one for new reviews.
Structural-only reviews do not need those proof-phase declarations. The
replacement farming cohort's `proof_reserve` remains required for the running
farm's full-proof service, independently of the migration check policy.
Each phase's CPU envelope includes its concurrent controller or monitor and
capped worker, within the inherited CPU set.
GPU session envelopes cover the full inherited CPU set in every phase:
retained GPU runtime threads are not constrained by the host worker limit.
They also require an explicit `standing_gpu_bytes` resident-memory bound in
every phase for retained contexts, runtime caches and tables. Supply a complete
declared or measured bound; it is additional to the allocation grant, and the
VRAM safety margin does not substitute for it. GPU preflight can perform bounded
active device probes.
Construction and verification service costs cover the entire file up to
`max_group_members`, including all internal batches and windows.
`max_batch_members` limits an individual construction batch; a measured cost
for one batch is insufficient for a larger file. An operation timeout does not
measure or enforce its per-resource service cost.
Declared bounds must cover every permitted execution setting, including smaller
worker, batch and memory limits; measurements at one setting do not establish
that envelope.
For resources marked `conditional_shared`, admission adds all declared work and
queued blocking time and checks response deadlines. This permits conditional
sharing of a CPU or disk lane; it does not establish a measured service bound.

Shared compute also needs a reviewed migration envelope. `native.compute_workers`
maps each worker's authenticated `tls_identity` to its physical `host` and,
where used, `gpu_identity`. Declare the configured `cpu_threads`, `slots`,
`host_bytes`, `gpu_bytes`, standing host/GPU memory and permitted `allowed_kinds`
(`generate-cpu`, `generate-gpu` or `encode`). Each worker's `reservation` covers
its entire service, including work from other owners; idle status supplies no
extra capacity. The host-memory partition already includes the worker baseline.
`native.compute_owner_identity`, `compute_broker_identity` and
`compute_broker_host` bind the owner and broker; `compute_services` reserves the
persistent session/codec and broker resources. Migration setup authenticates
discovered workers, including workers advertised before a broker starts, and
imports their physical host, configured CPU/RAM partition and known GPU identity.
Existing declarations are preserved. Shared physical resources are counted once.
Unknown network costs, GPU residency and foreign farming service bounds remain
explicit setup requirements; observed idle capacity cannot supply those bounds.
Missing mappings or grants beyond the reviewed envelope block admission.
On resume, automatic remote encoding uses the available RAM within the saved
local service budget. A pool with generation-only workers can still supply
members. An explicit `--compute-codec-ram` must fit the reviewed budget.
Protected migration gives the owner/client/codec and the worker independent
CPU gates. Its reviewed envelope reserves both workloads in full, so a local
offer may exceed `--workers` when physical capacity and complete phase bounds
permit it. Ordinary plotting retains its shared owner/worker gate.
Local GPU worker reservations also cover the complete inherited CPU affinity
for GPU runtime threads, as well as offered task CPUs and GPU allocation/residency.

`fill --replot` permits the whole-file reclamation needed for the active
replacement's output, scratch and farming resource budget. It selects a bounded
set of sources and reserves the complete output on its destination before using
the remaining space for scratch. With `--destination-temp on`, scratch can use
the other selected destinations too; no dedicated temporary drive is required.
Independent drives are preferred for scratch. The disk scheduler adjusts its
active drive count, transfer sizes and pacing from completed I/O and, on Linux,
kernel block service. Physical aliases share one gate. When the installed local
reader's configured log supplies recent farming completions, slow responses
reduce construction pressure and healthy samples allow gradual recovery.
Missing, disabled, remote or unsupported logs retain conservative tuning.
Capacity reservations still cover complete outputs and checkpoints. These
observations do not establish a farming latency guarantee on an unqualified HDD
array; an allocation or synchronization call already running must return before
the scheduler can yield that drive.
