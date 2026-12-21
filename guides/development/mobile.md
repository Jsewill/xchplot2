# Where phones and tablets can help a farm

**Design proposal.** xchplot2 manages plotting jobs. The Chia farmer
and harvester handle farming.
You can [check a fill from Android or iPhone](../dashboard.md#check-a-fill-from-a-phone)
through an existing SSH connection. The current release has no native
mobile app, phone worker or built-in web server.

The first priority is to [reduce CPU plotting memory across platforms](cpu-memory.md#can-one-k28-member-fit-in-3-gib).
Then test whether an idle phone can shorten a real fill. A shared web
interface is useful independently. A phone can tell you that a drive
needs attention even if it never produces a plot.

## Keep the farm working when the phone leaves

| Role | What the phone would do | Where the work should live |
|---|---|---|
| Monitor | Show progress, lookup delays and problems | Android, iPhone or tablet browser |
| Manage | Request a pause or resume and show its outcome | The controller validates and applies the request |
| Lend compute | Generate one member or encode a small chunk | A willing device with a measured benefit |
| Check a file | Inspect a selected plot or validate a test result | On the device holding the data where possible |
| Plot to attached storage | Publish directly to a drive | Defer until disconnect and recovery tests pass |
| Farm | Answer time-sensitive challenges from stored plots | An always-on farmer and harvester |

A [Chia harvester](https://docs.chia.net/chia-blockchain/architecture/harvesters/)
must be able to reach its plots when a challenge arrives. A phone could
hold test plots or read an attached drive. Sleep, a lost connection or an
unplugged drive could still cost a farming opportunity. A plotting task
can be retried. A missed farming deadline cannot. A successful proof
check alone does not establish that a phone can farm reliably.

If testing mobile farming, start with a harvester on a spare device and
a separate test farm. Measure missed challenges and the slowest lookups
with the screen locked, the drive waking and the network reconnecting.
Compare the same plots on an always-on host. Keep production farming
independent of the trial.

Keep the farmer, harvester, private job records, plot keys, assembly,
publication and replot decisions on their existing hosts. A phone leaving
the network must never authorize a deletion or strand a job. The
[current plot format is for testnet11](../../README.md#xchplot2).

## A dashboard you can read at a glance

The proposed home screen would answer three questions in order.

1. **Is the farm healthy?** Show the last live update, active job and any
   action needed. Distinguish an unreachable controller from a stopped job.
   Label saved readings with their age. Show missing lookup data as unknown.
2. **Is plotting progressing?** Lead with seconds per newly published
   member, estimated finish time and completed capacity. Show generation,
   assembly and writing separately so users can see progress before a
   large group finishes.
3. **What needs me?** Put the affected drive or worker, the consequence and
   the next safe action together. For example, “Bay 37 is offline. Four
   other drives are still filling. Reconnect Bay 37 to resume it.”

Tap through to **Workers** for deliveries, link speed and estimated time
saved, **Drives** for remaining space, health and replot state, and
**Activity** for waits, retries and bottlenecks. Keep lookup delays and
verified replacement capacity visible during a replot. Use text labels
alongside graphs and color. Let people opt in to alerts for problems that
need action and one follow-up when the problem clears.

The existing [browser view](../dashboard.md#watch-in-a-browser) writes
private HTML files. Preserve that offline option. A separate, opt-in
HTTPS service could use the same dashboard data for an installable web
app. It would open on the local network from a link or QR code, with
access approved on the controller. No cloud account would be necessary.
On iOS, [web push](https://developer.apple.com/documentation/usernotifications/sending-web-push-notifications-in-web-apps-and-browsers)
requires a supported Home Screen web app. The dashboard should work
without notifications.

Start with read-only access. An open compute pool must grant **no**
management rights. Give each viewer a revocable grant, hide paths and
identifiers by default, and exclude secrets from pages and notifications.
For optional controls, show the job and affected drives before sending
a request. Show “pending” until the controller confirms the checkpoint.
Never replay stale actions after reconnecting. Keep drive retirement,
early deletion and ownership transfers at the controller.

## Would lending a phone make a fill faster?

The test is **time to the last published file**. A faster generation
counter can hide a slower fill if transferring one more result blocks
another worker. Start with a single task and [measure the complete
route](../scheduling.md#decide-whether-another-worker-would-help).

In one [wired k28 comparison](../measurements/workers.md#worker-assembly-and-destination-writer-count),
encoded contributions averaged 1.058 GB per member and packed fragments
1.158 GB. At those sizes, transferring one result takes at least the
following time, before protocol overhead.

| Sustained link rate | Encoded | Packed |
|---|---:|---:|
| 100 Mb/s | 84.6 s | 92.6 s |
| 300 Mb/s | 28.2 s | 30.9 s |
| 500 Mb/s | 16.9 s | 18.5 s |
| 1 Gb/s | 8.5 s | 9.3 s |
| 2.5 Gb/s | 3.4 s | 3.7 s |

For an idealized example, suppose a phone delivers one usable member
every 60 seconds, including transmission. Add the delivery rates and
take the reciprocal to get seconds per member. These examples assume
independent capacity and enough assembly and disk bandwidth. No phone
speed has been measured.

| Existing s/member | One phone added | Five phones added |
|---:|---:|---:|
| 1.80 | 1.75 | 1.57 |
| 5.00 | 4.62 | 3.53 |
| 10.00 | 8.57 | 5.45 |
| 20.00 | 15.00 | 7.50 |

Measure sustained throughput in both directions. Generation and delivery
can overlap, and several phones may share one Wi-Fi channel. Price the
return trip for encoding tasks too. Prefer small encoding tasks when a
member cannot fit **and** a round trip beats local encoding. Otherwise
show why the worker is waiting. Recheck when conditions change, and keep
a slow final task off the critical path.

## The first device trial

The [Pixel 7 Pro](https://support.google.com/pixelphone/answer/7158570?hl=en)
has a Tensor G2 and 12 GB of RAM. Installed memory includes Android and
other applications. A four-thread k28 strength-2 [CPU worker](cpu-memory.md)
needs about 3.80 GiB with dense tables or 4.50 GiB with direct tables.
The CPU plotter can [pack the first table](cpu-memory.md#can-one-k28-member-fit-in-3-gib)
and finish in one pass with 3,840 MiB, two passes with 3,456 MiB or
three passes with 3,052 MiB. These allowances exclude transport and
the operating system. Phone performance and memory limits still need
testing on the device.
[Android 17 introduced per-app memory limits on Pixels](https://developer.android.com/blog/posts/preparing-your-app-for-broader-memory-limits).
On devices that enforce them, [check the limits](https://developer.android.com/about/versions/17/behavior-changes-all#mem-limit-test)
for both visible and non-visible processes. Measure the whole worker,
including transport, before offering any work to a broker.

On phones with 8 GB or less, start with monitoring and small encoding
tasks. Even on a 12 GB or 16 GB device, decide whether to offer a full
member from live available memory and the measured worker budget.

1. **Check the device.** Report usable memory, CPU features, temperature
   status, power source and network. Explain a refusal before allocating.
   Use synthetic identities and no internal flash scratch. Begin with
   the [CPU qualification fixture](../../contrib/pos2-reference/README.md#qualify-standalone-cpu-generation)
   at k18. Check the reference bytes and full proofs. This only tests correctness.
2. **Test a full member.** When memory permits, repeat at k28 strength 2.
   Stream to the controller if local storage would be needed. Check the
   result independently there. Record peak process memory, generation,
   encoding, transfer and publication times.
3. **Join a test pool.** Let the user select a discovered pool or enter
   its address. Check the [return connection](../compute-network.md)
   before accepting work. Compare the same job with the phone absent,
   present and withdrawn mid-task. Confirm that the controller retries
   safely and publishes each member once.
4. **Check sustained benefit.** After warmup, aim for ten k28 deliveries
   and repeat the comparison after the phone warms up. Report thermal
   changes, retries, energy per delivered member where measurable, and
   seconds per new member through final publication. Stop if pressure
   rises. A safe refusal is a useful result.

For a phone that cannot fit k28, first test an encoding chunk and a
read-only proof check on a small local fixture. Sending an entire group
over Wi-Fi for verification can cost more than checking it where it lives.
Record whether each task saves time for the owner.

Start only with consent. Default to charging, idle, unmetered operation
with automatic CPU and memory limits. Always show **Stop lending**.
Reduce work when warm, withdraw on memory pressure, active use, unplug
or a metered connection, and resume only after conditions stabilize.
Test screen lock, loss of Wi-Fi, app termination and controller restart.
If the system suspends the app first, the existing
[lease and retry rules](../scheduling.md#recover-unfinished-work-when-a-worker-leaves)
must protect the job.

## Platform choices

Share the CPU generator and worker protocol across platforms. Give the
mobile build a CPU-only target that can run without a GPU runtime. Keep
permission prompts, power monitoring and task cancellation in the app.

- **Android.** Start with a CPU-only build of the shared C++ code using
  the [Android NDK](https://developer.android.com/studio/projects/add-native-code).
  A Kotlin and Compose interface could call it through JNI. Check
  [ARM crypto support](https://developer.android.com/ndk/guides/cpu-features)
  separately from Neon. Linux ARM64 archives need glibc. Android uses
  [Bionic](https://android.googlesource.com/platform/bionic/).
  Account for [memory pressure](https://developer.android.com/topic/performance/issues/lmk),
  [thermal headroom](https://developer.android.com/reference/android/os/PowerManager#getThermalHeadroom(int)),
  [LAN permissions](https://developer.android.com/privacy-and-security/local-network-permission)
  and [background service limits](https://developer.android.com/develop/background-work/services/fgs/timeout).
- **iPhone and iPad.** Start with the same web interface. Qualify native
  CPU work on physical devices before considering GPU work.
  [Continued processing](https://developer.apple.com/documentation/backgroundtasks/performing-long-running-tasks-on-ios-and-ipados/)
  supports user-started jobs that can expire or be canceled. Plan for
  short sessions and [local network permission](https://developer.apple.com/documentation/technotes/tn3179-understanding-local-network-privacy).
  Use a simulator to check layouts, then test sleep, cancellation and
  [thermal response](https://developer.apple.com/documentation/foundation/processinfo/thermalstate-swift.enum/serious)
  on a physical device. A Mac result cannot establish phone compatibility.
- **Graphics.** Benchmark matching, sorting and transfers with
  [Vulkan compute](https://docs.vulkan.org/guide/latest/compute_shaders.html)
  on Android and [Metal](https://developer.apple.com/metal/) on Apple
  hardware. Check device capabilities first. Count shared CPU and GPU
  allocations against one physical budget. Compare sustained throughput
  and watt-hours per verified member after warmup. Android tests
  should cover Qualcomm Adreno, Arm Mali and Immortalis, and Samsung
  Xclipse. A Vulkan implementation could also benefit desktop devices. Existing
  [OpenCL requirements](../hardware.md#memory-requirements) include
  capabilities and memory counters that need checking on each adapter.
- **Distribution.** [Google Play](https://support.google.com/googleplay/android-developer/answer/13607354)
  permits remote management and prohibits on-device cryptocurrency
  mining. [Apple’s review guidelines](https://developer.apple.com/app-store/review/guidelines/#cryptocurrencies)
  also restrict mining. Neither statement settles how a plotting worker
  would be classified. Keep monitoring usable independently. Review
  distribution before offering compute, including any separate Android
  test package.
