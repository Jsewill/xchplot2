# Lend CPU time with xchplot2 Worker

Use a plugged-in Android phone to make three small plot members. The
computer joins them into one file, compares every byte with a known CPU
result and checks a sample of full proofs. It then discards the file.
You need **no Chia installation, farm keys or plot drives**.

Keep xchplot2 Worker open while lending. It runs the same CPU worker as
the desktop build. The lab uses an isolated pool and synthetic test data.
Use a trusted LAN or [a private VPN](#use-a-private-vpn) with a route
to the computer. Choose **xchplot2 Worker** to lend CPU time. The
[farm viewer](../../guides/app.md#connect-a-second-machine) is a separate app.

The worker APK for 64-bit Arm phones running Android 11 or later is
`xchplot2-0.19.0-android-arm64-worker.apk`. Check the SHA-256 against
the release before installing. A previous local test installation has
a different signing key. To switch to the release, uninstall the local
worker and pair again.

## Connect your phone

1. On the computer, [start the test pool](#start-the-test-pool). Open
   the local page printed by xchplot2.
2. Scan the QR code from the same trusted network. Choose **Need the app?**
   to [install xchplot2 Worker](../../INSTALL.md#android) and return to the
   phone page. For a locally supplied APK, check its SHA-256 on the computer.
3. Plug in the phone and tap **Open the Android app**. Check the pool and
   address before tapping **Pair phone**.
4. Match the **request ID** and **pool ID** on both screens. Select
   **Approve** on the computer. Deny unfamiliar requests.

| Phone | Computer |
|---|---|
| [![The phone shows the request ID and pool.](screens/pair.png)](screens/pair.png) | [![The desktop shows the matching request with Approve and Deny.](screens/approve.png)](screens/approve.png) |

These screenshots show an emulator. On a real phone, use the computer’s
LAN address. `127.0.0.1` refers to the device itself.

## Make and check a file

Leave **512 MiB** selected. Tap **Start lending** and keep the app open.
Once the computer says **Phone connected**, click **Run k18 check**.

| On the phone | On the computer |
|---|---|
| [![Work delivered with three members sent.](screens/delivered.png)](screens/delivered.png) | [![The controller confirms a byte match and reports how many full proofs passed.](screens/verified.png)](screens/verified.png) |

**Work delivered** means the phone sent its results. Wait for **k18 plot
verified** on the computer. The count of full proofs varies with the 32
random challenges. **To file** includes requesting the work, generating,
transferring and writing the file. It excludes verification.

- **Try k22** repeats the check with a larger payload. Keep the 512 MiB
  setting. The computer never generates members as a fallback.
- **Watch pool** shows activity without lending, even on battery. Tap
  **Stop lending** first. The watch screen shows totals since the broker
  started, while the lending screen counts work from this session.
- **Try k28** requests one full-sized strength-2 member. First pass a
  smaller check. Stop lending on the phone, choose **Auto k28**, review
  the memory and CPU allowance and restart lending. Use **Try k28** on
  the computer. Allow over 1 GB of Wi-Fi traffic.

### Choose a memory allowance

| Setting | What the phone offers |
|---|---|
| **512 MiB** (default) | Small checks and encoding, up to two CPU threads. |
| **3.5 GiB** | A fixed limit for k28, up to two threads. |
| **Auto k28** | A budget based on available RAM, up to 4 GiB and half the available CPUs (one to four threads). |

The confirmation shows how much **Free RAM** you need, including room
for Android. More passes over the data save memory but can take longer.
Auto can reduce the offer before starting. It never raises your approved
limits during a session. Android can still stop a memory-heavy app.

**Cancel check** stops the current test and keeps the pairing.
To finish, tap **Stop lending** or **Stop watching**. Tap **Forget this
pool** on the phone and **End session** on the computer. Closing the browser
tab leaves the session running. Ending it or pressing Ctrl+C stops the
broker and deletes the test pool. Each restart creates a new pool.

### One full-size member on a Pixel 7 Pro

With the 3.5 GiB setting, one k28 strength-2 member took 3 minutes
49.69 seconds from request to assembled file. The Pixel supplied all
the generation work over Wi-Fi. The desktop checked the file in RAM.
[Read the test conditions and limitations](../../guides/development/mobile.md#the-first-device-trial)
before comparing it to a fill.

[![k28 verified, 1,008.8 MiB received, 27 full proofs.](screens/pixel-k28.png)](screens/pixel-k28.png)

## If something stops

| What you see | What to do |
|---|---|
| **Local link needed** | Check the Wi-Fi network and broker address. A LAN pairing waits while a VPN is active. To change routes, forget the pool and pair again. |
| **Check your VPN** | Check that the VPN carries the broker’s private subnet. Android must report unmetered Wi-Fi and a private IPv4 address for this VPN. A default route alone is insufficient. |
| The download or pairing times out | Check the computer’s LAN address, Wi-Fi client isolation and any VPN. Allow incoming TCP from the phone on the printed ports. The page normally uses 18447 and the temporary broker uses 18449. |
| The phone connects but no results arrive | Check that the computer can connect back to the phone on TCP 18445. The pool needs a two-way connection. Keep one phone lending and the screen open. |
| **Test pool unavailable** on the computer | Wait for the page to reconnect. **Cancel check** still stops a running test. If a request reappears, match the request and pool IDs again before approving. |
| A previous session worked | Reload the computer’s page after a restart. If the pool ID, broker address and port still match, tap **Start lending**. If any changed, tap **Forget this pool**, scan the new QR code and pair again. For a new test pool, pass a small check before k28. |
| **Start lending** is dimmed | Read **Before you lend**. Check that **Power** says **Plugged in**. A charge limit is fine. The app shows the free RAM needed for the selected allowance. Close other apps or use 512 MiB for k18 and k22. |
| Lending pauses | Connect power, choose unmetered Wi-Fi, let the phone cool or free memory. Select 512 MiB. Tap **Start lending** when conditions improve. |
| Android closed the app | Reopen it and check the memory message. If Android reported an app limit, stick with 512 MiB or **Watch pool**. Free system RAM alone cannot raise a per-app limit. |
| A check stops | Keep the worker active until the computer verifies the file. Retry with a small check. If a byte comparison fails, stop and report the device model, Android version and message. |

Lending uses one task at a time. A warm phone offers only one CPU
thread for new work. An active task may finish first. The allowance
covers worker resources. Android, the app UI and other processes also
need memory. A session lasts up to 15 minutes. The worker withdraws when
you leave the app, unplug, change networks, turn on Battery Saver, run
low on memory or reach moderate thermal stress. It never starts in the
background. The app keeps its pool membership in private app storage.
It needs no shared storage permission and saves no plot files on the phone.

## Start the test pool

Host the test pool on **Linux or Windows** with the
[current desktop source build](../../INSTALL.md#build-from-source).
On Apple Silicon, use [an existing pool](#use-an-existing-pool) or
[try browser practice](../../guides/phone.md#try-it-on-iphone-or-android).

If you installed native CUDA with a Linux package, Cargo or CMake,
use `xchplot2-cuda` in place of `xchplot2` in these examples.
Run `xchplot2 phone` if you already installed the app.
To offer a [locally built APK](#build-the-apk) from the same page, run
this instead.

```bash
xchplot2 phone --apk build/android/artifacts/xchplot2-android.apk
```

Only the workstation’s loopback address serves the controls. Keep the
temporary LAN link private. It serves the practice page and optional APK over HTTP.
Enrollment requires approval. Pool discovery is off. The app and broker
use the existing [compute pool protocol](../../guides/compute-network.md).
The desktop uses a private temporary directory, preferring RAM when
available. No separate server or QR tool is needed.

## Build the APK

Use Linux x86-64 with a JDK (tested with JDK 21), Rust, CMake, Ninja,
Make, Git, Perl, Python 3, curl, zip and OpenSSL. Install Android SDK
Platform 36, Build Tools 36.0.0 and NDK 29.0.14206865. Set
`ANDROID_HOME` to the SDK directory. You can set `ANDROID_NDK_ROOT`
to select the NDK installation.

```bash
rustup target add aarch64-linux-android x86_64-linux-android
bash contrib/android/build.sh --broker 192.168.1.20:18449
```

`--broker` prefills an editable address. Omit it for a blank address.
An address never enables VPN access or starts a pairing.
The APK contains no pool credentials. The build fetches pinned source
dependencies if they are absent. Use `--openssl-archive FILE` for a
local copy of the pinned OpenSSL source tarball. `--arm64-only` skips
the x86-64 emulator build.

The APK and digest are in `build/android/artifacts/`. Keep
`build/android/signing/` private and reuse it to install test updates.
With `--output DIR`, pass `--apk DIR/artifacts/xchplot2-android.apk`
to the lab. This direct SDK build uses the existing CMake worker
target. It requires no desktop GPU toolkit or Gradle installation.

The app targets Android 11 and later on 64-bit Arm or x86. Lending
requires Arm AES or x86 AES, SSSE3 and SSE4.1. An unsupported CPU can
still watch. For an emulator, use `xchplot2 phone --address 127.0.0.1`. With
only the test emulator selected, use `adb reverse tcp:18449 tcp:18449`
and `adb forward tcp:18445 tcp:18445`, then enter `127.0.0.1:18449`.

To check the address and network rules with just a JDK, run from the
repository root.

```bash
mkdir -p build/android/route-tests
javac --release 11 -encoding UTF-8 -d build/android/route-tests \
  contrib/android/src/org/xchplot2/switchboard/BrokerRoute.java \
  contrib/android/tests/BrokerRouteTest.java
java -cp build/android/route-tests org.xchplot2.switchboard.BrokerRouteTest
```

### Sign a release

Use a dedicated release keystore with one signing key. Keep the
keystore and its password file private, outside the checkout. Use the
same signing key for updates. Install the Rust standard library notices
and the repository’s release notice generator before signing.

```bash
rustup component add rust-docs
cargo install --locked --features cli cargo-about --version 0.9.2
cargo fetch --locked --manifest-path keygen-rs/Cargo.toml
bash contrib/android/build.sh --release \
  --keystore /path/to/worker.p12 --password-file /path/to/password
```

Release mode builds only the Arm64 worker and rejects `--broker`. It
bundles runtime notices and checks the signature and alignment. The APK
and its SHA-256 file go to `build/android/artifacts/` by default.

## Use an existing pool

The test app also works with [an existing broker](../../guides/compute.md#set-enrollment-policy)
on the same LAN. Scan the code from `xchplot2 phone --broker IP:PORT`
using the broker's private IPv4 address, or enter its address and port
(usually 18444) directly in the app. A [running fill](../../guides/phone.md#help-a-running-fill)
can use a different port each time. The phone requires at least manual
approval, even when the broker is open.
For a code-protected pool enter the phone’s one-time code on the broker.
Invitation files are unsupported. Restrict testing to a pool you control.

The plotting machine keeps the job, keys and drives. In `fill --tui`,
press **3** and look for the phone’s `android-…` label. Delivered members
show that the phone contributed. Press **1** for published files.
A worker may wait when no suitable work fits its allowance. A successful
test does not establish a speedup on Wi-Fi or support for phone farming.

[More about mobile testing and its limits](../../guides/development/mobile.md)

## Use a private VPN

For an existing pool on another trusted network, use an approved VPN
such as Tailscale. The phone still needs unmetered Wi-Fi. No public port
forwarding is needed. Your VPN must allow connections in both directions.

1. Connect the phone, broker and plotting computer to the VPN. On the
   broker, select the [VPN interface](../../guides/compute-network.md)
   and allow pairing by approval or code. Check the broker’s VPN IPv4
   address and current TCP port. The plotting computer needs a return
   route to the phone’s VPN address on TCP 18445.
2. In the Android worker, enter that address and port. Select **Use
   private VPN**, then **Pair phone**. Check the pool and request IDs
   on both devices before approving. To change a previous LAN pairing,
   use **Forget this pool** first.
3. Try **Watch pool** first, then **Stop watching** and **Start lending**.
   Check the phone’s worker label and deliveries on the plotting computer.
   If watching works but no work arrives, check the return route and
   the VPN’s access rules.

The VPN must have its own route to the broker within a private IPv4 block
or the shared `100.64.0.0/10` block used by Tailscale. The app checks the
phone’s VPN address before advertising it to the pool. A shared address
alone does not enable access. A VPN pairing always requires a VPN.

The worker binds its sockets to the selected network. It stops when
Android reports a lost VPN or route, metering, or mobile data. It cannot
control a VPN provider’s own network handover. If you need to prevent
any mobile data usage, turn off mobile data before connecting.
