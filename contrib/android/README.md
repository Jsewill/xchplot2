# Try an Android worker

Use a plugged-in Android phone to make three small plot members. The
computer joins them into one file, compares every byte with a known CPU
result and checks a sample of full proofs. It then discards the file.
You need **no Chia installation, farm keys or plot drives**.

This is an experimental foreground app. It runs the same CPU worker as
the desktop build. The lab uses an isolated pool and synthetic test data.
Use a trusted private network with a direct route to the computer.
This is a local test build, separate from the desktop release.

## Connect your phone

1. On the Linux computer, [start the test pool](#start-the-test-pool).
   Open [Switchboard on this computer](http://127.0.0.1:18448/).
2. Connect your phone to the same network. Transfer the APK from the
   computer by USB or scan the QR code on the computer. The QR code
   downloads the app over local HTTP. Use a cable if you don't trust
   the network. The computer shows the expected SHA-256 under the link.
   Install only the APK you built. If Android asks for permission to
   install from this source, turn it off again after installing.
3. Plug in your phone, open **xchplot2** and check **Broker address**.
   Use the address and port shown on the computer. Tap **Pair phone**.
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
- **Try k28** is optional. First pass a smaller check. On the phone,
  stop lending, choose **3.5 GiB · k28**, confirm and restart lending.
  If both devices have room, use **Try k28** on the computer. It requests
  one full-sized strength-2 member. Check **Free RAM** first. A Pixel 7
  Pro needs at least 4.5 GiB available to start this check, including
  1 GiB reserved for Android. The dialog shows how much your phone needs.
  Allow over 1 GB of Wi-Fi traffic.
  Android can stop a memory-heavy process even when its initial checks pass.

**Cancel check** stops the current test and keeps the pairing.
To finish, tap **Stop lending** or **Stop watching**. Tap **Forget this
pool** on the phone and **Close lab** on the computer. Closing the browser
tab leaves the lab running. Closing the lab or pressing Ctrl+C stops the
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
| **Local link needed** | Check the Wi-Fi network and broker address. The test app waits while a VPN is active. Use a trusted direct connection when available. Existing pairing survives a network change. |
| The download or pairing times out | Put both devices on the same private LAN. Check the computer’s address, Wi-Fi client isolation and any VPN. Allow incoming TCP from the phone on the computer’s broker port 18449. Port 18448 is needed on the LAN only for the download. |
| The phone connects but no results arrive | Check that the computer can connect back to the phone on TCP 18445. The pool needs a two-way connection. Keep one phone lending and the screen open. |
| A previous session worked | If the pool IDs match, reconnect and tap **Start lending**. If you forgot the pool or the lab restarted with a new ID, pair again, then pass a small check before k28. |
| **Start lending** is dimmed | Read **Before you lend**. Check that **Power** says **Plugged in**. A charge limit is fine. The app shows the free RAM needed for the selected allowance. Close other apps or use 512 MiB for k18 and k22. |
| Lending pauses | Connect power, choose unmetered Wi-Fi, let the phone cool or free memory. Select 512 MiB. Tap **Start lending** when conditions improve. |
| A check stops | Keep the worker active until the computer verifies the file. Retry with a small check. If a byte comparison fails, stop and report the device model, Android version and message. |

Lending uses two CPU threads and one task at a time. The allowance
covers worker resources. Android, the app UI and other processes also
need memory. A session lasts up to 15 minutes. The worker withdraws when
you leave the app, unplug, change networks, turn on Battery Saver, run
low on memory or reach moderate thermal stress. It never starts in the
background. The app keeps its pool membership in private app storage.
It needs no shared storage permission and saves no plot files on the phone.

## Start the test pool

Use a Linux computer with `xchplot2` on your PATH, Python 3.11 or newer,
`qrencode` and room on `/dev/shm`. Run the following from the repository
root. First [build the APK](#build-the-apk) if you haven’t already.
Replace the example address with the computer’s private IPv4 address.

```bash
python3 contrib/android/lab.py --address 192.168.1.20 \
  --xchplot2 "$(command -v xchplot2)"
```

Only the workstation’s loopback address serves the controls. On the
selected LAN address, HTTP serves just the APK at a temporary URL.
Enrollment requires approval. Pool discovery is off. The app and broker
use the existing [compute pool protocol](../../guides/compute-network.md).
The desktop uses a private directory in RAM for temporary membership,
manifests and output.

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
still watch. For an emulator, start the lab without `--address`. With
only the test emulator selected, use `adb reverse tcp:18449 tcp:18449`
and `adb forward tcp:18445 tcp:18445`, then enter `127.0.0.1:18449`.

## Use an existing pool

The test app also works with [an existing broker](../../guides/compute.md#set-enrollment-policy)
on the same LAN. Enter its address and port, usually 18444. The phone
requires at least manual approval, even when the broker is open.
For a code-protected pool enter the phone’s one-time code on the broker.
Invitation files are unsupported. Restrict testing to a pool you control.

The plotting machine keeps the job, keys and drives. In `fill --tui`,
press **3** and look for the phone’s `android-…` label. Delivered members
show that the phone contributed. Press **1** for published files.
A worker may wait when no suitable work fits its allowance. A successful
test does not establish a speedup on Wi-Fi or support for phone farming.

[More about mobile testing and its limits](../../guides/development/mobile.md)
