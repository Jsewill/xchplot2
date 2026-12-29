# Connect a phone

| I want to… | Use |
|---|---|
| Watch or manage a job | [xchplot2 on Android](app.md#connect-a-phone-or-tablet) with a private farm invitation |
| Lend CPU time without installing an app | [A browser on Android or Safari on iPhone or iPad](#help-a-running-fill) |
| Lend CPU time with the Android app | [xchplot2 Worker](#lend-cpu-time-from-android) |

The two Android apps pair separately. Lending CPU time grants no farm controls.

To try one small plot without a computer, [open the browser demo](https://jsewill.github.io/xchplot2/#try).
To help a job that's already plotting, [connect to its pool](#help-a-running-fill).

For lending, connect the phone and the Linux or Windows computer to the
same trusted Wi-Fi or a [private VPN](#use-a-private-vpn).

For a test without keys or farm drives, open **Workers → Add worker →
Connect a phone**. Leave the existing pool blank and choose **Show QR code**.
Review the network, choose **Start phone session**, then scan the code.
Match requests and run the checks in that window.

If you prefer the terminal, run this instead and leave it running. For
native CUDA installed with a Linux package, Cargo or CMake, use
`xchplot2-cuda`.

```bash
xchplot2 phone
```

On Linux with a [local container build](../INSTALL.md#container), use
`podman run --rm -it --network host xchplot2:cpu phone` so the QR code
points to the computer's LAN address.

The terminal prints two links. Keep the phone link private. The pages
use local HTTP.

- **Open on your phone** — Scan the QR code with your phone's camera or open this link on the phone.
- **On this computer** — Open this link in the computer's browser to see the QR code, follow the check or approve a worker for the temporary pool.

## Use a private VPN

For a phone on another network, connect both devices to a trusted,
encrypted private VPN. Choose **Private VPN** in the app or set `--address` to the
**computer's** VPN IPv4 address. For example, to start a test session on
a computer assigned `100.80.0.20`, run

```bash
xchplot2 phone --address 100.80.0.20
```

To [help a running fill](#help-a-running-fill), add the broker address and
port shown by that job. For example, if its broker runs on another member
of your private network, use

```bash
xchplot2 phone --address 100.80.0.20 --broker 100.80.0.21:18444
```

The shared range `100.64.0.0/10` requires an explicit local address.
The computer must reach a broker in that range through the selected VPN
address. Mobile carriers also use these addresses. Only use an address
assigned by your private VPN. Keep the HTTP page inside the tunnel, allow
the printed TCP port only to trusted devices and never forward it to the
internet. The control page stays on the computer.

On iPhone or Android, open the phone link in the browser. The computer
connects to the broker. If you use the Android worker app, turn on
**Use private VPN** before pairing. The app connects to the broker directly.
Use unmetered Wi-Fi even with a VPN. Your mobile plan can still charge for
traffic through the tunnel.

## Try it on iPhone or Android

Tap **Make a practice plot** and keep the tab visible. The phone makes a
small file in memory and sends it to your computer. The computer checks
every byte against its own plot, verifies full proofs and discards the
test file. Look for **Every byte matches**. You don't need an app, a Chia
installation or farm keys.

[![Practice result in a phone browser.](../site/screens/phone.png)](../site/screens/phone.png)

Start with k18, the smallest test. If the computer prepared larger sizes,
tap **Quick check** to choose one. If there's no size selector, only k18
is available. To retry larger sizes, check the terminal, free up RAM or
temporary space if needed and restart the phone session.
These are practice files. Only k28 represents farming size.

## Test a browser worker

Use unmetered Wi-Fi and plug in the phone. Keep its screen on and the tab
visible. Stop if the phone gets hot. No app or wallet is required.

1. On the phone, tap **Start lending**. Leave full-size plots off for a small test.
2. On the computer, open the link labeled **On this computer**. Compare
   the pool and request IDs with the phone. Select **Approve** only if both match.
3. Choose **Run k18 check**. The browser makes three members. The computer
   assembles the group, compares it byte for byte with a known result and
   checks proofs. Look for **k18 plot verified**. The computer removes
   the test file.

To try a farming-size member, select **Allow full-size k28 plots** before
starting the worker. Run the small check in that session, then choose
**Try k28**. Allow over 1 GB of traffic and up to 3.5 GiB of WebAssembly
memory, plus the browser itself. The computer needs 6.5 GiB of available
RAM and 1.5 GiB of temporary space for this check. The transfer can take
tens of minutes to start while the browser generates the member. The test
pool allows an hour for generation and delivery, then checks the file and
discards it. If the phone closes the tab, try a smaller check or use the
native plotter on a computer.

**Plot data uploaded** counts data accepted from the browser since you
started lending, including partial members. Retries, network overhead and
the computer's transfer to the pool can add to actual usage.

## Lend CPU time from Android

To use [xchplot2 Worker](../contrib/android/README.md), start a phone
session on the Linux or Windows computer.

1. If you need the app, open **Need the app?** on the phone page. For
   64-bit Arm phones with Android 11 or later, **Download xchplot2 Worker**
   points to the computer's matching GitHub release. If your build has no
   published APK, [build the worker](../contrib/android/README.md#build-the-apk)
   or use the browser. Check the release checksum before installing.
2. After installing, return to the phone page and tap **Open the Android
   app**. Check the broker address, then tap **Pair phone**. Match the pool
   and request IDs before selecting **Approve** on the computer.
3. Leave **512 MiB** selected, plug in and tap **Start lending**. Select
   **Run k18 check** on the computer. Keep the app open until the computer
   shows **k18 plot verified**. Each app session lasts up to 15 minutes.

**Phone ready** means the worker is waiting for work. A test pool only
starts plotting when you choose a check. The computer shows the current
step, elapsed time and members received. A fast check can finish before
you see the first update. The result stays visible after you stop lending.

If you built your own APK, `xchplot2 phone --apk FILE` offers that file
from the computer instead. Compare the SHA-256 on the computer's control
page before installing. Only install a test build you trust.

The test pool checks one worker at a time. Stop lending on the first device
and wait for it to disconnect before changing workers.

## Help a running fill

Use a trusted device. A worker produces members for your real job.
The plotting computer assembles and saves the groups. The current format
is for [testnet11](../README.md), so keep your mainnet plots.

1. If you're running a test pool, stop lending and choose **End session**.
   In the Android app, also tap **Forget this pool**.
2. In the `fill` dashboard, select the pool in **3 Workers** and press
   **Enter** for the current broker address. The port can change between fills.
3. In a separate terminal on the plotting computer, substitute the
   broker's private IPv4 address and port in this example.

   ```bash
   xchplot2 phone --broker 192.168.1.20:18444
   ```

4. Scan the new QR code. Choose how to lend.

   - **Browser** — Select **Allow full-size k28 plots** and tap **Start lending**.
     Keep this tab visible. Your computer handles the pool connection.
     The browser receives a plot ID, size and strength. Keys stay on the computer.
   - **Android app** — [Install the worker](#lend-cpu-time-from-android)
     if needed. Tap **Open the Android app**, then **Pair phone**. This
     also works with a phone page hosted on Apple Silicon.

5. On the broker computer, press **a** in the dashboard. Select the
   matching request, check the pool ID and press **Enter**. Compare the
   request ID, then press **y** to approve. If the pool asks for a code,
   find it on the computer's phone dashboard for a browser worker or in
   the Android app for an app worker. Both require approval even on an open pool.
6. In the Android app, choose **Auto k28** and tap **Start lending**.
   In a browser, look for **Ready for work**. The scheduler assigns work
   when it can help. Watch **Members sent to pool** on the phone or
   **3 Workers** in `fill`.

For a separate broker, [approve on the machine that created the pool](compute.md#set-enrollment-policy).
The broker must allow pairing. Neither phone method accepts invitation files.

**Waiting for the computer** means the browser is connected. Check the
message on the phone. The computer needs CPU time and free RAM to receive
and pack the member. Leave the tab visible and the worker will check
again automatically. If the broker disappears, check whether `fill`
finished. A new job can start its broker on a different port.

## End the session

Tap **Stop lending**. Leaving the browser tab stops its worker and cancels
its test. A running `fill` can reassign unfinished work. If a browser
disappears, use **Disconnect browser** on the computer or wait 30 seconds
for the connection to expire. A new tab needs fresh approval.

Select **End session** on the computer or press **Ctrl+C** in its terminal.
The temporary link and test pool close. An existing pool selected with
`--broker` keeps running.

## If the page won't open

- If `xchplot2 --help` doesn't list `phone`, check that you're running
  the executable you built. You can start it by its full path.
- Check Wi-Fi, guest network isolation and VPN settings. If the wrong
  address appears, specify the computer's LAN address with
  `xchplot2 phone --address 192.168.1.20`.
- Allow the phone to reach the printed TCP port on the private LAN or VPN.
  The page uses 18447 if available. To choose a port, add `--port PORT`.
  Keep the computer's control page on loopback.
- If Android pairing fails, check the broker address. `--address` selects
  the phone page. `--broker` selects the pool. For the app, use the
  broker's reachable LAN or private VPN address. On the phone, `127.0.0.1` requires
  [port forwarding](../contrib/android/README.md#build-the-apk).
  A browser uses the computer's connection to the broker.
- If the current address, port or pool ID differs from a saved Android
  pool, tap **Forget this pool** and open the new link.
- For app installation, worker ports, memory limits or an interrupted
  check, see [Android troubleshooting](../contrib/android/README.md#if-something-stops).
