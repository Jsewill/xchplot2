# Connect a phone

To try the plotter on the phone alone, [open the browser demo](https://jsewill.github.io/xchplot2/#try).

To check the phone's work on your computer or pair an Android worker, use
the [current desktop source build](../INSTALL.md#build-from-source).
The 0.17.0 download doesn't include `phone`. If you installed native CUDA
with Cargo or CMake, use `xchplot2-cuda` in place of `xchplot2` throughout
this guide.

Connect both devices to the same trusted private network. In a terminal
on the computer, run the following command and leave it running.

```bash
xchplot2 phone
```

On Linux with a [source-built container](../INSTALL.md#container), use
`podman run --rm -it --network host xchplot2:cpu phone` so the QR code
points to the computer's LAN address.

The terminal prints two links. Keep the phone link private. The pages
use local HTTP.

- **Open on your phone** — Scan the QR code with your phone's camera or open this link on the phone.
- **On this computer** — Open this link in the computer's browser to see the QR code, follow the check or approve a worker for the temporary pool.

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

## Lend CPU time from Android

The temporary test pool requires **Linux or Windows**. On Apple Silicon,
you can still run browser practice or [pair Android with an existing pool](#help-a-running-fill)
using `--broker IP:PORT`.

Use unmetered Wi-Fi, plug in the phone and keep the app in the foreground.
Each session lasts up to 15 minutes.

With the [experimental Android app](../contrib/android/README.md) installed,
tap **Open the Android app**, then **Pair phone**. Match the pool and
request IDs on both screens before selecting **Approve** on the computer.
Leave **512 MiB** selected and tap **Start lending**.
Select **Run k18 check** on the computer and wait for **k18 plot verified**.
The temporary pool checks one phone at a time. To switch phones, stop
lending on the first phone and wait for it to disconnect before pairing
the next one.

## Help a running fill

1. If you used the temporary pool, tap **Stop lending**, then **Forget
   this pool** on the phone. Choose **End session** on the computer.
2. In the fill dashboard, select the pool in **3 Workers** and press
   **Enter** to see the current broker port. It can change between fills.
3. On the same computer or another on the LAN, run
   `xchplot2 phone --broker 192.168.1.20:18444` in a separate terminal.
   Use your broker's private IPv4 address and the port from the dashboard.
4. Scan the new QR code, open the Android app and tap **Pair phone**.
   Android requires approval even on an open pool. In the fill dashboard,
   press **a** and select the Android request. Check the pool ID, then
   press **Enter**. If the request IDs match, press **y** to approve.
   If prompted for a code, enter the phone's code and press **Enter**.
5. To generate full-size members, choose **Auto k28**. Check the memory
   and CPU allowance. Use unmetered Wi-Fi, plug in and tap **Start lending**.
   Leave the app open. Tap **Start lending** again for another 15-minute session.

With `--broker`, Android pairing still works if the computer can't prepare
a browser practice plot. You can also enter the broker's address and port
directly in the app. To reconnect, compare the saved pool ID, address and
port with the current fill. If any changed, tap **Forget this pool** and
open the new link to pair again.

`--address` selects the phone page. `--broker` tells the Android app
where to connect. A page can work over Wi-Fi even when the broker
address is `127.0.0.1`, which points to the phone itself. Use that
address only with [port forwarding](../contrib/android/README.md#build-the-apk).
For direct Wi-Fi, restart the phone session with the broker’s LAN
address and port, then scan the new code.

For a separate broker, [approve on the machine that created the pool](compute.md#set-enrollment-policy).
The broker must allow pairing. Android can't use invitation files.

The default **512 MiB** setting is for small checks and encoding. The
browser can make practice plots. Lending to a pool requires the Android app.

## End the session

If you're lending, tap **Stop lending** in the Android app. Select
**End session** on the computer's page or press **Ctrl+C** in its
terminal. The phone link expires and the temporary pool closes. An
existing pool selected with `--broker` keeps running.

## If the page won't open

- If `xchplot2 --help` doesn't list `phone`, check that you're running
  the executable you built. You can start it by its full path.
- Check Wi-Fi, guest network isolation and VPN settings. If the wrong
  address appears, specify the computer's LAN address with
  `xchplot2 phone --address 192.168.1.20`.
- Allow the phone to reach the printed TCP port on the private LAN.
  The page uses 18447 if available. To choose a port, add `--port PORT`.
  Keep the computer's control page on loopback.
- For app installation, worker ports, memory limits or an interrupted
  check, see [Android troubleshooting](../contrib/android/README.md#if-something-stops).
