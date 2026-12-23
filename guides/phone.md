# Connect a phone

To try the plotter on the phone alone, [open the browser demo](https://jsewill.github.io/xchplot2/#try).

To check the phone's work on your computer or pair an Android worker, use
the [current desktop source build](../INSTALL.md#build-from-source). The
0.17.0 download doesn't include `phone`. Keep both devices on a trusted
private network.

```bash
xchplot2 phone
```

**Scan the QR code** with your phone's camera. You can also open the link
printed in the terminal. Keep it private. The page uses local HTTP.

## Try it on iPhone or Android

Tap **Make a practice plot** and keep the tab open. The phone makes a
small file in memory. The computer checks every byte against its own
plot, verifies full proofs and discards the test file. Look for **Every
byte matches**. You don't need an app, a Chia installation or farm keys.

[![Practice result in a phone browser.](../site/screens/phone.png)](../site/screens/phone.png)

The default k18 test is the smallest. Tap **Quick check** for k20 or
k22. These are practice files. Only k28 represents farming size.

## Lend CPU time from Android

With the [experimental Android app](../contrib/android/README.md) installed,
tap **Open the Android app**, then **Pair phone**. On the computer, open
the local page printed in the terminal. Approve only the matching pool and
request. Plug in, leave **512 MiB** selected and tap **Start lending**.
Select **Run k18 check** on the computer.

The default test pool is temporary. To pair with a running fill instead,
start `xchplot2 phone --broker 192.168.1.20:18444` using your pool's
address. Approve the phone in that pool. The phone browser alone can't
accept pool work.

## End the session

Stop lending in the Android app, then press **Ctrl+C** on the computer.
This closes the phone page and removes the temporary pool. An existing
pool selected with `--broker` keeps running.

## If the page won't open

- Check Wi-Fi, guest network isolation and VPN settings. If the wrong
  address appears, specify the computer's LAN address with
  `xchplot2 phone --address 192.168.1.20`.
- Allow the phone to reach the printed TCP port on the private LAN.
  The page uses 18447 if available. To choose a port, add `--port PORT`.
  Keep the computer's control page on loopback.
- For app installation, worker ports, memory limits or an interrupted
  check, see [Android troubleshooting](../contrib/android/README.md#if-something-stops).
