# Build the xchplot2 app

To use a packaged build, [open the launcher](../INSTALL.md#open-the-app).
The GUI is optional. Building the CLI with Cargo or CMake does not build
Tauri, require Node.js or change the plotter dependencies.

## Desktop

Start with a **fresh, separate install** of [SYCL or native CUDA](../INSTALL.md#cmake)
from this checkout. Set `package` to the directory containing its `bin`
folder. The app checks the plotter beside it. Use one backend per folder.
Keep its runtime libraries and support files in place.

Use Node.js 24, npm, the [project Rust toolchain](../ci/release/rust-toolchain)
and the [Tauri prerequisites](https://v2.tauri.app/start/prerequisites/)
for your platform. On Ubuntu 24.04 the GUI build uses
`libwebkit2gtk-4.1-dev`, `libdbus-1-dev`, `librsvg2-dev` and `libssl-dev`
in addition to the normal compiler tools.

From the repository root on Linux, with the default Cargo target directory:

```bash
package=/path/to/the/installed/tree
cd gui
npm ci --ignore-scripts
npm run check
npm run build
cargo build --manifest-path src-tauri/Cargo.toml --locked --release --bin xchplot2-gui --features custom-protocol
cargo build --manifest-path src-tauri/Cargo.toml --locked --release --bin xchplot2-controller --no-default-features --features web
cp src-tauri/target/release/xchplot2-{gui,controller} "$package/bin/"
install -Dm644 src-tauri/icons/icon.png "$package/share/icons/hicolor/512x512/apps/xchplot2.png"
"$package/bin/xchplot2-gui"
```

On Windows, run the npm and Cargo commands in `gui` and copy the two
`.exe` files from `src-tauri\target\release` to the installed `bin`
folder. For a Finder app, the [macOS packaging steps](../guides/development/releases.md)
bundle the matching Apple Silicon executable and Metal runtime inside
`xchplot2.app`.

Build the two programs separately so the controller works on a server
without desktop libraries. The launcher uses `custom-protocol` to load the
compiled site in the local window. The controller uses `web` to include
the optional browser client.

For just the controller without browser access, run this from `gui`.

```bash
cargo build --manifest-path src-tauri/Cargo.toml --release --locked --no-default-features --bin xchplot2-controller
```

Place it beside the corresponding CLI and follow the
[controller reference](../REFERENCE.md#farm-access-from-a-headless-host).
No graphical session is required. Add `--features web` after building
the interface if you want to accept browser connections.

## Phone clients

Use the [Android release](../INSTALL.md#android) to [pair with a farm](../guides/app.md#connect-a-second-machine).
The [Android worker](../contrib/android/README.md) is a separate app with
its own invitation for lending compute.

### Install the Android tester

Use a 64-bit Arm device running Android 7.0 or later with
[WebView 105 or newer](../INSTALL.md#android). A manual run of
the [Mobile app workflow](../.github/workflows/mobile.yml) produces the
`xchplot2-android-arm64-test` artifact. Download it from a run you trust,
extract it, and check the APK in the extracted folder.

```bash
sha256sum --check *.apk.sha256
```

After the check passes, transfer the APK to your test phone and open it.
If Android asks, allow installation from that source and turn the permission
off afterwards. Open **xchplot2** and choose **Connect to a farm**.
Camera access is optional. You can paste the owner's invitation instead.

**Each manual run uses a different test key.** Android requires the same
signer to update an installed app. Switching signers requires removing the
previous copy, which clears its local settings and pairings. Use a test
device or build with your own test key to keep installing updates.

### Build an Android tester

On Linux, use the Node and Rust setup above, JDK 21, zip, unzip and
the Android SDK and NDK versions in the [mobile build](../.github/workflows/mobile.yml).
Set `JAVA_HOME` and `ANDROID_HOME`. From `gui`, initialize the generated
project and build the release APK.

```bash
export NDK_HOME="$ANDROID_HOME/ndk/29.0.14206865"
export ANDROID_NDK_HOME="$NDK_HOME" ANDROID_NDK_ROOT="$NDK_HOME" ANDROID_NDK="$NDK_HOME"
npm ci --ignore-scripts
rustup target add aarch64-linux-android
cargo install --locked --features cli cargo-about --version 0.9.2
cargo fetch --locked --manifest-path src-tauri/Cargo.toml
npm run android:init
npm run tauri -- android build --ci --apk --target aarch64 -- --locked
bash mobile/package-android.sh --check
```

The APK is unsigned at this point. Use a private test keystore with one
signing key. Keep it outside the checkout and reuse it for updates.
The signer prompts for its password. For unattended builds, pass
`--password-file` with the path to a private file.

```bash
bash mobile/package-android.sh --keystore /path/to/test.p12
```

The script adds the dependency notices, aligns the APK and verifies the
signature. Find the test APK and SHA-256 file under `build/android-gui/artifacts/`
in the repository root. Use `--output DIR` to choose a different folder.
Share only the APK and its checksum.

For an x86-64 emulator, install the `x86_64-linux-android` Rust target and
build with `--target x86_64 --debug` in place of `--target aarch64`.
Use the debug APK under `src-tauri/gen/android/app/build/outputs/apk/universal/debug/`.

### Sign an Android release

Build and check the unsigned APK as above. Use the project's private release
keystore for updates. Keep the key and password file outside the checkout.

```bash
bash mobile/package-android.sh --release --keystore /path/to/release.p12 \
  --password-file /path/to/password
```

The command rejects common test and debug certificates and produces
`xchplot2-<version>-android-arm64.apk` and its checksum. Compare the printed
certificate SHA-256 digest to the expected release signer before distribution.

### Build for iOS

On a Mac with Xcode, XcodeGen and CocoaPods, start in `gui` with the Node
and Rust setup above.

```bash
npm ci --ignore-scripts
rustup target add aarch64-apple-ios
npm run ios:init
npm run tauri -- ios build --ci --debug --target aarch64 --no-sign --archive-only -- --locked
```

The unsigned archive checks the build. Installing on an iPhone requires
signing in Xcode. You can also test [browser access](../guides/app.md#connect-a-second-machine)
with a trusted certificate.

## Change and test the interface

The native shell and optional browser share `src`. The decision to allow
an action belongs in the [controller](src-tauri/src/controller/mod.rs) and the
engine. Keep command options in [the catalog](catalog.json) aligned with
the CLI. Controller requests use typed operations and argument lists.
Never accept shell text from the interface.

From `gui`, run the interface checks and the controller tests:

```bash
npm run check
npm run build
cargo test --manifest-path src-tauri/Cargo.toml --locked --no-default-features --lib
```

Use the [packaged interface tests](../guides/development/releases.md#check-the-packaged-interface)
for native keyboard navigation, fill and replot, access control and the paid
order simulator. Keep tests in disposable locations with no farm, wallet
or real compute pool attached. The [design and acceptance plan](../guides/development/gui.md)
covers the permissions, performance goals and manual device checks.
