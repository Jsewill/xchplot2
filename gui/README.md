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
cargo build --manifest-path src-tauri/Cargo.toml --locked --release --bins --features custom-protocol,web
cp src-tauri/target/release/xchplot2-{gui,controller} "$package/bin/"
install -Dm644 src-tauri/icons/icon.png "$package/share/icons/hicolor/512x512/apps/xchplot2.png"
"$package/bin/xchplot2-gui"
```

On Windows, run the npm and Cargo commands in `gui` and copy the two
`.exe` files from `src-tauri\target\release` to the installed `bin`
folder. For a Finder app, the [macOS packaging steps](../guides/development/releases.md)
bundle the matching Apple Silicon executable and Metal runtime inside
`xchplot2.app`.

The `custom-protocol` feature loads the compiled site in the local
window. `web` also embeds an optional browser client in the controller.
Omit `web` to exclude browser access. To build only the controller for
a headless machine, from `gui` run:

```bash
cargo build --manifest-path src-tauri/Cargo.toml --release --locked --no-default-features --bin xchplot2-controller
```

Place it beside the corresponding CLI and follow the
[controller reference](../REFERENCE.md#farm-access-from-a-headless-host).
No graphical session is required. Add `--features web` after building
the interface if you want to accept browser connections.

## Phone clients

These clients connect to an approved farm. [Contributing compute](../guides/phone.md)
uses a different enrollment. Follow the project’s [mobile build](../.github/workflows/mobile.yml)
for SDK, NDK, Xcode and Rust target versions. Start in `gui` with the same
Node and npm setup as above. Use the project init scripts to apply the
app icons and permissions to the generated native projects.

**Android** with the Android SDK and NDK configured:

```bash
rustup target add aarch64-linux-android
npm run android:init
npm run tauri -- android build --ci --target aarch64 --debug --apk -- --locked
```

Use the APK under `src-tauri/gen/android/app/build/outputs/apk/universal/debug/`
on a test device. For an x86-64 emulator use the `x86_64-linux-android`
Rust target and `--target x86_64`.

**iOS** on a Mac with Xcode, XcodeGen and CocoaPods:

```bash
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
