#!/usr/bin/env python3
"""Stage the native app once per desktop target, independently of the plotting backend."""

import argparse
import json
import os
from pathlib import Path
import plistlib
import re
import shutil
import subprocess
import sys
import tempfile


ROOT = Path(__file__).resolve().parents[2]
GUI = ROOT / "gui"
NATIVE = GUI / "src-tauri"
GUI_FEATURES = "custom-protocol"
CONTROLLER_FEATURES = "web"


def build(output):
    # A failed restage must not let CPack mix old files with a new build.
    stamp = output / "build.json"
    stamp.unlink(missing_ok=True)
    config = json.loads((NATIVE / "tauri.conf.json").read_text(encoding="utf-8"))
    manifest = (NATIVE / "Cargo.toml").read_text(encoding="utf-8")
    version = re.search(r'^version = "([^"]+)"', manifest, re.M)[1]
    project = (ROOT / "CMakeLists.txt").read_text(encoding="utf-8")
    if version != config["version"] or f" VERSION {version} " not in project:
        raise ValueError("The GUI version must match the engine and Tauri app version")
    rustc = subprocess.check_output(["rustc", "-vV"], text=True)
    host = re.search(r"^host: (.*)$", rustc, re.M)[1]
    if os.environ.get("CARGO_BUILD_TARGET", host) != host:
        raise ValueError(f"Build the desktop natively for {host}. Unset CARGO_BUILD_TARGET.")
    npm = shutil.which("npm.cmd" if os.name == "nt" else "npm")
    if not npm:
        raise RuntimeError("Install Node.js with npm to build the desktop interface.")
    subprocess.run([npm, "ci", "--ignore-scripts", "--no-fund", "--no-audit"], cwd=GUI, check=True)
    subprocess.run([npm, "run", "check"], cwd=GUI, check=True)
    subprocess.run([npm, "run", "build"], cwd=GUI, check=True)
    # Both Windows ZIPs use this build. Like the CUDA plotter, it must run
    # without the MSVC runtime DLLs supplied only by the SYCL package.
    env = os.environ.copy()
    if os.name == "nt":
        env["RUSTFLAGS"] = (env.get("RUSTFLAGS", "") + " -C target-feature=+crt-static").strip()
    binary = output / "bin"
    binary.mkdir(parents=True, exist_ok=True)
    # A shared --bins build can link the headless controller to GTK and WebKit.
    # Keep its browser client, but only enable Tauri for the desktop launcher.
    for name, flags in (
        ("xchplot2-gui", ["--features", GUI_FEATURES]),
        ("xchplot2-controller", ["--no-default-features", "--features", CONTROLLER_FEATURES]),
    ):
        messages = subprocess.check_output(["cargo", "build", "--locked", "--release", "--bin", name,
                                            *flags, "--message-format=json-render-diagnostics"],
                                           cwd=NATIVE, env=env)
        # Use Cargo's reported path, including a custom CARGO_TARGET_DIR.
        source, = (Path(line["executable"]) for line in map(json.loads, messages.splitlines())
                   if line.get("executable") and line["target"]["name"] == name)
        shutil.copy2(source, binary)
        if name == "xchplot2-controller":
            subprocess.run([binary / source.name, "--help"], check=True, timeout=30)
    licenses = output / "licenses"
    licenses.mkdir(exist_ok=True)
    subprocess.run(["cargo", "about", "generate", "--locked", "--fail", "--features", f"{GUI_FEATURES} {CONTROLLER_FEATURES}",
                    "--manifest-path", NATIVE / "Cargo.toml", "--target", host,
                    "--output-file", licenses / "gui-rust.txt", ROOT / "ci/release/licenses.hbs"], cwd=ROOT, check=True)
    # Svelte and the Tauri API and plugins are bundled into the native window.
    shutil.copyfile(GUI / "node_modules/svelte/LICENSE.md", licenses / "svelte.txt")
    shutil.copyfile(GUI / "node_modules/esm-env/LICENSE", licenses / "esm-env.txt")
    shutil.copyfile(GUI / "node_modules/@tauri-apps/api/LICENSE-MIT", licenses / "tauri-js.txt")
    for plugin in ("plugin-barcode-scanner", "plugin-notification"):
        shutil.copyfile(GUI / "node_modules/@tauri-apps" / plugin / "LICENSE.spdx", licenses / f"{plugin}.spdx")
    for name in ("Barlow-OFL.txt", "FiraMono-OFL.txt"):
        shutil.copy2(ROOT / "site/assets" / name, licenses)
    stamp.write_text(json.dumps({"version": version, "host": host}), encoding="utf-8")
    return config


def apple_app(kit, desktop, config):
    """Keep one copy of the relocatable CLI and runtime, including when the .app moves."""
    app = kit / "xchplot2.app"
    contents = app / "Contents"
    resources = contents / "Resources"
    resources.mkdir(parents=True)
    binaries = contents / "MacOS"
    (kit / "bin").rename(binaries)
    frameworks = (kit / "lib").rename(contents / "Frameworks")
    # Code signing expects signed libraries in Frameworks. Keep the Metal
    # bitcode in Resources, reachable at AdaptiveCpp's original relative path.
    bitcode = frameworks / "hipSYCL/bitcode"
    bitcode.rename(resources / "bitcode")
    bitcode.symlink_to("../../Resources/bitcode", target_is_directory=True)
    # Preserve @loader_path/../lib and the command-line layout used by the Metal tester.
    (contents / "lib").symlink_to("Frameworks", target_is_directory=True)
    (kit / "bin").symlink_to("xchplot2.app/Contents/MacOS", target_is_directory=True)
    (kit / "lib").symlink_to("xchplot2.app/Contents/Frameworks", target_is_directory=True)
    shutil.copytree(desktop / "licenses", kit / "licenses", dirs_exist_ok=True)
    (kit / "licenses").rename(resources / "licenses")
    (kit / "licenses").symlink_to("xchplot2.app/Contents/Resources/licenses", target_is_directory=True)
    shutil.copy2(NATIVE / "icons/icon.icns", resources)
    with (contents / "Info.plist").open("wb") as stream:
        plistlib.dump({
            "CFBundleDevelopmentRegion": "en",
            "CFBundleExecutable": "xchplot2-gui",
            "CFBundleIconFile": "icon.icns",
            "CFBundleIdentifier": config["identifier"],
            "CFBundleInfoDictionaryVersion": "6.0",
            "CFBundleName": config["productName"],
            "CFBundlePackageType": "APPL",
            "CFBundleShortVersionString": config["version"],
            "CFBundleVersion": config["version"],
            "LSMinimumSystemVersion": "26.0",
            "NSHighResolutionCapable": True,
            "NSLocalNetworkUsageDescription": "Connect to the xchplot2 farms and workers you select.",
        }, stream)
    for source in (desktop / "bin").iterdir():
        target = shutil.copy2(source, binaries)
        subprocess.run(["codesign", "--force", "--sign", "-", "--timestamp=none", target], check=True)
    subprocess.run(["codesign", "--force", "--sign", "-", "--timestamp=none", app], check=True)
    subprocess.run(["codesign", "--verify", "--deep", "--strict", app], check=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--apple-kit", type=Path, help="Add a Finder application to a staged Apple Silicon package")
    args = cli.parse_args()
    if args.apple_kit:
        if sys.platform != "darwin":
            cli.error("Build the Apple Silicon kit on macOS.")
        with tempfile.TemporaryDirectory() as stage:
            apple_app(args.apple_kit, Path(stage), build(Path(stage)))
    else:
        build(ROOT / "build/desktop")
