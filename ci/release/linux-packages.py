#!/usr/bin/env python3
"""Build DEB, RPM and Arch packages from a checksummed Linux release archive."""
import argparse
import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts/test"))
from release import check_executable, extract_archive, file_sha256


NFPM_VERSION = "2.49.2"
NFPM_SHA256 = {
    "x86_64": "494554fc9105c0bcea5c5e8e6cb9b4ac155ff5b22f27501c9e9e8d8803ca1c15",
    "arm64": "c8fbda66464c76d0dff238ac6edbca5d818c14b333a10611f7dd9a492b7cefde",
}
FORMATS = {"deb": ".deb", "rpm": ".rpm", "archlinux": ".pkg.tar.zst"}


def fetch_nfpm(work):
    arch = {"x86_64": "x86_64", "aarch64": "arm64"}[platform.machine()]
    name = f"nfpm_{NFPM_VERSION}_Linux_{arch}.tar.gz"
    url = f"https://github.com/goreleaser/nfpm/releases/download/v{NFPM_VERSION}/{name}"
    tool = work / name
    subprocess.run(["curl", "--proto", "=https", "-fsSL", "--retry", "5", url, "-o", tool], check=True)
    if file_sha256(tool) != NFPM_SHA256[arch]:
        raise ValueError(f"Checksum mismatch for {name}")
    with tarfile.open(tool) as source:
        source.extract("nfpm", path=work, filter="data")
    return work / "nfpm"


def dependencies(arch, backend):
    # Match the binary requirements in INSTALL.md. GPU drivers are host
    # choices. Do not install a toolkit or force a GPU onto a CPU-only farm.
    sycl = backend == "sycl"
    libc = ("2.43" if arch == "aarch64" else "2.39") if sycl else "2.35"
    stdcpp = "13.2" if sycl else "12"
    abi = "3.4.32" if sycl else "3.4.30"
    return {
        "deb": [f"libc6 (>= {libc})", f"libstdc++6 (>= {stdcpp})", "libgcc-s1", "libwebkit2gtk-4.1-0",
                *(["libnuma1", "libelf1", "libdrm2", "libdrm-amdgpu1"] if sycl else ["libssl3"])],
        "rpm": [f"glibc >= {libc}", f"libstdc++.so.6(GLIBCXX_{abi})(64bit)", "libgcc", "webkit2gtk4.1",
                *(["numactl-libs", "elfutils-libelf", "libdrm"] if sycl else ["libssl.so.3()(64bit)", "libcrypto.so.3()(64bit)"])],
        "archlinux": [f"glibc>={libc}", f"gcc-libs>={stdcpp}", "webkit2gtk-4.1",
                      *(["numactl", "libelf", "libdrm"] if sycl else ["libssl.so=3-64", "libcrypto.so=3-64"])],
    }


def configuration(tree, version, arch, backend):
    # As in cmake/Install.cmake, both backends can coexist. Keep each GUI,
    # controller, engine and $ORIGIN-relative runtime in their original tree.
    name = "xchplot2" if backend == "sycl" else "xchplot2-cuda"
    private = f"/usr/lib/{name}"
    entry = f"xchplot2-{backend}"
    icon = "share/icons/hicolor/512x512/apps"
    desktop = tree.parent / f"{entry}.desktop"
    template = (tree / "share/applications/xchplot2.desktop").read_text(encoding="utf-8")
    desktop.write_text(template.replace("Name=xchplot2\n", f"Name=xchplot2 ({backend.upper()})\n")
                       .replace("Exec=xchplot2-gui", f"Exec={private}/bin/xchplot2-gui")
                       .replace("Icon=xchplot2", f"Icon={entry}"), encoding="utf-8")
    maintainer = "xchplot2 maintainers <Jsewill@users.noreply.github.com>"
    return {
        "name": name, "arch": {"x86_64": "amd64", "aarch64": "arm64"}[arch],
        "platform": "linux", "version": version, "release": "1", "license": "MIT",
        "homepage": "https://jsewill.github.io/xchplot2/", "maintainer": maintainer,
        "description": f"Chia Testnet11 plotter and farm manager ({backend.upper()})\n"
                       "Includes the desktop app and command line. These plots are not valid on mainnet.",
        "section": "utils", "priority": "optional",
        "rpm": {"packager": maintainer}, "archlinux": {"packager": maintainer},
        "overrides": {fmt: {"depends": deps} for fmt, deps in dependencies(arch, backend).items()},
        "contents": [
            {"src": str(tree), "dst": private, "type": "tree"},
            {"src": f"../lib/{name}/bin/xchplot2", "dst": f"/usr/bin/{name}", "type": "symlink"},
            {"src": f"../lib/{name}/bin/xchplot2-gui", "dst": f"/usr/bin/{name}-gui", "type": "symlink"},
            {"src": str(desktop), "dst": f"/usr/share/applications/{desktop.name}"},
            {"src": str(tree / icon / "xchplot2.png"), "dst": f"/usr/{icon}/{entry}.png"},
            {"src": str(tree / "licenses/LICENSE"), "dst": f"/usr/share/doc/{name}/copyright", "packager": "deb"},
            {"src": str(tree / "licenses/LICENSE"), "dst": f"/usr/share/licenses/{name}/LICENSE", "packager": "rpm"},
            {"src": str(tree / "licenses/LICENSE"), "dst": f"/usr/share/licenses/{name}/LICENSE", "packager": "archlinux"},
        ],
    }


def verify(target, tree, fmt, name, backend):
    """Inspect the installed layout without root, a display or target hardware."""
    with tempfile.TemporaryDirectory(dir=tree.parent) as directory:
        if fmt == "deb":
            subprocess.run(["dpkg-deb", "--extract", target, directory], check=True)
        else:
            subprocess.run(["bsdtar", "-xf", target, "-C", directory], check=True)
        usr = Path(directory) / "usr"
        private = usr / "lib" / name
        subprocess.run(["diff", "-qr", "--no-dereference", tree, private], check=True)
        for suffix in ("", "-gui"):
            link = usr / "bin" / (name + suffix)
            if not link.samefile(private / "bin" / ("xchplot2" + suffix)) or not os.access(link, os.X_OK):
                raise ValueError(f"Incorrect launcher in {target.name}: {link.name}")
        entry = usr / "share/applications" / f"xchplot2-{backend}.desktop"
        subprocess.run(["desktop-file-validate", entry], check=True)
        fields = entry.read_text(encoding="utf-8").splitlines()
        icon = usr / "share/icons/hicolor/512x512/apps" / f"xchplot2-{backend}.png"
        if (f"Exec=/usr/lib/{name}/bin/xchplot2-gui" not in fields or
                f"Icon={icon.stem}" not in fields or not icon.is_file()):
            raise ValueError(f"Incorrect desktop entry in {target.name}")


def package(archive, output, nfpm):
    match = re.fullmatch(r"xchplot2-(\d+\.\d+\.\d+)-linux-(x86_64|aarch64)-(sycl|cuda)\.tar\.gz", archive.name)
    if not match:
        raise ValueError("Expected xchplot2-VERSION-linux-ARCH-BACKEND.tar.gz")
    version, arch, backend = match.groups()
    output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output) as directory:
        work = Path(directory)
        tree, _ = extract_archive(archive, work)
        if tree.name != archive.name.removesuffix(".tar.gz") or (tree / "lib/libacpp-rt.so").is_file() != (backend == "sycl"):
            raise ValueError("Archive directory or runtime does not match the release filename")
        for command in ("xchplot2", "xchplot2-gui", "xchplot2-controller"):
            check_executable(tree / "bin" / command, arch == "aarch64")
        config = work / "nfpm.json"
        settings = configuration(tree, version, arch, backend)
        config.write_text(json.dumps(settings), encoding="utf-8")
        nfpm = nfpm or fetch_nfpm(work)
        # nFPM records the extracted directory's timestamp in the Arch
        # .MTREE even when SOURCE_DATE_EPOCH is set.
        epoch = int((tree / "bin/xchplot2").stat().st_mtime)
        os.utime(tree, (epoch, epoch))
        env = {**os.environ, "SOURCE_DATE_EPOCH": str(epoch)}
        for fmt, extension in FORMATS.items():
            target = work / (tree.name + extension)
            subprocess.run([nfpm, "package", "--config", config, "--packager", fmt, "--target", target],
                           check=True, env=env)
            verify(target, tree, fmt, settings["name"], backend)
        for extension in FORMATS.values():
            target = work / (tree.name + extension)
            checksum = work / (target.name + ".sha256")
            checksum.write_text(f"{file_sha256(target)}  {target.name}\n", encoding="ascii")
            target.replace(output / target.name)
            checksum.replace(output / checksum.name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--output", type=Path, help="output directory (default: beside the archive)")
    parser.add_argument("--nfpm", type=Path, help="local nFPM executable for an offline build")
    args = parser.parse_args()
    for tool in ("dpkg-deb", "bsdtar", "desktop-file-validate", "diff"):
        if not shutil.which(tool):
            parser.error(f"Install {tool} before packaging (see guides/development/releases.md)")
    os.umask(0o022)
    package(args.archive, (args.output or args.archive.parent).resolve(), args.nfpm)
