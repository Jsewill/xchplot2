#!/usr/bin/env python3
"""Relocate the arm64 xchplot2 CLI and its AdaptiveCpp Metal runtime for the test kit."""

import argparse
from ctypes.macholib.dyld import dyld_find
from functools import cache
import os
from pathlib import Path
import re
import shutil
import stat
import subprocess
import sys
import tempfile


BACKENDS = (Path("lib/hipSYCL/librt-backend-metal.dylib"), Path("lib/hipSYCL/librt-backend-omp.dylib"))
BITCODE = Path("lib/hipSYCL/bitcode/libkernel-sscp-metal-full.bc")
LOAD = {"LC_LOAD_DYLIB", "LC_LOAD_WEAK_DYLIB", "LC_REEXPORT_DYLIB",
        "LC_LOAD_UPWARD_DYLIB", "LC_LAZY_LOAD_DYLIB"}


def load_commands(image):
    output = subprocess.check_output(["otool", "-arch", "arm64", "-l", image], text=True)
    commands = []
    for block in re.split(r"(?m)^Load command \d+\s*$", output)[1:]:
        kind = re.search(r"(?m)^\s*cmd (LC_\w+)$", block)
        if kind and kind[1] in LOAD | {"LC_RPATH", "LC_ID_DYLIB"}:
            value = re.search(r"(?m)^\s*(?:name|path) (.+) \(offset \d+\)$", block)
            if not value:
                raise ValueError(f"cannot read {kind[1]} in {image}")
            commands.append((kind[1], value[1]))
    return commands


def system_path(path):
    return os.path.normpath(path).startswith(("/usr/lib/", "/System/Library/"))


@cache
def in_system_cache(path):
    if sys.platform == "darwin" and system_path(path):
        try:
            return dyld_find(str(path), env={}) == str(path)
        except ValueError:
            pass
    return False


def locations(name, loader, executable, rpaths):
    token, _, suffix = name.partition("/")
    if token == "@rpath":
        return [root / suffix for root in rpaths]
    if token == "@loader_path":
        return [loader.parent / suffix]
    if token == "@executable_path":
        return [executable.parent / suffix]
    if Path(name).is_absolute():
        return [Path(name)]
    raise ValueError(f"unsupported relative Mach-O load path {name!r} in {loader}")


def resolve(name, loader, executable, rpaths):
    if system_path(name):
        return Path(name)
    tried = locations(name, loader, executable, rpaths)
    for path in tried:
        path = Path(os.path.normpath(path))
        if path.is_file() or in_system_cache(path):
            return path.resolve()
    raise FileNotFoundError(f"{loader} loads {name!r}; searched " + ", ".join(map(str, tried)))


def copy_licenses(libraries, stage):
    kegs = set()
    for library in libraries:
        for directory in library.parents:
            if (directory / "INSTALL_RECEIPT.json").is_file() or directory.parent.parent.name == "Cellar":
                kegs.add(directory)
                break
    for keg in sorted(kegs):
        # Homebrew keeps formula licenses in the keg root or the package's own documentation.
        found = False
        for path in keg.rglob("*"):
            relative = path.relative_to(keg)
            named = re.match(r"^(?:licen[cs]es?|copying|copyright|notice)(?:$|[._-])", path.name, re.I)
            in_licenses = any(part.lower() in ("licenses", "licences") for part in relative.parts[:-1])
            if (named or in_licenses) and path.is_file() and path.resolve().is_relative_to(keg):
                with path.open("rb") as source:
                    sample = source.read(1024)
                if not sample or sample.startswith(b"#!") or (b"\0" in sample and
                                                              not sample.startswith((b"\xff\xfe", b"\xfe\xff"))):
                    continue
                target = stage / "licenses" / keg.parent.name / keg.name / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(path, target)
                found = True
        if not found:
            print(f"No installed license text found in {keg}", file=sys.stderr)


def package(executable, prefix, destination):
    executable = executable.resolve(strict=True)
    prefix = prefix.resolve(strict=True)
    backends = {(prefix / name).resolve(strict=True): name for name in BACKENDS}
    bitcode = (prefix / BITCODE).resolve(strict=True)
    if destination.is_symlink() or (destination.exists() and
                                    (not destination.is_dir() or any(destination.iterdir()))):
        raise ValueError(f"destination must be new or empty: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination = destination.resolve()

    images = {}
    targets = {executable: Path("bin/xchplot2"), **backends}
    owners = {}
    search_paths = {}

    def collect(source, inherited):
        target = targets.setdefault(source, source.relative_to(prefix) if source.is_relative_to(prefix)
                                    else Path("lib", source.name))
        if source in images:
            return target
        if owners.setdefault(target, source) != source:
            raise ValueError(f"{owners[target]} and {source} both require {target}")
        commands = load_commands(source)
        local_paths = []
        edits = images[source] = []
        for kind, name in dict.fromkeys(commands):
            if kind == "LC_RPATH":
                local_paths.extend(locations(name, source, executable, inherited))
                edits.extend(["-delete_rpath", name])
            elif kind == "LC_ID_DYLIB":
                edits.extend(["-id", f"@loader_path/{target.name}"])
        rpaths = search_paths[source] = tuple(dict.fromkeys(local_paths + list(inherited)))
        for name in dict.fromkeys(name for kind, name in commands if kind in LOAD):
            dependency = resolve(name, source, executable, rpaths)
            if system_path(dependency):
                replacement = str(dependency)
            else:
                relative = os.path.relpath(collect(dependency, rpaths), target.parent)
                replacement = f"@loader_path/{relative}"
            if name != replacement:
                edits.extend(["-change", name, replacement])
        return target

    collect(executable, ())
    # AdaptiveCpp uses dlopen for Metal and requires its host backend during initialization.
    common = (prefix / "lib/libacpp-common.dylib").resolve()
    for backend in backends:
        collect(backend, search_paths.get(common, search_paths[executable]))

    with tempfile.TemporaryDirectory(prefix=".metal-kit-", dir=destination.parent) as work:
        stage = Path(work) / "metal"
        for source, edits in images.items():
            output = stage / targets[source]
            output.parent.mkdir(parents=True, exist_ok=True)
            archs = subprocess.check_output(["lipo", "-archs", source], text=True).split()
            if archs == ["arm64"]:
                shutil.copyfile(source, output)
            else:
                subprocess.run(["lipo", source, "-thin", "arm64", "-output", output], check=True)
            output.chmod(stat.S_IMODE(source.stat().st_mode) & 0o755 | stat.S_IWUSR)
            if edits:
                subprocess.run(["install_name_tool", *edits, output], check=True)
            subprocess.run(["codesign", "--force", "--sign", "-", "--timestamp=none", output], check=True)

        (stage / BITCODE).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(bitcode, stage / BITCODE)
        copy_licenses(images, stage)
        for relative in owners:
            image = stage / relative
            for kind, name in load_commands(image):
                if kind in LOAD and not system_path(name):
                    if not name.startswith("@loader_path/"):
                        raise ValueError(f"unrelocated dependency {name} in {relative}")
                    path = (image.parent / name.removeprefix("@loader_path/")).resolve()
                    if not path.is_relative_to(stage) or path.relative_to(stage) not in owners or not path.is_file():
                        raise ValueError(f"missing packaged dependency {name} in {relative}")
                elif kind == "LC_RPATH" or (kind == "LC_ID_DYLIB" and name != f"@loader_path/{image.name}"):
                    raise ValueError(f"unrelocated {kind} {name} in {relative}")
            subprocess.run(["codesign", "--verify", "--strict", image], check=True)
        stage.rename(destination)
    print(f"Packaged {len(images)} arm64 Mach-O files and Metal kernel bitcode in {destination}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("executable", type=Path)
    parser.add_argument("adaptivecpp_prefix", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    package(args.executable, args.adaptivecpp_prefix, args.destination)
