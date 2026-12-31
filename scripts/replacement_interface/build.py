#!/usr/bin/env python3
"""Compile replacement shaders to SPIR-V with the flags of apps/vesuvite/build.rs, at most four at a time.

build.py <source folder> <output folder> [--include FOLDER]... [--define NAME=VALUE]... [--only HASH]...

A file is compiled again only when its key (compiler, flags, source, headers) changed. The exit code is 1 if a file fails.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

DXC = os.environ.get("DXC", "/usr/bin/dxc")
PROFILES = {"compute": "cs_6_6", "pixel": "ps_6_6", "vertex": "vs_6_6", "mesh": "ms_6_6"}
FLAGS = (
    "-nologo -E main -HV 2021 -O3 -Qstrip_debug -spirv -fspv-target-env=vulkan1.3 -fvk-use-dx-layout "
    "-fvk-bind-resource-heap 0 0 -fvk-bind-sampler-heap 4 0 -fvk-b-shift 100 0 -fvk-s-shift 200 0 "
    "-fvk-t-shift 0 1 -fvk-u-shift 300 1"
).split()
UNKNOWN_FORMAT = "-fspv-use-unknown-image-format"
ATOMIC_NEEDS_FORMAT = "OpImageTexelPointer-04658"
CRASHING = ("Tex.GetDimensions(Level, ret.x, Param);", "Tex.GetDimensions(Level, ret, Param);")
TIMEOUT_S = 900
MAX_JOBS = 4


def flags_of(source: Path, defines: list[str], includes: list[Path]) -> list[str]:
    stage = source.name.split(".")[1]
    flags = ["-T", PROFILES[stage], *FLAGS]
    if stage == "pixel":
        flags.append("-fvk-use-dx-position-w")
    elif stage == "vertex":
        flags += ["-fvk-support-nonzero-base-vertex", "-fvk-support-nonzero-base-instance"]
    flags += [f"-D{d}" for d in defines]
    for folder in includes:
        flags += ["-I", str(folder)]
    return flags


def headers_of(text: str, folders: list[Path], seen: dict[str, str]) -> dict[str, str]:
    """Name and text of every header `text` includes, directly or through another."""
    for name in re.findall(r'^\s*#\s*include\s+"([^"]+)"', text, re.M):
        found = next((d / name for d in folders if (d / name).exists()), None)
        if found is not None and str(found) not in seen:
            seen[str(found)] = found.read_text()
            headers_of(seen[str(found)], [*folders, found.parent], seen)
    return seen


def compile_one(source: Path, out: Path, defines: list[str], includes: list[Path]) -> tuple[Path, str]:
    """The source and an error text, empty when it compiled."""
    text = source.read_text().replace(*CRASHING)
    flags = flags_of(source, defines, includes)
    headers = headers_of(text, includes, {}).values()
    key = hashlib.sha256("\0".join([DXC, *flags, text, *headers]).encode()).hexdigest()
    target = out / (source.stem + ".spv")
    stamp = target.with_suffix(".key")
    if target.exists() and stamp.exists() and stamp.read_text() == key:
        return source, ""
    fixed = out / (source.stem + ".fixed.hlsl")
    fixed.write_text(text)
    part = target.with_suffix(".part")
    try:
        for extra in ([UNKNOWN_FORMAT], []):
            run = subprocess.run(
                [DXC, *flags, *extra, str(fixed), "-Fo", str(part)], capture_output=True, text=True, timeout=TIMEOUT_S
            )
            if run.returncode == 0 or ATOMIC_NEEDS_FORMAT not in run.stderr:
                break
    except subprocess.TimeoutExpired:
        return source, f"dxc ran longer than {TIMEOUT_S} s"
    finally:
        fixed.unlink()
    if run.returncode != 0:
        target.unlink(missing_ok=True)
        stamp.unlink(missing_ok=True)
        return source, run.stderr.strip() or f"dxc ended with {run.returncode}"
    part.rename(target)
    stamp.write_text(key)
    return source, ""


def build(source_dir: Path, out: Path, defines: list[str], includes: list[Path], only: list[str], jobs: int) -> dict[str, str]:
    """Error text per shader name (empty: compiled)."""
    out.mkdir(parents=True, exist_ok=True)
    folders = [source_dir, *includes]
    sources = [s for s in sorted(source_dir.glob("*.hlsl")) if not only or s.name.split(".")[0] in only]
    if not sources:
        raise SystemExit(f"no shader found in {source_dir}")
    sources.sort(key=lambda s: -s.stat().st_size)
    with ThreadPoolExecutor(min(jobs, MAX_JOBS)) as pool:
        found = pool.map(lambda s: compile_one(s, out, defines, folders), sources)
        result = {}
        for source, error in found:
            result[source.stem] = error
            if error:
                print(f"FAILED {source}:\n{error[:2000]}", file=sys.stderr, flush=True)
    return result


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("source", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--include", type=Path, action="append", default=[])
    ap.add_argument("--define", action="append", default=[])
    ap.add_argument("--only", action="append", default=[])
    ap.add_argument("--jobs", type=int, default=MAX_JOBS)
    a = ap.parse_args()
    result = build(a.source, a.out, a.define, a.include, a.only, a.jobs)
    failed = sum(bool(e) for e in result.values())
    print(f"compiled {len(result) - failed} / {len(result)}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
