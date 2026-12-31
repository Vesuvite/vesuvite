#!/usr/bin/env python3
"""Make the records form of the replacement shaders for a build of the program (apps/vesuvite/build.rs).

ship.py <shaders/replace> <work folder> <output folder> [--define NAME=VALUE]... [--positions STEM]... [--skip STEM]... [--jobs N]

Converts the shaders (convert.py), gives them their push plan and compiles them (records.py), and puts into the output folder
`<hash>.<stage>.spv` and beside it `<hash>.<stage>.plan`, which crates/vesuvite-gpu/src/shader_replace/records.rs reads. The shaders
named by --positions are made a second time with VSV_RT_POSITION_FETCH=1, for the folder rt-position-fetch there. The root
signatures come from `signatures.json` beside the shaders (signatures.py). A module is written before its plan, and a plan names
its module's digest, so a build that was cut off leaves no pair that does not belong together.

The work folder keeps drafts, so only what changed is compiled again. The exit code is 1 if one shader does not come through."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import convert
from records import Run

POSITIONS = "rt-position-fetch"
FORM = "by-address"


def fnv1(data: bytes) -> int:
    """FNV-1, 64 bits: `shader_replace::fnv1`."""
    h = 0xCBF29CE484222325
    for byte in data:
        h = (h * 0x100000001B3 & 0xFFFFFFFFFFFFFFFF) ^ byte
    return h


def plan_text(plan: dict, module: bytes) -> str:
    """One line for each fact, as the loader reads them."""
    rows = [
        "# Made by scripts/replacement_interface/ship.py",
        f"module {fnv1(module):016x}",
        f"side {plan['side']}",
        f"persistent {'none' if plan['persistent'] is None else plan['persistent']}",
        f"left-in-memory {plan['left_in_memory']}",
        f"far-root-reads {plan['far_root_reads']}",
        *(f"root {r['slot']} {r['kind']} {r['words']} {r['at']}" for r in plan["roots"]),
        *(f"word {w['slot']} {w['entry']} {w['kind']} {w.get('end', 0)} {w['at']}" for w in plan["words"]),
    ]
    return "\n".join(rows) + "\n"


def put(path: Path, data: bytes) -> None:
    if path.exists() and path.read_bytes() == data:
        return
    part = path.with_name(path.name + ".part")
    part.write_bytes(data)
    part.replace(path)


def ship(run: Run, work: Path, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    good = set(run.good())
    for old in [*out.glob("*.spv"), *out.glob("*.plan"), *out.glob("*.part")]:
        if old.suffix == ".part" or old.stem not in good:
            old.unlink()
    for stem in sorted(good):
        module = (work / FORM / f"{stem}.spv").read_bytes()
        put(out / f"{stem}.spv", module)
        put(out / f"{stem}.plan", plan_text(run.plan(stem), module).encode())


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("source", type=Path)
    ap.add_argument("work", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--define", action="append", default=[])
    ap.add_argument("--positions", action="append", default=[])
    ap.add_argument("--skip", action="append", default=[])
    ap.add_argument("--jobs", type=int, default=4)
    a = ap.parse_args()
    signatures = json.loads((a.source / "signatures.json").read_text())
    stems = [p.stem for p in sorted(a.source.glob("*.hlsl")) if p.stem not in a.skip]
    converted = a.work / "converted"
    _, wrong = convert.run(a.source, converted, [s.split(".")[0] for s in stems], a.jobs)
    for stem, errors in wrong.items():
        print(f"NOT CONVERTED {stem}: {errors[:4]}", file=sys.stderr)
    failed = bool(wrong)
    builds = [(a.work / "standard", a.out, a.define, stems)]
    if a.positions:
        builds.append((a.work / POSITIONS, a.out / POSITIONS, [*a.define, "VSV_RT_POSITION_FETCH=1"], a.positions))
    for work, out, defines, names in builds:
        run = Run(converted, signatures, work, defines, [s.split(".")[0] for s in names], a.jobs, forms=[FORM])
        run.run()
        run.report()
        ship(run, work, out)
        failed |= bool(run.errors)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
