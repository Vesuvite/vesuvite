#!/usr/bin/env python3
"""The first of three proofs that a replacement's records form does what its lists form does: equal text.

prove.py <shaders/replace> <work folder of ship.py> <output folder of ship.py> <own work folder> --step PROGRAM [--jobs N]

The converted text is compiled with today's binding and compared with the present shader (compare.py); the records form is the
same text with the other include. PROGRAM is `cargo build --example replacement_step -p vesuvite-gpu`: what the loader does with
every module. It must do nothing to the records form but what it also does to the present shader: the memory model, and flags of
ray queries, of which both must have the same behind it. The digest is that of the module behind the step, which the driver gets. Prints `<hash>.<stage> <digest>` for each module whose text is equal, the lines of
crates/vesuvite-gpu/src/shader_replace/records_proven.txt. A line belongs there only once the game has compared the bound values
too (`records_bind[... differs=0]` with VSV_RECORDS_REPLACEMENTS=all) and the picture was looked at. The exit code is 1 if
one is not equal."""

from __future__ import annotations

import argparse
import subprocess
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from build import build
from compare import pair
from ship import POSITIONS

HERE = Path(__file__).resolve().parent


def behind_step(program: Path, modules: list[Path], out: Path) -> dict[str, str]:
    """Each module behind the loader's step in `out`; the digests by name."""
    out.mkdir(parents=True, exist_ok=True)
    args = [str(p) for m in modules for p in (m, out / m.name)]
    said = subprocess.run([program, *args], capture_output=True, text=True, check=True).stdout.split("\n")
    return {Path(line.rsplit(" ", 1)[0]).stem: line.rsplit(" ", 1)[1] for line in said if line}


STEP_ADDS = {"OpCapability VulkanMemoryModel", "OpCapability VulkanMemoryModelDeviceScope", "OpCapability RayTraversalPrimitiveCullingKHR", "OpMemoryModel PhysicalStorageBuffer64 Vulkan"}
STEP_TAKES = {'OpExtension "SPV_EXT_descriptor_indexing"', "OpMemoryModel PhysicalStorageBuffer64 GLSL450"}


def disassembled(module: Path) -> list[str]:
    text = subprocess.run(["spirv-dis", "--raw-id", "--no-color", module], capture_output=True, text=True, check=True).stdout
    return [line.strip() for line in text.splitlines() if line.strip() and not line.startswith(";")]


def skip_boxes_unless_triangles_are_skipped(b: list[str]) -> set[str]:
    """The lines that give a ray query with computed flags F the flags `F has 256 (skip triangles) ? F : F | 512 (skip boxes)`."""
    by_id = {line.split()[0]: line.split() for line in b if line.split()[1:2] == ["="]}
    value = lambda i: by_id[i][4] if by_id.get(i, [""] * 3)[2] == "OpConstant" else "0" if by_id.get(i, [""] * 3)[2] == "OpConstantNull" else i  # noqa: E731
    found = set()
    for line in b:
        if not line.startswith("OpRayQueryInitializeKHR"):
            continue
        select = by_id[line.split()[3]]
        if select[2] != "OpSelect":
            continue
        same, both, flags = by_id[select[4]], by_id[select[5]], select[6]
        if same[2] != "OpIEqual" or both[2] != "OpBitwiseOr" or by_id[same[4]][2] != "OpBitwiseAnd":
            continue
        masked = by_id[same[4]]
        if (value(same[5]), masked[4], value(masked[5]), both[4], value(both[5])) == ("0", flags, "256", flags, "512"):
            found |= {" ".join(x) for x in (select, same, both, masked)}
    return found


def beyond_the_step(raw: Path, stepped: Path) -> str:
    """What the step did to a records module beside its own work: '' if nothing. The ids stay, so lines can be held side by side."""
    a, b = disassembled(raw), disassembled(stepped)
    taken, added = Counter(a) - Counter(b), Counter(b) - Counter(a)
    numbers = {line for line in added if line.split()[1:3] == ["=", "OpConstant"]}
    flagless = lambda lines: Counter(" ".join(w for i, w in enumerate(line.split()) if i != 3) for line in lines.elements() if line.startswith("OpRayQueryInitializeKHR"))  # noqa: E731
    if flagless(taken) != flagless(added):
        return "a ray query changed in more than its flags"
    rest = lambda lines, allowed: [line for line in lines if line not in allowed and line not in numbers and not line.startswith("OpRayQueryInitializeKHR")]  # noqa: E731
    if other := rest(taken, STEP_TAKES) + rest(added, STEP_ADDS | skip_boxes_unless_triangles_are_skipped(b)):
        return f"the step did more: {other[:4]}"
    kept = [line for line in a if line not in taken], [line for line in b if line not in added]
    return "" if kept[0] == kept[1] else "the step moved lines"


def ray_flags(module: Path) -> Counter[str]:
    """The flags of each ray query, by value where it is a constant."""
    text = subprocess.run(["spirv-dis", "--no-color", module], capture_output=True, text=True, check=True).stdout
    lines = [line.split() for line in text.splitlines()]
    values = {w[0]: w[4] for w in lines if len(w) == 5 and w[1:3] == ["=", "OpConstant"]}
    return Counter(values.get(w[3], "computed") for w in lines if w and w[0] == "OpRayQueryInitializeKHR")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("source", type=Path)
    ap.add_argument("shipped_work", type=Path)
    ap.add_argument("shipped", type=Path)
    ap.add_argument("work", type=Path)
    ap.add_argument("--step", type=Path, required=True)
    ap.add_argument("--jobs", type=int, default=4)
    a = ap.parse_args()
    converted, failed = a.shipped_work / "converted", False
    for name, shipped, defines in (("standard", a.shipped, []), (POSITIONS, a.shipped / POSITIONS, ["VSV_RT_POSITION_FETCH=1"])):
        stems = [p.stem for p in sorted(shipped.glob("*.spv"))]
        if not stems:
            continue
        only = [s.split(".")[0] for s in stems]
        before, today = a.work / name / "before", a.work / name / "today"
        errors = build(a.source, before, defines, [], only, a.jobs)
        errors |= {k: v for k, v in build(converted, today, [*defines, "LI_LANES_AS_BEFORE"], [HERE / "include/today", a.source], only, a.jobs).items() if v}
        print(f"# {name}: {len(stems)} modules")
        good = [s for s in stems if not errors.get(s)]
        after = {n: a.work / name / f"{n}-step" for n in ("before", "records")}
        behind_step(a.step, [before / f"{s}.spv" for s in good], after["before"])
        digests = behind_step(a.step, [shipped / f"{s}.spv" for s in good], after["records"])
        with ProcessPoolExecutor(min(a.jobs, 4)) as pool:
            for stem, same, text in pool.map(pair, [(before / f"{s}.spv", today / f"{s}.spv") for s in good]):
                flags = [ray_flags(after[n] / f"{stem}.spv") for n in ("before", "records")]
                if same and flags[0] != flags[1]:
                    same, text = False, f"ray flags {dict(flags[0])} and {dict(flags[1])}"
                if same and (text := beyond_the_step(shipped / f"{stem}.spv", after["records"] / f"{stem}.spv")):
                    same = False
                failed |= not same
                print(f"{stem} {digests[stem]}  # ray queries by flags: {dict(flags[1])}" if same else f"# DIFFERENT {stem}: {text}", flush=True)
        for stem, error in errors.items():
            if error:
                failed = True
                print(f"# NOT COMPILED {stem}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
