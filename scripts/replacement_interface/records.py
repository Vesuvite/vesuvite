#!/usr/bin/env python3
"""Give converted shaders their push plan and compile them for the new interface.

records.py <converted folder> <signatures.json> <work folder> [--define NAME=VALUE]... [--only HASH]...

1. Drafts are compiled, in which every plan word is a read of its own; plan.py lists what each shader wants.
2. push_plan.py gives each word its place. The shader gets the places as text: <work>/placed holds the shader and its plan.
3. The placed shaders are compiled in both forms of the persistent table: <work>/by-address and <work>/uniform. dxc runs
   spirv-val on each. The plan is read back from both, and must be the same with nothing read that has no place.

The place words of a plan differ between the --define of a build, so each build has its own work folder. The exit code is 1
if one shader does not come through."""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from collections import Counter
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import NamedTuple

from build import MAX_JOBS, build
from compare import Module
from plan import Reader, Setting
from push_plan import KINDS, PlanFault, Root, Wanted, Word, outside, place_roots, roots_end, seal, tables_left_in_memory
from signatures import persistent

INCLUDE = Path(__file__).resolve().parent / "include/records"
FORMS = {"by-address": [], "uniform": ["LI_PERSISTENT_UNIFORM"]}
SIDES = {"compute": "Compute", "pixel": "Pixel", "vertex": "First", "mesh": "First"}
NO_TABLE = 255


class Signature(NamedTuple):
    side: str
    roots: list[Root]
    users: dict[int, int]  # root slot -> first user dword
    persistent: int | None


def signature_of(stem: str, signatures: dict[str, dict]) -> Signature:
    """Fails for a shader whose program is not known: which table is persistent is never guessed."""
    if stem not in signatures:
        raise PlanFault("NoSignature", f"{stem}: its root signature is not in the file signatures.py made")
    s = signatures[stem]
    roots = place_roots((r["slot"], r["kind"], r["words"]) for r in s["roots"])
    return Signature(SIDES[stem.split(".")[1]], roots, {r["slot"]: r["user"] for r in s["roots"]}, persistent(s["tables"]))


def text_of(sig: Signature, memory: list[int], words: list[Word] | None) -> str:
    """The lines in front of a shader. Without words: of its draft."""
    rows = [
        "// Made by records.py: the root signature and the push plan",
        f"#define LI_PERSISTENT {NO_TABLE if sig.persistent is None else sig.persistent}u",
        f"#define LI_TABLES_IN_MEMORY {sum(1 << s for s in memory):#x}u",
        "#define LI_ROOTS(X) " + " ".join(f"X({r.slot}, {sig.users[r.slot]}, {r.words}, {r.at})" for r in sig.roots),
    ]
    if words is None:
        rows.append("#define LI_DRAFT")
    else:
        placed = [f"X({w.slot}, {w.entry}, {w.kind}, {w.at})" for w in words if KINDS[w.kind]]
        rows.append("#define LI_PLAN(X) " + " \\\n    ".join(placed))
    return "\n".join(rows) + "\n"


def write(source: Path, out: Path, stems: list[str], head: Callable[[str], str]) -> None:
    out.mkdir(parents=True, exist_ok=True)
    for old in [*out.glob("*.hlsl"), *out.glob("*.hlsli"), *out.glob("*.plan.json")]:
        old.unlink()
    for header in source.glob("*.hlsli"):
        shutil.copyfile(header, out / header.name)
    for stem in stems:
        text = (source / f"{stem}.hlsl").read_text()
        at = text.index("#include")
        (out / f"{stem}.hlsl").write_text(text[:at] + head(stem) + text[at:])


def read(job: tuple[Path, Setting]) -> tuple[list[Wanted], list[str]]:
    try:
        reader = Reader(Module(job[0]), job[1])
    except (ValueError, KeyError, subprocess.TimeoutExpired) as e:
        return [], [f"cannot be read: {type(e).__name__} {e}"]
    return reader.wanted, reader.unknown


class Run:
    def __init__(
        self, source: Path, signatures: dict[str, dict], work: Path, defines: list[str], only: list[str], jobs: int, forms: list[str] | None = None
    ):
        self.source, self.work, self.defines, self.jobs = source, work, defines, min(jobs, MAX_JOBS)
        self.forms = list(FORMS) if forms is None else forms
        self.errors: dict[str, list[str]] = {}
        self.sigs: dict[str, Signature] = {}
        self.words: dict[str, list[Word]] = {}
        self.memory: dict[str, list[int]] = {}
        self.left: dict[str, int] = {}
        self.done: Counter[str] = Counter()
        self.stems = [p.stem for p in sorted(source.glob("*.hlsl")) if not only or p.name.split(".")[0] in only]
        if not self.stems:
            raise SystemExit(f"no shader found in {source}")
        for stem in self.stems:
            try:
                self.sigs[stem] = sig = signature_of(stem, signatures)
                self.memory[stem] = [] if sig.persistent is None else [sig.persistent]
            except PlanFault as e:
                self.fail(stem, str(e))

    def fail(self, stem: str, *texts: str) -> None:
        self.errors.setdefault(stem, []).extend(texts)

    def good(self) -> list[str]:
        return [s for s in self.stems if s not in self.errors]

    def compiled(self, folder: Path, out: Path, stems: list[str], defines: list[str]) -> list[str]:
        for old in out.glob("*.spv"):
            if old.stem not in stems:
                old.unlink()
                old.with_suffix(".key").unlink(missing_ok=True)
        only = [s.split(".")[0] for s in stems]
        for stem, error in (build(folder, out, [*self.defines, *defines], [INCLUDE], only, self.jobs) if only else {}).items():
            if error:
                self.fail(stem, f"{out.name}: does not compile: {error[:300]}")
        return [s for s in stems if s not in self.errors]

    def wanted(self, out: Path, stems: list[str], words: bool) -> dict[str, list[Wanted]]:
        jobs = [
            (out / f"{s}.spv", Setting(self.sigs[s].roots, self.sigs[s].persistent, self.words[s] if words else []))
            for s in stems
        ]  # fmt: skip
        found = {}
        with ProcessPoolExecutor(self.jobs) as pool:
            for stem, (wanted, unknown) in zip(stems, pool.map(read, jobs)):
                if unknown:
                    self.fail(stem, *(f"{out.name}: {u}"[:400] for u in unknown))
                else:
                    found[stem] = wanted
        return found

    def draft(self) -> dict[str, list[Wanted]]:
        """What each shader wants, once its tables that do not fit are read in memory."""
        out, todo = {}, self.good()
        while todo:
            write(self.source, self.work / "draft", todo, lambda s: text_of(self.sigs[s], self.memory[s], None))
            stems = self.compiled(self.work / "draft", self.work / "draft-spv", todo, [])
            found = self.wanted(self.work / "draft-spv", stems, False)
            todo = []
            for stem, wanted in found.items():
                sig = self.sigs[stem]
                try:
                    more = tables_left_in_memory(sig.side, sig.roots, wanted)
                except PlanFault as e:
                    self.fail(stem, str(e))
                    continue
                if more:
                    self.memory[stem] += more
                    self.left[stem] = self.left.get(stem, 0) + len({(s, e) for s, e, _, _ in wanted if s in more})
                    print(f"LEFT IN MEMORY {stem}: tables {more}, their words do not fit", file=sys.stderr)
                    todo.append(stem)
                else:
                    out[stem] = wanted
        return out

    def run(self) -> None:
        for stem, wanted in self.draft().items():
            sig = self.sigs[stem]
            try:
                self.words[stem] = seal(sig.side, sig.roots, wanted, sig.persistent)
            except PlanFault as e:
                self.fail(stem, str(e))
                continue
            if wrong := outside(self.words[stem], sig.roots):
                self.fail(stem, *wrong)
        stems = self.good()
        write(self.source, self.work / "placed", stems, lambda s: text_of(self.sigs[s], self.memory[s], self.words[s]))
        for stem in stems:
            (self.work / "placed" / f"{stem}.plan.json").write_text(json.dumps(self.plan(stem), indent=1) + "\n")
        for form in self.forms:
            defines = FORMS[form]
            built = self.compiled(self.work / "placed", self.work / form, self.good(), defines)
            self.done[f"compiled {form}"] = len(built)
            for stem, wanted in self.wanted(self.work / form, built, True).items():
                planned = [(w.slot, w.entry, w.kind, w.end) for w in self.words[stem]]
                if sorted(wanted) == sorted(planned):
                    self.done[f"plan read back from {form}"] += 1
                else:
                    self.fail(stem, f"{form}: reads {sorted(set(wanted) ^ set(planned))[:6]} differently from its plan")

    def plan(self, stem: str) -> dict:
        sig, words = self.sigs[stem], self.words[stem]
        return {
            "side": sig.side,
            "roots": [r._asdict() for r in sig.roots],
            "persistent": sig.persistent,
            "left_in_memory": self.left.get(stem, 0),
            # StagePlan::far_root_reads. The module was read back whole, and plan.py takes no load by an address that does not come
            # from a record's constants or the host block: a shader that read through a root view would not be here.
            "far_root_reads": 0,
            "words": [{k: v for k, v in w._asdict().items() if k != "end" or v} for w in words],
        }

    def report(self) -> None:
        for stem, wrong in self.errors.items():
            print(f"NOT DONE {stem}:\n  " + "\n  ".join(wrong[:8]), file=sys.stderr)
        for what, n in self.done.items():
            print(f"{what}: {n} / {len(self.stems)}")
        kinds = Counter(w.kind for words in self.words.values() for w in words)
        bytes_ = {s: 4 * (sum(KINDS[w.kind] for w in words) + roots_end(self.sigs[s].roots)) for s, words in self.words.items()}
        print("plan entries:", dict(kinds))
        if bytes_:
            most = max(bytes_, key=bytes_.get)
            print(f"push data: at most {bytes_[most]} bytes ({most}), plans with tables left in memory: {len(self.left)}")
        print(f"done {len(self.good())} / {len(self.stems)}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("source", type=Path)
    ap.add_argument("signatures", type=Path)
    ap.add_argument("work", type=Path)
    ap.add_argument("--define", action="append", default=[])
    ap.add_argument("--only", action="append", default=[])
    ap.add_argument("--jobs", type=int, default=MAX_JOBS)
    a = ap.parse_args()
    run = Run(a.source, json.loads(a.signatures.read_text()), a.work, a.define, a.only, a.jobs)
    run.run()
    run.report()
    return 1 if run.errors else 0


if __name__ == "__main__":
    sys.exit(main())
