#!/usr/bin/env python3
"""Convert the replacement shaders to calls of the functions in replacement_interface.hlsli.

convert.py <shaders/replace> <output folder> [--only HASH]... [--census FILE] [--jobs N]

Writes every shader it converts, its .interface and .views files and the shared headers. A shader with an access the
script does not know is not written: the error names file and line, and the exit code is 1."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from emit import INTERFACE_WORD, LAYOUT, Writer, apply, merge
from hlsl import HlslError, Parser, expand_pasting, resolve_conditionals
from names import Program, Unit
from rewrite import Host

KNOWN = {"__spirv__": True}  # the build makes SPIR-V only


# Table entries (root parameter, byte) the title moves 16-bit halves through, as `corpus-gate inspect --reflection` lists
# them (half_views). All other replacements have none.
HALVES = {"1aa247ed3653b616.compute": frozenset({(0, 192)})}


# Host words of the shaders that read one and have no .interface file, as each shader's header names them (Other(260)).
HOST_WORDS = {
    "191ecaed66eea3b1.compute": {7: ["group-base"]},
    "a1bf269d5b19f025.compute": {6: ["group-base"]},
    "b1eb5db361c10621.compute": {7: ["group-base"]},
    "b96880482a17f632.compute": {7: ["group-base"]},
    "c07823591d4c66c0.compute": {7: ["group-base"]},
}


def host_words(path: Path) -> dict[int, list[str]]:
    """dword -> kind and its numbers, from the `user` lines of an .interface file."""
    out = {}
    if path.exists():
        for line in path.read_text().splitlines():
            words = line.split("#")[0].split()
            if words[:1] == ["user"]:
                out[int(words[1])] = words[2:]
    return out


def structures(path: Path) -> dict[int, tuple[int, int]]:
    """Structure view -> (root parameter, dword), from a .views file."""
    out = {}
    if path.exists():
        for line in path.read_text().splitlines():
            words = line.split("#")[0].split()
            if words and words[0].isdigit():
                out[int(words[0])] = (int(words[1]), int(words[2]))
    return out


def load(source: Path, name: str, units: list[Unit], structs: set[str], words: dict[str, str]) -> None:
    """Parses a file after the headers it includes."""
    if any(u.name == name for u in units):
        return
    text = (source / name).read_text()
    for header in re.findall(r'^\s*#\s*include\s+"([^"]+)"', text, re.M):
        load(source, header, units, structs, words)
    try:
        parser = Parser(expand_pasting(resolve_conditionals(text, KNOWN)), name, structs, words)
        units.append(Unit(parser, parser.parse()))
    except HlslError as e:
        e.name = name
        raise
    structs |= parser.structs
    words |= parser.words


def host_of(source: Path, stem: str) -> Host:
    first = 8 if stem.endswith(".pixel") else 4
    halves = HALVES.get(stem, frozenset())
    words = host_words(source / f"{stem}.interface") or HOST_WORDS.get(stem, {})
    return Host(words, structures(source / f"{stem}.views"), halves, first)


def leftovers(units: list[Unit], edits: dict) -> list[str]:
    """A last look at the new text: a buffer of today's interface that is still used, or a name of its heap layout."""
    bound = [d.name for u in units for n in u.tree if n.k in ("decl", "cbuffer") for d in (n.a if n.k == "decl" else n.b)
             if d.sym.register and d.type.name != "RayQuery"]  # fmt: skip
    used = re.compile(rf"\b(?:{'|'.join([*map(re.escape, bound), '(?!)'])})\s*[.\[]|{INTERFACE_WORD.pattern}")
    out = []
    for name, (text, own) in edits.items():
        for i, line in enumerate(apply(text, own).splitlines()):
            if m := used.search(line.split("//")[0]):
                out.append(f"{name}: line {i + 1} of the new text still has {m.group().strip()}")
    return out


def convert(source: Path, stem: str) -> tuple[str, dict, str, dict[str, int], list[str]]:
    """(name, text and edits per file, the defines before its first include, census, errors) of one shader."""
    sys.setrecursionlimit(20000)
    units: list[Unit] = []
    try:
        load(source, f"{stem}.hlsl", units, set(), {})
        if not any(u.name == LAYOUT for u in units):
            raise HlslError(f"does not include {LAYOUT}", 1, f"{stem}.hlsl")
        writer = Writer(Program(units), host_of(source, stem))
        edits = writer.edits()
        defines = writer.defines()
    except HlslError as e:
        return stem, {}, "", {}, [str(e)]
    errors = {str(e) for e in writer.errors} | set(leftovers(units, edits))
    census = dict(sorted(writer.census.items()))
    census["statements nothing reads, left out"] = writer.left_out
    return stem, edits, defines, census, sorted(errors)


def run(source: Path, out: Path, only: list[str], jobs: int) -> tuple[dict[str, dict], dict[str, list[str]]]:
    """Writes what converts. Gives census and errors per shader."""
    stems = [p.stem for p in sorted(source.glob("*.hlsl")) if not only or p.name.split(".")[0] in only]
    if not stems:
        raise SystemExit(f"no shader found in {source}")
    out.mkdir(parents=True, exist_ok=True)
    for old in [*out.glob("*.hlsl"), *out.glob("*.hlsli"), *out.glob("*.views"), *out.glob("*.interface")]:
        old.unlink()
    census, errors, headers = {}, {}, {}
    with ProcessPoolExecutor(min(jobs, 4)) as pool:
        for stem, edits, defines, counts, wrong in pool.map(convert, [source] * len(stems), stems):
            census[stem] = counts
            if wrong:
                errors[stem] = wrong
                continue
            text, own = edits.pop(f"{stem}.hlsl")
            try:
                merged = {n: (t, merge(n, headers[n][1], e) if n in headers else e) for n, (t, e) in edits.items()}
            except HlslError as e:
                errors[stem] = [str(e)]
                continue
            headers |= merged
            (out / f"{stem}.hlsl").write_text(apply(text, own, defines))
            for kind in ("views", "interface"):
                if (source / f"{stem}.{kind}").exists():
                    shutil.copyfile(source / f"{stem}.{kind}", out / f"{stem}.{kind}")
    for name, (text, own) in headers.items():
        (out / name).write_text(apply(text, own))
    return census, errors


def same_text(source: Path) -> list[list[str]]:
    """Groups of shaders with the same text."""
    groups: dict[str, list[str]] = {}
    for p in sorted(source.glob("*.hlsl")):
        groups.setdefault(hashlib.sha256(p.read_bytes()).hexdigest(), []).append(p.stem)
    return [g for g in groups.values() if len(g) > 1]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("source", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--only", action="append", default=[])
    ap.add_argument("--census", type=Path)
    ap.add_argument("--jobs", type=int, default=4)
    a = ap.parse_args()
    census, errors = run(a.source, a.out, a.only, a.jobs)
    for stem, wrong in errors.items():
        print(f"NOT CONVERTED {stem}: {len(wrong)} accesses", file=sys.stderr)
        for line in wrong[:20]:
            print(f"  {line}", file=sys.stderr)
    total, files = Counter(), Counter()
    for counts in census.values():
        total.update(counts)
        files.update(k for k, n in counts.items() if n)
    for what, n in total.most_common():
        print(f"{n:8} in {files[what]:2} shaders  {what}")
    print("same text:", same_text(a.source) or "none")
    print(f"converted {len(census) - len(errors)} / {len(census)}")
    if a.census:
        a.census.write_text(json.dumps(census, indent=1, sort_keys=True) + "\n")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
