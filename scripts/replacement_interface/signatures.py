#!/usr/bin/env python3
"""The root signature of each replaced program, read from the title's own program.

signatures.py <created-shaders.bin> <shaders/replace> <signatures.json>

The console program in each container lists its root parameters (RECORD_LAYOUT in crates/vesuvite-shader/src/native.rs; the format
is read the same way here). A replacement without its program in the file, or a root parameter of a kind that is not known, is
an error: nothing is guessed. The file is derived from the title and does not go into git."""

from __future__ import annotations

import argparse
import ctypes
import json
import struct
import sys
import zlib
from collections.abc import Iterator
from pathlib import Path

STAGES = {"vertex": 0x28, "pixel": 0x30, "mesh": 0x48, "compute": 0x60}  # where the program header names each stage's record
RECORD_LAYOUT, RECORD_COUNT, RECORD_SIZE, ROW = 0x28, 0x38, 0x54, 20
ABSENT = 0xDEADBEEFDEADBEEF
XBCH_PART = 13
ROOT_KINDS = {0: "Constants", 1: "View", 3: "Table"}
WORDLESS = {4: "static sampler", 5: "view heap", 6: "sampler heap"}
PERSISTENT_ALONE = 100  # entries of a table 0 that is persistent though no table 1 stands beside it


def hasher():
    """BLAKE3, cut to the 16 digits the shaders are named by."""
    lib = ctypes.CDLL("libblake3.so.0")

    def name(data: bytes) -> str:
        state, out = ctypes.create_string_buffer(2048), ctypes.create_string_buffer(8)
        lib.blake3_hasher_init(state)
        lib.blake3_hasher_update(state, data, ctypes.c_size_t(len(data)))
        lib.blake3_hasher_finalize(state, out, ctypes.c_size_t(8))
        return out.raw.hex()

    return name


def containers(data: bytes) -> Iterator[bytes]:
    at = 8
    while at + 4 <= len(data):
        (size,) = struct.unpack_from("<I", data, at)
        yield data[at + 4 : at + 4 + size]
        at += 4 + size


def layout(container: bytes, stage: str) -> list[tuple[int, int, int, int, int]] | None:
    """(kind, slot, words, first user dword, table offset in dwords) of each root range of the stage's program."""
    for i in range(struct.unpack_from("<I", container, 28)[0]):
        (at,) = struct.unpack_from("<I", container, 32 + 4 * i)
        if container[at : at + 4] != b"DXIL":
            continue
        part = container[at + 8 : at + 8 + struct.unpack_from("<I", container, at + 4)[0]]
        if part[0x18:0x1C] != b"XDAT":
            continue
        for j in range(struct.unpack_from("<I", part, 0x1C)[0]):
            kind, start, size = struct.unpack_from("<3I", part, 0x24 + 12 * j)
            if kind == XBCH_PART and part[start : start + 4] == b"XBCH":
                program = zlib.decompress(part[start + 24 : start + size])[16:]
                (record,) = struct.unpack_from("<Q", program, STAGES[stage])
                if record == ABSENT or record + RECORD_SIZE > len(program):
                    return None
                (rows,) = struct.unpack_from("<Q", program, record + RECORD_LAYOUT)
                (count,) = struct.unpack_from("<I", program, record + RECORD_COUNT)
                out = []
                for r in range(count):
                    kind, offset, words, _, user, slot = struct.unpack_from("<4I2B", program, rows + ROW * r)
                    out.append((kind, slot, words, user, offset))
                return out
    return None


def signature(rows: list[tuple[int, int, int, int, int]]) -> dict:
    """`roots`: slot, kind, words and first user dword (register, as the shaders count them). `tables`: entries per table."""
    roots: dict[int, dict] = {}
    tables: dict[int, int] = {}
    for kind, slot, words, user, offset in rows:
        if kind in WORDLESS:
            continue
        if kind not in ROOT_KINDS:
            raise ValueError(f"root parameter {slot} is of the unknown kind {kind}")
        name = ROOT_KINDS[kind]
        new = {"slot": slot, "kind": name, "words": {"Table": 1, "View": 2}.get(name, words), "user": user}
        if roots.setdefault(slot, new) != new:
            raise ValueError(f"root parameter {slot} is listed as {roots[slot]} and as {new}")
        if name == "Table":
            tables[slot] = max(tables.get(slot, 0), offset // 8 + 1)
    return {"roots": [roots[s] for s in sorted(roots)], "tables": {str(s): n for s, n in sorted(tables.items())}}


def persistent(tables: dict[str, int]) -> int | None:
    """The root slot of the persistent table (step3-spec.md 2.1): 0, if there is a table 1 as well or table 0 has 100 entries or
    more. A wrong answer costs time and never a value: the host names a table whose bytes do not change either way."""
    return 0 if "0" in tables and ("1" in tables or tables["0"] >= PERSISTENT_ALONE) else None


def read(catalog: Path, stems: list[str]) -> dict[str, dict]:
    name, wanted = hasher(), {s.split(".")[0]: s for s in stems}
    out = {}
    for container in containers(catalog.read_bytes()):
        stem = wanted.get(name(container))
        if stem is None or stem in out:
            continue
        stage = stem.split(".")[1]
        rows = layout(container, stage)
        if rows is None:
            raise ValueError(f"{stem}: its container has no console program for the stage")
        out[stem] = signature(rows)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("catalog", type=Path)
    ap.add_argument("source", type=Path)
    ap.add_argument("out", type=Path)
    a = ap.parse_args()
    stems = sorted(p.stem for p in a.source.glob("*.hlsl"))
    found = read(a.catalog, stems)
    a.out.write_text(json.dumps(found, indent=1, sort_keys=True) + "\n")
    for stem in stems:
        if stem not in found:
            print(f"NO SIGNATURE {stem}: its program is not in {a.catalog}", file=sys.stderr)
    slots = [persistent(s["tables"]) for s in found.values()]
    print(f"signatures {len(found)} / {len(stems)}, table 0 persistent in {slots.count(0)}, no persistent table in {slots.count(None)}")
    return 0 if stems and len(found) == len(stems) else 1


if __name__ == "__main__":
    sys.exit(main())
