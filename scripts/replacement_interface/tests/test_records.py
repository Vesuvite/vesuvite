"""The new include, the plan reader and records.py, on small shaders that are compiled and run for one lane (run_module.py)."""

from __future__ import annotations

import contextlib
import io
import json
import re
import struct
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]

import build  # noqa: E402
import records  # noqa: E402
import signatures  # noqa: E402
from compare import Module  # noqa: E402
from push_plan import KINDS, PlanFault, Word  # noqa: E402
from run_module import Card, run  # noqa: E402
from test_interface import TOOLS, WRITTEN, Folder  # noqa: E402

READS, MANY = "0000000000000010.compute", "0000000000000011.compute"
TABLES, HEAP, BLOCK = [0x2200_0000 + 0x10_0000 * i for i in range(4)], 0x2001_0000, 0x9_0000_0000
ZEROS, RESULT, BUFFER, CONSTANTS = 0x2B90_0000, 0x3000_0000, 0x15_0000_0004, 0xF_2023_F210
TITLE_STRUCTURE, INSTANCES = 0x12_3400_0000, 0x16_0000_0100
TAG, NUMBERED = int.from_bytes(b"vVIE", "little"), 1 << 19
VIEWS, NULL_PLACE = 360_448, 6_064_128
NORMAL, NULL, IMAGE = "normal", "null", "image"


def record(address: int, size: int, shape: int, slot: int) -> list[int]:
    return [address & 0xFFFFFFFF, address >> 32, size, shape | TAG & 0xFF << 24, slot, TAG, 7, 7]


def record_of(content: str, place: int, k: int = 0) -> list[int]:
    """The record at a place of the fixtures' tables: a structure, constants or a buffer, or null, or an image."""
    if content == NULL:
        return record(ZEROS + k, 0, 0, 0)
    if content == IMAGE:
        return record(ZEROS + k, 90_000, NUMBERED, 77)
    if place == 3:
        return record(INSTANCES, 5, NUMBERED, 13)
    if place in (2, 6):
        return record(CONSTANTS + k, 48, 0, 12)
    return record(BUFFER + k, 100, 12, 11 | 4 << 20)


def pushed(word: Word, rec: list[int], k: int) -> list[int]:
    """The host's side of a plan word, with the null rule of each kind (interface.md, section 3)."""
    null = rec[2] == 0 or (rec[3] & NUMBERED != 0 and word.kind in ("Constant", "Records"))
    structure = rec[3] & NUMBERED != 0 and rec[4] == 13
    null = null or (rec[3] & NUMBERED != 0 and not structure and word.kind in ("TitleAddress", "CardAddress"))
    halves = lambda x: [x & 0xFFFFFFFF, x >> 32]  # noqa: E731
    address = rec[0] | rec[1] << 32
    return {
        "Slot": lambda: [rec[4]],
        "Constant": lambda: halves(ZEROS + k if null else address),
        "Records": lambda: [0 if null else rec[2] // max(rec[3] & NUMBERED - 1, 1)],
        "TitleAddress": lambda: [0, 0] if null else halves(TITLE_STRUCTURE if structure else address - k),
        "CardAddress": lambda: [0, 0] if null else halves(address),
        "Check": lambda: [],
    }[word.kind]()


def data(first: int, count: int) -> bytes:
    return struct.pack(f"<{count}I", *(first + i for i in range(count)))


def card_for(made: records.Run, stem: str, content: str, index: int = 5, k: int = 0) -> Card:
    card = Card([0] * 64, table=TABLES[0] + k)
    card.push[0:2] = [BLOCK & 0xFFFFFFFF, BLOCK >> 32]
    for r in made.sigs[stem].roots:
        card.push[r.at : r.at + r.words] = [TABLES[r.slot]] if r.kind == "Table" else [index, 2, 0, 0][: r.words]
    for w in made.words[stem]:
        rec = record(RESULT + k, 400, 4, 10) if (w.slot, w.entry) == (1, 0) else record_of(content, w.entry, k)
        card.push[w.at : w.at + KINDS[w.kind]] = pushed(w, rec, k)
    for slot, entry in ((0, 5), (0, 6), (1, 0), (2, 0)):
        rec = record(RESULT + k, 400, 4, 10) if (slot, entry) == (1, 0) else record_of(content, entry, k)
        card.put(TABLES[slot] + k + 32 * entry, struct.pack("<8I", *rec))
    card.put(BLOCK + 16, struct.pack("<2I", HEAP + k & 0xFFFFFFFF, HEAP + k >> 32))
    card.put(HEAP + k + 32 * 5, struct.pack("<8I", *record_of(content, 5, k)))
    card.put(HEAP + k + 32 * NULL_PLACE, struct.pack("<8I", *record_of(NULL, 0, k)))
    card.put(ZEROS + k, bytes(256))
    card.put(RESULT + k, bytes(400))
    card.put(BUFFER + k - 4, data(1000, 26))
    card.put(CONSTANTS + k, data(2000, 12))
    card.put(INSTANCES, data(3000, 32))
    card.buffers = {10: (RESULT + k, 400), 11: (BUFFER + k - 4, 104), 12: (CONSTANTS + k, 48)}
    return card


def results(module: Path, card: Card, count: int, k: int = 0) -> list[int]:
    run(Module(module), card, (3, 0, 0))
    return [card.memory[RESULT + k + 4 * i] for i in range(count)]


BUFFER_WORDS = [100 // 12, BUFFER & 0xFFFFFFFF, BUFFER >> 32, 1000 + 1 + 2]
SEEN = [
    *BUFFER_WORDS, 2005, 2003, TITLE_STRUCTURE & 0xFFFFFFFF, TITLE_STRUCTURE >> 32, 3000 + 3 + 12,
    *BUFFER_WORDS, 2005, 2003,
    *BUFFER_WORDS[:3], 1000 + 1 + 6, 1000 + 1 + 5, 0,
]  # fmt: skip


@unittest.skipUnless(TOOLS, "needs dxc, spirv-dis and spirv-val")
class Reading(Folder):
    def made(self, folder: Path, sigs: dict, side: str | None = None) -> records.Run:
        made = records.Run(folder, sigs, self.tmp / "work", [], [s.split(".")[0] for s in sigs], 4)
        if side:
            made.sigs = {s: x._replace(side=side) for s, x in made.sigs.items()}
        with contextlib.redirect_stderr(io.StringIO()):
            made.run()
        return made

    @staticmethod
    def sig(tables: dict[int, int], constants: int = 0) -> dict:
        roots = [{"slot": s, "kind": "Table", "words": 1, "user": 4 + s} for s in tables]
        if constants:
            roots.append({"slot": len(tables), "kind": "Constants", "words": constants, "user": 4 + len(tables)})
        return {"roots": roots, "tables": {str(s): n for s, n in tables.items()}}

    def test_a_structures_slot_comes_with_the_push_data(self) -> None:
        """What crates/vesuvite-gpu-vk/src/cmd/records_rays_tests.rs runs on the card."""
        stem = "0000000000000012.compute"
        made = self.made(HERE / "fixtures/records", {stem: {"roots": [{"slot": 1, "kind": "Table", "words": 1, "user": 5}], "tables": {"1": 4}}})
        self.assertEqual(made.errors, {})
        self.assertEqual([(w.entry, w.kind, w.at) for w in made.words[stem]], [(e, "Slot", 5 + e) for e in range(4)])

    def test_a_structure_picked_from_the_view_heap_asks_for_no_word(self) -> None:
        """The other one that runs there: only the buffer with the numbers and the result have a word."""
        stem = "0000000000000013.compute"
        made = self.made(HERE / "fixtures/records", {stem: {"roots": [{"slot": 1, "kind": "Table", "words": 1, "user": 5}], "tables": {"1": 4}}})
        self.assertEqual(made.errors, {})
        self.assertEqual([(w.entry, w.kind, w.at) for w in made.words[stem]], [(0, "Slot", 5), (2, "Slot", 6)])

    def test_every_kind_in_both_forms_and_every_null_rule(self) -> None:
        made = self.made(HERE / "fixtures/records", {READS: self.sig({0: 8, 1: 4}, 4)})
        self.assertEqual(made.errors, {})
        plan = {(w.slot, w.entry, w.kind): w.end for w in made.words[READS]}
        transient = {
            (1, 0, "Slot"): 0, (1, 1, "Slot"): 0, (1, 1, "Records"): 0, (1, 1, "TitleAddress"): 0, (1, 2, "Slot"): 0,
            (1, 2, "Constant"): 24, (1, 3, "TitleAddress"): 0, (1, 3, "CardAddress"): 0,
        }  # fmt: skip
        self.assertEqual(plan, {**transient, (0, 6, "Check"): 24})
        for form in records.FORMS:
            module = self.tmp / "work" / form / f"{READS}.spv"
            for content, index, expected in (
                (NORMAL, 5, SEEN),
                (NULL, 5, [0] * 21),
                (IMAGE, 5, [0] * 21),
                # Outside the view heap, whose next place holds no memory here: the null record.
                (NORMAL, VIEWS, [*SEEN[:15], 0, 0, 0, 0, 0, 0]),
                (NORMAL, 0xFFFFFFFF, [*SEEN[:15], 0, 0, 0, 0, 0, 0]),
            ):
                with self.subTest(form=form, content=content, index=index):
                    self.assertEqual(results(module, card_for(made, READS, content, index), 21), expected)

    def test_a_title_address_has_no_k_in_it(self) -> None:
        made = self.made(HERE / "fixtures/records", {READS: self.sig({0: 8, 1: 4}, 4)})
        k = 2 << 32
        for form, defines in records.FORMS.items():
            out = self.tmp / f"k-{form}"
            found = build.build(self.tmp / "work/placed", out, [*defines, "LI_K_HIGH=2"], [records.INCLUDE], [], 1)
            self.assertEqual(found, {READS: ""})
            self.assertEqual(results(out / f"{READS}.spv", card_for(made, READS, NORMAL, k=k), 21, k), SEEN, form)

    def test_a_transient_table_at_root_slot_0_has_plan_words(self) -> None:
        sig = self.sig({0: 8, 1: 4}, 4)
        del sig["tables"]["1"]  # as of a program that has one small table only
        made = self.made(HERE / "fixtures/records", {READS: sig})
        self.assertEqual(made.errors, {})
        self.assertEqual({w.kind for w in made.words[READS] if w.slot == 0}, {"Slot", "Constant", "Records", "TitleAddress"})
        for form in records.FORMS:
            card = card_for(made, READS, NORMAL)
            for at in range(TABLES[0], TABLES[0] + 256, 4):
                card.memory.pop(at, None)  # the table is not read
            self.assertEqual(results(self.tmp / "work" / form / f"{READS}.spv", card, 21), SEEN)

    def test_tables_that_do_not_fit_are_read_in_memory(self) -> None:
        made = self.made(HERE / "fixtures/records", {MANY: self.sig({0: 8, 1: 13, 2: 13, 3: 3})}, "First")
        self.assertEqual(made.errors, {})
        self.assertEqual((made.memory[MANY], made.left[MANY]), ([0, 3, 2], 16))
        words = made.words[MANY]
        self.assertEqual({(w.slot, w.entry, w.kind, w.end) for w in words if w.slot != 1}, {(2, 12, "Check", 40)})
        self.assertEqual([(w.entry, w.at) for w in words if w.slot == 1], [(i, 8 + i) for i in range(13)])
        for form in records.FORMS:
            card = card_for(made, MANY, NORMAL)
            for slot, count in ((2, 12), (3, 3)):
                for entry in range(count):
                    card.put(TABLES[slot] + 32 * entry, struct.pack("<8I", *record_of(NORMAL, 5)))
            card.put(TABLES[2] + 32 * 12, struct.pack("<8I", *record_of(NORMAL, 2)))
            card.push[8 : 8 + 13] = [10, *[11 | 4 << 20] * 12]
            got = results(self.tmp / "work" / form / f"{MANY}.spv", card, 2)
            self.assertEqual(got, [27 * 1001, 2009])

    def test_what_the_interface_refuses_is_an_error_by_name(self) -> None:
        folder = HERE / "fixtures/refused"
        stems = [p.stem for p in sorted(folder.glob("*.hlsl"))]
        made = self.made(folder, {s: self.sig({0: 8, 1: 4}, 4) for s in stems})
        self.assertEqual(len(stems), 6)
        for stem in stems:
            expected = re.match(r"// expect (.*)", (folder / f"{stem}.hlsl").read_text()).group(1)
            self.assertIn(expected, "\n".join(made.errors.get(stem, [])), stem)
            self.assertFalse((self.tmp / "work/placed" / f"{stem}.hlsl").exists())

    def test_a_converted_shader_comes_through_the_same_way_each_time(self) -> None:
        self.converted(WRITTEN)
        made = self.made(self.tmp / "out", {WRITTEN: self.sig({0: 8, 1: 8})})
        self.assertEqual(made.errors, {})
        words = {(w.slot, w.entry, w.kind): w.end for w in made.words[WRITTEN]}
        slots = {(1, 1, "Slot"): 0, (1, 4, "Slot"): 0, (1, 6, "Slot"): 0}
        self.assertEqual(words, {**slots, (1, 6, "Constant"): 0x94})  # read at 0x18, 0x90 and a computed offset
        first = {p.name: p.read_bytes() for p in (self.tmp / "work/placed").iterdir()}
        self.made(self.tmp / "out", {WRITTEN: self.sig({0: 8, 1: 8})})
        self.assertEqual(first, {p.name: p.read_bytes() for p in (self.tmp / "work/placed").iterdir()})
        plan = json.loads(first[f"{WRITTEN}.plan.json"])
        self.assertEqual((plan["side"], plan["persistent"], len(plan["words"])), ("Compute", 0, 4))


class Signatures(unittest.TestCase):
    TABLE, CONSTANTS, HEAP = (3, 0, 1, 4, 8 * 98), (0, 1, 4, 5, 0), (5, 0, 1, 9, 0)

    def test_which_table_is_persistent(self) -> None:
        for tables, slot in (({"0": 99}, None), ({"0": 100}, 0), ({"0": 3, "1": 2}, 0), ({"1": 200}, None), ({}, None)):
            self.assertEqual(signatures.persistent(tables), slot, tables)

    def test_roots_and_tables_of_a_program(self) -> None:
        found = signatures.signature([self.TABLE, (3, 0, 1, 4, 8 * 20), self.CONSTANTS, self.HEAP])
        self.assertEqual(found["tables"], {"0": 99})
        self.assertEqual([(r["slot"], r["kind"], r["words"], r["user"]) for r in found["roots"]], [(0, "Table", 1, 4), (1, "Constants", 4, 5)])

    def test_an_unknown_program_or_root_parameter_is_an_error(self) -> None:
        with self.assertRaisesRegex(PlanFault, "NoSignature"):
            records.signature_of(READS, {})
        with self.assertRaisesRegex(ValueError, "unknown kind 7"):
            signatures.signature([(7, 0, 1, 4, 0)])
        with self.assertRaisesRegex(ValueError, "is listed as"):
            signatures.signature([self.TABLE, (3, 0, 1, 6, 0)])


if __name__ == "__main__":
    unittest.main()
