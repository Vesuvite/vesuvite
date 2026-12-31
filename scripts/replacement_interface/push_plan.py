"""Where each word of push data stands: one function of the wanted entries and the root signature.

The same rules as `crates/vesuvite-gpu-abi/src/push_plan.rs`. tests/push_plan_vectors.json holds cases for both sides.

1. Words 0-3 are the host's. From word 4 stand the root parameters that have words, by root slot, read or not, without gaps:
   a table 1 word, a root view 2, constants as many as they have. Heaps and static samplers have none.
2. Plan words are sorted by root slot, then entry, then kind in the order of KINDS.
3. The same slot, entry and kind asked for twice is one word. Its end is the largest.
4. A value of two words stands low half first in the next two words, on any word: no gap makes its place even.
5. The first stage and compute go up from the last root word. A pixel stage's words are in the same rising order and end at
   the last word, so its first word is 64 minus their number.
6. Roots and first-stage words end at word 32 at most, pixel words begin there at the earliest. Compute has all 64.
7. Too many words: whole tables stay in memory, the highest root slot first, until the rest fits.
8. A Check has no word (its place reads 0). It is the only kind of a table that is read in memory."""

from __future__ import annotations

from collections.abc import Iterable
from typing import NamedTuple

PUSH_WORDS, ROOTS_AT, STAGE_SPLIT = 64, 4, 32
CONSTANT_END = 1 << 16
KINDS = {"Slot": 1, "Constant": 2, "Records": 1, "TitleAddress": 2, "CardAddress": 2, "Check": 0}  # in their order -> words
ORDER = {kind: i for i, kind in enumerate(KINDS)}
WITH_END = ("Constant", "Check")
SIDES = ("First", "Pixel", "Compute")


class PlanFault(Exception):
    """The rule a plan breaks: its name on the Rust side, and what is wrong."""

    def __init__(self, name: str, text: str):
        super().__init__(f"{name}: {text}")
        self.name = name


class Root(NamedTuple):
    slot: int
    kind: str  # Table, View or Constants
    words: int
    at: int


class Word(NamedTuple):
    slot: int
    entry: int
    kind: str
    end: int  # 0 but for Constant and Check
    at: int


Wanted = tuple[int, int, str, int]  # slot, entry, kind, end


def place_roots(params: Iterable[tuple[int, str, int]]) -> list[Root]:
    """The places of the root parameters (slot, kind, words), given in any order."""
    at, roots = ROOTS_AT, []
    for slot, kind, words in sorted(params):
        if roots and roots[-1].slot == slot:
            raise PlanFault("RootOrder", f"root parameter {slot} twice")
        if kind not in ("Table", "View", "Constants") or (kind, words) not in (("Table", 1), ("View", 2), ("Constants", words)):
            raise PlanFault("RootKind", f"root parameter {slot} is {kind} of {words} words")
        if words == 0:
            raise PlanFault("NoConstants", f"root parameter {slot}")
        roots.append(Root(slot, kind, words, at))
        at += words
        if at > PUSH_WORDS:
            raise PlanFault("RootsTooLong", f"root parameter {slot} ends at word {at}")
    return roots


def merge(wanted: Iterable[Wanted]) -> list[tuple[int, int, str, int]]:
    """Rules 2 and 3."""
    ends: dict[tuple[int, int, int], int] = {}
    for slot, entry, kind, end in wanted:
        key = slot, entry, ORDER[kind]
        ends[key] = max(ends.get(key, 0), end)
    names = list(KINDS)
    return [(slot, entry, names[kind], end) for (slot, entry, kind), end in sorted(ends.items())]


def first_word(side: str, roots_end: int, words: int) -> int:
    """Rules 5 and 6."""
    fits = {
        "First": roots_end + words <= STAGE_SPLIT,
        "Pixel": roots_end <= STAGE_SPLIT and words <= PUSH_WORDS - STAGE_SPLIT,
        "Compute": roots_end + words <= PUSH_WORDS,
    }[side]
    if not fits:
        raise PlanFault("TooManyWords", f"{side}: root words end at {roots_end}, {words} plan words")
    return PUSH_WORDS - words if side == "Pixel" else roots_end


def roots_end(roots: list[Root]) -> int:
    return roots[-1].at + roots[-1].words if roots else ROOTS_AT


def tables_left_in_memory(side: str, roots: list[Root], wanted: Iterable[Wanted]) -> list[int]:
    """Rule 7: the tables the shader must read in memory."""
    tables: dict[int, int] = {}
    for slot, _, kind, _ in merge(wanted):
        if KINDS[kind]:
            tables[slot] = tables.get(slot, 0) + KINDS[kind]
    left: list[int] = []
    while True:
        try:
            first_word(side, roots_end(roots), sum(tables.values()))
            return left
        except PlanFault:
            if not tables:
                raise
            left.append(max(tables))
            del tables[left[-1]]


def seal(side: str, roots: list[Root], wanted: Iterable[Wanted], persistent: int | None = None) -> list[Word]:
    """The plan words with their places. `persistent` is the root slot of the table that is read in memory by choice."""
    merged = merge(wanted)
    tables = {r.slot for r in roots if r.kind == "Table"}
    if persistent is not None and persistent not in tables:
        raise PlanFault("NoTable", f"the persistent table at root parameter {persistent}")
    memory = {slot for slot, _, kind, _ in merged if kind == "Check"} | ({persistent} - {None})
    at = first_word(side, roots_end(roots), sum(KINDS[kind] for _, _, kind, _ in merged))
    out = []
    for slot, entry, kind, end in merged:
        if slot not in tables:
            raise PlanFault("NoTable", f"root parameter {slot}, entry {entry}")
        if (kind in WITH_END) != (end != 0) or end > CONSTANT_END:
            raise PlanFault("End", f"root parameter {slot}, entry {entry}: {kind} that ends at {end}")
        if kind != "Check" and slot in memory:
            raise PlanFault("HalfInMemory", f"root parameter {slot}, entry {entry}: {kind} of a table that is read in memory")
        out.append(Word(slot, entry, kind, end, at if KINDS[kind] else 0))
        at += KINDS[kind]
    return out


def outside(words: list[Word], roots: list[Root]) -> list[str]:
    """Plan words that stand on another's place or outside push data."""
    taken = set(range(ROOTS_AT)) | {r.at + i for r in roots for i in range(r.words)}
    wrong = []
    for w in words:
        for at in range(w.at, w.at + KINDS[w.kind]):
            if at in taken or at >= PUSH_WORDS:
                wrong.append(f"{w} at word {at}")
            taken.add(at)
    return wrong
