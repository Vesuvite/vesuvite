"""The table entries a compiled shader reads, for the push plan (records/interface.md, version 1).

Read from the module, where all is inlined and only what is used is left. `Reader(module, setting)` gives `wanted`: root slot,
entry, kind, end. It reads two sorts of modules made with include/records:
- a draft, in which each plan word is a dword of a buffer at set 9: what the shader wants;
- the shader itself, in which each is a dword of push data. Read back by the places of its plan, it must want the same.

Every read of push data, of a table in memory and of an address must be one this file knows. Another is an error in
`unknown`, since the plan would miss it."""

from __future__ import annotations

import sys
from dataclasses import dataclass, field

from compare import PLACED, Inst, Module, Numbers, Walk
from push_plan import KINDS, ROOTS_AT, Root, Word

NO_PLACE = 3
DRAFT, UNIFORM = ("9", "0"), ("3", "0")  # descriptor set and binding
VIEW_HEAP, POINTERS = 16, (32, 56)  # bytes of the host block: view heap; ray counts and positions
CODES = {i: kind for i, kind in enumerate(KINDS, 1) if kind != "Check"}  # LI_KIND_* of the include
SHAPE = 7
RECORD_WORDS = (0, 1, 2, 3, 4)


@dataclass
class Setting:
    """What a module was made with."""

    roots: list[Root]
    persistent: int | None
    words: list[Word] = field(default_factory=list)  # of the shader itself; empty for a draft


class Loads(Walk):
    """As in compare.py, but every load by address is an expression, and is noted."""

    def __init__(self, module: Module, numbers: Numbers):
        super().__init__(module, numbers)
        self.memory: dict[int, int] = {}  # expression -> its address
        stores: dict[str, list[str]] = {}
        for _, items in module.blocks:
            for x in items:
                if x.op == "OpStore":
                    target = module.defs[x.args[0]]
                    whole = target.op == "OpVariable"
                    stores.setdefault(target.id if whole else target.args[0], []).append(x.args[1] if whole else "")
        # Local variables dxc leaves in: written once, as a whole.
        self.once = {v: x[0] for v, x in stores.items() if len(x) == 1 and x[0] and module.defs[v].args[0] == "Function"}

    def pure(self, x: Inst, block: int) -> int | None:
        if x.op == "OpLoad":
            place = self.m.defs[x.args[0]]
            if place.op == "OpAccessChain" and place.args[0] in self.once:
                path = [self.n.expr[self.of(a)] for a in place.args[1:]]
                if all(k[0] == "const" for k in path):
                    return self.extract(self.of(self.once[place.args[0]]), [str(k[1]) for k in path])
            at = self.of(x.args[0])
            if self.n.expr[at][0] not in ("variable", "place"):
                size = {"OpTypeVector": 4}.get(self.m.defs[x.type].op, 1)
                n = self.n.put(("memory", at, size))
                self.memory[n] = at
                return n
        return super().pure(x, block)


class Reader:
    def __init__(self, module: Module, setting: Setting):
        self.n, self.set = Numbers(), setting
        self.tables = {r.at: r.slot for r in setting.roots if r.kind == "Table"}
        self.last = max((r.at + r.words for r in setting.roots), default=ROOTS_AT)
        self.places = {w.at + i: (w, i) for w in setting.words for i in range(KINDS[w.kind])}
        self.walk = walk = Loads(module, self.n)
        walk.phi = {x.id: self.n.put(("phi", i)) for i, x in walk.phis}
        for _ in range(3):
            walk.round()
            walk.phi = walk.next_phis()
        walk.round()
        self.live = self.reachable()
        self.parts = self.used_parts()
        self.ends: dict[tuple[int, int, str], int] = {}
        self.unknown: list[str] = []
        self.run()

    @property
    def wanted(self) -> list[tuple[int, int, str, int]]:
        return [(slot, entry, kind, end) for (slot, entry, kind), end in sorted(self.ends.items())]

    def reachable(self) -> set[int]:
        """The expressions of the last round. Earlier rounds leave some behind that the module does not have."""
        todo = [*self.walk.phi.values(), *self.walk.value.values()]
        seen: set[int] = set()
        while todo:
            n = todo.pop()
            if n in seen:
                continue
            seen.add(n)
            k = self.key(n)
            if k[0] in ("const", "effect"):
                continue
            if k[0] == "phi":  # ("phi", block) before its sources are known
                todo.extend(v for _, v in (k[2] if len(k) > 2 else ()))
                continue
            args = k[1:2] if k[0] == "memory" else k[3:] if k[0].startswith(PLACED) else k[1:]
            todo.extend(a for a in args if isinstance(a, int) and not isinstance(a, bool))
        return seen

    # Shapes of expressions

    def key(self, n: int) -> tuple:
        return self.n.expr[n]

    def split(self, n: int) -> tuple[int | None, int]:
        """n = expression + literal."""
        k = self.key(n)
        if k[0] == "const":
            return None, k[1] - (1 << 64) if k[1] >= 1 << 63 else k[1]
        if k[0] == "OpIAdd":
            parts = [self.split(a) for a in k[2:]]
            rest = [x for x, _ in parts if x is not None]
            if len(rest) <= 1:
                return (rest[0] if rest else None), sum(c for _, c in parts)
        return n, 0

    def terms(self, n: int) -> list[int]:
        k = self.key(n)
        return [t for a in k[2:] for t in self.terms(a)] if k[0] == "OpIAdd" else [n]

    def bound(self, n: int) -> tuple[tuple, list[int]] | None:
        """Set and binding (or `push`) and the indices of a load from a buffer or from push data."""
        k = self.key(n)
        if k[0] != "load" or self.key(k[1])[0] != "place":
            return None
        base, *path = self.key(k[1])[1:]
        v = self.key(base)
        if v[:2] == ("variable", "PushConstant"):
            return ("push",), path
        if v[0] == "variable" and isinstance(v[3], tuple):
            place = dict(v[3])
            return (place.get("DescriptorSet"), place.get("Binding")), path
        return None

    def number(self, n: int) -> int | None:
        k = self.key(n)
        return k[1] if k[0] == "const" else None

    def word(self, n: int | None) -> tuple | None:
        """What a dword is: ("host", word), ("root", word), ("plan", slot, entry, kind, half), ("table", slot, entry, word),
        ("block", byte), ("heap", word), or None."""
        if n is None:
            return None
        found = self.bound(n)
        if found is not None:
            return self.bound_word(*found)
        if self.key(n)[0] != "memory":
            return None
        base, more = self.split(self.key(n)[1])
        if base is None:
            return None
        k = self.key(base)
        if k[0] == "OpUConvert":
            root, inner = self.split(k[-1])
            at = self.word(root)
            if at is not None and at[0] == "root" and at[1] in self.tables:
                return "table", self.tables[at[1]], (inner + more) // 32, (inner + more) % 32 // 4
        pair = self.halves(base)
        if pair is not None and self.word(pair[0]) == ("host", 0) and self.word(pair[1]) == ("host", 1):
            return "block", more
        if self.from_block(self.key(n)[1], (VIEW_HEAP,)):
            words = {t: self.split(self.key(t)[-1])[1] % 32 // 4 for t in self.terms(base) if self.key(t)[0] == "OpUConvert"}
            return ("heap", sum(words.values()) + more // 4) if words else None
        return None

    def bound_word(self, place: tuple, path: list[int]) -> tuple | None:
        at = [self.number(p) for p in path]
        if place == ("push",):
            if len(at) != 2 or at[1] is None:
                return None
            if at[1] < ROOTS_AT:
                return "host", at[1]
            if at[1] < self.last:
                return "root", at[1]
            if at[1] in self.places:
                w, half = self.places[at[1]]
                return "plan", w.slot, w.entry, w.kind, half
        elif place == DRAFT and not self.set.words and len(at) == 2 and at[1] is not None:
            code, half = divmod(at[1], 2)
            return "plan", code >> 14, code >> 3 & 0x7FF, CODES.get(code & 7, "Shape"), half
        elif place == UNIFORM and self.set.persistent is not None and len(at) == 3 and None not in at:
            byte = 16 * at[1] + 4 * at[2]
            return "table", self.set.persistent, byte // 32, byte % 32 // 4
        return None

    def halves(self, n: int | None) -> tuple[int, int] | None:
        """(low, high) of low | high << 32."""
        k = self.key(n) if n is not None else ("",)
        if k[0] != "OpBitwiseOr":
            return None
        low = high = None
        for a in k[2:]:
            part = self.key(a)
            if part[0] == "OpUConvert":
                low = part[-1]
            elif part[0] == "OpShiftLeftLogical" and self.key(part[2])[0] == "OpUConvert":
                high = self.key(part[2])[-1]
        return (low, high) if low is not None and high is not None else None

    def owner(self, n: int | None) -> tuple[int, int, str] | None:
        """(slot, entry, kind) whose card address `n` is."""
        pair = self.halves(n)
        if pair is None:
            return None
        low, high = self.word(pair[0]), self.word(pair[1])
        if low is None or high is None or low[:3] != high[:3]:
            return None
        if low[0] == "plan" and low[3] == high[3] and (low[4], high[4]) == (0, 1):
            return low[1:4]
        if low[0] == "table" and (low[3], high[3]) == (0, 1):
            return low[1], low[2], "Check"
        return None

    def from_block(self, n: int, bytes_: tuple[int, ...]) -> bool:
        """An address built on one of these in the host block."""
        for t in self.terms(n):
            pair = self.halves(t)
            low, high = (self.word(pair[0]), self.word(pair[1])) if pair is not None else (None, None)
            if low is not None and high is not None and low[0] == high[0] == "block":
                return low[1] in bytes_ and high[1] == low[1] + 4
        return False

    # The reads

    def note(self, slot: int, entry: int, kind: str, end: int = 0) -> None:
        self.ends[slot, entry, kind] = max(self.ends.get((slot, entry, kind), 0), end)

    def run(self) -> None:
        addresses: set[tuple[int, int, str]] = set()  # entries whose address words are read
        for n in sorted(self.live):
            self.look(n, addresses)
        for n, at in self.walk.memory.items():
            if n in self.live:
                self.load(n, at)
        for block in self.walk.effects:
            for effect in block:
                self.effect(effect)
        for slot, entry, kind in sorted(addresses - set(self.ends)):
            self.unknown.append(f"the address of root parameter {slot}, entry {entry} ({kind}) is used in a form that is not known")

    def look(self, n: int, addresses: set) -> None:
        found = self.bound(n)
        if found is None or found[0] not in (("push",), DRAFT, UNIFORM):
            return
        w = self.word(n)
        if found[0] == UNIFORM and w is None and len(found[1]) == 2 and self.number(found[1][1]) is not None:
            return  # a row of which single words are read
        if w is None:
            self.unknown.append(f"{found[0]} at {self.text(self.key(n)[1])}")
        elif w == ("host", NO_PLACE):
            self.unknown.append("a word that has no place in the plan")
        elif w[0] == "plan" and w[3] in ("Constant", "CardAddress"):
            addresses.add(w[1:4])
        elif w[0] == "plan" and w[3] == "Shape":
            self.unknown.append(f"the stride of root parameter {w[1]}, entry {w[2]}: the plan has no word for it")
        elif w[0] == "plan":
            self.note(*w[1:4])
        elif w[0] == "table" and w[3] not in RECORD_WORDS:
            self.unknown.append(f"word {w[3]} of a record")

    def load(self, n: int, at: int) -> None:
        w = self.word(n)
        if w is not None:
            if w[0] == "table" and w[3] not in RECORD_WORDS or w[0] == "heap" and w[1] not in RECORD_WORDS:
                self.unknown.append(f"word {w[-1]} of a record")
            return
        base, literal = self.split(at)
        whose = self.owner(base)
        if whose is not None and whose[2] in ("Constant", "Check") and literal >= 0:
            self.note(*whose, literal + 4 * max(self.parts.get(n, {self.key(n)[2] - 1})) + 4)
            return
        cards = [w for t in self.terms(at) if (w := self.owner(t)) is not None]
        if len(cards) == 1 and cards[0][2] == "CardAddress":
            self.note(*cards[0])
        elif not self.from_block(at, POINTERS):
            self.unknown.append(f"a load by address: {self.text(at)}")

    def effect(self, effect: tuple) -> None:
        """A store or an atomic by address may only go to the counters."""
        if not effect[0].startswith(("OpStore", "OpAtomic")) or not isinstance(effect[2], int):
            return
        k = self.key(effect[2])
        if k[0] in ("variable", "place", "OpImageTexelPointer"):
            return
        if not self.from_block(k[-1] if k[0] == "OpConvertUToPtr" else effect[2], POINTERS):
            self.unknown.append(f"{effect[0]} by address: {self.text(effect[2])}")

    def used_parts(self) -> dict[int, set[int]]:
        """Which words of a vector loaded by address are used."""
        parts: dict[int, set[int]] = {}
        for n in self.live:
            k = self.key(n)
            if k[0] == "part" and self.key(k[1])[0] == "memory":
                parts.setdefault(k[1], set()).add(int(k[2]))
        return parts

    def text(self, n: int | None, depth: int = 0) -> str:
        k = self.key(n) if n is not None else ("0",)
        if depth > 4:
            return "..."
        return f"{k[0]}({', '.join(self.text(a, depth + 1) if isinstance(a, int) and k[0] not in ('const', 'effect') else str(a)[:80] for a in k[1:])})"


sys.setrecursionlimit(max(sys.getrecursionlimit(), 100000))
