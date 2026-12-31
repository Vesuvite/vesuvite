"""Writes a bound shader again with every access to the binding interface as a call of a `li_` function.

The functions are in replacement_interface.hlsli (README.md lists them). Whatever this file does not know is an error
with file and line: no access is passed over."""

from __future__ import annotations

import re
from collections import Counter
from math import lcm

from hlsl import HlslError, Node
from names import RAW_TYPES, Func, Program, Sym, Unit, children
from values import (
    LISTS, NAMED, START, STARTS, STRIDES, Key, Pair, Root, Values, View, bare, infer_roles, is_call, is_heap, register,
    walk,
)  # fmt: skip

STRIDE_MASK = 0x3FFFFFFF
STRUCTURE_MARK = 0x80
LOADS = {"Load": "", "Load2": "2", "Load3": "3", "Load4": "4"}
ATOMICS = ("InterlockedAdd", "InterlockedMax")  # what the shaders use, and the includes have
STORES = {"Store": "", "Store2": "2", "Store3": "3", "Store4": "4"}
class Host:
    """What the files beside a shader say: host words (dword -> words of its line), structure views (view -> root
    parameter and dword), and the table entries the title reads 16-bit halves through (root parameter, byte)."""

    __slots__ = ("words", "structures", "halves", "first_word", "pixel")

    def __init__(self, words=None, structures=None, halves=frozenset(), first_word=4):
        self.words, self.structures, self.halves = words or {}, structures or {}, halves
        self.first_word = first_word  # the dword of root parameter 0
        self.pixel = first_word == 8

    def defines(self) -> list[str]:
        """Where today's host puts its words. Only the include for today's interface reads these."""
        out = []
        for at, words in sorted(self.words.items()):
            if words[0] == "group-base":
                out.append(f"#define LI_GROUP_BASE_WORD {at}")
            elif words[0] == "quad-mask":
                out.append(f"#define LI_QUAD_MASK_WORD {at}")
            elif words[0] == "view-address":
                out.append(f"#define LI_STRUCTURE_ADDRESS_{words[1]}_{words[2]} {at}")
        return out


class Rewriter:
    def __init__(self, program: Program, host: "Host"):
        self.p, self.host = program, host
        self.v = Values(program)
        infer_roles(self.v)
        self.census: Counter = Counter()
        self.unit: Unit = program.units[0]
        self.uses: Counter = Counter()
        self.literal: frozenset[Sym] = frozenset()  # parameters that are literals in the variant being written
        self.func: Func | None = None
        self.wanted: dict[Func, set[frozenset[Sym]]] = {}
        self.helpers = self.v.helpers
        self.needs = self.literal_needs()

    # Errors and small helpers

    def fail(self, message: str, n) -> HlslError:
        return self.unit.parser.error(message, n.s)

    def raw_text(self, n: Node) -> str:
        return self.unit.text[n.s : n.e]

    def count(self, what: str) -> None:
        self.census[what] += 1

    @staticmethod
    def make(type_text: str) -> str:
        return "li_" + re.sub(r"\W+", "_", type_text).strip("_")

    # Literal offsets given through parameters

    def literal_needs(self) -> dict[Func, dict[Sym, int]]:
        """Per function the parameters that, when literal, make an offset into a view literal, each with the number it must be a
        multiple of for that."""
        needs: dict[Func, dict[Sym, int]] = {f: {} for f in self.p.funcs.values()}
        changed = True
        while changed:
            changed = False
            for f in needs:
                if f.body is None or f.macro is not None:
                    continue
                for n in walk(f.body):
                    if n.k != "call":
                        continue
                    at = []
                    if n.a.k == "mem" and n.a.b in LOADS and self.raw_type(n.a.a):
                        at = [(n.b[0], 1)]
                    elif n.a.k == "id" and n.a.a in self.p.funcs:
                        g = self.p.funcs[n.a.a]
                        at = [(x, needs[g][p]) for p, x in zip(g.params, n.b) if p in needs[g]]
                    for x, unit in at:
                        o = self.v.offset(x)
                        if o is None or not all(s.owner is f for s in o.terms):
                            continue
                        for s, scale in o.terms.items():
                            own = lcm(o.units.get(s, 1), (scale / unit).denominator, needs[f].get(s, 1))
                            if needs[f].get(s) != own:
                                needs[f][s] = own
                                changed = True
        return needs

    def literal_text(self, n: Node, start: int) -> str | None:
        """The text of the literal that `n` is past the view's start (`start` 1) or past 0, if it is one."""
        o = self.v.offset(n)
        if o is None or o.start != start or not set(o.terms) <= self.literal:
            return None
        if any(x.denominator != 1 for x in o.terms.values()):
            return None
        parts = [s.name if x == 1 else f"{s.name} * {x}u" for s, x in o.terms.items()]
        if o.number or not parts:
            parts.append(f"{o.number & 0xFFFFFFFF}u")
        self.uses.update(o.terms.keys())
        return " + ".join(parts)

    def variant(self, f: Func, args: list[Node]) -> frozenset[Sym]:
        own = self.needs.get(self.func, {})
        given = set()
        for p, x in zip(f.params, args):
            unit = self.needs[f].get(p)
            o = self.v.offset(x) if unit is not None else None
            if o is None or o.start != 0 or not set(o.terms) <= self.literal or o.number % unit:
                continue
            # A literal parameter of this function is a multiple of what `needs` says, which the call to it was asked for.
            if all((scale * own.get(s, 1) / unit).denominator == 1 for s, scale in o.terms.items()):
                given.add(p)
        return frozenset(given)

    @staticmethod
    def variant_name(f: Func, mask: frozenset[Sym]) -> str:
        return f.name if not mask else f"{f.name}_lit_" + "_".join(p.name for p in f.params if p in mask)

    # Views

    def raw_type(self, n: Node) -> str:
        """`ByteAddressBuffer` or `RWByteAddressBuffer` for an expression of that type that is a view, else ''."""
        t = self.p.type_of(n)
        if t is None or t.name not in RAW_TYPES:
            return ""
        b = bare(n)
        return "" if b.k == "id" and register(b.c) else t.name

    def view(self, n: Node) -> str:
        """The text of an expression that names a view."""
        inner = bare(n)
        k = inner.k
        if k == "num" and self.v.number(inner) == 0:
            self.count("no view")
            return "li_no_view()"
        if k == "id" and inner.c is not None and inner.c.role is not None:
            self.uses[inner.c] += 1
            return inner.a
        if k == "mem" and inner.c is not None and inner.c.role is not None:
            return self.splice(inner)
        if k == "mem" and isinstance(self.v.role(inner.a), Pair) and inner.b == "x":
            return f"{self.pair(inner.a)}.view"
        if k == "idx":
            if is_heap(inner.a):
                return self.heap_index(inner.b)
            if self.v.shared_element(inner):
                self.count("view in group-shared memory")
                return f"li_unpack({self.splice(inner)})"
            if self.v.role(inner.a) is not None:
                return self.splice(inner)
        if k == "tern":
            return f"li_select({self.out(inner.a)}, {self.view(inner.b)}, {self.view(inner.c)})"
        if k == "call":
            text = self.view_call(inner)
            if text is not None:
                return text
        raise self.fail(f"not known as a view: {self.raw_text(n)[:120]}", n)

    def heap_index(self, n: Node) -> str:
        """The view at `ResourceDescriptorHeap[n]`."""
        if isinstance(self.v.role(n), View):
            return self.view(n)
        if self.v.role(n) is None and self.tested_structure(n):
            self.count("view heap: index the shader tested")
            return f"li_heap_tested({self.out(n)})"
        raise self.fail(f"a heap index that is not known as a view: {self.raw_text(n)[:120]}", n)

    def tested_structure(self, n: Node) -> bool:
        """`n` is a name that `shows_structure` was asked about."""
        n = bare(n)
        return n.k == "id" and n.c is not None and n.c.fixed and any(
            bare(c.b[0]).k == "id" and bare(c.b[0]).c is n.c
            for f in self.p.funcs.values()
            if len(f.returns) == 1 and self.structure_test(f.returns[0]) is not None
            for c, _ in f.calls
        )  # fmt: skip

    def view_call(self, n: Node) -> str | None:
        at = self.v.entry_address(n)
        if at is not None:
            return f"li_entry({self.table_place(n, at)})"
        key = self.v.entry_key(n)
        if key is not None:
            self.uses[key] += 1
            return f"li_entry_by_key({key.name})"
        if n.a.k == "mem":
            return None
        name = n.a.a
        if name == "min" and len(n.b) == 2:
            if self.v.named(n.b[1], "TITLE_LIMIT"):
                self.count("view heap: computed index")
                return f"li_heap({self.out(n.b[0])})"
            if self.v.named(n.b[1], "NULL_SLOT"):
                e = self.v.const_entry(n)
                if e is not None:
                    self.count("constant view")
                    return f"li_const_view({self.view(e)})"
                return f"li_view({self.view(n.b[0])})"
            return None
        if name == "NonUniformResourceIndex":
            self.count("view differs between lanes")
            return f"li_nonuniform({self.view(n.b[0])})"
        if name == "WaveReadLaneFirst":
            return f"li_first({self.view(n.b[0])})"
        if name in self.helpers and self.helpers[name][0] in RAW_TYPES:
            text = self.view(n.b[0])
            if self.helpers[name][1]:
                self.count("view differs between lanes")
                text = f"li_nonuniform({text})"
            return text
        f = self.p.funcs.get(name)
        return self.user_call(n, f) if f is not None and isinstance(f.role, View) else None

    def table_place(self, n: Node, at: Node) -> str:
        """`root parameter, byte` of the entry at the address `at`."""
        terms = self.v.sum_terms(at)
        tables = [t for t in terms if self.v.is_table(t)]
        if len(tables) != 1:
            raise self.fail(f"a table entry whose table is not known: {self.raw_text(n)[:160]}", n)
        rest = [t for t in terms if t is not tables[0]]
        for t in rest:
            if not self.v.movable(t):
                raise self.fail(f"a table entry with a value that changes: {self.raw_text(n)[:160]}", n)
        numbers = [self.v.number(t) for t in rest]
        parts = [self.out(t) for t, x in zip(rest, numbers) if x is None]
        fixed = sum(x for x in numbers if x is not None)
        if fixed or not parts:
            parts.append(f"{fixed}u")
        known = all(x is not None or self.v.offset(t) is not None for t, x in zip(rest, numbers))
        self.count(f"table entry: {'literal' if known else 'computed'} offset")
        return f"{self.root(tables[0])}, {' + '.join(parts)}"

    def root(self, n: Node) -> str:
        """The number of the root parameter that holds the table `n`."""
        word = self.v.user_word(self.v.chase(n))
        if word is not None:
            if word in self.host.words or word < self.host.first_word:
                raise self.fail(f"a table in the host's dword {word}", n)
            return f"{word - self.host.first_word}u"
        x = bare(n)
        if x.k == "tern":
            return f"({self.out(x.a)} ? {self.root(x.b)} : {self.root(x.c)})"
        if x.k == "id" and x.c is not None and isinstance(x.c.role, Root):
            self.uses[x.c] += 1
            return x.a
        if x.k == "call" and x.a.k == "id" and x.a.a in self.p.funcs:
            return self.user_call(x, self.p.funcs[x.a.a])
        raise self.fail(f"not known as a table: {self.raw_text(n)[:120]}", n)

    def pair(self, n: Node) -> str:
        inner = bare(n)
        if is_call(inner, "uint2", 2):
            self.count("view and place in one uint2")
            return f"li_place({self.view(inner.b[0])}, {self.out(inner.b[1])})"
        if inner.k == "id" and inner.c is not None:
            self.uses[inner.c] += 1
            return inner.a
        if inner.k == "call" and inner.a.k == "id" and inner.a.a in self.p.funcs:
            return self.user_call(inner, self.p.funcs[inner.a.a])
        raise self.fail(f"not known as a view with a place: {self.raw_text(n)[:120]}", n)

    def user_call(self, n: Node, f: Func) -> str:
        mask = self.variant(f, n.b) if f.macro is None else frozenset()
        self.wanted.setdefault(f, set()).add(mask)
        args = []
        for p, x in zip(f.params, n.b):
            args.append(self.given(p, x))
        return f"{self.variant_name(f, mask)}({', '.join(args)})"

    def given(self, s: Sym, x: Node) -> str:
        """`x` as a value for `s`."""
        if isinstance(s.role, View):
            return self.lanes(s.role, x)
        if isinstance(s.role, Pair):
            return self.pair(x)
        if isinstance(s.role, Key):
            return self.key(x)
        if isinstance(s.role, Root):
            return self.root(x)
        return self.typed(s.type.text if s.type is not None else "", x)

    def key(self, x: Node) -> str:
        end = self.v.chase(x)
        if end.k == "id" and end.c is not None and isinstance(end.c.role, Key):
            self.uses[end.c] += 1
            return end.a
        at = self.v.listed_address(x)
        if at is None:
            raise self.fail(f"not known as the place of a table entry: {self.raw_text(x)[:120]}", x)
        return f"li_entry_key({self.table_place(x, at)})"

    def lanes(self, role: View, x: Node) -> str:
        text = self.view(x)
        own = self.v.role(x)
        return f"li_nonuniform({text})" if role.lanes and not (isinstance(own, View) and own.lanes) else text

    def typed(self, type_text: str, x: Node) -> str:
        """`x` where a value of `type_text` is wanted: only there `ResourceDescriptorHeap[i]` has a type."""
        inner = bare(x)
        if inner.k != "idx" or not is_heap(inner.a):
            return self.out(x)
        self.count(f"view as {type_text}")
        return f"{self.make(type_text)}({self.halved(inner.b, self.heap_index(inner.b))})"

    def halved(self, n: Node, text: str) -> str:
        """The unsigned twin of a typed buffer view, where the title moves 16-bit halves through it."""
        if not self.host.halves:
            return text
        x = self.v.chase(n)
        x = self.v.chase(x.b[0]) if is_call(x, "min", 2) else x
        given = {}
        while x.k == "call" and x.a.k == "id" and x.a.a in self.p.funcs:
            f = self.p.funcs[x.a.a]
            given = {p: self.resolved(a, given) for p, a in zip(f.params, x.b)}
            x = self.v.chase(f.returns[0])
        at = self.v.entry_address(x)
        if at is None:
            return text
        terms = [self.resolved(t, given) for t in self.v.sum_terms(at)]
        words = [w for t in terms if (w := self.v.user_word(self.v.chase(t))) is not None]
        offset = sum(self.v.number(t) or 0 for t in terms)
        if len(words) == 1 and (words[0] - self.host.first_word, offset) in self.host.halves:
            self.count("typed buffer of 16-bit halves")
            return f"li_half({text})"
        return text

    def resolved(self, n: Node, given: dict) -> Node:
        x = self.v.chase(n)
        return given.get(x.c, x) if x.k == "id" and x.c is not None else x

    # Numbers

    def out(self, n: Node) -> str:
        """The text of an expression that is no view."""
        k = n.k
        if k in ("num", "str"):
            return self.raw_text(n)
        if k == "id":
            return self.name(n)
        if k in ("call", "mem", "idx"):
            word = self.user(n)
            if word is not None:
                return word
        if k == "call":
            return self.call(n)
        if k == "bin":
            text = self.special_binary(n)
            if text is not None:
                return text
        if k == "tern":
            text = self.special_choice(n)
            if text is not None:
                return text
        if k == "mem" and n.b in "xy" and isinstance(self.v.role(n.a), Pair):
            return f"{self.pair(n.a)}.at" if n.b == "y" else self.wrong(n)
        if k == "asg":
            return f"{self.target(n.b)} {n.a} {self.assigned(n)}"
        if k == "mem" and n.c is not None and n.c.role is not None:
            return self.wrong(n)
        return self.splice(n)

    def wrong(self, n: Node) -> str:
        raise self.fail(f"a view used as a number: {self.raw_text(n)[:120]}", n)

    def target(self, n: Node) -> str:
        if n.k == "id" and n.c is not None:
            self.uses[n.c] += 1
            return n.a
        return self.splice(n)

    def assigned(self, n: Node) -> str:
        s = n.b.c if n.b.k in ("id", "mem") else None
        if s is not None and isinstance(s, Sym):
            return self.given(s, n.c)
        if n.b.k == "idx" and self.v.shared_element(n.b):
            return f"li_pack({self.view(n.c)})"
        if n.b.k == "idx" and isinstance(self.v.role(n.b), View):
            return self.view(n.c)
        return self.out(n.c)

    def name(self, n: Node) -> str:
        s = n.c
        if n.a in NAMED or is_heap(n) or n.a == "SamplerDescriptorHeap":
            raise self.fail(f"{n.a} in a form that is not known", n)
        if s is None:
            return n.a
        if s.role is not None:
            return self.wrong(n)
        self.uses[s] += 1
        r = register(s)
        if r:
            t = s.type.name
            if t in ("SamplerState", "SamplerComparisonState"):
                self.count("sampler")
                return f"li_sampler({n.a})" if t == "SamplerState" else f"li_sampler_comparison({n.a})"
            if t == "RaytracingAccelerationStructure":
                self.count("ray structure: declared view")
                return f"li_scene({n.a})"
            if r in ("u248", "u249", "u250", "u251"):
                return n.a
            raise self.fail(f"{n.a} ({r}) in a form that is not known", n)
        return n.a

    def user(self, n: Node) -> str | None:
        """User-data dwords, one by one: `asuint(m0[1]).y`, `ud[1].y`, `v.y` with `v = asuint(m0[1])`."""
        floats, x = None, n
        while x.k in ("par", "call"):
            if x.k == "call":
                if x.a.k != "id" or x.a.a not in ("asuint", "asfloat") or len(x.b) != 1:
                    return None
                floats = x.a.a == "asfloat" if floats is None else floats
                x = x.b[0]
            else:
                x = x.a
        part = ""
        if x.k == "mem" and x.c is None:
            part, x = x.b, x.a
        row = self.v.user_row(x)
        if row is None:
            return None
        if not part or not set(part) <= set("xyzw"):
            raise self.fail(f"a whole row of user data: {self.raw_text(n)[:80]}", n)
        if floats is None:
            t = self.p.type_of(x)
            floats = t is not None and t.name.startswith("float")
        words = [self.word(4 * row + "xyzw".index(c), n) for c in part]
        text = words[0] if len(words) == 1 else f"uint{len(words)}({', '.join(words)})"
        return f"asfloat({text})" if floats else text

    def word(self, index: int, n: Node) -> str:
        words = self.host.words.get(index)
        kind = words[0] if words else ""
        if not words:
            self.count("user data: title's word")
            return f"li_user({index}u)"
        if kind in ("group-base", "quad-mask"):
            self.count(f"user data: {kind}")
            return f"li_{kind.replace('-', '_')}()"
        if kind in ("view-address", "view-address-hi"):
            low = index if kind == "view-address" else index - 1
            if self.host.words.get(low) == ["view-address", *words[1:]]:
                self.count("user data: title address of a ray structure")
                return f"li_structure_address({words[1]}, {words[2]}).{'x' if low == index else 'y'}"
        raise self.fail(f"reads the host word {kind} (dword {index})", n)

    def special_binary(self, n: Node) -> str | None:
        if n.a == "&":
            for a, b in ((n.b, n.c), (n.c, n.b)):
                v = self.v.stride_view(a)
                if v is not None and self.v.number(b) == STRIDE_MASK:
                    self.count("stride of a view")
                    return f"li_stride({self.view(v)})"
        slot = self.structure_test(n)
        if slot is not None:
            self.count("does a view show a ray structure")
            return f"li_shows_structure({self.out(slot)})"
        if n.a in ("==", "!=") and (self.v.is_view(n.b) or self.v.is_view(n.c)):
            text = f"li_same({self.view(n.b)}, {self.view(n.c)})"
            return text if n.a == "==" else f"!{text}"
        return None

    def structure_test(self, n: Node) -> Node | None:
        """The slot of `slot < TITLE_LIMIT && view_shifts.Load(slot * 4) == 0x80`."""
        n = bare(n)
        if n.k != "bin" or n.a != "&&":
            return None
        a, b = bare(n.b), bare(n.c)
        if not (a.k == "bin" and a.a == "<" and self.v.named(a.c, "TITLE_LIMIT") and b.k == "bin" and b.a == "=="):
            return None
        at = self.v.buffer_load(b.b, STARTS)
        if at is None or self.v.number(b.c) != STRUCTURE_MARK:
            return None
        x, slot = self.v.dwords(at), bare(a.b)
        same = x.k == "bin" and x.a == "*" and self.v.number(x.c) == 4 and bare(x.b).k == slot.k == "id"
        return a.b if same and bare(x.b).c is slot.c else None

    def special_choice(self, n: Node) -> str | None:
        """What `placed(e)` chooses: where a constant view starts, or the place of an offset in it."""
        e = self.v.placed(n.a)
        if e is None:
            return None
        o, other = self.v.offset(n.b), self.v.offset(n.c)
        if o is not None and other is not None and o.same(START):
            if other.plain and other.number == 0:
                return f"li_const_start({self.view(e)})"
            if other.same(START):
                return f"li_any_start({self.view(e)})"
        inside = self.v.chase(n.b)
        if is_call(inside, "min", 2):
            total = bare(inside.b[0])
            if total.k == "bin" and total.a == "+" and self.v.same_value(total.c, n.c):
                if START.same(self.v.offset(total.b)):
                    return f"li_const_place({self.view(e)}, {self.out(n.c)})"
        raise self.fail(f"a choice on a placed constant view: {self.raw_text(n)[:120]}", n)

    def call(self, n: Node) -> str:
        v = self.v.start_view(n)
        if v is not None:
            self.count("start of a view")
            return f"li_start({self.view(v)})"
        if n.a.k == "mem":
            return self.method(n)
        name = n.a.a
        if name in self.helpers:
            type_text, lanes = self.helpers[name]
            if type_text in RAW_TYPES:
                raise self.fail(f"a raw buffer used as a value: {self.raw_text(n)[:120]}", n)
            self.count(f"view as {type_text}")
            text = self.view(n.b[0]) if self.v.role(n.b[0]) is not None else self.heap_index(n.b[0])
            return f"{self.make(type_text)}({f'li_nonuniform({text})' if lanes else text})"
        f = self.p.funcs.get(name)
        if f is not None:
            if f.role is not None:
                raise self.fail(f"a view used as a number: {self.raw_text(n)[:120]}", n)
            return self.user_call(n, f)
        if name in ("NonUniformResourceIndex",):
            raise self.fail(f"NonUniformResourceIndex of something that is no view: {self.raw_text(n)[:120]}", n)
        if self.v.role(n) is not None:
            return self.wrong(n)
        return self.splice(n)

    def method(self, n: Node) -> str:
        obj, name = n.a.a, n.a.b
        inner = bare(obj)
        r = register(inner.c) if inner.k == "id" else ""
        if r in ("u252", "u254") or self.instances(inner):
            return self.positions(n, inner, r, name)
        if r in (LISTS, STARTS, STRIDES):
            raise self.fail(f"a load of {inner.a} in a form that is not known: {self.raw_text(n)[:160]}", n)
        raw = self.raw_type(obj)
        if not raw:
            return self.splice(n)
        if n.c not in ("", "uint"):
            raise self.fail(f"{name}<{n.c}> of a raw buffer", n)
        prefix = "li_rw_" if raw == "RWByteAddressBuffer" else "li_"
        kind = "read-write buffer" if prefix == "li_rw_" else "buffer"
        if name in LOADS and len(n.b) == 1:
            role = self.v.role(obj)
            o = self.v.offset(n.b[0])
            const = isinstance(role, View) and role.const and not (o is not None and o.listed)
            kind = "constants" if const else kind
            literal = self.literal_text(n.b[0], 1)
            if literal is None or prefix == "li_rw_":
                if prefix == "li_" and self.literal_text(n.b[0], 0) is not None:
                    kind += ", start not added"
                self.count(f"{kind}: load at a {'computed' if literal is None else 'literal'} offset")
                return f"{prefix}load{LOADS[name]}({self.view(obj)}, {self.out(n.b[0])})"
            self.count(f"{kind}: load at a literal offset")
            call = "li_const_literal" if const else "li_load_literal"
            return f"{call}{LOADS[name]}({self.view(obj)}, {self.out(n.b[0])}, {literal})"
        if name in STORES and len(n.b) == 2 and prefix == "li_rw_":
            self.count(f"{kind}: store")
            return f"li_rw_store{STORES[name]}({self.view(obj)}, {self.out(n.b[0])}, {self.out(n.b[1])})"
        if name in ATOMICS and prefix == "li_rw_":
            self.count(f"{kind}: atomic {name[11:]}")
            args = ", ".join(self.out(x) for x in n.b)
            return f"li_rw_{name}({self.view(obj)}, {args})"
        raise self.fail(f"{raw}.{name} is not known", n)

    def instances(self, n: Node) -> bool:
        """`rt_instances<k>`, also through a macro parameter that always gets one."""
        if n.k != "id" or n.c is None:
            return False
        if register(n.c) in ("u248", "u249", "u250", "u251"):
            return True
        owner = n.c.owner
        if n.c.kind != "param" or owner is None or owner.macro is None or not owner.calls:
            return False
        return all(self.instances(bare(c.b[n.c.index])) for c, _ in owner.calls)

    def positions(self, n: Node, obj: Node, r: str, name: str) -> str:
        """The host's copies of triangle positions, their instance arrays and the counters."""
        self.uses[obj.c] += 1
        args = ", ".join(self.out(x) for x in n.b)
        if r == "u254" and name in ("Load", "Load2", "Load3"):
            self.count("ray tracing: triangle positions")
            return f"li_positions_load{LOADS[name]}({args})"
        if r == "u252" and name == "InterlockedAdd":
            self.count("ray tracing: counters")
            return f"li_counts_add({args})"
        if r not in ("u252", "u254") and name == "Load":
            self.count("ray tracing: instance arrays")
            return f"li_instances_load({obj.a}, {args})"
        raise self.fail(f"{obj.a}.{name} is not known", n)

    # Text with the parts put in

    def splice(self, n: Node) -> str:
        """The text of `n` with its direct parts written again."""
        text, at, out = self.unit.text, n.s, []
        if n.k == "init":
            return self.braces(n, None)
        for x in children(n):
            if n.k == "call" and x is n.a and x.k == "id":
                continue
            if n.k == "asg" and x is n.b:
                new = self.target(x)
            else:
                new = self.part(n, x)
            out += (text[at : x.s], new)
            at = x.e
        out.append(text[at : n.e])
        return "".join(out)

    def part(self, n: Node, x: Node) -> str:
        if n.k in ("mem", "idx") and x is n.a:
            if x.k == "id" and x.c is not None and (n.c is not None or x.c.role is not None or n.k == "idx"):
                if not register(x.c):
                    self.uses[x.c] += 1
                    return x.a
            if x.k == "mem" and x.c is not None:
                return self.splice(x)
        return self.out(x)

    def braces(self, n: Node, type_name: str | None) -> str:
        fields = list(self.p.structs[type_name].values()) if type_name in self.p.structs else []
        text, at, out = self.unit.text, n.s, []
        for i, x in enumerate(n.a):
            if x.k == "init":
                new = self.braces(x, None)
            else:
                new = self.given(fields[i], x) if i < len(fields) else self.out(x)
            out += (text[at : x.s], new)
            at = x.e
        out.append(text[at : n.e])
        return "".join(out)
