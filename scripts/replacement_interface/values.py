"""What an expression of a bound shader is: a view, an offset into one, a user-data word."""

from __future__ import annotations

from fractions import Fraction
from math import lcm

from hlsl import Node
from names import RAW_TYPES, Func, Program, Sym, children

LISTS, STARTS, STRIDES = "t252", "t253", "t255"
NAMED = ("NULL_SLOT", "TITLE_LIMIT", "HEAP_VIEW_SLOT")
BIGGEST_OFFSET = 0x7FFFFFC0  # the clamp the translation puts on every byte offset
SLOT_BOUND = 2097151  # the clamp on an index of the start and stride lists
SCALAR = ("uint", "int")
BITS = ("asuint", "asfloat", "asint")


class View:
    """The role of an expression that names a view. `const`: read as constants. `lanes`: may differ between lanes."""

    __slots__ = ("const", "lanes")

    def __init__(self, const: bool = False, lanes: bool = False):
        self.const, self.lanes = const, lanes

    def __eq__(self, other) -> bool:
        return isinstance(other, View) and (self.const, self.lanes) == (other.const, other.lanes)

    def join(self, other: "View | None") -> "View":
        return self if other is None else View(self.const and other.const, self.lanes or other.lanes)


class Pair:
    """The role of a uint2 that holds a view in x and a number in y."""

    __slots__ = ("view",)

    def __init__(self, view: View):
        self.view = view

    def __eq__(self, other) -> bool:
        return isinstance(other, Pair) and self.view == other.view

    def join(self, other: "Pair | None") -> "Pair":
        return self if other is None else Pair(self.view.join(other.view))


class Key:
    """The role of a parameter that says where a table entry is listed: `((table + offset) >> 5) << 2`."""

    def __eq__(self, other) -> bool:
        return isinstance(other, Key)


class Root:
    """The role of a name that holds a table: the number of its root parameter, a literal once all is inlined."""

    def __eq__(self, other) -> bool:
        return isinstance(other, Root)


class Offset:
    """number + parameters * scales + start * (the bytes the view starts inside its descriptor)."""

    __slots__ = ("number", "terms", "start", "listed", "units")

    def __init__(self, number=0, terms=None, start=Fraction(0), listed=False, units=None):
        self.number, self.terms, self.start = number, terms or {}, Fraction(start)
        self.listed = listed  # the start is one a raw buffer view can have, not only that of constants
        self.units = units or {}  # parameter -> what it must be a multiple of, so that no shift to the right lost a bit

    @property
    def plain(self) -> bool:
        return not self.terms and self.start == 0

    def plus(self, o: "Offset") -> "Offset":
        terms = dict(self.terms)
        for s, scale in o.terms.items():
            terms[s] = terms.get(s, Fraction(0)) + scale
        units = {s: lcm(self.units.get(s, 1), o.units.get(s, 1)) for s in terms}
        return Offset(self.number + o.number, terms, self.start + o.start, self.listed or o.listed, units)

    def times(self, scale: Fraction) -> "Offset | None":
        number = self.number * scale
        if number.denominator != 1:
            return None
        terms = {s: x * scale for s, x in self.terms.items()}
        units = {s: lcm(self.units.get(s, 1), x.denominator) for s, x in terms.items()}
        return Offset(int(number), terms, self.start * scale, self.listed, units)

    def same(self, o: "Offset | None") -> bool:
        return o is not None and (self.number, self.terms, self.start) == (o.number, o.terms, o.start)


START = Offset(0, None, 1)
LISTED_START = Offset(0, None, 1, True)


def bare(n: Node) -> Node:
    """Without parentheses and without asuint/asfloat, which keep the bits."""
    while True:
        if n.k == "par":
            n = n.a
        elif n.k == "call" and n.a.k == "id" and n.a.a in BITS and len(n.b) == 1:
            n = n.b[0]
        elif n.k == "cast" and n.a.text == "uint":
            n = n.b
        else:
            return n


def register(s: Sym | None) -> str:
    """`t252` of a global with `register(t252, space1)`."""
    if s is None or not s.register:
        return ""
    return s.register.split("(")[1].split(",")[0].split(")")[0].strip()


def is_heap(n: Node) -> bool:
    return n.k == "id" and n.a == "ResourceDescriptorHeap"


def is_call(n: Node, name: str, count: int) -> bool:
    return n.k == "call" and n.a.k == "id" and n.a.a == name and len(n.b) == count


class Values:
    def __init__(self, program: Program):
        self.p = program
        self._offsets: dict[Sym, Offset | None] = {}
        self._busy: set = set()
        self.helpers = {f.name: h for f in program.funcs.values() if (h := self.heap_helper(f))}

    def heap_helper(self, f: Func) -> tuple[str, bool] | None:
        """(type, per lane) of `T f(uint i) { T r = ResourceDescriptorHeap[i]; return r; }`."""
        if f.body is None or f.macro is not None or len(f.params) != 1 or len(f.returns) != 1:
            return None
        items = f.body.a
        if len(items) == 2 and items[0].k == "decl" and len(items[0].a) == 1:
            value, name = items[0].a[0].init, bare(f.returns[0])
            if name.k != "id" or name.c is not items[0].a[0].sym:
                return None
        elif len(items) == 1:
            value = f.returns[0]
        else:
            return None
        if value is None or value.k != "idx" or not is_heap(value.a):
            return None
        at, lanes = value.b, False
        if is_call(at, "NonUniformResourceIndex", 1):
            at, lanes = at.b[0], True
        return (f.type.text, lanes) if at.k == "id" and at.c is f.params[0] else None

    def chase(self, n: Node) -> Node:
        """The expression behind names that keep one value. Stops at the names of view_heap_layout.hlsli."""
        n = bare(n)
        while n.k == "id" and n.c is not None and n.a not in NAMED:
            s = n.c
            if s.kind == "macro":
                n = bare(s.values[0][0])
            elif s.fixed and s.kind != "param" and not s.decl.dims:
                n = bare(s.decl.init)
            else:
                break
        return n

    def number(self, n: Node) -> int | None:
        v = self.offset(n)
        return v.number if v is not None and v.plain else None

    def named(self, n: Node, name: str) -> bool:
        n = self.chase(n)
        return n.k == "id" and n.a == name

    def buffer_load(self, n: Node, which: str) -> Node | None:
        """The offset of `LIST.Load(offset)` for the global buffer at register `which`."""
        n = bare(n)
        if n.k == "call" and n.a.k == "mem" and n.a.b == "Load" and n.a.a.k == "id" and len(n.b) == 1:
            if register(n.a.a.c) == which and n.c in ("", "uint"):
                return n.b[0]
        return None

    # Views

    def role(self, n: Node) -> View | Pair | None:
        n = bare(n)
        k = n.k
        if k == "id":
            return n.c.role if n.c is not None else None
        if k == "mem":
            if n.c is not None:
                return n.c.role
            inner = self.role(n.a)
            return inner.view if isinstance(inner, Pair) and n.b == "x" else None
        if k == "idx":
            if is_heap(n.a):
                return self.role(n.b)
            if self.shared_element(n):
                return View()
            r = self.role(n.a)
            return r if isinstance(r, View) else None
        if k == "tern":
            a, b = self.role(n.b), self.role(n.c)
            return a.join(b) if a is not None else b
        if k != "call":
            return None
        if n.a.k == "mem":
            return View() if self.buffer_load(n, LISTS) is not None else None
        name = n.a.a
        if name == "min" and len(n.b) == 2:
            if self.named(n.b[1], "TITLE_LIMIT"):
                return View()
            if self.named(n.b[1], "NULL_SLOT"):
                return View(const=True) if self.const_entry(n) is not None else self.role(n.b[0])
            return None
        if name == "NonUniformResourceIndex":
            r = self.role(n.b[0])
            return View(r.const, True) if isinstance(r, View) else None
        if name == "WaveReadLaneFirst":
            r = self.role(n.b[0])
            return View(r.const) if isinstance(r, View) else None
        if name == "uint2" and len(n.b) == 2:
            r = self.role(n.b[0])
            return Pair(r) if isinstance(r, View) else None
        if name in self.helpers:
            type_text, lanes = self.helpers[name]
            r = self.role(n.b[0]) if type_text in RAW_TYPES else None
            return View(r.const, r.lanes or lanes) if isinstance(r, View) else None
        f = self.p.funcs.get(name)
        return f.role if f is not None else None

    def shared_element(self, n: Node) -> bool:
        """`a[7]` of a group-shared uint array whose element 7 only ever holds views."""
        s = n.a.c if n.k == "idx" and n.a.k == "id" else None
        if s is None or s.type is None or "groupshared" not in s.type.mods:
            return False
        i = self.number(n.b)
        stored = s.elements.get(i) if i is not None else None
        return bool(stored) and all(self.is_view(x) for x in stored)

    def is_view(self, n: Node) -> bool:
        return isinstance(self.role(n), View)

    def placed(self, n: Node) -> Node | None:
        """The entry e of `(e >> 31) != 0`, true for constants the list entry itself places."""
        n = self.chase(n)
        if n.k == "bin" and n.a == "!=" and self.number(n.c) == 0:
            x = self.chase(n.b)
            if x.k == "bin" and x.a == ">>" and self.number(x.c) == 31 and self.is_view(x.b):
                return x.b
        return None

    def same_view(self, a: Node, b: Node) -> bool:
        """Both are the same name, or the same field of the same name."""
        a, b = bare(a), bare(b)
        if a.k != b.k:
            return False
        if a.k == "id":
            return a.c is not None and a.c is b.c and not a.c.written
        return a.k == "mem" and a.b == b.b and self.same_view(a.a, b.a)

    def same_value(self, a: Node, b: Node) -> bool:
        a, b = self.chase(a), self.chase(b)
        if a.k == b.k == "id":
            return a.c is not None and a.c is b.c and a.c.fixed
        x = self.number(a)
        return x is not None and x == self.number(b)

    def const_entry(self, n: Node) -> Node | None:
        """The entry e of `min(placed(e) ? HEAP_VIEW_SLOT : e, NULL_SLOT)`."""
        x = self.chase(n.b[0])
        if x.k != "tern" or not self.named(x.b, "HEAP_VIEW_SLOT"):
            return None
        e = self.placed(x.a)
        return x.c if e is not None and self.same_view(e, x.c) else None

    # Offsets

    def offset(self, n: Node, given: dict | None = None) -> Offset | None:
        n = bare(n)
        k = n.k
        if k == "num":
            text = n.a.rstrip("uUlL")
            try:
                return Offset(int(text, 0) if text[:2].lower() == "0x" else int(text))
            except ValueError:
                return None
        if k == "id":
            return self._name(n, given)
        if k == "mem":
            return self._field(n)
        if k == "bin":
            return self._binary(n, given)
        if k == "tern":
            return self._choice(n, given)
        if k == "call":
            return self._call(n, given)
        return None

    def _name(self, n: Node, given: dict | None) -> Offset | None:
        s = n.c
        if s is None or n.a in NAMED:
            return None
        if s.kind == "param":
            if given is not None and s in given:
                return given[s]
            if (start := self._always_start(s)) is not None:
                return start
            return Offset(0, {s: Fraction(1)}) if s.fixed and s.type is not None and s.type.name in SCALAR else None
        if s.kind == "macro":
            return self.offset(s.values[0][0])
        if not s.fixed or s.decl.dims:
            return None
        if given:
            return self.offset(s.decl.init, given)
        if s not in self._offsets:
            self._offsets[s] = None
            self._offsets[s] = self.offset(s.decl.init)
        return self._offsets[s]

    def _all_start(self, s: Sym, values) -> Offset | None:
        if s in self._busy or not values:
            return None
        self._busy.add(s)
        try:
            found = [self.offset(x) for x in values]
        finally:
            self._busy.discard(s)
        if not all(START.same(v) for v in found):
            return None
        return LISTED_START if any(v.listed for v in found) else START

    def _always_start(self, s: Sym) -> Offset | None:
        if not s.fixed or s.owner is None:
            return None
        return self._all_start(s, [c.b[s.index] for c, _ in s.owner.calls])

    def _field(self, n: Node) -> Offset | None:
        s = n.c
        return None if s is None or s.written else self._all_start(s, [v for v, _ in s.values])

    def _binary(self, n: Node, given: dict | None) -> Offset | None:
        op = n.a
        if op == "<<" and self.is_view(n.b):
            return START if self.number(n.c) == 4 else None
        a, b = self.offset(n.b, given), self.offset(n.c, given)
        if a is None or b is None:
            return None
        if op == "+":
            return a.plus(b)
        if a.plain and b.plain:
            x, y = a.number, b.number
            result = {
                "-": x - y, "*": x * y, "<<": x << (y & 31), ">>": x >> (y & 31), "&": x & y, "|": x | y,
            }.get(op)  # fmt: skip
            return None if result is None else Offset(result & 0xFFFFFFFF)
        if op == "*" and a.plain:
            a, b = b, a
        if not b.plain:
            return None
        if op == "*":
            return a.times(Fraction(b.number))
        if op == "<<":
            return a.times(Fraction(1 << b.number))
        if op == ">>":
            return a.times(Fraction(1, 1 << b.number))
        if op == "&" and b.number == 0xFFFFFFFC:
            quarter = a.times(Fraction(1, 4))
            return None if quarter is None else quarter.times(Fraction(4))
        return None

    def _choice(self, n: Node, given: dict | None) -> Offset | None:
        a, b = self.offset(n.b, given), self.offset(n.c, given)
        if a is None or b is None:
            return None
        if self.placed(n.a) is not None:
            if a.start != 1 or not (a.same(b) or a.same(b.plus(START))):
                return None
            return Offset(a.number, a.terms, a.start, a.listed or b.listed)
        # (x + start) < start ? x : (x + start), the translation's guard against a sum past 2^32
        test = self.chase(n.a)
        if test.k == "bin" and test.a == "<" and b.same(a.plus(START)):
            total, start = self.offset(test.b, given), self.offset(test.c, given)
            if b.same(total) and START.same(start):
                return Offset(b.number, b.terms, b.start, b.listed or total.listed or start.listed)
        return None

    def _call(self, n: Node, given: dict | None) -> Offset | None:
        if n.a.k == "mem":
            return LISTED_START if self.start_view(n) is not None else None
        name = n.a.a
        if name == "min" and len(n.b) == 2:
            a, b = self.offset(n.b[0], given), self.offset(n.b[1], given)
            if a is None or b is None or not b.plain:
                return None
            if a.plain:
                return Offset(min(a.number, b.number))
            return a if b.number == BIGGEST_OFFSET and a.number < 1 << 24 else None
        f = self.p.funcs.get(name)
        if f is None or f.macro is not None or len(f.returns) != 1 or f in self._busy:
            return None
        if any(s.k not in ("decl", "ret") for s in f.body.a):
            return None
        inner = {p: self.offset(x, given) for p, x in zip(f.params, n.b)}
        self._busy.add(f)
        try:
            return self.offset(f.returns[0], inner)
        finally:
            self._busy.discard(f)

    def start_view(self, n: Node) -> Node | None:
        """The view v of `view_shifts.Load(min(v, 2097151) * 4)`."""
        return self._listed(self.buffer_load(n, STARTS))

    def stride_view(self, n: Node) -> Node | None:
        return self._listed(self.buffer_load(n, STRIDES))

    def _listed(self, at: Node | None) -> Node | None:
        if at is None:
            return None
        x = self.dwords(at)
        if x.k == "bin" and (x.a, self.number(x.c)) in (("<<", 2), ("*", 4)):
            x = self.chase(x.b)
            if is_call(x, "min", 2) and self.number(x.b[1]) == SLOT_BOUND and self.is_view(x.b[0]):
                return x.b[0]
        return None

    def dwords(self, at: Node) -> Node:
        """x of `(min(x, BIGGEST_OFFSET) >> 2) * 4 + 0`, for an x that is a multiple of 4 by its own form."""
        x = self.chase(at)
        if x.k == "bin" and x.a == "+" and self.number(x.c) == 0:
            x = self.chase(x.b)
        if x.k == "bin" and x.a == "*" and self.number(x.c) == 4:
            inner = self.chase(x.b)
            if inner.k == "bin" and inner.a == ">>" and self.number(inner.c) == 2:
                x = self.chase(inner.b)
        if is_call(x, "min", 2) and self.number(x.b[1]) == BIGGEST_OFFSET:
            x = self.chase(x.b[0])
        return x

    # Tables and user data

    def entry_address(self, n: Node) -> Node | None:
        """The byte address a of `table_lists.Load((a >> 5) << 2)`."""
        at = self.buffer_load(n, LISTS)
        if at is None:
            return None
        return self.listed_address(self.dwords(at))

    def listed_address(self, x: Node) -> Node | None:
        """The byte address a of `(a >> 5) << 2`, bounded or not."""
        x = self.chase(x)
        if is_call(x, "min", 2) and self.number(x.b[1]) == BIGGEST_OFFSET:
            x = self.chase(x.b[0])
        if x.k == "bin" and x.a == "<<" and self.number(x.c) == 2:
            x = self.chase(x.b)
            if x.k == "bin" and x.a == ">>" and self.number(x.c) == 5:
                return self.chase(x.b)
        return None

    def entry_key(self, n: Node) -> Sym | None:
        """The parameter k of `table_lists.Load(k)`."""
        at = self.buffer_load(n, LISTS)
        x = self.dwords(at) if at is not None else None
        return x.c if x is not None and x.k == "id" and x.c is not None and isinstance(x.c.role, Key) else None

    def sum_terms(self, n: Node) -> list[Node]:
        """The terms of a sum, names of sums opened as far as needed to find the table in it."""
        if self.is_table(n):
            return [n]
        x = self.chase(n)
        if x.k == "bin" and x.a == "+":
            return self.sum_terms(x.b) + self.sum_terms(x.c)
        return [n]

    def is_table(self, n: Node) -> bool:
        """A user-data word, a parameter that always gets one, or a function or choice that gives one."""
        x = self.chase(n)
        if self.user_word(x) is not None:
            return True
        if x.k == "id" and x.c is not None and x.c.kind == "param" and x.c.fixed and x.c.owner.calls:
            return all(self.is_table(c.b[x.c.index]) for c, _ in x.c.owner.calls)
        if x.k == "id" and x.c is not None and x.c.kind == "global" and x.c.values and not x.c.written:
            return x.c not in self._busy and all(self.is_table(value) for value, _ in x.c.values)
        if x.k == "tern":
            return self.is_table(x.b) and self.is_table(x.c)
        if x.k == "call" and x.a.k == "id":
            f = self.p.funcs.get(x.a.a)
            return f is not None and bool(f.returns) and f.type is not None and all(map(self.is_table, f.returns))
        return False

    def user_word(self, n: Node) -> int | None:
        """The index of the user-data dword `n` reads."""
        n = bare(n)
        if n.k != "mem" or len(n.b) != 1 or n.b not in "xyzw":
            return None
        row = self.user_row(n.a)
        return None if row is None else 4 * row + "xyzw".index(n.b)

    def user_row(self, n: Node) -> int | None:
        x = self.chase(n)
        if x.k == "idx" and x.a.k == "id" and x.a.c is not None and register(x.a.c) == "b0":
            return self.number(x.b)
        return None

    def movable(self, n: Node) -> bool:
        """Every name in `n` keeps one value, so `n` may be written at a later place."""
        if n.k == "id":
            return n.c is None or n.c.fixed or n.c.kind in ("macro", "cbuffer") or bool(register(n.c))
        if n.k == "call" and n.a.k == "mem" and self.p.type_of(n.a.a) is not None:
            if self.p.type_of(n.a.a).name not in ("ByteAddressBuffer",):
                return False
        return n.k not in ("asg", "post") and all(self.movable(x) for x in children(n))


def infer_roles(v: Values) -> None:
    """Gives every name and function the role of what is stored in it, until nothing changes."""
    names: list[tuple[Sym, list[Node]]] = []
    find_keys(v)
    find_roots(v)
    for s in every_sym(v.p):
        if s.role is not None:
            continue
        t = s.type
        if t is not None and (t.name in SCALAR or t.name in RAW_TYPES or t.name == "uint2"):
            if register(s):
                continue
            values = [x for x, _ in s.values if x.k != "num"]
            if s.kind == "param" and s.owner is not None:
                values += [c.b[s.index] for c, _ in s.owner.calls if s.index < len(c.b)]
            if values:
                names.append((s, values))
    funcs = [f for f in v.p.funcs.values() if f.type is not None and f.role is None]
    funcs = [f for f in funcs if f.type.name in SCALAR or f.type.name in RAW_TYPES or f.type.name == "uint2"]
    holders = [*names, *((f, f.returns) for f in funcs)]
    _spread(v, holders)
    # Who holds a view is known now. Start again from "constants, one for all lanes" and take away what does not hold.
    for holder, _ in holders:
        if holder.role is not None:
            holder.role = View(True) if isinstance(holder.role, View) else Pair(View(True))
    _spread(v, holders)
    v._offsets.clear()


def find_keys(v: Values) -> None:
    """Parameters whose value goes unchanged into `table_lists.Load`, directly or through another function."""
    calls = [n for f in v.p.funcs.values() if f.body is not None for n in walk(f.body) if n.k == "call"]
    changed = True
    while changed:
        changed = False
        for n in calls:
            if n.a.k == "mem":
                at = v.buffer_load(n, LISTS)
                ends = [v.dwords(at)] if at is not None else []
            else:
                g = v.p.funcs.get(n.a.a)
                ends = [v.chase(x) for p, x in zip(g.params, n.b) if isinstance(p.role, Key)] if g else []
            for x in ends:
                if x.k == "id" and x.c is not None and x.c.kind == "param" and x.c.role is None and x.c.fixed:
                    x.c.role, changed = Key(), True


def find_roots(v: Values) -> None:
    """Parameters, globals and functions that give the table of a `table_lists.Load`."""

    def mark(n: Node) -> None:
        x = v.chase(n)
        if x.k == "tern":
            mark(x.b)
            mark(x.c)
        elif x.k == "call" and x.a.k == "id" and (f := v.p.funcs.get(x.a.a)) is not None and f.role is None:
            f.role = Root()
            for r in f.returns:
                mark(r)
        elif x.k == "id" and x.c is not None and x.c.role is None and x.c.kind in ("param", "global"):
            s, x.c.role = x.c, Root()
            for value in [value for value, _ in s.values] + [c.b[s.index] for c, _ in (s.owner.calls if s.owner else ())]:
                mark(value)

    for f in v.p.funcs.values():
        for n in walk(f.body) if f.body is not None else ():
            at = v.entry_address(n) if n.k == "call" else None
            for t in v.sum_terms(at) if at is not None else ():
                if v.is_table(t):
                    mark(t)


def walk(n: Node):
    stack = [n]
    while stack:
        x = stack.pop()
        yield x
        stack.extend(children(x))


def _spread(v: Values, holders: list) -> None:
    changed = True
    while changed:
        changed = False
        for holder, values in holders:
            role = holder.role
            for x in values:
                r = v.role(x)
                if r is not None and (role is None or type(role) is type(r)):
                    role = r.join(role) if role is None else role.join(r)
            if role != holder.role:
                holder.role, changed = role, True


def every_sym(p: Program):
    seen = set()
    def declared(n: Node):
        for x in walk(n):
            if x.k == "decl":
                for d in x.a:
                    if d.sym is not None and d.sym not in seen:
                        seen.add(d.sym)
                        yield d.sym

    for fields in p.structs.values():
        yield from fields.values()
    for f in p.funcs.values():
        yield from f.params
        if f.body is not None:
            yield from declared(f.body)
    for unit in p.units:
        for n in unit.tree:
            if n.k == "decl":
                yield from declared(n)

