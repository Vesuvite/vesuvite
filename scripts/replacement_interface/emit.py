"""Statements, functions and files: the text of a converted shader, without what nothing reads any more."""

from __future__ import annotations

import re
from collections import Counter

from hlsl import GONE, TEMPLATE_TYPES, HlslError, Name, Node
from names import RAW_TYPES, Func, Program, Sym, Unit, children
from rewrite import Host, Rewriter
from values import NAMED, Pair, Root, View, bare, register, walk

LAYOUT = "view_heap_layout.hlsli"
INCLUDE = "replacement_interface.hlsli"
STATEMENTS = frozenset("block decl expr if for while do switch case ret jump empty".split())
ACTING_METHODS = ("TraceRayInline", "Proceed", "Commit", "Abort", "Store", "Interlocked", "Append", "GetDimensions")
ACTING = ("Interlocked", "GroupMemory", "AllMemory", "DeviceMemory", "clip", "sincos", "modf", "frexp")
MARK = re.compile("([ \t]*)\x00(\\d+)\x01(\n?)")
ALONE = re.compile("\x00(\\d+)\x02")
INTERFACE_WORD = re.compile(r"\b(ResourceDescriptorHeap|SamplerDescriptorHeap|NULL_SLOT|TITLE_LIMIT|HEAP_VIEW_SLOT|register)\b")


class Piece:
    """A statement that may be left out when nothing reads what it gives: a declaration, a store to a local name, or an
    `if` that holds only such statements. `inside` is the `if` around it."""

    __slots__ = ("text", "names", "uses", "census", "wanted", "errors", "inside", "kept", "declares")

    def __init__(self, inside: int | None):
        self.text, self.names, self.uses, self.census = "", [], Counter(), Counter()
        self.wanted, self.errors, self.inside, self.kept = {}, [], inside, False
        self.declares = False


class Writer(Rewriter):
    def __init__(self, program: Program, host: Host):
        super().__init__(program, host)
        self.errors: list[HlslError] = []
        self.pieces: list[Piece] = []
        self.inside: int | None = None
        self.stays = False  # a statement was met that must stay
        self.acting: dict[Func, bool] = {}
        self.left_out = 0

    # Declarations

    def type_text(self, s: Sym) -> str:
        if isinstance(s.role, View):
            return "LiViewNu" if s.role.lanes else "LiView"
        if isinstance(s.role, Pair):
            return "LiPlace"
        if s.type.name in RAW_TYPES and not register(s):
            raise self.fail(f"a raw buffer that is not known as a view: {s.name}", s.decl)
        return self.unit.text[s.type.s : s.type.e]

    def declarator(self, d: Name) -> str:
        """`name[dims] : place = value`, written again."""
        text, at, out = self.unit.text, d.s, []
        for x in d.dims:
            if x is not None:
                out += (text[at : x.s], self.out(x))
                at = x.e
        if d.init is not None:
            x = d.init
            new = self.braces(x, d.type.name) if x.k == "init" else self.given(d.sym, x)
            out += (text[at : x.s], new)
            at = x.e
        out.append(text[at : d.end])
        return "".join(out)

    def declared(self, names: list[Name], begin: int, end: int) -> str:
        """One declaration, or one per name where their new types differ."""
        types = [self.type_text(d.sym) for d in names]
        head = self.unit.text[begin : names[0].type.s]
        if len(set(types)) == 1:
            out, at = [head, types[0]], names[0].type.e
            for d in names:
                out += (self.unit.text[at : d.s], self.declarator(d))
                at = d.end
            return "".join([*out, self.unit.text[at:end]])
        return " ".join(f"{head}{t} {self.declarator(d)};" for t, d in zip(types, names))

    def acts(self, n: Node) -> bool:
        """`n` does more than give a value."""
        for x in walk(n):
            if x.k in ("asg", "post") or (x.k == "un" and x.a in ("++", "--")):
                return True
            if x.k == "call":
                if x.a.k == "mem":
                    if x.a.b.startswith(ACTING_METHODS):
                        return True
                elif x.a.a.startswith(ACTING):
                    return True
                elif x.a.a in self.p.funcs and x.a.a not in self.helpers and self.func_acts(self.p.funcs[x.a.a]):
                    return True
        return False

    def func_acts(self, f: Func) -> bool:
        if f not in self.acting:
            self.acting[f] = True
            self.acting[f] = f.body is None or f.macro is not None or self.acts(f.body) or any(
                p.type.mods and {"out", "inout"} & set(p.type.mods) for p in f.params
            )  # fmt: skip
        return self.acting[f]

    def piece(self, names: list[Sym], write) -> int:
        """A new piece with the text `write` gives and all it reads, counts and asks for."""
        piece = Piece(self.inside)
        self.pieces.append(piece)
        index = len(self.pieces) - 1
        saved = self.uses, self.census, self.wanted
        self.uses, self.census, self.wanted = piece.uses, piece.census, piece.wanted
        try:
            piece.text = write()
        except HlslError as e:
            piece.errors.append(e)
        self.uses, self.census, self.wanted = saved
        piece.names = names
        return index

    def decl(self, n: Node) -> str:
        """A marker for the declaration: whether it stays is known once the function is written."""
        if any(d.init is not None and self.acts(d.init) for d in n.a) or "static" in n.a[0].type.mods:
            self.stays = True
            return self.declared(n.a, n.s, n.e)
        index = self.piece([d.sym for d in n.a], lambda: self.declared(n.a, n.s, n.e))
        self.pieces[index].declares = True
        return f"\x00{index}\x01"

    def stored(self, n: Node) -> Sym | None:
        """The local name the statement `n` stores to and does nothing else, or None."""
        x = n.a
        if n.k != "expr" or x.k != "asg" or self.acts(x.c):
            return None
        s, whole = self.p.target(x.b)
        if s is None or s.kind != "local" or s.type.name in TEMPLATE_TYPES or s.type.name in RAW_TYPES:
            return None  # a store through a resource is seen by others
        return s if (whole or not self.acts(x.b)) and x.b.k != "mem" else None

    def store(self, n: Node, s: Sym) -> str:
        def write() -> str:
            text = self.put(n, [(n.a, self.out(n.a))])
            if n.a.b.k == "id" and n.a.a == "=":
                self.uses[s] -= 1
            return text

        return f"\x00{self.piece([s], write)}\x01"

    def choice(self, n: Node) -> str:
        """An `if`: a piece of its own, kept when a statement in it is."""
        stayed, self.stays = self.stays, False
        cond: list[str] = []
        index = self.piece([], lambda: cond.append(self.out(n.a)) or "")
        outer, self.inside = self.inside, index
        parts = [(n.a, cond[0] if cond else self.raw_text(n.a))]
        parts += [(x, self.stmt(x, True)) for x in (n.b, n.c) if x is not None]
        self.inside = outer
        self.pieces[index].kept = self.stays or self.acts(n.a)
        self.stays = stayed or self.pieces[index].kept
        self.pieces[index].text = self.put(n, parts)
        return f"\x00{index}\x01"

    def settle(self, text: str) -> str:
        """Puts in the pieces whose names are read, directly or through others."""
        holders: dict[Sym, list[int]] = {}
        for i, piece in enumerate(self.pieces):
            for s in piece.names:
                holders.setdefault(s, []).append(i)
        live: set[int] = set()
        reached = [i for i, piece in enumerate(self.pieces) if piece.kept]
        reached += [i for s, n in self.uses.items() if n > 0 for i in holders.get(s, ())]
        while reached:
            i = reached.pop()
            if i in live:
                continue
            live.add(i)
            piece = self.pieces[i]
            if piece.inside is not None:
                reached.append(piece.inside)
            for s, n in piece.uses.items():
                if n > 0:
                    reached.extend(holders.get(s, ()))
            self.uses.update(piece.uses)
            self.census.update(piece.census)
            self.errors.extend(piece.errors)
            for f, masks in piece.wanted.items():
                self.wanted.setdefault(f, set()).update(masks)
        gone = self.gone(live)
        for i, piece in enumerate(self.pieces):
            if i not in live and i not in gone:
                self.uses.update(piece.uses)
                for f, masks in piece.wanted.items():
                    self.wanted.setdefault(f, set()).update(masks)
        self.left_out += len(gone)

        def alone(m: re.Match) -> str:
            i = int(m.group(1))
            return fill(self.pieces[i].text) if i not in gone else ";"

        def put(m: re.Match) -> str:
            i = int(m.group(2))
            if i in gone:
                return "" if m.group(3) or not m.group(1) else m.group(1)
            return m.group(1) + fill(self.pieces[i].text) + m.group(3)

        def fill(piece: str) -> str:
            return MARK.sub(put, ALONE.sub(alone, piece))

        out = fill(text)
        self.pieces = []
        return out

    def gone(self, live: set[int]) -> set[int]:
        """Of the pieces nothing reads, those the new interface cannot write, and all that need one of them."""
        needs: dict[object, list[int]] = {}  # a name, or the index of an `if` -> the pieces that need it
        for i, piece in enumerate(self.pieces):
            for x in {piece.inside, *piece.names, *piece.uses}:
                needs.setdefault(x, []).append(i)
        gone: set[int] = set()
        reached = [i for i, piece in enumerate(self.pieces) if piece.errors]
        while reached:
            i = reached.pop()
            if i in gone or i in live:
                continue
            gone.add(i)
            reached.extend(needs.get(i, ()))
            if self.pieces[i].declares:
                reached.extend(j for s in self.pieces[i].names for j in needs.get(s, ()))
        return gone

    # Statements

    def stmt(self, n: Node, alone: bool = False) -> str:
        """`alone`: the statement is all an `if` or a loop has, so something must stay in its place."""
        text = self.written(n)
        return text.replace("\x01", "\x02") if alone and re.fullmatch("\x00\\d+\x01", text) else text

    def written(self, n: Node) -> str:
        try:
            if n.k == "decl":
                return self.decl(n)
            if n.k == "if":
                return self.choice(n)
            s = self.stored(n)
            if s is not None:
                return self.store(n, s)
            if n.k not in ("block", "empty"):
                self.stays = True
            if n.k == "ret" and n.a is not None:
                return self.put(n, [(n.a, self.returned(n.a))])
            parts = []
            for x in children(n):
                if x.k == "decl" and n.k == "for":
                    parts.append((x, self.declared(x.a, x.s, x.e)))
                elif x.k in STATEMENTS:
                    parts.append((x, self.stmt(x, n.k != "block")))
                else:
                    parts.append((x, self.out(x)))
            return self.put(n, parts)
        except HlslError as e:
            self.errors.append(e)
            return self.raw_text(n)

    def put(self, n: Node, parts: list[tuple[Node, str]]) -> str:
        text, at, out = self.unit.text, n.s, []
        for x, new in parts:
            out += (text[at : x.s], new)
            at = x.e
        out.append(text[at : n.e])
        return "".join(out)

    def returned(self, x: Node) -> str:
        f = self.func
        if isinstance(f.role, View):
            return self.lanes(f.role, x)
        if isinstance(f.role, Pair):
            return self.pair(x)
        if isinstance(f.role, Root):
            return self.root(x)
        return self.typed(f.type.text, x)

    # Functions

    def function(self, f: Func, mask: frozenset[Sym]) -> str:
        self.func, self.literal, self.unit = f, mask, f.unit
        n = f.node
        type_, _, name_s, name_e = n.a
        text = self.unit.text
        own = type_.text
        if isinstance(f.role, View):
            own = "LiViewNu" if f.role.lanes else "LiView"
        elif isinstance(f.role, Pair):
            own = "LiPlace"
        elif type_.name in RAW_TYPES:
            raise self.fail(f"{f.name} gives a raw buffer that is not known as a view", n)
        out, at = [text[n.s : type_.s], own, text[type_.e : name_s], self.variant_name(f, mask)], name_e
        for p in f.params:
            d = p.decl
            out += (text[at : d.type.s], self.type_text(p), text[d.type.e : d.end])
            at = d.end
        body = self.stmt(n.c)
        out += (text[at : n.c.s], self.settle(body))
        return "".join(out)

    def reachable(self) -> dict[Func, dict[frozenset[Sym], str]]:
        """Every function `main` needs, in each variant asked for."""
        main = self.p.funcs.get("main")
        if main is None:
            raise HlslError("no function main", 0, self.p.units[-1].name)
        done: dict[Func, dict[frozenset[Sym], str]] = {}
        self.wanted = {main: {frozenset()}}
        for unit in self.p.units:  # a macro may have a second form under #else, which the parser does not keep
            for line in re.findall(r"^[ \t]*#[ \t]*define\b.*", unit.text, re.M):
                for word in re.findall(r"\w+", line):
                    f = self.p.funcs.get(word)
                    if f is not None and f.macro is None and f.name not in self.helpers:
                        self.wanted[f] = {frozenset()}
        for f in self.p.funcs.values():
            if f.macro is not None:
                done[f] = {frozenset(): self.macro(f)}
        while True:
            todo = [(f, m) for f, masks in self.wanted.items() for m in masks if m not in done.get(f, ())]
            if not todo:
                return done
            for f, mask in todo:
                if mask in done.get(f, ()):
                    continue
                try:
                    text = self.function(f, mask)
                except HlslError as e:
                    self.errors.append(e)
                    text = ""
                done.setdefault(f, {})[mask] = text

    def macro(self, f: Func) -> str:
        self.func, self.literal, self.unit = f, frozenset(), f.unit
        if f.body is None:
            text = f.unit.text[f.macro.s : f.macro.e]
            if INTERFACE_WORD.search(text):
                self.errors.append(self.fail(f"the macro {f.name} uses the interface in a form that is not known", f.macro))
            return text
        try:
            return self.out(f.body)
        except HlslError as e:
            self.errors.append(e)
            return ""

    # Files

    def edits(self) -> dict[str, tuple[str, dict[tuple[int, int], str]]]:
        """Per file its text and what replaces which part of it. The heap layout goes: the new include replaces it."""
        done = self.reachable()
        self.func, self.literal = None, frozenset()
        out = {}
        for unit in reversed(self.p.units):
            self.unit = unit
            if unit.name == LAYOUT:
                continue
            edits = {(m.s, m.e): done[f][frozenset()] for f in self.p.funcs.values() if (m := f.macro) and f.unit is unit}
            for n in reversed(unit.tree):
                try:
                    new = self.top(n, done)
                except HlslError as e:
                    self.errors.append(e)
                    continue
                edits[n.s, n.e] = new
            for macro in unit.parser.macros.values():
                s = self.p.globals.get(macro.name) if macro.params is None else None
                if s is not None and s.kind == "macro" and s.values[0][0].k == "id":
                    edits[macro.s, macro.e] = self.out(s.values[0][0])
                if macro.params is None and INTERFACE_WORD.search(unit.text[macro.s : macro.e]):
                    self.errors.append(self.fail(f"the macro {macro.name} uses the interface", macro))
            out[unit.name] = (unit.text, edits)
        return out

    def top(self, n: Node, done: dict) -> str:
        if n.k == "func":
            f = self.p.funcs.get(n.a[1])
            if n.c is None:
                return self.raw_text(n)
            if f not in done or f.name in self.helpers:
                return ""
            masks = sorted(done[f], key=lambda m: self.variant_name(f, m))
            return "\n\n".join(done[f][m] for m in masks)
        if n.k == "struct":
            text, at, out = self.unit.text, n.s, []
            shared: dict[int, list[Name]] = {}
            for d in n.b:
                shared.setdefault(d.type.s, []).append(d)
            for names in shared.values():
                types = [self.type_text(d.sym) for d in names]
                if len(set(types)) == 1:
                    out += (text[at : names[0].type.s], types[0])
                    at = names[0].type.e
                else:
                    out.append(text[at : names[0].type.s])
                    out.append("; ".join(f"{t} {text[d.s : d.end]}" for t, d in zip(types, names)))
                    at = names[-1].end
            return "".join([*out, text[at : n.e]])
        if n.k == "cbuffer":
            if not n.c.startswith("register(b0"):
                raise self.fail(f"a constant buffer at {n.c}", n)
            return ""
        if n.k == "decl":
            return self.bound(n) if n.a[0].sym.register else self.free(n)
        raise self.fail(f"{n.k} at the top level", n)

    def free(self, n: Node) -> str:
        """A global without a register. One that only repeats a name of the heap layout goes when nothing reads it."""
        if not any(self.uses[d.sym] for d in n.a) and any(
            d.init is not None and bare(d.init).k == "id" and bare(d.init).a in NAMED for d in n.a
        ):
            return ""
        return self.declared(n.a, n.s, n.e)

    def bound(self, n: Node) -> str:
        d = n.a[0]
        r, name = register(d.sym), d.name
        if len(n.a) != 1:
            raise self.fail("several names in one declaration with a register", n)
        if r in ("t252", "t253", "t255"):
            return ""
        if r[0] == "s":
            kind = "LI_SAMPLER" if d.type.name == "SamplerState" else "LI_SAMPLER_COMPARISON"
            return f"{kind}({name}, {r[1:]})"
        if r in ("t248", "t249", "t250", "t251", "u248", "u249", "u250", "u251"):
            k = int(r[1:]) - 248
            if k not in self.host.structures:
                raise self.fail(f"{name}: the .views file has no structure view {k}", n)
            kind = "LI_SCENE" if r[0] == "t" else "LI_INSTANCES"
            root, dword = self.host.structures[k]
            return f"{kind}({name}, {k}, {root}, {dword})"
        if r in ("u254", "u252"):
            return f"{'LI_POSITIONS' if r == 'u254' else 'LI_COUNTS'}({name})"
        raise self.fail(f"{name} at {r} is not known", n)

    def rows(self) -> int:
        for unit in self.p.units:
            for n in unit.tree:
                if n.k == "cbuffer":
                    return self.v.number(n.b[0].dims[0])
        return 1

    def defines(self) -> str:
        first = self.host.first_word
        rows = [f"#define LI_USER_ROWS {self.rows()}", f"#define LI_ROOT_WORD {first}"]
        rows.append(f"#define LI_SAMPLER_SET {2 if self.host.pixel else 1}")
        return "\n".join([*rows, *self.host.defines()]) + "\n"


def merge(name: str, a: dict, b: dict) -> dict:
    """The edits of a header two shaders include. Each writes the functions it uses, so one may have what the other lacks."""
    for place, new in b.items():
        old = a.get(place, "")
        if old and new and old != new:
            raise HlslError("a header comes out in two forms", 0, name)
    return {place: a.get(place) or b.get(place, "") for place in {**a, **b}}


def apply(text: str, edits: dict[tuple[int, int], str], defines: str = "") -> str:
    at, out = 0, []
    for (s, e), new in sorted(edits.items()):
        gap = text[at:s]
        if not new and text[e : e + 1] == "\n" and (not gap or gap.endswith("\n")):
            e += 1
        out += (gap, new)
        at = e
    out.append(text[at:])
    body = "".join(out).replace(GONE, "").replace(f'#include "{LAYOUT}"', f'#include "{INCLUDE}"')
    if defines:
        first = body.index("#include")
        body = body[:first] + defines + body[first:]
    return re.sub(r"\n{4,}", "\n\n\n", body)
