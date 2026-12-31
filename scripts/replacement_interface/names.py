"""Binds the names of a parsed shader to their declarations and collects what is assigned to each."""

from __future__ import annotations

from hlsl import HlslError, Macro, Name, Node, Type

RAW_TYPES = ("ByteAddressBuffer", "RWByteAddressBuffer")
OUT = frozenset(("out", "inout"))
WRITING = ("Interlocked", "GetDimensions", "sincos", "modf", "frexp")  # built-ins that write to a value they are given


class Sym:
    """A variable, parameter, field or global. `values` holds (value, function) for every assignment."""

    __slots__ = ("name", "type", "kind", "decl", "owner", "values", "written", "register", "role", "index", "elements")

    def __init__(self, name: str, type_: Type | None, kind: str, decl: Name | None, owner: "Func | None"):
        self.name, self.type, self.kind, self.decl, self.owner = name, type_, kind, decl, owner
        self.values: list[tuple[Node, Func | None]] = []
        self.written = False  # changed after its declaration, or in a way `values` does not hold
        self.register = ""
        self.role = None
        self.index = 0
        self.elements: dict[int, list[Node]] = {}  # of an array: what is stored at each literal index

    @property
    def fixed(self) -> bool:
        """One value for its whole life."""
        if self.kind == "param":
            return not self.written and not self.values and not (OUT & set(self.type.mods if self.type else ()))
        return not self.written and len(self.values) == 1 and self.decl is not None and self.decl.init is not None


class Func:
    """A function, or a macro with parameters (`macro` is set, `body` is its expression)."""

    __slots__ = ("name", "node", "params", "returns", "calls", "macro", "body", "type", "role", "unit")

    def __init__(self, name, node, type_, macro=None, unit=None):
        self.name, self.node, self.type, self.macro, self.unit = name, node, type_, macro, unit
        self.params: list[Sym] = []
        self.returns: list[Node] = []
        self.calls: list[tuple[Node, Func | None]] = []  # where it is called, and from where
        self.role = None
        self.body = None


class Unit:
    """One file: its parser (text, macros) and top level."""

    def __init__(self, parser, tree: list[Node]):
        self.parser, self.tree, self.text, self.name = parser, tree, parser.text, parser.name


def children(n: Node):
    """The expressions and statements directly under `n`, in the order of the text."""
    k = n.k
    if k in ("id", "num", "str", "empty", "jump"):
        return
    if k == "decl":
        for d in n.a:
            yield from (x for x in d.dims if x is not None)
            if d.init is not None:
                yield d.init
    elif k == "call":
        yield n.a
        yield from n.b
    elif k in ("block", "init"):
        yield from n.a
    elif k == "for":
        yield from (x for x in (n.a, n.b[0], n.b[1], n.c) if x is not None)
    else:
        yield from (x for x in (n.a, n.b, n.c) if isinstance(x, Node))


class Program:
    """All units of one shader, bound: id nodes carry their Sym in `c`, mem nodes the Sym of a struct field."""

    def __init__(self, units: list[Unit]):
        self.units = units
        self.globals: dict[str, Sym] = {}
        self.funcs: dict[str, Func] = {}
        self.structs: dict[str, dict[str, Sym]] = {}
        self.where: dict[int, Unit] = {}
        self.uses: dict[Sym, int] = {}
        self._unit = units[0]
        self._func: Func | None = None
        for unit in units:
            self._unit = unit
            self._declare(unit)
        for unit in units:
            self._unit = unit
            self._bind(unit)

    def fail(self, message: str, n) -> HlslError:
        e = self._unit.parser.error(message, n.s)
        return e

    def _declare(self, unit: Unit) -> None:
        for n in unit.tree:
            if n.k == "struct":
                self.structs[n.a] = {d.name: Sym(d.name, d.type, "field", d, None) for d in n.b}
                for d in n.b:
                    d.sym = self.structs[n.a][d.name]
            elif n.k == "cbuffer":
                for d in n.b:
                    s = self.globals[d.name] = Sym(d.name, d.type, "cbuffer", d, None)
                    s.register, d.sym = n.c, s
            elif n.k == "decl":
                for d in n.a:
                    d.sym = self.globals[d.name] = Sym(d.name, d.type, "global", d, None)
                    d.sym.register = d.place if d.place.startswith("register") else ""
            elif n.k == "func" and n.c is not None:
                type_, name, *_ = n.a
                if name in self.funcs:
                    raise self.fail(f"a second function {name}", n)
                f = self.funcs[name] = Func(name, n, type_, unit=unit)
                f.body = n.c
                for i, d in enumerate(n.b):
                    d.sym = Sym(d.name, d.type, "param", d, f)
                    d.sym.index = i
                    f.params.append(d.sym)
        for macro in unit.parser.macros.values():
            self._macro(unit, macro)

    def _macro(self, unit: Unit, macro: Macro) -> None:
        body = unit.parser.macro_body(macro)
        if macro.params is None:
            if body is not None:
                s = self.globals[macro.name] = Sym(macro.name, None, "macro", None, None)
                s.values.append((body, None))
            return
        f = Func(macro.name, None, None, macro, unit)
        f.body = body
        for i, p in enumerate(macro.params):
            s = Sym(p, None, "param", None, f)
            s.index = i
            f.params.append(s)
        known = self.funcs.get(macro.name)
        if known is not None:  # the two forms of a macro under #if and #else
            raise self.fail(f"a second macro {macro.name}", macro)
        self.funcs[macro.name] = f

    def _bind(self, unit: Unit) -> None:
        for macro in unit.parser.macros.values():
            f = self.funcs.get(macro.name) if macro.params is not None else None
            if f is not None and f.body is not None:
                self._func = f
                self._expr(f.body, [{p.name: p for p in f.params}])
                f.returns.append(f.body)
            elif macro.params is None and macro.name in self.globals:
                self._func = None
                self._expr(self.globals[macro.name].values[0][0], [])
        for n in unit.tree:
            self._func = None
            if n.k == "decl":
                self._decl(n, [self.globals], "global")
            elif n.k == "func" and n.c is not None:
                f = self.funcs[n.a[1]]
                self._func = f
                self._stmt(n.c, [{p.name: p for p in f.params}])

    def _decl(self, n: Node, scopes: list[dict], kind: str) -> None:
        for d in n.a:
            for x in d.dims:
                if x is not None:
                    self._expr(x, scopes)
            if d.init is not None:
                self._expr(d.init, scopes)
            s = d.sym if d.sym is not None else Sym(d.name, d.type, kind, d, self._func)
            if d.init is not None:
                s.values.append((d.init, self._func))
                self._fields(d.init, self.structs.get(d.type.name), n)
            d.sym = s
            scopes[-1][d.name] = s

    def _fields(self, value: Node, fields: dict[str, Sym] | None, at: Node) -> None:
        """`{a, b}` assigns the fields of its struct in order."""
        if value.k != "init" or fields is None:
            return
        for f, x in zip(fields.values(), value.a):
            f.values.append((x, self._func))

    def _stmt(self, n: Node | None, scopes: list[dict]) -> None:
        if n is None:
            return
        k = n.k
        if k == "block":
            inner = [*scopes, {}]
            for x in n.a:
                self._stmt(x, inner)
        elif k == "decl":
            self._decl(n, scopes, "local")
        elif k == "expr":
            self._expr(n.a, scopes)
        elif k == "if":
            self._expr(n.a, scopes)
            self._stmt(n.b, [*scopes, {}])
            self._stmt(n.c, [*scopes, {}])
        elif k == "for":
            inner = [*scopes, {}]
            if n.a is not None:
                self._decl(n.a, inner, "local") if n.a.k == "decl" else self._expr(n.a, inner)
            for x in n.b:
                if x is not None:
                    self._expr(x, inner)
            self._stmt(n.c, inner)
        elif k in ("while", "switch"):
            self._expr(n.a, scopes)
            self._stmt(n.b, [*scopes, {}])
        elif k == "do":
            self._stmt(n.a, [*scopes, {}])
            self._expr(n.b, scopes)
        elif k == "ret":
            if n.a is not None:
                self._expr(n.a, scopes)
                self._func.returns.append(n.a)
        elif k == "case":
            if n.a is not None:
                self._expr(n.a, scopes)

    def _expr(self, n: Node, scopes: list[dict]) -> None:
        k = n.k
        if k == "id":
            for scope in reversed(scopes):
                s = scope.get(n.a)
                if s is not None:
                    n.c = s
                    return
            n.c = self.globals.get(n.a)
            return
        if k == "call":
            if n.a.k == "mem":
                self._expr(n.a, scopes)
            elif n.a.k != "id":
                raise self.fail("a call of an expression", n)
            for x in n.b:
                self._expr(x, scopes)
            if (n.a.b if n.a.k == "mem" else n.a.a).startswith(WRITING):
                for x in n.b:
                    self._written(x)
            if n.a.k == "id":
                f = self.funcs.get(n.a.a)
                if f is not None:
                    if len(f.params) < len(n.b):
                        raise self.fail(f"{f.name} takes {len(f.params)} values", n)
                    f.calls.append((n, self._func))
                    for p, x in zip(f.params, n.b):
                        if p.type is not None and OUT & set(p.type.mods):
                            self._written(x)
            return
        for x in children(n):
            self._expr(x, scopes)
        if k == "mem":
            t = self.type_of(n.a)
            fields = self.structs.get(t.name) if t is not None else None
            if fields is not None:
                if n.b not in fields:
                    raise self.fail(f"{t.name} has no field {n.b}", n)
                n.c = fields[n.b]
        elif k == "asg":
            self._assigned(n)
        elif k in ("un", "post") and n.a in ("++", "--"):
            self._written(n.b)

    def target(self, n: Node) -> tuple[Sym | None, bool]:
        """The Sym an assignment changes, and whether it changes the whole of it."""
        while n.k == "par":
            n = n.a
        if n.k == "id":
            return n.c, True
        if n.k == "mem":
            return (n.c, True) if n.c is not None else (self.target(n.a)[0], False)
        if n.k == "idx":
            return self.target(n.a)[0], False
        return None, False

    def _assigned(self, n: Node) -> None:
        s, whole = self.target(n.b)
        if s is None:
            return
        if n.b.k == "idx" and n.b.a.k == "id" and n.b.b.k == "num" and n.a == "=":
            s.elements.setdefault(int(n.b.b.a.rstrip("uU"), 0), []).append(n.c)
        if whole and n.a == "=":
            s.values.append((n.c, self._func))
            if s.type is not None:
                self._fields(n.c, self.structs.get(s.type.name), n)
        else:
            s.written = True

    def _written(self, n: Node) -> None:
        s, _ = self.target(n)
        if s is not None:
            s.written = True

    def type_of(self, n: Node) -> Type | None:
        """The declared type of an expression, where a name, field, element or call gives it."""
        k = n.k
        if k == "par":
            return self.type_of(n.a)
        if k == "id":
            s = n.c
            return s.type if s is not None else None
        if k == "mem":
            return n.c.type if n.c is not None else None
        if k == "idx":
            return self.type_of(n.a)
        if k == "call" and n.a.k == "id":
            f = self.funcs.get(n.a.a)
            return f.type if f is not None else None
        return None
