"""A parser for the HLSL the replacement shaders use. Every node keeps its place in the text, so edits stay local."""

from __future__ import annotations

import re

TOKEN = re.compile(
    r"(?P<ws>[ \t\r\n\x03]+|//[^\n]*|/\*.*?\*/)"
    r"|(?P<num>0[xX][0-9a-fA-F]+[uUlL]*|(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?[a-zA-Z]*)"
    r"|(?P<id>[A-Za-z_]\w*)"
    r"|(?P<str>\"[^\"\n]*\")"
    r"|(?P<op><<=|>>=|\+\+|--|&&|\|\||==|!=|<=|>=|<<|>>|\+=|-=|\*=|/=|%=|&=|\|=|\^=|::|[-+*/%&|^~!<>=?:;,.(){}\[\]])",
    re.S,
)
GONE = "\x03\n"
MODIFIERS = frozenset(
    "static const precise uniform groupshared globallycoherent in out inout nointerpolation noperspective centroid "
    "linear sample row_major column_major inline extern volatile triangle".split()
)
SCALARS = "bool int uint dword half float double min16float min16int min16uint float16_t int16_t uint16_t int64_t uint64_t".split()
BUILTIN_TYPES = frozenset(
    ["void", "SamplerState", "SamplerComparisonState", "ByteAddressBuffer", "RWByteAddressBuffer", "RayDesc"]
    + ["RaytracingAccelerationStructure"]
    + SCALARS
    + [f"{s}{n}" for s in SCALARS for n in range(1, 5)]
    + [f"{s}{n}x{m}" for s in SCALARS for n in range(1, 5) for m in range(1, 5)]
)
TEMPLATE_TYPES = frozenset(
    "Buffer RWBuffer StructuredBuffer RWStructuredBuffer ConstantBuffer Texture1D Texture1DArray Texture2D Texture2DArray "
    "Texture2DMS Texture3D TextureCube TextureCubeArray RWTexture1D RWTexture2D RWTexture2DArray RWTexture3D RayQuery "
    "vector matrix".split()
)
BINARY = {
    "||": 1, "&&": 2, "|": 3, "^": 4, "&": 5, "==": 6, "!=": 6, "<": 7, ">": 7, "<=": 7, ">=": 7, "<<": 8, ">>": 8,
    "+": 9, "-": 9, "*": 10, "/": 10, "%": 10,
}  # fmt: skip
ASSIGN = frozenset("= += -= *= /= %= &= |= ^= <<= >>=".split())


class HlslError(Exception):
    """A text the parser or the rewriter does not know, with its line."""

    def __init__(self, message: str, line: int = 0, name: str = "") -> None:
        super().__init__(message)
        self.message, self.line, self.name = message, line, name

    def __str__(self) -> str:
        return f"{self.name}:{self.line}: {self.message}"


class Node:
    """`k` is the kind; `a`, `b`, `c` depend on it (see Parser)."""

    __slots__ = ("k", "s", "e", "a", "b", "c")

    def __init__(self, k, s, e, a=None, b=None, c=None):
        self.k, self.s, self.e, self.a, self.b, self.c = k, s, e, a, b, c


class Type:
    """A type as written: `name`, its template text, its place, its modifiers."""

    __slots__ = ("name", "args", "s", "e", "mods")

    def __init__(self, name, args, s, e, mods):
        self.name, self.args, self.s, self.e, self.mods = name, args, s, e, mods

    @property
    def text(self) -> str:
        return f"{self.name}<{self.args}>" if self.args else self.name


class Name:
    """One declared name: its dimensions, first value, and register or semantic."""

    __slots__ = ("name", "s", "e", "dims", "init", "place", "type", "end", "sym")

    def __init__(self, name, s, e, dims, init, place, type_, end):
        self.name, self.s, self.e, self.dims, self.init, self.place = name, s, e, dims, init, place
        self.type, self.end, self.sym = type_, end, None


class Macro:
    __slots__ = ("name", "params", "body", "s", "e")

    def __init__(self, name, params, body, s, e):
        self.name, self.params, self.body, self.s, self.e = name, params, body, s, e


def resolve_conditionals(text: str, known: dict[str, bool]) -> str:
    """Drops the `#ifdef NAME` branches that `known` decides. Other directives stay. A dropped line leaves GONE, so that
    errors name the right line."""
    out: list[str] = []
    stack: list[list] = []  # [decided, live]
    for line in text.splitlines(keepends=True):
        word = re.match(r"\s*#\s*(\w+)\s*(.*)", line)
        directive = word.group(1) if word else ""
        if directive in ("if", "ifdef", "ifndef"):
            name = word.group(2).split("//")[0].strip()
            if directive != "if" and name in known:
                stack.append([True, known[name] == (directive == "ifdef")])
                out.append(GONE)
                continue
            stack.append([False, True])
        elif directive in ("else", "elif", "endif") and not stack:
            raise HlslError(f"#{directive} without #if")
        elif directive in ("else", "elif") and stack[-1][0]:
            if directive == "elif":
                raise HlslError("#elif after a decided #ifdef")
            stack[-1][1] = not stack[-1][1]
            out.append(GONE)
            continue
        elif directive == "endif":
            if stack.pop()[0]:
                out.append(GONE)
                continue
        out.append(line if all(live for _, live in stack) else GONE)
    if stack:
        raise HlslError("#if without #endif")
    return "".join(out)


def expand_pasting(text: str) -> str:
    """Puts in the macros that paste tokens (`off##u`), which no parser can read before that."""
    define = re.compile(r"^[ \t]*#[ \t]*define[ \t]+(\w+)\((\w+)\)[ \t]+(.*##.*)\n", re.M)
    for name, param, body in define.findall(text):

        def put(m: re.Match) -> str:
            new = re.sub(rf"\b{param}\b", lambda _: m.group(1).strip(), body.split("//")[0].strip())
            return re.sub(r"\s*##\s*", "", new)

        text = re.sub(rf"\b{name}\(([^(),\n]*)\)(?! +asfloat\()", put, define.sub(GONE, text, count=1))
    return text


class Parser:
    """parse() gives the top level: nodes `func`, `struct`, `cbuffer`, `decl`. `macros` holds the #define lines.

    Expressions: id(name) num(text) str un(op,x) post(op,x) bin(op,l,r) asg(op,l,r) tern(c,t,f) call(f,args,template)
    mem(x,name) idx(x,i) cast(Type,x) par(x) init(list) comma(l,r).
    Statements: decl(names) expr(x) if(c,t,f) for(init,(cond,step),body) while(c,body) do(body,c) switch(c,body)
    case(x) label ret(x) jump(word) block(list) empty.
    """

    def __init__(self, text: str, name: str, structs: set[str] = frozenset(), words: dict[str, str] | None = None):
        self.text, self.name = text, name
        self.structs = set(structs)
        self.words = dict(words or {})  # macros that stand for a modifier
        self.macros: dict[str, Macro] = {}
        self.toks: list[tuple[str, str, int, int]] = []
        self.i = 0
        self._lex()

    def error(self, message: str, at: int | None = None) -> HlslError:
        at = at if at is not None else self.toks[min(self.i, len(self.toks) - 1)][2]
        return HlslError(message, self.text.count("\n", 0, at) + 1, self.name)

    # Tokens

    def _lex(self, start: int = 0, end: int | None = None, keep: list | None = None) -> None:
        text, pos = self.text, start
        end = len(text) if end is None else end
        toks = self.toks if keep is None else keep
        match = TOKEN.match
        while pos < end:
            if text[pos] == "#" and keep is None:
                if text[text.rfind("\n", 0, pos) + 1 : pos].strip():
                    raise self.error("# inside a line", pos)
                stop = text.find("\n", pos)
                stop = end if stop < 0 else stop
                self._directive(pos, stop)
                pos = stop
                continue
            m = match(text, pos, end)
            if not m:
                raise self.error(f"unknown character {text[pos]!r}", pos)
            kind = m.lastgroup
            if kind != "ws":
                word = m.group()
                if kind == "id" and word in self.words:
                    word = self.words[word]
                toks.append((kind, word, pos, m.end()))
            pos = m.end()
        if keep is None:
            toks.append(("end", "", end, end))

    def _directive(self, start: int, stop: int) -> None:
        line = self.text[start:stop]
        if line.rstrip().endswith("\\"):
            raise self.error("a directive of several lines", start)
        m = re.match(r"#\s*define\s+(\w+)(\(([^)]*)\))?", line)
        if not m:
            return
        name, params = m.group(1), m.group(3)
        body = line[m.end() :].split("//")[0]
        if params is None and body.strip() in MODIFIERS:
            self.words[name] = body.strip()
            return
        names = None if params is None else [p.strip() for p in params.split(",")]
        s = start + m.end() + len(body) - len(body.lstrip())
        self.macros[name] = Macro(name, names, None, s, start + m.end() + len(body.rstrip()))

    def macro_body(self, macro: Macro) -> Node | None:
        """The body as an expression, or None for one that is a declaration or no expression."""
        toks: list = []
        self._lex(macro.s, macro.e, toks)
        toks.append(("end", "", macro.e, macro.e))
        saved, self.toks, self.i = (self.toks, self.i), toks, 0
        try:
            node = self.expr() if toks[0][0] != "end" else None
            return node if self.toks[self.i][0] == "end" else None
        except HlslError:
            return None
        finally:
            self.toks, self.i = saved

    def at(self, word: str) -> bool:
        t = self.toks[self.i]
        return t[1] == word and t[0] != "str"

    def take(self, word: str) -> bool:
        if self.toks[self.i][1] == word:
            self.i += 1
            return True
        return False

    def need(self, word: str) -> tuple:
        t = self.toks[self.i]
        if t[1] != word:
            raise self.error(f"expected {word!r}, found {t[1]!r}")
        self.i += 1
        return t

    def ident(self) -> tuple:
        t = self.toks[self.i]
        if t[0] != "id":
            raise self.error(f"expected a name, found {t[1]!r}")
        self.i += 1
        return t

    # Types and declarations

    def is_type(self, i: int) -> bool:
        t = self.toks[i]
        return t[0] == "id" and (t[1] in BUILTIN_TYPES or t[1] in self.structs or t[1] in TEMPLATE_TYPES)

    def starts_declaration(self) -> bool:
        t = self.toks[self.i]
        if t[0] != "id":
            return False
        if t[1] in MODIFIERS:
            return True
        n = self.toks[self.i + 1]
        if n[0] == "id":
            return self.is_type(self.i)
        return n[1] == "<" and t[1] in TEMPLATE_TYPES

    def type(self) -> Type:
        mods = []
        while self.toks[self.i][1] in MODIFIERS:
            mods.append(self.toks[self.i][1])
            self.i += 1
        if not self.is_type(self.i):
            raise self.error(f"unknown type {self.toks[self.i][1]!r}")
        t = self.ident()
        end, args = t[3], ""
        if t[1] in TEMPLATE_TYPES and self.at("<"):
            begin = self.toks[self.i][3]
            while not self.at(">"):
                if self.toks[self.i][1] in (";", "{", ""):
                    raise self.error("template arguments without an end")
                self.i += 1
            args = self.text[begin : self.toks[self.i][2]].strip()
            end = self.toks[self.i][3]
            self.i += 1
        return Type(t[1], args, t[2], end, mods)

    def declarator(self, type_: Type, value: bool = True) -> Name:
        t = self.ident()
        dims, init, place = [], None, ""
        while self.take("["):
            dims.append(None if self.at("]") else self.expr())
            self.need("]")
        if self.at(":"):
            begin = self.toks[self.i][3]
            while self.toks[self.i][1] not in (";", ",", "=") or self._inside(begin):
                if self.toks[self.i][1] in (")", "{") and not self._inside(begin):
                    break
                self.i += 1
            place = self.text[begin : self.toks[self.i - 1][3]].strip()
        if value and self.take("="):
            init = self.initializer()
        return Name(t[1], t[2], t[3], dims, init, place, type_, self.toks[self.i - 1][3])

    def _inside(self, begin: int) -> bool:
        piece = self.text[begin : self.toks[self.i][2]]
        return piece.count("(") > piece.count(")")

    def initializer(self) -> Node:
        if not self.at("{"):
            return self.assignment()
        begin = self.need("{")[2]
        items = []
        while not self.at("}"):
            items.append(self.initializer())
            if not self.take(","):
                break
        return Node("init", begin, self.need("}")[3], items)

    def declaration(self) -> Node:
        begin = self.toks[self.i][2]
        type_ = self.type()
        names = [self.declarator(type_)]
        while self.take(","):
            names.append(self.declarator(type_))
        return Node("decl", begin, self.need(";")[3], names)

    # Top level

    def parse(self) -> list[Node]:
        out = []
        while self.toks[self.i][0] != "end":
            node = self.top()
            if node is not None:
                out.append(node)
        return out

    def attributes(self) -> None:
        while self.at("["):
            depth = 0
            while True:
                depth += self.at("[") - self.at("]")
                if self.toks[self.i][0] == "end":
                    raise self.error("an attribute without an end")
                self.i += 1
                if depth == 0:
                    break

    def top(self) -> Node | None:
        if self.take(";"):
            return None
        self.attributes()
        begin = self.toks[self.i][2]
        if self.at("struct"):
            return self.struct()
        if self.at("cbuffer"):
            return self.cbuffer()
        if self.take("typedef"):
            self.type()
            self.structs.add(self.ident()[1])
            while not self.take(";"):
                self.i += 1
            return None
        type_ = self.type()
        if self.toks[self.i + 1][1] == "(":
            return self.function(begin, type_)
        names = [self.declarator(type_)]
        while self.take(","):
            names.append(self.declarator(type_))
        return Node("decl", begin, self.need(";")[3], names)

    def struct(self) -> Node:
        begin = self.need("struct")[2]
        name = self.ident()[1]
        self.structs.add(name)
        fields = self.fields()
        return Node("struct", begin, self.need(";")[3], name, fields)

    def cbuffer(self) -> Node:
        begin = self.need("cbuffer")[2]
        name = self.ident()[1]
        self.need(":")
        place = self.toks[self.i][2]
        while not self.at("{"):
            self.i += 1
        place = self.text[place : self.toks[self.i][2]].strip()
        fields = self.fields()
        end = self.toks[self.i - 1][3]
        if self.at(";"):
            end = self.need(";")[3]
        return Node("cbuffer", begin, end, name, fields, place)

    def fields(self) -> list[Name]:
        self.need("{")
        out = []
        while not self.at("}"):
            type_ = self.type()
            out.append(self.declarator(type_, False))
            while self.take(","):
                out.append(self.declarator(type_, False))
            self.need(";")
        self.need("}")
        return out

    def function(self, begin: int, type_: Type) -> Node:
        name = self.ident()
        self.need("(")
        params = []
        while not self.at(")"):
            self.attributes()
            params.append(self.declarator(self.type()))
            if not self.take(","):
                break
        self.need(")")
        if self.at(":"):
            while not self.at("{"):
                self.i += 1
        if self.at(";"):
            return Node("func", begin, self.need(";")[3], (type_, name[1], name[2], name[3]), params, None)
        body = self.block()
        return Node("func", begin, body.e, (type_, name[1], name[2], name[3]), params, body)

    # Statements

    def block(self) -> Node:
        begin = self.need("{")[2]
        items = []
        while not self.at("}"):
            if self.toks[self.i][0] == "end":
                raise self.error("a block without an end")
            items.append(self.statement())
        return Node("block", begin, self.need("}")[3], items)

    def statement(self) -> Node:
        kind, word, begin, end = self.toks[self.i]
        if word == "[":
            self.attributes()
            kind, word, begin, end = self.toks[self.i]
        if kind != "id":
            if word == "{":
                return self.block()
            if word == ";":
                self.i += 1
                return Node("empty", begin, end)
        elif word == "if":
            self.i += 1
            self.need("(")
            cond = self.expr()
            self.need(")")
            then = self.statement()
            other = self.statement() if self.take("else") else None
            return Node("if", begin, (other or then).e, cond, then, other)
        elif word == "for":
            self.i += 1
            self.need("(")
            if self.starts_declaration():
                first = self.declaration()
            else:
                first = None if self.at(";") else self.expr()
                self.need(";")
            cond = None if self.at(";") else self.expr()
            self.need(";")
            step = None if self.at(")") else self.expr()
            self.need(")")
            body = self.statement()
            return Node("for", begin, body.e, first, (cond, step), body)
        elif word in ("while", "switch"):
            self.i += 1
            self.need("(")
            cond = self.expr()
            self.need(")")
            body = self.statement()
            return Node(word, begin, body.e, cond, body)
        elif word == "do":
            self.i += 1
            body = self.statement()
            self.need("while")
            self.need("(")
            cond = self.expr()
            self.need(")")
            return Node("do", begin, self.need(";")[3], body, cond)
        elif word == "return":
            self.i += 1
            value = None if self.at(";") else self.expr()
            return Node("ret", begin, self.need(";")[3], value)
        elif word in ("break", "continue", "discard"):
            self.i += 1
            return Node("jump", begin, self.need(";")[3], word)
        elif word in ("case", "default"):
            self.i += 1
            value = self.expr() if word == "case" else None
            return Node("case", begin, self.need(":")[3], value)
        elif self.starts_declaration():
            return self.declaration()
        value = self.expr()
        return Node("expr", begin, self.need(";")[3], value)

    # Expressions

    def expr(self) -> Node:
        left = self.assignment()
        while self.take(","):
            right = self.assignment()
            left = Node("comma", left.s, right.e, left, right)
        return left

    def assignment(self) -> Node:
        left = self.ternary()
        op = self.toks[self.i][1]
        if op in ASSIGN:
            self.i += 1
            right = self.initializer() if self.at("{") else self.assignment()
            return Node("asg", left.s, right.e, op, left, right)
        return left

    def ternary(self) -> Node:
        cond = self.binary(1)
        if not self.take("?"):
            return cond
        yes = self.assignment()
        self.need(":")
        no = self.assignment()
        return Node("tern", cond.s, no.e, cond, yes, no)

    def binary(self, lowest: int) -> Node:
        left = self.unary()
        while True:
            op = self.toks[self.i][1]
            level = BINARY.get(op, 0)
            if level < lowest:
                return left
            self.i += 1
            right = self.binary(level + 1)
            left = Node("bin", left.s, right.e, op, left, right)

    def unary(self) -> Node:
        kind, word, begin, _ = self.toks[self.i]
        if kind == "op":
            if word in ("-", "!", "~", "+", "++", "--"):
                self.i += 1
                x = self.unary()
                return Node("un", begin, x.e, word, x)
            if word == "(" and self.is_type(self.i + 1) and self.toks[self.i + 2][1] in (")", "<"):
                self.i += 1
                type_ = self.type()
                self.need(")")
                x = self.unary()
                return Node("cast", begin, x.e, type_, x)
        return self.postfix()

    def postfix(self) -> Node:
        kind, word, begin, end = self.toks[self.i]
        if word == "(":
            self.i += 1
            x = self.expr()
            node = Node("par", begin, self.need(")")[3], x)
        elif kind == "num" or kind == "str":
            self.i += 1
            node = Node(kind, begin, end, word)
        elif kind == "id":
            self.i += 1
            if word == "vk" and self.take("::"):
                word = "vk::" + self.ident()[1]
                end = self.toks[self.i - 1][3]
            node = Node("id", begin, end, word)
        else:
            raise self.error(f"unexpected {word!r}")
        while True:
            word = self.toks[self.i][1]
            if word == ".":
                self.i += 1
                t = self.ident()
                node = Node("mem", begin, t[3], node, t[1])
            elif word == "[":
                self.i += 1
                x = self.expr()
                node = Node("idx", begin, self.need("]")[3], node, x)
            elif word == "(":
                node = self.call(node, "")
            elif word == "<" and self.toks[self.i + 2][1] == ">" and self.toks[self.i + 3][1] == "(":
                args = self.toks[self.i + 1][1]
                self.i += 3
                node = self.call(node, args)
            elif word in ("++", "--"):
                node = Node("post", begin, self.toks[self.i][3], word, node)
                self.i += 1
            else:
                return node

    def call(self, callee: Node, template: str) -> Node:
        self.need("(")
        args = []
        while not self.at(")"):
            args.append(self.assignment())
            if not self.take(","):
                break
        return Node("call", callee.s, self.need(")")[3], callee, args, template)
