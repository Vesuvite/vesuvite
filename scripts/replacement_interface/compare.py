#!/usr/bin/env python3
"""Compare two folders of compiled shaders: does each pair do the same?

compare.py <before> <after> [--only HASH]...

The two modules of a pair are walked block by block. Every value becomes an expression over constants, bindings and
earlier effects; equal expressions get one number for both modules. A pair is equal when all branches, stores, atomics,
barriers, ray-query calls, wave operations and reads of writable memory come in the same order, in the same blocks, with
the same values. What may differ, because it keeps every bit: names and ids, asuint/asfloat, how often read-only memory
is read, a vector read whole or by component, the operand order of sums and products, bounds and shifts that cannot
change a value (`rules`), `precise` on integers, and the NonUniform mark, whose count is printed."""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

COMMUTATIVE = frozenset(
    "OpIAdd OpFAdd OpIMul OpFMul OpBitwiseAnd OpBitwiseOr OpBitwiseXor OpLogicalAnd OpLogicalOr OpIEqual OpINotEqual "
    "OpFOrdEqual OpFUnordNotEqual OpLogicalEqual OpLogicalNotEqual UMin UMax SMin SMax".split()
)
PLACED = ("OpGroupNonUniform", "OpImageSampleImplicitLod", "OpDPdx", "OpDPdy", "OpFwidth", "OpImageQueryLod")
EFFECT = re.compile(
    r"OpStore|OpImageWrite|OpAtomic|OpControlBarrier|OpMemoryBarrier|OpRayQuery|OpCopyMemory|OpKill"
    r"|OpDemote|OpTerminate|OpEmit|OpFunctionCall|OpSetMesh|OpIsHelper"
)
WHOLE = re.compile(r"OpIAdd|OpISub|OpIMul|OpSNegate|OpBit|OpShift|OpNot|OpLogical")  # not about floats
LINE = re.compile(r"\s*(?:(%\w+) = )?(Op\w+) ?(.*)")
WORD = re.compile(r'"(?:[^"\\]|\\.)*"|\S+')
ALL = 0xFFFFFFFF


class Inst:
    __slots__ = ("id", "op", "args", "type")

    def __init__(self, id_, op, args, type_):
        self.id, self.op, self.args, self.type = id_, op, args, type_


class Module:
    def __init__(self, path: Path):
        run = subprocess.run(
            ["spirv-dis", "--no-header", "--no-indent", "--raw-id", str(path)], capture_output=True, text=True, timeout=600
        )
        if run.returncode:
            raise ValueError(f"{path}: {run.stderr.strip()}")
        self.path = path
        self.defs: dict[str, Inst] = {}
        self.marks: dict[str, list[str]] = {}
        self.names: dict[str, str] = {}
        self.places: dict[str, dict[str, str]] = {}
        self.readonly: set[str] = set()
        self.modes: list[str] = []
        self.capabilities: set[str] = set()
        self.lanes = 0
        self.blocks: list[tuple[str, list[Inst]]] = []
        functions = 0
        for line in run.stdout.splitlines():
            m = LINE.match(line)
            if not m:
                continue
            id_, op, rest = m.groups()
            args = WORD.findall(rest)
            if op == "OpName":
                self.names[args[0]] = args[1]
            elif op == "OpDecorate":
                self._decorate(args)
            elif op == "OpMemberDecorate":
                if args[2] == "NonWritable":
                    self.readonly.add(args[0])
            elif op in ("OpExecutionMode", "OpExecutionModeId"):
                self.modes.append(" ".join(args[1:]))
            elif op == "OpCapability":
                self.capabilities.add(args[0])
            elif op == "OpFunction":
                functions += 1
            elif op == "OpLabel":
                self.blocks.append((id_, []))
            elif id_ is not None:
                own = not op.startswith(("OpType", "OpExtInstImport", "OpString"))
                inst = Inst(id_, op, args[1:] if own else args, args[0] if own else "")
                self.defs[id_] = inst
                if self.blocks:
                    self.blocks[-1][1].append(inst)
            elif self.blocks and op not in ("OpFunctionEnd", "OpLine", "OpNoLine"):
                self.blocks[-1][1].append(Inst("", op, args, ""))
        if functions != 1:
            raise ValueError(f"{path}: {functions} functions, one expected")

    def _decorate(self, args: list[str]) -> None:
        target, what = args[0], args[1:]
        if what[0] == "NonUniform":
            self.lanes += 1
        elif what[0] in ("DescriptorSet", "Binding", "BuiltIn", "Location", "SpecId"):
            self.places.setdefault(target, {})[what[0]] = what[1]
        elif what[0] == "NonWritable":
            self.readonly.add(target)
        elif what[0] not in ("ArrayStride", "Block", "UserSemantic"):
            self.marks.setdefault(target, []).append(" ".join(what))


class Numbers:
    """One number per expression, shared by both modules, with the largest value the expression can have."""

    def __init__(self):
        self.of: dict[tuple, int] = {}
        self.expr: list[tuple] = []
        self.most: list[int] = []

    def put(self, key: tuple) -> int:
        n = self.of.get(key)
        if n is None:
            n = self.of[key] = len(self.expr)
            self.expr.append(key)
            self.most.append(self.bound(key))
        return n

    def const(self, n: int) -> int | None:
        key = self.expr[n]
        return key[1] if key[0] == "const" and len(key) == 3 and key[2] == 32 else None

    def bound(self, key: tuple) -> int:
        op = key[0]
        if op == "const":
            return key[1] if len(key) == 3 and key[2] == 32 else ALL
        if op not in ("UMin", "OpBitwiseAnd", "OpShiftRightLogical", "OpShiftLeftLogical", "OpIAdd"):
            return ALL
        a, b = key[2:4]
        if op in ("UMin", "OpBitwiseAnd"):
            return min(self.most[a], self.most[b])
        if op == "OpIAdd":
            total = self.most[a] + self.most[b]
            return total if total <= ALL else ALL
        by = self.const(b)
        if by is None or by > 31:
            return ALL
        if op == "OpShiftRightLogical":
            return self.most[a] >> by
        return self.most[a] << by if self.most[a] << by <= ALL else ALL

    def rules(self, op: str, marks: tuple, args: tuple) -> int:
        """The number of an operation, after rewriting forms that cannot differ in value."""
        if op in COMMUTATIVE:
            args = tuple(sorted(args))
        if not marks and len(args) == 2:
            a, b = args
            for x, y in ((a, b), (b, a)):
                by = self.const(y)
                if op == "UMin" and by is not None and self.most[x] <= by:
                    return x
                if op == "OpIMul" and by == 4:
                    return self.rules("OpShiftLeftLogical", (), (x, self.put(("const", 2, 32))))
                if op == "OpIAdd" and by == 0:
                    return x
            by = self.const(b)
            if op == "OpShiftRightLogical" and by is not None:
                inner = self.expr[a]
                if inner[0] == "OpShiftLeftLogical" and inner[3] == b and self.most[inner[2]] << by <= ALL:
                    return inner[2]
        return self.put((op, marks, *args))


class Walk:
    """The expressions of one module."""

    def __init__(self, module: Module, numbers: Numbers):
        self.m, self.n = module, numbers
        self.block = {label: i for i, (label, _) in enumerate(module.blocks)}
        self.global_: dict[str, int] = {}
        self.value: dict[str, int] = {}
        self.phi: dict[str, int] = {}
        self.phis = [(i, x) for i, (_, items) in enumerate(module.blocks) for x in items if x.op == "OpPhi"]
        self.effects: list[list[tuple]] = []

    # Types and globals

    def shape(self, id_: str) -> tuple:
        d = self.m.defs[id_]
        if d.op == "OpTypePointer":
            return ("pointer", d.args[0], self.shape(d.args[1]))
        return (d.op, *(self.shape(a) if a in self.m.defs and self.m.defs[a].op.startswith("OpType") else
                        self.constant(a) if a in self.m.defs else a for a in d.args))  # fmt: skip

    def constant(self, id_: str) -> int:
        if id_ in self.global_:
            return self.global_[id_]
        d = self.m.defs[id_]
        t = self.m.defs.get(d.type)
        if d.op in ("OpConstant", "OpConstantNull", "OpConstantTrue", "OpConstantFalse", "OpUndef"):
            n = self._scalar(d, t)
        elif d.op == "OpConstantComposite":
            n = self.n.put(("OpCompositeConstruct", (), *(self.constant(a) for a in d.args)))
        elif d.op == "OpVariable":
            n = self.variable(d)
        else:
            n = self.n.put((d.op, *map(str, d.args), str(self.m.places.get(id_))))
        self.global_[id_] = n
        return n

    def _scalar(self, d: Inst, t: Inst) -> int:
        if t.op in ("OpTypeVector", "OpTypeArray") and d.op != "OpUndef":
            count = int(t.args[1]) if t.op == "OpTypeVector" else int(self.m.defs[t.args[1]].args[0])
            part = self._scalar(d, self.m.defs[t.args[0]])
            return self.n.put(("OpCompositeConstruct", (), *([part] * count)))
        if d.op == "OpUndef":
            return self.n.put(("undefined",))
        if t.op == "OpTypeBool":
            return self.n.put(("const", int(d.op == "OpConstantTrue"), "bool"))
        width = int(t.args[0]) if t.op in ("OpTypeInt", "OpTypeFloat") else 0
        if d.op == "OpConstantNull":
            return self.n.put(("const", 0, width) if width else ("null", self.shape(d.type)))
        return self.n.put(("const", number_bits(d.args[0], t.op, width), width))

    def variable(self, d: Inst) -> int:
        place = self.m.places.get(d.id)
        kind = d.args[0]
        pointee = self.m.defs[self.m.defs[d.type].args[1]]
        fixed = kind in ("Uniform", "UniformConstant", "Input", "PushConstant")
        if kind == "StorageBuffer":
            inner = self.m.defs[pointee.args[0]] if pointee.op == "OpTypeRuntimeArray" else pointee
            fixed = d.id in self.m.readonly or inner.id in self.m.readonly
        if place is None:
            return self.n.put(("variable", kind, fixed, self.m.names.get(d.id, ""), self.shape(d.type)))
        shape = "" if kind == "Uniform" else self.shape(d.type)
        return self.n.put(("variable", kind, fixed, tuple(sorted(place.items())), shape))

    # Values

    def of(self, id_: str) -> int:
        v = self.value.get(id_)
        if v is not None:
            return v
        return self.phi[id_] if id_ in self.phi else self.constant(id_)

    def fixed(self, pointer: int) -> bool:
        key = self.n.expr[pointer]
        return key[2] if key[0] == "variable" else key[0] == "place" and self.fixed(key[1])

    def place(self, base: int, path: tuple) -> int:
        key = self.n.expr[base]
        if key[0] == "place":
            return self.n.put(("place", key[1], *key[2:], *path))
        return self.n.put(("place", base, *path)) if path else base

    def extract(self, whole: int, path: list[str]) -> int:
        key = self.n.expr[whole]
        for at, part in enumerate(path):
            if key[0] == "OpCompositeConstruct" and int(part) + 2 < len(key):
                whole = key[int(part) + 2]
                key = self.n.expr[whole]
            elif key[0] == "load":
                rest = tuple(self.n.put(("const", int(p), 32)) for p in path[at:])
                return self.n.put(("load", self.place(key[1], rest)))
            else:
                return self.n.put(("part", whole, *path[at:]))
        return whole

    def pure(self, x: Inst, block: int) -> int | None:
        op, args = x.op, x.args
        marks = tuple(sorted(self.m.marks.get(x.id, ())))
        if marks and WHOLE.match(op):
            marks = tuple(m for m in marks if m != "NoContraction")
        if op in ("OpBitcast", "OpCopyObject"):
            return self.of(args[0])
        if op == "OpExtInst":
            op, args = args[1], args[2:]
        if op in ("OpAccessChain", "OpInBoundsAccessChain"):
            return self.place(self.of(args[0]), tuple(self.of(a) for a in args[1:]))
        if op == "OpLoad":
            pointer = self.of(args[0])
            return self.n.put(("load", pointer)) if self.fixed(pointer) else None
        if op == "OpCompositeExtract":
            return self.extract(self.of(args[0]), args[1:])
        if op == "OpVectorShuffle":
            a, b = self.of(args[0]), self.of(args[1])
            count = int(self.m.defs[self.m.defs[self.type_of(args[0])].id].args[1])
            parts = [self.extract(a, [i]) if int(i) < count else self.extract(b, [str(int(i) - count)]) for i in args[2:]]
            return self.n.put(("OpCompositeConstruct", (), *parts))
        if op == "OpImageRead" or EFFECT.match(op):
            return None
        numbers = tuple(self.of(a) if a.startswith("%") else a for a in args)
        if op.startswith(PLACED):
            return self.n.put((op, marks, block, *numbers))
        if op == "OpSampledImage" or op.startswith(("OpImage", "OpConvert", "OpUConvert", "OpSConvert", "OpFConvert")):
            return self.n.put((op, marks, self.shape(x.type), *numbers))
        if all(isinstance(a, int) for a in numbers):
            return self.n.rules(op, marks, numbers)
        return self.n.put((op, marks, *numbers))

    def type_of(self, id_: str) -> str:
        return self.m.defs[id_].type

    def round(self) -> None:
        """Computes all expressions with the numbers the phis have now, then gives the phis new ones."""
        self.value, self.effects = {}, []
        for i, (_, items) in enumerate(self.m.blocks):
            effects: list[tuple] = []
            for x in items:
                if x.op == "OpPhi" or x.op == "OpVariable":
                    if x.op == "OpVariable":
                        self.value[x.id] = self.variable(x)
                    continue
                n = self.pure(x, i) if x.id else None
                if n is not None:
                    self.value[x.id] = n
                    continue
                words = tuple(
                    ("block", self.block[a]) if a in self.block else self.of(a) if a.startswith("%") else a for a in x.args
                )
                if x.op == "OpExtInst":
                    words = words[1:]
                effect = (x.op, tuple(sorted(self.m.marks.get(x.id, ()))), *words)
                if x.id:
                    self.value[x.id] = self.n.put(("effect", i, len(effects), x.op))
                effects.append(effect)
            self.effects.append(effects)

    def next_phis(self) -> dict[str, int]:
        new = {}
        for i, x in self.phis:
            pairs = zip(x.args[::2], x.args[1::2])
            sources = tuple(sorted((self.block[label], self.of(v)) for v, label in pairs))
            if len({v for _, v in sources}) == 1:
                new[x.id] = sources[0][1]
            else:
                new[x.id] = self.n.put(("phi", i, sources))
        return new


def number_bits(text: str, kind: str, width: int) -> int:
    import struct

    if kind == "OpTypeInt":
        return int(text, 0) & ((1 << width) - 1)
    value = float.fromhex(text) if "0x" in text else float(text)
    if "0x" in text and "p+128" in text.lower():  # spirv-dis writes infinities and NaNs so
        sign = 0x80000000 if text.startswith("-") else 0
        mantissa = text.lower().split("0x1")[1].split("p")[0].lstrip(".").ljust(6, "0")
        return sign | 0x7F800000 | (int(mantissa[:6] or "0", 16) >> 1)
    code = {16: "<e", 32: "<f", 64: "<d"}[width]
    return int.from_bytes(struct.pack(code, value), "little")


def compare(before: Path, after: Path) -> tuple[bool, str]:
    """(equal, what differs or what may be known)."""
    a, b = Module(before), Module(after)
    note = f"NonUniform marks {a.lanes} -> {b.lanes}" if a.lanes != b.lanes else ""
    if sorted(a.modes) != sorted(b.modes):
        return False, f"execution modes {sorted(a.modes)} != {sorted(b.modes)}"
    if a.capabilities != b.capabilities:
        note = f"{note} capabilities {sorted(a.capabilities ^ b.capabilities)}".strip()
    if len(a.blocks) != len(b.blocks):
        return False, f"{len(a.blocks)} blocks != {len(b.blocks)}"
    numbers = Numbers()
    walks = Walk(a, numbers), Walk(b, numbers)
    for w in walks:
        w.phi = {x.id: numbers.put(("phi", i)) for i, x in w.phis}
    classes = -1
    while True:
        for w in walks:
            w.round()
        found = [w.next_phis() for w in walks]
        count = len({(w.phi[k], v) for w, new in zip(walks, found) for k, v in new.items()})
        if count == classes:
            break
        classes = count
        for w, new in zip(walks, found):
            w.phi = new
    for i, (x, y) in enumerate(zip(walks[0].effects, walks[1].effects)):
        if x != y:
            at = next((k for k, (p, q) in enumerate(zip(x, y)) if p != q), min(len(x), len(y)))
            one, two = (repr(z[at])[:160] if at < len(z) else "nothing" for z in (x, y))
            return False, f"block {i}, effect {at} of {len(x)}/{len(y)}: {one} != {two}"
    return True, note


def pair(names: tuple[Path, Path]) -> tuple[str, bool, str]:
    sys.setrecursionlimit(100000)
    try:
        return names[0].stem, *compare(*names)
    except (ValueError, KeyError, subprocess.TimeoutExpired) as e:
        return names[0].stem, False, f"cannot be compared: {type(e).__name__} {e}"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("before", type=Path)
    ap.add_argument("after", type=Path)
    ap.add_argument("--only", action="append", default=[])
    ap.add_argument("--jobs", type=int, default=4)
    a = ap.parse_args()
    files = [p for p in sorted(a.before.glob("*.spv")) if not a.only or p.name.split(".")[0] in a.only]
    missing = [p.stem for p in files if not (a.after / p.name).exists()]
    pairs = [(p, a.after / p.name) for p in files if (a.after / p.name).exists()]
    equal = 0
    with ProcessPoolExecutor(min(a.jobs, 4)) as pool:
        for stem, same, text in pool.map(pair, pairs):
            equal += same
            print(f"{'equal    ' if same else 'DIFFERENT'} {stem} {text}", flush=True)
    for stem in missing:
        print(f"MISSING   {stem}")
    print(f"equal {equal} / {len(files)}")
    return 0 if files and equal == len(files) else 1


if __name__ == "__main__":
    sys.exit(main())
