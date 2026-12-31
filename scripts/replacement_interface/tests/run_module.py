"""Runs a small compiled compute shader for one lane, to test what a fixture reads. An instruction, a buffer or an address it does
not know is an error."""

from __future__ import annotations

import struct
import sys
from dataclasses import dataclass, field
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from compare import Inst, Module, number_bits  # noqa: E402

BUFFERS, TABLE = ("0", "2"), ("3", "0")  # set and binding: storage buffers, persistent table as a uniform buffer
BITS = {
    "OpIAdd": lambda a, b: a + b, "OpISub": lambda a, b: a - b, "OpIMul": lambda a, b: a * b, "OpUDiv": lambda a, b: a // b,
    "OpBitwiseAnd": lambda a, b: a & b, "OpBitwiseOr": lambda a, b: a | b, "OpShiftLeftLogical": lambda a, b: a << b,
    "OpShiftRightLogical": lambda a, b: a >> b, "OpIEqual": lambda a, b: a == b, "OpINotEqual": lambda a, b: a != b,
    "OpULessThan": lambda a, b: a < b, "OpUGreaterThan": lambda a, b: a > b, "OpLogicalAnd": lambda a, b: a and b,
    "OpLogicalOr": lambda a, b: a or b, "UMin": min, "UMax": max,
}  # fmt: skip


@dataclass
class Card:
    """What the shader can reach. `memory`: dword per address. `buffers`: slot -> address and size of a storage buffer; no other
    slot shows one, and its reads give 0."""

    push: list[int]
    memory: dict[int, int] = field(default_factory=dict)
    buffers: dict[int, tuple[int, int]] = field(default_factory=dict)
    table: int = 0  # address of the persistent table

    def put(self, at: int, data: bytes) -> None:
        for i, (word,) in enumerate(struct.iter_unpack("<I", data)):
            self.memory[at + 4 * i] = word

    def read(self, at: int) -> int:
        if at not in self.memory:
            raise MemoryError(f"a read of {at:#x}, where nothing is")
        return self.memory[at]


class Lane:
    def __init__(self, module: Module, card: Card, id_: tuple[int, int, int]):
        self.m, self.card, self.id = module, card, id_
        self.value: dict[str, object] = {}
        self.local: dict[tuple, object] = {}

    def width(self, type_: str) -> int:
        d = self.m.defs[type_]
        return self.width(d.args[0]) if d.op == "OpTypeVector" else int(d.args[0]) if d.op == "OpTypeInt" else 1

    def of(self, id_: str):
        if id_ in self.value:
            return self.value[id_]
        d = self.m.defs[id_]
        if d.op == "OpVariable":
            return (id_,)
        if d.op == "OpConstantComposite":
            return [self.of(a) for a in d.args]
        if d.op == "OpConstant":
            return number_bits(d.args[0], self.m.defs[d.type].op, int(self.m.defs[d.type].args[0]))
        if d.op in ("OpConstantTrue", "OpConstantFalse"):
            return int(d.op == "OpConstantTrue")
        if d.op in ("OpConstantNull", "OpUndef") and self.m.defs[d.type].op != "OpTypeVector":
            return 0
        raise NotImplementedError(d.op)

    def parts(self, type_: str) -> int:
        d = self.m.defs[type_]
        return int(d.args[1]) if d.op == "OpTypeVector" else 1

    def load(self, pointer, count: int):
        if isinstance(pointer, int):
            words = [self.card.read(pointer + 4 * i) for i in range(count)]
            return words if count > 1 else words[0]
        variable, *path = pointer
        d = self.m.defs[variable]
        place = self.m.places.get(variable, {})
        where = place.get("DescriptorSet"), place.get("Binding")
        if d.args[0] == "PushConstant":
            return self.card.push[path[1]]
        if d.args[0] == "Input":
            return self.id[path[0]] if path else list(self.id)
        if where == TABLE:
            row = [self.card.read(self.card.table + 16 * path[1] + 4 * i) for i in range(4)]
            return row[path[2]] if len(path) > 2 else row
        if where == BUFFERS:
            at, size = self.card.buffers.get(path[0], (0, 0))
            return self.card.read(at + 4 * path[2]) if 4 * path[2] + 4 <= size else 0
        for i in range(len(pointer), 0, -1):  # stored as a whole, read in part
            if pointer[:i] in self.local:
                x = self.local[pointer[:i]]
                for part in pointer[i:]:
                    x = x[part]
                return x
        raise KeyError(f"{pointer} is read before it is written")

    def store(self, pointer, x) -> None:
        place = self.m.places.get(pointer[0], {})
        if (place.get("DescriptorSet"), place.get("Binding")) == BUFFERS:
            at, size = self.card.buffers[pointer[1]]
            if 4 * pointer[3] + 4 <= size:
                self.card.memory[at + 4 * pointer[3]] = x
        else:
            self.local[pointer] = x

    def step(self, x: Inst):
        op, a = x.op, x.args
        if op == "OpExtInst":
            op, a = a[1], a[2:]
        if op == "OpLoad":
            return self.load(self.of(a[0]), self.parts(x.type))
        if op in ("OpAccessChain", "OpInBoundsAccessChain"):
            return (*self.of(a[0]), *(self.of(i) for i in a[1:]))
        if op in ("OpBitcast", "OpCopyObject", "OpConvertUToPtr", "OpUConvert"):
            return self.of(a[0])
        if op == "OpCompositeExtract":
            return self.of(a[0])[int(a[1])]
        if op == "OpCompositeConstruct":
            return [self.of(i) for i in a]
        if op == "OpSelect":
            c, p, q = map(self.of, a)
            return [u if k else v for k, u, v in zip(c, p, q)] if isinstance(c, list) else p if c else q
        if op == "OpLogicalNot":
            return int(not self.of(a[0]))
        if op in BITS:
            p, q = map(self.of, a)
            return int(BITS[op](p, q)) & ((1 << max(self.width(x.type), 1)) - 1)
        raise NotImplementedError(f"{op} {a}")

    def run(self) -> None:
        blocks = {label: items for label, items in self.m.blocks}
        label, before = self.m.blocks[0][0], ""
        for _ in range(10000):
            phis = {x.id: self.of(x.args[x.args.index(before) - 1]) for x in blocks[label] if x.op == "OpPhi"}
            self.value.update(phis)
            for x in blocks[label]:
                if x.op in ("OpPhi", "OpSelectionMerge", "OpLoopMerge", "OpVariable"):
                    continue
                if x.op == "OpStore":
                    self.store(self.of(x.args[0]), self.of(x.args[1]))
                elif x.op == "OpReturn":
                    return
                elif x.op == "OpBranch":
                    label, before = x.args[0], label
                elif x.op == "OpBranchConditional":
                    label, before = x.args[1 if self.of(x.args[0]) else 2], label
                else:
                    self.value[x.id] = self.step(x)
        raise RuntimeError("the shader does not end")


def run(module: Module, card: Card, id_: tuple[int, int, int] = (0, 0, 0)) -> None:
    Lane(module, card, id_).run()
