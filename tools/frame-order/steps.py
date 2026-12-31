"""Reads a `VSV_FRAME_ORDER` file into the steps each frame ran, in submission order."""

import json
from dataclasses import dataclass, field

VERSION = 1
SHORT = 256  # bytes: what an address without a length is taken for when only what was seen counts
STRUCTURES = 1 << 200
HOST = 1 << 201

COMPUTE, DRAW, COPY, CLEAR, BUILD, OTHER = "compute", "draw", "copy", "clear", "build", "other"
CLASS_OF_OP = {"dispatch": COMPUTE, "draw": DRAW, "mesh": DRAW, "copy": COPY, "resolve": COPY, "query": COPY, "clear": CLEAR, "build": BUILD, "build copy": BUILD}


def class_of_work(name):
    """The class of a command by the recorder's name for it; `None` for the layer's own passes."""
    if name == "dispatches":
        return COMPUTE
    if name == "draws":
        return DRAW
    head = name.split(":", 1)[0]
    if head in ("copy", "query"):
        return COPY
    if head == "clear":
        return CLEAR
    if head == "acceleration structure":
        return BUILD
    return None


@dataclass(frozen=True)
class Range:
    """A range of memory; `sub` cuts an image to mips, slices and planes, each (first, count)."""

    at: int
    end: int
    kind: str
    shape: tuple = ()
    sub: tuple = ()

    def meets(self, other):
        if self.at >= other.end or other.at >= self.end:
            return False
        if self.shape and self.shape == other.shape and self.at == other.at:
            return all(a < b + n and b < a + m for (a, m), (b, n) in zip(self.sub, other.sub))
        return True

    def covers(self, other):
        if self.shape and self.shape == other.shape and self.at == other.at:
            return all(a <= b and b + n <= a + m for (a, m), (b, n) in zip(self.sub, other.sub))
        whole = not self.sub or all(a == 0 and m >= 1 << 32 for a, m in self.sub)
        return whole and self.at <= other.at and other.end <= self.end


def make_range(r):
    kind, at = r["k"], r["at"]
    if kind == "rtas":
        return Range(STRUCTURES + at, STRUCTURES + at + 1, kind)
    if kind == "host":
        base = HOST + (r["h"] << 64)
        return Range(base + at, base + at + max(r["len"], 1), kind)
    if kind == "img":
        sub = tuple((a, n if n < 0xFFFFFFFF else 1 << 33) for a, n in (r["mips"], r["slices"], r["planes"]))
        return Range(at, at + max(r["len"], 1), kind, tuple(r["shape"]), sub)
    return Range(at, at + r["len"], kind)


@dataclass
class Use:
    res: int
    via: str
    reads: bool
    writes: bool
    open: bool
    whole: bool


@dataclass(frozen=True)
class Unknown:
    why: str
    at: int
    flags: frozenset  # rb ri wb wi


@dataclass
class Step:
    kind: str
    cls: str
    name: str
    program: int | None = None
    args: tuple = ()
    indirect: bool = False
    constants: int = 0
    uses: list = field(default_factory=list)
    unknown: set = field(default_factory=set)
    queue: str = "direct"
    submission: int = 0
    run: int = 0
    ours: bool = False
    ms: float = 0.0
    works: int = 0
    segment: int = 0  # barrier commands and submissions ahead of it
    parts: list = field(default_factory=list)  # the draws a pass is made of

    def targets(self):
        return frozenset(u.res for u in self.uses if u.via in ("rtv", "dsv") and u.writes)


@dataclass
class Barrier:
    """A barrier command between segment `segment` and the next."""

    segment: int
    asks: list  # (who, it named ALL_COMMANDS)
    all_commands: bool
    layout: bool
    ms: float
    ends_submission: bool = False


@dataclass
class Frame:
    number: int
    steps: list = field(default_factory=list)
    barriers: list = field(default_factory=list)
    submissions: int = 0
    lists: int = 0
    unlogged: int = 0
    layer_rows: dict = field(default_factory=dict)  # name of a list of the layer's own: ms
    unlisted: dict = field(default_factory=dict)
    edges: list = field(default_factory=list)
    contents: dict = field(default_factory=dict)  # (submission, resource): hash or None


@dataclass
class Trace:
    programs: dict = field(default_factory=dict)
    ranges: list = field(default_factory=list)
    frames: list = field(default_factory=list)
    head: dict = field(default_factory=dict)
    end: dict | None = None

    def program_name(self, i):
        return "" if i is None else self.programs[i][0]

    def stages(self, i):
        return [] if i is None else self.programs[i][1]


def program_label(p):
    """The title's shader name with its hash, or the pipeline's."""
    stages = [f"{s[2] or s[0]} {s[1][:8]}" for s in p["stages"]]
    return " + ".join(stages) or p["name"]


class Walk:
    """Goes through one frame's lists in the order they ran."""

    def __init__(self, trace, frame):
        self.trace, self.frame = trace, frame
        self.segment = 0
        self.asks = []

    def use(self, u):
        res, via, mode = u
        return Use(res, via, "r" in mode, "w" in mode, "o" in mode, "f" in mode)

    def step(self, e, sub):
        kind = e["op"]
        ours = kind.startswith("ours: ")
        name = kind if e.get("p") is None else self.trace.program_name(e["p"])
        return Step(
            kind=kind, cls=COPY if ours else CLASS_OF_OP.get(kind, OTHER), name=name, program=e.get("p"), args=tuple(e["args"]),
            indirect=bool(e.get("ind")), constants=e["c"], uses=[self.use(u) for u in e["r"]],
            unknown={Unknown(w, at, frozenset(f)) for w, at, f in e.get("u", [])},
            queue=sub["queue"], submission=sub["n"], ours=ours, segment=self.segment,
        )

    def linked(self, step, helper, before):
        """The layer's own pass `helper` for `step`: what it leaves, `step` reads (or the other way round behind it)."""
        res = len(self.trace.ranges)
        self.trace.ranges.append(Range(HOST + (1 << 100) + res, HOST + (1 << 100) + res + 1, "host"))
        step.uses.append(Use(res, "layer", before, not before, False, False))
        helper.uses.append(Use(res, "layer", not before, before, False, False))

    def barrier(self, name, ms):
        all_commands, layout = ", all commands" in name, "layout" in name
        self.frame.barriers.append(Barrier(self.segment, self.asks, all_commands, layout, ms))
        self.asks = []
        self.segment += 1

    def list(self, sub, index, log, ns, layer=None):
        frame = self.frame
        cost = [n / 1e6 for n in ns]
        in_stretch = {}
        for e in log:
            if "w" in e and not e["w"].startswith("barrier"):
                in_stretch[e["s"]] = in_stretch.get(e["s"], 0) + 1
        current, copies, started = None, [], set()
        for e in log:
            if "a" in e:
                self.asks.append((e["a"] if layer is None or e["a"] != "layer" else layer, bool(e["all"])))
            elif "op" in e:
                current, copies = self.step(e, sub), []
                current.run = index
                frame.steps.append(current)
            elif "to" in e:
                copies.append(e)
            elif "w" in e:
                ms = cost[e["s"]] if e["s"] < len(cost) else 0.0
                if e["w"].startswith("barrier"):
                    self.barrier(e["w"], ms if layer is None else 0.0)
                    continue
                cls = class_of_work(e["w"])
                if layer is not None or (cls == COPY and copies and not (current and (current.ours or current.cls in (COPY, BUILD, CLEAR)))):
                    name = layer or "ours: copy in a title list"
                    owner = Step(kind=name, cls=COPY, name=name, queue=sub["queue"], submission=sub["n"], run=index, ours=True, segment=self.segment)
                    for c in copies:
                        owner.uses += [Use(c["to"], "copy", False, True, False, False), Use(c["from"], "copy", True, False, False, False)]
                    frame.steps.append(owner)
                elif current is None:
                    current = owner = Step(kind="unnamed", cls=cls or OTHER, name=f"unnamed {e['w']}", run=index, segment=self.segment, ours=cls is None, queue=sub["queue"], submission=sub["n"])
                    owner.unknown.add(Unknown("lost", 0, frozenset(("rb", "ri", "wb", "wi"))))
                    frame.steps.append(owner)
                elif cls is None and not current.ours:
                    name = e["w"].replace("layer: ", "ours: ", 1)
                    owner = Step(kind=name, cls=COMPUTE, name=name, queue=sub["queue"], submission=sub["n"], run=index, ours=True, segment=self.segment)
                    self.linked(current, owner, id(current) not in started)
                    frame.steps.insert(frame.steps.index(current), owner) if id(current) not in started else frame.steps.append(owner)
                else:
                    owner = current
                copies = []
                if id(owner) not in started:
                    # A barrier its own bind asked for stands ahead of its first command.
                    started.add(id(owner))
                    owner.segment = self.segment
                owner.works += 1
                owner.ms += ms / in_stretch[e["s"]]

    def submission(self, sub):
        frame = self.frame
        frame.submissions += 1
        for res, content in sub["hash"]:
            frame.contents[(sub["n"], res)] = content
        layers = sorted(sub["layers"], key=lambda l: l["before"])
        for i in range(len(sub["lists"]) + 1):
            for layer in [l for l in layers if l["before"] == i]:
                name = layer["name"].replace("layer: ", "ours: ", 1)
                frame.layer_rows[name] = frame.layer_rows.get(name, 0.0) + sum(layer["ns"]) / 1e6
                self.list(sub, -1, layer["log"], layer["ns"], layer=name)
            if i < len(sub["lists"]):
                l = sub["lists"][i]
                frame.lists += bool(l["log"])
                frame.unlogged += not l["logged"]
                self.list(sub, l["run"], l["log"], l["ns"])
        frame.barriers.append(Barrier(self.segment, self.asks or [("end of submission", True)], True, False, 0.0, ends_submission=True))
        self.asks = []
        self.segment += 1


def join_draws(steps):
    """Draws into the same targets with no barrier between are one pass: the card orders them itself."""
    out = []
    for s in steps:
        last = out[-1] if out else None
        if s.cls == DRAW and not s.ours and last is not None and last.cls == DRAW and last.parts and (last.segment, last.submission, last.run) == (s.segment, s.submission, s.run) and last.targets() == s.targets():
            last.parts.append(s)
            known = {(u.res, u.via): u for u in last.uses}
            for u in s.uses:
                k = known.get((u.res, u.via))
                if k is None:
                    last.uses.append(Use(**vars(u)))
                else:
                    k.reads, k.writes = k.reads or u.reads, k.writes or u.writes
            last.unknown |= s.unknown
            last.ms += s.ms
            last.works += s.works
        elif s.cls == DRAW and not s.ours:
            whole = Step(**{**vars(s), "parts": [s], "uses": [Use(**vars(u)) for u in s.uses], "unknown": set(s.unknown)})
            out.append(whole)
        else:
            out.append(s)
    return out


def read(lines):
    trace, subs, frames = Trace(), [], {}
    for line in lines:
        if not line.strip():
            continue
        e = json.loads(line)
        t = e["t"]
        if t == "head":
            if e["v"] != VERSION:
                raise SystemExit(f"the file has version {e['v']}, this program reads {VERSION}")
            trace.head = e
        elif t == "prog":
            trace.programs[e["id"]] = (program_label(e), e["stages"])
        elif t == "res":
            assert e["id"] == len(trace.ranges), "resources are numbered in order"
            trace.ranges.append(make_range(e))
        elif t == "sub":
            subs.append(e)
        elif t == "edge":
            frames.setdefault(e["frame"], Frame(e["frame"])).edges.append(e)
        elif t == "unlisted":
            frames.setdefault(e["frame"], Frame(e["frame"])).unlisted = e["barriers"]
        elif t == "end":
            trace.end = e
    subs.sort(key=lambda s: s["seq"])
    walks = {}
    for s in subs:
        frame = frames.setdefault(s["frame"], Frame(s["frame"]))
        walks.setdefault(s["frame"], Walk(trace, frame)).submission(s)
    trace.frames = [frames[n] for n in sorted(frames)]
    for f in trace.frames:
        f.steps = join_draws(f.steps)
    return trace
