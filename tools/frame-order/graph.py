"""Which step must wait for which, how deep that goes, and the longest chain in time."""

import bisect
from collections import defaultdict
from dataclasses import dataclass, field

from steps import COMPUTE, SHORT, Range

BUFFERS, IMAGES, STRUCTS = "buf", "img", "rtas"


class Overlaps:
    """For each resource number, those written ones that share memory with it."""

    def __init__(self, ranges, used, written):
        self.of = {r: [] for r in used}
        starts = sorted(written, key=lambda r: ranges[r].at)
        # A range can only be met by one that starts before its end; the longest tells how far back to look.
        by_size = defaultdict(list)
        for r in starts:
            by_size[max(ranges[r].end - ranges[r].at, 1).bit_length()].append(r)
        index = {bits: [ranges[r].at for r in rs] for bits, rs in by_size.items()}
        for r in used:
            me = ranges[r]
            for bits, rs in by_size.items():
                lo = bisect.bisect_left(index[bits], me.at - (1 << bits))
                hi = bisect.bisect_left(index[bits], me.end)
                self.of[r] += [w for w in rs[lo:hi] if ranges[w].meets(me)]


@dataclass
class Best:
    """The deepest and the latest step of a group, with those of the running segment held apart: no barrier stands between them."""

    level: int = 0
    finish: float = 0.0
    at: int | None = None
    segment: int = -1
    fresh: list = field(default_factory=list)

    def settle(self, segment):
        if segment != self.segment:
            for level, finish, at in self.fresh:
                self.level = max(self.level, level)
                if finish > self.finish or self.at is None:
                    self.finish, self.at = finish, at
            self.fresh, self.segment = [], segment

    def add(self, segment, level, finish, at):
        self.settle(segment)
        self.fresh.append((level, finish, at))


@dataclass
class Result:
    levels: int
    level_of: list
    chain_ms: float
    chain: list
    total_ms: float
    level_ms: list  # (sum, longest step) by level
    tainted: set  # steps that read, over any number of steps, what `sources` wrote
    feeds: set  # steps `sources` read from, over any number of steps
    unread: list  # steps whose results no later step reads
    waits: int  # steps that wait for another at all


def narrow(ranges, uses, seen_only):
    """`(range number, use)` with ranges of unknown length cut short when only what was seen counts."""
    cut = {}
    out = []
    for u in uses:
        r = u.res
        if seen_only and u.open:
            if r not in cut:
                me = ranges[r]
                cut[r] = len(ranges)
                ranges.append(Range(me.at, min(me.end, me.at + SHORT), me.kind))
            r = cut[r]
        out.append((r, u))
    return out


def solve(ranges, steps, wall, hazards=("raw", "waw", "war"), weight=None, sources=frozenset()):
    """Runs the steps as early as their memory allows. `wall`: a step of unknown reach touches everything of that kind; else only what was seen counts."""
    ranges = list(ranges)
    weight = weight or (lambda s: s.ms)
    uses = []
    for s in steps:
        named = narrow(ranges, s.uses, not wall)
        uses.append(named)
    used = {r for named in uses for r, _ in named}
    written = {r for named in uses for r, u in named if u.writes}
    overlaps = Overlaps(ranges, used, written).of
    readers_of = defaultdict(list)  # written range: the ranges that meet it, to find its readers
    for r, ws in overlaps.items():
        for w in ws:
            readers_of[w].append(r)
    # Per range: the steps that wrote it last, by segment, newest first; two segments are enough, as the newer waited for the older.
    writers, readers = defaultdict(list), defaultdict(list)
    groups = {(what, kind): Best() for what in ("write", "unknown read", "unknown write", "read") for kind in (BUFFERS, IMAGES, STRUCTS)}
    n = len(steps)
    level, finish, before = [1] * n, [0.0] * n, [None] * n
    data = [set() for _ in range(n)]  # the steps whose results it reads
    read_by_later = set()
    unknown_readers = []
    raw, waw, war = (h in hazards for h in ("raw", "waw", "war"))
    waits = 0
    for i, s in enumerate(steps):
        start, deep, last = 0.0, 0, None

        def after(j):
            nonlocal start, deep, last
            deep = max(deep, level[j])
            if finish[j] > start or last is None:
                start, last = finish[j], j

        def after_group(what, kind):
            nonlocal start, deep, last
            g = groups[(what, kind)]
            g.settle(s.segment)
            if g.at is None:
                return
            deep = max(deep, g.level)
            if g.finish > start or last is None:
                start, last = g.finish, g.at

        for r, u in uses[i]:
            kind = ranges[r].kind
            if u.reads:
                for w in overlaps[r]:
                    for j in writers[w]:
                        if steps[j].segment < s.segment:
                            if raw:
                                after(j)
                            data[i].add(j)
                            read_by_later.add(j)
            if u.writes:
                if waw:
                    for w in overlaps[r]:
                        for j in writers[w]:
                            if steps[j].segment < s.segment:
                                after(j)
                if war:
                    for x in readers_of[r]:
                        for j in readers[x]:
                            if steps[j].segment < s.segment:
                                after(j)
            if wall and kind in (BUFFERS, IMAGES, STRUCTS):
                after_group("unknown write", kind)
                if u.writes and war:
                    after_group("unknown read", kind)
        if wall:
            reach = reaches(s)
            for kind, (reads, writes) in reach.items():
                if reads:
                    after_group("write", kind)
                    after_group("unknown write", kind)
                    unknown_readers.append((i, kind))
                if writes:
                    for what in ("write", "read", "unknown read", "unknown write"):
                        after_group(what, kind)
        waits += deep > 0
        level[i], finish[i], before[i] = deep + 1, start + weight(s), last
        # Its own marks go in behind the look back.
        for r, u in uses[i]:
            kind = ranges[r].kind
            if u.writes:
                kept = sorted({steps[j].segment for j in writers[r]} | {s.segment}, reverse=True)[:2]
                writers[r] = [j for j in writers[r] if steps[j].segment in kept] + [i]
                # A reader ahead of the older of the two is waited for by that one.
                readers[r] = [j for j in readers[r] if len(kept) < 2 or steps[j].segment >= kept[1]]
                if kind in (BUFFERS, IMAGES, STRUCTS):
                    groups[("write", kind)].add(s.segment, level[i], finish[i], i)
            if u.reads:
                readers[r].append(i)
                if kind in (BUFFERS, IMAGES, STRUCTS):
                    groups[("read", kind)].add(s.segment, level[i], finish[i], i)
        if wall:
            for kind, (reads, writes) in reaches(s).items():
                if reads:
                    groups[("unknown read", kind)].add(s.segment, level[i], finish[i], i)
                if writes:
                    groups[("unknown write", kind)].add(s.segment, level[i], finish[i], i)
    chain, at = [], max(range(n), key=finish.__getitem__) if n else None
    longest = finish[at] if n else 0.0
    while at is not None:
        chain.append(at)
        at = before[at]
    rows = defaultdict(lambda: [0.0, 0.0])
    for i, s in enumerate(steps):
        row = rows[level[i]]
        row[0], row[1] = row[0] + weight(s), max(row[1], weight(s))
    return Result(
        levels=max(level, default=0), level_of=level, chain_ms=longest, chain=chain[::-1],
        total_ms=sum(map(weight, steps)), level_ms=[tuple(rows[l]) for l in sorted(rows)],
        tainted=tainted(steps, data, sources, ranges, uses, wall), feeds=feeding(data, sources),
        unread=unread(steps, ranges, uses, read_by_later, unknown_readers), waits=waits,
    )


def reaches(step):
    """Kind of memory: whether the step may read and may write any of it."""
    out = {}
    for u in step.unknown:
        kinds = [(BUFFERS, "rb" in u.flags, "wb" in u.flags), (IMAGES, "ri" in u.flags, "wi" in u.flags)]
        if u.why == "structures":
            kinds = [(STRUCTS, True, False)]
        for kind, reads, writes in kinds:
            if reads or writes:
                r, w = out.get(kind, (False, False))
                out[kind] = (r or reads, w or writes)
    return out


def tainted(steps, data, sources, ranges, uses, wall):
    """Steps that see a source's results: by a range they name or, behind a wall, by any reach that could."""
    found = set(sources)
    kinds = set()
    for i, s in enumerate(steps):
        if i not in found and (data[i] & found or (wall and any(reads and kind in kinds for kind, (reads, _) in reaches(s).items()))):
            found.add(i)
        if i in found:
            kinds |= {ranges[r].kind for r, u in uses[i] if u.writes}
            kinds |= {kind for kind, (_, writes) in reaches(s).items() if writes}
    return found


def feeding(data, sources):
    found, todo = set(), list(sources)
    while todo:
        for j in data[todo.pop()]:
            if j not in found:
                found.add(j)
                todo.append(j)
    return found - set(sources)


def unread(steps, ranges, uses, read_by_later, unknown_readers):
    """Steps that write something no later step names: (number, whether a later step of unknown reach could still read it)."""
    last = {}
    for i, kind in unknown_readers:
        last[kind] = i
    out = []
    for i, s in enumerate(steps):
        kinds = {ranges[r].kind for r, u in uses[i] if u.writes}
        if kinds and i not in read_by_later:
            out.append((i, any(last.get(kind, -1) > i for kind in kinds)))
    return out


def g_buffer(steps):
    """The passes that draw into four or more colour targets with a depth target."""
    out = set()
    for i, s in enumerate(steps):
        colour = {u.res for u in s.uses if u.via == "rtv" and u.writes}
        if len(colour) >= 4 and any(u.via == "dsv" for u in s.uses):
            out.add(i)
    return frozenset(out)


def compute_only(step):
    return step.ms if step.cls == COMPUTE else 0.0
