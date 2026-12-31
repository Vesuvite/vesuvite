"""Where the card runs empty: which barriers and switches make it, who asked, and which of ours nothing needs."""

from collections import Counter, defaultdict
from dataclasses import dataclass, field

from graph import BUFFERS, IMAGES, STRUCTS, narrow, reaches
from steps import DRAW

TITLE = "title"


@dataclass
class Drain:
    """One place where everything ahead ends before anything behind begins."""

    segment: int
    barriers: list
    switch: bool = False  # only a change between draws and compute, no barrier
    ours: bool = False
    needed: str = ""  # why it must stay without any reordering; empty: nothing seen needs it
    askers: tuple = ()


def owner_of(barrier):
    who = [a for a, _ in barrier.asks]
    if TITLE in who:
        return TITLE
    return "ours" if who else "unknown"


def widened(barrier):
    """The title asked for less than ALL_COMMANDS, alone, and the command holds back everything."""
    return owner_of(barrier) == TITLE and barrier.all_commands and not any(everything for _, everything in barrier.asks)


class Side:
    """The memory the steps on one side of a barrier touch."""

    def __init__(self, ranges):
        self.ranges = ranges
        self.reads, self.writes = {}, {}
        self.reach = defaultdict(lambda: [False, False])
        self.kinds = defaultdict(lambda: [False, False])

    def add(self, step, wall):
        for r, u in narrow(self.ranges, step.uses, not wall):
            for flag, into, slot in ((u.reads, self.reads, 0), (u.writes, self.writes, 1)):
                if flag:
                    into.setdefault(r, step)
                    self.kinds[self.ranges[r].kind][slot] = True
        if wall:
            for kind, (r, w) in reaches(step).items():
                self.reach[kind][0] |= r
                self.reach[kind][1] |= w

    def join(self, other):
        for mine, theirs in ((self.reads, other.reads), (self.writes, other.writes)):
            for r, s in theirs.items():
                mine.setdefault(r, s)
        for mine, theirs in ((self.reach, other.reach), (self.kinds, other.kinds)):
            for kind, (r, w) in theirs.items():
                mine[kind][0] |= r
                mine[kind][1] |= w


def pairs(ranges, a, b):
    """The steps of `a` and `b` that meet, by a sweep over their addresses."""
    marks = sorted([(ranges[r].at, 0, r, s) for r, s in a.items()] + [(ranges[r].at, 1, r, s) for r, s in b.items()], key=lambda m: (m[0], m[1]))
    live = ([], [])
    for at, side, r, s in marks:
        other = live[1 - side]
        other[:] = [o for o in other if ranges[o[0]].end > at]
        for o, t in other:
            if ranges[o].meets(ranges[r]):
                yield (s, t) if side == 0 else (t, s)
        live[side].append((r, s))


def conflict(ahead, behind):
    """Why `behind` must wait for `ahead`: "ours" when only steps of the layer's own meet, else "title"; empty when nothing meets."""
    for kind in (BUFFERS, IMAGES, STRUCTS):
        (ar, aw), (br, bw) = ahead.kinds[kind], behind.kinds[kind]
        (aur, auw), (bur, buw) = ahead.reach[kind], behind.reach[kind]
        if auw and (br or bw or bur or buw) or buw and (ar or aw or aur) or aur and bw or bur and aw:
            return "unknown reach"
    why = ""
    for x, y in ((ahead.writes, behind.reads), (ahead.writes, behind.writes), (ahead.reads, behind.writes)):
        for s, t in pairs(ahead.ranges, x, y):
            if not (s.ours or t.ours):
                return "title"
            why = "ours"
    return why


def drains(ranges, frame, wall):
    """Goes along the frame as it ran. A drain of ours that nothing needs is taken away before the next one is judged."""
    ranges = list(ranges)
    by_segment = defaultdict(list)
    for s in frame.steps:
        if s.works:
            by_segment[s.segment].append(s)
    barriers = {b.segment: b for b in frame.barriers}
    out, held = [], []
    ahead, last = Side(ranges), None
    for segment in range(max([*by_segment, *barriers], default=-1) + 1):
        steps = by_segment.get(segment, [])
        for s in steps:
            graphics = s.cls == DRAW
            if last is None:
                held = []  # what ran ahead of the recording is not known
            elif held or (last.cls == DRAW) != graphics:
                drain = Drain(segment, held, switch=not held)
                behind = Side(ranges)
                for t in steps:
                    behind.add(t, wall)
                if held:
                    owners = {owner_of(b) for b in held if not b.ends_submission}
                    drain.askers = tuple(sorted({a for b in held for a, _ in b.asks}))
                    drain.ours = owners == {"ours"} and not any(b.ends_submission for b in held)
                    drain.needed = conflict(ahead, behind)
                    if drain.needed or not drain.ours:
                        ahead = Side(ranges)
                else:
                    drain.ours = s.ours or last.ours
                    drain.askers = (s.name if s.ours else last.name if last.ours else "draws and compute take turns",)
                out.append(drain)
                held = []
            last = s
        here = Side(ranges)
        for s in steps:
            here.add(s, wall)
        ahead.join(here)
        if segment in barriers:
            held = [*held, barriers[segment]]
    return out


@dataclass
class Idle:
    drains: list
    commands: Counter = field(default_factory=Counter)
    commands_ms: Counter = field(default_factory=Counter)
    widened: int = 0
    asked: Counter = field(default_factory=Counter)

    def ours(self):
        return [d for d in self.drains if d.ours]

    def free(self):
        """Ours alone, and nothing seen needs them: they can go with every step left where it is."""
        return [d for d in self.drains if d.ours and not d.switch and not d.needed]


def look(ranges, frame, wall):
    idle = Idle(drains(ranges, frame, wall))
    for b in frame.barriers:
        if b.ends_submission:
            continue
        who = owner_of(b)
        idle.commands[who] += 1
        idle.commands_ms[who] += b.ms
        idle.widened += widened(b)
        if who == "ours":
            idle.asked[", ".join(sorted({a for a, _ in b.asks}))] += 1
    return idle
