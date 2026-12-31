"""Which passes compute the same as in the frame before: a number for every result, made from the numbers of what it was made from."""

import hashlib
from collections import Counter, defaultdict
from dataclasses import dataclass

from graph import Overlaps

STRICT, LOOSE = "strict", "loose"


def digest(*parts):
    return hashlib.blake2b(repr(parts).encode(), digest_size=8).digest()


@dataclass
class Row:
    """Milliseconds a frame of one program."""

    name: str
    ms: float = 0.0
    strict: float = 0.0
    loose: float = 0.0
    unknown: float = 0.0  # it would be the same, but its reach is not known


class Memory:
    """The number of what each range holds. `loose`: a step that writes a range leaves nothing of the old content."""

    def __init__(self, ranges, overlaps, loose):
        self.ranges, self.overlaps, self.loose = ranges, overlaps, loose
        self.value, self.written = {}, set()

    def of(self, r, content):
        if r in self.value:
            return self.value[r]
        # Never written by the card so far: its content where it was read, else its place.
        return digest("content", content) if content is not None else digest("place", self.ranges[r].at, self.ranges[r].sub)

    def write(self, r, by, whole):
        for x in self.overlaps[r]:
            covered = self.ranges[r].covers(self.ranges[x])
            replaced = covered and (whole or self.loose)
            self.value[x] = digest(by) if replaced else digest(self.value.get(x), by, self.ranges[x].at - self.ranges[r].at)


def signature(trace, step, memory, contents):
    parts = []
    for s in step.parts or [step]:
        reads = []
        for u in s.uses:
            if u.reads and not (u.writes and memory.loose):
                reads.append((u.via, memory.of(u.res, contents.get((step.submission, u.res)))))
        parts.append((s.kind, s.name, s.args, s.constants, sorted(reads)))
    return digest(parts)


def run(trace, loose):
    """Per frame, each step's number."""
    used = {u.res for f in trace.frames for s in f.steps for u in s.uses}
    written = {u.res for f in trace.frames for s in f.steps for u in s.uses if u.writes}
    meets = Overlaps(trace.ranges, used, written).of
    readers = defaultdict(list)
    for r, ws in meets.items():
        for w in ws:
            readers[w].append(r)
    memory = Memory(trace.ranges, readers, loose)
    out = []
    for f in trace.frames:
        numbers = []
        for s in f.steps:
            by = signature(trace, s, memory, f.contents)
            numbers.append(by)
            for n, u in enumerate(s.uses):
                if u.writes:
                    memory.write(u.res, (by, n), u.whole)
        out.append(numbers)
    return out


def table(trace):
    """Rows by program, over all frames but the first two: before that, what the card left earlier is not known."""
    numbers = {STRICT: run(trace, False), LOOSE: run(trace, True)}
    rows, frames = {}, 0
    for k in range(1, len(trace.frames)):
        if k == 1 and len(trace.frames) > 2:
            continue
        frames += 1
        same = {}
        for how, all_numbers in numbers.items():
            left = Counter(all_numbers[k - 1])
            same[how] = []
            for by in all_numbers[k]:
                hit = left[by] > 0
                left[by] -= hit
                same[how].append(hit)
        for i, s in enumerate(trace.frames[k].steps):
            if s.ours:
                continue
            row = rows.setdefault(s.name, Row(s.name))
            row.ms += s.ms
            if s.unknown:
                row.unknown += s.ms * same[LOOSE][i]
            else:
                row.strict += s.ms * same[STRICT][i]
                row.loose += s.ms * same[LOOSE][i]
    for row in rows.values():
        for what in ("ms", "strict", "loose", "unknown"):
            setattr(row, what, getattr(row, what) / max(frames, 1))
    return sorted(rows.values(), key=lambda r: -(r.loose + r.unknown)), frames
