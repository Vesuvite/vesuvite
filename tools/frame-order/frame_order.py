#!/usr/bin/env python3
"""How much of a frame's order is needed: reads a `VSV_FRAME_ORDER` recording and prints the report. Python 3.10+, standard library only."""

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import idle as idling
import reuse
from graph import compute_only, g_buffer, solve
from steps import BUILD, CLEAR, COMPUTE, COPY, DRAW, read

CHAIN_LIMIT = 0.60  # of compute: a longer chain leaves too little to run side by side
REUSE_LIMIT = 0.5  # ms a frame


def mean(values):
    values = list(values)
    return sum(values) / len(values) if values else 0.0


def unknown_by_program(frame, result_wall, result_seen):
    """Per program of unknown reach: ms, steps, and how many levels deeper it stands behind a wall."""
    rows, chain = {}, set(result_wall.chain)
    for i, s in enumerate(frame.steps):
        if s.unknown:
            row = rows.setdefault(s.name, {"ms": 0.0, "steps": 0, "deeper": 0, "reads": False, "writes": False, "why": set(), "chain": 0.0})
            row["ms"] += s.ms
            row["steps"] += 1
            row["deeper"] = max(row["deeper"], result_wall.level_of[i] - result_seen.level_of[i])
            for u in s.unknown:
                row["reads"] |= bool(u.flags & {"rb", "ri"}) or u.why == "structures"
                row["writes"] |= bool(u.flags & {"wb", "wi"})
                row["why"].add(u.why)
            if i in chain:
                row["chain"] += s.ms
    return rows


def analyse(trace):
    """The numbers of every frame."""
    out = []
    for f in trace.frames:
        steps = f.steps
        sources = g_buffer(steps)
        title = [s for s in steps if not s.ours]
        title_sources = g_buffer(title)
        row = {"frame": f.number, "steps": len(steps), "ours": sum(s.ours for s in steps), "submissions": f.submissions, "lists": f.lists, "unlogged": f.unlogged}
        row["ms"] = {c: sum(s.ms for s in steps if s.cls == c and not s.ours) for c in (COMPUTE, DRAW, COPY, CLEAR, BUILD)}
        row["ms"]["ours"] = sum(s.ms for s in steps if s.ours)
        row["ms"]["total"] = sum(s.ms for s in steps)
        row["barrier_ms"] = sum(b.ms for b in f.barriers)
        row["commands"] = sum(not b.ends_submission for b in f.barriers)
        answers = {}
        for name, wall in (("wall", True), ("seen", False)):
            full = solve(trace.ranges, steps, wall, sources=sources)
            compute = solve(trace.ranges, steps, wall, weight=compute_only)
            bare = solve(trace.ranges, title, wall)
            beside = [i for i, s in enumerate(steps) if s.cls == COMPUTE and not s.ours and i not in full.tainted]
            answers[name] = {
                "levels": full.levels, "chain_ms": full.chain_ms, "waits": full.waits,
                "compute_chain_ms": compute.chain_ms, "compute_ms": compute.total_ms,
                "compute_share": compute.chain_ms / compute.total_ms if compute.total_ms else 0.0,
                "without_ours": {"levels": bare.levels, "chain_ms": bare.chain_ms, "ms": bare.total_ms},
                "beside_draws_ms": sum(steps[i].ms for i in beside),
                "beside_and_not_ahead_ms": sum(steps[i].ms for i in beside if i not in full.feeds),
                "level_ms": full.level_ms,
                "chain": [(steps[i].name, steps[i].ms) for i in full.chain],
                "unread_ms": sum(steps[i].ms for i, maybe in full.unread if not (wall and maybe) and not steps[i].ours),
                "unread": Counter({}),
            }
            for i, maybe in full.unread:
                if not (wall and maybe) and not steps[i].ours:
                    answers[name]["unread"][steps[i].name] += steps[i].ms
            idle = idling.look(trace.ranges, f, wall)
            ours = idle.ours()
            answers[name]["idle"] = {
                "drains": len(idle.drains), "ours": len(ours), "ours_switch": sum(d.switch for d in ours), "free": len(idle.free()),
                "needed_by_ours": sum(d.needed == "ours" for d in ours), "needed_by_title": sum(d.needed == "title" for d in ours),
                "needed_unknown": sum(d.needed == "unknown reach" for d in ours),
                "title": sum(not d.ours and not d.switch for d in idle.drains), "switch": sum(d.switch and not d.ours for d in idle.drains),
                "title_unneeded": sum(not d.ours and not d.switch and not d.needed and not any(b.ends_submission for b in d.barriers) for d in idle.drains),
                "widened": idle.widened, "commands": dict(idle.commands), "commands_ms": dict(idle.commands_ms), "asked": dict(idle.asked),
                "free_by": dict(Counter(", ".join(d.askers) for d in idle.free())),
            }
            answers[name]["result"] = full
        renamed = solve(trace.ranges, steps, False, hazards=("raw",))
        row["renamed"] = {"levels": renamed.levels, "chain_ms": renamed.chain_ms}
        row["answers"] = answers
        row["g_buffer_passes"], row["g_buffer_ms"] = len(sources), sum(steps[i].ms for i in sources)
        row["title_g_buffer"] = len(title_sources)
        row["unknown"] = unknown_by_program(f, answers["wall"]["result"], answers["seen"]["result"])
        row["unknown_steps"] = {
            "read": sum(any(u.flags & {"rb", "ri"} for u in s.unknown) for s in steps), "write": sum(any(u.flags & {"wb", "wi"} for u in s.unknown) for s in steps),
            "read_ms": sum(s.ms for s in steps if any(u.flags & {"rb", "ri"} for u in s.unknown)), "write_ms": sum(s.ms for s in steps if any(u.flags & {"wb", "wi"} for u in s.unknown)),
            "read_compute_ms": sum(s.ms for s in steps if s.cls == COMPUTE and any(u.flags & {"rb", "ri"} for u in s.unknown)),
        }
        row["open_steps"] = sum(any(u.open for u in s.uses) for s in steps)
        row["layers"], row["unlisted"] = f.layer_rows, f.unlisted
        out.append(row)
    return out


def verdict_chain(wall, seen):
    """`wall` and `seen`: the longest chain's share of compute, with unknown reach as a wall and as only what was seen."""
    if seen > CHAIN_LIMIT:
        return "KILL: even if unknown reach were harmless, one chain holds too much of compute"
    if wall <= CHAIN_LIMIT:
        return "GO: even with unknown reach as a wall, enough can run side by side"
    return "OPEN: it depends on the shaders of unknown reach listed below"


def verdict_reuse(strict, loose, unknown):
    if loose + unknown < REUSE_LIMIT:
        return "KILL: even counted kindly, too little stays the same"
    if strict >= REUSE_LIMIT:
        return "GO"
    return "OPEN: it depends on passes that write only part of their target, or whose reach is unknown"


def table(rows, head):
    widths = [max(len(str(r[i])) for r in [head, *rows]) for i in range(len(head))]
    line = lambda r: "  ".join(str(c).ljust(w) if i == 0 else str(c).rjust(w) for i, (c, w) in enumerate(zip(r, widths))).rstrip()
    return "\n".join([line(head), line(["-" * w for w in widths]), *map(line, rows)])


def ms(x):
    return f"{x:.2f}"


def report(trace, rows, reuse_rows, reuse_frames, top):
    out = []
    say = out.append
    each = lambda *path: mean(_at(r, path) for r in rows)
    say(f"frames: {len(rows)}, from present {trace.head.get('present')}; numbers are a frame's, averaged")
    if trace.end is None:
        say("WARNING: the file has no end line, the recording was cut short")
    elif trace.end["unread"] or trace.end["unlogged"]:
        say(f"WARNING: {trace.end['unread']} submissions never ran, {trace.end['unlogged']} lists have no log; those frames miss steps")
    say("")
    say(table([[c, ms(each("ms", c))] for c in (COMPUTE, DRAW, COPY, CLEAR, BUILD, "ours", "total")] + [["barrier commands", ms(each("barrier_ms"))]], ["the title's steps, ms", "ms"]))
    say(f"steps {each('steps'):.0f} (draws into the same targets are one), {each('ours'):.0f} of them our own; {each('lists'):.0f} lists in {each('submissions'):.0f} submissions; {each('commands'):.0f} barrier commands")

    say("\n== 1. Order (K1)")
    wall, seen = (lambda *p: each("answers", "wall", *p)), (lambda *p: each("answers", "seen", *p))
    lines = [
        ("levels", "{:.0f}", ("levels",)), ("barriers left (levels - 1)", "{:.0f}", None), ("steps that wait for any other", "{:.0f}", ("waits",)),
        ("longest chain, all steps, ms", "{:.2f}", ("chain_ms",)), ("longest chain of compute, ms", "{:.2f}", ("compute_chain_ms",)),
        ("  as a share of compute", "{:.0%}", ("compute_share",)), ("levels without our own steps", "{:.0f}", ("without_ours", "levels")),
        ("longest chain without our own steps, ms", "{:.2f}", ("without_ours", "chain_ms")),
        ("compute that needs nothing of this frame's g-buffer, ms", "{:.2f}", ("beside_draws_ms",)),
        ("  and that the g-buffer does not wait for, ms", "{:.2f}", ("beside_and_not_ahead_ms",)),
        ("steps whose result no later step reads, ms", "{:.2f}", ("unread_ms",)),
    ]
    say(table([[t, f.format(wall(*p) if p else wall("levels") - 1), f.format(seen(*p) if p else seen("levels") - 1)] for t, f, p in lines], ["", "unknown reach is a wall", "only what was seen"]))
    say(f"only results count, every texture with memory of its own: {each('renamed', 'levels'):.0f} levels, longest chain {ms(each('renamed', 'chain_ms'))} ms")
    say(f"g-buffer: {each('g_buffer_passes'):.0f} passes, {ms(each('g_buffer_ms'))} ms")
    say(f"VERDICT, limit {CHAIN_LIMIT:.0%} of compute: {verdict_chain(wall('compute_share'), seen('compute_share'))}")
    for name, title in (("wall", "unknown reach is a wall"), ("seen", "only what was seen")):
        last = rows[-1]["answers"][name]
        say(f"\nms by level, frame {rows[-1]['frame']}, {title} (sum / longest step), the {top} heaviest of {last['levels']}:")
        heavy = sorted(enumerate(last["level_ms"], 1), key=lambda l: -l[1][0])[:top]
        say(table([[l, ms(a), ms(b)] for l, (a, b) in sorted(heavy)], ["level", "sum", "longest"]))
        chain = Counter()
        for n, t in last["chain"]:
            chain[n] += t
        say(f"its longest chain, {len(last['chain'])} steps, by program:")
        say(table([[n[:110], ms(t)] for n, t in chain.most_common(top)], ["program", "ms"]))

    say("\n== 2. Shaders of unknown reach")
    u = lambda k: each("unknown_steps", k)
    say(f"read through a free index: {u('read'):.0f} steps, {ms(u('read_ms'))} ms ({ms(u('read_compute_ms'))} of it compute); write: {u('write'):.0f} steps, {ms(u('write_ms'))} ms")
    say(f"steps with an address the title gives no length for: {each('open_steps'):.0f} (a wall takes them to the buffer's end, 'seen' for {256} bytes)")
    joined = {}
    for r in rows:
        for name, row in r["unknown"].items():
            j = joined.setdefault(name, defaultdict(float, why=set(), use=set()))
            for k in ("ms", "steps", "chain"):
                j[k] += row[k] / len(rows)
            j["deeper"] = max(j["deeper"], row["deeper"])
            j["why"] |= row["why"]
            j["use"] |= {n for n in ("reads", "writes") if row[n]}
    order = sorted(joined.items(), key=lambda r: (-r[1]["chain"], -r[1]["ms"]))[:top]
    say(table([[n[:100], ms(j["ms"]), ms(j["chain"]), f"{j['steps']:.0f}", f"{j['deeper']:.0f}", "+".join(sorted(j["use"])), "+".join(sorted(j["why"]))] for n, j in order],
              ["program, those in the wall's longest chain first", "ms", "ms in chain", "steps", "levels deeper", "it", "through"]))

    say("\n== 3. Who empties the card, every step left where it is")
    i = lambda *p: (wall("idle", *p), seen("idle", *p))
    lines = [
        ("places where the card runs empty", i("drains")), ("  a barrier the title asked for, or a submission's end", i("title")),
        ("    of these, nothing in the file needs it", i("title_unneeded")), ("  draws and compute change without a barrier", i("switch")),
        ("  OURS ALONE", i("ours")), ("    a change to or from a pass of ours", i("ours_switch")), ("    needed by our own copies", i("needed_by_ours")),
        ("    needed by the title's steps", i("needed_by_title")), ("    behind a step of unknown reach", i("needed_unknown")),
        ("    NOTHING NEEDS IT: can go without reordering", i("free")),
    ]
    say(table([[t, f"{a:.0f}", f"{b:.0f}"] for t, (a, b) in lines], ["", "unknown reach is a wall", "only what was seen"]))
    say(f"barrier commands where the title asked for less than ALL_COMMANDS and we hold back everything: {seen('idle', 'widened'):.0f}")
    say(_counted("our barrier commands by who asked", [r["answers"]["seen"]["idle"]["asked"] for r in rows], top))
    say(_counted("those nothing needs, by who asked (unknown reach is a wall)", [r["answers"]["wall"]["idle"]["free_by"] for r in rows], top))
    say(_counted("barrier commands inside our own passes or outside every list, not counted above", [r["unlisted"] for r in rows], top))
    say(_counted("our own lists, ms", [r["layers"] for r in rows], top, ms))

    say("\n== 4. Passes that compute the same as a frame ago (K5)")
    strict, loose, unknown = (sum(getattr(r, k) for r in reuse_rows) for k in ("strict", "loose", "unknown"))
    if reuse_frames == 0:
        say("needs two frames or more")
    else:
        say(f"over {reuse_frames} frames: {ms(strict)} ms the same for certain; {ms(loose)} ms if a pass replaces all it writes; {ms(unknown)} ms more in passes of unknown reach, which cannot be told")
        say(f"VERDICT, limit {REUSE_LIMIT} ms: {verdict_reuse(strict, loose, unknown)}")
        kept = [r for r in reuse_rows if r.loose + r.unknown >= 0.005][:top]
        say(table([[r.name[:100], ms(r.ms), ms(r.strict), ms(r.loose), ms(r.unknown)] for r in kept], ["program", "ms", "same", "same if it replaces", "cannot tell"]))
    return "\n".join(out)


def _at(row, path):
    for p in path:
        row = row[p]
    return row


def _counted(title, dicts, top, form=lambda n: f"{n:.1f}"):
    total = Counter()
    for d in dicts:
        for k, n in d.items():
            total[k] += n / len(dicts)
    lines = [f"  {form(n):>8}  {k}" for k, n in total.most_common(top)]
    return "\n".join([f"{title}: {form(sum(total.values()))}", *lines])


def plain(value):
    """`value` as JSON can hold it."""
    if isinstance(value, dict):
        return {str(k): plain(v) for k, v in value.items() if k != "result"}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [plain(v) for v in value]
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", type=Path, help="frame-order.jsonl")
    parser.add_argument("--top", type=int, default=15, help="rows a table")
    parser.add_argument("--json", type=Path, help="also write every number here")
    args = parser.parse_args()
    with args.file.open(encoding="utf-8") as lines:
        trace = read(lines)
    if not trace.frames:
        raise SystemExit("the file holds no frame")
    rows = analyse(trace)
    reuse_rows, reuse_frames = reuse.table(trace) if len(trace.frames) > 1 else ([], 0)
    print(report(trace, rows, reuse_rows, reuse_frames, args.top))
    if args.json:
        args.json.write_text(json.dumps({"frames": plain(rows), "reuse": [vars(r) for r in reuse_rows]}, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
