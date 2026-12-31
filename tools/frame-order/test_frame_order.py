"""Hand-made frames with known answers. Run with `python3 -m unittest discover tools/frame-order`."""

import json
import random
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import frame_order
import idle
import reuse
from graph import compute_only, g_buffer, reaches, solve
from steps import SHORT, read

MEMORY = "barrier: memory, after x"
EVERYTHING = "barrier: memory, all commands, after x"


class Recording:
    """Writes the lines of a file as the recorder does; one list a submission."""

    def __init__(self):
        self.lines = [{"t": "head", "v": 1, "frames": 1, "present": 1}]
        self.numbers, self.programs = {}, {}
        self.seq = 0

    def res(self, **place):
        key = json.dumps(place, sort_keys=True)
        if key not in self.numbers:
            self.numbers[key] = len(self.numbers)
            self.lines.append({"t": "res", "id": self.numbers[key], **place})
        return self.numbers[key]

    def buf(self, at, n=256):
        return self.res(k="buf", at=at, len=n)

    def img(self, at, n=4096, mips=(0, 1), slices=(0, 1), width=64):
        return self.res(k="img", at=at, len=n, shape=[3, width, 64, 6, 4, 28], mips=list(mips), slices=list(slices), planes=[0, 1])

    def op(self, kind, name, reads=(), writes=(), unknown=(), args=(1, 1, 1), constants=0, via=None):
        if name not in self.programs:
            self.programs[name] = len(self.programs)
            self.lines.append({"t": "prog", "id": self.programs[name], "name": name, "stages": [["cs", "0" * 16, name]]})
        uses = [[r, via or "srv", "r"] if isinstance(r, int) else list(r) for r in reads] + [[w, via or "uav", "w"] if isinstance(w, int) else list(w) for w in writes]
        e = {"op": kind, "p": self.programs[name], "args": list(args), "c": constants, "r": uses}
        if unknown:
            e["u"] = [[why, 0, flags] for why, flags in unknown]
        return e

    def submit(self, log, ms, frame=0, layers=(), contents=(), queue="direct"):
        """`ms`: the time of each stretch, by its number."""
        self.seq += 1
        lists = [{"run": 0, "logged": 1, "at": 0, "ns": [round(t * 1e6) for t in ms], "log": log}]
        layers = [{"before": b, "name": n, "at": 0, "ns": [round(t * 1e6)], "log": l} for b, n, t, l in layers]
        self.lines.append({"t": "sub", "seq": self.seq, "n": self.seq, "frame": frame, "queue": queue, "lists": lists, "layers": layers, "hash": [list(c) for c in contents]})

    def trace(self):
        self.lines.append({"t": "end", "frames": 1, "submissions": self.seq, "unlogged": 0, "unread": 0})
        return read(map(json.dumps, self.lines))


def run(s, what="dispatches"):
    return {"w": what, "s": s}


def ask(who, everything=0):
    return {"a": who, "all": everything}


def chain_of(*steps, who="title"):
    """The steps one after the other with a barrier between each two; `(log, ms)`: 0.5 ms a barrier."""
    log, ms = [], [0.0]
    for i, (op, t) in enumerate(steps):
        if i:
            log += [ask(who), run(len(ms), MEMORY)]
            ms.append(0.5)
        log += [op, run(len(ms), "draws" if op["op"] == "draw" else "dispatches")]
        ms.append(t)
    return log, ms


def names(trace, frame=0):
    return [s.name.split()[0] for s in trace.frames[frame].steps]


class Order(unittest.TestCase):
    def solve(self, r, wall=False, **more):
        trace = r.trace()
        return trace, solve(trace.ranges, trace.frames[0].steps, wall, **more)

    def test_a_diamond_has_three_levels_and_its_longer_side_is_the_chain(self):
        r = Recording()
        a, b, c, d = (r.buf(0x1000 * i) for i in range(1, 5))
        r.submit(*chain_of((r.op("dispatch", "top", writes=[a]), 1), (r.op("dispatch", "left", [a], [b]), 2), (r.op("dispatch", "right", [a], [c]), 5), (r.op("dispatch", "join", [b, c], [d]), 1)))
        trace, got = self.solve(r)
        self.assertEqual(got.level_of, [1, 2, 2, 3])
        self.assertEqual((got.levels, got.chain_ms, got.total_ms, got.waits), (3, 7, 9, 3))
        self.assertEqual([trace.frames[0].steps[i].name.split()[0] for i in got.chain], ["top", "right", "join"])
        self.assertEqual(got.level_ms, [(1, 1), (7, 5), (1, 1)])

    def test_steps_that_share_nothing_are_one_level(self):
        r = Recording()
        r.submit(*chain_of(*[(r.op("dispatch", f"p{i}", [r.buf(0x9000)], [r.buf(0x1000 * i)]), i) for i in (1, 2, 3)]))
        _, got = self.solve(r)
        self.assertEqual((got.levels, got.chain_ms), (1, 3))

    def test_every_hazard_orders_but_only_results_do_with_memory_of_their_own(self):
        r = Recording()
        a, b = r.buf(0x1000), r.buf(0x2000)
        # write, read, write again, read again: the second pair reuses the first one's memory.
        r.submit(*chain_of((r.op("dispatch", "w1", writes=[a]), 1), (r.op("dispatch", "r1", [a], [b]), 1), (r.op("dispatch", "w2", writes=[a]), 1), (r.op("dispatch", "r2", [a]), 1)))
        trace, got = self.solve(r)
        self.assertEqual(got.level_of, [1, 2, 3, 4])
        only = solve(trace.ranges, trace.frames[0].steps, False, hazards=("raw",))
        self.assertEqual(only.level_of[:3], [1, 2, 1])

    def test_no_barrier_between_means_no_order_even_over_the_same_memory(self):
        r = Recording()
        a = r.buf(0x1000)
        r.submit([r.op("dispatch", "one", writes=[a]), run(1), r.op("dispatch", "two", writes=[a]), run(2), run(3, MEMORY), r.op("dispatch", "three", [a]), run(4)], [0, 1, 2, 0, 4])
        _, got = self.solve(r)
        self.assertEqual((got.level_of, got.chain_ms), ([1, 1, 2], 6))

    def test_aliased_memory_orders_and_another_mip_does_not(self):
        r = Recording()
        image, over = r.img(0x10000), r.buf(0x10800, 16)
        r.submit(*chain_of((r.op("dispatch", "draws", writes=[image]), 1), (r.op("dispatch", "alias", [over]), 1), (r.op("dispatch", "mip", [r.img(0x10000, mips=(1, 1))]), 1), (r.op("dispatch", "other_shape", [r.img(0x10000, width=32, mips=(1, 1))]), 1)))
        _, got = self.solve(r)
        self.assertEqual(got.level_of, [1, 2, 1, 2])

    def test_a_read_through_a_free_index_waits_for_images_only_behind_a_wall(self):
        r = Recording()
        steps = [(r.op("dispatch", "image", writes=[r.img(0x10000)]), 1), (r.op("dispatch", "buffer", writes=[r.buf(0x1000)]), 7), (r.op("dispatch", "picks", unknown=[("heap", ["ri"])]), 1), (r.op("dispatch", "picks2", unknown=[("heap", ["ri"])]), 1), (r.op("dispatch", "later", writes=[r.img(0x20000)]), 1)]
        r.submit(*chain_of(*steps))
        trace, seen = self.solve(r)
        self.assertEqual(seen.levels, 1)
        wall = solve(trace.ranges, trace.frames[0].steps, True)
        self.assertEqual(wall.level_of, [1, 1, 2, 2, 3], "two readers do not wait for each other; a later write waits for both")
        self.assertEqual((wall.chain_ms, wall.total_ms), (7, 11))

    def test_a_write_through_a_free_index_holds_everything_of_its_kind(self):
        r = Recording()
        r.submit(*chain_of((r.op("dispatch", "before", [r.buf(0x1000)]), 1), (r.op("dispatch", "writes", unknown=[("address", ["rb", "wb"])]), 1), (r.op("dispatch", "after", [r.buf(0x2000)]), 1), (r.op("dispatch", "image", [r.img(0x10000)]), 1)))
        trace, _ = self.solve(r)
        self.assertEqual(solve(trace.ranges, trace.frames[0].steps, True).level_of, [1, 2, 3, 1])

    def test_a_reach_to_structures_waits_for_builds(self):
        r = Recording()
        bottom, top = r.res(k="rtas", at=0x100, len=1), r.res(k="rtas", at=0x200, len=1)
        r.submit(*chain_of((r.op("build", "blas", writes=[bottom]), 1), (r.op("build", "tlas", writes=[top], unknown=[("structures", [])]), 1), (r.op("dispatch", "trace", [top]), 1)))
        trace, seen = self.solve(r)
        self.assertEqual(seen.level_of, [1, 1, 2])
        self.assertEqual(solve(trace.ranges, trace.frames[0].steps, True).level_of, [1, 2, 3])

    def test_an_address_without_a_length_reaches_the_buffers_end_only_behind_a_wall(self):
        r = Recording()
        r.submit(*chain_of((r.op("dispatch", "far", writes=[r.buf(0x9000)]), 1), (r.op("dispatch", "open", [[r.buf(0x1000, 0x10000), "srv", "ro"]]), 1)))
        trace, seen = self.solve(r)
        self.assertEqual(seen.levels, 1)
        self.assertEqual(solve(trace.ranges, trace.frames[0].steps, True).levels, 2)

    def test_draws_into_the_same_targets_are_one_step(self):
        r = Recording()
        target = [r.img(0x10000), "rtv", "w"]
        a, b = r.op("draw", "a", [r.buf(0x1000)], [target]), r.op("draw", "b", [r.buf(0x2000)], [target])
        r.submit([a, run(1, "draws"), b, run(2, "draws"), run(3, MEMORY), b, run(4, "draws")], [0, 1, 2, 0, 4])
        trace = r.trace()
        self.assertEqual([(s.ms, len(s.parts)) for s in trace.frames[0].steps], [(3, 2), (4, 1)])

    def test_time_of_a_stretch_is_shared_by_its_commands(self):
        r = Recording()
        r.submit([r.op("dispatch", "a"), run(1), r.op("dispatch", "a"), run(1), run(2, MEMORY), r.op("dispatch", "b"), run(3)], [0, 6, 0.5, 2])
        trace = r.trace()
        self.assertEqual([s.ms for s in trace.frames[0].steps], [3, 3, 2])
        self.assertEqual(trace.frames[0].barriers[0].ms, 0.5)

    def test_compute_that_needs_the_g_buffer_is_told_from_what_does_not(self):
        r = Recording()
        colours = [r.img(0x100000 * i) for i in range(1, 5)]
        depth = r.img(0x900000)
        skin, light = r.buf(0x1000), r.img(0xA00000)
        g = r.op("draw", "gbuffer", [skin], [[c, "rtv", "w"] for c in colours] + [[depth, "dsv", "rw"]])
        r.submit(*chain_of((r.op("dispatch", "skin", writes=[skin]), 1), (g, 5), (r.op("dispatch", "light", [colours[0]], [light]), 3), (r.op("dispatch", "blur", [light], [r.img(0xB00000)]), 2), (r.op("dispatch", "sky", writes=[r.img(0xC00000)]), 4)))
        trace = r.trace()
        steps = trace.frames[0].steps
        sources = g_buffer(steps)
        self.assertEqual(sources, {1})
        got = solve(trace.ranges, steps, False, sources=sources)
        self.assertEqual({names(trace)[i] for i in got.tainted}, {"gbuffer", "light", "blur"})
        self.assertEqual({names(trace)[i] for i in got.feeds}, {"skin"})
        compute = solve(trace.ranges, steps, False, weight=compute_only)
        self.assertEqual((compute.chain_ms, compute.total_ms), (6, 10), "skin, light, blur; the draws between cost nothing here")

    def test_a_result_nobody_reads_is_found(self):
        r = Recording()
        r.submit(*chain_of((r.op("dispatch", "dead", writes=[r.buf(0x1000)]), 1), (r.op("dispatch", "live", writes=[r.buf(0x2000)]), 1), (r.op("dispatch", "reader", [r.buf(0x2000)]), 1)))
        trace, got = self.solve(r)
        self.assertEqual([names(trace)[i] for i, _ in got.unread], ["dead"])


def conflicts(ranges, a, b, wall):
    """Whether step `b` must wait for `a`, by the plain rule: every pair of uses, no short cut."""
    if a.segment >= b.segment:
        return False
    cut = lambda u: ranges[u.res] if wall or not u.open else type(ranges[u.res])(ranges[u.res].at, min(ranges[u.res].end, ranges[u.res].at + SHORT), ranges[u.res].kind)
    if any((u.writes or v.writes) and cut(u).meets(cut(v)) for u in a.uses for v in b.uses):
        return True
    if not wall:
        return False
    touch = lambda s: {(ranges[u.res].kind, u.writes) for u in s.uses}
    reach = lambda s: {(kind, w) for kind, (r, wr) in reaches(s).items() for w, on in ((False, r), (True, wr)) if on}
    every = [(x, y) for x in touch(a) | reach(a) for y in touch(b) | reach(b) if x[0] == y[0] and (x[1] or y[1])]
    named = [(x, y) for x in touch(a) for y in touch(b) if x[0] == y[0] and (x[1] or y[1])]
    return any(pair not in named or pair[0] in reach(a) or pair[1] in reach(b) for pair in every)


class AgainstThePlainRule(unittest.TestCase):
    """Random frames: the quick solver and one that compares every two steps agree."""

    def frame(self, seed):
        rng = random.Random(seed)
        r = Recording()
        places = [r.buf(0x100 * rng.randrange(24), 0x100 * rng.choice((1, 1, 2, 6))) for _ in range(10)]
        places += [r.img(0x1000 * rng.randrange(1, 5), 0x1000, mips=(rng.randrange(3), 1), width=rng.choice((32, 64))) for _ in range(6)]
        log, ms = [], [0.0]
        for i in range(28):
            uses = [[rng.choice(places), "uav", rng.choice(("r", "r", "ro", "w", "rw"))] for _ in range(rng.randrange(1, 4))]
            unknown = [("heap", rng.choice((["ri"], ["rb"], ["rb", "ri"], ["rb", "wb"], ["wi"])))] if rng.random() < 0.2 else ()
            log += [r.op("dispatch", f"s{i}", uses, unknown=unknown), run(len(ms))]
            ms.append(rng.randrange(1, 9))
            if rng.random() < 0.6:
                log += [ask(rng.choice(("title", "wait"))), run(len(ms), MEMORY)]
                ms.append(0)
        r.submit(log, ms)
        return r.trace()

    def test_levels_and_chain(self):
        waited = 0
        for seed in range(300):
            trace = self.frame(seed)
            steps = trace.frames[0].steps
            for wall in (False, True):
                level, finish = [], []
                for i, s in enumerate(steps):
                    ahead = [j for j in range(i) if conflicts(trace.ranges, steps[j], s, wall)]
                    level.append(1 + max((level[j] for j in ahead), default=0))
                    finish.append(s.ms + max((finish[j] for j in ahead), default=0))
                    waited += bool(ahead)
                got = solve(trace.ranges, steps, wall)
                self.assertEqual(got.level_of, level, (seed, wall))
                self.assertAlmostEqual(got.chain_ms, max(finish), msg=(seed, wall))
        self.assertGreater(waited, 5000, "the frames hold orders to find")

    def test_what_nothing_needs(self):
        free = 0
        for seed in range(300):
            trace = self.frame(seed)
            steps = trace.frames[0].steps
            for wall in (False, True):
                stays = 0  # the first segment behind the last barrier that stays
                for d in idle.look(trace.ranges, trace.frames[0], wall).drains:
                    behind = [s for s in steps if s.segment == d.segment]
                    needed = any(conflicts(trace.ranges, a, b, wall) for a in steps if stays <= a.segment < d.segment for b in behind)
                    self.assertEqual(bool(d.needed), needed, (seed, wall, d.segment))
                    free += d.ours and not needed
                    if needed or not d.ours:
                        stays = d.segment
        self.assertGreater(free, 100)


class Empty(unittest.TestCase):
    """Who empties the card."""

    def look(self, r, wall=False):
        trace = r.trace()
        return idle.look(trace.ranges, trace.frames[0], wall)

    def test_a_barrier_is_ours_only_when_the_title_did_not_ask(self):
        r = Recording()
        a, b, c = (r.buf(0x1000 * i) for i in (1, 2, 3))
        log = [
            r.op("dispatch", "one", writes=[a]), run(1), ask("title"), ask("wait"), run(2, EVERYTHING), r.op("dispatch", "two", [a], [b]), run(3),
            ask("wait", 1), run(4, EVERYTHING), r.op("dispatch", "three", writes=[c]), run(5), ask("vk:ClampPost", 1), run(6, EVERYTHING), r.op("dispatch", "four", [b, c]), run(7),
        ]
        r.submit(log, [0, 1, 0.5, 1, 0.25, 1, 0.25, 1])
        got = self.look(r)
        self.assertEqual(dict(got.commands), {"title": 1, "ours": 2})
        self.assertEqual(got.commands_ms["ours"], 0.5)
        self.assertEqual(got.widened, 1, "nobody asked to hold back everything")
        self.assertEqual([(d.ours, d.needed) for d in got.drains], [(False, "title"), (True, ""), (True, "title")])
        self.assertEqual([d.askers for d in got.free()], [("wait",)])

    def test_the_next_barrier_answers_for_one_that_was_taken_away(self):
        r = Recording()
        a = r.buf(0x1000)
        log = [r.op("dispatch", "w", writes=[a]), run(1), ask("wait"), run(2, MEMORY), r.op("dispatch", "apart", writes=[r.buf(0x5000)]), run(3), ask("wait"), run(4, MEMORY), r.op("dispatch", "r", [a]), run(5)]
        r.submit(log, [0, 1, 0, 1, 0, 1])
        self.assertEqual([d.needed for d in self.look(r).drains], ["", "title"])

    def test_unknown_reach_keeps_a_barrier_only_behind_a_wall(self):
        r = Recording()
        r.submit(*chain_of((r.op("dispatch", "w", writes=[r.img(0x10000)]), 1), (r.op("dispatch", "picks", unknown=[("heap", ["ri"])]), 1), who="wait"))
        trace = r.trace()
        look = lambda wall: idle.look(trace.ranges, trace.frames[0], wall).drains[0].needed
        self.assertEqual((look(False), look(True)), ("", "unknown reach"))

    def test_barriers_with_no_work_between_empty_the_card_once(self):
        r = Recording()
        r.submit([r.op("dispatch", "a"), run(1), ask("wait"), run(2, MEMORY), ask("title"), run(3, MEMORY), r.op("dispatch", "b"), run(4)], [0, 1, 0, 0, 1])
        got = self.look(r)
        self.assertEqual((len(got.drains), len(got.ours()), sum(got.commands.values())), (1, 0, 2))

    def test_a_change_between_draws_and_compute_counts_without_a_barrier(self):
        r = Recording()
        r.submit([r.op("dispatch", "a"), run(1), r.op("draw", "b", via="rtv", writes=[r.img(0x10000)]), run(2, "draws"), r.op("draw", "b", via="rtv", writes=[r.img(0x10000)]), run(2, "draws")], [0, 1, 1])
        got = self.look(r)
        self.assertEqual([(d.switch, d.ours) for d in got.drains], [(True, False)])


class Ours(unittest.TestCase):
    """Steps the title never asked for."""

    def test_a_twin_copy_is_a_step_of_ours_that_the_order_goes_through(self):
        r = Recording()
        depth = r.img(0x10000)
        twin = {"op": "ours: depth twin", "args": [], "c": 0, "r": [[depth, "copy", "rw"]]}
        log = [r.op("dispatch", "depth", writes=[depth]), run(1), ask("depth twin"), twin, run(2, MEMORY), run(3, "copy: image 64x64 D32"), ask("depth twin"), run(4, MEMORY), r.op("dispatch", "reads", [depth]), run(5)]
        r.submit(log, [0, 1, 0, 2, 0, 1])
        trace = r.trace()
        steps = trace.frames[0].steps
        self.assertEqual([(s.name.split()[0], s.ours, s.ms) for s in steps], [("depth", False, 1), ("ours:", True, 2), ("reads", False, 1)])
        self.assertEqual(solve(trace.ranges, steps, False).chain_ms, 4)
        self.assertEqual(solve(trace.ranges, [s for s in steps if not s.ours], False).chain_ms, 2)
        got = idle.look(trace.ranges, trace.frames[0], False)
        self.assertEqual([(d.ours, d.needed) for d in got.drains], [(True, "ours"), (True, "ours")])

    def test_a_list_of_ours_names_the_title_memory_it_copies(self):
        r = Recording()
        buffer, staging = r.buf(0x1000), r.res(k="host", h=7, at=0, len=64)
        copy = [ask("layer", 1), run(0, EVERYTHING), {"to": buffer, "from": staging}, run(0, "copy: buffer up to 1 KiB"), ask("layer", 1), run(0, EVERYTHING)]
        log, ms = chain_of((r.op("dispatch", "reads", [buffer]), 1))
        r.submit(log, ms, layers=[(0, "layer: uploads", 0.25, copy)])
        trace = r.trace()
        frame = trace.frames[0]
        self.assertEqual([(s.name.split()[0], s.ours, s.ms) for s in frame.steps], [("ours:", True, 0.25), ("reads", False, 1)])
        self.assertEqual(frame.layer_rows, {"ours: uploads": 0.25})
        self.assertEqual(solve(trace.ranges, frame.steps, False).level_of, [1, 2])
        got = idle.look(trace.ranges, frame, False)
        self.assertEqual([d.askers for d in got.drains], [("ours: uploads",)])

    def test_a_copy_behind_a_dispatch_of_the_title_is_ours(self):
        r = Recording()
        a, b = r.buf(0x1000), r.buf(0x2000)
        r.submit([r.op("dispatch", "a", writes=[a]), run(1), run(2, MEMORY), {"to": b, "from": a}, run(3, "copy: buffer up to 1 KiB"), run(4, MEMORY), r.op("copy", "title", [a], [b]), {"to": b, "from": a}, run(5, "copy: buffer up to 1 KiB")], [0, 1, 0, 2, 0, 3])
        steps = r.trace().frames[0].steps
        self.assertEqual([(s.ours, s.ms, len(s.uses)) for s in steps], [(False, 1, 1), (True, 2, 2), (False, 3, 2)])

    def test_a_pass_of_ours_for_an_indirect_dispatch_stands_ahead_of_it(self):
        r = Recording()
        r.submit([r.op("dispatch", "a"), run(1, "layer: indirect clamp"), ask("vk:ClampPost"), run(2, MEMORY), run(3)], [0, 1, 0, 4])
        trace = r.trace()
        steps = trace.frames[0].steps
        self.assertEqual([(s.name, s.ours, s.ms) for s in steps], [("ours: indirect clamp", True, 1), ("a 00000000", False, 4)])
        self.assertEqual(solve(trace.ranges, steps, False).level_of, [1, 2])
        self.assertEqual(idle.look(trace.ranges, trace.frames[0], False).drains[0].needed, "ours")


class Reuse(unittest.TestCase):
    """Three frames each; the table compares the last with the one before it."""

    def rows(self, frame_of, frames=3):
        r = Recording()
        for f in range(frames):
            steps, contents = frame_of(r, f)
            r.submit(*chain_of(*steps), frame=f, contents=contents)
        rows, compared = reuse.table(r.trace())
        self.assertEqual(compared, max(frames - 2, 1))
        return {row.name.split()[0]: (row.strict, row.loose, row.unknown) for row in rows}

    def test_same_inputs_at_another_address_are_the_same(self):
        def frame(r, f):
            constants, out = r.buf(0x1000 + 0x100 * f), r.buf(0x100000)
            moving = r.buf(0x9000 + 0x100 * f)
            return [(r.op("dispatch", "still", [constants], [[out, "copy", "wf"]]), 2), (r.op("dispatch", "moving", [moving]), 3)], [(constants, 77), (moving, f)]

        self.assertEqual(self.rows(frame), {"still": (2, 2, 0), "moving": (0, 0, 0)})

    def test_a_changed_result_changes_every_reader_behind_it(self):
        def frame(r, f):
            a, b = r.buf(0x100000), r.buf(0x200000)
            c = r.buf(0x1000)
            return [(r.op("dispatch", "first", [c], [[a, "uav", "wf"]]), 1), (r.op("dispatch", "second", [a], [[b, "uav", "wf"]]), 1), (r.op("dispatch", "third", [b]), 1)], [(c, f)]

        self.assertEqual(set(self.rows(frame).values()), {(0, 0, 0)})

    def test_a_pass_that_adds_to_its_target_is_the_same_only_if_it_replaces_it(self):
        def frame(r, f):
            out = r.buf(0x100000)
            return [(r.op("dispatch", "adds", writes=[[out, "uav", "rw"]]), 1), (r.op("dispatch", "reads", [out]), 2)], []

        self.assertEqual(self.rows(frame), {"adds": (0, 1, 0), "reads": (0, 2, 0)})

    def test_other_constants_or_sizes_are_a_change(self):
        for change in ({"constants": 1}, {"args": (2, 1, 1)}):
            self.assertEqual(self.rows(lambda r, f: ([(r.op("dispatch", "p", **(change if f == 2 else {})), 1)], [])), {"p": (0, 0, 0)}, change)

    def test_unknown_reach_cannot_be_told(self):
        self.assertEqual(self.rows(lambda r, f: ([(r.op("dispatch", "p", unknown=[("heap", ["ri"])]), 1)], [])), {"p": (0, 0, 1)})


class Report(unittest.TestCase):
    def test_the_verdicts_hold_their_lines(self):
        chain, again = frame_order.verdict_chain, frame_order.verdict_reuse
        self.assertTrue(chain(0.9, 0.61).startswith("KILL"))
        self.assertTrue(chain(0.6, 0.2).startswith("GO"))
        self.assertTrue(chain(0.9, 0.3).startswith("OPEN"))
        self.assertTrue(again(0.1, 0.2, 0.2).startswith("KILL"))
        self.assertTrue(again(0.5, 0.6, 0).startswith("GO"))
        self.assertTrue(again(0.1, 0.6, 0).startswith("OPEN"))

    def test_the_recorders_own_file_is_read(self):
        """`vesuvite-gpu`'s test writes this very file (`frameorder::tests`)."""
        with (HERE / "testdata" / "recorder.jsonl").open(encoding="utf-8") as lines:
            trace = read(lines)
        self.assertEqual(len(trace.frames), 2)
        frame = trace.frames[0]
        self.assertEqual([s.name for s in frame.steps], ["ours: uploads", 'Cull "near".hlsl 00000000', "Light.hlsl 00000000"])
        self.assertEqual([s.ms for s in frame.steps], [0.001, 0.005, 0.004])
        self.assertEqual([idle.owner_of(b) for b in frame.barriers], ["title", "ours", "ours"])
        self.assertEqual(solve(trace.ranges, frame.steps, False).level_of, [1, 1, 2])
        rows = frame_order.analyse(trace)
        reuse_rows, frames = reuse.table(trace)
        text = frame_order.report(trace, rows, reuse_rows, frames, 5)
        for part in ("== 1. Order", "== 2. Shaders", "== 3. Who empties", "== 4. Passes", "VERDICT"):
            self.assertIn(part, text)


if __name__ == "__main__":
    unittest.main()
