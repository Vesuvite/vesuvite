"""python3 -m unittest scripts/test_run_ledger.py"""
import json, os, subprocess, sys, tempfile, unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_ledger

LOG = """\x1b[2m2026-12-24T14:16:55.1Z\x1b[0m  INFO vesuvite: start
2026-12-24T14:16:55.2Z  INFO vesuvite::scene: scene: prepared scene=downtown-noon script=73ecf3e3f0634e95 save=00c20e8cbf9aebd905b3793986521b1f saved=x
2026-12-24T14:16:56.4Z  INFO vesuvite_gpu::shader_replace: shader replacements: folder read folder=/nowhere/build-x/shader-replace-spv usable=76
2026-12-24T14:19:18.0Z  INFO present: fps_telemetry: frame=10 fps=28.0 frame_ms=35.0 rss_mb=1 prep_ms=4.0 submit_ms=2.0 x
2026-12-24T14:19:19.0Z  INFO report: the card's time by what ran, per frame over 51 frames: graphics queue 25.5 ms in 9 kinds; between lists: a submission not yet sent 11.6 (2.5, 13.9)
2026-12-24T14:19:20.0Z  INFO present: fps_telemetry: frame=20 fps=26.0 frame_ms=37.0 rss_mb=1 prep_ms=4.2 submit_ms=2.2 x
2026-12-24T14:19:20.1Z  INFO report: the card's time by what ran, per frame over 3 frames: graphics queue 99.0 ms in 9 kinds
2026-12-24T14:19:21.0Z  INFO stats: l0_memory: rss_mb=1 pss_mb=12475 vram_mb=11786 vram_budget_mb=19044
2026-12-24T14:19:22.0Z  INFO x: faults: gpu.a=3 gpu.b.c=14
2026-12-24T14:19:22.5Z  INFO vesuvite::scene::hook: scene: shot noon: /shots/one/noon.png
2026-12-24T14:19:23.0Z  INFO vesuvite::scene::hook: scene: done; ending the game
"""
RAM = "17:16:55 0 700 anon=1 file=5 game=0 others=2.0\n17:16:57 2 12649 anon=518 file=218 game=0.5 others=4.0\n"


class RunLedger(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.env = os.environ | {"RUN_LEDGER": os.path.join(self.dir.name, "runs.jsonl"), "RUN_LOGS": self.dir.name}
        for run in ("one", "two"):
            os.mkdir(os.path.join(self.dir.name, run))
            open(os.path.join(self.dir.name, run, "run.log"), "w").write(LOG)
        open(os.path.join(self.dir.name, "one", "ram.txt"), "w").write(RAM)

    def tearDown(self):
        self.dir.cleanup()

    def call(self, *args):
        r = subprocess.run([sys.executable, run_ledger.__file__, *args], env=self.env, capture_output=True, text=True)
        return r.returncode, r.stdout + r.stderr

    def test_reads_what_the_log_measured_and_leaves_the_rest_empty(self):
        got = run_ledger.read_log(LOG) | run_ledger.read_ram(RAM)
        self.assertEqual((got["fps"], got["frame_ms"], got["card_ms"]), (27.0, 36.0, 25.5), "the last, cut window of the card does not count")
        self.assertEqual((got["vram_mb"], got["pss_mb"], got["ram_peak_mb"], got["others_threads"]), (11786, 12475, 12649, 3.0))
        self.assertIsNone(got["card_moved_peak_mb"], "a build that does not count it")
        row = "17:16:57 {n} {mb} anon=518 file=218 card_moved={moved} game=0.5 others=4.0\n"
        ram = lambda *moved: run_ledger.read_ram("".join(row.format(n=n, mb=12000 + (m if isinstance(m, int) else 0), moved=m) for n, m in enumerate(moved)))
        held = lambda *moved: (ram(*moved)["ram_peak_mb"], ram(*moved)["card_moved_peak_mb"])
        self.assertEqual(held("?", 4390, 0), (16390, 4390))
        self.assertEqual(held(0, 0), (12000, 0), "counted and nothing moved is a 0")
        self.assertEqual(held("n/a", "n/a"), (12000, None), "a driver that does not tell is no 0")
        self.assertEqual((got["faults"], got["pictures"]), ({"gpu.a": "3", "gpu.b.c": "14"}, ["/shots/one"]))
        self.assertEqual(got["card_waits_ms"], {"not_yet_sent": 11.6, "sent_not_begun": None})
        none = run_ledger.read_log("nothing here")
        self.assertIsNone(none["fps"])
        self.assertIsNone(none["card_ms"])
        self.assertFalse(none["ended_by_scene"])

    def test_the_same_run_is_found_again_and_another_is_not(self):
        inputs = ["--commit", "97886ac81abc", "--scene", "noon", "--cache", "c"]
        self.assertEqual(self.call("same", *inputs)[0], 1, "an empty ledger knows no run")
        self.assertEqual(self.call("game", "one", *inputs, "--env", "B=2", "A=1", "--rc", "0")[0], 0)
        self.assertEqual(self.call("same", *inputs, "--env", "A=1", "B=2")[0], 0, "the order of the switches does not matter")
        self.assertEqual(self.call("same", *inputs, "--env", "A=1")[0], 1, "other switches are another run")
        self.assertEqual(self.call("same", "--commit", "97886ac81", "--scene", "still", "--cache", "c", "--env", "A=1", "B=2")[0], 1)
        rc, said = self.call("game", "one", *inputs)
        self.assertEqual(rc, 1, said)

    def test_an_entry_from_before_the_moved_memory_was_counted_is_still_read(self):
        inputs = ["--commit", "97886ac81abc", "--scene", "noon", "--cache", "c"]
        self.assertEqual(self.call("game", "one", *inputs)[0], 0)
        path = os.path.join(self.dir.name, "runs.jsonl")
        entry = json.loads(open(path).read())
        self.assertIn("card_moved_peak_mb", entry)
        del entry["card_moved_peak_mb"]
        open(path, "w").write(json.dumps(entry) + "\n")
        self.assertEqual(self.call("same", *inputs)[0], 0)
        self.assertEqual(self.call("find", "noon")[0], 0)

    def test_unknown_inputs_never_count_as_the_same(self):
        self.assertEqual(self.call("game", "two", "--commit", "97886ac81", "--scene", "noon", "--env-unknown")[0], 0)
        self.assertEqual(self.call("same", "--commit", "97886ac81", "--scene", "noon")[0], 1)

    def test_a_note_belongs_to_a_known_run_and_is_found(self):
        self.assertEqual(self.call("note", "one", "clean")[0], 1)
        self.call("game", "one", "--commit", "97886ac81", "--scene", "noon")
        self.assertEqual(self.call("note", "one", "torn shapes in 7 pictures")[0], 0)
        rc, said = self.call("find", "torn", "noon")
        self.assertEqual(rc, 0)
        self.assertIn("torn shapes in 7 pictures", said)
        self.assertEqual(self.call("find", "whole")[0], 1)


if __name__ == "__main__":
    unittest.main()
