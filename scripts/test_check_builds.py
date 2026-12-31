"""python3 -m unittest scripts/test_check_builds.py"""
import json, os, sys, tempfile, unittest
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import check_builds as cb


class CheckBuilds(unittest.TestCase):
    def test_a_part_for_windows_is_told_from_one_that_leaves_windows_out(self):
        for text in ("#[cfg(windows)]", "#[cfg(all(test, windows))]", 'if cfg!(target_os = "windows") {', "#[cfg(not(any(windows, unix)))]", "#[cfg_attr(windows, link(x))]", "#![cfg(windows)]", '#[cfg(not(target_os = "linux"))]', "#[cfg(not(unix))]"):
            self.assertTrue(cb.for_windows(text), text)
        for text in ("#[cfg(not(windows))]", '#[cfg(target_os = "linux")]', "#[cfg(unix)]", "let windows = cfg(x);", "// the window of cfg(x)", "use windows_sys::x; // no condition"):
            self.assertFalse(cb.for_windows(text), text)

    def test_the_toolchain_is_the_pinned_one(self):
        self.assertEqual(cb.pinned('[toolchain]\nchannel = "1.99.1"\n'), "1.99.1")
        with self.assertRaises(SystemExit):
            cb.pinned("[toolchain]\n")

    def test_a_message_is_counted_by_crate_target_and_files_read(self):
        with tempfile.TemporaryDirectory() as root:
            Path(root, "a-1.d").write_text("x.rmeta: crates/a/src/lib.rs crates/a/src/b\\ c.rs\n\ncrates/a/src/lib.rs:\ncrates/a/src/b\\ c.rs:\n# env-dep:OUT_DIR=x:\n")
            artifact = {"reason": "compiler-artifact", "manifest_path": f"{root}/crates/a/Cargo.toml", "target": {"kind": ["lib"], "name": "a", "src_path": f"{root}/lib.rs"}, "profile": {"test": True}, "filenames": [f"{root}/liba-1.rmeta"]}
            Path(root, "lib.rs").write_text('//! Text.\n#![cfg(target_os = "linux")]\n')
            stranger = artifact | {"manifest_path": "/registry/x/Cargo.toml"}
            error = {"reason": "compiler-message", "manifest_path": artifact["manifest_path"], "message": {"level": "error", "rendered": "E1", "spans": []}}
            done = cb.Pass()
            for line in (artifact, stranger, error, {"reason": "build-finished", "success": False}):
                done.take(json.dumps(line), root)
            self.assertEqual((done.crates, done.tests, done.targets, done.errors), ({"crates/a"}, {("crates/a", "lib", "a")}, set(), ["E1"]))
            self.assertEqual(done.empty, done.tests, "a program for Linux alone is told")
            self.assertEqual(done.read, {"crates/a/src/lib.rs", "crates/a/src/b c.rs"})
            with self.assertRaises(SystemExit):
                cb.Pass().take(json.dumps(artifact | {"filenames": [f"{root}/libgone-2.rmeta"]}), root)

    def test_a_run_that_covers_less_than_recorded_is_told(self):
        shipped, tests = cb.Pass(), cb.Pass()
        shipped.targets = {("a", "lib", "a"), ("b", "bin", "b")}
        tests.targets, tests.tests, tests.empty = {("a", "lib", "a")}, {("a", "lib", "a"), ("b", "test", "t")}, {("b", "test", "t")}
        now = cb.counts({"windows": shipped, "windows-tests": tests, "linux-tests": tests})
        self.assertEqual(now["windows"], {"shipped crates": 2, "tested crates": 1, "test programs": 1}, "an empty program is no test")
        self.assertEqual(cb.fallen(now, now), [])
        before = {system: dict(now[system]) for system in now}
        self.assertEqual(now["linux"]["test programs"], 2, "it is none on Linux")
        before["linux"]["test programs"] = 3
        self.assertEqual(cb.fallen(now, before), ["linux: test programs 2, recorded 3"])

    def test_the_recorded_runs_say_why(self):
        for entry in json.loads(cb.RECORDED.read_text()):
            self.assertTrue(entry["why"])
            self.assertEqual(cb.fallen(entry, entry), [])

    def test_it_stays_on_as_many_processors_as_jobs(self):
        self.assertEqual(cb.pin(2, {0, 1, 5, 7}), {5, 7})
        self.assertEqual(cb.pin(9, {0, 1}), {0, 1})

    def test_every_pass_takes_the_whole_workspace(self):
        for name, options in cb.PASSES.items():
            self.assertIn("--workspace", options, name)


if __name__ == "__main__":
    unittest.main()
