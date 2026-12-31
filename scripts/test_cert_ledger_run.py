#!/usr/bin/env python3
"""Tests for `run` with real child processes and for the run files `record` accepts."""

from __future__ import annotations

import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import unittest
from unittest import mock

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import cert_ledger as cl
import cert_ledger_load as ld
import cert_ledger_run as rn
from test_cert_ledger import _run_cli
from test_cert_ledger_load import HIGH, KEY, OTHER, LedgerCase as _LedgerCase

TOOL = str(SCRIPTS_DIR / "cert_ledger.py")


def _py(code: str) -> list[str]:
    return [sys.executable, "-c", code]


class RunCase(_LedgerCase):
    def observe(self, name: str, *suites: str, code: str = "pass", load: dict | None = None) -> tuple[int, Path]:
        out = self.dir / name
        flags = [arg for suite in suites for arg in ("--suite", suite)]
        with mock.patch.object(ld, "detect_host_load", return_value=dict(load or HIGH)):
            rc, _, _ = _run_cli("run", *flags, "--out", str(out), "--", *_py(code))
        return rc, out


class TestRunCommand(RunCase):
    def test_observes_load_before_start_times_and_exit_code(self):
        marker = self.dir / "order"
        code = f"import pathlib,time; pathlib.Path({str(marker)!r}).write_text('ran'); time.sleep(0.2)"

        def sample() -> dict:
            self.assertFalse(marker.exists(), "load must be sampled before the command starts")
            return dict(HIGH)

        with mock.patch.object(ld, "detect_host_load", side_effect=sample):
            rc, out, err = _run_cli("run", "--suite", KEY, "--out", str(self.dir / "r.json"), "--", *_py(code))
        self.assertEqual((rc, out), (0, ""))
        self.assertIn("exit=0", err)
        run = rn.read_run_file(self.dir / "r.json")
        self.assertEqual((run.suites, run.command, run.exit_code), ((KEY,), tuple(_py(code)), 0))
        self.assertEqual(run.load, HIGH)
        self.assertTrue(0.2 <= run.wall_s < 10.0, run.wall_s)
        self.assertLessEqual(run.sampled_at, run.started_at)
        self.assertLess(run.started_at, run.ended_at)

    def test_exit_code_is_passed_on(self):
        rc, out = self.observe("r.json", KEY, code="raise SystemExit(7)")
        self.assertEqual((rc, rn.read_run_file(out).exit_code), (7, 7))
        rc, out = self.observe("r.json", KEY, code="import os; os.kill(os.getpid(), 9)")
        self.assertEqual((rc, rn.read_run_file(out).exit_code), (137, 137))

    def test_command_that_cannot_start_leaves_no_run_file(self):
        rc, out = self.observe("r.json", KEY)
        self.assertEqual(rc, 0)
        rc, _, err = _run_cli("run", "--suite", KEY, "--out", str(out), "--", str(self.dir / "missing"))
        self.assertEqual(rc, 127)
        self.assertIn("cannot start", err)
        self.assertFalse(out.exists())

    def test_command_options_after_the_separator_reach_the_command(self):
        out = self.dir / "r.json"
        code = "import sys; raise SystemExit(0 if sys.argv[1:] == ['--out', 'x', '--', '-h'] else 3)"
        rc, _, err = _run_cli("run", "--suite", KEY, "--out", str(out), "--", *_py(code), "--out", "x", "--", "-h")
        self.assertEqual(rc, 0, err)

    def test_refuses_bad_arguments(self):
        other = self.dir / "notes.txt"
        other.write_text("keep me", encoding="utf-8")
        for argv in (
            ("--suite", KEY, "--out", str(self.dir / "r.json"), "--"),
            ("--suite", KEY, "--suite", KEY, "--out", str(self.dir / "r.json"), "--", "true"),
            ("--suite", "no-profile", "--out", str(self.dir / "r.json"), "--", "true"),
            ("--suite", KEY, "--out", str(other), "--", "true"),
        ):
            self.assertEqual(_run_cli("run", *argv)[0], 2, argv)
        self.assertEqual(other.read_text(encoding="utf-8"), "keep me")

    def test_termination_reaches_the_command_and_is_recorded(self):
        out, ready = self.dir / "r.json", self.dir / "ready"
        code = f"import pathlib,time; pathlib.Path({str(ready)!r}).write_text(''); time.sleep(30)"
        env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
        proc = subprocess.Popen(
            [sys.executable, TOOL, "run", "--suite", KEY, "--out", str(out), "--", *_py(code)],
            stderr=subprocess.DEVNULL, env=env,
        )
        self.addCleanup(proc.kill)
        deadline = time.monotonic() + 20
        while not ready.exists() and time.monotonic() < deadline:
            time.sleep(0.02)
        proc.send_signal(signal.SIGTERM)
        self.assertEqual(proc.wait(timeout=20), 128 + signal.SIGTERM)
        self.assertEqual(rn.read_run_file(out).exit_code, 128 + signal.SIGTERM)


class TestRecordFromRunFiles(RunCase):
    def test_real_run_under_high_load_earns_credit(self):
        self.seed("quick", {KEY: 0.1})
        rc, out = self.observe("r.json", KEY, code="import time; time.sleep(0.25)")
        self.assertEqual(rc, 0)
        rc, text, err = self.record("ok", "--timing", f"{KEY}=0.2", "--run-file", str(out))
        self.assertEqual(rc, 0, text + err)
        self.assertEqual(self.last()["timings"][KEY]["load_source"], ld.LOAD_SOURCE_PRE_RUN)
        rc, text, _ = self.record("raw", "--timing", f"{KEY}=0.2")
        self.assertEqual(rc, 1, text)

    def test_sample_taken_at_suite_exit_earns_nothing_however_late_it_is_recorded(self):
        self.seed("prev", {KEY: 100.0})
        old_sample = self.dir / "exit-sample.json"
        old_sample.write_text(json.dumps({
            "schema": "cert-ledger-load-sample/v1", "sampled_at_utc": "2026-12-20T00:00:00Z", **HIGH,
        }), encoding="utf-8")
        rc, _, err = self.record("sample", "--timing", f"{KEY}=150", "--run-file", str(old_sample))
        self.assertEqual(rc, 2, err)
        with self.assertRaises(SystemExit):
            self.record("flag", "--timing", f"{KEY}=150", "--load-sample", str(old_sample))
        # A run observed only from the suite's exit on does not cover its 150 s, however old it gets.
        for ended_ago_s in (0.0, 150.0, 900.0):
            run = self.run_file(KEY, wall_s=1.0, ended_ago_s=ended_ago_s)
            rc, out, _ = self.record(f"exit-{ended_ago_s:g}", "--timing", f"{KEY}=150", "--run-file", run)
            self.assertEqual(rc, 1, out)
            self.assertIn("150.00s (eff 150.0%, lf 1.00->1.00 > 110%)", out)
            self.assertIn("longer than the observed run of 1.000s", out)

    def test_duration_is_covered_up_to_the_wall_time(self):
        for claimed, credited in ((30.0, True), (30.001, False)):
            loads = self.resolve(self.run_file(KEY))
            self.assertEqual(ld.load_factor(loads.for_timing(KEY), claimed), 2.0 if credited else 1.0)

    def resolve(self, *paths: str) -> rn.RunLoads:
        return rn.RunLoads.resolve(
            run_files=[Path(p) for p in paths], metrics_load=None, metrics_timings=None, load_avg=None, cpu_count=None
        )

    def test_next_run_does_not_get_credit_for_the_threads_of_the_run_before(self):
        # The second run starts `gap` seconds after the first one ends.
        for gap, source in (
            (-5.0, ld.LOAD_SOURCE_OWN_LOAD), (10.0, ld.LOAD_SOURCE_OWN_LOAD),
            (rn.SETTLE_S - 1, ld.LOAD_SOURCE_OWN_LOAD), (rn.SETTLE_S + 1, ld.LOAD_SOURCE_PRE_RUN),
        ):
            first = self.run_file(KEY, ended_ago_s=30.0 + gap)
            second = self.run_file(OTHER)
            for order in ((first, second), (second, first)):
                loads = self.resolve(*order)
                self.assertEqual(loads.for_timing(KEY)["load_source"], ld.LOAD_SOURCE_PRE_RUN)
                self.assertEqual(loads.for_timing(OTHER)["load_source"], source, gap)

    def test_back_to_back_real_runs_gate_the_second_raw(self):
        self.seed("quick", {KEY: 0.1, OTHER: 0.1})
        paths = [self.observe(f"{i}.json", key, code="import time; time.sleep(0.25)")[1] for i, key in enumerate((KEY, OTHER))]
        rc, out, _ = self.record(
            "both", "--timing", f"{KEY}=0.2", "--timing", f"{OTHER}=0.2",
            "--run-file", str(paths[0]), "--run-file", str(paths[1]),
        )
        self.assertEqual(rc, 1, out)
        rows = cl.read_ledger(self.ledger)
        self.assertEqual([r.profile_key for r in cl.evaluate_timings_gate(rows, len(rows) - 1).regressions], [OTHER])
        self.assertIn("its threads still counted", out)

    def test_run_denied_credit_cannot_be_recorded_again_for_credit(self):
        self.seed("prev", {KEY: 100.0, OTHER: 100.0})
        first = self.run_file(KEY, wall_s=100.0, ended_ago_s=160.0)
        second = self.run_file(OTHER, wall_s=150.0)
        both = ("--timing", f"{KEY}=100", "--timing", f"{OTHER}=150", "--run-file", first, "--run-file", second)
        self.assertEqual(self.record("both", *both)[0], 1)
        self.assertEqual(self.last()["timings"][OTHER]["load_source"], ld.LOAD_SOURCE_OWN_LOAD)
        before = self.ledger.read_bytes()
        alone = ("--timing", f"{OTHER}=150", "--run-file", second)
        for cert_id, extra, reason in (("again", (), "already supports"), ("both", ("--replace",), "denied load credit")):
            rc, _, err = self.record(cert_id, *alone, *extra)
            self.assertEqual(rc, 2, err)
            self.assertIn(reason, err)
        self.assertEqual(self.ledger.read_bytes(), before)
        self.assertEqual(self.record("both", *both, "--replace")[0], 1)

    def test_failed_command_cannot_support_a_certified_row(self):
        rc, out = self.observe("r.json", KEY, code="raise SystemExit(1)")
        self.assertEqual(rc, 1)
        before = self.ledger.read_bytes()
        rc, _, err = self.record("bad", "--timing", f"{KEY}=0.001", "--run-file", str(out))
        self.assertEqual(rc, 2)
        self.assertIn("refusing verdict 'certified'", err)
        self.assertEqual(self.ledger.read_bytes(), before)
        rc, _, err = self.record("bad", "--timing", f"{KEY}=0.001", "--run-file", str(out), "--verdict", "failed")
        self.assertEqual(self.last()["timings"][KEY]["load_source"], ld.LOAD_SOURCE_FAILED_RUN, err)

    def test_run_file_must_match_the_row_and_serve_only_one(self):
        run = self.run_file(KEY)
        timing = ("--timing", f"{KEY}=10")
        own = {**self.metrics, "timings": {KEY: {"duration_s": 10.0, **HIGH}}}
        for pattern, result in (
            ("does not record", self.record("x", "--timing", f"{OTHER}=10", "--run-file", run)),
            ("already covered", self.record("x", *timing, "--run-file", run, "--run-file", run)),
            ("load of its own", self.record("x", "--run-file", run, metrics=own)),
        ):
            self.assertEqual(result[0], 2, result)
            self.assertIn(pattern, result[2])
        self.assertEqual(self.record("x", *timing, "--run-file", run)[0], 0)
        self.assertEqual(self.record("x", *timing, "--run-file", run, "--replace")[0], 0)
        rc, _, err = self.record("y", *timing, "--run-file", run)
        self.assertEqual(rc, 2)
        self.assertIn("already supports timings.sources_test@release of row 'x'", err)

    def test_malformed_run_files_are_refused(self):
        good = json.loads(Path(self.run_file(KEY)).read_text(encoding="utf-8"))
        bad = ["", "{", "[]", "null", *(json.dumps({k: v for k, v in good.items() if k != gone}) for gone in good)]
        for change in (
            {"schema": "v0"}, {"extra": 1}, {"suites": []}, {"suites": KEY}, {"suites": [1]}, {"command": []},
            {"load_avg_1m": None}, {"load_avg_1m": -1}, {"load_avg_1m": float("nan")}, {"cpu_count": 0}, {"cpu_count": 2.5},
            {"wall_s": None}, {"wall_s": -1}, {"wall_s": 200.0}, {"exit_code": None}, {"exit_code": "0"},
            {"started_at_utc": "yesterday"}, {"started_at_utc": "2026-12-20T00:00:00"},
            {"sampled_at_utc": good["ended_at_utc"]}, {"ended_at_utc": "2999-01-01T00:00:00Z"},
        ):
            bad.append(json.dumps({**good, **change}))
        path = self.dir / "bad.json"
        for text in bad:
            path.write_text(text, encoding="utf-8")
            with self.subTest(text=text):
                rc, _, err = self.record("x", "--timing", f"{KEY}=10", "--run-file", str(path))
                self.assertEqual(rc, 2, err)
                self.assertIn("run file", err)


if __name__ == "__main__":
    unittest.main()
