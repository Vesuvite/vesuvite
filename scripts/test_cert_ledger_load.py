#!/usr/bin/env python3
"""Tests for which loads may shorten an effective duration, over every compared path."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import cert_ledger as cl
import cert_ledger_load as ld
from test_cert_ledger import SAMPLED_HIGH_LOAD, _run_cli, _write_full_playtest_fixture, _write_run_file

KEY = "sources_test@release"
OTHER = "vesuvite_shader_unit@release"
HIGH = {"load_avg_1m": 48.0, "cpu_count": 24}


class LedgerCase(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        self.ledger = self.dir / "ledger.jsonl"
        self.metrics = {"corpus_gate": {"translated": 5, "wall_s": 1.0}}
        self.seed("base", {KEY: 10.0, OTHER: 10.0, "corpus_gate@default": 1.0})

    def seed(self, cert_id: str, durations: dict[str, float], load: dict | None = None) -> None:
        load = load or {"load_avg_1m": 4.0, "cpu_count": 24}
        cl.append_ledger_entry(self.ledger, cl.canonicalize_entry({
            "cert_id": cert_id, "verdict": "certified", "host_load": load, "corpus_gate": {"translated": 5},
            "timings": {key: {"duration_s": dur, **load} for key, dur in durations.items()},
        }))

    def record(self, cert_id: str, *extra: str, metrics: dict | None = None) -> tuple[int, str, str]:
        path = self.dir / f"{cert_id}-metrics.json"
        path.write_text(json.dumps(metrics if metrics is not None else self.metrics), encoding="utf-8")
        return _run_cli(
            "record", "--ledger", str(self.ledger), "--cert-id", cert_id, "--verdict", "certified",
            "--metrics-json", str(path), "--fail-on-regression", *extra,
        )

    def run_file(self, *suites: str, load: float = 48.0, wall_s: float = 30.0, **extra) -> str:
        path = self.dir / f"run-{len(list(self.dir.iterdir()))}.json"
        return str(_write_run_file(path, list(suites), load_avg_1m=load, wall_s=wall_s, **extra))

    def last(self) -> dict:
        return cl.read_ledger(self.ledger)[-1]


class TestOnlyPreRunLoadExcuses(LedgerCase):
    def assert_gated_raw(self, result: tuple[int, str, str], source: str) -> None:
        rc, out, err = result
        self.assertEqual(rc, 1, out + err)
        self.assertIn("REGRESSED (>110%)", out)
        self.assertIn("lf 1.00->1.00", out)
        self.assertIn("Gated on raw duration (factor 1.0, no load credit)", out)
        rec = self.last()
        self.assertEqual(rec["verdict"], "failed")
        self.assertEqual(rec["timings"][KEY], {"duration_s": 20.0, **HIGH, "load_source": source})
        self.assertEqual(_run_cli("diff", "--ledger", str(self.ledger), "base", rec["cert_id"], "--fail-on-regression")[0], 1)

    def test_high_load_after_the_run_does_not_excuse_a_slow_suite(self):
        with mock.patch.object(ld, "detect_host_load", return_value=dict(HIGH)):
            self.assert_gated_raw(self.record("post", "--timing", f"{KEY}=20.0"), ld.LOAD_SOURCE_RECORD_TIME)

    def test_high_load_given_by_hand_does_not_excuse_a_slow_suite(self):
        flags = ("--load-avg", "48", "--cpu-count", "24")
        self.assert_gated_raw(self.record("flags", "--timing", f"{KEY}=20.0", *flags), ld.LOAD_SOURCE_MANUAL)
        self.assert_gated_raw(
            self.record("row", "--timing", f"{KEY}=20.0", metrics={**self.metrics, "host_load": HIGH}),
            ld.LOAD_SOURCE_MANUAL,
        )
        self.assert_gated_raw(
            self.record("timing", metrics={**self.metrics, "timings": {KEY: {"duration_s": 20.0, **HIGH}}}),
            ld.LOAD_SOURCE_MANUAL,
        )

    def test_observed_run_under_high_load_normalizes_the_same_duration(self):
        rc, out, err = self.record("pre", "--timing", f"{KEY}=20.0", "--run-file", self.run_file(KEY))
        self.assertEqual(rc, 0, out + err)
        rec = self.last()
        self.assertEqual(rec["verdict"], "certified")
        self.assertEqual(rec["timings"][KEY]["load_source"], ld.LOAD_SOURCE_PRE_RUN)
        self.assertEqual(rec["timings"][KEY]["run_wall_s"], 30.0)
        self.assertNotEqual(rec["host_load"]["load_source"], ld.LOAD_SOURCE_PRE_RUN)
        self.assertNotIn(f"`{KEY}` (load", out)
        self.assertIn("Observed run sources_test@release: wall 30.000s, exit 0, load 48.00/24", out)
        self.assertEqual(_run_cli("diff", "--ledger", str(self.ledger), "--fail-on-regression")[0], 0)

    def test_run_file_covers_only_its_own_timing(self):
        rc, out, err = self.record(
            "scoped", "--timing", f"{KEY}=20.0", "--timing", f"{OTHER}=20.0",
            "--run-file", self.run_file(KEY),
        )
        self.assertEqual(rc, 1, out + err)
        head = len(cl.read_ledger(self.ledger)) - 1
        gate = cl.evaluate_timings_gate(cl.read_ledger(self.ledger), head)
        self.assertEqual([r.profile_key for r in gate.regressions], [OTHER])

    def test_legacy_baseline_with_high_load_is_compared_raw(self):
        def entry(cert_id: str, dur: float, load: dict) -> dict:
            return cl.canonicalize_entry({
                "cert_id": cert_id, "verdict": "certified", "host_load": load,
                "timings": {KEY: {"duration_s": dur, **load}},
            })

        idle = {"load_avg_1m": 4.0, "cpu_count": 24}
        legacy = entry("legacy", 100.0, HIGH)
        slow_prev = entry("slow-prev", 105.0, idle)
        for head_load in (idle, HIGH, {**idle, "load_source": ld.LOAD_SOURCE_RECORD_TIME}):
            for before in ([legacy], [legacy, slow_prev]):
                for dur, regressed in ((109.0, False), (111.0, True)):
                    with self.subTest(head_load=head_load, rows=len(before), dur=dur):
                        rows = [*before, entry("head", dur, head_load)]
                        gate = cl.evaluate_timings_gate(rows, len(rows) - 1)
                        self.assertEqual(bool(gate.regressions), regressed)
                        self.assertEqual((gate.rows[0].best_cert_id, gate.rows[0].best_cert_eff_s), ("legacy", 100.0))
                        self.assertIn("stored load not used: base 48.00/24", gate.rows[0].delta)
                        self.assertEqual(bool(cl.evaluate_diff(legacy, rows[-1]).regressions), regressed)
        text = cl.format_diff_markdown(legacy, legacy, cl.evaluate_diff(legacy, legacy))
        self.assertIn("base `load=48.00/24 (origin not recorded; not used for adjustment)`", text)

    def test_best_certified_run_is_chosen_by_raw_duration_without_a_sample(self):
        self.seed("loaded-slower", {KEY: 12.0}, load=HIGH)
        rows = cl.read_ledger(self.ledger)
        best = cl.find_best_certified_predecessor(rows, len(rows), KEY)
        self.assertEqual((best[0]["cert_id"], best[2]), ("base", 10))

    def test_claimed_provenance_in_metrics_json_is_refused(self):
        claim = SAMPLED_HIGH_LOAD
        before = self.ledger.read_bytes()
        for metrics in ({"host_load": claim}, {"timings": {KEY: {"duration_s": 20.0, **claim}}}):
            rc, _, err = self.record("claim", "--timing", f"{OTHER}=10", metrics={**self.metrics, **metrics})
            self.assertEqual(rc, 2)
            self.assertIn("--run-file", err)
        self.assertEqual(self.ledger.read_bytes(), before)

    def test_replace_keeps_historical_rows_byte_for_byte(self):
        old = '{"schema_version": 1, "cert_id": "hist", "timestamp_utc": "2026-01-01T00:00:00Z", "verdict": "historical"}\n'
        self.ledger.write_text(old + self.ledger.read_text(encoding="utf-8"), encoding="utf-8")
        self.assertEqual(self.record("x", "--timing", f"{KEY}=10.0")[0], 0)
        before = self.ledger.read_text(encoding="utf-8").splitlines()
        self.assertEqual(self.record("x", "--timing", f"{KEY}=10.5", "--replace")[0], 0)
        after = self.ledger.read_text(encoding="utf-8").splitlines()
        self.assertEqual(after[:2], before[:2])
        self.assertNotEqual(after[2], before[2])


class TestFullPlaytestPath(LedgerCase):
    def test_same_rule_for_summed_case_duration(self):
        key = "playtest_replay_full_2007@rtx4090+radv"
        base_json, base_jsonl = _write_full_playtest_fixture(self.dir, "base", [("cs:1", "compute", "EXACT", 10_000)])
        cand_json, _ = _write_full_playtest_fixture(self.dir, "cand", [("cs:1", "compute", "EXACT", 20_000)])
        self.seed("full", {key: 10.0})
        args = (
            "--timing", f"{key}=20.0", "--playtest-replay-json", str(cand_json),
            "--playtest-baseline-json", str(base_json), "--playtest-baseline-jsonl", str(base_jsonl),
        )
        manual = {**self.metrics, "timings": {key: {"duration_s": 20.0, **HIGH}}}
        with mock.patch.object(ld, "detect_host_load", return_value=dict(HIGH)):
            for cert_id, result in (
                ("post", self.record("post", *args)),
                ("hand", self.record("hand", *args[2:], metrics=manual)),
            ):
                self.assertEqual(result[0], 1, result)
                check = next(e for e in cl.read_ledger(self.ledger) if e["cert_id"] == cert_id)
                self.assertTrue(check["playtest_replay"]["w18_baseline_check"]["duration_regressed"])
        rc, out, err = self.record("pre", *args, "--run-file", self.run_file(key))
        self.assertEqual(rc, 0, out + err)
        self.assertEqual(self.last()["playtest_replay"]["w18_baseline_check"]["duration_ratio_pct"], 100.0)

        def evaluate(load: dict) -> bool:
            return cl.evaluate_full_playtest_against_baseline(
                json.loads(cand_json.read_text(encoding="utf-8")), cand_json.with_suffix(".jsonl"),
                baseline_json_path=base_json, baseline_jsonl_path=base_jsonl, candidate_host_loads=[load],
            )["duration_regressed"]

        self.assertTrue(evaluate(HIGH))
        near_json, _ = _write_full_playtest_fixture(self.dir, "near", [("cs:1", "compute", "EXACT", 10_900)])
        cand_json = near_json
        with mock.patch.object(cl, "DEFAULT_W18_FULL_REPLAY_HOST_LOAD", dict(HIGH)):
            self.assertFalse(evaluate(HIGH))


    def baseline_args(self, cand_ms: int) -> tuple[str, ...]:
        base_json, base_jsonl = _write_full_playtest_fixture(self.dir, "base", [("cs:1", "compute", "EXACT", 100_000)])
        cand_json, _ = _write_full_playtest_fixture(self.dir, "cand", [("cs:1", "compute", "EXACT", cand_ms)])
        return (
            "--playtest-replay-json", str(cand_json),
            "--playtest-baseline-json", str(base_json), "--playtest-baseline-jsonl", str(base_jsonl),
        )

    def test_wall_and_summed_time_of_one_run_are_checked_separately(self):
        wall, summed = "playtest_replay_full_2_wall@gpu", "playtest_replay@gpu"
        self.seed("full", {wall: 100.0, summed: 100.0})
        rc, out, err = self.record(
            "one-run", *self.baseline_args(180_000), "--timing", f"{wall}=200", "--timing", f"{summed}=180",
            "--run-file", self.run_file(wall, summed, wall_s=200.0),
        )
        self.assertEqual(rc, 0, out + err)
        self.assertEqual(self.last()["playtest_replay"]["w18_baseline_check"]["duration_ratio_pct"], 90.0)

    def test_summed_time_of_parallel_cases_above_wall_time_is_compared_raw(self):
        wall = "playtest_replay_full_2_wall@gpu"
        self.seed("full", {wall: 100.0})
        rc, out, _ = self.record(
            "parallel", *self.baseline_args(300_000), "--timing", f"{wall}=200",
            "--run-file", self.run_file(wall, wall_s=200.0),
        )
        self.assertEqual(rc, 1, out)
        check = self.last()["playtest_replay"]["w18_baseline_check"]
        self.assertEqual((check["duration_regressed"], check["duration_ratio_pct"]), (True, 300.0))
        gate = cl.evaluate_timings_gate(rows := cl.read_ledger(self.ledger), len(rows) - 1)
        self.assertEqual([r.status for r in gate.rows if r.profile_key == wall], ["OK"])


    def test_report_cannot_borrow_the_load_or_wall_time_of_another_replay(self):
        mine, args = "playtest_replay_full_1_a@gpu", self.baseline_args(150_000)
        for i, other in enumerate(("playtest_replay_full_2_b@gpu", "playtest_replay@gpu")):
            for j, own in enumerate((mine, "playtest_replay_full_9_z@gpu")):
                self.seed(f"full-{i}{j}", {own: 100.0, other: 200.0})
                rc, out, _ = self.record(
                    f"borrow-{i}{j}", *args, "--timing", f"{own}=100", "--timing", f"{other}=200",
                    "--run-file", self.run_file(own, wall_s=100.0, ended_ago_s=1000.0),
                    "--run-file", self.run_file(other, wall_s=200.0),
                )
                self.assertEqual(rc, 1, out)
                check = self.last()["playtest_replay"]["w18_baseline_check"]
                self.assertEqual((check["duration_regressed"], check["duration_ratio_pct"]), (True, 150.0))


class TestStoredPlaytestVerdict(LedgerCase):
    """The timing verdict stored in w18_baseline_check is recomputed wherever it is read."""

    def row(self, cert_id: str, verdict: str = "certified", timing_s: float = 1.0, **check) -> dict:
        stored = {
            "jsonl_present": True, "passed": True, "baseline_cases": 1, "candidate_cases": 1, "missing_ids_count": 0,
            "regressed_ids_count": 0, "improved_ids_count": 0, "failed_count": 0,
            "baseline_summed_duration_s": 100.0, "candidate_summed_duration_s": 150.0,
            "duration_ratio_pct": 75.0, "duration_regressed": False, **check,
        }
        entry = cl.canonicalize_entry({
            "cert_id": cert_id, "verdict": verdict, "host_load": HIGH,
            "timings": {KEY: {"duration_s": timing_s, **HIGH}},
            "playtest_replay": {"mode": "full_playtest", "admitted": 1, "exact": 1, "w18_baseline_check": stored},
        })
        cl.append_ledger_entry(self.ledger, entry)
        return entry

    def test_stored_pass_with_post_run_credit_is_a_regression_everywhere(self):
        row = self.row("stored")
        self.assertIn(cl.STATUS_REGRESSED_DURATION, [r.status for r in cl.evaluate_absolute_failures(row)])
        rc, out, _ = _run_cli("diff", "--ledger", str(self.ledger), "--fail-on-regression")
        self.assertEqual(rc, 1)
        self.assertIn("| `playtest_replay.w18_summed_case_duration_s` | 100.00s | 150.00s | +50.00s (eff 150.0%", out)
        row_line = next(line for line in out.splitlines() if line.startswith("| `playtest_replay.w18_summed"))
        self.assertNotIn("IMPROVED", row_line)
        summary = _run_cli("summary", "--ledger", str(self.ledger))[1]
        self.assertIn("1/1 (time>110%)", summary)
        self.assertIn(f"`certified` {cl.BAD_PLAYTEST_TIMING_FLAG}", summary)

    def test_rows_with_a_disproved_time_are_no_certified_baseline(self):
        self.row("stored")
        self.row("head", verdict="failed", timing_s=10.0, candidate_summed_duration_s=100.0)
        rows = cl.read_ledger(self.ledger)
        self.assertEqual(cl.find_best_certified_predecessor(rows, 2, KEY)[0]["cert_id"], "base")
        self.assertEqual(cl._find_prior_certified(rows, 2)["cert_id"], "base")
        self.assertEqual(cl.evaluate_timings_gate(rows, 2).rows[0].prev_flag, f" {cl.BAD_PLAYTEST_TIMING_FLAG}")

    def test_missing_durations_are_unverifiable_and_never_pass(self):
        for i, gone in enumerate(({"candidate_summed_duration_s": None}, {"baseline_summed_duration_s": None})):
            with self.subTest(gone=gone):
                row = self.row(f"gone-{i}", **gone)
                self.assertIn(cl.STATUS_UNVERIFIABLE, [r.status for r in cl.evaluate_absolute_failures(row)])
                rc, out, _ = _run_cli("diff", "--ledger", str(self.ledger), "--fail-on-regression")
                self.assertEqual(rc, 1)
                self.assertIn(cl.STATUS_UNVERIFIABLE, out)
                self.assertIn("time unverifiable", _run_cli("summary", "--ledger", str(self.ledger), "--last", "1")[1])

    def test_check_is_judged_even_without_full_playtest_mode(self):
        row = self.row("no-mode")
        row["playtest_replay"]["mode"] = None
        self.assertEqual([r.status for r in cl.evaluate_absolute_failures(row)], [cl.STATUS_REGRESSED_DURATION])

    def test_a_time_that_holds_up_raw_passes(self):
        row = self.row("fine", candidate_summed_duration_s=109.0)
        self.assertEqual(cl.evaluate_absolute_failures(row), [])

    def test_record_refuses_a_ready_made_check(self):
        check = {"passed": True, "jsonl_present": True, "duration_regressed": False}
        rc, _, err = self.record("made", metrics={**self.metrics, "playtest_replay": {"w18_baseline_check": check}})
        self.assertEqual(rc, 2)
        self.assertIn("computed by record", err)


class TestLedgerProvenance(LedgerCase):
    def test_ledger_rejects_inconsistent_provenance(self):
        for bad in (
            {"load_source": "guess"}, {"load_source": "pre_run_sample"},
            {"load_source": "manual", "load_sampled_at_utc": "2026-12-20T00:00:00Z"},
            {"load_source": "manual", "run_wall_s": 5.0},
            {"load_source": "pre_run_sample", "load_sampled_at_utc": "2026-12-20T00:00:00Z"},
        ):
            with self.assertRaises(ValueError):
                cl.canonicalize_entry({
                    "cert_id": "x", "verdict": "failed", "timings": {KEY: {"duration_s": 1.0, **HIGH, **bad}},
                })
        with self.assertRaisesRegex(ValueError, "never to a whole row"):
            cl.canonicalize_entry({"cert_id": "x", "verdict": "failed", "host_load": SAMPLED_HIGH_LOAD})


if __name__ == "__main__":
    unittest.main()
