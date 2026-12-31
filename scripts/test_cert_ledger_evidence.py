#!/usr/bin/env python3
"""Tests for the evidence a certified row must carry and for skipped-test counts."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import unittest

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import cert_ledger as cl
import cert_ledger_evidence as ev
from test_cert_ledger import _base_entry, _run_cli

LOAD = {"load_avg_1m": 4.0, "cpu_count": 24}


class LedgerCase(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        self.ledger = self.dir / "ledger.jsonl"

    def seed(self, **row) -> dict:
        entry = cl.canonicalize_entry({"verdict": "certified", "host_load": LOAD, **row})
        cl.append_ledger_entry(self.ledger, entry)
        return entry

    def record(self, cert_id: str, metrics: dict, *extra: str, verdict: str = "certified") -> tuple[int, str, str]:
        path = self.dir / f"{cert_id}.json"
        path.write_text(json.dumps(metrics), encoding="utf-8")
        return _run_cli(
            "record", "--ledger", str(self.ledger), "--cert-id", cert_id, "--verdict", verdict,
            "--metrics-json", str(path), *extra,
        )


class TestCertifiedNeedsMetrics(LedgerCase):
    TIMING = ("--timing", "sources_test@release=1.0", "--bootstrap-new-profile", "sources_test@release")

    def test_record_refuses_certified_without_results_and_writes_nothing(self):
        empty_groups = {
            "all null": {group: None for group in ev.METRIC_GROUPS},
            "absent": {},
            "null leaves": {
                "corpus_gate": {"translated": None, "wall_s": None},
                "suites": {"vk_smoke": {"passed": None, "failed": None}},
                "gpu_exec_stats": {"occupancy_tiers": {"le_64": None}},
            },
            "timings only": {
                "corpus_gate": {"wall_s": 3.0},
                "isa_matrix": {"strict_duration_s": 3.0, "nvobs_duration_s": 3.0},
                "suites": {"vk_smoke": {"skipped": 0, "duration_s": 3.0}},
            },
            "names only": {
                "live_veprof": {"veprof_name": "vesuvite-1.veprof"},
                "playtest_replay": {"mode": "fast", "veprof_name": "a.veprof", "duration_s": 3.0},
            },
        }
        for existing in (False, True):
            if existing:
                self.seed(cert_id="old", corpus_gate={"translated": 1})
            before = self.ledger.read_bytes() if existing else None
            for name, metrics in empty_groups.items():
                with self.subTest(name=name, existing=existing):
                    rc, out, err = self.record("bare", metrics, *self.TIMING)
                    self.assertEqual(rc, 2, out + err)
                    self.assertIn("refusing verdict 'certified'", err)
                    for group in ev.METRIC_GROUPS:
                        self.assertIn(group, err)
                    self.assertEqual(self.ledger.read_bytes() if self.ledger.exists() else None, before)

    def test_names_paths_and_baseline_metadata_never_count_at_any_depth(self):
        for group in (
            {"w18_baseline_check": {"baseline_json": "/tmp/base.json"}},
            {"w18_baseline_check": {"baseline_cases": 2083, "baseline_summed_duration_s": 4600.4, "passed": True}},
            {"w18_baseline_check": {"candidate_jsonl": "c.jsonl", "missing_ids_sample": ["cs:1"]}},
        ):
            self.assertTrue(ev.lacks_metrics(cl.canonicalize_entry(
                {"cert_id": "x", "verdict": "certified", "playtest_replay": group}
            )), group)
        self.assertTrue(ev.lacks_metrics({"nv_compile_bench": {"shaders": {"ab": {"path": "x", "names": ["y"]}}}}))
        self.assertFalse(ev.lacks_metrics({"nv_compile_bench": {"shaders": {"ab": {"regs": 0}}}}))
        partial = self.dir / "partial.json"
        partial.write_text(json.dumps({"w18_baseline_check": {"baseline_json": "/tmp/base.json"}}), encoding="utf-8")
        rc, _, err = self.record("partial", {}, *self.TIMING, "--playtest-replay-json", str(partial))
        self.assertEqual(rc, 2, err)
        self.assertFalse(self.ledger.exists())

    def test_other_verdicts_and_any_single_group_stay_recordable(self):
        rc, out, err = self.record("failed", {}, *self.TIMING, verdict="failed")
        self.assertEqual(rc, 0, out + err)
        rc, out, err = self.record("ok", {"gpu_exec_stats": {"pipeline_count": 0}}, *self.TIMING)
        self.assertEqual(rc, 0, out + err)
        self.assertEqual(cl.read_ledger(self.ledger)[-1]["verdict"], "certified")

    def test_existing_row_loads_and_is_flagged_when_shown_or_used_as_baseline(self):
        timing = {"sources_test@release": {"duration_s": 1.0, **LOAD}}
        self.seed(cert_id="bare", timings=timing)
        self.seed(cert_id="good", timings=timing, corpus_gate={"translated": 5})
        self.seed(cert_id="head", timings=timing, corpus_gate={"translated": 5})

        _, summary, _ = _run_cli("summary", "--ledger", str(self.ledger))
        flagged = [line for line in summary.splitlines() if ev.NO_METRICS_FLAG in line]
        self.assertEqual(len(flagged), 2, summary)
        self.assertTrue(all("`bare`" in line for line in flagged))

        _, diff, _ = _run_cli("diff", "--ledger", str(self.ledger), "bare", "good")
        self.assertIn(f"**{ev.NO_METRICS_FLAG}:** baseline `bare`", diff)
        self.assertIn(f"| `sources_test@release` | `bare` {ev.NO_METRICS_FLAG} |", diff)

        # `bare` is neither head nor diff base here, only the best certified timing.
        _, diff, _ = _run_cli("diff", "--ledger", str(self.ledger), "good", "head")
        self.assertNotIn(f"`bare` {ev.NO_METRICS_FLAG}", diff)
        fast = {"sources_test@release": {"duration_s": 0.95, **LOAD}}
        self.seed(cert_id="bare-fast", timings=fast)
        self.seed(cert_id="good-2", timings=timing, corpus_gate={"translated": 5})
        self.seed(cert_id="head-2", timings=timing, corpus_gate={"translated": 5})
        _, diff, _ = _run_cli("diff", "--ledger", str(self.ledger), "good-2", "head-2")
        self.assertRegex(diff, rf"`bare-fast` \([^)]*\) {ev.NO_METRICS_FLAG}")


class TestSkippedCounts(LedgerCase):
    BOOT = ("--bootstrap-new-profile", "vk_smoke@default")

    @staticmethod
    def suite(**extra) -> dict:
        return {"suites": {"vk_smoke": {"passed": 90, "failed": 0, "duration_s": 5.0, **extra}}}

    def test_certified_requires_a_valid_skipped_count(self):
        for extra in ({}, {"skipped": None}):
            rc, _, err = self.record("a", self.suite(**extra), *self.BOOT)
            self.assertEqual(rc, 2)
            self.assertIn("suites.vk_smoke.skipped", err)
        for bad in (-1, 1.5, True, "3"):
            rc, _, err = self.record("a", self.suite(skipped=bad), *self.BOOT)
            self.assertEqual(rc, 2, bad)
            self.assertIn("suites.vk_smoke.skipped", err)
        self.assertFalse(self.ledger.exists())

        rc, out, err = self.record("open", self.suite(), *self.BOOT, verdict="failed")
        self.assertEqual(rc, 0, out + err)
        rc, out, err = self.record("a", self.suite(skipped=2), *self.BOOT)
        self.assertEqual(rc, 0, out + err)
        self.assertEqual(cl.read_ledger(self.ledger)[-1]["suites"]["vk_smoke"]["skipped"], 2)

    def test_rise_is_a_warning_and_not_a_regression(self):
        self.assertEqual(self.record("a", self.suite(skipped=2), *self.BOOT)[0], 0)
        rc, out, err = self.record("b", self.suite(skipped=5), "--fail-on-regression")
        self.assertEqual(rc, 0, out + err)
        self.assertEqual(cl.read_ledger(self.ledger)[-1]["verdict"], "certified")
        for text in (out, _run_cli("diff", "--ledger", str(self.ledger), "--fail-on-regression")[1]):
            self.assertIn(f"| `suites.vk_smoke.skipped` | 2 | 5 | +3 | {ev.STATUS_WARNING_SKIPPED_ROSE} |", text)
            self.assertIn("**Warnings:** 1 (not regressions): suites.vk_smoke.skipped 2 -> 5", text)
        self.assertIn("skipped 5", _run_cli("summary", "--ledger", str(self.ledger), "--last", "1")[1])

    def test_old_rows_show_unknown_and_never_zero(self):
        old = _base_entry(cert_id="old")
        new = _base_entry(cert_id="new")
        new["suites"]["vk_smoke"]["skipped"] = 0
        self.assertIn("skipped unknown)", cl.format_summary_markdown([old]))
        self.assertIn("skipped 0+unknown)", cl.format_summary_markdown([new]))

        def row(base: dict, head: dict) -> cl.DiffRow:
            rows = cl.evaluate_diff(base, head).rows
            return next(r for r in rows if r.metric == "suites.vk_smoke.skipped")

        self.assertEqual((row(old, new).base_val, row(old, new).head_val), ("unknown", 0))
        self.assertEqual(row(old, new).status, ev.STATUS_INFO_SKIPPED_UNKNOWN)
        self.assertEqual(row(new, old).head_val, "unknown")
        self.assertEqual(row(new, old).status, ev.STATUS_WARNING_SKIPPED_UNKNOWN)


if __name__ == "__main__":
    unittest.main()
