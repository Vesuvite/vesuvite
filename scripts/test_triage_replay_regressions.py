#!/usr/bin/env python3
"""Unit tests for scripts/triage_replay_regressions.py."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import triage_replay_regressions as triage


def _row(
    row_id: str,
    verdict: str,
    *,
    kind: str = "compute",
    first_hash: str = "aaaaaaaaaaaaaaaa",
    pixel_hash: str | None = None,
    split_class: str | None = None,
    unstable_modes: list[str] | None = None,
    max_ulp: int | None = None,
    first_diff_region: str | None = None,
    concrete_samples: list[dict] | None = None,
) -> dict:
    return {
        "id": row_id,
        "kind": kind,
        "first_hash": first_hash,
        "pixel_hash": pixel_hash,
        "verdict": verdict,
        "feature_tags": [],
        "detail": "",
        "diff": {
            "split_class": split_class,
            "unstable_modes": unstable_modes or [],
            "max_ulp": max_ulp,
            "max_abs_diff": 0.1 if max_ulp else None,
            "has_nan_or_inf_diff": False,
            "has_zero_vs_nonzero": False,
            "has_sign_flip": False,
            "first_diff_region": first_diff_region,
            "concrete_samples": concrete_samples or [],
        },
    }


class TriageReplayRegressionsTest(unittest.TestCase):
    def test_clusters_identical_sample_failures_and_separates_distinct(self) -> None:
        base = {
            "ms_ps:a+1": _row("ms_ps:a+1", "EXACT", kind="mesh_pixel", first_hash="1111", pixel_hash="2222"),
            "ms_ps:b+2": _row("ms_ps:b+2", "EXACT", kind="mesh_pixel", first_hash="3333", pixel_hash="4444"),
            "cs:wave": _row("cs:wave", "EXACT", kind="compute", first_hash="5555"),
            "cs:fixed": _row("cs:fixed", "LOOP_CAP", kind="compute", first_hash="6666"),
        }
        shared_sample = [{"region": "region0", "index": 2048, "rtx32": "be0408c8", "radv32": "be0408fa"}]
        cand = {
            "ms_ps:a+1": _row(
                "ms_ps:a+1",
                "DIVERGENT",
                kind="mesh_pixel",
                first_hash="1111",
                pixel_hash="2222",
                split_class="VENDOR_SPLIT",
                max_ulp=132,
                first_diff_region="region0",
                concrete_samples=shared_sample,
            ),
            "ms_ps:b+2": _row(
                "ms_ps:b+2",
                "DIVERGENT",
                kind="mesh_pixel",
                first_hash="3333",
                pixel_hash="4444",
                split_class="VENDOR_SPLIT",
                max_ulp=132,
                first_diff_region="region0",
                concrete_samples=shared_sample,
            ),
            "cs:wave": _row(
                "cs:wave",
                "DIVERGENT",
                kind="compute",
                first_hash="5555",
                split_class="WAVE_LOWERING",
                max_ulp=10,
            ),
            "cs:fixed": _row("cs:fixed", "EXACT", kind="compute", first_hash="6666"),
        }

        regs, imps = triage.diff_replays(base, cand)
        self.assertEqual(len(regs), 3)
        self.assertEqual(len(imps), 1)
        self.assertEqual(imps[0]["id"], "cs:fixed")

        clusters = triage.cluster_regressions(regs)
        self.assertEqual(len(clusters), 2)
        self.assertEqual(clusters[0].members, ["ms_ps:a+1", "ms_ps:b+2"])
        self.assertEqual(clusters[1].members, ["cs:wave"])

    def test_profile_selection_matches_mismatch_class(self) -> None:
        wave_reg = triage.diff_replays(
            {"cs:w": _row("cs:w", "EXACT")},
            {"cs:w": _row("cs:w", "DIVERGENT", split_class="WAVE_LOWERING")},
        )[0][0]
        self.assertEqual([lbl for lbl, _ in triage.inspect_profiles_for(wave_reg)], ["radv_w32", "radv_w64"])

        unstable_reg = triage.diff_replays(
            {"cs:u": _row("cs:u", "EXACT")},
            {"cs:u": _row("cs:u", "UNSTABLE", unstable_modes=["rtx32"])},
        )[0][0]
        self.assertEqual([lbl for lbl, _ in triage.inspect_profiles_for(unstable_reg)], ["rtx32_optdiff"])

    def test_cli_writes_markdown_and_json(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            base_p = Path(td) / "base.jsonl"
            cand_p = Path(td) / "cand.jsonl"
            out_md = Path(td) / "out.md"
            out_json = Path(td) / "out.json"
            base_p.write_text(json.dumps(_row("cs:1", "EXACT")) + "\n", encoding="utf-8")
            cand_p.write_text(
                json.dumps(_row("cs:1", "DIVERGENT", split_class="VENDOR_SPLIT", max_ulp=42)) + "\n",
                encoding="utf-8",
            )
            rc = triage.main(["--base", str(base_p), "--cand", str(cand_p), "--out-md", str(out_md), "--out-json", str(out_json)])
            self.assertEqual(rc, 0)
            self.assertIn("cs:1", out_md.read_text(encoding="utf-8"))
            parsed = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertEqual(parsed["regression_count"], 1)
            self.assertEqual(len(parsed["clusters"]), 1)


if __name__ == "__main__":
    unittest.main()
