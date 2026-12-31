#!/usr/bin/env python3
"""Unit and CLI integration tests for scripts/cert_ledger.py."""

from __future__ import annotations

import contextlib
from datetime import datetime, timedelta, timezone
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest

SCRIPTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPTS_DIR.parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import cert_ledger as cl


SAMPLED_HIGH_LOAD = {
    "load_avg_1m": 48.0,
    "cpu_count": 24,
    "load_source": "pre_run_sample",
    "load_sampled_at_utc": "2026-12-19T00:00:00Z",
    "run_wall_s": 1000.0,
}


def _run_cli(*argv: str) -> tuple[int, str, str]:
    stdout_buf = io.StringIO()
    stderr_buf = io.StringIO()
    with contextlib.redirect_stdout(stdout_buf), contextlib.redirect_stderr(stderr_buf):
        rc = cl.main(list(argv))
    return rc, stdout_buf.getvalue(), stderr_buf.getvalue()


def _write_run_file(
    path: Path, suites: list[str], *, load_avg_1m: float, wall_s: float, ended_ago_s: float = 0.0, exit_code: int = 0
) -> Path:
    ended = datetime.now(timezone.utc) - timedelta(seconds=ended_ago_s)
    started = ended - timedelta(seconds=wall_s)
    path.write_text(
        json.dumps({
            "schema": "cert-ledger-run/v1",
            "suites": suites,
            "command": ["cargo", "test"],
            "sampled_at_utc": (started - timedelta(milliseconds=5)).isoformat(),
            "load_avg_1m": load_avg_1m,
            "cpu_count": 24,
            "started_at_utc": started.isoformat(),
            "ended_at_utc": ended.isoformat(),
            "wall_s": wall_s,
            "exit_code": exit_code,
        }),
        encoding="utf-8",
    )
    return path


def _base_entry(**overrides) -> dict:
    raw = {
        "schema_version": 1,
        "cert_id": "base-1",
        "commit_sha": "aaaa1111",
        "timestamp_utc": "2026-12-19T00:00:00Z",
        "gpu": "NVIDIA GeForce RTX 4090",
        "driver": "620.85.2.0",
        "verdict": "certified",
        "notes": "baseline",
        "host_load": {"load_avg_1m": 4.0, "cpu_count": 24},
        "isa_matrix": {
            "strict_passed": 8,
            "strict_total": 8,
            "strict_duration_s": 12.0,
            "nvobs_passed": 2,
            "nvobs_total": 2,
            "nvobs_duration_s": 4.0,
        },
        "corpus_gate": {
            "translated": 38118,
            "total": 38118,
            "refused": 0,
            "panics": 0,
            "decompile_p50_ms": 0.40,
            "decompile_p95_ms": 2.00,
            "decompile_p99_ms": 5.00,
            "decompile_max_ms": 30.00,
            "wall_s": 8.00,
        },
        "suites": {
            "vk_smoke": {"passed": 90, "failed": 0, "duration_s": 50.0},
            "shader_math_oracle": {"passed": 249, "failed": 0, "duration_s": 100.0},
            "shader_graphics_oracle": {"passed": 64, "failed": 0, "duration_s": 200.0},
            "veprof_replay_unit": {"passed": 312, "failed": 0, "duration_s": 0.84},
            "veprof_live_replay_acceptance": {"passed": 1, "failed": 0, "duration_s": 20.0},
            "veprof_replay_diff": {
                "admitted": 7,
                "exact": 7,
                "within_tol": 0,
                "divergent": 0,
                "failed": 0,
                "duration_s": 100.0,
            },
        },
        "playtest_replay": {
            "veprof_name": "vesuvite-1.veprof",
            "total_pipelines": 2007,
            "admitted": 1900,
            "exact": 1850,
            "order_only": 30,
            "tolerated": 20,
            "divergent": 0,
            "unstable": 0,
            "failed": 0,
            "unadmitted": 107,
            "duration_s": 300.0,
            "by_kind": {
                "cs": 800,
                "vs_ps": 600,
                "ms_ps": 300,
                "ms_depth": 100,
                "vs_depth": 80,
                "replacements": 20,
            },
        },
        "nv_compile_bench": {
            "total_nvvm_s": 10.0,
            "total_smem_spill_bytes": 100,
            "max_regs": 96,
            "shaders": {
                "17af15c4015cb4b6": {
                    "regs": 80,
                    "occupancy_pct": 75.0,
                    "smem_spill_bytes": 0,
                    "nvvm_ms": 4000.0,
                    "spv_words": 2000,
                    "phis": 12,
                    "barriers": 2,
                },
                "8bbcbda6008eaa37": {
                    "regs": 96,
                    "occupancy_pct": 66.7,
                    "smem_spill_bytes": 100,
                    "nvvm_ms": 6000.0,
                    "spv_words": 3000,
                    "phis": 20,
                    "barriers": 4,
                },
            },
        },
        "live_veprof": {
            "veprof_name": "vesuvite-1.veprof",
            "steady_fps": 100.0,
            "frame_p50_ms": 10.0,
            "frame_p95_ms": 20.0,
            "low_1pct_fps": 60.0,
            "prep_p50_ms": 5.0,
            "lto_swapped": 0,
            "pbin_misses": 0,
            "vram_peak_mib": 11000,
        },
        "vvl_syncval": {
            "hazards": 0,
            "warnings": 0,
            "duration_s": 30.0,
        },
        "gpu_exec_stats": {
            "pipeline_count": 200,
            "cs_count": 120,
            "gfx_count": 80,
            "total_smem_spill_bytes": 1000,
            "occupancy_tiers": {
                "le_64": 80,
                "le_96": 60,
                "le_128": 40,
                "le_168": 15,
                "gt_168": 5,
            },
            "p95_regs": 96,
            "max_regs": 180,
        },
    }
    raw.update(overrides)
    return cl.canonicalize_entry(raw)


class TestAdaOccupancyHelper(unittest.TestCase):
    def test_exact_tier_boundaries(self):
        cases = [
            (0, 100.0),
            (1, 100.0),
            (64, 100.0),
            (65, 75.0),
            (80, 75.0),
            (81, 66.7),
            (96, 66.7),
            (97, 50.0),
            (128, 50.0),
            (129, 33.3),
            (168, 33.3),
            (169, 16.7),
            (255, 16.7),
            (256, 0.0),
        ]
        for regs, expected in cases:
            self.assertEqual(cl.ada_sm89_occupancy_pct(regs), expected, f"regs={regs}")
        self.assertIsNone(cl.ada_sm89_occupancy_pct(None))

    def test_invalid_regs_fail_closed(self):
        with self.assertRaises(ValueError):
            cl.ada_sm89_occupancy_pct(-1)
        with self.assertRaises(ValueError):
            cl.ada_sm89_occupancy_pct(True)  # type: ignore[arg-type]


class TestCanonicalization(unittest.TestCase):
    def test_missing_fields_stay_null_not_zero(self):
        entry = cl.canonicalize_entry({
            "cert_id": "minimal",
            "verdict": "certified",
            "corpus_gate": {"translated": 10, "total": 10},
        })
        self.assertIsNone(entry["isa_matrix"])
        self.assertIsNone(entry["suites"])
        self.assertIsNone(entry["playtest_replay"])
        self.assertIsNone(entry["nv_compile_bench"])
        self.assertIsNone(entry["live_veprof"])
        self.assertEqual(entry["corpus_gate"]["translated"], 10)
        self.assertIsNone(entry["corpus_gate"]["refused"])
        self.assertIsNone(entry["corpus_gate"]["panics"])
        self.assertIsNone(entry["corpus_gate"]["faulted"])
        self.assertIsNone(entry["corpus_gate"]["invalid"])
        self.assertIsNone(entry["corpus_gate"]["gate_passed"])
        self.assertIsNone(entry["corpus_gate"]["decompile_p95_ms"])

    def test_nv_bench_derives_aggregates_only_when_complete(self):
        partial = cl.canonicalize_entry({
            "cert_id": "partial-nv",
            "verdict": "certified",
            "nv_compile_bench": {
                "shaders": {
                    "aaaaaaaaaaaaaaaa": {"regs": 80, "nvvm_ms": 1000.0, "smem_spill_bytes": 0},
                    "bbbbbbbbbbbbbbbb": {"regs": 96, "nvvm_ms": None, "smem_spill_bytes": 64},
                }
            },
        })
        nv = partial["nv_compile_bench"]
        self.assertIsNone(nv["total_nvvm_s"])
        self.assertEqual(nv["total_smem_spill_bytes"], 64)
        self.assertEqual(nv["max_regs"], 96)
        self.assertEqual(nv["shaders"]["aaaaaaaaaaaaaaaa"]["occupancy_pct"], 75.0)
        self.assertEqual(nv["shaders"]["bbbbbbbbbbbbbbbb"]["occupancy_pct"], 66.7)

    def test_validation_rejects_bad_verdict_and_types(self):
        with self.assertRaises(ValueError):
            cl.canonicalize_entry({"cert_id": "x", "verdict": "maybe"})
        with self.assertRaises(ValueError):
            cl.canonicalize_entry({"cert_id": "x", "verdict": "certified", "schema_version": 2})
        with self.assertRaises(ValueError):
            cl.canonicalize_entry({
                "cert_id": "x",
                "verdict": "certified",
                "isa_matrix": {"strict_passed": True},
            })
        with self.assertRaises(ValueError):
            cl.canonicalize_entry({
                "cert_id": "x",
                "verdict": "certified",
                "live_veprof": {"steady_fps": float("nan")},
            })
        for bad_cg in (
            {"faulted": -1},
            {"faulted": True},
            {"faulted": 1.0},
            {"invalid": -1},
            {"invalid": False},
            {"invalid": "0"},
            {"gate_passed": "yes"},
            {"gate_passed": 1},
            {"gate_passed": 0},
        ):
            with self.assertRaises(ValueError, msg=f"bad_cg={bad_cg!r}"):
                cl.canonicalize_entry({"cert_id": "x", "verdict": "certified", "corpus_gate": bad_cg})


class TestParsers(unittest.TestCase):
    def test_parse_veprof_summary_prefers_steady_tail(self):
        sample = """=== Vesuvite Capture Summary ===
File:         target/release/logs/vesuvite-1797722072.veprof
Commit:       64e37773   Build: release
GPU:          NVIDIA GeForce RTX 4090   Driver: 620.85.2.0   Vulkan: 1.4.303
Platform:     linux/x86_64   Display: borderless
Flags:        card_budget_mb=10240  placed_arenas=false  card_times=false
Status:       finished   dropped_messages=0

--- Whole-3D (1200 frames, #10..#1209) ---
FPS:          27.10   1% low: 10.50   0.1% low: 6.10
frame_ms:     p50=38.00  p95=50.00  p99=62.00  max=120.00
prep_ms:      p50=6.10  p95=10.00  mean=6.30

--- Steady-Tail (last 25%) (300 frames, #910..#1209) ---
FPS:          25.85   1% low: 9.18   0.1% low: 4.50
frame_ms:     p50=40.14  p95=53.04  p99=60.12  max=115.00
prep_ms:      p50=6.76  p95=10.50  mean=6.90

--- Memory (50 snapshots) ---
VRAM:         peak 11,106 MiB  median 10,800.0 MiB  (budget 10,240 MiB)

--- Subsystems (50 snapshots) ---
set0 upload:  holds=12  wait_max=10.00 us  held_max=25.00 us  staged_batches=100  staged_bytes=12345  upload_grows=0
LTO:          queued=0  swapped=0  failed=0  dropped_full=0  link_ms=0
"""
        live, meta = cl.parse_veprof_summary(sample)
        self.assertEqual(meta, {"gpu": "NVIDIA GeForce RTX 4090", "driver": "620.85.2.0"})
        self.assertEqual(live["veprof_name"], "vesuvite-1797722072.veprof")
        self.assertEqual(live["steady_fps"], 25.85)
        self.assertEqual(live["low_1pct_fps"], 9.18)
        self.assertEqual(live["frame_p50_ms"], 40.14)
        self.assertEqual(live["frame_p95_ms"], 53.04)
        self.assertEqual(live["prep_p50_ms"], 6.76)
        self.assertEqual(live["vram_peak_mib"], 11106)
        self.assertEqual(live["lto_swapped"], 0)
        self.assertIsNone(live["pbin_misses"])

    def test_parse_veprof_summary_with_pbin_misses(self):
        sample = """--- Whole-3D (100 frames, #1..#100) ---
FPS:          30.00   1% low: 20.00   0.1% low: 15.00
frame_ms:     p50=33.33  p95=40.00  p99=45.00  max=50.00
prep_ms:      p50=5.00  p95=8.00  mean=5.50
pbin_misses=3
"""
        live, _ = cl.parse_veprof_summary(sample)
        self.assertEqual(live["steady_fps"], 30.0)
        self.assertEqual(live["pbin_misses"], 3)

    def test_parse_nv_bench(self):
        sample = """BENCH_DEVICE NVIDIA GeForce RTX 4090 pipeline_robustness_ssbo2=on storageBuffers=ROBUST_BUFFER_ACCESS_2 pbin=off desc_buf=off full_sg=on strip=none
BENCH path=/tmp/cs_17af15c4015cb4b6.spv spv_bytes=8192 bindings=14 wall_ms=1450 cpu_ms=1410 pbin_ms=0.0 pbin_cpu_ms=0.0 pbin_count=0 pbin_bytes=0 rss_peak_delta_mib=40 ru_nivcsw=5 ru_majflt=0 pipeline_robustness_ssbo2=on storageBuffers=ROBUST_BUFFER_ACCESS_2 desc_buf=off full_sg=on strip=none stripped=(0,0,0)
BENCH_EXEC name=main subgroup=32 [Binary Size=65536] [Register Count=96] [Shared Memory Size=16384] [Local Memory Size=128] <SASS text=true bytes=12000>
BENCH path=/tmp/8bbcbda6008eaa37.vsv2 spv_bytes=4096 bindings=8 wall_ms=550 cpu_ms=540 pbin_ms=0.0 pbin_cpu_ms=0.0 pbin_count=0 pbin_bytes=0 rss_peak_delta_mib=20 ru_nivcsw=2 ru_majflt=0 pipeline_robustness_ssbo2=on storageBuffers=ROBUST_BUFFER_ACCESS_2 desc_buf=off full_sg=on strip=none stripped=(0,0,0)
BENCH_EXEC name=main subgroup=32 [Binary Size=32768] [Register Count=64] [Shared Memory Size=8192] [Local Memory Size=0]
"""
        raw_nv, meta = cl.parse_nv_bench(sample)
        self.assertEqual(meta, {"gpu": "NVIDIA GeForce RTX 4090"})
        entry = cl.canonicalize_entry({"cert_id": "nv", "verdict": "certified", "nv_compile_bench": raw_nv})
        nv = entry["nv_compile_bench"]
        self.assertEqual(nv["total_nvvm_s"], 2.0)
        self.assertEqual(nv["total_smem_spill_bytes"], 128)
        self.assertEqual(nv["max_regs"], 96)
        s1 = nv["shaders"]["17af15c4015cb4b6"]
        self.assertEqual(s1["regs"], 96)
        self.assertEqual(s1["occupancy_pct"], 66.7)
        self.assertEqual(s1["smem_spill_bytes"], 128)
        self.assertEqual(s1["spv_words"], 2048)
        self.assertEqual(s1["nvvm_ms"], 1450.0)
        s2 = nv["shaders"]["8bbcbda6008eaa37"]
        self.assertEqual(s2["regs"], 64)
        self.assertEqual(s2["occupancy_pct"], 100.0)
        self.assertEqual(s2["smem_spill_bytes"], 0)

    def test_parse_corpus_gate_all_formats(self):
        standard = """corpus created-shaders.bin: 19059 unique shaders (0 duplicate, 0 unparsable skipped), waves [32, 64], 24 jobs
wave32: 19059 shaders, 19059 translated, 0 failed (0 panics), 0 invalid (in-process); 4.12s
  excl_scan=10 incl_scan=5 reduce=2 storage_stores=100 image_writes=10 atomics=5 barriers=30 zero_exec=0 dead_latch=0
  latency (n=19059): p50=0.42ms p90=1.10ms p95=1.85ms p99=4.50ms max=32.10ms mean=0.61ms
wave64: 19059 shaders, 19058 translated, 1 failed (0 panics), 0 invalid (in-process); 3.98s
  excl_scan=10 incl_scan=5 reduce=2 storage_stores=100 image_writes=10 atomics=5 barriers=30 zero_exec=0 dead_latch=0
  latency (n=19058): p50=0.40ms p90=1.05ms p95=1.95ms p99=4.20ms max=35.00ms mean=0.58ms
corpus gate FAIL against baseline.manifest in 8.45s
"""
        cg = cl.parse_corpus_gate(standard)
        self.assertEqual(cg["total"], 38118)
        self.assertEqual(cg["translated"], 38117)
        self.assertEqual(cg["refused"], 1)
        self.assertEqual(cg["panics"], 0)
        self.assertEqual(cg["faulted"], 0)
        self.assertEqual(cg["invalid"], 0)
        self.assertIs(cg["gate_passed"], False)
        self.assertEqual(cg["decompile_p50_ms"], 0.42)
        self.assertEqual(cg["decompile_p95_ms"], 1.95)
        self.assertEqual(cg["decompile_p99_ms"], 4.50)
        self.assertEqual(cg["decompile_max_ms"], 35.00)
        self.assertEqual(cg["wall_s"], 8.45)

        standard_invalid = """wave32: 100 shaders, 100 translated, 0 failed (0 panics), 2 invalid (in-process); 1.00s
wave64: 100 shaders, 99 translated, 1 failed (1 panics), 1 invalid (in-process); 1.25s
corpus gate FAIL against baseline.manifest in 2.30s
"""
        cg_inv = cl.parse_corpus_gate(standard_invalid)
        self.assertEqual(cg_inv["panics"], 1)
        self.assertEqual(cg_inv["invalid"], 3)
        self.assertEqual(cg_inv["faulted"], 4)
        self.assertIs(cg_inv["gate_passed"], False)

        parity_human = """parity check PASS (schema=vesuvite-corpus-parity/v1, geometry=g0, corpus=c.bin 100B sha256=deadbeef)
overall: expected=38118 executed=38118 compared=38118 refused=0 (known=0) faulted=0 skipped=0 (known_excl=0) violations=0
corpus-gate: wave32
  latency (n=19059): p50=0.35ms p90=0.90ms p95=1.60ms p99=3.80ms max=28.00ms mean=0.50ms
"""
        cg2 = cl.parse_corpus_gate(parity_human)
        self.assertEqual(cg2["total"], 38118)
        self.assertEqual(cg2["translated"], 38118)
        self.assertEqual(cg2["refused"], 0)
        self.assertEqual(cg2["panics"], 0)
        self.assertEqual(cg2["faulted"], 0)
        self.assertIs(cg2["gate_passed"], True)
        self.assertEqual(cg2["decompile_p95_ms"], 1.60)
        self.assertIsNone(cg2["wall_s"])

        census = """helper-census created-shaders.bin: 19059 unique shaders
w32: translated 19059, refused 0, faulted 0, panics 0, elapsed 4100 ms
w64: translated 19059, refused 0, faulted 1, panics 0, elapsed 3900 ms
total: translated 38118, refused 0, faulted 1, panics 0, elapsed 8000 ms
"""
        cg3 = cl.parse_corpus_gate(census)
        self.assertEqual(cg3["total"], 38119)
        self.assertEqual(cg3["translated"], 38118)
        self.assertEqual(cg3["panics"], 0)
        self.assertEqual(cg3["faulted"], 1)
        self.assertEqual(cg3["wall_s"], 8.0)

        parity_json = json.dumps({
            "status": "PASS",
            "overall": {"expected": 38118, "compared": 38118, "refused": 0, "faulted": 0},
            "gates": [
                {
                    "gate": "g7",
                    "metrics": {
                        "translation_latency_ms": {
                            "w32": {"p50_ms": 0.4, "p95_ms": 1.8, "p99_ms": 4.1, "max_ms": 25.0},
                            "w64": {"p50_ms": 0.5, "p95_ms": 1.9, "p99_ms": 4.0, "max_ms": 27.5},
                        }
                    },
                }
            ],
        })
        cg4 = cl.parse_corpus_gate(parity_json)
        self.assertEqual(cg4["translated"], 38118)
        self.assertEqual(cg4["panics"], 0)
        self.assertEqual(cg4["faulted"], 0)
        self.assertIs(cg4["gate_passed"], True)
        self.assertEqual(cg4["decompile_p50_ms"], 0.5)
        self.assertEqual(cg4["decompile_p95_ms"], 1.9)
        self.assertEqual(cg4["decompile_p99_ms"], 4.1)
        self.assertEqual(cg4["decompile_max_ms"], 27.5)

        parity_json_fail = json.dumps({
            "status": "fail",
            "overall": {"expected": 100, "compared": 99, "refused": 0, "faulted": 1},
        })
        cg5 = cl.parse_corpus_gate(parity_json_fail)
        self.assertEqual(cg5["panics"], 1)
        self.assertEqual(cg5["faulted"], 1)
        self.assertIs(cg5["gate_passed"], False)

    def test_parse_corpus_gate_decompile_bench_v1(self):
        check_bench = json.dumps({
            "schema": "vesuvite-corpus-decompile-bench/v1",
            "mode": "check",
            "pass_profile": True,
            "waves": [32, 64],
            "overall": {
                "total": 38118,
                "expected": 38118,
                "translated": 38118,
                "compared": 38118,
                "refused": 0,
                "panics": 0,
                "faulted": 0,
                "invalid": 0,
                "gate_passed": True,
                "wall_s": 14.2,
            },
            "latency": {
                "count": 38118,
                "p50_ms": 4.1,
                "p90_ms": 22.8,
                "p95_ms": 48.3,
                "p99_ms": 91.2,
                "max_ms": 142.0,
                "mean_ms": 9.6,
            },
            "per_wave_latency": {
                "w32": {"count": 19059, "p50_ms": 5.5, "p90_ms": 25.0, "p95_ms": 50.0, "p99_ms": 95.0, "max_ms": 142.0, "mean_ms": 10.1},
                "w64": {"count": 19059, "p50_ms": 3.2, "p90_ms": 20.0, "p95_ms": 45.0, "p99_ms": 88.0, "max_ms": 130.0, "mean_ms": 9.1},
            },
            "top_10_slowest": [{"hash": "deadbeef", "wave": 32, "ms": 142.0}],
            "per_pass_cpu_ms": [{"pass": "ssa_dce", "cpu_ms": 1234.5}],
        })
        cg = cl.parse_corpus_gate(check_bench)
        self.assertEqual(cg["total"], 38118)
        self.assertEqual(cg["translated"], 38118)
        self.assertEqual(cg["refused"], 0)
        self.assertEqual(cg["panics"], 0)
        self.assertEqual(cg["faulted"], 0)
        self.assertEqual(cg["invalid"], 0)
        self.assertIs(cg["gate_passed"], True)
        self.assertEqual(cg["wall_s"], 14.2)
        self.assertEqual(cg["decompile_p50_ms"], 4.1)
        self.assertEqual(cg["decompile_p95_ms"], 48.3)
        self.assertEqual(cg["decompile_p99_ms"], 91.2)
        self.assertEqual(cg["decompile_max_ms"], 142.0)

        parity_bench = json.dumps({
            "schema": "vesuvite-corpus-decompile-bench/v1",
            "mode": "parity",
            "pass_profile": False,
            "waves": [32, 64],
            "overall": {
                "expected": 38128,
                "compared": 38118,
                "refused": 10,
                "faulted": 0,
                "invalid": 0,
                "gate_passed": True,
                "wall_s": 21.75,
            },
            "latency": {
                "count": 38118,
                "p50_ms": 3.8,
                "p90_ms": 19.4,
                "p95_ms": 42.0,
                "p99_ms": 84.5,
                "max_ms": 198.2,
                "mean_ms": 8.4,
            },
            "per_wave_latency": {},
            "top_10_slowest": [{"hash": "cafebabe", "wave": 64, "ms": 198.2}],
            "per_pass_cpu_ms": [],
        })
        cg_p = cl.parse_corpus_gate(parity_bench)
        self.assertEqual(cg_p["total"], 38128)
        self.assertEqual(cg_p["translated"], 38118)
        self.assertEqual(cg_p["refused"], 10)
        self.assertEqual(cg_p["panics"], 0)
        self.assertEqual(cg_p["faulted"], 0)
        self.assertEqual(cg_p["invalid"], 0)
        self.assertIs(cg_p["gate_passed"], True)
        self.assertEqual(cg_p["wall_s"], 21.75)
        self.assertEqual(cg_p["decompile_p50_ms"], 3.8)
        self.assertEqual(cg_p["decompile_p95_ms"], 42.0)
        self.assertEqual(cg_p["decompile_p99_ms"], 84.5)
        self.assertEqual(cg_p["decompile_max_ms"], 198.2)

    def test_parse_corpus_gate_null_latency_and_per_wave_fallback(self):
        zero_translated = json.dumps({
            "schema": "vesuvite-corpus-decompile-bench/v1",
            "mode": "check",
            "overall": {
                "total": 12,
                "translated": 0,
                "refused": 12,
                "panics": 0,
                "wall_s": 0.42,
            },
            "latency": None,
            "per_wave_latency": {},
        })
        cg = cl.parse_corpus_gate(zero_translated)
        self.assertEqual(cg["total"], 12)
        self.assertEqual(cg["translated"], 0)
        self.assertEqual(cg["refused"], 12)
        self.assertEqual(cg["panics"], 0)
        self.assertEqual(cg["wall_s"], 0.42)
        self.assertIsNone(cg["decompile_p50_ms"])
        self.assertIsNone(cg["decompile_p95_ms"])
        self.assertIsNone(cg["decompile_p99_ms"])
        self.assertIsNone(cg["decompile_max_ms"])

        per_wave_fallback = json.dumps({
            "schema": "vesuvite-corpus-decompile-bench/v1",
            "overall": {"total": 100, "translated": 100, "refused": 0, "panics": 0, "wall_s": 1.25},
            "latency": None,
            "per_wave_latency": {
                "w32": {"p50_ms": 1.0, "p95_ms": 5.0, "p99_ms": 9.0, "max_ms": 12.0},
                "w64": {"p50_ms": 1.5, "p95_ms": 4.0, "p99_ms": 11.0, "max_ms": 10.0},
            },
        })
        cg_fb = cl.parse_corpus_gate(per_wave_fallback)
        self.assertEqual(cg_fb["decompile_p50_ms"], 1.5)
        self.assertEqual(cg_fb["decompile_p95_ms"], 5.0)
        self.assertEqual(cg_fb["decompile_p99_ms"], 11.0)
        self.assertEqual(cg_fb["decompile_max_ms"], 12.0)

    def test_parse_corpus_gate_flat_json_format(self):
        flat = json.dumps({
            "total": 19064,
            "translated": 19059,
            "refused": 5,
            "panics": 0,
            "wall_s": 9.8,
            "p50_ms": 2.1,
            "p95_ms": 18.4,
            "p99_ms": 55.2,
            "max_ms": 120.5,
        })
        cg = cl.parse_corpus_gate(flat)
        self.assertEqual(cg["total"], 19064)
        self.assertEqual(cg["translated"], 19059)
        self.assertEqual(cg["refused"], 5)
        self.assertEqual(cg["panics"], 0)
        self.assertEqual(cg["wall_s"], 9.8)
        self.assertEqual(cg["decompile_p50_ms"], 2.1)
        self.assertEqual(cg["decompile_p95_ms"], 18.4)
        self.assertEqual(cg["decompile_p99_ms"], 55.2)
        self.assertEqual(cg["decompile_max_ms"], 120.5)

        flat_prefixed = json.dumps({
            "expected": 100,
            "compared": 98,
            "refused": 2,
            "faulted": 0,
            "elapsed_s": 1.5,
            "decompile_p50_ms": 0.5,
            "decompile_p95_ms": 2.5,
            "decompile_p99_ms": 4.5,
            "decompile_max_ms": 9.0,
        })
        cg2 = cl.parse_corpus_gate(flat_prefixed)
        self.assertEqual(cg2["total"], 100)
        self.assertEqual(cg2["translated"], 98)
        self.assertEqual(cg2["refused"], 2)
        self.assertEqual(cg2["panics"], 0)
        self.assertEqual(cg2["wall_s"], 1.5)
        self.assertEqual(cg2["decompile_p50_ms"], 0.5)
        self.assertEqual(cg2["decompile_p95_ms"], 2.5)
        self.assertEqual(cg2["decompile_p99_ms"], 4.5)
        self.assertEqual(cg2["decompile_max_ms"], 9.0)

    def test_parse_corpus_gate_json_fail_closed(self):
        bad_payloads = [
            "{}",
            "{not-valid-json",
            json.dumps({"overall": {"total": 10, "translated": 10, "refused": 0, "panics": 0, "wall_s": -0.1}}),
            json.dumps({"total": 10, "wall_s": -1.0}),
            json.dumps({"overall": {"total": 10, "translated": 10, "wall_s": 1.0}, "latency": {"p95_ms": -2.0}}),
            json.dumps({"total": 10, "p95_ms": -0.5}),
            json.dumps({"overall": {"total": 10, "translated": 10, "panics": True, "wall_s": 1.0}}),
            json.dumps({"overall": {"total": 10, "translated": 10, "wall_s": 1.0}, "latency": {"p99_ms": "42.0"}}),
            json.dumps({"overall": {"total": 10, "translated": 10, "wall_s": 1.0}, "latency": {"p50_ms": False}}),
            '{"overall": {"total": 10, "wall_s": 1.0}, "latency": {"p95_ms": NaN}}',
            '{"overall": {"total": 10, "wall_s": Infinity}}',
            json.dumps({"overall": {"total": 10, "wall_s": 1.0}, "latency": [1.0, 2.0]}),
            json.dumps({"overall": "not-a-dict"}),
            json.dumps({"overall": {"total": 10, "wall_s": 1.0}, "per_wave_latency": "not-a-dict"}),
            json.dumps({"overall": {"total": 10, "wall_s": 1.0}, "gates": "not-a-list"}),
            json.dumps({
                "overall": {"expected": 10, "compared": 10, "refused": 0, "faulted": 0},
                "gates": [{"metrics": {"translation_latency_ms": {"w32": {"p50_ms": 1.0, "p95_ms": -1.0}}}}],
            }),
            json.dumps({"overall": {"total": 10, "translated": 10, "panics": -1, "wall_s": 1.0}}),
            json.dumps({"overall": {"total": 10, "translated": 10, "faulted": -1, "wall_s": 1.0}}),
            json.dumps({"overall": {"total": 10, "translated": 10, "faulted": True, "wall_s": 1.0}}),
            json.dumps({"overall": {"total": 10, "translated": 10, "invalid": -1, "wall_s": 1.0}}),
            json.dumps({"overall": {"total": 10, "translated": 10, "invalid": False, "wall_s": 1.0}}),
            json.dumps({"overall": {"total": 10, "translated": 10, "gate_passed": "yes", "wall_s": 1.0}}),
            json.dumps({"overall": {"total": 10, "translated": 10, "gate_passed": 1, "wall_s": 1.0}}),
            json.dumps({"total": 10, "translated": 10, "gate_passed": "true", "wall_s": 1.0}),
        ]
        for payload in bad_payloads:
            with self.assertRaises(ValueError, msg=f"expected ValueError for payload={payload!r}"):
                cl.parse_corpus_gate(payload)

    def test_parse_playtest_replay_both_schemas(self):
        diff_sweep = {
            "schema_version": 1,
            "report_kind": "diff",
            "captures": [{"tag": "c0", "path": "/logs/vesuvite-999.veprof", "byte_len": 100, "sha256": "abc", "samples": 10, "blobs": 10}],
            "admission_summary": {
                "total_samples": 10,
                "admitted_by_stage_combo": {"compute": 4, "vertex_pixel": 2, "mesh_only": 1},
                "excluded_by_reason": {"unsupported": 3},
            },
            "translation_hard_failures": ["bad shader"],
            "executed_cases": 7,
            "exact_match_cases": 6,
            "within_tolerance_cases": 1,
            "divergent_cases": 0,
            "failed_cases": 0,
            "pinned_inputs": True,
            "only_filters": [],
            "cert_verdict_failures": [],
            "cases": [],
        }
        pr = cl.parse_playtest_replay(diff_sweep)
        self.assertEqual(pr["veprof_name"], "vesuvite-999.veprof")
        self.assertEqual(pr["total_pipelines"], 10)
        self.assertEqual(pr["admitted"], 7)
        self.assertEqual(pr["exact"], 6)
        self.assertIsNone(pr["order_only"])
        self.assertEqual(pr["tolerated"], 1)
        self.assertEqual(pr["divergent"], 0)
        self.assertIsNone(pr["unstable"])
        self.assertEqual(pr["failed"], 1)
        self.assertEqual(pr["unadmitted"], 3)
        self.assertEqual(pr["by_kind"]["cs"], 4)
        self.assertEqual(pr["by_kind"]["vs_ps"], 2)
        self.assertEqual(pr["by_kind"]["ms_depth"], 1)
        self.assertIsNone(pr["by_kind"]["ms_ps"])

        direct = {
            "veprof_name": "vesuvite-full.veprof",
            "summary": {
                "total_pipelines": 0,
                "admitted": 0,
                "exact": 0,
                "order_only": 0,
                "tolerated": 0,
                "divergent": 0,
                "unstable": 0,
                "failed": 0,
                "unadmitted": 0,
            },
            "by_kind": {"cs": {"admitted": 12}, "replacements": 3},
        }
        pr2 = cl.parse_playtest_replay(direct)
        self.assertEqual(pr2["total_pipelines"], 0)
        self.assertEqual(pr2["order_only"], 0)
        self.assertEqual(pr2["by_kind"]["cs"], 12)
        self.assertEqual(pr2["by_kind"]["replacements"], 3)

    def test_parsers_fail_closed_on_unrecognized_input(self):
        with self.assertRaises(ValueError):
            cl.parse_veprof_summary("nothing relevant here")
        with self.assertRaises(ValueError):
            cl.parse_nv_bench("no bench lines")
        with self.assertRaises(ValueError):
            cl.parse_corpus_gate("unrelated output")
        with self.assertRaises(ValueError):
            cl.parse_playtest_replay({"foo": "bar"})
        with self.assertRaises(ValueError):
            cl.parse_vvl_syncval({"foo": "bar"})
        with self.assertRaises(ValueError):
            cl.parse_gpu_exec_stats({"foo": "bar"})


class TestRegressionRules(unittest.TestCase):
    def test_identical_entries_have_zero_regressions(self):
        base = _base_entry(cert_id="b1")
        head = _base_entry(cert_id="h1")
        res = cl.evaluate_diff(base, head)
        self.assertEqual(res.regressions, [])

    def test_correctness_and_coverage_regressions(self):
        base = _base_entry(cert_id="b1")
        head = _base_entry(cert_id="h1")
        head["isa_matrix"]["strict_passed"] = 7
        head["isa_matrix"]["nvobs_passed"] = 1
        head["corpus_gate"]["refused"] = 1
        head["corpus_gate"]["panics"] = 1
        head["suites"]["vk_smoke"]["failed"] = 1
        head["suites"]["veprof_replay_diff"]["admitted"] = 6
        head["suites"]["veprof_replay_diff"]["exact"] = 5
        head["suites"]["veprof_replay_diff"]["divergent"] = 1
        head["suites"]["veprof_replay_diff"]["failed"] = 1
        head["playtest_replay"]["admitted"] = 1899
        head["playtest_replay"]["exact"] = 1849
        head["playtest_replay"]["divergent"] = 1
        head["playtest_replay"]["unstable"] = 2
        head["playtest_replay"]["failed"] = 1

        reg_metrics = {r.metric for r in cl.evaluate_diff(base, head).regressions}
        expected = {
            "isa_matrix.strict_passed",
            "isa_matrix.nvobs_passed",
            "corpus_gate.refused",
            "corpus_gate.panics",
            "suites.vk_smoke.failed",
            "suites.veprof_replay_diff.admitted",
            "suites.veprof_replay_diff.exact",
            "suites.veprof_replay_diff.divergent",
            "suites.veprof_replay_diff.failed",
            "playtest_replay.admitted",
            "playtest_replay.passed_equiv",
            "playtest_replay.divergent",
            "playtest_replay.unstable",
            "playtest_replay.failed",
        }
        self.assertEqual(reg_metrics, expected)

    def test_ada_occupancy_and_spill_thresholds(self):
        base = _base_entry(cert_id="b1")
        # Boundary: exact +5% spill (100 -> 105) and same occupancy tier (80 -> 78) must be OK.
        ok_head = _base_entry(cert_id="h-ok")
        ok_head["nv_compile_bench"]["total_smem_spill_bytes"] = 105
        ok_head["nv_compile_bench"]["shaders"]["17af15c4015cb4b6"]["regs"] = 78
        ok_head["nv_compile_bench"]["shaders"]["17af15c4015cb4b6"]["occupancy_pct"] = None
        ok_head["nv_compile_bench"]["shaders"]["8bbcbda6008eaa37"]["smem_spill_bytes"] = 105
        self.assertEqual(cl.evaluate_diff(base, ok_head).regressions, [])

        # Regression: 80 -> 81 drops occupancy 75% -> 66.7%; 0 -> 4 spill; 100 -> 106 (+6%) spill.
        bad_head = _base_entry(cert_id="h-bad")
        bad_head["nv_compile_bench"]["total_smem_spill_bytes"] = 110
        bad_head["nv_compile_bench"]["shaders"]["17af15c4015cb4b6"]["regs"] = 81
        bad_head["nv_compile_bench"]["shaders"]["17af15c4015cb4b6"]["occupancy_pct"] = None
        bad_head["nv_compile_bench"]["shaders"]["17af15c4015cb4b6"]["smem_spill_bytes"] = 4
        bad_head["nv_compile_bench"]["shaders"]["8bbcbda6008eaa37"]["smem_spill_bytes"] = 106
        reg_metrics = {r.metric for r in cl.evaluate_diff(base, bad_head).regressions}
        self.assertEqual(
            reg_metrics,
            {
                "nv_compile_bench.total_smem_spill_bytes",
                "nv_bench.17af15c4015cb4b6.occupancy_pct",
                "nv_bench.17af15c4015cb4b6.smem_spill_bytes",
                "nv_bench.8bbcbda6008eaa37.smem_spill_bytes",
            },
        )

    def test_latency_and_live_playtest_thresholds(self):
        base = _base_entry(cert_id="b1")
        # Exact boundary values must NOT regress (+5% latency/frame_ms, -3% FPS).
        boundary = _base_entry(cert_id="h-edge")
        boundary["corpus_gate"]["decompile_p95_ms"] = 2.10
        boundary["corpus_gate"]["decompile_p99_ms"] = 5.25
        boundary["nv_compile_bench"]["total_nvvm_s"] = 10.50
        boundary["live_veprof"]["steady_fps"] = 97.0
        boundary["live_veprof"]["frame_p50_ms"] = 10.50
        boundary["live_veprof"]["frame_p95_ms"] = 21.00
        self.assertEqual(cl.evaluate_diff(base, boundary).regressions, [])

        # Just past boundary MUST regress, plus lto_swapped > 0 and pbin_misses > 0.
        past = _base_entry(cert_id="h-past")
        past["corpus_gate"]["decompile_p95_ms"] = 2.11
        past["corpus_gate"]["decompile_p99_ms"] = 5.26
        past["nv_compile_bench"]["total_nvvm_s"] = 10.51
        past["live_veprof"]["steady_fps"] = 96.99
        past["live_veprof"]["frame_p50_ms"] = 10.51
        past["live_veprof"]["frame_p95_ms"] = 21.01
        past["live_veprof"]["lto_swapped"] = 1
        past["live_veprof"]["pbin_misses"] = 2
        reg_metrics = {r.metric for r in cl.evaluate_diff(base, past).regressions}
        self.assertEqual(
            reg_metrics,
            {
                "corpus_gate.decompile_p95_ms",
                "corpus_gate.decompile_p99_ms",
                "nv_compile_bench.total_nvvm_s",
                "live_veprof.steady_fps",
                "live_veprof.frame_p50_ms",
                "live_veprof.frame_p95_ms",
                "live_veprof.lto_swapped",
                "live_veprof.pbin_misses",
            },
        )

    def test_absolute_zero_rules_fire_even_when_base_is_null(self):
        base = cl.canonicalize_entry({"cert_id": "b-null", "verdict": "certified"})
        head = cl.canonicalize_entry({
            "cert_id": "h-bad",
            "verdict": "failed",
            "corpus_gate": {"panics": 1},
            "suites": {"vk_smoke": {"passed": 89, "failed": 1}},
            "live_veprof": {"lto_swapped": 2, "pbin_misses": 1},
        })
        reg_metrics = {r.metric for r in cl.evaluate_diff(base, head).regressions}
        self.assertEqual(
            reg_metrics,
            {
                "corpus_gate.panics",
                "suites.vk_smoke.failed",
                "live_veprof.lto_swapped",
                "live_veprof.pbin_misses",
            },
        )

    def test_corpus_gate_faulted_invalid_gate_passed_evaluation_and_summary(self):
        legacy_base = cl.canonicalize_entry({
            "cert_id": "b-legacy-cg",
            "verdict": "certified",
            "corpus_gate": {"translated": 100, "total": 100, "refused": 0, "panics": 0},
        })
        clean_head = cl.canonicalize_entry({
            "cert_id": "h-clean-cg",
            "verdict": "certified",
            "corpus_gate": {
                "translated": 100,
                "total": 100,
                "refused": 0,
                "panics": 0,
                "faulted": 0,
                "invalid": 0,
                "gate_passed": True,
            },
        })
        self.assertEqual(cl.evaluate_absolute_failures(clean_head), [])
        self.assertEqual(cl.evaluate_diff(legacy_base, clean_head).regressions, [])

        bad_head = cl.canonicalize_entry({
            "cert_id": "h-bad-cg",
            "verdict": "failed",
            "corpus_gate": {
                "translated": 99,
                "total": 100,
                "refused": 0,
                "panics": 0,
                "faulted": 2,
                "invalid": 1,
                "gate_passed": False,
            },
        })
        abs_metrics = {r.metric for r in cl.evaluate_absolute_failures(bad_head)}
        self.assertEqual(abs_metrics, {"corpus_gate.faulted", "corpus_gate.invalid", "corpus_gate.gate_passed"})
        diff_metrics = {r.metric for r in cl.evaluate_diff(legacy_base, bad_head).regressions}
        self.assertEqual(diff_metrics, {"corpus_gate.faulted", "corpus_gate.invalid", "corpus_gate.gate_passed"})

        # Recovery from gate_passed=False -> True reports IMPROVED, and missing head gate_passed reports N/A.
        recovery = cl.evaluate_diff(bad_head, clean_head)
        gp_row = next(r for r in recovery.rows if r.metric == "corpus_gate.gate_passed")
        self.assertEqual(gp_row.status, cl.STATUS_IMPROVED)
        na_diff = cl.evaluate_diff(clean_head, legacy_base)
        gp_na = next(r for r in na_diff.rows if r.metric == "corpus_gate.gate_passed")
        self.assertEqual(gp_na.status, cl.STATUS_NA)

        # Summary formatting surfaces f=..., inv=..., and FAIL.
        summary = cl.format_summary_markdown([clean_head, bad_head])
        self.assertIn("99/100 (f=2,inv=1,FAIL)", summary)
        self.assertNotIn("100/100 (", summary)


class TestLoadAwareDurationRegression(unittest.TestCase):
    def test_load_factor_and_effective_duration_helpers(self):
        for bad in (
            None,
            {},
            {"load_avg_1m": None, "cpu_count": 24},
            {"load_avg_1m": 4.0, "cpu_count": None},
            {"load_avg_1m": 4.0, "cpu_count": 0},
            {"load_avg_1m": -1.0, "cpu_count": 24},
        ):
            self.assertFalse(cl.has_valid_host_load(bad), f"bad={bad!r}")
            with self.assertRaises(ValueError, msg=f"bad={bad!r}"):
                cl.load_factor(bad, 10.0)
            with self.assertRaises(ValueError, msg=f"bad={bad!r}"):
                cl.effective_duration_s(10.0, bad)
        self.assertEqual(cl.load_factor({"load_avg_1m": 12.0, "cpu_count": 24}, 180.0), 1.0)
        self.assertEqual(cl.load_factor({"load_avg_1m": 24.0, "cpu_count": 24}, 180.0), 1.0)
        self.assertEqual(cl.load_factor(SAMPLED_HIGH_LOAD, 180.0), 2.0)
        self.assertEqual(cl.effective_duration_s(180.0, SAMPLED_HIGH_LOAD), 90.0)
        self.assertEqual(cl.effective_duration_s(1000.0, SAMPLED_HIGH_LOAD), 500.0)
        self.assertEqual(cl.effective_duration_s(1000.001, SAMPLED_HIGH_LOAD), 1000.001)
        self.assertEqual(cl.load_factor({"load_avg_1m": 48.0, "cpu_count": 24}, 180.0), 1.0)
        self.assertEqual(cl.effective_duration_s(180.0, {"load_avg_1m": 48.0, "cpu_count": 24}), 180.0)

    def test_idle_load_over_110_pct_regresses_and_reports_details(self):
        base = _base_entry(cert_id="b-idle", host_load={"load_avg_1m": 2.0, "cpu_count": 24})
        head = _base_entry(cert_id="h-slow", host_load={"load_avg_1m": 3.0, "cpu_count": 24})
        head["suites"]["vk_smoke"]["duration_s"] = 55.5
        head["suites"]["veprof_live_replay_acceptance"]["duration_s"] = 22.5
        head["isa_matrix"]["strict_duration_s"] = 13.5
        head["corpus_gate"]["wall_s"] = 9.0
        head["playtest_replay"]["duration_s"] = 335.0

        res = cl.evaluate_diff(base, head)
        reg_map = {r.metric: r for r in res.regressions}
        self.assertEqual(
            set(reg_map.keys()),
            {
                "suites.vk_smoke.duration_s",
                "suites.veprof_live_replay_acceptance.duration_s",
                "isa_matrix.strict_duration_s",
                "corpus_gate.wall_s",
                "playtest_replay.duration_s",
            },
        )
        for row in reg_map.values():
            self.assertEqual(row.status, cl.STATUS_REGRESSED_DURATION)

        md = cl.format_diff_markdown(base, head, res)
        self.assertIn("REGRESSED (>110%)", md)
        self.assertIn("50.00s", md)
        self.assertIn("55.50s", md)
        self.assertIn("eff 111.0%", md)
        self.assertIn("lf 1.00->1.00", md)

    def test_at_or_below_110_pct_passes(self):
        base = _base_entry(cert_id="b-ok", host_load={"load_avg_1m": 2.0, "cpu_count": 24})
        head = _base_entry(cert_id="h-edge", host_load={"load_avg_1m": 2.0, "cpu_count": 24})
        head["suites"]["vk_smoke"]["duration_s"] = 55.0
        head["suites"]["shader_math_oracle"]["duration_s"] = 110.0
        head["suites"]["veprof_replay_diff"]["duration_s"] = 110.0
        head["corpus_gate"]["wall_s"] = 8.8
        self.assertEqual(cl.evaluate_diff(base, head).regressions, [])

    def test_heavy_host_load_normalizes_transient_spike_but_catches_real_slowdown(self):
        def entry(cert_id: str, math_s: float, replay_s: float, load: dict) -> dict:
            durations = {"shader_math_oracle@release": math_s, "veprof_replay_diff@release": replay_s}
            return cl.canonicalize_entry({
                "cert_id": cert_id,
                "verdict": "certified",
                "timings": {key: {"duration_s": dur, **load} for key, dur in durations.items()},
            })

        base = entry("b-idle", 100.0, 100.0, {"load_avg_1m": 4.0, "cpu_count": 24})
        # Heavy load sampled before an observed run: load_avg_1m=48 on 24 CPUs => load_factor=2.0.
        head_transient = entry("h-load", 190.0, 220.0, SAMPLED_HIGH_LOAD)
        res_ok = cl.evaluate_diff(base, head_transient)
        self.assertEqual(res_ok.regressions, [])
        md_ok = cl.format_diff_markdown(base, head_transient, res_ok)
        self.assertIn("lf 1.00->2.00", md_ok)
        self.assertIn("eff 95.0%", md_ok)
        self.assertIn("eff 110.0%", md_ok)

        # Genuine slowdown even after 2.0x load normalization: 100s -> 230s => eff 115s (115% > 110%).
        head_real = entry("h-real-slow", 230.0, 100.0, SAMPLED_HIGH_LOAD)
        res_bad = cl.evaluate_diff(base, head_real)
        self.assertEqual([r.metric for r in res_bad.regressions], ["timings.shader_math_oracle@release"])
        self.assertEqual(res_bad.regressions[0].status, cl.STATUS_REGRESSED_DURATION)
        md_bad = cl.format_diff_markdown(base, head_real, res_bad)
        self.assertIn("230.00s", md_bad)
        self.assertIn("eff 115.0%", md_bad)
        self.assertIn("REGRESSED (>110%)", md_bad)

    def test_zero_min_duration_or_delta_exemption_enforces_strict_110_pct(self):
        base = _base_entry(cert_id="b-small", host_load={"load_avg_1m": 1.0, "cpu_count": 24})
        base["isa_matrix"]["nvobs_duration_s"] = 2.0

        # Exact <=110% boundary passes even for sub-2s suites (0.84s -> 0.92s = 109.5%, 2.00s -> 2.20s = 110.0%).
        ok_head = _base_entry(cert_id="h-small-ok", host_load={"load_avg_1m": 1.0, "cpu_count": 24})
        ok_head["suites"]["veprof_replay_unit"]["duration_s"] = 0.92
        ok_head["isa_matrix"]["nvobs_duration_s"] = 2.20
        self.assertEqual(cl.evaluate_diff(base, ok_head).regressions, [])

        # Any >110% slowdown triggers REGRESSED (>110%) with zero 2.0s / 0.5s exemption.
        bad_head = _base_entry(cert_id="h-small-bad", host_load={"load_avg_1m": 1.0, "cpu_count": 24})
        bad_head["suites"]["veprof_replay_unit"]["duration_s"] = 0.93
        bad_head["isa_matrix"]["nvobs_duration_s"] = 2.21
        regs = cl.evaluate_diff(base, bad_head).regressions
        self.assertEqual(
            {r.metric for r in regs},
            {"suites.veprof_replay_unit.duration_s", "isa_matrix.nvobs_duration_s"},
        )
        for r in regs:
            self.assertEqual(r.status, cl.STATUS_REGRESSED_DURATION)

    def test_legacy_null_host_load_never_fabricates_load_factor_one(self):
        legacy_base = _base_entry(cert_id="b-legacy", host_load=None)
        head = _base_entry(cert_id="h-new", host_load={"load_avg_1m": 2.0, "cpu_count": 24})
        head["suites"]["vk_smoke"]["duration_s"] = 200.0
        res = cl.evaluate_diff(legacy_base, head)
        self.assertEqual(res.regressions, [])
        vk_row = next(r for r in res.rows if r.metric == "suites.vk_smoke.duration_s")
        self.assertEqual(vk_row.status, cl.STATUS_INFO_LEGACY_LOAD)
        self.assertIn("legacy null host_load", vk_row.delta)
        md = cl.format_diff_markdown(legacy_base, head, res)
        self.assertIn("unrecorded (legacy null host_load; informational only)", md)
        self.assertNotIn("lf 1.00->", md)

        # Missing head host_load against a load-recorded base fails closed.
        null_head = _base_entry(cert_id="h-null", host_load=None)
        res_fail = cl.evaluate_diff(head, null_head)
        self.assertIn("suites.vk_smoke.duration_s", {r.metric for r in res_fail.regressions})

    def test_timings_map_canonicalization_and_predecessor_gate(self):
        # Invalid timing keys or null fields fail closed.
        for bad_timings in (
            {"vk_smoke": {"duration_s": 10.0, "load_avg_1m": 2.0, "cpu_count": 24}},
            {"vk_smoke@": {"duration_s": 10.0, "load_avg_1m": 2.0, "cpu_count": 24}},
            {"@opt2": {"duration_s": 10.0, "load_avg_1m": 2.0, "cpu_count": 24}},
            {"a@b@c": {"duration_s": 10.0, "load_avg_1m": 2.0, "cpu_count": 24}},
            {"vk smoke@opt2": {"duration_s": 10.0, "load_avg_1m": 2.0, "cpu_count": 24}},
            {"vk_smoke@opt2": {"duration_s": None, "load_avg_1m": 2.0, "cpu_count": 24}},
            {"vk_smoke@opt2": {"duration_s": 10.0, "load_avg_1m": None, "cpu_count": 24}},
            {"vk_smoke@opt2": {"duration_s": 10.0, "load_avg_1m": 2.0, "cpu_count": None}},
            {"vk_smoke@opt2": {"duration_s": -1.0, "load_avg_1m": 2.0, "cpu_count": 24}},
        ):
            with self.assertRaises(ValueError, msg=f"bad_timings={bad_timings!r}"):
                cl.canonicalize_entry({"cert_id": "bad", "verdict": "certified", "timings": bad_timings})

        # Legacy null-load entry is NEVER a comparable predecessor.
        legacy = cl.canonicalize_entry({
            "cert_id": "legacy-1",
            "verdict": "certified",
            "host_load": None,
            "suites": {"vk_smoke": {"passed": 90, "failed": 0, "duration_s": 40.0}},
        })
        run1 = cl.canonicalize_entry({
            "cert_id": "run-1",
            "verdict": "certified",
            "host_load": {"load_avg_1m": 4.0, "cpu_count": 24},
            "timings": {
                "vk_smoke@opt2": {"duration_s": 50.0, "load_avg_1m": 4.0, "cpu_count": 24},
                "veprof_replay_unit@opt2": {"duration_s": 0.80, "load_avg_1m": 4.0, "cpu_count": 24},
            },
        })
        # Intermediate run with a DIFFERENT profile must be skipped when scanning for vk_smoke@opt2.
        run2_other_profile = cl.canonicalize_entry({
            "cert_id": "run-2-debug",
            "verdict": "historical",
            "host_load": {"load_avg_1m": 4.0, "cpu_count": 24},
            "timings": {
                "vk_smoke@debug": {"duration_s": 200.0, "load_avg_1m": 4.0, "cpu_count": 24},
            },
        })
        run3 = cl.canonicalize_entry({
            "cert_id": "run-3",
            "verdict": "certified",
            "host_load": {"load_avg_1m": 4.0, "cpu_count": 24},
            "timings": {
                "vk_smoke@opt2": {"duration_s": 55.5, "load_avg_1m": 4.0, "cpu_count": 24},
                "veprof_replay_unit@opt2": {"duration_s": 0.89, "load_avg_1m": 4.0, "cpu_count": 24},
                "gpu_exec_stats@rtx4090": {"duration_s": 12.0, "load_avg_1m": 4.0, "cpu_count": 24},
            },
        })
        entries = [legacy, run1, run2_other_profile, run3]

        # run1 has no comparable predecessor (legacy is skipped) -> fails closed without bootstrap.
        gate1_fail = cl.evaluate_timings_gate(entries, 1)
        self.assertEqual(
            {r.profile_key for r in gate1_fail.regressions},
            {"vk_smoke@opt2", "veprof_replay_unit@opt2"},
        )
        self.assertTrue(all(r.status == cl.STATUS_REGRESSED_NO_PREDECESSOR for r in gate1_fail.regressions))
        vk1 = next(r for r in gate1_fail.rows if r.profile_key == "vk_smoke@opt2")
        self.assertEqual(vk1.legacy_null_load_count, 1)
        self.assertIn("legacy null-load", vk1.delta)

        # Partial bootstrap only excuses the listed profile; unlisted profile still fails closed.
        gate1_partial = cl.evaluate_timings_gate(entries, 1, bootstrap_profiles=["vk_smoke@opt2"])
        self.assertEqual([r.profile_key for r in gate1_partial.regressions], ["veprof_replay_unit@opt2"])

        # Exact bootstrap for both profiles succeeds cleanly.
        gate1_ok = cl.evaluate_timings_gate(entries, 1, bootstrap_profiles=["vk_smoke@opt2", "veprof_replay_unit@opt2"])
        self.assertEqual(gate1_ok.regressions, [])
        self.assertTrue(all(r.status == cl.STATUS_BOOTSTRAP for r in gate1_ok.rows))

        # run3 skips @debug, matches run1 @opt2 (catching sub-2s 0.80->0.89 >110%), and flags new gpu_exec_stats@rtx4090.
        gate3 = cl.evaluate_timings_gate(entries, 3, bootstrap_profiles=["vk_smoke@opt2"])
        reg_by_key = {r.profile_key: r for r in gate3.regressions}
        self.assertEqual(
            set(reg_by_key.keys()),
            {"vk_smoke@opt2", "veprof_replay_unit@opt2", "gpu_exec_stats@rtx4090"},
        )
        # Even though vk_smoke@opt2 was passed in bootstrap_profiles, existing predecessor run-1 STILL enforces <=110%!
        self.assertEqual(reg_by_key["vk_smoke@opt2"].prev_cert_id, "run-1")
        self.assertEqual(reg_by_key["vk_smoke@opt2"].status, cl.STATUS_REGRESSED_DURATION)
        self.assertEqual(reg_by_key["veprof_replay_unit@opt2"].prev_cert_id, "run-1")
        self.assertEqual(reg_by_key["veprof_replay_unit@opt2"].status, cl.STATUS_REGRESSED_DURATION)
        self.assertEqual(reg_by_key["gpu_exec_stats@rtx4090"].status, cl.STATUS_REGRESSED_NO_PREDECESSOR)

        # Profile mismatch between base and head in evaluate_diff does NOT cross-compare @debug vs @opt2.
        base_opt2 = cl.canonicalize_entry({
            "cert_id": "b-opt2",
            "verdict": "certified",
            "host_load": {"load_avg_1m": 4.0, "cpu_count": 24},
            "suites": {"vk_smoke": {"passed": 90, "failed": 0, "duration_s": 50.0}},
            "timings": {"vk_smoke@opt2": {"duration_s": 50.0, "load_avg_1m": 4.0, "cpu_count": 24}},
        })
        head_debug = cl.canonicalize_entry({
            "cert_id": "h-debug",
            "verdict": "certified",
            "host_load": {"load_avg_1m": 4.0, "cpu_count": 24},
            "suites": {"vk_smoke": {"passed": 90, "failed": 0, "duration_s": 200.0}},
            "timings": {"vk_smoke@debug": {"duration_s": 200.0, "load_avg_1m": 4.0, "cpu_count": 24}},
        })
        diff_mismatch = cl.evaluate_diff(base_opt2, head_debug)
        self.assertEqual(diff_mismatch.regressions, [])
        flat_row = next(r for r in diff_mismatch.rows if r.metric == "suites.vk_smoke.duration_s")
        self.assertEqual(flat_row.status, cl.STATUS_INFO_PROFILE_MISMATCH)


class TestCliWorkflows(unittest.TestCase):
    def test_record_multi_source_replace_diff_base_certified_and_summary(self):
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            ledger = tdir / "cert-ledger.jsonl"

            cg_file = tdir / "cg.txt"
            cg_file.write_text(
                "wave32: 19059 shaders, 19059 translated, 0 failed (0 panics), 0 invalid (in-process); 4.00s\n"
                "  latency (n=19059): p50=0.40ms p90=1.00ms p95=2.00ms p99=5.00ms max=30.00ms mean=0.55ms\n"
                "wave64: 19059 shaders, 19059 translated, 0 failed (0 panics), 0 invalid (in-process); 4.00s\n"
                "corpus gate PASS against base.manifest in 8.00s\n",
                encoding="utf-8",
            )
            vp_file = tdir / "vp.txt"
            vp_file.write_text(
                "GPU:          NVIDIA GeForce RTX 4090   Driver: 620.85.2.0   Vulkan: 1.4.303\n"
                "--- Steady-Tail (last 25%) (200 frames, #1..#200) ---\n"
                "FPS:          30.00   1% low: 15.00   0.1% low: 10.00\n"
                "frame_ms:     p50=33.33  p95=45.00  p99=50.00  max=70.00\n"
                "prep_ms:      p50=6.00  p95=9.00  mean=6.20\n"
                "--- Memory (10 snapshots) ---\n"
                "VRAM:         peak 11,000 MiB  median 10,500.0 MiB  (budget 10,240 MiB)\n"
                "--- Subsystems (10 snapshots) ---\n"
                "LTO:          queued=0  swapped=0  failed=0  dropped_full=0  link_ms=0\n",
                encoding="utf-8",
            )
            nv_file = tdir / "nv.txt"
            nv_file.write_text(
                "BENCH path=/tmp/17af15c4015cb4b6.spv spv_bytes=4096 wall_ms=1000\n"
                "BENCH_EXEC name=main subgroup=32 [Register Count=64] [Local Memory Size=0]\n",
                encoding="utf-8",
            )
            pr_file = tdir / "pr.json"
            pr_file.write_text(
                json.dumps({
                    "veprof_name": "vesuvite-100.veprof",
                    "total_pipelines": 100,
                    "admitted": 95,
                    "exact": 95,
                    "order_only": 0,
                    "tolerated": 0,
                    "divergent": 0,
                    "unstable": 0,
                    "failed": 0,
                    "unadmitted": 5,
                    "duration_s": 120.0,
                    "by_kind": {"cs": 50, "vs_ps": 45},
                }),
                encoding="utf-8",
            )
            metrics_file = tdir / "metrics.json"
            metrics_file.write_text(
                json.dumps({
                    "isa_matrix": {
                        "strict_passed": 8,
                        "strict_total": 8,
                        "strict_duration_s": 15.0,
                        "nvobs_passed": 2,
                        "nvobs_total": 2,
                        "nvobs_duration_s": 5.0,
                    },
                    "live_veprof": {"pbin_misses": 0, "veprof_name": "vesuvite-100.veprof"},
                }),
                encoding="utf-8",
            )

            # 1. Record certified baseline c1 from all 5 inputs (bootstrapping first baselines).
            rc, out, err = _run_cli(
                "record",
                "--ledger", str(ledger),
                "--cert-id", "c1",
                "--commit", "11111111",
                "--verdict", "certified",
                "--load-avg", "4.0",
                "--cpu-count", "24",
                "--bootstrap-new-profile", "corpus_gate@default",
                "--bootstrap-new-profile", "isa_matrix_strict@default",
                "--bootstrap-new-profile", "isa_matrix_nvobs@default",
                "--bootstrap-new-profile", "playtest_replay@default",
                "--corpus-gate-file", str(cg_file),
                "--veprof-summary-file", str(vp_file),
                "--nv-bench-file", str(nv_file),
                "--playtest-replay-json", str(pr_file),
                "--metrics-json", str(metrics_file),
            )
            self.assertEqual(rc, 0, err)
            self.assertIn("Recorded `c1`", out)
            self.assertIn("BOOTSTRAP", out)
            entries = cl.read_ledger(ledger)
            self.assertEqual(len(entries), 1)
            self.assertEqual(entries[0]["live_veprof"]["steady_fps"], 30.0)
            self.assertEqual(entries[0]["live_veprof"]["pbin_misses"], 0)
            self.assertEqual(entries[0]["nv_compile_bench"]["shaders"]["17af15c4015cb4b6"]["occupancy_pct"], 100.0)
            self.assertEqual(
                set(entries[0]["timings"].keys()),
                {"corpus_gate@default", "isa_matrix_strict@default", "isa_matrix_nvobs@default", "playtest_replay@default"},
            )

            # 2. Duplicate cert_id fails closed without --replace.
            rc, _, err = _run_cli(
                "record",
                "--ledger", str(ledger),
                "--cert-id", "c1",
                "--verdict", "certified",
                "--corpus-gate-file", str(cg_file),
            )
            self.assertEqual(rc, 2)
            self.assertIn("--replace", err)

            # 3. --replace overwrites c1 in place.
            rc, _, err = _run_cli(
                "record",
                "--ledger", str(ledger),
                "--cert-id", "c1",
                "--commit", "11111111",
                "--verdict", "certified",
                "--replace",
                "--load-avg", "4.0",
                "--cpu-count", "24",
                "--bootstrap-new-profile", "corpus_gate@default",
                "--bootstrap-new-profile", "isa_matrix_strict@default",
                "--bootstrap-new-profile", "isa_matrix_nvobs@default",
                "--bootstrap-new-profile", "playtest_replay@default",
                "--notes", "updated baseline",
                "--corpus-gate-file", str(cg_file),
                "--veprof-summary-file", str(vp_file),
                "--nv-bench-file", str(nv_file),
                "--playtest-replay-json", str(pr_file),
                "--metrics-json", str(metrics_file),
            )
            self.assertEqual(rc, 0, err)
            self.assertEqual(len(cl.read_ledger(ledger)), 1)
            self.assertEqual(cl.read_ledger(ledger)[0]["notes"], "updated baseline")

            # 4. Record an intermediate non-certified entry c2.
            c2_metrics = tdir / "c2.json"
            c2_metrics.write_text(json.dumps({"live_veprof": {"steady_fps": 28.0, "lto_swapped": 0, "pbin_misses": 0}}), encoding="utf-8")
            rc, out, err = _run_cli(
                "record",
                "--ledger", str(ledger),
                "--cert-id", "c2",
                "--commit", "22222222",
                "--verdict", "visual_regression_open",
                "--load-avg", "4.0",
                "--cpu-count", "24",
                "--timing", "corpus_gate@default=8.0",
                "--metrics-json", str(c2_metrics),
            )
            self.assertEqual(rc, 0, err)
            self.assertIn("REGRESSED", out)

            # 5. Record c3 with steady_fps=28.5 (better than c2, but >3% worse than certified c1!).
            c3_metrics = tdir / "c3.json"
            c3_metrics.write_text(json.dumps({"live_veprof": {"steady_fps": 28.5, "lto_swapped": 0, "pbin_misses": 0}}), encoding="utf-8")
            rc, out_c3, err = _run_cli(
                "record",
                "--ledger", str(ledger),
                "--cert-id", "c3",
                "--commit", "33333333",
                "--verdict", "failed",
                "--load-avg", "4.0",
                "--cpu-count", "24",
                "--timing", "corpus_gate@default=8.0",
                "--metrics-json", str(c3_metrics),
            )
            self.assertEqual(rc, 0, err)
            # Reports BOTH per-profile timing gate AND historical --base-certified diff!
            self.assertIn("Timing Gate (Strict <=110%", out_c3)
            self.assertIn("Historical --base-certified", out_c3)
            self.assertIn("`c1`", out_c3)

            # Default diff (c2 -> c3) has 0 regressions, whereas --base-certified (c1 -> c3) fails with rc=1!
            rc_default, out_default, _ = _run_cli("diff", "--ledger", str(ledger), "--fail-on-regression")
            self.assertEqual(rc_default, 0, out_default)
            self.assertIn("0 regressions", out_default)
            self.assertIn("Timing Gate (Strict <=110%", out_default)
            self.assertIn("Historical --base-certified", out_default)

            rc_cert, out_cert, _ = _run_cli("diff", "--ledger", str(ledger), "--base-certified", "--fail-on-regression")
            self.assertEqual(rc_cert, 1, out_cert)
            self.assertIn("`c1`", out_cert)
            self.assertIn("`c3`", out_cert)
            self.assertIn("REGRESSED", out_cert)

            # Summary --last 2 shows c2 and c3 only.
            rc_sum, out_sum, _ = _run_cli("summary", "--ledger", str(ledger), "--last", "2")
            self.assertEqual(rc_sum, 0)
            self.assertNotIn("`c1`", out_sum)
            self.assertIn("`c2`", out_sum)
            self.assertIn("`c3`", out_sum)

    def test_cli_host_load_flags_and_duration_fail_on_regression(self):
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            ledger = tdir / "cert-ledger.jsonl"
            m1 = tdir / "m1.json"
            m1.write_text(json.dumps({"suites": {"vk_smoke": {"passed": 90, "failed": 0, "skipped": 0, "duration_s": 50.0}}}), encoding="utf-8")
            m2 = tdir / "m2.json"
            m2.write_text(json.dumps({"suites": {"vk_smoke": {"passed": 90, "failed": 0, "skipped": 0, "duration_s": 60.0}}}), encoding="utf-8")
            m_nodur = tdir / "m_nodur.json"
            m_nodur.write_text(json.dumps({"suites": {"vk_smoke": {"passed": 90, "failed": 0, "skipped": 0}}}), encoding="utf-8")
            m_null_load = tdir / "m_null_load.json"
            m_null_load.write_text(
                json.dumps({"host_load": None, "suites": {"vk_smoke": {"passed": 90, "failed": 0, "skipped": 0, "duration_s": 50.0}}}),
                encoding="utf-8",
            )

            # Missing duration_s fails closed.
            rc_nodur, _, err_nodur = _run_cli(
                "record", "--ledger", str(ledger), "--cert-id", "nodur", "--verdict", "certified",
                "--bootstrap-new-profile", "vk_smoke@default", "--metrics-json", str(m_nodur),
            )
            self.assertEqual(rc_nodur, 2)
            self.assertIn("duration_s", err_nodur)

            # Explicit null host_load fails closed; --no-host-load flag is rejected.
            rc_null, _, err_null = _run_cli(
                "record", "--ledger", str(ledger), "--cert-id", "nullload", "--verdict", "certified",
                "--bootstrap-new-profile", "vk_smoke@default", "--metrics-json", str(m_null_load),
            )
            self.assertEqual(rc_null, 2)
            self.assertIn("host_load", err_null)
            with self.assertRaises(SystemExit) as cm:
                _run_cli("record", "--ledger", str(ledger), "--cert-id", "bad", "--verdict", "certified", "--no-host-load")
            self.assertEqual(cm.exception.code, 2)

            # Recording a brand-new profile without --bootstrap-new-profile fails closed without modifying ledger.
            rc_noboot, _, err_noboot = _run_cli(
                "record", "--ledger", str(ledger), "--cert-id", "auto", "--verdict", "certified", "--metrics-json", str(m1),
            )
            self.assertEqual(rc_noboot, 2)
            self.assertIn("--bootstrap-new-profile vk_smoke@default", err_noboot)
            self.assertEqual(cl.read_ledger(ledger), [])

            # Auto-populates host_load by default and records timings when bootstrapped.
            rc, out, err = _run_cli(
                "record", "--ledger", str(ledger), "--cert-id", "auto", "--verdict", "certified",
                "--bootstrap-new-profile", "vk_smoke@default", "--metrics-json", str(m1),
            )
            self.assertEqual(rc, 0, err)
            self.assertIn("BOOTSTRAP", out)
            e0 = cl.read_ledger(ledger)[0]
            self.assertTrue(cl.has_valid_host_load(e0["host_load"]))
            self.assertIn("vk_smoke@default", e0["timings"])

            # --load-avg / --cpu-count override + --fail-on-regression catches 50s -> 60s (120% > 110%).
            rc_reg, out_reg, _ = _run_cli(
                "record",
                "--ledger", str(ledger),
                "--cert-id", "slow",
                "--verdict", "failed",
                "--load-avg", "4.0",
                "--cpu-count", "24",
                "--metrics-json", str(m2),
                "--fail-on-regression",
            )
            self.assertEqual(rc_reg, 1, out_reg)
            self.assertIn("REGRESSED (>110%)", out_reg)
            self.assertEqual(cl.read_ledger(ledger)[1]["host_load"], {"load_avg_1m": 4.0, "cpu_count": 24, "load_source": "manual"})

            # Even passing --bootstrap-new-profile vk_smoke@default on an existing profile CANNOT hide a regression!
            rc_cheat, out_cheat, _ = _run_cli(
                "diff",
                "--ledger", str(ledger),
                "--bootstrap-new-profile", "vk_smoke@default",
                "--fail-on-regression",
            )
            self.assertEqual(rc_cheat, 1, out_cheat)
            self.assertIn("REGRESSED (>110%)", out_cheat)

    def test_cli_legacy_null_load_followed_by_new_load_recorded_profile(self):
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            ledger = tdir / "cert-ledger.jsonl"
            # Seed a legacy certified row with host_load=null and no timings map.
            legacy = cl.canonicalize_entry({
                "cert_id": "w14-legacy",
                "commit_sha": "4437c000",
                "verdict": "certified",
                "host_load": None,
                "suites": {"vk_smoke": {"passed": 90, "failed": 0, "duration_s": 40.0}},
            })
            cl.append_ledger_entry(ledger, legacy)

            m_new = tdir / "new.json"
            m_new.write_text(
                json.dumps({"suites": {"vk_smoke": {"passed": 90, "failed": 0, "skipped": 0, "duration_s": 50.0}}}),
                encoding="utf-8",
            )
            # Legacy null-load row is NOT a comparable predecessor -> fails closed without --bootstrap-new-profile.
            rc_no, _, err_no = _run_cli(
                "record", "--ledger", str(ledger), "--cert-id", "w19-first", "--verdict", "certified",
                "--profile", "opt2", "--load-avg", "4.0", "--cpu-count", "24", "--metrics-json", str(m_new),
            )
            self.assertEqual(rc_no, 2)
            self.assertIn("--bootstrap-new-profile vk_smoke@opt2", err_no)

            # With --bootstrap-new-profile vk_smoke@opt2, records cleanly and shows legacy diff as informational.
            rc_ok, out_ok, err_ok = _run_cli(
                "record", "--ledger", str(ledger), "--cert-id", "w19-first", "--verdict", "certified",
                "--profile", "opt2", "--load-avg", "4.0", "--cpu-count", "24",
                "--bootstrap-new-profile", "vk_smoke@opt2", "--metrics-json", str(m_new),
                "--base-certified", "--fail-on-regression",
            )
            self.assertEqual(rc_ok, 0, err_ok + out_ok)
            self.assertIn("BOOTSTRAP", out_ok)
            self.assertIn("legacy null-load", out_ok)
            self.assertIn("INFO (legacy null load)", out_ok)

            # `diff --fail-on-regression` on w19-first WITHOUT --bootstrap-new-profile fails closed!
            rc_diff_fail, out_diff_fail, _ = _run_cli("diff", "--ledger", str(ledger), "--fail-on-regression")
            self.assertEqual(rc_diff_fail, 1, out_diff_fail)
            self.assertIn("REGRESSED (no comparable predecessor)", out_diff_fail)

            # `diff --fail-on-regression` WITH --bootstrap-new-profile vk_smoke@opt2 passes.
            rc_diff_ok, out_diff_ok, _ = _run_cli(
                "diff", "--ledger", str(ledger), "--bootstrap-new-profile", "vk_smoke@opt2", "--fail-on-regression",
            )
            self.assertEqual(rc_diff_ok, 0, out_diff_ok)
            self.assertIn("BOOTSTRAP", out_diff_ok)

            # Second W19 run at 55.6s (111.2% > 110%) fails closed against w19-first!
            m_slow = tdir / "slow.json"
            m_slow.write_text(
                json.dumps({"suites": {"vk_smoke": {"passed": 90, "failed": 0, "skipped": 0, "duration_s": 55.6}}}),
                encoding="utf-8",
            )
            rc_slow, out_slow, _ = _run_cli(
                "record", "--ledger", str(ledger), "--cert-id", "w19-second", "--verdict", "failed",
                "--profile", "opt2", "--load-avg", "4.0", "--cpu-count", "24",
                "--metrics-json", str(m_slow), "--fail-on-regression",
            )
            self.assertEqual(rc_slow, 1, out_slow)
            self.assertIn("`w19-first`", out_slow)
            self.assertIn("REGRESSED (>110%)", out_slow)
            self.assertIn("eff 111.2%", out_slow)

    def test_vvl_syncval_and_gpu_exec_stats_regressions(self):
        base = _base_entry(cert_id="b-vg")
        # Exact +5% spill (1000 -> 1050) and same Ada tier p95_regs (82 -> 96 both 66.7%) stay OK.
        ok_head = _base_entry(cert_id="h-vg-ok")
        ok_head["gpu_exec_stats"]["total_smem_spill_bytes"] = 1050
        ok_head["gpu_exec_stats"]["p95_regs"] = 96
        ok_head["gpu_exec_stats"]["occupancy_tiers"]["gt_168"] = 5
        ok_head["vvl_syncval"]["duration_s"] = 33.0
        self.assertEqual(cl.evaluate_diff(base, ok_head).regressions, [])

        # Same-tier move within <=96 (base 82 -> head 96) is OK; crossing down (96 -> 80) is IMPROVED.
        base_82 = _base_entry(cert_id="b-82")
        base_82["gpu_exec_stats"]["p95_regs"] = 82
        self.assertEqual(cl.evaluate_diff(base_82, ok_head).regressions, [])
        imp_head = _base_entry(cert_id="h-imp")
        imp_head["gpu_exec_stats"]["p95_regs"] = 80
        imp_row = next(r for r in cl.evaluate_diff(base, imp_head).rows if r.metric == "gpu_exec_stats.p95_regs")
        self.assertEqual(imp_row.status, cl.STATUS_IMPROVED)

        # Regressions: vvl hazards > 0, vvl duration > 110%, gt_168 up, spill > +5%, p95_regs crosses 96 -> 97 (66.7% -> 50.0%).
        bad_head = _base_entry(cert_id="h-vg-bad")
        bad_head["vvl_syncval"]["hazards"] = 1
        bad_head["vvl_syncval"]["duration_s"] = 34.0
        bad_head["gpu_exec_stats"]["occupancy_tiers"]["gt_168"] = 6
        bad_head["gpu_exec_stats"]["total_smem_spill_bytes"] = 1051
        bad_head["gpu_exec_stats"]["p95_regs"] = 97
        res = cl.evaluate_diff(base, bad_head)
        self.assertEqual(
            {r.metric for r in res.regressions},
            {
                "vvl_syncval.hazards",
                "vvl_syncval.duration_s",
                "gpu_exec_stats.occupancy_tiers.gt_168",
                "gpu_exec_stats.total_smem_spill_bytes",
                "gpu_exec_stats.p95_regs",
            },
        )
        md = cl.format_diff_markdown(base, bad_head, res)
        self.assertIn("66.7% -> 50.0%", md)

        # Absolute hazards > 0 still fails even when base had vvl_syncval=null.
        null_base = cl.canonicalize_entry({"cert_id": "b-null-vvl", "verdict": "certified"})
        vvl_head = cl.canonicalize_entry({"cert_id": "h-vvl", "verdict": "failed", "vvl_syncval": {"hazards": 2}})
        self.assertEqual([r.metric for r in cl.evaluate_diff(null_base, vvl_head).regressions], ["vvl_syncval.hazards"])

    def test_cli_vvl_syncval_and_gpu_exec_stats_flags(self):
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            ledger = tdir / "cert-ledger.jsonl"
            vvl1 = tdir / "vvl1.json"
            vvl1.write_text(json.dumps({"hazards": 0, "warnings": 0, "duration_s": 20.0}), encoding="utf-8")
            ges1 = tdir / "ges1.json"
            ges1.write_text(
                json.dumps({
                    "pipeline_count": 200,
                    "cs_count": 120,
                    "gfx_count": 80,
                    "total_smem_spill_bytes": 0,
                    "occupancy_tiers": {"le_64": 100, "le_96": 50, "le_128": 30, "le_168": 15, "gt_168": 5},
                    "p95_regs": 128,
                    "max_regs": 192,
                }),
                encoding="utf-8",
            )
            rc, _, err = _run_cli(
                "record",
                "--ledger", str(ledger),
                "--cert-id", "vg-base",
                "--verdict", "certified",
                "--load-avg", "4.0",
                "--cpu-count", "24",
                "--bootstrap-new-profile", "vvl_syncval@default",
                "--vvl-syncval-json", str(vvl1),
                "--gpu-exec-stats-json", str(ges1),
            )
            self.assertEqual(rc, 0, err)

            vvl2 = tdir / "vvl2.json"
            vvl2.write_text(json.dumps({"vvl_syncval": {"hazards": 1, "warnings": 0, "duration_s": 20.0}}), encoding="utf-8")
            ges2 = tdir / "ges2.json"
            ges2.write_text(
                json.dumps({
                    "gpu_exec_stats": {
                        "pipeline_count": 200,
                        "cs_count": 120,
                        "gfx_count": 80,
                        "total_smem_spill_bytes": 64,
                        "occupancy_tiers": {"le_64": 99, "le_96": 50, "le_128": 30, "le_168": 15, "gt_168": 6},
                        "p95_regs": 129,
                        "max_regs": 192,
                    }
                }),
                encoding="utf-8",
            )
            rc2, out2, _ = _run_cli(
                "record",
                "--ledger", str(ledger),
                "--cert-id", "vg-reg",
                "--verdict", "failed",
                "--load-avg", "4.0",
                "--cpu-count", "24",
                "--vvl-syncval-json", str(vvl2),
                "--gpu-exec-stats-json", str(ges2),
                "--fail-on-regression",
            )
            self.assertEqual(rc2, 1, out2)
            self.assertIn("vvl_syncval.hazards", out2)
            self.assertIn("gpu_exec_stats.total_smem_spill_bytes", out2)
            self.assertIn("gpu_exec_stats.occupancy_tiers.gt_168", out2)
            self.assertIn("gpu_exec_stats.p95_regs", out2)

    def test_seeded_w18_ledger_is_valid_and_honest(self):
        ledger = REPO_ROOT / "docs/benchmarks/cert-ledger.jsonl"
        entries = cl.read_ledger(ledger)
        self.assertGreaterEqual(len(entries), 43)
        by_id = {e["cert_id"]: e for e in entries}
        w18_cert = by_id["w18-01e84d54"]
        self.assertEqual(w18_cert["commit_sha"], "01e84d54")
        self.assertEqual(w18_cert["isa_matrix"]["strict_passed"], 8)
        self.assertEqual(w18_cert["isa_matrix"]["nvobs_passed"], 2)
        self.assertEqual(w18_cert["corpus_gate"]["translated"], 38118)
        self.assertEqual(w18_cert["corpus_gate"]["decompile_p95_ms"], 448.94)
        self.assertEqual(w18_cert["live_veprof"]["steady_fps"], 25.85)
        self.assertEqual(w18_cert["live_veprof"]["vram_peak_mib"], 11106)

        w18_fix = by_id["w18-fix-64e37773"]
        self.assertEqual(w18_fix["commit_sha"], "64e37773")
        self.assertEqual(w18_fix["verdict"], "visual_regression_open")
        self.assertEqual(w18_fix["suites"]["vk_smoke"], {"passed": 90, "failed": 0, "skipped": None, "duration_s": 48.21})
        self.assertEqual(w18_fix["suites"]["shader_math_oracle"], {"passed": 249, "failed": 0, "skipped": None, "duration_s": 99.87})
        self.assertEqual(w18_fix["suites"]["shader_graphics_oracle"], {"passed": 64, "failed": 0, "skipped": None, "duration_s": 231.07})
        self.assertEqual(w18_fix["suites"]["veprof_replay_unit"], {"passed": 312, "failed": 0, "skipped": None, "duration_s": 0.84})
        self.assertEqual(
            w18_fix["suites"]["veprof_live_replay_acceptance"],
            {"passed": 1, "failed": 0, "skipped": None, "duration_s": 22.69},
        )
        self.assertEqual(
            w18_fix["suites"]["veprof_replay_diff"],
            {"admitted": 7, "exact": 7, "within_tol": 0, "divergent": 0, "failed": 0, "duration_s": 115.8},
        )

        rc, out, err = _run_cli("summary", "--ledger", str(ledger))
        self.assertEqual(rc, 0, err)
        self.assertIn("w18-fix-64e37773", out)
        self.assertIn("518.5", out)
        self.assertIn("25.85", out)
        self.assertIn("11106", out)

        rc_last, _, err_last = _run_cli("summary", "--ledger", str(ledger), "--last", "5")
        self.assertEqual(rc_last, 0, err_last)

        rc_diff, out_diff, err_diff = _run_cli("diff", "--ledger", str(ledger), "w18-01e84d54", "w18-fix-64e37773")
        self.assertEqual(rc_diff, 0, err_diff)
        self.assertIn("INFO (legacy null load)", out_diff)
        self.assertIn("Historical --base-certified", out_diff)
        self.assertNotIn("lf 1.00->", out_diff)

    def test_record_requires_non_empty_timings_and_parse_counts_cert_verdict_failures(self):
        pr = cl.parse_playtest_replay({
            "report_kind": "diff",
            "executed_cases": 3,
            "exact_match_cases": 3,
            "within_tolerance_cases": 0,
            "divergent_cases": 0,
            "failed_cases": 0,
            "translation_hard_failures": [],
            "pinned_inputs": True,
            "only_filters": [],
            "cert_verdict_failures": ["required compute case cap0:cs.1#0 dropped", "exclusion budget exceeded"],
        })
        self.assertEqual(pr["failed"], 2)

        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            ledger = tdir / "cert-ledger.jsonl"
            m_live_only = tdir / "live.json"
            m_live_only.write_text(json.dumps({"live_veprof": {"steady_fps": 60.0}}), encoding="utf-8")
            rc, _, err = _run_cli(
                "record", "--ledger", str(ledger), "--cert-id", "no-dur", "--verdict", "certified",
                "--metrics-json", str(m_live_only),
            )
            self.assertEqual(rc, 2)
            self.assertIn("duration_s", err)

    def test_exact_110_pct_boundary_has_zero_upward_slack(self):
        base_entry = cl.canonicalize_entry({
            "cert_id": "exact-b",
            "verdict": "certified",
            "host_load": {"load_avg_1m": 4.0, "cpu_count": 24},
            "timings": {
                "vk_smoke@opt2": {"duration_s": 10.0, "load_avg_1m": 4.0, "cpu_count": 24},
                "veprof_replay_unit@opt2": {"duration_s": 0.80, "load_avg_1m": 4.0, "cpu_count": 24},
                "shader_math_oracle@opt2": {"duration_s": 100.0, "load_avg_1m": 4.0, "cpu_count": 24},
            },
        })
        # Exact 110.0% passes in both evaluate_diff and evaluate_timings_gate (including IEEE-754 tricky 0.88 / 0.80).
        head_exact = cl.canonicalize_entry({
            "cert_id": "exact-ok",
            "verdict": "certified",
            "host_load": {"load_avg_1m": 4.0, "cpu_count": 24},
            "timings": {
                "vk_smoke@opt2": {"duration_s": 11.0, "load_avg_1m": 4.0, "cpu_count": 24},
                "veprof_replay_unit@opt2": {"duration_s": 0.88, "load_avg_1m": 4.0, "cpu_count": 24},
                "shader_math_oracle@opt2": {"duration_s": 220.0, **SAMPLED_HIGH_LOAD},
            },
        })
        self.assertEqual(cl.evaluate_diff(base_entry, head_exact).regressions, [])
        self.assertEqual(cl.evaluate_timings_gate([base_entry, head_exact], 1).regressions, [])

        # Immediately above 110.0% fails closed with zero REL_EPS slack.
        for bad_vk, bad_math in ((11.0001, 220.0002), (11.0000000001, 220.0000000002)):
            head_over = cl.canonicalize_entry({
                "cert_id": "exact-over",
                "verdict": "certified",
                "host_load": {"load_avg_1m": 4.0, "cpu_count": 24},
                "timings": {
                    "vk_smoke@opt2": {"duration_s": bad_vk, "load_avg_1m": 4.0, "cpu_count": 24},
                    "veprof_replay_unit@opt2": {"duration_s": 0.8801, "load_avg_1m": 4.0, "cpu_count": 24},
                    "shader_math_oracle@opt2": {"duration_s": bad_math, **SAMPLED_HIGH_LOAD},
                },
            })
            diff_regs = {r.metric for r in cl.evaluate_diff(base_entry, head_over).regressions}
            gate_regs = {r.profile_key for r in cl.evaluate_timings_gate([base_entry, head_over], 1).regressions}
            self.assertEqual(
                diff_regs,
                {"timings.vk_smoke@opt2", "timings.veprof_replay_unit@opt2", "timings.shader_math_oracle@opt2"},
            )
            self.assertEqual(
                gate_regs,
                {"vk_smoke@opt2", "veprof_replay_unit@opt2", "shader_math_oracle@opt2"},
            )

    def test_structured_isa_matrix_timing_keys_align_with_underscored_profiles(self):
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            ledger = tdir / "cert-ledger.jsonl"
            m1 = tdir / "isa1.json"
            m1.write_text(
                json.dumps({
                    "isa_matrix": {
                        "strict_passed": 8,
                        "strict_total": 8,
                        "strict_duration_s": 120.0,
                        "nvobs_passed": 2,
                        "nvobs_total": 2,
                        "nvobs_duration_s": 5.0,
                    }
                }),
                encoding="utf-8",
            )
            rc, _, err = _run_cli(
                "record",
                "--ledger", str(ledger),
                "--cert-id", "isa-1",
                "--verdict", "certified",
                "--profile", "release",
                "--load-avg", "4.0",
                "--cpu-count", "24",
                "--bootstrap-new-profile", "isa_matrix_strict@release",
                "--bootstrap-new-profile", "isa_matrix_nvobs@release",
                "--metrics-json", str(m1),
            )
            self.assertEqual(rc, 0, err)
            e0 = cl.read_ledger(ledger)[0]
            self.assertEqual(set(e0["timings"].keys()), {"isa_matrix_strict@release", "isa_matrix_nvobs@release"})

            # Explicit timings['isa_matrix_strict@release'] matches without duplicating or requiring dotted keys.
            m2 = tdir / "isa2.json"
            m2.write_text(
                json.dumps({
                    "isa_matrix": {"strict_passed": 8, "strict_total": 8, "strict_duration_s": 135.0},
                    "timings": {"isa_matrix_strict@release": {"duration_s": 135.0}},
                }),
                encoding="utf-8",
            )
            rc2, out2, _ = _run_cli(
                "record",
                "--ledger", str(ledger),
                "--cert-id", "isa-2",
                "--verdict", "failed",
                "--profile", "release",
                "--load-avg", "4.0",
                "--cpu-count", "24",
                "--metrics-json", str(m2),
                "--fail-on-regression",
            )
            self.assertEqual(rc2, 1, out2)
            self.assertIn("isa_matrix_strict@release", out2)
            self.assertIn("REGRESSED (>110%)", out2)
            self.assertEqual(set(cl.read_ledger(ledger)[1]["timings"].keys()), {"isa_matrix_strict@release"})

    def test_cli_rejects_census_and_legacy_or_unpinned_or_filtered_diff_reports(self):
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            ledger = tdir / "cert-ledger.jsonl"

            census_report = tdir / "census.json"
            census_report.write_text(
                json.dumps({
                    "schema_version": 1,
                    "report_kind": "census",
                    "captures": [{"tag": "sweep0", "path": "/tmp/a.veprof", "byte_len": 10, "sha256": "aa", "samples": 10, "blobs": 1}],
                    "shader_catalog_sha256": "11",
                    "pipeline_catalog_sha256": "22",
                    "acceptance_summary": {"total_samples": 10, "admitted_by_stage_combo": {}, "excluded_by_reason": {}},
                    "acceptance_errors": [],
                    "diff_summary": {"total_samples": 10, "admitted_by_stage_combo": {}, "excluded_by_reason": {}},
                    "diff_hard_failures": [],
                    "unsupported_read_split": {},
                }),
                encoding="utf-8",
            )
            legacy_diff = tdir / "legacy_diff.json"
            legacy_diff.write_text(
                json.dumps({
                    "schema_version": 1,
                    "captures": [{"tag": "sweep0", "path": "/tmp/a.veprof", "byte_len": 10, "sha256": "aa", "samples": 7, "blobs": 1}],
                    "admission_summary": {"total_samples": 7, "admitted_by_stage_combo": {"compute": 4, "vertex_pixel": 3}, "excluded_by_reason": {}},
                    "translation_hard_failures": [],
                    "executed_cases": 7,
                    "exact_match_cases": 7,
                    "within_tolerance_cases": 0,
                    "divergent_cases": 0,
                    "failed_cases": 0,
                    "cases": [],
                }),
                encoding="utf-8",
            )
            unpinned_diff = tdir / "unpinned_diff.json"
            unpinned_diff.write_text(
                json.dumps({
                    "schema_version": 1,
                    "report_kind": "diff",
                    "executed_cases": 7,
                    "exact_match_cases": 7,
                    "within_tolerance_cases": 0,
                    "divergent_cases": 0,
                    "failed_cases": 0,
                    "pinned_inputs": False,
                    "only_filters": [],
                    "cert_verdict_failures": [],
                }),
                encoding="utf-8",
            )
            filtered_diff = tdir / "filtered_diff.json"
            filtered_diff.write_text(
                json.dumps({
                    "schema_version": 1,
                    "report_kind": "diff",
                    "executed_cases": 4,
                    "exact_match_cases": 4,
                    "within_tolerance_cases": 0,
                    "divergent_cases": 0,
                    "failed_cases": 0,
                    "pinned_inputs": True,
                    "only_filters": ["compute"],
                    "cert_verdict_failures": [],
                }),
                encoding="utf-8",
            )

            for path, needle in (
                (census_report, "census"),
                (legacy_diff, "pinned_inputs"),
                (unpinned_diff, "pinned_inputs"),
                (filtered_diff, "VSV_VEPROF_ONLY"),
            ):
                rc, _, err = _run_cli(
                    "record",
                    "--ledger", str(ledger),
                    "--cert-id", f"bad-{path.stem}",
                    "--verdict", "certified",
                    "--load-avg", "4.0",
                    "--cpu-count", "24",
                    "--timing", "playtest_replay@pinned=10.0",
                    "--bootstrap-new-profile", "playtest_replay@pinned",
                    "--playtest-replay-json", str(path),
                )
                self.assertEqual(rc, 2, f"{path.name}: err={err}")
                self.assertIn(needle, err, f"{path.name}: err={err}")
            self.assertEqual(cl.read_ledger(ledger), [])

    def test_failed_gate_never_persists_certified_on_empty_or_subsequent_ledger(self):
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            ledger = tdir / "cert-ledger.jsonl"

            # (a) Empty-ledger bootstrapped first run with a replay failure MUST fail & never persist certified.
            bad_diff = tdir / "bad_diff.json"
            bad_diff.write_text(
                json.dumps({
                    "schema_version": 1,
                    "report_kind": "diff",
                    "captures": [{"tag": "sweep0", "path": "/tmp/a.veprof", "byte_len": 10, "sha256": "aa", "samples": 7, "blobs": 1}],
                    "admission_summary": {"total_samples": 7, "admitted_by_stage_combo": {"vertex_pixel": 3}, "excluded_by_reason": {"has_unsupported_bindings": 4}},
                    "translation_hard_failures": [],
                    "executed_cases": 3,
                    "exact_match_cases": 3,
                    "within_tolerance_cases": 0,
                    "divergent_cases": 0,
                    "failed_cases": 0,
                    "pinned_inputs": True,
                    "only_filters": [],
                    "cert_verdict_failures": ["required compute case cap0:cs.1#0 was dropped"],
                    "cases": [],
                }),
                encoding="utf-8",
            )
            rc_first, out_first, err_first = _run_cli(
                "record",
                "--ledger", str(ledger),
                "--cert-id", "first-bad",
                "--verdict", "certified",
                "--load-avg", "4.0",
                "--cpu-count", "24",
                "--timing", "playtest_replay@pinned=50.0",
                "--bootstrap-new-profile", "playtest_replay@pinned",
                "--playtest-replay-json", str(bad_diff),
                "--fail-on-regression",
            )
            self.assertEqual(rc_first, 1, out_first + err_first)
            self.assertIn("downgrading `first-bad` verdict from 'certified' to 'failed'", err_first)
            self.assertIn("playtest_replay.failed", out_first)
            entries = cl.read_ledger(ledger)
            self.assertEqual(len(entries), 1)
            self.assertEqual(entries[0]["verdict"], "failed")

            # Record a genuinely clean certified baseline next.
            clean_diff = tdir / "clean_diff.json"
            clean_diff.write_text(
                json.dumps({
                    "schema_version": 1,
                    "report_kind": "diff",
                    "captures": [{"tag": "sweep0", "path": "/tmp/a.veprof", "byte_len": 10, "sha256": "aa", "samples": 7, "blobs": 1}],
                    "admission_summary": {"total_samples": 7, "admitted_by_stage_combo": {"compute": 4, "vertex_pixel": 3}, "excluded_by_reason": {}},
                    "translation_hard_failures": [],
                    "executed_cases": 7,
                    "exact_match_cases": 7,
                    "within_tolerance_cases": 0,
                    "divergent_cases": 0,
                    "failed_cases": 0,
                    "pinned_inputs": True,
                    "only_filters": [],
                    "cert_verdict_failures": [],
                    "cases": [],
                }),
                encoding="utf-8",
            )
            rc_good, _, err_good = _run_cli(
                "record",
                "--ledger", str(ledger),
                "--cert-id", "good-cert",
                "--verdict", "certified",
                "--load-avg", "4.0",
                "--cpu-count", "24",
                "--timing", "playtest_replay@pinned=50.0",
                "--playtest-replay-json", str(clean_diff),
                "--fail-on-regression",
            )
            self.assertEqual(rc_good, 0, err_good)
            self.assertEqual(cl.read_ledger(ledger)[1]["verdict"], "certified")

            # (b) Subsequent regressed run with --verdict certified MUST fail & downgrade to failed (never eligible for --base-certified).
            rc_reg, out_reg, err_reg = _run_cli(
                "record",
                "--ledger", str(ledger),
                "--cert-id", "reg-cert-attempt",
                "--verdict", "certified",
                "--load-avg", "4.0",
                "--cpu-count", "24",
                "--timing", "playtest_replay@pinned=60.0",
                "--playtest-replay-json", str(clean_diff),
            )
            self.assertEqual(rc_reg, 1, out_reg + err_reg)
            self.assertIn("downgrading `reg-cert-attempt` verdict from 'certified' to 'failed'", err_reg)
            self.assertEqual(cl.read_ledger(ledger)[2]["verdict"], "failed")

            # A subsequent run diffing --base-certified compares against good-cert, NOT reg-cert-attempt!
            rc_next, out_next, err_next = _run_cli(
                "record",
                "--ledger", str(ledger),
                "--cert-id", "follow-up",
                "--verdict", "certified",
                "--load-avg", "4.0",
                "--cpu-count", "24",
                "--timing", "playtest_replay@pinned=50.0",
                "--playtest-replay-json", str(clean_diff),
                "--base-certified",
                "--fail-on-regression",
            )
            self.assertEqual(rc_next, 0, out_next + err_next)
            self.assertIn("`good-cert`", out_next)
            self.assertNotIn("Cert Diff (--base-certified): `reg-cert-attempt`", out_next)

    def test_cli_decompile_bench_json_record_and_diff_gates(self):
        def write_bench(
            path: Path,
            *,
            wall_s: float = 14.2,
            p50_ms: float = 4.1,
            p95_ms: float = 48.0,
            p99_ms: float = 90.0,
            max_ms: float = 142.0,
            refused: int = 0,
            panics: int = 0,
            faulted: int | None = None,
            invalid: int | None = 0,
            gate_passed: bool | None = True,
        ) -> Path:
            effective_faulted = panics if faulted is None else faulted
            translated = 38118 - refused - effective_faulted
            overall: dict[str, object] = {
                "total": 38118,
                "expected": 38118,
                "translated": translated,
                "compared": translated,
                "refused": refused,
                "panics": panics,
                "faulted": effective_faulted,
                "wall_s": wall_s,
            }
            if invalid is not None:
                overall["invalid"] = invalid
            if gate_passed is not None:
                overall["gate_passed"] = gate_passed
            path.write_text(
                json.dumps({
                    "schema": "vesuvite-corpus-decompile-bench/v1",
                    "mode": "check",
                    "pass_profile": True,
                    "waves": [32, 64],
                    "overall": overall,
                    "latency": {
                        "count": translated,
                        "p50_ms": p50_ms,
                        "p90_ms": 22.8,
                        "p95_ms": p95_ms,
                        "p99_ms": p99_ms,
                        "max_ms": max_ms,
                        "mean_ms": 9.6,
                    },
                    "per_wave_latency": {
                        "w32": {"count": translated // 2, "p50_ms": p50_ms, "p95_ms": p95_ms, "p99_ms": p99_ms, "max_ms": max_ms},
                    },
                    "top_10_slowest": [],
                    "per_pass_cpu_ms": [],
                }),
                encoding="utf-8",
            )
            return path

        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            ledger = tdir / "cert-ledger.jsonl"

            # 1. Bootstrap first baseline from decompile-bench JSON.
            b0 = write_bench(tdir / "bench0.json", wall_s=10.0, p95_ms=40.0, p99_ms=80.0)
            rc0, out0, err0 = _run_cli(
                "record",
                "--ledger", str(ledger),
                "--cert-id", "w19-base",
                "--commit", "1111aaaa",
                "--verdict", "certified",
                "--profile", "w19",
                "--load-avg", "4.0",
                "--cpu-count", "24",
                "--bootstrap-new-profile", "corpus_gate@w19",
                "--corpus-gate-file", str(b0),
                "--fail-on-regression",
            )
            self.assertEqual(rc0, 0, out0 + err0)
            e0 = cl.read_ledger(ledger)[0]
            self.assertEqual(e0["timings"]["corpus_gate@w19"], {"duration_s": 10.0, "load_avg_1m": 4.0, "cpu_count": 24, "load_source": "manual"})
            self.assertEqual(e0["corpus_gate"]["decompile_p95_ms"], 40.0)
            self.assertEqual(e0["corpus_gate"]["decompile_p99_ms"], 80.0)

            # 2. Follow-up within <=110% wall_s (11.0s) and <=+5% p95/p99 (42.0/84.0ms) passes.
            b_ok = write_bench(tdir / "bench_ok.json", wall_s=11.0, p95_ms=42.0, p99_ms=84.0)
            rc_ok, out_ok, err_ok = _run_cli(
                "record",
                "--ledger", str(ledger),
                "--cert-id", "w19-ok",
                "--verdict", "certified",
                "--profile", "w19",
                "--load-avg", "4.0",
                "--cpu-count", "24",
                "--corpus-gate-file", str(b_ok),
                "--fail-on-regression",
            )
            self.assertEqual(rc_ok, 0, out_ok + err_ok)
            rc_diff_ok, out_diff_ok, err_diff_ok = _run_cli(
                "diff", "--ledger", str(ledger), "w19-base", "w19-ok", "--fail-on-regression"
            )
            self.assertEqual(rc_diff_ok, 0, out_diff_ok + err_diff_ok)

            # 3. An observed run under heavy load (48/24 -> lf=2.0) normalizes transient wall_s spike (20.0s -> eff 10.0s <= 110%).
            b_load = write_bench(tdir / "bench_load.json", wall_s=20.0, p95_ms=42.0, p99_ms=84.0)
            rc_load, out_load, err_load = _run_cli(
                "record",
                "--ledger", str(ledger),
                "--cert-id", "w19-heavy-load",
                "--verdict", "certified",
                "--profile", "w19",
                "--run-file", str(_write_run_file(tdir / "run.json", ["corpus_gate@w19"], load_avg_1m=48.0, wall_s=21.0)),
                "--corpus-gate-file", str(b_load),
                "--fail-on-regression",
            )
            self.assertEqual(rc_load, 0, out_load + err_load)
            rc_diff_load, out_diff_load, err_diff_load = _run_cli(
                "diff", "--ledger", str(ledger), "w19-ok", "w19-heavy-load", "--fail-on-regression"
            )
            self.assertEqual(rc_diff_load, 0, out_diff_load + err_diff_load)

            # 4. >110% load-adjusted wall_s fails closed with REGRESSED (>110%).
            b_slow = write_bench(tdir / "bench_slow.json", wall_s=11.5, p95_ms=40.0, p99_ms=80.0)
            rc_slow, out_slow, err_slow = _run_cli(
                "record",
                "--ledger", str(ledger),
                "--cert-id", "w19-slow",
                "--verdict", "failed",
                "--profile", "w19",
                "--load-avg", "4.0",
                "--cpu-count", "24",
                "--corpus-gate-file", str(b_slow),
                "--fail-on-regression",
            )
            self.assertEqual(rc_slow, 1, out_slow + err_slow)
            self.assertIn("REGRESSED (>110%)", out_slow)
            rc_diff_slow, out_diff_slow, _ = _run_cli(
                "diff", "--ledger", str(ledger), "w19-heavy-load", "w19-slow", "--fail-on-regression"
            )
            self.assertEqual(rc_diff_slow, 1, out_diff_slow)
            self.assertIn("REGRESSED (>110%)", out_diff_slow)

            # 5. Each regression class (>+5% p95, >+5% p99, refused rise, panics > 0) fails closed cleanly.
            cases = [
                ("reg-p95", dict(wall_s=10.0, p95_ms=42.5, p99_ms=80.0), "corpus_gate.decompile_p95_ms"),
                ("reg-p99", dict(wall_s=10.0, p95_ms=40.0, p99_ms=84.5), "corpus_gate.decompile_p99_ms"),
                ("reg-refused", dict(wall_s=10.0, p95_ms=40.0, p99_ms=80.0, refused=1), "corpus_gate.refused"),
                ("reg-panics", dict(wall_s=10.0, p95_ms=40.0, p99_ms=80.0, panics=1), "corpus_gate.panics"),
            ]
            for cid, kwargs, expected_metric in cases:
                sub_ledger = tdir / f"{cid}.jsonl"
                sub_ledger.write_text(ledger.read_text(encoding="utf-8").splitlines()[0] + "\n", encoding="utf-8")
                b_bad = write_bench(tdir / f"{cid}.json", **kwargs)
                rc_bad, out_bad, err_bad = _run_cli(
                    "record",
                    "--ledger", str(sub_ledger),
                    "--cert-id", cid,
                    "--verdict", "failed",
                    "--profile", "w19",
                    "--load-avg", "4.0",
                    "--cpu-count", "24",
                    "--corpus-gate-file", str(b_bad),
                    "--fail-on-regression",
                )
                self.assertEqual(rc_bad, 1, f"{cid}: {out_bad}{err_bad}")
                self.assertIn(expected_metric, out_bad, f"{cid}: {out_bad}")
                rc_dbad, out_dbad, _ = _run_cli(
                    "diff", "--ledger", str(sub_ledger), "w19-base", cid, "--fail-on-regression"
                )
                self.assertEqual(rc_dbad, 1, f"{cid} diff: {out_dbad}")
                self.assertIn(expected_metric, out_dbad, f"{cid} diff: {out_dbad}")

    def test_cli_corpus_gate_fail_closed_faulted_invalid_and_gate_passed(self):
        def write_payload(path: Path, overall: dict[str, object], mode: str = "check") -> Path:
            payload = {
                "schema": "vesuvite-corpus-decompile-bench/v1",
                "mode": mode,
                "waves": [32, 64],
                "overall": overall,
                "latency": {
                    "count": overall.get("translated", overall.get("compared", 38118)),
                    "p50_ms": 4.0,
                    "p90_ms": 20.0,
                    "p95_ms": 40.0,
                    "p99_ms": 80.0,
                    "max_ms": 140.0,
                    "mean_ms": 9.0,
                },
                "per_wave_latency": {},
                "top_10_slowest": [],
                "per_pass_cpu_ms": [],
            }
            path.write_text(json.dumps(payload), encoding="utf-8")
            return path

        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            base_ledger = tdir / "base.jsonl"
            clean_bench = write_payload(
                tdir / "clean.json",
                {
                    "total": 38118,
                    "expected": 38118,
                    "translated": 38118,
                    "compared": 38118,
                    "refused": 0,
                    "panics": 0,
                    "faulted": 0,
                    "invalid": 0,
                    "gate_passed": True,
                    "wall_s": 10.0,
                },
            )
            rc_base, out_base, err_base = _run_cli(
                "record",
                "--ledger", str(base_ledger),
                "--cert-id", "cg-base",
                "--commit", "1111aaaa",
                "--verdict", "certified",
                "--profile", "w19",
                "--load-avg", "4.0",
                "--cpu-count", "24",
                "--bootstrap-new-profile", "corpus_gate@w19",
                "--corpus-gate-file", str(clean_bench),
                "--fail-on-regression",
            )
            self.assertEqual(rc_base, 0, out_base + err_base)
            base_line = base_ledger.read_text(encoding="utf-8")

            scenarios = [
                (
                    "parity-fault-full",
                    "parity",
                    {
                        "expected": 38118,
                        "compared": 38117,
                        "refused": 0,
                        "panics": 0,
                        "faulted": 1,
                        "invalid": 1,
                        "gate_passed": False,
                        "wall_s": 10.0,
                    },
                    ("corpus_gate.faulted", "corpus_gate.invalid", "corpus_gate.gate_passed"),
                ),
                (
                    "parity-fault-only",
                    "parity",
                    {
                        "expected": 38118,
                        "compared": 38117,
                        "refused": 0,
                        "panics": 0,
                        "faulted": 1,
                        "wall_s": 10.0,
                    },
                    ("corpus_gate.faulted",),
                ),
                (
                    "check-invalid-full",
                    "check",
                    {
                        "total": 38118,
                        "translated": 38118,
                        "refused": 0,
                        "panics": 0,
                        "faulted": 1,
                        "invalid": 1,
                        "gate_passed": False,
                        "wall_s": 10.0,
                    },
                    ("corpus_gate.faulted", "corpus_gate.invalid", "corpus_gate.gate_passed"),
                ),
                (
                    "check-invalid-only",
                    "check",
                    {
                        "total": 38118,
                        "translated": 38118,
                        "refused": 0,
                        "panics": 0,
                        "invalid": 1,
                        "wall_s": 10.0,
                    },
                    ("corpus_gate.invalid",),
                ),
                (
                    "gate-verdict-false-zero-faults",
                    "check",
                    {
                        "total": 38118,
                        "translated": 38118,
                        "refused": 0,
                        "panics": 0,
                        "faulted": 0,
                        "invalid": 0,
                        "gate_passed": False,
                        "wall_s": 10.0,
                    },
                    ("corpus_gate.gate_passed",),
                ),
            ]

            for cid, mode, overall, expected_metrics in scenarios:
                sub_ledger = tdir / f"{cid}.jsonl"
                sub_ledger.write_text(base_line, encoding="utf-8")
                bad_file = write_payload(tdir / f"{cid}.json", overall, mode=mode)

                # `record --verdict certified` MUST downgrade verdict to `failed` and exit 1.
                rc_rec, out_rec, err_rec = _run_cli(
                    "record",
                    "--ledger", str(sub_ledger),
                    "--cert-id", cid,
                    "--verdict", "certified",
                    "--profile", "w19",
                    "--load-avg", "4.0",
                    "--cpu-count", "24",
                    "--corpus-gate-file", str(bad_file),
                )
                self.assertEqual(rc_rec, 1, f"{cid} record: {out_rec}{err_rec}")
                self.assertIn(f"downgrading `{cid}` verdict from 'certified' to 'failed'", err_rec)
                recorded = cl.read_ledger(sub_ledger)[-1]
                self.assertEqual(recorded["verdict"], "failed", cid)
                self.assertEqual(recorded["corpus_gate"]["panics"], 0, cid)
                for metric in expected_metrics:
                    self.assertIn(metric, out_rec, f"{cid} record output missing {metric}: {out_rec}")

                # `record --verdict failed --fail-on-regression` MUST also exit 1.
                rc_fail, out_fail, err_fail = _run_cli(
                    "record",
                    "--ledger", str(sub_ledger),
                    "--cert-id", cid,
                    "--replace",
                    "--verdict", "failed",
                    "--profile", "w19",
                    "--load-avg", "4.0",
                    "--cpu-count", "24",
                    "--corpus-gate-file", str(bad_file),
                    "--fail-on-regression",
                )
                self.assertEqual(rc_fail, 1, f"{cid} record --fail-on-regression: {out_fail}{err_fail}")
                for metric in expected_metrics:
                    self.assertIn(metric, out_fail, f"{cid} record --fail-on-regression missing {metric}: {out_fail}")

                # `diff --fail-on-regression` MUST exit 1 and flag every expected metric.
                rc_diff, out_diff, err_diff = _run_cli(
                    "diff",
                    "--ledger", str(sub_ledger),
                    "cg-base",
                    cid,
                    "--fail-on-regression",
                )
                self.assertEqual(rc_diff, 1, f"{cid} diff: {out_diff}{err_diff}")
                for metric in expected_metrics:
                    self.assertIn(metric, out_diff, f"{cid} diff output missing {metric}: {out_diff}")


def _write_full_playtest_fixture(
    directory: Path,
    stem: str,
    cases: list[tuple[str, str, str, int]],
    *,
    json_overrides: dict | None = None,
    write_jsonl: bool = True,
) -> tuple[Path, Path]:
    kind_order = (
        "compute",
        "vertex_pixel",
        "mesh_pixel",
        "mesh_depth_only",
        "vertex_depth_only",
        "replace_compute",
        "replace_pixel",
    )
    verdict_to_key = {
        "EXACT": "exact",
        "ORDER_ONLY": "order_only",
        "VENDOR_FP_TOLERATED": "vendor_fp_tolerated",
        "DIVERGENT": "divergent",
        "UNSTABLE": "unstable",
        "LOOP_CAP": "loop_cap",
        "FAILED": "failed",
        "GPU_HANG": "gpu_hang",
    }
    by_kind_counts: dict[str, dict[str, int]] = {}
    grand: dict[str, int] = {
        "total": 0,
        "exact": 0,
        "order_only": 0,
        "vendor_fp_tolerated": 0,
        "divergent": 0,
        "unstable": 0,
        "loop_cap": 0,
        "failed": 0,
        "gpu_hang": 0,
        "unadmitted": 0,
        "missing": 0,
    }
    jsonl_lines: list[str] = []
    for cid, kind, verdict, elapsed_ms in cases:
        if kind not in by_kind_counts:
            by_kind_counts[kind] = {k: 0 for k in grand}
        by_kind_counts[kind]["total"] += 1
        grand["total"] += 1
        vk = verdict_to_key.get(verdict)
        if vk is not None:
            by_kind_counts[kind][vk] += 1
            grand[vk] += 1
        jsonl_lines.append(
            json.dumps({
                "id": cid,
                "kind": kind,
                "label": f"{kind} {cid}",
                "verdict": verdict,
                "elapsed_ms": elapsed_ms,
            })
        )
    if json_overrides:
        grand.update(json_overrides)
    by_kind_list = [
        {"kind": k, "counts": by_kind_counts[k]}
        for k in kind_order
        if k in by_kind_counts
    ]
    payload = {
        "source_path": "/tmp/last_playtest_shaders.json",
        "total_frames": 5514,
        "total_gpu_us": 109575247,
        "manifest_entries_total": grand["total"],
        "manifest_replacements_total": sum(
            by_kind_counts[k]["total"] for k in ("replace_compute", "replace_pixel") if k in by_kind_counts
        ),
        "by_kind": by_kind_list,
        "grand_totals": grand,
        "extra_checkpoint_records": 0,
    }
    json_path = directory / f"{stem}.json"
    jsonl_path = directory / f"{stem}.jsonl"
    json_path.write_text(json.dumps(payload), encoding="utf-8")
    if write_jsonl:
        jsonl_path.write_text("\n".join(jsonl_lines) + "\n", encoding="utf-8")
    return json_path, jsonl_path


class TestMicroSuiteStrictTimingAndLowWaterMark(unittest.TestCase):
    def test_micro_suite_strict_110_pct_enforcement_and_load_adjustment(self):
        base = cl.canonicalize_entry({
            "cert_id": "micro-base",
            "verdict": "certified",
            "host_load": {"load_avg_1m": 4.79, "cpu_count": 24},
            "timings": {
                "sources_test@release": {"duration_s": 0.185, "load_avg_1m": 4.79, "cpu_count": 24},
            },
        })
        head_ok = cl.canonicalize_entry({
            "cert_id": "micro-ok",
            "verdict": "certified",
            "host_load": {"load_avg_1m": 4.79, "cpu_count": 24},
            "timings": {
                "sources_test@release": {"duration_s": 0.203, "load_avg_1m": 4.79, "cpu_count": 24},
            },
        })
        head_exact = cl.canonicalize_entry({
            "cert_id": "micro-exact",
            "verdict": "certified",
            "host_load": {"load_avg_1m": 4.79, "cpu_count": 24},
            "timings": {
                "sources_test@release": {"duration_s": 0.2035, "load_avg_1m": 4.79, "cpu_count": 24},
            },
        })
        head_fail = cl.canonicalize_entry({
            "cert_id": "micro-fail",
            "verdict": "certified",
            "host_load": {"load_avg_1m": 4.79, "cpu_count": 24},
            "timings": {
                "sources_test@release": {"duration_s": 0.25, "load_avg_1m": 4.79, "cpu_count": 24},
            },
        })
        head_just_over = cl.canonicalize_entry({
            "cert_id": "micro-just-over",
            "verdict": "certified",
            "host_load": {"load_avg_1m": 4.79, "cpu_count": 24},
            "timings": {
                "sources_test@release": {"duration_s": 0.2036, "load_avg_1m": 4.79, "cpu_count": 24},
            },
        })
        self.assertEqual(cl.evaluate_timings_gate([base, head_ok], 1).regressions, [])
        self.assertEqual(cl.evaluate_diff(base, head_ok).regressions, [])
        self.assertEqual(cl.evaluate_timings_gate([base, head_exact], 1).regressions, [])
        self.assertEqual(cl.evaluate_diff(base, head_exact).regressions, [])

        for bad in (head_fail, head_just_over):
            gate = cl.evaluate_timings_gate([base, bad], 1)
            self.assertEqual([r.profile_key for r in gate.regressions], ["sources_test@release"])
            self.assertEqual(gate.regressions[0].status, cl.STATUS_REGRESSED_DURATION)
            diff = cl.evaluate_diff(base, bad)
            self.assertEqual([r.metric for r in diff.regressions], ["timings.sources_test@release"])

        # Load-adjusted micro-suite: under a 2.0x pre-run load sample (48/24), 0.407s -> eff 0.2035s (110.0% PASS), 0.408s -> eff 0.204s (FAIL).
        head_load_ok = cl.canonicalize_entry({
            "cert_id": "micro-load-ok",
            "verdict": "certified",
            "host_load": {"load_avg_1m": 48.0, "cpu_count": 24},
            "timings": {
                "sources_test@release": {"duration_s": 0.407, **SAMPLED_HIGH_LOAD},
            },
        })
        head_load_fail = cl.canonicalize_entry({
            "cert_id": "micro-load-fail",
            "verdict": "certified",
            "host_load": {"load_avg_1m": 48.0, "cpu_count": 24},
            "timings": {
                "sources_test@release": {"duration_s": 0.408, **SAMPLED_HIGH_LOAD},
            },
        })
        self.assertEqual(cl.evaluate_timings_gate([base, head_load_ok], 1).regressions, [])
        self.assertEqual(
            [r.profile_key for r in cl.evaluate_timings_gate([base, head_load_fail], 1).regressions],
            ["sources_test@release"],
        )

    def test_low_water_mark_blocks_consecutive_5pct_ratchet_and_ignores_failed_poisoning(self):
        def mk(cid: str, verdict: str, dur: float, load: dict | None = None) -> dict:
            load = load or {"load_avg_1m": 4.0, "cpu_count": 24}
            return cl.canonicalize_entry({
                "cert_id": cid,
                "verdict": verdict,
                "host_load": {k: load[k] for k in ("load_avg_1m", "cpu_count")},
                "timings": {
                    "vk_smoke@release": {"duration_s": dur, **load},
                },
            })

        c0 = mk("c0", "certified", 100.0)
        c1 = mk("c1", "certified", 105.0)
        c2 = mk("c2", "certified", 110.25)
        c3 = mk("c3", "certified", 115.76)

        # 100s -> 105s (105% of c0) passes.
        g1 = cl.evaluate_timings_gate([c0, c1], 1)
        self.assertEqual(g1.regressions, [])
        self.assertEqual(g1.rows[0].best_cert_id, "c0")

        # 100s -> 105s -> 110.25s fails against best_cert c0 (110.25% > 110%) despite being 105% of prev c1.
        g2 = cl.evaluate_timings_gate([c0, c1, c2], 2)
        self.assertEqual([r.profile_key for r in g2.regressions], ["vk_smoke@release"])
        self.assertEqual(g2.regressions[0].status, cl.STATUS_REGRESSED_DURATION)
        self.assertEqual(g2.regressions[0].best_cert_id, "c0")
        self.assertIn("best_cert c0", g2.regressions[0].reason)
        self.assertIn("110.25%", g2.regressions[0].reason)

        # 100s -> 105s -> 110.25s -> 115.76s also fails against best_cert c0 (115.8% > 110%).
        g3 = cl.evaluate_timings_gate([c0, c1, c2, c3], 3)
        self.assertEqual([r.profile_key for r in g3.regressions], ["vk_smoke@release"])
        self.assertEqual(g3.regressions[0].best_cert_id, "c0")
        self.assertIn("best_cert c0", g3.regressions[0].reason)

        # Artificially fast non-certified runs (failed / visual_regression_open) NEVER poison best_cert.
        bad_fast = mk("bad-fast", "failed", 10.0)
        vro_fast = mk("vro-fast", "visual_regression_open", 12.0)
        hist_mid = mk("hist-mid", "historical", 100.0)
        c_next = mk("c-next", "certified", 105.0)
        g_poison = cl.evaluate_timings_gate([c0, bad_fast, vro_fast, hist_mid, c_next], 4)
        self.assertEqual(g_poison.regressions, [])
        self.assertEqual(g_poison.rows[0].best_cert_id, "c0")
        self.assertAlmostEqual(g_poison.rows[0].best_cert_eff_s, 100.0)

        # Genuine certified improvement lowers the low-water-mark (including eff adjusted by a pre-run sample).
        c_fast_load = mk("c-fast-load", "certified", 160.0, load=SAMPLED_HIGH_LOAD)
        c_edge_ok = mk("c-edge-ok", "certified", 88.0)
        c_edge_bad = mk("c-edge-bad", "certified", 88.1)
        g_imp_ok = cl.evaluate_timings_gate([c0, c_fast_load, c_edge_ok], 2)
        self.assertEqual(g_imp_ok.regressions, [])
        self.assertEqual(g_imp_ok.rows[0].best_cert_id, "c-fast-load")
        self.assertAlmostEqual(g_imp_ok.rows[0].best_cert_eff_s, 80.0)
        g_imp_bad = cl.evaluate_timings_gate([c0, c_fast_load, c_edge_ok, c_edge_bad], 3)
        self.assertEqual([r.profile_key for r in g_imp_bad.regressions], ["vk_smoke@release"])
        self.assertEqual(g_imp_bad.regressions[0].best_cert_id, "c-fast-load")
        self.assertIn("best_cert c-fast-load", g_imp_bad.regressions[0].reason)

        # CLI record downgrades certified -> failed and diff --fail-on-regression exits 1 on low-water-mark breach.
        with tempfile.TemporaryDirectory() as tmp:
            ledger = Path(tmp) / "cert-ledger.jsonl"
            metrics = Path(tmp) / "metrics.json"
            metrics.write_text(json.dumps({"nv_compile_bench": {"max_regs": 96}}), encoding="utf-8")
            rc0, _, err0 = _run_cli(
                "record", "--ledger", str(ledger), "--cert-id", "r0", "--verdict", "certified", "--metrics-json", str(metrics),
                "--load-avg", "4.0", "--cpu-count", "24",
                "--timing", "vk_smoke@release=100.0", "--bootstrap-new-profile", "vk_smoke@release",
            )
            self.assertEqual(rc0, 0, err0)
            rc1, _, err1 = _run_cli(
                "record", "--ledger", str(ledger), "--cert-id", "r1", "--verdict", "certified", "--metrics-json", str(metrics),
                "--load-avg", "4.0", "--cpu-count", "24", "--timing", "vk_smoke@release=105.0",
            )
            self.assertEqual(rc1, 0, err1)
            rc2, out2, err2 = _run_cli(
                "record", "--ledger", str(ledger), "--cert-id", "r2", "--verdict", "certified", "--metrics-json", str(metrics),
                "--load-avg", "4.0", "--cpu-count", "24", "--timing", "vk_smoke@release=110.25",
            )
            self.assertEqual(rc2, 1, out2 + err2)
            self.assertIn("downgrading `r2` verdict from 'certified' to 'failed'", err2)
            self.assertIn("best_cert r0", out2)
            self.assertEqual(cl.read_ledger(ledger)[2]["verdict"], "failed")
            rc_d, out_d, _ = _run_cli("diff", "--ledger", str(ledger), "--fail-on-regression")
            self.assertEqual(rc_d, 1, out_d)
            self.assertIn("best_cert r0", out_d)


class TestFullPlaytestReplayAndW18Evidence(unittest.TestCase):
    def _sample_baseline_cases(self) -> list[tuple[str, str, str, int]]:
        return [
            ("cs:0001", "compute", "EXACT", 1000),
            ("cs:0002", "compute", "ORDER_ONLY", 1000),
            ("vp:0003", "vertex_pixel", "VENDOR_FP_TOLERATED", 1000),
            ("mp:0004", "mesh_pixel", "DIVERGENT", 1000),
            ("md:0005", "mesh_depth_only", "UNSTABLE", 1000),
            ("vd:0006", "vertex_depth_only", "LOOP_CAP", 1000),
            ("rc:0007", "replace_compute", "GPU_HANG", 2000),
            ("rp:0008", "replace_pixel", "EXACT", 2000),
        ]

    def test_parse_playtest_replay_grand_totals_fixture_and_pinned_w18(self):
        with tempfile.TemporaryDirectory() as tmp:
            jpath, _ = _write_full_playtest_fixture(Path(tmp), "sample", self._sample_baseline_cases())
            raw = json.loads(jpath.read_text(encoding="utf-8"))
            pr = cl.parse_playtest_replay(raw)
            self.assertEqual(pr["mode"], "full_playtest")
            self.assertEqual(pr["total"], 8)
            self.assertEqual(pr["total_pipelines"], 8)
            self.assertEqual(pr["admitted"], 8)
            self.assertEqual(pr["exact"], 2)
            self.assertEqual(pr["order_only"], 1)
            self.assertEqual(pr["vendor_fp_tolerated"], 1)
            self.assertEqual(pr["tolerated"], 1)
            self.assertEqual(pr["divergent"], 1)
            self.assertEqual(pr["unstable"], 1)
            self.assertEqual(pr["loop_cap"], 1)
            self.assertEqual(pr["failed"], 0)
            self.assertEqual(pr["gpu_hang"], 1)
            self.assertEqual(pr["unadmitted"], 0)
            self.assertEqual(pr["missing"], 0)
            self.assertEqual(
                pr["by_kind"],
                {"cs": 2, "vs_ps": 1, "ms_ps": 1, "ms_depth": 1, "vs_depth": 1, "replacements": 2},
            )

        if cl.DEFAULT_W18_PLAYTEST_JSON.is_file():
            w18_raw = json.loads(cl.DEFAULT_W18_PLAYTEST_JSON.read_text(encoding="utf-8"))
            w18_pr = cl.parse_playtest_replay(w18_raw)
            self.assertEqual(w18_pr["mode"], "full_playtest")
            self.assertEqual(w18_pr["total"], 2083)
            self.assertEqual(w18_pr["total_pipelines"], 2083)
            self.assertEqual(w18_pr["admitted"], 2083)
            self.assertEqual(w18_pr["exact"], 1846)
            self.assertEqual(w18_pr["order_only"], 5)
            self.assertEqual(w18_pr["vendor_fp_tolerated"], 119)
            self.assertEqual(w18_pr["tolerated"], 119)
            self.assertEqual(w18_pr["divergent"], 74)
            self.assertEqual(w18_pr["unstable"], 7)
            self.assertEqual(w18_pr["loop_cap"], 22)
            self.assertEqual(w18_pr["failed"], 0)
            self.assertEqual(w18_pr["gpu_hang"], 10)
            self.assertEqual(w18_pr["unadmitted"], 0)
            self.assertEqual(w18_pr["missing"], 0)
            self.assertEqual(
                w18_pr["by_kind"],
                {"cs": 1047, "vs_ps": 471, "ms_ps": 380, "ms_depth": 102, "vs_depth": 7, "replacements": 76},
            )
            if cl.DEFAULT_W18_PLAYTEST_JSONL.is_file():
                w18_chk = cl.evaluate_full_playtest_against_baseline(w18_raw, cl.DEFAULT_W18_PLAYTEST_JSONL)
                self.assertTrue(w18_chk["passed"])
                self.assertEqual(w18_chk["baseline_cases"], 2083)
                self.assertEqual(w18_chk["candidate_cases"], 2083)
                self.assertEqual(w18_chk["baseline_summed_duration_s"], cl.W18_FULL_REPLAY_SUMMED_CASE_DURATION_S)
                self.assertEqual(w18_chk["candidate_summed_duration_s"], cl.W18_FULL_REPLAY_SUMMED_CASE_DURATION_S)
                self.assertEqual(w18_chk["duration_ratio_pct"], 100.0)

    def test_full_replay_passes_on_identical_and_improved_verdicts_via_cli(self):
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            base_cases = self._sample_baseline_cases()
            base_json, base_jsonl = _write_full_playtest_fixture(tdir, "w18_base", base_cases)
            cand_same_json, _ = _write_full_playtest_fixture(tdir, "w19_same", base_cases)

            # Seed ledger with a W18-like baseline whose playtest_replay was the 7-case diff report.
            ledger = tdir / "cert-ledger.jsonl"
            w18_seed = cl.canonicalize_entry({
                "cert_id": "w18-seed",
                "verdict": "certified",
                "host_load": {"load_avg_1m": 3.13, "cpu_count": 24},
                "timings": {
                    "playtest_replay_full_2007@rtx4090+radv": {
                        "duration_s": 10.0,
                        "load_avg_1m": 3.13,
                        "cpu_count": 24,
                    }
                },
                "playtest_replay": {
                    "mode": "diff",
                    "veprof_name": "vesuvite-1797237485.veprof",
                    "total_pipelines": 5386,
                    "admitted": 7,
                    "exact": 7,
                    "divergent": 0,
                    "failed": 0,
                    "duration_s": 211.06,
                },
            })
            cl.append_ledger_entry(ledger, w18_seed)

            # Identical candidate auto-discovers sibling w19_same.jsonl and PASSES despite pre-existing divergent/unstable.
            rc_same, out_same, err_same = _run_cli(
                "record",
                "--ledger", str(ledger),
                "--cert-id", "w19-same",
                "--verdict", "certified",
                "--load-avg", "4.0",
                "--cpu-count", "24",
                "--timing", "playtest_replay_full_2007@rtx4090+radv=10.0",
                "--playtest-replay-json", str(cand_same_json),
                "--playtest-baseline-json", str(base_json),
                "--playtest-baseline-jsonl", str(base_jsonl),
                "--fail-on-regression",
            )
            self.assertEqual(rc_same, 0, out_same + err_same)
            rec_same = cl.read_ledger(ledger)[-1]
            self.assertEqual(rec_same["verdict"], "certified")
            self.assertTrue(rec_same["playtest_replay"]["w18_baseline_check"]["passed"])
            self.assertEqual(rec_same["playtest_replay"]["summed_case_duration_s"], 10.0)

            # Improved candidate: DIVERGENT -> EXACT PASSES with IMPROVED status (VENDOR_FP_TOLERATED -> EXACT is equivalent PASS).
            improved_cases = [
                (cid, kind, "EXACT" if cid in ("mp:0004", "vp:0003") else verdict, elapsed_ms)
                for cid, kind, verdict, elapsed_ms in base_cases
            ]
            cand_imp_json, cand_imp_jsonl = _write_full_playtest_fixture(tdir, "w19_imp", improved_cases)
            rc_imp, out_imp, err_imp = _run_cli(
                "record",
                "--ledger", str(ledger),
                "--cert-id", "w19-imp",
                "--verdict", "certified",
                "--load-avg", "4.0",
                "--cpu-count", "24",
                "--timing", "playtest_replay_full_2007@rtx4090+radv=10.0",
                "--playtest-replay-json", str(cand_imp_json),
                "--playtest-replay-jsonl", str(cand_imp_jsonl),
                "--playtest-baseline-json", str(base_json),
                "--playtest-baseline-jsonl", str(base_jsonl),
                "--fail-on-regression",
            )
            self.assertEqual(rc_imp, 0, out_imp + err_imp)
            rec_imp = cl.read_ledger(ledger)[-1]
            self.assertEqual(rec_imp["verdict"], "certified")
            self.assertEqual(rec_imp["playtest_replay"]["w18_baseline_check"]["improved_ids_count"], 1)
            self.assertIn("IMPROVED", out_imp)

            rc_diff, out_diff, err_diff = _run_cli(
                "diff", "--ledger", str(ledger), "w19-same", "w19-imp", "--fail-on-regression"
            )
            self.assertEqual(rc_diff, 0, out_diff + err_diff)

    def test_full_replay_hard_fails_on_missing_id_regressions_failed_missing_jsonl_and_time(self):
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            base_cases = self._sample_baseline_cases()
            base_json, base_jsonl = _write_full_playtest_fixture(tdir, "w18_base", base_cases)

            def check_case(name: str, cases: list[tuple[str, str, str, int]], *, json_overrides=None, write_jsonl=True):
                cj, cjl = _write_full_playtest_fixture(
                    tdir, name, cases, json_overrides=json_overrides, write_jsonl=write_jsonl
                )
                raw = json.loads(cj.read_text(encoding="utf-8"))
                return cl.evaluate_full_playtest_against_baseline(
                    raw,
                    cjl if write_jsonl else None,
                    baseline_json_path=base_json,
                    baseline_jsonl_path=base_jsonl,
                    candidate_host_loads=[{"load_avg_1m": 4.0, "cpu_count": 24}],
                )

            # 1. Missing even 1 case ID fails.
            chk_missing = check_case("missing_id", base_cases[:-1])
            self.assertFalse(chk_missing["passed"])
            self.assertEqual(chk_missing["missing_ids_count"], 1)
            self.assertEqual(chk_missing["missing_ids_sample"], ["rp:0008"])

            # 2. Transitions between passing states (EXACT <-> VENDOR_FP_TOLERATED <-> ORDER_ONLY) are equivalent PASS (not regressions).
            for tag, target_id, equiv_verdict in (
                ("exact_to_vfp", "cs:0001", "VENDOR_FP_TOLERATED"),
                ("exact_to_order", "cs:0001", "ORDER_ONLY"),
                ("vfp_to_exact", "vp:0003", "EXACT"),
            ):
                mut = [
                    (cid, kind, equiv_verdict if cid == target_id else v, ms)
                    for cid, kind, v, ms in base_cases
                ]
                chk = check_case(tag, mut)
                self.assertTrue(chk["passed"], tag)
                self.assertEqual(chk["regressed_ids_count"], 0, tag)

            # 2b. Per-ID verdict regressions: PASS -> BAD and BAD -> different BAD fail.
            for tag, target_id, bad_verdict in (
                ("exact_to_div", "cs:0001", "DIVERGENT"),
                ("vfp_to_div", "vp:0003", "DIVERGENT"),
                ("order_to_div", "cs:0002", "DIVERGENT"),
                ("div_to_hang", "mp:0004", "GPU_HANG"),
            ):
                mut = [
                    (cid, kind, bad_verdict if cid == target_id else v, ms)
                    for cid, kind, v, ms in base_cases
                ]
                chk = check_case(tag, mut)
                self.assertFalse(chk["passed"], tag)
                self.assertEqual(chk["regressed_ids_count"], 1, tag)
                self.assertTrue(any(target_id in s for s in chk["regressed_cases_sample"]), tag)

            # Swapped regression keeping aggregate counts flat STILL fails on per-ID regression.
            swapped = [
                (
                    cid,
                    kind,
                    "DIVERGENT" if cid == "cs:0001" else ("EXACT" if cid == "mp:0004" else v),
                    ms,
                )
                for cid, kind, v, ms in base_cases
            ]
            chk_swap = check_case("swapped", swapped)
            self.assertFalse(chk_swap["passed"])
            self.assertEqual(chk_swap["regressed_ids_count"], 1)
            self.assertEqual(chk_swap["improved_ids_count"], 1)

            # 3. failed > 0 fails via both JSONL FAILED verdict and JSON failed count.
            failed_jsonl_cases = [
                (cid, kind, "FAILED" if cid == "mp:0004" else v, ms)
                for cid, kind, v, ms in base_cases
            ]
            chk_failed_jsonl = check_case("failed_jsonl", failed_jsonl_cases)
            self.assertFalse(chk_failed_jsonl["passed"])
            self.assertEqual(chk_failed_jsonl["failed_count"], 1)

            chk_failed_json = check_case("failed_json", base_cases, json_overrides={"failed": 1})
            self.assertFalse(chk_failed_json["passed"])
            self.assertEqual(chk_failed_json["failed_count"], 1)

            # 4. Missing candidate JSONL evidence fails closed via evaluator and CLI record.
            chk_no_jsonl = check_case("no_jsonl", base_cases, write_jsonl=False)
            self.assertFalse(chk_no_jsonl["passed"])
            self.assertFalse(chk_no_jsonl["jsonl_present"])

            ledger = tdir / "ledger.jsonl"
            no_jsonl_json = tdir / "no_jsonl.json"
            rc_no_jsonl, out_no_jsonl, err_no_jsonl = _run_cli(
                "record",
                "--ledger", str(ledger),
                "--cert-id", "w19-no-jsonl",
                "--verdict", "certified",
                "--load-avg", "4.0",
                "--cpu-count", "24",
                "--timing", "playtest_replay_full_2007@rtx4090+radv=10.0",
                "--bootstrap-new-profile", "playtest_replay_full_2007@rtx4090+radv",
                "--playtest-replay-json", str(no_jsonl_json),
                "--playtest-baseline-json", str(base_json),
                "--playtest-baseline-jsonl", str(base_jsonl),
                "--fail-on-regression",
            )
            self.assertEqual(rc_no_jsonl, 1, out_no_jsonl + err_no_jsonl)
            self.assertIn("downgrading `w19-no-jsonl` verdict from 'certified' to 'failed'", err_no_jsonl)
            self.assertIn("playtest_replay.w18_baseline_check.jsonl_present", out_no_jsonl)

            # 5. playtest_replay_full_* timing key without any w18_baseline_check cannot bypass the gate.
            bypass_entry = cl.canonicalize_entry({
                "cert_id": "bypass-attempt",
                "verdict": "certified",
                "host_load": {"load_avg_1m": 4.0, "cpu_count": 24},
                "timings": {
                    "playtest_replay_full_2007@rtx4090+radv": {
                        "duration_s": 4600.4,
                        "load_avg_1m": 4.0,
                        "cpu_count": 24,
                    }
                },
            })
            self.assertEqual(
                [r.metric for r in cl.evaluate_absolute_failures(bypass_entry)],
                ["playtest_replay.w18_baseline_check"],
            )

            # 6. Duplicate conflicting ID and malformed JSONL fail closed with ValueError.
            dup_jsonl = tdir / "dup.jsonl"
            dup_jsonl.write_text(
                json.dumps({"id": "cs:0001", "verdict": "EXACT", "elapsed_ms": 100}) + "\n"
                + json.dumps({"id": "cs:0001", "verdict": "DIVERGENT", "elapsed_ms": 100}) + "\n",
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                cl.parse_playtest_jsonl(dup_jsonl)
            bad_jsonl = tdir / "bad.jsonl"
            bad_jsonl.write_text("{not-json\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                cl.parse_playtest_jsonl(bad_jsonl)

            # 7. Summed case time > 110% of W18 4600.404s fails (while <= 110% passes).
            w18_time_base_j, w18_time_base_jl = _write_full_playtest_fixture(
                tdir, "w18_4600", [("cs:0001", "compute", "EXACT", 4600404)]
            )
            cand_ok_j, cand_ok_jl = _write_full_playtest_fixture(
                tdir, "cand_5060_ok", [("cs:0001", "compute", "EXACT", 5060444)]
            )
            cand_bad_j, cand_bad_jl = _write_full_playtest_fixture(
                tdir, "cand_5060_bad", [("cs:0001", "compute", "EXACT", 5060445)]
            )
            chk_time_ok = cl.evaluate_full_playtest_against_baseline(
                json.loads(cand_ok_j.read_text(encoding="utf-8")),
                cand_ok_jl,
                baseline_json_path=w18_time_base_j,
                baseline_jsonl_path=w18_time_base_jl,
                candidate_host_loads=[{"load_avg_1m": 4.0, "cpu_count": 24}],
            )
            self.assertTrue(chk_time_ok["passed"])
            self.assertFalse(chk_time_ok["duration_regressed"])

            chk_time_bad = cl.evaluate_full_playtest_against_baseline(
                json.loads(cand_bad_j.read_text(encoding="utf-8")),
                cand_bad_jl,
                baseline_json_path=w18_time_base_j,
                baseline_jsonl_path=w18_time_base_jl,
                candidate_host_loads=[{"load_avg_1m": 4.0, "cpu_count": 24}],
            )
            self.assertFalse(chk_time_bad["passed"])
            self.assertTrue(chk_time_bad["duration_regressed"])
            self.assertEqual(chk_time_bad["baseline_summed_duration_s"], 4600.404)
            self.assertEqual(chk_time_bad["candidate_summed_duration_s"], 5060.445)

    def test_fast_playtest_and_diff_suites_enforce_strict_zero_divergent_unstable_failed(self):
        base = _base_entry(cert_id="fast-base")
        for field in ("divergent", "unstable", "failed"):
            fast_entry = cl.canonicalize_entry({
                "cert_id": f"fast-{field}",
                "verdict": "certified",
                "host_load": {"load_avg_1m": 4.0, "cpu_count": 24},
                "timings": {
                    "playtest_replay_fast_15@rtx4090+radv": {
                        "duration_s": 30.0,
                        "load_avg_1m": 4.0,
                        "cpu_count": 24,
                    }
                },
                "playtest_replay": {
                    "mode": "fast",
                    "total_pipelines": 15,
                    "admitted": 15,
                    "exact": 14,
                    "divergent": 1 if field == "divergent" else 0,
                    "unstable": 1 if field == "unstable" else 0,
                    "failed": 1 if field == "failed" else 0,
                },
            })
            self.assertIn(f"playtest_replay.{field}", {r.metric for r in cl.evaluate_absolute_failures(fast_entry)})
            self.assertIn(f"playtest_replay.{field}", {r.metric for r in cl.evaluate_diff(base, fast_entry).regressions})

        # veprof_replay_diff and DiffSweepReport also strictly fail on divergent > 0 or failed > 0.
        for field in ("divergent", "failed"):
            diff_entry = _base_entry(cert_id=f"diff-{field}")
            diff_entry["suites"]["veprof_replay_diff"][field] = 1
            self.assertIn(
                f"suites.veprof_replay_diff.{field}",
                {r.metric for r in cl.evaluate_absolute_failures(diff_entry)},
            )
            self.assertIn(
                f"suites.veprof_replay_diff.{field}",
                {r.metric for r in cl.evaluate_diff(base, diff_entry).regressions},
            )

        diff_report_pr = cl.parse_playtest_replay({
            "schema_version": 1,
            "report_kind": "diff",
            "executed_cases": 7,
            "exact_match_cases": 6,
            "within_tolerance_cases": 0,
            "divergent_cases": 1,
            "failed_cases": 0,
            "translation_hard_failures": [],
            "pinned_inputs": True,
            "only_filters": [],
            "cert_verdict_failures": [],
            "cases": [],
        })
        self.assertEqual(diff_report_pr["mode"], "diff")
        diff_report_entry = cl.canonicalize_entry({
            "cert_id": "diff-report-div",
            "verdict": "certified",
            "playtest_replay": diff_report_pr,
        })
        self.assertIn("playtest_replay.divergent", {r.metric for r in cl.evaluate_absolute_failures(diff_report_entry)})
        self.assertIn("playtest_replay.divergent", {r.metric for r in cl.evaluate_diff(base, diff_report_entry).regressions})

    def test_filtered_exec_stats_rejected_and_population_mismatch_regresses(self) -> None:
        # Filtered exec_stats report MUST be refused by parse_gpu_exec_stats.
        with self.assertRaises(ValueError):
            cl.parse_gpu_exec_stats({
                "pipeline_count": 1,
                "cs_count": 0,
                "gfx_count": 1,
                "total_smem_spill_bytes": 0,
                "occupancy_tiers": {"le_64": 1, "le_96": 0, "le_128": 0, "le_168": 0, "gt_168": 0},
                "p95_regs": 64,
                "max_regs": 64,
                "filtered": True,
                "filter_spec": "89a62261",
            })
        with self.assertRaises(ValueError):
            cl.parse_gpu_exec_stats({
                "pipeline_count": 1,
                "total_smem_spill_bytes": 0,
                "filter_spec": "ms.89a62261",
            })

        # Unfiltered census with lower pipeline_count MUST fail population-match gate.
        base = _base_entry(cert_id="base-top200")
        base["gpu_exec_stats"] = cl.parse_gpu_exec_stats({
            "pipeline_count": 200,
            "cs_count": 132,
            "gfx_count": 68,
            "total_smem_spill_bytes": 25760,
            "occupancy_tiers": {"le_64": 111, "le_96": 46, "le_128": 24, "le_168": 44, "gt_168": 39},
            "p95_regs": 255,
            "max_regs": 255,
            "filtered": False,
        })
        subset = _base_entry(cert_id="subset-150")
        subset["gpu_exec_stats"] = cl.parse_gpu_exec_stats({
            "pipeline_count": 150,
            "cs_count": 100,
            "gfx_count": 50,
            "total_smem_spill_bytes": 10000,
            "occupancy_tiers": {"le_64": 100, "le_96": 30, "le_128": 10, "le_168": 10, "gt_168": 0},
            "p95_regs": 168,
            "max_regs": 200,
            "filtered": False,
        })
        regs = {r.metric for r in cl.evaluate_diff(base, subset).regressions}
        self.assertIn("gpu_exec_stats.pipeline_count", regs)

        # CLI regression: intervening certified row WITHOUT gpu_exec_stats (like w19-a-abff647da)
        # must NOT allow an unfiltered VSV_EXEC_STATS_TOP=150 subset to certify against N/A.
        with tempfile.TemporaryDirectory() as td:
            tdir = Path(td)
            ledger = tdir / "ledger.jsonl"
            row_with_census = cl.canonicalize_entry({
                "cert_id": "w19-p0-census",
                "verdict": "certified",
                "host_load": {"load_avg_1m": 4.0, "cpu_count": 24},
                "timings": {
                    "veprof_exec_stats_top200@rtx4090": {
                        "duration_s": 240.0,
                        "load_avg_1m": 4.0,
                        "cpu_count": 24,
                    }
                },
                "gpu_exec_stats": {
                    "pipeline_count": 200,
                    "cs_count": 132,
                    "gfx_count": 68,
                    "total_smem_spill_bytes": 25760,
                    "occupancy_tiers": {"le_64": 111, "le_96": 46, "le_128": 24, "le_168": 44, "gt_168": 39},
                    "p95_regs": 255,
                    "max_regs": 255,
                },
            })
            row_no_census = cl.canonicalize_entry({
                "cert_id": "w19-a-no-census",
                "verdict": "certified",
                "host_load": {"load_avg_1m": 4.0, "cpu_count": 24},
                "timings": {
                    "sources_test@release": {
                        "duration_s": 1.0,
                        "load_avg_1m": 4.0,
                        "cpu_count": 24,
                    }
                },
            })
            cl.write_ledger_atomic(ledger, [row_with_census, row_no_census])
            subset_json = tdir / "subset_150.json"
            subset_json.write_text(json.dumps({
                "pipeline_count": 150,
                "cs_count": 100,
                "gfx_count": 50,
                "total_smem_spill_bytes": 10000,
                "occupancy_tiers": {"le_64": 100, "le_96": 30, "le_128": 10, "le_168": 10, "gt_168": 0},
                "p95_regs": 168,
                "max_regs": 200,
                "filtered": False,
                "requested_top_n": 150,
            }), encoding="utf-8")

            rc_rec, out_rec, err_rec = _run_cli(
                "record",
                "--ledger", str(ledger),
                "--cert-id", "w19-c-subset-150",
                "--verdict", "certified",
                "--base-certified",
                "--load-avg", "4.0",
                "--cpu-count", "24",
                "--timing", "veprof_exec_stats_top200@rtx4090=230.0",
                "--gpu-exec-stats-json", str(subset_json),
            )
            self.assertEqual(rc_rec, 1, f"expected subset 150 to fail certification: {out_rec}{err_rec}")
            self.assertIn("gpu_exec_stats.pipeline_count", out_rec)
            self.assertEqual(cl.read_ledger(ledger)[-1]["verdict"], "failed")

            rc_diff, out_diff, err_diff = _run_cli(
                "diff",
                "--ledger", str(ledger),
                "--base-certified",
                "--fail-on-regression",
            )
            self.assertEqual(rc_diff, 1, f"expected diff --base-certified to fail on 200->150: {out_diff}{err_diff}")
            self.assertIn("gpu_exec_stats.pipeline_count", out_diff)

    def test_playtest_aggregate_pass_equivalence_accepts_exact_to_order_or_tolerated(self) -> None:
        base = _base_entry(cert_id="base-full")
        base["playtest_replay"] = {
            "mode": "full_playtest",
            "total_pipelines": 2083,
            "admitted": 2083,
            "exact": 1731,
            "order_only": 142,
            "tolerated": 119,
            "divergent": 74,
            "unstable": 7,
            "loop_cap": 0,
            "gpu_hang": 10,
            "failed": 0,
            "unadmitted": 0,
            "missing": 0,
        }
        head = _base_entry(cert_id="head-full")
        head["playtest_replay"] = {
            **base["playtest_replay"],
            "exact": 1729,
            "order_only": 143,
            "tolerated": 120,
        }
        self.assertTrue(cl._is_full_playtest_section(base["playtest_replay"]))
        self.assertTrue(cl._is_full_playtest_section(head["playtest_replay"]))
        # Total PASS-equivalent (1729+143+120 == 1992 == 1731+142+119) is unchanged -> no regression.
        regs = {r.metric for r in cl.evaluate_diff(base, head).regressions}
        self.assertNotIn("playtest_replay.exact", regs)
        self.assertNotIn("playtest_replay.passed_equiv", regs)

        # Dropping PASS-equivalent count (e.g. exact - 1 without compensating order_only/tolerated) MUST regress.
        bad = _base_entry(cert_id="bad-full")
        bad["playtest_replay"] = {**base["playtest_replay"], "exact": 1730}
        bad_regs = {r.metric for r in cl.evaluate_diff(base, bad).regressions}
        self.assertIn("playtest_replay.passed_equiv", bad_regs)


if __name__ == "__main__":
    unittest.main()
