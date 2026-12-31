#!/usr/bin/env python3
"""Automated per-cert metrics ledger and regression detector."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
from fractions import Fraction
import json
import math
import os
from pathlib import Path
import re
import sys
import tempfile
from typing import Any

from cert_ledger_evidence import (
    NO_METRICS_FLAG,
    STATUS_WARNING,
    UNIT_SUITE_NAMES,
    compare_skipped,
    format_skipped,
    is_certified_without_metrics,
    no_metrics_warning,
    require_certifiable,
)
from cert_ledger_fields import (
    _opt_bool,
    _opt_int,
    _opt_nonneg_int,
    _opt_nonneg_num,
    _opt_num,
    _opt_str,
)
from cert_ledger_load import (
    _exact_effective_duration,
    canonicalize_host_load,
    effective_duration_s,
    format_host_load,
    has_valid_host_load,
    load_factor,
    raw_gating_note,
    require_valid_host_load,
    unused_load_note,
)
from cert_ledger_run import RUN_RULES, RunLoads, observe_run

SCHEMA_VERSION = 1
DEFAULT_LEDGER_PATH = Path("docs/benchmarks/cert-ledger.jsonl")
VALID_VERDICTS = ("certified", "failed", "visual_regression_open", "historical")

STATUS_OK = "OK"
STATUS_IMPROVED = "IMPROVED"
STATUS_REGRESSED = "REGRESSED"
STATUS_REGRESSED_DURATION = "REGRESSED (>110%)"
STATUS_REGRESSED_NO_PREDECESSOR = "REGRESSED (no comparable predecessor)"
STATUS_UNVERIFIABLE = "REGRESSED (unverifiable)"
STATUS_BOOTSTRAP = "BOOTSTRAP"
STATUS_INFO_LEGACY_LOAD = "INFO (legacy null load)"
STATUS_INFO_PROFILE_MISMATCH = "INFO (profile mismatch)"
STATUS_NA = "N/A"

REL_EPS = 1e-9
DURATION_REGRESSION_RATIO = Fraction(11, 10)
DURATION_IMPROVEMENT_RATIO = Fraction(9, 10)

DEFAULT_W18_PLAYTEST_JSON = Path("/opt/vesuvite-lab/target/logs/w18-cert-playtest-2083.json")
DEFAULT_W18_PLAYTEST_JSONL = Path("/opt/vesuvite-lab/target/logs/w18-cert-playtest-2083.jsonl")
W18_FULL_REPLAY_SUMMED_CASE_DURATION_S = 4600.404
DEFAULT_W18_FULL_REPLAY_HOST_LOAD: dict[str, Any] = {"load_avg_1m": 3.13, "cpu_count": 24}

_NO_LOAD: dict[str, Any] = {"load_avg_1m": 0.0, "cpu_count": 1}
W18_TIMING_REASON = "summed case duration"
BAD_PLAYTEST_TIMING_FLAG = "⚠ PLAYTEST TIMING NOT PROVEN"

PLAYTEST_REPLAY_MODES = ("full_playtest", "diff", "fast")
PLAYTEST_VERDICT_PASS_STATES: frozenset[str] = frozenset({
    "EXACT",
    "ORDER_ONLY",
    "VENDOR_FP_TOLERATED",
})
PLAYTEST_VERDICT_BAD_STATES: frozenset[str] = frozenset({
    "DIVERGENT",
    "UNSTABLE",
    "LOOP_CAP",
    "GPU_HANG",
    "FAILED",
})
PLAYTEST_KNOWN_VERDICTS: frozenset[str] = PLAYTEST_VERDICT_PASS_STATES | PLAYTEST_VERDICT_BAD_STATES

CENSUS_ONLY_KEYS = (
    "acceptance_summary",
    "acceptance_errors",
    "diff_summary",
    "diff_hard_failures",
    "unsupported_read_split",
)
DIFF_REPORT_INDICATORS = (
    "admission_summary",
    "executed_cases",
    "exact_match_cases",
    "within_tolerance_cases",
    "divergent_cases",
    "failed_cases",
    "translation_hard_failures",
    "shader_catalog_sha256",
    "pipeline_catalog_sha256",
    "float_contracts",
    "captures",
    "cases",
    "pinned_inputs",
    "only_filters",
    "cert_verdict_failures",
)
DIFF_REQUIRED_EXECUTED_FIELDS = (
    "executed_cases",
    "exact_match_cases",
    "within_tolerance_cases",
    "divergent_cases",
    "failed_cases",
)

TIMING_KEY_RE = re.compile(r"^[^\s@]+@[^\s@]+$")
PROFILE_NAME_RE = re.compile(r"^[^\s@]+$")
ISA_MATRIX_FIELDS = (
    "strict_passed",
    "strict_total",
    "strict_duration_s",
    "nvobs_passed",
    "nvobs_total",
    "nvobs_duration_s",
)
CORPUS_GATE_FIELDS = (
    "translated",
    "total",
    "refused",
    "panics",
    "faulted",
    "invalid",
    "gate_passed",
    "decompile_p50_ms",
    "decompile_p95_ms",
    "decompile_p99_ms",
    "decompile_max_ms",
    "wall_s",
)
UNIT_SUITE_FIELDS = ("passed", "failed", "skipped", "duration_s")
REPLAY_DIFF_SUITE_FIELDS = ("admitted", "exact", "within_tol", "divergent", "failed", "duration_s")
PLAYTEST_REPLAY_FIELDS = (
    "mode",
    "veprof_name",
    "total",
    "total_pipelines",
    "admitted",
    "exact",
    "order_only",
    "tolerated",
    "vendor_fp_tolerated",
    "divergent",
    "unstable",
    "loop_cap",
    "failed",
    "gpu_hang",
    "unadmitted",
    "missing",
    "duration_s",
    "summed_case_duration_s",
)
PLAYTEST_BY_KIND_FIELDS = ("cs", "vs_ps", "ms_ps", "ms_depth", "vs_depth", "replacements")
NV_SHADER_FIELDS = (
    "regs",
    "occupancy_pct",
    "smem_spill_bytes",
    "nvvm_ms",
    "spv_words",
    "phis",
    "barriers",
)
LIVE_VEPROF_FIELDS = (
    "veprof_name",
    "steady_fps",
    "frame_p50_ms",
    "frame_p95_ms",
    "low_1pct_fps",
    "prep_p50_ms",
    "lto_swapped",
    "pbin_misses",
    "vram_peak_mib",
)
VVL_SYNCVAL_FIELDS = ("hazards", "warnings", "duration_s")
GPU_EXEC_STATS_FIELDS = (
    "pipeline_count",
    "cs_count",
    "gfx_count",
    "total_smem_spill_bytes",
    "p95_regs",
    "max_regs",
)
OCCUPANCY_TIER_FIELDS = ("le_64", "le_96", "le_128", "le_168", "gt_168")

STAGE_COMBO_TO_KIND = {
    "cs": "cs",
    "compute": "cs",
    "vs_ps": "vs_ps",
    "vertex_pixel": "vs_ps",
    "ms_ps": "ms_ps",
    "mesh_pixel": "ms_ps",
    "ms_depth": "ms_depth",
    "mesh_only": "ms_depth",
    "mesh_depth_only": "ms_depth",
    "vs_depth": "vs_depth",
    "vertex_only": "vs_depth",
    "vertex_depth_only": "vs_depth",
    "replacements": "replacements",
    "replacement": "replacements",
    "replace_compute": "replacements",
    "replace_pixel": "replacements",
}

ADA_SM89_OCCUPANCY_TIERS: tuple[tuple[int, float], ...] = (
    (64, 100.0),
    (80, 75.0),
    (96, 66.7),
    (128, 50.0),
    (168, 33.3),
    (255, 16.7),
)


def ada_sm89_occupancy_pct(regs: int | None) -> float | None:
    """Return Ada SM 8.9 register-limited warp occupancy percentage for a register count."""
    if regs is None:
        return None
    if isinstance(regs, bool) or not isinstance(regs, int):
        raise ValueError(f"regs must be an integer, got {regs!r}")
    if regs < 0:
        raise ValueError(f"regs must be non-negative, got {regs}")
    for limit, pct in ADA_SM89_OCCUPANCY_TIERS:
        if regs <= limit:
            return pct
    return 0.0


def _all_none(mapping: dict[str, Any]) -> bool:
    return all(v is None for v in mapping.values())


def _canonicalize_flat(raw: Any, fields: tuple[str, ...], validators: dict[str, Any], group: str) -> dict[str, Any] | None:
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise ValueError(f"{group}: expected object or null")
    out: dict[str, Any] = {}
    for k in fields:
        out[k] = validators[k](raw.get(k), f"{group}.{k}")
    return None if _all_none(out) else out


def _validate_timing_key(key: Any) -> str:
    if not isinstance(key, str) or not TIMING_KEY_RE.fullmatch(key):
        raise ValueError(f"timings key must match '<suite>@<profile>' with no whitespace, got {key!r}")
    return key


def _canonicalize_timings(raw: Any) -> dict[str, dict[str, Any]] | None:
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise ValueError("timings: expected object or null")
    if not raw:
        return None
    cleaned: dict[str, dict[str, Any]] = {}
    for key in sorted(raw.keys()):
        canon_key = _validate_timing_key(key)
        val = raw[key]
        if not isinstance(val, dict):
            raise ValueError(f"timings.{canon_key}: expected object")
        dur = _opt_nonneg_num(val.get("duration_s"), f"timings.{canon_key}.duration_s")
        if dur is None:
            raise ValueError(f"timings.{canon_key}.duration_s: required non-null non-negative number")
        load = require_valid_host_load(val, f"timings.{canon_key}")
        cleaned[canon_key] = {"duration_s": float(dur), **load}
    return cleaned


def _canonicalize_suites(raw: Any) -> dict[str, Any] | None:
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise ValueError("suites: expected object or null")
    out: dict[str, Any] = {}
    for name in UNIT_SUITE_NAMES:
        out[name] = _canonicalize_flat(
            raw.get(name),
            UNIT_SUITE_FIELDS,
            {"passed": _opt_int, "failed": _opt_int, "skipped": _opt_nonneg_int, "duration_s": _opt_nonneg_num},
            f"suites.{name}",
        )
    out["veprof_replay_diff"] = _canonicalize_flat(
        raw.get("veprof_replay_diff"),
        REPLAY_DIFF_SUITE_FIELDS,
        {
            "admitted": _opt_int,
            "exact": _opt_int,
            "within_tol": _opt_int,
            "divergent": _opt_int,
            "failed": _opt_int,
            "duration_s": _opt_nonneg_num,
        },
        "suites.veprof_replay_diff",
    )
    return None if _all_none(out) else out


def _opt_str_list(val: Any, field: str) -> list[str] | None:
    if val is None:
        return None
    if not isinstance(val, list) or not all(isinstance(item, str) for item in val):
        raise ValueError(f"{field}: expected list of strings or null")
    return list(val)


def _canonicalize_w18_baseline_check(raw: Any) -> dict[str, Any] | None:
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise ValueError("playtest_replay.w18_baseline_check: expected object or null")
    out: dict[str, Any] = {
        "baseline_json": _opt_str(raw.get("baseline_json"), "playtest_replay.w18_baseline_check.baseline_json"),
        "baseline_jsonl": _opt_str(raw.get("baseline_jsonl"), "playtest_replay.w18_baseline_check.baseline_jsonl"),
        "candidate_jsonl": _opt_str(raw.get("candidate_jsonl"), "playtest_replay.w18_baseline_check.candidate_jsonl"),
        "jsonl_present": _opt_bool(raw.get("jsonl_present"), "playtest_replay.w18_baseline_check.jsonl_present"),
        "passed": _opt_bool(raw.get("passed"), "playtest_replay.w18_baseline_check.passed"),
        "baseline_cases": _opt_nonneg_int(raw.get("baseline_cases"), "playtest_replay.w18_baseline_check.baseline_cases"),
        "candidate_cases": _opt_nonneg_int(raw.get("candidate_cases"), "playtest_replay.w18_baseline_check.candidate_cases"),
        "missing_ids_count": _opt_nonneg_int(
            raw.get("missing_ids_count"), "playtest_replay.w18_baseline_check.missing_ids_count"
        ),
        "missing_ids_sample": _opt_str_list(
            raw.get("missing_ids_sample"), "playtest_replay.w18_baseline_check.missing_ids_sample"
        ),
        "regressed_ids_count": _opt_nonneg_int(
            raw.get("regressed_ids_count"), "playtest_replay.w18_baseline_check.regressed_ids_count"
        ),
        "regressed_cases_sample": _opt_str_list(
            raw.get("regressed_cases_sample"), "playtest_replay.w18_baseline_check.regressed_cases_sample"
        ),
        "improved_ids_count": _opt_nonneg_int(
            raw.get("improved_ids_count"), "playtest_replay.w18_baseline_check.improved_ids_count"
        ),
        "failed_count": _opt_nonneg_int(raw.get("failed_count"), "playtest_replay.w18_baseline_check.failed_count"),
        "aggregate_regressions": _opt_str_list(
            raw.get("aggregate_regressions"), "playtest_replay.w18_baseline_check.aggregate_regressions"
        ),
        "baseline_summed_duration_s": _opt_nonneg_num(
            raw.get("baseline_summed_duration_s"), "playtest_replay.w18_baseline_check.baseline_summed_duration_s"
        ),
        "candidate_summed_duration_s": _opt_nonneg_num(
            raw.get("candidate_summed_duration_s"), "playtest_replay.w18_baseline_check.candidate_summed_duration_s"
        ),
        "duration_ratio_pct": _opt_nonneg_num(
            raw.get("duration_ratio_pct"), "playtest_replay.w18_baseline_check.duration_ratio_pct"
        ),
        "duration_regressed": _opt_bool(
            raw.get("duration_regressed"), "playtest_replay.w18_baseline_check.duration_regressed"
        ),
        "failure_reasons": _opt_str_list(
            raw.get("failure_reasons"), "playtest_replay.w18_baseline_check.failure_reasons"
        ),
        "candidate_load": (
            require_valid_host_load(raw["candidate_load"], "playtest_replay.w18_baseline_check.candidate_load")
            if raw.get("candidate_load") is not None
            else None
        ),
    }
    return None if _all_none(out) else out


def _canonicalize_playtest_replay(raw: Any) -> dict[str, Any] | None:
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise ValueError("playtest_replay: expected object or null")
    out: dict[str, Any] = {}
    for k in PLAYTEST_REPLAY_FIELDS:
        if k in ("veprof_name", "mode"):
            validator = _opt_str
        elif k in ("duration_s", "summed_case_duration_s"):
            validator = _opt_nonneg_num
        elif k in ("total", "vendor_fp_tolerated", "loop_cap", "gpu_hang", "missing"):
            validator = _opt_nonneg_int
        else:
            validator = _opt_int
        out[k] = validator(raw.get(k), f"playtest_replay.{k}")
    if out["mode"] is not None and out["mode"] not in PLAYTEST_REPLAY_MODES:
        raise ValueError(
            f"playtest_replay.mode must be one of {', '.join(PLAYTEST_REPLAY_MODES)}, got {out['mode']!r}"
        )
    out["by_kind"] = _canonicalize_flat(
        raw.get("by_kind"),
        PLAYTEST_BY_KIND_FIELDS,
        {k: _opt_int for k in PLAYTEST_BY_KIND_FIELDS},
        "playtest_replay.by_kind",
    )
    out["w18_baseline_check"] = _canonicalize_w18_baseline_check(raw.get("w18_baseline_check"))
    return None if _all_none(out) else out


def _canonicalize_nv_compile_bench(raw: Any) -> dict[str, Any] | None:
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise ValueError("nv_compile_bench: expected object or null")
    shaders_raw = raw.get("shaders")
    shaders_out: dict[str, dict[str, Any]] | None = None
    if shaders_raw is not None:
        if not isinstance(shaders_raw, dict):
            raise ValueError("nv_compile_bench.shaders: expected object or null")
        cleaned: dict[str, dict[str, Any]] = {}
        for sh_hash in sorted(shaders_raw.keys()):
            sraw = shaders_raw[sh_hash]
            if not isinstance(sraw, dict):
                raise ValueError(f"nv_compile_bench.shaders.{sh_hash}: expected object")
            regs = _opt_int(sraw.get("regs"), f"nv_compile_bench.shaders.{sh_hash}.regs")
            occ = _opt_num(sraw.get("occupancy_pct"), f"nv_compile_bench.shaders.{sh_hash}.occupancy_pct")
            if occ is None and regs is not None:
                occ = ada_sm89_occupancy_pct(regs)
            entry = {
                "regs": regs,
                "occupancy_pct": occ,
                "smem_spill_bytes": _opt_int(
                    sraw.get("smem_spill_bytes"), f"nv_compile_bench.shaders.{sh_hash}.smem_spill_bytes"
                ),
                "nvvm_ms": _opt_num(sraw.get("nvvm_ms"), f"nv_compile_bench.shaders.{sh_hash}.nvvm_ms"),
                "spv_words": _opt_int(sraw.get("spv_words"), f"nv_compile_bench.shaders.{sh_hash}.spv_words"),
                "phis": _opt_int(sraw.get("phis"), f"nv_compile_bench.shaders.{sh_hash}.phis"),
                "barriers": _opt_int(sraw.get("barriers"), f"nv_compile_bench.shaders.{sh_hash}.barriers"),
            }
            if not _all_none(entry):
                cleaned[str(sh_hash)] = entry
        shaders_out = cleaned if cleaned else None

    total_nvvm_s = _opt_num(raw.get("total_nvvm_s"), "nv_compile_bench.total_nvvm_s")
    total_spill = _opt_int(raw.get("total_smem_spill_bytes"), "nv_compile_bench.total_smem_spill_bytes")
    max_regs = _opt_int(raw.get("max_regs"), "nv_compile_bench.max_regs")

    # Derive aggregates only when all recorded shaders supply the underlying metric.
    if shaders_out:
        vals = list(shaders_out.values())
        if total_nvvm_s is None and all(s["nvvm_ms"] is not None for s in vals):
            total_nvvm_s = round(sum(float(s["nvvm_ms"]) for s in vals) / 1000.0, 4)
        if total_spill is None and all(s["smem_spill_bytes"] is not None for s in vals):
            total_spill = sum(int(s["smem_spill_bytes"]) for s in vals)
        if max_regs is None:
            reg_vals = [int(s["regs"]) for s in vals if s["regs"] is not None]
            if reg_vals:
                max_regs = max(reg_vals)

    out = {
        "total_nvvm_s": total_nvvm_s,
        "total_smem_spill_bytes": total_spill,
        "max_regs": max_regs,
        "shaders": shaders_out,
    }
    return None if _all_none(out) else out


def _canonicalize_vvl_syncval(raw: Any) -> dict[str, Any] | None:
    return _canonicalize_flat(
        raw,
        VVL_SYNCVAL_FIELDS,
        {"hazards": _opt_int, "warnings": _opt_int, "duration_s": _opt_nonneg_num},
        "vvl_syncval",
    )


def _canonicalize_gpu_exec_stats(raw: Any) -> dict[str, Any] | None:
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise ValueError("gpu_exec_stats: expected object or null")
    out: dict[str, Any] = {
        "pipeline_count": _opt_int(raw.get("pipeline_count"), "gpu_exec_stats.pipeline_count"),
        "cs_count": _opt_int(raw.get("cs_count"), "gpu_exec_stats.cs_count"),
        "gfx_count": _opt_int(raw.get("gfx_count"), "gpu_exec_stats.gfx_count"),
        "total_smem_spill_bytes": _opt_int(
            raw.get("total_smem_spill_bytes"), "gpu_exec_stats.total_smem_spill_bytes"
        ),
        "occupancy_tiers": _canonicalize_flat(
            raw.get("occupancy_tiers"),
            OCCUPANCY_TIER_FIELDS,
            {k: _opt_int for k in OCCUPANCY_TIER_FIELDS},
            "gpu_exec_stats.occupancy_tiers",
        ),
        "p95_regs": _opt_int(raw.get("p95_regs"), "gpu_exec_stats.p95_regs"),
        "max_regs": _opt_int(raw.get("max_regs"), "gpu_exec_stats.max_regs"),
    }
    return None if _all_none(out) else out


def canonicalize_entry(raw: dict[str, Any]) -> dict[str, Any]:
    """Validate and return a canonical schema_version=1 ledger entry."""
    if not isinstance(raw, dict):
        raise ValueError("ledger entry must be a JSON object")
    schema_version = raw.get("schema_version", SCHEMA_VERSION)
    if schema_version != SCHEMA_VERSION:
        raise ValueError(f"unsupported schema_version={schema_version!r} (expected {SCHEMA_VERSION})")
    cert_id = _opt_str(raw.get("cert_id"), "cert_id")
    if not cert_id or not cert_id.strip():
        raise ValueError("cert_id is required and must be non-empty")
    verdict = _opt_str(raw.get("verdict"), "verdict")
    if verdict not in VALID_VERDICTS:
        raise ValueError(f"verdict must be one of {', '.join(VALID_VERDICTS)}, got {verdict!r}")
    timestamp_utc = _opt_str(raw.get("timestamp_utc"), "timestamp_utc")
    if not timestamp_utc:
        timestamp_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    return {
        "schema_version": SCHEMA_VERSION,
        "cert_id": cert_id.strip(),
        "commit_sha": _opt_str(raw.get("commit_sha"), "commit_sha"),
        "timestamp_utc": timestamp_utc,
        "gpu": _opt_str(raw.get("gpu"), "gpu"),
        "driver": _opt_str(raw.get("driver"), "driver"),
        "verdict": verdict,
        "notes": _opt_str(raw.get("notes"), "notes"),
        "host_load": canonicalize_host_load(raw.get("host_load")),
        "timings": _canonicalize_timings(raw.get("timings")),
        "isa_matrix": _canonicalize_flat(
            raw.get("isa_matrix"),
            ISA_MATRIX_FIELDS,
            {
                "strict_passed": _opt_int,
                "strict_total": _opt_int,
                "strict_duration_s": _opt_nonneg_num,
                "nvobs_passed": _opt_int,
                "nvobs_total": _opt_int,
                "nvobs_duration_s": _opt_nonneg_num,
            },
            "isa_matrix",
        ),
        "corpus_gate": _canonicalize_flat(
            raw.get("corpus_gate"),
            CORPUS_GATE_FIELDS,
            {
                "translated": _opt_int,
                "total": _opt_int,
                "refused": _opt_int,
                "panics": _opt_int,
                "faulted": _opt_nonneg_int,
                "invalid": _opt_nonneg_int,
                "gate_passed": _opt_bool,
                "decompile_p50_ms": _opt_num,
                "decompile_p95_ms": _opt_num,
                "decompile_p99_ms": _opt_num,
                "decompile_max_ms": _opt_num,
                "wall_s": _opt_num,
            },
            "corpus_gate",
        ),
        "suites": _canonicalize_suites(raw.get("suites")),
        "playtest_replay": _canonicalize_playtest_replay(raw.get("playtest_replay")),
        "nv_compile_bench": _canonicalize_nv_compile_bench(raw.get("nv_compile_bench")),
        "live_veprof": _canonicalize_flat(
            raw.get("live_veprof"),
            LIVE_VEPROF_FIELDS,
            {
                "veprof_name": _opt_str,
                "steady_fps": _opt_num,
                "frame_p50_ms": _opt_num,
                "frame_p95_ms": _opt_num,
                "low_1pct_fps": _opt_num,
                "prep_p50_ms": _opt_num,
                "lto_swapped": _opt_int,
                "pbin_misses": _opt_int,
                "vram_peak_mib": _opt_num,
            },
            "live_veprof",
        ),
        "vvl_syncval": _canonicalize_vvl_syncval(raw.get("vvl_syncval")),
        "gpu_exec_stats": _canonicalize_gpu_exec_stats(raw.get("gpu_exec_stats")),
    }


def deep_merge_non_null(base: dict[str, Any], overlay: dict[str, Any]) -> dict[str, Any]:
    """Deep-merge dictionaries so non-null overlay values enrich rather than erase base values."""
    out = dict(base)
    for k, v in overlay.items():
        if v is None:
            if k not in out:
                out[k] = None
        elif isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge_non_null(out[k], v)
        else:
            out[k] = v
    return out


def read_ledger(path: Path) -> list[dict[str, Any]]:
    """Read and validate all canonical entries from a JSONL ledger file."""
    if not path.exists():
        return []
    entries: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for lineno, raw_line in enumerate(fh, start=1):
            line = raw_line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                entries.append(canonicalize_entry(obj))
            except (json.JSONDecodeError, ValueError) as exc:
                raise ValueError(f"{path}:{lineno}: invalid ledger entry: {exc}") from exc
    return entries


def _entry_line(entry: dict[str, Any]) -> str:
    return json.dumps(entry, separators=(",", ":"))


def write_ledger_atomic(path: Path, entries: list[dict[str, Any]]) -> None:
    """Atomically rewrite the full JSONL ledger file."""
    _write_lines_atomic(path, [_entry_line(entry) for entry in entries])


def replace_ledger_entry(path: Path, idx: int, entry: dict[str, Any]) -> None:
    """Atomically replace the entry at idx and keep every other row byte for byte."""
    lines = [line for line in path.read_text(encoding="utf-8").split("\n") if line.strip()]
    lines[idx] = _entry_line(entry)
    _write_lines_atomic(path, lines)


def _write_lines_atomic(path: Path, lines: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            for line in lines:
                fh.write(line + "\n")
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def append_ledger_entry(path: Path, entry: dict[str, Any]) -> None:
    """Append one canonical JSON line to the ledger file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    needs_leading_newline = False
    if path.exists() and path.stat().st_size > 0:
        with path.open("rb") as fh:
            fh.seek(-1, os.SEEK_END)
            needs_leading_newline = fh.read(1) != b"\n"
    with path.open("a", encoding="utf-8") as fh:
        if needs_leading_newline:
            fh.write("\n")
        fh.write(_entry_line(entry) + "\n")
        fh.flush()
        os.fsync(fh.fileno())


def _parse_num_commas(raw: str) -> int | float:
    cleaned = raw.replace(",", "")
    if "." in cleaned:
        val = float(cleaned)
        return int(val) if val.is_integer() else val
    return int(cleaned)


def parse_veprof_summary(text: str) -> tuple[dict[str, Any], dict[str, str]]:
    """Parse `vesuvite prof summary` stdout text into (live_veprof, metadata_hints)."""
    meta: dict[str, str] = {}
    gpu_match = re.search(r"^GPU:\s+(.+?)\s{2,}Driver:\s+(\S+)", text, re.MULTILINE)
    if gpu_match:
        gpu_val = gpu_match.group(1).strip()
        drv_val = gpu_match.group(2).strip()
        if gpu_val and gpu_val not in ("—", "-"):
            meta["gpu"] = gpu_val
        if drv_val and drv_val not in ("—", "-"):
            meta["driver"] = drv_val

    sections: dict[str, str] = {}
    section_re = re.compile(r"^---\s+(.+?)\s+---\s*$", re.MULTILINE)
    matches = list(section_re.finditer(text))
    for i, m in enumerate(matches):
        start = m.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        sections[m.group(1).strip()] = text[start:end]

    frame_section: str | None = None
    for prefix in ("Steady-Tail", "Window", "Whole-3D"):
        for title, body in sections.items():
            if title.startswith(prefix):
                frame_section = body
                break
        if frame_section is not None:
            break
    if frame_section is None:
        frame_section = text

    live: dict[str, Any] = {k: None for k in LIVE_VEPROF_FIELDS}

    veprof_match = re.search(r"(?:Capture|File|veprof)\s*[:=]\s*(\S+\.veprof)\b", text, re.IGNORECASE)
    if not veprof_match:
        veprof_match = re.search(r"\b([\w./-]*vesuvite-[\w.-]+\.veprof)\b", text)
    if veprof_match:
        live["veprof_name"] = Path(veprof_match.group(1)).name

    fps_match = re.search(r"FPS:\s+([0-9]+(?:\.[0-9]+)?)(?:.*?1%\s+low:\s+([0-9]+(?:\.[0-9]+)?))?", frame_section)
    if fps_match:
        live["steady_fps"] = float(fps_match.group(1))
        if fps_match.group(2) is not None:
            live["low_1pct_fps"] = float(fps_match.group(2))

    frame_ms_match = re.search(
        r"frame_ms:\s+p50=([0-9]+(?:\.[0-9]+)?)\s+p95=([0-9]+(?:\.[0-9]+)?)", frame_section
    )
    if frame_ms_match:
        live["frame_p50_ms"] = float(frame_ms_match.group(1))
        live["frame_p95_ms"] = float(frame_ms_match.group(2))

    prep_ms_match = re.search(r"prep_ms:\s+p50=([0-9]+(?:\.[0-9]+)?)", frame_section)
    if prep_ms_match:
        live["prep_p50_ms"] = float(prep_ms_match.group(1))

    mem_section = next((b for t, b in sections.items() if t.startswith("Memory")), text)
    vram_match = re.search(r"VRAM:\s+peak\s+([0-9,]+(?:\.[0-9]+)?)\s*MiB", mem_section)
    if vram_match:
        live["vram_peak_mib"] = _parse_num_commas(vram_match.group(1))

    sub_section = next((b for t, b in sections.items() if t.startswith("Subsystems")), text)
    lto_match = re.search(r"LTO:[^\n]*\bswapped=(\d+)", sub_section)
    if lto_match:
        live["lto_swapped"] = int(lto_match.group(1))

    pbin_match = re.search(r"\bpbin_misses\s*[:=]\s*(\d+)", text)
    if not pbin_match:
        pbin_match = re.search(r"\bpbin\b[^\n]*\bmisses\s*[:=]\s*(\d+)", text, re.IGNORECASE)
    if pbin_match:
        live["pbin_misses"] = int(pbin_match.group(1))

    if _all_none(live):
        raise ValueError("could not parse any live_veprof metrics from veprof summary file")
    return live, meta


def _extract_shader_hash(path_str: str) -> str:
    name = Path(path_str).name
    hex_match = re.search(r"(?:^|[^0-9a-fA-F])([0-9a-fA-F]{16})(?:[^0-9a-fA-F]|$)", name)
    if hex_match:
        return hex_match.group(1).lower()
    return Path(path_str).stem


def parse_nv_bench(text: str) -> tuple[dict[str, Any], dict[str, str]]:
    """Parse `nv_compute_compile_bench` stdout lines into (nv_compile_bench, metadata_hints)."""
    meta: dict[str, str] = {}
    dev_match = re.search(r"^BENCH_DEVICE\s+(.+?)\s+pipeline_robustness_ssbo2=", text, re.MULTILINE)
    if dev_match:
        meta["gpu"] = dev_match.group(1).strip()

    shaders: dict[str, dict[str, Any]] = {}
    current_hash: str | None = None

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if line.startswith("BENCH "):
            kv = dict(re.findall(r"(\w+)=(\S+)", line[6:]))
            if "path" not in kv and "hash" not in kv:
                continue
            sh_hash = kv.get("hash") or _extract_shader_hash(kv["path"])
            current_hash = sh_hash
            entry: dict[str, Any] = {k: None for k in NV_SHADER_FIELDS}
            if "spv_words" in kv:
                entry["spv_words"] = int(kv["spv_words"])
            elif "spv_bytes" in kv:
                entry["spv_words"] = int(kv["spv_bytes"]) // 4
            if "nvvm_ms" in kv:
                entry["nvvm_ms"] = float(kv["nvvm_ms"])
            elif "wall_ms" in kv:
                entry["nvvm_ms"] = float(kv["wall_ms"])
            if "regs" in kv:
                entry["regs"] = int(kv["regs"])
                entry["occupancy_pct"] = ada_sm89_occupancy_pct(entry["regs"])
            if "smem_spill_bytes" in kv:
                entry["smem_spill_bytes"] = int(kv["smem_spill_bytes"])
            if "phis" in kv:
                entry["phis"] = int(kv["phis"])
            if "barriers" in kv:
                entry["barriers"] = int(kv["barriers"])
            shaders[sh_hash] = entry
        elif line.startswith("BENCH_EXEC ") and current_hash is not None:
            entry = shaders[current_hash]
            for stat_name, stat_val in re.findall(r"\[([^=\]]+)=([^\]]+)\]", line):
                key = stat_name.strip().lower()
                val_s = stat_val.strip()
                if key in ("register count", "registers", "num registers", "vgpr count", "regs"):
                    regs = int(float(val_s))
                    entry["regs"] = regs if entry["regs"] is None else max(entry["regs"], regs)
                    entry["occupancy_pct"] = ada_sm89_occupancy_pct(entry["regs"])
                elif "shared memory" in key:
                    continue
                elif key in (
                    "local memory size",
                    "local memory per thread",
                    "local memory",
                    "spill bytes",
                    "spill size",
                    "stack size",
                    "stack memory size",
                    "smem spill bytes",
                    "smem_spill_bytes",
                ):
                    spill = int(float(val_s))
                    entry["smem_spill_bytes"] = (
                        spill if entry["smem_spill_bytes"] is None else entry["smem_spill_bytes"] + spill
                    )
                elif key in ("phis", "opphi"):
                    entry["phis"] = int(float(val_s))
                elif key in ("barriers", "opcontrolbarrier"):
                    entry["barriers"] = int(float(val_s))

    if not shaders:
        raise ValueError("could not parse any BENCH lines from nv_compute_compile_bench output")
    return {"shaders": shaders}, meta


def _merge_max_latency(out: dict[str, Any], p50: float, p95: float, p99: float, mx: float) -> None:
    for key, val in (
        ("decompile_p50_ms", p50),
        ("decompile_p95_ms", p95),
        ("decompile_p99_ms", p99),
        ("decompile_max_ms", mx),
    ):
        out[key] = val if out[key] is None else max(out[key], val)


def _merge_latency_dict(
    out: dict[str, Any],
    src: dict[str, Any],
    field_prefix: str,
    *,
    allow_prefixed_keys: bool = False,
) -> bool:
    found = False
    for out_key, short_key in (
        ("decompile_p50_ms", "p50_ms"),
        ("decompile_p95_ms", "p95_ms"),
        ("decompile_p99_ms", "p99_ms"),
        ("decompile_max_ms", "max_ms"),
    ):
        raw = _first_present(src, short_key, out_key) if allow_prefixed_keys else src.get(short_key)
        val = _opt_nonneg_num(raw, f"{field_prefix}.{short_key}")
        if val is not None:
            fval = float(val)
            out[out_key] = fval if out[out_key] is None else max(out[out_key], fval)
            found = True
    return found


def parse_corpus_gate(text: str) -> dict[str, Any]:
    """Parse `tools/corpus-gate` stdout (standard, parity, helper-census), parity JSON, or decompile-bench JSON."""
    stripped = text.strip()
    out: dict[str, Any] = {k: None for k in CORPUS_GATE_FIELDS}

    if stripped.startswith("{"):
        data = json.loads(stripped)
        if not isinstance(data, dict):
            raise ValueError("corpus_gate JSON must be an object")

        overall = data.get("overall")
        if overall is not None and not isinstance(overall, dict):
            raise ValueError("corpus_gate.overall: expected object or null")

        sources = [overall, data] if isinstance(overall, dict) else [data]
        raw_panics: int | None = None
        raw_faulted: int | None = None
        raw_invalid: int | None = None
        raw_gate_passed: bool | None = None
        for src in sources:
            if out["total"] is None:
                out["total"] = _opt_int(_first_present(src, "total", "expected"), "corpus_gate.total")
            if out["translated"] is None:
                out["translated"] = _opt_int(_first_present(src, "translated", "compared"), "corpus_gate.translated")
            if out["refused"] is None:
                out["refused"] = _opt_int(src.get("refused"), "corpus_gate.refused")
            if raw_panics is None:
                raw_panics = _opt_nonneg_int(src.get("panics"), "corpus_gate.panics")
            if raw_faulted is None:
                raw_faulted = _opt_nonneg_int(src.get("faulted"), "corpus_gate.faulted")
            if raw_invalid is None:
                raw_invalid = _opt_nonneg_int(src.get("invalid"), "corpus_gate.invalid")
            if raw_gate_passed is None:
                raw_gate_passed = _opt_bool(src.get("gate_passed"), "corpus_gate.gate_passed")
            if out["wall_s"] is None:
                out["wall_s"] = _opt_nonneg_num(
                    _first_present(src, "wall_s", "elapsed_s", "duration_s"), "corpus_gate.wall_s"
                )

        if raw_gate_passed is None:
            status_val = data.get("status")
            if isinstance(status_val, str) and status_val.lower() in ("pass", "fail"):
                raw_gate_passed = status_val.lower() == "pass"

        out["faulted"] = raw_faulted
        out["invalid"] = raw_invalid
        out["gate_passed"] = raw_gate_passed
        if raw_panics is not None:
            out["panics"] = raw_panics
        elif raw_faulted is not None:
            out["panics"] = raw_faulted

        lat_obj = data.get("latency")
        if lat_obj is not None and not isinstance(lat_obj, dict):
            raise ValueError("corpus_gate.latency: expected object or null")
        flat_found_latency = False
        if isinstance(lat_obj, dict):
            _merge_latency_dict(out, lat_obj, "corpus_gate.latency")
        else:
            flat_found_latency = _merge_latency_dict(out, data, "corpus_gate", allow_prefixed_keys=True)

        gates = data.get("gates")
        if gates is not None and not isinstance(gates, list):
            raise ValueError("corpus_gate.gates: expected list or null")
        gates_found_latency = False
        if lat_obj is None:
            for idx, gate in enumerate(gates or []):
                metrics = gate.get("metrics") if isinstance(gate, dict) else None
                lat = metrics.get("translation_latency_ms") if isinstance(metrics, dict) else None
                if isinstance(lat, dict):
                    for wave_name, wave_stats in lat.items():
                        if isinstance(wave_stats, dict):
                            if _merge_latency_dict(out, wave_stats, f"corpus_gate.gates[{idx}].{wave_name}"):
                                gates_found_latency = True

        per_wave_lat = data.get("per_wave_latency")
        if per_wave_lat is not None and not isinstance(per_wave_lat, dict):
            raise ValueError("corpus_gate.per_wave_latency: expected object or null")
        if lat_obj is None and not flat_found_latency and not gates_found_latency and isinstance(per_wave_lat, dict):
            for wave_name, wave_stats in per_wave_lat.items():
                if wave_stats is None:
                    continue
                if not isinstance(wave_stats, dict):
                    raise ValueError(f"corpus_gate.per_wave_latency.{wave_name}: expected object or null")
                _merge_latency_dict(out, wave_stats, f"corpus_gate.per_wave_latency.{wave_name}")

        if _all_none(out):
            raise ValueError("could not parse corpus_gate metrics from JSON file")
        return out

    # Parse per-wave latency lines emitted across check, parity, and helper-census modes.
    lat_re = re.compile(
        r"latency\s+\(n=\d+\):\s+p50=([0-9.]+)ms(?:\s+p90=[0-9.]+ms)?\s+p95=([0-9.]+)ms\s+p99=([0-9.]+)ms\s+max=([0-9.]+)ms"
    )
    for m in lat_re.finditer(text):
        _merge_max_latency(out, float(m.group(1)), float(m.group(2)), float(m.group(3)), float(m.group(4)))

    # Format 1: parity human report (`overall: expected=... compared=... refused=... faulted=...`).
    overall_match = re.search(
        r"^overall:\s+expected=(\d+)\s+executed=\d+\s+compared=(\d+)\s+refused=(\d+)(?:\s+\(known=\d+\))?\s+faulted=(\d+)",
        text,
        re.MULTILINE,
    )
    if overall_match:
        faulted = int(overall_match.group(4))
        out["total"] = int(overall_match.group(1))
        out["translated"] = int(overall_match.group(2))
        out["refused"] = int(overall_match.group(3))
        out["panics"] = faulted
        out["faulted"] = faulted
        parity_status = re.search(r"^parity check (PASS|FAIL)\b", text, re.MULTILINE)
        if parity_status:
            out["gate_passed"] = parity_status.group(1) == "PASS"
    else:
        # Format 2: standard check/generate (`wave32: N shaders, M translated, F failed (P panics), ...; T.TTs`).
        wave_matches = list(
            re.finditer(
                r"^wave\d+:\s+(\d+)\s+shaders,\s+(\d+)\s+translated,\s+(\d+)\s+failed\s+\((\d+)\s+panics\),\s+(\d+)\s+invalid[^;]*;\s+([0-9.]+)s",
                text,
                re.MULTILINE,
            )
        )
        if wave_matches:
            out["total"] = sum(int(m.group(1)) for m in wave_matches)
            out["translated"] = sum(int(m.group(2)) for m in wave_matches)
            total_failed = sum(int(m.group(3)) for m in wave_matches)
            total_panics = sum(int(m.group(4)) for m in wave_matches)
            total_invalid = sum(int(m.group(5)) for m in wave_matches)
            out["refused"] = max(0, total_failed - total_panics)
            out["panics"] = total_panics
            out["invalid"] = total_invalid
            out["faulted"] = total_panics + total_invalid
            out["wall_s"] = round(sum(float(m.group(6)) for m in wave_matches), 3)
        else:
            # Format 3: helper-census (`total: translated ..., refused ..., faulted ..., panics ..., elapsed ... ms`).
            census_re = re.compile(
                r"^(total|w\d+):\s+translated\s+(\d+),\s+refused\s+(\d+),\s+faulted\s+(\d+),\s+panics\s+(\d+),\s+elapsed\s+(\d+)\s+ms",
                re.MULTILINE,
            )
            census_matches = list(census_re.finditer(text))
            if census_matches:
                total_line = next((m for m in census_matches if m.group(1) == "total"), None)
                chosen = [total_line] if total_line else census_matches
                translated = sum(int(m.group(2)) for m in chosen)
                refused = sum(int(m.group(3)) for m in chosen)
                faulted = sum(int(m.group(4)) for m in chosen)
                panics = sum(int(m.group(5)) for m in chosen)
                elapsed_ms = sum(int(m.group(6)) for m in chosen)
                out["translated"] = translated
                out["refused"] = refused
                out["panics"] = panics
                out["faulted"] = faulted
                out["total"] = translated + refused + faulted + panics
                out["wall_s"] = round(elapsed_ms / 1000.0, 3)

    gate_match = re.search(r"corpus gate (PASS|FAIL) against .+ in ([0-9.]+)s", text)
    if gate_match:
        if out["gate_passed"] is None:
            out["gate_passed"] = gate_match.group(1) == "PASS"
        out["wall_s"] = float(gate_match.group(2))
    else:
        gate_status_match = re.search(r"corpus gate (PASS|FAIL) against\b", text)
        if gate_status_match and out["gate_passed"] is None:
            out["gate_passed"] = gate_status_match.group(1) == "PASS"
        wall_match = re.search(r"corpus (?:check|generate) wall time:\s+([0-9.]+)\s*s", text)
        if wall_match:
            out["wall_s"] = float(wall_match.group(1))

    if _all_none(out):
        raise ValueError("could not parse any corpus_gate metrics from corpus-gate output")
    return out


def _first_present(mapping: dict[str, Any], *keys: str) -> Any:
    for k in keys:
        if k in mapping and mapping[k] is not None:
            return mapping[k]
    return None


def _parse_playtest_by_kind(raw_by_kind: Any) -> dict[str, int | None] | None:
    if raw_by_kind is None:
        return None
    mapped: dict[str, int | None] = {k: None for k in PLAYTEST_BY_KIND_FIELDS}
    if isinstance(raw_by_kind, list):
        for idx, item in enumerate(raw_by_kind):
            if not isinstance(item, dict):
                raise ValueError(f"playtest_replay.by_kind[{idx}]: expected object")
            raw_kind = item.get("kind")
            if not isinstance(raw_kind, str) or not raw_kind.strip():
                raise ValueError(f"playtest_replay.by_kind[{idx}].kind: expected non-empty string")
            counts_obj = item.get("counts") if "counts" in item else item
            if not isinstance(counts_obj, dict):
                raise ValueError(f"playtest_replay.by_kind[{idx}].counts: expected object")
            canon_k = STAGE_COMBO_TO_KIND.get(raw_kind.strip().lower())
            if canon_k is None:
                continue
            raw_v = _first_present(counts_obj, "admitted", "total", "count", "exact")
            if raw_v is None:
                continue
            val = _opt_nonneg_int(raw_v, f"playtest_replay.by_kind.{canon_k}")
            assert val is not None
            mapped[canon_k] = val if mapped[canon_k] is None else (mapped[canon_k] + val)
        return None if _all_none(mapped) else mapped
    if isinstance(raw_by_kind, dict):
        for raw_k, raw_v in raw_by_kind.items():
            if raw_v is None:
                continue
            canon_k = STAGE_COMBO_TO_KIND.get(str(raw_k).lower())
            if canon_k is not None:
                if isinstance(raw_v, dict):
                    raw_v = _first_present(raw_v, "admitted", "count", "total", "exact")
                    if raw_v is None:
                        continue
                val = _opt_int(raw_v, f"playtest_replay.by_kind.{canon_k}")
                assert val is not None
                mapped[canon_k] = val if mapped[canon_k] is None else (mapped[canon_k] + val)
        return None if _all_none(mapped) else mapped
    raise ValueError("playtest_replay.by_kind: expected object, list, or null")


def parse_playtest_replay(data: Any) -> dict[str, Any]:
    """Parse full-playtest replay runner JSON or veprof_replay DiffSweepReport JSON."""
    if not isinstance(data, dict):
        raise ValueError("playtest replay JSON must be an object")

    report_kind = data.get("report_kind")
    if report_kind == "census" or any(k in data for k in CENSUS_ONLY_KEYS):
        raise ValueError("census sweep artifact cannot be recorded as playtest_replay")
    if report_kind is not None and report_kind != "diff":
        raise ValueError(f"unsupported playtest replay report_kind={report_kind!r}")

    is_diff_report = report_kind == "diff" or any(k in data for k in DIFF_REPORT_INDICATORS)
    if is_diff_report:
        for field in DIFF_REQUIRED_EXECUTED_FIELDS:
            val = _opt_int(data.get(field), f"playtest_replay.{field}")
            if val is None or val < 0:
                raise ValueError(f"diff sweep report missing required non-negative integer field {field!r}")
        if data["executed_cases"] == 0:
            raise ValueError("diff sweep report rejected: executed_cases is 0")
        if "pinned_inputs" not in data or data.get("pinned_inputs") is not True:
            raise ValueError(
                "diff sweep report rejected: missing or non-true 'pinned_inputs' cert evidence (unpinned or legacy report)"
            )
        if "only_filters" not in data or not isinstance(data.get("only_filters"), list):
            raise ValueError(
                "diff sweep report rejected: missing or invalid 'only_filters' cert evidence (legacy report)"
            )
        if data["only_filters"]:
            raise ValueError(
                f"diff sweep report rejected: filtered VSV_VEPROF_ONLY={data['only_filters']!r} run cannot satisfy cert"
            )
        if "cert_verdict_failures" not in data or not isinstance(data.get("cert_verdict_failures"), list):
            raise ValueError(
                "diff sweep report rejected: missing or invalid 'cert_verdict_failures' cert evidence (legacy report)"
            )
        if not all(isinstance(item, str) for item in data["cert_verdict_failures"]):
            raise ValueError("diff sweep report rejected: 'cert_verdict_failures' must be a list of strings")

    is_grand_totals = "grand_totals" in data
    if is_grand_totals and not isinstance(data.get("grand_totals"), dict):
        raise ValueError("playtest_replay.grand_totals: expected object")

    src = data
    if is_grand_totals:
        src = deep_merge_non_null(data, data["grand_totals"])
    elif isinstance(data.get("summary"), dict):
        src = deep_merge_non_null(data, data["summary"])
    elif isinstance(data.get("counts"), dict):
        src = deep_merge_non_null(data, data["counts"])

    out: dict[str, Any] = {k: None for k in PLAYTEST_REPLAY_FIELDS}
    out["by_kind"] = None
    out["w18_baseline_check"] = _canonicalize_w18_baseline_check(data.get("w18_baseline_check"))

    if is_grand_totals:
        out["mode"] = "full_playtest"
    elif is_diff_report:
        out["mode"] = "diff"
    else:
        raw_mode = _opt_str(src.get("mode"), "playtest_replay.mode")
        if raw_mode is not None and raw_mode not in PLAYTEST_REPLAY_MODES:
            raise ValueError(
                f"playtest_replay.mode must be one of {', '.join(PLAYTEST_REPLAY_MODES)}, got {raw_mode!r}"
            )
        out["mode"] = raw_mode

    veprof_name = _first_present(src, "veprof_name", "veprof", "capture_name", "capture")
    if veprof_name is None and isinstance(data.get("captures"), list) and data["captures"]:
        first_cap = data["captures"][0]
        if isinstance(first_cap, dict) and isinstance(first_cap.get("path"), str):
            veprof_name = Path(first_cap["path"]).name
    if isinstance(veprof_name, str):
        out["veprof_name"] = Path(veprof_name).name

    admission = data.get("admission_summary") if isinstance(data.get("admission_summary"), dict) else {}
    admitted_by_combo = (
        admission.get("admitted_by_stage_combo")
        if isinstance(admission.get("admitted_by_stage_combo"), dict)
        else None
    )
    excluded_by_reason = (
        admission.get("excluded_by_reason")
        if isinstance(admission.get("excluded_by_reason"), dict)
        else None
    )

    raw_total = _opt_nonneg_int(src.get("total"), "playtest_replay.total")
    if is_grand_totals and raw_total is None:
        raise ValueError("playtest_replay.grand_totals.total: required non-negative integer")
    out["total"] = raw_total

    total_pipelines = _first_present(src, "total_pipelines", "total_samples", "total")
    if total_pipelines is None:
        total_pipelines = admission.get("total_samples")
    out["total_pipelines"] = _opt_int(total_pipelines, "playtest_replay.total_pipelines")

    unadmitted = _first_present(src, "unadmitted", "excluded", "excluded_cases")
    if unadmitted is None and excluded_by_reason is not None:
        unadmitted = sum(int(v) for v in excluded_by_reason.values())
    out["unadmitted"] = _opt_int(unadmitted, "playtest_replay.unadmitted")
    out["missing"] = _opt_nonneg_int(src.get("missing"), "playtest_replay.missing")

    admitted = _first_present(src, "admitted", "admitted_cases", "executed_cases")
    if admitted is None and is_grand_totals and raw_total is not None:
        unadm_int = out["unadmitted"] or 0
        miss_int = out["missing"] or 0
        if unadm_int < 0 or raw_total < unadm_int + miss_int:
            raise ValueError(
                f"playtest_replay.grand_totals invalid counts: total={raw_total} < unadmitted={unadm_int} + missing={miss_int}"
            )
        admitted = raw_total - unadm_int - miss_int
    if admitted is None and admitted_by_combo is not None:
        admitted = sum(int(v) for v in admitted_by_combo.values())
    out["admitted"] = _opt_int(admitted, "playtest_replay.admitted")

    out["exact"] = _opt_int(
        _first_present(src, "exact", "exact_match_cases", "exact_match"),
        "playtest_replay.exact",
    )
    out["order_only"] = _opt_int(
        _first_present(src, "order_only", "order_only_cases"),
        "playtest_replay.order_only",
    )
    out["vendor_fp_tolerated"] = _opt_nonneg_int(
        src.get("vendor_fp_tolerated"),
        "playtest_replay.vendor_fp_tolerated",
    )
    out["tolerated"] = _opt_int(
        _first_present(
            src,
            "tolerated",
            "vendor_fp_tolerated",
            "within_tolerance_cases",
            "within_tol",
            "within_tolerance",
        ),
        "playtest_replay.tolerated",
    )
    out["divergent"] = _opt_int(
        _first_present(src, "divergent", "divergent_cases"),
        "playtest_replay.divergent",
    )
    out["unstable"] = _opt_int(
        _first_present(src, "unstable", "unstable_cases"),
        "playtest_replay.unstable",
    )
    out["loop_cap"] = _opt_nonneg_int(src.get("loop_cap"), "playtest_replay.loop_cap")
    out["gpu_hang"] = _opt_nonneg_int(src.get("gpu_hang"), "playtest_replay.gpu_hang")

    failed = _first_present(src, "failed", "failed_cases")
    hard_failures = data.get("translation_hard_failures")
    cert_failures = data.get("cert_verdict_failures")
    extra_failures = 0
    if isinstance(hard_failures, list) and "failed_cases" in data:
        extra_failures += len(hard_failures)
    if isinstance(cert_failures, list):
        extra_failures += len(cert_failures)
    if failed is not None:
        failed_int = _opt_int(failed, "playtest_replay.failed")
        out["failed"] = (failed_int or 0) + extra_failures
    elif isinstance(hard_failures, list) or isinstance(cert_failures, list):
        out["failed"] = (len(hard_failures) if isinstance(hard_failures, list) else 0) + (
            len(cert_failures) if isinstance(cert_failures, list) else 0
        )

    out["duration_s"] = _opt_nonneg_num(
        _first_present(src, "duration_s", "wall_s", "elapsed_s"),
        "playtest_replay.duration_s",
    )
    out["summed_case_duration_s"] = _opt_nonneg_num(
        src.get("summed_case_duration_s"),
        "playtest_replay.summed_case_duration_s",
    )

    raw_by_kind = src.get("by_kind") if src.get("by_kind") is not None else admitted_by_combo
    out["by_kind"] = _parse_playtest_by_kind(raw_by_kind)

    if _all_none(out):
        raise ValueError("could not parse any playtest_replay metrics from JSON file")
    return out


def classify_playtest_verdict_transition(base_verdict: str, cand_verdict: str) -> str:
    """Classify a per-case verdict change; all PASS states (EXACT, ORDER_ONLY, VENDOR_FP_TOLERATED) are equivalent."""
    if cand_verdict == "FAILED" or cand_verdict not in PLAYTEST_KNOWN_VERDICTS:
        return "regressed"
    if base_verdict not in PLAYTEST_KNOWN_VERDICTS:
        return "regressed"
    if cand_verdict == base_verdict:
        return "unchanged"
    if base_verdict in PLAYTEST_VERDICT_PASS_STATES:
        return "unchanged" if cand_verdict in PLAYTEST_VERDICT_PASS_STATES else "regressed"
    if cand_verdict in PLAYTEST_VERDICT_PASS_STATES:
        return "improved"
    return "regressed"


def parse_playtest_jsonl(path: Path) -> dict[str, Any]:
    """Parse per-case playtest replay JSONL strictly; fails closed on malformed lines or duplicate IDs."""
    jsonl_path = Path(path)
    if not jsonl_path.is_file():
        raise ValueError(f"playtest JSONL file not found: {jsonl_path}")
    verdicts_by_id: dict[str, str] = {}
    verdict_counts: dict[str, int] = {}
    sum_elapsed_ms = Fraction(0, 1)
    with jsonl_path.open("r", encoding="utf-8") as fh:
        for lineno, raw_line in enumerate(fh, start=1):
            line = raw_line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{jsonl_path}:{lineno}: malformed JSONL line: {exc}") from exc
            if not isinstance(obj, dict):
                raise ValueError(f"{jsonl_path}:{lineno}: expected JSON object")
            cid = obj.get("id")
            if not isinstance(cid, str) or not cid.strip():
                raise ValueError(f"{jsonl_path}:{lineno}: missing or invalid case 'id'")
            verdict = obj.get("verdict")
            if not isinstance(verdict, str) or not verdict.strip():
                raise ValueError(f"{jsonl_path}:{lineno}: missing or invalid case 'verdict'")
            verdict = verdict.strip()
            elapsed_ms = obj.get("elapsed_ms")
            if (
                isinstance(elapsed_ms, bool)
                or not isinstance(elapsed_ms, (int, float))
                or not math.isfinite(float(elapsed_ms))
                or float(elapsed_ms) < 0
            ):
                raise ValueError(f"{jsonl_path}:{lineno}: invalid 'elapsed_ms'={elapsed_ms!r}")
            if cid in verdicts_by_id:
                prev_v = verdicts_by_id[cid]
                if prev_v != verdict:
                    raise ValueError(
                        f"{jsonl_path}:{lineno}: duplicate conflicting case id {cid!r} ({prev_v} vs {verdict})"
                    )
                raise ValueError(f"{jsonl_path}:{lineno}: duplicate case id {cid!r}")
            verdicts_by_id[cid] = verdict
            verdict_counts[verdict] = verdict_counts.get(verdict, 0) + 1
            sum_elapsed_ms += Fraction(str(elapsed_ms))
    if not verdicts_by_id:
        raise ValueError(f"{jsonl_path}: empty playtest JSONL (0 cases)")
    sum_s_frac = sum_elapsed_ms / Fraction(1000, 1)
    return {
        "path": str(jsonl_path),
        "case_count": len(verdicts_by_id),
        "verdicts_by_id": verdicts_by_id,
        "verdict_counts": verdict_counts,
        "sum_elapsed_ms": sum_elapsed_ms,
        "summed_case_duration_s": round(float(sum_s_frac), 3),
    }


def evaluate_full_playtest_against_baseline(
    candidate_json: dict[str, Any],
    candidate_jsonl_path: Path | None,
    *,
    baseline_json_path: Path = DEFAULT_W18_PLAYTEST_JSON,
    baseline_jsonl_path: Path = DEFAULT_W18_PLAYTEST_JSONL,
    candidate_host_loads: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Verify full-playtest candidate JSON + JSONL against pinned W18 case evidence (strict <=110% time, 0 regressions)."""
    base_json_path = Path(baseline_json_path)
    base_jsonl_path = Path(baseline_jsonl_path)
    if not base_json_path.is_file():
        raise ValueError(f"pinned playtest baseline JSON not found: {base_json_path}")
    base_pr = parse_playtest_replay(json.loads(base_json_path.read_text(encoding="utf-8")))
    if base_pr.get("mode") != "full_playtest":
        raise ValueError(f"pinned playtest baseline JSON {base_json_path} is not a grand_totals full-playtest report")
    base_jsonl = parse_playtest_jsonl(base_jsonl_path)

    cand_pr = parse_playtest_replay(candidate_json) if "grand_totals" in candidate_json else dict(candidate_json)
    c_loads = [require_valid_host_load(load, "candidate_host_loads") for load in candidate_host_loads or []]

    cand_json_failed = int(cand_pr.get("failed") or 0)
    agg_regressions: list[str] = []
    for metric in ("divergent", "unstable", "loop_cap", "gpu_hang", "unadmitted", "missing"):
        base_cnt = base_pr.get(metric)
        cand_cnt = cand_pr.get(metric)
        if base_cnt is not None and cand_cnt is not None and cand_cnt > base_cnt:
            agg_regressions.append(f"json.{metric} rose {base_cnt} -> {cand_cnt}")

    if candidate_jsonl_path is None or not Path(candidate_jsonl_path).is_file():
        reasons = [f"missing candidate JSONL evidence ({candidate_jsonl_path or 'none provided'})"]
        if cand_json_failed > 0:
            reasons.append(f"failed count is {cand_json_failed} (> 0)")
        if agg_regressions:
            reasons.append("aggregate count regression(s): " + "; ".join(agg_regressions))
        return {
            "baseline_json": str(base_json_path),
            "baseline_jsonl": str(base_jsonl_path),
            "candidate_jsonl": str(candidate_jsonl_path) if candidate_jsonl_path is not None else None,
            "jsonl_present": False,
            "passed": False,
            "baseline_cases": base_jsonl["case_count"],
            "candidate_cases": 0,
            "missing_ids_count": base_jsonl["case_count"],
            "missing_ids_sample": [],
            "regressed_ids_count": 0,
            "regressed_cases_sample": [],
            "improved_ids_count": 0,
            "failed_count": cand_json_failed,
            "aggregate_regressions": agg_regressions,
            "baseline_summed_duration_s": base_jsonl["summed_case_duration_s"],
            "candidate_summed_duration_s": None,
            "duration_ratio_pct": None,
            "duration_regressed": False,
            "failure_reasons": reasons,
            "candidate_load": None,
        }

    cand_jsonl_p = Path(candidate_jsonl_path)
    cand_jsonl = parse_playtest_jsonl(cand_jsonl_p)
    failure_reasons: list[str] = []

    cand_jsonl_failed = cand_jsonl["verdict_counts"].get("FAILED", 0)
    effective_failed = max(cand_json_failed, cand_jsonl_failed)
    if effective_failed > 0:
        failure_reasons.append(
            f"failed count is {effective_failed} (> 0; json={cand_json_failed}, jsonl={cand_jsonl_failed})"
        )

    for metric in ("divergent", "unstable", "loop_cap", "gpu_hang"):
        base_cnt = base_pr.get(metric)
        jsonl_cnt = cand_jsonl["verdict_counts"].get(metric.upper(), 0)
        if base_cnt is not None and jsonl_cnt > base_cnt:
            msg = f"jsonl.{metric} rose {base_cnt} -> {jsonl_cnt}"
            if msg not in agg_regressions:
                agg_regressions.append(msg)
    if agg_regressions:
        failure_reasons.append("aggregate count regression(s): " + "; ".join(agg_regressions))

    base_verdicts = base_jsonl["verdicts_by_id"]
    cand_verdicts = cand_jsonl["verdicts_by_id"]
    missing_ids = sorted(set(base_verdicts.keys()) - set(cand_verdicts.keys()))
    if missing_ids:
        failure_reasons.append(
            f"missing {len(missing_ids)} baseline case ID(s) (e.g. {', '.join(missing_ids[:5])})"
        )

    regressed_cases: list[str] = []
    improved_count = 0
    for cid in sorted(base_verdicts.keys()):
        if cid not in cand_verdicts:
            continue
        base_v = base_verdicts[cid]
        cand_v = cand_verdicts[cid]
        cls = classify_playtest_verdict_transition(base_v, cand_v)
        if cls == "regressed":
            regressed_cases.append(f"{cid}: {base_v} -> {cand_v}")
        elif cls == "improved":
            improved_count += 1
    for cid in sorted(set(cand_verdicts.keys()) - set(base_verdicts.keys())):
        cand_v = cand_verdicts[cid]
        if cand_v == "FAILED" or cand_v not in PLAYTEST_KNOWN_VERDICTS:
            regressed_cases.append(f"{cid}: <new> -> {cand_v}")
    if regressed_cases:
        failure_reasons.append(
            f"{len(regressed_cases)} per-ID verdict regression(s) (e.g. {'; '.join(regressed_cases[:5])})"
        )

    # Nothing ties the report to one of several full-replay runs, so the one that excuses its summed time least counts.
    c_load = min(c_loads, key=lambda load: load_factor(load, cand_jsonl["summed_case_duration_s"]), default=None)
    check: dict[str, Any] = {
        "baseline_json": str(base_json_path),
        "baseline_jsonl": str(base_jsonl_path),
        "candidate_jsonl": str(cand_jsonl_p),
        "jsonl_present": True,
        "passed": None,
        "baseline_cases": base_jsonl["case_count"],
        "candidate_cases": cand_jsonl["case_count"],
        "missing_ids_count": len(missing_ids),
        "missing_ids_sample": missing_ids[:10],
        "regressed_ids_count": len(regressed_cases),
        "regressed_cases_sample": regressed_cases[:10],
        "improved_ids_count": improved_count,
        "failed_count": effective_failed,
        "aggregate_regressions": agg_regressions,
        "baseline_summed_duration_s": base_jsonl["summed_case_duration_s"],
        "candidate_summed_duration_s": cand_jsonl["summed_case_duration_s"],
        "duration_ratio_pct": None,
        "duration_regressed": None,
        "failure_reasons": failure_reasons,
        "candidate_load": c_load,
    }
    timing = _w18_timing_row({}, check)
    if timing.status.startswith(STATUS_REGRESSED):
        failure_reasons.append(timing.reason)
    if timing.status != STATUS_UNVERIFIABLE:
        ratio = _exact_effective_duration(timing.head_val, c_load or _NO_LOAD) / Fraction(str(timing.base_val))
        check["duration_ratio_pct"] = round(float(ratio) * 100.0, 2)
    check["duration_regressed"] = timing.status == STATUS_REGRESSED_DURATION
    check["passed"] = not failure_reasons
    return check


def parse_vvl_syncval(data: Any) -> dict[str, Any]:
    """Parse VVL syncval JSON report into a canonical vvl_syncval dict."""
    if not isinstance(data, dict):
        raise ValueError("vvl_syncval JSON must be an object")
    src = data.get("vvl_syncval") if isinstance(data.get("vvl_syncval"), dict) else data
    if isinstance(src.get("summary"), dict):
        src = deep_merge_non_null(src, src["summary"])
    out = _canonicalize_vvl_syncval({
        "hazards": _first_present(src, "hazards", "sync_hazards", "hazard_count"),
        "warnings": _first_present(src, "warnings", "warning_count"),
        "duration_s": _first_present(src, "duration_s", "wall_s", "elapsed_s"),
    })
    if out is None:
        raise ValueError("could not parse any vvl_syncval metrics from JSON file")
    return out


def parse_gpu_exec_stats(data: Any) -> dict[str, Any]:
    """Parse offline VK_KHR_pipeline_executable_properties census JSON into gpu_exec_stats."""
    if not isinstance(data, dict):
        raise ValueError("gpu_exec_stats JSON must be an object")
    src = data.get("gpu_exec_stats") if isinstance(data.get("gpu_exec_stats"), dict) else data
    if isinstance(src.get("summary"), dict):
        src = deep_merge_non_null(src, src["summary"])
    if src.get("filtered") is True or (isinstance(src.get("filter_spec"), str) and src["filter_spec"].strip()):
        raise ValueError(
            f"refusing filtered gpu_exec_stats report for certification "
            f"(filtered={src.get('filtered')!r}, filter_spec={src.get('filter_spec')!r})"
        )
    out = _canonicalize_gpu_exec_stats({
        "pipeline_count": src.get("pipeline_count"),
        "cs_count": src.get("cs_count"),
        "gfx_count": src.get("gfx_count"),
        "total_smem_spill_bytes": src.get("total_smem_spill_bytes"),
        "occupancy_tiers": src.get("occupancy_tiers"),
        "p95_regs": src.get("p95_regs"),
        "max_regs": src.get("max_regs"),
    })
    if out is None:
        raise ValueError("could not parse any gpu_exec_stats metrics from JSON file")
    return out


@dataclass(frozen=True)
class DiffRow:
    metric: str
    base_val: Any
    head_val: Any
    delta: str
    status: str
    reason: str = ""


@dataclass(frozen=True)
class DiffResult:
    rows: list[DiffRow]

    @property
    def regressions(self) -> list[DiffRow]:
        return [r for r in self.rows if r.status.startswith(STATUS_REGRESSED)]

    @property
    def warnings(self) -> list[DiffRow]:
        return [r for r in self.rows if r.status.startswith(STATUS_WARNING)]


def _fmt_val(val: Any, unit: str = "") -> str:
    if val is None:
        return "—"
    if isinstance(val, float):
        s = f"{val:.2f}" if abs(val) < 10000 else f"{val:.1f}"
        return f"{s}{unit}"
    return f"{val}{unit}"


def _fmt_delta(base: int | float | None, head: int | float | None, unit: str = "", pct: bool = True) -> str:
    if base is None or head is None:
        return "—"
    diff = head - base
    if isinstance(base, int) and isinstance(head, int):
        sign = "+" if diff > 0 else ""
        base_str = f"{sign}{diff}{unit}"
    else:
        sign = "+" if diff > 0 else ""
        base_str = f"{sign}{diff:.2f}{unit}"
    if pct and base != 0:
        rel = (diff / base) * 100.0
        psign = "+" if rel > 0 else ""
        return f"{base_str} ({psign}{rel:.1f}%)"
    return base_str


def _rel_increase_gt(base: float, head: float, pct: float) -> bool:
    return base > 0 and ((head - base) / base) > (pct + REL_EPS)


def _rel_decrease_gt(base: float, head: float, pct: float) -> bool:
    return base > 0 and ((base - head) / base) > (pct + REL_EPS)


def _compare_higher_better_strict(metric: str, base: int | None, head: int | None) -> DiffRow | None:
    if base is None and head is None:
        return None
    if base is None or head is None:
        return DiffRow(metric, base, head, "—", STATUS_NA)
    if head < base:
        return DiffRow(metric, base, head, _fmt_delta(base, head, pct=False), STATUS_REGRESSED, f"{metric} dropped {base} -> {head}")
    if head > base:
        return DiffRow(metric, base, head, _fmt_delta(base, head, pct=False), STATUS_IMPROVED)
    return DiffRow(metric, base, head, "0", STATUS_OK)


def _compare_lower_better_strict(metric: str, base: int | None, head: int | None) -> DiffRow | None:
    if base is None and head is None:
        return None
    if base is None or head is None:
        return DiffRow(metric, base, head, "—", STATUS_NA)
    if head > base:
        return DiffRow(metric, base, head, _fmt_delta(base, head, pct=False), STATUS_REGRESSED, f"{metric} rose {base} -> {head}")
    if head < base:
        return DiffRow(metric, base, head, _fmt_delta(base, head, pct=False), STATUS_IMPROVED)
    return DiffRow(metric, base, head, "0", STATUS_OK)


def _compare_must_be_zero(metric: str, base: int | None, head: int | None) -> DiffRow | None:
    if base is None and head is None:
        return None
    delta = _fmt_delta(base, head, pct=False) if (base is not None and head is not None) else "—"
    if head is None:
        return DiffRow(metric, base, head, delta, STATUS_NA)
    if head > 0:
        return DiffRow(metric, base, head, delta, STATUS_REGRESSED, f"{metric} is {head} (> 0)")
    if base is not None and base > 0 and head == 0:
        return DiffRow(metric, base, head, delta, STATUS_IMPROVED)
    return DiffRow(metric, base, head, delta if delta != "—" else "0", STATUS_OK)


def _compare_must_be_true(metric: str, base: bool | None, head: bool | None) -> DiffRow | None:
    if base is None and head is None:
        return None
    if head is None:
        return DiffRow(metric, base, head, "—", STATUS_NA)
    if head is False:
        delta = "True -> False" if base is True else ("False -> False" if base is False else "—")
        return DiffRow(metric, base, head, delta, STATUS_REGRESSED, f"{metric} is False")
    if base is False and head is True:
        return DiffRow(metric, base, head, "False -> True", STATUS_IMPROVED)
    delta = "True -> True" if base is True else "—"
    return DiffRow(metric, base, head, delta, STATUS_OK)


def _compare_latency_pct(metric: str, base: int | float | None, head: int | float | None, max_rise_pct: float = 0.05, unit: str = "") -> DiffRow | None:
    if base is None and head is None:
        return None
    if base is None or head is None:
        return DiffRow(metric, base, head, "—", STATUS_NA)
    delta = _fmt_delta(base, head, unit=unit, pct=True)
    if _rel_increase_gt(float(base), float(head), max_rise_pct):
        return DiffRow(metric, base, head, delta, STATUS_REGRESSED, f"{metric} increased > +{max_rise_pct * 100:.0f}%")
    if _rel_decrease_gt(float(base), float(head), max_rise_pct):
        return DiffRow(metric, base, head, delta, STATUS_IMPROVED)
    return DiffRow(metric, base, head, delta, STATUS_OK)


def _compare_fps_pct(metric: str, base: int | float | None, head: int | float | None, max_drop_pct: float = 0.03) -> DiffRow | None:
    if base is None and head is None:
        return None
    if base is None or head is None:
        return DiffRow(metric, base, head, "—", STATUS_NA)
    delta = _fmt_delta(base, head, pct=True)
    if _rel_decrease_gt(float(base), float(head), max_drop_pct):
        return DiffRow(metric, base, head, delta, STATUS_REGRESSED, f"{metric} dropped > {max_drop_pct * 100:.0f}%")
    if _rel_increase_gt(float(base), float(head), max_drop_pct):
        return DiffRow(metric, base, head, delta, STATUS_IMPROVED)
    return DiffRow(metric, base, head, delta, STATUS_OK)


def _compare_spill_bytes(metric: str, base: int | None, head: int | None) -> DiffRow | None:
    if base is None and head is None:
        return None
    if base is None or head is None:
        return DiffRow(metric, base, head, "—", STATUS_NA)
    delta = _fmt_delta(base, head, unit="B", pct=(base != 0))
    if (base == 0 and head > 0) or _rel_increase_gt(float(base), float(head), 0.05):
        return DiffRow(metric, base, head, delta, STATUS_REGRESSED, f"{metric} increased {base} -> {head}")
    if _rel_decrease_gt(float(base), float(head), 0.05):
        return DiffRow(metric, base, head, delta, STATUS_IMPROVED)
    return DiffRow(metric, base, head, delta, STATUS_OK)


def _evaluate_duration_ratio(
    label: str,
    base_s: int | float,
    head_s: int | float,
    base_load: dict[str, Any],
    head_load: dict[str, Any],
) -> tuple[str, str, str]:
    b_raw = float(base_s)
    h_raw = float(head_s)
    b_lf = load_factor(base_load, base_s)
    h_lf = load_factor(head_load, head_s)
    b_eff = _exact_effective_duration(base_s, base_load)
    h_eff = _exact_effective_duration(head_s, head_load)
    raw_diff = h_raw - b_raw
    sign = "+" if raw_diff > 0 else ""
    if b_eff > 0:
        exact_ratio = h_eff / b_eff
        eff_pct_str = f"{float(exact_ratio) * 100.0:.1f}%"
        regressed = exact_ratio > DURATION_REGRESSION_RATIO
        improved = exact_ratio < DURATION_IMPROVEMENT_RATIO
    else:
        regressed = h_eff > 0
        improved = False
        eff_pct_str = "inf%" if regressed else "100.0%"
    unused = unused_load_note(base=(base_load, base_s), head=(head_load, head_s))
    delta = f"{sign}{raw_diff:.2f}s (eff {eff_pct_str}, lf {b_lf:.2f}->{h_lf:.2f}{unused})"
    if regressed:
        reason = f"{label} {b_raw:.2f}s -> {h_raw:.2f}s (eff {eff_pct_str}, lf {b_lf:.2f}->{h_lf:.2f} > 110%)"
        return delta, STATUS_REGRESSED_DURATION, reason
    if improved:
        return delta, STATUS_IMPROVED, ""
    return delta, STATUS_OK, ""


def _compare_duration_load_aware(
    metric: str,
    base_s: int | float | None,
    head_s: int | float | None,
    base_load: dict[str, Any] | None,
    head_load: dict[str, Any] | None,
) -> DiffRow | None:
    if base_s is None and head_s is None:
        return None
    if base_s is None or head_s is None:
        return DiffRow(metric, base_s, head_s, "—", STATUS_NA)
    b_raw = float(base_s)
    h_raw = float(head_s)
    raw_diff = h_raw - b_raw
    sign = "+" if raw_diff > 0 else ""
    if not has_valid_host_load(base_load):
        delta = f"{sign}{raw_diff:.2f}s (legacy null host_load; informational only)"
        return DiffRow(metric, base_s, head_s, delta, STATUS_INFO_LEGACY_LOAD)
    if not has_valid_host_load(head_load):
        delta = f"{sign}{raw_diff:.2f}s (missing head host_load)"
        return DiffRow(
            metric,
            base_s,
            head_s,
            delta,
            STATUS_REGRESSED,
            f"{metric} head is missing required non-null host_load",
        )
    assert base_load is not None and head_load is not None
    delta, status, reason = _evaluate_duration_ratio(metric, base_s, head_s, base_load, head_load)
    return DiffRow(metric, base_s, head_s, delta, status, reason)


def _compare_flat_duration(
    metric: str,
    suite_name: str,
    base: dict[str, Any],
    head: dict[str, Any],
    base_s: int | float | None,
    head_s: int | float | None,
) -> DiffRow | None:
    base_timings = base.get("timings") if isinstance(base.get("timings"), dict) else {}
    head_timings = head.get("timings") if isinstance(head.get("timings"), dict) else {}
    prefix = f"{suite_name}@"
    if suite_name == "playtest_replay":
        head_keys = [
            k
            for k in head_timings
            if k.startswith(prefix) or k.startswith("playtest_replay_full_") or k.startswith("playtest_replay_fast_")
        ]
    else:
        head_keys = [k for k in head_timings if k.startswith(prefix)]
    if head_keys:
        if any(k in base_timings for k in head_keys):
            return None
        if base_s is None or head_s is None:
            return None
        raw_diff = float(head_s) - float(base_s)
        sign = "+" if raw_diff > 0 else ""
        if not has_valid_host_load(base.get("host_load")):
            delta = f"{sign}{raw_diff:.2f}s (legacy null host_load; informational only)"
            return DiffRow(metric, base_s, head_s, delta, STATUS_INFO_LEGACY_LOAD)
        delta = f"{sign}{raw_diff:.2f}s (profile mismatch; informational only)"
        return DiffRow(metric, base_s, head_s, delta, STATUS_INFO_PROFILE_MISMATCH)
    return _compare_duration_load_aware(metric, base_s, head_s, base.get("host_load"), head.get("host_load"))


@dataclass(frozen=True)
class TimingGateRow:
    profile_key: str
    prev_cert_id: str | None
    base_duration_s: float | None
    head_duration_s: float | None
    delta: str
    status: str
    reason: str = ""
    legacy_null_load_count: int = 0
    best_cert_id: str | None = None
    best_cert_eff_s: float | None = None
    best_cert_ratio_pct: float | None = None
    prev_flag: str = ""
    best_flag: str = ""


@dataclass(frozen=True)
class TimingGateResult:
    head_cert_id: str
    rows: list[TimingGateRow]

    @property
    def regressions(self) -> list[TimingGateRow]:
        return [r for r in self.rows if r.status.startswith(STATUS_REGRESSED)]


def _structured_duration_sources() -> list[tuple[str, tuple[str, ...]]]:
    sources: list[tuple[str, tuple[str, ...]]] = [
        ("isa_matrix_strict", ("isa_matrix", "strict_duration_s")),
        ("isa_matrix_nvobs", ("isa_matrix", "nvobs_duration_s")),
        ("corpus_gate", ("corpus_gate", "wall_s")),
    ]
    for name in UNIT_SUITE_NAMES:
        sources.append((name, ("suites", name, "duration_s")))
    sources.append(("veprof_replay_diff", ("suites", "veprof_replay_diff", "duration_s")))
    sources.append(("playtest_replay", ("playtest_replay", "duration_s")))
    sources.append(("vvl_syncval", ("vvl_syncval", "duration_s")))
    return sources


def _structured_suite_present(entry: dict[str, Any], suite_name: str) -> bool:
    if suite_name == "isa_matrix_strict":
        isa = entry.get("isa_matrix")
        return isinstance(isa, dict) and any(
            isa.get(k) is not None for k in ("strict_passed", "strict_total", "strict_duration_s")
        )
    if suite_name == "isa_matrix_nvobs":
        isa = entry.get("isa_matrix")
        return isinstance(isa, dict) and any(
            isa.get(k) is not None for k in ("nvobs_passed", "nvobs_total", "nvobs_duration_s")
        )
    if suite_name in ("corpus_gate", "playtest_replay", "vvl_syncval"):
        grp = entry.get(suite_name)
        return isinstance(grp, dict) and not _all_none(grp)
    sub = _get_nested(entry, "suites", suite_name)
    return isinstance(sub, dict) and not _all_none(sub)


def _legacy_suite_duration_s(entry: dict[str, Any], suite_name: str) -> float | None:
    for name, path in _structured_duration_sources():
        if name == suite_name:
            val = _get_nested(entry, *path)
            return float(val) if val is not None else None
    return None


def _count_legacy_null_load_rows(entries: list[dict[str, Any]], before_idx: int, suite_name: str) -> int:
    count = 0
    for idx in range(before_idx - 1, -1, -1):
        prev = entries[idx]
        if not has_valid_host_load(prev.get("host_load")) and _legacy_suite_duration_s(prev, suite_name) is not None:
            count += 1
    return count


def find_comparable_predecessor(
    entries: list[dict[str, Any]], before_idx: int, profile_key: str
) -> tuple[dict[str, Any], dict[str, Any]] | None:
    """Scan backwards for the immediately preceding entry matching profile_key with valid non-null host_load."""
    _validate_timing_key(profile_key)
    for idx in range(before_idx - 1, -1, -1):
        prev = entries[idx]
        timings = prev.get("timings")
        if not isinstance(timings, dict) or profile_key not in timings:
            continue
        rec = timings[profile_key]
        if isinstance(rec, dict) and rec.get("duration_s") is not None and has_valid_host_load(rec):
            return prev, rec
    return None


def find_best_certified_predecessor(
    entries: list[dict[str, Any]], before_idx: int, profile_key: str
) -> tuple[dict[str, Any], dict[str, Any], Fraction] | None:
    """Scan entries[:before_idx] for the certified entry with the lowest effective duration."""
    _validate_timing_key(profile_key)
    best: tuple[dict[str, Any], dict[str, Any], Fraction] | None = None
    for idx in range(before_idx - 1, -1, -1):
        prev = entries[idx]
        if not _is_certified_baseline(prev):
            continue
        timings = prev.get("timings")
        if not isinstance(timings, dict) or profile_key not in timings:
            continue
        rec = timings[profile_key]
        if isinstance(rec, dict) and rec.get("duration_s") is not None and has_valid_host_load(rec):
            eff = _exact_effective_duration(rec["duration_s"], rec)
            if best is None or eff < best[2]:
                best = (prev, rec, eff)
    return best


def _fmt_eff_s(val: float) -> str:
    return f"{val:.3f}s" if val < 10.0 else f"{val:.2f}s"


def evaluate_timings_gate(
    entries: list[dict[str, Any]],
    head_idx: int,
    bootstrap_profiles: set[str] | list[str] | tuple[str, ...] | None = None,
) -> TimingGateResult:
    """Gate every '<suite>@<profile>' at strict <=110% vs both immediately preceding run and best certified low-water-mark."""
    bootstrap_set: set[str] = set()
    if bootstrap_profiles:
        for key in bootstrap_profiles:
            bootstrap_set.add(_validate_timing_key(key))
    head = entries[head_idx]
    head_timings = head.get("timings")
    if not isinstance(head_timings, dict) or not head_timings:
        if has_valid_host_load(head.get("host_load")):
            return TimingGateResult(
                head_cert_id=head["cert_id"],
                rows=[
                    TimingGateRow(
                        profile_key="<missing>",
                        prev_cert_id=None,
                        base_duration_s=None,
                        head_duration_s=None,
                        delta="missing timings map on load-recorded entry",
                        status=STATUS_REGRESSED_NO_PREDECESSOR,
                        reason=f"{head['cert_id']} carries host_load but has no '<suite>@<profile>' timings map",
                    )
                ],
            )
        return TimingGateResult(head_cert_id=head["cert_id"], rows=[])

    rows: list[TimingGateRow] = []
    for key in sorted(head_timings.keys()):
        ht = head_timings[key]
        suite_name = key.split("@", 1)[0]
        legacy_cnt = _count_legacy_null_load_rows(entries, head_idx, suite_name)
        if not isinstance(ht, dict) or ht.get("duration_s") is None or not has_valid_host_load(ht):
            rows.append(
                TimingGateRow(
                    profile_key=key,
                    prev_cert_id=None,
                    base_duration_s=None,
                    head_duration_s=None,
                    delta="invalid head timing/host_load",
                    status=STATUS_REGRESSED,
                    reason=f"timings.{key} in {head['cert_id']} is missing non-null duration_s or host_load",
                    legacy_null_load_count=legacy_cnt,
                )
            )
            continue

        h_raw = float(ht["duration_s"])
        h_lf = load_factor(ht, h_raw)
        found = find_comparable_predecessor(entries, head_idx, key)
        if found is None:
            legacy_note = f"; {legacy_cnt} legacy null-load row(s) informational only" if legacy_cnt else ""
            if key in bootstrap_set:
                rows.append(
                    TimingGateRow(
                        profile_key=key,
                        prev_cert_id=None,
                        base_duration_s=None,
                        head_duration_s=h_raw,
                        delta=f"first baseline (lf {h_lf:.2f}{legacy_note})",
                        status=STATUS_BOOTSTRAP,
                        legacy_null_load_count=legacy_cnt,
                    )
                )
            else:
                rows.append(
                    TimingGateRow(
                        profile_key=key,
                        prev_cert_id=None,
                        base_duration_s=None,
                        head_duration_s=h_raw,
                        delta=f"no comparable predecessor (lf {h_lf:.2f}{legacy_note})",
                        status=STATUS_REGRESSED_NO_PREDECESSOR,
                        reason=f"timings.{key} has no comparable load-recorded predecessor; pass --bootstrap-new-profile {key} for a new profile",
                        legacy_null_load_count=legacy_cnt,
                    )
                )
            continue

        prev_entry, pt = found
        b_raw = float(pt["duration_s"])
        delta, status, reason = _evaluate_duration_ratio(
            f"timings.{key} vs {prev_entry['cert_id']}:",
            pt["duration_s"],
            ht["duration_s"],
            pt,
            ht,
        )

        best_found = find_best_certified_predecessor(entries, head_idx, key)
        best_cert_id: str | None = None
        best_cert_eff_s: float | None = None
        best_cert_ratio_pct: float | None = None
        best_flag = ""
        if best_found is not None:
            best_entry, bt, best_eff = best_found
            best_cert_id = best_entry["cert_id"]
            best_flag = _row_flag(best_entry)
            best_cert_eff_s = float(best_eff)
            h_eff = _exact_effective_duration(ht["duration_s"], ht)
            if best_eff > 0:
                best_ratio = h_eff / best_eff
                best_cert_ratio_pct = float(best_ratio) * 100.0
                best_regressed = best_ratio > DURATION_REGRESSION_RATIO
                best_pct_str = (
                    f"{best_cert_ratio_pct:.2f}%"
                    if best_regressed and best_cert_ratio_pct < 110.5
                    else f"{best_cert_ratio_pct:.1f}%"
                )
            else:
                best_regressed = h_eff > 0
                best_cert_ratio_pct = None if best_regressed else 100.0
                best_pct_str = "inf%" if best_regressed else "100.0%"

            if best_entry["cert_id"] != prev_entry["cert_id"]:
                delta = f"{delta}; best_cert {best_cert_id} eff {_fmt_eff_s(best_cert_eff_s)} ({best_pct_str}{unused_load_note(base=(bt, bt["duration_s"]))})"
                if best_regressed:
                    best_lf = load_factor(bt, bt["duration_s"])
                    best_reason = (
                        f"timings.{key} vs best_cert {best_cert_id}: "
                        f"eff {_fmt_eff_s(float(h_eff))} vs {_fmt_eff_s(best_cert_eff_s)} "
                        f"({best_pct_str}, raw {float(bt['duration_s']):.2f}s->{h_raw:.2f}s, "
                        f"lf {best_lf:.2f}->{h_lf:.2f} > 110%)"
                    )
                    status = STATUS_REGRESSED_DURATION
                    reason = f"{reason}; {best_reason}" if reason else best_reason

        rows.append(
            TimingGateRow(
                profile_key=key,
                prev_cert_id=prev_entry["cert_id"],
                base_duration_s=b_raw,
                head_duration_s=h_raw,
                delta=delta,
                status=status,
                reason=reason,
                legacy_null_load_count=legacy_cnt,
                best_cert_id=best_cert_id,
                best_cert_eff_s=best_cert_eff_s,
                best_cert_ratio_pct=best_cert_ratio_pct,
                prev_flag=_row_flag(prev_entry),
                best_flag=best_flag,
            )
        )
    return TimingGateResult(head_cert_id=head["cert_id"], rows=rows)


def format_timing_gate_markdown(head: dict[str, Any], result: TimingGateResult) -> str:
    """Format per-profile strict <=110% timing gate results as Markdown."""
    lines = [
        f"### Timing Gate (Strict <=110% vs Immediately Preceding & Best Certified Run): `{head['cert_id']}` ({head.get('commit_sha') or '—'}, {head['verdict']})",
        f"Head host load: `{format_host_load(head.get('host_load'))}`",
        "",
    ]
    raw_note = raw_gating_note(head.get("timings"))
    if raw_note:
        lines.extend([raw_note, ""])
    if not result.rows:
        lines.append("_No load-recorded `timings` map in head entry (legacy row; informational only)._")
        return "\n".join(lines)
    lines.extend([
        "| Profile (`<suite>@<profile>`) | Prev Cert | Best Cert | Base | Head | Delta | Status |",
        "|---|---|---|---:|---:|---:|---|",
    ])
    for row in result.rows:
        prev_str = f"`{row.prev_cert_id}`{row.prev_flag}" if row.prev_cert_id else "—"
        if row.best_cert_id is not None and row.best_cert_eff_s is not None:
            pct_str = f"{row.best_cert_ratio_pct:.1f}%" if row.best_cert_ratio_pct is not None else "inf%"
            best_str = f"`{row.best_cert_id}` ({_fmt_eff_s(row.best_cert_eff_s)}, {pct_str}){row.best_flag}"
        else:
            best_str = "—"
        lines.append(
            f"| `{row.profile_key}` | {prev_str} | {best_str} | {_fmt_val(row.base_duration_s, 's')} | {_fmt_val(row.head_duration_s, 's')} | {row.delta} | {row.status} |"
        )
    regs = result.regressions
    lines.append("")
    if regs:
        summary = "; ".join(r.reason or r.profile_key for r in regs)
        lines.append(f"**Timing Gate Result:** {len(regs)} regression(s) detected: {summary}")
    else:
        lines.append("**Timing Gate Result:** 0 regressions")
    return "\n".join(lines)


def _compare_regs_ada_tier(metric: str, base_regs: int | None, head_regs: int | None) -> DiffRow | None:
    if base_regs is None and head_regs is None:
        return None
    if base_regs is None or head_regs is None:
        return DiffRow(metric, base_regs, head_regs, "—", STATUS_NA)
    b_occ = ada_sm89_occupancy_pct(base_regs)
    h_occ = ada_sm89_occupancy_pct(head_regs)
    assert b_occ is not None and h_occ is not None
    diff = head_regs - base_regs
    sign = "+" if diff > 0 else ""
    delta = f"{sign}{diff} ({b_occ:.1f}% -> {h_occ:.1f}%)"
    if h_occ < b_occ - REL_EPS:
        return DiffRow(
            metric,
            base_regs,
            head_regs,
            delta,
            STATUS_REGRESSED,
            f"{metric} crossed Ada occupancy tier {base_regs} ({b_occ:.1f}%) -> {head_regs} ({h_occ:.1f}%)",
        )
    if h_occ > b_occ + REL_EPS:
        return DiffRow(metric, base_regs, head_regs, delta, STATUS_IMPROVED)
    return DiffRow(metric, base_regs, head_regs, delta, STATUS_OK)


def _compare_info(metric: str, base: int | float | None, head: int | float | None, lower_better: bool = False, pct_threshold: float = 0.05, unit: str = "") -> DiffRow | None:
    if base is None and head is None:
        return None
    if base is None or head is None:
        return DiffRow(metric, base, head, "—", STATUS_NA)
    delta = _fmt_delta(base, head, unit=unit, pct=isinstance(base, float) or isinstance(head, float))
    if lower_better and _rel_decrease_gt(float(base), float(head), pct_threshold):
        return DiffRow(metric, base, head, delta, STATUS_IMPROVED)
    if not lower_better and (
        (isinstance(base, int) and isinstance(head, int) and head > base)
        or (isinstance(base, float) and _rel_increase_gt(float(base), float(head), pct_threshold))
    ):
        return DiffRow(metric, base, head, delta, STATUS_IMPROVED)
    return DiffRow(metric, base, head, delta, STATUS_OK)


def _get_nested(entry: dict[str, Any], *path: str) -> Any:
    cur: Any = entry
    for key in path:
        if not isinstance(cur, dict):
            return None
        cur = cur.get(key)
    return cur


def _shader_occupancy(shader: dict[str, Any] | None) -> float | None:
    if not isinstance(shader, dict):
        return None
    if shader.get("occupancy_pct") is not None:
        return float(shader["occupancy_pct"])
    if shader.get("regs") is not None:
        return ada_sm89_occupancy_pct(int(shader["regs"]))
    return None


def _is_full_playtest_section(pr: Any) -> bool:
    return isinstance(pr, dict) and pr.get("mode") == "full_playtest"


def _has_full_playtest_timing_key(entry: dict[str, Any]) -> bool:
    timings = entry.get("timings")
    if not isinstance(timings, dict):
        return False
    return any(k.startswith("playtest_replay_full_") for k in timings.keys())


def _w18_timing_row(entry: dict[str, Any], check: dict[str, Any]) -> DiffRow:
    """Judge the stored summed case times now; a timing verdict stored in the check is never used."""
    metric = "playtest_replay.w18_summed_case_duration_s"
    b_s = check.get("baseline_summed_duration_s")
    c_s = check.get("candidate_summed_duration_s")
    if not b_s or c_s is None:
        reason = f"{W18_TIMING_REASON} cannot be verified: baseline {b_s}, candidate {c_s}"
        return DiffRow(metric, b_s, c_s, "unverifiable", STATUS_UNVERIFIABLE, reason)
    load = check.get("candidate_load") or entry.get("host_load")
    if not has_valid_host_load(load):
        load = _NO_LOAD
    delta, status, reason = _evaluate_duration_ratio(
        W18_TIMING_REASON, b_s, c_s, DEFAULT_W18_FULL_REPLAY_HOST_LOAD, load
    )
    return DiffRow(metric, b_s, c_s, delta, status, reason)


def _stored_w18_timing_row(entry: dict[str, Any]) -> DiffRow | None:
    check = _get_nested(entry, "playtest_replay", "w18_baseline_check")
    return _w18_timing_row(entry, check) if isinstance(check, dict) else None


def _is_certified_baseline(entry: dict[str, Any]) -> bool:
    """True for a certified row whose stored full-playtest times still hold up."""
    if entry.get("verdict") != "certified":
        return False
    timing = _stored_w18_timing_row(entry)
    return timing is None or not timing.status.startswith(STATUS_REGRESSED)


def _row_flag(entry: dict[str, Any]) -> str:
    """Short mark for a certified row that does not hold up; empty otherwise."""
    if is_certified_without_metrics(entry):
        return f" {NO_METRICS_FLAG}"
    if entry.get("verdict") == "certified" and not _is_certified_baseline(entry):
        return f" {BAD_PLAYTEST_TIMING_FLAG}"
    return ""


def _row_warnings(entry: dict[str, Any], role: str) -> list[str]:
    warnings = [no_metrics_warning(entry, role)]
    if entry.get("verdict") == "certified" and not _is_certified_baseline(entry):
        timing = _stored_w18_timing_row(entry)
        assert timing is not None
        warnings.append(
            f"**{BAD_PLAYTEST_TIMING_FLAG}:** {role} `{entry['cert_id']}` is certified, but {timing.reason}; "
            "it is not used as a certified baseline."
        )
    return [w for w in warnings if w]


def _evaluate_w18_baseline_check(entry: dict[str, Any]) -> list[DiffRow]:
    pr = entry.get("playtest_replay")
    check = pr.get("w18_baseline_check") if isinstance(pr, dict) else None
    if check is None and not _is_full_playtest_section(pr) and not _has_full_playtest_timing_key(entry):
        return []
    if not isinstance(check, dict):
        return [
            DiffRow(
                "playtest_replay.w18_baseline_check",
                None,
                "missing",
                "—",
                STATUS_REGRESSED,
                "full_playtest run is missing required W18 baseline case evidence (w18_baseline_check)",
            )
        ]

    rows: list[DiffRow] = []
    if check.get("jsonl_present") is not True:
        reason = "; ".join(check.get("failure_reasons") or ["missing candidate JSONL evidence"])
        rows.append(
            DiffRow(
                "playtest_replay.w18_baseline_check.jsonl_present",
                True,
                False,
                "missing",
                STATUS_REGRESSED,
                reason,
            )
        )
    elif (check.get("missing_ids_count") or 0) > 0:
        cnt = int(check["missing_ids_count"])
        sample = ", ".join((check.get("missing_ids_sample") or [])[:5])
        suffix = f": {sample}" if sample else ""
        rows.append(
            DiffRow(
                "playtest_replay.w18_baseline_check.missing_ids",
                0,
                cnt,
                f"+{cnt}",
                STATUS_REGRESSED,
                f"missing {cnt} pinned W18 case ID(s){suffix}",
            )
        )

    if (check.get("regressed_ids_count") or 0) > 0:
        cnt = int(check["regressed_ids_count"])
        sample = "; ".join((check.get("regressed_cases_sample") or [])[:5])
        suffix = f": {sample}" if sample else ""
        rows.append(
            DiffRow(
                "playtest_replay.w18_baseline_check.regressed_ids",
                0,
                cnt,
                f"+{cnt}",
                STATUS_REGRESSED,
                f"{cnt} per-ID verdict regression(s) vs pinned W18{suffix}",
            )
        )

    if (check.get("failed_count") or 0) > 0:
        cnt = int(check["failed_count"])
        rows.append(
            DiffRow(
                "playtest_replay.w18_baseline_check.failed_count",
                0,
                cnt,
                f"+{cnt}",
                STATUS_REGRESSED,
                f"full playtest has {cnt} FAILED case(s)",
            )
        )

    agg_regs = check.get("aggregate_regressions") or []
    if agg_regs:
        rows.append(
            DiffRow(
                "playtest_replay.w18_baseline_check.aggregate_counts",
                0,
                len(agg_regs),
                f"+{len(agg_regs)}",
                STATUS_REGRESSED,
                "aggregate count regression(s) vs pinned W18: " + "; ".join(agg_regs),
            )
        )

    timing = _w18_timing_row(entry, check)
    if timing.status.startswith(STATUS_REGRESSED):
        rows.append(timing)

    has_reg = any(r.status.startswith(STATUS_REGRESSED) for r in rows)
    other_reasons = [r for r in check.get("failure_reasons") or [] if not r.startswith(W18_TIMING_REASON)]
    only_timing_failed = check.get("duration_regressed") is True and not other_reasons
    if check.get("passed") is not True and not only_timing_failed and not has_reg:
        reason = "; ".join(other_reasons or ["w18_baseline_check.passed is not True"])
        rows.append(DiffRow("playtest_replay.w18_baseline_check", True, False, "failed", STATUS_REGRESSED, reason))
    elif not has_reg:
        improved = int(check.get("improved_ids_count") or 0)
        rows.append(
            DiffRow(
                "playtest_replay.w18_baseline_check",
                check.get("baseline_cases"),
                check.get("candidate_cases"),
                f"0 missing, 0 regressed, {improved} improved",
                STATUS_IMPROVED if improved > 0 else STATUS_OK,
            )
        )
        rows.append(timing)
    return rows


def evaluate_absolute_failures(entry: dict[str, Any]) -> list[DiffRow]:
    """Evaluate baseline-independent failure invariants (panics, failures, divergences, hazards, spills, etc.)."""
    failures: list[DiffRow] = []
    full_playtest = _is_full_playtest_section(entry.get("playtest_replay"))
    must_zero: list[tuple[str, int | None]] = [
        ("corpus_gate.panics", _get_nested(entry, "corpus_gate", "panics")),
        ("corpus_gate.faulted", _get_nested(entry, "corpus_gate", "faulted")),
        ("corpus_gate.invalid", _get_nested(entry, "corpus_gate", "invalid")),
        ("suites.veprof_replay_diff.divergent", _get_nested(entry, "suites", "veprof_replay_diff", "divergent")),
        ("suites.veprof_replay_diff.failed", _get_nested(entry, "suites", "veprof_replay_diff", "failed")),
        ("playtest_replay.failed", _get_nested(entry, "playtest_replay", "failed")),
        ("live_veprof.lto_swapped", _get_nested(entry, "live_veprof", "lto_swapped")),
        ("live_veprof.pbin_misses", _get_nested(entry, "live_veprof", "pbin_misses")),
        ("vvl_syncval.hazards", _get_nested(entry, "vvl_syncval", "hazards")),
    ]
    if not full_playtest:
        must_zero.extend([
            ("playtest_replay.divergent", _get_nested(entry, "playtest_replay", "divergent")),
            ("playtest_replay.unstable", _get_nested(entry, "playtest_replay", "unstable")),
            ("playtest_replay.loop_cap", _get_nested(entry, "playtest_replay", "loop_cap")),
            ("playtest_replay.gpu_hang", _get_nested(entry, "playtest_replay", "gpu_hang")),
        ])
    for name in UNIT_SUITE_NAMES:
        must_zero.append((f"suites.{name}.failed", _get_nested(entry, "suites", name, "failed")))
    for metric, val in must_zero:
        if val is not None and val > 0:
            failures.append(DiffRow(metric, None, val, "—", STATUS_REGRESSED, f"{metric} is {val} (> 0)"))
    if _get_nested(entry, "corpus_gate", "gate_passed") is False:
        failures.append(
            DiffRow(
                "corpus_gate.gate_passed",
                None,
                False,
                "—",
                STATUS_REGRESSED,
                "corpus_gate.gate_passed is False",
            )
        )
    for kind in ("strict", "nvobs"):
        passed = _get_nested(entry, "isa_matrix", f"{kind}_passed")
        total = _get_nested(entry, "isa_matrix", f"{kind}_total")
        if passed is not None and total is not None and passed < total:
            metric = f"isa_matrix.{kind}_passed"
            failures.append(
                DiffRow(metric, total, passed, f"{passed - total}", STATUS_REGRESSED, f"{metric} {passed}/{total} (< total)")
            )
    for row in _evaluate_w18_baseline_check(entry):
        if row.status.startswith(STATUS_REGRESSED):
            failures.append(row)
    return failures


def format_absolute_failures_markdown(entry: dict[str, Any], failures: list[DiffRow]) -> str:
    """Format baseline-independent absolute failure checks as Markdown."""
    lines = [f"### Absolute Failure Checks: `{entry['cert_id']}` ({entry['verdict']})", ""]
    if not failures:
        lines.append("**Absolute Checks Result:** 0 failures")
        return "\n".join(lines)
    lines.extend(["| Metric | Value | Status | Reason |", "|---|---:|---|---|"])
    for row in failures:
        lines.append(f"| `{row.metric}` | {_fmt_val(row.head_val)} | {row.status} | {row.reason} |")
    lines.append("")
    summary = "; ".join(r.reason or r.metric for r in failures)
    lines.append(f"**Absolute Checks Result:** {len(failures)} failure(s) detected: {summary}")
    return "\n".join(lines)


def evaluate_diff(
    base: dict[str, Any],
    head: dict[str, Any],
    prior_exec_stats_base: dict[str, Any] | None = None,
) -> DiffResult:
    """Compare head against base and classify every measured metric as OK / IMPROVED / REGRESSED."""
    rows: list[DiffRow] = []

    def add(row: DiffRow | None) -> None:
        if row is not None:
            rows.append(row)

    base_load = base.get("host_load")
    head_load = head.get("host_load")

    # ISA matrix
    add(_compare_higher_better_strict("isa_matrix.strict_passed", _get_nested(base, "isa_matrix", "strict_passed"), _get_nested(head, "isa_matrix", "strict_passed")))
    add(_compare_flat_duration("isa_matrix.strict_duration_s", "isa_matrix_strict", base, head, _get_nested(base, "isa_matrix", "strict_duration_s"), _get_nested(head, "isa_matrix", "strict_duration_s")))
    add(_compare_higher_better_strict("isa_matrix.nvobs_passed", _get_nested(base, "isa_matrix", "nvobs_passed"), _get_nested(head, "isa_matrix", "nvobs_passed")))
    add(_compare_flat_duration("isa_matrix.nvobs_duration_s", "isa_matrix_nvobs", base, head, _get_nested(base, "isa_matrix", "nvobs_duration_s"), _get_nested(head, "isa_matrix", "nvobs_duration_s")))

    # Corpus gate
    add(_compare_info("corpus_gate.translated", _get_nested(base, "corpus_gate", "translated"), _get_nested(head, "corpus_gate", "translated")))
    add(_compare_lower_better_strict("corpus_gate.refused", _get_nested(base, "corpus_gate", "refused"), _get_nested(head, "corpus_gate", "refused")))
    add(_compare_must_be_zero("corpus_gate.panics", _get_nested(base, "corpus_gate", "panics"), _get_nested(head, "corpus_gate", "panics")))
    add(_compare_must_be_zero("corpus_gate.faulted", _get_nested(base, "corpus_gate", "faulted"), _get_nested(head, "corpus_gate", "faulted")))
    add(_compare_must_be_zero("corpus_gate.invalid", _get_nested(base, "corpus_gate", "invalid"), _get_nested(head, "corpus_gate", "invalid")))
    add(_compare_must_be_true("corpus_gate.gate_passed", _get_nested(base, "corpus_gate", "gate_passed"), _get_nested(head, "corpus_gate", "gate_passed")))
    add(_compare_info("corpus_gate.decompile_p50_ms", _get_nested(base, "corpus_gate", "decompile_p50_ms"), _get_nested(head, "corpus_gate", "decompile_p50_ms"), lower_better=True))
    add(_compare_latency_pct("corpus_gate.decompile_p95_ms", _get_nested(base, "corpus_gate", "decompile_p95_ms"), _get_nested(head, "corpus_gate", "decompile_p95_ms")))
    add(_compare_latency_pct("corpus_gate.decompile_p99_ms", _get_nested(base, "corpus_gate", "decompile_p99_ms"), _get_nested(head, "corpus_gate", "decompile_p99_ms")))
    add(_compare_info("corpus_gate.decompile_max_ms", _get_nested(base, "corpus_gate", "decompile_max_ms"), _get_nested(head, "corpus_gate", "decompile_max_ms"), lower_better=True))
    add(_compare_flat_duration("corpus_gate.wall_s", "corpus_gate", base, head, _get_nested(base, "corpus_gate", "wall_s"), _get_nested(head, "corpus_gate", "wall_s")))

    # Unit & oracle suites
    for name in UNIT_SUITE_NAMES:
        add(_compare_info(f"suites.{name}.passed", _get_nested(base, "suites", name, "passed"), _get_nested(head, "suites", name, "passed")))
        add(_compare_must_be_zero(f"suites.{name}.failed", _get_nested(base, "suites", name, "failed"), _get_nested(head, "suites", name, "failed")))
        skipped = compare_skipped(name, base, head)
        add(DiffRow(*skipped) if skipped is not None else None)
        add(_compare_flat_duration(f"suites.{name}.duration_s", name, base, head, _get_nested(base, "suites", name, "duration_s"), _get_nested(head, "suites", name, "duration_s")))

    # veprof_replay_diff suite
    add(_compare_higher_better_strict("suites.veprof_replay_diff.admitted", _get_nested(base, "suites", "veprof_replay_diff", "admitted"), _get_nested(head, "suites", "veprof_replay_diff", "admitted")))
    add(_compare_higher_better_strict("suites.veprof_replay_diff.exact", _get_nested(base, "suites", "veprof_replay_diff", "exact"), _get_nested(head, "suites", "veprof_replay_diff", "exact")))
    add(_compare_info("suites.veprof_replay_diff.within_tol", _get_nested(base, "suites", "veprof_replay_diff", "within_tol"), _get_nested(head, "suites", "veprof_replay_diff", "within_tol"), lower_better=True))
    add(_compare_must_be_zero("suites.veprof_replay_diff.divergent", _get_nested(base, "suites", "veprof_replay_diff", "divergent"), _get_nested(head, "suites", "veprof_replay_diff", "divergent")))
    add(_compare_must_be_zero("suites.veprof_replay_diff.failed", _get_nested(base, "suites", "veprof_replay_diff", "failed"), _get_nested(head, "suites", "veprof_replay_diff", "failed")))
    add(_compare_flat_duration("suites.veprof_replay_diff.duration_s", "veprof_replay_diff", base, head, _get_nested(base, "suites", "veprof_replay_diff", "duration_s"), _get_nested(head, "suites", "veprof_replay_diff", "duration_s")))

    # Playtest replay (full-replay W18-pinned vs strict-zero fast/diff)
    def _playtest_passed_equiv(section: Any) -> int | None:
        if not isinstance(section, dict):
            return None
        ex = section.get("exact")
        if ex is None:
            return None
        return int(ex) + int(section.get("order_only") or 0) + int(section.get("tolerated") or 0)

    base_is_full = _is_full_playtest_section(base.get("playtest_replay"))
    head_is_full = _is_full_playtest_section(head.get("playtest_replay"))
    if head_is_full:
        if base_is_full:
            add(_compare_higher_better_strict("playtest_replay.admitted", _get_nested(base, "playtest_replay", "admitted"), _get_nested(head, "playtest_replay", "admitted")))
            add(_compare_higher_better_strict("playtest_replay.passed_equiv", _playtest_passed_equiv(base.get("playtest_replay")), _playtest_passed_equiv(head.get("playtest_replay"))))
            add(_compare_info("playtest_replay.exact", _get_nested(base, "playtest_replay", "exact"), _get_nested(head, "playtest_replay", "exact")))
            add(_compare_info("playtest_replay.order_only", _get_nested(base, "playtest_replay", "order_only"), _get_nested(head, "playtest_replay", "order_only"), lower_better=True))
            add(_compare_info("playtest_replay.tolerated", _get_nested(base, "playtest_replay", "tolerated"), _get_nested(head, "playtest_replay", "tolerated"), lower_better=True))
            add(_compare_lower_better_strict("playtest_replay.divergent", _get_nested(base, "playtest_replay", "divergent"), _get_nested(head, "playtest_replay", "divergent")))
            add(_compare_lower_better_strict("playtest_replay.unstable", _get_nested(base, "playtest_replay", "unstable"), _get_nested(head, "playtest_replay", "unstable")))
            add(_compare_lower_better_strict("playtest_replay.loop_cap", _get_nested(base, "playtest_replay", "loop_cap"), _get_nested(head, "playtest_replay", "loop_cap")))
            add(_compare_lower_better_strict("playtest_replay.gpu_hang", _get_nested(base, "playtest_replay", "gpu_hang"), _get_nested(head, "playtest_replay", "gpu_hang")))
            add(_compare_must_be_zero("playtest_replay.failed", _get_nested(base, "playtest_replay", "failed"), _get_nested(head, "playtest_replay", "failed")))
            add(_compare_lower_better_strict("playtest_replay.unadmitted", _get_nested(base, "playtest_replay", "unadmitted"), _get_nested(head, "playtest_replay", "unadmitted")))
            add(_compare_lower_better_strict("playtest_replay.missing", _get_nested(base, "playtest_replay", "missing"), _get_nested(head, "playtest_replay", "missing")))
            add(_compare_flat_duration("playtest_replay.duration_s", "playtest_replay", base, head, _get_nested(base, "playtest_replay", "duration_s"), _get_nested(head, "playtest_replay", "duration_s")))
        else:
            add(_compare_must_be_zero("playtest_replay.failed", None, _get_nested(head, "playtest_replay", "failed")))
        for w18_row in _evaluate_w18_baseline_check(head):
            add(w18_row)
    else:
        if base_is_full and head.get("playtest_replay") is not None:
            add(_compare_must_be_zero("playtest_replay.divergent", None, _get_nested(head, "playtest_replay", "divergent")))
            add(_compare_must_be_zero("playtest_replay.unstable", None, _get_nested(head, "playtest_replay", "unstable")))
            add(_compare_must_be_zero("playtest_replay.loop_cap", None, _get_nested(head, "playtest_replay", "loop_cap")))
            add(_compare_must_be_zero("playtest_replay.gpu_hang", None, _get_nested(head, "playtest_replay", "gpu_hang")))
            add(_compare_must_be_zero("playtest_replay.failed", None, _get_nested(head, "playtest_replay", "failed")))
        else:
            add(_compare_higher_better_strict("playtest_replay.admitted", _get_nested(base, "playtest_replay", "admitted"), _get_nested(head, "playtest_replay", "admitted")))
            add(_compare_higher_better_strict("playtest_replay.passed_equiv", _playtest_passed_equiv(base.get("playtest_replay")), _playtest_passed_equiv(head.get("playtest_replay"))))
            add(_compare_info("playtest_replay.exact", _get_nested(base, "playtest_replay", "exact"), _get_nested(head, "playtest_replay", "exact")))
            add(_compare_info("playtest_replay.order_only", _get_nested(base, "playtest_replay", "order_only"), _get_nested(head, "playtest_replay", "order_only"), lower_better=True))
            add(_compare_info("playtest_replay.tolerated", _get_nested(base, "playtest_replay", "tolerated"), _get_nested(head, "playtest_replay", "tolerated"), lower_better=True))
            add(_compare_must_be_zero("playtest_replay.divergent", _get_nested(base, "playtest_replay", "divergent"), _get_nested(head, "playtest_replay", "divergent")))
            add(_compare_must_be_zero("playtest_replay.unstable", _get_nested(base, "playtest_replay", "unstable"), _get_nested(head, "playtest_replay", "unstable")))
            add(_compare_must_be_zero("playtest_replay.loop_cap", _get_nested(base, "playtest_replay", "loop_cap"), _get_nested(head, "playtest_replay", "loop_cap")))
            add(_compare_must_be_zero("playtest_replay.gpu_hang", _get_nested(base, "playtest_replay", "gpu_hang"), _get_nested(head, "playtest_replay", "gpu_hang")))
            add(_compare_must_be_zero("playtest_replay.failed", _get_nested(base, "playtest_replay", "failed"), _get_nested(head, "playtest_replay", "failed")))
            add(_compare_info("playtest_replay.unadmitted", _get_nested(base, "playtest_replay", "unadmitted"), _get_nested(head, "playtest_replay", "unadmitted"), lower_better=True))
            add(_compare_flat_duration("playtest_replay.duration_s", "playtest_replay", base, head, _get_nested(base, "playtest_replay", "duration_s"), _get_nested(head, "playtest_replay", "duration_s")))
        for w18_row in _evaluate_w18_baseline_check(head):
            add(w18_row)

    # NV compile bench (totals + per-shader Ada SM 8.9 occupancy & SMEM spill)
    add(_compare_latency_pct("nv_compile_bench.total_nvvm_s", _get_nested(base, "nv_compile_bench", "total_nvvm_s"), _get_nested(head, "nv_compile_bench", "total_nvvm_s")))
    add(_compare_spill_bytes("nv_compile_bench.total_smem_spill_bytes", _get_nested(base, "nv_compile_bench", "total_smem_spill_bytes"), _get_nested(head, "nv_compile_bench", "total_smem_spill_bytes")))
    add(_compare_info("nv_compile_bench.max_regs", _get_nested(base, "nv_compile_bench", "max_regs"), _get_nested(head, "nv_compile_bench", "max_regs"), lower_better=True))

    base_shaders = _get_nested(base, "nv_compile_bench", "shaders") or {}
    head_shaders = _get_nested(head, "nv_compile_bench", "shaders") or {}
    for sh_hash in sorted(set(base_shaders.keys()) | set(head_shaders.keys())):
        bsh = base_shaders.get(sh_hash)
        hsh = head_shaders.get(sh_hash)
        b_occ = _shader_occupancy(bsh)
        h_occ = _shader_occupancy(hsh)
        if b_occ is not None or h_occ is not None:
            metric = f"nv_bench.{sh_hash}.occupancy_pct"
            if b_occ is None or h_occ is None:
                add(DiffRow(metric, b_occ, h_occ, "—", STATUS_NA))
            elif h_occ < b_occ - REL_EPS:
                add(DiffRow(metric, b_occ, h_occ, _fmt_delta(b_occ, h_occ, unit="%", pct=False), STATUS_REGRESSED, f"{sh_hash} occupancy dropped {b_occ:.1f}% -> {h_occ:.1f}%"))
            elif h_occ > b_occ + REL_EPS:
                add(DiffRow(metric, b_occ, h_occ, _fmt_delta(b_occ, h_occ, unit="%", pct=False), STATUS_IMPROVED))
            else:
                add(DiffRow(metric, b_occ, h_occ, "0.00%", STATUS_OK))
        b_spill = bsh.get("smem_spill_bytes") if isinstance(bsh, dict) else None
        h_spill = hsh.get("smem_spill_bytes") if isinstance(hsh, dict) else None
        add(_compare_spill_bytes(f"nv_bench.{sh_hash}.smem_spill_bytes", b_spill, h_spill))

    # Live playtest veprof
    add(_compare_fps_pct("live_veprof.steady_fps", _get_nested(base, "live_veprof", "steady_fps"), _get_nested(head, "live_veprof", "steady_fps")))
    add(_compare_latency_pct("live_veprof.frame_p50_ms", _get_nested(base, "live_veprof", "frame_p50_ms"), _get_nested(head, "live_veprof", "frame_p50_ms")))
    add(_compare_latency_pct("live_veprof.frame_p95_ms", _get_nested(base, "live_veprof", "frame_p95_ms"), _get_nested(head, "live_veprof", "frame_p95_ms")))
    add(_compare_info("live_veprof.low_1pct_fps", _get_nested(base, "live_veprof", "low_1pct_fps"), _get_nested(head, "live_veprof", "low_1pct_fps"), pct_threshold=0.03))
    add(_compare_info("live_veprof.prep_p50_ms", _get_nested(base, "live_veprof", "prep_p50_ms"), _get_nested(head, "live_veprof", "prep_p50_ms"), lower_better=True))
    add(_compare_must_be_zero("live_veprof.lto_swapped", _get_nested(base, "live_veprof", "lto_swapped"), _get_nested(head, "live_veprof", "lto_swapped")))
    add(_compare_must_be_zero("live_veprof.pbin_misses", _get_nested(base, "live_veprof", "pbin_misses"), _get_nested(head, "live_veprof", "pbin_misses")))
    add(_compare_info("live_veprof.vram_peak_mib", _get_nested(base, "live_veprof", "vram_peak_mib"), _get_nested(head, "live_veprof", "vram_peak_mib"), lower_better=True))

    # VVL syncval
    add(_compare_must_be_zero("vvl_syncval.hazards", _get_nested(base, "vvl_syncval", "hazards"), _get_nested(head, "vvl_syncval", "hazards")))
    add(_compare_info("vvl_syncval.warnings", _get_nested(base, "vvl_syncval", "warnings"), _get_nested(head, "vvl_syncval", "warnings"), lower_better=True))
    add(_compare_flat_duration("vvl_syncval.duration_s", "vvl_syncval", base, head, _get_nested(base, "vvl_syncval", "duration_s"), _get_nested(head, "vvl_syncval", "duration_s")))

    # Extensible per-profile timings
    base_timings = base.get("timings") if isinstance(base.get("timings"), dict) else {}
    head_timings = head.get("timings") if isinstance(head.get("timings"), dict) else {}
    for key in sorted(set(base_timings.keys()) | set(head_timings.keys())):
        bt = base_timings.get(key)
        ht = head_timings.get(key)
        b_s = bt.get("duration_s") if isinstance(bt, dict) else None
        h_s = ht.get("duration_s") if isinstance(ht, dict) else None
        add(_compare_duration_load_aware(f"timings.{key}", b_s, h_s, bt, ht))

    # Offline GPU executable properties census (require matching population so filtered subsets cannot certify;
    # if the primary base row carries no census, fall back to the most recent prior certified census row).
    ges_base = base if base.get("gpu_exec_stats") is not None else (prior_exec_stats_base or base)
    b_pc = _get_nested(ges_base, "gpu_exec_stats", "pipeline_count")
    h_pc = _get_nested(head, "gpu_exec_stats", "pipeline_count")
    if b_pc is None or h_pc is None:
        add(DiffRow("gpu_exec_stats.pipeline_count", b_pc, h_pc, "—", STATUS_NA))
    elif h_pc != b_pc:
        add(DiffRow(
            "gpu_exec_stats.pipeline_count",
            b_pc,
            h_pc,
            _fmt_delta(b_pc, h_pc, pct=False),
            STATUS_REGRESSED,
            f"gpu_exec_stats census population mismatch: base={b_pc} vs head={h_pc}",
        ))
    else:
        add(DiffRow("gpu_exec_stats.pipeline_count", b_pc, h_pc, "0", STATUS_OK))
    add(_compare_spill_bytes("gpu_exec_stats.total_smem_spill_bytes", _get_nested(ges_base, "gpu_exec_stats", "total_smem_spill_bytes"), _get_nested(head, "gpu_exec_stats", "total_smem_spill_bytes")))
    add(_compare_lower_better_strict("gpu_exec_stats.occupancy_tiers.gt_168", _get_nested(ges_base, "gpu_exec_stats", "occupancy_tiers", "gt_168"), _get_nested(head, "gpu_exec_stats", "occupancy_tiers", "gt_168")))
    add(_compare_regs_ada_tier("gpu_exec_stats.p95_regs", _get_nested(ges_base, "gpu_exec_stats", "p95_regs"), _get_nested(head, "gpu_exec_stats", "p95_regs")))
    add(_compare_info("gpu_exec_stats.max_regs", _get_nested(ges_base, "gpu_exec_stats", "max_regs"), _get_nested(head, "gpu_exec_stats", "max_regs"), lower_better=True))

    return DiffResult(rows=rows)


def format_diff_markdown(
    base: dict[str, Any], head: dict[str, Any], result: DiffResult, title_tag: str | None = None
) -> str:
    """Format a DiffResult as a Markdown delta table."""
    heading = f"Cert Diff ({title_tag})" if title_tag else "Cert Diff"
    evidence_warnings = [*_row_warnings(base, "baseline"), *_row_warnings(head, "head")]
    lines = [
        f"### {heading}: `{base['cert_id']}` ({base.get('commit_sha') or '—'}, {base['verdict']}) -> `{head['cert_id']}` ({head.get('commit_sha') or '—'}, {head['verdict']})",
        f"Host load: base `{format_host_load(base.get('host_load'))}` | head `{format_host_load(head.get('host_load'))}`",
        "",
        *[line for warning in evidence_warnings for line in (warning, "")],
        "| Metric | Base | Head | Delta | Status |",
        "|---|---:|---:|---:|---|",
    ]
    for row in result.rows:
        if row.metric.endswith(".occupancy_pct"):
            unit = "%"
        elif (
            row.metric.startswith("timings.")
            or row.metric.endswith("_duration_s")
            or row.metric.endswith(".duration_s")
            or row.metric.endswith(".wall_s")
        ):
            unit = "s"
        else:
            unit = ""
        lines.append(
            f"| `{row.metric}` | {_fmt_val(row.base_val, unit)} | {_fmt_val(row.head_val, unit)} | {row.delta} | {row.status} |"
        )
    regs = result.regressions
    lines.append("")
    if regs:
        summary = "; ".join(r.reason or r.metric for r in regs)
        lines.append(f"**Result:** {len(regs)} regression(s) detected: {summary}")
    else:
        lines.append("**Result:** 0 regressions")
    if result.warnings:
        summary = "; ".join(
            f"{r.metric} {_fmt_val(r.base_val)} -> {_fmt_val(r.head_val)}: {r.status}" for r in result.warnings
        )
        lines.append(f"**Warnings:** {len(result.warnings)} (not regressions): {summary}")
    return "\n".join(lines)


def _fmt_isa(entry: dict[str, Any]) -> str:
    isa = entry.get("isa_matrix")
    if not isa:
        return "—"
    sp = isa.get("strict_passed")
    st = isa.get("strict_total")
    np = isa.get("nvobs_passed")
    nt = isa.get("nvobs_total")
    parts = []
    if sp is not None:
        parts.append(f"{sp}/{st}" if st is not None else str(sp))
    if np is not None:
        parts.append(f"{np}/{nt}" if nt is not None else str(np))
    return "+".join(parts) if parts else "—"


def _fmt_corpus(entry: dict[str, Any]) -> str:
    cg = entry.get("corpus_gate")
    if not cg:
        return "—"
    extras = []
    if cg.get("refused"):
        extras.append(f"r={cg['refused']}")
    if cg.get("panics"):
        extras.append(f"p={cg['panics']}")
    if cg.get("faulted"):
        extras.append(f"f={cg['faulted']}")
    if cg.get("invalid"):
        extras.append(f"inv={cg['invalid']}")
    if cg.get("gate_passed") is False:
        extras.append("FAIL")
    if cg.get("translated") is None:
        return ",".join(extras) if extras else "—"
    base = f"{cg['translated']}/{cg['total']}" if cg.get("total") is not None else str(cg["translated"])
    return f"{base} ({','.join(extras)})" if extras else base


def _fmt_suites(entry: dict[str, Any]) -> str:
    suites = entry.get("suites")
    if not suites:
        return "—"
    unit_passed = 0
    unit_seen = False
    total_failed = 0
    for name in UNIT_SUITE_NAMES:
        s = suites.get(name)
        if s:
            if s.get("passed") is not None:
                unit_passed += s["passed"]
                unit_seen = True
            if s.get("failed") is not None:
                total_failed += s["failed"]
    rd = suites.get("veprof_replay_diff")
    diff_str = ""
    if rd:
        if rd.get("failed") is not None:
            total_failed += rd["failed"]
        if rd.get("exact") is not None and rd.get("admitted") is not None:
            diff_str = f", {rd['exact']}/{rd['admitted']}d"
    if not unit_seen and not diff_str:
        return "—"
    head = f"{unit_passed}u{diff_str}" if unit_seen else diff_str.lstrip(", ")
    skipped = format_skipped(entry)
    return f"{head} ({total_failed}F, {skipped})" if skipped else f"{head} ({total_failed}F)"


def _fmt_replay(entry: dict[str, Any]) -> str:
    pr = entry.get("playtest_replay")
    if not pr:
        return "—"
    ex = pr.get("exact")
    ad = pr.get("admitted")
    if ex is None and ad is None:
        return "—"
    core = f"{ex if ex is not None else '?'}/{ad if ad is not None else '?'}"
    flags = []
    if pr.get("divergent"):
        flags.append(f"D={pr['divergent']}")
    if pr.get("unstable"):
        flags.append(f"U={pr['unstable']}")
    if pr.get("loop_cap"):
        flags.append(f"L={pr['loop_cap']}")
    if pr.get("gpu_hang"):
        flags.append(f"H={pr['gpu_hang']}")
    if pr.get("failed"):
        flags.append(f"F={pr['failed']}")
    timing = _stored_w18_timing_row(entry)
    if timing is not None and timing.status.startswith(STATUS_REGRESSED):
        flags.append("time unverifiable" if timing.status == STATUS_UNVERIFIABLE else "time>110%")
    return f"{core} ({','.join(flags)})" if flags else core


def _fmt_suites_duration(entry: dict[str, Any]) -> str:
    suites = entry.get("suites")
    if isinstance(suites, dict):
        durs = [
            float(s["duration_s"])
            for s in suites.values()
            if isinstance(s, dict) and s.get("duration_s") is not None
        ]
        if durs:
            return f"{sum(durs):.1f}"
    timings = entry.get("timings")
    if isinstance(timings, dict) and timings:
        durs = [float(t["duration_s"]) for t in timings.values() if isinstance(t, dict) and t.get("duration_s") is not None]
        if durs:
            return f"{sum(durs):.1f}"
    return "—"


def format_summary_markdown(entries: list[dict[str, Any]], last: int | None = None) -> str:
    """Format recent cert ledger entries as a compact Markdown trend table."""
    if not entries:
        return "No entries in ledger."
    shown = entries[-last:] if (last is not None and last > 0) else entries
    lines = [
        "| Cert ID | Commit | Verdict | ISA | Corpus | Suites | Suites s | Replay | NVVM s | Steady FPS | Frame p50/p95 | LTO/pbin | VRAM MiB |",
        "|---|---|---|---|---|---|---:|---|---:|---:|---:|---|---:|",
    ]
    for e in shown:
        nv = e.get("nv_compile_bench") or {}
        lv = e.get("live_veprof") or {}
        nvvm = _fmt_val(nv.get("total_nvvm_s"))
        fps = _fmt_val(lv.get("steady_fps"))
        p50, p95 = lv.get("frame_p50_ms"), lv.get("frame_p95_ms")
        frame_ms = f"{_fmt_val(p50)}/{_fmt_val(p95)}" if (p50 is not None or p95 is not None) else "—"
        lto, pbin = lv.get("lto_swapped"), lv.get("pbin_misses")
        lto_pbin = f"{lto if lto is not None else '—'}/{pbin if pbin is not None else '—'}" if (lto is not None or pbin is not None) else "—"
        vram = _fmt_val(lv.get("vram_peak_mib"))
        lines.append(
            f"| `{e['cert_id']}` | `{e.get('commit_sha') or '—'}` | `{e['verdict']}`{_row_flag(e)} | {_fmt_isa(e)} | {_fmt_corpus(e)} | {_fmt_suites(e)} | {_fmt_suites_duration(e)} | {_fmt_replay(e)} | {nvvm} | {fps} | {frame_ms} | {lto_pbin} | {vram} |"
        )
    for e in shown:
        for warning in _row_warnings(e, "row"):
            lines.extend(["", warning])
    return "\n".join(lines)


def _find_entry(entries: list[dict[str, Any]], cert_id: str) -> tuple[int, dict[str, Any]]:
    for idx, e in enumerate(entries):
        if e["cert_id"] == cert_id:
            return idx, e
    raise ValueError(f"cert_id {cert_id!r} not found in ledger")


def _find_prior_certified(
    entries: list[dict[str, Any]], before_idx: int, section: str | None = None
) -> dict[str, Any] | None:
    for idx in range(before_idx - 1, -1, -1):
        if _is_certified_baseline(entries[idx]) and (section is None or isinstance(entries[idx].get(section), dict)):
            return entries[idx]
    return None


def _parse_cli_timing(spec: str, loads: RunLoads) -> tuple[str, dict[str, Any]]:
    key, sep, dur_raw = spec.partition("=")
    if sep != "=":
        raise ValueError(f"--timing must have format '<suite>@<profile>=<duration_s>', got {spec!r}")
    canon_key = _validate_timing_key(key.strip())
    try:
        dur = float(dur_raw.strip())
    except ValueError as exc:
        raise ValueError(f"--timing {canon_key}: invalid duration_s {dur_raw!r}") from exc
    if not math.isfinite(dur) or dur < 0:
        raise ValueError(f"--timing {canon_key}: duration_s must be finite and non-negative, got {dur_raw!r}")
    return canon_key, {"duration_s": dur, **loads.for_timing(canon_key)}


def _populate_and_require_record_timings(
    merged: dict[str, Any],
    loads: RunLoads,
    profile: str,
    cli_timings: list[str],
) -> None:
    if not PROFILE_NAME_RE.fullmatch(profile):
        raise ValueError(f"--profile must be non-empty without whitespace or '@', got {profile!r}")
    raw_timings_obj = merged.get("timings")
    if raw_timings_obj is not None and not isinstance(raw_timings_obj, dict):
        raise ValueError("timings: expected object or null")
    raw_timings: dict[str, dict[str, Any]] = {}
    if isinstance(raw_timings_obj, dict):
        for k, v in raw_timings_obj.items():
            canon_k = _validate_timing_key(k)
            if not isinstance(v, dict):
                raise ValueError(f"timings.{canon_k}: expected object")
            raw_timings[canon_k] = {"duration_s": v.get("duration_s"), **loads.for_timing(canon_k, v)}
    for spec in cli_timings:
        k, rec = _parse_cli_timing(spec, loads)
        raw_timings[k] = rec

    for suite_name, path in _structured_duration_sources():
        if not _structured_suite_present(merged, suite_name):
            continue
        if any(k.startswith(f"{suite_name}@") for k in raw_timings):
            continue
        if suite_name == "playtest_replay" and any(
            k.startswith("playtest_replay_full_") or k.startswith("playtest_replay_fast_") for k in raw_timings
        ):
            continue
        dur = _get_nested(merged, *path)
        if dur is None:
            raise ValueError(
                f"{'.'.join(path)} is required non-null on newly recorded runs "
                f"(or supply timings['{suite_name}@<profile>'] / --timing {suite_name}@<profile>=<s_val>)"
            )
        key = f"{suite_name}@{profile}"
        raw_timings[key] = {"duration_s": float(dur), **loads.for_timing(key)}

    if not raw_timings:
        raise ValueError(
            "every newly recorded run must record at least one non-null duration_s "
            "(via timings, --timing <suite>@<profile>=<duration_s>, or suite duration_s)"
        )
    merged["timings"] = _canonicalize_timings(raw_timings)
    loads.require_all_used(merged["timings"])


def _full_playtest_loads(
    metrics_timings: Any, cli_timings: list[str], profile: str, loads: RunLoads
) -> list[dict[str, Any]]:
    """Loads of every timing in this row that may be the full playtest being recorded."""
    given = metrics_timings if isinstance(metrics_timings, dict) else {}
    keys = {*given, *(spec.partition("=")[0].strip() for spec in cli_timings)}
    full = sorted(k for k in keys if k.startswith(("playtest_replay_full_", "playtest_replay@"))) or [
        f"playtest_replay@{profile}"
    ]
    return [loads.for_timing(k, given[k] if isinstance(given.get(k), dict) else None) for k in full]


def _cmd_record(args: argparse.Namespace) -> int:
    ledger_path = Path(args.ledger)
    entries = read_ledger(ledger_path)

    bootstrap_set: set[str] = {_validate_timing_key(k) for k in (args.bootstrap_new_profile or [])}

    merged: dict[str, Any] = {}
    meta_hints: dict[str, str] = {}

    if args.corpus_gate_file:
        cg_text = Path(args.corpus_gate_file).read_text(encoding="utf-8")
        merged = deep_merge_non_null(merged, {"corpus_gate": parse_corpus_gate(cg_text)})

    if args.playtest_replay_json:
        pr_data = json.loads(Path(args.playtest_replay_json).read_text(encoding="utf-8"))
        merged = deep_merge_non_null(merged, {"playtest_replay": parse_playtest_replay(pr_data)})

    if args.nv_bench_file:
        nv_text = Path(args.nv_bench_file).read_text(encoding="utf-8")
        nv_data, hints = parse_nv_bench(nv_text)
        meta_hints.update(hints)
        merged = deep_merge_non_null(merged, {"nv_compile_bench": nv_data})

    if args.veprof_summary_file:
        vp_text = Path(args.veprof_summary_file).read_text(encoding="utf-8")
        vp_data, hints = parse_veprof_summary(vp_text)
        meta_hints.update(hints)
        merged = deep_merge_non_null(merged, {"live_veprof": vp_data})

    if args.vvl_syncval_json:
        vvl_data = json.loads(Path(args.vvl_syncval_json).read_text(encoding="utf-8"))
        merged = deep_merge_non_null(merged, {"vvl_syncval": parse_vvl_syncval(vvl_data)})

    if args.gpu_exec_stats_json:
        ges_data = json.loads(Path(args.gpu_exec_stats_json).read_text(encoding="utf-8"))
        merged = deep_merge_non_null(merged, {"gpu_exec_stats": parse_gpu_exec_stats(ges_data)})

    if args.metrics_json:
        metrics_data = json.loads(Path(args.metrics_json).read_text(encoding="utf-8"))
        if not isinstance(metrics_data, dict):
            raise ValueError("--metrics-json must contain a JSON object")
        merged = deep_merge_non_null(merged, metrics_data)

    for key, val in meta_hints.items():
        if merged.get(key) is None:
            merged[key] = val

    cli_overrides = {
        "cert_id": args.cert_id,
        "commit_sha": args.commit,
        "timestamp_utc": args.timestamp,
        "verdict": args.verdict,
        "gpu": args.gpu,
        "driver": args.driver,
        "notes": args.notes,
    }
    for key, val in cli_overrides.items():
        if val is not None:
            merged[key] = val

    if "host_load" in merged and merged["host_load"] is None and args.load_avg is None and args.cpu_count is None:
        raise ValueError("host_load: explicit null is forbidden on newly recorded runs")

    loads = RunLoads.resolve(
        run_files=[Path(p) for p in args.run_file or []],
        metrics_load=merged.get("host_load"),
        metrics_timings=merged.get("timings"),
        load_avg=args.load_avg,
        cpu_count=args.cpu_count,
    )
    merged["host_load"] = loads.row_load

    if args.playtest_replay_jsonl and not isinstance(merged.get("playtest_replay"), dict):
        raise ValueError("--playtest-replay-jsonl requires --playtest-replay-json or playtest_replay in --metrics-json")

    if _get_nested(merged, "playtest_replay", "w18_baseline_check") is not None:
        raise ValueError("playtest_replay.w18_baseline_check is computed by record; remove it from the input files")

    if isinstance(merged.get("playtest_replay"), dict) and (
        _is_full_playtest_section(merged["playtest_replay"]) or args.playtest_replay_jsonl
    ):
        if args.playtest_replay_jsonl:
            cur_mode = merged["playtest_replay"].get("mode")
            if cur_mode is None:
                merged["playtest_replay"]["mode"] = "full_playtest"
            elif cur_mode != "full_playtest":
                raise ValueError(f"--playtest-replay-jsonl cannot be used with playtest_replay.mode={cur_mode!r}")
        cand_jsonl_path: Path | None = None
        if args.playtest_replay_jsonl:
            cand_jsonl_path = Path(args.playtest_replay_jsonl)
        elif args.playtest_replay_json:
            sibling = Path(args.playtest_replay_json).with_suffix(".jsonl")
            cand_jsonl_path = sibling if sibling.is_file() else None
        check = evaluate_full_playtest_against_baseline(
            merged["playtest_replay"],
            cand_jsonl_path,
            baseline_json_path=Path(args.playtest_baseline_json),
            baseline_jsonl_path=Path(args.playtest_baseline_jsonl),
            candidate_host_loads=_full_playtest_loads(merged.get("timings"), args.timing or [], args.profile, loads),
        )
        merged["playtest_replay"]["w18_baseline_check"] = check
        if check["candidate_summed_duration_s"] is not None:
            merged["playtest_replay"]["summed_case_duration_s"] = check["candidate_summed_duration_s"]
            if merged["playtest_replay"].get("duration_s") is None:
                merged["playtest_replay"]["duration_s"] = check["candidate_summed_duration_s"]

    _populate_and_require_record_timings(merged, loads, args.profile, args.timing or [])
    entry = canonicalize_entry(merged)
    require_certifiable(entry)
    loads.require_usable(entry, entries)

    existing_idx = next((i for i, e in enumerate(entries) if e["cert_id"] == entry["cert_id"]), None)
    if existing_idx is not None and not args.replace:
        raise ValueError(f"cert_id {entry['cert_id']!r} already exists in {ledger_path}; pass --replace to overwrite")
    target_idx = existing_idx if existing_idx is not None else len(entries)

    missing_baselines = [
        key
        for key in sorted((entry.get("timings") or {}).keys())
        if find_comparable_predecessor(entries, target_idx, key) is None and key not in bootstrap_set
    ]
    if missing_baselines:
        flags = " ".join(f"--bootstrap-new-profile {k}" for k in missing_baselines)
        raise ValueError(
            f"missing comparable load-recorded predecessor for timing profile(s): {', '.join(missing_baselines)}; "
            f"pass {flags} to record their first measured baseline"
        )

    sim_entries = list(entries)
    if existing_idx is not None:
        sim_entries[existing_idx] = entry
        head_idx = existing_idx
    else:
        sim_entries.append(entry)
        head_idx = len(sim_entries) - 1

    abs_failures = evaluate_absolute_failures(entry)
    timing_result = evaluate_timings_gate(sim_entries, head_idx, bootstrap_set)

    prior_cert = _find_prior_certified(sim_entries, head_idx)
    prior_cert_ges = _find_prior_certified(sim_entries, head_idx, "gpu_exec_stats")
    primary_base: dict[str, Any] | None = None
    primary_tag: str | None = None
    if args.base_certified:
        primary_base = prior_cert
        primary_tag = "--base-certified"
        if primary_base is None and head_idx > 0:
            print("No prior `certified` baseline found; diffing against immediately preceding entry.", file=sys.stderr)
            primary_base = sim_entries[head_idx - 1]
            primary_tag = None
    elif head_idx > 0:
        primary_base = sim_entries[head_idx - 1]

    primary_result = (
        evaluate_diff(primary_base, entry, prior_exec_stats_base=prior_cert_ges)
        if primary_base is not None
        else None
    )
    cert_result = (
        evaluate_diff(prior_cert, entry, prior_exec_stats_base=prior_cert_ges)
        if not args.base_certified
        and prior_cert is not None
        and (primary_base is None or prior_cert["cert_id"] != primary_base["cert_id"])
        else None
    )

    has_gate_failure = bool(abs_failures) or bool(timing_result.regressions) or bool(primary_result and primary_result.regressions)
    requested_certified = entry["verdict"] == "certified"
    if has_gate_failure and requested_certified:
        entry = dict(entry)
        entry["verdict"] = "failed"
        sim_entries[head_idx] = entry
        print(
            f"cert_ledger: downgrading `{entry['cert_id']}` verdict from 'certified' to 'failed' due to gate failure(s); "
            "failed runs cannot become --base-certified baselines.",
            file=sys.stderr,
        )

    if existing_idx is not None:
        entries[existing_idx] = entry
        replace_ledger_entry(ledger_path, existing_idx, entry)
    else:
        append_ledger_entry(ledger_path, entry)
        entries.append(entry)

    print(f"Recorded `{entry['cert_id']}` into {ledger_path} ({len(entries)} total entries).")
    for line in loads.describe_runs():
        print(line)

    if abs_failures:
        print()
        print(format_absolute_failures_markdown(entry, abs_failures))

    print()
    print(format_timing_gate_markdown(entry, timing_result))

    if primary_base is not None and primary_result is not None:
        print()
        print(format_diff_markdown(primary_base, entry, primary_result, title_tag=primary_tag))

    if prior_cert is not None and cert_result is not None:
        print()
        print(format_diff_markdown(prior_cert, entry, cert_result, title_tag="Historical --base-certified"))

    if has_gate_failure and (args.fail_on_regression or requested_certified):
        return 1
    return 0


def _cmd_diff(args: argparse.Namespace) -> int:
    ledger_path = Path(args.ledger)
    entries = read_ledger(ledger_path)
    if not entries:
        raise ValueError(f"ledger {ledger_path} has no entries")

    bootstrap_set: set[str] = {_validate_timing_key(k) for k in (args.bootstrap_new_profile or [])}

    if args.base_certified and args.base_id and args.head_id:
        raise ValueError("--base-certified cannot be combined with explicit BASE_ID and HEAD_ID")

    primary_tag: str | None = None
    if args.base_certified:
        if args.base_id:
            head_idx, head_entry = _find_entry(entries, args.base_id)
        else:
            head_idx, head_entry = len(entries) - 1, entries[-1]
        base_entry = _find_prior_certified(entries, head_idx)
        if base_entry is None:
            raise ValueError(f"no prior certified baseline found before {head_entry['cert_id']!r}")
        primary_tag = "--base-certified"
    elif args.base_id and args.head_id:
        _, base_entry = _find_entry(entries, args.base_id)
        head_idx, head_entry = _find_entry(entries, args.head_id)
    elif args.base_id:
        _, base_entry = _find_entry(entries, args.base_id)
        head_idx, head_entry = len(entries) - 1, entries[-1]
    else:
        if len(entries) < 2:
            raise ValueError(f"ledger {ledger_path} needs at least 2 entries for default diff (found {len(entries)})")
        base_entry = entries[-2]
        head_idx, head_entry = len(entries) - 1, entries[-1]

    abs_failures = evaluate_absolute_failures(head_entry)
    if abs_failures:
        print(format_absolute_failures_markdown(head_entry, abs_failures))
        print()

    timing_result = evaluate_timings_gate(entries, head_idx, bootstrap_set)
    print(format_timing_gate_markdown(head_entry, timing_result))
    print()

    prior_cert_ges = _find_prior_certified(entries, head_idx, "gpu_exec_stats")
    result = evaluate_diff(base_entry, head_entry, prior_exec_stats_base=prior_cert_ges)
    print(format_diff_markdown(base_entry, head_entry, result, title_tag=primary_tag))

    if not args.base_certified:
        prior_cert = _find_prior_certified(entries, head_idx)
        if prior_cert is not None and prior_cert["cert_id"] != base_entry["cert_id"]:
            cert_result = evaluate_diff(prior_cert, head_entry, prior_exec_stats_base=prior_cert_ges)
            print()
            print(format_diff_markdown(prior_cert, head_entry, cert_result, title_tag="Historical --base-certified"))

    if args.fail_on_regression and (abs_failures or timing_result.regressions or result.regressions):
        return 1
    return 0


def _cmd_summary(args: argparse.Namespace) -> int:
    ledger_path = Path(args.ledger)
    entries = read_ledger(ledger_path)
    print(format_summary_markdown(entries, last=args.last))
    return 0


def _cmd_run(args: argparse.Namespace) -> int:
    return observe_run([_validate_timing_key(key) for key in args.suite], Path(args.out), args.argv)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="cert_ledger.py",
        description="Per-cert metrics ledger and regression detector.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_run = sub.add_parser(
        "run",
        help="Run a suite and observe it: load before the start, start, end, wall time and exit code.",
        usage="cert_ledger.py run --suite SUITE@PROFILE [--suite SUITE@PROFILE ...] --out FILE -- COMMAND [ARG ...]",
        epilog=RUN_RULES,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p_run.add_argument(
        "--suite",
        action="append",
        required=True,
        metavar="SUITE@PROFILE",
        help="Timing this command produces; repeat it when one command yields several.",
    )
    p_run.add_argument("--out", required=True, metavar="FILE", help="Run file to write for `record --run-file`.")
    p_run.add_argument("argv", nargs=argparse.REMAINDER, metavar="-- COMMAND", help="Command to run; its exit code is returned.")
    p_run.set_defaults(func=_cmd_run)

    p_rec = sub.add_parser(
        "record",
        help="Record a cert run into the JSONL ledger and print diff vs baseline.",
        epilog=RUN_RULES,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p_rec.add_argument("--ledger", default=str(DEFAULT_LEDGER_PATH), help="Path to JSONL ledger file.")
    p_rec.add_argument("--cert-id", help="Unique cert run ID (e.g. w19-abcd1234).")
    p_rec.add_argument("--commit", help="Git commit SHA.")
    p_rec.add_argument("--timestamp", help="UTC ISO-8601 timestamp (default: now UTC).")
    p_rec.add_argument("--verdict", choices=VALID_VERDICTS, help="Cert verdict. `certified` needs a result in at least one metric group and `skipped` for every unit suite.")
    p_rec.add_argument("--gpu", help="GPU model name.")
    p_rec.add_argument("--driver", help="GPU driver version.")
    p_rec.add_argument("--notes", help="Free-form notes.")
    p_rec.add_argument(
        "--run-file",
        action="append",
        default=[],
        metavar="FILE",
        help="Run file written by `run`; the only source of load credit, for the timings it names (repeatable).",
    )
    p_rec.add_argument("--load-avg", type=float, default=None, help="Row-level 1-minute host load average to store; it never adjusts a duration.")
    p_rec.add_argument("--cpu-count", type=int, default=None, help="Row-level host CPU count to store; it never adjusts a duration.")
    p_rec.add_argument("--profile", default="default", help="Profile suffix for mirrored '<suite>@<profile>' timings (default: default).")
    p_rec.add_argument("--timing", action="append", default=[], metavar="SUITE@PROFILE=DURATION_S", help="Record an explicit timing entry (repeatable).")
    p_rec.add_argument(
        "--bootstrap-new-profile",
        action="append",
        default=[],
        metavar="SUITE@PROFILE",
        help="Allow first baseline recording for '<suite>@<profile>' when no comparable load-recorded predecessor exists (repeatable).",
    )
    p_rec.add_argument("--replace", action="store_true", help="Replace existing entry with matching cert_id.")
    p_rec.add_argument("--base-certified", action="store_true", help="Diff against last certified baseline.")
    p_rec.add_argument("--fail-on-regression", action="store_true", help="Exit 1 if regressions are detected.")
    p_rec.add_argument("--metrics-json", help="Path to partial/full metrics JSON file.")
    p_rec.add_argument("--playtest-replay-json", help="Path to playtest replay / DiffSweepReport JSON file.")
    p_rec.add_argument(
        "--playtest-replay-jsonl",
        help="Path to candidate full-playtest per-case JSONL evidence (auto-discovers sibling .jsonl if omitted).",
    )
    p_rec.add_argument(
        "--playtest-baseline-json",
        default=str(DEFAULT_W18_PLAYTEST_JSON),
        help="Path to pinned W18 full-playtest baseline summary JSON.",
    )
    p_rec.add_argument(
        "--playtest-baseline-jsonl",
        default=str(DEFAULT_W18_PLAYTEST_JSONL),
        help="Path to pinned W18 full-playtest baseline per-case JSONL.",
    )
    p_rec.add_argument("--veprof-summary-file", help="Path to `vesuvite prof summary` stdout text file.")
    p_rec.add_argument("--nv-bench-file", help="Path to `nv_compute_compile_bench` stdout text file.")
    p_rec.add_argument(
        "--corpus-gate-file",
        help="Path to `corpus-gate` stdout text, parity JSON, or decompile-bench JSON file.",
    )
    p_rec.add_argument("--vvl-syncval-json", help="Path to VVL syncval JSON report.")
    p_rec.add_argument("--gpu-exec-stats-json", help="Path to offline VK_KHR_pipeline_executable_properties census JSON.")
    p_rec.set_defaults(func=_cmd_record)

    p_diff = sub.add_parser("diff", help="Diff two cert entries and flag regressions.")
    p_diff.add_argument("--ledger", default=str(DEFAULT_LEDGER_PATH), help="Path to JSONL ledger file.")
    p_diff.add_argument("--base-certified", action="store_true", help="Use last certified entry before head as base.")
    p_diff.add_argument("--fail-on-regression", action="store_true", help="Exit 1 if regressions are detected.")
    p_diff.add_argument(
        "--bootstrap-new-profile",
        action="append",
        default=[],
        metavar="SUITE@PROFILE",
        help="Acknowledge '<suite>@<profile>' as a first baseline when no comparable load-recorded predecessor exists (repeatable).",
    )
    p_diff.add_argument("base_id", nargs="?", help="Base cert_id (or head cert_id when --base-certified is set).")
    p_diff.add_argument("head_id", nargs="?", help="Head cert_id (defaults to latest entry).")
    p_diff.set_defaults(func=_cmd_diff)

    p_sum = sub.add_parser("summary", help="Print a compact Markdown trend table of recent cert entries.")
    p_sum.add_argument("--ledger", default=str(DEFAULT_LEDGER_PATH), help="Path to JSONL ledger file.")
    p_sum.add_argument("--last", type=int, default=None, help="Show only the last N entries.")
    p_sum.set_defaults(func=_cmd_summary)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except (ValueError, OSError, json.JSONDecodeError) as exc:
        print(f"cert_ledger error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
