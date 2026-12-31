"""Evidence a certified ledger row must carry: metric groups and skipped-test counts."""

from __future__ import annotations

from typing import Any

METRIC_GROUPS = (
    "isa_matrix",
    "corpus_gate",
    "suites",
    "playtest_replay",
    "nv_compile_bench",
    "live_veprof",
    "vvl_syncval",
    "gpu_exec_stats",
)
UNIT_SUITE_NAMES = (
    "vk_smoke",
    "shader_math_oracle",
    "shader_graphics_oracle",
    "veprof_replay_unit",
    "veprof_live_replay_acceptance",
)
# Timings and skip counts say nothing about what passed.
NON_RESULT_FIELDS = frozenset({
    "duration_s",
    "strict_duration_s",
    "nvobs_duration_s",
    "summed_case_duration_s",
    "wall_s",
    "skipped",
})

NO_METRICS_FLAG = "⚠ NO METRICS"
UNKNOWN = "unknown"
STATUS_WARNING = "WARNING"
STATUS_WARNING_SKIPPED_ROSE = f"{STATUS_WARNING} (more tests skipped)"
STATUS_WARNING_SKIPPED_UNKNOWN = f"{STATUS_WARNING} (skipped count no longer recorded)"
STATUS_INFO_SKIPPED_UNKNOWN = "INFO (skipped count unknown)"


def _has_result(value: Any) -> bool:
    """True for any number or flag; names, paths and baseline metadata never count, at any depth."""
    if isinstance(value, dict):
        return any(_has_result(v) for k, v in value.items() if k not in NON_RESULT_FIELDS and "baseline" not in k)
    if isinstance(value, list):
        return any(_has_result(v) for v in value)
    return value is not None and not isinstance(value, str)


def lacks_metrics(entry: dict[str, Any]) -> bool:
    """True when no metric group of the row holds a single result."""
    return not any(_has_result(entry.get(group)) for group in METRIC_GROUPS)


def is_certified_without_metrics(entry: dict[str, Any]) -> bool:
    return entry.get("verdict") == "certified" and lacks_metrics(entry)


def _unit_suite(entry: dict[str, Any], name: str) -> dict[str, Any] | None:
    suites = entry.get("suites")
    suite = suites.get(name) if isinstance(suites, dict) else None
    return suite if isinstance(suite, dict) else None


def require_certifiable(entry: dict[str, Any]) -> None:
    """Refuse a new certified row without metrics or without skipped counts."""
    if entry.get("verdict") != "certified":
        return
    if lacks_metrics(entry):
        raise ValueError(
            "refusing verdict 'certified': no metric group holds a result; all of these are null "
            f"(timings alone do not count): {', '.join(METRIC_GROUPS)}"
        )
    missing = [
        f"suites.{name}.skipped"
        for name in UNIT_SUITE_NAMES
        if (suite := _unit_suite(entry, name)) is not None and suite.get("skipped") is None
    ]
    if missing:
        raise ValueError(
            f"refusing verdict 'certified': {', '.join(missing)} required "
            "(non-negative integer; count Rust 'ignored' tests as skipped)"
        )


def no_metrics_warning(entry: dict[str, Any], role: str) -> str | None:
    if not is_certified_without_metrics(entry):
        return None
    return (
        f"**{NO_METRICS_FLAG}:** {role} `{entry['cert_id']}` is certified although it records no result in any "
        "metric group; it proves nothing beyond its timings."
    )


def format_skipped(entry: dict[str, Any]) -> str:
    """Total skipped tests over the recorded unit suites; empty when there are none."""
    counts = [s.get("skipped") for name in UNIT_SUITE_NAMES if (s := _unit_suite(entry, name)) is not None]
    if not counts:
        return ""
    known = [c for c in counts if c is not None]
    if not known:
        return f"skipped {UNKNOWN}"
    suffix = f"+{UNKNOWN}" if len(known) < len(counts) else ""
    return f"skipped {sum(known)}{suffix}"


def compare_skipped(name: str, base: dict[str, Any], head: dict[str, Any]) -> tuple[str, Any, Any, str, str] | None:
    """Diff row (metric, base, head, delta, status) for one suite's skipped count."""
    b_suite, h_suite = _unit_suite(base, name), _unit_suite(head, name)
    if b_suite is None and h_suite is None:
        return None
    metric = f"suites.{name}.skipped"
    b_val = None if b_suite is None else b_suite.get("skipped")
    h_val = None if h_suite is None else h_suite.get("skipped")
    b_show = UNKNOWN if b_suite is not None and b_val is None else b_val
    h_show = UNKNOWN if h_suite is not None and h_val is None else h_val
    if b_suite is None or h_suite is None:
        return metric, b_show, h_show, "—", "N/A"
    if h_val is None:
        status = STATUS_INFO_SKIPPED_UNKNOWN if b_val is None else STATUS_WARNING_SKIPPED_UNKNOWN
        return metric, b_show, h_show, "—", status
    if b_val is None:
        return metric, b_show, h_show, "—", STATUS_INFO_SKIPPED_UNKNOWN
    delta = h_val - b_val
    status = STATUS_WARNING_SKIPPED_ROSE if delta > 0 else "OK"
    return metric, b_show, h_show, f"{delta:+d}" if delta else "0", status
