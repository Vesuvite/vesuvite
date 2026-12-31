"""Host-load provenance and load-adjusted durations for the cert ledger."""

from __future__ import annotations

from datetime import datetime, timezone
from fractions import Fraction
import math
import os
from typing import Any

from cert_ledger_fields import _opt_nonneg_num, _opt_pos_int, _opt_str

LOAD_SOURCE_PRE_RUN = "pre_run_sample"
LOAD_SOURCE_RECORD_TIME = "record_time"
LOAD_SOURCE_MANUAL = "manual"
LOAD_SOURCE_FAILED_RUN = "failed_run"
LOAD_SOURCE_OWN_LOAD = "own_suite_load"
LOAD_SOURCES = (
    LOAD_SOURCE_PRE_RUN,
    LOAD_SOURCE_RECORD_TIME,
    LOAD_SOURCE_MANUAL,
    LOAD_SOURCE_FAILED_RUN,
    LOAD_SOURCE_OWN_LOAD,
)
# Loads taken by an observed run: each keeps its sample time, which identifies the run even when it earns no credit.
RUN_SOURCES = (LOAD_SOURCE_PRE_RUN, LOAD_SOURCE_FAILED_RUN, LOAD_SOURCE_OWN_LOAD)
RAW_SOURCE_TEXT = {
    None: "origin not recorded",
    LOAD_SOURCE_RECORD_TIME: "read at record time, after the run",
    LOAD_SOURCE_MANUAL: "given by hand",
    LOAD_SOURCE_FAILED_RUN: "sampled before a run whose command failed",
    LOAD_SOURCE_OWN_LOAD: "sampled while another suite of this record ran or its threads still counted",
}


def has_valid_host_load(host_load: dict[str, Any] | None) -> bool:
    """Return True iff host_load carries non-null finite load_avg_1m >= 0 and positive int cpu_count."""
    if not isinstance(host_load, dict):
        return False
    load_1m = host_load.get("load_avg_1m")
    cpus = host_load.get("cpu_count")
    if load_1m is None or cpus is None:
        return False
    if isinstance(load_1m, bool) or not isinstance(load_1m, (int, float)):
        return False
    if not math.isfinite(float(load_1m)) or float(load_1m) < 0:
        return False
    if isinstance(cpus, bool) or not isinstance(cpus, int) or cpus <= 0:
        return False
    return True


def parse_utc(raw: Any, field: str) -> datetime:
    """Parse a timezone-aware ISO-8601 timestamp into UTC."""
    if not isinstance(raw, str):
        raise ValueError(f"{field}: expected ISO-8601 timestamp string, got {raw!r}")
    try:
        parsed = datetime.fromisoformat(raw)
    except ValueError as exc:
        raise ValueError(f"{field}: invalid ISO-8601 timestamp {raw!r}") from exc
    if parsed.tzinfo is None:
        raise ValueError(f"{field}: timestamp {raw!r} has no timezone")
    return parsed.astimezone(timezone.utc)


def _provenance(raw: dict[str, Any], field: str) -> dict[str, Any]:
    """Validate load_source; rows written before the field existed carry no key."""
    source = _opt_str(raw.get("load_source"), f"{field}.load_source")
    sampled_at = _opt_str(raw.get("load_sampled_at_utc"), f"{field}.load_sampled_at_utc")
    wall_s = _opt_nonneg_num(raw.get("run_wall_s"), f"{field}.run_wall_s")
    if source is not None and source not in LOAD_SOURCES:
        raise ValueError(f"{field}.load_source must be one of {', '.join(LOAD_SOURCES)}, got {source!r}")
    if source not in RUN_SOURCES:
        if sampled_at is not None or wall_s is not None:
            raise ValueError(f"{field}: load_sampled_at_utc and run_wall_s need a load_source of an observed run")
        return {} if source is None else {"load_source": source}
    if sampled_at is None or wall_s is None:
        raise ValueError(f"{field}: load_source={source!r} needs load_sampled_at_utc and run_wall_s")
    parse_utc(sampled_at, f"{field}.load_sampled_at_utc")
    return {"load_source": source, "load_sampled_at_utc": sampled_at, "run_wall_s": float(wall_s)}


def require_valid_host_load(host_load: dict[str, Any] | None, field: str = "host_load") -> dict[str, Any]:
    """Validate host_load strictly and keep its provenance; never fabricate a load."""
    if not isinstance(host_load, dict):
        raise ValueError(f"{field}: required non-null object with load_avg_1m and cpu_count")
    load_1m = _opt_nonneg_num(host_load.get("load_avg_1m"), f"{field}.load_avg_1m")
    cpus = _opt_pos_int(host_load.get("cpu_count"), f"{field}.cpu_count")
    if load_1m is None:
        raise ValueError(f"{field}.load_avg_1m: required non-null non-negative number")
    if cpus is None:
        raise ValueError(f"{field}.cpu_count: required non-null positive integer")
    return {"load_avg_1m": float(load_1m), "cpu_count": int(cpus), **_provenance(host_load, field)}


def canonicalize_host_load(raw: Any) -> dict[str, Any] | None:
    """Canonicalize a row-level host_load, which historical rows may leave null."""
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise ValueError("host_load: expected object or null")
    out: dict[str, Any] = {
        "load_avg_1m": _opt_nonneg_num(raw.get("load_avg_1m"), "host_load.load_avg_1m"),
        "cpu_count": _opt_pos_int(raw.get("cpu_count"), "host_load.cpu_count"),
    }
    provenance = _provenance(raw, "host_load")
    if provenance.get("load_source") in RUN_SOURCES:
        raise ValueError("host_load: a run's sample belongs to the timings of its run, never to a whole row")
    if provenance:
        return require_valid_host_load(raw, "host_load")
    return None if out["load_avg_1m"] is None and out["cpu_count"] is None else out


def raw_reason(host_load: dict[str, Any], duration_s: int | float) -> str | None:
    """Why a duration gets no load credit, or None when an observed run covers it and earns credit."""
    source = host_load.get("load_source")
    if source != LOAD_SOURCE_PRE_RUN:
        return RAW_SOURCE_TEXT[source]
    if duration_s > host_load["run_wall_s"]:
        return f"longer than the observed run of {host_load['run_wall_s']:.3f}s"
    return None


def _exact_load_factor(host_load: dict[str, Any] | None, duration_s: int | float) -> Fraction:
    """The one load factor every duration comparison uses."""
    valid = require_valid_host_load(host_load, "host_load")
    if raw_reason(valid, duration_s) is not None:
        return Fraction(1, 1)
    ratio = Fraction(str(valid["load_avg_1m"])) / Fraction(valid["cpu_count"])
    return ratio if ratio > 1 else Fraction(1, 1)


def _exact_effective_duration(duration_s: int | float, host_load: dict[str, Any] | None) -> Fraction:
    dur = _opt_nonneg_num(duration_s, "duration_s")
    if dur is None:
        raise ValueError("duration_s: required non-null non-negative number")
    return Fraction(str(dur)) / _exact_load_factor(host_load, dur)


def load_factor(host_load: dict[str, Any] | None, duration_s: int | float) -> float:
    """Return max(1.0, load_avg_1m / cpu_count) when an observed run covers duration_s, else 1.0."""
    return float(_exact_load_factor(host_load, duration_s))


def effective_duration_s(duration_s: float, host_load: dict[str, Any] | None) -> float:
    """Normalize raw duration in seconds by its load factor; fails closed on null duration or host_load."""
    return float(_exact_effective_duration(duration_s, host_load))


def detect_host_load() -> dict[str, Any]:
    """Read current 1-minute load average and CPU count from the host OS."""
    load_1m: float | None = None
    try:
        load_1m = round(float(os.getloadavg()[0]), 2)
    except (AttributeError, OSError):
        load_1m = None
    cpus = os.cpu_count()
    return {"load_avg_1m": load_1m, "cpu_count": cpus}


def format_host_load(host_load: dict[str, Any] | None) -> str:
    """Show a row-level load, which never adjusts a duration."""
    if not has_valid_host_load(host_load):
        return "unrecorded (legacy null host_load; informational only)"
    assert isinstance(host_load, dict)
    return (
        f"load={float(host_load['load_avg_1m']):.2f}/{int(host_load['cpu_count'])} "
        f"({RAW_SOURCE_TEXT[host_load.get('load_source')]}; not used for adjustment)"
    )


def unused_load_note(**measured: tuple[dict[str, Any], int | float]) -> str:
    """Name stored loads above the CPU count that earn no credit; empty when there are none."""
    parts = [
        f"{role} {load['load_avg_1m']:.2f}/{load['cpu_count']}"
        for role, (load, duration_s) in measured.items()
        if load["load_avg_1m"] > load["cpu_count"] and raw_reason(load, duration_s) is not None
    ]
    return f"; stored load not used: {', '.join(parts)}" if parts else ""


def raw_gating_note(timings: Any) -> str | None:
    """Name the timings whose stored load does not adjust their duration, or None."""
    if not isinstance(timings, dict):
        return None
    parts = [
        f"`{key}` (load {rec['load_avg_1m']:.2f}/{rec['cpu_count']} {reason})"
        for key, rec in sorted(timings.items())
        if (reason := raw_reason(rec, rec["duration_s"])) is not None
    ]
    if not parts:
        return None
    return f"**Gated on raw duration (factor 1.0, no load credit):** {', '.join(parts)}"
