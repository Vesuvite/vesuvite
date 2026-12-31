"""Observed suite runs: the `run` wrapper, its run files, and the load credit they give a new row."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import json
import math
import os
from pathlib import Path
import shlex
import signal
import subprocess
import sys
import tempfile
import time
from typing import Any

import cert_ledger_load
from cert_ledger_fields import _opt_int, _opt_nonneg_num
from cert_ledger_load import (
    LOAD_SOURCE_FAILED_RUN,
    LOAD_SOURCE_MANUAL,
    LOAD_SOURCE_OWN_LOAD,
    LOAD_SOURCE_PRE_RUN,
    LOAD_SOURCE_RECORD_TIME,
    parse_utc,
    require_valid_host_load,
)

RUN_SCHEMA = "cert-ledger-run/v1"
RUN_FIELDS = (
    "schema",
    "suites",
    "command",
    "sampled_at_utc",
    "load_avg_1m",
    "cpu_count",
    "started_at_utc",
    "ended_at_utc",
    "wall_s",
    "exit_code",
)
SETTLE_S = 180
CLOCK_TOLERANCE_S = 2.0

RUN_RULES = f"""\
load credit rules:
  Every duration is compared raw (factor 1.0) unless the tool observed the run itself:
    cert_ledger.py run --suite SUITE@PROFILE --out run.json -- COMMAND ...
    cert_ledger.py record ... --run-file run.json
  `run` samples the load, starts the command, waits for it, writes the run file and exits
  with the command's exit code (128+N after signal N). Only the timings named by --suite
  get credit: duration_s / max(1, load_avg_1m / cpu_count) with that load.

  A duration longer than the observed wall time gets no credit and is compared raw. Several
  timings of one command are each checked against its wall time and never added together.
  The summed case time of a full playtest follows the same rule: when parallel cases push
  the sum above the wall time, part of it is contention between the suite's own cases, so
  the sum is compared raw while the wall time keeps its credit.

  Wrap each suite in its own `run`, on the machine and at the moment it runs. To cover a
  back-to-back sequence of short suites with one sample, wrap them in one command and
  repeat --suite. Build first, but leave the host {SETTLE_S}s to settle: threads of your own
  build count as load.

  A run sampled while another run of the same record was active, or less than {SETTLE_S}s after
  it ended, gets no credit: that run's threads are still in the 1-minute average.
  A run whose command failed gets no credit and cannot support a certified row.
  A run file supports one ledger row only.
"""


@dataclass(frozen=True)
class RunFile:
    path: str
    suites: tuple[str, ...]
    command: tuple[str, ...]
    load: dict[str, Any]
    sampled_at: datetime
    started_at: datetime
    ended_at: datetime
    wall_s: float
    exit_code: int


def _utc_now() -> str:
    return _fmt_utc(datetime.now(timezone.utc))


def _fmt_utc(when: datetime) -> str:
    return when.isoformat(timespec="microseconds").replace("+00:00", "Z")


def _clear_old_run_file(path: Path) -> None:
    """Remove an earlier run file so an interrupted run leaves no evidence; refuse to touch anything else."""
    if not path.exists():
        return
    try:
        obj = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        obj = None
    if not isinstance(obj, dict) or obj.get("schema") != RUN_SCHEMA:
        raise ValueError(f"--out {path} exists and is not a run file; refusing to overwrite it")
    path.unlink()


def _wait_forwarding_signals(argv: list[str]) -> tuple[int, str, str, float]:
    """Run argv to its end; termination signals go to the child so its exit is still observed."""
    child: list[subprocess.Popen[bytes]] = []

    def forward(signum: int, _frame: Any) -> None:
        if not child:
            raise SystemExit(128 + signum)
        if signum != signal.SIGINT:
            child[0].send_signal(signum)

    # A terminal delivers SIGINT to the child as well, so it is not sent twice.
    previous = {sig: signal.signal(sig, forward) for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)}
    try:
        started_at, begin = _utc_now(), time.monotonic()
        child.append(subprocess.Popen(argv))
        returncode = child[0].wait()
        return returncode, started_at, _utc_now(), time.monotonic() - begin
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)


def observe_run(suites: list[str], out: Path, argv: list[str]) -> int:
    """Sample the load, run argv, write the run file, and return the command's exit code."""
    argv = argv[1:] if argv[:1] == ["--"] else argv
    if not argv:
        raise ValueError("run: missing command after '--'")
    if len(set(suites)) != len(suites):
        raise ValueError("run: --suite given twice for the same timing")
    out.parent.mkdir(parents=True, exist_ok=True)
    _clear_old_run_file(out)
    load = require_valid_host_load(cert_ledger_load.detect_host_load(), "sampled host load")
    sampled_at = _utc_now()
    try:
        returncode, started_at, ended_at, wall_s = _wait_forwarding_signals(argv)
    except OSError as exc:
        print(f"cert_ledger run: cannot start {argv[0]!r}: {exc}", file=sys.stderr)
        return 127 if isinstance(exc, FileNotFoundError) else 126
    exit_code = returncode if returncode >= 0 else 128 - returncode
    record = {
        "schema": RUN_SCHEMA,
        "suites": suites,
        "command": argv,
        "sampled_at_utc": sampled_at,
        "load_avg_1m": load["load_avg_1m"],
        "cpu_count": load["cpu_count"],
        "started_at_utc": started_at,
        "ended_at_utc": ended_at,
        "wall_s": math.ceil(wall_s * 1000) / 1000,
        "exit_code": exit_code,
    }
    fd, tmp_name = tempfile.mkstemp(prefix=f".{out.name}.", dir=str(out.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(json.dumps(record) + "\n")
        os.replace(tmp_name, out)
    except BaseException:
        os.unlink(tmp_name)
        raise
    print(
        f"cert_ledger run: {', '.join(suites)} exit={exit_code} wall={record['wall_s']:.3f}s "
        f"load before start={load['load_avg_1m']:.2f}/{load['cpu_count']} -> {out}",
        file=sys.stderr,
    )
    return exit_code


def _str_tuple(val: Any, field: str) -> tuple[str, ...]:
    if not isinstance(val, list) or not val or not all(isinstance(item, str) and item for item in val):
        raise ValueError(f"{field}: expected a non-empty list of strings")
    return tuple(val)


def read_run_file(path: Path) -> RunFile:
    """Read a run file strictly: exact fields, ordered times, wall time matching the clock."""
    field = f"run file {path}"
    try:
        obj = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise ValueError(f"{field}: not valid JSON: {exc}") from exc
    if not isinstance(obj, dict) or set(obj) != set(RUN_FIELDS):
        raise ValueError(f"{field}: expected an object with exactly {', '.join(RUN_FIELDS)}")
    if obj["schema"] != RUN_SCHEMA:
        raise ValueError(f"{field}: expected schema {RUN_SCHEMA!r}, got {obj['schema']!r}")
    load = require_valid_host_load(obj, field)
    wall_s = _opt_nonneg_num(obj["wall_s"], f"{field}.wall_s")
    exit_code = _opt_int(obj["exit_code"], f"{field}.exit_code")
    if wall_s is None or exit_code is None:
        raise ValueError(f"{field}: wall_s and exit_code are required")
    sampled, started, ended = (
        parse_utc(obj[key], f"{field}.{key}") for key in ("sampled_at_utc", "started_at_utc", "ended_at_utc")
    )
    if not sampled <= started <= ended <= datetime.now(timezone.utc):
        raise ValueError(f"{field}: times must be ordered sample <= start <= end <= now")
    if abs((ended - started).total_seconds() - wall_s) > CLOCK_TOLERANCE_S:
        raise ValueError(f"{field}: wall_s {wall_s} does not match its start and end times")
    return RunFile(
        path=str(path),
        suites=_str_tuple(obj["suites"], f"{field}.suites"),
        command=_str_tuple(obj["command"], f"{field}.command"),
        load=load,
        sampled_at=sampled,
        started_at=started,
        ended_at=ended,
        wall_s=float(wall_s),
        exit_code=exit_code,
    )


def _reject_claimed_provenance(raw: Any, field: str) -> None:
    claimed = [k for k in ("load_source", "load_sampled_at_utc", "run_wall_s") if isinstance(raw, dict) and k in raw]
    if claimed:
        raise ValueError(f"{field}: {', '.join(claimed)} set by record only; use --run-file FILE")


def _has_own_load(run: RunFile, others: list[RunFile]) -> bool:
    settle = timedelta(seconds=SETTLE_S)
    return any(o.started_at < run.sampled_at < o.ended_at + settle for o in others if o is not run)


@dataclass(frozen=True)
class RunLoads:
    """Where each timing of one newly recorded row gets its load from."""

    row_load: dict[str, Any]
    runs: list[RunFile]
    run_loads: dict[str, dict[str, Any]]

    @classmethod
    def resolve(
        cls,
        *,
        run_files: list[Path],
        metrics_load: Any,
        metrics_timings: Any,
        load_avg: float | None,
        cpu_count: int | None,
    ) -> RunLoads:
        _reject_claimed_provenance(metrics_load, "host_load")
        for key, rec in (metrics_timings.items() if isinstance(metrics_timings, dict) else ()):
            _reject_claimed_provenance(rec, f"timings.{key}")
        given: dict[str, Any] = {}
        if isinstance(metrics_load, dict):
            given = {k: metrics_load[k] for k in ("load_avg_1m", "cpu_count") if metrics_load.get(k) is not None}
        if load_avg is not None:
            given["load_avg_1m"] = load_avg
        if cpu_count is not None:
            given["cpu_count"] = cpu_count
        source = LOAD_SOURCE_MANUAL if given else LOAD_SOURCE_RECORD_TIME
        row_load = require_valid_host_load(
            {**cert_ledger_load.detect_host_load(), **given, "load_source": source}, "host_load"
        )
        runs = [read_run_file(path) for path in run_files]
        run_loads: dict[str, dict[str, Any]] = {}
        for run in runs:
            if run.exit_code != 0:
                source = LOAD_SOURCE_FAILED_RUN
            elif _has_own_load(run, runs):
                source = LOAD_SOURCE_OWN_LOAD
            else:
                source = LOAD_SOURCE_PRE_RUN
            load = {
                **run.load,
                "load_source": source,
                "load_sampled_at_utc": _fmt_utc(run.sampled_at),
                "run_wall_s": run.wall_s,
            }
            for key in run.suites:
                if key in run_loads:
                    raise ValueError(f"run file {run.path}: {key} is already covered by another --run-file")
                run_loads[key] = load
        return cls(row_load, runs, run_loads)

    def for_timing(self, key: str, given: dict[str, Any] | None = None) -> dict[str, Any]:
        """Load of one timing; `given` is its --metrics-json object, which may carry a load of its own."""
        own = {k: given[k] for k in ("load_avg_1m", "cpu_count") if k in given} if given else {}
        if key in self.run_loads:
            if own:
                raise ValueError(f"timings.{key}: has both a --run-file and a load of its own in --metrics-json")
            return dict(self.run_loads[key])
        if own:
            return require_valid_host_load({**self.row_load, **own, "load_source": LOAD_SOURCE_MANUAL}, f"timings.{key}")
        return dict(self.row_load)

    def require_all_used(self, timings: dict[str, Any]) -> None:
        unused = sorted(set(self.run_loads) - set(timings))
        if unused:
            raise ValueError(f"--run-file names timing(s) this row does not record: {', '.join(unused)}")

    def require_usable(self, entry: dict[str, Any], entries: list[dict[str, Any]]) -> None:
        """Refuse failed runs behind a certified row, and runs another row already used."""
        failed = [f"{', '.join(r.suites)} (exit {r.exit_code}, {r.path})" for r in self.runs if r.exit_code != 0]
        if failed and entry["verdict"] == "certified":
            raise ValueError(f"refusing verdict 'certified': the command of a run file failed: {'; '.join(failed)}")
        sources = {load["load_sampled_at_utc"]: load["load_source"] for load in self.run_loads.values()}
        for other in entries:
            for key, rec in (other.get("timings") or {}).items():
                sampled_at = rec.get("load_sampled_at_utc")
                if sampled_at not in sources:
                    continue
                if other["cert_id"] == entry["cert_id"]:
                    # A replacement may leave out the run whose threads cost this one its credit.
                    if sources[sampled_at] == LOAD_SOURCE_PRE_RUN and rec["load_source"] != LOAD_SOURCE_PRE_RUN:
                        raise ValueError(f"--run-file of timings.{key} was denied load credit in the row it replaces")
                else:
                    raise ValueError(f"--run-file already supports timings.{key} of row {other['cert_id']!r}")

    def describe_runs(self) -> list[str]:
        return [
            f"Observed run {', '.join(r.suites)}: wall {r.wall_s:.3f}s, exit {r.exit_code}, "
            f"load {r.load['load_avg_1m']:.2f}/{r.load['cpu_count']} before start, command: {shlex.join(r.command)}"
            for r in self.runs
        ]
