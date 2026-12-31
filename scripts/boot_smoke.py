#!/usr/bin/env python3
"""Live boot smoke gate for `vesuvite run` with breadcrumb, hang, and VVL parsing."""

from __future__ import annotations

import argparse
import json
import os
import re
import selectors
import signal
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

DEFAULT_VSV_BIN = "target/release/vesuvite"
DEFAULT_TIMEOUT_S = 90.0
DEFAULT_SUSTAIN_S = 90.0
DEFAULT_MIN_FRAMES = 1800
DEFAULT_DRAIN_S = 2.0
DEFAULT_KILL_GRACE_S = 3.0
DEFAULT_FRAME_STALL_S = 20.0
DEFAULT_DMESG_POLL_S = 2.0

STATUS_PRECEDENCE = {
    "pass": 0,
    "timeout_no_frames": 1,
    "cold_cache": 2,
    "vvl_error": 3,
    "device_lost": 4,
    "gpu_hang": 5,
    "panic": 6,
}

ANSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
SHADER_HASH_RE = re.compile(r"(?<!0x)(?<![0-9a-fA-F])([0-9a-f]{16})(?![0-9a-fA-F])")
FPS_FRAME_RE = re.compile(r"fps_telemetry:.*?\bframe=(\d+)\b")
MARKER_ID_RE = re.compile(r"\bmarker_id=(\d+)\b")
STAGE_RE = re.compile(r'\bstage="?([^"\s]+)"?')
QUEUE_RE = re.compile(r'\bqueue="?([^"\s]+)"?')
ROLE_RE = re.compile(r'\brole="?([^"\s]+)"?')
HOST_MARKER_ID_RE = re.compile(r"\bhost_marker_id=(\d+)\b")
LAST_MARKER_ID_RE = re.compile(r"\blast_marker_id=(\d+)\b")
DEVICE_LOST_FIELD_RE = re.compile(r"\bdevice_lost=(true|false)\b")
LABEL_FIELD_RE = re.compile(
    r'\blabel=(?:"([^"]*)"|(.+?)(?=\s+(?:queue|stage|marker_id|cmd_raw|role|bound|arg_va_verdict|globals_verdict|vk diag)=|\s+(?:queue|stage|marker_id|cmd_raw|role|bound)=|\s+vk diag\b|$))'
)
NAMED_LABEL_RE_CACHE: dict[str, re.Pattern[str]] = {}

WAIT_FENCE_STALL_RE = re.compile(r"\bwait_fence stalled\b")
HANG_DIAG_RE = re.compile(r"\bvk gpu hang diagnostics\b")
HANG_SUPPRESSED_RE = re.compile(r"already dumped; suppressing repeats")
CHECKPOINT_RE = re.compile(r"\bvk diag checkpoint\b")
CHECKPOINT_INDIRECT_RE = re.compile(r"\bvk diag checkpoint indirect tap\b")
PENDING_MARKER_RE = re.compile(
    r"\bvk diag pending marker (?:on host cmdlist|after host breadcrumb)\b"
)
BOUND_STATE_RE = re.compile(r"\bvk diag bound state\b")
STALLED_PIPES_RE = re.compile(r"\bhost: stalled list pipelines\b")
DEVICE_LOST_RE = re.compile(r"\bERROR_DEVICE_LOST\b")
XID_RE = re.compile(r"\bNVRM:\s*Xid\b")
PANIC_RE = re.compile(r"\bpanicked at\b")
COLD_RE = re.compile(r"\b(?:prepare-pipelines|resolve-shaders)\b")
COLD_BENIGN_RE = re.compile(r"\bprepare-pipelines:\s+ignoring drawn history\b")
VVL_TARGET_RE = re.compile(r"\bvesuvite_gpu_vk::validation\b")
VVL_LEVEL_ERROR_RE = re.compile(r"\bERROR\b")
VVL_EXPLICIT_RE = re.compile(r"(?:\bValidation Error:|\bVUID-[A-Za-z0-9_.-]+)")
HANG_DRAINED_RE = re.compile(r"\bmicro_capture:\s+hang-drained\b")


def strip_ansi(text: str) -> str:
    return ANSI_RE.sub("", text)


def _extract_named_label(line: str, field_name: str) -> str | None:
    pat = NAMED_LABEL_RE_CACHE.get(field_name)
    if pat is None:
        pat = re.compile(
            rf'\b{re.escape(field_name)}=(?:"([^"]*)"|(.+?)(?=\s+(?:submit_seq|last_marker_id|last_marker_label|host_marker_id|host_cmd_raw|host_label|clamp_hits|device_lost)=|\s+vk gpu hang diagnostics\b|$))'
        )
        NAMED_LABEL_RE_CACHE[field_name] = pat
    match = pat.search(line)
    if not match:
        return None
    val = match.group(1) if match.group(1) is not None else match.group(2)
    return val.strip() if val is not None else None


def _extract_label(line: str) -> str | None:
    match = LABEL_FIELD_RE.search(line)
    if not match:
        return None
    val = match.group(1) if match.group(1) is not None else match.group(2)
    return val.strip() if val is not None else None


def extract_shader_hashes(text: str) -> list[str]:
    hashes: list[str] = []
    seen: set[str] = set()
    for match in SHADER_HASH_RE.finditer(text):
        h = match.group(1)
        if h not in seen:
            seen.add(h)
            hashes.append(h)
    return hashes


def _is_meaningful_label(label: str | None) -> bool:
    return bool(label) and label not in ("<none>", "<unknown>")


@dataclass
class Checkpoint:
    queue: str | None
    stage: str
    marker_id: int | None
    label: str | None


@dataclass
class MarkerEntry:
    marker_id: int | None
    label: str | None
    source: str


@dataclass
class BootSmokeParser:
    allow_cold: bool = False
    vvl_enabled: bool = False

    status: str | None = None
    trigger_line: str | None = None
    trigger_reason: str | None = None
    top_of_pipe_marker: int | None = None
    top_of_pipe_label: str | None = None
    bottom_of_pipe_marker: int | None = None
    bottom_of_pipe_label: str | None = None
    host_marker_id: int | None = None
    host_label: str | None = None
    last_marker_id: int | None = None
    last_marker_label: str | None = None
    last_frame: int | None = None
    first_frame: int | None = None
    first_frame_at: float | None = None
    last_frame_advance_at: float | None = None
    frame_events: int = 0
    vvl_errors: list[str] = field(default_factory=list)
    xid_lines: list[str] = field(default_factory=list)
    checkpoints: list[Checkpoint] = field(default_factory=list)
    pending_markers: list[MarkerEntry] = field(default_factory=list)
    bound_markers: list[MarkerEntry] = field(default_factory=list)
    stalled_pipelines: list[str] = field(default_factory=list)
    hang_drained: bool = False

    def _set_status(self, candidate: str, line: str, reason: str) -> None:
        cur = self.status
        if cur is None or STATUS_PRECEDENCE[candidate] > STATUS_PRECEDENCE[cur]:
            self.status = candidate
            self.trigger_line = line
            self.trigger_reason = reason

    def _is_vvl_error_line(self, line: str) -> bool:
        if VVL_TARGET_RE.search(line) and (
            VVL_LEVEL_ERROR_RE.search(line) or VVL_EXPLICIT_RE.search(line)
        ):
            return True
        if VVL_EXPLICIT_RE.search(line) and "WARN" not in line and "DEBUG" not in line:
            return True
        return False

    def feed_line(self, raw_line: str, now: float | None = None) -> str | None:
        line = strip_ansi(raw_line).strip()
        if not line:
            return None

        fps_match = FPS_FRAME_RE.search(line)
        if fps_match:
            frame = int(fps_match.group(1))
            if self.first_frame is None:
                self.first_frame = frame
                self.first_frame_at = now
            if self.last_frame is None or frame > self.last_frame:
                self.last_frame = frame
                self.last_frame_advance_at = now
                self.frame_events += 1

        if CHECKPOINT_RE.search(line) and not CHECKPOINT_INDIRECT_RE.search(line):
            stage_m = STAGE_RE.search(line)
            queue_m = QUEUE_RE.search(line)
            marker_m = MARKER_ID_RE.search(line)
            label = _extract_label(line)
            stage = stage_m.group(1) if stage_m else ""
            marker_id = int(marker_m.group(1)) if marker_m else None
            cp = Checkpoint(
                queue=queue_m.group(1) if queue_m else None,
                stage=stage,
                marker_id=marker_id,
                label=label,
            )
            self.checkpoints.append(cp)
            self._update_pipe_markers(cp)
            return None

        if PENDING_MARKER_RE.search(line):
            marker_m = MARKER_ID_RE.search(line)
            label = _extract_label(line)
            self.pending_markers.append(
                MarkerEntry(
                    marker_id=int(marker_m.group(1)) if marker_m else None,
                    label=label,
                    source="pending",
                )
            )
            return None

        if BOUND_STATE_RE.search(line):
            role_m = ROLE_RE.search(line)
            role = role_m.group(1) if role_m else "bound"
            if role in ("stuck_next_host_marker", "checkpoint_bottom_next", "checkpoint_bottom"):
                marker_m = MARKER_ID_RE.search(line)
                label = _extract_label(line)
                self.bound_markers.append(
                    MarkerEntry(
                        marker_id=int(marker_m.group(1)) if marker_m else None,
                        label=label,
                        source=role,
                    )
                )
            return None

        if HANG_DRAINED_RE.search(line):
            self.hang_drained = True
            return None

        if STALLED_PIPES_RE.search(line):
            self.stalled_pipelines.append(line)
            return None

        if HANG_DIAG_RE.search(line) and not HANG_SUPPRESSED_RE.search(line):
            if "submit ring" in line or "queue busy" in line:
                return None
            hm = HOST_MARKER_ID_RE.search(line)
            lm = LAST_MARKER_ID_RE.search(line)
            if hm:
                self.host_marker_id = int(hm.group(1))
            if lm:
                self.last_marker_id = int(lm.group(1))
            hl = _extract_named_label(line, "host_label")
            ll = _extract_named_label(line, "last_marker_label")
            if hl is not None:
                self.host_label = hl
            if ll is not None:
                self.last_marker_label = ll
            dl_m = DEVICE_LOST_FIELD_RE.search(line)
            if dl_m and dl_m.group(1) == "true":
                self._set_status("device_lost", line, "vk gpu hang diagnostics (device_lost=true)")
            else:
                self._set_status("gpu_hang", line, "vk gpu hang diagnostics")
            return self.status

        if PANIC_RE.search(line):
            self._set_status("panic", line, "rust panic")
            return self.status

        if XID_RE.search(line):
            self.xid_lines.append(line)
            self._set_status("gpu_hang", line, "NVRM Xid")
            return self.status

        if WAIT_FENCE_STALL_RE.search(line):
            self._set_status("gpu_hang", line, "wait_fence stalled")
            return self.status

        if DEVICE_LOST_RE.search(line):
            self._set_status("device_lost", line, "ERROR_DEVICE_LOST")
            return self.status

        if self._is_vvl_error_line(line):
            self.vvl_errors.append(line)
            if self.vvl_enabled:
                self._set_status("vvl_error", line, "validation error")
                return self.status
            return None

        if not self.allow_cold and COLD_RE.search(line) and not COLD_BENIGN_RE.search(line):
            self._set_status("cold_cache", line, "cold shader/pipeline compile detected")
            return self.status

        return None

    def _update_pipe_markers(self, cp: Checkpoint) -> None:
        stage_upper = cp.stage.upper()
        if "TOP_OF_PIPE" in stage_upper:
            cur_has_hash = bool(extract_shader_hashes(self.top_of_pipe_label or ""))
            new_has_hash = bool(extract_shader_hashes(cp.label or ""))
            if (
                self.top_of_pipe_marker is None
                or (not _is_meaningful_label(self.top_of_pipe_label) and _is_meaningful_label(cp.label))
                or (not cur_has_hash and new_has_hash)
            ):
                self.top_of_pipe_marker = cp.marker_id
                self.top_of_pipe_label = cp.label
        if "BOTTOM_OF_PIPE" in stage_upper:
            if (
                self.bottom_of_pipe_marker is None
                or (not _is_meaningful_label(self.bottom_of_pipe_label) and _is_meaningful_label(cp.label))
            ):
                self.bottom_of_pipe_marker = cp.marker_id
                self.bottom_of_pipe_label = cp.label

    def extracted_shader_hashes(self) -> list[str]:
        candidates: list[str] = []
        if _is_meaningful_label(self.top_of_pipe_label):
            candidates.append(self.top_of_pipe_label or "")
        for entry in self.pending_markers:
            if _is_meaningful_label(entry.label):
                candidates.append(entry.label or "")
        for entry in self.bound_markers:
            if entry.source in ("stuck_next_host_marker", "checkpoint_bottom_next") and _is_meaningful_label(entry.label):
                candidates.append(entry.label or "")
        if _is_meaningful_label(self.bottom_of_pipe_label):
            candidates.append(self.bottom_of_pipe_label or "")
        for label in (self.last_marker_label, self.host_label):
            if _is_meaningful_label(label):
                candidates.append(label or "")
        for line in self.stalled_pipelines:
            candidates.append(line)

        hashes: list[str] = []
        seen: set[str] = set()
        for text in candidates:
            for h in extract_shader_hashes(text):
                if h not in seen:
                    seen.add(h)
                    hashes.append(h)
        return hashes

    def to_summary(
        self,
        *,
        status: str,
        elapsed_s: float,
        exe: str | None = None,
        vesuvite_bin: str | None = None,
    ) -> dict[str, Any]:
        return {
            "status": status,
            "exit_code": 0 if status == "pass" else 1,
            "exe": exe,
            "vesuvite_bin": vesuvite_bin,
            "vvl": self.vvl_enabled,
            "top_of_pipe_marker": self.top_of_pipe_marker,
            "top_of_pipe_label": self.top_of_pipe_label,
            "bottom_of_pipe_marker": self.bottom_of_pipe_marker,
            "bottom_of_pipe_label": self.bottom_of_pipe_label,
            "host_marker_id": self.host_marker_id,
            "host_label": self.host_label,
            "last_marker_id": self.last_marker_id,
            "last_marker_label": self.last_marker_label,
            "extracted_shader_hashes": self.extracted_shader_hashes(),
            "last_frame": self.last_frame,
            "elapsed_s": round(elapsed_s, 3),
            "vvl_errors": list(self.vvl_errors),
            "xid_lines": list(self.xid_lines),
            "trigger_reason": self.trigger_reason,
            "trigger_line": self.trigger_line,
            "pending_markers": [
                {"marker_id": m.marker_id, "label": m.label, "source": m.source}
                for m in self.pending_markers
            ],
            "checkpoints": [
                {
                    "queue": c.queue,
                    "stage": c.stage,
                    "marker_id": c.marker_id,
                    "label": c.label,
                }
                for c in self.checkpoints
            ],
        }


def parse_log_text(
    text: str,
    *,
    allow_cold: bool = False,
    vvl_enabled: bool = False,
    elapsed_s: float = 0.0,
) -> dict[str, Any]:
    parser = BootSmokeParser(allow_cold=allow_cold, vvl_enabled=vvl_enabled)
    for line in text.splitlines():
        parser.feed_line(line)
    status = parser.status or "timeout_no_frames"
    return parser.to_summary(status=status, elapsed_s=elapsed_s)


def read_kernel_xids() -> list[str]:
    commands = (
        ["dmesg", "-T"],
        ["journalctl", "-k", "-n", "100", "--no-pager"],
    )
    for cmd in commands:
        try:
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=2.0,
                check=False,
            )
        except (FileNotFoundError, PermissionError, subprocess.TimeoutExpired, OSError):
            continue
        if proc.returncode != 0:
            continue
        return [line.strip() for line in proc.stdout.splitlines() if XID_RE.search(line)]
    return []


def terminate_process_group(proc: subprocess.Popen[bytes], grace_s: float = DEFAULT_KILL_GRACE_S) -> None:
    if proc.poll() is not None:
        return
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        proc.wait(timeout=grace_s)
        return
    except subprocess.TimeoutExpired:
        pass
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except ProcessLookupError:
        return
    try:
        proc.wait(timeout=2.0)
    except subprocess.TimeoutExpired:
        pass


def build_command(vesuvite_bin: str, exe: str, extra_args: list[str] | None = None) -> list[str]:
    cmd = [vesuvite_bin, "run", exe, "--execute", "--console", "series-x"]
    if extra_args:
        cmd.extend(extra_args)
    return cmd


def build_env(base_env: dict[str, str] | None = None, *, vvl: bool = False) -> dict[str, str]:
    env = dict(os.environ if base_env is None else base_env)
    env["VSV_VK_BREADCRUMBS"] = "1"
    if vvl:
        env["VSV_VK_DEBUG"] = "1"
    return env


def run_smoke(
    *,
    exe: str,
    vesuvite_bin: str = DEFAULT_VSV_BIN,
    timeout_s: float = DEFAULT_TIMEOUT_S,
    sustain_s: float = DEFAULT_SUSTAIN_S,
    min_frames: int = DEFAULT_MIN_FRAMES,
    vvl: bool = False,
    allow_cold: bool = False,
    drain_s: float = DEFAULT_DRAIN_S,
    frame_stall_s: float = DEFAULT_FRAME_STALL_S,
    dmesg_poll_s: float = DEFAULT_DMESG_POLL_S,
    check_dmesg: bool = True,
    extra_args: list[str] | None = None,
    xid_reader: Callable[[], list[str]] = read_kernel_xids,
    stream: Any = sys.stdout,
) -> dict[str, Any]:
    parser = BootSmokeParser(allow_cold=allow_cold, vvl_enabled=vvl)
    baseline_xids = set(xid_reader()) if check_dmesg else set()

    def scan_new_xids(now: float) -> bool:
        if not check_dmesg:
            return False
        found = False
        for line in xid_reader():
            if line not in baseline_xids:
                baseline_xids.add(line)
                parser.feed_line(line, now=now)
                found = True
        return found

    cmd = build_command(vesuvite_bin, exe, extra_args=extra_args)
    env = build_env(vvl=vvl)
    start = time.monotonic()
    deadline = start + timeout_s
    drain_deadline: float | None = None
    next_dmesg_poll = start + dmesg_poll_s

    proc = subprocess.Popen(
        cmd,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    assert proc.stdout is not None
    fd = proc.stdout.fileno()
    os.set_blocking(fd, False)
    sel = selectors.DefaultSelector()
    sel.register(proc.stdout, selectors.EVENT_READ)

    pending_buf = b""
    passed = False
    eof = False
    veprof_active = any(
        arg == "--veprof" or arg.startswith("--veprof=") for arg in (extra_args or ())
    )
    effective_hang_drain_s = max(drain_s, 25.0) if veprof_active else drain_s

    def handle_line(raw: bytes, now: float) -> None:
        nonlocal drain_deadline, passed
        text = raw.decode("utf-8", errors="replace").rstrip("\r\n")
        if stream is not None:
            stream.write(text + "\n")
            stream.flush()
        status = parser.feed_line(text, now=now)
        if status is not None and drain_deadline is None:
            wait_s = effective_hang_drain_s if status in ("gpu_hang", "device_lost") else drain_s
            drain_deadline = min(deadline, now + wait_s)
        if parser.hang_drained and drain_deadline is not None:
            drain_deadline = min(drain_deadline, now + 0.5)
        if (
            parser.status is None
            and parser.last_frame is not None
            and parser.last_frame >= min_frames
        ):
            passed = True

    try:
        while not passed:
            now = time.monotonic()
            if drain_deadline is not None and now >= drain_deadline:
                break
            if now >= deadline:
                break

            if check_dmesg and now >= next_dmesg_poll:
                next_dmesg_poll = now + dmesg_poll_s
                if scan_new_xids(now) and drain_deadline is None:
                    drain_deadline = min(deadline, now + effective_hang_drain_s)

            if (
                parser.status is None
                and parser.first_frame_at is not None
                and parser.last_frame_advance_at is not None
                and parser.frame_events >= 2
                and (now - parser.first_frame_at) >= sustain_s
                and (now - parser.last_frame_advance_at) <= frame_stall_s
            ):
                passed = True
                break

            if eof:
                if proc.poll() is not None:
                    break
                time.sleep(0.05)
                continue

            active_deadline = drain_deadline if drain_deadline is not None else deadline
            wait_s = max(0.0, min(0.25, active_deadline - now))
            events = sel.select(timeout=wait_s)
            if not events:
                if proc.poll() is not None:
                    eof = True
                    continue
                continue

            try:
                chunk = os.read(fd, 65536)
            except BlockingIOError:
                continue
            if not chunk:
                eof = True
                if pending_buf:
                    handle_line(pending_buf, time.monotonic())
                    pending_buf = b""
                continue
            pending_buf += chunk
            while True:
                nl = pending_buf.find(b"\n")
                if nl < 0:
                    break
                line_bytes = pending_buf[:nl]
                pending_buf = pending_buf[nl + 1 :]
                handle_line(line_bytes, time.monotonic())
                if passed:
                    break
    finally:
        sel.close()
        terminate_process_group(proc)
        if proc.stdout is not None:
            proc.stdout.close()

    end = time.monotonic()
    if check_dmesg:
        scan_new_xids(end)

    elapsed_s = end - start
    if parser.status is not None:
        final_status = parser.status
    elif passed:
        final_status = "pass"
    elif (
        parser.last_frame is not None
        and parser.last_frame_advance_at is not None
        and parser.frame_events >= 2
        and end >= deadline
        and timeout_s >= sustain_s
        and (end - parser.last_frame_advance_at) <= frame_stall_s
    ):
        final_status = "pass"
    else:
        final_status = "timeout_no_frames"

    return parser.to_summary(
        status=final_status,
        elapsed_s=elapsed_s,
        exe=exe,
        vesuvite_bin=vesuvite_bin,
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    raw = list(sys.argv[1:] if argv is None else argv)
    if "--" in raw:
        sep = raw.index("--")
        own_argv, extra_args = raw[:sep], raw[sep + 1 :]
    else:
        own_argv, extra_args = raw, []
    ap = argparse.ArgumentParser(description="Live boot smoke gate for vesuvite")
    ap.add_argument("exe", help="Path to title executable to pass to `vesuvite run`")
    ap.add_argument("--vesuvite-bin", default=DEFAULT_VSV_BIN, help="Path to vesuvite binary")
    ap.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT_S, help="Max wall-clock seconds")
    ap.add_argument("--sustain-s", type=float, default=DEFAULT_SUSTAIN_S, help="Seconds of live advancing frames for pass")
    ap.add_argument("--min-frames", type=int, default=DEFAULT_MIN_FRAMES, help="Minimum frame count for pass")
    ap.add_argument("--vvl", action="store_true", help="Enable Vulkan Validation Layers (VSV_VK_DEBUG=1)")
    ap.add_argument("--allow-cold", action="store_true", help="Allow prepare-pipelines / resolve-shaders logs")
    ap.add_argument("--no-dmesg", action="store_true", help="Skip dmesg/journalctl NVRM Xid checks")
    ap.add_argument("--drain-s", type=float, default=DEFAULT_DRAIN_S, help="Seconds to drain checkpoint dump on failure")
    ap.add_argument("--json-out", type=Path, default=None, help="Write JSON summary to this path")
    ns = ap.parse_args(own_argv)
    ns.extra_args = extra_args
    return ns


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.timeout <= 0 or args.sustain_s < 0 or args.min_frames <= 0 or args.drain_s < 0:
        print("error: timeout and min-frames must be > 0; sustain-s and drain-s must be >= 0", file=sys.stderr)
        return 2
    summary = run_smoke(
        exe=args.exe,
        vesuvite_bin=args.vesuvite_bin,
        timeout_s=args.timeout,
        sustain_s=args.sustain_s,
        min_frames=args.min_frames,
        vvl=args.vvl,
        allow_cold=args.allow_cold,
        drain_s=args.drain_s,
        check_dmesg=not args.no_dmesg,
        extra_args=args.extra_args,
        stream=sys.stderr,
    )
    rendered = json.dumps(summary, indent=2)
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    return int(summary["exit_code"])


if __name__ == "__main__":
    raise SystemExit(main())
