#!/usr/bin/env python3
"""Unit and mock end-to-end tests for scripts/boot_smoke.py."""

from __future__ import annotations

import io
import json
import os
import stat
import subprocess
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import boot_smoke  # noqa: E402

REAL_5CF_HANG_LOG = textwrap.dedent(
    """\
    2026-12-21T12:00:01.100Z  INFO vesuvite_gpu::host::linux::present: fps_telemetry: frame=60 fps=30.0 frame_ms=33.33 rss_mb=8192 in_flight_batches=2 exec_calls=41.0
    2026-12-21T12:00:11.200Z \x1b[31mERROR\x1b[0m vesuvite_gpu::host::linux::submit: host: wait_fence stalled >10s fence=42 completed=41 lists=1
    2026-12-21T12:00:11.201Z ERROR vesuvite_gpu::host::linux::submit: host: stalled list pipelines list_index=0 count=1 pipes=["cs:[compute 5cf00dc39042edaf] 320x180x1"]
    2026-12-21T12:00:11.202Z ERROR vesuvite_gpu_vk::device::hang_dump: vk gpu hang diagnostics submit_seq=99 last_marker_id=4202 last_marker_label=dispatch host_marker_id=4200 host_cmd_raw=0x7f1234567890 host_label=dispatch clamp_hits=0 device_lost=false
    2026-12-21T12:00:11.203Z ERROR vesuvite_gpu_vk::device::hang_dump: vk diag pending marker on host cmdlist cmd_raw=0x7f1234567890 marker_id=4201 label=cs:[compute 5cf00dc39042edaf] 320x180x1
    2026-12-21T12:00:11.204Z ERROR vesuvite_gpu_vk::device::hang_dump: vk diag bound state role=stuck_next_host_marker marker_id=4201 label=cs:[compute 5cf00dc39042edaf] 320x180x1 bound=op=dispatch globals_bda=0x0000000200001000
    2026-12-21T12:00:11.205Z ERROR vesuvite_gpu_vk::device::hang_dump: vk diag checkpoint queue=graphics stage=TOP_OF_PIPE marker_id=4201 label=cs:[compute 5cf00dc39042edaf] 320x180x1
    2026-12-21T12:00:11.206Z ERROR vesuvite_gpu_vk::device::hang_dump: vk diag checkpoint queue=graphics stage=BOTTOM_OF_PIPE marker_id=4200 label=dispatch
    """
)


def _write_mock_vesuvite(tmpdir: Path, body: str) -> Path:
    script = tmpdir / "mock_vesuvite.py"
    script.write_text("#!/usr/bin/env python3\n" + textwrap.dedent(body), encoding="utf-8")
    script.chmod(script.stat().st_mode | stat.S_IXUSR)
    return script


class BootSmokeParserTests(unittest.TestCase):
    def test_parses_real_5cf_breadcrumb_hang_dump(self) -> None:
        summary = boot_smoke.parse_log_text(REAL_5CF_HANG_LOG)
        self.assertEqual(summary["status"], "gpu_hang")
        self.assertEqual(summary["exit_code"], 1)
        self.assertEqual(summary["top_of_pipe_marker"], 4201)
        self.assertEqual(summary["top_of_pipe_label"], "cs:[compute 5cf00dc39042edaf] 320x180x1")
        self.assertEqual(summary["bottom_of_pipe_marker"], 4200)
        self.assertEqual(summary["bottom_of_pipe_label"], "dispatch")
        self.assertEqual(summary["host_marker_id"], 4200)
        self.assertEqual(summary["last_marker_id"], 4202)
        self.assertEqual(summary["last_frame"], 60)
        self.assertIn("5cf00dc39042edaf", summary["extracted_shader_hashes"])
        self.assertNotIn("0000000200001000", summary["extracted_shader_hashes"])
        self.assertNotIn("0x7f1234567890", summary["extracted_shader_hashes"])
        self.assertEqual(len(summary["checkpoints"]), 2)

    def test_quoted_labels_and_multiple_hashes(self) -> None:
        log = textwrap.dedent(
            """\
            2026-12-21T12:00:11Z ERROR vesuvite_gpu_vk::device::hang_dump: vk gpu hang diagnostics submit_seq=10 last_marker_id=50 last_marker_label="dispatch" host_marker_id=48 host_cmd_raw=0x1234 host_label="draw" clamp_hits=0 device_lost=false
            2026-12-21T12:00:11Z ERROR vesuvite_gpu_vk::device::hang_dump: vk diag checkpoint queue="graphics" stage=TOP_OF_PIPE marker_id=49 label="cs:[compute abcdef0123456789] 64x64x1"
            2026-12-21T12:00:11Z ERROR vesuvite_gpu_vk::device::hang_dump: vk diag checkpoint queue="graphics" stage=BOTTOM_OF_PIPE marker_id=48 label="dispatch"
            2026-12-21T12:00:11Z ERROR vesuvite_gpu_vk::device::hang_dump: vk diag pending marker after host breadcrumb marker_id=50 label=ps:deadbeefcafebabe
            """
        )
        summary = boot_smoke.parse_log_text(log)
        self.assertEqual(summary["status"], "gpu_hang")
        self.assertEqual(summary["top_of_pipe_label"], "cs:[compute abcdef0123456789] 64x64x1")
        self.assertEqual(summary["bottom_of_pipe_label"], "dispatch")
        self.assertEqual(
            summary["extracted_shader_hashes"],
            ["abcdef0123456789", "deadbeefcafebabe"],
        )

    def test_device_lost_detection_and_diag_flag(self) -> None:
        log = textwrap.dedent(
            """\
            2026-12-21T12:00:05Z ERROR vesuvite_gpu::host::linux::submit: host: fence_wait_cpu error fence=7 error=device lost: vkWaitSemaphores: ERROR_DEVICE_LOST
            2026-12-21T12:00:05Z ERROR vesuvite_gpu_vk::device::hang_dump: vk gpu hang diagnostics submit_seq=7 last_marker_id=12 last_marker_label=draw host_marker_id=11 host_cmd_raw=0xabc host_label=draw clamp_hits=0 device_lost=true
            """
        )
        summary = boot_smoke.parse_log_text(log)
        self.assertEqual(summary["status"], "device_lost")
        self.assertEqual(summary["exit_code"], 1)

    def test_rust_panic_detection(self) -> None:
        log = "thread 'render' panicked at crates/vesuvite-gpu-vk/src/cmd/draws.rs:42:5: boom\n"
        summary = boot_smoke.parse_log_text(log)
        self.assertEqual(summary["status"], "panic")

    def test_vvl_error_detection_respects_flag(self) -> None:
        log = (
            "2026-12-21T12:00:02Z ERROR vesuvite_gpu_vk::validation: "
            "Validation Error: [ VUID-vkCmdDraw-None-02686 ] Object 0x1\n"
        )
        strict = boot_smoke.parse_log_text(log, vvl_enabled=True)
        self.assertEqual(strict["status"], "vvl_error")
        self.assertEqual(len(strict["vvl_errors"]), 1)

        non_vvl = boot_smoke.parse_log_text(log, vvl_enabled=False)
        self.assertNotEqual(non_vvl["status"], "vvl_error")
        self.assertEqual(len(non_vvl["vvl_errors"]), 1)

    def test_cold_cache_guard_and_allow_cold(self) -> None:
        log = (
            '2026-12-21T12:00:00Z INFO vesuvite_gpu::pipeline::prepare: '
            'prepare-pipelines: progress phase="resolve-shaders" done=1 total=19000 elapsed_ms=100\n'
        )
        blocked = boot_smoke.parse_log_text(log, allow_cold=False)
        self.assertEqual(blocked["status"], "cold_cache")

        allowed = boot_smoke.parse_log_text(log, allow_cold=True)
        self.assertEqual(allowed["status"], "timeout_no_frames")

    def test_xid_line_detection(self) -> None:
        log = "Dec 21 12:00:11 host kernel: NVRM: Xid (PCI:0000:01:00): 109, pid=1234, name=vesuvite\n"
        summary = boot_smoke.parse_log_text(log)
        self.assertEqual(summary["status"], "gpu_hang")
        self.assertEqual(len(summary["xid_lines"]), 1)

    def test_forbids_touching_gl_shader_cache(self) -> None:
        src = (SCRIPTS_DIR / "boot_smoke.py").read_text(encoding="utf-8")
        self.assertNotIn("rmtree", src)
        self.assertNotIn("unlink", src)


class BootSmokeSubprocessTests(unittest.TestCase):
    def test_end_to_end_pass_on_min_frames(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            mock = _write_mock_vesuvite(
                Path(tmp),
                """\
                import os, sys, time
                assert os.environ.get("VSV_VK_BREADCRUMBS") == "1"
                assert sys.argv[1:3] == ["run", "/fake/game.exe"]
                assert "--execute" in sys.argv and "--console" in sys.argv and "series-x" in sys.argv
                for frame in (60, 120, 180):
                    print(f"INFO vesuvite_gpu::host::linux::present: fps_telemetry: frame={frame} fps=60.0 frame_ms=16.67", flush=True)
                    time.sleep(0.005)
                time.sleep(5.0)
                """,
            )
            out_buf = io.StringIO()
            summary = boot_smoke.run_smoke(
                exe="/fake/game.exe",
                vesuvite_bin=str(mock),
                timeout_s=5.0,
                sustain_s=90.0,
                min_frames=180,
                check_dmesg=False,
                stream=out_buf,
            )
            self.assertEqual(summary["status"], "pass")
            self.assertEqual(summary["exit_code"], 0)
            self.assertEqual(summary["last_frame"], 180)
            self.assertLess(summary["elapsed_s"], 3.0)

    def test_end_to_end_pass_on_sustain_s(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            mock = _write_mock_vesuvite(
                Path(tmp),
                """\
                import time
                for frame in range(10, 200, 10):
                    print(f"INFO vesuvite_gpu::host::linux::present: fps_telemetry: frame={frame} fps=30.0 frame_ms=33.3", flush=True)
                    time.sleep(0.02)
                """,
            )
            summary = boot_smoke.run_smoke(
                exe="/fake/game.exe",
                vesuvite_bin=str(mock),
                timeout_s=5.0,
                sustain_s=0.06,
                min_frames=99999,
                check_dmesg=False,
                stream=io.StringIO(),
            )
            self.assertEqual(summary["status"], "pass")
            self.assertEqual(summary["exit_code"], 0)
            self.assertGreaterEqual(summary["last_frame"], 30)

    def test_end_to_end_gpu_hang_drains_checkpoints(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            mock = _write_mock_vesuvite(
                Path(tmp),
                f"""\
                import sys, time
                lines = {REAL_5CF_HANG_LOG.splitlines()!r}
                for line in lines:
                    print(line, flush=True)
                    time.sleep(0.01)
                time.sleep(10.0)
                """,
            )
            json_out = Path(tmp) / "smoke.json"
            proc = subprocess.run(
                [
                    sys.executable,
                    str(SCRIPTS_DIR / "boot_smoke.py"),
                    "/fake/game.exe",
                    "--vesuvite-bin",
                    str(mock),
                    "--timeout",
                    "5",
                    "--drain-s",
                    "0.25",
                    "--no-dmesg",
                    "--json-out",
                    str(json_out),
                ],
                capture_output=True,
                text=True,
                timeout=10.0,
                check=False,
            )
            self.assertEqual(proc.returncode, 1, msg=f"stderr={proc.stderr}\nstdout={proc.stdout}")
            self.assertTrue(json_out.exists(), msg=f"stderr={proc.stderr}\nstdout={proc.stdout}")
            payload = json.loads(json_out.read_text(encoding="utf-8"))
            self.assertEqual(payload["status"], "gpu_hang")
            self.assertEqual(payload["top_of_pipe_label"], "cs:[compute 5cf00dc39042edaf] 320x180x1")
            self.assertIn("5cf00dc39042edaf", payload["extracted_shader_hashes"])
            self.assertEqual(payload["bottom_of_pipe_label"], "dispatch")

    def test_end_to_end_vvl_env_and_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            mock = _write_mock_vesuvite(
                Path(tmp),
                """\
                import os, time
                assert os.environ.get("VSV_VK_DEBUG") == "1"
                print("ERROR vesuvite_gpu_vk::validation: Validation Error: [ VUID-test-0001 ] bad barrier", flush=True)
                time.sleep(5.0)
                """,
            )
            summary = boot_smoke.run_smoke(
                exe="/fake/game.exe",
                vesuvite_bin=str(mock),
                timeout_s=5.0,
                drain_s=0.05,
                vvl=True,
                check_dmesg=False,
                stream=io.StringIO(),
            )
            self.assertEqual(summary["status"], "vvl_error")
            self.assertTrue(summary["vvl"])
            self.assertEqual(len(summary["vvl_errors"]), 1)

    def test_end_to_end_timeout_no_frames(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            mock = _write_mock_vesuvite(
                Path(tmp),
                """\
                import time
                print("INFO vesuvite: booting...", flush=True)
                time.sleep(10.0)
                """,
            )
            summary = boot_smoke.run_smoke(
                exe="/fake/game.exe",
                vesuvite_bin=str(mock),
                timeout_s=0.15,
                sustain_s=0.1,
                min_frames=10,
                check_dmesg=False,
                stream=io.StringIO(),
            )
            self.assertEqual(summary["status"], "timeout_no_frames")
            self.assertIsNone(summary["last_frame"])

    def test_end_to_end_new_dmesg_xid_triggers_hang(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            mock = _write_mock_vesuvite(
                Path(tmp),
                """\
                import time
                print("INFO vesuvite_gpu::host::linux::present: fps_telemetry: frame=60 fps=30.0 frame_ms=33.3", flush=True)
                time.sleep(10.0)
                """,
            )
            calls = {"n": 0}

            def fake_xids() -> list[str]:
                calls["n"] += 1
                old = "old kernel: NVRM: Xid (PCI:0000:01:00): 31, old"
                if calls["n"] == 1:
                    return [old]
                return [old, "new kernel: NVRM: Xid (PCI:0000:01:00): 109, ctx switch timeout"]

            summary = boot_smoke.run_smoke(
                exe="/fake/game.exe",
                vesuvite_bin=str(mock),
                timeout_s=2.0,
                drain_s=0.05,
                dmesg_poll_s=0.05,
                check_dmesg=True,
                xid_reader=fake_xids,
                stream=io.StringIO(),
            )
            self.assertEqual(summary["status"], "gpu_hang")
            self.assertEqual(len(summary["xid_lines"]), 1)
            self.assertIn("109", summary["xid_lines"][0])


if __name__ == "__main__":
    unittest.main()
