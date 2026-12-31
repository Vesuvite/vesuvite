#!/usr/bin/env python3
"""linux/run.sh, a native start: the log is in the terminal and in play.log. A stand-in takes the place of vesuvite; no game, no card.

Run: python3 scripts/test_run_log.py
"""
import os
import pty
import shutil
import signal
import subprocess
import tempfile
import time
import unittest
from pathlib import Path

LINUX = Path(__file__).resolve().parent.parent / "linux"
STAND_IN = """#!/usr/bin/env bash
trap 'echo "last word: INT"; exit 77' INT
trap 'echo "last word: HUP"; exit 76' HUP
echo "to stdout: $*"
echo "to stderr" >&2
if [[ -n "${STAY:-}" ]]; then
  for _ in $(seq 200); do sleep 0.05; done
  echo "nobody ended me"
fi
exit 78
"""


def until(what, seconds=8):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if what():
            return True
        time.sleep(0.02)
    return False


class RunLog(unittest.TestCase):
    def setUp(self):
        self.top = Path(tempfile.mkdtemp(prefix="run-log-"))
        self.addCleanup(shutil.rmtree, self.top)
        shutil.copytree(LINUX, self.top / "repo/linux")
        vesuvite = self.top / "repo/target/release/vesuvite"
        vesuvite.parent.mkdir(parents=True)
        vesuvite.write_text(STAND_IN)
        vesuvite.chmod(0o755)
        (self.top / "game.exe").touch()
        self.data = self.top / "data dir"
        self.log = self.data / "play.log"
        self.env = {"PATH": os.environ["PATH"], "HOME": str(self.top / "home"), "VSV_LINUX_CONFIG": "/dev/null", "VSV_LINUX_GPU": "amd",
                    "VSV_LINUX_DATA": str(self.data), "VSV_LINUX_CACHE": str(self.top / "cache")}
        self.command = ["bash", str(self.top / "repo/linux/run.sh"), str(self.top / "game.exe")]

    def start(self, *args, **env):
        return subprocess.run([*self.command, *args], env=self.env | env, capture_output=True, text=True, timeout=30)

    def in_a_terminal(self):
        """The script in a terminal of its own, up and running: (its number, the terminal)."""
        pid, terminal = pty.fork()
        if pid == 0:
            os.execvpe(self.command[0], self.command, self.env | {"STAY": "1"})
        self.assertTrue(until(lambda: self.log.is_file() and "to stderr" in self.log.read_text()))
        return pid, terminal

    def code(self, pid):
        ended = []

        def look():
            done, status = os.waitpid(pid, os.WNOHANG)
            if done:
                ended.append(os.waitstatus_to_exitcode(status))
            return done

        if not until(look):
            os.kill(pid, signal.SIGKILL)
            os.waitpid(pid, 0)
            self.fail("the stand-in did not end")
        return ended[0]

    def assert_no_tee(self):
        """Nobody holds the log open once the run has ended."""
        def free():
            for link in Path("/proc").glob("[0-9]*/fd/*"):
                try:
                    if os.readlink(link) == str(self.log):
                        return False
                except OSError:
                    pass
            return True
        self.assertTrue(until(free), "tee is still there")

    def test_both_outputs_and_the_exit_code(self):
        done = self.start()
        self.assertEqual(done.returncode, 78)
        self.assert_no_tee()
        for text in (done.stdout, self.log.read_text()):
            self.assertIn("to stdout: run --execute", text)
            self.assertIn("to stderr", text)

    def test_the_log_before_is_kept_once(self):
        self.data.mkdir()
        self.log.write_text("the crash\n")
        self.start()
        self.assert_no_tee()
        self.assertEqual((self.data / "play.previous.log").read_text(), "the crash\n")
        self.assertNotIn("the crash", self.log.read_text())
        self.start("--dry-run")
        self.assertEqual((self.data / "play.previous.log").read_text(), "the crash\n", "a dry run is no run")
        self.assertIn("run --execute", self.log.read_text())

    def test_no_place_for_a_log_is_said_and_starts_all_the_same(self):
        (self.top / "a file").touch()
        done = self.start(VSV_LINUX_LOG=str(self.top / "a file/play.log"))
        self.assertEqual(done.returncode, 78)
        self.assertIn("to stdout: run --execute", done.stdout)
        self.assertEqual(done.stderr.count("there is no log of this run"), 1, done.stderr)

    def test_a_pipe_nobody_reads_does_not_hold_the_start(self):
        os.mkfifo(self.top / "pipe")
        done = self.start(VSV_LINUX_LOG=str(self.top / "pipe"))
        self.assertEqual(done.returncode, 78)
        self.assertIn("there is no log of this run", done.stderr)

    def test_without_tee_the_game_starts_and_keeps_its_output(self):
        tools = self.top / "tools"
        tools.mkdir()
        for folder in os.environ["PATH"].split(os.pathsep):
            for tool in Path(folder).iterdir() if os.path.isdir(folder) else ():
                if tool.name != "tee" and not (tools / tool.name).is_symlink():
                    (tools / tool.name).symlink_to(tool)
        done = self.start(PATH=str(tools))
        self.assertEqual(done.returncode, 78)
        self.assertIn("to stdout: run --execute", done.stdout)
        self.assertIn("there is no log of this run", done.stderr)

    def test_nowhere_to_warn_does_not_stop_the_start(self):
        (self.top / "a file").touch()
        with open("/dev/full", "w") as full:
            done = subprocess.run(self.command, env=self.env | {"VSV_LINUX_LOG": str(self.top / "a file/play.log")}, stdout=subprocess.PIPE, stderr=full, text=True, timeout=30)
        self.assertIn("to stdout: run --execute", done.stdout)
        self.assertEqual(done.returncode, 78)

    def test_ctrl_c_ends_both_and_the_last_words_are_kept(self):
        pid, terminal = self.in_a_terminal()
        os.write(terminal, b"\x03")
        self.assertEqual(self.code(pid), 77)
        self.assert_no_tee()
        os.close(terminal)
        self.assertIn("last word: INT", self.log.read_text())

    def test_a_closed_terminal_ends_both_and_the_last_words_are_kept(self):
        pid, terminal = self.in_a_terminal()
        os.close(terminal)
        self.assertEqual(self.code(pid), 76)
        self.assert_no_tee()
        self.assertIn("last word: HUP", self.log.read_text())


if __name__ == "__main__":
    unittest.main()
