"""The runner of the shared RAM cases against the card frame as it is (card_step.sh), with stand-ins for what the frame and the runner ask: journal, card list, health command, a copy of gpu-turn.sh, the test program, cargo, git and vulkaninfo. No card and no Vulkan.

    python3 scripts/test_vk_shared_ram_cases.py            every test
    python3 scripts/test_vk_shared_ram_cases.py --faults   each guard of the runner broken once, in a copy: its test has to fail
"""

import hashlib
import os
import re
import stat
import subprocess
import sys
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent
RUNNER = SCRIPTS / "vk_shared_ram_cases.sh"
FRAME = SCRIPTS / "card_step.sh"
TURN = Path("/opt/vesuvite-lab/gpu-turn.sh")
BASELINE = "/opt/vesuvite-lab/xid-baseline"
CARD = "NVIDIA GeForce RTX 4090"
SINCE = "2026-12-30 12:06:43"
END = "ended: idle reached, device destroyed, instance destroyed, 3 windows without pages"
COMMIT = "c" * 40
# The safety reader's order 7 8 2 1 9 10 3 4 6 5, by a word of each name.
ORDER = ["card_memory_at", "a_refused_card", "the_titles_start", "the_cases_shader", "what_the_title", "a_small_card",
         "the_card_reads", "the_card_writes", "a_device_that_ends", "memory_given_back"]
GOOD = f"""running 1 test
card: {CARD} by NVIDIA 600
BY DESIGN with VSV_PLACED_MAPS=off
by design with VSV_PLACED_MAPS=off
{END}
test result: ok. 1 passed; 0 failed
shared_ram case done: start:
shared_ram case done: cpu_to_card:
shared_ram case done: card_to_cpu:
shared_ram case done: end_held:
shared_ram case done: give_back:"""

# What is broken | the test that has to fail | text of the runner | what stands there instead
FAULTS = [
    ("any digest is taken", "test_nothing_starts", 'card_program "$folder/vk_smoke" "$commit" "$digest"',
     'card_program "$folder/vk_smoke" "$commit" "$(sha256sum <"$folder/vk_smoke" | cut -c1-64)"'),
    ("the card list is not asked", "test_nothing_starts", "card_device && card_program", "card_program"),
    ("the time to count from is not the baseline's", "test_the_ten_cases", "CARD_BACK=$since", ":"),
    ("a time that is none is taken", "test_nothing_starts", "[[ $since =~ ^[0-9]{4}-", "true || [[ $since =~ ^[0-9]{4}-"),
    ("a red case is not the last", "test_the_first_case", '"$want" || return 1\n', '"$want" || continue\n'),
    ("a second turn after a red one", "test_the_first_case", "[[ $rc == 0 ]] || break", ":"),
    ("no watching behind a case", "test_a_card_that_asks_for_recovery", 'card_watched "after $id" || return 1', ":"),
    ("placed maps stay on", "test_the_ten_cases", "VSV_PLACED_MAPS=off VSV_TEST_ISOLATED=1 \"", 'VSV_TEST_ISOLATED=1 "'),
    ("the case is not isolated", "test_the_ten_cases", "VSV_PLACED_MAPS=off VSV_TEST_ISOLATED=1 \"", 'VSV_PLACED_MAPS=off "'),
    ("a lost device passes", "test_the_first_case", 'if grep -qE "$lost" <<<"$out"; then', "if false; then"),
    ("nothing checked passes", "test_the_first_case", '*"NOTHING CHECKED"*', '*"no such words"*'),
    ("any card passes", "test_the_first_case", "{ [[ ${mode} != card ]] ||", "{ true ||"),
    ("an end that was not said passes", "test_the_first_case", '&& grep -qxE "$teardown" <<<"$out" &&', "&&"),
    ("the end without windows is not taken", "test_the_ten_cases", "windows without pages)?'", "windows without pages)'"),
    ("the end with one window is not taken", "test_the_ten_cases", "(, [1-9][0-9]* windows", "(, [2-9][0-9]* windows"),
    ("the cases named are not asked", "test_the_cases_named", 'chosen "$id" || continue', ":"),
    ("an unknown name is taken", "test_the_cases_named", '&& $ids == *" $id "* ]] ||', "]] ||"),
    ("two names in one argument are taken", "test_the_cases_named", '[[ $id != *" "* && ', "[[ "),
    ("the word is taken for the end", "test_the_first_case", 'grep -qxE "$teardown" <<<"$out"', '[[ $out == *ended* ]]'),
    ("any device rehearses", "test_off_the_card", "$devices != *llvmpipe* ]]", "1 == 0 ]]"),
    ("a changed tree gets a commit's name", "test_the_program", '[[ -z $(git status', '[[ -z "" || -z $(git status'),
    ("any failure is the planted one", "test_a_planted_fault", ' && $out == *"$want"* ]] && !', " ]] && !"),
    ("a time-out is the planted one", "test_a_planted_fault", '! grep -qE "$lost|$overtime"', '! grep -qE "$lost"'),
]


def executable(path, text):
    path.write_text(text)
    path.chmod(path.stat().st_mode | stat.S_IXUSR)


class Runner(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.b = b = Path(tmp.name)
        for folder in ["turns", "bin", "scripts", "program", "out", "rc", "after", "sys/bus/pci/drivers/stubdrv"]:
            (b / folder).mkdir(parents=True)
        self.card_in_list("0000:01:00.0")
        turn = TURN.read_text().replace("D=/opt/vesuvite-lab;", f"D={b}/turns;")
        self.assertIn(f"D={b}/turns;", turn, "gpu-turn.sh has changed: the copy would use the real lock")
        executable(b / "turns/gpu-turn.sh", turn.replace("timeout -k 15", "timeout -k 2").replace("pgrep -x vesuvite", "true"))
        runner = RUNNER.read_text()
        self.assertIn(BASELINE, runner)
        if "VSV_RUNNER_FAULT" in os.environ:
            _, _, old, new = FAULTS[int(os.environ["VSV_RUNNER_FAULT"])]
            self.assertIn(old, runner, "NOT PLANTED")
            runner = runner.replace(old, new)
        self.runner = b / "scripts" / RUNNER.name
        executable(self.runner, runner.replace(BASELINE, str(b / "baseline")))
        # The frame unchanged, and behind it the parameters it lets a sourcing script set.
        (b / "scripts/card_step.sh").write_text(FRAME.read_text() + f"""
CARD_STOPPED={b}/STOPPED CARD_TURNS={b}/turns CARD_JOURNAL=({b}/bin/journal) CARD_SYSFS={b}/sys CARD_WATCH=0 CARD_AGAIN=1 CARD_HEALTH_LIMIT=5
card_nvidia() {{ CARD_PCI=$1 CARD_KMOD=stubdrv CARD_ICD={b}/icd.json CARD_SIGNS=$CARD_SIGNS_NVIDIA CARD_HEALTH=({b}/bin/health)
  CARD_HEALTH_NAMES='^GPU 00000000:01:00.0$' CARD_HEALTH_LINE='^ *GPU Recovery Action *:' CARD_HEALTHY='^ *GPU Recovery Action *: None *$'; }}
""")
        (b / "icd.json").write_text("{}")
        self.action("None")
        executable(b / "bin/health", f"#!/bin/bash\ncat {b}/healthy\n")
        executable(b / "bin/journal", f"""#!/bin/bash
B={b}
echo "$*" >> $B/journal
case "$*" in
*--show-cursor*) echo text; grep '^__CURSOR=' $B/kernel | tail -1 | sed 's/__CURSOR=/-- cursor: /';;
*--since*) cat $B/old 2>/dev/null; true;;
*) for a in "$@"; do case $a in --cursor=*) c=${{a#*=}};; esac; done
  n=$(grep -nx "__CURSOR=$c" $B/kernel | cut -d: -f1)
  case "$*" in *" -f "*) exec tail -s 0.1 -n +$n -f $B/kernel;; *) tail -n +$n $B/kernel;; esac;;
esac
""")
        self.kernel("usb 1-1: new device")
        executable(b / "program/vk_smoke", f"""#!/bin/bash
# card_step channel 1
B={b}
name=$2
echo "$name" >> $B/ran
env > "$B/env"
n=$(grep -c . $B/ran)
[ -f $B/after/$n ] && . $B/after/$n
if [ -f "$B/out/$name" ]; then cat "$B/out/$name"; exit "$(cat "$B/rc/$name")"; fi
cat $B/good
""")
        (b / "program/COMMIT").write_text(COMMIT + "\n")
        (b / "good").write_text(GOOD + "\n")
        (b / "baseline").write_text(SINCE + "\n")
        (b / "dirty").write_text("")
        for name, body in [("cargo", f'echo "  Executable tests/vk_smoke/main.rs ({b}/vk_smoke-abc123)"'),
                           ("git", f'case $1 in status) cat {b}/dirty;; rev-parse) echo {COMMIT};; esac'),
                           ("vulkaninfo", f"cat {b}/summary")]:
            executable(b / "bin" / name, f"#!/bin/bash\n{body}\n")
        executable(b / "vk_smoke-abc123", (b / "program/vk_smoke").read_text())
        self.device("llvmpipe (LLVM)")

    def card_in_list(self, address):
        device = self.b / "sys/bus/pci/devices" / address
        device.mkdir(parents=True)
        (device / "class").write_text("0x030000\n")
        (device / "driver").symlink_to(self.b / "sys/bus/pci/drivers/stubdrv")

    def action(self, word):
        (self.b / "healthy").write_text(f"GPU 00000000:01:00.0\n    GPU Recovery Action          : {word}\n")

    def kernel(self, message):
        with open(self.b / "kernel", "a") as log:
            log.write(f"__CURSOR=c{os.urandom(8).hex()}\n__MONOTONIC_TIMESTAMP=1\n_TRANSPORT=kernel\nMESSAGE={message}\n\n")

    def device(self, name):
        (self.b / "summary").write_text(f"\tdeviceName         = {name}\n")

    def says(self, word, text, rc):
        name = self.name_of(word)
        (self.b / "out" / name).write_text(text + "\n")
        (self.b / "rc" / name).write_text(str(rc))

    def name_of(self, word):
        return next(n for n in re.findall(r"^\w+=((?:shared_ram|fixed_memory|buffer_areas)::\w+(?:::\w+)?)$", RUNNER.read_text(), re.M) if word in n)

    def forget(self):
        for path in [self.b / "ran", self.b / "STOPPED", self.b / "turns/gpu.held"]:
            path.unlink(missing_ok=True)

    def run_it(self, *args, **more):
        self.forget()
        env = {**os.environ, "PATH": f"{self.b}/bin:{os.environ['PATH']}", **more}
        out = subprocess.run(["bash", str(self.runner), *args], env=env, capture_output=True, text=True, timeout=120)
        ran = (self.b / "ran").read_text().split() if (self.b / "ran").exists() else []
        return out.returncode, out.stdout + out.stderr, ran

    def card(self, digest=None, only=(), **more):
        digest = digest or hashlib.sha256((self.b / "program/vk_smoke").read_bytes()).hexdigest()
        return self.run_it("--card", str(self.b / "program"), COMMIT, digest, *only, **more)

    def assert_order(self, ran, count):
        self.assertEqual([next(w for w in ORDER if w in name) for name in ran], ORDER[:count])

    def test_the_ten_cases_go_in_two_steps_of_the_frame_in_the_readers_order(self):
        # The end's line also without windows (a device without a backend) and with one.
        bare = END.removesuffix(", 3 windows without pages")
        self.says("the_cases_shader", GOOD.replace(END, bare), 0)
        self.says("card_memory_at", GOOD.replace(END, f"{bare}, 1 windows without pages"), 0)
        rc, out, ran = self.card(VSV_VK_DEVICE="another", VK_INSTANCE_LAYERS="x", CARD_STOPPED="/nowhere")
        self.assertEqual(rc, 0, out)
        self.assert_order(ran, 10)
        self.assertIn("card: planned 10, run 10, green 10, red 0, not run 0", out)
        self.assertEqual(out.count("the supervisor ends, 0"), 2, out)
        self.assertEqual(out.count("watched 0 s after "), 10, out)
        env = (self.b / "env").read_text()
        for line in ["VSV_PLACED_MAPS=off", "VSV_TEST_ISOLATED=1", "VSV_VK_REQUIRE_DEVICE=1", f"VSV_TEST_CARD={CARD}", "CARD_STOP_FILE="]:
            self.assertIn(line, env)
        self.assertNotRegex(env, "VSV_VK_DEVICE|VK_INSTANCE_LAYERS")
        self.assertIn(f"--since {SINCE} ", (self.b / "journal").read_text())
        self.assertFalse((self.b / "STOPPED").exists())

    def test_the_cases_named_run_alone_in_the_readers_order(self):
        rc, out, ran = self.card(only=["back"])
        self.assertEqual(rc, 0, out)
        self.assertEqual(ran, [self.name_of("memory_given_back")])
        self.assertIn("card: planned 1, run 1, green 1, red 0, not run 0", out)
        self.assertEqual(out.count("the supervisor ends, 0"), 1, "a turn with none of them is not taken: " + out)
        rc, out, ran = self.card(only=["back", "mapped"])
        self.assertEqual((rc, ran), (0, [self.name_of("card_memory_at"), self.name_of("memory_given_back")]), out)
        for name in ["bac", "mapped refused"]:
            rc, out, ran = self.card(only=[name])
            self.assertEqual((rc, ran), (64, []), out)

    def test_the_first_case_that_is_not_green_is_the_last(self):
        for word, run, text, code in [
            ("the_titles_start", 3, "running 1 test\ntest result: FAILED. 0 passed; 1 failed", 101),
            ("the_titles_start", 3, "running 1 test", 86),
            ("the_titles_start", 3, GOOD + "\nERROR_DEVICE_LOST", 0),
            ("the_titles_start", 3, GOOD + "\nNOTHING CHECKED", 0),
            ("the_titles_start", 3, GOOD.replace(CARD, "another card"), 0),
            ("the_titles_start", 3, GOOD.replace(END, ""), 0),
            # The summary of an area case ends in the word; the line of the end is not there.
            ("the_titles_start", 3, GOOD.replace(END, "graphics heap case done: areas: by design; card: x; ended"), 0),
            ("the_card_writes", 8, "running 1 test\ntest result: FAILED. 0 passed; 1 failed", 101),
        ]:
            with self.subTest(text=text[-40:], code=code, word=word):
                for path in (self.b / "out").iterdir():
                    path.unlink()
                self.says(word, text, code)
                rc, out, ran = self.card()
                self.assertNotEqual(rc, 0, out)
                self.assert_order(ran, run)
                self.assertIn(f"run {run}, green {run - 1}, red 1, not run {10 - run}", out)
                self.assertFalse((self.b / "STOPPED").exists(), out)

    def test_an_xid_while_a_case_runs_stops_the_run_and_writes_stopped(self):
        (self.b / "after/2").write_text(f"""printf '__CURSOR=cx\\nMESSAGE=NVRM: Xid (PCI:0000:01:00): 51\\n\\n' >> {self.b}/kernel; sleep 2\n""")
        rc, out, ran = self.card()
        self.assertEqual(rc, 99, out)
        self.assert_order(ran, 2)
        self.assertIn("Xid", (self.b / "STOPPED").read_text())
        self.assertIn("run 2, green 1, red 1, not run 8", out)

    def test_a_card_that_asks_for_recovery_behind_a_case_stops_the_run_there(self):
        (self.b / "after/4").write_text(f"printf 'GPU 00000000:01:00.0\\n    GPU Recovery Action : Reset\\n' > {self.b}/healthy\n")
        rc, out, ran = self.card()
        self.assertEqual(rc, 99, out)
        self.assert_order(ran, 4)
        self.assertIn("Reset", (self.b / "STOPPED").read_text())

    def test_nothing_starts_without_the_card_the_program_and_a_time_to_count_from(self):
        rc, out, ran = self.card(digest="d" * 64)
        self.assertEqual((rc, ran), (64, []), out)
        for text in ["", "yesterday"]:
            (self.b / "baseline").write_text(text)
            rc, out, ran = self.card()
            self.assertEqual((rc, ran), (64, []), out)
        (self.b / "baseline").write_text(SINCE)
        self.card_in_list("0000:07:00.0")
        rc, out, ran = self.card()
        self.assertEqual((rc, ran), (64, []), out)

    def test_an_xid_since_the_baseline_or_a_stopped_file_refuses_the_start(self):
        (self.b / "old").write_text("MESSAGE=NVRM: Xid (PCI:0000:01:00): 154\n")
        rc, out, ran = self.card()
        self.assertEqual((rc, ran), (99, []), out)
        (self.b / "old").unlink()
        self.forget()
        (self.b / "STOPPED").write_text("earlier")
        env = {**os.environ, "PATH": f"{self.b}/bin:{os.environ['PATH']}"}
        args = ["bash", str(self.runner), "--card", str(self.b / "program"), COMMIT, hashlib.sha256((self.b / "program/vk_smoke").read_bytes()).hexdigest()]
        out = subprocess.run(args, env=env, capture_output=True, text=True, timeout=60)
        self.assertNotEqual(out.returncode, 0)
        self.assertFalse((self.b / "ran").exists(), out.stderr)

    def test_the_program_is_named_by_a_commit_of_an_unchanged_tree(self):
        folder = self.b / "built"
        (self.b / "dirty").write_text(" M file\n")
        self.assertEqual(self.run_it("--build", str(folder))[0], 64)
        (self.b / "dirty").write_text("")
        rc, out, _ = self.run_it("--build", str(folder))
        self.assertEqual(rc, 0, out)
        self.assertEqual((folder / "COMMIT").read_text().strip(), COMMIT)
        self.assertRegex(out, rf"--card \S+/built {COMMIT} [0-9a-f]{{64}}")

    def test_off_the_card_another_device_runs_nothing(self):
        for name in [CARD, f"llvmpipe (LLVM)\n\tdeviceName = {CARD}"]:
            self.device(name)
            for args in [[], ["--faults"]]:
                rc, out, ran = self.run_it(*args)
                self.assertEqual((rc, ran), (3, []), out)

    def test_a_planted_fault_counts_only_by_its_own_assertion(self):
        own = "running 1 test\nthe switch VSV_PLACED_MAPS=off is not on\ntest result: FAILED. 0 passed; 1 failed"
        other = "running 1 test\nother\n1 failed"
        for text, code, counts in [(own, 101, True), (other, 101, False), (own + "\nstart: exit status: 124", 101, False),
                                   (own + "\ndevice lost: x", 101, False), (own, 124, False)]:
            with self.subTest(text=text[-40:], code=code):
                # The first planted fault runs the start, the third the card's reading: the second run of the runner ends there.
                self.says("the_titles_start", text, code)
                self.says("the_card_reads", other, 101)
                rc, out, _ = self.run_it("--faults")
                self.assertNotEqual(rc, 0)
                self.assertEqual("RED as planted  switch" in out, counts, out)


def faults():
    def one(index):
        what, test, _, _ = FAULTS[index]
        env = {**os.environ, "VSV_RUNNER_FAULT": str(index)}
        found = [name for name in dir(Runner) if name.startswith(test)]
        assert len(found) == 1, (test, found)
        out = subprocess.run([sys.executable, __file__, f"Runner.{found[0]}"], env=env, capture_output=True, text=True, timeout=600)
        if "NOT PLANTED" in out.stderr:
            return False, f"NOT PLANTED  {what}"
        red = out.returncode != 0 and "AssertionError" in out.stderr
        return red, f"{'red as it should be' if red else 'STILL GREEN'}  {what}: {found[0]}"

    with ThreadPoolExecutor(6) as pool:
        results = list(pool.map(one, range(len(FAULTS))))
    for _, line in results:
        print(line)
    red = sum(ok for ok, _ in results)
    print(f"{red} of {len(FAULTS)} planted faults turned their test red")
    return 0 if red == len(FAULTS) else 1


if __name__ == "__main__":
    if sys.argv[1:] == ["--faults"]:
        sys.exit(faults())
    if not TURN.is_file():
        sys.exit(f"no {TURN}: nothing tested")
    unittest.main()
