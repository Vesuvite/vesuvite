"""The AMD chip's runner and parameters, with stubs for the test program and the kernel log, a made-up sysfs and a copy of the turns: no card, no journal, no Vulkan.
Every kernel line here is made up: no fault of this chip was ever seen."""

import hashlib
import os
import shutil
import stat
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent
TURN = Path("/opt/vesuvite-lab/gpu-turn.sh")
PCI = "0000:0f:00.0"
COMMIT = "c" * 40
CASES = {
    "occupied": "radv_boot::an_address_that_is_taken_refuses_the_start_and_says_so",
    "start": "radv_boot::the_titles_start_on_radv_goes_by_way_l",
    "bytes": "radv_boot::bytes_go_both_ways_at_the_titles_addresses",
    "work": "radv_boot::a_dispatch_a_draw_and_a_ray_query_answer_as_computed",
}
# Made-up lines in the shape of the driver's messages.
SIGNS = [
    "amdgpu 0000:0f:00.0: amdgpu: ring gfx_0.0.0 timeout, signaled seq=1, emitted seq=3",
    "amdgpu 0000:0f:00.0: amdgpu: GPU reset begin!",
    "amdgpu 0000:0f:00.0: amdgpu: [gfxhub] page fault (src_id:0 ring:24 vmid:3 pasid:32771)",
    "amdgpu 0000:0f:00.0: amdgpu: VM_L2_PROTECTION_FAULT_STATUS:0x00301031",
    "amdgpu 0000:0f:00.0: [drm] device wedged, recovered through bus reset",
]
# The stand-in program: what it got, then a made-up kernel line if asked, then `said` with `status`. With `hang`, it waits for the stop file.
PROGRAM = r"""#!/bin/bash
# card_step channel 1
B=@B@
env >$B/env; echo "$*" >>$B/calls
[[ -f $B/record ]] && cat $B/record >>$B/kernel && sleep 2
[[ -f $B/line ]] && printf '__CURSOR=c%s\n_TRANSPORT=kernel\nMESSAGE=%s\n\n' "$RANDOM" "$(cat $B/line)" >>$B/kernel && sleep 2
if [[ -f $B/hang ]]; then for i in {1..300}; do [[ -e $CARD_STOP_FILE ]] && exit 86; sleep 0.1; done; fi
cat $B/said; exit "$(cat $B/status 2>/dev/null || echo 0)"
"""
JOURNAL = r"""#!/bin/bash
B=@B@
case "$*" in
*--show-cursor*) echo text; grep -a '^__CURSOR=' $B/kernel | tail -1 | sed 's/__CURSOR=/-- cursor: /';;
*--since*) cat $B/old 2>/dev/null; true;;
*) for a in "$@"; do case $a in --cursor=*) c=${a#*=};; esac; done
  n=$(grep -anx "__CURSOR=$c" $B/kernel | cut -d: -f1)
  case "$*" in *" -f "*) exec tail -s 0.1 -n +$n -f $B/kernel;; *) tail -n +$n $B/kernel;; esac;;
esac
"""
GOOD = """running 1 test
device AMD Radeon Graphics (RADV RAPHAEL_MENDOCINO), radv Mesa 26
ended: every queue answered
radv case done: occupied:
radv case done: start:
radv case done: bytes:
radv case done: work:
test result: ok. 1 passed; 0 failed"""

# What the bytes case printed on this PC's chip on 30 December 2026 (amd-bytes-30-1320.txt), which the judge of then called "not by RADV".
REAL = """test radv_boot::bytes_go_both_ways_at_the_titles_addresses ... 
running 1 test
test radv_boot::case_in_a_process_of_its_own ... device AMD Ryzen 9 7900X 12-Core Processor (RADV RAPHAEL_MENDOCINO), radv Mesa 26.3.3-arch3.1
graphics heap  card address 0x20b10000 = title address, 181 MiB, the CPU writes it, the 11 MiB before it at theirs, refused 0
buffer areas   96 MiB mapped, 0 MiB card-only from 0x1d90000000 (the driver's largest buffer is 4 GiB: the rest made as they are needed), refused 0
alias pool     shared memory (the driver's largest buffer is 4 GiB)
the title's programs read its own tables (records)
ended: every queue answered, shut down, 1 windows without pages
radv case done: bytes: zeros in view pool and tail, 22 pages both ways, 3 grids of 12 bytes; buffers in 4 areas
ok

test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 166 filtered out; finished in 48.53s

ok

test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 166 filtered out; finished in 48.54s
"""


class Chip(unittest.TestCase):
    # The folder the scripts under test are taken from; the planted faults give a changed copy.
    source = Path(os.environ.get("RADV_SCRIPTS", SCRIPTS))

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.b = b = Path(tmp.name)
        for folder in ("scripts", "turns", "bundle", "sys/bus/pci/drivers/amdgpu"):
            (b / folder).mkdir(parents=True)
        for name in ("card_step.sh", "card_amd.sh", "vk_radv_cases.sh"):
            shutil.copy(self.source / name, b / "scripts" / name)
        # The real parameters, then the test's places for the frame's: in this copy alone, the runner has no way for that.
        with open(b / "scripts/card_amd.sh", "a") as amd:
            amd.write(f'\neval "real_$(declare -f card_amd)"\ncard_amd() {{ CARD_TURNS={b}/turns CARD_JOURNAL=({b}/journal) CARD_SYSFS={b}/sys CARD_WATCH=1 CARD_AGAIN=1 CARD_HEALTH_LIMIT=2\n'
                      f'  real_card_amd "$@"; CARD_ICD={b}/icd.json; [[ $CARD_STOPPED == */records/amd-boot/STOPPED ]] && CARD_STOPPED={b}/amd/STOPPED || CARD_STOPPED={b}/not-the-chips/STOPPED; }}\n')
        turn = TURN.read_text().replace("D=/opt/vesuvite-lab;", f"D={b}/turns;").replace("pgrep -x vesuvite", "true")
        self.assertIn(f"D={b}/turns;", turn, "gpu-turn.sh has changed: the copy would use the real lock")
        self.script(b / "turns/gpu-turn.sh", turn)
        self.script(b / "journal", JOURNAL.replace("@B@", str(b)))
        self.script(b / "bundle/vk_smoke", PROGRAM.replace("@B@", str(b)))
        self.device = b / "sys/bus/pci/devices" / PCI
        (self.device / "drm/renderD128").mkdir(parents=True)
        (self.device / "class").write_text("0x030000\n")
        (self.device / "uevent").write_text(f"DRIVER=amdgpu\nPCI_SLOT_NAME={PCI}\n")
        (self.device / "gpu_busy_percent").write_text("0\n")
        (self.device / "driver").symlink_to(b / "sys/bus/pci/drivers/amdgpu")
        (b / "icd.json").write_text("{}\n")
        (b / "bundle/COMMIT").write_text(COMMIT + "\n")
        (b / "said").write_text(GOOD + "\n")
        (b / "kernel").write_text("__CURSOR=c0\n_TRANSPORT=kernel\nMESSAGE=usb 1-1: new device\n\n")
        self.digest = hashlib.sha256((b / "bundle/vk_smoke").read_bytes()).hexdigest()

    @staticmethod
    def script(path, text):
        path.write_text(text)
        path.chmod(path.stat().st_mode | stat.S_IXUSR)

    def run_case(self, case="start", digest=None, out="result", **env):
        args = ["--card", case, str(self.b / "bundle/vk_smoke"), COMMIT, digest or self.digest, str(self.b / out)]
        done = subprocess.run(["bash", str(self.b / "scripts/vk_radv_cases.sh"), *args], env={**os.environ, **env}, capture_output=True, text=True, timeout=200)
        calls = (self.b / "calls").read_text().splitlines() if (self.b / "calls").exists() else []
        return done.returncode, done.stdout + done.stderr, calls

    def stopped(self):
        file = self.b / "amd/STOPPED"
        return file.read_text() if file.exists() else ""

    def test_the_parameters_are_the_chips_and_its_stopped_is_its_own(self):
        ask = '. "$1/card_step.sh"; theirs=$CARD_STOPPED; . "$1/card_amd.sh"; card_amd 0000:0f:00.0 128; echo "$CARD_PCI $CARD_NODE $CARD_KMOD $CARD_ICD"; echo "$CARD_STOPPED"; [ "$CARD_STOPPED" != "$theirs" ] && [ "$CARD_SIGNS" = "$CARD_SIGNS_AMD" ]'
        said = subprocess.run(["bash", "-c", ask, "sh", str(self.source)], capture_output=True, text=True, timeout=30)
        self.assertEqual((said.returncode, said.stdout.split("\n")[:2]), (0, [f"{PCI} 128 amdgpu /usr/share/vulkan/icd.d/radeon_icd.json", "/opt/vesuvite-lab/records/amd-boot/STOPPED"]), said.stderr)

    def test_each_of_the_four_cases_is_one_test_of_the_checked_program_under_the_frame(self):
        for case, name in CASES.items():
            with self.subTest(case=case):
                self.fresh()
                rc, out, calls = self.run_case(case, VSV_VK_DEVICE="another", VK_DRIVER_FILES="/nowhere", CARD_STOPPED="/elsewhere")
                self.assertEqual(rc, 0, out)
                self.assertEqual(calls, [f"--exact {name} --ignored --nocapture --test-threads=1"], out)
                env = dict(line.split("=", 1) for line in (self.b / "env").read_text().splitlines() if "=" in line)
                want = {"VSV_RADV_NODE": "128", "VSV_VK_REQUIRE_DEVICE": "1", "VK_DRIVER_FILES": f"{self.b}/icd.json",
                        "VK_LAYER_SETTINGS_PATH": str(self.b / "result"), "CARD_STOP_FILE": str(self.b / "result/please-end")}
                self.assertEqual({key: env.get(key) for key in want}, want)
                self.assertNotIn("VSV_VK_DEVICE", env)
                self.assertIn("validate_sync = true", (self.b / "result/vk_layer_settings.txt").read_text())
                self.assertEqual(self.stopped(), "")

    def test_a_made_up_fault_line_stops_by_its_sign(self):
        for line in SIGNS:
            with self.subTest(line=line):
                self.fresh()
                (self.b / "line").write_text(line)
                rc, out, _ = self.run_case()
                self.assertEqual(rc, 99, out)
                self.assertIn(line, self.stopped(), out)

    def test_an_ordinary_amdgpu_line_stops_too_and_another_drivers_line_does_not(self):
        (self.b / "line").write_text("amdgpu 0000:0f:00.0: amdgpu: SMU is resumed successfully!")
        rc, out, _ = self.run_case()
        self.assertEqual(rc, 99, out)
        self.assertIn("radv_no_amdgpu_line says no", self.stopped(), out)
        self.fresh()
        (self.b / "line").write_text("usb 1-2: new device")
        rc, out, _ = self.run_case()
        self.assertEqual((rc, self.stopped()), (0, ""), out)

    def test_a_line_in_the_journals_binary_form_stops_and_the_cursors_own_record_does_not(self):
        line = b"amdgpu 0000:0f:00.0: amdgpu: SMU is resumed\nsuccessfully"
        record = b"__CURSOR=c7\n_TRANSPORT=kernel\nMESSAGE\n" + len(line).to_bytes(8, "little") + line + b"\n\n"
        (self.b / "record").write_bytes(record)
        rc, out, _ = self.run_case()
        self.assertEqual(rc, 99, out)
        self.assertIn("radv_no_amdgpu_line says no", self.stopped(), out)
        self.fresh()
        # The last record before the step is where the stream begins: it is in the stream and not new.
        (self.b / "kernel").write_text("__CURSOR=c0\n_TRANSPORT=kernel\nMESSAGE=amdgpu 0000:0f:00.0: [drm] Cannot find any crtc or sizes\n\n")
        rc, out, _ = self.run_case()
        self.assertEqual((rc, self.stopped()), (0, ""), out)

    def test_the_any_line_rule_leaves_a_fault_sign_to_the_frames_scan(self):
        # Both read a log that grows: a sign that arrives between them must not be reported as an ordinary line.
        rule = (self.source / "vk_radv_cases.sh").read_text().split("export_without_amdgpu='")[1].split("\n'\n")[0]

        def stops(message):
            (self.b / "export").write_bytes(b"__CURSOR=c0\nMESSAGE=before\n\n__CURSOR=c1\n" + message)
            ask = '. "$1"; python3 -SIc "$2" "$3" "$CARD_SIGNS_AMD"'
            return subprocess.run(["bash", "-c", ask, "sh", str(self.source / "card_step.sh"), rule, str(self.b / "export")], timeout=30).returncode != 0

        for line in SIGNS:
            self.assertFalse(stops(f"MESSAGE={line}\n\n".encode()), line)
            self.assertFalse(stops(f"MESSAGE={line[:40]}".encode()), "a line still being written")
            data = line.encode()
            self.assertTrue(stops(b"MESSAGE\n" + len(data).to_bytes(8, "little") + data + b"\n\n"), "the frame's scan reads no binary form")
        self.assertTrue(stops(b"MESSAGE=amdgpu 0000:0f:00.0: amdgpu: SMU is resumed successfully!\n\n"))

    def test_the_output_the_chip_gave_on_30_december_is_green(self):
        (self.b / "said").write_text(REAL)
        rc, out, _ = self.run_case("bytes")
        self.assertEqual(rc, 0, out)
        self.assertIn("green  radv_boot::bytes_go_both_ways_at_the_titles_addresses", out)

    def test_a_stop_asks_the_program_by_the_stop_file(self):
        (self.b / "line").write_text(SIGNS[0])
        (self.b / "hang").write_text("")
        rc, out, _ = self.run_case()
        self.assertEqual(rc, 99, out)
        self.assertRegex(out, "reaped case, process [0-9]+, status 86")

    def test_a_fault_line_from_before_or_a_chip_that_is_not_well_starts_nothing(self):
        broken = {
            "old sign": lambda: (self.b / "old").write_text(f"MESSAGE={SIGNS[0]}\n"),
            "no load read": lambda: (self.device / "gpu_busy_percent").unlink(),
            "no render node": lambda: shutil.rmtree(self.device / "drm"),
            "another address": lambda: (self.device / "uevent").write_text("PCI_SLOT_NAME=0000:01:00.0\n"),
        }
        for what, break_it in broken.items():
            with self.subTest(what=what):
                self.fresh()
                break_it()
                rc, out, calls = self.run_case()
                self.assertEqual((rc, calls), (99, []), out)
                self.assertNotEqual(self.stopped(), "", out)

    def test_a_case_that_is_not_green_is_red_and_stops_nobody_else(self):
        red = [("running 1 test\ntest result: FAILED. 0 passed; 1 failed", "101"), (GOOD + "\nNOTHING CHECKED", "0"), (GOOD + "\nSKIPPED x", "0"),
               (GOOD + "\nSYNC-HAZARD-WRITE-AFTER-WRITE", "0"), (GOOD + "\nERROR_DEVICE_LOST", "0"), (GOOD + "\n!!! case worker: the card does not say it is idle.", "0"), (GOOD.replace(", radv Mesa", ", NVIDIA"), "0"),
               (GOOD.replace("ended: ", "left: "), "0"), (GOOD.replace("radv case done: start:", "radv case done: other:"), "0"),
               ("running 0 tests\ntest result: ok. 0 passed", "0"), (GOOD, "86")]
        for said, status in red:
            with self.subTest(said=said, status=status):
                self.fresh()
                (self.b / "said").write_text(said + "\n")
                (self.b / "status").write_text(status)
                rc, out, calls = self.run_case()
                self.assertEqual((rc, len(calls)), (1, 1), out)
                self.assertEqual(self.stopped(), "", "a red test is no fault of a card")

    def test_what_was_not_read_and_a_used_folder_run_nothing(self):
        rc, out, calls = self.run_case(digest="0" * 64)
        self.assertEqual((rc, calls), (64, []), out)
        rc, out, calls = self.run_case("everything")
        self.assertEqual((rc, calls), (64, []), out)
        (self.b / "result").mkdir()
        rc, out, calls = self.run_case()
        self.assertEqual((rc, calls), (64, []), out)
        (self.b / "result").rmdir()
        (self.device / "driver").unlink()
        rc, out, calls = self.run_case()
        self.assertEqual((rc, calls), (64, []), out)

    def fresh(self):
        for name in ("calls", "env", "line", "record", "hang", "status", "old", "amd/STOPPED", "turns/gpu.held"):
            (self.b / name).unlink(missing_ok=True)
        shutil.rmtree(self.b / "result", ignore_errors=True)
        (self.b / "said").write_text(GOOD + "\n")
        (self.b / "kernel").write_text("__CURSOR=c0\n_TRANSPORT=kernel\nMESSAGE=usb 1-1: new device\n\n")
        (self.device / "gpu_busy_percent").write_text("0\n")
        (self.device / "drm/renderD128").mkdir(parents=True, exist_ok=True)
        (self.device / "uevent").write_text(f"DRIVER=amdgpu\nPCI_SLOT_NAME={PCI}\n")


# name | file | the text of a guard | what stands there instead | the test that has to fail
FAULTS = [
    ("its own STOPPED", "card_amd.sh", "CARD_STOPPED=$CARD_VESUVITE/records/amd-boot/STOPPED", ":", "parameters"),
    ("the AMD signs", "card_amd.sh", "CARD_SIGNS=$CARD_SIGNS_AMD", "CARD_SIGNS=$CARD_SIGNS_NVIDIA", "fault_line_stops_by_its_sign"),
    ("the render node", "card_amd.sh", '[ -e "$d/drm/renderD$3" ] &&', "", "not_well"),
    ("the load read", "card_amd.sh", 'busy=$(cat "$d/gpu_busy_percent")', "busy=0", "not_well"),
    ("any amdgpu line", "vk_radv_cases.sh", "CARD_ALSO=radv_no_amdgpu_line", ":", "ordinary_amdgpu_line"),
    ("the binary form", "vk_radv_cases.sh", "if not equals:", "if not equals and False:", "binary_form"),
    ("the cursor's own record", "vk_radv_cases.sh", "if records and name", "if name", "binary_form"),
    ("the signs left to the frame", "vk_radv_cases.sh", "and not (equals and signs.search", "and not (False and signs.search", "leaves_a_fault_sign"),
    ("a line behind libtest's", "vk_radv_cases.sh", "! grep -qE '(^|\\.\\.\\. )device .*, radv '", "! grep -qE '^device .*, radv '", "30_december"),
    ("the ignored case", "vk_radv_cases.sh", '--exact "$name" --ignored', '--exact "$name"', "each_of_the_four"),
    ("the node's variable", "vk_radv_cases.sh", 'VSV_RADV_NODE="$CARD_NODE" ', "", "each_of_the_four"),
    ("the layer's settings", "vk_radv_cases.sh", 'CARD_ENV+=(VK_LAYER_SETTINGS_PATH="$CARD_OUT")', ":", "each_of_the_four"),
    ("the validation layer's word", "vk_radv_cases.sh", '[[ $name != *vk_control_* ]] && grep -qE "$complaint"', "false && grep -qE \"$complaint\"", "not_green"),
    ("a lost device", "vk_radv_cases.sh", 'if grep -qE "$lost" <<<"$out"; then', "if false; then", "not_green"),
    ("nothing checked", "vk_radv_cases.sh", '*"SKIPPED "* || $out == *"NOTHING CHECKED"* ||', '*"never"* ||', "not_green"),
    ("the checked end", "vk_radv_cases.sh", '$out != *"ended: "*', '-z x', "not_green"),
    ("by RADV", "vk_radv_cases.sh", "[[ $5 == card ]] &&", "false &&", "not_green"),
    ("the case's own line", "vk_radv_cases.sh", '|| $out != *"$want"* ]]', "]]", "not_green"),
    ("a new folder", "vk_radv_cases.sh", '[[ ! -e $6 ]] ||', "true ||", "used_folder"),
    ("the program read", "vk_radv_cases.sh", 'card_device && card_program "$2" "$3" "$4" || exit 64', 'card_device || exit 64; CARD_FILE=$2', "not_read"),
]


def faults():
    red = 0
    for what, name, text, instead, test in FAULTS:
        with tempfile.TemporaryDirectory() as tmp:
            for script in ("card_step.sh", "card_amd.sh", "vk_radv_cases.sh"):
                shutil.copy(SCRIPTS / script, Path(tmp) / script)
            planted = Path(tmp) / name
            s = planted.read_text()
            assert s.count(text) == 1, f"{what}: the text is there {s.count(text)} times"
            planted.write_text(s.replace(text, instead))
            out = subprocess.run([sys.executable, __file__, "-k", test], env={**os.environ, "RADV_SCRIPTS": tmp}, capture_output=True, text=True, timeout=600)
            failed = out.returncode != 0 and "Ran 1 test" in out.stderr and "FAIL" in out.stderr
            red += failed
            print(f"{'red as it should be' if failed else 'STILL GREEN'}  {what}: {test}", flush=True)
    print(f"{red} of {len(FAULTS)} planted faults turned their test red")
    return red == len(FAULTS)


if __name__ == "__main__":
    if sys.argv[1:] == ["--faults"]:
        sys.exit(0 if faults() else 1)
    unittest.main()
