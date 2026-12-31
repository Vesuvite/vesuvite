#!/usr/bin/env python3
"""Does every crate still compile, for Windows and for Linux, tests included? For every gate, on Linux; nothing is linked or run.

  check_builds.py              the passes below in order; ends 1 at the first one with an error, with the first error whole and the others in a line each
  check_builds.py --only NAME  one pass
  check_builds.py --record WHY keep what this run covered in check_builds.json: a later run that covers less is red
  check_builds.py --plan       print what would run and end

On the shared PC, under the heavy lock of the parallel lanes:
  CARGO_BUILD_JOBS=10 crew run --kind build --mem 8G -- nice -n 19 python3 scripts/check_builds.py
With CARGO_BUILD_JOBS set it stays on that many processors: 10 jobs alone ran up to 51 threads at once. Measured on 26 Dec
2026 before that, beside other builds: from an empty folder 638 s, 7.9 GB of memory, 7.5 GB on disk; with everything
unchanged already built 95 s.

Passes, each a `cargo check` of the whole workspace:
  windows              libraries and programs for x86_64-pc-windows-msvc, as shipped (no feature that only a test asks for)
  windows-tests        the same with every test compiled
  windows-diagnostics  the second with the feature `diagnostics`
  linux-tests          every library, program and test for Linux: gates that name crates one by one leave some out

What is covered is counted from what the compiler read (its dep-info files), not from what the tree holds: a file with a
part for Windows that no Windows pass opened is named. Not covered: `tools/corpus-gate` (its own workspace), linking
(`linux/build.sh --windows`), and whether anything works.

Needs cargo-xwin, clang-cl, lld-link and dxc (`linux/build.sh --windows --check-deps`). The toolchain is the pinned
one of rust-toolchain.toml with its own rustc: a system rustc first on PATH has no Windows `core` (E0463). Own target
folder, `CARGO_TARGET_DIR` or target/check-builds. Jobs: `CARGO_BUILD_JOBS`.
"""
import argparse, collections, json, os, re, shutil, subprocess, sys, time
from pathlib import Path

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TARGET = "x86_64-pc-windows-msvc"
WINDOWS = ["xwin", "check", "--target", TARGET, "--xwin-arch", "x86_64", "--workspace"]
PASSES = {
    "windows": [*WINDOWS, "--lib", "--bins"],
    "windows-tests": [*WINDOWS, "--all-targets"],
    "windows-diagnostics": [*WINDOWS, "--all-targets", "--features", "diagnostics"],
    "linux-tests": ["check", "--workspace", "--all-targets"],
}
OS = r'(?:{}|target_os\s*=\s*"{}")'
CONDITION = re.compile(r"cfg(?:!|_attr)?\s*\(.*")
NOT_WINDOWS = re.compile(r"not\s*\(\s*" + OS.format("windows", "windows") + r"\s*\)")
FOR_WINDOWS = re.compile(r"\bwindows\b|not\s*\(\s*" + OS.format("unix", "linux") + r"\s*\)")

RECORDED = Path(__file__).with_suffix(".json")  # what the last recorded run covered, and why it is another than before
LINUX_FILE = re.compile(r'^#!\[cfg\((?:target_os\s*=\s*"linux"|unix)\)\]', re.M)  # a whole program left out elsewhere


def pinned(text):
    channel = re.search(r'^\s*channel\s*=\s*"([^"]+)"', text, re.M)
    if not channel:
        sys.exit("check_builds: rust-toolchain.toml names no channel")
    return channel.group(1)


def tool(name, channel):
    found = subprocess.run(["rustup", "which", "--toolchain", channel, name], capture_output=True, text=True)
    if found.returncode:
        sys.exit(f"check_builds: no {name} of toolchain {channel}: {found.stderr.strip()}")
    return found.stdout.strip()


def environment():
    missing = [t for t in ("rustup", "cargo-xwin", "clang-cl", "lld-link", "dxc") if not shutil.which(t)]
    if missing:
        sys.exit(f"check_builds: not installed: {', '.join(missing)}")
    channel = pinned(Path(ROOT, "rust-toolchain.toml").read_text())
    cargo, rustc = tool("cargo", channel), tool("rustc", channel)
    libs = subprocess.run([rustc, "--print", "target-libdir", "--target", TARGET], capture_output=True, text=True, check=True).stdout.strip()
    if not os.path.isdir(libs):
        sys.exit(f"check_builds: toolchain {channel} lacks {TARGET}: rustup target add --toolchain {channel} {TARGET}")
    env = os.environ | {"RUSTC": rustc, "CARGO": cargo, "PATH": os.path.dirname(cargo) + os.pathsep + os.environ["PATH"]}
    env.setdefault("CARGO_TARGET_DIR", os.path.join(ROOT, "target", "check-builds"))
    env.setdefault("RUSTFLAGS", "-C target-cpu=x86-64-v3")  # as linux/build.sh
    return cargo, env


def files_of(dep_info):
    """The sources a dep-info file names, without cargo's own lines."""
    names = set()
    for line in dep_info.splitlines():
        if line.endswith(":") and not line.startswith("#"):
            names.add(line[:-1].replace("\\ ", " "))
    return names


def dep_info(message):
    """The dep-info file beside the first library or metadata file of a compiler message."""
    for name in message["filenames"]:
        folder, file = os.path.split(name)
        stem, end = os.path.splitext(file)
        if end in (".rmeta", ".rlib"):
            return os.path.join(folder, stem.removeprefix("lib") + ".d")
    return None


class Pass:
    def __init__(self):
        self.errors, self.warnings, self.read = [], set(), set()
        self.crates, self.targets, self.tests, self.empty = set(), set(), set(), set()

    def take(self, line, root=ROOT):
        """One line of cargo's JSON."""
        try:
            message = json.loads(line)
        except ValueError:
            raise SystemExit(f"check_builds: cargo wrote a line that is not JSON: {line[:200]}")
        ours = message.get("manifest_path", "").startswith(root + os.sep)
        if message["reason"] == "compiler-message":
            said = message["message"]
            if said["level"].startswith("error"):
                self.errors.append(said["rendered"])
            elif ours and said["level"] == "warning" and said["spans"]:
                self.warnings.add(((said["code"] or {}).get("code", "no name"), " ".join(line.strip() for line in said["rendered"].splitlines()[:2])))
        elif message["reason"] == "compiler-artifact" and ours and "custom-build" not in message["target"]["kind"]:
            crate = os.path.relpath(os.path.dirname(message["manifest_path"]), root)
            target = (crate, message["target"]["kind"][0], message["target"]["name"])
            self.crates.add(crate)
            (self.tests if message["profile"]["test"] else self.targets).add(target)
            if LINUX_FILE.search(Path(message["target"]["src_path"]).read_text(encoding="utf-8")):
                self.empty.add(target)
            deps = dep_info(message)
            if not deps or not os.path.exists(deps):
                raise SystemExit(f"check_builds: no dep-info for {target}: what was read cannot be counted")
            for name in files_of(Path(deps).read_text()):
                self.read.add(os.path.relpath(os.path.join(root, name), root))


def windows_files():
    """Our sources with a part for Windows alone."""
    found = set()
    for name in subprocess.run(["git", "ls-files", "crates/*.rs", "apps/*.rs"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.split("\n"):
        if name and os.path.exists(os.path.join(ROOT, name)):
            if for_windows(Path(ROOT, name).read_text(encoding="utf-8")):
                found.add(name)
    return found


def for_windows(text):
    """A condition Windows meets and Linux does not, on one line."""
    return any(FOR_WINDOWS.search(NOT_WINDOWS.sub("", found.group())) for found in map(CONDITION.search, text.splitlines()) if found)


def pin(jobs, allowed):
    """The processors for so many jobs: a job is no thread, rustc and the C compiler start more."""
    return set(sorted(allowed)[-jobs:])


def run(name, cargo, env):
    started, done = time.time(), Pass()
    command = [cargo, *PASSES[name], "--message-format", "json"]
    # Cargo's own words go to stderr as they come.
    with subprocess.Popen(command, cwd=ROOT, env=env, stdout=subprocess.PIPE, text=True) as cargo_run:
        for line in cargo_run.stdout:
            if line.strip():
                done.take(line)
    code = cargo_run.returncode
    if code or done.errors:
        print(f"\ncheck_builds: RED in pass {name}, {len(done.errors)} errors; the first:\n")
        print(done.errors[0] if done.errors else f"cargo ended with {code} and no compiler error; read its lines above")
        for text in done.errors[1:]:
            print("then: " + " ".join(line.strip() for line in text.splitlines()[:2]))
        sys.exit(1)
    if not done.crates:
        sys.exit(f"check_builds: RED: pass {name} compiled nothing of ours")
    print(f"{name}: green in {time.time() - started:.0f} s; {len(done.crates)} crates, {len(done.targets)} targets, "
          f"{len(done.tests)} of them again as tests, {len(done.read)} source files read, {len(done.warnings)} warnings")
    return done


def missed(passes):
    """The crates of the workspace no pass compiled."""
    crates = {os.path.dirname(p) for p in subprocess.run(["git", "ls-files", "crates/*/Cargo.toml", "apps/*/Cargo.toml"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.split()}
    return crates - set.union(*(p.crates for p in passes.values()))


def counts(passes):
    """For each system: the crates whose shipped code was compiled, those whose tests were, and the test programs that are not empty there."""
    of = {system: [p for name, p in passes.items() if name.startswith(system)] for system in ("windows", "linux")}
    there = lambda system, p: p.tests - p.empty if system == "windows" else p.tests
    return {
        system: {
            "shipped crates": len({crate for p in some for crate, kind, _ in p.targets if kind in ("lib", "bin")}),
            "tested crates": len({crate for p in some for crate, _, _ in there(system, p)}),
            "test programs": len({test for p in some for test in there(system, p)}),
        }
        for system, some in of.items()
    }


def fallen(now, before):
    """What a recorded run covered and this one does not."""
    return [f"{system}: {what} {now[system][what]}, recorded {number}" for system in ("windows", "linux") for what, number in before[system].items() if now[system][what] < number]


def line(now):
    """The line a gate pastes."""
    return "; ".join(f"{system}: shipped code of {n['shipped crates']} crates, tests of {n['tested crates']} crates in {n['test programs']} programs" for system, n in now.items())


def report(passes):
    if left := missed(passes):
        sys.exit(f"check_builds: RED: crates of the workspace that no pass compiled: {', '.join(sorted(left))}")
    for name, done in passes.items():
        kinds = collections.Counter(kind for _, kind, _ in done.tests)
        print(f"\n{name}, crates: {', '.join(sorted(done.crates))}")
        print("  tests compiled, not run: " + (", ".join(f"{n} {kind}" for kind, n in sorted(kinds.items())) or "none"))
    if windows := {name: p for name, p in passes.items() if name.startswith("windows")}:
        read, ours = set.union(*(p.read for p in windows.values())), windows_files()
        if empty := set.union(*(p.empty & p.tests for p in windows.values())):
            print(f"\n{len(empty)} of the test programs are for Linux as a whole, empty for Windows: {', '.join(sorted(name for _, _, name in empty))}")
        print(f"\nfiles with a part for Windows: {len(ours)}, read by the compiler for Windows: {len(ours & read)}")
        for name in sorted(ours - read):
            print(f"  not read: {name}")
        # A name nobody uses is usual where a part is Linux's alone. Anything else that Linux does not have is worth a look.
        warned = set.union(*(p.warnings for p in windows.values()))
        names = collections.Counter(name for name, _ in warned)
        print("warnings under Windows: " + (", ".join(f"{n} {name}" for name, n in names.most_common()) or "none"))
        if "linux-tests" in passes:
            for name, text in sorted(warned - passes["linux-tests"].warnings):
                if name != "dead_code":
                    print(f"  not under Linux: {text}")
    print("\nnot shown: linking, tools/corpus-gate, and whether any of it works")


def main():
    ask = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ask.add_argument("--plan", action="store_true")
    ask.add_argument("--only", choices=PASSES)
    ask.add_argument("--record", metavar="WHY", help="keep what this run covered as what the next ones must cover")
    asked = ask.parse_args()
    cargo, env = environment()
    names = [asked.only] if asked.only else list(PASSES)
    if asked.plan:
        print(f"{cargo}\ntarget folder {env['CARGO_TARGET_DIR']}")
        for name in names:
            print(f"{name}: cargo {' '.join(PASSES[name])}")
        return
    if asked.only and asked.record:
        ask.error("--record needs every pass")
    if asked.record is not None and not asked.record.strip():
        ask.error("--record needs a reason")
    if jobs := os.environ.get("CARGO_BUILD_JOBS"):
        os.sched_setaffinity(0, pin(int(jobs), os.sched_getaffinity(0)))
    began = time.time()
    passes = {name: run(name, cargo, env) for name in names}
    report(passes)
    now, seconds = counts(passes), round(time.time() - began)
    if asked.only:
        print(f"check_builds: {asked.only} ALONE green in {seconds} s; no gate's answer")
        return
    recorded = json.loads(RECORDED.read_text())
    if asked.record:
        recorded.append(now | {"why": asked.record})
        RECORDED.write_text("[\n" + ",\n".join("  " + json.dumps(entry) for entry in recorded) + "\n]\n")
    elif less := fallen(now, recorded[-1]):
        sys.exit(f"check_builds: RED: it covers less than recorded: {', '.join(less)}. If that is meant: --record WHY")
    print(f"check_builds: GREEN in {seconds} s, {len(names)} passes; {line(now)}")


if __name__ == "__main__":
    main()
