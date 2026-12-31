#!/usr/bin/env python3
"""Ledger of every test run, so that none has to be repeated for a later comparison.

docs/benchmarks/runs.jsonl holds one JSON object a line and is only ever appended to:
  {"run": ..., ...}               a run: what went in, what was measured, where the raw files are
  {"note_for": ..., "note": ...}  what somebody read from it later (pictures, a conclusion)

  run_ledger.py game <run> --commit C --scene S [--env A=1 B=2] [--cache DIR] [--purpose TEXT]
  run_ledger.py other <run> --kind replay --commit C --what TEXT --result TEXT [--files PATH ...]
  run_ledger.py note <run> TEXT
  run_ledger.py find [WORD ...]     every word has to occur in the entry or its notes
  run_ledger.py same --commit C --scene S [--env ...] [--cache DIR]   exit 0 and the entries if this run was made already, else 1
"""
import argparse, datetime, json, os, re, statistics, sys

HERE = os.path.dirname(os.path.abspath(__file__))
LEDGER = os.environ.get("RUN_LEDGER", os.path.join(HERE, "..", "docs", "benchmarks", "runs.jsonl"))
LOGS = os.environ.get("RUN_LOGS", "/opt/vesuvite-lab/target/logs")
WINDOW = 15  # the last windows of a log that count: the scene stands still there

# ---------------------------------------------------------------- the file


def load(path=LEDGER):
    """The runs in order, each with its notes."""
    runs, notes = [], {}
    if os.path.exists(path):
        for number, line in enumerate(open(path), 1):
            if not line.strip():
                continue
            try:
                entry = json.loads(line)
            except ValueError as e:
                sys.exit(f"{path}:{number}: not JSON: {e}")
            if "note_for" in entry:
                notes.setdefault(entry["note_for"], []).append(entry["note"])
            else:
                runs.append(entry)
    for r in runs:
        r["notes"] = notes.get(r["run"], [])
    return runs


def append(entry, path=LEDGER):
    with open(path, "a") as f:
        f.write(json.dumps(entry, ensure_ascii=False, sort_keys=False) + "\n")


# ---------------------------------------------------------------- reading a game run


def middle(values):
    return round(statistics.median(values), 2) if values else None


def read_log(text):
    """What a run.log says was measured; a value the log does not hold is None."""
    text = re.sub(r"\x1b\[[0-9;]*m", "", text)
    lines = text.splitlines()
    pace = [m for m in re.finditer(r"fps_telemetry: frame=\d+ fps=([\d.]+) frame_ms=([\d.]+)[^\n]*?prep_ms=([\d.]+) submit_ms=([\d.]+)", text)][-WINDOW:]
    card = [l for l in lines if "by what ran" in l][-WINDOW - 1 : -1]
    of = lambda pattern: [float(m[1]) for l in card for m in [re.search(pattern, l)] if m]
    waits = {
        "not_yet_sent": middle(of(r"between lists: a submission not yet sent ([\d.]+)")),
        "sent_not_begun": middle(of(r"between lists: a submission sent and not begun ([\d.]+)")),
    }
    memory = [l for l in lines if " l0_memory: " in l]
    held = lambda key: int(m[1]) if memory and (m := re.search(rf"\b{key}=(\d+)", memory[-1])) else None
    faults = next((l.split("faults: ", 1)[1] for l in reversed(lines) if "faults: " in l), "")
    first = next((m[1] for l in lines for m in [re.match(r"(\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d)", l)] if m), None)
    build = re.search(r"folder=(\S+?)/shader-replace-spv", text)
    scene = re.search(r"scene: prepared scene=(\S+) script=(\w+) save=(\w{16})", text)
    return {
        "started_utc": first,
        "build": build and build[1],
        "scene_name": scene and scene[1],
        "scene_script": scene and scene[2],
        "save": scene and scene[3],
        "fps": middle([float(m[1]) for m in pace]),
        "frame_ms": middle([float(m[2]) for m in pace]),
        "prep_ms": middle([float(m[3]) for m in pace]),
        "submit_ms": middle([float(m[4]) for m in pace]),
        "card_ms": middle(of(r"graphics queue ([\d.]+) ms")),
        "card_waits_ms": waits if card else None,
        "vram_mb": held("vram_mb"),
        "pss_mb": held("pss_mb"),
        "faults": dict(re.findall(r"([\w.]+)=(\d+)", faults)),
        "pictures": sorted(set(re.findall(r"scene: shot [\w-]+: (\S+)/[^/\s]+\.png", text))),
        "ended_by_scene": "scene: done" in text,
    }


def read_ram(text):
    """The peak of the game's RAM and what other programs used of the processor at the end."""
    rows = re.findall(r"^\S+ \d+ (\d+) anon=.*? others=([\d.-]+)", text, re.M)
    others = [float(o) for _, o in rows[-WINDOW:]]
    # What the driver moved from a full card into RAM is in the peak; a build that does not count it says "?".
    moved = [int(m) for m in re.findall(r" card_moved=(\d+)", text)]
    return {"ram_peak_mb": max((int(p) for p, _ in rows), default=None), "others_threads": middle(others), "card_moved_peak_mb": max(moved, default=None)}


def game(a):
    folder = os.path.join(LOGS, a.run)
    log = os.path.join(folder, "run.log")
    if not os.path.exists(log):
        sys.exit(f"no log {log}: nothing recorded")
    found = read_log(open(log, errors="replace").read())
    ram = os.path.join(folder, "ram.txt")
    found |= read_ram(open(ram).read()) if os.path.exists(ram) else {"ram_peak_mb": None, "others_threads": None, "card_moved_peak_mb": None}
    files = sorted(os.path.join(folder, f) for f in os.listdir(folder) if f.endswith((".veprof", ".trace", ".jsonl")))
    entry = {
        "run": a.run,
        "kind": "game",
        "commit": a.commit or commit_of(found["build"]),
        "scene": a.scene or found["scene_name"],
        "env": None if a.env_unknown else sorted(a.env),
        "cache": a.cache,
        "rc": a.rc,
        "purpose": a.purpose,
        "log": log,
        "files": files,
    } | found
    if any(r["run"] == a.run and r.get("started_utc") == found["started_utc"] for r in load()):
        sys.exit(f"{a.run} of {found['started_utc']} is in the ledger already")
    append(entry)
    print(f"ledger: {a.run} recorded: {line_of(entry)}")


def commit_of(build):
    path = os.path.join(build or "", "COMMIT")
    return open(path).read().strip()[:12] if os.path.exists(path) else None


# ---------------------------------------------------------------- other commands


def other(a):
    append(
        {
            "run": a.run,
            "kind": a.kind,
            "commit": a.commit,
            "env": sorted(a.env),
            "what": a.what,
            "result": a.result,
            "files": a.files,
            "started_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%S"),
        }
    )
    print(f"ledger: {a.run} recorded")


def note(a):
    if not any(r["run"] == a.run for r in load()):
        sys.exit(f"{a.run} is not in the ledger")
    append({"note_for": a.run, "note": a.text})


def line_of(r):
    if r["kind"] != "game":
        return f"{r['kind']}, {r['commit']}: {r['what']}: {r['result']}"
    n = lambda key, unit: f"{r[key]} {unit}" if r.get(key) is not None else f"no {key}"
    env = "switches unknown" if r["env"] is None else " ".join(r["env"]) or "no switches"
    return (
        f"{(r['commit'] or 'commit unknown')[:9]} {r['scene']}: {n('fps', 'fps')}, card {n('card_ms', 'ms')}, "
        f"RAM {n('ram_peak_mb', 'MB')}, others {n('others_threads', 'threads')}, rc {r['rc']}; {env}"
    )


def show(runs):
    for r in runs:
        print(f"{r['run']} ({r['started_utc']}): {line_of(r)}")
        for text in r["notes"]:
            print(f"    {text}")


def find(a):
    hits = [r for r in load() if all(w.lower() in json.dumps(r, ensure_ascii=False).lower() for w in a.words)]
    show(hits)
    print(f"{len(hits)} runs")
    return 0 if hits else 1


def is_same(r, commit, scene, env, cache):
    """Whether `r` had the same inputs and came to its end. Where a value is not known, it is not the same."""
    known = r["kind"] == "game" and r.get("commit") and r["env"] is not None and r.get("ended_by_scene")
    if not known or not (r["commit"].startswith(commit[:9]) or commit.startswith(r["commit"][:9])):
        return False
    return r["scene"] == scene and r["env"] == sorted(env) and r["cache"] == cache


def same(a):
    hits = [r for r in load() if is_same(r, a.commit, a.scene, a.env, a.cache)]
    show(hits)
    return 0 if hits else 1


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    s = p.add_subparsers(dest="command", required=True)
    c = s.add_parser("game")
    c.add_argument("run")
    c.add_argument("--commit"), c.add_argument("--scene"), c.add_argument("--cache"), c.add_argument("--purpose")
    c.add_argument("--rc", type=int), c.add_argument("--env", nargs="*", default=[]), c.add_argument("--env-unknown", action="store_true")
    c = s.add_parser("other")
    c.add_argument("run")
    c.add_argument("--kind", required=True), c.add_argument("--commit", required=True), c.add_argument("--what", required=True)
    c.add_argument("--result", required=True), c.add_argument("--env", nargs="*", default=[]), c.add_argument("--files", nargs="*", default=[])
    c = s.add_parser("note")
    c.add_argument("run"), c.add_argument("text")
    c = s.add_parser("find")
    c.add_argument("words", nargs="*")
    c = s.add_parser("same")
    c.add_argument("--commit", required=True), c.add_argument("--scene", required=True)
    c.add_argument("--env", nargs="*", default=[]), c.add_argument("--cache")
    a = p.parse_args()
    sys.exit({"game": game, "other": other, "note": note, "find": find, "same": same}[a.command](a))


if __name__ == "__main__":
    main()
