#!/usr/bin/env python3
"""Flag `static Atomic*` counters that are written but never read or registered."""

import argparse
import re
import sys
from bisect import bisect_right
from dataclasses import dataclass, field
from pathlib import Path

SCAN_DIRS = ("crates", "apps")
DEFAULT_ALLOWLIST = Path(__file__).resolve().parent / "allowlist.txt"
ATOMIC_TYPE = r"Atomic(?:Usize|Isize|U64|I64|U32|I32|U16|I16|U8|I8|Bool)"
STORE_METHODS = {"store"}
RMW_METHODS = {
    "fetch_add", "fetch_sub", "fetch_or", "fetch_and", "fetch_xor", "fetch_nand",
    "fetch_max", "fetch_min", "fetch_update", "swap",
    "compare_exchange", "compare_exchange_weak", "compare_and_swap",
}
WRITE_METHODS = STORE_METHODS | RMW_METHODS
DISCARD_CHAIN = {"ok", "is_ok", "is_err", "err"}
IDENT_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
STATIC_RE = re.compile(r"(?<![\w'])static\s+(?:mut\s+)?(?P<name>[A-Za-z_]\w*)\s*:")
VIS_BEFORE_RE = re.compile(r"(?<![\w])pub\b\s*(?:\([^)]*\))?\s*$")
FORMAT_ARG_RE = re.compile(r"\{([A-Za-z_]\w*)\s*(?::[^{}]*)?\}")
USE_RE = re.compile(r"(?<![\w'])use\b[^;]*;")
CFG_TEST_RE = re.compile(r"#\s*\[\s*cfg\s*\(\s*(?:test|all\s*\(\s*test\s*[,)][^\]]*)\)\s*\]")
INNER_CFG_TEST_RE = re.compile(r"#\s*!\s*\[\s*cfg\s*\(\s*test\s*\)\s*\]")
ATTR_RE = re.compile(r"\s*#\s*\[")
MOD_DECL_RE = re.compile(r"\s*(?:pub\b\s*(?:\([^)]*\))?\s*)?mod\s+(\w+)\s*;")
PATH_ATTR_RE = re.compile(r'#\s*\[\s*path\s*=\s*"([^"]*)"\s*\]')
FN_RE = re.compile(r"\bfn\s+([A-Za-z_]\w*)")
BRACE_RE = re.compile(r"[{}]")
CLOSE = {"(": ")", "[": "]", "{": "}"}


NON_NEWLINE_RE = re.compile(r"[^\n]")
LITERAL_RE = re.compile(
    r"//[^\n]*|/\*|(?<![A-Za-z0-9_])(?P<raw>(?:b|c)?r(?P<hashes>#*)\")|(?:(?<![A-Za-z0-9_])[bc])?\"|'"
)


def blanked(segment):
    return NON_NEWLINE_RE.sub(" ", segment)


def strip_source(src):
    """Blank comments and string/char literals, keeping offsets; also return format-arg identifier hits."""
    pieces = []
    fmt_hits = []
    n = len(src)
    keep_from = 0
    i = 0
    while True:
        m = LITERAL_RE.search(src, i)
        if not m:
            break
        tok = m.group(0)
        if tok.startswith("//"):
            start, end = m.start(), m.end()
        elif tok == "/*":
            depth, end = 1, m.end()
            while end < n and depth:
                if src.startswith("/*", end):
                    depth, end = depth + 1, end + 2
                elif src.startswith("*/", end):
                    depth, end = depth - 1, end + 2
                else:
                    end += 1
            start = m.start()
        elif tok == "'":
            end = _char_literal_end(src, m.start())
            if not end:
                i = m.end()
                continue
            pieces.append(src[keep_from:m.start() + 1])
            pieces.append(blanked(src[m.start() + 1:end - 1]))
            keep_from = end - 1
            i = end
            continue
        else:
            body_start = m.end()
            if m.group("raw"):
                close = '"' + m.group("hashes")
                found = src.find(close, body_start)
                body_end = n if found < 0 else found
                end = n if found < 0 else found + len(close)
            else:
                j = body_start
                while j < n and src[j] != '"':
                    j += 2 if src[j] == "\\" else 1
                body_end = min(j, n)
                end = min(j + 1, n)
            for fm in FORMAT_ARG_RE.finditer(src, body_start, body_end):
                fmt_hits.append((fm.start(1), fm.group(1)))
            pieces.append(src[keep_from:body_start])
            pieces.append(blanked(src[body_start:body_end]))
            keep_from = body_end
            i = end
            continue
        pieces.append(src[keep_from:start])
        pieces.append(blanked(src[start:end]))
        keep_from = end
        i = end
    pieces.append(src[keep_from:])
    return "".join(pieces), fmt_hits


def _char_literal_end(src, i):
    n = len(src)
    if i + 1 >= n:
        return 0
    if src[i + 1] == "\\":
        j = src.find("'", i + 3)
        return j + 1 if 0 < j <= i + 12 else 0
    if i + 2 < n and src[i + 2] == "'" and src[i + 1] != "'":
        return i + 3
    return 0


def match_close(text, i):
    """Index of the bracket closing the one at text[i], or -1."""
    stack = []
    for j in range(i, len(text)):
        ch = text[j]
        if ch in CLOSE:
            stack.append(CLOSE[ch])
        elif ch in ")]}":
            if not stack or stack.pop() != ch:
                return -1
            if not stack:
                return j
    return -1


def item_end(text, i):
    """End offset of the item starting at i (after attributes): first top-level `;` or matching `}`."""
    depth = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if ch in "([":
            depth += 1
        elif ch in ")]":
            depth -= 1
        elif ch == "{" and depth <= 0:
            end = match_close(text, i)
            return n if end < 0 else end + 1
        elif ch == ";" and depth <= 0:
            return i + 1
        i += 1
    return n


def skip_attributes(text, i):
    while True:
        m = ATTR_RE.match(text, i)
        if not m:
            return i
        end = match_close(text, m.end() - 1)
        if end < 0:
            return len(text)
        i = end + 1


def blank_test_code(text):
    """Blank `#[cfg(test)]` items; return (text, out-of-line test modules as (name, path_attr), blanked ranges)."""
    out = list(text)
    test_mods = []
    ranges = []
    for m in CFG_TEST_RE.finditer(text):
        after = skip_attributes(text, m.end())
        mod = MOD_DECL_RE.match(text, after)
        if mod:
            before = text[max(0, m.start() - 200):m.start()]
            pa = PATH_ATTR_RE.findall(before + text[m.end():after])
            test_mods.append((mod.group(1), pa[-1] if pa else None))
        end = item_end(text, after)
        ranges.append((m.start(), end))
        for k in range(m.start(), end):
            if out[k] != "\n":
                out[k] = " "
    return "".join(out), test_mods, ranges


@dataclass
class Decl:
    name: str
    file: str
    line: int
    pos: int
    vis: str
    scope: tuple
    label: str
    crate: str
    local: bool = False
    test_read: bool = False
    reads: int = 0
    writes: int = 0
    key: str = ""


@dataclass
class SourceFile:
    rel: str
    text: str
    crate: str
    fmt_hits: list = field(default_factory=list)
    line_starts: list = field(default_factory=list)
    decls: list = field(default_factory=list)
    local_scopes: dict = field(default_factory=dict)

    def line_of(self, pos):
        return bisect_right(self.line_starts, pos)


def module_dir(path):
    if path.name in ("mod.rs", "lib.rs", "main.rs"):
        return path.parent
    return path.parent / path.stem


def crate_of(root, path):
    for parent in path.parents:
        if parent == root or root not in parent.parents:
            break
        if (parent / "Cargo.toml").is_file():
            return parent.relative_to(root).as_posix()
    return "/".join(path.relative_to(root).parts[:2])


def discover(root, dirs, include_tests):
    files = []
    for d in dirs:
        base = root / d
        if base.is_dir():
            files.extend(sorted(p for p in base.rglob("*.rs") if "target" not in p.relative_to(root).parts))
    if include_tests:
        return files, {}
    test_roots = {}
    texts = {}
    for p in files:
        raw = p.read_text(encoding="utf-8", errors="replace")
        stripped, _ = strip_source(raw)
        texts[p] = raw
        if INNER_CFG_TEST_RE.search(stripped):
            test_roots[p] = True
            continue
        _, mods, _ = blank_test_code(stripped)
        for name, path_attr in mods:
            if path_attr:
                cands = [p.parent / path_attr]
            else:
                md = module_dir(p)
                cands = [md / f"{name}.rs", md / name / "mod.rs"]
            for c in cands:
                if c.is_file():
                    test_roots[c] = True
    test_dirs = {module_dir(r) for r in test_roots}
    kept = []
    for p in files:
        rel = p.relative_to(root).parts
        if "tests" in rel[:-1] or "benches" in rel[:-1]:
            continue
        if p in test_roots or not test_dirs.isdisjoint(p.parents):
            continue
        kept.append(p)
    return kept, texts


class BraceTracker:
    """Forward-only tracker of the `{` stack at increasing offsets."""

    def __init__(self, text):
        self.text = text
        self.at = 0
        self.stack = []

    def stack_at(self, pos):
        text, stack = self.text, self.stack
        for m in BRACE_RE.finditer(text, self.at, pos):
            if m.group(0) == "{":
                stack.append(m.start())
            elif stack:
                stack.pop()
        self.at = pos
        return list(stack)


def enclosing_scope(text, stack):
    """Innermost block among `stack` that is not a module/extern/macro body: (start, end, fn_name) or None."""
    fn_name = None
    for brace in reversed(stack):
        fm = FN_RE.search(text[_header_start(text, brace):brace])
        if fm:
            fn_name = fm.group(1)
            break
    for brace in reversed(stack):
        header = text[_header_start(text, brace):brace]
        if re.search(r"\bmod\s+\w+\s*$", header) or re.search(r'\bextern\s*(?:"[^"]*"\s*)?$', header):
            continue
        if re.search(r"!\s*$", header) or re.search(r"\bmacro_rules!\s*\w+\s*$", header):
            continue
        end = match_close(text, brace)
        return (brace, len(text) if end < 0 else end, fn_name)
    return None


def _header_start(text, brace):
    j = brace - 1
    depth = 0
    while j >= 0:
        ch = text[j]
        if ch in ")]":
            depth += 1
        elif ch in "([":
            depth -= 1
        elif depth <= 0 and ch in ";{}":
            return j + 1
        j -= 1
    return 0


def read_type(text, i):
    depth = 0
    start = i
    n = len(text)
    while i < n:
        ch = text[i]
        if ch in "([<":
            depth += 1
        elif ch in ")]>":
            depth -= 1
        elif depth <= 0 and ch in "=;":
            return text[start:i], i
        i += 1
    return text[start:], n


def alias_pattern(texts):
    names = set()
    for text in texts:
        for m in re.finditer(r"\btype\s+([A-Za-z_]\w*)\s*(?:<[^=]*>)?\s*=\s*[^;]*\b" + ATOMIC_TYPE + r"\b[^;]*;", text):
            names.add(m.group(1))
    if not names:
        return re.compile(r"\b" + ATOMIC_TYPE + r"\b")
    return re.compile(r"\b(?:" + ATOMIC_TYPE + "|" + "|".join(sorted(names)) + r")\b")


def load_files(root, dirs, include_tests):
    paths, raw_cache = discover(root, dirs, include_tests)
    sources = []
    for p in paths:
        raw = raw_cache.get(p)
        if raw is None:
            raw = p.read_text(encoding="utf-8", errors="replace")
        stripped, fmt_hits = strip_source(raw)
        if not include_tests:
            stripped, _, blanked = blank_test_code(stripped)
            fmt_hits = [h for h in fmt_hits if not any(a <= h[0] < b for a, b in blanked)]
        starts = [0]
        for m in re.finditer("\n", stripped):
            starts.append(m.end())
        sources.append(
            SourceFile(
                rel=p.relative_to(root).as_posix(),
                text=stripped,
                crate=crate_of(root, p),
                fmt_hits=fmt_hits,
                line_starts=starts,
            )
        )
    return sources


def collect_decls(sources):
    atomic = alias_pattern([s.text for s in sources])
    for s in sources:
        use_blanked = USE_RE.sub(lambda m: re.sub(r"[^\n]", " ", m.group(0)), s.text)
        s.text = use_blanked
        seen = {}
        braces = BraceTracker(s.text)
        for m in STATIC_RE.finditer(s.text):
            ty, _ = read_type(s.text, m.end())
            if not atomic.search(ty):
                continue
            name = m.group("name")
            vm = VIS_BEFORE_RE.search(s.text, max(0, m.start() - 40), m.start())
            vis = re.sub(r"\s+", "", vm.group(0)) if vm else ""
            scope = enclosing_scope(s.text, braces.stack_at(m.start()))
            if scope:
                kind, label = "local", f"{scope[2] or '_'}::{name}"
            else:
                kind, label = "item", name
            dup = seen.get(label, 0) + 1
            seen[label] = dup
            key = f"{s.rel}:{label}" + (f"#{dup}" if dup > 1 else "")
            decl = Decl(name, s.rel, s.line_of(m.start()), m.start("name"), vis, scope or (0, len(s.text), None), label, s.crate)
            decl.key = key
            decl.local = kind == "local"
            s.decls.append(decl)
            if decl.local:
                s.local_scopes.setdefault(name, []).append((scope[0], scope[1]))


def call_discarded(text, start, after_call):
    """True when the value returned by the method call spanning to `after_call` is dropped."""
    j = after_call
    n = len(text)
    while True:
        k = j
        while k < n and text[k].isspace():
            k += 1
        m = re.compile(r"\.\s*([A-Za-z_]\w*)\s*\(\s*\)").match(text, k)
        if m and m.group(1) in DISCARD_CHAIN:
            j = m.end()
            continue
        break
    k = j
    while k < n and text[k].isspace():
        k += 1
    if k >= n or text[k] != ";":
        return False
    prefix = text[max(0, start - 200):start]
    if re.search(r"(?:^|[;{}])\s*(?:let\s+_\s*(?::[^=;]+)?=(?!=)|_\s*=(?!=))\s*$", prefix, re.S):
        return True
    return bool(re.search(r"(?:^|[;{}])\s*(?:unsafe\s*)?$", prefix, re.S)) or bool(
        re.search(r"(?:^|[;{}])\s*#\s*\[[^\]]*\]\s*$", prefix, re.S)
    )


def classify(text, pos, name):
    """Return 'write' for a discarded write, else 'read' (loads, consumed results, bare references)."""
    i = pos - 1
    while i >= 0 and text[i].isspace():
        i -= 1
    if i >= 0 and text[i] == "." and not (i > 0 and text[i - 1] == "."):
        return None
    j = pos + len(name)
    n = len(text)
    while True:
        while j < n and text[j].isspace():
            j += 1
        if j < n and text[j] == "[":
            end = match_close(text, j)
            if end < 0:
                return "read"
            j = end + 1
            continue
        break
    m = re.compile(r"\.\s*([A-Za-z_]\w*)\s*(?:::\s*<[^>]*>\s*)?\(").match(text, j)
    if not m or m.group(1) not in WRITE_METHODS:
        return "read"
    method = m.group(1)
    if method in STORE_METHODS:
        return "write"
    close = match_close(text, m.end() - 1)
    if close < 0:
        return "read"
    start = pos
    while True:
        pm = re.compile(r"(?:[A-Za-z_]\w*\s*::\s*)$").search(text[max(0, start - 80):start])
        if not pm:
            break
        start -= len(pm.group(0))
    return "write" if call_discarded(text, start, close + 1) else "read"


def build_index(sources, names):
    index = {}
    for s in sources:
        per = {}
        for m in IDENT_RE.finditer(s.text):
            if m.group(0) in names:
                per.setdefault(m.group(0), []).append(m.start())
        for pos, ident in s.fmt_hits:
            if ident in names:
                per.setdefault(ident, []).append(-pos - 1)
        index[s.rel] = per
    return index


def in_ranges(pos, ranges):
    return any(a <= pos < b for a, b in ranges)


def search_files(decl, sources_by_rel, sources, by_crate):
    owner = sources_by_rel[decl.file]
    if decl.local:
        return [owner]
    if decl.vis == "pub":
        return sources
    if decl.vis:
        return by_crate[decl.crate]
    owner_path = Path(decl.file)
    md = module_dir(owner_path).as_posix()
    return [s for s in sources if s.rel == decl.file or s.rel.startswith(md + "/")]


def analyze(sources):
    collect_decls(sources)
    by_rel = {s.rel: s for s in sources}
    by_crate = {}
    for s in sources:
        by_crate.setdefault(s.crate, []).append(s)
    decls = [d for s in sources for d in s.decls]
    names = {d.name for d in decls}
    index = build_index(sources, names)
    for d in decls:
        for s in search_files(d, by_rel, sources, by_crate):
            if s.rel != d.file and any(o.name == d.name for o in s.decls):
                continue
            shadows = [r for r in s.local_scopes.get(d.name, []) if not (s.rel == d.file and r == d.scope)]
            for pos in index[s.rel].get(d.name, []):
                implicit = pos < 0
                at = -pos - 1 if implicit else pos
                if d.local and not (s.rel == d.file and d.scope[0] <= at < d.scope[1]):
                    continue
                if not d.local and in_ranges(at, shadows):
                    continue
                if implicit:
                    d.reads += 1
                    continue
                if s.rel == d.file and pos == d.pos:
                    continue
                kind = classify(s.text, pos, d.name)
                if kind == "write":
                    d.writes += 1
                elif kind == "read":
                    d.reads += 1
    return [d for d in decls if d.writes > 0 and d.reads == 0]


def parse_allowlist(text):
    entries = (line.split("#", 1)[0].strip() for line in text.splitlines())
    return {entry for entry in entries if entry}


def read_allowlist(path):
    if not path or not Path(path).is_file():
        return set()
    return parse_allowlist(Path(path).read_text(encoding="utf-8"))


def render_allowlist(unread):
    header = [
        "# Baseline of unread static atomic counters; burn this file down to empty.",
        "# Format: <file>:<IDENT> or <file>:<fn>::<IDENT> for function-local statics.",
    ]
    return "\n".join(header + sorted(d.key for d in unread)) + "\n"


def run(root, dirs, allowlist, use_allowlist, strict_allowlist, include_tests, report_only, out=sys.stdout, err=sys.stderr):
    unread = sorted(analyze(load_files(root, dirs, include_tests)), key=lambda d: (d.file, d.line))
    if not include_tests:
        with_tests = {d.key for d in analyze(load_files(root, dirs, True))}
        for d in unread:
            d.test_read = d.key not in with_tests
    allowed = read_allowlist(allowlist) if use_allowlist else {}
    new = [d for d in unread if d.key not in allowed]
    known = [d for d in unread if d.key in allowed]
    current = {d.key for d in unread}
    stale = sorted(k for k in allowed if k not in current)
    note = lambda d: " (read only by test code)" if d.test_read else ""

    if report_only or not use_allowlist:
        for d in unread:
            print(f"{d.file}:{d.line}: {d.name} (written, never read){note(d)} [{d.key}]", file=out)
        print(f"{len(unread)} unread counter(s)", file=out)
        return 0 if report_only else (1 if unread else 0)

    for d in known:
        print(f"allowlisted: {d.file}:{d.line}: {d.name}{note(d)}", file=out)
    for key in stale:
        print(f"stale allowlist entry (fixed or removed): {key}", file=out)
    for d in new:
        print(f"{d.file}:{d.line}: {d.name}: static atomic is written but never read or registered{note(d)}", file=err)
    print(
        f"{len(unread)} unread counter(s): {len(known)} allowlisted, {len(new)} new, {len(stale)} stale allowlist entr{'y' if len(stale) == 1 else 'ies'}",
        file=out,
    )
    if new:
        return 1
    if stale and strict_allowlist:
        print("stale allowlist entries must be removed (--strict-allowlist)", file=err)
        return 1
    return 0


def main(argv=None):
    here = Path(__file__).resolve().parent
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=here.parent.parent, help="repository root")
    ap.add_argument("--dirs", nargs="+", default=list(SCAN_DIRS), help="directories under root to scan")
    ap.add_argument("--allowlist", type=Path, default=DEFAULT_ALLOWLIST)
    ap.add_argument("--no-allowlist", action="store_true", help="ignore the allowlist; any unread counter fails")
    ap.add_argument("--strict-allowlist", action="store_true", help="fail on stale allowlist entries")
    ap.add_argument("--report", action="store_true", help="list every unread counter and exit 0")
    ap.add_argument("--include-tests", action="store_true", help="also scan #[cfg(test)] code and tests/ dirs")
    ap.add_argument("--update-allowlist", action="store_true", help="rewrite the allowlist from the current findings")
    args = ap.parse_args(argv)
    root = args.root.resolve()
    if args.update_allowlist:
        unread = analyze(load_files(root, args.dirs, args.include_tests))
        args.allowlist.write_text(render_allowlist(unread), encoding="utf-8", newline="\n")
        print(f"wrote {len(unread)} entries to {args.allowlist}")
        return 0
    return run(
        root,
        args.dirs,
        args.allowlist,
        not args.no_allowlist,
        args.strict_allowlist,
        args.include_tests,
        args.report,
    )


if __name__ == "__main__":
    sys.exit(main())
