#!/usr/bin/env python3
"""Cluster and triage dual-GPU playtest replay regressions across JSONL runs.

Reuses `corpus-gate inspect` (no rebuilds, no A/B game launches) to:
1. Diff a baseline replay JSONL against a candidate replay JSONL and extract
   all verdict regressions (and improvements).
2. Collapse identical failure signatures (e.g. identical ULP + region + sample
   bits across multiple pipelines) into deduplicated clusters.
3. Optionally inspect each cluster representative with `corpus-gate inspect`
   using the exact profile pair implied by its mismatch class:
   - WAVE_LOWERING -> width 32 vs width 64 on profile 3f
   - VENDOR_SPLIT  -> profile 0f/nv-observation (RTX) vs 3f/exact (RADV) + --opt-diff
   - UNSTABLE      -> failing mode profile + --opt-diff
4. Optionally diff emitted SPIR-V/IR summaries between `--base-corpus-gate`
   and `--corpus-gate` for cross-commit pass attribution.
"""

from __future__ import annotations

import argparse
import difflib
import json
import os
import re
import shutil
import subprocess
import sys
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

PASS_VERDICTS = {"EXACT", "ORDER_ONLY", "VENDOR_FP_TOLERATED"}
SEVERITY_ORDER = {
    "EXACT": 0,
    "ORDER_ONLY": 1,
    "VENDOR_FP_TOLERATED": 2,
    "LOOP_CAP": 3,
    "UNSTABLE": 4,
    "DIVERGENT": 5,
    "GPU_HANG": 6,
    "UNADMITTED": 7,
    "FAILED": 8,
}

DEFAULT_CORPUS_GATE_CANDIDATES = (
    "/opt/vesuvite-lab/target/release/vesuvite-corpus-gate",
    "/opt/vesuvite-lab/target/release/corpus-gate",
    "target/release/vesuvite-corpus-gate",
    "target/release/corpus-gate",
)


@dataclass
class Regression:
    id: str
    kind: str
    first_hash: str
    pixel_hash: str | None
    old_verdict: str
    new_verdict: str
    transition_kind: str  # "pass_to_bad" | "bad_to_bad" | "pass_shift"
    split_class: str | None
    unstable_modes: list[str]
    max_ulp: int | None
    max_abs_diff: float | None
    has_nan_or_inf_diff: bool
    has_zero_vs_nonzero: bool
    has_sign_flip: bool
    first_diff_region: str | None
    concrete_samples: list[Any]
    feature_tags: list[str]
    detail: str
    signature_key: str


@dataclass
class Cluster:
    cluster_id: int
    signature_key: str
    kind: str
    transition: str
    mismatch_class: str
    representative: Regression
    members: list[str]
    inspect_results: list[dict[str, Any]] = field(default_factory=list)


def verdict_rank(verdict: str) -> int:
    return SEVERITY_ORDER.get(verdict, 99)


def load_jsonl(path: Path) -> dict[str, dict[str, Any]]:
    rows: dict[str, dict[str, Any]] = {}
    with path.open("r", encoding="utf-8") as fh:
        for lineno, raw in enumerate(fh, 1):
            line = raw.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{lineno}: invalid JSON: {exc}") from exc
            row_id = obj.get("id")
            if not isinstance(row_id, str) or not row_id:
                raise ValueError(f"{path}:{lineno}: missing string 'id'")
            rows[row_id] = obj
    return rows


def _sample_fingerprint(samples: list[Any]) -> str:
    if not samples:
        return ""
    first = samples[0]
    if isinstance(first, dict):
        keys = ("region", "index", "offset", "rtx32", "radv32", "radv64", "a", "b", "bits_a", "bits_b")
        picked = {k: first[k] for k in keys if k in first}
        return json.dumps(picked or first, sort_keys=True)
    return str(first)


def make_signature(row: dict[str, Any], old_verdict: str) -> str:
    diff = row.get("diff") or {}
    new_verdict = str(row.get("verdict", ""))
    split_class = diff.get("split_class") or ""
    unstable = ",".join(sorted(str(m) for m in (diff.get("unstable_modes") or [])))
    sample_fp = _sample_fingerprint(diff.get("concrete_samples") or [])
    if sample_fp:
        # Cluster identical bit-level diffs (e.g. 4x ms_ps with identical ulp + region + bits).
        parts = [
            str(row.get("kind", "")),
            old_verdict,
            new_verdict,
            split_class,
            unstable,
            str(diff.get("max_ulp")),
            str(diff.get("first_diff_region") or ""),
            sample_fp,
        ]
    else:
        # Without identical concrete samples, keep each shader in its own cluster so distinct
        # shaders are never silently merged.
        parts = [
            str(row.get("kind", "")),
            old_verdict,
            new_verdict,
            split_class,
            unstable,
            str(row.get("id", "")),
        ]
    return "|".join(parts)


def diff_replays(
    base_rows: dict[str, dict[str, Any]],
    cand_rows: dict[str, dict[str, Any]],
    *,
    include_tolerated_shifts: bool = False,
    only_ids: set[str] | None = None,
) -> tuple[list[Regression], list[dict[str, str]]]:
    regressions: list[Regression] = []
    improvements: list[dict[str, str]] = []

    for row_id in sorted(set(base_rows) & set(cand_rows)):
        if only_ids is not None and row_id not in only_ids:
            continue
        base = base_rows[row_id]
        cand = cand_rows[row_id]
        old_v = str(base.get("verdict", ""))
        new_v = str(cand.get("verdict", ""))
        if old_v == new_v:
            continue

        old_pass = old_v in PASS_VERDICTS
        new_pass = new_v in PASS_VERDICTS

        if not old_pass and new_pass:
            improvements.append({"id": row_id, "old_verdict": old_v, "new_verdict": new_v})
            continue

        transition_kind: str | None = None
        if old_pass and not new_pass:
            transition_kind = "pass_to_bad"
        elif not old_pass and not new_pass and verdict_rank(new_v) > verdict_rank(old_v):
            transition_kind = "bad_to_bad"
        elif old_pass and new_pass and verdict_rank(new_v) > verdict_rank(old_v):
            if include_tolerated_shifts:
                transition_kind = "pass_shift"
        if transition_kind is None:
            continue

        diff = cand.get("diff") or {}
        regressions.append(
            Regression(
                id=row_id,
                kind=str(cand.get("kind", "")),
                first_hash=str(cand.get("first_hash") or ""),
                pixel_hash=cand.get("pixel_hash"),
                old_verdict=old_v,
                new_verdict=new_v,
                transition_kind=transition_kind,
                split_class=diff.get("split_class"),
                unstable_modes=list(diff.get("unstable_modes") or []),
                max_ulp=diff.get("max_ulp"),
                max_abs_diff=diff.get("max_abs_diff"),
                has_nan_or_inf_diff=bool(diff.get("has_nan_or_inf_diff", False)),
                has_zero_vs_nonzero=bool(diff.get("has_zero_vs_nonzero", False)),
                has_sign_flip=bool(diff.get("has_sign_flip", False)),
                first_diff_region=diff.get("first_diff_region"),
                concrete_samples=list(diff.get("concrete_samples") or []),
                feature_tags=list(cand.get("feature_tags") or []),
                detail=str(cand.get("detail") or ""),
                signature_key=make_signature(cand, old_v),
            )
        )

    return regressions, improvements


def cluster_regressions(regressions: list[Regression]) -> list[Cluster]:
    grouped: dict[str, list[Regression]] = defaultdict(list)
    for reg in regressions:
        grouped[reg.signature_key].append(reg)

    clusters: list[Cluster] = []
    # Sort pass_to_bad first, then largest clusters first, then deterministic by ID.
    priority = {"pass_to_bad": 0, "bad_to_bad": 1, "pass_shift": 2}
    ordered_groups = sorted(
        grouped.values(),
        key=lambda grp: (priority.get(grp[0].transition_kind, 9), -len(grp), grp[0].id),
    )
    for idx, grp in enumerate(ordered_groups, 1):
        rep = grp[0]
        if rep.split_class:
            mismatch_class = rep.split_class
        elif rep.unstable_modes:
            mismatch_class = f"UNSTABLE({','.join(rep.unstable_modes)})"
        else:
            mismatch_class = rep.new_verdict
        clusters.append(
            Cluster(
                cluster_id=idx,
                signature_key=rep.signature_key,
                kind=rep.kind,
                transition=f"{rep.old_verdict} -> {rep.new_verdict}",
                mismatch_class=mismatch_class,
                representative=rep,
                members=[r.id for r in grp],
            )
        )
    return clusters


def resolve_corpus_gate(explicit: str | None) -> Path | None:
    if explicit:
        p = Path(explicit)
        if not p.is_file():
            raise FileNotFoundError(f"corpus-gate binary not found: {p}")
        return p
    for cand in DEFAULT_CORPUS_GATE_CANDIDATES:
        p = Path(cand)
        if p.is_file() and os.access(p, os.X_OK):
            return p
    found = shutil.which("vesuvite-corpus-gate") or shutil.which("corpus-gate")
    return Path(found) if found else None


def hashes_for_regression(reg: Regression) -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    if reg.first_hash:
        out.append(("stage0", reg.first_hash))
    if reg.pixel_hash:
        out.append(("pixel", reg.pixel_hash))
    return out


def inspect_profiles_for(reg: Regression) -> list[tuple[str, list[str]]]:
    sc = (reg.split_class or "").upper()
    if sc == "WAVE_LOWERING":
        return [
            ("radv_w32", ["--profile", "3f", "--width", "32", "--float-contract", "exact"]),
            ("radv_w64", ["--profile", "3f", "--width", "64", "--float-contract", "exact"]),
        ]
    if reg.unstable_modes:
        modes = [m.lower() for m in reg.unstable_modes]
        profiles: list[tuple[str, list[str]]] = []
        if any("rtx" in m for m in modes):
            profiles.append(
                ("rtx32_optdiff", ["--profile", "0f", "--width", "32", "--float-contract", "nv-observation", "--opt-diff"])
            )
        if any("radv32" in m for m in modes):
            profiles.append(
                ("radv32_optdiff", ["--profile", "3f", "--width", "32", "--float-contract", "exact", "--opt-diff"])
            )
        if any("radv64" in m for m in modes):
            profiles.append(
                ("radv64_optdiff", ["--profile", "3f", "--width", "64", "--float-contract", "exact", "--opt-diff"])
            )
        return profiles or [
            ("rtx32_optdiff", ["--profile", "0f", "--width", "32", "--float-contract", "nv-observation", "--opt-diff"])
        ]
    return [
        ("rtx32_nvobs", ["--profile", "0f", "--width", "32", "--float-contract", "nv-observation", "--opt-diff"]),
        ("radv32_exact", ["--profile", "3f", "--width", "32", "--float-contract", "exact"]),
    ]


def _extract_summary_lines(text: str) -> list[str]:
    keep = re.compile(
        r"(status|wave|route|words|insns|ratio|select|barrier|phi|helper|float64|opt_diff|delta|refusal|error)",
        re.IGNORECASE,
    )
    lines = [ln.rstrip() for ln in text.splitlines() if ln.strip() and keep.search(ln)]
    return lines[:20]


def run_inspect(
    binary: Path,
    shader_hash: str,
    extra_args: list[str],
    *,
    corpus: str | None = None,
    timeout_s: int = 60,
) -> dict[str, Any]:
    cmd = [str(binary), "inspect"]
    if corpus:
        cmd.extend(["--corpus", corpus])
    cmd.append(shader_hash)
    cmd.extend(extra_args)
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s, check=False)
        out = (proc.stdout or "") + ("\n" + proc.stderr if proc.stderr else "")
        return {
            "cmd": cmd,
            "returncode": proc.returncode,
            "summary": _extract_summary_lines(out),
            "raw_head": out[:1200],
        }
    except subprocess.TimeoutExpired:
        return {"cmd": cmd, "returncode": 124, "summary": ["TIMEOUT"], "raw_head": ""}


def run_cluster_inspections(
    clusters: list[Cluster],
    cand_bin: Path,
    *,
    base_bin: Path | None = None,
    corpus: str | None = None,
) -> None:
    for cluster in clusters:
        rep = cluster.representative
        for role, shader_hash in hashes_for_regression(rep):
            for label, args in inspect_profiles_for(rep):
                cand_res = run_inspect(cand_bin, shader_hash, args, corpus=corpus)
                entry: dict[str, Any] = {
                    "role": role,
                    "hash": shader_hash,
                    "profile_label": label,
                    "cand": cand_res,
                }
                if base_bin is not None:
                    base_res = run_inspect(base_bin, shader_hash, args, corpus=corpus)
                    diff_lines = list(
                        difflib.unified_diff(
                            base_res["summary"],
                            cand_res["summary"],
                            fromfile="base",
                            tofile="cand",
                            lineterm="",
                        )
                    )
                    entry["base"] = base_res
                    entry["summary_diff"] = diff_lines[:30]
                cluster.inspect_results.append(entry)


def render_markdown(
    base_path: Path,
    cand_path: Path,
    clusters: list[Cluster],
    improvements: list[dict[str, str]],
) -> str:
    total_regs = sum(len(c.members) for c in clusters)
    pass_to_bad = sum(len(c.members) for c in clusters if c.representative.transition_kind == "pass_to_bad")
    lines = [
        "# Replay Regression Triage Report",
        "",
        f"- **Baseline:** `{base_path}`",
        f"- **Candidate:** `{cand_path}`",
        f"- **Regressions:** **{total_regs}** total (**{pass_to_bad}** `PASS -> BAD`) across **{len(clusters)}** unique failure cluster(s)",
        f"- **Improvements (`BAD -> PASS`):** **{len(improvements)}**",
        "",
        "## Clusters",
        "",
        "| # | Count | Kind | Transition | Class | Representative | Details |",
        "|---:|---:|---|---|---|---|---|",
    ]
    for c in clusters:
        r = c.representative
        bits: list[str] = []
        if r.max_ulp is not None:
            bits.append(f"ulp={r.max_ulp}")
        if r.max_abs_diff is not None:
            bits.append(f"abs={r.max_abs_diff:.3g}")
        if r.has_nan_or_inf_diff:
            bits.append("nan_inf")
        if r.has_zero_vs_nonzero:
            bits.append("z_vs_nz")
        if r.has_sign_flip:
            bits.append("sign_flip")
        if r.first_diff_region:
            bits.append(f"region={r.first_diff_region}")
        detail_str = ", ".join(bits) if bits else "-"
        lines.append(
            f"| {c.cluster_id} | {len(c.members)} | `{c.kind}` | `{c.transition}` | "
            f"`{c.mismatch_class}` | `{r.id}` | {detail_str} |"
        )

    for c in clusters:
        lines.extend(
            [
                "",
                f"### Cluster {c.cluster_id}: `{c.mismatch_class}` (`{c.transition}`, {len(c.members)} shader(s))",
                f"- **Members:** {', '.join(f'`{m}`' for m in c.members)}",
                f"- **Hashes:** {', '.join(f'{role}=`{h}`' for role, h in hashes_for_regression(c.representative))}",
            ]
        )
        if c.representative.feature_tags:
            lines.append(f"- **Feature tags:** {', '.join(f'`{t}`' for t in c.representative.feature_tags)}")
        if c.representative.concrete_samples:
            lines.append(f"- **First sample:** `{json.dumps(c.representative.concrete_samples[0], sort_keys=True)}`")
        if c.inspect_results:
            for res in c.inspect_results:
                lines.append(f"- **Inspect `{res['role']}:{res['hash']}` ({res['profile_label']}, rc={res['cand']['returncode']}):**")
                for sl in res["cand"]["summary"][:8]:
                    lines.append(f"  - `{sl}`")
                if res.get("summary_diff"):
                    lines.append("  - **Base vs Cand diff:**")
                    for dl in res["summary_diff"][:12]:
                        lines.append(f"    `{dl}`")
    return "\n".join(lines) + "\n"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", required=True, type=Path, help="Baseline replay JSONL")
    p.add_argument("--cand", required=True, type=Path, help="Candidate replay JSONL")
    p.add_argument("--include-tolerated-shifts", action="store_true", help="Include EXACT -> VENDOR_FP_TOLERATED shifts")
    p.add_argument("--only", help="Comma-separated shader IDs to filter")
    p.add_argument("--inspect", action="store_true", help="Run corpus-gate inspect on each cluster representative")
    p.add_argument("--corpus-gate", help="Path to candidate corpus-gate binary (used with --inspect)")
    p.add_argument("--base-corpus-gate", help="Optional baseline corpus-gate binary for cross-commit diff")
    p.add_argument("--corpus", help="Optional created-shaders.bin path forwarded to corpus-gate inspect")
    p.add_argument("--out-md", type=Path, help="Write Markdown report to this path")
    p.add_argument("--out-json", type=Path, help="Write structured JSON report to this path")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    base_rows = load_jsonl(args.base)
    cand_rows = load_jsonl(args.cand)
    only_ids = {tok.strip() for tok in args.only.split(",") if tok.strip()} if args.only else None

    regressions, improvements = diff_replays(
        base_rows,
        cand_rows,
        include_tolerated_shifts=args.include_tolerated_shifts,
        only_ids=only_ids,
    )
    clusters = cluster_regressions(regressions)

    if args.inspect and clusters:
        cand_bin = resolve_corpus_gate(args.corpus_gate)
        if cand_bin is None:
            print("triage_replay_regressions: --inspect requested but no corpus-gate binary found", file=sys.stderr)
            return 2
        base_bin = resolve_corpus_gate(args.base_corpus_gate) if args.base_corpus_gate else None
        run_cluster_inspections(clusters, cand_bin, base_bin=base_bin, corpus=args.corpus)

    md = render_markdown(args.base, args.cand, clusters, improvements)
    if args.out_md:
        args.out_md.parent.mkdir(parents=True, exist_ok=True)
        args.out_md.write_text(md, encoding="utf-8")
    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "base": str(args.base),
            "cand": str(args.cand),
            "regression_count": sum(len(c.members) for c in clusters),
            "improvement_count": len(improvements),
            "clusters": [asdict(c) for c in clusters],
            "improvements": improvements,
        }
        args.out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    print(md, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
