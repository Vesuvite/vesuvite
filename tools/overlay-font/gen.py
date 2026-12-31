#!/usr/bin/env python3
"""Generate vendored quadratic glyph outlines for the Vesuvite overlay text engine."""

import argparse
import glob
import json
import os
import sys
from pathlib import Path

from fontTools.cu2qu import curve_to_quadratic
from fontTools.pens.cu2quPen import Cu2QuPen
from fontTools.pens.recordingPen import DecomposingRecordingPen
from fontTools.ttLib import TTCollection, TTFont

UNITS_PER_EM = 256
MAX_OUTPUT_BYTES = 1_572_864
CU2QU_ERR_EM = 0.004
WRAP_COLS = 100

DEFAULT_SANS_REGULAR = "/usr/share/fonts/noto/NotoSans-Regular.ttf"
DEFAULT_SANS_SEMIBOLD = "/usr/share/fonts/noto/NotoSans-Bold.ttf"
DEFAULT_MONO_SEMIBOLD = "/usr/share/fonts/TTF/JetBrainsMonoNLNerdFontMono-SemiBold.ttf"
DEFAULT_CJK_TTC = "/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc"
CJK_SC_INDEX = 2
CJK_TC_INDEX = 3

EXTRA_SYMBOLS = "·×‹›▸▾✓…—±°●’“”–"


def walk_strings(obj):
    if isinstance(obj, str):
        yield obj
    elif isinstance(obj, dict):
        for v in obj.values():
            yield from walk_strings(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from walk_strings(v)


def collect_locale_chars(locales_dir: Path):
    all_chars = set()
    zh_cn_chars = set()
    zh_tw_chars = set()
    paths = sorted(glob.glob(str(locales_dir / "*.json")))
    if not paths:
        raise RuntimeError(f"No locale JSON files found under {locales_dir}")
    for path in paths:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        for text in walk_strings(data):
            all_chars.update(text)
            name = os.path.basename(path)
            if name == "zh-CN.json":
                zh_cn_chars.update(text)
            elif name == "zh-TW.json":
                zh_tw_chars.update(text)
    return all_chars, zh_cn_chars, zh_tw_chars


def map_code(val: int) -> int:
    if not (0 <= val < 90):
        raise ValueError(f"code out of range: {val}")
    if val < 12:
        return 35 + val
    if val < 56:
        return 36 + val
    return 37 + val


def unmap_code(byte_val: int) -> int:
    if byte_val >= 93:
        return byte_val - 37
    if byte_val >= 48:
        return byte_val - 36
    return byte_val - 35


def encode_delta(delta: int, out: bytearray) -> None:
    if -32 <= delta <= 31:
        out.append(map_code(delta + 32))
    else:
        shifted = delta + 1152
        if not (0 <= shifted < 26 * 90):
            raise ValueError(f"delta {delta} exceeds 2-byte printable range")
        out.append(map_code(64 + shifted // 90))
        out.append(map_code(shifted % 90))


def verify_blob(blob: bytes) -> None:
    i = 0
    n = len(blob)

    def read_delta():
        nonlocal i
        if i >= n:
            raise ValueError("truncated delta")
        b0 = blob[i]
        i += 1
        if b0 in (34, 47, 92) or b0 < 35 or b0 > 126:
            raise ValueError(f"unsafe byte {b0} in literal stream")
        c0 = unmap_code(b0)
        if c0 < 64:
            return c0 - 32
        if i >= n:
            raise ValueError("truncated 2-byte delta")
        b1 = blob[i]
        i += 1
        if b1 in (34, 47, 92) or b1 < 35 or b1 > 126:
            raise ValueError(f"unsafe byte {b1} in literal stream")
        return (c0 - 64) * 90 + unmap_code(b1) - 1152

    while i < n:
        op = blob[i]
        i += 1
        if op in (ord("M"), ord("L")):
            read_delta()
            read_delta()
        elif op in (ord("H"), ord("V")):
            read_delta()
        elif op == ord("Q"):
            read_delta()
            read_delta()
            read_delta()
            read_delta()
        else:
            raise ValueError(f"unknown opcode {op}")


def encode_glyph(font: TTFont, cp: int) -> tuple[int, bytes]:
    cmap = font.getBestCmap()
    gname = cmap[cp]
    upem = font["head"].unitsPerEm
    adv = round(font["hmtx"][gname][0] * UNITS_PER_EM / upem)
    gs = font.getGlyphSet()
    rec = DecomposingRecordingPen(gs)
    is_cff = ("CFF " in font) or ("CFF2" in font)
    if is_cff:
        # Touch curve_to_quadratic directly so cu2qu availability is guaranteed.
        _ = curve_to_quadratic
        pen = Cu2QuPen(rec, max_err=CU2QU_ERR_EM * upem, reverse_direction=False)
        gs[gname].draw(pen)
    else:
        gs[gname].draw(rec)

    def qpt(pt):
        return (round(pt[0] * UNITS_PER_EM / upem), round(pt[1] * UNITS_PER_EM / upem))

    out = bytearray()
    cx, cy = 0, 0
    for op, args in rec.value:
        if op == "moveTo":
            nx, ny = qpt(args[0])
            out.append(ord("M"))
            encode_delta(nx - cx, out)
            encode_delta(ny - cy, out)
            cx, cy = nx, ny
        elif op == "lineTo":
            nx, ny = qpt(args[0])
            dx, dy = nx - cx, ny - cy
            if dx == 0 and dy == 0:
                continue
            if dy == 0:
                out.append(ord("H"))
                encode_delta(dx, out)
            elif dx == 0:
                out.append(ord("V"))
                encode_delta(dy, out)
            else:
                out.append(ord("L"))
                encode_delta(dx, out)
                encode_delta(dy, out)
            cx, cy = nx, ny
        elif op == "qCurveTo":
            pts = list(args)
            if not pts:
                continue
            if pts[-1] is None:
                pts = pts[:-1]
                if not pts:
                    continue
                start = ((pts[-1][0] + pts[0][0]) * 0.5, (pts[-1][1] + pts[0][1]) * 0.5)
                nx, ny = qpt(start)
                out.append(ord("M"))
                encode_delta(nx - cx, out)
                encode_delta(ny - cy, out)
                cx, cy = nx, ny
                for idx in range(len(pts)):
                    ctrl = pts[idx]
                    nxt = pts[(idx + 1) % len(pts)]
                    end = ((ctrl[0] + nxt[0]) * 0.5, (ctrl[1] + nxt[1]) * 0.5)
                    cpx, cpy = qpt(ctrl)
                    ex, ey = qpt(end)
                    if cpx == cx and cpy == cy and ex == cx and ey == cy:
                        continue
                    out.append(ord("Q"))
                    encode_delta(cpx - cx, out)
                    encode_delta(cpy - cy, out)
                    encode_delta(ex - cpx, out)
                    encode_delta(ey - cpy, out)
                    cx, cy = ex, ey
            elif len(pts) == 1:
                nx, ny = qpt(pts[0])
                dx, dy = nx - cx, ny - cy
                if dx != 0 or dy != 0:
                    out.append(ord("L"))
                    encode_delta(dx, out)
                    encode_delta(dy, out)
                    cx, cy = nx, ny
            else:
                for idx in range(len(pts) - 1):
                    ctrl = pts[idx]
                    if idx == len(pts) - 2:
                        end = pts[-1]
                    else:
                        end = ((ctrl[0] + pts[idx + 1][0]) * 0.5, (ctrl[1] + pts[idx + 1][1]) * 0.5)
                    cpx, cpy = qpt(ctrl)
                    ex, ey = qpt(end)
                    if cpx == cx and cpy == cy and ex == cx and ey == cy:
                        continue
                    out.append(ord("Q"))
                    encode_delta(cpx - cx, out)
                    encode_delta(cpy - cy, out)
                    encode_delta(ex - cpx, out)
                    encode_delta(ey - cpy, out)
                    cx, cy = ex, ey
        elif op in ("closePath", "endPath"):
            pass
        else:
            raise ValueError(f"unexpected pen op {op!r} for U+{cp:04X}")

    blob = bytes(out)
    verify_blob(blob)
    return adv, blob


def face_metrics(font: TTFont) -> tuple[int, int, int]:
    upem = font["head"].unitsPerEm
    hhea = font["hhea"]
    ascent = round(hhea.ascent * UNITS_PER_EM / upem)
    descent = round(hhea.descent * UNITS_PER_EM / upem)
    line_gap = round(hhea.lineGap * UNITS_PER_EM / upem)
    return ascent, descent, line_gap


def build_face_table(
    font: TTFont,
    codepoints: list[int],
    pool: bytearray,
    dedup: dict[bytes, tuple[int, int]],
    fallback_font: TTFont | None = None,
) -> list[tuple[int, int, int, int]]:
    cmap = font.getBestCmap()
    fb_cmap = fallback_font.getBestCmap() if fallback_font is not None else {}
    records = []
    for cp in sorted(set(codepoints)):
        src_font = font if cp in cmap else (fallback_font if cp in fb_cmap else None)
        if src_font is None:
            continue
        adv, blob = encode_glyph(src_font, cp)
        loc = dedup.get(blob)
        if loc is None:
            loc = (len(pool), len(blob))
            dedup[blob] = loc
            pool.extend(blob)
        records.append((cp, adv, loc[0], loc[1]))
    return records


def format_glyph_table(const_name: str, recs: list[tuple[int, int, int, int]]) -> list[str]:
    lines = [f"pub const {const_name}: &[GlyphRec] = &["]
    for cp, adv, start, length in recs:
        lines.append(
            f"    GlyphRec {{ cp: 0x{cp:04X}, adv: {adv}, start: {start}, len: {length} }},"
        )
    lines.append("];")
    return lines


def format_points_literal(pool: bytes) -> list[str]:
    text = pool.decode("ascii")
    if '"' in text or "\\" in text or "/" in text:
        raise RuntimeError("POINTS stream contains quote, backslash, or slash")
    lines = ['pub const POINTS: &[u8] = b"\\']
    for offset in range(0, len(text), WRAP_COLS):
        chunk = text[offset : offset + WRAP_COLS]
        if offset + WRAP_COLS < len(text):
            lines.append(f"{chunk}\\")
        else:
            lines.append(f'{chunk}";')
    if not text:
        lines = ['pub const POINTS: &[u8] = b"";']
    return lines


def generate(args) -> int:
    repo_root = Path(__file__).resolve().parents[2]
    locales_dir = Path(args.locales_dir) if args.locales_dir else repo_root / "locales"
    out_path = (
        Path(args.out)
        if args.out
        else repo_root / "crates/vesuvite-gpu/src/overlay/ui/text/font_data.rs"
    )

    locale_chars, zh_cn_chars, zh_tw_chars = collect_locale_chars(locales_dir)
    ascii_cps = set(range(0x20, 0x7F))
    latin1_cps = set(range(0xA0, 0x100))
    latin_ext_a_cps = set(range(0x100, 0x180))
    symbol_cps = {ord(c) for c in EXTRA_SYMBOLS}
    locale_cps = {ord(c) for c in locale_chars if not c.isspace()}

    sans_reg = TTFont(args.sans_regular)
    sans_semi = TTFont(args.sans_semibold)
    mono_semi = TTFont(args.mono_semibold)
    ttc = TTCollection(args.cjk_ttc)
    cjk_sc = ttc.fonts[CJK_SC_INDEX]
    cjk_tc = ttc.fonts[CJK_TC_INDEX]

    sans_cmap = sans_reg.getBestCmap()
    sans_cps = sorted(
        (cp for cp in (ascii_cps | latin1_cps | latin_ext_a_cps | locale_cps) if cp in sans_cmap)
    )
    sans_cps = sorted(set(sans_cps) | symbol_cps)
    mono_cps = sorted(ascii_cps | symbol_cps)
    cjk_sc_cps = sorted(
        ord(c) for c in zh_cn_chars if not c.isspace() and ord(c) not in sans_cmap
    )
    cjk_tc_cps = sorted(
        ord(c) for c in zh_tw_chars if not c.isspace() and ord(c) not in sans_cmap
    )

    pool = bytearray()
    dedup: dict[bytes, tuple[int, int]] = {}
    t_sans_reg = build_face_table(sans_reg, sans_cps, pool, dedup, fallback_font=mono_semi)
    t_sans_semi = build_face_table(sans_semi, sans_cps, pool, dedup, fallback_font=mono_semi)
    t_mono_semi = build_face_table(mono_semi, mono_cps, pool, dedup)
    t_cjk_sc = build_face_table(cjk_sc, cjk_sc_cps, pool, dedup)
    t_cjk_tc = build_face_table(cjk_tc, cjk_tc_cps, pool, dedup)

    all_covered = (
        {r[0] for r in t_sans_reg}
        | {r[0] for r in t_mono_semi}
        | {r[0] for r in t_cjk_sc}
        | {r[0] for r in t_cjk_tc}
    )
    missing = sorted(locale_cps - all_covered)
    if missing:
        raise RuntimeError(f"Unresolved locale codepoints: {[hex(cp) for cp in missing]}")

    m_sans_reg = face_metrics(sans_reg)
    m_sans_semi = face_metrics(sans_semi)
    m_mono_semi = face_metrics(mono_semi)
    m_cjk_sc = face_metrics(cjk_sc)
    m_cjk_tc = face_metrics(cjk_tc)

    lines: list[str] = [
        "//! Generated by tools/overlay-font/gen.py from vendored OFL outlines; do not hand-edit.",
        "",
        f"pub const UNITS_PER_EM: i16 = {UNITS_PER_EM};",
        "",
        "#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]",
        "#[repr(u8)]",
        "pub enum FontFace {",
        "    SansRegular = 0,",
        "    SansSemiBold = 1,",
        "    MonoSemiBold = 2,",
        "    CjkSc = 3,",
        "    CjkTc = 4,",
        "}",
        "",
        "#[derive(Debug, Clone, Copy, PartialEq, Eq)]",
        "pub struct FaceMetrics {",
        "    pub ascent: i16,",
        "    pub descent: i16,",
        "    pub line_gap: i16,",
        "}",
        "",
        "#[derive(Debug, Clone, Copy, PartialEq, Eq)]",
        "pub struct GlyphRec {",
        "    pub cp: u32,",
        "    pub adv: i16,",
        "    pub start: u32,",
        "    pub len: u32,",
        "}",
        "",
        "impl FontFace {",
        "    pub const fn metrics(self) -> FaceMetrics {",
        "        match self {",
        f"            Self::SansRegular => FaceMetrics {{ ascent: {m_sans_reg[0]}, descent: {m_sans_reg[1]}, line_gap: {m_sans_reg[2]} }},",
        f"            Self::SansSemiBold => FaceMetrics {{ ascent: {m_sans_semi[0]}, descent: {m_sans_semi[1]}, line_gap: {m_sans_semi[2]} }},",
        f"            Self::MonoSemiBold => FaceMetrics {{ ascent: {m_mono_semi[0]}, descent: {m_mono_semi[1]}, line_gap: {m_mono_semi[2]} }},",
        f"            Self::CjkSc => FaceMetrics {{ ascent: {m_cjk_sc[0]}, descent: {m_cjk_sc[1]}, line_gap: {m_cjk_sc[2]} }},",
        f"            Self::CjkTc => FaceMetrics {{ ascent: {m_cjk_tc[0]}, descent: {m_cjk_tc[1]}, line_gap: {m_cjk_tc[2]} }},",
        "        }",
        "    }",
        "",
        "    pub const fn glyphs(self) -> &'static [GlyphRec] {",
        "        match self {",
        "            Self::SansRegular => SANS_REGULAR,",
        "            Self::SansSemiBold => SANS_SEMIBOLD,",
        "            Self::MonoSemiBold => MONO_SEMIBOLD,",
        "            Self::CjkSc => CJK_SC,",
        "            Self::CjkTc => CJK_TC,",
        "        }",
        "    }",
        "",
        "    pub fn lookup(self, ch: char) -> Option<(u16, &'static GlyphRec)> {",
        "        let table = self.glyphs();",
        "        let idx = table.binary_search_by_key(&(ch as u32), |g| g.cp).ok()?;",
        "        Some((idx as u16, &table[idx]))",
        "    }",
        "}",
        "",
    ]

    lines.extend(format_glyph_table("SANS_REGULAR", t_sans_reg))
    lines.append("")
    lines.extend(format_glyph_table("SANS_SEMIBOLD", t_sans_semi))
    lines.append("")
    lines.extend(format_glyph_table("MONO_SEMIBOLD", t_mono_semi))
    lines.append("")
    lines.extend(format_glyph_table("CJK_SC", t_cjk_sc))
    lines.append("")
    lines.extend(format_glyph_table("CJK_TC", t_cjk_tc))
    lines.append("")
    lines.extend(format_points_literal(bytes(pool)))
    lines.append("")

    content = "\n".join(lines).encode("utf-8")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "wb") as f:
        f.write(content)

    size = len(content)
    print(
        f"Generated {out_path}: {size} bytes ({size / 1024:.1f} KiB) | "
        f"glyphs: SansReg={len(t_sans_reg)}, SansSemi={len(t_sans_semi)}, "
        f"Mono={len(t_mono_semi)}, CjkSc={len(t_cjk_sc)}, CjkTc={len(t_cjk_tc)} | "
        f"POINTS={len(pool)} bytes"
    )
    if size > MAX_OUTPUT_BYTES:
        print(
            f"ERROR: generated size {size} exceeds budget {MAX_OUTPUT_BYTES} bytes",
            file=sys.stderr,
        )
        return 1
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate overlay font_data.rs from OFL fonts")
    parser.add_argument("--sans-regular", default=DEFAULT_SANS_REGULAR)
    parser.add_argument("--sans-semibold", default=DEFAULT_SANS_SEMIBOLD)
    parser.add_argument("--mono-semibold", default=DEFAULT_MONO_SEMIBOLD)
    parser.add_argument("--cjk-ttc", default=DEFAULT_CJK_TTC)
    parser.add_argument("--locales-dir", default=None)
    parser.add_argument("--out", default=None)
    return generate(parser.parse_args())


if __name__ == "__main__":
    sys.exit(main())
