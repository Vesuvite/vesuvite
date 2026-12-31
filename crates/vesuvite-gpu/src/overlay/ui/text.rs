//! Cross-platform OFL quadratic outline text engine with bounded 2 MiB glyph cache arena.

mod font_data;
mod outline;

use std::collections::HashMap;
use std::ops::Range;
use std::sync::{Mutex, OnceLock};

use self::font_data::{FontFace, GlyphRec, POINTS, UNITS_PER_EM};
use self::outline::Rasterizer;
use super::surface::Surface;
use super::tokens::{Face, Rgba, TypeStyle};

const ARENA_CAP: usize = 2 * 1024 * 1024;
const MAX_CACHE_ENTRIES: usize = 8192;

pub struct Text;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct CacheKey {
    face: FontFace,
    glyph_idx: u16,
    px_x4: u16,
    sub_x4: u8,
}

#[derive(Debug, Clone, Copy)]
struct CachedGlyph {
    left: i16,
    top: i16,
    width: u16,
    height: u16,
    offset: u32,
}

struct GlyphCache {
    arena: Vec<u8>,
    entries: HashMap<CacheKey, CachedGlyph>,
    rasterizer: Rasterizer,
}

impl GlyphCache {
    fn new() -> Self {
        Self {
            arena: Vec::with_capacity(ARENA_CAP),
            entries: HashMap::with_capacity(MAX_CACHE_ENTRIES),
            rasterizer: Rasterizer::new(),
        }
    }

    fn get_or_rasterize(&mut self, key: CacheKey, rec: &GlyphRec) -> Option<(CachedGlyph, &[u8])> {
        if rec.len == 0 {
            return None;
        }
        if let Some(&entry) = self.entries.get(&key) {
            let start = entry.offset as usize;
            let len = usize::from(entry.width) * usize::from(entry.height);
            return Some((entry, &self.arena[start..start + len]));
        }

        let start = rec.start as usize;
        let end = start + rec.len as usize;
        let blob = &POINTS[start..end];
        let eff_px = f32::from(key.px_x4) * 0.25;
        let sub_x = f32::from(key.sub_x4) * 0.25;
        let bounds = self.rasterizer.measure_bounds(blob, eff_px, sub_x)?;
        let needed = usize::from(bounds.width) * usize::from(bounds.height);
        if needed == 0 || needed > ARENA_CAP {
            return None;
        }
        if self.arena.len() + needed > ARENA_CAP || self.entries.len() >= MAX_CACHE_ENTRIES {
            self.arena.clear();
            self.entries.clear();
        }
        let offset = self.arena.len() as u32;
        self.rasterizer.rasterize_into(blob, eff_px, sub_x, bounds, &mut self.arena);
        let entry = CachedGlyph {
            left: bounds.left,
            top: bounds.top,
            width: bounds.width,
            height: bounds.height,
            offset,
        };
        self.entries.insert(key, entry);
        let s = offset as usize;
        Some((entry, &self.arena[s..s + needed]))
    }
}

fn cache() -> &'static Mutex<GlyphCache> {
    static CACHE: OnceLock<Mutex<GlyphCache>> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(GlyphCache::new()))
}

fn is_cjk(ch: char) -> bool {
    matches!(
        ch as u32,
        0x2E80..=0x2FFF
            | 0x3000..=0x303F
            | 0x3040..=0x30FF
            | 0x3100..=0x31FF
            | 0x3200..=0x4DBF
            | 0x4E00..=0x9FFF
            | 0xF900..=0xFAFF
            | 0xFE30..=0xFE4F
            | 0xFF00..=0xFFEF
            | 0x20000..=0x2FA1F
    )
}

fn primary_face(style: &TypeStyle) -> FontFace {
    match style.face {
        Face::Mono => FontFace::MonoSemiBold,
        Face::Sans | Face::Display => {
            if (style.weight as u16) >= 600 {
                FontFace::SansSemiBold
            } else {
                FontFace::SansRegular
            }
        }
    }
}

fn resolve_glyph_for_lang(style: &TypeStyle, ch: char, lang: &str) -> Option<(FontFace, u16, &'static GlyphRec)> {
    let sans = if (style.weight as u16) >= 600 {
        FontFace::SansSemiBold
    } else {
        FontFace::SansRegular
    };
    let (cjk_primary, cjk_secondary) = if lang == "zh-TW" {
        (FontFace::CjkTc, FontFace::CjkSc)
    } else {
        (FontFace::CjkSc, FontFace::CjkTc)
    };
    let order: [FontFace; 4] = if is_cjk(ch) {
        [cjk_primary, cjk_secondary, sans, FontFace::MonoSemiBold]
    } else if style.face == Face::Mono {
        [FontFace::MonoSemiBold, sans, cjk_primary, cjk_secondary]
    } else {
        [sans, cjk_primary, cjk_secondary, FontFace::MonoSemiBold]
    };
    for face in order {
        if let Some((idx, rec)) = face.lookup(ch) {
            return Some((face, idx, rec));
        }
    }
    None
}

fn resolve_glyph(style: &TypeStyle, ch: char) -> Option<(FontFace, u16, &'static GlyphRec)> {
    resolve_glyph_for_lang(style, ch, vesuvite_core::i18n::language())
}

fn glyph_advance(style: &TypeStyle, px_scale: f32, ch: char) -> f32 {
    let px = (style.px * px_scale).max(1.0);
    if matches!(ch, '\n' | '\r') {
        return 0.0;
    }
    if ch == '\t' {
        let sp = resolve_glyph(style, ' ')
            .map(|(_, _, r)| f32::from(r.adv) * px / f32::from(UNITS_PER_EM))
            .unwrap_or(px * 0.3);
        return sp * 4.0;
    }
    if ch == '\u{3000}' {
        return px;
    }
    if let Some((_, _, rec)) = resolve_glyph(style, ch) {
        f32::from(rec.adv) * px / f32::from(UNITS_PER_EM)
    } else {
        (px * 0.62).max(2.0)
    }
}

pub fn ascent(style: &TypeStyle, px_scale: f32) -> f32 {
    let px = (style.px * px_scale).max(1.0);
    let metrics = primary_face(style).metrics();
    px * (f32::from(metrics.ascent) / f32::from(UNITS_PER_EM))
}

pub fn measure(style: &TypeStyle, px_scale: f32, s: &str) -> f32 {
    let tracking = style.tracking * px_scale;
    let mut width = 0.0f32;
    let mut count = 0usize;
    for ch in s.chars() {
        width += glyph_advance(style, px_scale, ch);
        if count > 0 {
            width += tracking;
        }
        count += 1;
    }
    width.max(0.0)
}

fn draw_tofu(surf: &mut Surface, x: f32, baseline: f32, px: f32, adv: f32, c: Rgba) {
    let pad = (px * 0.1).max(1.0);
    let x0 = (x + pad).round() as i32;
    let x1 = (x + adv - pad).round().max((x0 + 2) as f32) as i32;
    let y0 = (baseline - px * 0.78).round() as i32;
    let y1 = baseline.round().max((y0 + 3) as f32) as i32;
    let stroke = (px * 0.09).round().clamp(1.0, 2.0) as i32;
    let premul = c.premul();
    for y in y0..y1 {
        for gx in x0..x1 {
            let on_border = gx < x0 + stroke || gx >= x1 - stroke || y < y0 + stroke || y >= y1 - stroke;
            if on_border {
                surf.blend_pixel(gx, y, premul);
            }
        }
    }
}

/// Draws text starting at (x, baseline) and returns the horizontal advance width.
pub fn draw(surf: &mut Surface, x: f32, baseline: f32, style: &TypeStyle, px_scale: f32, c: Rgba, s: &str) -> f32 {
    if s.is_empty() || c.0[3] == 0 {
        return 0.0;
    }
    let px = (style.px * px_scale).max(1.0);
    let px_x4 = (px * 4.0).round().clamp(4.0, 4096.0) as u16;
    let tracking = style.tracking * px_scale;
    let base_y = baseline.round() as i32;
    let mut pen = x;
    let mut count = 0usize;

    let mut guard = cache().lock().unwrap_or_else(|e| e.into_inner());
    for ch in s.chars() {
        if count > 0 {
            pen += tracking;
        }
        let adv = glyph_advance(style, px_scale, ch);
        if !ch.is_whitespace() && !ch.is_control() {
            if let Some((face, glyph_idx, rec)) = resolve_glyph(style, ch) {
                if rec.len > 0 {
                    let qx = (pen * 4.0).round() as i32;
                    let gx_base = qx.div_euclid(4);
                    let sub_x4 = qx.rem_euclid(4) as u8;
                    let key = CacheKey { face, glyph_idx, px_x4, sub_x4 };
                    if let Some((entry, alpha_buf)) = guard.get_or_rasterize(key, rec) {
                        let w = usize::from(entry.width);
                        let h = usize::from(entry.height);
                        let dx0 = gx_base + i32::from(entry.left);
                        let dy0 = base_y + i32::from(entry.top);
                        for row in 0..h {
                            let sy = dy0 + row as i32;
                            if sy < 0 || sy >= surf.h as i32 {
                                continue;
                            }
                            let row_off = row * w;
                            for col in 0..w {
                                let cov = alpha_buf[row_off + col];
                                if cov == 0 {
                                    continue;
                                }
                                let sx = dx0 + col as i32;
                                if sx < 0 || sx >= surf.w as i32 {
                                    continue;
                                }
                                let eff_a = ((u16::from(c.0[3]) * u16::from(cov) + 127) / 255) as u8;
                                if eff_a != 0 {
                                    surf.blend_pixel(sx, sy, c.alpha(eff_a).premul());
                                }
                            }
                        }
                    }
                }
            } else {
                draw_tofu(surf, pen, baseline, px, adv, c);
            }
        }
        pen += adv;
        count += 1;
    }
    (pen - x).max(0.0)
}

/// Truncates s with an ellipsis into out if wider than max_w; returns s directly when it fits.
pub fn ellipsize<'a>(style: &TypeStyle, px_scale: f32, s: &'a str, max_w: f32, out: &'a mut String) -> &'a str {
    if measure(style, px_scale, s) <= max_w {
        return s;
    }
    out.clear();
    let dots = "…";
    let dots_w = measure(style, px_scale, dots);
    if dots_w >= max_w {
        out.push_str(dots);
        return out.as_str();
    }
    let tracking = style.tracking * px_scale;
    let budget = max_w - dots_w;
    let mut acc = 0.0f32;
    for ch in s.chars() {
        let step = glyph_advance(style, px_scale, ch) + tracking;
        if acc + step > budget {
            break;
        }
        out.push(ch);
        acc += step;
    }
    while out.ends_with(' ') {
        out.pop();
    }
    out.push_str(dots);
    out.as_str()
}

/// Wraps s into up to max_lines byte ranges that each fit within max_w.
pub fn wrap(style: &TypeStyle, px_scale: f32, s: &str, max_w: f32, max_lines: usize, out: &mut Vec<Range<usize>>) {
    out.clear();
    if s.is_empty() || max_lines == 0 {
        return;
    }
    let tracking = style.tracking * px_scale;
    let mut line_start = 0usize;
    let mut last_break = None;
    let mut width = 0.0f32;
    let mut line_chars = 0usize;

    for (idx, ch) in s.char_indices() {
        if ch == '\n' {
            out.push(line_start..idx);
            if out.len() >= max_lines {
                return;
            }
            line_start = idx + 1;
            last_break = None;
            width = 0.0;
            line_chars = 0;
            continue;
        }
        let adv = glyph_advance(style, px_scale, ch);
        let add = if line_chars > 0 { adv + tracking } else { adv };
        if ch.is_whitespace() {
            last_break = Some((idx, idx + ch.len_utf8()));
        } else if is_cjk(ch) && idx > line_start {
            last_break = Some((idx, idx));
        }
        if width + add > max_w && idx > line_start {
            if out.len() + 1 == max_lines {
                out.push(line_start..s.len());
                return;
            }
            if let Some((brk_end, next_start)) = last_break {
                out.push(line_start..brk_end);
                line_start = next_start;
                let tail = &s[line_start..idx + ch.len_utf8()];
                width = measure(style, px_scale, tail);
                line_chars = tail.chars().count();
            } else {
                out.push(line_start..idx);
                line_start = idx;
                width = adv;
                line_chars = 1;
            }
            last_break = None;
        } else {
            width += add;
            line_chars += 1;
        }
    }
    if line_start < s.len() && out.len() < max_lines {
        out.push(line_start..s.len());
    }
}

#[cfg(test)]
mod tests {
    use std::path::Path;

    use super::*;
    use crate::overlay::ui::tokens::{BODY, CALCITE_50, H3, HUD_PILL, LABEL, MONO_CODE, MONO_METRIC};

    fn extract_json_strings(src: &str) -> Vec<String> {
        let mut out = Vec::new();
        let bytes = src.as_bytes();
        let mut i = 0;
        while i < bytes.len() {
            if bytes[i] != b'"' {
                i += 1;
                continue;
            }
            i += 1;
            let mut cur = String::new();
            while i < bytes.len() {
                let b = bytes[i];
                if b == b'"' {
                    i += 1;
                    break;
                }
                if b == b'\\' && i + 1 < bytes.len() {
                    i += 1;
                    match bytes[i] {
                        b'"' => cur.push('"'),
                        b'\\' => cur.push('\\'),
                        b'/' => cur.push('/'),
                        b'n' => cur.push('\n'),
                        b'r' => cur.push('\r'),
                        b't' => cur.push('\t'),
                        b'u' if i + 4 < bytes.len() => {
                            if let Ok(hex) = std::str::from_utf8(&bytes[i + 1..i + 5])
                                && let Ok(code) = u32::from_str_radix(hex, 16)
                                && let Some(ch) = char::from_u32(code)
                            {
                                cur.push(ch);
                            }
                            i += 4;
                        }
                        other => cur.push(char::from(other)),
                    }
                    i += 1;
                } else {
                    let ch = src[i..].chars().next().expect("valid utf8");
                    cur.push(ch);
                    i += ch.len_utf8();
                }
            }
            out.push(cur);
        }
        out
    }

    #[test]
    fn all_locale_chars_resolve_to_real_glyphs() {
        let locales_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../locales");
        let entries = std::fs::read_dir(&locales_dir).expect("locales dir readable");
        let mut file_count = 0usize;
        let mut missing = Vec::new();
        for entry in entries {
            let path = entry.expect("dir entry").path();
            if path.extension().and_then(|s| s.to_str()) != Some("json") {
                continue;
            }
            file_count += 1;
            let lang = path.file_stem().and_then(|s| s.to_str()).unwrap_or("en");
            let raw = std::fs::read_to_string(&path).expect("locale file utf8");
            for text in extract_json_strings(&raw) {
                for ch in text.chars() {
                    if ch.is_whitespace() || ch.is_control() {
                        continue;
                    }
                    if resolve_glyph_for_lang(&BODY, ch, lang).is_none() {
                        missing.push((lang.to_string(), ch, ch as u32));
                    }
                }
            }
        }
        assert!(file_count >= 10, "expected all 10 locale json files, found {file_count}");
        assert!(missing.is_empty(), "missing locale glyphs: {missing:?}");
    }

    #[test]
    fn mono_digits_share_identical_tabular_advance() {
        let w0 = glyph_advance(&MONO_METRIC, 1.0, '0');
        assert!(w0 > 0.0);
        for d in '1'..='9' {
            let wd = glyph_advance(&MONO_METRIC, 1.0, d);
            assert!((wd - w0).abs() < 1e-6, "digit {d} advance {wd} != '0' advance {w0}");
        }
        let p0 = glyph_advance(&HUD_PILL, 1.5, '0');
        for d in '1'..='9' {
            let pd = glyph_advance(&HUD_PILL, 1.5, d);
            assert!((pd - p0).abs() < 1e-6, "pill digit {d} advance {pd} != '0' advance {p0}");
        }
    }

    #[test]
    fn measure_ellipsize_and_wrap_respect_widths_and_unicode() {
        let s = "Quick Settings — 性能监控与画质预设";
        let full = measure(&BODY, 1.0, s);
        assert!(full > 80.0);

        let mut buf = String::new();
        assert_eq!(ellipsize(&BODY, 1.0, s, full + 1.0, &mut buf), s);

        let limit = full * 0.5;
        let cut = ellipsize(&BODY, 1.0, s, limit, &mut buf);
        assert!(cut.ends_with('…'));
        assert!(measure(&BODY, 1.0, cut) <= limit + 0.01);

        let mut lines = Vec::new();
        let latin = "Frame generation reduces latency when combined with Reflex low latency mode.";
        wrap(&BODY, 1.0, latin, 140.0, 3, &mut lines);
        assert_eq!(lines.len(), 3);
        for r in &lines[..lines.len() - 1] {
            assert!(measure(&BODY, 1.0, &latin[r.clone()]) <= 140.01);
        }

        let cjk = "启用超分辨率渲染并显示实时性能监控卡片以检查帧时间波动情况";
        wrap(&BODY, 1.0, cjk, 110.0, 4, &mut lines);
        assert!(lines.len() >= 2);
        for r in &lines[..lines.len() - 1] {
            assert!(measure(&BODY, 1.0, &cjk[r.clone()]) <= 110.01);
        }
    }

    #[test]
    fn draw_produces_antialiased_premultiplied_pixels_and_tofu_box() {
        let mut surf = Surface::new(260, 80);
        let adv = draw(&mut surf, 8.0, 32.0, &H3, 1.0, CALCITE_50, "94 FPS · 性能 ✓");
        assert!(adv > 60.0);

        let mut opaque_or_high = 0usize;
        let mut antialiased = 0usize;
        for px in &surf.px {
            assert!(px[0] <= px[3] && px[1] <= px[3] && px[2] <= px[3], "premul violated: {px:?}");
            if px[3] > 200 {
                opaque_or_high += 1;
            } else if px[3] > 0 {
                antialiased += 1;
            }
        }
        assert!(opaque_or_high > 20, "expected solid glyph interior pixels");
        assert!(antialiased > 20, "expected anti-aliased edge pixels");

        let mut tofu_surf = Surface::new(40, 40);
        let tofu_adv = draw(&mut tofu_surf, 4.0, 28.0, &BODY, 1.0, CALCITE_50, "\u{1F680}");
        assert!(tofu_adv > 4.0);
        let lit = tofu_surf.px.iter().filter(|p| p[3] > 0).count();
        assert!(lit > 8, "missing glyph should render visible tofu box");
        for px in &tofu_surf.px {
            assert!(px[0] <= px[3] && px[1] <= px[3] && px[2] <= px[3]);
        }
    }

    #[test]
    fn glyph_cache_arena_stays_within_2mib_cap_under_stress() {
        let mut surf = Surface::new(320, 120);
        let styles = [BODY, H3, LABEL, MONO_METRIC, MONO_CODE, HUD_PILL];
        let sample = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz性能监控設定АБВГД";
        for step in 0..48 {
            let scale = 1.0 + (step as f32) * 0.25;
            let style = &styles[step % styles.len()];
            let x = (step % 4) as f32 * 0.25;
            draw(&mut surf, x, 64.0, style, scale, CALCITE_50, sample);
            let guard = cache().lock().unwrap_or_else(|e| e.into_inner());
            assert!(guard.arena.len() <= ARENA_CAP, "arena len {} exceeded cap", guard.arena.len());
            assert_eq!(guard.arena.capacity(), ARENA_CAP, "arena reallocated past 2 MiB cap");
            assert!(guard.entries.len() <= MAX_CACHE_ENTRIES);
        }
    }
}
