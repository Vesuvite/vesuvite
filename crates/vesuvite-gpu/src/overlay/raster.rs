//! Software rasterizer for classic text panels and aspect-ratio pre-squeeze helpers.

use super::{
    BACKGROUND, BORDER, Band, CELL_W, GLYPH_H, Look, MARK, Panel, RULE, SELECTED_BAND, TITLE_BAND, font, row_height, size,
    tone, top, ui,
};
use super::ui::surface::Surface;
use super::ui::tokens::{Face, Rgba, TypeStyle, Weight};

/// Unscaled y offset of the pixel-font baseline from the top of the 18px cell (bottom edge of row 6 in 5x9).
const PIXEL_BASELINE_Y: f32 = 14.0;
/// Unscaled em size for single-width smooth glyphs (Cyrillic, punctuation) to match pixel x-height and cap height.
const SMOOTH_SINGLE_PX: f32 = 18.0;
/// Unscaled em size of the double-width Chinese signs: as large as the cell allows, as they are read by fine strokes.
const SMOOTH_WIDE_PX: f32 = 18.0;
/// Unscaled y offset of their font's y=0. Their outlines span about -20..215 of 256, so they fill the cell but for half a pixel above and one below; they hang under the letters' baseline, as is usual.
const WIDE_BASELINE_Y: f32 = 15.6;

/// Rasterizes `panel` into an opaque premultiplied RGBA8 `Surface` at `look`'s scale.
pub(super) fn raster(panel: &Panel, look: Look) -> Surface {
    let (w, h) = size(panel, &look);
    let px = |v: u32| look.px(v);
    let (width, height) = (px(w).max(1), px(h).max(1));
    let one = px(1).max(1);
    let bg = [BACKGROUND[0], BACKGROUND[1], BACKGROUND[2], 255];
    let mut surf = Surface { w: width, h: height, px: vec![bg; (width * height) as usize] };
    let mut fill = |x0: u32, y0: u32, x1: u32, y1: u32, colour: [u8; 3]| {
        let (x0, x1) = (x0.min(width), x1.min(width));
        let rgba = [colour[0], colour[1], colour[2], 255];
        for y in y0..y1.min(height) {
            let row = (y * width) as usize;
            if x0 < x1 {
                surf.px[row + x0 as usize..row + x1 as usize].fill(rgba);
            }
        }
    };
    if look.border {
        fill(0, 0, width, one, BORDER);
        fill(0, height - one, width, height, BORDER);
        fill(0, 0, one, height, BORDER);
        fill(width - one, 0, width, height, BORDER);
    }
    let mut y = top(panel, &look);
    // Deferred text draws (column, unscaled top, glyph scale, text, colour) painted over bands.
    let mut texts: Vec<(u32, u32, u32, &str, [u8; 3])> = Vec::new();
    for row in &panel.rows {
        let rh = row_height(&row.band, &look);
        let (y0, y1) = (px(y), px(y + rh));
        match &row.band {
            Band::Title => fill(one, y0, width - one, y1, TITLE_BAND),
            Band::Selected => fill(px(look.margin / 2), y0, width - px(look.margin / 2), y1, SELECTED_BAND),
            Band::Rule => {
                let line = px(y + rh / 2);
                fill(px(look.margin), line, width - px(look.margin), line + one, RULE);
            }
            Band::Bars(bars) => {
                // Baseline plus bars in 3px unscaled slots (2px bar, 1px gap).
                let (left, right) = (look.margin, w - look.margin);
                let base = y + rh - 1;
                fill(px(left), px(base), px(right), y1, RULE);
                let shown = bars.len().min(((right - left) / 3) as usize);
                let mut x = right - shown as u32 * 3;
                for &(tall, tone_of) in &bars[bars.len() - shown..] {
                    let bar = (u32::from(tall) * (rh - 2) / 255).max(u32::from(tall > 0));
                    fill(px(x), px(base - bar), px(x + 2), px(base), tone(tone_of));
                    x += 3;
                }
                y += rh;
                continue;
            }
            Band::Meter { parts, mark, thick } => {
                let (left, right) = (px(look.margin), px(w - look.margin));
                let (top, bottom) = (px(y + 1), px(y + 1 + u32::from(*thick)));
                let bottom = bottom.max(top + 1);
                fill(left, top, right, bottom, RULE);
                let along = |at: u64| left + (at * u64::from(right - left) / u64::from(u16::MAX)) as u32;
                let mut at = 0u64;
                for &(len, colour) in parts {
                    let next = (at + u64::from(len)).min(u64::from(u16::MAX));
                    fill(along(at), top, along(next), bottom, colour);
                    at = next;
                }
                if let Some(mark) = mark {
                    let x = along(u64::from(*mark)).min(right - one);
                    fill(x, y0, x + one, y1, MARK);
                }
                y += rh;
                continue;
            }
            Band::Plain | Band::Head => {}
        }
        // Center glyphs vertically; Head rows draw span 0 at 2x and align other spans to its baseline (+14).
        let head = row.band == Band::Head;
        let first = y + rh.saturating_sub(GLYPH_H * if head { 2 } else { 1 }) / 2;
        for (n, span) in row.spans.iter().enumerate() {
            let (big, at) = match (head, n) {
                (true, 0) => (2, first),
                (true, _) => (1, first + 14),
                (false, _) => (1, first),
            };
            texts.push((u32::from(span.column), at, big, span.text.as_str(), tone(span.tone)));
        }
        y += rh;
    }
    for (column, top, big, text, colour) in texts {
        let mut col = column;
        for c in text.chars() {
            let cw_unit = vesuvite_core::i18n::char_width(c) as u32;
            let cw = cw_unit * big;
            if col + cw > u32::from(panel.columns) {
                break;
            }
            if c == ' ' {
                col += cw;
                continue;
            }
            // A control character, which a setting's raw value may hold, is a box: the smooth font leaves it out.
            if font::has_glyph(c) || c.is_control() {
                let glyph = font::glyph(c);
                let left = look.margin + col * CELL_W + big;
                let k = look.scale * big as f32;
                let (x0, y0) = (px(left), px(top));
                let x1 = px(left + glyph[0].len() as u32 * big).min(width);
                let y1 = px(top + GLYPH_H * big).min(height);
                for y in y0..y1 {
                    let (v0, v1) = ((y - y0) as f32 / k, (y + 1 - y0) as f32 / k);
                    for x in x0..x1 {
                        let (u0, u1) = ((x - x0) as f32 / k, (x + 1 - x0) as f32 / k);
                        let mut cover = 0.0f32;
                        for gy in (v0 as usize)..glyph.len().min(v1.ceil() as usize) {
                            let tall = v1.min(gy as f32 + 1.0) - v0.max(gy as f32);
                            for gx in (u0 as usize)..glyph[gy].len().min(u1.ceil() as usize) {
                                if glyph[gy][gx] {
                                    cover += tall * (u1.min(gx as f32 + 1.0) - u0.max(gx as f32));
                                }
                            }
                        }
                        let cover = (cover / ((u1 - u0) * (v1 - v0))).clamp(0.0, 1.0);
                        if cover > 0.0 {
                            let at = (y * width + x) as usize;
                            let under = surf.px[at];
                            let blend = |ch: usize| {
                                (f32::from(under[ch]) + (f32::from(colour[ch]) - f32::from(under[ch])) * cover).round()
                                    as u8
                            };
                            surf.px[at] = [blend(0), blend(1), blend(2), 255];
                        }
                    }
                }
            } else {
                draw_smooth_glyph(&mut surf, c, cw_unit, col, top, big, look, colour);
            }
            col += cw;
        }
    }
    surf
}

/// Renders one non-pixel glyph (Cyrillic, Chinese, or fallback tofu) aligned to the pixel baseline and fitted inside its cell.
#[allow(clippy::too_many_arguments)]
fn draw_smooth_glyph(surf: &mut Surface, c: char, cw_unit: u32, col: u32, top: u32, big: u32, look: Look, colour: [u8; 3]) {
    let cw = cw_unit * big;
    let cell_x0 = look.px(look.margin + col * CELL_W);
    let cell_x1 = look.px(look.margin + (col + cw) * CELL_W).min(surf.w);
    let cell_y0 = look.px(top);
    let cell_y1 = look.px(top + GLYPH_H * big).min(surf.h);
    let (cell_w, cell_h) = (cell_x1.saturating_sub(cell_x0), cell_y1.saturating_sub(cell_y0));
    if cell_w == 0 || cell_h == 0 {
        return;
    }

    let k = look.scale * big as f32;
    let wide = cw_unit >= 2;
    let font_px = (if wide { SMOOTH_WIDE_PX } else { SMOOTH_SINGLE_PX } * k).max(1.0);
    let baseline_in_cell = if wide { WIDE_BASELINE_Y } else { PIXEL_BASELINE_Y } * k;
    let style = TypeStyle {
        face: Face::Sans,
        px: font_px,
        weight: Weight::SemiBold,
        line: 1.0,
        tracking: 0.0,
    };

    let pad_x = cell_w.max(8);
    let pad_y = cell_h.max(8);
    let mut scratch = Surface::new(cell_w + 2 * pad_x, cell_h + 2 * pad_y);
    let mut utf8 = [0u8; 4];
    let text = c.encode_utf8(&mut utf8);
    let fg = Rgba::new(colour[0], colour[1], colour[2], 255);
    let adv = ui::text::draw(&mut scratch, pad_x as f32, pad_y as f32 + baseline_in_cell, &style, 1.0, fg, text);

    let Some((ix0, iy0, ix1, iy1)) = ink_bounds(&scratch) else { return };
    let (sw, sh) = (ix1 - ix0, iy1 - iy0);
    let cropped = crop_surface(&scratch, ix0, iy0, sw, sh);

    // Horizontally fit wide glyphs (such as Cyrillic Ж/Ш/Щ) inside the cell while keeping vertical metrics intact.
    let inner_w = cell_w.saturating_sub(look.px(big).max(1)).max(1);
    let fitted_x = if sw > inner_w { squeeze(cropped, inner_w as f32 / sw as f32, 1.0) } else { cropped };
    let dst_x = if sw > inner_w {
        ((cell_w - fitted_x.w) / 2) as i32
    } else {
        let centered_adv = ((cell_w as f32 - adv) * 0.5).round() as i32;
        let glyph_left = centered_adv + ix0 as i32 - pad_x as i32;
        glyph_left.clamp(0, (cell_w - fitted_x.w) as i32)
    };

    // Vertically fit rare over-tall or deep-descender outliers (e.g. Й, р, у) into [0, cell_h) without moving the baseline.
    let rel_y0 = iy0 as i32 - pad_y as i32;
    let rel_y1 = iy1 as i32 - pad_y as i32;
    let base_y = (PIXEL_BASELINE_Y * k).round().clamp(1.0, cell_h as f32) as i32;
    if rel_y0 >= 0 && rel_y1 <= cell_h as i32 {
        blit_in_cell(surf, &fitted_x, cell_x0, cell_y0, cell_w, cell_h, dst_x, rel_y0);
    } else {
        let split_in_glyph = (base_y - rel_y0).clamp(0, fitted_x.h as i32) as u32;
        if split_in_glyph > 0 {
            let above = crop_surface(&fitted_x, 0, 0, fitted_x.w, split_in_glyph);
            let avail_above = base_y.max(1) as u32;
            let (part, dy) = if rel_y0 < 0 {
                (squeeze(above, 1.0, avail_above as f32 / split_in_glyph as f32), base_y - avail_above as i32)
            } else {
                (above, rel_y0)
            };
            blit_in_cell(surf, &part, cell_x0, cell_y0, cell_w, cell_h, dst_x, dy);
        }
        if split_in_glyph < fitted_x.h {
            let below_h = fitted_x.h - split_in_glyph;
            let below = crop_surface(&fitted_x, 0, split_in_glyph, fitted_x.w, below_h);
            let avail_below = (cell_h as i32 - base_y).max(1) as u32;
            let part = if rel_y1 > cell_h as i32 {
                squeeze(below, 1.0, avail_below as f32 / below_h as f32)
            } else {
                below
            };
            blit_in_cell(surf, &part, cell_x0, cell_y0, cell_w, cell_h, dst_x, base_y);
        }
    }
}

fn ink_bounds(s: &Surface) -> Option<(u32, u32, u32, u32)> {
    let (mut x0, mut y0, mut x1, mut y1) = (s.w, s.h, 0u32, 0u32);
    for y in 0..s.h {
        let row = (y * s.w) as usize;
        for x in 0..s.w {
            if s.px[row + x as usize][3] > 0 {
                x0 = x0.min(x);
                y0 = y0.min(y);
                x1 = x1.max(x + 1);
                y1 = y1.max(y + 1);
            }
        }
    }
    (x0 < x1 && y0 < y1).then_some((x0, y0, x1, y1))
}

fn crop_surface(s: &Surface, x0: u32, y0: u32, w: u32, h: u32) -> Surface {
    let mut out = Surface::new(w, h);
    for y in 0..h {
        let src = ((y0 + y) * s.w + x0) as usize;
        let dst = (y * w) as usize;
        out.px[dst..dst + w as usize].copy_from_slice(&s.px[src..src + w as usize]);
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn blit_in_cell(dst: &mut Surface, src: &Surface, cx0: u32, cy0: u32, cw: u32, ch: u32, ox: i32, oy: i32) {
    for sy in 0..src.h as i32 {
        let ly = oy + sy;
        if ly < 0 || ly >= ch as i32 {
            continue;
        }
        let srow = sy as usize * src.w as usize;
        for sx in 0..src.w as i32 {
            let lx = ox + sx;
            if lx < 0 || lx >= cw as i32 {
                continue;
            }
            let p = src.px[srow + sx as usize];
            if p[3] > 0 {
                dst.blend_pixel(cx0 as i32 + lx, cy0 as i32 + ly, p);
            }
        }
    }
}

/// Resamples a premultiplied RGBA8 `Surface` by `(fx, fy)` to pre-compensate for swapchain aspect stretching.
pub(super) fn squeeze(surface: Surface, fx: f32, fy: f32) -> Surface {
    let (w, h) = (surface.w as usize, surface.h as usize);
    if w == 0 || h == 0 {
        return surface;
    }
    let nw = ((w as f32 * fx).round() as usize).clamp(1, w.max(1));
    let nh = ((h as f32 * fy).round() as usize).clamp(1, h.max(1));
    if nw == w && nh == h {
        return surface;
    }
    fn weights(from: usize, to: usize) -> Vec<Vec<(usize, f32)>> {
        let step = from as f32 / to as f32;
        (0..to)
            .map(|i| {
                let (a, b) = (i as f32 * step, (i + 1) as f32 * step);
                (a.floor() as usize..(b.ceil() as usize).min(from))
                    .map(|j| (j, ((j + 1) as f32).min(b) - (j as f32).max(a)))
                    .filter(|&(_, wt)| wt > 0.0)
                    .map(|(j, wt)| (j, wt / step))
                    .collect()
            })
            .collect()
    }
    let (wx, wy) = (weights(w, nw), weights(h, nh));
    let mut across = vec![[0f32; 4]; nw * h];
    for y in 0..h {
        for (x, taps) in wx.iter().enumerate() {
            let mut sum = [0f32; 4];
            for &(j, wt) in taps {
                let p = surface.px[y * w + j];
                for n in 0..4 {
                    sum[n] += f32::from(p[n]) * wt;
                }
            }
            across[y * nw + x] = sum;
        }
    }
    let mut px = vec![[0u8; 4]; nw * nh];
    for (y, taps) in wy.iter().enumerate() {
        for x in 0..nw {
            let mut sum = [0f32; 4];
            for &(j, wt) in taps {
                let p = across[j * nw + x];
                for n in 0..4 {
                    sum[n] += p[n] * wt;
                }
            }
            let a = sum[3].round().clamp(0.0, 255.0) as u8;
            let r = (sum[0].round().clamp(0.0, 255.0) as u8).min(a);
            let g = (sum[1].round().clamp(0.0, 255.0) as u8).min(a);
            let b = (sum[2].round().clamp(0.0, 255.0) as u8).min(a);
            px[y * nw + x] = [r, g, b, a];
        }
    }
    Surface { w: nw as u32, h: nh as u32, px }
}

/// Returns aspect-ratio pre-squeeze factors in 4096ths for `width` x `height` ((4096, 4096) when unstretched).
pub(super) fn squeeze_of(width: u32, height: u32) -> (u32, u32) {
    match crate::planes::aspect_viewport([width, height]) {
        Some(vp) if width > 0 && height > 0 => (
            ((vp.width / width as f32) * 4096.0).round().clamp(256.0, 4096.0) as u32,
            ((vp.height / height as f32) * 4096.0).round().clamp(256.0, 4096.0) as u32,
        ),
        _ => (4096, 4096),
    }
}

#[cfg(test)]
#[path = "letters_tests.rs"]
mod letters_tests;
