//! Pixel-space SDF anti-aliased vector shapes, paths, and drop shadows rendered into a premultiplied Surface.

use super::geom::{Rect, Xform};
use super::surface::Surface;
use super::tokens::{Rgba, Shadow};

/// Subpath command for fill_path (nonzero winding rule).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum PathCmd {
    Move(f32, f32),
    Line(f32, f32),
    Close,
}

#[inline]
fn premul_cov(c: Rgba, cov: f32) -> [u8; 4] {
    let a = (f32::from(c.0[3]) * cov.clamp(0.0, 1.0)).round() as u8;
    c.alpha(a).premul()
}

#[inline]
fn cov_of(d: f32) -> f32 {
    (0.5 - d).clamp(0.0, 1.0)
}

/// Clipped pixel iteration window [x0, x1) x [y0, y1) around a float bounding box with a one pixel AA margin.
fn bounds(s: &Surface, x0: f32, y0: f32, x1: f32, y1: f32) -> (i32, i32, i32, i32) {
    let ix0 = (x0.floor() as i32).saturating_sub(1).max(0);
    let iy0 = (y0.floor() as i32).saturating_sub(1).max(0);
    let ix1 = (x1.ceil() as i32).saturating_add(1).min(s.w as i32);
    let iy1 = (y1.ceil() as i32).saturating_add(1).min(s.h as i32);
    (ix0, iy0, ix1, iy1)
}

/// Rounded box in center/half-extent form with its corner radius already clamped.
#[derive(Clone, Copy)]
struct RBox {
    cx: f32,
    cy: f32,
    hx: f32,
    hy: f32,
    rad: f32,
}

impl RBox {
    fn new(r: Rect, radius: f32) -> Self {
        let hx = r.w * 0.5;
        let hy = r.h * 0.5;
        let rad = if radius > 0.0 { radius.min(hx.min(hy)) } else { 0.0 };
        Self { cx: r.x + hx, cy: r.y + hy, hx, hy, rad }
    }

    #[inline]
    fn sdf(self, px: f32, py: f32) -> f32 {
        let dx = (px - self.cx).abs() - (self.hx - self.rad);
        let dy = (py - self.cy).abs() - (self.hy - self.rad);
        let ox = dx.max(0.0);
        let oy = dy.max(0.0);
        (ox * ox + oy * oy).sqrt() + dx.max(dy).min(0.0) - self.rad
    }

    /// Pixel run [lo, hi] of row py (clamped to [x0, x1)) whose coverage is exactly 1, if any.
    fn core_span(self, py: f32, x0: i32, x1: i32) -> Option<(i32, i32)> {
        let ady = (py - self.cy).abs();
        if ady > self.hy - 0.5 {
            return None;
        }
        let reach = if ady <= self.hy - self.rad { self.hx - 0.5 } else { self.hx - self.rad.max(0.5) };
        if reach < 0.0 {
            return None;
        }
        let lo = ((self.cx - reach - 0.5).ceil() as i32).max(x0);
        let hi = ((self.cx + reach - 0.5).floor() as i32).min(x1 - 1);
        (lo <= hi).then_some((lo, hi))
    }
}

fn row_solid(s: &mut Surface, y: i32, lo: i32, hi: i32, px: [u8; 4]) {
    let base = y as usize * s.w as usize;
    for x in lo..=hi {
        s.blend_over(base + x as usize, px);
    }
}

fn row_round_rect(s: &mut Surface, y: i32, xa: i32, xb: i32, b: RBox, c: Rgba) {
    let py = y as f32 + 0.5;
    for x in xa..xb {
        let cov = cov_of(b.sdf(x as f32 + 0.5, py));
        if cov > 0.0 {
            s.blend_pixel(x, y, premul_cov(c, cov));
        }
    }
}

pub fn fill_round_rect(s: &mut Surface, r: Rect, radius: f32, c: Rgba) {
    if r.is_empty() || c.0[3] == 0 {
        return;
    }
    let (x0, y0, x1, y1) = bounds(s, r.x, r.y, r.right(), r.bottom());
    let b = RBox::new(r, radius);
    let solid = premul_cov(c, 1.0);
    for y in y0..y1 {
        match b.core_span(y as f32 + 0.5, x0, x1) {
            Some((lo, hi)) => {
                row_round_rect(s, y, x0, lo, b, c);
                row_solid(s, y, lo, hi, solid);
                row_round_rect(s, y, hi + 1, x1, b, c);
            }
            None => row_round_rect(s, y, x0, x1, b, c),
        }
    }
}

/// Draws an inner-aligned rounded rectangle stroke: width extends inward from the rect boundary.
pub fn stroke_round_rect(s: &mut Surface, r: Rect, radius: f32, width: f32, c: Rgba) {
    if r.is_empty() || width <= 0.0 || c.0[3] == 0 {
        return;
    }
    let (x0, y0, x1, y1) = bounds(s, r.x, r.y, r.right(), r.bottom());
    let outer = RBox::new(r, radius);
    let inner_rect = r.inset(width);
    let inner = (!inner_rect.is_empty()).then(|| RBox::new(inner_rect, outer.rad - width));
    for y in y0..y1 {
        let py = y as f32 + 0.5;
        let hollow = inner.and_then(|i| i.core_span(py, x0, x1));
        let (left_end, right_start) = hollow.map_or((x1, x1), |(lo, hi)| (lo, hi + 1));
        for (xa, xb) in [(x0, left_end), (right_start, x1)] {
            for x in xa..xb {
                let px = x as f32 + 0.5;
                let mut d = outer.sdf(px, py);
                if let Some(i) = inner {
                    d = d.max(-i.sdf(px, py));
                }
                let cov = cov_of(d);
                if cov > 0.0 {
                    s.blend_pixel(x, y, premul_cov(c, cov));
                }
            }
        }
    }
}

pub fn fill_capsule(s: &mut Surface, r: Rect, c: Rgba) {
    fill_round_rect(s, r, r.w.min(r.h) * 0.5, c);
}

pub fn fill_disc(s: &mut Surface, cx: f32, cy: f32, r: f32, c: Rgba) {
    if r <= 0.0 || c.0[3] == 0 {
        return;
    }
    let (x0, y0, x1, y1) = bounds(s, cx - r, cy - r, cx + r, cy + r);
    for y in y0..y1 {
        let dy = y as f32 + 0.5 - cy;
        for x in x0..x1 {
            let dx = x as f32 + 0.5 - cx;
            let cov = cov_of((dx * dx + dy * dy).sqrt() - r);
            if cov > 0.0 {
                s.blend_pixel(x, y, premul_cov(c, cov));
            }
        }
    }
}

/// Draws a ring of thickness width centered on radius r.
pub fn stroke_ring(s: &mut Surface, cx: f32, cy: f32, r: f32, width: f32, c: Rgba) {
    if r <= 0.0 || width <= 0.0 || c.0[3] == 0 {
        return;
    }
    let half = width * 0.5;
    let outer = r + half;
    let (x0, y0, x1, y1) = bounds(s, cx - outer, cy - outer, cx + outer, cy + outer);
    for y in y0..y1 {
        let dy = y as f32 + 0.5 - cy;
        for x in x0..x1 {
            let dx = x as f32 + 0.5 - cx;
            let cov = cov_of(((dx * dx + dy * dy).sqrt() - r).abs() - half);
            if cov > 0.0 {
                s.blend_pixel(x, y, premul_cov(c, cov));
            }
        }
    }
}

#[inline]
fn seg_dist2(px: f32, py: f32, a: (f32, f32), b: (f32, f32)) -> f32 {
    let vx = b.0 - a.0;
    let vy = b.1 - a.1;
    let len2 = vx * vx + vy * vy;
    let wx = px - a.0;
    let wy = py - a.1;
    let t = if len2 > 1e-12 { ((wx * vx + wy * vy) / len2).clamp(0.0, 1.0) } else { 0.0 };
    let dx = wx - vx * t;
    let dy = wy - vy * t;
    dx * dx + dy * dy
}

/// Fills the union of up to two round-capped segments with one coverage value per pixel.
fn stroke_segments(s: &mut Surface, segs: &[((f32, f32), (f32, f32))], width: f32, c: Rgba) {
    if width <= 0.0 || segs.is_empty() || c.0[3] == 0 {
        return;
    }
    let half = width * 0.5;
    let (mut lx, mut ly, mut hx, mut hy) = (f32::INFINITY, f32::INFINITY, f32::NEG_INFINITY, f32::NEG_INFINITY);
    for &(a, b) in segs {
        lx = lx.min(a.0.min(b.0));
        ly = ly.min(a.1.min(b.1));
        hx = hx.max(a.0.max(b.0));
        hy = hy.max(a.1.max(b.1));
    }
    let (x0, y0, x1, y1) = bounds(s, lx - half, ly - half, hx + half, hy + half);
    for y in y0..y1 {
        let py = y as f32 + 0.5;
        for x in x0..x1 {
            let px = x as f32 + 0.5;
            let mut d2 = f32::INFINITY;
            for &(a, b) in segs {
                d2 = d2.min(seg_dist2(px, py, a, b));
            }
            let cov = cov_of(d2.sqrt() - half);
            if cov > 0.0 {
                s.blend_pixel(x, y, premul_cov(c, cov));
            }
        }
    }
}

/// Draws a round-capped line segment of the given width.
pub fn line(s: &mut Surface, a: (f32, f32), b: (f32, f32), width: f32, c: Rgba) {
    stroke_segments(s, &[(a, b)], width, c);
}

/// Draws a chevron centered at (x, y) with total height h, pointing right or left.
pub fn chevron(s: &mut Surface, x: f32, y: f32, h: f32, right: bool, c: Rgba) {
    let half = h * 0.5;
    let w = h * 0.45;
    let stroke = (h * 0.14).max(1.25);
    let (tip_x, back_x) = if right { (x + w * 0.5, x - w * 0.5) } else { (x - w * 0.5, x + w * 0.5) };
    let tip = (tip_x, y);
    stroke_segments(s, &[((back_x, y - half), tip), (tip, (back_x, y + half))], stroke, c);
}

type Edge = ((f32, f32), (f32, f32));

/// Allocation-free iterator over the implicitly closed edges of a transformed path.
struct Edges<'a> {
    path: &'a [PathCmd],
    xf: &'a Xform,
    i: usize,
    start: Option<(f32, f32)>,
    cur: Option<(f32, f32)>,
}

impl Edges<'_> {
    fn close(&mut self) -> Option<Edge> {
        let (cur, start) = (self.cur?, self.start?);
        self.cur = Some(start);
        let same = cur.0.to_bits() == start.0.to_bits() && cur.1.to_bits() == start.1.to_bits();
        (!same).then_some((cur, start))
    }
}

impl Iterator for Edges<'_> {
    type Item = Edge;

    fn next(&mut self) -> Option<Edge> {
        loop {
            let Some(&cmd) = self.path.get(self.i) else {
                return self.close();
            };
            self.i += 1;
            match cmd {
                PathCmd::Move(x, y) => {
                    let closing = self.close();
                    let p = self.xf.pt(x, y);
                    self.start = Some(p);
                    self.cur = Some(p);
                    if closing.is_some() {
                        return closing;
                    }
                }
                PathCmd::Line(x, y) => {
                    let p = self.xf.pt(x, y);
                    match self.cur.replace(p) {
                        Some(prev) => return Some((prev, p)),
                        None => self.start = Some(p),
                    }
                }
                PathCmd::Close => {
                    if let Some(e) = self.close() {
                        return Some(e);
                    }
                }
            }
        }
    }
}

fn edges<'a>(path: &'a [PathCmd], xf: &'a Xform) -> impl Iterator<Item = Edge> + 'a {
    Edges { path, xf, i: 0, start: None, cur: None }.filter(|&(a, b)| a.0.is_finite() && a.1.is_finite() && b.0.is_finite() && b.1.is_finite())
}

/// Vertical subsamples per pixel row; exact horizontal coverage is accumulated per subsample.
const SUB: usize = 4;
const SUB_WEIGHT: f32 = 1.0 / SUB as f32;
/// Pixel columns accumulated per stack tile.
const TILE: usize = 256;

/// Next edge crossing of scanline sy strictly after `after` in (x, edge index) order, with its winding direction.
fn next_crossing(path: &[PathCmd], xf: &Xform, sy: f32, after: Option<(f32, usize)>) -> Option<(f32, usize, i32)> {
    let mut best: Option<(f32, usize, i32)> = None;
    for (i, (a, b)) in edges(path, xf).enumerate() {
        if (a.1 <= sy) == (b.1 <= sy) {
            continue;
        }
        let x = a.0 + (sy - a.1) * (b.0 - a.0) / (b.1 - a.1);
        if let Some((ax, ai)) = after
            && (x < ax || (x == ax && i <= ai))
        {
            continue;
        }
        if best.is_none_or(|(bx, bi, _)| x < bx || (x == bx && i < bi)) {
            best = Some((x, i, if b.1 > a.1 { 1 } else { -1 }));
        }
    }
    best
}

/// Emits the [start, end) x spans of scanline sy where the nonzero winding number is nonzero.
fn scan_spans(path: &[PathCmd], xf: &Xform, sy: f32, mut emit: impl FnMut(f32, f32)) {
    let mut after = None;
    let mut winding = 0i32;
    let mut start = 0.0f32;
    while let Some((x, i, dir)) = next_crossing(path, xf, sy, after) {
        after = Some((x, i));
        let before = winding;
        winding += dir;
        if before == 0 && winding != 0 {
            start = x;
        } else if before != 0 && winding == 0 {
            emit(start, x);
        }
    }
}

/// Adds the exact horizontal overlap of span [xa, xb) with each pixel of the tile starting at column base.
fn add_span(acc: &mut [f32], base: i32, xa: f32, xb: f32) {
    let lo = xa.max(base as f32);
    let hi = xb.min((base + acc.len() as i32) as f32);
    if hi <= lo {
        return;
    }
    let ia = lo.floor() as i32;
    let ib = hi.floor() as i32;
    if ia == ib {
        acc[(ia - base) as usize] += (hi - lo) * SUB_WEIGHT;
        return;
    }
    acc[(ia - base) as usize] += (ia as f32 + 1.0 - lo) * SUB_WEIGHT;
    for v in &mut acc[(ia + 1 - base) as usize..(ib - base) as usize] {
        *v += SUB_WEIGHT;
    }
    if let Some(v) = acc.get_mut((ib - base) as usize) {
        *v += (hi - ib as f32) * SUB_WEIGHT;
    }
}

/// Fills a polygon path using the nonzero winding rule after applying xf; open subpaths close implicitly.
pub fn fill_path(s: &mut Surface, xf: &Xform, path: &[PathCmd], c: Rgba) {
    if path.is_empty() || c.0[3] == 0 {
        return;
    }
    let (mut lx, mut ly, mut hx, mut hy) = (f32::INFINITY, f32::INFINITY, f32::NEG_INFINITY, f32::NEG_INFINITY);
    for (a, b) in edges(path, xf) {
        lx = lx.min(a.0.min(b.0));
        ly = ly.min(a.1.min(b.1));
        hx = hx.max(a.0.max(b.0));
        hy = hy.max(a.1.max(b.1));
    }
    if !lx.is_finite() {
        return;
    }
    let (x0, y0, x1, y1) = bounds(s, lx, ly, hx, hy);
    for y in y0..y1 {
        let mut tx = x0;
        while tx < x1 {
            let tw = (x1 - tx).min(TILE as i32) as usize;
            let mut acc = [0.0f32; TILE];
            for sub in 0..SUB {
                let sy = y as f32 + (sub as f32 + 0.5) * SUB_WEIGHT;
                scan_spans(path, xf, sy, |xa, xb| add_span(&mut acc[..tw], tx, xa, xb));
            }
            for (k, &cov) in acc[..tw].iter().enumerate() {
                if cov > 0.0 {
                    s.blend_pixel(tx + k as i32, y, premul_cov(c, cov));
                }
            }
            tx += TILE as i32;
        }
    }
}

/// Draws a shadow of the rounded box r offset by sh.dy; it fades by smoothstep across sh.blur on both sides of the edge and is excluded under r itself.
pub fn drop_shadow(s: &mut Surface, r: Rect, radius: f32, sh: Shadow) {
    if r.is_empty() || sh.color.0[3] == 0 || sh.blur <= 0.0 {
        return;
    }
    let blur = sh.blur;
    let shifted = r.offset(0.0, sh.dy);
    let (x0, y0, x1, y1) = bounds(s, shifted.x - blur, shifted.y - blur, shifted.right() + blur, shifted.bottom() + blur);
    let cast = RBox::new(shifted, radius);
    let owner = RBox::new(r, radius);
    let inv_span = 0.5 / blur;
    for y in y0..y1 {
        let py = y as f32 + 0.5;
        let covered = owner.core_span(py, x0, x1);
        let (left_end, right_start) = covered.map_or((x1, x1), |(lo, hi)| (lo, hi + 1));
        for (xa, xb) in [(x0, left_end), (right_start, x1)] {
            for x in xa..xb {
                let px = x as f32 + 0.5;
                let d = cast.sdf(px, py);
                if d >= blur {
                    continue;
                }
                let t = ((d + blur) * inv_span).clamp(0.0, 1.0);
                let fall = 1.0 - t * t * (3.0 - 2.0 * t);
                let cov = fall * (1.0 - cov_of(owner.sdf(px, py)));
                if cov > 0.0 {
                    s.blend_pixel(x, y, premul_cov(sh.color, cov));
                }
            }
        }
    }
}

/// Draws a pixel-snapped horizontal dashed line centered on y; dashes start at x0 and repeat every dash + gap.
pub fn dashed_hline(s: &mut Surface, x0: f32, x1: f32, y: f32, dash: f32, gap: f32, width: f32, c: Rgba) {
    if !(x1 > x0) || !(dash > 0.0) || !(width > 0.0) || c.0[3] == 0 {
        return;
    }
    let top = ((y - width * 0.5).round() as i32).max(0);
    let bottom = (top + (width.round().max(1.0) as i32)).min(s.h as i32);
    let vis_lo = x0.max(0.0);
    let vis_hi = x1.min(s.w as f32);
    if bottom <= top || vis_hi <= vis_lo {
        return;
    }
    let step = (dash + gap.max(0.0)).max(1.0);
    let solid = c.premul();
    let mut i = ((vis_lo - x0) / step).floor().max(0.0);
    loop {
        let xs = x0 + i * step;
        if xs >= vis_hi {
            break;
        }
        let raw_a = xs.round() as i32;
        let raw_b = ((xs + dash).min(x1).round() as i32).max(raw_a + 1);
        let (xa, xb) = (raw_a.max(0), raw_b.min(s.w as i32));
        if xb > xa {
            for y in top..bottom {
                row_solid(s, y, xa, xb - 1, solid);
            }
        }
        i += 1.0;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::overlay::ui::tokens::{self, CALCITE_50, VES_300};

    const WHITE: Rgba = Rgba::new(255, 255, 255, 255);

    fn at(s: &Surface, x: u32, y: u32) -> [u8; 4] {
        s.px[y as usize * s.w as usize + x as usize]
    }

    fn assert_premul(s: &Surface, what: &str) {
        for (i, p) in s.px.iter().enumerate() {
            assert!(p[0] <= p[3] && p[1] <= p[3] && p[2] <= p[3], "{what}: pixel {i} = {p:?} breaks r,g,b <= a");
        }
    }

    fn checksum(s: &Surface) -> u64 {
        s.bytes().iter().fold(0xcbf2_9ce4_8422_2325u64, |h, &b| (h ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01b3))
    }

    fn poly(path: &mut Vec<PathCmd>, pts: &[(f32, f32)]) {
        for (i, &(x, y)) in pts.iter().enumerate() {
            path.push(if i == 0 { PathCmd::Move(x, y) } else { PathCmd::Line(x, y) });
        }
        path.push(PathCmd::Close);
    }

    fn rect_path(x0: f32, y0: f32, x1: f32, y1: f32) -> Vec<PathCmd> {
        let mut p = Vec::new();
        poly(&mut p, &[(x0, y0), (x1, y0), (x1, y1), (x0, y1)]);
        p
    }

    fn reference_fill(s: &mut Surface, r: Rect, radius: f32, c: Rgba) {
        let b = RBox::new(r, radius);
        for y in 0..s.h as i32 {
            for x in 0..s.w as i32 {
                let cov = cov_of(b.sdf(x as f32 + 0.5, y as f32 + 0.5));
                if cov > 0.0 {
                    s.blend_pixel(x, y, premul_cov(c, cov));
                }
            }
        }
    }

    #[test]
    fn half_plane_edge_coverage_is_half_at_pixel_center() {
        let mut s = Surface::new(16, 16);
        fill_round_rect(&mut s, Rect::new(8.5, -4.0, 20.0, 24.0), 0.0, WHITE);
        let a = f32::from(at(&s, 8, 7)[3]) / 255.0;
        assert!((a - 0.5).abs() <= 0.02, "edge coverage {a}");
        assert_eq!(at(&s, 7, 7)[3], 0);
        assert_eq!(at(&s, 9, 7)[3], 255);
    }

    #[test]
    fn slanted_path_edge_coverage_is_half_at_pixel_center() {
        let mut s = Surface::new(12, 12);
        let mut p = Vec::new();
        poly(&mut p, &[(-50.0, 61.0), (61.0, -50.0), (61.0, 61.0)]);
        fill_path(&mut s, &Xform::identity(), &p, WHITE);
        let a = f32::from(at(&s, 5, 5)[3]) / 255.0;
        assert!((a - 0.5).abs() <= 0.02, "diagonal coverage {a}");
        assert_eq!(at(&s, 1, 1)[3], 0);
        assert_eq!(at(&s, 10, 10)[3], 255);
    }

    #[test]
    fn rounded_corners_are_symmetric() {
        let (w, h) = (24u32, 20u32);
        let mut s = Surface::new(w, h);
        fill_round_rect(&mut s, Rect::new(2.0, 3.0, 20.0, 14.0), 5.0, Rgba::new(120, 200, 90, 220));
        for y in 0..h {
            for x in 0..w {
                assert_eq!(at(&s, x, y), at(&s, 23 - x, y), "left/right at {x},{y}");
                assert_eq!(at(&s, x, y), at(&s, x, 19 - y), "top/bottom at {x},{y}");
            }
        }
        assert!(at(&s, 2, 3)[3] < 128, "corner pixel must be rounded away");
        assert_eq!(at(&s, 12, 10)[3], 220);
        assert_eq!(at(&s, 0, 0)[3], 0);
    }

    #[test]
    fn fast_core_path_matches_reference_sdf() {
        let cases = [
            (Rect::new(3.0, 3.0, 40.0, 24.0), 6.0),
            (Rect::new(2.25, 1.75, 37.5, 30.5), 9.5),
            (Rect::new(5.5, 5.5, 20.0, 20.0), 0.0),
            (Rect::new(1.0, 1.0, 46.0, 14.0), 99.0),
            (Rect::new(4.3, 2.1, 0.9, 20.0), 3.0),
        ];
        for (r, radius) in cases {
            let c = Rgba::new(200, 100, 50, 170);
            let mut fast = Surface::new(48, 32);
            let mut slow = Surface::new(48, 32);
            fill_round_rect(&mut fast, r, radius, c);
            reference_fill(&mut slow, r, radius, c);
            for (i, (a, b)) in fast.px.iter().zip(&slow.px).enumerate() {
                for k in 0..4 {
                    assert!(a[k].abs_diff(b[k]) <= 1, "{r:?} r={radius} pixel {i}: {a:?} vs {b:?}");
                }
            }
        }
    }

    #[test]
    fn one_pixel_hairline_at_integer_coords_is_a_single_full_alpha_row() {
        let mut s = Surface::new(20, 16);
        stroke_round_rect(&mut s, Rect::new(4.0, 4.0, 10.0, 8.0), 0.0, 1.0, WHITE);
        for x in 4..14 {
            assert_eq!(at(&s, x, 4), [255; 4], "top row x={x}");
            assert_eq!(at(&s, x, 11), [255; 4], "bottom row x={x}");
        }
        for y in 4..12 {
            assert_eq!(at(&s, 4, y), [255; 4], "left column y={y}");
            assert_eq!(at(&s, 13, y), [255; 4], "right column y={y}");
        }
        for x in 5..13 {
            assert_eq!(at(&s, x, 3)[3], 0);
            assert_eq!(at(&s, x, 5)[3], 0);
            assert_eq!(at(&s, x, 10)[3], 0);
            assert_eq!(at(&s, x, 12)[3], 0);
        }
        assert_eq!(at(&s, 8, 7)[3], 0);
        assert_eq!(s.px.iter().filter(|p| p[3] != 0).count(), 2 * 10 + 2 * 6);
    }

    #[test]
    fn stroke_is_inner_aligned_and_wide_strokes_fill_small_boxes() {
        let mut s = Surface::new(24, 24);
        stroke_round_rect(&mut s, Rect::new(4.0, 4.0, 16.0, 16.0), 4.0, 3.0, WHITE);
        assert_eq!(at(&s, 3, 12)[3], 0, "stroke must not bleed outside the rect");
        assert_eq!(at(&s, 4, 12)[3], 255);
        assert_eq!(at(&s, 6, 12)[3], 255);
        assert_eq!(at(&s, 7, 12)[3], 0);
        let mut t = Surface::new(16, 16);
        stroke_round_rect(&mut t, Rect::new(4.0, 4.0, 6.0, 6.0), 0.0, 8.0, WHITE);
        assert_eq!(at(&t, 7, 7)[3], 255);
    }

    #[test]
    fn disc_ring_and_line_cover_exactly_their_shapes() {
        let mut s = Surface::new(32, 32);
        fill_disc(&mut s, 16.0, 16.0, 6.0, WHITE);
        assert_eq!(at(&s, 16, 16)[3], 255);
        assert_eq!(at(&s, 16, 11)[3], 255);
        assert!((1..255).contains(&at(&s, 16, 10)[3]));
        assert_eq!(at(&s, 16, 8)[3], 0);
        let mut ring = Surface::new(32, 32);
        stroke_ring(&mut ring, 16.0, 16.0, 8.0, 2.0, WHITE);
        assert_eq!(at(&ring, 16, 16)[3], 0);
        assert_eq!(at(&ring, 16, 8)[3], 255);
        assert_eq!(at(&ring, 23, 16)[3], 255);
        assert!(at(&ring, 24, 16)[3] >= 245);
        assert_eq!(at(&ring, 26, 16)[3], 0);
        let mut l = Surface::new(16, 8);
        line(&mut l, (2.0, 4.0), (12.0, 4.0), 2.0, WHITE);
        assert_eq!(at(&l, 6, 3)[3], 255);
        assert_eq!(at(&l, 6, 4)[3], 255);
        assert_eq!(at(&l, 6, 2)[3], 0);
        assert_eq!(at(&l, 6, 5)[3], 0);
    }

    #[test]
    fn chevron_joint_is_not_double_blended() {
        let c = Rgba::new(200, 220, 240, 150);
        let mut s = Surface::new(24, 24);
        chevron(&mut s, 12.0, 12.0, 16.0, true, c);
        let peak = s.px.iter().map(|p| p[3]).max().unwrap();
        assert!(peak > 0 && peak <= 150, "peak alpha {peak}");
        let mut left = Surface::new(24, 24);
        chevron(&mut left, 12.0, 12.0, 16.0, false, c);
        let tip_right = (0..24).filter(|&x| (0..24).any(|y| at(&s, x, y)[3] != 0)).max().unwrap();
        let tip_left = (0..24).filter(|&x| (0..24).any(|y| at(&left, x, y)[3] != 0)).min().unwrap();
        assert!(tip_right > 12 - 3 && tip_left < 12 + 3);
        assert_premul(&s, "chevron");
    }

    #[test]
    fn fill_path_nonzero_winding_and_implicit_close() {
        let mut same = Vec::new();
        poly(&mut same, &[(2.0, 2.0), (18.0, 2.0), (18.0, 18.0), (2.0, 18.0)]);
        poly(&mut same, &[(6.0, 6.0), (14.0, 6.0), (14.0, 14.0), (6.0, 14.0)]);
        let mut s = Surface::new(20, 20);
        fill_path(&mut s, &Xform::identity(), &same, WHITE);
        assert_eq!(at(&s, 10, 10)[3], 255, "nested same-winding squares stay filled under nonzero");
        let mut opposite = Vec::new();
        poly(&mut opposite, &[(2.0, 2.0), (18.0, 2.0), (18.0, 18.0), (2.0, 18.0)]);
        poly(&mut opposite, &[(6.0, 6.0), (6.0, 14.0), (14.0, 14.0), (14.0, 6.0)]);
        let mut h = Surface::new(20, 20);
        fill_path(&mut h, &Xform::identity(), &opposite, WHITE);
        assert_eq!(at(&h, 10, 10)[3], 0, "opposite-winding inner square is a hole");
        assert_eq!(at(&h, 4, 10)[3], 255);
        let open = [PathCmd::Move(2.0, 2.0), PathCmd::Line(18.0, 2.0), PathCmd::Line(18.0, 18.0), PathCmd::Line(2.0, 18.0)];
        let mut o = Surface::new(20, 20);
        fill_path(&mut o, &Xform::identity(), &open, WHITE);
        assert_eq!(at(&o, 10, 10)[3], 255);
        assert_eq!(at(&o, 2, 2)[3], 255);
        let mut empty = Surface::new(4, 4);
        fill_path(&mut empty, &Xform::identity(), &[PathCmd::Move(1.0, 1.0), PathCmd::Close], WHITE);
        fill_path(&mut empty, &Xform::identity(), &[PathCmd::Move(f32::NAN, 1.0), PathCmd::Line(2.0, 2.0), PathCmd::Line(3.0, f32::INFINITY)], WHITE);
        assert!(empty.px.iter().all(|p| p[3] == 0));
    }

    #[test]
    fn fill_path_exact_horizontal_coverage_across_tiles() {
        let mut s = Surface::new(700, 4);
        fill_path(&mut s, &Xform::identity(), &rect_path(0.25, 1.0, 599.5, 3.0), WHITE);
        assert_eq!(at(&s, 0, 1)[3], 191);
        assert_eq!(at(&s, 255, 2)[3], 255);
        assert_eq!(at(&s, 256, 2)[3], 255);
        assert_eq!(at(&s, 511, 2)[3], 255);
        assert_eq!(at(&s, 599, 2)[3], 128);
        assert_eq!(at(&s, 600, 2)[3], 0);
        assert_eq!(at(&s, 300, 0)[3], 0);
        assert_eq!(at(&s, 300, 3)[3], 0);
    }

    #[test]
    fn fill_path_matches_round_rect_along_straight_edges() {
        let mut a = Surface::new(40, 24);
        let mut b = Surface::new(40, 24);
        let c = Rgba::new(90, 180, 120, 255);
        fill_path(&mut a, &Xform::identity(), &rect_path(3.25, 4.25, 31.5, 18.75), c);
        fill_round_rect(&mut b, Rect::new(3.25, 4.25, 28.25, 14.5), 0.0, c);
        for y in 0..24usize {
            for x in 0..40usize {
                let edge_col = matches!(x, 3 | 31);
                let edge_row = matches!(y, 4 | 18);
                if edge_col && edge_row {
                    continue;
                }
                let (p, q) = (a.px[y * 40 + x], b.px[y * 40 + x]);
                for k in 0..4 {
                    assert!(p[k].abs_diff(q[k]) <= 2, "pixel {x},{y}: {p:?} vs {q:?}");
                }
            }
        }
    }

    #[test]
    fn fill_path_applies_the_transform() {
        let mut a = Surface::new(40, 40);
        let xf = Xform { sx: 2.0, sy: 2.0, ox: 4.0, oy: 4.0 };
        fill_path(&mut a, &xf, &rect_path(0.0, 0.0, 10.0, 10.0), WHITE);
        assert_eq!(at(&a, 4, 4)[3], 255);
        assert_eq!(at(&a, 23, 23)[3], 255);
        assert_eq!(at(&a, 24, 24)[3], 0);
        assert_eq!(at(&a, 3, 3)[3], 0);
    }

    #[test]
    fn drop_shadow_is_smooth_offset_and_clipped_under_the_box() {
        let mut s = Surface::new(100, 100);
        let r = Rect::new(30.0, 30.0, 40.0, 40.0);
        let sh = Shadow { color: Rgba::new(0, 0, 0, 200), dy: 4.0, blur: 12.0 };
        drop_shadow(&mut s, r, 6.0, sh);
        assert_eq!(at(&s, 50, 50)[3], 0, "no shadow under the owning box");
        assert_eq!(at(&s, 0, 0)[3], 0);
        assert_eq!(at(&s, 99, 99)[3], 0);
        let mut prev = u8::MAX;
        for y in 70..90 {
            let a = at(&s, 50, y)[3];
            assert!(a <= prev, "shadow below the box must fall off monotonically (y={y})");
            prev = a;
        }
        assert!(at(&s, 50, 72)[3] > 60);
        assert!(at(&s, 50, 72)[3] > at(&s, 50, 27)[3], "dy pushes the shadow downward");
        let mut jumps = 0;
        for y in 71..90 {
            if at(&s, 50, y - 1)[3].abs_diff(at(&s, 50, y)[3]) > 24 {
                jumps += 1;
            }
        }
        assert_eq!(jumps, 0, "falloff must be smooth");
        assert_premul(&s, "drop_shadow");
    }

    #[test]
    fn dashed_hline_is_crisp_and_pixel_snapped() {
        let mut s = Surface::new(64, 8);
        dashed_hline(&mut s, 4.0, 60.0, 3.5, 6.0, 4.0, 1.0, Rgba::new(80, 90, 100, 255));
        for x in 0..64u32 {
            let on = (4..60).contains(&x) && (x - 4) % 10 < 6;
            for y in 0..8u32 {
                let expect = if on && y == 3 { 255 } else { 0 };
                assert_eq!(at(&s, x, y)[3], expect, "pixel {x},{y}");
            }
        }
        let mut t = Surface::new(32, 8);
        dashed_hline(&mut t, -10.0, 100.0, 4.0, 3.0, 3.0, 2.0, WHITE);
        assert_eq!(at(&t, 0, 3)[3], 0, "dash ending left of the surface leaves no stub");
        assert_eq!(at(&t, 2, 3)[3], 255);
        assert_eq!(at(&t, 4, 4)[3], 255);
        assert_eq!(at(&t, 5, 3)[3], 0);
        assert_eq!(at(&t, 8, 3)[3], 255);
        assert_eq!(at(&t, 3, 2)[3], 0);
    }

    #[test]
    fn every_primitive_keeps_the_premultiplied_invariant() {
        let c = Rgba::new(250, 200, 10, 137);
        let mut s = Surface::new(96, 96);
        fill_round_rect(&mut s, Rect::new(3.3, 4.7, 60.4, 50.2), 9.0, c);
        stroke_round_rect(&mut s, Rect::new(10.5, 10.5, 70.0, 60.0), 7.0, 2.5, Rgba::new(255, 255, 255, 99));
        fill_capsule(&mut s, Rect::new(20.0, 70.0, 50.5, 12.0), Rgba::new(10, 250, 250, 200));
        fill_disc(&mut s, 30.3, 30.7, 14.2, Rgba::new(255, 0, 255, 180));
        stroke_ring(&mut s, 50.0, 50.0, 20.5, 3.3, Rgba::new(0, 255, 0, 90));
        line(&mut s, (5.0, 90.0), (90.0, 5.5), 3.2, Rgba::new(255, 255, 0, 160));
        chevron(&mut s, 70.0, 20.0, 14.0, false, Rgba::new(0, 200, 255, 130));
        let mut p = Vec::new();
        poly(&mut p, &[(8.0, 8.0), (80.0, 20.0), (40.0, 85.0)]);
        fill_path(&mut s, &Xform::identity(), &p, Rgba::new(255, 128, 64, 111));
        drop_shadow(&mut s, Rect::new(30.0, 30.0, 30.0, 30.0), 5.0, Shadow { color: Rgba::new(255, 255, 255, 255), dy: 3.0, blur: 10.0 });
        dashed_hline(&mut s, 2.0, 94.0, 50.5, 4.0, 3.0, 1.0, Rgba::new(255, 255, 255, 77));
        assert_premul(&s, "all primitives");
        assert!(s.px.iter().any(|p| p[3] != 0 && p[3] != 255));
    }

    fn prism(px: u32) -> Surface {
        let mut p = Vec::new();
        poly(&mut p, tokens::PRISM_MONO_OUTER);
        poly(&mut p, tokens::PRISM_MONO_INNER);
        poly(&mut p, tokens::PRISM_MONO_V);
        let k = px as f32 / tokens::PRISM_VIEWBOX;
        let mut s = Surface::new(px, px);
        fill_path(&mut s, &Xform { sx: k, sy: k, ox: 0.0, oy: 0.0 }, &p, VES_300);
        s
    }

    fn ascii(s: &Surface) -> String {
        (0..s.h).map(|y| (0..s.w).map(|x| [' ', '.', ':', '#'][usize::from(at(s, x, y)[3] / 64).min(3)]).collect::<String>() + "\n").collect()
    }

    #[test]
    fn prism_mark_renders_cleanly_at_14_and_20_px() {
        for (px, expect) in [(14u32, 0xbac3_445e_0d71_ac41u64), (20, 0x2646_9909_651c_dbf5)] {
            let s = prism(px);
            assert_premul(&s, "prism");
            let covered = s.px.iter().filter(|p| p[3] != 0).count();
            assert!(covered > 0, "prism {px}px is empty");
            for y in 0..px {
                for x in 0..px {
                    let (a, m) = (at(&s, x, y), at(&s, px - 1 - x, y));
                    assert!(a[3].abs_diff(m[3]) <= 1, "prism {px}px not mirror symmetric at {x},{y}:\n{}", ascii(&s));
                }
            }
            let unit = px as f32 / tokens::PRISM_VIEWBOX;
            let probe = |gx: f32, gy: f32| at(&s, (gx * unit) as u32, (gy * unit) as u32)[3];
            assert!(probe(6.5, 16.0) >= 150, "left wall hole at {px}px:\n{}", ascii(&s));
            assert!(probe(25.5, 16.0) >= 150, "right wall hole at {px}px:\n{}", ascii(&s));
            assert!(probe(16.0, 3.0) >= 150, "top wall hole at {px}px:\n{}", ascii(&s));
            assert!(probe(16.0, 28.5) >= 150, "bottom wall hole at {px}px:\n{}", ascii(&s));
            assert!(probe(16.0, 19.5) >= 100, "V hole at {px}px:\n{}", ascii(&s));
            assert_eq!(probe(16.0, 8.5), 0, "cleavage cutout must stay open at {px}px");
            assert_eq!(probe(0.5, 0.5), 0);
            assert_eq!(checksum(&s), expect, "prism {px}px checksum drifted:\n{}", ascii(&s));
        }
    }

    #[test]
    fn prism_mark_composites_over_a_translucent_card_without_breaking_premul() {
        let mut s = Surface::new(40, 40);
        fill_round_rect(&mut s, Rect::new(0.0, 0.0, 40.0, 40.0), 6.0, tokens::HUD_CARD_BG);
        let mut p = Vec::new();
        poly(&mut p, tokens::PRISM_MONO_OUTER);
        poly(&mut p, tokens::PRISM_MONO_INNER);
        poly(&mut p, tokens::PRISM_MONO_V);
        fill_path(&mut s, &Xform { sx: 20.0 / 32.0, sy: 20.0 / 32.0, ox: 10.0, oy: 10.0 }, &p, CALCITE_50);
        assert_premul(&s, "prism over card");
    }
}
