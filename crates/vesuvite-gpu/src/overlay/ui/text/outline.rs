//! Pure-Rust quadratic Bezier flattener and analytic signed-area coverage rasterizer.

use std::sync::OnceLock;

use super::font_data::UNITS_PER_EM;

const FLAT_TOL_PX: f32 = 0.2;
const MAX_SUBDIV: f32 = 64.0;
const MAX_GLYPH_DIM: usize = 2048;

#[derive(Debug, Clone, Copy, Default)]
pub struct GlyphBounds {
    pub left: i16,
    pub top: i16,
    pub width: u16,
    pub height: u16,
}

#[derive(Default)]
pub struct Rasterizer {
    scratch: Vec<f32>,
}

impl Rasterizer {
    pub fn new() -> Self {
        Self { scratch: Vec::with_capacity(64 * 64) }
    }

    pub fn measure_bounds(&self, blob: &[u8], px: f32, sub_x: f32) -> Option<GlyphBounds> {
        if blob.is_empty() {
            return None;
        }
        let scale = px / f32::from(UNITS_PER_EM);
        let mut min_x = f32::INFINITY;
        let mut min_y = f32::INFINITY;
        let mut max_x = f32::NEG_INFINITY;
        let mut max_y = f32::NEG_INFINITY;
        let mut any = false;

        let mut dec = Decoder::new(blob);
        let mut cx = 0i32;
        let mut cy = 0i32;
        while let Some(op) = dec.next_byte() {
            match op {
                b'M' | b'L' => {
                    cx += dec.read_delta();
                    cy += dec.read_delta();
                    let sx = cx as f32 * scale + sub_x;
                    let sy = -(cy as f32) * scale;
                    min_x = min_x.min(sx);
                    max_x = max_x.max(sx);
                    min_y = min_y.min(sy);
                    max_y = max_y.max(sy);
                    any = true;
                }
                b'H' => {
                    cx += dec.read_delta();
                    let sx = cx as f32 * scale + sub_x;
                    let sy = -(cy as f32) * scale;
                    min_x = min_x.min(sx);
                    max_x = max_x.max(sx);
                    min_y = min_y.min(sy);
                    max_y = max_y.max(sy);
                    any = true;
                }
                b'V' => {
                    cy += dec.read_delta();
                    let sx = cx as f32 * scale + sub_x;
                    let sy = -(cy as f32) * scale;
                    min_x = min_x.min(sx);
                    max_x = max_x.max(sx);
                    min_y = min_y.min(sy);
                    max_y = max_y.max(sy);
                    any = true;
                }
                b'Q' => {
                    let cpx = cx + dec.read_delta();
                    let cpy = cy + dec.read_delta();
                    let ex = cpx + dec.read_delta();
                    let ey = cpy + dec.read_delta();
                    let scx = cpx as f32 * scale + sub_x;
                    let scy = -(cpy as f32) * scale;
                    let sex = ex as f32 * scale + sub_x;
                    let sey = -(ey as f32) * scale;
                    min_x = min_x.min(scx).min(sex);
                    max_x = max_x.max(scx).max(sex);
                    min_y = min_y.min(scy).min(sey);
                    max_y = max_y.max(scy).max(sey);
                    cx = ex;
                    cy = ey;
                    any = true;
                }
                _ => break,
            }
        }

        if !any || !min_x.is_finite() || !min_y.is_finite() {
            return None;
        }
        let x0 = min_x.floor() as i32;
        let y0 = min_y.floor() as i32;
        let x1 = max_x.ceil() as i32;
        let y1 = max_y.ceil() as i32;
        let w = (x1 - x0).max(0) as usize;
        let h = (y1 - y0).max(0) as usize;
        if w == 0 || h == 0 || w > MAX_GLYPH_DIM || h > MAX_GLYPH_DIM {
            return None;
        }
        Some(GlyphBounds {
            left: x0.clamp(i32::from(i16::MIN), i32::from(i16::MAX)) as i16,
            top: y0.clamp(i32::from(i16::MIN), i32::from(i16::MAX)) as i16,
            width: w as u16,
            height: h as u16,
        })
    }

    pub fn rasterize_into(&mut self, blob: &[u8], px: f32, sub_x: f32, bounds: GlyphBounds, out: &mut Vec<u8>) {
        let width = usize::from(bounds.width);
        let height = usize::from(bounds.height);
        if width == 0 || height == 0 {
            return;
        }
        let stride = width + 1;
        let need = stride * height;
        if self.scratch.len() < need {
            self.scratch.resize(need, 0.0);
        }
        self.scratch[..need].fill(0.0);

        let scale = px / f32::from(UNITS_PER_EM);
        let ox = sub_x - f32::from(bounds.left);
        let oy = -f32::from(bounds.top);

        let mut dec = Decoder::new(blob);
        let mut cx = 0i32;
        let mut cy = 0i32;
        let mut cur_x = 0.0f32;
        let mut cur_y = 0.0f32;
        let mut start_x = 0.0f32;
        let mut start_y = 0.0f32;
        let mut contour_open = false;

        while let Some(op) = dec.next_byte() {
            match op {
                b'M' => {
                    if contour_open && (cur_x != start_x || cur_y != start_y) {
                        add_line(&mut self.scratch, width, height, cur_x, cur_y, start_x, start_y);
                    }
                    cx += dec.read_delta();
                    cy += dec.read_delta();
                    cur_x = cx as f32 * scale + ox;
                    cur_y = -(cy as f32) * scale + oy;
                    start_x = cur_x;
                    start_y = cur_y;
                    contour_open = true;
                }
                b'L' => {
                    cx += dec.read_delta();
                    cy += dec.read_delta();
                    let nx = cx as f32 * scale + ox;
                    let ny = -(cy as f32) * scale + oy;
                    add_line(&mut self.scratch, width, height, cur_x, cur_y, nx, ny);
                    cur_x = nx;
                    cur_y = ny;
                }
                b'H' => {
                    cx += dec.read_delta();
                    let nx = cx as f32 * scale + ox;
                    add_line(&mut self.scratch, width, height, cur_x, cur_y, nx, cur_y);
                    cur_x = nx;
                }
                b'V' => {
                    cy += dec.read_delta();
                    let ny = -(cy as f32) * scale + oy;
                    add_line(&mut self.scratch, width, height, cur_x, cur_y, cur_x, ny);
                    cur_y = ny;
                }
                b'Q' => {
                    let cpx = cx + dec.read_delta();
                    let cpy = cy + dec.read_delta();
                    let ex = cpx + dec.read_delta();
                    let ey = cpy + dec.read_delta();
                    let p1x = cpx as f32 * scale + ox;
                    let p1y = -(cpy as f32) * scale + oy;
                    let p2x = ex as f32 * scale + ox;
                    let p2y = -(ey as f32) * scale + oy;
                    add_quad(&mut self.scratch, width, height, cur_x, cur_y, p1x, p1y, p2x, p2y);
                    cx = ex;
                    cy = ey;
                    cur_x = p2x;
                    cur_y = p2y;
                }
                _ => break,
            }
        }

        if contour_open && (cur_x != start_x || cur_y != start_y) {
            add_line(&mut self.scratch, width, height, cur_x, cur_y, start_x, start_y);
        }

        let lut = gamma_lut();
        for y in 0..height {
            let row = &self.scratch[y * stride..y * stride + width];
            let mut acc = 0.0f32;
            for &delta in row {
                acc += delta;
                let cov = acc.abs().min(1.0);
                let idx = (cov * 255.0 + 0.5) as usize;
                out.push(lut[idx.min(255)]);
            }
        }
    }
}

fn gamma_lut() -> &'static [u8; 256] {
    static LUT: OnceLock<[u8; 256]> = OnceLock::new();
    LUT.get_or_init(|| {
        let mut table = [0u8; 256];
        for (i, slot) in table.iter_mut().enumerate() {
            let c = i as f32 / 255.0;
            *slot = (c.powf(0.9) * 255.0).round().clamp(0.0, 255.0) as u8;
        }
        table
    })
}

#[allow(clippy::too_many_arguments)]
fn add_quad(
    scratch: &mut [f32],
    width: usize,
    height: usize,
    x0: f32,
    y0: f32,
    x1: f32,
    y1: f32,
    x2: f32,
    y2: f32,
) {
    let ddx = 0.25 * (x0 - 2.0 * x1 + x2);
    let ddy = 0.25 * (y0 - 2.0 * y1 + y2);
    let err = ddx.hypot(ddy);
    let steps = (err / FLAT_TOL_PX).sqrt().ceil().clamp(1.0, MAX_SUBDIV) as usize;
    if steps == 1 {
        add_line(scratch, width, height, x0, y0, x2, y2);
        return;
    }
    let inv = 1.0 / steps as f32;
    let mut px = x0;
    let mut py = y0;
    for i in 1..steps {
        let t = i as f32 * inv;
        let mt = 1.0 - t;
        let nx = mt * mt * x0 + 2.0 * mt * t * x1 + t * t * x2;
        let ny = mt * mt * y0 + 2.0 * mt * t * y1 + t * t * y2;
        add_line(scratch, width, height, px, py, nx, ny);
        px = nx;
        py = ny;
    }
    add_line(scratch, width, height, px, py, x2, y2);
}

fn add_line(scratch: &mut [f32], width: usize, height: usize, x0: f32, y0: f32, x1: f32, y1: f32) {
    if y0 == y1 {
        return;
    }
    let (dir, x0, y0, x1, y1) = if y0 < y1 {
        (1.0f32, x0, y0, x1, y1)
    } else {
        (-1.0f32, x1, y1, x0, y0)
    };
    let hf = height as f32;
    if y1 <= 0.0 || y0 >= hf {
        return;
    }
    let wf = width as f32;
    let stride = width + 1;
    let dxdy = (x1 - x0) / (y1 - y0);
    let y_start = y0.max(0.0);
    let y_end = y1.min(hf);
    let row_start = y_start.floor() as usize;
    let row_end = (y_end.ceil() as usize).min(height);

    for y in row_start..row_end {
        let yf = y as f32;
        let sy0 = y_start.max(yf);
        let sy1 = y_end.min(yf + 1.0);
        let dy = sy1 - sy0;
        if dy <= 0.0 {
            continue;
        }
        let sx0 = x0 + (sy0 - y0) * dxdy;
        let sx1 = x0 + (sy1 - y0) * dxdy;
        let (lx, rx) = if sx0 <= sx1 { (sx0, sx1) } else { (sx1, sx0) };
        let row = &mut scratch[y * stride..(y + 1) * stride];

        if rx <= 0.0 {
            row[0] += dir * dy;
            continue;
        }
        if lx >= wf {
            continue;
        }

        let col0 = lx.max(0.0).floor() as usize;
        let col1 = (rx.min(wf).ceil() as usize).min(width);
        if lx >= 0.0 && rx <= wf && col1 <= col0 + 1 && col0 < width {
            let xm = 0.5 * (lx + rx) - col0 as f32;
            row[col0] += dir * dy * (1.0 - xm);
            row[col0 + 1] += dir * dy * xm;
            continue;
        }

        let span = rx - lx;
        if span <= 1e-6 {
            let ix = lx.floor() as i32;
            if ix < 0 {
                row[0] += dir * dy;
            } else if (ix as usize) < width {
                let u = ix as usize;
                let xm = (0.5 * (lx + rx) - ix as f32).clamp(0.0, 1.0);
                row[u] += dir * dy * (1.0 - xm);
                row[u + 1] += dir * dy * xm;
            }
            continue;
        }

        let dydx = dy / span;
        if lx < 0.0 {
            row[0] += dir * (0.0 - lx) * dydx;
        }
        for ix in col0..col1 {
            let cx0 = lx.max(ix as f32);
            let cx1 = rx.min((ix + 1) as f32);
            let sub_dx = cx1 - cx0;
            if sub_dx <= 0.0 {
                continue;
            }
            let sub_dy = sub_dx * dydx;
            let xm = 0.5 * (cx0 + cx1) - ix as f32;
            row[ix] += dir * sub_dy * (1.0 - xm);
            row[ix + 1] += dir * sub_dy * xm;
        }
    }
}

struct Decoder<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> Decoder<'a> {
    #[inline]
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    #[inline]
    fn next_byte(&mut self) -> Option<u8> {
        let &b = self.data.get(self.pos)?;
        self.pos += 1;
        Some(b)
    }

    #[inline]
    fn read_delta(&mut self) -> i32 {
        let Some(b0) = self.next_byte() else {
            return 0;
        };
        let c0 = unmap_code(b0);
        if c0 < 64 {
            return c0 - 32;
        }
        let Some(b1) = self.next_byte() else {
            return 0;
        };
        (c0 - 64) * 90 + unmap_code(b1) - 1152
    }
}

#[inline]
fn unmap_code(b: u8) -> i32 {
    if b >= b']' {
        i32::from(b - 37)
    } else if b >= b'0' {
        i32::from(b - 36)
    } else {
        i32::from(b - 35)
    }
}
