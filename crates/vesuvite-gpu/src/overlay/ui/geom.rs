//! Layout geometry, output transforms, integer pixel rects, and hit-test maps.

use super::surface::OutputKey;
use super::tokens::REF_H;

/// Floating-point rectangle in pixel or reference coordinates.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Rect {
    pub x: f32,
    pub y: f32,
    pub w: f32,
    pub h: f32,
}

impl Rect {
    pub const fn new(x: f32, y: f32, w: f32, h: f32) -> Self {
        Self { x, y, w, h }
    }

    pub fn right(self) -> f32 {
        self.x + self.w
    }

    pub fn bottom(self) -> f32 {
        self.y + self.h
    }

    pub fn contains(self, x: f32, y: f32) -> bool {
        x >= self.x && x < self.right() && y >= self.y && y < self.bottom()
    }

    pub fn inset(self, d: f32) -> Self {
        self.inset_xy(d, d)
    }

    pub fn inset_xy(self, dx: f32, dy: f32) -> Self {
        Self {
            x: self.x + dx,
            y: self.y + dy,
            w: (self.w - 2.0 * dx).max(0.0),
            h: (self.h - 2.0 * dy).max(0.0),
        }
    }

    pub fn offset(self, dx: f32, dy: f32) -> Self {
        Self { x: self.x + dx, y: self.y + dy, ..self }
    }

    pub fn is_empty(self) -> bool {
        self.w <= 0.0 || self.h <= 0.0
    }

    pub fn union(self, other: Self) -> Self {
        if self.is_empty() {
            return other;
        }
        if other.is_empty() {
            return self;
        }
        let x0 = self.x.min(other.x);
        let y0 = self.y.min(other.y);
        let x1 = self.right().max(other.right());
        let y1 = self.bottom().max(other.bottom());
        Self { x: x0, y: y0, w: (x1 - x0).max(0.0), h: (y1 - y0).max(0.0) }
    }
}

/// Integer pixel rectangle used by the compositor for uploads and clear rects.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct IRect {
    pub x: i32,
    pub y: i32,
    pub w: u32,
    pub h: u32,
}

impl IRect {
    pub const fn new(x: i32, y: i32, w: u32, h: u32) -> Self {
        Self { x, y, w, h }
    }

    pub const fn right(self) -> i32 {
        self.x.saturating_add(self.w as i32)
    }

    pub const fn bottom(self) -> i32 {
        self.y.saturating_add(self.h as i32)
    }

    pub const fn is_empty(self) -> bool {
        self.w == 0 || self.h == 0
    }

    /// Clips this rectangle against [0..bounds_w, 0..bounds_h].
    pub fn clip(self, bounds_w: u32, bounds_h: u32) -> Option<Self> {
        let x0 = self.x.max(0);
        let y0 = self.y.max(0);
        let x1 = self.right().min(bounds_w as i32);
        let y1 = self.bottom().min(bounds_h as i32);
        if x1 <= x0 || y1 <= y0 {
            return None;
        }
        Some(Self { x: x0, y: y0, w: (x1 - x0) as u32, h: (y1 - y0) as u32 })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Anchor {
    TopLeft,
    TopRight,
    BottomLeft,
    BottomRight,
}

impl Anchor {
    pub const fn from_sides(right: bool, bottom: bool) -> Self {
        match (right, bottom) {
            (false, false) => Self::TopLeft,
            (true, false) => Self::TopRight,
            (false, true) => Self::BottomLeft,
            (true, true) => Self::BottomRight,
        }
    }
}

/// Affine scale-and-translate mapping reference units to pre-squeezed output pixels.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Xform {
    pub sx: f32,
    pub sy: f32,
    pub ox: f32,
    pub oy: f32,
}

impl Xform {
    pub const fn identity() -> Self {
        Self { sx: 1.0, sy: 1.0, ox: 0.0, oy: 0.0 }
    }

    /// Quantizes (out_h / REF_H) * user_scale to 1/8 steps clamped to [0.75, 4.0].
    pub fn quantize_scale(out_h: u32, user_scale: f32) -> f32 {
        (((out_h as f32 / REF_H) * user_scale * 8.0).round() / 8.0).clamp(0.75, 4.0)
    }

    /// Builds an output-space transform anchored to a corner for a box of reference size ref_size.
    pub fn for_output(out: OutputKey, user_scale: f32, anchor: Anchor, ref_size: (f32, f32)) -> Self {
        let k = Self::quantize_scale(out.height, user_scale);
        let sx = k * (out.squeeze.0 as f32 / 4096.0);
        let sy = k * (out.squeeze.1 as f32 / 4096.0);
        let (pw, ph) = (ref_size.0 * sx, ref_size.1 * sy);
        let (ox, oy) = match anchor {
            Anchor::TopLeft => (0.0, 0.0),
            Anchor::TopRight => ((out.width as f32 - pw).max(0.0), 0.0),
            Anchor::BottomLeft => (0.0, (out.height as f32 - ph).max(0.0)),
            Anchor::BottomRight => ((out.width as f32 - pw).max(0.0), (out.height as f32 - ph).max(0.0)),
        };
        Self { sx, sy, ox, oy }
    }

    /// Drops the screen origin so coordinates map into surface-local pixels.
    pub const fn local(self) -> Self {
        Self { sx: self.sx, sy: self.sy, ox: 0.0, oy: 0.0 }
    }

    pub fn translated(self, dx: f32, dy: f32) -> Self {
        Self { ox: self.ox + dx, oy: self.oy + dy, ..self }
    }

    pub fn pt(&self, x: f32, y: f32) -> (f32, f32) {
        (self.ox + x * self.sx, self.oy + y * self.sy)
    }

    pub fn len(&self, v: f32) -> f32 {
        v * self.sy
    }

    pub fn len_x(&self, v: f32) -> f32 {
        v * self.sx
    }

    pub fn len_y(&self, v: f32) -> f32 {
        v * self.sy
    }

    pub fn rect(&self, r: Rect) -> Rect {
        Rect { x: self.ox + r.x * self.sx, y: self.oy + r.y * self.sy, w: r.w * self.sx, h: r.h * self.sy }
    }
}

/// Output-space hit-test map where the last pushed region wins.
#[derive(Debug, Clone)]
pub struct HitMap<T: Copy> {
    pub items: Vec<(Rect, T)>,
}

impl<T: Copy> Default for HitMap<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T: Copy> HitMap<T> {
    pub const fn new() -> Self {
        Self { items: Vec::new() }
    }

    pub fn clear(&mut self) {
        self.items.clear();
    }

    pub fn push(&mut self, rect: Rect, target: T) {
        self.items.push((rect, target));
    }

    pub fn at(&self, x: f32, y: f32) -> Option<T> {
        self.items.iter().rev().find(|(r, _)| r.contains(x, y)).map(|&(_, t)| t)
    }

    pub fn is_empty(&self) -> bool {
        self.items.is_empty()
    }

    pub fn len(&self) -> usize {
        self.items.len()
    }
}
