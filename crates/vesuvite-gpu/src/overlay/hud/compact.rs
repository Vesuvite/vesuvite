//! Compact F9 HUD pill painter, plus the card layout, chrome and text helpers shared by the HUD painters.

use vesuvite_core::i18n;

use super::model::{HudLabels, HudSnapshot};
use crate::overlay::panels;
use crate::overlay::ui::geom::{Rect, Xform};
use crate::overlay::ui::shape::{self, PathCmd};
use crate::overlay::ui::surface::{Frame, OutputKey, Surface};
use crate::overlay::ui::text;
use crate::overlay::ui::tokens::{
    CALCITE_50, CALCITE_300, CALCITE_700, HUD_PILL, HUD_PILL_BG, OXIDE_400, PRISM_MONO_INNER, PRISM_MONO_OUTER,
    PRISM_MONO_V, PRISM_VIEWBOX, QUARTZ_300, RADIUS_MD, RIM_14, Rgba, SHADOW_HUD, Shadow, TypeStyle, VES_300,
};

const MARGIN: f32 = 24.0;
const SHADOW_PAD: f32 = 18.0;
const HEIGHT: f32 = 40.0;
const PRISM: f32 = 14.0;
const TEXT_X: f32 = 38.0;
const TEXT_BASE: f32 = 25.0;
const RIGHT_PAD: f32 = 14.0;
const DOT: f32 = 6.0;
const DOT_GAP: f32 = 10.0;
const CAP_RATIO: f32 = 0.36;

/// Reference-to-pixel scale factors of an output, with the squeeze folded in.
#[derive(Debug, Clone, Copy)]
pub(super) struct Scale {
    pub sx: f32,
    pub sy: f32,
}

impl Scale {
    pub(super) fn of(out: OutputKey) -> Self {
        let k = Xform::quantize_scale(out.height, panels::scale());
        Self { sx: k * out.squeeze.0 as f32 / 4096.0, sy: k * out.squeeze.1 as f32 / 4096.0 }
    }

    pub(super) fn measure(self, style: &TypeStyle, s: &str) -> f32 {
        text::measure(style, self.sy, s)
    }

    pub(super) fn hair(self) -> f32 {
        self.sy.round().max(1.0)
    }
}

/// A placed HUD box: its surface origin and size on the output, and the box inside the shadow padding.
#[derive(Debug)]
pub(super) struct Card {
    pub sc: Scale,
    pub at: (i32, i32),
    pub size: (u32, u32),
    pub body: Rect,
    #[cfg(test)]
    pub runs: Vec<Rect>,
}

impl Card {
    pub(super) fn new(sc: Scale, out: OutputKey, (right, bottom): (bool, bool), w: f32, h: f32) -> Self {
        let (bw, bh) = ((w * sc.sx).round(), (h * sc.sy).round());
        let (mx, my) = ((MARGIN * sc.sx).round(), (MARGIN * sc.sy).round());
        let (pl, pt) = ((SHADOW_PAD * sc.sx).ceil(), (SHADOW_PAD * sc.sy).ceil());
        let pb = ((SHADOW_PAD + SHADOW_HUD.dy) * sc.sy).ceil();
        let bx = if right { out.width as f32 - mx - bw } else { mx };
        let by = if bottom { out.height as f32 - my - bh } else { my };
        Self {
            sc,
            at: ((bx - pl) as i32, (by - pt) as i32),
            size: ((bw + 2.0 * pl) as u32, (bh + pt + pb) as u32),
            body: Rect::new(pl, pt, bw, bh),
            #[cfg(test)]
            runs: Vec::new(),
        }
    }

    pub(super) fn x(&self, v: f32) -> f32 {
        self.body.x + v * self.sc.sx
    }

    pub(super) fn y(&self, v: f32) -> f32 {
        self.body.y + v * self.sc.sy
    }

    /// A reference rectangle snapped to whole pixels, at least one pixel thick when non-empty.
    pub(super) fn rect(&self, x: f32, y: f32, w: f32, h: f32) -> Rect {
        if w <= 0.0 || h <= 0.0 {
            return Rect::default();
        }
        let (x0, y0) = (self.x(x).round(), self.y(y).round());
        let (x1, y1) = (self.x(x + w).round().max(x0 + 1.0), self.y(y + h).round().max(y0 + 1.0));
        Rect::new(x0, y0, x1 - x0, y1 - y0)
    }

    /// The baseline that centers a cap-height line of this style in the reference row.
    pub(super) fn mid_baseline(&self, y: f32, h: f32, style: &TypeStyle) -> f32 {
        (self.y(y + h * 0.5) + CAP_RATIO * style.px * self.sc.sy).round()
    }

    pub(super) fn begin(&self, out: OutputKey, f: &mut Frame) {
        f.output = out;
        f.at = self.at;
        f.surface.reset(self.size.0, self.size.1);
    }

    /// Shadow outside the box, then the translucent fill and the inner rim.
    pub(super) fn chrome(&self, s: &mut Surface, fill: Rgba, rim: Rgba) {
        let radius = RADIUS_MD * self.sc.sy;
        let shadow = Shadow {
            color: SHADOW_HUD.color,
            dy: SHADOW_HUD.dy * self.sc.sy,
            blur: SHADOW_HUD.blur * self.sc.sy,
        };
        shape::drop_shadow(s, self.body, radius, shadow);
        erase_inside(s, self.body, radius);
        shape::fill_round_rect(s, self.body, radius, fill);
        shape::stroke_round_rect(s, self.body, radius, self.sc.hair(), rim);
    }

    /// Draws one run and returns its advance in pixels.
    pub(super) fn put(&mut self, s: &mut Surface, x: f32, baseline: f32, style: &TypeStyle, c: Rgba, t: &str) -> f32 {
        let w = text::draw(s, x, baseline, style, self.sc.sy, c, t);
        #[cfg(test)]
        {
            let px = style.px * self.sc.sy;
            self.runs.push(Rect::new(x, baseline - px * 0.8, w, px));
        }
        w
    }

    pub(super) fn put_right(&mut self, s: &mut Surface, right: f32, baseline: f32, style: &TypeStyle, c: Rgba, t: &str) -> f32 {
        let w = self.sc.measure(style, t);
        self.put(s, right - w, baseline, style, c, t)
    }

    /// Draws consecutive colored runs and returns their total advance.
    pub(super) fn line(&mut self, s: &mut Surface, x: f32, baseline: f32, style: &TypeStyle, parts: &[(String, Rgba)]) -> f32 {
        let mut pen = x;
        for (t, c) in parts {
            pen += self.put(s, pen, baseline, style, *c, t);
        }
        pen - x
    }

    /// A filled disc of the given reference diameter whose top-left is at (x, y).
    pub(super) fn dot(&self, s: &mut Surface, x: f32, y: f32, d: f32, c: Rgba) {
        shape::fill_disc(s, self.x(x + d * 0.5), self.y(y + d * 0.5), d * 0.5 * self.sc.sy, c);
    }

    /// The monochrome prism mark of the given reference size with its top-left at (x, y).
    pub(super) fn prism(&self, s: &mut Surface, x: f32, y: f32, size: f32, c: Rgba) {
        let xf = Xform {
            sx: self.sc.sx * size / PRISM_VIEWBOX,
            sy: self.sc.sy * size / PRISM_VIEWBOX,
            ox: self.x(x),
            oy: self.y(y),
        };
        let mut path = Vec::with_capacity(PRISM_MONO_OUTER.len() + PRISM_MONO_INNER.len() + PRISM_MONO_V.len() + 3);
        for ring in [PRISM_MONO_OUTER, PRISM_MONO_INNER, PRISM_MONO_V] {
            for (i, &(px, py)) in ring.iter().enumerate() {
                path.push(if i == 0 { PathCmd::Move(px, py) } else { PathCmd::Line(px, py) });
            }
            path.push(PathCmd::Close);
        }
        shape::fill_path(s, &xf, &path, c);
    }
}

/// Coverage of a rounded box at a pixel center, 0 outside and 1 inside.
pub(super) fn coverage(px: f32, py: f32, r: Rect, radius: f32) -> f32 {
    let (hx, hy) = (r.w * 0.5, r.h * 0.5);
    let rad = radius.clamp(0.0, hx.min(hy));
    let dx = (px - (r.x + hx)).abs() - (hx - rad);
    let dy = (py - (r.y + hy)).abs() - (hy - rad);
    let d = dx.max(0.0).hypot(dy.max(0.0)) + dx.max(dy).min(0.0) - rad;
    (0.5 - d).clamp(0.0, 1.0)
}

/// Clears the shadow under the box so the translucent fill blends with the game, not the shadow.
fn erase_inside(s: &mut Surface, r: Rect, radius: f32) {
    let (x0, y0) = ((r.x.floor() as i32 - 1).max(0), (r.y.floor() as i32 - 1).max(0));
    let (x1, y1) = ((r.right().ceil() as i32 + 1).min(s.w as i32), (r.bottom().ceil() as i32 + 1).min(s.h as i32));
    for y in y0..y1 {
        for x in x0..x1 {
            let cov = coverage(x as f32 + 0.5, y as f32 + 0.5, r, radius);
            if cov > 0.0 {
                let idx = y as usize * s.w as usize + x as usize;
                let keep = 1.0 - cov;
                s.px[idx] = s.px[idx].map(|v| (f32::from(v) * keep).round() as u8);
            }
        }
    }
}

/// The token fill with its alpha scaled by the panel opacity option, where the default 50 % keeps the token alpha.
pub(super) fn tinted(token: Rgba) -> Rgba {
    token.scale_alpha(panels::opacity() * 2.0)
}

pub(super) fn gb(bytes: u64) -> f64 {
    bytes as f64 / (1u64 << 30) as f64
}

/// A value for display: non-finite becomes 0 and the rest is clamped to 0..=max.
pub(super) fn finite(v: f32, max: f32) -> f32 {
    if v.is_finite() { v.clamp(0.0, max) } else { 0.0 }
}

fn sep() -> (String, Rgba) {
    (" · ".to_owned(), CALCITE_700)
}

fn pieces(fps: &str, fg: Option<&str>, ms: &str, vram: &str, detail: bool) -> Vec<(String, Rgba)> {
    // Two rates side by side are never both called FPS: the title's frames, and the pictures on the screen.
    let word = i18n::text(if fg.is_some() { "hud.rendered" } else { "hud.fps" });
    let mut v = vec![(format!("{fps} {word}"), VES_300)];
    if let Some(fg) = fg {
        v.push(sep());
        v.push((format!("{fg} {}", i18n::text("hud.presented")), QUARTZ_300));
    }
    if detail {
        v.push(sep());
        v.push((format!("{ms} ms"), CALCITE_50));
        v.push(sep());
        v.push((format!("{vram} GB VRAM"), CALCITE_300));
    }
    v
}

pub(super) fn paint(s: &HudSnapshot, _l: &HudLabels, out: OutputKey, f: &mut Frame) {
    build(s, out, f);
}

fn build(s: &HudSnapshot, out: OutputKey, f: &mut Frame) -> Card {
    let sc = Scale::of(out);
    let fg = s.screen_fps.map(|v| format!("{:.0}", finite(v, 999.0)));
    let fps = format!("{:.0}", finite(s.fps, 999.0));
    let ms = format!("{:.1}", finite(s.frame_ms, 99.9));
    let vram = format!("{:.1}", finite(gb(s.vram_used) as f32, 99.9));
    let parts = pieces(&fps, fg.as_deref(), &ms, &vram, s.small_detail);
    let widest = pieces("000", fg.as_ref().map(|_| "000"), "00.0", "00.0", s.small_detail);
    let template: String = widest.iter().map(|(t, _)| t.as_str()).collect();
    let recording = s.recording_ms.is_some();
    let mut width = TEXT_X + sc.measure(&HUD_PILL, &template) / sc.sx + RIGHT_PAD;
    if recording {
        width += DOT_GAP + DOT;
    }
    let mut card = Card::new(sc, out, panels::sides(), width.ceil(), HEIGHT);
    card.begin(out, f);
    card.chrome(&mut f.surface, tinted(HUD_PILL_BG), RIM_14);
    card.prism(&mut f.surface, 14.0, 13.0, PRISM, VES_300);
    let base = card.y(TEXT_BASE).round();
    let x = card.x(TEXT_X);
    card.line(&mut f.surface, x, base, &HUD_PILL, &parts);
    if recording {
        card.dot(&mut f.surface, width.ceil() - RIGHT_PAD - DOT, (HEIGHT - DOT) * 0.5, DOT, OXIDE_400);
    }
    card
}

#[cfg(test)]
mod tests {
    use super::super::detailed::sample;
    use super::*;

    const OUT: OutputKey = OutputKey { width: 1920, height: 1080, squeeze: (4096, 4096) };

    fn size_of(s: &HudSnapshot, out: OutputKey) -> (u32, u32) {
        let mut f = Frame::default();
        build(s, out, &mut f);
        (f.surface.w, f.surface.h)
    }

    #[test]
    fn pill_width_does_not_jitter_with_values() {
        let mut a = sample();
        let mut b = sample();
        a.fps = 7.0;
        a.frame_ms = 3.2;
        a.vram_used = 1 << 30;
        b.fps = 987.0;
        b.frame_ms = 88.8;
        b.vram_used = 88 << 30;
        assert_eq!(size_of(&a, OUT), size_of(&b, OUT));
    }

    #[test]
    fn pill_grows_for_frame_gen_and_recording_only() {
        let mut plain = sample();
        plain.screen_fps = None;
        plain.recording_ms = None;
        let mut fg = plain.clone();
        fg.screen_fps = Some(188.0);
        let mut rec = plain.clone();
        rec.recording_ms = Some(1000);
        let base = size_of(&plain, OUT).0;
        assert!(size_of(&fg, OUT).0 > base);
        assert!(size_of(&rec, OUT).0 > base);
    }

    #[test]
    fn small_detail_off_shows_fps_only() {
        let mut full = sample();
        full.small_detail = true;
        let mut lean = full.clone();
        lean.small_detail = false;
        assert!(size_of(&lean, OUT).0 < size_of(&full, OUT).0);
    }

    #[test]
    fn worst_case_text_stays_inside_the_pill() {
        let mut s = sample();
        s.fps = 12345.0;
        s.frame_ms = 4321.0;
        s.screen_fps = Some(99999.0);
        s.vram_used = 500 << 30;
        let mut f = Frame::default();
        let card = build(&s, OUT, &mut f);
        let limit = card.body.right() - RIGHT_PAD * card.sc.sx + 0.5;
        assert!(!card.runs.is_empty());
        for r in &card.runs {
            assert!(r.x >= card.body.x + TEXT_X * card.sc.sx - 0.5, "{r:?}");
            assert!(r.right() <= limit, "{r:?} past {limit}");
            assert!(r.y >= card.body.y && r.bottom() <= card.body.bottom(), "{r:?}");
        }
    }

    #[test]
    fn recording_dot_sits_right_of_the_text() {
        let mut s = sample();
        s.recording_ms = Some(5000);
        let mut f = Frame::default();
        let card = build(&s, OUT, &mut f);
        let text_end = card.runs.iter().map(|r| r.right()).fold(0.0, f32::max);
        let dot_x = card.x(width_of(&f, &card) - RIGHT_PAD - DOT * 0.5).round() as usize;
        let dot_y = card.y(HEIGHT * 0.5).round() as usize;
        assert!(dot_x as f32 > text_end);
        let p = f.surface.px[dot_y * f.surface.w as usize + dot_x];
        assert_eq!(p, OXIDE_400.premul());
    }

    fn width_of(f: &Frame, card: &Card) -> f32 {
        (f.surface.w as f32 - 2.0 * card.body.x) / card.sc.sx
    }

    #[test]
    fn card_anchors_each_corner_inside_the_output() {
        let sc = Scale::of(OUT);
        for (right, bottom) in [(false, false), (true, false), (false, true), (true, true)] {
            let c = Card::new(sc, OUT, (right, bottom), 308.0, 40.0);
            let (bx, by) = (c.at.0 as f32 + c.body.x, c.at.1 as f32 + c.body.y);
            let margin = (MARGIN * sc.sx).round();
            if right {
                assert_eq!(bx + c.body.w, OUT.width as f32 - margin);
            } else {
                assert_eq!(bx, margin);
            }
            if bottom {
                assert_eq!(by + c.body.h, OUT.height as f32 - margin);
            } else {
                assert_eq!(by, margin);
            }
            assert!(c.at.0 >= 0 && c.at.1 >= 0);
            assert!(c.at.0 + c.size.0 as i32 <= OUT.width as i32);
            assert!(c.at.1 + c.size.1 as i32 <= OUT.height as i32);
        }
    }

    #[test]
    fn shadow_is_cleared_under_the_translucent_fill() {
        let mut s = sample();
        s.recording_ms = None;
        let mut f = Frame::default();
        let card = build(&s, OUT, &mut f);
        let mid = (card.y(HEIGHT * 0.5) as usize) * f.surface.w as usize + (card.x(TEXT_X - 6.0)) as usize;
        assert_eq!(f.surface.px[mid][3], tinted(HUD_PILL_BG).0[3]);
        let outside = (card.body.y as usize - 2) * f.surface.w as usize + card.x(TEXT_X) as usize;
        assert!(f.surface.px[outside][3] > 0);
        assert!(f.surface.px.iter().all(|p| p[0] <= p[3] && p[1] <= p[3] && p[2] <= p[3]));
    }
}
