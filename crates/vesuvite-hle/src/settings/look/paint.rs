use std::ops::Range;

use vesuvite_gpu::overlay::panels;
use vesuvite_gpu::overlay::ui::geom::{Anchor, HitMap, Rect, Xform};
use vesuvite_gpu::overlay::ui::shape::{self, PathCmd};
use vesuvite_gpu::overlay::ui::surface::{Frame, OutputKey, Surface};
use vesuvite_gpu::overlay::ui::tokens::{self as tk, Rgba, Shadow, TypeStyle};
use vesuvite_gpu::overlay::ui::{png, text};

use super::*;

const MARGIN: f32 = 24.0;
const PAD: f32 = 24.0;
const EDGE: f32 = 20.0;
const RIGHT: f32 = DOCK_W - EDGE;
const HEADER_H: f32 = 52.0;
const TABS_RULE: f32 = 92.0;
const LIST_BOTTOM: f32 = LIST_TOP + DOCK_LIST_H;
const STATUS_TOP: f32 = 560.0;
const FOOT_TOP: f32 = 592.0;
const ROW_X: f32 = 8.0;
const ROW_W: f32 = DOCK_W - 20.0;
const SCROLLBAR_X: f32 = DOCK_W - 6.0;
const CLOSE_X: f32 = DOCK_W - EDGE - 20.0;
const OPTION_H: f32 = 32.0;
const DROPDOWN_W: f32 = 260.0;
const VALUE_CAP: f32 = 190.0;
const HELP_SCALE_CAP: f32 = 1.15;
const NOTE_ROWS: usize = 2;
const TAB_CHIP_PAD_X: f32 = 9.0;
const TAB_GAP: f32 = 6.0;
const TAB_KEYCAP_GAP: f32 = 8.0;

/// The help notes the dock has room to paint, as (left, right) pairs, in priority order.
pub(super) fn painted_notes(notes: &[String]) -> Vec<(&str, &str)> {
    notes
        .iter()
        .filter_map(|raw| {
            let pair = match raw.split_once('\t') {
                Some((l, r)) => (l.trim(), r.trim()),
                None => ("", raw.trim()),
            };
            (!pair.0.is_empty() || !pair.1.is_empty()).then_some(pair)
        })
        .take(NOTE_ROWS)
        .collect()
}

/// Paints the F10 dock for `v` into `f` (premultiplied, with its shadow padding) and the clickable regions into `hits` in output pixels.
pub(super) fn paint(v: &View, out: OutputKey, f: &mut Frame, hits: &mut HitMap<DockHit>) {
    paint_with_scale(v, out, panels::scale(), f, hits);
}

fn paint_with_scale(
    v: &View,
    out: OutputKey,
    scale: f32,
    f: &mut Frame,
    hits: &mut HitMap<DockHit>,
) {
    hits.clear();
    f.output = out;
    f.at = (0, 0);
    if out.width < 64 || out.height < 36 {
        f.surface.reset(0, 0);
        return;
    }
    let base = Xform::for_output(out, scale, Anchor::TopRight, (DOCK_W, DOCK_H));
    let max_fit_x = (out.width as f32) / (DOCK_W * base.sx).max(1.0);
    let max_fit_y = (out.height as f32) / (DOCK_H * base.sy).max(1.0);
    let fit = max_fit_x.min(max_fit_y).min(1.0);
    let sx = base.sx * fit;
    let sy = base.sy * fit;
    let (ref_w, ref_h) = (out.width as f32 / sx, out.height as f32 / sy);
    let left = (ref_w - MARGIN - DOCK_W).max(0.0);
    let top = DOCK_TOP.min(ref_h - DOCK_H).max(0.0);
    let (pad_x, pad_y) = ((PAD * sx).ceil(), (PAD * sy).ceil());
    let (dock_x, dock_y) = (left * sx, top * sy);
    let at = (
        (dock_x - pad_x).floor() as i32,
        (dock_y - pad_y).floor() as i32,
    );
    let size = (
        (DOCK_W * sx + 2.0 * pad_x).ceil() as u32 + 1,
        (DOCK_H * sy + 2.0 * pad_y).ceil() as u32 + 1,
    );
    f.at = at;
    f.surface.reset(size.0, size.1);
    let xf = Xform {
        sx,
        sy,
        ox: dock_x - at.0 as f32,
        oy: dock_y - at.1 as f32,
    };
    let mut c = Ctx {
        s: &mut f.surface,
        xf,
        at,
        hits,
    };
    let ts = if v.text > 0.0 { v.text } else { 1.0 };
    c.shell(v);
    c.header(v);
    c.tabs(v);
    let picked_y = c.list(v, ts);
    c.help(v);
    c.status_strip(v);
    c.footer(v);
    if v.choosing.is_some() && !v.options.is_empty() {
        c.dropdown(v, picked_y, ts);
    }
    if v.ask_reset {
        c.modal(v);
    }
}

/// The dock at `w` x `h` placed into a full-output straight-alpha RGBA picture.
#[allow(dead_code)]
pub(super) fn paint_rgba(v: &View, w: u32, h: u32) -> (u32, u32, Vec<[u8; 4]>) {
    let out = OutputKey {
        width: w,
        height: h,
        squeeze: (4096, 4096),
    };
    let mut frame = Frame::default();
    let mut hits = HitMap::new();
    paint(v, out, &mut frame, &mut hits);
    let mut px = vec![[0u8; 4]; (w as usize) * (h as usize)];
    png::composite_over(&mut px, w, &frame.surface, frame.at);
    for p in &mut px {
        let a = u32::from(p[3]);
        if a > 0 && a < 255 {
            for ch in &mut p[..3] {
                *ch = ((u32::from(*ch) * 255 + a / 2) / a).min(255) as u8;
            }
        }
    }
    (w, h, px)
}

struct Ctx<'a> {
    s: &'a mut Surface,
    xf: Xform,
    at: (i32, i32),
    hits: &'a mut HitMap<DockHit>,
}

fn base_of(cy: f32, st: &TypeStyle, sc: f32) -> f32 {
    cy + 0.36 * st.px * sc
}

fn round_box(px: f32, py: f32, r: Rect, radius: f32) -> f32 {
    let (hx, hy) = (r.w * 0.5, r.h * 0.5);
    let rad = radius.clamp(0.0, hx.min(hy));
    let dx = (px - (r.x + hx)).abs() - (hx - rad);
    let dy = (py - (r.y + hy)).abs() - (hy - rad);
    (dx.max(0.0).powi(2) + dy.max(0.0).powi(2)).sqrt() + dx.max(dy).min(0.0) - rad
}

fn key_label(v: &View, key: char) -> String {
    match key {
        'T' if !v.tab_keys[0].is_empty() && !v.tab_keys[1].is_empty() => {
            format!("{}/{}", v.tab_keys[0], v.tab_keys[1])
        }
        'T' => (if v.pad { "LB/RB" } else { "Q/E" }).to_owned(),
        'A' if !v.pad => "Enter".to_owned(),
        'B' if !v.pad => "Esc".to_owned(),
        'X' if !v.pad => "Space".to_owned(),
        'Y' if !v.pad => "F".to_owned(),
        other => other.to_string(),
    }
}

fn tab_key_labels(v: &View) -> (String, String) {
    if v.tab_keys[0].is_empty() || v.tab_keys[1].is_empty() {
        let (a, b) = if v.pad { ("LB", "RB") } else { ("Q", "E") };
        (a.to_owned(), b.to_owned())
    } else {
        (v.tab_keys[0].clone(), v.tab_keys[1].clone())
    }
}

fn tone(kind: NoteKind) -> (Rgba, Rgba, Rgba) {
    match kind {
        NoteKind::Error => (tk::OXIDE_900, tk::OXIDE_400, tk::OXIDE_300),
        NoteKind::Warn => (tk::MAGMA_900, tk::MAGMA_500, tk::MAGMA_300),
        NoteKind::Ok => (tk::VES_900, tk::VES_500, tk::VES_300),
        NoteKind::Info => (tk::QUARTZ_900, tk::QUARTZ_400, tk::QUARTZ_300),
    }
}

fn badge_style(kind: BadgeKind) -> (&'static str, Rgba, Rgba, Rgba) {
    match kind {
        BadgeKind::Live => (t("dock.badge.live"), tk::VES_900, tk::VES_500, tk::VES_300),
        BadgeKind::FrameReset => (
            t("dock.badge.frame_reset"),
            tk::QUARTZ_900,
            tk::QUARTZ_400,
            tk::QUARTZ_300,
        ),
        BadgeKind::NextStart => (
            t("dock.badge.next_start"),
            tk::OBSIDIAN_800,
            tk::OBSIDIAN_700,
            tk::CALCITE_300,
        ),
        BadgeKind::PendingRestart => (
            t("dock.restart_badge"),
            tk::MAGMA_900,
            tk::MAGMA_500,
            tk::MAGMA_300,
        ),
        BadgeKind::Env => (
            t("dock.badge.env"),
            tk::OBSIDIAN_800,
            tk::CALCITE_700,
            tk::CALCITE_300,
        ),
    }
}

fn dock_alpha(v: &View) -> u8 {
    ((100 - u32::from(v.see.min(100))) * 255 / 100) as u8
}

impl Ctx<'_> {
    fn k(&self) -> f32 {
        self.xf.sy
    }

    fn fill(&mut self, r: Rect, radius: f32, c: Rgba) {
        let px = self.xf.rect(r);
        shape::fill_round_rect(self.s, px, radius * self.k(), c);
    }

    fn stroke(&mut self, r: Rect, radius: f32, width: f32, c: Rgba) {
        let px = self.xf.rect(r);
        shape::stroke_round_rect(
            self.s,
            px,
            radius * self.k(),
            (width * self.k()).max(1.0),
            c,
        );
    }

    fn disc(&mut self, cx: f32, cy: f32, r: f32, c: Rgba) {
        let (px, py) = self.xf.pt(cx, cy);
        shape::fill_disc(self.s, px, py, r * self.k(), c);
    }

    fn stroke_line(&mut self, a: (f32, f32), b: (f32, f32), width: f32, c: Rgba) {
        shape::line(
            self.s,
            self.xf.pt(a.0, a.1),
            self.xf.pt(b.0, b.1),
            (width * self.k()).max(1.0),
            c,
        );
    }

    fn shadow(&mut self, r: Rect, radius: f32, sh: Shadow) {
        let k = self.k();
        let px = self.xf.rect(r);
        shape::drop_shadow(
            self.s,
            px,
            radius * k,
            Shadow {
                color: sh.color,
                dy: sh.dy * k,
                blur: sh.blur * k,
            },
        );
    }

    fn hit(&mut self, r: Rect, target: DockHit) {
        let px = self.xf.rect(r).offset(self.at.0 as f32, self.at.1 as f32);
        self.hits.push(px, target);
    }

    fn rule(&mut self, y: f32, x0: f32, x1: f32, c: Rgba) {
        let a = self.xf.pt(x0, y);
        let b = self.xf.pt(x1, y);
        let thick = self.k().round().max(1.0);
        shape::fill_round_rect(
            self.s,
            Rect::new(a.0, a.1.round(), b.0 - a.0, thick),
            0.0,
            c,
        );
    }

    fn width(&self, st: &TypeStyle, sc: f32, s: &str) -> f32 {
        text::measure(st, self.xf.sy * sc, s) / self.xf.sx
    }

    fn word(&mut self, x: f32, base: f32, st: &TypeStyle, sc: f32, c: Rgba, s: &str) -> f32 {
        let (px, py) = self.xf.pt(x, base);
        text::draw(self.s, px, py, st, self.xf.sy * sc, c, s) / self.xf.sx
    }

    fn fitted<'b>(
        &self,
        st: &TypeStyle,
        sc: f32,
        s: &'b str,
        room: f32,
        buf: &'b mut String,
    ) -> &'b str {
        text::ellipsize(st, self.xf.sy * sc, s, (room * self.xf.sx).max(0.0), buf)
    }

    fn lines_of<'b>(
        &self,
        st: &TypeStyle,
        sc: f32,
        s: &'b str,
        room: f32,
        most: usize,
    ) -> Vec<&'b str> {
        let mut spans = Vec::new();
        text::wrap(st, self.xf.sy * sc, s, room * self.xf.sx, most, &mut spans);
        spans
            .into_iter()
            .map(|r| s.get(r).unwrap_or("").trim())
            .filter(|l| !l.is_empty())
            .collect()
    }

    fn keycap_w(&self, label: &str, h: f32) -> f32 {
        (self.width(&tk::MICRO, 1.0, label) + 10.0).max(h)
    }

    fn keycap(&mut self, x: f32, cy: f32, h: f32, label: &str) -> f32 {
        let w = self.keycap_w(label, h);
        let r = Rect::new(x, cy - h / 2.0, w, h);
        self.fill(r, tk::RADIUS_XS, tk::OBSIDIAN_800);
        self.stroke(r, tk::RADIUS_XS, tk::BORDER_HAIRLINE, tk::OBSIDIAN_700);
        let tw = self.width(&tk::MICRO, 1.0, label);
        self.word(
            x + (w - tw) / 2.0,
            base_of(cy, &tk::MICRO, 1.0),
            &tk::MICRO,
            1.0,
            tk::CALCITE_50,
            label,
        );
        w
    }

    fn prism(&mut self, x: f32, y: f32, size: f32) {
        let scale = size / tk::PRISM_VIEWBOX;
        let xf = Xform {
            sx: scale * self.xf.sx,
            sy: scale * self.xf.sy,
            ox: self.xf.ox + x * self.xf.sx,
            oy: self.xf.oy + y * self.xf.sy,
        };
        for (poly, color) in tk::PRISM_FACETS {
            let mut path = Vec::with_capacity(poly.len() + 1);
            for (i, &(px, py)) in poly.iter().enumerate() {
                path.push(if i == 0 {
                    PathCmd::Move(px, py)
                } else {
                    PathCmd::Line(px, py)
                });
            }
            path.push(PathCmd::Close);
            shape::fill_path(self.s, &xf, &path, *color);
        }
    }

    fn shell(&mut self, v: &View) {
        let dock = Rect::new(0.0, 0.0, DOCK_W, DOCK_H);
        self.shadow(dock, tk::RADIUS_LG, tk::SHADOW_HUD);
        let px = self.xf.rect(dock);
        let radius = tk::RADIUS_LG * self.k();
        let x0 = (px.x.floor() as i32 - 1).max(0);
        let y0 = (px.y.floor() as i32 - 1).max(0);
        let x1 = (px.right().ceil() as i32 + 1).min(self.s.w as i32);
        let y1 = (px.bottom().ceil() as i32 + 1).min(self.s.h as i32);
        for y in y0..y1 {
            for x in x0..x1 {
                let cover =
                    (0.5 - round_box(x as f32 + 0.5, y as f32 + 0.5, px, radius)).clamp(0.0, 1.0);
                if cover > 0.0 {
                    let idx = y as usize * self.s.w as usize + x as usize;
                    for ch in &mut self.s.px[idx] {
                        *ch = (f32::from(*ch) * (1.0 - cover)).round() as u8;
                    }
                }
            }
        }
        self.fill(dock, tk::RADIUS_LG, tk::OBSIDIAN_900.alpha(dock_alpha(v)));
        self.stroke(dock, tk::RADIUS_LG, tk::BORDER_HAIRLINE, tk::RIM_14);
    }

    fn header(&mut self, v: &View) {
        let cy = HEADER_H / 2.0;
        self.prism(EDGE, cy - 10.0, 20.0);
        let key = "dock.title";
        let title = if t(key) == key {
            v.title.as_str()
        } else {
            t(key)
        };
        let title_x = EDGE + 28.0;
        let mut buf = String::new();
        let shown = self
            .fitted(&tk::H3, 1.0, title, (CLOSE_X - title_x - 8.0).max(0.0), &mut buf)
            .to_owned();
        self.word(title_x, base_of(cy, &tk::H3, 1.0), &tk::H3, 1.0, tk::CALCITE_50, &shown);
        let close = Rect::new(CLOSE_X, cy - 14.0, 28.0, 28.0);
        let hot = v.hover == Some(DockHit::Close);
        if hot {
            self.fill(close, tk::RADIUS_SM, tk::OBSIDIAN_750);
        }
        let ink = if hot { tk::CALCITE_50 } else { tk::CALCITE_300 };
        let cx = CLOSE_X + 14.0;
        self.stroke_line((cx - 5.0, cy - 5.0), (cx + 5.0, cy + 5.0), 1.5, ink);
        self.stroke_line((cx - 5.0, cy + 5.0), (cx + 5.0, cy - 5.0), 1.5, ink);
        self.hit(close, DockHit::Close);
    }

    fn tabs(&mut self, v: &View) {
        let cy = (HEADER_H + TABS_RULE) / 2.0;
        let (left, right) = tab_key_labels(v);
        let (lw, rw) = (self.keycap_w(&left, 18.0), self.keycap_w(&right, 18.0));
        let (room0, room1) = (EDGE + lw + TAB_KEYCAP_GAP, RIGHT - rw - TAB_KEYCAP_GAP);
        let room = room1 - room0;
        let mut sc = 1.0f32;
        let mut widths: Vec<f32> = v
            .tabs
            .iter()
            .map(|n| self.width(&tk::LABEL, sc, n) + 2.0 * TAB_CHIP_PAD_X)
            .collect();
        let gaps = TAB_GAP * widths.len().saturating_sub(1) as f32;
        let mut total = widths.iter().sum::<f32>() + gaps;
        if total > room && !v.tabs.is_empty() {
            let chrome = 2.0 * TAB_CHIP_PAD_X * v.tabs.len() as f32 + gaps;
            let text_sum = (total - chrome).max(1.0);
            let fit_sc = ((room - chrome) / text_sum).clamp(0.82, 1.0);
            let fit_widths: Vec<f32> = v
                .tabs
                .iter()
                .map(|n| self.width(&tk::LABEL, fit_sc, n) + 2.0 * TAB_CHIP_PAD_X)
                .collect();
            let fit_total = fit_widths.iter().sum::<f32>() + gaps;
            if fit_total <= room + 0.5 {
                sc = fit_sc;
                widths = fit_widths;
                total = fit_total;
            }
        }
        let mut starts = Vec::with_capacity(widths.len());
        let mut x = 0.0;
        for w in &widths {
            starts.push(x);
            x += w + TAB_GAP;
        }
        let active = v.tab.min(widths.len().saturating_sub(1));
        let shift = match (starts.get(active), widths.get(active)) {
            (Some(s), Some(w)) => (s + w - room).clamp(0.0, (total - room).max(0.0)),
            _ => 0.0,
        };
        for (i, name) in v.tabs.iter().enumerate() {
            let x0 = room0 + starts[i] - shift;
            if x0 < room0 - 0.5 || x0 + widths[i] > room1 + 0.5 {
                continue;
            }
            let chip = Rect::new(x0, cy - 14.0, widths[i], 28.0);
            let on = i == active;
            if on {
                self.fill(chip, tk::RADIUS_PILL, tk::VES_900);
                self.stroke(chip, tk::RADIUS_PILL, tk::BORDER_DEFAULT, tk::VES_500);
            } else if v.hover == Some(DockHit::Tab(i as u16)) {
                self.fill(chip, tk::RADIUS_PILL, tk::OBSIDIAN_750);
            }
            let ink = if on { tk::VES_300 } else { tk::CALCITE_300 };
            self.word(
                x0 + TAB_CHIP_PAD_X,
                base_of(cy, &tk::LABEL, sc),
                &tk::LABEL,
                sc,
                ink,
                name,
            );
            self.hit(chip, DockHit::Tab(i as u16));
        }
        let prev_rect = Rect::new(EDGE, cy - 14.0, lw, 28.0);
        if v.hover == Some(DockHit::PrevTab) {
            self.fill(prev_rect, tk::RADIUS_SM, tk::OBSIDIAN_750);
        }
        self.keycap(EDGE, cy, 18.0, &left);
        self.hit(prev_rect, DockHit::PrevTab);
        let next_rect = Rect::new(RIGHT - rw, cy - 14.0, rw, 28.0);
        if v.hover == Some(DockHit::NextTab) {
            self.fill(next_rect, tk::RADIUS_SM, tk::OBSIDIAN_750);
        }
        self.keycap(RIGHT - rw, cy, 18.0, &right);
        self.hit(next_rect, DockHit::NextTab);
        self.rule(TABS_RULE, 1.0, DOCK_W - 1.0, tk::OBSIDIAN_700);
    }

    fn list(&mut self, v: &View, ts: f32) -> Option<f32> {
        let range = visible_lines(&v.lines, v.scroll);
        let mut y = LIST_TOP;
        let mut picked_y = None;
        for idx in range.clone() {
            match &v.lines[idx] {
                Line::Heading(title) => {
                    let mut buf = String::new();
                    let shown = self
                        .fitted(&tk::LABEL, 1.0, title, RIGHT - EDGE, &mut buf)
                        .to_owned();
                    self.word(EDGE, y + 19.0, &tk::LABEL, 1.0, tk::CALCITE_500, &shown);
                }
                Line::Row { .. } => {
                    self.row(v, idx, y, ts);
                    if idx == v.picked {
                        picked_y = Some(y);
                    }
                }
            }
            y += line_height(&v.lines[idx]);
        }
        self.scrollbar(v, &range);
        picked_y
    }

    fn scrollbar(&mut self, v: &View, range: &Range<usize>) {
        if range.start == 0 && range.end >= v.lines.len() {
            return;
        }
        let height = |r: Range<usize>| -> f32 { v.lines[r].iter().map(line_height).sum() };
        let total = height(0..v.lines.len()).max(1.0);
        let before = height(0..range.start.min(v.lines.len()));
        let shown = height(range.clone());
        self.fill(
            Rect::new(SCROLLBAR_X, LIST_TOP, 3.0, DOCK_LIST_H),
            1.5,
            tk::OBSIDIAN_700,
        );
        let thumb = (shown / total * DOCK_LIST_H).clamp(24.0, DOCK_LIST_H);
        let top = (LIST_TOP + before / total * DOCK_LIST_H).min(LIST_TOP + DOCK_LIST_H - thumb);
        self.fill(Rect::new(SCROLLBAR_X, top, 3.0, thumb), 1.5, tk::CALCITE_500);
    }

    fn row(&mut self, v: &View, idx: usize, y: f32, ts: f32) {
        let Line::Row {
            label,
            value,
            values,
            control,
            dim,
            pending,
            badge,
        } = &v.lines[idx]
        else {
            return;
        };
        let id = idx as u16;
        let cy = y + ROW_H / 2.0;
        let picked = v.picked == idx;
        let hot = matches!(
            v.hover,
            Some(
                DockHit::Row(i)
                    | DockHit::Prev(i)
                    | DockHit::Next(i)
                    | DockHit::OpenChoice(i)
                    | DockHit::Toggle(i)
            ) if i == id
        );
        let body = Rect::new(ROW_X, y + 2.0, ROW_W, ROW_H - 4.0);
        if picked {
            self.fill(body, tk::RADIUS_SM, tk::TINT_12);
            self.fill(
                Rect::new(ROW_X, y + 8.0, 3.0, ROW_H - 16.0),
                1.5,
                tk::VES_400,
            );
            if v.focus_visible {
                self.stroke(
                    body.inset(-tk::BORDER_ACCENT),
                    tk::RADIUS_SM + tk::BORDER_ACCENT,
                    tk::BORDER_ACCENT,
                    tk::FOCUS_40,
                );
                self.stroke(body, tk::RADIUS_SM, tk::BORDER_FOCUS, tk::VES_400);
            }
        } else if hot {
            self.fill(body, tk::RADIUS_SM, tk::OBSIDIAN_750);
        }
        self.hit(Rect::new(ROW_X, y, ROW_W, ROW_H), DockHit::Row(id));
        let badge_spec = (*badge)
            .or_else(|| (*pending).then_some(BadgeKind::PendingRestart))
            .map(badge_style);
        let (badge_w, badge_gap) = match badge_spec {
            Some((text, _, _, _)) => (self.width(&tk::MICRO, 1.0, text) + 14.0, 8.0),
            None => (0.0, 0.0),
        };
        let label_w = self.width(&tk::ROW, ts, label);
        let keep = label_w.min(140.0) + badge_w + badge_gap + 12.0;
        let ctrl_left = self.control(
            v,
            idx,
            cy,
            ts,
            value,
            values,
            *control,
            *dim,
            (RIGHT - EDGE - keep).max(0.0),
        );
        let room = (ctrl_left - 12.0 - badge_w - badge_gap - EDGE).max(0.0);
        let mut buf = String::new();
        let shown = self.fitted(&tk::ROW, ts, label, room, &mut buf).to_owned();
        let ink = if *dim {
            tk::CALCITE_700
        } else {
            tk::CALCITE_50
        };
        let drawn = self.word(EDGE, base_of(cy, &tk::ROW, ts), &tk::ROW, ts, ink, &shown);
        if let Some((badge_text, bg, edge, pill_ink)) = badge_spec {
            let pill_x = EDGE + drawn + badge_gap;
            if pill_x + badge_w <= ctrl_left - 4.0 {
                let pill = Rect::new(pill_x, cy - 8.0, badge_w, 16.0);
                self.fill(pill, tk::RADIUS_PILL, bg);
                self.stroke(pill, tk::RADIUS_PILL, tk::BORDER_HAIRLINE, edge);
                self.word(
                    pill.x + 7.0,
                    base_of(cy, &tk::MICRO, 1.0),
                    &tk::MICRO,
                    1.0,
                    pill_ink,
                    badge_text,
                );
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn control(
        &mut self,
        v: &View,
        idx: usize,
        cy: f32,
        ts: f32,
        value: &str,
        values: &[String],
        control: Control,
        dim: bool,
        spare: f32,
    ) -> f32 {
        let id = idx as u16;
        let fade = |c: Rgba| if dim { c.scale_alpha(0.55) } else { c };
        if let Control::Switch(on) = control {
            let track = Rect::new(RIGHT - 36.0, cy - 10.0, 36.0, 20.0);
            self.fill(
                track,
                tk::RADIUS_PILL,
                fade(if on { tk::VES_500 } else { tk::OBSIDIAN_700 }),
            );
            let knob_x = if on {
                track.right() - 10.0
            } else {
                track.x + 10.0
            };
            self.disc(
                knob_x,
                cy,
                7.0,
                fade(if on {
                    tk::OBSIDIAN_950
                } else {
                    tk::CALCITE_300
                }),
            );
            self.hit(
                Rect::new(track.x - 4.0, cy - 14.0, 44.0, 28.0),
                DockHit::Toggle(id),
            );
            return track.x;
        }
        let mut buf = String::new();
        if values.len() <= 1 {
            let pad = if dim { 0.0 } else { 24.0 };
            let shown = self
                .fitted(
                    &tk::ROW_VALUE,
                    ts,
                    value,
                    VALUE_CAP.min((spare - pad).max(48.0)),
                    &mut buf,
                )
                .to_owned();
            let w = self.width(&tk::ROW_VALUE, ts, &shown);
            if dim {
                self.word(
                    RIGHT - w,
                    base_of(cy, &tk::ROW_VALUE, ts),
                    &tk::ROW_VALUE,
                    ts,
                    tk::CALCITE_500,
                    &shown,
                );
                return RIGHT - w;
            }
            let pill = Rect::new(RIGHT - w - 24.0, cy - 13.0, w + 24.0, 26.0);
            let hot = v.hover == Some(DockHit::Toggle(id));
            self.fill(
                pill,
                tk::RADIUS_PILL,
                if hot {
                    tk::CALCITE_700
                } else {
                    tk::OBSIDIAN_700
                },
            );
            self.word(
                pill.x + 12.0,
                base_of(cy, &tk::ROW_VALUE, ts),
                &tk::ROW_VALUE,
                ts,
                tk::CALCITE_50,
                &shown,
            );
            self.hit(pill, DockHit::Toggle(id));
            return pill.x;
        }
        let count = values
            .iter()
            .position(|x| x == value)
            .map(|i| format!("{}/{}", i + 1, values.len()));
        let count_w = count
            .as_deref()
            .map_or(0.0, |c| self.width(&tk::MICRO, 1.0, c) + 8.0);
        let clickable = !dim && values.len() > 2;
        let pill_pad = if clickable { 6.0 } else { 0.0 };
        let chrome = 20.0 + 4.0 + count_w + 4.0 + 20.0 + 2.0 * pill_pad;
        let cap = (spare - chrome).clamp(32.0, VALUE_CAP);
        let shown = self
            .fitted(&tk::ROW_VALUE, ts, value, cap, &mut buf)
            .to_owned();
        let value_w = self.width(&tk::ROW_VALUE, ts, &shown);
        let next = Rect::new(RIGHT - 20.0, cy - 14.0, 20.0, 28.0);
        let mut right = next.x - 4.0;
        let value_pill = Rect::new(
            right - count_w - value_w - 2.0 * pill_pad,
            cy - 13.0,
            count_w + value_w + 2.0 * pill_pad,
            26.0,
        );
        if clickable && v.hover == Some(DockHit::OpenChoice(id)) {
            self.fill(value_pill, tk::RADIUS_SM, tk::OBSIDIAN_750);
            self.stroke(
                value_pill,
                tk::RADIUS_SM,
                tk::BORDER_HAIRLINE,
                tk::OBSIDIAN_700,
            );
        }
        right -= pill_pad;
        if let Some(c) = &count {
            let w = count_w - 8.0;
            self.word(
                right - w,
                base_of(cy, &tk::MICRO, 1.0),
                &tk::MICRO,
                1.0,
                fade(tk::CALCITE_500),
                c,
            );
            right -= count_w;
        }
        let value_ink = if dim { tk::CALCITE_500 } else { tk::CALCITE_50 };
        self.word(
            right - value_w,
            base_of(cy, &tk::ROW_VALUE, ts),
            &tk::ROW_VALUE,
            ts,
            value_ink,
            &shown,
        );
        if clickable {
            self.hit(value_pill, DockHit::OpenChoice(id));
        }
        let prev = Rect::new(value_pill.x - 4.0 - 20.0, cy - 14.0, 20.0, 28.0);
        for (pad, side, forward) in [
            (prev, DockHit::Prev(id), false),
            (next, DockHit::Next(id), true),
        ] {
            let hot = v.hover == Some(side);
            if hot {
                self.fill(pad, tk::RADIUS_SM, tk::OBSIDIAN_700);
            }
            let ink = if dim {
                tk::CALCITE_700
            } else if hot {
                tk::CALCITE_50
            } else {
                tk::CALCITE_300
            };
            let (px, py) = self.xf.pt(pad.x + 10.0, cy);
            shape::chevron(self.s, px, py, 9.0 * self.k(), forward, ink);
            self.hit(pad, side);
        }
        prev.x
    }

    fn help(&mut self, v: &View) {
        self.rule(LIST_BOTTOM, 1.0, DOCK_W - 1.0, tk::OBSIDIAN_700);
        let hs = if v.text > 0.0 {
            v.text.min(HELP_SCALE_CAP)
        } else {
            1.0
        };
        let room = RIGHT - EDGE;
        let mut buf = String::new();
        let title = self
            .fitted(&tk::BODY_SM_SEMI, hs, &v.help_title, room, &mut buf)
            .to_owned();
        let title_base = LIST_BOTTOM + 6.0 + tk::BODY_SM.px * hs;
        self.word(
            EDGE,
            title_base,
            &tk::BODY_SM_SEMI,
            hs,
            tk::CALCITE_50,
            &title,
        );
        let note_lines = painted_notes(&v.notes);
        let note_step = 14.0;
        let notes_h = if note_lines.is_empty() {
            0.0
        } else {
            note_lines.len() as f32 * note_step + 4.0
        };
        let step = tk::BODY_SM.px * 1.35 * hs;
        let help_limit = STATUS_TOP - 4.0 - notes_h;
        let lines = self.lines_of(&tk::BODY_SM, hs, &v.help_text, room, 3);
        let mut last_base = title_base;
        for (i, line) in lines.iter().enumerate() {
            let base = title_base + 2.0 + step * (i + 1) as f32;
            if base > help_limit {
                break;
            }
            let mut buf = String::new();
            let shown = self.fitted(&tk::BODY_SM, hs, line, room, &mut buf).to_owned();
            self.word(EDGE, base, &tk::BODY_SM, hs, tk::CALCITE_300, &shown);
            last_base = base;
        }
        let first_note_base = (last_base + 14.0).min(STATUS_TOP - 4.0 - note_step * (note_lines.len().saturating_sub(1)) as f32);
        for (i, &(left, right)) in note_lines.iter().enumerate() {
            let base = first_note_base + note_step * i as f32;
            let mut x = EDGE;
            let mut rem = room;
            if !left.is_empty() {
                let mut lbuf = String::new();
                let lcap = if right.is_empty() { rem } else { (rem * 0.45).max(80.0) };
                let lshown = self.fitted(&tk::MICRO, 1.0, left, lcap, &mut lbuf).to_owned();
                let lw = self.word(x, base, &tk::MICRO, 1.0, tk::VES_300, &lshown);
                x += lw;
                rem = (rem - lw).max(0.0);
                if !right.is_empty() && rem > 16.0 {
                    let sep = " · ";
                    let sw = self.word(x, base, &tk::MICRO, 1.0, tk::CALCITE_500, sep);
                    x += sw;
                    rem = (rem - sw).max(0.0);
                }
            }
            if !right.is_empty() && rem > 8.0 {
                let mut rbuf = String::new();
                let rshown = self.fitted(&tk::MICRO, 1.0, right, rem, &mut rbuf).to_owned();
                self.word(x, base, &tk::MICRO, 1.0, tk::CALCITE_500, &rshown);
            }
        }
    }

    fn status_strip(&mut self, v: &View) {
        let Some(note) = &v.foot_note else {
            return;
        };
        let (bg, edge, ink) = tone(v.note_kind);
        let card = Rect::new(12.0, STATUS_TOP + 4.0, DOCK_W - 24.0, FOOT_TOP - STATUS_TOP - 8.0);
        self.fill(card, tk::RADIUS_SM, bg);
        self.stroke(card, tk::RADIUS_SM, tk::BORDER_HAIRLINE, edge);
        let room = (card.w - 20.0).max(0.0);
        let mut buf = String::new();
        let shown = self.fitted(&tk::BODY_SM, 1.0, note, room, &mut buf).to_owned();
        self.word(
            card.x + 10.0,
            base_of(card.y + card.h / 2.0, &tk::BODY_SM, 1.0),
            &tk::BODY_SM,
            1.0,
            ink,
            &shown,
        );
    }

    fn footer(&mut self, v: &View) {
        self.rule(FOOT_TOP, 1.0, DOCK_W - 1.0, tk::OBSIDIAN_700);
        let order = ['A', 'B', 'X', 'Y', 'T'];
        let mut prompts: Vec<&(String, char)> = order
            .iter()
            .filter_map(|k| v.words.buttons.iter().find(|b| b.1 == *k))
            .collect();
        prompts.extend(v.words.buttons.iter().filter(|b| !order.contains(&b.1)));
        let cap_h = 20.0;
        let room = RIGHT - EDGE;
        let mut rows: Vec<Vec<(usize, f32, f32, String)>> = vec![Vec::new()];
        let mut used = 0.0;
        for (i, (word, key)) in prompts.iter().map(|b| (&b.0, b.1)).enumerate() {
            let cap_w = self.keycap_w(&key_label(v, key), cap_h);
            let mut buf = String::new();
            let shown = self
                .fitted(
                    &tk::BODY_SM,
                    1.0,
                    word,
                    (room - cap_w - 6.0).max(16.0),
                    &mut buf,
                )
                .to_owned();
            let item_w = cap_w + 6.0 + self.width(&tk::BODY_SM, 1.0, &shown);
            if used > 0.0 && used + 14.0 + item_w > room {
                rows.push(Vec::new());
                used = 0.0;
            }
            if used > 0.0 {
                used += 14.0;
            }
            rows.last_mut()
                .expect("a row")
                .push((i, used, cap_w, shown));
            used += item_w;
        }
        let row_h = if rows.len() > 1 { 20.0 } else { 22.0 };
        let top = FOOT_TOP + (DOCK_H - FOOT_TOP - row_h * rows.len() as f32) / 2.0;
        for (r, row) in rows.iter().enumerate() {
            let cy = top + row_h * r as f32 + row_h / 2.0;
            for (i, at, cap_w, shown) in row {
                let key = prompts[*i].1;
                let x = EDGE + at;
                self.keycap(x, cy, cap_h, &key_label(v, key));
                let w = self.word(
                    x + cap_w + 6.0,
                    base_of(cy, &tk::BODY_SM, 1.0),
                    &tk::BODY_SM,
                    1.0,
                    tk::CALCITE_300,
                    shown,
                );
                if key == 'Y' {
                    let region = Rect::new(x - 4.0, cy - row_h / 2.0, cap_w + 6.0 + w + 8.0, row_h);
                    if v.hover == Some(DockHit::ResetTab) {
                        self.fill(region, tk::RADIUS_SM, tk::OBSIDIAN_750);
                        self.keycap(x, cy, cap_h, &key_label(v, key));
                        self.word(
                            x + cap_w + 6.0,
                            base_of(cy, &tk::BODY_SM, 1.0),
                            &tk::BODY_SM,
                            1.0,
                            tk::CALCITE_50,
                            shown,
                        );
                    }
                    self.hit(region, DockHit::ResetTab);
                }
            }
        }
    }

    fn dropdown(&mut self, v: &View, picked_y: Option<f32>, ts: f32) {
        let n = v.options.len();
        let shown = n.min(OPTIONS_SHOWN);
        let max_start = n.saturating_sub(shown);
        let start = v.dropdown_scroll.min(max_start);
        let end = (start + shown).min(n);
        let height = (end - start) as f32 * OPTION_H + 8.0;
        let row_y = picked_y.unwrap_or(LIST_TOP);
        let mut top = row_y + ROW_H - 2.0;
        if top + height > DOCK_H - 8.0 {
            top = if row_y - height - 2.0 >= HEADER_H {
                row_y - height - 2.0
            } else {
                DOCK_H - 8.0 - height
            };
        }
        self.hit(Rect::new(0.0, 0.0, DOCK_W, DOCK_H), DockHit::DropdownBackdrop);
        let card = Rect::new(RIGHT - DROPDOWN_W, top.max(HEADER_H), DROPDOWN_W, height);
        self.shadow(card, tk::RADIUS_MD, tk::SHADOW_HUD);
        self.fill(card, tk::RADIUS_MD, tk::OBSIDIAN_800);
        self.stroke(card, tk::RADIUS_MD, tk::BORDER_HAIRLINE, tk::OBSIDIAN_700);
        for (slot, k) in (start..end).enumerate() {
            let (name, current) = &v.options[k];
            let strip = Rect::new(
                card.x + 4.0,
                card.y + 4.0 + slot as f32 * OPTION_H,
                card.w - 8.0,
                OPTION_H,
            );
            let cy = strip.y + OPTION_H / 2.0;
            if v.choosing == Some(k) || v.hover == Some(DockHit::Option(k as u16)) {
                self.fill(strip, tk::RADIUS_SM, tk::OBSIDIAN_750);
            }
            if *current {
                self.stroke_line(
                    (strip.x + 8.0, cy),
                    (strip.x + 11.5, cy + 4.0),
                    1.75,
                    tk::VES_400,
                );
                self.stroke_line(
                    (strip.x + 11.5, cy + 4.0),
                    (strip.x + 18.0, cy - 4.0),
                    1.75,
                    tk::VES_400,
                );
            }
            let mut buf = String::new();
            let label = self
                .fitted(&tk::ROW, ts, name, strip.w - 36.0, &mut buf)
                .to_owned();
            let ink = if *current {
                tk::CALCITE_50
            } else {
                tk::CALCITE_300
            };
            self.word(
                strip.x + 28.0,
                base_of(cy, &tk::ROW, ts),
                &tk::ROW,
                ts,
                ink,
                &label,
            );
            self.hit(strip, DockHit::Option(k as u16));
        }
        if n > shown {
            let track = Rect::new(card.right() - 5.0, card.y + 4.0, 2.0, card.h - 8.0);
            self.fill(track, 1.0, tk::OBSIDIAN_700);
            let thumb = (track.h * shown as f32 / n as f32).clamp(12.0, track.h);
            let thumb_y = if max_start == 0 {
                track.y
            } else {
                track.y + (track.h - thumb) * start as f32 / max_start as f32
            };
            self.fill(
                Rect::new(track.x, thumb_y, track.w, thumb),
                1.0,
                tk::CALCITE_500,
            );
        }
    }

    fn modal(&mut self, v: &View) {
        let dock = Rect::new(0.0, 0.0, DOCK_W, DOCK_H);
        self.fill(dock, tk::RADIUS_LG, tk::SCRIM_80);
        self.hit(dock, DockHit::ResetNo);
        let card = Rect::new((DOCK_W - 380.0) / 2.0, (DOCK_H - 160.0) / 2.0, 380.0, 160.0);
        self.shadow(card, tk::RADIUS_LG, tk::SHADOW_LG);
        self.fill(card, tk::RADIUS_LG, tk::OBSIDIAN_800);
        self.stroke(card, tk::RADIUS_LG, tk::BORDER_HAIRLINE, tk::RIM_14);
        let room = card.w - 40.0;
        let mut buf = String::new();
        let title = self
            .fitted(&tk::H3, 1.0, &v.words.reset_title, room, &mut buf)
            .to_owned();
        self.word(
            card.x + 20.0,
            card.y + 40.0,
            &tk::H3,
            1.0,
            tk::CALCITE_50,
            &title,
        );
        let step = tk::BODY_SM.px * tk::BODY_SM.line;
        for (i, line) in self
            .lines_of(&tk::BODY_SM, 1.0, &v.words.reset_text, room, 3)
            .iter()
            .enumerate()
        {
            let mut buf = String::new();
            let shown = self
                .fitted(&tk::BODY_SM, 1.0, line, room, &mut buf)
                .to_owned();
            self.word(
                card.x + 20.0,
                card.y + 62.0 + step * i as f32,
                &tk::BODY_SM,
                1.0,
                tk::CALCITE_300,
                &shown,
            );
        }
        let yes_key = if v.pad { "A" } else { "Enter" };
        let no_key = if v.pad { "B" } else { "Esc" };
        let cap_h = 18.0;
        let (yes_kw, no_kw) = (self.keycap_w(yes_key, cap_h), self.keycap_w(no_key, cap_h));
        let (yw, nw) = (
            self.width(&tk::BODY_SM_SEMI, 1.0, &v.words.yes),
            self.width(&tk::BODY_SM_SEMI, 1.0, &v.words.no),
        );
        let yes_content = yes_kw + 6.0 + yw;
        let no_content = no_kw + 6.0 + nw;
        let (yes_w, no_w) = ((yes_content + 24.0).max(108.0), (no_content + 24.0).max(108.0));
        let top = card.bottom() - 16.0 - 32.0;
        let btn_cy = top + 16.0;
        let yes = Rect::new(card.right() - 20.0 - yes_w, top, yes_w, 32.0);
        let no = Rect::new(yes.x - 10.0 - no_w, top, no_w, 32.0);
        let hot_yes = v.hover == Some(DockHit::ResetYes);
        self.fill(
            yes,
            tk::RADIUS_MD,
            if hot_yes {
                tk::OXIDE_400
            } else {
                tk::OXIDE_500
            },
        );
        let yes_x = yes.x + (yes.w - yes_content) / 2.0;
        self.keycap(yes_x, btn_cy, cap_h, yes_key);
        self.word(
            yes_x + yes_kw + 6.0,
            base_of(btn_cy, &tk::BODY_SM_SEMI, 1.0),
            &tk::BODY_SM_SEMI,
            1.0,
            tk::CALCITE_50,
            &v.words.yes,
        );
        let hot_no = v.hover == Some(DockHit::ResetNo);
        self.fill(
            no,
            tk::RADIUS_MD,
            if hot_no {
                tk::OBSIDIAN_700
            } else {
                tk::OBSIDIAN_750
            },
        );
        self.stroke(no, tk::RADIUS_MD, tk::BORDER_HAIRLINE, tk::CALCITE_700);
        let no_x = no.x + (no.w - no_content) / 2.0;
        self.keycap(no_x, btn_cy, cap_h, no_key);
        self.word(
            no_x + no_kw + 6.0,
            base_of(btn_cy, &tk::BODY_SM_SEMI, 1.0),
            &tk::BODY_SM_SEMI,
            1.0,
            tk::CALCITE_50,
            &v.words.no,
        );
        let focused = if v.reset_focus_yes { yes } else { no };
        self.stroke(
            focused.inset(-tk::BORDER_ACCENT),
            tk::RADIUS_MD + tk::BORDER_ACCENT,
            tk::BORDER_ACCENT,
            tk::FOCUS_40,
        );
        self.stroke(focused, tk::RADIUS_MD, tk::BORDER_FOCUS, tk::VES_400);
        self.hit(no, DockHit::ResetNo);
        self.hit(yes, DockHit::ResetYes);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn row(
        label: &str,
        value: &str,
        values: &[&str],
        control: Control,
        dim: bool,
        pending: bool,
    ) -> Line {
        Line::Row {
            label: label.into(),
            value: value.into(),
            values: values.iter().map(|s| (*s).to_owned()).collect(),
            control,
            dim,
            pending,
            badge: None,
        }
    }

    fn buttons() -> [(String, char); 5] {
        [
            ('Y', "RESET ALL"),
            ('X', "RESET"),
            ('T', "TAB"),
            ('A', "SELECT"),
            ('B', "BACK"),
        ]
        .map(|(k, w)| (w.to_owned(), k))
    }

    fn sample() -> View {
        let mut lines = vec![Line::Heading("DISPLAY".into())];
        lines.push(row(
            "Display mode",
            "Borderless",
            &["Windowed", "Borderless", "Exclusive"],
            Control::Choice,
            false,
            false,
        ));
        lines.push(row(
            "Vertical sync",
            "On",
            &["Off", "On"],
            Control::Switch(true),
            false,
            true,
        ));
        lines.push(row(
            "A very long setting label that has to be ellipsized cleanly",
            "Quality",
            &["Performance", "Balanced", "Quality"],
            Control::Choice,
            false,
            true,
        ));
        lines.push(row(
            "Fixed by environment",
            "From env",
            &["From env"],
            Control::Choice,
            true,
            false,
        ));
        lines.push(Line::Heading("MEMORY".into()));
        for i in 0..8 {
            lines.push(row(
                &format!("Setting number {i}"),
                "Medium",
                &["Low", "Medium", "High"],
                Control::Choice,
                i == 5,
                false,
            ));
        }
        lines.push(row(
            "Restart the game",
            "Restart",
            &["Restart"],
            Control::Choice,
            false,
            false,
        ));
        View {
            title: "VESUVITE SETTINGS".into(),
            tabs: (0..7).map(|i| format!("TAB NUMBER {i}")).collect(),
            tab: 5,
            lines,
            picked: 2,
            help_title: "VERTICAL SYNC".into(),
            help_text: "Waits for the display to finish a refresh before showing the next frame, which removes tearing but can add latency on slower systems.".into(),
            options: vec![("Off".into(), false), ("On".into(), true), ("Adaptive".into(), false)],
            choosing: None,
            foot_note: None,
            pad: false,
            ask_reset: false,
            see: 20,
            text: 1.0,
            words: Words {
                buttons: buttons(),
                reset_title: "RESET THIS TAB?".into(),
                reset_text: "Every setting on this tab goes back to its default.".into(),
                yes: "RESET".into(),
                no: "CANCEL".into(),
            },
            focus_visible: true,
            tab_keys: ["Q".into(), "E".into()],
            ..Default::default()
        }
    }

    fn laid_out_scaled(
        v: &View,
        w: u32,
        h: u32,
        scale: f32,
        squeeze: (u32, u32),
    ) -> (Frame, HitMap<DockHit>) {
        let mut frame = Frame::default();
        let mut hits = HitMap::new();
        paint_with_scale(
            v,
            OutputKey {
                width: w,
                height: h,
                squeeze,
            },
            scale,
            &mut frame,
            &mut hits,
        );
        (frame, hits)
    }

    fn laid_out(v: &View, w: u32, h: u32) -> (Frame, HitMap<DockHit>) {
        laid_out_scaled(v, w, h, 1.0, (4096, 4096))
    }

    fn has(hits: &HitMap<DockHit>, want: impl Fn(DockHit) -> bool) -> bool {
        hits.items.iter().any(|&(_, h)| want(h))
    }

    #[test]
    fn dock_paints_cross_platform() {
        for ask in [false, true] {
            let mut v = sample();
            v.ask_reset = ask;
            let (w, h, px) = paint_rgba(&v, 1440, 900);
            assert_eq!(px.len(), (w * h) as usize);
            assert!(px.iter().any(|p| p[3] == 255), "an opaque pixel");
            if !ask {
                assert!(
                    px.iter().any(|p| p[3] == 204),
                    "the see-through dock background"
                );
            }
        }
        let (_, hits) = laid_out(&sample(), 1440, 900);
        assert!(!hits.is_empty());
        assert!(has(&hits, |h| h == DockHit::Close));
        assert!(has(&hits, |h| matches!(h, DockHit::Tab(_))));
        assert!(has(&hits, |h| matches!(h, DockHit::Row(_))));
        assert!(has(&hits, |h| matches!(h, DockHit::Prev(_))));
        assert!(has(&hits, |h| matches!(h, DockHit::Next(_))));
        assert!(has(&hits, |h| matches!(h, DockHit::Toggle(_))));
        assert!(has(&hits, |h| h == DockHit::ResetTab));
    }

    #[test]
    fn dock_background_alpha_follows_see() {
        for see in [0u8, 20, 50, 100] {
            let mut v = sample();
            v.see = see;
            let (_, _, px) = paint_rgba(&v, 1440, 900);
            assert!(
                px.iter()
                    .any(|p| p[3] == ((100 - u32::from(see)) * 255 / 100) as u8),
                "see {see}"
            );
        }
    }

    #[test]
    fn controls_beat_the_row_beneath() {
        let (_, hits) = laid_out(&sample(), 1920, 1080);
        for &(r, h) in &hits.items {
            if matches!(
                h,
                DockHit::Prev(_) | DockHit::Next(_) | DockHit::OpenChoice(_) | DockHit::Toggle(_)
            ) {
                assert_eq!(hits.at(r.x + r.w / 2.0, r.y + r.h / 2.0), Some(h));
            }
        }
        let first_row = hits
            .items
            .iter()
            .position(|&(_, h)| matches!(h, DockHit::Row(_)))
            .unwrap();
        let first_ctrl = hits
            .items
            .iter()
            .position(|&(_, h)| matches!(h, DockHit::Prev(_) | DockHit::OpenChoice(_)))
            .unwrap();
        assert!(first_row < first_ctrl);
    }

    #[test]
    fn dock_stays_visible_on_short_outputs() {
        let cases = [
            (1280u32, 480u32, 1.0f32, (4096u32, 4096u32)),
            (1280, 600, 1.0, (4096, 4096)),
            (1280, 600, 1.5, (4096, 4096)),
            (1440, 900, 1.0, (4096, 4096)),
            (3840, 2160, 1.0, (4096, 4096)),
            (1280, 600, 1.0, (4096, 5120)),
            (1280, 600, 1.5, (5120, 4096)),
            (1440, 900, 1.0, (4096, 5120)),
            (1440, 900, 1.0, (5120, 4096)),
        ];
        for (w, h, scale, squeeze) in cases {
            let (frame, hits) = laid_out_scaled(&sample(), w, h, scale, squeeze);
            assert!(
                frame.at.0 + frame.surface.w as i32 > 0 && frame.at.1 + frame.surface.h as i32 > 0
            );
            for &(r, hit) in &hits.items {
                assert!(
                    r.x >= -0.5
                        && r.y >= -0.5
                        && r.right() <= w as f32 + 0.5
                        && r.bottom() <= h as f32 + 0.5,
                    "{hit:?} {r:?} in {w}x{h} scale={scale} squeeze={squeeze:?}"
                );
            }
        }
    }

    #[test]
    fn all_five_tabs_fit_and_have_clickable_hits() {
        let tabs = [
            "PERFORMANCE",
            "DISPLAY",
            "CONTROLS",
            "OVERLAY & HUD",
            "ADVANCED",
        ]
        .map(String::from)
        .to_vec();
        for (pad, keys) in [(false, ["Q", "E"]), (true, ["LB", "RB"])] {
            let mut v = sample();
            v.tabs = tabs.clone();
            v.tab = 0;
            v.pad = pad;
            v.tab_keys = keys.map(String::from);
            let (_, hits) = laid_out(&v, 1440, 900);
            for want in [
                DockHit::PrevTab,
                DockHit::NextTab,
                DockHit::Tab(0),
                DockHit::Tab(1),
                DockHit::Tab(2),
                DockHit::Tab(3),
                DockHit::Tab(4),
            ] {
                let &(r, _) = hits
                    .items
                    .iter()
                    .find(|&&(_, h)| h == want)
                    .unwrap_or_else(|| panic!("missing {want:?} for pad={pad}"));
                assert!(r.w > 0.0 && r.h > 0.0);
                assert_eq!(hits.at(r.x + r.w / 2.0, r.y + r.h / 2.0), Some(want));
            }
        }
    }

    #[test]
    fn help_and_notes_stay_visible_when_pending_restart_banner_shows() {
        let mut base = sample();
        base.notes = vec![
            "Applies now\tActive: 60 FPS".into(),
            "\tDefault: title".into(),
        ];
        base.foot_note = None;

        let mut with_banner = base.clone();
        with_banner.foot_note = Some("Changes apply on next launch.".into());
        with_banner.note_kind = NoteKind::Warn;

        let mut without_notes = base.clone();
        without_notes.notes.clear();

        let (f_base, _) = laid_out(&base, 1440, 900);
        let (f_banner, _) = laid_out(&with_banner, 1440, 900);
        let (f_no_notes, _) = laid_out(&without_notes, 1440, 900);
        assert_eq!(f_base.surface.w, f_banner.surface.w);
        assert_eq!(f_base.surface.h, f_banner.surface.h);

        let band = |f: &Frame, y0_ref: f32, y1_ref: f32| -> Vec<[u8; 4]> {
            let oy = PAD;
            let y0 = ((oy + y0_ref).ceil() as u32).min(f.surface.h);
            let y1 = ((oy + y1_ref).floor() as u32).min(f.surface.h);
            let mut out = Vec::new();
            for y in y0..y1 {
                let row_start = y as usize * f.surface.w as usize;
                out.extend_from_slice(&f.surface.px[row_start..row_start + f.surface.w as usize]);
            }
            out
        };

        let help_base = band(&f_base, LIST_BOTTOM + 2.0, STATUS_TOP - 2.0);
        let help_banner = band(&f_banner, LIST_BOTTOM + 2.0, STATUS_TOP - 2.0);
        let help_no_notes = band(&f_no_notes, LIST_BOTTOM + 2.0, STATUS_TOP - 2.0);
        assert_eq!(help_base, help_banner);
        assert_ne!(help_base, help_no_notes);

        let status_base = band(&f_base, STATUS_TOP + 2.0, FOOT_TOP - 2.0);
        let status_banner = band(&f_banner, STATUS_TOP + 2.0, FOOT_TOP - 2.0);
        assert_ne!(status_base, status_banner);
    }

    #[test]
    fn untested_notice_is_painted_ahead_of_timing_and_default_notes() {
        let untested = format!("\t{}", t("menu.page_about.untested"));
        let timing = "Applies now\tActive: 60 FPS".to_owned();
        let default = "\tDefault: title".to_owned();

        let mut v = sample();
        v.notes = vec![untested.clone(), timing.clone(), default.clone()];
        let painted = painted_notes(&v.notes);
        assert_eq!(painted.len(), NOTE_ROWS);
        assert_eq!(painted[0], ("", t("menu.page_about.untested")));
        assert_eq!(painted[1], ("Applies now", "Active: 60 FPS"));

        let mut without = v.clone();
        without.notes = vec![timing, default];
        let band = |f: &Frame| -> Vec<[u8; 4]> {
            let y0 = (PAD + LIST_BOTTOM + 2.0).ceil() as usize * f.surface.w as usize;
            let y1 = (PAD + STATUS_TOP - 2.0).floor() as usize * f.surface.w as usize;
            f.surface.px[y0..y1].to_vec()
        };
        let (f_with, _) = laid_out(&v, 1440, 900);
        let (f_without, _) = laid_out(&without, 1440, 900);
        assert_ne!(band(&f_with), band(&f_without), "the untested notice must change the painted help band");
    }

    #[test]
    fn what_frame_generation_says_and_a_missing_dlss_file_fit_the_painted_room_in_every_language() {
        let room = RIGHT - EDGE;
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../locales");
        let mut languages = 0;
        let mut long = Vec::new();
        for file in std::fs::read_dir(dir).expect("locales") {
            let path = file.expect("entry").path();
            let raw = std::fs::read_to_string(&path).expect("locale");
            let word = |key: &str| -> String {
                let line = raw.lines().find_map(|l| l.trim().strip_prefix(&format!("\"{key}\": \"")));
                line.unwrap_or_else(|| panic!("{} has no {key}", path.display())).trim_end_matches(',').trim_end_matches('"').to_owned()
            };
            let active = word("status.fg_dlss_active").replace("{0}", "2");
            assert!(text::measure(&tk::MICRO, 1.0, &word("menu.effect.now")).min((room * 0.45).max(80.0)) + text::measure(&tk::MICRO, 1.0, &active) + 24.0 <= room, "{}: {active}", path.display());
            let folders = "~/games/vesuvite/dlss, ~/.local/share/vesuvite/dlss";
            let file = |key: &str, model: vesuvite_core::dlss_files::Model, then: &str| {
                format!("{} {}", word(key).replace("{0}", model.name).replace("{1}", folders), word(then))
            };
            let mut helps = vec![file("status.dlss_file_missing", vesuvite_core::dlss_files::UPSCALER, "status.dlss_windows_files")];
            helps.extend(["status.fg_file_give", "status.fg_file_give_linux"].map(|then| file("status.fg_file_missing", vesuvite_core::dlss_files::FRAME_GENERATION, then)));
            let sentences = ["needs_dlss", "no_dlss", "only_dlss", "no_camera", "less", "short_of_memory", "screen_too_slow", "off_failures", "off_swapchain", "off_memory"];
            helps.extend(sentences.map(|key| word(&format!("status.fg_{key}"))));
            helps.extend(["setting.frame_generation.about", "setting.frame_generator.about"].map(word));
            for help in helps {
                let mut lines = Vec::new();
                text::wrap(&tk::BODY_SM, HELP_SCALE_CAP, &help, room, 9, &mut lines);
                if lines.len() > 3 {
                    long.push(format!("{}: {} lines: {help}", path.display(), lines.len()));
                }
            }
            // The upscaler's: sentences in the help's place, one beside when a change is taken, and the default's name.
            let offer = word("status.fsr_can_be_chosen");
            let missing = file("status.dlss_file_missing", vesuvite_core::dlss_files::UPSCALER, "status.dlss_windows_files");
            for help in [format!("{missing} {offer}"), format!("{offer} {}", word("status.fsr_untested"))] {
                let mut lines = Vec::new();
                text::wrap(&tk::BODY_SM, HELP_SCALE_CAP, &help, room, 9, &mut lines);
                if lines.len() > 3 {
                    long.push(format!("{}: {} lines: {help}", path.display(), lines.len()));
                }
            }
            let left = text::measure(&tk::MICRO, 1.0, &word("menu.effect.reset")).min((room * 0.45).max(80.0)) + text::measure(&tk::MICRO, 1.0, " · ");
            let own = word("status.own_answers");
            let by_default = word("menu.default.dlss_or_own");
            let row = format!("{} ({by_default})", word("menu.value.default"));
            let listed = format!("{}: {by_default}", word("look.default.layer_name"));
            for (words, wide, room) in [
                (&own, left + text::measure(&tk::MICRO, 1.0, &own), room),
                (&row, text::measure(&tk::ROW_VALUE, 1.0, &row), VALUE_CAP),
                (&listed, text::measure(&tk::ROW, 1.0, &listed), DROPDOWN_W - 44.0),
            ] {
                if wide > room {
                    long.push(format!("{}: {wide:.0} of {room}: {words}", path.display()));
                }
            }
            languages += 1;
        }
        assert_eq!(languages, 10);
        assert!(long.is_empty(), "{}", long.join("\n"));
    }

    #[test]
    fn row_badges_and_clickable_controls_have_valid_hits() {
        let mut v = sample();
        v.lines = vec![
            Line::Heading("PERFORMANCE".into()),
            Line::Row {
                label: "Frame rate".into(),
                value: "60".into(),
                values: vec!["Default".into(), "Uncapped".into(), "30".into(), "60".into()],
                control: Control::Choice,
                dim: false,
                pending: false,
                badge: Some(BadgeKind::Live),
            },
            Line::Row {
                label: "Upscaler".into(),
                value: "DLSS".into(),
                values: vec!["Off".into(), "DLSS".into(), "FSR".into()],
                control: Control::Choice,
                dim: false,
                pending: false,
                badge: Some(BadgeKind::FrameReset),
            },
            Line::Row {
                label: "Console profile".into(),
                value: "Series X".into(),
                values: vec!["Series X".into(), "Series S".into()],
                control: Control::Choice,
                dim: false,
                pending: false,
                badge: Some(BadgeKind::NextStart),
            },
            Line::Row {
                label: "Display mode".into(),
                value: "Borderless".into(),
                values: vec!["Windowed".into(), "Borderless".into()],
                control: Control::Switch(true),
                dim: false,
                pending: true,
                badge: Some(BadgeKind::PendingRestart),
            },
            Line::Row {
                label: "Env locked".into(),
                value: "60".into(),
                values: vec!["Default".into(), "30".into(), "60".into()],
                control: Control::Choice,
                dim: true,
                pending: false,
                badge: Some(BadgeKind::Env),
            },
        ];
        v.picked = 1;
        let (_, hits) = laid_out(&v, 1440, 900);
        assert!(has(&hits, |h| h == DockHit::OpenChoice(1)));
        assert!(has(&hits, |h| h == DockHit::OpenChoice(2)));
        assert!(!has(&hits, |h| h == DockHit::OpenChoice(3)));
        assert!(!has(&hits, |h| h == DockHit::OpenChoice(5)));
        for &(r, h) in &hits.items {
            if matches!(h, DockHit::OpenChoice(_)) {
                assert_eq!(hits.at(r.x + r.w / 2.0, r.y + r.h / 2.0), Some(h));
            }
        }

        v.options = (0..10).map(|i| (format!("Option {i}"), i == 4)).collect();
        v.choosing = Some(4);
        v.dropdown_scroll = 3;
        let (_, dd_hits) = laid_out(&v, 1440, 900);
        let backdrop_pos = dd_hits
            .items
            .iter()
            .position(|&(_, h)| h == DockHit::DropdownBackdrop)
            .expect("dropdown backdrop");
        let option_positions: Vec<(usize, u16)> = dd_hits
            .items
            .iter()
            .enumerate()
            .filter_map(|(pos, &(_, h))| match h {
                DockHit::Option(k) => Some((pos, k)),
                _ => None,
            })
            .collect();
        assert_eq!(option_positions.len(), OPTIONS_SHOWN);
        assert!(option_positions.iter().all(|&(pos, _)| pos > backdrop_pos));
        let option_ids: Vec<u16> = option_positions.iter().map(|&(_, k)| k).collect();
        assert_eq!(option_ids, vec![3, 4, 5, 6, 7, 8]);
        let backdrop_rect = dd_hits.items[backdrop_pos].0;
        assert_eq!(
            dd_hits.at(backdrop_rect.x + 8.0, backdrop_rect.y + 8.0),
            Some(DockHit::DropdownBackdrop)
        );
        let first_opt_rect = dd_hits.items[option_positions[0].0].0;
        assert_eq!(
            dd_hits.at(
                first_opt_rect.x + first_opt_rect.w / 2.0,
                first_opt_rect.y + first_opt_rect.h / 2.0,
            ),
            Some(DockHit::Option(3))
        );

        let mut modal_yes = sample();
        modal_yes.ask_reset = true;
        modal_yes.reset_focus_yes = true;
        let mut modal_no = modal_yes.clone();
        modal_no.reset_focus_yes = false;
        let (f_yes, h_yes) = laid_out(&modal_yes, 1440, 900);
        let (f_no, h_no) = laid_out(&modal_no, 1440, 900);
        assert_ne!(f_yes.surface.px, f_no.surface.px);
        assert!(has(&h_yes, |h| h == DockHit::ResetYes) && has(&h_yes, |h| h == DockHit::ResetNo));
        assert!(has(&h_no, |h| h == DockHit::ResetYes) && has(&h_no, |h| h == DockHit::ResetNo));
    }

    #[test]
    fn dropdown_options_are_hit_last() {
        let mut v = sample();
        v.choosing = Some(1);
        let (_, hits) = laid_out(&v, 1440, 900);
        let last = hits.items.last().expect("hits").1;
        assert!(matches!(last, DockHit::Option(_)));
        let options = hits
            .items
            .iter()
            .filter(|&&(_, h)| matches!(h, DockHit::Option(_)))
            .count();
        assert_eq!(options, v.options.len());
    }

    #[test]
    fn reset_modal_shadows_the_dock() {
        let mut v = sample();
        v.ask_reset = true;
        let (_, hits) = laid_out(&v, 1440, 900);
        assert!(has(&hits, |h| h == DockHit::ResetYes) && has(&hits, |h| h == DockHit::ResetNo));
        for &(r, h) in &hits.items {
            if h == DockHit::Close {
                let at = hits.at(r.x + r.w / 2.0, r.y + r.h / 2.0);
                assert!(
                    matches!(at, Some(DockHit::ResetNo)),
                    "the scrim catches the close button's spot"
                );
            }
        }
    }

    #[test]
    fn veprof_action_pills_and_disabled_hits() {
        let mut enabled = sample();
        enabled.lines = vec![
            Line::Heading("PROFILER".into()),
            row(
                "Leistungsaufzeichnung",
                "Aufzeichnung beenden und speichern 123:45",
                &["Aufzeichnung beenden und speichern 123:45"],
                Control::Choice,
                false,
                false,
            ),
            row(
                "GPU gölgelendirici süreleri",
                "Wird gespeichert…",
                &["Wird gespeichert…"],
                Control::Choice,
                false,
                false,
            ),
        ];
        enabled.picked = 1;
        enabled.notes = vec![
            "Recording vesuvite-1700000000-12.veprof".into(),
            "Dropped samples 42".into(),
            "Set by VSV_CARD_TIMES.".into(),
        ];
        let painted = painted_notes(&enabled.notes);
        assert_eq!(painted.len(), NOTE_ROWS);
        assert_eq!(painted[0], ("", "Recording vesuvite-1700000000-12.veprof"));
        assert_eq!(painted[1], ("", "Dropped samples 42"));

        for (w, h, scale) in [(1440u32, 900u32, 1.0f32), (1280, 600, 1.5)] {
            let (frame, hits) = laid_out_scaled(&enabled, w, h, scale, (4096, 4096));
            let (x0, y0) = (frame.at.0 as f32, frame.at.1 as f32);
            for &(r, _) in &hits.items {
                assert!(
                    r.x >= x0
                        && r.y >= y0
                        && r.right() <= x0 + frame.surface.w as f32
                        && r.bottom() <= y0 + frame.surface.h as f32
                );
            }
            for id in [1u16, 2] {
                let &(row_rect, _) = hits
                    .items
                    .iter()
                    .find(|&&(_, h)| h == DockHit::Row(id))
                    .expect("action row hit");
                let &(pill_rect, _) = hits
                    .items
                    .iter()
                    .find(|&&(_, h)| h == DockHit::Toggle(id))
                    .expect("enabled action pill hit");
                assert!(pill_rect.w > 0.0 && pill_rect.h > 0.0);
                assert!(pill_rect.x > row_rect.x + 100.0 * scale.min(1.0));
                assert_eq!(
                    hits.at(pill_rect.x + pill_rect.w / 2.0, pill_rect.y + pill_rect.h / 2.0),
                    Some(DockHit::Toggle(id))
                );
                assert_eq!(
                    hits.at(row_rect.x + 16.0, row_rect.y + row_rect.h / 2.0),
                    Some(DockHit::Row(id))
                );
                assert!(!has(&hits, |h| matches!(
                    h,
                    DockHit::OpenChoice(i) | DockHit::Prev(i) | DockHit::Next(i) if i == id
                )));
            }
        }

        let mut disabled = enabled.clone();
        disabled.lines = vec![
            Line::Heading("PROFILER".into()),
            row(
                "Przechwytywanie wydajności",
                "Wird gestartet…",
                &["Wird gestartet…"],
                Control::Choice,
                true,
                false,
            ),
            row(
                "GPU shader timings",
                "Off",
                &["Off"],
                Control::Choice,
                true,
                false,
            ),
        ];
        let (_, disabled_hits) = laid_out(&disabled, 1440, 900);
        assert!(has(&disabled_hits, |h| h == DockHit::Row(1)));
        assert!(has(&disabled_hits, |h| h == DockHit::Row(2)));
        assert!(!has(&disabled_hits, |h| matches!(h, DockHit::Toggle(1) | DockHit::Toggle(2))));

        let mut with_error = enabled.clone();
        with_error.foot_note = Some(
            "Aufzeichnung fehlgeschlagen (write: vesuvite-1700000000-12.veprof: No space left on device while flushing final gzip trailer)"
                .into(),
        );
        with_error.note_kind = NoteKind::Error;
        let (f_plain, _) = laid_out(&enabled, 1440, 900);
        let (f_err, err_hits) = laid_out(&with_error, 1440, 900);
        assert_eq!(f_plain.surface.w, f_err.surface.w);
        assert_eq!(f_plain.surface.h, f_err.surface.h);
        assert!(
            f_err
                .surface
                .px
                .iter()
                .all(|p| p[0] <= p[3] && p[1] <= p[3] && p[2] <= p[3])
        );
        let band = |f: &Frame, y0_ref: f32, y1_ref: f32| -> Vec<[u8; 4]> {
            let y0 = ((PAD + y0_ref).ceil() as u32).min(f.surface.h);
            let y1 = ((PAD + y1_ref).floor() as u32).min(f.surface.h);
            let mut out = Vec::new();
            for y in y0..y1 {
                let row_start = y as usize * f.surface.w as usize;
                out.extend_from_slice(&f.surface.px[row_start..row_start + f.surface.w as usize]);
            }
            out
        };
        assert_eq!(
            band(&f_plain, LIST_BOTTOM + 2.0, STATUS_TOP - 2.0),
            band(&f_err, LIST_BOTTOM + 2.0, STATUS_TOP - 2.0)
        );
        assert_ne!(
            band(&f_plain, STATUS_TOP + 2.0, FOOT_TOP - 2.0),
            band(&f_err, STATUS_TOP + 2.0, FOOT_TOP - 2.0)
        );
        assert!(has(&err_hits, |h| h == DockHit::Toggle(1)));
    }

    #[test]
    fn every_hit_is_inside_the_frame() {
        let (frame, hits) = laid_out(&sample(), 1920, 1080);
        let (x0, y0) = (frame.at.0 as f32, frame.at.1 as f32);
        for &(r, _) in &hits.items {
            assert!(
                r.x >= x0
                    && r.y >= y0
                    && r.right() <= x0 + frame.surface.w as f32
                    && r.bottom() <= y0 + frame.surface.h as f32
            );
        }
        assert!(
            frame
                .surface
                .px
                .iter()
                .all(|p| p[0] <= p[3] && p[1] <= p[3] && p[2] <= p[3])
        );
    }

    fn zh() -> View {
        let mut v = sample();
        v.chinese = true;
        v.title = "快速设置".into();
        v.tabs = ["显示", "画质", "内存", "控制", "分享"]
            .map(String::from)
            .to_vec();
        v.tab = 1;
        v.lines = vec![
            Line::Heading("显示".into()),
            row(
                "显示模式",
                "无边框窗口",
                &["窗口", "无边框窗口", "独占全屏"],
                Control::Choice,
                false,
                false,
            ),
            row(
                "垂直同步",
                "开",
                &["关", "开"],
                Control::Switch(true),
                false,
                true,
            ),
            row(
                "重新启动游戏",
                "重新启动",
                &["重新启动"],
                Control::Choice,
                false,
                false,
            ),
        ];
        v.picked = 1;
        v.help_title = "显示模式".into();
        v.help_text = "选择游戏的窗口方式。独占全屏通常延迟最低，无边框窗口切换最快。".into();
        v.words.reset_title = "重置此页？".into();
        v.words.reset_text = "此页的所有设置都将恢复为默认值。".into();
        v.words.yes = "重置".into();
        v.words.no = "取消".into();
        v
    }

    #[test]
    #[ignore = "writes pictures; run with VSV_OVERLAY_RENDERS"]
    fn dock_previews() {
        let dir =
            std::path::PathBuf::from(std::env::var_os("VSV_OVERLAY_RENDERS").unwrap_or_else(
                || "/opt/vesuvite-lab/vesuvite-design/overlay-renders".into(),
            ));
        let mut choosing = sample();
        choosing.choosing = Some(1);
        let mut reset = sample();
        reset.ask_reset = true;
        let mut noted = sample();
        noted.foot_note = Some("Restart armed: press again to restart the game.".into());
        noted.note_kind = NoteKind::Error;
        let cases: [(&str, View); 5] = [
            ("", sample()),
            ("-choosing", choosing),
            ("-reset", reset),
            ("-zh-CN", zh()),
            ("-note", noted),
        ];
        for (w, h) in [(1440u32, 900u32), (1920, 1080), (3840, 2160)] {
            for (name, v) in &cases {
                let (frame, hits) = laid_out(v, w, h);
                assert!(!hits.is_empty());
                let mut shot = png::backdrop(w, h);
                png::composite_over(&mut shot, w, &frame.surface, frame.at);
                png::write_rgba(
                    &dir.join(format!("f10-dock{name}-{w}x{h}.png")),
                    w,
                    h,
                    png::pixels_as_bytes(&shot),
                )
                .expect("write preview");
                let (_, _, raw) = paint_rgba(v, w, h);
                png::write_rgba(
                    &dir.join(format!("f10-dock{name}-{w}x{h}-rgba.png")),
                    w,
                    h,
                    png::pixels_as_bytes(&raw),
                )
                .expect("write raw preview");
            }
        }
    }
}
