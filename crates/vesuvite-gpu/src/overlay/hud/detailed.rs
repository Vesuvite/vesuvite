//! Detailed F9 HUD telemetry card painter: header, metrics, hitch graph, frame split, VRAM meter, pipelines.

use vesuvite_core::i18n;

use super::compact::{Card, Scale, coverage, finite, gb, tinted};
use super::model::{HudLabels, HudSnapshot, POOL_GROUPS};
#[cfg(test)]
use super::model::CpuTime;
use crate::overlay::frame_split::{self, GpuTime, Limit};
use crate::overlay::panels;
use crate::overlay::ui::geom::Rect;
use crate::overlay::ui::shape;
use crate::overlay::ui::surface::{Frame, OutputKey, Surface};
use crate::overlay::ui::text;
use crate::overlay::ui::tokens::{
    CALCITE_50, CALCITE_300, CALCITE_500, CALCITE_700, HUD_CARD_BG, LABEL, MAGMA_300, MAGMA_400, MAGMA_500, MAGMA_900,
    MICRO, MONO_CODE, MONO_METRIC, OBSIDIAN_700, OBSIDIAN_800, OBSIDIAN_950, OXIDE_300, QUARTZ_300, QUARTZ_400,
    RADIUS_PILL, RADIUS_SM, RADIUS_XS, RIM_14, Rgba, VES_300, VES_400, VES_500, BODY_SM,
};

const W: f32 = 384.0;
const H: f32 = 512.0;
const LEFT: f32 = 12.0;
const RIGHT: f32 = 372.0;
const INNER_W: f32 = RIGHT - LEFT;
const GRAPH_Y: f32 = 76.0;
const GRAPH_H: f32 = 96.0;
const PLOT_TOP: f32 = 88.0;
const PLOT_BOTTOM: f32 = 168.0;
const SLOTS: usize = 120;
const SLOT_W: f32 = 3.0;
const BAR_W: f32 = 2.0;
const MIN_SCALE_MS: f32 = 33.3;
const HITCH_RATIO: f32 = 1.5;
const CHIP_END: f32 = 16.0;
const SIDE_X: f32 = 48.0;
const CPU_BAR_Y: f32 = 244.0;
const GPU_BAR_Y: f32 = 278.0;
const RECORD_COLOR: Rgba = QUARTZ_400;
const SUBMIT_COLOR: Rgba = CALCITE_300;
const ACTIVE_COLOR: Rgba = VES_500;
const WAITING_COLOR: Rgba = MAGMA_400;
const POOL_COLORS: [Rgba; 5] = [VES_500, QUARTZ_400, MAGMA_400, VES_300, CALCITE_500];
const POOL_NAMES: [&str; 5] = ["hud.pool.streamed", "hud.pool.textures", "hud.pool.geometry", "hud.pool.rt", "hud.pool.other"];

pub(super) fn paint(s: &HudSnapshot, l: &HudLabels, out: OutputKey, f: &mut Frame) {
    build(s, l, out, f);
}

fn build(snap: &HudSnapshot, l: &HudLabels, out: OutputKey, f: &mut Frame) -> Card {
    let mut c = Card::new(Scale::of(out), out, panels::sides(), W, H);
    c.begin(out, f);
    let s = &mut f.surface;
    c.chrome(s, tinted(HUD_CARD_BG), RIM_14);
    header(&mut c, s, l);
    metrics(&mut c, s, snap);
    graph(&mut c, s, snap);
    lows(&mut c, s, snap);
    split(&mut c, s, snap);
    vram(&mut c, s, snap);
    pipelines(&mut c, s, snap);
    system(&mut c, s, snap);
    c
}

fn divider(c: &Card, s: &mut Surface, y: f32) {
    shape::fill_round_rect(s, c.rect(LEFT, y, INNER_W, 1.0), 0.0, OBSIDIAN_700);
}

fn header(c: &mut Card, s: &mut Surface, l: &HudLabels) {
    let sc = c.sc;
    c.prism(s, LEFT, 15.0, 14.0, VES_300);
    let base = c.mid_baseline(12.0, 20.0, &LABEL);
    let full = i18n::text("hud.title").to_uppercase();
    let mut buf = String::new();
    let title = text::ellipsize(&LABEL, sc.sy, &full, 200.0 * sc.sx, &mut buf);
    let title_x = c.x(LEFT + 22.0);
    let title_w = c.put(s, title_x, base, &LABEL, CALCITE_500, title);
    let names: Vec<&str> = [l.profile.as_str(), l.upscaler.as_str()].into_iter().filter(|n| !n.is_empty()).collect();
    if names.is_empty() {
        return;
    }
    let label = names.join(" · ");
    let room = (RIGHT - (LEFT + 22.0) - title_w / sc.sx - 12.0 - 16.0).max(0.0) * sc.sx;
    let mut cut = String::new();
    let shown = text::ellipsize(&MICRO, sc.sy, &label, room, &mut cut);
    let pill_w = sc.measure(&MICRO, shown) / sc.sx + 16.0;
    let pill = c.rect(RIGHT - pill_w, 12.0, pill_w, 20.0);
    shape::fill_round_rect(s, pill, RADIUS_PILL, OBSIDIAN_800);
    shape::stroke_round_rect(s, pill, RADIUS_PILL, sc.hair(), OBSIDIAN_700);
    let base = c.mid_baseline(12.0, 20.0, &MICRO);
    c.put(s, pill.x + 8.0 * sc.sx, base, &MICRO, CALCITE_300, shown);
}

fn metrics(c: &mut Card, s: &mut Surface, snap: &HudSnapshot) {
    let sc = c.sc;
    let base = c.mid_baseline(40.0, 28.0, &MONO_METRIC);
    let mut x = c.x(LEFT);
    x += c.put(s, x, base, &MONO_METRIC, VES_300, &format!("{:.0}", finite(snap.fps, 9999.0)));
    let word = format!(" {}", i18n::text(if snap.screen_fps.is_some() { "hud.rendered" } else { "hud.fps" }).to_uppercase());
    x += c.put(s, x, base, &LABEL, CALCITE_500, &word);
    if let Some(fg) = snap.screen_fps {
        x += 12.0 * sc.sx;
        c.put(s, x, base, &LABEL, QUARTZ_300, &format!("{:.0} {}", finite(fg, 9999.0), i18n::text("hud.presented").to_uppercase()));
    }
    let ms = format!("{:.1} ms", finite(snap.frame_ms, 999.9));
    c.put_right(s, c.x(RIGHT), base, &MONO_METRIC, CALCITE_50, &ms);
}

fn bar_color(ms: f32, median: f32) -> Rgba {
    if median > 0.0 && ms > HITCH_RATIO * median { MAGMA_400 } else { VES_400 }
}

fn graph_scale(bars: &[f32]) -> f32 {
    bars.iter().copied().filter(|v| v.is_finite()).fold(MIN_SCALE_MS, f32::max)
}

/// The pixel rect of the graph bar in `slot` (0 is the oldest of the 120) for a frame time against the scale.
fn bar_rect(c: &Card, slot: usize, ms: f32, scale_ms: f32) -> Rect {
    let h = (ms / scale_ms * (PLOT_BOTTOM - PLOT_TOP)).clamp(0.0, PLOT_BOTTOM - PLOT_TOP);
    c.rect(LEFT + slot as f32 * SLOT_W, PLOT_BOTTOM - h, BAR_W, h)
}

fn graph(c: &mut Card, s: &mut Surface, snap: &HudSnapshot) {
    let sc = c.sc;
    let well = c.rect(LEFT, GRAPH_Y, INNER_W, GRAPH_H);
    shape::fill_round_rect(s, well, RADIUS_SM * sc.sy, OBSIDIAN_950.alpha(153));
    let n = usize::from(snap.bar_count).min(SLOTS).min(snap.bars.len());
    let bars = &snap.bars[..n];
    let scale_ms = graph_scale(bars);
    for (i, &ms) in bars.iter().enumerate() {
        if ms.is_finite() && ms > 0.0 {
            shape::fill_round_rect(s, bar_rect(c, SLOTS - n + i, ms, scale_ms), 0.0, bar_color(ms, snap.median_ms));
        }
    }
    for (ms, label) in [(16.7, "16.7 ms"), (33.3, "33.3 ms")] {
        let y = PLOT_BOTTOM - ms / scale_ms * (PLOT_BOTTOM - PLOT_TOP);
        let line_y = c.y(y).floor() + sc.hair() * 0.5;
        shape::dashed_hline(s, well.x, well.right(), line_y, 4.0 * sc.sx, 3.0 * sc.sx, sc.hair(), OBSIDIAN_700);
        let base = (c.y(y) - 3.0 * sc.sy).round();
        c.put(s, c.x(LEFT + 4.0), base, &MICRO, CALCITE_700, label);
    }
}

fn rate(ms: f32) -> String {
    if ms.is_finite() && ms > 0.0 { format!("{:.0}", 1000.0 / ms) } else { "-".to_owned() }
}

fn lows_parts(lows: Option<[f32; 3]>) -> Vec<(String, Rgba)> {
    let (one, tenth, longest) = match lows {
        Some([one, tenth, longest]) => (rate(one), rate(tenth), format!("{:.1}", finite(longest, 9999.9))),
        None => ("-".to_owned(), "-".to_owned(), "-".to_owned()),
    };
    let sep = || (" · ".to_owned(), CALCITE_700);
    let mut parts = vec![
        ("1% ".to_owned(), CALCITE_300),
        (one, CALCITE_50),
        sep(),
        ("0.1% ".to_owned(), CALCITE_300),
        (tenth, CALCITE_50),
        sep(),
        ("max ".to_owned(), CALCITE_300),
        (longest, CALCITE_50),
    ];
    if lows.is_some() {
        parts.push((" ms".to_owned(), CALCITE_300));
    }
    parts
}

fn lows(c: &mut Card, s: &mut Surface, snap: &HudSnapshot) {
    let base = c.mid_baseline(180.0, 16.0, &MONO_CODE);
    let x = c.x(LEFT);
    c.line(s, x, base, &MONO_CODE, &lows_parts(snap.lows));
}

fn fill_clipped(s: &mut Surface, clip: Rect, radius: f32, seg: Rect, color: Rgba) {
    let (x0, y0) = (seg.x.max(0.0) as i32, seg.y.max(0.0) as i32);
    let (x1, y1) = (seg.right().min(s.w as f32) as i32, seg.bottom().min(s.h as f32) as i32);
    for y in y0..y1 {
        for x in x0..x1 {
            let cov = coverage(x as f32 + 0.5, y as f32 + 0.5, clip, radius);
            if cov > 0.0 {
                let a = (f32::from(color.0[3]) * cov).round() as u8;
                s.blend_pixel(x, y, color.alpha(a).premul());
            }
        }
    }
}

/// Draws consecutive segments whose fractions of the track width are given, clipped to the rounded track.
fn stack(s: &mut Surface, track: Rect, radius: f32, parts: &[(f32, Rgba)]) {
    let (mut cum, mut left) = (0.0f32, track.x);
    for &(frac, color) in parts {
        if frac.is_nan() || frac <= 0.0 {
            continue;
        }
        cum = (cum + frac).min(1.0);
        let right = (track.x + cum * track.w).round().max(left);
        if right > left {
            fill_clipped(s, track, radius, Rect::new(left, track.y, right - left, track.h), color);
            left = right;
        }
    }
}

fn section_label(c: &mut Card, s: &mut Surface, key: &str, base: f32) {
    let x = c.x(LEFT);
    c.put(s, x, base, &LABEL, CALCITE_500, &i18n::text(key).to_uppercase());
}

/// Draws a dot, a name and a value at pixel (x, reference y) within max_w pixels and returns the pixel x where it ends.
fn legend_item(c: &mut Card, s: &mut Surface, (x, y): (f32, f32), color: Rgba, (label, value): (&str, &str), max_w: f32) -> f32 {
    let sc = c.sc;
    let base = c.mid_baseline(y, 16.0, &MONO_CODE);
    c.dot(s, (x - c.x(0.0)) / sc.sx, y + 5.0, 6.0, color);
    let value_w = sc.measure(&MONO_CODE, value);
    let space_w = sc.measure(&MONO_CODE, " ");
    let mut buf = String::new();
    let name = text::ellipsize(&MONO_CODE, sc.sy, label, (max_w - 12.0 * sc.sx - value_w - space_w).max(0.0), &mut buf);
    let name_w = c.put(s, x + 12.0 * sc.sx, base, &MONO_CODE, CALCITE_300, name);
    let value_x = x + 12.0 * sc.sx + name_w + space_w;
    value_x + c.put(s, value_x, base, &MONO_CODE, CALCITE_50, value)
}

fn limit_text(limit: Option<Limit>) -> String {
    let side = match limit {
        Some(Limit::Cpu) => "CPU",
        Some(Limit::Gpu) => "GPU",
        Some(Limit::Both) => i18n::text("hud.limited_both"),
        None => "-",
    };
    i18n::format("hud.limited_by", &[&side])
}

fn time_text(ms: Option<f32>) -> String {
    ms.map_or_else(|| "-".to_owned(), |v| format!("{:.1} ms", finite(v, 9999.0)))
}

/// One side's bar on the shared scale: `parts` run from the left and `end` stands at the right edge.
struct SideBar<'a> {
    name: &'a str,
    parts: &'a [(f32, Rgba)],
    end: (f32, Rgba),
    legend: [(&'a str, Option<f32>, Rgba); 2],
}

fn side_track(c: &Card, y: f32) -> Rect {
    c.rect(SIDE_X, y, RIGHT - SIDE_X, 8.0)
}

fn side(c: &mut Card, s: &mut Surface, y: f32, scale_ms: f32, bar: &SideBar) {
    let sc = c.sc;
    let base = c.mid_baseline(y - 4.0, 16.0, &LABEL);
    let x = c.x(LEFT);
    c.put(s, x, base, &LABEL, CALCITE_300, bar.name);
    let track = side_track(c, y);
    let radius = RADIUS_XS * sc.sy;
    shape::fill_round_rect(s, track, radius, OBSIDIAN_700);
    let frac = |ms: f32| if scale_ms > 0.0 { finite(ms / scale_ms, 1.0) } else { 0.0 };
    let w = (frac(bar.end.0) * track.w).round();
    if w > 0.0 {
        fill_clipped(s, track, radius, Rect::new(track.right() - w, track.y, w, track.h), bar.end.1);
    }
    let parts: Vec<(f32, Rgba)> = bar.parts.iter().map(|&(ms, color)| (frac(ms), color)).collect();
    stack(s, track, radius, &parts);
    let (x, right, gap) = (c.x(SIDE_X), c.x(RIGHT), 12.0 * sc.sx);
    let [first, second] = bar.legend.map(|(label, ms, color)| (label, time_text(ms), color));
    let second_w = gap + sc.measure(&MONO_CODE, &format!("{} {}", second.0, second.1));
    let room = (right - x - gap - second_w).max((right - x) * 0.5);
    let end = legend_item(c, s, (x, y + 10.0), first.2, (first.0, &first.1), room) + gap;
    legend_item(c, s, (end, y + 10.0), second.2, (second.0, &second.1), right - end);
}

/// The CPU's and the GPU's bar, each on the frame's own time: they run at once, so they are never added up.
fn split(c: &mut Card, s: &mut Surface, snap: &HudSnapshot) {
    divider(c, s, 208.0);
    let base = c.mid_baseline(220.0, 16.0, &MONO_CODE);
    section_label(c, s, "hud.frame_split", base);
    let right = c.x(RIGHT);
    c.put_right(s, right, base, &MONO_CODE, CALCITE_50, &limit_text(frame_split::limit(snap.gpu_busy_pct)));
    let frame_ms = finite(snap.frame_ms, 9999.0);
    let (record, submit) = (snap.cpu.map(|t| t.record_ms), snap.cpu.map(|t| t.submit_ms));
    side(c, s, CPU_BAR_Y, frame_ms, &SideBar {
        name: "CPU",
        parts: &[(record.unwrap_or(0.0), RECORD_COLOR), (submit.unwrap_or(0.0), SUBMIT_COLOR)],
        end: (0.0, SUBMIT_COLOR),
        legend: [(i18n::text("hud.cpu_record"), record, RECORD_COLOR), (i18n::text("hud.cpu_submit"), submit, SUBMIT_COLOR)],
    });
    let gpu = GpuTime::of(frame_ms, snap.gpu_busy_pct, snap.gpu_measured_ms);
    let active = i18n::text(if gpu.measured { "hud.gpu_measured" } else { "hud.gpu_active" });
    side(c, s, GPU_BAR_Y, frame_ms, &SideBar {
        name: "GPU",
        parts: &[(gpu.active_ms.unwrap_or(0.0), ACTIVE_COLOR)],
        end: (gpu.waiting_ms.unwrap_or(0.0), WAITING_COLOR),
        legend: [(active, gpu.active_ms, ACTIVE_COLOR), (i18n::text("hud.gpu_waiting"), gpu.waiting_ms, WAITING_COLOR)],
    });
}

fn vram_color(used: u64, target: u64, budget: u64) -> Rgba {
    if budget > 0 && used > budget {
        OXIDE_300
    } else if target > 0 && used > target {
        MAGMA_300
    } else {
        CALCITE_50
    }
}

fn vram(c: &mut Card, s: &mut Surface, snap: &HudSnapshot) {
    let sc = c.sc;
    divider(c, s, 312.0);
    let base = c.mid_baseline(324.0, 16.0, &MONO_CODE);
    section_label(c, s, "hud.vram", base);
    let figures = format!("{:.1} / {:.1} GB", gb(snap.vram_used), gb(snap.vram_budget));
    let color = vram_color(snap.vram_used, snap.vram_target, snap.vram_budget);
    c.put_right(s, c.x(RIGHT), base, &MONO_CODE, color, &figures);
    let track = c.rect(LEFT, 342.0, INNER_W, 8.0);
    let radius = RADIUS_XS * sc.sy;
    shape::fill_round_rect(s, track, radius, OBSIDIAN_700);
    let total: u64 = snap.pools.iter().sum();
    let span = snap.vram_budget.max(total).max(1) as f64;
    let parts: Vec<(f32, Rgba)> = POOL_GROUPS.iter().map(|&g| ((snap.pools[g as usize] as f64 / span) as f32, POOL_COLORS[g as usize])).collect();
    stack(s, track, radius, &parts);
    if snap.vram_target > 0 {
        let at = (snap.vram_target as f64 / span).min(1.0) as f32;
        let tick = c.rect(LEFT + at * INNER_W - 1.0, 339.0, 2.0, 14.0);
        shape::fill_round_rect(s, tick, 0.0, MAGMA_400);
    }
    let col_w = INNER_W / 3.0;
    for (i, &g) in POOL_GROUPS.iter().enumerate() {
        let (col, row) = ((i % 3) as f32, (i / 3) as f32);
        let y = 358.0 + row * 18.0;
        let x = c.x(LEFT + col * col_w);
        let value = format!("{:.1}", gb(snap.pools[g as usize]));
        let name = i18n::text(POOL_NAMES[g as usize]);
        let chip_base = c.mid_baseline(y, 16.0, &BODY_SM);
        c.dot(s, LEFT + col * col_w, y + 5.0, 6.0, POOL_COLORS[g as usize]);
        let value_w = sc.measure(&MONO_CODE, &value);
        let room = ((col_w - CHIP_END) * sc.sx - 12.0 * sc.sx - value_w - 6.0 * sc.sx).max(0.0);
        let mut buf = String::new();
        let shown = text::ellipsize(&BODY_SM, sc.sy, name, room, &mut buf);
        c.put(s, x + 12.0 * sc.sx, chip_base, &BODY_SM, CALCITE_300, shown);
        let value_base = c.mid_baseline(y, 16.0, &MONO_CODE);
        c.put_right(s, x + (col_w - CHIP_END) * sc.sx, value_base, &MONO_CODE, CALCITE_50, &value);
    }
}

fn pipelines(c: &mut Card, s: &mut Surface, snap: &HudSnapshot) {
    let sc = c.sc;
    divider(c, s, 404.0);
    let base = c.mid_baseline(416.0, 20.0, &MONO_CODE);
    section_label(c, s, "perf.pipelines", base);
    let name_w = sc.measure(&LABEL, &i18n::text("perf.pipelines").to_uppercase());
    let value_x = c.x(LEFT) + name_w + 8.0 * sc.sx;
    let ready = i18n::format("hud.pipelines_ready", &[&snap.pipelines_ready]);
    let value_w = c.put(s, value_x, base, &MONO_CODE, CALCITE_50, &ready);
    let (now, queued) = snap.compiling;
    if now == 0 && queued == 0 {
        return;
    }
    let detail = i18n::format("perf.compiling_detail", &[&now, &queued]);
    let used = (value_x + value_w - c.x(0.0)) / sc.sx;
    let room = (RIGHT - used - 12.0 - 16.0).max(0.0) * sc.sx;
    let mut buf = String::new();
    let shown = text::ellipsize(&MICRO, sc.sy, &detail, room, &mut buf);
    let pill_w = sc.measure(&MICRO, shown) / sc.sx + 16.0;
    let pill = c.rect(RIGHT - pill_w, 416.0, pill_w, 20.0);
    shape::fill_round_rect(s, pill, RADIUS_PILL, MAGMA_900);
    shape::stroke_round_rect(s, pill, RADIUS_PILL, sc.hair(), MAGMA_500);
    let pill_base = c.mid_baseline(416.0, 20.0, &MICRO);
    c.put(s, pill.x + 8.0 * sc.sx, pill_base, &MICRO, MAGMA_300, shown);
}

fn system(c: &mut Card, s: &mut Surface, snap: &HudSnapshot) {
    let sc = c.sc;
    let busy = snap.gpu_busy_pct.map_or_else(|| "-".to_owned(), |p| format!("{:.0}%", finite(p, 100.0)));
    let rows = [("Commit".to_owned(), format!("{:.1} GB", gb(snap.commit_bytes))), (i18n::text("hud.gpu_busy").to_owned(), busy)];
    for (i, (label, value)) in rows.iter().enumerate() {
        let y = 448.0 + i as f32 * 20.0;
        let base = c.mid_baseline(y, 16.0, &MONO_CODE);
        let value_w = c.put_right(s, c.x(RIGHT), base, &MONO_CODE, CALCITE_50, value);
        let mut buf = String::new();
        let room = (INNER_W * sc.sx - value_w - 12.0 * sc.sx).max(0.0);
        let shown = text::ellipsize(&MONO_CODE, sc.sy, label, room, &mut buf);
        let x = c.x(LEFT);
        c.put(s, x, base, &MONO_CODE, CALCITE_300, shown);
    }
}

#[cfg(test)]
pub(super) fn sample() -> HudSnapshot {
    let mut bars = [0.0f32; SLOTS];
    let mut seed = 0x2545_F491u32;
    for (i, bar) in bars.iter_mut().enumerate() {
        seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        *bar = 9.6 + (seed >> 16) as f32 / 65_536.0 * 2.4;
        if matches!(i, 23 | 58 | 59 | 91) {
            *bar = 24.1 + (i % 7) as f32 * 1.4;
        }
    }
    bars[104] = 33.8;
    let gib = |v: f64| (v * (1u64 << 30) as f64) as u64;
    HudSnapshot {
        fps: 94.0,
        frame_ms: 10.6,
        screen_fps: Some(188.0),
        fg_times: 2,
        bars,
        bar_count: SLOTS as u16,
        median_ms: 10.6,
        lows: Some([14.1, 17.2, 33.8]),
        gpu_busy_pct: Some(78.0),
        gpu_measured_ms: None,
        cpu: Some(CpuTime { record_ms: 7.1, submit_ms: 2.4 }),
        vram_used: gib(8.9),
        vram_target: gib(9.4),
        vram_budget: gib(10.0),
        pools: [gib(3.2), gib(3.9), gib(0.9), gib(0.3), gib(0.6)],
        commit_bytes: gib(14.2),
        pipelines_ready: 12_408,
        compiling: (3, 17),
        recording_ms: Some(754_000),
        small_detail: true,
    }
}

#[cfg(test)]
pub(super) fn sample_labels() -> HudLabels {
    HudLabels { profile: "Series X".to_owned(), upscaler: "DLSS Quality".to_owned() }
}

#[cfg(test)]
mod tests {
    use super::super::{badge, compact, hint};
    use super::*;
    use crate::overlay::ui::png;
    use std::path::PathBuf;

    const OUT: OutputKey = OutputKey { width: 1920, height: 1080, squeeze: (4096, 4096) };

    fn render(snap: &HudSnapshot, labels: &HudLabels) -> (Card, Frame) {
        let mut f = Frame::default();
        let card = build(snap, labels, OUT, &mut f);
        (card, f)
    }

    fn pixel(f: &Frame, x: f32, y: f32) -> [u8; 4] {
        f.surface.px[y as usize * f.surface.w as usize + x as usize]
    }

    #[test]
    fn card_fits_the_reference_box_plus_shadow_padding() {
        let (card, f) = render(&sample(), &sample_labels());
        let sc = card.sc;
        assert_eq!(card.body.w, (W * sc.sx).round());
        assert_eq!(card.body.h, (H * sc.sy).round());
        assert!(card.body.x >= 18.0 * sc.sx && card.body.y >= 18.0 * sc.sy);
        assert!(f.surface.w as f32 >= card.body.right() + 18.0 * sc.sx);
        assert!(f.surface.h as f32 >= card.body.bottom() + 24.0 * sc.sy);
        assert!(f.surface.w as f32 <= (W + 2.0 * 19.0) * sc.sx && f.surface.h as f32 <= (H + 18.0 + 25.0) * sc.sy);
    }

    #[test]
    fn text_stays_inside_the_padded_card_and_never_overlaps() {
        let mut worst = sample();
        worst.fps = 123_456.0;
        worst.frame_ms = 99_999.0;
        worst.vram_used = 99 << 30;
        worst.pipelines_ready = u64::MAX;
        worst.compiling = (u32::MAX, u32::MAX);
        let labels = HudLabels { profile: "Series X Enhanced Ultra Edition".to_owned(), upscaler: "DLSS Ray Reconstruction Balanced".to_owned() };
        for (snap, labels) in [(sample(), sample_labels()), (worst, labels), (HudSnapshot::default(), HudLabels::default())] {
            let (card, _) = render(&snap, &labels);
            let sc = card.sc;
            let (lo, hi) = (card.x(LEFT) - 0.5, card.x(RIGHT) + 0.5);
            assert!(card.runs.len() > 10);
            for (i, r) in card.runs.iter().enumerate() {
                assert!(r.x >= lo && r.right() <= hi, "run {i} {r:?} outside {lo}..{hi}");
                assert!(r.y >= card.body.y && r.bottom() <= card.body.bottom() - 12.0 * sc.sy, "run {i} {r:?} vertical");
                for other in &card.runs[i + 1..] {
                    let apart = r.right() <= other.x + 0.5 || other.right() <= r.x + 0.5 || r.bottom() <= other.y + 0.5 || other.bottom() <= r.y + 0.5;
                    assert!(apart, "{r:?} overlaps {other:?}");
                }
            }
        }
    }

    #[test]
    fn hitch_threshold_is_one_and_a_half_times_the_median() {
        assert_eq!(bar_color(15.0, 10.0), VES_400);
        assert_eq!(bar_color(15.1, 10.0), MAGMA_400);
        assert_eq!(bar_color(40.0, 0.0), VES_400);
    }

    #[test]
    fn graph_bars_are_colored_by_the_threshold_with_newest_at_right() {
        let mut snap = HudSnapshot { median_ms: 10.0, bar_count: 3, ..HudSnapshot::default() };
        snap.bars[..3].copy_from_slice(&[10.0, 40.0, 12.0]);
        let (card, f) = render(&snap, &sample_labels());
        let scale = graph_scale(&snap.bars[..3]);
        let sample_at = |slot: usize, ms: f32| {
            let r = bar_rect(&card, slot, ms, scale);
            pixel(&f, r.x + r.w * 0.5, r.bottom() - 1.0)
        };
        assert_eq!(sample_at(SLOTS - 3, 10.0), VES_400.premul());
        assert_eq!(sample_at(SLOTS - 2, 40.0), MAGMA_400.premul());
        assert_eq!(sample_at(SLOTS - 1, 12.0), VES_400.premul());
        let empty = bar_rect(&card, 0, 10.0, scale);
        assert_ne!(pixel(&f, empty.x + empty.w * 0.5, empty.bottom() - 1.0), VES_400.premul());
    }

    #[test]
    fn graph_scale_follows_the_longest_frame_above_the_floor() {
        assert_eq!(graph_scale(&[10.0, 20.0]), MIN_SCALE_MS);
        assert_eq!(graph_scale(&[10.0, 80.0, f32::NAN]), 80.0);
    }

    /// The pixel in the middle of `y`'s bar at `ms` of a `frame_ms` frame.
    fn bar_pixel(card: &Card, f: &Frame, y: f32, ms: f32, frame_ms: f32) -> [u8; 4] {
        let track = side_track(card, y);
        pixel(f, track.x + ms / frame_ms * track.w, track.y + track.h * 0.5)
    }

    #[test]
    fn overlapping_cpu_and_gpu_times_each_keep_their_own_scale() {
        let mut snap = sample();
        snap.frame_ms = 40.0;
        snap.gpu_busy_pct = Some(75.0);
        snap.cpu = Some(CpuTime { record_ms: 28.0, submit_ms: 8.0 });
        let (card, f) = render(&snap, &sample_labels());
        let at = |y, ms| bar_pixel(&card, &f, y, ms, 40.0);
        assert_eq!([at(CPU_BAR_Y, 27.0), at(CPU_BAR_Y, 29.0), at(CPU_BAR_Y, 35.0), at(CPU_BAR_Y, 38.0)], [RECORD_COLOR, SUBMIT_COLOR, SUBMIT_COLOR, OBSIDIAN_700].map(Rgba::premul));
        assert_eq!([at(GPU_BAR_Y, 29.0), at(GPU_BAR_Y, 31.0)], [ACTIVE_COLOR, WAITING_COLOR].map(Rgba::premul));
        snap.gpu_measured_ms = Some(20.0);
        let (card, f) = render(&snap, &sample_labels());
        let at = |ms| bar_pixel(&card, &f, GPU_BAR_Y, ms, 40.0);
        assert_eq!([at(19.0), at(25.0), at(31.0)], [ACTIVE_COLOR, OBSIDIAN_700, WAITING_COLOR].map(Rgba::premul));
    }

    #[test]
    fn missing_times_show_a_dash_and_an_empty_bar() {
        assert_eq!(time_text(None), "-");
        assert_eq!(time_text(Some(0.0)), "0.0 ms");
        assert!(limit_text(None).ends_with('-'));
        let mut snap = sample();
        (snap.cpu, snap.gpu_busy_pct) = (None, None);
        let (card, f) = render(&snap, &sample_labels());
        for y in [CPU_BAR_Y, GPU_BAR_Y] {
            assert_eq!(bar_pixel(&card, &f, y, 1.0, 10.6), OBSIDIAN_700.premul());
        }
    }

    #[test]
    fn frame_split_labels_fit_uncut_in_every_language() {
        let sc = Scale::of(OUT);
        let width = |style, t: &str| sc.measure(style, t) / sc.sx;
        for (tag, _) in i18n::languages() {
            let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../../locales/").to_owned() + tag + ".json";
            let json = std::fs::read_to_string(&path).expect("locale file");
            let of = |key: &str| {
                let (_, rest) = json.split_once(&format!("\"{key}\": \"")).expect("key in locale");
                rest.split_once('"').expect("closing quote").0.to_owned()
            };
            let item = |key: &str| 12.0 + width(&MONO_CODE, &format!("{} 99.9 ms", of(key)));
            let room = RIGHT - SIDE_X;
            for (first, second) in [("hud.cpu_record", "hud.cpu_submit"), ("hud.gpu_active", "hud.gpu_waiting"), ("hud.gpu_measured", "hud.gpu_waiting")] {
                assert!(item(first) + 12.0 + item(second) <= room, "{tag} {first} {second}");
            }
            let rates = width(&MONO_METRIC, "9999") + width(&LABEL, &format!(" {}", of("hud.rendered").to_uppercase())) + 12.0 + width(&LABEL, &format!("9999 {}", of("hud.presented").to_uppercase()));
            assert!(rates + 8.0 + width(&MONO_METRIC, "99.9 ms") <= INNER_W, "{tag} rates");
            let head = width(&LABEL, &of("hud.frame_split").to_uppercase()) + 12.0;
            assert!(head + width(&MONO_CODE, &of("hud.limited_by").replace("{0}", &of("hud.limited_both"))) <= INNER_W, "{tag} heading");
        }
    }

    #[test]
    fn lows_show_a_dash_until_available() {
        let text = |l| lows_parts(l).into_iter().map(|(t, _)| t).collect::<String>();
        assert_eq!(text(None), "1% - · 0.1% - · max -");
        assert_eq!(text(Some([14.0, 20.0, 24.1])), "1% 71 · 0.1% 50 · max 24.1 ms");
    }

    #[test]
    fn vram_figures_warn_over_target_and_error_over_budget() {
        assert_eq!(vram_color(8, 9, 10), CALCITE_50);
        assert_eq!(vram_color(10, 9, 10), MAGMA_300);
        assert_eq!(vram_color(11, 9, 10), OXIDE_300);
        assert_eq!(vram_color(11, 0, 0), CALCITE_50);
    }

    #[test]
    fn budget_tick_marks_the_target() {
        let (card, f) = render(&sample(), &sample_labels());
        let snap = sample();
        let span = snap.vram_budget as f64;
        let at = (snap.vram_target as f64 / span) as f32;
        let tick = card.rect(LEFT + at * INNER_W - 1.0, 339.0, 2.0, 14.0);
        assert_eq!(pixel(&f, tick.x, tick.y + 1.0), MAGMA_400.premul());
    }

    #[test]
    fn compiling_pill_only_shows_while_compiling() {
        let mut snap = sample();
        let (card, _) = render(&snap, &sample_labels());
        let with = card.runs.len();
        snap.compiling = (0, 0);
        let (card, _) = render(&snap, &sample_labels());
        assert_eq!(card.runs.len() + 1, with);
    }

    fn previews_dir() -> PathBuf {
        std::env::var_os("VSV_OVERLAY_RENDERS")
            .map_or_else(|| PathBuf::from("/opt/vesuvite-lab/vesuvite-design/overlay-renders"), PathBuf::from)
    }

    fn straight(f: &Frame) -> Vec<u8> {
        let mut out = Vec::with_capacity(f.surface.px.len() * 4);
        for p in &f.surface.px {
            let a = u32::from(p[3]);
            for &v in &p[..3] {
                out.push(if a == 0 { 0 } else { ((u32::from(v) * 255 + a / 2) / a).min(255) as u8 });
            }
            out.push(p[3]);
        }
        out
    }

    #[test]
    #[ignore]
    fn overlay_previews() {
        let dir = previews_dir();
        std::fs::create_dir_all(&dir).expect("create preview dir");
        let (snap, labels) = (sample(), sample_labels());
        let sizes = [(1440u32, 900u32), (1920, 1080), (3840, 2160)];
        for (w, h) in sizes {
            let out = OutputKey { width: w, height: h, squeeze: (4096, 4096) };
            let name = format!("{w}x{h}");
            let write = |stem: &str, frames: &[&Frame]| {
                let mut bg = png::backdrop(w, h);
                for f in frames {
                    png::composite_over(&mut bg, w, &f.surface, f.at);
                }
                png::write_rgba(&dir.join(format!("{stem}-{name}.png")), w, h, png::pixels_as_bytes(&bg)).expect("write composite");
            };
            let mut starved = snap.clone();
            (starved.frame_ms, starved.fps, starved.gpu_busy_pct) = (40.0, 25.0, Some(71.0));
            starved.cpu = Some(CpuTime { record_ms: 29.6, submit_ms: 8.1 });
            for (stem, measured) in [("f9-detailed-cpu-limited", None), ("f9-detailed-card-times", Some(24.2))] {
                starved.gpu_measured_ms = measured;
                let mut f = Frame::default();
                paint(&starved, &labels, out, &mut f);
                write(stem, &[&f]);
            }
            let raw = |stem: &str, f: &Frame| {
                png::write_rgba(&dir.join(format!("{stem}-{name}-rgba.png")), f.surface.w, f.surface.h, &straight(f)).expect("write raw");
            };
            let (mut pill, mut card, mut badge_f, mut hint_f) = (Frame::default(), Frame::default(), Frame::default(), Frame::default());
            compact::paint(&snap, &labels, out, &mut pill);
            hint::paint(&snap, &labels, out, &mut hint_f);
            paint(&snap, &labels, out, &mut card);
            badge::paint(&snap, &labels, out, &mut badge_f);
            write("f9-compact", &[&pill, &hint_f]);
            write("f9-detailed", &[&card]);
            write("f9-detailed-veprof", &[&card, &badge_f]);
            raw("f9-compact", &pill);
            raw("f9-detailed", &card);
            raw("f9-detailed-veprof", &badge_f);
            assert!(pill.surface.px.iter().any(|p| p[3] == 255));
            assert!(card.surface.w > 0 && badge_f.surface.w > 0 && hint_f.surface.w > 0);
        }
    }
}
