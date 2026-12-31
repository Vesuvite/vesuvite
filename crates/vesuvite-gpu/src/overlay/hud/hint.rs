//! Transient hotkey hint bar painter, anchored bottom-left after a HUD mode change.

use vesuvite_core::i18n;

use super::compact::{Card, Scale};
use super::model::{HudLabels, HudSnapshot};
use crate::overlay::perf::{self, Size};
use crate::overlay::ui::shape;
use crate::overlay::ui::surface::{Frame, OutputKey};
use crate::overlay::ui::tokens::{
    BODY_SM, CALCITE_50, CALCITE_300, CALCITE_700, HUD_PILL_BG, MICRO, OBSIDIAN_700, OBSIDIAN_800, RADIUS_XS, RIM_08,
};

const H: f32 = 40.0;
const LEAD: f32 = 16.0;
const KEY_Y: f32 = 9.0;
const KEY_H: f32 = 22.0;
const KEY_PAD: f32 = 8.0;
const KEY_GAP: f32 = 10.0;
const SEP_GAP: f32 = 12.0;

struct Item {
    key: &'static str,
    label: String,
    x: f32,
    key_w: f32,
}

fn mode_label() -> &'static str {
    match perf::size() {
        Size::Medium => i18n::text("look.perf.medium"),
        Size::Small | Size::Off => i18n::text("look.perf.small"),
    }
}

/// Lays the keycap-and-label items out in reference units and returns them with the total bar width.
fn layout(sc: Scale, mode: &str) -> (Vec<Item>, f32) {
    let sep_w = sc.measure(&BODY_SM, "·") / sc.sx;
    let labels = [i18n::format("hint.hud_mode", &[&mode]), i18n::text("hint.settings").to_owned(), i18n::text("hint.fullscreen").to_owned()];
    let mut x = LEAD;
    let mut items = Vec::with_capacity(3);
    for (i, (key, label)) in ["F9", "F10", "Alt+Enter"].into_iter().zip(labels).enumerate() {
        if i > 0 {
            x += SEP_GAP + sep_w + SEP_GAP;
        }
        let key_w = sc.measure(&MICRO, key) / sc.sx + 2.0 * KEY_PAD;
        let label_w = sc.measure(&BODY_SM, &label) / sc.sx;
        items.push(Item { key, label, x, key_w });
        x += key_w + KEY_GAP + label_w;
    }
    (items, x + LEAD)
}

pub(super) fn paint(s: &HudSnapshot, _l: &HudLabels, out: OutputKey, f: &mut Frame) {
    build(s, out, f);
}

fn build(_snap: &HudSnapshot, out: OutputKey, f: &mut Frame) -> Card {
    let sc = Scale::of(out);
    let (items, width) = layout(sc, mode_label());
    let mut c = Card::new(sc, out, (false, true), width.ceil(), H);
    c.begin(out, f);
    let s = &mut f.surface;
    c.chrome(s, HUD_PILL_BG, RIM_08);
    let label_base = c.mid_baseline(0.0, H, &BODY_SM);
    let key_base = c.mid_baseline(KEY_Y, KEY_H, &MICRO);
    let radius = RADIUS_XS * sc.sy;
    let sep_w = sc.measure(&BODY_SM, "·");
    for (i, item) in items.iter().enumerate() {
        if i > 0 {
            let sep_x = c.x(item.x - SEP_GAP) - sep_w;
            c.put(s, sep_x, label_base, &BODY_SM, CALCITE_700, "·");
        }
        let cap = c.rect(item.x, KEY_Y, item.key_w, KEY_H);
        shape::fill_round_rect(s, cap, radius, OBSIDIAN_800);
        shape::stroke_round_rect(s, cap, radius, sc.hair(), OBSIDIAN_700);
        let key_x = cap.x + (cap.w - sc.measure(&MICRO, item.key)) * 0.5;
        c.put(s, key_x, key_base, &MICRO, CALCITE_50, item.key);
        c.put(s, c.x(item.x + item.key_w + KEY_GAP), label_base, &BODY_SM, CALCITE_300, &item.label);
    }
    c
}

#[cfg(test)]
mod tests {
    use super::super::detailed::sample;
    use super::*;

    const OUT: OutputKey = OutputKey { width: 1920, height: 1080, squeeze: (4096, 4096) };

    #[test]
    fn bar_width_follows_the_measured_content() {
        let sc = Scale::of(OUT);
        let (compact, wide) = (layout(sc, "Compact").1, layout(sc, "Detailed, extended").1);
        assert!(wide > compact);
        let mut f = Frame::default();
        let card = build(&sample(), OUT, &mut f);
        let (items, width) = layout(sc, mode_label());
        assert_eq!(card.body.w, (width.ceil() * sc.sx).round());
        assert_eq!(items.len(), 3);
    }

    #[test]
    fn bar_sits_bottom_left_with_the_reference_margin() {
        let mut f = Frame::default();
        let card = build(&sample(), OUT, &mut f);
        let sc = card.sc;
        let margin = (24.0 * sc.sx).round();
        assert_eq!(f.at.0 as f32 + card.body.x, margin);
        assert_eq!(f.at.1 as f32 + card.body.bottom(), OUT.height as f32 - (24.0 * sc.sy).round());
        assert!(f.at.1 + f.surface.h as i32 <= OUT.height as i32);
        assert_eq!(card.body.h, (H * sc.sy).round());
    }

    #[test]
    fn text_stays_inside_the_bar_and_never_overlaps() {
        let mut f = Frame::default();
        let card = build(&sample(), OUT, &mut f);
        let (lo, hi) = (card.x(LEAD) - 0.5, card.body.right() - LEAD * card.sc.sx + 0.5);
        assert_eq!(card.runs.len(), 3 * 2 + 2);
        for (i, r) in card.runs.iter().enumerate() {
            assert!(r.x >= lo && r.right() <= hi, "{r:?} outside {lo}..{hi}");
            assert!(r.y >= card.body.y && r.bottom() <= card.body.bottom(), "{r:?}");
            for o in &card.runs[i + 1..] {
                assert!(r.right() <= o.x + 0.5 || o.right() <= r.x + 0.5, "{r:?} overlaps {o:?}");
            }
        }
    }

    #[test]
    fn keycaps_hold_their_key_text() {
        let sc = Scale::of(OUT);
        let (items, _) = layout(sc, "Compact");
        for item in &items {
            assert!(item.key_w >= sc.measure(&MICRO, item.key) / sc.sx + 2.0 * KEY_PAD - 0.01);
        }
        assert_eq!(items.iter().map(|i| i.key).collect::<Vec<_>>(), ["F9", "F10", "Alt+Enter"]);
    }
}
