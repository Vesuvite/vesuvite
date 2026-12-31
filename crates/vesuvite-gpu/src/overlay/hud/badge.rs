//! Live .veprof recording badge painter, shown top-right while a capture records.

use vesuvite_core::i18n;

use super::compact::{Card, Scale};
use super::model::{HudLabels, HudSnapshot};
use crate::overlay::ui::surface::{Frame, OutputKey};
use crate::overlay::ui::text;
use crate::overlay::ui::tokens::{CALCITE_50, CALCITE_300, HUD_CARD_BG, LABEL, MONO_CODE, OXIDE_300, OXIDE_400};

const W: f32 = 344.0;
const H: f32 = 56.0;
const INSET: f32 = 16.0;
const DOT: f32 = 8.0;
const TEXT_X: f32 = INSET + DOT + 8.0;

fn clock(ms: u64) -> String {
    let secs = ms / 1000;
    format!("{:02}:{:02}", secs / 60, secs % 60)
}

pub(super) fn paint(s: &HudSnapshot, _l: &HudLabels, out: OutputKey, f: &mut Frame) {
    build(s, out, f);
}

fn build(snap: &HudSnapshot, out: OutputKey, f: &mut Frame) -> Card {
    let mut c = Card::new(Scale::of(out), out, (true, false), W, H);
    c.begin(out, f);
    let s = &mut f.surface;
    c.chrome(s, HUD_CARD_BG, OXIDE_400.alpha(128));
    let sc = c.sc;
    c.dot(s, INSET, (H - DOT) * 0.5, DOT, OXIDE_400);
    let base = c.mid_baseline(0.0, H, &MONO_CODE);
    let time = clock(snap.recording_ms.unwrap_or(0));
    let time_w = c.put_right(s, c.x(W - INSET), base, &MONO_CODE, CALCITE_300, &time);
    let room = (W - INSET) * sc.sx - (TEXT_X * sc.sx) - time_w - 12.0 * sc.sx;
    let full = i18n::text("hud.recording").to_uppercase();
    let mut buf = String::new();
    let rec = text::ellipsize(&LABEL, sc.sy, &full, (room - sc.measure(&MONO_CODE, ".veprof") - 8.0 * sc.sx).max(0.0), &mut buf);
    let rec_w = c.put(s, c.x(TEXT_X), base, &LABEL, OXIDE_300, rec);
    c.put(s, c.x(TEXT_X) + rec_w + 8.0 * sc.sx, base, &MONO_CODE, CALCITE_50, ".veprof");
    c
}

#[cfg(test)]
mod tests {
    use super::super::detailed::sample;
    use super::*;

    const OUT: OutputKey = OutputKey { width: 1920, height: 1080, squeeze: (4096, 4096) };

    #[test]
    fn clock_formats_minutes_and_seconds() {
        assert_eq!(clock(0), "00:00");
        assert_eq!(clock(754_000), "12:34");
        assert_eq!(clock(59_999), "00:59");
        assert_eq!(clock(3_600_000), "60:00");
    }

    #[test]
    fn badge_sits_top_right_and_fits_its_reference_box() {
        let mut f = Frame::default();
        let card = build(&sample(), OUT, &mut f);
        let sc = card.sc;
        assert_eq!(card.body.w, (W * sc.sx).round());
        assert_eq!(card.body.h, (H * sc.sy).round());
        let right = f.at.0 as f32 + card.body.right();
        assert_eq!(right, OUT.width as f32 - (24.0 * sc.sx).round());
        assert_eq!(f.at.1 as f32 + card.body.y, (24.0 * sc.sy).round());
    }

    #[test]
    fn text_stays_inside_the_padded_badge_without_overlap() {
        let mut snap = sample();
        snap.recording_ms = Some(999 * 60_000);
        let mut f = Frame::default();
        let card = build(&snap, OUT, &mut f);
        let (lo, hi) = (card.x(INSET) - 0.5, card.x(W - INSET) + 0.5);
        assert_eq!(card.runs.len(), 3);
        for (i, r) in card.runs.iter().enumerate() {
            assert!(r.x >= lo && r.right() <= hi, "{r:?}");
            assert!(r.y >= card.body.y && r.bottom() <= card.body.bottom(), "{r:?}");
            for o in &card.runs[i + 1..] {
                assert!(r.right() <= o.x + 0.5 || o.right() <= r.x + 0.5, "{r:?} overlaps {o:?}");
            }
        }
    }

    #[test]
    fn recording_dot_is_painted_in_oxide() {
        let mut f = Frame::default();
        let card = build(&sample(), OUT, &mut f);
        let (x, y) = (card.x(INSET + DOT * 0.5) as usize, card.y(H * 0.5) as usize);
        assert_eq!(f.surface.px[y * f.surface.w as usize + x], OXIDE_400.premul());
    }
}
