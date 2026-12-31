//! The line that says where a held picture becomes late: with us, or behind our hand-over.

use std::time::Duration;

use vesuvite_gpu_abi::Lateness;

pub(super) fn line(lateness: Option<Lateness>, took: Duration) -> String {
    let head = format!("frame generation, where the title's own pictures become late, last {:.1} s", took.as_secs_f64());
    let Some(l) = lateness else { return format!("{head}: not measured, there is no present thread") };
    if let Some(why) = l.unknown {
        return format!("{head}: not measured, {why}");
    }
    if l.measured == 0 {
        return format!("{head}: none measured, {} held but not known to the end", l.missed);
    }
    let count = l.measured as f64;
    let ms = |us: i64| us as f64 / count / 1e3;
    let [woke, handed, card, after] = [l.woke_us, l.handed_us, l.card_us, l.after_us].map(ms);
    let ours = woke + handed + card;
    let spread = (l.after_squares_us as f64 / count / 1e6 - after * after).max(0.0).sqrt();
    format!(
        "{head}, in ms: confirmed {:.2} later than planned = OURS {ours:.2} + AFTER OUR HAND-OVER {after:.2}. Ours: our card thread woke {woke:.2} late, our present thread called the driver {handed:.2} late, the card was not through with the picture yet {card:.2} ({} of {}). After: {after:.2} +- {spread:.2}, of it the call itself {:.2}. {} measured, {} not",
        ours + after,
        l.card_times,
        l.measured,
        ms(l.call_us),
        l.measured,
        l.missed,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_line_parts_what_is_ours_from_what_comes_after() {
        let took = Duration::from_secs(10);
        let l = Lateness { measured: 4, missed: 1, woke_us: 1_600, handed_us: 800, card_us: 400, card_times: 1, after_us: 12_000, after_squares_us: 40_000_000, call_us: 480, unknown: None };
        let said = line(Some(l), took);
        let wanted = "last 10.0 s, in ms: confirmed 3.70 later than planned = OURS 0.70 + AFTER OUR HAND-OVER 3.00. Ours: our card thread woke 0.40 late, our present thread called the driver 0.20 late, the card was not through with the picture yet 0.10 (1 of 4). After: 3.00 +- 1.00, of it the call itself 0.12. 4 measured, 1 not";
        assert!(said.ends_with(wanted), "{said}");
        assert!(line(Some(Lateness { unknown: Some("WHY"), ..l }), took).ends_with("not measured, WHY"));
        assert!(line(Some(Lateness { measured: 0, ..l }), took).ends_with("none measured, 1 held but not known to the end"));
        assert!(line(None, took).contains("not measured"));
    }
}
