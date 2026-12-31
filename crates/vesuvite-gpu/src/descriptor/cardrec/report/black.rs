//! `black[...]`: what may have stayed black, of every kind that is counted, side by side and with a plain sentence. In every build, with each frame report and at the end.
//!
//! Each kind says itself which texture it was, at the first ones and at counts that double (`gpu.texture.bound_null`, `gpu.texture.table_*`, `gpu.cardrec.waiting_*`, `gpu.cardrec.null_for_picks`). A kind nobody asked for is said so, and is never a 0.

use std::fmt::Write as _;
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};

use super::{N, NUMBERS_CHECKED, WAITED, WAITING_REFUSED, WAITING_UNSENT, totals};
use crate::descriptor::cardrec::record::links::{nulls, unshown};
use crate::texevents::losses::{Loss, total};

/// Slots of drawn materials (`crate::slotguard`), which looks at each some frames after the bind.
#[derive(Clone, Copy, Debug, Default)]
struct Materials {
    looked: u64,
    /// Null, though the texture is on the card or should long be.
    null: u64,
    untold: u64,
    /// Null, of a texture object that has no image, and of one that has.
    object_no_image: u64,
    object_has_image: u64,
    no_memory: u64,
    not_looked: u64,
    /// For a look that is due later.
    waiting: u64,
}

/// Tables the title filled ([`unshown`]).
#[derive(Clone, Copy, Debug, Default)]
struct Tables {
    fills: u64,
    seen: unshown::Seen,
}

/// Views that wait for their upload, by the round over the numbers: 16 a frame.
#[derive(Clone, Copy, Debug, Default)]
struct Waits {
    looked: u64,
    rounds: u64,
    waited: u64,
    unsent: u64,
    refused: u64,
}

/// Views in the title's view heap without an image while lists were sent that pick by index ([`nulls`]).
#[derive(Clone, Copy, Debug, Default)]
struct Picks {
    still: u64,
    of_them_not_zeros: u64,
    got: u64,
    went: u64,
}

/// Each kind, if anybody asked for it.
#[derive(Clone, Copy, Debug, Default)]
struct Asked {
    materials: Option<Materials>,
    tables: Option<Tables>,
    waits: Option<Waits>,
    picks: Option<Picks>,
}

static PICKS_ASKED: AtomicBool = AtomicBool::new(false);

/// A submission has a list that picks by index, so [`nulls`] looks.
pub(in crate::descriptor::cardrec) fn picks_asked() {
    PICKS_ASKED.store(true, Relaxed);
}

fn asked() -> Asked {
    let [looked, untold, not_looked, waiting] = crate::slotguard::totals();
    let materials = Materials { looked, null: total(Loss::BoundNull), untold, object_no_image: total(Loss::BoundObjectNoImage), object_has_image: total(Loss::BoundObjectNull), no_memory: total(Loss::BoundUnplaced), not_looked, waiting };
    let fills = totals()[N::Fills as usize];
    let numbers = NUMBERS_CHECKED.looked.load(Relaxed);
    let [still, of_them_not_zeros, got, went] = nulls::became();
    Asked {
        materials: (looked + not_looked + waiting != 0).then_some(materials),
        tables: (fills != 0).then(|| Tables { fills, seen: unshown::seen() }),
        waits: (numbers != 0).then(|| Waits { looked: numbers, rounds: NUMBERS_CHECKED.laps.load(Relaxed), waited: WAITED.load(Relaxed), unsent: WAITING_UNSENT.get(), refused: WAITING_REFUSED.get() }),
        picks: PICKS_ASKED.load(Relaxed).then_some(Picks { still, of_them_not_zeros, got, went }),
    }
}

/// `at` goes ahead of the line.
pub(super) fn say(at: &str) {
    tracing::info!("{at}{}", line(&asked()));
}

fn line(asked: &Asked) -> String {
    let mut out = String::from("black[drawn_materials=");
    // Writing to a string cannot fail.
    let _ = match &asked.materials {
        None => write!(out, "not asked"),
        Some(Materials { looked, null, untold, object_no_image, object_has_image, no_memory, not_looked, waiting }) => {
            write!(out, "[slots_looked={looked} null={null} null_untold={untold} null_object_no_image={object_no_image} null_object_has_image={object_has_image} no_memory={no_memory} not_looked={not_looked} look_due={waiting}]")
        }
    };
    let _ = match &asked.tables {
        None => write!(out, " tables=not asked"),
        Some(Tables { fills, seen }) => write!(
            out,
            " tables=[fills={fills} with_null={} textures_unsent={} textures_no_image={} textures_no_slot={} black_8_frames={} longest_frames={} bound_late={} latest_frames={} not_followed={} tables_lost={}; entries_null={} entries_ended={} entries_untold={}]",
            seen.tables, seen.unsent, seen.no_image, seen.no_slot, seen.long, seen.longest, seen.bound_late, seen.latest, seen.not_followed, seen.tables_lost, seen.entries[0], seen.entries[1], seen.entries[2]
        ),
    };
    let _ = match &asked.waits {
        None => write!(out, " waits_over_120_frames=not asked"),
        Some(Waits { looked, rounds, waited, unsent, refused }) => write!(out, " waits_over_120_frames=[unsent={unsent} refused={refused} of looks={looked} rounds={rounds} waiting_at_a_look={waited}]"),
    };
    let _ = match &asked.picks {
        None => write!(out, " in_reach_of_picks=not asked"),
        Some(Picks { still, of_them_not_zeros, got, went }) => write!(out, " in_reach_of_picks=[null_still={still} not_mere_zeros={of_them_not_zeros} got_image={got} went_null={went}]"),
    };
    out.push_str("]: ");
    out.push_str(&words(asked));
    out
}

/// The answer to "did anything stay black", in words: what did, what may have, what nobody can say, and what nobody asked.
fn words(asked: &Asked) -> String {
    let (mut black, mut may, mut unknown, mut not_asked) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    let mut add = |to: usize, n: u64, what: &str| {
        if n != 0 {
            [&mut black, &mut may, &mut unknown][to].push(format!("{n} {what}"));
        }
    };
    const BLACK: usize = 0;
    const MAY: usize = 1;
    const UNKNOWN: usize = 2;
    match &asked.materials {
        None => not_asked.push("drawn materials"),
        Some(m) => {
            add(BLACK, m.null, "slots of drawn materials");
            add(BLACK, m.object_has_image, "slots of drawn materials whose texture object has its image");
            add(MAY, m.object_no_image, "slots of drawn materials whose texture object has no image");
            add(MAY, m.no_memory, "slots of drawn materials whose texture the title gave no memory");
            add(UNKNOWN, m.untold, "null slots of drawn materials");
            add(UNKNOWN, m.not_looked, "slots of drawn materials nobody looked at");
        }
    }
    match &asked.tables {
        None => not_asked.push("tables"),
        Some(Tables { seen, .. }) => {
            add(BLACK, seen.long, &format!("textures that tables named, the longest for {} frames", seen.longest));
            add(BLACK, seen.bound_late, &format!("tables bound long after their fill, the latest by {} frames", seen.latest));
            add(MAY, (seen.unsent + seen.no_image + seen.no_slot).saturating_sub(seen.long), "textures that tables named, for less than 8 frames");
            add(UNKNOWN, seen.not_followed, "textures that tables named, for how long");
            add(UNKNOWN, seen.tables_lost, "tables, whether they were bound late");
            add(UNKNOWN, seen.entries[2], "null table entries, why");
        }
    }
    match &asked.waits {
        None => not_asked.push("long waits for an upload"),
        Some(w) => add(MAY, w.unsent + w.refused, "views that waited over 120 frames for their upload"),
    }
    match &asked.picks {
        None => not_asked.push("views picked by index"),
        Some(p) => add(MAY, p.of_them_not_zeros, "views without an image, if a shader picks them"),
    }
    let mut out = if black.is_empty() { String::from("nothing is known to have stayed black") } else { format!("STAYED BLACK: {}", black.join(", ")) };
    for (what, all) in [("may have been black", &may), ("nobody can say", &unknown)] {
        if !all.is_empty() {
            let _ = write!(out, "; {what}: {}", all.join(", "));
        }
    }
    if !not_asked.is_empty() {
        let _ = write!(out, "; NOT ASKED: {}", not_asked.join(", "));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_kind_nobody_asked_for_is_said_so_and_never_a_zero() {
        let said = line(&Asked::default());
        assert_eq!(
            said,
            "black[drawn_materials=not asked tables=not asked waits_over_120_frames=not asked in_reach_of_picks=not asked]: \
             nothing is known to have stayed black; NOT ASKED: drawn materials, tables, long waits for an upload, views picked by index"
        );
        assert!(!said.contains("=0"), "{said}");
        let one = Asked { picks: Some(Picks::default()), ..Default::default() };
        assert!(line(&one).ends_with("NOT ASKED: drawn materials, tables, long waits for an upload"), "{}", line(&one));
    }

    #[test]
    fn the_sentence_tells_what_stayed_black_from_what_may_and_from_what_nobody_knows() {
        let all = Asked { materials: Some(Materials { looked: 9, ..Default::default() }), tables: Some(Tables { fills: 4, ..Default::default() }), waits: Some(Waits::default()), picks: Some(Picks::default()) };
        assert_eq!(words(&all), "nothing is known to have stayed black");
        let seen = unshown::Seen { unsent: 5, no_image: 1, long: 2, longest: 40, ..Default::default() };
        let some = Asked {
            materials: Some(Materials { looked: 9, null: 3, untold: 1, object_no_image: 6, object_has_image: 2, ..Default::default() }),
            tables: Some(Tables { fills: 4, seen }),
            waits: Some(Waits { refused: 1, ..Default::default() }),
            picks: Some(Picks { still: 8, of_them_not_zeros: 0, got: 2, went: 1 }),
        };
        assert_eq!(
            words(&some),
            "STAYED BLACK: 3 slots of drawn materials, 2 slots of drawn materials whose texture object has its image, 2 textures that tables named, the longest for 40 frames; \
             may have been black: 6 slots of drawn materials whose texture object has no image, 4 textures that tables named, for less than 8 frames, 1 views that waited over 120 frames for their upload; \
             nobody can say: 1 null slots of drawn materials"
        );
        let said = line(&some);
        for part in ["slots_looked=9 null=3 null_untold=1 null_object_no_image=6 null_object_has_image=2", "fills=4 with_null=0 textures_unsent=5 textures_no_image=1", "black_8_frames=2 longest_frames=40", "null_still=8 not_mere_zeros=0 got_image=2 went_null=1"] {
            assert!(said.contains(part), "{part} in {said}");
        }
    }
}
