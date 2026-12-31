//! What the standing compare looked at in a run, kind by kind: how many it asked, how many of those were wrong or could not be told, and what it did not ask and why. A 0 is an answer only beside how many were asked.

use std::fmt::Write as _;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use super::super::report::{self, F, N};
use super::{in_set, own_table, words};

/// Why nobody could tell whether something is right.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(usize)]
pub(super) enum Untold {
    Unsure,
    /// Its copy would be made by whoever asks for it to use it. The compare makes none: other records would name it from then on.
    Unmade,
    Refused,
    Waits,
}

const UNTOLD: [(Untold, &str); 4] = [
    (Untold::Unsure, "where the set has no answer, or the title's state changed meanwhile or can be read two ways"),
    (Untold::Unmade, "of memory whose copy nobody has made yet"),
    (Untold::Refused, "of memory that gets no copy"),
    (Untold::Waits, "whose slot is of the bind and may wait to be written, so one that shows something else is not found here"),
];

/// How many of one kind nobody could tell, by why.
pub(super) struct Untolds([AtomicU64; UNTOLD.len()]);

impl Untolds {
    pub(super) const fn new() -> Self {
        Self([const { AtomicU64::new(0) }; UNTOLD.len()])
    }

    pub(super) fn add(&self, why: Untold) {
        self.0[why as usize].fetch_add(1, Relaxed);
    }

    pub(super) fn total(&self) -> u64 {
        self.0.iter().map(|n| n.load(Relaxed)).sum()
    }

    pub(super) fn by_why(&self) -> Vec<(&'static str, u64)> {
        UNTOLD.iter().map(|&(why, says)| (says, self.0[why as usize].load(Relaxed))).collect()
    }

    #[cfg(test)]
    pub(super) fn of(&self, why: Untold) -> u64 {
        self.0[why as usize].load(Relaxed)
    }
}

/// One kind of what is compared, since the start.
pub(super) struct Told {
    pub(super) what: &'static str,
    /// Those that could not be told among them.
    pub(super) asked: u64,
    pub(super) wrong: u64,
    pub(super) untold: Vec<(&'static str, u64)>,
    pub(super) not_asked: Vec<(&'static str, u64)>,
}

impl Told {
    fn say(&self) -> String {
        let Self { what, asked, wrong, untold, not_asked } = self;
        let by_why = |whys: &[(&str, u64)]| {
            let mut out = whys.iter().map(|why| why.1).sum::<u64>().to_string();
            for (n, (why, count)) in whys.iter().filter(|why| why.1 != 0).enumerate() {
                let _ = write!(out, "{}{count} {why}", if n == 0 { " (" } else { ", " });
            }
            if whys.iter().any(|why| why.1 != 0) {
                out.push(')');
            }
            out
        };
        format!("{what}: asked {asked}, wrong {wrong}, could not tell {}, not asked {}", by_why(untold), by_why(not_asked))
    }

    fn cannot_tell(&self) -> u64 {
        self.untold.iter().map(|why| why.1).sum()
    }

    /// Why 0 wrong is no proof, if it is none.
    pub(super) fn no_proof(&self) -> Option<&'static str> {
        match self.asked {
            0 => Some("nothing of this kind was asked: 0 wrong says nothing of this run"),
            asked if self.cannot_tell() > asked / 100 => Some("of more than 1 in 100 nobody could tell"),
            _ => None,
        }
    }
}

fn of_the_books(what: &'static str, compared: N, wrong: F, untold: &Untolds, not_asked: &[(&'static str, N)]) -> Told {
    let not_asked = not_asked.iter().map(|&(why, n)| (why, report::total(n))).collect();
    Told { what, asked: report::total(compared) + untold.total(), wrong: report::faulted(wrong), untold: untold.by_why(), not_asked }
}

fn all() -> [Told; 5] {
    [
        of_the_books("table entries against the engine's books", N::Compared, F::Differs, &super::UNTOLD, &[("whose upload waits", N::Waited), ("whose view moved to another slot", N::MovedSince), ("whose view ended or that the bind finds itself", N::NotCompared)]),
        of_the_books("views that shaders pick by index against the engine's books", N::PickedCompared, F::PickedDiffers, &super::PICKED_UNTOLD, &[("that wait, moved or ended, or that the bind finds itself", N::PickedLeft)]),
        in_set::told(),
        words::told(),
        own_table::told(),
    ]
}

/// At the end of a run: a line for each kind, with a warning where its 0 is no answer.
pub(in crate::draw::linux::records) fn say_all() {
    for told in all() {
        match told.no_proof() {
            None => tracing::info!("at the end: standing compare, {}", told.say()),
            Some(why) => tracing::warn!(why, "at the end: standing compare, {}", told.say()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn told(asked: u64, cannot_tell: u64) -> Told {
        Told { what: "slots", asked, wrong: 3, untold: vec![("that change", cannot_tell), ("without a copy", 0)], not_asked: vec![("that wait", 0), ("that ended", 4), ("without a slot", 5)] }
    }

    #[test]
    fn a_kind_says_all_four_counts_and_the_reasons_that_came_up() {
        assert_eq!(told(7, 2).say(), "slots: asked 7, wrong 3, could not tell 2 (2 that change), not asked 9 (4 that ended, 5 without a slot)");
        let none = Told { not_asked: vec![("that wait", 0)], ..told(0, 0) };
        assert_eq!(none.say(), "slots: asked 0, wrong 3, could not tell 0, not asked 0");
    }

    #[test]
    fn a_run_that_asked_nothing_or_could_not_tell_is_no_proof() {
        assert!(told(0, 0).no_proof().is_some_and(|why| why.contains("nothing of this kind was asked")));
        assert_eq!([told(1, 0), told(100, 1), told(1000, 10)].map(|told| told.no_proof()), [None; 3]);
        assert!([told(1, 1), told(99, 1), told(1000, 11)].iter().all(|told| told.no_proof().is_some()));
    }

    #[test]
    fn every_kind_is_named_once() {
        let names = all().map(|told| told.what);
        assert!((1..names.len()).all(|n| !names[..n].contains(&names[n])), "{names:?}");
    }
}
