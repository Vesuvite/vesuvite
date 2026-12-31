//! `card[...]`: what the backend recorded for the card (`vk.card.*`), held against the binds on records. Each bind is one draw or dispatch, so the two are equal once no thread is between them.
//!
//! It counts work recorded, not work submitted: one for an indirect call, whatever its arguments ask for, and a closed list that is dropped or refused stays counted on both sides.
//!
//! The binds count by thread, readable from any other: a title thread that still lives keeps none back. Reading walks the fault registry, so it is done for a report and never for the overlay.

use std::fmt::Write as _;
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
use std::time::Duration;

use vesuvite_core::faults::{FaultCounter, FaultEntry, FaultKind};
use vesuvite_core::thread_counts::{Mine, ThreadCounts};

use super::{Counts, N};

const BOUND: &str = "gpu.bound";
const CARD: &str = "vk.card";
const KINDS: [&str; 2] = ["draws", "dispatches"];

static BINDS: ThreadCounts<2> = ThreadCounts::new(|| KINDS.map(|kind| FaultCounter::new(FaultKind::Count, BOUND, kind).what("binds of pipelines that read records")));

thread_local! {
    static MINE: Mine<2> = BINDS.mine();
}

pub(super) static GAP: FaultCounter = FaultCounter::new(FaultKind::Fault, "gpu.records", "card_gap")
    .what("draws and dispatches by which the card's count and that of the binds on records differ at the end of a run, with every recording held");

/// Whether the backend has counts of the card. That of a test has none.
static KNOWN: AtomicBool = AtomicBool::new(false);

#[inline]
pub(super) fn bound(compute: bool) {
    BINDS.hit(&MINE, compute.into());
}

/// Draws and dispatches of each.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Seen {
    pub(super) bound: [u64; 2],
    title: Option<[u64; 2]>,
    ours: [u64; 2],
}

impl Seen {
    fn of(rows: &[FaultEntry]) -> Self {
        let row = |subsystem, name| rows.iter().find(|row| (row.subsystem, row.name) == (subsystem, name)).map(|row| row.count);
        let title = [row(CARD, "title_draws"), row(CARD, "title_dispatches")];
        Self {
            bound: KINDS.map(|kind| row(BOUND, kind).unwrap_or(0)),
            title: title[0].zip(title[1]).map(|(draws, dispatches)| [draws, dispatches]),
            ours: ["our_own_draws", "our_own_dispatches"].map(|name| row(CARD, name).unwrap_or(0)),
        }
    }

    fn now() -> Self {
        Self::of(&vesuvite_core::faults::snapshot())
    }

    /// The card's less the binds.
    fn gap(&self) -> Option<[i64; 2]> {
        self.title.map(|title| std::array::from_fn(|at| title[at] as i64 - self.bound[at] as i64))
    }
}

/// Puts what is counted by now into `counts`.
pub(super) fn fill(counts: &mut Counts) {
    let seen = Seen::now();
    KNOWN.store(seen.title.is_some(), Relaxed);
    let [title, ours] = [seen.title.unwrap_or_default(), seen.ours];
    for (n, count) in [
        (N::Draws, seen.bound[0]), (N::Dispatches, seen.bound[1]), (N::CardDraws, title[0]), (N::CardDispatches, title[1]), (N::OurDraws, ours[0]), (N::OurDispatches, ours[1]),
    ] {
        counts[n as usize] = count;
    }
}

pub(super) fn known() -> bool {
    KNOWN.load(Relaxed)
}

/// Of `frames` frames, as draws/dispatches a frame; the gap in all of them together.
pub(super) fn line(c: &Counts, frames: u64, known: bool) -> String {
    if !known {
        return "card=none".to_owned();
    }
    let of = |n: N| c[n as usize];
    let a = |n: N| of(n) as f64 / frames as f64;
    let gap = |card: N, bound: N| of(card) as i64 - of(bound) as i64;
    let mut out = String::new();
    let _ = write!(
        out,
        "card[recorded, an indirect call as one, lists dropped later too: title={:.1}/{:.1} our_own={:.1}/{:.1} gap={:+}/{:+}]",
        a(N::CardDraws), a(N::CardDispatches), a(N::OurDraws), a(N::OurDispatches), gap(N::CardDraws, N::Draws), gap(N::CardDispatches, N::Dispatches)
    );
    out
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Verdict {
    /// The backend counts nothing.
    NoCard,
    Equal,
    Gap([i64; 2]),
}

fn verdict(seen: Seen) -> Verdict {
    match seen.gap() {
        None => Verdict::NoCard,
        Some([0, 0]) => Verdict::Equal,
        Some(gap) => Verdict::Gap(gap),
    }
}

/// The longest the end of the run waits for a thread that still records.
const DRAIN: Duration = Duration::from_millis(500);

/// The gap of the run up to here, once the list workers have ended: counted while every recording is held, so no thread stands between a bind and its draw. What the title records behind this moment, as it goes on until its process ends, is in no verdict.
pub(crate) fn judge() {
    judge_within(DRAIN);
}

fn judge_within(limit: Duration) {
    let Some(seen) = crate::list::while_none_records(limit, Seen::now) else {
        tracing::warn!(seen = ?Seen::now(), "at the end: card_gap not judged: recording did not drain");
        return;
    };
    match verdict(seen) {
        Verdict::NoCard => tracing::info!(bound = ?seen.bound, "at the end: card_gap=none: the backend counts nothing"),
        Verdict::Equal => tracing::info!(bound = ?seen.bound, "at the end: card_gap=+0/+0 up to here: each bind on records is one draw or dispatch recorded for the card"),
        Verdict::Gap([draws, dispatches]) => {
            GAP.add(draws.unsigned_abs() + dispatches.unsigned_abs());
            tracing::error!(?seen, "at the end: card_gap={draws:+}/{dispatches:+} (draws/dispatches): above 0, work was recorded for the card without a bind on records; below 0, the backend refused it after its bind, or it was dropped before the call");
        }
    }
}

#[cfg(test)]
#[path = "card_tests.rs"]
mod tests;
