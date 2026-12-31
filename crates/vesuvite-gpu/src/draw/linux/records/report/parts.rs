//! What the parts of a bind of records cost. One bind of a thread in [`ONE_IN`] looks at the clock wherever it goes from one part into another, so each moment of it counts for one part and all parts together are the bind. A bind that is timed whole is none of them.
//!
//! What the backend does with the words at the draw is not in here: `Push` is the call that hands them over.

use std::cell::Cell;
use std::fmt::Write as _;
use std::time::Instant;

use super::{Counts, FIRST_PART, LOCAL, TOGETHER, add_at};

const ONE_IN: u32 = 64;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(usize)]
pub(in super::super) enum Part {
    /// What is in no other.
    Rest,
    /// Root views, tables, layouts and the words.
    Walk,
    /// What a new pipeline reads, looked up.
    Facts,
    /// Records that name no place, short constants, tables of the bind's own.
    Late,
    /// Which entries need more than their slot.
    Asks,
    /// The compare with the slot lists' bind.
    Compare,
    /// Those entries, as today's refresh does them.
    Refreshed,
    /// The buffers a shader picks by index.
    Picked,
    /// Stores, and that the list reads records.
    Notes,
    /// Barriers that waited, recorded before the bind.
    Barriers,
    /// The backend's call that names another pipeline.
    Pipeline,
    /// The one with words alone.
    Push,
    /// Nothing: what one look at the clock and its count cost.
    Clock,
}

const NAMES: [&str; Part::Clock as usize + 1] =
    ["rest", "walk", "facts", "late", "asks", "compare", "refreshed", "picked", "notes", "barriers", "pipeline", "push", "clock"];
/// By part its nanoseconds, then by part how often a bind went into it.
pub(super) const COUNTS: usize = 2 * NAMES.len();

thread_local! {
    /// The part the thread's bind is in and since when, if its parts are timed.
    static OPEN: Cell<Option<(Part, Instant)>> = const { Cell::new(None) };
}

fn into(part: Option<Part>) -> Option<Part> {
    // A thread that ends times nothing more.
    let open = OPEN.try_with(|open| {
        let (before, since) = open.get()?;
        let now = Instant::now();
        add_at(FIRST_PART + before as usize, now.duration_since(since).as_nanos() as u64);
        open.set(part.map(|part| (part, now)));
        Some(before)
    });
    open.ok().flatten()
}

/// A bind, to its drop.
pub(in super::super) struct Bind(());

/// Behind [`super::timed`], which counts the bind.
pub(in super::super) fn bind() -> Bind {
    const { assert!(TOGETHER.is_multiple_of(ONE_IN)) };
    if LOCAL.try_with(|local| local.binds.get() % ONE_IN == ONE_IN / 2).unwrap_or(false) {
        OPEN.set(Some((Part::Clock, Instant::now())));
        into(Some(Part::Rest));
        add_at(FIRST_PART + NAMES.len() + Part::Clock as usize, 1);
        add_at(FIRST_PART + NAMES.len() + Part::Rest as usize, 1);
    }
    Bind(())
}

impl Drop for Bind {
    fn drop(&mut self) {
        into(None);
    }
}

/// The bind is in a part, to the drop, and then in the one before again.
pub(in super::super) struct In(Option<Part>);

#[inline]
pub(in super::super) fn part(part: Part) -> In {
    let before = into(Some(part));
    if before.is_some() {
        add_at(FIRST_PART + NAMES.len() + part as usize, 1);
    }
    In(before)
}

impl Drop for In {
    fn drop(&mut self) {
        if self.0.is_some() {
            into(self.0);
        }
    }
}

/// By part its nanoseconds a timed bind, and how often one went into it. Each time holds about one look at the clock, and so does the part around it.
pub(super) fn line(c: &Counts) -> String {
    let [nanos, times] = [0, NAMES.len()].map(|from| &c[FIRST_PART + from..][..NAMES.len()]);
    let binds = times[Part::Rest as usize];
    let each = |n: u64| n as f64 / binds.max(1) as f64;
    let mut out = format!("bind_parts_ns/times[of {binds} timed:");
    for (i, name) in NAMES.iter().enumerate() {
        let _ = write!(out, " {name}={:.0}/{:.2}", each(nanos[i]), each(times[i]));
    }
    out.push(']');
    out
}

#[cfg(test)]
mod tests {
    use super::super::{COUNTS as ALL, Local, timed};
    use super::*;

    /// What `work` counted on a thread of its own: by part the nanoseconds, and the times.
    fn counted(work: impl FnOnce() + Send) -> [Vec<u64>; 2] {
        std::thread::scope(|scope| {
            let counts = scope.spawn(|| {
                LOCAL.with(Local::flush);
                work();
                [0, NAMES.len()].map(|from| LOCAL.with(|local| local.counts[FIRST_PART + from..][..NAMES.len()].iter().map(Cell::get).collect()))
            });
            counts.join().unwrap()
        })
    }

    fn wait() {
        let from = Instant::now();
        while from.elapsed().as_micros() < 200 {}
    }

    #[test]
    fn one_bind_in_64_is_timed_by_its_parts_and_never_one_that_is_timed_whole() {
        let [_, times] = counted(|| {
            for _ in 0..256 {
                let whole = timed();
                let _bind = bind();
                assert!(whole.0.is_none() || OPEN.get().is_none());
                let _walk = part(Part::Walk);
            }
        });
        assert_eq!([Part::Rest, Part::Walk, Part::Clock, Part::Push].map(|part| times[part as usize]), [4, 4, 4, 0]);
    }

    #[test]
    fn each_moment_of_a_bind_counts_for_the_innermost_part() {
        let mut whole = 0;
        let [nanos, times] = counted(|| {
            LOCAL.with(|local| local.binds.set(ONE_IN / 2));
            let from = Instant::now();
            let bind = bind();
            {
                let _walk = part(Part::Walk);
                wait();
                {
                    let _late = part(Part::Late);
                    wait();
                }
                wait();
            }
            wait();
            drop(bind);
            whole = from.elapsed().as_nanos() as u64;
            drop(part(Part::Push));
            assert!(OPEN.get().is_none(), "behind the bind nothing is timed");
        });
        let of = |part: Part| (nanos[part as usize], times[part as usize]);
        assert!(of(Part::Walk).0 >= 400_000 && of(Part::Late).0 >= 200_000 && of(Part::Rest).0 >= 200_000, "{nanos:?}");
        assert!(nanos.iter().sum::<u64>() <= whole, "{nanos:?} in {whole}");
        assert_eq!([of(Part::Walk).1, of(Part::Late).1, of(Part::Rest).1, of(Part::Push).1], [1, 1, 1, 0]);
    }

    #[test]
    fn the_line_gives_each_part_by_bind() {
        let mut c = [0; ALL];
        for (part, nanos, times) in [(Part::Rest, 400, 4), (Part::Walk, 2000, 3), (Part::Clock, 100, 4)] {
            (c[FIRST_PART + part as usize], c[FIRST_PART + NAMES.len() + part as usize]) = (nanos, times);
        }
        let line = line(&c);
        assert!(line.starts_with("bind_parts_ns/times[of 4 timed: rest=100/1.00 walk=500/0.75 facts=0/0.00 ") && line.ends_with(" push=0/0.00 clock=25/1.00]"), "{line}");
    }
}
