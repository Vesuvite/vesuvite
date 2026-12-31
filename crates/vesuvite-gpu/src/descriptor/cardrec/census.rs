//! Every view call of the title: into which heap, of what kind, and how long one in 256 took. And how long slots wait for their ticket.
//!
//! The counts lie behind those of [`report`], in the same thread's cells.

use std::fmt::Write as _;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::Instant;

use super::places::Places;
use super::record::{Shown, Shows};
use super::report::{self, TOGETHER};
use super::write::Kind;
use crate::descriptor::View;
use crate::fixed::HeapName;

/// Whose place a view call writes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Whose {
    /// The view heap's or, in the same memory, a persistent table's.
    ViewHeap,
    /// Of a heap no shader sees.
    Contexts,
    /// Nobody's that counts: the record says slot 0.
    Unknown,
}

const HEAPS: [&str; 3] = ["view_heap", "contexts", "unknown"];
const KINDS: [&str; 6] = ["constants", "raw", "structured", "typed", "images", "nulls"];
/// Calls, those timed and their nanoseconds, each by heap and kind.
const TABLE: usize = HEAPS.len() * KINDS.len();
const TIMED: usize = TABLE;
const NANOS: usize = 2 * TABLE;
/// The memory of the timed buffer views, by title heap: a call in 256 stands for all.
const MEMORY: usize = 3 * TABLE;
/// Notes in the free queue after each submission's look at it, and notes it was done with.
const WAITING: usize = MEMORY + HeapName::ALL.len();
const DONE: usize = WAITING + 1;
/// Raw, structured and typed views that begin off 16 bytes, each by where: a compiler may join loads only as far as every start allows.
const OFF_16: usize = DONE + 1;
const OFF_KINDS: [Kind; 3] = [Kind::Raw, Kind::Structured, Kind::Typed];
const STARTS: [&str; 4] = ["at4", "at8", "at12", "else"];
const OFF_CELLS: usize = OFF_KINDS.len() * STARTS.len();
pub(super) const COUNTS: usize = OFF_16 + OFF_CELLS;

/// One view call, from here to its drop.
pub(super) struct Call {
    at: usize,
    timed: Option<(Instant, Option<HeapName>)>,
}

pub(super) fn call(whose: Whose, view: &View, shown: &Shows) -> Call {
    let kind = match shown {
        Shows::Memory(_) => Kind::of(view) as usize,
        Shows::Null | Shows::Sampler => 5,
        Shows::Image | Shows::Structure(_) => 4,
    };
    let at = whose as usize * KINDS.len() + kind;
    report::add_census(at, 1);
    if let Shows::Memory(shown) = shown
        && let Some(cell) = off_16(Kind::of(view), shown.at)
    {
        report::add_census(OFF_16 + cell, 1);
        name_off_16(cell, shown);
    }
    let heap = || match shown {
        Shows::Memory(shown) => Some(HeapName::of(shown.at)),
        _ => None,
    };
    Call { at, timed: report::due().then(|| (heap(), Instant::now())).map(|(heap, now)| (now, heap)) }
}

impl Drop for Call {
    fn drop(&mut self) {
        let Some((started, heap)) = self.timed else { return };
        report::add_census(NANOS + self.at, started.elapsed().as_nanos() as u64);
        report::add_census(TIMED + self.at, 1);
        if let Some(heap) = heap {
            report::add_census(MEMORY + heap as usize, TOGETHER.into());
        }
    }
}

/// Which count of [`OFF_16`] a view of `kind` from title address `at` belongs to. Constant views have a fault of their own.
fn off_16(kind: Kind, at: u64) -> Option<usize> {
    let kind = OFF_KINDS.iter().position(|&k| k == kind)?;
    let start = match at % 16 {
        0 => return None,
        4 => 0,
        8 => 1,
        12 => 2,
        _ => 3,
    };
    Some(kind * STARTS.len() + start)
}

/// Names the first three addresses of each count.
fn name_off_16(cell: usize, shown: &Shown) {
    static NAMED: [[AtomicU64; 3]; OFF_CELLS] = [const { [const { AtomicU64::new(0) }; 3] }; OFF_CELLS];
    if claimed(&NAMED[cell], shown.at) {
        let (kind, start) = (OFF_KINDS[cell / STARTS.len()], STARTS[cell % STARTS.len()]);
        tracing::info!(?kind, start, at = format_args!("{:#x}", shown.at), stride = shown.stride, size = shown.size, "view records: a buffer view begins off 16 bytes (the first three addresses of each kind and start)");
    }
}

/// Whether `at`, not 0, is new to `named` and got one of its places.
fn claimed(named: &[AtomicU64], at: u64) -> bool {
    for one in named {
        let was = match one.load(Relaxed) {
            0 => match one.compare_exchange(0, at, Relaxed, Relaxed) {
                Ok(_) => return true,
                Err(was) => was,
            },
            was => was,
        };
        if was == at {
            return false;
        }
    }
    false
}

/// A submission's look at the free queue was done with `done` notes and left `waiting`.
pub(super) fn waits(waiting: usize, done: usize) {
    report::add_census(WAITING, waiting as u64);
    report::add_census(DONE, done as u64);
}

/// The part of the report's line for what came in `frames` frames and `looks` at the free queue.
pub(super) fn line(c: &[u64], frames: u64, looks: u64, places: Option<&Places>) -> String {
    let a = |n: u64| n as f64 / frames.max(1) as f64;
    let mut out = format!("view_calls={:.0} (", a(c[..TABLE].iter().sum()));
    for (heap, name) in HEAPS.iter().enumerate() {
        let row = heap * KINDS.len()..(heap + 1) * KINDS.len();
        // Calls times the mean of the timed ones, by kind.
        let nanos: f64 = row.clone().map(|at| c[at] as f64 * c[NANOS + at] as f64 / c[TIMED + at].max(1) as f64).sum();
        let _ = write!(out, "{}{name}={:.1} {:.3}ms [", if heap == 0 { "" } else { "; " }, a(c[row.clone()].iter().sum()), nanos / 1e6 / frames.max(1) as f64);
        for (kind, at) in KINDS.iter().zip(row) {
            let _ = write!(out, "{}{kind}={:.1}", if *kind == KINDS[0] { "" } else { " " }, a(c[at]));
            if let Some(mean) = c[NANOS + at].checked_div(c[TIMED + at]) {
                let _ = write!(out, "@{mean}ns");
            }
        }
        out.push(']');
    }
    out.push_str("); memory of them, about (");
    for heap in HeapName::ALL {
        let _ = write!(out, "{}{}={:.0}", if heap as usize == 0 { "" } else { " " }, heap.name(), a(c[MEMORY + heap as usize]));
    }
    // What waits on average, over what is done a frame, is how long one waits.
    let waiting = c[WAITING] as f64 / looks.max(1) as f64;
    let _ = write!(out, "); waiting={waiting:.0} freed={:.0} hold_frames={:.1}", a(c[DONE]), waiting / a(c[DONE].max(1)));
    if let Some((blocks, held)) = places.map(Places::cpu_heaps) {
        let _ = write!(out, " cpu_heaps={blocks} places_held={held}");
    }
    let off = &c[OFF_16..OFF_16 + OFF_CELLS];
    let _ = write!(out, "; off_16={:.1} (", a(off.iter().sum()));
    for (n, (kind, counts)) in ["raw", "structured", "typed"].iter().zip(off.chunks(STARTS.len())).enumerate() {
        let _ = write!(out, "{}{kind}", if n == 0 { "" } else { "; " });
        for (start, &count) in STARTS.iter().zip(counts) {
            let _ = write!(out, " {start}={:.1}", a(count));
        }
    }
    out.push(')');
    out
}

#[cfg(test)]
mod tests {
    use super::super::test_rig::{AT, Rig};
    use super::*;

    #[test]
    fn the_line_says_what_calls_cost_by_heap_and_kind_and_how_long_slots_wait() {
        let mut c = [0; COUNTS];
        let contexts = Whose::Contexts as usize * KINDS.len();
        (c[Kind::Raw as usize], c[contexts + Kind::Constants as usize], c[contexts + Kind::Structured as usize]) = (20, 40_000, 10_000);
        (c[TIMED + contexts], c[NANOS + contexts]) = (100, 20_000);
        (c[TIMED + contexts + 2], c[NANOS + contexts + 2]) = (10, 4000);
        c[MEMORY + HeapName::Graphics as usize] = 49_920;
        (c[WAITING], c[DONE]) = (400_000, 50_000);
        c[OFF_16 + off_16(Kind::Raw, 0x100c).unwrap()] = 5;
        c[OFF_16 + off_16(Kind::Structured, 0x1008).unwrap()] = 20;
        let said = line(&c, 10, 20, None);
        for part in [
            "view_calls=5002 (view_heap=2.0 0.000ms [constants=0.0 raw=2.0 ",
            "; contexts=5000.0 1.200ms [constants=4000.0@200ns raw=0.0 structured=1000.0@400ns typed=0.0 images=0.0 nulls=0.0]; unknown=0.0 ",
            " graphics=4992 ",
            "waiting=20000 freed=5000 hold_frames=4.0",
            "; off_16=2.5 (raw at4=0.0 at8=0.0 at12=0.5 else=0.0; structured at4=0.0 at8=2.0 at12=0.0 else=0.0; typed at4=0.0 ",
        ] {
            assert!(said.contains(part), "{part} in {said}");
        }
    }

    #[test]
    fn a_view_call_counts_where_its_view_begins() {
        let rig = Rig::new();
        // Typed from its third element of 4 bytes, structured from its second of 12, and one of each kind on 16 bytes.
        let words = |format, first, stride, flags| View::Placed(false, buffer(), desc(format, first, stride, flags));
        let views = [words(42, 2, 0, 0), words(0, 1, 12, 0), words(0, 0, 12, 0), words(39, 4, 0, 1), words(42, 4, 0, 0), View::Constant(AT + 8, 256)];
        let counts = report::census_of(|| (0..).zip(&views).for_each(|(place, view)| rig.write(place, view)));
        let mut off = [0; OFF_CELLS];
        (off[off_16(Kind::Typed, 8).unwrap()], off[off_16(Kind::Structured, 12).unwrap()]) = (1, 1);
        assert_eq!((counts[..TABLE].iter().sum::<u64>(), &counts[OFF_16..]), (6, &off[..]));
        rig.all_given_back();
    }

    fn buffer() -> [u32; 14] {
        let mut resource = [0; 14];
        (resource[0], resource[4]) = (1, 0x1_0000);
        resource
    }

    /// Of 16 elements at [`AT`].
    fn desc(format: u32, first: u32, stride: u32, flags: u32) -> [u32; 16] {
        let mut desc = [0; 16];
        desc[..10].copy_from_slice(&[format, 1, 0x1688, 0, first, 0, 16, stride, flags, 0]);
        (desc[10], desc[11]) = (AT as u32, (AT >> 32) as u32);
        desc
    }

    #[test]
    fn views_off_16_bytes_are_told_apart_by_kind_and_start_and_named_three_times() {
        let mut cells = Vec::new();
        for kind in OFF_KINDS {
            assert_eq!(off_16(kind, 0x5_0000_0010), None);
            cells.extend([4, 8, 12, 2].map(|off| off_16(kind, 0x5_0000_0010 + off).unwrap()));
            assert_eq!(off_16(kind, 0x5_0000_0017), off_16(kind, 0x5_0000_0012), "no start is left out");
        }
        assert_eq!(cells, (0..OFF_CELLS).collect::<Vec<_>>());
        assert_eq!(off_16(Kind::Constants, 0x1004), None);
        let named = [const { AtomicU64::new(0) }; 3];
        assert_eq!([4, 4, 20, 36, 20, 52].map(|at| claimed(&named, at)), [true, false, true, true, false, false]);
    }
}
