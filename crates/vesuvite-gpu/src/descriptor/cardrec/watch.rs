//! For the records probe (`VSV_RECORDS_PROBE`): the slots that lists not off the card yet name, by the samples taken of their draws. A write of one is a fault: its shaders would see another view.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, AtomicU16, Ordering::{Acquire, Relaxed, Release}};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::Instant;

use vesuvite_core::faults::{FaultCounter, FaultKind, should_warn_pow2};

use super::slots::SLOTS;

pub(crate) static REWRITTEN: FaultCounter =
    FaultCounter::new(FaultKind::Fault, "gpu.records", "slot_rewritten_live").what("slots written while a list that names them had not left the card (counted only with the records probe, for its samples)");

static ON: AtomicBool = AtomicBool::new(false);
/// By slot, the open samples that name it.
static OPEN: [AtomicU16; SLOTS as usize] = [const { AtomicU16::new(0) }; SLOTS as usize];

/// A sample: its list's clock number, its pipeline, and when.
type Seen = (u64, Arc<str>, Instant);
static WHO: Mutex<BTreeMap<u32, Vec<Seen>>> = Mutex::new(BTreeMap::new());

fn who() -> MutexGuard<'static, BTreeMap<u32, Vec<Seen>>> {
    WHO.lock().unwrap_or_else(|e| e.into_inner())
}

pub(crate) fn on() {
    ON.store(true, Release);
}

/// A draw of `pipeline`, in a list live as `serial`, names `slots`.
pub(crate) fn watch(slots: &[u32], serial: u64, pipeline: &Arc<str>) {
    let mut who = who();
    for &slot in slots {
        let Some(open) = OPEN.get(slot as usize) else { continue };
        who.entry(slot).or_default().push((serial, Arc::clone(pipeline), Instant::now()));
        open.fetch_add(1, Release);
    }
}

/// The sample of [`watch`] was compared.
pub(crate) fn unwatch(slots: &[u32], serial: u64) {
    let mut who = who();
    for &slot in slots {
        let Some(open) = OPEN.get(slot as usize) else { continue };
        if let Some(seen) = who.get_mut(&slot)
            && let Some(at) = seen.iter().position(|seen| seen.0 == serial)
        {
            seen.swap_remove(at);
            if seen.is_empty() {
                who.remove(&slot);
            }
            open.fetch_sub(1, Release);
        }
    }
}

/// `slot` is about to be written. One load with the probe off.
#[inline]
pub(super) fn written(slot: u32, by: &'static str) {
    if ON.load(Relaxed) && OPEN.get(slot as usize).is_some_and(|open| open.load(Acquire) != 0) {
        written_open(slot, by);
    }
}

#[cold]
fn written_open(slot: u32, by: &'static str) {
    let live: Vec<Seen> = who().get(&slot).into_iter().flatten().filter(|seen| crate::reclaim::HOST.is_live(seen.0)).cloned().collect();
    if let Some((serial, pipeline, at)) = live.first() {
        let count = REWRITTEN.hit();
        if count <= 16 || should_warn_pow2(count) {
            tracing::error!(slot, by, lists = live.len(), serial, pipeline = &**pipeline, ms_after_the_bind = at.elapsed().as_millis() as u64, count, "records probe: a slot is written while a list that names it has not left the card (the first 16, then each count that doubles)");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_write_of_a_watched_slot_is_a_fault_only_while_its_list_is_live() {
        // Slots no other test of the process gets.
        let (slot, other) = (SLOTS - 7, SLOTS - 8);
        let pipeline: Arc<str> = "a test's".into();
        let (mut first, mut second) = (crate::reclaim::Live::default(), crate::reclaim::Live::default());
        let serials = [first.begin(), second.begin()];
        on();
        watch(&[slot], serials[0], &pipeline);
        watch(&[slot, other], serials[1], &pipeline);
        let before = REWRITTEN.get();
        written(slot, "a test");
        written(other - 1, "a test");
        assert_eq!(REWRITTEN.get(), before + 1);
        drop(second);
        written(other, "a test");
        assert_eq!(REWRITTEN.get(), before + 1, "its list is done");
        written(slot, "a test");
        assert_eq!(REWRITTEN.get(), before + 2, "the first list has it still");
        unwatch(&[slot, other], serials[1]);
        unwatch(&[slot], serials[0]);
        written(slot, "a test");
        assert_eq!((REWRITTEN.get(), OPEN[slot as usize].load(Relaxed), who().contains_key(&slot)), (before + 2, 0, false));
    }
}
