//! Whether the final set shows, in the slot a compared record names, what the record says. [`compare`] holds the record against the engine's own books; this asks the set, by the last descriptor written there.
//!
//! Asked behind a sending, as a buffer that waits in an outbox is not in the set yet, and of a whole walk at once, for one sending. No list can name a slot that was freed: an open list, and the submit thread before it frees any, keep the slot of a record they read. But memory and images may move meanwhile, so a "no" counts as wrong only where the books say of the record what they said before and the set says "no" again; else nobody can tell.
//!
//! An image is asked about as the books have it in the slot, once their view there is the record's: that the slot shows the right image for the view is [`compare`]'s to say.
//!
//! Pass: `wrong` 0 of `asked`, and few of those `cannot_tell`. What was not asked is counted by its reason, never as right.

use std::fmt::Debug;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use vesuvite_gpu_abi::view_record::{NULL_SLOT, NUMBERED, SLOT_MASK, UNMADE_SLOT, WORD_SHAPE, WORD_SIZE, WORD_SLOT};

use super::super::late::{Words, address, key, shows_memory};
use super::super::report::{self, F};
use super::tally::{Told, Untold, Untolds};
use super::{Compared, compare};
use crate::descriptor::{View, view_behind};
use crate::descriptor::cardrec::at_bind;
use crate::descriptor::cardrec::now::ShownImage;
use crate::descriptor::held::{Held, view_held};

/// Slots the set was asked about, and of those the ones it had no answer for. Few enough to be counted for all threads at once.
static ASKED: AtomicU64 = AtomicU64::new(0);
static CANNOT_TELL: Untolds = Untolds::new();
/// Records with bytes that name no slot: the bind makes one, or its shader reads by address.
static NO_SLOT: AtomicU64 = AtomicU64::new(0);
/// Records the books could not be asked about either, as their view ended or its bytes are copied; and those of an image whose slot is another view's by now.
static NOT_COMPARED: AtomicU64 = AtomicU64::new(0);
/// Ray structures. The set keeps no note of which one a slot shows; [`super::compare_structures`] asks the books alone.
static STRUCTURES: AtomicU64 = AtomicU64::new(0);

/// Asks the set for each of `looked_at`: where the record is, its words, and what [`compare`] with `k` said of it. Whether it sent the outboxes: once, and only ahead of a question about memory, as images are written at once.
pub(super) fn ask<A: Debug>(program: &str, k: u64, looked_at: &[(A, Words, Compared)]) -> bool {
    let mut sent = false;
    for (at, record, said) in looked_at {
        let Some(key) = key(record) else { continue };
        let slot = record[WORD_SLOT] & SLOT_MASK;
        if record[WORD_SHAPE] & NUMBERED == 0 {
            if !shows_memory(record) {
                continue;
            }
            if matches!(slot, NULL_SLOT | UNMADE_SLOT) {
                NO_SLOT.fetch_add(1, Relaxed);
                continue;
            }
        } else if slot == NULL_SLOT {
            continue;
        }
        // `view_held` knows views of memory alone.
        let view = if record[WORD_SHAPE] & NUMBERED == 0 { view_held(key).map(Held::view) } else { view_behind(key).map(|behind| behind.view) };
        let (Some(view), false) = (view, *said == Compared::Not) else {
            NOT_COMPARED.fetch_add(1, Relaxed);
            continue;
        };
        if !sent && record[WORD_SHAPE] & NUMBERED == 0 {
            at_bind::send_told();
            sent = true;
        }
        // A typed buffer has two slots.
        let pair = record[WORD_SHAPE] & NUMBERED == 0 && at_bind::is_typed(&view);
        for twin in [false, true].into_iter().take(1 + usize::from(pair)) {
            let shows = match shows(record, key, &view, twin) {
                Ok(shows) => shows,
                Err(why) => {
                    why.fetch_add(1, Relaxed);
                    break;
                }
            };
            ASKED.fetch_add(1, Relaxed);
            match shows {
                Some(true) => {}
                Some(false) if compare(record, k) == *said && matches!(self::shows(record, key, &view, twin), Ok(Some(false))) => {
                    let slot = slot + u32::from(twin);
                    let what = match record[WORD_SHAPE] & NUMBERED {
                        0 => format!("{at:?}: slot {slot} does not show {} bytes at {:#x}: {view:?}", record[WORD_SIZE], address(record)),
                        _ => format!("{at:?}: slot {slot} does not show the image of number {}: {view:?}", record[WORD_SIZE]),
                    };
                    report::fault(F::SetShowsOther, &program, &what);
                }
                Some(false) | None => CANNOT_TELL.add(Untold::Unsure),
            }
        }
    }
    sent
}

/// What the set says of the slot in `record`, of the view `view` under `key`, or of its `twin`'s; `None` if it cannot tell. Else the count of why it was not asked.
fn shows(record: &Words, key: u64, view: &View, twin: bool) -> Result<Option<bool>, &'static AtomicU64> {
    let (slot, at, len) = (record[WORD_SLOT] & SLOT_MASK, address(record), u64::from(record[WORD_SIZE]));
    if record[WORD_SHAPE] & NUMBERED != 0 {
        return match at_bind::shown_in(slot).filter(|shown| shown.1 == key) {
            None => Err(&NOT_COMPARED),
            Some((ShownImage::Structure(_), _)) => Err(&STRUCTURES),
            Some((image, _)) => Ok(at_bind::set_shows_image(slot, &image)),
        };
    }
    Ok(if at_bind::is_typed(view) { at_bind::set_shows_typed(slot, at, len, view, twin) } else { at_bind::set_shows(slot, at, len) })
}

/// Since the start.
pub(in crate::draw::linux::records) fn line() -> String {
    let [asked, no_slot, not_compared, structures] = [&ASKED, &NO_SLOT, &NOT_COMPARED, &STRUCTURES].map(|n| n.load(Relaxed));
    let cannot_tell = CANNOT_TELL.total();
    let a_frame = asked as f64 / crate::frame::current().max(1) as f64;
    format!(
        "records_final_set[since the start: asked={asked} ({a_frame:.2} a frame) wrong={} cannot_tell={cannot_tell}; not asked: no_slot={no_slot} not_compared={not_compared} ray_structures={structures}]",
        report::faulted(F::SetShowsOther)
    )
}

/// [`line`]'s counts, for the end of a run.
pub(super) fn told() -> Told {
    let not_asked = [("without a slot in their record", &NO_SLOT), ("whose view ended or whose slot is another's", &NOT_COMPARED), ("of ray structures", &STRUCTURES)].map(|(why, n)| (why, n.load(Relaxed))).to_vec();
    Told { what: "slots of the final set on the card", asked: ASKED.load(Relaxed), wrong: report::faulted(F::SetShowsOther), untold: CANNOT_TELL.by_why(), not_asked }
}

#[cfg(test)]
#[path = "in_set_tests.rs"]
mod tests;
