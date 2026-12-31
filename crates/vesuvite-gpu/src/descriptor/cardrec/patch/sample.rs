//! 64 places of the card's copy read back behind each submission's records, round and round, and compared with what RAM said as they were recorded: the only look at what a list really finds.
//!
//! What differs is looked at once more with the next submission: a word 4 may be stored and its place not marked yet as RAM is read.

use super::*;
use crate::descriptor::cardrec::report;

/// Places a submission.
const PLACES: u32 = 64;
const BYTES: u64 = RECORD * PLACES as u64;
/// Submissions whose places may be on their way; one more goes without.
const SHOTS: usize = 8;

/// Read back memory of [`BYTES`] for each shot.
pub(super) type Back = (HostBuffer, *const u8);

pub(super) static CARD_OLD: FaultCounter =
    FaultCounter::new(FaultKind::Fault, "gpu.cardrec", "card_old").what("places whose record on the card is not the one RAM had when the card's copy was last brought up to date");

/// The places a submission reads back, before it went.
#[derive(Debug)]
pub(super) struct Shot {
    at: usize,
    submission: u64,
    first: u32,
    /// `None`: not to compare, as its writer or the next submission has it, or the title freed it.
    ram: [Option<Words>; PLACES as usize],
}

#[derive(Default)]
pub(super) struct Samples {
    back: Option<Back>,
    /// Asked once.
    asked: bool,
    sent: [Option<Shot>; SHOTS],
    next: u32,
    /// A place that differed at its last look.
    doubted: Option<u32>,
}

// SAFETY: the mapping is read by whoever holds the lock these are in.
unsafe impl Send for Samples {}

impl Samples {
    /// The next places of `places`, as RAM has them behind this submission's `marked` records: the shot, and the copy that brings them back from `view_heap`.
    pub(super) fn take(
        &mut self,
        places: &Places,
        marked: &[(u32, Words)],
        submission: u64,
        view_heap: (BufferId, u64),
        make: impl FnOnce(u64) -> Option<Back>,
    ) -> Option<(Shot, Step)> {
        if !std::mem::replace(&mut self.asked, true) {
            self.back = make(BYTES * SHOTS as u64);
        }
        let back = self.back.as_ref()?.0.id();
        let at = self.sent.iter().position(Option::is_none)?;
        let first = self.doubted.map_or(self.next, |place| place / PLACES * PLACES);
        let ram = std::array::from_fn(|n| {
            let place = first + n as u32;
            if place >= places.sent() {
                return None;
            }
            if let Ok(at) = marked.binary_search_by_key(&place, |&(place, _)| place) {
                return Some(marked[at].1);
            }
            // The mark last: whoever changes the record marks it afterwards.
            places.beside(place, |_| true).filter(|_| !places.waits(place))
        });
        if self.doubted.is_none() {
            self.next = first + PLACES;
            if self.next >= places.sent() {
                self.next = 0;
                report::CARD_CHECKED.lap();
            }
        }
        let region = CopyBufferRegion { dst_offset: BYTES * at as u64, src_offset: view_heap.1 + RECORD * u64::from(first), size: BYTES.min(RECORD * u64::from(places.sent() - first)) };
        Some((Shot { at, submission, first, ram }, Step::ReadBack { dst: back, src: view_heap.0, region }))
    }

    /// The submission of `shot` went.
    pub(super) fn sent(&mut self, shot: Shot) {
        let at = shot.at;
        self.sent[at] = Some(shot);
    }

    /// Compares what the submissions up to `finished` brought back.
    pub(super) fn settle(&mut self, finished: u64) {
        let Some((_, data)) = &self.back else { return };
        for sent in &mut self.sent {
            let Some(Shot { at, first, ram, .. }) = sent.take_if(|shot| shot.submission <= finished) else { continue };
            // SAFETY: the part of the mapping that this shot's copy wrote, and no later one before it is taken.
            let card = unsafe { &*data.add(at * BYTES as usize).cast::<[[u8; RECORD as usize]; PLACES as usize]>() };
            let mut looked = 0;
            for ((place, ram), card) in (first..).zip(&ram).zip(card) {
                let Some(ram) = ram else { continue };
                looked += 1;
                let card = record_of(card);
                if *ram == card {
                    self.doubted.take_if(|doubted| *doubted == place);
                } else if self.doubted.replace(place) == Some(place) {
                    self.doubted = None;
                    let count = CARD_OLD.hit();
                    if should_warn_pow2(count) {
                        tracing::error!(place, ?ram, ?card, count, "view records: the card's copy of a place is old (counted; said at each count that doubles)");
                    }
                }
            }
            report::CARD_CHECKED.looked(looked);
        }
    }
}
