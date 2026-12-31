//! Views in the title's view heap that are null, as nobody has made their image, while lists are sent that pick by index: how many, what they are, and what becomes of each.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use super::*;
use crate::resource::CellId;

/// Views without an image noted before the first look for those that went.
pub(super) const COLD: usize = 1024;

/// Why nobody has made the image of a view, as it was counted.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Cause {
    /// A texture object the title fills, whose bytes it never stated: its copy would hold zeros, which null reads as well. The statement makes the image.
    Unstated,
    /// One whose bytes it stated: only behind this submission's look at such views, or the host refused the image.
    Stated,
    /// A texture object the host writes, before its first use other than by index: null reads zeros where the image holds nothing yet either, but what shaders write through it is lost.
    HostWrites,
    /// A view placed over title memory.
    Placed,
    /// Its object is released.
    Released,
}

const CAUSES: [&str; 5] = ["title_fills_never_stated", "title_fills_stated", "host_writes_no_first_use", "placed", "released"];

/// How a counted view is remembered at its number.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Told {
    cause: Cause,
    writes: bool,
}

/// By cause, and for each those that read and those that write: counted, got their image, written over or ended while null.
static NULLS: [[[AtomicU64; 3]; 2]; CAUSES.len()] = [const { [const { [const { AtomicU64::new(0) }; 3] }; 2] }; CAUSES.len()];
const SEEN: usize = 0;
const MADE: usize = 1;
const WENT: usize = 2;

impl Told {
    fn hit(self, what: usize) {
        NULLS[self.cause as usize][usize::from(self.writes)][what].fetch_add(1, Relaxed);
    }
}

/// For the report: all counted so far, what they are, and of each kind how many are null still, got their image, or went while null.
pub(in crate::descriptor::cardrec) fn line() -> String {
    use std::fmt::Write as _;
    let all = NULLS.each_ref().map(|by| by.each_ref().map(|counts| counts.each_ref().map(|count| count.load(Relaxed))));
    let still = |[seen, made, went]: [u64; 3]| seen.saturating_sub(made + went);
    let sum = |what: fn([u64; 3]) -> u64| all.iter().flatten().map(|&counts| what(counts)).sum::<u64>();
    let mut out = format!(
        "null_for_picks={} [still_null={} got_image={} went_null={}; of them",
        sum(|counts| counts[SEEN]),
        all.iter().flatten().map(|&counts| still(counts)).sum::<u64>(),
        sum(|counts| counts[MADE]),
        sum(|counts| counts[WENT])
    );
    for (cause, by) in CAUSES.iter().zip(&all) {
        for (kind, &counts) in ["read", "write"].iter().zip(by) {
            if counts[SEEN] != 0 {
                let _ = write!(out, " {cause}_{kind}={}(still={} got={} went={})", counts[SEEN], still(counts), counts[MADE], counts[WENT]);
            }
        }
    }
    out.push(']');
    out
}

/// For the line of what stayed black: how many are null still, of those the ones where a shader would find something else than zeros or write what is kept, got their image, and went while null.
pub(in crate::descriptor::cardrec) fn became() -> [u64; 4] {
    let mut became = [0; 4];
    for (cause, by) in NULLS.iter().enumerate() {
        for (writes, counts) in by.iter().enumerate() {
            let [seen, made, went] = counts.each_ref().map(|count| count.load(Relaxed));
            let still = seen.saturating_sub(made + went);
            let zeros = cause == Cause::Released as usize || writes == 0 && [Cause::Unstated as usize, Cause::HostWrites as usize].contains(&cause);
            became = [became[0] + still, became[1] + if zeros { 0 } else { still }, became[2] + made, became[3] + went];
        }
    }
    became
}

/// A view found null: its number and life, one of its places, and its object's cell.
struct Null {
    noted: (Number, u64),
    place: Place,
    view: View,
    cell: Option<CellId>,
}

impl Null {
    /// Why, the title address and the format. Takes the table of the title's textures: past lock C.
    fn look(&self) -> (Told, Option<u64>, u32) {
        let writes = matches!(self.view, View::Unordered(..) | View::Placed(true, ..));
        let (cause, address, format) = match &self.view {
            View::Placed(_, resource, desc) => (Cause::Placed, Some(crate::descriptor::host::placed_address(desc)), if desc[0] != 0 { desc[0] } else { resource[8] }),
            View::Shader(of, _) | View::Unordered(of, ..) => match self.cell.and_then(|cell| crate::resource::object_stands(*of as crate::object::This, cell)) {
                Some(crate::resource::Standing { address, format, title_fills, stated }) => {
                    let cause = match (title_fills, stated) {
                        (false, _) => Cause::HostWrites,
                        (true, false) => Cause::Unstated,
                        (true, true) => Cause::Stated,
                    };
                    (cause, address, format)
                }
                None => (Cause::Released, None, 0),
            },
            _ => (Cause::Released, None, 0),
        };
        (Told { cause, writes }, address, format)
    }
}

#[cfg(test)]
impl CardRecords {
    /// How many views without an image wait to be counted.
    pub(crate) fn test_cold(&self) -> usize {
        self.hold().cold.len()
    }
}

impl CardRecords {
    /// Counts the views written since the last call that nobody made an image for. Expects: as [`CardRecords::work_off`], and called after it.
    pub(in crate::descriptor::cardrec) fn count_nulls(&self) {
        let nulls = self.hold().nulls(self);
        if nulls.is_empty() {
            return;
        }
        let looked: Vec<_> = nulls.into_iter().map(|null| (null.look(), null)).collect();
        for ((told, address, format), Null { place, view, .. }) in &looked {
            told.hit(SEEN);
            let count = report::NULL_FOR_PICKS.hit();
            if should_warn_pow2(count) {
                tracing::warn!(place, ?address, format, cause = CAUSES[told.cause as usize], writes = told.writes, ?view, count, "view records: a view shaders may pick by index has no image, they find null (each view counted once, gpu.cardrec null_for_picks; said at each count that doubles)");
            }
        }
        let mut hold = self.hold();
        for ((told, ..), Null { noted, .. }) in looked {
            hold.remember(noted, told);
        }
    }
}

impl Links {
    /// `place` got `number`.
    pub(super) fn note_cold(&mut self, all: &CardRecords, number: Number, place: Place) {
        let node = &mut self.nodes[number.0 as usize];
        if node.last == Last::NotMade && !node.null_noted && place < all.places.first_cpu() {
            node.null_noted = true;
            self.cold.push((number, node.life));
            if self.cold.len() >= self.cold_sweep {
                self.sweep_cold();
            }
        }
    }

    /// Whether the number still has the view of life `life`, and that no image.
    fn is_cold(&self, &(number, life): &(Number, u64)) -> bool {
        self.node(number).is_some_and(|node| node.life == life && node.last == Last::NotMade)
    }

    /// Twice what is left may come before the next one: a title that writes views and sends no list that picks costs one entry for each number at most, twice over.
    fn sweep_cold(&mut self) {
        let mut cold = std::mem::take(&mut self.cold);
        cold.retain(|noted| self.is_cold(noted));
        self.cold_sweep = COLD.max(2 * cold.len());
        self.cold = cold;
    }

    /// Those noted that are null still.
    fn nulls(&mut self, all: &CardRecords) -> Vec<Null> {
        let mut nulls = Vec::new();
        for noted @ (number, _) in std::mem::take(&mut self.cold) {
            // One written over a view of the same texture may show that one's image still.
            if !self.is_cold(&noted) || self.slot(number) != NULL_SLOT {
                continue;
            }
            let node = &self.nodes[number.0 as usize];
            if let Some(&place) = node.places.iter().find(|&&place| place < all.places.first_cpu()) {
                nulls.push(Null { noted, place, view: node.view.clone(), cell: node.cell.as_ref().map(|cell| cell.id()) });
            }
        }
        nulls
    }

    /// What becomes of the view of `noted`, counted as `told`, is told from now on; or at once, if that came between.
    fn remember(&mut self, noted @ (number, life): (Number, u64), told: Told) {
        if self.is_cold(&noted) {
            self.nodes[number.0 as usize].null_told = Some(told);
        } else {
            let shown = self.node(number).is_some_and(|node| node.life == life && node.last == Last::Shown);
            told.hit(if shown { MADE } else { WENT });
        }
    }

    /// `number` was given an answer, or its last place is gone.
    #[inline]
    pub(super) fn null_over(&mut self, number: Number) {
        let node = &mut self.nodes[number.0 as usize];
        if node.null_told.is_none() {
            return;
        }
        let over = match node.last {
            _ if node.places.is_empty() => WENT,
            Last::Shown => MADE,
            Last::Gone(_) => WENT,
            Last::NotMade | Last::Kept { .. } | Last::NoSlot(_) => return,
        };
        if let Some(told) = node.null_told.take() {
            told.hit(over);
        }
    }
}
