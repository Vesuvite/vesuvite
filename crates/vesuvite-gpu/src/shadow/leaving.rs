//! Card memory that was let go while a view record may still say where it is: it lives until no list can read such a record any more.
//!
//! A record in title memory names an address, of a copy ([`crate::fixed::CardAt::Copy`]) or of the title's own ([`crate::fixed::CardAt::Final`]), and holds nothing. Who lets such memory go has the address answered with "not there" first, then tells the range (`crate::descriptor::cardrec::memory_moved`), then leaves it here. Only the next submission's point 1 writes the records there again. A list that begins in between fills its table from the old record.
//!
//! **When its ticket is taken.** At the first point 1 after the records were written again at which the card's own copy of them has caught up: a shader that picks a view by its index reads that one, and it lags where a place was busy or a submission did not go (`cardrec::patch::caught_up`). The queue of free slots goes by the same rule. A ticket waits for every list that is open or not sent yet, so for one that has the address in its push data, and a later list finds no record that names it.
//!
//! Without final records no record names anything, and memory goes as it did.

use std::sync::atomic::Ordering::Relaxed;

use super::*;
use crate::frame::Reached;
use crate::reclaim::EpochTicket;

/// Let go, and its bytes on the card, which count as leaving until it is dropped.
struct Leaves {
    bytes: u64,
    _item: Box<dyn Send>,
}

/// Bytes leaving now, and the most at once.
static BYTES: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

impl Leaves {
    fn new(bytes: u64, item: impl Send + 'static) -> Self {
        let now = BYTES[0].fetch_add(bytes, Relaxed) + bytes;
        BYTES[1].fetch_max(now, Relaxed);
        Self { bytes, _item: Box::new(item) }
    }
}

impl Drop for Leaves {
    fn drop(&mut self) {
        BYTES[0].fetch_sub(self.bytes, Relaxed);
    }
}

#[derive(Default)]
struct Leaving {
    /// Let go, and the records that name it not written again yet.
    named: Vec<Leaves>,
    /// Those records are written again in title memory, but the card keeps old ones for the lists behind the ticket, which may pick them by index (`cardrec::write::later`).
    picked: std::collections::VecDeque<(EpochTicket, Leaves)>,
    /// They are written again for the card too, and may not be there.
    written: Vec<Leaves>,
}

static LEAVING: Mutex<Leaving> = Mutex::new(Leaving { named: Vec::new(), picked: std::collections::VecDeque::new(), written: Vec::new() });

fn leaving() -> std::sync::MutexGuard<'static, Leaving> {
    LEAVING.lock().unwrap_or_else(|e| e.into_inner())
}

/// `copy` is not in the table any more, and its range was told **before** this call. `unnamed` lets it go at once, if no record can name it.
pub(super) fn leave(copy: Arc<Shadow>, unnamed: impl FnOnce(Arc<Shadow>)) {
    if copy.fills_itself() && crate::descriptor::cardrec::shared::all().is_some() {
        let leaves = Leaves::new(copy.host_shape().0, copy);
        leaving().named.push(leaves);
    } else {
        unnamed(copy);
    }
}

/// `memory` gives `bytes` of the card back when dropped, at addresses that [`crate::fixed::card_of`] does not answer with any more, and whose range was told **before** this call. It is dropped behind the lists and submissions of now, or, where records may name it, of when none does.
pub(crate) fn leave_memory(bytes: u64, memory: impl Send + 'static) {
    if crate::descriptor::cardrec::shared::all().is_some() {
        let leaves = Leaves::new(bytes, memory);
        leaving().named.push(leaves);
    } else {
        crate::frame::retire(memory);
    }
}

/// Point 1 of a submission: `answer_moved` writes the records of memory that moved again, and the memory that no list can find from now on gets its ticket. `caught_up`: the card's copy of the records has all that was marked before the last point 1's `collect`. `answer_moved` has the card's old records written anew whose lists `reached` covers, and says whether it keeps others still, whose `ticket`s are no later than one taken now. Expects: the submit thread.
pub(crate) fn let_leaving_go(caught_up: bool, ticket: impl Fn() -> EpochTicket, reached: &Reached, answer_moved: impl FnOnce() -> bool) {
    let (gone, told) = {
        let mut leaving = leaving();
        let gone = if caught_up { std::mem::take(&mut leaving.written) } else { Vec::new() };
        // Before the ranges are looked at: one let go after this may have told its range too late for that look.
        (gone, std::mem::take(&mut leaving.named))
    };
    gone.into_iter().for_each(crate::frame::retire);
    let kept = answer_moved();
    let mut leaving = leaving();
    while let Some((_, picked)) = leaving.picked.pop_front_if(|(ticket, _)| reached.covers(ticket)) {
        leaving.written.push(picked);
    }
    if kept {
        let ticket = ticket();
        leaving.picked.extend(told.into_iter().map(|leaves| (ticket, leaves)));
    } else {
        leaving.written.extend(told);
    }
}

/// What waits here now, without its ticket.
pub(crate) fn leaving_now() -> usize {
    let leaving = leaving();
    leaving.named.len() + leaving.picked.len() + leaving.written.len()
}

/// The bytes let go that the card still has, now and at most, behind their ticket too.
pub(crate) fn leaving_bytes() -> [u64; 2] {
    BYTES.each_ref().map(|bytes| bytes.load(Relaxed))
}
