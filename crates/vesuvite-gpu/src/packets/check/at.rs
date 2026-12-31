//! What stands at title addresses, for the check of late packets: the tables that packets look up by address keep what stood at each call ([`Answers`]), and each lookup of a run is held against that.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use super::put::{By, Found};
use super::told::{Case, Explained, Kind, N, Skipped, add, differs, explained, skip};
use super::{in_run, on};
use crate::list::asof::{Answers, Counts};

/// What a lookup finds: what is told apart of it.
pub(crate) type What = [u64; 2];

/// Something that stood at a place.
#[derive(Clone)]
struct Stood {
    what: What,
    /// Its own number: the same `what` may come again, for another thing.
    number: u64,
    /// A packet's run put it there.
    by_packet: bool,
    /// Of a top level.
    by: By,
}

/// A key of a table looked up by title address.
pub(crate) trait Place: Ord + Copy {
    /// The least key above it.
    fn after(self) -> Self;
    fn address(self) -> u64;
}

impl Place for u64 {
    fn after(self) -> Self {
        self + 1
    }

    fn address(self) -> u64 {
        self
    }
}

impl Place for (u64, [u32; 14]) {
    fn after(mut self) -> Self {
        // The last word is padding and 0 in every key (`resource::placed_desc_key`).
        self.1[13] += 1;
        self
    }

    fn address(self) -> u64 {
        self.0
    }
}

/// One table's answers now and for the lists that are behind.
pub(crate) struct History<K> {
    name: &'static str,
    kind: Kind,
    compared: N,
    /// A lookup makes what it does not find: nothing there at the call says nothing.
    makes: bool,
    answers: Answers<K, Stood>,
    /// Packets recorded before this number have no answer kept any more.
    since: AtomicU64,
}

static NUMBER: AtomicU64 = AtomicU64::new(0);

/// `resource::TARGETS_AT`.
pub(crate) static TARGETS: History<u64> = History::new("targets", Kind::TargetAt, N::TargetsAt, false);
/// `resource::ADDRESSED`: the first of the title's objects at an address.
pub(crate) static OBJECTS: History<u64> = History::new("objects", Kind::ObjectAt, N::ObjectsAt, false);
/// `resource::PLACED_TEXTURES`.
pub(crate) static PLACED: History<(u64, [u32; 14])> = History::new("placed", Kind::PlacedAt, N::PlacedAt, true);
/// The top levels of `rt`'s structures: the card address, and where the instances' positions lie.
pub(crate) static TOPS: History<u64> = History::new("tops", Kind::Structure, N::Structures, false);

/// The addresses that placed views of textures ever named, each from its first naming on: told of ahead of the view's record, so a packet that can have read the record is from after it. Only kept, never held against a call itself.
pub(crate) static NAMED: History<u64> = History::new("named", Kind::ObjectAt, N::ObjectsAt, false);

impl History<u64> {
    /// A view names `at`; its record is not written yet.
    #[inline]
    pub(crate) fn named(&self, at: u64) {
        self.changed(at, Some([0, 0]));
    }

    /// Whether a view named `at` for the first time after the packets of `epoch`; false where that is not known.
    fn first_named_since(&self, at: u64, epoch: u64) -> bool {
        epoch >= self.since.load(Ordering::Acquire) && self.answers.at(at, epoch).is_none() && self.answers.at(at, u64::MAX).is_some()
    }
}

impl<K: Place> History<K> {
    const fn new(name: &'static str, kind: Kind, compared: N, makes: bool) -> Self {
        Self { name, kind, compared, makes, answers: Answers::new(), since: AtomicU64::new(0) }
    }

    /// `what` stands at `at` from here on; called under the table's own lock.
    #[inline]
    pub(crate) fn changed(&self, at: K, what: Option<What>) {
        if on() {
            self.change(at, what);
        }
    }

    fn change(&self, at: K, what: Option<What>) {
        let standing = self.answers.at(at, u64::MAX);
        if standing.as_ref().map(|stood| stood.what) == what {
            if let Some(stood) = standing.filter(|_| self.kind == Kind::Structure) {
                stood.by.again();
            }
            return;
        }
        if self.answers.full() {
            self.since.store(self.answers.forget(), Ordering::Release);
            static SAID: AtomicBool = AtomicBool::new(false);
            if !SAID.swap(true, Ordering::Relaxed) {
                tracing::error!(table = self.name, "packet_check: a list stayed behind so many changes that its old answers were let go; its lookups are not compared (said once; counted)");
            }
        }
        match what {
            Some(what) => {
                let number = NUMBER.fetch_add(1, Ordering::Relaxed) + 1;
                let by = if self.kind == Kind::Structure { By::now() } else { By::default() };
                self.answers.insert(&[at], &Stood { what, number, by_packet: crate::list::running(), by });
            }
            None => self.answers.remove(at..at.after()),
        }
    }

    /// A lookup at `at` found `found`: held against the call's answer if a checked packet asks.
    #[inline]
    pub(crate) fn looked(&self, at: K, found: Option<What>) {
        if on() {
            self.compare(at, found);
        }
    }

    fn compare(&self, at: K, found: Option<What>) {
        in_run(|sheet, ran| {
            if ran.epoch < self.since.load(Ordering::Acquire) {
                skip(Skipped::AnswerGone, 1);
                return;
            }
            let (then, now) = (self.answers.at(at, ran.epoch), self.answers.at(at, u64::MAX));
            let (then, now) = (then.as_ref(), now.as_ref());
            let same_thing = then.map(|stood| stood.number) == now.map(|stood| stood.number);
            let same = then.map(|stood| stood.what) == found && (same_thing || now.map(|stood| stood.what) != found);
            if !same && self.makes && then.is_none() {
                skip(Skipped::MadeByLookup, 1);
                return;
            }
            add(self.compared, 1);
            if same {
                return;
            }
            let by_packet = then.is_none() && now.is_some_and(|stood| stood.by_packet && Some(stood.what) == found);
            let field = || format!("what stands at an address ({})", self.name);
            let said = |what: Option<What>| what.map_or_else(|| "nothing".into(), |[a, b]| format!("{a:#x}, {b:#x}"));
            if self.kind == Kind::Structure && then.is_none() && !by_packet
                && let Some(stood) = now.filter(|stood| Some(stood.what) == found)
            {
                let unsent = Found::new(stood.by.clone(), sheet, ran, field(), said(found), at.address()).tell(ran);
                ran.unsent.extend(unsent);
                return;
            }
            if matches!(self.kind, Kind::ObjectAt | Kind::TargetAt)
                && then.is_none()
                && !by_packet
                && now.is_some_and(|stood| Some(stood.what) == found)
                && NAMED.first_named_since(at.address(), ran.epoch)
            {
                explained(Explained::NamedSince, || Case { place: sheet.place(ran), field: field(), call: "nothing, and no view had named the address".into(), run: said(found), address: at.address() });
                return;
            }
            let kind = if by_packet { Kind::MadeByPacket } else { self.kind };
            if !ran.told.insert((kind, at.address())) {
                return;
            }
            differs(kind, || Case {
                place: sheet.place(ran),
                field: field(),
                call: said(then.map(|stood| stood.what)),
                run: format!("{}{}", said(found), if same_thing || then.map(|stood| stood.what) != found { "" } else { " (another one)" }),
                address: at.address(),
            });
        });
    }

    fn counts(&self) -> (&'static str, Counts) {
        (self.name, self.answers.take_counts())
    }
}

/// The old answers each table keeps.
pub(super) fn counts() -> [(&'static str, Counts); 5] {
    [TARGETS.counts(), OBJECTS.counts(), PLACED.counts(), TOPS.counts(), NAMED.counts()]
}

#[cfg(test)]
#[path = "at_tests.rs"]
mod tests;
