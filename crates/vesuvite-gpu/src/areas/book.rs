//! What lies where in the areas: which areas there are, their free, live and resting ranges. No card and no title memory here; the caller makes the areas.

use std::collections::BTreeMap;
use std::sync::Arc;

use vesuvite_gpu_abi::push_plan::ROOT_VIEW_TAIL;

/// Bytes at an area's end that are never handed out: a read a little past the last buffer stays inside its memory, as on the console.
pub(super) const TAIL: u64 = 64 << 10;
/// The bytes of an area on a card with room.
pub(super) const UNIT: u64 = 64 << 20;
/// An area's address and bytes are a multiple of this.
pub(super) const STEP: u64 = 16 << 20;
/// A larger buffer gets an area of its own if no other has room.
const LARGEST_SHARED: u64 = UNIT / 2;
const _: () = assert!(LARGEST_SHARED + TAIL <= UNIT && UNIT.is_multiple_of(STEP));

/// What writes a buffer. One area holds one kind.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Kind {
    /// The CPU alone: the card only reads it.
    Written,
    /// The CPU and the card.
    Both,
    /// The card alone.
    Card,
    /// The CPU, at a moment a list may still read the bytes before: card-only, sent up in order ([`super::ordered`]).
    Ordered,
}

impl Kind {
    pub(super) const ALL: [Kind; 4] = [Kind::Written, Kind::Both, Kind::Card, Kind::Ordered];

    pub(super) const fn name(self) -> &'static str {
        ["cpu", "both", "card", "ordered"][self as usize]
    }

    /// Whether the card's memory for it has no CPU side.
    pub(super) const fn on_the_card_alone(self) -> bool {
        matches!(self, Kind::Card | Kind::Ordered)
    }

    /// The least alignment: what a constant view may start on, or the pages the CPU side of card-only memory is opened by.
    const fn least(self) -> u64 {
        match self {
            Kind::Written | Kind::Both => 256,
            Kind::Card | Kind::Ordered => 4096,
        }
    }
}

impl Maker {
    /// The same for every ring of the kind: what a log line is said once for.
    pub(super) fn of_any_ring(self) -> Maker {
        Maker { ring: self.ring.map(|_| 0), ..self }
    }
}

/// Where an area's memory is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Home {
    /// Card memory the CPU has mapped at the same address.
    Mapped,
    /// RAM the card reads at the same address.
    Ram,
    /// Card memory with no CPU side.
    Card,
}

impl Home {
    fn takes(self, kind: Kind) -> bool {
        (self == Home::Card) == kind.on_the_card_alone()
    }
}

/// A title buffer in an area.
#[derive(Clone)]
pub(super) struct Buffer {
    pub(super) kind: Kind,
    /// The bytes the title asked for, and those taken for them.
    pub(super) asked: u64,
    taken: u64,
    pub(super) maker: Maker,
    /// How often it was written: initial data, then write locks closed on it.
    pub(super) written: u32,
    /// Card-only: its CPU side has RAM of its own, and the locks that hold it open now.
    pub(super) opened: bool,
    pub(super) openers: u32,
    /// Its range's holder, once a send to it was queued.
    pub(super) lease: Option<Arc<super::Lease>>,
}

impl Buffer {
    /// Its range, once freed; it lies at `at`.
    pub(super) fn rest(&self, at: u64) -> Rest {
        Rest { at, taken: self.taken }
    }
}

/// What the title's creation of a buffer said.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct Maker {
    pub(crate) bind: u16,
    pub(crate) mem_flags: u16,
    /// The number of the ring it is a member of: the title writes the members in turn, and is to come back to one only when the card is done with it ([`super::rings`]).
    pub(crate) ring: Option<u32>,
    /// Made with initial data.
    pub(crate) data: bool,
}

struct Area {
    at: u64,
    len: u64,
    home: Home,
    /// The kind of its buffers, none while it holds none.
    kind: Option<Kind>,
    /// Free runs by offset, joined.
    free: BTreeMap<u64, u64>,
    live: BTreeMap<u64, Buffer>,
    /// The live buffers' [`Buffer::asked`] and `taken` together.
    asked: u64,
    taken: u64,
    /// Bytes freed that wait for their ticket.
    resting: u64,
    /// The end of what was ever handed out: past it the memory is as it was made.
    high: u64,
}

/// A hand-out.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Given {
    pub(super) at: u64,
    pub(super) taken: u64,
    pub(super) home: Home,
    /// Bytes from its start an earlier buffer may have used.
    pub(super) used: u64,
}

/// A freed range that waits for its ticket.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Rest {
    pub(super) at: u64,
    pub(super) taken: u64,
}

/// A kind's figures.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct Use {
    pub(super) areas: u64,
    pub(super) in_ram: u64,
    pub(super) buffers: u64,
    pub(super) asked: u64,
    pub(super) taken: u64,
    pub(super) resting: u64,
}

#[derive(Default)]
pub(super) struct Book {
    areas: Vec<Area>,
}

impl Book {
    pub(super) const fn new() -> Self {
        Self { areas: Vec::new() }
    }

    /// The areas made so far.
    pub(super) fn areas(&self) -> usize {
        self.areas.len()
    }

    /// Whether there is one the CPU writes: mapped at its address, on the card or in RAM.
    pub(super) fn has_written(&self) -> bool {
        self.areas.iter().any(|area| area.home != Home::Card)
    }

    /// Where the next area of `[from, to)` starts: right behind those there are.
    pub(super) fn end(&self, from: u64, to: u64) -> u64 {
        let there = self.areas.iter().rev().find(|a| from <= a.at && a.at < to);
        there.map_or(from, |a| a.at + a.len)
    }

    /// The bytes area `i` lacks to have [`ROOT_VIEW_TAIL`] of others behind it with no gap: a shader reads a table bound by address with no size, and
    /// wrong data of the title's may carry it that far. Nothing is handed out from an area that lacks any. What one has it keeps, as no area ever goes.
    fn lacks(&self, i: usize) -> u64 {
        let end = |a: &Area| a.at + a.len;
        let joined = self.areas[i..].windows(2).take_while(|pair| end(&pair[0]) == pair[1].at);
        let behind: u64 = joined.map(|pair| pair[1].len).sum();
        ROOT_VIEW_TAIL.saturating_sub(behind)
    }

    /// The areas buffers may lie in, by number.
    fn open(&self) -> impl Iterator<Item = (usize, &Area)> {
        self.areas.iter().enumerate().filter(|&(i, _)| self.lacks(i) == 0)
    }

    /// If an area of `home` could take the buffer and only lacks memory behind it: the bytes to make there, a multiple of `step`.
    pub(super) fn behind(&self, kind: Kind, home: Home, asked: u64, alignment: u64, step: u64) -> Option<u64> {
        let of = |a: &Area| a.home == home && a.kind.is_none_or(|k| k == kind) && a.fit(kind, asked, alignment).is_some();
        let lacks = self.areas.iter().enumerate().filter(|(_, a)| of(a)).map(|(i, _)| self.lacks(i)).filter(|&lacks| lacks > 0);
        lacks.min().map(|lacks| lacks.next_multiple_of(step))
    }

    /// The longest free run for `kind` in memory of `home`, of what may be handed out.
    pub(super) fn room(&self, kind: Kind, home: Home) -> u64 {
        let of = self.open().filter(|(_, a)| a.home == home && a.kind.is_none_or(|k| k == kind));
        of.flat_map(|(_, a)| a.free.values()).copied().max().unwrap_or(0)
    }

    /// The bytes of an area for `size` bytes, a multiple of `step`: [`UNIT`], or a part of it where memory is short.
    pub(super) fn area_for(size: u64, step: u64) -> u64 {
        (size + TAIL).next_multiple_of(step)
    }

    /// An area was made, where none is.
    pub(super) fn add(&mut self, at: u64, len: u64, home: Home) {
        debug_assert!(at.is_multiple_of(STEP) && len.is_multiple_of(STEP) && len > TAIL && self.areas.iter().all(|a| a.at + a.len <= at || at + len <= a.at));
        let i = self.areas.partition_point(|a| a.at < at);
        self.areas.insert(i, Area { at, len, home, kind: None, free: BTreeMap::from([(0, len - TAIL)]), live: BTreeMap::new(), asked: 0, taken: 0, resting: 0, high: 0 });
    }

    /// The first `asked` bytes free for `kind` on `alignment`, in an area that has the kind or holds nothing. Never across an area's end.
    pub(super) fn give(&mut self, kind: Kind, asked: u64, alignment: u64, maker: Maker) -> Option<Given> {
        // RAM only where the card's memory has no room.
        let (i, (at, taken)) = [(false, Some(kind)), (false, None), (true, Some(kind)), (true, None)].into_iter().find_map(|(ram, has)| {
            let of = |a: &Area| a.kind == has && a.home.takes(kind) && (a.home == Home::Ram) == ram;
            self.open().filter(|(_, a)| of(a)).find_map(|(i, a)| a.fit(kind, asked, alignment).map(|fit| (i, fit)))
        })?;
        let area = &mut self.areas[i];
        area.kind = Some(kind);
        area.cut(at, taken);
        area.asked += asked;
        area.taken += taken;
        area.live.insert(at, Buffer { kind, asked, taken, maker, written: u32::from(maker.data), opened: false, openers: 0, lease: None });
        let used = area.high.saturating_sub(at).min(taken);
        area.high = area.high.max(at + taken);
        Some(Given { at: area.at + at, taken, home: area.home, used })
    }

    fn area(&mut self, at: u64) -> Option<&mut Area> {
        let next = self.areas.partition_point(|a| a.at <= at);
        self.areas[..next].last_mut().filter(|a| at < a.at + a.len)
    }

    /// The buffer that starts at `at` is freed: its range waits.
    pub(super) fn free(&mut self, at: u64) -> Option<(Rest, Buffer, Home)> {
        let area = self.area(at)?;
        let buffer = area.live.remove(&(at - area.at))?;
        area.asked -= buffer.asked;
        area.taken -= buffer.taken;
        area.resting += buffer.taken;
        Some((Rest { at, taken: buffer.taken }, buffer, area.home))
    }

    /// The ticket of a freed range is reached.
    pub(super) fn rested(&mut self, rest: Rest) {
        let Some(area) = self.area(rest.at) else { return };
        area.resting -= rest.taken;
        area.join(rest.at - area.at, rest.taken);
        if area.live.is_empty() && area.resting == 0 {
            area.kind = None;
        }
    }

    /// The buffer that holds `at`: its start, and the buffer.
    pub(super) fn holding(&mut self, at: u64) -> Option<(u64, &mut Buffer, Home)> {
        let area = self.area(at)?;
        let (base, home) = (area.at, area.home);
        let (&start, buffer) = area.live.range_mut(..=at - base).next_back()?;
        (at - base < start + buffer.taken).then_some((base + start, buffer, home))
    }

    /// The figures by kind; areas that hold nothing are the last.
    pub(super) fn figures(&self) -> ([Use; Kind::ALL.len()], Use) {
        let (mut by, mut empty) = ([Use::default(); Kind::ALL.len()], Use::default());
        for area in &self.areas {
            let of = area.kind.map_or(&mut empty, |kind| &mut by[kind as usize]);
            of.areas += 1;
            of.in_ram += u64::from(area.home == Home::Ram);
            of.buffers += area.live.len() as u64;
            of.asked += area.asked;
            of.taken += area.taken;
            of.resting += area.resting;
        }
        (by, empty)
    }
}

impl Area {
    /// The first free place for `asked` bytes of `kind` on `alignment`, and the bytes it takes.
    fn fit(&self, kind: Kind, asked: u64, alignment: u64) -> Option<(u64, u64)> {
        let taken = asked.max(1).checked_next_multiple_of(kind.least())?;
        // On three times the alignment, so a view of 12-byte elements that begins on an element of its buffer begins on one of the area.
        let step = alignment.max(kind.least()).checked_mul(3)?;
        let fits = |(&from, &len): (&u64, &u64)| from.checked_next_multiple_of(step).filter(|at| at + taken <= from + len);
        self.free.iter().find_map(fits).map(|at| (at, taken))
    }

    fn cut(&mut self, at: u64, len: u64) {
        let Some((&from, &run)) = self.free.range(..=at).next_back() else { return };
        self.free.remove(&from);
        if from < at {
            self.free.insert(from, at - from);
        }
        if at + len < from + run {
            self.free.insert(at + len, from + run - at - len);
        }
    }

    fn join(&mut self, mut at: u64, mut len: u64) {
        if let Some((&from, &run)) = self.free.range(..at).next_back()
            && from + run == at
        {
            self.free.remove(&from);
            (at, len) = (from, len + run);
        }
        if let Some(run) = self.free.remove(&(at + len)) {
            len += run;
        }
        self.free.insert(at, len);
    }
}

#[cfg(test)]
#[path = "book_tests.rs"]
mod tests;
