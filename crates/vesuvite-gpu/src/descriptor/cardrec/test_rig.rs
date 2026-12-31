//! A final set in small, title memory for its places, and a clock: what the tests of views, numbers and points write into.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::{Arc, Mutex};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering::SeqCst};
use std::thread::ThreadId;

use vesuvite_gpu_abi::Writers;
use vesuvite_gpu_abi::view_record::{Content, NULL_SLOT, WORD_SLOT, unpack};

#[allow(unused_imports)]
pub(crate) use super::record::links::stops;
use super::numbers::{Number, Numbers};
use super::now::{ShownId, ShownImage};
use super::places::{Places, Words};
use super::record::{Shows, shows};
use super::shared::{CardRecords, Outside};
use super::slots::{Class, Hands, Slots};
use crate::descriptor::stripes::read_words;
use crate::descriptor::{View, key_for, view_with_key};
use crate::fixed::{CardAt, HeapName};
use crate::frame::Reached;
use crate::reclaim::ReclaimEpoch;

pub(crate) const PLACES: u32 = 32;
pub(crate) const SLOTS: u32 = 1024;
pub(crate) const AT: u64 = 0x5_6000_0000;
/// In the graphics heap, whose memory is the run's: copies of its records need no look of their own. That at [`AT`] may go.
pub(crate) const STAYS: u64 = 0x2200_0000;
pub(crate) const COPY: u64 = 0x10_0000_0000;

#[derive(Clone, Debug, PartialEq)]
pub(crate) enum InSlot {
    Buffer(u64, u64),
    Typed(View),
    /// The slot behind a typed one.
    Twin(View),
    Sampler(View),
    Image(ShownId),
}

/// The card and the title's memory: every address is final but those from `odd` on, which are `answer`.
pub(crate) struct Card {
    slots: &'static Slots,
    pub(crate) set: Mutex<BTreeMap<u32, InSlot>>,
    /// Buffers told and not sent: the slot, by whom, and what it is to show.
    waiting: Mutex<BTreeMap<u32, (ThreadId, InSlot)>>,
    pub(crate) odd: Mutex<Option<(u64, CardAt)>>,
    /// Memory that moves between a writer's two questions.
    pub(crate) after_one: Mutex<Option<CardAt>>,
    pub(crate) refuses: AtomicBool,
    /// How often everything told was sent at once.
    pub(crate) sent_all: AtomicU32,
    /// Nobody can tell what a slot shows.
    pub(crate) cannot_tell: AtomicBool,
    /// Freed slots of buffers are to be nulled too.
    pub(crate) nulls_freed: AtomicBool,
    /// The addresses are those of `crate::fixed`, not `odd`'s.
    pub(crate) as_the_run: AtomicBool,
    /// What a view that finds the set full is told of the lists that are done.
    pub(crate) due: Mutex<Option<Reached>>,
    /// Memory the card has no more, by its number of [`BLOCK`] bytes.
    pub(crate) away: Mutex<BTreeSet<u64>>,
    /// Runs on whoever has a typed buffer shown, before that returns.
    pub(crate) at_typed: Mutex<Option<Arc<dyn Fn() + Send + Sync>>>,
}

pub(crate) const BLOCK: u64 = 64 << 10;

impl Outside for Card {
    fn card_of(&self, at: u64, len: u64) -> CardAt {
        if self.as_the_run.load(SeqCst) {
            return crate::fixed::card_of(at, len);
        }
        if self.away.lock().unwrap().contains(&(at / BLOCK)) {
            return CardAt::NotMoved(HeapName::of(at));
        }
        let mut odd = self.odd.lock().unwrap();
        let answer = odd.filter(|&(from, _)| at >= from).map_or(CardAt::Final(at), |(from, answer)| match answer {
            CardAt::Copy(card) => CardAt::Copy(card + (at - from)),
            answer => answer,
        });
        if let Some(next) = self.after_one.lock().unwrap().take() {
            *odd = odd.map(|(from, _)| (from, next));
        }
        answer
    }

    fn take(&self, class: Class) -> u32 {
        Hands::new(self.slots).take(class)
    }

    fn reached(&self) -> Option<Reached> {
        *self.due.lock().unwrap()
    }

    fn show_buffer(&self, slot: u32, at: u64, len: u64) -> bool {
        let takes = !self.refuses.load(SeqCst);
        if takes {
            let was = self.waiting.lock().unwrap().insert(slot, (std::thread::current().id(), InSlot::Buffer(at, len)));
            assert_eq!(was, None, "slot {slot} was given to another view while its last one was on its way to the card");
        }
        takes
    }

    fn show_typed(&self, slot: u32, view: &View) -> bool {
        let at_typed = self.at_typed.lock().unwrap().clone();
        if let Some(run) = at_typed {
            run();
        }
        self.put(slot, InSlot::Typed(view.clone())) && self.put(slot + 1, InSlot::Twin(view.clone()))
    }

    fn show_sampler(&self, slot: u32, view: &View) -> bool {
        self.put(slot, InSlot::Sampler(view.clone()))
    }

    fn show_image(&self, slot: u32, image: &ShownImage) -> bool {
        let there = self.at(slot);
        assert!(matches!(there, None | Some(InSlot::Buffer(..))), "slot {slot} was not made null: {there:?}");
        self.put(slot, InSlot::Image(image.id()))
    }

    fn clear(&self, slots: &[u32]) {
        let mut set = self.set.lock().unwrap();
        slots.iter().for_each(|slot| {
            set.remove(slot);
        });
    }

    fn let_buffers_go(&self, slots: &[u32]) {
        self.clear(slots);
    }

    fn nulls_freed_buffers(&self) -> bool {
        self.nulls_freed.load(SeqCst)
    }

    fn send(&self, of: Writers) -> u32 {
        self.sent_all.fetch_add((of == Writers::All).into(), SeqCst);
        let (mut waiting, mut set) = (self.waiting.lock().unwrap(), self.set.lock().unwrap());
        let me = std::thread::current().id();
        let before = waiting.len();
        waiting.retain(|&slot, (by, shown)| {
            let stays = of == Writers::Caller && *by != me;
            if !stays {
                set.insert(slot, shown.clone());
            }
            stays
        });
        (before - waiting.len()) as u32
    }

    fn shows_buffer(&self, slot: u32, at: u64, len: u64) -> Option<bool> {
        (!self.cannot_tell.load(SeqCst)).then(|| self.sees(slot) == Some(InSlot::Buffer(at, len)))
    }

    fn shows_typed(&self, slot: u32, _at: u64, len: u64, view: &View, twin: bool) -> Option<bool> {
        let shown = if twin { InSlot::Twin(view.clone()) } else { InSlot::Typed(view.clone()) };
        let bytes = matches!(shows(view), Shows::Memory(memory) if memory.size == len);
        (!self.cannot_tell.load(SeqCst)).then(|| bytes && self.sees(slot + u32::from(twin)) == Some(shown))
    }

    fn shows_image(&self, slot: u32, image: &ShownImage) -> Option<bool> {
        (!self.cannot_tell.load(SeqCst)).then(|| self.sees(slot) == Some(InSlot::Image(image.id())))
    }
}

impl Card {
    fn put(&self, slot: u32, shown: InSlot) -> bool {
        let takes = !self.refuses.load(SeqCst);
        if takes {
            assert!(!self.waiting.lock().unwrap().contains_key(&slot), "slot {slot} was written past what waits for it");
            self.set.lock().unwrap().insert(slot, shown);
        }
        takes
    }

    /// What `slot` shows once all is sent.
    pub(crate) fn at(&self, slot: u32) -> Option<InSlot> {
        let waiting = self.waiting.lock().unwrap().get(&slot).map(|(_, shown)| shown.clone());
        waiting.or_else(|| self.sees(slot))
    }

    /// What the card finds in `slot` right now.
    pub(crate) fn sees(&self, slot: u32) -> Option<InSlot> {
        self.set.lock().unwrap().get(&slot).cloned()
    }
}

pub(crate) struct Rig {
    pub(crate) start: u64,
    pub(crate) places: u32,
    pub(crate) all: &'static CardRecords,
    pub(crate) card: &'static Card,
    pub(crate) lists: ReclaimEpoch<()>,
    done: AtomicU64,
}

impl Rig {
    pub(crate) fn new() -> Self {
        Self::with(SLOTS)
    }

    pub(crate) fn with(slots: u32) -> Self {
        let memory: &'static mut [[u128; 2]] = Box::leak(vec![[0; 2]; PLACES as usize + 1].into_boxed_slice());
        Self::over((memory.as_ptr() as u64).next_multiple_of(32), PLACES, slots)
    }

    /// Over the title's own `places` records at `start`, which stay.
    pub(crate) fn over(start: u64, places: u32, slots: u32) -> Self {
        let slots: &'static Slots = Box::leak(Box::new(Slots::new(slots)));
        let card: &'static Card = Box::leak(Box::new(Card {
            slots,
            set: Mutex::default(),
            waiting: Mutex::default(),
            odd: Mutex::default(),
            after_one: Mutex::default(),
            refuses: AtomicBool::new(false),
            sent_all: AtomicU32::new(0),
            cannot_tell: AtomicBool::new(false),
            nulls_freed: AtomicBool::new(false),
            as_the_run: AtomicBool::new(false),
            due: Mutex::default(),
            away: Mutex::default(),
            at_typed: Mutex::default(),
        }));
        let numbers = Numbers::over(Vec::leak((0..1 << 14).map(|_| AtomicU32::new(0)).collect()));
        // SAFETY: by the contract, for the whole run.
        let map = unsafe { Places::new(start, places, places) };
        let all = Box::leak(Box::new(CardRecords::new(map, slots, numbers, card)));
        Self { start, places, all, card, lists: ReclaimEpoch::new(), done: AtomicU64::new(0) }
    }

    /// The process's records are this rig's: every changed key comes here. Once a process.
    pub(crate) fn installed(self) -> Self {
        super::shared::install_for_test(self.all);
        self
    }

    pub(crate) fn handle(&self, place: u32) -> u64 {
        self.start + 32 * u64::from(place)
    }

    pub(crate) fn write(&self, place: u32, view: &View) {
        self.all.view(self.handle(place), view, shows(view), key_for(view), |store| store());
    }

    pub(crate) fn free(&self, place: u32) {
        self.all.freed(self.handle(place));
    }

    pub(crate) fn give_back(&self, place: u32) {
        self.all.given_back(self.handle(place));
    }

    pub(crate) fn copy(&self, from: u32, to: u32) {
        self.all.copy(self.handle(from), self.handle(to));
    }

    /// Point 1 of a submission, and the sending of slots, with every list and batch before it done: the second one frees what was let go before the first.
    pub(crate) fn submit(&self) {
        self.submit_behind(true);
    }

    /// [`Self::submit`], where the card's copy of the view heap has `caught_up` with the last one, or not.
    pub(crate) fn submit_behind(&self, caught_up: bool) {
        let reached = Reached::of(&self.lists, [self.done.fetch_add(1, SeqCst), 0, 0]);
        self.all.point_1(caught_up, || self.lists.ticket([self.done.load(SeqCst) - 1, 0, 0]), &reached);
        self.all.send_slots();
    }

    pub(crate) fn words(&self, place: u32) -> Words {
        read_words(self.handle(place))
    }

    /// Both points, until nothing waits for a ticket any more: a frame for each wait of the title's, and one more.
    pub(crate) fn settle(&self) {
        for _ in 0..4 {
            crate::frame::begin_for_test();
            self.submit();
            self.all.point_2();
        }
    }

    /// [`Self::settle`] by the clock of the host, in which the title's lists are live.
    pub(crate) fn settle_of_the_host(&self) {
        for _ in 0..4 {
            crate::frame::begin_for_test();
            self.all.point_1(true, crate::frame::ticket, &Reached::now());
            self.all.point_2();
            self.all.send_slots();
        }
    }

    /// The tables that wait for a submission to take them into their rooms: card address and records.
    pub(crate) fn rooms_to_fill(&self) -> Vec<(u32, Vec<Words>)> {
        self.all.versions.take_unsent().iter().map(|version| (version.card(), version.records().to_vec())).collect()
    }

    /// The number at `place`.
    pub(crate) fn number(&self, place: u32) -> Number {
        match unpack(self.words(place)) {
            Ok((Content::Numbered { number, .. }, _)) => Number(number),
            other => panic!("place {place} has no image: {other:?}"),
        }
    }

    /// The slot in the record at `place`, of an image.
    pub(crate) fn recorded(&self, place: u32) -> u32 {
        match unpack(self.words(place)) {
            Ok((Content::Numbered { slot, .. }, _)) => slot,
            other => panic!("place {place} has no image: {other:?}"),
        }
    }

    /// The slot a table filled from `place`, of an image, gets now.
    pub(crate) fn filled(&self, place: u32) -> u32 {
        let _ = self.number(place);
        let mut table = [self.words(place)];
        self.all.catch_up();
        // SAFETY: a table of one entry, this thread's.
        let met = unsafe { self.all.slots_of_now(table.as_mut_ptr().cast(), std::iter::once(0)) };
        assert_eq!((met.entries, met.images, met.bare), (1, 1, 0));
        table[0][WORD_SLOT]
    }

    /// What the card shows a list that picks `place` from the view heap by its index; `None`: null.
    pub(crate) fn seen(&self, place: u32) -> Option<InSlot> {
        Some(self.recorded(place)).filter(|&slot| slot != NULL_SLOT).map(|slot| self.card.at(slot).expect("a slot in use shows something"))
    }

    /// The slot of the memory record at `place`, after a look that record, key and slot all show `view` at `card`.
    pub(crate) fn slot(&self, place: u32, view: &View, card: u64) -> u32 {
        let key = key_for(view);
        assert_eq!(view_with_key(self.handle(place), false), (key, Some(view.clone())), "today's readers");
        let (content, read) = unpack(self.words(place)).expect("a record");
        let Content::Memory { address, size, slot, .. } = content else { panic!("{view:?} gave {content:?}") };
        assert_eq!((read, address), (key, card));
        assert_ne!(slot, NULL_SLOT, "{view:?}");
        match super::write::test_typed(view) {
            true => {
                assert_eq!(self.card.at(slot), Some(InSlot::Typed(view.clone())));
                assert_eq!(self.card.at(slot + 1), Some(InSlot::Twin(view.clone())));
            }
            false => assert_eq!(self.card.at(slot), Some(InSlot::Buffer(address, size))),
        }
        slot
    }

    /// Whether the record at `place` shows memory no reader can take yet.
    pub(crate) fn homeless(&self, place: u32) -> bool {
        matches!(unpack(self.words(place)), Ok((Content::Memory { slot: NULL_SLOT, .. }, _)))
    }

    /// Ends every place and looks that no slot is left out, and no typed descriptor in a free one.
    pub(crate) fn all_given_back(&self) {
        for place in 0..self.places {
            self.free(place);
            assert_eq!(view_with_key(self.handle(place), false), (0, None));
            self.give_back(place);
        }
        self.settle();
        assert_eq!(self.all.slots.fill().away, 0, "slots still in use");
        let left = self.card.set.lock().unwrap();
        assert!(left.values().all(|shown| matches!(shown, InSlot::Buffer(..))), "{left:?}");
    }
}

