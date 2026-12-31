//! `records_probe[...]`: the samples since the start by class and heap, apart for those behind a barrier (`barrier`) and those without (`bare`), and the first ranges that were not the same, by name.

use std::collections::BTreeMap;
use std::fmt::{Debug, Write as _};
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use super::judge::{Class, first_difference};
use vesuvite_gpu_abi::view_record::{WORD_SIZE, WORD_SLOT};

use super::super::super::Root;
use super::super::late::{Words, address};
use super::{Of, Part, Who, locked};
use crate::descriptor::View;
use crate::descriptor::cardrec::watch;
use crate::fixed::HeapName;

const CLASSES: usize = Class::ALL.len();
/// The title's heaps, and the tables.
const HEAPS: usize = HeapName::ALL.len() + 1;
/// Ranges named one by one.
const NAMED: u64 = 64;
/// Of each class, so that a frequent harmless one leaves room for the others.
const NAMED_OF_ONE: u64 = 16;
const PROGRAMS_SAID: usize = 64;
/// Draws of each of the first programs whose root values are said.
const DRAWS_SAID: u32 = 4;

pub(super) struct Counts {
    /// By barrier or not, class, and heap.
    judged: [[[AtomicU64; HEAPS]; CLASSES]; 2],
    named: AtomicU64,
    named_of: [AtomicU64; CLASSES],
    ran: AtomicU64,
    not_run: AtomicU64,
    dropped: AtomicU64,
    cut: AtomicU64,
    /// Slots of which the backend could not say what they show: being written as they were asked for, or there is no final set.
    unread: AtomicU64,
    skipped: [AtomicU64; HEAPS],
    draws: Mutex<BTreeMap<String, u32>>,
    /// Views off 16 bytes met in samples: read through a storage descriptor, and typed.
    off_16: [AtomicU64; 2],
    /// By program: samples, and whether it picks buffers by an index in data.
    programs: Mutex<BTreeMap<String, (u64, bool)>>,
}

impl Default for Counts {
    fn default() -> Self {
        Self {
            judged: std::array::from_fn(|_| std::array::from_fn(|_| std::array::from_fn(|_| AtomicU64::new(0)))),
            named: AtomicU64::new(0),
            named_of: std::array::from_fn(|_| AtomicU64::new(0)),
            ran: AtomicU64::new(0),
            not_run: AtomicU64::new(0),
            dropped: AtomicU64::new(0),
            cut: AtomicU64::new(0),
            unread: AtomicU64::new(0),
            skipped: std::array::from_fn(|_| AtomicU64::new(0)),
            draws: Mutex::default(),
            off_16: Default::default(),
            programs: Mutex::default(),
        }
    }
}

fn heap(of: Of, title: u64) -> usize {
    if of == Of::Table { HEAPS - 1 } else { HeapName::of(title) as usize }
}

fn heap_name(at: usize) -> &'static str {
    HeapName::ALL.get(at).map_or("tables", |heap| heap.name())
}

impl Counts {
    pub(super) fn sample(&self, ran: bool) {
        if ran { &self.ran } else { &self.not_run }.fetch_add(1, Relaxed);
    }

    /// No room, or a list that is not live.
    pub(super) fn dropped(&self) {
        self.dropped.fetch_add(1, Relaxed);
    }

    /// A range past a sample's last cell.
    pub(super) fn cut(&self) {
        self.cut.fetch_add(1, Relaxed);
    }

    /// The backend cannot tell what the descriptor in a slot names, so nobody checked it.
    pub(super) fn unread_descriptor(&self) {
        if self.unread.fetch_add(1, Relaxed) == 0 {
            tracing::warn!("records probe: A DESCRIPTOR WAS NOT CHECKED: its slot was being written as it was asked for, or there is no final set. How many: descriptors_not_checked");
        }
    }

    /// A draw of `pipeline` is sampled. Said once a program: whether its vertices may come from buffers no record of its tables names.
    pub(super) fn program(&self, pipeline: &str, picks: bool, roots: usize, entries: usize) {
        let mut programs = locked(&self.programs);
        if let Some(seen) = programs.get_mut(pipeline) {
            seen.0 += 1;
            return;
        }
        programs.insert(pipeline.into(), (1, picks));
        let count = programs.len();
        drop(programs);
        if count <= PROGRAMS_SAID {
            tracing::info!(pipeline, picks_by_index = picks, root_views = roots, table_entries = entries, "records probe: first sample of this pipeline (picks_by_index: it also reads view heap buffers by an index in data, which the sample does not follow)");
        }
    }

    /// The root values of the first draws of a program: which constants may count into which view, and how large the title said that view is.
    pub(super) fn draw(&self, who: &Who, roots: &[Root]) {
        let mut draws = locked(&self.draws);
        let said = draws.entry(who.pipeline.to_string()).or_default();
        *said += 1;
        if *said > DRAWS_SAID {
            return;
        }
        drop(draws);
        let roots: Vec<String> = roots
            .iter()
            .enumerate()
            .filter_map(|(slot, root)| match root {
                Root::View(at, 0) => Some(format!("{slot}: view {at:#x} of no said size")),
                Root::View(at, size) => Some(format!("{slot}: view {at:#x} of {size} bytes in {}", HeapName::of(*at).name())),
                Root::Constants(words) => Some(format!("{slot}: constants {words:x?}")),
                Root::Table(at) => Some(format!("{slot}: table {at:#x}")),
                _ => None,
            })
            .collect();
        tracing::info!(pipeline = &*who.pipeline, ?roots, "records probe: the root values of a draw (the first {DRAWS_SAID} of each chosen program)");
    }

    fn may_name(&self, class: Class) -> bool {
        self.named_of[class as usize].fetch_add(1, Relaxed) < NAMED_OF_ONE && self.named.fetch_add(1, Relaxed) < NAMED
    }

    fn count(&self, who: &Who, class: Class, heap: usize) {
        self.judged[usize::from(!who.barrier)][class as usize][heap].fetch_add(1, Relaxed);
    }

    /// `card`: the bytes directly before the draw.
    pub(super) fn judged(&self, who: &Who, part: &Part, class: Class, card: &[u8], now: Option<&[u8]>) {
        let heap = heap(part.of, part.title);
        self.count(who, class, heap);
        if class == Class::Same || !self.may_name(class) {
            return;
        }
        let differs = part.bind.as_deref().and_then(|bind| first_difference(card, bind));
        let now_too = now.and_then(|now| first_difference(card, now));
        tracing::warn!(
            class = class.name(),
            pipeline = &*who.pipeline,
            barrier = who.barrier,
            of = ?part.of,
            slot = part.place.0,
            entry = part.place.1,
            title = format_args!("{:#x}", part.title),
            card = format_args!("{:#x}", part.card),
            heap = heap_name(heap),
            bytes = part.len,
            word_card_bind = ?differs.map(|(n, card, bind)| (n, format!("{card:#010x}"), format!("{bind:#010x}"))),
            word_card_now = ?now_too.map(|(n, card, now)| (n, format!("{card:#010x}"), format!("{now:#010x}"))),
            bind_bytes_from = part.from,
            submissions = crate::host::finished().saturating_sub(who.started),
            ms = who.at.elapsed().as_millis() as u64,
            view = ?part.view,
            "records probe: the card did not have the bytes the bind saw (the first {NAMED} ranges, {NAMED_OF_ONE} a class)"
        );
    }

    pub(super) fn wrong_descriptor(&self, who: &Who, place: (u8, u16), slot: u32, card: u64, view: &View) {
        self.count(who, Class::WrongDescriptor, heap(Of::View, card));
        if self.may_name(Class::WrongDescriptor) {
            tracing::error!(pipeline = &*who.pipeline, ?place, final_slot = slot, card = format_args!("{card:#x}"), ?view, "records probe: at the bind, the slot does not show the memory its record names");
        }
    }

    /// `pushed`: the slot words the shaders of the draw get for the entry; none if they find it in a table in memory.
    pub(super) fn wrong_start(&self, who: &Who, place: (u8, u16), record: &Words, pushed: &[u32], typed: bool, view: &View) {
        self.count(who, Class::WrongStart, heap(Of::View, address(record)));
        if self.may_name(Class::WrongStart) {
            tracing::error!(pipeline = &*who.pipeline, ?place, card = format_args!("{:#x}", address(record)), bytes = record[WORD_SIZE], record_slot_word = format_args!("{:#x}", record[WORD_SLOT]), pushed = format_args!("{pushed:x?}"), typed, ?view, "records probe: a slot word says another start than the view's address has (bits 20-23, against the address modulo 16)");
        }
    }

    /// A view that begins off 16 bytes, with the right start. `descriptor`: whether the slot's descriptor is the one of its address and size; `None`: not asked (typed views, constants without a slot).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn off_16(&self, who: &Who, place: (u8, u16), record: &Words, pushed: &[u32], typed: bool, descriptor: Option<bool>, view: &View) {
        if self.off_16[usize::from(typed)].fetch_add(1, Relaxed) < NAMED_OF_ONE {
            tracing::info!(pipeline = &*who.pipeline, ?place, card = format_args!("{:#x}", address(record)), bytes = record[WORD_SIZE], record_slot_word = format_args!("{:#x}", record[WORD_SLOT]), pushed = format_args!("{pushed:x?}"), typed, descriptor_right = ?descriptor, ?view, "records probe: a view off 16 bytes, its start as it should be (the first {NAMED_OF_ONE} typed and not)");
        }
    }

    pub(super) fn push_differs(&self, who: &Who, place: (u8, u16), how: &dyn Debug) {
        self.count(who, Class::PushDiffers, HEAPS - 1);
        if self.may_name(Class::PushDiffers) {
            tracing::error!(pipeline = &*who.pipeline, ?place, ?how, "records probe: a push word is not what its record says");
        }
    }

    /// A place with no buffer of ours behind it: it is not read.
    pub(super) fn skipped(&self, who: &Who, of: Of, place: (u8, u16), title: u64, card: u64, view: Option<&View>) {
        let heap = heap(of, title);
        if self.skipped[heap].fetch_add(1, Relaxed) < 8 {
            tracing::warn!(pipeline = &*who.pipeline, ?of, ?place, title = format_args!("{title:#x}"), card = format_args!("{card:#x}"), heap = heap_name(heap), ?view, "records probe: no buffer known at this card address, not read (the first 8 of a heap)");
        }
    }

    pub(super) fn line(&self, open: usize, again: usize) -> String {
        let of = |count: &AtomicU64| count.load(Relaxed);
        let mut out = format!("records_probe[samples={} not_run={} dropped={} cut={} descriptors_not_checked={} open={open} second_look_waits={again}", of(&self.ran), of(&self.not_run), of(&self.dropped), of(&self.cut), of(&self.unread));
        for (name, classes) in ["barrier", "bare"].into_iter().zip(&self.judged) {
            let _ = write!(out, "; {name}:");
            for (class, heaps) in Class::ALL.iter().zip(classes) {
                let _ = write!(out, " {}={}", class.name(), heaps.iter().map(of).sum::<u64>());
                if *class != Class::Same {
                    write_heaps(&mut out, heaps);
                }
            }
        }
        let _ = write!(out, "; skipped={}", self.skipped.iter().map(of).sum::<u64>());
        write_heaps(&mut out, &self.skipped);
        let _ = write!(out, "; slot_rewritten_live={}", watch::REWRITTEN.get());
        let _ = write!(out, "; off_16=[storage={} typed={}]", of(&self.off_16[0]), of(&self.off_16[1]));
        let programs = locked(&self.programs);
        let mut picks: Vec<(u64, &str)> = programs.iter().filter(|(_, seen)| seen.1).map(|(name, seen)| (seen.0, name.as_str())).collect();
        picks.sort_unstable_by(|a, b| b.cmp(a));
        let _ = write!(out, "; not_followed={} of {} samples, {} of {} pipelines", picks.iter().map(|p| p.0).sum::<u64>(), programs.values().map(|seen| seen.0).sum::<u64>(), picks.len(), programs.len());
        for (count, name) in picks.into_iter().take(8) {
            let _ = write!(out, " {name}={count}");
        }
        out.push(']');
        out
    }

    #[cfg(test)]
    pub(super) fn of(&self, class: Class) -> u64 {
        self.judged.iter().flat_map(|classes| &classes[class as usize]).map(|count| count.load(Relaxed)).sum()
    }

    #[cfg(test)]
    pub(super) fn skips(&self) -> u64 {
        self.skipped.iter().map(|count| count.load(Relaxed)).sum()
    }

    #[cfg(test)]
    pub(super) fn drops(&self) -> [u64; 2] {
        [&self.dropped, &self.not_run].map(|count| count.load(Relaxed))
    }
}

/// The heaps with a count, in brackets.
fn write_heaps(out: &mut String, heaps: &[AtomicU64]) {
    let named: Vec<String> = heaps.iter().enumerate().filter(|(_, n)| n.load(Relaxed) != 0).map(|(at, n)| format!("{}={}", heap_name(at), n.load(Relaxed))).collect();
    if !named.is_empty() {
        let _ = write!(out, "[{}]", named.join(" "));
    }
}
