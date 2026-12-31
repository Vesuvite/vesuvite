//! Whether the title's fill writes every entry its layout names, looked at in about one fill in 64 of a thread.
//!
//! An entry a fill leaves out holds what the page's last use left there: a record with its tag, so nothing else notices, of a view whose slot may be another's by now. Ahead of the fill [`before`] puts a mark in place of each named entry's tag word. The title stores 32 bytes an entry, so a mark behind the fill is an entry nobody wrote. [`after`] counts it, says which view stands there, and puts the word back: the table is then as it would be without the look, in every fill alike.

use std::cell::{Cell, RefCell};
use std::collections::BTreeSet;
use std::sync::Mutex;

use vesuvite_core::faults::{FaultCounter, should_warn_pow2};
use vesuvite_gpu_abi::view_record::{TAG, VIEW_WORDS, WORD_KEY, WORD_TAG};

use super::report::{self, N};
use crate::descriptor::view_of_key;
use crate::tablefill::{CBV, Described, Layout, SRV, UAV};

pub(super) static LEFT_OUT: FaultCounter =
    report::fault("fill_left_out", "table entries a layout names and the title's fill did not write, in the fills looked at: shaders find an older view there");

/// No record's tag, and no word the title keeps in an empty place.
const MARK: u32 = u32::from_le_bytes(*b"?OUT");
const _: () = assert!(MARK != TAG && MARK != 0);

/// Fills from one look to the next are 1 to this many, 64 in the mean. A fixed step could meet the same tables of every frame.
const STEP_MOST: u32 = 127;
/// Entries said one by one, before only counts that double are.
const SAID: u64 = 8;

/// The layouts looked at so far: what a count of 0 speaks for.
static LAYOUTS: Mutex<BTreeSet<u64>> = Mutex::new(BTreeSet::new());

pub(super) fn layouts() -> usize {
    LAYOUTS.lock().unwrap_or_else(|e| e.into_inner()).len()
}

/// A fill under way that is looked at, and the tag words of the entries as they were.
#[derive(Default)]
struct Look {
    table: u64,
    layout: u64,
    tags: Vec<u32>,
}

thread_local! {
    static LOOK: RefCell<Look> = const { RefCell::new(Look { table: 0, layout: 0, tags: Vec::new() }) };
    /// Fills until the next look, and the state of the random steps.
    static NEXT: Cell<(u32, u32)> = const { Cell::new((0, 0x9e37_79b9)) };
}

/// Whether the calling thread's next fill is one to look at.
fn due() -> bool {
    let (left, mut seed) = NEXT.get();
    if left > 0 {
        NEXT.set((left - 1, seed));
        return false;
    }
    seed ^= seed << 13;
    seed ^= seed >> 17;
    seed ^= seed << 5;
    NEXT.set((seed % STEP_MOST, seed));
    true
}

/// Each entry `layout` names, with its class, and where its tag word lies.
fn tags(table: u64, layout: Layout) -> impl Iterator<Item = (&'static str, u32, *mut u32)> {
    let of = move |(class, name)| layout.run(class).map(move |entry| (name, entry, (table as *mut u32).wrapping_add(VIEW_WORDS * entry as usize + WORD_TAG)));
    [(SRV, "shader view"), (UAV, "unordered view"), (CBV, "constants")].into_iter().flat_map(of)
}

/// The title is about to fill the table at `table` as `layout` lays it out.
///
/// # Safety
/// The calling thread alone has the table until it is bound, and `layout` is the one the fill gets.
pub(crate) unsafe fn before(table: u64, layout: u64) {
    if !due() {
        return;
    }
    let Some(named) = Layout::of(Described::Transient(layout)) else { return };
    LOOK.with_borrow_mut(|look| {
        (look.table, look.layout) = (table, layout);
        look.tags.clear();
        // SAFETY: by the contract; a run names no entry at or past the table's count.
        look.tags.extend(tags(table, named).map(|(.., tag)| unsafe { tag.replace(MARK) }));
    });
}

/// Behind the fill that [`before`] was told of, and ahead of whoever reads the table.
///
/// # Safety
/// As [`before`].
pub(crate) unsafe fn after(table: u64, layout: u64) {
    LOOK.with_borrow_mut(|look| {
        if look.table == 0 {
            return;
        }
        let same = (std::mem::take(&mut look.table), look.layout) == (table, layout);
        let Some(named) = Layout::of(Described::Transient(layout)).filter(|_| same) else {
            vesuvite_core::invariant_failed!("gpu.cardrec", "fill_check_apart", "a fill of {table:#x} by {layout:#x} ended that is not the one that began");
            return;
        };
        for ((class, entry, tag), &was) in tags(table, named).zip(&look.tags) {
            // SAFETY: by the contract. An entry named twice has its word back after the first look.
            if unsafe { tag.read() } == MARK {
                // SAFETY: as above.
                unsafe { tag.write(was) };
                left_out(table, layout, class, entry, was);
            }
        }
        report::add(N::FillsLooked, 1);
        report::add(N::EntriesLooked, look.tags.len() as u64);
        LAYOUTS.lock().unwrap_or_else(|e| e.into_inner()).insert(layout);
    });
}

#[cold]
fn left_out(table: u64, layout: u64, class: &'static str, entry: u32, tag: u32) {
    let count = LEFT_OUT.hit();
    if count > SAID && !should_warn_pow2(count) {
        return;
    }
    let key = (table as *const u32).wrapping_add(VIEW_WORDS * entry as usize + WORD_KEY).cast::<u64>();
    // SAFETY: the last words of the entry's record, whose tag word was just read.
    let view = (tag == TAG).then(|| view_of_key(unsafe { key.read_unaligned() }));
    tracing::error!(
        table = format_args!("{table:#x}"),
        layout = format_args!("{layout:#x}"),
        class,
        entry,
        ?view,
        count,
        "view records: the title's fill left out an entry its layout names, and an older view stands there (counted; the first {SAID} are said, then each count that doubles)"
    );
}
