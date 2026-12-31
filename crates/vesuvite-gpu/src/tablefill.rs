//! Descriptor tables as the title describes them: what a table bound by
//! address holds, told where the title makes it.
//!
//! The title's unit is the fill. A flush that needs a table allocates it in
//! the context's transient page, fills it whole in one call
//! (`descriptor_table_fill`, `cctx_descriptor_table_fill_impl`: the table's
//! address and its layout) and binds it in the same call, on the same
//! thread. Nothing writes the table after the fill, and a table bound again
//! with no fill is the same table: the title forgets its cached tables at
//! every list begin and kick.
//! The front end detours both fill functions; after the
//! title's own fill each leaves a note for its thread ([`filled`]), which
//! the bind call of that very address takes ([`noted`]).
//!
//! The persistent tables of the title's global blocks are bound by address
//! with no fill before the bind. Each is a table object made once at the
//! title's init with its address and its layout (the same layout type), and
//! the objects stand in one array of the title's, read here once the title
//! has made them ([`persistent`]). Their entries are written only through
//! the device's `CopyDescriptorsSimple` (`crate::descriptor::copy_simple`),
//! which tells each write here ([`writing`]): a table's count of writes is
//! what a list or a version (`crate::descriptor::cardrec`) built from it stands
//! under.
//!
//! A bind call's address is so described in one of two ways or not at all
//! ([`Described`]); the lists made from a description are `crate::draw`'s
//! (`State::table_lists`), which drops a draw that reads a table nothing
//! described: there is no derivation from title memory to fall back on.

use std::cell::Cell;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};

mod writes;
pub(crate) use writes::{Writes, writing};

#[cfg(test)]
pub(crate) mod test_tables;

/// What describes a table bound by address.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub(crate) enum Described {
    /// Nothing: not the table of the thread's last fill, not a persistent
    /// table.
    #[default]
    None,
    /// The table of a fill, with the layout the fill was given (title data,
    /// `rage_desc_table_layout`).
    Transient(u64),
    /// Persistent table `i` of the title's array.
    Persistent(u32),
}

/// An entry's class in a layout: its run of words (shader resource views,
/// unordered access views, constant buffer views), in the order the title
/// lays them out. An entry of [`entries`] is its index in the table with
/// the class at [`CLASS_SHIFT`].
pub(crate) const SRV: u32 = 0;
pub(crate) const UAV: u32 = 1;
pub(crate) const CBV: u32 = 2;
pub(crate) const CLASS_SHIFT: u32 = 16;
/// The entry's index in the table.
pub(crate) const INDEX: u32 = 0xFFFF;

thread_local! {
    /// The thread's last fill no bind has taken: the table's address, its layout (0: none), and what that says ([`Filled`]).
    static NOTE: Cell<(u64, u64, u32)> = const { Cell::new((0, 0, 0)) };
}

/// The title is about to fill the table at `table` as `layout` lays it out. Called by the front end's detour of each fill function ahead of the function, on its thread; [`filled`] follows.
pub fn filling(table: u64, layout: u64) {
    // SAFETY: the table and the layout of the title's fill, which this thread runs next.
    unsafe { crate::descriptor::cardrec::fill_check::before(table, layout) };
}

/// The title has filled the table at `table` (its CPU address, which is the
/// address its bind passes: the layer's heaps have one address for the CPU
/// and the GPU) whole, as `layout` lays it out. Called by the front end's
/// detour of each fill function after the function returned, on the thread
/// that filled; a fill with no bind after it (a table of no slots on a
/// compute flush) leaves a note the next fill replaces.
///
/// The transient fill reads the shader resource views' words by the count
/// at +11 and the unordered access views' by +13; the persistent tables'
/// writer adds +10 and +12 to those runs. A transient layout with either
/// set would be read in the wrong words by the title's own fill: counted,
/// and the first said.
pub fn filled(table: u64, layout: u64) {
    add(N::Fills, 1);
    if layout != 0 {
        // SAFETY: the layout the title's fill has just read, title data.
        let [a, b] = unsafe { [((layout + 10) as *const u8).read(), ((layout + 12) as *const u8).read()] };
        if a | b != 0 {
            add(N::OddLayouts, 1);
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| {
                tracing::warn!(
                    layout = format_args!("{layout:#x}"),
                    "descriptor tables: a transient table's layout has bytes +10 or +12 set, which its fill does not read \
                     (said once; counted)"
                )
            });
        }
    }
    // SAFETY: the table and the layout of the title's fill, which has just returned on this thread.
    unsafe {
        crate::descriptor::cardrec::fill_check::after(table, layout);
        crate::descriptor::cardrec::fill::slots_in(table, layout);
    }
    // The fill has just read these words, and a bind on another thread would have to fetch them.
    let says = says(layout);
    NOTE.set((table, layout, says));
}

/// The layout of the calling thread's last fill, if it filled the table at
/// `table`, which the thread binds now: the note is taken. A table with a
/// note is a table just filled, whatever was bound at its address before.
pub(crate) fn noted(table: u64) -> Option<Filled> {
    let (at, layout, says) = NOTE.get();
    (at == table && layout != 0).then(|| {
        NOTE.set((0, 0, 0));
        Filled { layout, says }
    })
}

/// The layout a table was filled by. Packed: a bind's note is no larger for it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C, packed(4))]
pub(crate) struct Filled {
    pub(crate) layout: u64,
    /// What its words were at the fill, in one number: the title gives a layout back with the program it is of, and the next one may lie in its place.
    pub(crate) says: u32,
}

fn says(layout: u64) -> u32 {
    Layout::at(layout, false).map_or(0, |layout| layout.number(false) as u32)
}

/// A layout's words as they lay at one look, and nothing of the title's any more.
pub(crate) struct Copied(Vec<u32>);

impl Copied {
    pub(crate) fn layout(&self) -> Layout {
        // As many words as it says it has: `Filled::layout_then`.
        Layout::at(self.0.as_ptr() as u64, false).expect("a copy has an address")
    }
}

impl Filled {
    /// The layout as the fill read it; none if the title gave it back since, and something else lies there or nothing does. Copied whole before it is held against the fill's number, so one that changes under the look is none either.
    pub(crate) fn layout_then(&self) -> Option<Copied> {
        const HEAD: usize = 6;
        let copy = |from: u64, to: &mut [u32]| crate::safecopy::copy_known(from as *const u8, to.as_mut_ptr().cast(), size_of_val(to));
        let mut words = vec![0; HEAD];
        if !copy(self.layout, &mut words) {
            return None;
        }
        let entries: u32 = Layout::at(words.as_ptr() as u64, false)?.runs.iter().sum();
        words.resize(HEAD + entries as usize, 0);
        if !copy(self.layout + 4 * HEAD as u64, &mut words[HEAD..]) {
            return None;
        }
        let copied = Copied(words);
        (copied.layout().number(false) as u32 == self.says).then_some(copied)
    }
}

#[cfg(test)]
impl Filled {
    /// As the title's fill by `layout` leaves it.
    pub(crate) fn by(layout: u64) -> Self {
        Self { layout, says: says(layout) }
    }
}

/// What describes `table`, bound with no fill of the calling thread's
/// before it: the persistent table at that address, else nothing.
pub(crate) fn unfilled(table: u64) -> Described {
    persistent().and_then(|p| p.at(table)).map_or(Described::None, Described::Persistent)
}

/// A table's layout, read as the title's code that fills such a table reads
/// it: its address, the table's size in slots and the lengths of its runs of
/// words by class ([`SRV`], [`UAV`], [`CBV`]), which lie in that order.
#[derive(Clone, Copy)]
pub(crate) struct Layout {
    at: u64,
    pub(crate) count: u32,
    runs: [u32; 3],
}

impl Layout {
    /// None for no description or no layout.
    pub(crate) fn of(described: Described) -> Option<Self> {
        let (at, persistent) = match described {
            Described::None => return None,
            Described::Transient(layout) => (layout, false),
            Described::Persistent(i) => (*persistent()?.layouts.get(i as usize)?, true),
        };
        Self::at(at, persistent)
    }

    /// The layout at `at`, a persistent table's or one a fill is given; none at 0.
    fn at(at: u64, persistent: bool) -> Option<Self> {
        if at == 0 {
            return None;
        }
        let byte = |offset: u64| -> u32 {
            // SAFETY: a layout the title's fill or table object names, title
            // data that lives as long as the program or the object using it.
            u32::from(unsafe { ((at + offset) as *const u8).read() })
        };
        // SAFETY: as above, its slot count.
        let count = u32::from(unsafe { ((at + 8) as *const u16).read_unaligned() });
        let runs = if persistent {
            [byte(10) + byte(11), byte(12) + byte(13), byte(15)]
        } else {
            [byte(11), byte(13), byte(15)]
        };
        Some(Self { at, count, runs })
    }

    /// Its words in one number. Two layouts that differ have the same one once in some 2^64 pairs.
    fn number(&self, persistent: bool) -> u64 {
        let mix = |number: u64, next: u64| (number ^ next).wrapping_mul(0x9e37_79b9_7f4a_7c15).rotate_left(29);
        let [srvs, uavs, cbvs] = self.runs.map(u64::from);
        let head = mix(u64::from(self.count) << 1 | u64::from(persistent), srvs << 40 | uavs << 20 | cbvs);
        let words = (0..self.runs.iter().sum::<u32>()).map(|i| {
            // SAFETY: as in [`Layout::of`], the layout's words.
            u64::from(unsafe { ((self.at + 24 + 4 * u64::from(i)) as *const u32).read_unaligned() })
        });
        let number = words.fold(head, mix);
        mix(number, number >> 32)
    }

    /// The indices the run of `class` names, in order. An entry at or past
    /// the table's size is left out (said once).
    pub(crate) fn run(&self, class: u32) -> impl Iterator<Item = u32> + use<> {
        let Self { at: layout, count, runs } = *self;
        let before: u32 = runs[..class as usize].iter().sum();
        (before..before + runs[class as usize]).filter_map(move |i| {
            // SAFETY: as in [`Layout::of`], the layout's words.
            let word = unsafe { ((layout + 24 + 4 * u64::from(i)) as *const u32).read_unaligned() };
            let k = word >> 16 & 0x3FF;
            if k >= count {
                static ONCE: std::sync::Once = std::sync::Once::new();
                ONCE.call_once(|| {
                    tracing::warn!(
                        layout = format_args!("{layout:#x}"),
                        k,
                        count,
                        "descriptor tables: a layout names an entry past the table's size; left out (said once)"
                    )
                });
                return None;
            }
            Some(k)
        })
    }
}

/// One number for what the layout of persistent table `index` says, the same for all tables of such a layout: made once for the run, as their layouts are. None without a layout.
pub(crate) fn persistent_number(index: u32) -> Option<u64> {
    persistent()?.numbers.get(index as usize).copied().flatten()
}

/// The size in slots of the table `described` describes, with its entries
/// put into `out` (each its index in the table, its class at
/// [`CLASS_SHIFT`]), read from its layout now. None for no description or
/// no layout. An entry at or past the table's size is left out (said once).
pub(crate) fn entries(described: Described, out: &mut Vec<u32>) -> Option<u32> {
    let layout = Layout::of(described)?;
    out.reserve(layout.runs.iter().sum::<u32>() as usize);
    for class in [SRV, UAV, CBV] {
        out.extend(layout.run(class).map(|k| k | class << CLASS_SHIFT));
    }
    Some(layout.count)
}

/// The address and length of the bytes that lay out the table `described` describes, and its size in slots. None as for [`entries`].
pub(crate) fn layout_bytes(described: Described) -> Option<(u64, usize, u32)> {
    let layout = Layout::of(described)?;
    Some((layout.at, 24 + 4 * layout.runs.iter().sum::<u32>() as usize, layout.count))
}

/// Bit n set where `is` holds for the index of the n-th constant buffer view
/// [`entries`] reads of `described`'s layout, whose other runs are not read.
/// None for no layout, or more than 64 of them.
pub(crate) fn constants_where(described: Described, is: impl Fn(u32) -> bool) -> Option<u64> {
    let mut bits = 0;
    for (n, k) in Layout::of(described)?.run(CBV).enumerate() {
        if n >= 64 {
            return None;
        }
        bits |= u64::from(is(k)) << n;
    }
    Some(bits)
}

/// The front end's place of the title's array of persistent table objects
/// ([`persistent_tables`]): the array's address, its count, the address of
/// the byte that says they are made, and in an object the offsets of the
/// layout pointer and of the table's address.
static OBJECTS: [AtomicUsize; 5] = [const { AtomicUsize::new(0) }; 5];

/// Where the title keeps its persistent tables: `count` pointers from
/// `array` to table objects, each with its layout pointer at `layout_at`
/// (the low two bits the table's root index) and its table's address at
/// `table_at`; an object is null for a block that has no layout. The title
/// makes them all in one call at its init and then sets the byte at `made`:
/// the array is read once that byte is set. Called by the front end before
/// the title runs.
pub fn persistent_tables(array: usize, count: usize, made: usize, layout_at: usize, table_at: usize) {
    for (slot, value) in OBJECTS.iter().zip([array, count, made, layout_at, table_at]) {
        slot.store(value, Relaxed);
    }
}

/// One persistent table.
struct Table {
    start: u64,
    end: u64,
    index: u32,
}

/// The persistent tables, by address, and by its index in the title's
/// array each one's layout (0: no table there) and count of writes.
struct Persistent {
    tables: Vec<Table>,
    layouts: Box<[u64]>,
    /// [`persistent_number`] of each.
    numbers: Box<[Option<u64>]>,
    writes: Box<[Writes]>,
    /// The first table's start and the last one's end.
    low: u64,
    high: u64,
}

impl Persistent {
    /// The index of the table that begins at `table`.
    fn at(&self, table: u64) -> Option<u32> {
        let i = self.tables.partition_point(|t| t.start < table);
        self.tables.get(i).filter(|t| t.start == table).map(|t| t.index)
    }

    /// The counts of the tables that have a byte of `[dst, dst + len)`.
    fn meets(&self, dst: u64, len: u64) -> impl Iterator<Item = &Writes> {
        let end = dst + len;
        let tables = if end <= self.low || dst >= self.high { &[][..] } else { &self.tables[..] };
        // Tables are disjoint: from the last that begins at or before `dst`.
        let from = tables.partition_point(|t| t.start <= dst).saturating_sub(1);
        tables[from..].iter().take_while(move |t| t.start < end).filter(move |t| t.end > dst).map(|t| &self.writes[t.index as usize])
    }
}

static PERSISTENT: OnceLock<Persistent> = OnceLock::new();

/// The persistent tables, read from the title's array once the title has
/// made its objects; none before (or without the front end's place of it).
fn persistent() -> Option<&'static Persistent> {
    if let Some(p) = PERSISTENT.get() {
        return Some(p);
    }
    let [array, count, made, layout_at, table_at] = OBJECTS.each_ref().map(|a| a.load(Relaxed));
    // SAFETY: a byte of the title's image, which the front end placed.
    if array == 0 || count == 0 || made == 0 || unsafe { (made as *const u8).read_volatile() } == 0 {
        return None;
    }
    let mut tables = Vec::with_capacity(count);
    let mut layouts = vec![0u64; count].into_boxed_slice();
    for i in 0..count {
        // SAFETY: the title's array of `count` pointers, in its image.
        let object = unsafe { ((array + 8 * i) as *const usize).read_volatile() };
        if object == 0 {
            continue;
        }
        // SAFETY: a table object the title made, which lives until its
        // shutdown.
        let (layout, start) = unsafe {
            (((object + layout_at) as *const u64).read() & !3, ((object + table_at) as *const u64).read())
        };
        if layout == 0 || start == 0 {
            continue;
        }
        // SAFETY: the object's layout, title data.
        let slots = u64::from(unsafe { ((layout + 8) as *const u16).read_unaligned() });
        layouts[i] = layout;
        tables.push(Table { start, end: start + 32 * slots, index: i as u32 });
    }
    tables.sort_by_key(|t| t.start);
    let (low, high) = (tables.first().map_or(0, |t| t.start), tables.iter().map(|t| t.end).max().unwrap_or(0));
    let writes = (0..count).map(|_| Writes::default()).collect();
    let numbers = layouts.iter().map(|&at| Layout::at(at, true).map(|layout| layout.number(true))).collect();
    let p = PERSISTENT.get_or_init(|| Persistent { tables, layouts, numbers, writes, low, high });
    tracing::debug!(
        tables = p.tables.len(),
        "descriptor tables: the persistent ones read from the title's table objects, {:#x} to {:#x}",
        p.low,
        p.high
    );
    Some(p)
}

/// From the first persistent table's start to the last one's end, once a bind has read them.
pub(crate) fn persistent_range() -> Option<(u64, u64)> {
    PERSISTENT.get().filter(|p| !p.tables.is_empty()).map(|p| (p.low, p.high))
}

/// The count of writes done into persistent table `i` so far.
pub(crate) fn writes(i: u32) -> u64 {
    PERSISTENT.get().and_then(|p| p.writes.get(i as usize)).map_or(0, Writes::done)
}

/// A persistent table as its versions are made from it.
#[derive(Clone, Copy)]
pub(crate) struct Persists {
    /// Its place in the title's array, which has `of`.
    pub(crate) index: u32,
    pub(crate) of: u32,
    pub(crate) start: u64,
    pub(crate) layout: Layout,
    pub(crate) writes: &'static Writes,
}

/// The persistent table that begins at `table`, if one does.
pub(crate) fn persists(table: u64) -> Option<Persists> {
    let p = persistent()?;
    let index = p.at(table)?;
    Some(Persists { index, of: p.writes.len() as u32, start: table, layout: Layout::of(Described::Persistent(index))?, writes: &p.writes[index as usize] })
}

/// What is counted of tables' lists, since the start.
#[derive(Clone, Copy)]
#[repr(usize)]
pub(crate) enum N {
    /// Fills noted ([`filled`]).
    Fills,
    /// Lists built, of transient and of persistent tables, and the entries
    /// in them.
    BuiltTransient,
    BuiltPersistent,
    Entries,
    /// Of those entries, the ones named by their bytes' place in the heap
    /// view (`crate::draw`'s `bytes_word`); and the views made of such
    /// bytes at a bind, for a stage whose program takes the entry's word as
    /// a slot alone, and those of them for a program that takes every entry
    /// of the table so (a replacement shader, a table reached at a place
    /// the code computes).
    Bytes,
    ByteViews,
    ByteViewsEvery,
    /// Binds that found their table's list standing with nothing owed by
    /// the entries their stage reads, and of them those with no entry of
    /// the list owed (no entry read).
    Found,
    Skipped,
    /// Binds that made entries their stage reads readable, and those
    /// entries.
    Worked,
    WorkedEntries,
    /// Standing lists whose entries were taken again (a record's staged
    /// slot may have moved), whose entries' work became owed again (the
    /// host list's bits of buffer views or of texture views emptied), and
    /// whose entries of buffer objects' copies' work did (a write lock on
    /// an object opened).
    Retaken,
    Emptied,
    Opened,
    /// Lists copied forward into the scratch chunk a bind reads.
    Copied,
    /// Transient lists built from the list of the fill before at their
    /// root slot (`crate::draw`'s `State::stand`): those lists, the entries
    /// they carried from it, and the lists that kept its place (no word
    /// changed).
    Carries,
    Carried,
    CarriesInPlace,
    /// Diagnostics builds' check: carried entries
    /// whose word was found again as a build finds it, and those found
    /// another.
    #[cfg(feature = "diagnostics")]
    CarryCompared,
    #[cfg(feature = "diagnostics")]
    CarryDifferent,
    /// Of the carried words a build finds another for, not counted
    /// different: a slot of a set of views of per-frame memory that ended
    /// (the list's word shows the same view until the list ends).
    #[cfg(feature = "diagnostics")]
    CarrySetEnded,
    /// Root arguments at a bind (`crate::draw`'s `Sent`): tables, views and
    /// blocks of constants sent to the host list, and those not sent as the
    /// list had them.
    RootTables,
    RootTablesSame,
    RootViews,
    RootViewsSame,
    RootConstants,
    RootConstantsSame,
    /// Draws and dispatches dropped for a table nothing described.
    Dropped,
    /// Fills whose layout has +10 or +12 set.
    OddLayouts,
    /// Binds that built their table's list for want of one to reuse: nothing
    /// to keep it under, none kept there, one too short for the stage, one
    /// whose entries have changed.
    MissNoKey,
    MissCold,
    MissShort,
    MissStale,
    /// Of the lists built, those with a key that an entry kept from reuse.
    Uncacheable,
}

const COUNTS: usize = N::Uncacheable as usize + 1;

static TOTAL: [AtomicU64; COUNTS] = [const { AtomicU64::new(0) }; COUNTS];

/// A thread's counts not yet in [`TOTAL`], and how many were added since
/// they last went there.
struct Local {
    counts: [Cell<u64>; COUNTS],
    adds: Cell<u32>,
}

thread_local! {
    static LOCAL: Local = const { Local { counts: [const { Cell::new(0) }; COUNTS], adds: Cell::new(0) } };
}

/// A thread's counts go to the total after this many additions.
const TOGETHER: u32 = 256;

/// Counts `by` of `n`. The recording threads count at every bind of every
/// table, so each counts for itself and adds to the total [`TOGETHER`] at a
/// time (a report is short of what its threads still hold: under that many
/// additions each); and only where a report is printed (a diagnostics
/// build, or with the card's time). What is rare and says a premise is
/// wrong is counted at once, always.
pub(crate) fn add(n: N, by: u64) {
    if matches!(n, N::Dropped | N::OddLayouts) {
        TOTAL[n as usize].fetch_add(by, Relaxed);
        return;
    }
    if !(cfg!(feature = "diagnostics") || crate::cardzones::times()) {
        return;
    }
    LOCAL.with(|l| {
        let c = &l.counts[n as usize];
        c.set(c.get() + by);
        l.adds.set(l.adds.get() + 1);
        if l.adds.get() == TOGETHER {
            l.adds.set(0);
            for (total, mine) in TOTAL.iter().zip(&l.counts) {
                match mine.replace(0) {
                    0 => {}
                    v => {
                        total.fetch_add(v, Relaxed);
                    }
                }
            }
        }
    });
}

/// The counts since the last call with `seen`, per frame.
fn since(seen: &Mutex<[u64; COUNTS]>, frames: f64) -> [f64; COUNTS] {
    let mut seen = seen.lock().unwrap_or_else(|e| e.into_inner());
    std::array::from_fn(|i| {
        let now = TOTAL[i].load(Relaxed);
        let n = now.wrapping_sub(seen[i]);
        seen[i] = now;
        n as f64 / frames
    })
}

/// The counts as a report's text.
fn text(v: &[f64; COUNTS]) -> String {
    let at = |n: N| v[n as usize];
    format!(
        "{:.0} fills noted; lists built {:.0} of transient tables, {:.0} of persistent ones ({:.0} entries, {:.0} of \
         them views named by their bytes' place in the heap view; {:.1} views made of such bytes for a stage whose program \
         takes the entry as a slot alone, {:.1} of them for a program that takes every entry of the table so); binds of a standing list: {:.0} with nothing owed by the entries their stage reads ({:.0} of them with no entry of the \
         list owed: none read), {:.0} that made {:.0} entries readable; {:.0} standing lists taken again (a staged slot \
         may have moved), {:.0} with their entries' work owed again (bits emptied), {:.0} with their buffer objects' \
         entries' work owed again (a write lock on an object opened); {:.1} lists copied forward into a bind's scratch \
         chunk; {:.1} draws or dispatches dropped for a table nothing described; {:.1} fills whose layout has +10 or +12 \
         set; {:.0} transient lists built from the list of the fill before at their root slot, {:.0} entries carried \
         from it, {:.0} of those lists in its place (no word changed); root arguments at a bind, sent and not sent as \
         the host list had them: tables {:.0} and {:.0}, views {:.0} and {:.0}, blocks of constants {:.0} and {:.0}; binds that built a list: \
         {:.0} with nothing to keep one under, {:.0} with none kept, {:.0} with one too short, {:.0} with a stale one; \
         {:.1} lists built that an entry kept from reuse{}",
        at(N::Fills),
        at(N::BuiltTransient),
        at(N::BuiltPersistent),
        at(N::Entries),
        at(N::Bytes),
        at(N::ByteViews),
        at(N::ByteViewsEvery),
        at(N::Found),
        at(N::Skipped),
        at(N::Worked),
        at(N::WorkedEntries),
        at(N::Retaken),
        at(N::Emptied),
        at(N::Opened),
        at(N::Copied),
        at(N::Dropped),
        at(N::OddLayouts),
        at(N::Carries),
        at(N::Carried),
        at(N::CarriesInPlace),
        at(N::RootTables),
        at(N::RootTablesSame),
        at(N::RootViews),
        at(N::RootViewsSame),
        at(N::RootConstants),
        at(N::RootConstantsSame),
        at(N::MissNoKey),
        at(N::MissCold),
        at(N::MissShort),
        at(N::MissStale),
        at(N::Uncacheable),
        carry_check_text(v),
    )
}

/// The check's counts, for [`text`].
fn carry_check_text(_v: &[f64; COUNTS]) -> String {
    #[cfg(feature = "diagnostics")]
    return format!(
        "; check: {:.0} carried words compared with the word a build finds, {:.3} different, {:.3} more a slot of \
         an ended set of views of per-frame memory",
        _v[N::CarryCompared as usize],
        _v[N::CarryDifferent as usize],
        _v[N::CarrySetEnded as usize],
    );
    #[cfg(not(feature = "diagnostics"))]
    String::new()
}

/// The diagnostics report's line (`crate::descriptor::host::drawstat`).
#[cfg(feature = "diagnostics")]
pub(crate) fn line(frames: f64) {
    static SEEN: Mutex<[u64; COUNTS]> = Mutex::new([0; COUNTS]);
    tracing::debug!("  descriptor tables from the title's fills per frame: {}", text(&since(&SEEN, frames)));
}

/// Behind the report of the card's time (`VSV_CARD_TIMES`): the counts
/// since the last report, `frames` being the frames of that time.
pub(crate) fn report(frames: f64) {
    static SEEN: Mutex<[u64; COUNTS]> = Mutex::new([0; COUNTS]);
    tracing::info!(
        "descriptor tables from the title's fills (VSV_CARD_TIMES), per frame over {frames:.0} frames: {}",
        text(&since(&SEEN, frames))
    );
}
