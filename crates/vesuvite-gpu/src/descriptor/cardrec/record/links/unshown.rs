//! Tables the title filled that name a texture and show null: which texture, why, and for how long. Every build counts them (`gpu.texture.table_*`).
//!
//! A filled table is never touched again, so an entry that is null at the fill stays null for the list that reads it, though the texture's bytes reach the card a moment later. The next fill has it right. What a player sees for longer is a texture that fill after fill finds null: so each texture is followed from the first such fill to the last ([`LONG`]), whatever view of it the title writes anew meanwhile.
//!
//! A fill pays one compare for each image it names, and, from the first null one of the run on, a look at one word ([`refilled`]). All else is behind that compare.

use std::cell::RefCell;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};

use vesuvite_core::faults::{FaultCounter, FaultKind, should_warn_pow2};
use vesuvite_gpu_abi::view_record::WORD_KEY;

use super::*;
use crate::descriptor::cardrec::numbers::NUMBERS;
use crate::descriptor::cardrec::places::Words;
use crate::descriptor::cardrec::shared;

/// Frames from which on black is long.
pub(in crate::descriptor::cardrec) const LONG: u64 = 8;
/// Textures followed at once.
const MOST: usize = 4096;
/// Frames without a fill that finds it null, after which nobody knows what a texture showed meanwhile: a later one is another time, or another texture where that one was.
const APART: u64 = LONG;
/// Frames after its fill for which a table is followed at least.
const TABLE_FRAMES: u64 = 64;

/// Why a number shows nothing, in the low bits of its word in [`WHY`].
const UNTOLD: u64 = 0;
const UNSENT: u64 = 1;
const NO_IMAGE: u64 = 2;
const NO_SLOT: u64 = 3;
const ENDED: u64 = 4;
const CAUSE: u64 = 7;
const CAUSES: usize = 5;

/// By number, why it shows nothing, 0 if it does or nobody can say; of [`UNSENT`] with the texture that waits. Written under C behind the number's own word, and read without.
static WHY: [AtomicU64; NUMBERS] = [const { AtomicU64::new(UNTOLD) }; NUMBERS];

const fn counter(name: &'static str) -> FaultCounter {
    FaultCounter::new(FaultKind::Count, "gpu.texture", name)
}
/// Textures, each once for as long as it is followed, by why less one.
static TEXTURES: [FaultCounter; 3] = [
    counter("table_unsent").what("textures a filled table named before their bytes were on the card: black in what the list draws with that table"),
    counter("table_no_image").what("textures a filled table named that the host has no image for, though the fill asked for it: black"),
    counter("table_no_slot").what("textures a filled table named that got no slot, as the set was full or refused them: black"),
];
static BLACK_LONG: FaultCounter = counter("table_black_long").what("of the textures of table_unsent, table_no_image and table_no_slot, those that a fill 8 frames or more behind the first one found null still");
static BOUND_LATE: FaultCounter = counter("table_bound_late").what("tables with such a texture that were bound again 8 frames or more after their fill: black still, whatever came since");
static NOT_FOLLOWED: FaultCounter = counter("table_not_followed").what("such textures nobody followed, as too many were followed already: how long they were black is not known");

/// Entries by why, and tables with an entry that should show something.
static ENTRIES: [AtomicU64; CAUSES] = [const { AtomicU64::new(0) }; CAUSES];
static TABLES: AtomicU64 = AtomicU64::new(0);
/// Frames, of a texture and of a table bound late.
static LONGEST: AtomicU64 = AtomicU64::new(0);
static LATEST: AtomicU64 = AtomicU64::new(0);
/// Tables another one took the word of ([`AT`]) while they were followed: whether they were bound late is not known.
static TABLES_LOST: AtomicU64 = AtomicU64::new(0);

/// Their zeros show in the fault table's snapshot.
pub(in crate::descriptor::cardrec) fn register() {
    TEXTURES.iter().chain([&BLACK_LONG, &BOUND_LATE, &NOT_FOLLOWED]).for_each(FaultCounter::register);
}

/// All since the start, for the line of what stayed black.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(in crate::descriptor::cardrec) struct Seen {
    pub(in crate::descriptor::cardrec) unsent: u64,
    pub(in crate::descriptor::cardrec) no_image: u64,
    pub(in crate::descriptor::cardrec) no_slot: u64,
    pub(in crate::descriptor::cardrec) long: u64,
    pub(in crate::descriptor::cardrec) longest: u64,
    pub(in crate::descriptor::cardrec) tables: u64,
    /// Entries that should show something; of textures that ended; and those nobody can say why.
    pub(in crate::descriptor::cardrec) entries: [u64; 3],
    pub(in crate::descriptor::cardrec) bound_late: u64,
    pub(in crate::descriptor::cardrec) latest: u64,
    pub(in crate::descriptor::cardrec) not_followed: u64,
    pub(in crate::descriptor::cardrec) tables_lost: u64,
}

pub(in crate::descriptor::cardrec) fn seen() -> Seen {
    let [unsent, no_image, no_slot] = TEXTURES.each_ref().map(FaultCounter::get);
    let [untold, a, b, c, ended] = ENTRIES.each_ref().map(|n| n.load(Relaxed));
    Seen {
        unsent,
        no_image,
        no_slot,
        long: BLACK_LONG.get(),
        longest: LONGEST.load(Relaxed),
        tables: TABLES.load(Relaxed),
        entries: [a + b + c, ended, untold],
        bound_late: BOUND_LATE.get(),
        latest: LATEST.load(Relaxed),
        not_followed: NOT_FOLLOWED.get(),
        tables_lost: TABLES_LOST.load(Relaxed),
    }
}

/// A texture's fills that found it null, by frame.
struct Black {
    first: u64,
    last: u64,
    long: bool,
}

#[derive(Default)]
struct Followed {
    textures: FastMap<u64, Black>,
    /// The frame of the last look through all of them.
    swept: u64,
}

static FOLLOWED: Mutex<Option<Followed>> = Mutex::new(None);

/// Tables followed, one to a word, by its address ([`word_of`]): the address by 32 bytes, the frame of the fill above it, and in the top bit whether its late bind was counted. 0 for none.
static AT: [AtomicU64; 4096] = [const { AtomicU64::new(0) }; 4096];
const ADDRESS_BITS: u32 = 43;
const FRAME_BITS: u32 = 20;
const LATE: u64 = 1 << 63;
/// Whether any table was ever followed.
static ANY_TABLE: AtomicBool = AtomicBool::new(false);

const fn low(bits: u32) -> u64 {
    (1 << bits) - 1
}

#[inline]
fn word_of(table: u64) -> &'static AtomicU64 {
    let hash = (table >> 5).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 52;
    &AT[hash as usize]
}

#[inline]
fn is_of(word: u64, table: u64) -> bool {
    word != 0 && word & low(ADDRESS_BITS) == table >> 5 & low(ADDRESS_BITS)
}

/// Frames since the fill `word` tells of.
fn age(word: u64, now: u64) -> u64 {
    now.wrapping_sub(word >> ADDRESS_BITS) & low(FRAME_BITS)
}

fn follow(table: u64, now: u64) {
    ANY_TABLE.store(true, Relaxed);
    let before = word_of(table).swap(table >> 5 & low(ADDRESS_BITS) | (now & low(FRAME_BITS)) << ADDRESS_BITS, Relaxed);
    if before != 0 && !is_of(before, table) && age(before, now) < TABLE_FRAMES {
        TABLES_LOST.fetch_add(1, Relaxed);
    }
}

/// What is to be said of a texture, once nothing is locked.
enum Say {
    New(usize),
    Long(u64),
}

fn black(followed: &mut Followed, id: u64, cause: u64, now: u64) -> Option<Say> {
    let Followed { textures, swept } = followed;
    if textures.len() >= MOST && !textures.contains_key(&id) {
        // One look through all of them in so many frames, however many come that find no room.
        if now.saturating_sub(*swept) > APART {
            *swept = now;
            textures.retain(|_, black| now.saturating_sub(black.last) <= APART);
        }
        if textures.len() >= MOST {
            NOT_FOLLOWED.hit();
            return None;
        }
    }
    let Some(black) = textures.get_mut(&id).filter(|black| now.saturating_sub(black.last) <= APART) else {
        textures.insert(id, Black { first: now, last: now, long: false });
        return Some(Say::New(cause as usize - 1));
    };
    black.last = now;
    let frames = now.saturating_sub(black.first);
    LONGEST.fetch_max(frames, Relaxed);
    (frames >= LONG && !std::mem::replace(&mut black.long, true)).then_some(Say::Long(frames))
}

/// An entry of the table that is looked at whose number shows nothing.
struct Met {
    entry: u32,
    number: u32,
    key: u64,
}

thread_local! {
    /// Of the calling thread's last table with one.
    static MET: RefCell<Vec<Met>> = const { RefCell::new(Vec::new()) };
}

/// Entry `entry` of a table, `record`, is of `number`, which shows nothing: the `before`-th such of the table, from 0 on. Counted by [`named`], or not at all.
#[cold]
pub(in crate::descriptor::cardrec) fn met(before: u32, entry: u32, number: u32, record: &Words) {
    let key = u64::from(record[WORD_KEY + 1]) << 32 | u64::from(record[WORD_KEY]);
    MET.with_borrow_mut(|met| {
        if before == 0 {
            met.clear();
        }
        met.push(Met { entry, number, key });
    });
}

/// `table` was filled, or got a version, with the entries [`met`]. The calling thread holds no lock.
#[cold]
pub(in crate::descriptor::cardrec) fn named(table: u64) {
    let now = crate::frame::current();
    let mut met = MET.take();
    let mut says = Vec::new();
    let mut shows = false;
    {
        let mut followed = FOLLOWED.lock().unwrap_or_else(|e| e.into_inner());
        let followed = followed.get_or_insert_default();
        for Met { entry, number, key } in met.drain(..) {
            let why = WHY.get(number as usize).map_or(UNTOLD, |why| why.load(Relaxed));
            let cause = why & CAUSE;
            ENTRIES[cause as usize].fetch_add(1, Relaxed);
            if !matches!(cause, UNSENT | NO_IMAGE | NO_SLOT) {
                continue;
            }
            shows = true;
            // Any view of a texture that waits is that texture.
            let id = if cause == UNSENT { why } else { key << 3 | cause };
            says.extend(black(followed, id, cause, now).map(|say| (say, entry, number, key)));
        }
    }
    if shows {
        TABLES.fetch_add(1, Relaxed);
        follow(table, now);
    } else {
        refilled(table);
    }
    // Its room is used again.
    MET.set(met);
    for (say, entry, number, key) in says {
        match say {
            Say::New(cause) => {
                let count = TEXTURES[cause].hit();
                if should_warn_pow2(count) {
                    tracing::warn!(kind = TEXTURES[cause].name(), table = format_args!("{table:#x}"), entry, texture = texture(number, key), count, "a filled table names a texture that shows nothing: black in what is drawn with that table (each texture counted once; said at each count that doubles)");
                }
            }
            Say::Long(frames) => {
                let count = BLACK_LONG.hit();
                if should_warn_pow2(count) {
                    tracing::warn!(table = format_args!("{table:#x}"), entry, texture = texture(number, key), frames, count, "tables have named a texture that shows nothing for this many frames: a surface stays black (each texture counted once; said at each count that doubles)");
                }
            }
        }
    }
}

/// `table` was filled, and each image it names shows something.
#[inline]
pub(in crate::descriptor::cardrec) fn refilled(table: u64) {
    if !ANY_TABLE.load(Relaxed) {
        return;
    }
    let word = word_of(table);
    let before = word.load(Relaxed);
    if is_of(before, table) {
        // Another table may have taken the word meanwhile: that one stays.
        let _ = word.compare_exchange(before, 0, Relaxed, Relaxed);
    }
}

/// `table` is bound by a thread that did not fill it just before, and is none of the persistent ones, which a bind sets right.
#[inline]
pub(in crate::descriptor::cardrec) fn bound_again(table: u64) {
    if ANY_TABLE.load(Relaxed) && is_of(word_of(table).load(Relaxed), table) {
        bound_later(table);
    }
}

#[cold]
fn bound_later(table: u64) {
    let word = word_of(table);
    let filled = word.load(Relaxed);
    let frames = age(filled, crate::frame::current());
    LATEST.fetch_max(frames, Relaxed);
    if frames < LONG || filled & LATE != 0 || word.compare_exchange(filled, filled | LATE, Relaxed, Relaxed).is_err() {
        return;
    }
    let count = BOUND_LATE.hit();
    if should_warn_pow2(count) {
        tracing::warn!(table = format_args!("{table:#x}"), frames, count, "a table that named a texture that showed nothing is bound this many frames after its fill: a surface stays black (each table counted once a fill; said at each count that doubles)");
    }
}

/// Which texture `number` is of, for a line: its address, its size and its format. Takes lock C for a moment, then the tables of textures.
fn texture(number: u32, key: u64) -> String {
    let named = shared::all().and_then(|all| {
        let hold = all.hold();
        let node = hold.node(Number(number)).filter(|node| node.key == key)?;
        Some((node.view.clone(), node.cell.as_ref().map(|cell| cell.id())))
    });
    let Some((view, cell)) = named.or_else(|| Some((crate::descriptor::view_of_key(key)?, None))) else {
        return format!("unknown, its view {key:#x} is gone");
    };
    match &view {
        View::Placed(_, resource, desc) => {
            let format = if desc[0] != 0 { desc[0] } else { resource[8] };
            let registry = crate::texevents::known(&view).map_or("none of the title's streamed ones".into(), |known| known.hosted.said());
            format!("at {:#x}, {}, viewed as format {format}; {registry}", crate::descriptor::host::placed_address(desc), crate::texevents::losses::brief(resource))
        }
        View::Shader(of, _) | View::Unordered(of, ..) => match cell.and_then(|cell| crate::resource::object_stands(*of as crate::object::This, cell)) {
            Some(crate::resource::Standing { address: Some(at), format, .. }) => format!("object {of:#x} at {at:#x}, format {format}"),
            Some(crate::resource::Standing { format, .. }) => format!("object {of:#x} in no title memory, format {format}"),
            None => format!("object {of:#x}, which is gone"),
        },
        _ => format!("no texture: {view:?}"),
    }
}

impl Links {
    /// `number` was given an answer. The last thing told of it, so a table filled from its record finds why it is null.
    #[inline]
    pub(super) fn note_why(&self, number: Number) {
        let why = match self.nodes[number.0 as usize].last {
            Last::Shown => UNTOLD,
            Last::Kept { texture, .. } => texture.bits() | UNSENT,
            Last::NotMade => NO_IMAGE,
            Last::NoSlot(_) => NO_SLOT,
            Last::Gone(Why::Refused) => NO_IMAGE,
            Last::Gone(Why::Ended) => ENDED,
            Last::Gone(Why::NoTexture(_) | Why::NoRays | Why::NotAnImage) => UNTOLD,
        };
        if let Some(word) = WHY.get(number.0 as usize) {
            word.store(why, Relaxed);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn without_room_a_new_texture_is_counted_and_the_others_are_looked_through_once_in_a_while() {
        let mut followed = Followed::default();
        let new = |followed: &mut Followed, id: u64, now: u64| matches!(black(followed, id, UNSENT, now), Some(Say::New(0)));
        let start = 100;
        assert!((0..MOST as u64).all(|id| new(&mut followed, id, start)));
        let before = NOT_FOLLOWED.get();
        assert!(!new(&mut followed, 9000, start) && followed.swept == start);
        // Half of them are named again, the others go once nobody named them for so long.
        (0..MOST as u64 / 2).for_each(|id| assert!(!new(&mut followed, id, start + APART)));
        assert!(!new(&mut followed, 9000, start + APART) && followed.swept == start, "no second look so soon");
        assert_eq!((followed.textures.len(), NOT_FOLLOWED.get() - before), (MOST, 2));
        assert!(new(&mut followed, 9000, start + APART + 1));
        assert_eq!((followed.textures.len(), followed.swept), (MOST / 2 + 1, start + APART + 1));
    }
}
