//! Versions of the title's persistent tables: what a list binds in place of the title's own memory, which the title writes again in every frame.
//!
//! The title rewrites a block's table at its first use in a frame, with a null view first and then a view of a fresh copy. The card would read what stands there when it runs, so another list's bytes. [`CardRecords::version`] runs in the title's bind, on its thread, and gives the bytes of that moment a room of their own on the card. They never change, and the room is nobody else's while anyone has it: the table's newest version, and each note in a list or a packet.
//!
//! **When a version serves again:** while no write into the table began since (`tablefill::Writes`) and no number moved ([`CardRecords::moves`]). Both are counted ahead of the free queue's ticket for the slot that went, so a list that finds a version current is live ahead of that ticket. Else the table is read again; the same bytes keep their room.
//!
//! **How the bytes get there:** as the view heap's changed records do (`patch`), in the side list of the next submission, behind its barrier for all that ran before and ahead of the one that lets every stage read. A version is made in a call that records a list, so it is queued before that list can be submitted, and point 2 of the submission takes all that is queued. No list before it can read the room: nobody had its address, and it was free only behind the ticket of those who had it before. A submission that never went puts its versions back for the next one.
//!
//! A list that needs other bytes in a table than the title has there makes a version for itself ([`for_a_bind`]).

use std::cell::RefCell;
use std::sync::{Arc, Mutex, MutexGuard, OnceLock};

use vesuvite_core::faults::{FaultCounter, should_warn_pow2};

use super::fill::{self, Met};
use super::places::{PLACE_BYTES, Words};
use super::record::Record;
#[cfg(test)]
use super::record::links::stops;
use super::report::{self, N};
use super::shared::{self, CardRecords};
use super::slots::Slots;
use super::spare::NULL_TABLE;
use crate::tablefill::{CBV, Persists, SRV, UAV};

mod rooms;
pub(super) use rooms::Used;
use rooms::{MOST_BYTES, Rooms};

const _: () = assert!(NULL_TABLE.len == MOST_BYTES as u64);

pub(super) static FULL: FaultCounter = report::fault("versions_full", "binds of a persistent table with no room left for its version: null entries");
pub(super) static LONG: FaultCounter = report::fault("versions_long", "binds of a persistent table of more than 1,024 entries: the table of null records");
static TORN: FaultCounter = report::fault("versions_torn", "reads of a persistent table that met a write for the second time, and were made once more");

/// Their zeros show in the fault table's snapshot.
pub(super) fn register() {
    [&FULL, &LONG, &TORN].into_iter().for_each(FaultCounter::register);
}

/// Card memory of one table. Its last owner lets it go behind a ticket.
struct Room {
    at: u32,
    slots: &'static Slots,
}

impl Drop for Room {
    fn drop(&mut self) {
        self.slots.let_room_go(self.at);
    }
}

/// The bytes of a persistent table at one bind of the title's, in RAM and on the card.
pub(crate) struct TableVersion {
    /// The writes done into the table by then: `tablefill::writes`. 0 of one made for a bind.
    pub(crate) seq: u64,
    /// `None`: it got none (said, counted) or has no entries, and the table of null records stands in.
    room: Option<Arc<Room>>,
    records: Arc<[Record]>,
}

impl TableVersion {
    /// Where the card has it, below 4 GiB.
    pub(crate) fn card(&self) -> u32 {
        self.room.as_ref().map_or_else(crate::fixed::null_table_card, |room| room.at)
    }

    /// Its bytes; none if it got no room: every entry is null.
    pub(crate) fn records(&self) -> &[Words] {
        Record::all_words(&self.records)
    }

    fn null(seq: u64) -> Self {
        Self { seq, room: None, records: Arc::new([]) }
    }
}

/// The newest version of one table, and [`CardRecords::moves`] ahead of the look at its slots.
type Newest = Mutex<Option<(u64, Arc<TableVersion>)>>;

/// The versions of all persistent tables.
pub(super) struct Versions {
    slots: &'static Slots,
    /// A leaf.
    rooms: Mutex<Rooms>,
    /// By the table's place in the title's array. Held while a version is made; whoever makes one has no place, nor lock C.
    newest: OnceLock<Box<[Newest]>>,
    /// Made and with no submission yet. A leaf.
    unsent: Mutex<Vec<Arc<TableVersion>>>,
}

fn locked<T>(of: &Mutex<T>) -> MutexGuard<'_, T> {
    of.lock().unwrap_or_else(|e| e.into_inner())
}

impl Versions {
    pub(super) fn new(slots: &'static Slots) -> Self {
        Self { slots, rooms: Mutex::new(Rooms::new()), newest: OnceLock::new(), unsent: Mutex::default() }
    }

    /// The table that had the room at card address `at` has no owner, and no list that read it is left.
    pub(super) fn free(&self, at: u32) {
        locked(&self.rooms).give(at);
    }

    pub(super) fn used(&self) -> Used {
        locked(&self.rooms).used()
    }

    /// Those made since the last call, for the submission that asks.
    pub(super) fn take_unsent(&self) -> Vec<Arc<TableVersion>> {
        std::mem::take(&mut locked(&self.unsent))
    }

    /// A version of `records` in a room of its own, which the next submission fills; `None` (said, counted) without one.
    fn make(&self, seq: u64, records: Arc<[Record]>) -> Option<Arc<TableVersion>> {
        if records.is_empty() {
            return Some(Arc::new(TableVersion::null(seq)));
        }
        let bytes = size_of_val(&*records);
        let Some(at) = locked(&self.rooms).take(bytes as u32) else {
            refused(&FULL, bytes);
            return None;
        };
        report::add(N::VersionsMade, 1);
        let version = Arc::new(TableVersion { seq, room: Some(Arc::new(Room { at, slots: self.slots })), records });
        locked(&self.unsent).push(Arc::clone(&version));
        Some(version)
    }
}

/// A version of `records` for one list alone: of a persistent table some entry of which the list may not read as the title has it, one that is short or not at its final address. No table has it as its own, and no other bind finds it. `None` (said, counted) if there is no room, or if one of them is no record.
///
/// **Call it while that list is recorded and live, ahead of its submission:** the next submission fills the room, and the slots in `records` are kept by the list alone ([`super::fill`]). Shaders read the records by address and check nothing, so each must name memory the card has. The room is the version's until the ticket behind its last owner.
pub(crate) fn for_a_bind(records: Vec<Words>) -> Option<Arc<TableVersion>> {
    let all = shared::all()?;
    if let Some(entry) = records.iter().position(|&record| !Record::of(record).tagged()) {
        fill::bare_for_a_bind(entry);
        return None;
    }
    all.versions.make(0, records.into_iter().map(Record::of).collect())
}

fn refused(counter: &'static FaultCounter, bytes: usize) {
    let count = counter.hit();
    if should_warn_pow2(count) {
        tracing::error!(fault = counter.name(), bytes, count, "view records: a persistent table gets no version, its entries are null (counted; said at each count that doubles)");
    }
}

thread_local! {
    /// Room for the records of one table.
    static READ: RefCell<Vec<Record>> = const { RefCell::new(Vec::new()) };
}

/// The records of `table` as they lie there.
fn read(table: &Persists, records: &mut Vec<Record>) {
    records.clear();
    records.extend((0..u64::from(table.layout.count)).map(|entry| Record::at(table.start + PLACE_BYTES * entry)));
}

impl CardRecords {
    /// `table` as the list that binds it now reads it. In the title's bind, on its thread, with the list live. Works off first what was noted.
    pub(super) fn version(&self, table: &Persists) -> Arc<TableVersion> {
        report::add(N::VersionBinds, 1);
        let newest = self.versions.newest.get_or_init(|| (0..table.of).map(|_| Newest::default()).collect());
        let mut newest = locked(&newest[table.index as usize]);
        self.catch_up();
        #[cfg(test)]
        stops::at(stops::Stop::CaughtUp, None);
        // Both counts before the look at what they count.
        let (mut moves, mut writes) = (self.moves(), table.writes.settled(report::bind_waited));
        if let Some((_, newest)) = newest.as_ref().filter(|(then, newest)| (newest.seq, *then) == (writes.done(), moves)) {
            return Arc::clone(newest);
        }
        if u64::from(table.layout.count) * PLACE_BYTES > MOST_BYTES.into() {
            refused(&LONG, table.layout.count as usize * PLACE_BYTES as usize);
            return Arc::new(TableVersion::null(writes.done()));
        }
        READ.with_borrow_mut(|records| {
            let mut met_writes = 0;
            loop {
                read(table, records);
                #[cfg(test)]
                stops::at(stops::Stop::TableRead, None);
                if table.writes.still(writes) {
                    break;
                }
                met_writes += 1;
                if met_writes > 1 {
                    torn(table.start);
                }
                (moves, writes) = (self.moves(), table.writes.settled(report::bind_waited));
            }
            let met = self.settle(table, records);
            let version = match newest.as_ref().filter(|(_, newest)| *newest.records == **records) {
                Some((_, same)) => {
                    report::add(N::VersionsSame, 1);
                    Arc::new(TableVersion { seq: writes.done(), room: same.room.clone(), records: Arc::clone(&same.records) })
                }
                // An entry without a record is said for each version, not at each look.
                None => {
                    met.said(table.start);
                    let Some(version) = self.versions.make(writes.done(), records.as_slice().into()) else {
                        // Tried again at the next bind.
                        return Arc::new(TableVersion::null(writes.done()));
                    };
                    version
                }
            };
            *newest = Some((moves, Arc::clone(&version)));
            version
        })
    }

    /// Has every image in `records`, read from `table`, name the slot of the moment, and makes null what is no record: shaders read them by address.
    fn settle(&self, table: &Persists, records: &mut [Record]) -> Met {
        let entries = [SRV, UAV, CBV].into_iter().flat_map(|class| table.layout.run(class));
        // SAFETY: this thread's own copies, as many as the table has entries, and a run names none past that; the title binds the table in this call.
        let met = unsafe { self.slots_of_now(records.as_mut_ptr().cast(), entries) };
        // Those that no run names are nobody's to say.
        records.iter_mut().filter(|record| !record.tagged()).for_each(|record| *record = Record::null(0));
        met
    }
}

fn torn(table: u64) {
    let count = TORN.hit();
    if should_warn_pow2(count) {
        tracing::error!(table = format_args!("{table:#x}"), count, "view records: a persistent table is written while it is bound (counted; said at each count that doubles)");
    }
}
