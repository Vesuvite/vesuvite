//! Memory of the game that the driver holds in the PC's memory because the card is full: counted for the RAM lines, and said to the player once an event where closing programs or a new start can help.
//!
//! The driver says how much of the PC's memory it holds for us (`non_local_usage`). What we took there ourselves is taken off; the rest is the [level](Reading::level), and what of it is above the normal was moved there.

use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering::{AcqRel, Acquire, Relaxed}};
use std::time::{Duration, Instant};

use vesuvite_gpu_abi::RamTaken;

const MB: u64 = 1 << 20;

/// The most a normal level can be: 24 to 120 MB in 164 runs of December 2026 on the 4090. The normal starts here and only goes down, so that a start on a full card does not pass for normal.
const NORMAL_MOST: u64 = 128 * MB;
/// Up to here a rise is no moving: the driver's own needs rose by 96 MB at most in those runs.
const NOISE: u64 = 128 * MB;
/// An event begins from here on and is over at [`NOISE`]: the gap keeps a level at the border from flickering.
const BEGINS: u64 = 512 * MB;
/// How long a rise lasts before it is an event, or a low level before it is the normal; and how long a rise is gone before the event is over.
const LASTS: Duration = Duration::from_secs(3);
const GONE_FOR: Duration = Duration::from_secs(10);
/// The time between two looks, in milliseconds.
const EVERY_MS: u64 = 1000;
/// So many looks in a row at which the driver counts less than we took are no chance any more.
const LESS_IN_A_ROW: u32 = 5;

/// One look at the driver's figures, in bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Reading {
    /// What the driver holds in the PC's memory beyond what we took there.
    level: u64,
    /// What is not left to the game of the card: other programs, the desktop, the driver's own.
    others: u64,
    /// The whole card.
    card: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Look {
    At(Reading),
    /// Our share changed while the driver was asked: this second says nothing.
    Changed,
    /// The driver counts less than we took.
    Less,
    Missing(&'static str),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Change {
    /// Said once a run: the figure is not known.
    Unknown(&'static str),
    Begins { moved: u64, others: u64 },
    /// The player is told, once an event.
    Tells,
    Ends,
}

/// What the looks say so far.
#[derive(Debug)]
struct Watch {
    normal: u64,
    /// Since when the level has been under the normal, and the highest it was since.
    low: Option<(Instant, u64)>,
    /// The last look that says something; none where the figure is missing.
    last: Option<Reading>,
    less: u32,
    said_unknown: bool,
    /// What others held of the card at the first look.
    others_at_start: Option<u64>,
    on: bool,
    /// Since when the looks have asked for the event to begin or to end.
    due_since: Option<Instant>,
    /// What the player is told of this event: what others held then.
    told: Option<u64>,
    /// Events the player was told of.
    number: u64,
}

impl Watch {
    const fn new() -> Self {
        Self { normal: NORMAL_MOST, low: None, last: None, less: 0, said_unknown: false, others_at_start: None, on: false, due_since: None, told: None, number: 0 }
    }

    /// Bytes moved at the last look, 0 up to [`NOISE`]; none where nobody knows.
    fn moved(&self) -> Option<u64> {
        let over = self.last?.level.saturating_sub(self.normal);
        Some(if over > NOISE { over } else { 0 })
    }

    /// Takes one look in. A missing figure changes no event and starts the waiting anew.
    fn step(&mut self, look: Look, now: Instant) -> Option<Change> {
        self.less = if look == Look::Less { self.less + 1 } else { 0 };
        let missing = match look {
            Look::At(look) => return self.reads(look, now),
            Look::Changed => return None,
            Look::Less if self.less < LESS_IN_A_ROW => return None,
            Look::Less => "the driver counts less than we took there ourselves",
            Look::Missing(why) => why,
        };
        (self.last, self.due_since, self.low) = (None, None, None);
        (!std::mem::replace(&mut self.said_unknown, true)).then_some(Change::Unknown(missing))
    }

    fn reads(&mut self, look: Reading, now: Instant) -> Option<Change> {
        self.last = Some(look);
        let at_start = *self.others_at_start.get_or_insert(look.others);
        if look.level >= self.normal {
            self.low = None;
        } else {
            let (since, most) = self.low.map_or((now, look.level), |(since, most)| (since, most.max(look.level)));
            self.low = Some((since, most));
            if now.saturating_duration_since(since) >= LASTS {
                (self.normal, self.low) = (most, None);
            }
        }
        let moved = self.moved()?;
        let (due, lasts) = if self.on { (moved == 0, GONE_FOR) } else { (moved >= BEGINS, LASTS) };
        if !due {
            self.due_since = None;
        } else if now.saturating_duration_since(*self.due_since.get_or_insert(now)) >= lasts {
            self.due_since = None;
            self.on = !self.on;
            self.told = None;
            return Some(if self.on { Change::Begins { moved, others: look.others } } else { Change::Ends });
        }
        // Asked anew at each look: others may take the card, or more of it, while the event lasts.
        if self.on && moved != 0 && self.told.is_none() && others_hold_much(&look, at_start) {
            self.told = Some(look.others);
            self.number += 1;
            return Some(Change::Tells);
        }
        None
    }

    fn line(&self) -> String {
        let mb = |b: Option<u64>| b.map_or_else(|| "n/a".to_owned(), |b| (b / MB).to_string());
        format!(" card_moved_mb={} driver_ram_mb={} driver_ram_normal_mb={}", mb(self.moved()), mb(self.last.map(|l| l.level)), mb(self.last.map(|_| self.normal)))
    }

    fn says(&self) -> Option<(u64, [String; 2])> {
        let gb = (self.told? + (1 << 29)) >> 30;
        Some((self.number, [vesuvite_core::i18n::format("overlay.card_taken", &[&gb]), vesuvite_core::i18n::text("overlay.card_taken_way").to_owned()]))
    }
}

/// Whether others hold so much that closing them, or a start that goes by what is left, helps: two fifths of the card, or a GB more than when the game started. Below that it is the desktop's and the driver's usual share.
fn others_hold_much(look: &Reading, at_start: u64) -> bool {
    look.card != 0 && (look.others >= look.card / 5 * 2 || look.others >= at_start + (1 << 30))
}

static WATCH: Mutex<Watch> = Mutex::new(Watch::new());
/// Counts what changed for the notice at the top of the screen.
static CHANGES: AtomicU64 = AtomicU64::new(0);

fn watch() -> std::sync::MutexGuard<'static, Watch> {
    WATCH.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// What one asking of the driver says: `groups` are its budget, use, size and reservation of the card's memory and of the PC's, `before` and `after` our own share on both sides of the asking.
fn read(before: Option<RamTaken>, groups: Option<[[u64; 4]; 2]>, after: Option<RamTaken>) -> Look {
    let Some([card, ram]) = groups else { return Look::Missing("the driver tells no memory figures") };
    let (Some(before), Some(after)) = (before, after) else { return Look::Missing("what we took of the driver is not counted") };
    if before != after || after.begun != after.ended {
        return Look::Changed;
    }
    let Some(level) = ram[1].checked_sub(after.bytes) else { return Look::Less };
    Look::At(Reading { level, others: card[2].saturating_sub(card[0]), card: card[2] })
}

/// Takes in what `crate::cardmem` asked the driver for, once a second.
pub(super) fn look(before: Option<RamTaken>, groups: Option<[[u64; 4]; 2]>, after: Option<RamTaken>) {
    static DUE: AtomicU64 = AtomicU64::new(0);
    let (now, due) = (crate::host::now_ms(), DUE.load(Relaxed));
    if now >= due && DUE.compare_exchange(due, now + EVERY_MS, Relaxed, Relaxed).is_ok() {
        take(read(before, groups, after), Instant::now());
    }
}

fn take(look: Look, now: Instant) {
    let mut watch = watch();
    let Some(change) = watch.step(look, now) else { return };
    let says = watch.says();
    drop(watch);
    match change {
        Change::Unknown(why) => tracing::warn!(why, "card memory: whether the driver moves the game's memory into RAM is NOT KNOWN; the RAM lines leave it out (said once)"),
        Change::Begins { moved, others } => {
            let (moved_mb, others_mb) = (moved / MB, others / MB);
            tracing::warn!(moved_mb, others_mb, "card memory: the driver holds memory of the game in RAM, which is slow: moved_mb above its normal; others_mb of the card is not left to the game, by the system's figures; the driver does not say what it moved");
        }
        Change::Tells => {
            if let Some((_, [what, way])) = says {
                tracing::warn!("card memory: the player is told: {what}. {way}");
                eprintln!("vesuvite: {what}. {way}");
            }
        }
        Change::Ends => tracing::info!("card memory: the driver holds no more in RAM than normal again"),
    }
    if matches!(change, Change::Tells | Change::Ends) {
        CHANGES.fetch_add(1, AcqRel);
        crate::pipeline::notice_changed();
    }
}

/// Changes with every event the player is told of and with every end.
pub(crate) fn changes() -> u64 {
    CHANGES.load(Acquire)
}

/// What the player is told while an event is on, with the event's number.
pub(crate) fn notice() -> Option<(u64, [String; 2])> {
    watch().says()
}

/// The figures for the RAM line, `n/a` where the driver's is missing.
pub(crate) fn line() -> String {
    watch().line()
}

/// A made event: `seconds` looks at `moved` bytes above the normal while others hold `others` of a card of 24 GB.
#[cfg(test)]
pub(crate) fn made_up(from: Instant, seconds: std::ops::Range<u64>, moved: u64, others: u64) {
    for s in seconds {
        take(Look::At(Reading { level: 24 * MB + moved, others, card: 24 << 30 }), from + Duration::from_secs(s));
    }
}

#[cfg(test)]
#[path = "moved_tests.rs"]
mod tests;
