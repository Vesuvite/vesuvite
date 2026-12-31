//! When the title's packets last named small title buffers, so that the release of one that no recording can name any more waits for no list, and no list for it.
//!
//! **Names.** What a run may look up in the table of title buffers its packet names at the call, by an address or an object: said for every kind of packet where one is encoded (`packets::names`). A lookup finds a buffer only by an address inside it, so the address alone is noted: the moment of the last recording to have begun, once the recording that names is one of these ([`now`], [`over_since`]). Views name buffers for as long as their records stand, and are kept for good (`resource::buffer_viewed`). What was named before the buffer stood there counts too: its first moment is its registration's.
//!
//! **What names nothing here.** Shaders that reach title memory by a raw address find only copies that hold a whole 64 KiB page of it (`crate::memory`) or the slab whose bytes are the title's own live ones, both whatever small buffer stands there, and what the title's own call runs at once (ray builds, the upscaler, read-back items) is over with the call.
//!
//! **Errors to one side.** The moments lie in a table of fixed size by the last bits of the address and only rise: a name elsewhere can make a buffer count as named, never the other way round.

use std::collections::BTreeMap;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering::{Relaxed, SeqCst}};

use super::asof;
use super::work::{now, over_since};

#[cfg(test)]
#[path = "named_tests.rs"]
pub(super) mod tests;

/// The longest buffer that is told apart: a release looks at each of its steps.
const MOST: u64 = 1024;
const STEP: u32 = 3;
/// By the last bits of an address, in steps of 8 bytes: the moment it was last named at.
static MOMENTS: [AtomicU64; 1 << 16] = [const { AtomicU64::new(0) }; 1 << 16];
/// By the last bits of an address, in blocks of 64 KiB: how many buffers of up to [`MOST`] bytes meet it. A name elsewhere costs this one load.
static SMALL: [AtomicU32; 4096] = [const { AtomicU32::new(0) }; 4096];
const BLOCK: u32 = 16;

/// What a packet names.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Name {
    /// Title memory at an address.
    At(u64),
    /// A resource of the title's, which stands at the call, and an offset in it.
    In(crate::object::This, u64),
}

fn blocks(start: u64, end: u64) -> impl Iterator<Item = &'static AtomicU32> {
    (start >> BLOCK..=(end - 1) >> BLOCK).map(|block| &SMALL[block as usize % SMALL.len()])
}

fn moments(start: u64, end: u64) -> impl Iterator<Item = &'static AtomicU64> {
    (start >> STEP..=(end - 1) >> STEP).map(|step| &MOMENTS[step as usize % MOMENTS.len()])
}

/// A packet of a recording that has begun names `name`; in the title's call.
#[inline]
pub(crate) fn named(name: Name) {
    match name {
        Name::At(address) => named_at(address),
        Name::In(resource, offset) => {
            if let Some((start, _)) = crate::resource::buffer_bytes(resource) {
                named_at(start as u64);
                named_at((start as u64).wrapping_add(offset));
            }
        }
    }
}

#[inline]
fn named_at(address: u64) {
    if SMALL[(address >> BLOCK) as usize % SMALL.len()].load(SeqCst) != 0 {
        let (moment, now) = (&MOMENTS[(address >> STEP) as usize % MOMENTS.len()], now());
        // Threads that name one address all day share its line: written once for each moment.
        if moment.load(SeqCst) < now {
            moment.fetch_max(now, SeqCst);
        }
    }
}

/// The table of title buffers has one at `[start, end)` from here on. Every recording that has begun may have named its addresses: a name that found no small buffer here was given before this count, by a recording that `now` knows.
pub(crate) fn stands(start: u64, end: u64) {
    if start < end && end - start <= MOST {
        blocks(start, end).for_each(|small| _ = small.fetch_add(1, SeqCst));
        let now = now();
        moments(start, end).for_each(|moment| _ = moment.fetch_max(now, SeqCst));
    }
}

/// The table has the buffer at `[start, end)`, as [`stands`] was told, no more.
pub(crate) fn stands_no_more(start: u64, end: u64) {
    if start < end && end - start <= MOST {
        blocks(start, end).for_each(|small| _ = small.fetch_sub(1, SeqCst));
    }
}

/// How the release of a plain buffer came out, while recordings were under way.
#[derive(Clone, Copy)]
enum Verdict {
    /// Every recording that may have named it is over: it waits for nothing.
    Over,
    /// One that may have named it is under way, or named an address that shares its place in the table.
    UnderWay,
    /// A view named an address in the same 256 bytes at some time.
    Viewed,
    /// Longer than [`MOST`].
    Long,
}

const VERDICTS: [&str; 4] = ["over", "under_way", "viewed", "long"];
const SIZES: [&str; 3] = ["to_8", "to_1024", "longer"];
/// By size class and [`Verdict`], since the last [`take_text`].
static COUNTS: [[AtomicU64; VERDICTS.len()]; SIZES.len()] = [const { [const { AtomicU64::new(0) }; VERDICTS.len()] }; SIZES.len()];

/// At the title's last release of the plain buffer of `len` bytes at `start`: whether it is known that no recording that is not over can name it.
pub(crate) fn nobody_can(start: u64, len: u64, viewed: impl FnOnce() -> bool) -> bool {
    let verdict = if len == 0 || len > MOST {
        Verdict::Long
    } else if viewed() {
        Verdict::Viewed
    } else if over_since(moments(start, start + len).map(|moment| moment.load(SeqCst)).max().unwrap_or(u64::MAX)) {
        Verdict::Over
    } else {
        Verdict::UnderWay
    };
    let size = if len <= 8 { 0 } else if len <= MOST { 1 } else { 2 };
    COUNTS[size][verdict as usize].fetch_add(1, Relaxed);
    let over = matches!(verdict, Verdict::Over);
    if crate::packets::check::on() {
        if !matches!(verdict, Verdict::Long) {
            crate::packets::check::views::small_released();
        }
        if over {
            let_go(start, start + len);
        }
    }
    over
}

/// Where late packets are checked: the buffers let go of here, by start and end, each with the first number whose packets came after the last at that place.
static LEFT: Mutex<BTreeMap<(u64, u64), u64>> = Mutex::new(BTreeMap::new());

fn left() -> std::sync::MutexGuard<'static, BTreeMap<(u64, u64), u64>> {
    LEFT.lock().unwrap_or_else(|e| e.into_inner())
}

/// The buffer at `[start, end)` goes, as one that nobody can name.
pub(crate) fn let_go(start: u64, end: u64) {
    let mut left = left();
    left.insert((start, end), asof::raised());
    crate::packets::check::views::let_go();
}

/// Whether a packet recorded at `number` asks at `address` for a buffer that was let go of since as one that nobody can name.
pub(crate) fn missed(address: u64, number: u64) -> bool {
    left().range((address.saturating_sub(MOST - 1), 0)..=(address, u64::MAX)).any(|(&(_, end), &since)| address < end && number < since)
}

/// For the report's line, what was counted since the last call, each count through `per`, and the steps that views have marked since the start.
pub(super) fn take_text(per: impl Fn(u64) -> f64) -> String {
    let sizes: Vec<String> = SIZES
        .iter()
        .zip(&COUNTS)
        .map(|(size, counts)| {
            let verdicts: Vec<String> = VERDICTS.iter().zip(counts).map(|(name, count)| format!("{name}={:.2}", per(count.swap(0, Relaxed)))).collect();
            format!("{size}=[{}]", verdicts.join(","))
        })
        .collect();
    format!("buffer_releases_named=[{},view_steps_total={}]", sizes.join(","), crate::resource::buffer_steps_viewed())
}
