//! Binds that read past their title buffer into its neighbour, in the ranges where title buffers share one buffer of the card's: the alias pool and the buffer areas. The console reads the neighbour's bytes too, so this counts and names, and stops nothing.

use std::hash::Hasher as _;
use std::panic::Location;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use vesuvite_core::faults::{FaultCounter, FaultKind, should_warn_pow2};

use super::alias::{self, Bytes};

/// A range whose title buffers have neighbours, and its counts.
pub(crate) struct Place {
    name: &'static str,
    /// Root views: an address with no length. A plain number: every frame binds thousands, rightly.
    open: AtomicU64,
    /// Root views whose size, as the engine has it, ends past their title buffer.
    past_end: FaultCounter,
    /// Views with a size, vertex and index buffers and copies that end past their title buffer.
    sized: FaultCounter,
    /// Root views and views with a size where no title buffer lies: it went before we asked, or never was. Asked here alone: of the graphics heap and list memory the engine has no list of title buffers that a bind could read without a lock, and the lines say so.
    nobodys: FaultCounter,
}

const fn count(name: &'static str, what: &'static str) -> FaultCounter {
    FaultCounter::new(FaultKind::Count, "gpu.fixed", name).what(what)
}

const PAST: &str = "root views whose size, as the engine has it, ends past their title buffer";
const NOBODYS: &str = "root views and views with a size of an address where no title buffer lies (any more): they read what another one left or zeros, as on the console";
const SIZED: &str = "constant views, vertex and index buffers and copies that end past their title buffer: they read or write the bytes there, as on the console";

pub(crate) static ALIAS: Place = Place {
    name: "alias pool",
    open: AtomicU64::new(0),
    past_end: count("alias_pool_past_end", PAST),
    sized: count("alias_pool_sized_past_end", SIZED),
    nobodys: count("alias_pool_no_title_buffer", NOBODYS),
};
pub(crate) static AREAS: Place = Place {
    name: "buffer areas",
    open: AtomicU64::new(0),
    past_end: count("buffer_areas_past_end", PAST),
    sized: count("buffer_areas_sized_past_end", SIZED),
    nobodys: count("buffer_areas_no_title_buffer", NOBODYS),
};

/// The title's memory at its own address on the card has zeros behind it, as far as a read through a root view can go (`vesuvite_gpu_abi::push_plan::ROOT_VIEW_TAIL`); a copy of the layer's has not.
pub(crate) static NOTHING_BEHIND: FaultCounter =
    FaultCounter::new(FaultKind::Fault, "gpu.fixed", "root_view_nothing_behind").what("root views that shaders under records read from a copy, which has no zeros behind it");

impl Place {
    /// Root views, those of them past their title buffer, other binds and copies past it, and all of them where no title buffer lies, since the start.
    pub(crate) fn counts(&self) -> [u64; 4] {
        [self.open.load(Relaxed), self.past_end.get(), self.sized.get(), self.nobodys.get()]
    }
}

/// The range `address` lies in, the title buffer that holds it and where the next one starts. No lock.
#[inline]
fn place(address: u64) -> Option<(&'static Place, (Option<Bytes>, Option<u64>))> {
    match alias::title_buffer(address) {
        Some(found) => Some((&ALIAS, found)),
        None => crate::areas::title_buffer(address).map(|found| (&AREAS, found)),
    }
}

/// `len` bytes at `address` of fixed memory are bound or copied, asked for at `who`: counted and said if they end past their title buffer, or if there is none. To the console the size is the view's alone, so what lies behind the title buffer is read; in the alias pool what lies there is the title's on the console and another buffer's here only if the title laid it so. No lock on the way of one that ends inside.
#[inline]
pub(crate) fn sized(address: u64, len: u64, who: &'static Location<'static>) {
    if let Some((place, (holding, _))) = place(address)
        && holding.is_none_or(|r| len > r.1 - address)
    {
        sized_past_end(place, address, len, holding, who);
    }
}

#[cold]
fn sized_past_end(place: &'static Place, address: u64, len: u64, holding: Option<Bytes>, who: &'static Location<'static>) {
    let Some((from, to)) = holding else {
        let hits = place.nobodys.hit();
        if should_warn_pow2(hits) {
            tracing::warn!(address = format_args!("{address:#x}"), len, %who, hits, "{}: a view with a size lies where no title buffer is any more (counted; said at each count that doubles)", place.name);
        }
        return;
    };
    let past = place.sized.hit();
    if should_warn_pow2(past) {
        let title_buffer = format!("{from:#x}+{:#x}", to - from);
        tracing::warn!(address = format_args!("{address:#x}"), len, title_buffer, %who, past, "{}: a view with a size ends past its title buffer (counted; said at each count that doubles)", place.name);
    }
}

/// The root views said, by their hashes; read with no lock. A full table says no more (counted).
pub(super) struct Said {
    keys: [AtomicU64; Said::ROOM],
    pub(super) left_out: AtomicU64,
}

impl Said {
    const ROOM: usize = 4096;
    const PROBES: usize = 64;

    pub(super) const fn new() -> Said {
        Said { keys: [const { AtomicU64::new(0) }; Said::ROOM], left_out: AtomicU64::new(0) }
    }

    /// Whether `key` is new here.
    pub(super) fn first(&self, key: u64) -> bool {
        let key = key.max(1);
        for i in 0..Said::PROBES {
            let slot = &self.keys[(key as usize).wrapping_add(i) % Said::ROOM];
            let held = slot.load(Relaxed);
            if held == key {
                return false;
            }
            if held == 0 {
                match slot.compare_exchange(0, key, Relaxed, Relaxed) {
                    Ok(_) => return true,
                    Err(now) if now == key => return false,
                    Err(_) => {}
                }
            }
        }
        self.left_out.fetch_add(1, Relaxed);
        false
    }
}

static SAID: Said = Said::new();

/// Root views [`Said`] had no room for.
pub(super) fn not_said() -> u64 {
    SAID.left_out.load(Relaxed)
}

/// A root view's key in [`Said`]: eight bytes of the shader's hash at a time.
pub(super) fn key(hash: &str, [kind, past_end]: [u8; 2], slot: u8) -> u64 {
    let mut key = crate::descriptor::stage::KeyHasher::default();
    for word in hash.as_bytes().chunks(8) {
        let mut bytes = [0; 8];
        bytes[..word.len()].copy_from_slice(word);
        key.write_u64(u64::from_le_bytes(bytes));
    }
    key.write_u64(u64::from(slot) << 16 | u64::from(kind) << 8 | u64::from(past_end));
    key.finish()
}

/// A root view of fixed memory was bound at `address`; `size` as the engine has it, 0 if it has none (`crate::rootsize`). On the console a root view is an address and nothing else: a shader that goes on past its title buffer reads what lies there, and so it does here. Counted, and each shader (by its `hash`) and root said once a range as `name` gives it, again if its size ends past the title buffer. No lock, and no name made, for one said before.
#[inline]
pub(crate) fn root_view(address: u64, size: u64, writes: bool, (hash, kind, slot): (&str, u8, u8), name: impl FnOnce() -> String) {
    let Some((place, (holding, next))) = place(address) else { return };
    place.open.fetch_add(1, Relaxed);
    let past_end = holding.is_none_or(|r| size > r.1 - address);
    match holding {
        None => _ = place.nobodys.hit(),
        Some(_) if past_end => _ = place.past_end.hit(),
        Some(_) => {}
    }
    let kind = kind | u8::from(std::ptr::eq(place, &AREAS)) << 7;
    if SAID.first(key(hash, [kind, u8::from(past_end) + u8::from(holding.is_none())], slot)) {
        say_root_view(place, address, size, writes, holding.filter(|_| !past_end), holding, next, &name());
    }
}

#[cold]
#[allow(clippy::too_many_arguments)]
fn say_root_view(place: &Place, address: u64, size: u64, writes: bool, inside: Option<Bytes>, holding: Option<Bytes>, next: Option<u64>, shader: &str) {
    let title_buffer = holding.map(|(from, to)| format!("{from:#x}+{:#x}", to - from));
    if holding.is_none() {
        tracing::warn!(shader, address = format_args!("{address:#x}"), writes, size, "{}: a root view of an address where no title buffer lies (counted; each shader once)", place.name);
        return;
    }
    let Some(inside) = inside else {
        tracing::warn!(shader, address = format_args!("{address:#x}"), writes, size, title_buffer, "{}: a root view ends past its title buffer (counted; each shader once)", place.name);
        return;
    };
    tracing::info!(
        shader,
        address = format_args!("{address:#x}"),
        writes,
        size,
        title_buffer,
        bytes_to_its_end = inside.1 - address,
        bytes_to_the_next = next.map(|at| at - address),
        "{}: a root view, an address with no length here and on the console: past its title buffer it reads the bytes behind it (each shader once)",
        place.name
    );
}
