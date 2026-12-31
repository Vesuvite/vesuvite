//! What a list's late packets may find at the title address of a new texture, and who creates and releases such textures.
//!
//! A packet that runs late looks a texture up by address only through a view of a texture the title placed ([`super::target_at`], [`super::object_at`], [`super::cast_named`], [`super::texture_at`]; each compares the address itself, none a range), and an older texture object at an address reads what the events say of the bytes there, which a new object clears (`crate::texevents` `object_created`). So a create changes what a packet finds only where a placed view named the address ([`VIEWED`]) or a texture object stands ([`STANDING`]).
//!
//! **Order.** The title's create looks, then waits, then enters its texture; a view's write enters [`VIEWED`], then writes the record. If the write entered first, the create sees it. If the create looked first, the record came after that look, so every packet that names the record was appended while the create ran or after it returned: the title put no order between the two, or wants the new texture, and a wait at the look would not have met those packets either.
//!
//! **What a packet names by its object** it finds by that alone, whatever stands at the address: targets and clears, copies, barriers, tables' views and the readback buffers ask for the object's own image (`super::host_mirror`, `hosting::hosted`). Only [`super::alias_of`] asks for an address, and only for a texture made for views.

use std::collections::BTreeMap;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

use super::addresses::Addresses;
use super::*;
use crate::list::releases::{self, Keeps, Why};
use crate::object::FirstCalls;

#[cfg(test)]
#[path = "viewed_tests.rs"]
mod tests;

/// The addresses that placed views of textures ever named, by the 4 KiB each lies in.
type Viewed = Addresses<12, 512, { 1 << 20 }>;

/// Those that views name title buffers by, by 256 bytes, the alignment of a constant view.
static BUFFERS_VIEWED: Addresses<8, 4096, { 1 << 21 }> = Addresses::new();

/// A record of a view that asks for the title buffer at `address` is about to be written; every such view, of whatever kind.
#[inline]
pub(crate) fn buffer_viewed(address: u64) {
    if BUFFERS_VIEWED.insert(address) {
        BUFFER_STEPS_VIEWED.fetch_add(1, Ordering::Relaxed);
    }
}

/// Whether such a view ever named `address`, or one in the same 256 bytes.
pub(crate) fn buffer_step_viewed(address: u64) -> bool {
    BUFFERS_VIEWED.contains(address)
}

/// How many steps of 256 bytes [`BUFFERS_VIEWED`] holds, for the report: small buffers in them never end apart from the lists.
static BUFFER_STEPS_VIEWED: AtomicU64 = AtomicU64::new(0);

pub(crate) fn buffer_steps_viewed() -> u64 {
    BUFFER_STEPS_VIEWED.load(Ordering::Relaxed)
}

/// The addresses that placed views of textures ever named.
static VIEWED: Viewed = Addresses::new();

/// A record of the view `desc` of the placed `resource` is about to be written: entered before the record can be read.
#[inline]
pub(crate) fn view_named(resource: &[u32; 14], desc: &[u32; 16]) {
    let address = u64::from(desc[10]) | u64::from(desc[11]) << 32;
    if resource[0] == BUFFER || crate::mips::is_handle(address) {
        return;
    }
    VIEWED.insert(address);
    crate::packets::check::at::NAMED.named(address);
    if releases::waits_at(address) {
        releases::settle_and_empty(crate::list::Cause::Object, Why::Placed);
    }
}

/// Whether a placed view of a texture ever named `address`, or one within the same 4 KiB.
pub(crate) fn view_names(address: u64) -> bool {
    VIEWED.contains(address)
}

/// A resource the title let go of. What its end takes back is known by its own address, which is no other's meanwhile, or by its memory's: of its own memory nothing else is given out; what was given out of a heap or was the title's from the start may hold another resource next. A buffer is found there until it ends, so that create waits for the end ([`releases::make_room`]). A texture leaves the address in the release ([`Resource::leaves_address`]): the packets of then have it by its object, none by a view of the address, its first use is over, and what the title writes there next, and says so of (`crate::texevents`), is not for it.
impl crate::object::Titles for Resource {
    fn released(&self) -> releases::Released {
        let size = footprint(&self.desc).map_or(0, |info| info.size);
        let at = self.data() as u64;
        let what = if self.desc.dimension == BUFFER { "buffer" } else { "texture" };
        let ram = match &self.backing {
            Backing::Committed(memory) => memory.layout.size() as u64,
            _ => 0,
        };
        let at = match self.backing {
            Backing::Placed { .. } | Backing::Address(_) => at..at + size,
            Backing::Committed(_) | Backing::Handle(_) => 0..0,
        };
        let card = self.host.made.lock().unwrap_or_else(|e| e.into_inner()).as_ref().map_or(0, |(host, _)| host.bytes);
        releases::Released { what, at, keeps: Keeps { ram, card }, ..Default::default() }
    }

    fn cannot_wait(&self) -> Option<Why> {
        use std::sync::atomic::Ordering::Relaxed;
        // The title makes the next one in the same room, which it asks for before we hear of it ([`super::use_allocator`]).
        if matches!(&self.backing, Backing::Committed(memory) if memory.attributes.is_some()) {
            return if self.desc.dimension == BUFFER { Some(Why::TitleMemory) } else { stays(Stays::TitleMemory, Why::TitleMemory) };
        }
        if self.desc.dimension == BUFFER {
            use crate::shadow::Copies;
            // The memory is the title's again after the release: no copy may read it, and we must hear of its next use.
            let Backing::Address(at) = self.backing else { return None };
            let waits = match crate::shadow::copies_at(at as u64, Some(std::ptr::from_ref(self) as usize)) {
                Copies::None => true,
                Copies::StandAlone => crate::wcdemand::in_span(at as usize, self.desc.width as usize),
                Copies::ReadMemory => false,
            };
            return (!waits).then_some(Why::Unread);
        }
        if self.found_at().is_some_and(view_names) {
            return stays(Stays::Viewed, Why::Viewed);
        }
        // Its first use reads its memory, in which the title may have made something else by then.
        let told = self.host.evented.load(Relaxed) || self.host.locked.load(Relaxed);
        let others = matches!(self.backing, Backing::Placed { .. } | Backing::Address(_));
        if told && others && host_waits(std::ptr::from_ref(self).cast()) { stays(Stays::FirstUse, Why::Unread) } else { None }
    }

    fn unnamed(&self) -> bool {
        let Backing::Address(at) = self.backing else { return false };
        let (at, len) = (at as u64, self.desc.width);
        self.desc.dimension == BUFFER
            && crate::shadow::plain(at, std::ptr::from_ref(self) as usize)
            && crate::list::named::nobody_can(at, len, || BUFFERS_VIEWED.meets(at, len))
    }

    /// A view may be written while the title releases the texture. Written before that began, it was seen in [`Self::cannot_wait`]. Entered in [`VIEWED`] since, it is seen here with the tables locked, and the lists run while the texture is still found, or it comes after: then the title put no order between the two calls, and from the leaving on nobody finds the texture there, as if it had ended first.
    fn leaves(&self) -> Result<bool, Why> {
        let Some(at) = self.found_at() else { return Ok(false) };
        if !self.leaves_address(|| view_names(at)) {
            PLACES[Stays::Viewed as usize].fetch_add(1, Ordering::Relaxed);
            return Err(Why::Viewed);
        }
        self.host.left.store(true, Ordering::Release);
        stands_no_more(at);
        PLACES[PLACE_LEFT].fetch_add(1, Ordering::Relaxed);
        Ok(true)
    }
}

impl Resource {
    /// The address that a view would find this texture by, if there is one.
    fn found_at(&self) -> Option<u64> {
        (self.desc.dimension != BUFFER && !matches!(self.backing, Backing::Handle(_))).then(|| self.data() as u64)
    }
}

/// Why a texture the title releases does not leave its address there and then: the lists run first, and it ends in the release.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Stays {
    /// A placed view named the address.
    Viewed,
    /// Its first use is still to come and reads its memory.
    FirstUse,
    /// Its memory goes back to the title's allocator.
    TitleMemory,
}

const PLACE_NAMES: [&str; 4] = ["stay_viewed", "stay_first_use", "stay_title_memory", "left"];
const PLACE_LEFT: usize = 3;
/// The title's last releases of textures: by [`Stays`], and those that left.
static PLACES: [AtomicU64; PLACE_NAMES.len()] = [const { AtomicU64::new(0) }; PLACE_NAMES.len()];

fn stays(stays: Stays, why: Why) -> Option<Why> {
    PLACES[stays as usize].fetch_add(1, Ordering::Relaxed);
    Some(why)
}

/// How many texture objects have their memory at an address, ours for placed views among them; from before one can be found there until it cannot.
static STANDING: Mutex<BTreeMap<u64, u32>> = Mutex::new(BTreeMap::new());

fn standing() -> std::sync::MutexGuard<'static, BTreeMap<u64, u32>> {
    STANDING.lock().unwrap_or_else(|e| e.into_inner())
}

pub(super) fn stands(at: u64) {
    *standing().entry(at).or_default() += 1;
}

pub(super) fn stands_no_more(at: u64) {
    let mut standing = standing();
    if let Some(objects) = standing.get_mut(&at) {
        *objects -= 1;
        if *objects == 0 {
            standing.remove(&at);
        }
    }
}

/// What a packet may find at an address.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Found {
    /// A placed view of a texture named it.
    pub(super) viewed: bool,
    /// The texture objects whose memory starts there.
    pub(super) objects: u32,
}

impl Found {
    /// No packet can ask there, and no older texture reads what a new one clears.
    pub(super) fn nothing(self) -> bool {
        !self.viewed && self.objects == 0
    }
}

pub(super) fn found_at(at: u64) -> Found {
    Found { viewed: VIEWED.contains(at), objects: standing().get(&at).copied().unwrap_or(0) }
}

/// The title's method that creates a texture.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Entry {
    Committed,
    Committed3,
    Placed,
    AtAddress,
}

const ENTRIES: [&str; 4] = ["committed", "committed_3", "placed", "at_address"];

impl Entry {
    /// What a create of `desc` makes.
    pub(super) fn makes(self, desc: &ResourceDesc) -> releases::Made {
        let what = match desc.dimension {
            BUFFER => "buffer",
            _ if fills(desc) => "texture_the_title_fills",
            _ => "texture_the_host_writes",
        };
        releases::Made { by: ENTRIES[self as usize], what }
    }
}

/// The creates of textures that answer for their address, by [`Entry`].
static CREATES: [AtomicU64; ENTRIES.len()] = [const { AtomicU64::new(0) }; ENTRIES.len()];
/// Of them, those at an address a view named, at one where a texture stands, at neither, and of the last those while lists held packets.
static WHY: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
const WHYS: [&str; WHY.len()] = ["viewed", "standing", "neither", "neither_while_held"];

/// Counts a title's create of a texture that answers for `at`, and says the first by method and what was found.
pub(super) fn created(entry: Entry, desc: &ResourceDesc, at: u64, found: Found) {
    static FIRST: [[FirstCalls; 4]; ENTRIES.len()] = [const { [const { FirstCalls::new() }; 4] }; ENTRIES.len()];
    let held = crate::list::any_waiting();
    let neither = found.nothing();
    CREATES[entry as usize].fetch_add(1, Ordering::Relaxed);
    for (count, met) in WHY.iter().zip([found.viewed, found.objects > 0, neither, neither && held]) {
        count.fetch_add(u64::from(met), Ordering::Relaxed);
    }
    let first = &FIRST[entry as usize][usize::from(found.viewed) | usize::from(found.objects > 0) << 1];
    if let Some(caller) = first.caller(held) {
        tracing::info!(
            entry = ENTRIES[entry as usize],
            caller,
            address = format_args!("{at:#x}"),
            viewed = found.viewed,
            standing = found.objects,
            lists_held_packets = held,
            ?desc,
            "list packets: the title creates a texture that answers for its address (said for the first 8 of each kind)"
        );
    }
}

/// The last releases of one kind of object.
#[derive(Default)]
struct Released {
    /// All, those while lists held packets, textures at an address a view named, and textures where another stands.
    counts: [u64; 4],
    first: FirstCalls,
}

static RELEASES: Mutex<BTreeMap<&'static str, Released>> = Mutex::new(BTreeMap::new());

fn releases() -> std::sync::MutexGuard<'static, BTreeMap<&'static str, Released>> {
    RELEASES.lock().unwrap_or_else(|e| e.into_inner())
}

/// Counts the title's last release of an object of type `kind`, which stands, and says the first of each kind.
pub(crate) fn released(this: This, kind: &'static str) {
    // SAFETY: the caller holds the last reference.
    let is_resource = unsafe { &*this }.table() == RESOURCE_FUNCTIONS.0.as_ptr();
    let desc = is_resource.then(|| resource(this).desc);
    let at = is_resource.then(|| resource(this).data() as u64);
    let texture = desc.is_some_and(|d| d.dimension != BUFFER);
    let kind = match desc {
        Some(_) if texture => "texture",
        Some(_) => "buffer",
        None => kind.trim_start_matches("vesuvite_gpu::"),
    };
    let found = at.filter(|_| texture).map(found_at);
    let (viewed, others) = found.map_or((false, 0), |f| (f.viewed, f.objects.saturating_sub(1)));
    let held = crate::list::any_waiting();
    let caller = {
        let mut releases = releases();
        let kept = releases.entry(kind).or_default();
        for (count, met) in kept.counts.iter_mut().zip([true, held, viewed, others > 0]) {
            *count += u64::from(met);
        }
        kept.first.caller(held)
    };
    if let Some(caller) = caller {
        tracing::info!(
            kind,
            caller,
            address = format_args!("{:#x}", at.unwrap_or(0)),
            viewed,
            others_standing = others,
            lists_held_packets = held,
            ?desc,
            "list packets: the title's last release of an object (said for the first 8 of each kind)"
        );
    }
}

/// What was counted since the last [`take_callers`].
#[derive(Debug, Default, PartialEq, Eq)]
pub(crate) struct Callers {
    creates: [u64; ENTRIES.len()],
    why: [u64; WHY.len()],
    /// The releases of textures, by [`PLACE_NAMES`].
    places: [u64; PLACE_NAMES.len()],
    /// By kind of object, as [`Released::counts`].
    releases: Vec<(&'static str, [u64; 4])>,
}

/// The counts since the last call.
pub(crate) fn take_callers() -> Callers {
    let take = |count: &AtomicU64| count.swap(0, Ordering::Relaxed);
    let releases = releases().iter_mut().map(|(&kind, kept)| (kind, std::mem::take(&mut kept.counts))).filter(|(_, counts)| counts[0] > 0).collect();
    Callers { creates: CREATES.each_ref().map(take), why: WHY.each_ref().map(take), places: PLACES.each_ref().map(take), releases }
}

impl Callers {
    /// For the report's line, each count through `per`.
    pub(crate) fn text(&self, per: impl Fn(u64) -> f64) -> String {
        let named = |names: &[&str], counts: &[u64]| -> String {
            let all: Vec<String> = names.iter().zip(counts).map(|(name, &n)| format!("{name}={:.2}", per(n))).collect();
            all.join(",")
        };
        let releases: Vec<String> =
            self.releases.iter().map(|(kind, counts)| format!("{kind}=[{}]", named(&["all", "while_held", "viewed", "others_standing"], counts))).collect();
        format!("target_creates=[{},{}] releases=[{}] texture_addresses=[{}]", named(&ENTRIES, &self.creates), named(&WHYS, &self.why), releases.join(","), named(&PLACE_NAMES, &self.places))
    }
}
