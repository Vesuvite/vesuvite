use std::sync::OnceLock;
use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering};

use vesuvite_core::{FaultCounter, FaultKind, should_warn_pow2};
use vesuvite_game::hooks::{Function, GeometryRanges, UltraLight};
use vesuvite_loader::PatchOp;

use super::frame::hook_detour;
use super::manifest::{self, Absent, HookState};

/// How often the race of the title's geometry places would have struck.
static STRUCK: FaultCounter = FaultCounter::new(FaultKind::Count, "title", "geometry_range_race")
    .what("two threads grew one geometry slot at once; the title's lock kept them apart");

type Grow = extern "win64" fn(usize, u32, usize) -> usize;
type LockCall = unsafe extern "win64" fn(usize);

/// The title's lock and lists as [`grow`] uses them, all addresses.
struct Ranges {
    acquire: LockCall,
    release: LockCall,
    lock: usize,
    slots: usize,
    nodes: usize,
    grown: Grown,
    struck: &'static FaultCounter,
}

/// The slots grown last, written under the title's lock.
struct Grown {
    slots: [AtomicU32; Self::KEPT],
    /// How many were ever grown, wrapping.
    count: AtomicU32,
}

impl Grown {
    const KEPT: usize = 64;

    const fn new() -> Self {
        Self { slots: [const { AtomicU32::new(u32::MAX) }; Self::KEPT], count: AtomicU32::new(0) }
    }

    fn count(&self) -> u32 {
        self.count.load(Ordering::Acquire)
    }

    /// Call under the title's lock.
    fn add(&self, slot: u32) {
        let count = self.count.load(Ordering::Relaxed);
        self.slots[count as usize % Self::KEPT].store(slot, Ordering::Relaxed);
        self.count.store(count.wrapping_add(1), Ordering::Release);
    }

    /// Whether `slot` was grown since [`Self::count`] was `then`; of more than [`Self::KEPT`] growths only the last ones are known.
    /// Call under the title's lock.
    fn since(&self, then: u32, slot: u32) -> bool {
        let count = self.count.load(Ordering::Relaxed);
        let new = count.wrapping_sub(then).min(Self::KEPT as u32);
        (1..=new).any(|back| {
            self.slots[count.wrapping_sub(back) as usize % Self::KEPT].load(Ordering::Relaxed) == slot
        })
    }
}

static RANGES: OnceLock<Ranges> = OnceLock::new();
/// The title's function as it was.
static GROW: AtomicUsize = AtomicUsize::new(0);

/// Whether the title's function finds a place of the slot too small, by its own two comparisons.
///
/// The second compares the count at `slot+0x16` with the sum of the entity's two counts, but a growth stores only the first there
/// (title+0xBC_0700) and the second at `slot+0x14`: an entity with a second count is too small at every call, however often it grew.
///
/// # Safety
/// `entity` and `holder` are the function's arguments; `slots` and `nodes` point at the title's pointers to its lists.
unsafe fn too_small(slots: usize, nodes: usize, entity: usize, size: u32, holder: usize) -> bool {
    // SAFETY: the caller's; another thread may be writing, so each value is read once.
    unsafe {
        let count = |at: usize| ((entity + at) as *const i8).read_volatile() as i32 as u32;
        let slots = (slots as *const usize).read_volatile();
        let nodes = (nodes as *const usize).read_volatile();
        let word = |at: usize| u32::from((at as *const u16).read_volatile());
        let node_size = |link: usize| ((nodes + word(link) as usize * 20 + 0xC) as *const u32).read_volatile() & 0xFFFF;
        let first = ((holder + 4) as *const u32).read_volatile();
        if first != u32::MAX && node_size(slots + first as usize * 48) < size {
            return true;
        }
        let second = ((entity + 0x54) as *const u32).read_volatile();
        if second == u32::MAX {
            return false;
        }
        let slot = slots + second as usize * 48;
        word(slot + 0x16) < count(0x15B).wrapping_add(count(0x15C)) || node_size(slot + 2) != count(0x15D) & 0xFF
    }
}

impl Ranges {
    /// `title`, the function as it was, under the title's own lock; counts a call that found its slot too small and that
    /// another thread grew the slot under before it had the lock: without the lock both would have freed and allocated.
    ///
    /// # Safety
    /// As [`too_small`], and `title` takes the arguments.
    unsafe fn grow(&self, title: Grow, entity: usize, size: u32, holder: usize) -> usize {
        // SAFETY: the caller's; the lock is the title's own and counts its owner, whose helpers take it again.
        unsafe {
            let slot = ((entity + 0x54) as *const u32).read_volatile();
            let before = too_small(self.slots, self.nodes, entity, size, holder);
            // After the comparison: a growth that ended before it is no race.
            let then = self.grown.count();
            (self.acquire)(self.lock);
            if before && self.grown.since(then, slot) {
                let nth = self.struck.hit();
                if should_warn_pow2(nth) {
                    tracing::warn!(nth, "title: two threads grew one geometry slot at once; its lock kept them apart");
                }
            }
            let grows = too_small(self.slots, self.nodes, entity, size, holder);
            let entry = title(entity, size, holder);
            if grows {
                self.grown.add(slot);
            }
            (self.release)(self.lock);
            entry
        }
    }
}

/// In place of the title's function that grows a geometry slot's places (`vesuvite_game::hooks::GeometryRanges`).
extern "win64" fn grow(entity: usize, size: u32, holder: usize) -> usize {
    let ranges = RANGES.get().expect("set before the detour is placed");
    // SAFETY: the function as it was, with the arguments its caller passes.
    unsafe {
        let title: Grow = std::mem::transmute(GROW.load(Ordering::Acquire));
        ranges.grow(title, entity, size, holder)
    }
}

/// `Err` with what lies at `rva` when it is not `expected`.
///
/// # Safety
/// `base` is the mapped image and `rva` an offset in it.
unsafe fn expect(base: usize, rva: usize, expected: &[u8]) -> Result<(), String> {
    // SAFETY: the caller's.
    let found = unsafe { std::slice::from_raw_parts((base + rva) as *const u8, expected.len()) };
    if found == expected { Ok(()) } else { Err(format!("title+{rva:#x} is {found:02x?}, expected {expected:02x?}")) }
}

/// Writes [`geometry_ranges`]' two changes, or neither and `Err` when a byte of the title is another.
///
/// # Safety
/// `base` is the mapped image that `r` is for, and no thread runs its code yet.
unsafe fn place_geometry_ranges(r: &GeometryRanges, base: usize) -> Result<(), String> {
    // SAFETY: the caller's.
    let same = |f: &Function| unsafe { expect(base, f.rva, f.entry) };
    same(&r.acquire).and_then(|()| same(&r.release)).and_then(|()| {
        // SAFETY: both functions' first bytes were compared; each takes the lock's address alone.
        let (acquire, release) = unsafe {
            (
                std::mem::transmute::<usize, LockCall>(base + r.acquire.rva),
                std::mem::transmute::<usize, LockCall>(base + r.release.rva),
            )
        };
        RANGES.get_or_init(|| Ranges {
            acquire,
            release,
            lock: base + r.lock,
            slots: base + r.slots,
            nodes: base + r.nodes,
            grown: Grown::new(),
            struck: &STRUCK,
        });
        let new = r.free_test_patched();
        let ops = [
            hook_detour(base, &r.grow, grow as *const () as usize, &GROW),
            PatchOp::Patch { target: base + r.free_test, old: &r.free_test_bytes, new: &new },
        ];
        // SAFETY: as above, no title code runs yet; the hook has the function's signature, `je` becomes `jbe` to the same place.
        unsafe { vesuvite_loader::patch_all(&ops) }.map_err(|e| e.to_string())
    })
}

/// Takes the title's lock around the function that grows a geometry
/// slot's places, and corrects its test for a free node, if it is a build we
/// have them for (`vesuvite_game::hooks::GeometryRanges`). Call before the title
/// runs.
pub fn geometry_ranges(blake3_hex: &str, base: usize) {
    const WITHOUT: &str = "two threads can overwrite each other's geometry places, as on the console";
    let Some(r) = vesuvite_game::hooks::hooks(blake3_hex).and_then(|h| h.geometry_ranges.as_ref()) else {
        tracing::warn!("hook: none for this build (geometry places): {WITHOUT}");
        manifest::record("geometry_ranges", HookState::Absent(Absent::NotThisBuild));
        return;
    };
    // SAFETY: the table is for this exact image (its hash), mapped at `base`, no title code runs yet.
    let placed = unsafe { place_geometry_ranges(r, base) };
    match &placed {
        Ok(()) => tracing::debug!("hook: a geometry slot grows under the title's lock (title+{:#x})", r.grow.rva),
        Err(e) => tracing::warn!("hook: geometry places not locked: {e}; {WITHOUT}"),
    }
    manifest::record_result("geometry_ranges", placed);
}

/// Writes [`ultra_light`]'s four changes, or none and `Err` when a byte of the title is another.
///
/// # Safety
/// As [`place_geometry_ranges`].
unsafe fn place_ultra_light(u: &UltraLight, base: usize) -> Result<(), String> {
    // SAFETY: the caller's.
    unsafe { expect(base, u.limit, &UltraLight::LIMIT.to_le_bytes()) }.and_then(|()| {
        let limit =
            PatchOp::Patch { target: base + u.limit_load, old: &u.limit_load_bytes, new: &UltraLight::LIMIT_CONST };
        let ramp =
            |at: usize| PatchOp::Patch { target: base + at, old: &UltraLight::RAMP, new: &UltraLight::RAMP_HIGH };
        let ops = [limit, ramp(u.ramps[0]), ramp(u.ramps[1]), ramp(u.ramps[2])];
        // SAFETY: as above; a load into r15d becomes a constant of the same length, the pairs are data only the title's setup copies.
        unsafe { vesuvite_loader::patch_all(&ops) }.map_err(|e| e.to_string())
    })
}

/// Corrects the title's two mistakes at the global illumination quality
/// "ultra", if it is a build we have them for
/// (`vesuvite_game::hooks::UltraLight`); the other qualities' values stay.
/// Call before the title runs.
pub fn ultra_light(blake3_hex: &str, base: usize) {
    const WITHOUT: &str =
        "global illumination at \"ultra\" casts too few rays and makes the lower qualities slower until a restart";
    let Some(u) = vesuvite_game::hooks::hooks(blake3_hex).and_then(|h| h.ultra_light.as_ref()) else {
        tracing::warn!("hook: none for this build (ultra light quality): {WITHOUT}");
        manifest::record("ultra_light", HookState::Absent(Absent::NotThisBuild));
        return;
    };
    // SAFETY: the table is for this exact image (its hash), mapped at `base`, no title code runs yet.
    let placed = unsafe { place_ultra_light(u, base) };
    match &placed {
        Ok(()) => tracing::debug!("hook: \"ultra\" light quality keeps the probe distance's limit and its rays"),
        Err(e) => tracing::warn!("hook: \"ultra\" light quality not corrected: {e}; {WITHOUT}"),
    }
    manifest::record_result("ultra_light", placed);
}

#[cfg(test)]
pub(super) mod tests;
