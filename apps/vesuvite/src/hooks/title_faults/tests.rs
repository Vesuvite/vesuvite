use std::cell::Cell;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use super::*;

static HELD: AtomicBool = AtomicBool::new(false);
static WAITING: AtomicBool = AtomicBool::new(false);
static GROWN: AtomicU32 = AtomicU32::new(0);
static LISTS: AtomicUsize = AtomicUsize::new(0);
static TEST_STRUCK: FaultCounter =
    FaultCounter::new(FaultKind::Count, "title", "geometry_range_race_test").what("a test's count");

thread_local! {
    static DEPTH: Cell<u32> = const { Cell::new(0) };
}

fn wait_for(what: &str, done: impl Fn() -> bool) {
    let until = Instant::now() + Duration::from_secs(20);
    while !done() {
        assert!(Instant::now() < until, "{what}: not within 20 s");
        std::thread::yield_now();
    }
}

/// A lock that counts its owner's calls, as the title's does.
unsafe extern "win64" fn acquire(_: usize) {
    if DEPTH.get() == 0 {
        while HELD.compare_exchange(false, true, Ordering::Acquire, Ordering::Relaxed).is_err() {
            WAITING.store(true, Ordering::Release);
            std::thread::yield_now();
        }
    }
    DEPTH.set(DEPTH.get() + 1);
}

unsafe extern "win64" fn release(_: usize) {
    DEPTH.set(DEPTH.get() - 1);
    if DEPTH.get() == 0 {
        HELD.store(false, Ordering::Release);
    }
}

/// The lists as the title has them: one slot, number 0, whose nodes are 3 and 7.
struct Lists {
    slot: [u16; 24],
    nodes: [[u32; 5]; 8],
    slots_ptr: usize,
    nodes_ptr: usize,
    entity: [u32; 0x60],
}

impl Lists {
    fn new() -> Box<Self> {
        let mut l = Box::new(Self {
            slot: [0; 24],
            nodes: [[0; 5]; 8],
            slots_ptr: 0,
            nodes_ptr: 0,
            entity: [0; 0x60],
        });
        (l.slot[0], l.slot[1]) = (3, 7);
        l.slots_ptr = &raw const l.slot as usize;
        l.nodes_ptr = &raw const l.nodes as usize;
        l
    }

    /// The counts at +0x15B, +0x15C and +0x15D of the entity.
    fn counts(&mut self, places: u8, more: u8, second: u8) {
        self.entity[0x158 / 4] = u32::from(places) << 24;
        self.entity[0x15C / 4] = u32::from(more) | u32::from(second) << 8;
    }

    /// What the title stores when it grows the slot for the entity's counts: the first count alone at +0x16, the second at +0x14.
    fn store(&mut self, size: u32) {
        let count = |at: usize| (self.entity[at / 4] >> (at % 4 * 8)) as u8;
        let (places, more, second) = (count(0x15B), count(0x15C), count(0x15D));
        self.nodes[3][3] = size;
        self.nodes[7][3] = u32::from(second);
        (self.slot[0xC / 2], self.slot[0xE / 2]) = (size as u16, u16::from(second));
        (self.slot[0x16 / 2], self.slot[0x14 / 2]) = (u16::from(places), u16::from(more));
    }

    fn too_small(&self, size: u32) -> bool {
        let entity = self.entity.as_ptr() as usize;
        // SAFETY: the lists above, laid out as the title's.
        unsafe { too_small(&raw const self.slots_ptr as usize, &raw const self.nodes_ptr as usize, entity, size, entity + 0x50) }
    }
}

/// Grows as the title does, its helpers under the lock; the first caller waits inside until another waits for the lock.
extern "win64" fn title_grow(_: usize, size: u32, _: usize) -> usize {
    let lists = LISTS.load(Ordering::Acquire) as *mut Lists;
    wait_for("the second thread at the lock", || WAITING.load(Ordering::Acquire));
    // SAFETY: the test's lists, alive to its end; under the lock.
    unsafe {
        acquire(0);
        if (*lists).too_small(size) {
            (*lists).store(size);
            GROWN.fetch_add(1, Ordering::Relaxed);
        }
        release(0);
    }
    0x1234
}

/// Two threads at one slot: the race is counted once, whether the growth leaves the slot large enough (no second count) or, as the
/// title compares, too small again. A call alone is none.
#[test]
fn two_threads_at_one_slot_are_counted_as_the_race() {
    for (more, grown) in [(0, 1), (3, 2)] {
        let mut lists = Lists::new();
        lists.counts(2, more, 200);
        let entity = lists.entity.as_ptr() as usize;
        let (slots, nodes) = (&raw const lists.slots_ptr as usize, &raw const lists.nodes_ptr as usize);
        LISTS.store(&raw mut *lists as usize, Ordering::Release);
        WAITING.store(false, Ordering::Release);
        GROWN.store(0, Ordering::Relaxed);
        let struck = TEST_STRUCK.get();
        let ranges = Ranges { acquire, release, lock: 0, slots, nodes, grown: Grown::new(), struck: &TEST_STRUCK };
        // SAFETY: the test's lists and functions, with the title's layout and signatures.
        let call = || assert_eq!(unsafe { ranges.grow(title_grow, entity, 100, entity + 0x50) }, 0x1234);
        std::thread::scope(|s| {
            for _ in 0..2 {
                s.spawn(call);
            }
        });
        assert_eq!(GROWN.load(Ordering::Relaxed), grown, "second count {more}");
        assert_eq!(TEST_STRUCK.get(), struck + 1, "second count {more}: the one that waited");
        assert!(!HELD.load(Ordering::Relaxed), "the lock is given back");
        call();
        call();
        assert_eq!(TEST_STRUCK.get(), struck + 1, "second count {more}: a call alone is no race");
    }
}

#[test]
fn only_growths_of_the_same_slot_since_the_comparison_count() {
    let grown = Grown::new();
    grown.add(5);
    let then = grown.count();
    assert!(!grown.since(then, 5), "it ended before the comparison");
    grown.add(6);
    assert!(!grown.since(then, 5), "another slot");
    grown.add(5);
    assert!(grown.since(then, 5) && grown.since(then, 6));
    (0..Grown::KEPT as u32).for_each(|other| grown.add(100 + other));
    assert!(!grown.since(then, 5), "no longer known");
    assert!(grown.since(then, 100));
    // The count wraps in the middle of the kept ones.
    grown.count.store(u32::MAX, Ordering::Relaxed);
    let then = grown.count();
    (7..10).for_each(|slot| grown.add(slot));
    assert!((7..10).all(|slot| grown.since(then, slot)) && !grown.since(then, 100));
}

#[test]
fn too_small_is_the_titles_two_comparisons() {
    let mut l = Lists::new();
    l.counts(2, 0, 200);
    assert!(l.too_small(50), "nothing yet");
    l.store(50);
    assert!(!l.too_small(50), "as grown for one count");
    assert!(l.too_small(51), "the first node");
    l.counts(3, 0, 200);
    assert!(l.too_small(50), "the counted places");
    l.counts(2, 0, 199);
    assert!(l.too_small(50), "the second node is made anew when its size differs at all");
    l.counts(2, 3, 200);
    l.store(50);
    assert!(l.too_small(50), "with a second count the title grows again what it has just grown");
    l.entity[0x54 / 4] = u32::MAX;
    assert!(!l.too_small(51), "no slot, nothing to grow");
}

#[test]
fn changed_bytes_are_refused_with_what_was_found() {
    let code = [0x56u8, 0x57, 0x55];
    let base = code.as_ptr() as usize;
    // SAFETY: the array above.
    unsafe {
        assert_eq!(expect(base, 1, &[0x57, 0x55]), Ok(()));
        let why = expect(base, 1, &[0x57, 0x53]).unwrap_err();
        assert!(why.contains("title+0x1") && why.contains("[57, 55]") && why.contains("[57, 53]"), "{why}");
    }
}

/// A mapping as large as the title's image that holds memory only where a test writes.
#[cfg(target_os = "linux")]
pub(in crate::hooks) struct Image(usize);

#[cfg(target_os = "linux")]
impl Image {
    const LEN: usize = 0xB07_0000;

    fn new(sites: &[(usize, &[u8])]) -> Self {
        let flags = libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_NORESERVE;
        // SAFETY: a new mapping, written within its length.
        unsafe {
            let page = libc::mmap(std::ptr::null_mut(), Self::LEN, libc::PROT_READ | libc::PROT_WRITE, flags, -1, 0);
            assert_ne!(page, libc::MAP_FAILED);
            let image = Self(page as usize);
            for &(rva, bytes) in sites {
                assert!(rva + bytes.len() <= Self::LEN);
                std::ptr::copy_nonoverlapping(bytes.as_ptr(), (image.0 + rva) as *mut u8, bytes.len());
            }
            image
        }
    }

    pub(in crate::hooks) fn read(&self, rva: usize, len: usize) -> Vec<u8> {
        // SAFETY: the mapping above.
        unsafe { std::slice::from_raw_parts((self.0 + rva) as *const u8, len) }.to_vec()
    }

    fn flip(&self, rva: usize) {
        // SAFETY: as above; the placer left the pages as they were, writable.
        unsafe { *((self.0 + rva) as *mut u8) ^= 1 };
    }
}

#[cfg(target_os = "linux")]
impl Drop for Image {
    fn drop(&mut self) {
        // SAFETY: the mapping above, no longer used.
        unsafe { libc::munmap(self.0 as *mut _, Self::LEN) };
    }
}

/// `place` with each site's first and then its last byte wrong writes nothing; with all as in the table it writes. The image after it.
#[cfg(target_os = "linux")]
pub(in crate::hooks) fn placed_only_on_the_titles_bytes(sites: &[(usize, &[u8])], place: impl Fn(usize) -> Result<(), String>) -> Image {
    let image = Image::new(sites);
    let all = || sites.iter().map(|&(rva, bytes)| image.read(rva, bytes.len())).collect::<Vec<_>>();
    for &(rva, bytes) in sites {
        for wrong in [rva, rva + bytes.len() - 1] {
            image.flip(wrong);
            let before = all();
            assert!(place(image.0).is_err(), "title+{wrong:#x} is another byte");
            assert_eq!(all(), before, "title+{wrong:#x} is another byte: nothing is written");
            image.flip(wrong);
        }
    }
    place(image.0).unwrap();
    image
}

#[cfg(target_os = "linux")]
const BUILD_1_0_2_1: &str = "b99f876b74d4a77f03af5f878223b27bd647b5c35a79d5decd9f716504239e93";

#[cfg(target_os = "linux")]
pub(in crate::hooks) fn table() -> &'static vesuvite_game::hooks::Hooks {
    vesuvite_game::hooks::hooks(BUILD_1_0_2_1).unwrap()
}

#[test]
#[cfg(target_os = "linux")]
fn the_geometry_lock_and_the_free_test_are_placed_together_or_not_at_all() {
    let r = table().geometry_ranges.as_ref().unwrap();
    let sites = [
        (r.acquire.rva, r.acquire.entry),
        (r.release.rva, r.release.entry),
        (r.grow.rva, r.grow.entry),
        (r.free_test, &r.free_test_bytes[..]),
    ];
    let image = placed_only_on_the_titles_bytes(&sites, |base| {
        // SAFETY: the mapping holds every site of the table; nothing runs in it.
        let placed = unsafe { place_geometry_ranges(r, base) };
        assert_eq!(GROW.load(Ordering::Acquire) != 0, placed.is_ok(), "the title's function is known once it is hooked");
        placed
    });
    assert_eq!(image.read(r.free_test, 9), r.free_test_patched());
    for f in [&r.acquire, &r.release] {
        assert_eq!(image.read(f.rva, f.entry.len()), f.entry, "only called");
    }
    // The entry jumps to a relay whose jump goes to our function.
    let entry = image.read(r.grow.rva, 5);
    assert_eq!(entry[0], 0xE9);
    let to = i32::from_le_bytes(entry[1..].try_into().unwrap()) as isize;
    let relay = (image.0 + r.grow.rva + 5).wrapping_add_signed(to);
    // SAFETY: the loader's relay: `jmp [rip+0]` and the address.
    let target = unsafe { ((relay + 6) as *const usize).read_unaligned() };
    assert_eq!(target, grow as *const () as usize);
}

#[test]
#[cfg(target_os = "linux")]
fn the_probe_limit_and_all_three_ramps_are_placed_together_or_not_at_all() {
    let u = table().ultra_light.as_ref().unwrap();
    let limit = UltraLight::LIMIT.to_le_bytes();
    let [opaque, see_through, water] = u.ramps.map(|at| (at, &UltraLight::RAMP[..]));
    let sites = [(u.limit, &limit[..]), (u.limit_load, &u.limit_load_bytes[..]), opaque, see_through, water];
    // SAFETY: the mapping holds every site of the table; nothing runs in it.
    let image = placed_only_on_the_titles_bytes(&sites, |base| unsafe { place_ultra_light(u, base) });
    assert_eq!(image.read(u.limit, 4), limit, "the title writes it itself");
    assert_eq!(image.read(u.limit_load, 7), UltraLight::LIMIT_CONST);
    for at in u.ramps {
        assert_eq!(image.read(at, 8), UltraLight::RAMP_HIGH, "title+{at:#x}");
    }
}

/// Nothing else says that a start calls them: `run` needs the title. It reads the source, so a renamed call has to be renamed here.
#[test]
fn a_start_calls_both_installers_before_the_title_runs() {
    let run = include_str!("../../run.rs");
    let line = |text: &str| run.lines().position(|l| l.trim() == text).unwrap_or_else(|| panic!("run.rs has no line `{text}`"));
    let fatal = line("crate::hooks::manifest::check_fatal()?;");
    assert!(line("crate::hooks::geometry_ranges(&hash, image.base());") < fatal);
    assert!(line("crate::hooks::ultra_light(&hash, image.base());") < fatal);
}
