//! The addresses of the title's alias pool and of its write-combined heap (`vesuvite_gpu::address_map`), placeholders made before the driver is loaded. The title asks for both with no address.
//!
//! It asks for the pool with the sizes of all its resources added up (0x142473ec8): 3.3 GiB at 2560x1440, more with more pixels, and once for each group of aliased resources that has any (0x142473850). At a frame reset it frees all of it (0x142473690) and asks again, for as much as the new settings need. The requests get the front of the range, one behind another, and after the last free the next one starts at the front again. The pool's window on the card is there from the start (`vesuvite_gpu::fixed`). The heap is asked for once, committed or not, and is never given back.

use super::graphics_range::{give, keep, reserve};
use super::*;
use vesuvite_gpu::address_map::{ALIAS_POOL, BUFFER_AREAS, BUFFER_HEAP};
use vesuvite_gpu::graphics_heap::TitleRange;

/// `MEM_COALESCE_PLACEHOLDERS`, with `MEM_RELEASE`: joins neighbours.
const JOIN: u32 = 1;

/// The range's state, once reserved.
struct Pool {
    range: TitleRange,
    /// What of the range lies behind the title's parts; none also where it could not be kept again.
    kept: Mutex<Option<TitleRange>>,
    given: Mutex<Given>,
}

/// What the title was given of the range.
#[derive(Default)]
struct Given {
    /// The parts it has, and those it freed while it had others: each a reservation of its own.
    has: Vec<TitleRange>,
    freed: Vec<TitleRange>,
    /// Requests since the start.
    requests: u64,
}

static POOL: std::sync::OnceLock<Pool> = std::sync::OnceLock::new();

/// Reserves the pool's addresses. An error if something lies there.
pub fn reserve_alias_pool() -> Result<(), String> {
    let pool = Pool::new(ALIAS_POOL)?;
    POOL.set(pool).map_err(|_| "the alias pool's addresses were reserved before".to_owned())
}

/// The write-combined heap's window until its request.
static HEAP: Mutex<Option<TitleRange>> = Mutex::new(None);
/// Whether the window was ever reserved: from then on a request finds it or is an error.
static HEAP_FIXED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// The bytes at the heap's end that are the areas' (`vesuvite_gpu::areas`), 0 without them.
static AREAS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Reserves the areas' addresses, the end of the write-combined heap's: ours for the run, for memory of the card's. Before [`reserve_buffer_heap`].
pub fn reserve_buffer_areas() -> Result<(), String> {
    #[cfg(target_os = "linux")]
    keep(&Mutex::new(None), BUFFER_AREAS, "buffer areas")?;
    // No placeholder: Windows gives its pages no memory.
    // SAFETY: reserves addresses alone.
    #[cfg(windows)]
    if unsafe { VirtualAlloc(BUFFER_AREAS.at as *const c_void, BUFFER_AREAS.len as usize, MEM_RESERVE, PAGE_NOACCESS) } as u64 != BUFFER_AREAS.at {
        let error = std::io::Error::last_os_error();
        return Err(format!("the title's buffer areas need addresses {:#x}..{:#x}, and something in this process lies there ({error})", BUFFER_AREAS.at, BUFFER_AREAS.end()));
    }
    AREAS.store(BUFFER_AREAS.len, Ordering::Release);
    Ok(())
}

/// Reserves the write-combined heap's addresses. An error if something lies there.
pub fn reserve_buffer_heap() -> Result<(), String> {
    let own = TitleRange { at: BUFFER_HEAP.at, len: BUFFER_HEAP.len - AREAS.load(Ordering::Acquire) };
    keep(&HEAP, own, "write-combined heap")?;
    HEAP_FIXED.store(true, Ordering::Release);
    Ok(())
}

/// The only addresses, first and last, that the title's request may get, if it is the write-combined heap's: free from now on, for the caller to take at once, all of them. The title takes the areas' addresses behind them for its own too, until it gives them up at the heap's first use. `None` for any other request, or with no window (no title runs).
pub(super) fn heap_window(size: usize, kind: u32, flags: u64, protect: u32) -> Option<Result<(usize, usize), String>> {
    if !vesuvite_gpu::regions::is_wc_heap(kind, flags, protect) || !HEAP_FIXED.load(Ordering::Acquire) {
        return None;
    }
    let taken = || format!("the title asks for a second write-combined heap of {size:#x} bytes");
    let areas = AREAS.load(Ordering::Acquire) as usize;
    let size = if size as u64 == BUFFER_HEAP.len { size - areas } else { size };
    let cut = give(&HEAP, 0, size, 0, "write-combined heap").unwrap_or_else(|| Err(taken()));
    Some(cut.and_then(|at| {
        if !guest_free(at, 0, MEM_RELEASE) {
            return Err(format!("the write-combined heap's addresses kept at {at:#x} could not be freed for it: {}", std::io::Error::last_os_error()));
        }
        Ok((at, at + size.next_multiple_of(64 << 10) - 1))
    }))
}

/// The addresses for the title's request, if it is the pool's: `None` for any other, or with no range (no title runs).
pub(super) fn pool_request(size: usize, kind: u32, flags: u64, protect: u32) -> Option<Result<usize, String>> {
    let pool = POOL.get().filter(|_| vesuvite_gpu::regions::is_alias_pool(kind, flags, protect))?;
    Some(pool.give(size))
}

/// The title freed the reservation at `base`: if it was the pool's, its addresses are ours again before anything else can take them.
pub(super) fn pool_freed(base: usize) {
    if let Some(pool) = POOL.get().filter(|pool| pool.range.holds(base as u64, 1)) {
        pool.back(base as u64);
    }
}

impl Pool {
    fn new(range: TitleRange) -> Result<Pool, String> {
        let kept = Mutex::new(None);
        keep(&kept, range, "alias pool")?;
        Ok(Pool { range, kept, given: Mutex::new(Given::default()) })
    }

    fn give(&self, size: usize) -> Result<usize, String> {
        let mut given = self.given.lock().unwrap_or_else(|e| e.into_inner());
        if given.has.is_empty() && self.kept.lock().unwrap_or_else(|e| e.into_inner()).is_none_or(|kept| kept != self.range) {
            keep(&self.kept, self.range, "alias pool")?;
        }
        let has = || given.has.iter().map(|part| part.len).sum::<u64>();
        let at = give(&self.kept, 0, size, 0, "alias pool")
            .ok_or_else(|| format!("the title asks for {size} bytes for its alias pool, and of the {} kept for it all are given ({} in use)", self.range.len, has()))??;
        let part = TitleRange { at: at as u64, len: (size as u64).next_multiple_of(64 << 10) };
        if part.end() < self.range.end() {
            *self.kept.lock().unwrap_or_else(|e| e.into_inner()) = Some(TitleRange { at: part.end(), len: self.range.end() - part.end() });
        }
        given.has.push(part);
        given.requests += 1;
        tracing::info!(size = format_args!("{size:#x}"), at = format_args!("{at:#x}"), given = given.requests, parts = given.has.len(), "alias pool: the title's request got its addresses");
        Ok(at)
    }

    /// The title freed its part at `base`: its addresses are reserved again, and with the last part all of them are one again.
    fn back(&self, base: u64) {
        let mut given = self.given.lock().unwrap_or_else(|e| e.into_inner());
        let Some(i) = given.has.iter().position(|part| part.at == base) else { return };
        let part = given.has.swap_remove(i);
        vesuvite_gpu::fixed::pool_freed(part.at, part.len);
        let mut kept = self.kept.lock().unwrap_or_else(|e| e.into_inner());
        let mut whole = reserve(part) as u64 == part.at;
        given.freed.push(part);
        if given.has.is_empty() {
            // One reservation takes the whole range already; several are joined.
            let parts = given.freed.len() + usize::from(kept.is_some());
            whole = whole && (parts == 1 || guest_free(self.range.at as usize, self.range.len as usize, MEM_RELEASE | JOIN));
            given.freed.clear();
            *kept = whole.then_some(self.range);
        }
        if !whole {
            let error = std::io::Error::last_os_error();
            tracing::error!(at = format_args!("{:#x}", part.at), len = part.len, %error, "alias pool: its addresses could not be kept after the title freed them; tried again at its next request, which ends the process if they are gone");
        }
    }
}

#[cfg(all(test, target_os = "linux"))]
mod tests {
    use super::*;

    /// The title's own arguments (0x145eb1fbd): asked for, freed as a frame reset does, asked for again.
    #[test]
    fn the_title_gets_its_pool_at_the_same_address_after_each_reset() {
        // On its own: from then on every request with these arguments in the process is the pool's.
        const CHILD: &str = "VSV_TEST_ALIAS_POOL_RANGE";
        if std::env::var_os(CHILD).is_none() {
            let out = std::process::Command::new("timeout")
                .args(["-k", "5", "60"])
                .arg(std::env::current_exe().unwrap())
                .args(["--exact", "modules::xmem::pool_range::tests::the_title_gets_its_pool_at_the_same_address_after_each_reset", "--nocapture"])
                .env(CHILD, "1")
                .output()
                .unwrap();
            let said = format!("{}{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
            assert!(out.status.success() && said.contains("1 passed"), "{said}");
            return;
        }
        let ask = |size| XMemVirtualAlloc(std::ptr::null_mut(), size, 0x2040_2000, 0x23, 0x2404) as u64;
        let before = ask(1 << 20);
        assert!(before != 0 && before != ALIAS_POOL.at, "nothing kept: the host places it");
        assert_eq!(title_virtual_free(before as *mut c_void, 0, MEM_RELEASE), 1);
        reserve_alias_pool().expect("the pool's addresses are free");
        assert!(reserve_alias_pool().unwrap_err().contains("0x1a00000000..0x1d00000000"), "taken twice");
        // What it asked for at 2560x1440 (54,051 pages), fewer pixels, more of them, and the whole window.
        for size in [54_051 << 16, 1739 << 20, 7600 << 20, ALIAS_POOL.len as usize] {
            assert_eq!(ask(size), ALIAS_POOL.at, "{size:#x}");
            assert!(pool_request(size, 0x2040_2000, 0x23, 0x2004).is_none(), "the pager's pool view");
            let frees = vesuvite_gpu::fixed::pool_frees();
            assert_eq!(title_virtual_free(ALIAS_POOL.at as *mut c_void, 0, MEM_RELEASE), 1);
            assert_eq!(vesuvite_gpu::fixed::pool_frees(), frees + 1, "the pool's title buffers are gone with it");
            kept_as_one();
        }
        // Two groups at once: one behind the other, freed in either order.
        for order in [[0, 1], [1, 0]] {
            let parts = [ask(54_051 << 16), ask(3 << 30)];
            assert_eq!(parts, [ALIAS_POOL.at, ALIAS_POOL.at + (54_051 << 16)]);
            let error = pool_request(8 << 30, 0x2040_2000, 0x23, 0x2404).unwrap().unwrap_err();
            assert!(error.contains("8589934592 bytes for its alias pool"), "{error}");
            for i in order {
                assert_eq!(title_virtual_free(parts[i] as *mut c_void, 0, MEM_RELEASE), 1);
            }
            kept_as_one();
        }
    }

    fn kept_as_one() {
        for at in [ALIAS_POOL.at, ALIAS_POOL.end() - 1] {
            let ours = query_region(at as usize).expect("asked");
            assert_eq!((ours.state, ours.allocation_base as u64), (MEM_RESERVE, ALIAS_POOL.at), "kept again, as one");
        }
    }

    /// The title's own arguments (0x141e1d4d6) and our patch's size.
    #[test]
    fn the_write_combined_heap_gets_its_window_once() {
        assert!(heap_window(1 << 20, 0x2000_3000, 0x283, 0x2404).is_none(), "nothing kept: the host places it");
        reserve_buffer_areas().expect("the areas' addresses are free");
        reserve_buffer_heap().expect("the heap's addresses are free");
        assert!(heap_window(1 << 20, 0x2000_3000, 0x283, 0x2004).is_none(), "the pages of a single texture");
        let at = XMemVirtualAlloc(std::ptr::null_mut(), 0xF000_0000, 0x2000_3000, 0x283, 0x2404);
        assert_eq!(at as u64, BUFFER_HEAP.at);
        let last = query_region(BUFFER_AREAS.at as usize - 1).expect("asked");
        assert_eq!((last.allocation_base as u64, vesuvite_gpu::regions::in_write_combined_heap(BUFFER_AREAS.at as usize - 1)), (BUFFER_HEAP.at, true));
        let area = query_region(BUFFER_AREAS.at as usize).expect("asked");
        assert_eq!((area.allocation_base as u64, vesuvite_gpu::regions::in_write_combined_heap(BUFFER_AREAS.at as usize)), (BUFFER_AREAS.at, false), "the areas are no part of what the title got");
        let error = heap_window(1 << 20, 0x2000_3000, 0x283, 0x2404).unwrap().unwrap_err();
        assert!(error.contains("a second write-combined heap"), "{error}");
        assert_eq!(title_virtual_free(at, 0, MEM_RELEASE), 1);
    }

    #[test]
    fn a_pool_larger_than_its_window_is_an_error() {
        let pool = Pool::new(TitleRange { at: 0x73_0000_0000, len: 4 << 20 }).expect("free");
        let error = pool.give((4 << 20) + 1).unwrap_err();
        assert!(error.contains("4194305 bytes for its alias pool"), "{error}");
        assert!(guest_free(pool.range.at as usize, 0, MEM_RELEASE));
    }
}
