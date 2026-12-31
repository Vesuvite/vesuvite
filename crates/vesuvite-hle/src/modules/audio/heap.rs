use std::sync::Arc;
use std::sync::atomic::AtomicU32;

use vesuvite_core::{FaultCounter, FaultKind, should_warn_pow2};

use super::*;

static NO_DEVICE_RANGE: FaultCounter = FaultCounter::new(FaultKind::Fault, "hle.apu_heap", "no_device_range")
    .what("APU heap allocations refused because no free device-address range fit");
static HOST_ALLOC_REFUSED: FaultCounter = FaultCounter::new(FaultKind::Fault, "hle.apu_heap", "host_alloc_refused")
    .what("APU heap allocations refused because the host allocator returned null");
static FREE_UNKNOWN: FaultCounter = FaultCounter::new(FaultKind::Fault, "hle.apu_heap", "free_unknown")
    .what("ApuFree calls on a non-null pointer that is not an APU heap block");
#[cfg(windows)]
static WORKING_SET_GROW_REFUSED: FaultCounter = FaultCounter::new(FaultKind::Fault, "hle.apu_heap", "working_set_grow_refused")
    .what("working-set quota growths refused for VSV_AUDIO_LOCK");
static LEASE_UNALIGNED: FaultCounter = FaultCounter::new(FaultKind::Fault, "hle.apu_heap", "lease_unaligned")
    .what("APU heap lease or subrange accesses refused for 4-byte misalignment");
static LEASE_OOB: FaultCounter = FaultCounter::new(FaultKind::Fault, "hle.apu_heap", "lease_oob")
    .what("APU heap lease or subrange accesses refused for running past their block");
static CARRY_UNALIGNED: FaultCounter = FaultCounter::new(FaultKind::Fault, "hle.apu_heap", "carry_unaligned")
    .what("XMA overlap carry markers refused for a misaligned overlap buffer address");
static LEASE_UNMAPPED: FaultCounter = FaultCounter::new(FaultKind::Fault, "hle.apu", "lease_unmapped")
    .what("APU heap leases refused because the address is in no block or past its end");

// APU heap: guest ownership of active context buffers is a required precondition, and all host guest-memory accesses use uniform aligned AtomicU32 cells through scoped HeapLease handles.

#[cfg(test)]
pub(super) static BACKING_DROPS: AtomicU64 = AtomicU64::new(0);

#[cfg(test)]
pub(super) type HostAllocHook = fn(Layout) -> *mut u8;

#[cfg(test)]
pub(super) static HOST_ALLOC_HOOK: Mutex<Option<HostAllocHook>> = Mutex::new(None);

struct Backing {
    ptr: *mut u8,
    layout: Layout,
    locked: bool,
}

// SAFETY: `Backing` exclusively owns its heap allocation until the last `Arc` drops; all host accesses go through atomic cells.
unsafe impl Send for Backing {}

// SAFETY: concurrent host leases access `Backing` bytes only via same-granularity `AtomicU32` operations.
unsafe impl Sync for Backing {}

impl Drop for Backing {
    fn drop(&mut self) {
        if self.locked {
            unlock_audio_pages(self.ptr, self.layout.size());
        }
        // SAFETY: allocated by `heap_alloc` with `self.layout` and owned until the last `Arc` drops.
        unsafe { std::alloc::dealloc(self.ptr, self.layout) };
        #[cfg(test)]
        BACKING_DROPS.fetch_add(1, Ordering::Relaxed);
    }
}

struct Block {
    size: usize,
    apu: u32,
    /// From the non-cached heap (`APU_ALLOC_NONCACHED`).
    non_cached: bool,
    generation: u64,
    backing: Arc<Backing>,
}

pub(super) struct Heap {
    /// By host address.
    blocks: BTreeMap<usize, Block>,
    /// Host address by device address.
    by_apu: BTreeMap<u32, usize>,
    /// Free device address ranges, start to end, merged with neighbours.
    pub(super) free: BTreeMap<u32, u32>,
    /// Set by `ApuCreateHeap` or the first allocation: the heap exists.
    created: bool,
    /// The cached and non-cached sizes `ApuCreateHeap` was given (0 for a
    /// heap made by the first allocation).
    sizes: [u32; 2],
    next_gen: u64,
}

pub(super) static HEAP: Mutex<Heap> = Mutex::new(Heap {
    blocks: BTreeMap::new(),
    by_apu: BTreeMap::new(),
    free: BTreeMap::new(),
    created: false,
    sizes: [0; 2],
    next_gen: 1,
});

/// Device addresses start above 0, which means "none" to titles.
const APU_BASE: u32 = 0x0001_0000;

impl Heap {
    /// First fit in the free ranges.
    fn take(&mut self, size: u32, align: u32) -> Option<u32> {
        if self.free.is_empty() && !self.created {
            self.free.insert(APU_BASE, u32::MAX);
        }
        self.created = true;
        let (start, end, apu) = self.free.iter().find_map(|(&start, &end)| {
            let apu = start.checked_next_multiple_of(align)?;
            (apu.checked_add(size)? <= end).then_some((start, end, apu))
        })?;
        self.free.remove(&start);
        if start < apu {
            self.free.insert(start, apu);
        }
        if apu + size < end {
            self.free.insert(apu + size, end);
        }
        Some(apu)
    }

    fn give_back(&mut self, mut start: u32, mut end: u32) {
        if let Some((&before, &before_end)) = self.free.range(..start).next_back()
            && before_end == start
        {
            self.free.remove(&before);
            start = before;
        }
        if let Some(after_end) = self.free.remove(&end) {
            end = after_end;
        }
        self.free.insert(start, end);
    }
}

/// Why the APU heap could not give a block.
#[derive(Debug)]
pub(super) enum HeapRefusal {
    /// No free device-address range fits the request.
    NoDeviceRange { size: usize, align: usize },
    /// The host allocator returned null for the block.
    HostAllocator { len_bytes: usize },
}

impl HeapRefusal {
    /// Reports the refusal. Called with no lock held: a host refusal is
    /// written to `crashes.log`, so its cause is on record if the title fails
    /// after it.
    pub(super) fn report(&self) {
        match *self {
            Self::NoDeviceRange { size, align } => {
                let nth = NO_DEVICE_RANGE.hit();
                tracing::warn!(
                    size,
                    align,
                    nth,
                    "no free APU device-address range fits the request"
                );
            }
            Self::HostAllocator { len_bytes } => {
                let nth = HOST_ALLOC_REFUSED.hit();
                tracing::warn!(
                    len_bytes,
                    nth,
                    "host allocator refused APU heap allocation"
                );
            }
        }
    }
}

#[cfg(not(test))]
fn alloc_host_zeroed(layout: Layout) -> *mut u8 {
    // SAFETY: `layout` has non-zero size.
    unsafe { std::alloc::alloc_zeroed(layout) }
}

#[cfg(test)]
fn alloc_host_zeroed(layout: Layout) -> *mut u8 {
    let hook = *lock(&HOST_ALLOC_HOOK);
    match hook {
        Some(f) => f(layout),
        // SAFETY: `layout` has non-zero size.
        None => unsafe { std::alloc::alloc_zeroed(layout) },
    }
}

/// Zeroed host memory and its device address.
pub(super) fn heap_alloc(size: usize, align: usize, non_cached: bool) -> Result<(*mut u8, u32), HeapRefusal> {
    let Some((layout, size_u32, align_u32)) = Layout::from_size_align(size.max(1), align.max(16))
        .ok()
        .and_then(|layout| {
            let size_u32 = u32::try_from(layout.size()).ok()?;
            let align_u32 = u32::try_from(align.max(4)).ok()?;
            Some((layout, size_u32, align_u32))
        })
    else {
        return Err(HeapRefusal::NoDeviceRange { size, align });
    };
    let (apu, generation) = {
        let mut heap = lock(&HEAP);
        let Some(apu) = heap.take(size_u32, align_u32) else {
            return Err(HeapRefusal::NoDeviceRange { size, align });
        };
        let generation = heap.next_gen;
        heap.next_gen = heap.next_gen.wrapping_add(1).max(1);
        (apu, generation)
    };
    let ptr = alloc_host_zeroed(layout);
    if ptr.is_null() {
        let mut heap = lock(&HEAP);
        heap.give_back(apu, apu + size_u32);
        return Err(HeapRefusal::HostAllocator {
            len_bytes: layout.size(),
        });
    }
    let locked = lock_audio_pages(ptr, layout.size());
    let backing = Arc::new(Backing { ptr, layout, locked });
    {
        let mut heap = lock(&HEAP);
        heap.blocks.insert(
            ptr as usize,
            Block { size, apu, non_cached, generation, backing },
        );
        heap.by_apu.insert(apu, ptr as usize);
    }
    if size >= 32 << 20 {
        tracing::info!(mb = size >> 20, at = ?ptr, "audio memory for the title from our allocator");
    }
    Ok((ptr, apu))
}

pub(super) fn heap_free(ptr: *mut u8) {
    if ptr.is_null() {
        return;
    }
    let block = {
        let mut heap = lock(&HEAP);
        let Some(block) = heap.blocks.remove(&(ptr as usize)) else {
            drop(heap);
            let nth = FREE_UNKNOWN.hit();
            if should_warn_pow2(nth) {
                tracing::warn!(ptr = ?ptr, nth, "ApuFree of a pointer that is not an APU heap block: ignored");
            }
            return;
        };
        heap.by_apu.remove(&block.apu);
        heap.give_back(block.apu, block.apu + block.backing.layout.size() as u32);
        block
    };
    drop(block);
}


/// An opt-in `VSV_*` switch: set (`1`, `on`, `true`) means on; unset, `0`,
/// `off` or `false` means off.
fn env_switch_on(name: &str) -> bool {
    match std::env::var(name) {
        Ok(v) => {
            let v = v.trim();
            !v.is_empty()
                && v != "0"
                && !v.eq_ignore_ascii_case("off")
                && !v.eq_ignore_ascii_case("false")
        }
        Err(_) => false,
    }
}

/// Whether a `VSV_*` switch, given as the environment would return it, is on.
#[cfg(test)]
pub(super) fn env_switch_on_value(var: Option<&str>) -> bool {
    match var {
        Some(v) => {
            let v = v.trim();
            !v.is_empty()
                && v != "0"
                && !v.eq_ignore_ascii_case("off")
                && !v.eq_ignore_ascii_case("false")
        }
        None => false,
    }
}

/// Whether APU heap blocks stay in the process's working set
/// (`VSV_AUDIO_LOCK=1`: yes). The title's XMA input and rings live on this
/// heap; when a long session has paged most of vesuvite's committed memory out,
/// a burst of new voices (a camera move) waits on those pages and the mixer
/// misses its deadline, which is heard as crackle. Locking the heap keeps
/// those pages resident. Off until asked; at most 1 GiB is locked.
fn audio_lock() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| env_switch_on("VSV_AUDIO_LOCK"))
}

/// Locked APU heap bytes so far (`VSV_AUDIO_LOCK`).
#[cfg(windows)]
static AUDIO_LOCKED: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
#[cfg(windows)]
const AUDIO_LOCK_CAP: usize = 1 << 30;

#[cfg(windows)]
static WORKING_SET_LOCK: Mutex<()> = Mutex::new(());

/// Holds a newly allocated APU heap block in the working set; false if the
/// switch is off, the cap is full, or Windows refused.
fn lock_audio_pages(ptr: *mut u8, size: usize) -> bool {
    if !audio_lock() || size == 0 {
        return false;
    }
    #[cfg(windows)]
    {
        if let Err(held) = AUDIO_LOCKED.fetch_update(Ordering::AcqRel, Ordering::Acquire, |held| {
            let next = held.checked_add(size)?;
            (next <= AUDIO_LOCK_CAP).then_some(next)
        }) {
            tracing::warn!(size, held, "audio heap block not locked: 1 GiB cap");
            return false;
        }
        use windows_sys::Win32::System::Memory::VirtualLock;
        use windows_sys::Win32::System::Threading::{
            GetCurrentProcess, GetProcessWorkingSetSize, SetProcessWorkingSetSize,
        };
        // Grow the working-set quota so VirtualLock can keep these pages.
        let process = unsafe { GetCurrentProcess() };
        let grow_failure = {
            let _quota = lock(&WORKING_SET_LOCK);
            let (mut min, mut max) = (0usize, 0usize);
            // SAFETY: this process, and two outputs for its working-set quota.
            let got = unsafe { GetProcessWorkingSetSize(process, &mut min, &mut max) } != 0;
            let grown = got && {
                let need = size.saturating_mul(2).max(64 << 20);
                let min = min.saturating_add(need);
                let max = max.max(min).saturating_add(need);
                // SAFETY: this process; the sizes are the current quota plus the block.
                unsafe { SetProcessWorkingSetSize(process, min, max) != 0 }
            };
            (!grown).then(|| (got, std::io::Error::last_os_error()))
        };
        if let Some((got, error)) = grow_failure {
            let nth = WORKING_SET_GROW_REFUSED.hit();
            if should_warn_pow2(nth) {
                tracing::warn!(size, got, %error, nth, "working-set quota not grown for VSV_AUDIO_LOCK: VirtualLock may be refused");
            }
        }
        // SAFETY: a heap block we just allocated, of `size` bytes.
        let ok = unsafe { VirtualLock(ptr.cast(), size) } != 0;
        if ok {
            if size >= 1 << 20 {
                tracing::info!(
                    mb = size >> 20,
                    "audio heap kept in the working set (VSV_AUDIO_LOCK)"
                );
            }
        } else {
            AUDIO_LOCKED.fetch_sub(size, Ordering::Release);
            tracing::warn!(size, "VirtualLock of an audio heap block was refused");
        }
        ok
    }
    #[cfg(not(windows))]
    {
        static SAID: std::sync::Once = std::sync::Once::new();
        SAID.call_once(|| {
            tracing::warn!("VSV_AUDIO_LOCK is set but only Windows can keep the APU heap in the working set: ignored");
        });
        let _ = ptr;
        false
    }
}

fn unlock_audio_pages(ptr: *mut u8, size: usize) {
    #[cfg(windows)]
    {
        use windows_sys::Win32::System::Memory::VirtualUnlock;
        // SAFETY: a block `lock_audio_pages` held with VirtualLock.
        unsafe { VirtualUnlock(ptr.cast(), size) };
        AUDIO_LOCKED.fetch_sub(size, std::sync::atomic::Ordering::Relaxed);
    }
    #[cfg(not(windows))]
    {
        let _ = (ptr, size);
    }
}

/// Sizes the heap once, before anything is allocated from it. The console
/// reserves both parts up front; we allocate per block, so the sizes only
/// decide whether the call is valid.
// shortcut: the cached and non-cached sizes are not enforced as limits;
// enforce them if a title relies on running out.
pub extern "win64" fn ApuCreateHeap(cached: u32, non_cached: u32) -> HRESULT {
    const ALREADY_ALLOCATED: HRESULT = 0x8ACA_0001_u32 as i32;
    if cached == 0 {
        return E_INVALIDARG;
    }
    let mut heap = lock(&HEAP);
    if heap.created {
        return ALREADY_ALLOCATED;
    }
    heap.created = true;
    heap.sizes = [cached, non_cached];
    heap.free.insert(APU_BASE, u32::MAX);
    S_OK
}

/// The host address of a device address, null outside the heap.
pub extern "win64" fn ApuMapApuAddress(apu: u32) -> *mut c_void {
    heap_unmap_host_ptr(apu).map_or(std::ptr::null_mut(), |p| p.cast())
}

/// The device address of any byte of a heap block, 0 elsewhere.
fn heap_map(ptr: usize) -> u32 {
    let heap = lock(&HEAP);
    match heap.blocks.range(..=ptr).next_back() {
        Some((&start, block)) if ptr < start + block.size.max(1) => {
            block.apu + (ptr - start) as u32
        }
        _ => 0,
    }
}

fn heap_unmap_host_ptr(apu: u32) -> Option<*mut u8> {
    let heap = lock(&HEAP);
    let (&start, &host) = heap.by_apu.range(..=apu).next_back()?;
    let block = &heap.blocks[&host];
    (apu < start.saturating_add(block.size.max(1) as u32))
        .then(|| (host + (apu - start) as usize) as *mut u8)
}

#[cfg(test)]
pub(super) fn heap_unmap(apu: u32) -> Option<*mut u8> {
    heap_unmap_host_ptr(apu)
}

pub(super) fn heap_range_fits(size: usize, offset: usize, len: usize) -> bool {
    offset.checked_add(len).is_some_and(|end| end <= size)
}

/// Refused unaligned APU heap lease or subrange accesses since start.
pub fn apu_lease_unaligned_count() -> u64 {
    LEASE_UNALIGNED.get()
}

/// Refused out-of-bounds APU heap lease or subrange accesses since start.
pub fn apu_lease_oob_count() -> u64 {
    LEASE_OOB.get()
}

/// Refused unaligned XMA overlap carry-marker accesses since start.
pub fn apu_carry_unaligned_count() -> u64 {
    CARRY_UNALIGNED.get()
}

fn note_lease_unaligned(offset: usize, len: usize) {
    let nth = LEASE_UNALIGNED.hit();
    if should_warn_pow2(nth) {
        tracing::warn!(offset, len, nth, "APU lease refused: offset or length is not 4-byte aligned");
    }
}

fn note_lease_oob(offset: usize, len: usize, limit: usize) {
    let nth = LEASE_OOB.hit();
    if should_warn_pow2(nth) {
        tracing::warn!(offset, len, limit, nth, "APU lease refused: range out of bounds");
    }
}

fn note_lease_unmapped(apu: u32, len: usize) {
    let nth = LEASE_UNMAPPED.hit();
    if should_warn_pow2(nth) {
        tracing::warn!(apu = format_args!("{apu:#x}"), len, nth, "APU lease refused: address is in no heap block or past its end");
    }
}

pub(super) fn note_carry_unaligned(address: u32) {
    let nth = CARRY_UNALIGNED.hit();
    if should_warn_pow2(nth) {
        tracing::warn!(address, nth, "XMA carry marker refused: overlap buffer address is not 4-byte aligned");
    }
}

/// Generation-tagged scoped lease over one APU heap backing block, exposing no raw guest slices.
pub(super) struct HeapLease {
    backing: Arc<Backing>,
    offset: usize,
    len: usize,
    generation: u64,
}

impl HeapLease {
    #[cfg(test)]
    pub(super) fn generation(&self) -> u64 {
        self.generation
    }

    #[cfg(test)]
    pub(super) fn len(&self) -> usize {
        self.len
    }

    fn check_subrange(&self, at: usize, len: usize) -> bool {
        if (at | len) & 3 != 0 {
            note_lease_unaligned(at, len);
            return false;
        }
        if !heap_range_fits(self.len, at, len) {
            note_lease_oob(at, len, self.len);
            return false;
        }
        true
    }

    pub(super) fn read_into(&self, at: usize, dst: &mut [u8]) -> bool {
        if !self.check_subrange(at, dst.len()) {
            debug_assert!(
                false,
                "invalid APU lease read_into: at={at} len={} lease_len={} gen={}",
                dst.len(),
                self.len,
                self.generation
            );
            return false;
        }
        let words = dst.len() / 4;
        // SAFETY: `self.offset + at` is 4-aligned and inside `self.backing`'s live allocation.
        let base = unsafe { self.backing.ptr.add(self.offset + at).cast::<u32>() };
        let mut dst_ptr = dst.as_mut_ptr();
        let mut i = 0usize;
        while i + 8 <= words {
            // SAFETY: 8 aligned `AtomicU32` cells in bounds and 32 bytes available in `dst`.
            unsafe {
                let w0 = AtomicU32::from_ptr(base.add(i)).load(Ordering::Relaxed);
                let w1 = AtomicU32::from_ptr(base.add(i + 1)).load(Ordering::Relaxed);
                let w2 = AtomicU32::from_ptr(base.add(i + 2)).load(Ordering::Relaxed);
                let w3 = AtomicU32::from_ptr(base.add(i + 3)).load(Ordering::Relaxed);
                let w4 = AtomicU32::from_ptr(base.add(i + 4)).load(Ordering::Relaxed);
                let w5 = AtomicU32::from_ptr(base.add(i + 5)).load(Ordering::Relaxed);
                let w6 = AtomicU32::from_ptr(base.add(i + 6)).load(Ordering::Relaxed);
                let w7 = AtomicU32::from_ptr(base.add(i + 7)).load(Ordering::Relaxed);
                dst_ptr.cast::<u32>().write_unaligned(w0);
                dst_ptr.add(4).cast::<u32>().write_unaligned(w1);
                dst_ptr.add(8).cast::<u32>().write_unaligned(w2);
                dst_ptr.add(12).cast::<u32>().write_unaligned(w3);
                dst_ptr.add(16).cast::<u32>().write_unaligned(w4);
                dst_ptr.add(20).cast::<u32>().write_unaligned(w5);
                dst_ptr.add(24).cast::<u32>().write_unaligned(w6);
                dst_ptr.add(28).cast::<u32>().write_unaligned(w7);
                dst_ptr = dst_ptr.add(32);
            }
            i += 8;
        }
        while i < words {
            // SAFETY: aligned `AtomicU32` cell in bounds and 4 bytes available in `dst`.
            unsafe {
                let w = AtomicU32::from_ptr(base.add(i)).load(Ordering::Relaxed);
                dst_ptr.cast::<u32>().write_unaligned(w);
                dst_ptr = dst_ptr.add(4);
            }
            i += 1;
        }
        true
    }

    pub(super) fn write_from(&self, at: usize, src: &[u8]) -> bool {
        if !self.check_subrange(at, src.len()) {
            debug_assert!(
                false,
                "invalid APU lease write_from: at={at} len={} lease_len={} gen={}",
                src.len(),
                self.len,
                self.generation
            );
            return false;
        }
        let words = src.len() / 4;
        // SAFETY: `self.offset + at` is 4-aligned and inside `self.backing`'s live allocation.
        let base = unsafe { self.backing.ptr.add(self.offset + at).cast::<u32>() };
        let mut src_ptr = src.as_ptr();
        let mut i = 0usize;
        while i + 8 <= words {
            // SAFETY: 32 bytes readable from `src` and 8 aligned `AtomicU32` cells in bounds.
            unsafe {
                let w0 = src_ptr.cast::<u32>().read_unaligned();
                let w1 = src_ptr.add(4).cast::<u32>().read_unaligned();
                let w2 = src_ptr.add(8).cast::<u32>().read_unaligned();
                let w3 = src_ptr.add(12).cast::<u32>().read_unaligned();
                let w4 = src_ptr.add(16).cast::<u32>().read_unaligned();
                let w5 = src_ptr.add(20).cast::<u32>().read_unaligned();
                let w6 = src_ptr.add(24).cast::<u32>().read_unaligned();
                let w7 = src_ptr.add(28).cast::<u32>().read_unaligned();
                AtomicU32::from_ptr(base.add(i)).store(w0, Ordering::Relaxed);
                AtomicU32::from_ptr(base.add(i + 1)).store(w1, Ordering::Relaxed);
                AtomicU32::from_ptr(base.add(i + 2)).store(w2, Ordering::Relaxed);
                AtomicU32::from_ptr(base.add(i + 3)).store(w3, Ordering::Relaxed);
                AtomicU32::from_ptr(base.add(i + 4)).store(w4, Ordering::Relaxed);
                AtomicU32::from_ptr(base.add(i + 5)).store(w5, Ordering::Relaxed);
                AtomicU32::from_ptr(base.add(i + 6)).store(w6, Ordering::Relaxed);
                AtomicU32::from_ptr(base.add(i + 7)).store(w7, Ordering::Relaxed);
                src_ptr = src_ptr.add(32);
            }
            i += 8;
        }
        while i < words {
            // SAFETY: 4 bytes readable from `src` and aligned `AtomicU32` cell in bounds.
            unsafe {
                let w = src_ptr.cast::<u32>().read_unaligned();
                AtomicU32::from_ptr(base.add(i)).store(w, Ordering::Relaxed);
                src_ptr = src_ptr.add(4);
            }
            i += 1;
        }
        true
    }

    pub(super) fn fill(&self, at: usize, len: usize, b: u8) -> bool {
        if !self.check_subrange(at, len) {
            debug_assert!(
                false,
                "invalid APU lease fill: at={at} len={len} lease_len={} gen={}",
                self.len,
                self.generation
            );
            return false;
        }
        let word = u32::from_ne_bytes([b; 4]);
        let words = len / 4;
        // SAFETY: `self.offset + at` is 4-aligned and inside `self.backing`'s live allocation.
        let base = unsafe { self.backing.ptr.add(self.offset + at).cast::<u32>() };
        let mut i = 0usize;
        while i + 8 <= words {
            // SAFETY: 8 aligned `AtomicU32` cells in bounds.
            unsafe {
                AtomicU32::from_ptr(base.add(i)).store(word, Ordering::Relaxed);
                AtomicU32::from_ptr(base.add(i + 1)).store(word, Ordering::Relaxed);
                AtomicU32::from_ptr(base.add(i + 2)).store(word, Ordering::Relaxed);
                AtomicU32::from_ptr(base.add(i + 3)).store(word, Ordering::Relaxed);
                AtomicU32::from_ptr(base.add(i + 4)).store(word, Ordering::Relaxed);
                AtomicU32::from_ptr(base.add(i + 5)).store(word, Ordering::Relaxed);
                AtomicU32::from_ptr(base.add(i + 6)).store(word, Ordering::Relaxed);
                AtomicU32::from_ptr(base.add(i + 7)).store(word, Ordering::Relaxed);
            }
            i += 8;
        }
        while i < words {
            // SAFETY: aligned `AtomicU32` cell in bounds.
            unsafe {
                AtomicU32::from_ptr(base.add(i)).store(word, Ordering::Relaxed);
            }
            i += 1;
        }
        true
    }
}

/// Acquires a ref-counted scoped lease over `len` 4-byte-aligned bytes within one live APU heap block.
pub(super) fn heap_lease(apu: u32, len: usize) -> Option<HeapLease> {
    if (apu as usize | len) & 3 != 0 {
        note_lease_unaligned(apu as usize, len);
        return None;
    }
    let found = {
        let heap = lock(&HEAP);
        match heap.by_apu.range(..=apu).next_back() {
            None => Err(LeaseRefusal::Unmapped),
            Some((&start, &host)) => {
                let block = &heap.blocks[&host];
                let offset = (apu - start) as usize;
                if offset & 3 != 0 {
                    Err(LeaseRefusal::Unaligned { offset })
                } else if !heap_range_fits(block.size, offset, len) {
                    Err(if offset < block.size {
                        LeaseRefusal::OutOfBounds { offset, limit: block.size }
                    } else {
                        LeaseRefusal::Unmapped
                    })
                } else {
                    Ok(HeapLease {
                        backing: Arc::clone(&block.backing),
                        offset,
                        len,
                        generation: block.generation,
                    })
                }
            }
        }
    };
    match found {
        Ok(lease) => Some(lease),
        Err(LeaseRefusal::Unmapped) => {
            note_lease_unmapped(apu, len);
            None
        }
        Err(LeaseRefusal::Unaligned { offset }) => {
            note_lease_unaligned(offset, len);
            None
        }
        Err(LeaseRefusal::OutOfBounds { offset, limit }) => {
            note_lease_oob(offset, len, limit);
            None
        }
    }
}

/// Why `heap_lease` found no block range to lend, said once the heap lock is released.
enum LeaseRefusal {
    Unmapped,
    Unaligned { offset: usize },
    OutOfBounds { offset: usize, limit: usize },
}

pub extern "win64" fn ApuAlloc(
    out: *mut *mut c_void,
    apu: *mut u32,
    size: u32,
    align: u32,
    flags: u32,
) -> HRESULT {
    if out.is_null() || size == 0 || align < 4 || !align.is_power_of_two() {
        return E_INVALIDARG;
    }
    const NON_CACHED: u32 = 2;
    let (ptr, address) = match heap_alloc(size as usize, align as usize, flags & NON_CACHED != 0) {
        Ok(block) => block,
        Err(refusal) => {
            refusal.report();
            return E_OUTOFMEMORY;
        }
    };
    // SAFETY: checked non-null; optional out parameter checked below.
    unsafe {
        out.write(ptr.cast());
        if !apu.is_null() {
            apu.write(address);
        }
    }
    S_OK
}

/// `ApuHeapState`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ApuHeapState {
    pub bytes_free: u32,
    pub bytes_allocated: u32,
    pub bytes_lost: u32,
    pub largest_free_block: u32,
    pub allocations: u32,
}

/// `ApuHeapGetState(state out, APU_ALLOC_CACHED or _NONCACHED)`: what the
/// title allocated from that heap; free is what is left of the size it
/// created the heap with (nothing for a heap made by the first
/// allocation), lost what blocks were rounded up by.
// shortcut: blocks are separate host allocations, so the free space is one
// block, as large as all of it.
pub extern "win64" fn ApuHeapGetState(state: *mut ApuHeapState, flags: u32) -> HRESULT {
    const NOT_ALLOCATED: HRESULT = 0x8ACA_0002_u32 as i32;
    let non_cached = match flags {
        1 => false,
        2 => true,
        _ => return E_INVALIDARG,
    };
    if state.is_null() {
        return E_INVALIDARG;
    }
    let heap = lock(&HEAP);
    if !heap.created {
        return NOT_ALLOCATED;
    }
    let mut s = ApuHeapState::default();
    let mut used = 0u64;
    for block in heap.blocks.values().filter(|b| b.non_cached == non_cached) {
        s.allocations += 1;
        s.bytes_allocated = s.bytes_allocated.saturating_add(block.size as u32);
        s.bytes_lost = s.bytes_lost.saturating_add((block.backing.layout.size() - block.size) as u32);
        used += block.backing.layout.size() as u64;
    }
    s.bytes_free = u64::from(heap.sizes[usize::from(non_cached)]).saturating_sub(used) as u32;
    s.largest_free_block = s.bytes_free;
    // SAFETY: checked non-null.
    unsafe { state.write(s) };
    S_OK
}

pub extern "win64" fn ApuFree(ptr: *mut c_void) {
    heap_free(ptr.cast());
}

pub extern "win64" fn ApuMapVirtualAddress(ptr: *const c_void) -> u32 {
    heap_map(ptr as usize)
}

pub extern "win64" fn ApuIsVirtualAddressValid(ptr: *const c_void, align: u32) -> bool {
    let apu = heap_map(ptr as usize);
    apu != 0 && (align == 0 || apu.is_multiple_of(align))
}

