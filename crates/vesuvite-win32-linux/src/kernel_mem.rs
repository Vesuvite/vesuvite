use std::collections::BTreeMap;
use std::ffi::{CString, c_void};
use std::ptr;
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicI64, AtomicU8, AtomicU32, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, LazyLock, Mutex, RwLock};

use vesuvite_core::{FaultCounter, FaultKind};
use vesuvite_loader::linux::teb::set_last_error;

use crate::handles;

pub const PAGE_SIZE: usize = 4096;
pub const ALLOC_GRANULARITY: usize = 65536;

pub const MEM_COMMIT: u32 = 0x0000_1000;
pub const MEM_RESERVE: u32 = 0x0000_2000;
pub const MEM_REPLACE_PLACEHOLDER: u32 = 0x0000_4000;
pub const MEM_RESERVE_PLACEHOLDER: u32 = 0x0004_0000;
pub const MEM_RESET: u32 = 0x0008_0000;
pub const MEM_RESET_UNDO: u32 = 0x0100_0000;
pub const MEM_DECOMMIT: u32 = 0x0000_4000;
pub const MEM_RELEASE: u32 = 0x0000_8000;
pub const MEM_FREE: u32 = 0x0001_0000;
pub const MEM_PRIVATE: u32 = 0x0002_0000;
pub const MEM_MAPPED: u32 = 0x0004_0000;
pub const MEM_IMAGE: u32 = 0x0100_0000;
pub const MEM_PRESERVE_PLACEHOLDER: u32 = 0x0000_0002;

pub const PAGE_NOACCESS: u32 = 0x01;
pub const PAGE_READONLY: u32 = 0x02;
pub const PAGE_READWRITE: u32 = 0x04;
pub const PAGE_WRITECOPY: u32 = 0x08;
pub const PAGE_EXECUTE: u32 = 0x10;
pub const PAGE_EXECUTE_READ: u32 = 0x20;
pub const PAGE_EXECUTE_READWRITE: u32 = 0x40;
pub const PAGE_EXECUTE_WRITECOPY: u32 = 0x80;
pub const PAGE_GUARD: u32 = 0x100;

const HEAP_ZERO_MEMORY: u32 = 0x0000_0008;
const GMEM_ZEROINIT: u32 = 0x0040;
const LMEM_ZEROINIT: u32 = 0x0040;
const FILE_MAP_COPY: u32 = 0x0001;
const FILE_MAP_WRITE: u32 = 0x0002;
const FILE_MAP_READ: u32 = 0x0004;
const FILE_MAP_EXECUTE: u32 = 0x0020;
const MEM_EXTENDED_PARAM_ADDR_REQ: u64 = 1;
const USER_VA_LIMIT: usize = 0x0000_7FFF_FFFF_0000;
const PROCESS_HEAP_HANDLE: usize = 0x4845_4150_0000_0001;
const HEAP_HEADER_SIZE: usize = 16;

const ERROR_INVALID_HANDLE: u32 = 6;
const ERROR_NOT_ENOUGH_MEMORY: u32 = 8;
const ERROR_INVALID_PARAMETER: u32 = 87;
const ERROR_INVALID_ADDRESS: u32 = 487;

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct MemoryBasicInformation {
    pub base_address: usize,
    pub allocation_base: usize,
    pub allocation_protect: u32,
    pub partition_id: u16,
    pub _pad0: u16,
    pub region_size: usize,
    pub state: u32,
    pub protect: u32,
    pub mem_type: u32,
    pub _pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct MemExtendedParameter {
    pub type_and_reserved: u64,
    pub value: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct MemAddressRequirements {
    pub lowest_starting_address: usize,
    pub highest_ending_address: usize,
    pub alignment: usize,
}

#[repr(C, align(16))]
pub struct SListHeader {
    pub alignment: u64,
    pub region: u64,
}

#[repr(C)]
pub struct SListEntry {
    pub next: *mut SListEntry,
}

#[derive(Clone)]
struct VmaEntry {
    base: usize,
    len: usize,
    state: u32,
    mem_type: u32,
    protect: u32,
    alloc_base: usize,
    alloc_protect: u32,
}

struct MemfdSection {
    fd: libc::c_int,
    size: usize,
}

impl Drop for MemfdSection {
    fn drop(&mut self) {
        if self.fd >= 0 {
            unsafe {
                libc::close(self.fd);
            }
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum PendingKind {
    Decommit,
    Release,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Phase {
    Retiring,
    Retired,
}

#[derive(Clone, Debug)]
struct Pending {
    end: usize,
    generation: u64,
    kind: PendingKind,
    phase: Phase,
    take_ran: Arc<AtomicBool>,
}

struct VmaBook {
    table: BTreeMap<usize, VmaEntry>,
    pending: BTreeMap<usize, Pending>,
    next_gen: u64,
}

impl VmaBook {
    fn new() -> Self {
        Self {
            table: BTreeMap::new(),
            pending: BTreeMap::new(),
            next_gen: 1,
        }
    }

    fn alloc_gen(&mut self) -> u64 {
        let generation = self.next_gen;
        self.next_gen = self.next_gen.wrapping_add(1).max(1);
        generation
    }
}

impl std::ops::Deref for VmaBook {
    type Target = BTreeMap<usize, VmaEntry>;

    fn deref(&self) -> &Self::Target {
        &self.table
    }
}

impl std::ops::DerefMut for VmaBook {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.table
    }
}

static VMA_TABLE: LazyLock<RwLock<VmaBook>> = LazyLock::new(|| RwLock::new(VmaBook::new()));
static RETIRE_EPOCH: (Mutex<u64>, Condvar) = (Mutex::new(0), Condvar::new());

static COMMIT_UNBOOKED: FaultCounter = FaultCounter::new(FaultKind::Fault, "vmem", "commit_unbooked")
    .what("VirtualAlloc MEM_COMMIT on unbooked or non-private range");
static PROTECT_UNBOOKED: FaultCounter = FaultCounter::new(FaultKind::Fault, "vmem", "protect_unbooked")
    .what("VirtualProtect on a range the book does not hold wholly committed");
static MADVISE_FAILED: FaultCounter = FaultCounter::new(FaultKind::Fault, "vmem", "madvise_failed")
    .what("madvise refused to discard pages");
static TRIM_UNMAP_FAILED: FaultCounter = FaultCounter::new(FaultKind::Fault, "vmem", "trim_unmap_failed")
    .what("munmap of an alignment trim or an undone mapping failed");
static GUARD_SLOTS_FULL: FaultCounter = FaultCounter::new(FaultKind::Fault, "vmem", "guard_slots_full")
    .what("PAGE_GUARD refused: every guard-page slot is in use");
static RETIRE_UNWOUND: FaultCounter = FaultCounter::new(FaultKind::Fault, "vmem", "retire_unwound")
    .what("a Retirement was dropped while a panic unwound");
static MEM_RESET_UNDO_REFUSED: FaultCounter =
    FaultCounter::new(FaultKind::Fault, "vmem", "mem_reset_undo_refused")
        .what("MEM_RESET_UNDO refused: MEM_RESET discards pages at once");
static TAKE_PAGES_FAILED: FaultCounter = FaultCounter::new(FaultKind::Fault, "vmem", "take_pages_failed")
    .what("the system refused to take decommitted or released pages; they stay pending");
static RELEASE_PENDING_COLLISION: FaultCounter =
    FaultCounter::new(FaultKind::Fault, "vmem", "release_pending_collision")
        .what("a pending decommit or release met a pending Release");

/// Counts one hit and says whether this one should be logged.
fn count_fault(counter: &'static FaultCounter) -> bool {
    vesuvite_core::should_warn_pow2(counter.hit())
}

static GUARD_HOOK_ONCE: std::sync::Once = std::sync::Once::new();
static NEXT_HEAP_HANDLE: AtomicUsize = AtomicUsize::new(PROCESS_HEAP_HANDLE + 16);
static SLIST_LOCKS: LazyLock<[Mutex<()>; 64]> =
    LazyLock::new(|| std::array::from_fn(|_| Mutex::new(())));

const MAX_GUARD_PAGES: usize = 256;

const GUARD_EMPTY: u8 = 0;
const GUARD_ARMED: u8 = 1;
const GUARD_FIRING: u8 = 2;
const GUARD_UPDATING: u8 = 3;

/// `page` and `restore_prot` change only while `state` is `GUARD_UPDATING` (a writer under the `VMA_TABLE` write guard) or `GUARD_FIRING` (the fault handler).
struct GuardSlot {
    state: AtomicU8,
    page: AtomicUsize,
    restore_prot: AtomicU32,
}

static GUARD_PAGES: [GuardSlot; MAX_GUARD_PAGES] = [const {
    GuardSlot {
        state: AtomicU8::new(GUARD_EMPTY),
        page: AtomicUsize::new(0),
        restore_prot: AtomicU32::new(0),
    }
}; MAX_GUARD_PAGES];

mod vma;
pub use vma::*;
mod vmem;
pub use vmem::*;
mod win_virtual;
pub use win_virtual::*;
mod mapping;
pub use mapping::*;
mod heap;
pub use heap::*;

pub fn resolve(name: &str) -> Option<usize> {
    match name {
        "VirtualAlloc" | "VirtualAllocFromApp" => Some(VirtualAlloc as *const () as usize),
        "VirtualAllocEx" => Some(VirtualAllocEx as *const () as usize),
        "VirtualAlloc2" => Some(VirtualAlloc2 as *const () as usize),
        "VirtualFree" => Some(VirtualFree as *const () as usize),
        "VirtualFreeEx" => Some(VirtualFreeEx as *const () as usize),
        "VirtualProtect" | "VirtualProtectFromApp" => Some(VirtualProtect as *const () as usize),
        "VirtualProtectEx" => Some(VirtualProtectEx as *const () as usize),
        "VirtualQuery" => Some(VirtualQuery as *const () as usize),
        "VirtualQueryEx" => Some(VirtualQueryEx as *const () as usize),
        "VirtualLock" => Some(VirtualLock as *const () as usize),
        "VirtualUnlock" => Some(VirtualUnlock as *const () as usize),
        "FlushInstructionCache" => Some(FlushInstructionCache as *const () as usize),
        "CreateFileMappingW" => Some(CreateFileMappingW as *const () as usize),
        "CreateFileMappingA" => Some(CreateFileMappingA as *const () as usize),
        "MapViewOfFile" => Some(MapViewOfFile as *const () as usize),
        "MapViewOfFileEx" => Some(MapViewOfFileEx as *const () as usize),
        "MapViewOfFile3" => Some(MapViewOfFile3 as *const () as usize),
        "UnmapViewOfFile" => Some(UnmapViewOfFile as *const () as usize),
        "UnmapViewOfFile2" => Some(UnmapViewOfFile2 as *const () as usize),
        "UnmapViewOfFileEx" => Some(UnmapViewOfFileEx as *const () as usize),
        "FlushViewOfFile" => Some(FlushViewOfFile as *const () as usize),
        "GetProcessHeap" => Some(GetProcessHeap as *const () as usize),
        "HeapCreate" => Some(HeapCreate as *const () as usize),
        "HeapDestroy" => Some(HeapDestroy as *const () as usize),
        "HeapAlloc" => Some(HeapAlloc as *const () as usize),
        "HeapReAlloc" => Some(HeapReAlloc as *const () as usize),
        "HeapFree" => Some(HeapFree as *const () as usize),
        "HeapSize" => Some(HeapSize as *const () as usize),
        "HeapValidate" => Some(HeapValidate as *const () as usize),
        "HeapCompact" => Some(HeapCompact as *const () as usize),
        "HeapSetInformation" => Some(HeapSetInformation as *const () as usize),
        "GlobalAlloc" => Some(GlobalAlloc as *const () as usize),
        "GlobalReAlloc" => Some(GlobalReAlloc as *const () as usize),
        "GlobalFree" => Some(GlobalFree as *const () as usize),
        "GlobalLock" => Some(GlobalLock as *const () as usize),
        "GlobalUnlock" => Some(GlobalUnlock as *const () as usize),
        "GlobalSize" => Some(GlobalSize as *const () as usize),
        "LocalAlloc" => Some(LocalAlloc as *const () as usize),
        "LocalReAlloc" => Some(LocalReAlloc as *const () as usize),
        "LocalFree" => Some(LocalFree as *const () as usize),
        "LocalLock" => Some(LocalLock as *const () as usize),
        "LocalUnlock" => Some(LocalUnlock as *const () as usize),
        "LocalSize" => Some(LocalSize as *const () as usize),
        "InitializeSListHead" => Some(InitializeSListHead as *const () as usize),
        "InterlockedFlushSList" => Some(InterlockedFlushSList as *const () as usize),
        "InterlockedPopEntrySList" => Some(InterlockedPopEntrySList as *const () as usize),
        "InterlockedPushEntrySList" => Some(InterlockedPushEntrySList as *const () as usize),
        "InterlockedPushListSListEx" => Some(InterlockedPushListSListEx as *const () as usize),
        "QueryDepthSList" => Some(QueryDepthSList as *const () as usize),
        "InterlockedIncrement" => Some(InterlockedIncrement as *const () as usize),
        "InterlockedDecrement" => Some(InterlockedDecrement as *const () as usize),
        "InterlockedExchange" => Some(InterlockedExchange as *const () as usize),
        "InterlockedExchangeAdd" => Some(InterlockedExchangeAdd as *const () as usize),
        "InterlockedCompareExchange" => Some(InterlockedCompareExchange as *const () as usize),
        "InterlockedIncrement64" => Some(InterlockedIncrement64 as *const () as usize),
        "InterlockedDecrement64" => Some(InterlockedDecrement64 as *const () as usize),
        "InterlockedExchange64" => Some(InterlockedExchange64 as *const () as usize),
        "InterlockedExchangeAdd64" => Some(InterlockedExchangeAdd64 as *const () as usize),
        "InterlockedCompareExchange64" => Some(InterlockedCompareExchange64 as *const () as usize),
        "InterlockedExchangePointer" => Some(InterlockedExchangePointer as *const () as usize),
        "InterlockedCompareExchangePointer" => {
            Some(InterlockedCompareExchangePointer as *const () as usize)
        }
        _ => None,
    }
}
