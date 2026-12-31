//! On lavapipe, which maps nothing at a chosen address either. It puts every import at the RAM's own address, so an address that fits proves nothing there.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use vesuvite_gpu_abi::address_map::LIST_MEMORY;
use vesuvite_gpu_abi::{HostBackend, QueueKind};

use super::*;
use crate::device_gate::{nothing_to_check, require_device};
use crate::instance::{VkInstance, WindowSurfaceDesc};
use crate::vk_backend::VulkanBackend;

const LEN: usize = 2 << 20;

/// What the system has at an address.
#[derive(Debug, PartialEq, Eq)]
enum There {
    Nothing,
    Reserved,
    Pages,
}

#[cfg(unix)]
mod sys {
    use super::{LEN, There};

    pub fn reserve(at: usize) {
        let flags = libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_NORESERVE | libc::MAP_FIXED_NOREPLACE;
        let got = unsafe { libc::mmap(at as *mut _, LEN, libc::PROT_NONE, flags, -1, 0) };
        assert_eq!(got as usize, at, "the test's range is taken: {}", std::io::Error::last_os_error());
    }

    pub fn free(at: usize) {
        unsafe { libc::munmap(at as *mut _, LEN) };
    }

    pub fn there(at: usize) -> There {
        let maps = std::fs::read_to_string("/proc/self/maps").unwrap();
        for line in maps.lines() {
            let (range, rest) = line.split_once(' ').unwrap();
            let (start, end) = range.split_once('-').unwrap();
            let [start, end] = [start, end].map(|n| usize::from_str_radix(n, 16).unwrap());
            if (start..end).contains(&at) {
                return if rest.starts_with("rw") { There::Pages } else { There::Reserved };
            }
        }
        There::Nothing
    }
}

#[cfg(windows)]
mod sys {
    use super::{LEN, There};
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_FREE, MEM_RELEASE, MEM_RESERVE, MEMORY_BASIC_INFORMATION, PAGE_NOACCESS, VirtualAlloc, VirtualFree, VirtualQuery};

    pub fn reserve(at: usize) {
        let got = unsafe { VirtualAlloc(at as *const _, LEN, MEM_RESERVE, PAGE_NOACCESS) };
        assert_eq!(got as usize, at, "the test's range is taken: {}", std::io::Error::last_os_error());
    }

    pub fn free(at: usize) {
        unsafe { VirtualFree(at as *mut _, 0, MEM_RELEASE) };
    }

    pub fn there(at: usize) -> There {
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        let size = std::mem::size_of_val(&info);
        assert_eq!(unsafe { VirtualQuery(at as *const _, &mut info, size) }, size);
        match info.State {
            MEM_COMMIT => There::Pages,
            MEM_FREE => There::Nothing,
            _ => There::Reserved,
        }
    }
}

/// A range of list memory's reserved, as the front end reserves the title's; another one for each.
struct Range(usize);

impl Range {
    fn new() -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let at = LIST_MEMORY.at + NEXT.fetch_add(1, Relaxed) * LEN as u64;
        assert!(LIST_MEMORY.holds(at, LEN as u64), "the tests' ranges are used up");
        sys::reserve(at as usize);
        Self(at as usize)
    }

    fn ptr(&self) -> *mut u8 {
        self.0 as *mut u8
    }

    /// Its first and its last page.
    fn there(&self) -> [There; 2] {
        [self.0, self.0 + LEN - 1].map(sys::there)
    }

    fn bytes(&self) -> &mut [u8] {
        assert_eq!(self.there(), PAGES);
        unsafe { std::slice::from_raw_parts_mut(self.ptr(), LEN) }
    }
}

const PAGES: [There; 2] = [There::Pages, There::Pages];
const RESERVED: [There; 2] = [There::Reserved, There::Reserved];

impl Drop for Range {
    fn drop(&mut self) {
        sys::free(self.0);
    }
}

struct Rig {
    device: Arc<VkDevice>,
    memory: Arc<MemoryManager>,
    resources: ResourceStore,
    /// What the store took for itself.
    at_first: (usize, [u64; 2]),
}

/// A device that has given no memory yet.
fn bare() -> Option<(Arc<VkDevice>, Arc<MemoryManager>)> {
    let device = VkDevice::new(require_device(VkInstance::new(&[]))?, &[]).expect("VkDevice::new");
    if device.ext_external_memory_host.is_none() {
        crate::device_gate::skip("no VK_EXT_external_memory_host");
        return None;
    }
    let memory = Arc::new(MemoryManager::new(device.clone()));
    Some((device, memory))
}

impl Rig {
    fn new() -> Option<Self> {
        let (device, memory) = bare()?;
        let resources = ResourceStore::new(device.clone(), memory.clone());
        let at_first = device.first_card.rest();
        Some(Self { device, memory, resources, at_first })
    }

    /// No memory object of the test's is left.
    fn all_freed(&self) -> bool {
        self.device.first_card.rest() == self.at_first
    }

    fn make(&self, range: &Range) -> BackendResult<ImportedRange> {
        self.memory.create_shared(&self.resources, range.ptr(), LEN as u64, MemoryKind::Shared, MemoryPool::Copies)
    }
}

fn copied(backend: &VulkanBackend, to: BufferId, from: BufferId) {
    let cmd = backend.create_cmd_list(QueueKind::Graphics, true).expect("a list");
    let fence = backend.create_fence(0).expect("a fence");
    backend.cmd_copy_buffer_region(cmd, to, 0, from, 0, LEN as u64);
    backend.close_cmd_list(cmd).expect("closed");
    backend.queue_submit(QueueKind::Graphics, &[cmd], &[], &[(fence, 1)]).expect("submitted");
    assert!(backend.fence_wait_cpu(fence, 1, 10_000_000_000).expect("waited"), "the device did not answer in 10 s");
    backend.destroy_fence(fence);
    backend.destroy_cmd_list(cmd);
}

/// A backend that maps nothing at a chosen address, as this way is for.
fn backend_without_placed_maps() -> Option<VulkanBackend> {
    let backend = require_device(VulkanBackend::new(WindowSurfaceDesc::Headless))?;
    if backend.placed_arena_alignment().is_some() {
        nothing_to_check("this driver maps memory at chosen addresses");
        return None;
    }
    Some(backend)
}

#[test]
fn without_placed_maps_ram_is_one_memory_for_both_sides() {
    let Some(backend) = backend_without_placed_maps() else { return };
    let range = Range::new();
    let byte = |i: usize, round: usize| (i * 31 + (i >> 12) + round * 7 + 1) as u8;
    for round in 0..2 {
        let made = backend.create_fixed(range.ptr(), LEN as u64, MemoryKind::Shared).expect("create_fixed");
        assert_eq!((made.gpu_va, made.len), (range.0 as u64, LEN as u64));
        assert_eq!(backend.buffer_mapped_ptr(made.buffer), Some(range.ptr()));
        assert_eq!(backend.memory_stats().map(|s| (s.imported_count, s.imported_bytes)), Some((1, LEN as u64)));
        assert!(range.bytes().iter().all(|&b| b == 0), "round {round}: new pages are zero");

        range.bytes().iter_mut().enumerate().for_each(|(i, b)| *b = byte(i, round));
        let card = backend.create_buffer(MemoryKind::Card, MemoryPool::Copies, LEN as u64, false, false).expect("card memory");
        copied(&backend, card, made.buffer);
        range.bytes().fill(0xEE);
        copied(&backend, made.buffer, card);
        let wrong = range.bytes().iter().enumerate().filter(|&(i, &b)| b != byte(i, round)).count();
        assert_eq!(wrong, 0, "round {round}: the card read what the CPU wrote, and the CPU reads what the card wrote");

        backend.destroy_buffer(card);
        backend.release_fixed(made.buffer);
        assert_eq!(range.there(), RESERVED, "round {round}");
        assert_eq!(backend.memory_stats().map(|s| s.imported_count), Some(0));
    }
}

#[test]
fn without_placed_maps_mapped_card_memory_is_refused_before_anything_is_made() {
    let Some(backend) = backend_without_placed_maps() else { return };
    let range = Range::new();
    let before = backend.ram_taken().map(|t| t.begun);
    let error = backend.create_fixed(range.ptr(), LEN as u64, MemoryKind::CardMapped).map(|_| ()).expect_err("refused").to_string();
    assert!(error.contains("VK_EXT_map_memory_placed"), "{error}");
    assert_eq!((range.there(), backend.ram_taken().map(|t| t.begun)), (RESERVED, before));
}

#[test]
fn a_shutdown_gives_the_pages_back() {
    let Some(backend) = backend_without_placed_maps() else { return };
    let range = Range::new();
    backend.create_fixed(range.ptr(), LEN as u64, MemoryKind::Shared).expect("create_fixed");
    assert_eq!(range.there(), PAGES);
    backend.shutdown();
    assert_eq!(range.there(), RESERVED);
}

#[test]
fn the_pages_of_a_buffer_whose_end_is_deferred_stay_and_their_range_is_refused_until_then() {
    let Some(rig) = Rig::new() else { return };
    let range = Range::new();
    let made = rig.make(&range).expect("made");
    range.bytes()[LEN - 1] = 0x5a;
    rig.resources.zero_first(made.buffer);
    let batch = rig.resources.drain_pending_inits().expect("a batch that uses the buffer");
    rig.memory.release_fixed(&rig.resources, made.buffer);
    assert_eq!(range.bytes()[LEN - 1], 0x5a, "the batch may still use them");
    let error = rig.make(&range).map(|_| ()).expect_err("its pages are another memory's").to_string();
    assert!(error.contains("not freed"), "{error}");
    assert_eq!(range.bytes()[LEN - 1], 0x5a, "the refusal left them alone");

    rig.resources.cancel_init_batch(batch.token);
    assert_eq!(range.there(), RESERVED);
    let again = rig.make(&range).expect("the same address again");
    assert_eq!(range.bytes()[LEN - 1], 0);
    rig.memory.release_fixed(&rig.resources, again.buffer);
    assert_eq!((range.there(), rig.all_freed()), (RESERVED, true));
}

#[test]
fn a_failure_after_the_commit_gives_the_pages_back() {
    let Some(rig) = Rig::new() else { return };
    let range = Range::new();
    let made = rig.memory.shared_parts(range.ptr(), LEN as u64, |_, pages| {
        assert_eq!(range.there(), PAGES, "committed by now");
        drop(pages);
        Err(vk::Result::ERROR_OUT_OF_DEVICE_MEMORY)
    });
    assert!(matches!(made.map(|_| ()), Err(BackendError::OutOfMemory(_))));
    assert_eq!((range.there(), rig.all_freed()), (RESERVED, true));

    let made = rig.make(&range).expect("the range is as good as new");
    rig.memory.release_fixed(&rig.resources, made.buffer);
}

#[test]
fn only_a_refused_address_is_told_as_one() {
    let at = LIST_MEMORY.at as *mut u8;
    let told = |error| at_err(error, "vkCreateBuffer(shared RAM)", at);
    assert!(matches!(told(vk::Result::ERROR_INVALID_OPAQUE_CAPTURE_ADDRESS), BackendError::AddressRefused(why) if why.contains(&format!("{at:p}"))));
    assert!(matches!(told(vk::Result::ERROR_OUT_OF_DEVICE_MEMORY), BackendError::OutOfMemory(_)));
    assert!(matches!(told(vk::Result::ERROR_INVALID_EXTERNAL_HANDLE), BackendError::Driver { .. }));
}

#[test]
fn a_buffer_at_another_address_is_an_error_that_names_both_and_leaves_nothing() {
    let Some(rig) = Rig::new() else { return };
    if rig.device.has_capture_replay {
        return nothing_to_check("this driver gives the address asked for whatever RAM lies under it");
    }
    let (range, other) = (Range::new(), Range::new());
    let made = rig.memory.shared_parts(range.ptr(), LEN as u64, |info, pages| {
        let others = Pages::commit(other.0, LEN).expect("pages");
        let mut import = vk::ImportMemoryHostPointerInfoEXT::default().handle_type(HOST_POINTER).host_pointer(other.ptr().cast());
        let mut flags = vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
        let info = vk::MemoryAllocateInfo::default().allocation_size(info.allocation_size).memory_type_index(info.memory_type_index).push_next(&mut import).push_next(&mut flags);
        rig.device.allocate_over(&info, None, Box::new((pages, others)))
    });
    let error = made.map(|_| ()).expect_err("it lies elsewhere");
    assert!(matches!(error, BackendError::AddressRefused(_)), "{error:?}");
    let error = error.to_string();
    assert!([&range, &other].iter().all(|r| error.contains(&format!("{:#x}", r.0))), "{error}");
    assert_eq!((range.there(), other.there(), rig.all_freed()), (RESERVED, RESERVED, true));
}

#[test]
fn a_try_takes_nobodys_place_and_leaves_nothing() {
    let Some((device, memory)) = bare() else { return };
    let range = Range::new();
    let first = || device.first_card.user().map(str::to_owned);
    let before = (first(), device.first_card.rest());
    memory.takes_shared_ram(range.ptr(), LEN as u64).expect("RAM can be shared here");
    assert_eq!(((first(), device.first_card.rest()), range.there()), (before.clone(), RESERVED));
    let error = memory.takes_shared_ram((range.0 + 4096) as *mut u8, LEN as u64).expect_err("not on 64 KiB");
    assert!(error.contains("64 KiB"), "{error}");

    let real = memory.shared_parts(range.ptr(), LEN as u64, |info, pages| device.allocate_over(info, Some("a real user"), Box::new(pages))).expect("made");
    memory.end_shared(real.buffer, real.memory);
    if before.0.is_some() || first().is_none() {
        return nothing_to_check("on this device RAM would not be noted as card memory, try or not");
    }
    assert!(first().is_some_and(|user| user.starts_with("a real user")), "{:?}", first());
}

#[test]
fn a_range_nobody_reserved_gets_no_pages_and_can_be_tried_again() {
    let range = Range::new();
    sys::free(range.0);
    assert!(Pages::commit(range.0, LEN).is_err());
    assert_eq!(range.there(), [There::Nothing, There::Nothing]);
    sys::reserve(range.0);
    let pages = Pages::commit(range.0, LEN).expect("reserved now");
    assert!(Pages::commit(range.0 + LEN / 2, LEN / 2).is_err(), "a part of it is taken too");
    assert_eq!(range.there(), PAGES);
    drop(pages);
    assert_eq!(range.there(), RESERVED);
}
