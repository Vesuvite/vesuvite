//! Memory whose CPU and card address are the title's (`HostBackend::create_fixed`), over the range lists get theirs from.

use std::sync::Arc;

use ash::vk;
use vesuvite_gpu_abi::{HostBackend, MemoryKind};
use vesuvite_gpu_vk::device::VkDevice;
use vesuvite_gpu_vk::instance::VkInstance;
use vesuvite_gpu_vk::memory::MemoryManager;
use vesuvite_gpu_vk::resource::ResourceStore;

use super::buffer_areas::placed_maps_off;
use super::card_case::{self, mapped_as};
use super::device_gate::{nothing_to_check, require_device};
use super::shared_ram::{only_llvmpipe, planted};
use super::{create_backend, shared_backend};
use super::graphics_heap::found_way_l;
use super::title_zero_copy::{copy_through_card, pattern_byte};

const LEN: usize = 16 << 20;
/// Bytes checked at each end of a range.
const ENDS: usize = 64 << 10;

/// An address range reserved and backed by nothing, as the front end reserves the title's.
struct Reserved(usize);

impl Reserved {
    fn new(at: usize) -> Self {
        let flags = libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_NORESERVE | libc::MAP_FIXED_NOREPLACE;
        let got = unsafe { libc::mmap(at as *mut _, LEN, libc::PROT_NONE, flags, -1, 0) };
        assert_eq!(got as usize, at, "the test's range is taken: {}", std::io::Error::last_os_error());
        Self(at)
    }
}

/// A buffer that holds its address, and no memory.
struct Holder {
    device: Arc<VkDevice>,
    buffer: vk::Buffer,
}

impl Drop for Holder {
    fn drop(&mut self) {
        // SAFETY: this device's buffer, which no work names.
        unsafe { self.device.raw.destroy_buffer(self.buffer, None) };
    }
}

impl Drop for Reserved {
    fn drop(&mut self) {
        unsafe { libc::munmap(self.0 as *mut _, LEN) };
    }
}

fn a_range_is_one_memory_for_both_sides(kind: MemoryKind, at: usize) {
    card_case::worker();
    let backend = shared_backend();
    card_case::watch_backend(backend);
    let _range = Reserved::new(at);
    for round in 0..2 {
        let made = backend.create_fixed(at as *mut u8, LEN as u64, kind).expect("create_fixed");
        assert_eq!(made.gpu_va, at as u64, "round {round}: the card address is the title's");
        assert_eq!(backend.buffer_gpu_address(made.buffer), at as u64);
        let title = unsafe { std::slice::from_raw_parts_mut(at as *mut u8, LEN) };
        for i in (0..ENDS).chain(LEN - ENDS..LEN) {
            title[i] = pattern_byte(i + round);
        }
        let seen = copy_through_card(backend, made.buffer, LEN as u64);
        for i in (0..ENDS).chain(LEN - ENDS..LEN) {
            assert_eq!(seen[i], pattern_byte(i + round), "round {round}, byte {i}: the card reads what the title wrote");
        }
        backend.release_fixed(made.buffer);
    }
}

#[test]
fn card_memory_at_the_titles_address_shows_the_card_what_the_cpu_writes() {
    if placed_maps_off() {
        return mapped_card_memory_is_refused(vesuvite_gpu::listmem::AT);
    }
    a_range_is_one_memory_for_both_sides(MemoryKind::CardMapped, vesuvite_gpu::listmem::AT);
}

/// By design with `VSV_PLACED_MAPS=off`: card memory cannot be mapped at an address, and is refused before anything is made. On a backend of its own, which ends here.
fn mapped_card_memory_is_refused(at: usize) {
    card_case::worker();
    // Declared first: the addresses stay reserved until everything else is gone.
    let _range = Reserved::new(at);
    // Kept: a panic asks it about the card. It is shut down and its instance destroyed below.
    let backend: &'static _ = Box::leak(Box::new(create_backend()));
    card_case::watch_backend(backend);
    println!("{}", card_case::on_the_named_card(backend.device_name(), &backend.driver()));
    assert!(backend.placed_arena_alignment().is_none(), "the switch is on and the device has placed maps");
    let before = backend.memory_stats().map(|s| s.imported_count);
    let error = backend.create_fixed(at as *mut u8, LEN as u64, MemoryKind::CardMapped).map(|_| ()).expect_err("no placed maps").to_string();
    assert!(error.contains("VK_EXT_map_memory_placed"), "{error}");
    assert_eq!(backend.memory_stats().map(|s| s.imported_count), before, "nothing was made");
    card_case::end(backend, &[(at as u64, LEN as u64)]);
    eprintln!("BY DESIGN with VSV_PLACED_MAPS=off: {error}");
}

#[test]
fn ram_at_the_titles_address_shows_the_card_what_the_cpu_writes() {
    a_range_is_one_memory_for_both_sides(MemoryKind::Shared, vesuvite_gpu::listmem::AT + LEN);
}

#[test]
fn the_later_segments_of_list_memory_can_all_be_at_the_titles_address_at_once() {
    let backend = shared_backend();
    let first = vesuvite_gpu::listmem::AT + 2 * LEN;
    let ranges: Vec<Reserved> = (first..vesuvite_gpu::listmem::AT + vesuvite_gpu::listmem::LEN).step_by(LEN).map(Reserved::new).collect();
    let made: Vec<_> = ranges.iter().map(|r| backend.create_fixed(r.0 as *mut u8, LEN as u64, MemoryKind::Shared).expect("create_fixed")).collect();
    let elsewhere = made.iter().zip(&ranges).filter(|(m, r)| m.gpu_va != r.0 as u64).count();
    for m in &made {
        backend.release_fixed(m.buffer);
    }
    assert_eq!((elsewhere, made.len()), (0, 14));
}

#[test]
fn a_refused_card_address_still_gives_memory_the_cpu_has_at_the_titles() {
    card_case::worker();
    // Before any Vulkan object: unwinding would destroy the device over its children.
    if !card_case::isolated() {
        return card_case::in_a_process_of_its_own("fixed_memory::a_refused_card_address_still_gives_memory_the_cpu_has_at_the_titles", placed_maps_off());
    }
    // Declared first: the addresses stay reserved until everything else is gone.
    let range = Reserved::new(vesuvite_gpu::listmem::AT + vesuvite_gpu::listmem::LEN);
    let Some(instance) = require_device(VkInstance::new(&[])) else { return };
    let device = VkDevice::new(instance, &[]).expect("VkDevice::new");
    let memory = Arc::new(MemoryManager::new(Arc::clone(&device)));
    let resources = Arc::new(ResourceStore::new(Arc::clone(&device), Arc::clone(&memory)));
    card_case::watch_device(&device);
    let raw = &device.raw;
    let driver = if device.instance.is_nvidia_proprietary { "NVIDIA proprietary" } else { "another driver" };
    println!("{}", card_case::on_the_named_card(&device.instance.device_name, driver));
    if !placed_maps_off() && found_way_l() {
        // RADV holds no address for a buffer without memory, and by way L never puts memory elsewhere: another owner's memory takes it, and ours is refused.
        let other = memory.create_fixed(&resources, range.0 as *mut u8, LEN as u64, MemoryKind::Card).expect("the other's memory");
        assert_eq!(other.gpu_va, range.0 as u64, "the address is not taken");
        let error = memory.create_fixed(&resources, range.0 as *mut u8, LEN as u64, MemoryKind::Shared).map(|_| ()).expect_err("the address is held").to_string();
        assert!(error.contains(&format!("{:#x}", range.0)), "{error}");
        assert!(mapped_as(range.0 as u64, LEN as u64, "---p"), "no pages were left behind");
        memory.release_fixed(&resources, other.buffer);
        let again = memory.create_fixed(&resources, range.0 as *mut u8, LEN as u64, MemoryKind::Shared).expect("made");
        assert_eq!(again.gpu_va, range.0 as u64, "free again, the address is given");
        memory.release_fixed(&resources, again.buffer);
        eprintln!("way L: {error}");
        return;
    }
    let mut ask = vk::BufferOpaqueCaptureAddressCreateInfo::default().opaque_capture_address(range.0 as u64);
    let info = vk::BufferCreateInfo::default()
        .size(LEN as u64)
        .flags(vk::BufferCreateFlags::DEVICE_ADDRESS_CAPTURE_REPLAY)
        .usage(vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS)
        .push_next(&mut ask);
    // A buffer holds its address from its creation on; it needs no memory for that.
    let holder = Holder { device: Arc::clone(&device), buffer: unsafe { raw.create_buffer(&info, None) }.expect("the address is free") };
    // Planted (`leftover`, llvmpipe alone).
    if planted().as_deref() == Some("leftover") {
        only_llvmpipe();
        panic!("planted: with the holder and the device alive");
    }
    if placed_maps_off() {
        // By design: shared RAM is at the title's address or an error, never elsewhere.
        assert!(memory.placed_arena_alignment().is_none(), "the switch is on and the device has placed maps");
        // llvmpipe puts imported RAM at its own address whatever another buffer holds.
        let shows = !device.instance.device_name.contains("llvmpipe");
        let error = shows.then(|| {
            let error = memory.create_fixed(&resources, range.0 as *mut u8, LEN as u64, MemoryKind::Shared).map(|_| ()).expect_err("the address is held");
            assert!(matches!(error, vesuvite_gpu_abi::BackendError::AddressRefused(_)), "{error:?}");
            assert!(mapped_as(range.0 as u64, LEN as u64, "---p"), "no pages were left behind");
            error
        });
        drop(holder);
        let again = memory.create_fixed(&resources, range.0 as *mut u8, LEN as u64, MemoryKind::Shared).expect("made");
        assert_eq!(again.gpu_va, range.0 as u64, "free again, the address is given");
        memory.release_fixed(&resources, again.buffer);
        card_case::pages_are_back(&[(range.0 as u64, LEN as u64)]);
        drop((resources, memory));
        card_case::end_device(device);
        match error {
            Some(error) => eprintln!("BY DESIGN with VSV_PLACED_MAPS=off: {error}"),
            None => nothing_to_check("this driver puts imported RAM at its own address whatever another buffer holds"),
        }
        return;
    }
    let made = memory.create_fixed(&resources, range.0 as *mut u8, LEN as u64, MemoryKind::Shared).expect("made at the driver's address");
    assert!(made.gpu_va != 0 && made.gpu_va != range.0 as u64, "the caller sees the refusal: {:#x}", made.gpu_va);
    let title = unsafe { std::slice::from_raw_parts_mut(range.0 as *mut u8, LEN) };
    (title[0], title[LEN - 1]) = (0x5a, 0xa5);
    assert_eq!((title[0], title[LEN - 1]), (0x5a, 0xa5), "the CPU has it at the title's address");
    memory.release_fixed(&resources, made.buffer);
    drop(holder);
    let again = memory.create_fixed(&resources, range.0 as *mut u8, LEN as u64, MemoryKind::Shared).expect("made");
    assert_eq!(again.gpu_va, range.0 as u64, "free again, the address is given");
    memory.release_fixed(&resources, again.buffer);
}
