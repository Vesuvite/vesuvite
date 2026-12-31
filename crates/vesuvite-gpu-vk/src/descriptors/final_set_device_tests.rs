//! The final set 0 on a device: its bytes against what the driver encodes. Nothing is submitted.

use super::*;
use crate::device_gate::nothing_to_check;

const SET_SLOTS: u32 = vesuvite_gpu_abi::FINAL_VIEW_SLOTS;
const AT: u32 = 300;

struct Rig {
    manager: DescriptorManager,
    resources: Arc<ResourceStore>,
    memory: Arc<MemoryManager>,
    set: DescHeapHandle,
}

impl Rig {
    /// In the order of the backend's start, so the graphics heap and the blocks get their places.
    fn new() -> Option<Self> {
        let device = require_device(VkInstance::new(&[]).and_then(|instance| VkDevice::new(instance, &[])))?;
        if device.plain_final_set {
            // Not a skip: what a plain set shows is read by shaders, in `cmd::records::tests::plain` and `::rays`.
            nothing_to_check("a plain set has no bytes to compare");
            return None;
        }
        let memory = Arc::new(MemoryManager::new(Arc::clone(&device)));
        let taken = memory.take_graphics_heap().expect("the heap");
        let bytes = block(&device, SET_SLOTS).expect("a layout");
        if bytes == 0 {
            skip(format!("no final set here: {:?}", short_of(&device, SET_SLOTS)));
            return None;
        }
        memory.take_mapped_blocks(bytes).expect("the blocks");
        if memory.memory_stats().mapped.refused != 0 {
            skip("other programs hold the card memory the CPU can map");
            return None;
        }
        let resources = Arc::new(ResourceStore::new(Arc::clone(&device), Arc::clone(&memory)));
        memory.publish_graphics_heap(&resources, taken);
        let manager = DescriptorManager::new(device, Arc::clone(&resources)).expect("a manager");
        let made = manager.create_final_set(&memory, SET_SLOTS).expect("the final set");
        assert_eq!(made.slots, SET_SLOTS);
        eprintln!("final set 0: {bytes} bytes of block, heap {:x?}", memory.graphics_heap());
        Some(Self { manager, resources, memory, set: made.heap })
    }

    fn final_set(&self) -> &FinalSet {
        self.manager.final_set.get().expect("made")
    }

    fn own(&self) -> &InBuffer {
        match &self.final_set().storage {
            Storage::InBuffer(own) => own,
            Storage::Plain(_) => panic!("the rig has a set in a buffer"),
        }
    }

    /// `slot` shows what the driver makes of `views`, and null in every other array.
    fn shows(&self, what: &str, slot: u32, views: &[(u32, Set0Src)]) {
        let own = self.own();
        for binding in VIEWS {
            let view = views.iter().find(|view| view.0 == binding);
            let made = view.map(|&(binding, src)| own.encoded(&self.manager.device, &Set0Write { binding, elem: slot, src }));
            let want = made.as_ref().map_or(own.arrays.null(binding), |made| made.bytes.as_slice());
            assert_eq!(own.arrays.read(binding, slot), want, "{what}: binding {binding}");
        }
        assert_eq!(own.arrays.lit(slot).len(), views.len(), "{what}: a view is not the null one");
    }
}

fn srv_buffer(format: DxgiFormat, first_element: u64, num_elements: u32, stride: u32, flags: u32) -> BufferSrvDesc {
    BufferSrvDesc { format, first_element, num_elements, structure_byte_stride: stride, flags, ..Default::default() }
}

/// A heap that is not the final set's has nothing behind it, in either form of the set: each write says so.
#[test]
fn a_write_into_another_heap_fails_and_is_counted() {
    let Some(device) = require_device(VkInstance::new(&[]).and_then(|instance| VkDevice::new(instance, &[]))) else { return };
    let memory = Arc::new(MemoryManager::new(Arc::clone(&device)));
    let resources = Arc::new(ResourceStore::new(Arc::clone(&device), memory));
    let m = DescriptorManager::new(device, resources).expect("a manager");
    let views = m.create_descriptor_heap(DescHeapKind::View, 1024).expect("a heap").0;
    let samplers = m.create_descriptor_heap(DescHeapKind::Sampler, 16).expect("a heap").0;
    let refused = ViewWrite::Failed(ViewFault::SlotOutOfRange);
    let before = OTHER_HEAP.get();
    assert_eq!(m.write_null_srv_checked(views, AT, 1, DxgiFormat::UNKNOWN), refused);
    assert_eq!(m.write_null_uav_checked(views, AT, 4, DxgiFormat::UNKNOWN), refused);
    assert_eq!(m.write_cbv_checked(views, AT, &CbvDesc { buffer_location: 0, size_in_bytes: 256 }), refused);
    assert_eq!(m.write_sampler_checked(samplers, 5, &fallback_sampler_desc()), refused);
    assert!(OTHER_HEAP.get() >= before + 4);
}

#[test]
fn a_view_has_the_bytes_of_its_descriptor_and_every_other_array_is_null() {
    let Some(rig) = Rig::new() else { return };
    let (m, r) = (&rig.manager, &rig.resources);
    let buffer = r.create_buffer(MemoryKind::Card, MemoryPool::Bind, 1 << 20, true, false).expect("buffer");
    let base = r.buffer_gpu_address(buffer);
    let desc = ResourceDesc {
        dimension: 3, alignment: 0, width: 64, height: 64, depth_or_array_size: 1, mip_levels: 3,
        format: DxgiFormat::R8G8B8A8_UNORM, sample_desc: SampleDesc { count: 1, quality: 0 }, layout: 0, flags: 4,
    };
    let image = r.create_image(MemoryPool::Textures, &desc, 0, &[], None).expect("image");
    let srv = ImageSrvDesc { format: desc.format, dimension: 4, mip_levels: 2, most_detailed_mip: 1, array_size: 1, component_mapping: ComponentMapping::default(), ..Default::default() };
    let uav = ImageUavDesc { format: desc.format, dimension: 4, array_size: 1, ..Default::default() };
    let format = vk::Format::R8G8B8A8_UNORM;
    let color = vk::ImageAspectFlags::COLOR;
    let two_d = vk::ImageViewType::TYPE_2D;
    // The bytes of an image's view name the view object: a sampled one has the title's mapping written out, not the identity.
    let as_read = crate::descriptors::helpers::decode_component_mapping(srv.component_mapping, color);
    let view = |mip, mips, usage, mapping| {
        let view = r.get_or_create_image_view_with_usage(image, two_d, format, color, mip, mips, 0, 1, mapping, usage).expect("a view");
        Set0Src::Image { view, image_id: Some(image) }
    };
    let bytes = |at: u64, range: u64| Set0Src::Buffer { buffer: vk::Buffer::null(), offset: 0, range, avail: range, addr: base + at };
    let texels = Set0Src::Texel { view: vk::BufferView::null(), of: None, addr: base + 256, range: 200, format: vk::Format::R32_UINT };
    let same = vk::ComponentMapping::default();
    let (sampled, first, storage) = (view(1, 2, vk::ImageUsageFlags::SAMPLED, as_read), view(0, 1, vk::ImageUsageFlags::SAMPLED, same), view(0, 1, vk::ImageUsageFlags::STORAGE, same));

    for _ in 0..2 {
        assert_eq!(m.write_srv_buffer(rig.set, AT, buffer, &srv_buffer(DxgiFormat::UNKNOWN, 4, 100, 64, 0)), ViewWrite::Written);
        rig.shows("structured", AT, &[(BIND_STORAGE_BUFFER, bytes(256, 6400))]);
        assert_eq!(m.write_srv_image(rig.set, AT, image, &srv), ViewWrite::Written);
        rig.shows("image", AT, &[(BIND_SAMPLED_IMAGE, sampled)]);
        assert_eq!(m.write_srv_buffer(rig.set, AT, buffer, &srv_buffer(DxgiFormat::R32_UINT, 64, 50, 0, 0)), ViewWrite::Written);
        rig.shows("typed", AT, &[(BIND_UNIFORM_TEXEL, texels), (BIND_STORAGE_BUFFER, bytes(256, 200))]);
        assert_eq!(m.write_uav_image(rig.set, AT, image, &uav), ViewWrite::Written);
        rig.shows("writable image", AT, &[(BIND_STORAGE_IMAGE, storage), (BIND_SAMPLED_IMAGE, first)]);
        assert_eq!(m.write_cbv_checked(rig.set, AT, &CbvDesc { buffer_location: base + 256, size_in_bytes: 512 }), ViewWrite::Written);
        rig.shows("constants", AT, &[(BIND_STORAGE_BUFFER, bytes(256, 512))]);
        assert_eq!(m.write_null_uav_checked(rig.set, AT, 4, desc.format), ViewWrite::Null);
        rig.shows("null", AT, &[]);
        assert_eq!(m.write_srv_image(rig.set, AT, image, &srv), ViewWrite::Written);
        for (at, len) in [(0u64, 4096u64), (256, 256), (512, 60)] {
            assert_eq!(m.write_final_buffer(AT, base + at, len), ViewWrite::Written);
            rig.shows("raw", AT, &[(BIND_STORAGE_BUFFER, bytes(at, len))]);
            assert_eq!((m.final_buffer_is(AT, base + at, len), m.final_buffer_is(AT, base + at + 1024, len)), (Some(true), Some(false)));
            assert_eq!(m.write_final_buffer_later(AT + 1, base + at, len), ViewWrite::Written);
            assert_eq!((m.send_final_buffers(Writers::Caller), m.send_final_buffers(Writers::All)), (1, 0));
            rig.shows("the same later", AT + 1, &[(BIND_STORAGE_BUFFER, bytes(at, len))]);
        }
        m.clear_final_slots(&[AT]);
        rig.shows("cleared", AT, &[]);
    }
    assert_eq!(m.write_final_buffer(AT, 0, 64), ViewWrite::Null);
}

/// A top level with nothing in it, never built: its descriptor is its address. Nothing runs.
#[test]
fn a_ray_structure_has_the_bytes_of_its_descriptor_and_every_other_array_is_null() {
    let Some(rig) = Rig::new() else { return };
    let (m, r) = (&rig.manager, &rig.resources);
    let Some(ext) = m.device.ext_accel_struct.as_ref() else {
        return skip("the device has no ray structures");
    };
    let backing = r.create_buffer(MemoryKind::Card, MemoryPool::RayTracing, 64 << 10, true, true).expect("buffer");
    let made = [0, 32 << 10].map(|offset| {
        let info = vk::AccelerationStructureCreateInfoKHR::default()
            .buffer(r.get_buffer(backing).expect("made").buffer)
            .offset(offset)
            .size(16 << 10)
            .ty(vk::AccelerationStructureTypeKHR::TOP_LEVEL);
        // SAFETY: the buffer is made for structures and outlives them.
        let handle = unsafe { ext.create_acceleration_structure(&info, None) }.expect("a structure");
        let address = unsafe { ext.get_acceleration_structure_device_address(&vk::AccelerationStructureDeviceAddressInfoKHR::default().acceleration_structure(handle)) };
        m.register_tlas_handle(address, handle);
        (handle, address)
    });
    let has_null = |slots| { let (w, len) = m.final_null_writes(true, slots); w[..len].iter().any(|w| w.binding == BIND_TLAS) };
    assert_eq!([0, SET_SLOTS].map(has_null), [false, true], "by the slots asked for, not by today's");
    let last = SET_SLOTS - 1;
    for (slot, (handle, addr)) in [(AT, made[0]), (AT, made[1]), (last, made[0])] {
        assert!(m.write_srv_accel_struct(rig.set, slot, addr));
        rig.shows("ray structure", slot, &[(BIND_TLAS, Set0Src::Accel { handle, addr })]);
    }
    let read = |slot| rig.own().arrays.read(BIND_TLAS, slot);
    assert_ne!(read(AT), read(last), "each its own");
    assert!(!m.write_srv_accel_struct(rig.set, AT, 0xdead_0000), "no structure is known there");
    rig.shows("not found", AT, &[]);
    m.clear_final_slots(&[last]);
    rig.shows("cleared", last, &[]);
    for (handle, _) in made {
        // SAFETY: nothing ran, and no slot names it.
        unsafe { ext.destroy_acceleration_structure(handle, None) };
    }
}

#[test]
fn samplers_slots_out_of_reach_copies_and_a_second_set() {
    let Some(rig) = Rig::new() else { return };
    let m = &rig.manager;
    let arrays = &rig.final_set().arrays();
    let point = SamplerDesc { filter: 0, ..fallback_sampler_desc() };
    assert_eq!(m.write_sampler_checked(rig.set, 5, &point), ViewWrite::Written);
    let src = Set0Src::Sampler(m.get_or_create_sampler(&point).expect("made before"));
    let encoded = rig.own().encoded(&m.device, &Set0Write { binding: BIND_SAMPLER_HEAP, elem: 5, src });
    assert_eq!(arrays.read(BIND_SAMPLER_HEAP, 5), encoded.bytes.as_slice());
    assert_ne!(arrays.read(BIND_SAMPLER_HEAP, 5), arrays.read(BIND_SAMPLER_HEAP, 4), "the others keep the fallback");
    assert_eq!(arrays.read(BIND_SAMPLER_HEAP, 0), arrays.read(BIND_SAMPLER_HEAP, 2047));

    let caps = m.device.desc_buffer.as_ref().expect("checked by the rig");
    let (at, size) = (unsafe { caps.ext.get_descriptor_set_layout_binding_offset(rig.final_set().layout, BIND_WINDOWS) }, caps.sizes.uniform_buffer);
    // SAFETY: the windows lie in the region and nothing writes them.
    let windows = unsafe { std::slice::from_raw_parts(arrays.region.add(at as usize), WINDOWS as usize * size) }.to_vec();
    let shown = (0..WINDOWS).filter(|&i| window(i, rig.memory.graphics_heap()).is_some()).count();
    let distinct = windows.chunks_exact(size).collect::<std::collections::HashSet<_>>().len();
    eprintln!("{shown} uniform windows show the heap");
    assert_eq!(distinct, shown + usize::from(shown < WINDOWS as usize), "every window its own place, the rest one null");

    let bad = BAD_SLOT.get();
    for slot in [0, 1, SET_SLOTS, u32::MAX] {
        assert_eq!(m.write_final_buffer(slot, 0x2100_0000, 64), ViewWrite::Failed(ViewFault::SlotOutOfRange));
    }
    m.clear_final_slots(&[SET_SLOTS]);
    assert!(BAD_SLOT.get() >= bad + 5);
    assert!([0, 1, SET_SLOTS - 1].iter().all(|&s| arrays.lit(s).is_empty()), "null from the first to the last slot");
    assert!(matches!(m.create_final_set(&rig.memory, SET_SLOTS), Err(BackendError::InvalidArgument(_))));
}

/// Median and best ns of one `step`, over batches of 500 so that a lost core shows in few of them.
fn ns_each(mut step: impl FnMut(u32)) -> (u128, u128) {
    let mut took: Vec<_> = (0..200u32).map(|batch| {
        let start = std::time::Instant::now();
        (batch * 500..(batch + 1) * 500).for_each(&mut step);
        start.elapsed().as_nanos() / 500
    }).collect();
    took.sort_unstable();
    (took[100], took[0])
}

#[test]
#[ignore = "timing; that profile leaves this crate unoptimized: CARGO_PROFILE_GPU_TEST_OPT_LEVEL=2 CARGO_PROFILE_GPU_TEST_DEBUG_ASSERTIONS=false, -- --ignored --nocapture"]
fn what_one_buffer_costs() {
    let Some(rig) = Rig::new() else { return };
    let (m, arrays) = (&rig.manager, &rig.final_set().arrays());
    let encode = |i: u32| {
        let src = storage_at(0x2100_0000 + u64::from(i) * 64, 256, m.device.max_storage_buffer_range).expect("memory");
        rig.own().encoded(&m.device, &Set0Write { binding: BIND_STORAGE_BUFFER, elem: 64 + i, src })
    };
    let write = |i: u32| assert_eq!(m.write_final_buffer(64 + i, 0x2100_0000 + u64::from(i) * 64, 256), ViewWrite::Written);
    let later = |i: u32| {
        let _ = m.write_final_buffer_later(64 + i, 0x2100_0000 + u64::from(i) * 64, 256);
        if i % 64 == 63 {
            m.send_final_buffers(Writers::Caller);
        }
    };
    let locked = std::sync::atomic::AtomicU64::new(0);
    let was_image = |i: u32| {
        arrays.shown.store(64 + i as usize, SlotMask::SAMPLED_IMAGE);
        write(i);
    };
    let bytes = encode(0);
    let lines = [
        ("the whole write, slots in turn", ns_each(write)),
        ("the whole write, slots far apart", ns_each(|i| write(i * 40_503 % 200_000))),
        ("the whole write later, slots in turn", ns_each(later)),
        ("the whole write later, slots far apart", ns_each(|i| later(i * 40_503 % 200_000))),
        ("the whole write, over an image", ns_each(was_image)),
        ("the driver's encoding", ns_each(|i| { std::hint::black_box(encode(i)); })),
        ("copy without a fence", ns_each(|i| arrays.put(BIND_STORAGE_BUFFER, 64 + i, bytes.bytes.as_slice()))),
        ("copy and fence", ns_each(|i| { arrays.put(BIND_STORAGE_BUFFER, 64 + i, bytes.bytes.as_slice()); store_fence(); })),
        ("copy and a locked add", ns_each(|i| { arrays.put(BIND_STORAGE_BUFFER, 64 + i, bytes.bytes.as_slice()); locked.fetch_add(1, Ordering::SeqCst); })),
        ("fence alone", ns_each(|_| store_fence())),
    ];
    for (what, (median, best)) in lines {
        eprintln!("{what}: {median} ns, best {best} ns");
    }
}

/// No block was taken for it, as with other programs in the card's memory or `VSV_NO_FINAL_SET_BLOCK=1`: it would lie in RAM.
#[test]
fn a_set_without_its_block_is_refused_and_leaves_nothing() {
    let Some(device) = require_device(VkInstance::new(&[]).and_then(|instance| VkDevice::new(instance, &[]))) else { return };
    let memory = Arc::new(MemoryManager::new(Arc::clone(&device)));
    let taken = memory.take_graphics_heap().expect("the heap");
    if device.plain_final_set {
        return nothing_to_check("a plain set takes no block");
    }
    if block(&device, SET_SLOTS).expect("a layout") == 0 {
        return skip(format!("no final set here: {:?}", short_of(&device, SET_SLOTS)));
    }
    memory.take_mapped_blocks(0).expect("the other blocks");
    let resources = Arc::new(ResourceStore::new(Arc::clone(&device), Arc::clone(&memory)));
    memory.publish_graphics_heap(&resources, taken);
    let manager = DescriptorManager::new(device, Arc::clone(&resources)).expect("a manager");
    let refused = manager.create_final_set(&memory, SET_SLOTS).map(|_| ()).expect_err("it lies in RAM").to_string();
    assert!(refused.contains(ONLY_RAM), "{refused}");
    assert!(manager.final_set.get().is_none());
}
