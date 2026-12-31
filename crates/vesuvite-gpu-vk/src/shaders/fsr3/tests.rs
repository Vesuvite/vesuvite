use std::cell::Cell;

use vesuvite_gpu_abi::{BarrierLayout, HostBackend, ImageId, MemoryKind, MemoryPool, PlacedSubresourceFootprint, QueueKind, ResourceDesc, SubresourceFootprint, TextureCopyLocation};

use super::*;
use crate::VulkanBackend;
use crate::cmd::guest::Guest;
use crate::device_gate::require_device;
use crate::instance::{VkInstance, WindowSurfaceDesc};

fn sig(value: u64) -> Signal {
    (FenceHandle::from_parts(1, 1), value)
}

/// A card that is done with everything up to `reached`.
fn done_to(reached: u64) -> impl FnMut(Signal) -> bool {
    move |(_, value)| value <= reached
}

#[test]
fn a_slot_is_free_only_once_released_and_done() {
    let mut ring = RingLeases::new(1);
    assert_eq!(ring.take_released(10, &mut done_to(0)), Some(0));
    assert_eq!(ring.take_released(11, &mut done_to(9)), None, "recorded, not submitted");
    ring.submitted(10, sig(1));
    assert_eq!(ring.take_released(11, &mut done_to(0)), None, "it runs");
    assert_eq!(ring.take_released(11, &mut done_to(1)), None, "finished, not released");

    // Admitted to run again: the lease still names the old fence, which is reached, until the submission has gone out.
    assert_eq!(ring.take_released(11, &mut done_to(1)), None, "admitted again, its new fence not noted yet");
    ring.submitted(10, sig(2));
    assert_eq!(ring.take_released(11, &mut done_to(1)), None, "it runs again");
    ring.released(10);
    assert_eq!(ring.take_released(11, &mut done_to(1)), None, "released, and it still runs");
    assert_eq!(ring.take_released(11, &mut done_to(2)), Some(0), "released and done");
    assert_eq!(ring.slots[0].owner, 11);
}

#[test]
fn the_other_rings_still_take_from_a_finished_recording() {
    let mut ring = RingLeases::new(1);
    ring.take_released(10, &mut done_to(0)).expect("free");
    ring.submitted(10, sig(1));
    let mut revoked = Vec::new();
    assert_eq!(ring.take(11, 1, &mut done_to(1), &mut revoked), Some(vec![0]), "the step FSR must not go");
    assert_eq!(revoked, [10]);
}

#[test]
fn a_slot_given_back_is_free_and_the_others_stay() {
    let mut ring = RingLeases::new(3);
    let [a, b, c] = [10, 10, 11].map(|owner| ring.take_released(owner, &mut done_to(0)).expect("free"));
    ring.give_back(10, &[c]);
    assert_eq!(ring.slots[c as usize].owner, 11, "not the owner's to give");
    ring.give_back(10, &[b]);
    assert_eq!(ring.by_cb[&10], [a]);
    assert_eq!(ring.take_released(12, &mut done_to(0)), Some(b), "free with no fence to wait for");
    ring.give_back(10, &[a]);
    assert!(!ring.by_cb.contains_key(&10), "nothing left of a recording that holds no slot");
    ring.give_back(10, &[a]);
    assert_eq!(ring.slots.iter().map(|s| s.owner).collect::<Vec<_>>(), [0, 12, 11]);
}

fn small_rings() -> [Mutex<RingLeases>; Module::COUNT] {
    std::array::from_fn(|_| Mutex::new(RingLeases::new(1)))
}

fn owners(rings: &[Mutex<RingLeases>]) -> Vec<u64> {
    rings.iter().map(|ring| ring.lock().unwrap().slots[0].owner).collect()
}

#[test]
fn a_frame_gets_a_slot_of_every_ring_or_of_none() {
    for sharpen in [false, true] {
        let modules = Module::of_frame(sharpen);
        for &short in modules {
            let rings = small_rings();
            rings[short as usize].lock().unwrap().take_released(7, &mut done_to(0)).expect("free");
            let before = owners(&rings);
            let refused = lease_each(modules, |m| &rings[m as usize], 10, &mut done_to(0)).err();
            assert_eq!(refused, Some(short), "the module without a set is named");
            assert_eq!(owners(&rings), before, "{short} has none: the others are back");
            assert!(rings.iter().all(|ring| !ring.lock().unwrap().by_cb.contains_key(&10)));
        }
        let rings = small_rings();
        let of_frame: Vec<u64> = Module::ALL.iter().map(|m| if modules.contains(m) { 10 } else { 0 }).collect();
        drop(lease_each(modules, |m| &rings[m as usize], 10, &mut done_to(0)).ok().expect("all are free"));
        assert_eq!(owners(&rings), [0; Module::COUNT], "dropped before its work began");
        let kept = lease_each(modules, |m| &rings[m as usize], 10, &mut done_to(0)).ok().expect("free again");
        kept.into_iter().flatten().for_each(|lease| assert_eq!(lease.keep(), 0));
        assert_eq!(owners(&rings), of_frame, "handed over, they stay with the recording");
    }
}

#[test]
fn what_making_gave_is_kept_an_error_with_its_reason() {
    let calls = Cell::new(0);
    let cell = OnceLock::new();
    let refuse = || -> BackendResult<u32> {
        calls.set(calls.get() + 1);
        Err(BackendError::Unsupported(format!("reason {}", calls.get())))
    };
    for _ in 0..3 {
        assert_eq!(made_once(&cell, refuse), Err(BackendError::Unsupported("reason 1".into())));
    }
    assert_eq!(calls.get(), 1);
    let cell = OnceLock::new();
    let first = made_once(&cell, || Ok(5)).expect("made");
    assert!(std::ptr::eq(first, made_once(&cell, || panic!("made twice")).expect("kept")));
}

#[test]
fn a_program_that_is_pushed_nothing_names_no_range() {
    let push = vk::PushConstantRange::default().stage_flags(vk::ShaderStageFlags::COMPUTE);
    assert!(ObjectInterface { sets: &[], push }.push_ranges().is_empty());
    let four = push.size(4);
    let some = ObjectInterface { sets: &[], push: four };
    assert_eq!(some.push_ranges().iter().map(|r| (r.offset, r.size)).collect::<Vec<_>>(), [(0, 4)]);
}

#[test]
fn the_table_is_in_order_and_its_constants_fit() {
    for (i, module) in Module::ALL.into_iter().enumerate() {
        assert_eq!(module as usize, i, "{module}");
        assert!(module.bindings().is_sorted_by(|a, b| a.0 < b.0), "{module}");
        for &(_, kind, name) in module.bindings() {
            let Kind::Constants { at, len } = kind else { continue };
            assert!(at.is_multiple_of(256) && at + len <= CONSTANTS_BYTES && len <= 256, "{module}: {name}");
        }
    }
    let used: HashSet<_> = [false, true].into_iter().flat_map(Module::of_frame).map(|m| m.name()).collect();
    assert_eq!(used.len(), Module::COUNT);
}

fn backend() -> Option<VulkanBackend> {
    require_device(VulkanBackend::new(WindowSurfaceDesc::Headless))
}

fn validation_is_silent(instance: &VkInstance) {
    let said: Vec<_> = instance.take_debug_messages().into_iter().filter(|m| ["VUID-", "SYNC-HAZARD", "were lost"].iter().any(|bad| m.contains(bad))).collect();
    eprintln!("validation {}: {} messages", if instance.validation_active() { "on" } else { "OFF" }, said.len());
    assert!(said.is_empty(), "{said:#?}");
}

/// The backend's own, which an open list leads to.
fn shaders_of(backend: &VulkanBackend, cmd: vesuvite_gpu_abi::CmdListHandle) -> &InternalShaders {
    let shaders = backend.cmd_manager().with_guest(cmd, QueueKind::Graphics, |scope| Ok(std::ptr::from_ref(scope.shaders()))).expect("an open list");
    // SAFETY: the backend holds them until its end.
    unsafe { &*shaders }
}

fn resources(backend: &VulkanBackend) -> Arc<ResourceStore> {
    backend.test_device().live_va.get().and_then(std::sync::Weak::upgrade).expect("the backend's own")
}

struct Nobody;

impl Guest for Nobody {
    fn never_ran(&self) {}
}

/// Slots of FSR's rings that a recording holds, by module.
fn held(programs: &Fsr3Programs) -> Vec<usize> {
    programs.rings().map(|ring| ring.leases.lock().unwrap().slots.iter().filter(|s| s.owner != 0).count()).collect()
}

#[test]
fn programs_are_made_at_the_first_use_and_freed_at_the_shutdown() {
    let Some(backend) = backend() else { return };
    let instance = Arc::clone(&backend.test_device().instance);
    let cmd = backend.create_cmd_list(QueueKind::Graphics, true).expect("a list");
    let shaders = shaders_of(&backend, cmd);
    backend.close_cmd_list(cmd).expect("closed");
    backend.queue_submit(QueueKind::Graphics, &[cmd], &[], &[]).expect("submitted");
    backend.wait_idle();
    assert!(shaders.fsr3.get().is_none(), "a run without FSR makes nothing");
    assert_eq!(shaders.rings().count(), 4);
    assert!(shaders.lease_fsr3_frame(1, false).is_err(), "nor does a lease make them");
    assert!(shaders.fsr3.get().is_none());

    let programs = shaders.fsr3().expect("the software driver takes all nine");
    assert!(std::ptr::eq(programs, shaders.fsr3().expect("kept")));
    assert_eq!(programs.passes.len(), Module::COUNT);
    assert!(programs.passes.iter().all(|p| !p.program.is_null() && p.ring.sets.len() == SETS as usize));
    assert_eq!(shaders.rings().count(), 4 + Module::COUNT, "submissions and releases reach them");
    backend.shutdown();
    assert!(shaders.fsr3().is_err(), "none after the shutdown");
    backend.shutdown();
    drop(backend);
    validation_is_silent(&instance);
}

#[test]
fn a_backend_without_fsr_makes_none_at_its_shutdown_or_after_it() {
    let Some(backend) = backend() else { return };
    let cmd = backend.create_cmd_list(QueueKind::Graphics, true).expect("a list");
    let shaders = shaders_of(&backend, cmd);
    backend.shutdown();
    assert!(shaders.fsr3().is_err());
    assert!(shaders.fsr3_if_made().is_none());
}

/// A picture for every name of every module, 128x64.
fn pictures(backend: &VulkanBackend) -> HashMap<&'static str, (ImageId, vk::ImageView)> {
    use vesuvite_gpu_abi::DxgiFormat as F;
    let mut pictures = HashMap::new();
    for &(_, kind, name) in Module::ALL.iter().flat_map(|m| m.bindings()) {
        let format = match kind {
            Kind::Constants { .. } | Kind::Sampler => continue,
            Kind::Sampled | Kind::Output => F::R16G16B16A16_FLOAT,
            Kind::SampledUint => F::R32_UINT,
            Kind::Storage(wanted) => {
                let all = [F::R8_UNORM, F::R8G8B8A8_UNORM, F::R16_FLOAT, F::R16G16_FLOAT, F::R16G16B16A16_FLOAT, F::R32_FLOAT, F::R32G32B32A32_FLOAT, F::R32_UINT];
                all.into_iter().find(|&f| dxgi_to_vk_format(f, false) == wanted).expect("a format of the table")
            }
        };
        pictures.entry(name).or_insert_with(|| {
            let desc = ResourceDesc { dimension: 3, width: 128, height: 64, depth_or_array_size: 1, mip_levels: 1, format, flags: 0x4, ..ResourceDesc::default() };
            let id = backend.create_image(MemoryPool::Sharpen, &desc, BarrierLayout::COMMON.0, &[], None).expect("a picture");
            let view = resources(backend)
                .get_or_create_image_view(id, vk::ImageViewType::TYPE_2D, dxgi_to_vk_format(format, false), vk::ImageAspectFlags::COLOR, 0, 1, 0, 1, vk::ComponentMapping::default())
                .expect("a view");
            (id, view)
        });
    }
    pictures
}

/// The title's picture can be larger than the output in it, and groups are rounded up.
#[test]
fn nothing_is_written_to_the_titles_picture_outside_the_output() {
    let Some(backend) = backend() else { return };
    let mgr = backend.cmd_manager();
    let pictures = pictures(&backend);
    let (output, _) = pictures["rw_upscaled_output"];
    let image = resources(&backend).get_image(output).expect("live").image;
    let constants = backend.create_buffer(MemoryKind::Card, MemoryPool::Sharpen, CONSTANTS_BYTES, false, false).expect("a buffer");
    let buffer = resources(&backend).get_buffer(constants).expect("live").buffer;
    let back = backend.create_buffer(MemoryKind::ReadBack, MemoryPool::ReadBack, 1024 * 64, false, false).expect("a buffer");
    let done = backend.create_fence(0).expect("a fence");
    let transfer_and_compute = vk::PipelineStageFlags2::ALL_TRANSFER | vk::PipelineStageFlags2::COMPUTE_SHADER;
    let all = vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE;
    let between = [vk::MemoryBarrier2::default().src_stage_mask(transfer_and_compute).src_access_mask(all).dst_stage_mask(transfer_and_compute).dst_access_mask(all)];
    let between = vk::DependencyInfo::default().memory_barriers(&between);
    let range = vk::ImageSubresourceRange { aspect_mask: vk::ImageAspectFlags::COLOR, base_mip_level: 0, level_count: 1, base_array_layer: 0, layer_count: 1 };

    let cases: [(bool, Module, [u32; 3], [i32; 2]); 4] = [
        (false, Module::Accumulate, [13, 7, 1], [100, 50]),
        (false, Module::Accumulate, [16, 8, 1], [128, 64]),
        (true, Module::Rcas, [7, 4, 1], [100, 50]),
        (true, Module::Rcas, [8, 4, 1], [128, 64]),
    ];
    for (run, (sharpen, module, groups, [width, height])) in (1u64..).zip(cases) {
        let cmd = backend.create_cmd_list(QueueKind::Graphics, true).expect("a list");
        shaders_of(&backend, cmd).fsr3().expect("made ahead of the scope");
        mgr.with_guest(cmd, QueueKind::Graphics, |scope| {
            let sets = scope.shaders().lease_fsr3_frame(scope.lease_owner(), sharpen)?;
            sets.write(buffer, |_, name| Some(pictures[name].1))?;
            let mut work = scope.begin("FSR upscaling", Arc::new(Nobody));
            let sets = sets.hand_over(&work);
            work.barrier(BarrierSite::Enhanced, &between);
            let mut main = [0u8; CONSTANTS_BYTES as usize];
            // Render size, output size and their maxima, each beside the frame before's.
            let sizes = [128, 64, 128, 64, width, height, width, height, 128, 64, 128, 64];
            main.as_chunks_mut::<4>().0.iter_mut().zip(sizes).for_each(|(word, size): (_, i32)| *word = size.to_le_bytes());
            work.update_buffer(buffer, 0, &main);
            work.clear(image, range, vk::ClearColorValue { float32: [0.25; 4] });
            work.barrier(BarrierSite::Enhanced, &between);
            sets.run_pass(&mut work, module, groups);
            work.barrier(BarrierSite::Enhanced, &between);
            Ok(())
        })
        .expect("recorded");
        let footprint = SubresourceFootprint { format: vesuvite_gpu_abi::DxgiFormat::R16G16B16A16_FLOAT, width: 128, height: 64, depth: 1, row_pitch: 1024 };
        let to = TextureCopyLocation::PlacedFootprint { buffer: back, footprint: PlacedSubresourceFootprint { offset: 0, footprint } };
        backend.cmd_copy_texture_region(cmd, &to, [0; 3], &TextureCopyLocation::SubresourceIndex { image: output, subresource: 0 }, None);
        backend.close_cmd_list(cmd).expect("closed");
        backend.queue_submit(QueueKind::Graphics, &[cmd], &[], &[(done, run)]).expect("submitted");
        assert!(backend.fence_wait_cpu(done, run, 60_000_000_000).expect("a wait"));
        // SAFETY: mapped, 64 rows of 1024 bytes, and the card is done with it.
        let read = unsafe { std::slice::from_raw_parts(backend.buffer_mapped_ptr(back).expect("mapped").cast::<[u16; 4]>(), 128 * 64) };
        const CLEARED: [u16; 4] = [0x3400; 4];
        const ONE: u16 = 0x3C00;
        let written = read.iter().filter(|texel| texel[3] == ONE).count();
        assert_eq!(written, (width * height) as usize, "{module}: texels written of a {width}x{height} output");
        for (i, texel) in read.iter().enumerate() {
            let (x, y) = ((i % 128) as i32, (i / 128) as i32);
            let inside = x < width && y < height;
            assert!(if inside { texel[3] == ONE } else { *texel == CLEARED }, "{module}: {texel:x?} at {x}, {y} of a {width}x{height} output");
        }
        backend.wait_idle();
        backend.destroy_cmd_list(cmd);
    }
    validation_is_silent(&backend.test_device().instance);
    pictures.into_values().for_each(|(id, _)| backend.destroy_image(id));
    [constants, back].into_iter().for_each(|b| backend.destroy_buffer(b));
    backend.destroy_fence(done);
}

/// Whether the frames are right is not asked here: only that layouts, sets, programs and barriers fit together.
#[test]
fn a_frame_of_all_passes_runs_and_its_sets_come_back() {
    let Some(backend) = backend() else { return };
    let mgr = backend.cmd_manager();
    let pictures = pictures(&backend);
    let constants = backend.create_buffer(MemoryKind::Card, MemoryPool::Sharpen, CONSTANTS_BYTES, false, false).expect("a buffer");
    let buffer = resources(&backend).get_buffer(constants).expect("live").buffer;
    let cmd = backend.create_cmd_list(QueueKind::Graphics, true).expect("a list");
    let shaders = shaders_of(&backend, cmd);
    let programs = shaders.fsr3().expect("made ahead of the scope");

    let refused = mgr.with_guest(cmd, QueueKind::Graphics, |scope| {
        let sets = scope.shaders().lease_fsr3_frame(scope.lease_owner(), true)?;
        assert_eq!(held(programs).iter().sum::<usize>(), 8);
        sets.write(buffer, |_, name| (name != "r_rcas_input").then(|| pictures[name].1))
    });
    assert_eq!(refused, Err(BackendError::InvalidArgument("FSR: no picture for r_rcas_input of rcas".into())));
    assert_eq!(held(programs), [0; Module::COUNT], "a refused frame holds nothing");

    let full = &programs.passes[Module::LumaInstability as usize].ring.leases;
    let others: Vec<_> = (0..SETS).map(|_| Lease::take(full, 7, &mut |_| true).expect("free")).collect();
    let refused = mgr.with_guest(cmd, QueueKind::Graphics, |scope| scope.shaders().lease_fsr3_frame(scope.lease_owner(), false).map(|_| ()));
    assert!(refused.is_err_and(|e| e.to_string().contains("luma_instability")));
    drop(others);
    assert_eq!(held(programs), [0; Module::COUNT]);

    for sharpen in [false, true] {
        mgr.with_guest(cmd, QueueKind::Graphics, |scope| {
            let sets = scope.shaders().lease_fsr3_frame(scope.lease_owner(), sharpen)?;
            sets.write(buffer, |_, name| Some(pictures[name].1))?;
            let mut work = scope.begin("FSR upscaling", Arc::new(Nobody));
            let sets = sets.hand_over(&work);
            Place::Start.record(&mut work, BarrierSite::Enhanced);
            let sizes: Vec<u8> = [128i32, 64].iter().flat_map(|n| n.to_le_bytes()).collect();
            work.update_buffer(buffer, 0, &[0; CONSTANTS_BYTES as usize]);
            let same = vk::MemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::ALL_TRANSFER)
                .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::ALL_TRANSFER)
                .dst_access_mask(vk::AccessFlags2::TRANSFER_WRITE);
            work.barrier(BarrierSite::Enhanced, &vk::DependencyInfo::default().memory_barriers(&[same]));
            work.update_buffer(buffer, 0, &sizes);
            Place::Cleared.record(&mut work, BarrierSite::Enhanced);
            for (i, &module) in Module::of_frame(sharpen).iter().enumerate() {
                if i > 0 {
                    Place::Passes.record(&mut work, BarrierSite::Enhanced);
                }
                sets.run_pass(&mut work, module, [1, 1, 1]);
            }
            Ok(())
        })
        .expect("recorded");
    }
    let two_frames = [2, 2, 2, 2, 2, 2, 1, 1, 1];
    assert_eq!(held(programs), two_frames);
    backend.close_cmd_list(cmd).expect("closed");
    let done = backend.create_fence(0).expect("a fence");
    backend.queue_submit(QueueKind::Graphics, &[cmd], &[], &[(done, 1)]).expect("submitted");
    assert!(backend.fence_wait_cpu(done, 1, 60_000_000_000).expect("a wait"));
    assert_eq!(held(programs), two_frames, "finished, not released");
    backend.open_cmd_list(cmd).expect("open");
    assert_eq!(held(programs), [0; Module::COUNT], "released");
    backend.wait_idle();
    backend.destroy_cmd_list(cmd);
    validation_is_silent(&backend.test_device().instance);
    pictures.into_values().for_each(|(id, _)| backend.destroy_image(id));
    backend.destroy_buffer(constants);
    backend.destroy_fence(done);
}
