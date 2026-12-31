use ash::vk::{self, Handle as _};
use vesuvite_gpu_abi::{BarrierAccess, BarrierSync, QueueKind, ResourceState};

use super::lifecycle::{eds3_updates, signal_in_flight};
use super::rendering::{
    BarrierDomain, LazyBarrierState, PushImageStatus, Scope, aliasing_masks, scope_covers,
    src_access_covers_stage_writes, stages_overlap,
};
use super::state::{Set0BindPlan, descriptor_buffers, other_bind_point_after_plan, set0_bind_plan};
use crate::device::Eds3Caps;
use crate::device_gate::{require_device, skip};
use crate::pipeline::DynamicGraphicsState;
use super::{
    DescBufferBinding, Set0Bind, is_maintenance8_depth_color_compatible, legacy_state_to_vk, legacy_uav_masks,
    map_access, map_enhanced_src, map_sync, mask_for_queue, mask_for_queue_kind,
    parse_indirect_direct_env, post_image_copy_barrier, post_image_copy_barrier_for_queue,
    query_reader_masks, queue_gpu_stages, sanitize_access_for_stage, src_write_access_only,
};

fn m8_both_ways(
    ds: vk::Format,
    ds_aspect: vk::ImageAspectFlags,
    color: vk::Format,
    expected: bool,
) {
    let c = vk::ImageAspectFlags::COLOR;
    assert_eq!(
        is_maintenance8_depth_color_compatible(ds, color, ds_aspect, c),
        expected,
        "{ds:?}/{ds_aspect:?} -> {color:?}"
    );
    assert_eq!(
        is_maintenance8_depth_color_compatible(color, ds, c, ds_aspect),
        expected,
        "{color:?} -> {ds:?}/{ds_aspect:?}"
    );
}

#[test]
fn legacy_uav_masks_cover_buffer_transition_readers() {
    for has_accel in [false, true] {
        let (src_stage, src_access, dst_stage, dst_access) = legacy_uav_masks(has_accel);
        for bit in [
            vk::AccessFlags2::INDEX_READ,
            vk::AccessFlags2::VERTEX_ATTRIBUTE_READ,
            vk::AccessFlags2::INDIRECT_COMMAND_READ,
            vk::AccessFlags2::TRANSFER_READ,
            vk::AccessFlags2::TRANSFER_WRITE,
            vk::AccessFlags2::SHADER_READ,
            vk::AccessFlags2::SHADER_WRITE,
        ] {
            assert!(dst_access.contains(bit), "dst_access missing {bit:?}");
        }
        assert!(src_access.contains(vk::AccessFlags2::SHADER_WRITE | vk::AccessFlags2::TRANSFER_WRITE));
        assert!(dst_stage.contains(vk::PipelineStageFlags2::DRAW_INDIRECT));
        let as_build = vk::PipelineStageFlags2::ACCELERATION_STRUCTURE_BUILD_KHR;
        let as_read = vk::AccessFlags2::ACCELERATION_STRUCTURE_READ_KHR;
        let as_write = vk::AccessFlags2::ACCELERATION_STRUCTURE_WRITE_KHR;
        assert_eq!(src_stage.contains(as_build), has_accel);
        assert_eq!(dst_stage.contains(as_build), has_accel);
        assert_eq!(src_access.contains(as_write), has_accel);
        assert_eq!(dst_access.contains(as_read), has_accel);
        assert_eq!(dst_access.contains(as_write), has_accel);
        assert!(!src_access.contains(as_read));
    }
}

#[test]
fn readback_copy_before_maps_to_all_commands_then_copy() {
    assert_eq!(
        map_sync(BarrierSync::ALL.0, true, true),
        vk::PipelineStageFlags2::ALL_COMMANDS
    );
    assert_eq!(
        map_sync(BarrierSync::COPY.0, true, true),
        vk::PipelineStageFlags2::COPY
    );
    assert_eq!(
        map_access(BarrierAccess::COMMON.0, BarrierSync::ALL.0, true),
        vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE
    );
}

#[test]
fn indirect_argument_barriers_cover_draw_indirect_and_compute() {
    let sync = map_sync(BarrierSync::EXECUTE_INDIRECT.0, true, true);
    assert!(sync.contains(vk::PipelineStageFlags2::DRAW_INDIRECT));
    assert!(sync.contains(vk::PipelineStageFlags2::COMPUTE_SHADER));

    let access = map_access(
        BarrierAccess::INDIRECT_ARGUMENT.0,
        BarrierSync::EXECUTE_INDIRECT.0,
        true,
    );
    assert!(access.contains(vk::AccessFlags2::INDIRECT_COMMAND_READ));
    assert!(access.contains(vk::AccessFlags2::SHADER_READ));

    let (leg_stage, leg_access, _) =
        legacy_state_to_vk(ResourceState::INDIRECT_ARGUMENT.0, false, true, true);
    assert!(leg_stage.contains(vk::PipelineStageFlags2::DRAW_INDIRECT));
    assert!(leg_stage.contains(vk::PipelineStageFlags2::COMPUTE_SHADER));
    assert!(leg_access.contains(vk::AccessFlags2::INDIRECT_COMMAND_READ));
    assert!(leg_access.contains(vk::AccessFlags2::SHADER_READ));
}

#[test]
fn mask_for_queue_strips_non_transfer_stages_on_copy_queue() {
    let forbidden = vk::PipelineStageFlags2::ALL_GRAPHICS
        | vk::PipelineStageFlags2::COMPUTE_SHADER
        | vk::PipelineStageFlags2::DRAW_INDIRECT
        | vk::PipelineStageFlags2::VERTEX_SHADER
        | vk::PipelineStageFlags2::FRAGMENT_SHADER
        | vk::PipelineStageFlags2::RESOLVE
        | vk::PipelineStageFlags2::ACCELERATION_STRUCTURE_BUILD_KHR;
    let forbidden_access = vk::AccessFlags2::SHADER_READ
        | vk::AccessFlags2::SHADER_WRITE
        | vk::AccessFlags2::INDIRECT_COMMAND_READ
        | vk::AccessFlags2::COLOR_ATTACHMENT_WRITE;

    let (s, a) = mask_for_queue(forbidden, forbidden_access, true);
    assert_eq!(s, vk::PipelineStageFlags2::TRANSFER);
    assert_eq!(a, vk::AccessFlags2::NONE);

    let (s2, a2) = mask_for_queue(
        forbidden | vk::PipelineStageFlags2::COPY,
        forbidden_access | vk::AccessFlags2::TRANSFER_WRITE,
        true,
    );
    assert_eq!(s2, vk::PipelineStageFlags2::COPY);
    assert_eq!(a2, vk::AccessFlags2::TRANSFER_WRITE);

    let (s3, a3) = mask_for_queue(
        vk::PipelineStageFlags2::NONE,
        vk::AccessFlags2::TRANSFER_WRITE,
        true,
    );
    assert_eq!(s3, vk::PipelineStageFlags2::NONE);
    assert_eq!(a3, vk::AccessFlags2::NONE);

    let (s4, a4) = mask_for_queue(forbidden, forbidden_access, false);
    assert_eq!(s4, forbidden);
    assert_eq!(a4, forbidden_access);
}

#[test]
fn parse_indirect_direct_env_respects_defaults_and_falsy_values() {
    assert!(parse_indirect_direct_env(None));
    assert!(parse_indirect_direct_env(Some("")));
    assert!(parse_indirect_direct_env(Some("1")));
    assert!(parse_indirect_direct_env(Some("true")));
    assert!(parse_indirect_direct_env(Some("yes")));
    assert!(!parse_indirect_direct_env(Some("0")));
    assert!(!parse_indirect_direct_env(Some(" 0 ")));
    assert!(!parse_indirect_direct_env(Some("false")));
    assert!(!parse_indirect_direct_env(Some("FALSE")));
    assert!(!parse_indirect_direct_env(Some("off")));
    assert!(!parse_indirect_direct_env(Some("Off")));
    assert!(!parse_indirect_direct_env(Some("no")));
    assert!(!parse_indirect_direct_env(Some(" NO ")));
}

#[test]
fn post_image_copy_barrier_exposes_graphics_compute_and_depth_stencil() {
    let range = vk::ImageSubresourceRange {
        aspect_mask: vk::ImageAspectFlags::DEPTH,
        base_mip_level: 0,
        level_count: 1,
        base_array_layer: 0,
        layer_count: 1,
    };
    let gfx = post_image_copy_barrier(vk::Image::null(), range, false);
    assert_eq!(gfx.src_stage_mask, vk::PipelineStageFlags2::COPY);
    assert_eq!(gfx.src_access_mask, vk::AccessFlags2::TRANSFER_WRITE);
    assert!(gfx.dst_stage_mask.contains(vk::PipelineStageFlags2::ALL_GRAPHICS));
    assert!(gfx.dst_stage_mask.contains(vk::PipelineStageFlags2::COMPUTE_SHADER));
    assert!(gfx.dst_stage_mask.contains(vk::PipelineStageFlags2::TRANSFER));
    assert!(gfx.dst_access_mask.contains(vk::AccessFlags2::SHADER_READ));
    assert!(gfx.dst_access_mask.contains(vk::AccessFlags2::SHADER_WRITE));
    assert!(gfx.dst_access_mask.contains(vk::AccessFlags2::COLOR_ATTACHMENT_WRITE));
    assert!(gfx.dst_access_mask.contains(vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_READ));
    assert!(gfx.dst_access_mask.contains(vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE));

    let copy = post_image_copy_barrier(vk::Image::null(), range, true);
    assert_eq!(copy.dst_stage_mask, vk::PipelineStageFlags2::TRANSFER);
    assert_eq!(
        copy.dst_access_mask,
        vk::AccessFlags2::TRANSFER_READ | vk::AccessFlags2::TRANSFER_WRITE
    );
}

#[test]
fn maintenance8_32bit_depth_formats_match_r32_colors() {
    let depth = vk::ImageAspectFlags::DEPTH;
    for ds in [
        vk::Format::D32_SFLOAT,
        vk::Format::X8_D24_UNORM_PACK32,
        vk::Format::D24_UNORM_S8_UINT,
        vk::Format::D32_SFLOAT_S8_UINT,
    ] {
        for color in [vk::Format::R32_UINT, vk::Format::R32_SINT, vk::Format::R32_SFLOAT] {
            m8_both_ways(ds, depth, color, true);
        }
        m8_both_ways(ds, depth, vk::Format::R16_UINT, false);
        m8_both_ways(ds, depth, vk::Format::R8_UINT, false);
    }
}

#[test]
fn maintenance8_d16_depth_formats_match_r16_colors() {
    let depth = vk::ImageAspectFlags::DEPTH;
    for ds in [vk::Format::D16_UNORM, vk::Format::D16_UNORM_S8_UINT] {
        for color in [
            vk::Format::R16_UNORM,
            vk::Format::R16_SNORM,
            vk::Format::R16_UINT,
            vk::Format::R16_SINT,
            vk::Format::R16_SFLOAT,
        ] {
            m8_both_ways(ds, depth, color, true);
        }
        m8_both_ways(ds, depth, vk::Format::R16_USCALED, false);
        m8_both_ways(ds, depth, vk::Format::R16_SSCALED, false);
        m8_both_ways(ds, depth, vk::Format::R32_SFLOAT, false);
    }
}

#[test]
fn non_pixel_shading_sync_covers_vertex_input_geometry_and_compute() {
    for has_mesh in [false, true] {
        let non_pixel = map_sync(BarrierSync::NON_PIXEL_SHADING.0, has_mesh, true);
        let vertex_and_compute = map_sync(
            BarrierSync::VERTEX_SHADING.0 | BarrierSync::COMPUTE_SHADING.0,
            has_mesh,
            true,
        );
        assert!(non_pixel.contains(vk::PipelineStageFlags2::VERTEX_ATTRIBUTE_INPUT));
        assert!(non_pixel.contains(vk::PipelineStageFlags2::GEOMETRY_SHADER));
        assert!(non_pixel.contains(vk::PipelineStageFlags2::VERTEX_SHADER));
        assert!(non_pixel.contains(vk::PipelineStageFlags2::COMPUTE_SHADER));
        assert!(non_pixel.contains(vertex_and_compute));
    }
}

#[test]
fn maintenance8_stencil_aspects_match_r8_colors() {
    let stencil = vk::ImageAspectFlags::STENCIL;
    for ds in [
        vk::Format::S8_UINT,
        vk::Format::D16_UNORM_S8_UINT,
        vk::Format::D24_UNORM_S8_UINT,
        vk::Format::D32_SFLOAT_S8_UINT,
    ] {
        for color in [
            vk::Format::R8_UNORM,
            vk::Format::R8_SNORM,
            vk::Format::R8_UINT,
            vk::Format::R8_SINT,
        ] {
            m8_both_ways(ds, stencil, color, true);
        }
        m8_both_ways(ds, stencil, vk::Format::R16_UINT, false);
        m8_both_ways(ds, stencil, vk::Format::R32_UINT, false);
    }
}

#[test]
fn maintenance8_rejects_depth_to_depth_and_wrong_aspects() {
    let depth = vk::ImageAspectFlags::DEPTH;
    let stencil = vk::ImageAspectFlags::STENCIL;
    assert!(!is_maintenance8_depth_color_compatible(
        vk::Format::D32_SFLOAT,
        vk::Format::D32_SFLOAT_S8_UINT,
        depth,
        depth,
    ));
    assert!(!is_maintenance8_depth_color_compatible(
        vk::Format::D32_SFLOAT_S8_UINT,
        vk::Format::D32_SFLOAT,
        depth,
        depth,
    ));
    m8_both_ways(vk::Format::D24_UNORM_S8_UINT, stencil, vk::Format::R32_UINT, false);
    m8_both_ways(vk::Format::D24_UNORM_S8_UINT, depth, vk::Format::R8_UINT, false);
    m8_both_ways(vk::Format::D16_UNORM, stencil, vk::Format::R8_UINT, false);
}

fn plan(bind_buffers: bool, set_offsets_or_sets: bool) -> Set0BindPlan {
    Set0BindPlan {
        bind_buffers,
        set_offsets_or_sets,
    }
}

#[test]
fn set0_bind_plan_table() {
    use ash::vk::{DescriptorSet, Handle as _};
    let set = Set0Bind::Set(DescriptorSet::from_raw(7));
    let other_set = Set0Bind::Set(DescriptorSet::from_raw(8));
    let ours = Set0Bind::Final;
    let u = Set0Bind::Unbound;
    // (bound, want, buffers_bound, force, expected)
    let rows = [
        // first descbuf bind binds buffers and sets offsets
        (u, ours, false, false, plan(true, true)),
        // the same with buffers bound is a no-op
        (ours, ours, true, false, plan(false, false)),
        // after an invalidate (Unbound, buffers cleared) everything re-binds
        (u, ours, false, false, plan(true, true)),
        // the other bind point sees Unbound with buffers still bound: offsets only
        (u, ours, true, false, plan(false, true)),
        // force always sets offsets, never re-binds bound buffers
        (ours, ours, true, true, plan(false, true)),
        // classic never binds buffers
        (u, set, false, false, plan(false, true)),
        (set, set, false, false, plan(false, false)),
        (set, other_set, false, false, plan(false, true)),
        (set, set, false, true, plan(false, true)),
        // an Unbound want has nothing to bind
        (u, u, false, true, plan(false, false)),
    ];
    for (bound, want, buffers_bound, force, expected) in rows {
        assert_eq!(
            set0_bind_plan(bound, want, buffers_bound, force),
            expected,
            "bound={bound:?} want={want:?} buffers_bound={buffers_bound} force={force}"
        );
    }
}

#[test]
fn the_final_set_is_bound_alone_at_the_place_its_offset_names() {
    let shown = DescBufferBinding { address: 0x1_2345_0000, usage: ash::vk::BufferUsageFlags::RESOURCE_DESCRIPTOR_BUFFER_EXT };
    let bound = descriptor_buffers(shown);
    assert_eq!((bound.len(), super::records::FINAL_BUFFER), (1, 0));
    let ours = bound[super::records::FINAL_BUFFER as usize];
    assert_eq!((ours.address, ours.usage), (shown.address, shown.usage));
}

#[test]
fn set0_bind_plan_buffer_bind_resets_other_bind_point() {
    let ours = Set0Bind::Final;
    let p = set0_bind_plan(Set0Bind::Unbound, ours, false, false);
    assert!(p.bind_buffers && p.set_offsets_or_sets);
    assert_eq!(other_bind_point_after_plan(p, ours, ours), Set0Bind::Unbound);
    // the other bind point then re-sets its offsets without re-binding buffers
    let q = set0_bind_plan(Set0Bind::Unbound, ours, true, false);
    assert_eq!(q, plan(false, true));
    // without a buffer bind the other bind point keeps its state
    assert_eq!(other_bind_point_after_plan(q, ours, ours), ours);
}

#[test]
fn a_plain_set_and_a_descriptor_buffer_end_each_other_at_both_bind_points() {
    use ash::vk::{DescriptorSet, Handle as _};
    let (buffer, set) = (Set0Bind::Final, Set0Bind::Set(DescriptorSet::from_raw(7)));
    let to_set = set0_bind_plan(buffer, set, true, false);
    assert_eq!(to_set, plan(false, true));
    assert_eq!(other_bind_point_after_plan(to_set, set, buffer), Set0Bind::Unbound);
    assert_eq!(other_bind_point_after_plan(to_set, set, set), set, "the same set stays");
    // The bind of the set took the buffers away.
    let back = set0_bind_plan(set, buffer, false, false);
    assert_eq!(back, plan(true, true));
    assert_eq!(other_bind_point_after_plan(back, buffer, set), Set0Bind::Unbound);
    let again = set0_bind_plan(set, set, false, false);
    assert_eq!(other_bind_point_after_plan(again, set, buffer), buffer, "nothing was bound");
}

const EDS3_NONE: Eds3Caps = Eds3Caps { depth_clip: false, polygon_mode: false };
const EDS3_BOTH: Eds3Caps = Eds3Caps { depth_clip: true, polygon_mode: true };
const EDS3_POLY_ONLY: Eds3Caps = Eds3Caps { depth_clip: false, polygon_mode: true };

fn dyn_state(depth_clip_enable: bool, polygon_mode: vk::PolygonMode) -> DynamicGraphicsState {
    DynamicGraphicsState { depth_clip_enable, polygon_mode, ..DynamicGraphicsState::default() }
}

#[test]
fn eds3_updates_caps_off_never_emit() {
    let a = dyn_state(true, vk::PolygonMode::FILL);
    let b = dyn_state(false, vk::PolygonMode::LINE);
    assert_eq!(eds3_updates(None, &b, EDS3_NONE), (None, None));
    assert_eq!(eds3_updates(Some(&a), &b, EDS3_NONE), (None, None));
}

#[test]
fn eds3_updates_first_state_emits_both() {
    let next = dyn_state(false, vk::PolygonMode::LINE);
    assert_eq!(
        eds3_updates(None, &next, EDS3_BOTH),
        (Some(false), Some(vk::PolygonMode::LINE))
    );
}

#[test]
fn eds3_updates_unchanged_emits_nothing() {
    let s = dyn_state(false, vk::PolygonMode::LINE);
    assert_eq!(eds3_updates(Some(&s), &s, EDS3_BOTH), (None, None));
}

#[test]
fn eds3_updates_only_depth_clip_changed() {
    let prev = dyn_state(true, vk::PolygonMode::FILL);
    let next = dyn_state(false, vk::PolygonMode::FILL);
    assert_eq!(eds3_updates(Some(&prev), &next, EDS3_BOTH), (Some(false), None));
}

#[test]
fn eds3_updates_only_polygon_mode_changed() {
    let prev = dyn_state(true, vk::PolygonMode::FILL);
    let next = dyn_state(true, vk::PolygonMode::LINE);
    assert_eq!(
        eds3_updates(Some(&prev), &next, EDS3_BOTH),
        (None, Some(vk::PolygonMode::LINE))
    );
}

#[test]
fn eds3_updates_partial_cap_never_emits_depth_clip() {
    let prev = dyn_state(true, vk::PolygonMode::FILL);
    let next = dyn_state(false, vk::PolygonMode::LINE);
    assert_eq!(
        eds3_updates(None, &next, EDS3_POLY_ONLY),
        (None, Some(vk::PolygonMode::LINE))
    );
    assert_eq!(
        eds3_updates(Some(&prev), &next, EDS3_POLY_ONLY),
        (None, Some(vk::PolygonMode::LINE))
    );
    let clip_only_change = dyn_state(false, vk::PolygonMode::FILL);
    assert_eq!(eds3_updates(Some(&prev), &clip_only_change, EDS3_POLY_ONLY), (None, None));
}

#[test]
fn recorded_pipelines_dedups_and_retains_across_replays_until_reset_or_free() {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use crate::pipeline::OwnedPipeline;
    use vesuvite_gpu_abi::FenceHandle;
    use super::{CmdListSlot, RecycledCmdPool};

    let destroyed = Arc::new(AtomicUsize::new(0));
    let mk = |raw: u64| {
        let count = Arc::clone(&destroyed);
        Arc::new(OwnedPipeline::for_test(vk::Pipeline::from_raw(raw), move |_| {
            count.fetch_add(1, Ordering::AcqRel);
        }))
    };
    let bundle = RecycledCmdPool {
        pool: vk::CommandPool::null(),
        room: Default::default(),
        buf: vk::CommandBuffer::null(),
        dispatch_scratch: None,
        dispatch_budget: None,
        budget_back: None,
    };
    let mut slot = CmdListSlot::new(QueueKind::Graphics, bundle, true);
    let p1 = mk(0x101);
    let p2 = mk(0x202);
    slot.retain.retain(&p1);
    slot.retain.retain(&p1);
    slot.retain.retain(&p2);
    slot.retain.retain(&p1);
    assert_eq!(slot.retain.len(), 2);
    drop(p1);
    drop(p2);
    assert_eq!(destroyed.load(Ordering::Acquire), 0);

    slot.invalidate_bindings();
    slot.invalidate_gfx_after_internal();
    assert_eq!(slot.retain.len(), 2);
    assert_eq!(destroyed.load(Ordering::Acquire), 0);

    slot.cb = slot.cb.end();
    let f = FenceHandle::from_parts(1, 1);
    for val in [1u64, 2, 3] {
        assert_eq!(slot.cb.check_submit(|_| true), Ok(()));
        slot.cb = slot.cb.complete().submit(Some((f, val)));
        assert_eq!(slot.cb.pending(), Some((f, val)));
        slot.cb = slot.cb.complete();
        assert_eq!(destroyed.load(Ordering::Acquire), 0);
    }

    let drop_retain = std::mem::take(&mut slot.retain);
    slot.reset_state();
    assert!(slot.retain.is_empty());
    assert_eq!(destroyed.load(Ordering::Acquire), 0);
    drop(drop_retain);
    assert_eq!(destroyed.load(Ordering::Acquire), 2);
}

#[test]
fn deferred_retire_holds_retired_pipeline_across_out_of_order_concurrent_submits() {
    use std::collections::VecDeque;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use crate::pipeline::OwnedPipeline;
    use vesuvite_gpu_abi::{FenceHandle, RecordingRetain};
    use super::{DeferredCmdRetire, RecycledCmdPool};

    let destroyed = Arc::new(AtomicUsize::new(0));
    let count = Arc::clone(&destroyed);
    let shared = Arc::new(OwnedPipeline::for_test(vk::Pipeline::from_raw(0x303), move |_| {
        count.fetch_add(1, Ordering::AcqRel);
    }));
    let mut l1 = RecordingRetain::new();
    let mut l2 = RecordingRetain::new();
    l1.retain(&shared);
    l2.retain(&shared);
    drop(shared);
    assert_eq!(destroyed.load(Ordering::Acquire), 0);

    let f1 = FenceHandle::from_parts(1, 1);
    let f2 = FenceHandle::from_parts(2, 1);
    let empty_bundle = || RecycledCmdPool {
        pool: vk::CommandPool::null(),
        room: Default::default(),
        buf: vk::CommandBuffer::null(),
        dispatch_scratch: None,
        dispatch_budget: None,
        budget_back: None,
    };
    let flight1 = l1.flight_ref();
    l1.reset();
    let flight2 = l2.flight_ref();
    l2.reset();
    let mut deferred = VecDeque::new();
    deferred.push_back(DeferredCmdRetire {
        fence: f1,
        value: 10,
        queue: QueueKind::Graphics,
        bundle: empty_bundle(),
        flight: flight1,
        read_budget: false,
    });
    deferred.push_back(DeferredCmdRetire {
        fence: f2,
        value: 5,
        queue: QueueKind::Graphics,
        bundle: empty_bundle(),
        flight: flight2,
        read_budget: false,
    });

    let reap = |deferred: &mut VecDeque<DeferredCmdRetire>, f1_val: u64, f2_val: u64| {
        let mut keep = VecDeque::new();
        let mut ready = Vec::new();
        while let Some(item) = deferred.pop_front() {
            let cur = if item.fence == f1 { Some(f1_val) } else { Some(f2_val) };
            if signal_in_flight(cur, item.value) {
                keep.push_back(item);
            } else {
                ready.push(item);
            }
        }
        *deferred = keep;
        drop(ready);
    };

    reap(&mut deferred, 9, 5);
    assert_eq!(deferred.len(), 1);
    assert_eq!(deferred[0].fence, f1);
    assert_eq!(destroyed.load(Ordering::Acquire), 0);

    reap(&mut deferred, 10, 5);
    assert!(deferred.is_empty());
    assert_eq!(destroyed.load(Ordering::Acquire), 1);
}

#[test]
fn cmd_slot_table_for_each_mut_drains_recorded_pipelines_without_removing_slots() {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use crate::pipeline::OwnedPipeline;
    use vesuvite_gpu_abi::RecordingRetain;
    use super::CmdSlotTable;

    #[derive(Clone, Copy)]
    struct H(u32, u32);
    fn mk_h(i: u32, g: u32) -> H { H(i, g) }
    fn parts(h: H) -> (u32, u32) { (h.0, h.1) }

    let destroyed = Arc::new(AtomicUsize::new(0));
    let mk_pipe = |raw: u64| {
        let count = Arc::clone(&destroyed);
        Arc::new(OwnedPipeline::for_test(vk::Pipeline::from_raw(raw), move |_| {
            count.fetch_add(1, Ordering::AcqRel);
        }))
    };

    let table = CmdSlotTable::<RecordingRetain>::new();
    let mut handles = Vec::new();
    for i in 0..70u32 {
        let mut retain = RecordingRetain::new();
        if matches!(i, 0 | 5 | 68) {
            retain.retain(&mk_pipe(0x400 + u64::from(i)));
        }
        handles.push(table.insert(mk_h, retain));
    }
    assert!(table.remove(handles[3], parts).is_some());
    assert_eq!(table.len(), 69);
    assert_eq!(destroyed.load(Ordering::Acquire), 0);

    let mut drained = Vec::new();
    table.for_each_mut(|retain| {
        if !retain.is_empty() {
            drained.push(std::mem::take(retain));
        }
    });
    assert_eq!(table.len(), 69);
    assert_eq!(drained.len(), 3);
    assert_eq!(destroyed.load(Ordering::Acquire), 0);
    for (i, &h) in handles.iter().enumerate() {
        let expected = if i == 3 { None } else { Some(true) };
        assert_eq!(table.with_mut(h, parts, |r| r.is_empty()), expected);
    }
    drop(drained);
    assert_eq!(destroyed.load(Ordering::Acquire), 3);
}

#[test]
fn t_r6_pipeline_arc_stays_alive_through_reset_while_pending_until_fence_and_device_lost() {
    use std::collections::VecDeque;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use crate::pipeline::OwnedPipeline;
    use vesuvite_gpu_abi::FenceHandle;
    use super::{CmdListSlot, DeferredCmdRetire, RecycledCmdPool};

    let pipe_destroyed = Arc::new(AtomicUsize::new(0));
    let buf_destroyed = Arc::new(AtomicUsize::new(0));
    let tap_inspected = Arc::new(AtomicUsize::new(0));
    let device_lost = Arc::new(AtomicBool::new(false));
    let mk_pipe = |raw: u64| {
        let count = Arc::clone(&pipe_destroyed);
        Arc::new(OwnedPipeline::for_test(vk::Pipeline::from_raw(raw), move |_| {
            count.fetch_add(1, Ordering::AcqRel);
        }))
    };
    let empty_bundle = || RecycledCmdPool {
        pool: vk::CommandPool::null(),
        room: Default::default(),
        buf: vk::CommandBuffer::null(),
        dispatch_scratch: None,
        dispatch_budget: None,
        budget_back: None,
    };

    let mut slot = CmdListSlot::new(QueueKind::Graphics, empty_bundle(), true);
    let p1 = mk_pipe(0x601);
    slot.retain.retain(&p1);
    drop(p1);
    let b1 = Arc::clone(&buf_destroyed);
    slot.retain.on_release(move || {
        b1.fetch_add(1, Ordering::AcqRel);
    });
    let t1 = Arc::clone(&tap_inspected);
    let lost1 = Arc::clone(&device_lost);
    slot.retain.on_release(move || {
        if !lost1.load(Ordering::Acquire) {
            t1.fetch_add(1, Ordering::AcqRel);
        }
    });

    let fence = FenceHandle::from_parts(3, 1);
    slot.cb = slot.cb.end().submit(Some((fence, 10)));
    assert_eq!(slot.cb.pending(), Some((fence, 10)));

    let mut deferred = VecDeque::new();
    let flight1 = slot.retain.flight_ref();
    slot.retain.reset();
    slot.reset_state();
    slot.cb = slot.cb.begin();
    assert!(slot.retain.is_empty());
    deferred.push_back(DeferredCmdRetire {
        fence,
        value: 10,
        queue: QueueKind::Graphics,
        bundle: empty_bundle(),
        flight: flight1,
        read_budget: false,
    });

    let p2 = mk_pipe(0x602);
    slot.retain.retain(&p2);
    drop(p2);
    let b2 = Arc::clone(&buf_destroyed);
    slot.retain.on_release(move || {
        b2.fetch_add(1, Ordering::AcqRel);
    });
    let t2 = Arc::clone(&tap_inspected);
    let lost2 = Arc::clone(&device_lost);
    slot.retain.on_release(move || {
        if !lost2.load(Ordering::Acquire) {
            t2.fetch_add(1, Ordering::AcqRel);
        }
    });

    assert_eq!(pipe_destroyed.load(Ordering::Acquire), 0);
    assert_eq!(buf_destroyed.load(Ordering::Acquire), 0);
    assert_eq!(tap_inspected.load(Ordering::Acquire), 0);

    let reap = |deferred: &mut VecDeque<DeferredCmdRetire>, reached: u64, lost: bool| {
        let mut keep = VecDeque::new();
        let mut ready = Vec::new();
        while let Some(item) = deferred.pop_front() {
            if !lost && signal_in_flight(Some(reached), item.value) {
                keep.push_back(item);
            } else {
                ready.push(item);
            }
        }
        *deferred = keep;
        drop(ready);
    };

    reap(&mut deferred, 9, false);
    assert_eq!(deferred.len(), 1);
    assert_eq!(pipe_destroyed.load(Ordering::Acquire), 0);
    assert_eq!(buf_destroyed.load(Ordering::Acquire), 0);
    assert_eq!(tap_inspected.load(Ordering::Acquire), 0);

    reap(&mut deferred, 10, false);
    assert!(deferred.is_empty());
    assert_eq!(pipe_destroyed.load(Ordering::Acquire), 1);
    assert_eq!(buf_destroyed.load(Ordering::Acquire), 1);
    assert_eq!(tap_inspected.load(Ordering::Acquire), 1);

    slot.cb = slot.cb.end().submit(Some((fence, 20)));
    let flight2 = slot.retain.flight_ref();
    slot.retain.reset();
    slot.reset_state();
    deferred.push_back(DeferredCmdRetire {
        fence,
        value: 20,
        queue: QueueKind::Graphics,
        bundle: empty_bundle(),
        flight: flight2,
        read_budget: false,
    });
    assert_eq!(pipe_destroyed.load(Ordering::Acquire), 1);
    assert_eq!(buf_destroyed.load(Ordering::Acquire), 1);

    device_lost.store(true, Ordering::Release);
    reap(&mut deferred, 10, true);
    assert!(deferred.is_empty());
    assert_eq!(pipe_destroyed.load(Ordering::Acquire), 2);
    assert_eq!(buf_destroyed.load(Ordering::Acquire), 2);
    assert_eq!(tap_inspected.load(Ordering::Acquire), 1);
}

fn mem_b(
    ss: vk::PipelineStageFlags2,
    sa: vk::AccessFlags2,
    ds: vk::PipelineStageFlags2,
    da: vk::AccessFlags2,
) -> vk::MemoryBarrier2<'static> {
    vk::MemoryBarrier2::default()
        .src_stage_mask(ss)
        .src_access_mask(sa)
        .dst_stage_mask(ds)
        .dst_access_mask(da)
}

fn buf_b(
    raw: u64,
    offset: u64,
    size: u64,
    ss: vk::PipelineStageFlags2,
    sa: vk::AccessFlags2,
    ds: vk::PipelineStageFlags2,
    da: vk::AccessFlags2,
) -> vk::BufferMemoryBarrier2<'static> {
    vk::BufferMemoryBarrier2::default()
        .src_stage_mask(ss)
        .src_access_mask(sa)
        .dst_stage_mask(ds)
        .dst_access_mask(da)
        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .buffer(vk::Buffer::from_raw(raw))
        .offset(offset)
        .size(size)
}

fn img_b(
    raw: u64,
    old_layout: vk::ImageLayout,
    new_layout: vk::ImageLayout,
    ss: vk::PipelineStageFlags2,
    sa: vk::AccessFlags2,
    ds: vk::PipelineStageFlags2,
    da: vk::AccessFlags2,
) -> vk::ImageMemoryBarrier2<'static> {
    vk::ImageMemoryBarrier2::default()
        .src_stage_mask(ss)
        .src_access_mask(sa)
        .dst_stage_mask(ds)
        .dst_access_mask(da)
        .old_layout(old_layout)
        .new_layout(new_layout)
        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .image(vk::Image::from_raw(raw))
        .subresource_range(vk::ImageSubresourceRange {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            base_mip_level: 0,
            level_count: 1,
            base_array_layer: 0,
            layer_count: 1,
        })
}

#[test]
fn mask_for_queue_kind_strips_graphics_stages_on_compute_queue() {
    let gfx_and_cs = vk::PipelineStageFlags2::ALL_GRAPHICS
        | vk::PipelineStageFlags2::FRAGMENT_SHADER
        | vk::PipelineStageFlags2::RESOLVE
        | vk::PipelineStageFlags2::COMPUTE_SHADER
        | vk::PipelineStageFlags2::DRAW_INDIRECT;
    let access = vk::AccessFlags2::COLOR_ATTACHMENT_WRITE
        | vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_READ
        | vk::AccessFlags2::VERTEX_ATTRIBUTE_READ
        | vk::AccessFlags2::INDEX_READ
        | vk::AccessFlags2::SHADER_STORAGE_WRITE
        | vk::AccessFlags2::INDIRECT_COMMAND_READ;
    let (s, a) = mask_for_queue_kind(gfx_and_cs, access, QueueKind::Compute);
    assert_eq!(
        s,
        vk::PipelineStageFlags2::COMPUTE_SHADER | vk::PipelineStageFlags2::DRAW_INDIRECT
    );
    assert_eq!(
        a,
        vk::AccessFlags2::SHADER_STORAGE_WRITE | vk::AccessFlags2::INDIRECT_COMMAND_READ
    );

    let (s_only_gfx, a_only_gfx) = mask_for_queue_kind(
        vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
        vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
        QueueKind::Compute,
    );
    assert_eq!(s_only_gfx, vk::PipelineStageFlags2::COMPUTE_SHADER);
    assert_eq!(a_only_gfx, vk::AccessFlags2::NONE);
}

#[test]
fn sanitize_access_enforces_host_none_and_pipe_vuid_invariants() {
    assert_eq!(
        sanitize_access_for_stage(vk::PipelineStageFlags2::NONE, vk::AccessFlags2::MEMORY_WRITE),
        vk::AccessFlags2::NONE
    );
    assert_eq!(
        sanitize_access_for_stage(
            vk::PipelineStageFlags2::TOP_OF_PIPE | vk::PipelineStageFlags2::BOTTOM_OF_PIPE,
            vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE,
        ),
        vk::AccessFlags2::NONE
    );
    assert_eq!(
        sanitize_access_for_stage(
            vk::PipelineStageFlags2::ALL_COMMANDS,
            vk::AccessFlags2::MEMORY_WRITE | vk::AccessFlags2::HOST_READ | vk::AccessFlags2::HOST_WRITE,
        ),
        vk::AccessFlags2::MEMORY_WRITE
    );
    assert_eq!(
        sanitize_access_for_stage(
            vk::PipelineStageFlags2::ALL_COMMANDS | vk::PipelineStageFlags2::HOST,
            vk::AccessFlags2::MEMORY_WRITE | vk::AccessFlags2::HOST_READ,
        ),
        vk::AccessFlags2::MEMORY_WRITE | vk::AccessFlags2::HOST_READ
    );
    assert_eq!(
        sanitize_access_for_stage(
            vk::PipelineStageFlags2::COPY,
            vk::AccessFlags2::TRANSFER_WRITE | vk::AccessFlags2::SHADER_READ,
        ),
        vk::AccessFlags2::TRANSFER_WRITE
    );
}

#[test]
fn query_reader_masks_narrow_away_all_commands_and_gate_host_on_mapped() {
    let (s_unmapped, a_unmapped) = query_reader_masks(QueueKind::Graphics, false);
    assert!(!s_unmapped.contains(vk::PipelineStageFlags2::ALL_COMMANDS));
    assert!(!s_unmapped.contains(vk::PipelineStageFlags2::HOST));
    assert!(!a_unmapped.contains(vk::AccessFlags2::HOST_READ));
    assert!(s_unmapped.contains(vk::PipelineStageFlags2::ALL_GRAPHICS));
    assert!(s_unmapped.contains(vk::PipelineStageFlags2::COMPUTE_SHADER));
    assert!(s_unmapped.contains(vk::PipelineStageFlags2::TRANSFER));
    assert!(s_unmapped.contains(vk::PipelineStageFlags2::DRAW_INDIRECT));

    let (s_mapped, a_mapped) = query_reader_masks(QueueKind::Graphics, true);
    assert!(!s_mapped.contains(vk::PipelineStageFlags2::ALL_COMMANDS));
    assert!(s_mapped.contains(vk::PipelineStageFlags2::HOST));
    assert!(a_mapped.contains(vk::AccessFlags2::HOST_READ));

    let (s_comp, _) = query_reader_masks(QueueKind::Compute, false);
    assert!(!s_comp.contains(vk::PipelineStageFlags2::ALL_GRAPHICS));
    assert!(s_comp.contains(vk::PipelineStageFlags2::COMPUTE_SHADER));
    assert!(s_comp.contains(vk::PipelineStageFlags2::TRANSFER));
    assert!(s_comp.contains(vk::PipelineStageFlags2::DRAW_INDIRECT));

    let (s_copy, _) = query_reader_masks(QueueKind::Copy, false);
    assert_eq!(s_copy, vk::PipelineStageFlags2::TRANSFER);
}

#[test]
fn post_image_copy_barrier_for_compute_queue_strips_graphics_stages() {
    let range = vk::ImageSubresourceRange {
        aspect_mask: vk::ImageAspectFlags::COLOR,
        base_mip_level: 0,
        level_count: 1,
        base_array_layer: 0,
        layer_count: 1,
    };
    let comp = post_image_copy_barrier_for_queue(vk::Image::null(), range, QueueKind::Compute);
    assert_eq!(
        comp.dst_stage_mask,
        vk::PipelineStageFlags2::COMPUTE_SHADER | vk::PipelineStageFlags2::TRANSFER
    );
    assert_eq!(
        comp.dst_access_mask,
        vk::AccessFlags2::SHADER_READ
            | vk::AccessFlags2::SHADER_WRITE
            | vk::AccessFlags2::TRANSFER_READ
            | vk::AccessFlags2::TRANSFER_WRITE
    );
}

#[test]
fn lazy_barriers_coalesce_and_deduplicate_back_to_back_entries() {
    let mut state = LazyBarrierState::default();
    let cs = vk::PipelineStageFlags2::COMPUTE_SHADER;
    let ps = vk::PipelineStageFlags2::FRAGMENT_SHADER;
    let copy = vk::PipelineStageFlags2::COPY;

    assert!(state.push_memory(
        mem_b(cs, vk::AccessFlags2::SHADER_STORAGE_WRITE, ps, vk::AccessFlags2::SHADER_READ),
        false,
    ));
    assert!(!state.push_memory(
        mem_b(cs, vk::AccessFlags2::SHADER_STORAGE_WRITE, ps, vk::AccessFlags2::SHADER_READ),
        false,
    ));
    assert!(state.push_memory(
        mem_b(cs, vk::AccessFlags2::SHADER_STORAGE_WRITE, copy, vk::AccessFlags2::TRANSFER_READ),
        false,
    ));
    assert!(!state.push_buffer(
        buf_b(1, 0, vk::WHOLE_SIZE, cs, vk::AccessFlags2::SHADER_STORAGE_WRITE, ps, vk::AccessFlags2::SHADER_READ),
        false,
    ));

    let (mut mem, mut buf, mut img) = (Vec::new(), Vec::new(), Vec::new());
    assert!(state.take_flush(BarrierDomain::Graphics, QueueKind::Graphics, true, &mut mem, &mut buf, &mut img));
    assert_eq!(mem.len(), 1);
    assert!(buf.is_empty());
    assert_eq!(mem[0].src_stage_mask, cs);
    assert_eq!(mem[0].dst_stage_mask, ps | copy);
    assert_eq!(mem[0].dst_access_mask, vk::AccessFlags2::SHADER_READ | vk::AccessFlags2::TRANSFER_READ);
}

#[test]
fn lazy_barriers_narrow_producer_after_full_drain_and_fail_closed_first() {
    let mut state = LazyBarrierState::default();
    let all = vk::PipelineStageFlags2::ALL_COMMANDS;
    let cs = vk::PipelineStageFlags2::COMPUTE_SHADER;
    let copy = vk::PipelineStageFlags2::COPY;
    let mw = vk::AccessFlags2::MEMORY_WRITE;
    let mrw = vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE;

    let (mut mem, mut buf, mut img) = (Vec::new(), Vec::new(), Vec::new());
    assert!(state.push_memory(mem_b(all, mw, cs, mrw), false));
    assert!(state.take_flush(BarrierDomain::Compute, QueueKind::Graphics, false, &mut mem, &mut buf, &mut img));
    assert_eq!(mem.len(), 1);
    assert_eq!(mem[0].src_stage_mask, all);
    assert_eq!(mem[0].dst_stage_mask, cs);

    assert!(state.push_memory(mem_b(all, mw, copy, vk::AccessFlags2::TRANSFER_READ), false));
    assert!(state.take_flush(BarrierDomain::Transfer, QueueKind::Graphics, false, &mut mem, &mut buf, &mut img));
    assert_eq!(mem.len(), 1);
    assert_eq!(mem[0].src_stage_mask, cs);
    assert_eq!(mem[0].dst_stage_mask, copy);

    assert!(state.push_memory(mem_b(all, mw, all, mrw), false));
    assert!(state.take_flush(BarrierDomain::Graphics, QueueKind::Graphics, true, &mut mem, &mut buf, &mut img));
    assert_eq!(mem.len(), 1);
    assert!(!mem[0].src_stage_mask.contains(all));
    assert!(mem[0].src_stage_mask.contains(vk::PipelineStageFlags2::TRANSFER));
    assert_eq!(mem[0].dst_stage_mask, queue_gpu_stages(QueueKind::Graphics, true));

    state.note_work(BarrierDomain::Any, QueueKind::Graphics, true);
    assert!(state.push_memory(mem_b(all, mw, cs, mrw), false));
    assert!(state.take_flush(BarrierDomain::Compute, QueueKind::Graphics, true, &mut mem, &mut buf, &mut img));
    assert_eq!(mem[0].src_stage_mask, all);

    state.reset();
    assert!(state.push_memory(mem_b(all, mw, cs, mrw), false));
    assert!(state.take_flush(BarrierDomain::Compute, QueueKind::Graphics, true, &mut mem, &mut buf, &mut img));
    assert_eq!(mem[0].src_stage_mask, all);
}

#[test]
fn lazy_barriers_keep_aliasing_pinned_and_fail_closed_across_queues() {
    let mut state = LazyBarrierState::default();
    let all = vk::PipelineStageFlags2::ALL_COMMANDS;
    let cs = vk::PipelineStageFlags2::COMPUTE_SHADER;
    let mw = vk::AccessFlags2::MEMORY_WRITE;
    let mrw = vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE;
    let (mut mem, mut buf, mut img) = (Vec::new(), Vec::new(), Vec::new());

    assert!(state.push_memory(mem_b(all, mw, cs, mrw), false));
    assert!(state.take_flush(BarrierDomain::Compute, QueueKind::Graphics, true, &mut mem, &mut buf, &mut img));

    let (ss, sa, ds, da) = aliasing_masks();
    assert!(state.push_memory(mem_b(ss, sa, ds, da), true));
    assert!(state.take_flush(BarrierDomain::Compute, QueueKind::Graphics, true, &mut mem, &mut buf, &mut img));
    assert_eq!(mem.len(), 1);
    assert_eq!(mem[0].src_stage_mask, all);
    assert_eq!(mem[0].dst_stage_mask, all);

    assert!(state.push_memory(mem_b(all, mw, cs, mrw), false));
    assert!(state.take_flush(BarrierDomain::Compute, QueueKind::Graphics, true, &mut mem, &mut buf, &mut img));
    assert_eq!(mem[0].src_stage_mask, all);
}

#[test]
fn lazy_barriers_end_of_segment_elides_none_noops_and_preserves_layouts_and_writes() {
    let mut state = LazyBarrierState::default();
    let copy = vk::PipelineStageFlags2::COPY;
    let cs = vk::PipelineStageFlags2::COMPUTE_SHADER;

    assert!(!state.push_memory(
        mem_b(vk::PipelineStageFlags2::NONE, vk::AccessFlags2::NONE, cs, vk::AccessFlags2::SHADER_READ),
        false,
    ));
    assert!(!state.push_memory(
        mem_b(copy, vk::AccessFlags2::TRANSFER_WRITE, vk::PipelineStageFlags2::NONE, vk::AccessFlags2::NONE),
        false,
    ));
    assert_eq!(
        state.push_image(
            img_b(
                10,
                vk::ImageLayout::GENERAL,
                vk::ImageLayout::GENERAL,
                vk::PipelineStageFlags2::NONE,
                vk::AccessFlags2::NONE,
                copy,
                vk::AccessFlags2::TRANSFER_READ,
            ),
            false,
        ),
        PushImageStatus::Elided,
    );
    let (mut mem, mut buf, mut img) = (Vec::new(), Vec::new(), Vec::new());
    assert!(!state.take_end(QueueKind::Graphics, true, &mut mem, &mut buf, &mut img));

    assert_eq!(
        state.push_image(
            img_b(
                11,
                vk::ImageLayout::GENERAL,
                vk::ImageLayout::PRESENT_SRC_KHR,
                vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
                vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
                vk::PipelineStageFlags2::NONE,
                vk::AccessFlags2::NONE,
            ),
            false,
        ),
        PushImageStatus::Queued,
    );
    assert!(state.push_memory(
        mem_b(cs, vk::AccessFlags2::SHADER_STORAGE_WRITE, vk::PipelineStageFlags2::ALL_COMMANDS, vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE),
        false,
    ));
    assert!(state.take_end(QueueKind::Graphics, true, &mut mem, &mut buf, &mut img));
    assert_eq!(img.len(), 1);
    assert_eq!(img[0].old_layout, vk::ImageLayout::GENERAL);
    assert_eq!(img[0].new_layout, vk::ImageLayout::PRESENT_SRC_KHR);
    assert_eq!(mem.len(), 1);
    assert_eq!(mem[0].dst_stage_mask, vk::PipelineStageFlags2::ALL_COMMANDS);
}

#[test]
fn lazy_barriers_never_drop_read_to_read_barriers() {
    let mut state = LazyBarrierState::default();
    let non_pixel = map_sync(BarrierSync::NON_PIXEL_SHADING.0, true, true);
    let ps = vk::PipelineStageFlags2::FRAGMENT_SHADER;
    let cs = vk::PipelineStageFlags2::COMPUTE_SHADER;

    assert!(state.push_memory(
        mem_b(non_pixel, vk::AccessFlags2::SHADER_READ, ps, vk::AccessFlags2::SHADER_READ),
        false,
    ));
    assert!(state.push_buffer(
        buf_b(7, 0, vk::WHOLE_SIZE, ps, vk::AccessFlags2::SHADER_READ, cs, vk::AccessFlags2::SHADER_READ),
        false,
    ));
    assert_eq!(
        state.push_image(
            img_b(
                12,
                vk::ImageLayout::GENERAL,
                vk::ImageLayout::GENERAL,
                non_pixel,
                vk::AccessFlags2::SHADER_READ,
                ps,
                vk::AccessFlags2::SHADER_READ,
            ),
            false,
        ),
        PushImageStatus::Elided,
    );
    assert_eq!(
        state.push_image(
            img_b(
                13,
                vk::ImageLayout::GENERAL,
                vk::ImageLayout::GENERAL,
                ps,
                vk::AccessFlags2::SHADER_READ,
                cs,
                vk::AccessFlags2::SHADER_READ,
            ),
            false,
        ),
        PushImageStatus::Queued,
    );

    let (mut mem, mut buf, mut img) = (Vec::new(), Vec::new(), Vec::new());
    assert!(state.take_end(QueueKind::Graphics, true, &mut mem, &mut buf, &mut img));
    assert_eq!(mem.len(), 2, "same-layout GENERAL->GENERAL image barrier collapses into global MemoryBarrier2 at emit");
    assert!(mem.iter().any(|m| m.src_stage_mask == non_pixel && m.dst_stage_mask == ps));
    assert!(mem.iter().any(|m| m.src_stage_mask == ps && m.dst_stage_mask == cs));
    assert_eq!(buf.len(), 1);
    assert_eq!(buf[0].src_stage_mask, ps);
    assert_eq!(buf[0].dst_stage_mask, cs);
    assert!(img.is_empty());
}

#[test]
fn lazy_barriers_split_chained_sequential_batches_and_coalesce_disjoint() {
    let copy = vk::PipelineStageFlags2::COPY;
    let cs = vk::PipelineStageFlags2::COMPUTE_SHADER;
    let ps = vk::PipelineStageFlags2::FRAGMENT_SHADER;
    let non_pixel = map_sync(BarrierSync::NON_PIXEL_SHADING.0, true, true);
    let mut state = LazyBarrierState::default();
    let (mut mem, mut buf, mut img) = (Vec::new(), Vec::new(), Vec::new());

    assert!(state.push_memory(
        mem_b(copy, vk::AccessFlags2::TRANSFER_WRITE, cs, vk::AccessFlags2::SHADER_READ),
        false,
    ));
    assert!(state.chains_with(cs));
    assert!(state.take_end(QueueKind::Graphics, true, &mut mem, &mut buf, &mut img));
    assert_eq!(mem.len(), 1);
    assert_eq!((mem[0].src_stage_mask, mem[0].dst_stage_mask), (copy, cs));

    assert!(state.push_memory(
        mem_b(cs, vk::AccessFlags2::SHADER_STORAGE_WRITE, ps, vk::AccessFlags2::SHADER_READ),
        false,
    ));
    assert!(state.take_flush(BarrierDomain::Graphics, QueueKind::Graphics, true, &mut mem, &mut buf, &mut img));
    assert_eq!(mem.len(), 1);
    assert_eq!((mem[0].src_stage_mask, mem[0].dst_stage_mask), (cs, ps));

    assert!(state.push_memory(
        mem_b(copy, vk::AccessFlags2::TRANSFER_WRITE, non_pixel, vk::AccessFlags2::SHADER_READ),
        false,
    ));
    assert!(state.chains_with(non_pixel));
    assert!(state.take_end(QueueKind::Graphics, true, &mut mem, &mut buf, &mut img));
    assert_eq!((mem[0].src_stage_mask, mem[0].dst_stage_mask), (copy, non_pixel));

    assert!(state.push_memory(
        mem_b(non_pixel, vk::AccessFlags2::SHADER_READ, ps, vk::AccessFlags2::SHADER_READ),
        false,
    ));
    assert!(state.take_flush(BarrierDomain::Graphics, QueueKind::Graphics, true, &mut mem, &mut buf, &mut img));
    assert_eq!(mem.len(), 1);
    assert_eq!((mem[0].src_stage_mask, mem[0].dst_stage_mask), (non_pixel, ps));

    assert!(state.push_memory(
        mem_b(copy, vk::AccessFlags2::TRANSFER_WRITE, ps, vk::AccessFlags2::SHADER_READ),
        false,
    ));
    assert!(!state.chains_with(cs));
    assert!(state.push_memory(
        mem_b(cs, vk::AccessFlags2::SHADER_STORAGE_WRITE, vk::PipelineStageFlags2::TRANSFER, vk::AccessFlags2::TRANSFER_READ),
        false,
    ));
    assert!(state.take_flush(BarrierDomain::Graphics, QueueKind::Graphics, true, &mut mem, &mut buf, &mut img));
    assert_eq!(mem.len(), 2);

    let mut closed = LazyBarrierState::default();
    assert!(closed.push_memory(mem_b(copy, vk::AccessFlags2::TRANSFER_WRITE, cs, vk::AccessFlags2::SHADER_READ), false));
    let next = mem_b(cs, vk::AccessFlags2::SHADER_STORAGE_WRITE, ps, vk::AccessFlags2::SHADER_READ);
    assert!(closed.chains_with(cs));
    assert!(!closed.needs_ordered_split(&[(next, false)], &[], &[]), "pure memory chains never split");
    assert!(closed.close_chains(&[(next, false)], &[], &[]));
    assert_eq!(
        closed.pending_mem_masks(),
        vec![(copy, vk::AccessFlags2::TRANSFER_WRITE, cs | ps, vk::AccessFlags2::SHADER_READ, false)],
        "the global producer widens to the chained consumer in place"
    );
    assert!(closed.push_memory(next, false));
    assert!(closed.take_flush(BarrierDomain::Graphics, QueueKind::Graphics, true, &mut mem, &mut buf, &mut img));
    assert_eq!(mem.len(), 2, "both halves of the chain share one dependency");
    assert_eq!((mem[0].src_stage_mask, mem[0].dst_stage_mask), (copy, cs | ps));
    assert_eq!((mem[1].src_stage_mask, mem[1].dst_stage_mask), (cs, ps));
}

#[test]
fn stages_overlap_expands_compound_stages_accurately() {
    assert!(stages_overlap(
        vk::PipelineStageFlags2::ALL_GRAPHICS,
        vk::PipelineStageFlags2::FRAGMENT_SHADER,
    ));
    assert!(stages_overlap(
        vk::PipelineStageFlags2::VERTEX_SHADER,
        vk::PipelineStageFlags2::ALL_GRAPHICS,
    ));
    assert!(stages_overlap(
        vk::PipelineStageFlags2::PRE_RASTERIZATION_SHADERS,
        vk::PipelineStageFlags2::MESH_SHADER_EXT,
    ));
    assert!(stages_overlap(
        vk::PipelineStageFlags2::VERTEX_INPUT,
        vk::PipelineStageFlags2::INDEX_INPUT,
    ));
    assert!(stages_overlap(
        vk::PipelineStageFlags2::ALL_TRANSFER,
        vk::PipelineStageFlags2::COPY,
    ));
    assert!(stages_overlap(
        vk::PipelineStageFlags2::RESOLVE,
        vk::PipelineStageFlags2::TRANSFER,
    ));
    assert!(stages_overlap(
        vk::PipelineStageFlags2::ALL_COMMANDS,
        vk::PipelineStageFlags2::COMPUTE_SHADER,
    ));
    assert!(stages_overlap(
        vk::PipelineStageFlags2::HOST,
        vk::PipelineStageFlags2::HOST,
    ));
    assert!(!stages_overlap(
        vk::PipelineStageFlags2::ALL_COMMANDS,
        vk::PipelineStageFlags2::HOST,
    ));
    assert!(!stages_overlap(
        vk::PipelineStageFlags2::FRAGMENT_SHADER,
        vk::PipelineStageFlags2::COMPUTE_SHADER,
    ));
    assert!(!stages_overlap(
        vk::PipelineStageFlags2::ALL_GRAPHICS,
        vk::PipelineStageFlags2::COPY,
    ));
}

#[test]
fn lazy_barriers_detect_conflicting_image_layout_transitions_and_fuse_compatible_ones() {
    let mut state = LazyBarrierState::default();
    let rt = vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT;
    let ps = vk::PipelineStageFlags2::FRAGMENT_SHADER;
    let init = img_b(
        21,
        vk::ImageLayout::UNDEFINED,
        vk::ImageLayout::GENERAL,
        vk::PipelineStageFlags2::NONE,
        vk::AccessFlags2::NONE,
        rt,
        vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
    );
    let follow_same = img_b(
        21,
        vk::ImageLayout::GENERAL,
        vk::ImageLayout::GENERAL,
        rt,
        vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
        ps,
        vk::AccessFlags2::SHADER_READ,
    );
    let present = img_b(
        21,
        vk::ImageLayout::GENERAL,
        vk::ImageLayout::PRESENT_SRC_KHR,
        rt,
        vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
        vk::PipelineStageFlags2::NONE,
        vk::AccessFlags2::NONE,
    );
    assert_eq!(state.push_image(init, false), PushImageStatus::Queued);
    assert_eq!(state.push_image(follow_same, false), PushImageStatus::Queued);
    assert_eq!(state.push_image(present, false), PushImageStatus::NeedsFlush);

    let (mut mem, mut buf, mut img) = (Vec::new(), Vec::new(), Vec::new());
    assert!(state.take_end(QueueKind::Graphics, true, &mut mem, &mut buf, &mut img));
    assert_eq!(img.len(), 1);
    assert_eq!(img[0].old_layout, vk::ImageLayout::UNDEFINED);
    assert_eq!(img[0].new_layout, vk::ImageLayout::GENERAL);
    assert_eq!(img[0].dst_stage_mask, rt | ps);
}

#[test]
fn lazy_barriers_narrow_copy_and_compute_queues_even_at_cmd_end() {
    let all = vk::PipelineStageFlags2::ALL_COMMANDS;
    let mw = vk::AccessFlags2::MEMORY_WRITE;
    let mrw = vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE;
    let (mut mem, mut buf, mut img) = (Vec::new(), Vec::new(), Vec::new());

    let mut copy_state = LazyBarrierState::default();
    assert!(copy_state.push_memory(mem_b(all, mw, all, mrw), false));
    assert!(copy_state.take_end(QueueKind::Copy, true, &mut mem, &mut buf, &mut img));
    assert_eq!(mem[0].src_stage_mask, vk::PipelineStageFlags2::TRANSFER);
    assert_eq!(mem[0].dst_stage_mask, vk::PipelineStageFlags2::TRANSFER);

    let mut comp_state = LazyBarrierState::default();
    assert!(comp_state.push_memory(mem_b(all, mw, all, mrw), false));
    assert!(comp_state.take_end(QueueKind::Compute, false, &mut mem, &mut buf, &mut img));
    assert_eq!(mem[0].src_stage_mask, all);
    assert_eq!(
        mem[0].dst_stage_mask,
        vk::PipelineStageFlags2::COMPUTE_SHADER
            | vk::PipelineStageFlags2::TRANSFER
            | vk::PipelineStageFlags2::DRAW_INDIRECT
    );
}

#[test]
fn legacy_unknown_state_fails_closed_with_all_commands_and_memory_rw() {
    let (stage, access, layout) = legacy_state_to_vk(0x8000_0000, false, true, true);
    assert_eq!(stage, vk::PipelineStageFlags2::ALL_COMMANDS);
    assert_eq!(
        access,
        vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE
    );
    assert_eq!(layout, vk::ImageLayout::GENERAL);
}

#[test]
fn lazy_barriers_include_transfer_after_postbuild_update_buffer() {
    use super::passes::postbuild_barrier_domain;
    use vesuvite_gpu_abi::RtPostbuildInfoKind;

    assert_eq!(postbuild_barrier_domain(RtPostbuildInfoKind::CurrentSize), BarrierDomain::Transfer);
    assert_eq!(postbuild_barrier_domain(RtPostbuildInfoKind::ToolsVisualization), BarrierDomain::Transfer);
    assert_eq!(postbuild_barrier_domain(RtPostbuildInfoKind::CompactedSize), BarrierDomain::RayTracing);
    assert_eq!(postbuild_barrier_domain(RtPostbuildInfoKind::Serialization), BarrierDomain::RayTracing);

    let all = vk::PipelineStageFlags2::ALL_COMMANDS;
    let cs = vk::PipelineStageFlags2::COMPUTE_SHADER;
    let mw = vk::AccessFlags2::MEMORY_WRITE;
    let mrw = vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE;

    for kind in [RtPostbuildInfoKind::CurrentSize, RtPostbuildInfoKind::ToolsVisualization] {
        let mut state = LazyBarrierState::default();
        let (mut mem, mut buf, mut img) = (Vec::new(), Vec::new(), Vec::new());
        assert!(state.push_memory(mem_b(all, mw, cs, mrw), false));
        assert!(state.take_flush(BarrierDomain::Compute, QueueKind::Graphics, true, &mut mem, &mut buf, &mut img));

        let domain = postbuild_barrier_domain(kind);
        let _ = state.take_flush(domain, QueueKind::Graphics, true, &mut mem, &mut buf, &mut img);
        state.note_work(BarrierDomain::Transfer, QueueKind::Graphics, true);

        assert!(state.push_memory(mem_b(all, mw, cs, mrw), false));
        assert!(state.take_flush(BarrierDomain::Compute, QueueKind::Graphics, true, &mut mem, &mut buf, &mut img));
        assert_eq!(mem.len(), 1);
        assert!(
            mem[0].src_stage_mask.contains(vk::PipelineStageFlags2::TRANSFER),
            "{kind:?}: narrowed producer mask {:?} missed TRANSFER",
            mem[0].src_stage_mask
        );
    }
}

#[test]
fn lazy_barriers_subsume_uav_indirect_and_clamp_without_chain_flush() {
    let mut state = LazyBarrierState::default();
    let (uav_ss, uav_sa, uav_ds, uav_da) = legacy_uav_masks(true);
    let uav = mem_b(uav_ss, uav_sa, uav_ds, uav_da);
    let indirect = mem_b(
        vk::PipelineStageFlags2::ALL_GRAPHICS
            | vk::PipelineStageFlags2::COMPUTE_SHADER
            | vk::PipelineStageFlags2::TRANSFER,
        vk::AccessFlags2::SHADER_WRITE | vk::AccessFlags2::TRANSFER_WRITE,
        vk::PipelineStageFlags2::DRAW_INDIRECT,
        vk::AccessFlags2::INDIRECT_COMMAND_READ,
    );
    let clamp_pre = mem_b(
        vk::PipelineStageFlags2::ALL_GRAPHICS
            | vk::PipelineStageFlags2::COMPUTE_SHADER
            | vk::PipelineStageFlags2::TRANSFER,
        vk::AccessFlags2::SHADER_WRITE | vk::AccessFlags2::TRANSFER_WRITE,
        vk::PipelineStageFlags2::COMPUTE_SHADER,
        vk::AccessFlags2::SHADER_READ | vk::AccessFlags2::SHADER_WRITE,
    );

    assert!(state.push_memory(uav, false));
    assert!(state.subsumes_memory(uav, false));
    assert!(state.subsumes_memory(indirect, false));
    assert!(state.subsumes_memory(clamp_pre, false));
    assert!(state.try_absorb_memory(indirect, false));
    assert!(state.try_absorb_memory(clamp_pre, false));
    assert!(!state.needs_ordered_split(&[(uav, false)], &[], &[]));
    let before = state.pending_mem_masks();
    assert!(state.close_chains(&[(uav, false)], &[], &[]));
    assert_eq!(state.pending_mem_masks(), before, "a covered chain leaves the pending entry as it was");

    let (mut mem, mut buf, mut img) = (Vec::new(), Vec::new(), Vec::new());
    assert!(state.take_flush(BarrierDomain::Indirect, QueueKind::Graphics, true, &mut mem, &mut buf, &mut img));
    assert_eq!(mem.len(), 1);
    assert_eq!(mem[0].dst_stage_mask, uav_ds);
    assert_eq!(mem[0].dst_access_mask, uav_da);
}

#[test]
fn lazy_barriers_absorb_same_source_memory_barriers_like_clamp_and_indirect() {
    let mut state = LazyBarrierState::default();
    let src = vk::PipelineStageFlags2::ALL_GRAPHICS
        | vk::PipelineStageFlags2::COMPUTE_SHADER
        | vk::PipelineStageFlags2::TRANSFER;
    let sa = vk::AccessFlags2::SHADER_WRITE | vk::AccessFlags2::TRANSFER_WRITE;
    let clamp_pre = mem_b(
        src,
        sa,
        vk::PipelineStageFlags2::COMPUTE_SHADER,
        vk::AccessFlags2::SHADER_READ | vk::AccessFlags2::SHADER_WRITE,
    );
    let indirect = mem_b(
        src,
        sa,
        vk::PipelineStageFlags2::DRAW_INDIRECT,
        vk::AccessFlags2::INDIRECT_COMMAND_READ,
    );

    assert!(state.push_memory(clamp_pre, false));
    assert!(!state.subsumes_memory(indirect, false));
    assert!(state.try_absorb_memory(indirect, false));

    let (mut mem, mut buf, mut img) = (Vec::new(), Vec::new(), Vec::new());
    assert!(state.take_flush(BarrierDomain::Indirect, QueueKind::Graphics, true, &mut mem, &mut buf, &mut img));
    assert_eq!(mem.len(), 1);
    assert_eq!(mem[0].src_stage_mask, src);
    assert_eq!(
        mem[0].dst_stage_mask,
        vk::PipelineStageFlags2::COMPUTE_SHADER | vk::PipelineStageFlags2::DRAW_INDIRECT
    );
    assert_eq!(
        mem[0].dst_access_mask,
        vk::AccessFlags2::SHADER_READ
            | vk::AccessFlags2::SHADER_WRITE
            | vk::AccessFlags2::INDIRECT_COMMAND_READ
    );
}

#[test]
fn lazy_barriers_coalesce_disjoint_all_src_transitions_and_preserve_true_chains() {
    let all = vk::PipelineStageFlags2::ALL_COMMANDS;
    let mrw = vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE;
    let rt = vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT;
    let ds = vk::PipelineStageFlags2::EARLY_FRAGMENT_TESTS | vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS;
    let ps = vk::PipelineStageFlags2::FRAGMENT_SHADER;
    let cs = vk::PipelineStageFlags2::COMPUTE_SHADER;
    let copy = vk::PipelineStageFlags2::COPY;

    let mut state = LazyBarrierState::default();
    let img_a = img_b(101, vk::ImageLayout::GENERAL, vk::ImageLayout::GENERAL, all, mrw, rt, vk::AccessFlags2::COLOR_ATTACHMENT_WRITE);
    let img_b_entry = img_b(102, vk::ImageLayout::GENERAL, vk::ImageLayout::GENERAL, all, mrw, ds, vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE);
    assert_eq!(state.push_image(img_a, false), PushImageStatus::Queued);
    assert!(!state.needs_ordered_split(&[], &[], &[(img_b_entry, false)]));
    assert!(state.close_chains(&[], &[], &[(img_b_entry, false)]));
    assert_eq!(state.pending_counts(), (1, 0, 0), "a chain across images promotes the pending image entry to global");
    assert_eq!(
        state.pending_mem_masks(),
        vec![(all, mrw, rt | ds, vk::AccessFlags2::COLOR_ATTACHMENT_WRITE | vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE, false)]
    );
    assert_eq!(state.push_image(img_b_entry, false), PushImageStatus::Elided, "the promoted global already covers it");
    let (mut mem, mut buf, mut img) = (Vec::new(), Vec::new(), Vec::new());
    assert!(state.take_flush(BarrierDomain::Graphics, QueueKind::Graphics, true, &mut mem, &mut buf, &mut img));
    assert_eq!((mem.len(), img.len()), (1, 0));

    let mut chain_state = LazyBarrierState::default();
    assert!(chain_state.push_memory(mem_b(copy, vk::AccessFlags2::TRANSFER_WRITE, cs, vk::AccessFlags2::SHADER_READ), false));
    let next_chain = mem_b(cs, vk::AccessFlags2::SHADER_STORAGE_WRITE, ps, vk::AccessFlags2::SHADER_READ);
    assert!(!chain_state.needs_ordered_split(&[(next_chain, false)], &[], &[]));
    assert!(chain_state.close_chains(&[(next_chain, false)], &[], &[]));
    assert_eq!(
        chain_state.pending_mem_masks(),
        vec![(copy, vk::AccessFlags2::TRANSFER_WRITE, cs | ps, vk::AccessFlags2::SHADER_READ, false)]
    );

    let mut layout_state = LazyBarrierState::default();
    let init_a = img_b(103, vk::ImageLayout::UNDEFINED, vk::ImageLayout::GENERAL, vk::PipelineStageFlags2::NONE, vk::AccessFlags2::NONE, rt, vk::AccessFlags2::COLOR_ATTACHMENT_WRITE);
    let init_b = img_b(104, vk::ImageLayout::UNDEFINED, vk::ImageLayout::GENERAL, vk::PipelineStageFlags2::NONE, vk::AccessFlags2::NONE, ds, vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE);
    assert_eq!(layout_state.push_image(init_a, false), PushImageStatus::Queued);
    assert!(!layout_state.needs_ordered_split(&[], &[], &[(init_b, false)]), "an unchained transition shares the batch");
    assert!(layout_state.close_chains(&[], &[], &[(init_b, false)]));
    assert_eq!(layout_state.push_image(init_b, false), PushImageStatus::Queued);
    let follow_all = mem_b(all, mrw, ps, vk::AccessFlags2::SHADER_READ);
    assert!(layout_state.needs_ordered_split(&[(follow_all, false)], &[], &[]), "layout transition must flush before overlapping ALL_COMMANDS barrier");
    assert!(!layout_state.close_chains(&[(follow_all, false)], &[], &[]), "closure refuses a layout chain");
    assert_eq!(layout_state.pending_counts(), (0, 0, 2), "a refused closure changes nothing");
}

#[test]
fn lazy_barriers_narrowing_safety_blocks_false_absorption_outside_active_producers() {
    let all = vk::PipelineStageFlags2::ALL_COMMANDS;
    let mw = vk::AccessFlags2::MEMORY_WRITE;
    let mrw = vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE;
    let mut state = LazyBarrierState::default();
    let (mut mem, mut buf, mut img) = (Vec::new(), Vec::new(), Vec::new());

    assert!(state.push_memory(mem_b(all, mw, vk::PipelineStageFlags2::TRANSFER, mrw), false));
    assert!(state.take_flush(BarrierDomain::Transfer, QueueKind::Graphics, true, &mut mem, &mut buf, &mut img));

    assert!(state.push_memory(mem_b(all, mw, vk::PipelineStageFlags2::COMPUTE_SHADER, vk::AccessFlags2::SHADER_READ), false));
    let indirect = mem_b(
        vk::PipelineStageFlags2::ALL_GRAPHICS
            | vk::PipelineStageFlags2::COMPUTE_SHADER
            | vk::PipelineStageFlags2::TRANSFER,
        vk::AccessFlags2::SHADER_WRITE | vk::AccessFlags2::TRANSFER_WRITE,
        vk::PipelineStageFlags2::DRAW_INDIRECT,
        vk::AccessFlags2::INDIRECT_COMMAND_READ,
    );
    assert!(!state.try_absorb_memory(indirect, false), "narrowed TRANSFER producer must not falsely absorb ALL_GRAPHICS|COMPUTE src");
    assert!(state.close_chains(&[(indirect, false)], &[], &[]));
    assert_eq!(
        state.pending_mem_masks(),
        vec![(
            all,
            mw,
            vk::PipelineStageFlags2::COMPUTE_SHADER | vk::PipelineStageFlags2::DRAW_INDIRECT,
            vk::AccessFlags2::SHADER_READ | vk::AccessFlags2::INDIRECT_COMMAND_READ,
            false,
        )],
        "the unabsorbed chained global widens to the indirect read instead of flushing"
    );
}

#[test]
fn cb_state_submit_reservation_blocks_concurrent_submit_and_commits_or_rolls_back() {
    use super::cb_state::{CbError, CbState};
    use vesuvite_gpu_abi::FenceHandle;

    let sig1 = (FenceHandle::from_parts(3, 1), 10);
    let sig2 = (FenceHandle::from_parts(3, 1), 20);

    assert_eq!(CbState::Idle.reserve_submit(|_| true), Err(CbError::NotRecorded));
    assert_eq!(CbState::Recording.reserve_submit(|_| true), Err(CbError::StillRecording));

    let reserved = CbState::Executable
        .reserve_submit(|_| false)
        .expect("executable recording must reserve submit");
    assert!(reserved.is_submitting());
    assert_eq!(reserved.pending(), None);
    assert_eq!(reserved.check_submit(|_| true), Err(CbError::AlreadySubmitting));
    assert_eq!(reserved.reserve_submit(|_| true), Err(CbError::AlreadySubmitting));

    let rolled_back = reserved.abort_submit();
    assert_eq!(rolled_back, CbState::Executable);
    assert!(!rolled_back.is_submitting());

    let pending1 = rolled_back
        .reserve_submit(|_| false)
        .expect("rolled-back recording must be submittable again")
        .commit_submit(Some(sig1));
    assert_eq!(pending1, CbState::Pending(sig1));
    assert!(!pending1.is_submitting());
    assert_eq!(pending1.pending(), Some(sig1));

    assert_eq!(pending1.reserve_submit(|_| false), Err(CbError::StillPending(sig1)));

    let reserved2 = pending1
        .reserve_submit(|_| true)
        .expect("completed pending recording must reserve resubmit");
    assert!(reserved2.is_submitting());
    assert_eq!(reserved2.last_submit(), Some(sig1));
    assert_eq!(reserved2.reserve_submit(|_| true), Err(CbError::AlreadySubmitting));

    let retired1 = reserved2.abort_submit();
    assert_eq!(retired1, CbState::Retired(sig1));
    assert_eq!(retired1.last_submit(), Some(sig1));

    let pending2 = retired1
        .reserve_submit(|_| false)
        .expect("aborted resubmit must stay submittable")
        .commit_submit(Some(sig2));
    assert_eq!(pending2, CbState::Pending(sig2));
    assert_eq!(pending2.pending(), Some(sig2));

    let unsignalled = CbState::Retired(sig2)
        .reserve_submit(|_| false)
        .expect("retired recording reserves submit")
        .commit_submit(None);
    assert_eq!(unsignalled, CbState::Pending(sig2));
}

#[test]
fn submit_reservation_blocks_reset_until_commit_and_preserves_recorded_pipeline() {
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::sync::{Arc, Barrier};
    use std::thread;
    use std::time::Duration;

    use crate::pipeline::OwnedPipeline;
    use vesuvite_gpu_abi::{CmdListHandle, FenceHandle};

    use super::cb_state::CbError;
    use super::lifecycle::{lock_slot_not_submitting, remove_slot_not_submitting};
    use super::{CmdListSlot, CmdSlotTable, RecycledCmdPool, SubmitNotify, cmd_parts};

    let destroyed = Arc::new(AtomicUsize::new(0));
    let mk_pipe = |raw: u64| {
        let count = Arc::clone(&destroyed);
        Arc::new(OwnedPipeline::for_test(vk::Pipeline::from_raw(raw), move |_| {
            count.fetch_add(1, Ordering::AcqRel);
        }))
    };
    let empty_bundle = || RecycledCmdPool {
        pool: vk::CommandPool::null(),
        room: Default::default(),
        buf: vk::CommandBuffer::null(),
        dispatch_scratch: None,
        dispatch_budget: None,
        budget_back: None,
    };

    let table = Arc::new(CmdSlotTable::<CmdListSlot>::new());
    let notify = Arc::new(SubmitNotify::new());
    let mut slot = CmdListSlot::new(QueueKind::Graphics, empty_bundle(), true);
    slot.retain.retain(&mk_pipe(0x901));
    slot.cb = slot.cb.end();
    let h = table.insert(CmdListHandle::from_parts, slot);
    assert_eq!(destroyed.load(Ordering::Acquire), 0);

    let sig = (FenceHandle::from_parts(7, 1), 42);
    let reserved_barrier = Arc::new(Barrier::new(2));
    let waiter_started = Arc::new(Barrier::new(2));
    let waiter_done = Arc::new(AtomicBool::new(false));
    let commit_gate = Arc::new(Barrier::new(2));

    let t_sub = Arc::clone(&table);
    let n_sub = Arc::clone(&notify);
    let b_res = Arc::clone(&reserved_barrier);
    let b_com = Arc::clone(&commit_gate);
    let submitter = thread::spawn(move || {
        t_sub
            .with_mut(h, cmd_parts, |s| {
                s.cb = s.cb.reserve_submit(|_| false).expect("reserve submit");
            })
            .expect("slot present");
        b_res.wait();
        b_com.wait();
        t_sub
            .with_mut(h, cmd_parts, |s| {
                s.cb = s.cb.commit_submit(Some(sig));
            })
            .expect("slot present");
        n_sub.notify();
    });

    reserved_barrier.wait();

    let dup_res = table
        .with_mut(h, cmd_parts, |s| s.cb.reserve_submit(|_| true))
        .expect("slot present");
    assert_eq!(dup_res, Err(CbError::AlreadySubmitting));

    let t_wait = Arc::clone(&table);
    let n_wait = Arc::clone(&notify);
    let b_start = Arc::clone(&waiter_started);
    let done_flag = Arc::clone(&waiter_done);
    let d_wait = Arc::clone(&destroyed);
    let waiter = thread::spawn(move || {
        b_start.wait();
        let mut guard = lock_slot_not_submitting(&t_wait, &n_wait, h).expect("live slot");
        done_flag.store(true, Ordering::Release);
        assert!(!guard.cb.is_submitting());
        assert_eq!(guard.cb.pending(), Some(sig));
        assert_eq!(d_wait.load(Ordering::Acquire), 0);
        let retained = guard.retain.flight_ref();
        guard.retain.reset();
        assert!(!retained.is_empty());
        drop(guard);
        retained
    });

    waiter_started.wait();
    thread::sleep(Duration::from_millis(10));
    assert!(!waiter_done.load(Ordering::Acquire), "reset waiter must block while submit reservation is held");
    assert_eq!(destroyed.load(Ordering::Acquire), 0);

    commit_gate.wait();
    submitter.join().expect("submitter panicked");
    let deferred_pipes = waiter.join().expect("waiter panicked");
    assert!(waiter_done.load(Ordering::Acquire));
    assert_eq!(destroyed.load(Ordering::Acquire), 0);
    drop(deferred_pipes);
    assert_eq!(destroyed.load(Ordering::Acquire), 1);

    let sig2 = (FenceHandle::from_parts(7, 1), 99);
    table
        .with_mut(h, cmd_parts, |s| {
            s.retain.retain(&mk_pipe(0x902));
            s.cb = s.cb.reserve_submit(|_| true).expect("reserve before destroy");
        })
        .expect("slot present");

    let destroy_started = Arc::new(Barrier::new(2));
    let destroy_done = Arc::new(AtomicBool::new(false));
    let t_des = Arc::clone(&table);
    let n_des = Arc::clone(&notify);
    let b_des = Arc::clone(&destroy_started);
    let f_des = Arc::clone(&destroy_done);
    let destroyer = thread::spawn(move || {
        b_des.wait();
        let mut removed = remove_slot_not_submitting(&t_des, &n_des, h).expect("removed slot");
        f_des.store(true, Ordering::Release);
        assert!(!removed.cb.is_submitting());
        assert_eq!(removed.cb.pending(), Some(sig2));
        let flight = removed.retain.flight_ref();
        removed.retain.reset();
        flight
    });

    destroy_started.wait();
    thread::sleep(Duration::from_millis(10));
    assert!(!destroy_done.load(Ordering::Acquire), "destroy waiter must block while submit reservation is held");
    assert_eq!(destroyed.load(Ordering::Acquire), 1);

    table
        .with_mut(h, cmd_parts, |s| {
            s.cb = s.cb.commit_submit(Some(sig2));
        })
        .expect("slot still live until submit commits");
    notify.notify();

    let destroyed_flight = destroyer.join().expect("destroyer panicked");
    assert!(destroy_done.load(Ordering::Acquire));
    assert!(!destroyed_flight.is_empty());
    assert_eq!(destroyed.load(Ordering::Acquire), 1);
    drop(destroyed_flight);
    assert_eq!(destroyed.load(Ordering::Acquire), 2);
}

#[test]
fn submit_reservation_guard_unwind_after_accept_commits_pending_and_notifies_waiters() {
    use std::panic::{AssertUnwindSafe, catch_unwind};
    use std::sync::{Arc, Barrier};
    use std::thread;

    use vesuvite_gpu_abi::{CmdListHandle, FenceHandle};

    use super::cb_state::CbState;
    use super::lifecycle::lock_slot_not_submitting;
    use super::submit::SubmitReservationGuard;
    use super::{CmdListSlot, CmdSlotTable, RecycledCmdPool, SubmitNotify, cmd_parts};

    let empty_bundle = || RecycledCmdPool {
        pool: vk::CommandPool::null(),
        room: Default::default(),
        buf: vk::CommandBuffer::null(),
        dispatch_scratch: None,
        dispatch_budget: None,
        budget_back: None,
    };

    let table = Arc::new(CmdSlotTable::<CmdListSlot>::new());
    let notify = Arc::new(SubmitNotify::new());
    let mk_exec = |table: &CmdSlotTable<CmdListSlot>| {
        let mut s = CmdListSlot::new(QueueKind::Graphics, empty_bundle(), true);
        s.cb = s.cb.end();
        table.insert(CmdListHandle::from_parts, s)
    };
    let h1 = mk_exec(&table);
    let h2 = mk_exec(&table);
    let lists = [h1, h2];
    let sig = (FenceHandle::from_parts(9, 1), 77);

    let ready = Arc::new(Barrier::new(2));
    let t_wait = Arc::clone(&table);
    let n_wait = Arc::clone(&notify);
    let b_wait = Arc::clone(&ready);
    let waiter = thread::spawn(move || {
        b_wait.wait();
        let slot = lock_slot_not_submitting(&t_wait, &n_wait, h2).expect("live slot");
        slot.cb
    });

    let unwind_res = catch_unwind(AssertUnwindSafe(|| {
        let mut guard = SubmitReservationGuard::new(&table, &notify, &lists, |h, s| {
            table.with_mut(h, cmd_parts, |slot| {
                slot.cb = slot.cb.commit_submit(Some(s));
            });
        });
        for &h in &lists {
            table
                .with_mut(h, cmd_parts, |slot| {
                    slot.cb = slot.cb.reserve_submit(|_| false).expect("reserve");
                })
                .expect("slot present");
            guard.note_reserved();
        }
        ready.wait();
        guard.record_accepted(sig);
        panic!("post-submit bookkeeping panic");
    }));
    assert!(unwind_res.is_err());

    let observed_h2 = waiter.join().expect("waiter must wake after accepted unwind");
    assert_eq!(observed_h2, CbState::Pending(sig));
    assert_eq!(table.with_mut(h1, cmd_parts, |s| s.cb), Some(CbState::Pending(sig)));
    assert_eq!(table.with_mut(h2, cmd_parts, |s| s.cb), Some(CbState::Pending(sig)));

    let sig2 = (FenceHandle::from_parts(9, 1), 88);
    let ready2 = Arc::new(Barrier::new(2));
    let t_wait2 = Arc::clone(&table);
    let n_wait2 = Arc::clone(&notify);
    let b_wait2 = Arc::clone(&ready2);
    let waiter2 = thread::spawn(move || {
        b_wait2.wait();
        let slot = lock_slot_not_submitting(&t_wait2, &n_wait2, h2).expect("live slot");
        slot.cb
    });

    let mid_commit_res = catch_unwind(AssertUnwindSafe(|| {
        let mut panicked_once = false;
        let mut guard = SubmitReservationGuard::new(&table, &notify, &lists, |h, s| {
            table.with_mut(h, cmd_parts, |slot| {
                slot.cb = slot.cb.commit_submit(Some(s));
            });
            if h == h1 && !panicked_once {
                panicked_once = true;
                panic!("mid-commit bookkeeping panic");
            }
        });
        for &h in &lists {
            table
                .with_mut(h, cmd_parts, |slot| {
                    slot.cb = slot.cb.reserve_submit(|_| true).expect("reserve resubmit");
                })
                .expect("slot present");
            guard.note_reserved();
        }
        ready2.wait();
        guard.record_accepted(sig2);
        guard.commit();
    }));
    assert!(mid_commit_res.is_err());

    let observed2 = waiter2.join().expect("waiter must wake after mid-commit unwind");
    assert_eq!(observed2, CbState::Pending(sig2));
    assert_eq!(table.with_mut(h1, cmd_parts, |s| s.cb), Some(CbState::Pending(sig2)));
    assert_eq!(table.with_mut(h2, cmd_parts, |s| s.cb), Some(CbState::Pending(sig2)));

    let h3 = mk_exec(&table);
    let pre_accept_lists = [h3];
    let pre_accept_res = catch_unwind(AssertUnwindSafe(|| {
        let mut guard = SubmitReservationGuard::new(&table, &notify, &pre_accept_lists, |h, s| {
            table.with_mut(h, cmd_parts, |slot| {
                slot.cb = slot.cb.commit_submit(Some(s));
            });
        });
        table
            .with_mut(h3, cmd_parts, |slot| {
                slot.cb = slot.cb.reserve_submit(|_| false).expect("reserve");
            })
            .expect("slot present");
        guard.note_reserved();
        panic!("pre-submit panic");
    }));
    assert!(pre_accept_res.is_err());
    assert_eq!(table.with_mut(h3, cmd_parts, |s| s.cb), Some(CbState::Executable));
}

#[test]
fn lazy_barriers_preserve_all_commands_after_image_layout_transition_for_subsequent_copy() {
    let all = vk::PipelineStageFlags2::ALL_COMMANDS;
    let cs = vk::PipelineStageFlags2::COMPUTE_SHADER;
    let copy = vk::PipelineStageFlags2::COPY;
    let rt = vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT;
    let mw = vk::AccessFlags2::MEMORY_WRITE;
    let mrw = vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE;

    for paired_with_mem in [false, true] {
        let mut state = LazyBarrierState::default();
        let (mut mem, mut buf, mut img) = (Vec::new(), Vec::new(), Vec::new());

        assert!(state.push_memory(mem_b(all, mw, cs, mrw), false));
        assert!(state.take_flush(BarrierDomain::Compute, QueueKind::Graphics, false, &mut mem, &mut buf, &mut img));
        assert_eq!(mem.len(), 1);
        assert_eq!(mem[0].src_stage_mask, all);

        if paired_with_mem {
            assert!(state.push_memory(mem_b(all, mw, cs, mrw), false));
        }
        assert_eq!(
            state.push_image(
                img_b(
                    201,
                    vk::ImageLayout::UNDEFINED,
                    vk::ImageLayout::GENERAL,
                    vk::PipelineStageFlags2::NONE,
                    vk::AccessFlags2::NONE,
                    rt,
                    vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
                ),
                false,
            ),
            PushImageStatus::Queued,
        );
        assert!(state.take_flush(BarrierDomain::Compute, QueueKind::Graphics, false, &mut mem, &mut buf, &mut img));
        assert_eq!(img.len(), 1);
        assert_eq!(mem.len(), usize::from(paired_with_mem));

        assert!(state.push_memory(mem_b(all, mw, copy, vk::AccessFlags2::TRANSFER_READ), false));
        assert!(state.take_flush(BarrierDomain::Transfer, QueueKind::Graphics, false, &mut mem, &mut buf, &mut img));
        assert_eq!(mem.len(), 1);
        assert_eq!(mem[0].src_stage_mask, all, "paired_with_mem={paired_with_mem}");
        assert_eq!(mem[0].dst_stage_mask, copy);

        assert!(state.push_memory(mem_b(all, mw, cs, vk::AccessFlags2::SHADER_READ), false));
        assert!(state.take_flush(BarrierDomain::Compute, QueueKind::Graphics, false, &mut mem, &mut buf, &mut img));
        assert_eq!(mem.len(), 1);
        assert!(!mem[0].src_stage_mask.contains(all), "narrowing should resume after broad drain");
        assert!(mem[0].src_stage_mask.contains(vk::PipelineStageFlags2::TRANSFER));
        assert_eq!(mem[0].dst_stage_mask, cs);
    }
}

#[test]
fn lazy_barriers_preserve_all_commands_after_qfi_buffer_and_image_transitions() {
    let all = vk::PipelineStageFlags2::ALL_COMMANDS;
    let cs = vk::PipelineStageFlags2::COMPUTE_SHADER;
    let copy = vk::PipelineStageFlags2::COPY;
    let mw = vk::AccessFlags2::MEMORY_WRITE;
    let mrw = vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE;

    for paired_with_mem in [false, true] {
        let mut buf_state = LazyBarrierState::default();
        let (mut mem, mut buf, mut img) = (Vec::new(), Vec::new(), Vec::new());

        assert!(buf_state.push_memory(mem_b(all, mw, cs, mrw), false));
        assert!(buf_state.take_flush(BarrierDomain::Compute, QueueKind::Graphics, false, &mut mem, &mut buf, &mut img));

        if paired_with_mem {
            assert!(buf_state.push_memory(mem_b(all, mw, cs, mrw), false));
        }
        let qfi_buf = buf_b(
            301,
            0,
            vk::WHOLE_SIZE,
            copy,
            vk::AccessFlags2::TRANSFER_WRITE,
            vk::PipelineStageFlags2::NONE,
            vk::AccessFlags2::NONE,
        )
        .src_queue_family_index(0)
        .dst_queue_family_index(1);
        assert!(!buf_state.subsumes_buffer(qfi_buf, false));
        assert!(buf_state.push_buffer(qfi_buf, false));
        assert!(buf_state.take_flush(BarrierDomain::Compute, QueueKind::Graphics, false, &mut mem, &mut buf, &mut img));
        assert_eq!(buf.len(), 1);
        assert_eq!(buf[0].src_queue_family_index, 0);
        assert_eq!(buf[0].dst_queue_family_index, 1);
        assert_eq!(buf[0].dst_stage_mask, vk::PipelineStageFlags2::NONE);
        assert_eq!(mem.len(), usize::from(paired_with_mem));

        assert!(buf_state.push_memory(mem_b(all, mw, copy, vk::AccessFlags2::TRANSFER_READ), false));
        assert!(buf_state.take_flush(BarrierDomain::Transfer, QueueKind::Graphics, false, &mut mem, &mut buf, &mut img));
        assert_eq!(mem.len(), 1);
        assert_eq!(mem[0].src_stage_mask, all, "qfi buffer paired_with_mem={paired_with_mem}");
        assert_eq!(mem[0].dst_stage_mask, copy);

        assert!(buf_state.push_memory(mem_b(all, mw, cs, vk::AccessFlags2::SHADER_READ), false));
        assert!(buf_state.take_flush(BarrierDomain::Compute, QueueKind::Graphics, false, &mut mem, &mut buf, &mut img));
        assert_eq!(mem.len(), 1);
        assert!(!mem[0].src_stage_mask.contains(all));
        assert!(mem[0].src_stage_mask.contains(vk::PipelineStageFlags2::TRANSFER));

        let mut img_state = LazyBarrierState::default();
        assert!(img_state.push_memory(mem_b(all, mw, cs, mrw), false));
        assert!(img_state.take_flush(BarrierDomain::Compute, QueueKind::Graphics, false, &mut mem, &mut buf, &mut img));

        if paired_with_mem {
            assert!(img_state.push_memory(mem_b(all, mw, cs, mrw), false));
        }
        let qfi_img = img_b(
            302,
            vk::ImageLayout::GENERAL,
            vk::ImageLayout::GENERAL,
            copy,
            vk::AccessFlags2::TRANSFER_WRITE,
            vk::PipelineStageFlags2::NONE,
            vk::AccessFlags2::NONE,
        )
        .src_queue_family_index(0)
        .dst_queue_family_index(1);
        assert!(!img_state.subsumes_image(qfi_img, false));
        assert_eq!(img_state.push_image(qfi_img, false), PushImageStatus::Queued);
        assert!(img_state.take_flush(BarrierDomain::Compute, QueueKind::Graphics, false, &mut mem, &mut buf, &mut img));
        assert_eq!(img.len(), 1);
        assert_eq!(img[0].old_layout, vk::ImageLayout::GENERAL);
        assert_eq!(img[0].new_layout, vk::ImageLayout::GENERAL);
        assert_eq!(img[0].src_queue_family_index, 0);
        assert_eq!(img[0].dst_queue_family_index, 1);
        assert_eq!(mem.len(), usize::from(paired_with_mem));

        assert!(img_state.push_memory(mem_b(all, mw, copy, vk::AccessFlags2::TRANSFER_READ), false));
        assert!(img_state.take_flush(BarrierDomain::Transfer, QueueKind::Graphics, false, &mut mem, &mut buf, &mut img));
        assert_eq!(mem.len(), 1);
        assert_eq!(mem[0].src_stage_mask, all, "qfi image paired_with_mem={paired_with_mem}");
        assert_eq!(mem[0].dst_stage_mask, copy);

        assert!(img_state.push_memory(mem_b(all, mw, cs, vk::AccessFlags2::SHADER_READ), false));
        assert!(img_state.take_flush(BarrierDomain::Compute, QueueKind::Graphics, false, &mut mem, &mut buf, &mut img));
        assert_eq!(mem.len(), 1);
        assert!(!mem[0].src_stage_mask.contains(all));
        assert!(mem[0].src_stage_mask.contains(vk::PipelineStageFlags2::TRANSFER));
    }
}

fn mk_image_entry(
    dxgi: vesuvite_gpu_abi::DxgiFormat,
    vk_format: vk::Format,
    width: u64,
    height: u32,
    layers: u32,
    mips: u32,
) -> crate::resource::VkImageEntry {
    crate::resource::VkImageEntry {
        image: vk::Image::null(),
        alloc: None,
        desc: vesuvite_gpu_abi::ResourceDesc {
            dimension: 3,
            width,
            height,
            depth_or_array_size: layers as u16,
            mip_levels: mips as u16,
            format: dxgi,
            ..vesuvite_gpu_abi::ResourceDesc::default()
        },
        vk_format,
        aspect: crate::resource::vk_format_aspect(vk_format),
        usage: vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::TRANSFER_SRC,
        mip_levels: mips,
        array_layers: layers,
        swapchain_owned: false,
        can_clear: false,
    }
}

fn mk_placed(
    offset: u64,
    format: u32,
    width: u32,
    height: u32,
    depth: u32,
    row_pitch: u32,
) -> vesuvite_gpu_abi::PlacedSubresourceFootprint {
    vesuvite_gpu_abi::PlacedSubresourceFootprint {
        offset,
        footprint: vesuvite_gpu_abi::SubresourceFootprint {
            format: vesuvite_gpu_abi::DxgiFormat(format),
            width,
            height,
            depth,
            row_pitch,
        },
    }
}

#[test]
fn t4a_5a_vk_planar_footprints_golden() {
    use crate::copy_geometry::{CopyAspect, CopyCompat};
    use super::helpers::{FootprintCopyError, decode_subresource, footprint_copy_params};

    let _guard = crate::copy_geometry::COPY_COUNTER_TEST_LOCK
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let guest_d32_or_d24: [(u64, u32, u32, u32, u32, u32); 12] = [
        (0, 39, 37, 19, 1, 256),
        (5120, 39, 18, 9, 1, 256),
        (7680, 39, 9, 4, 1, 256),
        (8704, 39, 37, 19, 1, 256),
        (13824, 39, 18, 9, 1, 256),
        (16384, 39, 9, 4, 1, 256),
        (17408, 60, 37, 19, 1, 256),
        (22528, 60, 18, 9, 1, 256),
        (25088, 60, 9, 4, 1, 256),
        (26112, 60, 37, 19, 1, 256),
        (31232, 60, 18, 9, 1, 256),
        (33792, 60, 9, 4, 1, 256),
    ];
    for fmt in (19..=22u32).chain(44..=47u32) {
        let is_d32 = (19..=22).contains(&fmt);
        for vk_fmt in [vk::Format::D32_SFLOAT_S8_UINT, vk::Format::D24_UNORM_S8_UINT] {
            let img = mk_image_entry(vesuvite_gpu_abi::DxgiFormat(fmt), vk_fmt, 37, 19, 2, 3);
            let want_depth_compat = match (is_d32, vk_fmt) {
                (true, vk::Format::D32_SFLOAT_S8_UINT) | (false, vk::Format::D24_UNORM_S8_UINT) => {
                    CopyCompat::Exact
                }
                _ => CopyCompat::BitsOnly,
            };
            for (sub, &(offset, copy_fmt, w, h, d, pitch)) in guest_d32_or_d24.iter().enumerate() {
                let (mip, layer, plane, _) = decode_subresource(&img, sub as u32);
                assert_eq!(mip, (sub as u32) % 3, "fmt {fmt} sub {sub} mip");
                assert_eq!(layer, ((sub as u32) / 3) % 2, "fmt {fmt} sub {sub} layer");
                assert_eq!(plane, (sub as u32) / 6, "fmt {fmt} sub {sub} plane");
                let placed = mk_placed(offset, copy_fmt, w, h, d, pitch);
                let got = footprint_copy_params(&placed, &img, plane, None, None)
                    .unwrap_or_else(|e| panic!("fmt {fmt} {vk_fmt:?} sub {sub} failed: {e:?}"));
                let (want_row_len, want_aspect, want_compat) = if plane == 0 {
                    (64, CopyAspect::Depth, want_depth_compat)
                } else {
                    (256, CopyAspect::Stencil, CopyCompat::Exact)
                };
                assert_eq!(got.row_len, want_row_len, "fmt {fmt} {vk_fmt:?} sub {sub} row_len");
                assert_eq!(got.img_height, h, "fmt {fmt} {vk_fmt:?} sub {sub} img_height");
                assert_eq!(
                    got.extent,
                    vk::Extent3D { width: w, height: h, depth: d },
                    "fmt {fmt} {vk_fmt:?} sub {sub} extent"
                );
                assert_eq!(got.buf_offset, offset, "fmt {fmt} {vk_fmt:?} sub {sub} offset");
                assert_eq!(got.aspect, want_aspect, "fmt {fmt} {vk_fmt:?} sub {sub} aspect");
                assert_eq!(got.compat, want_compat, "fmt {fmt} {vk_fmt:?} sub {sub} compat");
            }
        }
    }

    let guest_d16: [(u64, u32, u32, u32, u32, u32); 12] = [
        (0, 53, 37, 19, 1, 256),
        (5120, 53, 18, 9, 1, 256),
        (7680, 53, 9, 4, 1, 256),
        (8704, 53, 37, 19, 1, 256),
        (13824, 53, 18, 9, 1, 256),
        (16384, 53, 9, 4, 1, 256),
        (17408, 60, 37, 19, 1, 256),
        (22528, 60, 18, 9, 1, 256),
        (25088, 60, 9, 4, 1, 256),
        (26112, 60, 37, 19, 1, 256),
        (31232, 60, 18, 9, 1, 256),
        (33792, 60, 9, 4, 1, 256),
    ];
    for fmt in 118..=120u32 {
        for vk_fmt in [vk::Format::D32_SFLOAT_S8_UINT, vk::Format::D24_UNORM_S8_UINT] {
            let img = mk_image_entry(vesuvite_gpu_abi::DxgiFormat(fmt), vk_fmt, 37, 19, 2, 3);
            for (sub, &(offset, copy_fmt, w, h, d, pitch)) in guest_d16.iter().enumerate() {
                let (_, _, plane, _) = decode_subresource(&img, sub as u32);
                let placed = mk_placed(offset, copy_fmt, w, h, d, pitch);
                if plane == 0 {
                    assert_eq!(
                        footprint_copy_params(&placed, &img, plane, None, None),
                        Err(FootprintCopyError::PlaneGeometryRefused),
                        "fmt {fmt} {vk_fmt:?} sub {sub} depth plane must be refused"
                    );
                } else {
                    let got = footprint_copy_params(&placed, &img, plane, None, None)
                        .unwrap_or_else(|e| panic!("fmt {fmt} {vk_fmt:?} sub {sub} failed: {e:?}"));
                    assert_eq!(got.row_len, 256);
                    assert_eq!(got.img_height, h);
                    assert_eq!(got.buf_offset, offset);
                    assert_eq!(got.aspect, CopyAspect::Stencil);
                    assert_eq!(got.compat, CopyCompat::Exact);
                }
            }
        }
    }
}

#[test]
fn t4a_6_non_default_formats_resolve_to_own_table_rows() {
    use crate::copy_geometry::{CopyAspect, CopyCompat, host_copy_block};
    use vesuvite_gpu_abi::{Block, DxgiFormat, PlaneEncoding, format_geometry};
    use super::helpers::{FootprintCopyError, footprint_copy_params};

    let _guard = crate::copy_geometry::COPY_COUNTER_TEST_LOCK
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let cases = [
        (190u32, vk::Format::R4G4_UNORM_PACK8, 1u32, 256u32),
        (189, vk::Format::A2B10G10R10_SNORM_PACK32, 4, 64),
        (116, vk::Format::B10G11R11_UFLOAT_PACK32, 4, 64),
        (117, vk::Format::A2B10G10R10_UNORM_PACK32, 4, 64),
        (67, vk::Format::E5B9G9R9_UFLOAT_PACK32, 4, 64),
    ];
    for (raw, vk_fmt, want_bytes, want_row_len) in cases {
        let dxgi = DxgiFormat(raw);
        let geom = format_geometry(dxgi);
        assert_eq!(geom.element, Some(Block { bytes: want_bytes, dim: 1 }), "dxgi {raw}");
        assert_eq!(
            host_copy_block(vk_fmt, CopyAspect::Color),
            Some((Block { bytes: want_bytes, dim: 1 }, PlaneEncoding::Same)),
            "vk {vk_fmt:?}"
        );
        let img = mk_image_entry(dxgi, vk_fmt, 32, 16, 1, 1);
        for fp_fmt in [raw, 0] {
            let placed = mk_placed(0, fp_fmt, 32, 16, 1, 256);
            let got = footprint_copy_params(&placed, &img, 0, None, None).expect("valid copy");
            assert_eq!(got.row_len, want_row_len, "dxgi {raw} fp_fmt {fp_fmt}");
            assert_eq!(got.img_height, 16);
            assert_eq!(got.aspect, CopyAspect::Color);
            assert_eq!(got.compat, CopyCompat::Exact);
        }
    }
    let unknown_img = mk_image_entry(DxgiFormat(250), vk::Format::UNDEFINED, 16, 16, 1, 1);
    let placed = mk_placed(0, 0, 16, 16, 1, 256);
    assert_eq!(
        footprint_copy_params(&placed, &unknown_img, 0, None, None),
        Err(FootprintCopyError::PlaneGeometryRefused)
    );
}

#[test]
fn copy_191_never_passes_two_aspects() {
    use crate::copy_geometry::{CopyAspect, CopyCompat, copy_191_stencil_dropped};
    use vesuvite_gpu_abi::DxgiFormat;
    use super::helpers::footprint_copy_params;

    let _guard = crate::copy_geometry::COPY_COUNTER_TEST_LOCK
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let placed = mk_placed(0, 191, 32, 16, 1, 256);

    let img_d24 = mk_image_entry(DxgiFormat(191), vk::Format::D24_UNORM_S8_UINT, 32, 16, 1, 1);
    assert_eq!(img_d24.aspect, vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL);
    let before = copy_191_stencil_dropped();
    let up = footprint_copy_params(&placed, &img_d24, 0, None, None).expect("191 upload");
    assert_eq!(up.aspect, CopyAspect::Depth);
    assert_eq!(up.aspect.vk_flags(), vk::ImageAspectFlags::DEPTH);
    assert_eq!(up.compat, CopyCompat::Exact);
    assert_eq!(copy_191_stencil_dropped(), before + 1);

    let down = footprint_copy_params(&placed, &img_d24, 0, None, Some((None, [0, 0, 0])))
        .expect("191 readback");
    assert_eq!(down.aspect, CopyAspect::Depth);
    assert_eq!(down.aspect.vk_flags(), vk::ImageAspectFlags::DEPTH);
    assert_eq!(down.compat, CopyCompat::Exact);
    assert_eq!(copy_191_stencil_dropped(), before + 2);

    let img_d32 = mk_image_entry(DxgiFormat(191), vk::Format::D32_SFLOAT_S8_UINT, 32, 16, 1, 1);
    let fb = footprint_copy_params(&placed, &img_d32, 0, None, None).expect("191 d32 fallback");
    assert_eq!(fb.aspect, CopyAspect::Depth);
    assert_eq!(fb.aspect.vk_flags(), vk::ImageAspectFlags::DEPTH);
    assert_eq!(fb.compat, CopyCompat::BitsOnly);
    assert_eq!(copy_191_stencil_dropped(), before + 3);
}

#[test]
fn d24_on_d32_is_bits_only() {
    use crate::copy_geometry::{CopyAspect, CopyCompat};
    use crate::resource::d24_fallback_depth_copies;
    use vesuvite_gpu_abi::DxgiFormat;
    use super::helpers::footprint_copy_params;

    let _guard = crate::copy_geometry::COPY_COUNTER_TEST_LOCK
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let img = mk_image_entry(
        DxgiFormat::D24_UNORM_S8_UINT,
        vk::Format::D32_SFLOAT_S8_UINT,
        37,
        19,
        1,
        1,
    );
    let depth_fp = mk_placed(0, 39, 37, 19, 1, 256);
    let before = d24_fallback_depth_copies();
    let up = footprint_copy_params(&depth_fp, &img, 0, None, None).expect("d24 on d32 upload");
    assert_eq!(up.aspect, CopyAspect::Depth);
    assert_eq!(up.compat, CopyCompat::BitsOnly);
    assert_eq!(up.row_len, 64);
    let mid = d24_fallback_depth_copies();
    assert!(mid > before, "upload must bump d24_fallback_depth_copies");

    let down = footprint_copy_params(&depth_fp, &img, 0, None, Some((None, [0, 0, 0])))
        .expect("d24 on d32 readback");
    assert_eq!(down.aspect, CopyAspect::Depth);
    assert_eq!(down.compat, CopyCompat::BitsOnly);
    assert_eq!(down.row_len, 64);
    assert!(d24_fallback_depth_copies() > mid, "readback must bump d24_fallback_depth_copies");

    let stencil_fp = mk_placed(0, 60, 37, 19, 1, 256);
    let st = footprint_copy_params(&stencil_fp, &img, 1, None, None).expect("stencil exact");
    assert_eq!(st.aspect, CopyAspect::Stencil);
    assert_eq!(st.compat, CopyCompat::Exact);
    assert_eq!(st.row_len, 256);
}

#[test]
fn caller_footprint_validation_cases() {
    use crate::copy_geometry::{CopyAspect, CopyCompat};
    use crate::resource::d24_fallback_depth_copies;
    use vesuvite_gpu_abi::{Box3d, DxgiFormat};
    use super::helpers::{
        FootprintCopyError, copy_footprint_invalid, copy_footprint_unaligned,
        copy_plane_geometry_refused, footprint_copy_params,
    };

    let _guard = crate::copy_geometry::COPY_COUNTER_TEST_LOCK
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let rgba = mk_image_entry(DxgiFormat::R8G8B8A8_UNORM, vk::Format::R8G8B8A8_UNORM, 128, 64, 1, 1);
    let rgba16f = mk_image_entry(
        DxgiFormat::R16G16B16A16_FLOAT,
        vk::Format::R16G16B16A16_SFLOAT,
        64,
        64,
        1,
        1,
    );
    let d32s8 = mk_image_entry(
        DxgiFormat::D32_FLOAT_S8X24_UINT,
        vk::Format::D32_SFLOAT_S8_UINT,
        64,
        64,
        1,
        1,
    );
    let d16 = mk_image_entry(DxgiFormat::D16_UNORM, vk::Format::D16_UNORM, 64, 64, 1, 1);
    let bc1 = mk_image_entry(DxgiFormat::BC1_UNORM, vk::Format::BC1_RGBA_UNORM_BLOCK, 128, 64, 1, 1);
    let r8 = mk_image_entry(DxgiFormat::R8_UNORM, vk::Format::R8_UNORM, 64, 64, 1, 1);

    let inv0 = copy_footprint_invalid();
    assert_eq!(
        footprint_copy_params(&mk_placed(0, DxgiFormat::R16_UNORM.0, 16, 16, 1, 256), &rgba, 0, None, None),
        Err(FootprintCopyError::InvalidFormat)
    );
    assert_eq!(
        footprint_copy_params(&mk_placed(0, DxgiFormat::BC1_UNORM.0, 16, 16, 1, 256), &rgba16f, 0, None, None),
        Err(FootprintCopyError::InvalidFormat)
    );
    assert_eq!(
        footprint_copy_params(&mk_placed(0, DxgiFormat::D32_FLOAT_S8X24_UINT.0, 16, 16, 1, 256), &d32s8, 0, None, None),
        Err(FootprintCopyError::InvalidFormat)
    );
    assert_eq!(
        footprint_copy_params(&mk_placed(0, 999, 16, 16, 1, 256), &rgba, 0, None, None),
        Err(FootprintCopyError::InvalidFormat)
    );
    assert_eq!(copy_footprint_invalid(), inv0 + 4);

    assert!(footprint_copy_params(&mk_placed(0, DxgiFormat::R32_UINT.0, 16, 16, 1, 256), &rgba, 0, None, None).is_ok());
    assert!(footprint_copy_params(&mk_placed(0, 0, 16, 16, 1, 256), &rgba, 0, None, None).is_ok());
    assert_eq!(copy_footprint_invalid(), inv0 + 4);

    let inv1 = copy_footprint_invalid();
    assert_eq!(
        footprint_copy_params(&mk_placed(0, DxgiFormat::R8G8B8A8_UNORM.0, 16, 16, 1, 258), &rgba, 0, None, None),
        Err(FootprintCopyError::PitchNotBlockMultiple)
    );
    assert_eq!(
        footprint_copy_params(&mk_placed(0, DxgiFormat::R8G8B8A8_UNORM.0, 16, 16, 1, 0), &rgba, 0, None, None),
        Err(FootprintCopyError::PitchNotBlockMultiple)
    );
    assert_eq!(copy_footprint_invalid(), inv1 + 2);
    assert!(footprint_copy_params(&mk_placed(0, DxgiFormat::R8G8B8A8_UNORM.0, 16, 16, 1, 256), &rgba, 0, None, None).is_ok());
    assert_eq!(copy_footprint_invalid(), inv1 + 2);

    let inv2 = copy_footprint_invalid();
    let fp256 = mk_placed(512, DxgiFormat::R8G8B8A8_UNORM.0, 64, 16, 1, 256);
    assert_eq!(
        footprint_copy_params(&mk_placed(512, DxgiFormat::R8G8B8A8_UNORM.0, 65, 16, 1, 256), &rgba, 0, None, None),
        Err(FootprintCopyError::RowOverflow)
    );
    let overflow_src_box = Box3d { left: 40, top: 0, front: 0, right: 70, bottom: 4, back: 1 };
    assert_eq!(
        footprint_copy_params(&fp256, &rgba, 0, Some(overflow_src_box), None),
        Err(FootprintCopyError::RowOverflow)
    );
    let img_box_30 = Box3d { left: 0, top: 0, front: 0, right: 30, bottom: 4, back: 1 };
    assert_eq!(
        footprint_copy_params(&fp256, &rgba, 0, None, Some((Some(img_box_30), [40, 0, 0]))),
        Err(FootprintCopyError::RowOverflow)
    );
    let bc1_fp = mk_placed(0, DxgiFormat::BC1_UNORM.0, 128, 16, 1, 256);
    let bc1_overflow_box = Box3d { left: 120, top: 0, front: 0, right: 132, bottom: 4, back: 1 };
    assert_eq!(
        footprint_copy_params(&bc1_fp, &bc1, 0, Some(bc1_overflow_box), None),
        Err(FootprintCopyError::RowOverflow)
    );
    let huge_offset_fp = mk_placed(u64::MAX - 8, DxgiFormat::R8G8B8A8_UNORM.0, 16, 16, 1, 256);
    let y1_box = Box3d { left: 0, top: 1, front: 0, right: 4, bottom: 2, back: 1 };
    assert_eq!(
        footprint_copy_params(&huge_offset_fp, &rgba, 0, Some(y1_box), None),
        Err(FootprintCopyError::RowOverflow)
    );
    assert_eq!(copy_footprint_invalid(), inv2 + 5);

    let fit_src_box = Box3d { left: 34, top: 0, front: 0, right: 64, bottom: 4, back: 1 };
    let up_fit = footprint_copy_params(&fp256, &rgba, 0, Some(fit_src_box), None).expect("fit upload");
    assert_eq!(up_fit.buf_offset, 512 + 34 * 4);
    let down_fit = footprint_copy_params(&fp256, &rgba, 0, None, Some((Some(img_box_30), [34, 0, 0])))
        .expect("fit readback");
    assert_eq!(down_fit.buf_offset, 512 + 34 * 4);
    let bc1_fit_box = Box3d { left: 116, top: 0, front: 0, right: 128, bottom: 4, back: 1 };
    let bc1_fit = footprint_copy_params(&bc1_fp, &bc1, 0, Some(bc1_fit_box), None).expect("bc1 fit");
    assert_eq!(bc1_fit.buf_offset, 29 * 8);
    assert_eq!(copy_footprint_invalid(), inv2 + 5);

    let inv3 = copy_footprint_invalid();
    let d16_fp = mk_placed(512, DxgiFormat::R16_TYPELESS.0, 32, 16, 1, 256);
    let odd_x_box = Box3d { left: 1, top: 0, front: 0, right: 9, bottom: 4, back: 1 };
    let even_x_box = Box3d { left: 2, top: 0, front: 0, right: 10, bottom: 4, back: 1 };
    let img_8x4 = Box3d { left: 0, top: 0, front: 0, right: 8, bottom: 4, back: 1 };
    assert_eq!(
        footprint_copy_params(&d16_fp, &d16, 0, Some(odd_x_box), None),
        Err(FootprintCopyError::DsOffsetUnaligned)
    );
    assert_eq!(
        footprint_copy_params(&d16_fp, &d16, 0, None, Some((Some(img_8x4), [1, 0, 0]))),
        Err(FootprintCopyError::DsOffsetUnaligned)
    );
    let st_fp = mk_placed(512, DxgiFormat::R8_TYPELESS.0, 32, 16, 1, 256);
    assert_eq!(
        footprint_copy_params(&st_fp, &d32s8, 1, Some(odd_x_box), None),
        Err(FootprintCopyError::DsOffsetUnaligned)
    );
    assert_eq!(
        footprint_copy_params(&st_fp, &d32s8, 1, None, Some((Some(img_8x4), [3, 0, 0]))),
        Err(FootprintCopyError::DsOffsetUnaligned)
    );
    let d16_pitch258 = mk_placed(512, DxgiFormat::R16_TYPELESS.0, 32, 16, 1, 258);
    assert_eq!(
        footprint_copy_params(&d16_pitch258, &d16, 0, Some(y1_box), None),
        Err(FootprintCopyError::DsOffsetUnaligned)
    );
    assert_eq!(
        footprint_copy_params(&d16_pitch258, &d16, 0, None, Some((Some(img_8x4), [0, 1, 0]))),
        Err(FootprintCopyError::DsOffsetUnaligned)
    );
    assert_eq!(copy_footprint_invalid(), inv3 + 6);

    let d16_up_ok = footprint_copy_params(&d16_fp, &d16, 0, Some(even_x_box), None).expect("d16 aligned upload");
    assert_eq!(d16_up_ok.buf_offset, 516);
    assert_eq!(d16_up_ok.aspect, CopyAspect::Depth);
    let d16_dn_ok = footprint_copy_params(&d16_fp, &d16, 0, None, Some((Some(img_8x4), [2, 0, 0])))
        .expect("d16 aligned readback");
    assert_eq!(d16_dn_ok.buf_offset, 516);
    let st_x4_box = Box3d { left: 4, top: 0, front: 0, right: 12, bottom: 4, back: 1 };
    let st_up_ok = footprint_copy_params(&st_fp, &d32s8, 1, Some(st_x4_box), None).expect("st aligned upload");
    assert_eq!(st_up_ok.buf_offset, 516);
    assert_eq!(st_up_ok.aspect, CopyAspect::Stencil);
    let st_dn_ok = footprint_copy_params(&st_fp, &d32s8, 1, None, Some((Some(img_8x4), [4, 0, 0])))
        .expect("st aligned readback");
    assert_eq!(st_dn_ok.buf_offset, 516);
    let r8_fp = mk_placed(512, DxgiFormat::R8_UNORM.0, 32, 16, 1, 256);
    let r8_ok = footprint_copy_params(&r8_fp, &r8, 0, Some(odd_x_box), None).expect("color odd offset allowed");
    assert_eq!(r8_ok.buf_offset, 513);
    assert_eq!(copy_footprint_invalid(), inv3 + 6);

    let inv4 = copy_footprint_invalid();
    let bc7 = mk_image_entry(DxgiFormat::BC7_UNORM, vk::Format::BC7_UNORM_BLOCK, 64, 64, 1, 1);
    let rgba_off2 = mk_placed(2, DxgiFormat::R8G8B8A8_UNORM.0, 16, 16, 1, 256);
    let rgba_off4 = mk_placed(4, DxgiFormat::R8G8B8A8_UNORM.0, 16, 16, 1, 256);
    let bc7_off8 = mk_placed(8, DxgiFormat::BC7_UNORM.0, 16, 16, 1, 256);
    let bc7_off16 = mk_placed(16, DxgiFormat::BC7_UNORM.0, 16, 16, 1, 256);
    let pitch_over = mk_placed(0, DxgiFormat::R8G8B8A8_UNORM.0, 16, 16, 1, 0x8000_0000);
    let pitch_ok = mk_placed(0, DxgiFormat::R8G8B8A8_UNORM.0, 16, 16, 1, 256);
    let un_before_b2 = copy_footprint_unaligned();
    for host in [false, true] {
        let eval = |p: &vesuvite_gpu_abi::PlacedSubresourceFootprint,
                    img: &crate::resource::VkImageEntry,
                    rb: Option<(Option<Box3d>, [u32; 3])>| {
            if host {
                super::helpers::host_footprint_copy_params(p, img, 0, None, rb)
            } else {
                footprint_copy_params(p, img, 0, None, rb)
            }
        };
        assert_eq!(eval(&rgba_off2, &rgba, None), Err(FootprintCopyError::ColorOffsetUnaligned));
        assert_eq!(
            eval(&rgba_off2, &rgba, Some((None, [0, 0, 0]))),
            Err(FootprintCopyError::ColorOffsetUnaligned)
        );
        assert_eq!(eval(&bc7_off8, &bc7, None), Err(FootprintCopyError::ColorOffsetUnaligned));
        assert_eq!(
            eval(&bc7_off8, &bc7, Some((None, [0, 0, 0]))),
            Err(FootprintCopyError::ColorOffsetUnaligned)
        );
        assert_eq!(eval(&pitch_over, &rgba, None), Err(FootprintCopyError::RowOverflow));
        assert_eq!(
            eval(&pitch_over, &rgba, Some((None, [0, 0, 0]))),
            Err(FootprintCopyError::RowOverflow)
        );
    }
    assert_eq!(copy_footprint_invalid(), inv4 + 12);
    assert_eq!(copy_footprint_unaligned(), un_before_b2);

    for host in [false, true] {
        let eval = |p: &vesuvite_gpu_abi::PlacedSubresourceFootprint,
                    img: &crate::resource::VkImageEntry,
                    rb: Option<(Option<Box3d>, [u32; 3])>| {
            if host {
                super::helpers::host_footprint_copy_params(p, img, 0, None, rb)
            } else {
                footprint_copy_params(p, img, 0, None, rb)
            }
        };
        let u_rgba = eval(&rgba_off4, &rgba, None).expect("rgba offset 4 upload");
        assert_eq!(u_rgba.buf_offset, 4);
        let d_rgba = eval(&rgba_off4, &rgba, Some((None, [0, 0, 0]))).expect("rgba offset 4 readback");
        assert_eq!(d_rgba.buf_offset, 4);
        let u_bc7 = eval(&bc7_off16, &bc7, None).expect("bc7 offset 16 upload");
        assert_eq!(u_bc7.buf_offset, 16);
        let d_bc7 = eval(&bc7_off16, &bc7, Some((None, [0, 0, 0]))).expect("bc7 offset 16 readback");
        assert_eq!(d_bc7.buf_offset, 16);
        assert!(eval(&pitch_ok, &rgba, None).is_ok());
        assert!(eval(&pitch_ok, &rgba, Some((None, [0, 0, 0]))).is_ok());
    }
    assert_eq!(copy_footprint_unaligned(), un_before_b2 + 8);
    assert_eq!(copy_footprint_invalid(), inv4 + 12);

    let un0 = copy_footprint_unaligned();
    let inv5 = copy_footprint_invalid();
    assert!(footprint_copy_params(&mk_placed(512, DxgiFormat::R8G8B8A8_UNORM.0, 16, 16, 1, 128), &rgba, 0, None, None).is_ok());
    assert_eq!(copy_footprint_unaligned(), un0 + 1);
    assert!(footprint_copy_params(&mk_placed(64, DxgiFormat::R8G8B8A8_UNORM.0, 16, 16, 1, 256), &rgba, 0, None, None).is_ok());
    assert_eq!(copy_footprint_unaligned(), un0 + 2);
    assert!(footprint_copy_params(&mk_placed(512, DxgiFormat::R8G8B8A8_UNORM.0, 16, 16, 1, 256), &rgba, 0, None, None).is_ok());
    assert_eq!(copy_footprint_unaligned(), un0 + 2);
    assert_eq!(copy_footprint_invalid(), inv5);

    let ref0 = copy_plane_geometry_refused();
    let d16s8_on_d32 = mk_image_entry(DxgiFormat(118), vk::Format::D32_SFLOAT_S8_UINT, 32, 16, 1, 1);
    assert_eq!(
        footprint_copy_params(&mk_placed(0, 53, 32, 16, 1, 256), &d16s8_on_d32, 0, None, None),
        Err(FootprintCopyError::PlaneGeometryRefused)
    );
    assert_eq!(copy_plane_geometry_refused(), ref0 + 1);

    let un_r4_before_r5 = copy_footprint_unaligned();
    let ref_r4_before_r5 = copy_plane_geometry_refused();
    assert_eq!(
        footprint_copy_params(&mk_placed(4, 53, 32, 16, 1, 64), &d16s8_on_d32, 0, None, None),
        Err(FootprintCopyError::PlaneGeometryRefused)
    );
    assert_eq!(copy_footprint_unaligned(), un_r4_before_r5 + 1);
    assert_eq!(copy_plane_geometry_refused(), ref_r4_before_r5 + 1);

    let st_ok = footprint_copy_params(&mk_placed(0, 60, 32, 16, 1, 256), &d16s8_on_d32, 1, None, None)
        .expect("d16s8 stencil exact");
    assert_eq!(st_ok.compat, CopyCompat::Exact);
    assert_eq!(copy_plane_geometry_refused(), ref0 + 2);

    let d24_on_d32 = mk_image_entry(
        DxgiFormat::D24_UNORM_S8_UINT,
        vk::Format::D32_SFLOAT_S8_UINT,
        32,
        16,
        1,
        1,
    );
    let fb0 = d24_fallback_depth_copies();
    let bits_only = footprint_copy_params(&mk_placed(0, 39, 32, 16, 1, 256), &d24_on_d32, 0, None, None)
        .expect("d24 on d32 bits only");
    assert_eq!(bits_only.compat, CopyCompat::BitsOnly);
    assert_eq!(copy_plane_geometry_refused(), ref0 + 2);
    assert!(d24_fallback_depth_copies() > fb0);
}

#[test]
fn producer_to_command_rgb32_12byte_footprints_roundtrip() {
    use crate::copy_geometry::{COPY_COUNTER_TEST_LOCK, CopyAspect, CopyCompat};
    use crate::resource::ResourceStore;
    use vesuvite_gpu_abi::{DxgiFormat, PlacedSubresourceFootprint};
    use super::helpers::{footprint_copy_params, host_footprint_copy_params};

    let _guard = COPY_COUNTER_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    for height in [4u32, 3u32] {
        let img = mk_image_entry(
            DxgiFormat::R32G32B32_FLOAT,
            vk::Format::R32G32B32_SFLOAT,
            16,
            height,
            1,
            2,
        );
        let mut produced = [PlacedSubresourceFootprint::default(); 2];
        let total = ResourceStore::copyable_footprints_for_vk_format(
            &img.desc,
            img.vk_format,
            0,
            2,
            0,
            &mut produced,
        );
        assert!(total > 0);
        assert_eq!(produced[0].footprint.row_pitch, 768);
        assert_eq!(produced[1].footprint.row_pitch, 768);
        assert_eq!(produced[0].footprint.row_pitch % 256, 0);
        assert_eq!(produced[0].footprint.row_pitch % 12, 0);
        assert_eq!(produced[1].offset % 1536, 0);
        assert_eq!(produced[1].offset % 512, 0);
        assert_eq!(produced[1].offset % 12, 0);

        for (mip, fp) in produced.iter().enumerate() {
            for host in [false, true] {
                for rb in [None, Some((None, [0, 0, 0]))] {
                    let got = if host {
                        host_footprint_copy_params(fp, &img, 0, None, rb)
                    } else {
                        footprint_copy_params(fp, &img, 0, None, rb)
                    }
                    .unwrap_or_else(|e| {
                        panic!("rgb32 h={height} mip={mip} host={host} rb={rb:?} failed: {e:?}")
                    });
                    assert_eq!(got.row_len, 64);
                    assert_eq!(got.buf_offset % 12, 0);
                    assert_eq!(got.aspect, CopyAspect::Color);
                    assert_eq!(got.compat, CopyCompat::Exact);
                }
            }
        }
    }

    let one_row = mk_image_entry(
        DxgiFormat::R32G32B32_FLOAT,
        vk::Format::R32G32B32_SFLOAT,
        16,
        1,
        2,
        1,
    );
    let mut total_running = 0u64;
    for slice in 0..2u32 {
        total_running = total_running.next_multiple_of(512);
        let mut single = [PlacedSubresourceFootprint::default(); 1];
        let bytes = ResourceStore::copyable_footprints_for_vk_format(
            &one_row.desc,
            one_row.vk_format,
            slice,
            1,
            total_running,
            &mut single,
        );
        assert!(bytes > 0);
        let fp = &single[0];
        assert_eq!(fp.offset % 512, 0, "slice {slice} offset {}", fp.offset);
        assert_eq!(fp.offset % 12, 0, "slice {slice} offset {}", fp.offset);
        if slice == 1 {
            assert_eq!(total_running, 1024);
            assert_eq!(fp.offset, 1536);
        }
        for host in [false, true] {
            for rb in [None, Some((None, [0, 0, 0]))] {
                let got = if host {
                    host_footprint_copy_params(fp, &one_row, 0, None, rb)
                } else {
                    footprint_copy_params(fp, &one_row, 0, None, rb)
                }
                .unwrap_or_else(|e| {
                    panic!("rgb32 nonzero base slice={slice} host={host} rb={rb:?} failed: {e:?}")
                });
                assert_eq!(got.row_len, 64);
                assert_eq!(got.buf_offset % 12, 0);
            }
        }
        total_running += bytes;
    }

    let mut nz512 = [PlacedSubresourceFootprint::default(); 1];
    let nz_bytes = ResourceStore::copyable_footprints_for_vk_format(
        &one_row.desc,
        one_row.vk_format,
        0,
        1,
        512,
        &mut nz512,
    );
    assert_eq!(nz512[0].offset, 1536);
    assert_eq!(nz_bytes, 1536 + 768 - 512);
    assert!(host_footprint_copy_params(&nz512[0], &one_row, 0, None, None).is_ok());
    assert!(footprint_copy_params(&nz512[0], &one_row, 0, None, None).is_ok());
}

#[test]
fn producer_to_command_format_191_host_stencil_roundtrip() {
    use crate::copy_geometry::{COPY_COUNTER_TEST_LOCK, CopyAspect, CopyCompat, copy_191_stencil_dropped};
    use crate::resource::ResourceStore;
    use vesuvite_gpu_abi::{DxgiFormat, PlacedSubresourceFootprint};
    use super::helpers::{
        decode_host_subresource, decode_subresource, footprint_copy_params,
        host_footprint_copy_params,
    };

    let _guard = COPY_COUNTER_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    for vk_fmt in [vk::Format::D24_UNORM_S8_UINT, vk::Format::D32_SFLOAT_S8_UINT] {
        let mut img = mk_image_entry(DxgiFormat(191), vk_fmt, 37, 19, 2, 2);
        img.desc.flags = 0x2;
        let mut produced = [PlacedSubresourceFootprint::default(); 8];
        let total = ResourceStore::copyable_footprints_for_vk_format(
            &img.desc,
            vk_fmt,
            0,
            8,
            0,
            &mut produced,
        );
        assert!(total > 0);

        let dropped0 = copy_191_stencil_dropped();
        for (sub, fp) in produced.iter().enumerate() {
            let (mip, layer, host_plane) = decode_host_subresource(&img, sub as u32);
            assert_eq!(host_plane, (sub as u32) / 4);
            assert_eq!(layer, ((sub as u32) % 4) / 2);
            assert_eq!(mip, (sub as u32) % 2);
            let expected_fmt = if host_plane == 0 {
                DxgiFormat::R32_TYPELESS
            } else {
                DxgiFormat::R8_TYPELESS
            };
            assert_eq!(fp.footprint.format, expected_fmt, "f191 {vk_fmt:?} sub {sub}");
            let expected_aspect = if host_plane == 0 {
                CopyAspect::Depth
            } else {
                CopyAspect::Stencil
            };
            for rb in [None, Some((None, [0, 0, 0]))] {
                let got = host_footprint_copy_params(fp, &img, host_plane, None, rb)
                    .unwrap_or_else(|e| {
                        panic!("f191 host copy {vk_fmt:?} sub {sub} rb={rb:?} failed: {e:?}")
                    });
                assert_eq!(got.aspect, expected_aspect);
                assert_eq!(got.compat, CopyCompat::Exact);
                assert_eq!(got.buf_offset % 4, 0);
            }
        }
        assert_eq!(copy_191_stencil_dropped(), dropped0, "host f191 copies must not count guest stencil drop");

        let (_, _, guest_plane, _) = decode_subresource(&img, 0);
        assert_eq!(guest_plane, 0);
        let guest_got = footprint_copy_params(&produced[0], &img, guest_plane, None, None)
            .expect("guest f191 depth-only copy must succeed");
        assert_eq!(guest_got.aspect, CopyAspect::Depth);
        assert_eq!(copy_191_stencil_dropped(), dropped0 + 1);
    }
}

#[test]
fn producer_to_command_host_depth_substitution_console_d16s8() {
    use crate::copy_geometry::{COPY_COUNTER_TEST_LOCK, CopyAspect, CopyCompat};
    use crate::resource::ResourceStore;
    use vesuvite_gpu_abi::{DxgiFormat, PlacedSubresourceFootprint};
    use super::helpers::{
        FootprintCopyError, decode_subresource, footprint_copy_params, host_footprint_copy_params,
    };

    let _guard = COPY_COUNTER_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    for raw in 118..=120u32 {
        for vk_fmt in [vk::Format::D24_UNORM_S8_UINT, vk::Format::D32_SFLOAT_S8_UINT] {
            let mut img = mk_image_entry(DxgiFormat(raw), vk_fmt, 37, 19, 2, 2);
            img.desc.flags = 0x2;
            let mut produced = [PlacedSubresourceFootprint::default(); 8];
            let total = ResourceStore::copyable_footprints_for_vk_format(
                &img.desc,
                vk_fmt,
                0,
                8,
                0,
                &mut produced,
            );
            assert!(total > 0);

            for (sub, fp) in produced.iter().enumerate() {
                let (_, _, plane, _) = decode_subresource(&img, sub as u32);
                let expected_fmt = if plane == 0 {
                    DxgiFormat::R32_TYPELESS
                } else {
                    DxgiFormat::R8_TYPELESS
                };
                assert_eq!(fp.footprint.format, expected_fmt, "dxgi {raw} {vk_fmt:?} sub {sub}");
                let expected_aspect = if plane == 0 {
                    CopyAspect::Depth
                } else {
                    CopyAspect::Stencil
                };

                for rb in [None, Some((None, [0, 0, 0]))] {
                    let host = host_footprint_copy_params(fp, &img, plane, None, rb)
                        .unwrap_or_else(|e| {
                            panic!("host copy dxgi {raw} {vk_fmt:?} sub {sub} rb={rb:?} failed: {e:?}")
                        });
                    assert_eq!(host.aspect, expected_aspect);
                    assert_eq!(host.compat, CopyCompat::Exact);
                    assert_eq!(host.buf_offset % 4, 0);
                }

                if plane == 0 {
                    let guest_r16 = mk_placed(
                        fp.offset,
                        DxgiFormat::R16_TYPELESS.0,
                        fp.footprint.width,
                        fp.footprint.height,
                        fp.footprint.depth,
                        fp.footprint.row_pitch,
                    );
                    for rb in [None, Some((None, [0, 0, 0]))] {
                        assert_eq!(
                            footprint_copy_params(&guest_r16, &img, 0, None, rb),
                            Err(FootprintCopyError::PlaneGeometryRefused),
                            "guest R16 on {raw}/{vk_fmt:?} must remain refused"
                        );
                        assert_eq!(
                            footprint_copy_params(fp, &img, 0, None, rb),
                            Err(FootprintCopyError::InvalidFormat),
                            "guest R32 on {raw}/{vk_fmt:?} must remain InvalidFormat"
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn cmd_record_draw_takes_one_slot_lock_per_variant() {
    use std::sync::atomic::Ordering;

    use vesuvite_gpu_abi::record::{DrawCall, DrawRecord};
    use vesuvite_gpu_abi::{CmdListHandle, DxgiFormat, HostBackend, IndexBufferView, VertexBufferView};

    use super::lifecycle::{SLOT_LOCKS, thread_slot_locks};
    use crate::VulkanBackend;
    use crate::instance::WindowSurfaceDesc;

    let Some(backend) = require_device(VulkanBackend::new(WindowSurfaceDesc::Headless)) else { return };

    let cmd = backend
        .create_cmd_list(QueueKind::Graphics, true)
        .expect("create open graphics cmd list");

    let vb = [VertexBufferView {
        buffer_location: 0,
        size_in_bytes: 256,
        stride_in_bytes: 16,
    }];
    let ib = IndexBufferView {
        buffer_location: 0,
        size_in_bytes: 64,
        format: DxgiFormat::R16_UINT,
    };

    let cases = [
        (
            "none",
            DrawCall::None,
            true,
        ),
        (
            "draw",
            DrawCall::Draw {
                vertex_count: 3,
                instance_count: 1,
                start_vertex: 0,
                start_instance: 0,
            },
            false,
        ),
        (
            "draw_indexed",
            DrawCall::DrawIndexed {
                index_count: 3,
                instance_count: 1,
                start_index: 0,
                base_vertex: 0,
                start_instance: 0,
            },
            false,
        ),
        (
            "dispatch",
            DrawCall::Dispatch { x: 1, y: 1, z: 1 },
            false,
        ),
        (
            "dispatch_mesh",
            DrawCall::DispatchMesh { x: 1, y: 1, z: 1 },
            false,
        ),
    ];

    for (label, call, expected_ok) in cases {
        let record = DrawRecord {
            vertex_buffers: Some((0, &vb)),
            index_buffer: Some(Some(ib)),
            call,
        };
        let before_global = SLOT_LOCKS.load(Ordering::Relaxed);
        let before_thread = thread_slot_locks();
        let recorded = backend.cmd_record_draw(cmd, &record);
        let after_thread = thread_slot_locks();
        let after_global = SLOT_LOCKS.load(Ordering::Relaxed);

        assert_eq!(recorded, expected_ok, "{label}: unexpected recorded result");
        assert_eq!(
            after_thread - before_thread,
            1,
            "{label}: cmd_record_draw must take exactly one slot lock on this thread"
        );
        assert!(
            after_global > before_global,
            "{label}: global SLOT_LOCKS must increment"
        );

        let slot = backend
            .cmd_manager()
            .lock_slot(cmd)
            .expect("live cmd list slot");
        assert_eq!(slot.vertex_buffers.as_slice(), &vb, "{label}: vertex_buffers");
        assert_eq!(slot.index_buffer, Some(ib), "{label}: index_buffer");
        assert!(slot.index_buffer_bound, "{label}: index_buffer_bound");
    }

    let before_empty = thread_slot_locks();
    assert!(backend.cmd_record_draw(cmd, &DrawRecord::default()));
    assert_eq!(thread_slot_locks() - before_empty, 0, "empty record takes zero slot locks");

    let missing = CmdListHandle::from_parts(u32::MAX, u32::MAX);
    assert!(backend.cmd_record_draw(
        missing,
        &DrawRecord {
            index_buffer: Some(None),
            call: DrawCall::None,
            ..DrawRecord::default()
        },
    ));
    assert!(!backend.cmd_record_draw(
        missing,
        &DrawRecord {
            call: DrawCall::Dispatch { x: 1, y: 1, z: 1 },
            ..DrawRecord::default()
        },
    ));
    assert!(!backend.cmd_record_draw(
        missing,
        &DrawRecord {
            call: DrawCall::Draw {
                vertex_count: 3,
                instance_count: 1,
                start_vertex: 0,
                start_instance: 0,
            },
            ..DrawRecord::default()
        },
    ));
    assert!(!backend.cmd_record_draw(
        missing,
        &DrawRecord {
            call: DrawCall::DrawIndexed {
                index_count: 3,
                instance_count: 1,
                start_index: 0,
                base_vertex: 0,
                start_instance: 0,
            },
            ..DrawRecord::default()
        },
    ));
    assert!(!backend.cmd_record_draw(
        missing,
        &DrawRecord {
            call: DrawCall::DispatchMesh { x: 1, y: 1, z: 1 },
            ..DrawRecord::default()
        },
    ));

    backend.close_cmd_list(cmd).expect("close cmd list");
    backend.destroy_cmd_list(cmd);
}

#[test]
fn first_latched_fault_wins() {
    use vesuvite_gpu_abi::CmdFault;

    use super::{CmdListSlot, RecycledCmdPool};

    let bundle = RecycledCmdPool {
        pool: vk::CommandPool::null(),
        room: Default::default(),
        buf: vk::CommandBuffer::null(),
        dispatch_scratch: None,
        dispatch_budget: None,
        budget_back: None,
    };
    let mut slot = CmdListSlot::new(QueueKind::Graphics, bundle, true);
    assert_eq!(slot.fault, None);
    slot.latch(CmdFault::MissingColor { slot: 2 });
    slot.latch(CmdFault::MissingBuffer);
    slot.latch(CmdFault::Present);
    assert_eq!(slot.fault, Some(CmdFault::MissingColor { slot: 2 }));
    slot.reset_state();
    assert_eq!(slot.fault, None);
    slot.latch(CmdFault::QueryRange);
    assert_eq!(slot.fault, Some(CmdFault::QueryRange));
}

#[test]
fn latched_fault_survives_until_reopen() {
    use vesuvite_gpu_abi::{CmdFault, CmdListHandle, HostBackend};

    use crate::VulkanBackend;
    use crate::instance::WindowSurfaceDesc;

    let Some(backend) = require_device(VulkanBackend::new(WindowSurfaceDesc::Headless)) else { return };
    let cmd = backend
        .create_cmd_list(QueueKind::Graphics, true)
        .expect("create open graphics cmd list");
    assert_eq!(backend.cmd_fault(cmd), None);

    backend.cmd_manager().fault_on(cmd, CmdFault::MissingImage);
    assert_eq!(backend.cmd_fault(cmd), Some(CmdFault::MissingImage));
    backend.close_cmd_list(cmd).expect("close faulted cmd list");
    assert_eq!(backend.cmd_fault(cmd), Some(CmdFault::MissingImage), "close keeps the fault");

    backend.open_cmd_list(cmd).expect("reopen cmd list");
    assert_eq!(backend.cmd_fault(cmd), None, "reopen clears the fault");
    backend.close_cmd_list(cmd).expect("close clean cmd list");
    assert_eq!(backend.cmd_fault(cmd), None);

    let missing = CmdListHandle::from_parts(u32::MAX, u32::MAX);
    let before = super::NO_LIST.get();
    backend.cmd_manager().fault_on(missing, CmdFault::MissingBuffer);
    assert!(super::NO_LIST.get() > before, "unknown handle counts vk.cmd.no_list");
    assert_eq!(backend.cmd_fault(missing), None);

    backend.destroy_cmd_list(cmd);
    assert_eq!(backend.cmd_fault(cmd), None);
}

#[test]
fn close_succeeds_on_a_faulted_list() {
    use vesuvite_gpu_abi::{CmdFault, HostBackend};

    use crate::VulkanBackend;
    use crate::instance::WindowSurfaceDesc;

    let Some(backend) = require_device(VulkanBackend::new(WindowSurfaceDesc::Headless)) else { return };
    for queue in [QueueKind::Graphics, QueueKind::Compute, QueueKind::Copy] {
        let cmd = backend
            .create_cmd_list(queue, true)
            .expect("create open cmd list");
        backend.cmd_manager().fault_on(cmd, CmdFault::CopyGeometry);
        backend.cmd_manager().fault_on(cmd, CmdFault::NoList);
        backend
            .close_cmd_list(cmd)
            .unwrap_or_else(|e| panic!("{queue:?}: close must not refuse a faulted list: {e:?}"));
        assert_eq!(backend.cmd_fault(cmd), Some(CmdFault::CopyGeometry), "{queue:?}: first fault wins");
        backend.destroy_cmd_list(cmd);
    }
}

fn color_target_desc() -> vesuvite_gpu_abi::ResourceDesc {
    vesuvite_gpu_abi::ResourceDesc {
        dimension: 3,
        width: 16,
        height: 16,
        depth_or_array_size: 1,
        mip_levels: 1,
        format: vesuvite_gpu_abi::DxgiFormat::R8G8B8A8_UNORM,
        flags: 0x1,
        ..vesuvite_gpu_abi::ResourceDesc::default()
    }
}

fn color_rtv() -> vesuvite_gpu_abi::RtvDesc {
    vesuvite_gpu_abi::RtvDesc {
        format: vesuvite_gpu_abi::DxgiFormat::R8G8B8A8_UNORM,
        dimension: 4,
        ..vesuvite_gpu_abi::RtvDesc::default()
    }
}

#[test]
fn set_render_targets_latches_missing_color_for_an_unknown_image() {
    use vesuvite_gpu_abi::{BarrierLayout, CmdFault, DsvDesc, HostBackend, ImageId, MemoryPool};

    use crate::VulkanBackend;
    use crate::instance::WindowSurfaceDesc;

    let Some(backend) = require_device(VulkanBackend::new(WindowSurfaceDesc::Headless)) else { return };
    let rt = backend
        .create_image(MemoryPool::Textures, &color_target_desc(), BarrierLayout::UNDEFINED.0, &[], None)
        .expect("create render target");
    let cmd = backend.create_cmd_list(QueueKind::Graphics, true).expect("create open graphics cmd list");

    backend.cmd_set_render_targets(cmd, &[(super::NULL_RTV, color_rtv()), (rt, color_rtv())], None);
    assert_eq!(backend.cmd_fault(cmd), None, "a null gap colour slot is legal");
    let bound = backend.cmd_manager().with_slot_mut(cmd, |slot| {
        (slot.render_targets[0].is_none(), slot.render_targets[1].as_ref().map(|t| t.id))
    });
    assert_eq!(bound, Some((true, Some(rt))), "the gap stays positional and the real target is held");

    let unknown = ImageId::from_parts(0x00ab_cdef, 7);
    backend.cmd_set_render_targets(cmd, &[(rt, color_rtv()), (unknown, color_rtv())], None);
    assert_eq!(backend.cmd_fault(cmd), Some(CmdFault::MissingColor { slot: 1 }));
    let unbound = backend.cmd_manager().with_slot_mut(cmd, |slot| slot.render_targets[1].is_none());
    assert_eq!(unbound, Some(true), "an unknown image binds no target");

    backend.close_cmd_list(cmd).expect("close faulted cmd list");
    backend.open_cmd_list(cmd).expect("reopen cmd list");
    assert_eq!(backend.cmd_fault(cmd), None);
    backend.cmd_set_render_targets(cmd, &[], Some((unknown, DsvDesc::default())));
    assert_eq!(backend.cmd_fault(cmd), Some(CmdFault::MissingDepth));

    backend.close_cmd_list(cmd).expect("close faulted cmd list");
    backend.destroy_cmd_list(cmd);
    backend.destroy_image(rt);
}

#[test]
fn destroyed_target_latches_image_destroyed_at_begin_rendering() {
    use vesuvite_gpu_abi::{BarrierLayout, CmdFault, HostBackend, MemoryPool};

    use crate::VulkanBackend;
    use crate::instance::WindowSurfaceDesc;

    let Some(backend) = require_device(VulkanBackend::new(WindowSurfaceDesc::Headless)) else { return };
    let rt = backend
        .create_image(MemoryPool::Textures, &color_target_desc(), BarrierLayout::UNDEFINED.0, &[], None)
        .expect("create render target");
    let cmd = backend.create_cmd_list(QueueKind::Graphics, true).expect("create open graphics cmd list");
    backend.cmd_set_render_targets(cmd, &[(rt, color_rtv())], None);
    assert_eq!(backend.cmd_fault(cmd), None);

    backend.destroy_image(rt);
    let mgr = backend.cmd_manager();
    let held = mgr.with_slot_mut(cmd, |slot| slot.render_targets[0].as_ref().map(|t| t.image.clone()));
    let held = held.flatten().expect("the binding still holds the image record");
    let began = mgr.with_slot_mut(cmd, |slot| mgr.ensure_rendering_slot(slot));
    assert_eq!(began, Some(false), "a destroyed target must not begin rendering");
    assert_eq!(backend.cmd_fault(cmd), Some(CmdFault::ImageDestroyed));
    assert_eq!(mgr.with_slot_mut(cmd, |slot| slot.rendering_active), Some(false));
    drop(held);

    backend.close_cmd_list(cmd).expect("close must not refuse a faulted list");
    assert_eq!(backend.cmd_fault(cmd), Some(CmdFault::ImageDestroyed));
    backend.destroy_cmd_list(cmd);
}

fn first_use_barrier(image: vesuvite_gpu_abi::ImageId) -> vesuvite_gpu_abi::TextureBarrier {
    use vesuvite_gpu_abi::BarrierLayout;

    vesuvite_gpu_abi::TextureBarrier {
        sync: [BarrierSync::NONE.0, BarrierSync::RENDER_TARGET.0],
        access: [BarrierAccess::NO_ACCESS.0, BarrierAccess::RENDER_TARGET.0],
        layout: [BarrierLayout::COMMON.0, BarrierLayout::RENDER_TARGET.0],
        image,
        sub: [0, 1, 0, 1, 0, 1],
        discard: false,
    }
}

#[test]
fn discarded_poisoned_first_use_restores_undefined_layout_for_next_list() {
    use vesuvite_gpu_abi::{BarrierLayout, CmdFault, HostBackend, MemoryKind, MemoryPool};

    use crate::VulkanBackend;
    use crate::instance::WindowSurfaceDesc;

    let Some(backend) = require_device(VulkanBackend::new(WindowSurfaceDesc::Headless)) else { return };
    let desc = color_target_desc();
    let (size, _) = backend.resource_allocation_info(&desc);
    let heap = backend
        .create_heap(MemoryKind::Card, MemoryPool::Textures, size.max(1 << 16), true)
        .expect("create texture heap");
    let image = backend
        .create_placed_image(heap, 0, &desc, BarrierLayout::UNDEFINED.0, &[], None)
        .expect("create placed image without a title layout");
    let mgr = backend.cmd_manager();
    let claims = |cmd| mgr.with_slot_mut(cmd, |slot| slot.claimed_first_uses().count()).expect("live list");
    let barrier = [first_use_barrier(image)];

    let poisoned = backend.create_cmd_list(QueueKind::Graphics, true).expect("create list A");
    backend.cmd_barrier(poisoned, &[], &barrier, &[]);
    assert_eq!(claims(poisoned), 1, "list A's barrier takes the first use and leaves UNDEFINED");

    let clean = backend.create_cmd_list(QueueKind::Graphics, true).expect("create list B");
    backend.cmd_barrier(clean, &[], &barrier, &[]);
    assert_eq!(claims(clean), 0, "a first use is taken by one recording only");

    mgr.fault_on(poisoned, CmdFault::MissingImage);
    backend.close_cmd_list(poisoned).expect("close must not refuse a faulted list");
    backend.discard_cmd_list(poisoned);
    assert_eq!(claims(poisoned), 0, "discard gives the claim back");
    assert_eq!(backend.cmd_fault(poisoned), Some(CmdFault::MissingImage));
    assert!(
        backend.queue_submit(QueueKind::Graphics, &[poisoned], &[], &[]).is_err(),
        "a discarded never-submitted recording cannot be submitted"
    );

    backend.close_cmd_list(clean).expect("close list B");
    backend.open_cmd_list(clean).expect("reopen list B for a clean recording");
    backend.cmd_barrier(clean, &[], &barrier, &[]);
    assert_eq!(claims(clean), 1, "the clean recording sees the restored first use and transitions from UNDEFINED");
    backend.close_cmd_list(clean).expect("close list B");
    assert_eq!(backend.cmd_fault(clean), None);
    backend.queue_submit(QueueKind::Graphics, &[clean], &[], &[]).expect("submit list B");
    assert_eq!(claims(clean), 0, "an accepted submit commits the claim");

    backend.open_cmd_list(poisoned).expect("reopen list A");
    backend.cmd_barrier(poisoned, &[], &barrier, &[]);
    assert_eq!(claims(poisoned), 0, "a committed first use is never restored");
    backend.close_cmd_list(poisoned).expect("close list A");

    backend.wait_idle();
    backend.destroy_cmd_list(poisoned);
    backend.destroy_cmd_list(clean);
    backend.destroy_image(image);
    backend.destroy_heap(heap);
}

#[test]
fn reopened_or_destroyed_unsubmitted_list_restores_its_first_use_claims() {
    use vesuvite_gpu_abi::{BarrierLayout, HostBackend, MemoryKind, MemoryPool};

    use crate::VulkanBackend;
    use crate::instance::WindowSurfaceDesc;

    let Some(backend) = require_device(VulkanBackend::new(WindowSurfaceDesc::Headless)) else { return };
    let desc = color_target_desc();
    let (size, _) = backend.resource_allocation_info(&desc);
    let heap = backend
        .create_heap(MemoryKind::Card, MemoryPool::Textures, size.max(1 << 16), true)
        .expect("create texture heap");
    let image = backend
        .create_placed_image(heap, 0, &desc, BarrierLayout::UNDEFINED.0, &[], None)
        .expect("create placed image without a title layout");
    let mgr = backend.cmd_manager();
    let claims = |cmd| mgr.with_slot_mut(cmd, |slot| slot.claimed_first_uses().count()).expect("live list");
    let barrier = [first_use_barrier(image)];

    let cmd = backend.create_cmd_list(QueueKind::Graphics, true).expect("create list");
    backend.cmd_barrier(cmd, &[], &barrier, &[]);
    assert_eq!(claims(cmd), 1);
    backend.close_cmd_list(cmd).expect("close list");
    backend.open_cmd_list(cmd).expect("reopen unsubmitted list");
    assert_eq!(claims(cmd), 0);
    backend.cmd_barrier(cmd, &[], &barrier, &[]);
    assert_eq!(claims(cmd), 1, "reopening an unsubmitted recording restores its first use");
    backend.close_cmd_list(cmd).expect("close list");
    backend.destroy_cmd_list(cmd);

    let next = backend.create_cmd_list(QueueKind::Graphics, true).expect("create next list");
    backend.cmd_barrier(next, &[], &barrier, &[]);
    assert_eq!(claims(next), 1, "destroying an unsubmitted recording restores its first use");
    backend.close_cmd_list(next).expect("close next list");
    backend.destroy_cmd_list(next);
    backend.destroy_image(image);
    backend.destroy_heap(heap);
}

fn unclaimed_placed_image(
    backend: &crate::VulkanBackend,
) -> (vesuvite_gpu_abi::HeapId, vesuvite_gpu_abi::ImageId) {
    use vesuvite_gpu_abi::{BarrierLayout, HostBackend, MemoryKind, MemoryPool};

    let desc = color_target_desc();
    let (size, _) = backend.resource_allocation_info(&desc);
    let heap = backend
        .create_heap(MemoryKind::Card, MemoryPool::Textures, size.max(1 << 16), true)
        .expect("create texture heap");
    let image = backend
        .create_placed_image(heap, 0, &desc, BarrierLayout::UNDEFINED.0, &[], None)
        .expect("create placed image without a title layout");
    (heap, image)
}

#[test]
fn discarded_first_use_refuses_already_recorded_dependent_list_b() {
    use vesuvite_gpu_abi::{CmdFault, HostBackend};

    use crate::VulkanBackend;
    use crate::instance::WindowSurfaceDesc;

    let Some(backend) = require_device(VulkanBackend::new(WindowSurfaceDesc::Headless)) else { return };
    let mgr = backend.cmd_manager();
    let claims = |cmd| mgr.with_slot_mut(cmd, |slot| slot.claimed_first_uses().count()).expect("live list");
    let deps = |cmd| mgr.with_slot_mut(cmd, |slot| slot.depends_on_first_use.len()).expect("live list");
    let record = |image| {
        let cmd = backend.create_cmd_list(QueueKind::Graphics, true).expect("create list");
        backend.cmd_barrier(cmd, &[], &[first_use_barrier(image)], &[]);
        backend.close_cmd_list(cmd).expect("close list");
        cmd
    };
    let submit = |lists: &[vesuvite_gpu_abi::CmdListHandle]| backend.queue_submit(QueueKind::Graphics, lists, &[], &[]);

    let (heap, image) = unclaimed_placed_image(&backend);
    let a = record(image);
    assert_eq!((claims(a), deps(a)), (1, 0), "A takes the first use");
    let b = record(image);
    assert_eq!((claims(b), deps(b)), (0, 1), "B's barrier relies on A's pending claim");
    assert_eq!(backend.cmd_fault(b), None, "A's claim is still pending");
    assert!(submit(&[b]).is_err(), "B alone would run before A's transition from UNDEFINED");

    backend.discard_cmd_list(a);
    assert_eq!(claims(a), 0, "discard gives A's claim back");
    assert_eq!(backend.cmd_fault(b), Some(CmdFault::MissingImage), "B relied on a revoked claim");
    assert!(submit(&[b]).is_err(), "B as originally recorded is refused");
    assert_eq!(deps(b), 1, "a refused submit leaves B's recording as it was");

    let c = record(image);
    assert_eq!(claims(c), 1, "a fresh recording sees the restored first use and leaves UNDEFINED");
    assert_eq!(backend.cmd_fault(c), None);
    submit(&[c]).expect("submit C");
    assert_eq!(claims(c), 0, "an accepted submit commits the claim");
    let after = record(image);
    assert_eq!((claims(after), deps(after)), (0, 0), "a committed first use is neither claimed nor relied on");

    let (heap2, image2) = unclaimed_placed_image(&backend);
    let a2 = record(image2);
    let b2 = record(image2);
    assert_eq!((claims(a2), deps(b2)), (1, 1));
    assert!(submit(&[b2, a2]).is_err(), "B ahead of A in its batch runs before the transition");
    submit(&[a2, b2]).expect("A then B in one batch");
    assert_eq!((claims(a2), deps(b2)), (0, 0), "the batch commits A's claim and B's reliance");
    assert_eq!(backend.cmd_fault(b2), None);
    let after2 = record(image2);
    assert_eq!(claims(after2), 0, "A's first use was committed by the batch");

    backend.wait_idle();
    for cmd in [a, b, c, after, a2, b2, after2] {
        backend.destroy_cmd_list(cmd);
    }
    backend.destroy_image(image);
    backend.destroy_image(image2);
    backend.destroy_heap(heap);
    backend.destroy_heap(heap2);
}

#[test]
fn alias_rearm_before_submit_does_not_revoke_pending_first_use_batch() {
    use vesuvite_gpu_abi::{AliasedResource, HostBackend, LegacyBarrier};

    use crate::VulkanBackend;
    use crate::instance::WindowSurfaceDesc;

    let Some(backend) = require_device(VulkanBackend::new(WindowSurfaceDesc::Headless)) else { return };
    let mgr = backend.cmd_manager();
    let claims = |cmd| mgr.with_slot_mut(cmd, |slot| slot.claimed_first_uses().count()).expect("live list");
    let deps = |cmd| mgr.with_slot_mut(cmd, |slot| slot.depends_on_first_use.len()).expect("live list");
    let submit = |lists: &[vesuvite_gpu_abi::CmdListHandle]| backend.queue_submit(QueueKind::Graphics, lists, &[], &[]);
    let (heap, image) = unclaimed_placed_image(&backend);
    let record = |alias_first: bool| {
        let cmd = backend.create_cmd_list(QueueKind::Graphics, true).expect("create list");
        if alias_first {
            backend.cmd_legacy_barriers(
                cmd,
                &[LegacyBarrier::Aliasing { before: None, after: Some(AliasedResource::Image(image)) }],
            );
        }
        backend.cmd_barrier(cmd, &[], &[first_use_barrier(image)], &[]);
        backend.close_cmd_list(cmd).expect("close list");
        cmd
    };

    let a = record(false);
    let b = record(false);
    assert_eq!((claims(a), deps(b)), (1, 1), "A takes the first use and B relies on it");
    let c = record(true);
    assert_eq!((claims(c), deps(c)), (1, 0), "C's aliasing barrier makes its own barrier a fresh handover from UNDEFINED");
    assert_eq!(backend.cmd_fault(b), None, "C's later aliasing barrier does not revoke A's pending claim");
    assert!(submit(&[b]).is_err(), "B alone still runs before A's transition");

    submit(&[a, b]).expect("A supplies B's first use in the same batch");
    assert_eq!((claims(a), deps(b)), (0, 0), "the batch commits A's claim and B's reliance");
    assert_eq!(backend.cmd_fault(b), None);
    assert_eq!(backend.cmd_fault(c), None, "committing A leaves C's newer claim pending");
    assert_eq!(claims(c), 1);
    let d = record(false);
    assert_eq!((claims(d), deps(d)), (0, 1), "the next recording relies on C's pending claim, not A's committed one");
    submit(&[c, d]).expect("C then D in one batch");
    let after = record(false);
    assert_eq!((claims(after), deps(after)), (0, 0), "C's first use was committed by its batch");

    backend.wait_idle();
    for cmd in [a, b, c, d, after] {
        backend.destroy_cmd_list(cmd);
    }
    backend.destroy_image(image);
    backend.destroy_heap(heap);
}

#[test]
fn discarded_alias_handover_preserves_prior_committed_generation_for_next_list() {
    use vesuvite_gpu_abi::{AliasedResource, HostBackend, LegacyBarrier};

    use crate::VulkanBackend;
    use crate::instance::WindowSurfaceDesc;

    let Some(backend) = require_device(VulkanBackend::new(WindowSurfaceDesc::Headless)) else { return };
    let mgr = backend.cmd_manager();
    let claims = |cmd| mgr.with_slot_mut(cmd, |slot| slot.claimed_first_uses().count()).expect("live list");
    let deps = |cmd| mgr.with_slot_mut(cmd, |slot| slot.depends_on_first_use.len()).expect("live list");
    let rearms = |cmd| mgr.with_slot_mut(cmd, rearm_count).expect("live list");
    let submit = |lists: &[vesuvite_gpu_abi::CmdListHandle]| backend.queue_submit(QueueKind::Graphics, lists, &[], &[]);
    let (heap, image) = unclaimed_placed_image(&backend);
    let record = |alias: bool, barrier: bool| {
        let cmd = backend.create_cmd_list(QueueKind::Graphics, true).expect("create list");
        if alias {
            backend.cmd_legacy_barriers(
                cmd,
                &[LegacyBarrier::Aliasing { before: None, after: Some(AliasedResource::Image(image)) }],
            );
        }
        if barrier {
            backend.cmd_barrier(cmd, &[], &[first_use_barrier(image)], &[]);
        }
        backend.close_cmd_list(cmd).expect("close list");
        cmd
    };

    let a = record(false, true);
    assert_eq!(claims(a), 1, "A takes the first use");
    submit(&[a]).expect("submit A");
    assert_eq!(claims(a), 0, "A's first use is committed");

    let mut lists = vec![a];
    for with_barrier in [false, true] {
        let c = record(true, with_barrier);
        assert_eq!(rearms(c), 1, "C's aliasing barrier rearms the image");
        assert_eq!(claims(c), usize::from(with_barrier), "C's own barrier is a fresh handover from UNDEFINED");
        backend.discard_cmd_list(c);
        assert_eq!((claims(c), rearms(c)), (0, 0), "discard gives back C's claim and rearm");

        let d = record(false, true);
        assert_eq!(
            (claims(d), deps(d)),
            (0, 0),
            "with_barrier={with_barrier}: D keeps A's committed contents instead of transitioning from UNDEFINED"
        );
        assert_eq!(backend.cmd_fault(d), None);
        submit(&[d]).expect("submit D");
        lists.extend([c, d]);
    }

    let c = record(true, true);
    submit(&[c]).expect("submit C's handover");
    assert_eq!((claims(c), rearms(c)), (0, 0), "an accepted submit commits the handover and keeps no rearm to undo");
    let after = record(false, true);
    assert_eq!((claims(after), deps(after)), (0, 0), "C's committed handover is the image's generation");
    lists.extend([c, after]);

    backend.wait_idle();
    for cmd in lists {
        backend.destroy_cmd_list(cmd);
    }
    backend.destroy_image(image);
    backend.destroy_heap(heap);
}

fn rearm_count(slot: &mut super::CmdListSlot) -> usize {
    slot.first_use_ops.iter().filter(|(_, op)| matches!(op, super::RecordedFirstUseOp::Rearm(_))).count()
}

#[test]
fn out_of_order_discard_of_two_alias_handovers_preserves_committed_generation() {
    use vesuvite_gpu_abi::{AliasedResource, HostBackend, LegacyBarrier};

    use crate::VulkanBackend;
    use crate::instance::WindowSurfaceDesc;

    let Some(backend) = require_device(VulkanBackend::new(WindowSurfaceDesc::Headless)) else { return };
    let mgr = backend.cmd_manager();
    let claims = |cmd| mgr.with_slot_mut(cmd, |slot| slot.claimed_first_uses().count()).expect("live list");
    let deps = |cmd| mgr.with_slot_mut(cmd, |slot| slot.depends_on_first_use.len()).expect("live list");
    let rearms = |cmd| mgr.with_slot_mut(cmd, rearm_count).expect("live list");
    let submit = |lists: &[vesuvite_gpu_abi::CmdListHandle]| backend.queue_submit(QueueKind::Graphics, lists, &[], &[]);
    let (heap, image) = unclaimed_placed_image(&backend);
    let record = |alias: bool, barrier: bool| {
        let cmd = backend.create_cmd_list(QueueKind::Graphics, true).expect("create list");
        if alias {
            backend.cmd_legacy_barriers(
                cmd,
                &[LegacyBarrier::Aliasing { before: None, after: Some(AliasedResource::Image(image)) }],
            );
        }
        if barrier {
            backend.cmd_barrier(cmd, &[], &[first_use_barrier(image)], &[]);
        }
        backend.close_cmd_list(cmd).expect("close list");
        cmd
    };

    let a = record(false, true);
    assert_eq!(claims(a), 1, "A takes the first use");
    submit(&[a]).expect("submit A");
    let mut lists = vec![a];

    for c_first in [true, false] {
        let c = record(true, true);
        let d = record(true, true);
        assert_eq!((rearms(c), claims(c), deps(c)), (1, 1, 0), "C's rearm makes its barrier a handover from UNDEFINED");
        assert_eq!((rearms(d), claims(d), deps(d)), (1, 1, 0), "D's rearm makes its barrier a fresh handover too");
        let (first, second) = if c_first { (c, d) } else { (d, c) };
        backend.discard_cmd_list(first);
        assert_eq!((claims(first), rearms(first)), (0, 0), "c_first={c_first}: discard gives back the first handover");
        assert_eq!(backend.cmd_fault(second), None, "c_first={c_first}: the other handover relied on neither");
        backend.discard_cmd_list(second);
        assert_eq!((claims(second), rearms(second)), (0, 0), "c_first={c_first}: discard gives back the second handover");

        let e = record(false, true);
        assert_eq!(
            (claims(e), deps(e)),
            (0, 0),
            "c_first={c_first}: neither handover ran, so E keeps A's committed contents instead of leaving UNDEFINED"
        );
        assert_eq!(backend.cmd_fault(e), None);
        submit(&[e]).expect("submit E");
        lists.extend([c, d, e]);
    }

    let c = record(true, false);
    assert_eq!((rearms(c), claims(c)), (1, 0), "C only rearms the image");
    submit(&[c]).expect("submit C's rearm");
    assert_eq!(rearms(c), 0, "an accepted submit commits the rearm");
    let d = record(false, true);
    assert_eq!((claims(d), deps(d)), (1, 0), "C's committed rearm leaves the contents undefined, so D's barrier leaves UNDEFINED");
    submit(&[d]).expect("submit D");
    let after = record(false, true);
    assert_eq!((claims(after), deps(after)), (0, 0), "D's committed first use is the image's generation");
    lists.extend([c, d, after]);

    let pending_c = record(true, true);
    let alias_d = record(true, false);
    assert_eq!((rearms(pending_c), claims(pending_c), deps(pending_c)), (1, 1, 0));
    assert_eq!((rearms(alias_d), claims(alias_d), deps(alias_d)), (1, 0, 0));
    submit(&[alias_d]).expect("submit alias-only D while C remains unsubmitted");
    let ordinary_e = record(false, true);
    assert_eq!(
        (claims(ordinary_e), deps(ordinary_e)),
        (1, 0),
        "D's accepted handover supersedes pending C so E claims from UNDEFINED independently"
    );
    assert_eq!(backend.cmd_fault(ordinary_e), None);
    submit(&[ordinary_e]).expect("submit E independently while C is still pending");
    backend.discard_cmd_list(pending_c);
    let ordinary_f = record(false, true);
    assert_eq!(
        (claims(ordinary_f), deps(ordinary_f)),
        (0, 0),
        "discarding superseded C after E submitted preserves E's committed generation"
    );
    lists.extend([pending_c, alias_d, ordinary_e, ordinary_f]);

    backend.wait_idle();
    for cmd in lists {
        backend.destroy_cmd_list(cmd);
    }
    backend.destroy_image(image);
    backend.destroy_heap(heap);
}

#[test]
fn submit_admission_refuses_list_with_latched_fault() {
    use vesuvite_gpu_abi::{CmdFault, HostBackend};

    use crate::VulkanBackend;
    use crate::instance::WindowSurfaceDesc;

    let Some(backend) = require_device(VulkanBackend::new(WindowSurfaceDesc::Headless)) else { return };
    let (heap, image) = unclaimed_placed_image(&backend);
    let cmd = backend.create_cmd_list(QueueKind::Graphics, true).expect("create open graphics cmd list");
    backend.cmd_barrier(cmd, &[], &[first_use_barrier(image)], &[]);
    backend.cmd_manager().fault_on(cmd, CmdFault::MissingBuffer);
    backend.close_cmd_list(cmd).expect("close must not refuse a faulted list");
    assert!(
        backend.queue_submit(QueueKind::Graphics, &[cmd], &[], &[]).is_err(),
        "submit admission refuses a recording that latched a fault"
    );
    let claims = backend.cmd_manager().with_slot_mut(cmd, |slot| slot.claimed_first_uses().count());
    assert_eq!(claims, Some(1), "a refused submit commits none of the recording's first uses");

    backend.open_cmd_list(cmd).expect("reopen clears the fault");
    backend.close_cmd_list(cmd).expect("close clean cmd list");
    backend.queue_submit(QueueKind::Graphics, &[cmd], &[], &[]).expect("a clean recording submits");

    backend.wait_idle();
    backend.destroy_cmd_list(cmd);
    backend.destroy_image(image);
    backend.destroy_heap(heap);
}

#[test]
fn discard_cmd_list_releases_recording_leases() {
    use vesuvite_gpu_abi::{HostBackend, QueryKind};

    use crate::VulkanBackend;
    use crate::instance::WindowSurfaceDesc;

    let Some(backend) = require_device(VulkanBackend::new(WindowSurfaceDesc::Headless)) else { return };
    let mgr = backend.cmd_manager();
    let (heap, image) = unclaimed_placed_image(&backend);
    let pool = backend.create_query_pool(QueryKind::Timestamp, 4).expect("create timestamp pool");
    let held = |cmd| {
        mgr.with_slot_mut(cmd, |slot| {
            (slot.written_queries.len(), slot.claimed_first_uses().count())
        })
        .expect("live list")
    };

    let cmd = backend.create_cmd_list(QueueKind::Graphics, true).expect("create list");
    backend.cmd_write_timestamp(cmd, pool, 0);
    backend.cmd_barrier(cmd, &[], &[first_use_barrier(image)], &[]);
    backend.close_cmd_list(cmd).expect("close list");
    assert_eq!(held(cmd), (1, 1), "the closed recording holds its query write and first use");

    let buf = backend.cmd_manager().raw_cmd_buf(cmd).expect("live list");
    super::lifecycle::RELEASED_RINGS.with(|r| r.borrow_mut().clear());
    backend.discard_cmd_list(cmd);
    assert_eq!(held(cmd), (0, 0), "discard gives back the query write and first use without a reopen");
    assert!(
        super::lifecycle::RELEASED_RINGS.with(|r| r.borrow().contains(&buf)),
        "discard releases the recording's internal ring leases"
    );
    assert!(
        backend.queue_submit(QueueKind::Graphics, &[cmd], &[], &[]).is_err(),
        "a discarded never-submitted recording cannot be submitted"
    );

    let next = backend.create_cmd_list(QueueKind::Graphics, true).expect("create next list");
    backend.cmd_barrier(next, &[], &[first_use_barrier(image)], &[]);
    assert_eq!(held(next).1, 1, "the next recording takes the given-back first use");
    backend.close_cmd_list(next).expect("close next list");

    backend.open_cmd_list(cmd).expect("a discarded list reopens");
    backend.close_cmd_list(cmd).expect("close reopened list");
    backend.destroy_cmd_list(cmd);
    backend.destroy_cmd_list(next);
    backend.destroy_query_pool(pool);
    backend.destroy_image(image);
    backend.destroy_heap(heap);
}

#[test]
fn destroyed_target_after_begin_rendering_ends_scope_and_latches_image_destroyed() {
    use vesuvite_gpu_abi::{BarrierLayout, CmdFault, HostBackend, MemoryPool};

    use crate::VulkanBackend;
    use crate::instance::WindowSurfaceDesc;

    let Some(backend) = require_device(VulkanBackend::new(WindowSurfaceDesc::Headless)) else { return };
    let rt = backend
        .create_image(MemoryPool::Textures, &color_target_desc(), BarrierLayout::UNDEFINED.0, &[], None)
        .expect("create render target");
    let cmd = backend.create_cmd_list(QueueKind::Graphics, true).expect("create open graphics cmd list");
    backend.cmd_set_render_targets(cmd, &[(rt, color_rtv())], None);
    let mgr = backend.cmd_manager();
    let held = mgr
        .with_slot_mut(cmd, |slot| slot.render_targets[0].as_ref().map(|t| t.image.clone()))
        .flatten()
        .expect("the binding holds the image record");
    assert_eq!(mgr.with_slot_mut(cmd, |slot| mgr.ensure_rendering_slot(slot)), Some(true));
    assert_eq!(mgr.with_slot_mut(cmd, |slot| slot.rendering_active), Some(true));
    assert_eq!(mgr.with_slot_mut(cmd, |slot| mgr.ensure_rendering_slot(slot)), Some(true), "an active pass keeps rendering");

    backend.destroy_image(rt);
    assert!(held.is_destroyed(), "destroy marks the record as it leaves the table");
    assert_eq!(std::sync::Arc::strong_count(&held.0), 3, "the binding and the recording still hold the record");

    let began = mgr.with_slot_mut(cmd, |slot| mgr.ensure_rendering_slot(slot));
    assert_eq!(began, Some(false), "an active pass over a destroyed target refuses the draw");
    assert_eq!(backend.cmd_fault(cmd), Some(CmdFault::ImageDestroyed));
    assert_eq!(mgr.with_slot_mut(cmd, |slot| slot.rendering_active), Some(false), "the pass is ended");

    backend.cmd_set_render_targets(cmd, &[], None);
    assert_eq!(
        std::sync::Arc::strong_count(&held.0),
        2,
        "the recording keeps the image and its views alive after the binding is dropped"
    );
    backend.close_cmd_list(cmd).expect("close must not refuse a faulted list");
    backend.destroy_cmd_list(cmd);
    assert_eq!(std::sync::Arc::strong_count(&held.0), 1, "only the test's hold is left");
    drop(held);
}

#[test]
fn clear_view_failure_latches_instead_of_dropping_the_clear() {
    use vesuvite_gpu_abi::{BackendError, BarrierLayout, CmdFault, HostBackend, MemoryPool};

    use crate::VulkanBackend;
    use crate::instance::WindowSurfaceDesc;

    let Some(backend) = require_device(VulkanBackend::new(WindowSurfaceDesc::Headless)) else { return };
    let image = backend
        .create_image(MemoryPool::Textures, &color_target_desc(), BarrierLayout::UNDEFINED.0, &[], None)
        .expect("create render target");
    let mgr = backend.cmd_manager();
    let target = mgr.resources.image_ref(image).expect("live image");
    let refused = || Err(BackendError::InvalidArgument("view refused".into()));

    let cmd = backend.create_cmd_list(QueueKind::Graphics, true).expect("create list");
    let view = mgr.with_slot_mut(cmd, |slot| super::CmdManager::clear_view(slot, &target, |_| refused()));
    assert_eq!(view, Some(None));
    assert_eq!(backend.cmd_fault(cmd), Some(CmdFault::MissingImage), "a live image whose view fails latches MissingImage");
    backend.close_cmd_list(cmd).expect("close faulted list");

    backend.open_cmd_list(cmd).expect("reopen list");
    let made = mgr.with_slot_mut(cmd, |slot| {
        super::CmdManager::clear_view(slot, &target, |t| {
            mgr.resources.held_image_view(
                t,
                vk::ImageViewType::TYPE_2D,
                vk::Format::R8G8B8A8_UNORM,
                vk::ImageAspectFlags::COLOR,
                0,
                1,
                0,
                1,
                vk::ComponentMapping::default(),
            )
        })
    });
    assert!(made.flatten().is_some(), "a live image's clear view is made");
    assert_eq!(backend.cmd_fault(cmd), None);
    assert_eq!(std::sync::Arc::strong_count(&target.0), 3, "the recording keeps the cleared image alive");

    backend.destroy_image(image);
    let view = mgr.with_slot_mut(cmd, |slot| {
        super::CmdManager::clear_view(slot, &target, |t| {
            mgr.resources.held_image_view(
                t,
                vk::ImageViewType::TYPE_2D,
                vk::Format::R8G8B8A8_UNORM,
                vk::ImageAspectFlags::COLOR,
                0,
                1,
                0,
                1,
                vk::ComponentMapping::default(),
            )
        })
    });
    assert_eq!(view, Some(None), "a destroyed image gets no view");
    assert_eq!(backend.cmd_fault(cmd), Some(CmdFault::ImageDestroyed));
    backend.close_cmd_list(cmd).expect("close faulted list");
    backend.destroy_cmd_list(cmd);
    assert_eq!(std::sync::Arc::strong_count(&target.0), 1);
}

#[test]
fn clamp_fault_counters_are_distinct_and_named() {
    use super::passes::{BUDGET_OOM, SCRATCH_OOM, UNADDRESSABLE};
    use vesuvite_core::FaultKind;
    assert_eq!(SCRATCH_OOM.name(), "scratch_oom");
    assert_eq!(BUDGET_OOM.name(), "budget_oom");
    assert_eq!(UNADDRESSABLE.name(), "unaddressable");
    for counter in [&SCRATCH_OOM, &BUDGET_OOM, &UNADDRESSABLE] {
        assert_eq!(counter.subsystem(), "vk.indirect");
        assert_eq!(counter.kind(), FaultKind::Fault);
    }
    assert!(!std::ptr::eq(&SCRATCH_OOM, &BUDGET_OOM));
    assert!(!std::ptr::eq(&SCRATCH_OOM, &UNADDRESSABLE));
    assert!(!std::ptr::eq(&BUDGET_OOM, &UNADDRESSABLE));
}

#[test]
fn required_clamp_with_unaddressable_args_refuses_instead_of_running_raw_args() {
    use vesuvite_gpu_abi::{CmdFault, HostBackend};

    use super::draws::ClampRefusal;
    use crate::VulkanBackend;
    use crate::instance::WindowSurfaceDesc;

    let Some(backend) = require_device(VulkanBackend::new(WindowSurfaceDesc::Headless)) else { return };
    let mgr = backend.cmd_manager();
    let args = mgr
        .resources
        .create_buffer_no_zero(super::MemoryKind::Card, vesuvite_gpu_abi::MemoryPool::Copies, 256, true, false)
        .expect("create argument buffer");
    let mut unaddressable = mgr.resources.get_buffer(args).expect("live argument buffer");
    unaddressable.gpu_va = 0;

    let cmd = backend.create_cmd_list(QueueKind::Graphics, true).expect("create list");
    let clamped = mgr.with_slot_mut(cmd, |slot| mgr.clamp_indirect_args(slot, 0, 16, 1, &unaddressable, 0, None));
    assert_eq!(clamped.map(|r| r.map(|_| ())), Some(Err(ClampRefusal::Unaddressable)));
    assert_eq!(backend.cmd_fault(cmd), Some(CmdFault::MissingBuffer), "an unaddressable required clamp latches the list");
    backend.close_cmd_list(cmd).expect("close faulted list");
    backend.destroy_cmd_list(cmd);

    for kind in [0, 1, 2, 10] {
        let cmd = backend.create_cmd_list(QueueKind::Graphics, true).expect("create list");
        let source = mgr.with_slot_mut(cmd, |slot| {
            mgr.draw_indirect_source(slot, Some(kind), "test", 16, 1, &unaddressable, 0, None)
        });
        assert_eq!(source, Some(None), "clamp kind {kind}: the raw argument buffer must not be handed to the draw");
        assert_eq!(backend.cmd_fault(cmd), Some(CmdFault::MissingBuffer));
        backend.close_cmd_list(cmd).expect("close faulted list");
        backend.destroy_cmd_list(cmd);
    }
    backend.destroy_buffer(args);
}

#[test]
fn clamp_scratch_oom_latches_but_query_scratch_oom_is_a_local_refusal() {
    use vesuvite_gpu_abi::{BackendError, CmdFault, HostBackend};

    use super::draws::ClampRefusal;
    use super::passes::ScratchAllocError;
    use crate::VulkanBackend;
    use crate::instance::WindowSurfaceDesc;

    let Some(backend) = require_device(VulkanBackend::new(WindowSurfaceDesc::Headless)) else { return };
    let mgr = backend.cmd_manager();
    let oom = |_bytes: u64| -> Result<vesuvite_gpu_abi::BufferId, BackendError> {
        Err(BackendError::InvalidArgument("injected scratch oom".into()))
    };

    let cmd = backend.create_cmd_list(QueueKind::Graphics, true).expect("create list");
    let allocated = mgr.with_slot_mut(cmd, |slot| mgr.ensure_dispatch_scratch_with(slot, 256, oom).map(|_| ()));
    assert_eq!(allocated, Some(Err(ScratchAllocError::Oom)));
    assert_eq!(backend.cmd_fault(cmd), None, "the shared allocator never applies a fault policy");

    let query = mgr.with_slot_mut(cmd, |slot| mgr.query_scratch_with(slot, 256, oom).is_none());
    assert_eq!(query, Some(true), "a query scratch OOM is refused locally");
    assert_eq!(backend.cmd_fault(cmd), None, "a query scratch OOM must not latch MissingBuffer");

    let clamp = mgr.with_slot_mut(cmd, |slot| mgr.clamp_scratch_with(slot, 256, oom).map(|_| ()));
    assert_eq!(clamp, Some(Err(ClampRefusal::ScratchOom)));
    assert_eq!(backend.cmd_fault(cmd), Some(CmdFault::MissingBuffer), "a clamp scratch OOM latches the list");
    backend.close_cmd_list(cmd).expect("close faulted list");
    backend.destroy_cmd_list(cmd);
}

fn img_range(mip: u32) -> vk::ImageSubresourceRange {
    vk::ImageSubresourceRange {
        aspect_mask: vk::ImageAspectFlags::COLOR,
        base_mip_level: mip,
        level_count: 1,
        base_array_layer: 0,
        layer_count: 1,
    }
}

fn copy_to_cs() -> vk::MemoryBarrier2<'static> {
    mem_b(
        vk::PipelineStageFlags2::COPY,
        vk::AccessFlags2::TRANSFER_WRITE,
        vk::PipelineStageFlags2::COMPUTE_SHADER,
        vk::AccessFlags2::SHADER_READ,
    )
}

#[test]
fn global_global_chain_widens_in_place() {
    let copy = vk::PipelineStageFlags2::COPY;
    let cs = vk::PipelineStageFlags2::COMPUTE_SHADER;
    let mut state = LazyBarrierState::default();
    assert!(state.push_memory(copy_to_cs(), false));
    let next = mem_b(cs, vk::AccessFlags2::SHADER_STORAGE_WRITE, copy, vk::AccessFlags2::TRANSFER_READ);
    assert!(state.close_chains(&[(next, false)], &[], &[]));
    assert_eq!(
        state.pending_mem_masks(),
        vec![(
            copy,
            vk::AccessFlags2::TRANSFER_WRITE,
            cs | copy,
            vk::AccessFlags2::SHADER_READ | vk::AccessFlags2::TRANSFER_READ,
            false,
        )]
    );
}

#[test]
fn global_then_buffer_chain_widens_global_in_place() {
    let cs = vk::PipelineStageFlags2::COMPUTE_SHADER;
    let ps = vk::PipelineStageFlags2::FRAGMENT_SHADER;
    let mut state = LazyBarrierState::default();
    assert!(state.push_memory(copy_to_cs(), false));
    let next = buf_b(7, 0, 64, cs, vk::AccessFlags2::SHADER_STORAGE_WRITE, ps, vk::AccessFlags2::SHADER_READ);
    assert!(state.close_chains(&[], &[next], &[]));
    assert_eq!(state.pending_counts(), (1, 0, 0));
    assert_eq!(
        state.pending_mem_masks()[0],
        (vk::PipelineStageFlags2::COPY, vk::AccessFlags2::TRANSFER_WRITE, cs | ps, vk::AccessFlags2::SHADER_READ, false)
    );
}

#[test]
fn same_buffer_chain_widens_in_place() {
    let copy = vk::PipelineStageFlags2::COPY;
    let cs = vk::PipelineStageFlags2::COMPUTE_SHADER;
    let ps = vk::PipelineStageFlags2::FRAGMENT_SHADER;
    let mut state = LazyBarrierState::default();
    assert!(state.push_buffer(buf_b(7, 0, 256, copy, vk::AccessFlags2::TRANSFER_WRITE, cs, vk::AccessFlags2::SHADER_READ), false));
    let next = buf_b(7, 64, 64, cs, vk::AccessFlags2::SHADER_STORAGE_WRITE, ps, vk::AccessFlags2::SHADER_READ);
    assert!(state.close_chains(&[], &[next], &[]));
    assert_eq!(state.pending_counts(), (0, 1, 0), "a containing range widens in place");
    assert!(state.push_buffer(next, false));
    let (mut mem, mut buf, mut img) = (Vec::new(), Vec::new(), Vec::new());
    assert!(state.take_end(QueueKind::Graphics, true, &mut mem, &mut buf, &mut img));
    assert_eq!(buf.len(), 2);
    assert_eq!((buf[0].offset, buf[0].size), (0, 256));
    assert_eq!((buf[0].src_stage_mask, buf[0].dst_stage_mask), (copy, cs | ps));
}

#[test]
fn same_buffer_non_containing_range_promotes_to_global() {
    let copy = vk::PipelineStageFlags2::COPY;
    let cs = vk::PipelineStageFlags2::COMPUTE_SHADER;
    let ps = vk::PipelineStageFlags2::FRAGMENT_SHADER;
    let mut state = LazyBarrierState::default();
    assert!(state.push_buffer(buf_b(7, 64, 64, copy, vk::AccessFlags2::TRANSFER_WRITE, cs, vk::AccessFlags2::SHADER_READ), false));
    let next = buf_b(7, 0, 256, cs, vk::AccessFlags2::SHADER_STORAGE_WRITE, ps, vk::AccessFlags2::SHADER_READ);
    assert!(state.close_chains(&[], &[next], &[]));
    assert_eq!(state.pending_counts(), (1, 0, 0));
    assert_eq!(
        state.pending_mem_masks(),
        vec![(copy, vk::AccessFlags2::TRANSFER_WRITE, cs | ps, vk::AccessFlags2::SHADER_READ, false)]
    );
}

#[test]
fn same_image_unequal_range_promotes_to_global() {
    let copy = vk::PipelineStageFlags2::COPY;
    let cs = vk::PipelineStageFlags2::COMPUTE_SHADER;
    let ps = vk::PipelineStageFlags2::FRAGMENT_SHADER;
    let general = vk::ImageLayout::GENERAL;
    let pending = img_b(9, general, general, copy, vk::AccessFlags2::TRANSFER_WRITE, cs, vk::AccessFlags2::SHADER_READ);
    let next = img_b(9, general, general, cs, vk::AccessFlags2::SHADER_STORAGE_WRITE, ps, vk::AccessFlags2::SHADER_READ);

    let mut equal = LazyBarrierState::default();
    assert_eq!(equal.push_image(pending, false), PushImageStatus::Queued);
    assert!(equal.close_chains(&[], &[], &[(next, false)]));
    assert_eq!(equal.pending_counts(), (0, 0, 1), "an equal range widens in place");

    let mut unequal = LazyBarrierState::default();
    assert_eq!(unequal.push_image(pending, false), PushImageStatus::Queued);
    let other_mip = next.subresource_range(img_range(1));
    assert!(unequal.close_chains(&[], &[], &[(other_mip, false)]));
    assert_eq!(unequal.pending_counts(), (1, 0, 0));
    assert_eq!(
        unequal.pending_mem_masks(),
        vec![(copy, vk::AccessFlags2::TRANSFER_WRITE, cs | ps, vk::AccessFlags2::SHADER_READ, false)]
    );
}

#[test]
fn buffer_then_global_chain_promotes_to_global_alias_safe() {
    let all = vk::PipelineStageFlags2::ALL_COMMANDS;
    let copy = vk::PipelineStageFlags2::COPY;
    let cs = vk::PipelineStageFlags2::COMPUTE_SHADER;
    let mrw = vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE;
    let pending = buf_b(7, 0, vk::WHOLE_SIZE, copy, vk::AccessFlags2::TRANSFER_WRITE, cs, vk::AccessFlags2::SHADER_READ);

    let mut state = LazyBarrierState::default();
    assert!(state.push_buffer(pending, false));
    let pinned_global = mem_b(cs, vk::AccessFlags2::SHADER_WRITE, all, mrw);
    assert!(state.close_chains(&[(pinned_global, true)], &[], &[]));
    assert_eq!(
        state.pending_mem_masks(),
        vec![(copy, vk::AccessFlags2::TRANSFER_WRITE, cs | all, vk::AccessFlags2::SHADER_READ | mrw, true)],
        "the promoted entry takes the incoming pin so its ALL_COMMANDS destination is never narrowed"
    );
    assert!(state.push_memory(pinned_global, true));
    let (mut mem, mut buf, mut img) = (Vec::new(), Vec::new(), Vec::new());
    assert!(state.take_flush(BarrierDomain::Compute, QueueKind::Graphics, true, &mut mem, &mut buf, &mut img));
    assert!(buf.is_empty());
    assert!(mem.iter().all(|m| m.dst_stage_mask.contains(all)));

    let mut aliased = LazyBarrierState::default();
    assert!(aliased.push_buffer(pending, false));
    let (ss, sa, ds, da) = aliasing_masks();
    assert!(aliased.close_chains(&[(mem_b(ss, sa, ds, da), true)], &[], &[]));
    assert_eq!(aliased.pending_counts(), (0, 1, 0), "an aliasing barrier's own ALL_COMMANDS source already covers the chain");
}

#[test]
fn cross_resource_chain_promotes() {
    let copy = vk::PipelineStageFlags2::COPY;
    let cs = vk::PipelineStageFlags2::COMPUTE_SHADER;
    let ps = vk::PipelineStageFlags2::FRAGMENT_SHADER;
    let general = vk::ImageLayout::GENERAL;
    let tw = vk::AccessFlags2::TRANSFER_WRITE;
    let sr = vk::AccessFlags2::SHADER_READ;
    let ssw = vk::AccessFlags2::SHADER_STORAGE_WRITE;
    let p_buf = buf_b(7, 0, vk::WHOLE_SIZE, copy, tw, cs, sr);
    let p_img = img_b(9, general, general, copy, tw, cs, sr);
    let i_buf = buf_b(8, 0, vk::WHOLE_SIZE, cs, ssw, ps, sr);
    let i_img = img_b(10, general, general, cs, ssw, ps, sr);
    let promoted = vec![(copy, tw, cs | ps, sr, false)];

    let mut buf_to_buf = LazyBarrierState::default();
    assert!(buf_to_buf.push_buffer(p_buf, false));
    assert!(buf_to_buf.close_chains(&[], &[i_buf], &[]));
    assert_eq!((buf_to_buf.pending_counts(), buf_to_buf.pending_mem_masks()), ((1, 0, 0), promoted.clone()));

    let mut img_to_buf = LazyBarrierState::default();
    assert_eq!(img_to_buf.push_image(p_img, false), PushImageStatus::Queued);
    assert!(img_to_buf.close_chains(&[], &[i_buf], &[]));
    assert_eq!((img_to_buf.pending_counts(), img_to_buf.pending_mem_masks()), ((1, 0, 0), promoted.clone()));

    let mut buf_to_img = LazyBarrierState::default();
    assert!(buf_to_img.push_buffer(p_buf, false));
    assert!(buf_to_img.close_chains(&[], &[], &[(i_img, false)]));
    assert_eq!((buf_to_img.pending_counts(), buf_to_img.pending_mem_masks()), ((1, 0, 0), promoted));
}

#[test]
fn layout_or_qfi_chain_splits() {
    let copy = vk::PipelineStageFlags2::COPY;
    let cs = vk::PipelineStageFlags2::COMPUTE_SHADER;
    let ps = vk::PipelineStageFlags2::FRAGMENT_SHADER;
    let none = vk::PipelineStageFlags2::NONE;
    let general = vk::ImageLayout::GENERAL;
    let ssw = vk::AccessFlags2::SHADER_STORAGE_WRITE;
    let sr = vk::AccessFlags2::SHADER_READ;
    let splits = |state: &mut LazyBarrierState, mem: &[(vk::MemoryBarrier2<'static>, bool)], buf: &[vk::BufferMemoryBarrier2<'static>], img: &[(vk::ImageMemoryBarrier2<'static>, bool)]| {
        let split = state.needs_ordered_split(mem, buf, img);
        assert_eq!(state.close_chains(mem, buf, img), !split, "closure refuses exactly what needs a split");
        split
    };

    let mut transition = LazyBarrierState::default();
    let to_copy_src = img_b(9, general, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, cs, ssw, copy, vk::AccessFlags2::TRANSFER_READ);
    assert_eq!(transition.push_image(to_copy_src, false), PushImageStatus::Queued);
    let covered = mem_b(copy, vk::AccessFlags2::TRANSFER_READ, copy, vk::AccessFlags2::TRANSFER_READ);
    assert!(splits(&mut transition, &[(covered, false)], &[], &[]), "a pending transition splits even when its destination covers the next barrier");

    let release = buf_b(7, 0, vk::WHOLE_SIZE, cs, ssw, none, vk::AccessFlags2::NONE)
        .src_queue_family_index(0)
        .dst_queue_family_index(1);
    let mut pure = LazyBarrierState::default();
    assert!(pure.push_memory(copy_to_cs(), false));
    assert!(splits(&mut pure, &[], &[release], &[]), "an incoming release half splits");

    let acquire = buf_b(7, 0, vk::WHOLE_SIZE, none, vk::AccessFlags2::NONE, cs, sr)
        .src_queue_family_index(1)
        .dst_queue_family_index(0);
    let mut acquired = LazyBarrierState::default();
    assert!(acquired.push_buffer(acquire, false));
    assert!(splits(&mut acquired, &[(mem_b(cs, ssw, ps, sr), false)], &[], &[]), "a pending acquire half splits");

    let ignored_half = buf_b(7, 0, vk::WHOLE_SIZE, cs, ssw, ps, sr).dst_queue_family_index(0);
    let mut ignored = LazyBarrierState::default();
    assert!(ignored.push_memory(copy_to_cs(), false));
    assert!(splits(&mut ignored, &[], &[ignored_half], &[]), "an ignored half against a named family is a transfer");

    let undefined = img_b(9, vk::ImageLayout::UNDEFINED, vk::ImageLayout::UNDEFINED, cs, ssw, ps, sr);
    let mut discard = LazyBarrierState::default();
    assert!(discard.push_memory(copy_to_cs(), false));
    assert!(splits(&mut discard, &[], &[], &[(undefined, false)]), "an UNDEFINED source discards contents, so it orders like a transition");

    let unchained = img_b(9, general, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, ps, ssw, copy, vk::AccessFlags2::TRANSFER_READ);
    let mut apart = LazyBarrierState::default();
    assert!(apart.push_memory(copy_to_cs(), false));
    assert!(!splits(&mut apart, &[], &[], &[(unchained, false)]), "an unchained transition shares the batch");
}

#[test]
fn scoped_coverage_rejects_buffer_covering_global() {
    let buffer = vk::Buffer::from_raw(7);
    let image = vk::Image::from_raw(9);
    let whole = Scope::Buf { buffer, off: 0, size: vk::WHOLE_SIZE };
    let part = Scope::Buf { buffer, off: 64, size: 64 };
    let mip0 = Scope::Img { image, range: img_range(0) };
    let mip1 = Scope::Img { image, range: img_range(1) };
    assert!(scope_covers(Scope::Global, whole) && scope_covers(Scope::Global, mip0) && scope_covers(Scope::Global, Scope::Global));
    assert!(!scope_covers(whole, Scope::Global), "a buffer never covers global memory");
    assert!(!scope_covers(mip0, Scope::Global));
    assert!(scope_covers(whole, part) && !scope_covers(part, whole));
    assert!(!scope_covers(whole, Scope::Buf { buffer: vk::Buffer::from_raw(8), off: 0, size: 64 }));
    assert!(scope_covers(mip0, mip0) && !scope_covers(mip0, mip1));
    assert!(!scope_covers(whole, mip0) && !scope_covers(mip0, whole));

    let cs = vk::PipelineStageFlags2::COMPUTE_SHADER;
    let ps = vk::PipelineStageFlags2::FRAGMENT_SHADER;
    let copy = vk::PipelineStageFlags2::COPY;
    let sr = vk::AccessFlags2::SHADER_READ;
    let next = mem_b(cs, vk::AccessFlags2::SHADER_STORAGE_WRITE, cs, sr);
    let mut buffered = LazyBarrierState::default();
    assert!(buffered.push_buffer(buf_b(7, 0, vk::WHOLE_SIZE, copy, vk::AccessFlags2::TRANSFER_WRITE, cs | ps, sr), false));
    assert!(buffered.close_chains(&[(next, false)], &[], &[]));
    assert_eq!(buffered.pending_counts(), (1, 0, 0), "a buffer whose masks cover a global barrier still promotes");

    let mut global = LazyBarrierState::default();
    assert!(global.push_memory(mem_b(copy, vk::AccessFlags2::TRANSFER_WRITE, cs | ps, sr), false));
    let before = global.pending_mem_masks();
    assert!(global.close_chains(&[(next, false)], &[], &[]));
    assert_eq!(global.pending_mem_masks(), before, "a global whose masks cover the barrier needs nothing");
}

#[test]
fn shader_read_does_not_cover_uniform_read() {
    let cs = vk::PipelineStageFlags2::COMPUTE_SHADER;
    let ps = vk::PipelineStageFlags2::FRAGMENT_SHADER;
    let ssw = vk::AccessFlags2::SHADER_STORAGE_WRITE;
    let mut state = LazyBarrierState::default();
    assert!(state.push_memory(mem_b(cs, ssw, ps, vk::AccessFlags2::SHADER_READ), false));
    assert!(!state.subsumes_memory(mem_b(cs, ssw, ps, vk::AccessFlags2::UNIFORM_READ), false));
    assert!(!state.subsumes_memory(mem_b(cs, ssw, ps, vk::AccessFlags2::INPUT_ATTACHMENT_READ), false));
    assert!(state.subsumes_memory(mem_b(cs, ssw, ps, vk::AccessFlags2::SHADER_SAMPLED_READ), false));
    assert!(state.subsumes_memory(mem_b(cs, ssw, ps, vk::AccessFlags2::SHADER_STORAGE_READ), false));
    assert!(state.push_memory(mem_b(cs, ssw, ps, vk::AccessFlags2::UNIFORM_READ), false), "a uniform read is queued, not deduplicated away");
}

#[test]
fn drained_to_from_emitted_only() {
    let all = vk::PipelineStageFlags2::ALL_COMMANDS;
    let cs = vk::PipelineStageFlags2::COMPUTE_SHADER;
    let copy = vk::PipelineStageFlags2::COPY;
    let mw = vk::AccessFlags2::MEMORY_WRITE;
    let mrw = vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE;
    let general = vk::ImageLayout::GENERAL;
    let next = mem_b(all, mw, copy, vk::AccessFlags2::TRANSFER_READ);
    let (mut mem, mut buf, mut img) = (Vec::new(), Vec::new(), Vec::new());

    let mut converted = LazyBarrierState::default();
    assert_eq!(converted.push_image(img_b(9, general, general, all, mw, cs, vk::AccessFlags2::SHADER_READ), false), PushImageStatus::Queued);
    assert!(converted.take_flush(BarrierDomain::Compute, QueueKind::Graphics, true, &mut mem, &mut buf, &mut img));
    assert_eq!((mem.len(), img.len()), (1, 0), "a same-layout image barrier is emitted as a global one");
    assert!(converted.push_memory(next, false));
    assert!(converted.take_flush(BarrierDomain::Transfer, QueueKind::Graphics, true, &mut mem, &mut buf, &mut img));
    assert_eq!(mem[0].src_stage_mask, cs, "the emitted global drained every prior write to its destination");

    let mut buffered = LazyBarrierState::default();
    assert!(buffered.push_buffer(buf_b(7, 0, vk::WHOLE_SIZE, all, mw, cs, vk::AccessFlags2::SHADER_READ), false));
    assert!(buffered.take_flush(BarrierDomain::Compute, QueueKind::Graphics, true, &mut mem, &mut buf, &mut img));
    assert_eq!(buf.len(), 1);
    assert!(buffered.push_memory(next, false));
    assert!(buffered.take_flush(BarrierDomain::Transfer, QueueKind::Graphics, true, &mut mem, &mut buf, &mut img));
    assert_eq!(mem[0].src_stage_mask, all, "a buffer barrier drains nothing outside its range");

    assert_eq!(converted.push_image(img_b(9, general, general, all, mw, all, mrw), true), PushImageStatus::Queued);
    assert!(converted.take_flush(BarrierDomain::Compute, QueueKind::Graphics, true, &mut mem, &mut buf, &mut img));
    assert!(converted.push_memory(next, false));
    assert!(converted.take_flush(BarrierDomain::Transfer, QueueKind::Graphics, true, &mut mem, &mut buf, &mut img));
    assert_eq!(mem[0].src_stage_mask, all, "an emitted pinned ALL_COMMANDS image entry forgets the producers");
}

#[test]
fn deferrable_rejects_top_bottom_all_host_graphics_pinned_layout() {
    let cs = vk::PipelineStageFlags2::COMPUTE_SHADER;
    let ssw = vk::AccessFlags2::SHADER_STORAGE_WRITE;
    let deferrable_with = |push: &dyn Fn(&mut LazyBarrierState)| {
        let mut state = LazyBarrierState::default();
        push(&mut state);
        assert!(!state.is_empty());
        state.deferrable(QueueKind::Graphics, true)
    };
    assert!(LazyBarrierState::default().deferrable(QueueKind::Graphics, true), "nothing pending defers trivially");
    for (ds, da, keep) in [
        (cs, vk::AccessFlags2::SHADER_READ, true),
        (vk::PipelineStageFlags2::COPY, vk::AccessFlags2::TRANSFER_READ, true),
        (vk::PipelineStageFlags2::TOP_OF_PIPE, vk::AccessFlags2::NONE, false),
        (vk::PipelineStageFlags2::BOTTOM_OF_PIPE, vk::AccessFlags2::NONE, false),
        (vk::PipelineStageFlags2::ALL_COMMANDS, vk::AccessFlags2::MEMORY_READ, false),
        (vk::PipelineStageFlags2::HOST, vk::AccessFlags2::HOST_READ, false),
        (vk::PipelineStageFlags2::FRAGMENT_SHADER, vk::AccessFlags2::SHADER_READ, false),
        (vk::PipelineStageFlags2::DRAW_INDIRECT, vk::AccessFlags2::INDIRECT_COMMAND_READ, false),
        (vk::PipelineStageFlags2::VERTEX_INPUT, vk::AccessFlags2::VERTEX_ATTRIBUTE_READ, false),
        (vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT, vk::AccessFlags2::COLOR_ATTACHMENT_WRITE, false),
    ] {
        assert_eq!(
            deferrable_with(&|s: &mut LazyBarrierState| assert!(s.push_memory(mem_b(cs, ssw, ds, da), false))),
            keep,
            "destination {ds:?}"
        );
    }
    let to_cs = mem_b(cs, ssw, cs, vk::AccessFlags2::SHADER_READ);
    assert!(!deferrable_with(&|s: &mut LazyBarrierState| assert!(s.push_memory(to_cs, true))), "pinned");
    let general = vk::ImageLayout::GENERAL;
    let transition = img_b(9, general, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL, cs, ssw, cs, vk::AccessFlags2::SHADER_READ);
    assert!(!deferrable_with(&|s: &mut LazyBarrierState| assert_eq!(s.push_image(transition, false), PushImageStatus::Queued)), "layout");
    let same = img_b(9, general, general, cs, ssw, cs, vk::AccessFlags2::SHADER_READ);
    assert!(deferrable_with(&|s: &mut LazyBarrierState| assert_eq!(s.push_image(same, false), PushImageStatus::Queued)), "same layout");
    let release = buf_b(7, 0, vk::WHOLE_SIZE, cs, ssw, cs, vk::AccessFlags2::SHADER_READ)
        .src_queue_family_index(0)
        .dst_queue_family_index(1);
    assert!(!deferrable_with(&|s: &mut LazyBarrierState| assert!(s.push_buffer(release, false))), "queue family");
}

#[test]
fn same_layout_defined_image_emits_global() {
    let cs = vk::PipelineStageFlags2::COMPUTE_SHADER;
    let ps = vk::PipelineStageFlags2::FRAGMENT_SHADER;
    let ssw = vk::AccessFlags2::SHADER_STORAGE_WRITE;
    let sr = vk::AccessFlags2::SHADER_READ;
    let (mut mem, mut buf, mut img) = (Vec::new(), Vec::new(), Vec::new());
    for layout in [vk::ImageLayout::GENERAL, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL] {
        let mut state = LazyBarrierState::default();
        assert_eq!(state.push_image(img_b(9, layout, layout, cs, ssw, ps, sr), false), PushImageStatus::Queued);
        assert_eq!(state.push_image(img_b(10, layout, layout, cs, ssw, ps, sr), false), PushImageStatus::Queued);
        assert_eq!(
            state.push_image(img_b(9, layout, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, ps, sr, vk::PipelineStageFlags2::COPY, vk::AccessFlags2::TRANSFER_READ), false),
            PushImageStatus::NeedsFlush,
            "pending image metadata still guards overlapping transitions"
        );
        assert_eq!(state.pending_counts(), (0, 0, 2));
        assert!(state.take_flush(BarrierDomain::Graphics, QueueKind::Graphics, true, &mut mem, &mut buf, &mut img));
        assert!(img.is_empty(), "{layout:?}");
        assert_eq!(mem.len(), 1, "identical masks merge into one global barrier");
        assert_eq!(
            (mem[0].src_stage_mask, mem[0].src_access_mask, mem[0].dst_stage_mask, mem[0].dst_access_mask),
            (cs, ssw, ps, sr)
        );
    }
}

#[test]
fn undefined_and_transitions_stay_image_barriers() {
    let cs = vk::PipelineStageFlags2::COMPUTE_SHADER;
    let ps = vk::PipelineStageFlags2::FRAGMENT_SHADER;
    let ssw = vk::AccessFlags2::SHADER_STORAGE_WRITE;
    let sr = vk::AccessFlags2::SHADER_READ;
    let general = vk::ImageLayout::GENERAL;
    let undefined = vk::ImageLayout::UNDEFINED;
    let preinit = vk::ImageLayout::PREINITIALIZED;
    let cases = [
        img_b(9, undefined, general, cs, ssw, ps, sr),
        img_b(9, undefined, undefined, cs, ssw, ps, sr),
        img_b(9, preinit, preinit, cs, ssw, ps, sr),
        img_b(9, general, vk::ImageLayout::PRESENT_SRC_KHR, cs, ssw, ps, sr),
        img_b(9, general, general, cs, ssw, ps, sr).src_queue_family_index(0).dst_queue_family_index(1),
    ];
    let (mut mem, mut buf, mut img) = (Vec::new(), Vec::new(), Vec::new());
    for b in cases {
        let mut state = LazyBarrierState::default();
        assert_eq!(state.push_image(b, false), PushImageStatus::Queued);
        assert!(state.take_end(QueueKind::Graphics, true, &mut mem, &mut buf, &mut img));
        assert_eq!((mem.len(), img.len()), (0, 1), "{:?} -> {:?}", b.old_layout, b.new_layout);
        assert_eq!((img[0].old_layout, img[0].new_layout), (b.old_layout, b.new_layout));
    }

    let none = vk::PipelineStageFlags2::NONE;
    let all = vk::PipelineStageFlags2::ALL_COMMANDS;
    let mrw = vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE;
    for layout in [undefined, preinit] {
        let mut half = LazyBarrierState::default();
        assert_eq!(
            half.push_image(img_b(9, layout, layout, none, vk::AccessFlags2::NONE, cs, sr), false),
            PushImageStatus::Queued,
            "{layout:?} with a NONE half is a discard, never a no-op"
        );
        assert!(half.take_end(QueueKind::Graphics, true, &mut mem, &mut buf, &mut img));
        assert_eq!((mem.len(), img.len()), (0, 1), "{layout:?} with a NONE half");

        let mut covered = LazyBarrierState::default();
        assert!(covered.push_memory(mem_b(all, mrw, all, mrw), false));
        let discard = img_b(9, layout, layout, cs, ssw, ps, sr);
        assert!(!covered.subsumes_image(discard, false), "{layout:?} is never subsumed by a covering global");
        assert_eq!(covered.push_image(discard, false), PushImageStatus::Queued, "{layout:?} is never elided under a covering global");
        assert!(!covered.deferrable(QueueKind::Graphics, true), "{layout:?} never waits past a pass");
        assert!(covered.take_end(QueueKind::Graphics, true, &mut mem, &mut buf, &mut img));
        assert_eq!(img.len(), 1, "{layout:?} stays an image barrier under a covering global");
    }
}

#[test]
fn mixed_batch_overlapping_transition_splits_before_closure_promotes() {
    let copy = vk::PipelineStageFlags2::COPY;
    let cs = vk::PipelineStageFlags2::COMPUTE_SHADER;
    let ps = vk::PipelineStageFlags2::FRAGMENT_SHADER;
    let cao = vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT;
    let general = vk::ImageLayout::GENERAL;
    let tr = vk::AccessFlags2::TRANSFER_READ;
    let pending = img_b(9, general, general, copy, vk::AccessFlags2::TRANSFER_WRITE, cs, vk::AccessFlags2::SHADER_READ);
    let to_pixel = mem_b(cs, vk::AccessFlags2::SHADER_STORAGE_WRITE, ps, vk::AccessFlags2::SHADER_READ);
    let transition = img_b(9, general, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, cao, vk::AccessFlags2::COLOR_ATTACHMENT_WRITE, copy, tr);

    let mut state = LazyBarrierState::default();
    assert_eq!(state.push_image(pending, false), PushImageStatus::Queued);
    assert!(
        state.needs_ordered_split(&[(to_pixel, false)], &[], &[(transition, false)]),
        "an ordered image overlapping a pending image splits before closure can promote it"
    );
    assert!(!state.close_chains(&[(to_pixel, false)], &[], &[(transition, false)]));
    assert_eq!(state.pending_counts(), (0, 0, 1), "the pending image record is untouched");

    let mut across = LazyBarrierState::default();
    assert_eq!(across.push_image(pending, false), PushImageStatus::Queued);
    assert!(across.close_chains(&[(to_pixel, false)], &[], &[]));
    assert_eq!(across.pending_counts(), (1, 0, 0), "a pure batch promotes the pending image");
    assert!(across.push_memory(to_pixel, false));
    assert!(
        across.needs_ordered_split(&[], &[], &[(transition, false)]),
        "a later ordered barrier still sees the promoted image's subresource"
    );
    assert_eq!(across.push_image(transition, false), PushImageStatus::NeedsFlush);
    let (mut mem, mut buf, mut img) = (Vec::new(), Vec::new(), Vec::new());
    assert!(across.take_end(QueueKind::Graphics, true, &mut mem, &mut buf, &mut img));
    assert_eq!(across.push_image(transition, false), PushImageStatus::Queued, "the emit forgets the promoted record");

    let mut replaced = LazyBarrierState::default();
    let same_mask_global = mem_b(copy, vk::AccessFlags2::TRANSFER_WRITE, cs, vk::AccessFlags2::SHADER_READ);
    assert_eq!(replaced.push_image(pending, false), PushImageStatus::Queued);
    assert!(replaced.push_memory(same_mask_global, false));
    assert_eq!(replaced.pending_counts(), (1, 0, 0), "covering global replaces the pending image entry");
    assert!(
        replaced.needs_ordered_split(&[], &[], &[(transition, false)]),
        "push_memory replacement still preserves the image range for a later overlapping transition"
    );
    assert_eq!(replaced.push_image(transition, false), PushImageStatus::NeedsFlush);
    assert!(replaced.take_end(QueueKind::Graphics, true, &mut mem, &mut buf, &mut img));
    assert_eq!(replaced.push_image(transition, false), PushImageStatus::Queued, "drain clears the replaced image record");
}

/// A global barrier absorbed an image's same-layout barrier; a later discard of that image must still come behind the global one when it really changes the layout.
#[test]
fn global_that_absorbed_an_image_barrier_goes_ahead_of_its_later_layout_change() {
    use vesuvite_gpu_abi::{BarrierLayout, GlobalBarrier, HostBackend, MemoryPool, TextureBarrier};

    let Some(backend) = require_device(crate::VulkanBackend::new(crate::instance::WindowSurfaceDesc::Headless)) else { return };
    let mgr = backend.cmd_manager();
    let copy_to_cs = GlobalBarrier {
        sync: [BarrierSync::COPY.0, BarrierSync::COMPUTE_SHADING.0],
        access: [BarrierAccess::COPY_DEST.0, BarrierAccess::SHADER_RESOURCE.0],
    };
    // Whether a global barrier still waits to be sent behind the three barriers.
    let global_waits = |image| {
        let absorbed = TextureBarrier {
            sync: copy_to_cs.sync,
            access: copy_to_cs.access,
            layout: [BarrierLayout::COMMON.0, BarrierLayout::SHADER_RESOURCE.0],
            image,
            sub: [0, 1, 0, 1, 0, 1],
            discard: false,
        };
        let discard = TextureBarrier {
            sync: [BarrierSync::RENDER_TARGET.0, BarrierSync::COPY.0],
            access: [BarrierAccess::RENDER_TARGET.0, BarrierAccess::COPY_SOURCE.0],
            layout: [BarrierLayout::UNDEFINED.0, BarrierLayout::COPY_SOURCE.0],
            image,
            sub: [0, 1, 0, 1, 0, 1],
            discard: true,
        };
        let cmd = backend.create_cmd_list(QueueKind::Graphics, true).expect("create list");
        backend.cmd_barrier(cmd, &[copy_to_cs], &[], &[]);
        backend.cmd_barrier(cmd, &[], &[absorbed], &[]);
        let pending = || mgr.with_slot_mut(cmd, |slot| slot.lazy_barriers.pending_counts()).expect("live list");
        assert_eq!(pending(), (1, 0, 0), "the global barrier absorbs the image's");
        backend.cmd_barrier(cmd, &[], &[discard], &[]);
        let global = pending().0 != 0;
        backend.close_cmd_list(cmd).expect("close list");
        assert_eq!(backend.cmd_fault(cmd), None);
        backend.destroy_cmd_list(cmd);
        global
    };

    let (heap, shared) = unclaimed_placed_image(&backend);
    let first = backend.create_cmd_list(QueueKind::Graphics, true).expect("create list");
    backend.cmd_barrier(first, &[], &[first_use_barrier(shared)], &[]);
    backend.close_cmd_list(first).expect("close list");
    backend.queue_submit(QueueKind::Graphics, &[first], &[], &[]).expect("submit first use");
    backend.wait_idle();
    assert!(!global_waits(shared), "an image in shared memory leaves UNDEFINED: a write that must follow the global barrier");

    let own = backend
        .create_image(MemoryPool::Textures, &color_target_desc(), BarrierLayout::UNDEFINED.0, &[], None)
        .expect("create image");
    assert!(global_waits(own), "an image with memory of its own keeps its layout: nothing to order, so no second barrier command");

    backend.destroy_cmd_list(first);
    backend.destroy_image(own);
    backend.destroy_image(shared);
    backend.destroy_heap(heap);
}

#[test]
fn mixed_batch_transition_chained_through_widened_global_splits() {
    let copy = vk::PipelineStageFlags2::COPY;
    let cs = vk::PipelineStageFlags2::COMPUTE_SHADER;
    let ps = vk::PipelineStageFlags2::FRAGMENT_SHADER;
    let general = vk::ImageLayout::GENERAL;
    let tr = vk::AccessFlags2::TRANSFER_READ;
    let sr = vk::AccessFlags2::SHADER_READ;
    let to_pixel = mem_b(cs, vk::AccessFlags2::SHADER_STORAGE_WRITE, ps, sr);
    let from_pixel = img_b(10, general, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, ps, sr, copy, tr);
    let from_copy = img_b(10, general, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT, vk::AccessFlags2::COLOR_ATTACHMENT_WRITE, copy, tr);
    let pending = img_b(9, general, general, copy, vk::AccessFlags2::TRANSFER_WRITE, cs, sr);

    for (label, push_global) in [("global", true), ("image", false)] {
        let mut state = LazyBarrierState::default();
        if push_global {
            assert!(state.push_memory(copy_to_cs(), false));
        } else {
            assert_eq!(state.push_image(pending, false), PushImageStatus::Queued);
        }
        assert!(
            state.needs_ordered_split(&[(to_pixel, false)], &[], &[(from_pixel, false)]),
            "{label}: the transition chains from the destination closure would widen to"
        );
        assert!(!state.close_chains(&[(to_pixel, false)], &[], &[(from_pixel, false)]));
        assert!(
            !state.needs_ordered_split(&[(to_pixel, false)], &[], &[(from_copy, false)]),
            "{label}: a transition the widened destination does not reach shares the batch"
        );
    }
}

fn compute_uav_global() -> vesuvite_gpu_abi::GlobalBarrier {
    vesuvite_gpu_abi::GlobalBarrier {
        sync: [BarrierSync::COMPUTE_SHADING.0, BarrierSync::COMPUTE_SHADING.0],
        access: [BarrierAccess::UNORDERED_ACCESS.0, BarrierAccess::UNORDERED_ACCESS.0],
    }
}

/// A headless backend with an open graphics list whose pass over one colour target is begun; `None` without a Vulkan device.
fn list_in_pass() -> Option<(crate::VulkanBackend, vesuvite_gpu_abi::ImageId, vesuvite_gpu_abi::CmdListHandle)> {
    use vesuvite_gpu_abi::{BarrierLayout, HostBackend, MemoryPool};

    let Some(backend) = require_device(crate::VulkanBackend::new(crate::instance::WindowSurfaceDesc::Headless)) else { return None };
    let rt = backend
        .create_image(MemoryPool::Textures, &color_target_desc(), BarrierLayout::UNDEFINED.0, &[], None)
        .expect("create render target");
    let cmd = backend.create_cmd_list(QueueKind::Graphics, true).expect("create open graphics cmd list");
    backend.cmd_set_render_targets(cmd, &[(rt, color_rtv())], None);
    let mgr = backend.cmd_manager();
    assert_eq!(mgr.with_slot_mut(cmd, |slot| mgr.ensure_rendering_slot(slot)), Some(true));
    Some((backend, rt, cmd))
}

fn pass_and_pending(backend: &crate::VulkanBackend, cmd: vesuvite_gpu_abi::CmdListHandle) -> (bool, bool) {
    backend
        .cmd_manager()
        .with_slot_mut(cmd, |slot| (slot.rendering_active, !slot.lazy_barriers.is_empty()))
        .expect("live list")
}

fn finish_pass_list(backend: &crate::VulkanBackend, rt: vesuvite_gpu_abi::ImageId, cmd: vesuvite_gpu_abi::CmdListHandle) {
    use vesuvite_gpu_abi::HostBackend;

    backend.close_cmd_list(cmd).expect("close list");
    assert_eq!(backend.cmd_fault(cmd), None);
    backend.queue_submit(QueueKind::Graphics, &[cmd], &[], &[]).expect("submit list");
    backend.wait_idle();
    backend.destroy_cmd_list(cmd);
    backend.destroy_image(rt);
}

#[test]
fn enqueue_path_global_covering_transition_dst_still_splits() {
    use vesuvite_gpu_abi::{BarrierLayout, HostBackend, LegacyBarrier, TextureBarrier};

    let Some(backend) = require_device(crate::VulkanBackend::new(crate::instance::WindowSurfaceDesc::Headless)) else { return };
    let mgr = backend.cmd_manager();
    let cs = vk::PipelineStageFlags2::COMPUTE_SHADER;
    let all = vk::PipelineStageFlags2::ALL_COMMANDS;
    for path in ["cmd_barrier", "cmd_legacy_barriers", "enqueue_lazy_memory_barrier"] {
        let (heap, image) = unclaimed_placed_image(&backend);
        let cmd = backend.create_cmd_list(QueueKind::Graphics, true).expect("create open graphics cmd list");
        let everything = vesuvite_gpu_abi::GlobalBarrier {
            sync: [BarrierSync::ALL.0, BarrierSync::ALL.0],
            access: [BarrierAccess::COMMON.0, BarrierAccess::COMMON.0],
        };
        let to_uav = TextureBarrier {
            sync: [BarrierSync::NONE.0, BarrierSync::COMPUTE_SHADING.0],
            access: [BarrierAccess::NO_ACCESS.0, BarrierAccess::UNORDERED_ACCESS.0],
            layout: [BarrierLayout::UNDEFINED.0, BarrierLayout::UNORDERED_ACCESS.0],
            image,
            sub: [0, 1, 0, 1, 0, 1],
            discard: true,
        };
        backend.cmd_barrier(cmd, &[everything], &[to_uav], &[]);
        let pending = mgr
            .with_slot_mut(cmd, |slot| (slot.lazy_barriers.pending_counts(), slot.lazy_barriers.pending_mem_masks()))
            .expect("live list");
        assert_eq!(pending.0, (1, 0, 1), "{path}: an ALL_COMMANDS global and a layout transition are pending");
        assert_eq!((pending.1[0].0, pending.1[0].2), (all, all), "{path}: the pending global covers any later barrier");

        match path {
            "cmd_barrier" => backend.cmd_barrier(cmd, &[compute_uav_global()], &[], &[]),
            "cmd_legacy_barriers" => backend.cmd_legacy_barriers(cmd, &[LegacyBarrier::Uav { buffer: None }]),
            _ => {
                let next = mem_b(cs, vk::AccessFlags2::SHADER_STORAGE_WRITE, cs, vk::AccessFlags2::SHADER_STORAGE_READ);
                mgr.with_slot_mut(cmd, |slot| {
                    mgr.enqueue_lazy_memory_barrier(slot, next, false, crate::prof::BarrierSite::Enhanced)
                })
                .expect("live list");
            }
        }
        let after = mgr
            .with_slot_mut(cmd, |slot| (slot.lazy_barriers.pending_counts(), slot.lazy_barriers.pending_mem_masks()))
            .expect("live list");
        assert_eq!(after.0, (1, 0, 0), "{path}: the transition and its covering global were emitted before the chained barrier");
        assert!(!after.1[0].2.contains(all), "{path}: only the incoming barrier stays pending");

        backend.close_cmd_list(cmd).expect("close list");
        assert_eq!(backend.cmd_fault(cmd), None);
        backend.destroy_cmd_list(cmd);
        backend.destroy_image(image);
        backend.destroy_heap(heap);
    }
    let (heap, image) = unclaimed_placed_image(&backend);
    let cmd = backend.create_cmd_list(QueueKind::Graphics, true).expect("create open graphics cmd list");
    let copy_to_cs_ps = vesuvite_gpu_abi::GlobalBarrier {
        sync: [BarrierSync::COPY.0, BarrierSync::COMPUTE_SHADING.0 | BarrierSync::PIXEL_SHADING.0],
        access: [BarrierAccess::COPY_DEST.0, BarrierAccess::SHADER_RESOURCE.0],
    };
    backend.cmd_barrier(cmd, &[copy_to_cs_ps], &[], &[]);
    let transition_cs_to_ps = TextureBarrier {
        sync: [BarrierSync::COMPUTE_SHADING.0, BarrierSync::PIXEL_SHADING.0],
        access: [BarrierAccess::SHADER_RESOURCE.0, BarrierAccess::SHADER_RESOURCE.0],
        layout: [BarrierLayout::UNDEFINED.0, BarrierLayout::SHADER_RESOURCE.0],
        image,
        sub: [0, 1, 0, 1, 0, 1],
        discard: true,
    };
    backend.cmd_barrier(cmd, &[], &[transition_cs_to_ps], &[]);
    let after = mgr
        .with_slot_mut(cmd, |slot| slot.lazy_barriers.pending_counts())
        .expect("live list");
    assert_eq!(after, (0, 0, 1), "incoming transition whose dst is covered by pending global must split and flush the global first");
    backend.close_cmd_list(cmd).expect("close list");
    assert_eq!(backend.cmd_fault(cmd), None);
    backend.destroy_cmd_list(cmd);
    backend.destroy_image(image);
    backend.destroy_heap(heap);
}

#[test]
fn deferral_rechecked_after_absorb_early_return() {
    let Some((backend, rt, cmd)) = list_in_pass() else {
        return;
    };
    use vesuvite_gpu_abi::HostBackend;

    backend.cmd_barrier(cmd, &[compute_uav_global()], &[], &[]);
    assert_eq!(pass_and_pending(&backend, cmd), (true, true), "a compute-only barrier waits past the pass");
    let to_pixel = vesuvite_gpu_abi::GlobalBarrier {
        sync: [BarrierSync::COMPUTE_SHADING.0, BarrierSync::PIXEL_SHADING.0],
        access: [BarrierAccess::UNORDERED_ACCESS.0, BarrierAccess::SHADER_RESOURCE.0],
    };
    backend.cmd_barrier(cmd, &[to_pixel], &[], &[]);
    let mgr = backend.cmd_manager();
    let has_accel = mgr.device.ext_accel_struct.is_some();
    assert_eq!(
        pass_and_pending(&backend, cmd),
        (true, true),
        "absorbing a pixel-shader destination keeps the pass open with the barrier queued"
    );
    assert_eq!(
        mgr.with_slot_mut(cmd, |slot| slot.lazy_barriers.deferrable(slot.queue, has_accel)),
        Some(false),
        "the absorbed pixel-shader destination is no longer deferrable"
    );
    mgr.with_slot_mut(cmd, |slot| mgr.flush_for_pass_graphics(slot)).expect("live list");
    assert_eq!(pass_and_pending(&backend, cmd), (false, false), "the next draw ends the pass once and emits");
    finish_pass_list(&backend, rt, cmd);
}

#[test]
fn deferred_pass_end_coalesces_consecutive_barriers_before_graphics_and_compute() {
    let Some((backend, rt, cmd)) =
        list_in_pass()
    else {
        return;
    };
    use vesuvite_gpu_abi::{BarrierLayout, HostBackend, TextureBarrier};

    let mgr = backend.cmd_manager();
    let cs = vk::PipelineStageFlags2::COMPUTE_SHADER;
    let ps = vk::PipelineStageFlags2::FRAGMENT_SHADER;
    let vs = vk::PipelineStageFlags2::VERTEX_SHADER;
    let ssw = vk::AccessFlags2::SHADER_STORAGE_WRITE;
    let sr = vk::AccessFlags2::SHADER_READ;
    let enqueue = |b: vk::MemoryBarrier2<'static>| {
        mgr.with_slot_mut(cmd, |slot| mgr.enqueue_lazy_memory_barrier(slot, b, false, crate::prof::BarrierSite::Enhanced))
            .expect("live list");
    };
    let pending = || {
        mgr.with_slot_mut(cmd, |slot| (slot.rendering_active, slot.lazy_barriers.pending_counts(), slot.lazy_barriers.pending_mem_masks()))
            .expect("live list")
    };

    enqueue(mem_b(cs, ssw, ps, sr));
    enqueue(mem_b(cs, ssw, vs, sr));
    assert_eq!(
        pending(),
        (true, (1, 0, 0), vec![(cs, ssw, ps | vs, sr, false)]),
        "two non-deferrable barriers keep the pass open and coalesce into one global"
    );
    mgr.with_slot_mut(cmd, |slot| mgr.flush_for_pass_graphics(slot)).expect("live list");
    assert_eq!(pass_and_pending(&backend, cmd), (false, false), "the draw ends the pass once and emits the coalesced barrier");

    assert_eq!(mgr.with_slot_mut(cmd, |slot| mgr.ensure_rendering_slot(slot)), Some(true));
    let cao = vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT;
    let copy = vk::PipelineStageFlags2::COPY;
    enqueue(mem_b(cao, vk::AccessFlags2::COLOR_ATTACHMENT_WRITE, ps, sr));
    enqueue(mem_b(copy, vk::AccessFlags2::TRANSFER_WRITE, ps, sr));
    assert_eq!(
        pending(),
        (
            true,
            (1, 0, 0),
            vec![(cao | copy, vk::AccessFlags2::COLOR_ATTACHMENT_WRITE | vk::AccessFlags2::TRANSFER_WRITE, ps, sr, false)]
        ),
        "render-target and copy producers into the pixel shader coalesce while the pass stays open"
    );
    mgr.with_slot_mut(cmd, |slot| {
        mgr.end_rendering_slot(slot);
        assert!(!slot.rendering_active);
        mgr.flush_lazy_barriers(slot, BarrierDomain::Compute);
    })
    .expect("live list");
    assert_eq!(pass_and_pending(&backend, cmd), (false, false), "a dispatch ends the pass once and drains cleanly");

    let (heap, image) = unclaimed_placed_image(&backend);
    assert_eq!(mgr.with_slot_mut(cmd, |slot| mgr.ensure_rendering_slot(slot)), Some(true));
    backend.cmd_barrier(cmd, &[compute_uav_global()], &[], &[]);
    assert_eq!(pass_and_pending(&backend, cmd), (true, true));
    let transition = TextureBarrier {
        sync: [BarrierSync::COMPUTE_SHADING.0, BarrierSync::PIXEL_SHADING.0],
        access: [BarrierAccess::SHADER_RESOURCE.0, BarrierAccess::SHADER_RESOURCE.0],
        layout: [BarrierLayout::UNDEFINED.0, BarrierLayout::SHADER_RESOURCE.0],
        image,
        sub: [0, 1, 0, 1, 0, 1],
        discard: true,
    };
    backend.cmd_barrier(cmd, &[], &[transition], &[]);
    let after = mgr
        .with_slot_mut(cmd, |slot| (slot.rendering_active, slot.lazy_barriers.pending_counts()))
        .expect("live list");
    assert_eq!(
        after,
        (false, (0, 0, 1)),
        "an ordered transition chained from the pending barrier still splits: the pass ends and the earlier barrier is emitted first"
    );
    finish_pass_list(&backend, rt, cmd);
    backend.destroy_image(image);
    backend.destroy_heap(heap);
}

/// A state whose producers are known to be the compute shader, as after a full drain into a dispatch.
fn compute_producer_state() -> LazyBarrierState {
    let mut state = LazyBarrierState::default();
    let all = vk::PipelineStageFlags2::ALL_COMMANDS;
    let cs = vk::PipelineStageFlags2::COMPUTE_SHADER;
    let mrw = vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE;
    let (mut mem, mut buf, mut img) = (Vec::new(), Vec::new(), Vec::new());
    assert!(state.push_memory(mem_b(all, vk::AccessFlags2::MEMORY_WRITE, cs, mrw), false));
    assert!(state.take_flush(BarrierDomain::Compute, QueueKind::Graphics, false, &mut mem, &mut buf, &mut img));
    assert_eq!(state.producer_stages_or(QueueKind::Graphics, all), cs);
    state
}

fn drained_masks(
    state: &mut LazyBarrierState,
) -> Vec<(vk::PipelineStageFlags2, vk::AccessFlags2, vk::PipelineStageFlags2, vk::AccessFlags2)> {
    let (mut mem, mut buf, mut img) = (Vec::new(), Vec::new(), Vec::new());
    assert!(state.take_end(QueueKind::Graphics, false, &mut mem, &mut buf, &mut img));
    assert!(buf.is_empty() && img.is_empty());
    mem.iter()
        .map(|m| (m.src_stage_mask, m.src_access_mask, m.dst_stage_mask, m.dst_access_mask))
        .collect()
}

#[test]
fn drain_resolved_subsumes_and_merges_post_resolve_memory_barriers() {
    let all = vk::PipelineStageFlags2::ALL_COMMANDS;
    let cs = vk::PipelineStageFlags2::COMPUTE_SHADER;
    let ps = vk::PipelineStageFlags2::FRAGMENT_SHADER;
    let copy = vk::PipelineStageFlags2::COPY;
    let host = vk::PipelineStageFlags2::HOST;
    let general = vk::ImageLayout::GENERAL;
    let mw = vk::AccessFlags2::MEMORY_WRITE;
    let mrw = vk::AccessFlags2::MEMORY_READ | mw;
    let ssw = vk::AccessFlags2::SHADER_STORAGE_WRITE;
    let sr = vk::AccessFlags2::SHADER_READ;
    let tr = vk::AccessFlags2::TRANSFER_READ;
    let tw = vk::AccessFlags2::TRANSFER_WRITE;

    let mut forward = LazyBarrierState::default();
    assert_eq!(forward.push_image(img_b(6, general, general, cs, ssw, ps | cs, sr), false), PushImageStatus::Queued);
    assert_eq!(forward.push_image(img_b(7, general, general, cs, ssw, ps, sr), false), PushImageStatus::Queued);
    assert_eq!(drained_masks(&mut forward), [(cs, ssw, ps | cs, sr)], "an earlier demoted image drops a later one it subsumes");

    let mut reverse = compute_producer_state();
    assert_eq!(reverse.push_image(img_b(5, general, general, cs, mw, cs | ps, sr), false), PushImageStatus::Queued);
    assert!(reverse.push_memory(mem_b(all, mw, cs, sr), false));
    assert_eq!(reverse.pending_counts(), (1, 0, 1), "before resolve the ALL_COMMANDS global is not subsumed");
    assert_eq!(
        drained_masks(&mut reverse),
        [(cs, mw, cs | ps, sr)],
        "once ALL_COMMANDS narrows to the active producers, the later demoted image evicts the global it subsumes"
    );

    let mut equal_src = LazyBarrierState::default();
    assert_eq!(equal_src.push_image(img_b(20, general, general, cs, ssw, ps, sr), false), PushImageStatus::Queued);
    assert_eq!(equal_src.push_image(img_b(21, general, general, cs, ssw, copy, tr), false), PushImageStatus::Queued);
    assert_eq!(drained_masks(&mut equal_src), [(cs, ssw, ps | copy, sr | tr)], "equal sources merge destinations");

    let mut equal_dst = LazyBarrierState::default();
    assert!(equal_dst.push_memory(mem_b(copy, tw, cs, sr), false));
    assert_eq!(equal_dst.push_image(img_b(22, general, general, cs, ssw, cs, sr), false), PushImageStatus::Queued);
    assert_eq!(drained_masks(&mut equal_dst), [(copy | cs, tw | ssw, cs, sr)], "a global and a demoted image with equal destinations merge sources");

    let sampled = vk::AccessFlags2::SHADER_SAMPLED_READ;
    let mut fixed_point = LazyBarrierState::default();
    for (raw, ds, da) in [(30, ps, sr), (31, copy, tr), (32, ps | copy, sampled)] {
        assert_eq!(fixed_point.push_image(img_b(raw, general, general, cs, ssw, ds, da), false), PushImageStatus::Queued);
    }
    assert_eq!(
        drained_masks(&mut fixed_point),
        [(cs, ssw, ps | copy, sr | tr)],
        "the merged pair subsumes the third entry, which is evicted rather than merged in"
    );

    let host_read = (cs, ssw, host, vk::AccessFlags2::HOST_READ);
    let host_write = (host, vk::AccessFlags2::HOST_WRITE, copy, tr);
    let everything = (all, mrw, all, mrw);
    let mut host_vs_all = LazyBarrierState::default();
    for (ss, sa, ds, da) in [everything, host_read, host_write] {
        assert!(host_vs_all.push_memory(mem_b(ss, sa, ds, da), false));
    }
    assert_eq!(
        drained_masks(&mut host_vs_all),
        [everything, host_read, host_write],
        "ALL_COMMANDS with MEMORY access never subsumes a host barrier"
    );
    let gpu_same_src = (cs, ssw, ps, sr);
    let gpu_same_dst = (ps, ssw, copy, tr);
    let mut host_vs_gpu = LazyBarrierState::default();
    assert!(host_vs_gpu.push_memory(mem_b(host_read.0, host_read.1, host_read.2, host_read.3), false));
    assert!(host_vs_gpu.push_memory(mem_b(host_write.0, host_write.1, host_write.2, host_write.3), false));
    assert_eq!(host_vs_gpu.push_image(img_b(60, general, general, cs, ssw, ps, sr), false), PushImageStatus::Queued);
    assert_eq!(host_vs_gpu.push_image(img_b(61, general, general, ps, ssw, copy, tr), false), PushImageStatus::Queued);
    assert_eq!(
        drained_masks(&mut host_vs_gpu),
        [host_read, host_write, gpu_same_src, gpu_same_dst],
        "a host barrier never merges with a GPU barrier sharing its source or destination"
    );

    let mut drained = compute_producer_state();
    assert!(drained.push_memory(mem_b(cs, mw, copy, tr), false));
    assert_eq!(drained.push_image(img_b(40, general, general, ps, ssw, copy, tr), false), PushImageStatus::Queued);
    assert_eq!(drained_masks(&mut drained), [(cs | ps, mw | ssw, copy, tr)]);
    assert_eq!(
        drained.producer_stages_or(QueueKind::Graphics, all),
        copy,
        "the merged MEMORY_WRITE barrier still drains the producers to its destination"
    );
    assert!(drained.push_memory(mem_b(cs, ssw, copy, tr), false));
    assert_eq!(drained.push_image(img_b(41, general, general, cs, ssw, ps, sr), false), PushImageStatus::Queued);
    assert_eq!(drained_masks(&mut drained), [(cs, ssw, copy | ps, tr | sr)]);
    assert_eq!(
        drained.producer_stages_or(QueueKind::Graphics, all),
        copy,
        "narrow shader-storage writes never move the drained producer stages"
    );
}

#[test]
fn compound_stage_visibility_and_war_chains_are_never_elided() {
    let cs = vk::PipelineStageFlags2::COMPUTE_SHADER;
    let ps = vk::PipelineStageFlags2::FRAGMENT_SHADER;
    let copy = vk::PipelineStageFlags2::COPY;
    let general = vk::ImageLayout::GENERAL;
    let sr = vk::AccessFlags2::SHADER_READ;
    let none = vk::AccessFlags2::NONE;
    let (all_shading, _) = super::map_half(BarrierSync::ALL_SHADING.0, BarrierAccess::SHADER_RESOURCE.0, true, true);
    assert!(all_shading.contains(vk::PipelineStageFlags2::ALL_GRAPHICS | cs));

    let war = [
        (copy, none, cs, none),
        (ps, none, cs, none),
        (ps, sr, cs, none),
        (copy, vk::AccessFlags2::TRANSFER_READ, cs, none),
        (vk::PipelineStageFlags2::VERTEX_ATTRIBUTE_INPUT, vk::AccessFlags2::VERTEX_ATTRIBUTE_READ, cs, none),
    ];
    let chains = [(all_shading, sr, cs, sr), (all_shading, sr, ps, sr)].into_iter().chain(war);
    for (n, (ss, sa, ds, da)) in chains.enumerate() {
        let mut global = LazyBarrierState::default();
        assert!(global.push_memory(mem_b(ss, sa, ds, da), false), "{n}: global queued");
        assert_eq!(drained_masks(&mut global), [(ss, sa, ds, da)], "{n}: global emitted as is");
        let mut image = LazyBarrierState::default();
        assert_eq!(image.push_image(img_b(50, general, general, ss, sa, ds, da), false), PushImageStatus::Queued, "{n}");
        assert_eq!(drained_masks(&mut image), [(ss, sa, ds, da)], "{n}: same-layout image emitted as a global");
    }

    let mut batch = LazyBarrierState::default();
    for (raw, (ss, sa, ds, da)) in (70..).zip(war) {
        assert_eq!(batch.push_image(img_b(raw, general, general, ss, sa, ds, da), false), PushImageStatus::Queued);
    }
    let src = war.iter().fold(vk::PipelineStageFlags2::empty(), |s, w| s | w.0);
    let src_access = war.iter().fold(none, |a, w| a | w.1);
    assert_eq!(
        drained_masks(&mut batch),
        [(src, src_access, cs, none)],
        "execution-only and read-to-none chains merge into one emitted dependency, never dropped"
    );
}

#[test]
fn enhanced_src_strips_read_access_and_collapses_same_stage_barriers() {
    let all_writes = vk::AccessFlags2::MEMORY_WRITE
        | vk::AccessFlags2::SHADER_WRITE
        | vk::AccessFlags2::SHADER_STORAGE_WRITE
        | vk::AccessFlags2::COLOR_ATTACHMENT_WRITE
        | vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE
        | vk::AccessFlags2::TRANSFER_WRITE
        | vk::AccessFlags2::HOST_WRITE
        | vk::AccessFlags2::ACCELERATION_STRUCTURE_WRITE_KHR;
    let all_reads = vk::AccessFlags2::MEMORY_READ
        | vk::AccessFlags2::VERTEX_ATTRIBUTE_READ
        | vk::AccessFlags2::UNIFORM_READ
        | vk::AccessFlags2::SHADER_READ
        | vk::AccessFlags2::SHADER_SAMPLED_READ
        | vk::AccessFlags2::SHADER_STORAGE_READ
        | vk::AccessFlags2::INDEX_READ
        | vk::AccessFlags2::COLOR_ATTACHMENT_READ
        | vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_READ
        | vk::AccessFlags2::INDIRECT_COMMAND_READ
        | vk::AccessFlags2::TRANSFER_READ
        | vk::AccessFlags2::HOST_READ
        | vk::AccessFlags2::ACCELERATION_STRUCTURE_READ_KHR;
    assert_eq!(src_write_access_only(all_reads), vk::AccessFlags2::NONE);
    assert_eq!(src_write_access_only(all_writes), all_writes);
    assert_eq!(src_write_access_only(all_writes | all_reads), all_writes);

    let ps = vk::PipelineStageFlags2::FRAGMENT_SHADER;
    let cs = vk::PipelineStageFlags2::COMPUTE_SHADER;
    let copy = vk::PipelineStageFlags2::COPY;
    let ssw = vk::AccessFlags2::SHADER_STORAGE_WRITE;
    let sr = vk::AccessFlags2::SHADER_READ;
    let tw = vk::AccessFlags2::TRANSFER_WRITE;

    let (ss_srv, sa_srv) = map_enhanced_src(
        BarrierSync::PIXEL_SHADING.0,
        BarrierAccess::SHADER_RESOURCE.0,
        true,
        true,
        QueueKind::Graphics,
    );
    let (ss_none, sa_none) = map_enhanced_src(
        BarrierSync::PIXEL_SHADING.0,
        BarrierAccess::NO_ACCESS.0,
        true,
        true,
        QueueKind::Graphics,
    );
    assert_eq!((ss_srv, sa_srv), (ps, vk::AccessFlags2::NONE));
    assert_eq!((ss_none, sa_none), (ps, vk::AccessFlags2::NONE));

    let mut war_state = LazyBarrierState::default();
    assert!(war_state.push_memory(mem_b(ss_srv, sa_srv, cs, ssw), false));
    assert!(war_state.push_memory(mem_b(ss_none, sa_none, copy, tw), false));
    assert_eq!(
        drained_masks(&mut war_state),
        [(ps, vk::AccessFlags2::NONE, cs | copy, ssw | tw)],
        "WAR barriers differing only in read-only src access collapse into one barrier while keeping src_stage_mask"
    );

    let (ss_uav, sa_uav) = map_enhanced_src(
        BarrierSync::COMPUTE_SHADING.0,
        BarrierAccess::UNORDERED_ACCESS.0,
        true,
        true,
        QueueKind::Graphics,
    );
    assert_eq!((ss_uav, sa_uav), (cs, ssw));
    let mut uav_state = LazyBarrierState::default();
    assert!(uav_state.push_memory(mem_b(ss_uav, sa_uav, ps, sr), false));
    assert!(uav_state.push_memory(mem_b(cs, ssw, copy, vk::AccessFlags2::TRANSFER_READ), false));
    assert_eq!(
        drained_masks(&mut uav_state),
        [(cs, ssw, ps | copy, sr | vk::AccessFlags2::TRANSFER_READ)],
        "UNORDERED_ACCESS src collapses with write-only SHADER_STORAGE_WRITE"
    );
}

#[test]
fn drain_resolved_narrows_producers_when_src_access_covers_active_stage_writes() {
    let all = vk::PipelineStageFlags2::ALL_COMMANDS;
    let cs = vk::PipelineStageFlags2::COMPUTE_SHADER;
    let ps = vk::PipelineStageFlags2::FRAGMENT_SHADER;
    let rt = vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT;
    let copy = vk::PipelineStageFlags2::COPY;
    let ds = vk::PipelineStageFlags2::EARLY_FRAGMENT_TESTS | vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS;
    let asb = vk::PipelineStageFlags2::ACCELERATION_STRUCTURE_BUILD_KHR;
    let mw = vk::AccessFlags2::MEMORY_WRITE;
    let ssw = vk::AccessFlags2::SHADER_STORAGE_WRITE;
    let sw = vk::AccessFlags2::SHADER_WRITE;
    let sr = vk::AccessFlags2::SHADER_READ;
    let caw = vk::AccessFlags2::COLOR_ATTACHMENT_WRITE;
    let dsw = vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE;
    let tw = vk::AccessFlags2::TRANSFER_WRITE;
    let asw = vk::AccessFlags2::ACCELERATION_STRUCTURE_WRITE_KHR;

    assert!(src_access_covers_stage_writes(mw, vk::PipelineStageFlags2::ALL_GRAPHICS));
    assert!(src_access_covers_stage_writes(mw, all));
    assert!(!src_access_covers_stage_writes(ssw, vk::PipelineStageFlags2::empty()));
    assert!(src_access_covers_stage_writes(ssw, cs | ps));
    assert!(src_access_covers_stage_writes(sw, cs));
    assert!(src_access_covers_stage_writes(tw, vk::PipelineStageFlags2::TRANSFER | copy));
    assert!(src_access_covers_stage_writes(caw, rt));
    assert!(src_access_covers_stage_writes(dsw, ds));
    assert!(src_access_covers_stage_writes(asw, asb));
    assert!(!src_access_covers_stage_writes(ssw, cs | rt));
    assert!(src_access_covers_stage_writes(ssw | caw, cs | rt));
    assert!(!src_access_covers_stage_writes(sw | caw | dsw, vk::PipelineStageFlags2::ALL_GRAPHICS));
    assert!(!src_access_covers_stage_writes(sw, vk::PipelineStageFlags2::HOST));
    assert!(!src_access_covers_stage_writes(sw, all));

    let mut narrowed = compute_producer_state();
    assert!(narrowed.push_memory(mem_b(cs, ssw, ps, sr), false));
    assert_eq!(drained_masks(&mut narrowed), [(cs, ssw, ps, sr)]);
    assert_eq!(
        narrowed.producer_stages_or(QueueKind::Graphics, all),
        ps,
        "COMPUTE_SHADER/SHADER_STORAGE_WRITE covers all compute writes and narrows active_producer_stages to FRAGMENT_SHADER"
    );
    assert!(narrowed.push_memory(mem_b(all, mw, copy, vk::AccessFlags2::TRANSFER_READ), false));
    assert_eq!(
        drained_masks(&mut narrowed),
        [(ps, mw, copy, vk::AccessFlags2::TRANSFER_READ)],
        "subsequent ALL_COMMANDS barrier narrows to FRAGMENT_SHADER"
    );

    let mut mixed = compute_producer_state();
    assert!(mixed.push_memory(mem_b(cs, mw, cs | rt, sr | caw), false));
    assert_eq!(drained_masks(&mut mixed), [(cs, mw, cs | rt, sr | caw)]);
    assert_eq!(mixed.producer_stages_or(QueueKind::Graphics, all), cs | rt);
    assert!(mixed.push_memory(mem_b(cs | rt, ssw, ps, sr), false));
    assert_eq!(drained_masks(&mut mixed), [(cs | rt, ssw, ps, sr)]);
    assert_eq!(
        mixed.producer_stages_or(QueueKind::Graphics, all),
        cs | rt,
        "missing COLOR_ATTACHMENT_WRITE refuses to narrow COLOR_ATTACHMENT_OUTPUT producer"
    );
    assert!(mixed.push_memory(mem_b(cs | rt, ssw | caw, ps, sr), false));
    assert_eq!(drained_masks(&mut mixed), [(cs | rt, ssw | caw, ps, sr)]);
    assert_eq!(
        mixed.producer_stages_or(QueueKind::Graphics, all),
        ps,
        "covering both compute and color-attachment writes narrows active_producer_stages"
    );

    let mut unknown = LazyBarrierState::default();
    assert!(unknown.push_memory(mem_b(cs, ssw, ps, sr), false));
    assert_eq!(drained_masks(&mut unknown), [(cs, ssw, ps, sr)]);
    assert_eq!(
        unknown.producer_stages_or(QueueKind::Graphics, all),
        all,
        "producer_unknown stays unknown after narrow SHADER_STORAGE_WRITE"
    );
    assert!(unknown.push_memory(mem_b(all, ssw, ps, sr), false));
    assert_eq!(drained_masks(&mut unknown), [(all, ssw, ps, sr)]);
    assert_eq!(
        unknown.producer_stages_or(QueueKind::Graphics, all),
        all,
        "producer_unknown still requires MEMORY_WRITE even with ALL_COMMANDS src_stage_mask"
    );
}

#[test]
fn deferred_barrier_survives_draws_and_clear_attachments_flushes_before_copy() {
    let Some((backend, rt, cmd)) = list_in_pass() else {
        return;
    };
    use vesuvite_gpu_abi::{HostBackend, MemoryKind, MemoryPool};

    let mgr = backend.cmd_manager();
    backend.cmd_barrier(cmd, &[compute_uav_global()], &[], &[]);
    assert_eq!(pass_and_pending(&backend, cmd), (true, true));
    mgr.with_slot_mut(cmd, |slot| mgr.flush_for_pass_graphics(slot)).expect("live list");
    assert_eq!(pass_and_pending(&backend, cmd), (true, true), "a draw keeps the pass and the deferred barrier");
    backend.cmd_clear_rtv(cmd, rt, &color_rtv(), [0.0; 4], &[]);
    assert_eq!(pass_and_pending(&backend, cmd), (true, true), "an in-pass attachment clear keeps them too");

    let src = backend.create_buffer(MemoryKind::Card, MemoryPool::Copies, 256, false, false).expect("create src");
    let dst = backend.create_buffer(MemoryKind::Card, MemoryPool::Copies, 256, false, false).expect("create dst");
    backend.cmd_copy_buffer_region(cmd, dst, 0, src, 0, 64);
    assert_eq!(pass_and_pending(&backend, cmd), (false, false), "non-graphics work ends the pass and emits first");
    finish_pass_list(&backend, rt, cmd);
    backend.destroy_buffer(src);
    backend.destroy_buffer(dst);
}

#[test]
fn clear_attachments_calls_flush_before_checking_rendering_active() {
    let Some((backend, rt, cmd)) = list_in_pass() else {
        return;
    };
    use vesuvite_gpu_abi::HostBackend;

    let mgr = backend.cmd_manager();
    let cs = vk::PipelineStageFlags2::COMPUTE_SHADER;
    let to_pixel = mem_b(cs, vk::AccessFlags2::SHADER_STORAGE_WRITE, vk::PipelineStageFlags2::FRAGMENT_SHADER, vk::AccessFlags2::SHADER_READ);
    mgr.with_slot_mut(cmd, |slot| assert!(slot.lazy_barriers.push_memory(to_pixel, false))).expect("live list");
    assert_eq!(pass_and_pending(&backend, cmd), (true, true));
    backend.cmd_clear_rtv(cmd, rt, &color_rtv(), [0.0; 4], &[]);
    assert_eq!(
        pass_and_pending(&backend, cmd),
        (false, false),
        "a barrier the clear's graphics stages wait on is emitted outside the pass before the clear"
    );

    assert_eq!(mgr.with_slot_mut(cmd, |slot| mgr.ensure_rendering_slot(slot)), Some(true));
    backend.cmd_barrier(cmd, &[compute_uav_global()], &[], &[]);
    backend.cmd_clear_rtv(cmd, rt, &color_rtv(), [1.0; 4], &[]);
    assert_eq!(pass_and_pending(&backend, cmd), (true, true), "a deferrable barrier stays pending over an in-pass clear");
    finish_pass_list(&backend, rt, cmd);
}

#[test]
fn timestamp_keeps_deferred_barrier_inside_pass() {
    let Some((backend, rt, cmd)) = list_in_pass() else {
        return;
    };
    use vesuvite_gpu_abi::{HostBackend, QueryKind};

    let mgr = backend.cmd_manager();
    if !mgr.timing.queue_queries(QueueKind::Graphics).timestamps {
        finish_pass_list(&backend, rt, cmd);
        skip("graphics queue has no timestamps");
        return;
    }
    if !mgr.device.host_query_reset() {
        finish_pass_list(&backend, rt, cmd);
        skip("no host query reset, so a fresh slot resets outside the pass");
        return;
    }
    let pool = backend.create_query_pool(QueryKind::Timestamp, 2).expect("create timestamp pool");
    backend.cmd_barrier(cmd, &[compute_uav_global()], &[], &[]);
    assert_eq!(pass_and_pending(&backend, cmd), (true, true));
    let before = mgr.timing.refused_writes();
    backend.cmd_write_timestamp(cmd, pool, 0);
    let recorded = mgr.with_slot_mut(cmd, |slot| slot.written_queries.contains(&(pool, 0))).expect("live list");
    assert!(recorded, "the in-pass timestamp is recorded");
    assert_eq!(mgr.timing.refused_writes(), before, "it is not refused");
    assert_eq!(pass_and_pending(&backend, cmd), (true, true), "it keeps the pass and the deferred barrier");
    finish_pass_list(&backend, rt, cmd);
    backend.destroy_query_pool(pool);
}

#[test]
fn in_pass_timestamp_needing_cmd_reset_is_refused_without_splitting_the_pass() {
    let Some((backend, rt, cmd)) = list_in_pass() else {
        return;
    };
    use vesuvite_gpu_abi::{HostBackend, QueryKind};

    let mgr = backend.cmd_manager();
    if !mgr.timing.queue_queries(QueueKind::Graphics).timestamps {
        finish_pass_list(&backend, rt, cmd);
        skip("graphics queue has no timestamps");
        return;
    }
    if !mgr.device.host_query_reset() {
        finish_pass_list(&backend, rt, cmd);
        skip("no host query reset, so a fresh slot resets outside the pass");
        return;
    }
    let pool = backend.create_query_pool(QueryKind::Timestamp, 2).expect("create timestamp pool");
    let before = mgr.timing.refused_writes();
    backend.cmd_write_timestamp(cmd, pool, 0);
    assert_eq!(mgr.with_slot_mut(cmd, |slot| slot.written_queries.len()), Some(1), "the first write is recorded");
    assert_eq!(mgr.timing.refused_writes(), before, "the first write is not refused");
    backend.cmd_barrier(cmd, &[compute_uav_global()], &[], &[]);
    assert_eq!(pass_and_pending(&backend, cmd), (true, true));
    backend.cmd_write_timestamp(cmd, pool, 0);
    assert_eq!(mgr.timing.refused_writes(), before + 1, "the second write needs a command reset and is refused");
    assert_eq!(mgr.with_slot_mut(cmd, |slot| slot.written_queries.len()), Some(1), "the refused write records nothing");
    assert_eq!(pass_and_pending(&backend, cmd), (true, true), "the refusal neither splits the pass nor flushes the barrier");
    finish_pass_list(&backend, rt, cmd);
    backend.destroy_query_pool(pool);
}

#[test]
fn in_pass_occlusion_preserves_deferred_barrier() {
    let Some((backend, rt, cmd)) = list_in_pass() else {
        return;
    };
    use vesuvite_gpu_abi::{HostBackend, QueryKind};

    let mgr = backend.cmd_manager();
    if !mgr.device.host_query_reset() {
        finish_pass_list(&backend, rt, cmd);
        skip("no host query reset, so a fresh slot resets outside the pass");
        return;
    }
    let pool = backend.create_query_pool(QueryKind::Occlusion, 2).expect("create occlusion pool");
    backend.cmd_barrier(cmd, &[compute_uav_global()], &[], &[]);
    assert_eq!(pass_and_pending(&backend, cmd), (true, true));
    backend.cmd_begin_query(cmd, pool, QueryKind::Occlusion, 0);
    assert_eq!(pass_and_pending(&backend, cmd), (true, true), "an in-pass occlusion begin keeps the deferred barrier");
    backend.cmd_end_query(cmd, pool, QueryKind::Occlusion, 0);
    assert_eq!(pass_and_pending(&backend, cmd), (true, true), "its in-pass end does too");
    finish_pass_list(&backend, rt, cmd);
    backend.destroy_query_pool(pool);
}

#[test]
fn end_rendering_slot_with_pending_deferred_barrier_flushes_cleanly_outside_pass() {
    let Some((backend, rt, cmd)) = list_in_pass() else {
        return;
    };
    use vesuvite_gpu_abi::HostBackend;

    let mgr = backend.cmd_manager();
    backend.cmd_barrier(cmd, &[compute_uav_global()], &[], &[]);
    assert_eq!(pass_and_pending(&backend, cmd), (true, true));
    mgr.with_slot_mut(cmd, |slot| mgr.end_rendering_slot(slot)).expect("live list");
    assert_eq!(pass_and_pending(&backend, cmd), (false, true), "ending the pass leaves the barrier for the next command");
    assert_eq!(mgr.with_slot_mut(cmd, |slot| mgr.ensure_rendering_slot(slot)), Some(true));
    assert_eq!(pass_and_pending(&backend, cmd), (true, false), "the next pass emits it outside any pass before it begins");
    backend.cmd_barrier(cmd, &[compute_uav_global()], &[], &[]);
    mgr.with_slot_mut(cmd, |slot| mgr.end_rendering_slot(slot)).expect("live list");
    assert_eq!(pass_and_pending(&backend, cmd), (false, true));
    finish_pass_list(&backend, rt, cmd);
}

#[test]
fn indirect_budget_flushes_deferred_barrier_before_zero_fill() {
    let Some((backend, rt, cmd)) = list_in_pass() else {
        return;
    };
    let mgr = backend.cmd_manager();
    use vesuvite_gpu_abi::HostBackend;

    backend.cmd_barrier(cmd, &[compute_uav_global()], &[], &[]);
    assert_eq!(pass_and_pending(&backend, cmd), (true, true));
    if mgr.cmd_indirect_budget(cmd).is_none() {
        finish_pass_list(&backend, rt, cmd);
        skip("no addressable budget buffer");
        return;
    }
    let pending = mgr.with_slot_mut(cmd, |slot| (slot.rendering_active, slot.lazy_barriers.pending_counts())).expect("live list");
    assert_eq!(pending, (false, (0, 1, 0)), "only the zero-fill barrier is pending: the deferred one was emitted before the fill");
    assert_eq!(mgr.with_slot_mut(cmd, |slot| mgr.ensure_rendering_slot(slot)), Some(true));
    backend.cmd_barrier(cmd, &[compute_uav_global()], &[], &[]);
    assert_eq!(pass_and_pending(&backend, cmd), (true, true), "a barrier deferred at close is emitted before the budget read-back");
    finish_pass_list(&backend, rt, cmd);
}

fn slot() -> super::CmdListSlot {
    let bundle = super::RecycledCmdPool {
        pool: vk::CommandPool::null(),
        room: Default::default(),
        buf: vk::CommandBuffer::null(),
        dispatch_scratch: None,
        dispatch_budget: None,
        budget_back: None,
    };
    super::CmdListSlot::new(QueueKind::Graphics, bundle, true)
}

#[test]
fn internal_pass_keeps_dynamic_state_fields_and_open_resets_them() {
    let mut slot = slot();
    slot.blend_constants = [0.25; 4];
    slot.stencil_ref = 5;
    slot.depth_bounds = (0.1, 0.9);
    slot.invalidate_gfx_after_internal();
    assert_eq!(slot.blend_constants, [0.25; 4]);
    assert_eq!(slot.stencil_ref, 5);
    assert_eq!(slot.depth_bounds, (0.1, 0.9));
    assert!(slot.dyn_defaults_dirty);
    slot.reset_state();
    assert_eq!(slot.blend_constants, [0.0; 4]);
    assert_eq!(slot.stencil_ref, 0);
    assert_eq!(slot.depth_bounds, (0.0, 1.0));
    assert!(!slot.dyn_defaults_dirty);
}

fn minimal_frag_spv() -> Vec<u8> {
    let words: &[u32] = &[
        0x0723_0203, 0x0001_0000, 0x0008_0001, 14, 0,
        (2 << 16) | 17, 1,
        (3 << 16) | 14, 0, 1,
        (6 << 16) | 15, 4, 4, 0x6E69_616D, 0, 9,
        (3 << 16) | 16, 4, 7,
        (4 << 16) | 71, 9, 30, 0,
        (2 << 16) | 19, 2,
        (3 << 16) | 33, 3, 2,
        (3 << 16) | 22, 6, 32,
        (4 << 16) | 23, 7, 6, 4,
        (4 << 16) | 32, 8, 3, 7,
        (4 << 16) | 59, 8, 9, 3,
        (4 << 16) | 43, 6, 10, 0x3F80_0000,
        (4 << 16) | 43, 6, 11, 0x3F00_0000,
        (7 << 16) | 44, 7, 12, 10, 11, 11, 10,
        (5 << 16) | 54, 2, 4, 0, 3,
        (2 << 16) | 248, 5,
        (3 << 16) | 62, 9, 12,
        (1 << 16) | 253,
        (1 << 16) | 56,
    ];
    words.iter().flat_map(|w| w.to_le_bytes()).collect()
}

#[test]
fn memo_skipped_setters_still_reach_the_draw_after_an_internal_pass_rebind() {
    use std::sync::Arc;

    use vesuvite_gpu_abi::{
        BarrierLayout, BlendDesc, DepthStencilDesc1, DsvDesc, DxgiFormat, GraphicsPipelineDesc, HostBackend,
        IndexStripCut, MemoryPool, PrimitiveTopology, PrimitiveTopologyType, RasterizerDesc, Rect, ResourceDesc,
        RecordsBind, RtFormatArray, RtvDesc, SampleDesc, ShaderBytecode, ShaderStage, ShaderTarget, StageBindingSchema, Viewport,
    };
    use vesuvite_gpu_abi::interface::ShaderInterface;

    use crate::VulkanBackend;
    use crate::instance::WindowSurfaceDesc;

    const W: u32 = 16;
    let Some(backend) = require_device(VulkanBackend::new(WindowSurfaceDesc::Headless)) else { return };
    if let Err(e) = backend.create_final_set(vesuvite_gpu_abi::FINAL_VIEW_SLOTS) {
        return crate::device_gate::skip(format!("no final set here: {e}"));
    }
    let schema = StageBindingSchema { interface: Some(ShaderInterface::Records { k_high: 0 }), ..StageBindingSchema::default() };
    let desc = |format: DxgiFormat, flags: u32| ResourceDesc {
        dimension: 3,
        width: u64::from(W),
        height: W,
        depth_or_array_size: 1,
        mip_levels: 1,
        format,
        flags,
        ..ResourceDesc::default()
    };
    let create = |desc: &ResourceDesc, what: &str| {
        backend
            .create_image(MemoryPool::Textures, desc, BarrierLayout::UNDEFINED.0, &[], None)
            .unwrap_or_else(|e| panic!("create {what} failed: {e:?}"))
    };
    let ds = create(&desc(DxgiFormat::D32_FLOAT_S8X24_UINT, 0x2), "ds");
    let d = create(&desc(DxgiFormat::D32_FLOAT, 0x2), "d");
    let rt = create(&desc(DxgiFormat::R8G8B8A8_UNORM, 0x1), "rt");

    let mgr = backend.cmd_manager();
    let depth_bounds_supported = mgr.device.caps.depth_bounds;
    let vs: Arc<[u8]> = Arc::from(include_bytes!("../shaders/depth_plane.vert.spv").as_slice());
    let ps: Arc<[u8]> = Arc::from(minimal_frag_spv());
    let mut rt_formats = RtFormatArray::default();
    rt_formats.num_render_targets = 1;
    rt_formats.rt_formats[0] = DxgiFormat::R8G8B8A8_UNORM;
    let mut blend = BlendDesc::default();
    blend.render_target[0] = vesuvite_gpu_abi::RenderTargetBlendDesc {
        blend_enable: 1,
        src_blend: 14,
        dest_blend: 15,
        blend_op: 1,
        src_blend_alpha: 20,
        dest_blend_alpha: 21,
        blend_op_alpha: 1,
        render_target_write_mask: 0x0F,
        ..vesuvite_gpu_abi::RenderTargetBlendDesc::default()
    };
    let stencil_op = vesuvite_gpu_abi::DepthStencilOpDesc {
        stencil_fail_op: 1,
        stencil_depth_fail_op: 1,
        stencil_pass_op: 3,
        stencil_func: 4,
    };
    let depth_stencil = DepthStencilDesc1 {
        base: vesuvite_gpu_abi::DepthStencilDesc {
            depth_enable: 1,
            depth_write_mask: 0,
            depth_func: 8,
            stencil_enable: 1,
            stencil_read_mask: 0xFF,
            stencil_write_mask: 0xFF,
            front_face: stencil_op,
            back_face: stencil_op,
        },
        depth_bounds_test_enable: i32::from(depth_bounds_supported),
    };
    let pso = backend
        .create_graphics_pipeline(&GraphicsPipelineDesc {
            vs: Some(ShaderBytecode::new(ShaderTarget::Spirv, ShaderStage::Vertex, vs, 0x6465_7874_1001, None)),
            ms: None,
            ps: Some(ShaderBytecode::new(ShaderTarget::Spirv, ShaderStage::Pixel, ps, 0x6465_7874_1002, None)),
            gs: None,
            stage0_schema: schema.clone(),
            ps_schema: schema,
            blend,
            sample_mask: u32::MAX,
            rasterizer: RasterizerDesc { fill_mode: 3, cull_mode: 1, depth_clip_enable: 1, ..RasterizerDesc::default() },
            depth_stencil,
            input_layout: Vec::new(),
            strip_cut: IndexStripCut::Disabled,
            topology_type: PrimitiveTopologyType::Triangle,
            rt_formats,
            dsv_format: DxgiFormat::D32_FLOAT_S8X24_UINT,
            sample_desc: SampleDesc::default(),
            quad_mask: None,
            cache_key: 0x6465_7874_1003,
        })
        .expect("create graphics pipeline failed");

    let rtv = RtvDesc { format: DxgiFormat::R8G8B8A8_UNORM, dimension: 4, ..RtvDesc::default() };
    let dsv = |format| DsvDesc { format, dimension: 3, ..DsvDesc::default() };
    let attachment_barriers = [
        vesuvite_gpu_abi::TextureBarrier {
            sync: [BarrierSync::RENDER_TARGET.0, BarrierSync::RENDER_TARGET.0],
            access: [BarrierAccess::RENDER_TARGET.0, BarrierAccess::RENDER_TARGET.0],
            layout: [BarrierLayout::RENDER_TARGET.0, BarrierLayout::RENDER_TARGET.0],
            image: rt,
            sub: [0, 1, 0, 1, 0, 1],
            discard: false,
        },
        vesuvite_gpu_abi::TextureBarrier {
            sync: [BarrierSync::DEPTH_STENCIL.0, BarrierSync::DEPTH_STENCIL.0],
            access: [
                BarrierAccess::DEPTH_STENCIL_WRITE.0,
                BarrierAccess::DEPTH_STENCIL_WRITE.0 | BarrierAccess::DEPTH_STENCIL_READ.0,
            ],
            layout: [BarrierLayout::DEPTH_STENCIL_WRITE.0, BarrierLayout::DEPTH_STENCIL_WRITE.0],
            image: ds,
            sub: [0, 1, 0, 1, 0, 2],
            discard: false,
        },
    ];
    let cmd = backend.create_cmd_list(QueueKind::Graphics, true).expect("create open graphics cmd list");
    backend.cmd_clear_rtv(cmd, rt, &rtv, [0.0; 4], &[]);
    backend.cmd_clear_dsv(cmd, ds, &dsv(DxgiFormat::D32_FLOAT_S8X24_UINT), 3, 0.5, 0, &[]);
    backend.cmd_clear_dsv(cmd, d, &dsv(DxgiFormat::D32_FLOAT), 1, 0.25, 0, &[]);
    backend.cmd_barrier(cmd, &[], &attachment_barriers, &[]);
    backend.cmd_set_render_targets(cmd, &[(rt, rtv)], Some((ds, dsv(DxgiFormat::D32_FLOAT_S8X24_UINT))));
    backend.cmd_set_viewports(
        cmd,
        &[Viewport { top_left_x: 0.0, top_left_y: 0.0, width: W as f32, height: W as f32, min_depth: 0.0, max_depth: 1.0 }],
    );
    backend.cmd_set_scissors(cmd, &[Rect { left: 0, top: 0, right: W as i32, bottom: W as i32 }]);
    backend.cmd_set_primitive_topology(cmd, PrimitiveTopology::TRIANGLELIST.0);
    backend
        .cmd_bind_records(cmd, &RecordsBind { compute: false, pipeline: Some(pso), push: &[0; 64], first: 0..32, pixel: 32..64 })
        .expect("bind");
    backend.cmd_set_blend_factor(cmd, [0.25; 4]);
    backend.cmd_set_stencil_ref(cmd, 5);
    backend.cmd_set_depth_bounds(cmd, 0.1, 0.9);
    assert!(backend.cmd_draw_instanced(cmd, 3, 1, 0, 0), "first draw must record");

    let extract_before = crate::shaders::depth_extract_dispatches();
    backend.cmd_copy_image_whole(cmd, d, ds);
    assert!(
        crate::shaders::depth_extract_dispatches() > extract_before,
        "the D32S8 to D32 copy must take the depth-extract internal pass"
    );

    let (bound, dirty, blend_constants, stencil_ref, bounds) = mgr
        .with_slot_mut(cmd, |slot| {
            (slot.bound_gfx.is_some(), slot.dyn_defaults_dirty, slot.blend_constants, slot.stencil_ref, slot.depth_bounds)
        })
        .expect("live list");
    assert!(bound, "the internal pass rebinds the previous pipeline");
    assert!(!dirty, "the rebind re-emits the dynamic defaults from the slot fields");
    assert_eq!(blend_constants, [0.25; 4]);
    assert_eq!(stencil_ref, 5);
    if depth_bounds_supported {
        assert_eq!(bounds, (0.1, 0.9));
    }

    backend.cmd_barrier(cmd, &[], &attachment_barriers, &[]);
    assert!(backend.cmd_draw_instanced(cmd, 3, 1, 0, 0), "second draw must record");
    backend.close_cmd_list(cmd).expect("close list");
    assert_eq!(backend.cmd_fault(cmd), None);
    backend.queue_submit(QueueKind::Graphics, &[cmd], &[], &[]).expect("submit list");
    backend.wait_idle();
    assert_eq!(backend.cmd_fault(cmd), None);

    backend.open_cmd_list(cmd).expect("reopen list");
    let reopened = mgr
        .with_slot_mut(cmd, |slot| (slot.blend_constants, slot.stencil_ref, slot.depth_bounds, slot.dyn_defaults_dirty))
        .expect("live list");
    assert_eq!(reopened, ([0.0; 4], 0, (0.0, 1.0), true), "a fresh recording owes its draw state to the first graphics pipeline");

    backend.destroy_cmd_list(cmd);
    backend.destroy_pipeline(pso);
    backend.destroy_image(rt);
    backend.destroy_image(d);
    backend.destroy_image(ds);
}

#[test]
fn index_and_vertex_buffer_barriers_preserve_shader_read_for_bda_fetches() {
    let vb_access = map_access(
        BarrierAccess::VERTEX_BUFFER.0,
        BarrierSync::VERTEX_SHADING.0,
        true,
    );
    assert!(vb_access.contains(vk::AccessFlags2::VERTEX_ATTRIBUTE_READ));
    assert!(vb_access.contains(vk::AccessFlags2::SHADER_READ));

    let ib_access = map_access(
        BarrierAccess::INDEX_BUFFER.0,
        BarrierSync::INDEX_INPUT.0,
        true,
    );
    assert!(ib_access.contains(vk::AccessFlags2::INDEX_READ));
    assert!(ib_access.contains(vk::AccessFlags2::SHADER_READ));

    let base_stages = vk::PipelineStageFlags2::INDEX_INPUT
        | vk::PipelineStageFlags2::VERTEX_SHADER
        | vk::PipelineStageFlags2::GEOMETRY_SHADER
        | vk::PipelineStageFlags2::COMPUTE_SHADER;
    let mesh_stages =
        vk::PipelineStageFlags2::TASK_SHADER_EXT | vk::PipelineStageFlags2::MESH_SHADER_EXT;

    for has_mesh in [false, true] {
        let idx_sync = map_sync(BarrierSync::INDEX_INPUT.0, has_mesh, true);
        assert!(idx_sync.contains(base_stages));
        assert_eq!(idx_sync.contains(mesh_stages), has_mesh);

        let (leg_stage, leg_access, _) =
            legacy_state_to_vk(ResourceState::INDEX_BUFFER.0, false, has_mesh, true);
        assert!(leg_stage.contains(base_stages));
        assert_eq!(leg_stage.contains(mesh_stages), has_mesh);
        assert!(leg_access.contains(vk::AccessFlags2::INDEX_READ));
        assert!(leg_access.contains(vk::AccessFlags2::SHADER_READ));

        let (_, gfx_ib_access) = mask_for_queue_kind(idx_sync, ib_access, QueueKind::Graphics);
        assert!(gfx_ib_access.contains(vk::AccessFlags2::INDEX_READ));
        assert!(gfx_ib_access.contains(vk::AccessFlags2::SHADER_READ));

        let (_, gfx_leg_access) = mask_for_queue_kind(leg_stage, leg_access, QueueKind::Graphics);
        assert!(gfx_leg_access.contains(vk::AccessFlags2::INDEX_READ));
        assert!(gfx_leg_access.contains(vk::AccessFlags2::SHADER_READ));

        let vs_sync = map_sync(BarrierSync::VERTEX_SHADING.0, has_mesh, true);
        let (_, gfx_vb_access) = mask_for_queue_kind(vs_sync, vb_access, QueueKind::Graphics);
        assert!(gfx_vb_access.contains(vk::AccessFlags2::VERTEX_ATTRIBUTE_READ));
        assert!(gfx_vb_access.contains(vk::AccessFlags2::SHADER_READ));

        let (_, compute_ib_access) = mask_for_queue_kind(idx_sync, ib_access, QueueKind::Compute);
        assert!(compute_ib_access.contains(vk::AccessFlags2::SHADER_READ));

        let (_, compute_leg_access) = mask_for_queue_kind(leg_stage, leg_access, QueueKind::Compute);
        assert!(compute_leg_access.contains(vk::AccessFlags2::SHADER_READ));
    }
}

#[test]
fn resolve_masks_never_narrows_all_commands_when_it_would_strip_src_access() {
    let all = vk::PipelineStageFlags2::ALL_COMMANDS;
    let cs = vk::PipelineStageFlags2::COMPUTE_SHADER;
    let transfer = vk::PipelineStageFlags2::TRANSFER;
    let copy = vk::PipelineStageFlags2::COPY;
    let indirect = vk::PipelineStageFlags2::DRAW_INDIRECT;
    let mw = vk::AccessFlags2::MEMORY_WRITE;
    let ssw = vk::AccessFlags2::SHADER_STORAGE_WRITE;
    let caw = vk::AccessFlags2::COLOR_ATTACHMENT_WRITE;
    let tw = vk::AccessFlags2::TRANSFER_WRITE;
    let sr = vk::AccessFlags2::SHADER_READ;
    let mr = vk::AccessFlags2::MEMORY_READ;
    let general = vk::ImageLayout::GENERAL;
    let dst_opt = vk::ImageLayout::TRANSFER_DST_OPTIMAL;

    let narrowed_state = |dst_stage: vk::PipelineStageFlags2| {
        let mut state = compute_producer_state();
        assert!(state.push_memory(mem_b(cs, mw, dst_stage, mr), false));
        assert_eq!(drained_masks(&mut state), [(cs, mw, dst_stage, mr)]);
        assert_eq!(state.producer_stages_or(QueueKind::Graphics, all), dst_stage);
        state
    };

    for narrowed_stage in [transfer, copy, indirect] {
        for src_access in [ssw, caw, ssw | tw] {
            let mut mem_state = narrowed_state(narrowed_stage);
            assert!(mem_state.push_memory(mem_b(all, src_access, cs, sr), false));
            assert_eq!(
                drained_masks(&mut mem_state),
                [(all, src_access, cs, sr)],
                "memory barrier must keep ALL_COMMANDS so {src_access:?} is not stripped by {narrowed_stage:?}"
            );

            let mut buf_state = narrowed_state(narrowed_stage);
            assert!(buf_state.push_buffer(buf_b(1, 0, 64, all, src_access, cs, sr), false));
            let (mut mem, mut buf, mut img) = (Vec::new(), Vec::new(), Vec::new());
            assert!(buf_state.take_end(QueueKind::Graphics, false, &mut mem, &mut buf, &mut img));
            assert_eq!(buf.len(), 1);
            assert_eq!(buf[0].src_stage_mask, all);
            assert_eq!(buf[0].src_access_mask, src_access);

            let mut img_state = narrowed_state(narrowed_stage);
            assert_eq!(
                img_state.push_image(img_b(2, general, dst_opt, all, src_access, cs, sr), false),
                PushImageStatus::Queued
            );
            let (mut mem, mut buf, mut img) = (Vec::new(), Vec::new(), Vec::new());
            assert!(img_state.take_end(QueueKind::Graphics, false, &mut mem, &mut buf, &mut img));
            assert_eq!(img.len(), 1);
            assert_eq!(img[0].src_stage_mask, all);
            assert_eq!(img[0].src_access_mask, src_access);
        }

        let mut mw_state = narrowed_state(narrowed_stage);
        assert!(mw_state.push_memory(mem_b(all, mw, cs, sr), false));
        assert_eq!(
            drained_masks(&mut mw_state),
            [(narrowed_stage, mw, cs, sr)],
            "MEMORY_WRITE still narrows to {narrowed_stage:?}"
        );
    }

    for transfer_stage in [transfer, copy] {
        let mut tw_state = narrowed_state(transfer_stage);
        assert!(tw_state.push_memory(mem_b(all, tw, cs, sr), false));
        assert_eq!(
            drained_masks(&mut tw_state),
            [(transfer_stage, tw, cs, sr)],
            "matching TRANSFER_WRITE still narrows to {transfer_stage:?}"
        );
    }
}

#[test]
fn drain_resolved_ignores_execution_only_dst_stages_for_active_producers() {
    let all = vk::PipelineStageFlags2::ALL_COMMANDS;
    let cs = vk::PipelineStageFlags2::COMPUTE_SHADER;
    let bot = vk::PipelineStageFlags2::BOTTOM_OF_PIPE;
    let mw = vk::AccessFlags2::MEMORY_WRITE;

    let mut state = compute_producer_state();
    assert!(state.push_memory(mem_b(cs, mw, bot, vk::AccessFlags2::NONE), false));
    assert_eq!(drained_masks(&mut state), [(cs, mw, bot, vk::AccessFlags2::NONE)]);
    assert_eq!(
        state.producer_stages_or(QueueKind::Graphics, all),
        cs,
        "BOTTOM_OF_PIPE dst stage must not overwrite active_producer_stages"
    );
}
