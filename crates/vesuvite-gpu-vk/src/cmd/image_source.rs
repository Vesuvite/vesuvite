//! The source half of a title texture barrier, as `cmd_barrier` records it.

use ash::vk;
use vesuvite_gpu_abi::{BarrierLayout, QueueKind, TextureBarrier};

use super::{map_enhanced_src, map_layout, mask_for_queue_kind};
use crate::resource::{ImageUse, barrier_source};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct ImageSource {
    pub(super) old_layout: vk::ImageLayout,
    pub(super) stage: vk::PipelineStageFlags2,
    pub(super) access: vk::AccessFlags2,
    /// The image takes over shared memory: the barrier waits on every earlier write to it and is never narrowed.
    pub(super) handover: bool,
}

pub(super) fn image_source(
    t: &TextureBarrier,
    image_use: ImageUse,
    swapchain_owned: bool,
    has_mesh: bool,
    has_accel: bool,
    queue: QueueKind,
) -> ImageSource {
    let (stage, access) = map_enhanced_src(t.sync[0], t.access[0], has_mesh, has_accel, queue);
    let from_undefined = t.layout[0] == BarrierLayout::UNDEFINED.0;
    let mapped_old = map_layout(t.layout[0], swapchain_owned, false);
    let (old_layout, stage, access) = barrier_source(image_use, from_undefined, t.discard, mapped_old, stage, access);
    let old_layout = if swapchain_owned && t.discard { vk::ImageLayout::UNDEFINED } else { old_layout };
    let (stage, access) = mask_for_queue_kind(stage, access, queue);
    ImageSource {
        old_layout,
        stage,
        access,
        handover: image_use.aliased && (image_use.first || from_undefined),
    }
}

#[cfg(test)]
mod tests {
    use ash::vk::Handle as _;
    use vesuvite_gpu_abi::{BarrierAccess, BarrierSync, ImageId};

    use super::super::map_half;
    use super::super::rendering::{BarrierDomain, LazyBarrierState, PushImageStatus, distinct_prefix};
    use super::*;

    type Stage = vk::PipelineStageFlags2;
    type Access = vk::AccessFlags2;

    const OWN: ImageUse = ImageUse { aliased: false, first: false };
    const SHARED: ImageUse = ImageUse { aliased: true, first: false };

    fn discard(sync: [BarrierSync; 2], access: [BarrierAccess; 2]) -> TextureBarrier {
        TextureBarrier {
            sync: sync.map(|s| s.0),
            access: access.map(|a| a.0),
            layout: [BarrierLayout::UNDEFINED.0, BarrierLayout::RENDER_TARGET.0],
            image: ImageId::from_parts(1, 1),
            sub: [0, 1, 0, 1, 0, 1],
            discard: true,
        }
    }

    fn source(t: &TextureBarrier, image_use: ImageUse) -> ImageSource {
        image_source(t, image_use, false, true, true, QueueKind::Graphics)
    }

    fn vk_barrier(t: &TextureBarrier, image_use: ImageUse, image: u64) -> (vk::ImageMemoryBarrier2<'static>, bool) {
        let src = source(t, image_use);
        let (ds, da) = map_half(t.sync[1], t.access[1], true, true);
        let (ds, da) = mask_for_queue_kind(ds, da, QueueKind::Graphics);
        let barrier = vk::ImageMemoryBarrier2::default()
            .src_stage_mask(src.stage)
            .src_access_mask(src.access)
            .dst_stage_mask(ds)
            .dst_access_mask(da)
            .old_layout(src.old_layout)
            .new_layout(vk::ImageLayout::GENERAL)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .image(vk::Image::from_raw(image))
            .subresource_range(vk::ImageSubresourceRange {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                base_mip_level: 0,
                level_count: 1,
                base_array_layer: 0,
                layer_count: 1,
            });
        (barrier, src.handover)
    }

    /// Queues `b` as `cmd_barrier` does; whether it had to be split from what was pending.
    fn enqueue(state: &mut LazyBarrierState, b: (vk::ImageMemoryBarrier2<'static>, bool)) -> bool {
        if state.needs_ordered_split(&[], &[], &[b]) {
            return true;
        }
        state.close_chains_after_split(&[], &[], &[b]);
        state.push_image(b.0, b.1) == PushImageStatus::NeedsFlush
    }

    #[derive(Default)]
    struct Emitted {
        mem: Vec<vk::MemoryBarrier2<'static>>,
        buf: Vec<vk::BufferMemoryBarrier2<'static>>,
        img: Vec<vk::ImageMemoryBarrier2<'static>>,
    }

    fn flush(state: &mut LazyBarrierState) -> Emitted {
        let mut out = Emitted::default();
        let _ = state.take_flush(BarrierDomain::Graphics, QueueKind::Graphics, true, &mut out.mem, &mut out.buf, &mut out.img);
        out
    }

    fn orders(out: &Emitted, src: (Stage, Access), dst: (Stage, Access)) -> bool {
        out.mem.iter().any(|m| {
            m.src_stage_mask.contains(src.0)
                && m.src_access_mask.contains(src.1)
                && m.dst_stage_mask.contains(dst.0)
                && m.dst_access_mask.contains(dst.1)
        })
    }

    const COMPUTE: (Stage, Access) = (Stage::COMPUTE_SHADER, Access::SHADER_STORAGE_WRITE);
    const COLOR: (Stage, Access) = (Stage::COLOR_ATTACHMENT_OUTPUT, Access::COLOR_ATTACHMENT_WRITE);

    #[test]
    fn a_discard_of_an_image_with_its_own_memory_changes_no_layout() {
        let t = discard([BarrierSync::RENDER_TARGET, BarrierSync::RENDER_TARGET], [BarrierAccess::NO_ACCESS, BarrierAccess::RENDER_TARGET]);
        let own = source(&t, OWN);
        assert_eq!((own.old_layout, own.handover), (vk::ImageLayout::GENERAL, false));
        for shared in [SHARED, ImageUse { first: true, ..SHARED }] {
            let s = source(&t, shared);
            assert_eq!((s.old_layout, s.handover), (vk::ImageLayout::UNDEFINED, true), "{shared:?} shares its memory");
            assert!(s.stage.contains(Stage::ALL_COMMANDS) && s.access.contains(Access::MEMORY_WRITE));
        }
        let in_layout = TextureBarrier { layout: [BarrierLayout::RENDER_TARGET.0; 2], ..t };
        assert_eq!(source(&in_layout, SHARED).old_layout, vk::ImageLayout::UNDEFINED, "a shared image's discard still resets its metadata");
    }

    #[test]
    fn a_swapchain_discard_still_leaves_undefined() {
        let t = discard([BarrierSync::NONE, BarrierSync::RENDER_TARGET], [BarrierAccess::NO_ACCESS, BarrierAccess::RENDER_TARGET]);
        for first in [true, false] {
            let s = image_source(&t, ImageUse { aliased: false, first }, true, true, true, QueueKind::Graphics);
            assert_eq!(s.old_layout, vk::ImageLayout::UNDEFINED, "first={first}");
            let as_target = TextureBarrier { layout: [BarrierLayout::RENDER_TARGET.0; 2], ..t };
            let s = image_source(&as_target, ImageUse { aliased: false, first }, true, true, true, QueueKind::Graphics);
            assert_eq!(s.old_layout, vk::ImageLayout::UNDEFINED, "first={first}, named in a layout");
        }
    }

    #[test]
    fn a_discard_naming_no_access_still_covers_earlier_writes_of_its_stages() {
        let cases = [
            (BarrierSync::RENDER_TARGET, Access::COLOR_ATTACHMENT_WRITE),
            (BarrierSync::DEPTH_STENCIL, Access::DEPTH_STENCIL_ATTACHMENT_WRITE),
            (BarrierSync::COMPUTE_SHADING, Access::SHADER_STORAGE_WRITE),
            (BarrierSync::COPY, Access::TRANSFER_WRITE),
            (BarrierSync::ALL, Access::MEMORY_WRITE),
        ];
        for (sync, write) in cases {
            let t = discard([sync, BarrierSync::COMPUTE_SHADING], [BarrierAccess::NO_ACCESS, BarrierAccess::UNORDERED_ACCESS]);
            let s = source(&t, OWN);
            assert!(!s.stage.is_empty(), "{sync:?} waits");
            assert!(s.access.contains(write), "{sync:?}: {:?}", s.access);
            assert_eq!(mask_for_queue_kind(s.stage, s.access, QueueKind::Graphics).1, s.access, "{sync:?} names only accesses its stages make");
        }
        let kept = TextureBarrier { discard: false, ..discard([BarrierSync::RENDER_TARGET; 2], [BarrierAccess::NO_ACCESS; 2]) };
        assert!(source(&kept, OWN).access.is_empty(), "a barrier that discards nothing keeps what the title names");
    }

    #[test]
    fn an_unsourced_discard_is_nothing_to_record_unless_memory_is_shared() {
        let t = discard([BarrierSync::NONE, BarrierSync::RENDER_TARGET], [BarrierAccess::NO_ACCESS, BarrierAccess::RENDER_TARGET]);
        let mut own = LazyBarrierState::default();
        assert_eq!(own.push_image(vk_barrier(&t, OWN, 1).0, false), PushImageStatus::Elided);
        assert!(own.is_empty());
        let mut shared = LazyBarrierState::default();
        let (b, handover) = vk_barrier(&t, SHARED, 1);
        assert_eq!(shared.push_image(b, handover), PushImageStatus::Queued);
        let out = flush(&mut shared);
        assert_eq!(out.img.len(), 1, "a handover is always recorded");
        assert!(out.img[0].src_stage_mask.contains(Stage::ALL_COMMANDS), "and waits on every earlier write");
    }

    #[test]
    fn chained_discards_share_one_barrier_that_keeps_every_dependency() {
        let first = discard([BarrierSync::COMPUTE_SHADING, BarrierSync::RENDER_TARGET], [BarrierAccess::UNORDERED_ACCESS, BarrierAccess::RENDER_TARGET]);
        let then = discard([BarrierSync::RENDER_TARGET, BarrierSync::COMPUTE_SHADING], [BarrierAccess::NO_ACCESS, BarrierAccess::UNORDERED_ACCESS]);
        for (image, what) in [(2, "another image"), (1, "the same image")] {
            let mut state = LazyBarrierState::default();
            assert!(!enqueue(&mut state, vk_barrier(&first, OWN, 1)));
            assert!(!enqueue(&mut state, vk_barrier(&then, OWN, image)), "{what} needs no second barrier");
            let out = flush(&mut state);
            assert!(out.img.is_empty() && out.buf.is_empty());
            assert!(orders(&out, COMPUTE, COLOR), "{what}: the first barrier holds: {:?}", out.mem);
            assert!(orders(&out, COLOR, COMPUTE), "{what}: the second barrier holds: {:?}", out.mem);
            assert!(orders(&out, COMPUTE, COMPUTE), "{what}: so does the chain through both: {:?}", out.mem);
        }
        let mut state = LazyBarrierState::default();
        assert!(!enqueue(&mut state, vk_barrier(&first, SHARED, 1)));
        assert!(enqueue(&mut state, vk_barrier(&then, SHARED, 2)), "images sharing memory change hands in order");
    }

    #[test]
    fn one_call_naming_an_image_twice_keeps_the_order_of_its_barriers() {
        let to_target = discard([BarrierSync::COMPUTE_SHADING, BarrierSync::RENDER_TARGET], [BarrierAccess::UNORDERED_ACCESS, BarrierAccess::RENDER_TARGET]);
        let back = discard([BarrierSync::RENDER_TARGET, BarrierSync::COMPUTE_SHADING], [BarrierAccess::RENDER_TARGET, BarrierAccess::UNORDERED_ACCESS]);
        let call = [vk_barrier(&to_target, OWN, 1), vk_barrier(&to_target, OWN, 2), vk_barrier(&back, OWN, 1)];
        let mut state = LazyBarrierState::default();
        let (mut img, mut batches) = (&call[..], Vec::new());
        while !img.is_empty() {
            let (batch, rest) = img.split_at(distinct_prefix(img));
            batches.push(batch.len());
            assert!(!state.needs_ordered_split(&[], &[], batch));
            state.close_chains_after_split(&[], &[], batch);
            for &(b, pinned) in batch {
                assert_ne!(state.push_image(b, pinned), PushImageStatus::NeedsFlush);
            }
            img = rest;
        }
        assert_eq!(batches, [2, 1]);
        let out = flush(&mut state);
        assert!(orders(&out, COMPUTE, COMPUTE), "compute before both waits for compute after both: {:?}", out.mem);

        let mut other_mip = call[2];
        other_mip.0.subresource_range.base_mip_level = 1;
        assert_eq!(distinct_prefix(&[call[0], other_mip]), 2, "another mip is another subresource");
        assert_eq!(distinct_prefix(&[]), 0);
    }

    #[test]
    fn a_discard_only_compute_waits_on_stays_pending_in_a_pass() {
        let to_compute = discard([BarrierSync::COMPUTE_SHADING; 2], [BarrierAccess::UNORDERED_ACCESS; 2]);
        let to_target = discard([BarrierSync::COMPUTE_SHADING, BarrierSync::RENDER_TARGET], [BarrierAccess::UNORDERED_ACCESS, BarrierAccess::RENDER_TARGET]);
        let deferrable = |t: &TextureBarrier, image_use| {
            let mut state = LazyBarrierState::default();
            assert!(!enqueue(&mut state, vk_barrier(t, image_use, 1)));
            state.deferrable(QueueKind::Graphics, true)
        };
        assert!(deferrable(&to_compute, OWN));
        assert!(!deferrable(&to_target, OWN), "the pass's own draws wait on it");
        assert!(!deferrable(&to_compute, SHARED), "a handover never waits past a pass");
    }
}
