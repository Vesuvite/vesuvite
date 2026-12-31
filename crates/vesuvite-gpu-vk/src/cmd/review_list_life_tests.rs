use vesuvite_gpu_abi::{
    AliasedResource, BarrierAccess, BarrierLayout, BarrierSync, CmdFault, DxgiFormat, HostBackend,
    ImageId, LegacyBarrier, MemoryKind, MemoryPool, QueueKind, ResourceDesc, TextureBarrier,
};

use super::CmdListHandle;
use crate::{VulkanBackend, mock_driver};

fn placed_common_image(backend: &VulkanBackend) -> (vesuvite_gpu_abi::HeapId, ImageId) {
    let desc = ResourceDesc {
        dimension: 3,
        width: 32,
        height: 32,
        depth_or_array_size: 1,
        mip_levels: 1,
        format: DxgiFormat::R8G8B8A8_UNORM,
        flags: 0x1,
        ..ResourceDesc::default()
    };
    let (size, _) = backend.resource_allocation_info(&desc);
    let heap = backend
        .create_heap(MemoryKind::Card, MemoryPool::Textures, size.max(1 << 16), true)
        .expect("create texture heap");
    let image = backend
        .create_placed_image(heap, 0, &desc, BarrierLayout::COMMON.0, &[], None)
        .expect("create initialized placed image");
    (heap, image)
}

fn common_to_rt(image: ImageId) -> TextureBarrier {
    TextureBarrier {
        sync: [BarrierSync::NONE.0, BarrierSync::RENDER_TARGET.0],
        access: [BarrierAccess::NO_ACCESS.0, BarrierAccess::RENDER_TARGET.0],
        layout: [BarrierLayout::COMMON.0, BarrierLayout::RENDER_TARGET.0],
        image,
        sub: [0, 1, 0, 1, 0, 1],
        discard: false,
    }
}

fn record_list(backend: &VulkanBackend, f: impl FnOnce(CmdListHandle)) -> CmdListHandle {
    let cmd = backend.create_cmd_list(QueueKind::Graphics, true).expect("create list");
    f(cmd);
    assert_eq!(backend.cmd_fault(cmd), None);
    backend.close_cmd_list(cmd).expect("close list");
    cmd
}

#[test]
fn pt6_claim_after_pending_alias_rearm_cannot_submit_before_rearm() {
    let b = mock_driver::backend();
    let mgr = b.cmd_manager();
    let (heap, image) = placed_common_image(&b);
    let claims = |cmd| mgr.with_slot_mut(cmd, |s| s.claimed_first_uses().count()).expect("live");
    let rearms = |cmd| mgr.with_slot_mut(cmd, |s| s.rearmed_first_uses().count()).expect("live");
    let deps = |cmd| mgr.with_slot_mut(cmd, |s| s.depends_on_first_use.len()).expect("live");

    let r = record_list(&b, |c| {
        b.cmd_legacy_barriers(
            c,
            &[LegacyBarrier::Aliasing { before: None, after: Some(AliasedResource::Image(image)) }],
        );
    });
    let c = record_list(&b, |c| {
        b.cmd_barrier(c, &[], &[common_to_rt(image)], &[]);
    });
    let d = record_list(&b, |c| {
        b.cmd_barrier(c, &[], &[common_to_rt(image)], &[]);
    });

    assert_eq!((rearms(r), claims(r), deps(r)), (1, 0, 0));
    assert_eq!((rearms(c), claims(c), deps(c)), (0, 1, 1), "C must depend on R's pending rearm");
    assert_eq!((rearms(d), claims(d), deps(d)), (0, 0, 1), "D depends on C's pending claim");

    assert!(
        b.queue_submit(QueueKind::Graphics, &[c], &[], &[]).is_err(),
        "C alone must not submit an early UNDEFINED discard ahead of R's pending rearm"
    );
    assert!(
        b.queue_submit(QueueKind::Graphics, &[c, r], &[], &[]).is_err(),
        "[C, R] in wrong order must be refused"
    );
    assert!(
        b.queue_submit(QueueKind::Graphics, &[c, d], &[], &[]).is_err(),
        "[C, D] without R must be refused"
    );
    assert_eq!(claims(c), 1, "refused submits must not commit C's claim");
    assert_eq!(rearms(r), 1, "refused submits must not commit R's rearm");

    b.queue_submit(QueueKind::Graphics, &[r, c, d], &[], &[])
        .expect("[R, C, D] in order satisfies rearm then claim then use");
    assert_eq!((rearms(r), claims(c), deps(c), deps(d)), (0, 0, 0, 0));

    let same = record_list(&b, |cmd| {
        b.cmd_legacy_barriers(
            cmd,
            &[LegacyBarrier::Aliasing { before: None, after: Some(AliasedResource::Image(image)) }],
        );
        b.cmd_barrier(cmd, &[], &[common_to_rt(image)], &[]);
    });
    assert_eq!((rearms(same), claims(same), deps(same)), (1, 1, 0), "same-list rearm needs no external dep");
    b.queue_submit(QueueKind::Graphics, &[same], &[], &[]).expect("same-list rearm+claim submits alone");

    let r2 = record_list(&b, |cmd| {
        b.cmd_legacy_barriers(
            cmd,
            &[LegacyBarrier::Aliasing { before: None, after: Some(AliasedResource::Image(image)) }],
        );
    });
    let c2 = record_list(&b, |cmd| {
        b.cmd_barrier(cmd, &[], &[common_to_rt(image)], &[]);
    });
    assert!(b.queue_submit(QueueKind::Graphics, &[c2], &[], &[]).is_err());
    b.queue_submit(QueueKind::Graphics, &[r2], &[], &[]).expect("submit R2 first");
    b.queue_submit(QueueKind::Graphics, &[c2], &[], &[]).expect("C2 submits after R2 committed");

    b.wait_idle();
    for cmd in [r, c, d, same, r2, c2] {
        b.destroy_cmd_list(cmd);
    }
    b.destroy_image(image);
    b.destroy_heap(heap);
}

#[test]
fn pt6_discarded_alias_rearm_faults_dependent_claim_and_preserves_image() {
    let b = mock_driver::backend();
    let mgr = b.cmd_manager();
    let (heap, image) = placed_common_image(&b);
    let claims = |cmd| mgr.with_slot_mut(cmd, |s| s.claimed_first_uses().count()).expect("live");
    let deps = |cmd| mgr.with_slot_mut(cmd, |s| s.depends_on_first_use.len()).expect("live");

    let r = record_list(&b, |cmd| {
        b.cmd_legacy_barriers(
            cmd,
            &[LegacyBarrier::Aliasing { before: None, after: Some(AliasedResource::Image(image)) }],
        );
    });
    let c = record_list(&b, |cmd| {
        b.cmd_barrier(cmd, &[], &[common_to_rt(image)], &[]);
    });
    let d = record_list(&b, |cmd| {
        b.cmd_barrier(cmd, &[], &[common_to_rt(image)], &[]);
    });

    b.discard_cmd_list(r);
    assert_eq!(b.cmd_fault(c), Some(CmdFault::MissingImage), "discarded rearm faults dependent claim C");
    assert_eq!(b.cmd_fault(d), Some(CmdFault::MissingImage), "discarded rearm cascades fault to D relying on C");
    assert!(b.queue_submit(QueueKind::Graphics, &[c], &[], &[]).is_err());
    assert!(b.queue_submit(QueueKind::Graphics, &[d], &[], &[]).is_err());

    let e = record_list(&b, |cmd| {
        b.cmd_barrier(cmd, &[], &[common_to_rt(image)], &[]);
    });
    assert_eq!((claims(e), deps(e)), (0, 0), "fresh list E keeps committed contents instead of UNDEFINED");
    assert_eq!(b.cmd_fault(e), None);
    b.queue_submit(QueueKind::Graphics, &[e], &[], &[]).expect("fresh list E submits cleanly");

    b.wait_idle();
    for cmd in [r, c, d, e] {
        b.destroy_cmd_list(cmd);
    }
    b.destroy_image(image);
    b.destroy_heap(heap);
}
