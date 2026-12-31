//! The copies between a depth texture and its colour twins ([`crate::resource::Twin`]) at the title's barriers.

#[allow(unused_imports)]
use super::*;

pub(super) struct TwinOut {
    pub(super) copy_back: bool,
    pub(super) plane_redraw: Option<(u32, u32, u32, u32)>,
}

impl TwinOut {
    fn skips_stencil_twin(has_stencil: bool, sub: [u32; 6], mips: u32, slices: u32) -> bool {
        has_stencil && !HostList::sub_planes(sub, mips, slices).1
    }

    /// The stencil-plane subresources, counted from the plane's first, that a stencil twin copy of `sub` moves.
    pub(super) fn stencil_rows(sub: [u32; 6], mips: u32, slices: u32) -> Vec<u32> {
        let planes = mips * slices;
        if sub[1] == 0 {
            if sub[0] == u32::MAX {
                return (0..planes).collect();
            }
            return sub[0].checked_sub(planes).filter(|&i| i < planes).into_iter().collect();
        }
        let mip_range = sub[0].min(mips)..sub[0].saturating_add(sub[1]).min(mips);
        (sub[2].min(slices)..sub[2].saturating_add(sub[3]).min(slices))
            .flat_map(|slice| mip_range.clone().map(move |mip| mip + slice * mips))
            .collect()
    }

    /// What one UAV-to-non-UAV exit of `sub` records: always the sub's own copy-back, and the plane redraw for the sub's depth range when a view wrote the plane's twin.
    pub(super) fn of(has_stencil: bool, plane_asked: bool, sub: [u32; 6], mips: u32, slices: u32) -> Self {
        let copy_back = !Self::skips_stencil_twin(has_stencil, sub, mips, slices);
        let covers_depth = HostList::sub_planes(sub, mips, slices).0;
        let plane_redraw = (plane_asked && covers_depth).then(|| {
            if sub == crate::barriers::WHOLE {
                (0, mips.max(1), 0, slices.max(1))
            } else if sub[1] == 0 {
                let m = mips.max(1);
                (sub[0] % m, 1, (sub[0] / m) % slices.max(1), 1)
            } else {
                let fm = sub[0].min(mips.saturating_sub(1));
                let mc = sub[0].saturating_add(sub[1]).min(mips).saturating_sub(fm).max(1);
                let fs = sub[2].min(slices.saturating_sub(1));
                let sc = sub[2].saturating_add(sub[3]).min(slices).saturating_sub(fs).max(1);
                (fm, mc, fs, sc)
            }
        });
        Self { copy_back, plane_redraw }
    }
}

const DEPTH_USERS: u32 = vesuvite_gpu_abi::BarrierSync::DEPTH_STENCIL.0
    | vesuvite_gpu_abi::BarrierSync::ALL_SHADING.0
    | vesuvite_gpu_abi::BarrierSync::COPY.0
    | vesuvite_gpu_abi::BarrierSync::RESOLVE.0;
const TWIN_USERS: u32 =
    vesuvite_gpu_abi::BarrierSync::ALL_SHADING.0 | vesuvite_gpu_abi::BarrierSync::CLEAR_UNORDERED_ACCESS_VIEW.0;

/// A depth texture resting in `COMMON` around a copy that `copy_access` names; the second of the pair leaves the copy.
fn depth_around_copy(
    image: vesuvite_gpu_abi::ImageId,
    sub: [u32; 6],
    copy_access: u32,
) -> [vesuvite_gpu_abi::TextureBarrier; 2] {
    use vesuvite_gpu_abi::{BarrierAccess, BarrierLayout, BarrierSync, TextureBarrier};
    let common = [BarrierLayout::COMMON.0, BarrierLayout::COMMON.0];
    [
        TextureBarrier {
            sync: [DEPTH_USERS, BarrierSync::COPY.0],
            access: [BarrierAccess::COMMON.0, copy_access],
            layout: common,
            image,
            sub,
            discard: false,
        },
        TextureBarrier {
            sync: [BarrierSync::COPY.0, DEPTH_USERS],
            access: [copy_access, BarrierAccess::COMMON.0],
            layout: common,
            image,
            sub,
            discard: false,
        },
    ]
}

/// A twin resting in `UNORDERED_ACCESS` taken into a copy layout and back.
fn twin_around_copy(
    image: vesuvite_gpu_abi::ImageId,
    sub: [u32; 6],
    copy_access: u32,
    copy_layout: u32,
) -> [vesuvite_gpu_abi::TextureBarrier; 2] {
    use vesuvite_gpu_abi::{BarrierAccess, BarrierLayout, BarrierSync, TextureBarrier};
    [
        TextureBarrier {
            sync: [TWIN_USERS, BarrierSync::COPY.0],
            access: [BarrierAccess::UNORDERED_ACCESS.0, copy_access],
            layout: [BarrierLayout::UNORDERED_ACCESS.0, copy_layout],
            image,
            sub,
            discard: false,
        },
        TextureBarrier {
            sync: [BarrierSync::COPY.0, TWIN_USERS],
            access: [copy_access, BarrierAccess::COMMON.0],
            layout: [copy_layout, BarrierLayout::UNORDERED_ACCESS.0],
            image,
            sub,
            discard: false,
        },
    ]
}

/// The batched barriers before and after `HostList::twin_copy`: the depth texture's copied plane and the twin's matching range.
pub(super) fn twin_copy_barriers(
    depth_image: vesuvite_gpu_abi::ImageId,
    twin_image: vesuvite_gpu_abi::ImageId,
    sub: [u32; 6],
    has_stencil: bool,
    mips: u32,
    slices: u32,
    colour: bool,
) -> ([vesuvite_gpu_abi::TextureBarrier; 2], [vesuvite_gpu_abi::TextureBarrier; 2]) {
    use vesuvite_gpu_abi::{BarrierAccess, BarrierLayout};
    let whole = sub == crate::barriers::WHOLE;
    let depth_sub = if !has_stencil || (!whole && sub[1] == 0) {
        sub
    } else if whole {
        [0, mips.max(1), 0, slices.max(1), 1, 1]
    } else {
        [sub[0], sub[1], sub[2], sub[3], 1, 1]
    };
    let twin_sub = if whole {
        sub
    } else if sub[1] == 0 {
        [sub[0] % (mips * slices).max(1), 0, 0, 0, 0, 0]
    } else {
        [sub[0], sub[1], sub[2], sub[3], 0, 1]
    };
    let (depth_access, twin_access, twin_layout) = if colour {
        (BarrierAccess::COPY_SOURCE.0, BarrierAccess::COPY_DEST.0, BarrierLayout::COPY_DEST.0)
    } else {
        (BarrierAccess::COPY_DEST.0, BarrierAccess::COPY_SOURCE.0, BarrierLayout::COPY_SOURCE.0)
    };
    let [depth_in, depth_out] = depth_around_copy(depth_image, depth_sub, depth_access);
    let [twin_in, twin_out] = twin_around_copy(twin_image, twin_sub, twin_access, twin_layout);
    ([depth_in, twin_in], [depth_out, twin_out])
}

/// Whether a depth plane's twin copies straight into the plane: only a 32-bit float plane under `VK_KHR_maintenance8`.
pub(super) const fn can_direct_depth_plane_copy(
    has_maintenance8: bool,
    depth_format: u32,
    sixteen_bit_steps: bool,
) -> bool {
    has_maintenance8 && depth_format == 20 && !sixteen_bit_steps
}

/// The batched barriers around a direct copy of a depth plane's twin into the depth plane (plane 0 only).
pub(super) fn depth_plane_copy_barriers(
    depth_image: vesuvite_gpu_abi::ImageId,
    plane_image: vesuvite_gpu_abi::ImageId,
    first_mip: u32,
    mip_count: u32,
    first_slice: u32,
    slice_count: u32,
) -> ([vesuvite_gpu_abi::TextureBarrier; 2], [vesuvite_gpu_abi::TextureBarrier; 2]) {
    use vesuvite_gpu_abi::{BarrierAccess, BarrierLayout};
    let sub = [first_mip, mip_count, first_slice, slice_count, 0, 1];
    let [depth_in, depth_out] = depth_around_copy(depth_image, sub, BarrierAccess::COPY_DEST.0);
    let [plane_in, plane_out] =
        twin_around_copy(plane_image, sub, BarrierAccess::COPY_SOURCE.0, BarrierLayout::COPY_SOURCE.0);
    ([depth_in, plane_in], [depth_out, plane_out])
}

/// Records into `cmd` the copy of `sub` between `depth` and its `twin`, into the twin where `colour`; false where nothing is to be copied.
pub(super) fn record_twin_copy(
    backend: &dyn vesuvite_gpu_abi::HostBackend,
    cmd: CmdListHandle,
    depth: &Arc<crate::resource::HostTexture>,
    twin: &crate::resource::Twin,
    sub: [u32; 6],
    colour: bool,
) -> bool {
    use vesuvite_gpu_abi::{LegacyBarrier, PlacedSubresourceFootprint, ResourceState, TextureCopyLocation};
    let shape = depth.image_shape();
    let (mips, slices) = (shape.mips, shape.layers);
    if TwinOut::skips_stencil_twin(twin.has_stencil, sub, mips, slices) {
        return false;
    }
    let stencil_rows = twin.has_stencil.then(|| TwinOut::stencil_rows(sub, mips, slices));
    if stencil_rows.as_ref().is_some_and(Vec::is_empty) {
        return false;
    }
    let (into_copy, out_of_copy) =
        twin_copy_barriers(depth.image, twin.colour.image, sub, twin.has_stencil, mips, slices, colour);
    backend.cmd_barrier(cmd, &[], &into_copy, &[]);
    crate::resource::TWINS[2 + usize::from(colour)].fetch_add(1, Ordering::Relaxed);
    let (from, to) = if colour { (depth.image, twin.colour.image) } else { (twin.colour.image, depth.image) };
    let whole = sub == crate::barriers::WHOLE;
    if let Some(stencil_rows) = stencil_rows {
        let planes = mips * slices;
        let (first_from, first_to) = if colour { (planes, 0) } else { (0, planes) };
        if let Some(through) = twin.through {
            let desc = backend.image_desc(depth.image);
            let mut rows = vec![PlacedSubresourceFootprint::default(); planes as usize];
            backend.copyable_footprints(&desc, planes, planes, 0, &mut rows);
            for &i in &stencil_rows {
                let dst = TextureCopyLocation::PlacedFootprint { buffer: through, footprint: rows[i as usize] };
                let src = TextureCopyLocation::SubresourceIndex { image: from, subresource: first_from + i };
                backend.cmd_copy_texture_region_host(cmd, &dst, [0, 0, 0], &src, None);
            }
            backend.cmd_legacy_barriers(
                cmd,
                &[LegacyBarrier::BufferTransition {
                    buffer: through,
                    before: ResourceState::COPY_DEST.0,
                    after: ResourceState::COPY_SOURCE.0,
                }],
            );
            for &i in &stencil_rows {
                let dst = TextureCopyLocation::SubresourceIndex { image: to, subresource: first_to + i };
                let src = TextureCopyLocation::PlacedFootprint { buffer: through, footprint: rows[i as usize] };
                backend.cmd_copy_texture_region_host(cmd, &dst, [0, 0, 0], &src, None);
            }
            backend.cmd_legacy_barriers(
                cmd,
                &[LegacyBarrier::BufferTransition {
                    buffer: through,
                    before: ResourceState::COPY_SOURCE.0,
                    after: ResourceState::COPY_DEST.0,
                }],
            );
        } else {
            for &i in &stencil_rows {
                let dst = TextureCopyLocation::SubresourceIndex { image: to, subresource: first_to + i };
                let src = TextureCopyLocation::SubresourceIndex { image: from, subresource: first_from + i };
                backend.cmd_copy_texture_region(cmd, &dst, [0, 0, 0], &src, None);
            }
        }
    } else if whole {
        backend.cmd_copy_image_whole(cmd, to, from);
    } else if sub[1] == 0 {
        let dst = TextureCopyLocation::SubresourceIndex { image: to, subresource: sub[0] };
        let src = TextureCopyLocation::SubresourceIndex { image: from, subresource: sub[0] };
        backend.cmd_copy_texture_region(cmd, &dst, [0, 0, 0], &src, None);
    } else {
        for slice in sub[2]..sub[2].saturating_add(sub[3]).min(slices) {
            for mip in sub[0]..sub[0].saturating_add(sub[1]).min(mips) {
                let index = mip + slice * mips;
                let dst = TextureCopyLocation::SubresourceIndex { image: to, subresource: index };
                let src = TextureCopyLocation::SubresourceIndex { image: from, subresource: index };
                backend.cmd_copy_texture_region(cmd, &dst, [0, 0, 0], &src, None);
            }
        }
    }
    backend.cmd_barrier(cmd, &[], &out_of_copy, &[]);
    true
}

/// Counts the copy of a stencil whose copies follow the title's barriers alone.
fn note_layered(twin: &crate::resource::Twin, into_twin: bool) {
    if twin.has_stencil {
        use crate::resource::stencil_home::{CopyFor, note_copy};
        note_copy(CopyFor::Layered, into_twin, "title barrier", twin.stencil.title());
    }
}

impl HostList {
    /// Whether barrier range `sub` names the depth plane, and the stencil plane, of a texture of `mips` and `slices`.
    pub(crate) fn sub_planes(sub: [u32; 6], mips: u32, slices: u32) -> (bool, bool) {
        if sub[1] == 0 {
            if sub[0] == u32::MAX {
                return (true, true);
            }
            let plane = sub[0] / (mips * slices).max(1);
            return (plane == 0, plane == 1);
        }
        let (first_plane, num_planes) = (sub[4], sub[5]);
        if num_planes == 0 {
            return (true, true);
        }
        (first_plane == 0, first_plane <= 1 && first_plane.saturating_add(num_planes) >= 2)
    }

    pub(super) fn twin_copy(
        &self,
        depth: &Arc<crate::resource::HostTexture>,
        twin: &Arc<crate::resource::Twin>,
        sub: [u32; 6],
        colour: bool,
    ) -> bool {
        let Some(backend) = crate::backend::backend() else { return false };
        self.touch();
        self.holds_twin(twin);
        let shape = depth.image_shape();
        let _asker = crate::frameorder::asking("depth twin");
        order_twin(self, "ours: depth twin", depth.image, sub, shape.mips, shape.layers);
        record_twin_copy(backend, self.list, depth, twin, sub, colour)
    }

    pub(crate) fn twin_in(
        &self,
        texture: &Arc<crate::resource::HostTexture>,
        twin: &Arc<crate::resource::Twin>,
        sub: [u32; 6],
    ) {
        if twin.plane.is_some() {
            crate::resource::PLANES[1].fetch_add(1, Ordering::Relaxed);
        }
        if twin.stencil.tracked() {
            return;
        }
        if self.twin_copy(texture, twin, sub, true) {
            note_layered(twin, true);
            #[cfg(feature = "diagnostics")]
            crate::barriers::stats::add(crate::barriers::stats::TWINS_IN, 1);
        }
    }

    pub(crate) fn twin_out(
        &self,
        texture: &Arc<crate::resource::HostTexture>,
        twin: &Arc<crate::resource::Twin>,
        sub: [u32; 6],
    ) {
        use vesuvite_gpu_abi::{LegacyBarrier, ResourceState, TextureCopyLocation};
        let shape = texture.image_shape();
        let (mips, slices) = (shape.mips, shape.layers);
        let plan = TwinOut::of(twin.has_stencil, twin.plane_asked(), sub, mips, slices);
        if plan.copy_back && !twin.stencil.tracked() && self.twin_copy(texture, twin, sub, false) {
            note_layered(twin, false);
            #[cfg(feature = "diagnostics")]
            crate::barriers::stats::add(crate::barriers::stats::TWINS_OUT, 1);
        }
        let (Some(plane), Some((first_mip, mip_count, first_slice, slice_count))) = (&twin.plane, plan.plane_redraw)
        else {
            return;
        };
        let Some(backend) = crate::backend::backend() else { return };
        self.touch();
        self.holds_twin(twin);
        let _asker = crate::frameorder::asking("depth twin");
        order_twin(self, "ours: depth twin back", texture.image, sub, mips, slices);
        let depth_desc = backend.image_desc(texture.image);
        let plane_desc = backend.image_desc(plane.image);
        let sixteen_bit_steps = plane_desc.format.0 == 53;
        let depth_format = DxgiFormat(match depth_desc.format.0 {
            44 => 45,
            19 => 20,
            typed => typed,
        });
        if can_direct_depth_plane_copy(backend.capabilities().has_maintenance8, depth_format.0, sixteen_bit_steps) {
            let (pre, post) =
                depth_plane_copy_barriers(texture.image, plane.image, first_mip, mip_count, first_slice, slice_count);
            backend.cmd_barrier(self.list, &[], &pre, &[]);
            let mips = mips.max(1);
            for slice in first_slice..first_slice.saturating_add(slice_count) {
                for mip in first_mip..first_mip.saturating_add(mip_count) {
                    let index = mip + slice * mips;
                    let dst = TextureCopyLocation::SubresourceIndex { image: texture.image, subresource: index };
                    let src = TextureCopyLocation::SubresourceIndex { image: plane.image, subresource: index };
                    backend.cmd_copy_texture_region(self.list, &dst, [0, 0, 0], &src, None);
                }
            }
            backend.cmd_barrier(self.list, &[], &post, &[]);
            crate::resource::PLANES[0].fetch_add(1, Ordering::Relaxed);
            return;
        }
        crate::query::outside(self, || {
            let [write, back] = crate::barriers::depth_written(texture);
            crate::barriers::record_textures(self.list, &[write]);
            backend.cmd_legacy_barriers(
                self.list,
                &[LegacyBarrier::ImageTransition {
                    image: plane.image,
                    subresource: u32::MAX,
                    before: ResourceState::UNORDERED_ACCESS.0,
                    after: ResourceState::PIXEL_SHADER_RESOURCE.0,
                }],
            );
            backend.cmd_draw_depth_plane_sub(
                self.list,
                plane.image,
                texture.image,
                depth_format,
                sixteen_bit_steps,
                first_mip,
                mip_count,
                first_slice,
                slice_count,
            );
            crate::resource::PLANES[0].fetch_add(1, Ordering::Relaxed);
            backend.cmd_legacy_barriers(
                self.list,
                &[LegacyBarrier::ImageTransition {
                    image: plane.image,
                    subresource: u32::MAX,
                    before: ResourceState::PIXEL_SHADER_RESOURCE.0,
                    after: ResourceState::UNORDERED_ACCESS.0,
                }],
            );
            crate::barriers::record_textures(self.list, &[back]);
        });
        self.pass_state.store(true, Ordering::Relaxed);
    }
}

#[cfg(test)]
mod twin_out_tests {
    use super::TwinOut;

    const MIPS: u32 = 3;
    const SLICES: u32 = 4;

    fn slice(i: u32) -> [u32; 6] {
        [0, MIPS, i, 1, 0, 0]
    }

    fn exits(has_stencil: bool, has_plane: bool, subs: &[[u32; 6]]) -> Vec<TwinOut> {
        subs.iter().map(|s| TwinOut::of(has_stencil, has_plane, *s, MIPS, SLICES)).collect()
    }

    fn image(n: u32) -> vesuvite_gpu_abi::ImageId {
        vesuvite_gpu_abi::ImageId::from_parts(n, 1)
    }

    fn assert_no_all_sync(barriers: &[vesuvite_gpu_abi::TextureBarrier]) {
        for b in barriers {
            assert_eq!(b.sync[0] & vesuvite_gpu_abi::BarrierSync::ALL.0, 0, "{b:?}");
            assert_eq!(b.sync[1] & vesuvite_gpu_abi::BarrierSync::ALL.0, 0, "{b:?}");
            assert!(!b.discard, "{b:?}");
        }
    }

    #[test]
    fn direct_depth_plane_copy_needs_maintenance8_and_a_32_bit_float_plane() {
        use super::can_direct_depth_plane_copy;
        assert!(can_direct_depth_plane_copy(true, 20, false));
        assert!(!can_direct_depth_plane_copy(false, 20, false), "no maintenance8");
        assert!(!can_direct_depth_plane_copy(true, 45, false), "D24S8 keeps the redraw");
        assert!(!can_direct_depth_plane_copy(true, 20, true), "16-bit steps keep the redraw");
        for format in [0, 19, 40, 44, 55] {
            assert!(!can_direct_depth_plane_copy(true, format, false), "{format}");
        }
    }

    #[test]
    fn a_stencil_twin_plans_by_its_plane_not_its_staging_buffer() {
        let depth_only = [0, MIPS, 0, 1, 0, 1];
        assert!(TwinOut::skips_stencil_twin(true, depth_only, MIPS, SLICES));
        assert!(!TwinOut::skips_stencil_twin(false, depth_only, MIPS, SLICES));
        assert!(!TwinOut::skips_stencil_twin(true, [0, MIPS, 0, 1, 1, 1], MIPS, SLICES));
        assert!(!TwinOut::of(true, true, depth_only, MIPS, SLICES).copy_back);
        assert!(TwinOut::of(true, true, crate::barriers::WHOLE, MIPS, SLICES).copy_back);
    }

    #[test]
    fn twin_copy_barriers_narrow_a_stencil_twin_to_the_stencil_plane() {
        use super::twin_copy_barriers;
        use vesuvite_gpu_abi::{BarrierAccess, BarrierLayout};
        let (depth, twin) = (image(0x7b01), image(0x7b02));
        let (pre, post) = twin_copy_barriers(depth, twin, crate::barriers::WHOLE, true, MIPS, SLICES, true);
        assert_no_all_sync(&pre);
        assert_no_all_sync(&post);
        assert_eq!((pre[0].image, pre[1].image, post[0].image, post[1].image), (depth, twin, depth, twin));
        assert_eq!(pre[0].sub, [0, MIPS, 0, SLICES, 1, 1]);
        assert_eq!(post[0].sub, pre[0].sub);
        assert_eq!(pre[1].sub, crate::barriers::WHOLE);
        assert_eq!(pre[0].access, [BarrierAccess::COMMON.0, BarrierAccess::COPY_SOURCE.0]);
        assert_eq!(pre[0].layout, [BarrierLayout::COMMON.0, BarrierLayout::COMMON.0]);
        assert_eq!(pre[1].layout, [BarrierLayout::UNORDERED_ACCESS.0, BarrierLayout::COPY_DEST.0]);
        assert_eq!(post[1].layout, [BarrierLayout::COPY_DEST.0, BarrierLayout::UNORDERED_ACCESS.0]);
        assert_eq!(post[1].access, [BarrierAccess::COPY_DEST.0, BarrierAccess::COMMON.0], "shaders sample it too");
        let (pre, _) = twin_copy_barriers(depth, twin, [1, 2, 3, 1, 0, 2], true, MIPS, SLICES, false);
        assert_eq!(pre[0].sub, [1, 2, 3, 1, 1, 1]);
        assert_eq!(pre[1].sub, [1, 2, 3, 1, 0, 1]);
        let index = MIPS * SLICES + 5;
        let (pre, _) = twin_copy_barriers(depth, twin, [index, 0, 0, 0, 0, 0], true, MIPS, SLICES, false);
        assert_eq!(pre[0].sub, [index, 0, 0, 0, 0, 0]);
        assert_eq!(pre[1].sub, [5, 0, 0, 0, 0, 0]);
    }

    #[test]
    fn twin_copy_barriers_keep_a_single_plane_subrange() {
        use super::twin_copy_barriers;
        use vesuvite_gpu_abi::{BarrierAccess, BarrierLayout};
        let (depth, twin) = (image(0x7b03), image(0x7b04));
        let sub = [1, 1, 2, 2, 0, 1];
        let (pre, post) = twin_copy_barriers(depth, twin, sub, false, MIPS, SLICES, false);
        assert_no_all_sync(&pre);
        assert_no_all_sync(&post);
        assert_eq!((pre[0].sub, post[0].sub), (sub, sub));
        assert_eq!(pre[1].sub, sub);
        assert_eq!(pre[0].access, [BarrierAccess::COMMON.0, BarrierAccess::COPY_DEST.0]);
        assert_eq!(post[0].access, [BarrierAccess::COPY_DEST.0, BarrierAccess::COMMON.0]);
        assert_eq!(pre[1].layout, [BarrierLayout::UNORDERED_ACCESS.0, BarrierLayout::COPY_SOURCE.0]);
        assert_eq!(post[1].layout, [BarrierLayout::COPY_SOURCE.0, BarrierLayout::UNORDERED_ACCESS.0]);
        let (pre, _) = twin_copy_barriers(depth, twin, [4, 0, 0, 0, 0, 0], false, MIPS, SLICES, true);
        assert_eq!((pre[0].sub, pre[1].sub), ([4, 0, 0, 0, 0, 0], [4, 0, 0, 0, 0, 0]));
        let (pre, _) = twin_copy_barriers(depth, twin, crate::barriers::WHOLE, false, MIPS, SLICES, true);
        assert_eq!((pre[0].sub, pre[1].sub), (crate::barriers::WHOLE, crate::barriers::WHOLE));
    }

    #[test]
    fn depth_plane_copy_barriers_touch_only_depth_plane_zero() {
        use super::depth_plane_copy_barriers;
        use vesuvite_gpu_abi::{BarrierAccess, BarrierLayout};
        let (depth, plane) = (image(0x7b05), image(0x7b06));
        let (pre, post) = depth_plane_copy_barriers(depth, plane, 1, 2, 0, 3);
        assert_no_all_sync(&pre);
        assert_no_all_sync(&post);
        assert_eq!((pre[0].image, pre[1].image, post[0].image, post[1].image), (depth, plane, depth, plane));
        for b in pre.iter().chain(&post) {
            assert_eq!(b.sub, [1, 2, 0, 3, 0, 1]);
        }
        assert_eq!(pre[0].access, [BarrierAccess::COMMON.0, BarrierAccess::COPY_DEST.0]);
        assert_eq!(pre[0].layout, [BarrierLayout::COMMON.0, BarrierLayout::COMMON.0]);
        assert_eq!(post[0].layout, [BarrierLayout::COMMON.0, BarrierLayout::COMMON.0]);
        assert_eq!(pre[1].layout, [BarrierLayout::UNORDERED_ACCESS.0, BarrierLayout::COPY_SOURCE.0]);
        assert_eq!(post[1].layout, [BarrierLayout::COPY_SOURCE.0, BarrierLayout::UNORDERED_ACCESS.0]);
        assert_eq!(post[1].access, [BarrierAccess::COPY_SOURCE.0, BarrierAccess::COMMON.0]);
    }

    #[test]
    fn two_slices_of_one_twinned_texture_copy_back_twice() {
        let planned = exits(false, false, &[slice(0), slice(1)]);
        assert_eq!(planned.iter().filter(|p| p.copy_back).count(), 2);
        assert!(planned.iter().all(|p| p.plane_redraw.is_none()));
    }

    #[test]
    fn repeated_exit_of_one_sub_copies_back_every_time() {
        let planned = exits(false, false, &[slice(2), slice(2)]);
        assert!(planned.iter().all(|p| p.copy_back));
    }

    #[test]
    fn each_slice_redraws_its_own_plane_range() {
        let planned = exits(true, true, &[[0, MIPS, 0, 1, 0, 2], [0, MIPS, 3, 1, 0, 2]]);
        let redraws: Vec<_> = planned.iter().map(|p| p.plane_redraw).collect();
        assert_eq!(redraws, vec![Some((0, MIPS, 0, 1)), Some((0, MIPS, 3, 1))]);
        assert!(planned.iter().all(|p| p.copy_back));
    }

    #[test]
    fn through_stencil_depth_only_exit_does_not_consume_a_later_copy_back() {
        let depth_only = [0, MIPS, 0, 1, 0, 1];
        let both = [0, MIPS, 0, 1, 0, 2];
        let planned = exits(true, true, &[depth_only, both]);
        assert!(!planned[0].copy_back);
        assert_eq!(planned[0].plane_redraw, Some((0, MIPS, 0, 1)));
        assert!(planned[1].copy_back);
    }

    #[test]
    fn whole_texture_redraws_every_mip_and_slice() {
        let plan = TwinOut::of(true, true, crate::barriers::WHOLE, MIPS, SLICES);
        assert!(plan.copy_back);
        assert_eq!(plan.plane_redraw, Some((0, MIPS, 0, SLICES)));
    }

    #[test]
    fn an_unasked_plane_is_never_redrawn() {
        for sub in [crate::barriers::WHOLE, [0, MIPS, 0, 1, 0, 2], [0, MIPS, 0, 1, 0, 1], [5, 0, 0, 0, 0, 0]] {
            assert!(TwinOut::of(true, false, sub, MIPS, SLICES).plane_redraw.is_none(), "{sub:?}");
        }
    }

    #[test]
    fn through_copy_moves_only_the_subs_stencil_rows() {
        let planes = MIPS * SLICES;
        assert_eq!(TwinOut::stencil_rows(crate::barriers::WHOLE, MIPS, SLICES), (0..planes).collect::<Vec<_>>());
        assert_eq!(TwinOut::stencil_rows([planes + 4, 0, 0, 0, 0, 0], MIPS, SLICES), vec![4]);
        assert!(TwinOut::stencil_rows([4, 0, 0, 0, 0, 0], MIPS, SLICES).is_empty(), "a depth-plane index");
        assert!(TwinOut::stencil_rows([2 * planes, 0, 0, 0, 0, 0], MIPS, SLICES).is_empty(), "past the stencil plane");
        assert_eq!(TwinOut::stencil_rows([1, 2, 2, 1, 1, 1], MIPS, SLICES), vec![1 + 2 * MIPS, 2 + 2 * MIPS]);
        assert_eq!(TwinOut::stencil_rows([2, 5, 3, 9, 0, 2], MIPS, SLICES), vec![2 + 3 * MIPS]);
    }

    #[test]
    fn stencil_only_exit_skips_the_plane_redraw() {
        let plan = TwinOut::of(true, true, [0, MIPS, 0, 1, 1, 1], MIPS, SLICES);
        assert!(plan.copy_back);
        assert!(plan.plane_redraw.is_none());
    }
}
