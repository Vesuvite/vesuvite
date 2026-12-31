use super::*;

impl InternalShaders {
    pub fn dispatch_indirect_clamp(
        &self,
        cmd: vk::CommandBuffer,
        params: &IndirectClampParams,
        src_args_va: u64,
        count_va: u64,
        dst_args_va: u64,
        budget_va: u64,
    ) {
        if params.records == 0 && (params.has_count & 8) == 0 {
            return;
        }
        let push = IndirectClampPush {
            src_args_va,
            count_va,
            dst_args_va,
            budget_va,
            kind: params.kind,
            stride: params.stride,
            records: params.records,
            args_offset: params.args_offset,
            has_count: params.has_count,
            count_offset: params.count_offset,
        };
        let groups = params.records.max(1).div_ceil(64);
        let raw = &self.device.raw;
        unsafe {
            self.device.cmd_bind_program(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                self.indirect_clamp.program,
            );
            crate::cmd::push_seen::foreign(cmd, concat!(file!(), ":", line!()));
            raw.cmd_push_constants(
                cmd,
                self.indirect_clamp.layout,
                vk::ShaderStageFlags::COMPUTE,
                0,
                as_bytes(&push),
            );
            raw.cmd_dispatch(cmd, groups, 1, 1);
            crate::card_counts::recorded(crate::card_counts::Work::OurDispatches);
        }
    }

    pub fn dispatch_card_compare(&self, cmd: vk::CommandBuffer, desc: &CardComparePassDesc) {
        if desc.pieces == 0 {
            return;
        }
        let push = CardComparePush {
            now_va: desc.now_va,
            hashes_va: desc.hashes_va,
            differs_va: desc.differs_va,
            first: desc.first,
            skew: desc.skew,
            size: desc.size,
            pieces: desc.pieces,
            out_at: desc.out_at,
            compare: desc.compare,
        };
        let raw = &self.device.raw;
        unsafe {
            self.device.cmd_bind_program(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                self.card_compare.program,
            );
            crate::cmd::push_seen::foreign(cmd, concat!(file!(), ":", line!()));
            raw.cmd_push_constants(
                cmd,
                self.card_compare.layout,
                vk::ShaderStageFlags::COMPUTE,
                0,
                as_bytes(&push),
            );
            raw.cmd_dispatch(cmd, desc.pieces, 1, 1);
            crate::card_counts::recorded(crate::card_counts::Work::OurDispatches);
        }
    }

    pub fn dispatch_card_fetch(&self, cmd: vk::CommandBuffer, desc: &CardFetchPassDesc) {
        if desc.pieces == 0 || desc.groups == 0 {
            return;
        }
        let push = CardFetchPush {
            now_va: desc.now_va,
            differs_va: desc.differs_va,
            table_va: desc.table_va,
            fetched_va: desc.fetched_va,
            first: desc.first,
            skew: desc.skew,
            size: desc.size,
            pieces: desc.pieces,
            out_at: desc.out_at,
            landed: desc.landed,
            slots: desc.slots,
            groups: desc.groups,
        };
        let raw = &self.device.raw;
        unsafe {
            self.device.cmd_bind_program(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                self.card_fetch.program,
            );
            crate::cmd::push_seen::foreign(cmd, concat!(file!(), ":", line!()));
            raw.cmd_push_constants(
                cmd,
                self.card_fetch.layout,
                vk::ShaderStageFlags::COMPUTE,
                0,
                as_bytes(&push),
            );
            raw.cmd_dispatch(cmd, desc.groups, 1, 1);
            crate::card_counts::recorded(crate::card_counts::Work::OurDispatches);
        }
    }

    pub(crate) fn dispatch_retile(
        &self,
        cmd: vk::CommandBuffer,
        desc: &RetilePassDesc,
    ) -> BackendResult<()> {
        if desc.width == 0 || desc.height == 0 || desc.depth == 0 {
            return Ok(());
        }
        let linear = desc.linear != 0;
        if desc.src_va == 0 || desc.dst_va == 0 || (!linear && desc.lut_va == 0) {
            return Err(BackendError::InvalidArgument(
                "retile: zero src/dst/lut GPU VA".into(),
            ));
        }
        if desc.src_va % 4 != 0 || desc.dst_va % 4 != 0 || (!linear && desc.lut_va % 4 != 0) {
            return Err(BackendError::InvalidArgument(
                "retile: GPU VA not 4-byte aligned".into(),
            ));
        }
        if !matches!(desc.element_bytes, 1 | 2 | 4 | 8 | 16) {
            return Err(BackendError::InvalidArgument(format!(
                "retile: unsupported element_bytes {}",
                desc.element_bytes
            )));
        }
        let elem_align = desc.element_bytes.min(4);
        if desc.base % elem_align != 0 || (desc.depth > 1 && desc.slab_bytes % elem_align != 0) {
            return Err(BackendError::InvalidArgument(
                "retile: base or slab_bytes not aligned to element size".into(),
            ));
        }
        if desc.align_log2 >= 64 || desc.block_log2.iter().any(|&b| b >= 32) {
            return Err(BackendError::InvalidArgument(
                "retile: shift amount out of range".into(),
            ));
        }
        if desc.row_pitch % 4 != 0 || (desc.depth > 1 && desc.depth_pitch % 4 != 0) {
            return Err(BackendError::InvalidArgument(
                "retile: row/depth pitch not 4-byte aligned".into(),
            ));
        }
        if u64::from(desc.row_pitch) < u64::from(desc.width) * u64::from(desc.element_bytes) {
            return Err(BackendError::InvalidArgument(
                "retile: row_pitch smaller than width * element_bytes".into(),
            ));
        }
        if desc.depth > 1
            && u64::from(desc.depth_pitch) < u64::from(desc.row_pitch) * u64::from(desc.height)
        {
            return Err(BackendError::InvalidArgument(
                "retile: depth_pitch smaller than row_pitch * height".into(),
            ));
        }
        let items = if desc.element_bytes >= 4 {
            desc.width
        } else {
            desc.width.saturating_mul(desc.element_bytes).div_ceil(4)
        };
        let gx = items.div_ceil(64);
        let gy = desc.height;
        let gz = desc.depth;
        if gx > RT_MAX_GROUPS || gy > RT_MAX_GROUPS || gz > RT_MAX_GROUPS {
            return Err(BackendError::InvalidArgument(format!(
                "retile: dispatch {gx}x{gy}x{gz} exceeds group limit"
            )));
        }
        let push = RetilePush {
            src_va: desc.src_va,
            dst_va: desc.dst_va,
            lut_va: desc.lut_va,
            element_bytes: desc.element_bytes,
            width: desc.width,
            height: desc.height,
            depth: desc.depth,
            row_pitch: desc.row_pitch,
            depth_pitch: desc.depth_pitch,
            base: desc.base,
            slab_bytes: desc.slab_bytes,
            pitch_blocks: desc.pitch_blocks,
            align_log2: desc.align_log2,
            bl0: desc.block_log2[0],
            bl1: desc.block_log2[1],
            bl2: desc.block_log2[2],
            tail0: desc.tail[0],
            tail1: desc.tail[1],
            tail2: desc.tail[2],
            thick: desc.thick,
            linear: desc.linear,
        };
        let raw = &self.device.raw;
        unsafe {
            self.device.cmd_bind_program(cmd, vk::PipelineBindPoint::COMPUTE, self.retile.program);
            crate::cmd::push_seen::foreign(cmd, concat!(file!(), ":", line!()));
            raw.cmd_push_constants(
                cmd,
                self.retile.layout,
                vk::ShaderStageFlags::COMPUTE,
                0,
                as_bytes(&push),
            );
            raw.cmd_dispatch(cmd, gx, gy, gz);
            crate::card_counts::recorded(crate::card_counts::Work::OurDispatches);
        }
        Ok(())
    }

    pub(crate) fn dispatch_detile(
        &self,
        cmd: vk::CommandBuffer,
        desc: &DetilePassDesc,
    ) -> BackendResult<()> {
        let Some((push, [gx, gy, gz])) = plan_detile_dispatch(desc)? else {
            return Ok(());
        };
        let raw = &self.device.raw;
        unsafe {
            self.device.cmd_bind_program(cmd, vk::PipelineBindPoint::COMPUTE, self.detile.program);
            crate::cmd::push_seen::foreign(cmd, concat!(file!(), ":", line!()));
            raw.cmd_push_constants(
                cmd,
                self.detile.layout,
                vk::ShaderStageFlags::COMPUTE,
                0,
                as_bytes(&push),
            );
            raw.cmd_dispatch(cmd, gx, gy, gz);
            crate::card_counts::recorded(crate::card_counts::Work::OurDispatches);
        }
        Ok(())
    }

    pub fn dispatch_rt_decode_indices(
        &self,
        cmd: vk::CommandBuffer,
        triangles: u32,
        swap: bool,
        bias: u32,
        src_va: u64,
        dst_va: u64,
    ) {
        if triangles == 0 {
            return;
        }
        let push = RtDecodeIndicesPush {
            src_va,
            dst_va,
            triangles,
            swap: u32::from(swap),
            bias,
            unused: 0,
        };
        let pairs = triangles.div_ceil(2);
        let groups = pairs.div_ceil(64);
        let raw = &self.device.raw;
        unsafe {
            self.device.cmd_bind_program(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                self.rt_decode_indices.program,
            );
            crate::cmd::push_seen::foreign(cmd, concat!(file!(), ":", line!()));
            raw.cmd_push_constants(
                cmd,
                self.rt_decode_indices.layout,
                vk::ShaderStageFlags::COMPUTE,
                0,
                as_bytes(&push),
            );
            raw.cmd_dispatch(cmd, groups, 1, 1);
            crate::card_counts::recorded(crate::card_counts::Work::OurDispatches);
        }
    }

    pub fn dispatch_rt_decode_positions(
        &self,
        cmd: vk::CommandBuffer,
        vertices: u32,
        stride: u32,
        header_va: u64,
        src_va: u64,
        dst_va: u64,
    ) {
        if vertices == 0 {
            return;
        }
        let push = RtDecodePositionsPush {
            header_va,
            src_va,
            dst_va,
            vertices,
            stride,
        };
        let groups = vertices.div_ceil(64);
        let raw = &self.device.raw;
        unsafe {
            self.device.cmd_bind_program(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                self.rt_decode_positions.program,
            );
            crate::cmd::push_seen::foreign(cmd, concat!(file!(), ":", line!()));
            raw.cmd_push_constants(
                cmd,
                self.rt_decode_positions.layout,
                vk::ShaderStageFlags::COMPUTE,
                0,
                as_bytes(&push),
            );
            raw.cmd_dispatch(cmd, groups, 1, 1);
            crate::card_counts::recorded(crate::card_counts::Work::OurDispatches);
        }
    }

    pub fn dispatch_rt_build_instances(
        &self,
        cmd: vk::CommandBuffer,
        params: &RtInstancesPassDesc,
    ) {
        if params.count == 0 {
            return;
        }
        let push = RtBuildInstancesPush {
            src_va: params.src_va,
            table_va: params.table_va,
            copies_va: params.copies_va,
            out_va: params.out_va,
            misses_va: params.misses_va,
            array_va: params.array_va,
            count: params.count,
            entries: params.entries,
            bias: params.bias,
            unused: 0,
        };
        let groups = params.count.div_ceil(64);
        let raw = &self.device.raw;
        unsafe {
            self.device.cmd_bind_program(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                self.rt_build_instances.program,
            );
            crate::cmd::push_seen::foreign(cmd, concat!(file!(), ":", line!()));
            raw.cmd_push_constants(
                cmd,
                self.rt_build_instances.layout,
                vk::ShaderStageFlags::COMPUTE,
                0,
                as_bytes(&push),
            );
            raw.cmd_dispatch(cmd, groups, 1, 1);
            crate::card_counts::recorded(crate::card_counts::Work::OurDispatches);
        }
    }

    pub fn dispatch_rt_copy_triangles(&self, cmd: vk::CommandBuffer, params: &RtTrianglesPassDesc) {
        if params.triangles == 0 && params.geometries == 0 {
            return;
        }
        let groups = if params.threads > 0 {
            params.threads.div_ceil(64).clamp(1, RT_MAX_GROUPS)
        } else {
            params.triangles.max(1).div_ceil(64).clamp(1, RT_MAX_GROUPS)
        };
        let push = RtCopyTrianglesPush {
            vb_va: params.vb_va,
            ib_va: params.ib_va,
            tf_va: params.tf_va,
            out_va: params.out_va,
            triangles: params.triangles,
            first: params.first,
            geometry: params.geometry,
            geometries: params.geometries,
            format: params.format,
            stride: params.stride,
            vertices: params.vertices,
            vbias: params.vbias,
            index_size: params.index_size,
            ibias: params.ibias,
            transform: params.transform,
            tbias: params.tbias,
            threads: groups * 64,
            unused: 0,
        };
        let raw = &self.device.raw;
        unsafe {
            self.device.cmd_bind_program(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                self.rt_copy_triangles.program,
            );
            crate::cmd::push_seen::foreign(cmd, concat!(file!(), ":", line!()));
            raw.cmd_push_constants(
                cmd,
                self.rt_copy_triangles.layout,
                vk::ShaderStageFlags::COMPUTE,
                0,
                as_bytes(&push),
            );
            raw.cmd_dispatch(cmd, groups, 1, 1);
            crate::card_counts::recorded(crate::card_counts::Work::OurDispatches);
        }
    }

    /// Adds `count` u64 counts at `add_va` onto those at `dst_va` (an occlusion query's tail onto its resolve).
    pub(crate) fn dispatch_query_sum(&self, cmd: vk::CommandBuffer, dst_va: u64, add_va: u64, count: u32) {
        if count == 0 {
            return;
        }
        let push = QuerySumPush { dst_va, add_va, count, unused: 0 };
        let raw = &self.device.raw;
        unsafe {
            self.device.cmd_bind_program(cmd, vk::PipelineBindPoint::COMPUTE, self.query_sum.program);
            crate::cmd::push_seen::foreign(cmd, concat!(file!(), ":", line!()));
            raw.cmd_push_constants(
                cmd,
                self.query_sum.layout,
                vk::ShaderStageFlags::COMPUTE,
                0,
                as_bytes(&push),
            );
            raw.cmd_dispatch(cmd, count.div_ceil(64), 1, 1);
            crate::card_counts::recorded(crate::card_counts::Work::OurDispatches);
        }
    }

    pub fn dispatch_rt_copy_pool(
        &self,
        cmd: vk::CommandBuffer,
        dst_offset: u32,
        src_offset: u32,
        dwords: u32,
        pool_va: u64,
    ) {
        if dwords == 0 {
            return;
        }
        let groups = dwords.div_ceil(64).clamp(1, RT_MAX_GROUPS);
        let push = RtCopyPoolPush {
            pool_va,
            dst_offset,
            src_offset,
            dwords,
            threads: groups * 64,
        };
        let raw = &self.device.raw;
        unsafe {
            self.device.cmd_bind_program(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                self.rt_copy_pool.program,
            );
            crate::cmd::push_seen::foreign(cmd, concat!(file!(), ":", line!()));
            raw.cmd_push_constants(
                cmd,
                self.rt_copy_pool.layout,
                vk::ShaderStageFlags::COMPUTE,
                0,
                as_bytes(&push),
            );
            raw.cmd_dispatch(cmd, groups, 1, 1);
            crate::card_counts::recorded(crate::card_counts::Work::OurDispatches);
        }
    }
}

pub(super) const DETILE_FLAG_THICK: u32 = 1;
pub(super) const DETILE_FLAG_LINEAR: u32 = 2;
pub(super) const DETILE_FLAG_DST_VEC16: u32 = 4;
pub(super) const DETILE_FLAG_SRC_ALIGNED: u32 = 8;

/// Validates `desc` and builds the push constants and compute dispatch grid for `detile.comp`.
pub(super) fn plan_detile_dispatch(
    desc: &DetilePassDesc,
) -> BackendResult<Option<(DetilePush, [u32; 3])>> {
    if desc.width == 0 || desc.height == 0 || desc.depth == 0 {
        return Ok(None);
    }
    let linear = desc.linear != 0;
    if desc.src_va == 0 || desc.dst_va == 0 || (!linear && desc.lut_va == 0) {
        return Err(BackendError::InvalidArgument(
            "detile: zero src/dst/lut GPU VA".into(),
        ));
    }
    if desc.src_va % 4 != 0 || desc.dst_va % 4 != 0 || (!linear && desc.lut_va % 4 != 0) {
        return Err(BackendError::InvalidArgument(
            "detile: GPU VA not 4-byte aligned".into(),
        ));
    }
    if !matches!(desc.element_bytes, 1 | 2 | 4 | 8 | 16) {
        return Err(BackendError::InvalidArgument(format!(
            "detile: unsupported element_bytes {}",
            desc.element_bytes
        )));
    }
    let elem_align = desc.element_bytes.min(4);
    if desc.base % elem_align != 0 || (desc.depth > 1 && desc.slab_bytes % elem_align != 0) {
        return Err(BackendError::InvalidArgument(
            "detile: base or slab_bytes not aligned to element size".into(),
        ));
    }
    if desc.align_log2 >= 64 || desc.block_log2.iter().any(|&b| b >= 32) {
        return Err(BackendError::InvalidArgument(
            "detile: shift amount out of range".into(),
        ));
    }
    if desc.row_pitch % 4 != 0 || (desc.depth > 1 && desc.depth_pitch % 4 != 0) {
        return Err(BackendError::InvalidArgument(
            "detile: row/depth pitch not 4-byte aligned".into(),
        ));
    }
    let row_bytes = u64::from(desc.width) * u64::from(desc.element_bytes);
    if u64::from(desc.row_pitch) < row_bytes {
        return Err(BackendError::InvalidArgument(
            "detile: row_pitch smaller than width * element_bytes".into(),
        ));
    }
    if desc.depth > 1
        && u64::from(desc.depth_pitch) < u64::from(desc.row_pitch) * u64::from(desc.height)
    {
        return Err(BackendError::InvalidArgument(
            "detile: depth_pitch smaller than row_pitch * height".into(),
        ));
    }
    let elem_log2 = desc.element_bytes.trailing_zeros();
    let dst_vec16 = desc.dst_va % 16 == 0
        && desc.row_pitch % 16 == 0
        && (desc.depth <= 1 || desc.depth_pitch % 16 == 0);
    let src_aligned = desc.element_bytes >= 8
        && desc.src_va % u64::from(desc.element_bytes) == 0
        && desc.base % desc.element_bytes == 0
        && (desc.depth <= 1 || desc.slab_bytes % desc.element_bytes == 0)
        && if linear {
            ((u64::from(desc.pitch_blocks) << desc.align_log2) % u64::from(desc.element_bytes)) == 0
        } else {
            desc.align_log2 >= elem_log2
        };
    let units_x = if dst_vec16 {
        u32::try_from(row_bytes.div_ceil(16)).ok()
    } else if desc.element_bytes >= 4 {
        Some(desc.width)
    } else {
        u32::try_from(row_bytes.div_ceil(4)).ok()
    }
    .ok_or_else(|| BackendError::InvalidArgument("detile: units_x overflow".into()))?;
    let total_rows = u64::from(desc.height)
        .checked_mul(u64::from(desc.depth))
        .filter(|&r| r <= u64::from(u32::MAX))
        .ok_or_else(|| BackendError::InvalidArgument("detile: row count exceeds limit".into()))?;
    let total_units = u64::from(units_x)
        .checked_mul(total_rows)
        .filter(|&u| u <= u64::from(u32::MAX))
        .ok_or_else(|| BackendError::InvalidArgument("detile: unit count exceeds limit".into()))?;
    let total_groups = total_units.div_ceil(64);
    let (gx, gy) = if total_groups <= u64::from(RT_MAX_GROUPS) {
        (total_groups as u32, 1u32)
    } else {
        (
            RT_MAX_GROUPS,
            total_groups.div_ceil(u64::from(RT_MAX_GROUPS)) as u32,
        )
    };
    if gy > RT_MAX_GROUPS || u64::from(gx) * u64::from(gy) * 64 > u64::from(u32::MAX) {
        return Err(BackendError::InvalidArgument(format!(
            "detile: dispatch {gx}x{gy}x1 exceeds group limit"
        )));
    }
    let flags = u32::from(desc.thick != 0) * DETILE_FLAG_THICK
        | u32::from(linear) * DETILE_FLAG_LINEAR
        | u32::from(dst_vec16) * DETILE_FLAG_DST_VEC16
        | u32::from(src_aligned) * DETILE_FLAG_SRC_ALIGNED;
    let shape = elem_log2
        | (desc.align_log2 << 4)
        | (desc.block_log2[0] << 10)
        | (desc.block_log2[1] << 16)
        | (desc.block_log2[2] << 22)
        | (flags << 28);
    let push = DetilePush {
        src_va: desc.src_va,
        dst_va: desc.dst_va,
        lut_va: desc.lut_va,
        width: desc.width,
        height: desc.height,
        depth: desc.depth,
        row_pitch: desc.row_pitch,
        depth_pitch: desc.depth_pitch,
        base: desc.base,
        slab_bytes: desc.slab_bytes,
        pitch_blocks: desc.pitch_blocks,
        units_x,
        groups_x: gx,
        shape,
        tail0: desc.tail[0],
        tail1: desc.tail[1],
        tail2: desc.tail[2],
    };
    Ok(Some((push, [gx, gy, 1])))
}

#[cfg(test)]
mod detile_dispatch_tests {
    use super::*;

    fn sample_desc() -> DetilePassDesc {
        DetilePassDesc {
            src_va: 0x1000,
            dst_va: 0x2000,
            lut_va: 0x3000,
            element_bytes: 16,
            width: 64,
            height: 64,
            depth: 1,
            row_pitch: 1024,
            depth_pitch: 65536,
            base: 0,
            slab_bytes: 0,
            pitch_blocks: 1,
            align_log2: 16,
            block_log2: [6, 6, 0],
            tail: [0, 0, 0],
            thick: 0,
            linear: 0,
        }
    }

    #[test]
    fn detile_push_layout_matches_glsl() {
        assert_eq!(std::mem::size_of::<DetilePush>(), 80);
        assert_eq!(std::mem::offset_of!(DetilePush, src_va), 0);
        assert_eq!(std::mem::offset_of!(DetilePush, dst_va), 8);
        assert_eq!(std::mem::offset_of!(DetilePush, lut_va), 16);
        assert_eq!(std::mem::offset_of!(DetilePush, width), 24);
        assert_eq!(std::mem::offset_of!(DetilePush, units_x), 56);
        assert_eq!(std::mem::offset_of!(DetilePush, groups_x), 60);
        assert_eq!(std::mem::offset_of!(DetilePush, shape), 64);
        assert_eq!(std::mem::offset_of!(DetilePush, tail2), 76);
    }

    #[test]
    fn zero_extent_is_noop() {
        let base = sample_desc();
        for mut d in [
            DetilePassDesc { width: 0, src_va: 0, dst_va: 0, ..base },
            DetilePassDesc { height: 0, element_bytes: 3, ..base },
            DetilePassDesc { depth: 0, row_pitch: 1, ..base },
        ] {
            assert_eq!(plan_detile_dispatch(&d), Ok(None));
            d.linear = 1;
            assert_eq!(plan_detile_dispatch(&d), Ok(None));
        }
    }

    #[test]
    fn aligned_16b_sets_vec16_and_src_aligned_and_packs_grid() {
        let d = sample_desc();
        let (push, grid) = plan_detile_dispatch(&d).unwrap().unwrap();
        assert_eq!(push.units_x, 64);
        assert_eq!(grid, [64, 1, 1]);
        assert_eq!(push.groups_x, 64);
        assert_eq!(push.shape & 15, 4);
        assert_eq!((push.shape >> 4) & 63, 16);
        assert_eq!((push.shape >> 10) & 63, 6);
        assert_eq!((push.shape >> 16) & 63, 6);
        assert_eq!((push.shape >> 22) & 63, 0);
        let flags = push.shape >> 28;
        assert_eq!(flags, DETILE_FLAG_DST_VEC16 | DETILE_FLAG_SRC_ALIGNED);
    }

    #[test]
    fn unaligned_pitch_uses_scalar4_and_clears_vec16_flag() {
        let d = DetilePassDesc {
            element_bytes: 4,
            width: 3,
            height: 5,
            row_pitch: 12,
            depth_pitch: 60,
            ..sample_desc()
        };
        let (push, grid) = plan_detile_dispatch(&d).unwrap().unwrap();
        assert_eq!(push.units_x, 3);
        assert_eq!(grid, [1, 1, 1]);
        assert_eq!((push.shape >> 28) & DETILE_FLAG_DST_VEC16, 0);
        assert_eq!((push.shape >> 28) & DETILE_FLAG_SRC_ALIGNED, 0);
    }

    #[test]
    fn large_dispatch_wraps_into_2d_grid_within_limits() {
        let d = DetilePassDesc {
            width: 4096,
            height: 2048,
            depth: 1,
            row_pitch: 65536,
            depth_pitch: 65536 * 2048,
            ..sample_desc()
        };
        let (push, grid) = plan_detile_dispatch(&d).unwrap().unwrap();
        assert_eq!(push.units_x, 4096);
        let total_groups = (4096u64 * 2048).div_ceil(64);
        assert_eq!(grid[0], RT_MAX_GROUPS);
        assert_eq!(grid[1], total_groups.div_ceil(u64::from(RT_MAX_GROUPS)) as u32);
        assert_eq!(grid[2], 1);
        assert_eq!(push.groups_x, RT_MAX_GROUPS);
    }

    #[test]
    fn invalid_descriptors_return_invalid_argument() {
        let tiled = sample_desc();
        let linear = DetilePassDesc { lut_va: 0, linear: 1, ..tiled };
        let cases = [
            DetilePassDesc { src_va: 0, ..tiled },
            DetilePassDesc { dst_va: 0, ..tiled },
            DetilePassDesc { lut_va: 0, ..tiled },
            DetilePassDesc { src_va: 0x1002, ..tiled },
            DetilePassDesc { dst_va: 0x2001, ..tiled },
            DetilePassDesc { lut_va: 0x3002, ..tiled },
            DetilePassDesc { element_bytes: 0, ..tiled },
            DetilePassDesc { element_bytes: 3, ..tiled },
            DetilePassDesc { element_bytes: 32, ..tiled },
            DetilePassDesc { base: 2, ..tiled },
            DetilePassDesc { depth: 2, slab_bytes: 2, ..tiled },
            DetilePassDesc { align_log2: 64, ..tiled },
            DetilePassDesc { block_log2: [32, 0, 0], ..tiled },
            DetilePassDesc { row_pitch: 1026, ..tiled },
            DetilePassDesc { row_pitch: 512, ..tiled },
            DetilePassDesc { depth: 2, depth_pitch: 1024, ..tiled },
            DetilePassDesc { height: u32::MAX, ..linear },
        ];
        for bad in cases {
            assert!(
                matches!(plan_detile_dispatch(&bad), Err(BackendError::InvalidArgument(_))),
                "expected InvalidArgument for {bad:?}"
            );
        }
    }
}
