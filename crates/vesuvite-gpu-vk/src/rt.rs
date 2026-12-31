use std::collections::{HashMap, HashSet, VecDeque};
use std::ops::Range;
use std::sync::{Arc, Mutex};

use ash::vk::{self, Handle as _};
use vesuvite_core::{FaultCounter, FaultKind};
use vesuvite_gpu_abi::{
    AccelBuildOutcome, AccelStructBuild, AccelStructBuildFlags, AccelStructCopyMode,
    AccelStructHandle, AccelStructInputs, AccelStructLevel, AccelStructPrebuildInfo, Accepted,
    BackendError, BackendResult, BlasGeomSig, BufferId, DxgiFormat, FenceHandle, MemoryKind,
    RtPostbuildInfoKind, RtTriangleGeometry, rt_update_compatible,
};

use super::descriptors::DescriptorManager;
use super::device::VkDevice;
use super::handles::HandleTable;
use super::resource::{ResourceStore, VkBufferEntry, dxgi_to_vk_format};

const POSTBUILD_RING_SLOTS: u32 = 32768;
const INLINE_RT_GEOMS: usize = 8;
const BUILD_SIZES_CACHE_MAX: usize = 4096;
const AS_BUILD: vk::PipelineStageFlags2 = vk::PipelineStageFlags2::ACCELERATION_STRUCTURE_BUILD_KHR;
const AS_READ: vk::AccessFlags2 = vk::AccessFlags2::ACCELERATION_STRUCTURE_READ_KHR;
const AS_WRITE: vk::AccessFlags2 = vk::AccessFlags2::ACCELERATION_STRUCTURE_WRITE_KHR;
const COPY_WRITE: (vk::PipelineStageFlags2, vk::AccessFlags2) = (
    vk::PipelineStageFlags2::COPY,
    vk::AccessFlags2::TRANSFER_WRITE,
);

enum BuiltInputs {
    Inline {
        ty: vk::AccelerationStructureTypeKHR,
        len: usize,
        geoms: [vk::AccelerationStructureGeometryKHR<'static>; INLINE_RT_GEOMS],
        ranges: [vk::AccelerationStructureBuildRangeInfoKHR; INLINE_RT_GEOMS],
        counts: [u32; INLINE_RT_GEOMS],
        sigs: [BlasGeomSig; INLINE_RT_GEOMS],
    },
    Heap {
        ty: vk::AccelerationStructureTypeKHR,
        geoms: Vec<vk::AccelerationStructureGeometryKHR<'static>>,
        ranges: Vec<vk::AccelerationStructureBuildRangeInfoKHR>,
        counts: Vec<u32>,
        sigs: Vec<BlasGeomSig>,
    },
}

impl BuiltInputs {
    fn ty(&self) -> vk::AccelerationStructureTypeKHR {
        match self {
            Self::Inline { ty, .. } | Self::Heap { ty, .. } => *ty,
        }
    }

    fn geoms(&self) -> &[vk::AccelerationStructureGeometryKHR<'static>] {
        match self {
            Self::Inline { geoms, len, .. } => &geoms[..*len],
            Self::Heap { geoms, .. } => geoms.as_slice(),
        }
    }

    fn ranges(&self) -> &[vk::AccelerationStructureBuildRangeInfoKHR] {
        match self {
            Self::Inline { ranges, len, .. } => &ranges[..*len],
            Self::Heap { ranges, .. } => ranges.as_slice(),
        }
    }

    fn counts(&self) -> &[u32] {
        match self {
            Self::Inline { counts, len, .. } => &counts[..*len],
            Self::Heap { counts, .. } => counts.as_slice(),
        }
    }

    fn sigs(&self) -> &[BlasGeomSig] {
        if self.ty() != vk::AccelerationStructureTypeKHR::BOTTOM_LEVEL {
            return &[];
        }
        match self {
            Self::Inline { sigs, len, .. } => &sigs[..*len],
            Self::Heap { sigs, .. } => sigs.as_slice(),
        }
    }
}

#[derive(Clone)]
struct AccelStructEntry {
    handle: vk::AccelerationStructureKHR,
    level: AccelStructLevel,
    gpu_va: u64,
    size: u64,
    built_size: u64,
    built: bool,
    build_flags: vk::BuildAccelerationStructureFlagsKHR,
    blas_sigs: Option<Vec<BlasGeomSig>>,
}

struct PostbuildPools {
    compacted: vk::QueryPool,
    serialized: vk::QueryPool,
    ring: PostbuildRing,
}

type Signal = (FenceHandle, u64);

// The completion signal a reserved resubmit cleared from `cmd`'s postbuild spans, restored if that submit is aborted.
#[derive(Clone, Copy, Debug)]
pub(crate) struct PostbuildRollback {
    cmd: vk::CommandBuffer,
    prev: Signal,
}

impl PostbuildRollback {
    pub(crate) fn cmd(&self) -> vk::CommandBuffer {
        self.cmd
    }
}

#[derive(Clone, Copy, Debug)]
struct RingUse {
    begin: u64,
    end: u64,
    cmd: u64,
    held: bool,
    done_at: Option<Signal>,
}

impl RingUse {
    fn owned_by_active(&self, cmd: u64) -> bool {
        self.cmd == cmd && self.held && self.done_at.is_none()
    }
}

#[derive(Default)]
struct PostbuildRing {
    cursor: u64,
    live: VecDeque<RingUse>,
    revoked: HashSet<u64>,
}

impl PostbuildRing {
    fn submitted(&mut self, cmd: u64, sig: Signal) {
        for u in &mut self.live {
            if u.cmd == cmd && u.held {
                u.done_at = Some(sig);
            }
        }
    }

    fn released(&mut self, cmd: u64) {
        self.revoked.remove(&cmd);
        self.live.retain_mut(|u| {
            if u.cmd == cmd && u.held {
                u.held = false;
                u.done_at.is_some()
            } else {
                true
            }
        });
    }

    // Called with the previous submit done: Err if the slots were revoked, else they turn active until the new submit and the previous signal is returned for a rollback.
    fn resubmit(&mut self, cmd: u64) -> Result<Option<Signal>, ()> {
        if self.revoked.contains(&cmd) {
            return Err(());
        }
        let mut prev = None;
        for u in self.live.iter_mut().filter(|u| u.cmd == cmd && u.held) {
            let done_at = u.done_at.take();
            prev = prev.or(done_at);
        }
        Ok(prev)
    }

    // An admitted resubmit never reached the queue: its spans read as finished at `prev` again, so they stay revocable.
    fn abort_resubmit(&mut self, cmd: u64, prev: Signal) {
        for u in self.live.iter_mut().filter(|u| u.owned_by_active(cmd)) {
            u.done_at = Some(prev);
        }
    }

    // Revokes held uses of other recordings whose last submit is done (parked idle lists), as the internal descriptor ring does.
    fn revoke_finished(&mut self, cmd: u64, done: &mut impl FnMut(Signal) -> bool) -> bool {
        let revoked = &mut self.revoked;
        let mut any = false;
        self.live.retain(|u| {
            let finished = u.held && u.cmd != cmd && u.done_at.is_some_and(&mut *done);
            if finished {
                revoked.insert(u.cmd);
                any = true;
            }
            !finished
        });
        any
    }

    // Reaps finished released uses and places `n` slots; only when none fit are finished unreset recordings revoked.
    fn acquire(
        &mut self,
        cmd: u64,
        n: u32,
        cap: u32,
        mut done: impl FnMut(Signal) -> bool,
    ) -> Option<u64> {
        if n == 0 {
            return Some(self.cursor);
        }
        let cap = u64::from(cap);
        if cap == 0 {
            return None;
        }
        let n = u64::from(n);
        self.live
            .retain(|u| u.held || u.done_at.is_some_and(|sig| !done(sig)));
        if let Some(start) = self.place(cmd, n, cap) {
            return Some(start);
        }
        if !self.revoke_finished(cmd, &mut done) {
            return None;
        }
        self.place(cmd, n, cap)
    }

    // Skips live blockers modulo `cap`, failing only after a full lap.
    fn place(&mut self, cmd: u64, n: u64, cap: u64) -> Option<u64> {
        let base = self.cursor;
        let mut start = base;
        if n >= cap {
            if self
                .live
                .iter()
                .any(|u| !u.owned_by_active(cmd) && u.end > u.begin)
            {
                return None;
            }
        } else {
            let limit = base.saturating_add(cap);
            loop {
                let s = start % cap;
                let mut advance_to: Option<u64> = None;
                for u in &self.live {
                    if u.owned_by_active(cmd) {
                        continue;
                    }
                    let u_len = u.end - u.begin;
                    if u_len == 0 {
                        continue;
                    }
                    if u_len >= cap {
                        return None;
                    }
                    let ub = u.begin % cap;
                    let d = (ub + cap - s) % cap;
                    let past = if d < n {
                        start.checked_add(d + u_len)?
                    } else if d + u_len > cap {
                        start.checked_add(d + u_len - cap)?
                    } else {
                        continue;
                    };
                    advance_to = Some(advance_to.map_or(past, |cur| cur.max(past)));
                }
                match advance_to {
                    None => break,
                    Some(next) if next < limit => start = next,
                    Some(_) => return None,
                }
            }
        }
        let end = start.checked_add(n)?;
        match self.live.back_mut() {
            Some(last) if last.owned_by_active(cmd) && last.end == start => {
                last.end = end;
            }
            _ => {
                let s = start % cap;
                self.live.retain(|u| {
                    if !u.owned_by_active(cmd) {
                        return true;
                    }
                    let u_len = u.end - u.begin;
                    if n >= cap {
                        return false;
                    }
                    if u_len > n {
                        return true;
                    }
                    let d = (u.begin % cap + cap - s) % cap;
                    d + u_len > n
                });
                self.live.push_back(RingUse {
                    begin: start,
                    end,
                    cmd,
                    held: true,
                    done_at: None,
                });
            }
        }
        self.cursor = end;
        Some(start)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RtFault {
    NoAccelExt,
    NoCmdListPass,
    NoCmdListAccel,
    UnknownBuildDst,
    UnknownCopyHandle,
    UnknownPostbuildAccel,
    UnknownPostbuildBuffer,
    NotCompactable,
    PostbuildPoolCreate,
    PostbuildKindUnsupported,
    PostbuildRingFull,
    PostbuildBatchTooLarge,
    UpdateDowngraded,
    BuildDstTooSmall,
    InvalidBuildInput,
}

impl RtFault {
    pub const ALL: [RtFault; 15] = [
        RtFault::NoAccelExt,
        RtFault::NoCmdListPass,
        RtFault::NoCmdListAccel,
        RtFault::UnknownBuildDst,
        RtFault::UnknownCopyHandle,
        RtFault::UnknownPostbuildAccel,
        RtFault::UnknownPostbuildBuffer,
        RtFault::NotCompactable,
        RtFault::PostbuildPoolCreate,
        RtFault::PostbuildKindUnsupported,
        RtFault::PostbuildRingFull,
        RtFault::PostbuildBatchTooLarge,
        RtFault::UpdateDowngraded,
        RtFault::BuildDstTooSmall,
        RtFault::InvalidBuildInput,
    ];

    fn what(self) -> &'static str {
        match self {
            RtFault::NoAccelExt => "acceleration-structure command with no VK_KHR_acceleration_structure",
            RtFault::NoCmdListPass => "RT instance/decode/copy pass on a command list that is gone",
            RtFault::NoCmdListAccel => "acceleration-structure command on a command list that is gone",
            RtFault::UnknownBuildDst => "acceleration-structure build into an unknown destination",
            RtFault::UnknownCopyHandle => "acceleration-structure copy with an unknown source or destination",
            RtFault::UnknownPostbuildAccel => "postbuild query of an unknown acceleration structure",
            RtFault::UnknownPostbuildBuffer => "postbuild query into an unknown output buffer",
            RtFault::NotCompactable => "compacted-size query of a structure that is unbuilt or not compactable",
            RtFault::PostbuildPoolCreate => "postbuild query pool creation failed",
            RtFault::PostbuildKindUnsupported => "postbuild query of an unsupported kind",
            RtFault::PostbuildRingFull => "postbuild query ring slots still owned by another command buffer",
            RtFault::PostbuildBatchTooLarge => "compacted-size query batch larger than the slot counter",
            RtFault::UpdateDowngraded => "PERFORM_UPDATE built in full because the source was incompatible",
            RtFault::BuildDstTooSmall => "downgraded update whose full build does not fit its destination",
            RtFault::InvalidBuildInput => "acceleration-structure build with missing buffer address or invalid geometry input",
        }
    }
}

macro_rules! rt_fault {
    ($name:literal, $what:literal) => {
        FaultCounter::new(FaultKind::Fault, "vk.rt", $name).what($what)
    };
}

static FAULTS: [FaultCounter; RtFault::ALL.len()] = [
    rt_fault!("no_accel_ext", "acceleration-structure command with no VK_KHR_acceleration_structure"),
    rt_fault!("no_cmd_list_pass", "RT instance/decode/copy pass on a command list that is gone"),
    rt_fault!("no_cmd_list_accel", "acceleration-structure command on a command list that is gone"),
    rt_fault!("unknown_build_dst", "acceleration-structure build into an unknown destination"),
    rt_fault!("unknown_copy_handle", "acceleration-structure copy with an unknown source or destination"),
    rt_fault!("unknown_postbuild_accel", "postbuild query of an unknown acceleration structure"),
    rt_fault!("unknown_postbuild_buffer", "postbuild query into an unknown output buffer"),
    rt_fault!("not_compactable", "compacted-size query of a structure that is unbuilt or not compactable"),
    rt_fault!("postbuild_pool_create", "postbuild query pool creation failed"),
    rt_fault!("postbuild_kind_unsupported", "postbuild query of an unsupported kind"),
    rt_fault!("postbuild_ring_full", "postbuild query ring slots still owned by another command buffer"),
    rt_fault!("postbuild_batch_too_large", "compacted-size query batch larger than the slot counter"),
    rt_fault!("update_downgraded", "PERFORM_UPDATE built in full because the source was incompatible"),
    rt_fault!("build_dst_too_small", "downgraded update whose full build does not fit its destination"),
    rt_fault!("invalid_build_input", "acceleration-structure build with missing buffer address or invalid geometry input"),
];

/// RT commands skipped or degraded since the start, by [`RtFault::ALL`] order.
pub fn rt_faults() -> [u64; RtFault::ALL.len()] {
    std::array::from_fn(|i| FAULTS[i].get())
}

pub(crate) fn note_fault(why: RtFault) -> u64 {
    note_faults(why, 1)
}

pub(crate) fn note_faults(why: RtFault, count: u64) -> u64 {
    let now = FAULTS[why as usize].add(count);
    let prev = now - count;
    if prev == 0 || prev.ilog2() != now.ilog2() {
        tracing::warn!(target: "vesuvite_gpu_vk::rt", count = now, reason = ?why, "{}; the command was skipped or degraded", why.what());
    }
    now
}

// UPDATE downgraded to BUILD must fit the source-sized destination; Ok(true) marks a downgrade.
fn judge_full_build(
    want_update: bool,
    dst_size: u64,
    required: impl FnOnce() -> u64,
) -> Result<bool, RtFault> {
    if !want_update {
        return Ok(false);
    }
    if required() <= dst_size {
        Ok(true)
    } else {
        Err(RtFault::BuildDstTooSmall)
    }
}

fn vk_build_flags_to_abi(flags: vk::BuildAccelerationStructureFlagsKHR) -> AccelStructBuildFlags {
    let mut out = 0u32;
    if flags.contains(vk::BuildAccelerationStructureFlagsKHR::ALLOW_UPDATE) {
        out |= AccelStructBuildFlags::ALLOW_UPDATE.0;
    }
    if flags.contains(vk::BuildAccelerationStructureFlagsKHR::ALLOW_COMPACTION) {
        out |= AccelStructBuildFlags::ALLOW_COMPACTION.0;
    }
    if flags.contains(vk::BuildAccelerationStructureFlagsKHR::PREFER_FAST_TRACE) {
        out |= AccelStructBuildFlags::PREFER_FAST_TRACE.0;
    }
    if flags.contains(vk::BuildAccelerationStructureFlagsKHR::PREFER_FAST_BUILD) {
        out |= AccelStructBuildFlags::PREFER_FAST_BUILD.0;
    }
    if flags.contains(vk::BuildAccelerationStructureFlagsKHR::LOW_MEMORY) {
        out |= AccelStructBuildFlags::MINIMIZE_MEMORY.0;
    }
    AccelStructBuildFlags(out)
}

fn update_compatible(
    src: &AccelStructEntry,
    ty: vk::AccelerationStructureTypeKHR,
    sigs: &[BlasGeomSig],
) -> bool {
    let dst_level = match ty {
        vk::AccelerationStructureTypeKHR::TOP_LEVEL => AccelStructLevel::TopLevel,
        vk::AccelerationStructureTypeKHR::BOTTOM_LEVEL => AccelStructLevel::BottomLevel,
        _ => return false,
    };
    src.built
        && rt_update_compatible(
            src.level,
            vk_build_flags_to_abi(src.build_flags),
            src.blas_sigs.as_deref(),
            dst_level,
            sigs,
        )
}

fn recorded_outcome(
    built_size: u64,
    mode: vk::BuildAccelerationStructureModeKHR,
) -> AccelBuildOutcome {
    AccelBuildOutcome {
        size: built_size,
        is_update: mode == vk::BuildAccelerationStructureModeKHR::UPDATE,
    }
}

fn validate_build_inputs(inputs: &AccelStructInputs) -> Result<(), RtFault> {
    match inputs {
        AccelStructInputs::TopLevel {
            num_instances,
            instance_descs_va,
        } => {
            if *num_instances == 0 || *instance_descs_va != 0 {
                Ok(())
            } else {
                Err(RtFault::InvalidBuildInput)
            }
        }
        AccelStructInputs::BottomLevel { geometries } => {
            if geometries.iter().all(RtTriangleGeometry::has_required_buffers) {
                Ok(())
            } else {
                Err(RtFault::InvalidBuildInput)
            }
        }
    }
}

struct PendingBuild {
    build_idx: usize,
    dst: AccelStructHandle,
    dst_vk: vk::AccelerationStructureKHR,
    src_vk: vk::AccelerationStructureKHR,
    mode: vk::BuildAccelerationStructureModeKHR,
    flags: vk::BuildAccelerationStructureFlagsKHR,
    built_size: u64,
    scratch_va: u64,
    inputs: BuiltInputs,
}

#[derive(Clone, Copy, Debug)]
struct QueryChunk {
    first: usize,
    len: u32,
    slot: u32,
    new_cycle: bool,
}

#[derive(Clone, PartialEq, Eq, Hash, Debug)]
enum SmallSlice<T: Copy> {
    Inline { len: u8, data: [T; INLINE_RT_GEOMS] },
    Heap(Vec<T>),
}

impl<T: Copy + Default> SmallSlice<T> {
    fn from_slice(items: &[T]) -> Self {
        if items.len() <= INLINE_RT_GEOMS {
            let mut data = [T::default(); INLINE_RT_GEOMS];
            data[..items.len()].copy_from_slice(items);
            Self::Inline {
                len: items.len() as u8,
                data,
            }
        } else {
            Self::Heap(items.to_vec())
        }
    }
}

#[derive(Clone, PartialEq, Eq, Hash, Debug)]
struct BuildSizesKey {
    device_raw: u64,
    build_type: i32,
    as_type: i32,
    flags: u32,
    sigs: SmallSlice<BlasGeomSig>,
    counts: SmallSlice<u32>,
}

impl BuildSizesKey {
    fn from_built(
        device_raw: u64,
        build_type: vk::AccelerationStructureBuildTypeKHR,
        built: &BuiltInputs,
        flags: vk::BuildAccelerationStructureFlagsKHR,
    ) -> Self {
        assert!(
            built
                .geoms()
                .iter()
                .all(|g| g.geometry_type != vk::GeometryTypeKHR::AABBS),
            "AABB BLAS geometries are unsupported"
        );
        Self {
            device_raw,
            build_type: build_type.as_raw(),
            as_type: built.ty().as_raw(),
            flags: flags.as_raw(),
            sigs: SmallSlice::from_slice(built.sigs()),
            counts: SmallSlice::from_slice(built.counts()),
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
struct CachedBuildSizes {
    acceleration_structure_size: u64,
    update_scratch_size: u64,
    build_scratch_size: u64,
}

impl From<vk::AccelerationStructureBuildSizesInfoKHR<'_>> for CachedBuildSizes {
    fn from(info: vk::AccelerationStructureBuildSizesInfoKHR<'_>) -> Self {
        Self {
            acceleration_structure_size: info.acceleration_structure_size,
            update_scratch_size: info.update_scratch_size,
            build_scratch_size: info.build_scratch_size,
        }
    }
}

struct BuildSizesCache {
    entries: HashMap<BuildSizesKey, CachedBuildSizes>,
    max_entries: usize,
}

impl BuildSizesCache {
    fn new(max_entries: usize) -> Self {
        Self {
            entries: HashMap::new(),
            max_entries: max_entries.max(1),
        }
    }

    fn get(&self, key: &BuildSizesKey) -> Option<CachedBuildSizes> {
        self.entries.get(key).copied()
    }

    fn insert(&mut self, key: BuildSizesKey, value: CachedBuildSizes) {
        if self.entries.len() >= self.max_entries && !self.entries.contains_key(&key) {
            self.entries.clear();
        }
        self.entries.insert(key, value);
    }

    #[cfg(test)]
    fn get_or_insert_with(
        &mut self,
        key: BuildSizesKey,
        compute: impl FnOnce() -> CachedBuildSizes,
    ) -> CachedBuildSizes {
        if let Some(hit) = self.get(&key) {
            return hit;
        }
        let value = compute();
        self.insert(key, value);
        value
    }
}

pub struct RtManager {
    device: Arc<VkDevice>,
    resources: Arc<ResourceStore>,
    descriptors: Arc<DescriptorManager>,
    table: HandleTable<AccelStructEntry>,
    postbuild: Mutex<Option<PostbuildPools>>,
    build_sizes_cache: Mutex<BuildSizesCache>,
}

unsafe impl Send for RtManager {}
unsafe impl Sync for RtManager {}

fn vk_err(context: &str, err: vk::Result) -> BackendError {
    BackendError::Driver {
        code: i64::from(err.as_raw()),
        message: format!("{context}: {err:?}"),
    }
}

fn as_parts(h: AccelStructHandle) -> (u32, u32) {
    (h.index(), h.generation())
}

fn translate_level(level: AccelStructLevel) -> vk::AccelerationStructureTypeKHR {
    match level {
        AccelStructLevel::TopLevel => vk::AccelerationStructureTypeKHR::TOP_LEVEL,
        AccelStructLevel::BottomLevel => vk::AccelerationStructureTypeKHR::BOTTOM_LEVEL,
    }
}

// Preserves explicit PREFER_FAST_BUILD and MINIMIZE_MEMORY (defaulting to PREFER_FAST_TRACE, VUID 03796) and sets ALLOW_DATA_ACCESS on BLASes when rt_position_fetch is enabled.
fn translate_build_flags(
    flags: u32,
    ty: vk::AccelerationStructureTypeKHR,
    rt_position_fetch: bool,
) -> vk::BuildAccelerationStructureFlagsKHR {
    let canon = AccelStructBuildFlags::canonical_build_flags(flags);
    let mut out = vk::BuildAccelerationStructureFlagsKHR::empty();
    if canon.contains(AccelStructBuildFlags::ALLOW_UPDATE) {
        out |= vk::BuildAccelerationStructureFlagsKHR::ALLOW_UPDATE;
    }
    if canon.contains(AccelStructBuildFlags::ALLOW_COMPACTION) {
        out |= vk::BuildAccelerationStructureFlagsKHR::ALLOW_COMPACTION;
    }
    if canon.contains(AccelStructBuildFlags::MINIMIZE_MEMORY) {
        out |= vk::BuildAccelerationStructureFlagsKHR::LOW_MEMORY;
    }
    if canon.contains(AccelStructBuildFlags::PREFER_FAST_TRACE) {
        out |= vk::BuildAccelerationStructureFlagsKHR::PREFER_FAST_TRACE;
    }
    if canon.contains(AccelStructBuildFlags::PREFER_FAST_BUILD) {
        out |= vk::BuildAccelerationStructureFlagsKHR::PREFER_FAST_BUILD;
    }
    if ty == vk::AccelerationStructureTypeKHR::BOTTOM_LEVEL && rt_position_fetch {
        out |= vk::BuildAccelerationStructureFlagsKHR::ALLOW_DATA_ACCESS;
    }
    out
}

fn translate_geometry_flags(flags: u32) -> vk::GeometryFlagsKHR {
    let mut out = vk::GeometryFlagsKHR::empty();
    if (flags & 1) != 0 {
        out |= vk::GeometryFlagsKHR::OPAQUE;
    }
    if (flags & 2) != 0 {
        out |= vk::GeometryFlagsKHR::NO_DUPLICATE_ANY_HIT_INVOCATION;
    }
    out
}

fn translate_index_type(fmt: DxgiFormat) -> vk::IndexType {
    match fmt {
        DxgiFormat::R16_UINT => vk::IndexType::UINT16,
        DxgiFormat::R32_UINT => vk::IndexType::UINT32,
        _ => vk::IndexType::NONE_KHR,
    }
}

fn build_triangle_geometry(
    g: &RtTriangleGeometry,
    fallback_va: Option<u64>,
) -> Result<
    (
        vk::AccelerationStructureGeometryKHR<'static>,
        vk::AccelerationStructureBuildRangeInfoKHR,
        BlasGeomSig,
    ),
    RtFault,
> {
    let sig = BlasGeomSig::from_triangle(g);
    let prim_count = sig.prim_count;
    let vertex_fmt = dxgi_to_vk_format(sig.vertex_format, false);
    let geom_flags = translate_geometry_flags(sig.flags);
    let index_type = translate_index_type(sig.index_format);
    let (index_data, vertex_data, vertex_stride, max_vertex, transform_data) = if prim_count == 0 {
        let vertex_data = match fallback_va {
            Some(fallback) if g.vertex_buffer_va == 0 => {
                if fallback == 0 {
                    return Err(RtFault::InvalidBuildInput);
                }
                fallback
            }
            Some(_) => g.vertex_buffer_va,
            None => 0,
        };
        (0, vertex_data, 16, 0, 0)
    } else {
        let index_data = if index_type != vk::IndexType::NONE_KHR {
            g.index_buffer_va
        } else {
            0
        };
        (
            index_data,
            g.vertex_buffer_va,
            g.vertex_stride,
            sig.max_vertex,
            g.transform_va,
        )
    };
    let triangles = vk::AccelerationStructureGeometryTrianglesDataKHR::default()
        .vertex_format(vertex_fmt)
        .vertex_data(vk::DeviceOrHostAddressConstKHR {
            device_address: vertex_data,
        })
        .vertex_stride(vertex_stride)
        .max_vertex(max_vertex)
        .index_type(index_type)
        .index_data(vk::DeviceOrHostAddressConstKHR {
            device_address: index_data,
        })
        .transform_data(vk::DeviceOrHostAddressConstKHR {
            device_address: transform_data,
        });
    let geom = vk::AccelerationStructureGeometryKHR::default()
        .geometry_type(vk::GeometryTypeKHR::TRIANGLES)
        .flags(geom_flags)
        .geometry(vk::AccelerationStructureGeometryDataKHR { triangles });
    let range = vk::AccelerationStructureBuildRangeInfoKHR::default().primitive_count(prim_count);
    Ok((geom, range, sig))
}

fn build_inputs(inputs: &AccelStructInputs, fallback_va: Option<u64>) -> Result<BuiltInputs, RtFault> {
    match inputs {
        AccelStructInputs::TopLevel {
            num_instances,
            instance_descs_va,
        } => {
            let instances = vk::AccelerationStructureGeometryInstancesDataKHR::default()
                .array_of_pointers(false)
                .data(vk::DeviceOrHostAddressConstKHR {
                    device_address: *instance_descs_va,
                });
            let geom = vk::AccelerationStructureGeometryKHR::default()
                .geometry_type(vk::GeometryTypeKHR::INSTANCES)
                .geometry(vk::AccelerationStructureGeometryDataKHR { instances });
            let range = vk::AccelerationStructureBuildRangeInfoKHR::default()
                .primitive_count(*num_instances);
            let mut geoms = [vk::AccelerationStructureGeometryKHR::default(); INLINE_RT_GEOMS];
            let mut ranges = [vk::AccelerationStructureBuildRangeInfoKHR::default(); INLINE_RT_GEOMS];
            let mut counts = [0u32; INLINE_RT_GEOMS];
            geoms[0] = geom;
            ranges[0] = range;
            counts[0] = *num_instances;
            Ok(BuiltInputs::Inline {
                ty: vk::AccelerationStructureTypeKHR::TOP_LEVEL,
                len: 1,
                geoms,
                ranges,
                counts,
                sigs: [BlasGeomSig::default(); INLINE_RT_GEOMS],
            })
        }
        AccelStructInputs::BottomLevel { geometries } => {
            if geometries.len() <= INLINE_RT_GEOMS {
                let mut geoms = [vk::AccelerationStructureGeometryKHR::default(); INLINE_RT_GEOMS];
                let mut ranges =
                    [vk::AccelerationStructureBuildRangeInfoKHR::default(); INLINE_RT_GEOMS];
                let mut counts = [0u32; INLINE_RT_GEOMS];
                let mut sigs = [BlasGeomSig::default(); INLINE_RT_GEOMS];
                for (i, g) in geometries.iter().enumerate() {
                    let (geom, range, sig) = build_triangle_geometry(g, fallback_va)?;
                    counts[i] = range.primitive_count;
                    geoms[i] = geom;
                    ranges[i] = range;
                    sigs[i] = sig;
                }
                Ok(BuiltInputs::Inline {
                    ty: vk::AccelerationStructureTypeKHR::BOTTOM_LEVEL,
                    len: geometries.len(),
                    geoms,
                    ranges,
                    counts,
                    sigs,
                })
            } else {
                let mut geoms = Vec::with_capacity(geometries.len());
                let mut ranges = Vec::with_capacity(geometries.len());
                let mut counts = Vec::with_capacity(geometries.len());
                let mut sigs = Vec::with_capacity(geometries.len());
                for g in geometries {
                    let (geom, range, sig) = build_triangle_geometry(g, fallback_va)?;
                    counts.push(range.primitive_count);
                    geoms.push(geom);
                    ranges.push(range);
                    sigs.push(sig);
                }
                Ok(BuiltInputs::Heap {
                    ty: vk::AccelerationStructureTypeKHR::BOTTOM_LEVEL,
                    geoms,
                    ranges,
                    counts,
                    sigs,
                })
            }
        }
    }
}

fn query_full_build_sizes(
    ext: &ash::khr::acceleration_structure::Device,
    built: &BuiltInputs,
    flags: vk::BuildAccelerationStructureFlagsKHR,
) -> CachedBuildSizes {
    let build_info = vk::AccelerationStructureBuildGeometryInfoKHR::default()
        .ty(built.ty())
        .flags(flags)
        .mode(vk::BuildAccelerationStructureModeKHR::BUILD)
        .geometries(built.geoms());
    let mut sizes = vk::AccelerationStructureBuildSizesInfoKHR::default();
    unsafe {
        ext.get_acceleration_structure_build_sizes(
            vk::AccelerationStructureBuildTypeKHR::DEVICE,
            &build_info,
            built.counts(),
            &mut sizes,
        );
    }
    CachedBuildSizes::from(sizes)
}

// A build writing `dst` and reading `src` (0 = none) aliases a (dst, src) pair already in `run`.
fn aliases_run(run: &[(u64, u64)], dst: u64, src: u64) -> bool {
    run.iter().any(|&(run_dst, run_src)| {
        dst == run_dst
            || (run_src != 0 && dst == run_src)
            || (src != 0 && src != dst && src == run_dst)
    })
}

fn valid_segments(valid: &[bool]) -> Vec<Range<usize>> {
    let mut out: Vec<Range<usize>> = Vec::new();
    for i in (0..valid.len()).filter(|&i| valid[i]) {
        match out.last_mut() {
            Some(seg) if seg.end == i => seg.end = i + 1,
            _ => out.push(i..i + 1),
        }
    }
    out
}

// Chunks never cross the ring end or a ring cycle; `new_cycle` marks reuse of this call's slots.
fn plan_query_chunks(valid: &[bool], start: u32, cap: u32) -> Vec<QueryChunk> {
    let cap64 = u64::from(cap);
    let mut out = Vec::new();
    let mut k = 0u64;
    for seg in valid_segments(valid) {
        let mut first = seg.start;
        while first < seg.end {
            let slot = ((u64::from(start) + k) % cap64) as u32;
            let into_cycle = k % cap64;
            let room = (cap64 - u64::from(slot)).min(cap64 - into_cycle);
            let len = room.min((seg.end - first) as u64) as u32;
            out.push(QueryChunk {
                first,
                len,
                slot,
                new_cycle: k > 0 && into_cycle == 0,
            });
            first += len as usize;
            k += u64::from(len);
        }
    }
    out
}

impl RtManager {
    pub fn new(
        device: Arc<VkDevice>,
        resources: Arc<ResourceStore>,
        descriptors: Arc<DescriptorManager>,
    ) -> Self {
        Self {
            device,
            resources,
            descriptors,
            table: HandleTable::new(),
            postbuild: Mutex::new(None),
            build_sizes_cache: Mutex::new(BuildSizesCache::new(BUILD_SIZES_CACHE_MAX)),
        }
    }

    fn full_build_sizes(
        &self,
        ext: &ash::khr::acceleration_structure::Device,
        built: &BuiltInputs,
        flags: vk::BuildAccelerationStructureFlagsKHR,
    ) -> CachedBuildSizes {
        let key = BuildSizesKey::from_built(
            self.device.raw.handle().as_raw(),
            vk::AccelerationStructureBuildTypeKHR::DEVICE,
            built,
            flags,
        );
        if let Some(hit) = self
            .build_sizes_cache
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(&key)
        {
            return hit;
        }
        let sizes = query_full_build_sizes(ext, built, flags);
        self.build_sizes_cache
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(key, sizes);
        sizes
    }

    pub fn prebuild_info(
        &self,
        inputs: &AccelStructInputs,
        flags: u32,
    ) -> BackendResult<AccelStructPrebuildInfo> {
        let ext = self.device.ext_accel_struct.as_ref().ok_or_else(|| {
            BackendError::Unsupported("VK_KHR_acceleration_structure absent".into())
        })?;
        let built = build_inputs(inputs, None)
            .map_err(|_| BackendError::InvalidArgument("invalid acceleration structure inputs".into()))?;
        let sizes = self.full_build_sizes(
            ext,
            &built,
            translate_build_flags(flags, built.ty(), self.device.caps.rt_position_fetch),
        );
        let update_scratch = if (flags & AccelStructBuildFlags::ALLOW_UPDATE.0) != 0
            && sizes.update_scratch_size == 0
        {
            sizes.build_scratch_size
        } else {
            sizes.update_scratch_size
        };
        Ok(AccelStructPrebuildInfo {
            result_data_max_size: sizes.acceleration_structure_size,
            scratch_data_size: sizes.build_scratch_size,
            update_scratch_data_size: update_scratch,
        })
    }

    pub fn create_accel_struct(
        &self,
        level: AccelStructLevel,
        buffer: BufferId,
        offset: u64,
        size: u64,
    ) -> BackendResult<AccelStructHandle> {
        let ext = self.device.ext_accel_struct.as_ref().ok_or_else(|| {
            BackendError::Unsupported("VK_KHR_acceleration_structure absent".into())
        })?;
        let buf_entry = self
            .resources
            .get_buffer(buffer)
            .ok_or(BackendError::InvalidHandle("accel struct backing buffer"))?;
        self.resources.may_back_rays(buf_entry.gpu_va).map_err(|why| {
            tracing::error!(why, ?level, size, "ray structure refused");
            BackendError::InvalidArgument(why)
        })?;
        let create_info = vk::AccelerationStructureCreateInfoKHR::default()
            .buffer(buf_entry.buffer)
            .offset(offset)
            .size(size)
            .ty(translate_level(level));
        let handle = unsafe { ext.create_acceleration_structure(&create_info, None) }
            .map_err(|e| vk_err("create_acceleration_structure", e))?;
        let addr_info =
            vk::AccelerationStructureDeviceAddressInfoKHR::default().acceleration_structure(handle);
        let gpu_va = unsafe { ext.get_acceleration_structure_device_address(&addr_info) };
        if level == AccelStructLevel::TopLevel {
            self.descriptors.register_tlas_handle(gpu_va, handle);
        }
        let id = self.table.insert(
            AccelStructHandle::from_parts,
            AccelStructEntry {
                handle,
                level,
                gpu_va,
                size,
                built_size: 0,
                built: false,
                build_flags: vk::BuildAccelerationStructureFlagsKHR::empty(),
                blas_sigs: None,
            },
        );
        Ok(id)
    }

    pub fn destroy_accel_struct(&self, accel: AccelStructHandle) {
        let Some(entry) = self.table.remove(accel, as_parts) else {
            return;
        };
        if entry.level == AccelStructLevel::TopLevel {
            self.descriptors
                .unregister_tlas_handle(entry.gpu_va, entry.handle);
        }
        self.record_accel_tombstone(&entry);
        if let Some(ext) = self.device.ext_accel_struct.as_ref() {
            unsafe {
                ext.destroy_acceleration_structure(entry.handle, None);
            }
        }
    }

    fn record_accel_tombstone(&self, entry: &AccelStructEntry) {
        if entry.gpu_va == 0 {
            return;
        }
        let (kind, label) = match entry.level {
            AccelStructLevel::TopLevel => (crate::diag::VaKind::Tlas, "tlas"),
            AccelStructLevel::BottomLevel => (crate::diag::VaKind::Blas, "blas"),
        };
        self.device.va_tombs.record(crate::diag::Tombstone {
            kind,
            handle: entry.handle.as_raw(),
            va_start: entry.gpu_va,
            va_end: entry.gpu_va.saturating_add(entry.size),
            label,
            destroyed_at_submit_seq: self.device.diag.last_submit_seq(),
        });
    }

    pub fn accel_struct_gpu_address(&self, accel: AccelStructHandle) -> u64 {
        self.table
            .get(accel, as_parts)
            .map_or(0, |entry| entry.gpu_va)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn cmd_build_accel_struct(
        &self,
        cmd: vk::CommandBuffer,
        dst: AccelStructHandle,
        src: Option<AccelStructHandle>,
        inputs: &AccelStructInputs,
        flags: u32,
        scratch_va: u64,
        postbuild: Option<(BufferId, u64)>,
    ) {
        let build = AccelStructBuild {
            dst,
            src,
            inputs,
            flags,
            scratch_va,
        };
        let _ = self.cmd_build_accel_structs(cmd, std::slice::from_ref(&build));
        if let Some((post_buf, post_offset)) = postbuild {
            self.cmd_write_accel_struct_compacted_sizes(cmd, &[dst], post_buf, post_offset);
        }
    }

    // Batched builds credit: lobomfz/PengVIn #1322 (dawgs0n)
    pub fn cmd_build_accel_structs(
        &self,
        cmd: vk::CommandBuffer,
        builds: &[AccelStructBuild<'_>],
    ) -> (Accepted, Vec<Option<AccelBuildOutcome>>) {
        let mut accepted = Accepted::none(builds.len());
        let mut outcomes = vec![None; builds.len()];
        let Some(ext) = self.device.ext_accel_struct.as_ref() else {
            note_fault(RtFault::NoAccelExt);
            return (accepted, outcomes);
        };
        let mut run: Vec<PendingBuild> = Vec::with_capacity(builds.len());
        let mut keys: Vec<(u64, u64)> = Vec::with_capacity(builds.len());
        for (build_idx, build) in builds.iter().enumerate() {
            let Some(dst_vk) = self.table.with(build.dst, as_parts, |e| e.handle) else {
                note_fault(RtFault::UnknownBuildDst);
                continue;
            };
            let src_candidate = self.update_src_candidate(build);
            if aliases_run(&keys, dst_vk.as_raw(), src_candidate.as_raw()) {
                self.flush_build_run(ext, cmd, &mut run, &mut accepted, &mut outcomes);
                keys.clear();
                self.memory_barrier(crate::prof::BarrierSite::RtBuildChain, cmd, (AS_BUILD, AS_WRITE), (AS_BUILD, AS_READ | AS_WRITE));
            }
            let Some(pending) = self.plan_build(ext, build_idx, build, dst_vk) else {
                continue;
            };
            keys.push((dst_vk.as_raw(), pending.src_vk.as_raw()));
            run.push(pending);
        }
        self.flush_build_run(ext, cmd, &mut run, &mut accepted, &mut outcomes);
        (accepted, outcomes)
    }

    fn update_src_candidate(&self, build: &AccelStructBuild<'_>) -> vk::AccelerationStructureKHR {
        if matches!(build.inputs, AccelStructInputs::TopLevel { .. })
            || (build.flags & AccelStructBuildFlags::PERFORM_UPDATE.0) == 0
        {
            return vk::AccelerationStructureKHR::null();
        }
        build
            .src
            .and_then(|s| self.table.with(s, as_parts, |e| e.handle))
            .unwrap_or_default()
    }

    // PERFORM_UPDATE is honoured only when `src` was built compatibly; else a counted full BUILD that must fit `dst`, or a refusal.
    fn plan_build(
        &self,
        ext: &ash::khr::acceleration_structure::Device,
        build_idx: usize,
        build: &AccelStructBuild<'_>,
        dst_vk: vk::AccelerationStructureKHR,
    ) -> Option<PendingBuild> {
        if let Err(fault) = validate_build_inputs(build.inputs) {
            note_fault(fault);
            return None;
        }
        let inputs = match build_inputs(build.inputs, Some(build.scratch_va)) {
            Ok(inputs) => inputs,
            Err(fault) => {
                note_fault(fault);
                return None;
            }
        };
        let want_update = (build.flags & AccelStructBuildFlags::PERFORM_UPDATE.0) != 0;
        let update_from = build
            .src
            .filter(|_| want_update)
            .and_then(|s| {
                self.table.with(s, as_parts, |se| {
                    update_compatible(se, inputs.ty(), inputs.sigs()).then_some((
                        se.handle,
                        se.build_flags,
                        if se.built_size != 0 { se.built_size } else { se.size },
                    ))
                })
            })
            .flatten();
        let (mode, flags, src_vk, built_size) = match update_from {
            Some((src_vk, flags, src_size)) => (
                vk::BuildAccelerationStructureModeKHR::UPDATE,
                flags,
                src_vk,
                src_size,
            ),
            None => {
                let flags = translate_build_flags(
                    build.flags,
                    inputs.ty(),
                    self.device.caps.rt_position_fetch,
                );
                let dst_size = self.table.with(build.dst, as_parts, |e| e.size).unwrap_or(0);
                let required = self.full_build_sizes(ext, &inputs, flags).acceleration_structure_size;
                let judged = judge_full_build(want_update, dst_size, || required);
                match judged {
                    Ok(downgraded) => {
                        if downgraded {
                            note_fault(RtFault::UpdateDowngraded);
                        }
                    }
                    Err(fault) => {
                        note_fault(fault);
                        return None;
                    }
                }
                (
                    vk::BuildAccelerationStructureModeKHR::BUILD,
                    flags,
                    vk::AccelerationStructureKHR::null(),
                    required,
                )
            }
        };
        Some(PendingBuild {
            build_idx,
            dst: build.dst,
            dst_vk,
            src_vk,
            mode,
            flags,
            built_size,
            scratch_va: build.scratch_va,
            inputs,
        })
    }

    fn flush_build_run(
        &self,
        ext: &ash::khr::acceleration_structure::Device,
        cmd: vk::CommandBuffer,
        run: &mut Vec<PendingBuild>,
        accepted: &mut Accepted,
        outcomes: &mut [Option<AccelBuildOutcome>],
    ) {
        if run.is_empty() {
            return;
        }
        {
            let infos: Vec<vk::AccelerationStructureBuildGeometryInfoKHR<'_>> = run
                .iter()
                .map(|p| {
                    vk::AccelerationStructureBuildGeometryInfoKHR::default()
                        .ty(p.inputs.ty())
                        .flags(p.flags)
                        .mode(p.mode)
                        .src_acceleration_structure(p.src_vk)
                        .dst_acceleration_structure(p.dst_vk)
                        .geometries(p.inputs.geoms())
                        .scratch_data(vk::DeviceOrHostAddressKHR {
                            device_address: p.scratch_va,
                        })
                })
                .collect();
            let ranges: Vec<&[vk::AccelerationStructureBuildRangeInfoKHR]> =
                run.iter().map(|p| p.inputs.ranges()).collect();
            unsafe {
                ext.cmd_build_acceleration_structures(cmd, &infos, &ranges);
            }
            crate::prof::note_work();
        }
        for p in run.drain(..) {
            let blas_sigs = (p.inputs.ty() == vk::AccelerationStructureTypeKHR::BOTTOM_LEVEL)
                .then(|| p.inputs.sigs());
            self.table.with_mut(p.dst, as_parts, |e| {
                e.built = true;
                e.built_size = p.built_size;
                e.build_flags = p.flags;
                match blas_sigs {
                    Some(sigs) => match e.blas_sigs.as_mut() {
                        Some(existing) if existing.as_slice() == sigs => {}
                        Some(existing) => {
                            existing.clear();
                            existing.extend_from_slice(sigs);
                        }
                        None => e.blas_sigs = Some(sigs.to_vec()),
                    },
                    None => e.blas_sigs = None,
                }
            });
            accepted.accept(p.build_idx);
            if let Some(slot) = outcomes.get_mut(p.build_idx) {
                *slot = Some(recorded_outcome(p.built_size, p.mode));
            }
        }
    }

    fn memory_barrier(
        &self,
        site: crate::prof::BarrierSite,
        cmd: vk::CommandBuffer,
        src: (vk::PipelineStageFlags2, vk::AccessFlags2),
        dst: (vk::PipelineStageFlags2, vk::AccessFlags2),
    ) {
        let barrier = vk::MemoryBarrier2::default()
            .src_stage_mask(src.0)
            .src_access_mask(src.1)
            .dst_stage_mask(dst.0)
            .dst_access_mask(dst.1);
        let dep = vk::DependencyInfo::default().memory_barriers(std::slice::from_ref(&barrier));
        crate::prof::note_barrier(site, cmd, &dep);
        unsafe {
            self.device.raw.cmd_pipeline_barrier2(cmd, &dep);
        }
    }

    pub fn cmd_copy_accel_struct(
        &self,
        cmd: vk::CommandBuffer,
        dst: AccelStructHandle,
        src: AccelStructHandle,
        mode: AccelStructCopyMode,
    ) {
        let Some(ext) = self.device.ext_accel_struct.as_ref() else {
            note_fault(RtFault::NoAccelExt);
            return;
        };
        let (Some(dst_entry), Some(src_entry)) =
            (self.table.get(dst, as_parts), self.table.get(src, as_parts))
        else {
            note_fault(RtFault::UnknownCopyHandle);
            return;
        };
        let vk_mode = match mode {
            AccelStructCopyMode::Clone => vk::CopyAccelerationStructureModeKHR::CLONE,
            AccelStructCopyMode::Compact => vk::CopyAccelerationStructureModeKHR::COMPACT,
        };
        let info = vk::CopyAccelerationStructureInfoKHR::default()
            .src(src_entry.handle)
            .dst(dst_entry.handle)
            .mode(vk_mode);
        unsafe {
            ext.cmd_copy_acceleration_structure(cmd, &info);
        }
        crate::prof::note_work();
        let copied_size = match mode {
            AccelStructCopyMode::Compact => dst_entry.size,
            AccelStructCopyMode::Clone => {
                if src_entry.built_size != 0 {
                    src_entry.built_size
                } else {
                    src_entry.size
                }
            }
        };
        self.table.with_mut(dst, as_parts, |e| {
            e.built = src_entry.built;
            e.built_size = copied_size;
            e.build_flags = src_entry.build_flags;
            e.blas_sigs = src_entry.blas_sigs.clone();
        });
    }

    pub fn cmd_emit_accel_struct_postbuild_info(
        &self,
        cmd: vk::CommandBuffer,
        accel: AccelStructHandle,
        kind: RtPostbuildInfoKind,
        dst: BufferId,
        dst_offset: u64,
    ) -> bool {
        if matches!(kind, RtPostbuildInfoKind::CompactedSize) {
            self.write_compacted_sizes_inner(cmd, &[accel], dst, dst_offset, false);
            return false;
        }
        let Some((handle, size)) = self.table.with(accel, as_parts, |e| (e.handle, e.size)) else {
            note_fault(RtFault::UnknownPostbuildAccel);
            return false;
        };
        let Some(dst_buf) = self.resources.get_buffer(dst) else {
            note_fault(RtFault::UnknownPostbuildBuffer);
            return false;
        };
        let raw = &self.device.raw;
        if postbuild_uses_transfer(kind) {
            unsafe {
                raw.cmd_update_buffer(cmd, dst_buf.buffer, dst_offset, &size.to_le_bytes());
            }
            crate::prof::note_work();
            return true;
        }
        let Some(ext) = self.device.ext_accel_struct.as_ref() else {
            note_fault(RtFault::NoAccelExt);
            return false;
        };
        let (pool, slot, query_type) = match self.acquire_postbuild_slots(cmd, kind, 1) {
            Ok(acquired) => acquired,
            Err(fault) => {
                note_fault(fault);
                return false;
            }
        };
        self.postbuild_pre_barrier(cmd);
        unsafe {
            raw.cmd_reset_query_pool(cmd, pool, slot, 1);
            ext.cmd_write_acceleration_structures_properties(
                cmd,
                std::slice::from_ref(&handle),
                query_type,
                pool,
                slot,
            );
            raw.cmd_copy_query_pool_results(
                cmd,
                pool,
                slot,
                1,
                dst_buf.buffer,
                dst_offset,
                8,
                vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT,
            );
        }
        crate::prof::note_work();
        self.postbuild_post_barrier(cmd, false);
        false
    }

    pub fn cmd_write_accel_struct_compacted_sizes(
        &self,
        cmd: vk::CommandBuffer,
        accels: &[AccelStructHandle],
        dst: BufferId,
        dst_offset: u64,
    ) {
        self.write_compacted_sizes_inner(cmd, accels, dst, dst_offset, true);
    }

    fn write_compacted_sizes_inner(
        &self,
        cmd: vk::CommandBuffer,
        accels: &[AccelStructHandle],
        dst: BufferId,
        dst_offset: u64,
        allow_host_only_dst: bool,
    ) {
        let Some(ext) = self.device.ext_accel_struct.as_ref() else {
            note_fault(RtFault::NoAccelExt);
            return;
        };
        // VUID-vkCmdWriteAccelerationStructuresPropertiesKHR-accelerationStructures-03431
        let handles: Vec<vk::AccelerationStructureKHR> = accels
            .iter()
            .map(|&a| {
                self.table
                    .with(a, as_parts, |e| {
                        let compactable = e.built
                            && e.build_flags
                                .contains(vk::BuildAccelerationStructureFlagsKHR::ALLOW_COMPACTION);
                        compactable.then_some(e.handle)
                    })
                    .flatten()
                    .unwrap_or_default()
            })
            .collect();
        let valid: Vec<bool> = handles
            .iter()
            .map(|h| *h != vk::AccelerationStructureKHR::null())
            .collect();
        let total = valid.iter().filter(|&&v| v).count();
        if total < valid.len() {
            note_faults(RtFault::NotCompactable, (valid.len() - total) as u64);
        }
        if total == 0 {
            return;
        }
        let Some(dst_buf) = self.resources.get_buffer(dst) else {
            note_fault(RtFault::UnknownPostbuildBuffer);
            return;
        };
        let Ok(n) = u32::try_from(total) else {
            note_fault(RtFault::PostbuildBatchTooLarge);
            return;
        };
        let (pool, start, query_type) =
            match self.acquire_postbuild_slots(cmd, RtPostbuildInfoKind::CompactedSize, n) {
                Ok(acquired) => acquired,
                Err(fault) => {
                    note_fault(fault);
                    return;
                }
            };
        let raw = &self.device.raw;
        self.postbuild_pre_barrier(cmd);
        for chunk in plan_query_chunks(&valid, start, POSTBUILD_RING_SLOTS) {
            if chunk.new_cycle {
                let all = vk::PipelineStageFlags2::ALL_COMMANDS;
                let rw = vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE;
                self.memory_barrier(crate::prof::BarrierSite::RtQueryCycle, cmd, COPY_WRITE, (all, rw));
            }
            let range = chunk.first..chunk.first + chunk.len as usize;
            unsafe {
                raw.cmd_reset_query_pool(cmd, pool, chunk.slot, chunk.len);
                ext.cmd_write_acceleration_structures_properties(
                    cmd,
                    &handles[range],
                    query_type,
                    pool,
                    chunk.slot,
                );
                raw.cmd_copy_query_pool_results(
                    cmd,
                    pool,
                    chunk.slot,
                    chunk.len,
                    dst_buf.buffer,
                    dst_offset + 8 * chunk.first as u64,
                    8,
                    vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT,
                );
            }
            crate::prof::note_work();
        }
        let host_only = allow_host_only_dst && is_host_only_compacted_size_dst(&dst_buf);
        self.postbuild_post_barrier(cmd, host_only);
    }

    fn postbuild_pre_barrier(&self, cmd: vk::CommandBuffer) {
        self.memory_barrier(crate::prof::BarrierSite::RtPostbuildPre, cmd, (AS_BUILD, AS_WRITE), (AS_BUILD, AS_READ));
    }

    fn postbuild_post_barrier(&self, cmd: vk::CommandBuffer, host_only: bool) {
        self.memory_barrier(
            crate::prof::BarrierSite::RtPostbuildPost,
            cmd,
            COPY_WRITE,
            postbuild_post_barrier_dst(host_only),
        );
    }

    pub(crate) fn postbuild_submitted(&self, cmd: vk::CommandBuffer, sig: (FenceHandle, u64)) {
        let mut guard = self.postbuild.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(pools) = guard.as_mut() {
            pools.ring.submitted(cmd.as_raw(), sig);
        }
    }

    pub(crate) fn postbuild_released(&self, cmd: vk::CommandBuffer) {
        let mut guard = self.postbuild.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(pools) = guard.as_mut() {
            pools.ring.released(cmd.as_raw());
        }
    }

    // A reserved resubmit of `cmd`: Err if its postbuild slots were revoked (reset it first), else the rollback an aborted submit must hand back.
    pub(crate) fn postbuild_resubmit(&self, cmd: vk::CommandBuffer) -> Result<Option<PostbuildRollback>, ()> {
        let mut guard = self.postbuild.lock().unwrap_or_else(|e| e.into_inner());
        let Some(pools) = guard.as_mut() else {
            return Ok(None);
        };
        Ok(pools.ring.resubmit(cmd.as_raw())?.map(|prev| PostbuildRollback { cmd, prev }))
    }

    pub(crate) fn postbuild_abort_resubmit(&self, rollback: PostbuildRollback) {
        let mut guard = self.postbuild.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(pools) = guard.as_mut() {
            pools.ring.abort_resubmit(rollback.cmd.as_raw(), rollback.prev);
        }
    }

    // Returns the pool, first slot and query type for `n` consecutive ring slots, or the fault that refused them.
    fn acquire_postbuild_slots(
        &self,
        cmd: vk::CommandBuffer,
        kind: RtPostbuildInfoKind,
        n: u32,
    ) -> Result<(vk::QueryPool, u32, vk::QueryType), RtFault> {
        let (is_compacted, query_type) = match kind {
            RtPostbuildInfoKind::CompactedSize => (
                true,
                vk::QueryType::ACCELERATION_STRUCTURE_COMPACTED_SIZE_KHR,
            ),
            RtPostbuildInfoKind::Serialization => (
                false,
                vk::QueryType::ACCELERATION_STRUCTURE_SERIALIZATION_SIZE_KHR,
            ),
            _ => return Err(RtFault::PostbuildKindUnsupported),
        };
        let mut guard = self.postbuild.lock().unwrap_or_else(|e| e.into_inner());
        if guard.is_none() {
            let raw = &self.device.raw;
            let comp_info = vk::QueryPoolCreateInfo::default()
                .query_type(vk::QueryType::ACCELERATION_STRUCTURE_COMPACTED_SIZE_KHR)
                .query_count(POSTBUILD_RING_SLOTS);
            let ser_info = vk::QueryPoolCreateInfo::default()
                .query_type(vk::QueryType::ACCELERATION_STRUCTURE_SERIALIZATION_SIZE_KHR)
                .query_count(POSTBUILD_RING_SLOTS);
            let compacted = unsafe { raw.create_query_pool(&comp_info, None) }
                .map_err(|_| RtFault::PostbuildPoolCreate)?;
            let serialized = match unsafe { raw.create_query_pool(&ser_info, None) } {
                Ok(p) => p,
                Err(_) => {
                    unsafe { raw.destroy_query_pool(compacted, None) };
                    return Err(RtFault::PostbuildPoolCreate);
                }
            };
            *guard = Some(PostbuildPools {
                compacted,
                serialized,
                ring: PostbuildRing::default(),
            });
        }
        let pools = guard.as_mut().ok_or(RtFault::PostbuildPoolCreate)?;
        let pool = if is_compacted { pools.compacted } else { pools.serialized };
        let device = &self.device;
        let start = pools
            .ring
            .acquire(cmd.as_raw(), n, POSTBUILD_RING_SLOTS, |(fence, value)| {
                device.diag.is_device_lost()
                    || device
                        .fence_progress(fence)
                        .is_some_and(|reached| reached >= value)
            })
            .ok_or(RtFault::PostbuildRingFull)?;
        let slot = (start % u64::from(POSTBUILD_RING_SLOTS)) as u32;
        Ok((pool, slot, query_type))
    }
}

fn is_host_only_compacted_size_dst(buf: &VkBufferEntry) -> bool {
    !buf.sparse
        && buf.mapped.is_some()
        && buf.desc.flags == 0
        && buf.alloc.is_some_and(|a| a.kind == MemoryKind::ReadBack)
}

fn postbuild_post_barrier_dst(host_only: bool) -> (vk::PipelineStageFlags2, vk::AccessFlags2) {
    if host_only {
        (vk::PipelineStageFlags2::HOST, vk::AccessFlags2::HOST_READ)
    } else {
        (
            vk::PipelineStageFlags2::HOST | vk::PipelineStageFlags2::ALL_COMMANDS,
            vk::AccessFlags2::HOST_READ | vk::AccessFlags2::MEMORY_READ,
        )
    }
}

pub(crate) const fn postbuild_uses_transfer(kind: RtPostbuildInfoKind) -> bool {
    matches!(
        kind,
        RtPostbuildInfoKind::CurrentSize | RtPostbuildInfoKind::ToolsVisualization
    )
}

impl Drop for RtManager {
    fn drop(&mut self) {
        self.device.wait_idle();
        self.destroy_vk_children();
    }
}

impl RtManager {
    // Idempotent (the table and the postbuild pools are taken); the device must be idle and alive, so it runs before vkDestroyDevice and from Drop.
    pub(crate) fn destroy_vk_children(&self) {
        let entries = self.table.drain_all();
        for entry in &entries {
            if entry.level == AccelStructLevel::TopLevel {
                self.descriptors
                    .unregister_tlas_handle(entry.gpu_va, entry.handle);
            }
        }
        let Some(_alive) = self.device.try_live_read() else {
            return;
        };
        if let Some(ext) = self.device.ext_accel_struct.as_ref() {
            for entry in entries {
                unsafe {
                    ext.destroy_acceleration_structure(entry.handle, None);
                }
            }
        }
        if let Ok(mut guard) = self.postbuild.lock()
            && let Some(pools) = guard.take()
        {
            unsafe {
                self.device.raw.destroy_query_pool(pools.compacted, None);
                self.device.raw.destroy_query_pool(pools.serialized, None);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn plan(valid: &[bool], start: u32) -> Vec<(usize, u32, u32, bool)> {
        let chunks = plan_query_chunks(valid, start, 8);
        chunks
            .iter()
            .map(|c| (c.first, c.len, c.slot, c.new_cycle))
            .collect()
    }

    #[test]
    fn run_splits_on_duplicate_dst() {
        assert!(aliases_run(&[(1, 0)], 1, 0));
        assert!(aliases_run(&[(1, 1)], 1, 1));
    }

    #[test]
    fn run_splits_when_src_is_an_earlier_dst() {
        assert!(aliases_run(&[(1, 0), (2, 0)], 3, 2));
    }

    #[test]
    fn run_splits_when_dst_is_an_earlier_src() {
        assert!(aliases_run(&[(1, 7)], 7, 0));
        assert!(aliases_run(&[(1, 7)], 7, 7));
    }

    #[test]
    fn in_place_updates_and_shared_sources_stay_in_one_run() {
        assert!(!aliases_run(&[], 5, 5));
        assert!(!aliases_run(&[(1, 1), (2, 0)], 3, 3));
        assert!(!aliases_run(&[(1, 9)], 2, 9));
        assert!(!aliases_run(&[(1, 0), (2, 0)], 3, 0));
    }

    #[test]
    fn valid_segments_are_maximal_and_contiguous() {
        assert!(valid_segments(&[]).is_empty());
        assert!(valid_segments(&[false, false]).is_empty());
        assert_eq!(valid_segments(&[true, true, true]), vec![0..3]);
        assert_eq!(
            valid_segments(&[false, true, true, false, false, true, false, true]),
            vec![1..3, 5..6, 7..8]
        );
    }

    #[test]
    fn query_chunks_empty_when_nothing_valid() {
        assert!(plan(&[], 0).is_empty());
        assert!(plan(&[false; 4], 3).is_empty());
    }

    #[test]
    fn query_chunks_split_at_ring_end() {
        assert_eq!(plan(&[true; 5], 6), [(0, 2, 6, false), (2, 3, 0, false)]);
        assert_eq!(
            plan(&[true; 4], u32::MAX - 1),
            [(0, 2, 6, false), (2, 2, 0, false)]
        );
    }

    #[test]
    fn query_chunks_follow_segments_on_consecutive_slots() {
        let expected = [(0, 1, 7, false), (1, 1, 0, false), (3, 1, 1, false)];
        assert_eq!(plan(&[true, true, false, true], 7), expected);
    }

    #[test]
    fn query_chunks_beyond_capacity_mark_each_new_cycle() {
        let expected = [(0, 5, 3, false), (5, 3, 0, false), (8, 5, 3, true)];
        let tail = [(13, 3, 0, false), (16, 4, 3, true)];
        assert_eq!(plan(&[true; 20], 3), [&expected[..], &tail[..]].concat());
    }

    fn entry(built: bool, level: AccelStructLevel, sigs: Option<Vec<BlasGeomSig>>) -> AccelStructEntry {
        AccelStructEntry {
            handle: vk::AccelerationStructureKHR::null(),
            level,
            gpu_va: 0,
            size: 0,
            built_size: 0,
            built,
            build_flags: vk::BuildAccelerationStructureFlagsKHR::ALLOW_UPDATE,
            blas_sigs: sigs,
        }
    }

    fn sample_sig(prim_count: u32) -> BlasGeomSig {
        BlasGeomSig {
            flags: 1,
            vertex_format: DxgiFormat::R32G32B32_FLOAT,
            index_format: DxgiFormat::R16_UINT,
            has_transform: false,
            prim_count,
            max_vertex: prim_count.saturating_mul(3).saturating_sub(1),
        }
    }

    const BLAS: vk::AccelerationStructureTypeKHR = vk::AccelerationStructureTypeKHR::BOTTOM_LEVEL;

    fn ring_sig(v: u64) -> Signal {
        (FenceHandle::from_parts(1, 1), v)
    }

    #[test]
    fn ring_refuses_slots_another_command_buffer_still_owns() {
        let mut ring = PostbuildRing::default();
        assert_eq!(ring.acquire(1, 6, 8, |_| false), Some(0));
        assert_eq!(ring.acquire(2, 2, 8, |_| false), Some(6));
        assert_eq!(ring.acquire(3, 1, 8, |_| false), None);
        assert_eq!(ring.cursor, 8);
        assert_eq!(ring.live.len(), 2);
    }

    #[test]
    fn ring_reuses_slots_within_one_command_buffer_after_a_wrap() {
        let mut ring = PostbuildRing::default();
        assert_eq!(ring.acquire(1, 8, 8, |_| false), Some(0));
        assert_eq!(ring.acquire(1, 5, 8, |_| false), Some(8));
        assert_eq!(ring.live.len(), 1);
    }

    #[test]
    fn ring_steady_state_cycles_without_idle_device() {
        let mut ring = PostbuildRing::default();
        let mut prev_span: Option<u64> = None;
        for frame in 1u64..=100 {
            let start = ring
                .acquire(frame, 3, 8, |s| s.1 + 2 <= frame)
                .expect("steady state must never exhaust the ring");
            if let Some(prev) = prev_span {
                for k in 0..3 {
                    let cur_slot = (start + k) % 8;
                    for p in 0..3 {
                        assert_ne!(cur_slot, (prev + p) % 8);
                    }
                }
            }
            ring.submitted(frame, ring_sig(frame));
            ring.released(frame);
            assert!(ring.live.len() <= 2);
            prev_span = Some(start);
        }
    }

    #[test]
    fn ring_refuses_in_flight_submit_even_for_recycled_handle_until_done() {
        let mut ring = PostbuildRing::default();
        assert_eq!(ring.acquire(1, 8, 8, |_| false), Some(0));
        ring.submitted(1, ring_sig(5));
        ring.released(1);
        assert_eq!(ring.acquire(2, 1, 8, |s| s.1 <= 4), None);
        assert_eq!(ring.acquire(1, 1, 8, |s| s.1 <= 4), None);
        assert_eq!(ring.acquire(1, 3, 8, |s| s.1 <= 5), Some(8));
        assert_eq!(ring.live.len(), 1);
        ring.submitted(1, ring_sig(6));
        assert_eq!(ring.acquire(2, 8, 8, |s| s.1 <= 5), None);
        ring.released(1);
        assert_eq!(ring.acquire(2, 8, 8, |s| s.1 <= 6), Some(11));
        assert!(ring.revoked.is_empty());
    }

    #[test]
    fn ring_revokes_parked_finished_recordings_instead_of_running_dry() {
        let mut ring = PostbuildRing::default();
        for cmd in 1u64..=4 {
            assert_eq!(ring.acquire(cmd, 2, 8, |_| false), Some((cmd - 1) * 2));
            ring.submitted(cmd, ring_sig(cmd));
        }
        assert_eq!(ring.acquire(9, 2, 8, |s| s.1 <= 4), Some(8));
        assert_eq!(ring.revoked, HashSet::from([1, 2, 3, 4]));
        assert!(ring.live.iter().all(|u| u.cmd == 9));
        for frame in 10u64..200 {
            ring.submitted(frame - 1, ring_sig(frame));
            let start = ring
                .acquire(frame, 3, 8, |s| s.1 < frame)
                .expect("finished parked lists must never exhaust the ring");
            assert!(ring.live.iter().filter(|u| u.cmd != frame).all(|u| u.done_at.is_some()));
            assert!(start + 3 <= ring.cursor);
        }
        assert_eq!(ring.resubmit(150), Err(()));
        ring.released(150);
        assert!(!ring.revoked.contains(&150));
        assert_eq!(ring.resubmit(150), Ok(None));
    }

    #[test]
    fn ring_never_revokes_recording_or_in_flight_spans() {
        let mut ring = PostbuildRing::default();
        assert_eq!(ring.acquire(1, 4, 8, |_| false), Some(0));
        assert_eq!(ring.acquire(2, 4, 8, |_| false), Some(4));
        ring.submitted(2, ring_sig(5));
        assert_eq!(ring.acquire(3, 1, 8, |s| s.1 <= 4), None);
        assert!(ring.revoked.is_empty());
        assert_eq!(ring.live.len(), 2);
        assert_eq!(ring.acquire(3, 1, 8, |s| s.1 <= 5), Some(12));
        assert_eq!(ring.revoked, HashSet::from([2]));
        assert!(ring.live.iter().any(|u| u.cmd == 1 && u.held && u.done_at.is_none()));
    }

    #[test]
    fn ring_keeps_a_finished_resubmittable_recording_while_there_is_room() {
        let mut ring = PostbuildRing::default();
        assert_eq!(ring.acquire(1, 4, 8, |_| false), Some(0));
        ring.submitted(1, ring_sig(1));
        assert_eq!(ring.acquire(2, 2, 8, |_| true), Some(4));
        assert!(ring.revoked.is_empty());
        assert_eq!(ring.resubmit(1), Ok(Some(ring_sig(1))));
        assert!(ring.live.iter().filter(|u| u.cmd == 1).all(|u| u.held && u.done_at.is_none()));
        assert_eq!(ring.acquire(3, 4, 8, |_| true), None);
        assert!(ring.revoked.is_empty(), "an admitted resubmit is never revoked before its submit lands");
        ring.submitted(1, ring_sig(2));
        assert_eq!(ring.acquire(3, 4, 8, |s| s.1 <= 1), None);
        assert!(ring.revoked.is_empty());
        assert_eq!(ring.acquire(3, 4, 8, |s| s.1 <= 2), Some(6));
        assert_eq!(ring.revoked, HashSet::from([1]));
        assert_eq!(ring.resubmit(1), Err(()));
    }

    #[test]
    fn ring_aborted_resubmit_restores_the_previous_signal_so_pressure_can_revoke() {
        let mut pinned = PostbuildRing::default();
        assert_eq!(pinned.acquire(1, 4, 8, |_| false), Some(0));
        pinned.submitted(1, ring_sig(1));
        assert_eq!(pinned.resubmit(1), Ok(Some(ring_sig(1))));
        assert_eq!(pinned.acquire(2, 8, 8, |_| true), None, "an admitted resubmit left unrolled pins its slots");
        assert!(pinned.revoked.is_empty());

        let mut ring = PostbuildRing::default();
        assert_eq!(ring.acquire(1, 4, 8, |_| false), Some(0));
        ring.submitted(1, ring_sig(1));
        let prev = ring.resubmit(1).expect("not revoked").expect("submitted before");
        ring.abort_resubmit(1, prev);
        assert!(ring.live.iter().filter(|u| u.cmd == 1).all(|u| u.held && u.done_at == Some(ring_sig(1))));
        assert_eq!(ring.acquire(2, 8, 8, |s| s.1 <= 1), Some(4));
        assert_eq!(ring.revoked, HashSet::from([1]));
        assert_eq!(ring.resubmit(1), Err(()));
    }

    #[test]
    fn ring_aborted_resubmit_still_protects_slots_until_the_previous_signal_is_done() {
        let mut ring = PostbuildRing::default();
        assert_eq!(ring.acquire(1, 4, 8, |_| false), Some(0));
        ring.submitted(1, ring_sig(5));
        let prev = ring.resubmit(1).expect("not revoked").expect("submitted before");
        ring.abort_resubmit(1, prev);
        assert_eq!(ring.acquire(2, 8, 8, |s| s.1 <= 4), None);
        assert!(ring.revoked.is_empty());
        assert!(ring.live.iter().any(|u| u.cmd == 1 && u.held && u.done_at == Some(ring_sig(5))));
        assert_eq!(ring.acquire(2, 8, 8, |s| s.1 <= 5), Some(4));
        assert_eq!(ring.revoked, HashSet::from([1]));
    }

    #[test]
    fn ring_abort_resubmit_leaves_first_submits_and_released_recordings_alone() {
        let mut ring = PostbuildRing::default();
        assert_eq!(ring.acquire(1, 2, 8, |_| false), Some(0));
        assert_eq!(ring.resubmit(1), Ok(None), "a first submit has no signal to restore");
        assert_eq!(ring.acquire(2, 2, 8, |_| false), Some(2));
        ring.submitted(2, ring_sig(3));
        let prev = ring.resubmit(2).expect("not revoked").expect("submitted before");
        ring.submitted(2, ring_sig(4));
        ring.abort_resubmit(2, prev);
        assert!(ring.live.iter().filter(|u| u.cmd == 2).all(|u| u.done_at == Some(ring_sig(4))));
        ring.released(2);
        ring.abort_resubmit(2, prev);
        assert!(ring.live.iter().filter(|u| u.cmd == 2).all(|u| !u.held && u.done_at == Some(ring_sig(4))));
        assert!(ring.live.iter().any(|u| u.cmd == 1 && u.held && u.done_at.is_none()));
    }

    #[test]
    fn ring_released_without_submit_is_reusable_immediately() {
        let mut ring = PostbuildRing::default();
        assert_eq!(ring.acquire(1, 8, 8, |_| false), Some(0));
        assert_eq!(ring.acquire(2, 1, 8, |_| false), None);
        ring.released(1);
        assert!(ring.live.is_empty());
        assert_eq!(ring.acquire(2, 8, 8, |_| false), Some(8));
    }

    #[test]
    fn ring_recycled_handle_does_not_merge_into_released_use() {
        let mut ring = PostbuildRing::default();
        assert_eq!(ring.acquire(1, 4, 8, |_| false), Some(0));
        ring.submitted(1, ring_sig(1));
        ring.released(1);
        assert_eq!(ring.acquire(1, 2, 8, |_| false), Some(4));
        assert_eq!(ring.live.len(), 2);
        assert_eq!(ring.acquire(2, 4, 8, |s| s.1 <= 1), Some(6));
        assert_eq!(ring.live.len(), 2);
        assert_eq!(ring.acquire(3, 3, 8, |_| true), None);
        assert_eq!(ring.acquire(3, 2, 8, |_| true), Some(10));
    }

    #[test]
    fn ring_skips_held_unsubmitted_use_across_many_cycles() {
        let mut ring = PostbuildRing::default();
        assert_eq!(ring.acquire(1, 2, 8, |_| false), Some(0));
        for i in 1u64..=1000 {
            let cmd = 10 + i;
            let start = ring
                .acquire(cmd, 3, 8, |s| s.1 + 1 < i)
                .expect("held unsubmitted use must be skipped cleanly");
            for k in 0..3 {
                assert!((start + k) % 8 >= 2);
            }
            ring.submitted(cmd, ring_sig(i));
            ring.released(cmd);
        }
        assert!(ring.live.iter().any(|u| u.cmd == 1 && u.held && u.done_at.is_none()));
    }

    #[test]
    fn ring_returns_none_only_when_no_contiguous_span_fits() {
        let mut ring = PostbuildRing::default();
        assert_eq!(ring.acquire(1, 2, 8, |_| false), Some(0));
        assert_eq!(ring.acquire(99, 2, 8, |_| false), Some(2));
        ring.released(99);
        assert_eq!(ring.acquire(2, 2, 8, |_| false), Some(4));
        ring.submitted(2, ring_sig(1));
        ring.released(2);
        assert_eq!(ring.acquire(3, 3, 8, |_| false), None);
        assert_eq!(ring.cursor, 6);
        assert_eq!(ring.acquire(3, 2, 8, |_| false), Some(6));
        assert_eq!(ring.acquire(4, 2, 8, |_| false), Some(10));
        assert_eq!(ring.acquire(5, 1, 8, |_| false), None);
        assert_eq!(ring.acquire(5, 2, 8, |s| s.1 <= 1), Some(12));
    }

    #[test]
    fn ring_blocks_only_the_slots_a_request_would_lap() {
        let mut ring = PostbuildRing::default();
        assert_eq!(ring.acquire(1, 4, 8, |_| false), Some(0));
        assert_eq!(ring.acquire(2, 4, 8, |_| false), Some(4));
        assert_eq!(ring.acquire(3, 4, 8, |_| false), None);
        assert_eq!(ring.acquire(2, 4, 8, |_| false), Some(12));
        assert_eq!(ring.acquire(1, 4, 8, |_| false), Some(16));
        assert_eq!(ring.acquire(3, 1, 8, |_| false), None);
    }

    #[test]
    fn ring_batch_larger_than_the_ring_needs_the_ring_to_itself() {
        let mut ring = PostbuildRing::default();
        assert_eq!(ring.acquire(1, 2, 8, |_| false), Some(0));
        assert_eq!(ring.acquire(2, 20, 8, |_| false), None);
        assert_eq!(ring.acquire(1, 20, 8, |_| false), Some(2));
    }

    #[test]
    fn ring_slot_stays_continuous_across_the_u32_boundary() {
        let mut ring = PostbuildRing::default();
        ring.cursor = u64::from(u32::MAX) - 1;
        let start = ring.acquire(1, 4, POSTBUILD_RING_SLOTS, |_| false).unwrap();
        assert_eq!(start, u64::from(u32::MAX) - 1);
        assert_eq!(ring.cursor, u64::from(u32::MAX) + 3);
        assert_eq!((start % u64::from(POSTBUILD_RING_SLOTS)) as u32, POSTBUILD_RING_SLOTS - 2);
    }

    #[test]
    fn update_downgrade_is_counted_and_must_fit_the_source_sized_dst() {
        assert_eq!(judge_full_build(false, 0, || unreachable!()), Ok(false));
        assert_eq!(judge_full_build(true, 4096, || 4096), Ok(true));
        assert_eq!(judge_full_build(true, 4096, || 4097), Err(RtFault::BuildDstTooSmall));
        assert_eq!(judge_full_build(true, 0, || 1), Err(RtFault::BuildDstTooSmall));
    }

    #[test]
    fn update_needs_a_built_updatable_source_of_the_same_shape() {
        let base = vec![sample_sig(3), sample_sig(4)];
        let src = entry(true, AccelStructLevel::BottomLevel, Some(base.clone()));
        assert!(update_compatible(&src, BLAS, &base));
        assert!(!update_compatible(&entry(false, AccelStructLevel::BottomLevel, Some(base.clone())), BLAS, &base));
        assert!(!update_compatible(&entry(true, AccelStructLevel::BottomLevel, None), BLAS, &base));
        assert!(!update_compatible(&src, BLAS, &[sample_sig(3)]));

        let mut diff_flags = base.clone();
        diff_flags[0].flags = 0;
        assert!(!update_compatible(&src, BLAS, &diff_flags));

        let mut diff_vfmt = base.clone();
        diff_vfmt[0].vertex_format = DxgiFormat::R16G16B16A16_FLOAT;
        assert!(!update_compatible(&src, BLAS, &diff_vfmt));

        let mut diff_itype = base.clone();
        diff_itype[0].index_format = DxgiFormat::R32_UINT;
        assert!(!update_compatible(&src, BLAS, &diff_itype));

        let mut diff_tf = base.clone();
        diff_tf[0].has_transform = true;
        assert!(!update_compatible(&src, BLAS, &diff_tf));

        let mut diff_prims = base.clone();
        diff_prims[1].prim_count = 5;
        assert!(!update_compatible(&src, BLAS, &diff_prims));

        let mut diff_max_vertex = base.clone();
        diff_max_vertex[0].max_vertex += 1;
        assert!(!update_compatible(&src, BLAS, &diff_max_vertex));

        let tlas = vk::AccelerationStructureTypeKHR::TOP_LEVEL;
        assert!(!update_compatible(&src, tlas, &base));
        let tlas_src = entry(true, AccelStructLevel::TopLevel, None);
        assert!(!update_compatible(&tlas_src, tlas, &[]));
        let tlas_with_sigs = entry(true, AccelStructLevel::TopLevel, Some(vec![]));
        assert!(!update_compatible(&tlas_with_sigs, tlas, &[]));

        let mut frozen = entry(true, AccelStructLevel::BottomLevel, Some(vec![sample_sig(3)]));
        frozen.build_flags = vk::BuildAccelerationStructureFlagsKHR::empty();
        assert!(!update_compatible(&frozen, BLAS, &[sample_sig(3)]));

        let g_a = RtTriangleGeometry {
            transform_va: 0x1000,
            index_format: DxgiFormat::R16_UINT,
            vertex_format: DxgiFormat::R32G32B32_FLOAT,
            index_count: 9,
            vertex_count: 6,
            index_buffer_va: 0x2000,
            vertex_buffer_va: 0x3000,
            vertex_stride: 12,
            flags: 1,
        };
        let g_b = RtTriangleGeometry {
            transform_va: 0x9000,
            index_buffer_va: 0xA000,
            vertex_buffer_va: 0xB000,
            vertex_stride: 24,
            ..g_a
        };
        let g_diff_verts = RtTriangleGeometry {
            vertex_count: 8,
            ..g_a
        };
        let built_a = build_inputs(&AccelStructInputs::BottomLevel { geometries: vec![g_a] }, Some(0xF000)).unwrap();
        let built_b = build_inputs(&AccelStructInputs::BottomLevel { geometries: vec![g_b] }, Some(0xF000)).unwrap();
        let built_diff_verts = build_inputs(&AccelStructInputs::BottomLevel { geometries: vec![g_diff_verts] }, Some(0xF000)).unwrap();
        let src_a = entry(true, AccelStructLevel::BottomLevel, Some(built_a.sigs().to_vec()));
        assert!(update_compatible(&src_a, BLAS, built_b.sigs()));
        assert!(!update_compatible(&src_a, BLAS, built_diff_verts.sigs()));
    }

    #[test]
    fn empty_triangle_geometry_uses_fallback_va_for_recording_and_zero_for_prebuild() {
        let empty_indexed = RtTriangleGeometry {
            transform_va: 0,
            index_format: DxgiFormat::R16_UINT,
            vertex_format: DxgiFormat::R32G32B32_FLOAT,
            index_count: 2,
            vertex_count: 5,
            index_buffer_va: 0,
            vertex_buffer_va: 0,
            vertex_stride: 0,
            flags: 1,
        };
        let inputs = AccelStructInputs::BottomLevel {
            geometries: vec![empty_indexed],
        };

        let prebuild = build_inputs(&inputs, None).expect("prebuild allows zero addresses");
        let pre_tri = unsafe { prebuild.geoms()[0].geometry.triangles };
        assert_eq!(unsafe { pre_tri.vertex_data.device_address }, 0);
        assert_eq!(pre_tri.vertex_stride, 16);
        assert_eq!(pre_tri.max_vertex, 0);
        assert_eq!(pre_tri.index_type, vk::IndexType::NONE_KHR);
        assert_eq!(unsafe { pre_tri.index_data.device_address }, 0);
        assert_eq!(prebuild.ranges()[0].primitive_count, 0);

        let recorded = build_inputs(&inputs, Some(0x8000)).expect("record substitutes fallback VA");
        let rec_tri = unsafe { recorded.geoms()[0].geometry.triangles };
        assert_eq!(unsafe { rec_tri.vertex_data.device_address }, 0x8000);
        assert_eq!(rec_tri.vertex_stride, 16);
        assert_eq!(rec_tri.max_vertex, 0);
        assert_eq!(rec_tri.index_type, vk::IndexType::NONE_KHR);
        assert_eq!(unsafe { rec_tri.index_data.device_address }, 0);
        assert_eq!(recorded.ranges()[0].primitive_count, 0);
        assert_eq!(recorded.sigs(), prebuild.sigs());

        assert!(matches!(build_inputs(&inputs, Some(0)), Err(RtFault::InvalidBuildInput)));

        let empty_null_ib_only = RtTriangleGeometry {
            vertex_buffer_va: 0x1000,
            vertex_stride: 12,
            ..empty_indexed
        };
        let rec_null_ib = build_inputs(
            &AccelStructInputs::BottomLevel { geometries: vec![empty_null_ib_only] },
            Some(0x8000),
        )
        .unwrap();
        let tri_null_ib = unsafe { rec_null_ib.geoms()[0].geometry.triangles };
        assert_eq!(unsafe { tri_null_ib.vertex_data.device_address }, 0x1000);
        assert_eq!(tri_null_ib.index_type, vk::IndexType::NONE_KHR);
        assert_eq!(unsafe { tri_null_ib.index_data.device_address }, 0);
        assert_eq!(rec_null_ib.sigs(), prebuild.sigs());

        let empty_null_vb_only = RtTriangleGeometry {
            index_buffer_va: 0x2000,
            ..empty_indexed
        };
        let rec_null_vb = build_inputs(
            &AccelStructInputs::BottomLevel { geometries: vec![empty_null_vb_only] },
            Some(0x8000),
        )
        .unwrap();
        let tri_null_vb = unsafe { rec_null_vb.geoms()[0].geometry.triangles };
        assert_eq!(unsafe { tri_null_vb.vertex_data.device_address }, 0x8000);
        assert_eq!(tri_null_vb.max_vertex, 0);
        assert_eq!(tri_null_vb.index_type, vk::IndexType::NONE_KHR);
        assert_eq!(unsafe { tri_null_vb.index_data.device_address }, 0);
        assert_eq!(rec_null_vb.sigs(), prebuild.sigs());
    }

    #[test]
    fn validate_build_inputs_rejects_null_nonempty_buffers_and_accepts_empty_or_valid() {
        let valid_indexed = RtTriangleGeometry {
            transform_va: 0,
            index_format: DxgiFormat::R16_UINT,
            vertex_format: DxgiFormat::R32G32B32_FLOAT,
            index_count: 3,
            vertex_count: 3,
            index_buffer_va: 0x2000,
            vertex_buffer_va: 0x1000,
            vertex_stride: 12,
            flags: 0,
        };
        assert_eq!(validate_build_inputs(&AccelStructInputs::BottomLevel { geometries: vec![valid_indexed] }), Ok(()));
        assert_eq!(validate_build_inputs(&AccelStructInputs::BottomLevel { geometries: vec![] }), Ok(()));
        assert_eq!(
            validate_build_inputs(&AccelStructInputs::BottomLevel {
                geometries: vec![RtTriangleGeometry { vertex_buffer_va: 0, ..valid_indexed }],
            }),
            Err(RtFault::InvalidBuildInput)
        );
        assert_eq!(
            validate_build_inputs(&AccelStructInputs::BottomLevel {
                geometries: vec![RtTriangleGeometry { index_buffer_va: 0, ..valid_indexed }],
            }),
            Err(RtFault::InvalidBuildInput)
        );
        assert_eq!(
            validate_build_inputs(&AccelStructInputs::BottomLevel {
                geometries: vec![RtTriangleGeometry { vertex_count: 0, ..valid_indexed }],
            }),
            Err(RtFault::InvalidBuildInput)
        );
        assert_eq!(
            validate_build_inputs(&AccelStructInputs::BottomLevel {
                geometries: vec![RtTriangleGeometry { index_format: DxgiFormat::R8_UINT, ..valid_indexed }],
            }),
            Err(RtFault::InvalidBuildInput)
        );
        assert_eq!(
            validate_build_inputs(&AccelStructInputs::BottomLevel {
                geometries: vec![RtTriangleGeometry { index_count: 2, index_buffer_va: 0, vertex_buffer_va: 0, vertex_count: 0, ..valid_indexed }],
            }),
            Ok(())
        );
        assert_eq!(
            validate_build_inputs(&AccelStructInputs::TopLevel { num_instances: 0, instance_descs_va: 0 }),
            Ok(())
        );
        assert_eq!(
            validate_build_inputs(&AccelStructInputs::TopLevel { num_instances: 4, instance_descs_va: 0x4000 }),
            Ok(())
        );
        assert_eq!(
            validate_build_inputs(&AccelStructInputs::TopLevel { num_instances: 4, instance_descs_va: 0 }),
            Err(RtFault::InvalidBuildInput)
        );
    }

    #[test]
    fn faults_are_counted_per_class_by_the_amount_noted() {
        assert_eq!(RtFault::ALL.len(), 15);
        assert!(RtFault::ALL.iter().enumerate().all(|(i, f)| *f as usize == i));
        let before = rt_faults();
        note_fault(RtFault::UnknownBuildDst);
        note_faults(RtFault::NotCompactable, 3);
        let after = rt_faults();
        assert!(after[RtFault::UnknownBuildDst as usize] > before[RtFault::UnknownBuildDst as usize]);
        assert!(after[RtFault::NotCompactable as usize] >= before[RtFault::NotCompactable as usize] + 3);
    }

    #[test]
    fn query_chunks_cover_every_valid_entry_within_the_production_ring() {
        assert_eq!((1u64 << 32) % u64::from(POSTBUILD_RING_SLOTS), 0);
        let n = POSTBUILD_RING_SLOTS as usize * 2 + 5;
        let mut valid = vec![true; n];
        valid[100] = false;
        let chunks = plan_query_chunks(&valid, POSTBUILD_RING_SLOTS - 10, POSTBUILD_RING_SLOTS);
        let covered: usize = chunks.iter().map(|c| c.len as usize).sum();
        assert_eq!(covered, n - 1);
        let in_ring = |c: &QueryChunk| c.len > 0 && c.slot + c.len <= POSTBUILD_RING_SLOTS;
        assert!(chunks.iter().all(in_ring));
        assert_eq!(chunks.iter().filter(|c| c.new_cycle).count(), 2);
    }

    #[test]
    fn build_flags_prefer_fast_trace_without_violating_vuid_03796() {
        let tlas = vk::AccelerationStructureTypeKHR::TOP_LEVEL;
        let fast_trace = vk::BuildAccelerationStructureFlagsKHR::PREFER_FAST_TRACE;
        let fast_build = vk::BuildAccelerationStructureFlagsKHR::PREFER_FAST_BUILD;
        let allow_update = vk::BuildAccelerationStructureFlagsKHR::ALLOW_UPDATE;
        let allow_compact = vk::BuildAccelerationStructureFlagsKHR::ALLOW_COMPACTION;
        let low_mem = vk::BuildAccelerationStructureFlagsKHR::LOW_MEMORY;
        let allow_data = vk::BuildAccelerationStructureFlagsKHR::ALLOW_DATA_ACCESS;

        assert_eq!(translate_build_flags(0, BLAS, false), fast_trace);
        assert_eq!(translate_build_flags(0, tlas, false), fast_trace);
        assert_eq!(
            translate_build_flags(AccelStructBuildFlags::ALLOW_COMPACTION.0, BLAS, false),
            allow_compact | fast_trace
        );
        assert_eq!(
            translate_build_flags(AccelStructBuildFlags::ALLOW_UPDATE.0, BLAS, false),
            allow_update | fast_trace
        );
        assert_eq!(
            translate_build_flags(AccelStructBuildFlags::MINIMIZE_MEMORY.0, tlas, false),
            low_mem
        );
        assert_eq!(
            translate_build_flags(AccelStructBuildFlags::MINIMIZE_MEMORY.0, BLAS, false),
            low_mem
        );
        assert_eq!(
            translate_build_flags(
                AccelStructBuildFlags::MINIMIZE_MEMORY.0 | AccelStructBuildFlags::PREFER_FAST_TRACE.0,
                BLAS,
                false,
            ),
            low_mem | fast_trace
        );

        assert_eq!(
            translate_build_flags(AccelStructBuildFlags::PREFER_FAST_BUILD.0, BLAS, false),
            fast_build
        );
        assert_eq!(
            translate_build_flags(
                AccelStructBuildFlags::PREFER_FAST_BUILD.0 | AccelStructBuildFlags::ALLOW_UPDATE.0,
                BLAS,
                false,
            ),
            allow_update | fast_build
        );
        assert_eq!(
            translate_build_flags(AccelStructBuildFlags::PREFER_FAST_BUILD.0, tlas, false),
            fast_build
        );
        assert_eq!(
            translate_build_flags(
                AccelStructBuildFlags::PREFER_FAST_TRACE.0 | AccelStructBuildFlags::PREFER_FAST_BUILD.0,
                tlas,
                false,
            ),
            fast_trace
        );
        assert_eq!(
            translate_build_flags(
                AccelStructBuildFlags::PREFER_FAST_TRACE.0
                    | AccelStructBuildFlags::PREFER_FAST_BUILD.0
                    | AccelStructBuildFlags::ALLOW_UPDATE.0,
                BLAS,
                false,
            ),
            allow_update | fast_trace
        );

        for raw in 0u32..64 {
            for ty in [BLAS, tlas] {
                for pos_fetch in [false, true] {
                    let translated = translate_build_flags(raw, ty, pos_fetch);
                    assert!(
                        !(translated.contains(fast_trace) && translated.contains(fast_build)),
                        "VUID-03796 violated for flags={raw:#x} ty={ty:?} pos_fetch={pos_fetch}"
                    );
                    let explicit_pref = (raw
                        & (AccelStructBuildFlags::PREFER_FAST_TRACE.0
                            | AccelStructBuildFlags::PREFER_FAST_BUILD.0))
                        != 0;
                    let minimize_only = (raw & AccelStructBuildFlags::MINIMIZE_MEMORY.0) != 0 && !explicit_pref;
                    if minimize_only {
                        assert!(
                            translated.contains(low_mem)
                                && !translated.contains(fast_trace)
                                && !translated.contains(fast_build),
                            "expected LOW_MEMORY without forced trace/build preference for flags={raw:#x} ty={ty:?} pos_fetch={pos_fetch}"
                        );
                    } else {
                        assert!(
                            translated.contains(fast_trace) ^ translated.contains(fast_build),
                            "expected exactly one preference bit for flags={raw:#x} ty={ty:?} pos_fetch={pos_fetch}"
                        );
                    }
                    assert_eq!(
                        translated.contains(allow_data),
                        ty == BLAS && pos_fetch,
                        "ALLOW_DATA_ACCESS mismatch for flags={raw:#x} ty={ty:?} pos_fetch={pos_fetch}"
                    );
                    assert_eq!(
                        translate_build_flags(raw & !AccelStructBuildFlags::PERFORM_UPDATE.0, ty, pos_fetch),
                        translated,
                        "prebuild and build flags must match for flags={raw:#x} ty={ty:?} pos_fetch={pos_fetch}"
                    );
                }
            }
        }
    }

    #[test]
    fn translate_build_flags_position_fetch_matrix_and_abi_exclusion() {
        let tlas = vk::AccelerationStructureTypeKHR::TOP_LEVEL;
        let generic = vk::AccelerationStructureTypeKHR::GENERIC;
        let allow_data = vk::BuildAccelerationStructureFlagsKHR::ALLOW_DATA_ACCESS;

        assert_eq!(vk_build_flags_to_abi(allow_data), AccelStructBuildFlags(0));

        for raw in 0u32..64 {
            for ty in [BLAS, tlas, generic] {
                let without = translate_build_flags(raw, ty, false);
                let with = translate_build_flags(raw, ty, true);
                assert!(!without.contains(allow_data), "ALLOW_DATA_ACCESS must stay off when rt_position_fetch=false");
                if ty == BLAS {
                    assert_eq!(with, without | allow_data, "BLAS with rt_position_fetch=true must add only ALLOW_DATA_ACCESS");
                } else {
                    assert_eq!(with, without, "non-BLAS ({ty:?}) must never set ALLOW_DATA_ACCESS");
                }
                assert_eq!(
                    vk_build_flags_to_abi(with),
                    vk_build_flags_to_abi(without),
                    "vk_build_flags_to_abi must exclude ALLOW_DATA_ACCESS for raw={raw:#x} ty={ty:?}"
                );
            }
        }

        let sigs = vec![sample_sig(3)];
        let mut updatable_with_data = entry(true, AccelStructLevel::BottomLevel, Some(sigs.clone()));
        updatable_with_data.build_flags =
            vk::BuildAccelerationStructureFlagsKHR::ALLOW_UPDATE | allow_data;
        assert!(update_compatible(&updatable_with_data, BLAS, &sigs));

        let mut data_only = entry(true, AccelStructLevel::BottomLevel, Some(sigs.clone()));
        data_only.build_flags = allow_data;
        assert!(!update_compatible(&data_only, BLAS, &sigs));

        let geo = RtTriangleGeometry {
            transform_va: 0,
            index_format: DxgiFormat::R16_UINT,
            vertex_format: DxgiFormat::R32G32B32_FLOAT,
            index_count: 9,
            vertex_count: 6,
            index_buffer_va: 0x2000,
            vertex_buffer_va: 0x1000,
            vertex_stride: 12,
            flags: 1,
        };
        let built_blas = build_inputs(&AccelStructInputs::BottomLevel { geometries: vec![geo] }, None).unwrap();
        let built_tlas = build_inputs(
            &AccelStructInputs::TopLevel { num_instances: 4, instance_descs_va: 0x4000 },
            None,
        )
        .unwrap();
        let dev_build = vk::AccelerationStructureBuildTypeKHR::DEVICE;
        let k_blas_off = BuildSizesKey::from_built(1, dev_build, &built_blas, translate_build_flags(0, BLAS, false));
        let k_blas_on = BuildSizesKey::from_built(1, dev_build, &built_blas, translate_build_flags(0, BLAS, true));
        assert_ne!(k_blas_off, k_blas_on, "build-size cache key must distinguish ALLOW_DATA_ACCESS on BLAS");

        let mut cache = BuildSizesCache::new(16);
        let s_off = CachedBuildSizes { acceleration_structure_size: 4096, update_scratch_size: 512, build_scratch_size: 1024 };
        let s_on = CachedBuildSizes { acceleration_structure_size: 6144, update_scratch_size: 768, build_scratch_size: 1536 };
        let mut misses = 0u64;
        assert_eq!(cache.get_or_insert_with(k_blas_off.clone(), || { misses += 1; s_off }), s_off);
        assert_eq!(cache.get_or_insert_with(k_blas_on.clone(), || { misses += 1; s_on }), s_on);
        assert_eq!(cache.get_or_insert_with(k_blas_off, || { misses += 1; s_on }), s_off);
        assert_eq!(cache.get_or_insert_with(k_blas_on, || { misses += 1; s_off }), s_on);
        assert_eq!(misses, 2);

        let k_tlas_off = BuildSizesKey::from_built(1, dev_build, &built_tlas, translate_build_flags(0, tlas, false));
        let k_tlas_on = BuildSizesKey::from_built(1, dev_build, &built_tlas, translate_build_flags(0, tlas, true));
        assert_eq!(k_tlas_off, k_tlas_on, "TLAS cache key must be unaffected by rt_position_fetch");
    }

    #[test]
    fn vulkan_and_host_signatures_agree_on_canonicalized_flags_and_formats() {
        let raw_geo = RtTriangleGeometry {
            transform_va: 0x1000,
            index_format: DxgiFormat::R16_UINT,
            vertex_format: DxgiFormat::R32G32B32A32_FLOAT,
            index_count: 9,
            vertex_count: 6,
            index_buffer_va: 0x2000,
            vertex_buffer_va: 0x3000,
            vertex_stride: 16,
            flags: 1 | 0x80,
        };
        let canon_geo = RtTriangleGeometry {
            transform_va: 0x9000,
            index_format: DxgiFormat::R16_UINT,
            vertex_format: DxgiFormat::R32G32B32_FLOAT,
            index_count: 9,
            vertex_count: 6,
            index_buffer_va: 0xA000,
            vertex_buffer_va: 0xB000,
            vertex_stride: 12,
            flags: 1,
        };
        let raw_inputs = AccelStructInputs::BottomLevel { geometries: vec![raw_geo] };
        let canon_inputs = AccelStructInputs::BottomLevel { geometries: vec![canon_geo] };
        let vk_raw = build_inputs(&raw_inputs, Some(0xF000)).unwrap();
        let vk_canon = build_inputs(&canon_inputs, Some(0xF000)).unwrap();
        let abi_raw = vesuvite_gpu_abi::blas_geom_sigs(&raw_inputs).unwrap();
        let abi_canon = vesuvite_gpu_abi::blas_geom_sigs(&canon_inputs).unwrap();

        assert_eq!(vk_raw.sigs(), abi_raw.as_slice());
        assert_eq!(vk_canon.sigs(), abi_canon.as_slice());
        assert_eq!(vk_raw.sigs(), vk_canon.sigs());
        let tri = unsafe { vk_raw.geoms()[0].geometry.triangles };
        assert_eq!(tri.vertex_format, vk::Format::R32G32B32_SFLOAT);
        assert_eq!(vk_raw.geoms()[0].flags, vk::GeometryFlagsKHR::OPAQUE);

        let src = entry(true, AccelStructLevel::BottomLevel, Some(abi_raw));
        assert!(update_compatible(&src, BLAS, vk_canon.sigs()));
        assert_eq!(
            recorded_outcome(8192, vk::BuildAccelerationStructureModeKHR::BUILD),
            AccelBuildOutcome { size: 8192, is_update: false }
        );
        assert_eq!(
            recorded_outcome(4096, vk::BuildAccelerationStructureModeKHR::UPDATE),
            AccelBuildOutcome { size: 4096, is_update: true }
        );
    }

    #[test]
    fn build_sizes_cache_distinguishes_equal_count_blas_with_different_sigs() {
        let base_geo = RtTriangleGeometry {
            transform_va: 0,
            index_format: DxgiFormat::R16_UINT,
            vertex_format: DxgiFormat::R32G32B32_FLOAT,
            index_count: 36,
            vertex_count: 24,
            index_buffer_va: 0x2000,
            vertex_buffer_va: 0x1000,
            vertex_stride: 12,
            flags: 1,
        };
        let variants = [
            base_geo,
            RtTriangleGeometry {
                vertex_format: DxgiFormat::R16G16B16A16_FLOAT,
                ..base_geo
            },
            RtTriangleGeometry {
                index_format: DxgiFormat::R32_UINT,
                ..base_geo
            },
            RtTriangleGeometry {
                flags: 0,
                ..base_geo
            },
            RtTriangleGeometry {
                transform_va: 0x4000,
                ..base_geo
            },
            RtTriangleGeometry {
                vertex_count: 48,
                ..base_geo
            },
        ];
        let flags = vk::BuildAccelerationStructureFlagsKHR::PREFER_FAST_TRACE;
        let build_ty = vk::AccelerationStructureBuildTypeKHR::DEVICE;
        let mut cache = BuildSizesCache::new(64);
        let mut keys = Vec::new();
        let mut misses = 0u64;
        for (i, geo) in variants.iter().enumerate() {
            let built = build_inputs(&AccelStructInputs::BottomLevel { geometries: vec![*geo] }, None).unwrap();
            assert_eq!(built.counts(), &[12]);
            let key = BuildSizesKey::from_built(1, build_ty, &built, flags);
            let expected = CachedBuildSizes {
                acceleration_structure_size: 4096 + i as u64 * 256,
                update_scratch_size: 1024,
                build_scratch_size: 2048 + i as u64 * 128,
            };
            let got = cache.get_or_insert_with(key.clone(), || {
                misses += 1;
                expected
            });
            assert_eq!(got, expected);
            keys.push(key);
        }
        assert_eq!(misses, variants.len() as u64);
        for i in 0..keys.len() {
            for j in (i + 1)..keys.len() {
                assert_ne!(keys[i], keys[j], "variant {i} and {j} must not collide");
            }
        }
        let ab = build_inputs(
            &AccelStructInputs::BottomLevel { geometries: vec![variants[0], variants[1]] },
            None,
        )
        .unwrap();
        let ba = build_inputs(
            &AccelStructInputs::BottomLevel { geometries: vec![variants[1], variants[0]] },
            None,
        )
        .unwrap();
        assert_ne!(
            BuildSizesKey::from_built(1, build_ty, &ab, flags),
            BuildSizesKey::from_built(1, build_ty, &ba, flags),
            "ordered BlasGeomSig must distinguish reordered geometries"
        );
    }

    #[test]
    fn build_sizes_cache_distinguishes_tlas_instance_counts() {
        let flags = vk::BuildAccelerationStructureFlagsKHR::PREFER_FAST_TRACE;
        let build_ty = vk::AccelerationStructureBuildTypeKHR::DEVICE;
        let tlas_1 = build_inputs(
            &AccelStructInputs::TopLevel {
                num_instances: 1,
                instance_descs_va: 0x1000,
            },
            None,
        )
        .unwrap();
        let tlas_1_alt_va = build_inputs(
            &AccelStructInputs::TopLevel {
                num_instances: 1,
                instance_descs_va: 0x9000,
            },
            None,
        )
        .unwrap();
        let tlas_1024 = build_inputs(
            &AccelStructInputs::TopLevel {
                num_instances: 1024,
                instance_descs_va: 0x1000,
            },
            None,
        )
        .unwrap();
        let k1 = BuildSizesKey::from_built(1, build_ty, &tlas_1, flags);
        let k1_alt = BuildSizesKey::from_built(1, build_ty, &tlas_1_alt_va, flags);
        let k1024 = BuildSizesKey::from_built(1, build_ty, &tlas_1024, flags);
        assert_eq!(k1, k1_alt);
        assert_ne!(k1, k1024);

        let mut cache = BuildSizesCache::new(64);
        let mut misses = 0u64;
        let s1 = CachedBuildSizes {
            acceleration_structure_size: 2048,
            update_scratch_size: 512,
            build_scratch_size: 1024,
        };
        let s1024 = CachedBuildSizes {
            acceleration_structure_size: 262_144,
            update_scratch_size: 32_768,
            build_scratch_size: 65_536,
        };
        assert_eq!(cache.get_or_insert_with(k1, || { misses += 1; s1 }), s1);
        assert_eq!(cache.get_or_insert_with(k1024, || { misses += 1; s1024 }), s1024);
        assert_eq!(cache.get_or_insert_with(k1_alt, || { misses += 1; s1024 }), s1);
        assert_eq!(misses, 2);
    }

    #[test]
    fn build_sizes_cache_distinguishes_device_type_flags_and_handles_heap_geoms() {
        let geo = RtTriangleGeometry {
            transform_va: 0x1000,
            index_format: DxgiFormat::R16_UINT,
            vertex_format: DxgiFormat::R32G32B32_FLOAT,
            index_count: 9,
            vertex_count: 6,
            index_buffer_va: 0x2000,
            vertex_buffer_va: 0x3000,
            vertex_stride: 12,
            flags: 1,
        };
        let same_shape_diff_va = RtTriangleGeometry {
            transform_va: 0x8000,
            index_buffer_va: 0x9000,
            vertex_buffer_va: 0xA000,
            vertex_stride: 24,
            ..geo
        };
        let built_a = build_inputs(&AccelStructInputs::BottomLevel { geometries: vec![geo] }, None).unwrap();
        let built_b = build_inputs(&AccelStructInputs::BottomLevel { geometries: vec![same_shape_diff_va] }, None).unwrap();
        let fast_trace = vk::BuildAccelerationStructureFlagsKHR::PREFER_FAST_TRACE;
        let fast_build = vk::BuildAccelerationStructureFlagsKHR::PREFER_FAST_BUILD;
        let dev_build = vk::AccelerationStructureBuildTypeKHR::DEVICE;
        let host_build = vk::AccelerationStructureBuildTypeKHR::HOST;

        let k_a = BuildSizesKey::from_built(10, dev_build, &built_a, fast_trace);
        let k_b = BuildSizesKey::from_built(10, dev_build, &built_b, fast_trace);
        assert_eq!(k_a, k_b);
        assert_ne!(k_a, BuildSizesKey::from_built(20, dev_build, &built_a, fast_trace));
        assert_ne!(k_a, BuildSizesKey::from_built(10, host_build, &built_a, fast_trace));
        assert_ne!(k_a, BuildSizesKey::from_built(10, dev_build, &built_a, fast_build));

        let heap_a = build_inputs(
            &AccelStructInputs::BottomLevel { geometries: vec![geo; INLINE_RT_GEOMS + 2] },
            None,
        )
        .unwrap();
        let heap_b = build_inputs(
            &AccelStructInputs::BottomLevel { geometries: vec![same_shape_diff_va; INLINE_RT_GEOMS + 2] },
            None,
        )
        .unwrap();
        assert_eq!(
            BuildSizesKey::from_built(10, dev_build, &heap_a, fast_trace),
            BuildSizesKey::from_built(10, dev_build, &heap_b, fast_trace),
        );
    }

    #[test]
    #[should_panic(expected = "AABB BLAS geometries are unsupported")]
    fn build_sizes_key_guards_against_aabb_geometry() {
        let mut geoms = [vk::AccelerationStructureGeometryKHR::default(); INLINE_RT_GEOMS];
        geoms[0] = vk::AccelerationStructureGeometryKHR::default()
            .geometry_type(vk::GeometryTypeKHR::AABBS);
        let built = BuiltInputs::Inline {
            ty: vk::AccelerationStructureTypeKHR::BOTTOM_LEVEL,
            len: 1,
            geoms,
            ranges: [vk::AccelerationStructureBuildRangeInfoKHR::default(); INLINE_RT_GEOMS],
            counts: [1, 0, 0, 0, 0, 0, 0, 0],
            sigs: [BlasGeomSig::default(); INLINE_RT_GEOMS],
        };
        let _ = BuildSizesKey::from_built(
            1,
            vk::AccelerationStructureBuildTypeKHR::DEVICE,
            &built,
            vk::BuildAccelerationStructureFlagsKHR::PREFER_FAST_TRACE,
        );
    }

    #[test]
    fn postbuild_post_barrier_narrows_only_for_proven_host_only_readback() {
        let (narrow_stage, narrow_access) = postbuild_post_barrier_dst(true);
        assert_eq!(narrow_stage, vk::PipelineStageFlags2::HOST);
        assert_eq!(narrow_access, vk::AccessFlags2::HOST_READ);

        let (wide_stage, wide_access) = postbuild_post_barrier_dst(false);
        assert_eq!(
            wide_stage,
            vk::PipelineStageFlags2::HOST | vk::PipelineStageFlags2::ALL_COMMANDS
        );
        assert_eq!(
            wide_access,
            vk::AccessFlags2::HOST_READ | vk::AccessFlags2::MEMORY_READ
        );

        let dummy_ptr = std::ptr::dangling_mut::<u8>();
        let mk_entry = |kind: Option<MemoryKind>, mapped: bool, flags: u32, sparse: bool| VkBufferEntry {
            buffer: vk::Buffer::null(),
            alloc: kind.map(|k| crate::memory::AllocToken {
                memory: vk::DeviceMemory::null(),
                offset: 0,
                size: 64,
                mapped: mapped.then_some(dummy_ptr),
                slab_id: None,
                dedicated: false,
                pool: vesuvite_gpu_abi::MemoryPool::RayTracing,
                kind: k,
            }),
            gpu_va: 0x1000,
            mapped: mapped.then_some(dummy_ptr),
            desc: vesuvite_gpu_abi::ResourceDesc {
                flags,
                ..vesuvite_gpu_abi::ResourceDesc::default()
            },
            vk_size: 64,
            pool: vesuvite_gpu_abi::MemoryPool::RayTracing,
            sparse,
        };

        assert!(is_host_only_compacted_size_dst(&mk_entry(
            Some(MemoryKind::ReadBack),
            true,
            0,
            false
        )));
        for non_readback in [
            MemoryKind::Card,
            MemoryKind::Upload,
            MemoryKind::Shared,
            MemoryKind::CardMapped,
            MemoryKind::UploadCard,
        ] {
            assert!(!is_host_only_compacted_size_dst(&mk_entry(
                Some(non_readback),
                true,
                0,
                false
            )));
        }
        assert!(!is_host_only_compacted_size_dst(&mk_entry(None, true, 0, false)));
        assert!(!is_host_only_compacted_size_dst(&mk_entry(
            Some(MemoryKind::ReadBack),
            false,
            0,
            false
        )));
        assert!(!is_host_only_compacted_size_dst(&mk_entry(
            Some(MemoryKind::ReadBack),
            true,
            1,
            false
        )));
        assert!(!is_host_only_compacted_size_dst(&mk_entry(
            Some(MemoryKind::ReadBack),
            true,
            0,
            true
        )));
    }
}
