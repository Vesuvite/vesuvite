use super::remap::{BlockRemap, PostRemap};
use crate::v2::contracts::{AccessProvenance, EntryFp32Mode, FloatContract, LoopCapGuard, Phase, V2Error, refuse};
use crate::v2::ir::{FxMap, FxSet, HostTexel, OriginKey, ScratchStoreKind, ValueId};
use vesuvite_gpu_abi::push_plan::StagePlan;

/// Dwords of the rendezvous vote ring: a 1-barrier vote clears the slot after its own while late lanes still read the one before.
pub const VOTE_RING_SLOTS: u32 = 4;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ChunkGeometry {
    pub guest_lanes: u32,
    pub host_lanes: u32,
    pub chunks: u32,
    pub workgroup_invocations: u32,
}

impl ChunkGeometry {
    pub const fn new(guest_lanes: u32, host_lanes: u32, workgroup_invocations: u32) -> Option<Self> {
        if workgroup_invocations == 0
            || !guest_lanes.is_power_of_two()
            || !host_lanes.is_power_of_two()
            || host_lanes > guest_lanes
            || guest_lanes > 64
            || host_lanes < 8
        {
            return None;
        }
        let chunks = guest_lanes / host_lanes;
        if !matches!(chunks, 1 | 2 | 4 | 8) {
            return None;
        }
        Some(Self { guest_lanes, host_lanes, chunks, workgroup_invocations })
    }

    pub const fn host_shift(self) -> u32 {
        self.host_lanes.trailing_zeros()
    }

    pub const fn guest_shift(self) -> u32 {
        self.guest_lanes.trailing_zeros()
    }

    pub const fn chunk_shift(self) -> u32 {
        self.chunks.trailing_zeros()
    }

    pub const fn chunk_mask(self) -> u32 {
        self.chunks - 1
    }

    pub const fn host_lane_mask(self) -> u32 {
        self.host_lanes - 1
    }

    pub const fn guest_lane_mask(self) -> u32 {
        self.guest_lanes - 1
    }

    pub const fn mask_words(self) -> u32 {
        let min_words = self.guest_lanes.div_ceil(32);
        if self.chunks > min_words { self.chunks } else { min_words }
    }

    pub const fn guest_waves(self) -> u32 {
        self.workgroup_invocations.div_ceil(self.guest_lanes)
    }

    pub const fn total_host_subgroups(self) -> u32 {
        self.workgroup_invocations.div_ceil(self.host_lanes)
    }

    pub const fn has_partial_last_wave(self) -> bool {
        self.workgroup_invocations % self.guest_lanes != 0
    }

    pub const fn active_guest_lanes(self, wave: u32) -> u32 {
        let start = wave.saturating_mul(self.guest_lanes);
        let rem = self.workgroup_invocations.saturating_sub(start);
        if rem > self.guest_lanes { self.guest_lanes } else { rem }
    }

    pub const fn participating_chunks(self, wave: u32) -> u32 {
        self.active_guest_lanes(wave).div_ceil(self.host_lanes)
    }

    pub const fn chunk_active_lanes(self, wave: u32, chunk: u32) -> u32 {
        let active = self.active_guest_lanes(wave);
        let start = chunk.saturating_mul(self.host_lanes);
        let rem = active.saturating_sub(start);
        if rem > self.host_lanes { self.host_lanes } else { rem }
    }

    pub const fn logical_index(self, subgroup_id: u32, subgroup_local_id: u32) -> u32 {
        (subgroup_id << self.host_shift()) | (subgroup_local_id & self.host_lane_mask())
    }

    pub const fn guest_wave_of(self, subgroup_id: u32) -> u32 {
        subgroup_id >> self.chunk_shift()
    }

    pub const fn chunk_of(self, subgroup_id: u32) -> u32 {
        subgroup_id & self.chunk_mask()
    }

    pub const fn guest_lane_of(self, subgroup_id: u32, subgroup_local_id: u32) -> u32 {
        (self.chunk_of(subgroup_id) << self.host_shift()) | (subgroup_local_id & self.host_lane_mask())
    }

    pub const fn target_chunk_and_lane(self, guest_lane: u32) -> (u32, u32) {
        let g = guest_lane & self.guest_lane_mask();
        (g >> self.host_shift(), g & self.host_lane_mask())
    }

    pub const fn lane_exists(self, subgroup_id: u32, subgroup_local_id: u32) -> bool {
        self.logical_index(subgroup_id, subgroup_local_id) < self.workgroup_invocations
    }

    pub const fn scratch_store_bytes(self, kind: ScratchStoreKind) -> u32 {
        let mw = self.mask_words();
        match kind {
            ScratchStoreKind::MaskWords { .. } => mw * 4,
            ScratchStoreKind::LaneScalar { dwords, .. } => 4 * dwords,
            ScratchStoreKind::FirstLane { dwords, .. } => (mw + self.chunks * dwords) * 4,
            ScratchStoreKind::Lanes { dwords, .. } => (mw + self.guest_lanes * dwords) * 4,
        }
    }

    pub const fn per_wave_bytes(self, slot_bytes: u32) -> Option<u32> {
        slot_bytes.checked_mul(2)
    }

    /// One word per invocation behind the slots, where a lane not elected to publish stores instead of branching.
    pub const fn private_bytes(self) -> Option<u32> {
        self.workgroup_invocations.checked_mul(4)
    }

    /// Both ping-pong slots of every guest wave, then the private words; nothing published needs neither.
    pub const fn total_scratch_bytes(self, slot_bytes: u32) -> Option<u32> {
        if slot_bytes == 0 {
            return Some(0);
        }
        let slots = match self.per_wave_bytes(slot_bytes) {
            Some(pw) => pw.checked_mul(self.guest_waves()),
            None => None,
        };
        match (slots, self.private_bytes()) {
            (Some(slots), Some(private)) => slots.checked_add(private),
            _ => None,
        }
    }

    /// First private dword of a scratch of `total_scratch_bytes` bytes.
    pub const fn private_word_base(self, total_bytes: u32) -> Option<u32> {
        match self.private_bytes() {
            Some(private) if total_bytes > private => Some((total_bytes - private) / 4),
            _ => None,
        }
    }
}

pub type ViewGroup = (OriginKey, Option<u32>);

#[allow(dead_code)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum DescRepr {
    Bda,
    Slot,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct DescFlags(u8);

#[allow(dead_code)]
impl DescFlags {
    pub const NONE: Self = Self(0);
    pub const UNIFORM_SLOT: Self = Self(1 << 0);
    pub const READ_ONLY: Self = Self(1 << 1);
    pub const IMMUTABLE_CBV: Self = Self(1 << 2);
    pub const SHIFT_ZERO: Self = Self(1 << 3);
    pub const ATOMIC64_IMG: Self = Self(1 << 4);

    pub const fn contains(self, other: Self) -> bool {
        (self.0 & other.0) == other.0
    }

    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    pub const fn without(self, other: Self) -> Self {
        Self(self.0 & !other.0)
    }

    pub fn insert(&mut self, other: Self) {
        self.0 |= other.0;
    }

    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }

    pub const fn bits(self) -> u8 {
        self.0
    }
}

/// The proof a load's view rests on, kept apart because `lower_desc` drops the descriptor that tells them apart.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum RelaxedView {
    /// A `constant_load` of a binding the module never writes.
    Constant,
    /// A plain load of read-only views that no write can precede.
    Early,
    /// A plain scalar load of read-only views that the guest orders after no write (`MemFlags::unsynced`).
    Unsynced,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MemEmitPlan {
    pub ssbo_ro: bool,
    /// Why a device barrier need not make the load's view `Coherent`; `None` when it must.
    pub relaxed_view: Option<RelaxedView>,
    pub rba2_load: bool,
    pub branchless_d3: bool,
    pub wide_width: u8,
    /// At a constant offset, load the whole `vec4`s that hold the live dwords (`constant_rows`).
    pub rows: bool,
    pub live_word_mask: u32,
    pub already_guarded: bool,
    /// Records interface: constants of a literal table entry at a fixed offset, loaded by the view's card address. Its memory is
    /// always there, so the load needs no bounds and no predicate: `lower_predicates` turns that into a select of its value.
    pub by_address: bool,
}

impl MemEmitPlan {
    pub const fn uses_rba2(self) -> bool {
        self.rba2_load || self.branchless_d3
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct HostMemMeta {
    pub sealed: bool,
    pub read_only_buffers: bool,
    pub desc_repr: Vec<Option<DescRepr>>,
    pub desc_flags: Vec<DescFlags>,
    pub mem_plan: FxMap<ValueId, MemEmitPlan>,
    pub view_texels: FxMap<ViewGroup, HostTexel>,
    pub half_views: FxSet<ViewGroup>,
    pub constant_reads: Vec<(u8, u32, u32, u32)>,
    /// Where `HostOp::PushWord` and the root words lie, set exactly under the records interface once the last word is known. It names no value.
    pub push_plan: Option<StagePlan>,
}

impl HostMemMeta {
    pub(in crate::v2) fn apply_remap(&mut self, remap: &PostRemap) -> Result<(), V2Error> {
        if !self.desc_repr.is_empty() && self.desc_repr.len() != remap.old_len() {
            return Err(refuse(Phase::Wave, "host mem_meta desc_repr length mismatch"));
        }
        if !self.desc_flags.is_empty() && self.desc_flags.len() != remap.old_len() {
            return Err(refuse(Phase::Wave, "host mem_meta desc_flags length mismatch"));
        }
        if self.mem_plan.keys().any(|v| v.index() >= remap.old_len()) {
            return Err(refuse(Phase::Wave, "host mem_meta mem_plan key out of bounds"));
        }
        if remap.is_identity() {
            return Ok(());
        }
        if !self.desc_repr.is_empty() {
            let mut repr = vec![None; remap.new_len()];
            for (i, &r) in self.desc_repr.iter().enumerate() {
                if let Some(n) = remap.kept(ValueId(i as u32)) {
                    repr[n.index()] = r;
                }
            }
            self.desc_repr = repr;
        }
        if !self.desc_flags.is_empty() {
            let mut flags = vec![DescFlags::NONE; remap.new_len()];
            for (i, &f) in self.desc_flags.iter().enumerate() {
                if let Some(n) = remap.kept(ValueId(i as u32)) {
                    flags[n.index()] = f;
                }
            }
            self.desc_flags = flags;
        }
        if !self.mem_plan.is_empty() {
            self.mem_plan = self
                .mem_plan
                .iter()
                .filter_map(|(&v, &plan)| Some((remap.kept(v)?, plan)))
                .collect();
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct HostFpMode {
    pub entry_mode: EntryFp32Mode,
    pub contract: FloatContract,
    pub canonicalized: bool,
    pub had_f64_before_lower: bool,
}

/// A returning LDS add of a lane-pairs host that runs one round for each address of a wave.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AddressLoop {
    pub guest_offset: usize,
    pub reason: AddressLoopReason,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AddressLoopReason {
    /// One ballot for each of these bits of a half's address and added value is too many.
    Ballots { address: u32, added: u32 },
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct HostLoweringMeta {
    pub fp: HostFpMode,
    pub desc_lowered: bool,
    pub predicates_lowered: bool,
    pub guards_coalesced: bool,
    pub loop_caps_lowered: bool,
    pub single_owner_values: bool,
    pub lanes_sealed: bool,
    pub loop_cap_guards: Vec<LoopCapGuard>,
    pub access_provenance: Vec<AccessProvenance>,
    pub address_loops: Vec<AddressLoop>,
    /// Mesh values and conditions `opt::post::pass_values` could not keep per lane: guest offset and reason.
    pub uniform_left: Vec<(usize, &'static str)>,
}

impl HostLoweringMeta {
    pub(in crate::v2) fn apply_remap(&mut self, _remap: &PostRemap) -> Result<(), V2Error> {
        Ok(())
    }

    pub(in crate::v2) fn apply_block_remap(&mut self, _remap: &BlockRemap) {}
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn host_meta_remap_preserves_constant_reads_and_rekeys_mem_plan() {
        let remap = PostRemap::from_compaction(
            &[0, u32::MAX, 1, 2, u32::MAX, 3],
            &[None, Some(ValueId(0)), None, None, None, None],
        );

        let mut mem = HostMemMeta {
            constant_reads: vec![(0, 16, 4, 0), (2, 32, 8, 1)],
            desc_repr: vec![Some(DescRepr::Bda), None, Some(DescRepr::Slot), None, Some(DescRepr::Bda), Some(DescRepr::Slot)],
            desc_flags: vec![
                DescFlags::READ_ONLY,
                DescFlags::NONE,
                DescFlags::UNIFORM_SLOT,
                DescFlags::NONE,
                DescFlags::SHIFT_ZERO,
                DescFlags::IMMUTABLE_CBV,
            ],
            ..HostMemMeta::default()
        };
        let p2 = MemEmitPlan { ssbo_ro: true, ..MemEmitPlan::default() };
        let p4 = MemEmitPlan { rba2_load: true, ..MemEmitPlan::default() };
        mem.mem_plan.insert(ValueId(2), p2);
        mem.mem_plan.insert(ValueId(4), p4);
        mem.apply_remap(&remap).unwrap();

        assert_eq!(mem.constant_reads, vec![(0, 16, 4, 0), (2, 32, 8, 1)]);
        assert_eq!(mem.desc_repr, vec![Some(DescRepr::Bda), Some(DescRepr::Slot), None, Some(DescRepr::Slot)]);
        assert_eq!(mem.desc_flags, vec![DescFlags::READ_ONLY, DescFlags::UNIFORM_SLOT, DescFlags::NONE, DescFlags::IMMUTABLE_CBV]);
        assert_eq!(mem.mem_plan.len(), 1);
        assert_eq!(mem.mem_plan.get(&ValueId(1)), Some(&p2));

        let mut lowering = HostLoweringMeta::default();
        lowering.apply_remap(&remap).unwrap();

        let id3 = PostRemap::identity(3);
        let mut bad_repr = HostMemMeta { desc_repr: vec![None; 2], ..HostMemMeta::default() };
        assert!(bad_repr.apply_remap(&id3).is_err());
        let mut bad_flags = HostMemMeta { desc_flags: vec![DescFlags::NONE; 4], ..HostMemMeta::default() };
        assert!(bad_flags.apply_remap(&id3).is_err());
        let mut bad_plan = HostMemMeta::default();
        bad_plan.mem_plan.insert(ValueId(3), p2);
        assert!(bad_plan.apply_remap(&id3).is_err());
    }
}
