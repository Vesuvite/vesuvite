mod backward;
mod constant_views;
mod early_loads;
pub(in crate::v2) mod liveness;
pub(in crate::v2) mod meta;
mod push_roots;
pub(in crate::v2) mod remap;
pub(in crate::v2) mod verify;
mod verify_h14;
mod verify_plan;
mod verify_post;
#[cfg(test)]
mod verify_handoff_tests;
#[cfg(test)]
mod verify_tests;

pub(in crate::v2) use backward::position_slice;
pub(in crate::v2) use constant_views::{
    addressable_constants, addressed_byte, constant_entry, constant_rows, fixed_byte, live_dwords, unshifted_load,
};
pub(in crate::v2) use early_loads::ViewFacts;
pub(crate) use push_roots::plan_refusal;
pub use push_roots::root_params;
pub(in crate::v2) use push_roots::{plan_side, root_words};
pub(in crate::v2) use liveness::{HostLivenessOpts, InputRows};
pub use meta::*;
#[allow(unused_imports)]
pub(in crate::v2) use remap::{BlockImage, BlockRemap, HostRemap, Image, PostRemap, inverse};
pub(in crate::v2) use verify::{scratch_slot_bytes, scratch_store_bytes, verify_chunk_geometry};
pub(in crate::v2) use verify_post::{constant_load, mem_writes_buffer};

use crate::v2::cfg::BlockId;
use crate::v2::contracts::{Phase, V2Error, WaveModel, refuse};
use crate::v2::ir::{FxMap, Module, Value, ValueId, Width};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SliceOwner {
    Shared,
    Slice(u8),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct HalfOrigin {
    pub guest: Option<ValueId>,
    pub owner: SliceOwner,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LoweredSerialStore {
    pub guest_stores: Vec<ValueId>,
    pub host_stores: Vec<ValueId>,
    pub entry_barrier: ValueId,
    pub exit_barrier: ValueId,
    pub pre: BlockId,
    pub header: Option<BlockId>,
    pub body: Option<BlockId>,
    pub elected: BlockId,
    pub joined: BlockId,
    pub continuing: Option<BlockId>,
    pub merge: BlockId,
    pub remaining: [ValueId; 2],
    pub hits: Option<[ValueId; 2]>,
    pub source_lane: ValueId,
    pub elect_pred: ValueId,
    pub key_shift: Option<u32>,
    pub uniform: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LoweredSerialAtomic {
    pub guest_atomic: ValueId,
    pub host_atomic: ValueId,
    pub entry_barrier: ValueId,
    pub exit_barrier: ValueId,
    pub pre: BlockId,
    pub header: BlockId,
    pub body: BlockId,
    pub elected: BlockId,
    pub joined: BlockId,
    pub continuing: BlockId,
    pub merge: BlockId,
    pub remaining: [ValueId; 2],
    pub returned: [ValueId; 2],
    pub low_pred: ValueId,
    pub served_lane: ValueId,
    pub elect_pred: ValueId,
    pub broadcast_old: ValueId,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LoweredRendezvousIf {
    pub header: BlockId,
    pub yes_entry: BlockId,
    pub no_entry: BlockId,
    pub merge: BlockId,
    pub after_yes: Option<BlockId>,
    pub yes_blocks: Vec<BlockId>,
    pub no_blocks: Vec<BlockId>,
    pub take_yes: ValueId,
    pub take_no: ValueId,
    pub one_barrier: bool,
    pub per_wave_vote: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LoweredRendezvousLoop {
    pub header: BlockId,
    pub continuing: BlockId,
    pub merge: BlockId,
    pub blocks: Vec<BlockId>,
    pub breaks: Vec<(BlockId, BlockId)>,
    pub merge_overrides: Vec<(BlockId, BlockId)>,
    pub active_header: ValueId,
    pub active_continuing: ValueId,
    pub one_barrier: bool,
    pub per_wave_vote: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ScratchBounds {
    pub geometry: ChunkGeometry,
    pub cap: u32,
}

#[derive(Debug)]
pub struct HostModule {
    pub module: Module,
    pub width: Width,
    pub model: WaveModel,
    pub physical: Option<[u32; 3]>,
    pub chunks: u32,
    pub converges: bool,
    pub scratch: Option<ScratchBounds>,
    pub lowered_rendezvous: Vec<LoweredRendezvousIf>,
    pub lowered_rendezvous_loops: Vec<LoweredRendezvousLoop>,
    pub half_origin: Vec<HalfOrigin>,
    pub high_twin: FxMap<ValueId, ValueId>,
    pub lowered_serial_stores: Vec<LoweredSerialStore>,
    pub lowered_serial_atomics: Vec<LoweredSerialAtomic>,
    pub mem_meta: HostMemMeta,
    pub lowering_meta: HostLoweringMeta,
}

macro_rules! visit_metadata_values {
    ($self:expr, $visit:expr $(, $m:tt)?) => {{
        for r in &$($m)? $self.lowered_rendezvous {
            $visit(&$($m)? r.take_yes)?;
            $visit(&$($m)? r.take_no)?;
        }
        for rl in &$($m)? $self.lowered_rendezvous_loops {
            $visit(&$($m)? rl.active_header)?;
            $visit(&$($m)? rl.active_continuing)?;
        }
        for s in &$($m)? $self.lowered_serial_stores {
            for v in &$($m)? s.host_stores {
                $visit(v)?;
            }
            $visit(&$($m)? s.entry_barrier)?;
            $visit(&$($m)? s.exit_barrier)?;
            $visit(&$($m)? s.source_lane)?;
            $visit(&$($m)? s.elect_pred)?;
            for v in &$($m)? s.remaining {
                $visit(v)?;
            }
            if let Some(hits) = &$($m)? s.hits {
                for v in hits {
                    $visit(v)?;
                }
            }
        }
        for a in &$($m)? $self.lowered_serial_atomics {
            $visit(&$($m)? a.host_atomic)?;
            $visit(&$($m)? a.entry_barrier)?;
            $visit(&$($m)? a.exit_barrier)?;
            $visit(&$($m)? a.low_pred)?;
            $visit(&$($m)? a.served_lane)?;
            $visit(&$($m)? a.elect_pred)?;
            $visit(&$($m)? a.broadcast_old)?;
            for v in &$($m)? a.remaining {
                $visit(v)?;
            }
            for v in &$($m)? a.returned {
                $visit(v)?;
            }
        }
    }};
}

impl HostModule {
    pub fn vote_one_barrier(&self) -> bool {
        self.vote_modes().any(|b| b)
    }

    fn vote_modes(&self) -> impl Iterator<Item = bool> + '_ {
        let ifs = self.lowered_rendezvous.iter().map(|r| r.one_barrier);
        ifs.chain(self.lowered_rendezvous_loops.iter().map(|l| l.one_barrier))
    }

    pub fn vote_per_wave(&self) -> bool {
        self.vote_per_wave_modes().any(|b| b)
    }

    fn vote_per_wave_modes(&self) -> impl Iterator<Item = bool> + '_ {
        let ifs = self.lowered_rendezvous.iter().map(|r| r.per_wave_vote);
        ifs.chain(self.lowered_rendezvous_loops.iter().map(|l| l.per_wave_vote))
    }

    pub(in crate::v2) fn origin_of(&self, v: ValueId) -> Option<HalfOrigin> {
        self.half_origin.get(v.index()).copied()
    }

    pub(in crate::v2) fn high_of(&self, v: ValueId) -> ValueId {
        self.high_twin.get(&v).copied().unwrap_or(v)
    }

    pub(in crate::v2) fn try_high_of(&self, v: ValueId) -> Result<ValueId, V2Error> {
        if let Some(&hi) = self.high_twin.get(&v) {
            return Ok(hi);
        }
        if !self.lowering_meta.single_owner_values
            && self.origin_of(v).is_some_and(|o| o.owner == SliceOwner::Slice(0))
        {
            return Err(refuse(Phase::Wave, "Slice(0) value missing high_twin"));
        }
        Ok(v)
    }

    pub(in crate::v2) fn is_lowered_serial_effect(&self, v: ValueId) -> bool {
        self.lowered_serial_stores.iter().any(|s| s.host_stores.contains(&v))
            || self.lowered_serial_atomics.iter().any(|a| a.host_atomic == v)
    }

    pub(in crate::v2) fn is_lowered_serial_loop_header(&self, b: BlockId) -> bool {
        self.lowered_serial_stores.iter().any(|s| s.header == Some(b))
            || self.lowered_serial_atomics.iter().any(|a| a.header == b)
    }

    pub(in crate::v2) fn guest_key(&self, v: ValueId) -> Option<ValueId> {
        guest_key(&self.half_origin, v)
    }

    pub(in crate::v2) fn serial_blocks(&self) -> Vec<BlockId> {
        let mut out = Vec::new();
        for s in &self.lowered_serial_stores {
            out.extend([s.pre, s.elected, s.joined, s.merge]);
            out.extend([s.header, s.body, s.continuing].into_iter().flatten());
        }
        for a in &self.lowered_serial_atomics {
            out.extend([a.pre, a.header, a.body, a.elected, a.joined, a.continuing, a.merge]);
        }
        out
    }

    pub(in crate::v2) fn for_each_metadata_value(&self, mut f: impl FnMut(ValueId)) {
        let mut visit = |v: &ValueId| -> Result<(), std::convert::Infallible> {
            f(*v);
            Ok(())
        };
        let _ = (|| -> Result<(), std::convert::Infallible> {
            visit_metadata_values!(self, visit);
            Ok(())
        })();
    }

    pub(in crate::v2) fn try_for_each_metadata_value_mut<E>(
        &mut self,
        mut f: impl FnMut(&mut ValueId) -> Result<(), E>,
    ) -> Result<(), E> {
        visit_metadata_values!(self, f, mut);
        Ok(())
    }

    pub(in crate::v2) fn for_each_metadata_value_mut(&mut self, mut f: impl FnMut(&mut ValueId)) {
        let _ = self.try_for_each_metadata_value_mut(|v| -> Result<(), std::convert::Infallible> {
            f(v);
            Ok(())
        });
    }

    pub(in crate::v2) fn anchors(&self) -> Vec<ValueId> {
        let mut out = Vec::new();
        self.for_each_metadata_value(|v| out.push(v));
        out
    }

    pub(in crate::v2) fn map_metadata_uses(&mut self, mut map: impl FnMut(ValueId) -> ValueId) {
        self.for_each_metadata_value_mut(|v| *v = map(*v));
    }

    pub(in crate::v2) fn replace_metadata_uses(&mut self, old: ValueId, new: ValueId) {
        self.map_metadata_uses(|v| if v == old { new } else { v });
    }

    #[allow(dead_code, reason = "frozen seam for host passes that append values")]
    pub(in crate::v2) fn push_value(&mut self, block: BlockId, pos: usize, value: Value, owner: SliceOwner) -> ValueId {
        let id = ValueId(self.module.values.len() as u32);
        self.module.values.push(value);
        if !self.half_origin.is_empty() {
            self.half_origin.push(HalfOrigin { guest: None, owner });
        }
        if !self.mem_meta.desc_repr.is_empty() {
            self.mem_meta.desc_repr.push(None);
        }
        if !self.mem_meta.desc_flags.is_empty() {
            self.mem_meta.desc_flags.push(DescFlags::NONE);
        }
        self.module.blocks[block.0].instructions.insert(pos, id);
        id
    }

    pub(in crate::v2) fn apply_remap(&mut self, remap: &PostRemap) -> Result<(), V2Error> {
        if remap.new_len() != self.module.values.len() {
            return Err(refuse(Phase::Wave, "post remap disagrees with the host arena"));
        }
        if remap.is_identity() {
            self.mem_meta.apply_remap(remap)?;
            return Ok(());
        }
        let lost = || refuse(Phase::Wave, "post remap dropped a lowering anchor");
        self.try_for_each_metadata_value_mut(|v| -> Result<(), V2Error> {
            *v = remap.kept(*v).ok_or_else(lost)?;
            Ok(())
        })?;
        if !self.half_origin.is_empty() {
            let mut origin: Vec<Option<HalfOrigin>> = vec![None; remap.new_len()];
            for (i, o) in self.half_origin.iter().enumerate() {
                if let Some(n) = remap.kept(ValueId(i as u32)) {
                    origin[n.index()] = Some(*o);
                }
            }
            self.half_origin = origin
                .into_iter()
                .collect::<Option<Vec<_>>>()
                .ok_or_else(|| refuse(Phase::Wave, "lane pairs half_origin table length mismatch"))?;
        }
        let mut next_twins = FxMap::default();
        for (&lo, &hi) in &self.high_twin {
            match (remap.image(lo), remap.image(hi)) {
                (Image::Kept(new_lo), Image::Kept(new_hi)) => {
                    next_twins.insert(new_lo, new_hi);
                }
                (Image::Dropped, Image::Dropped) => {}
                (Image::Replaced(_), _) | (_, Image::Replaced(_)) => {
                    return Err(refuse(Phase::Wave, "post remap replaced a high_twin endpoint"));
                }
                (Image::Kept(_), Image::Dropped) | (Image::Dropped, Image::Kept(_)) => {
                    if !self.lowering_meta.single_owner_values {
                        return Err(refuse(Phase::Wave, "post remap partially dropped a high_twin pair"));
                    }
                }
            }
        }
        self.high_twin = next_twins;
        self.mem_meta.apply_remap(remap)?;
        self.lowering_meta.apply_remap(remap)?;
        Ok(())
    }

    #[allow(dead_code, reason = "frozen seam for CFG-mutating host passes")]
    pub(in crate::v2) fn apply_block_remap(&mut self, remap: &BlockRemap) -> Result<(), V2Error> {
        if remap.new_len() != self.module.blocks.len() {
            return Err(refuse(Phase::Wave, "block remap disagrees with the host blocks"));
        }
        if remap.is_identity() {
            return Ok(());
        }
        let lost = || refuse(Phase::Wave, "block remap dropped a lowering block");
        let entry = |b: BlockId| remap.entry(b).ok_or_else(lost);
        let exit = |b: BlockId| remap.exit(b).ok_or_else(lost);
        let header = |b: BlockId| remap.loop_header(b).ok_or_else(lost);
        let expand_list = |blocks: &mut Vec<BlockId>| -> Result<(), V2Error> {
            let mut out = Vec::with_capacity(blocks.len());
            for &b in blocks.iter() {
                match remap.image(b) {
                    BlockImage::Kept(n) => out.push(n),
                    BlockImage::Split { entry: e, exit: x } => {
                        out.push(e);
                        if x != e {
                            out.push(x);
                        }
                    }
                    BlockImage::Dropped => return Err(lost()),
                }
            }
            *blocks = out;
            Ok(())
        };
        for r in &mut self.lowered_rendezvous {
            r.header = exit(r.header)?;
            r.yes_entry = entry(r.yes_entry)?;
            r.no_entry = entry(r.no_entry)?;
            r.merge = entry(r.merge)?;
            if let Some(ay) = r.after_yes.as_mut() {
                *ay = exit(*ay)?;
            }
            expand_list(&mut r.yes_blocks)?;
            expand_list(&mut r.no_blocks)?;
        }
        for rl in &mut self.lowered_rendezvous_loops {
            rl.header = header(rl.header)?;
            rl.continuing = exit(rl.continuing)?;
            rl.merge = entry(rl.merge)?;
            expand_list(&mut rl.blocks)?;
            for (brk, tgt) in &mut rl.breaks {
                *brk = exit(*brk)?;
                *tgt = entry(*tgt)?;
            }
            for (hdr, merge) in &mut rl.merge_overrides {
                *hdr = exit(*hdr)?;
                *merge = entry(*merge)?;
            }
        }
        for s in &mut self.lowered_serial_stores {
            s.pre = exit(s.pre)?;
            if let Some(hdr) = s.header.as_mut() {
                *hdr = header(*hdr)?;
            }
            if let Some(body) = s.body.as_mut() {
                *body = exit(*body)?;
            }
            s.elected = entry(s.elected)?;
            s.joined = entry(s.joined)?;
            if let Some(cont) = s.continuing.as_mut() {
                *cont = exit(*cont)?;
            }
            s.merge = entry(s.merge)?;
        }
        for a in &mut self.lowered_serial_atomics {
            a.pre = exit(a.pre)?;
            a.header = header(a.header)?;
            a.body = exit(a.body)?;
            a.elected = entry(a.elected)?;
            a.joined = entry(a.joined)?;
            a.continuing = exit(a.continuing)?;
            a.merge = entry(a.merge)?;
        }
        self.lowering_meta.apply_block_remap(remap);
        Ok(())
    }

    #[allow(dead_code, reason = "frozen seam for CFG-mutating host passes")]
    pub(in crate::v2) fn apply_host_remap(&mut self, remap: &HostRemap) -> Result<(), V2Error> {
        self.apply_remap(&remap.values)?;
        self.apply_block_remap(&remap.blocks)
    }

    #[cfg(test)]
    pub(in crate::v2) fn reset_unlowered_for_test(&mut self, guest: Module) {
        self.module = guest;
        self.lowered_rendezvous.clear();
        self.lowered_rendezvous_loops.clear();
        self.half_origin.clear();
        self.high_twin.clear();
        self.lowered_serial_stores.clear();
        self.lowered_serial_atomics.clear();
        self.mem_meta = HostMemMeta::default();
        self.lowering_meta = HostLoweringMeta::default();
    }
}

pub(in crate::v2) fn guest_key(half_origin: &[HalfOrigin], v: ValueId) -> Option<ValueId> {
    if half_origin.is_empty() {
        return Some(v);
    }
    half_origin.get(v.index()).and_then(|o| o.guest)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::HwStage;
    use crate::v2::cfg::{Block, StructuredNode, Terminator};
    use crate::v2::ir::{ExecMask, Interface, Op, Ty};

    fn dummy_host(n_values: usize) -> HostModule {
        let mut values = Vec::with_capacity(n_values);
        for i in 0..n_values {
            values.push(Value {
                offset: i * 4,
                ty: if i == 0 { Ty::Mask } else { Ty::BOOL },
                op: if i == 0 { Op::EntryExec } else { Op::Bits(1) },
                guard: None,
            });
        }
        let instructions: Vec<ValueId> = (0..n_values as u32).map(ValueId).collect();
        let module = Module {
            stage: HwStage::Cs,
            guest: Width::W64,
            entry: BlockId(0),
            blocks: vec![Block::new(ExecMask(ValueId(0)), instructions, Terminator::Return)],
            values,
            regions: vec![StructuredNode::Return(BlockId(0))],
            workgroup_size: Some([64, 1, 1]),
            lds_bytes: 0,
            private_words: 0,
            code_consts: None,
            interface: Interface::default(),
        };
        HostModule {
            module,
            width: Width::W32,
            model: WaveModel::SplitExchange,
            physical: Some([64, 1, 1]),
            chunks: 2,
            converges: true,
            scratch: None,
            lowered_rendezvous: Vec::new(),
            lowered_rendezvous_loops: Vec::new(),
            half_origin: Vec::new(),
            high_twin: FxMap::default(),
            lowered_serial_stores: Vec::new(),
            lowered_serial_atomics: Vec::new(),
            mem_meta: HostMemMeta::default(),
            lowering_meta: HostLoweringMeta::default(),
        }
    }

    #[test]
    fn map_metadata_uses_updates_remaining_metadata_and_apply_remap_fails_closed() {
        let mut host = dummy_host(6);
        host.lowered_rendezvous.push(LoweredRendezvousIf {
            header: BlockId(0),
            yes_entry: BlockId(0),
            no_entry: BlockId(0),
            merge: BlockId(0),
            after_yes: None,
            yes_blocks: Vec::new(),
            no_blocks: Vec::new(),
            take_yes: ValueId(1),
            take_no: ValueId(2),
            one_barrier: false,
            per_wave_vote: false,
        });
        host.lowered_rendezvous_loops.push(LoweredRendezvousLoop {
            header: BlockId(0),
            continuing: BlockId(0),
            merge: BlockId(0),
            blocks: Vec::new(),
            breaks: Vec::new(),
            merge_overrides: Vec::new(),
            active_header: ValueId(3),
            active_continuing: ValueId(4),
            one_barrier: false,
            per_wave_vote: false,
        });
        host.replace_metadata_uses(ValueId(2), ValueId(5));
        assert_eq!(host.lowered_rendezvous[0].take_no, ValueId(5));
        host.map_metadata_uses(|v| if v == ValueId(3) { ValueId(1) } else { v });
        assert_eq!(host.lowered_rendezvous_loops[0].active_header, ValueId(1));

        // Dropping anchor ValueId(4) must fail closed.
        let drop_anchor = PostRemap::from_compaction(
            &[0, 1, u32::MAX, u32::MAX, u32::MAX, 2],
            &[None, None, None, None, None, None],
        );
        host.module.values.truncate(3);
        assert!(host.apply_remap(&drop_anchor).is_err());

        // Partial high_twin drop refuses before single_owner_values, and succeeds after.
        let mut partial_host = dummy_host(4);
        partial_host.high_twin.insert(ValueId(1), ValueId(2));
        let drop_hi = PostRemap::from_compaction(&[0, 1, u32::MAX, 2], &[None; 4]);
        partial_host.module.values.truncate(3);
        assert!(partial_host.apply_remap(&drop_hi).is_err());

        let mut replaced_host = dummy_host(4);
        replaced_host.high_twin.insert(ValueId(1), ValueId(2));
        let rep_hi = PostRemap::from_compaction(&[0, 1, u32::MAX, 2], &[None, None, Some(ValueId(1)), None]);
        replaced_host.module.values.truncate(3);
        assert!(replaced_host.apply_remap(&rep_hi).is_err());

        let mut both_dropped = dummy_host(4);
        both_dropped.high_twin.insert(ValueId(1), ValueId(2));
        let drop_both = PostRemap::from_compaction(&[0, u32::MAX, u32::MAX, 1], &[None; 4]);
        both_dropped.module.values.truncate(2);
        both_dropped.apply_remap(&drop_both).unwrap();
        assert!(both_dropped.high_twin.is_empty());

        let mut ok_host = dummy_host(4);
        ok_host.lowering_meta.single_owner_values = true;
        ok_host.lowered_rendezvous.push(LoweredRendezvousIf {
            header: BlockId(0),
            yes_entry: BlockId(0),
            no_entry: BlockId(0),
            merge: BlockId(0),
            after_yes: None,
            yes_blocks: Vec::new(),
            no_blocks: Vec::new(),
            take_yes: ValueId(1),
            take_no: ValueId(3),
            one_barrier: false,
            per_wave_vote: false,
        });
        ok_host.high_twin.insert(ValueId(1), ValueId(2));
        let keep_anchors = PostRemap::from_compaction(&[0, 1, u32::MAX, 2], &[None; 4]);
        ok_host.module.values.truncate(3);
        ok_host.apply_remap(&keep_anchors).unwrap();
        assert_eq!(ok_host.lowered_rendezvous[0].take_yes, ValueId(1));
        assert_eq!(ok_host.lowered_rendezvous[0].take_no, ValueId(2));
        assert!(ok_host.high_twin.is_empty());
    }

    #[test]
    fn unified_metadata_visitor_covers_serial_fields_and_preserves_guest_ids() {
        let mut host = dummy_host(22);
        host.lowered_serial_stores.push(LoweredSerialStore {
            guest_stores: vec![ValueId(99)],
            host_stores: vec![ValueId(1)],
            entry_barrier: ValueId(2),
            exit_barrier: ValueId(3),
            pre: BlockId(0),
            header: None,
            body: None,
            elected: BlockId(0),
            joined: BlockId(0),
            continuing: None,
            merge: BlockId(0),
            remaining: [ValueId(4), ValueId(5)],
            hits: Some([ValueId(6), ValueId(7)]),
            source_lane: ValueId(8),
            elect_pred: ValueId(9),
            key_shift: None,
            uniform: true,
        });
        host.lowered_serial_atomics.push(LoweredSerialAtomic {
            guest_atomic: ValueId(88),
            host_atomic: ValueId(10),
            entry_barrier: ValueId(19),
            exit_barrier: ValueId(20),
            pre: BlockId(0),
            header: BlockId(0),
            body: BlockId(0),
            elected: BlockId(0),
            joined: BlockId(0),
            continuing: BlockId(0),
            merge: BlockId(0),
            remaining: [ValueId(11), ValueId(12)],
            returned: [ValueId(13), ValueId(14)],
            low_pred: ValueId(15),
            served_lane: ValueId(16),
            elect_pred: ValueId(17),
            broadcast_old: ValueId(18),
        });
        let anchors = host.anchors();
        assert_eq!(anchors.len(), 20);
        assert!(anchors.contains(&ValueId(19)) && anchors.contains(&ValueId(20)));
        assert!(!anchors.contains(&ValueId(99)) && !anchors.contains(&ValueId(88)));
        host.map_metadata_uses(|v| ValueId(v.0 + 1));
        assert_eq!(host.lowered_serial_stores[0].guest_stores, vec![ValueId(99)]);
        assert_eq!(host.lowered_serial_atomics[0].guest_atomic, ValueId(88));
        assert_eq!(host.lowered_serial_stores[0].host_stores, vec![ValueId(2)]);
        assert_eq!(host.lowered_serial_stores[0].source_lane, ValueId(9));
        assert_eq!(host.lowered_serial_atomics[0].host_atomic, ValueId(11));
        assert_eq!(host.lowered_serial_atomics[0].returned, [ValueId(14), ValueId(15)]);
        assert_eq!(host.lowered_serial_atomics[0].broadcast_old, ValueId(19));
        assert_eq!(host.lowered_serial_atomics[0].entry_barrier, ValueId(20));
        assert_eq!(host.lowered_serial_atomics[0].exit_barrier, ValueId(21));

        host.half_origin = vec![HalfOrigin { guest: None, owner: SliceOwner::Shared }; 22];
        host.half_origin[1].owner = SliceOwner::Slice(0);
        assert!(host.try_high_of(ValueId(1)).is_err());
        host.high_twin.insert(ValueId(1), ValueId(2));
        assert_eq!(host.try_high_of(ValueId(1)).unwrap(), ValueId(2));
        host.high_twin.clear();
        host.lowering_meta.single_owner_values = true;
        assert_eq!(host.try_high_of(ValueId(1)).unwrap(), ValueId(1));
    }
}
