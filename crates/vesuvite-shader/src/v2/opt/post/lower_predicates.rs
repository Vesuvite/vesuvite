use super::{PostCtx, alloc_value, lower_desc::replace_loaded, owner_compatible};
use crate::v2::cfg::BlockId;
use crate::v2::contracts::{Phase, V2Error, WaveModel, refuse};
use crate::v2::host::{HostModule, HostRemap, SliceOwner};
use crate::v2::ir::{Args, BoolOp, CmpOp, EffectId, FxMap, FxSet, HostOp, IntOp, IoOp, MaskOp, Module, Op, ScratchStoreKind, Ty, Value, ValueId};
use crate::v2::opt::provenance_site;
use crate::v2::pass::PassSpec;
use crate::v2::schedule::predicate_parts;
use materialize::{OwnedLaneBool, classify_lane_bool, compute_preserved_lane_bits};

mod materialize;
mod scratch_masks;
#[cfg(test)]
mod tests;
#[cfg(test)]
mod tests_extra;

pub(in crate::v2) const SPEC: PassSpec = PassSpec::required("post::lower_predicates", Phase::Wave);

fn resolve_subst_in(subst: &mut FxMap<ValueId, ValueId>, v: ValueId) -> ValueId {
    let Some(&first) = subst.get(&v) else {
        return v;
    };
    if first == v {
        return v;
    }
    let Some(&second) = subst.get(&first) else {
        return first;
    };
    if second == first {
        return first;
    }
    let mut cur = second;
    let mut steps = 2;
    let limit = subst.len();
    while steps < limit {
        match subst.get(&cur) {
            Some(&next) if next != cur => {
                cur = next;
                steps += 1;
            }
            _ => break,
        }
    }
    let mut p = v;
    while p != cur {
        let Some(&next) = subst.get(&p) else { break };
        subst.insert(p, cur);
        if next == p {
            break;
        }
        p = next;
    }
    cur
}

pub(in crate::v2) fn run(host: &mut HostModule, ctx: &PostCtx<'_>) -> Result<HostRemap, V2Error> {
    let old_values = host.module.values.len();
    let blocks = host.module.blocks.len();
    Lowerer::new(host, *ctx).run()?;
    host.lowering_meta.predicates_lowered = true;
    verify_lowered_predicates(host)?;
    Ok(HostRemap::grown(old_values, host.module.values.len(), blocks, blocks))
}

fn verify_guard(host: &HostModule, id: ValueId, g: ValueId, lane_pairs: bool) -> Result<(), V2Error> {
    if host.module.values.get(g.index()).is_none_or(|gv| gv.ty != Ty::BOOL) {
        return Err(refuse(Phase::Wave, "effect guard is not Ty::BOOL"));
    }
    if lane_pairs
        && !host.lowering_meta.single_owner_values
        && host.origin_of(id).is_some_and(|o| o.owner == SliceOwner::Shared)
    {
        match host.origin_of(g).map(|o| o.owner) {
            Some(SliceOwner::Slice(1)) => {
                return Err(refuse(Phase::Wave, "shared LanePairs guard owned by high slice"));
            }
            Some(SliceOwner::Slice(0)) if !host.high_twin.contains_key(&g) => {
                return Err(refuse(Phase::Wave, "shared LanePairs low-half guard missing high twin"));
            }
            _ => {}
        }
    }
    Ok(())
}

pub(in crate::v2) fn verify_lowered_predicates(host: &HostModule) -> Result<(), V2Error> {
    if !host.lowering_meta.predicates_lowered {
        return Err(refuse(Phase::Wave, "predicates_lowered flag not set"));
    }
    let m = &host.module;
    let lane_pairs = host.model == WaveModel::LanePairs && !host.half_origin.is_empty();
    for b in &m.blocks {
        for &id in &b.instructions {
            let v = &m.values[id.index()];
            match &v.op {
                Op::Mask(MaskOp::LaneBit, _) => {
                    return Err(refuse(Phase::Wave, "MaskOp::LaneBit survived predicate lowering"));
                }
                Op::Host(HostOp::LaneExists { .. })
                    if host.lowering_meta.single_owner_values && host.model == WaveModel::LanePairs =>
                {
                    return Err(refuse(Phase::Wave, "HostOp::LaneExists survived single-owner predicate lowering"));
                }
                Op::Mem(a) => {
                    if host.is_lowered_serial_effect(id)
                        || v.op.traits().wave_level
                        || host.mem_meta.mem_plan.get(&id).is_some_and(|p| p.already_guarded)
                    {
                        continue;
                    }
                    if v.guard.is_some() {
                        return Err(refuse(Phase::Wave, "value guard survived predicate lowering on Mem"));
                    }
                    if host.mem_meta.mem_plan.get(&id).is_some_and(|p| p.by_address) {
                        if a.guard.is_some() {
                            return Err(refuse(Phase::Wave, "a load by address still has a guard"));
                        }
                        continue;
                    }
                    let (masks, existing_guard) = predicate_parts(m, id);
                    if !masks.is_empty() && existing_guard.is_none() {
                        return Err(refuse(Phase::Wave, "unlowered non-implied mask on Mem"));
                    }
                    if let Some(g) = a.guard {
                        verify_guard(host, id, g, lane_pairs)?;
                    }
                }
                Op::Io(io) => {
                    if host.is_lowered_serial_effect(id)
                        || matches!(io.op, IoOp::Export { slot: Some(_), .. })
                    {
                        continue;
                    }
                    if v.op.traits().wave_level {
                        if let Some(g) = io.guard {
                            verify_guard(host, id, g, lane_pairs)?;
                        }
                        continue;
                    }
                    if v.guard.is_some() {
                        return Err(refuse(Phase::Wave, "value guard survived predicate lowering on Io"));
                    }
                    let (masks, _) = predicate_parts(m, id);
                    if !masks.is_empty() && io.guard.is_none() {
                        return Err(refuse(Phase::Wave, "unlowered non-implied mask on Io"));
                    }
                    if let Some(g) = io.guard {
                        verify_guard(host, id, g, lane_pairs)?;
                    }
                }
                _ => {}
            }
        }
    }
    Ok(())
}

fn half_of(host: &HostModule, id: ValueId) -> u8 {
    if host.model == WaveModel::LanePairs && !host.half_origin.is_empty() {
        match host.origin_of(id).map(|o| o.owner) {
            Some(SliceOwner::Slice(1)) => 1,
            _ => 0,
        }
    } else {
        0
    }
}

fn tests_existence(host: &HostModule, ctx: &PostCtx<'_>, half: u8) -> bool {
    host.model == WaveModel::LanePairs && ctx.pairs().is_some_and(|p| p.may_be_absent(half == 1))
}

fn leading_phi_end(m: &Module, block: BlockId) -> usize {
    let insts = &m.blocks[block.0].instructions;
    let mut pos = 0;
    while pos < insts.len() && matches!(m.values[insts[pos].index()].op, Op::Phi(_) | Op::DescriptorPhi(_)) {
        pos += 1;
    }
    pos
}

fn entry_prologue_end(m: &Module) -> usize {
    let insts = &m.blocks[m.entry.0].instructions;
    let mut pos = 0;
    while pos < insts.len()
        && matches!(
            m.values[insts[pos].index()].op,
            Op::Phi(_) | Op::DescriptorPhi(_) | Op::EntryExec | Op::EntryEffect
        )
    {
        pos += 1;
    }
    pos
}

#[derive(Clone, Copy)]
enum TwinSite {
    Before(BlockId, ValueId),
    After(BlockId, ValueId, BlockId, ValueId),
}

#[derive(Default)]
struct BlockEdits {
    phi_append: Vec<ValueId>,
    post_prolog: Vec<ValueId>,
    before: FxMap<u32, Vec<ValueId>>,
    after: FxMap<u32, Vec<ValueId>>,
}

struct Lowerer<'a, 'b> {
    host: &'a mut HostModule,
    ctx: PostCtx<'b>,
    val_block: Vec<Option<BlockId>>,
    // 0 = prologue/phi zone; (i + 1) = original instruction at index i >= block_min_pos[blk].
    val_slot: Vec<u32>,
    block_phi_end: Vec<usize>,
    block_min_pos: Vec<usize>,
    subst: FxMap<ValueId, ValueId>,
    entry_prolog: Vec<ValueId>,
    edits: FxMap<BlockId, BlockEdits>,
    memo: FxMap<(ValueId, u8), ValueId>,
    conjoin_cache: FxMap<(BlockId, u8, SliceOwner, ValueId, ValueId), (u32, ValueId)>,
    bool_const: [Option<ValueId>; 2],
    lane_exists: [Option<ValueId>; 2],
    preserved_lane_bits: Vec<bool>,
    /// The predicates of loads by address, which every lane runs.
    chosen: Vec<(ValueId, ValueId)>,
}

impl<'a, 'b> Lowerer<'a, 'b> {
    fn new(host: &'a mut HostModule, ctx: PostCtx<'b>) -> Self {
        let n_values = host.module.values.len();
        let n_blocks = host.module.blocks.len();
        let entry = host.module.entry;
        let mut val_block = vec![None; n_values];
        let mut val_slot = vec![0u32; n_values];
        let mut block_phi_end = Vec::with_capacity(n_blocks);
        let mut block_min_pos = Vec::with_capacity(n_blocks);
        for (bi, b) in host.module.blocks.iter().enumerate() {
            let blk = BlockId(bi);
            let phi_end = leading_phi_end(&host.module, blk);
            let min_pos = if blk == entry { entry_prologue_end(&host.module) } else { phi_end };
            block_phi_end.push(phi_end);
            block_min_pos.push(min_pos);
            for (i, &id) in b.instructions.iter().enumerate() {
                if let Some(slot) = val_block.get_mut(id.index()) {
                    *slot = Some(blk);
                }
                if let Some(slot) = val_slot.get_mut(id.index()) {
                    *slot = if i < min_pos { 0 } else { (i + 1) as u32 };
                }
            }
        }
        let preserved_lane_bits = compute_preserved_lane_bits(host, &ctx);
        Self {
            host,
            ctx,
            val_block,
            val_slot,
            block_phi_end,
            block_min_pos,
            subst: FxMap::default(),
            entry_prolog: Vec::new(),
            edits: FxMap::default(),
            memo: FxMap::default(),
            conjoin_cache: FxMap::default(),
            bool_const: [None; 2],
            lane_exists: [None; 2],
            preserved_lane_bits,
            chosen: Vec::new(),
        }
    }

    fn is_preserved_lane_bit(&self, id: ValueId) -> bool {
        self.preserved_lane_bits.get(id.index()).copied().unwrap_or(false)
    }

    fn run(&mut self) -> Result<(), V2Error> {
        let mut lane_bits = Vec::new();
        let mut subgroup_anys = Vec::new();
        let mut scratch_mask_words = Vec::new();
        let mut mems = Vec::new();
        let mut ios = Vec::new();
        let is_split = self.host.model == WaveModel::SplitExchange;
        for (bi, b) in self.host.module.blocks.iter().enumerate() {
            for &id in &b.instructions {
                match &self.host.module.values[id.index()].op {
                    Op::Mask(MaskOp::LaneBit, _) => lane_bits.push((BlockId(bi), id)),
                    Op::Host(HostOp::LaneBit { .. }) if !self.is_preserved_lane_bit(id) => {
                        lane_bits.push((BlockId(bi), id));
                    }
                    Op::Host(HostOp::SubgroupAny { .. }) => subgroup_anys.push(id),
                    Op::Host(HostOp::ScratchStore { kind: ScratchStoreKind::MaskWords { .. }, .. }) if is_split => {
                        scratch_mask_words.push((BlockId(bi), id));
                    }
                    Op::Mem(_) => mems.push((BlockId(bi), id)),
                    Op::Io(_) => ios.push((BlockId(bi), id)),
                    _ => {}
                }
            }
        }
        let mut handled = FxSet::default();
        for (blk, id) in lane_bits {
            self.lower_lane_bit(blk, id, &mut handled)?;
        }
        self.flush_subst();
        for id in subgroup_anys {
            self.lower_subgroup_any(id)?;
        }
        for (blk, id) in mems {
            self.lower_mem(blk, id)?;
        }
        for (blk, id) in ios {
            self.lower_io(blk, id)?;
        }
        self.zero_left_out()?;
        self.flush_subst();
        if !scratch_mask_words.is_empty() {
            self.lower_all_scratch_mask_words(&scratch_mask_words)?;
            self.flush_subst();
        }
        self.apply_block_edits();
        Ok(())
    }

    fn owner_for(&self, half: u8, operands: &[ValueId]) -> SliceOwner {
        if self.host.half_origin.is_empty() { return SliceOwner::Shared; }
        if half == 1 { return SliceOwner::Slice(1); }
        if operands.iter().any(|&u| self.host.origin_of(u).is_some_and(|o| o.owner == SliceOwner::Slice(0))) {
            SliceOwner::Slice(0)
        } else {
            SliceOwner::Shared
        }
    }

    fn resolve_subst(&mut self, v: ValueId) -> ValueId {
        resolve_subst_in(&mut self.subst, v)
    }

    fn record_subst(&mut self, old: ValueId, new: ValueId) {
        let target = self.resolve_subst(new);
        if old != target {
            self.subst.insert(old, target);
        }
    }

    fn resolve_for_half(&mut self, v: ValueId, half: u8) -> Result<ValueId, V2Error> {
        let v = self.resolve_subst(v);
        if half == 1 {
            let hi = self.host.try_high_of(v)?;
            Ok(self.resolve_subst(hi))
        } else {
            Ok(v)
        }
    }

    fn orig_inst_index(&self, block: BlockId, id: ValueId, err: &'static str) -> Result<u32, V2Error> {
        if self.val_block.get(id.index()).copied().flatten() != Some(block) {
            return Err(refuse(Phase::Wave, err));
        }
        let slot = self.val_slot[id.index()];
        if slot == 0 {
            return Err(refuse(Phase::Wave, err));
        }
        Ok(slot - 1)
    }

    fn push_entry_prolog(&mut self, value: Value, owner: SliceOwner) -> ValueId {
        let entry = self.host.module.entry;
        let id = alloc_value(self.host, value, owner);
        self.val_block.push(Some(entry));
        self.val_slot.push(0);
        self.entry_prolog.push(id);
        id
    }

    fn push_phi(&mut self, block: BlockId, value: Value, owner: SliceOwner) -> ValueId {
        let id = alloc_value(self.host, value, owner);
        self.val_block.push(Some(block));
        self.val_slot.push(0);
        self.edits.entry(block).or_default().phi_append.push(id);
        id
    }

    fn push_before(&mut self, block: BlockId, orig_idx: u32, value: Value, owner: SliceOwner) -> ValueId {
        let id = alloc_value(self.host, value, owner);
        self.val_block.push(Some(block));
        self.val_slot.push(orig_idx + 1);
        self.edits.entry(block).or_default().before.entry(orig_idx).or_default().push(id);
        id
    }

    fn place_after(&mut self, block: BlockId, anchor: ValueId, deps: &[ValueId], value: Value, owner: SliceOwner) -> Result<ValueId, V2Error> {
        if self.val_block.get(anchor.index()).copied().flatten() != Some(block) {
            return Err(refuse(Phase::Wave, "anchor value missing from its block"));
        }
        let mut slot = self.val_slot[anchor.index()];
        for &dep in deps {
            if self.val_block.get(dep.index()).copied().flatten() == Some(block) {
                slot = slot.max(self.val_slot[dep.index()]);
            }
        }
        let id = alloc_value(self.host, value, owner);
        self.val_block.push(Some(block));
        self.val_slot.push(slot);
        let ed = self.edits.entry(block).or_default();
        if slot == 0 {
            ed.post_prolog.push(id);
        } else {
            ed.after.entry(slot - 1).or_default().push(id);
        }
        Ok(id)
    }

    fn ensure_entry_bool(&mut self, op: Op, owner: SliceOwner) -> ValueId {
        self.push_entry_prolog(Value { offset: 0, ty: Ty::BOOL, op, guard: None }, owner)
    }

    fn ensure_bool_const(&mut self, value: bool) -> ValueId {
        let slot = usize::from(value);
        if let Some(id) = self.bool_const[slot] {
            return id;
        }
        let id = self.ensure_entry_bool(Op::Bits(u64::from(value)), SliceOwner::Shared);
        self.bool_const[slot] = Some(id);
        id
    }

    fn ensure_lane_exists(&mut self, half: u8) -> Result<ValueId, V2Error> {
        let slot = usize::from(half);
        if let Some(id) = self.lane_exists[slot] {
            return Ok(id);
        }
        let owner = if self.host.half_origin.is_empty() { SliceOwner::Shared } else { SliceOwner::Slice(half) };
        let id = if self.host.lowering_meta.single_owner_values {
            let wg_lanes = self
                .ctx
                .pairs()
                .map(|p| p.lanes())
                .or_else(|| {
                    self.host
                        .module
                        .workgroup_size
                        .and_then(|s| s.into_iter().try_fold(1u32, u32::checked_mul))
                })
                .ok_or_else(|| refuse(Phase::Wave, "lane pairs without a workgroup size"))?;
            let lanes_c = self.push_entry_prolog(
                Value { offset: 0, ty: Ty::U32, op: Op::Bits(u64::from(wg_lanes)), guard: None },
                SliceOwner::Shared,
            );
            let idx = self.push_entry_prolog(
                Value { offset: 0, ty: Ty::U32, op: Op::Host(HostOp::LogicalIndex { half }), guard: None },
                owner,
            );
            self.push_entry_prolog(
                Value {
                    offset: 0,
                    ty: Ty::BOOL,
                    op: Op::Int(IntOp::Cmp { op: CmpOp::Lt, signed: false }, Args::new(&[idx, lanes_c])),
                    guard: None,
                },
                owner,
            )
        } else {
            self.ensure_entry_bool(Op::Host(HostOp::LaneExists { half }), owner)
        };
        self.lane_exists[slot] = Some(id);
        Ok(id)
    }

    fn opposite_slice(&self, half: u8, v: ValueId) -> bool {
        !self.host.half_origin.is_empty()
            && matches!(self.host.origin_of(v).map(|o| o.owner), Some(SliceOwner::Slice(k)) if k != half)
    }

    fn emit_lane_bit_fallback(&mut self, mask: ValueId, mask_blk: BlockId, offset: usize, half: u8) -> Result<ValueId, V2Error> {
        let m_half = self.resolve_for_half(mask, half)?;
        let owner = self.owner_for(half, &[m_half]);
        self.place_after(
            mask_blk,
            mask,
            &[m_half],
            Value { offset, ty: Ty::BOOL, op: Op::Host(HostOp::LaneBit { mask: m_half, half }), guard: None },
            owner,
        )
    }

    fn flush_subst(&mut self) {
        if self.subst.is_empty() {
            return;
        }
        let subst = &mut self.subst;
        self.host.module.for_each_use_mut(|site, v| {
            if !provenance_site(site) {
                let r = resolve_subst_in(subst, *v);
                if r != *v {
                    *v = r;
                }
            }
        });
        self.host.map_metadata_uses(|v| resolve_subst_in(subst, v));
        for cached in self.memo.values_mut() {
            let r = resolve_subst_in(subst, *cached);
            if r != *cached {
                *cached = r;
            }
        }
        self.subst.clear();
        self.conjoin_cache.clear();
    }

    fn apply_block_edits(&mut self) {
        let entry = self.host.module.entry;
        if !self.entry_prolog.is_empty() {
            self.edits.entry(entry).or_default();
        }
        let edits = std::mem::take(&mut self.edits);
        let mut entry_prolog = std::mem::take(&mut self.entry_prolog);
        for (blk, mut ed) in edits {
            let orig = std::mem::take(&mut self.host.module.blocks[blk.0].instructions);
            let phi_end = self.block_phi_end[blk.0];
            let min_pos = self.block_min_pos[blk.0];
            let is_entry = blk == entry;
            let extra = ed.phi_append.len()
                + ed.post_prolog.len()
                + if is_entry { entry_prolog.len() } else { 0 }
                + ed.before.values().map(Vec::len).sum::<usize>()
                + ed.after.values().map(Vec::len).sum::<usize>();
            let mut new_insts = Vec::with_capacity(orig.len() + extra);
            new_insts.extend_from_slice(&orig[..phi_end]);
            new_insts.extend(ed.phi_append);
            new_insts.extend_from_slice(&orig[phi_end..min_pos]);
            if is_entry {
                new_insts.extend(entry_prolog.drain(..));
            }
            new_insts.extend(ed.post_prolog);
            if ed.before.is_empty() && ed.after.is_empty() {
                new_insts.extend_from_slice(&orig[min_pos..]);
            } else {
                let has_before = !ed.before.is_empty();
                let has_after = !ed.after.is_empty();
                for (i, &inst) in orig.iter().enumerate().skip(min_pos) {
                    let idx = i as u32;
                    if has_before && let Some(pre) = ed.before.remove(&idx) {
                        new_insts.extend(pre);
                    }
                    new_insts.push(inst);
                    if has_after && let Some(post) = ed.after.remove(&idx) {
                        new_insts.extend(post);
                    }
                }
            }
            self.host.module.blocks[blk.0].instructions = new_insts;
        }
    }

    fn lane_bit_info(&self, id: ValueId) -> Result<Option<(ValueId, Option<u8>)>, V2Error> {
        match &self.host.module.values[id.index()].op {
            Op::Mask(MaskOp::LaneBit, args) => match *args.as_slice() {
                [m] => Ok(Some((m, None))),
                _ => Err(refuse(Phase::Wave, "malformed MaskOp::LaneBit")),
            },
            Op::Host(HostOp::LaneBit { mask, half }) => Ok(Some((*mask, Some(*half)))),
            _ => Ok(None),
        }
    }

    fn is_word_fallback(&self, mask: ValueId, half: u8) -> bool {
        matches!(classify_lane_bool(&self.host.module, mask), None | Some(OwnedLaneBool::Word))
            && !self.memo.contains_key(&(mask, half))
    }

    fn lower_lane_bit(&mut self, blk: BlockId, id: ValueId, handled: &mut FxSet<ValueId>) -> Result<(), V2Error> {
        if !handled.insert(id) {
            return Ok(());
        }
        let Some((mask, explicit_half)) = self.lane_bit_info(id)? else { return Ok(()) };
        if !self.host.lowering_meta.single_owner_values
            && self.host.model == WaveModel::LanePairs
            && !self.host.half_origin.is_empty()
            && let Some(hi) = self.host.high_twin.get(&id).copied()
            && let Some((mask_hi, hi_explicit)) = self.lane_bit_info(hi)?
        {
            handled.insert(hi);
            let (lo_half, hi_half) = (explicit_half.unwrap_or(0), hi_explicit.unwrap_or(1));
            let (m_lo, m_hi) = (self.resolve_for_half(mask, lo_half)?, self.resolve_for_half(mask_hi, hi_half)?);
            if !self.is_preserved_lane_bit(id)
                && !self.is_preserved_lane_bit(hi)
                && (!self.is_word_fallback(mask, lo_half) || !self.is_word_fallback(mask_hi, hi_half))
            {
                let (res_lo, res_hi) = (self.materialize(mask, lo_half)?, self.materialize(mask_hi, hi_half)?);
                let hi_blk = self.val_block.get(hi.index()).copied().flatten()
                    .ok_or_else(|| refuse(Phase::Wave, "high twin LaneBit not placed in any block"))?;
                let offset = self.host.module.values[id.index()].offset;
                let (paired_lo, paired_hi) = self.ensure_high_twin(TwinSite::After(blk, id, hi_blk, hi), offset, res_lo, res_hi)?;
                self.record_subst(id, paired_lo);
                self.record_subst(hi, paired_hi);
            }
            self.host.module.values[id.index()].op = Op::Host(HostOp::LaneBit { mask: m_lo, half: lo_half });
            self.host.module.values[hi.index()].op = Op::Host(HostOp::LaneBit { mask: m_hi, half: hi_half });
            return Ok(());
        }
        let half = explicit_half.unwrap_or_else(|| half_of(self.host, id));
        let m_half = self.resolve_for_half(mask, half)?;
        if !self.is_preserved_lane_bit(id) && !self.is_word_fallback(mask, half) {
            let res = self.materialize(mask, half)?;
            if owner_compatible(self.host, id, res) {
                self.record_subst(id, res);
            }
        }
        if explicit_half.is_none() {
            self.host.module.values[id.index()].op = Op::Host(HostOp::LaneBit { mask: m_half, half });
        }
        Ok(())
    }

    fn lower_subgroup_any(&mut self, id: ValueId) -> Result<(), V2Error> {
        let Op::Host(HostOp::SubgroupAny { exec }) = self.host.module.values[id.index()].op else {
            return Ok(());
        };
        let half = half_of(self.host, id);
        if self.is_word_fallback(exec, half) {
            return Ok(());
        }
        let pred = self.materialize(exec, half)?;
        let pred = self.resolve_subst(pred);
        if self.host.half_origin.is_empty() || owner_compatible(self.host, id, pred) {
            self.host.module.values[id.index()].op = Op::Host(HostOp::SubgroupAnyBool { pred });
        }
        Ok(())
    }

    fn build_pred(
        &mut self, blk: BlockId, id: ValueId, half: u8, offset: usize,
        masks: &[ValueId], existing_guard: Option<ValueId>, needs_exists: bool,
    ) -> Result<ValueId, V2Error> {
        let mut terms = Vec::with_capacity(masks.len() + usize::from(existing_guard.is_some()) + usize::from(needs_exists));
        for &mask in masks {
            terms.push(self.materialize(mask, half)?);
        }
        if let Some(g) = existing_guard {
            terms.push(self.resolve_for_half(g, half)?);
        }
        if needs_exists {
            terms.push(self.ensure_lane_exists(half)?);
        }
        self.conjoin_before(id, blk, half, offset, &terms)
    }

    fn compute_effect_pred(&mut self, blk: BlockId, id: ValueId, allow_exists: bool) -> Result<Option<ValueId>, V2Error> {
        let (masks, existing_guard) = predicate_parts(&self.host.module, id);
        let existing_guard = existing_guard.or_else(|| match &self.host.module.values[id.index()].op {
            Op::Io(io) => io.guard,
            _ => None,
        });
        let offset = self.host.module.values[id.index()].offset;
        let is_shared_paired = !self.host.lowering_meta.single_owner_values
            && self.host.model == WaveModel::LanePairs
            && !self.host.half_origin.is_empty()
            && self.host.origin_of(id).is_some_and(|o| o.owner == SliceOwner::Shared);
        let pred = if is_shared_paired {
            let (needs_lo, needs_hi) = (
                allow_exists && tests_existence(self.host, &self.ctx, 0),
                allow_exists && tests_existence(self.host, &self.ctx, 1),
            );
            if masks.is_empty() && !needs_lo && !needs_hi {
                self.host.module.values[id.index()].guard = None;
                return Ok(None);
            }
            let pred_lo = self.build_pred(blk, id, 0, offset, &masks, existing_guard, needs_lo)?;
            let pred_hi = self.build_pred(blk, id, 1, offset, &masks, existing_guard, needs_hi)?;
            self.ensure_high_twin(TwinSite::Before(blk, id), offset, pred_lo, pred_hi)?.0
        } else {
            let half = half_of(self.host, id);
            let needs_exists = allow_exists && tests_existence(self.host, &self.ctx, half);
            if masks.is_empty() && !needs_exists {
                self.host.module.values[id.index()].guard = None;
                return Ok(None);
            }
            self.build_pred(blk, id, half, offset, &masks, existing_guard, needs_exists)?
        };
        Ok(Some(pred))
    }

    /// What a load by address gives in the lanes its predicate leaves out: zero, as if they had not loaded.
    fn zero_left_out(&mut self) -> Result<(), V2Error> {
        if self.chosen.is_empty() {
            return Ok(());
        }
        let pred_of: FxMap<ValueId, ValueId> = std::mem::take(&mut self.chosen).into_iter().collect();
        let loaded = |(i, v): (usize, &Value)| match v.op {
            Op::Loaded(EffectId(load)) => pred_of.get(&load).map(|&pred| (ValueId(i as u32), pred)),
            _ => None,
        };
        let values: Vec<(ValueId, ValueId)> = self.host.module.values.iter().enumerate().filter_map(loaded).collect();
        let mut instead = FxMap::default();
        for (value, pred) in values {
            let Some(block) = self.val_block.get(value.index()).copied().flatten() else { continue };
            let Value { offset, ty, .. } = self.host.module.values[value.index()];
            let no = self.entry_zero(ty);
            let owner = self.host.origin_of(value).map_or(SliceOwner::Shared, |o| o.owner);
            let kept = Value { offset, ty, op: Op::Select { condition: pred, yes: value, no }, guard: None };
            instead.insert(value, self.place_after(block, value, &[pred], kept, owner)?);
        }
        replace_loaded(self.host, &instead);
        Ok(())
    }

    fn entry_zero(&mut self, ty: Ty) -> ValueId {
        let op = match ty {
            Ty::V(s, n) if n >= 2 => Op::Compose(vec![self.entry_zero(Ty::S(s)); usize::from(n)]),
            _ => Op::Bits(0),
        };
        self.push_entry_prolog(Value { offset: 0, ty, op, guard: None }, SliceOwner::Shared)
    }

    fn lower_mem(&mut self, mem_blk: BlockId, id: ValueId) -> Result<(), V2Error> {
        if self.host.mem_meta.mem_plan.get(&id).is_some_and(|p| p.by_address) {
            let wave_level = self.host.module.values[id.index()].op.traits().wave_level;
            let masks = if wave_level { None } else { self.compute_effect_pred(mem_blk, id, true)? };
            let Op::Mem(a) = &mut self.host.module.values[id.index()].op else { return Ok(()) };
            let pred = masks.or(a.guard);
            a.guard = None;
            self.chosen.extend(pred.map(|pred| (id, pred)));
            return Ok(());
        }
        if self.host.is_lowered_serial_effect(id)
            || self.host.module.values[id.index()].op.traits().wave_level
            || self.host.mem_meta.mem_plan.get(&id).is_some_and(|p| p.already_guarded)
        {
            return Ok(());
        }
        if self.host.lowering_meta.single_owner_values {
            let (masks, existing_guard) = predicate_parts(&self.host.module, id);
            if masks.is_empty() && existing_guard.is_some() {
                self.host.module.values[id.index()].guard = None;
                return Ok(());
            }
        }
        let Some(pred) = self.compute_effect_pred(mem_blk, id, true)? else { return Ok(()) };
        let v = &mut self.host.module.values[id.index()];
        if let Op::Mem(a) = &mut v.op { a.guard = Some(pred); }
        v.guard = None;
        Ok(())
    }

    fn lower_io(&mut self, io_blk: BlockId, id: ValueId) -> Result<(), V2Error> {
        let (is_mesh_export, is_kill, existing_io_guard) = match &self.host.module.values[id.index()].op {
            Op::Io(io) => (
                matches!(io.op, IoOp::Export { slot: Some(_), .. }),
                matches!(io.op, IoOp::Kill { .. }),
                io.guard,
            ),
            _ => return Ok(()),
        };
        if self.host.is_lowered_serial_effect(id)
            || self.host.module.values[id.index()].op.traits().wave_level
            || is_mesh_export
        {
            return Ok(());
        }
        if self.host.lowering_meta.single_owner_values {
            let (masks, existing_guard) = predicate_parts(&self.host.module, id);
            if masks.is_empty() && existing_guard.or(existing_io_guard).is_some() {
                self.host.module.values[id.index()].guard = None;
                return Ok(());
            }
        }
        let allow_exists = !(self.host.lowering_meta.single_owner_values
            && self.host.model == WaveModel::LanePairs
            && is_kill);
        let Some(pred) = self.compute_effect_pred(io_blk, id, allow_exists)? else { return Ok(()) };
        let v = &mut self.host.module.values[id.index()];
        if let Op::Io(io) = &mut v.op {
            io.guard = Some(pred);
        }
        v.guard = None;
        Ok(())
    }

    fn conjoin_before(&mut self, effect_id: ValueId, blk: BlockId, half: u8, offset: usize, terms: &[ValueId]) -> Result<ValueId, V2Error> {
        let mut filtered = Vec::with_capacity(terms.len());
        for &t in terms {
            let t = self.resolve_subst(t);
            if let Op::Bits(b) = self.host.module.values[t.index()].op {
                if b == 0 { return Ok(self.ensure_bool_const(false)); }
                continue;
            }
            if !filtered.contains(&t) { filtered.push(t); }
        }
        if filtered.is_empty() { return Ok(self.ensure_bool_const(true)); }
        let mut acc = filtered[0];
        if filtered.len() > 1 {
            let idx = self.orig_inst_index(blk, effect_id, "effect op missing from its block")?;
            for &rhs in &filtered[1..] {
                let owner = self.owner_for(half, &[acc, rhs]);
                let (lo, hi) = if acc <= rhs { (acc, rhs) } else { (rhs, acc) };
                let key = (blk, half, owner, lo, hi);
                if let Some(&(prev_idx, existing)) = self.conjoin_cache.get(&key)
                    && prev_idx <= idx
                {
                    acc = existing;
                } else {
                    let op = Op::Host(HostOp::BoolLogic { op: BoolOp::And, lhs: acc, rhs: Some(rhs) });
                    acc = self.push_before(blk, idx, Value { offset, ty: Ty::BOOL, op, guard: None }, owner);
                    self.conjoin_cache.insert(key, (idx, acc));
                }
            }
        }
        Ok(acc)
    }
}
