use crate::HwStage;
use crate::v2::cfg::{Block, BlockId, Edge, EdgeId, StructuredNode, Terminator};
use crate::v2::contracts::{Phase, V2Error, WaveModel, refuse};
use crate::v2::host::{DescFlags, HostModule};
use crate::v2::ir::{
    Address, Args, BoolOp, CmpOp, EffectId, ExecMask, ExportTarget, FxMap, FxSet, HostOp, ImageOp,
    IntOp, IoOp, LaneOp, MaskOp, MemAccess, MemOp, MemSpace, Module, Op, SysValue, Ty, Value,
    ValueId,
};
use crate::v2::schedule::{access_extent, data_export, pair_shared, predicate_parts, pure_read};
use crate::v2::wave::pairs::{PairPlan, pair_uniformity, serial_store_groups};
use super::{HalfOrigin, LoweredSerialAtomic, LoweredSerialStore, SliceOwner};
use super::cfg_split::{
    BlockRemapTracker, ensure_not_loop_header_host, ensure_not_loop_header_with_break, note_host_block_split,
    patch_succ_effect_phis, rewrite_effect_after, split_host_block_at,
};
use super::exchange_sites::LoweringConsts;
use super::region_edits::replace_pre_with_if_in_regions;
use super::serial_atomics::lower_serial_atomic;
use super::serial_stores::lower_serial_store_group;

pub(super) struct SerialCtx<'a> {
    pub(super) m: &'a mut Module,
    pub(super) pairs: &'a PairPlan,
    pub(super) uniform: &'a [bool],
    pub(super) half_origin: &'a mut Vec<HalfOrigin>,
    pub(super) high_twin: &'a mut FxMap<ValueId, ValueId>,
    pub(super) lowered_serial_stores: &'a mut Vec<LoweredSerialStore>,
    pub(super) lowered_serial_atomics: &'a mut Vec<LoweredSerialAtomic>,
    pub(super) entry_exec: ValueId,
    pub(super) consts: &'a mut LoweringConsts,
    pub(super) blocks: Option<&'a mut BlockRemapTracker>,
}

#[derive(Default)]
pub(super) struct LoweredLanePairsOutput {
    pub(super) half_origin: Vec<HalfOrigin>,
    pub(super) high_twin: FxMap<ValueId, ValueId>,
    pub(super) lowered_serial_stores: Vec<LoweredSerialStore>,
    pub(super) lowered_serial_atomics: Vec<LoweredSerialAtomic>,
}

pub(super) fn pair_const(m: &mut Module, half_origin: &mut Vec<HalfOrigin>, consts: &mut LoweringConsts, ty: Ty, bits: u64) -> ValueId {
    let before = m.values.len();
    let id = consts.bits(m, ty, bits);
    if m.values.len() > before { half_origin.push(HalfOrigin { guest: None, owner: SliceOwner::Shared }); }
    id
}

pub(super) fn push_host_val(m: &mut Module, half_origin: &mut Vec<HalfOrigin>, block: BlockId, offset: usize, ty: Ty, op: Op, owner: SliceOwner) -> ValueId {
    let id = ValueId(m.values.len() as u32);
    m.values.push(Value { offset, ty, op, guard: None });
    half_origin.push(HalfOrigin { guest: None, owner });
    m.blocks[block.0].instructions.push(id);
    id
}

pub(super) fn insert_host_val_at(m: &mut Module, half_origin: &mut Vec<HalfOrigin>, block: BlockId, pos: usize, offset: usize, ty: Ty, op: Op, owner: SliceOwner) -> ValueId {
    let id = ValueId(m.values.len() as u32);
    m.values.push(Value { offset, ty, op, guard: None });
    half_origin.push(HalfOrigin { guest: None, owner });
    m.blocks[block.0].instructions.insert(pos, id);
    id
}

pub(super) fn build_active_predicates(
    m: &mut Module, half_origin: &mut Vec<HalfOrigin>, high_twin: &FxMap<ValueId, ValueId>,
    consts: &mut LoweringConsts, pairs: &PairPlan, block: BlockId, offset: usize,
    masks: &[ValueId], guard: Option<ValueId>,
) -> [ValueId; 2] {
    let hi_of = |id: ValueId| high_twin.get(&id).copied().unwrap_or(id);
    let mut active = [ValueId(0); 2];
    for half in 0u8..2 {
        let owner = SliceOwner::Slice(half);
        let mut terms: Vec<ValueId> = masks.iter()
            .map(|&mask| push_host_val(m, half_origin, block, offset, Ty::BOOL, Op::Mask(MaskOp::LaneBit, Args::new(&[mask])), owner))
            .collect();
        if let Some(g) = guard { terms.push(if half == 0 { g } else { hi_of(g) }); }
        if pairs.may_be_absent(half == 1) {
            terms.push(push_host_val(m, half_origin, block, offset, Ty::BOOL, Op::Host(HostOp::LaneExists { half }), owner));
        }
        let mut acc: Option<ValueId> = None;
        for term in terms {
            acc = Some(match acc {
                None => term,
                Some(prev) => push_host_val(m, half_origin, block, offset, Ty::BOOL, Op::Host(HostOp::BoolLogic { op: BoolOp::And, lhs: prev, rhs: Some(term) }), owner),
            });
        }
        active[usize::from(half)] = acc.unwrap_or_else(|| pair_const(m, half_origin, consts, Ty::BOOL, 1));
    }
    active
}

#[cfg(test)]
pub(super) fn lower_lane_pairs(m: &mut Module, pairs: &PairPlan) -> Result<LoweredLanePairsOutput, V2Error> {
    lower_lane_pairs_tracked(m, pairs, None)
}

pub(super) fn lower_lane_pairs_tracked(
    m: &mut Module,
    pairs: &PairPlan,
    blocks: Option<&mut BlockRemapTracker>,
) -> Result<LoweredLanePairsOutput, V2Error> {
    let uniform = pair_uniformity(m, pairs);
    let orig_len = m.values.len();
    let mut half_origin = Vec::with_capacity(orig_len * 2);
    for i in 0..orig_len {
        let owner = if m.values[i].ty == Ty::Effect || uniform[i] { SliceOwner::Shared } else { SliceOwner::Slice(0) };
        half_origin.push(HalfOrigin { guest: Some(ValueId(i as u32)), owner });
    }
    let mut high_twin: FxMap<ValueId, ValueId> = FxMap::default();
    for i in 0..orig_len {
        if half_origin[i].owner != SliceOwner::Slice(0) { continue; }
        let guest = ValueId(i as u32);
        let hi = ValueId(m.values.len() as u32);
        m.values.push(m.values[i].clone());
        half_origin.push(HalfOrigin { guest: Some(guest), owner: SliceOwner::Slice(1) });
        high_twin.insert(guest, hi);
    }
    for (&lo, &hi) in &high_twin {
        if let Op::Loaded(eff) = m.values[lo.index()].op {
            m.values[hi.index()].op = Op::Loaded(eff);
        } else {
            m.for_each_value_use_mut(hi, |_, u| { if let Some(&h) = high_twin.get(u) { *u = h; } });
        }
    }
    for bi in 0..m.blocks.len() {
        let old = std::mem::take(&mut m.blocks[bi].instructions);
        let mut next = Vec::with_capacity(old.len() * 2);
        for id in old {
            next.push(id);
            if let Some(&hi) = high_twin.get(&id) { next.push(hi); }
        }
        m.blocks[bi].instructions = next;
    }
    for bi in 0..m.blocks.len() {
        let block_exec = m.blocks[bi].exec.0;
        for idx in 0..m.blocks[bi].instructions.len() {
            let id = m.blocks[bi].instructions[idx];
            if id.index() >= orig_len { continue; }
            match &m.values[id.index()].op {
                Op::Mask(MaskOp::Ballot, args) if args.as_slice().len() == 1 => {
                    let p = args.as_slice()[0];
                    m.values[id.index()].op = Op::Host(HostOp::PairBallot { lo: p, hi: high_twin.get(&p).copied().unwrap_or(p) });
                }
                Op::Lane(LaneOp::Read, args) if args.as_slice().len() == 2 => {
                    let [src, lane] = [args.as_slice()[0], args.as_slice()[1]];
                    m.values[id.index()].op = Op::Host(HostOp::PairRead {
                        lo: src, hi: high_twin.get(&src).copied().unwrap_or(src), lane: Some(lane), exec: None,
                    });
                }
                Op::Lane(LaneOp::ReadFirst, args) if args.as_slice().len() == 1 => {
                    let src = args.as_slice()[0];
                    m.values[id.index()].op = Op::Host(HostOp::PairRead {
                        lo: src, hi: high_twin.get(&src).copied().unwrap_or(src), lane: None, exec: Some(block_exec),
                    });
                }
                _ => {}
            }
        }
    }
    let mut lowered_serial_stores = Vec::new();
    let mut lowered_serial_atomics = Vec::new();
    if pairs.stores.is_empty() && pairs.serial.is_empty() {
        return Ok(LoweredLanePairsOutput { half_origin, high_twin, lowered_serial_stores, lowered_serial_atomics });
    }
    let mut group_by_anchor: FxMap<ValueId, Vec<ValueId>> = serial_store_groups(m, pairs, &uniform)
        .into_iter().filter_map(|(_, g)| Some((*g.last()?, g))).collect();
    let serial_set: FxSet<ValueId> = pairs.serial.iter().copied().collect();
    enum SerialJob { StoreGroup(Vec<ValueId>), Atomic(ValueId) }
    let mut jobs_by_block: Vec<(BlockId, Vec<SerialJob>)> = Vec::new();
    for bi in 0..m.blocks.len() {
        let mut jobs = Vec::new();
        for &id in &m.blocks[bi].instructions {
            if let Some(group) = group_by_anchor.remove(&id) { jobs.push(SerialJob::StoreGroup(group)); }
            else if serial_set.contains(&id) { jobs.push(SerialJob::Atomic(id)); }
        }
        if !jobs.is_empty() { jobs_by_block.push((BlockId(bi), jobs)); }
    }
    let entry_exec = entry_exec_of(m)?;
    let mut consts = LoweringConsts::default();
    let mut ctx = SerialCtx {
        m, pairs, uniform: &uniform, half_origin: &mut half_origin, high_twin: &mut high_twin,
        lowered_serial_stores: &mut lowered_serial_stores, lowered_serial_atomics: &mut lowered_serial_atomics,
        entry_exec, consts: &mut consts, blocks,
    };
    for (orig_block, jobs) in jobs_by_block {
        let before_vals = ctx.m.values.len();
        let (mut cur_block, _) = ensure_not_loop_header_with_break(ctx.m, orig_block, ctx.blocks.as_deref_mut())?;
        for _ in before_vals..ctx.m.values.len() {
            ctx.half_origin.push(HalfOrigin { guest: None, owner: SliceOwner::Shared });
        }
        for job in jobs {
            cur_block = match job {
                SerialJob::StoreGroup(group) => lower_serial_store_group(&mut ctx, cur_block, group)?,
                SerialJob::Atomic(rmw) => lower_serial_atomic(&mut ctx, cur_block, rmw)?,
            };
        }
    }
    Ok(LoweredLanePairsOutput { half_origin, high_twin, lowered_serial_stores, lowered_serial_atomics })
}

pub(super) fn host_const_locked(host: &mut HostModule, consts: &mut LoweringConsts, ty: Ty, bits: u64) -> ValueId {
    let before = host.module.values.len();
    let id = consts.bits(&mut host.module, ty, bits);
    if host.module.values.len() > before {
        if !host.half_origin.is_empty() { host.half_origin.push(HalfOrigin { guest: None, owner: SliceOwner::Shared }); }
        if !host.mem_meta.desc_repr.is_empty() { host.mem_meta.desc_repr.push(None); }
        if !host.mem_meta.desc_flags.is_empty() { host.mem_meta.desc_flags.push(DescFlags::NONE); }
    }
    id
}

pub(super) fn host_const_before(
    host: &mut HostModule, consts: &mut LoweringConsts, block: BlockId, pos: &mut usize, ty: Ty, bits: u64,
) -> ValueId {
    let before = host.module.values.len();
    let id = host_const_locked(host, consts, ty, bits);
    if block == host.module.entry && host.module.values.len() > before { *pos += 1; }
    id
}

pub(super) fn alloc_host_val_locked(host: &mut HostModule, offset: usize, ty: Ty, op: Op, owner: SliceOwner) -> ValueId {
    let id = ValueId(host.module.values.len() as u32);
    host.module.values.push(Value { offset, ty, op, guard: None });
    if !host.half_origin.is_empty() {
        host.half_origin.push(HalfOrigin { guest: None, owner });
    }
    if !host.mem_meta.desc_repr.is_empty() {
        host.mem_meta.desc_repr.push(None);
    }
    if !host.mem_meta.desc_flags.is_empty() {
        host.mem_meta.desc_flags.push(DescFlags::NONE);
    }
    id
}

pub(super) struct BlockEmitter<'a> {
    pub(super) host: &'a mut HostModule,
    pub(super) consts: &'a mut LoweringConsts,
    pub(super) is_entry: bool,
    pub(super) new_insts: Vec<ValueId>,
    pub(super) entry_consts: Vec<ValueId>,
    pub(super) entry_after_consts: Vec<ValueId>,
}

impl<'a> BlockEmitter<'a> {
    pub(super) fn new(host: &'a mut HostModule, consts: &'a mut LoweringConsts, bi: usize, cap: usize) -> Self {
        let is_entry = bi == host.module.entry.0;
        Self {
            host,
            consts,
            is_entry,
            new_insts: Vec::with_capacity(cap),
            entry_consts: Vec::new(),
            entry_after_consts: Vec::new(),
        }
    }

    pub(super) fn emit(&mut self, offset: usize, ty: Ty, op: Op, owner: SliceOwner) -> ValueId {
        let id = alloc_host_val_locked(self.host, offset, ty, op, owner);
        self.new_insts.push(id);
        id
    }

    pub(super) fn const_val(&mut self, ty: Ty, bits: u64) -> ValueId {
        if !self.is_entry {
            return host_const_locked(self.host, self.consts, ty, bits);
        }
        let (id, is_new) = self.consts.bits_alloc(&mut self.host.module, ty, bits);
        if is_new {
            if !self.host.half_origin.is_empty() {
                self.host.half_origin.push(HalfOrigin { guest: None, owner: SliceOwner::Shared });
            }
            if !self.host.mem_meta.desc_repr.is_empty() {
                self.host.mem_meta.desc_repr.push(None);
            }
            if !self.host.mem_meta.desc_flags.is_empty() {
                self.host.mem_meta.desc_flags.push(DescFlags::NONE);
            }
            self.entry_consts.push(id);
        }
        id
    }

    pub(super) fn finish(mut self, bi: usize) {
        if self.is_entry && (!self.entry_consts.is_empty() || !self.entry_after_consts.is_empty()) {
            let at = self.new_insts.iter()
                .take_while(|&&x| matches!(self.host.module.values[x.index()].op, Op::EntryExec | Op::EntryEffect | Op::Bits(_)))
                .count();
            self.new_insts.splice(at..at, self.entry_consts.into_iter().chain(self.entry_after_consts));
        }
        self.host.module.blocks[bi].instructions = self.new_insts;
    }
}

pub(super) fn insert_host_val_locked(host: &mut HostModule, block: BlockId, pos: usize, offset: usize, ty: Ty, op: Op, owner: SliceOwner) -> ValueId {
    host.push_value(block, pos, Value { offset, ty, op, guard: None }, owner)
}

pub(super) fn push_host_val_locked(host: &mut HostModule, block: BlockId, offset: usize, ty: Ty, op: Op, owner: SliceOwner) -> ValueId {
    let pos = host.module.blocks[block.0].instructions.len();
    host.push_value(block, pos, Value { offset, ty, op, guard: None }, owner)
}

pub(super) fn entry_exec_of(m: &Module) -> Result<ValueId, V2Error> {
    m.blocks[m.entry.0].instructions.iter().copied()
        .find(|&id| matches!(m.values[id.index()].op, Op::EntryExec))
        .ok_or_else(|| refuse(Phase::Wave, "lane pairs missing EntryExec"))
}

#[cfg(test)]
pub(super) fn may_be_absent_for_size(workgroup_size: Option<[u32; 3]>, high: bool) -> bool {
    let Some(lanes) = workgroup_size.and_then(|s| s.into_iter().try_fold(1u32, u32::checked_mul)) else { return false };
    let rest = lanes % 64;
    rest != 0 && (high || rest < 32)
}

pub(super) fn build_lane_bit_predicates(
    host: &mut HostModule, consts: &mut LoweringConsts, may_be_absent: [bool; 2],
    block: BlockId, pos: &mut usize, offset: usize, masks: &[ValueId], guard: Option<ValueId>,
) -> Result<[ValueId; 2], V2Error> {
    let mut active = [ValueId(0); 2];
    for half in 0u8..2 {
        let owner = SliceOwner::Slice(half);
        let mut emit = |host: &mut HostModule, op: Op| {
            let id = insert_host_val_locked(host, block, *pos, offset, Ty::BOOL, op, owner);
            *pos += 1;
            id
        };
        let mut terms: Vec<ValueId> = masks.iter().map(|&mask| emit(host, Op::Host(HostOp::LaneBit { mask, half }))).collect();
        if let Some(g) = guard { terms.push(if half == 0 { g } else { host.try_high_of(g)? }); }
        if may_be_absent[usize::from(half)] { terms.push(emit(host, Op::Host(HostOp::LaneExists { half }))); }
        let mut acc: Option<ValueId> = None;
        for term in terms {
            acc = Some(match acc {
                None => term,
                Some(prev) => emit(host, Op::Host(HostOp::BoolLogic { op: BoolOp::And, lhs: prev, rhs: Some(term) })),
            });
        }
        active[usize::from(half)] = acc.unwrap_or_else(|| host_const_before(host, consts, block, pos, Ty::BOOL, 1));
    }
    Ok(active)
}

fn build_lane_bit_predicates_em(
    em: &mut BlockEmitter<'_>, may_be_absent: [bool; 2], offset: usize, masks: &[ValueId], guard: Option<ValueId>,
) -> Result<[ValueId; 2], V2Error> {
    let mut active = [ValueId(0); 2];
    for half in 0u8..2 {
        let owner = SliceOwner::Slice(half);
        let mut terms: Vec<ValueId> = masks.iter()
            .map(|&mask| em.emit(offset, Ty::BOOL, Op::Host(HostOp::LaneBit { mask, half }), owner))
            .collect();
        if let Some(g) = guard { terms.push(if half == 0 { g } else { em.host.try_high_of(g)? }); }
        if may_be_absent[usize::from(half)] {
            terms.push(em.emit(offset, Ty::BOOL, Op::Host(HostOp::LaneExists { half }), owner));
        }
        let mut acc: Option<ValueId> = None;
        for term in terms {
            acc = Some(match acc {
                None => term,
                Some(prev) => em.emit(offset, Ty::BOOL, Op::Host(HostOp::BoolLogic { op: BoolOp::And, lhs: prev, rhs: Some(term) }), owner),
            });
        }
        active[usize::from(half)] = acc.unwrap_or_else(|| em.const_val(Ty::BOOL, 1));
    }
    Ok(active)
}

fn remap_mem_operands(a: &mut MemAccess, host: &HostModule) -> Result<(), V2Error> {
    let map = |v| host.try_high_of(v);
    if let Some(d) = &mut a.descriptor { *d = map(*d)?; }
    if let Some(s) = &mut a.sampler { *s = map(*s)?; }
    match &mut a.address {
        Address::None => {}
        Address::Offset { index, offset, soffset, .. } => {
            for v in [index, offset, soffset].into_iter().flatten() { *v = map(*v)?; }
        }
        Address::BufferSlot { slot, byte } => {
            *slot = map(*slot)?;
            *byte = map(*byte)?;
        }
        Address::Pointer { address, offset, .. } => {
            *address = map(*address)?;
            if let Some(o) = offset { *o = map(*o)?; }
        }
        Address::Lds { address, .. } => *address = map(*address)?,
        Address::Image { coords, offset, bias, compare, lod, gradients } => {
            for v in coords { *v = map(*v)?; }
            for v in [offset, bias, compare, lod].into_iter().flatten() { *v = map(*v)?; }
            for v in gradients { *v = map(*v)?; }
        }
        Address::Ray(parts) => { for v in parts { *v = map(*v)?; } }
    }
    let mapped = a.data.as_slice().iter().copied().map(map).collect::<Result<Vec<_>, _>>()?;
    a.data = Args::new(&mapped);
    Ok(())
}

fn conjoin_private_bounds(
    em: &mut BlockEmitter<'_>,
    offset: usize, a: &MemAccess, orig_words: u32, preds: &mut [ValueId; 2],
) -> Result<(), V2Error> {
    if orig_words == 0 { return Err(refuse(Phase::Wave, "private access without a private allocation")); }
    let Address::Offset { index: None, offset: voff, soffset, constant } = a.address else {
        return Err(refuse(Phase::Wave, "private access with an unsupported address"));
    };
    let data_ty = matches!(a.op, MemOp::Store | MemOp::Atomic { .. })
        .then(|| a.data.as_slice().first().map(|&d| em.host.module.values[d.index()].ty)).flatten();
    let dwords = access_extent(a, data_ty).0.div_ceil(4);
    let limit = orig_words.saturating_sub(dwords.saturating_sub(1).min(orig_words));
    let two = em.const_val(Ty::U32, 2);
    let lim_c = em.const_val(Ty::U32, u64::from(limit));
    let kc = em.const_val(Ty::U32, u64::from(constant as u32));
    for half in 0u8..2 {
        let owner = SliceOwner::Slice(half);
        let mut acc: Option<ValueId> = None;
        for o in [voff, soffset].into_iter().flatten() {
            let x = if half == 0 { o } else { em.host.try_high_of(o)? };
            acc = Some(match acc {
                None => x,
                Some(prev) => em.emit(offset, Ty::U32, Op::Int(IntOp::Add, Args::new(&[prev, x])), owner),
            });
        }
        let byte = match acc {
            None => kc,
            Some(prev) if constant == 0 => prev,
            Some(prev) => em.emit(offset, Ty::U32, Op::Int(IntOp::Add, Args::new(&[prev, kc])), owner),
        };
        let dword = em.emit(offset, Ty::U32, Op::Int(IntOp::Lshr, Args::new(&[byte, two])), owner);
        let ok = em.emit(offset, Ty::BOOL, Op::Int(IntOp::Cmp { op: CmpOp::Lt, signed: false }, Args::new(&[dword, lim_c])), owner);
        let p = preds[usize::from(half)];
        preds[usize::from(half)] = em.emit(offset, Ty::BOOL, Op::Host(HostOp::BoolLogic { op: BoolOp::And, lhs: p, rhs: Some(ok) }), owner);
    }
    Ok(())
}

fn conjoin_kill_exists(em: &mut BlockEmitter<'_>, offset: usize, half: u8, cond: &mut Option<ValueId>) {
    let owner = SliceOwner::Slice(half);
    let ex = em.emit(offset, Ty::BOOL, Op::Host(HostOp::LaneExists { half }), owner);
    *cond = Some(match *cond {
        None => ex,
        Some(prev) => em.emit(offset, Ty::BOOL, Op::Host(HostOp::BoolLogic { op: BoolOp::And, lhs: prev, rhs: Some(ex) }), owner),
    });
}

enum MeshExportKind {
    DropDummy,
    Live(u32),
}

fn classify_mesh_export(m: &Module, target: ExportTarget) -> Result<MeshExportKind, V2Error> {
    let (max_v, max_p, _) = m.interface.mesh.ok_or_else(|| refuse(Phase::Wave, "mesh export without mesh interface"))?;
    match target {
        ExportTarget::Pos(_) => Ok(MeshExportKind::Live(max_v)),
        ExportTarget::Prim => Ok(MeshExportKind::Live(max_p)),
        ExportTarget::Param(n) => match m.interface.varying(n) {
            Ok(Some(v)) => Ok(MeshExportKind::Live(if v.per_primitive { max_p } else { max_v })),
            Ok(None) => Ok(MeshExportKind::DropDummy),
            Err(why) => Err(refuse(Phase::Wave, why)),
        },
        _ => Err(refuse(Phase::Wave, "unsupported mesh export target")),
    }
}

fn lower_one_mesh_export(
    host: &mut HostModule, consts: &mut LoweringConsts, entry_exec: ValueId, may_be_absent: [bool; 2],
    cur_block: BlockId, e_lo: ValueId, blocks: Option<&mut BlockRemapTracker>,
) -> Result<BlockId, V2Error> {
    let offset = host.module.values[e_lo.index()].offset;
    let (masks, guard) = predicate_parts(&host.module, e_lo);
    let Op::Io(orig_io) = host.module.values[e_lo.index()].op.clone() else {
        return Err(refuse(Phase::Wave, "mesh export without Io op"));
    };
    let IoOp::Export { target, .. } = orig_io.op else {
        return Err(refuse(Phase::Wave, "mesh export without Export op"));
    };
    let prev_eff = orig_io.after.0;
    let anchor_pos = host.module.blocks[cur_block.0].instructions.iter().position(|&x| x == e_lo)
        .ok_or_else(|| refuse(Phase::Wave, "mesh export missing from block"))?;
    let lim = match classify_mesh_export(&host.module, target)? {
        MeshExportKind::DropDummy => {
            host.module.replace_all_uses(e_lo, prev_eff);
            host.module.values[e_lo.index()] = Value { offset, ty: Ty::U32, op: Op::Bits(0), guard: None };
            if let Some(o) = host.half_origin.get_mut(e_lo.index()) {
                *o = HalfOrigin { guest: None, owner: SliceOwner::Shared };
            }
            return Ok(cur_block);
        }
        MeshExportKind::Live(lim) => lim,
    };
    let pre = cur_block;
    let blk_exec = host.module.blocks[pre.0].exec;
    let merge = split_host_block_at(host, pre, anchor_pos);

    let mut pre_end = host.module.blocks[pre.0].instructions.len();
    let act = build_lane_bit_predicates(host, consts, may_be_absent, pre, &mut pre_end, offset, &masks, guard)?;
    let slot_lo = push_host_val_locked(host, pre, offset, Ty::U32, Op::Host(HostOp::LogicalIndex { half: 0 }), SliceOwner::Slice(0));
    let slot_hi = push_host_val_locked(host, pre, offset, Ty::U32, Op::Host(HostOp::LogicalIndex { half: 1 }), SliceOwner::Slice(1));
    let lim_c = host_const_locked(host, consts, Ty::U32, u64::from(lim));
    let in_lo = push_host_val_locked(host, pre, offset, Ty::BOOL, Op::Int(IntOp::Cmp { op: CmpOp::Lt, signed: false }, Args::new(&[slot_lo, lim_c])), SliceOwner::Slice(0));
    let pred_lo = push_host_val_locked(host, pre, offset, Ty::BOOL, Op::Host(HostOp::BoolLogic { op: BoolOp::And, lhs: act[0], rhs: Some(in_lo) }), SliceOwner::Slice(0));
    let in_hi = push_host_val_locked(host, pre, offset, Ty::BOOL, Op::Int(IntOp::Cmp { op: CmpOp::Lt, signed: false }, Args::new(&[slot_hi, lim_c])), SliceOwner::Slice(1));
    let pred_hi = push_host_val_locked(host, pre, offset, Ty::BOOL, Op::Host(HostOp::BoolLogic { op: BoolOp::And, lhs: act[1], rhs: Some(in_hi) }), SliceOwner::Slice(1));

    let lo_blk = BlockId(host.module.blocks.len());
    let mid = BlockId(lo_blk.0 + 1);
    let hi_blk = BlockId(lo_blk.0 + 2);
    host.module.blocks.push(Block::new(blk_exec, Vec::new(), Terminator::Jump(Edge { to: mid, exec: blk_exec })));
    host.module.blocks.push(Block::new(blk_exec, Vec::new(), Terminator::If { condition: pred_hi, yes: Edge { to: hi_blk, exec: blk_exec }, no: Edge { to: merge, exec: blk_exec } }));
    host.module.blocks.push(Block::new(blk_exec, Vec::new(), Terminator::Jump(Edge { to: merge, exec: blk_exec })));
    host.module.blocks[pre.0].terminator = Terminator::If { condition: pred_lo, yes: Edge { to: lo_blk, exec: blk_exec }, no: Edge { to: mid, exec: blk_exec } };

    let eff_m = insert_host_val_locked(host, merge, 0, offset, Ty::Effect, Op::Phi(Vec::new()), SliceOwner::Shared);
    host.module.replace_all_uses(e_lo, eff_m);

    let eff_lo = push_host_val_locked(host, lo_blk, offset, Ty::Effect, Op::Phi(vec![(EdgeId { from: pre, successor: 0 }, prev_eff)]), SliceOwner::Shared);
    let (mut io_lo, mut io_hi) = ((*orig_io).clone(), (*orig_io).clone());
    if let IoOp::Export { slot, .. } = &mut io_lo.op {
        *slot = Some(slot_lo);
    }
    io_lo.after = EffectId(eff_lo);
    io_lo.lanes = ExecMask(entry_exec);
    io_lo.guard = None;
    host.module.values[e_lo.index()].op = Op::Io(Box::new(io_lo));
    host.module.values[e_lo.index()].guard = None;
    host.half_origin[e_lo.index()].owner = SliceOwner::Slice(0);
    host.module.blocks[lo_blk.0].instructions.push(e_lo);

    let eff_mid = push_host_val_locked(host, mid, offset, Ty::Effect, Op::Phi(vec![(EdgeId { from: lo_blk, successor: 0 }, e_lo), (EdgeId { from: pre, successor: 1 }, prev_eff)]), SliceOwner::Shared);
    let eff_hi = push_host_val_locked(host, hi_blk, offset, Ty::Effect, Op::Phi(vec![(EdgeId { from: mid, successor: 0 }, eff_mid)]), SliceOwner::Shared);
    if let IoOp::Export { data, slot, .. } = &mut io_hi.op {
        for d in data { *d = host.try_high_of(*d)?; }
        *slot = Some(slot_hi);
    }
    io_hi.after = EffectId(eff_hi);
    io_hi.lanes = ExecMask(entry_exec);
    io_hi.guard = None;
    let e_hi = push_host_val_locked(host, hi_blk, offset, Ty::Effect, Op::Io(Box::new(io_hi)), SliceOwner::Slice(1));
    host.module.values[eff_m.index()].op = Op::Phi(vec![(EdgeId { from: hi_blk, successor: 0 }, e_hi), (EdgeId { from: mid, successor: 1 }, eff_mid)]);

    let if_lo = StructuredNode::If { header: pre, yes: vec![StructuredNode::Block(lo_blk)], no: Vec::new(), merge: mid };
    let if_hi = StructuredNode::If { header: mid, yes: vec![StructuredNode::Block(hi_blk)], no: Vec::new(), merge };
    if !replace_pre_with_if_in_regions(&mut host.module.regions, pre, if_lo, mid)
        || !replace_pre_with_if_in_regions(&mut host.module.regions, mid, if_hi, merge)
    {
        return Err(refuse(Phase::Wave, "mesh export block missing from structured regions"));
    }
    note_host_block_split(host, pre, &[merge, lo_blk, mid, hi_blk], merge, blocks);
    Ok(merge)
}

fn needs_per_half_rewrite(
    host: &HostModule,
    pairs: &PairPlan,
    lowered_coalesced: &FxSet<ValueId>,
    broadcasts: &FxSet<ValueId>,
    loaded_by_effect: &FxMap<ValueId, ValueId>,
    e_lo: ValueId,
) -> bool {
    if host.is_lowered_serial_effect(e_lo) || lowered_coalesced.contains(&e_lo) || broadcasts.contains(&e_lo) {
        return false;
    }
    let op = &host.module.values[e_lo.index()].op;
    match op {
        Op::Mem(orig_a) => {
            let is_load = matches!(
                orig_a.op,
                MemOp::Load | MemOp::Bvh | MemOp::Image(
                    ImageOp::Load { .. } | ImageOp::Sample { .. } | ImageOp::Gather4 { .. } | ImageOp::GetLod | ImageOp::GetResinfo
                )
            );
            let loaded_lo = loaded_by_effect.get(&e_lo).copied();
            let loaded_hi = loaded_lo.and_then(|lo| host.high_twin.get(&lo).copied());
            let is_pure = pure_read(op);
            !(is_load
                && loaded_hi.is_none()
                && (loaded_lo.is_some()
                    || is_pure
                    || (op.traits().wave_level && pair_shared(pairs, &host.half_origin, e_lo))))
        }
        Op::Io(orig_io) => {
            !matches!(&orig_io.op, IoOp::Barrier { .. } | IoOp::GsAllocReq { .. })
                && !(matches!(&orig_io.op, IoOp::Export { .. })
                    && (!data_export(&orig_io.op) || host.module.stage == HwStage::Ms))
        }
        _ => false,
    }
}

#[cfg(test)]
pub(in crate::v2) fn lower_per_half_effects(
    host: &mut HostModule, pairs: &PairPlan, lowered_coalesced: &FxSet<ValueId>, broadcasts: &FxSet<ValueId>,
) -> Result<(), V2Error> {
    lower_per_half_effects_tracked(host, pairs, lowered_coalesced, broadcasts, None)
}

pub(super) fn lower_per_half_effects_tracked(
    host: &mut HostModule,
    pairs: &PairPlan,
    lowered_coalesced: &FxSet<ValueId>,
    broadcasts: &FxSet<ValueId>,
    mut blocks: Option<&mut BlockRemapTracker>,
) -> Result<(), V2Error> {
    if host.model != WaveModel::LanePairs || host.half_origin.is_empty() { return Ok(()); }
    let entry_exec = entry_exec_of(&host.module)?;
    let may_be_absent = [pairs.may_be_absent(false), pairs.may_be_absent(true)];
    let orig_private_words = host.module.private_words;
    let (mut any_private, mut consts) = (false, LoweringConsts::default());
    let mut loaded_by_effect: FxMap<ValueId, ValueId> = FxMap::default();
    for (i, v) in host.module.values.iter().enumerate() {
        let id = ValueId(i as u32);
        if let Op::Loaded(EffectId(e)) = v.op
            && host.origin_of(id).is_none_or(|o| o.owner != SliceOwner::Slice(1))
        {
            loaded_by_effect.entry(e).or_insert(id);
        }
    }
    for bi in 0..host.module.blocks.len() {
        let block = BlockId(bi);
        if !host.module.blocks[bi].instructions.iter().any(|&id| {
            needs_per_half_rewrite(host, pairs, lowered_coalesced, broadcasts, &loaded_by_effect, id)
        }) {
            continue;
        }
        let old_insts = std::mem::take(&mut host.module.blocks[bi].instructions);
        let mut em = BlockEmitter::new(host, &mut consts, bi, old_insts.len() + 8);
        let mut pending_splice: Option<(ValueId, ValueId)> = None;
        let mut deferred_succ_patches: Vec<(ValueId, ValueId)> = Vec::new();
        for e_lo in old_insts {
            if em.host.module.values[e_lo.index()].ty == Ty::Effect
                && let Some((old_eff, new_eff)) = pending_splice.take()
                && !rewrite_effect_after(&mut em.host.module.values[e_lo.index()].op, old_eff, new_eff)
            {
                deferred_succ_patches.push((old_eff, new_eff));
            }
            if !needs_per_half_rewrite(em.host, pairs, lowered_coalesced, broadcasts, &loaded_by_effect, e_lo) {
                em.new_insts.push(e_lo);
                continue;
            }
            let offset = em.host.module.values[e_lo.index()].offset;
            let loaded_lo = loaded_by_effect.get(&e_lo).copied();
            let loaded_hi = loaded_lo.and_then(|lo| em.host.high_twin.get(&lo).copied());
            let e_hi_op = match em.host.module.values[e_lo.index()].op.clone() {
                Op::Mem(orig_a) => {
                    let is_pure = pure_read(&em.host.module.values[e_lo.index()].op);
                    let (mut a_lo, mut a_hi) = ((*orig_a).clone(), (*orig_a).clone());
                    remap_mem_operands(&mut a_hi, em.host)?;
                    if is_pure {
                        a_hi.after = EffectId(e_lo);
                        a_hi.guard = None;
                    } else {
                        let (masks, guard) = predicate_parts(&em.host.module, e_lo);
                        let mut preds = build_lane_bit_predicates_em(&mut em, may_be_absent, offset, &masks, guard)?;
                        if a_lo.space == MemSpace::Private {
                            conjoin_private_bounds(&mut em, offset, &a_lo, orig_private_words, &mut preds)?;
                            let shift = orig_private_words.checked_mul(4).and_then(|b| i32::try_from(b).ok())
                                .ok_or_else(|| refuse(Phase::Wave, "private offset overflow"))?;
                            if let Address::Offset { constant, .. } = &mut a_hi.address {
                                *constant = constant.checked_add(shift).ok_or_else(|| refuse(Phase::Wave, "private offset overflow"))?;
                            }
                            any_private = true;
                        }
                        a_lo.guard = Some(preds[0]);
                        a_lo.lanes = ExecMask(entry_exec);
                        em.host.module.values[e_lo.index()].op = Op::Mem(Box::new(a_lo));
                        em.host.module.values[e_lo.index()].guard = None;
                        a_hi.after = EffectId(e_lo);
                        a_hi.guard = Some(preds[1]);
                        a_hi.lanes = ExecMask(entry_exec);
                    }
                    Op::Mem(Box::new(a_hi))
                }
                Op::Io(orig_io) => {
                    let (mut io_lo, mut io_hi) = ((*orig_io).clone(), (*orig_io).clone());
                    if let Some(g) = &mut io_hi.guard {
                        *g = em.host.try_high_of(*g)?;
                    }
                    match &mut io_hi.op {
                        IoOp::Export { data, .. } => { for d in data { *d = em.host.try_high_of(*d)?; } }
                        IoOp::Kill { condition } => {
                            if let Some(c) = condition { *c = em.host.try_high_of(*c)?; }
                            if may_be_absent[0] && let IoOp::Kill { condition: c0 } = &mut io_lo.op { conjoin_kill_exists(&mut em, offset, 0, c0); }
                            if may_be_absent[1] { conjoin_kill_exists(&mut em, offset, 1, condition); }
                        }
                        IoOp::Demote | IoOp::VertexFetch { .. } => {}
                        IoOp::Barrier { .. } | IoOp::GsAllocReq { .. } => unreachable!(),
                    }
                    em.host.module.values[e_lo.index()].op = Op::Io(Box::new(io_lo));
                    io_hi.after = EffectId(e_lo);
                    Op::Io(Box::new(io_hi))
                }
                _ => unreachable!(),
            };
            em.host.half_origin[e_lo.index()].owner = SliceOwner::Slice(0);
            em.new_insts.push(e_lo);
            let e_hi = em.emit(offset, Ty::Effect, e_hi_op, SliceOwner::Slice(1));
            pending_splice = Some((e_lo, e_hi));
            if let (Some(_), Some(hi)) = (loaded_lo, loaded_hi)
                && matches!(em.host.module.values[hi.index()].op, Op::Loaded(EffectId(e)) if e == e_lo)
            {
                em.host.module.values[hi.index()].op = Op::Loaded(EffectId(e_hi));
            }
        }
        em.finish(bi);
        if let Some(pair) = pending_splice {
            deferred_succ_patches.push(pair);
        }
        for (old_eff, new_eff) in deferred_succ_patches {
            patch_succ_effect_phis(&mut host.module, block, old_eff, new_eff);
        }
    }
    if host.module.stage == HwStage::Ms {
        let orig_blocks = host.module.blocks.len();
        let mut jobs_by_block: Vec<(BlockId, Vec<ValueId>)> = Vec::new();
        for bi in 0..orig_blocks {
            let jobs: Vec<ValueId> = host.module.blocks[bi].instructions.iter().copied().filter(|&id| {
                !host.is_lowered_serial_effect(id)
                    && !lowered_coalesced.contains(&id)
                    && !broadcasts.contains(&id)
                    && matches!(&host.module.values[id.index()].op, Op::Io(io) if matches!(io.op, IoOp::Export { .. }) && data_export(&io.op))
            }).collect();
            if !jobs.is_empty() { jobs_by_block.push((BlockId(bi), jobs)); }
        }
        for (orig_block, jobs) in jobs_by_block {
            let mut cur_block = ensure_not_loop_header_host(host, orig_block, blocks.as_deref_mut())?;
            for e_lo in jobs {
                cur_block = lower_one_mesh_export(host, &mut consts, entry_exec, may_be_absent, cur_block, e_lo, blocks.as_deref_mut())?;
            }
        }
    }
    if any_private {
        host.module.private_words = orig_private_words.checked_mul(2)
            .ok_or_else(|| refuse(Phase::Wave, "private allocation overflow"))?;
    }
    Ok(())
}

pub(in crate::v2) fn verify_single_owner_postconditions(
    host: &HostModule, pairs: Option<&PairPlan>, lowered_coalesced: &FxSet<ValueId>,
    broadcasts: &FxSet<ValueId>,
) -> Result<(), V2Error> {
    host.verify()?;
    if !host.lowering_meta.single_owner_values { return Ok(()); }
    let m = &host.module;
    let paired = host.model == WaveModel::LanePairs;
    let mut bcast_stored: FxSet<ValueId> = FxSet::default();
    for (i, v) in m.values.iter().enumerate() {
        let id = ValueId(i as u32);
        match &v.op {
            Op::Host(HostOp::LeaderBroadcastStore { after, .. }) => { bcast_stored.insert(after.0); }
            Op::Mask(MaskOp::LaneBit, _) if paired => return Err(refuse(Phase::Wave, "unlowered MaskOp::LaneBit after single-owner lowering")),
            Op::Host(HostOp::LaneExists { .. }) if paired => return Err(refuse(Phase::Wave, "unlowered LaneExists after single-owner lowering")),
            Op::Host(HostOp::PairBallot { .. }) if paired => return Err(refuse(Phase::Wave, "unlowered PairBallot after single-owner lowering")),
            Op::Sys(SysValue::LocalId(_) | SysValue::WaveInGroup | SysValue::GroupInfo) if paired => {
                return Err(refuse(Phase::Wave, "unlowered group-relative SysValue after single-owner lowering"));
            }
            Op::Loaded(EffectId(eff)) if paired => {
                if let Some(&hi) = host.high_twin.get(&id)
                    && !matches!(m.values[hi.index()].op, Op::Loaded(EffectId(e_hi)) if e_hi != *eff)
                {
                    return Err(refuse(Phase::Wave, "unlowered dual-half loaded twin after single-owner lowering"));
                }
            }
            _ => {}
        }
    }
    if paired {
        if let Some(p) = pairs {
            for &g in &p.coalesced {
                let covered = lowered_coalesced.contains(&g) || (0..m.values.len()).any(|i| {
                    let id = ValueId(i as u32);
                    host.guest_key(id) == Some(g) && lowered_coalesced.contains(&id)
                });
                if !covered { return Err(refuse(Phase::Wave, "unlowered coalesced add after single-owner lowering")); }
            }
        }
        for &b in broadcasts {
            if !bcast_stored.contains(&b) { return Err(refuse(Phase::Wave, "unlowered leader broadcast load after single-owner lowering")); }
        }
        if m.stage == HwStage::Ms {
            let entry_exec = entry_exec_of(m)?;
            let mut val_block: Vec<Option<BlockId>> = vec![None; m.values.len()];
            for (bi, b) in m.blocks.iter().enumerate() {
                for &id in &b.instructions { val_block[id.index()] = Some(BlockId(bi)); }
            }
            for (i, v) in m.values.iter().enumerate() {
                let Op::Io(io) = &v.op else { continue };
                let IoOp::Export { slot, .. } = &io.op else { continue };
                if !data_export(&io.op) {
                    if slot.is_some() {
                        return Err(refuse(Phase::Wave, "non-data mesh export carries slot"));
                    }
                    continue;
                }
                let id = ValueId(i as u32);
                let Some(SliceOwner::Slice(half)) = host.origin_of(id).map(|o| o.owner) else {
                    return Err(refuse(Phase::Wave, "mesh export must carry SliceOwner::Slice(half)"));
                };
                if half >= 2 || io.lanes != ExecMask(entry_exec) {
                    return Err(refuse(Phase::Wave, "mesh export invalid half or lanes"));
                }
                let Some(slot_id) = *slot else {
                    return Err(refuse(Phase::Wave, "mesh export missing slot"));
                };
                let slot_ok = m.values.get(slot_id.index()).is_some_and(|s| matches!(s.op, Op::Host(HostOp::LogicalIndex { half: h }) if h == half));
                let blk = val_block[i];
                let guarded = blk.is_some_and(|eb| {
                    m.blocks.iter().any(|b| {
                        matches!(
                            b.terminator,
                            Terminator::If { condition, yes, .. }
                                if yes.to == eb && m.values.get(condition.index()).is_some_and(|c| c.ty == Ty::BOOL)
                        )
                    })
                });
                if !slot_ok || !guarded {
                    return Err(refuse(Phase::Wave, "mesh export slot or active predicate mismatch"));
                }
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests;
