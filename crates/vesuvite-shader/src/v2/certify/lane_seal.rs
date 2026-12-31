use super::super::cfg::BlockId;
use super::super::contracts::{Phase, V2Error, WaveModel, refuse};
use super::super::host::{HostLivenessOpts, HostModule, SliceOwner};
use super::super::ir::{
    Args, CmpOp, FetchGate, FxMap, HostOp, IntOp, LaneOp, MaskOp, Module, Op, Scalar, Ty,
    UnlaunchedGate, Value, ValueId, Width,
};
use super::super::wave::RoutePlan;
use super::super::wave::dependence::{
    self, HostLaneCache, LaneSet, PIN_DEPTH, Pin, PixelReduction, UnlaunchedSource,
};
use crate::HwStage;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct SealOutcome {
    pub(super) changed: bool,
    pub(super) has_live_refusal: bool,
}

#[derive(Clone, Copy)]
enum UnlaunchedDecision {
    Run,
    Launched(u64),
    Refuse(&'static str),
}

#[derive(Clone, Copy)]
enum SealAction {
    Const(u64),
    CopySrc(ValueId),
    LaunchGated(u64),
    SafeFallback { set: ValueId },
    Fetch(UnlaunchedDecision),
    Refuse(&'static str),
}

struct PendingAction {
    block: BlockId,
    exec: ValueId,
    lane_v: ValueId,
    action: SealAction,
}

#[derive(Clone, Copy)]
enum PeelRef {
    Existing(ValueId),
    New(usize),
}

struct PlannedPeel {
    orig: ValueId,
    refs: Vec<PeelRef>,
}

struct PendingPin {
    lane_v: ValueId,
    block: BlockId,
    empty: Option<u64>,
    root: PeelRef,
    planned: Vec<PlannedPeel>,
}

struct LaneEmitter<'a> {
    host: &'a mut HostModule,
    block: BlockId,
    pos: usize,
    offset: usize,
    owner: SliceOwner,
}

impl<'a> LaneEmitter<'a> {
    fn before(host: &'a mut HostModule, block: BlockId, v: ValueId) -> Result<Self, V2Error> {
        let pos = host.module.blocks[block.0]
            .instructions
            .iter()
            .position(|&id| id == v)
            .ok_or_else(|| refuse(Phase::Wave, "lane op missing from block"))?;
        let offset = host.module.values[v.index()].offset;
        let owner = host.origin_of(v).map_or(SliceOwner::Shared, |o| o.owner);
        Ok(Self { host, block, pos, offset, owner })
    }

    fn emit(&mut self, ty: Ty, op: Op) -> ValueId {
        let val = Value { offset: self.offset, ty, op, guard: None };
        let id = self.host.push_value(self.block, self.pos, val, self.owner);
        self.pos += 1;
        id
    }

    fn u32_c(&mut self, k: u64) -> ValueId {
        self.emit(Ty::U32, Op::Bits(k))
    }

    fn cmp(&mut self, op: CmpOp, a: ValueId, b: ValueId) -> ValueId {
        self.emit(Ty::BOOL, Op::Int(IntOp::Cmp { op, signed: false }, Args::new(&[a, b])))
    }

    fn const_op(&mut self, ty: Ty, k: u64) -> Op {
        let guest = self.host.module.guest;
        if let Ty::V(s, n) = ty
            && ty.bits().is_some_and(|b| b > 64)
        {
            let w = s.bits();
            let elem_ty = Ty::S(s);
            let mut parts = Vec::with_capacity(usize::from(n));
            for i in 0..u32::from(n) {
                let bits = mask_const_bits(elem_ty, guest, k.checked_shr(i * w).unwrap_or(0));
                parts.push(self.emit(elem_ty, Op::Bits(bits)));
            }
            return Op::Compose(parts);
        }
        Op::Bits(mask_const_bits(ty, guest, k))
    }

    fn const_val(&mut self, ty: Ty, k: u64) -> ValueId {
        let op = self.const_op(ty, k);
        self.emit(ty, op)
    }

    fn first_lane(&mut self, mask: ValueId, zero: ValueId) -> ValueId {
        let lsb = self.emit(Ty::U32, Op::Mask(MaskOp::FindLsb, Args::new(&[mask])));
        let m1 = self.u32_c(u64::from(u32::MAX));
        let none = self.cmp(CmpOp::Eq, lsb, m1);
        self.emit(Ty::U32, Op::Select { condition: none, yes: zero, no: lsb })
    }
}

fn mask_const_bits(ty: Ty, guest: Width, k: u64) -> u64 {
    match ty {
        Ty::S(Scalar::Bool) => u64::from(k != 0),
        Ty::Mask => {
            let width = guest.lanes();
            if width >= 64 { k } else { k & ((1u64 << width) - 1) }
        }
        _ => match ty.bits() {
            Some(width) if width < 64 => k & ((1u64 << width) - 1),
            _ => k,
        },
    }
}

// Lowers wave::dependence decisions for every placed Op::Lane directly into explicit IR.
pub(super) fn seal_lane_ops(host: &mut HostModule, route: &RoutePlan) -> Result<SealOutcome, V2Error> {
    if !host.module.values.iter().any(|v| matches!(v.op, Op::Lane(..))) {
        host.lowering_meta.lanes_sealed = true;
        return Ok(SealOutcome::default());
    }
    let (actions, pending_pins) = {
        let m = &host.module;
        let model = host.model;
        let mut value_block = vec![u32::MAX; m.values.len()];
        for (bi, blk) in m.blocks.iter().enumerate() {
            for &id in &blk.instructions {
                value_block[id.index()] = bi as u32;
            }
        }
        let mut lane_cache = HostLaneCache::default();
        let reductions = match model {
            WaveModel::Native(w) if w == m.guest => dependence::reductions(m),
            WaveModel::LowHalfLaunched => dependence::reductions(m),
            WaveModel::IndependentHalves if !dependence::compute(m.stage) || dependence::low_half_only(m) => {
                dependence::reductions(m)
            }
            WaveModel::Native(_)
            | WaveModel::WidthIndependent
            | WaveModel::IndependentHalves
            | WaveModel::LanePairs
            | WaveModel::SplitExchange
            | WaveModel::Threads => FxMap::default(),
        };
        let mut actions: Vec<PendingAction> = Vec::new();
        let mut pending_pins: Vec<PendingPin> = Vec::new();
        for (bi, blk) in m.blocks.iter().enumerate() {
            let block = BlockId(bi);
            let exec = blk.exec.0;
            for &v in &blk.instructions {
                let &Op::Lane(lop, ref args) = &m.values[v.index()].op else {
                    continue;
                };
                let a = args.as_slice();
                if let LaneOp::Read = lop
                    && let Some(&k) = route.pinned.constants.get(&v)
                {
                    let action = if !dependence::later_waves_launch(m) {
                        SealAction::Const(k)
                    } else {
                        SealAction::LaunchGated(k)
                    };
                    actions.push(PendingAction { block, exec, lane_v: v, action });
                    continue;
                }
                if matches!(lop, LaneOp::Read | LaneOp::ReadFirst)
                    && let Some(action) = plan_host_lane_read(
                        m, model, &reductions, &route.pinned.settled, &mut lane_cache, &value_block, bi, exec, v, lop, a,
                    )
                {
                    actions.push(PendingAction { block, exec, lane_v: v, action });
                    continue;
                }
                match lop {
                    LaneOp::Read => {
                        if let Some(&p) = route.pinned.reads.get(&v) {
                            let (mut memo, mut planned) = (FxMap::default(), Vec::new());
                            match plan_pin(m, &route.pinned.settled, p.lanes, a[0], &mut memo, &mut planned, PIN_DEPTH * 4) {
                                Ok(root) => pending_pins.push(PendingPin { lane_v: v, block, empty: p.empty, root, planned }),
                                Err(msg) => actions.push(PendingAction { block, exec, lane_v: v, action: SealAction::Refuse(msg) }),
                            }
                        }
                    }
                    LaneOp::Bpermute => {
                        let g = plan_fetch(m, model, exec, v, a[1], lop, "fetch-inactive bpermute may read a lane the host never runs");
                        actions.push(PendingAction { block, exec, lane_v: v, action: SealAction::Fetch(g) });
                    }
                    LaneOp::Dpp { .. } => {
                        let g = plan_fetch(m, model, exec, v, a[0], lop, "fetch-inactive DPP may read a lane the host never runs");
                        actions.push(PendingAction { block, exec, lane_v: v, action: SealAction::Fetch(g) });
                    }
                    LaneOp::Swizzle(_) => {
                        let g = plan_fetch(m, model, exec, v, a[0], lop, "swizzle may read a lane the host never runs");
                        actions.push(PendingAction { block, exec, lane_v: v, action: SealAction::Fetch(g) });
                    }
                    LaneOp::Permlane16 { .. } => {
                        let g = plan_fetch(m, model, exec, v, a[0], lop, "fetch-inactive permlane may read a lane the host never runs");
                        actions.push(PendingAction { block, exec, lane_v: v, action: SealAction::Fetch(g) });
                    }
                    LaneOp::ReadFirst | LaneOp::Write | LaneOp::Permute => {}
                }
            }
        }
        (actions, pending_pins)
    };

    let mut changed = false;
    for pin in pending_pins {
        apply_pin(host, pin)?;
        changed = true;
    }

    let mut pending_refusals: Vec<(BlockId, ValueId, &'static str)> = Vec::new();
    for item in actions {
        match item.action {
            SealAction::Refuse(msg) => pending_refusals.push((item.block, item.lane_v, msg)),
            SealAction::Const(k) => {
                lower_const(host, item.block, item.lane_v, k)?;
                changed = true;
            }
            SealAction::CopySrc(src) => {
                host.module.values[item.lane_v.index()].op = Op::Bitcast(src);
                host.module.values[item.lane_v.index()].guard = None;
                changed = true;
            }
            SealAction::SafeFallback { set } => {
                lower_safe_fallback(host, item.block, item.exec, item.lane_v, set)?;
                changed = true;
            }
            SealAction::LaunchGated(k) => {
                lower_launch_gated(host, item.block, item.lane_v, k)?;
                changed = true;
            }
            SealAction::Fetch(decision) => {
                let Op::Lane(lop, args) = host.module.values[item.lane_v.index()].op.clone() else {
                    return Err(refuse(Phase::Wave, "expected lane op for fetch lowering"));
                };
                if let UnlaunchedDecision::Refuse(msg) = decision
                    && !matches!(lop, LaneOp::Permlane16 { fetch_inactive: false, bound_ctrl: false, .. })
                {
                    pending_refusals.push((item.block, item.lane_v, msg));
                } else {
                    let unlaunched = match decision {
                        UnlaunchedDecision::Run | UnlaunchedDecision::Refuse(_) => UnlaunchedGate::Run,
                        UnlaunchedDecision::Launched(k) => UnlaunchedGate::Launched(k),
                    };
                    let gate = FetchGate { exec: lop.fetch_needs_exec().then_some(item.exec), unlaunched };
                    host.module.values[item.lane_v.index()].op = Op::Host(HostOp::LaneFetch { op: lop, args, gate });
                    host.module.values[item.lane_v.index()].guard = None;
                    changed = true;
                }
            }
        }
    }

    let mut has_live_refusal = false;
    if !pending_refusals.is_empty() {
        let live = host.entry_liveness(HostLivenessOpts::EMIT, None);
        let mut live_refusals = Vec::new();
        for (block, v, msg) in pending_refusals {
            if live[v.index()] { live_refusals.push((block, v, msg)); } else { lower_const(host, block, v, 0)?; changed = true; }
        }
        for (root, (block, v, msg)) in root_live_refusals(&host.module, &live_refusals).into_iter().zip(live_refusals) {
            if root {
                (host.module.values[v.index()].op, host.module.values[v.index()].guard) = (Op::Refused(msg), None);
                (has_live_refusal, changed) = (true, true);
            } else if let Op::Lane(
                lop @ (LaneOp::Bpermute | LaneOp::Dpp { .. } | LaneOp::Swizzle(_) | LaneOp::Permlane16 { .. }),
                args,
            ) = host.module.values[v.index()].op.clone()
            {
                let gate = FetchGate {
                    exec: lop.fetch_needs_exec().then_some(host.module.blocks[block.0].exec.0),
                    unlaunched: UnlaunchedGate::Run,
                };
                (host.module.values[v.index()].op, host.module.values[v.index()].guard) =
                    (Op::Host(HostOp::LaneFetch { op: lop, args, gate }), None);
                changed = true;
            }
        }
    }
    host.lowering_meta.lanes_sealed = true;
    Ok(SealOutcome { changed, has_live_refusal })
}

fn root_live_refusals(m: &Module, live: &[(BlockId, ValueId, &'static str)]) -> Vec<bool> {
    if live.len() <= 1 { return vec![true; live.len()]; }
    let (none, many) = (u32::MAX, u32::MAX - 1);
    let (mut id_of, mut src) = (vec![none; m.values.len()], vec![none; m.values.len()]);
    for (i, &(_, v, _)) in live.iter().enumerate() { id_of[v.index()] = i as u32; }
    let mut progress = true;
    while std::mem::take(&mut progress) {
        for (u, val) in m.values.iter().enumerate() {
            let mut cur = src[u];
            let mut absorb = |x: ValueId| {
                let (id, s) = (id_of[x.index()], src[x.index()]);
                let inc = if id == none { s } else if s == none || s == id { id } else { many };
                if inc != none && cur != many { cur = if cur == none || cur == inc { inc } else { many }; }
            };
            val.op.for_each_operand(&mut absorb);
            if let Some(g) = val.guard { absorb(g.0); }
            if cur != src[u] { (src[u], progress) = (cur, true); }
        }
    }
    let mut roots: Vec<bool> = live.iter().enumerate().map(|(i, &(_, v, _))| src[v.index()] == none || src[v.index()] == i as u32).collect();
    if !roots.iter().any(|&r| r) { roots[0] = true; }
    roots
}

fn lower_const(host: &mut HostModule, block: BlockId, v: ValueId, k: u64) -> Result<(), V2Error> {
    let ty = host.module.values[v.index()].ty;
    let op = if matches!(ty, Ty::V(_, _)) && ty.bits().is_some_and(|b| b > 64) {
        LaneEmitter::before(host, block, v)?.const_op(ty, k)
    } else {
        Op::Bits(mask_const_bits(ty, host.module.guest, k))
    };
    host.module.values[v.index()].op = op;
    host.module.values[v.index()].guard = None;
    Ok(())
}

fn apply_pin(host: &mut HostModule, pin: PendingPin) -> Result<(), V2Error> {
    let v_ty = host.module.values[pin.lane_v.index()].ty;
    let mut em = if !pin.planned.is_empty() || pin.empty.is_some() {
        Some(LaneEmitter::before(host, pin.block, pin.lane_v)?)
    } else {
        None
    };
    let value = if pin.planned.is_empty() {
        match pin.root {
            PeelRef::Existing(id) => id,
            PeelRef::New(_) => unreachable!(),
        }
    } else {
        let em = em.as_mut().expect("emitter initialized");
        let mut created = Vec::with_capacity(pin.planned.len());
        for node in pin.planned {
            let orig = &em.host.module.values[node.orig.index()];
            let val = Value { offset: orig.offset, ty: orig.ty, op: orig.op.clone(), guard: None };
            let id = em.host.push_value(em.block, em.pos, val, em.owner);
            if !em.host.mem_meta.desc_repr.is_empty() {
                em.host.mem_meta.desc_repr[id.index()] = em.host.mem_meta.desc_repr[node.orig.index()];
            }
            if !em.host.mem_meta.desc_flags.is_empty() {
                em.host.mem_meta.desc_flags[id.index()] = em.host.mem_meta.desc_flags[node.orig.index()];
            }
            let mut idx = 0usize;
            em.host.module.for_each_value_use_mut(id, |_, slot| {
                *slot = match node.refs[idx] {
                    PeelRef::Existing(existing) => existing,
                    PeelRef::New(n) => created[n],
                };
                idx += 1;
            });
            debug_assert_eq!(idx, node.refs.len());
            created.push(id);
            em.pos += 1;
        }
        match pin.root {
            PeelRef::Existing(id) => id,
            PeelRef::New(n) => created[n],
        }
    };
    match pin.empty {
        None => {
            let new_op = match host.module.values[value.index()].op {
                Op::Bits(k) if host.module.values[value.index()].ty == v_ty => Op::Bits(k),
                _ => Op::Bitcast(value),
            };
            host.module.values[pin.lane_v.index()].op = new_op;
            host.module.values[pin.lane_v.index()].guard = None;
        }
        Some(k) => {
            let em = em.as_mut().expect("emitter initialized");
            let index = match &em.host.module.values[pin.lane_v.index()].op {
                Op::Lane(LaneOp::Read, a) => a.as_slice()[1],
                _ => return Err(refuse(Phase::Wave, "pinned lane read op mismatch")),
            };
            let m63 = em.u32_c(63);
            let k32 = em.u32_c(32);
            let lane = em.emit(Ty::U32, Op::Int(IntOp::And, Args::new(&[index, m63])));
            let launched = em.cmp(CmpOp::Lt, lane, k32);
            let unlaunched = em.const_val(v_ty, k);
            em.host.module.values[pin.lane_v.index()].op =
                Op::Select { condition: launched, yes: value, no: unlaunched };
            em.host.module.values[pin.lane_v.index()].guard = None;
        }
    }
    Ok(())
}

fn lower_safe_fallback(
    host: &mut HostModule,
    block: BlockId,
    exec: ValueId,
    v: ValueId,
    set: ValueId,
) -> Result<(), V2Error> {
    let (src, index) = match &host.module.values[v.index()].op {
        Op::Lane(LaneOp::Read, a) => (a.as_slice()[0], a.as_slice()[1]),
        _ => return Err(refuse(Phase::Wave, "safe fallback on non-read lane op")),
    };
    let sty = host.module.values[set.index()].ty;
    let mut em = LaneEmitter::before(host, block, v)?;
    let any = if sty == Ty::Mask {
        em.emit(Ty::BOOL, Op::Mask(MaskOp::Any, Args::new(&[set])))
    } else {
        let z = em.const_val(sty, 0);
        em.cmp(CmpOp::Neq, set, z)
    };
    let z = em.u32_c(0);
    let first = em.first_lane(exec, z);
    let lane = em.emit(Ty::U32, Op::Select { condition: any, yes: index, no: first });
    em.host.module.values[v.index()].op = Op::Lane(LaneOp::Read, Args::new(&[src, lane]));
    em.host.module.values[v.index()].guard = None;
    Ok(())
}

fn lower_launch_gated(host: &mut HostModule, block: BlockId, v: ValueId, k: u64) -> Result<(), V2Error> {
    let (src, index) = match &host.module.values[v.index()].op {
        Op::Lane(LaneOp::Read, a) => (a.as_slice()[0], a.as_slice()[1]),
        _ => return Err(refuse(Phase::Wave, "launch-gated read on non-read lane op")),
    };
    let v_ty = host.module.values[v.index()].ty;
    let guest = host.module.guest;
    let mut em = LaneEmitter::before(host, block, v)?;
    let mask = em.u32_c(u64::from(guest.lanes() - 1));
    let l = em.emit(Ty::U32, Op::Int(IntOp::And, Args::new(&[index, mask])));
    let launch = em.emit(Ty::Mask, Op::Mask(MaskOp::Launch, Args::new(&[])));
    let z = em.u32_c(0);
    let one = em.u32_c(1);
    let on = match guest {
        Width::W32 => {
            let word = em.emit(Ty::U32, Op::Mask(MaskOp::ToBits, Args::new(&[launch])));
            let sh = em.emit(Ty::U32, Op::Int(IntOp::Lshr, Args::new(&[word, l])));
            let bit = em.emit(Ty::U32, Op::Int(IntOp::And, Args::new(&[sh, one])));
            em.cmp(CmpOp::Neq, bit, z)
        }
        Width::W64 => {
            let lo = em.emit(Ty::U32, Op::Mask(MaskOp::Half { high: false }, Args::new(&[launch])));
            let hi = em.emit(Ty::U32, Op::Mask(MaskOp::Half { high: true }, Args::new(&[launch])));
            let k32 = em.u32_c(32);
            let is_hi = em.cmp(CmpOp::Ge, l, k32);
            let word = em.emit(Ty::U32, Op::Select { condition: is_hi, yes: hi, no: lo });
            let m31 = em.u32_c(31);
            let sh = em.emit(Ty::U32, Op::Int(IntOp::And, Args::new(&[l, m31])));
            let b = em.emit(Ty::U32, Op::Int(IntOp::Lshr, Args::new(&[word, sh])));
            let bit = em.emit(Ty::U32, Op::Int(IntOp::And, Args::new(&[b, one])));
            em.cmp(CmpOp::Neq, bit, z)
        }
    };
    let first = em.first_lane(launch, z);
    let safe = em.emit(Ty::U32, Op::Select { condition: on, yes: l, no: first });
    let at = em.emit(v_ty, Op::Lane(LaneOp::Read, Args::new(&[src, safe])));
    let unlaunched = em.const_val(v_ty, k);
    em.host.module.values[v.index()].op = Op::Select { condition: on, yes: at, no: unlaunched };
    em.host.module.values[v.index()].guard = None;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn plan_host_lane_read<'a>(
    m: &'a Module,
    model: WaveModel,
    reductions: &FxMap<ValueId, PixelReduction>,
    settled: &[bool],
    lane_cache: &mut HostLaneCache<'a>,
    value_block: &[u32],
    b: usize,
    exec: ValueId,
    v: ValueId,
    lop: LaneOp,
    a: &[ValueId],
) -> Option<SealAction> {
    if !dependence::host_may_lack(m, model) {
        return None;
    }
    let src = a[0];
    if reductions.get(&src).is_some_and(|r| r.uniform())
        || settled.get(src.index()).copied().unwrap_or(false)
    {
        return Some(SealAction::CopySrc(src));
    }
    let (mask, never_empty) = match (lop, a.get(1)) {
        (LaneOp::ReadFirst, _) => (Some(exec), true),
        (_, Some(&index)) => {
            let below = dependence::compute(m.stage)
                && dependence::bits_of(m, index)
                    .zip(dependence::unlaunched_from(m))
                    .is_some_and(|(k, r)| k & u64::from(m.guest.lanes() - 1) < u64::from(r));
            if below {
                return None;
            }
            if let Some((g, _)) = lane_cache.first_or_launched_first(m, index, b) {
                (Some(g), true)
            } else {
                let s = dependence::index_lanes(m, index).and_then(|(_, s, _)| s);
                (s, s.is_some_and(|s| lane_cache.wave_nonempty(m, s, b)))
            }
        }
        _ => (None, false),
    };
    let refusal = if m.stage == HwStage::Ps {
        "lane read of a pixel lane the host may not run"
    } else {
        "lane read of a lane a partial host wave may not run"
    };
    if lane_cache.demoted_before(m, v) {
        return Some(SealAction::Refuse(refusal));
    }
    if let Some(s) = mask.filter(|&s| dependence::launched_mask(m, s)) {
        if never_empty {
            return None;
        }
        if dependence::lane_set(m, s)
            && dependence::launched_mask(m, exec)
            && (lane_cache.dead_when_empty(m, v, s)
                || lane_cache.helper_only_when_empty(m, v, s, value_block))
        {
            return Some(SealAction::SafeFallback { set: s });
        }
    }
    match (lop, a.get(1), dependence::never_launched(m, src)) {
        (LaneOp::Read, Some(_), Some(k)) => Some(SealAction::LaunchGated(k)),
        _ => Some(SealAction::Refuse(refusal)),
    }
}

fn plan_pin(
    m: &Module,
    settled: &[bool],
    set: LaneSet,
    x: ValueId,
    memo: &mut FxMap<ValueId, PeelRef>,
    planned: &mut Vec<PlannedPeel>,
    depth: u32,
) -> Result<PeelRef, &'static str> {
    if let Some(&id) = memo.get(&x) {
        return Ok(id);
    }
    if matches!(m.values[x.index()].op, Op::Bits(_)) || settled.get(x.index()).copied().unwrap_or(false) {
        return Ok(PeelRef::Existing(x));
    }
    let Some(depth) = depth.checked_sub(1) else {
        return Err("pinned lane value deeper than F proved");
    };
    let res = match dependence::pin(m, set, x) {
        Pin::Arm(y) => plan_pin(m, settled, set, y, memo, planned, depth)?,
        Pin::Peel => {
            let orig_ops: Vec<ValueId> = m.values[x.index()].op.operands().collect();
            let mut refs = Vec::with_capacity(orig_ops.len());
            let mut changed = false;
            for o in orig_ops {
                let r = plan_pin(m, settled, set, o, memo, planned, depth)?;
                if !matches!(r, PeelRef::Existing(id) if id == o) {
                    changed = true;
                }
                refs.push(r);
            }
            if !changed {
                PeelRef::Existing(x)
            } else {
                let idx = planned.len();
                planned.push(PlannedPeel { orig: x, refs });
                PeelRef::New(idx)
            }
        }
        Pin::Leaf => return Err("pinned lane value reaches an unsettled leaf"),
    };
    memo.insert(x, res);
    Ok(res)
}

fn plan_fetch(
    m: &Module, model: WaveModel, exec: ValueId, v: ValueId, src: ValueId,
    lop: LaneOp, refusal: &'static str,
) -> UnlaunchedDecision {
    let sources_run = if lop.fetch_needs_exec() {
        !dependence::host_may_lack(m, model) || dependence::launched_mask(m, exec)
    } else {
        dependence::fetch_op_sources_run(m, model, lop)
    };
    if sources_run {
        UnlaunchedDecision::Run
    } else {
        unlaunched_gate(m, v, src, refusal)
    }
}

fn unlaunched_gate(m: &Module, v: ValueId, src: ValueId, refusal: &'static str) -> UnlaunchedDecision {
    match dependence::unlaunched_source(m, v, src) {
        Some(UnlaunchedSource::Unread) => UnlaunchedDecision::Run,
        Some(UnlaunchedSource::Const(k)) => UnlaunchedDecision::Launched(k),
        None => UnlaunchedDecision::Refuse(refusal),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::v2::certify::{CertifiedRoute, Convergence, EntryFp32Mode, Remap};
    use crate::v2::cfg::{Edge, StructuredNode, Terminator};
    use crate::v2::host::{HostLoweringMeta, HostMemMeta, LoweredRendezvousIf};
    use crate::v2::ir::{DppCtrl, ExecMask, Input, IoAccess, IoOp, SysValue};
    use crate::v2::wave::barriers::BarrierPlan;
    use crate::v2::wave::build::{Build, args, caps, cmp_lt, global_store, lds_store, options};
    use crate::v2::wave::dependence::{PinnedRead, PinnedReads};
    use crate::v2::wave::lower::wave_ops::lower_post_seal_vote_any;
    use crate::v2::wave::Fp32Plan;

    fn host_for(m: Module, model: WaveModel) -> HostModule {
        let width = match model { WaveModel::Native(w) => w, _ => Width::W32 };
        let physical = matches!(m.stage, HwStage::Cs | HwStage::Ms).then(|| m.workgroup_size.unwrap());
        let chunks = if model == WaveModel::SplitExchange { m.guest.lanes() / width.lanes() } else { 1 };
        HostModule {
            module: m, width, model, physical, chunks, converges: true, scratch: None,
            lowered_rendezvous: Vec::new(), lowered_rendezvous_loops: Vec::new(),
            half_origin: Vec::new(), high_twin: FxMap::default(),
            lowered_serial_stores: Vec::new(), lowered_serial_atomics: Vec::new(),
            mem_meta: HostMemMeta::default(),
            lowering_meta: HostLoweringMeta { predicates_lowered: true, ..HostLoweringMeta::default() },
        }
    }

    fn route_for(model: WaveModel, physical: Option<[u32; 3]>, pinned: PinnedReads) -> RoutePlan {
        RoutePlan {
            model, pin: None, remap: Remap::Identity, physical, convergence: Convergence::Maximal,
            quad_derivatives: false, barriers: BarrierPlan::default(), dead: Vec::new(),
            fp32: Fp32Plan { mode: EntryFp32Mode::Unconstrained, sites: Vec::new(), software: Vec::new() },
            pairs: None, exchange: None, native_lds: Default::default(), refused_first: None, choice: None, zero_init_workgroup_memory: false, pinned, threads: Default::default(),
        }
    }

    fn seal_with(m: Module, model: WaveModel, pinned: PinnedReads) -> (HostModule, SealOutcome) {
        let physical = matches!(m.stage, HwStage::Cs | HwStage::Ms).then(|| m.workgroup_size.unwrap());
        let mut h = host_for(m, model);
        let r = route_for(model, physical, pinned);
        let out = seal_lane_ops(&mut h, &r).unwrap();
        (h, out)
    }

    fn dpp_mirror(fetch_inactive: bool) -> LaneOp {
        LaneOp::Dpp { ctrl: DppCtrl::RowMirror, row_mask: 15, bank_mask: 15, bound_ctrl: true, fetch_inactive }
    }

    fn jump_raw_exec(b: &mut Build) -> (usize, ValueId) {
        let at = b.block();
        let raw_exec = b.value(0, Ty::Mask, Op::Bits(3));
        b.jump(0, at);
        if let Terminator::Jump(e) = &mut b.m.blocks[0].terminator { e.exec = ExecMask(raw_exec); }
        b.m.blocks[at].exec = ExecMask(raw_exec);
        b.effect_phi(at);
        (at, raw_exec)
    }

    #[test]
    fn direct_lowering_copy_const_and_launch_gated_verify() {
        let mut ps = Build::ps(Width::W32);
        let (u0, idx) = (ps.value(0, Ty::U32, Op::Input(Input::UserSgpr(0))), ps.value(0, Ty::U32, Op::Input(Input::UserSgpr(1))));
        let copy = ps.value(0, Ty::U32, Op::Lane(LaneOp::Read, args(&[u0, idx])));
        let addr = ps.value(0, Ty::U64, Op::Bits(0x1000));
        ps.effect(0, |a| global_store(a, addr, copy));
        let mut settled = vec![false; ps.m.values.len()];
        settled[u0.index()] = true;
        let (h, out) = seal_with(ps.m, WaveModel::Native(Width::W32), PinnedReads { settled, ..PinnedReads::default() });
        assert_eq!(out, SealOutcome { changed: true, has_live_refusal: false });
        assert_eq!(h.module.values[copy.index()].op, Op::Bitcast(u0));
        h.verify().unwrap();

        let mut c = Build::cs(Width::W64, [16, 1, 1]);
        let (lid, k40, z) = (c.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0))), c.value(0, Ty::U32, Op::Bits(40)), c.value(0, Ty::U32, Op::Bits(0)));
        let scalar_read = c.value(0, Ty::U32, Op::Lane(LaneOp::Read, args(&[lid, k40])));
        let v4 = c.value(0, Ty::V(Scalar::U32, 4), Op::Compose(vec![lid, lid, lid, lid]));
        let wide_read = c.value(0, Ty::V(Scalar::U32, 4), Op::Lane(LaneOp::Read, args(&[v4, k40])));
        let e0 = c.value(0, Ty::U32, Op::Extract { value: wide_read, index: 0 });
        let sum = c.value(0, Ty::U32, Op::Int(IntOp::Add, args(&[scalar_read, e0])));
        c.effect(0, |a| lds_store(a, z, sum));
        c.m.lds_bytes = 64;
        let mut pinned = PinnedReads::default();
        pinned.constants.extend([(scalar_read, 42), (wide_read, 0x1234_5678_9abc_def0)]);
        let (h, out) = seal_with(c.m, WaveModel::Native(Width::W64), pinned);
        assert!(out.changed);
        assert_eq!(h.module.values[scalar_read.index()].op, Op::Bits(42));
        assert!(matches!(&h.module.values[wide_read.index()].op, Op::Compose(p) if p.len() == 4));
        h.verify().unwrap();

        for (guest, wg) in [(Width::W32, [40, 1, 1]), (Width::W64, [70, 1, 1])] {
            let mut g = Build::cs(guest, wg);
            let (x, lane, z) = (g.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0))), g.value(0, Ty::U32, Op::Input(Input::UserSgpr(0))), g.value(0, Ty::U32, Op::Bits(0)));
            let read = g.value(0, Ty::U32, Op::Lane(LaneOp::Read, args(&[x, lane])));
            g.effect(0, |a| lds_store(a, z, read));
            g.m.lds_bytes = 64;
            let mut pinned = PinnedReads::default();
            pinned.constants.insert(read, 7);
            let (h, out) = seal_with(g.m, WaveModel::Native(guest), pinned);
            assert_eq!(out, SealOutcome { changed: true, has_live_refusal: false });
            assert!(matches!(h.module.values[read.index()].op, Op::Select { .. }));
            assert!(h.module.values.iter().any(|v| matches!(v.op, Op::Mask(MaskOp::Launch, _))));
            h.verify().unwrap();
        }
    }

    #[test]
    fn direct_lowering_pinned_with_and_without_empty_uses_host_lane_bit() {
        let mut b = Build::ps(Width::W64);
        let (settled_v, frag, k1) = (b.value(0, Ty::U32, Op::Input(Input::UserSgpr(0))), b.value(0, Ty::U32, Op::Sys(SysValue::FragCoord(0))), b.value(0, Ty::U32, Op::Bits(1)));
        let bit = b.value(0, Ty::BOOL, Op::Host(HostOp::LaneBit { mask: ValueId(0), half: 0 }));
        let sel = b.value(0, Ty::U32, Op::Select { condition: bit, yes: settled_v, no: frag });
        let sum = b.value(0, Ty::U32, Op::Int(IntOp::Add, args(&[sel, k1])));
        let idx = b.value(0, Ty::U32, Op::Mask(MaskOp::FindLsb, args(&[ValueId(0)])));
        let r_no_empty = b.value(0, Ty::U32, Op::Lane(LaneOp::Read, args(&[sum, idx])));
        let r_empty = b.value(0, Ty::U32, Op::Lane(LaneOp::Read, args(&[settled_v, idx])));
        let both = b.value(0, Ty::U32, Op::Int(IntOp::Add, args(&[r_no_empty, r_empty])));
        let addr = b.value(0, Ty::U64, Op::Bits(0x1000));
        b.effect(0, |a| global_store(a, addr, both));
        let mut pinned = PinnedReads { settled: vec![false; b.m.values.len()], ..PinnedReads::default() };
        (pinned.settled[settled_v.index()], pinned.settled[k1.index()]) = (true, true);
        pinned.reads.insert(r_no_empty, PinnedRead { source: sum, lanes: LaneSet::First(ValueId(0)), empty: None });
        pinned.reads.insert(r_empty, PinnedRead { source: settled_v, lanes: LaneSet::First(ValueId(0)), empty: Some(0x55) });
        let (h, out) = seal_with(b.m, WaveModel::IndependentHalves, pinned);
        assert_eq!(out, SealOutcome { changed: true, has_live_refusal: false });
        assert!(matches!(h.module.values[r_no_empty.index()].op, Op::Bitcast(_)));
        assert!(matches!(h.module.values[r_empty.index()].op, Op::Select { yes, .. } if yes == settled_v));
        h.verify().unwrap();
    }

    #[test]
    fn direct_lowering_safe_fallback_and_post_seal_vote_any() {
        for word_case in [false, true] {
            let mut b = Build::ps(Width::W32);
            let (x, u0) = (b.value(0, Ty::U32, Op::Sys(SysValue::FragCoord(0))), b.value(0, Ty::U32, Op::Input(Input::UserSgpr(0))));
            let lt = b.value(0, Ty::BOOL, cmp_lt(x, u0));
            let bal = b.value(0, Ty::Mask, Op::Mask(MaskOp::Ballot, args(&[lt])));
            let (read, index, gated) = if word_case {
                let (w0, w1) = (b.value(0, Ty::U32, Op::Mask(MaskOp::ToBits, args(&[ValueId(0)]))), b.value(0, Ty::U32, Op::Mask(MaskOp::ToBits, args(&[bal]))));
                let sw = b.value(0, Ty::U32, Op::Int(IntOp::And, args(&[w0, w1])));
                let (f, k31) = (b.value(0, Ty::U32, Op::Int(IntOp::FindLsb, args(&[sw]))), b.value(0, Ty::U32, Op::Bits(31)));
                let idx = b.value(0, Ty::U32, Op::Int(IntOp::And, args(&[f, k31])));
                let rd = b.value(0, Ty::U32, Op::Lane(LaneOp::Read, args(&[x, idx])));
                (rd, idx, b.value(0, Ty::U32, Op::Int(IntOp::And, args(&[rd, sw]))))
            } else {
                let s = b.value(0, Ty::Mask, Op::Mask(MaskOp::And, args(&[ValueId(0), bal])));
                let idx = b.value(0, Ty::U32, Op::Mask(MaskOp::FindLsb, args(&[s])));
                let rd = b.value(0, Ty::U32, Op::Lane(LaneOp::Read, args(&[x, idx])));
                let (bit, zero) = (b.value(0, Ty::BOOL, Op::Host(HostOp::LaneBit { mask: s, half: 0 })), b.value(0, Ty::U32, Op::Bits(0)));
                (rd, idx, b.value(0, Ty::U32, Op::Select { condition: bit, yes: rd, no: zero }))
            };
            let addr = b.value(0, Ty::U64, Op::Bits(0x1000));
            b.effect(0, |a| global_store(a, addr, gated));
            let (mut h, out) = seal_with(b.m, WaveModel::Native(Width::W32), PinnedReads::default());
            assert_eq!(out, SealOutcome { changed: true, has_live_refusal: false });
            assert!(matches!(h.module.values[read.index()].op, Op::Lane(LaneOp::Read, a) if a.as_slice()[1] != index));
            assert_eq!(lower_post_seal_vote_any(&mut h).unwrap(), !word_case, "mask SafeFallback emits MaskOp::Any lowered by vote_any");
            h.verify().unwrap();
        }
    }

    #[test]
    fn direct_lowering_lane_fetch_gates_and_permlane_keep_old() {
        let mut b = Build::cs(Width::W64, [70, 1, 1]);
        let (lid, z) = (b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0))), b.value(0, Ty::U32, Op::Bits(0)));
        let bit = b.value(0, Ty::BOOL, Op::Host(HostOp::LaneBit { mask: ValueId(0), half: 0 }));
        let gated_src = b.value(0, Ty::U32, Op::Select { condition: bit, yes: lid, no: z });
        let swiz_run = b.value(0, Ty::U32, Op::Lane(LaneOp::Swizzle(0), args(&[lid])));
        let swiz_lg = b.value(0, Ty::U32, Op::Lane(LaneOp::Swizzle(0x081f), args(&[gated_src])));
        let dpp_exec = b.value(0, Ty::U32, Op::Lane(dpp_mirror(false), args(&[lid, z])));
        let dpp_lg = b.value(0, Ty::U32, Op::Lane(dpp_mirror(true), args(&[gated_src, z])));
        let s0 = b.value(0, Ty::U32, Op::Int(IntOp::Add, args(&[swiz_run, swiz_lg])));
        let s1 = b.value(0, Ty::U32, Op::Int(IntOp::Add, args(&[dpp_exec, dpp_lg])));
        let sum = b.value(0, Ty::U32, Op::Int(IntOp::Add, args(&[s0, s1])));
        b.effect(0, |a| lds_store(a, z, sum));
        b.m.lds_bytes = 64;
        let (h, out) = seal_with(b.m, WaveModel::Native(Width::W64), PinnedReads::default());
        assert_eq!(out, SealOutcome { changed: true, has_live_refusal: false });
        assert!(h.lowering_meta.lanes_sealed);
        assert!(matches!(h.module.values[swiz_run.index()].op, Op::Host(HostOp::LaneFetch { op: LaneOp::Swizzle(0), gate, .. }) if gate == FetchGate::RUN));
        assert!(matches!(h.module.values[swiz_lg.index()].op, Op::Host(HostOp::LaneFetch { op: LaneOp::Swizzle(0x081f), gate, .. }) if gate == FetchGate::launched(0)));
        assert!(matches!(h.module.values[dpp_exec.index()].op, Op::Host(HostOp::LaneFetch { op: LaneOp::Dpp { fetch_inactive: false, .. }, gate, .. }) if gate == FetchGate::exec(ValueId(0))));
        assert!(matches!(h.module.values[dpp_lg.index()].op, Op::Host(HostOp::LaneFetch { op: LaneOp::Dpp { .. }, gate, .. }) if gate == FetchGate::launched(0)));
        h.verify().unwrap();

        let mut run_b = Build::cs(Width::W64, [32, 1, 1]);
        let (lid, z) = (run_b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0))), run_b.value(0, Ty::U32, Op::Bits(0)));
        let dpp = run_b.value(0, Ty::U32, Op::Lane(dpp_mirror(true), args(&[lid, z])));
        run_b.effect(0, |a| lds_store(a, z, dpp));
        run_b.m.lds_bytes = 64;
        let (h, _) = seal_with(run_b.m, WaveModel::Native(Width::W64), PinnedReads::default());
        assert!(matches!(h.module.values[dpp.index()].op, Op::Host(HostOp::LaneFetch { gate, .. }) if gate == FetchGate::RUN));
        h.verify().unwrap();

        let mut pl = Build::ps(Width::W32);
        let (at, raw_exec) = jump_raw_exec(&mut pl);
        let (x, z) = (pl.value(at, Ty::U32, Op::Sys(SysValue::FragCoord(0))), pl.value(at, Ty::U32, Op::Bits(0)));
        let perm = pl.value(at, Ty::U32, Op::Lane(LaneOp::Permlane16 { cross: false, fetch_inactive: false, bound_ctrl: false }, args(&[x, z, z])));
        let addr = pl.value(at, Ty::U64, Op::Bits(0x1000));
        pl.effect(at, |a| global_store(a, addr, perm));
        pl.close_effect_phis();
        pl.m.regions = vec![StructuredNode::Block(BlockId(0)), StructuredNode::Return(BlockId(at))];
        let (h, out) = seal_with(pl.m, WaveModel::Native(Width::W32), PinnedReads::default());
        assert_eq!(out, SealOutcome { changed: true, has_live_refusal: false });
        assert!(matches!(
            h.module.values[perm.index()].op,
            Op::Host(HostOp::LaneFetch { op: LaneOp::Permlane16 { fetch_inactive: false, bound_ctrl: false, .. }, gate, .. }) if gate == FetchGate::exec(raw_exec)
        ));
        h.verify().unwrap();
    }

    #[test]
    fn p0_pinned_read_uses_current_operand_orthogonal_gate_and_lanes_sealed() {
        let mut p = Build::cs(Width::W64, [64, 1, 1]);
        let (stale, current) = (p.value(0, Ty::U32, Op::Input(Input::UserSgpr(0))), p.value(0, Ty::U32, Op::Input(Input::UserSgpr(1))));
        let (lid, z) = (p.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0))), p.value(0, Ty::U32, Op::Bits(0)));
        let bit = p.value(0, Ty::BOOL, Op::Host(HostOp::LaneBit { mask: ValueId(0), half: 0 }));
        let wrapped = p.value(0, Ty::U32, Op::Select { condition: bit, yes: current, no: lid });
        let idx = p.value(0, Ty::U32, Op::Mask(MaskOp::FindLsb, args(&[ValueId(0)])));
        let rd = p.value(0, Ty::U32, Op::Lane(LaneOp::Read, args(&[wrapped, idx])));
        p.effect(0, |a| lds_store(a, z, rd));
        p.m.lds_bytes = 64;
        let mut pinned = PinnedReads { settled: vec![false; p.m.values.len()], ..PinnedReads::default() };
        (pinned.settled[stale.index()], pinned.settled[current.index()]) = (true, true);
        pinned.reads.insert(rd, PinnedRead { source: stale, lanes: LaneSet::First(ValueId(0)), empty: None });
        let (h, out) = seal_with(p.m, WaveModel::IndependentHalves, pinned);
        assert!(out.changed && h.lowering_meta.lanes_sealed);
        assert_eq!(h.module.values[rd.index()].op, Op::Bitcast(current));
        h.verify().unwrap();

        let mut g = Build::cs(Width::W64, [70, 1, 1]);
        let (at, raw_exec) = jump_raw_exec(&mut g);
        let (lid, z) = (g.value(at, Ty::U32, Op::Sys(SysValue::LocalId(0))), g.value(at, Ty::U32, Op::Bits(0)));
        let bit = g.value(at, Ty::BOOL, Op::Host(HostOp::LaneBit { mask: ValueId(0), half: 0 }));
        let gated_src = g.value(at, Ty::U32, Op::Select { condition: bit, yes: lid, no: z });
        let dpp = g.value(at, Ty::U32, Op::Lane(dpp_mirror(false), args(&[gated_src, z])));
        g.effect(at, |a| lds_store(a, z, dpp));
        g.close_effect_phis();
        g.m.lds_bytes = 64;
        g.m.regions = vec![StructuredNode::Block(BlockId(0)), StructuredNode::Return(BlockId(at))];
        let (h, out) = seal_with(g.m, WaveModel::Native(Width::W64), PinnedReads::default());
        assert!(out.changed && h.lowering_meta.lanes_sealed);
        assert!(matches!(
            h.module.values[dpp.index()].op,
            Op::Host(HostOp::LaneFetch { gate, .. }) if gate == FetchGate { exec: Some(raw_exec), unlaunched: UnlaunchedGate::Launched(0) }
        ));
        h.verify().unwrap();

        let (h, out) = seal_with(Build::cs(Width::W32, [32, 1, 1]).m, WaveModel::Native(Width::W32), PinnedReads::default());
        assert_eq!(out, SealOutcome::default());
        assert!(h.lowering_meta.lanes_sealed);
    }

    #[test]
    fn direct_lowering_refuse_folds_dead_and_marks_live() {
        let mut dead_b = Build::ps(Width::W32);
        let (frag, user) = (dead_b.value(0, Ty::U32, Op::Sys(SysValue::FragCoord(0))), dead_b.value(0, Ty::U32, Op::Input(Input::UserSgpr(0))));
        let dead_read = dead_b.value(0, Ty::U32, Op::Lane(LaneOp::Read, args(&[frag, user])));
        let dead_bp = dead_b.value(0, Ty::U32, Op::Lane(LaneOp::Bpermute, args(&[frag, frag])));
        let (h, out) = seal_with(dead_b.m, WaveModel::Native(Width::W32), PinnedReads::default());
        assert_eq!(out, SealOutcome { changed: true, has_live_refusal: false });
        assert!(h.lowering_meta.lanes_sealed);
        assert_eq!((h.module.values[dead_read.index()].op.clone(), h.module.values[dead_bp.index()].op.clone()), (Op::Bits(0), Op::Bits(0)));
        h.verify().unwrap();

        let mut live_b = Build::ps(Width::W32);
        let (frag, user, z) = (live_b.value(0, Ty::U32, Op::Sys(SysValue::FragCoord(0))), live_b.value(0, Ty::U32, Op::Input(Input::UserSgpr(0))), live_b.value(0, Ty::U32, Op::Bits(0)));
        let live_read = live_b.value(0, Ty::U32, Op::Lane(LaneOp::Read, args(&[frag, user])));
        let chained_dpp = live_b.value(0, Ty::U32, Op::Lane(dpp_mirror(true), args(&[live_read, z])));
        let addr = live_b.value(0, Ty::U64, Op::Bits(0x1000));
        live_b.effect(0, |a| global_store(a, addr, chained_dpp));
        let (h, out) = seal_with(live_b.m, WaveModel::Native(Width::W32), PinnedReads::default());
        assert_eq!(out, SealOutcome { changed: true, has_live_refusal: true });
        assert!(h.lowering_meta.lanes_sealed);
        assert_eq!(h.module.values[live_read.index()].op, Op::Refused("lane read of a pixel lane the host may not run"));
        assert!(matches!(h.module.values[chained_dpp.index()].op, Op::Host(HostOp::LaneFetch { gate, .. }) if gate == FetchGate::RUN));
        h.module.verify().unwrap();
        h.verify_host_only().unwrap();
        assert!(matches!(h.module.refuse_survivors(), Err(V2Error::Refused(ref r)) if r.obligation == "lane read of a pixel lane the host may not run"));
    }

    #[test]
    fn transitive_lane_bit_and_rendezvous_io_guard_survive_post_seal() {
        let mut b = Build::cs(Width::W64, [70, 1, 1]);
        let lid = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
        let z = b.value(0, Ty::U32, Op::Bits(0));
        let bit = b.value(0, Ty::BOOL, Op::Mask(MaskOp::LaneBit, args(&[ValueId(0)])));
        let src = b.value(0, Ty::U32, Op::Select { condition: bit, yes: lid, no: z });
        let dpp = b.value(0, Ty::U32, Op::Lane(
            LaneOp::Dpp { ctrl: DppCtrl::RowMirror, row_mask: 15, bank_mask: 15, bound_ctrl: true, fetch_inactive: true },
            args(&[src, z]),
        ));
        let addr = b.value(0, Ty::U64, Op::Bits(0x1000));
        b.effect(0, |a| global_store(a, addr, dpp));
        b.m.verify().unwrap();

        let plan = crate::v2::WavePlan::seal(
            CertifiedRoute::certify_selected(crate::v2::records_fixture::on_records(b.m), options(caps(Width::W64, true))).unwrap(),
        );
        assert!(plan.host().lowering_meta.predicates_lowered);
        plan.host().verify().unwrap();
        assert!(plan.module().values.iter().any(|v| matches!(
            v.op,
            Op::Host(HostOp::LaneFetch { op: LaneOp::Dpp { .. }, gate, .. }) if gate == FetchGate::launched(0)
        )));

        let mut rv = Build::new(HwStage::Ms, Width::W64, Some([64, 1, 1]));
        let (cond, take_yes, take_no) = (rv.value(0, Ty::BOOL, Op::Bits(1)), rv.value(0, Ty::BOOL, Op::Bits(1)), rv.value(0, Ty::BOOL, Op::Bits(0)));
        let (verts, prims) = (rv.value(0, Ty::U32, Op::Bits(3)), rv.value(0, Ty::U32, Op::Bits(1)));
        let io_guard = rv.value(0, Ty::BOOL, cmp_lt(prims, verts));
        let (yes, merge) = (rv.block(), rv.block());
        rv.m.blocks[0].terminator = Terminator::If {
            condition: cond,
            yes: Edge { to: BlockId(yes), exec: ExecMask(ValueId(0)) },
            no: Edge { to: BlockId(merge), exec: ExecMask(ValueId(0)) },
        };
        rv.effect_phi(yes);
        rv.effect(yes, |after| Op::Io(Box::new(IoAccess {
            after, op: IoOp::GsAllocReq { vertices: verts, primitives: prims },
            lanes: ExecMask(ValueId(0)), guard: Some(io_guard),
        })));
        rv.jump(yes, merge);
        rv.effect_phi(merge);
        rv.close_effect_phis();
        rv.m.regions = vec![
            StructuredNode::If { header: BlockId(0), yes: vec![StructuredNode::Block(BlockId(yes))], no: Vec::new(), merge: BlockId(merge) },
            StructuredNode::Return(BlockId(merge)),
        ];
        let mut h = host_for(rv.m, WaveModel::SplitExchange);
        h.lowered_rendezvous.push(LoweredRendezvousIf {
            header: BlockId(0), yes_entry: BlockId(yes), no_entry: BlockId(merge), merge: BlockId(merge),
            after_yes: None, yes_blocks: vec![BlockId(yes)], no_blocks: Vec::new(),
            take_yes, take_no, one_barrier: false, per_wave_vote: false,
        });
        let r = route_for(WaveModel::SplitExchange, Some([64, 1, 1]), PinnedReads::default());
        assert_eq!(seal_lane_ops(&mut h, &r).unwrap(), SealOutcome::default());
        assert!(h.lowering_meta.lanes_sealed);
        assert!(!lower_post_seal_vote_any(&mut h).unwrap());
        let live = h.entry_liveness(HostLivenessOpts::EMIT, None);
        assert!(live[io_guard.index()], "explicit IoAccess.guard must stay live");
        h.verify().unwrap();
    }
}
