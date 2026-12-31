//! Every LDS address each guest lane can reach through `Phi`s and exec `Select`s, found by running that lane alone over the CFG.
use super::lane_addr::{eval_lane_int, lds_elements, local_id, rings_overlap};
use crate::v2::cfg::{Dominance, EdgeId, Terminator};
use crate::v2::ir::{FxMap, IntOp, MaskOp, MemOp, MemSpace, Module, Op, SysValue, Ty, ValueId};
use crate::v2::opt::fold::compare;
use crate::v2::wave::dependence::{VisitFacts, own_lane};
use crate::HwStage;
use std::rc::Rc;

/// Work one lane's walk may take, in evaluated values and `STEP`s.
const LANE_WORK: usize = 1 << 16;
/// Work all lanes' walks to one access may take.
const ACCESS_WORK: usize = 1 << 21;
/// Work all walks of one module may take, about 100 ms.
const MODULE_WORK: usize = 1 << 22;
/// The work of entering a block, besides its values.
const STEP: usize = 8;
/// `Phi`s and undecided comparisons one walk follows.
const TRACKED: usize = 32;
/// Undecided comparisons among them; each one may double the states.
const FORKS: usize = 6;
const DEPTH: u8 = 48;

/// Why an ordered LDS access keeps its order loop.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum LaneRefusal {
    /// Not a plain LDS store or atomic, or its elements have no exact host cells.
    Access,
    /// No launch shape of at most 1,024 lanes.
    Launch,
    /// Some lane's address depends on a value the walk cannot follow.
    UnknownAddress,
    /// The address mixes the subgroup lane id with `LocalInvocationId`.
    Numbering,
    /// The walk took too many steps.
    Budget,
    /// Two lanes can touch one byte (one dword for an atomic).
    Overlap,
    /// A flat access may touch the same cells, and only the loop's barriers can order it.
    OrderRelied,
}

/// Whether an LDS access whose lanes the route must order keeps its order loop.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LaneProof {
    pub guest_offset: usize,
    /// Why the loop stays; `None` when no two lanes can meet and the access runs plain.
    pub refused: Option<LaneRefusal>,
}

/// A 32-bit value known mod `2^bits`: exact at 32, unknown at 0.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) struct Residue {
    pub(super) low: u32,
    pub(super) bits: u32,
}

impl Residue {
    const UNKNOWN: Self = Self { low: 0, bits: 0 };

    fn exact(low: u32) -> Self {
        Self { low, bits: 32 }
    }

    fn new(low: u32, bits: u32) -> Self {
        let bits = bits.min(32);
        Self { low: if bits == 32 { low } else { low & ((1 << bits) - 1) }, bits }
    }

    fn known(self) -> Option<u32> {
        (self.bits == 32).then_some(self.low)
    }

    fn join(self, other: Self) -> Self {
        Self::new(self.low, self.bits.min(other.bits).min((self.low ^ other.low).trailing_zeros()))
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Val {
    /// A `Bool`, or the lane's own bit of a mask.
    Bit(Option<bool>),
    Num(Residue),
}

fn unknown(ty: Ty) -> Val {
    if ty == Ty::BOOL || ty == Ty::Mask { Val::Bit(None) } else { Val::Num(Residue::UNKNOWN) }
}

/// The low bits of `op` over residues; exact operands fold through `eval_lane_int`.
fn residue_int(op: IntOp, k: &[Residue]) -> Residue {
    if let Some(exact) = k.iter().map(|r| r.known().map(u64::from)).collect::<Option<Vec<_>>>() {
        return eval_lane_int(op, &exact).map_or(Residue::UNKNOWN, Residue::exact);
    }
    let zeros = |r: Residue| r.low.trailing_zeros();
    let mul = |a: Residue, b: Residue| {
        let bits = (a.bits + zeros(b)).min(b.bits + zeros(a)).min(a.bits + b.bits);
        Residue::new(a.low.wrapping_mul(b.low), bits)
    };
    match (op, k) {
        (IntOp::Add, &[a, b]) => Residue::new(a.low.wrapping_add(b.low), a.bits.min(b.bits)),
        (IntOp::Sub, &[a, b]) => Residue::new(a.low.wrapping_sub(b.low), a.bits.min(b.bits)),
        (IntOp::Mul, &[a, b]) => mul(a, b),
        (IntOp::And, &[a, b]) => {
            // An exact mask below `2^bits` meets only known bits.
            let covers = |x: Residue, m: Residue| m.known().is_some_and(|m| x.bits >= u32::BITS - m.leading_zeros());
            let bits = if covers(a, b) || covers(b, a) { 32 } else { a.bits.min(b.bits) };
            Residue::new(a.low & b.low, bits)
        }
        (IntOp::Or, &[a, b]) => Residue::new(a.low | b.low, a.bits.min(b.bits)),
        (IntOp::Xor, &[a, b]) => Residue::new(a.low ^ b.low, a.bits.min(b.bits)),
        (IntOp::Not, &[a]) => Residue::new(!a.low, a.bits),
        (IntOp::Shl, &[a, s]) => match s.known() {
            Some(s) if s < 32 => Residue::new(a.low << s, a.bits + s),
            _ => Residue::UNKNOWN,
        },
        (IntOp::Lshr, &[a, s]) => match s.known() {
            Some(s) if s < a.bits => Residue::new(a.low >> s, a.bits - s),
            _ => Residue::UNKNOWN,
        },
        (IntOp::Bfe { signed: false }, &[a, o, w]) => match (o.known(), w.known()) {
            (Some(o), Some(w)) if (o & 31) + (w & 31) <= a.bits => {
                eval_lane_int(op, &[u64::from(a.low), u64::from(o), u64::from(w)]).map_or(Residue::UNKNOWN, Residue::exact)
            }
            _ => Residue::UNKNOWN,
        },
        _ => Residue::UNKNOWN,
    }
}

/// Three-valued `op` on `Bool`s or on one lane's mask bits.
fn bit_logic(op: MaskOp, a: Option<bool>, b: Option<bool>) -> Option<bool> {
    let not = |x: Option<bool>| x.map(|x| !x);
    let and = |x: Option<bool>, y: Option<bool>| match (x, y) {
        (Some(false), _) | (_, Some(false)) => Some(false),
        (Some(true), Some(true)) => Some(true),
        _ => None,
    };
    let or = |x, y| not(and(not(x), not(y)));
    match op {
        MaskOp::And => and(a, b),
        MaskOp::Or => or(a, b),
        MaskOp::Xor => a.zip(b).map(|(x, y)| x != y),
        MaskOp::AndN2 => and(a, not(b)),
        MaskOp::OrN2 => or(a, not(b)),
        MaskOp::Nand => not(and(a, b)),
        MaskOp::Nor => not(or(a, b)),
        MaskOp::Xnor => a.zip(b).map(|(x, y)| x == y),
        _ => None,
    }
}

fn bool_logic(op: IntOp) -> Option<MaskOp> {
    Some(match op {
        IntOp::And => MaskOp::And,
        IntOp::Or => MaskOp::Or,
        IntOp::Xor => MaskOp::Xor,
        IntOp::AndN2 => MaskOp::AndN2,
        IntOp::OrN2 => MaskOp::OrN2,
        IntOp::Nand => MaskOp::Nand,
        IntOp::Nor => MaskOp::Nor,
        IntOp::Xnor => MaskOp::Xnor,
        _ => return None,
    })
}

/// Distinct numeric states a walk keeps per block and set of tracked bits before it joins further ones: joining at once
/// follows any trip count cheaply, and a few exact visits follow a lane its own bit stops in time.
const VISITS: [usize; 2] = [0, 16];

/// The states one block was entered with under one set of tracked bits.
#[derive(Default)]
struct Seen {
    exact: Vec<Env>,
    joined: Option<Env>,
}

/// Each lane's possible values of one address over all visits of a block; a lane outside the access's mask has none.
struct Footprint {
    lanes: Vec<Vec<Residue>>,
    ids: u8,
}

/// The address, lane mask and block an access shares its footprint by, and the walk's `VISITS`.
type Place = (ValueId, ValueId, usize, usize);
/// The (offset, bytes) elements an access touches at its address.
type Elements = Vec<(u32, u32)>;

/// One lane's environment: the newest value of every tracked `Phi` and undecided comparison.
type Env = Box<[Val]>;

/// Per-lane reachability of LDS addresses in one compute module.
pub(in crate::v2::wave) struct LanePaths<'a> {
    m: &'a Module,
    dims: [u32; 3],
    lanes: usize,
    wave: usize,
    dom: Dominance,
    /// Tracked values with their blocks; an environment holds one entry each.
    tracked: Vec<(ValueId, usize)>,
    slot: FxMap<ValueId, usize>,
    env: Env,
    lane: usize,
    memo: Vec<(u32, Val)>,
    round: u32,
    /// `Phi`s a walk met without tracking them.
    missing: Vec<ValueId>,
    /// Undecided comparisons that decide a mask bit.
    undecided: Vec<ValueId>,
    in_mask: bool,
    ids: u8,
    /// Work done so far.
    spent: usize,
    footprints: FxMap<Place, Result<Rc<Footprint>, LaneRefusal>>,
}

impl<'a> LanePaths<'a> {
    pub(in crate::v2::wave) fn new(m: &'a Module, dims: [u32; 3]) -> Result<Self, LaneRefusal> {
        let lanes = dims.into_iter().try_fold(1u32, u32::checked_mul).filter(|&n| n > 0 && n <= 1024).ok_or(LaneRefusal::Launch)?;
        Ok(Self {
            m,
            dims,
            lanes: lanes as usize,
            wave: m.guest.lanes() as usize,
            dom: Dominance::forward(m),
            tracked: Vec::new(),
            slot: FxMap::default(),
            env: Box::default(),
            lane: 0,
            memo: vec![(0, Val::Bit(None)); m.values.len()],
            round: 0,
            missing: Vec::new(),
            undecided: Vec::new(),
            in_mask: false,
            ids: 0,
            spent: 0,
            footprints: FxMap::default(),
        })
    }

    /// No two lanes of one guest wave ever touch a common byte through `x`, on whatever visits.
    pub(in crate::v2::wave) fn private(&mut self, x: ValueId, facts: &VisitFacts) -> Result<(), LaneRefusal> {
        let Op::Mem(a) = &self.m.values[x.index()].op else { return Err(LaneRefusal::Access) };
        let unit = match a.op {
            MemOp::Store => 1,
            MemOp::Atomic { .. } => 4,
            _ => return Err(LaneRefusal::Access),
        };
        self.apart_by(x, x, unit, facts)
    }

    /// Distinct lanes of one guest wave never meet in one dword through `a` and `b`, on whatever visits of either.
    fn apart(&mut self, a: ValueId, b: ValueId, facts: &VisitFacts) -> Result<(), LaneRefusal> {
        self.apart_by(a, b, 4, facts)
    }

    /// `apart`, tried only where a fence would run more than once or order two writes; a load past the loop is not worth a proof.
    pub(in crate::v2::wave) fn keeps_apart(&mut self, a: ValueId, b: ValueId, facts: &VisitFacts) -> bool {
        let m = self.m;
        let writes = |x: ValueId| matches!(&m.values[x.index()].op, Op::Mem(a) if matches!(a.op, MemOp::Store | MemOp::Atomic { .. }));
        (facts.recur(a, b) || writes(a) && writes(b)) && self.apart(a, b, facts).is_ok()
    }

    fn apart_by(&mut self, a: ValueId, b: ValueId, unit: u64, facts: &VisitFacts) -> Result<(), LaneRefusal> {
        let mut refused = LaneRefusal::Overlap;
        for visits in VISITS {
            let result = self
                .footprint(a, visits, facts)
                .and_then(|x| Ok((x, self.footprint(b, visits, facts)?)))
                .and_then(|(x, y)| self.disjoint(&x, &y, unit));
            match result {
                Ok(()) => return Ok(()),
                Err(e @ (LaneRefusal::Access | LaneRefusal::Numbering)) => return Err(e),
                Err(e) => refused = e,
            }
        }
        Err(refused)
    }

    fn footprint(&mut self, x: ValueId, visits: usize, facts: &VisitFacts) -> Result<(Rc<Footprint>, Elements), LaneRefusal> {
        let m = self.m;
        let Op::Mem(a) = &m.values[x.index()].op else { return Err(LaneRefusal::Access) };
        let (address, elems) = Some(&**a).filter(|a| a.space == MemSpace::Lds).and_then(|a| lds_elements(m, a)).ok_or(LaneRefusal::Access)?;
        // The emitter stores whole dwords at `byte >> 2` and sub-dword fields in place, so byte-disjoint elements stay disjoint.
        if elems.is_empty() || !elems.iter().all(|&(_, bytes)| matches!(bytes, 1 | 2) || (bytes > 0 && bytes % 4 == 0)) {
            return Err(LaneRefusal::Access);
        }
        let place = (address, a.lanes.0, facts.block_of(x).ok_or(LaneRefusal::Access)?, visits);
        let found = match self.footprints.get(&place) {
            Some(hit) => hit.clone(),
            None => {
                let out = self.follow(place, facts).map(Rc::new);
                self.footprints.insert(place, out.clone());
                out
            }
        };
        Ok((found?, elems))
    }

    /// Walks every lane to `place`, tracking more values until no walk meets an untracked one.
    fn follow(&mut self, place: Place, facts: &VisitFacts) -> Result<Footprint, LaneRefusal> {
        self.tracked.clear();
        let mut forks = 0;
        'retry: loop {
            self.slot = self.tracked.iter().enumerate().map(|(i, &(v, _))| (v, i)).collect();
            self.ids = 0;
            let (mut lanes, before) = (Vec::with_capacity(self.lanes), self.spent);
            for lane in 0..self.lanes {
                self.lane = lane;
                let hits = self.walk(place, facts, MODULE_WORK.min(before + ACCESS_WORK));
                let mut grew = false;
                for v in std::mem::take(&mut self.missing) {
                    grew |= self.track(v, facts);
                }
                for v in std::mem::take(&mut self.undecided) {
                    if forks < FORKS && self.track(v, facts) {
                        (forks, grew) = (forks + 1, true);
                    }
                }
                if grew {
                    continue 'retry;
                }
                lanes.push(hits?);
            }
            return Ok(Footprint { lanes, ids: self.ids });
        }
    }

    fn track(&mut self, v: ValueId, facts: &VisitFacts) -> bool {
        let Some(block) = facts.block_of(v).filter(|_| self.tracked.len() < TRACKED) else { return false };
        let new = !self.tracked.iter().any(|t| t.0 == v);
        if new {
            self.tracked.push((v, block));
        }
        new
    }

    /// The addresses the current lane can bring to `target` with its bit of `lanes` set: a branch goes both ways unless the lane's own bit decides it.
    fn walk(&mut self, (address, lanes, target, visits): Place, facts: &VisitFacts, limit: usize) -> Result<Vec<Residue>, LaneRefusal> {
        let m = self.m;
        let entry = m.entry.0;
        let mut hits: Vec<Residue> = Vec::new();
        let mut seen: FxMap<(usize, Env), Seen> = FxMap::default();
        let mut work: Vec<(usize, Env)> = Vec::new();
        let start: Env = self.tracked.iter().map(|&(v, _)| unknown(m.values[v.index()].ty)).collect();
        self.enter(entry, start, visits, &mut seen, &mut work);
        let limit = limit.min(self.spent + LANE_WORK);
        while let Some((block, env)) = work.pop() {
            self.spent += STEP;
            if self.spent > limit {
                return Err(LaneRefusal::Budget);
            }
            self.load(env);
            if block == target && self.mask_bit(lanes) != Some(false) {
                let at = self.num(address, DEPTH);
                if at.bits == 0 {
                    // An untracked `Phi` is followed first; the retry decides.
                    return Err(LaneRefusal::UnknownAddress);
                }
                if !hits.contains(&at) {
                    hits.push(at);
                }
            }
            let taken = match &m.blocks[block].terminator {
                Terminator::If { condition, .. } => self.bit(*condition, DEPTH).map(|on| usize::from(!on)),
                _ => None,
            };
            let from = m.blocks[block].terminator.edges().enumerate();
            for (successor, edge) in from {
                let to = edge.to.0;
                if taken.is_some_and(|t| t != successor) || !(to == target || facts.reaches(to, target)) {
                    continue;
                }
                let next = self.cross(EdgeId { from: crate::v2::cfg::BlockId(block), successor }, to);
                let kept = std::mem::take(&mut self.env);
                self.enter(to, next, visits, &mut seen, &mut work);
                self.load(kept);
            }
            if !self.missing.is_empty() {
                return Err(LaneRefusal::UnknownAddress);
            }
        }
        Ok(hits)
    }

    /// The environment after `edge`: `Phi`s of `to` take their arms at once, and what no longer dominates is forgotten.
    fn cross(&mut self, edge: EdgeId, to: usize) -> Env {
        let m = self.m;
        let mut next = Vec::with_capacity(self.tracked.len());
        for i in 0..self.tracked.len() {
            let (v, block) = self.tracked[i];
            let ty = m.values[v.index()].ty;
            next.push(match &m.values[v.index()].op {
                Op::Phi(arms) if block == to => match arms.iter().find(|(e, _)| *e == edge) {
                    Some(&(_, arm)) => {
                        self.in_mask = matches!(ty, Ty::Mask) || ty == Ty::BOOL;
                        let val = self.eval(arm, DEPTH);
                        self.in_mask = false;
                        val
                    }
                    None => unknown(ty),
                },
                _ if block != to && self.dom.dominates(block, to) => self.env[i],
                _ => unknown(ty),
            });
        }
        next.into_boxed_slice()
    }

    /// Decides the tracked comparisons of `block`, forking where the lane's value stays open, and queues each new state.
    fn enter(&mut self, block: usize, env: Env, visits: usize, seen: &mut FxMap<(usize, Env), Seen>, work: &mut Vec<(usize, Env)>) {
        let m = self.m;
        let mut envs = vec![env];
        let mut open: Vec<(usize, ValueId)> = self
            .tracked
            .iter()
            .enumerate()
            .filter(|&(_, &(v, b))| b == block && !matches!(m.values[v.index()].op, Op::Phi(_)))
            .map(|(i, &(v, _))| (i, v))
            .collect();
        if open.len() > 1 {
            let order = |v: ValueId| m.blocks[block].instructions.iter().position(|&x| x == v);
            open.sort_by_key(|&(_, v)| order(v));
        }
        for (slot, v) in open {
            for env in std::mem::take(&mut envs) {
                self.load(env);
                let decided = match self.compute(v, DEPTH) {
                    Val::Bit(b) => b,
                    Val::Num(_) => None,
                };
                let env = std::mem::take(&mut self.env);
                for on in [false, true] {
                    if decided.is_none_or(|d| d == on) {
                        let mut env = env.clone();
                        env[slot] = Val::Bit(Some(on));
                        envs.push(env);
                    }
                }
            }
        }
        for mut env in envs {
            let bits = env.iter().map(|v| if let Val::Num(_) = v { Val::Num(Residue::UNKNOWN) } else { *v }).collect();
            let seen = seen.entry((block, bits)).or_default();
            if seen.exact.contains(&env) {
                continue;
            }
            if seen.exact.len() < visits {
                seen.exact.push(env.clone());
            } else {
                if let Some(old) = &seen.joined {
                    for (new, &old) in env.iter_mut().zip(old.iter()) {
                        if let (Val::Num(x), Val::Num(y)) = (&mut *new, old) {
                            *x = x.join(y);
                        }
                    }
                    if *old == env {
                        continue;
                    }
                }
                seen.joined = Some(env.clone());
            }
            work.push((block, env));
        }
    }

    fn load(&mut self, env: Env) {
        self.env = env;
        self.round += 1;
    }

    fn mask_bit(&mut self, mask: ValueId) -> Option<bool> {
        self.in_mask = true;
        let bit = self.bit(mask, DEPTH);
        self.in_mask = false;
        bit
    }

    fn bit(&mut self, id: ValueId, depth: u8) -> Option<bool> {
        match self.eval(id, depth) {
            Val::Bit(b) => b,
            Val::Num(_) => None,
        }
    }

    fn num(&mut self, id: ValueId, depth: u8) -> Residue {
        match self.eval(id, depth) {
            Val::Num(r) => r,
            Val::Bit(_) => Residue::UNKNOWN,
        }
    }

    /// `id`'s newest value on this lane: a value that dominates its use was last computed from the `Phi`s now in scope.
    fn eval(&mut self, id: ValueId, depth: u8) -> Val {
        if let Some(&slot) = self.slot.get(&id) {
            return self.env[slot];
        }
        let (round, val) = self.memo[id.index()];
        if round == self.round {
            return val;
        }
        self.spent += 1;
        let val = self.compute(id, depth);
        self.memo[id.index()] = (self.round, val);
        val
    }

    fn compute(&mut self, id: ValueId, depth: u8) -> Val {
        let m = self.m;
        let v = &m.values[id.index()];
        let open = unknown(v.ty);
        let Some(depth) = depth.checked_sub(1).filter(|_| v.guard.is_none()) else { return open };
        if v.ty == Ty::BOOL || v.ty == Ty::Mask {
            return Val::Bit(self.compute_bit(id, &v.op, depth));
        }
        if !matches!(v.ty, Ty::S(_)) || v.ty.bits() != Some(32) {
            return open;
        }
        let lane = self.lane;
        Val::Num(match &v.op {
            Op::Bits(c) => Residue::exact(*c as u32),
            Op::Sys(SysValue::LocalId(d)) if *d < 3 => {
                self.ids |= super::lane_addr::LOCAL_ID;
                Residue::exact(local_id(self.dims, *d, lane as u32))
            }
            Op::Phi(_) => {
                self.missing.push(id);
                Residue::UNKNOWN
            }
            Op::Select { condition, yes, no } => match self.bit(*condition, depth) {
                Some(on) => self.num(if on { *yes } else { *no }, depth),
                None => {
                    let (yes, no) = (self.num(*yes, depth), self.num(*no, depth));
                    yes.join(no)
                }
            },
            Op::Bitcast(x) => self.num(*x, depth),
            Op::Int(op, args) => {
                if own_lane(m, id) {
                    self.ids |= super::lane_addr::LANE_ID;
                    return Val::Num(Residue::exact((lane % self.wave) as u32));
                }
                if args.as_slice().iter().any(|&x| matches!(m.values[x.index()].ty, Ty::BOOL) || m.values[x.index()].ty.bits() != Some(32)) {
                    return open;
                }
                let parts: Vec<Residue> = args.as_slice().iter().map(|&x| self.num(x, depth)).collect();
                residue_int(*op, &parts)
            }
            _ if own_lane(m, id) => {
                self.ids |= super::lane_addr::LANE_ID;
                Residue::exact((lane % self.wave) as u32)
            }
            _ => Residue::UNKNOWN,
        })
    }

    fn compute_bit(&mut self, id: ValueId, op: &Op, depth: u8) -> Option<bool> {
        let m = self.m;
        let mask = m.values[id.index()].ty == Ty::Mask;
        let decided = match op {
            Op::Bits(c) if mask => return Some(c >> (self.lane % self.wave) & 1 != 0),
            Op::Bits(c) => return Some(*c != 0),
            // Every lane of a compute group launches; a walk never visits a lane past the last.
            Op::EntryExec | Op::Mask(MaskOp::Launch, _) => return (m.stage == HwStage::Cs).then_some(true),
            Op::Phi(_) => {
                self.missing.push(id);
                return None;
            }
            Op::Select { condition, yes, no } => {
                return match self.bit(*condition, depth) {
                    Some(on) => self.bit(if on { *yes } else { *no }, depth),
                    None => {
                        let (yes, no) = (self.bit(*yes, depth), self.bit(*no, depth));
                        yes.filter(|_| yes == no)
                    }
                };
            }
            Op::Mask(MaskOp::LaneBit | MaskOp::Ballot, a) => return self.bit(*a.as_slice().first()?, depth),
            // The wave's `Any` holds when this lane's bit does; another lane may set it otherwise.
            Op::Mask(MaskOp::Any, a) => return self.bit(*a.as_slice().first()?, depth).filter(|&on| on),
            // A quad keeps every lane it had.
            Op::Mask(MaskOp::Wqm, a) => return self.bit(*a.as_slice().first()?, depth).filter(|&on| on),
            Op::Mask(MaskOp::Not, a) => return self.bit(*a.as_slice().first()?, depth).map(|b| !b),
            Op::Mask(MaskOp::FromBits, a) => match &m.values[a.as_slice().first()?.index()].op {
                Op::Mask(MaskOp::ToBits, b) => return self.bit(*b.as_slice().first()?, depth),
                Op::Bits(c) => return Some(c >> (self.lane % self.wave) & 1 != 0),
                _ => None,
            },
            Op::Mask(op, a) => {
                let &[x, y] = a.as_slice() else { return None };
                let (x, y) = (self.bit(x, depth), self.bit(y, depth));
                return bit_logic(*op, x, y);
            }
            Op::Int(IntOp::Not, a) => return self.bit(*a.as_slice().first()?, depth).map(|b| !b),
            Op::Int(IntOp::Cmp { op, signed }, a) => match *a.as_slice() {
                [x, y] if [x, y].iter().all(|v| matches!(m.values[v.index()].ty, Ty::S(_)) && m.values[v.index()].ty.bits() == Some(32)) => {
                    let (x, y) = (self.num(x, depth), self.num(y, depth));
                    x.known().zip(y.known()).and_then(|(x, y)| compare(*op, *signed, 32, u64::from(x), u64::from(y)))
                }
                _ => None,
            },
            Op::Int(op, a) => match (bool_logic(*op), a.as_slice()) {
                (Some(op), &[x, y]) if m.values[x.index()].ty == Ty::BOOL => {
                    let (x, y) = (self.bit(x, depth), self.bit(y, depth));
                    return bit_logic(op, x, y);
                }
                _ => None,
            },
            _ => None,
        };
        if decided.is_none() && self.in_mask && !mask && !self.undecided.contains(&id) {
            self.undecided.push(id);
        }
        decided
    }

    /// No two lanes of a guest wave meet in a `unit`-byte cell, one through `a` and one through `b`.
    fn disjoint(&self, a: &(Rc<Footprint>, Elements), b: &(Rc<Footprint>, Elements), unit: u64) -> Result<(), LaneRefusal> {
        // A `Native` host takes the two numberings from unrelated builtins, so lane `i` of one is not lane `i` of the other.
        if (a.0.ids | b.0.ids).count_ones() > 1 {
            return Err(LaneRefusal::Numbering);
        }
        let mut pieces = Vec::new();
        for wave in (0..self.lanes).step_by(self.wave) {
            let lanes = wave..self.lanes.min(wave + self.wave);
            // Addresses known mod `2^bits` only are disjoint when their residues are.
            let bits = lanes.clone().flat_map(|l| a.0.lanes[l].iter().chain(&b.0.lanes[l])).map(|r| r.bits).min().unwrap_or(32);
            let ring = 1u64 << bits;
            if ring < unit {
                return Err(LaneRefusal::Overlap);
            }
            pieces.clear();
            for lane in lanes {
                for (side, (at, elems)) in [a, b].into_iter().enumerate() {
                    for (r, &(offset, bytes)) in at.lanes[lane].iter().flat_map(|r| elems.iter().map(move |e| (r, e))) {
                        let start = u64::from(r.low.wrapping_add(offset)) & (ring - 1);
                        let (start, end) = (start / unit * unit, (start + u64::from(bytes)).next_multiple_of(unit));
                        if end - start > ring {
                            return Err(LaneRefusal::Overlap);
                        }
                        pieces.push((start, end.min(ring), lane, side));
                        if end > ring {
                            pieces.push((0, end - ring, lane, side));
                        }
                    }
                }
            }
            if rings_overlap(&mut pieces) {
                return Err(LaneRefusal::Overlap);
            }
        }
        Ok(())
    }
}

/// Which `ordered` LDS accesses run plain; `hazards` lists every access pair the lanes' order may matter for, and `NativeLds` fences the LDS ones.
pub(super) fn unordered_lanes(
    m: &Module,
    ordered: &[ValueId],
    paths: &mut LanePaths,
    facts: &VisitFacts,
    hazards: impl FnOnce() -> Vec<(ValueId, ValueId)>,
) -> Vec<(ValueId, Result<(), LaneRefusal>)> {
    let mut proofs: Vec<(ValueId, Result<(), LaneRefusal>)> = ordered.iter().map(|&x| (x, paths.private(x, facts))).collect();
    if proofs.iter().all(|(_, r)| r.is_err()) {
        return proofs;
    }
    let flat = |v: ValueId| matches!(&m.values[v.index()].op, Op::Mem(a) if a.space == MemSpace::Flat);
    let mut pairs = hazards();
    pairs.retain(|&(a, b)| flat(a) || flat(b));
    for (x, r) in &mut proofs {
        // A flat access has no LDS fence site.
        if r.is_ok() && pairs.iter().any(|&(a, b)| a == *x || b == *x) {
            *r = Err(LaneRefusal::OrderRelied);
        }
    }
    proofs
}
