use super::*;

#[derive(Clone)]
pub(super) enum UniformBool {
    Const(bool),
    Val(ValueId),
    Not(Box<UniformBool>),
    Bin(IntOp, Box<UniformBool>, Box<UniformBool>),
    Select(ValueId, Box<UniformBool>, Box<UniformBool>),
}

impl UniformBool {
    pub(super) fn not(self) -> Self {
        match self {
            Self::Const(b) => Self::Const(!b),
            Self::Not(x) => *x,
            x => Self::Not(Box::new(x)),
        }
    }

    pub(super) fn and(a: Self, b: Self) -> Self {
        match (a, b) {
            (Self::Const(false), _) | (_, Self::Const(false)) => Self::Const(false),
            (Self::Const(true), x) | (x, Self::Const(true)) => x,
            (a, b) => Self::Bin(IntOp::And, Box::new(a), Box::new(b)),
        }
    }

    pub(super) fn or(a: Self, b: Self) -> Self {
        match (a, b) {
            (Self::Const(true), _) | (_, Self::Const(true)) => Self::Const(true),
            (Self::Const(false), x) | (x, Self::Const(false)) => x,
            (a, b) => Self::Bin(IntOp::Or, Box::new(a), Box::new(b)),
        }
    }

    pub(super) fn xor(a: Self, b: Self) -> Self {
        match (a, b) {
            (Self::Const(false), x) | (x, Self::Const(false)) => x,
            (Self::Const(true), x) | (x, Self::Const(true)) => x.not(),
            (a, b) => Self::Bin(IntOp::Xor, Box::new(a), Box::new(b)),
        }
    }

    pub(super) fn emit(self, m: &mut Module, offset: usize, consts: &mut Consts, placed: &mut Vec<ValueId>) -> ValueId {
        match self {
            Self::Const(k) => consts.get(m, Ty::BOOL, u64::from(k)),
            Self::Val(v) => v,
            Self::Not(x) => {
                let x = x.emit(m, offset, consts, placed);
                let (f, t) = (consts.get(m, Ty::BOOL, 0), consts.get(m, Ty::BOOL, 1));
                let id = super::super::push(m, offset, Ty::BOOL, Op::Select { condition: x, yes: f, no: t });
                placed.push(id);
                id
            }
            Self::Bin(op, a, b) => {
                let a = a.emit(m, offset, consts, placed);
                let b = b.emit(m, offset, consts, placed);
                let (yes, no) = match op {
                    IntOp::And => (b, consts.get(m, Ty::BOOL, 0)),
                    IntOp::Or => (consts.get(m, Ty::BOOL, 1), b),
                    IntOp::Xor => {
                        let (f, t) = (consts.get(m, Ty::BOOL, 0), consts.get(m, Ty::BOOL, 1));
                        let nb = super::super::push(m, offset, Ty::BOOL, Op::Select { condition: b, yes: f, no: t });
                        placed.push(nb);
                        (nb, b)
                    }
                    _ => unreachable!(),
                };
                let id = super::super::push(m, offset, Ty::BOOL, Op::Select { condition: a, yes, no });
                placed.push(id);
                id
            }
            Self::Select(c, y, n) => {
                let y = y.emit(m, offset, consts, placed);
                let n = n.emit(m, offset, consts, placed);
                let id = super::super::push(m, offset, Ty::BOOL, Op::Select { condition: c, yes: y, no: n });
                placed.push(id);
                id
            }
        }
    }
}

const UNI_FALSE_SEL: u8 = 1;
const UNI_TRUE: u8 = 2;
const UNI_FALSE_IMMUNE: u8 = 3;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum StrictUni {
    Uniform,
    VaryingSelectDependent,
    VaryingSelectImmune,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum DepStatus {
    Ok,
    FailSelectDep,
    FailSelectImmune,
}

#[derive(Default)]
pub(super) struct StrictUniformScratch {
    pub(super) stamp: Vec<u32>,
    pub(super) mark: u32,
    pub(super) work_direct: Vec<ValueId>,
    pub(super) work_via_sel: Vec<ValueId>,
    pub(super) visited: Vec<ValueId>,
    pub(super) uni_stamp: Vec<u32>,
    pub(super) uni_val: Vec<u8>,
    pub(super) uni_mark: u32,
    pub(super) parent: Vec<u32>,
}

impl StrictUniformScratch {
    pub(super) fn reset_cache(&mut self, n: usize) {
        if self.uni_stamp.len() < n {
            self.uni_stamp.resize(n, 0);
            self.uni_val.resize(n, 0);
        }
        self.uni_mark = self.uni_mark.wrapping_add(1);
        if self.uni_mark == 0 {
            self.uni_stamp.fill(0);
            self.uni_mark = 1;
        }
    }

    #[inline(always)]
    fn push_direct(
        &mut self,
        o: ValueId,
        parent: ValueId,
        n: usize,
        direct_mark: u32,
        uni_mark: u32,
    ) -> DepStatus {
        let oi = o.index();
        if oi >= n {
            return DepStatus::FailSelectDep;
        }
        if self.uni_stamp[oi] == uni_mark {
            return match self.uni_val[oi] {
                UNI_TRUE => DepStatus::Ok,
                UNI_FALSE_IMMUNE => DepStatus::FailSelectImmune,
                _ => DepStatus::FailSelectDep,
            };
        }
        if self.stamp[oi] != direct_mark {
            self.stamp[oi] = direct_mark;
            self.parent[oi] = parent.0;
            self.work_direct.push(o);
        }
        DepStatus::Ok
    }

    #[inline(always)]
    fn push_via_sel(
        &mut self,
        o: ValueId,
        parent: ValueId,
        n: usize,
        direct_mark: u32,
        sel_mark: u32,
        uni_mark: u32,
    ) -> DepStatus {
        let oi = o.index();
        if oi >= n {
            return DepStatus::FailSelectDep;
        }
        if self.uni_stamp[oi] == uni_mark {
            return match self.uni_val[oi] {
                UNI_TRUE => DepStatus::Ok,
                UNI_FALSE_IMMUNE => DepStatus::FailSelectImmune,
                _ => DepStatus::FailSelectDep,
            };
        }
        if self.stamp[oi] != direct_mark && self.stamp[oi] != sel_mark {
            self.stamp[oi] = sel_mark;
            self.parent[oi] = parent.0;
            self.work_via_sel.push(o);
        }
        DepStatus::Ok
    }
}

#[inline(always)]
fn is_unguarded_select(val: &Value) -> bool {
    val.guard.is_none() && matches!(val.op, Op::Select { .. })
}

fn for_each_uniform_dep(
    m: &Module,
    x: ValueId,
    val: &Value,
    writes: &BufferWrites,
    mut on_dep: impl FnMut(ValueId) -> bool,
) -> bool {
    match &val.op {
        Op::Bits(_)
        | Op::Input(Input::UserSgpr(_))
        | Op::Sys(SysValue::WorkgroupId(_) | SysValue::GroupInfo | SysValue::Pc(_))
        | Op::Descriptor(ResourceProvenance::Root { .. } | ResourceProvenance::ImmediateSampler(_))
        | Op::Lane(LaneOp::ReadFirst, _)
        | Op::Mask(MaskOp::FindLsb | MaskOp::Any, _) => true,
        Op::Lane(LaneOp::Read, a) => match a.as_slice() {
            &[_, lane] => {
                on_dep(lane);
                true
            }
            _ => false,
        },
        Op::Descriptor(ResourceProvenance::Table { index, .. } | ResourceProvenance::Heap { index, .. }) => {
            on_dep(*index);
            true
        }
        Op::Phi(arms) => {
            for &(_, a) in arms {
                if a != x && !on_dep(a) {
                    break;
                }
            }
            true
        }
        Op::DescriptorPhi(arms) => {
            for (_, arm) in arms {
                match arm {
                    DescriptorArm::Bound(a) => {
                        if !on_dep(*a) {
                            return true;
                        }
                    }
                    _ => return false,
                }
            }
            true
        }
        Op::Loaded(e) => match m.values.get(e.0.index()) {
            Some(ev) if ev.guard.is_none() => match &ev.op {
                Op::Mem(a)
                    if a.space == MemSpace::Scalar
                        && a.op == MemOp::Load
                        && a.guard.is_none()
                        && stable_load(m, a, writes) =>
                {
                    for o in a.descriptor.into_iter().chain(address_operands(a)) {
                        if !on_dep(o) {
                            break;
                        }
                    }
                    true
                }
                _ => false,
            },
            _ => false,
        },
        Op::Select { .. }
        | Op::Int(..)
        | Op::Fp(..)
        | Op::Cvt(..)
        | Op::Bitcast(_)
        | Op::Extract { .. }
        | Op::Compose(_)
        | Op::DescWord { .. } => {
            let mut keep_going = true;
            val.op.for_each_operand(|o| {
                if keep_going {
                    keep_going = on_dep(o);
                }
            });
            true
        }
        _ => false,
    }
}

/// `v` holds one value in every lane of the wave: pure ops over uniform operands, or the wave-level scalars
/// `ReadFirst(_)`, `FindLsb(_)`, `Any(_)` and `Read(_, lane)` at a uniform `lane`, whatever their source.
#[cfg(test)]
pub(super) fn strict_uniform(m: &Module, v: ValueId, cache: &mut FxMap<ValueId, bool>) -> bool {
    if let Some(&ok) = cache.get(&v) {
        return ok;
    }
    let mut scratch = StrictUniformScratch::default();
    scratch.reset_cache(m.values.len());
    for (&k, &val) in cache.iter() {
        if k.index() < m.values.len() {
            scratch.uni_stamp[k.index()] = scratch.uni_mark;
            scratch.uni_val[k.index()] = if val { UNI_TRUE } else { UNI_FALSE_SEL };
        }
    }
    let ok = strict_uniform_with_scratch(m, v, &mut scratch);
    cache.insert(v, ok);
    ok
}

#[cfg(test)]
pub(super) fn strict_uniform_with_scratch(m: &Module, v: ValueId, scratch: &mut StrictUniformScratch) -> bool {
    strict_uniform_class(m, v, &BufferWrites::default(), scratch) == StrictUni::Uniform
}

pub(super) fn strict_uniform_class(
    m: &Module,
    v: ValueId,
    writes: &BufferWrites,
    scratch: &mut StrictUniformScratch,
) -> StrictUni {
    let n = m.values.len();
    if v.index() >= n {
        return StrictUni::VaryingSelectDependent;
    }
    if scratch.uni_mark == 0 {
        scratch.reset_cache(n);
    } else if scratch.uni_stamp.len() < n {
        scratch.uni_stamp.resize(n, 0);
        scratch.uni_val.resize(n, 0);
    }
    let uni_mark = scratch.uni_mark;
    if scratch.uni_stamp[v.index()] == uni_mark {
        return match scratch.uni_val[v.index()] {
            UNI_TRUE => StrictUni::Uniform,
            UNI_FALSE_IMMUNE => StrictUni::VaryingSelectImmune,
            _ => StrictUni::VaryingSelectDependent,
        };
    }
    if scratch.stamp.len() < n {
        scratch.stamp.resize(n, 0);
    }
    if scratch.parent.len() < n {
        scratch.parent.resize(n, u32::MAX);
    }
    let (direct_mark, sel_mark) = match scratch.mark.checked_add(2) {
        Some(hi) => {
            scratch.mark = hi;
            (hi - 1, hi)
        }
        None => {
            scratch.stamp.fill(0);
            scratch.mark = 2;
            (1, 2)
        }
    };
    scratch.stamp[v.index()] = direct_mark;
    scratch.parent[v.index()] = u32::MAX;
    scratch.work_direct.clear();
    scratch.work_via_sel.clear();
    scratch.work_direct.push(v);
    scratch.visited.clear();

    // Exhaust the select-free cone first so a varying Select sibling cannot mask a select-immune witness.
    let mut direct_fail: Option<ValueId> = None;
    let mut sel_fail_node: Option<ValueId> = None;
    while let Some(x) = scratch.work_direct.pop() {
        if scratch.visited.len() > UNIFORM_CONE {
            scratch.uni_stamp[v.index()] = uni_mark;
            scratch.uni_val[v.index()] = UNI_FALSE_SEL;
            return StrictUni::VaryingSelectDependent;
        }
        scratch.visited.push(x);
        let val = &m.values[x.index()];
        if val.guard.is_some() {
            direct_fail = Some(x);
            break;
        }
        if matches!(val.op, Op::Select { .. }) {
            if sel_fail_node.is_none() {
                val.op.for_each_operand(|o| {
                    if sel_fail_node.is_none()
                        && scratch.push_via_sel(o, x, n, direct_mark, sel_mark, uni_mark) != DepStatus::Ok
                    {
                        sel_fail_node = Some(x);
                    }
                });
            }
            continue;
        }
        let ok = for_each_uniform_dep(m, x, val, writes, |o| match scratch.push_direct(o, x, n, direct_mark, uni_mark) {
            DepStatus::Ok => true,
            DepStatus::FailSelectDep => {
                sel_fail_node.get_or_insert(x);
                true
            }
            DepStatus::FailSelectImmune => {
                direct_fail = Some(x);
                false
            }
        });
        if !ok {
            direct_fail = Some(x);
        }
        if direct_fail.is_some() {
            break;
        }
    }

    if let Some(fail) = direct_fail {
        let mut cur = fail.0;
        while cur != u32::MAX {
            let ci = cur as usize;
            scratch.uni_stamp[ci] = uni_mark;
            scratch.uni_val[ci] = UNI_FALSE_IMMUNE;
            cur = scratch.parent[ci];
        }
        return StrictUni::VaryingSelectImmune;
    }

    if let Some(fn_id) = sel_fail_node {
        let mut cur = fn_id.0;
        while cur != u32::MAX {
            let ci = cur as usize;
            if scratch.stamp[ci] == direct_mark || is_unguarded_select(&m.values[ci]) {
                scratch.uni_stamp[ci] = uni_mark;
                scratch.uni_val[ci] = UNI_FALSE_SEL;
            }
            cur = scratch.parent[ci];
        }
        return StrictUni::VaryingSelectDependent;
    }

    let mut sel_status = DepStatus::Ok;
    let mut sel_fail: Option<ValueId> = None;
    while let Some(x) = scratch.work_via_sel.pop() {
        if scratch.stamp[x.index()] == direct_mark {
            continue;
        }
        if scratch.visited.len() > UNIFORM_CONE {
            scratch.uni_stamp[v.index()] = uni_mark;
            scratch.uni_val[v.index()] = UNI_FALSE_SEL;
            return StrictUni::VaryingSelectDependent;
        }
        scratch.visited.push(x);
        let val = &m.values[x.index()];
        if val.guard.is_some() {
            sel_status = DepStatus::FailSelectImmune;
            sel_fail = Some(x);
            break;
        }
        let ok = for_each_uniform_dep(m, x, val, writes, |o| {
            let st = scratch.push_via_sel(o, x, n, direct_mark, sel_mark, uni_mark);
            if st != DepStatus::Ok {
                sel_status = st;
                sel_fail = Some(x);
                false
            } else {
                true
            }
        });
        if !ok {
            sel_status = DepStatus::FailSelectImmune;
            sel_fail = Some(x);
        }
        if sel_fail.is_some() {
            break;
        }
    }

    if let Some(fail) = sel_fail {
        let mut cur = fail.0;
        let mut seen_select = sel_status == DepStatus::FailSelectDep;
        while cur != u32::MAX {
            let ci = cur as usize;
            if is_unguarded_select(&m.values[ci]) {
                seen_select = true;
            }
            if seen_select {
                // Only cache UNI_FALSE_SEL on unguarded Selects or v's exhausted direct cone.
                if scratch.stamp[ci] == direct_mark || is_unguarded_select(&m.values[ci]) {
                    scratch.uni_stamp[ci] = uni_mark;
                    scratch.uni_val[ci] = UNI_FALSE_SEL;
                }
            } else {
                scratch.uni_stamp[ci] = uni_mark;
                scratch.uni_val[ci] = UNI_FALSE_IMMUNE;
            }
            cur = scratch.parent[ci];
        }
        return StrictUni::VaryingSelectDependent;
    }

    for &x in &scratch.visited {
        let xi = x.index();
        scratch.uni_stamp[xi] = uni_mark;
        scratch.uni_val[xi] = UNI_TRUE;
    }
    StrictUni::Uniform
}

/// Decompose `mask` into a wave-uniform boolean `P` such that `mask & base == (P ? base : 0)`.
#[allow(clippy::too_many_arguments)]
pub(super) fn uniform_on_mask(
    m: &Module,
    writes: &BufferWrites,
    uni_scratch: &mut StrictUniformScratch,
    loops: &Loops,
    mask: ValueId,
    base: ValueId,
    full: u64,
    allow_ballot: bool,
    depth: u8,
    memo: &mut FxMap<(u64, u8), (Option<UniformBool>, bool)>,
) -> (Option<UniformBool>, bool) {
    if depth == 0 || m.values[mask.index()].guard.is_some() {
        return (None, false);
    }
    if mask == base || same_type_source(m, mask) == same_type_source(m, base) {
        return (Some(UniformBool::Const(true)), false);
    }
    let key_depth = match &m.values[mask.index()].op {
        Op::Mask(MaskOp::And | MaskOp::Or | MaskOp::Not | MaskOp::Xor | MaskOp::AndN2, _) | Op::Select { .. } => depth,
        _ => 0,
    };
    let key = (pack_pair(mask, base), key_depth);
    if let Some(cached) = memo.get(&key) {
        return cached.clone();
    }
    let res = uniform_on_mask_uncached(m, writes, uni_scratch, loops, mask, base, full, allow_ballot, depth, memo);
    if memo.len() >= 16_384 {
        memo.clear();
    }
    memo.insert(key, res.clone());
    res
}

#[allow(clippy::too_many_arguments)]
pub(super) fn uniform_on_mask_uncached(
    m: &Module,
    writes: &BufferWrites,
    uni_scratch: &mut StrictUniformScratch,
    loops: &Loops,
    mask: ValueId,
    base: ValueId,
    full: u64,
    allow_ballot: bool,
    depth: u8,
    memo: &mut FxMap<(u64, u8), (Option<UniformBool>, bool)>,
) -> (Option<UniformBool>, bool) {
    let v = &m.values[mask.index()];
    match &v.op {
        Op::Bits(0) => return (Some(UniformBool::Const(false)), false),
        Op::Bits(k) if *k == full => return (Some(UniformBool::Const(true)), false),
        Op::Mask(MaskOp::Ballot, a) => {
            let mut saw_uni_false = false;
            if allow_ballot
                && let &[cond] = a.as_slice()
                && m.values[cond.index()].ty == Ty::BOOL
            {
                match strict_uniform_class(m, cond, writes, uni_scratch) {
                    StrictUni::Uniform => return (Some(UniformBool::Val(cond)), false),
                    StrictUni::VaryingSelectDependent => saw_uni_false = true,
                    StrictUni::VaryingSelectImmune => {}
                }
            }
            return if implies_in(m, loops, base, mask, ABSORB_DEPTH) {
                (Some(UniformBool::Const(true)), false)
            } else {
                (None, saw_uni_false)
            };
        }
        Op::Mask(MaskOp::And, a) => {
            let &[x, y] = a.as_slice() else {
                return (implies_in(m, loops, base, mask, ABSORB_DEPTH).then_some(UniformBool::Const(true)), false);
            };
            if depth == 1 {
                return (implies_in(m, loops, base, mask, ABSORB_DEPTH).then_some(UniformBool::Const(true)), false);
            }
            let (ux, dx) = uniform_on_mask(m, writes, uni_scratch, loops, x, base, full, allow_ballot, depth - 1, memo);
            if matches!(ux, Some(UniformBool::Const(false))) {
                return (Some(UniformBool::Const(false)), false);
            }
            let (uy, dy) = uniform_on_mask(m, writes, uni_scratch, loops, y, base, full, allow_ballot, depth - 1, memo);
            return match (ux, uy) {
                (_, Some(UniformBool::Const(false))) => (Some(UniformBool::Const(false)), false),
                (Some(a), Some(b)) => (Some(UniformBool::and(a, b)), false),
                _ => (None, dx || dy),
            };
        }
        _ => {}
    }
    if implies_in(m, loops, base, mask, ABSORB_DEPTH) {
        return (Some(UniformBool::Const(true)), false);
    }
    match &v.op {
        Op::Mask(MaskOp::Not, a) => {
            let &[x] = a.as_slice() else { return (None, false) };
            let (ux, dx) = uniform_on_mask(m, writes, uni_scratch, loops, x, base, full, allow_ballot, depth - 1, memo);
            match ux {
                Some(u) => (Some(u.not()), false),
                None => (None, dx),
            }
        }
        Op::Mask(MaskOp::Or, a) => {
            let &[x, y] = a.as_slice() else { return (None, false) };
            let (ux, dx) = uniform_on_mask(m, writes, uni_scratch, loops, x, base, full, allow_ballot, depth - 1, memo);
            if matches!(ux, Some(UniformBool::Const(true))) {
                return (Some(UniformBool::Const(true)), false);
            }
            let (uy, dy) = uniform_on_mask(m, writes, uni_scratch, loops, y, base, full, allow_ballot, depth - 1, memo);
            match (ux, uy) {
                (_, Some(UniformBool::Const(true))) => (Some(UniformBool::Const(true)), false),
                (Some(a), Some(b)) => (Some(UniformBool::or(a, b)), false),
                _ => (None, dx || dy),
            }
        }
        Op::Mask(MaskOp::Xor, a) => {
            let &[x, y] = a.as_slice() else { return (None, false) };
            let (ux, dx) = uniform_on_mask(m, writes, uni_scratch, loops, x, base, full, allow_ballot, depth - 1, memo);
            let Some(ux) = ux else { return (None, dx) };
            let (uy, dy) = uniform_on_mask(m, writes, uni_scratch, loops, y, base, full, allow_ballot, depth - 1, memo);
            let Some(uy) = uy else { return (None, dy) };
            (Some(UniformBool::xor(ux, uy)), false)
        }
        Op::Mask(MaskOp::AndN2, a) => {
            let &[x, y] = a.as_slice() else { return (None, false) };
            let (ux, dx) = uniform_on_mask(m, writes, uni_scratch, loops, x, base, full, allow_ballot, depth - 1, memo);
            let Some(ux) = ux else { return (None, dx) };
            let (uy, dy) = uniform_on_mask(m, writes, uni_scratch, loops, y, base, full, allow_ballot, depth - 1, memo);
            let Some(uy) = uy else { return (None, dy) };
            (Some(UniformBool::and(ux, uy.not())), false)
        }
        Op::Select { condition, yes, no } => {
            match strict_uniform_class(m, *condition, writes, uni_scratch) {
                StrictUni::Uniform => {}
                StrictUni::VaryingSelectDependent => return (None, true),
                StrictUni::VaryingSelectImmune => return (None, false),
            }
            let (uy, dy) = uniform_on_mask(m, writes, uni_scratch, loops, *yes, base, full, allow_ballot, depth - 1, memo);
            let Some(uy) = uy else { return (None, dy) };
            let (un, dn) = uniform_on_mask(m, writes, uni_scratch, loops, *no, base, full, allow_ballot, depth - 1, memo);
            let Some(un) = un else { return (None, dn) };
            (
                Some(match (uy, un) {
                    (UniformBool::Const(true), UniformBool::Const(false)) => UniformBool::Val(*condition),
                    (UniformBool::Const(false), UniformBool::Const(true)) => UniformBool::Val(*condition).not(),
                    (UniformBool::Const(a), UniformBool::Const(b)) if a == b => UniformBool::Const(a),
                    (y, n) => UniformBool::Select(*condition, Box::new(y), Box::new(n)),
                }),
                false,
            )
        }
        _ => (None, false),
    }
}

/// Collect up to 8 candidate base masks `E` that `mask` may be a subset of.
pub(super) fn base_mask_candidates(m: &Module, mask: ValueId, block_exec: ValueId) -> ([ValueId; 8], usize) {
    let mut out = [ValueId(0); 8];
    let mut len = 0usize;
    let push = |out: &mut [ValueId; 8], len: &mut usize, x: ValueId| {
        if *len < 8
            && m.values.get(x.index()).is_some_and(|v| v.ty == Ty::Mask && !matches!(v.op, Op::Bits(0)))
            && !out[..*len].contains(&x)
        {
            out[*len] = x;
            *len += 1;
        }
    };
    let mut work = [(ValueId(0), 0u8); 32];
    let mut wlen = 1usize;
    work[0] = (mask, 0u8);
    while wlen > 0 {
        wlen -= 1;
        let (x, depth) = work[wlen];
        if depth >= 4 || len >= 8 {
            continue;
        }
        let mut push_w = |arg: ValueId, d: u8| {
            if wlen < 32 {
                work[wlen] = (arg, d);
                wlen += 1;
            }
        };
        match &m.values[x.index()].op {
            Op::Select { yes, no, .. } => {
                push(&mut out, &mut len, *yes);
                push(&mut out, &mut len, *no);
                push_w(*yes, depth + 1);
                push_w(*no, depth + 1);
            }
            Op::Mask(MaskOp::And, a) => {
                for &arg in a.as_slice() {
                    push(&mut out, &mut len, arg);
                    push_w(arg, depth + 1);
                }
            }
            Op::Mask(MaskOp::AndN2, a) => {
                if let Some(&arg) = a.as_slice().first() {
                    push(&mut out, &mut len, arg);
                    push_w(arg, depth + 1);
                }
            }
            _ => {}
        }
    }
    push(&mut out, &mut len, block_exec);
    (out, len)
}
