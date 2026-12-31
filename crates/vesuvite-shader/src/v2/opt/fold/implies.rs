use super::*;

mod sig;
pub(super) use sig::Sigs;

/// `a ⊆ b` over the SSA mask algebra; false means unproved.
#[cfg(test)]
pub(in crate::v2) fn implies(m: &Module, a: ValueId, b: ValueId, depth: u32) -> bool {
    implies_in(m, &Loops::default(), a, b, depth)
}

#[inline(always)]
pub(super) fn pack_pair(a: ValueId, b: ValueId) -> u64 {
    (u64::from(a.0) << 32) | u64::from(b.0)
}

#[inline(always)]
fn eq_peeled(m: &Module, x: ValueId, target: ValueId) -> bool {
    x == target || (matches!(m.values[x.index()].op, Op::Bitcast(_)) && same_type_source(m, x) == target)
}

/// `implies` sharing `loops`, the invariance memo of one unchanged module snapshot.
pub(in crate::v2) fn implies_in(m: &Module, loops: &Loops, a: ValueId, b: ValueId, depth: u32) -> bool {
    let mut assumed = Assumed::default();
    let res = implies_under(m, loops, a, b, depth, &mut assumed);
    debug_assert!(assumed.pairs.is_empty());
    res
}

/// The coinductive `(phi, b)` hypotheses in force, and per stack height the results proved under exactly that prefix.
#[derive(Default)]
pub(super) struct Assumed {
    pub(super) pairs: Vec<(ValueId, ValueId)>,
    pub(super) memo: Vec<FxMap<u64, (u16, i16)>>,
}

impl Assumed {
    pub(super) fn push(&mut self, loops: &Loops, pair: (ValueId, ValueId)) {
        self.pairs.push(pair);
        let mut map = loops.memo_pool.borrow_mut().pop().unwrap_or_default();
        map.clear();
        self.memo.push(map);
    }

    pub(super) fn pop(&mut self, loops: &Loops) {
        self.pairs.pop();
        if let Some(mut map) = self.memo.pop() {
            map.clear();
            let mut pool = loops.memo_pool.borrow_mut();
            if pool.len() < 8 {
                pool.push(map);
            }
        }
    }
}

/// `implies` assuming each `(phi, b)` in `assumed`: a phi whose every arm is `⊆ b` given `phi ⊆ b` is `⊆ b` by induction on iterations.
pub(super) fn implies_under(
    m: &Module,
    loops: &Loops,
    a: ValueId,
    b: ValueId,
    depth: u32,
    assumed: &mut Assumed,
) -> bool {
    if a == b {
        return true;
    }
    let (a, op_a) = match &m.values[a.index()].op {
        Op::Bitcast(_) => {
            let a = same_type_source(m, a);
            (a, &m.values[a.index()].op)
        }
        op => (a, op),
    };
    let (b, op_b) = match &m.values[b.index()].op {
        Op::Bitcast(_) => {
            let b = same_type_source(m, b);
            (b, &m.values[b.index()].op)
        }
        op => (b, op),
    };
    if a == b {
        return true;
    }
    let full = ones(m.guest);
    match (op_a, op_b) {
        (Op::Bits(0), _) => return true,
        (_, Op::Bits(k)) if *k == full => return true,
        (Op::Bits(x), Op::Bits(y)) => return x & !y == 0,
        (_, Op::EntryExec) if compute(m.stage) && whole_waves(m) => return true,
        _ => {}
    }
    if !assumed.pairs.is_empty() && assumed.pairs.contains(&(a, b)) {
        return true;
    }
    if depth == 0 {
        return matches!(op_a, Op::Mask(MaskOp::Ballot, _))
            && matches!(op_b, Op::Mask(MaskOp::Ballot, _))
            && ballot_within(m, a, b);
    }
    if loops.refuted(a, b, &assumed.pairs) == Some(true) {
        debug_assert!(!loops.undescribed(|| implies_step(m, loops, a, b, depth, assumed)), "refuted a provable {a:?} ⊆ {b:?}");
        return false;
    }
    let left_decomposes = match op_a {
        Op::Mask(MaskOp::And, args) => {
            if let &[p, q] = args.as_slice()
                && (eq_peeled(m, p, b) || eq_peeled(m, q, b))
            {
                return true;
            }
            true
        }
        Op::Mask(MaskOp::AndN2, args) => {
            if let &[p, _] = args.as_slice()
                && eq_peeled(m, p, b)
            {
                return true;
            }
            true
        }
        Op::Mask(MaskOp::Or | MaskOp::Xor | MaskOp::FromBits, _) => true,
        Op::Select { .. } => m.values[a.index()].ty == Ty::Mask,
        Op::Phi(arms) => m.values[a.index()].ty == Ty::Mask && !arms.is_empty(),
        _ => false,
    };
    let right_decomposes = match op_b {
        Op::Mask(MaskOp::Or, args) => {
            if let &[p, q] = args.as_slice()
                && (eq_peeled(m, p, a) || eq_peeled(m, q, a))
            {
                return true;
            }
            true
        }
        Op::Mask(MaskOp::OrN2, args) => {
            if let &[p, _] = args.as_slice()
                && eq_peeled(m, p, a)
            {
                return true;
            }
            true
        }
        Op::Mask(MaskOp::Wqm, args) => {
            if let Some(&p) = args.as_slice().first()
                && eq_peeled(m, p, a)
            {
                return true;
            }
            true
        }
        Op::Mask(MaskOp::And, _) => true,
        _ => false,
    };
    if !left_decomposes && !right_decomposes {
        return matches!(op_a, Op::Mask(MaskOp::Ballot, _))
            && matches!(op_b, Op::Mask(MaskOp::Ballot, _))
            && ballot_within(m, a, b);
    }
    if !assumed.pairs.is_empty() {
        let key = pack_pair(a, b);
        let d = depth.min(i16::MAX as u32) as u16;
        if let Some(&(holds, fails)) = assumed.memo.last().and_then(|memo| memo.get(&key)) {
            if holds <= d {
                loops.steps.set(loops.steps.get() + 1);
                return true;
            }
            if fails >= 0 && (fails as u16) >= d {
                loops.steps.set(loops.steps.get() + 1);
                return false;
            }
        }
        if loops.proved(a, b, depth) == Some(true) {
            return true;
        }
        let proved = implies_step(m, loops, a, b, depth, assumed);
        if let Some(memo) = assumed.memo.last_mut() {
            let (holds, fails) = memo.entry(key).or_insert((u16::MAX, -1));
            if proved {
                *holds = (*holds).min(d);
            } else {
                *fails = (*fails).max(d as i16);
            }
        }
        return proved;
    }
    if let Some(known) = loops.proved(a, b, depth) {
        return known;
    }
    let proved = implies_step(m, loops, a, b, depth, assumed);
    loops.record(a, b, depth, proved);
    proved
}

/// `x` is the entry EXEC of a compute group filling every guest wave, which holds every lane.
pub(super) fn entry_all(m: &Module, x: ValueId) -> bool {
    matches!(m.values[x.index()].op, Op::EntryExec) && compute(m.stage) && whole_waves(m)
}

/// One `implies_under` step on retype-peeled `a` and `b` with `depth > 0` (constants, `a == b`, `entry_all` and `assumed` already checked).
pub(super) fn implies_step(
    m: &Module,
    loops: &Loops,
    a: ValueId,
    b: ValueId,
    depth: u32,
    assumed: &mut Assumed,
) -> bool {
    loops.steps.set(loops.steps.get() + 1);
    let op = |x: ValueId| &m.values[x.index()].op;
    if matches!(op(a), Op::Mask(MaskOp::Ballot, _))
        && matches!(op(b), Op::Mask(MaskOp::Ballot, _))
        && ballot_within(m, a, b)
    {
        return true;
    }
    let d = depth - 1;
    let pair = |args: &super::super::super::ir::Args| match args.as_slice() {
        &[p, q] => Some((p, q)),
        _ => None,
    };
    let mask = |x: ValueId| m.values[x.index()].ty == Ty::Mask;
    let mut sub = |x: ValueId, y: ValueId| implies_under(m, loops, x, y, d, assumed);
    let left = match op(a) {
        Op::Mask(MaskOp::And, args) => pair(args).is_some_and(|(p, q)| sub(p, b) || sub(q, b)),
        Op::Mask(MaskOp::AndN2, args) => pair(args).is_some_and(|(p, _)| sub(p, b)),
        Op::Mask(MaskOp::Or | MaskOp::Xor, args) => pair(args).is_some_and(|(p, q)| sub(p, b) && sub(q, b)),
        Op::Select { yes, no, .. } if mask(a) => sub(*yes, b) && sub(*no, b),
        Op::Phi(arms) if mask(a) && arms.iter().any(|&(_, x)| loops.arm_refuted(m, x, (a, b), &assumed.pairs)) => false,
        Op::Phi(arms) if mask(a) && !arms.is_empty() => {
            let hyp = loops.dominated_back_arms(m, arms, b).unwrap_or(Inductive::All);
            let entry_ok = arms.iter().enumerate().all(|(i, &(_, x))| hyp.get(i) || implies_under(m, loops, x, b, d, assumed));
            entry_ok && (matches!(hyp, Inductive::Bits(0)) || {
                assumed.push(loops, (a, b));
                let all = arms.iter().enumerate().all(|(i, &(_, x))| !hyp.get(i) || implies_under(m, loops, x, b, d, assumed));
                assumed.pop(loops);
                // Asked last: most arms fail first, and the answer may take a whole-module dependency graph.
                all && (!matches!(hyp, Inductive::All) || loops.invariant_across(m, arms, b))
            })
        }
        Op::Mask(MaskOp::FromBits, args) => {
            let full = ones(m.guest);
            args.as_slice().first().and_then(|&w| guest_words(w, full, &op)).is_some_and(|(lo, hi)| {
                let mut walk = HalvesWalk { m, loops, b, d, stack: Vec::new(), leaves: HALVES_LEAVES };
                std::iter::once((lo, false)).chain(hi.map(|h| (h, true))).all(|(w, high)| walk.within(w, high, HALVES_NEST, assumed))
            })
        }
        _ => false,
    };
    if left {
        return true;
    }
    let mut sub = |x: ValueId, y: ValueId| implies_under(m, loops, x, y, d, assumed);
    match op(b) {
        Op::Mask(MaskOp::Or, args) => pair(args).is_some_and(|(p, q)| sub(a, p) || sub(a, q)),
        Op::Mask(MaskOp::OrN2, args) => pair(args).is_some_and(|(p, _)| sub(a, p)),
        Op::Mask(MaskOp::And, args) => pair(args).is_some_and(|(p, q)| sub(a, p) && sub(a, q)),
        Op::Mask(MaskOp::Wqm, args) => args.as_slice().first().is_some_and(|&p| sub(a, p)),
        _ => false,
    }
}

/// Phi levels and leaves one `FromBits` halves decode visits before it gives up (fail-closed).
pub(super) const HALVES_NEST: u32 = 4;
pub(super) const HALVES_LEAVES: u32 = 16;

/// Decodes the words under a `FromBits` against `b` at depth `d` without spending it; `stack` holds assumed word phis.
pub(super) struct HalvesWalk<'a> {
    pub(super) m: &'a Module,
    pub(super) loops: &'a Loops,
    pub(super) b: ValueId,
    pub(super) d: u32,
    pub(super) stack: Vec<ValueId>,
    pub(super) leaves: u32,
}

/// One node of a word tree under `FromBits`.
pub(super) enum Word<'a> {
    Zero,
    /// `Half{high}(x)` in the word of the same half: `x`'s bits there.
    Half(ValueId),
    Phi(&'a [(EdgeId, ValueId)]),
    Other,
}

/// Classifies retype-peeled word `w`, the high word at Wave64 when `high`.
pub(super) fn word(m: &Module, w: ValueId, high: bool) -> (ValueId, Word<'_>) {
    let w = same_type_source(m, w);
    let node = match &m.values[w.index()].op {
        Op::Bits(0) => Word::Zero,
        Op::Mask(MaskOp::Half { high: h }, args) if *h == high => args.as_slice().first().map_or(Word::Other, |&x| Word::Half(x)),
        Op::Phi(arms) if !arms.is_empty() => Word::Phi(arms),
        _ => Word::Other,
    };
    (w, node)
}

/// `Side::of`'s unbounded view of word `w`: pushes each `Half` leaf's mask, returning whether a zero leaf is reachable.
pub(super) fn word_leaves(m: &Module, w: ValueId, high: bool, seen: &mut Vec<ValueId>, push: &mut impl FnMut(ValueId)) -> bool {
    match word(m, w, high) {
        (_, Word::Zero) => true,
        (_, Word::Half(x)) => {
            push(x);
            false
        }
        (w, Word::Phi(arms)) if !seen.contains(&w) => {
            seen.push(w);
            arms.iter().fold(false, |zero, &(_, x)| word_leaves(m, x, high, seen, push) | zero)
        }
        _ => false,
    }
}

impl HalvesWalk<'_> {
    /// Word `w` is a phi tree over `0` and `Half{high}(x ⊆ b)` leaves; halves are independent bitfields, so each word stands alone.
    pub(super) fn within(&mut self, w: ValueId, high: bool, nest: u32, assumed: &mut Assumed) -> bool {
        let (m, loops, b) = (self.m, self.loops, self.b);
        match word(m, w, high) {
            (_, Word::Zero) => true,
            (_, Word::Half(x)) => {
                if self.leaves == 0 {
                    return false;
                }
                self.leaves -= 1;
                implies_under(m, loops, x, b, self.d, assumed)
            }
            (w, Word::Phi(arms)) => {
                if self.stack.contains(&w) {
                    return true;
                }
                if self.leaves > 0
                    && let Some(p) = loops.lockstep_mask(m, w, arms, high)
                {
                    self.leaves -= 1;
                    if implies_under(m, loops, p, b, self.d, assumed) {
                        return true;
                    }
                }
                if nest == 0 {
                    return false;
                }
                let hyp = loops.dominated_back_arms(m, arms, b).unwrap_or(Inductive::All);
                let entry_ok = arms.iter().enumerate().all(|(i, &(_, x))| hyp.get(i) || self.within(x, high, nest - 1, assumed));
                entry_ok && {
                    self.stack.push(w);
                    let all = arms.iter().enumerate().all(|(i, &(_, x))| !hyp.get(i) || self.within(x, high, nest - 1, assumed));
                    self.stack.pop();
                    all && (!matches!(hyp, Inductive::All) || loops.invariant_across(m, arms, b))
                }
            }
            _ => false,
        }
    }
}
