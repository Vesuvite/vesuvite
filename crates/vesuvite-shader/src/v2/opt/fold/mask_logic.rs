use super::*;

const ATOM_TAG: u32 = 1 << 31;
const NO_ID: u32 = u32::MAX;

/// Reduced ordered decision diagram for one arbitrary lane. IDs 0 and 1 are terminals.
#[derive(Default)]
pub(super) struct MaskLogic {
    pub(super) nodes: Vec<(u32, u32, u32)>,
    pub(super) unique: FxMap<(u32, u32, u32), u32>,
    pub(super) memo: FxMap<(u8, u32, u32), u32>,
}

impl MaskLogic {
    #[inline(always)]
    pub(super) fn node(&mut self, atom: u32, lo: u32, hi: u32) -> Option<u32> {
        if lo == hi {
            return Some(lo);
        }
        // Represent single-variable atoms inline so bare masks never touch `nodes` or `unique`.
        if lo == 0 && hi == 1 && atom < ATOM_TAG - 1 {
            return Some(ATOM_TAG | atom);
        }
        if self.nodes.len() >= 131_072 {
            return None;
        }
        let key = (atom, lo, hi);
        Some(*self.unique.entry(key).or_insert_with(|| {
            self.nodes.push(key);
            self.nodes.len() as u32 + 1
        }))
    }

    #[inline(always)]
    pub(super) fn split(&self, id: u32) -> (u32, u32, u32) {
        if id < 2 {
            (u32::MAX, id, id)
        } else if id & ATOM_TAG != 0 {
            (id & !ATOM_TAG, 0, 1)
        } else {
            self.nodes[id as usize - 2]
        }
    }

    /// Truth table bit 2a+b is the result for a,b. Exhaustion never supplies a proof.
    pub(super) fn apply(&mut self, table: u8, mut a: u32, mut b: u32, depth: u32) -> Option<u32> {
        if a < 2 && b < 2 {
            return Some(u32::from((table >> (2 * a + b)) & 1));
        }
        // Exact ROBDD terminal and diagonal identities before memo lookup or recursion.
        if a == 0 {
            let (t0, t1) = (table & 1, (table >> 1) & 1);
            if t0 == t1 {
                return Some(u32::from(t0));
            }
            if t0 == 0 {
                return Some(b);
            }
        } else if a == 1 {
            let (t2, t3) = ((table >> 2) & 1, (table >> 3) & 1);
            if t2 == t3 {
                return Some(u32::from(t2));
            }
            if t2 == 0 {
                return Some(b);
            }
        } else if b == 0 {
            let (t0, t2) = (table & 1, (table >> 2) & 1);
            if t0 == t2 {
                return Some(u32::from(t0));
            }
            if t0 == 0 {
                return Some(a);
            }
        } else if b == 1 {
            let (t1, t3) = ((table >> 1) & 1, (table >> 3) & 1);
            if t1 == t3 {
                return Some(u32::from(t1));
            }
            if t1 == 0 {
                return Some(a);
            }
        } else if a == b {
            let (t0, t3) = (table & 1, (table >> 3) & 1);
            if t0 == t3 {
                return Some(u32::from(t0));
            }
            if t0 == 0 {
                return Some(a);
            }
        }
        if ((table >> 1) & 1) == ((table >> 2) & 1) && a > b {
            std::mem::swap(&mut a, &mut b);
        }
        if depth == 0 || self.memo.len() >= 262_144 {
            return None;
        }
        let key = (table, a, b);
        if let Some(&id) = self.memo.get(&key) {
            return Some(id);
        }
        let (x, al, ah) = self.split(a);
        let (y, bl, bh) = self.split(b);
        let lo = self.apply(table, if x <= y { al } else { a }, if y <= x { bl } else { b }, depth - 1)?;
        let hi = self.apply(table, if x <= y { ah } else { a }, if y <= x { bh } else { b }, depth - 1)?;
        let id = self.node(x.min(y), lo, hi)?;
        self.memo.insert(key, id);
        Some(id)
    }
}

/// Independent atoms overapproximate ballots, phis and guarded definitions, including loop-carried masks.
pub(in crate::v2::opt) fn empty_masks(m: &mut Module, tree: &Tree) -> bool {
    let has_bool_mask = m.values.iter().any(|v| {
        v.ty == Ty::Mask
            && v.guard.is_none()
            && matches!(
                v.op,
                Op::Mask(
                    MaskOp::And
                        | MaskOp::AndN2
                        | MaskOp::Or
                        | MaskOp::OrN2
                        | MaskOp::Xor
                        | MaskOp::Not
                        | MaskOp::Nand
                        | MaskOp::Nor
                        | MaskOp::Xnor,
                    _
                )
            )
    });
    if !has_bool_mask {
        return false;
    }
    let full = guest_full(m);
    let mut logic = MaskLogic::default();
    let mut ids = vec![NO_ID; m.values.len()];
    let mut changed = false;
    for &b in &tree.preorder {
        for &id in &m.blocks[b].instructions {
            let v = &mut m.values[id.index()];
            if v.ty != Ty::Mask {
                continue;
            }
            let proof = match &v.op {
                Op::Bits(0) if v.guard.is_none() => Some(0),
                Op::Bits(k) if *k == full && v.guard.is_none() => Some(1),
                Op::Mask(op, args) if v.guard.is_none() => {
                    let table = match op {
                        MaskOp::And => 0b1000,
                        MaskOp::AndN2 => 0b0100,
                        MaskOp::Or => 0b1110,
                        MaskOp::OrN2 => 0b1101,
                        MaskOp::Xor => 0b0110,
                        MaskOp::Not => 0b0011,
                        MaskOp::Nand => 0b0111,
                        MaskOp::Nor => 0b0001,
                        MaskOp::Xnor => 0b1001,
                        _ => 0,
                    };
                    match args.as_slice() {
                        &[a, b] if table != 0 => {
                            let (ia, ib) = (ids[a.index()], ids[b.index()]);
                            if ia != NO_ID && ib != NO_ID {
                                logic.apply(table, ia, ib, 64)
                            } else {
                                None
                            }
                        }
                        &[a] if *op == MaskOp::Not => {
                            let ia = ids[a.index()];
                            if ia != NO_ID {
                                logic.apply(table, ia, 0, 64)
                            } else {
                                None
                            }
                        }
                        _ => None,
                    }
                }
                _ => None,
            };
            if proof == Some(0) && matches!(v.op, Op::Mask(..)) {
                v.op = Op::Bits(0);
                changed = true;
            }
            ids[id.index()] = proof.or_else(|| logic.node(id.0, 0, 1)).unwrap_or(NO_ID);
        }
    }
    changed
}

pub(super) enum MaskFold {
    Value(ValueId),
    Bits(u64),
    /// A zero mask that needs an interned constant.
    Zero,
}

pub(super) fn fold_mask<'a>(
    op: MaskOp,
    a: &[ValueId],
    k: &[Option<u64>],
    full: u64,
    op_of: impl Fn(ValueId) -> &'a Op,
    r: impl Fn(ValueId) -> ValueId,
) -> Option<MaskFold> {
    use MaskFold::*;
    let first = *a.first()?;
    let k0 = k.first().copied().flatten();
    let two = a.get(1).copied();
    let k1 = k.get(1).copied().flatten();
    match op {
        MaskOp::LaneBit => match k0? {
            0 => Some(Bits(0)),
            x if x == full => Some(Bits(1)),
            _ => None,
        },
        MaskOp::Any => k0.map(|x| Bits(u64::from(x != 0))),
        MaskOp::Count => k0.map(|x| Bits(u64::from(x.count_ones()))),
        MaskOp::Not => match op_of(first) {
            Op::Mask(MaskOp::Not, inner) => Some(Value(r(*inner.as_slice().first()?))),
            _ => k0.map(|x| Bits(!x & full)),
        },
        MaskOp::Wqm => match (op_of(first), k0) {
            (_, Some(x)) => Some(Bits(wqm(x) & full)),
            (Op::Mask(MaskOp::Wqm, _), _) => Some(Value(first)),
            _ => None,
        },
        MaskOp::ToBits => match op_of(first) {
            Op::Mask(MaskOp::FromBits, inner) => Some(Value(r(*inner.as_slice().first()?))),
            _ => k0.map(Bits),
        },
        MaskOp::FromBits => match op_of(first) {
            Op::Mask(MaskOp::ToBits, inner) => Some(Value(r(*inner.as_slice().first()?))),
            _ => k0.map(|x| Bits(x & full)).or_else(|| halves_of(first, full, &op_of, &r).map(Value)),
        },
        MaskOp::And
        | MaskOp::Or
        | MaskOp::Xor
        | MaskOp::AndN2
        | MaskOp::OrN2
        | MaskOp::Nand
        | MaskOp::Nor
        | MaskOp::Xnor => {
            let second = two?;
            if let (Some(x), Some(y)) = (k0, k1) {
                let out = match op {
                    MaskOp::And => x & y,
                    MaskOp::Or => x | y,
                    MaskOp::Xor => x ^ y,
                    MaskOp::AndN2 => x & !y,
                    MaskOp::OrN2 => x | !y,
                    MaskOp::Nand => !(x & y),
                    MaskOp::Nor => !(x | y),
                    _ => !(x ^ y),
                };
                return Some(Bits(out & full));
            }
            let same = first == second;
            if !same && k0.is_none() && k1.is_none() {
                return None;
            }
            match op {
                MaskOp::And if same => Some(Value(first)),
                MaskOp::And if k0 == Some(0) || k1 == Some(0) => Some(Zero),
                MaskOp::And if k0 == Some(full) => Some(Value(second)),
                MaskOp::And if k1 == Some(full) => Some(Value(first)),
                MaskOp::Or if same => Some(Value(first)),
                MaskOp::Or if k0 == Some(0) => Some(Value(second)),
                MaskOp::Or if k1 == Some(0) => Some(Value(first)),
                MaskOp::Xor if same => Some(Zero),
                MaskOp::Xor if k0 == Some(0) => Some(Value(second)),
                MaskOp::Xor if k1 == Some(0) => Some(Value(first)),
                MaskOp::AndN2 if same || k0 == Some(0) || k1 == Some(full) => Some(Zero),
                MaskOp::AndN2 if k1 == Some(0) => Some(Value(first)),
                MaskOp::OrN2 if k1 == Some(full) => Some(Value(first)),
                _ => None,
            }
        }
        _ => None,
    }
}

/// The mask `m` whose guest-width bits `x` spells: `Half{low}(m)` at Wave32, `Bitcast(Compose[Half{low}(m), Half{high}(m)])` at Wave64,
/// each half possibly a phi tree whose every leaf is that half of `m`.
pub(super) fn halves_of<'a>(x: ValueId, full: u64, op_of: &impl Fn(ValueId) -> &'a Op, r: &impl Fn(ValueId) -> ValueId) -> Option<ValueId> {
    let half = |v: ValueId, high: bool| half_of(v, high, op_of, r, &mut Vec::new());
    match guest_words(x, full, op_of)? {
        (lo, None) => half(lo, false),
        (lo, Some(hi)) => half(lo, false).filter(|&m| half(hi, true) == Some(m)),
    }
}

/// Phis one `half_of` walk visits before it gives up.
pub(super) const HALF_PHIS: usize = 8;

/// The `m` whose `high` (or low) half word `w` is: `Half{high}(m)`, or a phi whose every arm is, a phi already on the
/// walk standing for the value its other arms bring in. That `m` reaches every arm's predecessor, so it dominates `w`.
pub(super) fn half_of<'a>(w: ValueId, high: bool, op_of: &impl Fn(ValueId) -> &'a Op, r: &impl Fn(ValueId) -> ValueId, seen: &mut Vec<ValueId>) -> Option<ValueId> {
    match op_of(w) {
        Op::Mask(MaskOp::Half { high: h }, a) if *h == high => a.as_slice().first().map(|&m| r(m)),
        Op::Phi(arms) if seen.len() < HALF_PHIS => {
            seen.push(w);
            let mut found = None;
            for &(_, x) in arms {
                let x = r(x);
                if seen.contains(&x) {
                    continue;
                }
                let m = half_of(x, high, op_of, r, seen)?;
                if *found.get_or_insert(m) != m {
                    return None;
                }
            }
            found
        }
        _ => None,
    }
}

/// The 32-bit words of guest-width bits `x`: `x` itself at Wave32, `lo` and `hi` of `Bitcast(Compose[lo, hi])` at Wave64.
pub(super) fn guest_words<'a>(x: ValueId, full: u64, op_of: &impl Fn(ValueId) -> &'a Op) -> Option<(ValueId, Option<ValueId>)> {
    if full == u64::from(u32::MAX) {
        return Some((x, None));
    }
    let Op::Bitcast(c) = op_of(x) else {
        return None;
    };
    let Op::Compose(parts) = op_of(*c) else {
        return None;
    };
    let &[lo, hi] = parts.as_slice() else {
        return None;
    };
    Some((lo, Some(hi)))
}

/// Folds that need the stage or the mask algebra: own-lane bits and `p ⊆ q` absorption.
pub(super) fn fold_mask_lanes(m: &Module, loops: &mut LazyLoops<'_>, op: MaskOp, a: &[ValueId]) -> Option<MaskFold> {
    let first = *a.first()?;
    match op {
        MaskOp::LaneBit => own_lane_set(m, first).then_some(MaskFold::Bits(1)),
        MaskOp::Ballot => match m.values[first.index()].op {
            Op::Bits(0) => Some(MaskFold::Zero),
            Op::Bits(1) if m.stage != HwStage::Ps && compute(m.stage) && whole_waves(m) => Some(MaskFold::Bits(ones(m.guest))),
            _ => None,
        },
        MaskOp::And | MaskOp::Or | MaskOp::AndN2 => {
            let second = *a.get(1)?;
            let l = loops.get(m)?;
            if implies_in(m, l, first, second, ABSORB_DEPTH) {
                return Some(match op {
                    MaskOp::And => MaskFold::Value(first),
                    MaskOp::Or => MaskFold::Value(second),
                    MaskOp::AndN2 => MaskFold::Zero,
                    _ => unreachable!(),
                });
            }
            if op != MaskOp::AndN2 && implies_in(m, l, second, first, ABSORB_DEPTH) {
                return Some(match op {
                    MaskOp::And => MaskFold::Value(second),
                    MaskOp::Or => MaskFold::Value(first),
                    _ => unreachable!(),
                });
            }
            None
        }
        _ => None,
    }
}

pub(super) fn wqm(x: u64) -> u64 {
    let mut out = 0;
    for quad in 0..16 {
        if (x >> (quad * 4)) & 0xF != 0 {
            out |= 0xF << (quad * 4);
        }
    }
    out
}

pub(super) fn sext(x: u64, width: u32) -> i64 {
    let shift = 64 - width;
    ((x << shift) as i64) >> shift
}
