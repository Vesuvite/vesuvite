//! Leaf names: per mask a bitset holding what some leaf of every `implies` proof must name, to refute it without searching.
use super::super::*;
use std::marker::PhantomData;

const WORDS: usize = 4;
#[derive(Clone, Copy, Default)]
struct Set {
    bits: [u64; WORDS],
    /// At least the names added, to tell which of two sets is the likelier to miss.
    size: u32,
}

/// Meets every set: a zero on the left, all ones on the right, or a mask described only after its reader.
const ANY: Set = Set { bits: [u64::MAX; WORDS], size: 1 << 20 };

struct Sides {
    /// Names on the path a proof of `a ⊆ b` must take down `a`: of operands that all need proving, one stands for all.
    left: Set,
    /// The same down `b`.
    right: Set,
    /// `left` of `a` and of every subterm `covered` splits it into.
    all: Set,
    /// A left subterm reads a word phi in lockstep with a mask phi, on which its proof may close without naming it.
    unnamed: bool,
}

/// Every mask's `Sides` in one module snapshot, which a live `Frozen` borrows; empty outside `describe`..`undescribe`.
#[derive(Default)]
pub(in crate::v2::opt::fold) struct Sigs {
    /// Index into `sides` per value, zero for a value that is no placed mask.
    slot: Vec<u32>,
    sides: Vec<Sides>,
    order: Vec<usize>,
    keys: Vec<u64>,
}

/// Lets `implies_under` refute by `Sigs` while the module it borrows cannot change.
pub(in crate::v2::opt) struct Frozen<'m> {
    loops: &'m Loops,
    module: PhantomData<&'m Module>,
}

impl Drop for Frozen<'_> {
    fn drop(&mut self) {
        self.loops.undescribe();
    }
}

impl Loops {
    pub(in crate::v2::opt) fn freeze<'m>(&'m self, m: &'m Module, dom: &Dominance) -> Frozen<'m> {
        self.describe(m, dom);
        Frozen { loops: self, module: PhantomData }
    }

    /// `freeze` without the borrow: the caller must `undescribe` before `m` changes.
    pub(in crate::v2::opt::fold) fn describe(&self, m: &Module, dom: &Dominance) {
        self.side_scratch.borrow_mut().sigs.describe_all(m, dom, self);
    }

    pub(in crate::v2::opt::fold) fn undescribe(&self) {
        self.side_scratch.borrow_mut().sigs.slot.clear();
    }

    /// `f` with nothing described.
    pub(super) fn undescribed<T>(&self, f: impl FnOnce() -> T) -> T {
        let slot = std::mem::take(&mut self.side_scratch.borrow_mut().sigs.slot);
        let out = f();
        self.side_scratch.borrow_mut().sigs.slot = slot;
        out
    }

    /// Whether peeled `a ⊆ b` is refuted at every depth under `assumed`; `None` when `Sigs` does not describe `a` and `b`.
    #[inline]
    pub(in crate::v2::opt::fold) fn refuted(&self, a: ValueId, b: ValueId, assumed: &[(ValueId, ValueId)]) -> Option<bool> {
        let scratch = self.side_scratch.borrow();
        let (a, b) = scratch.sigs.pair(a, b)?;
        Some(!meets(&a.left, &b.right) && !assumed.iter().any(|&(p, q)| has(&a.left, bit_of(p)) && has(&b.right, bit_of(q))))
    }

    /// Arm `x` of a peeled phi `a` is refuted within peeled `b` even assuming `a ⊆ b`.
    #[inline]
    pub(super) fn arm_refuted(&self, m: &Module, x: ValueId, (a, b): (ValueId, ValueId), assumed: &[(ValueId, ValueId)]) -> bool {
        let x = same_type_source(m, x);
        let scratch = self.side_scratch.borrow();
        scratch.sigs.pair(x, b).is_some_and(|(x, _)| !has(&x.left, bit_of(a))) && self.refuted(x, b, assumed) == Some(true)
    }

    /// Whether `a ⊆ b` is refuted for `a` and every subterm `covered` splits it into; `None` as there.
    #[inline]
    pub(in crate::v2::opt::fold) fn refuted_below(&self, m: &Module, a: ValueId, b: ValueId) -> Option<bool> {
        let scratch = self.side_scratch.borrow();
        let (a, b) = scratch.sigs.pair(same_type_source(m, a), same_type_source(m, b))?;
        Some(!meets(&a.all, &b.right))
    }
}

#[inline(always)]
fn bit_of(v: ValueId) -> usize {
    place(v.0.wrapping_mul(0x9E37_79B9))
}

/// Bit 0 marks constants, which only another constant meets.
#[inline(always)]
fn place(hash: u32) -> usize {
    1 + ((u64::from(hash) * (64 * WORDS as u64 - 1)) >> 32) as usize
}

#[inline(always)]
fn add(set: &mut Set, bit: usize) {
    set.bits[bit / 64] |= 1 << (bit % 64);
    set.size += 1;
}

#[inline(always)]
fn has(set: &Set, bit: usize) -> bool {
    set.bits[bit / 64] >> (bit % 64) & 1 != 0
}

#[inline(always)]
fn meets(a: &Set, b: &Set) -> bool {
    a.bits.iter().zip(&b.bits).any(|(a, b)| a & b != 0)
}

#[inline(always)]
fn join(mut a: Set, b: &Set) -> Set {
    a.bits.iter_mut().zip(&b.bits).for_each(|(a, b)| *a |= b);
    a.size = (a.size + b.size).min(ANY.size);
    a
}

/// The set least likely to meet another, of sets that all must.
#[inline(always)]
fn least(sets: impl IntoIterator<Item = Set>) -> Set {
    sets.into_iter().min_by_key(|s| s.size).unwrap_or(ANY)
}

impl Sigs {
    fn pair(&self, a: ValueId, b: ValueId) -> Option<(&Sides, &Sides)> {
        let side = |v: ValueId| self.slot.get(v.index()).filter(|&&s| s != 0).map(|&s| &self.sides[s as usize]);
        side(a).filter(|a| !a.unnamed).zip(side(b))
    }

    /// Describes each mask from those before it, a later one being `ANY`, so a described path never returns to an assumed phi.
    fn describe_all(&mut self, m: &Module, dom: &Dominance, loops: &Loops) {
        self.slot.clear();
        self.slot.resize(m.values.len(), 0);
        self.sides.clear();
        self.sides.push(Sides { left: ANY, right: ANY, all: ANY, unnamed: false });
        self.order.clear();
        self.order.resize(m.blocks.len(), usize::MAX);
        let mut reachable = 0;
        for b in (0..m.blocks.len()).filter(|&b| dom.reachable(b)) {
            self.order[dom.rpo(b)] = b;
            reachable += 1;
        }
        for i in 0..reachable {
            for &id in &m.blocks[self.order[i]].instructions {
                if m.values[id.index()].ty == Ty::Mask {
                    let sides = self.describe(m, loops, id);
                    self.slot[id.index()] = self.sides.len() as u32;
                    self.sides.push(sides);
                }
            }
        }
    }

    fn of(&self, m: &Module, x: ValueId) -> &Sides {
        &self.sides[self.slot.get(same_type_source(m, x).index()).copied().unwrap_or(0) as usize]
    }

    /// `left` of the mask whose `high` (or low) half word `w` is.
    fn word_left(&self, m: &Module, loops: &Loops, w: ValueId, high: bool, seen: &mut Vec<ValueId>, unnamed: &mut bool) -> Set {
        match word(m, w, high) {
            (_, Word::Half(x)) => {
                let x = self.of(m, x);
                *unnamed |= x.unnamed;
                x.left
            }
            (w, Word::Phi(arms)) if !seen.contains(&w) => {
                if seen.len() == HALF_PHIS || loops.lockstep_mask(m, w, arms, high).is_some() {
                    *unnamed = true;
                    return ANY;
                }
                seen.push(w);
                least(arms.iter().map(|&(_, x)| self.word_left(m, loops, x, high, seen, unnamed)))
            }
            _ => ANY,
        }
    }

    fn describe(&mut self, m: &Module, loops: &Loops, v: ValueId) -> Sides {
        let value = &m.values[v.index()];
        let mut own = Set::default();
        add(&mut own, bit_of(v));
        let mut out = Sides { left: own, right: own, all: own, unnamed: false };
        let args = |a: &Args| match *a.as_slice() {
            [p, q] => Some((self.of(m, p), self.of(m, q))),
            _ => None,
        };
        // Left operands: `every` when each needs proving, else any one of them does.
        let mut splits = own;
        let mut left = |parts: &mut dyn Iterator<Item = &Sides>, every: bool| {
            let mut one: Option<Set> = None;
            for p in parts {
                splits = join(splits, &p.all);
                out.unnamed |= p.unnamed;
                one = Some(match one {
                    Some(o) if every => least([o, p.left]),
                    Some(o) => join(o, &p.left),
                    None => p.left,
                });
            }
            out.left = join(own, &one.unwrap_or(ANY));
        };
        match &value.op {
            Op::Mask(MaskOp::And, a) if let Some((p, q)) = args(a) => {
                left(&mut [p, q].into_iter(), false);
                out.right = join(own, &least([p.right, q.right]));
            }
            Op::Mask(MaskOp::Or, a) if let Some((p, q)) = args(a) => {
                left(&mut [p, q].into_iter(), true);
                out.right = join(join(own, &p.right), &q.right);
            }
            Op::Mask(MaskOp::Xor, a) if let Some((p, q)) = args(a) => left(&mut [p, q].into_iter(), true),
            Op::Mask(MaskOp::AndN2, a) if let Some((p, _)) = args(a) => left(&mut std::iter::once(p), true),
            Op::Mask(MaskOp::OrN2, a) if let Some((p, _)) = args(a) => out.right = join(own, &p.right),
            Op::Mask(MaskOp::Wqm, a) if let Some(&p) = a.as_slice().first() => out.right = join(own, &self.of(m, p).right),
            Op::Select { yes, no, .. } => left(&mut [*yes, *no].into_iter().map(|x| self.of(m, x)), true),
            Op::Phi(arms) => left(&mut arms.iter().map(|&(_, x)| self.of(m, x)), true),
            Op::Mask(MaskOp::FromBits, a) => {
                let op = |x: ValueId| &m.values[x.index()].op;
                let words = a.as_slice().first().and_then(|&w| guest_words(w, ones(m.guest), &op));
                let words = words.into_iter().flat_map(|(lo, hi)| std::iter::once((lo, false)).chain(hi.map(|h| (h, true))));
                out.left = join(own, &least(words.map(|(w, high)| self.word_left(m, loops, w, high, &mut Vec::new(), &mut out.unnamed))));
            }
            Op::Bits(k) => {
                let konst = |any: bool| if any { ANY } else { let mut s = own; add(&mut s, 0); s };
                (out.left, out.right) = (konst(*k == 0), konst(*k == ones(m.guest)));
            }
            Op::EntryExec if entry_all(m, v) => out.right = ANY,
            Op::Mask(MaskOp::Ballot, a) if let &[c] = a.as_slice() => {
                for (set, right) in [(&mut out.left, false), (&mut out.right, true)] {
                    self.keys.clear();
                    push_lane_keys(m, c, right, &mut self.keys);
                    self.keys.iter().for_each(|&k| add(set, place((k >> 32) as u32)));
                }
            }
            _ => {}
        }
        out.all = if can_split_cover(m, v) { splits } else { out.left };
        out
    }
}
