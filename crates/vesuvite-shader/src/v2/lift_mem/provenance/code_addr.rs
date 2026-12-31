use super::super::super::cfg::{BlockId, EdgeId};
use super::super::super::ir::{FxSet, Input, IntOp, LaneOp, MaskOp, Module, Op, SysValue, ValueId};
use super::address::{const_src, register_source};
use super::waterfall::first_lane_mask;

/// A `U64` address rooted at one `SysValue::Pc`: `pc + constant + dynamic`, read modulo 2^32 relative to the code image.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct CodeAddress {
    pub pc: u32,
    pub constant: i64,
    pub dynamic: Option<CodeTerm>,
}

/// The dynamic part of a PC-relative address.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum CodeTerm {
    /// The low dword of the one dynamic `U64` term, as a dword source.
    Dword((ValueId, u8)),
    /// `term` as the first-lane `v_readfirstlane` `read` takes it, at its `lane` operand.
    FirstLane { term: Box<CodeTerm>, read: ValueId, lane: ValueId },
    /// A same-block phi pair of `(lo, hi)`: each edge's term, as a phi at `block`'s head.
    Phi { block: BlockId, arms: Vec<(EdgeId, CodeArm)> },
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum CodeArm {
    /// The arm adds the shared PC and constant, `delta` past them, and this dynamic term if any.
    Pc { delta: u32, term: Option<CodeTerm> },
    /// The arm holds no PC (a dispatch or other path's register): the load must never read it.
    Data,
}

/// Why a non-PC arm of a PC-relative phi address stays unread: guards discharge it where no reader takes that edge.
pub(crate) const PC_ARM_AS_DATA: &str = "program counter read as data";

/// Phi pairs `code_address` looks through in a row.
const CODE_PHI_DEPTH: u8 = 8;

/// A `v_readfirstlane` dword: the per-lane source it reads, its lane operand and the mask whose first lane that is.
fn first_lane_read_of(m: &Module, (s, d): (ValueId, u8)) -> Option<((ValueId, u8), ValueId, ValueId)> {
    let Op::Lane(LaneOp::Read, a) = &m.values[s.index()].op else {
        return None;
    };
    let &[src, lane] = a.as_slice() else {
        return None;
    };
    (d == 0).then_some(())?;
    Some((register_source(m, src, 0), lane, first_lane_mask(m, lane)?))
}

/// Recognize `pc + k + x` through 64-bit add pairs (`Add` + `AddCarry` of its `CarryOut`); `None` without a PC.
/// A per-lane address read by an access under EXEC `lanes` is the new value of every `Select(LaneBit(lanes), new, old)`.
/// An address both of whose dwords are first-lane reads of one mask `p` is the sum in that lane: `p`'s selects resolve
/// to their new value there, and the dynamic term stays per-lane under `CodeTerm::FirstLane`.
pub(crate) fn code_address(
    m: &Module,
    base: ValueId,
    lanes: Option<ValueId>,
) -> Result<Option<CodeAddress>, &'static str> {
    let pair = (register_source(m, base, 0), register_source(m, base, 1));
    let Some(sum) = pc_sum(m, lanes, pair, &mut FxSet::default(), CODE_PHI_DEPTH)? else {
        return Ok(None);
    };
    Ok(Some(CodeAddress {
        pc: sum.pc,
        constant: sum.constant,
        dynamic: sum.dynamic,
    }))
}

/// A pair of first-lane reads of one mask: the per-lane pair they read, the low read and its lane, and that mask.
fn first_lane_pair(m: &Module, (lo, hi): Pair) -> Option<(Pair, ValueId, ValueId, ValueId)> {
    let (lo_src, lane, p) = first_lane_read_of(m, lo)?;
    let (hi_src, _, q) = first_lane_read_of(m, hi)?;
    (p == q).then_some(((lo_src, hi_src), lo.0, lane, p))
}

/// One PC-relative sum: `pc + constant + dynamic`.
struct CodeSum {
    pc: u32,
    constant: i64,
    dynamic: Option<CodeTerm>,
}

/// `pair` as a PC-relative sum, `None` without a PC. A same-block phi pair is summed per edge over the lowest
/// `pc + constant` of its PC arms, each adding its distance past it; the arms without a PC stay `CodeArm::Data`.
fn pc_sum(
    m: &Module,
    lanes: Option<ValueId>,
    pair: Pair,
    open: &mut FxSet<Pair>,
    depth: u8,
) -> Result<Option<CodeSum>, &'static str> {
    if let Some((inner, read, lane, p)) = first_lane_pair(m, pair) {
        let Some(s) = pc_sum(m, Some(p), inner, open, depth)? else {
            return Ok(None);
        };
        let dynamic = s.dynamic.map(|term| CodeTerm::FirstLane { term: Box::new(term), read, lane });
        return Ok(Some(CodeSum { dynamic, ..s }));
    }
    let mut sum = PcSum {
        m,
        lanes,
        pcs: Vec::new(),
        dynamic: Vec::new(),
        constant: 0,
    };
    let pair = (sum.active(pair.0), sum.active(pair.1));
    if let Some((block, arms)) = phi_pair(m, pair) {
        // An arm around a cycle or past the depth adds no PC of its own: a PC phi keeps it a `Data` arm.
        if depth == 0 || !open.insert(pair) {
            return Ok(None);
        }
        let sums: Result<Vec<_>, _> = arms
            .into_iter()
            .map(|(edge, arm)| match pc_sum(m, lanes, arm, open, depth - 1) {
                // A first-lane arm that fails to sum stays the data it read before its reads were looked through.
                Err(_) if first_lane_pair(m, arm).is_some() => Ok((edge, None)),
                s => s.map(|s| (edge, s)),
            })
            .collect();
        open.remove(&pair);
        let sums = sums?;
        let at = |s: &CodeSum| i128::from(s.pc) + i128::from(s.constant);
        let Some(base) = sums.iter().filter_map(|(_, s)| s.as_ref()).min_by_key(|s| at(s)) else {
            return Ok(None);
        };
        let (pc, constant, low) = (base.pc, base.constant, at(base));
        let mut out = Vec::with_capacity(sums.len());
        for (edge, s) in sums {
            let arm = match s {
                Some(s) => CodeArm::Pc {
                    delta: u32::try_from(at(&s) - low)
                        .ok()
                        .filter(|&d| d <= i32::MAX as u32)
                        .ok_or("PC-relative phi arms too far apart")?,
                    term: s.dynamic,
                },
                None => CodeArm::Data,
            };
            out.push((edge, arm));
        }
        return Ok(Some(CodeSum {
            pc,
            constant,
            dynamic: Some(CodeTerm::Phi { block, arms: out }),
        }));
    }
    sum.add_pair(pair, 16);
    let PcSum { pcs, mut dynamic, constant, .. } = sum;
    let [pc] = pcs[..] else {
        return if pcs.is_empty() {
            Ok(None)
        } else {
            Err("two program counters added in one address")
        };
    };
    if dynamic.len() > 1 {
        return Err("PC-relative address with several dynamic terms");
    }
    let root = |&(s, _): &(ValueId, u8)| {
        matches!(m.values[s.index()].op, Op::Input(Input::UserSgpr(_)) | Op::Descriptor(_))
    };
    if dynamic.iter().any(root) {
        return Err("PC-relative address mixed with a root");
    }
    Ok(Some(CodeSum {
        pc,
        constant,
        dynamic: dynamic.pop().map(CodeTerm::Dword),
    }))
}

/// `(lo, hi)` as phis of one block over the same edges: that block and each edge's `(lo, hi)` arm pair.
fn phi_pair(m: &Module, (lo, hi): Pair) -> Option<(BlockId, Vec<(EdgeId, Pair)>)> {
    let (Op::Phi(a), Op::Phi(b)) = (&m.values[lo.0.index()].op, &m.values[hi.0.index()].op) else {
        return None;
    };
    if a.len() != b.len() || a.iter().zip(b).any(|(x, y)| x.0 != y.0) {
        return None;
    }
    let block = m.blocks.iter().position(|blk| blk.instructions.contains(&lo.0))?;
    m.blocks[block].instructions.contains(&hi.0).then_some(())?;
    let arms = a
        .iter()
        .zip(b)
        .map(|(&(edge, x), &(_, y))| (edge, (register_source(m, x, lo.1), register_source(m, y, hi.1))))
        .collect();
    Some((BlockId(block), arms))
}

type Pair = ((ValueId, u8), (ValueId, u8));

/// `v` through same-type `Bitcast`s, the retype demands resolved at seal.
pub(super) fn same_type_source(m: &Module, mut v: ValueId) -> ValueId {
    while let Op::Bitcast(x) = m.values[v.index()].op
        && m.values[x.index()].ty == m.values[v.index()].ty
    {
        v = x;
    }
    v
}

/// The mask whose lane bit `v` reads, both through same-type `Bitcast`s.
fn lane_bit_mask(m: &Module, v: ValueId) -> Option<ValueId> {
    match &m.values[same_type_source(m, v).index()].op {
        Op::Mask(MaskOp::LaneBit, a) if a.as_slice().len() == 1 => Some(same_type_source(m, a.as_slice()[0])),
        _ => None,
    }
}

struct PcSum<'a> {
    m: &'a Module,
    /// The EXEC whose lane-masked writes resolve to their new value.
    lanes: Option<ValueId>,
    pcs: Vec<u32>,
    dynamic: Vec<(ValueId, u8)>,
    constant: i64,
}

impl PcSum<'_> {
    /// Dword `src` as the accessing lanes see it: through `Select(LaneBit(lanes), new, _)` to `new`.
    fn active(&self, (mut s, mut d): (ValueId, u8)) -> (ValueId, u8) {
        let m = self.m;
        while let Some(lanes) = self.lanes.map(|l| same_type_source(m, l))
            && let Op::Select { condition, yes, .. } = m.values[s.index()].op
            && lane_bit_mask(m, condition) == Some(lanes)
        {
            (s, d) = register_source(m, yes, d);
        }
        (s, d)
    }

    /// A carry-in as the accessing lanes read it: `v_add_co_ci`'s lane bit of `And(Ballot(carry), lanes)` is `carry`.
    fn carry(&self, carry: ValueId) -> ValueId {
        let m = self.m;
        let carry = same_type_source(m, carry);
        let Some(lanes) = self.lanes.map(|l| same_type_source(m, l)) else {
            return carry;
        };
        let Some(mask) = lane_bit_mask(m, carry) else {
            return carry;
        };
        let Op::Mask(MaskOp::And, ab) = &m.values[mask.index()].op else {
            return carry;
        };
        let [a, b] = ab.as_slice()[..] else {
            return carry;
        };
        let (a, b) = (same_type_source(m, a), same_type_source(m, b));
        let ballot = if b == lanes {
            a
        } else if a == lanes {
            b
        } else {
            return carry;
        };
        match &m.values[ballot.index()].op {
            Op::Mask(MaskOp::Ballot, c) if c.as_slice().len() == 1 => same_type_source(m, c.as_slice()[0]),
            _ => carry,
        }
    }

    /// Whether `lo`/`hi` read as one 64-bit operand: two constants, dwords 0 and 1 of one value, or a nested add pair.
    fn coheres(&self, lo: (ValueId, u8), hi: (ValueId, u8)) -> bool {
        let m = self.m;
        let (lo, hi) = (self.active(lo), self.active(hi));
        let op = |(s, d): (ValueId, u8)| (d == 0).then(|| &m.values[s.index()].op);
        (const_src(m, lo).is_some() && const_src(m, hi).is_some())
            || (lo.0 == hi.0 && lo.1 == 0 && hi.1 == 1)
            || matches!(
                (op(lo), op(hi)),
                (Some(Op::Int(IntOp::Add, _)), Some(Op::Int(IntOp::AddCarry, _)))
            )
    }

    fn add_pair(&mut self, (lo, hi): Pair, depth: u8) {
        let m = self.m;
        let (lo, hi) = (self.active(lo), self.active(hi));
        let op = |(s, d): (ValueId, u8)| (d == 0).then(|| &m.values[s.index()].op);
        if let (Some(k_lo), Some(k_hi)) = (const_src(m, lo), const_src(m, hi)) {
            self.constant = self.constant.wrapping_add((u64::from(k_hi) << 32 | u64::from(k_lo)) as i64);
            return;
        }
        if lo.0 == hi.0 && lo.1 == 0 && hi.1 == 1 {
            match m.values[lo.0.index()].op {
                Op::Sys(SysValue::Pc(pc)) => self.pcs.push(pc),
                _ => self.dynamic.push(lo),
            }
            return;
        }
        if depth > 0
            && let (Some(Op::Int(IntOp::Add, a)), Some(Op::Int(IntOp::AddCarry, c))) = (op(lo), op(hi))
            && let ([x, y], [xh, yh, carry]) = (a.as_slice(), c.as_slice())
            && matches!(&m.values[self.carry(*carry).index()].op, Op::Int(IntOp::CarryOut, k) if k.as_slice() == [*x, *y])
        {
            let src = |v: ValueId| register_source(m, v, 0);
            let (x, y, xh, yh) = (src(*x), src(*y), src(*xh), src(*yh));
            // VOP2 `v_add_co_ci` forces an SGPR high half into src0, swapping the AddCarry operands.
            let swapped = !(self.coheres(x, xh) && self.coheres(y, yh)) && self.coheres(x, yh) && self.coheres(y, xh);
            let (xh, yh) = if swapped { (yh, xh) } else { (xh, yh) };
            self.add_pair((x, xh), depth - 1);
            self.add_pair((y, yh), depth - 1);
            return;
        }
        self.dynamic.push(lo);
    }
}

