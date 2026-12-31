//! `post::saturate`: NVIDIA's compiler merges the two steps of a clamp to `0..=1` into its saturate, and drops the flush of the product before it.
//! `min(max(x, 0), 1)` becomes the one clamp that flushes. `max(min(x, 1), 0)` makes 1 of a NaN and the saturate 0; no known program holds one
//! that a NaN can reach, so it is reported, not repaired.
#[cfg(test)]
mod corpus;
#[cfg(test)]
mod tests;

use super::fp_facts::never_nan;
use crate::v2::contracts::{FloatContract, Phase, RELEASED, V2Error, refuse_in_pass};
use crate::v2::host::HostModule;
use crate::v2::ir::{CmpOp, FpOp, HostOp, Module, Op, Ty, Value, ValueId};
use crate::v2::pass::PassSpec;

pub(in crate::v2) const SPEC: PassSpec = PassSpec::required("post::saturate", Phase::Wave);

const ONE: u32 = 0x3f80_0000;
const NEGATIVE_ZERO: u32 = 0x8000_0000;

/// A clamp of `source`, nothing but casts between its two steps.
#[derive(Clone, Copy, Debug)]
struct Clamp {
    last: ValueId,
    source: ValueId,
    /// The last step bounds by 0, the first by 1.
    zero_last: bool,
}

/// A minimum or maximum, as one operation or as a compare that picks one of its own operands.
struct Bound {
    max: bool,
    args: [ValueId; 2],
    /// The operand a compare picks when either is a NaN; an operation picks the one that is a number.
    unordered: Option<ValueId>,
}

/// Whether any value changed.
pub(in crate::v2) fn run(host: &mut HostModule) -> Result<bool, V2Error> {
    if !host.lowering_meta.fp.canonicalized {
        return Err(refuse_in_pass(Phase::Wave, SPEC.name, "clamps are read from lowered floats"));
    }
    if host.lowering_meta.fp.contract == FloatContract::Exact || !RELEASED.exact_minmax {
        return Ok(false);
    }
    let found: Vec<Clamp> = clamps(&host.module).filter(|c| !c.zero_last).collect();
    for c in &found {
        let value = &mut host.module.values[c.last.index()];
        value.op = Op::Host(HostOp::Clamp01 { value: c.source, dx10: true, flush_subnorm: value.ty == Ty::F32 });
    }
    Ok(!found.is_empty())
}

/// Warns of every clamp whose NaN the driver turns into 0 where the console makes 1.
pub(super) fn report_open(host: &HostModule) {
    if host.lowering_meta.fp.contract == FloatContract::Exact || !RELEASED.exact_minmax {
        return;
    }
    for c in open_clamps(&host.module) {
        let offset = host.module.values[c.last.index()].offset;
        tracing::warn!(stage = ?host.module.stage, offset, "a NaN in max(min(x, 1), 0) gives 0 on this host, 1 on the console");
    }
}

fn clamps(m: &Module) -> impl Iterator<Item = Clamp> + '_ {
    (0..m.values.len()).filter_map(|i| clamp(m, ValueId(i as u32)))
}

/// The clamps that bound by 1 first and may be given a NaN.
fn open_clamps(m: &Module) -> Vec<Clamp> {
    let mut found: Vec<Clamp> = clamps(m).filter(|c| c.zero_last).collect();
    if !found.is_empty() {
        let numbers = never_nan(m);
        found.retain(|c| !numbers(c.source));
    }
    found
}

fn clamp(m: &Module, last: ValueId) -> Option<Clamp> {
    if !matches!(m.values[last.index()].ty, Ty::F32 | Ty::F16 | Ty::F16X2) {
        return None;
    }
    let outer = bound(m, last)?;
    let zero_last = outer.max;
    let (_, first) = outer.split(m, zero_last)?;
    let inner = bound(m, root(m, first)).filter(|b| b.max != zero_last)?;
    let (inner_k, source) = inner.split(m, !zero_last)?;
    // A compare that hands the NaN on: the driver keeps the steps apart, or the zero step makes the saturate's 0 of it.
    let takes_the_bound = inner.unordered.is_none_or(|x| x == root(m, inner_k));
    let same = m.values[source.index()].ty == m.values[last.index()].ty;
    (takes_the_bound && same).then_some(Clamp { last, source, zero_last })
}

impl Bound {
    /// The operand that is 0, or 1, and the other one.
    fn split(&self, m: &Module, zero: bool) -> Option<(ValueId, ValueId)> {
        let is = |x| if zero { literal(m, x, 0) || literal(m, x, NEGATIVE_ZERO) } else { literal(m, x, ONE) };
        let at = self.args.iter().position(|&x| is(x))?;
        Some((self.args[at], self.args[1 - at]))
    }
}

fn bound(m: &Module, v: ValueId) -> Option<Bound> {
    match &m.values[v.index()].op {
        Op::Fp(op @ (FpOp::Min | FpOp::Max), args, _) => {
            let &[a, b] = args.as_slice() else { return None };
            Some(Bound { max: *op == FpOp::Max, args: [a, b], unordered: None })
        }
        Op::Select { condition, yes, no } => {
            let Op::Fp(FpOp::Cmp(cmp), args, _) = &m.values[condition.index()].op else { return None };
            let &[a, b] = args.as_slice() else { return None };
            let (less, holds_for_nan) = match cmp {
                CmpOp::Lt | CmpOp::Le => (true, false),
                CmpOp::Gt | CmpOp::Ge => (false, false),
                CmpOp::Nge | CmpOp::Ngt => (true, true),
                CmpOp::Nle | CmpOp::Nlt => (false, true),
                _ => return None,
            };
            let [ra, rb, ry, rn] = [a, b, *yes, *no].map(|x| root(m, x));
            let picks_first = match (ry, rn) {
                picked if picked == (ra, rb) => true,
                picked if picked == (rb, ra) => false,
                _ => return None,
            };
            Some(Bound { max: less != picks_first, args: [a, b], unordered: Some(if holds_for_nan { ry } else { rn }) })
        }
        _ => None,
    }
}

/// `v` behind casts that keep its bits.
fn root(m: &Module, mut v: ValueId) -> ValueId {
    while let Value { op: Op::Bitcast(x), guard: None, .. } = &m.values[v.index()] {
        v = *x;
    }
    v
}

/// Whether `v` is the float `bits`, one of 1 and the two zeros, in each of its lanes.
fn literal(m: &Module, v: ValueId, bits: u32) -> bool {
    let half = if bits == ONE { 0x3c00 } else { u64::from(bits >> 16) };
    let want = match m.values[v.index()].ty {
        Ty::F32 => u64::from(bits),
        Ty::F16 => half,
        Ty::F16X2 => half << 16 | half,
        _ => return false,
    };
    matches!(m.values[root(m, v).index()].op, Op::Bits(b) if b == want)
}
