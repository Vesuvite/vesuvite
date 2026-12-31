use super::hazards::VisitFacts;
use super::lane_keys::access_bytes;
use super::*;

const ADDRESS_SPACE: u64 = 1 << 32;
const GUARD_DEPTH: u8 = 8;

/// The dwords `[start, end)` one plain raw-buffer access touches inside record `x` of an array of `stride`-byte records, for any `x`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct RecordField {
    descriptor: ValueId,
    stride: u64,
    start: u64,
    end: u64,
}

impl RecordField {
    /// `None` unless the address is `x * stride + constant` without wrapping, inside one record of one agreed descriptor.
    pub(super) fn of(facts: &VisitFacts, id: ValueId, a: &MemAccess, varying: Option<&[bool]>) -> Option<Self> {
        let m = facts.module();
        let plain = matches!(a.op, MemOp::Load | MemOp::Store)
            && matches!(a.space, MemSpace::Buffer | MemSpace::Scalar)
            && a.format.is_none()
            && !(a.flags.swizzled || a.flags.tfe || a.flags.lwe);
        if !plain {
            return None;
        }
        let descriptor = a.descriptor?;
        let agreed = m.values.get(descriptor.index())?.ty == Ty::Desc(DescKind::Buffer)
            && one_descriptor(m, a, varying)
            && facts.stable(id, [descriptor]);
        if !agreed {
            return None;
        }
        let Address::Offset { index: None, offset: Some(offset), soffset: None, constant } = a.address else {
            return None;
        };
        let constant = u64::try_from(constant).ok()?;
        let (record, stride) = scaled(m, offset)?;
        // A host view addresses dwords, so fields are compared as whole dwords.
        let start = constant & !3;
        let end = constant.checked_add(access_bytes(m, a)?)?.checked_next_multiple_of(4)?;
        if stride % 4 != 0 || end > stride {
            return None;
        }
        let last = record_bound(m, record, a.guard)?;
        let fits = last.checked_mul(stride)?.checked_add(end)? <= ADDRESS_SPACE;
        fits.then_some(Self { descriptor, stride, start, end })
    }

    /// Whatever records the two accesses pick, they share no dword: equal records keep their fields apart, different records never meet.
    pub(super) fn disjoint(&self, other: &Self) -> bool {
        self.descriptor == other.descriptor
            && self.stride == other.stride
            && (self.end <= other.start || other.end <= self.start)
    }
}

/// `x * k` or `x << k` as `(x, bytes per step)`; the 32-bit product may still wrap.
fn scaled(m: &Module, offset: ValueId) -> Option<(ValueId, u64)> {
    let v = m.values.get(offset.index())?;
    if v.ty != Ty::U32 || v.guard.is_some() {
        return None;
    }
    let Op::Int(op, args) = &v.op else { return None };
    let &[x, y] = args.as_slice() else { return None };
    let (record, stride) = match op {
        IntOp::Mul => match (constant_u32(m, x), constant_u32(m, y)) {
            (None, Some(k)) => (x, k),
            (Some(k), None) => (y, k),
            _ => return None,
        },
        IntOp::Shl => (x, 1u64.checked_shl(u32::try_from(constant_u32(m, y)?).ok()?).filter(|&s| s < ADDRESS_SPACE)?),
        _ => return None,
    };
    (stride > 0 && m.values.get(record.index())?.ty == Ty::U32).then_some((record, stride))
}

fn constant_u32(m: &Module, id: ValueId) -> Option<u64> {
    let v = m.values.get(id.index())?;
    match v.op {
        Op::Bits(k) if v.ty == Ty::U32 && v.guard.is_none() && k < ADDRESS_SPACE => Some(k),
        _ => None,
    }
}

/// The largest `x` any lane performing the access can have, from the access's own guard or from the bits of `x`.
fn record_bound(m: &Module, x: ValueId, guard: Option<ValueId>) -> Option<u64> {
    let guarded = guard.and_then(|g| guard_bound(m, g, x, GUARD_DEPTH));
    let ranged = value_range(m, x, 10).map(|(_, hi)| hi);
    match (guarded, ranged) {
        (Some(a), Some(b)) => Some(a.min(b)),
        (a, b) => a.or(b),
    }
}

/// The unsigned upper bound `cond` puts on exactly `x` whenever it holds, through conjunctions.
fn guard_bound(m: &Module, cond: ValueId, x: ValueId, depth: u8) -> Option<u64> {
    let depth = depth.checked_sub(1)?;
    let v = m.values.get(cond.index())?;
    if v.ty != Ty::BOOL || v.guard.is_some() {
        return None;
    }
    match &v.op {
        Op::Select { condition, yes, no }
            if matches!(m.values.get(no.index()), Some(n) if n.op == Op::Bits(0) && n.guard.is_none()) =>
        {
            match (guard_bound(m, *condition, x, depth), guard_bound(m, *yes, x, depth)) {
                (Some(a), Some(b)) => Some(a.min(b)),
                (a, b) => a.or(b),
            }
        }
        Op::Int(IntOp::Cmp { op, signed: false }, args) => {
            let &[l, r] = args.as_slice() else { return None };
            match op {
                CmpOp::Le if l == x => constant_u32(m, r),
                CmpOp::Lt if l == x => constant_u32(m, r)?.checked_sub(1),
                CmpOp::Ge if r == x => constant_u32(m, l),
                CmpOp::Gt if r == x => constant_u32(m, l)?.checked_sub(1),
                _ => None,
            }
        }
        _ => None,
    }
}
