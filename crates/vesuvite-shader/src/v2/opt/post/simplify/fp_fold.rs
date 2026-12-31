use super::{AlgFold, bits_of, unwrap_not};
use crate::v2::host::HostModule;
use crate::v2::ir::{BoolOp, CmpOp, FpMode, FpOp, HostOp, Op, Precision, Ty, ValueId};

pub(super) fn eval_fp_cmp_f32(cmp: CmpOp, a: f32, b: f32) -> Option<bool> {
    let unord = a.is_nan() || b.is_nan();
    Some(match cmp {
        CmpOp::False => false,
        CmpOp::True => true,
        CmpOp::Eq => !unord && a == b,
        CmpOp::Neq => unord || a != b,
        CmpOp::Lt => !unord && a < b,
        CmpOp::Le => !unord && a <= b,
        CmpOp::Gt => !unord && a > b,
        CmpOp::Ge => !unord && a >= b,
        CmpOp::Lg => !unord && a != b,
        CmpOp::Nlt => unord || a >= b,
        CmpOp::Nle => unord || a > b,
        CmpOp::Ngt => unord || a <= b,
        CmpOp::Nge => unord || a < b,
        CmpOp::Nlg => unord || a == b,
        CmpOp::Ordered => !unord,
        CmpOp::Unordered => unord,
    })
}

pub(super) fn flip_fp_cmp(cmp: CmpOp) -> CmpOp {
    match cmp {
        CmpOp::Lt => CmpOp::Gt,
        CmpOp::Gt => CmpOp::Lt,
        CmpOp::Le => CmpOp::Ge,
        CmpOp::Ge => CmpOp::Le,
        CmpOp::Nlt => CmpOp::Ngt,
        CmpOp::Ngt => CmpOp::Nlt,
        CmpOp::Nle => CmpOp::Nge,
        CmpOp::Nge => CmpOp::Nle,
        other => other,
    }
}

pub(super) fn invert_fp_cmp(cmp: CmpOp) -> CmpOp {
    match cmp {
        CmpOp::False => CmpOp::True,
        CmpOp::True => CmpOp::False,
        CmpOp::Eq => CmpOp::Neq,
        CmpOp::Neq => CmpOp::Eq,
        CmpOp::Lt => CmpOp::Nlt,
        CmpOp::Nlt => CmpOp::Lt,
        CmpOp::Le => CmpOp::Nle,
        CmpOp::Nle => CmpOp::Le,
        CmpOp::Gt => CmpOp::Ngt,
        CmpOp::Ngt => CmpOp::Gt,
        CmpOp::Ge => CmpOp::Nge,
        CmpOp::Nge => CmpOp::Ge,
        CmpOp::Lg => CmpOp::Nlg,
        CmpOp::Nlg => CmpOp::Lg,
        CmpOp::Ordered => CmpOp::Unordered,
        CmpOp::Unordered => CmpOp::Ordered,
    }
}

pub(super) fn fold_fp(
    host: &HostModule,
    ty: Ty,
    fop: FpOp,
    args: &[ValueId],
    mode: FpMode,
    resolve: &mut impl FnMut(ValueId) -> ValueId,
    can_forward: &mut impl FnMut(ValueId) -> bool,
    can_use: &impl Fn(ValueId) -> bool,
) -> Option<AlgFold> {
    let FpOp::Cmp(cmp) = fop else {
        return None;
    };
    if ty != Ty::BOOL
        || mode.precision != Precision::Single
        || mode.flush_input
        || mode.absolute != [false; 3]
        || mode.negate != [false; 3]
        || mode.negate_hi != [false; 3]
    {
        return None;
    }
    if matches!(cmp, CmpOp::True | CmpOp::False) {
        return Some(AlgFold::Rewrite(Op::Bits(u64::from(cmp == CmpOp::True))));
    }
    let &[a0, b0] = args else {
        return None;
    };
    let (a, b) = (resolve(a0), resolve(b0));
    if host.module.values[a.index()].ty != Ty::F32 || host.module.values[b.index()].ty != Ty::F32 {
        return None;
    }
    let (ka, kb) = (bits_of(host, resolve, a), bits_of(host, resolve, b));
    if let (Some(ka), Some(kb)) = (ka, kb) {
        let r = eval_fp_cmp_f32(cmp, f32::from_bits(ka as u32), f32::from_bits(kb as u32))?;
        return Some(AlgFold::Rewrite(Op::Bits(u64::from(r))));
    }
    let (sel_id, kc, eff_cmp) = match (ka, kb) {
        (None, Some(kc)) => (a, kc, cmp),
        (Some(kc), None) => (b, kc, flip_fp_cmp(cmp)),
        _ => return None,
    };
    let sv = &host.module.values[sel_id.index()];
    if sv.guard.is_some() {
        return None;
    }
    let Op::Select { condition: c0, yes: y0, no: n0 } = sv.op else {
        return None;
    };
    let c = resolve(c0);
    if host.module.values[c.index()].ty != Ty::BOOL {
        return None;
    }
    let (ky, kn) = (bits_of(host, resolve, y0)?, bits_of(host, resolve, n0)?);
    let rhs_f = f32::from_bits(kc as u32);
    let ry = eval_fp_cmp_f32(eff_cmp, f32::from_bits(ky as u32), rhs_f)?;
    let rn = eval_fp_cmp_f32(eff_cmp, f32::from_bits(kn as u32), rhs_f)?;
    if ry == rn {
        return Some(AlgFold::Rewrite(Op::Bits(u64::from(ry))));
    }
    if ry && !rn && can_forward(c) {
        return Some(AlgFold::Forward(c));
    }
    if !ry && rn {
        if let Some(inner) = unwrap_not(host, resolve, c) && can_forward(inner) {
            return Some(AlgFold::Forward(inner));
        }
        if can_use(c) {
            return Some(AlgFold::Rewrite(Op::Host(HostOp::BoolLogic {
                op: BoolOp::Not,
                lhs: c,
                rhs: None,
            })));
        }
    }
    None
}
