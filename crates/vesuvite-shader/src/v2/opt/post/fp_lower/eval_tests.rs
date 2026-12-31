use super::*;
use crate::v2::certify::Execution;
use crate::v2::contracts::{WaveLowering, WaveModel, WavePlan};
use crate::v2::ir::{FpHelperKind, HalfHelperOp, Input, SysValue, Width};
use crate::v2::wave::Wave;
use crate::v2::wave::barriers::Uniformity;
use crate::v2::wave::build::{Build, caps, lds_store, options};

static NO_UNIFORMITY: Uniformity = Uniformity { value: Vec::new(), block: Vec::new() };

pub(super) fn fp_mode(precision: Precision) -> FpMode {
    FpMode {
        precision,
        rounding: Rounding::NearestEven,
        nan: NanPolicy::PreservePayload,
        flush_input: false,
        flush_output: false,
        absolute: [false; 3],
        negate: [false; 3],
        negate_hi: [false; 3],
        scale: Scale::One,
        clamp: false,
        legacy: false,
        ieee: true,
        dx10_clamp: true,
    }
}

fn certified(entry_mode: EntryFp32Mode) -> (Execution, WavePlan) {
    let mut b = Build::cs(Width::W32, [32, 1, 1]);
    let lid = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    b.effect(0, |a| lds_store(a, lid, lid));
    b.m.lds_bytes = 128;
    let plan = WavePlan::seal(Wave.lower(b.m, options(caps(Width::W32, true))).unwrap());
    let mut exec = plan.execution().clone();
    exec.fp32_mode = entry_mode;
    (exec, plan)
}

fn host_of(b: Build) -> HostModule {
    let physical = (b.m.stage != crate::HwStage::Ps).then_some([32, 1, 1]);
    HostModule {
        module: b.m,
        width: Width::W32,
        model: WaveModel::Native(Width::W32),
        physical,
        chunks: 1,
        converges: true,
        scratch: None,
        lowered_rendezvous: Vec::new(),
        lowered_rendezvous_loops: Vec::new(),
        half_origin: Vec::new(),
        high_twin: FxMap::default(),
        lowered_serial_stores: Vec::new(),
        lowered_serial_atomics: Vec::new(),
        mem_meta: Default::default(),
        lowering_meta: Default::default(),
    }
}

pub(super) fn base_build() -> Build {
    let mut b = Build::cs(Width::W32, [32, 1, 1]);
    b.m.lds_bytes = 128;
    b
}

pub(super) fn sink_f32(b: &mut Build, v: ValueId) {
    let u = b.value(0, Ty::U32, Op::Bitcast(v));
    let zero = b.value(0, Ty::U32, Op::Bits(0));
    b.effect(0, |a| lds_store(a, zero, u));
}

pub(super) fn sink_f16(b: &mut Build, v: ValueId) {
    let hz = b.value(0, Ty::F16, Op::Bits(0));
    let pair = b.value(0, Ty::F16X2, Op::Compose(vec![v, hz]));
    let u = b.value(0, Ty::U32, Op::Bitcast(pair));
    let zero = b.value(0, Ty::U32, Op::Bits(0));
    b.effect(0, |a| lds_store(a, zero, u));
}

pub(super) fn run_lower(b: Build, lower_cfg: FpLowerConfig) -> HostModule {
    let mut host = host_of(b);
    host.verify().unwrap();
    let (e, plan) = certified(lower_cfg.entry_mode);
    let ctx = PostCtx::new(&e, plan.route(), 16384, &NO_UNIFORMITY, host.module.values.len());
    run_with_config(&mut host, &ctx, lower_cfg, None).unwrap();
    host.verify().unwrap();
    assert!(host.lowering_meta.fp.canonicalized);
    assert!(host.module.values.iter().all(|v| v.ty.scalar() != Some(Scalar::F64)));
    host
}

pub(super) fn f16_to_f32_bits(h: u16) -> u32 {
    let sign = u32::from(h & 0x8000) << 16;
    let exp = u32::from((h >> 10) & 0x1f);
    let mant = u32::from(h & 0x03ff);
    if exp == 0 {
        if mant == 0 {
            sign
        } else {
            let val = (mant as f32) * f32::from_bits((127 - 24) << 23);
            val.to_bits() | sign
        }
    } else if exp == 0x1f {
        sign | 0x7f80_0000 | (mant << 13)
    } else {
        sign | ((exp + 112) << 23) | (mant << 13)
    }
}

fn f16_to_f32(h: u16) -> f32 {
    f32::from_bits(f16_to_f32_bits(h))
}

pub(super) fn f32_to_f16_bits(b: u32, rtz: bool) -> u16 {
    let sign = ((b >> 16) & 0x8000) as u16;
    let exp = (b >> 23) & 0xff;
    let mant = b & 0x007f_ffff;
    if exp == 0xff {
        if mant != 0 {
            return sign | 0x7e00 | ((mant >> 13) as u16);
        }
        return sign | 0x7c00;
    }
    if exp >= 143 {
        return if rtz { sign | 0x7bff } else { sign | 0x7c00 };
    }
    if exp < 113 {
        if exp < 102 {
            return sign;
        }
        let sig = 0x0080_0000u32 | mant;
        let shift = 126 - exp;
        let dm = sig >> shift;
        if rtz {
            return sign | (dm as u16);
        }
        let rem = sig & ((1u32 << shift) - 1);
        let half = 1u32 << (shift - 1);
        let up = u32::from(rem > half || (rem == half && (dm & 1) != 0));
        return sign | ((dm + up) as u16);
    }
    let base = sign | (((exp - 112) as u16) << 10) | ((mant >> 13) as u16);
    if rtz {
        return base;
    }
    let rem = mant & 0x1fff;
    let up = u16::from(rem > 0x1000 || (rem == 0x1000 && ((mant >> 13) & 1) != 0));
    base.wrapping_add(up)
}

fn mask_ty(ty: Ty, v: u64) -> u64 {
    match ty.bits() {
        Some(b) if b < 64 => v & ((1u64 << b) - 1),
        _ => v,
    }
}

fn sign_extend(v: u64, bits: u32) -> i64 {
    let shift = 64 - bits;
    ((v << shift) as i64) >> shift
}

fn eval_icmp<T: Ord>(cmp: CmpOp, l: T, r: T) -> bool {
    match cmp {
        CmpOp::False => false,
        CmpOp::Lt => l < r,
        CmpOp::Eq => l == r,
        CmpOp::Le => l <= r,
        CmpOp::Gt => l > r,
        CmpOp::Lg | CmpOp::Neq => l != r,
        CmpOp::Ge => l >= r,
        CmpOp::True => true,
        other => panic!("unsupported int CmpOp in eval_tests: {other:?}"),
    }
}

fn eval_fcmp32(cmp: CmpOp, a: f32, b: f32) -> bool {
    let ord = !a.is_nan() && !b.is_nan();
    match cmp {
        CmpOp::False => false,
        CmpOp::Lt => ord && a < b,
        CmpOp::Eq => ord && a == b,
        CmpOp::Le => ord && a <= b,
        CmpOp::Gt => ord && a > b,
        CmpOp::Lg => ord && a != b,
        CmpOp::Ge => ord && a >= b,
        CmpOp::Ordered => ord,
        CmpOp::Unordered => !ord,
        CmpOp::Nge => !ord || a < b,
        CmpOp::Nlg => !ord || a == b,
        CmpOp::Ngt => !ord || a <= b,
        CmpOp::Nle => !ord || a > b,
        CmpOp::Neq => !ord || a != b,
        CmpOp::Nlt => !ord || a >= b,
        CmpOp::True => true,
    }
}

fn eval_int(op: IntOp, a: &[u64], width: u32) -> u64 {
    let mask = if width >= 64 { u64::MAX } else { (1u64 << width) - 1 };
    let x = a[0] & mask;
    let y = a.get(1).copied().unwrap_or(0) & mask;
    let sh = (y as u32) & (width - 1);
    match op {
        IntOp::Add => x.wrapping_add(y) & mask,
        IntOp::Sub => x.wrapping_sub(y) & mask,
        IntOp::And => (x & y) & mask,
        IntOp::Or => (x | y) & mask,
        IntOp::Xor => (x ^ y) & mask,
        IntOp::Not => (!x) & mask,
        IntOp::AndN2 => (x & !y) & mask,
        IntOp::OrN2 => (x | !y) & mask,
        IntOp::Nand => (!(x & y)) & mask,
        IntOp::Nor => (!(x | y)) & mask,
        IntOp::Xnor => (!(x ^ y)) & mask,
        IntOp::Shl => x.wrapping_shl(sh) & mask,
        IntOp::Lshr => x.wrapping_shr(sh) & mask,
        IntOp::Ashr => ((sign_extend(x, width) >> sh) as u64) & mask,
        IntOp::Min { signed } => {
            if signed {
                (sign_extend(x, width).min(sign_extend(y, width)) as u64) & mask
            } else {
                x.min(y) & mask
            }
        }
        IntOp::Max { signed } => {
            if signed {
                (sign_extend(x, width).max(sign_extend(y, width)) as u64) & mask
            } else {
                x.max(y) & mask
            }
        }
        IntOp::Cmp { op: cmp, signed } => {
            let res = if signed {
                eval_icmp(cmp, sign_extend(x, width), sign_extend(y, width))
            } else {
                eval_icmp(cmp, x, y)
            };
            u64::from(res)
        }
        other => panic!("unsupported IntOp in eval_tests: {other:?}"),
    }
}

fn eval_fp(fop: FpOp, op_ty: Ty, a: &[u64]) -> u64 {
    match op_ty {
        Ty::F32 => {
            let f = |i: usize| f32::from_bits(a[i] as u32);
            match fop {
                FpOp::Add => u64::from((f(0) + f(1)).to_bits()),
                FpOp::Sub => u64::from((f(0) - f(1)).to_bits()),
                FpOp::Mul => u64::from((f(0) * f(1)).to_bits()),
                FpOp::Fma => u64::from(f(0).mul_add(f(1), f(2)).to_bits()),
                FpOp::Min => u64::from(f(0).min(f(1)).to_bits()),
                FpOp::Max => u64::from(f(0).max(f(1)).to_bits()),
                FpOp::RoundEven => u64::from(f(0).round_ties_even().to_bits()),
                FpOp::Floor => u64::from(f(0).floor().to_bits()),
                FpOp::Sin => u64::from(f(0).sin().to_bits()),
                FpOp::Cos => u64::from(f(0).cos().to_bits()),
                FpOp::Rcp => u64::from((1.0f32 / f(0)).to_bits()),
                FpOp::Rsq => u64::from((1.0f32 / f(0).sqrt()).to_bits()),
                FpOp::Sqrt => u64::from(f(0).sqrt().to_bits()),
                FpOp::Log2 => u64::from(f(0).log2().to_bits()),
                FpOp::Cmp(c) => u64::from(eval_fcmp32(c, f(0), f(1))),
                other => panic!("unsupported F32 FpOp in eval_tests: {other:?}"),
            }
        }
        Ty::F16 => {
            // Hostile f16 ALU model: canonicalizes all NaNs to 0x7e00 and double-rounds direct f16 FMA.
            let f = |i: usize| f16_to_f32(a[i] as u16);
            let canon_f16 = |x: f32| -> u64 {
                if x.is_nan() { 0x7e00 } else { u64::from(f32_to_f16_bits(x.to_bits(), false)) }
            };
            match fop {
                FpOp::Add => canon_f16(f(0) + f(1)),
                FpOp::Sub => canon_f16(f(0) - f(1)),
                FpOp::Mul => canon_f16(f(0) * f(1)),
                FpOp::Fma => canon_f16(f(0) * f(1) + f(2)),
                FpOp::Min => canon_f16(f(0).min(f(1))),
                FpOp::Max => canon_f16(f(0).max(f(1))),
                FpOp::Cmp(c) => u64::from(eval_fcmp32(c, f(0), f(1))),
                other => panic!("unsupported F16 FpOp in eval_tests: {other:?}"),
            }
        }
        other => panic!("unsupported Fp operand type in eval_tests: {other:?}"),
    }
}

fn eval_value(host: &HostModule, memo: &mut FxMap<ValueId, u64>, id: ValueId) -> u64 {
    if let Some(&v) = memo.get(&id) {
        return v;
    }
    let val = &host.module.values[id.index()];
    let out = match &val.op {
        Op::Bits(b) => mask_ty(val.ty, *b),
        Op::Bitcast(src) => mask_ty(val.ty, eval_value(host, memo, *src)),
        Op::Select { condition, yes, no } => {
            let c = eval_value(host, memo, *condition) != 0;
            let y = eval_value(host, memo, *yes);
            let n = eval_value(host, memo, *no);
            if c { y } else { n }
        }
        Op::Compose(parts) => {
            let mut acc = 0u64;
            let mut shift = 0u32;
            for &p in parts {
                let w = host.module.values[p.index()].ty.bits().unwrap();
                let pv = eval_value(host, memo, p) & if w >= 64 { u64::MAX } else { (1u64 << w) - 1 };
                acc |= pv << shift;
                shift += w;
            }
            mask_ty(val.ty, acc)
        }
        Op::Extract { value, index } => {
            let v = eval_value(host, memo, *value);
            let w = val.ty.bits().unwrap();
            mask_ty(val.ty, v >> (u32::from(*index) * w))
        }
        Op::Int(iop, args) => {
            let sl = args.as_slice();
            let width = host.module.values[sl[0].index()].ty.bits().unwrap();
            let mut vals = [0u64; 3];
            for (i, &arg) in sl.iter().enumerate() {
                vals[i] = eval_value(host, memo, arg);
            }
            eval_int(*iop, &vals[..sl.len()], width)
        }
        Op::Fp(fop, args, _) => {
            let sl = args.as_slice();
            let op_ty = host.module.values[sl[0].index()].ty;
            let mut vals = [0u64; 3];
            for (i, &arg) in sl.iter().enumerate() {
                vals[i] = eval_value(host, memo, arg);
            }
            eval_fp(*fop, op_ty, &vals[..sl.len()])
        }
        Op::Cvt(CvtOp::Float, args, _) => {
            let src = args.as_slice()[0];
            let src_ty = host.module.values[src.index()].ty;
            let v = eval_value(host, memo, src);
            match (src_ty, val.ty) {
                (Ty::F16, Ty::F32) => {
                    let f = f16_to_f32(v as u16);
                    u64::from(if f.is_nan() { 0x7fc0_0000 } else { f.to_bits() })
                }
                (Ty::F32, Ty::F16) => {
                    let b = v as u32;
                    if f32::from_bits(b).is_nan() { 0x7e00 } else { u64::from(f32_to_f16_bits(b, false)) }
                }
                (Ty::F32, Ty::F32) => v & 0xffff_ffff,
                (Ty::F16, Ty::F16) => v & 0xffff,
                other => panic!("unsupported CvtOp::Float pair in eval_tests: {other:?}"),
            }
        }
        Op::Cvt(CvtOp::FromInt { signed }, args, _) => {
            let src = args.as_slice()[0];
            let width = host.module.values[src.index()].ty.bits().unwrap();
            let v = eval_value(host, memo, src);
            match val.ty {
                Ty::F32 => {
                    let f = if *signed { sign_extend(v, width) as f32 } else { v as f32 };
                    u64::from(f.to_bits())
                }
                other => panic!("unsupported CvtOp::FromInt result in eval_tests: {other:?}"),
            }
        }
        Op::Host(HostOp::BoolLogic { op, lhs, rhs }) => {
            let l = eval_value(host, memo, *lhs) != 0;
            match op {
                BoolOp::Not => u64::from(!l),
                BoolOp::And => u64::from(l && eval_value(host, memo, rhs.expect("BoolOp::And rhs")) != 0),
                BoolOp::Or => u64::from(l || eval_value(host, memo, rhs.expect("BoolOp::Or rhs")) != 0),
            }
        }
        Op::Host(HostOp::Ftz32 { value, pos_zero, nonneg, .. }) => {
            let b = eval_value(host, memo, *value) as u32;
            let f = f32::from_bits(b);
            let ok = if *nonneg {
                f.is_nan() || f >= f32::MIN_POSITIVE
            } else {
                f.is_nan() || f.abs() >= f32::MIN_POSITIVE
            };
            let out = if ok {
                b
            } else if *pos_zero {
                0
            } else {
                (f * 0.0f32).to_bits()
            };
            u64::from(out)
        }
        Op::Host(HostOp::FpSignMod { value, abs, neg }) => {
            let mut b = eval_value(host, memo, *value) as u32;
            if *abs {
                b &= 0x7fff_ffff;
            }
            if *neg {
                b ^= 0x8000_0000;
            }
            u64::from(b)
        }
        Op::Host(HostOp::Clamp01 { value, dx10, flush_subnorm }) => {
            let v = eval_value(host, memo, *value);
            match val.ty {
                Ty::F32 => {
                    let b = v as u32;
                    let f = f32::from_bits(b);
                    let out = if f.is_nan() {
                        if *dx10 { 0 } else { b }
                    } else {
                        let mut c = if f <= 0.0 { 0.0 } else if f >= 1.0 { 1.0 } else { f };
                        if *flush_subnorm && c < f32::MIN_POSITIVE {
                            c = 0.0;
                        }
                        c.to_bits()
                    };
                    u64::from(out)
                }
                Ty::F16 => {
                    let f = f16_to_f32(v as u16);
                    if f.is_nan() {
                        if *dx10 { 0 } else { 0x7e00 }
                    } else {
                        let c = if f <= 0.0 { 0.0 } else if f >= 1.0 { 1.0 } else { f };
                        u64::from(f32_to_f16_bits(c.to_bits(), false))
                    }
                }
                other => panic!("unsupported Clamp01 ty in eval_tests: {other:?}"),
            }
        }
        Op::Host(HostOp::FpHelper { kind, args }) => match kind {
            FpHelperKind::H2F | FpHelperKind::HalfBitsToF32 | FpHelperKind::UnpackRounded => {
                let h = eval_value(host, memo, args.as_slice()[0]) as u16;
                u64::from(f16_to_f32_bits(h))
            }
            FpHelperKind::F2H { rtz } => {
                let b = eval_value(host, memo, args.as_slice()[0]) as u32;
                u64::from(f32_to_f16_bits(b, *rtz))
            }
            FpHelperKind::Half { op: HalfHelperOp::Fma, site } => {
                let a = eval_value(host, memo, args.as_slice()[0]) as u16;
                let b = eval_value(host, memo, args.as_slice()[1]) as u16;
                let c = eval_value(host, memo, args.as_slice()[2]) as u16;
                let is_nan16 = |h: u16| (h & 0x7fff) > 0x7c00;
                let is_zero16 = |h: u16| (h & 0x7fff) == 0;
                let is_inf16 = |h: u16| (h & 0x7fff) == 0x7c00;
                let pass_nan = |h: u16| if site.ieee { h | 0x0200 } else { h };
                let raw_h = if is_nan16(a) {
                    pass_nan(a)
                } else if is_nan16(b) {
                    pass_nan(b)
                } else if (is_zero16(a) && is_inf16(b)) || (is_inf16(a) && is_zero16(b)) {
                    0xfe00
                } else if is_nan16(c) {
                    pass_nan(c)
                } else {
                    // Exact single-rounded f16 FMA (matching NoContraction TwoSum + round-to-odd).
                    let prod = f64::from(f16_to_f32(a)) * f64::from(f16_to_f32(b));
                    let sum = prod + f64::from(f16_to_f32(c));
                    if sum.is_nan() {
                        0xfe00
                    } else {
                        let s32 = sum as f32;
                        let exact_rem = sum - f64::from(s32);
                        let mut bits = s32.to_bits();
                        if (bits & 1) == 0 && exact_rem != 0.0 {
                            let away = (exact_rem > 0.0 && s32 > 0.0) || (exact_rem < 0.0 && s32 < 0.0);
                            bits = if away { bits.wrapping_add(1) } else { bits.wrapping_sub(1) };
                        }
                        f32_to_f16_bits(bits, false)
                    }
                };
                let mut h = raw_h;
                if site.flush_out && (h & 0x7c00) == 0 && (h & 0x03ff) != 0 {
                    h &= 0x8000;
                }
                if site.clamp && !is_nan16(h) {
                    let f = f16_to_f32(h);
                    h = if f <= 0.0 { 0x0000 } else if f >= 1.0 { 0x3c00 } else { h };
                } else if site.clamp && site.dx10 {
                    h = 0x0000;
                }
                u64::from(h)
            }
            other => panic!("unsupported FpHelperKind in eval_tests: {other:?}"),
        },
        other => panic!("unsupported Op in eval_tests for {id:?}: {other:?}"),
    };
    memo.insert(id, out);
    out
}

pub(super) fn eval_block(host: &HostModule, inputs: &FxMap<ValueId, u64>, target: ValueId) -> u64 {
    assert_eq!(host.module.blocks.len(), 1, "eval_block expects a single-block HostModule");
    let mut memo = inputs.clone();
    eval_value(host, &mut memo, target)
}

fn eval_cube_op(
    fop: FpOp,
    bits: [u32; 3],
    flush_input: bool,
    flush_output: bool,
    dynamic: bool,
    lower_cfg: FpLowerConfig,
) -> u32 {
    let mut b = base_build();
    let mut inputs = FxMap::default();
    let args = if dynamic {
        let ux = b.value(0, Ty::U32, Op::Input(Input::UserSgpr(0)));
        let uy = b.value(0, Ty::U32, Op::Input(Input::UserSgpr(1)));
        let uz = b.value(0, Ty::U32, Op::Input(Input::UserSgpr(2)));
        inputs.insert(ux, u64::from(bits[0]));
        inputs.insert(uy, u64::from(bits[1]));
        inputs.insert(uz, u64::from(bits[2]));
        [
            b.value(0, Ty::F32, Op::Bitcast(ux)),
            b.value(0, Ty::F32, Op::Bitcast(uy)),
            b.value(0, Ty::F32, Op::Bitcast(uz)),
        ]
    } else {
        [
            b.value(0, Ty::F32, Op::Bits(u64::from(bits[0]))),
            b.value(0, Ty::F32, Op::Bits(u64::from(bits[1]))),
            b.value(0, Ty::F32, Op::Bits(u64::from(bits[2]))),
        ]
    };
    let mut m = fp_mode(Precision::Single);
    m.flush_input = flush_input;
    m.flush_output = flush_output;
    let r = b.value(0, Ty::F32, Op::Fp(fop, Args::new(&args), m));
    sink_f32(&mut b, r);
    let host = run_lower(b, lower_cfg);
    eval_block(&host, &inputs, r) as u32
}

fn eval_exact_native_f16(fop: FpOp, arg_bits: &[u16], mode: FpMode) -> u16 {
    let mut b = base_build();
    let mut inputs = FxMap::default();
    let mut args = Vec::with_capacity(arg_bits.len());
    for (i, &bits) in arg_bits.iter().enumerate() {
        let v = b.value(0, Ty::F16, Op::Input(Input::UserSgpr(i as u8)));
        inputs.insert(v, u64::from(bits));
        args.push(v);
    }
    let r = b.value(0, Ty::F16, Op::Fp(fop, Args::new(&args), mode));
    sink_f16(&mut b, r);
    let lower_cfg = FpLowerConfig {
        entry_mode: EntryFp32Mode::Preserve,
        contract: FloatContract::Exact,
        native_half: true,
        radv_aco_exact: false,
        half_rounding: false,
    };
    let host = run_lower(b, lower_cfg);
    eval_block(&host, &inputs, r) as u16
}

#[test]
fn cube_input_ftz_changes_subnormal_face_and_ma() {
    let configs = [
        FpLowerConfig {
            entry_mode: EntryFp32Mode::Preserve,
            contract: FloatContract::Exact,
            native_half: false,
            radv_aco_exact: false,
            half_rounding: false,
        },
        FpLowerConfig {
            entry_mode: EntryFp32Mode::FlushToZero,
            contract: FloatContract::NvObservation,
            native_half: false,
            radv_aco_exact: false,
            half_rounding: false,
        },
    ];
    let sub_x = [0x0000_0001u32, 0x0000_0000, 0x0000_0000];
    for lower_cfg in configs {
        for dynamic in [true, false] {
            assert_eq!(
                eval_cube_op(FpOp::CubeId, sub_x, true, false, dynamic, lower_cfg),
                4.0f32.to_bits(),
                "CubeId flush_input=true dynamic={dynamic} cfg={lower_cfg:?}"
            );
            assert_eq!(
                eval_cube_op(FpOp::CubeId, sub_x, false, false, dynamic, lower_cfg),
                0.0f32.to_bits(),
                "CubeId flush_input=false dynamic={dynamic} cfg={lower_cfg:?}"
            );
            assert_eq!(
                eval_cube_op(FpOp::CubeMa, sub_x, true, false, dynamic, lower_cfg),
                0x0000_0000,
                "CubeMa flush_input=true dynamic={dynamic} cfg={lower_cfg:?}"
            );
            assert_eq!(
                eval_cube_op(FpOp::CubeMa, sub_x, false, false, dynamic, lower_cfg),
                0x0000_0002,
                "CubeMa flush_input=false dynamic={dynamic} cfg={lower_cfg:?}"
            );
        }
    }
}

#[test]
fn cube_sc_and_tc_retain_raw_subnormal_sources_under_input_ftz() {
    let configs = [
        FpLowerConfig {
            entry_mode: EntryFp32Mode::Preserve,
            contract: FloatContract::Exact,
            native_half: false,
            radv_aco_exact: false,
            half_rounding: false,
        },
        FpLowerConfig {
            entry_mode: EntryFp32Mode::FlushToZero,
            contract: FloatContract::NvObservation,
            native_half: false,
            radv_aco_exact: false,
            half_rounding: false,
        },
    ];
    let pos_z = [0x0000_0001u32, 0x0000_0003, 1.0f32.to_bits()];
    let neg_z = [0x0000_0001u32, 0x0000_0003, (-1.0f32).to_bits()];
    for lower_cfg in configs {
        assert_eq!(
            eval_cube_op(FpOp::CubeSc, pos_z, true, false, true, lower_cfg),
            0x0000_0001,
            "CubeSc +z keeps raw subnormal x ({lower_cfg:?})"
        );
        assert_eq!(
            eval_cube_op(FpOp::CubeTc, pos_z, true, false, true, lower_cfg),
            0x8000_0003,
            "CubeTc +z keeps sign-flipped raw subnormal y ({lower_cfg:?})"
        );
        assert_eq!(
            eval_cube_op(FpOp::CubeSc, neg_z, true, false, true, lower_cfg),
            0x8000_0001,
            "CubeSc -z keeps sign-flipped raw subnormal x ({lower_cfg:?})"
        );
        assert_eq!(
            eval_cube_op(FpOp::CubeSc, pos_z, true, true, true, lower_cfg),
            0x0000_0001,
            "CubeSc flush_output=true must not flush subnormal result ({lower_cfg:?})"
        );
    }
}

#[test]
fn exact_native_f16_repair16_preserves_nan_payloads_and_indef() {
    let one = 0x3c00u16;
    let zero = 0x0000u16;
    let pos_inf = 0x7c00u16;
    let neg_inf = 0xfc00u16;
    let snan_a = 0x7d23u16;
    let snan_b = 0x7d45u16;
    let snan_c = 0x7d11u16;

    let mut m_no_ieee = fp_mode(Precision::Half);
    m_no_ieee.ieee = false;
    let mut m_ieee = fp_mode(Precision::Half);
    m_ieee.ieee = true;

    assert_eq!(eval_exact_native_f16(FpOp::Add, &[snan_a, one], m_no_ieee), 0x7d23);
    assert_eq!(eval_exact_native_f16(FpOp::Add, &[snan_a, one], m_ieee), 0x7f23);
    assert_eq!(eval_exact_native_f16(FpOp::Add, &[snan_a, snan_b], m_no_ieee), 0x7d23);

    assert_eq!(eval_exact_native_f16(FpOp::Sub, &[one, snan_a], m_no_ieee), 0xfd23);
    assert_eq!(eval_exact_native_f16(FpOp::Sub, &[one, snan_a], m_ieee), 0xff23);

    assert_eq!(eval_exact_native_f16(FpOp::Add, &[pos_inf, neg_inf], m_ieee), 0xfe00);
    assert_eq!(eval_exact_native_f16(FpOp::Add, &[pos_inf, neg_inf], m_no_ieee), 0xfe00);

    assert_eq!(eval_exact_native_f16(FpOp::Fma, &[zero, pos_inf, snan_a], m_no_ieee), 0xfe00);
    assert_eq!(eval_exact_native_f16(FpOp::Fma, &[snan_c, zero, snan_a], m_no_ieee), 0x7d11);

    assert_eq!(eval_exact_native_f16(FpOp::Min, &[snan_a, snan_b], m_no_ieee), 0x7d23);
    assert_eq!(eval_exact_native_f16(FpOp::Min, &[snan_a, snan_b], m_ieee), 0x7f23);

    let mut m_clamp = m_ieee;
    m_clamp.clamp = true;
    m_clamp.dx10_clamp = false;
    assert_eq!(eval_exact_native_f16(FpOp::Add, &[0x7f23, one], m_clamp), 0x7f23);
}

#[test]
fn exact_native_f16_fma16_odd_avoids_double_rounding_boundaries() {
    let m = fp_mode(Precision::Half);
    let naive_fma = |a: u16, b: u16, c: u16| -> u16 {
        let sum = f16_to_f32(a) * f16_to_f32(b) + f16_to_f32(c);
        f32_to_f16_bits(sum.to_bits(), false)
    };

    // Verify exact native f16 FMA lowers through the typed NoContraction helper (never bare FpOp::Add/Sub).
    let mut b = base_build();
    let mut args = Vec::new();
    for i in 0..3u8 {
        let u = b.value(0, Ty::U32, Op::Input(Input::UserSgpr(i)));
        let u16v = b.value(0, Ty::U16, Op::Extract { value: u, index: 0 });
        args.push(b.value(0, Ty::F16, Op::Bitcast(u16v)));
    }
    let r = b.value(0, Ty::F16, Op::Fp(FpOp::Fma, Args::new(&args), m));
    sink_f16(&mut b, r);
    let host = run_lower(
        b,
        FpLowerConfig {
            entry_mode: EntryFp32Mode::Preserve,
            contract: FloatContract::Exact,
            native_half: true,
            radv_aco_exact: false,
            half_rounding: false,
        },
    );
    assert!(
        host.module.values.iter().any(|v| matches!(
            v.op,
            Op::Host(HostOp::FpHelper {
                kind: FpHelperKind::Half { op: HalfHelperOp::Fma, site },
                ..
            }) if !site.flush_in
                && site.flush_out == m.flush_output
                && site.scale == m.scale
                && site.clamp == m.clamp
                && site.dx10 == m.dx10_clamp
                && site.ieee == m.ieee
        )),
        "exact native f16 FMA must lower to typed FpHelperKind::Half(Fma) preserving NoContraction"
    );
    assert!(
        !host.module.values.iter().any(|v| matches!(
            v.op,
            Op::Fp(FpOp::Add | FpOp::Sub | FpOp::Fma, _, _)
        )),
        "exact native f16 FMA must not expand TwoSum into bare reassociable FpOp::Add/Sub"
    );

    let (a_dn, b_dn, c_dn) = (0x27feu16, 0x2401u16, 0x3c01u16);
    assert_eq!(naive_fma(a_dn, b_dn, c_dn), 0x3c02);
    assert_eq!(eval_exact_native_f16(FpOp::Fma, &[a_dn, b_dn, c_dn], m), 0x3c01);

    let (a_up, b_up, c_up) = (0x27feu16, 0xa401u16, 0x3c01u16);
    assert_eq!(naive_fma(a_up, b_up, c_up), 0x3c00);
    assert_eq!(eval_exact_native_f16(FpOp::Fma, &[a_up, b_up, c_up], m), 0x3c01);
}

#[test]
fn w22_med3_into_rcp_preserves_negative_zero_and_input_ftz32() {
    let mut m_io = fp_mode(Precision::Single);
    m_io.flush_input = true;
    m_io.flush_output = true;
    let cfg = FpLowerConfig {
        entry_mode: EntryFp32Mode::Unconstrained,
        contract: FloatContract::NvObservation,
        native_half: true,
        radv_aco_exact: false,
        half_rounding: false,
    };
    let lower = |b: Build| -> HostModule {
        let mut host = host_of(b);
        let (exec, plan) = certified(EntryFp32Mode::Unconstrained);
        let ctx = PostCtx::new(&exec, plan.route(), 16384, &NO_UNIFORMITY, host.module.values.len());
        run_with_config(&mut host, &ctx, cfg, None).unwrap();
        host.verify().unwrap();
        host
    };

    // Med3(-subnorm, -0.0, 1.0) -> Rcp: zero sign is observed, so Med3 keeps input FTZ32.
    let mut b = Build::cs(Width::W32, [32, 1, 1]);
    b.m.lds_bytes = 128;
    let x = b.value(0, Ty::F32, Op::Input(Input::UserSgpr(0)));
    let y = b.value(0, Ty::F32, Op::Input(Input::UserSgpr(1)));
    let one = b.value(0, Ty::F32, Op::Bits(u64::from(1.0f32.to_bits())));
    let med = b.value(0, Ty::F32, Op::Fp(FpOp::Med3, Args::new(&[x, y, one]), m_io));
    let r = b.value(0, Ty::F32, Op::Fp(FpOp::Rcp, Args::new(&[med]), m_io));
    let addr = b.value(0, Ty::U32, Op::Bits(0));
    let rb = b.value(0, Ty::U32, Op::Bitcast(r));
    b.effect(0, |a| lds_store(a, addr, rb));
    let host = lower(b);
    assert!(
        host.module.values.iter().any(|v| matches!(v.op, Op::Host(HostOp::Ftz32 { value, .. }) if value == x)),
        "Med3 feeding Rcp must keep input FTZ32 on x"
    );
    // Two zeros of one sign keep it.
    let mut inputs = FxMap::default();
    inputs.insert(x, 0x8000_0001u64); // -subnorm -> -0.0
    inputs.insert(y, 0x8000_0000u64); // -0.0
    assert_eq!(eval_block(&host, &inputs, med) as u32, 0x8000_0000);
    assert_eq!(eval_block(&host, &inputs, r) as u32, f32::NEG_INFINITY.to_bits());
}
