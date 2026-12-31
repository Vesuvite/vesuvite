use super::super::helpers::fixture::{ctx, insts, plan_float};
use crate::v2::ir::Ty;
use super::super::types::{glsl, op};
use super::OP_BIT_FIELD_U_EXTRACT;
use crate::v2::contracts::{EntryFp32Mode, FloatContract};
use std::collections::HashMap;

/// How the host's `OpFConvert` narrows and whether it flushes f32 subnormal operands to `+0` or `-0` (sign not kept).
#[derive(Clone, Copy, Debug)]
pub(super) enum Host {
    Rte,
    Rtz,
    RteFtz32,
    RteFtz32Negative,
    /// NV 620.85: an `OpFConvert` round trip folds to its operand, so `FConvert<f32>(FConvert<f16>(x)) == x`.
    FoldsRoundTrip,
}

fn flushes(host: Host, bits: u32) -> bool {
    matches!(host, Host::RteFtz32 | Host::RteFtz32Negative) && bits & 0x7f80_0000 == 0
}

fn half_value(h: u16) -> f64 {
    let (e, m) = (u32::from(h >> 10 & 0x1f), f64::from(h & 0x3ff));
    let mag = if e == 0 { m * 2f64.powi(-24) } else { (1.0 + m / 1024.0) * 2f64.powi(e as i32 - 15) };
    if h & 0x8000 != 0 { -mag } else { mag }
}

/// The largest-magnitude f16 not above `|x|`, with `x`'s sign: IEEE round-toward-zero of a finite `x`.
fn trunc_half(x: f64) -> u16 {
    let sign = if x.is_sign_negative() { 0x8000 } else { 0 };
    let a = x.abs();
    let (mut lo, mut hi) = (0u16, 0x7bff);
    while lo < hi {
        let mid = lo + (hi - lo).div_ceil(2);
        if half_value(mid) <= a { lo = mid } else { hi = mid - 1 }
    }
    sign | lo
}

/// The D16 return the helper and the hardware define: RTZ, `±0x7c00` for infinities, a quieted top-mantissa NaN payload.
fn oracle(bits: u32) -> u32 {
    let (x, sign) = (f32::from_bits(bits), bits >> 16 & 0x8000);
    if x.is_nan() {
        sign | 0x7e00 | (bits >> 13 & 0x3ff)
    } else if x.is_infinite() {
        sign | 0x7c00
    } else {
        u32::from(trunc_half(f64::from(x)))
    }
}

pub(super) fn convert_to_half(bits: u32, host: Host) -> u64 {
    let x = f32::from_bits(bits);
    if x.is_nan() {
        return 0x7fff;
    }
    if flushes(host, bits) {
        return if matches!(host, Host::RteFtz32Negative) { 0x8000 } else { 0 };
    }
    if x.is_infinite() {
        return u64::from(bits >> 16 & 0x8000 | 0x7c00);
    }
    let t = trunc_half(f64::from(x));
    if matches!(host, Host::Rtz) || half_value(t) == f64::from(x) {
        return u64::from(t);
    }
    let up = t + 1;
    let (dt, du) = ((f64::from(x) - half_value(t)).abs(), (half_value(up) - f64::from(x)).abs());
    u64::from(if du < dt || du == dt && up & 1 == 0 { up } else { t })
}

pub(super) fn half_to_f32_bits(h: u64) -> u64 {
    let h = h as u16;
    if h & 0x7c00 == 0x7c00 {
        let sign = u32::from(h & 0x8000) << 16;
        return u64::from(sign | 0x7f80_0000 | u32::from(h & 0x3ff) << 13);
    }
    u64::from((half_value(h) as f32).to_bits())
}

fn f32_of(bits: u64, host: Host) -> f32 {
    let b = bits as u32;
    if flushes(host, b) { 0.0 } else { f32::from_bits(b) }
}

#[derive(Clone, Debug)]
enum Val {
    S(u64),
    V(Vec<u64>),
}

/// Straight-line evaluation of a helper `body` over module constants `globals` with `%x = bits`, returning `%result`.
fn eval(globals: &[u32], body: &[u32], (x, bits): (u32, u32), result: u32, host: Host) -> u64 {
    let mut floats: HashMap<u32, u32> = HashMap::new();
    let mut vec_elem: HashMap<u32, u32> = HashMap::new();
    let mut env: HashMap<u32, Val> = HashMap::new();
    for (o, a) in insts(globals) {
        match o {
            op::TYPE_FLOAT => {
                floats.insert(a[0], a[1]);
            }
            op::TYPE_VECTOR => {
                vec_elem.insert(a[0], a[1]);
            }
            op::CONSTANT => {
                env.insert(a[1], Val::S(u64::from(a[2])));
            }
            op::CONSTANT_NULL => {
                env.insert(a[1], Val::S(0));
            }
            _ => {}
        }
    }
    env.insert(x, Val::S(u64::from(bits)));
    let s = |env: &HashMap<u32, Val>, id: u32| match env.get(&id) {
        Some(Val::S(v)) => *v,
        other => panic!("%{id} is no scalar: {other:?}"),
    };
    for (o, a) in insts(body) {
        let r = match o {
            op::FUNCTION | op::FUNCTION_PARAMETER | op::LABEL | op::RETURN_VALUE | op::FUNCTION_END => continue,
            op::BITCAST => match &env[&a[2]] {
                Val::V(v) => Val::S(v[0] | v[1] << 16),
                Val::S(x) => Val::S(*x),
            },
            op::COMPOSITE_CONSTRUCT => Val::V(a[2..].iter().map(|&i| s(&env, i)).collect()),
            op::F_CONVERT if matches!(host, Host::FoldsRoundTrip) => Val::S(s(&env, a[2])),
            op::F_CONVERT if floats[&a[0]] == 16 => Val::S(convert_to_half(s(&env, a[2]) as u32, host)),
            op::F_CONVERT => Val::S(half_to_f32_bits(s(&env, a[2]))),
            op::EXT_INST if a[3] == glsl::F_ABS => Val::S(s(&env, a[4]) & 0x7fff_ffff),
            op::EXT_INST if a[3] == glsl::U_MIN => Val::S(s(&env, a[4]).min(s(&env, a[5]))),
            op::F_ORD_GREATER_THAN => Val::S(u64::from(f32_of(s(&env, a[2]), host) > f32_of(s(&env, a[3]), host))),
            op::IS_NAN => Val::S(u64::from(f32::from_bits(s(&env, a[2]) as u32).is_nan())),
            op::I_EQUAL => Val::S(u64::from(s(&env, a[2]) == s(&env, a[3]))),
            op::U_LESS_THAN => Val::S(u64::from(s(&env, a[2]) < s(&env, a[3]))),
            op::U_GREATER_THAN => Val::S(u64::from(s(&env, a[2]) > s(&env, a[3]))),
            op::SELECT => env[&if s(&env, a[2]) != 0 { a[3] } else { a[4] }].clone(),
            op::I_SUB => Val::S(s(&env, a[2]).wrapping_sub(s(&env, a[3])) & 0xffff_ffff),
            op::SHIFT_RIGHT_LOGICAL => {
                let sh = s(&env, a[3]);
                assert!(sh < 32, "shift by {sh} is undefined in SPIR-V");
                Val::S(s(&env, a[2]) >> sh)
            }
            op::BITWISE_AND => Val::S(s(&env, a[2]) & s(&env, a[3])),
            op::BITWISE_OR => Val::S(s(&env, a[2]) | s(&env, a[3])),
            OP_BIT_FIELD_U_EXTRACT => Val::S(s(&env, a[2]) >> s(&env, a[3]) & ((1 << s(&env, a[4])) - 1)),
            other => panic!("opcode {other} outside the native d16 narrowing"),
        };
        env.insert(a[1], r);
    }
    s(&env, result)
}

/// The d16 narrowing of an f32 operand: `(module constants, entry body, helper body, helper param, helper result)`.
fn narrowing(half: bool) -> (Vec<u32>, Vec<u32>, Vec<u32>, u32, u32) {
    let p = plan_float(EntryFp32Mode::Unconstrained, FloatContract::Exact, half);
    let mut c = ctx(&p);
    c.native_half = half;
    let x = c.s.id();
    let r = c.mem_half_bits(x).unwrap();
    let entry = insts(&c.f.words);
    let fid = match entry.as_slice() {
        [(op::FUNCTION_CALL, a)] if a[1] == r && a[3..] == [x] => a[2],
        other => panic!("half={half}: one helper call is the whole narrowing: {other:?}"),
    };
    let body = c.helpers.bodies().to_vec();
    let ops = insts(&body);
    assert!(matches!(ops.first(), Some((op::FUNCTION, a)) if a[1] == fid), "half={half}: the only helper is the call's");
    let param = ops.iter().find(|(o, _)| *o == op::FUNCTION_PARAMETER).map(|(_, a)| a[1]).unwrap();
    let result = ops.iter().find(|(o, _)| *o == op::RETURN_VALUE).map(|(_, a)| a[0]).unwrap();
    (c.s.globals.clone(), c.f.words.clone(), body, param, result)
}

/// d16 narrowing is bit-exact RTZ on every host, a folding `OpFConvert` round trip included: zeros, subnormals, ties, overflow, ±Inf, NaN.
#[test]
fn d16_narrowing_is_exact_rtz_on_every_rounding_host() {
    let edges: &[(u32, u32)] = &[
        (0x4105_7000, 0x482b),
        (0x4106_7000, 0x4833),
        (0x4107_7000, 0x483b),
        (0x4108_7000, 0x4843),
        (0xc105_7000, 0xc82b),
        (0x0040_0000, 0x0000),
        (0x337f_ffff, 0x0000),
        (0x3380_0000, 0x0001),
        (0x387f_ffff, 0x03ff),
        (0x477f_ffff, 0x7bff),
        (0x7f80_0001, 0x7e00),
        (0xffc0_0000, 0xfe00),
        (0x7fff_ffff, 0x7fff),
        (0x0000_0000, 0x0000),
        (0x8000_0000, 0x8000),
        (0x0000_0001, 0x0000),
        (0x8000_0001, 0x8000),
        (0x3380_0000, 0x0001),
        (0x33c0_0000, 0x0001),
        (0x3370_0000, 0x0000),
        (0xb3c0_0000, 0x8001),
        (0x387f_c000, 0x03ff),
        (0x3880_0000, 0x0400),
        (0x3f80_1000, 0x3c00),
        (0x3f80_3000, 0x3c01),
        (0x3f80_1fff, 0x3c00),
        (0xbf80_3000, 0xbc01),
        (0x477f_e000, 0x7bff),
        (0x477f_f000, 0x7bff),
        (0x4780_0000, 0x7bff),
        (0xc77f_f000, 0xfbff),
        (0x7f7f_ffff, 0x7bff),
        (0xff7f_ffff, 0xfbff),
        (0x7f80_0000, 0x7c00),
        (0xff80_0000, 0xfc00),
        (0x7fc0_0000, 0x7e00),
        (0x7f80_2001, 0x7e01),
        (0xffbf_ffff, 0xffff),
    ];
    let mut sweep: Vec<u32> = (0..=u32::MAX).step_by(0x4_0003).collect();
    for h in (0u32..0x7c00).step_by(13) {
        let b = (half_value(h as u16) as f32).to_bits();
        sweep.extend([b, b.wrapping_sub(1), b + 1, b + 0x1000, b + 0xfff, b + 0x1001]);
        sweep.extend([b | 0x8000_0000, (b + 0x1000) | 0x8000_0000]);
    }
    let hosts = [Host::Rte, Host::Rtz, Host::RteFtz32, Host::RteFtz32Negative, Host::FoldsRoundTrip];
    for half in [true, false] {
        let (globals, _, body, x, r) = narrowing(half);
        for host in hosts {
            for &(bits, want) in edges {
                assert_eq!(oracle(bits), want, "oracle {bits:#010x}");
                assert_eq!(eval(&globals, &body, (x, bits), r, host) as u32, want, "half={half} {host:?} {bits:#010x}");
            }
            for &bits in &sweep {
                let got = eval(&globals, &body, (x, bits), r, host) as u32;
                assert_eq!(got, oracle(bits), "half={half} {host:?} {bits:#010x}");
            }
        }
    }
}

/// One integer-only RTZ helper narrows d16 with or without native f16: no float op a driver could fold or flush.
#[test]
fn d16_narrowing_is_one_integer_helper_with_and_without_native_half() {
    let shape = |half: bool| {
        let (_, entry, body, _, _) = narrowing(half);
        let ops = insts(&body);
        let float_op = |o: u16, a: &[u32]| {
            matches!(o, op::F_CONVERT | op::F_MUL | op::CONVERT_F_TO_U | op::IS_NAN)
                || (op::F_ORD_EQUAL..=op::F_ORD_GREATER_THAN_EQUAL).contains(&o)
                || o == op::EXT_INST && a[3] != glsl::U_MIN
        };
        assert!(!ops.iter().any(|(o, a)| float_op(*o, a)), "half={half}: integer ALU only: {ops:?}");
        let alu = ops.iter().filter(|(o, _)| !matches!(*o, op::FUNCTION | op::FUNCTION_PARAMETER | op::LABEL | op::RETURN_VALUE | op::FUNCTION_END)).count();
        assert!(alu <= 24, "half={half}: a short straight line: {alu} ops");
        let opcodes = |w: &[u32]| insts(w).into_iter().map(|(o, _)| o).collect::<Vec<_>>();
        (opcodes(&entry), opcodes(&body))
    };
    assert_eq!(shape(true), shape(false), "native f16 changes nothing in the narrowing");
}

#[test]
fn guest_lds_zero_init_uses_constant_null_or_cooperative_fallback() {
    use super::super::super::contracts::{SpirvEmitter, WaveLowering, WavePlan};
    use super::super::super::wave::Wave;
    use super::super::super::wave::build::{Build, EffectId, Op, Width, caps, lds_load, lds_store, options};
    use super::super::Emitter;
    for (zero_init, lds_bytes) in [(true, 64), (true, 512), (false, 64), (false, 512)] {
        let mut b = Build::cs(Width::W32, [32, 1, 1]);
        let zero = b.value(0, Ty::U32, Op::Bits(0));
        let load = b.effect(0, |after| lds_load(after, zero));
        let loaded = b.value(0, Ty::U32, Op::Loaded(EffectId(load)));
        b.effect(0, |after| lds_store(after, zero, loaded));
        b.m.lds_bytes = lds_bytes;
        b.m.verify().unwrap();
        let mut target = caps(Width::W32, true);
        target.zero_init_workgroup_memory = zero_init;
        let plan = WavePlan::seal(Wave.lower(b.m, options(target)).unwrap());
        let enc = Emitter.encode(&plan).unwrap();
        plan.check_emission(&enc).unwrap();
        assert_eq!(enc.layout.lds_zero_init.is_some(), !zero_init, "zero_init={zero_init} bytes={lds_bytes}");
        if crate::spirv_val::is_available_for("vulkan1.3") {
            crate::spirv_val::validate_words(&enc.words, "vulkan1.3")
                .unwrap_or_else(|e| panic!("zero_init={zero_init} bytes={lds_bytes}: {e}"));
        }
        if !zero_init {
            let mut missing_claim = Emitter.encode(&plan).unwrap();
            missing_claim.layout.lds_zero_init = None;
            assert!(
                plan.check_emission(&missing_claim).is_err(),
                "bytes={lds_bytes}: trace must reject absent LDS zero-init layout claim"
            );
            let mut dropped_store = Emitter.encode(&plan).unwrap();
            let mut i = 5;
            while i < dropped_store.words.len() {
                let n = (dropped_store.words[i] >> 16) as usize;
                if dropped_store.words[i] as u16 == op::STORE {
                    dropped_store.words.drain(i..i + n);
                    break;
                }
                i += n;
            }
            assert!(
                plan.check_emission(&dropped_store).is_err(),
                "bytes={lds_bytes}: trace must reject a zero-init prologue that reaches its barrier without storing zero"
            );
        }
    }
}
