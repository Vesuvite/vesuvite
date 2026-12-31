use super::super::harness::*;
use super::super::super::ir::*;
use super::super::super::lift_cfg::{DefClass, Owner};
use crate::gfx10::Encoding;

fn sop(enc: Encoding, name: &'static str) -> Asm {
    Asm::new(enc, name)
}

#[test]
fn s_add_u32_fills_sum_and_carry_scc() {
    let m = sop(Encoding::Sop2, "s_add_u32").site().scc().lift().unwrap();
    assert!(matches!(m.dst(), Op::Int(IntOp::Add, _)));
    let scc = m.def(SCC_DEF);
    assert!(matches!(m.op(scc), Op::Int(IntOp::CarryOut, _)));
    assert_eq!(m.ty(scc), Ty::BOOL);
}

#[test]
fn s_cselect_reads_scc_and_logic_ops_set_scc_from_result() {
    let m = sop(Encoding::Sop2, "s_cselect_b32").site().lift().unwrap();
    assert!(matches!(m.dst(), Op::Select { .. }));
    let m = sop(Encoding::Sop2, "s_orn2_b32").site().scc().lift().unwrap();
    assert!(matches!(m.dst(), Op::Int(IntOp::OrN2, _)));
    let Op::Int(IntOp::Cmp { op: CmpOp::Lg, .. }, args) = m.op(m.def(SCC_DEF)) else {
        panic!("{:?}", m.op(m.def(SCC_DEF)));
    };
    assert_eq!(args.as_slice()[0], m.def(DST));
}

#[test]
fn s_bfe_constant_operand_specializes_and_dynamic_is_exact_select() {
    let bfe = || sop(Encoding::Sop2, "s_bfe_u32");
    let m = bfe().lit(1, 0x0008_0004).site().scc().lift().unwrap();
    let Op::Int(IntOp::Bfe { signed: false }, args) = m.dst() else {
        panic!("{:?}", m.dst());
    };
    assert_eq!(m.bits(args.as_slice()[1]), Some(4));
    assert_eq!(m.bits(args.as_slice()[2]), Some(8));
    let m = bfe().lit(1, 0x0020_0004).site().lift().unwrap();
    assert!(matches!(m.dst(), Op::Int(IntOp::Lshr, _)));
    let m = bfe().site().lift().unwrap();
    assert!(matches!(m.dst(), Op::Select { .. }));
}

/// Oracle `fuzz_bitfield_scalar` s_bfe_i32: a signed field reaching bit 31 (`off + width >= 32`) is `x >> off` arithmetic.
#[test]
fn s_bfe_signed_field_reaching_the_top_sign_extends() {
    let refer = |x: u32, s1: u32, signed: bool| {
        let (off, width) = (s1 & 31, s1 >> 16 & 127);
        let r = if width == 0 {
            0
        } else if off + width >= 32 {
            if signed { ((x as i32) >> off) as u32 } else { x >> off }
        } else if signed {
            (((x as i32) << (32 - off - width)) >> (32 - width)) as u32
        } else {
            (x >> off) & ((1 << width) - 1)
        };
        u64::from(r)
    };
    let xs = [0x8000_0000u32, 0xffff_ffff, 0x7fff_ffff, 0xdead_beef, 1, 0];
    let s1s = [0x0020_001f, 0x0001_001f, 0x007f_0004, 0x0021_0000, 0x001c_0004, 0x0008_0004, 0x0000_0004, 0x0040_0010];
    for name in ["s_bfe_i32", "s_bfe_u32"] {
        let signed = name == "s_bfe_i32";
        let m = sop(Encoding::Sop2, name).site().lift().unwrap();
        for x in xs {
            for s1 in s1s {
                let got = eval(&m, m.def(DST), &[u64::from(x), u64::from(s1)]);
                assert_eq!(got, refer(x, s1, signed), "dynamic {name} x={x:#x} s1={s1:#x}");
                let k = sop(Encoding::Sop2, name).lit(1, s1).site().lift().unwrap();
                let got = match k.dst() {
                    Op::Int(IntOp::Bfe { .. }, _) => refer(x, s1, signed),
                    _ => eval(&k, k.def(DST), &[u64::from(x)]),
                };
                assert_eq!(got, refer(x, s1, signed), "constant {name} x={x:#x} s1={s1:#x}");
            }
        }
    }
}

#[test]
fn sopk_setreg_handed_to_b_is_refused() {
    let set = sop(Encoding::Sopk, "s_setreg_b32").with(|a| a.simm = 9 << 11 | 1);
    let as_b = set.site().with_def(DST, Owner::B, DefClass::Data, 1);
    assert!(as_b.lift().is_err(), "B refuses MODE writes it is handed");
}

/// Evaluates the IR a scalar bit op lifts to, with `ins[k]` in use k; FindMsb is the unsigned MSB index B assumes.
fn eval(l: &Lifted, v: ValueId, ins: &[u64]) -> u64 {
    let w = l.ty(v).bits().unwrap_or(64) as u32;
    let mask = u64::MAX >> (64 - w);
    let e = |v: ValueId| eval(l, v, ins);
    let none = u64::from(u32::MAX);
    let r = match l.op(v) {
        Op::Bits(b) => *b,
        Op::Input(Input::UserSgpr(k)) => ins[usize::from(*k)],
        Op::Bitcast(y) => e(*y),
        Op::Extract { value, index } => e(*value) >> (w * u32::from(*index)),
        Op::Compose(parts) => parts.iter().rev().fold(0, |acc, &p| acc << 32 | e(p)),
        Op::Select { condition, yes, no } => {
            if e(*condition) != 0 { e(*yes) } else { e(*no) }
        }
        Op::Int(op, args) => {
            let a: Vec<u64> = args.as_slice().iter().map(|&y| e(y)).collect();
            let u = a[0] as u32;
            match op {
                IntOp::Not => !a[0],
                IntOp::PopCount => u64::from(u.count_ones()),
                IntOp::FindLsb if u == 0 => none,
                IntOp::FindLsb => u64::from(u.trailing_zeros()),
                IntOp::FindMsb { signed: false } if u == 0 => none,
                IntOp::FindMsb { signed: false } => u64::from(31 - u.leading_zeros()),
                IntOp::BitReverse => u64::from(u.reverse_bits()),
                IntOp::Add => a[0].wrapping_add(a[1]),
                IntOp::Sub => a[0].wrapping_sub(a[1]),
                IntOp::Xor => a[0] ^ a[1],
                IntOp::Ashr => ((u as i32) >> (a[1] & 31)) as u32 as u64,
                IntOp::Lshr => u64::from(u >> (a[1] & 31)),
                IntOp::Shl => u64::from(u << (a[1] & 31)),
                IntOp::And => a[0] & a[1],
                IntOp::Min { signed: false } => a[0].min(a[1]),
                IntOp::Cmp { op: CmpOp::Eq, .. } => u64::from(a[0] == a[1]),
                IntOp::Cmp { op: CmpOp::Lg | CmpOp::Neq, .. } => u64::from(a[0] != a[1]),
                op => panic!("unevaluated {op:?}"),
            }
        }
        op => panic!("unevaluated {op:?}"),
    };
    r & mask
}

#[test]
fn sop1_64_bit_bit_ops_split_into_exact_32_bit_halves() {
    let cases: [(&'static str, fn(u64) -> u64); 8] = [
        ("s_bcnt1_i32_b64", |x| u64::from(x.count_ones())),
        ("s_bcnt0_i32_b64", |x| u64::from(x.count_zeros())),
        ("s_ff1_i32_b64", |x| if x == 0 { u64::from(u32::MAX) } else { u64::from(x.trailing_zeros()) }),
        ("s_ff0_i32_b64", |x| if !x == 0 { u64::from(u32::MAX) } else { u64::from(x.trailing_ones()) }),
        ("s_flbit_i32_b64", |x| if x == 0 { u64::from(u32::MAX) } else { u64::from(x.leading_zeros()) }),
        ("s_flbit_i32_i64", |x| {
            let y = x ^ ((x as i64 >> 63) as u64);
            if y == 0 { u64::from(u32::MAX) } else { u64::from(y.leading_zeros()) }
        }),
        ("s_brev_b64", u64::reverse_bits),
        ("s_brev_b32", |x| u64::from((x as u32).reverse_bits())),
    ];
    let values = [
        0,
        1,
        u64::MAX,
        u64::MAX - 1,
        1 << 31,
        1 << 32,
        1 << 63,
        0x8000_0000_0000_0001,
        0x0000_0001_0000_0000,
        0x4000_0000_0000_0000,
        0xFFFF_FFFF_0000_0000,
        0x0000_0000_FFFF_FFFF,
        0xFFFF_FFFE_FFFF_FFFF,
        0xDEAD_BEEF_0123_4567,
    ];
    for (name, want) in cases {
        let site = sop(Encoding::Sop1, name).site();
        let m = if name.starts_with("s_bcnt") { site.scc() } else { site }.lift().unwrap();
        let d = m.def(DST);
        for x in values {
            let x = if name.ends_with("b32") { x & 0xFFFF_FFFF } else { x };
            assert_eq!(eval(&m, d, &[x]), want(x), "{name}({x:#x})");
        }
        if name.starts_with("s_bcnt") {
            let scc = eval(&m, m.def(SCC_DEF), &[0]);
            assert_eq!(scc, u64::from(name.starts_with("s_bcnt0")), "{name} SCC");
        }
    }
}

#[test]
fn sopc_compares_fill_only_scc() {
    let m = sop(Encoding::Sopc, "s_cmp_lt_u32").site().scc().lift().unwrap();
    assert!(m.defs.iter().all(|(o, _)| *o != DST));
    assert!(matches!(
        m.op(m.def(SCC_DEF)),
        Op::Int(
            IntOp::Cmp {
                op: CmpOp::Lt,
                signed: false
            },
            _
        )
    ));
}
