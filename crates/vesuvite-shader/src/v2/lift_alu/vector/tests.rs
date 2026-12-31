use super::super::harness::*;
use super::super::super::ir::*;
use super::super::super::lift_cfg::{DefClass, Implicit, ModeState, Operand, Owner};
use crate::gfx10::Encoding;

fn vop2(name: &'static str) -> Asm {
    Asm::new(Encoding::Vop2, name)
}
fn vop1(name: &'static str) -> Asm {
    Asm::new(Encoding::Vop1, name)
}
fn vop3(name: &'static str) -> Asm {
    Asm::new(Encoding::Vop3, name)
}

#[test]
fn pack_b32_f16_float_inline_constants_are_f16_images() {
    // Witnesses 0381f6babcdd4143/0f19d2e2cce25bd8: `v_pack_b32_f16 v2, v9, 1.0`.
    let l = vop3("v_pack_b32_f16").src(0, 240).src(1, 242).site().lift().unwrap();
    let Op::Compose(halves) = l.op(l.source(l.def(DST))) else {
        panic!("{:?}", l.dst())
    };
    let bits: Vec<_> = halves.iter().map(|&h| l.bits(h)).collect();
    assert_eq!(bits, [Some(0x3800), Some(0x3C00)]);
    let l = vop3("v_pack_b32_f16").src(1, 243).with(|a| a.neg = 2).site().lift().unwrap();
    let Op::Compose(halves) = l.op(l.source(l.def(DST))) else {
        panic!("{:?}", l.dst())
    };
    let Op::Int(IntOp::Xor, args) = l.op(halves[1]) else {
        panic!("{:?}", l.op(halves[1]))
    };
    assert_eq!(l.bits(args.as_slice()[0]), Some(0xBC00), "-1.0 then negated");
}

fn fp_of(l: &Lifted, v: ValueId) -> (FpOp, Vec<ValueId>, FpMode) {
    match l.op(v) {
        Op::Fp(op, args, m) => (*op, args.as_slice().to_vec(), *m),
        other => panic!("not an Fp op: {other:?}"),
    }
}

#[test]
fn mul_legacy_neg_min_normal_times_min_normal_is_neg_zero() {
    for asm in [
        vop2("v_mul_legacy_f32").lit(0, 0x8080_0000),
        vop3("v_mul_legacy_f32").lit(0, 0x8080_0000).src(1, 255),
    ] {
        let asm = asm.with(|a| a.lit = 0x8080_0000);
        let l = if asm.enc == Encoding::Vop2 {
            asm.site().lift().unwrap()
        } else {
            vop3("v_mul_legacy_f32")
                .lit(0, 0x8080_0000)
                .src(1, v(1))
                .site()
                .lift()
                .unwrap()
        };
        let (op, args, m) = fp_of(&l, l.def(DST));
        assert_eq!(op, FpOp::Mul);
        assert!(m.legacy, "legacy multiply keeps the DX9 zero rule");
        assert_eq!(m.rounding, Rounding::NearestEven);
        assert!(m.flush_input && m.flush_output);
        assert_eq!(l.bits(args[0]), Some(0x8080_0000));
        assert_eq!(l.count(|o| matches!(o, Op::Select { .. })), 0, "no zero rewrite");
        assert_eq!(
            l.count(|o| matches!(o, Op::Fp(FpOp::Add, ..) | Op::Bits(0))),
            0,
            "no +0.0 fold"
        );
    }
    let preserve = ModeState::CONSOLE_ENTRY.setreg(1 << 11 | 4 << 6 | 1, 3).unwrap();
    let l = vop2("v_mul_legacy_f32")
        .lit(0, 0x8080_0000)
        .site()
        .mode(preserve)
        .lift()
        .unwrap();
    let (op, args, m) = fp_of(&l, l.def(DST));
    assert_eq!(op, FpOp::Mul);
    assert!(m.legacy && !m.flush_input && !m.flush_output);
    assert_eq!(l.bits(args[0]), Some(0x8080_0000));
    assert_eq!(l.input(args[1]).is_some(), true);
}

#[test]
fn legacy_flag_is_recorded_verbatim_and_legacy_mad_is_fused() {
    let l = vop2("v_mul_legacy_f32").src(0, v(2)).site().lift().unwrap();
    let (_, args, m) = fp_of(&l, l.def(DST));
    assert_eq!((l.input(args[0]), l.input(args[1])), (Some(0), Some(1)), "both register reads of v2");
    assert!(m.legacy, "x * x still records the legacy rule");
    let l = vop3("v_mul_legacy_f32").src(1, v(1)).with(|a| a.neg = 1).site().lift().unwrap();
    assert!(fp_of(&l, l.def(DST)).2.legacy, "x * -x keeps the zero rule");
    let l = vop3("v_mad_legacy_f32").site().lift().unwrap();
    let (op, _, m) = fp_of(&l, l.def(DST));
    assert_eq!(op, FpOp::Fma);
    assert!(m.legacy);
    let l = vop2("v_mac_legacy_f32").site().lift().unwrap();
    let (op, args, m) = fp_of(&l, l.def(DST));
    assert_eq!((op, args.len(), m.legacy), (FpOp::Fma, 3, true));
    let l = vop2("v_mac_f32").site().lift().unwrap();
    assert_eq!(fp_of(&l, l.def(DST)).0, FpOp::Mad);
}

#[test]
fn cmpx_b_fills_only_cmpresult() {
    let l = Asm::new(Encoding::Vopc, "v_cmpx_lt_f32").site().lift().unwrap();
    let cmp = l.def(Operand::Implicit(Implicit::CmpResult));
    let Op::Mask(MaskOp::And, args) = l.op(cmp) else {
        panic!("{:?}", l.op(cmp));
    };
    assert!(matches!(l.op(args.as_slice()[0]), Op::Mask(MaskOp::Ballot, _)));
    assert_eq!(args.as_slice()[1], ValueId(0));
    let exec = l.def(Operand::Implicit(Implicit::Exec));
    assert!(matches!(l.op(exec), Op::Mask(MaskOp::Launch, _)), "A's slot untouched by B");
    let l = vop3("v_cmpx_gt_f32").with(|a| a.dst = 20).site().lift().unwrap();
    assert!(l.defs.iter().all(|(o, _)| *o != DST), "VOP3 vdst is not a definition");
    assert_eq!(l.ty(l.def(Operand::Implicit(Implicit::CmpResult))), Ty::Mask);
}

#[test]
fn vopc_writes_exec_masked_ballot_and_class_takes_a_mask_operand() {
    let l = Asm::new(Encoding::Vopc, "v_cmp_class_f32").site().lift().unwrap();
    let Op::Mask(MaskOp::And, args) = l.dst() else {
        panic!("{:?}", l.dst());
    };
    let Op::Mask(MaskOp::Ballot, b) = l.op(args.as_slice()[0]) else {
        panic!();
    };
    assert!(matches!(l.op(b.as_slice()[0]), Op::Fp(FpOp::Class, ..)));
    let l = vop3("v_cmp_ge_f32").with(|a| a.abs = 1).site().lift().unwrap();
    let fp = l.modes();
    assert_eq!(fp.len(), 1);
    assert!(fp[0].1.absolute[0] && !fp[0].1.absolute[1]);
    let l = Asm::new(Encoding::Vopc, "v_cmp_ne_u64").site().lift().unwrap();
    assert_eq!(
        l.count(|o| matches!(o, Op::Int(IntOp::Cmp { op: CmpOp::Lg, signed: false }, _))),
        1
    );
}

#[test]
fn f227_fp32_lifting_is_identical_across_guest_and_host_widths() {
    let cases = [
        vop3("v_fma_f32").with(|a| a.neg = 0b101),
        vop2("v_mul_legacy_f32"),
        vop3("v_add_f32").with(|a| {
            a.clamp = true;
            a.omod = 3
        }),
        vop1("v_rcp_f32"),
        vop3("v_med3_f32"),
    ];
    for asm in cases {
        let w32 = asm.site().wave(Width::W32).lift().unwrap();
        let w64 = asm.site().wave(Width::W64).lift().unwrap();
        assert_eq!(w32.body(), w64.body(), "{}", asm.name);
    }
    let cmp = Asm::new(Encoding::Vopc, "v_cmp_lt_f32");
    for w in [Width::W32, Width::W64] {
        let l = cmp.site().wave(w).lift().unwrap();
        assert_eq!(l.ty(l.def(DST)), Ty::Mask);
        assert_eq!(l.m.guest, w);
    }
    let data = cmp
        .site()
        .wave(Width::W32)
        .with_def(DST, Owner::B, DefClass::Data, 1)
        .lift()
        .unwrap();
    assert!(matches!(data.dst(), Op::Mask(MaskOp::ToBits, _)));
    assert_eq!(data.ty(data.def(DST)), Ty::U32);
}

#[test]
fn f228_fp64_narrowing_applies_omod_and_flush_to_the_fp32_result() {
    let l = vop3("v_cvt_f32_f64")
        .src(0, v(4))
        .with(|a| a.omod = 3)
        .site()
        .lift()
        .unwrap();
    let Op::Cvt(CvtOp::Float, args, m) = l.dst() else {
        panic!("{:?}", l.dst());
    };
    assert_eq!(l.ty(args.as_slice()[0]), Ty::F64);
    assert_eq!(l.ty(l.def(DST)), Ty::F32);
    assert_eq!((m.precision, m.scale), (Precision::Single, Scale::Half));
    assert!(m.flush_output && !m.flush_input, "FP32 output flush, FP64 input preserve");
    assert_eq!(m.rounding, Rounding::NearestEven);
    assert_eq!(l.count(|o| matches!(o, Op::Fp(..))), 0, "no pre-narrowing scale");
    for (omod, scale) in [(1, Scale::Two), (2, Scale::Four), (0, Scale::One)] {
        let l = vop3("v_cvt_f32_f64").with(|a| a.omod = omod).site().lift().unwrap();
        let Op::Cvt(_, _, m) = l.dst() else { panic!() };
        assert_eq!(m.scale, scale);
    }
    let l = vop3("v_add_f64")
        .src(0, v(4))
        .src(1, 242)
        .with(|a| a.omod = 3)
        .site()
        .lift()
        .unwrap();
    let (op, args, m) = fp_of(&l, l.def(DST));
    assert_eq!((op, m.precision, m.scale), (FpOp::Add, Precision::Double, Scale::One), "enabled f64 output denormals disable OMOD");
    assert!(!m.flush_output);
    assert_eq!(l.bits(args[1]), Some(0x3FF0_0000_0000_0000));
    let lit = vop3("v_add_f64").lit(1, 0x8000_0000).site().lift().unwrap();
    let (_, args, _) = fp_of(&lit, lit.def(DST));
    assert_eq!(lit.bits(args[1]), Some(0x8000_0000_0000_0000), "signed zero literal high dword");
    let rtz = ModeState::CONSOLE_ENTRY.setreg(1 << 11 | 1, 3).unwrap();
    let l = vop1("v_cvt_f32_f64").site().mode(rtz).lift().unwrap();
    let Op::Cvt(_, _, m) = l.dst() else { panic!() };
    assert_eq!(m.rounding, Rounding::Zero, "narrowing rounds in the FP32 mode");
}

#[test]
fn f229_frexp_keeps_inf_and_nan_payload_operands_exact() {
    for bits in [0x7F80_0000u32, 0xFF80_0000, 0x7FA0_0001, 0xFFA0_0001, 0x7FC0_0001, 0xFFC0_1234] {
        let l = vop1("v_frexp_exp_i32_f32").lit(0, bits).site().lift().unwrap();
        let (op, args, m) = fp_of(&l, l.def(DST));
        assert_eq!(op, FpOp::FrexpExp);
        assert_eq!(l.ty(l.def(DST)), Ty::U32);
        assert_eq!(l.bits(args[0]), Some(u64::from(bits)));
        assert_eq!(m.nan, NanPolicy::PreservePayload);
        let l = vop1("v_frexp_mant_f32").lit(0, bits).site().lift().unwrap();
        let (op, args, m) = fp_of(&l, l.def(DST));
        assert_eq!(op, FpOp::FrexpMant);
        assert_eq!(l.ty(l.def(DST)), Ty::F32);
        assert_eq!(l.bits(args[0]), Some(u64::from(bits)));
        assert_eq!(m.nan, NanPolicy::PreservePayload);
    }
    let l = vop3("v_frexp_mant_f32").with(|a| a.neg = 1).site().lift().unwrap();
    assert!(fp_of(&l, l.def(DST)).2.negate[0]);
}

#[test]
fn int_to_float_conversions_carry_omod_and_clamp_but_refuse_integer_source_modifiers() {
    let cvt_mode = |l: &Lifted| {
        l.m.values
            .iter()
            .find_map(|v| match &v.op {
                Op::Cvt(CvtOp::FromInt { .. } | CvtOp::FromByte(_) | CvtOp::FromNibbleOffset, _, m) => Some(*m),
                _ => None,
            })
            .expect("an int-to-float conversion")
    };
    let float_out = [
        "v_cvt_f32_u32",
        "v_cvt_f32_i32",
        "v_cvt_f32_ubyte0",
        "v_cvt_f32_ubyte3",
        "v_cvt_off_f32_i4",
        "v_cvt_f16_u16",
        "v_cvt_f16_i16",
    ];
    for name in float_out {
        // The console entry keeps f16 output denormals, under which hardware ignores OMOD.
        let half = name.contains("_f16_");
        for (omod, scale) in [(1, Scale::Two), (2, Scale::Four), (3, Scale::Half)] {
            let l = vop3(name).with(|a| a.omod = omod).site().lift().unwrap();
            assert_eq!(cvt_mode(&l).scale, if half { Scale::One } else { scale }, "{name} omod {omod}");
        }
        let l = vop3(name).with(|a| a.clamp = true).site().lift().unwrap();
        assert!(cvt_mode(&l).clamp, "{name} clamp");
        assert!(vop3(name).with(|a| a.neg = 1).site().lift().is_err(), "{name} neg");
        assert!(vop3(name).with(|a| a.abs = 1).site().lift().is_err(), "{name} abs");
    }
    for name in ["v_cvt_f64_u32", "v_cvt_f64_i32"] {
        assert!(vop3(name).site().lift().is_ok(), "{name}");
        assert!(vop3(name).with(|a| a.omod = 1).site().lift().is_err(), "{name} omod");
        assert!(vop3(name).with(|a| a.clamp = true).site().lift().is_err(), "{name} clamp");
    }
    let pk = vop3("v_cvt_pk_u16_u32").with(|a| a.omod = 1).site().lift();
    assert!(pk.is_err(), "an integer result takes no OMOD");
}

#[test]
fn f245_clamps_are_explicit_and_unclamped_controls_stay_identity() {
    for (name, clamped) in [("v_exp_f32", true), ("v_exp_f32", false)] {
        let l = vop3(name).with(|a| a.clamp = clamped).site().lift().unwrap();
        let (_, _, m) = fp_of(&l, l.def(DST));
        assert_eq!(m.clamp, clamped);
        assert!(m.dx10_clamp, "NaN clamps to 0 under DX10_CLAMP");
    }
    let nodx = ModeState::CONSOLE_ENTRY.setreg(8 << 6 | 1, 0).unwrap();
    assert!(!nodx.dx10_clamp);
    let l = vop3("v_cvt_f32_f16").with(|a| a.clamp = true).site().mode(nodx).lift().unwrap();
    let Op::Cvt(_, _, m) = l.dst() else { panic!() };
    assert!(m.clamp && !m.dx10_clamp);
    for (name, signed, op) in [
        ("v_add_nc_u32", false, "add"),
        ("v_sub_nc_u32", false, "sub"),
        ("v_add_nc_i32", true, "add"),
        ("v_sub_nc_i32", true, "sub"),
    ] {
        let clamped = vop3(name).with(|a| a.clamp = true).site().lift().unwrap();
        let want_sat = match (op, clamped.dst()) {
            ("add", Op::Int(IntOp::AddSat { signed: s }, _)) => *s == signed,
            ("sub", Op::Int(IntOp::SubSat { signed: s }, _)) => *s == signed,
            _ => false,
        };
        assert!(want_sat, "{name}: {:?}", clamped.dst());
        let plain = vop3(name).site().lift().unwrap();
        assert!(matches!(plain.dst(), Op::Int(IntOp::Add | IntOp::Sub, _)), "{name}");
    }
    let co = vop3("v_add_co_u32").with(|a| a.clamp = true).site().lift().unwrap();
    let Op::Select { condition, yes, .. } = co.dst() else {
        panic!("{:?}", co.dst());
    };
    assert!(matches!(co.op(*condition), Op::Int(IntOp::CarryOut, _)));
    assert_eq!(co.bits(*yes), Some(u64::from(u32::MAX)));
    let sub = vop3("v_sub_co_u32").with(|a| a.clamp = true).site().lift().unwrap();
    let Op::Select { yes, .. } = sub.dst() else { panic!() };
    assert_eq!(sub.bits(*yes), Some(0));
}

#[test]
fn f267_every_fp_op_and_conversion_carries_the_site_mode() {
    let keep_in = ModeState::CONSOLE_ENTRY.setreg(1 << 11 | 4 << 6 | 1, 1).unwrap();
    let f16_flush = ModeState::CONSOLE_ENTRY.setreg(1 << 11 | 6 << 6 | 1, 0).unwrap();
    let cases = [
        vop3("v_fma_f32"),
        vop1("v_cvt_f32_f16"),
        vop1("v_cvt_f16_f32"),
        vop1("v_cvt_f32_u32"),
        vop1("v_cvt_i32_f32"),
        vop3("v_div_fmas_f32"),
        vop2("v_mul_legacy_f32"),
        Asm::new(Encoding::Vopc, "v_cmp_lt_f32"),
    ];
    for asm in cases {
        for (mode, f32_in, f16_in) in [
            (ModeState::CONSOLE_ENTRY, true, false),
            (keep_in, false, false),
            (f16_flush, true, true),
        ] {
            let l = asm.site().mode(mode).lift().unwrap();
            let modes = l.modes();
            assert!(!modes.is_empty(), "{}", asm.name);
            for (v, m) in modes {
                let source = match l.op(v) {
                    Op::Cvt(_, a, _) => Some(l.ty(a.as_slice()[0])),
                    _ => None,
                };
                let want_in = match source {
                    _ if asm.name == "v_div_fmas_f32" => false,
                    Some(Ty::F16) => f16_in,
                    Some(Ty::F32) => f32_in,
                    _ if m.precision == Precision::Half => f16_in,
                    _ => f32_in,
                };
                assert_eq!(m.flush_input, want_in, "{} {:?}", asm.name, l.op(v));
                let out_flush = if m.precision == Precision::Single { true } else { f16_in };
                assert_eq!(m.flush_output, out_flush, "{} {:?}", asm.name, l.op(v));
                assert_eq!((m.ieee, m.dx10_clamp), (mode.ieee, mode.dx10_clamp));
            }
        }
    }
}

#[test]
fn sdwa_selects_sources_and_places_the_destination() {
    let l = vop2("v_add_nc_u32").sdwa(6, 0, [6, 5], 0).site().lift().unwrap();
    let Op::Int(IntOp::Add, args) = l.dst() else {
        panic!("{:?}", l.dst());
    };
    let Op::Int(IntOp::Bfe { signed: false }, b) = l.op(args.as_slice()[1]) else {
        panic!("{:?}", l.op(args.as_slice()[1]));
    };
    assert_eq!((l.bits(b.as_slice()[1]), l.bits(b.as_slice()[2])), (Some(16), Some(16)));
    let l = vop2("v_mul_i32_i24").sdwa(6, 0, [1, 6], 1).site().lift().unwrap();
    assert_eq!(l.count(|o| matches!(o, Op::Int(IntOp::Bfe { signed: true }, _))), 1);
    let l = vop1("v_cvt_u32_f32").sdwa(4, 2, [6, 6], 0).site().lift().unwrap();
    let Op::Int(IntOp::Or, args) = l.dst() else {
        panic!("{:?}", l.dst());
    };
    let Op::Int(IntOp::And, kept) = l.op(args.as_slice()[0]) else {
        panic!()
    };
    assert_eq!(l.bits(kept.as_slice()[1]), Some(0xFFFF_0000));
    let l = vop1("v_cvt_f16_f32").sdwa(5, 0, [6, 6], 0).site().lift().unwrap();
    assert!(matches!(l.dst(), Op::Int(IntOp::Shl, _)), "{:?}", l.dst());
    let l = vop2("v_lshrrev_b32").sdwa(0, 1, [6, 6], 0).site().lift().unwrap();
    assert!(matches!(l.dst(), Op::Int(IntOp::Ashr, _)), "{:?}", l.dst());
    let l = vop2("v_mul_f16").sdwa(6, 0, [5, 4], 0).site().lift().unwrap();
    let Op::Compose(parts) = l.op(l.source(l.def(DST))) else {
        panic!("{:?}", l.dst());
    };
    assert_eq!(parts.len(), 2);
    assert!(vop2("v_add_f16").sdwa(6, 0, [1, 6], 0).site().lift().is_err());
}

#[test]
fn half_results_keep_the_other_half() {
    let l = vop2("v_add_f16").site().lift().unwrap();
    let Op::Compose(parts) = l.dst() else {
        panic!("{:?}", l.dst());
    };
    assert!(matches!(l.op(parts[0]), Op::Fp(FpOp::Add, ..)));
    assert!(matches!(l.op(parts[1]), Op::Extract { index: 1, .. }));
    let l = vop3("v_fma_f16").with(|a| a.opsel = 0b1001).site().lift().unwrap();
    let Op::Compose(parts) = l.dst() else { panic!() };
    assert!(matches!(l.op(parts[0]), Op::Extract { index: 0, .. }));
    let (_, args, _) = fp_of(&l, parts[1]);
    assert!(matches!(l.op(args[0]), Op::Extract { index: 1, .. }));
    assert!(matches!(l.op(args[1]), Op::Extract { index: 0, .. }));
}

#[test]
fn dpp16_quad_perm_with_fi_and_bc_is_a_pure_permute() {
    let l = vop1("v_mov_b32").dpp16(0x1B, 0xF, 0xF, true, true).site().lift().unwrap();
    let Op::Bitcast(x) = l.dst() else {
        panic!("{:?}", l.dst());
    };
    let Op::Lane(LaneOp::Dpp { ctrl, row_mask, bank_mask, bound_ctrl, fetch_inactive }, _) = l.op(*x) else {
        panic!("{:?}", l.op(*x));
    };
    assert_eq!(*ctrl, DppCtrl::Quad(QuadPerm([3, 2, 1, 0])));
    assert_eq!((*row_mask, *bank_mask, *bound_ctrl, *fetch_inactive), (0xF, 0xF, true, true));
    assert_eq!(l.count(|o| matches!(o, Op::Select { .. })), 0);
}

#[test]
fn dpp16_without_fi_or_bc_gates_the_write_on_source_activity() {
    let l = vop2("v_add_nc_u32").dpp16(0x111, 0xF, 0xF, false, false).site().lift().unwrap();
    let Op::Select { condition, yes, no } = l.dst() else {
        panic!("{:?}", l.dst());
    };
    assert!(matches!(l.op(*yes), Op::Int(IntOp::Add, _)));
    assert_eq!(l.input(*no).is_some(), true, "old destination kept");
    let Op::Int(IntOp::Cmp { op: CmpOp::Lg, .. }, c) = l.op(*condition) else {
        panic!("{:?}", l.op(*condition));
    };
    assert!(matches!(
        l.op(c.as_slice()[0]),
        Op::Lane(LaneOp::Dpp { ctrl: DppCtrl::RowShr(1), .. }, _)
    ));
    let bc = vop2("v_add_nc_u32").dpp16(0x111, 0xF, 0xF, true, false).site().lift().unwrap();
    assert!(matches!(bc.dst(), Op::Int(IntOp::Add, _)), "bound_ctrl writes zero-filled sources");
    assert_eq!(bc.count(|o| matches!(o, Op::Select { .. })), 1, "inactive sources read zero");
    let masked = vop2("v_or_b32").dpp16(0x140, 0x5, 0xF, true, true).site().lift().unwrap();
    assert!(matches!(masked.dst(), Op::Select { .. }), "row mask gates the write");
    assert!(vop1("v_mov_b32").dpp16(0x130, 0xF, 0xF, true, true).site().lift().is_err());
}

#[test]
fn dpp8_is_a_lanes8_dpp_read() {
    for fi in [false, true] {
        let l = vop2("v_or_b32").dpp8([1, 0, 3, 2, 5, 4, 7, 6], fi).site().lift().unwrap();
        let Op::Int(IntOp::Or, args) = l.dst() else {
            panic!("{:?}", l.dst());
        };
        let Op::Lane(LaneOp::Dpp { ctrl, row_mask, bank_mask, bound_ctrl, fetch_inactive }, b) = l.op(args.as_slice()[0]) else {
            panic!("{:?}", l.op(args.as_slice()[0]));
        };
        assert_eq!(*ctrl, DppCtrl::Lanes8([1, 0, 3, 2, 5, 4, 7, 6]));
        assert_eq!((*row_mask, *bank_mask, *bound_ctrl, *fetch_inactive), (0xF, 0xF, true, true));
        assert_eq!(l.count(|o| matches!(o, Op::Lane(LaneOp::Bpermute, _))), 0, "no lane-address gather");
        let src = l.op(b.as_slice()[0]);
        match fi {
            false => {
                let Op::Select { condition, no, .. } = src else { panic!("FI=0 gates the source: {src:?}") };
                assert!(matches!(l.op(*condition), Op::Mask(MaskOp::LaneBit, _)), "gated on the source's EXEC bit");
                assert_eq!(l.bits(*no), Some(0), "FI=0 reads zero from inactive lanes");
            }
            true => assert!(!matches!(src, Op::Select { .. }), "FI=1 reads the raw source, inactive lanes included: {src:?}"),
        }
    }
}

#[test]
fn lane_reads_writes_and_mbcnt() {
    let l = vop1("v_readfirstlane_b32").site().lift().unwrap();
    let Op::Lane(LaneOp::Read, args) = l.dst() else {
        panic!("{:?}", l.dst());
    };
    let Op::Select { condition, yes, no } = l.op(args.as_slice()[1]) else {
        panic!()
    };
    assert!(matches!(l.op(*condition), Op::Mask(MaskOp::Any, _)));
    assert!(matches!(l.op(*yes), Op::Mask(MaskOp::FindLsb, _)));
    assert_eq!(l.bits(*no), Some(0));
    let l = vop3("v_writelane_b32").src(0, 5).src(1, 6).site().lift().unwrap();
    assert!(matches!(l.dst(), Op::Lane(LaneOp::Write, _)));
    for (w, high, mbcnt) in [(Width::W64, false, true), (Width::W64, true, true), (Width::W32, true, false)] {
        let name = if high { "v_mbcnt_hi_u32_b32" } else { "v_mbcnt_lo_u32_b32" };
        let l = vop3(name).src(0, 193).src(1, 128).site().wave(w).lift().unwrap();
        assert_eq!(matches!(l.dst(), Op::Mask(MaskOp::Mbcnt { .. }, _)), mbcnt, "{name} {w:?}");
    }
    let l = vop3("v_permlanex16_b32").src(1, 5).src(2, 6).site().lift().unwrap();
    assert!(matches!(l.dst(), Op::Select { .. }), "FI=0, BC=0 gates on source activity");
    let l = vop3("v_permlanex16_b32").src(1, 5).src(2, 6).with(|a| a.opsel = 1).site().lift().unwrap();
    assert!(matches!(l.dst(), Op::Lane(LaneOp::Permlane16 { cross: true, .. }, _)));
}

#[test]
fn carry_chains_and_cndmask_read_lane_masks() {
    let l = vop2("v_add_co_ci_u32")
        .site()
        .use_ty(Operand::Src(2), Ty::Mask)
        .lift()
        .unwrap();
    assert!(matches!(l.dst(), Op::Int(IntOp::AddCarry, _)));
    assert_eq!(l.ty(l.def(Operand::Carry)), Ty::Mask);
    let l = vop3("v_cndmask_b32")
        .src(2, 6)
        .with(|a| a.neg = 0b11)
        .site()
        .use_ty(Operand::Src(2), Ty::Mask)
        .lift()
        .unwrap();
    let Op::Select { condition, yes, no } = l.dst() else { panic!() };
    assert!(matches!(l.op(*condition), Op::Mask(MaskOp::LaneBit, _)));
    assert!(matches!(l.op(*yes), Op::Int(IntOp::Xor, _)));
    assert!(matches!(l.op(*no), Op::Int(IntOp::Xor, _)));
}

#[test]
fn a_literal_lane_mask_zero_extends_and_an_inline_minus_one_covers_the_wave() {
    let condition = |asm: Asm, w: Width| {
        let l = asm.site().wave(w).lift().unwrap();
        let Op::Select { condition, .. } = l.dst() else { panic!("{:?}", l.dst()) };
        let Op::Mask(MaskOp::LaneBit, mask) = l.op(*condition) else { panic!("{:?}", l.op(*condition)) };
        l.bits(mask.as_slice()[0])
    };
    let literal = || vop3("v_cndmask_b32").lit(2, 0x8000_0000);
    let ones = || vop3("v_cndmask_b32").src(2, 193);
    assert_eq!(condition(literal(), Width::W64), Some(0x8000_0000), "lanes 32..63 are off");
    assert_eq!(condition(literal(), Width::W32), Some(0x8000_0000));
    assert_eq!(condition(ones(), Width::W64), Some(u64::MAX));
    assert_eq!(condition(ones(), Width::W32), Some(u64::from(u32::MAX)));
}

#[test]
fn integer_ops_refuse_float_modifiers() {
    assert!(vop3("v_mul_lo_u32").with(|a| a.neg = 1).site().lift().is_err());
    assert!(vop1("v_cvt_f32_u32").with(|a| a.neg = 1).sdwa(6, 0, [6, 6], 0).site().lift().is_err());
}
