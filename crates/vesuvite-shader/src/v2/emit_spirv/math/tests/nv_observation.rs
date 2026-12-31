use super::super::super::helpers::fixture::plan_float;
use super::build::Build;
use super::*;

const NV: FloatContract = FloatContract::NvObservation;

fn build_chain(scale: Scale, exp2_flushes: bool) -> Module {
    let mut b = Build::cs(Width::W32, [32, 1, 1]);
    let k = load_f32(&mut b, 0x1000);
    let a = b.value(0, Ty::F32, Op::Fp(FpOp::Exp2, Args::new(&[k]), mode(exp2_flushes, exp2_flushes)));
    let mut omod = mode(true, true);
    omod.scale = scale;
    let s = b.value(0, Ty::F32, Op::Fp(FpOp::Add, Args::new(&[a, a]), omod));
    let p = b.value(0, Ty::F32, Op::Fp(FpOp::Mul, Args::new(&[s, k]), mode(true, true)));
    store_f32(&mut b, 0x2000, p);
    b.m.verify().unwrap();
    b.m
}

#[test]
fn nv_entry_body_emits_no_f32_flush() {
    let exact = compile_module(
        build_chain(Scale::One, false),
        EmitCfg { fp32: EntryFp32Mode::Unconstrained, float: FloatContract::Exact, native_half: false, radv: false, disable_opt: false },
    )
    .unwrap();
    assert!(!has_float64(&exact));
    assert!(has_ftz_in_words(&exact), "Exact flushes guest-FTZ sites");

    for scale in [Scale::One, Scale::Two] {
        let nv_ftz = compile_module(
            build_chain(scale, true),
            EmitCfg { fp32: EntryFp32Mode::FlushToZero, float: NV, native_half: false, radv: false, disable_opt: false },
        )
        .unwrap();
        assert!(!has_float64(&nv_ftz));
        assert!(!has_ftz_in_words(&nv_ftz), "HW FTZ32 NV ({scale:?}) needs no software FTZ");
    }

    let nv_preserve = compile_module(
        build_chain(Scale::One, false),
        EmitCfg { fp32: EntryFp32Mode::Preserve, float: NV, native_half: false, radv: false, disable_opt: false },
    )
    .unwrap();
    assert!(has_ftz_in_words(&nv_preserve), "Preserve NV keeps explicit FTZ on guest-FTZ sites");
}

#[test]
fn nv_min_max_is_native_and_both_contracts_order_the_zeros() {
    use crate::v2::ir::CmpOp;
    let build = || {
        let mut b = Build::cs(Width::W32, [32, 1, 1]);
        let a = load_f32(&mut b, 0x1000);
        let c = load_f32(&mut b, 0x1004);
        let m = b.value(0, Ty::F32, Op::Fp(FpOp::Max, Args::new(&[a, c]), mode(false, false)));
        store_f32(&mut b, 0x2000, m);
        b.m.verify().unwrap();
        b.m
    };
    let build_zsu = || {
        let mut b = Build::cs(Width::W32, [32, 1, 1]);
        let a = load_f32(&mut b, 0x1000);
        let c = load_f32(&mut b, 0x1004);
        let m = b.value(0, Ty::F32, Op::Fp(FpOp::Max, Args::new(&[a, c]), mode(false, false)));
        let one = b.value(0, Ty::F32, Op::Bits(u64::from(1.0f32.to_bits())));
        let gt = b.value(0, Ty::BOOL, Op::Fp(FpOp::Cmp(CmpOp::Gt), Args::new(&[m, one]), mode(false, false)));
        let u1 = b.value(0, Ty::U32, Op::Bits(1));
        let u0 = b.value(0, Ty::U32, Op::Bits(0));
        let out = b.value(0, Ty::U32, Op::Select { condition: gt, yes: u1, no: u0 });
        store_u32(&mut b, 0x2000, out);
        b.m.verify().unwrap();
        b.m
    };
    // Zero-sign unobserved NV Max lowers to bare FpOp::Max without signed-zero tiebreak in verified IR.
    let nv_zsu_plan = certify_module(
        build_zsu(),
        EmitCfg { fp32: EntryFp32Mode::Unconstrained, float: NV, native_half: false, radv: false, disable_opt: false },
    )
    .unwrap();
    nv_zsu_plan.host().verify().unwrap();
    assert!(
        nv_zsu_plan.module().values.iter().any(|v| matches!(v.op, Op::Fp(FpOp::Max, _, _))),
        "NV Max with zsu keeps native FpOp::Max in verified IR"
    );
    assert!(
        !nv_zsu_plan.module().values.iter().any(|v| matches!(v.op, Op::Fp(FpOp::Cmp(CmpOp::Eq), _, _))),
        "NV Max with zsu omits signed-zero equality tiebreak in verified IR"
    );
    let (nv_zsu, _) = compile_plan_helpers(&nv_zsu_plan).unwrap();
    assert_eq!(fp_cutover::eval_spv(&nv_zsu, &[0x8000_0000, 0x0000_0000]), 0);
    assert_eq!(fp_cutover::eval_spv(&nv_zsu, &[2.0f32.to_bits(), 0x8000_0000]), 1);
    assert_eq!(fp_cutover::eval_spv(&nv_zsu, &[f32::NAN.to_bits(), 2.0f32.to_bits()]), 1);
    assert_eq!(fp_cutover::eval_spv(&nv_zsu, &[2.0f32.to_bits(), f32::NAN.to_bits()]), 1);

    // The card's own maximum takes +0 of two zeros, also where the sign is stored.
    let nv_obs = compile_module(
        build(),
        EmitCfg { fp32: EntryFp32Mode::Unconstrained, float: NV, native_half: false, radv: false, disable_opt: false },
    )
    .unwrap();
    assert_eq!(
        fp_cutover::eval_spv(&nv_obs, &[0x8000_0000, 0x0000_0000]),
        0x0000_0000,
        "NV observed max(-0.0, +0.0) = +0.0"
    );
    assert_eq!(
        fp_cutover::eval_spv(&nv_obs, &[0x0000_0000, 0x8000_0000]),
        0x0000_0000,
        "NV observed max(+0.0, -0.0) = +0.0"
    );

    let exact = compile_module(
        build(),
        EmitCfg { fp32: EntryFp32Mode::Unconstrained, float: FloatContract::Exact, native_half: false, radv: false, disable_opt: false },
    )
    .unwrap();
    assert_eq!(
        fp_cutover::eval_spv(&exact, &[0x8000_0000, 0x0000_0000]),
        0x0000_0000,
        "Exact max(-0.0, +0.0) = +0.0"
    );
    assert_eq!(
        fp_cutover::eval_spv(&exact, &[0x0000_0000, 0x8000_0000]),
        0x0000_0000,
        "Exact max(+0.0, -0.0) = +0.0"
    );
}

#[test]
fn native_f16_class_reads_the_mask_as_bits_under_both_contracts() {
    for float in [NV, FloatContract::Exact] {
        let mut b = Build::cs(Width::W32, [32, 1, 1]);
        let x = load_f16(&mut b, 0x1000);
        let k = load_u32(&mut b, 0x1004);
        let mut m = mode(true, true);
        m.precision = Precision::Half;
        m.negate[0] = true;
        let hit = b.value(0, Ty::BOOL, Op::Fp(FpOp::Class, Args::new(&[x, k]), m));
        let one = b.value(0, Ty::U32, Op::Bits(1));
        let zero = b.value(0, Ty::U32, Op::Bits(0));
        let out = b.value(0, Ty::U32, Op::Select { condition: hit, yes: one, no: zero });
        store_u32(&mut b, 0x2000, out);
        b.m.verify().unwrap();
        let words = compile_module(
            b.m,
            EmitCfg { fp32: EntryFp32Mode::Unconstrained, float, native_half: true, radv: false, disable_opt: false },
        )
        .unwrap_or_else(|e| panic!("{float:?}: {e:?}"));
        assert_eq!(count_op(&words, op::F_CONVERT), 0, "{float:?}: no FConvert of the operand or u32 mask");
        assert!(!has_float64(&words), "{float:?}");
        // Negating +denorm (0x0001) gives -denorm (class bit 4 = 0x10) without flushing.
        assert_eq!(fp_cutover::eval_spv(&words, &[0x0001, 0x10]), 1, "{float:?}: -denorm classified");
    }
}

#[test]
fn const_mask_class32_bypasses_helper_under_both_contracts() {
    let masks: [u32; 19] = [
        0x000, 0x3ff, 0x001, 0x002, 0x003, 0x3fc, 0x004, 0x200, 0x204, 0x1fb, 0x207, 0x1f8, 0x020, 0x040,
        0x060, 0x39f, 0x0f0, 0x090, 0x108,
    ];
    for float in [FloatContract::Exact, NV] {
        for mask in masks {
            let mut b = Build::cs(Width::W32, [32, 1, 1]);
            let x = load_f32(&mut b, 0x1000);
            let k = b.value(0, Ty::U32, Op::Bits(u64::from(mask)));
            let hit = b.value(0, Ty::BOOL, Op::Fp(FpOp::Class, Args::new(&[x, k]), mode(true, true)));
            let one = b.value(0, Ty::U32, Op::Bits(1));
            let zero = b.value(0, Ty::U32, Op::Bits(0));
            let out = b.value(0, Ty::U32, Op::Select { condition: hit, yes: one, no: zero });
            store_u32(&mut b, 0x2000, out);
            b.m.verify().unwrap();
            let (words, helpers) = compile_module_helpers(
                b.m,
                EmitCfg { fp32: EntryFp32Mode::Unconstrained, float, native_half: false, radv: false, disable_opt: false },
            )
            .unwrap();
            assert!(!helpers.contains(&HelperKey::Class32), "{float:?} mask={mask:#x}: no Class32 helper");
            assert_eq!(
                fp_cutover::eval_spv(&words, &[1.0f32.to_bits()]),
                u32::from(mask & 0x100 != 0),
                "{float:?} mask={mask:#x}: +normal"
            );
            assert_eq!(
                fp_cutover::eval_spv(&words, &[(-0.0f32).to_bits()]),
                u32::from(mask & 0x020 != 0),
                "{float:?} mask={mask:#x}: -0.0"
            );
        }
        let mut b = Build::cs(Width::W32, [32, 1, 1]);
        let x = load_f32(&mut b, 0x1000);
        let dyn_mask = load_u32(&mut b, 0x1004);
        let hit = b.value(0, Ty::BOOL, Op::Fp(FpOp::Class, Args::new(&[x, dyn_mask]), mode(true, true)));
        let one = b.value(0, Ty::U32, Op::Bits(1));
        let zero = b.value(0, Ty::U32, Op::Bits(0));
        let out = b.value(0, Ty::U32, Op::Select { condition: hit, yes: one, no: zero });
        store_u32(&mut b, 0x2000, out);
        b.m.verify().unwrap();
        let (words, helpers) = compile_module_helpers(
            b.m,
            EmitCfg { fp32: EntryFp32Mode::Unconstrained, float, native_half: false, radv: false, disable_opt: false },
        )
        .unwrap();
        assert!(helpers.contains(&HelperKey::Class32), "{float:?}: dynamic mask uses Class32 helper");
        assert_eq!(fp_cutover::eval_spv(&words, &[1.0f32.to_bits(), 0x100]), 1, "{float:?}: dynamic +normal");
        assert_eq!(fp_cutover::eval_spv(&words, &[1.0f32.to_bits(), 0x020]), 0, "{float:?}: dynamic non-match");
    }
}

#[test]
fn const_selector_perm_bypasses_helper_under_both_contracts() {
    let selectors = [
        0x0302_0100, 0x0706_0504, 0x0504_0100, 0x0001_0203, 0x0808_0100, 0x0b0a_0908, 0x0c0c_0c0c,
        0x0f0e_0d0c, 0xff10_0c04,
    ];
    for float in [FloatContract::Exact, NV] {
        let p = plan_float(EntryFp32Mode::Unconstrained, float, false);
        for sel in selectors {
            let mut c = ctx(&p);
            let u = c.s.u32();
            let a = opaque_f32(&mut c, 1.0);
            let b = opaque_f32(&mut c, 2.0);
            let (x, y, s) = (c.o(op::BITCAST, u, &[a]), c.o(op::BITCAST, u, &[b]), c.uc(sel));
            c.int(IntOp::Perm, &[(x, Ty::U32), (y, Ty::U32), (s, Ty::U32)], Ty::U32).unwrap();
            assert!(!c.helpers.map_has(HelperKey::Int(IntOp::Perm)), "{float:?} sel={sel:#010x}");
        }
        let mut c = ctx(&p);
        let u = c.s.u32();
        let a = opaque_f32(&mut c, 1.0);
        let x = c.o(op::BITCAST, u, &[a]);
        c.int(IntOp::Perm, &[(x, Ty::U32), (x, Ty::U32), (x, Ty::U32)], Ty::U32).unwrap();
        assert!(c.helpers.map_has(HelperKey::Int(IntOp::Perm)), "{float:?}: dynamic selector uses helper");
    }
}

#[test]
fn const_selector_perm_in_lane_pairs_keeps_distinct_roots_for_emission_trace() {
    use crate::v2::contracts::{WaveLowering, WaveModel, WavePlan};
    use crate::v2::emit_spirv::Emitter;
    use crate::v2::ir::{IntOp, LaneOp, Op, SysValue, Ty, Width};
    use crate::v2::wave::{Wave, build::*};
    for sel in [0x1357_9bdfu32, 0x0c0c_0c0c, 0x0302_0100, 0x0706_0504] {
        let mut b = Build::cs(Width::W64, [64, 1, 1]);
        let lane = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
        let k63 = b.value(0, Ty::U32, Op::Bits(63));
        let cross = b.value(0, Ty::U32, Op::Lane(LaneOp::Read, args(&[lane, k63])));
        let k = b.value(0, Ty::U32, Op::Bits(u64::from(sel)));
        let p = b.value(0, Ty::U32, Op::Int(IntOp::Perm, args(&[lane, cross, k])));
        let two = b.value(0, Ty::U32, Op::Bits(2));
        let slot = b.value(0, Ty::U32, Op::Int(IntOp::Shl, args(&[lane, two])));
        b.effect(0, |after| lds_store(after, slot, p));
        b.m.lds_bytes = 256;
        b.m.verify().unwrap();
        let mut opts = options(caps(Width::W32, true));
        opts.pair_lanes = true;
        let plan = WavePlan::seal(Wave.lower(b.m, opts).unwrap());
        assert_eq!(plan.execution().model, WaveModel::LanePairs, "sel={sel:#010x}");
        let encoded = plan.emit(&Emitter).unwrap_or_else(|e| panic!("sel={sel:#010x}: {e:?}"));
        if crate::spirv_val::is_available_for("vulkan1.3") {
            crate::spirv_val::validate_words(&encoded.view().words, "vulkan1.3").unwrap();
        }
    }
}

#[test]
fn pure_exec_skip_certifies_subgroup_any_provenance_and_emits_valid_spirv() {
    use crate::v2::cfg::{BlockId, StructuredNode};
    use crate::v2::contracts::{CertifiedRoute, ComputeLimits, SpirvEmitter, TargetCaps, WaveModel, WavePlan};
    use crate::v2::emit_spirv::Emitter;
    use crate::v2::ir::{ExecMask, HostOp, IntOp, LaneOp, MaskOp, Op, SysValue, Ty, ValueId, Width};
    use crate::v2::wave::build::*;
    use crate::v2::wave::exchange::Exchange;

    let target = TargetCaps {
        compute: ComputeLimits::stage_limits(true, 32768, 1024, 1024, false, 16384, 128, 128),
        ..caps(Width::W32, true)
    };
    let build_fixture = |trampoline: bool, with_effect: bool, use_host: bool| {
        let mut b = Build::cs(Width::W64, [128, 1, 1]);
        let lid = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
        let c10 = b.value(0, Ty::U32, Op::Bits(10));
        let lt = b.value(0, Ty::BOOL, cmp_lt(lid, c10));
        let mask = b.value(0, Ty::Mask, Op::Mask(MaskOp::Ballot, args(&[lt])));
        let e = b.value(0, Ty::Mask, Op::Mask(MaskOp::And, args(&[ValueId(0), mask])));
        let any_op = if use_host {
            Op::Host(HostOp::SubgroupAny { exec: e })
        } else {
            Op::Mask(MaskOp::Any, args(&[e]))
        };
        let any = b.value(0, Ty::BOOL, any_op);
        let taken = b.block();
        let skip = trampoline.then(|| b.block());
        let merge = b.block();
        b.m.blocks[taken].exec = ExecMask(e);
        if let Some(s) = skip {
            b.m.blocks[s].exec = ExecMask(e);
            b.branch(0, any, taken, s);
            b.effect_phi(s);
            b.jump(s, merge);
        } else {
            b.branch(0, any, taken, merge);
        }
        b.effect_phi(taken);
        let updated = if with_effect {
            let two = b.value(taken, Ty::U32, Op::Bits(2));
            let addr = b.value(taken, Ty::U32, Op::Int(IntOp::Shl, args(&[lid, two])));
            let one = b.value(taken, Ty::U32, Op::Bits(1));
            let inc = b.value(taken, Ty::U32, Op::Int(IntOp::Add, args(&[lid, one])));
            let lb = b.value(taken, Ty::BOOL, Op::Mask(MaskOp::LaneBit, args(&[e])));
            let updated = b.value(taken, Ty::U32, Op::Select { condition: lb, yes: inc, no: lid });
            b.effect(taken, |a| {
                let Op::Mem(mut m) = lds_store(a, addr, updated) else { unreachable!() };
                m.lanes = ExecMask(e);
                Op::Mem(m)
            });
            updated
        } else {
            lid
        };
        b.jump(taken, merge);
        b.effect_phi(merge);
        let joined = b.phi(merge, Ty::U32);
        let skip_from = skip.unwrap_or(0);
        b.set_phi(
            joined,
            vec![(edge_id(taken, 0), updated), (edge_id(skip_from, if trampoline { 0 } else { 1 }), lid)],
        );
        let two_m = b.value(merge, Ty::U32, Op::Bits(2));
        let addr_m = b.value(merge, Ty::U32, Op::Int(IntOp::Shl, args(&[lid, two_m])));
        let rl = b.value(merge, Ty::U32, Op::Lane(LaneOp::ReadFirst, args(&[joined])));
        b.effect(merge, |a| lds_store(a, addr_m, rl));
        b.m.lds_bytes = 512;
        b.m.regions = vec![
            StructuredNode::If {
                header: BlockId(0),
                yes: vec![StructuredNode::Block(BlockId(taken))],
                no: skip.map_or_else(Vec::new, |s| vec![StructuredNode::Block(BlockId(s))]),
                merge: BlockId(merge),
            },
            StructuredNode::Return(BlockId(merge)),
        ];
        b.close_effect_phis();
        b.m.verify().unwrap();
        (b.m, any)
    };

    for with_effect in [true, false] {
        for trampoline in [false, true] {
            let (guest_m, guest_any) = build_fixture(trampoline, with_effect, false);
            let (host_m, _) = build_fixture(trampoline, with_effect, true);
            assert!(!guest_m.has_host_ops());
            assert!(host_m.has_host_ops());
            assert!(CertifiedRoute::certify_selected(host_m, options(target)).is_err());

            let host_plan = WavePlan::seal(CertifiedRoute::certify_selected(guest_m, options(target)).unwrap());
            assert_eq!(host_plan.execution().model, WaveModel::SplitExchange);
            assert_eq!(
                host_plan.route().exchange.as_ref().unwrap().site(guest_any).unwrap().exchange,
                Exchange::SubgroupAny
            );
            host_plan.host().verify().unwrap();
            assert!(!host_plan.guest().has_host_ops());
            assert!(host_plan.host().lowering_meta.predicates_lowered);
            assert!(
                !host_plan
                    .module()
                    .values
                    .iter()
                    .any(|v| matches!(v.op, Op::Mask(MaskOp::LaneBit, _)))
            );
            assert_eq!(
                host_plan
                    .module()
                    .values
                    .iter()
                    .any(|v| matches!(&v.op, Op::Mem(a) if a.guard.is_some())),
                with_effect
            );
            let host_enc = Emitter.encode(&host_plan).unwrap();
            host_plan.check_emission(&host_enc).unwrap();
            if crate::spirv_val::is_available_for("vulkan1.3") {
                crate::spirv_val::validate_words(&host_enc.words, "vulkan1.3").unwrap();
            }

            let guest_plan = host_plan.into_unlowered_for_test();
            assert!(!guest_plan.module().has_host_ops());
            assert!(!guest_plan.host().lowering_meta.predicates_lowered);
            assert_eq!(
                guest_plan
                    .module()
                    .values
                    .iter()
                    .any(|v| matches!(v.op, Op::Mask(MaskOp::LaneBit, _))),
                with_effect
            );
            assert!(
                Emitter.encode(&guest_plan).is_err(),
                "with_effect={with_effect} trampoline={trampoline}: unlowered split exchange must fail closed"
            );
        }
    }
}

#[test]
fn host_subgroup_ballot_elect_and_find_msb_emit_exact_spirv() {
    use crate::v2::contracts::{ComputeLimits, TargetCaps, WaveLowering, WavePlan};
    use crate::v2::emit_spirv::Ctx;
    use crate::v2::ir::{HostOp, IntOp, LaneOp, Op, SysValue, Ty, Width};
    use crate::v2::wave::Wave;
    use crate::v2::wave::build::*;

    let target = TargetCaps {
        compute: ComputeLimits::stage_limits(true, 32768, 1024, 1024, false, 16384, 128, 128),
        ..caps(Width::W32, true)
    };
    let mut b = Build::cs(Width::W64, [64, 1, 1]);
    let lane = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let first = b.value(0, Ty::U32, Op::Lane(LaneOp::ReadFirst, args(&[lane])));
    let two = b.value(0, Ty::U32, Op::Bits(2));
    let addr = b.value(0, Ty::U32, Op::Int(IntOp::Shl, args(&[lane, two])));
    b.effect(0, |a| lds_store(a, addr, first));
    b.m.lds_bytes = 256;
    b.m.verify().unwrap();

    let plan = WavePlan::seal(Wave.lower(b.m, options(target)).unwrap());
    let mut ctx = Ctx::new(&plan).unwrap();
    let elect_v = crate::v2::ir::ValueId(2);
    let ballot_v = crate::v2::ir::ValueId(3);
    let msb_v = crate::v2::ir::ValueId(4);
    let e_id = ctx.host_op(elect_v, HostOp::Elect).unwrap();
    ctx.vals.define(elect_v, e_id);
    let b_id = ctx
        .host_op(ballot_v, HostOp::SubgroupBallot { pred: elect_v })
        .unwrap();
    ctx.vals.define(ballot_v, b_id);
    let _ = ctx
        .host_op(msb_v, HostOp::BallotFindMsb { ballot: ballot_v })
        .unwrap();
    let sub_scope = ctx.uc(SCOPE_SUBGROUP);
    let mut ops = Vec::new();
    let mut i = 0usize;
    while i < ctx.f.words.len() {
        let wc = ((ctx.f.words[i] >> 16) as usize).max(1);
        ops.push((ctx.f.words[i] as u16, ctx.f.words[i + 1..i + wc].to_vec()));
        i += wc;
    }
    assert!(ops.iter().any(|(o, a)| *o == op::GROUP_NON_UNIFORM_ELECT && a.get(2) == Some(&sub_scope)));
    assert!(ops.iter().any(|(o, a)| *o == op::GROUP_NON_UNIFORM_BALLOT && a.get(2) == Some(&sub_scope)));
    assert!(ops.iter().any(|(o, a)| *o == op::GROUP_NON_UNIFORM_BALLOT_FIND_MSB && a.get(2) == Some(&sub_scope)));
}

#[test]
fn unconstrained_nv_elides_unobserved_ftz_keeps_sensitive_and_protects_f16_roundtrip() {
    use crate::v2::ir::CmpOp;
    let cfg_u = || EmitCfg {
        fp32: EntryFp32Mode::Unconstrained,
        float: NV,
        native_half: true,
        radv: false,
        disable_opt: false,
    };

    let mut b_arith = Build::cs(Width::W32, [32, 1, 1]);
    let x = load_f32(&mut b_arith, 0x1000);
    let min_normal = b_arith.value(0, Ty::F32, Op::Bits(0x0080_0000));
    let intermediate = b_arith.value(0, Ty::F32, Op::Fp(FpOp::Add, Args::new(&[x, x]), mode(false, true)));
    let result = b_arith.value(
        0,
        Ty::F32,
        Op::Fp(FpOp::Add, Args::new(&[intermediate, min_normal]), mode(false, false)),
    );
    store_f32(&mut b_arith, 0x2000, result);
    b_arith.m.verify().unwrap();
    let arith_words = compile_module(b_arith.m, cfg_u()).unwrap();
    assert!(!has_float64(&arith_words));
    assert_eq!(
        fp_cutover::eval_spv(&arith_words, &[0x0000_0001]),
        0x0080_0002,
        "Unconstrained + NvObs elides output FTZ32 on an intermediate Add feeding another Add"
    );

    let build_store = || {
        let mut b_store = Build::cs(Width::W32, [32, 1, 1]);
        let x = load_f32(&mut b_store, 0x1000);
        let sum = b_store.value(0, Ty::F32, Op::Fp(FpOp::Add, Args::new(&[x, x]), mode(false, true)));
        store_f32(&mut b_store, 0x2000, sum);
        b_store.m.verify().unwrap();
        b_store.m
    };
    let store_words = compile_module(build_store(), cfg_u()).unwrap();
    assert_eq!(
        fp_cutover::eval_spv(&store_words, &[0x0000_0001]),
        0x0000_0002,
        "Unconstrained + NvObs elides post32 output FTZ32 on stored Add"
    );
    assert_eq!(
        fp_cutover::eval_spv(&store_words, &[0x8000_0001]),
        0x8000_0002,
        "Unconstrained + NvObs preserves negative subnormal on stored Add"
    );
    for (label, cfg) in [
        ("Exact+Unconstrained", EmitCfg { float: FloatContract::Exact, ..cfg_u() }),
        ("NvObs+Preserve", EmitCfg { fp32: EntryFp32Mode::Preserve, ..cfg_u() }),
    ] {
        let words = compile_module(build_store(), cfg).unwrap();
        assert_eq!(fp_cutover::eval_spv(&words, &[0x0000_0001]), 0, "{label} stored positive subnormal flushes");
        assert_eq!(
            fp_cutover::eval_spv(&words, &[0x8000_0001]),
            0x8000_0000,
            "{label} stored negative subnormal flushes to negative zero"
        );
    }

    let build_mul = || {
        let mut b_mul = Build::cs(Width::W32, [32, 1, 1]);
        let x = load_f32(&mut b_mul, 0x1000);
        let scale = b_mul.value(0, Ty::F32, Op::Bits(0x7F00_0000));
        let product = b_mul.value(0, Ty::F32, Op::Fp(FpOp::Mul, Args::new(&[x, scale]), mode(true, false)));
        store_f32(&mut b_mul, 0x2000, product);
        b_mul.m.verify().unwrap();
        b_mul.m
    };
    let exact_mul_words = compile_module(
        build_mul(),
        EmitCfg { float: crate::v2::contracts::FloatContract::Exact, ..cfg_u() },
    )
    .unwrap();
    assert_eq!(
        fp_cutover::eval_spv(&exact_mul_words, &[0x0000_0001]),
        0,
        "FloatContract::Exact still flushes subnormal before Mul can scale it"
    );
    let mul_words = compile_module(build_mul(), cfg_u()).unwrap();
    assert_eq!(
        fp_cutover::eval_spv(&mul_words, &[0x0000_0001]),
        0x3480_0000,
        "Unconstrained + NvObs elides SW input FTZ32 on scalar Mul per W22 waiver"
    );
    assert_eq!(fp_cutover::eval_spv(&mul_words, &[0x0080_0000]), 2.0f32.to_bits(), "normal input scales to 2.0");

    // Sensitive site (Cmp with flush_input=true) keeps FTZ32 and flushes subnormal inputs to 0.0.
    let mut b_cmp = Build::cs(Width::W32, [32, 1, 1]);
    let x = load_f32(&mut b_cmp, 0x1000);
    let zero = b_cmp.value(0, Ty::F32, Op::Bits(0));
    let gt = b_cmp.value(0, Ty::BOOL, Op::Fp(FpOp::Cmp(CmpOp::Gt), Args::new(&[x, zero]), mode(true, false)));
    let one_u = b_cmp.value(0, Ty::U32, Op::Bits(1));
    let zero_u = b_cmp.value(0, Ty::U32, Op::Bits(0));
    let out = b_cmp.value(0, Ty::U32, Op::Select { condition: gt, yes: one_u, no: zero_u });
    store_u32(&mut b_cmp, 0x2000, out);
    b_cmp.m.verify().unwrap();
    let cmp_words = compile_module(b_cmp.m, cfg_u()).unwrap();
    assert_eq!(fp_cutover::eval_spv(&cmp_words, &[0x0000_0001]), 0, "subnormal flushes to 0.0 before Cmp");
    assert_eq!(fp_cutover::eval_spv(&cmp_words, &[1.0f32.to_bits()]), 1, "normal stays > 0.0");

    // NV 620.85 round-trip protection: f32->f16->f32 keeps HalfBitsToF32 anti-fold and quantizes 1.0001 -> 1.0.
    let mut b_rt = Build::cs(Width::W32, [32, 1, 1]);
    let f = load_f32(&mut b_rt, 0x1000);
    let mut m16 = mode(false, false);
    m16.precision = Precision::Half;
    let h = b_rt.value(0, Ty::F16, Op::Cvt(CvtOp::Float, Args::new(&[f]), m16));
    let w = b_rt.value(0, Ty::F32, Op::Cvt(CvtOp::Float, Args::new(&[h]), mode(false, false)));
    store_f32(&mut b_rt, 0x2000, w);
    b_rt.m.verify().unwrap();
    let (rt_words, rt_helpers) = compile_module_helpers(
        b_rt.m,
        EmitCfg {
            fp32: EntryFp32Mode::Unconstrained,
            float: NV,
            native_half: true,
            radv: false,
            disable_opt: false,
        },
    )
    .unwrap();
    assert!(rt_helpers.contains(&HelperKey::HalfBitsToF32), "round-trip f32->f16->f32 must keep anti-fold");
    assert_eq!(fp_cutover::eval_spv(&rt_words, &[1.0001f32.to_bits()]), 1.0f32.to_bits());

    // Non-narrowed load_f16 -> f32 uses native OpFConvert without HalfBitsToF32 helper.
    let mut b_ld = Build::cs(Width::W32, [32, 1, 1]);
    let hl = load_f16(&mut b_ld, 0x1000);
    let wl = b_ld.value(0, Ty::F32, Op::Cvt(CvtOp::Float, Args::new(&[hl]), mode(false, false)));
    store_f32(&mut b_ld, 0x2000, wl);
    b_ld.m.verify().unwrap();
    let (ld_words, ld_helpers) = compile_module_helpers(
        b_ld.m,
        EmitCfg {
            fp32: EntryFp32Mode::Unconstrained,
            float: NV,
            native_half: true,
            radv: false,
            disable_opt: false,
        },
    )
    .unwrap();
    assert!(!ld_helpers.contains(&HelperKey::HalfBitsToF32), "loaded f16->f32 uses native OpFConvert");
    assert!(count_op(&ld_words, op::F_CONVERT) >= 1);
    assert_eq!(fp_cutover::eval_spv(&ld_words, &[0x3c00]), 1.0f32.to_bits());

    // Inline Trig32 under NvObservation emits zero Trig32 helpers and evaluates accurately.
    for (fop, cos, x_in, want) in [
        (FpOp::Sin, false, 0.25f32, 1.0f32),
        (FpOp::Cos, true, 0.5f32, -1.0f32),
    ] {
        let mut b_t = Build::cs(Width::W32, [32, 1, 1]);
        let xt = load_f32(&mut b_t, 0x1000);
        let yt = b_t.value(0, Ty::F32, Op::Fp(fop, Args::new(&[xt]), mode(false, false)));
        store_f32(&mut b_t, 0x2000, yt);
        b_t.m.verify().unwrap();
        let (t_words, t_helpers) = compile_module_helpers(
            b_t.m,
            EmitCfg {
                fp32: EntryFp32Mode::Unconstrained,
                float: NV,
                native_half: true,
                radv: false,
                disable_opt: false,
            },
        )
        .unwrap();
        assert!(!t_helpers.contains(&HelperKey::Trig32 { cos }), "NvObs {fop:?} emits zero Trig32 helpers");
        assert_eq!(fp_cutover::eval_spv(&t_words, &[x_in.to_bits()]), want.to_bits());
    }
}
