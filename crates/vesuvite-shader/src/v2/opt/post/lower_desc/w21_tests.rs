use super::eval_tests::{EvalEnv, eval_bool, eval_u32};
use super::places::{LeafCx, Places};
use super::range::{U32Range, const_u32, u32_range};
use super::run;
use super::tests::{
    IMG2D, certified, count_host_ops, ctx_of, declare, heap_desc, img_mem, native_host, picked_word,
    pushed, raw_buf_load, raw_buf_load_at, root_desc, seal_meta, starts_of, table_desc,
};
use crate::ResourceType;
use crate::v2::cfg::{BlockId, StructuredNode};
use crate::v2::contracts::{D3_OOB_SENTINEL_DWORD, WaveLowering, WavePlan};
use crate::v2::emit_spirv::Emitter;
use crate::v2::host::{DescFlags, HostModule, SliceOwner};
use crate::v2::ir::{
    Address, AtomicOp, DescKind, EffectId, ExecMask, HandleKey,
    HostOp, ImageOp, IntOp, LodMode, MemAccess, MemFlags, MemOp, MemSpace, Op, SampleKind, Scalar,
    SysValue, TableBounds, Ty, UserDataEntry, ValueId, Width,
};
use crate::v2::opt::post::seal_mem_meta;
use crate::v2::opt::post::tests::diamond_regions;
use crate::v2::wave::Wave;
use crate::v2::wave::build::{Build, args, caps, cmp_eq, lds_store, options};
use vesuvite_gpu_abi::push_plan::Kind;
use vesuvite_gpu_abi::view_record::WORD_SHAPE;

fn lower_rba2_host(b: Build, rba2_ids: &[ValueId]) -> HostModule {
    let (e, plan) = certified();
    let old_v = b.m.values.len();
    let mut host = native_host(b);
    let ctx = ctx_of(&e, &plan, old_v);
    seal_mem_meta::run(&mut host, &ctx).unwrap();
    for &m in rba2_ids {
        host.mem_meta.mem_plan.entry(m).or_default().rba2_load = true;
    }
    run(&mut host, &ctx).unwrap();
    host.verify().unwrap();
    host
}

#[allow(clippy::too_many_arguments)]
fn raw_buf_access(
    after: EffectId,
    op: MemOp,
    desc: ValueId,
    index: Option<ValueId>,
    offset: Option<ValueId>,
    soffset: Option<ValueId>,
    constant: i32,
    data: &[ValueId],
    result: Option<Ty>,
    byte: bool,
) -> Op {
    Op::Mem(Box::new(MemAccess {
        after,
        op,
        space: MemSpace::Buffer,
        descriptor: Some(desc),
        sampler: None,
        address: Address::Offset { index, offset, soffset, constant },
        data: args(data),
        result,
        format: None,
        dmask: 0,
        flags: MemFlags { byte, ..MemFlags::default() },
        lanes: ExecMask(ValueId(0)),
        guard: None,
        view: None,
    }))
}

#[test]
fn range_analysis_tracks_bounds_and_possible_ones_soundly() {
    let mut b = Build::cs(Width::W32, [64, 4, 1]);
    let wgid = b.value(0, Ty::U32, Op::Sys(SysValue::WorkgroupId(0)));
    let lid_x = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let lid_y = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(1)));
    let sg_id = b.value(0, Ty::U32, Op::Host(HostOp::SubgroupLocalId));
    let k0 = b.value(0, Ty::U32, Op::Bits(0));
    let k2 = b.value(0, Ty::U32, Op::Bits(2));
    let k4 = b.value(0, Ty::U32, Op::Bits(4));
    let k12 = b.value(0, Ty::U32, Op::Bits(12));
    let k20 = b.value(0, Ty::U32, Op::Bits(20));
    let k31 = b.value(0, Ty::U32, Op::Bits(31));
    let k32 = b.value(0, Ty::U32, Op::Bits(32));
    let f_val = b.value(0, Ty::F32, Op::Bits(0));
    let masked = b.value(0, Ty::U32, Op::Int(IntOp::And, args(&[wgid, k12])));
    let plus20 = b.value(0, Ty::U32, Op::Int(IntOp::Add, args(&[masked, k20])));
    let shl_ok = b.value(0, Ty::U32, Op::Int(IntOp::Shl, args(&[lid_x, k2])));
    let shl_ov = b.value(0, Ty::U32, Op::Int(IntOp::Shl, args(&[wgid, k2])));
    let shr_ok = b.value(0, Ty::U32, Op::Int(IntOp::Lshr, args(&[plus20, k2])));
    let sub_ok = b.value(0, Ty::U32, Op::Int(IntOp::Sub, args(&[plus20, k12])));
    let sub_uf = b.value(0, Ty::U32, Op::Int(IntOp::Sub, args(&[masked, k20])));
    let mul_ok = b.value(0, Ty::U32, Op::Int(IntOp::Mul, args(&[lid_x, k4])));
    let bfe4 = b.value(0, Ty::U32, Op::Int(IntOp::Bfe { signed: false }, args(&[wgid, k2, k4])));
    let bfe31 = b.value(0, Ty::U32, Op::Int(IntOp::Bfe { signed: false }, args(&[wgid, k0, k31])));
    let bfe32 = b.value(0, Ty::U32, Op::Int(IntOp::Bfe { signed: false }, args(&[wgid, k0, k32])));
    let cond = b.value(0, Ty::BOOL, cmp_eq(lid_x, k0));
    let sel = b.value(0, Ty::U32, Op::Select { condition: cond, yes: masked, no: k20 });
    let bc_u32 = b.value(0, Ty::U32, Op::Bitcast(plus20));
    let bc_f32 = b.value(0, Ty::U32, Op::Bitcast(f_val));
    let guarded = b.value(0, Ty::U32, Op::Bits(7));
    b.m.values[guarded.index()].guard = Some(ExecMask(ValueId(0)));

    let host = native_host(b);
    assert_eq!(const_u32(&host, k20), Some(20));
    assert_eq!(const_u32(&host, guarded), None);
    assert_eq!(u32_range(&host, guarded), U32Range::TOP);
    assert_eq!(u32_range(&host, lid_x), U32Range { lo: 0, hi: 63, possible_ones: 63 });
    assert_eq!(u32_range(&host, lid_y), U32Range { lo: 0, hi: 3, possible_ones: 3 });
    assert_eq!(u32_range(&host, sg_id), U32Range { lo: 0, hi: 31, possible_ones: 31 });
    assert_eq!(u32_range(&host, masked), U32Range { lo: 0, hi: 12, possible_ones: 12 });
    let r_p20 = u32_range(&host, plus20);
    assert_eq!((r_p20.lo, r_p20.hi), (20, 32));
    assert_eq!(r_p20.possible_ones & 3, 0);
    assert_eq!(u32_range(&host, bc_u32), r_p20);
    assert_eq!(u32_range(&host, bc_f32), U32Range::TOP);
    assert_eq!(u32_range(&host, shl_ok), U32Range { lo: 0, hi: 252, possible_ones: 252 });
    assert_eq!(u32_range(&host, shl_ov), U32Range { lo: 0, hi: !3u32, possible_ones: !3u32 });
    assert_eq!(u32_range(&host, shr_ok).lo, 5);
    assert_eq!(u32_range(&host, shr_ok).hi, 8);
    assert_eq!((u32_range(&host, sub_ok).lo, u32_range(&host, sub_ok).hi), (8, 20));
    assert_eq!(u32_range(&host, sub_uf).possible_ones & 3, 0);
    assert_eq!(u32_range(&host, sub_uf).hi, !3u32);
    assert_eq!((u32_range(&host, mul_ok).lo, u32_range(&host, mul_ok).hi), (0, 252));
    assert_eq!(u32_range(&host, mul_ok).possible_ones & 3, 0);
    assert_eq!(u32_range(&host, bfe4), U32Range { lo: 0, hi: 15, possible_ones: 15 });
    assert_eq!(u32_range(&host, bfe31), U32Range { lo: 0, hi: 0x7FFF_FFFF, possible_ones: 0x7FFF_FFFF });
    assert_eq!(u32_range(&host, bfe32), U32Range::TOP);
    assert_eq!((u32_range(&host, sel).lo, u32_range(&host, sel).hi), (0, 20));
    assert_eq!(u32_range(&host, sel).possible_ones & 3, 0);
}

#[test]
fn rba2_bounded_and_edge_offsets_preserve_sentinel_semantics() {
    let mut b = Build::cs(Width::W32, [32, 1, 1]);
    let wgid = b.value(0, Ty::U32, Op::Sys(SysValue::WorkgroupId(0)));
    let k0 = b.value(0, Ty::U32, Op::Bits(0));
    let k1 = b.value(0, Ty::U32, Op::Bits(1));
    let k12 = b.value(0, Ty::U32, Op::Bits(12));
    let k_ffdc = b.value(0, Ty::U32, Op::Bits(0xFFFF_FFDC));
    let k_ffe0 = b.value(0, Ty::U32, Op::Bits(0xFFFF_FFE0));
    let k_fff0 = b.value(0, Ty::U32, Op::Bits(0xFFFF_FFF0));
    let k_fff4 = b.value(0, Ty::U32, Op::Bits(0xFFFF_FFF4));
    let masked = b.value(0, Ty::U32, Op::Int(IntOp::And, args(&[wgid, k12])));
    let d_srv = table_desc(&mut b, 0, Ty::Desc(DescKind::Buffer), 0, k0, ResourceType::Srv, TableBounds::Header);

    let m_bounded = b.effect(0, |a| raw_buf_load_at(a, d_srv, None, Some(masked), 20));
    let m_idx0 = b.effect(0, |a| raw_buf_load_at(a, d_srv, Some(k0), Some(masked), 20));
    let m_idx1 = b.effect(0, |a| raw_buf_load_at(a, d_srv, Some(k1), Some(k0), 0));
    let m_ffdc = b.effect(0, |a| raw_buf_load_at(a, d_srv, None, Some(k_ffdc), 0));
    let m_ffe0 = b.effect(0, |a| raw_buf_load_at(a, d_srv, None, Some(k_ffe0), 0));
    let m_ov = b.effect(0, |a| raw_buf_load_at(a, d_srv, None, Some(k_fff0), 20));
    let m_sh_carry = b.effect(0, |a| raw_buf_load_at(a, d_srv, None, Some(k_fff4), 0));
    let m_neg = b.effect(0, |a| raw_buf_load_at(a, d_srv, None, Some(wgid), -8));
    let m_idx_ov = b.effect(0, |a| raw_buf_load_at(a, d_srv, Some(wgid), None, 0));

    let all = [m_bounded, m_idx0, m_idx1, m_ffdc, m_ffe0, m_ov, m_sh_carry, m_neg, m_idx_ov];
    for m in all {
        let v = b.value(0, Ty::U32, Op::Loaded(EffectId(m)));
        b.effect(0, |a| lds_store(a, k0, v));
    }
    b.m.lds_bytes = 64;
    b.m.verify().unwrap();

    let host = lower_rba2_host(b, &all);
    let byte_of = |m: ValueId| -> ValueId {
        let Op::Mem(a) = &host.module.values[m.index()].op else { panic!("expected Op::Mem") };
        assert!(a.guard.is_none(), "RBA2 load must stay unguarded");
        let Address::BufferSlot { byte, .. } = a.address else { panic!("expected BufferSlot") };
        byte
    };

    // Bounded offset and a start below 16 prove range <= 47 so RBA2 needs no sentinel clamp.
    assert!(u32_range(&host, byte_of(m_bounded)).hi <= 47);
    assert!(u32_range(&host, byte_of(m_idx0)).hi <= 47);
    for w in [0u32, 4, 8, 12, 0xFFFF_FFFF] {
        for sh in [0u32, 4, 8, 12] {
            let env = EvalEnv { wgid: w, shift: sh, stride: 16, ..Default::default() };
            let want = (w & 12) + 20 + sh;
            assert_eq!(eval_u32(&host, byte_of(m_bounded), env), want);
            assert_eq!(eval_u32(&host, byte_of(m_idx0), env), want);
            assert_eq!(eval_u32(&host, byte_of(m_idx1), env) >> 2, (16 + sh) >> 2);
            let ffdc_dw = eval_u32(&host, byte_of(m_ffdc), env) >> 2;
            let want_ffdc = if sh == 0 { 0x3FFF_FFF7 } else { D3_OOB_SENTINEL_DWORD };
            assert_eq!(ffdc_dw, want_ffdc, "ffdc sh={sh}");
            assert_eq!(eval_u32(&host, byte_of(m_ffe0), env) >> 2, D3_OOB_SENTINEL_DWORD);
            assert_eq!(eval_u32(&host, byte_of(m_ov), env) >> 2, D3_OOB_SENTINEL_DWORD);
            assert_eq!(eval_u32(&host, byte_of(m_sh_carry), env) >> 2, D3_OOB_SENTINEL_DWORD);
        }
    }
    for (w, want_dw) in [(0, D3_OOB_SENTINEL_DWORD), (7, D3_OOB_SENTINEL_DWORD), (8, 0), (12, 1)] {
        let env = EvalEnv { wgid: w, shift: 0, ..Default::default() };
        assert_eq!(eval_u32(&host, byte_of(m_neg), env) >> 2, want_dw, "neg w={w}");
    }
    let ov_env = EvalEnv { wgid: 0x4000_0000, stride: 16, shift: 0, ..Default::default() };
    assert_eq!(eval_u32(&host, byte_of(m_idx_ov), ov_env) >> 2, D3_OOB_SENTINEL_DWORD);
    let ok_env = EvalEnv { wgid: 3, stride: 16, shift: 4, ..Default::default() };
    assert_eq!(eval_u32(&host, byte_of(m_idx_ov), ok_env) >> 2, (3 * 16 + 4) >> 2);
}

#[test]
fn rba2_subword_loads_preserve_low_bits_and_clamp_oob_to_sentinel() {
    let build = || {
        let mut b = Build::cs(Width::W32, [32, 1, 1]);
        let wgid = b.value(0, Ty::U32, Op::Sys(SysValue::WorkgroupId(0)));
        let k0 = b.value(0, Ty::U32, Op::Bits(0));
        let k3 = b.value(0, Ty::U32, Op::Bits(3));
        let k_fff4 = b.value(0, Ty::U32, Op::Bits(0xFFFF_FFF4));
        let in_word = b.value(0, Ty::U32, Op::Int(IntOp::And, args(&[wgid, k3])));
        let d_srv = table_desc(&mut b, 0, Ty::Desc(DescKind::Buffer), 0, k0, ResourceType::Srv, TableBounds::Header);
        let m_u8_ok = b.effect(0, |a| {
            raw_buf_access(a, MemOp::Load, d_srv, None, Some(in_word), None, 0, &[], Some(Ty::U32), true)
        });
        let m_u8_oob = b.effect(0, |a| {
            raw_buf_access(a, MemOp::Load, d_srv, None, Some(k_fff4), None, 0, &[], Some(Ty::U32), true)
        });
        let m_u16_neg = b.effect(0, |a| {
            raw_buf_access(a, MemOp::Load, d_srv, None, Some(wgid), None, -4, &[], Some(Ty::S(Scalar::U16)), false)
        });
        let v0 = b.value(0, Ty::U32, Op::Loaded(EffectId(m_u8_ok)));
        let v1 = b.value(0, Ty::U32, Op::Loaded(EffectId(m_u8_oob)));
        let v2 = b.value(0, Ty::S(Scalar::U16), Op::Loaded(EffectId(m_u16_neg)));
        let k0_16 = b.value(0, Ty::S(Scalar::U16), Op::Bits(0));
        let v2_32 = b.value(0, Ty::U32, Op::Compose(vec![v2, k0_16]));
        for v in [v0, v1, v2_32] {
            b.effect(0, |a| lds_store(a, k0, v));
        }
        b.m.lds_bytes = 64;
        b.m.interface.user_data = vec![UserDataEntry { index: 0, slot: 0, root: crate::RootType::Table, dword: 0 }];
        b.m.verify().unwrap();
        (b, [m_u8_ok, m_u8_oob, m_u16_neg])
    };

    let (b1, ids) = build();
    let host = lower_rba2_host(b1, &ids);
    let byte_of = |m: ValueId| match &host.module.values[m.index()].op {
        Op::Mem(a) => match a.address {
            Address::BufferSlot { byte, .. } => byte,
            _ => panic!("expected BufferSlot"),
        },
        _ => panic!("expected Op::Mem"),
    };
    for lane in 0..4u32 {
        for sh in [0u32, 4, 8, 12] {
            let env = EvalEnv { wgid: lane, shift: sh, ..Default::default() };
            assert_eq!(eval_u32(&host, byte_of(ids[0]), env), lane + sh);
            assert_eq!(eval_u32(&host, byte_of(ids[1]), env) >> 2, D3_OOB_SENTINEL_DWORD);
            assert_eq!(eval_u32(&host, byte_of(ids[2]), env) >> 2, D3_OOB_SENTINEL_DWORD);
        }
    }
    let in_bounds = EvalEnv { wgid: 6, shift: 4, ..Default::default() };
    assert_eq!(eval_u32(&host, byte_of(ids[2]), in_bounds), 6);

    let (b2, _) = build();
    let mut opts = options(caps(Width::W32, true));
    opts.robust_ssbo_loads = true;
    let plan = WavePlan::seal(Wave.lower(b2.m, opts).unwrap());
    plan.host().verify().unwrap();
    plan.emit(&Emitter).unwrap();
}

#[test]
fn a_root_view_keeps_one_address_for_all_blocks_and_aligned_offsets() {
    let build = || {
        let mut b = Build::cs(Width::W32, [32, 1, 1]);
        let lid = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
        let wgid = b.value(0, Ty::U32, Op::Sys(SysValue::WorkgroupId(0)));
        let k0 = b.value(0, Ty::U32, Op::Bits(0));
        let k12 = b.value(0, Ty::U32, Op::Bits(12));
        let cond = b.value(0, Ty::BOOL, cmp_eq(lid, k0));
        let aligned_off = b.value(0, Ty::U32, Op::Int(IntOp::And, args(&[wgid, k12])));
        let d_root = root_desc(&mut b, 0, Ty::Desc(DescKind::Buffer), 0, ResourceType::Srv);
        let m1 = b.effect(0, |a| raw_buf_load_at(a, d_root, None, None, 16));
        let v1 = b.value(0, Ty::U32, Op::Loaded(EffectId(m1)));
        let m2 = b.effect(0, |a| {
            raw_buf_access(a, MemOp::Load, d_root, None, Some(aligned_off), None, 20, &[], Some(Ty::U32), true)
        });
        let v2 = b.value(0, Ty::U32, Op::Loaded(EffectId(m2)));
        let m3 = b.effect(0, |a| raw_buf_load_at(a, d_root, None, Some(wgid), 0));
        let v3 = b.value(0, Ty::U32, Op::Loaded(EffectId(m3)));
        let (b_yes, b_no, merge) = (b.block(), b.block(), b.block());
        b.branch(0, cond, b_yes, b_no);
        b.effect_phi(b_yes);
        let m4 = b.effect(b_yes, |a| raw_buf_load_at(a, d_root, None, None, 8));
        let v4 = b.value(b_yes, Ty::U32, Op::Loaded(EffectId(m4)));
        b.effect(b_yes, |a| lds_store(a, k0, v4));
        b.jump(b_yes, merge);
        b.effect_phi(b_no);
        b.jump(b_no, merge);
        b.effect_phi(merge);
        for v in [v1, v2, v3] {
            b.effect(merge, |a| lds_store(a, k0, v));
        }
        b.m.lds_bytes = 64;
        declare(&mut b, &[], &[0]);
        b.m.regions = vec![
            StructuredNode::If {
                header: BlockId(0),
                yes: vec![StructuredNode::Block(BlockId(b_yes))],
                no: vec![StructuredNode::Block(BlockId(b_no))],
                merge: BlockId(merge),
            },
            StructuredNode::Return(BlockId(merge)),
        ];
        b.close_effect_phis();
        b.m.verify().unwrap();
        (b, [m1, m2, m3, m4])
    };

    let (b1, [m1, m2, m3, m4]) = build();
    let (e, plan) = certified();
    let old_v = b1.m.values.len();
    let mut host = native_host(b1);
    let ctx = ctx_of(&e, &plan, old_v);
    seal_mem_meta::run(&mut host, &ctx).unwrap();
    run(&mut host, &ctx).unwrap();
    host.verify().unwrap();

    let ptr_of = |m: ValueId| match &host.module.values[m.index()].op {
        Op::Mem(a) => match a.address {
            Address::Pointer { address, offset: Some(byte), constant: 0 } => {
                assert!(a.guard.is_none(), "nothing is compared with a root view");
                (address, byte)
            }
            _ => panic!("expected Pointer address"),
        },
        _ => panic!("expected Op::Mem"),
    };
    let [(base1, _), (base2, byte2), (base3, _), (base4, _)] = [m1, m2, m3, m4].map(ptr_of);
    assert_eq!([base1; 3], [base2, base3, base4]);
    assert!(host.module.blocks[0].instructions.contains(&base1));
    assert_eq!(u32_range(&host, byte2).possible_ones & 3, 0);
    assert_eq!(u32_range(&host, byte2).hi, 32);

    let (b2, _) = build();
    let full = WavePlan::seal(Wave.lower(b2.m, options(caps(Width::W32, true))).unwrap());
    full.host().verify().unwrap();
    full.emit(&Emitter).unwrap();
}

#[test]
fn f533_alias_safety_and_non_rba2_atomic_bounds_preserved() {
    let build = || {
        let mut b = Build::cs(Width::W32, [32, 1, 1]);
        let wgid = b.value(0, Ty::U32, Op::Sys(SysValue::WorkgroupId(0)));
        let k0 = b.value(0, Ty::U32, Op::Bits(0));
        let k1 = b.value(0, Ty::U32, Op::Bits(1));
        let d_srv = table_desc(&mut b, 0, Ty::Desc(DescKind::Buffer), 0, k0, ResourceType::Srv, TableBounds::Header);
        let d_uav = table_desc(&mut b, 0, Ty::Desc(DescKind::Buffer), 0, k1, ResourceType::Uav, TableBounds::Header);
        let m_srv = b.effect(0, |a| raw_buf_load(a, d_srv, None, wgid));
        let v_srv = b.value(0, Ty::U32, Op::Loaded(EffectId(m_srv)));
        let m_at = b.effect(0, |a| {
            raw_buf_access(
                a,
                MemOp::Atomic { op: AtomicOp::Add, returns: true },
                d_uav,
                None,
                Some(wgid),
                None,
                0,
                &[v_srv],
                Some(Ty::U32),
                false,
            )
        });
        let v_at = b.value(0, Ty::U32, Op::Loaded(EffectId(m_at)));
        b.effect(0, |a| lds_store(a, k0, v_at));
        b.m.lds_bytes = 64;
        b.m.interface.user_data = vec![UserDataEntry { index: 0, slot: 0, root: crate::RootType::Table, dword: 0 }];
        b.m.verify().unwrap();
        (b, m_srv, m_at)
    };

    let (b1, m_srv, m_at) = build();
    let (e, cert) = certified();
    let mut opts = options(caps(Width::W32, true));
    opts.robust_ssbo_loads = false;
    let old_v = b1.m.values.len();
    let mut host = native_host(b1);
    let ctx = ctx_of(&e, &cert, old_v).with_options(&opts);
    seal_mem_meta::run(&mut host, &ctx).unwrap();
    run(&mut host, &ctx).unwrap();
    host.verify().unwrap();
    assert!(!host.mem_meta.read_only_buffers);

    let Op::Mem(a_srv) = &host.module.values[m_srv.index()].op else { panic!("expected Op::Mem") };
    assert!(a_srv.guard.is_some(), "F533: uniform SRV with UAV write must stay guarded");
    let Op::Mem(a_at) = &host.module.values[m_at.index()].op else { panic!("expected Op::Mem") };
    let g = a_at.guard.expect("atomic keeps bounds guard");
    assert!(!eval_bool(&host, g, EvalEnv { wgid: 0, shift: 0, len: 0, ..Default::default() }));
    assert!(eval_bool(&host, g, EvalEnv { wgid: 0, shift: 0, len: 1, ..Default::default() }));
    assert!(!eval_bool(&host, g, EvalEnv { wgid: 4, shift: 0, len: 1, ..Default::default() }));
    assert!(eval_bool(&host, g, EvalEnv { wgid: 4, shift: 0, len: 2, ..Default::default() }));
    assert!(!eval_bool(&host, g, EvalEnv { wgid: 0xFFFF_FFFC, shift: 4, len: u32::MAX, ..Default::default() }));

    let (b2, _, _) = build();
    let plan = WavePlan::seal(Wave.lower(b2.m, opts).unwrap());
    plan.host().verify().unwrap();
    plan.emit(&Emitter).unwrap();
}

#[test]
fn a_literal_place_is_read_once_at_entry_for_each_set_of_flags() {
    let mut b = Build::cs(Width::W32, [32, 1, 1]);
    let lid = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let k0 = b.value(0, Ty::U32, Op::Bits(0));
    let k2 = b.value(0, Ty::U32, Op::Bits(2));
    let k5 = b.value(0, Ty::U32, Op::Bits(5));
    let cond = b.value(0, Ty::BOOL, cmp_eq(lid, k0));
    let (b_yes, b_no, merge) = (b.block(), b.block(), b.block());
    b.branch(0, cond, b_yes, b_no);
    b.m.regions = diamond_regions(b_yes, b_no, merge);

    b.effect_phi(b_yes);
    let d_dup_a = table_desc(&mut b, b_yes, Ty::Desc(DescKind::Buffer), 0, k2, ResourceType::Srv, TableBounds::Static(8));
    let d_diff_flags = table_desc(&mut b, b_yes, Ty::Desc(DescKind::Buffer), 0, k2, ResourceType::Cbv, TableBounds::Static(8));
    let d_cold = table_desc(&mut b, b_yes, Ty::Desc(DescKind::Buffer), 0, k5, ResourceType::Srv, TableBounds::Static(8));
    let h_dup_a = heap_desc(&mut b, b_yes, Ty::Desc(DescKind::Buffer), k0, ResourceType::Srv);
    let h_a64 = heap_desc(&mut b, b_yes, Ty::Desc(DescKind::Image(IMG2D)), k0, ResourceType::Uav);
    for d in [d_dup_a, d_diff_flags, d_cold, h_dup_a] {
        let m = b.effect(b_yes, |a| raw_buf_load(a, d, None, k0));
        let v = b.value(b_yes, Ty::U32, Op::Loaded(EffectId(m)));
        b.effect(b_yes, |a| lds_store(a, k0, v));
    }
    b.effect(b_yes, |a| {
        img_mem(
            a,
            MemOp::Image(ImageOp::Store { mip: false }),
            h_a64,
            None,
            vec![k0, k0],
            None,
            &[k0],
            None,
            None,
            false,
        )
    });
    b.jump(b_yes, merge);

    b.effect_phi(b_no);
    let d_dup_b = table_desc(&mut b, b_no, Ty::Desc(DescKind::Buffer), 0, k2, ResourceType::Srv, TableBounds::Static(8));
    let h_dup_b = heap_desc(&mut b, b_no, Ty::Desc(DescKind::Buffer), k0, ResourceType::Srv);
    for d in [d_dup_b, h_dup_b] {
        let m = b.effect(b_no, |a| raw_buf_load(a, d, None, k0));
        let v = b.value(b_no, Ty::U32, Op::Loaded(EffectId(m)));
        b.effect(b_no, |a| lds_store(a, k0, v));
    }
    b.jump(b_no, merge);

    b.effect_phi(merge);
    b.m.lds_bytes = 64;
    b.close_effect_phis();
    b.m.verify().unwrap();

    let mut host = native_host(b);
    seal_meta(&mut host);
    let srv_flags = DescFlags::UNIFORM_SLOT.union(DescFlags::READ_ONLY);
    let cbv_flags = srv_flags.union(DescFlags::IMMUTABLE_CBV).union(DescFlags::SHIFT_ZERO);
    host.mem_meta.desc_flags[d_dup_a.index()] = srv_flags;
    host.mem_meta.desc_flags[d_dup_b.index()] = srv_flags;
    host.mem_meta.desc_flags[d_diff_flags.index()] = cbv_flags;
    host.mem_meta.desc_flags[d_cold.index()] = srv_flags;
    host.mem_meta.desc_flags[h_dup_a.index()] = srv_flags;
    host.mem_meta.desc_flags[h_dup_b.index()] = srv_flags;
    host.mem_meta.desc_flags[h_a64.index()] = DescFlags::ATOMIC64_IMG;

    let (e, plan) = certified();
    let ctx = ctx_of(&e, &plan, host.module.values.len());
    run(&mut host, &ctx).unwrap();
    host.verify().unwrap();

    let words = |pred: &dyn Fn(&HostOp) -> bool| -> Vec<DescFlags> {
        let found = (0..host.module.values.len() as u32).map(ValueId).filter(|v| matches!(&host.module.values[v.index()].op, Op::Host(h) if pred(h)));
        found.inspect(|v| assert!(host.module.blocks[0].instructions.contains(v), "a literal place is read at entry")).map(|v| host.mem_meta.desc_flags[v.index()]).collect()
    };
    let same = |found: Vec<DescFlags>, wanted: &[DescFlags]| found.len() == wanted.len() && wanted.iter().all(|f| found.contains(f));
    assert!(same(words(&|h| *h == pushed(0, 2, Kind::Slot, 0)), &[srv_flags, cbv_flags]));
    assert!(same(words(&|h| *h == pushed(0, 5, Kind::Slot, 0)), &[srv_flags]));
    assert!(same(words(&picked_word), &[srv_flags, DescFlags::ATOMIC64_IMG]));
}

#[test]
fn multi_block_entry_carrier_ops_promote_once_and_single_block_stays_local() {
    let build = || {
        let mut b = Build::cs(Width::W32, [32, 1, 1]);
        let lid = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
        let k0 = b.value(0, Ty::U32, Op::Bits(0));
        let k1 = b.value(0, Ty::U32, Op::Bits(1));
        let k2 = b.value(0, Ty::U32, Op::Bits(2));
        let k5 = b.value(0, Ty::U32, Op::Bits(5));
        let f0 = b.value(0, Ty::F32, Op::Bits(0));
        let cond = b.value(0, Ty::BOOL, cmp_eq(lid, k0));
        let (b_yes, b_no, merge) = (b.block(), b.block(), b.block());
        b.branch(0, cond, b_yes, b_no);

        let img_ty = Ty::Desc(DescKind::Image(IMG2D));
        let sample_plain =
            MemOp::Image(ImageOp::Sample { kind: SampleKind::Plain, lod: LodMode::Zero, clamp: false });
        let sample_cmp =
            MemOp::Image(ImageOp::Sample { kind: SampleKind::Compare, lod: LodMode::Zero, clamp: false });

        b.effect_phi(b_yes);
        let d_buf_y = table_desc(&mut b, b_yes, Ty::Desc(DescKind::Buffer), 0, k2, ResourceType::Srv, TableBounds::Static(8));
        let d_img_y = table_desc(&mut b, b_yes, img_ty, 0, k1, ResourceType::Srv, TableBounds::Static(8));
        let d_smp_y = heap_desc(&mut b, b_yes, Ty::Desc(DescKind::Sampler), k0, ResourceType::Sampler);
        let d_root_hot_y = root_desc(&mut b, b_yes, Ty::Desc(DescKind::Buffer), 1, ResourceType::Srv);
        let d_cold_buf = table_desc(&mut b, b_yes, Ty::Desc(DescKind::Buffer), 0, k5, ResourceType::Srv, TableBounds::Static(8));
        let d_root_cold = root_desc(&mut b, b_yes, Ty::Desc(DescKind::Buffer), 2, ResourceType::Srv);

        let m_buf_y = b.effect(b_yes, |a| raw_buf_load(a, d_buf_y, Some(lid), k0));
        let v_buf_y = b.value(b_yes, Ty::U32, Op::Loaded(EffectId(m_buf_y)));
        let m_img_y = b.effect(b_yes, |a| img_mem(a, sample_plain, d_img_y, Some(d_smp_y), vec![f0, f0], None, &[], Some(Ty::F32), None, false));
        let v_img_y = b.value(b_yes, Ty::F32, Op::Loaded(EffectId(m_img_y)));
        let u_img_y = b.value(b_yes, Ty::U32, Op::Bitcast(v_img_y));
        let m_cmp_y = b.effect(b_yes, |a| img_mem(a, sample_cmp, d_img_y, Some(d_smp_y), vec![f0, f0], Some(f0), &[], Some(Ty::F32), None, false));
        let v_cmp_y = b.value(b_yes, Ty::F32, Op::Loaded(EffectId(m_cmp_y)));
        let u_cmp_y = b.value(b_yes, Ty::U32, Op::Bitcast(v_cmp_y));
        let m_hot_bda_y = b.effect(b_yes, |a| raw_buf_load_at(a, d_root_hot_y, None, None, 8));
        let v_hot_bda_y = b.value(b_yes, Ty::U32, Op::Loaded(EffectId(m_hot_bda_y)));
        let m_cold_buf_a = b.effect(b_yes, |a| raw_buf_load(a, d_cold_buf, Some(lid), k0));
        let v_cold_buf_a = b.value(b_yes, Ty::U32, Op::Loaded(EffectId(m_cold_buf_a)));
        let m_cold_buf_b = b.effect(b_yes, |a| raw_buf_load(a, d_cold_buf, Some(lid), k2));
        let v_cold_buf_b = b.value(b_yes, Ty::U32, Op::Loaded(EffectId(m_cold_buf_b)));
        let m_cold_bda_a = b.effect(b_yes, |a| raw_buf_load_at(a, d_root_cold, None, None, 4));
        let v_cold_bda_a = b.value(b_yes, Ty::U32, Op::Loaded(EffectId(m_cold_bda_a)));
        let m_cold_bda_b = b.effect(b_yes, |a| raw_buf_load_at(a, d_root_cold, None, None, 12));
        let v_cold_bda_b = b.value(b_yes, Ty::U32, Op::Loaded(EffectId(m_cold_bda_b)));
        for v in [v_buf_y, u_img_y, u_cmp_y, v_hot_bda_y, v_cold_buf_a, v_cold_buf_b, v_cold_bda_a, v_cold_bda_b] {
            b.effect(b_yes, |a| lds_store(a, k0, v));
        }
        b.jump(b_yes, merge);

        b.effect_phi(b_no);
        let d_buf_n = table_desc(&mut b, b_no, Ty::Desc(DescKind::Buffer), 0, k2, ResourceType::Srv, TableBounds::Static(8));
        let d_img_n = table_desc(&mut b, b_no, img_ty, 0, k1, ResourceType::Srv, TableBounds::Static(8));
        let d_smp_n = heap_desc(&mut b, b_no, Ty::Desc(DescKind::Sampler), k0, ResourceType::Sampler);
        let d_root_hot_n = root_desc(&mut b, b_no, Ty::Desc(DescKind::Buffer), 1, ResourceType::Srv);
        let m_buf_n = b.effect(b_no, |a| raw_buf_load(a, d_buf_n, None, k0));
        let v_buf_n = b.value(b_no, Ty::U32, Op::Loaded(EffectId(m_buf_n)));
        let m_img_n = b.effect(b_no, |a| img_mem(a, sample_plain, d_img_n, Some(d_smp_n), vec![f0, f0], None, &[], Some(Ty::F32), None, false));
        let v_img_n = b.value(b_no, Ty::F32, Op::Loaded(EffectId(m_img_n)));
        let u_img_n = b.value(b_no, Ty::U32, Op::Bitcast(v_img_n));
        let m_hot_bda_n = b.effect(b_no, |a| raw_buf_load_at(a, d_root_hot_n, None, None, 16));
        let v_hot_bda_n = b.value(b_no, Ty::U32, Op::Loaded(EffectId(m_hot_bda_n)));
        for v in [v_buf_n, u_img_n, v_hot_bda_n] {
            b.effect(b_no, |a| lds_store(a, k0, v));
        }
        b.jump(b_no, merge);

        b.effect_phi(merge);
        b.m.lds_bytes = 64;
        declare(&mut b, &[0], &[1, 2]);
        b.m.regions = vec![
            StructuredNode::If {
                header: BlockId(0),
                yes: vec![StructuredNode::Block(BlockId(b_yes))],
                no: vec![StructuredNode::Block(BlockId(b_no))],
                merge: BlockId(merge),
            },
            StructuredNode::Return(BlockId(merge)),
        ];
        b.close_effect_phis();
        b.m.verify().unwrap();
        (b, b_yes, [m_img_y, m_img_n, m_cmp_y, m_hot_bda_y, m_hot_bda_n, m_cold_bda_a, m_cold_bda_b])
    };

    let (b1, b_yes, [m_img_y, m_img_n, m_cmp_y, m_hot_bda_y, m_hot_bda_n, m_cold_bda_a, m_cold_bda_b]) = build();
    let mut host = native_host(b1);
    let (e, plan) = certified();
    let old_v = host.module.values.len();
    let ctx = ctx_of(&e, &plan, old_v);
    seal_mem_meta::run(&mut host, &ctx).unwrap();
    run(&mut host, &ctx).unwrap();
    host.verify().unwrap();

    let in_block = |blk: usize, pred: fn(&HostOp) -> bool| -> usize {
        host.module.blocks[blk]
            .instructions
            .iter()
            .filter(|&&id| matches!(&host.module.values[id.index()].op, Op::Host(h) if pred(h)))
            .count()
    };
    // What hangs on push data or a table alone is made at entry, the length of a view only for two blocks that ask.
    let shape = |h: &HostOp| matches!(h, HostOp::TableWord { word, .. } if usize::from(*word) == WORD_SHAPE);
    assert_eq!((in_block(0, shape), count_host_ops(&host, shape)), (2, 2));
    let starts = starts_of(&host, |h| matches!(h, HostOp::PushWord { .. }));
    assert_eq!(starts.len(), 2);
    assert!(starts.iter().all(|v| host.module.blocks[0].instructions.contains(v)));
    let length = |h: &HostOp| matches!(h, HostOp::BufferLen { .. });
    assert_eq!((in_block(0, length), in_block(b_yes, length), count_host_ops(&host, length)), (1, 1, 2));

    let (img_bh_y, smp_bh_y) = match &host.module.values[m_img_y.index()].op {
        Op::Mem(a) => (a.descriptor.unwrap(), a.sampler.unwrap()),
        _ => panic!("expected Op::Mem"),
    };
    let (img_bh_n, smp_bh_n) = match &host.module.values[m_img_n.index()].op {
        Op::Mem(a) => (a.descriptor.unwrap(), a.sampler.unwrap()),
        _ => panic!("expected Op::Mem"),
    };
    let cmp_bh_y = match &host.module.values[m_cmp_y.index()].op {
        Op::Mem(a) => a.descriptor.unwrap(),
        _ => panic!("expected Op::Mem"),
    };
    assert_eq!(img_bh_y, img_bh_n);
    // A sampler's slot is its place in the heap, no word anybody reads: each block names the same one for itself.
    let sampler_place = |handle: ValueId| {
        let op = |v: ValueId| &host.module.values[v.index()].op;
        let Op::Host(HostOp::BindHandle { slot, .. }) = *op(handle) else { panic!("{:?}", op(handle)) };
        let Op::Host(HostOp::SamplerHeapSlot { index }) = *op(slot) else { panic!("{:?}", op(slot)) };
        assert_eq!(*op(index), Op::Bits(0));
        index
    };
    assert_eq!(sampler_place(smp_bh_y), sampler_place(smp_bh_n));
    assert!(host.module.blocks[0].instructions.contains(&img_bh_y));
    assert!(host.module.blocks[b_yes].instructions.contains(&smp_bh_y));
    assert!(host.module.blocks[b_yes].instructions.contains(&cmp_bh_y));
    assert!(!host.module.blocks[0].instructions.contains(&cmp_bh_y));

    let ptr_base = |m: ValueId| match &host.module.values[m.index()].op {
        Op::Mem(a) => match a.address {
            Address::Pointer { address, .. } => address,
            _ => panic!("expected Pointer"),
        },
        _ => panic!("expected Op::Mem"),
    };
    let hot_base_y = ptr_base(m_hot_bda_y);
    let hot_base_n = ptr_base(m_hot_bda_n);
    let cold_base_a = ptr_base(m_cold_bda_a);
    let cold_base_b = ptr_base(m_cold_bda_b);
    assert_eq!(hot_base_y, hot_base_n);
    assert!(host.module.blocks[0].instructions.contains(&hot_base_y));
    assert_eq!(cold_base_a, cold_base_b);
    assert!(host.module.blocks[0].instructions.contains(&cold_base_a));

    let (b2, _, _) = build();
    let full = WavePlan::seal(Wave.lower(b2.m, options(caps(Width::W32, true))).unwrap());
    full.host().verify().unwrap();
    full.emit(&Emitter).unwrap();
}

#[test]
fn multi_block_bind_handle_distinct_desc_flags_not_merged() {
    let mut b = Build::cs(Width::W32, [32, 1, 1]);
    let lid = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let k0 = b.value(0, Ty::U32, Op::Bits(0));
    let k2 = b.value(0, Ty::U32, Op::Bits(2));
    let cond = b.value(0, Ty::BOOL, cmp_eq(lid, k0));
    let (b_yes, b_no, merge) = (b.block(), b.block(), b.block());
    b.branch(0, cond, b_yes, b_no);
    b.m.regions = diamond_regions(b_yes, b_no, merge);
    let img_ty = Ty::Desc(DescKind::Image(IMG2D));
    let load_op = MemOp::Image(ImageOp::Load { mip: false });

    b.effect_phi(b_yes);
    let d_u_y = table_desc(&mut b, b_yes, img_ty, 0, k2, ResourceType::Srv, TableBounds::Static(8));
    let d_nu_y = table_desc(&mut b, b_yes, img_ty, 0, k2, ResourceType::Srv, TableBounds::Static(8));
    let m_u_y = b.effect(b_yes, |a| img_mem(a, load_op, d_u_y, None, vec![k0, k0], None, &[], Some(Ty::F32), None, false));
    let m_nu_y = b.effect(b_yes, |a| img_mem(a, load_op, d_nu_y, None, vec![k0, k0], None, &[], Some(Ty::F32), None, true));
    for m in [m_u_y, m_nu_y] {
        let f = b.value(b_yes, Ty::F32, Op::Loaded(EffectId(m)));
        let u = b.value(b_yes, Ty::U32, Op::Bitcast(f));
        b.effect(b_yes, |a| lds_store(a, k0, u));
    }
    b.jump(b_yes, merge);

    b.effect_phi(b_no);
    let d_u_n = table_desc(&mut b, b_no, img_ty, 0, k2, ResourceType::Srv, TableBounds::Static(8));
    let d_nu_n = table_desc(&mut b, b_no, img_ty, 0, k2, ResourceType::Srv, TableBounds::Static(8));
    let m_u_n = b.effect(b_no, |a| img_mem(a, load_op, d_u_n, None, vec![k0, k0], None, &[], Some(Ty::F32), None, false));
    let m_nu_n = b.effect(b_no, |a| img_mem(a, load_op, d_nu_n, None, vec![k0, k0], None, &[], Some(Ty::F32), None, true));
    for m in [m_u_n, m_nu_n] {
        let f = b.value(b_no, Ty::F32, Op::Loaded(EffectId(m)));
        let u = b.value(b_no, Ty::U32, Op::Bitcast(f));
        b.effect(b_no, |a| lds_store(a, k0, u));
    }
    b.jump(b_no, merge);

    b.effect_phi(merge);
    b.m.lds_bytes = 64;
    b.close_effect_phis();
    b.m.verify().unwrap();

    let mut host = native_host(b);
    seal_meta(&mut host);
    let uniform_ro = DescFlags::UNIFORM_SLOT.union(DescFlags::READ_ONLY);
    let non_uniform_ro = DescFlags::READ_ONLY;
    host.mem_meta.desc_flags[d_u_y.index()] = uniform_ro;
    host.mem_meta.desc_flags[d_u_n.index()] = uniform_ro;
    host.mem_meta.desc_flags[d_nu_y.index()] = non_uniform_ro;
    host.mem_meta.desc_flags[d_nu_n.index()] = non_uniform_ro;

    let (e, plan) = certified();
    let ctx = ctx_of(&e, &plan, host.module.values.len());
    run(&mut host, &ctx).unwrap();
    host.verify().unwrap();

    let bh_of = |m: ValueId| match &host.module.values[m.index()].op {
        Op::Mem(a) => a.descriptor.unwrap(),
        _ => panic!("expected Op::Mem"),
    };
    let (bh_u_y, bh_u_n) = (bh_of(m_u_y), bh_of(m_u_n));
    let (bh_nu_y, bh_nu_n) = (bh_of(m_nu_y), bh_of(m_nu_n));
    assert_eq!(bh_u_y, bh_u_n);
    assert_eq!(bh_nu_y, bh_nu_n);
    assert_ne!(bh_u_y, bh_nu_y, "BindHandles with distinct DescFlags must not merge");
    assert_eq!(host.mem_meta.desc_flags[bh_u_y.index()], uniform_ro);
    assert_eq!(host.mem_meta.desc_flags[bh_nu_y.index()], non_uniform_ro);
    assert!(host.module.blocks[0].instructions.contains(&bh_u_y));
    assert!(host.module.blocks[0].instructions.contains(&bh_nu_y));

    let shared_slot = ValueId(0);
    let mut places = Places::with_entry_carrier(shared_slot);
    let op = HostOp::BindHandle { slot: shared_slot, key: HandleKey::Sampler };
    let [uniform, plain] = [(1, DescFlags::UNIFORM_SLOT), (2, DescFlags::NONE)].map(|(block, flags)| {
        places.start_block(block as usize);
        LeafCx::at(&mut host, &mut places, ValueId(block)).cached(Ty::Desc(DescKind::Sampler), op, SliceOwner::Shared, flags)
    });
    assert_ne!(uniform, plain);
    assert!(places.made_at_entry().is_empty(), "handles of one slot with different flags neither merge nor move to the entry");
}
