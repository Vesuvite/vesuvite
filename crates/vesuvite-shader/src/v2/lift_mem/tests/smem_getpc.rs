use super::*;

const GETPC_S0: u32 = 0xBE80_1F00;
const ADD_S0_LIT: u32 = 0x8000_FF00;
const ADDC_S1_0: u32 = 0x8201_8001;


fn sys_pcs(m: &Module) -> Vec<u32> {
    (m.values.iter())
        .filter_map(|v| match v.op {
            Op::Sys(SysValue::Pc(pc)) => Some(pc),
            _ => None,
        })
        .collect()
}

#[test]
fn getpc_constant_table_loads_fold_to_code_words() {
    let mut code = vec![GETPC_S0, ADD_S0_LIT, 36 - 4, ADDC_S1_0];
    code.extend(smem(0, 2, 0, 0, NULL));
    code.extend(smem(1, 4, 0, 4, NULL));
    code.push(ENDPGM);
    assert_eq!(4 * code.len(), 36);
    let m = pipeline(&code, &[0x11, 0x22, 0x33]).unwrap();
    assert!(mems(&m).is_empty(), "constant table loads read no memory");
    let table = m.code_consts.as_ref().expect("a taken PC keeps the code table");
    assert_eq!((table.base, &table.words[..]), (36, &[0x11, 0x22, 0x33][..]));
    let bits: Vec<u64> = (m.values.iter())
        .filter_map(|v| match v.op {
            Op::Bits(b) if (0x11..=0x33).contains(&b) => Some(b),
            _ => None,
        })
        .collect();
    for w in [0x11, 0x22, 0x33] {
        assert!(bits.contains(&w), "{w:#x} folded: {bits:x?}");
    }
    assert_eq!(sys_pcs(&m), vec![4]);
    m.verify().unwrap();
}

#[test]
fn getpc_dynamic_table_load_reads_code_const_relative_to_the_table() {
    let mut code = vec![GETPC_S0, ADD_S0_LIT, 28 - 4 + 2, ADDC_S1_0];
    code.extend(smem(0, 2, 0, 0, 6));
    code.push(ENDPGM);
    assert_eq!(4 * code.len(), 28);
    let m = pipeline(&code, &[0x11, 0x22]).unwrap();
    m.verify().unwrap();
    let accesses = mems(&m);
    assert_eq!(accesses.len(), 1);
    let a = &accesses[0].1;
    assert_eq!((a.space, a.op, a.descriptor, a.result), (MemSpace::CodeConst, MemOp::Load, None, Some(Ty::U32)));
    let Address::Offset { index: None, offset: Some(x), soffset: None, constant } = a.address else {
        panic!("{:?}", a.address);
    };
    assert_eq!(constant, 0, "byte 2 past the base masks into word 0 with the dynamic term");
    let Op::Int(IntOp::And, args) = op(&m, x) else { panic!("{:?}", op(&m, x)) };
    assert_eq!(op(&m, args.as_slice()[1]), &Op::Bits(u64::from(!3u32)));
    let Op::Int(IntOp::Add, sum) = op(&m, args.as_slice()[0]) else { panic!() };
    assert_eq!(op(&m, sum.as_slice()[1]), &Op::Bits(2));
}

const VMOV_V0_S0: u32 = 0x7E00_0200;
const VMOV_V1_S1: u32 = 0x7E02_0201;
/// `global_load_ushort v2, v[0:1], off`.
const GLOBAL_USHORT_V2: [u32; 2] = [0xDC28_8000, 0x027D_0000];

#[test]
fn getpc_global_load_reads_code_const_bytes_at_any_alignment() {
    let s_lshl_s2_s6_1 = 0x8000_0000 | 30 << 23 | 2 << 16 | 129 << 8 | 6;
    let s_add_s0_s0_s2 = 0x8000_0200;
    let mut code = vec![GETPC_S0, ADD_S0_LIT, 48 - 4 + 2, ADDC_S1_0, s_lshl_s2_s6_1, s_add_s0_s0_s2, ADDC_S1_0];
    code.extend([VMOV_V0_S0, VMOV_V1_S1]);
    code.extend(GLOBAL_USHORT_V2);
    code.push(ENDPGM);
    assert_eq!(4 * code.len(), 48);
    let m = pipeline(&code, &[0x4433_2211, 0x8877_6655]).unwrap();
    m.verify().unwrap();
    let accesses = mems(&m);
    assert_eq!(accesses.len(), 1, "the PC-relative pointer reads only the code table");
    let a = &accesses[0].1;
    assert_eq!((a.space, a.op, a.result), (MemSpace::CodeConst, MemOp::Load, Some(Ty::V(Scalar::U32, 2))));
    let Address::Offset { index: None, offset: Some(x), soffset: None, constant: 0 } = a.address else {
        panic!("{:?}", a.address);
    };
    let Op::Int(IntOp::And, args) = op(&m, x) else { panic!("{:?}", op(&m, x)) };
    let byte = args.as_slice()[0];
    let Op::Int(IntOp::Add, sum) = op(&m, byte) else { panic!() };
    assert_eq!(op(&m, sum.as_slice()[1]), &Op::Bits(2), "byte 2 of the table word stays in the shift");
    let aligned: Vec<&Op> = (m.values.iter())
        .map(|v| &v.op)
        .filter(|o| matches!(o, Op::Int(IntOp::AlignByte, a) if a.as_slice()[2] == byte))
        .collect();
    assert_eq!(aligned.len(), 1, "one funnel shift by the low address bits");
}

#[test]
fn getpc_constant_global_load_folds_straddling_bytes() {
    let mut code = vec![GETPC_S0, ADD_S0_LIT, 36 - 4 + 3, ADDC_S1_0, VMOV_V0_S0, VMOV_V1_S1];
    code.extend(GLOBAL_USHORT_V2);
    code.push(ENDPGM);
    assert_eq!(4 * code.len(), 36);
    let m = pipeline(&code, &[0x4433_2211, 0x8877_6655]).unwrap();
    m.verify().unwrap();
    assert!(mems(&m).is_empty(), "a constant code address reads no memory");
    assert!(m.values.iter().any(|v| v.op == Op::Bits(0x5544)), "bytes 3 and 4 of the table");
}

const VMOV_V2_V0: u32 = 0x7E04_0300;
const VMOV_V3_0: u32 = 0x7E06_0280;
/// `v_lshlrev_b64 v[2:3], 2, v[2:3]`.
const VLSHL64_V2_2: [u32; 2] = [0xD6FF_0002, 0x0202_0482];
/// `global_load_dword v4, v[2:3], off`.
const GLOBAL_DWORD_V4: [u32; 2] = [0xDC30_8000, 0x047D_0002];

/// `v_add_co_u32 v2, vcc, v2, s{lo}` then VOP2 `v_add_co_ci_u32 v3, vcc, s{lo + 1}, v3, vcc`: the SGPR high half in src0.
fn swapped_vgpr_sgpr_add(lo: u32) -> [u32; 3] {
    [0xD70F_6A02, 0x0200_0102 | lo << 9, 0x5006_0600 | (lo + 1)]
}

/// A lane-id byte offset in `v[2:3]` scaled by `v_lshlrev_b64`, then `extra` before one `global_load_dword`.
fn lane_scaled_global_load(prefix: &[u32], extra: &[u32]) -> Vec<u32> {
    let mut code = prefix.to_vec();
    code.extend([VMOV_V2_V0, VMOV_V3_0]);
    code.extend(VLSHL64_V2_2);
    code.extend(extra);
    code.extend(GLOBAL_DWORD_V4);
    code.push(ENDPGM);
    code
}

#[test]
fn getpc_swapped_vop2_add_pair_reads_code_const() {
    let code = lane_scaled_global_load(&[GETPC_S0, ADD_S0_LIT, 56 - 4, ADDC_S1_0], &swapped_vgpr_sgpr_add(0));
    assert_eq!(4 * code.len(), 56);
    let m = pipeline(&code, &[0x11, 0x22]).unwrap();
    m.verify().unwrap();
    let accesses = mems(&m);
    assert_eq!(accesses.len(), 1);
    let a = &accesses[0].1;
    assert_eq!((a.space, a.op, a.descriptor), (MemSpace::CodeConst, MemOp::Load, None));
    assert_eq!(sys_pcs(&m), vec![4]);
}

/// Witness 5ed77e9e: the lane-scaled code address moved to SGPRs by `v_readfirstlane_b32 s4/s5` feeds an `s_load_dword`.
#[test]
fn getpc_readfirstlane_scalar_load_reads_code_const_at_the_lane_read() {
    let (readfirstlane_s4_v2, readfirstlane_s5_v3) = (0x7E08_0502, 0x7E0A_0503);
    let mut code = lane_scaled_global_load(&[GETPC_S0, ADD_S0_LIT, 0, ADDC_S1_0], &swapped_vgpr_sgpr_add(0));
    code.truncate(code.len() - GLOBAL_DWORD_V4.len() - 1);
    code.extend([readfirstlane_s4_v2, readfirstlane_s5_v3]);
    code.extend(smem(0, 6, 4, 0, NULL));
    code.push(ENDPGM);
    code[2] = 4 * code.len() as u32 - 4;
    let m = pipeline(&code, &[0x11, 0x22]).unwrap();
    m.verify().unwrap();
    let accesses = mems(&m);
    assert_eq!(accesses.len(), 1);
    let a = &accesses[0].1;
    assert_eq!((a.space, a.op, a.descriptor, a.result), (MemSpace::CodeConst, MemOp::Load, None, Some(Ty::U32)));
    let Address::Offset { offset: Some(x), .. } = a.address else { panic!("{:?}", a.address) };
    let mut cone = vec![x];
    let mut reads = Vec::new();
    while let Some(v) = cone.pop() {
        if let Op::Lane(LaneOp::Read, args) = op(&m, v) {
            reads.push(args.as_slice()[0]);
        }
        cone.extend(op(&m, v).operands());
    }
    assert_eq!(reads.len(), 1, "the table index is the value the readfirstlane took: {reads:?}");
    assert!(!matches!(op(&m, reads[0]), Op::Sys(SysValue::Pc(_))), "the lane read carries the per-lane term only");
}

/// Witnesses 88c5c289/ab09a82a: `s_and_b64 exec, exec, s[56:57]` before the VALU adds wraps EXEC in a retype.
#[test]
fn getpc_readfirstlane_scalar_load_under_a_salu_exec_write_reads_code_const() {
    let (readfirstlane_s4_v2, readfirstlane_s5_v3) = (0x7E08_0502, 0x7E0A_0503);
    let v_cmp_gt_u32_s56_v0_0 = [0xD4C4_0038, 0x0001_0100];
    let s_and_exec_s56 = 0x8000_0000 | 15 << 23 | 126 << 16 | 56 << 8 | 126;
    let prefix = [GETPC_S0, ADD_S0_LIT, 0, ADDC_S1_0, v_cmp_gt_u32_s56_v0_0[0], v_cmp_gt_u32_s56_v0_0[1], s_and_exec_s56];
    let mut code = lane_scaled_global_load(&prefix, &swapped_vgpr_sgpr_add(0));
    code.truncate(code.len() - GLOBAL_DWORD_V4.len() - 1);
    code.extend([readfirstlane_s4_v2, readfirstlane_s5_v3]);
    code.extend(smem(0, 6, 4, 0, NULL));
    code.push(ENDPGM);
    code[2] = 4 * code.len() as u32 - 4;
    let m = pipeline(&code, &[0x11, 0x22]).unwrap();
    m.verify().unwrap();
    let accesses = mems(&m);
    assert_eq!(accesses.len(), 1);
    assert_eq!(accesses[0].1.space, MemSpace::CodeConst);
    for &(id, _) in &accesses {
        let mut cone: Vec<ValueId> = op(&m, id).operands().collect();
        while let Some(v) = cone.pop() {
            assert!(!matches!(op(&m, v), Op::Sys(SysValue::Pc(_))), "no PC reaches a memory address");
            cone.extend(op(&m, v).operands());
        }
    }
}

/// Witnesses 982f3ccc/d9978c76/e1a4af1d/db967f7b: a lane-scaled table address moved to `s[4:5]` by two
/// `v_readfirstlane` meets a second `s_getpc` table address at the `s_load`; `scalar_arm` sets `s[4:5]` otherwise.
fn two_table_scalar_load(scalar_arm: [u32; 4]) -> Vec<u32> {
    let (readfirstlane_s4_v2, readfirstlane_s5_v3) = (0x7E08_0502, 0x7E0A_0503);
    let (s_cmp_eq_u32_s6_0, s_cbranch_scc1_4) = (0xBF06_8006, 0xBF85_0004);
    let mut code = vec![GETPC_S0, ADD_S0_LIT, 88 - 4, ADDC_S1_0, VMOV_V2_V0, VMOV_V3_0];
    code.extend(VLSHL64_V2_2);
    code.extend(swapped_vgpr_sgpr_add(0));
    code.extend([readfirstlane_s4_v2, readfirstlane_s5_v3, s_cmp_eq_u32_s6_0, s_cbranch_scc1_4]);
    code.extend(scalar_arm);
    code.extend(smem(0, 6, 4, 0, NULL));
    code.push(ENDPGM);
    assert_eq!(4 * code.len(), 88);
    code
}

#[test]
fn two_getpc_tables_meeting_at_a_scalar_load_read_one_code_const() {
    let (getpc_s4, add_s4_lit, addc_s5_0) = (0xBE84_1F00, 0x8004_FF04, 0x8205_8005);
    let table = [0x11, 0x22, 0x33, 0x44];
    let m = pipeline(&two_table_scalar_load([getpc_s4, add_s4_lit, 96 - 64, addc_s5_0]), &table).unwrap();
    m.verify().unwrap();
    let accesses = mems(&m);
    assert_eq!(accesses.len(), 1);
    assert_eq!(accesses[0].1.space, MemSpace::CodeConst);
    m.refuse_survivors().expect("both arms are PC-relative: no data arm survives");
    let s_mov_b64_s4_s2 = 0xBE84_0402;
    let nop = 0xBF80_0000;
    let m = pipeline(&two_table_scalar_load([s_mov_b64_s4_s2, nop, nop, nop]), &table).unwrap();
    assert!(m.refuse_survivors().is_err(), "a user-data arm stays data the load must never read");
}

#[test]
fn user_sgpr_swapped_vop2_add_pair_stays_global() {
    let m = pipeline(&lane_scaled_global_load(&[], &swapped_vgpr_sgpr_add(4)), &[]).unwrap();
    m.verify().unwrap();
    let accesses = mems(&m);
    assert_eq!(accesses.len(), 1);
    assert_eq!(accesses[0].1.space, MemSpace::Global);
    assert!(sys_pcs(&m).is_empty());
}

#[test]
fn two_pcs_in_swapped_vop2_add_pairs_refuse() {
    const GETPC_S2: u32 = 0xBE82_1F00;
    let mut extra = swapped_vgpr_sgpr_add(0).to_vec();
    extra.extend(swapped_vgpr_sgpr_add(2));
    let code = lane_scaled_global_load(&[GETPC_S0, GETPC_S2], &extra);
    match pipeline(&code, &[0x11]) {
        Err(V2Error::Refused(r)) => assert_eq!(r.obligation, "two program counters added in one address"),
        other => panic!("{other:?}"),
    }
}

#[test]
fn getpc_constant_load_inside_the_code_or_past_the_table_refuses() {
    for (k, why) in [
        (0u32, "constant PC-relative load inside the instruction stream"),
        (28 - 4 + 8, "constant PC-relative load past the code image"),
    ] {
        let mut code = vec![GETPC_S0, ADD_S0_LIT, k, ADDC_S1_0];
        code.extend(smem(0, 2, 0, 0, NULL));
        code.push(ENDPGM);
        assert_eq!(4 * code.len(), 28);
        let r = pipeline(&code, &[0x11, 0x22]);
        match r {
            Err(V2Error::Refused(r)) => assert_eq!(r.obligation, why),
            other => panic!("{other:?}"),
        }
    }
}

#[test]
fn every_corpus_smem_mnemonic_is_admitted_wave_level() {
    for (op, name, n) in [
        (0, "s_load_dword", 1),
        (1, "s_load_dwordx2", 2),
        (2, "s_load_dwordx4", 4),
        (3, "s_load_dwordx8", 8),
        (8, "s_buffer_load_dword", 1),
        (9, "s_buffer_load_dwordx2", 2),
        (10, "s_buffer_load_dwordx4", 4),
        (11, "s_buffer_load_dwordx8", 8),
        (12, "s_buffer_load_dwordx16", 16),
    ] {
        let (inst, fields) = decode(&smem(op, 20, 0, 0, NULL));
        assert_eq!(inst.name(), Some(name));
        let a = admission(&inst, &fields).unwrap();
        assert_eq!(a.defs[0].dwords, n, "{name}");
        assert!(
            !a.defs[0].lane_masked,
            "{name}: scalar results are wave-level"
        );
    }
}

#[test]
fn smem_table_fetch_binds_consumer_and_elides_effect() {
    let sites = vec![
        site(
            &smem(2, 8, 0, 0x20, NULL),
            &[(role::BASE, ValueId(4))],
            ValueId(1),
        ),
        site(
            &smem(8, 12, 8, 0x10, NULL),
            &[(role::BASE, def(0))],
            tail(0),
        ),
    ];
    let (s, ids) = build(one_block(), sites);
    let fetch_def = s.site(ids[0]).unwrap().defs[0].value;
    let s = lift(s).unwrap();
    let m = s.module();
    assert_eq!(op(m, fetch_def), &Op::Bits(0));
    let accesses = mems(m);
    assert_eq!(
        accesses.len(),
        1,
        "a descriptor fetch performs no host read"
    );
    let (eff, a) = &accesses[0];
    assert_eq!(a.space, MemSpace::Scalar);
    assert!(m.values[eff.index()].op.traits().wave_level);
    let (p, ty) = desc_of(m, a.descriptor.unwrap());
    assert_eq!(ty, Ty::Desc(DescKind::Buffer));
    let ResourceProvenance::Table {
        slot,
        index,
        kind,
        bounds,
    } = p
    else {
        panic!("{p:?}")
    };
    assert_eq!(
        (slot, kind, bounds),
        (0, ResourceType::Cbv, TableBounds::Header)
    );
    assert_eq!(op(m, index), &Op::Bits(1));
    assert_eq!(
        a.address,
        Address::Offset {
            index: None,
            offset: None,
            soffset: None,
            constant: 0x10
        }
    );
    let sealed = s.seal().unwrap();
    sealed.verify().unwrap();
}

#[test]
fn smem_dynamic_index_and_malformed_offsets() {
    let sites = vec![
        site(
            &smem(2, 8, 0, 0x20, 5),
            &[(role::BASE, ValueId(4)), (role::SOFFSET, ValueId(11))],
            ValueId(1),
        ),
        site(&smem(8, 12, 8, 0, NULL), &[(role::BASE, def(0))], tail(0)),
    ];
    let (s, _) = build(one_block(), sites);
    let s = lift(s).unwrap();
    let m = s.module();
    let (_, a) = &mems(m)[0];
    let (ResourceProvenance::Table { index, kind, .. }, _) = desc_of(m, a.descriptor.unwrap())
    else {
        panic!()
    };
    assert_eq!(
        kind,
        ResourceType::Cbv,
        "dynamic index over mixed ranges takes the access role"
    );
    let Op::Int(IntOp::Lshr, args) = op(m, index) else {
        panic!("{:?}", op(m, index))
    };
    assert_eq!(op(m, args.as_slice()[1]), &Op::Bits(5));
    let Op::Int(IntOp::Add, sum) = op(m, args.as_slice()[0]) else {
        panic!()
    };
    assert_eq!(sum.as_slice()[1], ValueId(11));
    for (words, reason) in [
        (
            smem(2, 8, 0, 0x24, NULL),
            "descriptor fetch at a misaligned table offset",
        ),
        (
            smem(4, 8, 0, 0, NULL),
            "descriptor fetch spanning table entries",
        ),
    ] {
        let (s, _) = build(
            one_block(),
            vec![site(&words, &[(role::BASE, ValueId(4))], ValueId(1))],
        );
        assert_eq!(obligation(lift(s)), reason);
    }
}

/// A heap entry declares no range, so its vector load names it an SRV: only an SMEM read may infer a CBV.
#[test]
fn a_vector_load_never_infers_a_constant_buffer() {
    let mut m = one_block();
    let lo = ValueId(m.values.len() as u32);
    m.values.push(v(Ty::U32, Op::Input(Input::UserSgpr(4))));
    m.values.push(v(Ty::U64, Op::Compose(vec![lo, ValueId(3)])));
    let heap = ValueId(lo.0 + 1);
    m.blocks[0].instructions.extend([lo, heap]);
    let sites = vec![
        site(&smem(2, 8, 4, 0x40, NULL), &[(role::BASE, heap)], ValueId(1)),
        site(&smem(8, 12, 8, 0, NULL), &[(role::BASE, def(0))], tail(0)),
        site(&mubuf(0x0c, true, false, 0, 0, 1, 8), &[(role::BASE, def(0)), (role::addr(0), ValueId(12))], tail(1)),
    ];
    let s = lift(build(m, sites).0).unwrap();
    let m = s.module();
    assert_eq!(mems(m).iter().map(|(_, a)| a.flags.inferred_kind).collect::<Vec<_>>(), [true, false], "only the guess is marked");
    let kinds: Vec<_> = (mems(m).into_iter())
        .map(|(_, a)| match desc_of(m, a.descriptor.unwrap()).0 {
            ResourceProvenance::Heap { kind, .. } => (a.space, kind),
            other => panic!("{other:?}"),
        })
        .collect();
    assert_eq!(kinds, [(MemSpace::Scalar, ResourceType::Cbv), (MemSpace::Buffer, ResourceType::Srv)]);
}

#[test]
fn a_program_that_invalidates_the_scalar_cache_reads_smem_coherently() {
    let load = smem(8, 12, 8, 0x10, NULL);
    for op in [0x28, 0x29] {
        let drops = [decode(&smem(op, 0, 0, 0, NULL)).0];
        let sites = vec![
            site(&smem(2, 8, 0, 0x20, NULL), &[(role::BASE, ValueId(4))], ValueId(1)),
            site(&load, &[(role::BASE, def(0))], tail(0)),
        ];
        let (n, o) = (native(), options());
        let raw = LiftInput { container: &[], native: &n, instructions: &drops, options: &o };
        let s = LiftMem.lift(&raw, build(one_block(), sites).0).unwrap();
        assert!(mems(s.module()).iter().all(|(_, a)| a.flags.glc && !a.flags.inferred_kind), "{:?}", drops[0].name());
    }
    for invalidates in [false, true] {
        let mut code = smem(2, 8, 0, 0x20, NULL).to_vec();
        if invalidates {
            code.extend(smem(0x20, 0, 0, 0, NULL));
        }
        code.extend(load);
        code.push(ENDPGM);
        let m = pipeline(&code, &[]).unwrap();
        let accesses = mems(&m);
        assert!(!accesses.is_empty());
        assert!(accesses.iter().all(|(_, a)| a.space == MemSpace::Scalar && a.flags.glc == invalidates), "{accesses:?}");
    }
}
