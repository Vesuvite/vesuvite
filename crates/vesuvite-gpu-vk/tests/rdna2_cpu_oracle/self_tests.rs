use super::*;
use crate::asm::{op::*, *};
use crate::fixture::REGION;

fn compute(n: u32) -> ComputeIo {
    ComputeIo {
        rsrc2: 0,
        threads: [n, 1, 1],
    }
}
fn memory(bytes: &mut [u8]) -> Memory<'_> {
    Memory {
        precision: vec![Precision::Exact; bytes.len().div_ceil(4)],
        lp: vec![Precision::Exact; 16384],
        arena: bytes,
        code: &[],
        heap: Default::default(),
        lds: vec![0; 65536],
    }
}
fn run_code(a: Asm, width: usize) -> Wave {
    let mut code = a.finish();
    code.push(sopp(S_ENDPGM, 0));
    dispatch(
        &code,
        compute(width as u32),
        width,
        &[],
        [0; 3],
        &mut memory(&mut []),
    )
    .unwrap()
    .remove(0)
}

#[test]
fn cmpx_u32_keeps_the_high_word_of_each_operand() {
    for width in [32, 64] {
        let mut a = Asm::new();
        a.v_mov_lit(1, 0xfb80_0000);
        a.push(vopc(V_CMPX_GT_U32, v(1), 0));
        a.push(vopc(V_CMPX_LT_U32, v(0), 1));
        assert_eq!(run_code(a, width).exec(), u64::MAX >> (64 - width));
    }
}

#[test]
fn extended_fmac_accumulates_the_old_destination() {
    for width in [32, 64] {
        let mut a = Asm::new();
        a.s_mov_lit(0, 7f32.to_bits());
        a.v_mov_lit(1, 2f32.to_bits());
        a.v_mov_lit(2, 3f32.to_bits());
        a.push2(vop3(299, 2, v(1), v(2), 0));
        a.push2(vop3(V3_FMA_F32, 3, v(1), v(2), 0));
        let w = run_code(a, width);
        assert_eq!(w.v[2][0], 9f32.to_bits());
        assert_eq!(w.v[3][0], 25f32.to_bits());
    }
}

#[test]
fn wave64_divergence_branch_reconvergence_and_counts() {
    let mut a = Asm::new();
    a.push(vopc(V_CMP_LT_U32, int(31), 0));
    a.push(sop1(S_AND_SAVEEXEC_B64, 10, VCC_LO));
    a.push(sop1(S_BCNT1_I32_B64, 12, EXEC_LO));
    a.push(sop1(S_FF1_I32_B64, 13, EXEC_LO));
    a.push(sop1(S_FLBIT_I32_B64, 14, EXEC_LO));
    a.push(vop1(V_MOV_B32, 1, int(9)));
    a.push(sop2(S_OR_B64, EXEC_LO, 10, EXEC_LO));
    a.push(sopc(15, VCC_LO, int(63)));
    a.push(sopp(S_CBRANCH_SCC1, 1));
    a.push(sop1(S_MOV_B32, 15, int(1)));
    a.push2(vop3(V3_MBCNT_LO, 2, neg(1), int(0), 0));
    a.push2(vop3(V3_MBCNT_HI, 2, neg(1), v(2), 0));
    let w = run_code(a, 64);
    assert_eq!(w.exec(), u64::MAX);
    assert_eq!(w.get64(super::VCC), 0xffff_ffff_0000_0000);
    assert_eq!(&w.s[12..16], &[32, 32, 0, 0]);
    for i in 0..64 {
        assert_eq!(w.v[1][i], if i < 32 { 0 } else { 9 });
        assert_eq!(w.v[2][i], i as u32)
    }
}

#[test]
fn scalar_literals_carry_borrow_sopk_and_bitfields() {
    let mut a = Asm::new();
    a.s_mov_lit(0, u32::MAX);
    a.push(sop2(S_ADD_U32, 1, 0, int(1)));
    a.push(sop2(S_ADDC_U32, 2, int(0), int(2)));
    a.push(sop2(S_SUB_U32, 3, int(0), int(1)));
    a.push(sop2(S_SUBB_U32, 4, int(3), int(1)));
    a.push(0xb005_ffff);
    a.push(0xb785_0002);
    a.push(sop2(S_MUL_I32, 6, 2, int(7)));
    a.lit(sop2(S_BFE_U32, 7, 6, LITERAL), 3 << 16 | 1);
    a.push(sop1(S_WQM_B64, 8, int(16)));
    a.push(sop2(S_ANDN2_B64, 10, 8, int(16)));
    a.push(sop2(10, 12, int(5), int(6)));
    let w = run_code(a, 64);
    assert_eq!(&w.s[1..8], &[0, 3, u32::MAX, 1, 1, 21, 2]);
    assert_eq!((w.s[8], w.s[10], w.s[12]), (240, 224, 5));
}

#[test]
fn workgroup_coordinates_partial_wave_and_barrier_exchange() {
    let io = ComputeIo {
        rsrc2: 2 << 11 | 7 << 7 | 4 << 1,
        threads: [4, 4, 3],
    };
    let w = Wave::new(io, 32, 1, &[1, 2, 3, 4], [7, 8, 9]);
    assert_eq!(w.exec(), 65535);
    assert_eq!(&w.s[..7], &[1, 2, 3, 4, 7, 8, 9]);
    assert_eq!([w.v[0][14], w.v[1][14], w.v[2][14]], [2, 3, 2]);
    let mut a = Asm::new();
    a.push(vop2(V_LSHLREV_B32, 1, int(2), 0));
    a.push2(ds(DS_WRITE_B32, 0, 1, 0, 0));
    a.push(sopp(S_BARRIER, 0));
    a.lit(vop2(V_XOR_B32, 2, LITERAL, 1), 128);
    a.push2(ds(DS_READ_B32, 3, 2, 0, 0));
    a.push(sopp(S_ENDPGM, 0));
    let waves = dispatch(
        &a.finish(),
        compute(64),
        32,
        &[],
        [0; 3],
        &mut memory(&mut []),
    )
    .unwrap();
    for i in 0..64 {
        assert_eq!(waves[i / 32].v[3][i % 32], (i ^ 32) as u32)
    }
}

#[test]
fn divergent_waves_cannot_pass_different_barriers() {
    let code = [
        vop1(V_READFIRSTLANE_B32, 4, v(0)),
        sopc(S_CMP_EQ_U32, 4, int(0)),
        sopp(S_CBRANCH_SCC1, 1),
        sopp(S_BARRIER, 0),
        sopp(S_BARRIER, 0),
        sopp(S_ENDPGM, 0),
    ];
    assert!(matches!(
        dispatch(&code, compute(64), 32, &[], [0; 3], &mut memory(&mut [])),
        Err((_, Fault::Barrier))
    ));
}

#[test]
fn smem_signed_immediate_and_unsigned_buffer_bounds() {
    let mut bytes = [0; 32];
    let mut m = memory(&mut bytes);
    m.write(VA, 4, 42).unwrap();
    m.write(VA + 4, 4, 77).unwrap();
    let mut w = Wave::new(compute(1), 32, 0, &[], [0; 3]);
    w.put64(0, VA + 8);
    let [a, b] = smem(S_LOAD_DWORDX2, 8, 0, -8, NULL);
    w.smem(&m, a, b).unwrap();
    assert_eq!(&w.s[8..10], &[42, 77]);
    w.put64(0, VA);
    w.s[2] = 4;
    let [a, b] = smem(S_BUFFER_LOAD_DWORDX2, 10, 0, 0, NULL);
    w.smem(&m, a, b).unwrap();
    assert_eq!(&w.s[10..12], &[42, 0]);
    let [a, b] = smem(S_BUFFER_LOAD_DWORD, 8, 0, -4, NULL);
    w.smem(&m, a, b).unwrap();
    assert_eq!(w.s[8], 0);
}

#[test]
fn global_signed_twelve_bit_displacement_is_independent_of_dlc() {
    let mut bytes = [0; 4096];
    let mut m = memory(&mut bytes);
    let mut w = Wave::new(compute(1), 64, 0, &[], [0; 3]);
    w.put64(0, VA + 2048);
    w.v[1][0] = 0xabad_1dea;
    let [a, b] = global(GLOBAL_STORE_DWORD, 1, 0, 0, -2048);
    w.flat(&mut m, a | 4096, b).unwrap();
    assert_eq!(m.read(VA, 4), Ok(0xabad_1dea));
    let [a, b] = global(GLOBAL_LOAD_DWORD, 2, 0, 0, -2048);
    w.flat(&mut m, a, b).unwrap();
    assert_eq!(w.v[2][0], 0xabad_1dea);
    w.v[4][0] = VA as u32;
    w.v[5][0] = (VA >> 32) as u32;
    w.v[6][0] = 1;
    w.flat(
        &mut m,
        0xdc00_0000 | 50 << 18 | 1 << 16,
        7 << 24 | 6 << 8 | 4,
    )
    .unwrap();
    assert_eq!(w.v[7][0], 0xabad_1dea);
    assert_eq!(m.read(VA, 4), Ok(0xabad_1deb));
}

#[test]
fn unformatted_dword_access_ignores_low_address_bits() {
    let mut bytes = [0; 16];
    let mut m = memory(&mut bytes);
    let mut w = Wave::new(compute(1), 32, 0, &[], [0; 3]);
    w.put64(0, VA);
    w.s[2] = 16;
    w.s[3] = 0x3101_4fac;
    w.v[3][0] = 0x4433_2211;
    let [a, b] = mubuf(BUFFER_STORE_DWORD, 3, 0, 0, int(0), 7, false, false);
    w.buffer(&mut m, a, b).unwrap();
    assert_eq!(m.read(VA + 4, 4), Ok(0x4433_2211));
    let [a, b] = mubuf_load(4, 0, 0, int(0), 5, false);
    w.buffer(&mut m, a, b).unwrap();
    assert_eq!(w.v[4][0], 0x4433_2211);
    let [a, b] = mubuf(8, 4, 0, 0, int(0), 5, false, false);
    w.buffer(&mut m, a, b).unwrap();
    assert_eq!(w.v[4][0], 0x22);
}

#[test]
fn buffer_structured_modes_raw_partial_read_and_store() {
    let mut bytes = [0; 64];
    let mut m = memory(&mut bytes);
    let mut w = Wave::new(compute(1), 32, 0, &[], [0; 3]);
    w.put64(0, VA);
    w.s[1] |= 8 << 16;
    w.s[2] = 1;
    m.write(VA + 8, 4, 31).unwrap();
    let [a, b] = mubuf_load(3, 0, 0, int(0), 8, false);
    for (mode, want) in [(0, 0), (1, 31), (2, 31), (3, 0)] {
        w.s[3] = mode << 28 | 0x01014fac;
        w.buffer(&mut m, a, b).unwrap();
        assert_eq!(w.v[3][0], want);
    }
    w.put64(0, VA);
    w.s[2] = 12;
    let [a, b] = mubuf(13, 3, 0, 0, int(0), 8, false, false);
    w.v[4][0] = 99;
    w.buffer(&mut m, a, b).unwrap();
    assert_eq!((w.v[3][0], w.v[4][0]), (31, 0));
    let [a, b] = mubuf(BUFFER_STORE_DWORD, 3, 0, 0, int(0), 12, false, false);
    w.buffer(&mut m, a, b).unwrap();
    assert_eq!(m.read(VA + 12, 4), Ok(0));
    let [a, b] = mubuf(BUFFER_ATOMIC_ADD, 3, 0, 0, int(0), 8, false, true);
    w.buffer(&mut m, a, b).unwrap();
    assert_eq!(m.read(VA + 8, 4), Ok(62));
    assert_eq!(w.v[3][0], 31);
}

#[test]
fn raw_byte_limit_includes_scalar_offset_and_payload_but_excludes_index() {
    let mut bytes = [0; 16];
    let mut m = memory(&mut bytes);
    m.write(VA + 8, 4, 23).unwrap();
    m.write(VA + 12, 4, 24).unwrap();
    let mut w = Wave::new(compute(2), 32, 0, &[], [0; 3]);
    w.put64(0, VA);
    w.s[1] |= 1 << 16;
    w.s[2] = 12;
    w.s[3] = 0x3101_4fac;
    w.v[0][..2].copy_from_slice(&[4, 8]);
    let [a, b] = mubuf_load(3, 0, 0, int(4), 0, false);
    w.buffer(&mut m, a | 1 << 13, b).unwrap();
    assert_eq!(&w.v[3][..2], &[23, 24]);
    w.s[2] = 7;
    w.buffer(&mut m, a | 1 << 13, b).unwrap();
    assert_eq!(&w.v[3][..2], &[0, 0]);
}

#[test]
fn signed_absolute_difference_across_zero() {
    let mut a = Asm::new();
    a.push(sop2(44, 4, neg(5), int(7)));
    a.push(sop2(44, 5, int(7), neg(5)));
    a.push(sop2(44, 6, neg(5), neg(5)));
    let w = run_code(a, 32);
    assert_eq!(&w.s[4..7], &[12, 12, 0]);
    assert!(!w.scc);
}

#[test]
fn mtbuf_single_component_load_fills_yzw_with_zero() {
    let mut bytes = 42u32.to_le_bytes();
    let mut m = memory(&mut bytes);
    let mut w = Wave::new(compute(1), 32, 0, &[], [0; 3]);
    w.put64(0, VA);
    w.s[2] = 4;
    w.s[3] = 0x3101_4fac;
    w.v[5][0] = 99;
    w.buffer(
        &mut m,
        0xe800_0000 | 20 << 19 | 3 << 16,
        int(0) << 24 | 2 << 8,
    )
    .unwrap();
    assert_eq!([2, 3, 4, 5].map(|v| w.v[v][0]), [42, 0, 0, 0]);
}

#[test]
fn mtbuf_identity_selection_and_oob_zero() {
    let mut bytes = [0; 16];
    let mut m = memory(&mut bytes);
    let mut w = Wave::new(compute(1), 32, 0, &[], [0; 3]);
    w.put64(0, VA);
    w.s[2] = 8;
    w.s[3] = 0x3101_4000;
    w.v[2][0] = 123;
    w.v[3][0] = 456;
    let a = 0xe800_0000 | 62 << 19 | 1 << 16;
    let b = int(0) << 24 | 2 << 8;
    w.buffer(&mut m, a | 4 << 16, b).unwrap();
    assert_eq!(m.read(VA + 4, 4), Ok(456));
    w.buffer(&mut m, a, b + 512).unwrap();
    assert_eq!((w.v[4][0], w.v[5][0]), (123, 456));
    w.buffer(&mut m, a | 4, b + 512).unwrap();
    assert_eq!((w.v[4][0], w.v[5][0]), (0, 0));
}

#[test]
fn ds_exchange_swizzle_and_atomics() {
    let mut a = Asm::new();
    a.push2(ds(
        DS_SWIZZLE_B32,
        1,
        0,
        0,
        0x8000 | quad_ctrl([3, 2, 1, 0]),
    ));
    a.push(vop2(V_LSHLREV_B32, 2, int(2), 1));
    a.push2(ds(DS_BPERMUTE_B32, 3, 2, 0, 0));
    a.push2(ds(178, 4, 2, 3, 0));
    a.push(vop1(V_MOV_B32, 5, int(0)));
    a.push2(ds(DS_ADD_U32, 0, 5, 0, 0));
    a.push2(ds(DS_READ_B32, 6, 5, 0, 0));
    let w = run_code(a, 64);
    for i in 0..64 {
        assert_eq!(w.v[1][i], (i ^ 3) as u32);
        assert_eq!(w.v[3][i], (i ^ 3) as u32);
        assert_eq!(w.v[4][i], i as u32);
        assert_eq!(w.v[6][i], 2016);
    }
}

#[test]
fn lane_reads_writes_permlane_and_dpp_snapshot_sources() {
    let mut a = Asm::new();
    a.s_mov_lit(4, 0x89ab_cdef);
    a.s_mov_lit(5, 0x0123_4567);
    a.push2(vop3(V3_PERMLANE16, 1, v(0), 4, 5));
    a.push2(vop3(V3_PERMLANEX16, 2, v(0), 4, 5));
    a.push2(vop3(V3_READLANE_B32, 6, v(0), int(42), 0));
    a.push2(vop3(V3_WRITELANE_B32, 3, 6, int(17), 0));
    a.push(vop1(V_MOV_B32, 0, 250));
    a.push(dpp_word(0, 0x140, true, 15, 15));
    let w = run_code(a, 64);
    for i in 0..64 {
        assert_eq!(w.v[1][i], (i ^ 15) as u32);
        assert_eq!(w.v[2][i], (i ^ 31) as u32);
        assert_eq!(w.v[0][i], (i ^ 15) as u32);
    }
    assert_eq!(w.v[3][17], 42);
}

#[test]
fn float_conversion_nan_saturation_modifiers_and_median() {
    let mut a = Asm::new();
    a.push(vop1(V_CVT_U32_F32, 1, v(0)));
    a.push(vop1(V_CVT_I32_F32, 2, v(0)));
    a.push2(vop3(V3_MED3_F32, 3, v(0), INLINE_ONE_F, INLINE_NEG_ONE_F));
    a.push2(vop3_mod(
        V3_MUL_F32,
        4,
        v(0),
        INLINE_HALF,
        0,
        1,
        0,
        0,
        1,
        true,
    ));
    a.push(vop1(V_CVT_F16_F32, 5, v(0)));
    a.push(vop1(V_CVT_F32_F16, 6, v(5)));
    let mut w = Wave::new(compute(32), 32, 0, &[], [0; 3]);
    for (i, x) in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -0.75, 2.25]
        .into_iter()
        .enumerate()
    {
        w.v[0][i] = x.to_bits()
    }
    let code = a.finish();
    while w.pc < code.len() {
        w.step(&code, &mut memory(&mut [])).unwrap();
    }
    assert_eq!(&w.v[1][..5], &[0, u32::MAX, 0, 0, 2]);
    assert_eq!(&w.v[2][..5], &[0, i32::MAX as u32, i32::MIN as u32, 0, 2]);
    assert_eq!(w.v[3][4], 1f32.to_bits());
    assert_eq!(w.v[4][3], 0.75f32.to_bits());
    assert_eq!(w.v[4][4], 1f32.to_bits());
    assert!(f32::from_bits(w.v[6][0]).is_nan());
    assert_eq!(w.v[6][3], (-0.75f32).to_bits());
}

#[test]
fn fract_rounds_down_below_one_in_both_widths() {
    let mut a = Asm::new();
    a.v_mov_lit(1, (-2f32.powi(-26)).to_bits());
    a.v_mov_lit(2, 0x8400);
    a.push(vop1(32, 3, v(1)));
    a.push(vop1(95, 4, v(2)));
    let w = run_code(a, 32);
    assert_eq!((w.v[3][0], w.v[4][0]), (0x3f7f_ffff, 0x3bff));
}

#[test]
fn denorm_mode_controls_omod_but_special_functions_force_flushing() {
    let mut a = Asm::new();
    a.v_mov_lit(1, 1);
    a.v_mov_lit(2, (-128f32).to_bits());
    a.push2(vop3_mod(
        V3_MUL_F32,
        3,
        INLINE_ONE_F,
        INLINE_ONE_F,
        0,
        0,
        0,
        0,
        1,
        false,
    ));
    a.push(vop2(V_MUL_F32, 4, INLINE_ONE_F, 1));
    a.push(sopp(37, 15));
    a.push2(vop3_mod(
        V3_MUL_F32,
        5,
        INLINE_ONE_F,
        INLINE_ONE_F,
        0,
        0,
        0,
        0,
        1,
        false,
    ));
    a.push(vop2(V_MUL_F32, 6, INLINE_ONE_F, 1));
    a.push(vop1(37, 7, v(2)));
    a.push(vop1(39, 8, v(1)));
    a.push(vop1(51, 9, v(1)));
    a.push(0xb000_0000 | 21 << 23 | 1 << 11 | 4 << 6 | 1);
    a.push(0);
    a.push(vop2(V_MUL_F32, 10, INLINE_ONE_F, 1));
    let w = run_code(a, 32);
    assert_eq!(
        [3, 4, 5, 6, 7, 8, 9, 10].map(|v| w.v[v][0]),
        [
            2f32.to_bits(),
            0,
            1f32.to_bits(),
            1,
            0,
            f32::NEG_INFINITY.to_bits(),
            0,
            0
        ]
    );
    assert_eq!(w.vp[3][0], Precision::Exact);
    for v in [4, 6, 7, 8, 9, 10] {
        assert_eq!(w.vp[v][0], Precision::F32);
    }
}

#[test]
fn precision_follows_selected_lanes_through_lds_and_raw_stores_until_overwritten() {
    let mut a = Asm::new();
    a.push(vop2(V_LSHLREV_B32, 1, int(2), 0));
    a.push(vop1(42, 2, INLINE_ONE_F));
    a.push(vopc(V_CMP_LT_U32, int(0), 0));
    a.push(vop2(V_CNDMASK_B32, 3, INLINE_ONE_F, 2));
    a.push(vop2(V_MUL_F32, 3, INLINE_ONE_F, 3));
    a.push2(ds(DS_WRITE_B32, 0, 1, 3, 0));
    a.push2(ds(DS_READ_B32, 4, 1, 0, 0));
    a.push2(global(GLOBAL_STORE_DWORD, 4, 1, 0, 0));
    a.push2(global(GLOBAL_LOAD_DWORD, 5, 1, 0, 0));
    a.push(vop1(V_CVT_U32_F32, 6, v(5)));
    a.push2(global(GLOBAL_STORE_DWORD, 6, 1, 0, 8));
    a.push(sopp(S_ENDPGM, 0));
    let mut arena = [0; 16];
    let mut m = memory(&mut arena);
    let w = dispatch(
        &a.finish(),
        compute(2),
        32,
        &[VA as u32, (VA >> 32) as u32],
        [0; 3],
        &mut m,
    )
    .unwrap()
    .remove(0);
    use Precision::*;
    assert_eq!(m.precision, [Exact, F32, Exact, Exact]);
    assert_eq!(&w.vp[5][..2], &[Exact, F32]);
    m.write(VA + 5, 1, 0).unwrap();
    assert_eq!(m.precision, [Exact; 4]);
}

#[test]
fn adjacent_half_stores_preserve_independent_precision() {
    let mut arena = [0; 4];
    let mut m = memory(&mut arena);
    m.store(VA, 2, 0x3c00, Precision::Halves(1)).unwrap();
    m.store(VA + 2, 2, 0x4000, Precision::Halves(1)).unwrap();
    assert_eq!(m.tag(VA, 4), Precision::Halves(3));
    m.write(VA, 1, 0).unwrap();
    assert_eq!(m.tag(VA, 2), Precision::Exact);
    assert_eq!(m.tag(VA + 2, 2), Precision::Halves(1));
    assert_eq!(m.tag(VA, 4), Precision::Halves(2));
}

#[test]
fn raw_short_stores_use_only_low_half_precision() {
    use Precision::*;
    let mut arena = [0; 8];
    let mut m = memory(&mut arena);
    let mut w = Wave::new(compute(1), 32, 0, &[], [0; 3]);
    w.put64(0, VA);
    w.s[2] = 8;
    w.s[3] = 0x3101_4fac;
    w.v[1][0] = 0x40003c00;
    for (offset, tag) in [(0, Halves(1)), (2, F32), (4, Halves(2)), (6, Halves(3))] {
        w.vp[1][0] = tag;
        let [a, b] = mubuf(26, 1, 0, 0, int(0), offset, false, false);
        w.buffer(&mut m, a, b).unwrap();
        assert_eq!(m.read(VA + u64::from(offset), 2), Ok(0x3c00));
    }
    assert_eq!(m.precision, [Halves(1), Halves(2)]);
    assert_eq!(m.tag(VA + 2, 2), Exact);
    assert_eq!(m.tag(VA + 6, 2), Halves(1));
}

#[test]
fn sign_operations_follow_only_the_float_payload() {
    use Precision::*;
    let mut a = Asm::new();
    a.push(vop1(42, 1, INLINE_NEG_ONE_F));
    a.v_mov_lit(2, 0x7fff_ffff);
    a.v_mov_lit(3, 0x8000_0000);
    a.push(vop2(V_AND_B32, 4, v(1), 2));
    a.push(vop2(V_OR_B32, 5, v(3), 4));
    a.push(vop2(V_XOR_B32, 6, v(5), 3));
    a.push2(vop3(V3_BFI_B32, 7, v(3), v(1), v(6)));
    a.push2(vop3(V3_BFI_B32, 8, v(2), v(4), v(3)));
    a.push2(vop3(V3_BFI_B32, 9, v(3), v(1), INLINE_ONE_F));
    a.push(vop2(V_AND_B32, 10, int(31), 1));
    a.push(vop2(V_XOR_B32, 11, int(1), 1));
    let w = run_code(a, 64);
    for v in 4..=8 {
        assert_eq!(w.vp[v][63], F32);
    }
    assert_eq!(
        [4, 5, 6, 7, 8].map(|v| f32::from_bits(w.v[v][63])),
        [1., -1., 1., -1., -1.]
    );
    assert_eq!([9, 10, 11].map(|v| w.vp[v][63]), [Exact; 3]);
}

#[test]
fn tolerance_is_finite_sign_preserving_and_confined_to_flagged_components() {
    use Precision::*;
    let one = 1f32.to_bits();
    assert!(!Exact.accepts(one, one + 1));
    assert!(F32.accepts(one, one + 32));
    assert!(!F32.accepts(one, one + 33));
    assert!(F32.accepts(0, 16));
    assert!(!F32.accepts(0, 33));
    assert!(!F32.accepts(one, one | 0x80000000));
    assert!(!F32.accepts(0, 0x800000));
    assert!(!F32.accepts(0, 0x80000000));
    assert!(!F32.accepts(f32::INFINITY.to_bits(), f32::MAX.to_bits()));
    assert!(!F32.accepts(f32::NAN.to_bits(), f32::NAN.to_bits() + 1));
    assert!(Halves(1).accepts(0x40003c00, 0x40003c01));
    assert!(Halves(1).accepts(0x40003c00, 0x40003c20));
    assert!(!Halves(1).accepts(0x40003c00, 0x40003c21));
    assert!(!Halves(1).accepts(0x40003c00, 0x40013c00));
    let output = Output {
        arena: [one, one].into_iter().flat_map(u32::to_le_bytes).collect(),
        precision: vec![Exact, F32],
    };
    let actual: Vec<_> = [one, one + 1]
        .into_iter()
        .flat_map(u32::to_le_bytes)
        .collect();
    let compare = |bytes| compare_words("buffer", &output.arena, bytes, Some(&output.precision));
    assert_eq!(
        compare(&actual),
        Comparison {
            exact: 1,
            tolerated: 1,
            mismatches: vec![]
        }
    );
    let both = [actual[4..].to_vec(), (one + 33).to_le_bytes().to_vec()].concat();
    let misses = compare(&both).mismatches;
    assert_eq!(misses.len(), 2);
    assert_eq!((misses[0].word, misses[0].tag), (0, Precision::Exact));
    assert_eq!((misses[1].word, misses[1].tag), (1, Precision::F32));
    assert_eq!(
        compare_words("image", &output.arena, &actual, None)
            .mismatches
            .len(),
        1
    );
}

#[test]
fn reciprocal_roots_log_exp_and_trig_use_turns() {
    let mut a = Asm::new();
    a.v_mov_lit(1, 4f32.to_bits());
    a.v_mov_lit(2, 0.25f32.to_bits());
    for (op, dst, src) in [
        (42, 3, 1),
        (46, 4, 1),
        (51, 5, 1),
        (39, 6, 1),
        (37, 7, 6),
        (53, 8, 2),
        (54, 9, 3),
    ] {
        a.push(vop1(op, dst, v(src)));
    }
    let w = run_code(a, 64);
    for (d, expected) in [0.25f32, 0.5, 2., 2., 4., 1.].into_iter().enumerate() {
        assert_eq!(w.v[d + 3][63], expected.to_bits());
    }
    assert_eq!(w.v[9][63], 0);
}

#[test]
fn trig_reduces_turns_before_scaling_and_preserves_negative_zero() {
    let eval = |op, bits| {
        let mut a = Asm::new();
        a.v_mov_lit(1, bits);
        a.push(vop1(op, 2, v(1)));
        run_code(a, 32).v[2][0]
    };
    for (x, sin, cos) in [
        (-0.0, -0.0f32, 1.0f32),
        (0.25, 1.0, 0.0),
        (-0.5, 0.0, -1.0),
        (0.75, -1.0, 0.0),
        (1.0, 0.0, 1.0),
        (-65504.0, 0.0, 1.0),
        (
            f32::NEG_INFINITY,
            f32::from_bits(0xffc0_0000),
            f32::from_bits(0xffc0_0000),
        ),
    ] {
        for (opcode, expected) in [(53, sin), (54, cos)] {
            assert_eq!(eval(opcode, x.to_bits()), expected.to_bits());
            assert_eq!(eval(opcode + 43, to_half(x)), to_half(expected));
        }
    }
    assert_eq!(eval(53, f32::MIN.to_bits()), 0);
}

#[test]
fn vop3p_halves_and_sdwa_preserve() {
    let mut a = Asm::new();
    a.v_mov_lit(1, 0x40003c00);
    a.v_mov_lit(2, 0x40004000);
    a.push(0xcc00_0000 | 15 << 16 | 1 << 14 | 3);
    a.push(v(1) | v(2) << 9 | 3 << 27);
    a.v_mov_lit(4, 0x12345678);
    a.push(vop1(V_MOV_B32, 4, 249));
    a.push(1 | 1 << 8 | 2 << 11 | 3 << 16 | 6 << 24);
    let w = run_code(a, 32);
    assert_eq!(w.v[3][0], 0x44004200);
    assert_eq!(w.v[4][0], 0x12344078);
}

#[test]
fn unsupported_and_truncated_instructions_do_not_complete() {
    for (code, want) in [
        (vec![0xf0000000, 0], Fault::UnsupportedOp("MIMG 0x0".into())),
        (vec![0xd4000000], Fault::Truncated),
        (vec![0xd5802547, 0x03fff113], Fault::Truncated),
    ] {
        assert!(
            matches!(dispatch(&code,compute(32),32,&[],[0;3],&mut memory(&mut[])),Err((0,f)) if f==want)
        );
    }
}

fn table_program(a: Asm, stride: u32) -> NativeProgram {
    use vesuvite_shader::{HwStage, ResourceType, RootParam, UsedResource};
    NativeProgram {
        stage: HwStage::Cs,
        wave64: false,
        vgprs: 3,
        layout: vec![
            RootParam {
                root: RootType::Constants,
                sgprs: 1,
                slot: 0,
                user_data: 0,
                table_offset_dwords: 0,
                base_register: 0,
            },
            RootParam {
                root: RootType::Table,
                sgprs: 1,
                slot: 1,
                user_data: 4,
                table_offset_dwords: 16,
                base_register: 2,
            },
        ],
        used: vec![UsedResource {
            kind: ResourceType::Uav,
            root: RootType::Table,
            table_offset_dwords: 16,
            lower_bound: 2,
            stride,
            dwords: 4,
            user_data: 4,
            slot: 1,
        }],
        io: StageIo::Cs(ComputeIo {
            threads: [64, 1, 1],
            rsrc2: 6 << 1,
        }),
        code: a.finish().into_iter().flat_map(u32::to_le_bytes).collect(),
    }
}

#[test]
fn mesh_dispatch_changes_only_yz_in_the_written_records() {
    let mut p = table_program(Asm::new(), 4);
    p.used[0].slot = 0;
    let f = Fixture::new(&p, crate::fixture::MESH_DISPATCH);
    let mut expected = Output {
        arena: vec![0xaa; REGION],
        precision: vec![Precision::Exact; REGION / 4],
    };
    let first = f.constant(1, 1) as usize;
    let end = first + f.constant(1, 0) as usize;
    let mut adapted = expected.arena.clone();
    for i in first..end {
        expected.arena[16 * i + 4..16 * i + 16].fill(0);
        adapted[16 * i + 4..16 * i + 16].copy_from_slice(&[1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0]);
    }
    crate::mesh_dispatch_abi(&f, &mut expected);
    assert_eq!(expected.arena, adapted);
}

#[test]
fn scatter_count_and_reverse_indices_produce_distinct_destinations() {
    for (hash, entry, count_word) in [
        (0x715d_a27a_0501_263f, 3, 0),
        (0x5ff1_c28e_b259_04c0, 4, 11),
    ] {
        let mut p = table_program(Asm::new(), 4);
        p.used[0].table_offset_dwords = 15 * 8;
        p.used.push(vesuvite_shader::UsedResource {
            table_offset_dwords: entry * 8,
            ..p.used[0].clone()
        });
        let f = Fixture::new(&p, hash);
        let word = |at| u32::from_le_bytes(f.arena[at..at + 4].try_into().unwrap());
        let count = word(f.table_offset(1, 15) + 4 * count_word);
        assert_eq!(count, 32);
        for lane in 0..count {
            let index = count - 1 - lane;
            let dest = word(f.table_offset(1, entry as usize) + 4 * index as usize);
            assert_eq!(dest & 0x7f_ffff, index);
        }
    }
}

#[test]
fn histogram_input_crosses_two_blocks_with_unambiguous_bucket_payloads() {
    let mut p = table_program(Asm::new(), 4);
    p.used.push(vesuvite_shader::UsedResource {
        table_offset_dwords: 0,
        ..p.used[0].clone()
    });
    let hash = 0xb131_7a69_b110_72be;
    let mut f = Fixture::new(&p, hash);
    assert!(crate::additional_input(hash, &mut f).is_some());
    let at = f.table_offset(1, 2) + f.constant(2, 0) as usize * 4;
    assert_eq!(&f.arena[at..at + 4], &513u32.to_le_bytes());
    let src = f.table_offset(1, 0);
    let mut buckets = [0; 256];
    for word in f.arena[src..src + 513 * 4].chunks_exact(4) {
        assert_eq!(word, &[word[3]; 4]);
        buckets[word[3] as usize] += 1;
    }
    assert_eq!(buckets[0], 3);
    assert_eq!(buckets[1..], [2; 255]);
}

#[test]
fn structured_views_expose_only_complete_records() {
    for stride in [1, 4, 76, 100, 200] {
        let f = Fixture::new(&table_program(Asm::new(), stride), 42);
        let view = &f.views[0];
        assert_eq!(view.byte_len(), u64::from(view.records() * stride));
        assert_eq!(view.byte_len(), u64::from(REGION as u32 / stride * stride));
    }
}

#[test]
fn root_constant_taints_only_float_consumers_of_a_flushed_subnormal() {
    let mut a = Asm::new();
    a.push2(smem(2, 8, 4, 64, NULL));
    a.push(vop1(V_MOV_B32, 1, int(0)));
    a.push(vop2(V_ADD_F32, 2, 0, 1));
    a.push(vop2(V_MUL_F32, 2, INLINE_ONE_F, 2));
    a.push(vop2(V_ADD_NC_U32, 1, 0, 1));
    for (src, offset) in [(2, 0), (1, 4)] {
        let [store, args] = mubuf(BUFFER_STORE_DWORD, src, 0, 8, int(0), offset, false, false);
        a.push2([store | 1 << 13, args]);
    }
    a.push(sopp(S_ENDPGM, 0));
    let p = table_program(a, 8);
    for hash in [0, 15] {
        let f = Fixture::new(&p, hash);
        let root = f.constant(0, 0);
        assert_eq!(root, hash as u32 + 1);
        let out = run(&p, &f).unwrap();
        assert_eq!(&out.arena[..4], &0u32.to_le_bytes());
        assert_eq!(&out.arena[4..8], &root.to_le_bytes());
        assert_eq!(&out.precision[..2], &[Precision::F32, Precision::Exact]);
        assert!(out.precision[0].accepts(0, root));
        assert!(!out.precision[1].accepts(root, root + 1));
    }
}

#[test]
fn dynamic_texel_alias_preserves_raw_byte_offsets_past_record_zero() {
    let mut a = Asm::new();
    a.push2(smem(2, 8, 4, 64, NULL));
    a.push2(mubuf_load(1, 0, 8, int(0), 128, false));
    a.push2(mubuf(BUFFER_STORE_DWORD, 1, 0, 8, int(0), 0, false, false));
    a.push(sopp(S_ENDPGM, 0));
    let p = table_program(a, 0);
    let mut f = Fixture::new(&p, 42);
    f.views[0].bind_texel(ash::vk::Format::R32_SFLOAT, false);
    assert_eq!(f.views[0].stride, 0);
    f.arena[128..132].copy_from_slice(&42u32.to_le_bytes());
    let out = run(&p, &f).unwrap();
    assert_eq!(out.arena[..4], 42u32.to_le_bytes());
}

#[test]
fn raw_program_reads_descriptor_table_and_writes_only_the_uav() {
    let mut a = Asm::new();
    a.push2(smem(2, 8, 4, 64, NULL));
    a.push(vop2(V_ADD_NC_U32, 2, 0, 0));
    let [store, args] = mubuf(BUFFER_STORE_DWORD, 2, 0, 8, int(0), 0, false, false);
    a.push2([store | 1 << 13, args]);
    a.push(sopp(S_ENDPGM, 0));
    let mut p = table_program(a, 4);
    let fixture = Fixture::new(&p, 42);
    let output = run(&p, &fixture).unwrap().arena;
    for (lane, word) in output[..256].chunks_exact(4).enumerate() {
        assert_eq!(word, (fixture.constant(0, 0) + lane as u32).to_le_bytes());
    }
    assert_eq!(&output[256..], &fixture.arena[256..]);
    assert!(
        fixture
            .arena
            .chunks_exact(4)
            .all(|x| !f32::from_le_bytes(x.try_into().unwrap()).is_subnormal())
    );
    p.layout[1].root = RootType::Descriptor;
    assert_eq!(run(&p, &fixture).unwrap_err(), (0, Fault::MissingRoot(1)));
}

#[test]
fn descriptor_heap_requires_an_explicitly_populated_slot() {
    let mut m = memory(&mut []);
    m.heap.insert(64, [7; 32]);
    assert_eq!(m.read(0, 4), Err(Fault::Unmapped(0)));
    assert_eq!(m.read(92, 4), Ok(0x07070707));
    assert_eq!(m.read(100, 4), Err(Fault::MissingDescriptor(96)));
    let mut w = Wave::new(compute(1), 32, 0, &[], [0; 3]);
    w.put64(0, 92);
    let [a, b] = smem(S_LOAD_DWORDX2, 8, 0, 0, NULL);
    assert_eq!(w.smem(&m, a, b), Err(Fault::MissingDescriptor(96)));
}

#[test]
fn typed_buffer_descriptor_matches_texel_numeric_and_record_size() {
    use crate::common::corpus_diff::{ImageTy, Numeric::*};
    for (numeric, format, expected) in [
        (Uint, 0, (20, 4)),
        (Sint, 0, (21, 4)),
        (Float, 0, (22, 4)),
        (Float, 3, (22, 4)),
        (Sint, 24, (21, 4)),
        (Uint, 33, (20, 4)),
        (Float, 1, (77, 16)),
        (Sint, 21, (76, 16)),
        (Uint, 30, (75, 16)),
    ] {
        let ty = ImageTy {
            dim: 5,
            depth: 0,
            arrayed: false,
            ms: false,
            numeric,
            format,
        };
        let vk = crate::fixture::texel_format(ty);
        for stride in [0, 1, 16] {
            let mut fixture = Fixture::new(&table_program(Asm::new(), stride), 42);
            let view = &mut fixture.views[0];
            view.bind_texel(vk, true);
            assert_eq!(buffer_format(view.texel).unwrap(), expected.0);
            assert_eq!(view.stride, if stride == 0 { expected.1 } else { stride });
        }
    }
}

#[test]
fn nop_literal_and_getpc_address_the_original_code() {
    let code = [
        0xd5802547,
        0x03fff113,
        0xd48887db,
        sop1(31, 4, 0),
        smem(0, 8, 4, 12, NULL)[0],
        smem(0, 8, 4, 12, NULL)[1],
        sopp(S_ENDPGM, 0),
        0xcafe_babe,
    ];
    let bytes = code
        .iter()
        .flat_map(|w| w.to_le_bytes())
        .collect::<Vec<_>>();
    let mut m = memory(&mut []);
    m.code = &bytes;
    let waves = dispatch(&code, compute(32), 32, &[], [0; 3], &mut m).unwrap();
    assert_eq!(waves[0].get64(4), CODE + 16);
    assert_eq!(waves[0].s[8], 0xcafe_babe);
}

#[test]
fn compare_x_only_changes_exec_and_cndmask_uses_saved_vcc() {
    let mut a = Asm::new();
    a.push(vopc(V_CMP_LT_U32, int(7), 0));
    a.push(vopc(V_CMPX_GT_U32, int(40), 0));
    a.push(vop1(V_MOV_B32, 1, int(1)));
    a.push(vop2(V_CNDMASK_B32, 2, int(2), 1));
    let w = run_code(a, 64);
    assert_eq!(w.exec(), (1 << 40) - 1);
    assert_eq!(w.get64(super::VCC), !255);
    assert_eq!((w.v[2][0], w.v[2][39], w.v[2][40]), (2, 1, 0));
}

#[test]
fn fused_rounding_bit_fields_permute_and_lane_carry() {
    let mut a = Asm::new();
    a.v_mov_lit(1, 0x3f80_0001);
    a.v_mov_lit(2, 0x3f7f_fffe);
    a.push2(vop3(V3_FMA_F32, 3, v(1), v(2), INLINE_NEG_ONE_F));
    a.push2(vop3(321, 4, v(1), v(2), INLINE_NEG_ONE_F));
    a.v_mov_lit(5, 0x0706_0100);
    a.push2(vop3(836, 6, v(1), v(2), v(5)));
    a.push2(vop3(328, 7, v(5), int(16), int(4)));
    a.push2(vop3b(V3_ADD_CO_U32, 8, 10, neg(1), v(0), 0, false));
    let w = run_code(a, 64);
    assert_eq!(w.v[3][0], (-2f32.powi(-46)).to_bits());
    assert_eq!(w.v[4][0], 0);
    assert_eq!(w.v[6][0], 0x3f80_fffe);
    assert_eq!(w.v[7][0], 6);
    assert_eq!(w.get64(10), !1);
}

#[test]
fn ds_immediate_offset_wraps_mod_32_while_multidword_tail_stays_nonwrapping() {
    let mut a = Asm::new();
    a.v_mov_lit(1, 0xffff_ff70);
    a.v_mov_lit(2, 0xdead_beef);
    a.push2(ds(DS_WRITE_B32, 0, 1, 2, 0xac));
    a.push2(ds(DS_READ_B32, 3, 1, 0, 0xac));
    let mut code = a.finish();
    code.push(sopp(S_ENDPGM, 0));
    let mut m = memory(&mut []);
    let w = dispatch(&code, compute(32), 32, &[], [0; 3], &mut m)
        .unwrap()
        .remove(0);
    assert_eq!(u32::from_le_bytes(m.lds[28..32].try_into().unwrap()), 0xdead_beef);
    assert_eq!(w.v[3][0], 0xdead_beef);

    let mut b = Asm::new();
    b.v_mov_lit(1, 0xffff_ffec);
    b.v_mov_lit(2, 0x1111_2222);
    b.v_mov_lit(3, 0x3333_4444);
    b.push2(ds(77, 0, 1, 2, 0x10));
    let mut code_b = b.finish();
    code_b.push(sopp(S_ENDPGM, 0));
    let mut mb = memory(&mut []);
    let err = match dispatch(&code_b, compute(32), 32, &[], [0; 3], &mut mb) {
        Ok(_) => panic!("expected unmapped fault on wrapping multi-dword DS write"),
        Err((_, fault)) => fault,
    };
    assert_eq!(err, Fault::Unmapped(0xffff_fffc));
    assert_eq!(u32::from_le_bytes(mb.lds[0..4].try_into().unwrap()), 0);
}
