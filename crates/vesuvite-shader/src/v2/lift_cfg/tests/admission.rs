use super::*;

#[test]
fn corpus_mnemonics_have_live_owner() {
    const CORPUS: &[(E, &str)] = &[
        (
            E::Ds,
            "ds_add_rtn_u32 ds_add_u32 ds_and_b32 ds_bpermute_b32 ds_cmpst_rtn_b32 ds_max_i32 ds_max_u32 ds_min_u32 ds_or_b32 ds_read2_b32 ds_read2st64_b32 ds_read_b32 ds_read_u16 ds_read_u16_d16_hi ds_swizzle_b32 ds_write2_b32 ds_write2st64_b32 ds_write_b16 ds_write_b16_d16_hi ds_write_b32 ds_wrxchg_rtn_b32",
        ),
        (E::Exp, "exp"),
        (
            E::Global,
            "global_load_dword global_load_dwordx2 global_load_dwordx3 global_load_dwordx4 global_load_ushort",
        ),
        (
            E::Mimg,
            "image_atomic_add image_atomic_cmpswap image_atomic_or image_atomic_umax image_atomic_umin image_bvh64_intersect_ray image_bvh_intersect_ray image_gather4_l image_gather4_l_o image_gather4_lz image_gather4_lz_o image_get_lod image_get_resinfo image_load image_load_mip image_sample image_sample_b image_sample_c_lz image_sample_d image_sample_d_cl image_sample_l image_sample_lz image_store",
        ),
        (
            E::Mtbuf,
            "tbuffer_load_format_x tbuffer_load_format_xy tbuffer_load_format_xyz tbuffer_load_format_xyzw",
        ),
        (
            E::Mubuf,
            "buffer_atomic_add buffer_atomic_and buffer_atomic_cmpswap buffer_atomic_or buffer_atomic_smax buffer_atomic_smin buffer_atomic_swap buffer_atomic_umax buffer_atomic_umin buffer_load_dword buffer_load_dwordx2 buffer_load_dwordx3 buffer_load_dwordx4 buffer_load_format_d16_x buffer_load_format_d16_xyzw buffer_load_format_x buffer_load_format_xy buffer_load_format_xyz buffer_load_format_xyzw buffer_store_dword buffer_store_dwordx2 buffer_store_dwordx3 buffer_store_dwordx4 buffer_store_format_d16_xyzw buffer_store_format_xyzw",
        ),
        (
            E::Smem,
            "s_buffer_load_dword s_buffer_load_dwordx16 s_buffer_load_dwordx2 s_buffer_load_dwordx4 s_buffer_load_dwordx8 s_load_dword s_load_dwordx2 s_load_dwordx4 s_load_dwordx8",
        ),
        (
            E::Sop1,
            "s_abs_i32 s_and_saveexec_b32 s_and_saveexec_b64 s_andn2_wrexec_b32 s_andn2_wrexec_b64 s_bcnt1_i32_b32 s_bcnt1_i32_b64 s_bitset0_b32 s_bitset1_b32 s_brev_b32 s_ff1_i32_b32 s_ff1_i32_b64 s_flbit_i32_b32 s_getpc_b64 s_mov_b32 s_mov_b64 s_not_b32 s_not_b64 s_or_saveexec_b32 s_or_saveexec_b64 s_setpc_b64 s_swappc_b64 s_wqm_b32 s_wqm_b64",
        ),
        (
            E::Sop2,
            "s_add_i32 s_add_u32 s_addc_u32 s_and_b32 s_and_b64 s_andn2_b32 s_andn2_b64 s_ashr_i32 s_bfe_i32 s_bfe_u32 s_bfm_b32 s_cselect_b32 s_cselect_b64 s_lshl_b32 s_lshl_b64 s_lshr_b32 s_lshr_b64 s_max_i32 s_max_u32 s_min_i32 s_min_u32 s_mul_hi_u32 s_mul_i32 s_or_b32 s_or_b64 s_orn2_b32 s_sub_i32 s_sub_u32 s_subb_u32 s_xor_b32 s_xor_b64",
        ),
        (
            E::Sopc,
            "s_cmp_eq_u32 s_cmp_eq_u64 s_cmp_ge_i32 s_cmp_ge_u32 s_cmp_gt_i32 s_cmp_gt_u32 s_cmp_le_i32 s_cmp_le_u32 s_cmp_lg_u32 s_cmp_lg_u64 s_cmp_lt_i32 s_cmp_lt_u32",
        ),
        (
            E::Sopk,
            "s_addk_i32 s_cmpk_eq_i32 s_cmpk_eq_u32 s_cmpk_gt_i32 s_cmpk_gt_u32 s_cmpk_lg_i32 s_cmpk_lt_i32 s_cmpk_lt_u32 s_movk_i32 s_mulk_i32 s_setreg_imm32_b32 s_waitcnt_vscnt",
        ),
        (
            E::Sopp,
            "s_barrier s_branch s_cbranch_execnz s_cbranch_execz s_cbranch_scc0 s_cbranch_scc1 s_cbranch_vccnz s_cbranch_vccz s_endpgm s_inst_prefetch s_nop s_sendmsg s_waitcnt",
        ),
        (
            E::Vintrp,
            "v_interp_mov_f32 v_interp_p1_f32 v_interp_p2_f32",
        ),
        (
            E::Vop1,
            "v_bfrev_b32 v_ceil_f32 v_cos_f16 v_cos_f32 v_cvt_f16_f32 v_cvt_f32_f16 v_cvt_f32_f64 v_cvt_f32_i32 v_cvt_f32_u32 v_cvt_f32_ubyte0 v_cvt_f32_ubyte1 v_cvt_f32_ubyte2 v_cvt_f32_ubyte3 v_cvt_i32_f32 v_cvt_u32_f32 v_exp_f16 v_exp_f32 v_ffbh_i32 v_ffbh_u32 v_ffbl_b32 v_floor_f32 v_fract_f32 v_log_f32 v_mov_b32 v_movreld_b32 v_movrels_b32 v_nop v_not_b32 v_rcp_f16 v_rcp_f32 v_rcp_iflag_f32 v_readfirstlane_b32 v_rndne_f32 v_rsq_f16 v_rsq_f32 v_sin_f16 v_sin_f32 v_sqrt_f16 v_sqrt_f32 v_swap_b32 v_trunc_f16 v_trunc_f32",
        ),
        (
            E::Vop2,
            "v_add_co_ci_u32 v_add_f16 v_add_f32 v_add_nc_u32 v_and_b32 v_ashrrev_i32 v_cndmask_b32 v_cvt_pkrtz_f16_f32 v_fmaak_f32 v_fmac_f16 v_fmac_f32 v_lshlrev_b32 v_lshrrev_b32 v_mac_f32 v_madak_f32 v_max_f16 v_max_f32 v_max_i32 v_max_u32 v_min_f16 v_min_f32 v_min_i32 v_min_u32 v_mul_f16 v_mul_f32 v_mul_i32_i24 v_mul_legacy_f32 v_mul_u32_u24 v_or_b32 v_sub_co_ci_u32 v_sub_f16 v_sub_f32 v_sub_nc_u32 v_subrev_co_ci_u32 v_subrev_f32 v_subrev_nc_u32 v_xnor_b32 v_xor_b32",
        ),
        (
            E::Vop3,
            "v_add3_u32 v_add_co_ci_u32 v_add_co_u32 v_add_f16 v_add_f32 v_add_f64 v_add_lshl_u32 v_add_nc_u16 v_add_nc_u32 v_alignbit_b32 v_alignbyte_b32 v_and_b32 v_and_or_b32 v_bcnt_u32_b32 v_bfe_i32 v_bfe_u32 v_bfi_b32 v_bfm_b32 v_cmp_class_f32 v_cmp_eq_f32 v_cmp_eq_i32 v_cmp_eq_u32 v_cmp_eq_u64 v_cmp_ge_f32 v_cmp_ge_i32 v_cmp_ge_u32 v_cmp_gt_f16 v_cmp_gt_f32 v_cmp_gt_i32 v_cmp_gt_u32 v_cmp_le_f32 v_cmp_le_i32 v_cmp_le_u32 v_cmp_lg_f32 v_cmp_lt_f16 v_cmp_lt_f32 v_cmp_lt_i32 v_cmp_lt_u32 v_cmp_ne_u32 v_cmp_ne_u64 v_cmp_neq_f16 v_cmp_neq_f32 v_cmp_nge_f32 v_cmp_ngt_f32 v_cmp_nle_f32 v_cmp_nlt_f16 v_cmp_nlt_f32 v_cmpx_eq_f32 v_cmpx_ge_f32 v_cmpx_gt_f32 v_cmpx_le_f32 v_cmpx_lt_f32 v_cmpx_neq_f32 v_cmpx_ngt_f32 v_cndmask_b32 v_cos_f32 v_cubeid_f32 v_cubema_f32 v_cubesc_f32 v_cubetc_f32 v_cvt_f16_f32 v_cvt_f32_f16 v_cvt_f32_i32 v_cvt_f32_u32 v_cvt_f32_ubyte0 v_cvt_i32_f32 v_cvt_pk_u8_f32 v_cvt_u32_f32 v_exp_f32 v_floor_f32 v_fma_f16 v_fma_f32 v_fmac_f32 v_fract_f32 v_interp_p1ll_f16 v_interp_p2_f16 v_log_f32 v_lshl_add_u32 v_lshl_or_b32 v_lshlrev_b32 v_lshlrev_b64 v_lshrrev_b16 v_lshrrev_b32 v_mac_f32 v_mad_f32 v_mad_i32_i24 v_mad_legacy_f32 v_mad_u32_u24 v_max3_f32 v_max3_u32 v_max_f16 v_max_f32 v_mbcnt_hi_u32_b32 v_mbcnt_lo_u32_b32 v_med3_f16 v_med3_f32 v_med3_i32 v_med3_u32 v_min3_f32 v_min3_u32 v_min_f32 v_mul_f16 v_mul_f32 v_mul_hi_i32 v_mul_hi_u32 v_mul_i32_i24 v_mul_legacy_f32 v_mul_lo_u32 v_mul_u32_u24 v_nop v_or3_b32 v_or_b32 v_pack_b32_f16 v_perm_b32 v_permlanex16_b32 v_rcp_f32 v_rcp_iflag_f32 v_readlane_b32 v_rsq_f32 v_sin_f32 v_sqrt_f32 v_sub_co_ci_u32 v_sub_f16 v_sub_f32 v_subrev_co_ci_u32 v_subrev_f32 v_subrev_nc_u32 v_trunc_f32 v_writelane_b32 v_xad_u32 v_xor_b32",
        ),
        (
            E::Vop3p,
            "v_fma_mix_f32 v_fma_mixhi_f16 v_fma_mixlo_f16 v_pk_add_f16 v_pk_fma_f16 v_pk_lshlrev_b16 v_pk_lshrrev_b16 v_pk_max_f16 v_pk_min_f16 v_pk_mul_f16",
        ),
        (
            E::Vopc,
            "v_cmp_eq_f16 v_cmp_eq_f32 v_cmp_eq_u16 v_cmp_eq_u32 v_cmp_eq_u64 v_cmp_ge_f32 v_cmp_ge_i32 v_cmp_ge_u32 v_cmp_gt_f16 v_cmp_gt_f32 v_cmp_gt_i32 v_cmp_gt_u32 v_cmp_le_f16 v_cmp_le_f32 v_cmp_le_i32 v_cmp_le_u32 v_cmp_lg_f32 v_cmp_lt_f16 v_cmp_lt_f32 v_cmp_lt_i32 v_cmp_lt_u32 v_cmp_ne_u32 v_cmp_neq_f16 v_cmp_neq_f32 v_cmp_nge_f32 v_cmp_ngt_f32 v_cmp_nle_f32 v_cmp_nlt_f32 v_cmpx_eq_f16 v_cmpx_eq_f32 v_cmpx_eq_i32 v_cmpx_eq_u32 v_cmpx_eq_u64 v_cmpx_ge_f16 v_cmpx_ge_f32 v_cmpx_ge_i32 v_cmpx_ge_u32 v_cmpx_gt_f16 v_cmpx_gt_f32 v_cmpx_gt_i32 v_cmpx_gt_u32 v_cmpx_le_f32 v_cmpx_le_i32 v_cmpx_le_u32 v_cmpx_lg_f32 v_cmpx_lt_f16 v_cmpx_lt_f32 v_cmpx_lt_i32 v_cmpx_lt_u32 v_cmpx_lt_u64 v_cmpx_ne_u16 v_cmpx_ne_u32 v_cmpx_ne_u64 v_cmpx_neq_f32 v_cmpx_nge_f32 v_cmpx_ngt_f32 v_cmpx_nle_f32 v_cmpx_nlt_f32",
        ),
    ];
    let mut n = 0;
    for &(enc, names) in CORPUS {
        for name in names.split(' ') {
            n += 1;
            let owner = owner_of(&named(enc, name));
            assert!(
                !matches!(owner, Owner::Refuse(_)),
                "{enc:?} {name}: {owner:?}"
            );
        }
    }
    assert_eq!(n, 462);
}

#[test]
fn admission_is_total_over_every_table_opcode() {
    let encodings = [
        E::Sop2,
        E::Sopk,
        E::Sop1,
        E::Sopc,
        E::Sopp,
        E::Smem,
        E::Vop2,
        E::Vop1,
        E::Vopc,
        E::Vop3,
        E::Vop3p,
        E::Vintrp,
        E::Ds,
        E::Mubuf,
        E::Mtbuf,
        E::Mimg,
        E::Exp,
        E::Flat,
        E::Global,
        E::Scratch,
    ];
    let mut seen = 0;
    for enc in encodings {
        for opcode in 0..1024u16 {
            let inst = gfx10::Instruction {
                offset: 0,
                encoding: enc,
                opcode,
                words: vec![0; 4],
            };
            if inst.name().is_none() {
                continue;
            }
            seen += 1;
            for w64 in [false, true] {
                let adm = admit(&inst, &inst.fields(w64), &DefClasses::default());
                if !matches!(adm.site, Owner::A | Owner::B | Owner::C | Owner::D) {
                    assert!(
                        adm.defs.is_empty() && adm.effects.is_empty(),
                        "{:?}",
                        inst.name()
                    );
                }
            }
        }
    }
    assert!(seen > 900, "{seen}");
}

#[test]
fn admission_rows_on_real_words() {
    let none = DefClasses::default();
    let (i, f) = decoded(&[sopk(0x17, 125, 0)], false);
    assert_eq!(i.name(), Some("s_waitcnt_vscnt"));
    assert_eq!(admit(&i, &f, &none).site, Owner::Nop);
    let (i, f) = decoded(&[vop1(0, 0, 0)], true);
    assert_eq!(admit(&i, &f, &none).site, Owner::Nop);
    let (i, f) = decoded(&[vop2(1, 0, V + 1, 2)], true);
    let p = plan(&i, &f, &none);
    assert!(p.uses.contains(&(
        Operand::Src(2),
        Reg::Op(gfx10::Operand::Scalar {
            code: 106,
            dwords: 2
        }),
        Want::Mask
    )));
    let (i, f) = decoded(&vop3(0x30f, 0x600, [V + 1, V + 2, 0]), false);
    let carry = admit(&i, &f, &none)
        .defs
        .into_iter()
        .find(|d| d.operand == Operand::Carry);
    assert_eq!(carry.map(|d| d.class), Some(DefClass::Mask));
    let (i, f) = decoded(&vop3(0x16f, 0, [V + 1, V + 2, V + 3]), false);
    assert!(
        admit(&i, &f, &none)
            .uses
            .contains(&Operand::Implicit(Implicit::Vcc))
    );
    let (i, f) = decoded(&[0xC800_0000 | 5 << 18 | 1 << 16 | 3], true);
    assert_eq!(i.name(), Some("v_interp_p2_f32"));
    let a = admit(&i, &f, &none);
    assert_eq!(a.site, Owner::D);
    assert_eq!(
        a.uses,
        [
            Operand::Src(0),
            Operand::Dst(0),
            Operand::Implicit(Implicit::M0)
        ]
    );
    assert_eq!(owner_of(&named(E::Mubuf, "buffer_gl0_inv")), Owner::Nop);
    let (i, f) = decoded(&[sop2(0x11, 0, 106, 4)], true);
    let mut mask = DefClasses::default();
    mask.set(0, Operand::Dst(0), DefClass::Mask);
    let a = admit(&i, &f, &mask);
    assert_eq!((a.site, a.defs[0].class), (Owner::B, DefClass::Mask));
    assert_eq!(admit(&i, &f, &none).defs[0].class, DefClass::Data);
}

#[test]
fn scc0_scc1_polarity_matches_own_bits() {
    for (opc, taken_when_set) in [(5, true), (4, false)] {
        let s = lift(&cs(
            false,
            &[sopc(7, 0, 1), sopp(opc, 1), sop1(3, 2, 128), END],
        ))
        .unwrap();
        let scc = def_of(site_at(&s, 0), Operand::Implicit(Implicit::Scc));
        let Terminator::If { condition, yes, no } = &s.module.blocks[0].terminator else {
            panic!("{:?}", s.module.blocks[0].terminator)
        };
        assert_eq!(strip(&s, *condition), scc);
        let fall = site_at(&s, 8).block;
        let (taken, not_taken) = if taken_when_set { (yes, no) } else { (no, yes) };
        assert_eq!(not_taken.to, fall);
        assert_ne!(taken.to, fall);
        sealed(s);
    }
}

#[test]
fn vccz_tests_all_bits_not_exec_masked() {
    let s = lift(&cs(
        true,
        &[vopc(0xc4, V, 1), sopp(6, 1), vop1(1, 2, V + 3), END],
    ))
    .unwrap();
    let vcc = def_of(site_at(&s, 0), Operand::Dst(0));
    let Terminator::If { condition, yes, no } = &s.module.blocks[0].terminator else {
        panic!()
    };
    assert!(matches!(op(&s, *condition), Op::Mask(MaskOp::Any, _)));
    assert_eq!(arg(&s, *condition, 0), vcc);
    assert_eq!(yes.to, site_at(&s, 8).block);
    assert_ne!(no.to, yes.to);
    sealed(s);
}

#[test]
fn with_placed_places_site_slots_and_restores_the_blocks() {
    let mut s = lift(&cs(
        true,
        &[vopc(0xc4, V, 1), sopp(6, 1), vop1(1, 2, V + 3), END],
    ))
    .unwrap();
    let before: Vec<Vec<ValueId>> =
        s.module.blocks.iter().map(|b| b.instructions.clone()).collect();
    let slots: Vec<(usize, ValueId)> = s
        .sites
        .iter()
        .flat_map(|site| {
            let values = site.defs.iter().map(|d| d.value);
            values.chain(site.effects.iter().map(|e| e.value)).map(|v| (site.block.0, v))
        })
        .collect();
    assert!(!slots.is_empty());
    s.with_placed(|m| {
        for (b, old) in before.iter().enumerate() {
            assert_eq!(&m.blocks[b].instructions[..old.len()], &old[..], "placed after block {b}'s own");
        }
        for &(b, v) in &slots {
            assert!(m.blocks[b].instructions.contains(&v), "{v:?} in block {b}");
        }
    });
    let after: Vec<Vec<ValueId>> =
        s.module.blocks.iter().map(|b| b.instructions.clone()).collect();
    assert_eq!(after, before);
    let unwound = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        s.with_placed(|_| panic!("unwind through the view"))
    }));
    assert!(unwound.is_err());
    let after: Vec<Vec<ValueId>> =
        s.module.blocks.iter().map(|b| b.instructions.clone()).collect();
    assert_eq!(after, before, "the guard restores the blocks on unwind");
    sealed(s);
}

