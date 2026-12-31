use std::collections::BTreeMap;

use vesuvite_shader::HwStage;
use vesuvite_shader::native::{ComputeIo, NativeProgram, RootParam, RootType, StageIo};

use super::super::catalog::{ShaderCatalog, discover_shader_catalog_path};
use super::SkipReason;
use super::isa_scan::scan;
use super::program::{WGP_MODE, launch_program, native_launch};

const ENDPGM: u32 = 0xbf81_0000;

fn bytes(words: &[u32]) -> Vec<u8> {
    words.iter().flat_map(|w| w.to_le_bytes()).collect()
}

fn program(rsrc2: u32) -> NativeProgram {
    NativeProgram {
        stage: HwStage::Cs,
        wave64: false,
        vgprs: 9,
        layout: Vec::new(),
        used: Vec::new(),
        io: StageIo::Cs(ComputeIo { rsrc2, threads: [8, 8, 1] }),
        code: bytes(&[ENDPGM]),
    }
}

#[test]
fn unsafe_and_unreproducible_instructions_are_named_and_refused() {
    let refused: [(&str, &[u32]); 18] = [
        ("ds_add_u32", &[0xd802_0000, 0x0000_0100]),
        ("ds_ordered_count", &[0xd8fe_0000, 0x0000_0001]),
        ("ds_gws_barrier", &[0xd876_0000, 0]),
        ("s_sendmsg", &[0xbf90_0001]),
        ("s_trap", &[0xbf92_0001]),
        ("s_setreg_b32", &[0xb980_f803]),
        ("s_setreg_imm32_b32", &[0xba80_3b01, 0xff]),
        ("s_getreg_b32", &[0xb900_f802]),
        ("scratch_load_dword", &[0xdc30_4000, 0x007d_0001]),
        ("s_memtime", &[0xf490_0000, 0]),
        ("s_setpc_b64", &[0xbe80_2000]),
        ("image_bvh_intersect_ray", &[0xf198_9f01, 0x0000_0400]),
        ("v_mac_f32", &[0x3e0c_1614]),
        ("v_mac_f32", &[0xd51f_0002, 0x4002_1113]),
        ("v_madak_f32", &[0x4234_34f5, 0x4040_0000]),
        ("v_mad_f32", &[0xd541_0034, 0x253a_4521]),
        ("Exp", &[0xf800_180f, 0]),
        ("undecodable", &[0xffff_ffff]),
    ];
    for (name, words) in refused {
        let code = [&[0xbf80_0000][..], words, &[ENDPGM]].concat();
        let absent = ["image_bvh", "v_mac", "v_mad"].iter().any(|p| name.starts_with(p));
        match scan(&bytes(&code), false, 256) {
            Err(SkipReason::ForbiddenInstruction(why)) if !absent => {
                assert!(why.to_lowercase().contains(&name.to_lowercase()), "{name}: {why}");
                assert!(why.contains("0x4") || why.contains("undecodable"), "{name}: {why}");
            }
            Err(SkipReason::UnsupportedOpcode(why)) if absent => {
                assert!(why.to_lowercase().contains(&name.to_lowercase()), "{name}: {why}");
                assert!(why.contains("0x4") || why.contains("undecodable"), "{name}: {why}");
            }
            other => panic!("{name}: {other:?}"),
        }
    }
}

#[test]
fn title_idioms_pass_the_scan() {
    let code = [
        0xd580_3a03, 0x03ff_1d46, 0xe5fc_466e, // the hash-carrying v_nop
        0xba80_f814, 0, // s_setreg_imm32_b32 FLAT_SCRATCH_LO
        0xba80_f815, 0x400, // s_setreg_imm32_b32 FLAT_SCRATCH_HI
        0xba80_0881, 0, // s_setreg_imm32_b32 MODE[3:2]
        ENDPGM,
    ];
    assert!(!scan(&bytes(&code), true, 1).unwrap().raw_memory);
    let global = bytes(&[0xdc30_8000, 0x007d_0002, ENDPGM]);
    assert!(scan(&global, false, 4).unwrap().raw_memory);
    assert!(matches!(scan(&global, false, 3), Err(SkipReason::LaunchState(_))), "v3 of a three-VGPR program");
}

#[test]
fn a_far_jump_is_followed_to_the_code_behind_it() {
    let jump = |delta, target: &[u32]| {
        let mut code = vec![0xbe80_1f00, 0x8000_ff00, delta, 0x8201_8001, 0xbe80_2000, 0xffff_ffff];
        code.extend(target);
        scan(&bytes(&code), false, 1)
    };
    jump(20, &[ENDPGM]).unwrap();
    match jump(20, &[0xbf90_0001, ENDPGM]) {
        Err(SkipReason::ForbiddenInstruction(why)) => assert!(why.starts_with("s_sendmsg at 0x18"), "{why}"),
        other => panic!("{other:?}"),
    }
}

#[test]
fn launch_state_the_oracle_does_not_set_up_is_refused() {
    let guest = 12 << 1 | 1 << 7 | 1 << 8 | 1 << 10 | 2 << 11 | 5 << 15;
    let l = launch_program(program(guest)).unwrap();
    assert_eq!((l.rsrc2, l.user_sgprs, l.threads, l.spilled), (guest, 12, [8, 8, 1], false));
    assert_eq!((l.rsrc1 & 0x3f, l.rsrc1 >> 12 & 0xff), (1, 0xc0), "nine VGPRs in blocks of eight");
    for bad in [1, 1 << 6, 1 << 13, 1 << 24, 1 << 30, 3 << 11, 17 << 1] {
        assert!(matches!(launch_program(program(guest & !(0x1f << 1) | bad)), Err(SkipReason::LaunchState(_))), "{bad:#x}");
    }
    let root = |user_data| RootParam {
        root: RootType::Table,
        table_offset_dwords: 0,
        sgprs: 1,
        base_register: 0,
        user_data,
        slot: 0,
    };
    let with = |user_data| launch_program(NativeProgram { layout: vec![root(user_data)], ..program(guest) });
    assert!(!with(11).unwrap().spilled);
    assert!(matches!(with(12), Err(SkipReason::LaunchState(_))));
    assert!(with(16).unwrap().spilled);
    let pixel = NativeProgram { stage: HwStage::Ps, ..program(guest) };
    assert!(matches!(launch_program(pixel), Err(SkipReason::NoNativeProgram(_))));
}

#[test]
fn a_title_group_runs_on_one_cu_and_must_fit_it() {
    let of = |wave64, vgprs, threads| {
        let io = StageIo::Cs(ComputeIo { rsrc2: 0, threads });
        launch_program(NativeProgram { wave64, vgprs, io, ..program(0) })
    };
    for wave64 in [false, true] {
        assert_eq!(of(wave64, 9, [8, 8, 1]).unwrap().rsrc1 & WGP_MODE, 0);
    }
    for (wave64, vgprs, threads) in [(false, 64, [1024, 1, 1]), (true, 64, [32, 32, 1]), (true, 256, [64, 4, 1]), (false, 256, [64, 1, 4])] {
        assert!(of(wave64, vgprs, threads).is_ok(), "{wave64} {vgprs} {threads:?}");
        let why = of(wave64, vgprs, [threads[0] + 64, threads[1], threads[2]]).unwrap_err();
        assert!(matches!(&why, SkipReason::LaunchState(w) if w.contains("on a SIMD")), "{why}");
    }
}

#[test]
#[ignore = "reads the live shader corpus"]
fn corpus_launch_census() {
    let catalog = ShaderCatalog::load(&discover_shader_catalog_path(), None).expect("shader corpus");
    let (mut compute, mut admitted, mut raw, mut from_pc, mut spilled) = (0usize, 0usize, 0usize, 0usize, 0usize);
    let mut refused: BTreeMap<String, usize> = BTreeMap::new();
    for range in catalog.by_hash.values() {
        match native_launch(&catalog.data[range.clone()]) {
            Ok(l) => {
                admitted += 1;
                let code = vesuvite_shader::gfx10::decode(&l.code).unwrap();
                assert!(code.iter().all(|i| i.name() != Some("buffer_gl0_inv")), "a program that expects its group on two CUs");
                if l.facts.raw_memory {
                    let named = |n: &str| code.iter().filter(|i| i.name() == Some(n)).count();
                    raw += 1;
                    // One `s_getpc_b64` per far jump; any more take the address of a constant table.
                    from_pc += usize::from(named("s_getpc_b64") > named("s_setpc_b64"));
                }
                spilled += usize::from(l.spilled);
            }
            Err(SkipReason::NoNativeProgram(why)) => {
                assert!(why.starts_with("the native program is a "), "{why}");
                continue;
            }
            Err(e) => {
                let e = e.to_string();
                *refused.entry(e.split(" at 0x").next().unwrap().to_owned()).or_default() += 1;
            }
        }
        compute += 1;
    }
    println!("{compute} compute programs of {}: {admitted} admitted, {raw} with raw pointers ({from_pc} to their own constant tables), {spilled} spilled", catalog.by_hash.len());
    println!("first refusals: {refused:#?}");
    assert!(admitted > 0);
}
