use std::collections::BTreeMap;

use vesuvite_shader::HwStage;
use vesuvite_shader::gfx10::{self, Encoding};
use vesuvite_shader::native::{ComputeIo, NativeProgram, StageIo};

use super::super::catalog::{ShaderCatalog, discover_shader_catalog_path};
use super::SkipReason;
use super::program::{launch_program, native_launch, rewritten_mad_launch, rewritten_mad_program};
use super::rewrite::{RewriteStats, Rewritten, check, rewrite_mads};

const NOP: u32 = 0xbf80_0000;
const BRANCH: u32 = 0xbf82_0000;
const ENDPGM: u32 = 0xbf81_0000;
pub(super) const K: u32 = 0x3f8c_cccd;
/// `v_mad_f32 v5, v1, v2, v3`.
const MAD: [u32; 2] = [0xd541_0005, 0x040e_0501];
/// `v_mac_f32_e32 v5, v1, v2`, which needs a scratch VGPR.
pub(super) const MAC: u32 = 0x3e0a_0501;
/// `v_madmk_f32 v5, v1, 2.0, v2`.
const MADMK: [u32; 2] = [0x400a_0501, 0x4000_0000];

pub(super) fn bytes(words: &[u32]) -> Vec<u8> {
    words.iter().flat_map(|w| w.to_le_bytes()).collect()
}

pub(super) fn dwords(bytes: &[u8]) -> Vec<u32> {
    bytes.as_chunks::<4>().0.iter().map(|b| u32::from_le_bytes(*b)).collect()
}

fn rewrite(code: &[u32], vgprs: u16) -> Result<Rewritten, SkipReason> {
    rewrite_mads(&bytes(code), true, vgprs, vgprs)
}

fn assert_refused(code: &[u32], vgprs: u16, why: &str) {
    match rewrite(code, vgprs) {
        Err(SkipReason::MadRewrite(e)) => assert!(e.contains(why), "{why}: {e}"),
        other => panic!("{why}: {:x?}", other.map(|r| dwords(&r.code))),
    }
}

pub(super) fn program(code: &[u32], vgprs: u16, rsrc2: u32, threads: [u32; 3]) -> NativeProgram {
    NativeProgram {
        stage: HwStage::Cs,
        wave64: true,
        vgprs,
        layout: Vec::new(),
        used: Vec::new(),
        io: StageIo::Cs(ComputeIo { rsrc2, threads }),
        code: bytes(code),
    }
}

/// `(site, multiplication, addition, whether v6 holds the product)`.
pub(super) type Form = (&'static [u32], &'static [u32], &'static [u32], bool);

/// The sites as LLVM 23 `llvm-mc` encodes them for gfx1010, the stubs as it does for gfx1036.
pub(super) const FORMS: [Form; 24] = [
    // v_mad_f32 v5, v1, v2, v3
    (&MAD, &[0xd508_0005, 0x0202_0501], &[0xd503_0005, 0x0202_0705], false),
    // v_mad_f32 v5, -|v1|, |s2|, -v3 clamp mul:4
    (&[0xd541_8305, 0xb40c_0501], &[0xd508_0305, 0x2200_0501], &[0xd503_8005, 0x5202_0705], false),
    // v_mad_f32 v5, -v1, |v2|, -|v5| mul:2
    (&[0xd541_0605, 0xac16_0501], &[0xd508_0206, 0x2202_0501], &[0xd503_0205, 0x4a02_0b06], true),
    // v_mad_f32 v5, s1, s2, v3
    (&[0xd541_0005, 0x040c_0401], &[0xd508_0005, 0x0200_0401], &[0xd503_0005, 0x0202_0705], false),
    // v_mad_f32 v5, 1.1, v2, 1.1
    (&[0xd541_0005, 0x03fe_04ff, K], &[0xd508_0005, 0x0202_04ff, K], &[0xd503_0005, 0x0201_ff05, K], false),
    // v_mad_f32 v5, 1.1, -v2, v3
    (&[0xd541_0005, 0x440e_04ff, K], &[0xd508_0005, 0x4202_04ff, K], &[0xd503_0005, 0x0202_0705], false),
    // v_mad_f32 v5, 2.0, vcc_lo, -|s3| div:2
    (&[0xd541_0405, 0x980c_d4f4], &[0xd508_0005, 0x0200_d4f4], &[0xd503_0205, 0x5a00_0705], false),
    // v_mad_f32 v5, v5, v2, v3
    (&[0xd541_0005, 0x040e_0505], &[0xd508_0005, 0x0202_0505], &[0xd503_0005, 0x0202_0705], false),
    // v_mad_f32 v5, v1, v5, v3
    (&[0xd541_0005, 0x040e_0b01], &[0xd508_0005, 0x0202_0b01], &[0xd503_0005, 0x0202_0705], false),
    // v_mad_f32 v5, v5, v5, v3
    (&[0xd541_0005, 0x040e_0b05], &[0xd508_0005, 0x0202_0b05], &[0xd503_0005, 0x0202_0705], false),
    // v_mad_f32 v5, v1, v2, v5
    (&[0xd541_0005, 0x0416_0501], &[0xd508_0006, 0x0202_0501], &[0xd503_0005, 0x0202_0b06], true),
    // v_mad_f32 v5, v5, v5, v5
    (&[0xd541_0005, 0x0416_0b05], &[0xd508_0006, 0x0202_0b05], &[0xd503_0005, 0x0202_0b06], true),
    // v_mac_f32_e32 v5, v1, v2
    (&[MAC], &[0xd508_0006, 0x0202_0501], &[0xd503_0005, 0x0202_0b06], true),
    // v_mac_f32_e32 v5, s2, v2
    (&[0x3e0a_0402], &[0xd508_0006, 0x0202_0402], &[0xd503_0005, 0x0202_0b06], true),
    // v_mac_f32_e32 v5, -4.0, v2
    (&[0x3e0a_04f7], &[0xd508_0006, 0x0202_04f7], &[0xd503_0005, 0x0202_0b06], true),
    // v_mac_f32_e32 v5, 1.1, v2
    (&[0x3e0a_04ff, K], &[0xd508_0006, 0x0202_04ff, K], &[0xd503_0005, 0x0202_0b06], true),
    // v_mac_f32_e32 v5, v5, v5
    (&[0x3e0a_0b05], &[0xd508_0006, 0x0202_0b05], &[0xd503_0005, 0x0202_0b06], true),
    // v_mac_f32_e64 v5, -v1, |v2| div:2, its third source field zero as the title's compiler leaves it
    (&[0xd51f_0205, 0x3802_0501], &[0xd508_0206, 0x2202_0501], &[0xd503_0005, 0x1a02_0b06], true),
    // v_mac_f32_e64 v5, 1.1, s2 clamp
    (&[0xd51f_8005, 0x0000_04ff, K], &[0xd508_0006, 0x0200_04ff, K], &[0xd503_8005, 0x0202_0b06], true),
    // v_madak_f32 v5, v1, v2, 1.1
    (&[0x420a_0501, K], &[0xd508_0005, 0x0202_0501], &[0xd503_0005, 0x0201_ff05, K], false),
    // v_madak_f32 v5, s1, v2, 1.1
    (&[0x420a_0401, K], &[0xd508_0005, 0x0202_0401], &[0xd503_0005, 0x0201_ff05, K], false),
    // v_madak_f32 v5, 1.1, v5, 1.1
    (&[0x420a_0aff, K], &[0xd508_0005, 0x0202_0aff, K], &[0xd503_0005, 0x0201_ff05, K], false),
    // v_madak_f32 v5, v5, v5, 1.1
    (&[0x420a_0b05, K], &[0xd508_0005, 0x0202_0b05], &[0xd503_0005, 0x0201_ff05, K], false),
    // v_madak_f32 v5, scc, v2, 1.1
    (&[0x420a_04fd, K], &[0xd508_0005, 0x0202_04fd], &[0xd503_0005, 0x0201_ff05, K], false),
];

#[test]
fn every_form_branches_to_its_multiplication_and_addition_and_back() {
    for (site, mul, add, scratch) in FORMS {
        let n = site.len();
        let mut expected = vec![NOP, BRANCH | n as u32];
        expected.extend(vec![NOP; n - 1]);
        expected.push(ENDPGM);
        expected.extend(mul.iter().chain(add));
        let back = 1 + n as i32 - (expected.len() as i32 + 1);
        expected.push(BRANCH | u32::from(back as i16 as u16));
        let r = rewrite(&[&[NOP], site, &[ENDPGM]].concat(), 6).unwrap_or_else(|e| panic!("{site:x?}: {e}"));
        assert_eq!(dwords(&r.code), expected, "{site:x?}");
        let count = |ops: &[u32]| usize::from(ops.contains(&(site[0] >> 16 & 0xfe00)) || ops.contains(&(site[0] >> 16)));
        let stats = RewriteStats {
            v_mad_f32: count(&[0xd541]),
            v_mac_f32: count(&[0x3e00, 0xd51f]),
            v_madak_f32: count(&[0x4200]),
            scratch_vgpr: scratch.then_some(6),
            stub_bytes: 4 * (mul.len() + add.len() + 1),
        };
        assert_eq!(stats.v_mad_f32 + stats.v_mac_f32 + stats.v_madak_f32, 1, "{site:x?}");
        assert_eq!(r.stats, stats, "{site:x?}");
    }
}

#[test]
fn any_flipped_bit_of_a_rewrite_fails_the_self_check() {
    let (mut flipped, mut refused) = (0, 0);
    for (site, ..) in FORMS {
        let original = bytes(&[&[NOP], site, &[ENDPGM, 0x1234_5678]].concat());
        let r = rewrite_mads(&original, true, 6, 6).unwrap();
        check(&original, &r.code, true, r.stats.scratch_vgpr).unwrap();
        for bit in 0..8 * r.code.len() {
            let mut bad = r.code.clone();
            bad[bit / 8] ^= 1 << (bit % 8);
            flipped += 1;
            match check(&original, &bad, true, r.stats.scratch_vgpr) {
                Err(_) => refused += 1,
                Ok(()) => println!("{site:x?}: bit {bit} of {:x?}", dwords(&r.code)),
            }
        }
        let grown = [&r.code[..], &bytes(&[NOP])].concat();
        assert!(check(&original, &grown, true, r.stats.scratch_vgpr).is_err(), "bytes behind the last stub");
        if r.stats.scratch_vgpr.is_some() {
            assert!(check(&original, &r.code, true, Some(5)).is_err(), "a product in a VGPR the program names");
        }
    }
    assert_eq!(refused, flipped);
}

#[test]
fn operands_without_an_equal_are_refused() {
    for (site, why) in [
        (&[0x3e0a_04f9, 0x0606_0601][..], "SDWA"),
        (&[0x3e0a_04fa, 0xff00_e401], "DPP16"),
        (&[0x3e0a_04e9, 0xfac6_8801], "DPP8"),
        (&[0x3e0a_04ea, 0xfac6_8801], "DPP8"),
        (&[0x3e0a_04fe], "lds_direct"),
        (&[0xd541_0005, 0x040a_02fe], "lds_direct"),
        (&[0x420a_04fe, K], "lds_direct"),
        (&[0xd541_0005, 0x0409_d701], "reserved operand"),
        (&[0xd541_0005, 0x040e_04f9], "SDWA"),
        (&[0xd541_0805, 0x040e_0501], "op_sel"),
        (&[0xd541_4005, 0x040e_0501], "op_sel"),
        (&[0xd51f_1005, 0x0002_0501], "op_sel"),
        (&[0xd51f_0405, 0x0002_0501], "third source"),
        (&[0xd51f_0005, 0x8002_0501], "third source"),
        (&[0xd51f_0005, 0x040e_0501], "third source"),
    ] {
        assert_refused(&[site, &[ENDPGM]].concat(), 6, why);
    }
}

#[test]
fn a_program_that_may_enable_f32_denormals_is_refused() {
    let with = |mode: &[u32]| [mode, &MAD, &[ENDPGM]].concat();
    let refused: [&[u32]; 9] = [
        &[0xbfa5_0001], // s_denorm_mode 1
        &[0xbfa5_000e], // s_denorm_mode 14
        &[0xba80_0901, 3], // s_setreg_imm32_b32 MODE[5:4]
        &[0xba80_3801, 0xd0], // MODE[7:0], bit 4
        &[0xba80_3801, 0xe0], // MODE[7:0], bit 5
        &[0xba80_0141, 1], // MODE[5]
        &[0xb980_2001], // s_setreg_b32 MODE[4:0]
        &[0xb980_0101], // s_setreg_b32 MODE[4]
        &[0xb980_1941], // s_setreg_b32 MODE[8:5]
    ];
    for mode in refused {
        assert_refused(&with(mode), 6, "denormals");
        // The write behind the site may still run before it, in a loop.
        assert_refused(&[&MAD, mode, &[ENDPGM]].concat(), 6, "denormals");
    }
    let kept: [&[u32]; 7] = [
        &[0xbfa5_000c], // s_denorm_mode 12
        &[0xba80_3801, 0xc0], // MODE[7:0]
        &[0xba80_0901, 0xffff_fffc], // MODE[5:4], whose field holds only the low two bits
        &[0xba80_0881, 3], // MODE[3:2]
        &[0xba80_f814, 0xffff], // FLAT_SCRATCH_LO
        &[0xb980_1801], // s_setreg_b32 MODE[3:0]
        &[0xb980_0981], // s_setreg_b32 MODE[7:6]
    ];
    for mode in kept {
        rewrite(&with(mode), 6).unwrap_or_else(|e| panic!("{mode:x?}: {e}"));
    }
}

#[test]
fn a_site_inside_a_clause_is_refused() {
    let clause = |n: u32| 0xbfa1_0000 | (n - 1);
    let add = 0x0600_0300;
    assert_refused(&[&[clause(2)], &MAD[..], &[add, ENDPGM]].concat(), 6, "clause covers the v_mad_f32 at 0x4");
    assert_refused(&[&[clause(3), add, add], &MAD[..], &[ENDPGM]].concat(), 6, "clause covers");
    // Bits 8-11 break the clause into parts and lengthen nothing.
    rewrite(&[&[clause(2) | 0x300, add, add], &MAD[..], &[ENDPGM]].concat(), 6).unwrap();
}

#[test]
fn the_scratch_vgpr_is_new_and_never_indexed() {
    let last = |vgprs| rewrite(&[0x3ffe_0501, ENDPGM], vgprs).map(|r| r.stats.scratch_vgpr);
    assert!(matches!(last(256), Err(SkipReason::MadRewrite(w)) if w.contains("beside the 256")));
    // v_mad_f32 v255, v1, v2, v3 goes through its own destination.
    assert_eq!(rewrite(&[0xd541_00ff, 0x040e_0501, ENDPGM], 256).unwrap().stats.scratch_vgpr, None);
    assert_eq!(rewrite(&[MAC, ENDPGM], 255).unwrap().stats.scratch_vgpr, Some(255));
    assert_refused(&[MAC, ENDPGM], 5, "names v5 of a program that declares 5");
    assert_refused(&[&[0x7e00_030a], &MAD[..], &[ENDPGM]].concat(), 6, "names v10");

    // v_movreld_b32, v_movrels_b32_e64 and v_swaprel_b32 reach any allocated VGPR through m0.
    for relative in [&[0x7e02_8502][..], &[0xd5c3_0001, 0x0201_0102], &[0x7e02_d102]] {
        assert_refused(&[relative, &[MAC, ENDPGM]].concat(), 6, "may index the scratch VGPR");
        rewrite(&[relative, &MAD, &[ENDPGM]].concat(), 6).unwrap();
    }
}

#[test]
fn a_stub_out_of_branch_reach_is_refused_in_both_directions() {
    let far = |nops: usize| [&MAD[..], &vec![NOP; nops], &[ENDPGM]].concat();
    let r = rewrite(&far(32762), 6).unwrap();
    assert_eq!(dwords(&r.code)[0], BRANCH | 32764);
    assert_eq!(dwords(&r.code).last(), Some(&(BRANCH | 0x8000)), "the return is at its limit");
    assert_refused(&far(32763), 6, "cannot reach 0x8");
    assert_refused(&far(32766), 6, "a branch at 0x0 cannot reach");
}

/// The VALU operations executed when each conditional branch goes as `taken` says, a site as its two halves.
fn executed(code: &[u8], taken: &[bool]) -> Vec<&'static str> {
    let list = gfx10::decode(code).unwrap();
    let (mut at, mut taken, mut out) = (0, taken.iter(), Vec::new());
    loop {
        let i = &list[list.binary_search_by_key(&at, |i| i.offset).unwrap()];
        let next = at + 4 * i.words.len();
        let target = || (next as i64 + 4 * i64::from(i.words[0] as u16 as i16)) as usize;
        at = match (i.encoding, i.name().unwrap()) {
            (_, "s_endpgm") => return out,
            (_, "s_branch") => target(),
            (Encoding::Sopp, n) if n.starts_with("s_cbranch") && *taken.next().unwrap() => target(),
            (_, "v_mad_f32" | "v_mac_f32") => {
                out.extend(["v_mul_f32", "v_add_f32"]);
                next
            }
            (Encoding::Vop1 | Encoding::Vop2 | Encoding::Vop3, n) => {
                out.push(n);
                next
            }
            _ => next,
        };
    }
}

#[test]
fn branches_to_and_across_sites_run_the_same_operations() {
    let mov = 0x7e00_0301;
    let code = [
        0xbf84_0003, // s_cbranch_scc0 +3, over the site to the mov
        MAD[0], MAD[1], // the target of the backward branch
        mov,
        MAC,
        0xbf85_fffb, // s_cbranch_scc1 -5, to the first site
        0xbf84_0001, // s_cbranch_scc0 +1, across the site to the end
        MAC,
        ENDPGM,
    ];
    assert_refused_nowhere_else(&code);
    let r = rewrite(&code, 6).unwrap();
    let mut seen = BTreeMap::new();
    for case in 0..16u32 {
        let first = [case & 1 != 0];
        let loops = vec![true; (case >> 1 & 3) as usize];
        let taken = [&first[..], &loops, &[false, case & 8 != 0]].concat();
        let run = executed(&bytes(&code), &taken);
        assert_eq!(executed(&r.code, &taken), run, "{taken:?}");
        seen.insert(run.len(), run);
    }
    assert!(seen.len() > 4, "the paths differ: {seen:?}");
}

/// The branches of `code` land on instructions, so its paths are the ones the test means.
fn assert_refused_nowhere_else(code: &[u32]) {
    let list = gfx10::decode(&bytes(code)).unwrap();
    assert_eq!(list.iter().map(|i| i.words.len()).sum::<usize>(), code.len());
}

#[test]
fn a_far_jump_passes_sites_but_holds_none() {
    // s_getpc_b64 s[0:1]; s_add_u32 s0, s0, delta; s_addc_u32 s1, s1, 0; s_setpc_b64 s[0:1]; data
    let jump = |delta| [0xbe80_1f00, 0x8000_ff00, delta, 0x8201_8001, 0xbe80_2000, 0xffff_ffff];
    let r = rewrite(&[&[MAC][..], &jump(20), &MAD, &[ENDPGM]].concat(), 6).unwrap();
    assert_eq!((r.stats.v_mad_f32, r.stats.v_mac_f32), (1, 1));
    let [getpc, add, delta, carry, setpc, data] = jump(24);
    assert!(rewrite(&[getpc, add, delta, MAC, carry, setpc, data, ENDPGM], 6).is_err());
}

#[test]
fn the_original_code_bounds_its_constant_table() {
    // s_getpc_b64 s[0:1]; s_load_dwordx4 s[4:7], s[0:1], offset; the site; s_endpgm; four dwords of table
    let table = [0x1111_1111, 0x2222_2222, 0x3333_3333, 0x4444_4444];
    let of = |offset: u32| {
        let code = [&[0xbe80_1f00, 0xf408_0100, 125 << 25 | offset][..], &MAD, &[ENDPGM], &table].concat();
        rewritten_mad_program(program(&code, 6, 0, [64, 1, 1]))
    };
    let r = of(20).unwrap().unwrap();
    assert_eq!(dwords(&r.launch.code)[6..10], table);
    assert_eq!((r.launch.code.len(), r.stats.stub_bytes), (60, 20));
    assert_eq!(r.addresses.unproven, Vec::<String>::new());
    let r = of(24).unwrap().unwrap();
    assert_eq!(r.addresses.unproven, ["s_load_dwordx4 at 0x4: reads past the program"], "the stubs are no table");
    for offset in [0, 8, 12] {
        match of(offset) {
            Err(SkipReason::MadRewrite(w)) => assert!(w.contains("reads the instruction at 0xc as data"), "{w}"),
            other => panic!("{offset}: {other:?}"),
        }
    }
    of(16).unwrap().unwrap();
}

#[test]
fn only_a_program_whose_first_refusal_is_a_site_is_a_candidate() {
    let of = |code: &[u32]| rewritten_mad_program(program(code, 6, 0, [64, 1, 1])).map(|r| r.map(|r| r.stats));
    let sendmsg = 0xbf90_0001;
    assert_eq!(of(&[ENDPGM]), Ok(None));
    assert_eq!(of(&[&MADMK, &MAD[..], &[ENDPGM]].concat()), Ok(None));
    assert_eq!(of(&[&[sendmsg], &MAD[..], &[ENDPGM]].concat()), Ok(None));
    assert_eq!(rewritten_mad_program(program(&[MAC, ENDPGM], 6, 1, [64, 1, 1])).map(|r| r.is_some()), Ok(false), "scratch memory");
    assert!(matches!(rewritten_mad_launch(&[]), Ok(None)));

    let left = |code: &[u32]| of(&[&MAD, code, &[ENDPGM]].concat()).unwrap_err();
    assert!(matches!(left(&MADMK), SkipReason::UnsupportedOpcode(w) if w.starts_with("v_madmk_f32 at 0x8")));
    assert!(matches!(left(&[sendmsg]), SkipReason::ForbiddenInstruction(w) if w.starts_with("s_sendmsg at 0x8")));
    assert_eq!(SkipReason::MadRewrite("why".into()).to_string(), "mad_rewrite: why");
}

#[test]
fn a_rewritten_launch_declares_its_scratch_vgpr() {
    // Three thread ids in v[0:2] of a program that declares one VGPR: v_mac_f32 v0, v0, v0.
    let r = rewritten_mad_program(program(&[0x3e00_0100, ENDPGM], 1, 2 << 11, [64, 1, 1])).unwrap().unwrap();
    assert_eq!((r.stats.scratch_vgpr, r.launch.vgprs, r.launch.rsrc1 & 0x3f), (Some(3), 4, 0));
    let full = |vgprs| rewritten_mad_program(program(&[MAC, ENDPGM], vgprs, 0, [64, 4, 1]));
    assert_eq!(full(255).unwrap().unwrap().launch.rsrc1 & 0x3f, 63);
    let crowded = |vgprs| rewritten_mad_program(program(&[MAC, ENDPGM], vgprs, 0, [32, 32, 1]));
    assert_eq!(crowded(63).unwrap().unwrap().launch.vgprs, 64);
    assert!(matches!(crowded(64), Err(SkipReason::MadRewrite(w)) if w.contains("on a SIMD")));

    // Without a scratch VGPR only the code differs from the launch of the same program with a gfx1036 instruction in place.
    let r = rewritten_mad_program(program(&[MAD[0], MAD[1], ENDPGM], 6, 2 << 11, [8, 8, 1])).unwrap().unwrap();
    let plain = launch_program(program(&[0xd54b_0005, MAD[1], ENDPGM], 6, 2 << 11, [8, 8, 1])).unwrap();
    assert_eq!(
        (r.launch.vgprs, r.launch.rsrc1, r.launch.rsrc2, r.launch.threads, r.launch.facts),
        (plain.vgprs, plain.rsrc1, plain.rsrc2, plain.threads, plain.facts)
    );
}

/// What the title's compute programs need of the rewrite.
#[test]
#[ignore = "reads the live shader corpus"]
fn corpus_mad_rewrite_census() {
    let catalog = ShaderCatalog::load(&discover_shader_catalog_path(), None).expect("shader corpus");
    let (mut candidates, mut rewritten, mut scratch, mut unproven, mut largest) = (0usize, 0usize, 0usize, 0usize, 0usize);
    let (mut refused, mut modes) = (BTreeMap::<String, usize>::new(), BTreeMap::<String, usize>::new());
    let mut sites = [0usize; 3];
    for range in catalog.by_hash.values() {
        let container = &catalog.data[range.clone()];
        match rewritten_mad_launch(container) {
            Ok(None) => continue,
            Ok(Some(r)) => {
                rewritten += 1;
                scratch += usize::from(r.stats.scratch_vgpr.is_some());
                unproven += usize::from(!r.addresses.unproven.is_empty());
                largest = largest.max(r.stats.stub_bytes);
                for (n, s) in sites.iter_mut().zip([r.stats.v_mad_f32, r.stats.v_mac_f32, r.stats.v_madak_f32]) {
                    *n += s;
                }
                for i in gfx10::decode(&r.launch.code).unwrap() {
                    if i.name().is_some_and(|n| n.starts_with("s_setreg") || n.ends_with("_mode")) {
                        *modes.entry(i.text(r.launch.wave64)).or_default() += 1;
                    }
                }
            }
            Err(e) => {
                let e = e.to_string();
                *refused.entry(e.split(" at 0x").next().unwrap().to_owned()).or_default() += 1;
            }
        }
        candidates += 1;
        assert!(native_launch(container).is_err(), "a candidate runs untouched");
    }
    println!("{candidates} candidates: {rewritten} rewritten, {scratch} with a scratch VGPR, {unproven} with unproven addresses");
    println!("[mad, mac, madak] {sites:?}, largest stubs {largest} bytes; refused {refused:#?}; MODE writes {modes:#?}");
    assert!(rewritten > 0);
}
