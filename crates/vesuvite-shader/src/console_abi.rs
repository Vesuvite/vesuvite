//! Outer console-ABI container rules: GFX10 code stretches with no host form, swapped on the container path by code key and host wave.

use crate::dxbc::Container;
use crate::native::NativeProgram;
use crate::v2::ir::Width;

/// A stretch of one program's code replaced by other code.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ConsoleAbiRule {
    /// Length in bytes of the program's GFX10 code as stored.
    pub len: usize,
    /// [`code_key`] of that code.
    pub fnv: u64,
    /// The bytes replaced, `from..to`: `words`, then `s_nop` up to `to`.
    pub from: usize,
    pub to: usize,
    pub words: &'static [u32],
    /// Whether the rule holds on every host, or only on one of 32-lane waves.
    pub every_host: bool,
}

const S_NOP: u32 = 0xBF80_0000;

/// CS_DefragHeap_ComputeRelocations' scan (0xcc..0x5dc) walked by one lane per console wave.
const DEFRAG_SCAN: &[u32] = &[
    // v24 = capacity, v25 = tag size, v4 = unit shift (read at 0xbc-0xc4)
    0xBF8C_C07F, // 0cc s_waitcnt 0xc07f
    0x7D84_0080, // 0d0 v_cmp_eq_u32 vcc, 0, v0
    0xBE82_246A, // 0d4 s_and_saveexec_b64 s2, vcc
    0xBF88_002B, // 0d8 s_cbranch_execz FEND
    0x7E16_0280, // 0dc v_mov_b32 v11, 0
    0xD8D8_0014, // 0e0 ds_read_b32 v5, [v11 + 20]
    0x0500_000B,
    0xD8D8_0010, // 0e8 ds_read_b32 v10, [v11 + 16]
    0x0A00_000B,
    0xD8D8_0004, // 0f0 ds_read_b32 v8, [v11 + 4]
    0x0800_000B,
    0xBF8C_C07F, // 0f8 s_waitcnt 0xc07f
    0x7D84_0AC1, // 0fc v_cmp_eq_u32 vcc, -1, v5
    0xBF87_0021, // 100 s_cbranch_vccnz FEND
    0x7E12_0280, // 104 FOUTER: v_mov_b32 v9, 0
    0xE030_1000, // 108 FINNER: buffer_load_dword v6, [s8.. + v5]
    0x8002_0605,
    0xBF8C_3F70, // 110 s_waitcnt 0x3f70
    0x3618_0CFF, // 114 v_and_b32 v12, lit(0xffffff), v6
    0x00FF_FFFF,
    0x3418_1904, // 11c v_lshlrev_b32 v12, v4, v12
    0xD76D_0007, // 120 v_add3_u32 v7, v5, v25, v12
    0x0432_3305,
    0x3618_0CFF, // 128 v_and_b32 v12, lit(0xfffffe), v6
    0x00FF_FFFE,
    0x7D02_0CC1, // 130 v_cmp_lt_i32 vcc, -1, v6
    0xBF86_000A, // 134 s_cbranch_vccz FNEXT
    0x7D82_1881, // 138 v_cmp_lt_u32 vcc, 1, v12
    0xBF86_0008, // 13c s_cbranch_vccz FNEXT
    0x7D82_3108, // 140 v_cmp_lt_u32 vcc, v8, v24
    0xBF86_0005, // 144 s_cbranch_vccz FFULL
    0x3418_1082, // 148 v_lshlrev_b32 v12, 2, v8
    0x4A18_18FF, // 14c v_add_nc_u32 v12, lit(0x2024), v12
    0x0000_2024,
    0xD83C_1000, // 154 ds_write2st64_b32 [v12 + 0*256], v6, [v12 + 16*256], v7
    0x0007_060C,
    0x4A10_1081, // 15c FFULL: v_add_nc_u32 v8, 1, v8
    0x4A0A_3307, // 160 FNEXT: v_add_nc_u32 v5, v7, v25
    0x7D88_1505, // 164 v_cmp_gt_u32 vcc, v5, v10
    0xBF87_0005, // 168 s_cbranch_vccnz FDONE
    0x4A12_1281, // 16c v_add_nc_u32 v9, 1, v9
    0x7D88_12C0, // 170 v_cmp_gt_u32 vcc, 64, v9
    0xBF87_FFE4, // 174 s_cbranch_vccnz FINNER
    0x7D82_3108, // 178 v_cmp_lt_u32 vcc, v8, v24
    0xBF87_FFE1, // 17c s_cbranch_vccnz FOUTER
    0xD834_0004, // 180 FDONE: ds_write_b32 [v11 + 4], v8
    0x0000_080B,
    0xBEFE_0402, // 188 FEND: s_mov_b64 exec, s2
    0x7D84_00C0, // 18c v_cmp_eq_u32 vcc, 64, v0
    0xBE82_246A, // 190 s_and_saveexec_b64 s2, vcc
    0xBF88_0026, // 194 s_cbranch_execz BEND
    0x7E16_0280, // 198 v_mov_b32 v11, 0
    0xD8D8_0010, // 19c ds_read_b32 v5, [v11 + 16]
    0x0500_000B,
    0xD8D8_0014, // 1a4 ds_read_b32 v10, [v11 + 20]
    0x0A00_000B,
    0xD8D8_0000, // 1ac ds_read_b32 v8, [v11 + 0]
    0x0800_000B,
    0xBF8C_C07F, // 1b4 s_waitcnt 0xc07f
    0x7D84_0AC1, // 1b8 v_cmp_eq_u32 vcc, -1, v5
    0xBF87_001C, // 1bc s_cbranch_vccnz BEND
    0x7E12_0280, // 1c0 BOUTER: v_mov_b32 v9, 0
    0xE030_1000, // 1c4 BINNER: buffer_load_dword v6, [s8.. + v5]
    0x8002_0605,
    0xBF8C_3F70, // 1cc s_waitcnt 0x3f70
    0x3618_0CFF, // 1d0 v_and_b32 v12, lit(0xffffff), v6
    0x00FF_FFFF,
    0x3418_1904, // 1d8 v_lshlrev_b32 v12, v4, v12
    0x4C0E_3305, // 1dc v_sub_nc_u32 v7, v5, v25
    0x4C0E_1907, // 1e0 v_sub_nc_u32 v7, v7, v12
    0x7D08_0C80, // 1e4 v_cmp_gt_i32 vcc, 0, v6
    0xBF86_0007, // 1e8 s_cbranch_vccz BNEXT
    0x7D82_3108, // 1ec v_cmp_lt_u32 vcc, v8, v24
    0xBF86_0004, // 1f0 s_cbranch_vccz BFULL
    0x3418_1082, // 1f4 v_lshlrev_b32 v12, 2, v8
    0x4A18_18A4, // 1f8 v_add_nc_u32 v12, 36, v12
    0xD83C_1000, // 1fc ds_write2st64_b32 [v12 + 0*256], v6, [v12 + 16*256], v7
    0x0007_060C,
    0x4A10_1081, // 204 BFULL: v_add_nc_u32 v8, 1, v8
    0x4C0A_3307, // 208 BNEXT: v_sub_nc_u32 v5, v7, v25
    0x7D02_1505, // 20c v_cmp_lt_i32 vcc, v5, v10
    0xBF87_0005, // 210 s_cbranch_vccnz BDONE
    0x4A12_1281, // 214 v_add_nc_u32 v9, 1, v9
    0x7D88_12C0, // 218 v_cmp_gt_u32 vcc, 64, v9
    0xBF87_FFE9, // 21c s_cbranch_vccnz BINNER
    0x7D82_3108, // 220 v_cmp_lt_u32 vcc, v8, v24
    0xBF87_FFE6, // 224 s_cbranch_vccnz BOUTER
    0xD834_0000, // 228 BDONE: ds_write_b32 [v11 + 0], v8
    0x0000_080B,
    0xBEFE_0402, // 230 BEND: s_mov_b64 exec, s2
    0xBF82_00E9, // 234 s_branch AFTER
];

/// CalcChunkOffsets stores the mesh dispatch record (x, 1, 1, 0) instead of (x, 0, 0, 0).
const MESH_DISPATCH: &[u32] = &[
    0x7E0A_0281, // 1c4 v_mov_b32 v5, 1
    0x7E0C_0281, // 1c8 v_mov_b32 v6, 1
];

/// PS_PedTexturedCutOutTint_Zero entering its ordered section with no earlier wave to wait for.
const POPS_NOTHING_TO_WAIT_FOR: &[u32] = &[
    0xBE81_0380, // +0x00 s_mov_b32 s1, 0 (s_bfe_u32 s1, s18, 28, 2 in the title's code: the packer)
    0xBF80_0000, // +0x04 s_nop 0 (the literal of the s_bfe_u32)
    0x7E18_0F0C, // +0x08 v_cvt_u32_f32 v12, v12
    0x7E1C_0F0E, // +0x0c v_cvt_u32_f32 v14, v14
    0xBE82_0381, // +0x10 s_mov_b32 s2, 1 (s_bfe_u32 s2, s18, 0, 10: the wave's own id)
    0xBF80_0000, // +0x14 s_nop 0
    0x7E16_0F0B, // +0x18 v_cvt_u32_f32 v11, v11
    0x8F01_8101, // +0x1c s_lshl_b32 s1, s1, 1
    0x3418_1886, // +0x20 v_lshlrev_b32 v12, 6, v12
    0x341C_1C8B, // +0x24 v_lshlrev_b32 v14, 11, v14
    0xBE85_0380, // +0x28 s_mov_b32 s5, 0 (s_bfe_u32 s5, s18, 16, 10: the newest overlapped wave's id)
    0xBF80_0000, // +0x2c s_nop 0
    0xBE84_0702, // +0x30 s_not_b32 s4, s2
    0xBE80_0380, // +0x34 s_mov_b32 s0, 0 (s_lshr_b32 s0, s18, 31: whether an earlier wave overlaps)
    0x8801_8101, // +0x38 s_or_b32 s1, s1, 1
    0x8105_0405, // +0x3c s_add_i32 s5, s5, s4
    0xD772_000B, // +0x40 v_or3_b32 v11, v12, v11, v14
    0x043A_170C, // +0x44
    0x7E08_0F04, // +0x48 v_cvt_u32_f32 v4, v4
    0xBF06_8000, // +0x4c s_cmp_eq_u32 s0, 0
    0xB981_1019, // +0x50 s_setreg_b32 hwreg(HW_REG_POPS_PACKER, 0, 3), s1
    0x8580_807E, // +0x54 s_cselect_b64 s[0:1], exec, 0
    0x8102_0481, // +0x58 s_add_i32 s2, 1, s4 (src_pops_exiting_wave_id for the 1)
    0x3418_1690, // +0x5c v_lshlrev_b32 v12, 16, v11
    0x3616_08FF, // +0x60 v_and_b32 v11, lit(0x0000ffff), v4
    0x0000_FFFF, // +0x64
    0xBF08_0502, // +0x68 s_cmp_gt_u32 s2, s5
    0x8582_807E, // +0x6c s_cselect_b64 s[2:3], exec, 0
    0xD76F_0004, // +0x70 v_lshl_or_b32 v4, v11, 4, 15
    0x023D_090B, // +0x74
    0x8880_0200, // +0x78 s_or_b64 s[0:1], s[0:1], s[2:3]
    0x87EA_007E, // +0x7c s_and_b64 vcc, exec, s[0:1]
    0xBF87_0004, // +0x80 s_cbranch_vccnz to +0x94 (past the wait)
    0xBF8E_FFFF, // +0x84 s_sleep 0xffff
    0x8100_0481, // +0x88 s_add_i32 s0, 1, s4 (src_pops_exiting_wave_id for the 1)
];

const fn rule(len: usize, fnv: u64, from: usize, to: usize, every_host: bool, words: &'static [u32]) -> ConsoleAbiRule {
    ConsoleAbiRule { len, fnv, from, to, words, every_host }
}

/// The rules, in the order of v1's `emit::by_hash::CODE` prefix they were taken from.
pub const RULES: &[ConsoleAbiRule] = &[
    // 02384a60fda6f2d0
    rule(2880, 0xbb0a_7864_d480_5479, 0xcc, 0x5dc, false, DEFRAG_SCAN),
    // 22338086ea4c5364
    rule(2880, 0xd18d_1f34_9527_02ae, 0xcc, 0x5dc, false, DEFRAG_SCAN),
    // 792af18f4ca4c474
    rule(768, 0x89a2_528d_b866_59d0, 0x1c4, 0x1cc, true, MESH_DISPATCH),
    rule(12544, 0xc0b5_fee4_8189_eac6, 0x2d3c, 0x2dc8, true, POPS_NOTHING_TO_WAIT_FOR),
    rule(12544, 0x0d3d_a701_c314_2bfc, 0x2d3c, 0x2dc8, true, POPS_NOTHING_TO_WAIT_FOR),
    rule(12544, 0x9dae_2159_b3ba_f2da, 0x2d3c, 0x2dc8, true, POPS_NOTHING_TO_WAIT_FOR),
    rule(12544, 0x360c_f888_fda3_ba53, 0x2d3c, 0x2dc8, true, POPS_NOTHING_TO_WAIT_FOR),
    rule(12544, 0xb9e3_5213_7512_6957, 0x2d3c, 0x2dc8, true, POPS_NOTHING_TO_WAIT_FOR),
    rule(12544, 0x6e52_c079_642e_05b6, 0x2d3c, 0x2dc8, true, POPS_NOTHING_TO_WAIT_FOR),
    rule(13120, 0xafe8_a8de_c021_bf16, 0x2f94, 0x3020, true, POPS_NOTHING_TO_WAIT_FOR),
    rule(13120, 0x666d_e27d_4f9d_bbb1, 0x2f94, 0x3020, true, POPS_NOTHING_TO_WAIT_FOR),
    rule(13120, 0x05f9_7ee1_33cf_94b3, 0x2f94, 0x3020, true, POPS_NOTHING_TO_WAIT_FOR),
    rule(13120, 0x3865_f318_9dcb_baa7, 0x2f94, 0x3020, true, POPS_NOTHING_TO_WAIT_FOR),
];

/// The FNV-1a (64-bit) of a program's code as stored: with the code's length, a rule's key.
pub fn code_key(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf2_9ce4_8422_2325, |h, &b| {
        (h ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01b3)
    })
}

/// The hash a program is known by: the first 8 bytes of the BLAKE3 of its container, big-endian.
pub fn hash(c: &Container) -> u64 {
    let h = blake3::hash(c.raw);
    u64::from_be_bytes(h.as_bytes()[..8].try_into().expect("8 bytes"))
}

/// Replaces in `native`'s code what [`RULES`] replace for it on a host of `host_wave` waves.
pub fn apply(native: &mut NativeProgram, host_wave: Width) {
    apply_rules(&mut native.code, host_wave, RULES);
}

fn apply_rules(code: &mut [u8], host_wave: Width, rules: &[ConsoleAbiRule]) {
    let fnv = code_key(code);
    let matching: Vec<&ConsoleAbiRule> = rules
        .iter()
        .filter(|r| r.every_host || host_wave == Width::W32)
        .filter(|r| r.len == code.len() && r.fnv == fnv)
        .collect();
    for rule in matching {
        let words = rule.words.iter().copied().chain(std::iter::repeat(S_NOP));
        for (at, word) in (rule.from..rule.to).step_by(4).zip(words) {
            code[at..at + 4].copy_from_slice(&word.to_le_bytes());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn words_of(code: &[u8], from: usize, to: usize) -> Vec<u32> {
        code[from..to].chunks_exact(4).map(|w| u32::from_le_bytes(w.try_into().unwrap())).collect()
    }

    fn keyed(template: &ConsoleAbiRule, code: &[u8]) -> ConsoleAbiRule {
        ConsoleAbiRule { len: code.len(), fnv: code_key(code), ..*template }
    }

    fn patched(template: &ConsoleAbiRule, host_wave: Width) -> (Vec<u8>, Vec<u8>) {
        let before: Vec<u8> = (0..template.len).map(|i| (i * 7 + 3) as u8).collect();
        let mut code = before.clone();
        apply_rules(&mut code, host_wave, &[keyed(template, &before)]);
        (before, code)
    }

    #[test]
    fn rule_table_has_the_thirteen_console_abi_rules() {
        assert_eq!(RULES.len(), 13);
        assert!(RULES[..2].iter().all(|r| !r.every_host && r.len == 2880 && r.words == DEFRAG_SCAN));
        assert!(RULES[2].every_host && RULES[2].len == 768 && RULES[2].words == MESH_DISPATCH);
        assert!(RULES[3..].iter().all(|r| r.every_host
            && (r.len == 12544 || r.len == 13120)
            && r.words == POPS_NOTHING_TO_WAIT_FOR));
        for r in RULES {
            assert!(r.from % 4 == 0 && r.to % 4 == 0 && r.from < r.to && r.to <= r.len);
            assert!(r.words.len() * 4 <= r.to - r.from, "{:#x}", r.fnv);
        }
    }

    #[test]
    fn code_key_is_fnv1a_64() {
        assert_eq!(code_key(b""), 0xcbf2_9ce4_8422_2325);
        assert_eq!(code_key(b"a"), 0xaf63_dc4c_8601_ec8c);
        assert_eq!(code_key(b"foobar"), 0x8594_4171_f739_67e8);
    }

    #[test]
    fn hash_is_big_endian_blake3_prefix_of_the_container() {
        let mut dxbc = b"DXBC".to_vec();
        dxbc.extend([7u8; 16]);
        dxbc.extend([1, 0, 0, 0]);
        dxbc.extend(32u32.to_le_bytes());
        dxbc.extend(0u32.to_le_bytes());
        let c = Container::parse(&dxbc).expect("empty container");
        let want = u64::from_be_bytes(blake3::hash(&dxbc).as_bytes()[..8].try_into().unwrap());
        assert_eq!(hash(&c), want);
    }

    #[test]
    fn defrag_scan_applies_on_w32_only() {
        let (before, w64) = patched(&RULES[0], Width::W64);
        assert_eq!(w64, before);
        let (before, w32) = patched(&RULES[0], Width::W32);
        let mut want = DEFRAG_SCAN.to_vec();
        want.resize((0x5dc - 0xcc) / 4, S_NOP);
        assert_eq!(words_of(&w32, 0xcc, 0x5dc), want);
        assert_eq!((&w32[..0xcc], &w32[0x5dc..]), (&before[..0xcc], &before[0x5dc..]));
    }

    #[test]
    fn mesh_dispatch_and_pops_apply_on_every_host() {
        for template in [&RULES[2], &RULES[3], &RULES[12]] {
            for host_wave in [Width::W32, Width::W64] {
                let (before, code) = patched(template, host_wave);
                let mut want = template.words.to_vec();
                want.resize((template.to - template.from) / 4, S_NOP);
                assert_eq!(words_of(&code, template.from, template.to), want);
                assert_eq!(&code[..template.from], &before[..template.from]);
                assert_eq!(&code[template.to..], &before[template.to..]);
            }
        }
    }

    #[test]
    fn unmatched_code_is_untouched() {
        let mut native = NativeProgram {
            stage: crate::native::HwStage::Cs,
            wave64: true,
            vgprs: 4,
            layout: Vec::new(),
            used: Vec::new(),
            io: crate::native::StageIo::Cs(crate::native::ComputeIo { rsrc2: 0, threads: [64, 1, 1] }),
            code: vec![0; 768],
        };
        native.code[0x1c4..0x1c8].copy_from_slice(&0x7E0A_0280u32.to_le_bytes());
        native.code[0x1c8..0x1cc].copy_from_slice(&0x7E0C_0280u32.to_le_bytes());
        let before = native.code.clone();
        apply(&mut native, Width::W32);
        apply(&mut native, Width::W64);
        assert_eq!(native.code, before);
        let (before, code) = patched(&RULES[4], Width::W32);
        let mut other = before.clone();
        apply_rules(&mut other, Width::W32, RULES);
        assert_eq!(other, before);
        assert_ne!(code, before);
    }
}
