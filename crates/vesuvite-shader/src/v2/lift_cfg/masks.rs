//! A3: branch polarity, EXEC/VCC mask operations, MODE writes and read-only PS export patch interpretation.
use super::super::ir::{MaskOp, Precision, Rounding};
use super::{Denorm, ModeState, PatchSite};
use crate::{ExportPatch, gfx10};
use std::ops::Range;

/// What a guest conditional branch tests: SCC, or any bit of VCC or EXEC (never EXEC-masked).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Cond {
    Scc,
    Vcc,
    Exec,
}

/// `(condition, taken when the condition is true)` per `own_bits.rs:342-347`.
pub(super) fn branch(name: &str) -> Option<(Cond, bool)> {
    Some(match name {
        "s_cbranch_scc1" => (Cond::Scc, true),
        "s_cbranch_scc0" => (Cond::Scc, false),
        "s_cbranch_vccnz" => (Cond::Vcc, true),
        "s_cbranch_vccz" => (Cond::Vcc, false),
        "s_cbranch_execnz" => (Cond::Exec, true),
        "s_cbranch_execz" => (Cond::Exec, false),
        _ => return None,
    })
}

/// A scalar op A fills on lane masks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum MaskSop {
    /// `D = op(S0, S1)`, `SCC = D != 0`.
    Binary(MaskOp),
    /// `D = op(S0)`, `SCC = D != 0`.
    Unary(MaskOp),
    /// `D = S0`; no SCC.
    Mov,
    /// `D = SCC ? S0 : S1`.
    Cselect,
    /// `EXEC = op(..)` over `[S0, EXEC]` (or `[EXEC, S0]`), `D` = old EXEC (saveexec) or new EXEC (wrexec), `SCC = EXEC != 0`.
    Exec {
        op: MaskOp,
        exec_first: bool,
        wrexec: bool,
    },
}

fn binary(op: &str) -> Option<MaskOp> {
    Some(match op {
        "and" => MaskOp::And,
        "or" => MaskOp::Or,
        "xor" => MaskOp::Xor,
        "andn2" => MaskOp::AndN2,
        "orn2" => MaskOp::OrN2,
        "nand" => MaskOp::Nand,
        "nor" => MaskOp::Nor,
        "xnor" => MaskOp::Xnor,
        _ => return None,
    })
}

/// The mask form of a scalar op at the guest mask width (`_b64` on wave64, `_b32` on wave32).
pub(super) fn mask_sop(name: &str, w64: bool) -> Option<MaskSop> {
    let stem = name
        .strip_prefix("s_")?
        .strip_suffix(if w64 { "_b64" } else { "_b32" })?;
    if let Some(op) = stem.strip_suffix("_saveexec") {
        let (op, exec_first) = match op {
            "andn1" => (MaskOp::AndN2, true),
            "orn1" => (MaskOp::OrN2, true),
            op => (binary(op)?, false),
        };
        return Some(MaskSop::Exec {
            op,
            exec_first,
            wrexec: false,
        });
    }
    Some(match stem {
        "andn1_wrexec" => MaskSop::Exec {
            op: MaskOp::AndN2,
            exec_first: true,
            wrexec: true,
        },
        "andn2_wrexec" => MaskSop::Exec {
            op: MaskOp::AndN2,
            exec_first: false,
            wrexec: true,
        },
        "not" => MaskSop::Unary(MaskOp::Not),
        "wqm" => MaskSop::Unary(MaskOp::Wqm),
        "mov" => MaskSop::Mov,
        "cselect" => MaskSop::Cselect,
        op => MaskSop::Binary(binary(op)?),
    })
}

/// `op` on raw bits, as `MaskOp` defines it (`AndN2` = `a & !b`); `None` for non-binary ops.
fn bits(op: MaskOp, a: u32, b: u32) -> Option<u32> {
    Some(match op {
        MaskOp::And => a & b,
        MaskOp::Or => a | b,
        MaskOp::Xor => a ^ b,
        MaskOp::AndN2 => a & !b,
        MaskOp::OrN2 => a | !b,
        MaskOp::Nand => !(a & b),
        MaskOp::Nor => !(a | b),
        MaskOp::Xnor => !(a ^ b),
        _ => return None,
    })
}

/// One dword of an EXEC op's new EXEC from `S0` and the old EXEC, in the op's operand order.
pub(super) fn exec_bits(op: MaskOp, exec_first: bool, s: u32, exec: u32) -> Option<u32> {
    if exec_first { bits(op, exec, s) } else { bits(op, s, exec) }
}

/// Constant upper `(S0, EXEC)` dwords that zero a Wave64 guest's 32-bit EXEC op above EXEC_LO, so `Any` of it is the op's SCC.
pub(super) fn zero_upper(op: MaskOp, exec_first: bool) -> Option<(u32, u32)> {
    [(0, 0), (0, u32::MAX), (u32::MAX, 0), (u32::MAX, u32::MAX)]
        .into_iter()
        .find(|&(s, e)| exec_bits(op, exec_first, s, e) == Some(0))
}

/// The upper dword of a Wave32 guest's 64-bit EXEC op as a function of S0's: EXEC_HI reads 0 on Wave32, as in v1.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Upper {
    Zero,
    Ones,
    Src,
    NotSrc,
}

pub(super) fn upper(op: MaskOp, exec_first: bool) -> Option<Upper> {
    let at = |s| exec_bits(op, exec_first, s, 0);
    Some(match (at(0)?, at(u32::MAX)?) {
        (0, 0) => Upper::Zero,
        (u32::MAX, u32::MAX) => Upper::Ones,
        (0, u32::MAX) => Upper::Src,
        _ => Upper::NotSrc,
    })
}

const MODE_ID: u16 = 1;
/// RDNA2 `HW_REG_SHADER_FLAT_SCRATCH_LO`/`_HI` hwreg ids.
const HW_REG_FLAT_SCRATCH_LO: u16 = 20;
const HW_REG_FLAT_SCRATCH_HI: u16 = 21;
/// FP_ROUND, FP_DENORM, DX10_CLAMP, IEEE, LOD_CLAMPED, DEBUG and EXCP_EN; the rest changes execution.
const MODE_WRITABLE: u32 = 0x7_FFFF;

fn round_bits(r: Rounding) -> u32 {
    match r {
        Rounding::NearestEven => 0,
        Rounding::Positive => 1,
        Rounding::Negative => 2,
        Rounding::Zero => 3,
    }
}

fn round_of(b: u32) -> Rounding {
    match b & 3 {
        0 => Rounding::NearestEven,
        1 => Rounding::Positive,
        2 => Rounding::Negative,
        _ => Rounding::Zero,
    }
}

/// FP_DENORM per width: bit 0 allows input denormals, bit 1 allows output denormals.
fn denorm_bits(d: Denorm) -> u32 {
    u32::from(!d.flush_input) | u32::from(!d.flush_output) << 1
}

fn denorm_of(b: u32) -> Denorm {
    Denorm {
        flush_input: b & 1 == 0,
        flush_output: b & 2 == 0,
    }
}

impl ModeState {
    pub(super) fn bits(self) -> u32 {
        round_bits(self.round32)
            | round_bits(self.round16_64) << 2
            | denorm_bits(self.denorm32) << 4
            | denorm_bits(self.denorm16_64) << 6
            | u32::from(self.dx10_clamp) << 8
            | u32::from(self.ieee) << 9
    }

    pub(super) fn from_bits(b: u32) -> ModeState {
        ModeState {
            round32: round_of(b),
            round16_64: round_of(b >> 2),
            denorm32: denorm_of(b >> 4),
            denorm16_64: denorm_of(b >> 6),
            dx10_clamp: b >> 8 & 1 != 0,
            ieee: b >> 9 & 1 != 0,
        }
    }

    /// `s_setreg*` of `value` under the SOPK hwreg immediate.
    pub(in crate::v2) fn setreg(self, hwreg: u16, value: u32) -> Result<ModeState, &'static str> {
        let Some((offset, field)) = mode_field(hwreg)? else {
            return Ok(self);
        };
        let mask = field.checked_shl(offset).unwrap_or(0);
        let written = (value & field).checked_shl(offset).unwrap_or(0);
        if written & !MODE_WRITABLE != 0 {
            return Err("s_setreg sets a MODE bit that changes execution");
        }
        Ok(Self::from_bits(self.bits() & !mask | written))
    }

    /// `s_round_mode` (`denorm == false`) or `s_denorm_mode` with the SOPP immediate.
    pub(super) fn sopp(self, denorm: bool, imm: u16) -> ModeState {
        let shift = if denorm { 4 } else { 0 };
        Self::from_bits(self.bits() & !(0xF << shift) | (u32::from(imm) & 0xF) << shift)
    }
}

/// `(offset, unshifted field mask)` of an `s_setreg` destination; `None` for FLAT_SCRATCH_LO/HI.
fn mode_field(hwreg: u16) -> Result<Option<(u32, u32)>, &'static str> {
    // FLAT_SCRATCH_LO/HI only rebase guest scratch; v2 refuses every flat/scratch access and s_getreg, so no reader exists.
    if matches!(hwreg & 0x3F, HW_REG_FLAT_SCRATCH_LO | HW_REG_FLAT_SCRATCH_HI) {
        return Ok(None);
    }
    if hwreg & 0x3F != MODE_ID {
        return Err("s_setreg of a hardware register other than MODE");
    }
    let offset = u32::from(hwreg >> 6 & 0x1F);
    let size = u32::from(hwreg >> 11 & 0x1F) + 1;
    Ok(Some((offset, u32::MAX.checked_shr(32 - size).unwrap_or(0))))
}

/// Bits of `ModeState::bits`: FP_ROUND, FP_DENORM, DX10_CLAMP and IEEE.
pub(super) const MODE_TRACKED: u32 = 0x3FF;

/// `ModeState::bits` DX10_CLAMP and IEEE.
pub(in crate::v2) const MODE_CLAMP_IEEE: u32 = 0x300;

/// `ModeState::bits` FP_ROUND field governing precision `p`.
pub(in crate::v2) fn mode_round_bits(p: Precision) -> u32 {
    if p == Precision::Single { 0x3 } else { 0xC }
}

/// `ModeState::bits` FP_DENORM field governing precision `p`.
pub(in crate::v2) fn mode_denorm_bits(p: Precision) -> u32 {
    if p == Precision::Single { 0x30 } else { 0xC0 }
}

/// MODE at a program point: `mode` holds every bit outside `unknown`, which differ across reaching paths.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct ModeLat {
    pub mode: ModeState,
    pub unknown: u32,
}

impl ModeLat {
    pub(super) const ENTRY: ModeLat = ModeLat {
        mode: ModeState::CONSOLE_ENTRY,
        unknown: 0,
    };
    pub(super) const DYNAMIC: ModeLat = ModeLat {
        mode: ModeState::CONSOLE_ENTRY,
        unknown: MODE_TRACKED,
    };

    fn new(bits: u32, unknown: u32) -> ModeLat {
        let unknown = unknown & MODE_TRACKED;
        ModeLat {
            mode: ModeState::from_bits(bits & !unknown | ModeState::CONSOLE_ENTRY.bits() & unknown),
            unknown,
        }
    }

    /// Bits that differ between the two states become unknown.
    pub(super) fn join(self, other: ModeLat) -> ModeLat {
        let (a, b) = (self.mode.bits(), other.mode.bits());
        Self::new(a, self.unknown | other.unknown | (a ^ b))
    }

    /// `s_setreg*` of a constant: the written field becomes known.
    pub(super) fn setreg(self, hwreg: u16, value: u32) -> Result<ModeLat, &'static str> {
        let mode = self.mode.setreg(hwreg, value)?;
        let written = mode_field(hwreg)?.map_or(0, |(o, f)| f.checked_shl(o).unwrap_or(0));
        Ok(Self::new(mode.bits(), self.unknown & !written))
    }

    /// `s_setreg*` of a runtime value: the written field becomes unknown.
    pub(super) fn setreg_dynamic(self, hwreg: u16) -> Result<ModeLat, &'static str> {
        let Some((offset, field)) = mode_field(hwreg)? else {
            return Ok(self);
        };
        let written = field.checked_shl(offset).unwrap_or(0);
        if written & !MODE_WRITABLE != 0 {
            return Err("s_setreg sets a MODE bit that changes execution");
        }
        Ok(Self::new(self.mode.bits(), self.unknown | written))
    }

    /// `s_round_mode`/`s_denorm_mode`: four constant bits.
    pub(super) fn sopp(self, denorm: bool, imm: u16) -> ModeLat {
        let shift = if denorm { 4 } else { 0 };
        Self::new(self.mode.sopp(denorm, imm).bits(), self.unknown & !(0xF << shift))
    }
}

/// Decode `patch.code` as a standalone list, bounded by an appended `s_endpgm`, and accept only one full-format `exp mrt`.
pub(super) fn decode_patch(patch: &ExportPatch) -> Result<PatchSite, &'static str> {
    const SHAPE: &str = "export patch shape";
    let len = patch.code.len() * 4;
    if len == 0 {
        return Err(SHAPE);
    }
    let bytes: Vec<u8> = patch
        .code
        .iter()
        .chain(std::iter::once(&0xBF81_0000u32))
        .flat_map(|w| w.to_le_bytes())
        .collect();
    let list = gfx10::decode(&bytes).map_err(|_| SHAPE)?;
    let mut at = 0;
    let mut site = None;
    for inst in &list {
        if inst.offset != at {
            return Err(SHAPE);
        }
        at += 4 * inst.words.len();
        if inst.offset == len {
            if inst.name() != Some("s_endpgm") || at != bytes.len() {
                return Err(SHAPE);
            }
            break;
        }
        if at > len {
            return Err(SHAPE);
        }
        match inst.name() {
            Some("s_nop" | "v_nop") => {}
            Some("exp") => {
                let gfx10::Fields::Exp {
                    target,
                    src,
                    compr: false,
                    done,
                    vm,
                } = inst.fields(false)
                else {
                    return Err(SHAPE);
                };
                if target != patch.mrt || site.is_some() {
                    return Err(SHAPE);
                }
                let mut srcs = [None; 4];
                let mut channels = 0;
                for (i, s) in src.iter().enumerate() {
                    if let Some(gfx10::Operand::Vector { reg, .. }) = s {
                        srcs[i] = Some(*reg);
                        channels |= 1 << i;
                    }
                }
                site = Some(PatchSite {
                    mrt: patch.mrt,
                    channels,
                    srcs,
                    done,
                    vm,
                });
            }
            _ => return Err(SHAPE),
        }
    }
    if at != bytes.len() {
        return Err(SHAPE);
    }
    site.ok_or(SHAPE)
}

/// The instruction indices of `patch`'s window in `code` and the index of its compressed `exp mrt`.
pub(super) fn patch_window(
    code: &[gfx10::Instruction],
    patch: &ExportPatch,
) -> Result<(Range<usize>, usize), &'static str> {
    const WINDOW: &str = "export patch window";
    let start = patch.offset as usize * 4;
    let end = start + patch.code.len() * 4;
    let first = code.iter().position(|i| i.offset == start).ok_or(WINDOW)?;
    let mut last = first;
    let mut at = start;
    while at < end {
        let inst = code.get(last).filter(|i| i.offset == at).ok_or(WINDOW)?;
        at += 4 * inst.words.len();
        last += 1;
    }
    if at != end {
        return Err(WINDOW);
    }
    let mut exp = None;
    for (i, inst) in code[first..last].iter().enumerate() {
        if inst.name() == Some("exp") {
            match inst.fields(false) {
                gfx10::Fields::Exp {
                    target,
                    compr: true,
                    ..
                } if target == patch.mrt && exp.is_none() => exp = Some(first + i),
                _ => return Err("export patch window shape"),
            }
        }
    }
    Ok((first..last, exp.ok_or("export patch window shape")?))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scc0_scc1_polarity_matches_own_bits() {
        assert_eq!(branch("s_cbranch_scc1"), Some((Cond::Scc, true)));
        assert_eq!(branch("s_cbranch_scc0"), Some((Cond::Scc, false)));
        assert_eq!(branch("s_cbranch_vccnz"), Some((Cond::Vcc, true)));
        assert_eq!(branch("s_cbranch_vccz"), Some((Cond::Vcc, false)));
        assert_eq!(branch("s_cbranch_execnz"), Some((Cond::Exec, true)));
        assert_eq!(branch("s_cbranch_execz"), Some((Cond::Exec, false)));
        assert_eq!(branch("s_cbranch_cdbgsys"), None);
    }

    #[test]
    fn saveexec_wrexec_and_mask_ops_by_width() {
        let exec = |op, exec_first, wrexec| {
            Some(MaskSop::Exec {
                op,
                exec_first,
                wrexec,
            })
        };
        assert_eq!(
            mask_sop("s_and_saveexec_b64", true),
            exec(MaskOp::And, false, false)
        );
        assert_eq!(mask_sop("s_and_saveexec_b64", false), None);
        assert_eq!(
            mask_sop("s_and_saveexec_b32", false),
            exec(MaskOp::And, false, false)
        );
        assert_eq!(
            mask_sop("s_andn1_saveexec_b64", true),
            exec(MaskOp::AndN2, true, false)
        );
        assert_eq!(
            mask_sop("s_andn2_wrexec_b32", false),
            exec(MaskOp::AndN2, false, true)
        );
        assert_eq!(
            mask_sop("s_andn1_wrexec_b64", true),
            exec(MaskOp::AndN2, true, true)
        );
        assert_eq!(
            mask_sop("s_wqm_b64", true),
            Some(MaskSop::Unary(MaskOp::Wqm))
        );
        assert_eq!(
            mask_sop("s_orn2_b32", false),
            Some(MaskSop::Binary(MaskOp::OrN2))
        );
        assert_eq!(mask_sop("s_cselect_b64", true), Some(MaskSop::Cselect));
        assert_eq!(mask_sop("s_mov_b32", false), Some(MaskSop::Mov));
        assert_eq!(mask_sop("s_add_u32", false), None);
        assert_eq!(mask_sop("s_lshl_b64", true), None);
    }

    /// Every `_saveexec`/`_wrexec` stem GFX10 encodes.
    const EXEC_STEMS: [&str; 12] = [
        "and_saveexec", "or_saveexec", "xor_saveexec", "andn2_saveexec", "orn2_saveexec", "nand_saveexec",
        "nor_saveexec", "xnor_saveexec", "andn1_saveexec", "orn1_saveexec", "andn1_wrexec", "andn2_wrexec",
    ];

    fn exec_op(stem: &str) -> (MaskOp, bool) {
        match mask_sop(&format!("s_{stem}_b32"), false) {
            Some(MaskSop::Exec { op, exec_first, .. }) => (op, exec_first),
            other => panic!("{stem}: {other:?}"),
        }
    }

    #[test]
    fn exec_bits_match_the_isa_formulas() {
        let (s, e) = (0x1234_5678u32, 0x0ff0_f00fu32);
        for (stem, want) in [
            ("and_saveexec", s & e),
            ("or_saveexec", s | e),
            ("xor_saveexec", s ^ e),
            ("andn2_saveexec", s & !e),
            ("orn2_saveexec", s | !e),
            ("nand_saveexec", !(s & e)),
            ("nor_saveexec", !(s | e)),
            ("xnor_saveexec", !(s ^ e)),
            ("andn1_saveexec", !s & e),
            ("orn1_saveexec", !s | e),
            ("andn1_wrexec", !s & e),
            ("andn2_wrexec", s & !e),
        ] {
            let (op, first) = exec_op(stem);
            assert_eq!(exec_bits(op, first, s, e), Some(want), "{stem}");
        }
    }

    #[test]
    fn every_b32_exec_op_has_a_zeroing_upper_pad_for_wave64() {
        for stem in EXEC_STEMS {
            let (op, first) = exec_op(stem);
            let (s, e) = zero_upper(op, first).unwrap_or_else(|| panic!("{stem} has no zero pad"));
            assert_eq!(exec_bits(op, first, s, e), Some(0), "{stem}");
        }
    }

    #[test]
    fn wave32_b64_exec_upper_matches_v1_eval_w32_exec_hi() {
        let want = |stem: &str| match stem.split('_').next().unwrap() {
            "and" | "andn1" => Upper::Zero,
            "nand" | "orn2" => Upper::Ones,
            "or" | "xor" | "andn2" => Upper::Src,
            _ => Upper::NotSrc,
        };
        for stem in EXEC_STEMS {
            let (op, first) = exec_op(stem);
            assert_eq!(upper(op, first), Some(want(stem)), "{stem}");
        }
        assert_eq!(upper(MaskOp::Not, false), None);
    }

    #[test]
    fn mode_setreg_constant_folds() {
        let entry = ModeState::CONSOLE_ENTRY;
        assert_eq!(ModeState::from_bits(entry.bits()), entry);
        let size = |n: u16| (n - 1) << 11;
        let round_zero = entry.setreg(MODE_ID | size(2), 3).unwrap();
        assert_eq!(round_zero.round32, Rounding::Zero);
        assert_eq!(round_zero.round16_64, Rounding::NearestEven);
        let flush_all = entry.setreg(MODE_ID | (4 << 6) | size(4), 0).unwrap();
        assert_eq!(
            flush_all.denorm32,
            Denorm {
                flush_input: true,
                flush_output: true
            }
        );
        assert_eq!(flush_all.denorm16_64, flush_all.denorm32);
        assert_eq!(flush_all.ieee, entry.ieee);
        let denorm = entry.sopp(true, 0xF);
        assert!(!denorm.denorm32.flush_output && !denorm.denorm16_64.flush_input);
        assert_eq!(entry.sopp(false, 1).round32, Rounding::Positive);
    }

    #[test]
    fn mode_setreg_refuses_other_registers_and_execution_bits() {
        let entry = ModeState::CONSOLE_ENTRY;
        assert!(entry.setreg(2, 0).is_err());
        for other in [4, 5, 6, 7, 19, 22, 29] {
            assert!(entry.setreg(31 << 11 | other, 0).is_err(), "hwreg {other}");
        }
        assert!(entry.setreg(MODE_ID | (23 << 6), 1).is_err());
        assert!(entry.setreg(MODE_ID | (23 << 6), 0).is_ok());
    }

    #[test]
    fn mode_setreg_of_flat_scratch_base_keeps_the_mode() {
        let entry = ModeState::CONSOLE_ENTRY.setreg(MODE_ID | 1 << 11, 3).unwrap();
        // 0xF814/0xF815: the witness prologue's full 32-bit FLAT_SCRATCH_LO/HI writes.
        assert_eq!(entry.setreg(0xF814, 0), Ok(entry));
        assert_eq!(entry.setreg(0xF815, 0x400), Ok(entry));
    }

    fn exp(target: u32, compr: bool, en: u32, srcs: [u32; 4]) -> [u32; 2] {
        [
            0xF800_0000 | u32::from(compr) << 10 | 1 << 11 | target << 4 | en,
            srcs[0] | srcs[1] << 8 | srcs[2] << 16 | srcs[3] << 24,
        ]
    }

    #[test]
    fn export_patch_shape_accepts_nops_around_one_full_exp() {
        let [a, b] = exp(1, false, 0xF, [4, 5, 6, 7]);
        let patch = ExportPatch {
            mrt: 1,
            offset: 0,
            code: vec![0xBF80_0000, a, b, 0xBF80_0000],
        };
        let site = decode_patch(&patch).unwrap();
        assert_eq!(site.srcs, [Some(4), Some(5), Some(6), Some(7)]);
        assert_eq!((site.mrt, site.channels, site.done), (1, 0xF, true));
    }

    #[test]
    fn export_patch_shape_refusals() {
        let [a, b] = exp(0, false, 0x3, [1, 2, 0, 0]);
        let bad = |code: Vec<u32>, mrt| {
            decode_patch(&ExportPatch {
                mrt,
                offset: 0,
                code,
            })
            .unwrap_err()
        };
        assert_eq!(bad(vec![a, b], 1), "export patch shape");
        assert_eq!(bad(vec![a], 0), "export patch shape");
        assert_eq!(bad(vec![a, b, a, b], 0), "export patch shape");
        let [c, d] = exp(0, true, 0x3, [1, 0, 0, 0]);
        assert_eq!(bad(vec![c, d], 0), "export patch shape");
        assert_eq!(bad(vec![0x0600_0300, a, b], 0), "export patch shape");
        assert_eq!(bad(vec![], 0), "export patch shape");
        assert_eq!(bad(vec![0xBF82_0000, a, b], 0), "export patch shape");
    }

    #[test]
    fn export_patch_window_boundaries() {
        let [a, b] = exp(0, true, 0xF, [1, 2, 0, 0]);
        let words = [0xBF80_0000, a, b, 0xBF81_0000];
        let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let code = gfx10::decode(&bytes).unwrap();
        let patch = |offset, len| ExportPatch {
            mrt: 0,
            offset,
            code: vec![0; len],
        };
        assert_eq!(patch_window(&code, &patch(0, 3)), Ok((0..2, 1)));
        assert_eq!(patch_window(&code, &patch(1, 2)), Ok((1..2, 1)));
        assert_eq!(
            patch_window(&code, &patch(2, 1)),
            Err("export patch window")
        );
        assert_eq!(
            patch_window(&code, &patch(1, 1)),
            Err("export patch window")
        );
        assert_eq!(
            patch_window(&code, &patch(0, 1)),
            Err("export patch window shape")
        );
    }
}
