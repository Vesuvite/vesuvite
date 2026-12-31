//! Which captured machine code may run in a bare compute IB.
//!
//! The scan is the only guard against opcodes GFX10.3 dropped: the iGPU writes 0 for `v_mad_f32` and its kin and runs on.
//! The refused set is every opcode of the decoder's tables that LLVM 23 decodes for `gfx1010` and not for `gfx1036`.

use vesuvite_shader::gfx10::{self, Encoding, Fields, Instruction, Operand};

use super::SkipReason;
use super::types::{CensusEncoding, removed_on_gfx1036};

/// What the driver must know about a program that may be submitted.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CodeFacts {
    /// The code holds FLAT or GLOBAL accesses, whose addresses come from captured 64-bit pointers.
    pub raw_memory: bool,
}

pub(super) const HWREG_MODE: u16 = 1;
const HWREG_FLAT_SCR_LO: u16 = 20;
const HWREG_FLAT_SCR_HI: u16 = 21;
/// `MODE` bits a program may set: round, denorm, `DX10_CLAMP` and `IEEE`; the ones above enable exceptions and debug.
const MODE_BITS: u16 = 10;

/// Decodes the reachable code of a program and refuses what the oracle must not submit.
pub fn scan(code: &[u8], wave64: bool, vgprs: u16) -> Result<CodeFacts, SkipReason> {
    let forbid = |pc: usize, name: &str, why: &str| SkipReason::ForbiddenInstruction(format!("{name} at {pc:#x}: {why}"));
    let instructions =
        gfx10::decode(code).map_err(|e| SkipReason::ForbiddenInstruction(format!("undecodable reachable code: {e}")))?;
    let mut facts = CodeFacts::default();
    for (i, inst) in instructions.iter().enumerate() {
        let Some(name) = inst.name() else {
            return Err(forbid(inst.offset, &format!("{:?} opcode {:#x}", inst.encoding, inst.opcode), "unknown opcode"));
        };
        let fields = inst.fields(wave64);
        if let Some(why) = missing(inst, name) {
            return Err(SkipReason::UnsupportedOpcode(format!("{name} at {:#x}: {why}", inst.offset)));
        }
        if let Some(why) = refusal(inst, name, &fields) {
            return Err(forbid(inst.offset, name, why));
        }
        if name == "s_setpc_b64" && !is_far_jump(code, &instructions[..=i]) {
            return Err(forbid(inst.offset, name, "indirect jump past the scanned code"));
        }
        if let Some(end) = vgpr_end(&fields).filter(|&end| end > vgprs) {
            return Err(SkipReason::LaunchState(format!(
                "{name} at {:#x} names v{} of a program that declares {vgprs} VGPRs",
                inst.offset,
                end - 1
            )));
        }
        facts.raw_memory |= matches!(inst.encoding, Encoding::Flat | Encoding::Global);
    }
    Ok(facts)
}

/// Why the iGPU cannot run `inst` as the console does, whatever its operands.
fn missing(inst: &Instruction, name: &str) -> Option<&'static str> {
    match inst.encoding {
        Encoding::Vop2 => removed_on_gfx1036(CensusEncoding::Vop2, name),
        Encoding::Vop3 => removed_on_gfx1036(CensusEncoding::Vop3, name),
        _ => None,
    }
    .or(match name {
        n if n.starts_with("s_store") || n.starts_with("s_buffer_store") => Some("scalar stores do not exist on GFX10.3"),
        "s_dcache_wb" | "s_dcache_discard" | "s_dcache_discard_x2" => Some("scalar stores do not exist on GFX10.3"),
        n if n.starts_with("s_atomic") || n.starts_with("s_buffer_atomic") => Some("scalar atomics do not exist on GFX10.3"),
        "v_mul_lo_i32" | "s_get_waveid_in_workgroup" => Some("removed from GFX10.3"),
        n if n.starts_with("image_bvh") => Some("the iGPU has it, but no capture holds the acceleration structure it reads"),
        _ => None,
    })
}

fn refusal(inst: &Instruction, name: &str, fields: &Fields) -> Option<&'static str> {
    if matches!(fields, Fields::Ds { gds: true, .. }) || name.starts_with("ds_gws") || name == "ds_ordered_count" {
        return Some("global data share, wave sync or ordered count state is not set up");
    }
    match inst.encoding {
        Encoding::Scratch => return Some("scratch memory is not set up"),
        Encoding::Exp | Encoding::Vintrp => return Some("a compute wave has no export or parameter space"),
        _ => {}
    }
    match name {
        n if n.starts_with("s_sendmsg") => Some("raises a message to the driver or fixed function"),
        n if n.contains("scratch") => Some("scratch memory is not set up"),
        "s_trap" | "s_rfe_b64" | "s_sethalt" | "s_setkill" => Some("needs a trap handler or stops the wave"),
        "s_cbranch_cdbgsys" | "s_cbranch_cdbguser" | "s_cbranch_cdbgsys_or_user" | "s_cbranch_cdbgsys_and_user" => {
            Some("branches on debugger state")
        }
        "s_memtime" | "s_memrealtime" => Some("reads a clock"),
        "s_endpgm_ordered_ps_done" => Some("ends a pixel wave"),
        "s_swappc_b64" | "s_call_b64" => Some("calls code the scan does not follow"),
        "s_getreg_b32" if hwreg(fields).0 != HWREG_MODE => Some("reads a hardware register outside MODE"),
        "s_setreg_b32" | "s_setreg_imm32_b32" => match hwreg(fields) {
            (HWREG_MODE, end) if end <= MODE_BITS => None,
            (HWREG_FLAT_SCR_LO | HWREG_FLAT_SCR_HI, _) => None,
            _ => Some("writes a privileged hardware register"),
        },
        _ => None,
    }
}

/// The register a `s_getreg`/`s_setreg` immediate names and the bit past its field.
pub(super) fn hwreg(fields: &Fields) -> (u16, u16) {
    let Fields::Sop { imm: Some(imm), .. } = *fields else {
        return (u16::MAX, u16::MAX);
    };
    (imm & 0x3f, (imm >> 6 & 0x1f) + (imm >> 11) + 1)
}

/// Whether the `s_setpc_b64` ending `run` is the compiler's far jump, whose target `gfx10::decode` followed: decoded
/// alone, the sequence from its `s_getpc_b64` on resolves to a target outside itself, which only a followed jump reports.
fn is_far_jump(code: &[u8], run: &[Instruction]) -> bool {
    let [before @ .., setpc] = run else { return false };
    let mut at = setpc.offset;
    for inst in before.iter().rev().take(4) {
        if inst.offset + 4 * inst.words.len() != at || inst.encoding == Encoding::Sopp {
            return false;
        }
        at = inst.offset;
        if inst.name() == Some("s_getpc_b64") {
            return gfx10::decode(&code[at..setpc.offset + 4]).is_err();
        }
    }
    false
}

/// One past the highest VGPR the operands name.
pub(super) fn vgpr_end(fields: &Fields) -> Option<u16> {
    let mut end = None;
    let mut see = |o: &Operand| {
        if let Operand::Vector { reg, dwords } = *o {
            end = end.max(Some(u16::from(reg) + u16::from(dwords)));
        }
    };
    match fields {
        Fields::Valu(v) => v.dst.iter().chain(&v.carry).chain(&v.src).for_each(&mut see),
        Fields::Ds { dst, addr, data, .. } => dst.iter().chain(addr).chain(data).for_each(&mut see),
        Fields::Buffer { data, addr, offen, idxen, .. } => {
            data.iter().for_each(&mut see);
            if *offen || *idxen {
                see(addr);
            }
        }
        Fields::Image { data, addr, .. } => std::iter::once(data).chain(addr).for_each(&mut see),
        Fields::Flat { dst, addr, data, .. } => dst.iter().chain(addr).chain(data).for_each(&mut see),
        Fields::Sop { .. } | Fields::Sopp { .. } | Fields::Smem { .. } | Fields::Vintrp { .. } | Fields::Exp { .. } => {}
    }
    end
}
