//! Gives captured code `v_mul_f32` and `v_add_f32` stubs for the `v_mad_f32`, `v_mac_f32` and `v_madak_f32` that gfx1036 lacks.
//!
//! No original instruction moves: a site becomes a branch to its stub behind the program, which branches back.

use vesuvite_shader::gfx10::{self, Encoding, Fields, Instruction, Operand, Valu};
use serde::{Deserialize, Serialize};

use super::SkipReason;
use super::isa_scan::{CodeFacts, HWREG_MODE, hwreg, scan, vgpr_end};
use super::pointers::{Addresses, Flow, Tag};
use super::program::NativeLaunch;

const S_NOP: u32 = 0xbf80_0000;
const S_BRANCH: u32 = 0xbf82_0000;
const VOP3: u32 = 0b110101 << 26;
const V_ADD_F32: u16 = 0x103;
const V_MUL_F32: u16 = 0x108;
const LITERAL: u32 = 0xff;
/// What LLVM writes into the third source field of a VOP3 instruction that takes two.
const UNUSED_SRC2: u32 = 0x80;
const VGPRS: u16 = 256;

/// How many instructions of each kind were rewritten, and what that took.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct RewriteStats {
    pub v_mad_f32: usize,
    pub v_mac_f32: usize,
    pub v_madak_f32: usize,
    /// The VGPR added for products whose destination is also the addend.
    pub scratch_vgpr: Option<u16>,
    pub stub_bytes: usize,
}

/// A launch of rewritten code.
#[derive(Debug, Clone)]
pub struct RewrittenLaunch {
    pub launch: NativeLaunch,
    /// Taken from the original code, whose length bounds its PC-relative loads.
    pub addresses: Addresses,
    pub stats: RewriteStats,
}

pub(super) struct Rewritten {
    pub code: Vec<u8>,
    pub facts: CodeFacts,
    pub stats: RewriteStats,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Removed {
    Mad,
    Mac,
    Madak,
}

fn removed(inst: &Instruction) -> Option<Removed> {
    match (inst.encoding, inst.opcode) {
        (Encoding::Vop3, 0x141) => Some(Removed::Mad),
        (Encoding::Vop2, 0x1f) | (Encoding::Vop3, 0x11f) => Some(Removed::Mac),
        (Encoding::Vop2, 0x21) => Some(Removed::Madak),
        _ => None,
    }
}

/// Whether `refusal`, the scan's first one of `code`, is about an instruction this module rewrites.
pub(super) fn names_first_site(code: &[u8], refusal: &str) -> bool {
    let first = gfx10::decode(code).ok().and_then(|list| list.into_iter().find(|i| removed(i).is_some()));
    first.is_some_and(|i| refusal.starts_with(&format!("{} at {:#x}: ", i.name().unwrap_or_default(), i.offset)))
}

/// A 9-bit operand code with its literal and input modifiers.
#[derive(Debug, Clone, Copy)]
struct Source {
    code: u32,
    literal: u32,
    neg: bool,
    abs: bool,
}

impl Source {
    fn vgpr(reg: u32) -> Self {
        Self { code: 256 + reg, literal: 0, neg: false, abs: false }
    }
}

#[derive(Debug, Clone, Copy)]
struct Site {
    dst: u32,
    src: [Source; 3],
    clamp: bool,
    omod: u32,
}

impl Site {
    fn of(inst: &Instruction, kind: Removed) -> Result<Self, String> {
        let name = inst.name().unwrap_or_default();
        let refuse = |why: &str| Err(format!("{name} at {:#x}: {why}", inst.offset));
        let (w0, last) = (inst.words[0], inst.words[inst.words.len() - 1]);
        let (dst, codes, neg, abs, clamp, omod) = match inst.encoding {
            Encoding::Vop3 => {
                let w1 = inst.words[1];
                let (dst, addend) = (w0 & 0xff, w1 >> 18 & 0x1ff);
                if w0 >> 11 & 0xf != 0 {
                    return refuse("has a nonzero op_sel");
                }
                let addend = match kind {
                    Removed::Mac if addend != 0 || w0 >> 10 & 1 != 0 || w1 >> 31 != 0 => {
                        return refuse("sets fields of the third source it does not have");
                    }
                    Removed::Mac => 256 + dst,
                    _ => addend,
                };
                (dst, [w1 & 0x1ff, w1 >> 9 & 0x1ff, addend], w1 >> 29, w0 >> 8 & 7, w0 >> 15 & 1 != 0, w1 >> 27 & 3)
            }
            _ => {
                let dst = w0 >> 17 & 0xff;
                let addend = if kind == Removed::Madak { LITERAL } else { 256 + dst };
                (dst, [w0 & 0x1ff, 256 + (w0 >> 9 & 0xff), addend], 0, 0, false, 0)
            }
        };
        for code in codes {
            match code {
                0xf9 => return refuse("has an SDWA operand"),
                0xfa => return refuse("has a DPP16 operand"),
                0xe9 | 0xea => return refuse("has a DPP8 operand"),
                0xfe => return refuse("reads lds_direct"),
                0xd1..=0xef => return refuse("has a reserved operand"),
                _ => {}
            }
        }
        let source = |i: usize| Source {
            code: codes[i],
            literal: if codes[i] == LITERAL { last } else { 0 },
            neg: neg >> i & 1 != 0,
            abs: abs >> i & 1 != 0,
        };
        Ok(Self { dst, src: [source(0), source(1), source(2)], clamp, omod })
    }

    /// Whether the product cannot go through the destination, which the addition still reads.
    fn needs_scratch(&self) -> bool {
        self.src[2].code == 256 + self.dst
    }

    /// AMD's GCN3 ISA, `V_MAD_F32`: "Gives same result as ADD after MUL_IEEE"; `V_MAC_F32` and `V_MADAK_F32` "translate to" it.
    fn stub(&self, product: u32) -> Vec<u32> {
        let [a, b, c] = self.src;
        let mut words = vop3(V_MUL_F32, product, [a, b], false, 0);
        words.extend(vop3(V_ADD_F32, self.dst, [Source::vgpr(product), c], self.clamp, self.omod));
        words
    }
}

fn vop3(op: u16, dst: u32, src: [Source; 2], clamp: bool, omod: u32) -> Vec<u32> {
    let bits = |of: fn(&Source) -> bool| u32::from(of(&src[0])) | u32::from(of(&src[1])) << 1;
    let w0 = VOP3 | u32::from(op) << 16 | u32::from(clamp) << 15 | bits(|s| s.abs) << 8 | dst;
    let w1 = bits(|s| s.neg) << 29 | omod << 27 | UNUSED_SRC2 << 18 | src[1].code << 9 | src[0].code;
    let literal = src.iter().find(|s| s.code == LITERAL).map(|s| s.literal);
    [w0, w1].into_iter().chain(literal).collect()
}

fn next(inst: &Instruction) -> usize {
    inst.offset + 4 * inst.words.len()
}

/// An `s_branch` at byte `from` to byte `to`.
fn branch(from: usize, to: usize) -> Result<u32, String> {
    let dwords = (to as i64 - from as i64 - 4) / 4;
    let simm = i16::try_from(dwords).map_err(|_| format!("a branch at {from:#x} cannot reach {to:#x}"))?;
    Ok(S_BRANCH | u32::from(simm as u16))
}

/// Where the `s_branch` `inst` goes.
fn branch_target(inst: &Instruction) -> Option<usize> {
    let delta = 4 * i64::from(inst.words[0] as u16 as i16);
    (inst.words[0] & 0xffff_0000 == S_BRANCH).then(|| usize::try_from(next(inst) as i64 + delta).ok())?
}

/// Whether `inst` may turn on f32 denormals: RDNA 1.0 ISA, `V_MAD_F32`: "denormals are flushed", in no mode kept.
fn may_enable_f32_denormals(inst: &Instruction) -> bool {
    let name = inst.name().unwrap_or_default();
    if name == "s_denorm_mode" {
        return inst.words[0] & 0b11 != 0;
    }
    if !matches!(name, "s_setreg_b32" | "s_setreg_imm32_b32") {
        return false;
    }
    let (register, end) = hwreg(&inst.fields(false));
    let start = (inst.words[0] >> 6 & 0x1f) as u16;
    let sets = |bit: u16| match name {
        "s_setreg_imm32_b32" => inst.words[1] >> (bit - start) & 1 != 0,
        _ => true,
    };
    register == HWREG_MODE && (4..6).any(|bit| (start..end).contains(&bit) && sets(bit))
}

/// Rewrites every reachable site of `code`, whose waves hold `vgprs` VGPRs of which the program declares `declared`.
pub(super) fn rewrite_mads(code: &[u8], wave64: bool, declared: u16, vgprs: u16) -> Result<Rewritten, SkipReason> {
    let refuse = SkipReason::MadRewrite;
    let (code, stats) = build(code, wave64, declared, vgprs).map_err(refuse)?;
    let facts = scan(&code, wave64, stats.scratch_vgpr.map_or(declared, |v| v + 1))?;
    Ok(Rewritten { code, facts, stats })
}

fn build(original: &[u8], wave64: bool, declared: u16, vgprs: u16) -> Result<(Vec<u8>, RewriteStats), String> {
    let list = gfx10::decode(original).map_err(|e| e.to_string())?;
    let mut stats = RewriteStats::default();
    let mut sites = Vec::new();
    for (i, inst) in list.iter().enumerate() {
        let name = inst.name().unwrap_or_default();
        let refuse = |why: String| Err(format!("{name} at {:#x}: {why}", inst.offset));
        if may_enable_f32_denormals(inst) {
            return refuse("may enable f32 denormals, which v_mad_f32 flushes and v_mul_f32 would keep".into());
        }
        if let Some(end) = vgpr_end(&inst.fields(wave64)).filter(|&end| end > declared) {
            return refuse(format!("names v{} of a program that declares {declared} VGPRs", end - 1));
        }
        if name == "s_clause" {
            let covered = (inst.words[0] & 0x3f) as usize + 1;
            if let Some(site) = list[i + 1..].iter().take(covered).find(|i| removed(i).is_some()) {
                return refuse(format!("its clause covers the {} at {:#x}", site.name().unwrap_or_default(), site.offset));
            }
        }
        if let Some(kind) = removed(inst) {
            match kind {
                Removed::Mad => stats.v_mad_f32 += 1,
                Removed::Mac => stats.v_mac_f32 += 1,
                Removed::Madak => stats.v_madak_f32 += 1,
            }
            sites.push((inst, Site::of(inst, kind)?));
        }
    }
    if sites.iter().any(|(_, s)| s.needs_scratch()) {
        if vgprs >= VGPRS {
            return Err(format!("needs a scratch VGPR beside the {vgprs} in use"));
        }
        let relative = |i: &&Instruction| i.name().is_some_and(|n| n.starts_with("v_movrel") || n.starts_with("v_swaprel"));
        if let Some(i) = list.iter().find(relative) {
            return Err(format!("{} at {:#x}: may index the scratch VGPR", i.name().unwrap_or_default(), i.offset));
        }
        stats.scratch_vgpr = Some(vgprs);
    }
    let mut code = original.to_vec();
    for (inst, site) in &sites {
        let stub = code.len();
        let mut words = vec![S_NOP; inst.words.len()];
        words[0] = branch(inst.offset, stub)?;
        code[inst.offset..next(inst)].copy_from_slice(&bytes(&words));
        let product = stats.scratch_vgpr.filter(|_| site.needs_scratch()).map_or(site.dst, u32::from);
        code.extend(bytes(&site.stub(product)));
        code.extend(bytes(&[branch(code.len(), next(inst))?]));
    }
    stats.stub_bytes = code.len() - original.len();
    check(original, &code, wave64, stats.scratch_vgpr).map_err(|why| format!("self-check: {why}"))?;
    Ok((code, stats))
}

fn bytes(words: &[u32]) -> Vec<u8> {
    words.iter().flat_map(|w| w.to_le_bytes()).collect()
}

/// Proves from the bytes alone that `rewritten` is `original` with each site going through its own stub.
pub(super) fn check(original: &[u8], rewritten: &[u8], wave64: bool, scratch: Option<u16>) -> Result<(), String> {
    let old = gfx10::decode(original).map_err(|e| e.to_string())?;
    let new = gfx10::decode(rewritten).map_err(|e| e.to_string())?;
    let at = |offset: usize| {
        let found = new.binary_search_by_key(&offset, |i| i.offset);
        found.map(|i| &new[i]).map_err(|_| format!("nothing decodes at {offset:#x}"))
    };
    let mut expected = original.to_vec();
    let (mut stub, mut count) = (original.len(), 0);
    for inst in &old {
        let there = at(inst.offset)?;
        let fields = inst.fields(wave64);
        if vgpr_end(&fields).is_some_and(|end| scratch.is_some_and(|v| end > v)) {
            return Err(format!("the instruction at {:#x} names the scratch VGPR", inst.offset));
        }
        if removed(inst).is_none() {
            count += 1;
            if there != inst {
                return Err(format!("the instruction at {:#x} changed", inst.offset));
            }
            continue;
        }
        let (mul, add) = (at(stub)?, at(next(at(stub)?))?);
        let back = at(next(add))?;
        if branch_target(there) != Some(stub) || branch_target(back) != Some(next(inst)) {
            return Err(format!("the site at {:#x} does not go through its stub at {stub:#x} and back", inst.offset));
        }
        let [product, sum] = expected_fields(fields, scratch).ok_or_else(|| format!("the site at {:#x} has no equal", inst.offset))?;
        for (got, opcode, want) in [(mul, V_MUL_F32, product), (add, V_ADD_F32, sum)] {
            let unused = got.words.get(1).map(|w| w >> 18 & 0x1ff);
            let is_op = (got.encoding, got.opcode, unused) == (Encoding::Vop3, opcode, Some(UNUSED_SRC2));
            if !is_op || got.fields(wave64) != Fields::Valu(want.clone()) {
                return Err(format!("the stub of {:#x} holds {got:x?} instead of {opcode:#x} {want:?}", inst.offset));
            }
        }
        expected[inst.offset..next(inst)].copy_from_slice(&bytes(&vec![S_NOP; inst.words.len()]));
        expected[inst.offset..inst.offset + 4].copy_from_slice(&there.words[0].to_le_bytes());
        (stub, count) = (next(back), count + 4);
    }
    if rewritten[..original.len()] != expected {
        return Err("bytes outside the sites changed".into());
    }
    if stub != rewritten.len() || count != new.len() {
        return Err(format!("{} instructions in {:#x} bytes, expected {count} in {stub:#x}", new.len(), rewritten.len()));
    }
    Ok(())
}

/// The decoded multiplication and addition equal to a decoded site.
fn expected_fields(site: Fields, scratch: Option<u16>) -> Option<[Valu; 2]> {
    let Fields::Valu(v) = site else { return None };
    let dst = v.dst?;
    let plain = Valu { dst: v.dst, src: v.src.clone(), neg: v.neg, abs: v.abs, clamp: v.clamp, omod: v.omod, ..Valu::default() };
    if v != plain {
        return None;
    }
    let (a, b, c) = match v.src[..] {
        [a, b] => (a, b, dst),
        [a, b, c] => (a, b, c),
        _ => return None,
    };
    let product = if c == dst { Operand::Vector { reg: u8::try_from(scratch?).ok()?, dwords: 1 } } else { dst };
    let mul = Valu { dst: Some(product), src: vec![a, b], neg: v.neg & 3, abs: v.abs & 3, ..Valu::default() };
    let [neg, abs] = [v.neg, v.abs].map(|bits| (bits >> 2) << 1);
    Some([mul, Valu { dst: v.dst, src: vec![product, c], neg, abs, clamp: v.clamp, omod: v.omod, ..Valu::default() }])
}

/// Refuses a program that loads the bytes of a site as data; a run-time index is already in [`Addresses::unproven`].
pub(super) fn refuse_sites_read_as_data(original: &NativeLaunch) -> Result<(), SkipReason> {
    let flow = Flow::of(&original.code, original.wave64, original.user_sgprs, &original.layout).map_err(SkipReason::UnprovenAddress)?;
    for (inst, s) in flow.iter() {
        let Fields::Smem { data: Some(Operand::Scalar { dwords, .. }), base: Operand::Scalar { code, dwords: 2 }, offset, soffset, .. } =
            inst.fields(original.wave64)
        else {
            continue;
        };
        let added = match soffset {
            Operand::Scalar { code: gfx10::NULL, .. } => 0,
            Operand::Scalar { code, .. } if let Tag::Const(c) = s.tag(code) => c as i32,
            _ => continue,
        };
        let Tag::Pc(Some(base)) = s.tag(code) else { continue };
        // The hardware may drop the low two bits of each part or of the sum; the range covers both.
        let parts = [i64::from(base), i64::from(offset), i64::from(added)];
        let start = parts.iter().map(|p| p & !3).sum::<i64>();
        let end = (parts.iter().sum::<i64>() & !3) + 4 * i64::from(dwords);
        let read = |i: &&Instruction| removed(i).is_some() && (i.offset as i64) < end && start < next(i) as i64;
        if let Some(site) = flow.code.iter().find(read) {
            return Err(SkipReason::MadRewrite(format!("the load at {:#x} reads the instruction at {:#x} as data", inst.offset, site.offset)));
        }
    }
    Ok(())
}
