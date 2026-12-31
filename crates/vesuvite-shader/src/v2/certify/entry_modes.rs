use super::{DepthMode, EntryFp32Mode};
use super::post_seal::linear_quads_complete;
use crate::HwStage;
use std::collections::BTreeSet;

/// The single entry point of an emitted module and its execution modes, with the capabilities and extensions declared.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct EntryModes {
    pub model: u32,
    pub entry: u32,
    pub name: Vec<u8>,
    pub local: Option<[u32; 3]>,
    pub maximal: bool,
    /// `QuadDerivativesKHR`, fragment only.
    pub quad: bool,
    /// `DerivativeGroupLinearKHR`, compute only.
    pub linear: bool,
    pub uniform: bool,
    pub fp32: EntryFp32Mode,
    /// `EarlyFragmentTests`, `DepthLess` or `DepthGreater`, fragment only.
    pub depth: DepthMode,
    pub depth_replacing: bool,
    pub half_modes: bool,
    /// `DenormPreserve 64`, legal only beside the width-16 modes (32_BIT_ONLY hosts mirror 16 and 64).
    pub denorm64_preserve: bool,
    pub capabilities: BTreeSet<u32>,
    pub extensions: BTreeSet<Vec<u8>>,
}

impl EntryModes {
    /// Derivatives over quads, by whichever mode the stage uses.
    pub fn quad_derivatives(&self) -> bool {
        self.quad || self.linear
    }
}

/// Scans a module instruction by instruction; [`EntryScanner::finish`] applies the stage-aware rules.
#[derive(Default)]
pub struct EntryScanner {
    modes: EntryModes,
    entry: Option<u32>,
    denorm_widths: Vec<u32>,
}

const EXT_MAXIMAL: &str = "SPV_KHR_maximal_reconvergence";
pub(super) const EXT_QUAD: &str = "SPV_KHR_quad_control";
pub(super) const EXT_DERIVATIVES: &str = "SPV_KHR_compute_shader_derivatives";
const EXT_UNIFORM: &str = "SPV_KHR_subgroup_uniform_control_flow";

/// A NUL-terminated literal with zero padding; the operands after it are not read.
fn literal(operands: &[u32]) -> Result<Vec<u8>, &'static str> {
    let mut name = Vec::new();
    for word in operands {
        let bytes = word.to_le_bytes();
        if let Some(nul) = bytes.iter().position(|&b| b == 0) {
            if bytes[nul..].iter().any(|&b| b != 0) {
                return Err("literal string padding");
            }
            name.extend_from_slice(&bytes[..nul]);
            return Ok(name);
        }
        name.extend_from_slice(&bytes);
    }
    Err("literal string without a terminator")
}

impl EntryScanner {
    /// The entry point's id once its `OpEntryPoint` was seen.
    pub fn entry(&self) -> Option<u32> {
        self.entry
    }

    pub fn observe(&mut self, inst: &[u32]) -> Result<(), &'static str> {
        let n = inst.len();
        let s = &mut self.modes;
        match inst.first().map(|&w| w as u16) {
            Some(10) if n >= 2 => {
                s.extensions.insert(literal(&inst[1..])?);
            }
            Some(17) if n == 2 => {
                s.capabilities.insert(inst[1]);
            }
            Some(15) => {
                if self.entry.is_some() || n < 4 {
                    return Err("not exactly one entry point");
                }
                s.name = literal(&inst[3..])?;
                s.model = inst[1];
                s.entry = inst[2];
                self.entry = Some(inst[2]);
            }
            Some(16) => {
                if n < 3 || self.entry != Some(inst[1]) {
                    return Err("execution mode of no entry point");
                }
                let once = |flag: &mut bool| if std::mem::replace(flag, true) { Err("repeated execution mode") } else { Ok(()) };
                match (inst[2], n) {
                    (17, 6) if s.local.is_none() => s.local = Some([inst[3], inst[4], inst[5]]),
                    (6023, 3) => once(&mut s.maximal)?,
                    (5088, 3) => once(&mut s.quad)?,
                    (5290, 3) => once(&mut s.linear)?,
                    (4421, 3) => once(&mut s.uniform)?,
                    (12, 3) => once(&mut s.depth_replacing)?,
                    (9 | 14 | 15, 3) if s.depth != DepthMode::Late => return Err("two depth test modes"),
                    (9, 3) => s.depth = DepthMode::Early,
                    (14, 3) => s.depth = DepthMode::Greater,
                    (15, 3) => s.depth = DepthMode::Less,
                    (16, _) => return Err("DepthUnchanged"),
                    (4459 | 4460, 4) => {
                        if self.denorm_widths.contains(&inst[3]) {
                            return Err("two denorm modes for one width");
                        }
                        self.denorm_widths.push(inst[3]);
                        match (inst[2], inst[3]) {
                            (4460, 32) => s.fp32 = EntryFp32Mode::FlushToZero,
                            (4459, 32) => s.fp32 = EntryFp32Mode::Preserve,
                            (4459, 16) => s.half_modes = true,
                            (4459, 64) => s.denorm64_preserve = true,
                            _ => return Err("denorm mode of another width"),
                        }
                    }
                    (5089, _) => return Err("RequireFullQuadsKHR"),
                    (5289, _) => return Err("DerivativeGroupQuadsKHR is not the guest's lane grouping"),
                    (9 | 12 | 14 | 15 | 17 | 6023 | 5088 | 5290 | 4421 | 4459 | 4460, _) => return Err("malformed execution mode"),
                    _ => {}
                }
            }
            Some(331) => return Err("OpExecutionModeId"),
            _ => {}
        }
        Ok(())
    }

    /// The modes, refused where one is illegal for the execution model or lacks its capability or extension.
    pub fn finish(self) -> Result<EntryModes, &'static str> {
        let s = self.modes;
        self.entry.ok_or("no entry point")?;
        let compute = match s.model {
            5 | 5365 => true,
            0 | 3 | 4 => false,
            _ => return Err("execution model"),
        };
        let cap = |c: u32| s.capabilities.contains(&c);
        let ext = |e: &str| s.extensions.contains(e.as_bytes());
        if compute != s.local.is_some() {
            return Err("LocalSize");
        }
        if s.quad && (s.model != 4 || !cap(5087) || !ext(EXT_QUAD)) {
            return Err("QuadDerivativesKHR outside a fragment entry or without SPV_KHR_quad_control");
        }
        if s.linear && (s.model != 5 || !cap(5350) || !ext(EXT_DERIVATIVES)) {
            return Err("DerivativeGroupLinearKHR outside a compute entry or without its capability");
        }
        if s.linear && !linear_quads_complete(s.local) {
            return Err("DerivativeGroupLinearKHR over an incomplete group of four");
        }
        if (s.depth != DepthMode::Late || s.depth_replacing) && s.model != 4 {
            return Err("depth mode outside a fragment entry");
        }
        if matches!(s.depth, DepthMode::Less | DepthMode::Greater) && !s.depth_replacing {
            return Err("conservative depth mode without DepthReplacing");
        }
        if s.maximal && !ext(EXT_MAXIMAL) {
            return Err("MaximallyReconvergesKHR without its extension");
        }
        if s.uniform && !ext(EXT_UNIFORM) {
            return Err("SubgroupUniformControlFlowKHR without its extension");
        }
        let denorm_cap = match s.fp32 {
            EntryFp32Mode::Unconstrained => true,
            EntryFp32Mode::FlushToZero => cap(4465),
            EntryFp32Mode::Preserve => cap(4464),
        };
        if s.denorm64_preserve && !s.half_modes {
            return Err("denorm mode of another width");
        }
        if !denorm_cap || ((s.half_modes || s.denorm64_preserve) && !cap(4464)) {
            return Err("denorm mode without its capability");
        }
        Ok(s)
    }
}

/// [`EntryScanner`] over a whole module.
pub fn scan_entry_modes(words: &[u32]) -> Result<EntryModes, &'static str> {
    if words.len() < 5 || words[0] != 0x0723_0203 {
        return Err("not SPIR-V");
    }
    let mut scanner = EntryScanner::default();
    let mut rest = &words[5..];
    while let Some(&head) = rest.first() {
        let n = (head >> 16) as usize;
        if n == 0 || n > rest.len() {
            return Err("truncated instruction");
        }
        let (inst, tail) = rest.split_at(n);
        rest = tail;
        scanner.observe(inst)?;
    }
    scanner.finish()
}

/// The `OpEntryPoint` execution model of a stage.
pub const fn execution_model(stage: HwStage) -> Option<u32> {
    match stage {
        HwStage::Vs => Some(0),
        HwStage::Gs => Some(3),
        HwStage::Ps => Some(4),
        HwStage::Cs => Some(5),
        HwStage::Ms => Some(5365),
        _ => None,
    }
}
