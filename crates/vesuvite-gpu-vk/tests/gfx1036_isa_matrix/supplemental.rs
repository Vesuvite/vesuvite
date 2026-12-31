//! F228/F246/F255 witnesses outside the frozen manifest: an inline cell table with its own ledger; never touches `manifest.tsv` or `accounting::Ledger`.

use std::collections::BTreeMap;

use super::asm::v;
use super::inputs::MAX_LANES;
use super::kernel_gen::{KernelBuilder, build_input_load_v};
use super::types::*;

const TAG_BASE: u32 = 0x5355_0000;
const DST: u8 = 32;
const A: u8 = 8;
const B: u8 = 9;
const C: u8 = 10;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Finding {
    F228,
    F246,
    F255,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Op {
    CvtF32F64,
    MadLegacyF32,
    MacLegacyF32,
}

impl Op {
    pub const fn name(self) -> &'static str {
        match self {
            Self::CvtF32F64 => "v_cvt_f32_f64",
            Self::MadLegacyF32 => "v_mad_legacy_f32",
            Self::MacLegacyF32 => "v_mac_legacy_f32",
        }
    }

    pub const fn vop3_opcode(self) -> u16 {
        match self {
            Self::CvtF32F64 => 0x18f,
            Self::MadLegacyF32 => 0x140,
            Self::MacLegacyF32 => 0x106,
        }
    }

    const fn operands(self) -> usize {
        match self {
            Self::CvtF32F64 => 1,
            Self::MadLegacyF32 | Self::MacLegacyF32 => 3,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Omod {
    X2 = 1,
    X4 = 2,
    D2 = 3,
}

impl Omod {
    pub const ALL: [Self; 3] = [Self::X2, Self::X4, Self::D2];

    pub const fn token(self) -> &'static str {
        match self {
            Self::X2 => "omodx2",
            Self::X4 => "omodx4",
            Self::D2 => "omodd2",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SupplementalCell {
    pub finding: Finding,
    pub op: Op,
    pub omod: Omod,
    pub clamp: bool,
    /// Operand bits in source order; `v_cvt_f32_f64` reads only `inputs[0]` as f64 bits.
    pub inputs: [u64; 3],
    /// Seeds the non-witness lanes, which carry low-mantissa neighbours of the witness.
    pub seed: u32,
    pub width: Wave,
    pub why: &'static str,
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct SupplementalKey {
    pub opcode: u16,
    pub encoding: CensusEncoding,
    pub modifiers: Vec<String>,
    pub input_bits: Vec<u64>,
    pub seed: u32,
    pub width: Wave,
}

const F228_INPUTS: [(u64, &str); 10] = [
    (0x0000_0000_0000_0000, "+0"),
    (0x8000_0000_0000_0000, "-0"),
    (0x36a0_0000_0000_0000, "f32 min subnormal 2^-149"),
    (0xb6a0_0000_0000_0000, "-2^-149"),
    (
        0x3690_0000_0000_0000,
        "2^-150: narrowing tie to 0 unless OMOD scales first",
    ),
    (0x36a8_0000_0000_0000, "1.5*2^-149: subnormal tie to even"),
    (0x3810_0000_0000_0000, "f32 min normal 2^-126"),
    (0x3ff0_0000_1000_0000, "1+2^-24: normal tie to even (down)"),
    (0x3ff0_0000_3000_0000, "1+3*2^-24: normal tie to even (up)"),
    (0x47ef_ffff_f000_0000, "f32 max + half ulp: overflow tie"),
];

const F246_INPUTS: [([u32; 3], &str); 6] = [
    (
        [0x3f80_0001, 0x3f7f_ffff, 0xbf80_0000],
        "cancellation: unfused 0, fused 2^-24-2^-47",
    ),
    (
        [0x3f80_0001, 0x3f80_0001, 0xbf80_0002],
        "cancellation: unfused 0, fused 2^-46",
    ),
    (
        [0x3f80_0000, 0x3f80_0000, 0x3380_0000],
        "1+2^-24 tie: OMOD after rounding gives 2.0",
    ),
    (
        [0x3f80_0000, 0x3f80_0000, 0x33c0_0000],
        "1+1.5*2^-24 rounds up before OMOD",
    ),
    (
        [0x0080_0000, 0x3f80_0000, 0x0000_0000],
        "2^-126 scaled across the subnormal boundary",
    ),
    (
        [0x0000_0000, 0x7f80_0000, 0x3f80_0000],
        "legacy 0*Inf=0 then +1 then OMOD",
    ),
];

const F255_NAN_AND_INVALID: [([u32; 3], &str); 7] = [
    (
        [0xffc1_2345, 0x3f80_0000, 0x3f80_0000],
        "negative quiet NaN payload in src0",
    ),
    (
        [0x3f80_0000, 0x7f80_0001, 0x3f80_0000],
        "signalling NaN payload in src1",
    ),
    (
        [0x3f80_0000, 0x3f80_0000, 0x7fc0_0abc],
        "quiet NaN payload in src2",
    ),
    (
        [0x7fc0_0001, 0xffc0_0002, 0x7fc0_0003],
        "NaN in every operand: which payload wins",
    ),
    (
        [0x8000_0000, 0xffc1_2345, 0x3f80_0000],
        "legacy -0*NaN=0 then +1",
    ),
    (
        [0x0000_0000, 0xff80_0000, 0x8000_0000],
        "invalid 0*-Inf under the legacy rule, plus -0",
    ),
    (
        [0x7f80_0000, 0x3f80_0000, 0xff80_0000],
        "invalid Inf-Inf default NaN bits",
    ),
];

const F255_ZERO_BEFORE_CLAMP: [([u32; 3], &str); 3] = [
    (
        [0x0000_0000, 0x7fc0_0000, 0xbf80_0000],
        "0*NaN=0, -1 scaled, clamped to 0",
    ),
    (
        [0x7f80_0000, 0x0000_0000, 0x3f00_0000],
        "Inf*0=0, 0.5 scaled, then clamp",
    ),
    (
        [0x0000_0000, 0x7f80_0000, 0x7fc0_0abc],
        "0*Inf=0 plus NaN src2, then clamp",
    ),
];

const WIDTHS: [Wave; 2] = [Wave::W32, Wave::W64];

fn f32_triplet(bits: [u32; 3]) -> [u64; 3] {
    bits.map(u64::from)
}

/// The inline table: every finding witness for every OMOD, at both guest widths.
pub fn cells() -> Vec<SupplementalCell> {
    let mut out = Vec::new();
    let mut push = |finding, op, omod, clamp, inputs, seed, why| {
        for width in WIDTHS {
            out.push(SupplementalCell {
                finding,
                op,
                omod,
                clamp,
                inputs,
                seed,
                width,
                why,
            });
        }
    };
    for (i, &(bits, why)) in F228_INPUTS.iter().enumerate() {
        for omod in Omod::ALL {
            push(
                Finding::F228,
                Op::CvtF32F64,
                omod,
                false,
                [bits, 0, 0],
                0x2280 + i as u32,
                why,
            );
        }
    }
    for op in [Op::MadLegacyF32, Op::MacLegacyF32] {
        for (i, &(bits, why)) in F246_INPUTS.iter().enumerate() {
            for omod in Omod::ALL {
                push(
                    Finding::F246,
                    op,
                    omod,
                    false,
                    f32_triplet(bits),
                    0x2460 + i as u32,
                    why,
                );
            }
        }
        for (i, &(bits, why)) in F255_NAN_AND_INVALID.iter().enumerate() {
            for omod in Omod::ALL {
                push(
                    Finding::F255,
                    op,
                    omod,
                    false,
                    f32_triplet(bits),
                    0x2550 + i as u32,
                    why,
                );
            }
        }
        for (i, &(bits, why)) in F255_ZERO_BEFORE_CLAMP.iter().enumerate() {
            for omod in Omod::ALL {
                push(
                    Finding::F255,
                    op,
                    omod,
                    true,
                    f32_triplet(bits),
                    0x2558 + i as u32,
                    why,
                );
            }
        }
    }
    out
}

impl SupplementalCell {
    pub fn modifiers(&self) -> Vec<String> {
        let mut tokens: Vec<String> = [self.clamp.then_some("clamp"), Some(self.omod.token())]
            .into_iter()
            .flatten()
            .map(str::to_owned)
            .collect();
        tokens.sort();
        tokens
    }

    /// The manifest-shaped projection; it must never name a frozen manifest row.
    pub fn cell_key(&self) -> CellKey {
        CellKey {
            encoding: CensusEncoding::Vop3,
            name: self.op.name().to_owned(),
            modifiers: self.modifiers(),
        }
    }

    pub fn key(&self) -> SupplementalKey {
        SupplementalKey {
            opcode: self.op.vop3_opcode(),
            encoding: CensusEncoding::Vop3,
            modifiers: self.modifiers(),
            input_bits: self.inputs[..self.op.operands()].to_vec(),
            seed: self.seed,
            width: self.width,
        }
    }

    pub fn words(&self) -> [u32; 2] {
        let src2 = match self.op {
            Op::CvtF32F64 => 0,
            Op::MadLegacyF32 => v(u32::from(C)),
            Op::MacLegacyF32 => v(u32::from(DST)),
        };
        let src1 = if self.op == Op::CvtF32F64 {
            0
        } else {
            v(u32::from(B))
        };
        super::asm::vop3_mod(
            u32::from(self.op.vop3_opcode()),
            u32::from(DST),
            v(u32::from(A)),
            src1,
            src2,
            0,
            0,
            0,
            self.omod as u32,
            self.clamp,
        )
    }

    /// Operand bits for `lane`: every fourth lane is the witness itself, the rest flip its low three bits.
    pub fn lane_inputs(&self, lane: usize) -> [u64; 3] {
        if lane % 4 == 0 {
            return self.inputs;
        }
        std::array::from_fn(|operand| {
            let mix =
                splitmix64((u64::from(self.seed) << 32) | ((lane as u64) << 8) | operand as u64);
            self.inputs[operand] ^ (mix & 0x7)
        })
    }

    pub fn targets(&self) -> &'static [Target] {
        match self.width {
            Wave::W64 => &[Target::Radv64, Target::Radv32, Target::Rtx4090_32],
            Wave::W32 => &[Target::Radv32, Target::Rtx4090_32],
        }
    }

    pub fn build_case(&self, index: usize) -> Result<Case, Failure> {
        let tag = TAG_BASE + index as u32;
        let column = |f: &dyn Fn([u64; 3]) -> u32| -> [u32; MAX_LANES] {
            std::array::from_fn(|lane| f(self.lane_inputs(lane)))
        };
        let mut b = KernelBuilder::new(self.width, true, tag);
        b.set_float_env(RAW_FLOAT_MODE, RAW_DX10_CLAMP, RAW_IEEE_MODE)
            .emit_prologue();
        match self.op {
            Op::CvtF32F64 => {
                let lo = b.add_input_column(column(&|x| x[0] as u32));
                let hi = b.add_input_column(column(&|x| (x[0] >> 32) as u32));
                build_input_load_v(&mut b, A, lo);
                build_input_load_v(&mut b, B, hi);
            }
            Op::MadLegacyF32 | Op::MacLegacyF32 => {
                let accumulator = if self.op == Op::MacLegacyF32 { DST } else { C };
                for (operand, vgpr) in [(0, A), (1, B), (2, accumulator)] {
                    let col = b.add_input_column(column(&|x| x[operand] as u32));
                    build_input_load_v(&mut b, vgpr, col);
                }
            }
        }
        b.note_vgpr_range(A, 3).note_vgpr_range(DST, 1);
        let words = self.words();
        b.mark_target_pc();
        b.emit_pair(words)
            .emit_store_vgprs(&[DST])
            .emit_store_completion()
            .emit_epilogue()
            .observe_standard_frame()
            .observe_vgpr(0, "dst", ValueKind::Float32, PrecisionRule::ExactBits);
        let witness = Witness {
            key: self.cell_key(),
            opcode: self.op.vop3_opcode(),
            words: words.to_vec(),
            stage: HwStage::Cs,
            wave: self.width,
            hash: 0,
            offset: 0,
        };
        let id = CaseId {
            cell: CellId(u16::MAX),
            guest: self.width,
            variant: VariantId::Directed,
        };
        b.finalize(id, &witness, "supplemental")
    }
}

fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RowOutcome {
    Pending,
    /// The raw gfx1036 reference ran and its capture frame verified.
    Executed,
    Compared,
    Mismatched(usize),
    Failed(String),
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct KeyCounts {
    pub expected: usize,
    pub executed: usize,
    pub compared: usize,
    pub mismatched: usize,
}

/// One row per `(key, target)`: `RawGfx1036` is the reference, each Vulkan target is compared against it.
#[derive(Debug)]
pub struct SupplementalLedger {
    rows: BTreeMap<(SupplementalKey, Target), RowOutcome>,
}

impl SupplementalLedger {
    pub fn new(cells: &[SupplementalCell]) -> Result<Self, String> {
        let mut rows = BTreeMap::new();
        for cell in cells {
            let key = cell.key();
            for &target in std::iter::once(&Target::RawGfx1036).chain(cell.targets()) {
                if rows
                    .insert((key.clone(), target), RowOutcome::Pending)
                    .is_some()
                {
                    return Err(format!("duplicate supplemental row {key:?} {target:?}"));
                }
            }
        }
        Ok(Self { rows })
    }

    pub fn record(
        &mut self,
        key: &SupplementalKey,
        target: Target,
        outcome: RowOutcome,
    ) -> Result<(), String> {
        let valid = match (target, &outcome) {
            (_, RowOutcome::Pending) => false,
            (Target::RawGfx1036, RowOutcome::Executed | RowOutcome::Failed(_)) => true,
            (Target::RawGfx1036, _) => false,
            (_, RowOutcome::Executed) => false,
            _ => true,
        };
        if !valid {
            return Err(format!("{outcome:?} is not a {target:?} outcome"));
        }
        let row = self
            .rows
            .get_mut(&(key.clone(), target))
            .ok_or_else(|| format!("unknown supplemental row {key:?} {target:?}"))?;
        if *row != RowOutcome::Pending {
            return Err(format!("row {key:?} {target:?} recorded twice"));
        }
        *row = outcome;
        Ok(())
    }

    pub fn counts(&self) -> BTreeMap<SupplementalKey, KeyCounts> {
        let mut out: BTreeMap<SupplementalKey, KeyCounts> = BTreeMap::new();
        for ((key, _), outcome) in &self.rows {
            let c = out.entry(key.clone()).or_default();
            c.expected += 1;
            match outcome {
                RowOutcome::Executed => c.executed += 1,
                RowOutcome::Compared => {
                    c.executed += 1;
                    c.compared += 1;
                }
                RowOutcome::Mismatched(_) => {
                    c.executed += 1;
                    c.compared += 1;
                    c.mismatched += 1;
                }
                RowOutcome::Pending | RowOutcome::Failed(_) => {}
            }
        }
        out
    }

    pub fn totals(&self) -> KeyCounts {
        self.counts()
            .values()
            .fold(KeyCounts::default(), |acc, c| KeyCounts {
                expected: acc.expected + c.expected,
                executed: acc.executed + c.executed,
                compared: acc.compared + c.compared,
                mismatched: acc.mismatched + c.mismatched,
            })
    }

    /// Every row that is not a verified raw execution or a clean Vulkan comparison.
    pub fn problems(&self) -> Vec<String> {
        self.rows
            .iter()
            .filter(|(_, o)| !matches!(o, RowOutcome::Executed | RowOutcome::Compared))
            .map(|((key, target), o)| format!("{key:?} {target:?}: {o:?}"))
            .collect()
    }
}
