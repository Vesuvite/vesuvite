//! Guest MODE states and row assertions shared by the ALU evaluation suites.
use super::spv_eval::*;

pub(crate) fn s_denorm_mode(imm: u32) -> u32 {
    0xBFA5_0000 | imm
}

/// RDNA2 MODE.FP_DENORM single-precision field: bit 0 allows input denorms, bit 1 output denorms.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum GuestDenorm32 {
    FlushBoth,
    FlushOutput,
    FlushInput,
    Preserve,
}

impl GuestDenorm32 {
    pub(crate) const ALL: [Self; 4] = [Self::FlushBoth, Self::FlushOutput, Self::FlushInput, Self::Preserve];
    /// v2 `ModeState::CONSOLE_ENTRY` (R7, `FLOAT_MODE = 0xC0`): FP32 input and output flush.
    pub(crate) const ENTRY: Self = Self::FlushBoth;

    pub(crate) fn field(self) -> usize {
        match self {
            Self::FlushBoth => 0,
            Self::FlushOutput => 1,
            Self::FlushInput => 2,
            Self::Preserve => 3,
        }
    }

    pub(crate) fn prefix(self) -> Vec<u32> {
        vec![s_denorm_mode(0b1100 | self.field() as u32)]
    }
}

/// The f32-visible MODE state of a guest program.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct GuestMode {
    pub(crate) denorm32: GuestDenorm32,
    pub(crate) ieee: bool,
    pub(crate) dx10_clamp: bool,
}

impl GuestMode {
    pub(crate) const ENTRY: Self = Self { denorm32: GuestDenorm32::ENTRY, ieee: false, dx10_clamp: true };

    /// `s_setreg_imm32_b32 hwreg(HW_REG_MODE, 4, 6)`: FP_DENORM (f16/f64 preserved), DX10_CLAMP and IEEE; the entry state needs none.
    pub(crate) fn prefix(self) -> Vec<u32> {
        if self == Self::ENTRY {
            return Vec::new();
        }
        let value = self.denorm32.field() as u32 | 0b1100 | u32::from(self.dx10_clamp) << 4 | u32::from(self.ieee) << 5;
        vec![0xB000_0000 | 21 << 23 | 5 << 11 | 4 << 6 | 1, value]
    }

    /// Hardware ignores OMOD under `MODE.IEEE` or enabled output denormals.
    pub(crate) fn applies_omod(self) -> bool {
        !self.ieee && self.denorm32.field() & 2 == 0
    }
}

/// One v2 op over `Fp32Caps::ALL`, exact under every host behaviour left open, host NaNs canonicalized.
pub(crate) fn assert_v2_rows(name: &str, inst: &[u32], rows: &[([u32; 4], u32)]) {
    let base = Fp32EvalCfg { clobber_nan: true, ..Default::default() };
    for caps in Fp32Caps::ALL {
        let compiled = CompiledAlu::compile_selected(&[], inst, caps);
        for &(inputs, want) in rows {
            compiled.assert_host_exact(inputs, want, base, name);
        }
    }
}
