//! Runs captured compute dispatches as their untouched RDNA2 machine code on the host `gfx1036` iGPU through raw PM4, as ground truth for the `v2` translations.

pub mod bind;
pub mod compare;
pub mod descriptors;
pub mod driver;
pub mod exec;
pub mod formats;
pub mod plan_report;
pub mod pointers;
pub mod program;
pub mod report;
pub mod rewrite;
pub mod textures;
pub mod tier;

#[path = "../../gfx1036_isa_matrix/drm_bo.rs"]
mod drm_bo;
#[path = "../../gfx1036_isa_matrix/drm_ffi.rs"]
mod drm_ffi;
mod isa_scan;
#[path = "../../gfx1036_isa_matrix/pm4.rs"]
mod pm4;
#[path = "../../gfx1036_isa_matrix/types.rs"]
mod types;

#[cfg(test)]
mod exec_tests;
#[cfg(test)]
mod program_tests;
#[cfg(test)]
mod rewrite_live_tests;
#[cfg(test)]
mod rewrite_tests;

use std::fmt;

/// Why a compute sample has no native result. Every sample without one carries exactly one of these.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, serde::Serialize)]
#[serde(tag = "reason", content = "detail", rename_all = "snake_case")]
pub enum SkipReason {
    /// The replay harness never admitted the sample, so no captured inputs or `v2` run exist to compare.
    NotAdmitted(String),
    /// A target failed to translate the sample's shader or to attest the result, which fails the run.
    TranslationFailed(String),
    /// The sample was admitted but its three targets have no common replay plan.
    ReplayPlan(String),
    /// The container holds no single native compute program.
    NoNativeProgram(String),
    /// The program holds an instruction that is unsafe in a bare compute IB or cannot be reproduced there.
    ForbiddenInstruction(String),
    /// The program holds an instruction the iGPU lacks, or an `image_bvh` one, whose acceleration structure no capture holds.
    UnsupportedOpcode(String),
    /// The program's `v_mad_f32`, `v_mac_f32` or `v_madak_f32` have no provably equal `v_mul_f32` and `v_add_f32` in place.
    MadRewrite(String),
    /// `COMPUTE_PGM_RSRC2` or the root layout asks for state the oracle does not set up (scratch, traps, more SGPRs).
    LaunchState(String),
    /// A descriptor the program reads was not captured.
    MissingBinding(String),
    /// The program forms an address that no captured extent bounds, so a run could fault the iGPU.
    UnprovenAddress(String),
    /// A captured texture has no exact linear `T#`.
    TextureEncoding(String),
    /// A captured sampler has no exact `S#`.
    SamplerEncoding(String),
    /// A captured buffer view has no exact `V#`.
    BufferEncoding(String),
    /// The dispatch is empty or not the one the replay runs.
    Dispatch(String),
    /// The dispatch may outlast the iGPU's job timeout, or nothing measured how long it takes.
    TooSlow(String),
}

impl SkipReason {
    /// The denominator key this reason is counted under.
    pub const fn key(&self) -> &'static str {
        match self {
            Self::NotAdmitted(_) => "not_admitted",
            Self::TranslationFailed(_) => "translation_failed",
            Self::ReplayPlan(_) => "replay_plan",
            Self::NoNativeProgram(_) => "no_native_program",
            Self::ForbiddenInstruction(_) => "forbidden_instruction",
            Self::UnsupportedOpcode(_) => "gfx1036_unsupported_opcode",
            Self::MadRewrite(_) => "mad_rewrite",
            Self::LaunchState(_) => "launch_state",
            Self::MissingBinding(_) => "missing_binding",
            Self::UnprovenAddress(_) => "unproven_address",
            Self::TextureEncoding(_) => "texture_encoding",
            Self::SamplerEncoding(_) => "sampler_encoding",
            Self::BufferEncoding(_) => "buffer_encoding",
            Self::Dispatch(_) => "dispatch",
            Self::TooSlow(_) => "too_slow",
        }
    }
}

impl fmt::Display for SkipReason {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let (Self::NotAdmitted(d)
        | Self::TranslationFailed(d)
        | Self::ReplayPlan(d)
        | Self::NoNativeProgram(d)
        | Self::ForbiddenInstruction(d)
        | Self::UnsupportedOpcode(d)
        | Self::MadRewrite(d)
        | Self::LaunchState(d)
        | Self::MissingBinding(d)
        | Self::UnprovenAddress(d)
        | Self::TextureEncoding(d)
        | Self::SamplerEncoding(d)
        | Self::BufferEncoding(d)
        | Self::Dispatch(d)
        | Self::TooSlow(d)) = self;
        write!(f, "{}: {d}", self.key())
    }
}
