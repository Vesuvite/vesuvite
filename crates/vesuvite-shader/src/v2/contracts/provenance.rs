use super::super::ir::{AccessRole, DescKind};
use super::LoopCap;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ProvenanceArm {
    Direct(u32),
    Root { slot: u8 },
    Table { slot: u8, entry: u32 },
    TableDynamic { slot: u8 },
    Heap { entry: u32 },
    HeapDynamic,
    ImmediateSampler,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum AccessTexel {
    Float,
    Uint,
    Sint,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AccessProvenance {
    pub offset: u32,
    pub kind: DescKind,
    pub role: AccessRole,
    pub arms: Vec<ProvenanceArm>,
    pub bounds_verified: bool,
    pub non_uniform: bool,
    /// `true` when emitted on a storage view (`BIND_STORAGE_IMAGE` / `BIND_STORAGE_TEXEL`).
    pub storage: bool,
    /// Component numeric class for images and typed buffers (`None` for raw buffers, samplers, BVH).
    pub texel: Option<AccessTexel>,
    /// `true` when sampled with depth comparison (`OpTypeImage` `Depth = 1`).
    pub depth: bool,
    /// Nonzero `options.target.view_title_limit` applied by `emit_spirv` to non-sampler title-heap arms.
    pub title_limit: Option<u32>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct LoopCapGuard {
    pub offset: u32,
    pub limit: u32,
    pub has_report: bool,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct VerifiedProvenance {
    /// `true` iff both descriptor-access provenance (`opt::post::seal_mem_meta`) and loop-cap
    /// guard provenance (`opt::post::loop_caps`) have been produced and verified.
    pub compiler_verified: bool,
    /// `Some(...)` once `opt::post::seal_mem_meta` seals verified access provenance; `None`
    /// when access provenance has not been produced (distinguishing missing evidence from a
    /// verified absence of accesses).
    pub accesses: Option<Vec<AccessProvenance>>,
    /// Emitted loop caps reported by the backend.
    pub loop_caps: Vec<LoopCap>,
    /// `Some(...)` once `opt::post::loop_caps` lowers and records verified loop-cap guards;
    /// `None` when guard provenance has not been produced.
    pub loop_cap_guards: Option<Vec<LoopCapGuard>>,
    pub has_loop_back_edges: bool,
    pub has_loop_report: bool,
}
