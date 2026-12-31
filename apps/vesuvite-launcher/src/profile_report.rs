//! Parts of `vesuvite prof --json` beside those in `model`: one struct for each in `vesuvite-perf`, with the same fields
//! (`veprof::parity_tests`). A vesuvite older than a field leaves it at its default.

use serde::{Deserialize, Serialize};

use crate::model::nullable_f64;

/// The card's time in one kind of work.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct KindEntry {
    pub kind: String,
    #[serde(deserialize_with = "nullable_f64")]
    pub gpu_ms_total: f64,
    #[serde(deserialize_with = "nullable_f64")]
    pub ms_per_3d_frame: f64,
    #[serde(deserialize_with = "nullable_f64")]
    pub invocations_per_frame: f64,
}

/// The card's time by kind of work.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct KindReport {
    pub entries: Vec<KindEntry>,
    /// Barriers, clears and copies have rows of their own; false in captures from before they had.
    pub split: bool,
    #[serde(deserialize_with = "nullable_f64")]
    pub barriers_per_frame: f64,
    #[serde(deserialize_with = "nullable_f64")]
    pub barriers_all_commands_per_frame: f64,
    #[serde(deserialize_with = "nullable_f64")]
    pub barriers_layout_per_frame: f64,
    #[serde(deserialize_with = "nullable_f64")]
    pub overlapped_per_frame: f64,
    #[serde(deserialize_with = "nullable_f64")]
    pub shader_stretches_per_frame: f64,
}

/// Whether other programs took the CPU while the recording ran.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct CpuCrowding {
    /// Milliseconds a frame, all recording threads together.
    #[serde(deserialize_with = "nullable_f64")]
    pub queued_ms_per_frame: f64,
    /// Of the time they ran or wanted to.
    #[serde(deserialize_with = "nullable_f64")]
    pub queued_pct: f64,
    pub crowded: bool,
}

/// The card while it was recorded; a part is null where the driver did not tell.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct CardState {
    pub clock_mhz: Option<Span>,
    pub memory_clock_mhz: Option<Span>,
    pub temperature_c: Option<Span>,
    pub power_w: Option<Span>,
    /// Of all other programs together.
    pub others_memory_mb: Option<Span>,
}

#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct Span {
    pub min: u64,
    pub median: u64,
    pub max: u64,
}

/// What the capture recorded for replay and what it left out.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct InputSummary {
    pub samples: u64,
    #[serde(deserialize_with = "nullable_f64")]
    pub blob_mb: f64,
    /// Drops by cause, zero ones left out.
    pub dropped: Vec<(String, u64)>,
    /// Draws and dispatches whose shaders read records in the title's own tables.
    pub records: Option<RecordsCaptureReport>,
    pub pairs: Option<PairSummary>,
}

/// What became of the draws on records that were asked for, and the programs none of whose could be kept.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct RecordsCaptureReport {
    pub asked: u64,
    pub whole: u64,
    pub incomplete: u64,
    pub refused: u64,
    pub modules_refused: u64,
    pub probes_failed: u64,
    pub code_missing: u64,
}

#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct PairSummary {
    pub report: Option<PairCaptureReport>,
    pub judged: Vec<JudgedPair>,
    pub usable: usize,
    pub usable_geometry_only: usize,
    pub usable_meshes: usize,
}

#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct PairCaptureReport {
    pub selection: String,
    pub prepass_draws: u64,
    pub gbuffer_draws: u64,
    pub recorded_draws: u64,
    pub not_recorded: Vec<PairReasonCount>,
    pub pairs: u64,
    pub geometry_only_pairs: u64,
    pub meshes: u64,
    pub wanted_meshes: u64,
    pub listed: Vec<ListedDraw>,
}

#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct PairReasonCount {
    pub reason: String,
    pub draws: u64,
}

#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct ListedDraw {
    pub pipeline: String,
    pub draws: u64,
    pub kept: bool,
    pub reason: String,
    pub work: u64,
}

#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct JudgedPair {
    pub pair_id: u64,
    pub mesh_gpu_va: u64,
    pub prepass: Option<usize>,
    pub gbuffer: Option<usize>,
    /// Empty for a pair both draws of which can be replayed and compared.
    pub problems: Vec<String>,
    pub geometry_only: bool,
    pub changed_buffers: usize,
    pub other_meshlets: bool,
}
