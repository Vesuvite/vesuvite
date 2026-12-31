use core::fmt;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::barrier::{BufferBarrier, GlobalBarrier, LegacyBarrier, SparseBindOp, TextureBarrier};
use crate::desc::{
    Box3d, ClearValue, DescHeapInfo, DescHeapKind, DeviceCapabilities, IndexBufferView, MemoryKind,
    MemoryPool, PlacedSubresourceFootprint, QueryKind, QueueKind, Rect, ResourceDesc,
    StreamedAllocInfo, StreamedStats, TextureCopyLocation, VertexBufferView, VideoMemoryInfo,
    Viewport,
};
use crate::format::DxgiFormat;
use crate::handles::{
    AccelStructHandle, BufferId, CmdListHandle, CmdSigHandle, DescHeapHandle, FenceHandle,
    FrameGenHandle, HeapId, ImageId, PipelineId, QueryPoolHandle, SwapchainHandle, UpscalerHandle,
};
use crate::pipeline::{
    CardComparePassDesc, CardFetchPassDesc, ComputePipelineDesc, GraphicsPipelineDesc,
    GraphicsPrecompileStage, ImportedRange, IndirectClampParams, IndirectKind, PipelineBinaryKind,
    PrecompileOutcome, PrecompileResult, RetilePassDesc,
};
use crate::push_plan::PUSH_WORDS;
use crate::record::{DrawCall, DrawRecord};
use crate::rt::{
    AccelStructCopyMode, AccelStructInputs, AccelStructLevel, AccelStructPrebuildInfo,
    RtInstancesPassDesc, RtPostbuildInfoKind, RtTrianglesPassDesc,
};
use crate::submit_reservation::SubmitReservation;
use crate::view::{
    BufferSrvDesc, BufferUavDesc, CbvDesc, DsvDesc, FinalImage, ImageSrvDesc, ImageUavDesc, RtvDesc,
    SamplerDesc,
};

/// The block of card memory that streamed textures are placed in: what the card's memory grows by when one finds no room.
pub const STREAMED_BLOCK: u64 = 64 << 20;

#[derive(Clone, PartialEq, Eq, Debug)]
pub enum BackendError {
    OutOfMemory(String),
    DeviceLost(String),
    InvalidHandle(&'static str),
    InvalidArgument(String),
    /// A bind names no pipeline, and the command list has none at that bind point: a pass of the backend's own dropped it, or there was none. Made again with its pipeline it is good.
    NoPipeline,
    Unsupported(String),
    /// The driver does not give memory the card address asked for, and nothing was made; at another address the same may work.
    AddressRefused(String),
    Driver { code: i64, message: String },
    Other(String),
}

impl fmt::Display for BackendError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::OutOfMemory(msg) => write!(f, "out of memory: {msg}"),
            Self::DeviceLost(msg) => write!(f, "device lost: {msg}"),
            Self::InvalidHandle(kind) => write!(f, "invalid handle: {kind}"),
            Self::InvalidArgument(msg) => write!(f, "invalid argument: {msg}"),
            Self::NoPipeline => write!(f, "no pipeline for this bind point"),
            Self::Unsupported(msg) => write!(f, "unsupported: {msg}"),
            Self::AddressRefused(msg) => write!(f, "card address refused: {msg}"),
            Self::Driver { code, message } => write!(f, "driver error ({code}): {message}"),
            Self::Other(msg) => write!(f, "{msg}"),
        }
    }
}

impl std::error::Error for BackendError {}

pub const PIPELINE_COMPILE_REQUIRED_CODE: i64 = 1_000_297_000;

/// Vulkan's numbers of the two, which the code of [`BackendError::Driver`] carries.
const OUT_OF_DATE_CODE: i64 = -1_000_001_004;
const SURFACE_LOST_CODE: i64 = -1_000_000_000;

impl BackendError {
    /// The swapchain must be rebuilt first.
    pub fn is_out_of_date(&self) -> bool {
        matches!(self, Self::Driver { code: OUT_OF_DATE_CODE, .. })
    }
    /// Nothing asked again will be better: the window's surface or the device is gone.
    pub fn is_for_good(&self) -> bool {
        matches!(self, Self::DeviceLost(_) | Self::Driver { code: SURFACE_LOST_CODE, .. })
    }
    pub fn is_compile_required(&self) -> bool {
        matches!(self, Self::Driver { code: PIPELINE_COMPILE_REQUIRED_CODE, .. })
    }
}

pub type BackendResult<T> = Result<T, BackendError>;

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum PresentStatus {
    Ok,
    Suboptimal,
    OutOfDate,
    Occluded,
}

/// What a present shows, where the driver's answers are counted by it.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub enum Shows {
    #[default]
    Uncounted,
    /// A frame of the title.
    Real,
    /// A picture between two of them.
    Generated,
}

/// The driver's own answers to presents that said what they show, since the start.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct PresentAnswers {
    pub real: u64,
    pub generated: u64,
    pub real_refused: u64,
    pub generated_refused: u64,
}

/// Why a picture of the title was handed over behind its generated one without a distance.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Unpaced {
    /// Too few frames were seen since the start or the last pause.
    NoInterval,
    /// The title is slower than ten frames a second.
    TooLong,
    /// The generated picture was not taken by the driver.
    GeneratedRefused,
    /// The card did not say in time, or cannot say, when it was through with the pair.
    CardSilent,
    /// An acquire found no other picture at once, or the swapchain had to be made anew.
    Acquire,
    /// Two whole frames stood behind it.
    Backlog,
    /// A resize, the switch-off or the end.
    Ended,
}

impl Unpaced {
    pub const ALL: [(Self, &'static str); 7] = [
        (Self::NoInterval, "no interval yet"),
        (Self::TooLong, "title too slow"),
        (Self::GeneratedRefused, "generated one refused"),
        (Self::CardSilent, "card silent"),
        (Self::Acquire, "an acquire needed it"),
        (Self::Backlog, "backlog"),
        (Self::Ended, "resize or end"),
    ];
}

/// Distances in time, gathered since they were asked for last.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct Gaps {
    pub count: u64,
    pub sum_us: u64,
    pub squares_us: u64,
    pub longest_us: u64,
}

impl Gaps {
    pub fn note(&mut self, gap: std::time::Duration) {
        let us = gap.as_micros() as u64;
        self.count += 1;
        self.sum_us += us;
        self.squares_us += us * us;
        self.longest_us = self.longest_us.max(us);
    }

    /// Mean, standard deviation and the longest in ms; `None` without any.
    pub fn told_ms(&self) -> Option<[f64; 3]> {
        if self.count == 0 {
            return None;
        }
        let (n, sum) = (self.count as f64, self.sum_us as f64);
        let mean = sum / n;
        let deviation = (self.squares_us as f64 / n - mean * mean).max(0.0).sqrt();
        Some([mean / 1e3, deviation / 1e3, self.longest_us as f64 / 1e3])
    }
}

/// Generated to real, real to generated, real to real. One of a second or more is a pause and is left out.
pub type PictureGaps = [Gaps; 3];

/// Why the driver confirms the title's own pictures later than planned behind the generated ones: sums in microseconds over the pictures that were held for their whole time. `woke_us + handed_us + card_us + after_us` is the whole lateness.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct Lateness {
    pub measured: u64,
    /// Held as well, but not all of its way is known.
    pub missed: u64,
    /// Our thread that waits for the card woke this much behind the card.
    pub woke_us: i64,
    /// Our present thread called the driver this much behind the planned time.
    pub handed_us: i64,
    /// The card was through with the picture's own batch only this much behind that call, and for how many that was so.
    pub card_us: i64,
    pub card_times: u64,
    /// The driver confirmed it this much slower from there than the generated picture.
    pub after_us: i64,
    pub after_squares_us: u64,
    /// The call into the driver took this long; it lies within what comes after.
    pub call_us: i64,
    /// Why nothing can be measured.
    pub unknown: Option<&'static str>,
}

/// How the title's own pictures were spaced behind the generated ones, since the start where nothing else is said.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct PresentPacing {
    /// From one of the title's pictures to the next, now; `None` while it is not known.
    pub interval: Option<std::time::Duration>,
    /// Held for the whole of its part of the interval.
    pub on_time: u64,
    /// Those of `on_time` whose part of the interval was longer than a picture is ever held.
    pub cut: u64,
    /// Handed over sooner, because the card was through with the next pair.
    pub early: u64,
    /// The sum over both, each from when the card was through with the pair.
    pub held: std::time::Duration,
    /// The longest of them since this was asked last.
    pub longest: std::time::Duration,
    /// By [`Unpaced`].
    pub unpaced: [u64; Unpaced::ALL.len()],
    /// Between the hand-overs to the driver, since this was asked last. A generated picture is handed over before the card is through with it.
    pub sent: PictureGaps,
    /// Between the moments the pictures could be seen first, handed over and the card through with them; pairs that were spaced alone. Since this was asked last.
    pub ready: PictureGaps,
    /// Between the driver's words that a picture is shown or was overtaken, since this was asked last; without any where it has no such word.
    pub confirmed: PictureGaps,
    /// Pictures of which one was through already as the one before was told: no distance is known around them. Since this was asked last.
    pub confirmed_together: u64,
    /// Pictures nobody asked about to the end, as too many waited or their swapchain went; no distance is built across them. Since this was asked last.
    pub unconfirmed: u64,
    /// Since this was asked last.
    pub lateness: Lateness,
}

/// What the driver confirmed, picture by picture: taken in one step with the sums beside it in [`PresentPacing`], and all of one screen.
#[derive(Clone, PartialEq, Eq, Debug, Default)]
pub struct ConfirmedSteps {
    /// Real and generated pictures of swapchains made for a wish that are shown or were overtaken by one that is, since the start; `None` where the driver does not say.
    pub through: Option<[u64; 2]>,
    /// The screen it was on: from one picture to the next, and its name. `None` while it is not known.
    pub screen: Option<(std::time::Duration, String)>,
    /// Every distance since this was asked last, and 0 for each picture told together with the one before.
    pub steps: Vec<std::time::Duration>,
    /// Further ones, for which there was no room.
    pub left_out: u64,
    /// Those of before the screen changed.
    pub dropped: u64,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub enum UpscalerKind {
    #[default]
    Dlss,
    Fsr,
}

#[derive(Clone, PartialEq, Eq, Debug, Default)]
pub struct UpscalerCaps {
    pub dlss: bool,
    pub fsr: bool,
    /// Why there is no DLSS.
    pub reason: Option<String>,
    pub fsr_version: Option<String>,
    /// Why there is no FSR.
    pub fsr_reason: Option<String>,
    /// NGX runs but gave no DLSS, for no reason of the driver's or the card's: its file may be missing.
    pub dlss_file_unfound: bool,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub struct UpscalerCreateDesc {
    pub kind: UpscalerKind,
    pub render_width: u32,
    pub render_height: u32,
    pub output_width: u32,
    pub output_height: u32,
    pub hdr: bool,
    pub depth_inverted: bool,
    pub auto_exposure: bool,
    pub mv_jittered: bool,
    /// The far plane is infinitely far; DLSS has no input for it.
    pub depth_infinite: bool,
    /// The motion vectors have the output's size; DLSS is not told.
    pub mv_at_output: bool,
    pub preset: u32,
}

/// The title's camera as its dispatch gives it, unchecked.
#[derive(Clone, Copy, PartialEq, Debug, Default)]
pub struct UpscalerCamera {
    pub near: f32,
    pub far: f32,
    /// Vertical, in radians.
    pub fov: f32,
    /// From the view space's unit to metres.
    pub metres: f32,
}

/// DLSS reads neither the masks nor `frame_ms` nor `camera`.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct UpscalerEvalDesc {
    pub color: ImageId,
    pub depth: ImageId,
    pub motion_vectors: ImageId,
    pub output: ImageId,
    pub exposure: Option<ImageId>,
    pub render_size: [u32; 2],
    pub jitter: [f32; 2],
    pub mv_scale: [f32; 2],
    pub reset: bool,
    pub sharpness: f32,
    pub pre_exposure: f32,
    pub reactive: Option<ImageId>,
    /// Transparency and composition.
    pub transparency: Option<ImageId>,
    /// The time since the frame before, in milliseconds.
    pub frame_ms: f32,
    pub camera: UpscalerCamera,
}

#[derive(Clone, PartialEq, Eq, Debug, Default)]
pub struct FrameGenCaps {
    pub dlss_max_generated: u32,
    pub fsr_supported: bool,
    /// NGX has none and gave no reason of the driver's or the card's: its file may be missing.
    pub dlss_file_unfound: bool,
    pub reason: Option<String>,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub struct FrameGenCreateDesc {
    /// The shown picture, and every generated one.
    pub width: u32,
    pub height: u32,
    /// The most the title renders before its upscaler.
    pub render_width: u32,
    pub render_height: u32,
    pub color_format: DxgiFormat,
    pub depth_format: DxgiFormat,
    pub mv_format: DxgiFormat,
    /// The picture is HDR10 (PQ), ready for an HDR display.
    pub hdr: bool,
    pub depth_inverted: bool,
    pub max_generated: u32,
}

/// Row-major, for vectors as rows on the left (`v * M`), all without the frame's jitter.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct FrameGenMatrices {
    pub view_to_clip: [[f32; 4]; 4],
    pub clip_to_view: [[f32; 4]; 4],
    /// The identity where no lens distorts the picture.
    pub clip_to_lens_clip: [[f32; 4]; 4],
    pub clip_to_prev_clip: [[f32; 4]; 4],
    pub prev_clip_to_clip: [[f32; 4]; 4],
}

#[derive(Clone, Copy, PartialEq, Debug)]
pub struct FrameGenEvalDesc {
    pub backbuffer: ImageId,
    /// The backbuffer without the interface; `None` when nobody has it.
    pub hudless: Option<ImageId>,
    pub depth: ImageId,
    pub motion_vectors: ImageId,
    pub output: ImageId,
    pub width: u32,
    pub height: u32,
    /// What this frame was rendered at; the unit of `jitter`.
    pub render_size: [u32; 2],
    /// The part of the depth picture this frame filled, from its corner.
    pub depth_size: [u32; 2],
    /// The part of the motion picture this frame filled, from its corner.
    pub mv_size: [u32; 2],
    /// Render pixels, y down, as the title gives its upscaler; the backend converts it.
    pub jitter: [f32; 2],
    /// Makes a stored vector the way to the previous frame in pixels of `mv_size`, y down.
    pub mv_scale: [f32; 2],
    /// Whether the vectors have the jitter in them.
    pub mv_jittered: bool,
    pub camera_pos: [f32; 3],
    pub camera_up: [f32; 3],
    pub camera_right: [f32; 3],
    pub camera_fwd: [f32; 3],
    pub camera_near: f32,
    pub camera_far: f32,
    /// Radians, from the bottom of the picture to its top.
    pub camera_fov: f32,
    /// Width over height, the one in `matrices`.
    pub camera_aspect: f32,
    pub matrices: FrameGenMatrices,
    /// Which of the `generated_count` pictures between the last frame and this one, from 1.
    pub generated_index: u32,
    pub generated_count: u32,
    pub reset: bool,
    pub frame_index: u64,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
#[repr(u32)]
pub enum LatencyMarkerKind {
    SimulationStart = 0,
    SimulationEnd = 1,
    SubmitStart = 2,
    SubmitEnd = 3,
    PresentStart = 4,
    PresentEnd = 5,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProbePipeline {
    pub id: PipelineId,
    pub static_slots: Vec<u32>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PipelineCacheFlush {
    Complete,
    Partial { flushed_before_epoch: u64 },
    Skipped,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub struct CopyBufferRegion {
    pub dst_offset: u64,
    pub src_offset: u64,
    pub size: u64,
}

/// Query work the backend refused since the start: writes that needed a reset no command could record there, and resolves on a transfer-only queue left unread.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct QueryRefusals {
    pub writes: u64,
    pub host_reads: u64,
}

/// `words` u64 counts at `offset` in `src`, summed by [`HostBackend::cmd_sum_counts`].
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct CountPiece {
    pub src: BufferId,
    pub offset: u64,
    pub words: u32,
}

/// The u64 at `dst_offset` becomes `base` (the word already there when `None`) plus every count of `pieces` (indices into the call's pieces).
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub struct CountSum {
    pub dst_offset: u64,
    pub base: Option<u64>,
    pub pieces: std::ops::Range<u32>,
}

/// Per-list indirect work budget (vertex instances or threads) that every clamp of a list charges; matches the clamp shaders' `BUDGET`.
pub const INDIRECT_BUDGET: u32 = 1 << 27;
/// Words of a list's budget buffer the clamp writes: 0 spent, 1..2 mesh asks, 5..6 records changed / all, 7..9 the exempt-record check.
pub const INDIRECT_BUDGET_WORDS: usize = 10;

/// Indirect-execution tripwires since the last take: what the backend recorded and what lists' budget words said at retire.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct IndirectTripwires {
    pub counted: u64,
    pub max_gt1: u64,
    pub max_peak: u64,
    pub dropped_counted_dispatch: u64,
    pub dropped_count_missing: u64,
    pub budget_lists: u64,
    pub budget_peak: u64,
    pub budget_exhausted: u64,
    pub records_changed: u64,
    pub records: u64,
    pub exempt_over: u64,
    pub exempt_largest_x: u64,
    pub exempt_tag: u64,
}

impl IndirectTripwires {
    pub const ZERO: Self = Self {
        counted: 0,
        max_gt1: 0,
        max_peak: 0,
        dropped_counted_dispatch: 0,
        dropped_count_missing: 0,
        budget_lists: 0,
        budget_peak: 0,
        budget_exhausted: 0,
        records_changed: 0,
        records: 0,
        exempt_over: 0,
        exempt_largest_x: 0,
        exempt_tag: 0,
    };

    pub fn note_budget_words(&mut self, words: &[u32; INDIRECT_BUDGET_WORDS]) {
        let spent = u64::from(words[0]);
        self.budget_lists += 1;
        self.budget_peak = self.budget_peak.max(spent);
        self.budget_exhausted += u64::from(spent >= u64::from(INDIRECT_BUDGET));
        self.records_changed += u64::from(words[5]);
        self.records += u64::from(words[6]);
        self.exempt_over += u64::from(words[7]);
        self.exempt_largest_x = self.exempt_largest_x.max(u64::from(words[8]));
        if words[7] != 0 {
            self.exempt_tag = self.exempt_tag.max(u64::from(words[9]));
        }
    }

    pub fn tripped(&self) -> bool {
        self.counted
            | self.max_gt1
            | self.dropped_counted_dispatch
            | self.dropped_count_missing
            | self.budget_exhausted
            | self.exempt_over
            != 0
    }
}

// One element of a batched acceleration-structure build; caller keeps dst/src/scratch disjoint and separates TLAS from referenced BLAS.
#[derive(Clone, Copy, Debug)]
pub struct AccelStructBuild<'a> {
    pub dst: AccelStructHandle,
    pub src: Option<AccelStructHandle>,
    pub inputs: &'a AccelStructInputs,
    pub flags: u32,
    pub scratch_va: u64,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct AccelBuildOutcome {
    pub size: u64,
    pub is_update: bool,
}

/// One block of card memory the CPU maps, taken at start and never given back; all in bytes unless a count.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MappedBlockStats {
    pub name: &'static str,
    /// 0: refused at start, or no block is taken on this device.
    pub taken: u64,
    pub used: u64,
    pub peak: u64,
    /// Requests that went to RAM because the block was full or refused.
    pub moved: u64,
    pub moved_bytes: u64,
}

/// The blocks of card memory the CPU maps.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MappedCardStats {
    pub blocks: [MappedBlockStats; 6],
    /// Blocks the driver refused at start.
    pub refused: u64,
    /// Card memory the backend held when it took them.
    pub held_before: u64,
    /// Requests to the driver for such memory after the blocks were taken.
    pub asked_after_start: u64,
}

/// What the backend has taken of the driver in the PC's memory: whole allocations and imports, by the kind of memory really taken.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RamTaken {
    pub bytes: u64,
    /// Calls to the driver that change it: begun, and over with their bytes counted. While they differ, or change, nobody knows which bytes the driver counts.
    pub begun: u64,
    pub ended: u64,
}

/// What the Vulkan backend holds in device memory, in bytes unless a count: live bytes per [`MemoryPool`] by place, host imports, and the slab pool.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct VkMemoryStats {
    pub pool_pc: [u64; MemoryPool::COUNT],
    pub pool_card: [u64; MemoryPool::COUNT],
    pub imported_count: u64,
    pub imported_bytes: u64,
    pub slab_count: u64,
    pub slab_bytes: u64,
    pub slab_used_bytes: u64,
    pub slab_spare_count: u64,
    pub slab_spare_bytes: u64,
    /// By [`SLAB_GROUPS`]: the slabs' bytes, and those handed out.
    pub slab_groups: [[u64; 2]; SLAB_GROUPS.len()],
    pub mapped: MappedCardStats,
}

/// What the slabs hold: on the card buffers, images, streamed textures in small and large blocks and the mapped blocks; and all in RAM.
pub const SLAB_GROUPS: [&str; 6] = ["buffers", "images", "streamed_small", "streamed_large", "mapped", "ram"];

impl VkMemoryStats {
    /// Every pool, in index order.
    pub const POOLS: [MemoryPool; MemoryPool::COUNT] = [
        MemoryPool::Streamed,
        MemoryPool::Textures,
        MemoryPool::Copies,
        MemoryPool::FedHeap,
        MemoryPool::Geometry,
        MemoryPool::RayTracing,
        MemoryPool::Bind,
        MemoryPool::FrameGen,
        MemoryPool::Sharpen,
        MemoryPool::Upload,
        MemoryPool::ReadBack,
        MemoryPool::Diagnostics,
        MemoryPool::AliasPool,
        MemoryPool::Directory,
        MemoryPool::Set0,
    ];

    pub fn pc_total(&self) -> u64 {
        self.pool_pc.iter().sum()
    }

    pub fn card_total(&self) -> u64 {
        self.pool_card.iter().sum()
    }

    /// Bytes of the card's slabs that are handed out to nobody.
    pub fn card_unused(&self) -> u64 {
        let [on_card @ .., _ram] = &self.slab_groups;
        on_card.iter().map(|[taken, used]| taken.saturating_sub(*used)).sum()
    }
}

/// Parameters for one GPU detiling compute pass from tiled console memory into linear rows.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub struct DetilePassDesc {
    pub src_va: u64,
    pub dst_va: u64,
    pub lut_va: u64,
    pub element_bytes: u32,
    pub width: u32,
    pub height: u32,
    pub depth: u32,
    pub row_pitch: u32,
    pub depth_pitch: u32,
    pub base: u32,
    pub slab_bytes: u32,
    pub pitch_blocks: u32,
    pub align_log2: u32,
    pub block_log2: [u32; 3],
    pub tail: [u32; 3],
    pub thick: u32,
    pub linear: u32,
}

impl From<RetilePassDesc> for DetilePassDesc {
    fn from(d: RetilePassDesc) -> Self {
        Self {
            src_va: d.src_va,
            dst_va: d.dst_va,
            lut_va: d.lut_va,
            element_bytes: d.element_bytes,
            width: d.width,
            height: d.height,
            depth: d.depth,
            row_pitch: d.row_pitch,
            depth_pitch: d.depth_pitch,
            base: d.base,
            slab_bytes: d.slab_bytes,
            pitch_blocks: d.pitch_blocks,
            align_log2: d.align_log2,
            block_log2: d.block_log2,
            tail: d.tail,
            thick: d.thick,
            linear: d.linear,
        }
    }
}

static ACCEPTED_OOB: AtomicU64 = AtomicU64::new(0);
static UNCHECKED_VIEW_WRITE_FAILURES: AtomicU64 = AtomicU64::new(0);
static UNCHECKED_ACCEL_BUILD_REJECTIONS: AtomicU64 = AtomicU64::new(0);

pub fn unchecked_view_write_failures() -> u64 {
    UNCHECKED_VIEW_WRITE_FAILURES.load(Ordering::Relaxed)
}

pub fn unchecked_accel_build_rejections() -> u64 {
    UNCHECKED_ACCEL_BUILD_REJECTIONS.load(Ordering::Relaxed)
}

#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Accepted {
    bits: Vec<u64>,
    len: usize,
}

impl Accepted {
    pub fn none(len: usize) -> Self {
        Self {
            bits: vec![0u64; len.div_ceil(64)],
            len,
        }
    }

    pub fn accept(&mut self, i: usize) {
        debug_assert!(i < self.len, "Accepted::accept index {i} out of bounds (len={})", self.len);
        if i < self.len {
            self.bits[i / 64] |= 1u64 << (i % 64);
        } else {
            ACCEPTED_OOB.fetch_add(1, Ordering::Relaxed);
        }
    }

    pub fn from_results<E>(rs: impl ExactSizeIterator<Item = Result<(), E>>) -> Self {
        let mut out = Self::none(rs.len());
        for (i, r) in rs.enumerate() {
            if r.is_ok() {
                out.accept(i);
            }
        }
        out
    }

    pub fn get(&self, i: usize) -> bool {
        i < self.len && (self.bits[i / 64] & (1u64 << (i % 64))) != 0
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn count(&self) -> usize {
        self.bits.iter().map(|w| w.count_ones() as usize).sum()
    }
}

/// Why a `cmd_*` recording call on a command list was refused.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CmdFault {
    NoList,
    MissingBuffer,
    MissingImage,
    MissingColor { slot: u8 },
    MissingDepth,
    ImageDestroyed,
    CopyGeometry,
    QueryRange,
    Present,
}

/// Why a checked descriptor write left its slot without the view asked for.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ViewFault {
    SlotOutOfRange,
    BufferMissing,
    ImageMissing,
    ViewCreateFailed,
    SamplerFailed,
    CbvUnresolved,
    TlasUnresolved,
}

#[must_use]
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub enum ViewWrite {
    Written,
    Null,
    Failed(ViewFault),
    #[default]
    Unchecked,
}

/// Whose descriptors [`HostBackend::send_final_buffers`] sends.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Writers {
    /// The calling thread's.
    Caller,
    All,
}

/// What a draw or dispatch of the records interface needs beside its targets and buffers ([`HostBackend::cmd_bind_records`]).
#[derive(Clone, Debug)]
pub struct RecordsBind<'a> {
    pub compute: bool,
    /// `None` keeps the bound one, which must have this interface.
    pub pipeline: Option<PipelineId>,
    /// All words; the card gets those of `first` and `pixel`.
    pub push: &'a [u32; PUSH_WORDS as usize],
    /// The host's words, the root words and the plan words of the first stage or of compute.
    pub first: core::ops::Range<u8>,
    /// The plan words of the pixel stage; empty without any.
    pub pixel: core::ops::Range<u8>,
}

/// The final set 0 as [`HostBackend::create_final_set`] made it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FinalSetInfo {
    /// Names the set in every checked descriptor write. It is no heap: it is not copied from or to, and lives as long as the backend.
    pub heap: DescHeapHandle,
    pub slots: u32,
    /// Whoever frees a slot of a buffer has it cleared: a null costs little there, and the old descriptor may name memory that is gone.
    pub nulls_freed: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DeviceFate {
    Destroy,
    KeepForProcessExit,
}

pub trait HostBackend: Send + Sync + 'static {
    fn capabilities(&self) -> DeviceCapabilities;
    /// [`DeviceCapabilities::max_compute_work_group_count`] alone: every indirect draw asks.
    fn max_compute_work_group_count(&self) -> [u32; 3] {
        self.capabilities().max_compute_work_group_count
    }
    /// [`DeviceCapabilities::graphics_pipeline_library`] alone: every draw asks.
    fn graphics_pipeline_library(&self) -> bool {
        self.capabilities().graphics_pipeline_library
    }
    fn format_supports_rt_uav(&self, format: DxgiFormat) -> bool;
    fn format_supports_typed_uav_load(&self, format: DxgiFormat) -> bool;
    fn video_memory_info(&self) -> Option<VideoMemoryInfo>;
    fn device_removed_reason(&self) -> Option<String>;
    fn set_buffer_debug_name(&self, buffer: BufferId, name: &str);
    fn set_image_debug_name(&self, image: ImageId, name: &str);
    fn set_pipeline_debug_name(&self, pipeline: PipelineId, name: &str);
    fn flush_debug_messages(&self);
    fn wait_idle(&self);
    fn dump_gpu_hang_diagnostics(&self) {}
    fn dump_gpu_hang_diagnostics_for(&self, reason: crate::HangReason) {
        let _ = reason;
        self.dump_gpu_hang_diagnostics();
    }
    /// How long the card has had work of ours in all, in nanoseconds; reading it disturbs no other reader.
    fn gpu_busy_ns(&self) -> Option<u64> {
        None
    }
    fn gpu_busy_percent_and_reset(&self) -> Option<f32> {
        None
    }

    fn create_heap(
        &self,
        kind: MemoryKind,
        pool: MemoryPool,
        size: u64,
        allow_textures: bool,
    ) -> BackendResult<HeapId>;
    fn destroy_heap(&self, heap: HeapId);
    fn create_buffer(
        &self,
        kind: MemoryKind,
        pool: MemoryPool,
        size: u64,
        uav: bool,
        accel_struct: bool,
    ) -> BackendResult<BufferId>;
    fn create_placed_buffer(
        &self,
        heap: HeapId,
        offset: u64,
        size: u64,
        uav: bool,
    ) -> BackendResult<BufferId>;
    fn create_reserved_buffer(&self, size: u64, initial_state: u32) -> BackendResult<BufferId>;
    fn destroy_buffer(&self, buffer: BufferId);
    fn buffer_gpu_address(&self, buffer: BufferId) -> u64;
    fn buffer_mapped_ptr(&self, buffer: BufferId) -> Option<*mut u8>;
    /// Whether `buffer` lies in the card's memory: a mapped one goes to RAM when its block is full.
    fn buffer_on_card(&self, _buffer: BufferId) -> bool {
        true
    }
    fn buffer_desc(&self, buffer: BufferId) -> ResourceDesc;
    fn import_host_memory(&self, _ptr: *mut u8, _len: u64) -> BackendResult<ImportedRange> {
        Err(BackendError::Unsupported("host memory import".into()))
    }
    fn release_import(&self, _buffer: BufferId) {}
    /// The alignment of the title address and length a placed arena maps at (`VK_EXT_map_memory_placed` over ReBAR memory); `None` when no arena can be made.
    fn placed_arena_alignment(&self) -> Option<u64> {
        None
    }
    /// A card-memory arena for title memory `[at, at + len)`, holding `bytes` from its start and zeros after: its buffer and GPU address. Title memory shows it only after [`Self::place_arena`].
    fn create_placed_arena(&self, _at: *mut u8, _len: u64, _bytes: &[u8]) -> BackendResult<ImportedRange> {
        Err(BackendError::Unsupported("placed arena".into()))
    }
    /// Maps the whole arena of `buffer` over its title memory in place of what was there, with the bytes it holds.
    fn place_arena(&self, _buffer: BufferId) -> BackendResult<()> {
        Err(BackendError::Unsupported("placed arena".into()))
    }
    /// Takes the arena's mapping out of title memory, leaving its range reserved and inaccessible; false if it was not mapped there.
    fn unplace_arena(&self, _buffer: BufferId) -> bool {
        false
    }
    /// Lets the arena of `buffer` go, unplaced first if it still is; only once nothing may read it.
    fn release_placed_arena(&self, _buffer: BufferId) {}
    /// The title's graphics heap, made at start ahead of all other card memory; `None` on a backend that runs no title.
    fn graphics_heap(&self) -> Option<crate::GraphicsHeap> {
        None
    }
    /// Bytes of [`Self::graphics_heap`]'s memory below its buffer: whole 64 KiB lines, [`LEAD`](crate::graphics_heap::LEAD) or more, and more where the view pool lies in the same memory. `None` without a heap.
    fn graphics_heap_lead(&self) -> Option<u64> {
        self.graphics_heap().map(|_| crate::graphics_heap::LEAD)
    }
    /// The driver's name and version, for messages.
    fn driver(&self) -> String {
        "driver unknown".into()
    }
    /// One buffer over memory of its own whose card address is asked to be `at`. `CardMapped` (card memory the CPU writes) and `Shared` (RAM) are mapped for the CPU at `at` too, a range the caller reserved; `Card` has no CPU side, and starts zeroed. The driver may refuse the card address: `gpu_va` is what it gave, and the caller compares.
    fn create_fixed(&self, _at: *mut u8, _len: u64, _kind: MemoryKind) -> BackendResult<ImportedRange> {
        Err(BackendError::Unsupported("memory at a fixed address".into()))
    }
    /// A buffer as [`Self::create_reserved_buffer`]'s, at card address `at`: the buffer, and the address the driver gave it, which may be another. Where no memory is bound reads give 0 and writes go nowhere.
    fn create_reserved_buffer_at(&self, _size: u64, _at: u64) -> BackendResult<(BufferId, u64)> {
        Err(BackendError::Unsupported("a reserved buffer at a fixed address".into()))
    }
    /// Whether the driver holds `count` reserved buffers of `size` bytes at once, over the same memory, whose parts without memory read 0: all it lacks for that, asked before one is made. A backend that does not say lacks nothing it knows of, and making them is what fails.
    fn holds_reserved(&self, _size: u64, _count: u32) -> Result<(), String> {
        Ok(())
    }
    /// Lets the memory of [`Self::create_fixed`] go, its CPU range left reserved; only once nothing may read it.
    fn release_fixed(&self, _buffer: BufferId) {}
    fn queue_bind_sparse(
        &self,
        queue: QueueKind,
        ops: &[SparseBindOp],
        wait_fence: Option<(FenceHandle, u64)>,
        signal_fence: Option<(FenceHandle, u64)>,
    ) -> BackendResult<()>;

    fn create_image(
        &self,
        pool: MemoryPool,
        desc: &ResourceDesc,
        initial_layout: u32,
        castable_formats: &[DxgiFormat],
        clear_value: Option<ClearValue>,
    ) -> BackendResult<ImageId>;
    fn create_placed_image(
        &self,
        heap: HeapId,
        offset: u64,
        desc: &ResourceDesc,
        initial_layout: u32,
        castable_formats: &[DxgiFormat],
        clear_value: Option<ClearValue>,
    ) -> BackendResult<ImageId>;
    fn alloc_streamed_image(
        &self,
        desc: &ResourceDesc,
        initial_state: u32,
        may_grow: bool,
    ) -> BackendResult<(ImageId, StreamedAllocInfo)>;
    fn streamed_allocator_stats(&self) -> Option<StreamedStats>;
    fn memory_stats(&self) -> Option<VkMemoryStats> {
        None
    }
    /// No lock, cheap enough for every frame.
    fn ram_taken(&self) -> Option<RamTaken> {
        None
    }
    /// Live bytes of one pool in the PC's memory and on the card, cheap enough for every submission.
    fn pool_memory(&self, pool: MemoryPool) -> [u64; 2] {
        self.memory_stats().map_or([0; 2], |m| [m.pool_pc[pool as usize], m.pool_card[pool as usize]])
    }
    fn destroy_image(&self, image: ImageId);
    fn image_desc(&self, image: ImageId) -> ResourceDesc;
    fn resource_allocation_info(&self, desc: &ResourceDesc) -> (u64, u64);
    /// `(size, alignment, memory_type_bits)` of `desc` placed in a heap, as `create_placed_buffer` / `create_placed_image` make it; None if it cannot be made.
    fn alias_requirements(
        &self,
        desc: &ResourceDesc,
        castable_formats: &[DxgiFormat],
    ) -> Option<(u64, u64, u32)>;
    fn copyable_footprints(
        &self,
        desc: &ResourceDesc,
        first_sub: u32,
        num_subs: u32,
        base_offset: u64,
        out: &mut [PlacedSubresourceFootprint],
    ) -> u64;

    fn create_descriptor_heap(
        &self,
        kind: DescHeapKind,
        count: u32,
    ) -> BackendResult<(DescHeapHandle, DescHeapInfo)>;
    fn destroy_descriptor_heap(&self, heap: DescHeapHandle);
    /// Makes the final set 0, once a run: `slots` views, null in every array, on the card and each written in place while no open list can reach it. Every checked write takes its heap handle; a write leaves the slot null in the arrays it does not name. An error, said in the log, where the device offers too little or only RAM has room: the card would read every view over the bus.
    fn create_final_set(&self, _slots: u32) -> BackendResult<FinalSetInfo> {
        Err(BackendError::Unsupported("this backend has no final set 0".into()))
    }
    /// Shows `len` bytes at card address `at` as the storage buffer of final `slot`, from the [`view_record::DESCRIPTOR_ALIGN`](crate::view_record::DESCRIPTOR_ALIGN) grid on. The card sees it once this returns.
    fn write_final_buffer(&self, _slot: u32, _at: u64, _len: u64) -> ViewWrite {
        ViewWrite::Unchecked
    }
    /// [`Self::write_final_buffer`], but the card sees it only once [`Self::send_final_buffers`] ran for the calling thread behind it. Until then nothing else may write the slot, and no list that names it may be sent.
    fn write_final_buffer_later(&self, slot: u32, at: u64, len: u64) -> ViewWrite {
        self.write_final_buffer(slot, at, len)
    }
    /// Has the card see every [`Self::write_final_buffer_later`] that `of` made before this call; how many of them were written by it.
    fn send_final_buffers(&self, _of: Writers) -> u32 {
        0
    }
    /// Whether final `slot` shows `len` bytes at card address `at` as [`Self::write_final_buffer`] writes them, and nothing else, in a buffer that still lives. `None`: nobody can tell, as there is no final set, or the slot is being written or was while this looked. Never count that as right. For a check: a set in a descriptor buffer is read back, which is slow. What waits for [`Self::send_final_buffers`] is not in the set yet: ask behind it.
    fn final_buffer_is(&self, _slot: u32, _at: u64, _len: u64) -> Option<bool> {
        None
    }
    /// Whether final `slot` shows the typed buffer view of `len` bytes at card address `at` in `format`, for shaders that write it too if `written`, as [`Self::write_srv_buffer_checked`] and [`Self::write_uav_buffer_checked`] write it, and nothing else but the same bytes as a storage buffer; in a buffer that still lives. `None` as for [`Self::final_buffer_is`], and where the set is a descriptor buffer. The 16-bit twin of a view is a slot and a question of its own: `slot + 1`, in the unsigned format. That the storage buffer beside it is there is looked at, its bytes are not.
    fn final_typed_is(&self, _slot: u32, _at: u64, _len: u64, _format: DxgiFormat, _written: bool) -> Option<bool> {
        None
    }
    /// Whether final `slot` shows `image` as `view` says and nothing else, and the image still lives: format, aspect, kind, levels, layers, slices of a volume and order of channels, of the view shaders read and of the one they write each by itself. `None` as for [`Self::final_buffer_is`], where the set is a descriptor buffer, and where the slot's writer did not say which image its view is of. The lowest level of detail is not looked at.
    fn final_image_is(&self, _slot: u32, _image: ImageId, _view: FinalImage<'_>) -> Option<bool> {
        None
    }
    /// Makes the final `slots` null in every array. The card sees it once this returns.
    fn clear_final_slots(&self, slots: &[u32]);
    /// The final `slots`, which showed buffers alone, are free: no record names them, and what is shown there next writes over them. Those whose buffer can end become null, as by [`Self::clear_final_slots`]; one that shows a buffer the backend made for the whole run may go on showing it.
    fn let_final_buffers_go(&self, slots: &[u32]) {
        self.clear_final_slots(slots);
    }
    /// Whether this backend only makes pipelines, for a game on another one: it has none of the title's memory and no sets.
    fn makes_only_pipelines(&self) -> bool {
        false
    }
    /// Whether pipelines of the records interface with `k_high` ([`crate::interface::ShaderInterface::Records`]) can run here over a final set of `slots`, the engine's number; asked once at the start, after [`Self::create_final_set`]. Where [`Self::makes_only_pipelines`], whether they can in a game on this device. The error names what is missing ([`crate::records_limits::set_refusal`]) and is counted; the lists then stay the only interface.
    fn check_records(&self, _k_high: u32, _slots: u32) -> BackendResult<()> {
        Err(BackendError::Unsupported("this backend has no records interface".into()))
    }
    /// Whether modules find an image's size beside its descriptor (`vesuvite_gpu`'s `shader_cache::host_spirv_options`): part of what a module is kept under.
    fn keeps_heap_tables(&self) -> bool {
        false
    }
    fn write_cbv(&self, heap: DescHeapHandle, slot: u32, desc: &CbvDesc);
    fn write_srv_buffer(
        &self,
        heap: DescHeapHandle,
        slot: u32,
        buffer: BufferId,
        desc: &BufferSrvDesc,
    ) {
        if !matches!(self.write_srv_buffer_checked(heap, slot, buffer, desc), ViewWrite::Written | ViewWrite::Null) {
            UNCHECKED_VIEW_WRITE_FAILURES.fetch_add(1, Ordering::Relaxed);
        }
    }
    fn write_srv_image(&self, heap: DescHeapHandle, slot: u32, image: ImageId, desc: &ImageSrvDesc) {
        if !matches!(self.write_srv_image_checked(heap, slot, image, desc), ViewWrite::Written | ViewWrite::Null) {
            UNCHECKED_VIEW_WRITE_FAILURES.fetch_add(1, Ordering::Relaxed);
        }
    }
    /// True only when the slot now holds a live acceleration structure, false when a typed null took its place.
    fn write_srv_accel_struct(&self, heap: DescHeapHandle, slot: u32, tlas_gpu_va: u64) -> bool;
    fn write_uav_buffer(
        &self,
        heap: DescHeapHandle,
        slot: u32,
        buffer: BufferId,
        desc: &BufferUavDesc,
    ) {
        if !matches!(self.write_uav_buffer_checked(heap, slot, buffer, desc), ViewWrite::Written | ViewWrite::Null) {
            UNCHECKED_VIEW_WRITE_FAILURES.fetch_add(1, Ordering::Relaxed);
        }
    }
    fn write_uav_image(&self, heap: DescHeapHandle, slot: u32, image: ImageId, desc: &ImageUavDesc) {
        if !matches!(self.write_uav_image_checked(heap, slot, image, desc), ViewWrite::Written | ViewWrite::Null) {
            UNCHECKED_VIEW_WRITE_FAILURES.fetch_add(1, Ordering::Relaxed);
        }
    }
    fn write_srv_buffer_checked(
        &self,
        _heap: DescHeapHandle,
        _slot: u32,
        _buffer: BufferId,
        _desc: &BufferSrvDesc,
    ) -> ViewWrite {
        ViewWrite::Unchecked
    }
    fn write_srv_image_checked(
        &self,
        _heap: DescHeapHandle,
        _slot: u32,
        _image: ImageId,
        _desc: &ImageSrvDesc,
    ) -> ViewWrite {
        ViewWrite::Unchecked
    }
    fn write_uav_buffer_checked(
        &self,
        _heap: DescHeapHandle,
        _slot: u32,
        _buffer: BufferId,
        _desc: &BufferUavDesc,
    ) -> ViewWrite {
        ViewWrite::Unchecked
    }
    fn write_uav_image_checked(
        &self,
        _heap: DescHeapHandle,
        _slot: u32,
        _image: ImageId,
        _desc: &ImageUavDesc,
    ) -> ViewWrite {
        ViewWrite::Unchecked
    }
    fn write_srv_image_with_meta(
        &self,
        heap: DescHeapHandle,
        slot: u32,
        image: ImageId,
        desc: &ImageSrvDesc,
        _meta: [u32; 2],
    ) -> ViewWrite {
        self.write_srv_image_checked(heap, slot, image, desc)
    }
    fn write_uav_image_with_meta(
        &self,
        heap: DescHeapHandle,
        slot: u32,
        image: ImageId,
        desc: &ImageUavDesc,
        _meta: [u32; 2],
    ) -> ViewWrite {
        self.write_uav_image_checked(heap, slot, image, desc)
    }
    fn write_srv_buffer_with_meta(
        &self,
        heap: DescHeapHandle,
        slot: u32,
        buffer: BufferId,
        desc: &BufferSrvDesc,
        _meta: [u32; 2],
    ) -> ViewWrite {
        self.write_srv_buffer_checked(heap, slot, buffer, desc)
    }
    fn write_uav_buffer_with_meta(
        &self,
        heap: DescHeapHandle,
        slot: u32,
        buffer: BufferId,
        desc: &BufferUavDesc,
        _meta: [u32; 2],
    ) -> ViewWrite {
        self.write_uav_buffer_checked(heap, slot, buffer, desc)
    }
    fn write_srv_accel_struct_with_meta(
        &self,
        heap: DescHeapHandle,
        slot: u32,
        tlas_gpu_va: u64,
        _meta: [u32; 2],
    ) -> bool {
        self.write_srv_accel_struct(heap, slot, tlas_gpu_va)
    }
    fn write_null_srv(&self, heap: DescHeapHandle, slot: u32, dimension: u32, format: DxgiFormat);
    fn write_null_uav(&self, heap: DescHeapHandle, slot: u32, dimension: u32, format: DxgiFormat);
    fn write_sampler(&self, heap: DescHeapHandle, slot: u32, desc: &SamplerDesc);
    fn write_cbv_checked(&self, heap: DescHeapHandle, slot: u32, desc: &CbvDesc) -> ViewWrite {
        self.write_cbv(heap, slot, desc);
        ViewWrite::Unchecked
    }
    fn write_null_srv_checked(
        &self,
        heap: DescHeapHandle,
        slot: u32,
        dimension: u32,
        format: DxgiFormat,
    ) -> ViewWrite {
        self.write_null_srv(heap, slot, dimension, format);
        ViewWrite::Unchecked
    }
    fn write_null_uav_checked(
        &self,
        heap: DescHeapHandle,
        slot: u32,
        dimension: u32,
        format: DxgiFormat,
    ) -> ViewWrite {
        self.write_null_uav(heap, slot, dimension, format);
        ViewWrite::Unchecked
    }
    fn write_sampler_checked(&self, heap: DescHeapHandle, slot: u32, desc: &SamplerDesc) -> ViewWrite {
        self.write_sampler(heap, slot, desc);
        ViewWrite::Unchecked
    }
    fn advance_descriptor_frame(&self) {}
    fn descriptor_frame_count(&self) -> u32 {
        1
    }
    fn descriptor_frame_stats(&self) -> (u64, u64, u64, u64) {
        (0, 0, 0, 0)
    }
    fn submit_counts(&self) -> crate::SubmitCounts {
        crate::SubmitCounts::default()
    }
    /// The parts of the longest submit call since the last take, in nanoseconds ([`crate::SUBMIT_PARTS`]).
    fn take_longest_submit(&self) -> [u64; crate::SUBMIT_PARTS.len()] {
        Default::default()
    }
    /// When this thread last called the driver to submit, and how long that took.
    fn last_driver_call(&self) -> Option<(std::time::Instant, std::time::Duration)> {
        None
    }

    fn create_graphics_pipeline(&self, desc: &GraphicsPipelineDesc) -> BackendResult<PipelineId>;
    fn warm_graphics_pipeline(&self, desc: &GraphicsPipelineDesc) -> BackendResult<()> {
        let id = self.create_graphics_pipeline(desc)?;
        self.destroy_pipeline(id);
        Ok(())
    }
    fn warm_graphics_pipeline_pinned(
        &self,
        desc: &GraphicsPipelineDesc,
        _pin: bool,
    ) -> BackendResult<()> {
        self.warm_graphics_pipeline(desc)
    }
    fn precompile_graphics_stage(
        &self,
        desc: &GraphicsPipelineDesc,
        _stage: GraphicsPrecompileStage,
        _aliases: &[(&[u8; 32], &[u8])],
    ) -> BackendResult<PrecompileResult> {
        self.warm_graphics_pipeline(desc)?;
        Ok(PrecompileResult {
            outcome: PrecompileOutcome::Compiled,
            binary_key: None,
            alias_bound: false,
        })
    }
    fn trim_pipeline_libraries(&self) -> (usize, usize) {
        (0, 0)
    }
    fn create_compute_pipeline(&self, desc: &ComputePipelineDesc) -> BackendResult<PipelineId>;
    fn precompile_compute_pipeline(
        &self,
        desc: &ComputePipelineDesc,
        _aliases: &[(&[u8; 32], &[u8])],
    ) -> BackendResult<PrecompileResult> {
        let id = self.create_compute_pipeline(desc)?;
        self.destroy_pipeline(id);
        Ok(PrecompileResult {
            outcome: PrecompileOutcome::Compiled,
            binary_key: None,
            alias_bound: false,
        })
    }
    /// Whether the module `spirv`, of the records interface, reads the title's view heap at places of its own choice, so that a recording has to probe it; the error says why nobody can name those places.
    fn module_reads_view_heap(&self, _spirv: &[u8]) -> Result<bool, String> {
        Err("this backend reads no modules".into())
    }
    fn create_probe_compute_pipeline(
        &self,
        _desc: &ComputePipelineDesc,
        _probe_va: u64,
        _probe_max_slot: u32,
    ) -> BackendResult<ProbePipeline> {
        Err(BackendError::Unsupported("probe compute pipeline".into()))
    }
    fn create_probe_graphics_pipeline(
        &self,
        _desc: &GraphicsPipelineDesc,
        _probe_va: u64,
        _probe_max_slot: u32,
    ) -> BackendResult<ProbePipeline> {
        Err(BackendError::Unsupported("probe graphics pipeline".into()))
    }
    fn destroy_pipeline(&self, pipeline: PipelineId);
    fn pipeline_cache_set_dir(&self, dir: &std::path::Path);
    fn pipeline_cache_flush(&self);
    fn pipeline_cache_flush_final(&self) -> PipelineCacheFlush {
        self.pipeline_cache_flush();
        PipelineCacheFlush::Complete
    }
    fn pipeline_cache_flush_opportunistic(&self) -> PipelineCacheFlush {
        self.pipeline_cache_flush();
        PipelineCacheFlush::Complete
    }
    fn pipeline_cache_epoch(&self) -> u64 {
        0
    }
    fn pipeline_cache_uuid_hex(&self) -> Option<String> {
        None
    }
    /// Whether pipelines of the records interface are made for a plain final set, whatever the lists' ones are made for: part of what they are looked up by ([`crate::identity::CacheModeSet::with_plain_records`]).
    fn plain_records(&self) -> bool {
        false
    }
    fn set_compile_scope(&self, _scope: crate::pipeline::CompileScope) -> crate::pipeline::CompileScope {
        crate::pipeline::CompileScope::Default
    }
    // Per-thread driver-cache probe; None when the backend cannot answer without compiling.
    fn set_compile_probe(&self, _on: bool) -> Option<bool> {
        None
    }
    /// Hold for one offline compile phase. The backend may commit finished entries earlier; dropping the guard commits the rest.
    fn pipeline_binary_batch(&self) -> Option<Box<dyn Send + '_>> {
        None
    }
    fn pipeline_binary_active(&self) -> bool {
        false
    }
    /// Whether a writable binary store already holds the verified binary for the canonical identity digest
    /// (`identity::digest(id, mode)`), so an alias can be rebound without compiling.
    fn pipeline_binary_stores_identity(&self, _kind: PipelineBinaryKind, _digest: &[u8; 32]) -> bool {
        false
    }
    fn pipeline_binary_has_alias(&self, _alias: &[u8; 32]) -> bool {
        false
    }
    fn pipeline_binary_bind_alias(&self, _pipeline: PipelineId, _alias: &[u8; 32], _sidecar: &[u8]) {}
    fn pipeline_binary_bind_alias_desc(
        &self,
        _desc: &GraphicsPipelineDesc,
        _alias: &[u8; 32],
        _sidecar: &[u8],
    ) {}
    fn pipeline_binary_bind_keys(&self, _alias: &[u8; 32], _keys: &[[u8; 32]], _sidecar: &[u8]) {}
    fn pipeline_binary_get_sidecar(&self, _alias: &[u8; 32]) -> Option<Vec<u8>> {
        None
    }
    fn pipeline_binary_alias_keys(&self, _alias: &[u8; 32]) -> Option<Vec<[u8; 32]>> {
        None
    }
    /// Links `pipeline`, made from `desc`, whole: a pipeline does not keep the code it was made from.
    fn pipeline_binary_compile_optimized(&self, _pipeline: PipelineId, _desc: &GraphicsPipelineDesc) -> BackendResult<()> {
        Ok(())
    }
    fn last_pipeline_from_binary(&self) -> bool {
        false
    }
    fn shutdown(&self) {}

    fn flush_workers(&self) -> bool {
        true
    }

    fn teardown_device(&self, fate: DeviceFate) {
        if fate == DeviceFate::Destroy {
            self.shutdown();
        }
    }

    fn create_command_signature(
        &self,
        kind: IndirectKind,
        byte_stride: u32,
    ) -> BackendResult<CmdSigHandle>;
    fn destroy_command_signature(&self, sig: CmdSigHandle);

    fn create_cmd_list(
        &self,
        queue: QueueKind,
        initially_open: bool,
    ) -> BackendResult<CmdListHandle>;
    fn open_cmd_list(&self, cmd: CmdListHandle) -> BackendResult<()>;
    fn close_cmd_list(&self, cmd: CmdListHandle) -> BackendResult<()>;
    /// Why a recording call on `cmd` was refused, if one was.
    fn cmd_fault(&self, _cmd: CmdListHandle) -> Option<CmdFault> {
        None
    }
    /// Discards an unsubmitted recording on `cmd`, rolling back deferred state such as image first-use claims.
    fn discard_cmd_list(&self, _cmd: CmdListHandle) {}
    fn destroy_cmd_list(&self, cmd: CmdListHandle);
    /// An open list that only copies, barriers and dispatches: it takes no draw defaults and a draw recorded on it panics.
    fn create_helper_cmd_list(&self, queue: QueueKind) -> BackendResult<CmdListHandle>;
    /// [`HostBackend::open_cmd_list`] for a list that stays a helper list.
    fn open_helper_cmd_list(&self, cmd: CmdListHandle) -> BackendResult<()>;
    fn create_fence(&self, initial_value: u64) -> BackendResult<FenceHandle>;
    fn destroy_fence(&self, fence: FenceHandle);
    fn fence_completed_value(&self, fence: FenceHandle) -> u64;
    fn fence_wait_cpu(
        &self,
        fence: FenceHandle,
        value: u64,
        timeout_ns: u64,
    ) -> BackendResult<bool>;
    fn queue_submit(
        &self,
        queue: QueueKind,
        lists: &[CmdListHandle],
        waits: &[(FenceHandle, u64)],
        signals: &[(FenceHandle, u64)],
    ) -> BackendResult<()>;
    fn reserve_submit(&self, _queue: QueueKind) -> BackendResult<SubmitReservation> {
        Err(BackendError::Unsupported("submit reservation".into()))
    }
    /// Tracks completion on `signals.last()`, or commits untracked when `signals` is empty.
    fn queue_submit_reserved(
        &self,
        _reserved: Vec<SubmitReservation>,
        _lists: &[CmdListHandle],
        _waits: &[(FenceHandle, u64)],
        _signals: &[(FenceHandle, u64)],
    ) -> BackendResult<()> {
        Err(BackendError::Unsupported("submit reservation".into()))
    }
    /// Same as `queue_submit_reserved`, invoking `on_accepted` at the backend commit boundary before returning.
    fn queue_submit_reserved_with_accept(
        &self,
        reserved: Vec<SubmitReservation>,
        lists: &[CmdListHandle],
        waits: &[(FenceHandle, u64)],
        signals: &[(FenceHandle, u64)],
        on_accepted: &mut dyn FnMut(),
    ) -> BackendResult<()> {
        let res = self.queue_submit_reserved(reserved, lists, waits, signals);
        if res.is_ok() {
            on_accepted();
        }
        res
    }
    fn queue_signal(&self, queue: QueueKind, fence: FenceHandle, value: u64) -> BackendResult<()>;
    fn queue_wait(&self, queue: QueueKind, fence: FenceHandle, value: u64) -> BackendResult<()>;
    fn queue_clock(&self, queue: QueueKind) -> Option<(u64, u64)>;
    /// The last batch serial given per host queue slot `[gfx, compute, copy]` (`queue_submit`, `queue_signal`); a slot on another slot's queue reads that slot's.
    fn submitted_values(&self) -> [u64; 3];
    /// The serial per slot `[gfx, compute, copy]` up to which every batch has finished; an unknown fence's batch is in flight.
    fn completed_values(&self) -> [u64; 3];

    fn cmd_barrier(
        &self,
        cmd: CmdListHandle,
        globals: &[GlobalBarrier],
        textures: &[TextureBarrier],
        buffers: &[BufferBarrier],
    );
    fn cmd_legacy_barriers(&self, cmd: CmdListHandle, barriers: &[LegacyBarrier]);
    fn cmd_set_render_targets(
        &self,
        cmd: CmdListHandle,
        color: &[(ImageId, RtvDesc)],
        depth: Option<(ImageId, DsvDesc)>,
    );
    fn cmd_clear_rtv(
        &self,
        cmd: CmdListHandle,
        image: ImageId,
        desc: &RtvDesc,
        rgba: [f32; 4],
        rects: &[Rect],
    );
    fn cmd_clear_dsv(
        &self,
        cmd: CmdListHandle,
        image: ImageId,
        desc: &DsvDesc,
        flags: u32,
        depth: f32,
        stencil: u8,
        rects: &[Rect],
    );
    fn cmd_set_viewports(&self, cmd: CmdListHandle, viewports: &[Viewport]);
    fn cmd_set_scissors(&self, cmd: CmdListHandle, rects: &[Rect]);
    fn cmd_set_blend_factor(&self, cmd: CmdListHandle, factor: [f32; 4]);
    fn cmd_set_stencil_ref(&self, cmd: CmdListHandle, reference: u32);
    fn cmd_set_depth_bounds(&self, cmd: CmdListHandle, min: f32, max: f32);
    fn cmd_set_primitive_topology(&self, cmd: CmdListHandle, topology: u32);

    fn cmd_set_pipeline(&self, cmd: CmdListHandle, pipeline: PipelineId);
    /// Binds a pipeline of the records interface and its push data. The words last until the next call of the same bind point or the end of the recording, also over the backend's own passes, and reach the card with the next draw or dispatch. An error is counted and changes nothing.
    fn cmd_bind_records(&self, _cmd: CmdListHandle, _bind: &RecordsBind<'_>) -> BackendResult<()> {
        Err(BackendError::Unsupported("this backend has no records interface".into()))
    }
    fn cmd_set_descriptor_heaps(
        &self,
        cmd: CmdListHandle,
        view_heap: Option<DescHeapHandle>,
        sampler_heap: Option<DescHeapHandle>,
    );
    fn cmd_set_root_constants(
        &self,
        cmd: CmdListHandle,
        compute: bool,
        param_idx: u32,
        values: &[u32],
        dest_offset: u32,
    );
    fn cmd_set_vertex_buffers(
        &self,
        cmd: CmdListHandle,
        start_slot: u32,
        views: &[VertexBufferView],
    );
    fn cmd_set_index_buffer(&self, cmd: CmdListHandle, view: Option<IndexBufferView>);
    /// True when the draw was recorded; false when the backend refused it.
    fn cmd_draw_instanced(
        &self,
        cmd: CmdListHandle,
        vertex_count: u32,
        instance_count: u32,
        start_vertex: u32,
        start_instance: u32,
    ) -> bool;
    /// True when the draw was recorded; false when the backend refused it.
    fn cmd_draw_indexed_instanced(
        &self,
        cmd: CmdListHandle,
        index_count: u32,
        instance_count: u32,
        start_index: u32,
        base_vertex: i32,
        start_instance: u32,
    ) -> bool;
    fn cmd_dispatch(&self, cmd: CmdListHandle, x: u32, y: u32, z: u32);
    /// True when the mesh draw was recorded; false when the backend refused it.
    fn cmd_dispatch_mesh(&self, cmd: CmdListHandle, x: u32, y: u32, z: u32) -> bool;
    /// Records vertex/index inputs and an optional draw or dispatch in order; returns false when the backend refused the draw.
    fn cmd_record_draw(&self, cmd: CmdListHandle, record: &DrawRecord<'_>) -> bool {
        if let Some((start_slot, views)) = record.vertex_buffers {
            self.cmd_set_vertex_buffers(cmd, start_slot, views);
        }
        if let Some(view) = record.index_buffer {
            self.cmd_set_index_buffer(cmd, view);
        }
        match record.call {
            DrawCall::None => true,
            DrawCall::Draw {
                vertex_count,
                instance_count,
                start_vertex,
                start_instance,
            } => self.cmd_draw_instanced(
                cmd,
                vertex_count,
                instance_count,
                start_vertex,
                start_instance,
            ),
            DrawCall::DrawIndexed {
                index_count,
                instance_count,
                start_index,
                base_vertex,
                start_instance,
            } => self.cmd_draw_indexed_instanced(
                cmd,
                index_count,
                instance_count,
                start_index,
                base_vertex,
                start_instance,
            ),
            DrawCall::Dispatch { x, y, z } => {
                self.cmd_dispatch(cmd, x, y, z);
                true
            }
            DrawCall::DispatchMesh { x, y, z } => self.cmd_dispatch_mesh(cmd, x, y, z),
        }
    }
    fn cmd_execute_indirect(
        &self,
        cmd: CmdListHandle,
        sig: CmdSigHandle,
        max_count: u32,
        arg_buf: BufferId,
        arg_offset: u64,
        count_buf: Option<(BufferId, u64)>,
    ) {
        let _ = self.cmd_execute_indirect_checked(
            cmd, sig, max_count, arg_buf, arg_offset, count_buf,
        );
    }
    /// True when the indirect command was recorded; false when max_count == 0 or the backend refused it.
    fn cmd_execute_indirect_checked(
        &self,
        _cmd: CmdListHandle,
        _sig: CmdSigHandle,
        _max_count: u32,
        _arg_buf: BufferId,
        _arg_offset: u64,
        _count_buf: Option<(BufferId, u64)>,
    ) -> bool {
        false
    }
    fn cmd_execute_indirect_direct(
        &self,
        cmd: CmdListHandle,
        sig: CmdSigHandle,
        max_count: u32,
        arg_buf: BufferId,
        arg_offset: u64,
        count_buf: Option<(BufferId, u64)>,
    ) {
        let _ = self.cmd_execute_indirect_direct_checked(
            cmd, sig, max_count, arg_buf, arg_offset, count_buf,
        );
    }
    /// True when the direct-path indirect command was recorded; false when max_count == 0 or the backend refused it.
    fn cmd_execute_indirect_direct_checked(
        &self,
        cmd: CmdListHandle,
        sig: CmdSigHandle,
        max_count: u32,
        arg_buf: BufferId,
        arg_offset: u64,
        count_buf: Option<(BufferId, u64)>,
    ) -> bool {
        self.cmd_execute_indirect_checked(cmd, sig, max_count, arg_buf, arg_offset, count_buf)
    }

    fn cmd_copy_buffer_region(
        &self,
        cmd: CmdListHandle,
        dst: BufferId,
        dst_offset: u64,
        src: BufferId,
        src_offset: u64,
        bytes: u64,
    );
    fn cmd_copy_buffer_regions(
        &self,
        cmd: CmdListHandle,
        dst: BufferId,
        src: BufferId,
        regions: &[CopyBufferRegion],
    ) {
        for r in regions {
            self.cmd_copy_buffer_region(cmd, dst, r.dst_offset, src, r.src_offset, r.size);
        }
    }
    /// Writes zeros to `ranges` of `buffer` (offset and bytes, multiples of 4), behind everything before it in the list and ahead of everything after it. False if nothing was recorded.
    fn cmd_zero_buffer(&self, _cmd: CmdListHandle, _buffer: BufferId, _ranges: &[(u64, u64)]) -> bool {
        false
    }
    fn cmd_copy_image_whole(&self, cmd: CmdListHandle, dst: ImageId, src: ImageId);
    fn cmd_copy_buffer_whole(&self, cmd: CmdListHandle, dst: BufferId, src: BufferId);
    fn cmd_copy_texture_region(
        &self,
        cmd: CmdListHandle,
        dst: &TextureCopyLocation,
        dst_xyz: [u32; 3],
        src: &TextureCopyLocation,
        src_box: Option<Box3d>,
    );
    fn cmd_copy_texture_region_host(
        &self,
        cmd: CmdListHandle,
        dst: &TextureCopyLocation,
        dst_xyz: [u32; 3],
        src: &TextureCopyLocation,
        src_box: Option<Box3d>,
    ) {
        self.cmd_copy_texture_region(cmd, dst, dst_xyz, src, src_box);
    }
    fn cmd_resolve_subresource(
        &self,
        cmd: CmdListHandle,
        dst: ImageId,
        dst_sub: u32,
        src: ImageId,
        src_sub: u32,
        format: DxgiFormat,
    );
    fn cmd_write_buffer_immediate(
        &self,
        cmd: CmdListHandle,
        buffer: BufferId,
        offset: u64,
        value: u32,
        bottom_of_pipe: bool,
    );
    fn create_query_pool(&self, kind: QueryKind, count: u32) -> BackendResult<QueryPoolHandle>;
    fn destroy_query_pool(&self, pool: QueryPoolHandle);
    fn cmd_begin_query(
        &self,
        cmd: CmdListHandle,
        pool: QueryPoolHandle,
        kind: QueryKind,
        index: u32,
    );
    fn cmd_end_query(&self, cmd: CmdListHandle, pool: QueryPoolHandle, kind: QueryKind, index: u32);
    fn cmd_write_timestamp(&self, cmd: CmdListHandle, pool: QueryPoolHandle, index: u32);
    /// Tells `watch` of all work recorded on `cmd` from here to its end; false when the backend does not or the list's queue writes no timestamps.
    fn cmd_watch_work(&self, _cmd: CmdListHandle, _watch: std::sync::Arc<dyn crate::CardWorkWatch>) -> bool {
        false
    }
    fn cmd_resolve_query_data(
        &self,
        cmd: CmdListHandle,
        pool: QueryPoolHandle,
        kind: QueryKind,
        start: u32,
        count: u32,
        dst: BufferId,
        dst_offset: u64,
    );
    /// Writes each sum into `dst` on the GPU in the list's order, readable by every later command; false when nothing could be recorded.
    fn cmd_sum_counts(&self, cmd: CmdListHandle, dst: BufferId, sums: &[CountSum], pieces: &[CountPiece]) -> bool;
    fn query_refusals(&self) -> QueryRefusals;
    /// A timestamp pool that is only read with [`Self::read_timestamps`], never resolved in a list: its slots are free to be written again once the submits that wrote them have completed. Unsupported where the backend cannot read timestamps on the host.
    fn create_host_read_timestamps(&self, _count: u32) -> BackendResult<QueryPoolHandle> {
        Err(BackendError::Unsupported("timestamps read on the host".into()))
    }
    /// Reads `out.len()` timestamps of a [`Self::create_host_read_timestamps`] pool from slot `start` on the host once every submit that wrote them has completed, then readies the slots to be written again; false (counted in [`QueryRefusals::host_reads`]) when they cannot be read yet or at all.
    fn read_timestamps(&self, _pool: QueryPoolHandle, _start: u32, _out: &mut [u64]) -> bool {
        false
    }
    fn cmd_begin_event(&self, cmd: CmdListHandle, name: &str);
    fn cmd_end_event(&self, cmd: CmdListHandle);
    fn cmd_set_marker(&self, cmd: CmdListHandle, name: &str);

    fn cmd_clamp_indirect(
        &self,
        cmd: CmdListHandle,
        params: &IndirectClampParams,
        src_args_va: u64,
        count_va: u64,
        dst_args_va: u64,
        budget_va: u64,
    );
    /// GPU address of `cmd`'s one indirect budget ([`INDIRECT_BUDGET_WORDS`] words), zeroed before its first use in the recording; the backend's own ExecuteIndirect clamp charges the same words.
    fn cmd_indirect_budget(&self, _cmd: CmdListHandle) -> Option<u64> {
        None
    }
    fn take_indirect_tripwires(&self) -> IndirectTripwires {
        IndirectTripwires::default()
    }
    fn cmd_card_compare(&self, cmd: CmdListHandle, desc: &CardComparePassDesc);
    fn cmd_card_fetch(&self, cmd: CmdListHandle, desc: &CardFetchPassDesc);
    fn cmd_retile(&self, _cmd: CmdListHandle, _desc: &RetilePassDesc) -> BackendResult<()> {
        Err(BackendError::Unsupported("retile pass".into()))
    }
    fn cmd_detile(&self, _cmd: CmdListHandle, _desc: &DetilePassDesc) -> BackendResult<()> {
        Err(BackendError::Unsupported("detile pass".into()))
    }
    fn cmd_draw_depth_plane(
        &self,
        cmd: CmdListHandle,
        twin: ImageId,
        depth: ImageId,
        depth_format: DxgiFormat,
        sixteen_bit_steps: bool,
    );
    fn cmd_draw_depth_plane_sub(
        &self,
        cmd: CmdListHandle,
        twin: ImageId,
        depth: ImageId,
        depth_format: DxgiFormat,
        sixteen_bit_steps: bool,
        _first_mip: u32,
        _mip_count: u32,
        _first_slice: u32,
        _slice_count: u32,
    ) {
        self.cmd_draw_depth_plane(cmd, twin, depth, depth_format, sixteen_bit_steps);
    }
    fn cmd_present_plane(
        &self,
        cmd: CmdListHandle,
        back: ImageId,
        back_size: [u32; 2],
        back_format: DxgiFormat,
        src: ImageId,
        src_format: DxgiFormat,
        blend: bool,
        exposure_mul: f32,
        paper_white_nits: f32,
        flags: u32,
    );
    fn cmd_nis_sharpen(
        &self,
        cmd: CmdListHandle,
        src: ImageId,
        dst: ImageId,
        format: DxgiFormat,
        config_words: &[u32; 28],
        width: u32,
        height: u32,
        hdr: bool,
    ) -> BackendResult<()>;
    fn cmd_rt_decode_indices(
        &self,
        cmd: CmdListHandle,
        triangles: u32,
        swap: bool,
        bias: u32,
        src_va: u64,
        dst_va: u64,
    );
    fn cmd_rt_decode_positions(
        &self,
        cmd: CmdListHandle,
        vertices: u32,
        stride: u32,
        header_va: u64,
        src_va: u64,
        dst_va: u64,
    );
    fn cmd_rt_build_instances(&self, cmd: CmdListHandle, params: &RtInstancesPassDesc);
    fn cmd_rt_copy_triangles(&self, cmd: CmdListHandle, params: &RtTrianglesPassDesc);
    fn cmd_rt_copy_pool(
        &self,
        cmd: CmdListHandle,
        dst_offset: u32,
        src_offset: u32,
        dwords: u32,
        pool_va: u64,
    );

    fn rt_prebuild_info(
        &self,
        inputs: &AccelStructInputs,
        flags: u32,
    ) -> BackendResult<AccelStructPrebuildInfo>;
    fn create_accel_struct(
        &self,
        level: AccelStructLevel,
        buffer: BufferId,
        offset: u64,
        size: u64,
    ) -> BackendResult<AccelStructHandle>;
    fn destroy_accel_struct(&self, accel: AccelStructHandle);
    fn accel_struct_gpu_address(&self, accel: AccelStructHandle) -> u64;
    fn cmd_build_accel_struct(
        &self,
        cmd: CmdListHandle,
        dst: AccelStructHandle,
        src: Option<AccelStructHandle>,
        inputs: &AccelStructInputs,
        flags: u32,
        scratch_va: u64,
        postbuild: Option<(BufferId, u64)>,
    );
    fn cmd_copy_accel_struct(
        &self,
        cmd: CmdListHandle,
        dst: AccelStructHandle,
        src: AccelStructHandle,
        mode: AccelStructCopyMode,
    );
    fn cmd_emit_accel_struct_postbuild_info(
        &self,
        cmd: CmdListHandle,
        accel: AccelStructHandle,
        kind: RtPostbuildInfoKind,
        dst: BufferId,
        dst_offset: u64,
    );
    // Records `builds` with one device build call per handle-independent run (credit: lobomfz/PengVIn #1322, dawgs0n).
    fn cmd_build_accel_structs(&self, cmd: CmdListHandle, builds: &[AccelStructBuild<'_>]) {
        let accepted = self.cmd_build_accel_structs_checked(cmd, builds);
        let rejected = builds.len().saturating_sub(accepted.count());
        if rejected > 0 {
            UNCHECKED_ACCEL_BUILD_REJECTIONS.fetch_add(rejected as u64, Ordering::Relaxed);
        }
    }
    fn cmd_build_accel_structs_checked(
        &self,
        _cmd: CmdListHandle,
        builds: &[AccelStructBuild<'_>],
    ) -> Accepted {
        Accepted::none(builds.len())
    }
    fn cmd_build_accel_structs_outcomes(
        &self,
        cmd: CmdListHandle,
        builds: &[AccelStructBuild<'_>],
    ) -> (Accepted, Vec<Option<AccelBuildOutcome>>) {
        let accepted = self.cmd_build_accel_structs_checked(cmd, builds);
        (accepted, vec![None; builds.len()])
    }
    // Writes compacted u64 sizes for valid ALLOW_COMPACTION entries of `accels` at `dst_offset + 8 * i` using contiguous query runs.
    fn cmd_write_accel_struct_compacted_sizes(
        &self,
        cmd: CmdListHandle,
        accels: &[AccelStructHandle],
        dst: BufferId,
        dst_offset: u64,
    );

    fn hdr_display_info(&self) -> Option<[f32; 3]>;
    fn create_swapchain(
        &self,
        width: u32,
        height: u32,
        format: DxgiFormat,
        hdr10: bool,
    ) -> BackendResult<SwapchainHandle>;
    fn resize_swapchain(
        &self,
        swapchain: SwapchainHandle,
        width: u32,
        height: u32,
        format: DxgiFormat,
        hdr10: bool,
    ) -> BackendResult<()>;
    fn destroy_swapchain(&self, swapchain: SwapchainHandle);
    /// Wishes for this many pictures in every swapchain, to hold and show several for one frame; 3 or fewer is no wish. The next create, resize, or acquire while none is held obeys, as far as the surface allows; image ids of before are gone then. If none can be made for it, the wish is dropped and wishing the same again is an error until another number was wished.
    fn swapchain_wish_images(&self, _images: u32) -> BackendResult<()> {
        Err(BackendError::Unsupported("a wished number of swapchain pictures".into()))
    }
    // The number is a token of this very acquire, good until its present: a stale one is refused. With a wish every token must be presented, also an unwritten one, before a resize.
    fn swapchain_acquire_next(&self, swapchain: SwapchainHandle) -> BackendResult<(u32, ImageId)>;
    // Names `cmd` a writer of acquired `image_index`: its submission waits that image's acquire and the image's present waits it.
    fn swapchain_bind_writer(
        &self,
        swapchain: SwapchainHandle,
        image_index: u32,
        cmd: CmdListHandle,
    ) -> BackendResult<()>;
    fn swapchain_present(
        &self,
        swapchain: SwapchainHandle,
        image_index: u32,
        tearing: bool,
        frame_id: u64,
    ) -> BackendResult<PresentStatus>;
    /// [`HostBackend::swapchain_present`], its answer counted by what it shows. The status is the one known as it is queued: the driver answers behind it, in [`HostBackend::swapchain_answers`].
    fn swapchain_present_counted(&self, swapchain: SwapchainHandle, image_index: u32, frame_id: u64, _shows: Shows) -> BackendResult<PresentStatus> {
        self.swapchain_present(swapchain, image_index, false, frame_id)
    }
    /// A backend that does not count says that nothing was accepted.
    fn swapchain_answers(&self) -> PresentAnswers {
        PresentAnswers::default()
    }
    /// `None` where nothing is held: no present thread, or a backend that does not space pictures.
    fn swapchain_pacing(&self) -> Option<(PresentPacing, ConfirmedSteps)> {
        None
    }
    /// How the backend asks for the screen its window is on, for the log and at every confirmed picture: from one picture to the next, and its name.
    fn swapchain_screen_by(&self, _ask: fn() -> Option<(std::time::Duration, String)>) {}
    fn swapchain_client_size(&self, swapchain: SwapchainHandle) -> Option<[u32; 2]>;
    /// Whether the swapchain, as it is now, presents in the HDR10 colour space: one that was asked for may have to wait.
    fn swapchain_is_hdr10(&self, _swapchain: SwapchainHandle) -> bool {
        false
    }
    fn swapchain_dpi(&self, swapchain: SwapchainHandle) -> Option<(u32, u32)>;
    fn swapchain_toggle_fullscreen(&self, swapchain: SwapchainHandle);

    fn upscaler_prepare(&self) -> UpscalerCaps;
    fn upscaler_create(
        &self,
        cmd: CmdListHandle,
        desc: &UpscalerCreateDesc,
    ) -> BackendResult<UpscalerHandle>;
    fn upscaler_evaluate(
        &self,
        cmd: CmdListHandle,
        handle: UpscalerHandle,
        eval: &UpscalerEvalDesc,
    ) -> BackendResult<()>;
    fn upscaler_destroy(&self, handle: UpscalerHandle);
    fn framegen_caps(&self) -> FrameGenCaps;
    fn framegen_create(
        &self,
        cmd: CmdListHandle,
        desc: &FrameGenCreateDesc,
    ) -> BackendResult<FrameGenHandle>;
    fn framegen_evaluate(
        &self,
        cmd: CmdListHandle,
        handle: FrameGenHandle,
        eval: &FrameGenEvalDesc,
    ) -> BackendResult<()>;
    fn framegen_destroy(&self, handle: FrameGenHandle);
    fn reflex_set_sleep_mode(
        &self,
        swapchain: Option<SwapchainHandle>,
        low_latency: bool,
        boost: bool,
        min_interval_us: u32,
    ) -> bool;
    fn reflex_sleep(&self, swapchain: Option<SwapchainHandle>, frame_id: u64) -> bool;
    fn reflex_set_marker(
        &self,
        swapchain: Option<SwapchainHandle>,
        frame_id: u64,
        kind: LatencyMarkerKind,
    ) -> bool;

    fn parity_record_host_table_origins(
        &self,
        _cmd: CmdListHandle,
        _origins: &[crate::parity::HostTableSlotOrigin],
    ) {}
    fn parity_finalize_for_shutdown(&self) -> crate::parity::ParityBackendFinalize {
        crate::parity::ParityBackendFinalize {
            incomplete: false,
            note: None,
        }
    }
    fn parity_register_counters(&self) {}
}

#[cfg(test)]
mod tests {
    use super::{
        Accepted, INDIRECT_BUDGET, INDIRECT_BUDGET_WORDS, IndirectTripwires, MemoryPool, ViewWrite,
        VkMemoryStats,
    };

    #[test]
    fn pools_list_is_in_index_order() {
        for (i, pool) in VkMemoryStats::POOLS.iter().enumerate() {
            assert_eq!(*pool as usize, i, "{pool:?}");
        }
    }

    #[test]
    fn totals_sum_every_pool_of_their_place() {
        let mut stats = VkMemoryStats::default();
        stats.pool_pc[MemoryPool::Copies as usize] = 5;
        stats.pool_pc[MemoryPool::AliasPool as usize] = 7;
        stats.pool_card[MemoryPool::Streamed as usize] = 11;
        assert_eq!((stats.pc_total(), stats.card_total()), (12, 11));
    }

    fn words(spent: u32, changed: u32, records: u32, over: u32, x: u32, tag: u32) -> [u32; INDIRECT_BUDGET_WORDS] {
        let mut w = [0u32; INDIRECT_BUDGET_WORDS];
        w[0] = spent;
        w[5] = changed;
        w[6] = records;
        w[7] = over;
        w[8] = x;
        w[9] = tag;
        w
    }

    #[test]
    fn budget_words_fold_into_peaks_and_exhausted_lists() {
        let mut t = IndirectTripwires::default();
        t.note_budget_words(&words(1000, 1, 4, 0, 30, 0xdead));
        t.note_budget_words(&words(INDIRECT_BUDGET, 2, 8, 0, 10, 0));
        assert_eq!(t.budget_lists, 2);
        assert_eq!(t.budget_peak, u64::from(INDIRECT_BUDGET));
        assert_eq!(t.budget_exhausted, 1);
        assert_eq!((t.records_changed, t.records), (3, 12));
        assert_eq!(t.exempt_largest_x, 30);
        assert_eq!(t.exempt_tag, 0, "a tag without an over-limit record is not reported");
        assert!(t.tripped(), "an exhausted budget trips");
    }

    #[test]
    fn exempt_over_carries_its_tag_and_trips() {
        let mut t = IndirectTripwires::default();
        t.note_budget_words(&words(64, 0, 1, 1, 70_000, 0x2dc364df));
        assert_eq!((t.exempt_over, t.exempt_largest_x, t.exempt_tag), (1, 70_000, 0x2dc364df));
        assert!(t.tripped());
    }

    #[test]
    fn only_refusals_and_shape_tripwires_trip() {
        assert!(!IndirectTripwires { max_peak: 1, budget_lists: 3, budget_peak: 99, records: 5, ..Default::default() }.tripped());
        for t in [
            IndirectTripwires { counted: 1, ..Default::default() },
            IndirectTripwires { max_gt1: 1, ..Default::default() },
            IndirectTripwires { dropped_counted_dispatch: 1, ..Default::default() },
            IndirectTripwires { dropped_count_missing: 1, ..Default::default() },
        ] {
            assert!(t.tripped(), "{t:?}");
        }
    }

    #[test]
    fn accepted_tracks_bits_across_words_and_defaults_none() {
        let mut a = Accepted::none(130);
        assert_eq!(a.len(), 130);
        assert!(!a.is_empty());
        assert_eq!(a.count(), 0);
        assert!(!a.get(0));
        assert!(!a.get(129));
        assert!(!a.get(130));
        a.accept(0);
        a.accept(63);
        a.accept(64);
        a.accept(129);
        assert!(a.get(0));
        assert!(!a.get(1));
        assert!(a.get(63));
        assert!(a.get(64));
        assert!(a.get(129));
        assert_eq!(a.count(), 4);

        let from_res = Accepted::from_results([Ok(()), Err("fail"), Ok(())].into_iter());
        assert_eq!(from_res.len(), 3);
        assert_eq!(from_res.count(), 2);
        assert!(from_res.get(0));
        assert!(!from_res.get(1));
        assert!(from_res.get(2));
        assert!(Accepted::none(0).is_empty());
    }

    #[test]
    fn view_write_defaults_to_unchecked() {
        assert_eq!(ViewWrite::default(), ViewWrite::Unchecked);
    }
}
