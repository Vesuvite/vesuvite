use std::cell::Cell;
use std::fmt::Write as _;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use ash::vk;
use ash::vk::Handle as _;
use vesuvite_gpu_abi::QueueKind;

use super::device::VkDevice;
use super::pipeline::PipelineManager;

pub const MAX_QUERIES: u32 = 131072;

#[inline]
pub fn stats_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var("VSV_VK_STATS").ok().is_some_and(|v| {
            let t = v.trim();
            t == "1" || t.eq_ignore_ascii_case("true")
        })
    })
}

static VEPROF_ENABLED: AtomicBool = AtomicBool::new(false);

#[inline]
pub fn set_veprof_enabled(enabled: bool) {
    VEPROF_ENABLED.store(enabled, Ordering::Release);
}

#[inline]
pub fn veprof_enabled() -> bool {
    VEPROF_ENABLED.load(Ordering::Acquire)
}

#[inline]
fn telemetry_enabled() -> bool {
    stats_enabled() || veprof_enabled()
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GpuProfileMode {
    Full,
    CmdBuf,
}

impl GpuProfileMode {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Full => "full",
            Self::CmdBuf => "cmdbuf",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct GpuProfileConfig {
    mode: GpuProfileMode,
    targets: [u64; 2],
}

fn parse_profile_target(raw: &str) -> Option<[u64; 2]> {
    let n = raw.trim().parse::<u64>().ok()?;
    if n == 1 {
        Some([40, 140])
    } else if n > 1 {
        Some([n, n.saturating_add(120)])
    } else {
        None
    }
}

fn parse_gpu_profile_env(raw: Option<&str>) -> Option<GpuProfileConfig> {
    let t = raw?.trim();
    if t.is_empty()
        || t == "0"
        || t.eq_ignore_ascii_case("false")
        || t.eq_ignore_ascii_case("off")
        || t.eq_ignore_ascii_case("no")
    {
        return None;
    }
    if t == "1"
        || t.eq_ignore_ascii_case("true")
        || t.eq_ignore_ascii_case("on")
        || t.eq_ignore_ascii_case("full")
    {
        return Some(GpuProfileConfig {
            mode: GpuProfileMode::Full,
            targets: [40, 140],
        });
    }
    if t.eq_ignore_ascii_case("cmdbuf") || t.eq_ignore_ascii_case("cmd") {
        return Some(GpuProfileConfig {
            mode: GpuProfileMode::CmdBuf,
            targets: [40, 140],
        });
    }
    if let Some((prefix, rest)) = t.split_once(':') {
        let p = prefix.trim();
        let mode = if p.eq_ignore_ascii_case("cmdbuf") || p.eq_ignore_ascii_case("cmd") {
            GpuProfileMode::CmdBuf
        } else if p.eq_ignore_ascii_case("full") {
            GpuProfileMode::Full
        } else {
            return None;
        };
        let targets = parse_profile_target(rest)?;
        return Some(GpuProfileConfig { mode, targets });
    }
    let n = t.parse::<u64>().ok()?;
    if n > 1 {
        Some(GpuProfileConfig {
            mode: GpuProfileMode::Full,
            targets: [n, n.saturating_add(120)],
        })
    } else {
        None
    }
}

/// `VSV_VK_GPU_PROFILE`. Missing from the profiled frame: helper lists of the layer's own that already stand open when it begins.
fn gpu_profile_config() -> Option<GpuProfileConfig> {
    static CONFIG: OnceLock<Option<GpuProfileConfig>> = OnceLock::new();
    *CONFIG.get_or_init(|| {
        let raw = std::env::var("VSV_VK_GPU_PROFILE").ok();
        parse_gpu_profile_env(raw.as_deref())
    })
}

#[inline]
pub fn gpu_profile_enabled() -> bool {
    gpu_profile_config().is_some()
}

#[inline]
pub fn gpu_profile_mode() -> Option<GpuProfileMode> {
    gpu_profile_config().map(|c| c.mode)
}

pub struct VkFrameStats {
    pub submits: AtomicU64,
    pub cmd_bufs: AtomicU64,
    pub barriers_enh: AtomicU64,
    pub barriers_enh_all_cmd: AtomicU64,
    pub barriers_leg_uav: AtomicU64,
    pub barriers_leg_other: AtomicU64,
    pub begin_rendering: AtomicU64,
    pub clears_rtv: AtomicU64,
    pub clears_dsv: AtomicU64,
    pub draws: AtomicU64,
    pub draws_ind: AtomicU64,
    pub mesh_draws: AtomicU64,
    pub mesh_ind: AtomicU64,
    pub dispatches: AtomicU64,
    pub dispatches_ind: AtomicU64,
    pub dispatches_ind_direct: AtomicU64,
    pub clamps_inline: AtomicU64,
    pub clamps_explicit: AtomicU64,
    pub blas_builds: AtomicU64,
    pub tlas_builds: AtomicU64,
    pub as_copies: AtomicU64,
    pub as_queries: AtomicU64,
    pub buf_copies: AtomicU64,
    pub img_copies: AtomicU64,
    pub img_copies_staged: AtomicU64,
}

impl VkFrameStats {
    pub const fn new() -> Self {
        Self {
            submits: AtomicU64::new(0),
            cmd_bufs: AtomicU64::new(0),
            barriers_enh: AtomicU64::new(0),
            barriers_enh_all_cmd: AtomicU64::new(0),
            barriers_leg_uav: AtomicU64::new(0),
            barriers_leg_other: AtomicU64::new(0),
            begin_rendering: AtomicU64::new(0),
            clears_rtv: AtomicU64::new(0),
            clears_dsv: AtomicU64::new(0),
            draws: AtomicU64::new(0),
            draws_ind: AtomicU64::new(0),
            mesh_draws: AtomicU64::new(0),
            mesh_ind: AtomicU64::new(0),
            dispatches: AtomicU64::new(0),
            dispatches_ind: AtomicU64::new(0),
            dispatches_ind_direct: AtomicU64::new(0),
            clamps_inline: AtomicU64::new(0),
            clamps_explicit: AtomicU64::new(0),
            blas_builds: AtomicU64::new(0),
            tlas_builds: AtomicU64::new(0),
            as_copies: AtomicU64::new(0),
            as_queries: AtomicU64::new(0),
            buf_copies: AtomicU64::new(0),
            img_copies: AtomicU64::new(0),
            img_copies_staged: AtomicU64::new(0),
        }
    }

    fn log_and_reset(&self, seq: u64) {
        let take = |c: &AtomicU64| c.swap(0, Ordering::Relaxed) as f64 / 60.0;
        let submits = take(&self.submits);
        let cmd_bufs = take(&self.cmd_bufs);
        let enh_bar = take(&self.barriers_enh);
        let all_cmd_bar = take(&self.barriers_enh_all_cmd);
        let leg_uav = take(&self.barriers_leg_uav);
        let leg_oth = take(&self.barriers_leg_other);
        let render_passes = take(&self.begin_rendering);
        let clr_rtv = take(&self.clears_rtv);
        let clr_dsv = take(&self.clears_dsv);
        let draws = take(&self.draws);
        let draws_ind = take(&self.draws_ind);
        let mesh = take(&self.mesh_draws);
        let mesh_ind = take(&self.mesh_ind);
        let disp = take(&self.dispatches);
        let disp_ind = take(&self.dispatches_ind);
        let disp_dir = take(&self.dispatches_ind_direct);
        let clamp_in = take(&self.clamps_inline);
        let clamp_ex = take(&self.clamps_explicit);
        let blas = take(&self.blas_builds);
        let tlas = take(&self.tlas_builds);
        let as_cpy = take(&self.as_copies);
        let as_qry = take(&self.as_queries);
        let buf_cpy = take(&self.buf_copies);
        let img_cpy = take(&self.img_copies);
        let img_cpy_staged = take(&self.img_copies_staged);
        tracing::info!(
            "vk_stats: frame_seq={seq} submits={submits:.1} cmd_bufs={cmd_bufs:.1} enh_bar={enh_bar:.1} all_cmd_bar={all_cmd_bar:.1} leg_uav={leg_uav:.1} leg_oth={leg_oth:.1} render_passes={render_passes:.1} clr_rtv={clr_rtv:.1} clr_dsv={clr_dsv:.1} draws={draws:.1} draws_ind={draws_ind:.1} mesh={mesh:.1} mesh_ind={mesh_ind:.1} disp={disp:.1} disp_ind={disp_ind:.1} disp_dir={disp_dir:.1} clamp_in={clamp_in:.1} clamp_ex={clamp_ex:.1} blas={blas:.1} tlas={tlas:.1} as_cpy={as_cpy:.1} as_qry={as_qry:.1} buf_cpy={buf_cpy:.1} img_cpy={img_cpy:.1} img_cpy_staged={img_cpy_staged:.1}"
        );
        tracing::info!("{}", BARRIERS.take_line(seq, 60.0));
        tracing::info!("{}", POOLS.take_line(seq));
    }
}

impl Default for VkFrameStats {
    fn default() -> Self {
        Self::new()
    }
}

static STATS: VkFrameStats = VkFrameStats::new();
static FRAME_CMD_BUFS: AtomicU64 = AtomicU64::new(0);
static WORLD_SEQ: AtomicU64 = AtomicU64::new(0);

#[inline]
pub fn inc_submits(_cmd_buf_count: u64) {
    if stats_enabled() {
        STATS.submits.fetch_add(1, Ordering::Relaxed);
    }
}

#[inline]
pub fn inc_cmd_bufs() {
    if stats_enabled() {
        STATS.cmd_bufs.fetch_add(1, Ordering::Relaxed);
    }
    if gpu_profile_enabled() {
        FRAME_CMD_BUFS.fetch_add(1, Ordering::Relaxed);
    }
}

#[inline]
pub fn inc_barriers_enh(has_all_cmd: bool) {
    if stats_enabled() {
        STATS.barriers_enh.fetch_add(1, Ordering::Relaxed);
        if has_all_cmd {
            STATS.barriers_enh_all_cmd.fetch_add(1, Ordering::Relaxed);
        }
    }
}

#[inline]
pub fn inc_barriers_leg_uav() {
    if stats_enabled() {
        STATS.barriers_leg_uav.fetch_add(1, Ordering::Relaxed);
    }
}

#[inline]
pub fn inc_barriers_leg_other() {
    if stats_enabled() {
        STATS.barriers_leg_other.fetch_add(1, Ordering::Relaxed);
    }
}

#[inline]
fn record_work_stat(counter: &AtomicU64) {
    if stats_enabled() {
        counter.fetch_add(1, Ordering::Relaxed);
        with_run(BarrierRun::work);
    } else if veprof_enabled() {
        with_run(BarrierRun::work);
    }
}

#[inline]
pub fn inc_begin_rendering() {
    record_work_stat(&STATS.begin_rendering);
}

#[inline]
pub fn inc_clears_rtv() {
    record_work_stat(&STATS.clears_rtv);
}

#[inline]
pub fn inc_clears_dsv() {
    record_work_stat(&STATS.clears_dsv);
}

#[inline]
pub fn inc_draws() {
    record_work_stat(&STATS.draws);
}

#[inline]
pub fn inc_draws_ind() {
    record_work_stat(&STATS.draws_ind);
}

#[inline]
pub fn inc_mesh_draws() {
    record_work_stat(&STATS.mesh_draws);
}

#[inline]
pub fn inc_mesh_ind() {
    record_work_stat(&STATS.mesh_ind);
}

#[inline]
pub fn inc_dispatches() {
    record_work_stat(&STATS.dispatches);
}

#[inline]
pub fn inc_dispatches_ind() {
    record_work_stat(&STATS.dispatches_ind);
}

#[inline]
pub fn inc_dispatches_ind_direct() {
    record_work_stat(&STATS.dispatches_ind_direct);
}

#[inline]
pub fn inc_clamps_inline() {
    record_work_stat(&STATS.clamps_inline);
}

#[inline]
pub fn inc_clamps_explicit() {
    record_work_stat(&STATS.clamps_explicit);
}

#[inline]
pub fn inc_blas_builds() {
    record_work_stat(&STATS.blas_builds);
}

#[inline]
pub fn inc_tlas_builds() {
    record_work_stat(&STATS.tlas_builds);
}

#[inline]
pub fn inc_as_copies() {
    record_work_stat(&STATS.as_copies);
}

#[inline]
pub fn inc_as_queries() {
    record_work_stat(&STATS.as_queries);
}

#[inline]
pub fn inc_buf_copies() {
    record_work_stat(&STATS.buf_copies);
}

#[inline]
pub fn inc_img_copies() {
    record_work_stat(&STATS.img_copies);
}

#[inline]
pub fn inc_img_copies_staged() {
    record_work_stat(&STATS.img_copies_staged);
}

/// Every raw `vkCmdPipelineBarrier2` emitter, so a barrier count can be traced to the code that recorded it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum BarrierSite {
    Enhanced,
    LegacyUav,
    LegacyOther,
    ClampPre,
    ClampPost,
    InlineClampPre,
    InlineClampPost,
    IndirectRead,
    IndirectTap,
    BudgetZero,
    BudgetToCopy,
    BudgetToHost,
    CopyStagedMid,
    CopyStagedPost,
    CopyImagePost,
    WriteImmediate,
    ResolveQuery,
    SumCounts,
    OcclusionToCompute,
    OcclusionToReaders,
    InitImages,
    InitPost,
    Set0Drain,
    Set0Publish,
    RtBuildChain,
    RtQueryCycle,
    RtPostbuildPre,
    RtPostbuildPost,
    Upscaler,
}

impl BarrierSite {
    const COUNT: usize = 29;

    const ALL: [Self; Self::COUNT] = [
        Self::Enhanced,
        Self::LegacyUav,
        Self::LegacyOther,
        Self::ClampPre,
        Self::ClampPost,
        Self::InlineClampPre,
        Self::InlineClampPost,
        Self::IndirectRead,
        Self::IndirectTap,
        Self::BudgetZero,
        Self::BudgetToCopy,
        Self::BudgetToHost,
        Self::CopyStagedMid,
        Self::CopyStagedPost,
        Self::CopyImagePost,
        Self::WriteImmediate,
        Self::ResolveQuery,
        Self::SumCounts,
        Self::OcclusionToCompute,
        Self::OcclusionToReaders,
        Self::InitImages,
        Self::InitPost,
        Self::Set0Drain,
        Self::Set0Publish,
        Self::RtBuildChain,
        Self::RtQueryCycle,
        Self::RtPostbuildPre,
        Self::RtPostbuildPost,
        Self::Upscaler,
    ];

    pub const fn name(self) -> &'static str {
        match self {
            Self::Enhanced => "Enhanced",
            Self::LegacyUav => "LegacyUav",
            Self::LegacyOther => "LegacyOther",
            Self::ClampPre => "ClampPre",
            Self::ClampPost => "ClampPost",
            Self::InlineClampPre => "InlineClampPre",
            Self::InlineClampPost => "InlineClampPost",
            Self::IndirectRead => "IndirectRead",
            Self::IndirectTap => "IndirectTap",
            Self::BudgetZero => "BudgetZero",
            Self::BudgetToCopy => "BudgetToCopy",
            Self::BudgetToHost => "BudgetToHost",
            Self::CopyStagedMid => "CopyStagedMid",
            Self::CopyStagedPost => "CopyStagedPost",
            Self::CopyImagePost => "CopyImagePost",
            Self::WriteImmediate => "WriteImmediate",
            Self::ResolveQuery => "ResolveQuery",
            Self::SumCounts => "SumCounts",
            Self::OcclusionToCompute => "OcclusionToCompute",
            Self::OcclusionToReaders => "OcclusionToReaders",
            Self::InitImages => "InitImages",
            Self::InitPost => "InitPost",
            Self::Set0Drain => "Set0Drain",
            Self::Set0Publish => "Set0Publish",
            Self::RtBuildChain => "RtBuildChain",
            Self::RtQueryCycle => "RtQueryCycle",
            Self::RtPostbuildPre => "RtPostbuildPre",
            Self::RtPostbuildPost => "RtPostbuildPost",
            Self::Upscaler => "Upscaler",
        }
    }
}

/// What one barrier call carries, as bits: any `ALL_COMMANDS` stage, an image, buffer or global entry, a layout change.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BarrierClass(u8);

impl BarrierClass {
    const ALL_COMMANDS: u8 = 1;
    const IMAGE: u8 = 1 << 1;
    const BUFFER: u8 = 1 << 2;
    const MEMORY: u8 = 1 << 3;
    const LAYOUT: u8 = 1 << 4;
    const BITS: usize = 5;
    const NAMES: [&'static str; Self::BITS] = ["all", "img", "buf", "mem", "lay"];

    pub fn of(
        mem: &[vk::MemoryBarrier2<'_>],
        buf: &[vk::BufferMemoryBarrier2<'_>],
        img: &[vk::ImageMemoryBarrier2<'_>],
    ) -> Self {
        let all = vk::PipelineStageFlags2::ALL_COMMANDS;
        let wide = |src: vk::PipelineStageFlags2, dst: vk::PipelineStageFlags2| src.contains(all) || dst.contains(all);
        let mut bits = 0;
        if !mem.is_empty() {
            bits |= Self::MEMORY;
        }
        if !buf.is_empty() {
            bits |= Self::BUFFER;
        }
        if !img.is_empty() {
            bits |= Self::IMAGE;
        }
        if mem.iter().any(|b| wide(b.src_stage_mask, b.dst_stage_mask))
            || buf.iter().any(|b| wide(b.src_stage_mask, b.dst_stage_mask))
            || img.iter().any(|b| wide(b.src_stage_mask, b.dst_stage_mask))
        {
            bits |= Self::ALL_COMMANDS;
        }
        if img.iter().any(|b| b.old_layout != b.new_layout) {
            bits |= Self::LAYOUT;
        }
        Self(bits)
    }

    fn has(self, bit: usize) -> bool {
        self.0 & (1 << bit) != 0
    }
}

/// How a barrier sits in its command buffer: it closed a render pass, or follows another barrier with no work between.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BarrierEdge {
    pub ended_pass: bool,
    pub back_to_back: bool,
}

/// One recording thread's view of the command buffer it last put a barrier in; work on another buffer in between only hides a back-to-back, never invents one.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct BarrierRun {
    cb: u64,
    worked: bool,
    pass_ended_cb: u64,
}

impl BarrierRun {
    const fn new() -> Self {
        Self { cb: 0, worked: false, pass_ended_cb: 0 }
    }

    fn work(&mut self) {
        self.worked = true;
        self.pass_ended_cb = 0;
    }

    fn pass_end(&mut self, cb: u64) {
        self.pass_ended_cb = cb;
    }

    fn barrier(&mut self, cb: u64) -> BarrierEdge {
        let edge = BarrierEdge {
            ended_pass: cb != 0 && self.pass_ended_cb == cb,
            back_to_back: self.cb == cb && !self.worked,
        };
        *self = Self { cb, worked: false, pass_ended_cb: 0 };
        edge
    }
}

thread_local! {
    static BARRIER_RUN: Cell<BarrierRun> = const { Cell::new(BarrierRun::new()) };
}

fn with_run<R>(f: impl FnOnce(&mut BarrierRun) -> R) -> R {
    BARRIER_RUN.with(|cell| {
        let mut run = cell.get();
        let out = f(&mut run);
        cell.set(run);
        out
    })
}

/// A draw, dispatch, copy, clear or other recorded work: the next barrier no longer follows one directly.
#[inline]
pub fn note_work() {
    if telemetry_enabled() {
        with_run(BarrierRun::work);
    }
}

/// A render pass was ended by a barrier on `cb`; the next barrier on `cb` before any work gets the credit.
#[inline]
pub fn note_pass_end(cb: vk::CommandBuffer) {
    if telemetry_enabled() {
        let raw = cb.as_raw();
        with_run(|run| run.pass_end(raw));
    }
}

/// A command buffer began recording: nothing before it counts as a neighbour.
#[inline]
pub fn note_cmd_begin() {
    if telemetry_enabled() {
        with_run(|run| *run = BarrierRun::new());
    }
}

/// Records the barrier `dep` about to be emitted into `cb` from `site`, by itself and not from a list's pending ones.
#[inline]
pub fn note_barrier(site: BarrierSite, cb: vk::CommandBuffer, dep: &vk::DependencyInfo<'_>) {
    vesuvite_gpu_abi::unlisted_barrier(site.name());
    note_flushed_barrier(site, cb, dep);
}

/// [`note_barrier`] of a list's pending barriers, which the list's watch is told of.
#[inline]
pub fn note_flushed_barrier(site: BarrierSite, cb: vk::CommandBuffer, dep: &vk::DependencyInfo<'_>) {
    let stats = stats_enabled();
    let veprof = veprof_enabled();
    if !stats && !veprof {
        return;
    }
    let (mem, buf, img) = dependency_slices(dep);
    let class = BarrierClass::of(mem, buf, img);
    let edge = with_run(|run| run.barrier(cb.as_raw()));
    BARRIERS.record(site, class, edge);
    if veprof {
        BARRIERS_CUMULATIVE.record(site, class, edge);
    }
}

fn dependency_slices<'a>(
    dep: &'a vk::DependencyInfo<'_>,
) -> (&'a [vk::MemoryBarrier2<'a>], &'a [vk::BufferMemoryBarrier2<'a>], &'a [vk::ImageMemoryBarrier2<'a>]) {
    fn slice<'a, T>(ptr: *const T, len: u32) -> &'a [T] {
        // SAFETY: the builder methods set pointer and count from one live slice borrowed by `dep`, and an empty one is never dereferenced.
        if len == 0 { &[] } else { unsafe { std::slice::from_raw_parts(ptr, len as usize) } }
    }
    (
        slice(dep.p_memory_barriers, dep.memory_barrier_count),
        slice(dep.p_buffer_memory_barriers, dep.buffer_memory_barrier_count),
        slice(dep.p_image_memory_barriers, dep.image_memory_barrier_count),
    )
}

struct SiteCounters {
    calls: AtomicU64,
    ended_pass: AtomicU64,
    back_to_back: AtomicU64,
    class: [AtomicU64; BarrierClass::BITS],
}

struct BarrierTally {
    sites: [SiteCounters; BarrierSite::COUNT],
}

impl BarrierTally {
    const fn new() -> Self {
        const ZERO: SiteCounters = SiteCounters {
            calls: AtomicU64::new(0),
            ended_pass: AtomicU64::new(0),
            back_to_back: AtomicU64::new(0),
            class: [const { AtomicU64::new(0) }; BarrierClass::BITS],
        };
        Self { sites: [ZERO; BarrierSite::COUNT] }
    }

    fn record(&self, site: BarrierSite, class: BarrierClass, edge: BarrierEdge) {
        let s = &self.sites[site as usize];
        s.calls.fetch_add(1, Ordering::Relaxed);
        for (bit, counter) in s.class.iter().enumerate() {
            if class.has(bit) {
                counter.fetch_add(1, Ordering::Relaxed);
            }
        }
        if edge.ended_pass {
            s.ended_pass.fetch_add(1, Ordering::Relaxed);
        }
        if edge.back_to_back {
            s.back_to_back.fetch_add(1, Ordering::Relaxed);
        }
    }

    /// The window's counts per frame, sites that recorded nothing left out.
    fn take_line(&self, seq: u64, frames: f64) -> String {
        let take = |c: &AtomicU64| c.swap(0, Ordering::Relaxed);
        let (mut total, mut ended, mut b2b) = (0, 0, 0);
        let mut per_site = String::new();
        for site in BarrierSite::ALL {
            let s = &self.sites[site as usize];
            let calls = take(&s.calls);
            let (e, b) = (take(&s.ended_pass), take(&s.back_to_back));
            let class: Vec<u64> = s.class.iter().map(take).collect();
            total += calls;
            ended += e;
            b2b += b;
            if calls == 0 {
                continue;
            }
            let per = |n: u64| n as f64 / frames;
            let _ = write!(per_site, " {}={:.1}[", site.name(), per(calls));
            for (name, n) in BarrierClass::NAMES.iter().zip(&class) {
                let _ = write!(per_site, "{name}={:.1} ", per(*n));
            }
            let _ = write!(per_site, "ended={:.1} b2b={:.1}]", per(e), per(b));
        }
        let per = |n: u64| n as f64 / frames;
        format!(
            "vk_barrier_sites: frame_seq={seq} total={:.1} ended_pass={:.1} back_to_back={:.1}{per_site}",
            per(total),
            per(ended),
            per(b2b)
        )
    }
    fn snapshot(&self) -> Vec<BarrierSiteSnapshot> {
        let mut out = Vec::new();
        for site in BarrierSite::ALL {
            let s = &self.sites[site as usize];
            let calls = s.calls.load(Ordering::Relaxed);
            if calls == 0 {
                continue;
            }
            out.push(BarrierSiteSnapshot {
                name: site.name(),
                calls,
                ended_pass: s.ended_pass.load(Ordering::Relaxed),
                back_to_back: s.back_to_back.load(Ordering::Relaxed),
                img: s.class[1].load(Ordering::Relaxed),
                buf: s.class[2].load(Ordering::Relaxed),
                mem: s.class[3].load(Ordering::Relaxed),
                lay: s.class[4].load(Ordering::Relaxed),
            });
        }
        out
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BarrierSiteSnapshot {
    pub name: &'static str,
    pub calls: u64,
    pub ended_pass: u64,
    pub back_to_back: u64,
    pub img: u64,
    pub buf: u64,
    pub mem: u64,
    pub lay: u64,
}

static BARRIERS: BarrierTally = BarrierTally::new();
static BARRIERS_CUMULATIVE: BarrierTally = BarrierTally::new();

pub fn snapshot_barriers_cumulative() -> Vec<BarrierSiteSnapshot> {
    BARRIERS_CUMULATIVE.snapshot()
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LtoStatsSnapshot {
    pub queued: u64,
    pub swapped: u64,
    pub failed: u64,
    pub dropped_full: u64,
    pub pending: u64,
    pub attached: u64,
    pub link_ms: u64,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct VkPipelineTelemetrySnapshot {
    pub lto: LtoStatsSnapshot,
    pub gpu_name: String,
    pub driver_version: String,
    pub vulkan_version: String,
    pub vendor_id: u32,
    pub device_id: u32,
    pub driver_name: String,
}

type PipelineTelemetryProvider = Box<dyn Fn() -> VkPipelineTelemetrySnapshot + Send + Sync>;

static LAST_LTO_LINK_MS: AtomicU64 = AtomicU64::new(0);
static PIPELINE_TELEMETRY: Mutex<Option<PipelineTelemetryProvider>> = Mutex::new(None);

#[inline]
pub(crate) fn record_lto_link_ms(ms: u64) {
    LAST_LTO_LINK_MS.store(ms, Ordering::Relaxed);
}

#[inline]
pub(crate) fn last_lto_link_ms() -> u64 {
    LAST_LTO_LINK_MS.load(Ordering::Relaxed)
}

pub(crate) fn register_pipeline_telemetry(provider: PipelineTelemetryProvider) {
    *PIPELINE_TELEMETRY.lock().unwrap_or_else(|e| e.into_inner()) = Some(provider);
}

pub fn snapshot_telemetry() -> Option<VkPipelineTelemetrySnapshot> {
    let guard = PIPELINE_TELEMETRY.lock().unwrap_or_else(|e| e.into_inner());
    guard.as_ref().map(|f| f())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum PoolKind {
    Title,
    Init,
    Set0,
}

impl PoolKind {
    const COUNT: usize = 3;
    const NAMES: [&'static str; Self::COUNT] = ["title", "init", "set0"];
}

/// Command pools made and destroyed in one window; a steady state makes none.
struct PoolTally {
    created: [AtomicU64; PoolKind::COUNT],
    destroyed: [AtomicU64; PoolKind::COUNT],
}

impl PoolTally {
    const fn new() -> Self {
        Self {
            created: [const { AtomicU64::new(0) }; PoolKind::COUNT],
            destroyed: [const { AtomicU64::new(0) }; PoolKind::COUNT],
        }
    }

    fn take_line(&self, seq: u64) -> String {
        let mut line = format!("vk_cmd_pools: frame_seq={seq}");
        for (i, name) in PoolKind::NAMES.iter().enumerate() {
            let created = self.created[i].swap(0, Ordering::Relaxed);
            let destroyed = self.destroyed[i].swap(0, Ordering::Relaxed);
            let _ = write!(line, " {name}_created={created} {name}_destroyed={destroyed}");
        }
        line
    }
}

static POOLS: PoolTally = PoolTally::new();

#[inline]
pub fn note_pool_created(kind: PoolKind) {
    if stats_enabled() {
        POOLS.created[kind as usize].fetch_add(1, Ordering::Relaxed);
    }
}

#[inline]
pub fn note_pool_destroyed(kind: PoolKind) {
    if stats_enabled() {
        POOLS.destroyed[kind as usize].fetch_add(1, Ordering::Relaxed);
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IndirectDrop {
    CountedDispatch,
    CountMissing,
}

impl IndirectDrop {
    const fn label(self) -> &'static str {
        match self {
            Self::CountedDispatch => "counted dispatch whose clamp could not be recorded",
            Self::CountMissing => "counted ExecuteIndirect whose count buffer is not resident",
        }
    }
}

struct IndirectTrips {
    counted: AtomicU64,
    max_gt1: AtomicU64,
    max_peak: AtomicU64,
    dropped: [AtomicU64; 2],
    dropped_logged: [AtomicBool; 2],
    budget: Mutex<vesuvite_gpu_abi::IndirectTripwires>,
}

static TRIPS: IndirectTrips = IndirectTrips {
    counted: AtomicU64::new(0),
    max_gt1: AtomicU64::new(0),
    max_peak: AtomicU64::new(0),
    dropped: [const { AtomicU64::new(0) }; 2],
    dropped_logged: [const { AtomicBool::new(false) }; 2],
    budget: Mutex::new(vesuvite_gpu_abi::IndirectTripwires::ZERO),
};

#[inline]
pub fn note_execute_indirect(max_count: u32, counted: bool) {
    if counted {
        TRIPS.counted.fetch_add(1, Ordering::Relaxed);
    }
    if max_count > 1 {
        TRIPS.max_gt1.fetch_add(1, Ordering::Relaxed);
    }
    TRIPS.max_peak.fetch_max(u64::from(max_count), Ordering::Relaxed);
}

pub fn note_indirect_drop(why: IndirectDrop, max_count: u32) {
    let i = why as usize;
    TRIPS.dropped[i].fetch_add(1, Ordering::Relaxed);
    if !TRIPS.dropped_logged[i].swap(true, Ordering::Relaxed) {
        tracing::error!(
            target: "vesuvite_gpu_vk::cmd",
            max_count,
            "ExecuteIndirect dropped: {} (ind_dropped counts every later one)",
            why.label()
        );
    }
}

pub fn note_budget_words(words: &[u32; vesuvite_gpu_abi::INDIRECT_BUDGET_WORDS]) {
    TRIPS
        .budget
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .note_budget_words(words);
}

pub fn take_indirect_tripwires() -> vesuvite_gpu_abi::IndirectTripwires {
    let budget = std::mem::take(&mut *TRIPS.budget.lock().unwrap_or_else(|e| e.into_inner()));
    vesuvite_gpu_abi::IndirectTripwires {
        counted: TRIPS.counted.swap(0, Ordering::Relaxed),
        max_gt1: TRIPS.max_gt1.swap(0, Ordering::Relaxed),
        max_peak: TRIPS.max_peak.swap(0, Ordering::Relaxed),
        dropped_counted_dispatch: TRIPS.dropped[IndirectDrop::CountedDispatch as usize]
            .swap(0, Ordering::Relaxed),
        dropped_count_missing: TRIPS.dropped[IndirectDrop::CountMissing as usize]
            .swap(0, Ordering::Relaxed),
        ..budget
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum StampKind {
    CmdBuf = 0,
    RenderPass = 1,
    Compute = 2,
    ComputeInd = 3,
    ComputeIndDirect = 4,
    ClampInline = 5,
    ClampExplicit = 6,
    BarrierEnh = 7,
    BarrierLegUav = 8,
    BarrierLegOther = 9,
    BlasBuild = 10,
    TlasBuild = 11,
    AsCopy = 12,
    AsQuery = 13,
    CopyBuf = 14,
    CopyImg = 15,
    ClearRtv = 16,
    ClearDsv = 17,
}

impl StampKind {
    const COUNT: usize = 18;

    const ALL: [Self; Self::COUNT] = [
        Self::CmdBuf,
        Self::RenderPass,
        Self::Compute,
        Self::ComputeInd,
        Self::ComputeIndDirect,
        Self::ClampInline,
        Self::ClampExplicit,
        Self::BarrierEnh,
        Self::BarrierLegUav,
        Self::BarrierLegOther,
        Self::BlasBuild,
        Self::TlasBuild,
        Self::AsCopy,
        Self::AsQuery,
        Self::CopyBuf,
        Self::CopyImg,
        Self::ClearRtv,
        Self::ClearDsv,
    ];

    pub const fn name(self) -> &'static str {
        match self {
            Self::CmdBuf => "CmdBuf",
            Self::RenderPass => "RenderPass",
            Self::Compute => "Compute",
            Self::ComputeInd => "ComputeInd",
            Self::ComputeIndDirect => "ComputeIndDirect",
            Self::ClampInline => "ClampInline",
            Self::ClampExplicit => "ClampExplicit",
            Self::BarrierEnh => "BarrierEnh",
            Self::BarrierLegUav => "BarrierLegUav",
            Self::BarrierLegOther => "BarrierLegOther",
            Self::BlasBuild => "BlasBuild",
            Self::TlasBuild => "TlasBuild",
            Self::AsCopy => "AsCopy",
            Self::AsQuery => "AsQuery",
            Self::CopyBuf => "CopyBuf",
            Self::CopyImg => "CopyImg",
            Self::ClearRtv => "ClearRtv",
            Self::ClearDsv => "ClearDsv",
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct StampScope {
    pub kind: StampKind,
    pub queue: QueueKind,
    pub q_start: u32,
    pub q_end: u32,
    pub pso_raw: u32,
    pub meta: u32,
}

#[derive(Clone, Copy, Default)]
struct CategoryStats {
    count: u64,
    total_ms: f64,
    max_ms: f64,
}

const QUERY_BITS: u32 = 17;
const QUERY_MASK: u32 = (1 << QUERY_BITS) - 1;
const WINDOW_MASK: u32 = u32::MAX >> QUERY_BITS;

const _: () = assert!(MAX_QUERIES <= 1 << QUERY_BITS);

/// Presents a closed window's readback is retried for before it is logged with what has landed.
const READ_TRIES: u32 = 30;

/// A scope's start query and the window it was written in, as one opaque value for the recorder.
const fn scope_token(window: u32, query: u32) -> u32 {
    ((window & WINDOW_MASK) << QUERY_BITS) | (query & QUERY_MASK)
}

const fn token_parts(token: u32) -> (u32, u32) {
    (token >> QUERY_BITS, token & QUERY_MASK)
}

const fn queue_slot(queue: QueueKind) -> usize {
    match queue {
        QueueKind::Graphics => 0,
        QueueKind::Compute => 1,
        QueueKind::Copy => 2,
    }
}

const QUEUE_NAMES: [&str; 3] = ["graphics", "compute", "copy"];

/// Whether `queue`'s family writes timestamps at all (`timestampValidBits` > 0).
fn queue_profiled(valid_bits: &[u32; 3], queue: QueueKind) -> bool {
    valid_bits[queue_slot(queue)] != 0
}

/// Ticks from `t0` to `t1` on a counter of `bits` valid bits, across one wrap.
fn ticks_between(t0: u64, t1: u64, bits: u32) -> u64 {
    let mask = if bits >= 64 { u64::MAX } else { (1u64 << bits) - 1 };
    t1.wrapping_sub(t0) & mask
}

/// Of a window's scopes, those whose two queries have landed, and how many have not.
fn landed_scopes(results: &[[u64; 2]], scopes: &[StampScope]) -> (Vec<(StampScope, u64, u64)>, usize) {
    let mut landed = Vec::with_capacity(scopes.len());
    let mut pending = 0;
    for &scope in scopes {
        match (results.get(scope.q_start as usize), results.get(scope.q_end as usize)) {
            (Some(&[t0, a0]), Some(&[t1, a1])) if a0 != 0 && a1 != 0 => landed.push((scope, t0, t1)),
            _ => pending += 1,
        }
    }
    (landed, pending)
}

/// Whether a closed window is read now: everything landed, or it has been retried long enough.
fn read_now(pending: usize, tries: u32) -> bool {
    pending == 0 || tries >= READ_TRIES
}

/// Ticks covered by the union of `intervals` (sorted in place).
fn busy_ticks(intervals: &mut [(u64, u64)]) -> u64 {
    intervals.sort_unstable();
    let mut busy = 0u64;
    let mut cur: Option<(u64, u64)> = None;
    for &(s, e) in intervals.iter() {
        cur = match cur {
            Some((cs, ce)) if s <= ce => Some((cs, ce.max(e))),
            Some((cs, ce)) => {
                busy = busy.saturating_add(ce - cs);
                Some((s, e))
            }
            None => Some((s, e)),
        };
    }
    busy.saturating_add(cur.map_or(0, |(s, e)| e - s))
}

pub struct GpuProfiler {
    device: Arc<VkDevice>,
    frame_seq: AtomicU64,
    active: AtomicBool,
    per_cmd_active: AtomicBool,
    drain_countdown: AtomicU32,
    read_tries: AtomicU32,
    window: AtomicU32,
    pool_raw: AtomicU64,
    /// Every window's pool: a closed window's pool may still be named by a list the card has not run, so none is destroyed before the device drains at drop.
    pools: Mutex<Vec<vk::QueryPool>>,
    next_query: AtomicU32,
    scopes: Mutex<Vec<StampScope>>,
    valid_bits: [u32; 3],
}

impl GpuProfiler {
    pub fn new(device: Arc<VkDevice>) -> Self {
        let families = unsafe {
            device
                .instance
                .instance
                .get_physical_device_queue_family_properties(device.instance.physical_device)
        };
        let bits = |family: u32| families.get(family as usize).map_or(0, |f| f.timestamp_valid_bits);
        let valid_bits = [
            bits(device.graphics_queue.family),
            bits(device.compute_queue.family),
            bits(device.copy_queue.family),
        ];
        Self {
            device,
            frame_seq: AtomicU64::new(0),
            active: AtomicBool::new(false),
            per_cmd_active: AtomicBool::new(false),
            drain_countdown: AtomicU32::new(0),
            read_tries: AtomicU32::new(0),
            window: AtomicU32::new(0),
            pool_raw: AtomicU64::new(vk::QueryPool::null().as_raw()),
            pools: Mutex::new(Vec::new()),
            next_query: AtomicU32::new(0),
            scopes: Mutex::new(Vec::new()),
            valid_bits,
        }
    }

    #[inline]
    pub fn is_gpu_profile_active(&self) -> bool {
        self.active.load(Ordering::Acquire)
    }

    #[inline]
    pub fn is_per_cmd_profile_active(&self) -> bool {
        self.per_cmd_active.load(Ordering::Acquire)
    }

    fn alloc_query(&self, limit: u32) -> Option<u32> {
        let mut cur = self.next_query.load(Ordering::Relaxed);
        loop {
            if cur >= limit {
                return None;
            }
            match self.next_query.compare_exchange_weak(
                cur,
                cur + 1,
                Ordering::Relaxed,
                Ordering::Relaxed,
            ) {
                Ok(q) => return Some(q),
                Err(next) => cur = next,
            }
        }
    }

    fn open_pool(&self, queue: QueueKind) -> Option<vk::QueryPool> {
        if !queue_profiled(&self.valid_bits, queue) {
            return None;
        }
        let pool = vk::QueryPool::from_raw(self.pool_raw.load(Ordering::Acquire));
        (pool != vk::QueryPool::null()).then_some(pool)
    }

    fn write_start(&self, cmd: vk::CommandBuffer, queue: QueueKind, stage: vk::PipelineStageFlags2) -> Option<u32> {
        let pool = self.open_pool(queue)?;
        let window = self.window.load(Ordering::Acquire);
        let q_start = self.alloc_query(MAX_QUERIES - 1)?;
        unsafe {
            self.device.raw.cmd_write_timestamp2(cmd, stage, pool, q_start);
        }
        Some(scope_token(window, q_start))
    }

    fn write_end(
        &self,
        cmd: vk::CommandBuffer,
        queue: QueueKind,
        token: u32,
        stage: vk::PipelineStageFlags2,
        kind: StampKind,
        pso_raw: u32,
        meta: u32,
    ) {
        let Some(pool) = self.open_pool(queue) else {
            return;
        };
        let (window, q_start) = token_parts(token);
        if window != self.window.load(Ordering::Acquire) & WINDOW_MASK {
            return;
        }
        let Some(q_end) = self.alloc_query(MAX_QUERIES) else {
            return;
        };
        unsafe {
            self.device.raw.cmd_write_timestamp2(cmd, stage, pool, q_end);
        }
        self.scopes
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push(StampScope { kind, queue, q_start, q_end, pso_raw, meta });
    }

    #[inline]
    pub fn begin_cmdbuf_scope(&self, cmd: vk::CommandBuffer, queue: QueueKind) -> Option<u32> {
        if !self.active.load(Ordering::Acquire) {
            return None;
        }
        self.write_start(cmd, queue, vk::PipelineStageFlags2::TOP_OF_PIPE)
    }

    #[inline]
    pub fn end_cmdbuf_scope(&self, cmd: vk::CommandBuffer, queue: QueueKind, q_start: Option<u32>) {
        let Some(token) = q_start else {
            return;
        };
        if !self.active.load(Ordering::Acquire) {
            return;
        }
        self.write_end(cmd, queue, token, vk::PipelineStageFlags2::BOTTOM_OF_PIPE, StampKind::CmdBuf, 0, 0);
    }

    #[inline]
    pub fn begin_scope(
        &self,
        cmd: vk::CommandBuffer,
        queue: QueueKind,
        rendering_active: bool,
    ) -> Option<u32> {
        if !self.per_cmd_active.load(Ordering::Acquire) || rendering_active {
            return None;
        }
        self.write_start(cmd, queue, vk::PipelineStageFlags2::ALL_COMMANDS)
    }

    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub fn end_scope(
        &self,
        cmd: vk::CommandBuffer,
        queue: QueueKind,
        rendering_active: bool,
        q_start: Option<u32>,
        kind: StampKind,
        pso_raw: u32,
        meta: u32,
    ) {
        let Some(token) = q_start else {
            return;
        };
        let enabled = if kind == StampKind::CmdBuf {
            self.active.load(Ordering::Acquire)
        } else {
            self.per_cmd_active.load(Ordering::Acquire)
        };
        if !enabled || rendering_active {
            return;
        }
        self.write_end(cmd, queue, token, vk::PipelineStageFlags2::ALL_COMMANDS, kind, pso_raw, meta);
    }

    pub fn on_frame_presented(&self, device: &VkDevice, pipelines: &PipelineManager) {
        let seq = self.frame_seq.fetch_add(1, Ordering::Relaxed) + 1;
        if stats_enabled() && seq % 60 == 0 {
            STATS.log_and_reset(seq);
        }
        let Some(cfg) = gpu_profile_config() else {
            return;
        };
        let frame_cbs = FRAME_CMD_BUFS.swap(0, Ordering::Relaxed);
        if self.active.swap(false, Ordering::AcqRel) {
            self.per_cmd_active.store(false, Ordering::Release);
            self.read_tries.store(0, Ordering::Release);
            self.drain_countdown.store(2, Ordering::Release);
        } else {
            let rem = self.drain_countdown.load(Ordering::Acquire);
            if rem > 1 {
                self.drain_countdown.store(rem - 1, Ordering::Release);
            } else if rem == 1 && self.read_closed_window(device, pipelines, seq, cfg.mode) {
                self.drain_countdown.store(0, Ordering::Release);
            }
        }
        if frame_cbs >= 30 {
            let wseq = WORLD_SEQ.fetch_add(1, Ordering::Relaxed) + 1;
            if cfg.targets.contains(&wseq) && self.drain_countdown.load(Ordering::Acquire) == 0 {
                self.arm_next_frame(device, seq, cfg.mode);
            }
        }
    }

    fn arm_next_frame(&self, device: &VkDevice, seq: u64, mode: GpuProfileMode) {
        if !device.has_host_query_reset {
            tracing::warn!(
                frame_seq = seq,
                "vk_gpu_profile: hostQueryReset unsupported, skipping GPU profile"
            );
            return;
        }
        let info = vk::QueryPoolCreateInfo::default()
            .query_type(vk::QueryType::TIMESTAMP)
            .query_count(MAX_QUERIES);
        let pool = match unsafe { device.raw.create_query_pool(&info, None) } {
            Ok(created) => created,
            Err(e) => {
                tracing::warn!(
                    frame_seq = seq,
                    error = ?e,
                    "vk_gpu_profile: vkCreateQueryPool failed"
                );
                return;
            }
        };
        unsafe {
            device.raw.reset_query_pool(pool, 0, MAX_QUERIES);
        }
        self.pools.lock().unwrap_or_else(|e| e.into_inner()).push(pool);
        self.scopes
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clear();
        self.next_query.store(0, Ordering::Release);
        self.window.fetch_add(1, Ordering::AcqRel);
        self.pool_raw.store(pool.as_raw(), Ordering::Release);
        self.per_cmd_active
            .store(mode == GpuProfileMode::Full, Ordering::Release);
        self.active.store(true, Ordering::Release);
    }

    /// Reads the closed window without waiting for the card: false while scopes are still in flight and tries are left.
    fn read_closed_window(
        &self,
        device: &VkDevice,
        pipelines: &PipelineManager,
        seq: u64,
        mode: GpuProfileMode,
    ) -> bool {
        let mode_str = mode.as_str();
        let used = self.next_query.load(Ordering::Acquire).min(MAX_QUERIES);
        let pool = vk::QueryPool::from_raw(self.pool_raw.load(Ordering::Acquire));
        let empty = self.scopes.lock().unwrap_or_else(|e| e.into_inner()).is_empty();
        if pool == vk::QueryPool::null() || used == 0 || empty {
            tracing::info!(
                "vk_gpu_profile_summary: frame_seq={seq} mode={mode_str} cmd_bufs=0 wall_gpu_ms=0.000 active_cmdbuf_ms=0.000 inter_submit_gap_ms=0.000 sum_cmdbuf_ms=0.000 queries_used={used}"
            );
            return true;
        }
        let mut results = vec![[0u64; 2]; used as usize];
        let query_res = unsafe {
            device.raw.get_query_pool_results(
                pool,
                0,
                &mut results,
                vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WITH_AVAILABILITY,
            )
        };
        match query_res {
            Ok(()) | Err(vk::Result::NOT_READY) => {}
            Err(e) => {
                tracing::warn!(
                    frame_seq = seq,
                    error = ?e,
                    "vk_gpu_profile: vkGetQueryPoolResults failed"
                );
                return true;
            }
        }
        let (landed, pending) = {
            let scopes = self.scopes.lock().unwrap_or_else(|e| e.into_inner());
            landed_scopes(&results, &scopes)
        };
        let tries = self.read_tries.fetch_add(1, Ordering::AcqRel);
        if !read_now(pending, tries) {
            return false;
        }
        self.scopes.lock().unwrap_or_else(|e| e.into_inner()).clear();
        self.log_window(pipelines, seq, mode_str, used, landed, pending);
        true
    }

    fn log_window(
        &self,
        pipelines: &PipelineManager,
        seq: u64,
        mode_str: &str,
        used: u32,
        landed: Vec<(StampScope, u64, u64)>,
        pending: usize,
    ) {
        let tick_to_ms = self.device.caps.timestamp_period_ns as f64 / 1_000_000.0;
        let mut cats = [CategoryStats::default(); StampKind::COUNT];
        let mut cmd_intervals: Vec<(u64, u64)> = Vec::new();
        let mut per_queue: [Vec<(u64, u64)>; 3] = Default::default();
        let mut individual: Vec<(f64, StampScope)> = Vec::with_capacity(landed.len());
        for (scope, t0, t1) in landed {
            let ticks = ticks_between(t0, t1, self.valid_bits[queue_slot(scope.queue)]);
            let dur_ms = ticks as f64 * tick_to_ms;
            let cat = &mut cats[scope.kind as usize];
            cat.count += 1;
            cat.total_ms += dur_ms;
            if dur_ms > cat.max_ms {
                cat.max_ms = dur_ms;
            }
            if scope.kind == StampKind::CmdBuf {
                let span = (t0, t0.saturating_add(ticks));
                cmd_intervals.push(span);
                per_queue[queue_slot(scope.queue)].push(span);
            } else {
                individual.push((dur_ms, scope));
            }
        }
        let cmd_bufs_count = cmd_intervals.len();
        let (wall_gpu_ms, active_cmdbuf_ms, inter_submit_gap_ms, sum_cmdbuf_ms) =
            if cmd_intervals.is_empty() {
                (0.0, 0.0, 0.0, 0.0)
            } else {
                let sum: f64 = cmd_intervals
                    .iter()
                    .map(|&(s, e)| e.saturating_sub(s) as f64 * tick_to_ms)
                    .sum();
                let active = busy_ticks(&mut cmd_intervals) as f64 * tick_to_ms;
                let min_start = cmd_intervals[0].0;
                let max_end = cmd_intervals.iter().map(|&(_, e)| e).max().unwrap_or(min_start);
                let wall = max_end.saturating_sub(min_start) as f64 * tick_to_ms;
                let gap = (wall - active).max(0.0);
                (wall, active, gap, sum)
            };
        tracing::info!(
            "vk_gpu_profile_summary: frame_seq={seq} mode={mode_str} cmd_bufs={cmd_bufs_count} wall_gpu_ms={wall_gpu_ms:.3} active_cmdbuf_ms={active_cmdbuf_ms:.3} inter_submit_gap_ms={inter_submit_gap_ms:.3} sum_cmdbuf_ms={sum_cmdbuf_ms:.3} queries_used={used} scopes_not_landed={pending}"
        );
        let mut busy_sum_ms = 0.0;
        for (slot, intervals) in per_queue.iter_mut().enumerate() {
            let bits = self.valid_bits[slot];
            let cmd_bufs = intervals.len();
            let busy_ms = busy_ticks(intervals) as f64 * tick_to_ms;
            busy_sum_ms += busy_ms;
            tracing::info!(
                "vk_gpu_profile_queue: frame_seq={seq} queue={} timestamp_bits={bits} cmd_bufs={cmd_bufs} busy_ms={busy_ms:.3}",
                QUEUE_NAMES[slot]
            );
        }
        let overlap_ms = (busy_sum_ms - active_cmdbuf_ms).max(0.0);
        tracing::info!(
            "vk_gpu_profile_overlap: frame_seq={seq} busy_sum_ms={busy_sum_ms:.3} busy_any_ms={active_cmdbuf_ms:.3} overlap_ms={overlap_ms:.3}"
        );
        for kind in StampKind::ALL {
            let c = cats[kind as usize];
            if c.count == 0 {
                continue;
            }
            let avg_us = (c.total_ms * 1000.0) / c.count as f64;
            let max_us = c.max_ms * 1000.0;
            tracing::info!(
                "vk_gpu_profile_cats: frame_seq={seq} kind={} count={} total_ms={:.3} avg_us={avg_us:.1} max_us={max_us:.1}",
                kind.name(),
                c.count,
                c.total_ms
            );
        }
        individual.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
        for (idx, (dur_ms, scope)) in individual.into_iter().take(20).enumerate() {
            let name = if scope.pso_raw != 0 {
                pipelines
                    .get_pipeline_debug_name(scope.pso_raw)
                    .unwrap_or_else(|| "<unnamed>".to_string())
            } else {
                "-".to_string()
            };
            tracing::info!(
                "vk_gpu_profile_top: frame_seq={seq} rank={} kind={} queue={} dur_ms={dur_ms:.3} pso_id={} meta={} name={name}",
                idx + 1,
                scope.kind.name(),
                QUEUE_NAMES[queue_slot(scope.queue)],
                scope.pso_raw,
                scope.meta
            );
        }
    }
}

impl GpuProfiler {
    // Idempotent (the pool list is taken); the device must be idle and alive, so it runs before vkDestroyDevice and from Drop.
    pub(crate) fn destroy_vk_children(&self) {
        self.pool_raw.store(vk::QueryPool::null().as_raw(), Ordering::Release);
        let pools = std::mem::take(&mut *self.pools.lock().unwrap_or_else(|e| e.into_inner()));
        if pools.is_empty() {
            return;
        }
        let Some(_alive) = self.device.try_live_read() else {
            return;
        };
        for pool in pools {
            unsafe {
                self.device.raw.destroy_query_pool(pool, None);
            }
        }
    }

    #[cfg(test)]
    pub(crate) fn pool_count(&self) -> usize {
        self.pools.lock().unwrap_or_else(|e| e.into_inner()).len()
    }
}

impl Drop for GpuProfiler {
    fn drop(&mut self) {
        self.device.wait_idle();
        self.destroy_vk_children();
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Mutex;
    use std::sync::atomic::Ordering;

    use ash::vk;
    use ash::vk::Handle as _;

    use super::{
        BARRIERS, BarrierClass, BarrierEdge, BarrierRun, BarrierSite, BarrierSiteSnapshot, BarrierTally,
        GpuProfileConfig, GpuProfileMode, IndirectDrop, PoolKind, PoolTally, QueueKind, READ_TRIES,
        StampKind, StampScope, busy_ticks, dependency_slices,
        inc_draws, landed_scopes, note_barrier, note_budget_words, note_cmd_begin, note_execute_indirect,
        note_indirect_drop, note_pass_end, parse_gpu_profile_env, queue_profiled,
        read_now, scope_token, set_veprof_enabled, snapshot_barriers_cumulative,
        take_indirect_tripwires, ticks_between, token_parts, veprof_enabled,
    };

    fn scope(queue: QueueKind, q_start: u32, q_end: u32) -> StampScope {
        StampScope { kind: StampKind::CmdBuf, queue, q_start, q_end, pso_raw: 0, meta: 0 }
    }

    fn mem(src: vk::PipelineStageFlags2, dst: vk::PipelineStageFlags2) -> vk::MemoryBarrier2<'static> {
        vk::MemoryBarrier2::default().src_stage_mask(src).dst_stage_mask(dst)
    }

    #[test]
    fn a_barriers_class_names_what_it_carries() {
        let narrow = mem(vk::PipelineStageFlags2::COMPUTE_SHADER, vk::PipelineStageFlags2::TRANSFER);
        let wide = mem(vk::PipelineStageFlags2::COPY, vk::PipelineStageFlags2::ALL_COMMANDS);
        assert_eq!(BarrierClass::of(&[narrow], &[], &[]), BarrierClass(BarrierClass::MEMORY));
        assert_eq!(
            BarrierClass::of(&[narrow, wide], &[], &[]),
            BarrierClass(BarrierClass::MEMORY | BarrierClass::ALL_COMMANDS)
        );
        let buf = vk::BufferMemoryBarrier2::default().src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS);
        assert_eq!(
            BarrierClass::of(&[], &[buf], &[]),
            BarrierClass(BarrierClass::BUFFER | BarrierClass::ALL_COMMANDS),
            "a wide source stage counts like a wide destination"
        );
        let same = vk::ImageMemoryBarrier2::default()
            .old_layout(vk::ImageLayout::GENERAL)
            .new_layout(vk::ImageLayout::GENERAL);
        let changed = same.new_layout(vk::ImageLayout::UNDEFINED);
        assert_eq!(BarrierClass::of(&[], &[], &[same]), BarrierClass(BarrierClass::IMAGE));
        assert_eq!(BarrierClass::of(&[], &[], &[same, changed]), BarrierClass(BarrierClass::IMAGE | BarrierClass::LAYOUT));
        assert_eq!(BarrierClass::of(&[], &[], &[]), BarrierClass::default());
    }

    #[test]
    fn a_dependency_gives_back_the_slices_it_was_built_from() {
        let m = [mem(vk::PipelineStageFlags2::COPY, vk::PipelineStageFlags2::ALL_COMMANDS)];
        let dep = vk::DependencyInfo::default().memory_barriers(&m);
        let (mems, bufs, imgs) = dependency_slices(&dep);
        assert_eq!((mems.len(), bufs.len(), imgs.len()), (1, 0, 0));
        assert_eq!(mems[0].dst_stage_mask, vk::PipelineStageFlags2::ALL_COMMANDS);
        let empty = vk::DependencyInfo::default();
        assert_eq!(dependency_slices(&empty).0.len(), 0);
    }

    #[test]
    fn a_barrier_right_after_another_with_no_work_between_is_back_to_back() {
        let mut run = BarrierRun::new();
        assert_eq!(run.barrier(7), BarrierEdge::default(), "the first barrier of a buffer follows nothing");
        assert!(run.barrier(7).back_to_back, "nothing was recorded between the two");
        run.work();
        assert!(!run.barrier(7).back_to_back, "a draw, dispatch or copy between them separates them");
        assert!(!run.barrier(8).back_to_back, "another command buffer is no neighbour");
        assert!(run.barrier(8).back_to_back);
    }

    #[test]
    fn a_new_recording_forgets_the_barrier_before_it() {
        let mut run = BarrierRun::new();
        run.barrier(7);
        run = BarrierRun::new();
        assert!(!run.barrier(7).back_to_back, "a recycled buffer starts clean");
    }

    #[test]
    fn a_barrier_gets_the_pass_that_ended_just_before_it_unless_work_came_between() {
        let mut run = BarrierRun::new();
        assert!(!run.barrier(0).ended_pass, "null handle never matches an unset pass_ended_cb");
        run.pass_end(1);
        assert!(run.barrier(1).ended_pass);
        assert!(!run.barrier(1).ended_pass, "the credit is taken once");
        run.pass_end(1);
        assert!(!run.barrier(2).ended_pass, "another command buffer does not inherit cb 1's ended pass");
        assert!(!run.barrier(1).ended_pass, "a barrier on another cb clears the pending ended pass");
        run.pass_end(1);
        run.work();
        assert!(!run.barrier(1).ended_pass, "work after the pass ended means the barrier did not end it");
    }

    #[test]
    fn site_counters_split_calls_classes_ended_passes_and_back_to_backs() {
        let tally = BarrierTally::new();
        let wide = BarrierClass(BarrierClass::MEMORY | BarrierClass::ALL_COMMANDS);
        let ended = BarrierEdge { ended_pass: true, back_to_back: false };
        let b2b = BarrierEdge { ended_pass: false, back_to_back: true };
        tally.record(BarrierSite::ClampPre, wide, ended);
        tally.record(BarrierSite::ClampPre, wide, b2b);
        tally.record(BarrierSite::Set0Drain, BarrierClass(BarrierClass::BUFFER), BarrierEdge::default());
        let line = tally.take_line(120, 2.0);
        assert!(line.starts_with("vk_barrier_sites: frame_seq=120 total=1.5 ended_pass=0.5 back_to_back=0.5"), "{line}");
        assert!(line.contains(" ClampPre=1.0[all=1.0 img=0.0 buf=0.0 mem=1.0 lay=0.0 ended=0.5 b2b=0.5]"), "{line}");
        assert!(line.contains(" Set0Drain=0.5[all=0.0 img=0.0 buf=0.5 mem=0.0 lay=0.0 ended=0.0 b2b=0.0]"), "{line}");
        assert!(!line.contains("Enhanced"), "a site that recorded nothing is left out");
        assert!(tally.take_line(180, 2.0).contains("total=0.0"), "the window resets");
    }

    #[test]
    fn every_barrier_site_has_one_slot_and_one_name() {
        for (i, site) in BarrierSite::ALL.iter().enumerate() {
            assert_eq!(*site as usize, i, "{}", site.name());
        }
        let mut names: Vec<_> = BarrierSite::ALL.iter().map(|s| s.name()).collect();
        names.sort_unstable();
        names.dedup();
        assert_eq!(names.len(), BarrierSite::COUNT);
    }

    #[test]
    fn pool_line_counts_each_kind_and_resets() {
        let tally = PoolTally::new();
        tally.created[PoolKind::Title as usize].fetch_add(2, Ordering::Relaxed);
        tally.destroyed[PoolKind::Init as usize].fetch_add(1, Ordering::Relaxed);
        let line = tally.take_line(60);
        assert_eq!(
            line,
            "vk_cmd_pools: frame_seq=60 title_created=2 title_destroyed=0 init_created=0 init_destroyed=1 set0_created=0 set0_destroyed=0"
        );
        assert!(tally.take_line(120).ends_with("set0_created=0 set0_destroyed=0"));
        assert!(tally.take_line(120).contains("title_created=0"));
    }

    #[test]
    fn a_closed_window_is_read_without_waiting_and_retried_while_scopes_are_in_flight() {
        let scopes = [scope(QueueKind::Graphics, 0, 1), scope(QueueKind::Copy, 2, 3)];
        let in_flight = [[10, 1], [20, 1], [30, 1], [0, 0]];
        let (landed, pending) = landed_scopes(&in_flight, &scopes);
        assert_eq!((landed.len(), pending), (1, 1), "the copy scope's end has not landed");
        assert!(!read_now(pending, 0), "an unlanded scope defers the read to a later present");
        assert!(!read_now(pending, READ_TRIES - 1));
        assert!(read_now(pending, READ_TRIES), "a scope that never lands is logged as such, not waited for");
        let all = [[10, 1], [20, 1], [30, 1], [45, 1]];
        let (landed, pending) = landed_scopes(&all, &scopes);
        assert_eq!(pending, 0);
        assert!(read_now(pending, 0));
        assert_eq!(landed[1].0.queue, QueueKind::Copy);
        assert_eq!((landed[1].1, landed[1].2), (30, 45));
        let (landed, pending) = landed_scopes(&all[..2], &scopes);
        assert_eq!((landed.len(), pending), (1, 1), "queries past what was read count as not landed");
    }

    #[test]
    fn the_copy_queue_is_profiled_when_its_family_writes_timestamps() {
        let all = [64, 64, 36];
        for queue in [QueueKind::Graphics, QueueKind::Compute, QueueKind::Copy] {
            assert!(queue_profiled(&all, queue), "{queue:?}");
        }
        let no_copy = [64, 64, 0];
        assert!(!queue_profiled(&no_copy, QueueKind::Copy), "timestampValidBits 0: no timestamps there");
        assert!(queue_profiled(&no_copy, QueueKind::Graphics));
    }

    #[test]
    fn ticks_respect_the_queues_valid_bits_across_a_wrap() {
        assert_eq!(ticks_between(100, 250, 64), 150);
        let top = (1u64 << 36) - 10;
        assert_eq!(ticks_between(top, 5, 36), 15, "a 36-bit counter wrapped once");
        assert_eq!(ticks_between(5, 5, 36), 0);
    }

    #[test]
    fn a_scope_token_carries_its_window_so_a_stale_end_is_refused() {
        let token = scope_token(7, 131_071);
        assert_eq!(token_parts(token), (7, 131_071));
        assert_ne!(token_parts(scope_token(8, 5)).0, token_parts(scope_token(7, 5)).0);
    }

    #[test]
    fn busy_time_is_the_union_so_overlap_between_queues_is_the_excess() {
        let mut graphics = vec![(0, 10), (20, 30)];
        let mut copy = vec![(5, 25)];
        let mut any = vec![(0, 10), (20, 30), (5, 25)];
        let (g, c, a) = (busy_ticks(&mut graphics), busy_ticks(&mut copy), busy_ticks(&mut any));
        assert_eq!((g, c, a), (20, 20, 30));
        assert_eq!(g + c - a, 10, "copy ran 10 ticks under graphics work");
        assert_eq!(busy_ticks(&mut []), 0);
    }

    #[test]
    fn indirect_tripwires_count_refusals_and_shapes_then_reset() {
        let _ = take_indirect_tripwires();
        note_execute_indirect(1, false);
        note_execute_indirect(7, true);
        note_execute_indirect(3, false);
        note_indirect_drop(IndirectDrop::CountedDispatch, 7);
        note_indirect_drop(IndirectDrop::CountMissing, 2);
        note_indirect_drop(IndirectDrop::CountMissing, 2);
        let mut words = [0u32; vesuvite_gpu_abi::INDIRECT_BUDGET_WORDS];
        words[0] = vesuvite_gpu_abi::INDIRECT_BUDGET;
        words[6] = 9;
        note_budget_words(&words);
        let t = take_indirect_tripwires();
        assert_eq!((t.counted, t.max_gt1, t.max_peak), (1, 2, 7));
        assert_eq!((t.dropped_counted_dispatch, t.dropped_count_missing), (1, 2));
        assert_eq!((t.budget_lists, t.budget_exhausted, t.records), (1, 1, 9));
        assert!(t.tripped());
        assert_eq!(take_indirect_tripwires(), vesuvite_gpu_abi::IndirectTripwires::ZERO);
    }

    #[test]
    fn parse_gpu_profile_env_disabled_and_invalid() {
        assert_eq!(parse_gpu_profile_env(None), None);
        assert_eq!(parse_gpu_profile_env(Some("")), None);
        assert_eq!(parse_gpu_profile_env(Some("   ")), None);
        assert_eq!(parse_gpu_profile_env(Some("0")), None);
        assert_eq!(parse_gpu_profile_env(Some(" 0 ")), None);
        assert_eq!(parse_gpu_profile_env(Some("false")), None);
        assert_eq!(parse_gpu_profile_env(Some("FALSE")), None);
        assert_eq!(parse_gpu_profile_env(Some("off")), None);
        assert_eq!(parse_gpu_profile_env(Some("no")), None);
        assert_eq!(parse_gpu_profile_env(Some("invalid")), None);
        assert_eq!(parse_gpu_profile_env(Some("cmdbuf:0")), None);
        assert_eq!(parse_gpu_profile_env(Some("cmdbuf:abc")), None);
        assert_eq!(parse_gpu_profile_env(Some("other:50")), None);
    }

    #[test]
    fn parse_gpu_profile_env_full_and_cmdbuf_modes() {
        let full_default = Some(GpuProfileConfig {
            mode: GpuProfileMode::Full,
            targets: [40, 140],
        });
        assert_eq!(parse_gpu_profile_env(Some("1")), full_default);
        assert_eq!(parse_gpu_profile_env(Some(" 1 ")), full_default);
        assert_eq!(parse_gpu_profile_env(Some("true")), full_default);
        assert_eq!(parse_gpu_profile_env(Some("TRUE")), full_default);
        assert_eq!(parse_gpu_profile_env(Some("on")), full_default);
        assert_eq!(parse_gpu_profile_env(Some("ON")), full_default);
        assert_eq!(parse_gpu_profile_env(Some("full")), full_default);
        assert_eq!(parse_gpu_profile_env(Some("FULL")), full_default);
        assert_eq!(
            parse_gpu_profile_env(Some("80")),
            Some(GpuProfileConfig {
                mode: GpuProfileMode::Full,
                targets: [80, 200],
            })
        );
        assert_eq!(
            parse_gpu_profile_env(Some("full:70")),
            Some(GpuProfileConfig {
                mode: GpuProfileMode::Full,
                targets: [70, 190],
            })
        );

        let cmdbuf_default = Some(GpuProfileConfig {
            mode: GpuProfileMode::CmdBuf,
            targets: [40, 140],
        });
        assert_eq!(parse_gpu_profile_env(Some("cmdbuf")), cmdbuf_default);
        assert_eq!(parse_gpu_profile_env(Some("CMDBUF")), cmdbuf_default);
        assert_eq!(parse_gpu_profile_env(Some(" CmdBuf ")), cmdbuf_default);
        assert_eq!(parse_gpu_profile_env(Some("cmd")), cmdbuf_default);
        assert_eq!(parse_gpu_profile_env(Some("CMD")), cmdbuf_default);
        assert_eq!(
            parse_gpu_profile_env(Some("cmdbuf:60")),
            Some(GpuProfileConfig {
                mode: GpuProfileMode::CmdBuf,
                targets: [60, 180],
            })
        );
        assert_eq!(
            parse_gpu_profile_env(Some("CMD:75")),
            Some(GpuProfileConfig {
                mode: GpuProfileMode::CmdBuf,
                targets: [75, 195],
            })
        );
        assert_eq!(GpuProfileMode::Full.as_str(), "full");
        assert_eq!(GpuProfileMode::CmdBuf.as_str(), "cmdbuf");
    }

    static VEPROF_TEST_LOCK: Mutex<()> = Mutex::new(());

    struct VeprofResetGuard;

    impl Drop for VeprofResetGuard {
        fn drop(&mut self) {
            set_veprof_enabled(false);
        }
    }

    #[test]
    fn veprof_disabled_records_nothing_into_cumulative_snapshots() {
        let _lock = VEPROF_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let _guard = VeprofResetGuard;
        set_veprof_enabled(false);
        assert!(!veprof_enabled());

        let before_barriers = snapshot_barriers_cumulative();

        let mem = [vk::MemoryBarrier2::default()];
        let dep = vk::DependencyInfo::default().memory_barriers(&mem);
        note_barrier(BarrierSite::Enhanced, vk::CommandBuffer::from_raw(1), &dep);

        assert_eq!(snapshot_barriers_cumulative(), before_barriers);
    }

    #[test]
    fn veprof_cumulative_barriers_survive_window_reset() {
        let _lock = VEPROF_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let _guard = VeprofResetGuard;
        set_veprof_enabled(true);
        assert!(veprof_enabled());

        let find_site = |snaps: &[BarrierSiteSnapshot], name: &str| {
            snaps.iter().copied().find(|s| s.name == name)
        };
        let before_barriers = snapshot_barriers_cumulative();
        let before_init = find_site(&before_barriers, "InitImages");
        let before_drain = find_site(&before_barriers, "Set0Drain");
        let before_clamp = find_site(&before_barriers, "ClampPre");

        let cb = vk::CommandBuffer::from_raw(0xBEEF);
        let img = [vk::ImageMemoryBarrier2::default()
            .old_layout(vk::ImageLayout::UNDEFINED)
            .new_layout(vk::ImageLayout::GENERAL)];
        let dep_img = vk::DependencyInfo::default().image_memory_barriers(&img);
        let buf = [vk::BufferMemoryBarrier2::default()];
        let dep_buf = vk::DependencyInfo::default().buffer_memory_barriers(&buf);
        let mem = [vk::MemoryBarrier2::default()];
        let dep_mem = vk::DependencyInfo::default().memory_barriers(&mem);

        note_cmd_begin();
        note_pass_end(cb);
        note_barrier(BarrierSite::InitImages, cb, &dep_img);
        note_barrier(BarrierSite::Set0Drain, cb, &dep_buf);
        inc_draws();
        note_barrier(BarrierSite::ClampPre, cb, &dep_mem);

        let bar_line = BARRIERS.take_line(60, 1.0);
        assert!(bar_line.contains("InitImages="), "{bar_line}");
        assert!(BARRIERS.take_line(120, 1.0).contains("total=0.0"));

        let after_barriers = snapshot_barriers_cumulative();
        assert!(after_barriers.iter().all(|s| s.calls > 0));
        let after_init = find_site(&after_barriers, "InitImages").expect("InitImages recorded");
        assert_eq!(after_init.calls - before_init.map_or(0, |s| s.calls), 1);
        assert_eq!(after_init.ended_pass - before_init.map_or(0, |s| s.ended_pass), 1);
        assert_eq!(after_init.img - before_init.map_or(0, |s| s.img), 1);
        assert_eq!(after_init.lay - before_init.map_or(0, |s| s.lay), 1);

        let after_drain = find_site(&after_barriers, "Set0Drain").expect("Set0Drain recorded");
        assert_eq!(after_drain.calls - before_drain.map_or(0, |s| s.calls), 1);
        assert_eq!(after_drain.back_to_back - before_drain.map_or(0, |s| s.back_to_back), 1);
        assert_eq!(after_drain.buf - before_drain.map_or(0, |s| s.buf), 1);

        let after_clamp = find_site(&after_barriers, "ClampPre").expect("ClampPre recorded");
        assert_eq!(after_clamp.calls - before_clamp.map_or(0, |s| s.calls), 1);
        assert_eq!(after_clamp.mem - before_clamp.map_or(0, |s| s.mem), 1);
        assert_eq!(after_clamp.back_to_back - before_clamp.map_or(0, |s| s.back_to_back), 0);
    }

    #[test]
    fn ended_pass_requires_matching_cb_and_only_counts_once() {
        let _lock = VEPROF_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let _guard = VeprofResetGuard;
        set_veprof_enabled(true);

        let ended_for = |site: &str| {
            snapshot_barriers_cumulative()
                .into_iter()
                .find(|s| s.name == site)
                .map_or(0, |s| s.ended_pass)
        };
        let cb_a = vk::CommandBuffer::from_raw(0xA001);
        let cb_b = vk::CommandBuffer::from_raw(0xB002);
        let mem = [vk::MemoryBarrier2::default()];
        let dep = vk::DependencyInfo::default().memory_barriers(&mem);

        note_cmd_begin();
        let before = ended_for("Enhanced");
        note_barrier(BarrierSite::Enhanced, cb_a, &dep);
        assert_eq!(ended_for("Enhanced"), before, "barrier without note_pass_end does not set ended_pass");

        note_pass_end(cb_a);
        note_barrier(BarrierSite::Enhanced, cb_b, &dep);
        assert_eq!(ended_for("Enhanced"), before, "note_pass_end(cb_a) must not leak onto cb_b");

        note_pass_end(cb_a);
        note_barrier(BarrierSite::Enhanced, cb_a, &dep);
        assert_eq!(ended_for("Enhanced"), before + 1, "matching cb records ended_pass once");
        note_barrier(BarrierSite::Enhanced, cb_a, &dep);
        assert_eq!(ended_for("Enhanced"), before + 1, "subsequent barrier on cb_a does not reuse ended_pass");
    }
}
