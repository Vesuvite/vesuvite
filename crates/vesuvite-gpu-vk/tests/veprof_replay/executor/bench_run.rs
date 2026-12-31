use std::time::{Instant, SystemTime};

use super::work_done::Counted;
use super::*;

/// One and a third times the 72 MiB L2 of an RTX 4090, read and written once each.
const FLUSH_BYTES: u64 = 96 << 20;
/// Copies this long before a case raise an idle GPU to its load clocks.
const SPIN_UP: Duration = Duration::from_millis(200);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BenchSchedule {
    pub warmup: usize,
    pub iters: usize,
    pub cold_l2: bool,
    /// Video memory taken ahead of the work's own, in MiB: another number gives its images another place.
    pub ahead_mib: u64,
}

/// Video memory that nobody uses, held while something is timed. The game's first large block is its descriptor buffer; without one the first images of a process can lie badly for the L2 (docs/engineering-lessons.md, 8).
pub struct HeldAhead<'d>(#[expect(dead_code, reason = "held for its memory")] Scope<'d>);

pub fn hold_ahead(dev: &TargetDevice, mib: u64) -> Result<HeldAhead<'_>, String> {
    let mut scope = Scope::device_local(dev);
    scope.take_ahead(mib)?;
    Ok(HeldAhead(scope))
}

/// What one untimed run did: shader invocations, or what [`Counted`] says in the game's form. Zero pixel invocations mean the pixel shader was never timed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StageInvocations {
    pub counted: Counted,
    /// Of a mesh program: the triangles it hands to clipping, unless the device counts its invocations.
    pub first_stage: u64,
    pub pixel: Option<u64>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BenchTimings {
    pub warm: Vec<Duration>,
    pub cold_l2: Option<Vec<Duration>>,
    pub invocations: StageInvocations,
    pub loop_report_zero: bool,
    pub faults_zero: bool,
    pub picks: Vec<Picks>,
    pub window: Window,
}

/// From before the first timed run to behind the last: the wall clock, and how long the driver's analysis threads ran in it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Window {
    pub from: SystemTime,
    pub to: SystemTime,
    /// `None` where the process has no such thread.
    pub analysis: Option<Duration>,
}

/// The driver's threads named `[vk..] Analysis` of this process: the time on a core of all of them so far.
pub fn analysis_time() -> Result<Option<Duration>, String> {
    let list = std::fs::read_dir("/proc/self/task").map_err(|e| format!("/proc/self/task: {e}"))?;
    let mut ran = None;
    for task in list {
        let task = task.map_err(|e| format!("/proc/self/task: {e}"))?.path();
        // A thread may end between the listing and the reading.
        let Ok(name) = std::fs::read_to_string(task.join("comm")) else { continue };
        if !(name.starts_with("[vk") && name.trim_end().ends_with("Analysis")) {
            continue;
        }
        let Ok(stat) = std::fs::read_to_string(task.join("schedstat")) else { continue };
        let on_core = stat.split(' ').next().and_then(|n| n.parse().ok()).ok_or_else(|| format!("{}: schedstat says {stat:?}", task.display()))?;
        ran = Some(ran.unwrap_or_default() + Duration::from_nanos(on_core));
    }
    Ok(ran)
}

/// Copies incompressible bytes through the L2 so that nothing else stays in it.
pub struct L2Flusher<'d> {
    scope: Scope<'d>,
    fence: vk::Fence,
    src: HostBuf,
    dst: HostBuf,
}

impl<'d> L2Flusher<'d> {
    pub fn new(dev: &'d TargetDevice) -> Result<Self, String> {
        let mut scope = Scope::device_local(dev);
        let src = scope.buffer(FLUSH_BYTES, vk::BufferUsageFlags::TRANSFER_SRC)?;
        let dst = scope.buffer(FLUSH_BYTES, vk::BufferUsageFlags::TRANSFER_DST)?;
        let mut x = 0x9e37_79b9_7f4a_7c15u64;
        let noise = |_| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x.to_le_bytes()
        };
        let bytes: Vec<u8> = (0..FLUSH_BYTES / 8).flat_map(noise).collect();
        src.write(0, &bytes)?;
        let fence = scope.fence()?;
        Ok(Self { scope, fence, src, dst })
    }

    fn record(&self, cmd: vk::CommandBuffer) {
        let region = [vk::BufferCopy::default().size(FLUSH_BYTES)];
        unsafe { self.scope.d().cmd_copy_buffer(cmd, self.src.buffer, self.dst.buffer, &region) };
        full_barrier(self.scope.d(), cmd);
    }

    pub(super) fn spin_up(&mut self) -> Result<(), String> {
        let started = Instant::now();
        let (d, src, dst) = (self.scope.d(), self.src.buffer, self.dst.buffer);
        while started.elapsed() < SPIN_UP {
            self.scope.submit(self.fence, |cmd| {
                for _ in 0..16 {
                    unsafe { d.cmd_copy_buffer(cmd, src, dst, &[vk::BufferCopy::default().size(FLUSH_BYTES)]) };
                    full_barrier(d, cmd);
                }
                Ok(())
            })?;
        }
        Ok(())
    }
}

pub(super) fn full_barrier(d: &ash::Device, cmd: vk::CommandBuffer) {
    let all = [vk::MemoryBarrier2::default()
        .src_stage_mask(ALL)
        .src_access_mask(SHADER_RW)
        .dst_stage_mask(ALL)
        .dst_access_mask(SHADER_RW)];
    unsafe { d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&all)) };
}

/// The captured contents of everything the work writes, so that no iteration starts from the last one's results.
pub(super) struct Written {
    buffers: Vec<(HostBuf, HostBuf, u64)>,
    textures: Vec<usize>,
    /// The depth and stencil the draw starts from: what the run brings, else what the draw reads of its own target; without either the target is cleared.
    depth: Option<HostBuf>,
}

impl Written {
    pub(super) fn new(scope: &mut Scope<'_>, run: &PlanRun<'_, '_>, depth: Option<&[u8]>) -> Result<Self, String> {
        let mut written = Self { buffers: Vec::new(), textures: Vec::new(), depth: None };
        if let Some(bytes) = depth.or(run.plan.own_depth.as_deref()) {
            let pristine = scope.buffer(bytes.len() as u64, vk::BufferUsageFlags::TRANSFER_SRC)?;
            pristine.write(0, bytes)?;
            written.depth = Some(pristine);
        }
        for spec in &run.plan.observable_outputs {
            match spec.kind {
                ObservableOutputKind::Buffer { buf_idx } => {
                    let bytes = &run.plan.buffers[buf_idx].bytes;
                    let pristine = scope.buffer(bytes.len() as u64, vk::BufferUsageFlags::TRANSFER_SRC)?;
                    pristine.write(0, bytes)?;
                    written.buffers.push((pristine, run.bufs[buf_idx], bytes.len() as u64));
                }
                ObservableOutputKind::StorageImage { tex_idx } => written.textures.push(tex_idx),
                ObservableOutputKind::ColorAttachment { .. } | ObservableOutputKind::DepthAttachment { .. } => {}
            }
        }
        Ok(written)
    }

    pub(super) fn record_restore(&self, cmd: vk::CommandBuffer, run: &PlanRun<'_, '_>) {
        let d = &run.dev.device;
        full_barrier(d, cmd);
        unsafe {
            for (pristine, live, len) in &self.buffers {
                d.cmd_copy_buffer(cmd, pristine.buffer, live.buffer, &[vk::BufferCopy::default().size(*len)]);
            }
            for &i in &self.textures {
                let (staging, layout) = &run.staging_regions[i];
                d.cmd_copy_buffer_to_image(cmd, staging.buffer, run.textures[i].image, vk::ImageLayout::GENERAL, &layout.regions);
            }
        }
        if run.graphics {
            run.record_clear(cmd);
        }
        if let (Some(pristine), Some(depth)) = (&self.depth, &run.depth) {
            let copy = (vk::ImageLayout::TRANSFER_DST_OPTIMAL, TRANSFER_W);
            let bound = (attachment_layout(depth), ATTACH);
            let regions: Vec<_> = attachment_regions(depth).into_iter().map(|r| r.0).collect();
            let turn = |from: (vk::ImageLayout, _), to: (vk::ImageLayout, _)| {
                let barrier = [image_barrier(&depth.image, from.0, to.0, from.1, to.1)];
                unsafe { d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().image_memory_barriers(&barrier)) };
            };
            turn(bound, copy);
            unsafe { d.cmd_copy_buffer_to_image(cmd, pristine.buffer, depth.image.image, copy.0, &regions) };
            turn(copy, bound);
        }
        full_barrier(d, cmd);
    }
}

pub(super) fn count_invocations(
    scope: &mut Scope<'_>,
    fence: vk::Fence,
    run: &PlanRun<'_, '_>,
    written: &Written,
) -> Result<StageInvocations, String> {
    let (dev, d) = (scope.dev, scope.d());
    match Counted::on(dev, run.plan) {
        Counted::Invocations => {}
        Counted::Workgroups => return Ok(StageInvocations { counted: Counted::Workgroups, first_stage: work_done::workgroups(run.plan)?, pixel: None }),
        Counted::Samples => {
            let pool = work_done::sample_query(scope)?;
            scope.submit(fence, |cmd| {
                written.record_restore(cmd, run);
                run.record_bind(cmd);
                unsafe {
                    d.cmd_reset_query_pool(cmd, pool, 0, 1);
                    d.cmd_begin_query(cmd, pool, 0, work_done::EXACT);
                }
                run.record_work(cmd)?;
                unsafe { d.cmd_end_query(cmd, pool, 0) };
                Ok(())
            })?;
            return Ok(StageInvocations { counted: Counted::Samples, first_stage: work_done::read_one(d, pool)?, pixel: None });
        }
    }
    let mesh = run.plan.stage_combo.roles().contains(&StageRole::Mesh);
    if !dev.pipeline_statistics_query {
        return Err(format!("{} cannot count shader invocations, so nothing proves what was timed", dev.label()));
    }
    let first = match run.plan.stage_combo {
        StageCombo::Compute => vk::QueryPipelineStatisticFlags::COMPUTE_SHADER_INVOCATIONS,
        _ if mesh && dev.mesh_shader_queries => vk::QueryPipelineStatisticFlags::MESH_SHADER_INVOCATIONS_EXT,
        // Without those queries the triangles that reach clipping show that the mesh program ran.
        _ if mesh => vk::QueryPipelineStatisticFlags::CLIPPING_INVOCATIONS,
        _ => vk::QueryPipelineStatisticFlags::VERTEX_SHADER_INVOCATIONS,
    };
    let pixel = vk::QueryPipelineStatisticFlags::FRAGMENT_SHADER_INVOCATIONS;
    let has_pixel = run.plan.stage_combo.roles().contains(&StageRole::Pixel);
    let mut pools = Vec::new();
    for counter in std::iter::once(first).chain(has_pixel.then_some(pixel)) {
        let info = vk::QueryPoolCreateInfo::default()
            .query_type(vk::QueryType::PIPELINE_STATISTICS)
            .query_count(1)
            .pipeline_statistics(counter);
        let pool = unsafe { d.create_query_pool(&info, None) }.map_err(|e| format!("statistics query pool: {e:?}"))?;
        scope.owned.query_pools.push(pool);
        pools.push(pool);
    }
    let mut counts = Vec::new();
    for &pool in &pools {
        scope.submit(fence, |cmd| {
            written.record_restore(cmd, run);
            run.record_bind(cmd);
            unsafe {
                d.cmd_reset_query_pool(cmd, pool, 0, 1);
                d.cmd_begin_query(cmd, pool, 0, vk::QueryControlFlags::empty());
            }
            run.record_work(cmd)?;
            unsafe { d.cmd_end_query(cmd, pool, 0) };
            Ok(())
        })?;
        let mut count = [0u64];
        unsafe { d.get_query_pool_results(pool, 0, &mut count, vk::QueryResultFlags::TYPE_64) }
            .map_err(|e| format!("statistics query: {e:?}"))?;
        counts.push(count[0]);
    }
    Ok(StageInvocations { counted: Counted::Invocations, first_stage: counts[0], pixel: counts.get(1).copied() })
}

/// Times only the plan's dispatch or render pass; restoring its inputs and flushing the L2 happen before the first timestamp.
pub fn bench_plan(
    flusher: &mut L2Flusher<'_>,
    plan: &ReplayPlan,
    bundle: &PipelineBundle<'_>,
    depth: Option<&[u8]>,
    schedule: BenchSchedule,
) -> Result<BenchTimings, String> {
    bench_plan_reporting(flusher, plan, bundle, depth, schedule, ReportMemory::AsOthers)
}

/// [`bench_plan`] with the report buffer in `report`.
pub fn bench_plan_reporting(
    flusher: &mut L2Flusher<'_>,
    plan: &ReplayPlan,
    bundle: &PipelineBundle<'_>,
    depth: Option<&[u8]>,
    schedule: BenchSchedule,
    report: ReportMemory,
) -> Result<BenchTimings, String> {
    let dev = flusher.scope.dev;
    let mut scope = Scope::device_local(dev);
    scope.report_memory = report;
    if dev.binding() != Binding::Sets {
        scope.image_rule = ImageRule::Backend;
    }
    scope.take_ahead(schedule.ahead_mib)?;
    let d = scope.d();
    let run = PlanRun::prepare(&mut scope, plan, bundle)?;
    let written = Written::new(&mut scope, &run, depth)?;
    let fence = scope.fence()?;
    let timer = GpuTimer::new(&mut scope).ok_or("the device cannot time its work")?;
    scope.submit(fence, |cmd| {
        run.record_upload(cmd);
        Ok(())
    })?;
    let invocations = count_invocations(&mut scope, fence, &run, &written)?;
    flusher.spin_up()?;
    let (from, before) = (SystemTime::now(), analysis_time()?);
    let mut series = |flush: bool| -> Result<Vec<Duration>, String> {
        let mut spans = Vec::with_capacity(schedule.warmup + schedule.iters);
        for _ in 0..schedule.warmup + schedule.iters {
            scope.submit(fence, |cmd| {
                written.record_restore(cmd, &run);
                if flush {
                    flusher.record(cmd);
                }
                run.record_bind(cmd);
                unsafe {
                    d.cmd_reset_query_pool(cmd, timer.pool, 0, 2);
                    d.cmd_write_timestamp2(cmd, ALL, timer.pool, 0);
                }
                run.record_work(cmd)?;
                unsafe { d.cmd_write_timestamp2(cmd, ALL, timer.pool, 1) };
                Ok(())
            })?;
            spans.push(timer.read(d).ok_or("a timestamp pair is unreadable")?);
        }
        Ok(spans.split_off(schedule.warmup))
    };
    let warm = series(false)?;
    let cold_l2 = if schedule.cold_l2 { Some(series(true)?) } else { None };
    let (to, after) = (SystemTime::now(), analysis_time()?);
    let window = Window { from, to, analysis: after.map(|a| a.saturating_sub(before.unwrap_or_default())) };
    let zero = |b: &HostBuf, len: u64| b.read(0, len).map(|v| v.iter().all(|&b| b == 0));
    Ok(BenchTimings {
        warm,
        cold_l2,
        invocations,
        loop_report_zero: zero(&run.loop_report, REPLAY_LOOP_REPORT_BYTES)?,
        faults_zero: zero(&run.faults, REPLAY_FAULTS_BYTES)?,
        picks: run_once::picks(&run.loop_report)?,
        window,
    })
}

/// Packs the depth and stencil planes a capture saved as the plan's depth target takes them: each plane 16-byte aligned, its layers in order.
pub fn pack_depth(plan: &ReplayPlan, planes: &[Vec<u8>]) -> Result<Vec<u8>, String> {
    pack_planes(plan.depth_attachment.as_ref().ok_or("the draw has no depth target")?, planes)
}

/// `pack_depth` for the target `att`.
pub fn pack_planes(att: &AttachmentPlan, planes: &[Vec<u8>]) -> Result<Vec<u8>, String> {
    let aspects = attachment_copy_aspects(vk::Format::from_raw(att.vk_format_raw))?;
    let texels = u64::from(att.width) * u64::from(att.height) * u64::from(att.layers);
    let mut out = Vec::new();
    for (i, aspect) in aspects.iter().enumerate() {
        let need = texels * aspect.texel_bytes;
        let have = planes.get(i).map_or(0, |p| p.len() as u64);
        if have != need {
            return Err(format!("plane {i} holds {have} bytes, the target takes {need}"));
        }
        out.resize(out.len().next_multiple_of(16), 0);
        out.extend_from_slice(&planes[i]);
    }
    Ok(out)
}

/// A depth target nothing of a draw passes: the near end for its compare, opposite to what it is cleared to.
pub fn hiding_depth(plan: &ReplayPlan) -> Result<Vec<u8>, String> {
    let att = plan.depth_attachment.as_ref().ok_or("the draw has no depth target")?;
    let near = match att.clear_depth {
        0.0 => 1.0f32,
        1.0 => 0.0,
        other => return Err(format!("a target cleared to {other} has no near end")),
    };
    let floats = [vk::Format::D32_SFLOAT, vk::Format::D32_SFLOAT_S8_UINT].contains(&vk::Format::from_raw(att.vk_format_raw));
    let texels = att.width as usize * att.height as usize * att.layers as usize;
    let plane = |aspect: &AspectCopy| match (aspect.aspect, aspect.texel_bytes) {
        (vk::ImageAspectFlags::DEPTH, 4) if floats => Ok(near.to_le_bytes().repeat(texels)),
        (vk::ImageAspectFlags::STENCIL, 1) => Ok(vec![att.clear_stencil as u8; texels]),
        other => Err(format!("no way to fill plane {other:?}")),
    };
    let planes = attachment_copy_aspects(vk::Format::from_raw(att.vk_format_raw))?.iter().map(plane).collect::<Result<Vec<_>, _>>()?;
    pack_depth(plan, &planes)
}

/// Names a lock file several benches share: held from here on, so that only one of them is on the GPU.
const ENV_GPU_LOCK: &str = "VSV_VEPROF_GPU_LOCK";
/// Shares that lock with other runs that compare outputs; the times of such a run mean nothing.
const ENV_GPU_LOCK_SHARED: &str = "VSV_VEPROF_GPU_LOCK_SHARED";

/// Waits for the shared GPU lock and holds it while the file lives; `None` where no lock is named.
pub fn gpu_lock() -> Result<Option<std::fs::File>, String> {
    let Some(path) = std::env::var_os(ENV_GPU_LOCK) else { return Ok(None) };
    let file = std::fs::File::open(&path).map_err(|e| format!("{ENV_GPU_LOCK} {path:?}: {e}"))?;
    let shared = crate::env_flag(ENV_GPU_LOCK_SHARED);
    if shared { file.lock_shared() } else { file.lock() }.map_err(|e| format!("{ENV_GPU_LOCK} {path:?}: {e}"))?;
    Ok(Some(file))
}

/// The plan's warm times under each way of making its images, one iteration of each in turn; an error where one changes an output.
pub fn bench_image_rules(
    flusher: &mut L2Flusher<'_>,
    plan: &ReplayPlan,
    bundle: &PipelineBundle<'_>,
    schedule: BenchSchedule,
) -> Result<Vec<(ImageRule, Vec<Duration>)>, String> {
    const RULES: [ImageRule; 4] = [ImageRule::Backend, ImageRule::Backend, ImageRule::Plain, ImageRule::Dedicated];
    let dev = flusher.scope.dev;
    let mut wanted = None;
    for rule in RULES {
        let out = run_once::run_plan_with(dev, plan, bundle, rule)?;
        let first = wanted.get_or_insert_with(|| out.output_blake3.clone());
        if *first != out.output_blake3 {
            return Err(format!("{rule:?} images change the output: {}, not {first}", out.output_blake3));
        }
    }
    let mut scope = Scope::device_local(dev);
    let d = scope.d();
    let mut runs = Vec::new();
    for rule in RULES {
        scope.image_rule = rule;
        let run = PlanRun::prepare(&mut scope, plan, bundle)?;
        let written = Written::new(&mut scope, &run, None)?;
        runs.push((run, written, Vec::with_capacity(schedule.warmup + schedule.iters)));
    }
    let fence = scope.fence()?;
    let timer = GpuTimer::new(&mut scope).ok_or("the device cannot time its work")?;
    for (run, ..) in &runs {
        scope.submit(fence, |cmd| {
            run.record_upload(cmd);
            Ok(())
        })?;
    }
    flusher.spin_up()?;
    for _ in 0..schedule.warmup + schedule.iters {
        for (run, written, spans) in &mut runs {
            scope.submit(fence, |cmd| {
                written.record_restore(cmd, run);
                run.record_bind(cmd);
                unsafe {
                    d.cmd_reset_query_pool(cmd, timer.pool, 0, 2);
                    d.cmd_write_timestamp2(cmd, ALL, timer.pool, 0);
                }
                run.record_work(cmd)?;
                unsafe { d.cmd_write_timestamp2(cmd, ALL, timer.pool, 1) };
                Ok(())
            })?;
            spans.push(timer.read(d).ok_or("a timestamp pair is unreadable")?);
        }
    }
    Ok(RULES.into_iter().zip(runs).map(|(rule, (_, _, mut spans))| (rule, spans.split_off(schedule.warmup))).collect())
}

/// The same plan prepared `copies` times before anything else takes video memory, then each copy's warm times in shuffled rounds.
pub fn bench_allocation_order(
    dev: &TargetDevice,
    plan: &ReplayPlan,
    bundle: &PipelineBundle<'_>,
    schedule: BenchSchedule,
    copies: usize,
) -> Result<Vec<Vec<Duration>>, String> {
    let mut scope = Scope::device_local(dev);
    let d = scope.d();
    scope.image_rule = ImageRule::Backend;
    let mut runs = Vec::new();
    for _ in 0..copies {
        let run = PlanRun::prepare(&mut scope, plan, bundle)?;
        let written = Written::new(&mut scope, &run, None)?;
        runs.push((run, written, Vec::with_capacity(schedule.iters)));
    }
    let fence = scope.fence()?;
    let timer = GpuTimer::new(&mut scope).ok_or("the device cannot time its work")?;
    for (run, ..) in &runs {
        scope.submit(fence, |cmd| {
            run.record_upload(cmd);
            Ok(())
        })?;
    }
    L2Flusher::new(dev)?.spin_up()?;
    for round in 0..schedule.warmup + schedule.iters {
        for i in image_settings::placement::shuffled(copies, round as u64) {
            let (run, written, spans) = &mut runs[i];
            scope.submit(fence, |cmd| {
                written.record_restore(cmd, run);
                run.record_bind(cmd);
                unsafe {
                    d.cmd_reset_query_pool(cmd, timer.pool, 0, 2);
                    d.cmd_write_timestamp2(cmd, ALL, timer.pool, 0);
                }
                run.record_work(cmd)?;
                unsafe { d.cmd_write_timestamp2(cmd, ALL, timer.pool, 1) };
                Ok(())
            })?;
            let span = timer.read(d).ok_or("a timestamp pair is unreadable")?;
            if round >= schedule.warmup {
                spans.push(span);
            }
        }
    }
    Ok(runs.into_iter().map(|(_, _, spans)| spans).collect())
}

/// The mesh stage of a mesh+pixel plan, with the same inputs and render area.
pub fn mesh_only_plan(mut plan: ReplayPlan) -> Result<ReplayPlan, String> {
    if plan.stage_combo != StageCombo::MeshPixel {
        return Err(format!("a {} pipeline has no mesh and pixel stages to split", plan.stage_combo.as_str()));
    }
    plan.stage_combo = StageCombo::MeshOnly;
    plan.stages.retain(|s| s.role != StageRole::Pixel);
    plan.stage_waves.remove(&StageRole::Pixel);
    plan.static_samplers_ps.clear();
    Ok(plan)
}

/// Whether the work's pipeline is linked from libraries: draws bound as in the game are, as the engine makes them. `VSV_VEPROF_DRAWS=whole` builds them whole and says so.
pub fn draws_linked(dev: &TargetDevice, plan: &ReplayPlan) -> Result<bool, String> {
    if dev.binding() == Binding::Sets || plan.stage_combo == StageCombo::Compute {
        return Ok(false);
    }
    if let Some(game) = &dev.game {
        if std::env::var_os("VSV_VEPROF_DRAWS").is_some() {
            return Err("VSV_VEPROF_DRAWS belongs to the old form: the engine makes its draws as it does".into());
        }
        return Ok(game.form().linked);
    }
    match std::env::var("VSV_VEPROF_DRAWS").as_deref() {
        Err(_) | Ok("linked") => Ok(true),
        Ok("whole") => {
            eprintln!("WARNING: the draw's pipeline is built whole, not linked as in the game: its mesh program leaves out what the pixel program does not read, so its times are not the game's");
            Ok(false)
        }
        Ok(other) => Err(format!("VSV_VEPROF_DRAWS is linked or whole, got {other:?}")),
    }
}

pub fn build_bench_pipeline<'d>(
    dev: &'d TargetDevice,
    plan: &ReplayPlan,
    rasterizer_discard: bool,
) -> Result<Box<PipelineBundle<'d>>, String> {
    let flags = vk::PipelineCreateFlags::empty();
    let linked = !rasterizer_discard && draws_linked(dev, plan)?;
    match dev.with_persistent_cache(|cache| build_pipeline(dev, plan, cache, flags, None, rasterizer_discard, linked))? {
        PipelineCreation::Created(bundle) => Ok(bundle),
        PipelineCreation::CompileRequired => Err("pipeline creation reported compile-required without being asked to".into()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::veprof_replay::executor::tests::plan;

    #[test]
    fn only_the_drivers_analysis_threads_count_and_their_time_grows() {
        assert_eq!(analysis_time(), Ok(None));
        let (tell, told) = std::sync::mpsc::channel::<()>();
        let (ready, is_ready) = std::sync::mpsc::channel();
        let thread = std::thread::Builder::new().name("[vkrt] Analysis".into()).spawn(move || {
            let begun = Instant::now();
            while begun.elapsed() < Duration::from_millis(20) {
                std::hint::spin_loop();
            }
            ready.send(()).unwrap();
            told.recv().unwrap_err();
        });
        is_ready.recv().unwrap();
        assert!(analysis_time().unwrap().unwrap() >= Duration::from_millis(1));
        drop(tell);
        thread.unwrap().join().unwrap();
    }

    #[test]
    fn mesh_only_plan_refuses_everything_but_mesh_pixel() {
        for combo in StageCombo::ALL.into_iter().filter(|&c| c != StageCombo::MeshPixel) {
            let err = mesh_only_plan(plan(combo, ReplayDispatch::Mesh { groups: [1; 3] }, Vec::new())).unwrap_err();
            assert!(err.contains(combo.as_str()), "{err}");
        }
    }

    #[test]
    fn mesh_only_plan_drops_the_pixel_stage_and_its_samplers() {
        let full = plan(StageCombo::MeshPixel, ReplayDispatch::Mesh { groups: [7, 1, 1] }, Vec::new());
        let mesh = mesh_only_plan(full.clone()).unwrap();
        assert_eq!(mesh.stage_combo, StageCombo::MeshOnly);
        assert!(mesh.stages.iter().all(|s| s.role == StageRole::Mesh));
        assert!(!mesh.stage_waves.contains_key(&StageRole::Pixel) && mesh.static_samplers_ps.is_empty());
        assert_eq!((mesh.dispatch, mesh.color_attachments), (full.dispatch, full.color_attachments));
    }
}
