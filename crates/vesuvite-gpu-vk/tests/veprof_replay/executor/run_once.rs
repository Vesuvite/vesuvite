use super::work_done::Counted;
use super::*;

pub fn run_plan_once(dev: &TargetDevice, plan: &ReplayPlan, bundle: &PipelineBundle<'_>) -> Result<RunOutput, String> {
    run_plan_with(dev, plan, bundle, ImageRule::Plain)
}

pub(super) fn run_plan_with(dev: &TargetDevice, plan: &ReplayPlan, bundle: &PipelineBundle<'_>, rule: ImageRule) -> Result<RunOutput, String> {
    run(dev, plan, bundle, rule, Start::default())
}

/// How a run begins and goes about its work; the default clears the depth target, or starts it from [`ReplayPlan::own_depth`], and issues the work as captured.
#[derive(Clone, Copy, Default)]
pub struct Start<'a> {
    /// The depth and stencil the draw starts from, as [`bench_run::pack_depth`] packs them.
    pub depth: Option<&'a [u8]>,
    /// One workgroup at a time; the pipeline must take a base ([`vk::PipelineCreateFlags::DISPATCH_BASE`]).
    pub groups_alone: bool,
    pub count: bool,
    pub report: ReportMemory,
    /// The work this many times in one render pass; 0 is once.
    pub times: u32,
}

pub fn run_plan_from(dev: &TargetDevice, plan: &ReplayPlan, bundle: &PipelineBundle<'_>, start: Start<'_>) -> Result<RunOutput, String> {
    run(dev, plan, bundle, ImageRule::Plain, start)
}

/// The entries of the pick check in the report buffer.
pub(super) fn picks(report: &HostBuf) -> Result<Vec<Picks>, String> {
    let from = u64::from(pick_report::AT) * 4;
    let bytes = report.read(from, REPLAY_REPORT_BYTES - from)?;
    let words = |entry: &[u8]| std::array::from_fn(|i| u32::from_le_bytes(entry[4 * i..4 * i + 4].try_into().expect("4 bytes")));
    let mut out = Vec::new();
    for (at, entry) in bytes.chunks_exact(4 * pick_report::WORDS as usize).enumerate().filter(|(_, e)| e.iter().any(|&b| b != 0)) {
        let words = words(entry);
        out.push(pick_report::read(at as u32, words).ok_or_else(|| format!("entry {at} of the pick check names no program: {words:08x?}"))?);
    }
    Ok(out)
}

/// Counts what the last stage of the plan shades; where pixels are counted, the triangles that reach clipping and those that leave it come first.
fn counter(scope: &mut Scope<'_>, plan: &ReplayPlan) -> Result<(vk::QueryPool, bool), String> {
    use vk::QueryPipelineStatisticFlags as Q;
    let (dev, roles) = (scope.dev, plan.stage_combo.roles());
    let mesh = roles.contains(&StageRole::Mesh);
    let what = match plan.stage_combo {
        StageCombo::Compute => Q::COMPUTE_SHADER_INVOCATIONS,
        _ if roles.contains(&StageRole::Pixel) => Q::CLIPPING_INVOCATIONS | Q::CLIPPING_PRIMITIVES | Q::FRAGMENT_SHADER_INVOCATIONS,
        _ if mesh && dev.mesh_shader_queries => Q::MESH_SHADER_INVOCATIONS_EXT,
        _ if mesh => Q::CLIPPING_INVOCATIONS,
        _ => Q::VERTEX_SHADER_INVOCATIONS,
    };
    if !dev.pipeline_statistics_query {
        return Err(format!("{} cannot count shader invocations, so an empty result would pass for an equal one", dev.label()));
    }
    let info = vk::QueryPoolCreateInfo::default().query_type(vk::QueryType::PIPELINE_STATISTICS).query_count(1).pipeline_statistics(what);
    let pool = unsafe { dev.device.create_query_pool(&info, None) }.map_err(|e| format!("statistics query pool: {e:?}"))?;
    scope.owned.query_pools.push(pool);
    Ok((pool, what.contains(Q::CLIPPING_PRIMITIVES)))
}

/// What counts the work of a run.
enum Counter {
    /// Shader invocations, with the triangles around clipping before them or without.
    Statistics(vk::QueryPool, bool),
    Samples(vk::QueryPool),
    Known(u64),
}

impl Counter {
    fn new(scope: &mut Scope<'_>, plan: &ReplayPlan) -> Result<Self, String> {
        Ok(match Counted::on(scope.dev, plan) {
            Counted::Invocations => {
                let (pool, clipping) = counter(scope, plan)?;
                Self::Statistics(pool, clipping)
            }
            Counted::Samples => Self::Samples(work_done::sample_query(scope)?),
            Counted::Workgroups => Self::Known(work_done::workgroups(plan)?),
        })
    }

    fn query(&self) -> Option<(vk::QueryPool, vk::QueryControlFlags)> {
        match *self {
            Self::Statistics(pool, _) => Some((pool, vk::QueryControlFlags::empty())),
            Self::Samples(pool) => Some((pool, work_done::EXACT)),
            Self::Known(_) => None,
        }
    }
}

fn run(dev: &TargetDevice, plan: &ReplayPlan, bundle: &PipelineBundle<'_>, rule: ImageRule, start: Start<'_>) -> Result<RunOutput, String> {
    if start.groups_alone && dev.game.is_some() {
        return Err("one workgroup at a time is not to be had in the game's form: its programs take no base".into());
    }
    // Images lie as the engine lays them wherever the rest is the engine's.
    let rule = if dev.game.is_some() { ImageRule::Backend } else { rule };
    let mut scope = Scope::new(dev);
    scope.image_rule = rule;
    scope.report_memory = start.report;
    let d = scope.d();
    let mut run = PlanRun::prepare(&mut scope, plan, bundle)?;
    run.times = start.times.max(1);
    let from_depth = start.depth.or(plan.own_depth.as_deref()).map(|depth| bench_run::Written::new(&mut scope, &run, Some(depth))).transpose()?;
    let counter = start.count.then(|| Counter::new(&mut scope, plan)).transpose()?;
    let fence = scope.fence()?;
    let timer = if run.graphics { None } else { GpuTimer::new(&mut scope) };
    let att_runs: Vec<&AttachmentRun> = run.attachments().collect();
    let copy = vk::PipelineStageFlags2::COPY;
    let transfer_r = (copy, vk::AccessFlags2::TRANSFER_READ);
    scope.submit(fence, |cmd| {
        unsafe {
            run.record_upload(cmd);
            if run.graphics {
                match &from_depth {
                    Some(from) => from.record_restore(cmd, &run),
                    None => run.record_clear(cmd),
                }
                let to_src: Vec<_> = att_runs
                    .iter()
                    .map(|a| image_barrier(&a.image, attachment_layout(a), vk::ImageLayout::TRANSFER_SRC_OPTIMAL, ATTACH, transfer_r))
                    .collect();
                d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().image_memory_barriers(&to_src));
                for &(_, base_rb, j, is_depth, att_idx) in &run.baselines {
                    let att = if is_depth { run.depth.as_ref() } else { run.colors[att_idx].as_ref() }.expect("attachment checked above");
                    let (r, _) = attachment_regions(att)[j];
                    d.cmd_copy_image_to_buffer(cmd, att.image.image, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, base_rb.buffer, &[r]);
                }
                let back: Vec<_> = att_runs
                    .iter()
                    .map(|a| image_barrier(&a.image, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, attachment_layout(a), transfer_r, ATTACH))
                    .collect();
                d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().image_memory_barriers(&back));
            }

            run.record_bind(cmd);
            if let Some(t) = &timer {
                d.cmd_reset_query_pool(cmd, t.pool, 0, 2);
                d.cmd_write_timestamp2(cmd, ALL, t.pool, 0);
            }
            let query = counter.as_ref().and_then(Counter::query);
            if let Some((pool, how)) = query {
                d.cmd_reset_query_pool(cmd, pool, 0, 1);
                d.cmd_begin_query(cmd, pool, 0, how);
            }
            let work = if start.groups_alone { run.record_groups_alone(cmd) } else { run.record_work(cmd) };
            work?;
            if let Some((pool, _)) = query {
                d.cmd_end_query(cmd, pool, 0);
            }
            if let Some(t) = &timer {
                d.cmd_write_timestamp2(cmd, ALL, t.pool, 1);
            }
            let after_work = [vk::MemoryBarrier2::default()
                .src_stage_mask(ALL)
                .src_access_mask(vk::AccessFlags2::MEMORY_WRITE)
                .dst_stage_mask(copy | vk::PipelineStageFlags2::HOST)
                .dst_access_mask(vk::AccessFlags2::TRANSFER_READ | vk::AccessFlags2::HOST_READ)];
            let att_to_src: Vec<_> = att_runs
                .iter()
                .map(|a| image_barrier(&a.image, attachment_layout(a), vk::ImageLayout::TRANSFER_SRC_OPTIMAL, ATTACH, transfer_r))
                .collect();
            d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&after_work).image_memory_barriers(&att_to_src));
            for &(rb, tex_idx) in &run.storage_copies {
                d.cmd_copy_image_to_buffer(cmd, run.textures[tex_idx].image, vk::ImageLayout::GENERAL, rb.buffer, &run.staging_regions[tex_idx].1.regions);
            }
            for &(out_idx, _, j, is_depth, att_idx) in &run.baselines {
                let att = if is_depth { run.depth.as_ref() } else { run.colors[att_idx].as_ref() }.expect("attachment checked above");
                let (r, _) = attachment_regions(att)[j];
                d.cmd_copy_image_to_buffer(cmd, att.image.image, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, run.outputs[out_idx].buf.buffer, &[r]);
            }
            let to_host = [vk::MemoryBarrier2::default()
                .src_stage_mask(copy)
                .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::HOST)
                .dst_access_mask(vk::AccessFlags2::HOST_READ)];
            d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&to_host));
        }
        Ok(())
    })?;

    let gpu_time = timer.and_then(|t| t.read(d));
    let (shaded, clipped) = match counter {
        Some(Counter::Statistics(pool, true)) => {
            // The counts stand in the order of their bits.
            let mut count = [[0u64; 3]];
            unsafe { d.get_query_pool_results(pool, 0, &mut count, vk::QueryResultFlags::TYPE_64) }.map_err(|e| format!("statistics query: {e:?}"))?;
            let [[into, out_of, shaded]] = count;
            (Some(shaded), Some([into, out_of]))
        }
        Some(Counter::Statistics(pool, false) | Counter::Samples(pool)) => (Some(work_done::read_one(d, pool)?), None),
        Some(Counter::Known(count)) => (Some(count), None),
        None => (None, None),
    };

    let report = run.loop_report.read(0, REPLAY_LOOP_REPORT_BYTES)?;
    let loop_report_zero = report.iter().all(|&b| b == 0);
    if !loop_report_zero {
        let hits: Vec<String> = report
            .chunks_exact(16)
            .filter(|c| c.iter().any(|&b| b != 0))
            .take(16)
            .map(|c| {
                let w: [u32; 4] = std::array::from_fn(|i| u32::from_le_bytes(c[4 * i..4 * i + 4].try_into().expect("4 bytes")));
                match vesuvite_shader::emit::loop_report_read_with_reason(w) {
                    Some((hash, reason, offset)) => format!("{hash:016x}@{offset:#x} {reason:?}"),
                    None => format!("corrupt {w:08x?}"),
                }
            })
            .collect();
        eprintln!("veprof_replay {} {}: loop report hits {hits:?}", plan.case_id, plan.target);
    }
    let fault_bytes = run.faults.read(0, REPLAY_FAULTS_BYTES)?;
    let faults_zero = fault_bytes.iter().all(|&b| b == 0);
    if !faults_zero {
        let first = fault_bytes.iter().position(|&b| b != 0).unwrap_or(0);
        eprintln!("veprof_replay {} {}: fault buffer non-zero from byte {first}", plan.case_id, plan.target);
    }

    let mut finals: Vec<TypedOutput> = Vec::new();
    let (mut untouched, mut written_bytes) = (Vec::new(), 0u64);
    for (i, o) in run.outputs.iter().enumerate() {
        let mut bytes = Vec::new();
        for &(at, len) in &o.ranges {
            bytes.extend(o.buf.read(at, len)?);
        }
        let mut baseline = match &o.baseline {
            Some(b) => b.clone(),
            None => {
                let &(_, base_rb, _, _, _) = run.baselines.iter().find(|b| b.0 == i).expect("attachment baseline registered");
                let mut v = Vec::new();
                for &(at, len) in &o.ranges {
                    v.extend(base_rb.read(at, len)?);
                }
                v
            }
        };
        if o.d24 {
            mask_d24_depth_words(&mut bytes);
            mask_d24_depth_words(&mut baseline);
        }
        if bytes == baseline {
            untouched.push(o.key.clone());
        } else {
            written_bytes += bytes.iter().zip(&baseline).filter(|(a, b)| a != b).count() as u64;
        }
        finals.push(TypedOutput { key: o.key.clone(), class: o.class, format: o.format, aspect: o.aspect, bytes });
    }
    let refs: Vec<(&str, &[u8])> = finals.iter().map(|o| (o.key.as_str(), o.bytes.as_slice())).collect();
    let (output_blake3, total_output_bytes) = hash_canonical_outputs(&refs);
    Ok(RunOutput { output_blake3, total_output_bytes, changed_from_baseline: untouched.len() < run.outputs.len(), loop_report_zero, faults_zero, outputs: finals, gpu_time, shaded, clipped, untouched, written_bytes, picks: picks(&run.loop_report)? })
}
