//! What ran right before a piece of work, as far as it changes its time: what lies in the L2, and how the images it reads were written.
//!
//! The replay restores the outputs by copies before every timed run, and starts with nothing of the work's own inputs in the L2. In the game
//! the pass before has just read or written some of them, and nobody restores anything.

use super::attachments::{ALL, SHADER_RW, image_barrier};
use super::bench_run::{L2Flusher, Written, full_barrier};
use super::image_settings::compile_shader;
use super::*;

/// What comes between restoring the outputs and the timed work.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Step {
    AsToday,
    /// A dispatch reads what the pass before leaves in the game.
    Shared,
    /// The same dispatch reads as much that the work never uses.
    Unrelated,
    /// [`NOISE_IMAGES`] unrelated images are read: more than the L2 holds, and no line is changed.
    Cleaned,
    CleanedThenShared,
    /// As today, but a dispatch wrote the images the work only reads.
    ByDispatch,
}

impl Step {
    /// Taken in turn; [`Step::ByDispatch`] changes the images, so it comes behind them.
    const IN_TURN: [Self; 5] = [Self::AsToday, Self::Shared, Self::Unrelated, Self::Cleaned, Self::CleanedThenShared];

    pub const fn name(self) -> &'static str {
        match self {
            Self::AsToday => "a_as_today",
            Self::Shared => "b_shared",
            Self::Unrelated => "c_unrelated",
            Self::ByDispatch => "d_by_dispatch",
            Self::Cleaned => "e_cleaned",
            Self::CleanedThenShared => "f_cleaned_shared",
        }
    }
}

/// An image the pass before leaves in the L2: the last `part` of its rows.
#[derive(Clone, Debug, PartialEq)]
pub struct SharedImage {
    pub key: String,
    pub part: f64,
}

const NOISE_IMAGES: usize = 5;
const NOISE: vk::Extent3D = vk::Extent3D { width: 2560, height: 1440, depth: 1 };
const NOISE_FORMAT: vk::Format = vk::Format::R16G16B16A16_SFLOAT;
const NOISE_ROW_BYTES: u64 = 2560 * 8;
/// Smaller images say nothing about the memory's traffic.
const REWRITTEN_FROM_BYTES: usize = 1 << 20;

/// Pipelines and unrelated images, made once.
pub struct Helpers<'d> {
    scope: Scope<'d>,
    set_layout: vk::DescriptorSetLayout,
    layout: vk::PipelineLayout,
    read: vk::Pipeline,
    copy: [vk::Pipeline; 2],
    seen: HostBuf,
    noise: Vec<vk::DescriptorSet>,
}

struct Reading {
    set: vk::DescriptorSet,
    push: [u32; 4],
}

fn sampled(scope: &mut Scope<'_>, layout: vk::DescriptorSetLayout, seen: HostBuf, from: vk::ImageView, to: Option<vk::ImageView>) -> Result<vk::DescriptorSet, String> {
    let d = scope.d();
    let sizes = [vk::DescriptorType::SAMPLED_IMAGE, vk::DescriptorType::STORAGE_BUFFER, vk::DescriptorType::STORAGE_IMAGE].map(|ty| vk::DescriptorPoolSize::default().ty(ty).descriptor_count(1));
    let pool = unsafe { d.create_descriptor_pool(&vk::DescriptorPoolCreateInfo::default().max_sets(1).pool_sizes(&sizes), None) }.map_err(|e| format!("descriptor pool: {e:?}"))?;
    scope.owned.desc_pools.push(pool);
    let layouts = [layout];
    let set = unsafe { d.allocate_descriptor_sets(&vk::DescriptorSetAllocateInfo::default().descriptor_pool(pool).set_layouts(&layouts)) }.map_err(|e| format!("descriptor set: {e:?}"))?[0];
    let image = |view| [vk::DescriptorImageInfo::default().image_view(view).image_layout(vk::ImageLayout::GENERAL)];
    let (source, buffer) = (image(from), [vk::DescriptorBufferInfo::default().buffer(seen.buffer).range(vk::WHOLE_SIZE)]);
    let target = to.map(image);
    let write = |binding, ty| vk::WriteDescriptorSet::default().dst_set(set).dst_binding(binding).descriptor_type(ty);
    let mut writes = vec![write(0, vk::DescriptorType::SAMPLED_IMAGE).image_info(&source), write(1, vk::DescriptorType::STORAGE_BUFFER).buffer_info(&buffer)];
    writes.extend(target.as_ref().map(|t| write(2, vk::DescriptorType::STORAGE_IMAGE).image_info(t)));
    unsafe { d.update_descriptor_sets(&writes, &[]) };
    Ok(set)
}

impl<'d> Helpers<'d> {
    pub fn new(dev: &'d TargetDevice) -> Result<Self, String> {
        let mut scope = Scope::device_local(dev);
        let d = scope.d();
        let bind = |at, ty| vk::DescriptorSetLayoutBinding::default().binding(at).descriptor_type(ty).descriptor_count(1).stage_flags(vk::ShaderStageFlags::COMPUTE);
        let bindings = [bind(0, vk::DescriptorType::SAMPLED_IMAGE), bind(1, vk::DescriptorType::STORAGE_BUFFER), bind(2, vk::DescriptorType::STORAGE_IMAGE)];
        // A reading names no image to write.
        let flags = [vk::DescriptorBindingFlags::empty(), vk::DescriptorBindingFlags::empty(), vk::DescriptorBindingFlags::PARTIALLY_BOUND];
        let mut flags = vk::DescriptorSetLayoutBindingFlagsCreateInfo::default().binding_flags(&flags);
        let set_layout = unsafe { d.create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings).push_next(&mut flags), None) }.map_err(|e| format!("set layout: {e:?}"))?;
        scope.owned.set_layouts.push(set_layout);
        let (sets, push) = ([set_layout], [vk::PushConstantRange::default().stage_flags(vk::ShaderStageFlags::COMPUTE).size(16)]);
        let layout = unsafe { d.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().set_layouts(&sets).push_constant_ranges(&push), None) }.map_err(|e| format!("pipeline layout: {e:?}"))?;
        scope.owned.pipeline_layouts.push(layout);
        let mut pipeline = |name: &str| -> Result<vk::Pipeline, String> {
            let code = compile_shader(&Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/veprof_replay/executor/before").join(name))?;
            let module = unsafe { d.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&code), None) }.map_err(|e| format!("{name}: shader module: {e:?}"))?;
            scope.owned.modules.push(module);
            let stage = vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::COMPUTE).module(module).name(c"main");
            let made = unsafe { d.create_compute_pipelines(vk::PipelineCache::null(), &[vk::ComputePipelineCreateInfo::default().stage(stage).layout(layout)], None) };
            let made = made.map_err(|(_, e)| format!("{name}: pipeline: {e:?}"))?[0];
            scope.owned.pipelines.push(made);
            Ok(made)
        };
        let (read, copy) = (pipeline("read.comp")?, [pipeline("copy_f.comp")?, pipeline("copy_u.comp")?]);
        let seen = scope.buffer(16, vk::BufferUsageFlags::STORAGE_BUFFER)?;
        let mut helpers = Self { scope, set_layout, layout, read, copy, seen, noise: Vec::new() };
        helpers.make_noise()?;
        Ok(helpers)
    }

    /// Images nobody else uses, with contents no compression can shrink.
    fn make_noise(&mut self) -> Result<(), String> {
        let bytes = NOISE_ROW_BYTES * u64::from(NOISE.height);
        let staging = self.scope.buffer(bytes, vk::BufferUsageFlags::TRANSFER_SRC)?;
        let mut state = 0x9e37_79b9_7f4a_7c15u64;
        let words = (0..bytes / 8).flat_map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            // No half is infinite or no number: the exponent's top bit stays clear.
            (state & 0xbfff_bfff_bfff_bfff).to_le_bytes()
        });
        staging.write(0, &words.collect::<Vec<u8>>())?;
        let mut images = Vec::new();
        for _ in 0..NOISE_IMAGES {
            images.push(self.scope.image(&ImageSpec {
                flags: vk::ImageCreateFlags::empty(),
                image_type: vk::ImageType::TYPE_2D,
                view_type: vk::ImageViewType::TYPE_2D,
                format: NOISE_FORMAT,
                view_formats: &[],
                extent: NOISE,
                mips: 1,
                layers: 1,
                usage: vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST,
            })?);
        }
        let fence = self.scope.fence()?;
        let d = self.scope.d();
        self.scope.submit(fence, |cmd| {
            let to_general: Vec<_> = images.iter().map(|i| image_barrier(i, vk::ImageLayout::UNDEFINED, vk::ImageLayout::GENERAL, (vk::PipelineStageFlags2::NONE, vk::AccessFlags2::NONE), (ALL, SHADER_RW))).collect();
            unsafe { d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().image_memory_barriers(&to_general)) };
            let whole = [vk::BufferImageCopy::default().image_subresource(vk::ImageSubresourceLayers::default().aspect_mask(vk::ImageAspectFlags::COLOR).layer_count(1)).image_extent(NOISE)];
            for image in &images {
                unsafe { d.cmd_copy_buffer_to_image(cmd, staging.buffer, image.image, vk::ImageLayout::GENERAL, &whole) };
            }
            full_barrier(d, cmd);
            Ok(())
        })?;
        for image in images {
            self.noise.push(sampled(&mut self.scope, self.set_layout, self.seen, image.view, None)?);
        }
        Ok(())
    }

    /// As many bytes of the unrelated images, from their first row on.
    fn unrelated(&self, bytes: u64) -> Vec<Reading> {
        let mut rows = bytes.div_ceil(NOISE_ROW_BYTES);
        let mut out = Vec::new();
        for &set in &self.noise {
            let here = rows.min(u64::from(NOISE.height));
            if here != 0 {
                out.push(Reading { set, push: [0, 0, NOISE.width, here as u32] });
            }
            rows -= here;
        }
        out
    }

    fn record(&self, cmd: vk::CommandBuffer, pipeline: vk::Pipeline, readings: &[Reading]) {
        let d = self.scope.d();
        unsafe {
            d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, pipeline);
            for r in readings {
                d.cmd_bind_descriptor_sets(cmd, vk::PipelineBindPoint::COMPUTE, self.layout, 0, &[r.set], &[]);
                let push: Vec<u8> = r.push.iter().flat_map(|w| w.to_ne_bytes()).collect();
                d.cmd_push_constants(cmd, self.layout, vk::ShaderStageFlags::COMPUTE, 0, &push);
                d.cmd_dispatch(cmd, r.push[2].div_ceil(8), r.push[3].div_ceil(8), 1);
            }
        }
        full_barrier(d, cmd);
    }
}

/// Whether a color format holds whole numbers; `None` for signed ones, which no helper reads.
fn unsigned(format: vk::Format) -> Option<bool> {
    use vk::Format as F;
    match format {
        F::R8_UINT | F::R8G8_UINT | F::R8G8B8A8_UINT | F::R16_UINT | F::R16G16_UINT | F::R16G16B16A16_UINT | F::R32_UINT | F::R32G32_UINT | F::R32G32B32A32_UINT => Some(true),
        F::R8_SINT | F::R8G8_SINT | F::R8G8B8A8_SINT | F::R16_SINT | F::R16G16_SINT | F::R16G16B16A16_SINT | F::R32_SINT | F::R32G32_SINT | F::R32G32B32A32_SINT => None,
        _ => Some(false),
    }
}

/// The readings of `shared` and their bytes. An image that is not there, or that the helper cannot read, is an error: the step would claim what it does not do.
fn shared_readings(scope: &mut Scope<'_>, helpers: &Helpers<'_>, run: &PlanRun<'_, '_>, shared: &[SharedImage]) -> Result<(Vec<Reading>, u64), String> {
    let (mut out, mut bytes) = (Vec::new(), 0);
    for s in shared {
        let at = run.plan.textures.iter().position(|t| t.key == s.key || t.key.ends_with(&format!(":{}", s.key))).ok_or_else(|| {
            let keys: Vec<&str> = run.plan.textures.iter().map(|t| t.key.as_str()).collect();
            format!("no image {:?} among {keys:?}", s.key)
        })?;
        let (t, image) = (&run.plan.textures[at], &run.textures[at]);
        if image.aspect != vk::ImageAspectFlags::COLOR || unsigned(image.format) != Some(false) || t.base_depth > 1 || t.array_layers != 1 {
            return Err(format!("{}: only a flat color image of numbers can be read ahead, this is {:?}", t.key, image.format));
        }
        let rows = ((f64::from(t.base_height) * s.part).round() as u32).clamp(1, t.base_height);
        let whole: usize = t.subresources.iter().filter(|r| r.mip_level == 0).map(|r| r.bytes.len()).sum();
        bytes += whole as u64 * u64::from(rows) / u64::from(t.base_height);
        let set = sampled(scope, helpers.set_layout, helpers.seen, image.view, None)?;
        out.push(Reading { set, push: [0, t.base_height - rows, t.base_width, rows] });
    }
    Ok((out, bytes))
}

/// Writes every flat image the work only reads anew by a dispatch, with the same contents, and says which could not be.
fn rewrite(scope: &mut Scope<'_>, helpers: &Helpers<'_>, run: &PlanRun<'_, '_>, fence: vk::Fence, check: bool) -> Result<String, String> {
    let d = scope.d();
    let (mut done, mut left, mut differ) = (0u64, Vec::new(), 0usize);
    let stored: Vec<usize> = run.plan.observable_outputs.iter().filter_map(|o| if let ObservableOutputKind::StorageImage { tex_idx } = o.kind { Some(tex_idx) } else { None }).collect();
    for (i, (t, image)) in run.plan.textures.iter().zip(&run.textures).enumerate() {
        let bytes: usize = t.subresources.iter().map(|s| s.bytes.len()).sum();
        if stored.contains(&i) || bytes < REWRITTEN_FROM_BYTES {
            continue;
        }
        let flat = t.mip_levels == 1 && t.array_layers == 1 && t.base_depth <= 1 && image.aspect == vk::ImageAspectFlags::COLOR;
        let Some(whole_numbers) = unsigned(image.format).filter(|_| flat && image.usage.contains(vk::ImageUsageFlags::STORAGE)) else {
            left.push(format!("{} {:?}", t.key, image.format));
            continue;
        };
        let twin = scope.image(&ImageSpec {
            flags: vk::ImageCreateFlags::empty(),
            image_type: vk::ImageType::TYPE_2D,
            view_type: vk::ImageViewType::TYPE_2D,
            format: image.format,
            view_formats: &[],
            extent: vk::Extent3D { width: t.base_width, height: t.base_height, depth: 1 },
            mips: 1,
            layers: 1,
            usage: vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::STORAGE,
        })?;
        let there = sampled(scope, helpers.set_layout, helpers.seen, image.view, Some(twin.view))?;
        let back = sampled(scope, helpers.set_layout, helpers.seen, twin.view, Some(image.view))?;
        let push = [0, 0, t.base_width, t.base_height];
        scope.submit(fence, |cmd| {
            full_barrier(d, cmd);
            let born = [image_barrier(&twin, vk::ImageLayout::UNDEFINED, vk::ImageLayout::GENERAL, (vk::PipelineStageFlags2::NONE, vk::AccessFlags2::NONE), (ALL, SHADER_RW))];
            unsafe { d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().image_memory_barriers(&born)) };
            helpers.record(cmd, helpers.copy[usize::from(whole_numbers)], &[Reading { set: there, push }]);
            helpers.record(cmd, helpers.copy[usize::from(whole_numbers)], &[Reading { set: back, push }]);
            Ok(())
        })?;
        done += bytes as u64;
        if check {
            differ += differing(scope, run, i, fence)?;
        }
    }
    let checked = if check { format!("{differ} bytes differ from the recording") } else { "contents not compared in this pass".into() };
    Ok(format!("{:.1} MB written anew by dispatches, {checked}; left as copied: {}", done as f64 / 1e6, if left.is_empty() { "none".into() } else { left.join(", ") }))
}

/// How many bytes of texture `i` are no longer those of the recording.
fn differing(scope: &mut Scope<'_>, run: &PlanRun<'_, '_>, i: usize, fence: vk::Fence) -> Result<usize, String> {
    let layout = &run.staging_regions[i].1;
    let others = scope.buffer_memory;
    // Read by the processor: cached PC memory, not video memory over the bus.
    scope.buffer_memory = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT | vk::MemoryPropertyFlags::HOST_CACHED;
    let made = scope.buffer(layout.total, vk::BufferUsageFlags::TRANSFER_DST);
    scope.buffer_memory = others;
    let (back, d) = (made?, scope.d());
    scope.submit(fence, |cmd| {
        full_barrier(d, cmd);
        unsafe { d.cmd_copy_image_to_buffer(cmd, run.textures[i].image, vk::ImageLayout::GENERAL, back.buffer, &layout.regions) };
        full_barrier(d, cmd);
        Ok(())
    })?;
    let mut differ = 0;
    for (s, &(at, _)) in run.plan.textures[i].subresources.iter().zip(&layout.ranges) {
        let now = back.read(at, s.bytes.len() as u64)?;
        differ += now.iter().zip(&s.bytes).filter(|(a, b)| a != b).count();
    }
    Ok(differ)
}

/// The times of one prepared copy of `plan` behind every step, `iters` each, and what the last step did to the images.
pub fn time(
    helpers: &Helpers<'_>,
    flusher: &mut L2Flusher<'_>,
    plan: &ReplayPlan,
    bundle: &PipelineBundle<'_>,
    shared: &[SharedImage],
    (warmup, iters): (usize, usize),
    check: bool,
) -> Result<(Vec<(Step, Vec<Duration>)>, String), String> {
    let dev = helpers.scope.dev;
    let mut scope = Scope::device_local(dev);
    scope.image_rule = ImageRule::Backend;
    scope.storable = true;
    let d = scope.d();
    let run = PlanRun::prepare(&mut scope, plan, bundle)?;
    let written = Written::new(&mut scope, &run, None)?;
    let fence = scope.fence()?;
    let timer = GpuTimer::new(&mut scope).ok_or("the device cannot time its work")?;
    scope.submit(fence, |cmd| {
        run.record_upload(cmd);
        Ok(())
    })?;
    let (near, bytes) = shared_readings(&mut scope, helpers, &run, shared)?;
    // Work that shares nothing is read as much as the case that asks: both steps then do the same.
    let far = helpers.unrelated(if near.is_empty() { UNSHARED_BYTES } else { bytes });
    let all = helpers.unrelated(u64::MAX / 2);
    flusher.spin_up()?;
    let once = |scope: &mut Scope<'_>, step: Step| -> Result<Duration, String> {
        scope.submit(fence, |cmd| {
            written.record_restore(cmd, &run);
            let near = if near.is_empty() { &far } else { &near };
            match step {
                Step::AsToday | Step::ByDispatch => {}
                Step::Shared => helpers.record(cmd, helpers.read, near),
                Step::Unrelated => helpers.record(cmd, helpers.read, &far),
                Step::Cleaned => helpers.record(cmd, helpers.read, &all),
                Step::CleanedThenShared => {
                    helpers.record(cmd, helpers.read, &all);
                    helpers.record(cmd, helpers.read, near);
                }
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
        timer.read(d).ok_or_else(|| "a timestamp pair is unreadable".into())
    };
    let mut out: Vec<(Step, Vec<Duration>)> = Step::IN_TURN.into_iter().map(|s| (s, Vec::new())).collect();
    for round in 0..warmup + iters {
        for i in 0..out.len() {
            let i = (i + round) % Step::IN_TURN.len();
            let span = once(&mut scope, out[i].0)?;
            if round >= warmup {
                out[i].1.push(span);
            }
        }
    }
    let said = rewrite(&mut scope, helpers, &run, fence, check)?;
    let mut spans = Vec::new();
    for round in 0..warmup + iters {
        let span = once(&mut scope, Step::ByDispatch)?;
        if round >= warmup {
            spans.push(span);
        }
    }
    out.push((Step::ByDispatch, spans));
    let zero = |b: &HostBuf, len: u64| b.read(0, len).map(|v| v.iter().all(|&b| b == 0));
    if !zero(&run.loop_report, REPLAY_LOOP_REPORT_BYTES)? || !zero(&run.faults, REPLAY_FAULTS_BYTES)? {
        return Err("the shader reported loop caps or faults".into());
    }
    Ok((out, format!("read ahead: {:.1} MB of its own; {said}", bytes as f64 / 1e6)))
}

/// What is read ahead of work that shares nothing with the pass before it: as much as TAA2 shares.
const UNSHARED_BYTES: u64 = 41_000_000;
