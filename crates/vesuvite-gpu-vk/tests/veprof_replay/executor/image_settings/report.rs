use serde_json::{Value, json};

use super::passes::{Pass, Pipelines};
use super::*;

/// Comma-separated names of [`SETTINGS`]; all when unset.
const ENV_ONLY: &str = "VSV_IMAGE_SETTINGS_ONLY";
const ENV_ITERS: &str = "VSV_IMAGE_SETTINGS_ITERS";
const ENV_JSON: &str = "VSV_IMAGE_SETTINGS_JSON";
/// How much the bench content varies from pixel to pixel: smooth, and as rough as a textured surface.
const NOISE: [f32; 2] = [0.0, 0.25];
const DEFAULT_ITERS: usize = 60;
const WARMUP: usize = 5;

struct Contender {
    targets: Targets,
    set: vk::DescriptorSet,
    /// Milliseconds by pass, then iteration.
    ms: Vec<Vec<f64>>,
}

fn selected() -> Result<Vec<Settings>, String> {
    let Ok(raw) = std::env::var(ENV_ONLY) else { return Ok(SETTINGS.to_vec()) };
    raw.split(',')
        .map(|name| SETTINGS.into_iter().find(|s| s.name == name).ok_or_else(|| format!("{ENV_ONLY}: no settings named {name:?}")))
        .collect()
}

fn iterations() -> Result<usize, String> {
    match std::env::var(ENV_ITERS) {
        Err(_) => Ok(DEFAULT_ITERS),
        Ok(raw) => raw.parse().ok().filter(|n| (1..=100_000).contains(n)).ok_or_else(|| format!("{ENV_ITERS}: {raw:?} is no count from 1 to 100000")),
    }
}

/// A frame of every pass for each contender in turn, another one first in each round, so that clocks, order and neighbours on the GPU meet them all.
fn time(scope: &mut Scope<'_>, fence: vk::Fence, pipelines: &Pipelines, all: &mut [Contender], noise: f32, iters: usize) -> Result<(), String> {
    let (dev, d) = (scope.dev, scope.d());
    let period = f64::from(unsafe { dev.instance().get_physical_device_properties(dev.pd) }.limits.timestamp_period);
    let stamps = Pass::EVERY.len() as u32 + 1;
    let info = vk::QueryPoolCreateInfo::default().query_type(vk::QueryType::TIMESTAMP).query_count(stamps);
    let pool = unsafe { d.create_query_pool(&info, None) }.map_err(|e| format!("timestamps: {e:?}"))?;
    scope.owned.query_pools.push(pool);
    for i in 0..WARMUP + iters {
        for turn in 0..all.len() {
            let c = &mut all[(turn + i) % all.len()];
            scope.submit(fence, |cmd| {
                unsafe {
                    d.cmd_reset_query_pool(cmd, pool, 0, stamps);
                    d.cmd_write_timestamp2(cmd, ALL, pool, 0);
                }
                for (at, pass) in Pass::EVERY.into_iter().enumerate() {
                    pipelines.record(d, cmd, &mut c.targets, c.set, pass, noise);
                    unsafe { d.cmd_write_timestamp2(cmd, ALL, pool, at as u32 + 1) };
                }
                Ok(())
            })?;
            let mut ticks = vec![0u64; stamps as usize];
            unsafe { d.get_query_pool_results(pool, 0, &mut ticks, vk::QueryResultFlags::TYPE_64) }.map_err(|e| format!("timestamps: {e:?}"))?;
            if i >= WARMUP {
                for (ms, span) in c.ms.iter_mut().zip(ticks.windows(2)) {
                    ms.push(span[1].wrapping_sub(span[0]) as f64 * period * 1e-6);
                }
            }
        }
    }
    Ok(())
}

/// The bytes of the pictures the last passes left, which no setting may change.
fn pictures(scope: &mut Scope<'_>, fence: vk::Fence, targets: &mut Targets) -> Result<String, String> {
    let d = scope.d();
    let shown = [(Target::Packed, 4u64), (Target::Hdr, 8), (Target::Color0, 4), (Target::Color4, 4), (Target::DepthCopy, 4)];
    let mut read = Vec::new();
    for (target, texel) in shown {
        let vk::Extent2D { width, height } = target.extent();
        let buffer = scope.buffer(u64::from(width) * u64::from(height) * texel, vk::BufferUsageFlags::TRANSFER_DST)?;
        let aspect = targets.image(target).aspect & !vk::ImageAspectFlags::STENCIL;
        let part = vk::ImageSubresourceLayers::default().aspect_mask(aspect).layer_count(1);
        let region = [vk::BufferImageCopy::default().image_subresource(part).image_extent(vk::Extent3D { width, height, depth: 1 })];
        scope.submit(fence, |cmd| {
            let from = vk::ImageLayout::TRANSFER_SRC_OPTIMAL;
            targets.barrier(d, cmd, &[(target, from)]);
            unsafe { d.cmd_copy_image_to_buffer(cmd, targets.image(target).image, targets.layout(from), buffer.buffer, &region) };
            targets.barrier(d, cmd, &[]);
            Ok(())
        })?;
        read.push((format!("{target:?}"), buffer.read(0, buffer.size)?));
    }
    let named: Vec<(&str, &[u8])> = read.iter().map(|(n, b)| (n.as_str(), b.as_slice())).collect();
    Ok(hash_canonical_outputs(&named).0)
}

pub(super) fn quantile(ms: &[f64], q: f64) -> f64 {
    let mut sorted = ms.to_vec();
    sorted.sort_by(f64::total_cmp);
    sorted[((sorted.len() - 1) as f64 * q).round() as usize]
}

fn measure(dev: &TargetDevice) -> Result<Vec<Value>, String> {
    let (settings, iters) = (selected()?, iterations()?);
    let mut scope = Scope::new(dev);
    let fence = scope.fence()?;
    let pipelines = Pipelines::new(&mut scope)?;
    let mut all = Vec::new();
    for s in settings {
        let targets = Targets::new(&mut scope, s)?;
        let set = pipelines.bind_targets(&mut scope, &targets)?;
        for line in &targets.requirements {
            eprintln!("{:<18} {line}", s.name);
        }
        all.push(Contender { targets, set, ms: Vec::new() });
    }
    let mut rows = Vec::new();
    for noise in NOISE {
        for c in &mut all {
            c.ms = vec![Vec::with_capacity(iters); Pass::EVERY.len()];
        }
        time(&mut scope, fence, &pipelines, &mut all, noise, iters)?;
        let mut expected = None;
        println!("noise {noise}, {iters} iterations: median ms [25th to 75th percentile]");
        for (at, pass) in Pass::EVERY.into_iter().enumerate() {
            let base = quantile(&all[0].ms[at], 0.5);
            for c in &all {
                let q = |q| quantile(&c.ms[at], q);
                let (name, p50) = (c.targets.settings.name, q(0.5));
                println!("{:<13} {name:<18} {p50:.4} [{:.4} to {:.4}] {:+.1}%", format!("{pass:?}"), q(0.25), q(0.75), 100.0 * (p50 / base - 1.0));
                rows.push(json!({"noise": noise, "pass": format!("{pass:?}"), "settings": name, "p50_ms": p50, "p25_ms": q(0.25), "p75_ms": q(0.75), "min_ms": q(0.0)}));
            }
        }
        for c in &mut all {
            let got = pictures(&mut scope, fence, &mut c.targets)?;
            let want = expected.get_or_insert_with(|| got.clone());
            if *want != got {
                return Err(format!("{} drew another picture: {got}, not {want}", c.targets.settings.name));
            }
        }
        println!("all {} settings drew the same pictures", all.len());
    }
    Ok(rows)
}

pub fn run() {
    let _gpu = super::bench_run::gpu_lock().unwrap_or_else(|e| panic!("{e}"));
    let dev = ReplayHost::open_rtx4090().unwrap_or_else(|e| panic!("{e}"));
    let rows = measure(&dev).unwrap_or_else(|e| panic!("image settings: {e}"));
    if let Ok(path) = std::env::var(ENV_JSON) {
        let text = serde_json::to_string_pretty(&rows).expect("numbers and names");
        std::fs::write(&path, text).unwrap_or_else(|e| panic!("write {path}: {e}"));
    }
}
