use crate::corpus_diff::{self as corpus, Corpus, Record};
use crate::{
    capture,
    device::{Gpu, Probe},
    draw, fixture,
    judge::{
        self, REPEATS, Runs, Target,
        ledger::{Admission, PrepError, SkipReason},
    },
    oracle,
};
use crate::{draw::SIDE, gpu::{JobImage, SpirvExtCaps}};
use ash::vk;
use vesuvite_gpu_vk::device::SubgroupSizeControlCaps;
use vesuvite_shader::emit_spirv::{SpirvCapabilities as Caps, SpirvShader};
use vesuvite_shader::{
    HwStage, NativeProgram,
    gfx10::{self, Dpp, Fields},
    native::StageIo,
};
use std::collections::{BTreeMap, BTreeSet};

const PINNED: [u64; 5] = [
    0xbf7278cd8d6d6ff3,
    0x364be7410aced513,
    0x6de6ec7466c3ad43,
    0x3c075f853fc3189b,
    0x4536a8bd77616602,
];
fn strata(p: &NativeProgram) -> Result<Vec<&'static str>, String> {
    let mut cross = false;
    let mut quad = false;
    let mut deriv = false;
    let mut alloc = false;
    let mut primitive = false;
    let mut lds = matches!(&p.io, StageIo::Ms(m) if m.lds_bytes > 0);
    let mut write = false;
    for i in gfx10::decode(&p.code).map_err(|e| e.to_string())? {
        let name = i.name().unwrap_or_default();
        cross |= [
            "mbcnt",
            "s_bcnt1",
            "s_ff1",
            "readlane",
            "writelane",
            "readfirstlane",
            "permlane",
            "swizzle",
            "bpermute",
            "ds_permute",
        ]
        .iter()
        .any(|n| name.contains(n));
        let fields = i.fields(p.wave64);
        if let Fields::Valu(ref v) = fields {
            cross |= v.dpp.is_some();
            quad |= matches!(v.dpp, Some(Dpp::Row { ctrl: 0..=255, .. }));
        }
        lds |= name.starts_with("ds_") && !name.contains("permute") && !name.contains("swizzle");
        primitive |= matches!(fields, Fields::Exp { target: 20, .. });
        alloc |= name == "s_sendmsg" && i.words[0] & 15 == 9;
        deriv |= name.starts_with("image_sample") && !["_l", "_d"].iter().any(|s| name.contains(s))
            || name == "image_get_lod";
        write |= ["image_", "buffer_", "tbuffer_", "global_"]
            .iter()
            .any(|pre| name.starts_with(pre))
            && (name.contains("_store") || name.contains("_atomic"));
    }
    let mut v = Vec::new();
    match &p.io {
        StageIo::Ms(_) => {
            v.push(if cross { "Ms.cross" } else { "Ms.local" });
            v.push(if lds { "Ms.lds" } else { "Ms.no-lds" });
            v.push(if alloc && primitive {
                "Ms.alloc"
            } else {
                "Ms.static"
            });
        }
        StageIo::Vs { .. } => v.push(if cross { "Vs.cross" } else { "Vs.local" }),
        StageIo::Ps {
            db_shader_control, ..
        } => {
            v.push(if cross { "Ps.cross" } else { "Ps.local" });
            for (on, name) in [
                (lds, "Ps.lds"),
                (quad, "Ps.quad"),
                (deriv || quad, "Ps.derivative"),
                (db_shader_control & 64 != 0, "Ps.discard"),
                (write, "Ps.uav"),
            ] {
                if on {
                    v.push(name)
                }
            }
        }
        _ => return Err("unknown graphics IO".into()),
    }
    Ok(v)
}

const SEED: u64 = 2;
const REQUIRED: &[&str] = &[
    "Ms.cross",
    "Ms.lds",
    "Ms.no-lds",
    "Ms.alloc",
    "Vs.cross",
    "Vs.local",
    "Ps.cross",
    "Ps.local",
    "Ps.quad",
    "Ps.derivative",
    "Ps.discard",
    "Ps.uav",
];
fn census(c: &Corpus) -> BTreeMap<&'static str, Vec<Record>> {
    let mut census = BTreeMap::new();
    let mut map = BTreeMap::<_, Vec<Record>>::new();
    std::thread::scope(|scope| {
        let workers = c
            .records
            .chunks(c.records.len().div_ceil(6).max(1))
            .map(|records| {
                scope.spawn(move || {
                    let mut out = Vec::new();
                    for &r in records {
                        let Some(p) = corpus::native(c.bytes(&r)) else {
                            out.push((r, "unclassified".into(), vec![]));
                            continue;
                        };
                        let key = format!("{:?}.w{}", p.stage, if p.wave64 { 64 } else { 32 });
                        let names = if p.wave64
                            && matches!(p.stage, HwStage::Ms | HwStage::Ps | HwStage::Vs)
                        {
                            strata(&p).unwrap_or_else(|e| {
                                eprintln!("exclude {:016x} {e}", r.hash);
                                vec![]
                            })
                        } else {
                            vec![]
                        };
                        out.push((r, key, names));
                    }
                    out
                })
            })
            .collect::<Vec<_>>();
        for worker in workers {
            for (r, key, names) in worker.join().unwrap() {
                *census.entry(key).or_insert(0usize) += 1;
                for n in names {
                    map.entry(n).or_default().push(r)
                }
            }
        }
    });
    eprintln!(
        "census unique={} duplicates={} {census:?}",
        c.records.len(),
        c.duplicates
    );
    for &n in REQUIRED {
        map.entry(n).or_default();
    }
    for n in ["Ms.local", "Ms.static", "Ps.lds"] {
        if !map.contains_key(n) {
            eprintln!("{n} count=0")
        }
    }
    for (k, v) in &mut map {
        v.sort_by_key(|r| r.hash);
        eprintln!("{k} count={}", v.len());
    }
    map
}
#[derive(Debug)]
struct Config {
    strict: bool,
    sweep: usize,
}
fn config(get: impl Fn(&str) -> Option<String>) -> Result<Config, String> {
    let strict = get("VSV_ORACLE_REQUIRE_CORPUS").as_deref() == Some("1")
        || get("VSV_ORACLE_REQUIRE_DUAL_GPU").as_deref() == Some("1");
    if strict && get("VSV_ORACLE_CORPUS_SWEEP").is_some() {
        return Err("use VSV_ORACLE_GFX_SWEEP for graphics quotas".into());
    }
    for prefix in ["VSV_ORACLE_GFX_", "VSV_ORACLE_CORPUS_", "VSV_ORACLE_"] {
        for key in ["ONLY", "SEARCH"] {
            let key = format!("{prefix}{key}");
            if get(&key).is_some() {
                return Err(format!("{key} cannot restrict graphics coverage"));
            }
        }
    }
    let sweep = get("VSV_ORACLE_GFX_SWEEP").map_or(Ok(2), |s| {
        s.parse::<usize>()
            .map_err(|_| format!("invalid VSV_ORACLE_GFX_SWEEP={s}"))
    })?;
    if strict && sweep < 2 {
        return Err("strict sweep must be at least two".into());
    }
    Ok(Config { strict, sweep })
}

fn load_corpus(path: &std::path::Path, required: bool) -> Result<Option<Corpus>, String> {
    match std::fs::read(path) {
        Ok(data) => corpus::parse_corpus(data).map(Some),
        Err(e) if !required && e.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(format!("read corpus {}: {e}", path.display())),
    }
}

struct Prepared {
    modules: [SpirvShader; 2],
    companion: Vec<u32>,
    fixture: fixture::Fixture,
    target: Target,
    layout: capture::Layout,
    floats: Vec<Vec<bool>>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct ExecFailure {
    executed: [bool; 2],
    failed_gpu: Option<usize>,
    detail: String,
}

/// The judged modes in their reporting order: RTX wave32, then RADV wave64 and wave32.
const MODES: [(usize, u32); 3] = [(0, 32), (1, 64), (1, 32)];

/// Runs both GPUs' modes concurrently, each GPU in `MODES` order up to its first failure, then reports them as one serial `MODES` pass would.
fn run_modes<F>(
    pair_ids: [&crate::device::DeviceId; 2],
    initial_executed: [bool; 2],
    run_one: F,
) -> Result<Runs, ExecFailure>
where
    F: Fn(usize, u32) -> Result<draw::Batch, draw::DrawError> + Sync,
{
    let on_gpu = |gpu: usize| {
        let mut out = Vec::new();
        for (_, wave) in MODES.into_iter().filter(|&(g, _)| g == gpu) {
            let result = run_one(gpu, wave);
            let failed = result.is_err();
            out.push(result);
            if failed {
                break;
            }
        }
        out.into_iter()
    };
    let (rtx, radv) = crate::gpu::on_both(|| on_gpu(0), || on_gpu(1));
    let mut per_gpu = [rtx, radv];
    let mut runs = Runs::default();
    let mut executed = initial_executed;
    for (gpu_idx, wave) in MODES {
        let id = pair_ids[gpu_idx];
        let result = per_gpu[gpu_idx].next().expect("a GPU stops only after a failure the fold has already returned");
        let batch = result.map_err(|e| {
            if e.submitted() {
                executed[gpu_idx] = true;
            }
            ExecFailure {
                executed,
                failed_gpu: Some(gpu_idx),
                detail: format!("[{} w{wave}] {e}", id.name),
            }
        })?;
        executed[gpu_idx] = true;
        runs.add(id, wave, batch).map_err(|e| ExecFailure {
            executed,
            failed_gpu: Some(gpu_idx),
            detail: format!("[{} w{wave}] {e}", id.name),
        })?;
    }
    Ok(runs)
}

fn record_exec_failure(
    ledger: &mut judge::ledger::OracleLedger,
    bucket: judge::ledger::StageBucket,
    label: &str,
    prefix: &str,
    exec_err: &ExecFailure,
) {
    let detail = format!("{prefix}{}", exec_err.detail);
    for gpu_idx in 0..ledger.gpus.len() {
        if exec_err.executed[gpu_idx] {
            ledger.record_failed(gpu_idx, bucket, label, &detail);
        } else if exec_err.failed_gpu == Some(gpu_idx) {
            ledger.record_pre_draw_failed(gpu_idx, bucket, label, &detail);
        } else {
            ledger.record_pre_draw_failed(
                gpu_idx,
                bucket,
                label,
                format!("not executed (blocked by peer failure: {detail})"),
            );
        }
    }
}

fn stage_interface_matches(a: &SpirvShader, b: &SpirvShader) -> bool {
    let signature = |s: &SpirvShader| {
        s.input_semantics
            .iter()
            .chain(&s.output_semantics)
            .chain(&s.prim_output_semantics)
            .cloned()
            .map(|mut v| {
                v.var_id = 0;
                v
            })
            .collect::<Vec<_>>()
    };
    signature(a) == signature(b) && a.mesh_info == b.mesh_info
}

fn describe_tap_fields(layout: &capture::Layout) -> String {
    let names: Vec<String> = layout
        .fields
        .iter()
        .filter(|f| f.is_varying)
        .map(|f| format!("{}({}x{})", f.name, f.rows, f.cols))
        .collect();
    format!("{} varying fields [{}]", names.len(), names.join(", "))
}

/// Mirror both wave32 and wave64 modules without short-circuiting so any layout mismatch or one-sided tap error fails closed.
fn mirror_stage_pair(modules: &mut [SpirvShader; 2]) -> Result<capture::Layout, PrepError> {
    let [m32, m64] = modules;
    match (capture::mirror(m32), capture::mirror(m64)) {
        (Ok(t32), Ok(t64)) if t32 == t64 => Ok(t32),
        (Ok(t32), Ok(t64)) => Err(PrepError::failed(format!(
            "wave modes disagree on stage-export tap layout: wave32={} (bytes={}) vs wave64={} (bytes={})",
            describe_tap_fields(&t32),
            t32.bytes,
            describe_tap_fields(&t64),
            t64.bytes
        ))),
        (Err(e32), Ok(t64)) => Err(PrepError::failed(format!(
            "wave32/wave64 stage-export tap asymmetry: wave32=({e32}) vs wave64=({})",
            describe_tap_fields(&t64)
        ))),
        (Ok(t32), Err(e64)) => Err(PrepError::failed(format!(
            "wave32/wave64 stage-export tap asymmetry: wave32=({}) vs wave64=({e64})",
            describe_tap_fields(&t32)
        ))),
        (Err(e32), Err(e64)) => Err(PrepError::failed(format!(
            "stage tap failed: wave32={e32}; wave64={e64}"
        ))),
    }
}

/// Which words of each region `draw::run` reads back are f32, derived from the unified `capture::Layout` float mask.
fn output_floats(
    s: &SpirvShader,
    fixture: &fixture::Fixture,
    tap_layout: Option<&capture::Layout>,
) -> Vec<Vec<bool>> {
    let job = fixture.job(s);
    let words = |bytes: u64, float: bool| vec![float; bytes as usize / 4];
    let attachment = |format| {
        let bytes = u64::from(SIDE * SIDE) * JobImage::texel_bytes(format);
        words(bytes, corpus::is_f32_format(format))
    };
    let pixel = s.stage == HwStage::Ps;
    let mut out = Vec::new();
    if !pixel
        && let Some(layout) = tap_layout
        && layout.bytes != 0
    {
        out.push(layout.float_mask());
    }
    for i in fixture.output_buffers() {
        out.push(words(job.buffers[i].len() as u64, false));
    }
    for im in job.images.iter().filter(|im| im.storage) {
        out.push(words(im.byte_len(), corpus::is_f32_format(im.format)));
    }
    let mut colors = Vec::new();
    if pixel {
        for x in s.output_semantics.iter().filter(|x| x.kind == 16) {
            let loc = x.location as usize;
            if loc >= colors.len() {
                colors.resize(loc + 1, vk::Format::R32G32B32A32_SFLOAT);
            }
            colors[loc] = match x.comp {
                9 => vk::Format::R32G32B32A32_SFLOAT,
                4 => vk::Format::R32G32B32A32_SINT,
                _ => vk::Format::R32G32B32A32_UINT,
            };
        }
    } else {
        colors.push(vk::Format::R32G32B32A32_UINT);
    }
    out.extend(colors.into_iter().map(attachment));
    if pixel && s.output_semantics.iter().any(|x| matches!(x.kind, 17..=19)) {
        out.push(attachment(vk::Format::D32_SFLOAT));
    }
    if pixel
        && let Some(layout) = tap_layout
        && layout.bytes != 0
    {
        out.push(words(layout.bytes as u64, false));
    }
    out
}

fn pair_output_floats(
    pixel: &SpirvShader,
    fixture: &fixture::Fixture,
    tap_layout: &capture::Layout,
) -> Vec<Vec<bool>> {
    let mut out = Vec::new();
    if tap_layout.bytes != 0 {
        out.push(tap_layout.float_mask());
    }
    out.extend(output_floats(pixel, fixture, None));
    out
}

pub fn playtest_pair_floats_and_names(
    pixel: &SpirvShader,
    fixture: &fixture::Fixture,
    tap_layout: Option<&capture::Layout>,
) -> (Vec<Vec<bool>>, Vec<String>, usize) {
    let job = fixture.job(pixel);
    let words = |bytes: u64, float: bool| vec![float; bytes as usize / 4];
    let attachment = |format| {
        let bytes = u64::from(SIDE * SIDE) * JobImage::texel_bytes(format);
        words(bytes, corpus::is_f32_format(format))
    };
    let mut floats = Vec::new();
    let mut names = Vec::new();
    if let Some(layout) = tap_layout
        && layout.bytes != 0
    {
        floats.push(layout.float_mask());
        names.push("stage_tap".to_string());
    }
    let mut uav_regions = 0usize;
    for (idx, name) in fixture
        .output_buffers()
        .into_iter()
        .zip(fixture.output_buffer_names())
    {
        floats.push(words(job.buffers[idx].len() as u64, false));
        names.push(name);
        uav_regions += 1;
    }
    for (k, im) in job.images.iter().filter(|im| im.storage).enumerate() {
        floats.push(words(im.byte_len(), corpus::is_f32_format(im.format)));
        names.push(format!("storage_img{k}"));
        uav_regions += 1;
    }
    let mut colors = Vec::new();
    for x in pixel.output_semantics.iter().filter(|x| x.kind == 16) {
        let loc = x.location as usize;
        if loc >= colors.len() {
            colors.resize(loc + 1, vk::Format::R32G32B32A32_SFLOAT);
        }
        colors[loc] = match x.comp {
            9 => vk::Format::R32G32B32A32_SFLOAT,
            4 => vk::Format::R32G32B32A32_SINT,
            _ => vk::Format::R32G32B32A32_UINT,
        };
    }
    for (loc, fmt) in colors.into_iter().enumerate() {
        floats.push(attachment(fmt));
        names.push(format!("color{loc}"));
    }
    if pixel
        .output_semantics
        .iter()
        .any(|x| matches!(x.kind, 17..=19))
    {
        floats.push(attachment(vk::Format::D32_SFLOAT));
        names.push("depth".to_string());
    }
    (floats, names, uav_regions)
}

pub fn playtest_depth_only_floats_and_names(
    first: &SpirvShader,
    fixture: &fixture::Fixture,
    tap_layout: Option<&capture::Layout>,
) -> (Vec<Vec<bool>>, Vec<String>, usize) {
    let job = fixture.job(first);
    let words = |bytes: u64, float: bool| vec![float; bytes as usize / 4];
    let mut floats = Vec::new();
    let mut names = Vec::new();
    if let Some(layout) = tap_layout
        && layout.bytes != 0
    {
        floats.push(layout.float_mask());
        names.push("stage_tap".to_string());
    }
    let mut uav_regions = 0usize;
    for (idx, name) in fixture
        .output_buffers()
        .into_iter()
        .zip(fixture.output_buffer_names())
    {
        floats.push(words(job.buffers[idx].len() as u64, false));
        names.push(name);
        uav_regions += 1;
    }
    for (k, im) in job.images.iter().filter(|im| im.storage).enumerate() {
        floats.push(words(im.byte_len(), corpus::is_f32_format(im.format)));
        names.push(format!("storage_img{k}"));
        uav_regions += 1;
    }
    let depth_bytes = u64::from(SIDE * SIDE) * JobImage::texel_bytes(vk::Format::D32_SFLOAT);
    floats.push(words(depth_bytes, true));
    names.push("depth".to_string());
    (floats, names, uav_regions)
}

#[derive(Clone, Debug)]
pub struct TargetTranslationSpec {
    pub label: &'static str,
    pub wave: u32,
    pub options: vesuvite_shader::emit_spirv::SpirvOptions,
}

pub fn playtest_target_specs(pair: &[Gpu; 2]) -> [TargetTranslationSpec; 3] {
    use vesuvite_shader::emit_spirv::{SpirvOptions, SubgroupPinStages as P};
    let [rtx, radv] = pair;
    let rtx_info = rtx.gpu_info();
    let rtx_pin32 = P::ALL.0 & rtx.caps.pin_stage_mask(32);
    let radv_pin32 = P::RADV_DEFAULT.0 & radv.caps.pin_stage_mask(32);
    let radv_pin64 = P::RADV_DEFAULT.0 & radv.caps.pin_stage_mask(64);
    let make_opts = |g: &Gpu,
                     wave: u32,
                     pin32: u32,
                     pin64: u32,
                     float_contract: vesuvite_shader::FloatContract| {
        let mut opts = g.device_spirv_caps().options();
        opts.host_wave = None;
        opts.heap_image_dims = true;
        opts.float_contract = float_contract;
        opts.pinnable_subgroup_stages = Some(P(if wave == 32 { pin32 } else { pin64 }));
        opts.pin32_stages = Some(P(pin32));
        opts.pin64_stages = Some(P(pin64));
        SpirvOptions { ..opts }
    };
    [
        TargetTranslationSpec {
            label: "rtx32",
            wave: 32,
            options: make_opts(
                rtx,
                32,
                rtx_pin32,
                0,
                oracle::device_float_contract(&rtx_info),
            ),
        },
        TargetTranslationSpec {
            label: "radv64",
            wave: 64,
            options: make_opts(
                radv,
                64,
                radv_pin32,
                radv_pin64,
                vesuvite_shader::FloatContract::Exact,
            ),
        },
        TargetTranslationSpec {
            label: "radv32",
            wave: 32,
            options: make_opts(
                radv,
                32,
                radv_pin32,
                0,
                vesuvite_shader::FloatContract::Exact,
            ),
        },
    ]
}

pub fn translate_stage_batch_3way(
    items: &[(u64, &[u8])],
    specs: &[TargetTranslationSpec; 3],
    heap: oracle::HeapLimits,
) -> [Vec<Translated>; 3] {
    let run_one = |spec: &TargetTranslationSpec| -> Vec<Translated> {
        oracle::with_translator(spec.wave, Some(heap), || {
            let token = oracle::locked_token();
            crate::gpu::parallel_map(items, |_, &(hash, bytes)| {
                match oracle::translate_selected_with_provenance_with(token, bytes, &spec.options) {
                    Ok((selected, v2_prov)) => {
                        oracle::assert_console_v2(
                            selected.compiler,
                            &format!("{hash:016x} {}", spec.label),
                        );
                        corpus::verify_v2_provenance(&v2_prov)
                            .map_err(|e| format!("provenance ({}): {e}", spec.label))?;
                        Ok((selected.value.shader, selected.compiler, v2_prov))
                    }
                    Err(e) => Err(oracle::select_error_string(&e)),
                }
            })
        })
    };
    [run_one(&specs[0]), run_one(&specs[1]), run_one(&specs[2])]
}

pub fn admit_playtest_stage(module: &SpirvShader, pair: &[Gpu; 2]) -> Result<(), String> {
    let caps = module.capabilities.0;
    if caps & Caps::STENCIL_EXPORT != 0 {
        if !pair[0].stencil_export {
            return Err("rtx4090_no_stencil_export".into());
        }
        if !pair[1].stencil_export {
            return Err("radv_no_stencil_export".into());
        }
    }
    if caps & Caps::PIXEL_INTERLOCK != 0 && !pair.iter().all(|g| g.pixel_interlock) {
        return Err("gpu_no_pixel_interlock".into());
    }
    if caps & Caps::INT64_IMAGE != 0 && !pair.iter().all(|g| g.int64_image) {
        return Err("gpu_no_int64_image".into());
    }
    if caps & Caps::INT64_ATOMICS != 0 && !pair.iter().all(|g| g.buffer_int64_atomics) {
        return Err("gpu_no_buffer_int64_atomics".into());
    }
    if caps & Caps::RAY_QUERY != 0 && !pair.iter().all(|g| g.ray_query) {
        return Err("gpu_no_ray_query".into());
    }
    if (caps & Caps::MESH_SHADING != 0 || module.stage == HwStage::Ms)
        && !pair.iter().all(|g| g.mesh_shader)
    {
        return Err("gpu_no_mesh_shader".into());
    }
    if module.stage == HwStage::Vs
        && let Some(req) = module.required_subgroup_size
    {
        for g in pair {
            let plan = g
                .caps
                .resolve_stage(vk::ShaderStageFlags::VERTEX, Some(req), None, false);
            if plan.required_subgroup_size != Some(req) {
                return Err(format!("vs_unsupported_subgroup_pin_{req}_{}", g.id.name));
            }
        }
    }
    fixture::admit_playtest_stage(module)
}

fn admit_module(module: &SpirvShader, stage: HwStage, paired: bool) -> Admission {
    let mut adm = Admission::default();
    if module.capabilities.0
        & (Caps::PIXEL_INTERLOCK | Caps::STENCIL_EXPORT | Caps::INT64_IMAGE | Caps::RAY_QUERY)
        != 0
    {
        adm.exclude(
            SkipReason::UnsupportedDeviceCapability,
            "unsupported device capability",
        );
    }
    if stage == HwStage::Vs
        && (!module.input_semantics.is_empty() || module.required_subgroup_size.is_some())
    {
        adm.exclude(
            SkipReason::VsFetchOrSubgroupPin,
            "VS needs a fetch layout or subgroup pin unavailable on RADV",
        );
    }
    adm.merge(fixture::admit_report(module, paired));
    adm
}

/// Validate both wave32 and wave64 SPIR-V modules strictly before evaluating capability or fixture exclusions.
fn validate_waves(
    m32: SpirvShader,
    m64: SpirvShader,
    stage: HwStage,
) -> Result<[SpirvShader; 2], PrepError> {
    if m32.stage != stage || m64.stage != stage {
        return Err(PrepError::failed(format!(
            "translation stage mismatch: expected {stage:?}, got wave32={:?} wave64={:?}",
            m32.stage, m64.stage
        )));
    }
    let v32 = oracle::spirv_val_strict(m32.spirv_bytes());
    let v64 = oracle::spirv_val_strict(m64.spirv_bytes());
    match (v32, v64) {
        (Ok(()), Ok(())) => {}
        (Err(e32), Ok(())) => return Err(PrepError::failed(format!("wave32 spirv-val: {e32}"))),
        (Ok(()), Err(e64)) => return Err(PrepError::failed(format!("wave64 spirv-val: {e64}"))),
        (Err(e32), Err(e64)) => {
            return Err(PrepError::failed(format!(
                "wave32 spirv-val: {e32}; wave64 spirv-val: {e64}"
            )));
        }
    }
    Ok([m32, m64])
}

/// Failures and exclusions of both wave modules, never short-circuited so later checks can still override a skip.
fn admit_waves(modules: &[SpirvShader; 2], stage: HwStage, paired: bool) -> Admission {
    let mut adm = Admission::default();
    adm.merge_wave_pair(
        &format!("{stage:?}"),
        admit_module(&modules[0], stage, paired),
        admit_module(&modules[1], stage, paired),
    );
    adm
}

fn validate_and_admit_waves(
    m32: SpirvShader,
    m64: SpirvShader,
    stage: HwStage,
    paired: bool,
) -> Result<[SpirvShader; 2], PrepError> {
    let modules = validate_waves(m32, m64, stage)?;
    admit_waves(&modules, stage, paired).into_result()?;
    Ok(modules)
}

/// The subgroup pins one wave mode's modules may take: every device `run_modes` runs that mode on must honour them.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct WavePins {
    pin32: u32,
    pin64: u32,
}

impl WavePins {
    /// `[wave32, wave64]` pins for the `Probe::pair` order: wave32 runs on the RTX and RADV, wave64 on RADV only; each device pins under `vesuvite-gpu`'s vendor policy (`shader_cache::target_pins`).
    fn of_pair(rtx: SubgroupSizeControlCaps, radv: SubgroupSizeControlCaps) -> [Self; 2] {
        use vesuvite_shader::emit_spirv::SubgroupPinStages as P;
        let (nv, amd) = (P::ALL.0, P::RADV_DEFAULT.0);
        let radv32 = amd & radv.pin_stage_mask(32);
        [
            Self { pin32: nv & rtx.pin_stage_mask(32) & radv32, pin64: 0 },
            Self { pin32: radv32, pin64: amd & radv.pin_stage_mask(64) },
        ]
    }

    /// `opts` for a translation at host width `wave`, which the translator lock supplies.
    fn options(self, wave: u32, opts: &vesuvite_shader::emit_spirv::SpirvOptions) -> vesuvite_shader::emit_spirv::SpirvOptions {
        use vesuvite_shader::emit_spirv::{SpirvOptions, SubgroupPinStages as P};
        SpirvOptions {
            host_wave: None,
            pinnable_subgroup_stages: Some(P(if wave == 32 { self.pin32 } else { self.pin64 })),
            pin32_stages: Some(P(self.pin32)),
            pin64_stages: Some(P(self.pin64)),
            ..*opts
        }
    }
}

type Translated = Result<(SpirvShader, vesuvite_shader::CompilerProvenance, vesuvite_shader::VerifiedProvenance), String>;

fn translate_stage_batch_parallel(
    items: &[(u64, &[u8])],
    opts: &vesuvite_shader::emit_spirv::SpirvOptions,
    pins: [WavePins; 2],
    dump_dir: Option<&std::ffi::OsStr>,
) -> (Vec<Translated>, Vec<Translated>) {
    let translate_wave = |wave: u32| -> Vec<Translated> {
        oracle::with_translator(wave, Some(fixture::HEAP), || {
            let token = oracle::locked_token();
            let wave_opts = pins[usize::from(wave == 64)].options(wave, opts);
            crate::gpu::parallel_map(items, |_, &(hash, bytes)| {
                let r = oracle::translate_selected_with_provenance_with(token, bytes, &wave_opts);
                if let Some(dir) = dump_dir {
                    // The container replays through `corpus-gate inspect --blob`, refused or not.
                    let write = |file: String, data: &[u8]| {
                        let path = std::path::Path::new(dir).join(file);
                        std::fs::write(&path, data)
                            .unwrap_or_else(|e| panic!("VSV_ORACLE_DUMP: write {}: {e}", path.display()));
                    };
                    write(format!("{hash:016x}.wave{wave}.dxbc"), bytes);
                    if let Ok((selected, _)) = &r {
                        write(format!("{hash:016x}.wave{wave}.v2.spv"), selected.value.shader.spirv_bytes());
                    }
                }
                match r {
                    Ok((selected, v2_prov)) => {
                        oracle::assert_console_v2(selected.compiler, &format!("{hash:016x} wave{wave}"));
                        corpus::verify_v2_provenance(&v2_prov)
                            .map_err(|e| format!("provenance (wave{wave}): {e}"))?;
                        Ok((selected.value.shader, selected.compiler, v2_prov))
                    }
                    Err(e) => Err(oracle::select_error_string(&e)),
                }
            })
        })
    };
    (translate_wave(32), translate_wave(64))
}

fn translate_pair(
    hash: u64,
    bytes: &[u8],
    stage: HwStage,
    caps: SpirvExtCaps,
    pins: [WavePins; 2],
) -> Result<([SpirvShader; 2], [vesuvite_shader::VerifiedProvenance; 2]), PrepError> {
    let dump_dir = std::env::var_os("VSV_ORACLE_DUMP");
    let (mut t32, mut t64) =
        translate_stage_batch_parallel(&[(hash, bytes)], &caps.options(), pins, dump_dir.as_deref());
    let (t32, t64) = (t32.remove(0), t64.remove(0));
    let (m32, p32, m64, p64) = match (t32, t64) {
        (Ok((a, _, pa)), Ok((b, _, pb))) => (a, pa, b, pb),
        (Err(e32), Ok(_)) => return Err(PrepError::failed(format!("wave32 translate: {e32}"))),
        (Ok(_), Err(e64)) => return Err(PrepError::failed(format!("wave64 translate: {e64}"))),
        (Err(e32), Err(e64)) => {
            return Err(PrepError::failed(format!(
                "wave32 translate: {e32}; wave64 translate: {e64}"
            )));
        }
    };
    validate_waves(m32, m64, stage).map(|modules| (modules, [p32, p64]))
}

fn translate_and_admit_pair(
    hash: u64,
    bytes: &[u8],
    stage: HwStage,
    paired: bool,
    caps: SpirvExtCaps,
    pins: [WavePins; 2],
) -> Result<([SpirvShader; 2], [vesuvite_shader::VerifiedProvenance; 2]), PrepError> {
    let (modules, provenances) = translate_pair(hash, bytes, stage, caps, pins)?;
    admit_waves(&modules, stage, paired).into_result()?;
    Ok((modules, provenances))
}

struct Validated {
    companion: Vec<u32>,
    layout: capture::Layout,
    fixture: fixture::Fixture,
}

/// Runs every validation on translated modules and merges them into `adm`, so a real failure always beats a skip.
fn validate_prepared(
    modules: &mut [SpirvShader; 2],
    provenances: Option<&[vesuvite_shader::VerifiedProvenance; 2]>,
    resources: &[vesuvite_shader::UsedResource],
    mut adm: Admission,
) -> Result<Validated, PrepError> {
    if !stage_interface_matches(&modules[0], &modules[1]) {
        adm.fail("wave modes disagree on graphics interface");
    }
    let companion = adm.absorb(capture::companion(&modules[0], &modules[1]).map_err(PrepError::failed));
    let layout = adm.absorb(mirror_stage_pair(modules));
    let stage_pair = match provenances {
        Some([p32, p64]) => (
            corpus::FixtureShader::V2(&modules[0], p32),
            corpus::FixtureShader::V2(&modules[1], p64),
        ),
        None => (
            corpus::FixtureShader::External(&modules[0]),
            corpus::FixtureShader::External(&modules[1]),
        ),
    };
    let fixture = adm.absorb(fixture::build_fixture_with_provenance(
        resources,
        &[stage_pair],
        SEED,
    ));
    adm.into_result()?;
    Ok(Validated {
        companion: companion.expect("validated companion"),
        layout: layout.expect("validated tap layout"),
        fixture: fixture.expect("validated fixture"),
    })
}

fn prepare(c: &Corpus, r: Record, caps: SpirvExtCaps, pins: [WavePins; 2]) -> Result<Prepared, PrepError> {
    let bytes = c.bytes(&r);
    let p = corpus::native(bytes).ok_or_else(|| PrepError::failed("missing native program"))?;
    if PINNED.contains(&r.hash) && p.stage != HwStage::Ps {
        return Err(PrepError::failed("wrong pinned stage"));
    }
    let (mut modules, provenances) = translate_pair(r.hash, bytes, p.stage, caps, pins)?;
    let mut adm = admit_waves(&modules, p.stage, false);
    if p.resources().any(|u| {
        u.kind == vesuvite_shader::ResourceType::Sampler
            && u.root != vesuvite_shader::RootType::ImmediateSampler
    }) {
        adm.exclude(SkipReason::NonStaticSampler, "non-static sampler");
    }
    let resources: Vec<_> = p.resources().copied().collect();
    let Validated {
        companion,
        layout,
        fixture,
    } = validate_prepared(&mut modules, Some(&provenances), &resources, adm)?;
    let a = &modules[0];
    let target = match p.stage {
        HwStage::Ps => {
            eprintln!("PS input tap {layout:?}");
            Target::Pixel {
                input_bytes: layout.bytes,
            }
        }
        HwStage::Vs => Target::Vertex,
        HwStage::Ms => Target::Mesh {
            varying_bytes: layout.total_cells * 4,
        },
        _ => return Err(PrepError::failed("not graphics")),
    };
    let floats = output_floats(a, &fixture, Some(&layout));
    if output_floats(&modules[1], &fixture, Some(&layout)) != floats {
        return Err(PrepError::failed(
            "wave modes disagree on output float typing",
        ));
    }
    Ok(Prepared {
        modules,
        companion,
        fixture,
        target,
        layout,
        floats,
    })
}

fn execute(p: Prepared, pair: &[Gpu; 2]) -> Result<judge::JudgeOutcome, ExecFailure> {
    let required = judge::manifest(&pair[0].id, &pair[1].id);
    let baseline = p.layout.baseline();
    eprintln!("{}", p.fixture.image_note());
    let runs = run_modes([&pair[0].id, &pair[1].id], [false, false], |gpu_idx, wave| {
        draw::run(
            &pair[gpu_idx],
            &p.modules[usize::from(wave == 64)],
            &p.companion,
            wave,
            &p.fixture,
            &baseline,
            REPEATS,
        )
    })?;
    let tap = (!matches!(p.target, Target::Pixel { .. })).then_some(&p.layout);
    runs.judge_with_tap(&required, p.target, &p.floats, tap)
        .map_err(|detail| ExecFailure {
            executed: [true, true],
            failed_gpu: None,
            detail,
        })
}

fn check_coverage(
    results: &BTreeMap<u64, bool>,
    coverage: &BTreeMap<&str, Vec<u64>>,
    sweep: usize,
) -> Vec<String> {
    let mut errors = Vec::new();
    for hash in PINNED {
        if results.get(&hash) != Some(&true) {
            errors.push(format!("missing verified pin {hash:016x}"))
        }
    }
    let names = REQUIRED
        .iter()
        .copied()
        .chain(coverage.keys().copied())
        .collect::<std::collections::BTreeSet<_>>();
    for name in names {
        let hashes = coverage.get(name).map(Vec::as_slice).unwrap_or(&[]);
        let count = hashes
            .iter()
            .copied()
            .filter(|hash| !PINNED.contains(hash) && results.get(hash) == Some(&true))
            .collect::<std::collections::BTreeSet<_>>()
            .len();
        if count != sweep || count != hashes.len() {
            errors.push(format!("quota {name} {count}/{sweep}"))
        }
    }
    errors
}

#[test]
fn real_graphics() {
    let cfg = config(|k| std::env::var_os(k).map(|v| v.to_string_lossy().into_owned())).unwrap();
    let Some(c) = load_corpus(&corpus::corpus_path(), cfg.strict)
        .unwrap_or_else(|e| panic!("graphics corpus: {e}"))
    else {
        eprintln!("graphics corpus absent");
        return;
    };
    let probe = Probe::open();
    let pair = match probe
        .as_ref()
        .map_err(|e| e.to_string())
        .and_then(|p| p.pair().map_err(|e| e.to_string()))
    {
        Ok(pair) => pair,
        Err(e) if !cfg.strict => {
            eprintln!("graphics oracle skipped, {e}");
            return;
        }
        Err(e) => panic!("strict graphics oracle: {e}"),
    };
    let mut ledger = judge::ledger::OracleLedger::new(vec![pair[0].profile(), pair[1].profile()]);
    let mut errors = Vec::new();
    let mut results = BTreeMap::new();
    let mut visit = |r: Record, pinned: bool| {
        let stage = corpus::native(c.bytes(&r)).map(|p| p.stage);
        let bucket = match stage {
            Some(HwStage::Ms) => judge::ledger::StageBucket::MsSingle,
            Some(HwStage::Vs) => judge::ledger::StageBucket::VsSingle,
            _ => judge::ledger::StageBucket::PsSingle,
        };
        ledger.add_expected(bucket, 1);
        let label = format!(
            "{:016x} {} seed={SEED}",
            r.hash,
            stage.map_or_else(|| "unknown".into(), |stage| format!("{stage:?}"))
        );
        if bucket.is_mesh() && !pair.iter().all(|g| g.mesh_shader) {
            if pinned {
                ledger.record_pre_draw_failed_all(
                    bucket,
                    &label,
                    "pinned mesh shader requires VK_EXT_mesh_shader on all GPUs",
                );
            } else {
                for (gpu_idx, gpu) in pair.iter().enumerate() {
                    if !gpu.mesh_shader {
                        ledger.record_skipped(gpu_idx, bucket, SkipReason::MissingMeshShaderExt);
                    } else {
                        ledger.record_pre_draw_failed(
                            gpu_idx,
                            bucket,
                            &label,
                            "peer GPU lacks VK_EXT_mesh_shader for dual-GPU mesh comparison",
                        );
                    }
                }
            }
            return false;
        }
        eprintln!("prepare {label}");
        let p = match prepare(&c, r, Gpu::common_spirv_caps(&pair), WavePins::of_pair(pair[0].caps, pair[1].caps)) {
            Ok(p) => p,
            Err(PrepError::Excluded { reason, detail }) => {
                eprintln!("exclude {label} ({}) {detail}", reason.label());
                if pinned {
                    ledger.record_pre_draw_failed_all(
                        bucket,
                        &label,
                        format!("pinned shader excluded ({}): {detail}", reason.label()),
                    );
                } else {
                    ledger.record_skipped_all(bucket, reason);
                }
                return false;
            }
            Err(PrepError::Failed(detail)) => {
                eprintln!("FAIL {label} prepare failed: {detail}");
                ledger.record_pre_draw_failed_all(bucket, &label, detail);
                return false;
            }
        };
        match execute(p, &pair) {
            Ok(out)
                if out.verdict == judge::EXACT
                    || out.verdict.starts_with(corpus::VENDOR_FP_TOLERATED) =>
            {
                let tap_note = out
                    .tap_summary
                    .as_ref()
                    .map_or(String::new(), |s| format!(" {}", s.format_short()));
                eprintln!(
                    "verified {label} {} repeats={REPEATS}x3{tap_note}",
                    out.verdict
                );
                ledger.record_compared_all(
                    bucket,
                    out.pixel_contributed,
                    out.stage_tap_contributed,
                );
                true
            }
            Ok(out) if out.verdict == judge::EMPTY && !pinned => {
                eprintln!("zero-coverage {label} executed draw produced no target contribution");
                ledger.record_zero_coverage_all(bucket);
                false
            }
            Ok(out) => {
                eprintln!("FAIL {label} {}", out.verdict);
                ledger.record_failed_all(bucket, label, out.verdict);
                false
            }
            Err(exec_err) => {
                eprintln!("FAIL {label} execution failed {}", exec_err.detail);
                record_exec_failure(&mut ledger, bucket, &label, "execution failed ", &exec_err);
                false
            }
        }
    };
    for hash in PINNED {
        let r = c
            .find(hash)
            .unwrap_or_else(|| panic!("missing pinned PS {hash:016x}"));
        results.insert(hash, visit(r, true));
    }
    let mut coverage = BTreeMap::new();
    if cfg.sweep > 0 {
        for (stratum, records) in census(&c) {
            let mut admitted = Vec::new();
            for r in records {
                if PINNED.contains(&r.hash) {
                    continue;
                }
                if *results.entry(r.hash).or_insert_with(|| visit(r, false)) {
                    admitted.push(r.hash)
                }
                if admitted.len() == cfg.sweep {
                    break;
                }
            }
            eprintln!(
                "admitted {stratum} {}/{} {}",
                admitted.len(),
                cfg.sweep,
                admitted
                    .iter()
                    .map(|h| format!("{h:016x}"))
                    .collect::<Vec<_>>()
                    .join(",")
            );
            coverage.insert(stratum, admitted);
        }
    }
    for g in &pair {
        g.flush_pipeline_cache();
    }
    let report = ledger.format_report();
    eprintln!("{report}");
    let required_buckets: &[judge::ledger::StageBucket] = if cfg.sweep > 0 {
        &[
            judge::ledger::StageBucket::MsSingle,
            judge::ledger::StageBucket::VsSingle,
            judge::ledger::StageBucket::PsSingle,
        ]
    } else {
        &[judge::ledger::StageBucket::PsSingle]
    };
    errors.extend(ledger.validate(required_buckets));
    errors.extend(check_coverage(&results, &coverage, cfg.sweep));
    assert!(errors.is_empty(), "{report}\n{}", errors.join("\n"));
}

#[test]
fn strict_rejects_overrides_and_reduced_sweeps() {
    let strict = |key: &str, value: &str| {
        config(|k| match k {
            "VSV_ORACLE_REQUIRE_CORPUS" | "VSV_ORACLE_REQUIRE_DUAL_GPU" => Some("1".into()),
            k if k == key => Some(value.to_string()),
            _ => None,
        })
    };
    for key in [
        "VSV_ORACLE_GFX_SEARCH",
        "VSV_ORACLE_GFX_ONLY",
        "VSV_ORACLE_CORPUS_SEARCH",
        "VSV_ORACLE_CORPUS_ONLY",
        "VSV_ORACLE_CORPUS_SWEEP",
    ] {
        for val in ["", "2", "no"] {
            assert!(strict(key, val).is_err(), "{key}={val}")
        }
    }
    for val in ["", "0", "1", "-1", "2.0", "bad"] {
        assert!(strict("VSV_ORACLE_GFX_SWEEP", val).is_err())
    }
    assert_eq!(strict("VSV_ORACLE_GFX_SWEEP", "2").unwrap().sweep, 2);
    assert_eq!(strict("VSV_ORACLE_GFX_SWEEP", "9").unwrap().sweep, 9);
    assert_eq!(config(|_| None).unwrap().sweep, 2);
}

#[test]
fn concurrent_graphics_translations_restore_all_limits() {
    use crate::asm::{op, sopp};
    use crate::container;
    use vesuvite_shader::emit_spirv::SpirvOptions;
    use oracle::{HeapLimits, with_translator};
    let bytes = container::container(&[sopp(op::S_ENDPGM, 0)], 64, 0);
    let before = with_translator(64, None, HeapLimits::current);
    std::thread::scope(|scope| {
        for n in 0..6 {
            let bytes = &bytes;
            scope.spawn(move || {
                let heap = HeapLimits {
                    view: 100 + n,
                    title: 1 + n,
                };
                let wave = if n % 2 == 0 { 32 } else { 64 };
                for _ in 0..32 {
                    with_translator(wave, Some(heap), || {
                        std::thread::yield_now();
                        assert_eq!(HeapLimits::current(), heap);
                        let selected = oracle::translate_selected_already_locked(bytes, &SpirvOptions::default())
                            .unwrap_or_else(|e| panic!("wave{wave}: {e}"));
                        assert_eq!(selected.compiler, vesuvite_shader::CompilerProvenance::V2);
                        let id = selected
                            .translation_identity
                            .as_ref()
                            .unwrap_or_else(|| panic!("wave{wave}: missing v2 translation identity"));
                        assert_eq!(
                            id.options.target.default_width,
                            vesuvite_shader::v2::ir::Width::from_lanes(wave).unwrap(),
                            "wave{wave}: translation identity target width mismatch"
                        );
                    });
                    assert_eq!(with_translator(wave, None, HeapLimits::current), before);
                }
            });
        }
    });
}

fn compile_glsl_test(stage: &str, source: &str) -> Vec<u32> {
    use std::io::Write;
    use std::process::{Command, Stdio};
    let mut child = Command::new("glslc")
        .args([
            &format!("-fshader-stage={stage}"),
            "--target-env=vulkan1.3",
            "-o",
            "-",
            "-",
        ])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    child
        .stdin
        .take()
        .unwrap()
        .write_all(source.as_bytes())
        .unwrap();
    let out = child.wait_with_output().unwrap();
    assert!(
        out.status.success(),
        "glslc failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    oracle::spirv_val_strict(&out.stdout).unwrap();
    out.stdout
        .chunks_exact(4)
        .map(|b| u32::from_le_bytes(b.try_into().unwrap()))
        .collect()
}

fn synthetic_mesh_shader(with_clip: bool) -> SpirvShader {
    let mut s = capture::test_vertex();
    s.stage = HwStage::Ms;
    s.mesh_info = Some(vesuvite_shader::emit_spirv::SpirvMeshInfo {
        max_vertices: 3,
        max_primitives: 1,
        topology: 2,
    });
    s.output_semantics.clear();
    s.prim_output_semantics.clear();
    let clip_decl = if with_clip {
        "float gl_ClipDistance[2];"
    } else {
        ""
    };
    let clip_store = if with_clip {
        "gl_MeshVerticesEXT[0].gl_ClipDistance = float[2](0.25, 0.75);"
    } else {
        ""
    };
    let src = format!(
        r#"#version 460
#extension GL_EXT_mesh_shader : require
layout(local_size_x=1) in;
layout(triangles, max_vertices=3, max_primitives=1) out;
out gl_MeshPerVertexEXT {{
    vec4 gl_Position;
    {clip_decl}
}} gl_MeshVerticesEXT[];
void main() {{
    SetMeshOutputsEXT(3, 1);
    gl_MeshVerticesEXT[0].gl_Position = vec4(1.0, 2.0, 0.5, 1.0);
    {clip_store}
    gl_PrimitiveTriangleIndicesEXT[0] = uvec3(0, 1, 2);
    gl_MeshPrimitivesEXT[0].gl_CullPrimitiveEXT = false;
}}
"#
    );
    s.spirv = compile_glsl_test("mesh", &src);
    s
}

#[test]
fn unified_tap_layout_float_mask_covers_builtin_members_and_rejects_unwritten_and_meta() {
    use crate::{device::DeviceId, draw::Batch};
    use vesuvite_shader::emit_spirv::types::builtin;

    let mut s = synthetic_mesh_shader(true);
    let planned = capture::plan(&s).unwrap();
    let layout = capture::mirror(&mut s).unwrap();
    assert_eq!(planned, layout);

    let pos = layout
        .fields
        .iter()
        .find(|f| f.builtin == Some(builtin::POSITION))
        .expect("Position discovered by rewriter");
    let clip = layout
        .fields
        .iter()
        .find(|f| f.builtin == Some(builtin::CLIP_DISTANCE))
        .expect("ClipDistance discovered by rewriter");
    let cull = layout
        .fields
        .iter()
        .find(|f| f.builtin == Some(builtin::CULL_PRIMITIVE_EXT))
        .expect("CullPrimitiveEXT");
    let mask = layout.float_mask();
    for c in 0..4 {
        assert!(mask[layout.cell_index(pos, 0, c).unwrap()]);
        assert!(!mask[layout.cell_index(pos, 1, c).unwrap()]);
    }
    for c in 0..2 {
        assert!(mask[layout.cell_index(clip, 0, c).unwrap()]);
        assert!(!mask[layout.cell_index(clip, 2, c).unwrap()]);
    }
    assert!(!mask[layout.cell_index(cull, 0, 0).unwrap()]);
    assert!(mask[layout.presence_word_offset..].iter().all(|&b| !b));

    let one = 1f32.to_bits();
    let ids = [0, 1].map(|index| DeviceId {
        index,
        uuid: [index as u8; 16],
        name: format!("GPU{index}"),
    });
    let expected = judge::manifest(&ids[0], &ids[1]);
    let base = layout.baseline();
    let write_u32 = |buf: &mut [u8], off: usize, v: u32| {
        buf[off..off + 4].copy_from_slice(&v.to_le_bytes());
    };
    let mut radv = base.clone();
    for c in 0..4 {
        write_u32(&mut radv, layout.data_byte_offset(pos, 0, c).unwrap(), one);
        write_u32(&mut radv, layout.presence_byte_offset(pos, 0, c).unwrap(), 1);
    }
    for c in 0..2 {
        write_u32(&mut radv, layout.data_byte_offset(clip, 0, c).unwrap(), one);
        write_u32(&mut radv, layout.presence_byte_offset(clip, 0, c).unwrap(), 1);
    }
    write_u32(&mut radv, layout.data_byte_offset(cull, 0, 0).unwrap(), 0);
    write_u32(&mut radv, layout.presence_byte_offset(cull, 0, 0).unwrap(), 1);
    let meta_off = layout.mesh_counts_byte_offset().unwrap();
    write_u32(&mut radv, meta_off, 3);
    write_u32(&mut radv, meta_off + 4, 1);
    write_u32(&mut radv, meta_off + 8, 1);

    let verdict_for = |rtx: Vec<u8>| {
        let mut runs = Runs::default();
        for (device, wave, frame) in [(&ids[0], 32, &rtx), (&ids[1], 64, &radv), (&ids[1], 32, &radv)] {
            let b = Batch {
                baseline: vec![base.clone()],
                outputs: vec![vec![frame.clone()]; REPEATS],
            };
            runs.add(device, wave, b).unwrap();
        }
        runs.judge_with_tap(
            &expected,
            Target::Mesh {
                varying_bytes: layout.total_cells * 4,
            },
            &[mask.clone()],
            Some(&layout),
        )
        .unwrap()
        .verdict
    };

    let mut rtx_clip_ulp = radv.clone();
    write_u32(
        &mut rtx_clip_ulp,
        layout.data_byte_offset(clip, 0, 1).unwrap(),
        one + 1,
    );
    assert!(
        verdict_for(rtx_clip_ulp).starts_with("VENDOR FP TOLERATED (max_ulp=1,"),
        "written ClipDistance cell discovered by rewriter must receive f32 tolerance"
    );

    let mut rtx_unwritten_row = radv.clone();
    write_u32(&mut rtx_unwritten_row, layout.data_byte_offset(pos, 1, 0).unwrap(), one + 1);
    write_u32(&mut rtx_unwritten_row, layout.presence_byte_offset(pos, 1, 0).unwrap(), 1);
    assert!(
        verdict_for(rtx_unwritten_row).starts_with("VENDOR SPLIT"),
        "row skipped by constant-row store stays bit-exact"
    );

    let mut rtx_cull_diff = radv.clone();
    write_u32(&mut rtx_cull_diff, layout.data_byte_offset(cull, 0, 0).unwrap(), 1);
    assert!(verdict_for(rtx_cull_diff).starts_with("VENDOR SPLIT"));
}

#[test]
fn validate_and_admit_waves_validates_both_modules_before_exclusions_and_catches_asymmetry() {
    let valid_ms = synthetic_mesh_shader(false);
    let mut bad_spv = valid_ms.clone();
    bad_spv.spirv.push(0xdead_beef);
    bad_spv.capabilities.0 |= Caps::RAY_QUERY;
    assert!(
        matches!(
            validate_and_admit_waves(bad_spv.clone(), valid_ms.clone(), HwStage::Ms, true),
            Err(PrepError::Failed(ref msg)) if msg.contains("wave32 spirv-val")
        ),
        "invalid SPIR-V must fail before any capability exclusion is accepted"
    );

    let mut excluded_w32 = valid_ms.clone();
    excluded_w32.capabilities.0 |= Caps::RAY_QUERY;
    assert!(
        matches!(
            validate_and_admit_waves(excluded_w32.clone(), bad_spv, HwStage::Ms, true),
            Err(PrepError::Failed(ref msg)) if msg.contains("wave64 spirv-val")
        ),
        "must not short-circuit on wave32 exclusion before validating wave64"
    );

    assert!(
        matches!(
            validate_and_admit_waves(excluded_w32.clone(), valid_ms.clone(), HwStage::Ms, true),
            Err(PrepError::Failed(ref msg)) if msg.contains("asymmetric wave exclusion")
        ),
        "asymmetric wave exclusion must fail loudly"
    );

    let mut excluded_w64 = valid_ms.clone();
    excluded_w64.capabilities.0 |= Caps::RAY_QUERY;
    let mut excluded_and_bad_w64 = excluded_w64.clone();
    excluded_and_bad_w64.user_data.push(vesuvite_shader::emit::UserData {
        index: 0,
        slot: 0,
        root: vesuvite_shader::RootType::Other(0xffff),
        dword: 0,
    });
    assert!(
        matches!(
            validate_and_admit_waves(excluded_w32.clone(), excluded_and_bad_w64, HwStage::Ms, true),
            Err(PrepError::Failed(ref msg)) if msg.contains("wave64")
        ),
        "wave64 admit failure must beat capability exclusions on both waves"
    );
    assert!(matches!(
        validate_and_admit_waves(excluded_w32, excluded_w64, HwStage::Ms, true),
        Err(PrepError::Excluded {
            reason: SkipReason::UnsupportedDeviceCapability,
            ..
        })
    ));

    let mut asym_pair = [synthetic_mesh_shader(true), synthetic_mesh_shader(false)];
    assert!(
        matches!(
            mirror_stage_pair(&mut asym_pair),
            Err(PrepError::Failed(ref msg)) if msg.contains("disagree on stage-export tap layout")
        ),
        "deterministic wave32/wave64 tap layout mismatch must fail closed"
    );
}

#[test]
fn first_real_failure_wins_over_fixture_skip_in_both_width_orders() {
    use vesuvite_shader::emit::UserData;
    let tables = |mut s: SpirvShader, n: u8| {
        s.user_data = (0..n)
            .map(|slot| UserData {
                index: u32::from(slot),
                slot,
                root: vesuvite_shader::RootType::Table,
                dword: 0,
            })
            .collect();
        s
    };
    let skip_cap = |mut s: SpirvShader| {
        s.capabilities.0 |= Caps::RAY_QUERY;
        s
    };
    let bad_root = |mut s: SpirvShader| {
        s.user_data.push(UserData {
            index: 9,
            slot: 0,
            root: vesuvite_shader::RootType::Other(0xffff),
            dword: 0,
        });
        s
    };
    // With two tables a pick by an unknown number leaves the fixture unproven.
    let fixture_skip = |s: SpirvShader| tables(s, 2);
    let picks = [0; 2].map(fixture::dynamic_table_pick);
    let run = |m32: SpirvShader, m64: SpirvShader, picking: bool| {
        let mut modules = [m32, m64];
        let adm = admit_waves(&modules, HwStage::Ms, true);
        validate_prepared(&mut modules, picking.then_some(&picks), &[], adm).map(|_| ())
    };
    let base = synthetic_mesh_shader(false);

    assert!(matches!(
        run(skip_cap(fixture_skip(base.clone())), skip_cap(fixture_skip(base.clone())), true),
        Err(PrepError::Excluded { .. })
    ), "skips alone stay skips");
    assert!(matches!(
        run(skip_cap(base.clone()), skip_cap(base.clone()), false),
        Err(PrepError::Excluded { reason: SkipReason::UnsupportedDeviceCapability, .. })
    ));
    assert!(matches!(
        run(fixture_skip(base.clone()), fixture_skip(base.clone()), true),
        Err(PrepError::Excluded { reason: SkipReason::TableIsolationUnproven, .. })
    ));

    let five = |s: SpirvShader| skip_cap(tables(s, 5));
    assert!(matches!(
        run(five(base.clone()), five(base.clone()), false),
        Err(PrepError::Failed(ref msg)) if msg.contains("descriptor tables")
    ), "a fixture failure must not hide behind an admission skip");

    let skipped_fixture_skip = |s: SpirvShader| skip_cap(fixture_skip(s));
    let failing = |s: SpirvShader| bad_root(skipped_fixture_skip(s));
    for (label, m32, m64) in [
        ("wave64", skipped_fixture_skip(base.clone()), failing(base.clone())),
        ("wave32", failing(base.clone()), skipped_fixture_skip(base.clone())),
    ] {
        match run(m32, m64, true) {
            Err(PrepError::Failed(msg)) => {
                assert!(msg.contains(label), "{label}: {msg}");
                assert!(!msg.contains("table isolation"), "{label}: {msg}");
            }
            other => panic!("{label}: admission failure must beat both skips, got {other:?}"),
        }
    }
}

#[test]
fn load_corpus_distinguishes_missing_file_from_io_and_parse_errors() {
    let manifest_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    let absent = manifest_dir.join("__definitely_missing_oracle_corpus__.bin");
    assert!(load_corpus(&absent, false).unwrap().is_none());
    assert!(load_corpus(&absent, true).is_err());
    assert!(
        load_corpus(manifest_dir, false).is_err(),
        "directory read error must fail closed even when corpus is optional"
    );
    let not_corpus = manifest_dir.join("Cargo.toml");
    assert!(
        load_corpus(&not_corpus, false).is_err(),
        "malformed corpus bytes must fail closed even when corpus is optional"
    );
}

#[test]
fn coverage_requires_all_pins_and_distinct_verified_sweep_candidates() {
    let mut verified = PINNED
        .into_iter()
        .chain([1, 2])
        .map(|h| (h, true))
        .collect::<BTreeMap<_, _>>();
    let mut coverage = REQUIRED
        .iter()
        .map(|&name| (name, vec![1, 2]))
        .collect::<BTreeMap<_, _>>();
    assert!(check_coverage(&verified, &coverage, 2).is_empty());
    for pin in PINNED {
        verified.insert(pin, false);
        assert!(!check_coverage(&verified, &coverage, 2).is_empty());
        verified.insert(pin, true);
    }
    for &name in REQUIRED {
        coverage.remove(name);
        assert!(!check_coverage(&verified, &coverage, 2).is_empty());
        for bad in [vec![1, 1], vec![1, PINNED[0]], vec![1, 3]] {
            coverage.insert(name, bad);
            assert!(!check_coverage(&verified, &coverage, 2).is_empty());
        }
        coverage.insert(name, vec![1, 2]);
    }
}

#[test]
fn classifies_graphics_strata_from_decoded_programs() {
    use crate::asm::op::*;
    use crate::{asm::*, container::*};
    let classify = |bytes: Vec<u8>| strata(&corpus::native(&bytes).unwrap()).unwrap();
    let local = Asm::new().finish();
    assert_eq!(classify(vs_container(&local, false)), ["Vs.local"]);
    assert_eq!(classify(ps_container(&local, 0, 0)), ["Ps.local"]);
    assert_eq!(
        classify(ms_container(&local, 64, 3, 1, 0, 3, true, false)),
        ["Ms.local", "Ms.no-lds", "Ms.static"]
    );
    let mut a = Asm::new();
    a.push(vop1(V_READFIRSTLANE_B32, 2, v(0)));
    a.push(s_sendmsg(GS_ALLOC_REQ));
    a.push2(exp(EXP_PRIM, [0; 4], 1, true, false));
    let cross = a.finish();
    assert_eq!(classify(vs_container(&cross, false)), ["Vs.cross"]);
    assert_eq!(
        classify(ms_container(&cross, 64, 3, 1, 512, 3, true, false)),
        ["Ms.cross", "Ms.lds", "Ms.alloc"]
    );
    let mut a = Asm::new();
    a.push(vop1(V_MOV_B32, 1, 0xfa));
    a.push(dpp_word(0, quad_ctrl([1, 0, 3, 2]), false, 15, 15));
    a.push2(global(GLOBAL_STORE_DWORD, 1, 0, 0, 0));
    assert_eq!(
        classify(ps_container(&a.finish(), 0, 64)),
        [
            "Ps.cross",
            "Ps.quad",
            "Ps.derivative",
            "Ps.discard",
            "Ps.uav"
        ]
    );
}

#[test]
fn runner_draw_error_books_pre_submit_as_pre_draw_failed_and_post_submit_as_executed_failed() {
    use crate::device::DeviceId;
    use crate::draw::{Batch, DrawError};
    use crate::judge::ledger::{GpuProfile, OracleLedger, StageBucket};

    let ids = [
        DeviceId { index: 0, uuid: [1; 16], name: "RTX 4090".into() },
        DeviceId { index: 1, uuid: [2; 16], name: "RADV".into() },
    ];
    let make_ledger = || {
        let mut l = OracleLedger::new(vec![
            GpuProfile { id: ids[0].clone(), mesh_shader: true, wave_modes: vec![32] },
            GpuProfile { id: ids[1].clone(), mesh_shader: true, wave_modes: vec![64, 32] },
        ]);
        l.set_expected(StageBucket::MsSingle, 1);
        l
    };
    let ok_batch = || Batch {
        baseline: vec![vec![0; 4]],
        outputs: vec![vec![vec![1; 4]]; REPEATS],
    };

    let err = run_modes([&ids[0], &ids[1]], [false, false], |_, _| {
        Err(DrawError::PreSubmit("graphics pipeline: ERROR_OUT_OF_HOST_MEMORY".into()))
    })
    .err()
    .unwrap();
    assert_eq!(err.executed, [false, false]);
    let mut pre = make_ledger();
    record_exec_failure(&mut pre, StageBucket::MsSingle, "shader A", "execution failed ", &err);
    let rtx = &pre.gpus[0].buckets[&StageBucket::MsSingle];
    let radv = &pre.gpus[1].buckets[&StageBucket::MsSingle];
    assert_eq!((rtx.executed, rtx.failed, rtx.pre_draw_failed), (0, 0, 1));
    assert_eq!((radv.executed, radv.failed, radv.pre_draw_failed), (0, 0, 1));
    let errs = pre.validate(&[]);
    assert!(!errs.iter().any(|e| e.contains("accounting mismatch")), "{errs:?}");

    let err = run_modes([&ids[0], &ids[1]], [false, false], |_, _| {
        Err(DrawError::PostSubmit("wait: TIMEOUT".into()))
    })
    .err()
    .unwrap();
    assert_eq!(err.executed, [true, false]);
    let mut post = make_ledger();
    record_exec_failure(&mut post, StageBucket::MsSingle, "shader B", "execution failed ", &err);
    let rtx = &post.gpus[0].buckets[&StageBucket::MsSingle];
    let radv = &post.gpus[1].buckets[&StageBucket::MsSingle];
    assert_eq!((rtx.executed, rtx.failed, rtx.pre_draw_failed), (1, 1, 0));
    assert_eq!((radv.executed, radv.failed, radv.pre_draw_failed), (0, 0, 1));
    let errs = post.validate(&[]);
    assert!(!errs.iter().any(|e| e.contains("accounting mismatch")), "{errs:?}");

    let err = run_modes([&ids[0], &ids[1]], [false, false], |gpu_idx, _| {
        if gpu_idx == 0 {
            Ok(ok_batch())
        } else {
            Err(DrawError::PreSubmit("cannot pin Some(64)".into()))
        }
    })
    .err()
    .unwrap();
    assert_eq!(err.executed, [true, false]);
    let mut radv_pre = make_ledger();
    record_exec_failure(&mut radv_pre, StageBucket::MsSingle, "shader C", "execution failed ", &err);
    let rtx = &radv_pre.gpus[0].buckets[&StageBucket::MsSingle];
    let radv = &radv_pre.gpus[1].buckets[&StageBucket::MsSingle];
    assert_eq!((rtx.executed, rtx.failed, rtx.pre_draw_failed), (1, 1, 0));
    assert_eq!((radv.executed, radv.failed, radv.pre_draw_failed), (0, 0, 1));

    let err = run_modes([&ids[0], &ids[1]], [false, false], |gpu_idx, wave| {
        if gpu_idx == 0 || wave == 64 {
            Ok(ok_batch())
        } else {
            Err(DrawError::PreSubmit("w32 pipeline failed".into()))
        }
    })
    .err()
    .unwrap();
    assert_eq!(err.executed, [true, true]);
    let mut radv_w32_pre = make_ledger();
    record_exec_failure(&mut radv_w32_pre, StageBucket::MsSingle, "shader D", "execution failed ", &err);
    let radv = &radv_w32_pre.gpus[1].buckets[&StageBucket::MsSingle];
    assert_eq!((radv.executed, radv.failed, radv.pre_draw_failed), (1, 1, 0));
}

#[test]
fn run_modes_overlaps_the_two_gpus_and_keeps_each_gpus_mode_order() {
    use crate::device::DeviceId;
    use crate::draw::{Batch, DrawError};
    use std::sync::{Condvar, Mutex};
    use std::time::Duration;
    let ids = [
        DeviceId { index: 0, uuid: [1; 16], name: "RTX 4090".into() },
        DeviceId { index: 1, uuid: [2; 16], name: "RADV".into() },
    ];
    let arrived = (Mutex::new(0usize), Condvar::new());
    let order = Mutex::new(Vec::new());
    let runs = run_modes([&ids[0], &ids[1]], [false, false], |gpu_idx, wave| {
        order.lock().unwrap().push((gpu_idx, wave));
        if (gpu_idx, wave) != (1, 32) {
            let (count, cv) = &arrived;
            let mut n = count.lock().unwrap();
            *n += 1;
            cv.notify_all();
            let (n, timeout) = cv.wait_timeout_while(n, Duration::from_secs(10), |n| *n < 2).unwrap();
            if timeout.timed_out() {
                return Err(DrawError::PreSubmit(format!("gpu {gpu_idx} w{wave} ran alone ({} arrived)", *n)));
            }
        }
        Ok(Batch { baseline: vec![vec![0; 4]], outputs: vec![vec![vec![1; 4]]; REPEATS] })
    });
    assert!(runs.is_ok(), "RTX w32 and RADV w64 must be in flight together: {:?}", runs.err().map(|e| e.detail));
    let order = order.into_inner().unwrap();
    let radv: Vec<_> = order.iter().filter(|(g, _)| *g == 1).collect();
    assert_eq!(radv, [&(1, 64), &(1, 32)], "each GPU keeps its own mode order");
}

#[path = "gameplay_pairs.rs"]
mod gameplay_pairs;
