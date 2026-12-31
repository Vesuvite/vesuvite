use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::path::Path;
use std::time::Instant;

use vesuvite_shader::emit_spirv::{
    SpirvCapabilities as Caps, SpirvShader, link_stage_io, remap_dxc_spirv, types::op,
};
use vesuvite_shader::gfx10::{self, Fields};
use vesuvite_shader::native::StageIo;
use vesuvite_shader::{HwStage, NativeProgram, UsedResource, VerifiedProvenance};

use crate::capture::{self, SamplerHeapUsage};
use crate::corpus_diff::{self as corpus, FixtureShader, VENDOR_FP_TOLERATED};
use crate::device::{Gpu, Probe};
use crate::draw::{self, DrawError, PlaytestBatch};
use crate::fixture::{self, PLAYTEST_HEAP, SamplerHeapMode};
use crate::judge::{self, DetailedDiff, REPEATS as DEFAULT_REPEATS, Runs, Target};
use crate::oracle;
use crate::runner::{self, TargetTranslationSpec};

use super::checkpoint::{CheckpointStore, DiffMetrics, PipelineRecord, VerdictKind};
use super::manifest::{FastCatalogs, PipelineKind, PlaytestEntry, hex16};

const DEFAULT_SEEDS: u64 = 8;
const CHUNK_SIZE: usize = 64;
const MAX_HANG_RECOVERIES: usize = 32;
const DEFAULT_REPLACE_DIR: &str = "/opt/vesuvite-lab/target/shader-replace-spv";
const REPLACE_HEAP_VIEW: u32 = 606_783;
const REPLACE_TITLE_LIMIT: u32 = 606_782;
const REPLACE_HEAP_LIMIT: u32 = 999_999;

pub(super) fn env_repeats() -> usize {
    std::env::var("VSV_PLAYTEST_REPEATS")
        .ok()
        .and_then(|s| s.trim().parse::<usize>().ok())
        .filter(|&n| n >= 1)
        .unwrap_or(DEFAULT_REPEATS)
}

pub(super) fn env_seeds() -> u64 {
    std::env::var("VSV_PLAYTEST_SEEDS")
        .ok()
        .and_then(|s| s.trim().parse::<u64>().ok())
        .filter(|&n| n >= 1)
        .unwrap_or(DEFAULT_SEEDS)
}

#[derive(Clone)]
struct CachedStage {
    resources: Vec<UsedResource>,
    isa_tags: Vec<String>,
    stage_io: StageIo,
    modules: [SpirvShader; 3],
    provenances: [VerifiedProvenance; 3],
    sampler_usage: SamplerHeapUsage,
}

#[derive(Clone)]
struct MirroredFirst {
    modules: [SpirvShader; 3],
    tap: capture::Layout,
}

enum WorkItem<'a> {
    Graphics(&'a PlaytestEntry),
    Replacement(&'a PlaytestEntry),
}

impl<'a> WorkItem<'a> {
    fn entry(&self) -> &'a PlaytestEntry {
        match self {
            Self::Graphics(e) | Self::Replacement(e) => e,
        }
    }
}

fn is_graphics_kind(kind: PipelineKind) -> bool {
    matches!(
        kind,
        PipelineKind::VertexPixel
            | PipelineKind::MeshPixel
            | PipelineKind::MeshDepthOnly
            | PipelineKind::VertexDepthOnly
    )
}

fn native_isa_tags(p: &NativeProgram) -> Vec<String> {
    let mut tags = Vec::new();
    if !p.wave64 {
        tags.push("wave32_console".to_string());
    }
    let mut cross = false;
    let mut lds = matches!(&p.io, StageIo::Ms(m) if m.lds_bytes > 0);
    if let Ok(insts) = gfx10::decode(&p.code) {
        for i in insts {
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
            if let Fields::Valu(ref v) = i.fields(p.wave64) {
                cross |= v.dpp.is_some();
            }
            lds |= name.starts_with("ds_") && !name.contains("permute") && !name.contains("swizzle");
        }
    }
    if cross {
        tags.push("lane_pairs".to_string());
    }
    if lds {
        tags.push("lds".to_string());
    }
    tags
}

fn collect_feature_tags(
    kind: PipelineKind,
    first: Option<&CachedStage>,
    pixel: Option<&CachedStage>,
    first_mod: Option<&SpirvShader>,
    pixel_mod: Option<&SpirvShader>,
    sampler_usage: SamplerHeapUsage,
    depth: bool,
    replaced: bool,
) -> Vec<String> {
    let mut set = BTreeSet::new();
    match kind {
        PipelineKind::MeshPixel => {
            set.insert("ms_ps".to_string());
        }
        PipelineKind::VertexPixel => {
            set.insert("vs_ps".to_string());
        }
        PipelineKind::MeshDepthOnly => {
            set.insert("ms_depth_only".to_string());
        }
        PipelineKind::VertexDepthOnly => {
            set.insert("vs_depth_only".to_string());
        }
        PipelineKind::ReplacePixel => {
            set.insert("vs_ps".to_string());
            set.insert("replaced".to_string());
        }
        _ => {}
    }
    if replaced {
        set.insert("replaced".to_string());
    }
    if depth {
        set.insert("depth_output".to_string());
    }
    for st in first.into_iter().chain(pixel) {
        for t in &st.isa_tags {
            set.insert(t.clone());
        }
    }
    for m in first_mod.into_iter().chain(pixel_mod) {
        if m.lds_meetings != [0, 0] {
            set.insert("split_exchange".to_string());
        }
        if m.capabilities.0 & Caps::RAY_QUERY != 0 {
            set.insert("rt".to_string());
        }
        if m.capabilities.0 & Caps::PIXEL_INTERLOCK != 0 {
            set.insert("interlock".to_string());
        }
        if m.capabilities.0 & Caps::INT64_IMAGE != 0 {
            set.insert("int64_image".to_string());
        }
        if m.capabilities.0 & Caps::STENCIL_EXPORT != 0 {
            set.insert("stencil_export".to_string());
        }
        if m.stage == HwStage::Vs && !m.input_semantics.is_empty() {
            set.insert("vs_vertex_fetch".to_string());
        }
    }
    match sampler_usage {
        SamplerHeapUsage::None => {}
        SamplerHeapUsage::NonCompareOnly => {
            set.insert("sampler_heap".to_string());
        }
        SamplerHeapUsage::CompareOnly => {
            set.insert("sampler_heap".to_string());
            set.insert("sampler_heap_dref".to_string());
        }
        SamplerHeapUsage::Mixed => {
            set.insert("sampler_heap".to_string());
            set.insert("sampler_heap_dref".to_string());
            set.insert("sampler_heap_dref_split".to_string());
        }
    }
    set.into_iter().collect()
}

fn to_diff_metrics(d: &DetailedDiff) -> DiffMetrics {
    DiffMetrics {
        split_class: d.split_class.clone(),
        rtx32_eq_radv64: d.rtx32_eq_radv64,
        rtx32_eq_radv32: d.rtx32_eq_radv32,
        radv64_eq_radv32: d.radv64_eq_radv32,
        max_ulp: d.max_ulp,
        max_abs_diff: d.max_abs_diff,
        has_nan_or_inf_diff: d.has_nan_or_inf_diff,
        has_huge_hdr_diff: d.has_huge_hdr_diff,
        has_zero_vs_nonzero: d.has_zero_vs_nonzero,
        has_sign_flip: d.has_sign_flip,
        first_diff_region: d.first_diff_region.clone(),
        concrete_samples: d.concrete_samples.clone(),
        unstable_modes: d.unstable_modes.clone(),
    }
}

fn make_record(
    entry: &PlaytestEntry,
    verdict: VerdictKind,
    reason: String,
    elapsed_ms: u64,
    feature_tags: Vec<String>,
    modes_run: Vec<String>,
    detail: String,
) -> PipelineRecord {
    PipelineRecord {
        id: entry.id.clone(),
        kind: entry.kind,
        label: entry.label.clone(),
        rank: entry.rank,
        gpu_us_total: entry.gpu_us_total,
        invocations: entry.invocations,
        first_hash: hex16(entry.first_hash),
        pixel_hash: entry.pixel_hash.map(hex16),
        verdict,
        reason,
        selected_seed: None,
        written_regions: 0,
        written_region_names: Vec::new(),
        total_regions: 0,
        pixel_contributed: false,
        depth_contributed: false,
        uav_contributed: false,
        stage_tap_contributed: false,
        loop_cap_hits: 0,
        elapsed_ms,
        diff: DiffMetrics::default(),
        feature_tags,
        modes_run,
        detail,
    }
}

fn resolve_replacement_hashes(
    entry: &PlaytestEntry,
    all_entries: &[PlaytestEntry],
) -> Result<(u64, u64), String> {
    if let Some(ps_hash) = entry.pixel_hash {
        return Ok((entry.first_hash, ps_hash));
    }
    let ps_hash = entry.first_hash;
    if let Some(vs_entry) = all_entries
        .iter()
        .find(|e| e.kind == PipelineKind::VertexPixel && e.pixel_hash == Some(ps_hash))
    {
        return Ok((vs_entry.first_hash, ps_hash));
    }
    let known_vs = match ps_hash {
        0xc3f6_5a5e_b6b8_cbb3 => Some(0x0229_2650_8d7a_a8ba),
        0x7c64_9c42_2f62_08e4 => Some(0x7aff_bd5b_baa8_30f3),
        _ => None,
    };
    known_vs
        .map(|vs| (vs, ps_hash))
        .ok_or_else(|| format!("cannot find paired VS for pixel replacement {ps_hash:016x}"))
}

fn patch_replacement_heap_constants(words: &[u32]) -> Vec<u32> {
    let heap_view = PLAYTEST_HEAP.title + 1;
    let title_limit = PLAYTEST_HEAP.title;
    let heap_limit = PLAYTEST_HEAP.view;
    let mut out = words.to_vec();
    let mut u32_types = Vec::new();
    let mut i = 5usize;
    while i < out.len() {
        let wc = (out[i] >> 16) as usize;
        if wc == 0 || i + wc > out.len() {
            break;
        }
        let opcode = (out[i] & 0xffff) as u16;
        if opcode == op::TYPE_INT && wc == 4 && out[i + 2] == 32 && out[i + 3] == 0 {
            u32_types.push(out[i + 1]);
        } else if opcode == op::CONSTANT && wc == 4 && u32_types.contains(&out[i + 1]) {
            out[i + 3] = match out[i + 3] {
                REPLACE_HEAP_VIEW => heap_view,
                REPLACE_TITLE_LIMIT => title_limit,
                REPLACE_HEAP_LIMIT => heap_limit,
                v => v,
            };
        }
        i += wc;
    }
    out
}

fn remap_replacement_ps_input_semantics(
    input_semantics: &mut [vesuvite_shader::emit_spirv::IoSemantic],
    ps_vars: &BTreeMap<(u32, u32), u32>,
) {
    let all_exact = input_semantics
        .iter()
        .filter(|sem| sem.kind == 0 && sem.var_id != 0)
        .all(|sem| ps_vars.contains_key(&(sem.location, u32::from(sem.component))));

    let ordered_vars: Vec<((u32, u32), u32)> = ps_vars.iter().map(|(&k, &v)| (k, v)).collect();
    let mut assigned_by_orig_var: BTreeMap<u32, ((u32, u32), u32)> = BTreeMap::new();
    let mut used_vars: HashSet<u32> = HashSet::new();
    let mut ordinal = 0usize;

    for sem in input_semantics.iter_mut() {
        if sem.kind != 0 || sem.var_id == 0 {
            continue;
        }
        let orig_var = sem.var_id;
        let orig_comp = sem.component;
        if let Some(&((new_loc, new_comp), new_var)) = assigned_by_orig_var.get(&orig_var) {
            sem.var_id = new_var;
            sem.location = new_loc;
            sem.component = new_comp as u8;
            sem.col = (new_comp as u8).saturating_add(sem.col.saturating_sub(orig_comp));
            continue;
        }
        let picked = if all_exact {
            let key = (sem.location, u32::from(sem.component));
            ps_vars
                .get(&key)
                .copied()
                .filter(|v| used_vars.insert(*v))
                .map(|v| (key, v))
        } else {
            let mut found = None;
            while let Some(&(key, v)) = ordered_vars.get(ordinal) {
                ordinal += 1;
                if used_vars.insert(v) {
                    found = Some((key, v));
                    break;
                }
            }
            found
        };
        if let Some(((new_loc, new_comp), new_var)) = picked {
            assigned_by_orig_var.insert(orig_var, ((new_loc, new_comp), new_var));
            sem.var_id = new_var;
            sem.location = new_loc;
            sem.component = new_comp as u8;
            sem.col = (new_comp as u8).saturating_add(sem.col.saturating_sub(orig_comp));
        } else {
            sem.var_id = 0;
        }
    }
}

fn load_replacement_pixel_shader(
    entry: &PlaytestEntry,
    ps_hash: u64,
    template_ps: &SpirvShader,
) -> Result<SpirvShader, String> {
    let default_path = format!("{DEFAULT_REPLACE_DIR}/{ps_hash:016x}.pixel.spv");
    let path_str = entry
        .replacement_spv_path
        .as_deref()
        .unwrap_or(&default_path);
    let raw = std::fs::read(Path::new(path_str))
        .map_err(|e| format!("read replacement {path_str}: {e}"))?;
    if raw.len() < 20 || raw.len() % 4 != 0 {
        return Err(format!("invalid replacement SPIR-V length {}", raw.len()));
    }
    let words: Vec<u32> = raw
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    let remapped = remap_dxc_spirv(&words, HwStage::Ps)
        .map_err(|e| format!("remap_dxc_spirv({ps_hash:016x}): {e}"))?;
    let patched = patch_replacement_heap_constants(&remapped);
    let bytes: Vec<u8> = patched.iter().flat_map(|w| w.to_le_bytes()).collect();
    oracle::spirv_val_strict(&bytes)
        .map_err(|e| format!("spirv-val replacement {ps_hash:016x}: {e}"))?;

    let ps_vars = capture::reflect_ps_input_vars(&patched);
    let mut rep = template_ps.clone();
    let mut caps = Caps::default();
    let mut at = 5usize;
    while at < patched.len() {
        let wc = (patched[at] >> 16) as usize;
        if wc == 0 || at + wc > patched.len() {
            break;
        }
        if (patched[at] & 0xffff) as u16 == op::CAPABILITY && wc >= 2 {
            caps.record_cap(patched[at + 1]);
        }
        at += wc;
    }
    rep.capabilities = caps;
    rep.spirv = patched;
    rep.required_subgroup_size = None;
    remap_replacement_ps_input_semantics(&mut rep.input_semantics, &ps_vars);
    Ok(rep)
}

fn build_stage_cache(
    hashes: &[u64],
    catalogs: &FastCatalogs,
    specs: &[TargetTranslationSpec; 3],
) -> BTreeMap<u64, Result<CachedStage, String>> {
    struct RawStage<'a> {
        hash: u64,
        bytes: &'a [u8],
        stage: HwStage,
        resources: Vec<UsedResource>,
        isa_tags: Vec<String>,
        stage_io: StageIo,
    }

    let lookups: Vec<Result<RawStage<'_>, String>> =
        crate::gpu::parallel_map(hashes, |_, &hash| {
            let bytes = catalogs
                .get(hash)
                .ok_or_else(|| format!("shader {hash:016x} missing from catalog"))?;
            let p = corpus::native(bytes)
                .ok_or_else(|| format!("shader {hash:016x} has no native program"))?;
            let isa_tags = native_isa_tags(&p);
            Ok(RawStage {
                hash,
                bytes,
                stage: p.stage,
                resources: p.resources().copied().collect(),
                isa_tags,
                stage_io: p.io,
            })
        });
    let valid_idx: Vec<usize> = lookups
        .iter()
        .enumerate()
        .filter_map(|(i, r)| r.is_ok().then_some(i))
        .collect();
    let raw_items: Vec<(u64, &[u8])> = valid_idx
        .iter()
        .map(|&idx| {
            let raw = lookups[idx].as_ref().unwrap();
            (raw.hash, raw.bytes)
        })
        .collect();

    eprintln!(
        "playtest_gfx: translating {} unique graphics stages across 3 target modes...",
        raw_items.len()
    );
    let t0 = Instant::now();
    let [mut m0, mut m1, mut m2] =
        runner::translate_stage_batch_3way(&raw_items, specs, PLAYTEST_HEAP);
    eprintln!(
        "playtest_gfx: translated {} unique stages in {:.2}s",
        raw_items.len(),
        t0.elapsed().as_secs_f64()
    );

    let mut cache = BTreeMap::new();
    for (&hash, lookup) in hashes.iter().zip(&lookups) {
        if let Err(e) = lookup {
            cache.insert(hash, Err(e.clone()));
        }
    }
    for (pos, &idx) in valid_idx.iter().enumerate() {
        let raw = lookups[idx].as_ref().unwrap();
        let r0 = std::mem::replace(&mut m0[pos], Err(String::new()));
        let r1 = std::mem::replace(&mut m1[pos], Err(String::new()));
        let r2 = std::mem::replace(&mut m2[pos], Err(String::new()));
        let res = match (r0, r1, r2) {
            (Ok((s0, _, p0)), Ok((s1, _, p1)), Ok((s2, _, p2))) => {
                if s0.stage != raw.stage || s1.stage != raw.stage || s2.stage != raw.stage {
                    Err(format!(
                        "stage mismatch for {:016x}: expected {:?}, got ({:?},{:?},{:?})",
                        raw.hash, raw.stage, s0.stage, s1.stage, s2.stage
                    ))
                } else {
                    match (
                        capture::sampler_heap_usage(&s0.spirv),
                        capture::sampler_heap_usage(&s1.spirv),
                        capture::sampler_heap_usage(&s2.spirv),
                    ) {
                        (Ok(u0), Ok(u1), Ok(u2)) => Ok(CachedStage {
                            resources: raw.resources.clone(),
                            isa_tags: raw.isa_tags.clone(),
                            stage_io: raw.stage_io.clone(),
                            modules: [s0, s1, s2],
                            provenances: [p0, p1, p2],
                            sampler_usage: u0.combine(u1).combine(u2),
                        }),
                        (u0, u1, u2) => Err(format!(
                            "sampler heap inspect failed: {u0:?} / {u1:?} / {u2:?}"
                        )),
                    }
                }
            }
            (r0, r1, r2) => {
                let mut errs = Vec::new();
                if let Err(e) = r0 {
                    errs.push(format!("rtx32: {e}"));
                }
                if let Err(e) = r1 {
                    errs.push(format!("radv64: {e}"));
                }
                if let Err(e) = r2 {
                    errs.push(format!("radv32: {e}"));
                }
                Err(format!("translate failed: {}", errs.join("; ")))
            }
        };
        cache.insert(raw.hash, res);
    }
    cache
}

fn build_mirrored_first_cache(
    first_hashes: &[u64],
    stage_cache: &BTreeMap<u64, Result<CachedStage, String>>,
) -> BTreeMap<u64, Result<MirroredFirst, String>> {
    eprintln!(
        "playtest_gfx: mirroring stage-export taps for {} unique VS/MS stages...",
        first_hashes.len()
    );
    let t0 = Instant::now();
    let results: Vec<(u64, Result<MirroredFirst, String>)> =
        crate::gpu::parallel_map(first_hashes, |_, &hash| {
            let res = match stage_cache.get(&hash) {
                Some(Ok(st)) => {
                    let mut mods = st.modules.clone();
                    match (
                        capture::mirror_playtest_with_io(&mut mods[0], &st.stage_io),
                        capture::mirror_playtest_with_io(&mut mods[1], &st.stage_io),
                        capture::mirror_playtest_with_io(&mut mods[2], &st.stage_io),
                    ) {
                        (Ok(l0), Ok(l1), Ok(l2)) if l0 == l1 && l0 == l2 => Ok(MirroredFirst {
                            modules: mods,
                            tap: l0,
                        }),
                        (Ok(l0), Ok(l1), Ok(l2)) => Err(format!(
                            "stage tap layout mismatch across modes: bytes=({},{},{})",
                            l0.bytes, l1.bytes, l2.bytes
                        )),
                        (r0, r1, r2) => Err(format!(
                            "mirror_playtest failed: rtx32={:?} radv64={:?} radv32={:?}",
                            r0.err(),
                            r1.err(),
                            r2.err()
                        )),
                    }
                }
                Some(Err(e)) => Err(e.clone()),
                None => Err(format!("missing cached stage {hash:016x}")),
            };
            (hash, res)
        });
    eprintln!(
        "playtest_gfx: mirrored {} unique VS/MS stages in {:.2}s",
        first_hashes.len(),
        t0.elapsed().as_secs_f64()
    );
    results.into_iter().collect()
}

fn producer_outputs(first: &SpirvShader) -> Vec<vesuvite_shader::emit_spirv::IoSemantic> {
    first
        .output_semantics
        .iter()
        .chain(&first.prim_output_semantics)
        .cloned()
        .collect()
}

fn split_dref_if_needed(
    shader: &SpirvShader,
    usage: SamplerHeapUsage,
) -> Result<SpirvShader, String> {
    if matches!(usage, SamplerHeapUsage::CompareOnly | SamplerHeapUsage::Mixed) {
        let mut cloned = shader.clone();
        cloned.spirv = capture::split_dref_sampler_heap(&shader.spirv)?;
        Ok(cloned)
    } else {
        Ok(shader.clone())
    }
}

struct PreparedPair {
    first: [SpirvShader; 3],
    first_provenances: [VerifiedProvenance; 3],
    pixel: [SpirvShader; 3],
    pixel_provenances: Option<[VerifiedProvenance; 3]>,
    linked: [Vec<u32>; 3],
    tap: capture::Layout,
    resources: Vec<UsedResource>,
    colors: usize,
    depth: bool,
    sampler_heap_mode: SamplerHeapMode,
    feature_tags: Vec<String>,
    translated_ps_for_compare: Option<([SpirvShader; 3], [VerifiedProvenance; 3], [Vec<u32>; 3])>,
}

struct PreparedDepthOnly {
    first: [SpirvShader; 3],
    first_provenances: [VerifiedProvenance; 3],
    tap: capture::Layout,
    resources: Vec<UsedResource>,
    sampler_heap_mode: SamplerHeapMode,
    feature_tags: Vec<String>,
}

enum PreparedPipeline {
    Pair(PreparedPair),
    DepthOnly(PreparedDepthOnly),
    Unadmitted {
        reason: String,
        feature_tags: Vec<String>,
    },
    Failed {
        reason: String,
        feature_tags: Vec<String>,
    },
}

fn prepare_item(
    item: &WorkItem<'_>,
    all_entries: &[PlaytestEntry],
    stage_cache: &BTreeMap<u64, Result<CachedStage, String>>,
    mirrored_cache: &BTreeMap<u64, Result<MirroredFirst, String>>,
    pair: &[Gpu; 2],
) -> PreparedPipeline {
    let entry = item.entry();
    match item {
        WorkItem::Graphics(_)
            if matches!(
                entry.kind,
                PipelineKind::MeshDepthOnly | PipelineKind::VertexDepthOnly
            ) =>
        {
            let first_st = match stage_cache.get(&entry.first_hash) {
                Some(Ok(st)) => st,
                Some(Err(e)) => {
                    return PreparedPipeline::Failed {
                        reason: e.clone(),
                        feature_tags: collect_feature_tags(
                            entry.kind,
                            None,
                            None,
                            None,
                            None,
                            SamplerHeapUsage::None,
                            true,
                            false,
                        ),
                    };
                }
                None => {
                    return PreparedPipeline::Failed {
                        reason: format!("missing first stage {:016x}", entry.first_hash),
                        feature_tags: collect_feature_tags(
                            entry.kind,
                            None,
                            None,
                            None,
                            None,
                            SamplerHeapUsage::None,
                            true,
                            false,
                        ),
                    };
                }
            };
            let tags = collect_feature_tags(
                entry.kind,
                Some(first_st),
                None,
                Some(&first_st.modules[1]),
                None,
                first_st.sampler_usage,
                true,
                false,
            );
            for m in &first_st.modules {
                if let Err(why) = runner::admit_playtest_stage(m, pair) {
                    return PreparedPipeline::Unadmitted {
                        reason: why,
                        feature_tags: tags,
                    };
                }
            }
            let mirrored = match mirrored_cache.get(&entry.first_hash) {
                Some(Ok(m)) => m,
                Some(Err(e)) => {
                    return PreparedPipeline::Failed {
                        reason: e.clone(),
                        feature_tags: tags,
                    };
                }
                None => {
                    return PreparedPipeline::Failed {
                        reason: "missing mirrored first stage".into(),
                        feature_tags: tags,
                    };
                }
            };
            let (sampler_heap_mode, first_mods) = match first_st.sampler_usage {
                SamplerHeapUsage::CompareOnly => {
                    (SamplerHeapMode::CompareOnly, mirrored.modules.clone())
                }
                SamplerHeapUsage::Mixed => {
                    let s0 = split_dref_if_needed(&mirrored.modules[0], first_st.sampler_usage);
                    let s1 = split_dref_if_needed(&mirrored.modules[1], first_st.sampler_usage);
                    let s2 = split_dref_if_needed(&mirrored.modules[2], first_st.sampler_usage);
                    match (s0, s1, s2) {
                        (Ok(a), Ok(b), Ok(c)) => (SamplerHeapMode::SplitCompareAtSet3, [a, b, c]),
                        (a, b, c) => {
                            return PreparedPipeline::Failed {
                                reason: format!(
                                    "split_dref_sampler_heap failed: {:?}/{:?}/{:?}",
                                    a.err(),
                                    b.err(),
                                    c.err()
                                ),
                                feature_tags: tags,
                            };
                        }
                    }
                }
                _ => (SamplerHeapMode::NonCompare, mirrored.modules.clone()),
            };
            PreparedPipeline::DepthOnly(PreparedDepthOnly {
                first: first_mods,
                first_provenances: first_st.provenances.clone(),
                tap: mirrored.tap.clone(),
                resources: first_st.resources.clone(),
                sampler_heap_mode,
                feature_tags: tags,
            })
        }
        WorkItem::Graphics(_) => {
            let Some(ps_hash) = entry.pixel_hash else {
                return PreparedPipeline::Failed {
                    reason: "paired graphics entry missing pixel_hash".into(),
                    feature_tags: vec![],
                };
            };
            let first_st = match stage_cache.get(&entry.first_hash) {
                Some(Ok(st)) => st,
                Some(Err(e)) => {
                    return PreparedPipeline::Failed {
                        reason: format!("first {:016x}: {e}", entry.first_hash),
                        feature_tags: collect_feature_tags(
                            entry.kind,
                            None,
                            None,
                            None,
                            None,
                            SamplerHeapUsage::None,
                            false,
                            false,
                        ),
                    };
                }
                None => {
                    return PreparedPipeline::Failed {
                        reason: format!("missing first stage {:016x}", entry.first_hash),
                        feature_tags: vec![],
                    };
                }
            };
            let pixel_st = match stage_cache.get(&ps_hash) {
                Some(Ok(st)) => st,
                Some(Err(e)) => {
                    return PreparedPipeline::Failed {
                        reason: format!("pixel {ps_hash:016x}: {e}"),
                        feature_tags: collect_feature_tags(
                            entry.kind,
                            Some(first_st),
                            None,
                            Some(&first_st.modules[1]),
                            None,
                            first_st.sampler_usage,
                            false,
                            false,
                        ),
                    };
                }
                None => {
                    return PreparedPipeline::Failed {
                        reason: format!("missing pixel stage {ps_hash:016x}"),
                        feature_tags: vec![],
                    };
                }
            };
            let combined_sampler = first_st.sampler_usage.combine(pixel_st.sampler_usage);
            let depth = pixel_st.modules[1]
                .output_semantics
                .iter()
                .any(|x| matches!(x.kind, 17..=19));
            let tags = collect_feature_tags(
                entry.kind,
                Some(first_st),
                Some(pixel_st),
                Some(&first_st.modules[1]),
                Some(&pixel_st.modules[1]),
                combined_sampler,
                depth,
                entry.is_replaced_in_playtest,
            );
            for m in first_st.modules.iter().chain(&pixel_st.modules) {
                if let Err(why) = runner::admit_playtest_stage(m, pair) {
                    return PreparedPipeline::Unadmitted {
                        reason: why,
                        feature_tags: tags,
                    };
                }
            }
            let mirrored = match mirrored_cache.get(&entry.first_hash) {
                Some(Ok(m)) => m,
                Some(Err(e)) => {
                    return PreparedPipeline::Failed {
                        reason: e.clone(),
                        feature_tags: tags,
                    };
                }
                None => {
                    return PreparedPipeline::Failed {
                        reason: "missing mirrored first stage".into(),
                        feature_tags: tags,
                    };
                }
            };
            let (sampler_heap_mode, first_mods, pixel_mods) = match combined_sampler {
                SamplerHeapUsage::CompareOnly => (
                    SamplerHeapMode::CompareOnly,
                    mirrored.modules.clone(),
                    pixel_st.modules.clone(),
                ),
                SamplerHeapUsage::Mixed => {
                    let f0 = split_dref_if_needed(&mirrored.modules[0], first_st.sampler_usage);
                    let f1 = split_dref_if_needed(&mirrored.modules[1], first_st.sampler_usage);
                    let f2 = split_dref_if_needed(&mirrored.modules[2], first_st.sampler_usage);
                    let p0 = split_dref_if_needed(&pixel_st.modules[0], pixel_st.sampler_usage);
                    let p1 = split_dref_if_needed(&pixel_st.modules[1], pixel_st.sampler_usage);
                    let p2 = split_dref_if_needed(&pixel_st.modules[2], pixel_st.sampler_usage);
                    match (f0, f1, f2, p0, p1, p2) {
                        (Ok(fa), Ok(fb), Ok(fc), Ok(pa), Ok(pb), Ok(pc)) => (
                            SamplerHeapMode::SplitCompareAtSet3,
                            [fa, fb, fc],
                            [pa, pb, pc],
                        ),
                        (f0, f1, f2, p0, p1, p2) => {
                            return PreparedPipeline::Failed {
                                reason: format!(
                                    "split_dref_sampler_heap failed: first={:?}/{:?}/{:?} pixel={:?}/{:?}/{:?}",
                                    f0.err(),
                                    f1.err(),
                                    f2.err(),
                                    p0.err(),
                                    p1.err(),
                                    p2.err()
                                ),
                                feature_tags: tags,
                            };
                        }
                    }
                }
                _ => (
                    SamplerHeapMode::NonCompare,
                    mirrored.modules.clone(),
                    pixel_st.modules.clone(),
                ),
            };
            let link_one = |m: usize| -> Result<Vec<u32>, String> {
                let produced = producer_outputs(&first_mods[m]);
                match link_stage_io(
                    &first_mods[m].spirv,
                    &produced,
                    &pixel_mods[m].spirv,
                    &pixel_mods[m].input_semantics,
                )
                .map_err(|e| format!("link_stage_io: {e:?}"))?
                {
                    Some(linked) => {
                        let bytes: Vec<u8> = linked.iter().flat_map(|w| w.to_le_bytes()).collect();
                        oracle::spirv_val_strict(&bytes)
                            .map_err(|e| format!("linked pixel spirv-val: {e}"))?;
                        Ok(linked)
                    }
                    None => Ok(pixel_mods[m].spirv.clone()),
                }
            };
            let linked = match (link_one(0), link_one(1), link_one(2)) {
                (Ok(l0), Ok(l1), Ok(l2)) => [l0, l1, l2],
                (l0, l1, l2) => {
                    return PreparedPipeline::Failed {
                        reason: format!(
                            "link failed: rtx32={:?} radv64={:?} radv32={:?}",
                            l0.err(),
                            l1.err(),
                            l2.err()
                        ),
                        feature_tags: tags,
                    };
                }
            };
            let colors = pixel_mods[1]
                .output_semantics
                .iter()
                .filter(|x| x.kind == 16)
                .map(|x| x.location as usize + 1)
                .max()
                .unwrap_or(0);
            let resources = first_st
                .resources
                .iter()
                .chain(&pixel_st.resources)
                .copied()
                .collect();
            PreparedPipeline::Pair(PreparedPair {
                first: first_mods,
                first_provenances: first_st.provenances.clone(),
                pixel: pixel_mods,
                pixel_provenances: Some(pixel_st.provenances.clone()),
                linked,
                tap: mirrored.tap.clone(),
                resources,
                colors,
                depth,
                sampler_heap_mode,
                feature_tags: tags,
                translated_ps_for_compare: None,
            })
        }
        WorkItem::Replacement(_) => {
            let (vs_hash, ps_hash) = match resolve_replacement_hashes(entry, all_entries) {
                Ok(h) => h,
                Err(e) => {
                    return PreparedPipeline::Failed {
                        reason: e,
                        feature_tags: vec!["vs_ps".into(), "replaced".into()],
                    };
                }
            };
            let first_st = match stage_cache.get(&vs_hash) {
                Some(Ok(st)) => st,
                Some(Err(e)) => {
                    return PreparedPipeline::Failed {
                        reason: format!("replacement paired VS {vs_hash:016x}: {e}"),
                        feature_tags: vec!["vs_ps".into(), "replaced".into()],
                    };
                }
                None => {
                    return PreparedPipeline::Failed {
                        reason: format!("missing replacement paired VS {vs_hash:016x}"),
                        feature_tags: vec!["vs_ps".into(), "replaced".into()],
                    };
                }
            };
            let pixel_st = match stage_cache.get(&ps_hash) {
                Some(Ok(st)) => st,
                Some(Err(e)) => {
                    return PreparedPipeline::Failed {
                        reason: format!("replacement template PS {ps_hash:016x}: {e}"),
                        feature_tags: vec!["vs_ps".into(), "replaced".into()],
                    };
                }
                None => {
                    return PreparedPipeline::Failed {
                        reason: format!("missing replacement template PS {ps_hash:016x}"),
                        feature_tags: vec!["vs_ps".into(), "replaced".into()],
                    };
                }
            };
            let rep_ps = match load_replacement_pixel_shader(entry, ps_hash, &pixel_st.modules[1]) {
                Ok(s) => s,
                Err(e) => {
                    return PreparedPipeline::Failed {
                        reason: e,
                        feature_tags: vec!["vs_ps".into(), "replaced".into()],
                    };
                }
            };
            let rep_sampler_usage =
                capture::sampler_heap_usage(&rep_ps.spirv).unwrap_or(SamplerHeapUsage::None);
            let combined_sampler = first_st.sampler_usage.combine(rep_sampler_usage);
            let depth = rep_ps
                .output_semantics
                .iter()
                .any(|x| matches!(x.kind, 17..=19));
            let tags = collect_feature_tags(
                PipelineKind::ReplacePixel,
                Some(first_st),
                Some(pixel_st),
                Some(&first_st.modules[1]),
                Some(&rep_ps),
                combined_sampler,
                depth,
                true,
            );
            for m in first_st.modules.iter().chain(std::iter::once(&rep_ps)) {
                if let Err(why) = runner::admit_playtest_stage(m, pair) {
                    return PreparedPipeline::Unadmitted {
                        reason: why,
                        feature_tags: tags,
                    };
                }
            }
            let mirrored = match mirrored_cache.get(&vs_hash) {
                Some(Ok(m)) => m,
                Some(Err(e)) => {
                    return PreparedPipeline::Failed {
                        reason: e.clone(),
                        feature_tags: tags,
                    };
                }
                None => {
                    return PreparedPipeline::Failed {
                        reason: "missing mirrored replacement VS".into(),
                        feature_tags: tags,
                    };
                }
            };
            let (sampler_heap_mode, first_mods, pixel_mods) = match combined_sampler {
                SamplerHeapUsage::CompareOnly => (
                    SamplerHeapMode::CompareOnly,
                    mirrored.modules.clone(),
                    [rep_ps.clone(), rep_ps.clone(), rep_ps],
                ),
                SamplerHeapUsage::Mixed => {
                    let f0 = split_dref_if_needed(&mirrored.modules[0], first_st.sampler_usage);
                    let f1 = split_dref_if_needed(&mirrored.modules[1], first_st.sampler_usage);
                    let f2 = split_dref_if_needed(&mirrored.modules[2], first_st.sampler_usage);
                    let p_split = split_dref_if_needed(&rep_ps, rep_sampler_usage);
                    match (f0, f1, f2, p_split) {
                        (Ok(fa), Ok(fb), Ok(fc), Ok(ps_s)) => (
                            SamplerHeapMode::SplitCompareAtSet3,
                            [fa, fb, fc],
                            [ps_s.clone(), ps_s.clone(), ps_s],
                        ),
                        (f0, f1, f2, p_split) => {
                            return PreparedPipeline::Failed {
                                reason: format!(
                                    "replacement split_dref_sampler_heap failed: {:?}/{:?}/{:?}/{:?}",
                                    f0.err(),
                                    f1.err(),
                                    f2.err(),
                                    p_split.err()
                                ),
                                feature_tags: tags,
                            };
                        }
                    }
                }
                _ => (
                    SamplerHeapMode::NonCompare,
                    mirrored.modules.clone(),
                    [rep_ps.clone(), rep_ps.clone(), rep_ps],
                ),
            };
            let link_mod = |vs: &SpirvShader, ps: &SpirvShader| -> Result<Vec<u32>, String> {
                let produced = producer_outputs(vs);
                match link_stage_io(&vs.spirv, &produced, &ps.spirv, &ps.input_semantics)
                    .map_err(|e| format!("link_stage_io: {e:?}"))?
                {
                    Some(linked) => {
                        let bytes: Vec<u8> = linked.iter().flat_map(|w| w.to_le_bytes()).collect();
                        oracle::spirv_val_strict(&bytes)
                            .map_err(|e| format!("linked replacement PS spirv-val: {e}"))?;
                        Ok(linked)
                    }
                    None => Ok(ps.spirv.clone()),
                }
            };
            let linked = match (
                link_mod(&first_mods[0], &pixel_mods[0]),
                link_mod(&first_mods[1], &pixel_mods[1]),
                link_mod(&first_mods[2], &pixel_mods[2]),
            ) {
                (Ok(l0), Ok(l1), Ok(l2)) => [l0, l1, l2],
                (l0, l1, l2) => {
                    return PreparedPipeline::Failed {
                        reason: format!(
                            "replacement link failed: {:?}/{:?}/{:?}",
                            l0.err(),
                            l1.err(),
                            l2.err()
                        ),
                        feature_tags: tags,
                    };
                }
            };
            let translated_ps_for_compare = if pixel_st
                .modules
                .iter()
                .all(|m| runner::admit_playtest_stage(m, pair).is_ok())
                && matches!(
                    first_st.sampler_usage.combine(pixel_st.sampler_usage),
                    SamplerHeapUsage::None | SamplerHeapUsage::NonCompareOnly
                ) {
                match (
                    link_mod(&first_mods[0], &pixel_st.modules[0]),
                    link_mod(&first_mods[1], &pixel_st.modules[1]),
                    link_mod(&first_mods[2], &pixel_st.modules[2]),
                ) {
                    (Ok(t0), Ok(t1), Ok(t2)) => Some((
                        pixel_st.modules.clone(),
                        pixel_st.provenances.clone(),
                        [t0, t1, t2],
                    )),
                    _ => None,
                }
            } else {
                None
            };
            let colors = pixel_mods[1]
                .output_semantics
                .iter()
                .filter(|x| x.kind == 16)
                .map(|x| x.location as usize + 1)
                .max()
                .unwrap_or(0);
            let resources = first_st
                .resources
                .iter()
                .chain(&pixel_st.resources)
                .copied()
                .collect();
            PreparedPipeline::Pair(PreparedPair {
                first: first_mods,
                first_provenances: first_st.provenances.clone(),
                pixel: pixel_mods,
                pixel_provenances: None,
                linked,
                tap: mirrored.tap.clone(),
                resources,
                colors,
                depth,
                sampler_heap_mode,
                feature_tags: tags,
                translated_ps_for_compare,
            })
        }
    }
}

fn build_pair_fixture(
    p: &PreparedPair,
    seed: u64,
) -> Result<(fixture::Fixture, Vec<Vec<bool>>, Vec<String>, usize), String> {
    let mut shaders: Vec<FixtureShader<'_>> = p
        .first
        .iter()
        .zip(&p.first_provenances)
        .map(|(s, prov)| FixtureShader::V2(s, prov))
        .collect();
    match &p.pixel_provenances {
        Some(provs) => shaders.extend(
            p.pixel
                .iter()
                .zip(provs)
                .map(|(s, prov)| FixtureShader::V2(s, prov)),
        ),
        None => shaders.extend(p.pixel.iter().map(FixtureShader::External)),
    }
    let fx = fixture::build_playtest_fixture(&p.resources, &shaders, seed, p.sampler_heap_mode)?;
    let tap_opt = (p.tap.bytes != 0).then_some(&p.tap);
    let (floats, names, uav_regions) =
        runner::playtest_pair_floats_and_names(&p.pixel[1], &fx, tap_opt);
    let (f0, _, _) = runner::playtest_pair_floats_and_names(&p.pixel[0], &fx, tap_opt);
    let (f2, _, _) = runner::playtest_pair_floats_and_names(&p.pixel[2], &fx, tap_opt);
    if f0 != floats || f2 != floats {
        return Err("modes disagree on pair output float typing".into());
    }
    Ok((fx, floats, names, uav_regions))
}

fn build_depth_only_fixture(
    p: &PreparedDepthOnly,
    seed: u64,
) -> Result<(fixture::Fixture, Vec<Vec<bool>>, Vec<String>, usize), String> {
    let shaders: Vec<FixtureShader<'_>> = p
        .first
        .iter()
        .zip(&p.first_provenances)
        .map(|(s, prov)| FixtureShader::V2(s, prov))
        .collect();
    let fx = fixture::build_playtest_fixture(&p.resources, &shaders, seed, p.sampler_heap_mode)?;
    let tap_opt = (p.tap.bytes != 0).then_some(&p.tap);
    let (floats, names, uav_regions) =
        runner::playtest_depth_only_floats_and_names(&p.first[1], &fx, tap_opt);
    Ok((fx, floats, names, uav_regions))
}

fn prewarm_chunk(
    pair: &[Gpu; 2],
    prepared: &[(PreparedPipeline, Option<fixture::Fixture>)],
) {
    let mut rtx_work: Vec<usize> = Vec::new();
    let mut radv_work: Vec<(usize, u32)> = Vec::new();
    for (idx, (prep, fx)) in prepared.iter().enumerate() {
        if fx.is_none() {
            continue;
        }
        if matches!(prep, PreparedPipeline::Pair(_) | PreparedPipeline::DepthOnly(_)) {
            rtx_work.push(idx);
            radv_work.push((idx, 64));
            radv_work.push((idx, 32));
        }
    }
    let prewarm_one = |gpu: &Gpu, idx: usize, mode: usize, wave: u32| {
        let (prep, fx_opt) = &prepared[idx];
        let Some(fx) = fx_opt else {
            return;
        };
        match prep {
            PreparedPipeline::Pair(p) => {
                let _ = draw::prewarm_pair(
                    gpu,
                    &p.first[mode],
                    &p.pixel[mode],
                    &p.linked[mode],
                    wave,
                    fx,
                    &p.tap.baseline(),
                );
            }
            PreparedPipeline::DepthOnly(d) => {
                let _ = draw::prewarm_depth_only(
                    gpu,
                    &d.first[mode],
                    wave,
                    fx,
                    &d.tap.baseline(),
                );
            }
            _ => {}
        }
    };
    crate::gpu::on_both(
        || {
            let _ = crate::gpu::parallel_map(&rtx_work, |_, &idx| {
                prewarm_one(&pair[0], idx, 0, 32);
            });
        },
        || {
            let _ = crate::gpu::parallel_map(&radv_work, |_, &(idx, wave)| {
                let mode = if wave == 64 { 1 } else { 2 };
                prewarm_one(&pair[1], idx, mode, wave);
            });
        },
    );
    pair[0].flush_pipeline_cache();
    pair[1].flush_pipeline_cache();
}

enum ProbeResult {
    Selected {
        seed: u64,
        fixture: fixture::Fixture,
        floats: Vec<Vec<bool>>,
        names: Vec<String>,
        uav_regions: usize,
    },
    GpuHang(String),
    Failed(String),
}

fn probe_pair_seed(
    p: &PreparedPair,
    seed1_fx: Option<fixture::Fixture>,
    radv: &Gpu,
    seeds: u64,
) -> ProbeResult {
    let target = Target::Pair {
        colors: p.colors,
        depth: p.depth,
    };
    let baseline = p.tap.baseline();
    let has_tap = p.tap.bytes != 0;
    let mut seed1_fx = seed1_fx;
    let mut best_tap: Option<(usize, u64)> = None;
    let mut best_written: Option<(usize, u64)> = None;
    let mut selected_seed = 1u64;

    for seed in 1..=seeds {
        let fx = if seed == 1 && seed1_fx.is_some() {
            seed1_fx.take().unwrap()
        } else {
            match build_pair_fixture(p, seed) {
                Ok((fx, _, _, _)) => fx,
                Err(e) => return ProbeResult::Failed(format!("seed {seed} fixture: {e}")),
            }
        };
        let pb = match draw::run_playtest_pair(
            radv,
            &p.first[1],
            &p.pixel[1],
            &p.linked[1],
            64,
            &fx,
            &baseline,
            1,
        ) {
            Ok(pb) => pb,
            Err(e) if e.is_hang() => {
                return ProbeResult::GpuHang(format!(
                    "[{} w64 seed={seed}] {e}",
                    radv.id.name
                ));
            }
            Err(e) => {
                return ProbeResult::Failed(format!(
                    "[{} w64 seed={seed}] probe draw failed: {e}",
                    radv.id.name
                ));
            }
        };
        let out = &pb.batch.outputs[0];
        let base = &pb.batch.baseline;
        let pix = target.pixel_contributed(base, out);
        let dep = target.depth_contributed(base, out);
        let uav = target.uav_contributed(base, out, has_tap);
        if pix || dep || uav {
            let tap_opt = has_tap.then_some(&p.tap);
            let (floats, names, uav_regions) =
                runner::playtest_pair_floats_and_names(&p.pixel[1], &fx, tap_opt);
            return ProbeResult::Selected {
                seed,
                fixture: fx,
                floats,
                names,
                uav_regions,
            };
        }
        if has_tap
            && let Ok(sum) = capture::parse_stage_tap(&p.tap, &base[0], &out[0])
            && sum.has_varying_exports()
            && best_tap
                .as_ref()
                .is_none_or(|&(best, _)| sum.varying_words_written > best)
        {
            best_tap = Some((sum.varying_words_written, seed));
        }
        let written = base
            .iter()
            .zip(out.iter())
            .filter(|(a, b)| a != b)
            .count();
        if written > 0 && best_written.as_ref().is_none_or(|&(best, _)| written > best) {
            best_written = Some((written, seed));
        }
    }
    selected_seed = best_tap
        .map(|(_, s)| s)
        .or_else(|| best_written.map(|(_, s)| s))
        .unwrap_or(selected_seed);
    match build_pair_fixture(p, selected_seed) {
        Ok((fx, floats, names, uav_regions)) => ProbeResult::Selected {
            seed: selected_seed,
            fixture: fx,
            floats,
            names,
            uav_regions,
        },
        Err(e) => ProbeResult::Failed(format!("selected seed {selected_seed} fixture: {e}")),
    }
}

fn probe_depth_only_seed(
    d: &PreparedDepthOnly,
    seed1_fx: Option<fixture::Fixture>,
    radv: &Gpu,
    seeds: u64,
) -> ProbeResult {
    let baseline = d.tap.baseline();
    let has_tap = d.tap.bytes != 0;
    let mut seed1_fx = seed1_fx;
    let mut best_tap: Option<(usize, u64)> = None;
    let mut selected_seed = 1u64;

    for seed in 1..=seeds {
        let (fx, floats, names, uav_regions) = if seed == 1 && seed1_fx.is_some() {
            let fx = seed1_fx.take().unwrap();
            let tap_opt = has_tap.then_some(&d.tap);
            let (floats, names, uav_regions) =
                runner::playtest_depth_only_floats_and_names(&d.first[1], &fx, tap_opt);
            (fx, floats, names, uav_regions)
        } else {
            match build_depth_only_fixture(d, seed) {
                Ok(v) => v,
                Err(e) => return ProbeResult::Failed(format!("seed {seed} fixture: {e}")),
            }
        };
        let pb = match draw::run_playtest_depth_only(radv, &d.first[1], 64, &fx, &baseline, 1) {
            Ok(pb) => pb,
            Err(e) if e.is_hang() => {
                return ProbeResult::GpuHang(format!(
                    "[{} w64 seed={seed}] {e}",
                    radv.id.name
                ));
            }
            Err(e) => {
                return ProbeResult::Failed(format!(
                    "[{} w64 seed={seed}] depth-only probe failed: {e}",
                    radv.id.name
                ));
            }
        };
        let target = Target::DepthOnly { uav_regions };
        let out = &pb.batch.outputs[0];
        let base = &pb.batch.baseline;
        if target.depth_contributed(base, out) || target.uav_contributed(base, out, has_tap) {
            return ProbeResult::Selected {
                seed,
                fixture: fx,
                floats,
                names,
                uav_regions,
            };
        }
        if has_tap
            && let Ok(sum) = capture::parse_stage_tap(&d.tap, &base[0], &out[0])
            && sum.has_varying_exports()
            && best_tap
                .as_ref()
                .is_none_or(|&(best, _)| sum.varying_words_written > best)
        {
            best_tap = Some((sum.varying_words_written, seed));
        }
    }
    if let Some((_, s)) = best_tap {
        selected_seed = s;
    }
    match build_depth_only_fixture(d, selected_seed) {
        Ok((fx, floats, names, uav_regions)) => ProbeResult::Selected {
            seed: selected_seed,
            fixture: fx,
            floats,
            names,
            uav_regions,
        },
        Err(e) => ProbeResult::Failed(format!("selected seed {selected_seed} fixture: {e}")),
    }
}

fn execute_3mode<F>(
    pair: &[Gpu; 2],
    run_one: F,
) -> Result<(Runs, usize, Vec<String>), (bool, String, Vec<String>)>
where
    F: Fn(usize, usize, u32) -> Result<PlaytestBatch, DrawError> + Sync,
{
    let (rtx_res, radv_res) = crate::gpu::on_both(
        || run_one(0, 0, 32),
        || {
            let w64 = run_one(1, 1, 64);
            let w32 = match &w64 {
                Ok(_) => Some(run_one(1, 2, 32)),
                Err(_) => None,
            };
            (w64, w32)
        },
    );
    let mut modes_run = Vec::new();
    let mut runs = Runs::default();
    let mut loop_hits = 0usize;
    let mut loop_details = BTreeSet::new();

    let mut accept = |gpu_idx: usize,
                      wave: u32,
                      mode_label: &str,
                      res: Result<PlaytestBatch, DrawError>|
     -> Result<(), (bool, String, Vec<String>)> {
        modes_run.push(mode_label.to_string());
        match res {
            Ok(pb) => {
                loop_hits += pb.loop_cap_hits;
                for d in pb.loop_cap_detail {
                    loop_details.insert(format!("[{mode_label}] {d}"));
                }
                runs.add(&pair[gpu_idx].id, wave, pb.batch)
                    .map_err(|e| (false, format!("[{mode_label}] {e}"), modes_run.clone()))
            }
            Err(e) => Err((
                e.is_hang(),
                format!("[{} w{wave}] {e}", pair[gpu_idx].id.name),
                modes_run.clone(),
            )),
        }
    };

    accept(0, 32, "rtx32", rtx_res)?;
    accept(1, 64, "radv64", radv_res.0)?;
    if let Some(w32) = radv_res.1 {
        accept(1, 32, "radv32", w32)?;
    }
    Ok((runs, loop_hits, loop_details.into_iter().collect()))
}

fn classify_outcome(
    entry: &PlaytestEntry,
    elapsed_ms: u64,
    selected_seed: u64,
    feature_tags: Vec<String>,
    runs: &Runs,
    expected: &[judge::Key],
    target: Target,
    floats: &[Vec<bool>],
    names: &[String],
    tap_opt: Option<&capture::Layout>,
    loop_cap_hits: usize,
    loop_details: &[String],
    extra_detail: Option<String>,
) -> PipelineRecord {
    let detailed = runs.inspect_diff(expected, floats, names, tap_opt);
    let modes_run = vec!["rtx32".into(), "radv64".into(), "radv32".into()];
    match runs.judge_with_tap(expected, target, floats, tap_opt) {
        Ok(out) => {
            let (verdict, reason) = if out.verdict.starts_with("UNSTABLE") {
                (VerdictKind::Unstable, "non_deterministic_repeat".to_string())
            } else if out.verdict == judge::EXACT {
                if loop_cap_hits > 0 {
                    (VerdictKind::LoopCap, format!("loop_cap_hits={loop_cap_hits}"))
                } else {
                    (VerdictKind::Exact, "exact".to_string())
                }
            } else if out.verdict.starts_with(VENDOR_FP_TOLERATED) {
                if loop_cap_hits > 0 {
                    (VerdictKind::LoopCap, format!("loop_cap_hits={loop_cap_hits}"))
                } else {
                    (
                        VerdictKind::VendorFpTolerated,
                        format!(
                            "vendor_fp_tolerated_ulp_{}",
                            detailed.max_ulp.unwrap_or(0)
                        ),
                    )
                }
            } else if out.verdict == judge::EMPTY {
                if loop_cap_hits > 0 {
                    (VerdictKind::LoopCap, format!("loop_cap_hits={loop_cap_hits}"))
                } else if detailed.split_class.is_none() && detailed.unstable_modes.is_empty() {
                    (VerdictKind::Exact, "zero_coverage_exact".to_string())
                } else {
                    (
                        VerdictKind::Divergent,
                        detailed
                            .split_class
                            .clone()
                            .unwrap_or_else(|| "divergent".to_string()),
                    )
                }
            } else {
                let cls = detailed
                    .split_class
                    .clone()
                    .unwrap_or_else(|| "divergent".to_string());
                (VerdictKind::Divergent, cls)
            };
            let mut detail_parts = Vec::new();
            detail_parts.push(out.verdict);
            if let Some(ref sum) = out.tap_summary {
                detail_parts.push(sum.format_short());
            }
            if !loop_details.is_empty() {
                detail_parts.push(format!("loop_caps=[{}]", loop_details.join("; ")));
            }
            if let Some(extra) = extra_detail {
                detail_parts.push(extra);
            }
            PipelineRecord {
                id: entry.id.clone(),
                kind: entry.kind,
                label: entry.label.clone(),
                rank: entry.rank,
                gpu_us_total: entry.gpu_us_total,
                invocations: entry.invocations,
                first_hash: hex16(entry.first_hash),
                pixel_hash: entry.pixel_hash.map(hex16),
                verdict,
                reason,
                selected_seed: Some(selected_seed),
                written_regions: detailed.written_regions,
                written_region_names: Vec::new(),
                total_regions: detailed.total_regions,
                pixel_contributed: out.pixel_contributed,
                depth_contributed: out.depth_contributed,
                uav_contributed: out.uav_contributed,
                stage_tap_contributed: out.stage_tap_contributed,
                loop_cap_hits,
                elapsed_ms,
                diff: to_diff_metrics(&detailed),
                feature_tags,
                modes_run,
                detail: detail_parts.join(" | "),
            }
        }
        Err(e) => {
            let mut rec = make_record(
                entry,
                VerdictKind::Failed,
                "judge_error".into(),
                elapsed_ms,
                feature_tags,
                modes_run,
                e,
            );
            rec.selected_seed = Some(selected_seed);
            rec.written_regions = detailed.written_regions;
            rec.total_regions = detailed.total_regions;
            rec.loop_cap_hits = loop_cap_hits;
            rec.diff = to_diff_metrics(&detailed);
            rec
        }
    }
}

fn compare_replacement_vs_translated(
    p: &PreparedPair,
    selected_seed: u64,
    radv: &Gpu,
    rep_fx: &fixture::Fixture,
) -> Option<String> {
    let (ref tr_ps, ref tr_provs, ref tr_linked) = *p.translated_ps_for_compare.as_ref()?;
    let mut shaders: Vec<FixtureShader<'_>> = p
        .first
        .iter()
        .zip(&p.first_provenances)
        .map(|(s, prov)| FixtureShader::V2(s, prov))
        .collect();
    match &p.pixel_provenances {
        Some(provs) => shaders.extend(
            p.pixel
                .iter()
                .zip(provs)
                .map(|(s, prov)| FixtureShader::V2(s, prov)),
        ),
        None => shaders.extend(p.pixel.iter().map(FixtureShader::External)),
    }
    shaders.extend(
        tr_ps
            .iter()
            .zip(tr_provs)
            .map(|(s, prov)| FixtureShader::V2(s, prov)),
    );
    let fx = fixture::build_playtest_fixture(
        &p.resources,
        &shaders,
        selected_seed,
        p.sampler_heap_mode,
    )
    .ok();
    let use_fx = fx.as_ref().unwrap_or(rep_fx);
    let baseline = p.tap.baseline();
    let rep_out = draw::run_playtest_pair(
        radv,
        &p.first[1],
        &p.pixel[1],
        &p.linked[1],
        64,
        use_fx,
        &baseline,
        1,
    )
    .ok()?;
    let tr_out = draw::run_playtest_pair(
        radv,
        &p.first[1],
        &tr_ps[1],
        &tr_linked[1],
        64,
        use_fx,
        &baseline,
        1,
    )
    .ok()?;
    let a = &rep_out.batch.outputs[0];
    let b = &tr_out.batch.outputs[0];
    if a == b {
        Some("translated_vs_replaced(radv64)=EXACT".to_string())
    } else {
        let diff_regions: Vec<usize> = a
            .iter()
            .zip(b.iter())
            .enumerate()
            .filter(|(_, (x, y))| x != y)
            .map(|(i, _)| i)
            .collect();
        Some(format!(
            "translated_vs_replaced(radv64)=DIFF(regions={diff_regions:?}, rep_len={}, tr_len={})",
            a.len(),
            b.len()
        ))
    }
}

pub fn run_playtest_graphics_and_replacements(
    entries: &[PlaytestEntry],
    replacements: &[PlaytestEntry],
    catalogs: &FastCatalogs,
    checkpoint: &mut CheckpointStore,
) -> Result<(), String> {
    let mut work: Vec<WorkItem<'_>> = Vec::new();
    for e in entries {
        if is_graphics_kind(e.kind) && !checkpoint.should_skip(&e.id) {
            work.push(WorkItem::Graphics(e));
        }
    }
    for e in replacements {
        if e.kind == PipelineKind::ReplacePixel && !checkpoint.should_skip(&e.id) {
            work.push(WorkItem::Replacement(e));
        }
    }
    if work.is_empty() {
        eprintln!("playtest_gfx: all graphics and replacement entries already checkpointed");
        return Ok(());
    }

    let repeats = env_repeats();
    let seeds = env_seeds();
    eprintln!(
        "playtest_gfx: {} pending graphics/replacement entries (repeats={repeats}, seeds={seeds})",
        work.len()
    );

    let mut unique_stage_hashes = BTreeSet::new();
    let mut unique_first_hashes = BTreeSet::new();
    for item in &work {
        match item {
            WorkItem::Graphics(e) => {
                unique_stage_hashes.insert(e.first_hash);
                unique_first_hashes.insert(e.first_hash);
                if let Some(ps) = e.pixel_hash {
                    unique_stage_hashes.insert(ps);
                }
            }
            WorkItem::Replacement(e) => {
                if let Ok((vs_h, ps_h)) = resolve_replacement_hashes(e, entries) {
                    unique_stage_hashes.insert(vs_h);
                    unique_stage_hashes.insert(ps_h);
                    unique_first_hashes.insert(vs_h);
                }
            }
        }
    }
    let stage_hash_list: Vec<u64> = unique_stage_hashes.into_iter().collect();
    let first_hash_list: Vec<u64> = unique_first_hashes.into_iter().collect();

    let mut stage_cache: Option<BTreeMap<u64, Result<CachedStage, String>>> = None;
    let mut mirrored_cache: Option<BTreeMap<u64, Result<MirroredFirst, String>>> = None;

    let mut cursor = 0usize;
    let mut done_count = 0usize;
    let mut recover_count = 0usize;
    let total_work = work.len();

    while cursor < total_work {
        let probe = Probe::open().map_err(|e| format!("open Vulkan probe: {e}"))?;
        let pair = probe
            .pair()
            .map_err(|e| format!("open dual-GPU pair: {e}"))?;
        let expected = judge::manifest_with_repeats(&pair[0].id, &pair[1].id, repeats);

        if stage_cache.is_none() {
            let specs = runner::playtest_target_specs(&pair);
            let sc = build_stage_cache(&stage_hash_list, catalogs, &specs);
            let mc = build_mirrored_first_cache(&first_hash_list, &sc);
            stage_cache = Some(sc);
            mirrored_cache = Some(mc);
        }
        let sc = stage_cache.as_ref().unwrap();
        let mc = mirrored_cache.as_ref().unwrap();

        let mut session_poisoned = false;
        while cursor < total_work {
            let chunk_end = (cursor + CHUNK_SIZE).min(total_work);
            let chunk = &work[cursor..chunk_end];

            let prepared: Vec<(PreparedPipeline, Option<fixture::Fixture>)> =
                crate::gpu::parallel_map(chunk, |_, item| {
                    let prep = prepare_item(item, entries, sc, mc, &pair);
                    let fx = match &prep {
                        PreparedPipeline::Pair(p) => build_pair_fixture(p, 1).ok().map(|v| v.0),
                        PreparedPipeline::DepthOnly(d) => {
                            build_depth_only_fixture(d, 1).ok().map(|v| v.0)
                        }
                        _ => None,
                    };
                    (prep, fx)
                });

            prewarm_chunk(&pair, &prepared);

            for (local_idx, (prep, seed1_fx)) in prepared.into_iter().enumerate() {
                let item = &chunk[local_idx];
                let entry = item.entry();
                let t0 = Instant::now();
                let mut hung_now = false;

                let rec = match prep {
                    PreparedPipeline::Unadmitted {
                        reason,
                        feature_tags,
                    } => make_record(
                        entry,
                        VerdictKind::Unadmitted,
                        reason.clone(),
                        t0.elapsed().as_millis() as u64,
                        feature_tags,
                        vec![],
                        reason,
                    ),
                    PreparedPipeline::Failed {
                        reason,
                        feature_tags,
                    } => make_record(
                        entry,
                        VerdictKind::Failed,
                        "prepare_failed".into(),
                        t0.elapsed().as_millis() as u64,
                        feature_tags,
                        vec![],
                        reason,
                    ),
                    PreparedPipeline::Pair(p) => {
                        match probe_pair_seed(&p, seed1_fx, &pair[1], seeds) {
                            ProbeResult::GpuHang(detail) => {
                                hung_now = true;
                                make_record(
                                    entry,
                                    VerdictKind::GpuHang,
                                    "gpu_hang_seed_probe".into(),
                                    t0.elapsed().as_millis() as u64,
                                    p.feature_tags,
                                    vec!["radv64".into()],
                                    detail,
                                )
                            }
                            ProbeResult::Failed(detail) => make_record(
                                entry,
                                VerdictKind::Failed,
                                "seed_probe_failed".into(),
                                t0.elapsed().as_millis() as u64,
                                p.feature_tags,
                                vec!["radv64".into()],
                                detail,
                            ),
                            ProbeResult::Selected {
                                seed,
                                fixture: fx,
                                floats,
                                names,
                                ..
                            } => {
                                let baseline = p.tap.baseline();
                                match execute_3mode(&pair, |gpu_idx, mode, wave| {
                                    draw::run_playtest_pair(
                                        &pair[gpu_idx],
                                        &p.first[mode],
                                        &p.pixel[mode],
                                        &p.linked[mode],
                                        wave,
                                        &fx,
                                        &baseline,
                                        repeats,
                                    )
                                }) {
                                    Ok((runs, loop_hits, loop_details)) => {
                                        let extra = if entry.kind == PipelineKind::ReplacePixel {
                                            compare_replacement_vs_translated(
                                                &p, seed, &pair[1], &fx,
                                            )
                                        } else {
                                            None
                                        };
                                        let target = Target::Pair {
                                            colors: p.colors,
                                            depth: p.depth,
                                        };
                                        let tap_opt = (p.tap.bytes != 0).then_some(&p.tap);
                                        classify_outcome(
                                            entry,
                                            t0.elapsed().as_millis() as u64,
                                            seed,
                                            p.feature_tags,
                                            &runs,
                                            &expected,
                                            target,
                                            &floats,
                                            &names,
                                            tap_opt,
                                            loop_hits,
                                            &loop_details,
                                            extra,
                                        )
                                    }
                                    Err((is_hang, detail, modes_run)) => {
                                        if is_hang {
                                            hung_now = true;
                                        }
                                        let mut r = make_record(
                                            entry,
                                            if is_hang {
                                                VerdictKind::GpuHang
                                            } else {
                                                VerdictKind::Failed
                                            },
                                            if is_hang {
                                                "gpu_hang_exec".into()
                                            } else {
                                                "exec_failed".into()
                                            },
                                            t0.elapsed().as_millis() as u64,
                                            p.feature_tags,
                                            modes_run,
                                            detail,
                                        );
                                        r.selected_seed = Some(seed);
                                        r
                                    }
                                }
                            }
                        }
                    }
                    PreparedPipeline::DepthOnly(d) => {
                        match probe_depth_only_seed(&d, seed1_fx, &pair[1], seeds) {
                            ProbeResult::GpuHang(detail) => {
                                hung_now = true;
                                make_record(
                                    entry,
                                    VerdictKind::GpuHang,
                                    "gpu_hang_seed_probe".into(),
                                    t0.elapsed().as_millis() as u64,
                                    d.feature_tags,
                                    vec!["radv64".into()],
                                    detail,
                                )
                            }
                            ProbeResult::Failed(detail) => make_record(
                                entry,
                                VerdictKind::Failed,
                                "seed_probe_failed".into(),
                                t0.elapsed().as_millis() as u64,
                                d.feature_tags,
                                vec!["radv64".into()],
                                detail,
                            ),
                            ProbeResult::Selected {
                                seed,
                                fixture: fx,
                                floats,
                                names,
                                uav_regions,
                            } => {
                                let baseline = d.tap.baseline();
                                match execute_3mode(&pair, |gpu_idx, mode, wave| {
                                    draw::run_playtest_depth_only(
                                        &pair[gpu_idx],
                                        &d.first[mode],
                                        wave,
                                        &fx,
                                        &baseline,
                                        repeats,
                                    )
                                }) {
                                    Ok((runs, loop_hits, loop_details)) => {
                                        let target = Target::DepthOnly { uav_regions };
                                        let tap_opt = (d.tap.bytes != 0).then_some(&d.tap);
                                        classify_outcome(
                                            entry,
                                            t0.elapsed().as_millis() as u64,
                                            seed,
                                            d.feature_tags,
                                            &runs,
                                            &expected,
                                            target,
                                            &floats,
                                            &names,
                                            tap_opt,
                                            loop_hits,
                                            &loop_details,
                                            None,
                                        )
                                    }
                                    Err((is_hang, detail, modes_run)) => {
                                        if is_hang {
                                            hung_now = true;
                                        }
                                        let mut r = make_record(
                                            entry,
                                            if is_hang {
                                                VerdictKind::GpuHang
                                            } else {
                                                VerdictKind::Failed
                                            },
                                            if is_hang {
                                                "gpu_hang_exec".into()
                                            } else {
                                                "exec_failed".into()
                                            },
                                            t0.elapsed().as_millis() as u64,
                                            d.feature_tags,
                                            modes_run,
                                            detail,
                                        );
                                        r.selected_seed = Some(seed);
                                        r
                                    }
                                }
                            }
                        }
                    }
                };

                done_count += 1;
                cursor += 1;
                let rec = checkpoint.record(rec)?;

                let alert = matches!(
                    rec.verdict,
                    VerdictKind::Divergent
                        | VerdictKind::Unstable
                        | VerdictKind::GpuHang
                        | VerdictKind::Failed
                );
                if alert || done_count % 25 == 0 || done_count == total_work {
                    eprintln!(
                        "playtest_gfx [{done_count}/{total_work}] {} ({:?}) -> {:?} ({}) seed={:?} written={}/{} {}ms{}",
                        rec.id,
                        rec.kind,
                        rec.verdict,
                        rec.reason,
                        rec.selected_seed,
                        rec.written_regions,
                        rec.total_regions,
                        rec.elapsed_ms,
                        if alert {
                            format!(" detail={}", rec.detail)
                        } else {
                            String::new()
                        }
                    );
                }

                if hung_now || pair[0].is_poisoned() || pair[1].is_poisoned() {
                    session_poisoned = true;
                    break;
                }
            }

            if session_poisoned {
                break;
            }
        }

        if session_poisoned {
            // Leak poisoned pair + instance instead of risking driver teardown deadlock, then reopen.
            std::mem::forget(pair);
            std::mem::forget(probe);
            recover_count += 1;
            if recover_count > MAX_HANG_RECOVERIES {
                return Err(format!(
                    "playtest_gfx exceeded {MAX_HANG_RECOVERIES} GPU hang recoveries"
                ));
            }
            eprintln!(
                "playtest_gfx: reopening fresh dual-GPU pair after GPU hang (recovery #{recover_count})"
            );
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use vesuvite_shader::emit_spirv::{
        IoSemantic,
        types::{SPIRV_MAGIC, cap, dec, storage},
    };

    fn push_inst(out: &mut Vec<u32>, opcode: u16, ops: &[u32]) {
        out.push((((ops.len() + 1) as u32) << 16) | u32::from(opcode));
        out.extend_from_slice(ops);
    }

    fn build_two_input_dxc_ps_spirv() -> Vec<u32> {
        let mut w = vec![SPIRV_MAGIC, 0x0001_0500, 0, 20, 0];
        push_inst(&mut w, op::CAPABILITY, &[cap::SHADER]);
        push_inst(&mut w, op::MEMORY_MODEL, &[0, 1]);
        // ExecutionModel::Fragment = 4, EntryPoint %main "main" %in0 %in1 %out0
        push_inst(&mut w, op::ENTRY_POINT, &[4, 1, 0x6e69_616d, 0, 10, 11, 12]);
        // ExecutionMode OriginUpperLeft = 7
        push_inst(&mut w, op::EXECUTION_MODE, &[1, 7]);
        push_inst(&mut w, op::DECORATE, &[10, dec::LOCATION, 0]);
        push_inst(&mut w, op::DECORATE, &[11, dec::LOCATION, 1]);
        push_inst(&mut w, op::DECORATE, &[12, dec::LOCATION, 0]);
        push_inst(&mut w, op::TYPE_VOID, &[2]);
        push_inst(&mut w, op::TYPE_FUNCTION, &[3, 2]);
        push_inst(&mut w, op::TYPE_FLOAT, &[4, 32]);
        push_inst(&mut w, op::TYPE_VECTOR, &[5, 4, 4]);
        push_inst(&mut w, op::TYPE_POINTER, &[6, storage::INPUT, 5]);
        push_inst(&mut w, op::TYPE_POINTER, &[7, storage::INPUT, 4]);
        push_inst(&mut w, op::TYPE_POINTER, &[8, storage::OUTPUT, 5]);
        push_inst(&mut w, op::VARIABLE, &[6, 10, storage::INPUT]);
        push_inst(&mut w, op::VARIABLE, &[7, 11, storage::INPUT]);
        push_inst(&mut w, op::VARIABLE, &[8, 12, storage::OUTPUT]);
        push_inst(&mut w, op::FUNCTION, &[2, 1, 0, 3]);
        push_inst(&mut w, op::LABEL, &[13]);
        push_inst(&mut w, op::LOAD, &[5, 14, 10]);
        push_inst(&mut w, op::LOAD, &[4, 15, 11]);
        push_inst(&mut w, op::COMPOSITE_INSERT, &[5, 16, 15, 14, 0]);
        push_inst(&mut w, op::STORE, &[12, 16]);
        push_inst(&mut w, op::RETURN, &[]);
        push_inst(&mut w, op::FUNCTION_END, &[]);
        w
    }

    fn sem(name: &str, index: u32, row: u32, col: u8, cols: u8, loc: u32, var_id: u32) -> IoSemantic {
        IoSemantic {
            name: name.into(),
            index,
            kind: 0,
            comp: 9,
            row,
            col,
            cols,
            location: loc,
            component: 0,
            per_primitive: false,
            var_id,
        }
    }

    #[test]
    fn replacement_ps_remaps_offset_dxc_locations_without_var_id_collision_and_links() {
        let ps_spv = build_two_input_dxc_ps_spirv();
        let ps_bytes: Vec<u8> = ps_spv.iter().flat_map(|w| w.to_le_bytes()).collect();
        oracle::spirv_val_strict(&ps_bytes).expect("synthetic DXC PS must be valid SPIR-V");

        let ps_vars = capture::reflect_ps_input_vars(&ps_spv);
        assert_eq!(ps_vars.get(&(0, 0)), Some(&10));
        assert_eq!(ps_vars.get(&(1, 0)), Some(&11));

        // Guest PS has 1-based rows (row=1, row=2), while DXC replacement uses 0-based Location 0 and 1.
        let mut orig_inputs = vec![
            sem("TEXCOORD", 0, 1, 0, 4, 1, 101),
            sem("TEXCOORD", 1, 2, 0, 1, 2, 102),
        ];
        remap_replacement_ps_input_semantics(&mut orig_inputs, &ps_vars);

        assert_eq!(orig_inputs[0].var_id, 10);
        assert_eq!(orig_inputs[1].var_id, 11);
        assert_ne!(orig_inputs[0].var_id, orig_inputs[1].var_id);
        assert_eq!((orig_inputs[0].location, orig_inputs[0].component), (0, 0));
        assert_eq!((orig_inputs[1].location, orig_inputs[1].component), (1, 0));

        let vs_outputs = vec![
            sem("TEXCOORD", 0, 1, 0, 4, 1, 201),
            sem("TEXCOORD", 1, 2, 0, 1, 2, 202),
        ];
        let linked = link_stage_io(&[], &vs_outputs, &ps_spv, &orig_inputs)
            .expect("link_stage_io must not fail with inconsistent packed varying variable")
            .expect("link_stage_io must relocate 0-based DXC locations to 1-based VS outputs");
        let linked_bytes: Vec<u8> = linked.iter().flat_map(|w| w.to_le_bytes()).collect();
        oracle::spirv_val_strict(&linked_bytes).expect("linked replacement PS must be valid SPIR-V");

        let linked_vars = capture::reflect_ps_input_vars(&linked);
        assert_eq!(linked_vars.get(&(1, 0)), Some(&10));
        assert_eq!(linked_vars.get(&(2, 0)), Some(&11));

        // Packed semantics sharing one original var_id keep sharing one variable while distinct semantics stay distinct.
        let mut packed_inputs = vec![
            sem("TEXCOORD", 0, 1, 0, 2, 1, 301),
            sem("TEXCOORD", 1, 1, 2, 2, 1, 301),
            sem("TEXCOORD", 2, 2, 0, 1, 2, 302),
        ];
        remap_replacement_ps_input_semantics(&mut packed_inputs, &ps_vars);
        assert_eq!(packed_inputs[0].var_id, 10);
        assert_eq!(packed_inputs[1].var_id, 10);
        assert_eq!(packed_inputs[2].var_id, 11);
        assert_eq!((packed_inputs[0].col, packed_inputs[1].col), (0, 2));
    }
}
