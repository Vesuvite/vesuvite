//! `VSV_VEPROF_READBACK_DUMP=<dir>`: keeps what each target read and every repeat's readback of a diff run, or one readback per benched case, for element-by-element comparison.
//!
//! `<dir>/<case>/<target>/plan.json` lists the textures, buffers, views and outputs; `inputs/tex<i>.bin` and `inputs/buf<i>.bin` hold the seeded
//! bytes by plan index, `stage<i>.spv` the replayed modules and `repeat<r>/out<i>.bin` the readback of output `i`. Texture bytes are tight
//! subresources in plan order.
//!
//! `VSV_VEPROF_REPLAY_OVERRIDE=<dir>` replays edited copies of those inputs and modules, to test what a difference between targets depends on.
//! It has the dump's layout and holds only the files to replace. Such a run ends without a parity verdict, whatever its outputs are.

use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};

use ash::vk;
use serde_json::{Value, json};

use super::super::diff::TypedOutput;
use super::super::types::{ENV_VEPROF_READBACK_DUMP, ENV_VEPROF_REPLAY_OVERRIDE, ObservableOutputKind, ReplayPlan, TexelViewSpec};

/// `<root>/<case>/<target>`, the directory of one replayed plan.
fn plan_dir(root: &Path, plan: &ReplayPlan) -> PathBuf {
    root.join(plan.case_id.0.replace([':', '/'], "_")).join(plan.target.as_str())
}

pub struct ReadbackDump {
    root: PathBuf,
}

impl ReadbackDump {
    pub fn new(root: &Path) -> Self {
        Self { root: root.to_owned() }
    }

    /// Writes the plan's description and inputs; a directory an earlier run left behind is an error, so two runs never mix.
    pub fn write_plan(&self, plan: &ReplayPlan) -> Result<(), String> {
        let dir = plan_dir(&self.root, plan);
        if dir.exists() {
            return Err(format!("{ENV_VEPROF_READBACK_DUMP}: {} already exists; name a fresh directory", dir.display()));
        }
        let inputs = dir.join("inputs");
        fs::create_dir_all(&inputs).map_err(|e| format!("create {}: {e}", inputs.display()))?;
        for (i, t) in plan.textures.iter().enumerate() {
            let bytes: Vec<u8> = t.subresources.iter().flat_map(|s| s.bytes.iter().copied()).collect();
            write(&inputs.join(format!("tex{i}.bin")), &bytes)?;
        }
        for (i, b) in plan.buffers.iter().enumerate() {
            write(&inputs.join(format!("buf{i}.bin")), &b.bytes)?;
        }
        for (i, s) in plan.stages.iter().enumerate() {
            let bytes: Vec<u8> = s.spirv_words.iter().flat_map(|w| w.to_le_bytes()).collect();
            write(&dir.join(format!("stage{i}.spv")), &bytes)?;
        }
        let json = serde_json::to_string_pretty(&describe(plan)).map_err(|e| format!("serialize {} plan: {e}", plan.case_id))?;
        write(&dir.join("plan.json"), json.as_bytes())
    }

    pub fn write_repeat(&self, plan: &ReplayPlan, repeat: usize, outputs: &[TypedOutput]) -> Result<(), String> {
        let dir = plan_dir(&self.root, plan).join(format!("repeat{repeat}"));
        fs::create_dir(&dir).map_err(|e| format!("create {}: {e}", dir.display()))?;
        outputs.iter().enumerate().try_for_each(|(i, o)| write(&dir.join(format!("out{i}.bin")), &o.bytes))
    }
}

pub struct ReplayOverride {
    root: PathBuf,
}

impl ReplayOverride {
    pub fn new(root: &Path) -> Self {
        Self { root: root.to_owned() }
    }

    /// Replaces the plan's inputs and modules with the files the override holds for it; a plan it names no file for is an error.
    pub fn apply(&self, plan: &mut ReplayPlan) -> Result<(), String> {
        let dir = plan_dir(&self.root, plan);
        let mut replaced = Vec::new();
        let mut used = BTreeSet::new();
        for (i, t) in plan.textures.iter_mut().enumerate() {
            let file = format!("tex{i}.bin");
            let Some(bytes) = read_if_present(&dir.join("inputs").join(&file))? else { continue };
            used.insert(file);
            let sizes: Vec<usize> = t.subresources.iter().map(|s| s.bytes.len()).collect();
            check_len(&format!("tex{i}"), bytes.len(), sizes.iter().sum())?;
            let mut at = 0;
            for (s, len) in t.subresources.iter_mut().zip(sizes) {
                s.bytes = bytes[at..at + len].to_vec();
                at += len;
            }
            replaced.push(format!("tex{i} ({})", t.key));
        }
        for (i, b) in plan.buffers.iter_mut().enumerate() {
            let file = format!("buf{i}.bin");
            let Some(bytes) = read_if_present(&dir.join("inputs").join(&file))? else { continue };
            used.insert(file);
            check_len(&format!("buf{i}"), bytes.len(), b.bytes.len())?;
            b.bytes = bytes;
            replaced.push(format!("buf{i} ({})", b.key));
        }
        for (i, s) in plan.stages.iter_mut().enumerate() {
            let file = format!("stage{i}.spv");
            let Some(bytes) = read_if_present(&dir.join(&file))? else { continue };
            used.insert(file);
            if !bytes.len().is_multiple_of(4) {
                return Err(format!("{ENV_VEPROF_REPLAY_OVERRIDE}: stage{i}.spv holds {} bytes, not whole words", bytes.len()));
            }
            let words: Vec<u32> = bytes.chunks_exact(4).map(|w| u32::from_le_bytes([w[0], w[1], w[2], w[3]])).collect();
            if words != s.spirv_words {
                s.set_loops(super::super::types::Loops::of_words(&words).map_err(|e| format!("{ENV_VEPROF_REPLAY_OVERRIDE}: stage{i}.spv: {e}"))?);
                s.spirv_words = words;
            }
            replaced.push(format!("stage{i} module"));
        }
        reject_unused(&dir.join("inputs"), &used, |_| true)?;
        reject_unused(&dir, &used, |name| name.ends_with(".spv"))?;
        if replaced.is_empty() {
            return Err(format!("{ENV_VEPROF_REPLAY_OVERRIDE}: {} replaces nothing", dir.display()));
        }
        println!("OVERRIDDEN {} {}: {}", plan.case_id, plan.target, replaced.join(", "));
        Ok(())
    }
}

fn check_len(what: &str, got: usize, want: usize) -> Result<(), String> {
    if got == want { Ok(()) } else { Err(format!("{ENV_VEPROF_REPLAY_OVERRIDE}: {what} holds {got} bytes, the plan seeds {want}")) }
}

/// Fails on a file `wanted` selects that replaced nothing, such as an index the plan does not have.
fn reject_unused(dir: &Path, used: &BTreeSet<String>, wanted: impl Fn(&str) -> bool) -> Result<(), String> {
    let entries = match fs::read_dir(dir) {
        Ok(entries) => entries,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(()),
        Err(e) => return Err(format!("list {}: {e}", dir.display())),
    };
    for entry in entries {
        let path = entry.map_err(|e| format!("list {}: {e}", dir.display()))?.path();
        let name = path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
        if wanted(&name) && !used.contains(&name) {
            return Err(format!("{ENV_VEPROF_REPLAY_OVERRIDE}: {} names nothing in the plan", path.display()));
        }
    }
    Ok(())
}

fn read_if_present(path: &Path) -> Result<Option<Vec<u8>>, String> {
    match fs::read(path) {
        Ok(bytes) => Ok(Some(bytes)),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(format!("read {}: {e}", path.display())),
    }
}

fn write(path: &Path, bytes: &[u8]) -> Result<(), String> {
    fs::write(path, bytes).map_err(|e| format!("write {}: {e}", path.display()))
}

fn format_name(raw: i32) -> String {
    format!("{:?}", vk::Format::from_raw(raw))
}

fn describe(plan: &ReplayPlan) -> Value {
    let texel = |v: &Option<TexelViewSpec>| {
        v.as_ref().map(|v| json!({"buf": v.buf_idx, "format": format_name(v.vk_format_raw), "offset": v.byte_offset, "len": v.byte_len}))
    };
    let textures: Vec<Value> = plan
        .textures
        .iter()
        .map(|t| {
            let subresources: Vec<Value> = t
                .subresources
                .iter()
                .map(|s| json!({"mip": s.mip_level, "slice": s.array_slice, "extent": [s.width, s.height, s.depth], "bytes": s.bytes.len()}))
                .collect();
            json!({
                "key": t.key, "format": format_name(t.vk_format_raw), "extent": [t.base_width, t.base_height, t.base_depth],
                "mips": t.mip_levels, "layers": t.array_layers, "writable": t.writable_uav, "sampled_twin": t.sampled_twin,
                "d24_unorm_to_f32": t.d24_unorm_to_f32, "subresources": subresources,
            })
        })
        .collect();
    let slots: Vec<Value> = plan
        .set0_slots
        .iter()
        .map(|s| {
            json!({
                "slot": s.slot, "sampled_tex": s.sampled_tex_idx, "storage_tex": s.storage_tex_idx, "sampled_view": s.sampled_view_idx,
                "storage_view": s.storage_view_idx, "buf": s.storage_buf_idx, "buf_offset": s.storage_buf_offset, "buf_len": s.storage_buf_len,
                "uniform_texel": texel(&s.uniform_texel_view), "storage_texel": texel(&s.storage_texel_view),
            })
        })
        .collect();
    let views: Vec<Value> = plan
        .image_views
        .iter()
        .map(|v| {
            json!({
                "tex": v.tex_idx, "format": format_name(v.vk_format_raw), "mips": [v.base_mip_level, v.level_count],
                "layers": [v.base_array_layer, v.layer_count],
                "swizzle": v.swizzle,
            })
        })
        .collect();
    let guest_views: Vec<Value> = plan
        .guest
        .views
        .iter()
        .map(|(p, slot)| json!({"source": format!("{:?}", p.source), "root_slot": p.root_slot, "offset": p.offset, "slot": slot}))
        .collect();
    let null_views: Vec<Value> = plan
        .guest
        .null_views
        .iter()
        .map(|((role, root, entry), why)| json!({"stage": format!("{role:?}"), "root_slot": root, "offset": entry, "evidence": why}))
        .collect();
    let root_descs: Vec<Value> = plan
        .guest
        .root_descs
        .iter()
        .map(|((role, source, slot), (s, before))| {
            json!({
                "stage": format!("{role:?}"), "source": format!("{source:?}"), "slot": slot, "buf": s.buf_idx, "offset": s.byte_offset,
                "len": s.byte_len, "bytes_before_guest_address": before,
            })
        })
        .collect();
    let outputs: Vec<Value> = plan
        .observable_outputs
        .iter()
        .map(|o| match o.kind {
            ObservableOutputKind::Buffer { buf_idx } => json!({"key": o.key, "buf": buf_idx}),
            ObservableOutputKind::StorageImage { tex_idx } => json!({"key": o.key, "tex": tex_idx}),
            ObservableOutputKind::ColorAttachment { att_idx } | ObservableOutputKind::DepthAttachment { att_idx } => {
                json!({"key": o.key, "attachment": att_idx})
            }
        })
        .collect();
    let buffers: Vec<Value> = plan.buffers.iter().map(|b| json!({"key": b.key, "bytes": b.bytes.len(), "writable": b.writable})).collect();
    json!({
        "case_id": plan.case_id.0, "target": plan.target.as_str(), "dispatch": format!("{:?}", plan.dispatch),
        "textures": textures, "buffers": buffers, "image_views": views, "set0_slots": slots, "guest_views": guest_views,
        "null_views": null_views, "root_descs": root_descs, "outputs": outputs,
        "static_samplers": plan.static_samplers_stage0.iter().map(|s| format!("{s:?}")).collect::<Vec<_>>(),
        "heap_samplers": plan.heap_samplers.iter().map(|s| json!({"slot": s.slot, "words": s.words})).collect::<Vec<_>>(),
        "push_constants": plan.base_push_constants.to_vec(), "table_words": plan.table_words,
        "shifts": plan.shifts, "strides": plan.strides,
    })
}

#[cfg(test)]
#[path = "readback_dump_tests.rs"]
mod tests;
