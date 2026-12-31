//! What a case needs to run under the records interface, written out for whoever draws it with a program of their own.

use std::fmt::Write as _;

use ash::vk;

use super::super::records::plan::Word;
use super::super::types::{ReplayPlan, Set0SlotBinding, TexelViewSpec};

fn format_of(raw: i32) -> vk::Format {
    vk::Format::from_raw(raw)
}

fn slot_text(plan: &ReplayPlan, b: &Set0SlotBinding) -> String {
    let texel = |what: &str, t: &TexelViewSpec| format!("; {what} texel view {:?} of buffer {} from {} for {}", format_of(t.vk_format_raw), t.buf_idx, t.byte_offset, t.byte_len);
    let mut said = format!("slot {}:", b.slot);
    if let Some(idx) = b.storage_buf_idx {
        let _ = write!(said, " storage buffer {idx} from {} for {}", b.storage_buf_offset, b.storage_buf_len);
    }
    said.extend(b.uniform_texel_view.iter().map(|t| texel("uniform", t)));
    said.extend(b.storage_texel_view.iter().map(|t| texel("storage", t)));
    for (what, view) in [("sampled", b.sampled_view_idx), ("storage", b.storage_view_idx)] {
        let Some(v) = view.map(|idx| &plan.image_views[idx]) else { continue };
        let (ty, format) = (vk::ImageViewType::from_raw(v.view_type_raw), format_of(v.vk_format_raw));
        let _ = write!(said, " {what} image {}, {ty:?} {format:?}, mips {}+{}, layers {}+{}", v.tex_idx, v.base_mip_level, v.level_count, v.base_array_layer, v.layer_count);
    }
    for (what, tex) in [("sampled", b.sampled_tex_idx), ("storage", b.storage_tex_idx)] {
        said.extend(tex.map(|tex| format!(" {what} image {tex}, whole")));
    }
    said
}

/// Every address still a place, as `records_host::memory::lay_out` takes it.
pub fn text(plan: &ReplayPlan) -> Option<String> {
    let form = plan.records.as_deref()?;
    let mut out = String::new();
    let mut line = |said: String| out.push_str(&(said + "\n"));
    line(format!("{}", plan.case_id));
    line(format!("work: {:?}", plan.dispatch));
    for s in &plan.stages {
        line(format!("stage {:?} {:016x} blake3 {}, required subgroup size {:?}, static samplers {:?}", s.role, s.shader_hash, super::checked::hash(&s.spirv_words), s.required_subgroup_size, s.static_samplers));
        line(format!("  its plan: {:?}", super::super::records::plan::plan_of(form, s.role)));
    }
    line(format!("waves: {:?}", plan.stage_waves));
    line(format!("\npush words {:?} and {:?}; words 0 and 1 are the host block's address", form.first, form.pixel));
    for (at, word) in &form.push {
        let said = match word {
            Word::Plain(value) => format!("{value:#010x}"),
            other => format!("{other:x?}"),
        };
        line(format!("  {at}: {said}"));
    }
    for (slot, views) in &form.tables {
        line(format!("\ntable of root parameter {slot}, {} entries, null ones left out", views.len()));
        for (entry, view) in views.iter().enumerate().filter(|(_, v)| **v != super::super::records::plan::View::Null) {
            line(format!("  {entry}: {view:x?}"));
        }
    }
    line(format!("\nview heap, {} places", form.picks.len()));
    for (place, view) in &form.picks {
        line(format!("  {place}: {view:x?}"));
    }
    line(format!("\nset 0: {} slots with something, arrays of {}", plan.set0_slots.len(), plan.heap_layout.view_array_len()));
    for b in &plan.set0_slots {
        line(format!("  {}", slot_text(plan, b)));
    }
    line(format!("  samplers of the sampler heap: {:?}", plan.heap_samplers));
    line("\nbuffers".into());
    for (i, b) in plan.buffers.iter().enumerate() {
        let zeros = if form.open_ended.contains(&i) { ", zeros behind it" } else { "" };
        line(format!("  {i}: {} bytes, title address {:#x}, writable {}, {}{zeros}", b.bytes.len(), b.title_gpu_va, b.writable, b.key));
    }
    line("\nimages".into());
    for (i, t) in plan.textures.iter().enumerate() {
        line(format!("  {i}: {:?} {}x{}x{}, {} mips, {} layers, writable {}, {}", format_of(t.vk_format_raw), t.base_width, t.base_height, t.base_depth, t.mip_levels, t.array_layers, t.writable_uav, t.key));
    }
    Some(out)
}
