//! What a result line says beside its verdict: why an output was not written, and which views the capture gave bytes of their own.

use std::collections::BTreeSet;

use super::super::pipeline_state::IO_KIND_TARGET;
use super::super::types::{ObservableOutputKind, ReplayPlan, StageRole};

/// Why the work left the output `key` as it was, as far as program and state say it.
fn why_untouched(plan: &ReplayPlan, key: &str) -> String {
    let stencil = key.strip_suffix(".stencil");
    let Some(spec) = plan.observable_outputs.iter().find(|s| s.key == stencil.unwrap_or(key)) else { return "no output of that name".into() };
    let Some(state) = &plan.graphics_state else { return "compute: the program stores nothing there in this call".into() };
    match spec.kind {
        ObservableOutputKind::Buffer { .. } | ObservableOutputKind::StorageImage { .. } => "the program stores nothing there in this call".into(),
        ObservableOutputKind::DepthAttachment { .. } => {
            let ds = &state.depth_stencil;
            match stencil {
                Some(_) if !ds.stencil_enable => "the stencil test is off".into(),
                Some(_) if ds.stencil_write_mask == 0 => "the stencil write mask is 0".into(),
                Some(_) => "FINDING: stencil test on and write mask not 0; its operations may keep the value".into(),
                None if !ds.depth_enable => "the depth test is off".into(),
                None if ds.depth_write_mask == 0 => "depth is not written by this state".into(),
                None => "FINDING: depth writes are on; the depth may equal what stood there".into(),
            }
        }
        ObservableOutputKind::ColorAttachment { att_idx } => {
            let exports = plan.stages.iter().find(|s| s.role == StageRole::Pixel).map(|s| &s.requirements.output_semantics);
            let target = if state.blend.independent_blend { att_idx } else { 0 };
            let mask = state.blend.targets.get(target).map_or(0, |t| u32::from(t.write_mask));
            match exports {
                None => "the draw has no pixel program".into(),
                Some(exports) if !exports.iter().any(|o| o.kind == IO_KIND_TARGET && o.index as usize == att_idx) => "the pixel program has no export for it".into(),
                Some(_) if mask == 0 => "its write mask is 0".into(),
                Some(_) => format!("FINDING: the program exports to it and its write mask is {mask:#x}"),
            }
        }
    }
}

/// One entry for each output in `untouched`.
pub fn untouched(plan: &ReplayPlan, untouched: &[String]) -> Vec<String> {
    untouched.iter().map(|key| format!("{key} was not written: {}", why_untouched(plan, key))).collect()
}

/// The views whose memory overlaps another view's in the game and that keep bytes of their own here, because the two copies of the capture differ. Both forms get the same.
pub fn apart(plan: &ReplayPlan) -> Option<String> {
    let range = |i: usize| (plan.buffers[i].title_gpu_va, plan.buffers[i].title_gpu_va + plan.buffers[i].bytes.len() as u64);
    // Indirect arguments are copied out of their buffer by the replay itself.
    let of_title: Vec<usize> = (0..plan.buffers.len()).filter(|&i| plan.buffers[i].title_gpu_va != 0 && !plan.buffers[i].key.contains("indirect")).collect();
    let overlap = |a: usize, b: usize| a != b && range(a).0 < range(b).1 && range(b).0 < range(a).1;
    let apart: BTreeSet<usize> = of_title.iter().copied().filter(|&a| of_title.iter().any(|&b| overlap(a, b))).collect();
    if apart.is_empty() {
        return None;
    }
    let shows = |i: usize| {
        let views = plan.guest.views.iter().filter(|(_, slot)| plan.set0_slots.iter().any(|b| b.slot == **slot && b.storage_buf_idx == Some(i)));
        let mut names: Vec<String> = views.map(|(p, _)| format!("{:?} {:?} {}/{}", p.role, p.source, p.root_slot, p.offset)).collect();
        names.extend(plan.guest.root_descs.iter().filter(|(_, (s, _))| s.buf_idx == i).map(|((role, source, slot), _)| format!("{role:?} {source:?} {slot}")));
        names.extend(plan.vertex_buffers.iter().filter(|v| v.1 == i).map(|v| format!("vertex buffer {}", v.0)));
        names.extend(plan.index_buffer.filter(|b| b.0 == i).map(|_| "index buffer".to_owned()));
        format!("[{:#x}, {:#x}): {}", range(i).0, range(i).1, names.join(", "))
    };
    let list: Vec<String> = apart.iter().map(|&i| shows(i)).collect();
    Some(format!("{} views overlap in the game and were copied at different moments; each keeps its own bytes, the same in both forms: {}", list.len(), list.join("; ")))
}

#[cfg(test)]
mod tests {
    use vesuvite_shader::emit_spirv::IoSemantic;
    use vesuvite_perf_format::v1::BindingSourceKind::TableSrv;

    use super::super::super::records::hand_made;
    use super::*;

    #[test]
    fn a_target_nobody_wrote_is_explained_by_program_and_state() {
        let mut plan = hand_made::pair().lists;
        let why = |plan: &ReplayPlan| untouched(plan, &["color/0".into()]).remove(0);
        assert!(why(&plan).contains("no export"));
        let pixel = plan.stages.iter_mut().find(|s| s.role == StageRole::Pixel).unwrap();
        pixel.requirements.output_semantics.push(IoSemantic {
            name: "SV_Target".into(),
            index: 0,
            kind: IO_KIND_TARGET,
            comp: 0,
            row: 0,
            col: 0,
            cols: 4,
            location: 0,
            component: 0,
            per_primitive: false,
            var_id: 0,
        });
        assert!(why(&plan).contains("FINDING"));
        plan.graphics_state.as_mut().unwrap().blend.targets[0].write_mask = 0;
        assert!(why(&plan).contains("write mask is 0"));
    }

    #[test]
    fn views_that_overlap_and_differ_are_named() {
        let mut case = super::super::super::records::fixture::Case::compute();
        let (a, b, far) = (case.buffer(0x1000, vec![1; 64]), case.buffer(0x1020, vec![2; 64]), case.buffer(0x9000, vec![3; 64]));
        for (offset, idx) in [(4, a), (5, b), (6, far)] {
            let slot = case.bytes(idx, 0, 64, 0, 4);
            case.at(StageRole::Compute, TableSrv, 1, offset, slot);
        }
        let said = apart(&case.0).unwrap();
        assert!(said.starts_with("2 views") && said.contains("1/4") && said.contains("1/5") && !said.contains("1/6"), "{said}");
        assert_eq!(apart(&hand_made::race().lists), None);
    }
}
