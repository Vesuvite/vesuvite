use std::path::{Path, PathBuf};

use super::*;

#[test]
fn each_work_counts_under_its_own_name() {
    let before = of_this_thread();
    for (work, times) in Work::ALL.into_iter().zip(1..) {
        (0..times).for_each(|_| recorded(work));
    }
    let now = of_this_thread();
    assert_eq!(std::array::from_fn(|at| now[at] - before[at]), [1, 2, 3, 4]);
    let names: Vec<_> = vesuvite_core::faults::snapshot().iter().filter(|row| row.subsystem == SUBSYSTEM && row.count != 0).map(|row| row.name).collect();
    assert_eq!(names, ["our_own_dispatches", "our_own_draws", "title_dispatches", "title_draws"]);
}

#[test]
fn a_call_of_the_title_is_a_draw_a_dispatch_or_nothing() {
    let draw = DrawCall::Draw { vertex_count: 3, instance_count: 1, start_vertex: 0, start_instance: 0 };
    let indexed = DrawCall::DrawIndexed { index_count: 3, instance_count: 1, start_index: 0, base_vertex: 0, start_instance: 0 };
    let of = [draw, indexed, DrawCall::DispatchMesh { x: 1, y: 1, z: 1 }, DrawCall::Dispatch { x: 1, y: 1, z: 1 }, DrawCall::None].map(|call| Work::of_call(&call));
    assert_eq!(of, [Some(Work::TitleDraws), Some(Work::TitleDraws), Some(Work::TitleDraws), Some(Work::TitleDispatches), None]);
    let of = [IndirectKind::Draw, IndirectKind::DrawIndexed, IndirectKind::DispatchMesh, IndirectKind::Dispatch].map(Work::of_indirect);
    assert_eq!(of, [Work::TitleDraws, Work::TitleDraws, Work::TitleDraws, Work::TitleDispatches]);
}

/// Calls of ash that send work, longest first.
const SENDS: [&str; 16] = [
    "cmd_draw_indexed_indirect_count", "cmd_draw_indexed_indirect", "cmd_draw_multi_indexed", "cmd_draw_indexed", "cmd_draw_indirect_count", "cmd_draw_indirect",
    "cmd_draw_mesh_tasks_indirect_count", "cmd_draw_mesh_tasks_indirect", "cmd_draw_mesh_tasks", "cmd_draw_multi", "cmd_draw", "cmd_dispatch_indirect", "cmd_dispatch_base",
    "cmd_dispatch", "cmd_trace_rays_indirect", "cmd_trace_rays",
];

/// Calls that are not counted beside themselves. The title's are counted by `vk_backend` once the call said it was recorded; a pass of ours in these files is one more than here.
const ELSEWHERE: [(&str, &[(&str, usize)]); 3] = [
    ("cmd/draws.rs", &[("cmd_draw", 1), ("cmd_draw_indexed", 1), ("cmd_dispatch", 1), ("cmd_draw_mesh_tasks", 1)]),
    (
        "cmd/indirect.rs",
        &[
            ("cmd_draw_indirect_count", 1), ("cmd_draw_indirect", 1), ("cmd_draw_indexed_indirect_count", 1), ("cmd_draw_indexed_indirect", 1), ("cmd_dispatch_indirect", 2),
            ("cmd_draw_mesh_tasks_indirect_count", 1), ("cmd_draw_mesh_tasks_indirect", 1),
        ],
    ),
    // Once, while the device is made, in a command buffer that is no list.
    ("device/driver_floats.rs", &[("cmd_dispatch", 1)]),
];

fn sources(dir: &Path, into: &mut Vec<PathBuf>) {
    for entry in std::fs::read_dir(dir).expect("the crate's sources") {
        let path = entry.expect("an entry").path();
        if path.is_dir() {
            sources(&path, into);
        } else if path.extension().is_some_and(|e| e == "rs") && !path.file_stem().is_some_and(|s| s.to_string_lossy().ends_with("tests")) {
            into.push(path);
        }
    }
}

/// Every call in `source` that sends work, and whether the statement behind it counts it as ours of that kind.
fn sends(source: &str) -> Vec<(&'static str, bool)> {
    let source = source.split("\nmod tests {").next().unwrap_or(source);
    let mut found = Vec::new();
    for (at, _) in source.match_indices(".cmd_") {
        let rest = &source[at + 1..];
        let Some(name) = SENDS.into_iter().find(|name| rest.strip_prefix(name).is_some_and(|rest| rest.starts_with('('))) else { continue };
        let work = if name.starts_with("cmd_draw") { "OurDraws" } else { "OurDispatches" };
        let count = format!("crate::card_counts::recorded(crate::card_counts::Work::{work});");
        let behind = rest.split_once(';').map_or("", |(_, behind)| behind);
        found.push((name, behind.trim_start().starts_with(&count)));
    }
    found
}

#[test]
fn no_call_that_sends_work_is_without_its_count() {
    let counted = "raw.cmd_draw(\n cmd, 3, 1, 0, 0,\n);\n crate::card_counts::recorded(crate::card_counts::Work::OurDraws);\n";
    assert_eq!(sends(counted), [("cmd_draw", true)]);
    assert_eq!(sends(&counted.replace("cmd_draw", "cmd_dispatch")), [("cmd_dispatch", false)], "counted as the other kind");
    assert_eq!(sends("raw\n.cmd_dispatch_indirect(cmd, b, 0);\nraw.cmd_end_rendering(cmd);"), [("cmd_dispatch_indirect", false)]);

    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let mut files = Vec::new();
    sources(&root, &mut files);
    let (mut beside, mut elsewhere) = (0, 0);
    for file in files {
        let name = file.strip_prefix(&root).expect("under src").to_string_lossy().into_owned();
        let mut left: Vec<_> = sends(&std::fs::read_to_string(&file).expect("a source"));
        beside += left.iter().filter(|(_, counted)| *counted).count();
        left.retain(|(_, counted)| !counted);
        for &(call, times) in ELSEWHERE.iter().find(|(file, _)| *file == name).map_or(&[][..], |(_, calls)| calls) {
            let there = left.iter().filter(|(found, _)| *found == call).count();
            assert_eq!(there, times, "{name}: {call} without a count beside it");
            left.retain(|(found, _)| *found != call);
            elsewhere += times;
        }
        assert!(left.is_empty(), "{name}: put `crate::card_counts::recorded(..)` behind {left:?}");
    }
    assert!(beside >= 15 && elsewhere == 13, "looked at too little: {beside} counted beside the call, {elsewhere} elsewhere");
}
