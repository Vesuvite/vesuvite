//! The recorded draw many times in one render pass, so that many mesh groups are in flight and report into one buffer, with the pick check and without, from whole pipelines and from libraries linked as the game links them.
//!
//! A torn copy cannot hide behind the right ones: where its triangles cross the cleared target they stay in the picture, and where they lie behind the draw they still run their pixels, so the pixels of all copies are not that many times those of one. A triangle taken off the screen or across its edge changes how many leave clipping.

use std::fmt::Write as _;

use ash::vk;

use super::super::executor::bench_run::hiding_depth;
use super::super::executor::{ReportMemory, RunOutput, Start, build_linked_pipeline, run_plan_from};
use super::super::types::ReplayPlan;
use super::super::vk_device::TargetDevice;
use super::{Forms, build};

const CROWD: u32 = 500;
/// The fault changes from frame to frame.
const REPEATS: usize = 5;

fn differs(a: &RunOutput, b: &RunOutput) -> String {
    let each: Vec<String> = a
        .outputs
        .iter()
        .zip(&b.outputs)
        .filter(|(a, b)| a.bytes != b.bytes)
        .map(|(a, b)| format!("{} {:?} {} of {} bytes", a.key, a.aspect, a.bytes.iter().zip(&b.bytes).filter(|(a, b)| a != b).count(), a.bytes.len()))
        .collect();
    if each.is_empty() { "equal".into() } else { format!("DIFFERS: {}", each.join(", ")) }
}

/// `plain` has the records form without the check, `checked` with it.
pub fn table(dev: &TargetDevice, plain: &Forms, checked: &Forms) -> Result<String, String> {
    let recorded = plain.depth.as_deref();
    let hidden = hiding_depth(&plain.lists)?;
    let run = |what: &str, plan: &ReplayPlan, linked: bool, depth: Option<&[u8]>, times: u32, repeats: usize| -> Result<Vec<RunOutput>, String> {
        let bundle = if linked { build_linked_pipeline(dev, plan)? } else { build(dev, plan, vk::PipelineCreateFlags::empty())? };
        let start = Start { depth, count: true, report: ReportMemory::Pc, times, ..Start::default() };
        let once = || -> Result<RunOutput, String> {
            let ran = run_plan_from(dev, plan, &bundle, start).map_err(|e| format!("{what}, {times} draws: {e}"))?;
            if !ran.loop_report_zero || !ran.faults_zero || ran.picks.iter().any(|p| p.times != 0) {
                return Err(format!("{what}, {times} draws: loop caps, faults or a pick behind the pool: {:?}", ran.picks));
            }
            Ok(ran)
        };
        (0..repeats).map(|_| once()).collect()
    };
    let one = |mut runs: Vec<RunOutput>| runs.pop().ok_or("one run was asked for".to_owned());
    let answers = [("as recorded", recorded), ("hidden", Some(hidden.as_slice()))]
        .into_iter()
        .map(|(name, depth)| Ok((name, depth, one(run("lists", &plain.lists, false, depth, 1, 1)?)?)))
        .collect::<Result<Vec<_>, String>>()?;
    let counts = |r: &RunOutput| {
        let [into, out_of] = r.clipped.unwrap_or_default();
        format!("{} pixels, {into} triangles into clipping, {out_of} out of it", r.shaded.unwrap_or(0))
    };
    let mut out = format!("depth | pipeline | form | draws in the pass | against one draw of the lists, each of the repeats | counts of each repeat, and what {CROWD} times one draw of the form would be\n");
    for linked in [false, true] {
        for (depth_name, depth, answer) in &answers {
            for (form, plan, repeats) in [("records", &plain.records, 2), ("records with the check", &checked.records, REPEATS)] {
                let single = one(run(form, plan, linked, *depth, 1, 1)?)?;
                let crowd = run(form, plan, linked, *depth, CROWD, repeats)?;
                let said: Vec<String> = crowd.iter().map(|r| differs(answer, r)).collect();
                let pixels: Vec<String> = crowd.iter().map(counts).collect();
                let times = u64::from(CROWD);
                let due = counts(&RunOutput { shaded: single.shaded.map(|n| n * times), clipped: single.clipped.map(|c| c.map(|n| n * times)), ..single.clone() });
                let pipeline = if linked { "linked from libraries" } else { "whole" };
                let _ = writeln!(out, "{depth_name} | {pipeline} | {form} | 1 | {} | {}", differs(answer, &single), counts(&single));
                let _ = writeln!(out, "{depth_name} | {pipeline} | {form} | {CROWD} | {} | {} ({due})", said.join("; "), pixels.join("; "));
            }
        }
    }
    Ok(out)
}
