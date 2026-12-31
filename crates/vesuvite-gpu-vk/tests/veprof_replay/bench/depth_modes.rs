//! Captured draws whose pixel program declares a depth mode, each drawn with it and with the late test it had before, on the RTX 4090 alone.
//! `VSV_VEPROF_BENCH=1` also times both, which needs the card to itself.

use vesuvite_shader::DepthMode;
use vesuvite_shader::v2::contracts::scan_entry_modes;

use super::super::executor::run_plan_once;
use super::super::types::StageRole;
use super::*;

const OP_EXECUTION_MODE: u32 = 16;
/// `EarlyFragmentTests`, `DepthGreater`, `DepthLess`.
const DEPTH_MODES: [u32; 3] = [9, 14, 15];

/// `words` without its depth modes: the module as it was when every program tested late.
fn tested_late(words: &[u32]) -> Vec<u32> {
    let mut out = words[..5].to_vec();
    let mut rest = &words[5..];
    while let Some(&head) = rest.first() {
        let (inst, tail) = rest.split_at((head >> 16) as usize);
        if !(head & 0xffff == OP_EXECUTION_MODE && DEPTH_MODES.contains(&inst[2])) {
            out.extend_from_slice(inst);
        }
        rest = tail;
    }
    out
}

pub fn run() {
    let replay = ReplayEnvConfig::from_process_env(ReplayMode::Diff).unwrap_or_else(|e| panic!("{e}"));
    let Session { inputs, dev, profiles, cov, captured_samples } = Session::open(&replay);
    let (validated, strings) = (inputs.validated(), inputs.string_tables());
    let mut flusher = L2Flusher::new(&dev).unwrap_or_else(|e| panic!("L2 flush buffers: {e}"));
    let cfg = BenchConfig::parse(|_| None).unwrap();
    let timed = std::env::var(ENV_BENCH).is_ok_and(|v| v == "1");
    let (mut compared, mut equal, mut unstable) = (0, 0, 0);
    let mut failed = Vec::new();
    for sample in &cov.plan.admitted {
        let mut plan = cov.replay_plan(sample, TARGET, &validated, &strings, &profiles).unwrap_or_else(|e| panic!("{e}"));
        let Some(at) = plan.stages.iter().position(|s| s.role == StageRole::Pixel) else { continue };
        let mode = scan_entry_modes(&plan.stages[at].spirv_words).unwrap().depth;
        if mode == DepthMode::Late {
            continue;
        }
        let mut draw = |plan: &ReplayPlan| -> Result<_, String> {
            let bundle = build_bench_pipeline(&dev, plan, false)?;
            let runs = [run_plan_once(&dev, plan, &bundle)?, run_plan_once(&dev, plan, &bundle)?];
            if runs.iter().any(|r| !r.loop_report_zero || !r.faults_zero) {
                return Err("loop cap or fault".into());
            }
            let time = if timed { Some(measure(&dev, &mut flusher, plan, None, &cfg, false)?) } else { None };
            let [first, second] = runs;
            Ok((first.outputs == second.outputs, first.outputs, time))
        };
        let declared = draw(&plan);
        plan.stages[at].spirv_words = tested_late(&plan.stages[at].spirv_words);
        let late = draw(&plan);
        let ((stable, new, new_time), (late_stable, old, old_time)) = match (declared, late) {
            (Ok(a), Ok(b)) => (a, b),
            (a, b) => {
                failed.push(format!("{}: {:?} {:?}", plan.case_id, a.err(), b.err()));
                continue;
            }
        };
        compared += 1;
        equal += usize::from(new == old);
        unstable += usize::from(!stable || !late_stable);
        println!("{} {mode:?} equal={} repeats={stable}/{late_stable}", plan.case_id, new == old);
        if let (Some(new), Some(old)) = (new_time, old_time) {
            println!("  declared {}\n  late     {}", Value::Object(new.to_json()), Value::Object(old.to_json()));
        }
        for (spec, (a, b)) in plan.observable_outputs.iter().zip(new.iter().zip(&old)) {
            let bytes = a.bytes.iter().zip(&b.bytes).filter(|(x, y)| x != y).count();
            if bytes != 0 {
                println!("  {} {:?}: {bytes} of {} bytes differ", spec.key, spec.kind, a.bytes.len());
            }
        }
    }
    println!("depth modes: {captured_samples} captured, {} admitted, {compared} declare a mode, {equal} equal, {unstable} not repeatable, {} failed", cov.plan.admitted.len(), failed.len());
    assert!(failed.is_empty(), "{failed:#?}");
    assert!(compared > 0, "no admitted draw declares a depth mode");
}
