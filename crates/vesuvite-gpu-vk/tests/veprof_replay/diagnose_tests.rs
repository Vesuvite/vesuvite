use std::fmt::{self, Write};

use super::print_exclusions_report;
use crate::veprof_replay::translate::run_float_contracts;
use crate::veprof_replay::types::{REQUIRED_TARGETS, ReplayDispatch, ReplayEnvConfig, ReplayMode, ReplayPlan};
use crate::{Coverage, LiveInputs, select_dev_cases, synthetic_census_profiles};

struct HashWriter(blake3::Hasher);

impl Write for HashWriter {
    fn write_str(&mut self, s: &str) -> fmt::Result {
        self.0.update(s.as_bytes());
        Ok(())
    }
}

fn plan_digest(mut plan: ReplayPlan) -> String {
    let mut w = HashWriter(blake3::Hasher::new());
    let payloads = plan.buffers.iter_mut().map(|b| &mut b.bytes);
    for bytes in payloads.chain(plan.textures.iter_mut().flat_map(|t| &mut t.subresources).map(|s| &mut s.bytes)) {
        w.0.update(&(bytes.len() as u64).to_le_bytes()).update(&std::mem::take(bytes));
    }
    write!(w, "{plan:?}").expect("hashing never fails");
    w.0.finalize().to_hex()[..16].to_owned()
}

/// The captured group counts of an indirect compute dispatch: zeros mean the replay would do no work.
fn indirect_words(plan: &ReplayPlan) -> Vec<u32> {
    let ReplayDispatch::ComputeIndirectDirect { args_buf_idx, .. } = plan.dispatch else { return Vec::new() };
    plan.buffers[args_buf_idx].bytes.chunks_exact(4).take(3).map(|w| u32::from_le_bytes([w[0], w[1], w[2], w[3]])).collect()
}

/// Every exclusion with its failing check, and a digest of every admitted plan so two builds can be compared.
#[test]
#[ignore = "reads the captures in VSV_VEPROF_SWEEP; opens no GPU"]
fn inspect_exclusions_and_plans_without_a_gpu() {
    let cfg = ReplayEnvConfig::from_process_env(ReplayMode::Diff).unwrap_or_else(|e| panic!("{e}"));
    let inputs = LiveInputs::load_unpinned(&cfg.sweep_paths, cfg.unpinned_max_gib).unwrap_or_else(|e| panic!("{e}"));
    let profiles = synthetic_census_profiles();
    let cov = Coverage::freeze_diff(&inputs, &profiles, run_float_contracts(&profiles));
    let (captures, validated, strings) = (inputs.capture_refs(), inputs.validated(), inputs.string_tables());
    print_exclusions_report(&cov.plan, &cov.translated, &captures, &validated, &inputs.pipelines, &profiles);
    let mut failed = Vec::new();
    for sample in select_dev_cases(&cov.plan, &cfg.only_filters).unwrap_or_else(|e| panic!("{e}")) {
        for target in REQUIRED_TARGETS {
            let id = &sample.candidate.case_id;
            match cov.replay_plan(sample, target, &validated, &strings, &profiles) {
                Ok(plan) => {
                    let work = format!("{:?} indirect={:?} outputs={}", plan.dispatch, indirect_words(&plan), plan.observable_outputs.len());
                    println!("PLAN {id} {target} {} {work}", plan_digest(plan));
                }
                Err(e) => failed.push(format!("{id} on {target}: {e}")),
            }
        }
    }
    assert!(failed.is_empty(), "{} admitted case(s) have no plan: {failed:#?}", failed.len());
}
