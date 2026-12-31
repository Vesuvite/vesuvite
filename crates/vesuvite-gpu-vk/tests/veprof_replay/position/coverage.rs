//! Whether a fresh pair capture can be replayed, answered without a GPU so that the owner can retake it at once.

use vesuvite_perf_format::v1::PipelineInputSample;
use vesuvite_perf_format::{JudgedPair, judge_pairs, title_shader_name};

use super::super::admit::{stage1_filter_captures_for_mode, stage2_finalize_coverage_diff};
use super::super::translate::{run_float_contracts, translate_stage1_batch_with};
use super::super::types::{ReplayEnvConfig, ReplayMode, SampleDisposition};
use super::pairs::{geometry_hash, geometry_only, renumber};
use crate::{LiveInputs, synthetic_census_profiles};

/// The draws of one pair as the replay takes them: both without their pixel stage, then both whole.
fn variants(samples: &[PipelineInputSample], pair: &JudgedPair) -> Result<[PipelineInputSample; 4], String> {
    let (Some(p), Some(g)) = (pair.prepass, pair.gbuffer) else { return Err("one draw is missing".to_owned()) };
    let (p, g) = (&samples[p], &samples[g]);
    Ok([geometry_only(p)?, geometry_only(g)?, p.clone(), g.clone()])
}

/// Panics if no capture in `VSV_VEPROF_SWEEP` holds a pair the position check can use.
pub fn run() {
    let cfg = ReplayEnvConfig::from_process_env(ReplayMode::Diff).unwrap_or_else(|e| panic!("{e}"));
    let mut inputs = LiveInputs::load_unpinned(&cfg.sweep_paths, cfg.unpinned_max_gib).unwrap_or_else(|e| panic!("{e}"));
    let mut wanted: Vec<Vec<JudgedPair>> = Vec::new();
    for (tag, cap) in &mut inputs.captures {
        let samples = std::mem::take(&mut cap.read.capture.pipeline_inputs);
        let pairs = judge_pairs(&samples);
        println!("{tag}: {} pair(s) recorded in {} sample(s)", pairs.len(), samples.len());
        let mut kept = Vec::new();
        for pair in pairs {
            let ready = if pair.problems.is_empty() { variants(&samples, &pair) } else { Err(pair.problems.join("; ")) };
            match ready {
                Ok(four) => {
                    cap.read.capture.pipeline_inputs.extend(four);
                    kept.push(pair);
                }
                Err(why) => println!("  pair {}: NOT USABLE: {why}", pair.pair_id),
            }
        }
        renumber(&mut cap.read.capture.pipeline_inputs);
        wanted.push(kept);
    }

    let profiles = synthetic_census_profiles();
    let contracts = run_float_contracts(&profiles);
    let captures = inputs.capture_refs();
    let stage1 = stage1_filter_captures_for_mode(&captures, &inputs.shaders, &inputs.pipelines, ReplayMode::Diff);
    let translated = translate_stage1_batch_with(&stage1.candidates, &inputs.shaders, &profiles, &contracts);
    let coverage = stage2_finalize_coverage_diff(&stage1, &captures, &inputs.pipelines, &translated, &profiles)
        .unwrap_or_else(|errors| crate::fail_with("pair coverage failed", &errors));
    let admitted = |capture: usize, sample: usize| {
        coverage.plan.admitted.iter().any(|a| (a.candidate.capture_index, a.candidate.capture_sample_ordinal) == (capture, sample))
    };
    let strings = inputs.string_tables();
    let (mut usable, mut whole, mut total) = (0, 0, 0);
    for (c, pairs) in wanted.iter().enumerate() {
        for (n, pair) in pairs.iter().enumerate() {
            total += 1;
            let ok: [bool; 4] = std::array::from_fn(|k| admitted(c, 4 * n + k));
            let name = |k: usize| {
                let hash = geometry_hash(&captures[c].1.read.capture.pipeline_inputs[4 * n + k], strings[c]).unwrap_or_default();
                let name = inputs.shaders.get(hash).and_then(title_shader_name).unwrap_or("?");
                format!("{name} {hash:016x}")
            };
            let verdict = match ok {
                [true, true, true, true] => "USABLE, positions and colours",
                [true, true, ..] => "USABLE, positions only",
                _ => "NOT USABLE: the replay refuses the geometry",
            };
            usable += usize::from(ok[0] && ok[1]);
            whole += usize::from(ok.iter().all(|&x| x));
            println!("  pair {}: {verdict}: {} against {}", pair.pair_id, name(0), name(1));
        }
    }
    for (id, d) in &coverage.plan.dispositions {
        if let SampleDisposition::Excluded { reason } = d {
            println!("  EXCLUDED {id}: {}", reason.key());
        }
    }
    println!("pair coverage: {usable} usable of {total} complete pair(s), {whole} with colours");
    assert!(usable > 0, "RETAKE: no pair in this capture can be replayed");
}
