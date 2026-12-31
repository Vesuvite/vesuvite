//! What a capture recorded for replay, what it left out and why, and whether it holds a usable pair.

use std::collections::BTreeSet;
use std::fmt::Write;

use serde::Serialize;
use vesuvite_perf_format::{JudgedPair, ReadCapture, judge_pairs, v1};

#[derive(Debug, Clone, Serialize)]
pub struct InputSummary {
    pub samples: u64,
    pub blob_mb: f64,
    /// Drops by cause, zero ones left out.
    pub dropped: Vec<(String, u64)>,
    /// Draws and dispatches whose shaders read records in the title's own tables.
    pub records: Option<v1::RecordsCaptureReport>,
    pub pairs: Option<PairSummary>,
}

#[derive(Debug, Clone, Serialize)]
pub struct PairSummary {
    pub report: Option<v1::PairCaptureReport>,
    pub judged: Vec<JudgedPair>,
    pub usable: usize,
    pub usable_geometry_only: usize,
    pub usable_meshes: usize,
}

/// One draw of each listed pipeline was asked for: which were kept, and why not the others.
fn write_listed(out: &mut String, report: &v1::PairCaptureReport) {
    let kept = report.listed.iter().filter(|l| l.kept).count();
    let verdict = if kept == report.listed.len() { "OK" } else if kept > 0 { "INCOMPLETE" } else { "RETAKE" };
    let _ = writeln!(out, "Draw list:    {verdict}: {kept} of {} listed pipelines kept", report.listed.len());
    for l in &report.listed {
        let _ = match l.kept {
            true => writeln!(out, "  kept      {}  (work {}, seen {} times)", l.pipeline, l.work, l.draws),
            false => writeln!(out, "  NOT KEPT  {}: {} (seen {} times)", l.pipeline, l.reason, l.draws),
        };
    }
}

impl PairSummary {
    fn new(read: &ReadCapture, report: Option<v1::PairCaptureReport>) -> Self {
        let judged = judge_pairs(&read.capture.pipeline_inputs);
        let good: Vec<&JudgedPair> = judged.iter().filter(|p| p.problems.is_empty()).collect();
        let meshes: BTreeSet<u64> = good.iter().map(|p| p.mesh_gpu_va).collect();
        let (usable, geometry_only) = (good.len(), good.iter().filter(|p| p.geometry_only).count());
        Self { report, usable, usable_geometry_only: geometry_only, usable_meshes: meshes.len(), judged }
    }

    fn verdict(&self) -> String {
        if self.usable == 0 {
            return "RETAKE: no usable pair".to_owned();
        }
        let only = match self.usable_geometry_only {
            0 => String::new(),
            n => format!(", {n} of them without all pixel inputs"),
        };
        format!("OK: {} usable pair(s) of {} mesh(es){only}", self.usable, self.usable_meshes)
    }
}

impl InputSummary {
    pub fn new(read: &ReadCapture) -> Option<Self> {
        let cap = &read.capture;
        let asked = cap.headers.iter().filter_map(|h| h.pipeline_inputs.as_ref()).next_back();
        if asked.is_none_or(|c| !c.enabled) && cap.pipeline_inputs.is_empty() {
            return None;
        }
        let footer = cap.footers.last().cloned().unwrap_or_default();
        let mut blobs: Vec<(&[u8], u64)> = cap
            .pipeline_inputs
            .iter()
            .flat_map(|s| &s.bindings)
            .filter(|b| !b.blob_sha256.is_empty())
            .map(|b| (b.blob_sha256.as_slice(), b.byte_len))
            .collect();
        blobs.sort_unstable();
        blobs.dedup();
        let dropped = [
            ("writer backlog full", footer.input_dropped_backlog),
            ("staging memory full", footer.input_dropped_staging_pool),
            ("publish queue full", footer.input_dropped_publish_queue),
            ("cut by the per-pass limit", footer.input_dropped_pass_cap),
            ("submission failed", footer.input_dropped_flight_failed),
            ("readback failed", footer.input_dropped_readback_failed),
        ];
        let paired = asked.is_some_and(|c| !c.pair_selection.is_empty()) || cap.pipeline_inputs.iter().any(|s| s.pair.is_some());
        Some(Self {
            samples: cap.pipeline_inputs.len() as u64,
            blob_mb: blobs.iter().map(|b| b.1).sum::<u64>() as f64 / 1e6,
            dropped: dropped.into_iter().filter(|d| d.1 > 0).map(|(why, n)| (why.to_owned(), n)).collect(),
            records: footer.records,
            pairs: paired.then(|| PairSummary::new(read, footer.pairs)),
        })
    }

    pub fn write(&self, out: &mut String) {
        let _ = writeln!(out, "\n--- Recorded inputs ---");
        let _ = writeln!(out, "Samples:      {} ({:.0} MB of distinct contents)", self.samples, self.blob_mb);
        for (why, n) in &self.dropped {
            let _ = writeln!(out, "Not kept:     {n} ({why})");
        }
        if let Some(v1::RecordsCaptureReport { asked, whole, incomplete, refused, modules_refused, probes_failed, code_missing }) = self.records {
            let lost = asked.saturating_sub(whole + incomplete + refused);
            let _ = writeln!(out, "On records:   {asked} asked for: {whole} recorded whole, {incomplete} with something missing, {refused} refused at the bind, {lost} not kept");
            if modules_refused + probes_failed + code_missing != 0 {
                let _ = writeln!(out, "              PROGRAMS WITH DRAWS THAT COULD NOT BE KEPT (or not yet when it was tried): {modules_refused} read the view heap at places nobody can name, {probes_failed} could not be probed, {code_missing} without their code");
            }
        }
        let Some(pairs) = &self.pairs else { return };
        if let Some(report) = pairs.report.as_ref().filter(|r| !r.listed.is_empty()) {
            write_listed(out, report);
            return;
        }
        let _ = writeln!(out, "Pairs:        {}", pairs.verdict());
        match &pairs.report {
            None => {
                let _ = writeln!(out, "              no count of the draws left out: the capture did not end cleanly");
            }
            Some(r) => {
                let _ = writeln!(
                    out,
                    "Draws:        {} matched \"{}\" ({} prepass, {} g-buffer), {} recorded",
                    r.prepass_draws + r.gbuffer_draws,
                    r.selection,
                    r.prepass_draws,
                    r.gbuffer_draws,
                    r.recorded_draws
                );
                if r.meshes >= r.wanted_meshes {
                    let _ = writeln!(out, "              stopped looking after {} meshes", r.meshes);
                }
                let mut reasons: Vec<&v1::PairReasonCount> = r.not_recorded.iter().collect();
                reasons.sort_by_key(|n| std::cmp::Reverse(n.draws));
                for n in reasons {
                    let _ = writeln!(out, "  {:>10}  {}", n.draws, n.reason);
                }
            }
        }
        for p in pairs.judged.iter().filter(|p| p.problems.is_empty() && p.changed_buffers > 0) {
            let _ = writeln!(out, "  pair {}: {} shared buffer(s) changed between its draws", p.pair_id, p.changed_buffers);
        }
        for p in pairs.judged.iter().filter(|p| p.other_meshlets) {
            let _ = writeln!(out, "  pair {}: the passes show different numbers of meshlets, those in both are compared", p.pair_id);
        }
        for p in pairs.judged.iter().filter(|p| !p.problems.is_empty()) {
            let _ = writeln!(out, "  pair {} is not usable: {}", p.pair_id, p.problems.join("; "));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn read(samples: Vec<v1::PipelineInputSample>, pairs: Option<v1::PairCaptureReport>) -> ReadCapture {
        let config = v1::PipelineInputConfig { enabled: true, pair_selection: "characters".into(), ..Default::default() };
        let capture = v1::Capture {
            headers: vec![v1::RunHeader { pipeline_inputs: Some(config), ..Default::default() }],
            footers: vec![v1::RunFooter { input_dropped_publish_queue: 3, pairs, ..Default::default() }],
            pipeline_inputs: samples,
            ..Default::default()
        };
        of(capture)
    }

    fn of(capture: v1::Capture) -> ReadCapture {
        ReadCapture { capture, strings: Default::default(), truncated: false, finished: true, salvaged_fields: 0 }
    }

    fn text(read: &ReadCapture) -> String {
        let mut out = String::new();
        InputSummary::new(read).expect("the capture asked for inputs").write(&mut out);
        out
    }

    #[test]
    fn a_capture_without_a_pair_asks_for_another_and_lists_every_reason() {
        let report = v1::PairCaptureReport {
            selection: "characters".into(),
            prepass_draws: 40,
            gbuffer_draws: 20,
            not_recorded: vec![v1::PairReasonCount { reason: "no matching draw in the other pass".into(), draws: 60 }],
            wanted_meshes: 8,
            ..Default::default()
        };
        let text = text(&read(Vec::new(), Some(report)));
        for part in ["RETAKE", "60 matched \"characters\" (40 prepass, 20 g-buffer), 0 recorded", "60  no matching draw", "3 (publish queue full)"] {
            assert!(text.contains(part), "{part:?} is not in\n{text}");
        }
    }

    #[test]
    fn a_half_pair_is_named_and_a_cut_off_capture_says_the_count_is_missing() {
        let half = v1::PipelineInputSample { pair: Some(v1::PairLink { pair_id: 4, role: 1, ..Default::default() }), ..Default::default() };
        let text = text(&read(vec![half], None));
        assert!(text.contains("RETAKE") && text.contains("pair 4 is not usable") && text.contains("one draw is missing"), "{text}");
        assert!(text.contains("did not end cleanly"));
    }

    #[test]
    fn a_draw_list_names_every_pipeline_kept_or_not() {
        let line = |pipeline: &str, kept, reason: &str| v1::ListedDraw { pipeline: pipeline.into(), draws: 9, kept, reason: reason.into(), work: 70 };
        let report = v1::PairCaptureReport { listed: vec![line("a hair", true, ""), line("b fog", false, "the draw had no work")], ..Default::default() };
        let text = text(&read(Vec::new(), Some(report)));
        for part in ["INCOMPLETE: 1 of 2", "kept      a hair  (work 70", "NOT KEPT  b fog: the draw had no work"] {
            assert!(text.contains(part), "{part:?} is not in\n{text}");
        }
        assert!(!text.contains("Pairs:"));
    }

    #[test]
    fn a_capture_without_inputs_has_no_section() {
        assert!(InputSummary::new(&of(v1::Capture::default())).is_none());
    }
}
