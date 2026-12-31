//! Single-shader `--opt-diff` and `--pass-profile` capture, aggregation, and formatting for `corpus-gate inspect`.
use crate::parity::{compiler_label, stage_name};
use crate::run::{check_selected_options_provenance, phase_label, robust_ssbo_loads_label};
use crate::spirv::walk;
use vesuvite_shader::emit_spirv::SpirvOptions;
use vesuvite_shader::emit_spirv::types::op;
use vesuvite_shader::v2::contracts::{Phase, V2Error, WaveModel};
use vesuvite_shader::v2::inspect::{Checkpoint, InspectRequest};
use vesuvite_shader::v2::ir::{DescKind, ImageDim};
use vesuvite_shader::{
    HwStage, LoopCap, PassEvent, SelectError, SelectFailure, ShaderError, Validation,
    VerifiedProvenance, translate_selected_with_provenance, v2_inspect_selected,
};
use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::time::{Duration, Instant};

const MAX_DIFF_PASSES: usize = 12;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SpirvStats {
    pub words: usize,
    pub ops: usize,
    pub phis: usize,
    pub blocks: usize,
}

impl SpirvStats {
    pub fn of(words: &[u32]) -> Result<Self, String> {
        let insts = walk(words).map_err(|e| e.to_string())?;
        let mut phis = 0usize;
        let mut blocks = 0usize;
        for inst in &insts {
            match inst.opcode {
                op::PHI => phis += 1,
                op::LABEL => blocks += 1,
                _ => {}
            }
        }
        Ok(Self { words: words.len(), ops: insts.len(), phis, blocks })
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RunStatus {
    Ok,
    Refused { phase: String, offset: Option<usize>, obligation: String },
    Error(String),
    Panic(String),
}

impl RunStatus {
    pub fn from_select_error(e: &SelectError) -> Self {
        match &e.error {
            SelectFailure::Refused { phase, offset, obligation } => Self::Refused {
                phase: format!("{phase:?}"),
                offset: *offset,
                obligation: (*obligation).to_string(),
            },
            SelectFailure::Input(ShaderError::Unsupported { offset, what }) => Self::Refused {
                phase: "Unsupported".to_string(),
                offset: Some(*offset),
                obligation: (*what).to_string(),
            },
            SelectFailure::Input(ShaderError::Isa { offset, reason }) => Self::Refused {
                phase: "Isa".to_string(),
                offset: Some(*offset),
                obligation: (*reason).to_string(),
            },
            _ => Self::Error(e.to_string()),
        }
    }

    pub fn from_v2_error(e: &V2Error) -> Self {
        match e {
            V2Error::Refused(r) => Self::Refused {
                phase: format!("{:?}", r.phase),
                offset: r.offset,
                obligation: r.obligation.to_string(),
            },
            V2Error::Input(ShaderError::Unsupported { offset, what }) => Self::Refused {
                phase: "Unsupported".to_string(),
                offset: Some(*offset),
                obligation: (*what).to_string(),
            },
            V2Error::Input(ShaderError::Isa { offset, reason }) => Self::Refused {
                phase: "Isa".to_string(),
                offset: Some(*offset),
                obligation: (*reason).to_string(),
            },
            other => Self::Error(format!("{other:?}")),
        }
    }

    pub fn format(&self) -> String {
        match self {
            Self::Ok => "OK".to_string(),
            Self::Refused { phase, offset, obligation } => {
                let at = offset.map_or_else(|| "-".to_string(), |o| format!("{o:#x}"));
                format!("REFUSED phase={phase} offset={at} obligation={obligation:?}")
            }
            Self::Error(msg) => format!("ERROR {msg}"),
            Self::Panic(msg) => format!("PANIC {msg}"),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SnapshotSummary {
    pub at: Checkpoint,
    pub blocks: usize,
    pub values: usize,
    pub effects: usize,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ProvenanceSummary {
    pub compiler_verified: bool,
    pub accesses_present: bool,
    pub access_count: usize,
    pub accesses_by_kind: BTreeMap<String, usize>,
    pub accesses_by_role: BTreeMap<String, usize>,
    pub bounds_verified_count: usize,
    pub non_uniform_count: usize,
    pub access_signatures: Vec<String>,
    pub loop_caps: Vec<LoopCap>,
    pub loop_cap_guards_present: bool,
    pub loop_cap_guard_count: usize,
    pub has_loop_back_edges: bool,
    pub has_loop_report: bool,
}

fn desc_kind_bucket(kind: DescKind) -> &'static str {
    match kind {
        DescKind::Buffer => "Buffer",
        DescKind::TypedBuffer => "TypedBuffer",
        DescKind::Image(_) => "Image",
        DescKind::Sampler => "Sampler",
        DescKind::Bvh => "Bvh",
    }
}

fn image_dim_label(dim: ImageDim) -> &'static str {
    match dim {
        ImageDim::D1 => "1D",
        ImageDim::D2 => "2D",
        ImageDim::D3 => "3D",
        ImageDim::Cube => "Cube",
    }
}

fn desc_kind_detail(kind: DescKind) -> String {
    match kind {
        DescKind::Buffer => "Buffer".to_string(),
        DescKind::TypedBuffer => "TypedBuffer".to_string(),
        DescKind::Image(shape) => {
            let mut s = format!("Image({}", image_dim_label(shape.dim));
            if shape.arrayed {
                s.push_str(" array");
            }
            if shape.msaa {
                s.push_str(" msaa");
            }
            s.push(')');
            s
        }
        DescKind::Sampler => "Sampler".to_string(),
        DescKind::Bvh => "Bvh".to_string(),
    }
}

impl ProvenanceSummary {
    pub fn from_verified(p: &VerifiedProvenance) -> Self {
        let mut accesses_by_kind: BTreeMap<String, usize> = BTreeMap::new();
        let mut accesses_by_role: BTreeMap<String, usize> = BTreeMap::new();
        let mut bounds_verified_count = 0usize;
        let mut non_uniform_count = 0usize;
        let mut access_signatures = Vec::new();
        let (accesses_present, access_count) = match &p.accesses {
            Some(list) => {
                for ap in list {
                    *accesses_by_kind.entry(desc_kind_bucket(ap.kind).to_string()).or_default() += 1;
                    *accesses_by_role.entry(format!("{:?}", ap.role)).or_default() += 1;
                    if ap.bounds_verified {
                        bounds_verified_count += 1;
                    }
                    if ap.non_uniform {
                        non_uniform_count += 1;
                    }
                    let mut arms: Vec<String> = ap.arms.iter().map(|a| format!("{a:?}")).collect();
                    arms.sort_unstable();
                    access_signatures.push(format!(
                        "@{:#x} {} {:?} storage={} bounds={} nonuniform={} texel={:?} depth={} title_limit={:?} arms=[{}]",
                        ap.offset,
                        desc_kind_detail(ap.kind),
                        ap.role,
                        ap.storage,
                        ap.bounds_verified,
                        ap.non_uniform,
                        ap.texel,
                        ap.depth,
                        ap.title_limit,
                        arms.join(",")
                    ));
                }
                access_signatures.sort_unstable();
                (true, list.len())
            }
            None => (false, 0),
        };
        let mut loop_caps = p.loop_caps.clone();
        loop_caps.sort_unstable_by_key(|c| (c.offset, c.limit));
        let (loop_cap_guards_present, loop_cap_guard_count) = match &p.loop_cap_guards {
            Some(guards) => (true, guards.len()),
            None => (false, 0),
        };
        Self {
            compiler_verified: p.compiler_verified,
            accesses_present,
            access_count,
            accesses_by_kind,
            accesses_by_role,
            bounds_verified_count,
            non_uniform_count,
            access_signatures,
            loop_caps,
            loop_cap_guards_present,
            loop_cap_guard_count,
            has_loop_back_edges: p.has_loop_back_edges,
            has_loop_report: p.has_loop_report,
        }
    }

    pub fn format_one_line(&self) -> String {
        let verified = if self.compiler_verified { "yes" } else { "no" };
        let accesses_str = if !self.accesses_present {
            "accesses=none".to_string()
        } else if self.accesses_by_kind.is_empty() {
            format!("accesses={}", self.access_count)
        } else {
            let kinds: Vec<String> = self.accesses_by_kind.iter().map(|(k, n)| format!("{k}={n}")).collect();
            format!(
                "accesses={} ({}) bounds_verified={} non_uniform={}",
                self.access_count,
                kinds.join(", "),
                self.bounds_verified_count,
                self.non_uniform_count,
            )
        };
        let caps_str = if self.loop_caps.is_empty() {
            "loop_caps=0".to_string()
        } else {
            let items: Vec<String> = self.loop_caps.iter().map(|c| format!("{:#x}(limit={})", c.offset, c.limit)).collect();
            format!("loop_caps={} [{}]", self.loop_caps.len(), items.join(", "))
        };
        let guards_str = if self.loop_cap_guards_present {
            format!(" guards={}", self.loop_cap_guard_count)
        } else {
            String::new()
        };
        format!("verified={verified} {accesses_str} {caps_str}{guards_str}")
    }
}

#[derive(Clone, Debug)]
pub struct ShaderHeaderMeta {
    pub digest_hex: String,
    pub title_hex: String,
    pub host_width: u32,
    pub profile_label: String,
    pub float_contract_label: &'static str,
    pub robust_ssbo_loads: bool,
    pub host_isa_rdna2_aco: bool,
}

#[derive(Clone, Debug)]
pub struct ShaderRunCapture {
    pub disable_opt: bool,
    pub stage: Option<HwStage>,
    pub guest_wave64: Option<bool>,
    pub host_width: u32,
    pub workgroup_size: Option<[u32; 3]>,
    pub status: RunStatus,
    pub elapsed_ms: f64,
    pub wave_model: Option<WaveModel>,
    pub phases: Vec<(&'static str, Duration)>,
    pub pass_timings: Vec<PassEvent>,
    pub snapshots: Vec<SnapshotSummary>,
    pub spirv_stats: Option<SpirvStats>,
    pub provenance: Option<ProvenanceSummary>,
}

fn panic_payload_text(p: Box<dyn std::any::Any + Send>) -> String {
    p.downcast_ref::<&str>()
        .map(|s| (*s).to_string())
        .or_else(|| p.downcast_ref::<String>().cloned())
        .unwrap_or_else(|| "non-string panic payload".to_string())
}

/// Runs one translation (`translate_selected_with_provenance`) and one pass inspection (`v2_inspect_selected`), returning `Err` only on a compiler provenance mismatch.
pub fn capture_shader_run(container: &[u8], opts: &SpirvOptions) -> Result<ShaderRunCapture, String> {
    let host_width = opts.host_wave.map_or(0, |w| w.lanes());
    let started = Instant::now();
    let trans = catch_unwind(AssertUnwindSafe(|| {
        translate_selected_with_provenance(container, opts, Validation::Required)
    }));
    let elapsed_ms = started.elapsed().as_secs_f64() * 1e3;

    let mut stage = None;
    let mut workgroup_size = None;
    let mut spirv_stats = None;
    let mut provenance = None;
    let status = match trans {
        Ok(Ok((selected, verified))) => {
            check_selected_options_provenance(&selected, opts)
                .map_err(|e| format!("{} provenance mismatch: {e}", compiler_label(opts.compiler)))?;
            if let Some(id) = selected.translation_identity.as_ref()
                && id.options.disable_opt != opts.disable_opt
            {
                return Err(format!(
                    "{} provenance mismatch: requested disable_opt={} but v2 translated disable_opt={}",
                    compiler_label(opts.compiler),
                    opts.disable_opt,
                    id.options.disable_opt,
                ));
            }
            let shader = &selected.translated.shader;
            stage = Some(shader.stage);
            workgroup_size = shader.workgroup_size;
            spirv_stats = SpirvStats::of(&shader.spirv).ok();
            provenance = Some(ProvenanceSummary::from_verified(&verified));
            RunStatus::Ok
        }
        Ok(Err(e)) if e.compiler != opts.compiler => {
            return Err(format!(
                "{} provenance mismatch: selected {} but the failure came from {}: {e}",
                compiler_label(opts.compiler),
                compiler_label(opts.compiler),
                compiler_label(e.compiler),
            ));
        }
        Ok(Err(e)) => RunStatus::from_select_error(&e),
        Err(p) => RunStatus::Panic(panic_payload_text(p)),
    };

    let req = InspectRequest::default();
    let inspected = catch_unwind(AssertUnwindSafe(|| v2_inspect_selected(container, opts, &req)));
    let (guest_wave64, wave_model, phases, pass_timings, snapshots) = match inspected {
        Ok(Ok(report)) => {
            stage = stage.or(Some(report.stage));
            workgroup_size = workgroup_size.or(report.workgroup_size);
            let snaps = report
                .snapshots
                .iter()
                .map(|s| SnapshotSummary { at: s.at, blocks: s.blocks, values: s.values, effects: s.effects })
                .collect();
            (Some(report.guest_wave64), report.model, report.phases, report.pass_timings, snaps)
        }
        Ok(Err(_)) | Err(_) => (None, None, Vec::new(), Vec::new(), Vec::new()),
    };

    Ok(ShaderRunCapture {
        disable_opt: opts.disable_opt,
        stage,
        guest_wave64,
        host_width,
        workgroup_size,
        status,
        elapsed_ms,
        wave_model,
        phases,
        pass_timings,
        snapshots,
        spirv_stats,
        provenance,
    })
}

#[derive(Clone, Debug, PartialEq)]
pub struct PassProfileRow {
    pub phase: &'static str,
    pub pass: &'static str,
    pub calls: u32,
    pub changed_calls: u32,
    pub elapsed_us: u64,
    pub pct_of_total: f64,
    pub blocks_delta: Option<i64>,
    pub values_delta: Option<i64>,
}

/// Aggregates per-pass timings across rounds plus uncovered phase entries (matching `WavePassProfile`), sorted descending by elapsed time.
pub fn aggregate_pass_profile(phases: &[(&'static str, Duration)], pass_timings: &[PassEvent]) -> Vec<PassProfileRow> {
    struct Bucket {
        calls: u32,
        changed_calls: u32,
        elapsed_us: u64,
        blocks_delta: Option<i64>,
        values_delta: Option<i64>,
    }

    let mut buckets: BTreeMap<(&'static str, &'static str), Bucket> = BTreeMap::new();
    let mut has_opt_pass_events = false;
    let mut sum_wave_passes_us = 0u64;

    for ev in pass_timings {
        if ev.phase == Phase::Optimize {
            has_opt_pass_events = true;
        } else if ev.phase == Phase::Wave {
            sum_wave_passes_us = sum_wave_passes_us.saturating_add(ev.elapsed_us);
        }
        let key = (phase_label(ev.phase), ev.pass);
        let entry = buckets.entry(key).or_insert(Bucket {
            calls: 0,
            changed_calls: 0,
            elapsed_us: 0,
            blocks_delta: Some(0),
            values_delta: Some(0),
        });
        entry.calls = entry.calls.saturating_add(1);
        if ev.changed {
            entry.changed_calls = entry.changed_calls.saturating_add(1);
        }
        entry.elapsed_us = entry.elapsed_us.saturating_add(ev.elapsed_us);
        let db = i64::from(ev.blocks_after) - i64::from(ev.blocks_before);
        let dv = i64::from(ev.values_after) - i64::from(ev.values_before);
        entry.blocks_delta = Some(entry.blocks_delta.unwrap_or(0) + db);
        entry.values_delta = Some(entry.values_delta.unwrap_or(0) + dv);
    }

    for &(name, dur) in phases {
        let d_us = dur.as_micros().min(u128::from(u64::MAX)) as u64;
        let mapped = match name {
            "decode" => Some(("Decode", "phase::decode", d_us)),
            "lift" => Some(("Lift", "phase::lift", d_us)),
            "opt" if !has_opt_pass_events => Some(("Optimize", "phase::opt", d_us)),
            "bind" => Some(("Bind", "phase::bind", d_us)),
            "wave" => Some(("Wave", "wave::lower", d_us.saturating_sub(sum_wave_passes_us))),
            "emit" => Some(("Emit", "phase::emit", d_us)),
            _ => None,
        };
        if let Some((phase, pass, elapsed_us)) = mapped {
            let entry = buckets.entry((phase, pass)).or_insert(Bucket {
                calls: 0,
                changed_calls: 0,
                elapsed_us: 0,
                blocks_delta: None,
                values_delta: None,
            });
            entry.calls = entry.calls.saturating_add(1);
            entry.changed_calls = entry.changed_calls.saturating_add(1);
            entry.elapsed_us = entry.elapsed_us.saturating_add(elapsed_us);
        }
    }

    let total_us: u128 = buckets.values().map(|b| u128::from(b.elapsed_us)).sum();
    let mut rows: Vec<PassProfileRow> = buckets
        .into_iter()
        .map(|((phase, pass), b)| {
            let pct_of_total = if total_us == 0 {
                0.0
            } else {
                (b.elapsed_us as f64) * 100.0 / (total_us as f64)
            };
            PassProfileRow {
                phase,
                pass,
                calls: b.calls,
                changed_calls: b.changed_calls,
                elapsed_us: b.elapsed_us,
                pct_of_total,
                blocks_delta: b.blocks_delta,
                values_delta: b.values_delta,
            }
        })
        .collect();

    rows.sort_unstable_by(|a, b| {
        b.elapsed_us
            .cmp(&a.elapsed_us)
            .then_with(|| a.phase.cmp(b.phase))
            .then_with(|| a.pass.cmp(b.pass))
    });
    rows
}

fn format_stage(stage: Option<HwStage>) -> &'static str {
    stage.map_or("?", stage_name)
}

fn format_guest_wave(guest_wave64: Option<bool>) -> &'static str {
    match guest_wave64 {
        Some(true) => "w64",
        Some(false) => "w32",
        None => "w?",
    }
}

fn format_wg(wg: Option<[u32; 3]>) -> String {
    wg.map_or_else(|| "none".to_string(), |w| format!("{}x{}x{}", w[0], w[1], w[2]))
}

fn format_wave_model(model: Option<WaveModel>) -> String {
    model.map_or_else(|| "none".to_string(), |m| format!("{m:?}"))
}

fn format_opt_delta(v: Option<i64>) -> String {
    match v {
        Some(n) => format!("{n:+}"),
        None => "-".to_string(),
    }
}

pub fn render_pass_profile(header: &ShaderHeaderMeta, capture: &ShaderRunCapture) -> String {
    let mut out = String::from("== pass-profile ==\n");
    let _ = writeln!(
        out,
        "shader: digest={} title={} stage={} guest={} host=w{} profile={} float-contract={} robust-ssbo-loads={} host-isa-rdna2-aco={} wg={}",
        header.digest_hex,
        header.title_hex,
        format_stage(capture.stage),
        format_guest_wave(capture.guest_wave64),
        header.host_width,
        header.profile_label,
        header.float_contract_label,
        robust_ssbo_loads_label(header.robust_ssbo_loads),
        robust_ssbo_loads_label(header.host_isa_rdna2_aco),
        format_wg(capture.workgroup_size),
    );
    let phases_total_ms = capture.phases.iter().map(|(_, d)| d.as_secs_f64() * 1e3).sum::<f64>();
    let phase_parts: Vec<String> = capture
        .phases
        .iter()
        .map(|(name, d)| format!("{name}={:.3}ms", d.as_secs_f64() * 1e3))
        .collect();
    if phase_parts.is_empty() {
        let _ = writeln!(out, "timing: translate={:.3}ms phases=none", capture.elapsed_ms);
    } else {
        let _ = writeln!(
            out,
            "timing: translate={:.3}ms phases_total={:.3}ms ({})",
            capture.elapsed_ms,
            phases_total_ms,
            phase_parts.join(" ")
        );
    }

    let rows = aggregate_pass_profile(&capture.phases, &capture.pass_timings);
    let table_total_ms = rows.iter().map(|r| u128::from(r.elapsed_us)).sum::<u128>() as f64 / 1000.0;
    if rows.is_empty() {
        let _ = writeln!(out, "per-pass timing: (no pass or phase timings recorded)");
    } else {
        let _ = writeln!(out, "per-pass timing ({} entries, total={:.3}ms):", rows.len(), table_total_ms);
        let _ = writeln!(
            out,
            "  {:<10} {:<30} {:>5} {:>7} {:>10} {:>6} {:>9} {:>9}",
            "phase", "pass", "calls", "changed", "elapsed_ms", "pct", "d_blocks", "d_values"
        );
        for r in &rows {
            let _ = writeln!(
                out,
                "  {:<10} {:<30} {:>5} {:>7} {:>10.3} {:>5.1}% {:>9} {:>9}",
                r.phase,
                r.pass,
                r.calls,
                r.changed_calls,
                r.elapsed_us as f64 / 1000.0,
                r.pct_of_total,
                format_opt_delta(r.blocks_delta),
                format_opt_delta(r.values_delta),
            );
        }
    }

    let _ = writeln!(out, "summary:");
    let _ = writeln!(out, "  outcome: {}", capture.status.format());
    let _ = writeln!(out, "  wave_model: {}", format_wave_model(capture.wave_model));
    if let Some(last) = capture.snapshots.last() {
        let _ = writeln!(
            out,
            "  final_ir ({:?}): blocks={} values={} effects={}",
            last.at, last.blocks, last.values, last.effects
        );
    } else {
        let _ = writeln!(out, "  final_ir: none");
    }
    match capture.spirv_stats {
        Some(s) => {
            let _ = writeln!(out, "  spirv: words={} ops={} phis={} blocks={}", s.words, s.ops, s.phis, s.blocks);
        }
        None => {
            let _ = writeln!(out, "  spirv: unavailable");
        }
    }
    match &capture.provenance {
        Some(p) => {
            let _ = writeln!(out, "  provenance: {}", p.format_one_line());
        }
        None => {
            let _ = writeln!(out, "  provenance: unavailable");
        }
    }
    out
}

#[derive(Clone, Debug)]
pub struct OptDiffReport {
    pub header: ShaderHeaderMeta,
    pub opt_on: ShaderRunCapture,
    pub opt_off: ShaderRunCapture,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PassDiffRow {
    pub phase: &'static str,
    pub pass: &'static str,
    pub on_calls: u32,
    pub on_changed: u32,
    pub on_us: u64,
    pub off_calls: u32,
    pub off_changed: u32,
    pub off_us: u64,
}

pub fn diff_pass_events(on_events: &[PassEvent], off_events: &[PassEvent]) -> Vec<PassDiffRow> {
    let mut map: BTreeMap<(&'static str, &'static str), PassDiffRow> = BTreeMap::new();
    for ev in on_events {
        let key = (phase_label(ev.phase), ev.pass);
        let row = map.entry(key).or_insert(PassDiffRow {
            phase: key.0,
            pass: key.1,
            on_calls: 0,
            on_changed: 0,
            on_us: 0,
            off_calls: 0,
            off_changed: 0,
            off_us: 0,
        });
        row.on_calls = row.on_calls.saturating_add(1);
        if ev.changed {
            row.on_changed = row.on_changed.saturating_add(1);
        }
        row.on_us = row.on_us.saturating_add(ev.elapsed_us);
    }
    for ev in off_events {
        let key = (phase_label(ev.phase), ev.pass);
        let row = map.entry(key).or_insert(PassDiffRow {
            phase: key.0,
            pass: key.1,
            on_calls: 0,
            on_changed: 0,
            on_us: 0,
            off_calls: 0,
            off_changed: 0,
            off_us: 0,
        });
        row.off_calls = row.off_calls.saturating_add(1);
        if ev.changed {
            row.off_changed = row.off_changed.saturating_add(1);
        }
        row.off_us = row.off_us.saturating_add(ev.elapsed_us);
    }
    let mut rows: Vec<PassDiffRow> = map
        .into_values()
        .filter(|r| r.on_changed > 0 || r.off_changed > 0 || r.on_calls != r.off_calls)
        .collect();
    rows.sort_unstable_by(|a, b| {
        b.on_us
            .abs_diff(b.off_us)
            .cmp(&a.on_us.abs_diff(a.off_us))
            .then_with(|| b.on_calls.abs_diff(b.off_calls).cmp(&a.on_calls.abs_diff(a.off_calls)))
            .then_with(|| (b.on_changed + b.off_changed).cmp(&(a.on_changed + a.off_changed)))
            .then_with(|| a.phase.cmp(b.phase))
            .then_with(|| a.pass.cmp(b.pass))
    });
    rows
}

fn format_stat_row(out: &mut String, name: &str, on: Option<usize>, off: Option<usize>) {
    let on_str = on.map_or_else(|| "N/A".to_string(), |v| v.to_string());
    let off_str = off.map_or_else(|| "N/A".to_string(), |v| v.to_string());
    let delta_str = match (on, off) {
        (Some(a), Some(b)) => {
            let d = a as i64 - b as i64;
            if b > 0 {
                let pct = (d as f64) * 100.0 / (b as f64);
                format!("{d:+} ({pct:+.1}%)")
            } else {
                format!("{d:+}")
            }
        }
        _ => "N/A".to_string(),
    };
    let _ = writeln!(out, "  {:<10} {:>10} {:>10} {:>18}", name, on_str, off_str, delta_str);
}

fn multiset_diff_counts(a: &[String], b: &[String]) -> (usize, usize) {
    let mut counts_a: BTreeMap<&str, usize> = BTreeMap::new();
    let mut counts_b: BTreeMap<&str, usize> = BTreeMap::new();
    for s in a {
        *counts_a.entry(s.as_str()).or_default() += 1;
    }
    for s in b {
        *counts_b.entry(s.as_str()).or_default() += 1;
    }
    let only_a: usize = counts_a
        .iter()
        .map(|(k, &ca)| ca.saturating_sub(counts_b.get(k).copied().unwrap_or(0)))
        .sum();
    let only_b: usize = counts_b
        .iter()
        .map(|(k, &cb)| cb.saturating_sub(counts_a.get(k).copied().unwrap_or(0)))
        .sum();
    (only_a, only_b)
}

pub fn render_opt_diff(diff: &OptDiffReport) -> String {
    let mut out = String::from("== opt-diff ==\n");
    let stage = diff.opt_on.stage.or(diff.opt_off.stage);
    let guest = diff.opt_on.guest_wave64.or(diff.opt_off.guest_wave64);
    let _ = writeln!(
        out,
        "shader: digest={} title={} stage={} guest={} host=w{} profile={} float-contract={} robust-ssbo-loads={} host-isa-rdna2-aco={}",
        diff.header.digest_hex,
        diff.header.title_hex,
        format_stage(stage),
        format_guest_wave(guest),
        diff.header.host_width,
        diff.header.profile_label,
        diff.header.float_contract_label,
        robust_ssbo_loads_label(diff.header.robust_ssbo_loads),
        robust_ssbo_loads_label(diff.header.host_isa_rdna2_aco),
    );
    let _ = writeln!(
        out,
        "elapsed: opt=ON {:.3}ms | opt=OFF {:.3}ms (delta={:+.3}ms)",
        diff.opt_on.elapsed_ms,
        diff.opt_off.elapsed_ms,
        diff.opt_on.elapsed_ms - diff.opt_off.elapsed_ms,
    );

    let route_tag = if diff.opt_on.wave_model == diff.opt_off.wave_model { "same" } else { "DIFFERS" };
    let _ = writeln!(
        out,
        "wave_route: opt=ON {} | opt=OFF {} [{route_tag}]",
        format_wave_model(diff.opt_on.wave_model),
        format_wave_model(diff.opt_off.wave_model),
    );

    let status_tag = if diff.opt_on.status == diff.opt_off.status { "same" } else { "DIFFERS" };
    let _ = writeln!(out, "status: [{status_tag}]");
    let _ = writeln!(out, "  opt=ON : {}", diff.opt_on.status.format());
    let _ = writeln!(out, "  opt=OFF: {}", diff.opt_off.status.format());

    let _ = writeln!(out, "spirv_stats:");
    let _ = writeln!(out, "  {:<10} {:>10} {:>10} {:>18}", "metric", "opt=ON", "opt=OFF", "delta (ON-OFF)");
    let on_s = diff.opt_on.spirv_stats;
    let off_s = diff.opt_off.spirv_stats;
    format_stat_row(&mut out, "words", on_s.map(|s| s.words), off_s.map(|s| s.words));
    format_stat_row(&mut out, "ops", on_s.map(|s| s.ops), off_s.map(|s| s.ops));
    format_stat_row(&mut out, "phis", on_s.map(|s| s.phis), off_s.map(|s| s.phis));
    format_stat_row(&mut out, "blocks", on_s.map(|s| s.blocks), off_s.map(|s| s.blocks));

    let _ = writeln!(out, "provenance:");
    let _ = writeln!(
        out,
        "  opt=ON : {}",
        diff.opt_on.provenance.as_ref().map_or_else(|| "unavailable".to_string(), ProvenanceSummary::format_one_line)
    );
    let _ = writeln!(
        out,
        "  opt=OFF: {}",
        diff.opt_off.provenance.as_ref().map_or_else(|| "unavailable".to_string(), ProvenanceSummary::format_one_line)
    );
    match (&diff.opt_on.provenance, &diff.opt_off.provenance) {
        (Some(on_p), Some(off_p)) => {
            let acc_delta = on_p.access_count as i64 - off_p.access_count as i64;
            if on_p.accesses_present != off_p.accesses_present {
                let _ = writeln!(
                    out,
                    "  access_sets: DIFFERS (present opt=ON:{} opt=OFF:{}, delta={acc_delta:+})",
                    on_p.accesses_present, off_p.accesses_present
                );
            } else if on_p.access_signatures == off_p.access_signatures {
                let _ = writeln!(out, "  access_sets: same (delta={acc_delta:+})");
            } else {
                let (only_on, only_off) = multiset_diff_counts(&on_p.access_signatures, &off_p.access_signatures);
                let _ = writeln!(
                    out,
                    "  access_sets: DIFFERS (delta={acc_delta:+}, only_in_on={only_on}, only_in_off={only_off})"
                );
            }
            let mut all_kinds: BTreeMap<&str, (usize, usize)> = BTreeMap::new();
            for (k, &n) in &on_p.accesses_by_kind {
                all_kinds.entry(k.as_str()).or_default().0 = n;
            }
            for (k, &n) in &off_p.accesses_by_kind {
                all_kinds.entry(k.as_str()).or_default().1 = n;
            }
            let kind_deltas: Vec<String> = all_kinds
                .into_iter()
                .filter_map(|(k, (a, b))| (a != b).then(|| format!("{k}={:+}", a as i64 - b as i64)))
                .collect();
            if !kind_deltas.is_empty() {
                let _ = writeln!(out, "  kind_deltas: {}", kind_deltas.join(" "));
            }
            let cap_delta = on_p.loop_caps.len() as i64 - off_p.loop_caps.len() as i64;
            let cap_tag = if on_p.loop_caps == off_p.loop_caps { "same" } else { "DIFFERS" };
            let _ = writeln!(out, "  loop_caps: {cap_tag} (delta={cap_delta:+})");
        }
        _ => {
            let _ = writeln!(out, "  access_sets: N/A");
            let _ = writeln!(out, "  loop_caps: N/A");
        }
    }

    let on_runs = diff.opt_on.pass_timings.len();
    let on_chg = diff.opt_on.pass_timings.iter().filter(|e| e.changed).count();
    let on_us: u128 = diff.opt_on.pass_timings.iter().map(|e| u128::from(e.elapsed_us)).sum();
    let off_runs = diff.opt_off.pass_timings.len();
    let off_chg = diff.opt_off.pass_timings.iter().filter(|e| e.changed).count();
    let off_us: u128 = diff.opt_off.pass_timings.iter().map(|e| u128::from(e.elapsed_us)).sum();
    let _ = writeln!(out, "passes:");
    let _ = writeln!(out, "  opt=ON : runs={on_runs} changed={on_chg} time={:.3}ms", on_us as f64 / 1000.0);
    let _ = writeln!(out, "  opt=OFF: runs={off_runs} changed={off_chg} time={:.3}ms", off_us as f64 / 1000.0);
    let _ = writeln!(
        out,
        "  delta  : runs={:+} changed={:+} time={:+.3}ms",
        on_runs as i64 - off_runs as i64,
        on_chg as i64 - off_chg as i64,
        (on_us as f64 - off_us as f64) / 1000.0,
    );
    let pass_diffs = diff_pass_events(&diff.opt_on.pass_timings, &diff.opt_off.pass_timings);
    if pass_diffs.is_empty() {
        let _ = writeln!(out, "  (no changed or diverging pass events)");
    } else {
        let shown = pass_diffs.len().min(MAX_DIFF_PASSES);
        let _ = writeln!(out, "  top changed/diverging passes (showing {shown} of {}):", pass_diffs.len());
        let _ = writeln!(
            out,
            "    {:<10} {:<28} {:<20} {:<20} {:>10}",
            "phase", "pass", "on(calls/chg/ms)", "off(calls/chg/ms)", "d_ms"
        );
        for r in pass_diffs.iter().take(shown) {
            let on_cell = format!("{}/{}/{:.3}ms", r.on_calls, r.on_changed, r.on_us as f64 / 1000.0);
            let off_cell = format!("{}/{}/{:.3}ms", r.off_calls, r.off_changed, r.off_us as f64 / 1000.0);
            let d_ms = (r.on_us as f64 - r.off_us as f64) / 1000.0;
            let _ = writeln!(
                out,
                "    {:<10} {:<28} {:<20} {:<20} {:>+9.3}ms",
                r.phase, r.pass, on_cell, off_cell, d_ms
            );
        }
    }
    out
}

#[cfg(test)]
#[path = "inspect_profile_tests.rs"]
mod tests;
