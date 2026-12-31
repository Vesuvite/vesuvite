//! `veprof_interfaces`: captured cases under the lists and under the records interface, on the RTX 4090 alone, every output byte for byte.

mod alone;
mod before;
mod binding;
mod checked;
mod corners;
mod explain;
mod form;
mod form_text;
mod given;
mod in_game_form;
mod in_rows;
mod in_turn;
mod machine_code;
mod many;
mod pick_cost;
mod report;
mod starts;
mod two_forms;
mod verdict;
mod writers;

use std::collections::{BTreeMap, BTreeSet};
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use ash::vk;
use vesuvite_perf_format::{StringTable, ValidatedPipelineInputs};

use self::checked::{Checked, modules};
use self::form::On;
use self::report::{Against, Line, append, hashes_by_line, programs, read, stable_name, summary, tuple_of};
use self::verdict::{Verdict, difference, judge};
use super::bench::{Admission, Id, TARGET, depth_before, excluded, select};
use super::exec_stats::{is_binary_size_stat_name, is_register_stat_name};
use super::executor::engine_desc::NOT_RECORDED;
use super::executor::game_set::Binding;
use super::executor::bench_run::{BenchSchedule, L2Flusher, bench_plan, build_bench_pipeline, draws_linked};
use super::executor::{PipelineBundle, PipelineCreation, ReportMemory, RunOutput, Start, build_linked_pipeline_in, build_pipeline_for_plan, run_plan_from};
use super::pipeline_state::indirect_record_words;
use self::alone::Alone;
use super::records::captured::{Reach, reach, use_starts};
use super::records::own;
use super::records::plan::{lists_as_live, under_records};
use super::records::judge::judge as judge_recording;
use super::records::starts::Starts;
use super::records::translate::{CheckPicks, Sets, translate};
use super::session_coverage::{ENV_VEPROF_SESSION, SessionPipelines, session_pipelines};
use super::types::{AdmittedSample, BufferSlice, CaseId, Stage1Candidate, ObservableOutputKind, ReplayDispatch, ReplayEnvConfig, ReplayMode, ReplayPlan, StageCombo, StageRole, TargetDeviceProfile};
use super::vk_device::{ReplayHost, TargetDevice};
use crate::LiveInputs;

/// The file of result lines, which also says what is done: the next turn goes on behind it.
const ENV_OUT: &str = "VSV_INTERFACES_OUT";
/// Shader pairs to take before all others, one a line.
const ENV_FIRST: &str = "VSV_INTERFACES_FIRST";
/// Hashes of the programs the game draws.
const ENV_DRAWN: &str = "VSV_INTERFACES_DRAWN";
const ENV_CASES: &str = "VSV_INTERFACES_CASES";
/// No case starts later than this many seconds into the program.
const ENV_SECONDS: &str = "VSV_INTERFACES_SECONDS";
/// `run` (default), `admit` (no card: what would run and why the rest would not), `compile` (both forms' pipelines into the cache, nothing sent to the card, so it needs no turn), `time` (the proven cases of the results; an exclusive turn), `picks` (what the pick check costs them; the same), `starts` (both forms with their views moved off 16 bytes against the lists' unmoved answer), `many` (the draw 500 times in one pass, with the pick check and without, whole and linked pipelines), `binding` (a proven case with plain sets against the game's descriptor buffer) or `report`. Times are taken bound as in the game.
const ENV_MODE: &str = "VSV_INTERFACES_MODE";
/// A program asked before the first case and behind each: anything but success ends the run, so a fault in the kernel log is known by its case.
const ENV_GUARD: &str = "VSV_INTERFACES_GUARD";
/// Programs that may read through a root view past its end: one a line, first on it; a line behind `#` is struck. They stay off the card.
const ENV_HELD: &str = "VSV_INTERFACES_HELD";
/// One program of that list to let through all the same, by its 16 digits; its cases say so in their line.
const ENV_LET_THROUGH: &str = "VSV_INTERFACES_LET_THROUGH";
/// `first`, `pixel` or `both`: these stages of the records form with the check of view heap picks, whose report buffer then lies in PC memory as in the game.
const ENV_CHECK_PICKS: &str = "VSV_INTERFACES_CHECK_PICKS";
/// A folder for the records modules of every case of an admit run, each under its hash: to compare them with the game's.
const ENV_MODULES: &str = "VSV_INTERFACES_MODULES";
/// `1`: a run times both forms of a case it has proven, in the same turn.
/// Modules from outside, for the modes admit, compile and given (see `given::parse`).
const ENV_GIVEN: &str = "VSV_INTERFACES_GIVEN";
/// Records modules with a push plan of their own, each in the place of its program's (see `own::parse`): one of our replacements against the title's program.
const ENV_OWN: &str = "VSV_INTERFACES_OWN_RECORDS";
/// A folder for the outputs of both forms where they differ, to look at them.
const ENV_FAULT_OUTPUTS: &str = "VSV_INTERFACES_FAULT_OUTPUTS";
/// The outputs of the first stage that the mode corners writes, separated by commas; without it all.
const ENV_OUTPUTS: &str = "VSV_INTERFACES_OUTPUTS";
/// The images each program shares with the pass before it, for the mode before (see `before::parse`).
const ENV_SHARED: &str = "VSV_INTERFACES_SHARED";
const ENV_TIMED: &str = "VSV_INTERFACES_TIMED";
/// The mode given times its draws as these rows (see `rows::parse`) in place of one draw a pass.
const ENV_ROWS: &str = "VSV_INTERFACES_ROWS";
/// Given modules, by name and separated by commas, that the mode given times although their outputs differ; it says so.
const ENV_TIME_DIFFERING: &str = "VSV_INTERFACES_TIME_DIFFERING";
/// The model has the least a device may offer.
const GROUPS_OF_A_4090: [u32; 3] = [i32::MAX as u32, 65_535, 65_535];
/// How long the reads by address of one case are followed.
const REACH_TIME: Duration = Duration::from_secs(60);
const OTHER_CLEAR: [f32; 4] = [0.25; 4];
const PATTERN: u8 = 0x3a;
/// Of one pass over one form. The passes alternate, and each one's median is printed: the driver's own threads can slow the card for a while, which must not look like a gain.
const TIMED: BenchSchedule = BenchSchedule { warmup: 2, iters: 5, cold_l2: true, ahead_mib: 0 };
const TIMED_PASSES: usize = 8;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Mode {
    Run,
    Admit,
    Compile,
    Time,
    Picks,
    Starts,
    Many,
    /// Plain sets against the game's binding.
    Binding,
    /// Every output of a draw's first stage and its pictures into files.
    Corners,
    /// What every draw paints, lists and records, into files.
    Pictures,
    /// The modules of [`ENV_GIVEN`] against the program's lists, and their times.
    Given,
    /// Every module behind different things that ran right before it.
    Before,
    Report,
}

#[derive(Clone, Debug)]
struct Config {
    out: PathBuf,
    mode: Mode,
    cases: usize,
    seconds: u64,
    first: Vec<Vec<u64>>,
    drawn: Option<BTreeSet<u64>>,
    session: Option<PathBuf>,
    guard: Option<PathBuf>,
    held: BTreeSet<u64>,
    let_through: Option<u64>,
    check_picks: CheckPicks,
    modules: Option<PathBuf>,
    timed: bool,
    rows: Vec<super::executor::rows::Row>,
    time_differing: BTreeSet<String>,
    given: Vec<given::Given>,
    own: Vec<own::Own>,
    outputs: Vec<String>,
    shared: Vec<(String, Vec<super::executor::before::SharedImage>)>,
    form: form::Chosen,
}

impl Config {
    fn parse(get: impl Fn(&str) -> Option<String>, file: impl Fn(&str) -> Result<String, String>) -> Result<Self, String> {
        let number = |name: &str, default: u64| match get(name) {
            None => Ok(default),
            Some(raw) => raw.parse().ok().filter(|&n| n > 0).ok_or_else(|| format!("{name} must be a number above 0, got {raw:?}")),
        };
        let hashes = |name: &str| -> Result<Option<Vec<Vec<u64>>>, String> {
            let Some(path) = get(name) else { return Ok(None) };
            let lines = hashes_by_line(&file(&path)?);
            if lines.is_empty() { Err(format!("{name}: {path} names no shader")) } else { Ok(Some(lines)) }
        };
        let out = get(ENV_OUT).filter(|p| !p.trim().is_empty()).map(PathBuf::from).ok_or_else(|| format!("{ENV_OUT} names no file for the results"))?;
        let mode = match get(ENV_MODE).as_deref() {
                None | Some("run") => Mode::Run,
                Some("admit") => Mode::Admit,
                Some("compile") => Mode::Compile,
                Some("time") => Mode::Time,
                Some("picks") => Mode::Picks,
                Some("starts") => Mode::Starts,
                Some("many") => Mode::Many,
                Some("binding") => Mode::Binding,
                Some("corners") => Mode::Corners,
                Some("pictures") => Mode::Pictures,
                Some("given") => Mode::Given,
                Some("before") => Mode::Before,
                Some("report") => Mode::Report,
                Some(other) => return Err(format!("{ENV_MODE}={other:?} is none of run, admit, compile, time, picks, starts, many, binding, corners, pictures, given, before, report")),
        };
        let timed = match get(ENV_TIMED).as_deref() {
            None | Some("0") => false,
            Some("1") => true,
            Some(other) => return Err(format!("{ENV_TIMED} is 0 or 1, got {other:?}")),
        };
        Ok(Self {
            form: form::Chosen::parse(&get, mode, timed, &out)?,
            out,
            mode,
            timed,
            cases: number(ENV_CASES, 40)? as usize,
            seconds: number(ENV_SECONDS, 240)?,
            first: hashes(ENV_FIRST)?.unwrap_or_default(),
            drawn: hashes(ENV_DRAWN)?.map(|lines| lines.into_iter().flatten().collect()),
            session: get(ENV_VEPROF_SESSION).map(PathBuf::from),
            guard: get(ENV_GUARD).map(PathBuf::from),
            held: hashes(ENV_HELD)?.unwrap_or_default().iter().map(|line| line[0]).collect(),
            modules: get(ENV_MODULES).map(PathBuf::from),
            outputs: get(ENV_OUTPUTS).map_or(Vec::new(), |said| said.split(',').map(str::to_owned).collect()),
            shared: get(ENV_SHARED).map_or(Ok(Vec::new()), |said| before::parse(&said))?,
            own: get(ENV_OWN).map_or(Ok(Vec::new()), |said| own::parse(&said))?,
            given: get(ENV_GIVEN).map_or(Ok(Vec::new()), |said| given::parse(&said))?,
            rows: get(ENV_ROWS).map_or(Ok(Vec::new()), |said| super::executor::rows::parse(&said)).map_err(|e| format!("{ENV_ROWS}: {e}"))?,
            time_differing: get(ENV_TIME_DIFFERING).map_or(BTreeSet::new(), |said| said.split(',').map(str::to_owned).collect()),
            check_picks: CheckPicks::parse(get(ENV_CHECK_PICKS).as_deref()).map_err(|e| format!("{ENV_CHECK_PICKS}: {e}"))?,
            let_through: match get(ENV_LET_THROUGH) {
                None => None,
                Some(raw) => match hashes_by_line(&raw).as_slice() {
                    [line] if line.len() == 1 && raw.len() == 16 => Some(line[0]),
                    _ => return Err(format!("{ENV_LET_THROUGH} names one program by its 16 digits, got {raw:?}")),
                },
            },
        })
    }
}

/// The cases still to do, best first: the listed pairs in their order, one sample of every pipeline before a second of any, then by card time.
fn order(ids: &[(CaseId, String)], first: &[Vec<u64>], session: Option<&SessionPipelines>) -> Vec<CaseId> {
    let ms: BTreeMap<&str, f64> = session.iter().flat_map(|s| &s.pipelines).map(|p| (p.tuple.as_str(), p.gpu_ms)).collect();
    let mut seen: BTreeMap<&str, usize> = BTreeMap::new();
    let mut ranked: Vec<_> = ids
        .iter()
        .map(|(id, name)| {
            let tuple = tuple_of(name);
            let has: BTreeSet<u64> = programs(tuple).collect();
            let listed = first.iter().position(|pair| pair.iter().all(|h| has.contains(h))).unwrap_or(first.len());
            let sample = seen.entry(tuple).or_default();
            *sample += 1;
            (listed, *sample, ms.get(tuple).copied().unwrap_or(0.0), id)
        })
        .collect();
    ranked.sort_by(|a, b| (a.0, a.1).cmp(&(b.0, b.1)).then(b.2.total_cmp(&a.2)).then(a.3.cmp(b.3)));
    ranked.into_iter().map(|r| r.3.clone()).collect()
}

struct Turn<'a> {
    inputs: &'a LiveInputs,
    validated: Vec<ValidatedPipelineInputs<'a>>,
    strings: Vec<&'a StringTable>,
    admission: &'a Admission,
    sets: &'a Sets,
    names: &'a BTreeMap<CaseId, String>,
    held: &'a BTreeSet<u64>,
    let_through: Option<u64>,
    report: ReportMemory,
}

/// Both forms of one case, ready for the card.
struct Forms {
    lists: ReplayPlan,
    records: ReplayPlan,
    depth: Option<Vec<u8>>,
    notes: Vec<String>,
    /// See [`super::records::plan::RecordsSet::first_outputs`].
    first_outputs: Vec<vesuvite_shader::emit_spirv::IoSemantic>,
}

impl Forms {
    /// See [`ReplayPlan::loops_watched`], of both forms.
    fn loops_watched(&self) -> bool {
        [&self.lists, &self.records].iter().all(|plan| plan.loops_watched())
    }

    /// The byte untouched images start from: small ordinary numbers in every format, or zeros where a read of them could become an unbounded offset.
    fn image_start(&self) -> u8 {
        if self.records.records.as_ref().is_none_or(|r| r.has_root_views) { 0 } else { PATTERN }
    }

    /// The same case with other bytes in the outputs `keys`, in both forms: a capture taken when the result was already there cannot show that the work writes it. `None` where nothing changes by that.
    fn started_anew(&self, keys: &[String]) -> Option<Self> {
        let image = self.image_start();
        let changed = std::cell::Cell::new(false);
        let anew = |plan: &ReplayPlan| {
            let mut plan = plan.clone();
            let fill = |bytes: &mut [u8], with: u8| {
                changed.set(changed.get() || bytes.iter().any(|&b| b != with));
                bytes.fill(with);
            };
            for spec in self.lists.observable_outputs.iter().filter(|s| keys.contains(&s.key)) {
                match spec.kind {
                    ObservableOutputKind::StorageImage { tex_idx } => plan.textures[tex_idx].subresources.iter_mut().for_each(|s| fill(&mut s.bytes, image)),
                    ObservableOutputKind::Buffer { buf_idx } => {
                        for range in written(&self.lists, buf_idx) {
                            fill(&mut plan.buffers[buf_idx].bytes[range], 0);
                        }
                    }
                    // A target cleared to 0 cannot show an export of 0.
                    ObservableOutputKind::ColorAttachment { att_idx } => {
                        if let Some(Some(target)) = plan.color_attachments.get_mut(att_idx) {
                            changed.set(changed.get() || target.clear_color_f32 != OTHER_CLEAR || target.clear_color_u32 != [7; 4]);
                            (target.clear_color_f32, target.clear_color_u32) = (OTHER_CLEAR, [7; 4]);
                        }
                    }
                    ObservableOutputKind::DepthAttachment { .. } => {}
                }
            }
            plan
        };
        let (lists, records) = (anew(&self.lists), anew(&self.records));
        changed.get().then(|| Self { lists, records, depth: self.depth.clone(), notes: Vec::new(), first_outputs: self.first_outputs.clone() })
    }
}

/// Whether the work goes through its views off 16: the lists' form again with those views null. Asked only where zeros in their place cannot become an unbounded offset, and where the order of the writes is not open.
fn through_starts(dev: &TargetDevice, forms: &Forms, seen: &RunOutput, report: ReportMemory) -> Result<Option<String>, String> {
    let starts = Starts::of(&forms.lists);
    if !starts.any() {
        return Ok(None);
    }
    if forms.records.records.as_ref().is_none_or(|r| r.has_root_views) {
        return Ok(Some("whether the work goes through its views off 16 was not asked: it has root views".into()));
    }
    let bundle = build(dev, &forms.lists, vk::PipelineCreateFlags::empty())?;
    let start = Start { depth: forms.depth.as_deref(), count: true, report, ..Start::default() };
    let without = run_plan_from(dev, &starts.without(&forms.lists), &bundle, start)?;
    Ok(Some(match difference(&seen.outputs, &without.outputs) {
        Some(d) => format!("the work goes through its views off 16: null, they change {} bytes of {}", d.bytes, d.output),
        None => "the work shows no use of its views off 16: null, they change nothing".into(),
    }))
}

/// Why the captured call does nothing, whatever its programs are.
fn no_work(plan: &ReplayPlan) -> Option<&'static str> {
    let args = |buf: usize| plan.buffers.get(buf).map_or(&[][..], |b| b.bytes.as_slice());
    let all_zero = |buf: usize, stride: u32, count: u32, words: usize| {
        (0..count).all(|i| indirect_record_words::<3>(args(buf), stride, i).is_some_and(|r| r[..words].contains(&0)))
    };
    match &plan.dispatch {
        ReplayDispatch::ComputeDirect { groups } | ReplayDispatch::Mesh { groups } => groups.contains(&0).then_some("no groups"),
        ReplayDispatch::ComputeSplit { parts } | ReplayDispatch::ComputeIndirectSplit { parts, .. } => parts.iter().all(|p| p.groups.contains(&0)).then_some("no groups"),
        ReplayDispatch::Draw { vertex_count: n, instance_count, .. } | ReplayDispatch::DrawIndexed { index_count: n, instance_count, .. } => {
            (*n == 0 || *instance_count == 0).then_some("no vertices")
        }
        &ReplayDispatch::ComputeIndirectDirect { args_buf_idx, stride, count } => all_zero(args_buf_idx, stride, count, 3).then_some("the indirect arguments ask for no groups"),
        &ReplayDispatch::MeshIndirect { args_buf_idx, stride, effective_count, .. } => {
            all_zero(args_buf_idx, stride, effective_count, 3).then_some("the indirect arguments ask for no groups")
        }
        &ReplayDispatch::DrawIndirect { args_buf_idx, stride, effective_count, .. } | &ReplayDispatch::DrawIndexedIndirect { args_buf_idx, stride, effective_count, .. } => {
            all_zero(args_buf_idx, stride, effective_count, 2).then_some("the indirect arguments ask for no vertices")
        }
    }
}

/// The bytes of a buffer that some writable view of the case shows; what lies between them may be an input.
fn written(lists: &ReplayPlan, buf_idx: usize) -> Vec<std::ops::Range<usize>> {
    use vesuvite_perf_format::v1::BindingSourceKind::{ResourceHeap, RootUav, TableUav};
    let views = lists.guest.views.iter().filter(|(place, _)| matches!(place.source, TableUav | ResourceHeap));
    let slices = views.filter_map(|(_, slot)| lists.set0_slots.iter().find(|b| b.slot == *slot)?.storage_buf_slice());
    let roots = lists.guest.root_descs.iter().filter(|((_, source, _), _)| *source == RootUav).map(|(_, (slice, _))| *slice);
    let len = lists.buffers[buf_idx].bytes.len();
    let range = |s: BufferSlice| (s.byte_offset as usize).min(len)..((s.byte_offset + s.byte_len) as usize).min(len);
    slices.chain(roots).filter(|s| s.buf_idx == buf_idx).map(range).collect()
}

fn build<'d>(dev: &'d TargetDevice, plan: &ReplayPlan, flags: vk::PipelineCreateFlags) -> Result<Box<PipelineBundle<'d>>, String> {
    match dev.with_persistent_cache(|cache| build_pipeline_for_plan(dev, plan, cache, flags, None))? {
        PipelineCreation::Created(bundle) => Ok(bundle),
        PipelineCreation::CompileRequired => Err("pipeline creation reported compile-required without being asked to".into()),
    }
}

/// The begin of the reason of a case that is kept off the records by name.
const HELD: &str = "held on the lists: ";

impl Turn<'_> {
    /// Why a case is not run on records, whatever its plan is.
    fn held_off(&self, from: &Stage1Candidate) -> Option<String> {
        let (role, hash) = from.stage_hashes.iter().find(|(_, hash)| self.held.contains(hash) && self.let_through != Some(*hash))?;
        Some(format!("{HELD}{role:?} {hash:016x} may read past the end of a root view"))
    }

    /// `Err` holds the verdict of a case that has no two forms.
    fn forms(&self, sample: &AdmittedSample) -> Result<Forms, Verdict> {
        let from = &sample.candidate;
        let not_run = |why: String| Verdict::NotRun { why };
        if let Some(why) = self.held_off(from) {
            return Err(not_run(why));
        }
        let set = match self.sets.get(&from.case_id) {
            Some(Ok(set)) => set,
            Some(Err(why)) => return Err(not_run(format!("records: {why}"))),
            None => return Err(Verdict::Failed { why: "was not translated for the records interface".into() }),
        };
        let plan = self.admission.cov.replay_plan(sample, TARGET, &self.validated, &self.strings, &self.admission.profiles);
        let lists = plan.map_err(|why| Verdict::Failed { why: format!("lists: {why}") })?;
        let records = under_records(&lists, set).map_err(|why| not_run(format!("records: {why}")))?;
        let judged = self.validated[from.capture_index].samples.get(from.capture_sample_ordinal).and_then(|sample| judge_recording(sample, &lists, Some(set)));
        let mut notes = match &judged {
            Some(judged) => [judged.modules.clone(), vec![judged.verdict().map_err(|why| Verdict::Failed { why })?]].concat(),
            None => Vec::new(),
        };
        let lists = lists_as_live(&lists, set).map_err(|why| not_run(format!("lists: {why}")))?;
        if let Some(hash) = self.let_through.filter(|hash| self.held.contains(hash) && from.stage_hashes.iter().any(|s| s.1 == *hash)) {
            notes.push(format!("{hash:016x} is held on the lists and was let through by name"));
        }
        let depth = lists.depth_attachment.is_some().then(|| depth_before(&self.inputs.captures[from.capture_index].1, from.capture_sample_ordinal, &lists));
        let depth = match depth {
            Some(Ok(depth)) => Some(depth),
            Some(Err(why)) => {
                notes.push(format!("the depth target starts cleared: {why}"));
                None
            }
            None => None,
        };
        if let Some(why) = no_work(&records) {
            return Err(Verdict::Empty { why: format!("kept off the card: {why}") });
        }
        notes.extend(explain::apart(&lists));
        notes.extend(Starts::of(&lists).note());
        let padded = records.records.as_ref().map_or(0, |r| r.padded);
        if padded != 0 {
            notes.push(format!("{padded} padded constants"));
        }
        Ok(Forms { lists, records, depth, notes, first_outputs: set.first_outputs.clone() })
    }

    fn compare(&self, on: On<'_>, sample: &AdmittedSample) -> Line {
        let name = self.names[&sample.candidate.case_id].clone();
        let forms = match self.forms(sample) {
            Ok(forms) => forms,
            Err(verdict) => return Line::bare(name, verdict),
        };
        let modules: Vec<String> = forms.lists.stages.iter().map(|s| format!("lists {:?} blake3 {}", s.role, checked::hash(&s.spirv_words))).collect();
        let failed = |why: String, notes| Line { notes, modules: modules.clone(), ..Line::bare(name.clone(), Verdict::Failed { why }) };
        let (mut verdict, mut seen) = match run_both(on, &forms, self.report) {
            Ok(ran) => ran,
            Err(why) => return failed(why, forms.notes),
        };
        let mut notes = forms.notes.clone();
        if on.records.game.is_some() && forms.records.graphics_state.is_some() {
            notes.push(NOT_RECORDED.into());
        }
        let mut ran = forms;
        // Without lists beside them nothing says what the records should have written from another start.
        if on.lists.is_some() && !seen.untouched.is_empty() && !verdict.is_fault() && seen.shaded != Some(0) {
            let start = format!("images from byte {:#04x}, buffers from zeros, color targets from {}", ran.image_start(), OTHER_CLEAR[0]);
            match ran.started_anew(&seen.untouched).map(|anew| (run_both(on, &anew, self.report), anew)) {
                None => notes.push(format!("untouched outputs hold the start they would be given: {start}")),
                Some((Ok((again, after)), anew)) if again.is_fault() || again.proves() && after.untouched.len() < seen.untouched.len() => {
                    notes.push(format!("the capture already held what the work writes, so {} started anew: {start}", seen.untouched.join(", ")));
                    (verdict, seen, ran) = (again, after, anew);
                }
                Some((Ok(_), _)) => notes.push(format!("untouched outputs stay untouched from another start too: {start}")),
                Some((Err(why), _)) => return failed(format!("started anew, {start}: {why}"), notes),
            }
        }
        notes.extend(explain::untouched(&ran.lists, &seen.untouched));
        if !seen.picks.is_empty() {
            let said: Vec<String> = seen.picks.iter().map(|p| format!("{:016x} {} behind the pool", p.program, p.times)).collect();
            notes.push(format!("the pick check saw {}", said.join(", ")));
        }
        if let (Verdict::Equal, Some(dev)) = (&verdict, on.lists) {
            // Of the very start whose outputs `seen` holds.
            match through_starts(dev, &ran, &seen, self.report) {
                Ok(said) => notes.extend(said),
                Err(why) => return failed(format!("with its views off 16 null: {why}"), notes),
            }
        }
        let verdict = verdict.with_loops(ran.loops_watched());
        Line { shaded: seen.shaded, outputs: seen.outputs.len(), written: [seen.written_bytes, seen.total_output_bytes], untouched: seen.untouched, notes, modules, ..Line::bare(name.clone(), verdict) }
    }

    /// Fills the cache with what `compare` builds unless the lists differ from themselves.
    fn compile(&self, dev: &TargetDevice, sample: &AdmittedSample) -> Result<(), String> {
        let forms = self.forms(sample).map_err(|v| format!("{v:?}"))?;
        for binding in Binding::ALL {
            dev.set_binding(binding)?;
            for plan in [&forms.lists, &forms.records] {
                build(dev, plan, vk::PipelineCreateFlags::empty())?;
            }
        }
        binding::compile(dev, &forms)
    }

    /// As the game binds, unless `VSV_VEPROF_BINDING` says otherwise.
    fn time(&self, dev: &TargetDevice, flusher: &mut L2Flusher<'_>, sample: &AdmittedSample) -> Result<([f64; 2], Forms), String> {
        let before = dev.binding();
        dev.set_binding(Binding::chosen(Binding::Game)?)?;
        let timed = self.time_bound(dev, flusher, sample);
        dev.set_binding(before)?;
        timed
    }

    fn time_bound(&self, dev: &TargetDevice, flusher: &mut L2Flusher<'_>, sample: &AdmittedSample) -> Result<([f64; 2], Forms), String> {
        let forms = self.forms(sample).map_err(|v| format!("{v:?}"))?;
        let ms = in_turn::time(dev, flusher, &[("lists", &forms.lists), ("records", &forms.records)], forms.depth.as_deref())?;
        Ok(([ms[0], ms[1]], forms))
    }
}

/// The pipeline of the binding in force: a draw bound as in the game is linked from libraries as well.
fn build_as_bound<'d>(dev: &'d TargetDevice, plan: &ReplayPlan) -> Result<Box<PipelineBundle<'d>>, String> {
    match dev.binding() {
        Binding::Sets | Binding::Engine => build(dev, plan, vk::PipelineCreateFlags::empty()),
        Binding::Game => build_bench_pipeline(dev, plan, false),
    }
}

/// [`build_as_bound`] in no cache and with the driver's statistics.
fn with_statistics<'d>(dev: &'d TargetDevice, plan: &ReplayPlan) -> Result<Box<PipelineBundle<'d>>, String> {
    let flags = vk::PipelineCreateFlags::CAPTURE_STATISTICS_KHR;
    if draws_linked(dev, plan)? {
        return build_linked_pipeline_in(dev, plan, vk::PipelineCache::null(), flags);
    }
    match build_pipeline_for_plan(dev, plan, vk::PipelineCache::null(), flags, None)? {
        PipelineCreation::Created(bundle) => Ok(bundle),
        PipelineCreation::CompileRequired => Err("pipeline creation reported compile-required without being asked to".into()),
    }
}

/// Registers and code size of the plan's stages, from a pipeline made for the question alone.
fn code_of(dev: &TargetDevice, plan: &ReplayPlan) -> Result<String, String> {
    let bundle = with_statistics(dev, plan)?;
    let stages = dev.query_pipeline_executable_stats(bundle.pipeline)?;
    let said = stages.iter().map(|stage| {
        let wanted = stage.stats.iter().filter(|s| {
            let name = s.name.to_ascii_lowercase();
            is_register_stat_name(&name) || is_binary_size_stat_name(&name)
        });
        let values: Vec<String> = wanted.map(|s| format!("{} {:?}", s.name, s.value)).collect();
        format!("{:?}: {}", stage.stages, values.join(", "))
    });
    Ok(said.collect::<Vec<_>>().join(" | "))
}

/// Runs of the lists beyond the first two, asked for only where the records differ from them.
const MORE_LISTS: usize = 14;

/// The verdict, the lists' first run and the picks the records form reported. Without a device for lists the records run alone.
fn run_both(on: On<'_>, forms: &Forms, report: ReportMemory) -> Result<(Verdict, RunOutput), String> {
    let depth = forms.depth.as_deref();
    let of = |what: &str, plan: &ReplayPlan, flags: vk::PipelineCreateFlags, groups_alone: bool, runs: usize| -> Result<Vec<RunOutput>, String> {
        let dev = on.of(plan)?;
        let bundle = build(dev, plan, flags).map_err(|e| format!("{what}: {e}"))?;
        (0..runs).map(|_| run_plan_from(dev, plan, &bundle, Start { depth, groups_alone, count: true, report, ..Start::default() }).map_err(|e| format!("{what}: {e}"))).collect()
    };
    let twice = |runs: Vec<RunOutput>| <[RunOutput; 2]>::try_from(runs).map_err(|_| "two runs were asked for".to_owned());
    let none = vk::PipelineCreateFlags::empty();
    if on.lists.is_none() {
        let runs = twice(of("records", &forms.records, none, false, 2)?)?;
        let verdict = in_game_form::repeats(&runs);
        let [seen, _] = runs;
        return Ok((verdict, seen));
    }
    let lists = twice(of("lists", &forms.lists, none, false, 2)?)?;
    let records = twice(of("records", &forms.records, none, false, 2)?)?;
    let race = writers::race(forms);
    let alone = || {
        if race.is_some() {
            return Err("judged with one writer at a time".into());
        }
        let based = vk::PipelineCreateFlags::DISPATCH_BASE;
        let [a, b] = twice(of("lists, group by group", &forms.lists, based, true, 2)?)?;
        let r = of("records, group by group", &forms.records, based, true, 1)?.pop().ok_or("one run was asked for")?;
        Ok([a, b, r])
    };
    let mut verdict = judge(&lists, &records, &alone);
    // Two equal runs do not show that the order of the groups is fixed: lists that threads append to repeat now and then. Ask the lists alone some more before their difference to the records counts.
    if matches!(verdict, Verdict::Differs { groups_alone: false, .. }) && race.is_none() && forms.lists.stages.iter().all(|s| s.role == StageRole::Compute) {
        match verdict::unlike(&lists[0], MORE_LISTS, || of("lists, once more", &forms.lists, none, false, 1)?.pop().ok_or("one run was asked for".into()))? {
            Some((n, other)) => {
                println!("  the lists differ from themselves too, in run {n} of {}", 2 + MORE_LISTS);
                verdict = judge(&[lists[0].clone(), other], &records, &alone);
            }
            None => println!("  the lists repeat in {} runs; one workgroup at a time: {:?}", 2 + MORE_LISTS, alone().map(|[a, b, r]| (difference(&a.outputs, &b.outputs), difference(&a.outputs, &r.outputs)))),
        }
    }
    if let (Some(race), Verdict::Unsettled { lists: own, .. }) = (race, &verdict) {
        verdict = writers::judge(forms, race, own.clone(), |what, plan| twice(of(what, plan, none, false, 2)?))?;
    }
    if verdict.is_fault() {
        // The verdict names the first output that differs; a picture is torn where depth and every target do, and only miscoloured where one target does.
        // Beside it, how far the lists are from themselves: an output that repeats there and differs here is no race.
        let apart = |a: &[u8], b: &[u8]| a.iter().zip(b).filter(|(a, b)| a != b).count();
        for ((a, again), b) in lists[0].outputs.iter().zip(&lists[1].outputs).zip(&records[0].outputs) {
            println!("  {}: {} of {} bytes differ, the lists from themselves in {}, {:?}", a.key, apart(&a.bytes, &b.bytes), a.bytes.len(), apart(&a.bytes, &again.bytes), a.aspect);
            if a.bytes != b.bytes {
                let how = super::diff::compare_outputs(std::slice::from_ref(a), std::slice::from_ref(b));
                println!("    in numbers: {how}");
            }
        }
        if let Some(folder) = std::env::var_os(ENV_FAULT_OUTPUTS).map(PathBuf::from) {
            for (form, run) in [("lists", &lists[0]), ("lists_again", &lists[1]), ("records", &records[0])] {
                for o in &run.outputs {
                    let to = folder.join(format!("{form}.{}.{:?}.bin", o.key.replace('/', "_"), o.format));
                    std::fs::write(&to, &o.bytes).map_err(|e| format!("{}: {e}", to.display()))?;
                }
            }
            println!("  outputs of the three runs in {}", folder.display());
        }
        println!("  invocations of the last stage: lists {:?} {:?}, records {:?} {:?}", lists[0].shaded, lists[1].shaded, records[0].shaded, records[1].shaded);
    }
    let [mut seen, _] = lists;
    seen.picks = records[0].picks.clone();
    Ok((verdict, seen))
}

/// The case as the title has it, and with our replacement in its place where one was named for a program of it.
fn program_of(title: &Turn<'_>, turn: &Turn<'_>, own: &[own::Own], sample: &AdmittedSample) -> Result<(Forms, Option<Forms>), String> {
    let forms = |turn: &Turn<'_>| turn.forms(sample).map_err(|v| format!("{v:?}"));
    let replaced = own.iter().any(|own| sample.candidate.stage_hashes.iter().any(|s| s.1 == own.program));
    Ok((forms(title)?, if replaced { Some(forms(turn)?) } else { None }))
}

fn session(path: Option<&Path>) -> Option<SessionPipelines> {
    let path = path?;
    let read = vesuvite_perf_format::read_capture_file(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    let session = session_pipelines(&read);
    assert!(!session.pipelines.is_empty(), "{} times no pipeline: record it with --card-times", path.display());
    Some(session)
}

/// Puts the case and its modules on the disk before they reach the card: a fault then names its program even if this one dies.
fn announce(out: &Path, case: &str, modules: &[String]) {
    let path = out.with_extension("running");
    let mut file = std::fs::OpenOptions::new().create(true).append(true).open(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    let line = format!("{case} {modules:?}\n");
    file.write_all(line.as_bytes()).and_then(|()| file.sync_all()).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
}

fn guard(program: Option<&Path>, behind: &str) {
    let Some(program) = program else { return };
    let asked = std::process::Command::new(program).output().unwrap_or_else(|e| panic!("{}: {e}", program.display()));
    assert!(asked.status.success(), "the run ends behind {behind}: {} says {}: {}", program.display(), asked.status, String::from_utf8_lossy(&asked.stderr));
}

/// The records form of a case beside its modules.
fn write_form(folder: &Path, plan: &ReplayPlan) -> Result<(), String> {
    let text = form_text::text(plan).ok_or("the plan has no records form")?;
    let to = folder.join(format!("{:016x}.form.txt", plan.stages.first().ok_or("a plan without stages")?.shader_hash));
    std::fs::write(&to, text).map_err(|e| format!("{}: {e}", to.display()))
}

fn say(out: &Path, lines: &mut BTreeMap<String, Line>, line: Line) {
    append(out, &line).unwrap_or_else(|e| panic!("{e}"));
    lines.insert(line.case.clone(), line);
}

pub fn run() {
    let wall = Instant::now();
    let text = |path: &str| std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"));
    let cfg = Config::parse(|name| std::env::var(name).ok(), text).unwrap_or_else(|e| panic!("{e}"));
    let session = session(cfg.session.as_deref());
    let mut lines = read(&cfg.out).unwrap_or_else(|e| panic!("{e}"));
    if cfg.mode == Mode::Report {
        form::check(lines.values(), None).unwrap_or_else(|e| panic!("{e}"));
        println!("{}", summary(&lines, &Against { drawn: cfg.drawn, session, ..Default::default() }));
        return;
    }
    assert!(!crate::gpu::records_host::on_records(), "this run holds records against lists, whose plans it needs: VSV_SHADER_INTERFACE must not say records");
    let replay = ReplayEnvConfig::from_process_env(ReplayMode::Diff).unwrap_or_else(|e| panic!("{e}"));
    crate::reject_readback_dump(&replay, "veprof_interfaces");
    let inputs = LiveInputs::load_unpinned(&replay.sweep_paths, replay.unpinned_max_gib).unwrap_or_else(|e| panic!("{e}"));
    super::records::switches::say(&inputs.captures);

    let old = || ReplayHost::open_rtx4090().unwrap_or_else(|e| panic!("{e}"));
    let dev = (cfg.mode != Mode::Admit).then(|| match &cfg.form {
        form::Chosen::Old => old(),
        form::Chosen::Game { store, .. } => ReplayHost::open_in_game_form(store, form::modules(vesuvite_shader::emit::loop_report(), cfg.check_picks)).unwrap_or_else(|e| panic!("{e}")),
    });
    let in_game_form = dev.as_ref().is_some_and(|dev| dev.game.is_some());
    let beside = matches!((&cfg.form, &dev), (form::Chosen::Game { two_forms: true, .. }, Some(_))).then(old);
    let profile: TargetDeviceProfile = match &dev {
        Some(dev) => {
            if matches!(cfg.mode, Mode::Time | Mode::Picks) {
                Binding::chosen(Binding::Game).and_then(|binding| dev.set_binding(binding)).unwrap_or_else(|e| panic!("{e}"));
            }
            // Before the case's first buffer can take these addresses.
            if cfg.mode != Mode::Compile {
                dev.records_ground().unwrap_or_else(|e| panic!("{e}"));
            }
            dev.profile_for(TARGET)
        }
        None => {
            let model = crate::synthetic_census_profiles().remove(&TARGET).expect("the 4090 is one of the modelled cards");
            // What the 4090 answers when the game asks it; without a card nobody can ask.
            TargetDeviceProfile { max_compute_work_group_count: GROUPS_OF_A_4090, driver_floats: vesuvite_gpu_abi::DriverFloats::ALL, ..model }
        }
    };
    let files: BTreeMap<String, String> = inputs
        .captures
        .iter()
        .map(|(tag, c)| (tag.clone(), c.path.file_name().map_or_else(|| tag.clone(), |f| f.to_string_lossy().into_owned())))
        .collect();
    let mut names: BTreeMap<CaseId, String> = BTreeMap::new();
    let (mut waiting, mut asked_before) = (0, 0);
    let choose = |ids: &[Id]| -> BTreeSet<CaseId> {
        let wanted = select(&replay.only_filters, ids).unwrap_or_else(|e| panic!("{e}"));
        let name = |id: &CaseId| {
            let tag = id.0.split_once(':').map_or("", |(tag, _)| tag);
            stable_name(files.get(tag).map_or(tag, String::as_str), id)
        };
        names = wanted.iter().map(|id| (id.clone(), name(id))).collect();
        let distinct: BTreeSet<&String> = names.values().collect();
        assert_eq!(distinct.len(), names.len(), "two captures of one file name: their cases would be taken for each other");
        let todo = |id: &CaseId| match (cfg.mode, lines.get(&names[id])) {
            (Mode::Time, line) => line.is_some_and(|l| l.verdict.agrees() && l.ms.is_none()),
            (Mode::Starts | Mode::Binding, line) => line.is_some_and(|l| l.verdict.agrees()),
            // Also where the check changes the output: what it costs is asked all the same.
            (Mode::Corners | Mode::Pictures | Mode::Given | Mode::Before, _) => true,
            (Mode::Picks | Mode::Many, line) => line.is_some_and(|l| l.verdict.agrees() || l.verdict.is_fault()),
            (_, line) => line.is_none(),
        };
        asked_before = wanted.iter().filter(|id| !todo(id)).count();
        // What stage 1 refuses costs nothing to say, so it is said at once.
        let refused = ids.iter().filter(|(id, combo)| combo.is_none() && wanted.contains(id) && todo(id)).map(|(id, _)| id.clone());
        let open: Vec<_> = ids.iter().filter(|(id, combo)| combo.is_some() && wanted.contains(id) && todo(id)).map(|(id, _)| (id.clone(), names[id].clone())).collect();
        let most = if matches!(cfg.mode, Mode::Admit | Mode::Compile) { usize::MAX } else { cfg.cases };
        let mut chosen = order(&open, &cfg.first, session.as_ref());
        waiting = chosen.len().saturating_sub(most);
        chosen.truncate(most);
        chosen.into_iter().chain(refused).collect()
    };
    let admission = Admission::of(&inputs, profile.clone(), choose);
    let sets_of = |check| translate(&admission.stage1.candidates, &inputs.shaders, &profile, admission.cov.contracts[&TARGET], check);
    let mut sets = sets_of(cfg.check_picks);
    // The title's own modules, where ours take their place.
    let title_sets = if cfg.own.is_empty() { Sets::new() } else { sets.clone() };
    own::put(&mut sets, &cfg.own).unwrap_or_else(|e| panic!("{e}"));
    let plain_sets = if matches!(cfg.mode, Mode::Picks | Mode::Many | Mode::Corners) { sets_of(CheckPicks::default()) } else { Sets::new() };
    let report = if cfg.check_picks.any() { ReportMemory::Pc } else { ReportMemory::AsOthers };
    let turn_of = |sets| Turn { inputs: &inputs, validated: inputs.validated(), strings: inputs.string_tables(), admission: &admission, sets, names: &names, held: &cfg.held, let_through: cfg.let_through, report };
    let turn = turn_of(&sets);
    let plain = turn_of(&plain_sets);
    let titles_turn = turn_of(&title_sets);
    let title = if cfg.own.is_empty() { &turn } else { &titles_turn };
    let on = dev.as_ref().map(|dev| On { lists: if in_game_form { beside.as_ref() } else { Some(dev) }, records: dev });
    let form = on.map_or_else(|| form::NONE_RAN.to_owned(), On::name);
    if dev.is_some() {
        form::check(lines.values(), Some(&form)).unwrap_or_else(|e| panic!("{e}"));
    }
    let say = |lines: &mut BTreeMap<String, Line>, line: Line| say(&cfg.out, lines, Line { form: form.clone(), ..line });
    let ready = wall.elapsed();
    if matches!(cfg.mode, Mode::Run | Mode::Admit) {
        for (id, why) in excluded(&admission.cov) {
            say(&mut lines, Line::bare(names[&id].clone(), Verdict::NotRun { why }));
        }
    }
    let admitted: BTreeMap<&CaseId, &AdmittedSample> = admission.cov.admitted_by_id();
    let open: Vec<_> = admitted.keys().map(|&id| (id.clone(), names[id].clone())).collect();
    let (mut flusher, mut would_run) = (None, Vec::new());
    let mut checked = Checked::read(&cfg.out).unwrap_or_else(|e| panic!("{e}"));
    let alone = dev.is_none().then(|| Alone::of(admission.alone(&inputs), &admission.cov, asked_before));
    for (i, id) in order(&open, &cfg.first, session.as_ref()).iter().enumerate() {
        let sample = admitted[id];
        let Some(dev) = &dev else {
            if let (Some(folder), Some(Ok(set))) = (&cfg.modules, sets.get(id)) {
                for stage in &set.stages {
                    let bytes: Vec<u8> = stage.spirv_words.iter().flat_map(|w| w.to_le_bytes()).collect();
                    let to = folder.join(format!("{:016x}-{}.spv", stage.shader_hash, checked::hash(&stage.spirv_words)));
                    std::fs::write(&to, bytes).unwrap_or_else(|e| panic!("{}: {e}", to.display()));
                }
            }
            let forms = turn.forms(sample);
            let planned = alone.as_ref().expect("made for this mode").note(&turn, sample, &forms);
            match forms {
                Ok(mut forms) => match cfg.modules.iter().try_for_each(|to| write_form(to, &forms.records)).and_then(|()| given::check(&cfg.given, &forms)).and_then(|()| reach(&forms.records, REACH_TIME)) {
                    Ok(Reach::Wild(why)) => say(&mut lines, Line::bare(names[id].clone(), Verdict::NotRun { why: format!("WILD, kept off the card: {why}") })),
                    Err(why) => say(&mut lines, Line::bare(names[id].clone(), Verdict::NotRun { why: format!("its reads by address could not be checked: {why}") })),
                    Ok(reach) => {
                        forms.notes.push(planned);
                        checked.add(&names[id], &modules(sets.get(id).and_then(|s| s.as_ref().ok())), &reach).unwrap_or_else(|e| panic!("{e}"));
                        forms.notes.push(format!("{reach:?}"));
                        if !cfg.own.is_empty() {
                            forms.notes.push(match title.forms(sample).map_err(|v| format!("{v:?}")).and_then(|title| super::records::captured::reach(&title.records, REACH_TIME)) {
                                Ok(reach) => {
                                    checked.add(&names[id], &modules(title_sets.get(id).and_then(|s| s.as_ref().ok())), &reach).unwrap_or_else(|e| panic!("{e}"));
                                    format!("the title's own modules: {reach:?}")
                                }
                                Err(why) => format!("the title's own modules' reads by address could not be checked: {why}"),
                            });
                        }
                        forms.notes.extend(match writers::compile(None, &forms) {
                            Ok(0) => None,
                            Ok(count) => Some(format!("races for texels: judged in {count} modules with one writer")),
                            Err(why) => Some(format!("races for texels, and cannot be judged: {why}")),
                        });
                        if Starts::of(&forms.lists).any() {
                            forms.notes.push(match use_starts(&forms.records, 4096, REACH_TIME) {
                                Ok((other, of)) => format!("on the CPU {other} of {of} invocations of the first stage do something else without the starts"),
                                Err(why) => format!("use of the starts not known: {why}"),
                            });
                        }
                        would_run.push((names[id].as_str(), forms.notes));
                    }
                },
                Err(verdict) => say(&mut lines, Line::bare(names[id].clone(), verdict)),
            }
            continue;
        };
        if wall.elapsed() > Duration::from_secs(cfg.seconds) {
            waiting += admitted.len() - i;
            println!("{} cases wait for the next turn: {} s are over", admitted.len() - i, cfg.seconds);
            break;
        }
        if cfg.mode == Mode::Compile {
            let done = match &cfg.modules {
                _ if beside.is_some() => turn.forms(sample).map_err(|v| format!("{v:?}")).and_then(|forms| two_forms::compile(on.expect("there is a device"), &cfg.given, &forms)),
                _ if in_game_form => program_of(title, &turn, &cfg.own, sample).and_then(|(title, ours)| in_game_form::compile(dev, in_game_form::Program { title: &title, ours: ours.as_ref(), given: &cfg.given })),
                Some(folder) if !cfg.given.is_empty() => turn.forms(sample).map_err(|v| format!("{v:?}")).and_then(|forms| given::code(dev, &cfg.given, &forms, folder)),
                Some(folder) if !cfg.outputs.is_empty() => turn.forms(sample).map_err(|v| format!("{v:?}")).and_then(|forms| corners::code(dev, &forms, &cfg.outputs, folder)),
                Some(folder) => turn.forms(sample).map_err(|v| format!("{v:?}")).and_then(|forms| machine_code::write(dev, &forms, folder)),
                None if !cfg.given.is_empty() => turn.forms(sample).map_err(|v| format!("{v:?}")).and_then(|forms| given::compile(dev, &cfg.given, &forms)),
                None => turn.compile(dev, sample),
            };
            match done {
                Ok(()) => println!("[{}/{}] compiled {} (+{:.1}s)", i + 1, admitted.len(), names[id], wall.elapsed().as_secs_f64()),
                Err(why) => println!("NOT COMPILED {}: {why}", names[id]),
            }
            dev.flush_persistent_cache();
            continue;
        }
        if i == 0 {
            guard(cfg.guard.as_deref(), "nothing");
        }
        let these = modules(sets.get(id).and_then(|s| s.as_ref().ok()));
        // Beside ours the title's own modules run as well, and need an answer of their own.
        let titles = modules(if cfg.own.is_empty() || !in_game_form { None } else { title_sets.get(id).and_then(|s| s.as_ref().ok()) });
        if !titles.is_empty() && titles != these && !matches!(checked.of(&names[id], &titles), Some(Reach::Inside { .. } | Reach::Open(_))) {
            println!("NOT CHECKED {}: the reads by address of the title's own modules were not followed on the CPU; the admit mode does it", names[id]);
            waiting += 1;
            continue;
        }
        match checked.of(&names[id], &these) {
            None => {
                println!("NOT CHECKED {}: its modules' reads by address were not followed on the CPU; the admit mode does it", names[id]);
                waiting += 1;
                continue;
            }
            Some(Reach::Open(why)) if cfg.cases > 1 => {
                println!("ALONE {}: {why}", names[id]);
                waiting += 1;
                continue;
            }
            Some(_) => {}
        }
        announce(&cfg.out, &names[id], &these);
        if cfg.mode == Mode::Corners {
            let folder = cfg.modules.clone().unwrap_or_else(|| panic!("{ENV_MODULES} names no folder for the outputs"));
            let said = plain.forms(sample).map_err(|v| format!("{v:?}")).and_then(|plain| {
                let checked = cfg.check_picks.any().then(|| turn.forms(sample).map_err(|v| format!("{v:?}"))).transpose()?;
                corners::write(dev, &plain, checked.as_ref(), &cfg.outputs, &folder.join(names[id].replace([':', '+'], ".")))
            });
            println!("CORNERS {} {said:?}", names[id]);
            guard(cfg.guard.as_deref(), &names[id]);
            continue;
        }
        if cfg.mode == Mode::Pictures {
            let folder = cfg.modules.as_deref().unwrap_or_else(|| panic!("{ENV_MODULES} names no folder for the pictures")).join(names[id].replace([':', '+'], "."));
            let said = turn.forms(sample).map_err(|v| format!("{v:?}")).and_then(|forms| corners::pictures(dev, &forms, &folder));
            println!("PICTURES {} {said:?}", names[id]);
            guard(cfg.guard.as_deref(), &names[id]);
            continue;
        }
        if cfg.mode == Mode::Before {
            let flusher = flusher.get_or_insert_with(|| L2Flusher::new(dev).unwrap_or_else(|e| panic!("L2 flush buffers: {e}")));
            let forms = turn.forms(sample).map_err(|v| format!("{v:?}"));
            println!("BEFORE DONE {} {:?}", names[id], forms.and_then(|forms| before::run(dev, flusher, &cfg.given, &forms, &cfg.shared)));
            guard(cfg.guard.as_deref(), &names[id]);
            continue;
        }
        if cfg.mode == Mode::Given {
            let flusher = flusher.get_or_insert_with(|| L2Flusher::new(dev).unwrap_or_else(|e| panic!("L2 flush buffers: {e}")));
            let timed = cfg.timed.then_some(given::Timed { rows: &cfg.rows, differing: &cfg.time_differing });
            let asked = |behind: &str| guard(cfg.guard.as_deref(), behind);
            let done = if beside.is_some() {
                turn.forms(sample).map_err(|v| format!("{v:?}")).and_then(|forms| two_forms::run(on.expect("there is a device"), &cfg.given, &forms, cfg.modules.as_deref(), timed, &asked))
            } else if in_game_form {
                program_of(title, &turn, &cfg.own, sample).and_then(|(title, ours)| in_game_form::run(dev, flusher, in_game_form::Program { title: &title, ours: ours.as_ref(), given: &cfg.given }, cfg.modules.as_deref(), timed, &asked))
            } else {
                turn.forms(sample).map_err(|v| format!("{v:?}")).and_then(|forms| given::run(dev, flusher, &cfg.given, &forms, cfg.modules.as_deref(), timed, &asked))
            };
            println!("GIVEN DONE {} {done:?} | {form}", names[id]);
            guard(cfg.guard.as_deref(), &names[id]);
            continue;
        }
        if matches!(cfg.mode, Mode::Picks | Mode::Many) {
            // Their verdict is in the results of a run with the check; the forms without it are proven elsewhere and checked here.
            let without = modules(plain_sets.get(id).and_then(|s| s.as_ref().ok()));
            if !cfg.check_picks.any() || checked.of(&names[id], &without).is_none() {
                println!("NOT TIMED {}: {ENV_CHECK_PICKS} is off, or its modules without the check have no answer in the file of reads", names[id]);
                continue;
            }
            let forms = (plain.forms(sample), turn.forms(sample));
            let table = match &forms {
                (Ok(plain), Ok(checked)) if cfg.mode == Mode::Many => many::table(dev, plain, checked),
                (Ok(plain), Ok(checked)) => {
                    let flusher = flusher.get_or_insert_with(|| L2Flusher::new(dev).unwrap_or_else(|e| panic!("L2 flush buffers: {e}")));
                    pick_cost::table(dev, flusher, plain, checked, wall, cfg.seconds)
                }
                (a, b) => Err(format!("{:?} {:?}", a.as_ref().err(), b.as_ref().err())),
            };
            println!("PICKS {}\n{}", names[id], table.unwrap_or_else(|e| format!("not timed: {e}")));
            guard(cfg.guard.as_deref(), &names[id]);
            continue;
        }
        if cfg.mode == Mode::Binding {
            let said = turn.forms(sample).map_err(|v| format!("not run: {v:?}")).and_then(|forms| binding::compare(dev, &forms));
            println!("BINDING {}\n{}", names[id], said.unwrap_or_else(|e| format!("NOT PROVEN\n{e}")));
            guard(cfg.guard.as_deref(), &names[id]);
            continue;
        }
        if cfg.mode == Mode::Starts {
            println!("STARTS {}\n{}", names[id], starts::table(dev, |s| s.during(|| turn.forms(sample))).unwrap_or_else(|e| format!("not run: {e}")));
            guard(cfg.guard.as_deref(), &names[id]);
            continue;
        }
        let line = if cfg.mode == Mode::Time {
            let flusher = flusher.get_or_insert_with(|| L2Flusher::new(dev).unwrap_or_else(|e| panic!("L2 flush buffers: {e}")));
            let mut line = lines[&names[id]].clone();
            match turn.time(dev, flusher, sample) {
                Ok((ms, forms)) => {
                    line.ms = Some(ms);
                    match [&forms.lists, &forms.records].map(|plan| code_of(dev, plan)) {
                        [Ok(lists), Ok(records)] => line.code = Some([lists, records]),
                        failed => println!("no code size of {}: {failed:?}", names[id]),
                    }
                }
                Err(why) => println!("no time of {}: {why}", names[id]),
            }
            line
        } else {
            let mut line = turn.compare(on.expect("there is a device"), sample);
            line.modules.extend(these.iter().map(|m| format!("records {m}")));
            line.loop_report = Some(vesuvite_shader::emit::loop_report());
            if cfg.timed && in_game_form && matches!(line.verdict, Verdict::Ran { .. }) {
                let flusher = flusher.get_or_insert_with(|| L2Flusher::new(dev).unwrap_or_else(|e| panic!("L2 flush buffers: {e}")));
                let timed = turn.forms(sample).map_err(|v| format!("{v:?}")).and_then(|forms| in_turn::time(dev, flusher, &[("records", &forms.records)], forms.depth.as_deref()));
                if let Err(why) = timed {
                    println!("no time of {}: {why}", names[id]);
                }
            } else if cfg.timed && line.verdict.agrees() {
                let flusher = flusher.get_or_insert_with(|| L2Flusher::new(dev).unwrap_or_else(|e| panic!("L2 flush buffers: {e}")));
                match turn.time(dev, flusher, sample) {
                    Ok((ms, _)) => line.ms = Some(ms),
                    Err(why) => println!("no time of {}: {why}", names[id]),
                }
            }
            line
        };
        println!("[{}/{}] {} {} (+{:.1}s)", i + 1, admitted.len(), line.verdict.name(), line.case, wall.elapsed().as_secs_f64());
        say(&mut lines, line);
        if let Err(e) = dev.usable() {
            panic!("the turn ends here: {e}");
        }
        guard(cfg.guard.as_deref(), &names[id]);
    }
    drop(flusher);
    if let Some(dev) = &dev {
        dev.flush_persistent_cache();
        if let Some(game) = &dev.game {
            println!("CODE {} | {form}", game.origin());
        }
    }
    for (case, notes) in &would_run {
        println!("would run {case} {notes:?}");
    }
    if cfg.mode == Mode::Admit {
        println!("{} cases would run", would_run.len());
    }
    println!("\n{}", summary(&lines, &Against { captured: admission.captured_samples, waiting, drawn: cfg.drawn, session }));
    println!("wall clock {:.1}s, {:.1}s of it before the first case", wall.elapsed().as_secs_f64(), ready.as_secs_f64());
    let faults = lines.values().filter(|l| l.verdict.is_fault()).count();
    assert_eq!(faults, 0, "cases that differ, failed or are not settled");
    if let Some(alone) = &alone {
        println!("{}", alone.verdict().unwrap_or_else(|why| panic!("NOT PROVEN that nothing is lost with the lists: {why}")));
    }
}

#[cfg(test)]
#[path = "interfaces_tests.rs"]
mod tests;
