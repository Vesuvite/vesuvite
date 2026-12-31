use std::borrow::Cow;
use std::collections::{HashMap, HashSet};

use serde::Serialize;
use vesuvite_perf_format::v1::CpuProfileBlock;
use vesuvite_perf_format::{ReadCapture, StringTable};

use crate::summary::merge_headers;
use crate::window::FrameWindow;
use crate::window3d::{Cover, FrameSlots, RankScope, per_frame};

pub use crate::top_cpu_text::format_top_cpu_text;

#[derive(Debug, Clone, Default, Serialize)]
pub struct CpuFunctionEntry {
    pub rank: usize,
    /// Empty when the sampler found no symbol; `function_offset` still names the function.
    pub symbol: String,
    pub module: String,
    pub function_offset: u64,
    pub main_thread: String,
    pub other_threads: usize,
    pub samples: u64,
    pub cpu_ms_total: f64,
    pub cpu_ms_3d_total: f64,
    pub ms_per_3d_frame: f64,
    pub pct_samples: f64,
}

/// All threads that share one name.
#[derive(Debug, Clone, Default, Serialize)]
pub struct CpuThreadEntry {
    pub rank: usize,
    pub thread: String,
    pub tids: usize,
    pub samples: u64,
    pub cpu_ms_total: f64,
    pub cpu_ms_3d_total: f64,
    pub ms_per_3d_frame: f64,
    pub pct_samples: f64,
    pub functions: Vec<CpuFunctionEntry>,
}

/// The `_3d` fields cover `blocks_3d` only; every `pct_samples` is a share of the `ranked_by` scope.
#[derive(Debug, Clone, Default, Serialize)]
pub struct TopCpuReport {
    pub profiler_enabled: bool,
    pub hz: u32,
    pub blocks_recorded: usize,
    pub blocks_matched: usize,
    pub total_frames: u64,
    pub total_samples: u64,
    pub total_cpu_ms: f64,
    pub lost_samples: u64,
    pub threads_unavailable: u32,
    pub unique_functions: usize,
    pub ranked_by: RankScope,
    pub blocks_3d: usize,
    pub frames_3d: u64,
    pub samples_3d: u64,
    pub cpu_ms_3d_total: f64,
    pub cpu_ms_per_3d_frame: f64,
    pub approx: bool,
    pub entries: Vec<CpuFunctionEntry>,
    pub threads: Vec<CpuThreadEntry>,
}

#[derive(Clone, Copy)]
pub(crate) struct CpuLimits {
    pub functions: usize,
    pub threads: usize,
    pub functions_per_thread: usize,
}

type Name<'a> = Cow<'a, str>;

#[derive(Clone, PartialEq, Eq, Hash, PartialOrd, Ord)]
struct FunctionKey<'a> {
    module: Name<'a>,
    symbol: Name<'a>,
    offset: u64,
}

#[derive(Clone, Copy, Default)]
struct Tally {
    samples: u64,
    ns: u64,
    samples_3d: u64,
    ns_3d: u64,
}

impl Tally {
    fn add(&mut self, o: Tally) {
        self.samples = self.samples.saturating_add(o.samples);
        self.ns = self.ns.saturating_add(o.ns);
        self.samples_3d = self.samples_3d.saturating_add(o.samples_3d);
        self.ns_3d = self.ns_3d.saturating_add(o.ns_3d);
    }

    fn order(&self, scope: RankScope) -> (u64, u64) {
        match scope {
            RankScope::ThreeD => (self.samples_3d, self.samples),
            RankScope::All => (self.samples, self.samples_3d),
        }
    }
}

#[derive(Default)]
struct ThreadTally<'a> {
    tids: HashSet<u32>,
    functions: HashMap<FunctionKey<'a>, Tally>,
}

#[derive(Clone, Default)]
struct FunctionTally<'a> {
    tally: Tally,
    threads: Vec<(Name<'a>, Tally)>,
}

struct Scale {
    scope: RankScope,
    frames_3d: u64,
    samples: u64,
}

impl Scale {
    fn pct(&self, t: &Tally) -> f64 {
        if self.samples == 0 {
            0.0
        } else {
            t.order(self.scope).0 as f64 * 100.0 / self.samples as f64
        }
    }

    fn ms_per_3d_frame(&self, t: &Tally) -> f64 {
        per_frame(ns_to_ms(t.ns_3d), self.frames_3d)
    }
}

fn ns_to_ms(ns: u64) -> f64 {
    ns as f64 / 1_000_000.0
}

fn name(strings: &StringTable, id: u32) -> Name<'_> {
    match strings.resolve(id) {
        Some(s) => Cow::Borrowed(s),
        None if id == 0 => Cow::Borrowed(""),
        None => Cow::Owned(format!("<unknown:#{id}>")),
    }
}

/// Ranks by samples in the 3D window, or in `window` when one is given.
pub fn top_cpu(
    read: &ReadCapture,
    top_n: usize,
    window: Option<&FrameWindow>,
    by_thread: bool,
) -> TopCpuReport {
    let scope = if window.is_some() {
        RankScope::All
    } else {
        RankScope::ThreeD
    };
    let limits = CpuLimits {
        functions: top_n,
        threads: if by_thread { usize::MAX } else { 0 },
        functions_per_thread: top_n,
    };
    rank_cpu(read, window, scope, limits)
}

pub(crate) fn rank_cpu(
    read: &ReadCapture,
    window: Option<&FrameWindow>,
    wanted: RankScope,
    limits: CpuLimits,
) -> TopCpuReport {
    let cap = &read.capture;
    let hdr = merge_headers(&cap.headers);
    let blocks: Vec<&CpuProfileBlock> = match window {
        None => cap.cpu_profile.iter().collect(),
        Some(w) => match w.resolved_time_span(&cap.frames) {
            None => Vec::new(),
            Some((lo, hi)) => cap
                .cpu_profile
                .iter()
                .filter(|b| b.start_ns < hi && b.end_ns > lo)
                .collect(),
        },
    };

    let slots = FrameSlots::by_time(&cap.frames);
    let covers: Vec<Cover> = blocks
        .iter()
        .map(|b| slots.cover_time(b.start_ns, b.end_ns))
        .collect();
    let sel = slots.select_3d(&covers);
    let threads = tally_threads(&read.strings, &blocks, &sel.in_3d);

    let mut total = Tally::default();
    let mut functions: HashMap<FunctionKey<'_>, FunctionTally<'_>> = HashMap::new();
    for (thread, t) in &threads {
        for (key, &tally) in &t.functions {
            total.add(tally);
            let f = functions.entry(key.clone()).or_default();
            f.tally.add(tally);
            f.threads.push((thread.clone(), tally));
        }
    }

    let scope = if sel.frames > 0 { wanted } else { RankScope::All };
    let scale = Scale {
        scope,
        frames_3d: sel.frames,
        samples: total.order(scope).0,
    };
    let unique_functions = functions.len();
    TopCpuReport {
        profiler_enabled: hdr.cpu_profile,
        hz: hdr.cpu_profile_hz,
        blocks_recorded: cap.cpu_profile.len(),
        blocks_matched: blocks.len(),
        total_frames: slots.count(&covers),
        total_samples: total.samples,
        total_cpu_ms: ns_to_ms(total.ns),
        lost_samples: blocks
            .iter()
            .fold(0, |sum, b| sum.saturating_add(b.lost_samples)),
        threads_unavailable: blocks
            .iter()
            .map(|b| b.threads_unavailable)
            .max()
            .unwrap_or(0),
        unique_functions,
        ranked_by: scope,
        blocks_3d: sel.blocks,
        frames_3d: sel.frames,
        samples_3d: total.samples_3d,
        cpu_ms_3d_total: ns_to_ms(total.ns_3d),
        cpu_ms_per_3d_frame: scale.ms_per_3d_frame(&total),
        approx: sel.approx,
        entries: rank_functions(functions, &scale, limits.functions),
        threads: rank_threads(threads, &scale, limits),
    }
}

fn tally_threads<'a>(
    strings: &'a StringTable,
    blocks: &[&CpuProfileBlock],
    in_3d: &[bool],
) -> HashMap<Name<'a>, ThreadTally<'a>> {
    let mut threads: HashMap<Name<'a>, ThreadTally<'a>> = HashMap::new();
    for (block, &in_3d) in blocks.iter().zip(in_3d) {
        for e in block.entries.iter().filter(|e| e.samples > 0) {
            let ns = e.samples.saturating_mul(block.sample_period_ns);
            let tally = Tally {
                samples: e.samples,
                ns,
                samples_3d: if in_3d { e.samples } else { 0 },
                ns_3d: if in_3d { ns } else { 0 },
            };
            let thread = threads.entry(name(strings, e.thread_name_id)).or_default();
            thread.tids.insert(e.tid);
            let key = FunctionKey {
                module: name(strings, e.module_name_id),
                symbol: name(strings, e.symbol_name_id),
                offset: e.function_offset,
            };
            thread.functions.entry(key).or_default().add(tally);
        }
    }
    threads
}

fn rank_functions(
    functions: HashMap<FunctionKey<'_>, FunctionTally<'_>>,
    scale: &Scale,
    limit: usize,
) -> Vec<CpuFunctionEntry> {
    let mut ranked: Vec<_> = functions.into_iter().collect();
    ranked.sort_by(|(ak, a), (bk, b)| {
        b.tally
            .order(scale.scope)
            .cmp(&a.tally.order(scale.scope))
            .then_with(|| ak.cmp(bk))
    });
    ranked
        .into_iter()
        .take(limit)
        .enumerate()
        .map(|(i, (key, f))| {
            let main = f.threads.iter().max_by(|(an, a), (bn, b)| {
                a.order(scale.scope)
                    .cmp(&b.order(scale.scope))
                    .then_with(|| bn.cmp(an))
            });
            CpuFunctionEntry {
                rank: i + 1,
                symbol: key.symbol.into_owned(),
                module: key.module.into_owned(),
                function_offset: key.offset,
                main_thread: main.map(|(n, _)| n.to_string()).unwrap_or_default(),
                other_threads: f.threads.len().saturating_sub(1),
                samples: f.tally.samples,
                cpu_ms_total: ns_to_ms(f.tally.ns),
                cpu_ms_3d_total: ns_to_ms(f.tally.ns_3d),
                ms_per_3d_frame: scale.ms_per_3d_frame(&f.tally),
                pct_samples: scale.pct(&f.tally),
            }
        })
        .collect()
}

fn rank_threads(
    threads: HashMap<Name<'_>, ThreadTally<'_>>,
    scale: &Scale,
    limits: CpuLimits,
) -> Vec<CpuThreadEntry> {
    let mut ranked: Vec<_> = threads
        .into_iter()
        .map(|(name, t)| {
            let mut tally = Tally::default();
            t.functions.values().for_each(|&f| tally.add(f));
            (name, tally, t)
        })
        .collect();
    let cpu = |t: &Tally| match scale.scope {
        RankScope::ThreeD => (t.ns_3d, t.ns),
        RankScope::All => (t.ns, t.ns_3d),
    };
    ranked.sort_by(|a, b| cpu(&b.1).cmp(&cpu(&a.1)).then_with(|| a.0.cmp(&b.0)));
    ranked
        .into_iter()
        .take(limits.threads)
        .enumerate()
        .map(|(i, (name, tally, t))| {
            let functions = t
                .functions
                .into_iter()
                .map(|(key, tally)| {
                    let threads = vec![(name.clone(), tally)];
                    (key, FunctionTally { tally, threads })
                })
                .collect();
            CpuThreadEntry {
                rank: i + 1,
                tids: t.tids.len(),
                samples: tally.samples,
                cpu_ms_total: ns_to_ms(tally.ns),
                cpu_ms_3d_total: ns_to_ms(tally.ns_3d),
                ms_per_3d_frame: scale.ms_per_3d_frame(&tally),
                pct_samples: scale.pct(&tally),
                functions: rank_functions(functions, scale, limits.functions_per_thread),
                thread: name.into_owned(),
            }
        })
        .collect()
}
