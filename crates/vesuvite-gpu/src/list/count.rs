//! The report's line of the title lists' packets, `list_packets:`.

use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::thread::ThreadId;
use std::time::{Duration, Instant};

use super::timeline::{Run, ns};
use super::work::{Cause, take_settled};
use crate::packets::Kind;

/// What has run of one recording.
#[derive(Default)]
pub(super) struct Tally {
    packets: u64,
    /// Of `packets`, those in [`PACKETS`].
    counted: u64,
    took: Duration,
    last: Option<Kind>,
    last_run: Option<Run>,
    /// What the title was recording at the first draw and the first dispatch.
    drew_in: [Option<Option<&'static str>>; 2],
}

static PACKETS: AtomicU64 = AtomicU64::new(0);
static BYTES: AtomicU64 = AtomicU64::new(0);
static LISTS: AtomicU64 = AtomicU64::new(0);
static RUN_NS: AtomicU64 = AtomicU64::new(0);
static LONGEST_PACKETS: AtomicU64 = AtomicU64::new(0);
static LONGEST_NS: AtomicU64 = AtomicU64::new(0);
static RUNS: [AtomicU64; Cause::COUNT] = [const { AtomicU64::new(0) }; Cause::COUNT];
static FAILED: AtomicU64 = AtomicU64::new(0);
static REWRITTEN: AtomicU64 = AtomicU64::new(0);
/// The submissions that waited for a worker: how many, the time, the longest.
static WAITS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
static EVICTED_WHILE_HELD: AtomicU64 = AtomicU64::new(0);
/// The lists each of the title's threads closed.
static CLOSED_BY: Mutex<Vec<(ThreadId, u64)>> = Mutex::new(Vec::new());

fn closed_by() -> std::sync::MutexGuard<'static, Vec<(ThreadId, u64)>> {
    CLOSED_BY.lock().unwrap_or_else(|e| e.into_inner())
}

impl Tally {
    /// A packet's turn has come.
    #[inline]
    pub(super) fn began(&mut self, kind: Kind, phase: Option<&'static str>) {
        self.packets += 1;
        self.last = Some(kind);
        match kind {
            Kind::Draw | Kind::DrawIndexed | Kind::DispatchMesh | Kind::DispatchMeshIndirect => self.drew_in[0].get_or_insert(phase),
            Kind::Dispatch | Kind::ExecuteIndirect => self.drew_in[1].get_or_insert(phase),
            _ => return,
        };
    }

    /// The packets begun since the last call have run, for `cause`, from `from` to now.
    pub(super) fn ran(&mut self, from: Instant, cause: Cause) {
        let now = Instant::now();
        let (packets, took) = (self.packets - self.counted, now.duration_since(from));
        self.last_run = Some(Run { began: ns(from), ended: ns(now), packets, cause });
        PACKETS.fetch_add(packets, Relaxed);
        self.counted = self.packets;
        self.took += took;
        RUN_NS.fetch_add(took.as_nanos() as u64, Relaxed);
        LONGEST_PACKETS.fetch_max(self.packets, Relaxed);
        LONGEST_NS.fetch_max(self.took.as_nanos() as u64, Relaxed);
    }

    pub(super) fn last_run(&self) -> Option<Run> {
        self.last_run
    }

    /// What the title was recording at the first draw, or without any at the first dispatch, indirect draws among them.
    pub(super) fn drew_in(&self) -> Option<&'static str> {
        self.drew_in[0].or(self.drew_in[1]).flatten()
    }

    /// The packets begun, and the last one's kind: where a run broke off.
    pub(super) fn reached(&self) -> (u64, Option<Kind>) {
        (self.packets, self.last)
    }
}

/// `words` of packets were taken from a stream to be run.
pub(super) fn taken(words: usize) {
    BYTES.fetch_add(4 * words as u64, Relaxed);
}

/// A recording's packets ran for `cause`.
pub(super) fn ran_for(cause: Cause) {
    RUNS[cause as usize].fetch_add(1, Relaxed);
}

/// The calling thread of the title's closed a list.
pub(super) fn closed() {
    LISTS.fetch_add(1, Relaxed);
    let (mut by, me) = (closed_by(), std::thread::current().id());
    match by.iter_mut().find(|(thread, _)| *thread == me) {
        Some((_, lists)) => *lists += 1,
        None => by.push((me, 1)),
    }
}

/// A recording was given up ([`super::Work::failed`]).
pub(super) fn failed() {
    FAILED.fetch_add(1, Relaxed);
}

/// A submission waited `took` for lists that workers were running.
pub(super) fn waited(took: Duration) {
    let [calls, ns, longest_ns] = &WAITS;
    let took = took.as_nanos() as u64;
    calls.fetch_add(1, Relaxed);
    ns.fetch_add(took, Relaxed);
    longest_ns.fetch_max(took, Relaxed);
}

/// Title memory with placed textures in it went; counted if lists held packets, which may name them and cannot be waited for there.
pub(crate) fn placed_evicted() {
    if super::any_waiting() {
        EVICTED_WHILE_HELD.fetch_add(1, Relaxed);
    }
}

/// The workers' part of the line, by frame but for the longest times; none without workers.
fn workers_part(per: impl Fn(u64) -> f64, waits: [u64; 3]) -> String {
    let Some(done) = crate::workers::take_counts() else { return String::new() };
    let ms = |ns: u64| per(ns) / 1e6;
    let longest = |ns: u64| ns as f64 / 1e6;
    let each: Vec<String> = done.busy_ns.iter().map(|&ns| format!("{:.2}", ms(ns))).collect();
    format!(
        " workers=[lists={:.1},busy_ms={:.2},each_ms={},longest_list_ms={:.2},queue_ms={:.2},longest_queue_ms={:.2},nothing={:.1},failed={}] submission=[lists={:.1},ms={:.2},waits={:.2},wait_ms={:.2},longest_wait_ms={:.2}]",
        per(done.jobs.saturating_sub(done.helped)),
        ms(done.busy_ns.iter().sum()),
        each.join("/"),
        longest(done.longest_ns),
        ms(done.wait_ns),
        longest(done.wait_longest_ns),
        per(done.nothing),
        done.failed,
        per(done.helped),
        ms(done.helped_ns),
        per(waits[0]),
        ms(waits[1]),
        longest(waits[2]),
    )
}

/// A persistent table changed between its bind and the run of it: how many did since the last line.
pub(super) fn rewritten() {
    REWRITTEN.fetch_add(1, Relaxed);
}

/// What was counted since the last line, by frame but for the longest list, the failed ones, the rewritten tables, the compacted sizes' table and the textures' evictions; none without packets.
pub(crate) fn packets_line(frames: f64) -> Option<String> {
    let take = |count: &AtomicU64| count.swap(0, Relaxed);
    let (lists, packets, bytes, run_ns) = (take(&LISTS), take(&PACKETS), take(&BYTES), take(&RUN_NS));
    let (longest, longest_ns) = (take(&LONGEST_PACKETS), take(&LONGEST_NS));
    let (failed, rewritten) = (take(&FAILED), take(&REWRITTEN));
    let runs = RUNS.each_ref().map(take);
    let (waits, evicted) = (WAITS.each_ref().map(take), take(&EVICTED_WHILE_HELD));
    let (settled, rays, callers) = (take_settled(), crate::rt::take_moves(), crate::resource::take_callers());
    let released = super::releases::take_text(|n| n as f64 / frames);
    let pager = super::pagerheld::take_text(|n| n as f64 / frames);
    let named = super::named::take_text(|n| n as f64 / frames);
    let mut by: Vec<u64> = std::mem::take(&mut *closed_by()).into_iter().map(|(_, lists)| lists).collect();
    if lists == 0 && packets == 0 && failed == 0 {
        return None;
    }
    by.sort_unstable_by(|a, b| b.cmp(a));
    let pool = crate::packets::stream::usage();
    let per = |n: u64| n as f64 / frames;
    let causes = |counts: [u64; Cause::COUNT]| {
        let named: Vec<String> = Cause::ALL.iter().map(|&c| format!("{}={:.1}", c.name(), per(counts[c as usize]))).collect();
        named.join(",")
    };
    let settles: Vec<String> = Cause::ALL
        .iter()
        .map(|&c| (c.name(), settled[c as usize]))
        .filter(|(_, s)| s.calls > 0)
        .map(|(name, s)| format!("{name}=[calls={:.2},found={:.2},ms={:.3},longest_ms={:.2}]", per(s.calls), per(s.found), per(s.ns) / 1e6, s.longest_ns as f64 / 1e6))
        .collect();
    let sizes = rays.sizes;
    let rays = format!(
        "in_place={:.2},moved={:.2},why=[{}],unforeseen={},bottoms={:.1},pager_released={},while_held={},sizes=[changes={},while_held={},kept={},most={},old={},early={}]",
        per(rays.in_place), per(rays.moved), rays.why_text(per), rays.unforeseen, per(rays.bottoms), rays.released, rays.released_while_held,
        sizes.changes, sizes.while_held, sizes.kept, sizes.most, sizes.old, sizes.early
    );
    let by: Vec<String> = by.into_iter().map(|lists| format!("{:.1}", per(lists))).collect();
    let (workers, callers) = (workers_part(per, waits), callers.text(per));
    Some(format!(
        "list_packets: lists={:.1} packets={:.1} kb={:.1} run_ms={:.2} longest=[packets={longest},ms={:.2}] runs=[{}] settle_all=[{}] rays=[{rays}] {callers} {released} {named} {pager} pool_kb=[now={},most={},idle={}] lists_by_thread=[{}] persistent_rewritten={rewritten} evicted_while_held={evicted} failed={failed}{workers}",
        per(lists),
        per(packets),
        per(bytes) / 1024.0,
        per(run_ns) / 1e6,
        longest_ns as f64 / 1e6,
        causes(runs),
        settles.join(","),
        pool.live >> 10,
        pool.peak >> 10,
        pool.idle >> 10,
        by.join(","),
    ))
}
