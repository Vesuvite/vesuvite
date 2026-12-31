//! Which title memory the title wrote since a host copy took it (decision
//! 0007, "Copies of title memory"). The runtime reserves title GPU memory
//! with write watching (`vesuvite-hle` xmem), so the kernel keeps a dirty bit
//! per 4 KiB page; asking for a range's written pages also clears them. Host
//! copies of the same memory can overlap (nested buffers, textures in
//! buffers), so what one asks is kept here for the others: a journal of
//! each page's last write, numbered by the asking.
//!
//! Physical-page views (xmem's sections) cannot be write-watched. There a
//! copy leaves each 64 KiB block it took read-only, and our vectored handler
//! takes the first write to it: it notes the block as written and gives the
//! write access back. The runtime tells us when it maps or unmaps views
//! ([`title_memory_remapped`]), which resets their protection. Blocks found
//! wholly uncommitted are skipped while they remain so; one query can
//! confirm a whole region, including ordinary reservations between views.
//!
//! A system call writing into a guarded block fails (none is known to).

use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
#[cfg(target_os = "linux")]
use std::sync::OnceLock;
use std::sync::{Mutex, RwLock};

/// The unit tracked and copied: 64 KiB, the console's page (the kernel's
/// 4 KiB pages fold into it). Finer units made the checks of the world's
/// big buffers cost more than the copies they saved.
pub(crate) const PAGE: usize = 64 << 10;
#[cfg(windows)]
const PROT_RO: u32 = windows_sys::Win32::System::Memory::PAGE_READONLY;
#[cfg(windows)]
const PROT_RW: u32 = windows_sys::Win32::System::Memory::PAGE_READWRITE;
#[cfg(target_os = "linux")]
const PROT_RO: u32 = libc::PROT_READ as u32;
#[cfg(target_os = "linux")]
const PROT_RW: u32 = (libc::PROT_READ | libc::PROT_WRITE) as u32;

/// The kernel's page, the unit of its answers.
#[cfg(windows)]
const KERNEL_PAGE: usize = 4096;

/// Page number → the asking that last found it written, and every noting in order ([`written_since`]).
struct Written {
    pages: BTreeMap<usize, u64>,
    /// Pages as noted, the first at number `log_base`; dropped whole past [`LOG_MAX`], and up to a reader's mark once it has read past them.
    log: Vec<usize>,
    log_base: u64,
}

/// The most notings kept for [`written_since`]; a reader behind them asks every page again.
const LOG_MAX: usize = 1 << 20;
/// A reader's read notings are dropped once this many have gathered.
const LOG_DROP: usize = 1 << 12;

impl Written {
    const fn new() -> Self {
        Written { pages: BTreeMap::new(), log: Vec::new(), log_base: 0 }
    }

    /// `page` found written at asking `now`; a later asking never lowers what an earlier one found.
    fn note(&mut self, page: usize, now: u64) {
        prep_add(Prep::Notes, 1);
        let at = self.pages.entry(page).or_insert(now);
        *at = (*at).max(now);
        if self.log.len() >= LOG_MAX {
            self.log_base += self.log.len() as u64;
            self.log.clear();
        }
        self.log.push(page);
    }

    fn range(&self, pages: std::ops::Range<usize>) -> std::collections::btree_map::Range<'_, usize, u64> {
        self.pages.range(pages)
    }

    #[cfg(test)]
    fn get(&self, page: &usize) -> Option<&u64> {
        self.pages.get(page)
    }

    fn end(&self) -> u64 {
        self.log_base + self.log.len() as u64
    }
}

struct Journal {
    /// Numbers the askings; 0 is "never".
    asked: u64,
    written: Written,
    /// Room for the kernel's answer.
    #[cfg(windows)]
    found: Vec<usize>,
    /// Page ranges asked ahead for a submission's refreshes ([`ask_ahead`])
    /// and the asking that did: `writes` answers for a range inside one
    /// from the journal, without another kernel call.
    ahead: Vec<(usize, usize)>,
    ahead_asked: u64,
    /// The ahead asking stands for a whole submission ([`ask_once`]): no
    /// other ahead asking is made, and `ahead` stays, until
    /// [`ask_once_end`].
    kept: bool,
}

static JOURNAL: RwLock<Journal> = RwLock::new(Journal {
    asked: 0,
    written: Written::new(),
    #[cfg(windows)]
    found: Vec::new(),
    ahead: Vec::new(),
    ahead_asked: 0,
    kept: false,
});

/// Mirrors `Journal::kept` so callers can skip redundant `ask_ahead` /
/// `ask_ahead_done` work without acquiring `GUARDS` or `JOURNAL`.
static KEPT: AtomicBool = AtomicBool::new(false);

/// Whether a submission-wide `ask_once` is currently active.
pub(crate) fn kept() -> bool {
    KEPT.load(Ordering::Acquire)
}

/// Ranges of one submission closer than this are asked about together:
/// walking the pages between them costs less than another kernel call (a
/// call that resets written pages costs 30-70 microseconds whatever the
/// range).
const AHEAD_GAP: usize = (8 << 20) / PAGE;
/// The most one asking covers (its answer needs 8 bytes per 4 KiB page).
const AHEAD_MAX: usize = (1 << 30) / PAGE;

/// The gap in pages ([`AHEAD_GAP`]'s unit): `VSV_WATCH_AHEAD_GAP_KB` once read, to A/B the join of near spans against one kernel call per span.
#[cfg(target_os = "linux")]
fn ahead_gap() -> usize {
    static GAP: OnceLock<usize> = OnceLock::new();
    *GAP.get_or_init(|| {
        let given = std::env::var("VSV_WATCH_AHEAD_GAP_KB").ok();
        let pages = parse_ahead_gap(given.as_deref());
        tracing::info!(pages, "watch: ahead askings join ranges closer than this many pages");
        pages
    })
}

#[cfg(windows)]
fn ahead_gap() -> usize {
    AHEAD_GAP
}

/// `VSV_WATCH_AHEAD_GAP_KB`'s value as pages: a number of KiB, saturating at `usize::MAX` pages; anything else is the default.
#[cfg(target_os = "linux")]
fn parse_ahead_gap(given: Option<&str>) -> usize {
    given
        .and_then(|v| v.trim().parse::<usize>().ok())
        .map_or(AHEAD_GAP, |kb| kb.checked_mul(1024).map_or(usize::MAX, |bytes| bytes / PAGE))
}

/// Where the run that starts at `pieces[i]` (sorted page ranges) ends: the first piece too far past it, by `gap` pages or by [`AHEAD_MAX`].
fn run_end(pieces: &[(usize, usize)], i: usize, gap: usize) -> usize {
    let first = pieces[i].0;
    let mut last = pieces[i].1;
    let mut k = i + 1;
    while k < pieces.len() && pieces[k].0 <= last.saturating_add(gap) && last.max(pieces[k].1) - first <= AHEAD_MAX {
        last = last.max(pieces[k].1);
        k += 1;
    }
    k
}

/// What the watch cost line counts since the last frame line, in the line's order.
#[derive(Clone, Copy)]
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
enum Prep {
    Asks,
    Runs,
    Scans,
    Ioctls,
    IoctlUs,
    WalkedBytes,
    AskedBlocks,
    Dirty,
    Notes,
    Registers,
}

const PREP_LEN: usize = Prep::Registers as usize + 1;
/// How many slots [`LOCK_WAITS`] has: guards' and journal's wait microseconds, then their waits of 100 us or more.
const LOCK_LEN: usize = 4;
/// The slots of [`PREP`], then those of [`LOCK_WAITS`].
const COST_LEN: usize = PREP_LEN + LOCK_LEN;

static PREP: [AtomicU64; PREP_LEN] = [const { AtomicU64::new(0) }; PREP_LEN];

fn prep_add(what: Prep, n: u64) {
    if n != 0 {
        PREP[what as usize].fetch_add(n, Ordering::Relaxed);
    }
}

/// Serializes `PAGEMAP_SCAN` ioctls + publishing their dirty pages into `JOURNAL` so no overlapping scan can see a rearmed-clean page before publication, while `JOURNAL` is never held across kernel ioctls.
#[cfg(target_os = "linux")]
struct ScanState {
    watched_gen: u64,
    watched_had_guards: bool,
    watched_pieces: Vec<(usize, usize)>,
    step_pieces: Vec<(usize, usize)>,
    merged_pieces: Vec<(usize, usize)>,
    scanned_ahead: Vec<(usize, usize)>,
    dirty_pages: Vec<usize>,
    #[cfg(test)]
    watched_rebuilds: u64,
}

#[cfg(target_os = "linux")]
impl ScanState {
    const fn new() -> Self {
        Self {
            watched_gen: 0,
            watched_had_guards: false,
            watched_pieces: Vec::new(),
            step_pieces: Vec::new(),
            merged_pieces: Vec::new(),
            scanned_ahead: Vec::new(),
            dirty_pages: Vec::new(),
            #[cfg(test)]
            watched_rebuilds: 0,
        }
    }

    fn sync_watched(&mut self, watched_gen: u64, watched_pages: &[(usize, usize)]) {
        let mprotect = has_mprotect_guards();
        if self.watched_gen == watched_gen && !self.watched_had_guards && !mprotect {
            return;
        }
        self.watched_pieces.clear();
        self.watched_pieces.reserve(watched_pages.len().saturating_sub(self.watched_pieces.capacity()));
        if mprotect {
            let g = guards();
            let mut spared = 0usize;
            for &(first, last) in watched_pages {
                if first < last {
                    if known_view(&g, first) {
                        spared += 1;
                    } else {
                        self.watched_pieces.push((first, last));
                    }
                }
            }
            for _ in 0..spared {
                crate::vmcalls::spared();
            }
        } else {
            self.watched_pieces.extend(watched_pages.iter().copied().filter(|&(f, l)| f < l));
        }
        self.watched_gen = watched_gen;
        self.watched_had_guards = mprotect;
        #[cfg(test)]
        {
            self.watched_rebuilds += 1;
        }
    }

    fn prepare_steps(&mut self, ranges: &[(usize, usize)]) {
        self.step_pieces.clear();
        if ranges.is_empty() {
            return;
        }
        self.step_pieces.reserve(ranges.len().saturating_sub(self.step_pieces.capacity()));
        if has_mprotect_guards() {
            let g = guards();
            let mut spared = 0usize;
            for &(start, end) in ranges {
                if start < end {
                    let (first, last) = (start / PAGE, end.div_ceil(PAGE));
                    if known_view(&g, first) {
                        spared += 1;
                    } else {
                        self.step_pieces.push((first, last));
                    }
                }
            }
            for _ in 0..spared {
                crate::vmcalls::spared();
            }
        } else {
            for &(start, end) in ranges {
                if start < end {
                    self.step_pieces.push((start / PAGE, end.div_ceil(PAGE)));
                }
            }
        }
        self.step_pieces.sort_unstable();
        self.step_pieces.dedup();
    }
}

#[cfg(target_os = "linux")]
static SCAN_LOCK: Mutex<ScanState> = Mutex::new(ScanState::new());

#[cfg(target_os = "linux")]
fn scan_lock() -> std::sync::MutexGuard<'static, ScanState> {
    SCAN_LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

#[cfg(target_os = "linux")]
fn merge_sorted_pages(a: &[(usize, usize)], b: &[(usize, usize)], out: &mut Vec<(usize, usize)>) {
    out.clear();
    out.reserve((a.len() + b.len()).saturating_sub(out.capacity()));
    let (mut i, mut j) = (0usize, 0usize);
    while i < a.len() && j < b.len() {
        let next = if a[i] <= b[j] {
            let v = a[i];
            i += 1;
            v
        } else {
            let v = b[j];
            j += 1;
            v
        };
        if out.last() != Some(&next) {
            out.push(next);
        }
    }
    for &v in &a[i..] {
        if out.last() != Some(&v) {
            out.push(v);
        }
    }
    for &v in &b[j..] {
        if out.last() != Some(&v) {
            out.push(v);
        }
    }
}

/// Whether per-ioctl timing (`Instant::now()`) is enabled for watch cost telemetry.
#[inline]
pub(super) fn ioctl_timing_on() -> bool {
    #[cfg(feature = "diagnostics")]
    {
        true
    }
    #[cfg(not(feature = "diagnostics"))]
    {
        crate::host::vk_stats_on()
    }
}

/// `attempts` kernel calls for one request that walked `walked_bytes` of the range asked (0 if it failed), optionally begun at `started`.
fn prep_ioctl(started: Option<std::time::Instant>, walked_bytes: usize, attempts: u64) {
    prep_add(Prep::Ioctls, attempts);
    if let Some(started) = started {
        prep_add(Prep::IoctlUs, started.elapsed().as_micros() as u64);
    }
    prep_add(Prep::WalkedBytes, walked_bytes as u64);
}

/// The pages `pieces` span, summed.
fn blocks_of(pieces: &[(usize, usize)]) -> u64 {
    pieces.iter().fold(0u64, |sum, p| sum.saturating_add(p.1.saturating_sub(p.0) as u64))
}

/// Asks the kernel about many ranges `(start, end)` at once, before the [`writes`] of each: ranges close together are one asking, and `writes` then answers from the journal until [`ask_ahead_done`].
pub(crate) fn ask_ahead(ranges: &[(usize, usize)]) {
    #[cfg(target_os = "linux")]
    {
        ask_ahead_linux(0, &[], ranges);
    }
    #[cfg(windows)]
    {
        if kept() {
            return;
        }
        let _zone = vesuvite_tracy::zone!("write watch: ask ahead");
        let mut pieces: Vec<(usize, usize)> = ranges
            .iter()
            .filter(|r| r.0 < r.1)
            .map(|&(start, end)| (start / PAGE, end.div_ceil(PAGE)))
            .collect();
        if has_mprotect_guards() {
            let g = guards();
            let before = pieces.len();
            pieces.retain(|p| !known_view(&g, p.0));
            for _ in pieces.len()..before {
                crate::vmcalls::spared();
            }
        }
        if pieces.len() < 2 {
            return;
        }
        pieces.sort_unstable();
        let mut j = journal_write();
        if j.kept {
            return;
        }
        let j = &mut *j;
        j.asked += 1;
        j.ahead_asked = j.asked;
        j.ahead.clear();
        prep_add(Prep::AskedBlocks, blocks_of(&pieces));
        let gap = ahead_gap();
        let mut i = 0;
        while i < pieces.len() {
            let k = run_end(&pieces, i, gap);
            ask_run(j, &pieces[i..k]);
            i = k;
        }
        #[cfg(feature = "diagnostics")]
        calls::covering(&j.ahead, ranges);
        normalize_ahead(&mut j.ahead);
    }
}

/// Generation-cached variant of [`ask_ahead`] taking pre-sorted watched page ranges from `shadow::WatchIndex`.
pub(crate) fn ask_ahead_pages(watched_gen: u64, watched_pages: &[(usize, usize)], watched_byte_ranges: &[(usize, usize)]) {
    #[cfg(target_os = "linux")]
    {
        #[cfg(not(feature = "diagnostics"))]
        let _ = watched_byte_ranges;
        ask_ahead_linux(watched_gen, watched_pages, &[]);
        #[cfg(feature = "diagnostics")]
        if !kept() {
            let j = journal_read();
            if !j.ahead.is_empty() {
                calls::covering(&j.ahead, watched_byte_ranges);
            }
        }
    }
    #[cfg(windows)]
    {
        let _ = (watched_gen, watched_pages);
        ask_ahead(watched_byte_ranges);
    }
}

#[cfg(target_os = "linux")]
fn ask_ahead_linux(watched_gen: u64, watched_pages: &[(usize, usize)], raw_ranges: &[(usize, usize)]) {
    if kept() {
        return;
    }
    let _zone = vesuvite_tracy::zone!("write watch: ask ahead");
    let Some(pm) = pagemap::backend() else {
        return;
    };
    let mut state = scan_lock();
    if kept() {
        return;
    }
    let has_watched = watched_gen != 0 && !watched_pages.is_empty();
    if has_watched {
        state.sync_watched(watched_gen, watched_pages);
    }
    state.prepare_steps(raw_ranges);
    let state = &mut *state;
    let pieces: &[(usize, usize)] = if has_watched && state.step_pieces.is_empty() {
        &state.watched_pieces
    } else if !has_watched {
        &state.step_pieces
    } else {
        merge_sorted_pages(&state.watched_pieces, &state.step_pieces, &mut state.merged_pieces);
        &state.merged_pieces
    };
    if pieces.len() < 2 {
        return;
    }
    prep_add(Prep::AskedBlocks, blocks_of(pieces));
    state.scanned_ahead.clear();
    state.dirty_pages.clear();
    let multi_runs = pm.scan_runs_batched(pieces, ahead_gap(), false, &mut state.scanned_ahead, &mut state.dirty_pages);
    prep_add(Prep::Runs, multi_runs);
    normalize_ahead(&mut state.scanned_ahead);
    {
        let mut j = journal_write();
        if j.kept {
            if !state.dirty_pages.is_empty() {
                j.asked += 1;
                let now = j.asked;
                for page in state.dirty_pages.drain(..) {
                    j.written.note(page, now);
                }
            }
            return;
        }
        j.asked += 1;
        let now = j.asked;
        j.ahead_asked = now;
        for page in state.dirty_pages.drain(..) {
            j.written.note(page, now);
        }
        j.ahead.clear();
        j.ahead.extend_from_slice(&state.scanned_ahead);
        #[cfg(feature = "diagnostics")]
        if !raw_ranges.is_empty() {
            calls::covering(&j.ahead, raw_ranges);
        }
    }
}

/// Sorts and merges overlapping or adjacent `[first, last)` page runs in
/// `ahead` so `ahead_covers` can answer queries in O(log K) via binary search.
/// Merging is sound because every run in `ahead` was queried under the same
/// `Journal::ahead_asked` timestamp, so the union of `ahead` is the exact set
/// of pages whose `Journal::written` entries are current for `ahead_asked`.
fn normalize_ahead(ahead: &mut Vec<(usize, usize)>) {
    if ahead.len() <= 1 {
        return;
    }
    ahead.sort_unstable();
    let mut write = 0usize;
    for read in 1..ahead.len() {
        let (start, end) = ahead[read];
        if start <= ahead[write].1 {
            ahead[write].1 = ahead[write].1.max(end);
        } else {
            write += 1;
            ahead[write] = (start, end);
        }
    }
    ahead.truncate(write + 1);
}

/// Inserts `[first, last)` into an already-normalized (sorted, disjoint,
/// non-adjacent) `ahead` vector, merging any overlapping or adjacent runs in
/// place so `ahead_covers` remains valid immediately after every insert.
#[cfg_attr(target_os = "linux", allow(dead_code))]
fn insert_ahead_run(ahead: &mut Vec<(usize, usize)>, mut first: usize, mut last: usize) {
    if first >= last {
        return;
    }
    // First index whose end >= first (could overlap or touch on the left).
    let lo = ahead.partition_point(|&(_, b)| b < first);
    let mut hi = lo;
    while hi < ahead.len() && ahead[hi].0 <= last {
        first = first.min(ahead[hi].0);
        last = last.max(ahead[hi].1);
        hi += 1;
    }
    if lo == hi {
        ahead.insert(lo, (first, last));
    } else {
        ahead[lo] = (first, last);
        if hi > lo + 1 {
            ahead.drain(lo + 1..hi);
        }
    }
}

/// Whether the normalized (sorted, disjoint) page runs in `ahead` cover
/// `[first, last)`.
#[inline]
fn ahead_covers(ahead: &[(usize, usize)], first: usize, last: usize) -> bool {
    let i = ahead.partition_point(|&(a, _)| a <= first);
    i > 0 && first <= last && last <= ahead[i - 1].1
}

/// Asks about any non-view byte ranges in `ranges` not yet covered by `ahead`
/// (already normalized), merging each successful ask into `ahead` immediately
/// so later ranges covered by the union of earlier asks in the same batch do
/// not trigger redundant kernel calls. Returns the raw `(first, last)` page
/// pairs passed to `ask` for `calls::covering` diagnostics.
#[cfg_attr(target_os = "linux", allow(dead_code))]
fn ask_once_uncovered(
    ahead: &mut Vec<(usize, usize)>,
    ranges: &[(usize, usize)],
    mut is_known_view: impl FnMut(usize) -> bool,
    mut ask: impl FnMut(usize, usize) -> bool,
) -> Vec<(usize, usize)> {
    let mut added = Vec::new();
    for &(start, end) in ranges {
        if start >= end {
            continue;
        }
        let (first, last) = (start / PAGE, end.div_ceil(PAGE));
        if ahead_covers(ahead, first, last) {
            continue;
        }
        if is_known_view(first) {
            continue;
        }
        prep_add(Prep::AskedBlocks, last.saturating_sub(first) as u64);
        if ask(first, last) {
            added.push((first, last));
            insert_ahead_run(ahead, first, last);
        }
    }
    added
}

/// Since the last frame line: the kernel askings that took a millisecond
/// or more, their microseconds, and the longest asking's. An asking walks
/// page tables, some ten microseconds for most ranges; in one run the 2,644
/// askings of a frame took 219 ms in the lines where the pass over the
/// heap's views ran long, 25-50 ms in the others. These numbers say
/// whether a few askings wait for something or all of them are slow.
#[cfg(feature = "diagnostics")]
static SLOW: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

#[cfg(feature = "diagnostics")]
fn slow(us: u64) {
    use std::sync::atomic::Ordering::Relaxed;
    if us >= 1000 {
        SLOW[0].fetch_add(1, Relaxed);
        SLOW[1].fetch_add(us, Relaxed);
    }
    SLOW[2].fetch_max(us, Relaxed);
}

/// [`SLOW`], taken.
#[cfg(feature = "diagnostics")]
pub(crate) fn slow_asks() -> [u64; 3] {
    [0, 1, 2].map(|i| SLOW[i].swap(0, std::sync::atomic::Ordering::Relaxed))
}

/// `prep` then `locks`, every counter taken.
fn swap_prep_counts(prep: &[AtomicU64; PREP_LEN], locks: &[AtomicU64; LOCK_LEN]) -> [u64; COST_LEN] {
    std::array::from_fn(|i| {
        let slot = if i < PREP_LEN { &prep[i] } else { &locks[i - PREP_LEN] };
        slot.swap(0, Ordering::Relaxed)
    })
}

/// The watch cost per frame on one line: askings, runs, scans and kernel calls with their microseconds and the blocks walked, asked, found written and noted, registrations, and the waits for the guards' lock and the journal's.
fn format_prep_cost(c: &[u64; COST_LEN], frames: f64) -> String {
    let per = |v: u64| v as f64 / frames;
    let at = |what: Prep| c[what as usize];
    format!(
        "watch_cost: per frame asks={:.1} runs={:.1} scans={:.1} ioctls={:.1} ioctl_us={:.0} walked_blocks={:.1} asked_blocks={:.1} \
         dirty_blocks={:.1} notes={:.1} registers={:.2} guards_wait_us={:.0} journal_wait_us={:.0} long_waits={:.2}",
        per(at(Prep::Asks)),
        per(at(Prep::Runs)),
        per(at(Prep::Scans)),
        per(at(Prep::Ioctls)),
        per(at(Prep::IoctlUs)),
        at(Prep::WalkedBytes) as f64 / PAGE as f64 / frames,
        per(at(Prep::AskedBlocks)),
        per(at(Prep::Dirty)),
        per(at(Prep::Notes)),
        per(at(Prep::Registers)),
        per(c[PREP_LEN]),
        per(c[PREP_LEN + 1]),
        per(c[PREP_LEN + 2].saturating_add(c[PREP_LEN + 3])),
    )
}

/// The line for `frames` frames of what `prep` and `locks` counted, all of it taken; none when there are no frames or nothing was counted.
fn drain_prep_line(prep: &[AtomicU64; PREP_LEN], locks: &[AtomicU64; LOCK_LEN], frames: f64) -> Option<String> {
    let c = swap_prep_counts(prep, locks);
    (frames > 0.0 && c.iter().any(|&v| v != 0)).then(|| format_prep_cost(&c, frames))
}

/// For the frame line: the watch's cost per frame since the last line, in release too; nothing is said when nothing was counted.
pub(crate) fn prep_cost_line(frames: f64) {
    if let Some(line) = drain_prep_line(&PREP, &faults::LOCK_WAITS, frames) {
        tracing::info!("{line}");
    }
}

/// The submission's refreshes are done: `writes` asks the kernel again.
pub(crate) fn ask_ahead_done() {
    if kept() {
        return;
    }
    let mut j = journal_write();
    if !j.kept {
        j.ahead.clear();
    }
}

/// A submission asks the kernel once, before its first refresh, about every range its lists refresh, reusing generation-cached watched page ranges and serializing `PAGEMAP_SCAN` + `Journal` publication under `SCAN_LOCK` without holding `JOURNAL` across kernel ioctls.
pub(crate) fn ask_once_cached(
    watched_gen: u64,
    watched_pages: &[(usize, usize)],
    watched_byte_ranges: &[(usize, usize)],
    step_ranges: &[(usize, usize)],
) {
    #[cfg(target_os = "linux")]
    {
        #[cfg(not(feature = "diagnostics"))]
        let _ = watched_byte_ranges;
        prep_add(Prep::Asks, 1);
        let _zone = vesuvite_tracy::zone!("write watch: one asking");
        let mut state = scan_lock();
        ask_once_end();
        let Some(pm) = pagemap::backend() else {
            return;
        };
        let has_watched = watched_gen != 0 && !watched_pages.is_empty();
        if has_watched {
            state.sync_watched(watched_gen, watched_pages);
        }
        state.prepare_steps(step_ranges);
        let state = &mut *state;
        let pieces: &[(usize, usize)] = if has_watched && state.step_pieces.is_empty() {
            &state.watched_pieces
        } else if !has_watched {
            &state.step_pieces
        } else {
            merge_sorted_pages(&state.watched_pieces, &state.step_pieces, &mut state.merged_pieces);
            &state.merged_pieces
        };
        if pieces.is_empty() {
            return;
        }
        prep_add(Prep::AskedBlocks, blocks_of(pieces));
        state.scanned_ahead.clear();
        state.dirty_pages.clear();
        let multi_runs = pm.scan_runs_batched(pieces, ahead_gap(), true, &mut state.scanned_ahead, &mut state.dirty_pages);
        prep_add(Prep::Runs, multi_runs);
        normalize_ahead(&mut state.scanned_ahead);
        {
            let mut j = journal_write();
            j.asked += 1;
            let now = j.asked;
            j.ahead_asked = now;
            for page in state.dirty_pages.drain(..) {
                j.written.note(page, now);
            }
            j.ahead.clear();
            j.ahead.extend_from_slice(&state.scanned_ahead);
            #[cfg(feature = "diagnostics")]
            {
                if !watched_byte_ranges.is_empty() {
                    calls::covering(&j.ahead, watched_byte_ranges);
                }
                if !step_ranges.is_empty() {
                    calls::covering(&j.ahead, step_ranges);
                }
            }
            j.kept = !j.ahead.is_empty();
            KEPT.store(j.kept, Ordering::Release);
        }
    }
    #[cfg(windows)]
    {
        let _ = (watched_gen, watched_pages);
        if watched_byte_ranges.is_empty() {
            ask_once(step_ranges);
        } else if step_ranges.is_empty() {
            ask_once(watched_byte_ranges);
        } else {
            let mut all = Vec::with_capacity(watched_byte_ranges.len() + step_ranges.len());
            all.extend_from_slice(step_ranges);
            all.extend_from_slice(watched_byte_ranges);
            ask_once(&all);
        }
    }
}

/// A submission asks the kernel once, before its first refresh, about every range its lists refresh, letting that asking stand until [`ask_once_end`].
#[cfg_attr(target_os = "linux", allow(dead_code))]
pub(crate) fn ask_once(ranges: &[(usize, usize)]) {
    #[cfg(target_os = "linux")]
    {
        ask_once_cached(0, &[], &[], ranges);
    }
    #[cfg(windows)]
    {
        prep_add(Prep::Asks, 1);
        let _zone = vesuvite_tracy::zone!("write watch: one asking");
        ask_once_end();
        ask_ahead(ranges);
        let mut j = journal_write();
        let j = &mut *j;
        if j.ahead.is_empty() {
            j.asked += 1;
            j.ahead_asked = j.asked;
        }
        let mut ahead = std::mem::take(&mut j.ahead);
        let added = ask_once_uncovered(
            &mut ahead,
            ranges,
            |first| {
                if has_mprotect_guards() && known_view(&guards(), first) {
                    crate::vmcalls::spared();
                    true
                } else {
                    false
                }
            },
            |first, last| ask_kernel(j, first, last),
        );
        j.ahead = ahead;
        #[cfg(feature = "diagnostics")]
        if !added.is_empty() {
            calls::covering(&added, ranges);
        }
        #[cfg(not(feature = "diagnostics"))]
        let _ = added;
        j.kept = !j.ahead.is_empty();
        KEPT.store(j.kept, Ordering::Release);
    }
}

/// The submission's one asking stands no longer: its refreshes are done,
/// or title memory was written in a way the journal was not told.
pub(crate) fn ask_once_end() {
    if !kept() {
        return;
    }
    let mut j = journal_write();
    if j.kept {
        j.kept = false;
        KEPT.store(false, Ordering::Release);
        j.ahead.clear();
    }
}

/// We wrote title memory `[at, at + len)` while a submission's one asking
/// stands (the title's buffer copies, done at submission): its pages count
/// as written after that asking, so the refreshes that follow copy them.
pub(crate) fn wrote(at: usize, len: usize) {
    if !kept() || len == 0 {
        return;
    }
    let mut j = journal_write();
    if !j.kept {
        return;
    }
    j.asked += 1;
    let now = j.asked;
    j.ahead_asked = now;
    for page in at / PAGE..at.saturating_add(len).div_ceil(PAGE) {
        j.written.note(page, now);
    }
}

/// One kernel asking for `pieces` (page ranges in order); by halves if it
/// fails, as a run across two reservations or into memory that is not
/// write-watched does. A piece alone is left to [`writes`].
#[cfg(windows)]
fn ask_run(j: &mut Journal, pieces: &[(usize, usize)]) {
    if pieces.len() < 2 {
        return;
    }
    prep_add(Prep::Runs, 1);
    let first = pieces[0].0;
    let last = pieces.iter().map(|p| p.1).max().unwrap_or(first);
    if ask_kernel(j, first, last) {
        j.ahead.push((first, last));
        return;
    }
    let (a, b) = pieces.split_at(pieces.len() / 2);
    ask_run(j, a);
    ask_run(j, b);
}

/// One scan per run of `pieces` (page ranges in order) the pagemap answers under its read lock alone, joined only over registered pages ([`pagemap::PagemapWatch::plan_ask`]): a hole between two pieces is never registered nor asked about. A piece still to be registered is asked alone; one over fallback blocks is left to [`writes`].
#[cfg(all(target_os = "linux", test))]
#[allow(dead_code)]
fn ask_run(j: &mut Journal, pieces: &[(usize, usize)]) {
    if pieces.len() < 2 {
        return;
    }
    prep_add(Prep::Runs, 1);
    let Some(pm) = pagemap::backend() else {
        return;
    };
    let (ready, prepare) = pm.plan_ask(pieces);
    for (first, last) in ready {
        if ask_pagemap(j, first, last, || pm.scan_ready_for_ask(first, last)) {
            j.ahead.push((first, last));
        }
    }
    for (first, last) in prepare {
        if ask_pagemap(j, first, last, || Some(pm.scan_for_ask_kernel(first, last))) {
            j.ahead.push((first, last));
        }
    }
}

/// Asks the kernel for the written pages of pages `[first, last)` and notes
/// them in the journal under the ahead asking; false (and nothing changed)
/// if the range is not write-watched memory of one reservation.
#[cfg(windows)]
fn ask_kernel(j: &mut Journal, first: usize, last: usize) -> bool {
    let _zone = vesuvite_tracy::zone!("write watch: GetWriteWatch over the asked run");
    use windows_sys::Win32::System::Memory::GetWriteWatch;
    const WRITE_WATCH_FLAG_RESET: u32 = 1;
    let mut count = (last - first) * PAGE / KERNEL_PAGE;
    j.found.resize(count.max(j.found.len()), 0);
    let mut granularity = 0;
    let called = ioctl_timing_on().then(std::time::Instant::now);
    #[cfg(feature = "diagnostics")]
    let started = called.unwrap_or_else(std::time::Instant::now);
    // SAFETY: the answer buffer holds `count` entries.
    let failed = crate::vmcalls::timed(
        || unsafe {
            GetWriteWatch(
                WRITE_WATCH_FLAG_RESET,
                (first * PAGE) as *const _,
                (last - first) * PAGE,
                j.found.as_mut_ptr().cast(),
                &mut count,
                &mut granularity,
            )
        },
        |r| if *r == 0 { crate::vmcalls::Vm::Watch } else { crate::vmcalls::Vm::WatchFailed },
    ) != 0;
    prep_add(Prep::Scans, 1);
    prep_ioctl(called, if failed { 0 } else { (last - first) * PAGE }, 1);
    #[cfg(feature = "diagnostics")]
    calls::note(0, first, last, failed);
    if failed {
        return false;
    }
    #[cfg(feature = "diagnostics")]
    {
        use crate::copystat::{C, add};
        add(C::Watches, 1);
        add(C::WatchUs, started.elapsed().as_micros() as u64);
        slow(started.elapsed().as_micros() as u64);
    }
    let now = j.ahead_asked;
    let Journal { found, written, .. } = j;
    let mut last_page = usize::MAX;
    for &at in &found[..count] {
        let page = at / PAGE;
        if page != last_page {
            last_page = page;
            written.note(page, now);
        }
    }
    true
}

#[cfg(target_os = "linux")]
#[cfg_attr(not(test), allow(dead_code))]
fn ask_kernel(j: &mut Journal, first: usize, last: usize) -> bool {
    let Some(pm) = pagemap::backend() else {
        return false;
    };
    ask_pagemap(j, first, last, || Some(pm.scan_for_ask_kernel(first, last)))
}

/// Notes what `scan` of pages `[first, last)` found written under the ahead asking; false if it failed or did not scan (`None`).
#[cfg(target_os = "linux")]
#[cfg_attr(not(test), allow(dead_code))]
fn ask_pagemap(
    j: &mut Journal,
    first: usize,
    last: usize,
    scan: impl FnOnce() -> Option<Result<Vec<usize>, Vec<usize>>>,
) -> bool {
    #[cfg(feature = "diagnostics")]
    let started = std::time::Instant::now();
    let Some(res) = scan() else {
        return false;
    };
    #[cfg(feature = "diagnostics")]
    calls::note(0, first, last, res.is_err());
    #[cfg(not(feature = "diagnostics"))]
    let _ = (first, last);
    let (dirty, ok) = match res {
        Ok(dirty) => (dirty, true),
        Err(dirty) => (dirty, false),
    };
    let now = j.ahead_asked;
    for page in dirty {
        j.written.note(page, now);
    }
    if !ok {
        return false;
    }
    #[cfg(feature = "diagnostics")]
    {
        use crate::copystat::{C, add};
        add(C::Watches, 1);
        add(C::WatchUs, started.elapsed().as_micros() as u64);
        slow(started.elapsed().as_micros() as u64);
    }
    true
}

/// What [`writes`] would say of `[start, end)` from the journal alone, if
/// the range lies in one asked ahead ([`ask_ahead`], [`ask_once`]): the
/// pages written since tracking began and the asking that last found each
/// written, with the number of the asking that stands (as [`writes`] gives
/// it). `None` if the kernel would have to be asked.
pub(crate) fn asked(start: usize, end: usize) -> Option<(u64, Vec<(usize, u64)>)> {
    let (first, last) = (start / PAGE, end.div_ceil(PAGE));
    let j = journal_read();
    ahead_covers(&j.ahead, first, last)
        .then(|| (j.ahead_asked, j.written.range(first..last).map(|(&p, &w)| (p, w)).collect()))
}

/// The journal's answer to one reader since its mark ([`written_since`]).
pub(crate) struct Since {
    /// The mark to ask from next.
    pub(crate) end: u64,
    /// The ahead asking standing ([`asked`]'s number).
    pub(crate) now: u64,
    /// Each page noted written since the mark, once, in page order, with the asking that last found it written; `None` where those notings are no longer kept (every page must be asked again).
    pub(crate) pages: Option<Vec<(usize, u64)>>,
}

/// The pages noted written since `since` (an earlier [`Since::end`]; 0 first), for one reader, and into `covered`, for each byte range of `ranges`, whether the ahead asking standing now holds it ([`asked`] would answer it). Costs the pages noted since, not the journal: a reader that saw every noting up to `since` misses no write by reading only these. Notings before `since` are dropped once enough gathered: a second reader behind them gets `None`.
pub(crate) fn written_since(since: u64, ranges: &[(usize, usize)], covered: &mut Vec<bool>) -> Since {
    let kept_from = |w: &Written| since.checked_sub(w.log_base).filter(|_| since <= w.end());
    let (answer, drop_read) = {
        let j = journal_read();
        covered.clear();
        covered.extend(ranges.iter().map(|&(start, end)| ahead_covers(&j.ahead, start / PAGE, end.div_ceil(PAGE))));
        let w = &j.written;
        let from = kept_from(w);
        let pages = from.map(|from| {
            let mut noted: Vec<usize> = w.log[from as usize..].to_vec();
            noted.sort_unstable();
            noted.dedup();
            noted.into_iter().filter_map(|p| w.pages.get(&p).map(|&asking| (p, asking))).collect()
        });
        (Since { end: w.end(), now: j.ahead_asked, pages }, from.is_some_and(|read| read as usize >= LOG_DROP))
    };
    if drop_read {
        let mut j = journal_write();
        let w = &mut j.written;
        if let Some(read) = kept_from(w) {
            w.log.drain(..read as usize);
            w.log_base = since;
        }
    }
    answer
}

/// The pages of `[start, end)` (whole pages) as last written, for pages
/// written since tracking began: `(page number, asking)` in page order, and
/// this asking's number, which is higher than any in the list but those the
/// kernel just reported. `None` if the memory is neither write-watched nor
/// view memory, which is guarded.
pub(crate) fn writes(start: usize, end: usize) -> Option<(u64, Vec<(usize, u64)>)> {
    let _zone = vesuvite_tracy::zone_fine!("write watch: writes in a range");
    let (first, last) = (start / PAGE, end.div_ceil(PAGE));
    // Fast read-only path: when asked ahead for the submission, parallel
    // refresh threads share the journal without serializing on a mutex.
    {
        let j = journal_read();
        if ahead_covers(&j.ahead, first, last) {
            return Some((
                j.ahead_asked,
                j.written
                    .range(first..last)
                    .map(|(&p, &w)| (p, w))
                    .collect(),
            ));
        }
    }
    #[cfg(target_os = "linux")]
    {
        writes_linux(first, last)
    }
    #[cfg(windows)]
    {
        let mut j = journal_write();
        let j = &mut *j;
        // Re-check after acquiring the write lock.
        if ahead_covers(&j.ahead, first, last) {
            return Some((
                j.ahead_asked,
                j.written
                    .range(first..last)
                    .map(|(&p, &w)| (p, w))
                    .collect(),
            ));
        }
        #[cfg(feature = "diagnostics")]
        let started = std::time::Instant::now();
        let (mut count, failed) = {
            use windows_sys::Win32::System::Memory::GetWriteWatch;
            const WRITE_WATCH_FLAG_RESET: u32 = 1;
            let mut count = (last - first) * PAGE / KERNEL_PAGE;
            j.found.resize(count.max(j.found.len()), 0);
            let mut granularity = 0;
            let view = known_view(&guards(), first);
            if view {
                crate::vmcalls::spared();
            }
            let failed = view || {
                let called = ioctl_timing_on().then(std::time::Instant::now);
                let failed = crate::vmcalls::timed(
                    || unsafe {
                        GetWriteWatch(
                            WRITE_WATCH_FLAG_RESET,
                            (first * PAGE) as *const _,
                            (last - first) * PAGE,
                            j.found.as_mut_ptr().cast(),
                            &mut count,
                            &mut granularity,
                        )
                    },
                    |r| if *r == 0 { crate::vmcalls::Vm::Watch } else { crate::vmcalls::Vm::WatchFailed },
                ) != 0;
                prep_add(Prep::Scans, 1);
                prep_ioctl(called, if failed { 0 } else { (last - first) * PAGE }, 1);
                failed
            };
            #[cfg(feature = "diagnostics")]
            if !view {
                calls::note(1, first, last, failed);
                calls::covered(first, last, start, end);
            }
            (count, failed)
        };
        let guarded = if failed {
            count = 0;
            #[cfg(feature = "diagnostics")]
            let guarding = std::time::Instant::now();
            let written = guard(first * PAGE, last * PAGE);
            #[cfg(feature = "diagnostics")]
            crate::copystat::add(crate::copystat::C::GuardUs, guarding.elapsed().as_micros() as u64);
            written?
        } else {
            Vec::new()
        };
        #[cfg(feature = "diagnostics")]
        {
            use crate::copystat::{C, add};
            add(C::Watches, 1);
            add(C::WatchUs, started.elapsed().as_micros() as u64);
            slow(started.elapsed().as_micros() as u64);
        }
        j.asked += 1;
        let now = j.asked;
        let Journal { found, written, .. } = j;
        let mut last_page = usize::MAX;
        for &at in &found[..count] {
            let page = at / PAGE;
            if page != last_page {
                last_page = page;
                written.note(page, now);
            }
        }
        for page in guarded {
            written.note(page, now);
        }
        Some((
            now,
            written
                .range(first..last)
                .map(|(&p, &w)| (p, w))
                .collect(),
        ))
    }
}

#[cfg(target_os = "linux")]
static PENDING_JOURNAL: AtomicBool = AtomicBool::new(false);

#[cfg(target_os = "linux")]
fn writes_linux(first: usize, last: usize) -> Option<(u64, Vec<(usize, u64)>)> {
    #[cfg(feature = "diagnostics")]
    let started = std::time::Instant::now();
    let mut state = scan_lock();
    {
        let j = journal_read();
        if ahead_covers(&j.ahead, first, last) {
            return Some((
                j.ahead_asked,
                j.written
                    .range(first..last)
                    .map(|(&p, &w)| (p, w))
                    .collect(),
            ));
        }
    }
    let pm = pagemap::backend();
    state.dirty_pages.clear();
    if let Some(pm) = pm {
        pm.scan_range_into(first, last, &mut state.dirty_pages);
    } else {
        #[cfg(feature = "diagnostics")]
        let guarding = std::time::Instant::now();
        // Run guard() and its mprotect syscalls without holding the JOURNAL write lock.
        guard(first * PAGE, last * PAGE)?;
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::GuardUs, guarding.elapsed().as_micros() as u64);
    }
    let any_pending = || {
        pagemap::PENDING_PAGEMAP.load(Ordering::Acquire) || PENDING_JOURNAL.load(Ordering::Acquire)
    };
    if state.dirty_pages.is_empty() && !any_pending() {
        let j = journal_read();
        if j.asked > 0 && !any_pending() {
            #[cfg(feature = "diagnostics")]
            {
                use crate::copystat::{C, add};
                add(C::Watches, 1);
                add(C::WatchUs, started.elapsed().as_micros() as u64);
                slow(started.elapsed().as_micros() as u64);
            }
            return Some((
                j.asked,
                j.written
                    .range(first..last)
                    .map(|(&p, &w)| (p, w))
                    .collect(),
            ));
        }
    }
    let mut j = journal_write();
    let j = &mut *j;
    if let Some(pm) = pm
        && pagemap::PENDING_PAGEMAP.load(Ordering::Acquire)
    {
        state.dirty_pages.extend(pm.drain_pending());
    }
    // Drain dirty pages recorded under GUARDS while keeping canonical SCAN_LOCK -> JOURNAL -> GUARDS lock order.
    if PENDING_JOURNAL.load(Ordering::Acquire) {
        let mut g = guards();
        PENDING_JOURNAL.store(false, Ordering::Release);
        state.dirty_pages.extend(std::mem::take(&mut g.pending_journal));
    }
    #[cfg(feature = "diagnostics")]
    {
        use crate::copystat::{C, add};
        add(C::Watches, 1);
        add(C::WatchUs, started.elapsed().as_micros() as u64);
        slow(started.elapsed().as_micros() as u64);
    }
    j.asked += 1;
    let now = j.asked;
    for page in state.dirty_pages.drain(..) {
        j.written.note(page, now);
    }
    Some((
        now,
        j.written
            .range(first..last)
            .map(|(&p, &w)| (p, w))
            .collect(),
    ))
}

/// Guarded blocks of view memory.
const BLOCK: usize = PAGE;

struct Guards {
    /// Blocks we made read-only.
    protected: BTreeSet<usize>,
    /// Of those, the ones not written since a copy took them.
    clean: BTreeSet<usize>,
    /// Blocks already copied as zeros. While they remain wholly uncommitted,
    /// the copy can skip hundreds of MB of failing kernel reads per world frame.
    absent: BTreeSet<usize>,
    /// Other addresses of guarded blocks' bytes, made read-only with them:
    /// alias block → the guarded blocks whose bytes it shows. The title
    /// maps some physical pages twice and writes them through the other
    /// address (Bink decodes its video planes 0x600000000 below the
    /// textures the GPU samples); guarding only the texture's address saw
    /// none of those writes, and the planes changed only at the hash every
    /// eighth frame (three decode slots shown in turn, two of them stale).
    alias: BTreeMap<usize, BTreeSet<usize>>,
    /// Guarded block → its alias blocks (the reverse of `alias`).
    alias_of: BTreeMap<usize, BTreeSet<usize>>,
    /// Blocks found to be view memory by a guarding,
    /// kept until the runtime maps or unmaps them ([`title_memory_remapped`]).
    views: BTreeSet<usize>,
    /// When each guarded block was last made read-only, kept only with
    /// [`hot`] on: a write fault soon after makes the block hot.
    guarded_at: BTreeMap<usize, std::time::Instant>,
    /// Hot blocks → until when they rest unguarded ([`hot`]).
    hot: BTreeMap<usize, std::time::Instant>,
    #[cfg(target_os = "linux")]
    pending_journal: Vec<usize>,
}

/// How long a block the title writes again soon after it was guarded is
/// left open (`VSV_GUARD_HOT=<ms>`; 20 under Wine unless set, off
/// elsewhere; `0`: off). Ported from the Darner fork (`DARNER_GUARD_HOT`,
/// commit de5c6f678): a write fault that opens a block within that time of
/// its guarding makes it rest that long unguarded. Meanwhile every
/// guarding of a range holding it reports it written (it is not clean), so
/// its copy takes it at every refresh: no write is missed, with no fault and
/// no change of protection. Under Wine both cost far more than on Windows
/// (a fault is a signal, and each protection change waits for Wine's one
/// lock over the address space); the prologue's streaming makes thousands a
/// second. Measured there (RTX 5070 Ti, Proton): frames over 70 ms 331 ->
/// 286 with 20 ms, the frame rate after it unchanged; 50 ms cut as many
/// but cost 1.4 fps.
fn hot() -> Option<std::time::Duration> {
    static HOT: std::sync::OnceLock<Option<std::time::Duration>> = std::sync::OnceLock::new();
    *HOT.get_or_init(|| {
        let given = std::env::var("VSV_GUARD_HOT").ok();
        let keep = parse_hot_duration(given.as_deref());
        tracing::info!(ms = keep.map_or(0.0, |d| d.as_secs_f64() * 1000.0), "guards: hot blocks rest unguarded");
        keep
    })
}

fn hot_default_ms() -> f64 {
    #[cfg(target_os = "linux")]
    {
        20.0
    }
    #[cfg(not(target_os = "linux"))]
    {
        if crate::host::on_wine() { 20.0 } else { 0.0 }
    }
}

fn parse_hot_duration(given: Option<&str>) -> Option<std::time::Duration> {
    let ms = given
        .and_then(|v| v.trim().parse::<f64>().ok())
        .unwrap_or_else(hot_default_ms);
    (ms > 0.0 && ms.is_finite()).then(|| std::time::Duration::from_secs_f64(ms.min(10_000.0) / 1000.0))
}

static GUARDS: Mutex<Guards> = Mutex::new(Guards {
    protected: BTreeSet::new(),
    clean: BTreeSet::new(),
    absent: BTreeSet::new(),
    alias: BTreeMap::new(),
    alias_of: BTreeMap::new(),
    views: BTreeSet::new(),
    guarded_at: BTreeMap::new(),
    hot: BTreeMap::new(),
    #[cfg(target_os = "linux")]
    pending_journal: Vec::new(),
});

// The other addresses of a guarded block's bytes. The title shows some
// physical pages at more than one address and writes them through one the
// copy did not take (see [`Guards::alias`]); the runtime's own writes into
// physical pages are told at every address they show at (`vesuvite-hle`
// xmem `written`), so only the title's threads' writes are in question.
// Every other address of a guarded block is made read-only too, and a
// write through one faults and marks the block written
// ([`protect_aliases`]): one more protection change per alias when the
// block is guarded, and per alias when it is written.

/// A page shown at more addresses than this is guarded at the address a
/// copy took alone (the fork larp-amd's bound, c6dc4d8c:
/// the title shows one page wherever it has nothing, at thousands of
/// addresses, and guarding all of them would be thousands of protection
/// changes for a page nothing writes).
pub(crate) const MANY_VIEWS: usize = 64;

/// Diagnostics, since the start: blocks found to have other views when
/// they were guarded (those views were made read-only), guarded blocks
/// noted written because a view of their bytes was mapped
/// ([`views_mapped`]), and pages left to one view because they have more
/// than [`MANY_VIEWS`].
pub(crate) static ALIASES: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

mod faults;
#[allow(unused_imports)]
pub use faults::*;

mod protect;
#[allow(unused_imports)]
pub use protect::*;

mod writes;
#[allow(unused_imports)]
pub use writes::*;

mod handler;
#[allow(unused_imports)]
pub use handler::*;

mod procmaps;
#[allow(unused_imports)]
pub use procmaps::*;

#[cfg(target_os = "linux")]
mod pagemap_sys;
#[cfg(target_os = "linux")]
mod pagemap;

/// Diagnostics: every call of the kernel's write watch by the page range it
/// asked about, so the calls a report counts are named: each range by the
/// host copies' spans asked in it and the creation each lies in.
#[cfg(feature = "diagnostics")]
pub(crate) mod calls;

#[cfg(test)]
mod tests;

#[cfg(all(test, target_os = "linux"))]
mod pagemap_tests;
