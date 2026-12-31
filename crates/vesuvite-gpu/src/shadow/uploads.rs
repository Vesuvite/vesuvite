#[allow(unused_imports)]
use super::*;

/// Why a taken buffer's or a buffer object's bytes go up from title
/// memory.
#[derive(Clone, Copy)]
pub(crate) enum Upload {
    /// Its initial data, or a write lock closed before its copy was made
    /// (a buffer object: its first use).
    First,
    /// A write lock closed.
    Written,
    /// A readback object's CPU write, found at a lock's close
    /// (`crate::copyback`, which counts it).
    Readback,
    /// A buffer object's pages the write watch found written ([`upload_dirty`]).
    Dirty,
}

/// What an upload of title memory to a copy came to: only `Queued` sent bytes; `Gone` (its object left the registry) and `Unreadable` (a failed or uncommitted read, counted once on X1) are never retried; `Released` (a release met its pages after the claim began, its object live: a freed neighbour on a shared page, a remap) and `NoMemory` (no upload memory, counted) are, with a fresh claim.
#[must_use]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum UploadOutcome {
    Queued,
    Gone,
    Released,
    Unreadable,
    NoMemory,
}

/// Whether the copy's buffer object left the registry: the one death of an upload's source (a taken buffer leaves with its table entry).
fn source_gone(shadow: &Shadow) -> bool {
    shadow.uploaded.as_ref().is_some_and(|o| o.gone())
}

/// A resident read's [`crate::titleread::Readout`] for the copy `shadow` as an upload's: `Err` with the outcome where it did not read, `Gone` only where its object is gone.
fn read_outcome(shadow: &Shadow, read: crate::titleread::Readout) -> Result<(), UploadOutcome> {
    use crate::titleread::Readout;
    match read {
        Readout::Read => Ok(()),
        Readout::Released | Readout::NotCommitted if source_gone(shadow) => Err(UploadOutcome::Gone),
        Readout::Released => Err(UploadOutcome::Released),
        Readout::NotCommitted | Readout::Unreadable | Readout::Discarded => Err(UploadOutcome::Unreadable),
    }
}

/// `read`, a resident read of title memory, whose microseconds count as [`Count::ReadUs`] for a dirty run's upload only; upload memory made or waited for is not in it.
fn timed_read(why: Upload, read: impl FnOnce() -> crate::titleread::Readout) -> crate::titleread::Readout {
    let began = std::time::Instant::now();
    let readout = read();
    if matches!(why, Upload::Dirty) {
        bump(Count::ReadUs, began.elapsed().as_micros() as u64);
    }
    readout
}

/// An upload of title memory to a copy in the card's memory, waiting for the next submission ([`owned_sends`]): the caller copies `len` bytes from `offset` in `upload` to `dst_offset` in `copy` ahead of the submission's lists.
pub(crate) struct OwnedSend {
    pub(crate) copy: Arc<Shadow>,
    pub(crate) upload: crate::staging::HostBuffer,
    pub(crate) offset: u64,
    /// Where in the copy the bytes go: 0 for a whole upload, a dirty page run's offset otherwise ([`upload_dirty`]).
    pub(crate) dst_offset: u64,
    pub(crate) len: u64,
    /// The upload arena it was cut from (`crate::staging::Piece`); none for
    /// a buffer of its own, which the caller retires once it is on the queue.
    pub(super) arena: Option<usize>,
    /// Keeps the bytes it goes to from another title buffer until it is done (`crate::areas`).
    pub(super) range: Option<Arc<dyn std::any::Any + Send + Sync>>,
}

impl OwnedSend {
    /// Whether `upload` is a buffer of its own (retired by the caller).
    pub(crate) fn own_buffer(&self) -> bool {
        self.arena.is_none()
    }
}

/// The uploads waiting, and the upload memory they are cut from.
pub(super) struct Sends {
    pub(super) sends: Vec<OwnedSend>,
    pub(super) staging: crate::staging::Staging,
}

pub(super) static OWNED_SENDS: Mutex<Sends> = Mutex::new(Sends {
    sends: Vec::new(),
    staging: crate::staging::Staging::new("upload memory of buffer objects and taken buffers", crate::bufobj::upload_memory),
});

pub(crate) fn trim_uploads(finished: u64, now: u64) {
    let released = match OWNED_SENDS.try_lock() {
        Ok(mut sends) => sends.staging.trim(finished, now),
        Err(_) => return,
    };
    if !released.is_empty() {
        tracing::debug!(arenas = released.len(), "buffer objects: released idle upload arenas");
    }
}

/// A watched buffer object's copy ([`upload_dirty`]): its title range, the lowest asking any of its pages was taken at (`copied`'s least, stored under its lock): a page last written no later is not dirty, so a copy whose written pages all are costs no lock; and whether a scan checked all its pages ([`send_dirty`]), from which on the pages noted written since are enough.
struct Watched {
    copy: std::sync::Weak<Shadow>,
    object: Arc<crate::bufobj::Object>,
    start: usize,
    end: usize,
    low: AtomicU64,
    checked: std::sync::atomic::AtomicBool,
    /// Title memory under it was released, decommitted or handed back ([`released_range`]).
    released: std::sync::atomic::AtomicBool,
    /// `object.delegated_closes()` when this watch joined (`Watched::new`); never advanced from cached watch samples, so any close delegated while watched stays owed if the copy ever permanently leaves the watch ([`unwatch`]).
    closed: u64,
}

impl Watched {
    fn new(copy: &Arc<Shadow>, object: &Arc<crate::bufobj::Object>, start: usize, end: usize, taken: u64) -> Self {
        Watched {
            copy: Arc::downgrade(copy),
            object: object.clone(),
            start,
            end,
            low: AtomicU64::new(taken),
            checked: std::sync::atomic::AtomicBool::new(false),
            released: std::sync::atomic::AtomicBool::new(false),
            closed: object.delegated_closes(),
        }
    }

    /// Whether its copy lives, its memory was not released, and its object is registered, in the class and watched still.
    fn counts(&self) -> bool {
        self.copy.strong_count() > 0
            && !self.released.load(Ordering::Acquire)
            && !self.object.gone()
            && self.object.in_class()
            && self.object.watched()
    }

    fn meets(&self, start: usize, end: usize) -> bool {
        self.start < end && start < self.end
    }

    /// The page past its last.
    fn last(&self) -> usize {
        self.end.div_ceil(crate::watch::PAGE)
    }
}

/// Title bytes `[start, end)`: the pages of the index's copies `from..to` and no others.
struct Span {
    start: usize,
    end: usize,
    from: usize,
    to: usize,
}

/// Monotonic generation stamped on every newly built [`WatchIndex`].
static WATCH_INDEX_GEN: AtomicU64 = AtomicU64::new(0);

/// The watched copies by start, the spans of pages they cover with each span's title range (for the watch's askings), by copy the highest page-past-last of it and every copy before it (to find all copies holding a page), and whether a scan found every copy checked ([`Watched::checked`]); made again only when a copy joins or one is found gone ([`watch_index`]).
struct WatchIndex {
    generation: u64,
    copies: Vec<Arc<Watched>>,
    spans: Vec<Span>,
    ranges: Vec<(usize, usize)>,
    page_ranges: Vec<(usize, usize)>,
    reach: Vec<usize>,
    all_checked: std::sync::atomic::AtomicBool,
}

impl WatchIndex {
    fn new(mut copies: Vec<Arc<Watched>>) -> Self {
        let generation = WATCH_INDEX_GEN.fetch_add(1, Ordering::Relaxed) + 1;
        copies.sort_unstable_by_key(|w| (w.start, w.end));
        let mut spans: Vec<Span> = Vec::new();
        for (i, w) in copies.iter().enumerate() {
            match spans.last_mut() {
                Some(span) if w.start / crate::watch::PAGE <= span.end.div_ceil(crate::watch::PAGE) => {
                    span.end = span.end.max(w.end);
                    span.to = i + 1;
                }
                _ => spans.push(Span { start: w.start, end: w.end, from: i, to: i + 1 }),
            }
        }
        let ranges: Vec<(usize, usize)> = spans.iter().map(|s| (s.start, s.end)).collect();
        let page_ranges: Vec<(usize, usize)> =
            spans.iter().map(|s| (s.start / crate::watch::PAGE, s.end.div_ceil(crate::watch::PAGE))).collect();
        let reach = copies
            .iter()
            .scan(0, |most, w| {
                *most = w.last().max(*most);
                Some(*most)
            })
            .collect();
        WatchIndex { generation, copies, spans, ranges, page_ranges, reach, all_checked: std::sync::atomic::AtomicBool::new(false) }
    }

    /// The copies holding page `page`, by index: those starting at it or before whose reach passes it.
    fn holding(&self, page: usize) -> impl Iterator<Item = usize> + '_ {
        let to = self.copies.partition_point(|w| w.start / crate::watch::PAGE <= page);
        let from = self.reach[..to].partition_point(|&most| most <= page);
        (from..to).filter(move |&i| self.copies[i].last() > page)
    }

    /// The span copy `i` is in.
    fn span_of(&self, i: usize) -> usize {
        self.spans.partition_point(|s| s.to <= i)
    }
}

/// The copies of watched buffer objects: those joined since the index was made, the index, and whether a scan found one of it gone ([`upload_dirty`]).
struct WatchSet {
    joined: Vec<Arc<Watched>>,
    index: Option<Arc<WatchIndex>>,
    stale: bool,
}

impl WatchSet {
    /// [`released_range`] on this set: joined copies whose own bytes meet `[start, end)` leave, indexed ones are marked released, and the index is made again; each such object is unwatched, so a close of its write lock uploads it if it lives on.
    fn release(&mut self, start: usize, end: usize) {
        if start >= end {
            return;
        }
        self.joined.retain(|w| {
            let meets = w.meets(start, end);
            if meets {
                w.object.set_watched(false);
            }
            !meets
        });
        for w in self.index.iter().flat_map(|i| i.copies.iter()).filter(|w| w.meets(start, end)) {
            w.released.store(true, Ordering::Release);
            w.object.set_watched(false);
        }
        self.stale = true;
    }
}

static WATCHED: Mutex<WatchSet> = Mutex::new(WatchSet { joined: Vec::new(), index: None, stale: false });

/// Title memory `[start, end)` was released, decommitted or handed back: the watched copies over it stop sending dirty runs, and a first upload or dirty run reading it since its claim began is not queued (`crate::titleread::note_release`, under `WATCHED`'s lock, which [`watch_baseline`] checks under). Uploads already queued keep their bytes, read while the pages were committed. Takes only `WATCHED`'s lock, never `SCAN`'s.
pub(crate) fn released_range(start: usize, end: usize) {
    let mut set = WATCHED.lock().unwrap_or_else(|e| e.into_inner());
    crate::titleread::note_release(start, end);
    set.release(start, end);
}

/// One scan at a time ([`upload_dirty`]): the journal's mark it read to (`crate::watch::written_since`), where its look for gone copies goes on ([`SWEEP`]), owed close uploads waiting to retry after a transient refusal ([`unwatch`]), and room for its answers.
struct Scan {
    mark: u64,
    sweep: usize,
    covered: Vec<bool>,
    hits: Vec<(usize, usize, u64)>,
    pages: Vec<(usize, u64)>,
    owed: Vec<std::sync::Weak<Shadow>>,
}

static SCAN: Mutex<Scan> =
    Mutex::new(Scan { mark: 0, sweep: 0, covered: Vec::new(), hits: Vec::new(), pages: Vec::new(), owed: Vec::new() });

/// Copies a scan looks at for being gone besides those it finds written: a copy no page of which is written leaves the index within a few frames all the same.
const SWEEP: usize = 64;

/// The index of watched copies, made again with those joined and without those gone where either happened.
fn watch_index() -> Option<Arc<WatchIndex>> {
    let mut set = WATCHED.lock().unwrap_or_else(|e| e.into_inner());
    if set.stale || !set.joined.is_empty() || set.index.is_none() {
        let mut copies: Vec<Arc<Watched>> =
            set.index.take().iter().flat_map(|i| i.copies.iter()).filter(|w| w.counts()).cloned().collect();
        copies.append(&mut set.joined);
        set.index = Some(Arc::new(WatchIndex::new(copies)));
        set.stale = false;
    }
    set.index.clone()
}

/// The write watch's asking for the buffer object's new copy `shadow`, made before its first bytes are read ([`watch_baseline`]); `None` where its memory cannot be watched.
fn watch_asking(shadow: &Shadow) -> Option<u64> {
    let (start, end) = (shadow.start as usize, (shadow.start + shadow.len) as usize);
    crate::watch::writes(start, end).map(|(now, _)| now)
}

/// Stores the write watch's baseline `asked` ([`watch_asking`], taken before the read) once the first bytes were read: every page counts as taken at that asking, so a later write is a page the watch finds written after it. An object whose memory cannot be watched is left to the closes of write locks (counted). False, with nothing stored, where its memory was released since `epoch` (`crate::titleread::release_epoch`, taken before the read): checked under `WATCHED`'s lock, which [`released_range`] notes under, so a release lands either before the check or on the joined copy.
fn watch_baseline(shadow: &Arc<Shadow>, object: &Arc<crate::bufobj::Object>, asked: Option<u64>, epoch: u64) -> bool {
    let (start, end) = (shadow.start as usize, (shadow.start + shadow.len) as usize);
    let Some(now) = asked else {
        object.set_watched(false);
        return true;
    };
    let mut set = WATCHED.lock().unwrap_or_else(|e| e.into_inner());
    if crate::titleread::released_since(epoch, start, end) {
        return false;
    }
    shadow.copied.lock().unwrap_or_else(|e| e.into_inner()).fill(now);
    object.set_watched(true);
    if start < end {
        set.joined.push(Arc::new(Watched::new(shadow, object, start, end, now)));
    }
    true
}

/// Generation-stamped snapshot of the cached [`WatchIndex`] for zero-copy reuse by `watch::ask_once_cached`.
pub(crate) struct WatchedIndex(Arc<WatchIndex>);

impl WatchedIndex {
    pub(crate) fn generation(&self) -> u64 {
        self.0.generation
    }

    #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
    pub(crate) fn ranges(&self) -> &[(usize, usize)] {
        &self.0.ranges
    }

    pub(crate) fn page_ranges(&self) -> &[(usize, usize)] {
        &self.0.page_ranges
    }
}

/// Returns the cached [`WatchedIndex`] when watched buffer objects exist, avoiding per-submission range cloning and re-sorting.
pub(crate) fn watched_index() -> Option<WatchedIndex> {
    if !crate::bufobj::any() {
        return None;
    }
    watch_index().filter(|i| !i.page_ranges.is_empty()).map(WatchedIndex)
}

/// The title ranges of the spans of watched buffer objects' copies, for a submission's one asking (`crate::watch::ask_once`) to hold them too: [`upload_dirty`] then answers every span from the journal.
#[allow(dead_code)]
pub(crate) fn watched_ranges(out: &mut Vec<(usize, usize)>) {
    if !crate::bufobj::any() {
        return;
    }
    if let Some(index) = watch_index() {
        out.extend_from_slice(&index.ranges);
    }
}

/// Queues the dirty page runs of every watched buffer object with pages the title wrote since its copy took them, ahead of the submission that asks ([`owned_sends_waiting`]): one asking of the watch for all of them (or the submission's one asking, `crate::watch::ask_once`), then from the journal only the pages noted written since the last scan ([`send_dirty`]). A copy that left its class is skipped; one the watch no longer answers for goes back to the closes of write locks (counted).
fn upload_dirty() {
    let mut scan = SCAN.lock().unwrap_or_else(|e| e.into_inner());
    let epoch = crate::titleread::release_epoch();
    let Some(index) = watch_index().filter(|i| !i.copies.is_empty()) else {
        drain_owed(&mut scan.owed, |copy| owned_upload(copy, Upload::Written));
        return;
    };
    crate::watch::ask_ahead_pages(index.generation, &index.page_ranges, &index.ranges);
    let scan = &mut *scan;
    let since = crate::watch::written_since(scan.mark, &index.ranges, &mut scan.covered);
    let out = DirtySends {
        send: |copy: &Arc<Shadow>, at, len| owned_upload_at(copy, Upload::Dirty, at, len, epoch),
        close: |copy: &Arc<Shadow>| owned_upload(copy, Upload::Written),
    };
    bump(Count::Scans, 1);
    let stale = send_dirty(&index, &since, scan, crate::watch::asked, crate::watch::writes, out);
    scan.mark = since.end;
    crate::watch::ask_ahead_done();
    if stale {
        WATCHED.lock().unwrap_or_else(|e| e.into_inner()).stale = true;
    }
}

type Answer = Option<(u64, Vec<(usize, u64)>)>;

/// Where a scan's uploads go: `send` gets each dirty page run of a copy (the copy, the run's offset in it, its bytes) and says what came of it; `close` uploads a whole copy owed to a close that delegated while watched before unwatching ([`unwatch`]).
struct DirtySends<S, C> {
    send: S,
    close: C,
}

/// Retries whole-copy uploads owed from an earlier [`unwatch`] whose first attempt hit a transient refusal (`Released` or `NoMemory`), keeping only those still transients while live.
fn drain_owed(owed: &mut Vec<std::sync::Weak<Shadow>>, mut close: impl FnMut(&Arc<Shadow>) -> UploadOutcome) {
    if owed.is_empty() {
        return;
    }
    let mut keep = Vec::new();
    for weak in owed.drain(..) {
        let Some(copy) = weak.upgrade() else { continue };
        if source_gone(&copy) {
            continue;
        }
        if matches!(close(&copy), UploadOutcome::Released | UploadOutcome::NoMemory) {
            keep.push(weak);
        }
    }
    *owed = keep;
}

/// `w`'s object leaves the watch for good in one atomic transition (`crate::bufobj::Object::unwatch`): any close delegated before that transition is reflected in the returned count, and if it exceeds `w.closed` the whole copy goes up for it (kept in `owed` for the next submission on `Released` or `NoMemory`); any close after sees it unwatched and uploads itself.
fn unwatch<S, C: FnMut(&Arc<Shadow>) -> UploadOutcome>(
    w: &Watched,
    owed: &mut Vec<std::sync::Weak<Shadow>>,
    out: &mut DirtySends<S, C>,
) {
    let delegated = w.object.unwatch();
    if delegated > w.closed
        && let Some(copy) = w.copy.upgrade()
        && matches!((out.close)(&copy), UploadOutcome::Released | UploadOutcome::NoMemory)
    {
        owed.push(w.copy.clone());
    }
}

/// For each span of `index`: one the ahead asking does not hold (`scan.covered`, from `since`) asks each of its copies' own (`writes`: `crate::watch::writes`); one holding a copy no scan checked whole yet, or every span where the journal kept no notings since the last scan, takes the journal's answer for the whole span (`asked`: `crate::watch::asked`); the others need only the pages noted written since (`since.pages`), each found in the copies holding it. `out.send` gets each dirty page run of a copy and says what came of it ([`take_dirty`]); a copy with a run left for want of upload memory counts as unchecked, so the next scan asks its span whole and finds the run again. A copy the watch gives no answer for is unwatched ([`unwatch`]). Returns whether a copy was found gone, out of the class or unwatched (the index is made again).
fn send_dirty<S, C>(
    index: &WatchIndex,
    since: &crate::watch::Since,
    scan: &mut Scan,
    asked: impl Fn(usize, usize) -> Answer,
    writes: impl Fn(usize, usize) -> Answer,
    mut out: DirtySends<S, C>,
) -> bool
where
    S: FnMut(&Arc<Shadow>, u64, u64) -> UploadOutcome,
    C: FnMut(&Arc<Shadow>) -> UploadOutcome,
{
    drain_owed(&mut scan.owed, &mut out.close);
    let mut stale = false;
    let mut runs = Vec::new();
    let n = index.copies.len();
    if n == 0 {
        return false;
    }
    for _ in 0..SWEEP.min(n) {
        scan.sweep = (scan.sweep + 1) % n;
        stale |= !index.copies[scan.sweep].counts();
    }
    let covered = &mut scan.covered;
    covered.resize(index.spans.len(), false);
    let all_checked = index.all_checked.load(Ordering::Relaxed);
    let mut unchecked = false;
    for (k, span) in index.spans.iter().enumerate() {
        let copies = &index.copies[span.from..span.to];
        let held = covered[k];
        if held && since.pages.is_some() && (all_checked || copies.iter().all(|w| w.checked.load(Ordering::Relaxed))) {
            continue;
        }
        covered[k] = false;
        bump(Count::Spans, 1);
        if held && let Some((now, written)) = asked(span.start, span.end) {
            let mut lo = 0;
            for w in copies {
                let first = w.start / crate::watch::PAGE;
                lo += written[lo..].partition_point(|&(page, _)| page < first);
                let took = take_dirty(w, &written[lo..], now, &mut runs, &mut scan.owed, &mut out);
                stale |= took.gone;
                unchecked |= took.pending;
                w.checked.store(!took.pending, Ordering::Relaxed);
            }
            continue;
        }
        for w in copies {
            if !w.counts() {
                stale = true;
                unchecked = true;
                continue;
            }
            match writes(w.start, w.end) {
                Some((now, written)) => {
                    let took = take_dirty(w, &written, now, &mut runs, &mut scan.owed, &mut out);
                    stale |= took.gone;
                    unchecked |= took.pending;
                    w.checked.store(!took.pending, Ordering::Relaxed);
                }
                None => {
                    unwatch(w, &mut scan.owed, &mut out);
                    stale = true;
                    unchecked = true;
                }
            }
        }
    }
    let Some(noted) = since.pages.as_deref() else {
        index.all_checked.store(!unchecked, Ordering::Relaxed);
        return stale;
    };
    let hits = &mut scan.hits;
    hits.clear();
    for &(page, asking) in noted {
        hits.extend(index.holding(page).filter(|&i| covered[index.span_of(i)]).map(|i| (i, page, asking)));
    }
    hits.sort_unstable();
    let pages = &mut scan.pages;
    let mut at = 0;
    while at < hits.len() {
        let i = hits[at].0;
        pages.clear();
        while at < hits.len() && hits[at].0 == i {
            pages.push((hits[at].1, hits[at].2));
            at += 1;
        }
        let w = &index.copies[i];
        let took = take_dirty(w, pages, since.now, &mut runs, &mut scan.owed, &mut out);
        stale |= took.gone;
        if took.pending {
            w.checked.store(false, Ordering::Relaxed);
            unchecked = true;
        }
    }
    index.all_checked.store(!unchecked, Ordering::Relaxed);
    stale
}

/// What [`take_dirty`] came to for one copy: whether it no longer counts, and whether a dirty run of it was not queued (its pages stay untaken).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Took {
    gone: bool,
    pending: bool,
}

/// `written`: the watch's pages from `w`'s first on, at asking `now`. A copy whose written pages are all no later than its lowest taken asking is clean without its lock; one that passes that check and plans no run is counted as a slow find of nothing ([`Count::StaleSlow`]); else the runs of its dirty pages, cut to its range, are sent, and only the pages of a run `send` queued are marked taken at `now` (with its lowest taken asking). A run left for want of upload memory, or refused by a release after the scan's claim began while its object lives (a neighbour freed on a shared page), stays dirty and watched for the next scan, whose fresh claim reads it; a `Gone` run (its object left the registry) marks the copy released and an `Unreadable` one unwatches its object ([`unwatch`]: closes of write locks upload it from then on, and one that overlapped the refusal gets its upload there): either stops the copy's runs and it leaves the index, never retried. No copy leaves the index with its live object still watched. Runs under `SCAN`, the one writer of a watched copy's stamps once it joined.
fn take_dirty<S, C>(
    w: &Watched,
    written: &[(usize, u64)],
    now: u64,
    runs: &mut Vec<(usize, usize)>,
    owed: &mut Vec<std::sync::Weak<Shadow>>,
    out: &mut DirtySends<S, C>,
) -> Took
where
    S: FnMut(&Arc<Shadow>, u64, u64) -> UploadOutcome,
    C: FnMut(&Arc<Shadow>) -> UploadOutcome,
{
    let gone = Took { gone: true, pending: false };
    if !w.counts() {
        return gone;
    }
    let last = w.end.div_ceil(crate::watch::PAGE);
    let pages = &written[..written.partition_point(|&(page, _)| page < last)];
    let low = w.low.load(Ordering::Acquire);
    if pages.is_empty() || (low != 0 && pages.iter().all(|&(_, asking)| asking <= low)) {
        return Took::default();
    }
    let Some(copy) = w.copy.upgrade() else {
        return gone;
    };
    let base = w.start / crate::watch::PAGE;
    bump(Count::Takes, 1);
    runs.clear();
    plan_dirty(&copy.copied.lock().unwrap_or_else(|e| e.into_inner()), base, pages, runs);
    if runs.is_empty() {
        bump(Count::StaleSlow, 1);
        return Took::default();
    }
    bump(Count::Runs, runs.len() as u64);
    let mut took = Took::default();
    let mut kept = 0;
    for k in 0..runs.len() {
        let (first, end) = runs[k];
        let from = (first * crate::watch::PAGE).max(w.start);
        let to = (end * crate::watch::PAGE).min(w.end);
        if from < to {
            match (out.send)(&copy, (from - w.start) as u64, (to - from) as u64) {
                UploadOutcome::Queued => {
                    bump(Count::Sends, 1);
                    bump(Count::Bytes, (to - from) as u64);
                }
                UploadOutcome::NoMemory | UploadOutcome::Released => {
                    took.pending = true;
                    continue;
                }
                UploadOutcome::Gone => {
                    w.released.store(true, Ordering::Release);
                    took = gone;
                    break;
                }
                UploadOutcome::Unreadable => {
                    unwatch(w, owed, out);
                    took = gone;
                    break;
                }
            }
        }
        runs[kept] = runs[k];
        kept += 1;
    }
    runs.truncate(kept);
    let mut copied = copy.copied.lock().unwrap_or_else(|e| e.into_inner());
    let low_before = w.low.load(Ordering::Acquire);
    let mut held = false;
    for &(first, end) in runs.iter() {
        for taken in &mut copied[first - base..end - base] {
            if *taken < now {
                held |= *taken <= low_before;
                *taken = now;
            }
        }
    }
    if held {
        w.low.store(copied.iter().copied().min().unwrap_or(0), Ordering::Release);
        bump(Count::LowFull, 1);
    }
    took
}

/// The runs of `pages` (strictly increasing, each with the asking that last found it written) dirty against `copied` (asking per page from `base`, 0 never), appended to `runs`; reads `copied` only; returns the dirty page count.
fn plan_dirty(copied: &[u64], base: usize, pages: &[(usize, u64)], runs: &mut Vec<(usize, usize)>) -> usize {
    debug_assert!(pages.windows(2).all(|p| p[0].0 < p[1].0), "pages strictly increase: no judged page is read again");
    let mut dirty = 0;
    for &(page, asking) in pages {
        let Some(&taken) = page.checked_sub(base).and_then(|i| copied.get(i)) else {
            continue;
        };
        if taken == 0 || asking > taken {
            dirty += 1;
            match runs.last_mut() {
                Some(run) if run.1 == page => run.1 = page + 1,
                _ => runs.push((page, page + 1)),
            }
        }
    }
    dirty
}

/// Whether [`OWNED_SENDS`] may hold any (asked at every submission).
pub(super) static OWNED_WAITING: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Uploads of taken buffers' bytes since the start, by [`Upload`]: count
/// and bytes each, then those that found no upload buffer.
pub(crate) static OWNED_UPLOADS: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];

/// [`OWNED_SENDS`] taken for a copy's first upload ([`Upload::First`]) by [`lookup`] under the table's write lock, with the piece of upload memory cut for it (`Err` where upload memory must be made first: the caller stores nothing, lets both locks go, makes it with [`crate::staging::Want::make`] and tries again with `made`, whose unused rest it drops with no lock held). The caller then queues the upload ([`first_upload`]) and stores the copy only if it was queued, so no thread finds a copy whose first bytes did not go up, and a close's upload of it ([`object_written`], [`taken_written`], [`readback_written`]) queues behind, with later bytes. The one place the two locks nest, table then [`OWNED_SENDS`]: nothing under the latter takes the table's lock, waits for a thread holding it, or makes host memory (the cut from memory made already, the read of title memory, `crate::titleread::read_resident_tagged`, which does not wait for a change of the mapping, the watch's baseline, and the counts' own locks); its cost is the table's write lock held across this copy's first read, at a copy's first use only.
pub(super) fn first_sends(
    len: u64,
    made: &mut Option<crate::staging::Made>,
) -> Result<(std::sync::MutexGuard<'static, Sends>, crate::staging::Piece), crate::staging::Want> {
    let mut sends = OWNED_SENDS.lock().unwrap_or_else(|e| e.into_inner());
    let piece = sends.staging.cut_from(len, made)?;
    OWNED_WAITING.store(true, Ordering::Release);
    Ok((sends, piece))
}

/// The bytes of title memory under the copy `shadow` (a taken buffer's, a
/// buffer object's), now, into upload memory that goes to the copy on the
/// card ahead of the next submission's lists ([`owned_sends`];
/// `Host::small_send`). The piece is cut, the bytes read and the upload
/// queued in one section of [`OWNED_SENDS`]: a later upload holds later
/// bytes, whichever threads make them. Upload memory is made with the lock
/// let go (`crate::staging`): the submitting thread waits for this lock.
pub(super) fn owned_upload(shadow: &Arc<Shadow>, why: Upload) -> UploadOutcome {
    owned_upload_at(shadow, why, 0, shadow.len, crate::titleread::release_epoch())
}

/// [`owned_upload`] of the `len` bytes at offset `at` of the copy only, refused where its memory was released since `epoch` (`crate::titleread::release_epoch`); only `NoMemory` is counted here ([`no_upload`]).
fn owned_upload_at(shadow: &Arc<Shadow>, why: Upload, at: u64, len: u64, epoch: u64) -> UploadOutcome {
    let mut made: Option<crate::staging::Made> = None;
    loop {
        let mut sends = OWNED_SENDS.lock().unwrap_or_else(|e| e.into_inner());
        match sends.staging.cut_from(len, &mut made) {
            Ok(piece) => {
                let outcome = owned_upload_held_at(sends, piece, shadow, why, at, len, epoch);
                // (Made for another length: dropped unlocked.)
                drop(made);
                return outcome;
            }
            Err(want) => {
                drop(sends);
                drop(made.take());
                match want.make() {
                    Some(m) => made = Some(m),
                    None => {
                        no_upload(shadow);
                        return UploadOutcome::NoMemory;
                    }
                }
            }
        }
    }
}

/// No upload memory could be made for the copy `shadow`'s upload: its bytes
/// did not go up (counted; said once).
pub(super) fn no_upload(shadow: &Shadow) {
    if shadow.uploaded.is_some() {
        crate::bufobj::no_upload();
    } else if OWNED_UPLOADS[4].fetch_add(1, Ordering::Relaxed) == 0 {
        tracing::warn!(
            start = format_args!("{:#x}", shadow.start),
            len = shadow.len,
            "taken buffer: its bytes could not go up to its copy, no upload buffer"
        );
    }
}

/// A copy's first upload ([`Upload::First`]) with [`OWNED_SENDS`] held already (`sends`, from [`first_sends`], let go here) and the piece cut in that section, under the table's write lock: the copy is stored only if `Queued`. Any other outcome hands back the piece's buffer, for the caller to drop once the table is let go too.
pub(super) fn first_upload(
    mut sends: std::sync::MutexGuard<'static, Sends>,
    piece: crate::staging::Piece,
    shadow: &Arc<Shadow>,
) -> (UploadOutcome, Option<crate::staging::HostBuffer>) {
    let epoch = crate::titleread::release_epoch();
    match upload_into(&mut sends, piece, shadow, Upload::First, 0, shadow.len, epoch) {
        Ok(()) => (UploadOutcome::Queued, None),
        Err((outcome, unused)) => (outcome, Some(unused)),
    }
}

/// [`owned_upload`] with [`OWNED_SENDS`] held already (`sends`) and the piece of upload memory, of `len` bytes at least, cut in that same section, of the `len` bytes at offset `at` of the copy only (a buffer object's dirty page run). A refusal ([`upload_into`]) queues nothing: the piece goes back, dropped with the lock let go, and the copy keeps its last bytes.
fn owned_upload_held_at(
    mut sends: std::sync::MutexGuard<'static, Sends>,
    piece: crate::staging::Piece,
    shadow: &Arc<Shadow>,
    why: Upload,
    at: u64,
    len: u64,
    epoch: u64,
) -> UploadOutcome {
    let Err((outcome, unused)) = upload_into(&mut sends, piece, shadow, why, at, len, epoch) else {
        return UploadOutcome::Queued;
    };
    drop(sends);
    drop(unused);
    outcome
}

/// The read and queueing of an upload in `sends`' section: `Err` with the outcome and the piece's buffer (for the caller to drop with the lock let go), with nothing queued, where the object left the registry (`Gone`), the read was refused ([`crate::titleread::read_resident_tagged`] from `epoch`, which counts a failed one on X1; [`read_outcome`]), or the memory was released before a first upload's watch was set (`Released` while the object lives).
fn upload_into(
    sends: &mut Sends,
    piece: crate::staging::Piece,
    shadow: &Arc<Shadow>,
    why: Upload,
    at: u64,
    len: u64,
    epoch: u64,
) -> Result<(), (UploadOutcome, crate::staging::HostBuffer)> {
    use crate::titleread::{Site, read_resident_tagged};
    let from = (shadow.start + at) as usize;
    let tag = why as u8 + 1;
    // SAFETY: the upload memory's mapping, `len` bytes at least.
    let into = unsafe { std::slice::from_raw_parts_mut(piece.data, len as usize) };
    match &shadow.uploaded {
        Some(object) => {
            if object.gone() {
                return Err((UploadOutcome::Gone, sends.staging.unused(piece)));
            }
            let asked = matches!(why, Upload::First).then(|| watch_asking(shadow));
            let sent = match why {
                Upload::First => crate::bufobj::Sent::First,
                Upload::Written | Upload::Readback => crate::bufobj::Sent::Close,
                Upload::Dirty => crate::bufobj::Sent::Dirty,
            };
            // Diagnostics builds' check hashes the whole object as it is now: read beside, not from the upload memory (write-combined).
            #[cfg(feature = "diagnostics")]
            let whole = {
                let mut whole = vec![0u8; shadow.len as usize];
                let read = timed_read(why, || read_resident_tagged(epoch, shadow.start as usize, &mut whole, Site::OwnedUpload, tag));
                if let Err(outcome) = read_outcome(shadow, read) {
                    return Err((outcome, sends.staging.unused(piece)));
                }
                into.copy_from_slice(&whole[at as usize..(at + len) as usize]);
                whole
            };
            #[cfg(not(feature = "diagnostics"))]
            if let Err(outcome) = read_outcome(shadow, timed_read(why, || read_resident_tagged(epoch, from, into, Site::OwnedUpload, tag))) {
                return Err((outcome, sends.staging.unused(piece)));
            }
            if let Some(asked) = asked
                && !watch_baseline(shadow, object, asked, epoch)
            {
                let outcome = if object.gone() { UploadOutcome::Gone } else { UploadOutcome::Released };
                return Err((outcome, sends.staging.unused(piece)));
            }
            #[cfg(feature = "diagnostics")]
            crate::bufobj::sent(object, sent, len, &whole);
            #[cfg(not(feature = "diagnostics"))]
            crate::bufobj::sent(object, sent, len);
        }
        None => {
            debug_assert!(at == 0 && len == shadow.len, "only a buffer object's copy goes up in part");
            // A readback object: what goes up is what the layer left on the card, hashed beside (the upload memory is write-combined).
            if let Some(rb) = &shadow.readback {
                let mut beside = vec![0u8; len as usize];
                if let Err(outcome) = read_outcome(shadow, read_resident_tagged(epoch, from, &mut beside, Site::Readback, tag)) {
                    return Err((outcome, sends.staging.unused(piece)));
                }
                into.copy_from_slice(&beside);
                crate::copyback::readbacks::sent_up(rb, &beside);
            } else if let Err(outcome) = read_outcome(shadow, read_resident_tagged(epoch, from, into, Site::OwnedUpload, tag)) {
                return Err((outcome, sends.staging.unused(piece)));
            }
            if !matches!(why, Upload::Readback | Upload::Dirty) {
                let i = why as usize * 2;
                OWNED_UPLOADS[i].fetch_add(1, Ordering::Relaxed);
                OWNED_UPLOADS[i + 1].fetch_add(len, Ordering::Relaxed);
            }
        }
    }
    let crate::staging::Piece { buffer: upload, offset, arena, .. } = piece;
    sends.sends.push(OwnedSend { copy: shadow.clone(), upload, offset, dst_offset: at, len, arena, range: None });
    OWNED_WAITING.store(true, Ordering::Release);
    Ok(())
}

/// Whether uploads of taken buffers or buffer objects wait for a
/// submission ([`owned_sends`]); asked once at every submission, and first queues the watched buffer objects with pages written since their copies took them ([`upload_dirty`]).
pub(crate) fn owned_sends_waiting() -> bool {
    if crate::bufobj::any() {
        upload_dirty();
    }
    OWNED_WAITING.load(Ordering::Acquire)
}

/// The uploads waiting, in the order they were made, taken by submission
/// `number`: the caller copies each ahead of the submission's lists and
/// retires the upload buffers of their own once they are on the queue. The
/// arenas they were cut from are used again once that submission has
/// finished.
pub(crate) fn owned_sends(number: u64) -> Vec<OwnedSend> {
    let mut s = OWNED_SENDS.lock().unwrap_or_else(|e| e.into_inner());
    OWNED_WAITING.store(false, Ordering::Release);
    let sends = std::mem::take(&mut s.sends);
    for send in &sends {
        s.staging.taken(send.arena, number);
    }
    sends
}

/// What [`DIRTY`] counts, in its order.
#[derive(Clone, Copy)]
enum Count {
    Scans,
    Spans,
    Takes,
    Runs,
    Sends,
    Bytes,
    ReadUs,
    LowFull,
    StaleSlow,
}

/// The dirty-upload scans' cost since the frame line last said it, by [`Count`]: scans that found a watched copy, spans a scan had to answer, copies it took the lock of, dirty runs planned, runs queued and their bytes, microseconds of the title-memory reads of dirty runs (refused ones too; not the wait for upload memory), full recomputes of a copy's lowest asking, and live copies that passed the lock-free check yet planned no run.
static DIRTY: [AtomicU64; 9] = [const { AtomicU64::new(0) }; 9];

#[cfg(test)]
thread_local! {
    static MINE: [std::cell::Cell<u64>; 9] = const { [const { std::cell::Cell::new(0) }; 9] };
}

fn bump(count: Count, n: u64) {
    DIRTY[count as usize].fetch_add(n, Ordering::Relaxed);
    #[cfg(test)]
    MINE.with(|m| m[count as usize].set(m[count as usize].get() + n));
}

/// For the frame line: the dirty-upload cost per frame, counters taken.
pub(crate) fn dirty_cost_line(frames: f64) {
    let c: [u64; 9] = std::array::from_fn(|i| DIRTY[i].swap(0, Ordering::Relaxed));
    tracing::info!("{}", format_dirty_cost(&c, frames));
}

fn format_dirty_cost(c: &[u64; 9], frames: f64) -> String {
    let n = |count: Count| c[count as usize] as f64 / frames;
    format!(
        "bufobj_dirty: per frame scans={:.2} spans={:.2} takes={:.2} runs={:.2} sends={:.2} mb={:.3} read_us={:.1} low_full={:.2} stale_slow={:.2}",
        n(Count::Scans),
        n(Count::Spans),
        n(Count::Takes),
        n(Count::Runs),
        n(Count::Sends),
        n(Count::Bytes) / 1e6,
        n(Count::ReadUs),
        n(Count::LowFull),
        n(Count::StaleSlow),
    )
}

#[cfg(test)]
mod dirty_tests {
    use super::*;
    use crate::watch::PAGE;
    use vesuvite_gpu_abi::BufferId;
    use std::cell::RefCell;

    fn copy(start: u64, len: u64) -> (Arc<Shadow>, Arc<crate::bufobj::Object>) {
        let object = crate::bufobj::Object::new(start as usize, len as usize, 0, 0, crate::bufobj::Heap::WcHeap, true, false);
        let mut shadow = Shadow::new(BufferId::from_parts(0x7300, 1), std::ptr::null_mut(), 0, start, len);
        shadow.owned = true;
        shadow.uploaded = Some(object.clone());
        (Arc::new(shadow), object)
    }

    fn watched(shadow: &Arc<Shadow>, object: &Arc<crate::bufobj::Object>, taken: u64) -> Arc<Watched> {
        object.set_watched(true);
        shadow.copied.lock().unwrap().fill(taken);
        let (start, end) = (shadow.start as usize, (shadow.start + shadow.len) as usize);
        Arc::new(Watched::new(shadow, object, start, end, taken))
    }

    type Sent = Vec<(u64, u64, u64)>;

    fn fresh_scan() -> Scan {
        Scan { mark: 0, sweep: 0, covered: Vec::new(), hits: Vec::new(), pages: Vec::new(), owed: Vec::new() }
    }

    /// One scan with the journal's notings since the last (`None`: not kept) at ahead asking `now`, and which spans the ahead asking holds.
    fn scan_since(
        index: &WatchIndex,
        pages: Option<Vec<(usize, u64)>>,
        now: u64,
        covered: Vec<bool>,
        asked: impl Fn(usize, usize) -> Answer,
        writes: impl Fn(usize, usize) -> Answer,
    ) -> (Sent, bool) {
        scan_queuing(index, pages, now, covered, asked, writes, UploadOutcome::Queued).0
    }

    /// [`scan_since`] whose sends all come to `outcome`: the runs queued (only for `Queued`), whether a copy was found gone, and every run `send` was given.
    fn scan_queuing(
        index: &WatchIndex,
        pages: Option<Vec<(usize, u64)>>,
        now: u64,
        covered: Vec<bool>,
        asked: impl Fn(usize, usize) -> Answer,
        writes: impl Fn(usize, usize) -> Answer,
        outcome: UploadOutcome,
    ) -> ((Sent, bool), Sent) {
        let (sent, tried) = (RefCell::new(Vec::new()), RefCell::new(Vec::new()));
        let since = crate::watch::Since { end: 0, now, pages };
        let mut scan = Scan { covered, ..fresh_scan() };
        let send = |c: &Arc<Shadow>, at, len| {
            tried.borrow_mut().push((c.start, at, len));
            if outcome == UploadOutcome::Queued {
                sent.borrow_mut().push((c.start, at, len));
            }
            outcome
        };
        let stale = send_dirty(index, &since, &mut scan, asked, writes, sends(send));
        ((sent.into_inner(), stale), tried.into_inner())
    }

    /// Dirty runs to `send`; no close is delegated on these objects, so none is owed.
    fn sends<S>(send: S) -> DirtySends<S, impl FnMut(&Arc<Shadow>) -> UploadOutcome> {
        let close = |_: &Arc<Shadow>| -> UploadOutcome { panic!("no close overlapped an unwatching") };
        DirtySends { send, close }
    }

    fn scan(index: &WatchIndex, asked: impl Fn(usize, usize) -> Answer, writes: impl Fn(usize, usize) -> Answer) -> (Sent, bool) {
        scan_since(index, None, 0, vec![true; index.spans.len()], asked, writes)
    }

    fn no_asks(_: usize, _: usize) -> Answer {
        panic!("a span whose copies were all checked needs only the pages noted since")
    }

    fn checked(index: &WatchIndex) -> usize {
        index.copies.iter().filter(|w| w.checked.load(Ordering::Relaxed)).count()
    }

    #[test]
    fn three_thousand_copies_cost_only_the_pages_noted_written_since_the_last_scan() {
        let mut held = Vec::new();
        let mut copies = Vec::new();
        for i in 0..3000usize {
            let start = (i * 3 * PAGE + (i % 7) * 0x100) as u64;
            let len = match i {
                _ if i % 500 == 0 => 40 * PAGE,
                _ if i % 10 == 9 => PAGE,
                _ => 3 * PAGE + 0x300,
            } as u64;
            let (shadow, object) = copy(start, len);
            copies.push(watched(&shadow, &object, 10));
            held.push((shadow, object));
        }
        let index = WatchIndex::new(copies);
        let spans = index.spans.len();
        let (sent, stale) = scan(&index, |_, _| Some((11, Vec::new())), no_writes);
        assert!(sent.is_empty() && !stale && checked(&index) == 3000, "the first scan checks every copy whole");

        let (sent, stale) = scan_since(&index, Some(Vec::new()), 12, vec![true; spans], no_asks, no_writes);
        assert!(sent.is_empty() && !stale, "a clean submission asks, locks and sends nothing");
        assert!(held.iter().all(|(s, _)| s.copied.lock().unwrap().iter().all(|&t| t == 10)));

        assert!(spans > 250 && spans < 3000, "copies chain into spans: {spans}");
        let page = 1500 * 3 + 6;
        let (sent, _) = scan_since(&index, Some(vec![(page, 13)]), 13, vec![true; spans], no_asks, no_writes);
        let holders: Vec<(u64, u64)> = held
            .iter()
            .map(|(s, _)| (s.start, s.len))
            .filter(|&(start, len)| (start as usize) / PAGE <= page && ((start + len) as usize).div_ceil(PAGE) > page)
            .collect();
        assert!(holders.len() >= 3, "the page lies in the big copy from far before it and in its neighbours: {holders:?}");
        let mut got = sent.clone();
        got.sort_unstable();
        let want: Vec<(u64, u64, u64)> = holders
            .iter()
            .map(|&(start, len)| {
                let from = (page * PAGE).max(start as usize) as u64;
                let to = ((page + 1) * PAGE).min((start + len) as usize) as u64;
                (start, from - start, to - from)
            })
            .collect();
        assert_eq!(got, want, "every copy holding the page sends that page alone, the big one from far before it too");

        let (sent, _) = scan_since(&index, Some(vec![(page, 13)]), 14, vec![true; spans], no_asks, no_writes);
        assert!(sent.is_empty(), "a page noted again at the asking the copies took it at is clean");
    }

    #[test]
    fn a_copy_joined_since_the_last_scan_is_checked_whole_and_only_its_span_asked() {
        let (a, ao) = copy(0, PAGE as u64);
        let (b, bo) = copy((10 * PAGE) as u64, PAGE as u64);
        let wa = watched(&a, &ao, 5);
        wa.checked.store(true, Ordering::Relaxed);
        let index = WatchIndex::new(vec![wa, watched(&b, &bo, 5)]);
        let asks = RefCell::new(Vec::new());
        let (sent, _) = scan_since(
            &index,
            Some(Vec::new()),
            9,
            vec![true, true],
            |s, e| {
                asks.borrow_mut().push((s, e));
                Some((9, vec![(10, 7)]))
            },
            no_writes,
        );
        assert_eq!(asks.into_inner(), [(10 * PAGE, 11 * PAGE)], "a write before the scan the new copy missed is found");
        assert_eq!(sent, [((10 * PAGE) as u64, 0, PAGE as u64)]);
        assert_eq!(checked(&index), 2);
        let (sent, _) = scan_since(&index, Some(vec![(0, 9)]), 9, vec![true, true], no_asks, no_writes);
        assert_eq!(sent, [(0, 0, PAGE as u64)], "from then on the notings since are enough");
    }

    #[test]
    fn a_span_the_ahead_asking_does_not_hold_asks_its_copies_even_with_notings() {
        let (a, ao) = copy(0, PAGE as u64);
        let (b, bo) = copy((10 * PAGE) as u64, PAGE as u64);
        let index = WatchIndex::new(vec![watched(&a, &ao, 5), watched(&b, &bo, 5)]);
        for w in &index.copies {
            w.checked.store(true, Ordering::Relaxed);
        }
        let asked = RefCell::new(Vec::new());
        let (sent, _) = scan_since(
            &index,
            Some(vec![(0, 7), (10, 7)]),
            7,
            vec![false, true],
            no_asks,
            |s, e| {
                asked.borrow_mut().push((s, e));
                Some((8, vec![(0, 8)]))
            },
        );
        assert_eq!(asked.into_inner(), [(0, PAGE)], "the uncovered span's copy asks its own");
        assert_eq!(sent, [(0, 0, PAGE as u64), ((10 * PAGE) as u64, 0, PAGE as u64)]);
    }

    #[test]
    fn copies_holding_a_page_are_found_past_small_ones_ending_before_it() {
        let (big, bo) = copy(0, (100 * PAGE) as u64);
        let mut held = vec![(big.clone(), bo.clone())];
        let mut copies = vec![watched(&big, &bo, 1)];
        for i in 1..50usize {
            let (s, o) = copy((i * PAGE) as u64, 0x100);
            copies.push(watched(&s, &o, 1));
            held.push((s, o));
        }
        let index = WatchIndex::new(copies);
        let found: Vec<usize> = index.holding(60).collect();
        assert_eq!(found, [0], "only the big copy holds page 60");
        let found: Vec<usize> = index.holding(7).map(|i| index.copies[i].start / PAGE).collect();
        assert_eq!(found, [0, 7]);
        assert_eq!(index.holding(100).count(), 0);
    }

    fn no_writes(_: usize, _: usize) -> Answer {
        panic!("a span the ahead asking holds asks nothing per copy")
    }

    #[test]
    fn only_a_page_written_after_the_copy_took_it_sends_its_run() {
        let start = (7 * PAGE) as u64;
        let (shadow, object) = copy(start, (3 * PAGE) as u64);
        let index = WatchIndex::new(vec![watched(&shadow, &object, 10)]);
        let answer = |written: Vec<(usize, u64)>| move |_: usize, _: usize| Some((12, written.clone()));

        let (sent, _) = scan(&index, answer(vec![(7, 10), (8, 9), (9, 3)]), no_writes);
        assert!(sent.is_empty(), "pages found written no later than the copy took them stay as they are");

        let (sent, stale) = scan(&index, answer(vec![(7, 10), (8, 11)]), no_writes);
        assert_eq!(sent, [(start, PAGE as u64, PAGE as u64)], "only the dirty page goes up, at its offset");
        assert!(!stale);
        assert_eq!(*shadow.copied.lock().unwrap(), vec![10, 12, 10], "only the dirty page is marked taken");
        assert_eq!(index.copies[0].low.load(Ordering::Relaxed), 10);

        let (sent, _) = scan(&index, answer(vec![(8, 11)]), no_writes);
        assert!(sent.is_empty(), "a page already taken is not sent again");
    }

    #[test]
    fn one_answer_per_span_finds_the_dirty_copy_and_leaves_the_clean_ones_alone() {
        let (a, ao) = copy((2 * PAGE) as u64, (2 * PAGE) as u64);
        let (b, bo) = copy((4 * PAGE + 0x100) as u64, (3 * PAGE) as u64 - 0x200);
        let (c, co) = copy((20 * PAGE) as u64, PAGE as u64);
        let index = WatchIndex::new(vec![watched(&c, &co, 10), watched(&b, &bo, 10), watched(&a, &ao, 10)]);
        let spans: Vec<(usize, usize, usize, usize)> = index.spans.iter().map(|s| (s.start, s.end, s.from, s.to)).collect();
        assert_eq!(
            spans,
            [(2 * PAGE, 7 * PAGE - 0x100, 0, 2), (20 * PAGE, 21 * PAGE, 2, 3)],
            "copies meeting at a page are one span"
        );
        let asks = RefCell::new(Vec::new());
        let written = vec![(2, 9), (3, 10), (5, 20), (6, 21), (20, 4)];
        let (sent, stale) = scan(
            &index,
            |s, e| {
                asks.borrow_mut().push((s, e));
                Some((30, written.clone()))
            },
            no_writes,
        );
        assert_eq!(asks.into_inner().len(), 2, "one answer per span, none per copy");
        let b_start = b.start;
        assert_eq!(sent, [(b_start, (5 * PAGE) as u64 - b_start, (7 * PAGE - 0x100) as u64 - (5 * PAGE) as u64)]);
        assert!(!stale);
        assert_eq!(*a.copied.lock().unwrap(), vec![10, 10], "clean copies are not marked");
        assert_eq!(*c.copied.lock().unwrap(), vec![10]);
        assert_eq!(*b.copied.lock().unwrap(), vec![10, 30, 30]);
        assert_eq!(index.copies[1].low.load(Ordering::Relaxed), 10);
    }

    #[test]
    fn a_dirty_first_page_of_an_unaligned_copy_starts_at_offset_zero() {
        let start = (3 * PAGE + 0x80) as u64;
        let (shadow, object) = copy(start, (2 * PAGE) as u64);
        let index = WatchIndex::new(vec![watched(&shadow, &object, 5)]);
        let (sent, _) = scan(&index, |_, _| Some((9, vec![(3, 6), (4, 6), (5, 6)])), no_writes);
        assert_eq!(sent, [(start, 0, (2 * PAGE) as u64)], "a run over every page is the whole copy");
        assert_eq!(index.copies[0].low.load(Ordering::Relaxed), 9);
    }

    #[test]
    fn a_span_the_ahead_asking_does_not_hold_asks_each_copy() {
        let (a, ao) = copy(0, PAGE as u64);
        let (b, bo) = copy(PAGE as u64, PAGE as u64);
        let index = WatchIndex::new(vec![watched(&a, &ao, 4), watched(&b, &bo, 4)]);
        let asked = RefCell::new(Vec::new());
        let (sent, stale) = scan(
            &index,
            |_, _| None,
            |s, e| {
                asked.borrow_mut().push((s, e));
                (s == PAGE).then(|| (8, vec![(1, 6)]))
            },
        );
        assert_eq!(asked.into_inner(), [(0, PAGE), (PAGE, 2 * PAGE)]);
        assert_eq!(sent, [(PAGE as u64, 0, PAGE as u64)]);
        assert!(stale && !ao.watched(), "the copy the watch no longer answers for goes back to the closes");
        assert!(bo.watched());
    }

    #[test]
    fn a_gone_copy_or_one_out_of_the_class_sends_nothing_and_leaves_the_index() {
        let (a, ao) = copy(0, PAGE as u64);
        let (b, bo) = copy((4 * PAGE) as u64, PAGE as u64);
        let wa = watched(&a, &ao, 1);
        let index = WatchIndex::new(vec![wa.clone(), watched(&b, &bo, 1)]);
        drop(a);
        bo.leave(crate::bufobj::Leave::ReadLock);
        let (sent, stale) = scan(&index, |_, _| Some((5, vec![(0, 3), (4, 3)])), no_writes);
        assert!(sent.is_empty() && stale);
        assert!(!wa.counts());
    }

    fn made_nothing(_: bool, _: u64) {}

    const NO_SENDS: Sends = Sends { sends: Vec::new(), staging: crate::staging::Staging::new("test upload", made_nothing) };

    /// A piece of `len` bytes never cut before (0xA5 throughout) from `sends`' arena, made first as arena `id`.
    fn cut(sends: &mut Sends, id: u32, len: u64) -> crate::staging::Piece {
        if let Ok(piece) = sends.staging.cut(len) {
            return piece;
        }
        let data = Box::leak(vec![0xA5u8; crate::staging::TEST_ARENA as usize].into_boxed_slice()).as_mut_ptr();
        sends.staging.cut_with(len, crate::staging::test_arena(id, data)).ok().unwrap()
    }

    fn piece_bytes(piece: &crate::staging::Piece, len: u64) -> Vec<u8> {
        // SAFETY: the test arena's leaked mapping, `len` bytes at least from the piece.
        unsafe { std::slice::from_raw_parts(piece.data, len as usize) }.to_vec()
    }

    fn unreadable_owned_untracked() -> u64 {
        vesuvite_core::faults::snapshot()
            .iter()
            .filter(|r| (r.subsystem, r.name) == ("gpu.upload", "unreadable_owned_untracked"))
            .map(|r| r.count)
            .sum()
    }

    #[test]
    fn unreadable_owned_upload_queues_nothing_and_returns_its_piece() {
        let _gate = crate::titleread::UNREADABLE_OWNED_TEST_GATE.lock().unwrap_or_else(|e| e.into_inner());
        static SENDS: Mutex<Sends> = Mutex::new(NO_SENDS);
        let faults = unreadable_owned_untracked();
        let no_upload = OWNED_UPLOADS[4].load(Ordering::Relaxed);
        let mut taken = Shadow::new(BufferId::from_parts(0x7401, 1), std::ptr::null_mut(), 0, 0x100, 64);
        taken.owned = true;
        let taken = Arc::new(taken);
        let (object_copy, object) = copy(0x100, (2 * PAGE) as u64);
        object_copy.copied.lock().unwrap().fill(5);
        let cases = [(&taken, Upload::First, 0, 64), (&object_copy, Upload::Written, 0, 2 * PAGE as u64), (&object_copy, Upload::Dirty, 0, PAGE as u64)];
        for (i, (shadow, why, at, len)) in cases.into_iter().enumerate() {
            let mut sends = SENDS.lock().unwrap();
            let piece = cut(&mut sends, 0x7410, len);
            let (data, before) = (piece.data, piece_bytes(&piece, len));
            assert_eq!(sends.staging.waiting(), 1);
            let outcome = owned_upload_held_at(sends, piece, shadow, why, at, len, crate::titleread::release_epoch());
            assert_eq!(outcome, UploadOutcome::Unreadable, "case {i}");
            let sends = SENDS.lock().unwrap();
            assert!(sends.sends.is_empty(), "case {i}: a refused read queues nothing");
            assert_eq!(sends.staging.waiting(), 0, "case {i}: the piece went back to its arena");
            // SAFETY: the test arena's leaked mapping.
            assert_eq!(unsafe { std::slice::from_raw_parts(data, len as usize) }, before.as_slice(), "case {i}: no zeros written");
        }
        assert_eq!(unreadable_owned_untracked(), faults + 3, "each refused read of untracked memory is one X1 fault");
        assert_eq!(OWNED_UPLOADS[4].load(Ordering::Relaxed), no_upload, "an unreadable read is not also a missing upload buffer");
        assert!(!object.watched(), "no watch baseline from a refused read");
        assert!(WATCHED.lock().unwrap().joined.iter().all(|w| !Arc::ptr_eq(&w.object, &object)));
        assert_eq!(*object_copy.copied.lock().unwrap(), vec![5, 5, 5], "a refused upload touches no stamps: a scan commits them only once queued");
    }

    #[test]
    fn a_dirty_run_not_queued_leaves_its_stamps_and_a_quiet_scan_sends_it() {
        let start = (7 * PAGE) as u64;
        let (shadow, object) = copy(start, (3 * PAGE) as u64);
        let index = WatchIndex::new(vec![watched(&shadow, &object, 10)]);
        index.copies[0].checked.store(true, Ordering::Relaxed);
        index.all_checked.store(true, Ordering::Relaxed);
        let ((sent, stale), _) = scan_queuing(&index, Some(vec![(8, 11)]), 11, vec![true], no_asks, no_writes, UploadOutcome::NoMemory);
        assert!(sent.is_empty() && !stale);
        assert_eq!(*shadow.copied.lock().unwrap(), vec![10, 10, 10], "no page is taken by a run that was not queued");
        assert_eq!(index.copies[0].low.load(Ordering::Relaxed), 10, "the fast path still sees the write");
        assert!(!index.copies[0].checked.load(Ordering::Relaxed) && !index.all_checked.load(Ordering::Relaxed));

        let (sent, _) = scan_since(&index, Some(Vec::new()), 12, vec![true], |_, _| Some((12, vec![(8, 11)])), no_writes);
        assert_eq!(sent, [(start, PAGE as u64, PAGE as u64)], "a scan with nothing noted since asks the span whole and sends the run");
        assert_eq!(*shadow.copied.lock().unwrap(), vec![10, 12, 10]);
        assert!(index.copies[0].checked.load(Ordering::Relaxed) && index.all_checked.load(Ordering::Relaxed));
        let (sent, _) = scan_since(&index, Some(Vec::new()), 13, vec![true], no_asks, no_writes);
        assert!(sent.is_empty(), "once queued, a quiet scan asks nothing");

        let ((sent, _), _) = scan_queuing(&index, None, 0, vec![true], |_, _| Some((14, vec![(9, 13)])), no_writes, UploadOutcome::NoMemory);
        assert!(sent.is_empty());
        assert_eq!(*shadow.copied.lock().unwrap(), vec![10, 12, 10], "a refused run on the whole asking is not taken either");
        assert!(!index.copies[0].checked.load(Ordering::Relaxed));
    }

    #[test]
    fn a_release_after_the_claim_began_queues_no_first_or_dirty_upload() {
        static SENDS: Mutex<Sends> = Mutex::new(NO_SENDS);
        let title: Vec<u8> = vec![0x3C; 2 * PAGE];
        let start = title.as_ptr() as u64;
        let mut taken = Shadow::new(BufferId::from_parts(0x7431, 1), std::ptr::null_mut(), 0, start, title.len() as u64);
        taken.owned = true;
        let taken = Arc::new(taken);
        let (object_copy, _object) = copy(start, title.len() as u64);
        object_copy.copied.lock().unwrap().fill(4);
        let cases = [(&taken, Upload::First, 0, title.len() as u64), (&object_copy, Upload::Dirty, PAGE as u64, PAGE as u64)];
        for (i, (shadow, why, at, len)) in cases.into_iter().enumerate() {
            let epoch = crate::titleread::release_epoch();
            let mut sends = SENDS.lock().unwrap();
            let piece = cut(&mut sends, 0x7430, len);
            assert_eq!(owned_upload_held_at(sends, piece, shadow, why, at, len, epoch), UploadOutcome::Queued, "case {i}: nothing released yet");
            let mut sends = SENDS.lock().unwrap();
            let send = sends.sends.pop().expect("queued");
            sends.staging.taken(send.arena, 1);
            drop(sends);
            let epoch = crate::titleread::release_epoch();
            released_range(start as usize, start as usize + title.len());
            let mut sends = SENDS.lock().unwrap();
            let piece = cut(&mut sends, 0x7430, len);
            assert_eq!(owned_upload_held_at(sends, piece, shadow, why, at, len, epoch), UploadOutcome::Released, "case {i}: live, so retryable");
            let sends = SENDS.lock().unwrap();
            assert!(sends.sends.is_empty(), "case {i}: released since the claim began: nothing queued");
            assert_eq!(sends.staging.waiting(), 0, "case {i}: the piece went back");
        }
        assert!(object_copy.copied.lock().unwrap().iter().all(|&t| t == 4), "no stamps moved by an upload: a scan commits them");
    }

    #[test]
    fn a_release_between_the_first_read_and_the_watch_baseline_registers_nothing() {
        let (shadow, object) = copy(0x7E10_0000_0000, (2 * PAGE) as u64);
        shadow.copied.lock().unwrap().fill(3);
        let epoch = crate::titleread::release_epoch();
        released_range(0x7E10_0000_0000 + PAGE, 0x7E10_0000_0000 + PAGE + 1);
        assert!(!watch_baseline(&shadow, &object, Some(20), epoch), "released after the read began");
        assert!(!object.watched());
        assert!(WATCHED.lock().unwrap().joined.iter().all(|w| !Arc::ptr_eq(&w.object, &object)), "no watched copy joins");
        assert_eq!(*shadow.copied.lock().unwrap(), vec![3, 3], "no baseline stored");
        assert!(watch_baseline(&shadow, &object, Some(21), crate::titleread::release_epoch()));
        assert!(object.watched());
        assert_eq!(*shadow.copied.lock().unwrap(), vec![21, 21]);
        released_range(0x7E10_0000_0000, 0x7E10_0000_0000 + 2 * PAGE);
        assert!(WATCHED.lock().unwrap().joined.iter().all(|w| !Arc::ptr_eq(&w.object, &object)), "a later release finds the joined copy");
        assert!(!object.watched(), "dropped from the watch: closes of write locks upload it if it lives on");
    }

    #[test]
    fn released_range_drops_watched_dirty_copies() {
        let (b, bo) = copy((50 * PAGE) as u64, PAGE as u64);
        let (c, co) = copy((60 * PAGE) as u64, PAGE as u64);
        let (d, dob) = copy((50 * PAGE + 0x100) as u64, 0x100);
        let (e, eo) = copy((70 * PAGE) as u64, PAGE as u64);
        let index = Arc::new(WatchIndex::new(vec![watched(&b, &bo, 10), watched(&c, &co, 10)]));
        let mut set = WatchSet { joined: vec![watched(&d, &dob, 10), watched(&e, &eo, 10)], index: Some(index.clone()), stale: false };
        set.release(50 * PAGE, 51 * PAGE);
        assert!(set.stale, "the index is made again");
        assert!(set.joined.iter().all(|w| !w.meets(50 * PAGE, 51 * PAGE)) && set.joined.len() == 1);
        assert!(index.copies.iter().filter(|w| w.meets(50 * PAGE, 51 * PAGE)).all(|w| !w.counts()));
        assert!(!bo.watched() && !dob.watched(), "a copy leaving the watch never leaves its object watched");
        assert!(co.watched() && eo.watched());
        let (sent, stale) = scan(&index, |_, _| Some((30, vec![(50, 20), (60, 20)])), no_writes);
        assert_eq!(sent, [((60 * PAGE) as u64, 0, PAGE as u64)], "only the copy outside the released range sends");
        assert!(stale);
        assert_eq!(*b.copied.lock().unwrap(), vec![10], "the released copy is not marked taken");

        let (g, go) = copy(0x7E00_0000_0000, PAGE as u64);
        WATCHED.lock().unwrap().joined.push(watched(&g, &go, 10));
        released_range(0x7E00_0000_0000, 0x7E00_0000_0000 + PAGE);
        assert!(WATCHED.lock().unwrap().joined.iter().all(|w| !w.meets(0x7E00_0000_0000, 0x7E00_0000_0000 + PAGE)));
    }

    #[test]
    fn owned_sends_queued_before_release_keep_their_bytes() {
        static SENDS: Mutex<Sends> = Mutex::new(NO_SENDS);
        let title: Vec<u8> = (0..256u32).map(|i| (i % 251) as u8 + 1).collect();
        let start = title.as_ptr() as u64;
        let mut shadow = Shadow::new(BufferId::from_parts(0x7420, 1), std::ptr::null_mut(), 0, start, title.len() as u64);
        shadow.owned = true;
        let shadow = Arc::new(shadow);
        let mut sends = SENDS.lock().unwrap();
        let piece = cut(&mut sends, 0x7421, title.len() as u64);
        let data = piece.data;
        let outcome = owned_upload_held_at(sends, piece, &shadow, Upload::Written, 0, title.len() as u64, crate::titleread::release_epoch());
        assert_eq!(outcome, UploadOutcome::Queued);
        released_range(start as usize, start as usize + title.len());
        let sends = SENDS.lock().unwrap();
        assert_eq!(sends.sends.len(), 1, "the queued upload survives the release");
        let send = &sends.sends[0];
        assert!(Arc::ptr_eq(&send.copy, &shadow));
        assert_eq!((send.dst_offset, send.len), (0, title.len() as u64));
        // SAFETY: the test arena's leaked mapping.
        assert_eq!(unsafe { std::slice::from_raw_parts(data, title.len()) }, title.as_slice(), "its bytes were read while committed");
        assert_eq!(sends.staging.waiting(), 1, "it waits for its submission");
    }

    /// One watched copy of pages 7..10 taken at 10, checked whole, its index found all checked.
    fn checked_copy() -> (Arc<Shadow>, Arc<crate::bufobj::Object>, WatchIndex) {
        let (shadow, object) = copy((7 * PAGE) as u64, (3 * PAGE) as u64);
        let index = WatchIndex::new(vec![watched(&shadow, &object, 10)]);
        index.copies[0].checked.store(true, Ordering::Relaxed);
        index.all_checked.store(true, Ordering::Relaxed);
        (shadow, object, index)
    }

    #[test]
    fn an_unreadable_dirty_run_unwatches_its_copy_and_is_never_retried() {
        let (shadow, object, index) = checked_copy();
        let ((sent, stale), tried) =
            scan_queuing(&index, Some(vec![(8, 11)]), 11, vec![true], no_asks, no_writes, UploadOutcome::Unreadable);
        assert_eq!(tried, [(shadow.start, PAGE as u64, PAGE as u64)]);
        assert!(sent.is_empty() && stale, "the copy leaves the index");
        assert!(!object.watched() && !index.copies[0].counts(), "unwatched: closes of write locks upload it from then on");
        assert!(index.copies[0].checked.load(Ordering::Relaxed) && index.all_checked.load(Ordering::Relaxed), "not left pending");
        assert_eq!(*shadow.copied.lock().unwrap(), vec![10, 10, 10], "no page taken");
        let (_, tried) = scan_queuing(&index, None, 0, vec![true], |_, _| Some((12, vec![(8, 11)])), no_writes, UploadOutcome::Queued);
        assert!(tried.is_empty(), "never retried, not even on a whole asking");
    }

    #[test]
    fn only_no_memory_or_a_release_keeps_a_dirty_run_pending() {
        use UploadOutcome::{Gone, NoMemory, Queued, Released, Unreadable};
        for outcome in [Queued, NoMemory, Released, Gone, Unreadable] {
            let (_shadow, object, index) = checked_copy();
            let ((_, stale), tried) = scan_queuing(&index, Some(vec![(8, 11)]), 11, vec![true], no_asks, no_writes, outcome);
            assert_eq!(tried.len(), 1, "{outcome:?}");
            let pending = matches!(outcome, NoMemory | Released);
            assert_eq!(!index.copies[0].checked.load(Ordering::Relaxed), pending, "{outcome:?}");
            assert_eq!(stale, matches!(outcome, Gone | Unreadable), "{outcome:?}");
            assert_eq!(index.copies[0].released.load(Ordering::Relaxed), outcome == Gone, "{outcome:?}");
            assert_eq!(object.watched(), outcome != Unreadable, "{outcome:?}");
            let (_, again) = scan_queuing(&index, None, 0, vec![true], |_, _| Some((12, vec![(8, 11)])), no_writes, Queued);
            assert_eq!(again.len(), usize::from(pending), "{outcome:?}: only a run left for want of upload memory or by a release is sent again");
        }
    }

    #[test]
    fn a_gone_object_stops_counting_while_its_copy_lives() {
        static SENDS: Mutex<Sends> = Mutex::new(NO_SENDS);
        let title: Vec<u8> = vec![0x3C; 2 * PAGE];
        let start = title.as_ptr() as u64;
        let (shadow, object) = copy(start, title.len() as u64);
        let w = watched(&shadow, &object, 3);
        let index = WatchIndex::new(vec![w.clone()]);
        assert!(w.counts());
        object.mark_gone();
        assert!(w.copy.strong_count() > 0 && !w.counts(), "its copy lives on (a retire queue's, a view's), yet it no longer counts");
        let first = start as usize / PAGE;
        let ((sent, stale), tried) =
            scan_queuing(&index, None, 0, vec![true], |_, _| Some((9, vec![(first, 5), (first + 1, 5)])), no_writes, UploadOutcome::Queued);
        assert!(sent.is_empty() && tried.is_empty() && stale, "a scan sends nothing and remakes the index");

        let mut sends = SENDS.lock().unwrap();
        let piece = cut(&mut sends, 0x7440, PAGE as u64);
        let (data, before) = (piece.data, piece_bytes(&piece, PAGE as u64));
        let outcome = owned_upload_held_at(sends, piece, &shadow, Upload::Dirty, 0, PAGE as u64, crate::titleread::release_epoch());
        assert_eq!(outcome, UploadOutcome::Gone);
        let sends = SENDS.lock().unwrap();
        assert!(sends.sends.is_empty() && sends.staging.waiting() == 0, "nothing queued, the piece went back");
        // SAFETY: the test arena's leaked mapping.
        assert_eq!(unsafe { std::slice::from_raw_parts(data, PAGE) }, before.as_slice(), "title memory was not read");
    }

    #[test]
    fn a_refused_first_upload_queues_nothing_and_hands_back_its_buffer() {
        static SENDS: Mutex<Sends> = Mutex::new(NO_SENDS);
        let title: Vec<u8> = vec![0x5A; PAGE];
        let len = title.len() as u64;
        let (shadow, object) = copy(title.as_ptr() as u64, len);
        object.mark_gone();
        let mut sends = SENDS.lock().unwrap();
        let piece = cut(&mut sends, 0x7450, len);
        let (data, before) = (piece.data, piece_bytes(&piece, len));
        let (outcome, unused) = first_upload(sends, piece, &shadow);
        assert_eq!(outcome, UploadOutcome::Gone);
        assert!(unused.is_some(), "the buffer comes back, for the caller to drop once the table is let go");
        drop(unused);
        let sends = SENDS.lock().unwrap();
        assert!(sends.sends.is_empty() && sends.staging.waiting() == 0, "nothing queued, the piece went back");
        drop(sends);
        // SAFETY: the test arena's leaked mapping.
        assert_eq!(unsafe { std::slice::from_raw_parts(data, PAGE) }, before.as_slice(), "title memory was not read");
        assert!(!object.watched(), "no watch baseline");
        assert!(WATCHED.lock().unwrap().joined.iter().all(|w| !Arc::ptr_eq(&w.object, &object)));

        let mut taken = Shadow::new(BufferId::from_parts(0x7451, 1), std::ptr::null_mut(), 0, title.as_ptr() as u64, len);
        taken.owned = true;
        let taken = Arc::new(taken);
        let mut sends = SENDS.lock().unwrap();
        let piece = cut(&mut sends, 0x7450, len);
        let data = piece.data;
        let (outcome, unused) = first_upload(sends, piece, &taken);
        assert_eq!(outcome, UploadOutcome::Queued);
        assert!(unused.is_none(), "a queued first upload keeps its buffer");
        let mut sends = SENDS.lock().unwrap();
        let send = sends.sends.pop().expect("queued");
        sends.staging.taken(send.arena, 1);
        assert!(Arc::ptr_eq(&send.copy, &taken));
        // SAFETY: the test arena's leaked mapping.
        assert_eq!(unsafe { std::slice::from_raw_parts(data, PAGE) }, title.as_slice());
    }

    #[test]
    fn freeing_a_shared_page_neighbor_preserves_dirty_and_close_uploads_for_live_buffer() {
        use crate::titleread::Readout;
        static SENDS: Mutex<Sends> = Mutex::new(NO_SENDS);
        let title: Vec<u8> = vec![0x6B; 3 * PAGE];
        let page = (title.as_ptr() as usize).next_multiple_of(PAGE);
        let (live, object) = copy(page as u64, 0x100);
        let index = WatchIndex::new(vec![watched(&live, &object, 10)]);
        let written = |_: usize, _: usize| Some((11, vec![(page / PAGE, 11)]));
        let dirty = |epoch: u64| {
            move |c: &Arc<Shadow>, at: u64, len: u64| {
                let mut sends = SENDS.lock().unwrap();
                let piece = cut(&mut sends, 0x7460, len);
                owned_upload_held_at(sends, piece, c, Upload::Dirty, at, len, epoch)
            }
        };
        let before = crate::titleread::release_epoch();
        released_range(page + 0x800, page + 0x900);

        let mut scan = fresh_scan();
        scan.covered = vec![true];
        let since = crate::watch::Since { end: 0, now: 0, pages: None };
        let stale = send_dirty(&index, &since, &mut scan, written, no_writes, sends(dirty(before)));
        let w = &index.copies[0];
        assert!(!stale && w.counts(), "the neighbour's release stamps the shared page, yet the live copy stays");
        assert!(object.watched() && !w.released.load(Ordering::Relaxed), "a transient refusal keeps it watched");
        assert!(!w.checked.load(Ordering::Relaxed), "the run stays pending");
        assert_eq!(*live.copied.lock().unwrap(), vec![10], "no page taken");
        assert!(SENDS.lock().unwrap().sends.is_empty());

        scan.covered = vec![true];
        let stale = send_dirty(&index, &since, &mut scan, written, no_writes, sends(dirty(crate::titleread::release_epoch())));
        assert!(!stale && w.checked.load(Ordering::Relaxed), "a fresh claim reads it");
        assert_eq!(*live.copied.lock().unwrap(), vec![11], "the stamps are taken");
        let mut sends = SENDS.lock().unwrap();
        let send = sends.sends.pop().expect("queued");
        sends.staging.taken(send.arena, 1);
        assert!(Arc::ptr_eq(&send.copy, &live) && (send.dst_offset, send.len) == (0, 0x100));
        drop(sends);

        assert_eq!(read_outcome(&live, Readout::Released), Err(UploadOutcome::Released), "live: retried");
        for read in [Readout::NotCommitted, Readout::Unreadable, Readout::Discarded] {
            assert_eq!(read_outcome(&live, read), Err(UploadOutcome::Unreadable), "{read:?}: live, so unwatched and left to closes");
        }
        let ((_, stale), _) = scan_queuing(&index, None, 0, vec![true], |_, _| Some((12, vec![(page / PAGE, 12)])), no_writes, UploadOutcome::Unreadable);
        assert!(stale && !object.watched(), "an unreadable live copy leaves the index unwatched: a close uploads it");
        object.mark_gone();
        for read in [Readout::Released, Readout::NotCommitted] {
            assert_eq!(read_outcome(&live, read), Err(UploadOutcome::Gone), "{read:?}: only a gone object is Gone");
        }
    }

    #[test]
    fn a_write_lock_close_overlapping_an_unreadable_dirty_refusal_stays_owed() {
        let start = 0x7D00_0000_0000u64;
        for overlap in [false, true] {
            let (shadow, object) = copy(start, PAGE as u64);
            let entry = Entry { end: start + PAGE as u64, shadow: Some(shadow.clone()), taken: false, upload: false, first_refused: false, object: Some(object.clone()) };
            buffers_mut().insert((start, 0), entry);
            let w = watched(&shadow, &object, 10);
            let index = WatchIndex::new(vec![w.clone()]);
            let (refused, owed) = (RefCell::new(0), RefCell::new(Vec::new()));
            let out = DirtySends {
                send: |_: &Arc<Shadow>, _, _| {
                    *refused.borrow_mut() += 1;
                    if overlap {
                        let how = object_written(&object);
                        assert!(matches!(how, crate::bufobj::Closed::Ordered), "still watched: the close leaves its pages to the scan");
                    }
                    UploadOutcome::Unreadable
                },
                close: |c: &Arc<Shadow>| {
                    owed.borrow_mut().push(c.start);
                    UploadOutcome::Queued
                },
            };
            let mut scan = Scan { covered: vec![true], ..fresh_scan() };
            let since = crate::watch::Since { end: 0, now: 0, pages: None };
            let page = start as usize / PAGE;
            let stale = send_dirty(&index, &since, &mut scan, |_, _| Some((11, vec![(page, 11)])), no_writes, out);
            buffers_mut().remove(&(start, 0));
            assert_eq!(refused.into_inner(), 1, "overlap {overlap}");
            assert!(stale && !object.watched() && !w.counts(), "overlap {overlap}: unwatched and out of the index, so later closes upload it");
            let want: Vec<u64> = if overlap { vec![start] } else { Vec::new() };
            assert_eq!(owed.into_inner(), want, "overlap {overlap}: only a close that found it watched is owed its whole upload");
        }
    }

    #[test]
    fn delegated_close_and_unwatch_linearize_in_one_word_with_zero_lost_closes() {
        let start = 0x7D01_0000_0000u64;
        for _ in 0..512 {
            let (shadow, object) = copy(start, PAGE as u64);
            let w = watched(&shadow, &object, 10);
            let barrier = Arc::new(std::sync::Barrier::new(2));
            let (b1, o1) = (barrier.clone(), object.clone());
            let closer = std::thread::spawn(move || {
                b1.wait();
                o1.delegate_close()
            });
            barrier.wait();
            let delegated_at_unwatch = object.unwatch();
            let close_delegated = closer.join().unwrap();
            let owed = delegated_at_unwatch > w.closed;
            assert_eq!(close_delegated, owed, "a close either uploads itself (!delegated) or is seen by unwatch (owed)");
            assert!(!object.watched());
        }
    }

    #[test]
    fn a_close_delegated_after_a_cached_watch_sample_stays_owed_on_a_later_unreadable_scan() {
        let start = 0x7D02_0000_0000u64;
        let page = start as usize / PAGE;
        let (shadow, object) = copy(start, PAGE as u64);
        let entry = Entry { end: start + PAGE as u64, shadow: Some(shadow.clone()), taken: false, upload: false, first_refused: false, object: Some(object.clone()) };
        buffers_mut().insert((start, 0), entry);
        let w = watched(&shadow, &object, 10);
        let index = WatchIndex::new(vec![w.clone()]);
        let cached_sample: Vec<(usize, u64)> = Vec::new();
        assert!(matches!(object_written(&object), crate::bufobj::Closed::Ordered), "close after cached watch sample delegates while watched");
        let mut scan = Scan { covered: vec![true], ..fresh_scan() };
        let since = crate::watch::Since { end: 0, now: 0, pages: None };
        let stale = send_dirty(&index, &since, &mut scan, |_, _| Some((10, cached_sample.clone())), no_writes, sends(|_: &Arc<Shadow>, _, _| panic!("cached sample was clean")));
        assert!(!stale && object.watched(), "clean cached scan keeps the copy watched without acknowledging the unobserved close");
        let owed = RefCell::new(Vec::new());
        let out = DirtySends {
            send: |_: &Arc<Shadow>, _, _| UploadOutcome::Unreadable,
            close: |c: &Arc<Shadow>| {
                owed.borrow_mut().push(c.start);
                UploadOutcome::Queued
            },
        };
        scan.covered = vec![true];
        let stale = send_dirty(&index, &since, &mut scan, |_, _| Some((11, vec![(page, 11)])), no_writes, out);
        buffers_mut().remove(&(start, 0));
        assert!(stale && !object.watched());
        assert_eq!(owed.into_inner(), vec![start], "unobserved close stays owed when the next scan hits Unreadable");
    }

    #[test]
    fn a_retryable_refusal_of_an_owed_close_upload_queues_once_on_the_next_submission() {
        for transient in [UploadOutcome::Released, UploadOutcome::NoMemory] {
            let start = 0x7D03_0000_0000u64;
            let page = start as usize / PAGE;
            let (shadow, object) = copy(start, PAGE as u64);
            let entry = Entry { end: start + PAGE as u64, shadow: Some(shadow.clone()), taken: false, upload: false, first_refused: false, object: Some(object.clone()) };
            buffers_mut().insert((start, 0), entry);
            let w = watched(&shadow, &object, 10);
            let index = WatchIndex::new(vec![w.clone()]);
            assert!(matches!(object_written(&object), crate::bufobj::Closed::Ordered));
            let mut scan = Scan { covered: vec![true], ..fresh_scan() };
            let since = crate::watch::Since { end: 0, now: 0, pages: None };
            let (attempts, queued) = (RefCell::new(0usize), RefCell::new(Vec::new()));
            let out = DirtySends {
                send: |_: &Arc<Shadow>, _, _| UploadOutcome::Unreadable,
                close: |_: &Arc<Shadow>| {
                    *attempts.borrow_mut() += 1;
                    transient
                },
            };
            let stale = send_dirty(&index, &since, &mut scan, |_, _| Some((11, vec![(page, 11)])), no_writes, out);
            assert!(stale && !object.watched() && !w.counts(), "{transient:?}: copy left the watch index");
            assert_eq!(*attempts.borrow(), 1);
            assert_eq!(scan.owed.len(), 1, "{transient:?}: owed upload kept pending independently of watch membership");

            let empty = WatchIndex::new(Vec::new());
            let out2 = DirtySends {
                send: |_: &Arc<Shadow>, _, _| panic!("watch index is empty"),
                close: |c: &Arc<Shadow>| {
                    *attempts.borrow_mut() += 1;
                    queued.borrow_mut().push(c.start);
                    UploadOutcome::Queued
                },
            };
            let _ = send_dirty(&empty, &since, &mut scan, no_asks, no_writes, out2);
            assert_eq!(*attempts.borrow(), 2, "{transient:?}: retried on next submission without another close");
            assert_eq!(*queued.borrow(), vec![start], "{transient:?}: queued once");
            assert!(scan.owed.is_empty(), "{transient:?}: cleared once queued");

            let out3 = DirtySends {
                send: |_: &Arc<Shadow>, _, _| panic!("watch index is empty"),
                close: |_: &Arc<Shadow>| panic!("already queued, must not upload again"),
            };
            let _ = send_dirty(&empty, &since, &mut scan, no_asks, no_writes, out3);
            buffers_mut().remove(&(start, 0));
        }
    }

    #[test]
    fn an_unwatched_object_is_marked_and_a_close_of_a_watched_one_is_an_ordering_point() {
        let (_, object) = copy(0, PAGE as u64);
        object.set_watched(true);
        assert!(object.watched());
        object.set_watched(false);
        assert!(!object.watched());
    }

    struct Lcg(u64);

    impl Lcg {
        fn next(&mut self, n: u64) -> u64 {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (self.0 >> 33) % n
        }
    }

    /// `w`'s copy with stamps `stamps` and the lowest of them as `low`, as a scan leaves them.
    fn stamped(shadow: &Shadow, w: &Watched, stamps: &[u64]) {
        shadow.copied.lock().unwrap().copy_from_slice(stamps);
        w.low.store(stamps.iter().copied().min().unwrap(), Ordering::Release);
    }

    /// One `take_dirty` of `w` whose runs get `outcomes` in turn; the runs left committed, and what it came to.
    fn take_with(w: &Watched, written: &[(usize, u64)], now: u64, outcomes: &[UploadOutcome]) -> (Vec<(usize, usize)>, Took) {
        let next = RefCell::new(outcomes.iter().copied());
        let mut out = DirtySends {
            send: |_: &Arc<Shadow>, _, _| next.borrow_mut().next().expect("a run with no outcome"),
            close: |_: &Arc<Shadow>| UploadOutcome::Queued,
        };
        let (mut runs, mut owed) = (Vec::new(), Vec::new());
        let took = take_dirty(w, written, now, &mut runs, &mut owed, &mut out);
        (runs, took)
    }

    #[test]
    fn plan_dirty_matches_mark_dirty_on_a_clone() {
        let mut rng = Lcg(0x5eed);
        let mut dirty_seen = 0;
        for _ in 0..5000 {
            let len = 1 + rng.next(40) as usize;
            let base = rng.next(10) as usize;
            let copied: Vec<u64> = (0..len).map(|_| rng.next(6)).collect();
            let mut pages = Vec::new();
            let mut page = base.saturating_sub(3) + rng.next(3) as usize;
            while page < base + len + 5 {
                if rng.next(3) != 0 {
                    pages.push((page, rng.next(8)));
                }
                page += 1 + rng.next(2) as usize;
            }
            if pages.is_empty() {
                continue;
            }
            let from = pages[0].0.max(base).min(base + copied.len());
            let mut planned = copied[from - base..].to_vec();
            let mut want = Vec::new();
            let want_dirty = crate::bufobj::mark_dirty(&mut planned, from, &pages, 9, &mut want);
            let mut got = Vec::new();
            let got_dirty = plan_dirty(&copied, base, &pages, &mut got);
            assert_eq!((&got, got_dirty), (&want, want_dirty), "copied {copied:?} base {base} pages {pages:?}");
            dirty_seen += got_dirty;
        }
        assert!(dirty_seen > 5000, "the cases are mostly dirty: {dirty_seen}");
    }

    #[test]
    fn plan_dirty_never_writes_copied() {
        let copied = vec![0, 4, 4, 9, 4];
        let before = copied.clone();
        let mut runs = vec![(1, 2)];
        let dirty = plan_dirty(&copied, 10, &[(9, 9), (10, 1), (11, 5), (12, 4), (13, 10), (14, 5), (20, 9)], &mut runs);
        assert_eq!(dirty, 4, "the never-taken page, and those written after being taken; outside its pages are skipped");
        assert_eq!(runs, [(1, 2), (10, 12), (13, 15)], "adjacent dirty pages are one run; the planner appends to what `runs` holds");
        assert_eq!(copied, before, "planning marks nothing taken");
    }

    #[test]
    fn take_dirty_commits_a_no_byte_run() {
        let start = (7 * PAGE + 0x100) as u64;
        let (shadow, object) = copy(start, 0);
        let w = watched(&shadow, &object, 10);
        assert_eq!(shadow.copied.lock().unwrap().len(), 1, "a copy of no bytes still lies in its first page");
        let mut out = sends(|_: &Arc<Shadow>, _, _| panic!("a run of no bytes sends nothing"));
        let (mut runs, mut owed) = (Vec::new(), Vec::new());
        let took = take_dirty(&w, &[(7, 11)], 11, &mut runs, &mut owed, &mut out);
        assert_eq!(took, Took::default());
        assert_eq!(runs, [(7, 8)], "the run with no bytes is committed");
        assert_eq!(*shadow.copied.lock().unwrap(), vec![11]);
        assert_eq!(w.low.load(Ordering::Relaxed), 11, "the raised page held the lowest asking");
    }

    fn mine(count: Count) -> u64 {
        MINE.with(|m| m[count as usize].get())
    }

    #[test]
    fn stale_slow_counts_a_live_copy_that_planned_no_run_and_not_an_index_invalidation() {
        use UploadOutcome::{Gone, Queued};
        let (shadow, object) = copy((7 * PAGE) as u64, (3 * PAGE) as u64);
        let w = watched(&shadow, &object, 10);
        stamped(&shadow, &w, &[10, 12, 12]);

        let (slow, takes, runs_planned) = (mine(Count::StaleSlow), mine(Count::Takes), mine(Count::Runs));
        let (runs, took) = take_with(&w, &[(8, 11)], 14, &[]);
        assert_eq!((runs, took), (Vec::new(), Took::default()), "page 8 was taken at 12, after the asking that wrote it");
        assert_eq!(mine(Count::StaleSlow) - slow, 1, "it passed the lock-free check and the planner found nothing");
        assert_eq!((mine(Count::Takes) - takes, mine(Count::Runs) - runs_planned), (1, 0));

        let (slow, takes) = (mine(Count::StaleSlow), mine(Count::Takes));
        take_with(&w, &[(8, 10)], 14, &[]);
        assert_eq!((mine(Count::StaleSlow) - slow, mine(Count::Takes) - takes), (0, 0), "the lock-free check answered: no slow find");

        let slow = mine(Count::StaleSlow);
        let (runs, _) = take_with(&w, &[(7, 11)], 14, &[Queued]);
        assert_eq!(runs, [(7, 8)]);
        assert_eq!(mine(Count::StaleSlow), slow, "a copy that sent a run found something");

        let (gone_shadow, gone_object) = copy((20 * PAGE) as u64, PAGE as u64);
        let gone_w = watched(&gone_shadow, &gone_object, 10);
        let index = WatchIndex::new(vec![gone_w.clone()]);
        let ((_, stale), _) = scan_queuing(&index, None, 0, vec![true], |_, _| Some((12, vec![(20, 12)])), no_writes, Gone);
        assert!(stale && gone_w.released.load(Ordering::Relaxed), "the index is made again");
        assert_eq!(mine(Count::StaleSlow), slow, "an index invalidation is not a slow find of nothing");
    }

    #[test]
    fn read_us_times_a_dirty_runs_title_read_and_never_a_refusal_before_it() {
        use crate::titleread::Readout;
        let slow = |readout| {
            move || {
                std::thread::sleep(std::time::Duration::from_millis(2));
                readout
            }
        };
        let before = mine(Count::ReadUs);
        assert!(matches!(timed_read(Upload::Written, slow(Readout::Read)), Readout::Read));
        assert_eq!(mine(Count::ReadUs), before, "only a dirty run's read is counted");
        assert!(matches!(timed_read(Upload::Dirty, slow(Readout::Unreadable)), Readout::Unreadable));
        assert!(mine(Count::ReadUs) - before >= 2000, "a refused read took its time too");

        let (shadow, object) = copy((7 * PAGE) as u64, PAGE as u64);
        let w = watched(&shadow, &object, 10);
        let before = mine(Count::ReadUs);
        let (_, took) = take_with(&w, &[(7, 11)], 11, &[UploadOutcome::NoMemory]);
        assert!(took.pending);
        assert_eq!(mine(Count::ReadUs), before, "no read happened for a run that found no upload memory");
    }

    #[test]
    fn released_and_no_memory_runs_stay_pending_and_uncommitted() {
        use UploadOutcome::{NoMemory, Queued, Released};
        for refused in [Released, NoMemory] {
            let (shadow, object) = copy((7 * PAGE) as u64, (5 * PAGE) as u64);
            let w = watched(&shadow, &object, 10);
            let written = [(7, 11), (9, 11), (10, 11)];

            let (runs, took) = take_with(&w, &written, 11, &[Queued, refused]);
            assert_eq!(took, Took { gone: false, pending: true }, "{refused:?}");
            assert_eq!(runs, [(7, 8)], "{refused:?}: only the queued run is committed");
            assert_eq!(*shadow.copied.lock().unwrap(), vec![11, 10, 10, 10, 10], "{refused:?}");
            assert_eq!(w.low.load(Ordering::Relaxed), 10, "{refused:?}");

            let (runs, took) = take_with(&w, &[(7, 12), (9, 12), (10, 12)], 12, &[refused, Queued]);
            assert_eq!(took, Took { gone: false, pending: true }, "{refused:?}");
            assert_eq!(runs, [(9, 11)], "{refused:?}: a refused run before a queued one is left out of the commit");
            assert_eq!(*shadow.copied.lock().unwrap(), vec![11, 10, 12, 12, 10], "{refused:?}");
            assert!(object.watched() && !w.released.load(Ordering::Relaxed), "{refused:?}: still watched, retried by a fresh claim");
        }
    }

    #[test]
    fn gone_and_unreadable_commit_only_the_prefix_and_still_settle_low() {
        use UploadOutcome::{Gone, Queued, Unreadable};
        for stop in [Gone, Unreadable] {
            let (shadow, object) = copy((7 * PAGE) as u64, (3 * PAGE) as u64);
            let w = watched(&shadow, &object, 10);
            stamped(&shadow, &w, &[10, 12, 12]);
            let (runs, took) = take_with(&w, &[(7, 13), (9, 13)], 14, &[Queued, stop]);
            assert_eq!(took, Took { gone: true, pending: false }, "{stop:?}");
            assert_eq!(runs, [(7, 8)], "{stop:?}: the prefix queued before it stays committed");
            assert_eq!(*shadow.copied.lock().unwrap(), vec![14, 12, 12], "{stop:?}: the run it stopped at is not taken");
            assert_eq!(w.low.load(Ordering::Relaxed), 12, "{stop:?}: the lowest asking is settled for the prefix");
            assert_eq!(w.released.load(Ordering::Relaxed), stop == Gone, "{stop:?}");
            assert_eq!(object.watched(), stop == Gone, "{stop:?}");
        }
    }

    #[test]
    fn low_is_recomputed_only_when_a_raised_page_held_it() {
        use UploadOutcome::Queued;
        let (shadow, object) = copy((7 * PAGE) as u64, (3 * PAGE) as u64);
        let w = watched(&shadow, &object, 10);
        stamped(&shadow, &w, &[10, 12, 12]);
        w.low.store(5, Ordering::Release);
        let (runs, _) = take_with(&w, &[(8, 13)], 14, &[Queued]);
        assert_eq!(runs, [(8, 9)]);
        assert_eq!(*shadow.copied.lock().unwrap(), vec![10, 14, 12]);
        assert_eq!(w.low.load(Ordering::Relaxed), 5, "a raised page above the lowest asking leaves it alone");

        w.low.store(10, Ordering::Release);
        let (runs, _) = take_with(&w, &[(7, 13)], 15, &[Queued]);
        assert_eq!(runs, [(7, 8)]);
        assert_eq!(*shadow.copied.lock().unwrap(), vec![15, 14, 12]);
        assert_eq!(w.low.load(Ordering::Relaxed), 12, "a raised page at the lowest asking has it found again");

        let (shadow, object) = copy((7 * PAGE) as u64, (2 * PAGE) as u64);
        let w = watched(&shadow, &object, 0);
        let (runs, _) = take_with(&w, &[(7, 3)], 6, &[Queued]);
        assert_eq!(runs, [(7, 8)]);
        assert_eq!(w.low.load(Ordering::Relaxed), 0, "a page never taken keeps the lowest at 0 until all are");
        let (runs, _) = take_with(&w, &[(8, 7)], 7, &[Queued]);
        assert_eq!(runs, [(8, 9)]);
        assert_eq!(*shadow.copied.lock().unwrap(), vec![6, 7]);
        assert_eq!(w.low.load(Ordering::Relaxed), 6);
    }

    #[test]
    fn low_equals_min_copied_after_every_take_dirty() {
        use UploadOutcome::{Gone, NoMemory, Queued, Released, Unreadable};
        let all = [Queued, NoMemory, Released, Gone, Unreadable];
        let mut rng = Lcg(0x10e);
        let mut raised = 0;
        for _ in 0..400 {
            let n = 1 + rng.next(12) as usize;
            let (shadow, object) = copy((7 * PAGE) as u64, (n * PAGE) as u64);
            let w = watched(&shadow, &object, 1);
            let stamps: Vec<u64> = (0..n).map(|_| rng.next(5)).collect();
            stamped(&shadow, &w, &stamps);
            for step in 0..30u64 {
                let now = 6 + step;
                let written: Vec<(usize, u64)> =
                    (7..7 + n).filter_map(|page| (rng.next(3) == 0).then(|| (page, rng.next(now + 1)))).collect();
                let outcomes: Vec<UploadOutcome> = (0..n).map(|_| all[rng.next(5) as usize]).collect();
                let before = shadow.copied.lock().unwrap().clone();
                take_with(&w, &written, now, &outcomes);
                let after = shadow.copied.lock().unwrap().clone();
                raised += after.iter().zip(&before).filter(|(a, b)| a != b).count();
                assert_eq!(w.low.load(Ordering::Relaxed), after.iter().copied().min().unwrap(), "step {step}: {before:?} -> {after:?}");
                w.released.store(false, Ordering::Release);
                object.set_watched(true);
            }
        }
        assert!(raised > 1000, "the runs commit pages: {raised}");
    }

    #[test]
    fn dirty_cost_line_reads_and_resets_every_counter() {
        let c = [2, 4, 6, 8, 10, 2_000_000, 300, 14, 16];
        assert_eq!(
            format_dirty_cost(&c, 2.0),
            "bufobj_dirty: per frame scans=1.00 spans=2.00 takes=3.00 runs=4.00 sends=5.00 mb=1.000 read_us=150.0 low_full=7.00 stale_slow=8.00"
        );
        for i in 0..c.len() {
            let mut one = [0; 9];
            one[i] = 1_000_000;
            assert_ne!(format_dirty_cost(&one, 1.0), format_dirty_cost(&[0; 9], 1.0), "counter {i} is read");
        }
        const BIG: u64 = 1 << 40;
        for counter in &DIRTY {
            counter.fetch_add(BIG, Ordering::Relaxed);
        }
        dirty_cost_line(1.0);
        assert!(DIRTY.iter().all(|c| c.load(Ordering::Relaxed) < BIG), "the line takes every counter");
    }
}
