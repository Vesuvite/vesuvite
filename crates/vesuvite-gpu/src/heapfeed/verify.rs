//! The check of the feed: at each flip, title memory against what went up, and the write watch's pages against the announcements.

#[allow(unused_imports)]
use super::*;

/// The check's counts since the last report: flips checked, bytes that
/// differed, the 4 KiB pages they lay in, and of the bytes those in the
/// card's own ranges.
#[cfg(feature = "diagnostics")]
pub(super) static CHECKED: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// The checker's counts since the start, in every build, by the indices of [`verified`]: said every [`VERIFIED_LINE_FLIPS`] flips.
pub(super) static VERIFIED: [AtomicU64; 12] = [const { AtomicU64::new(0) }; 12];
pub(super) mod verified {
    pub(in crate::heapfeed) const FLIPS: usize = 0;
    pub(in crate::heapfeed) const BYTES: usize = 1;
    pub(in crate::heapfeed) const PAGES: usize = 2;
    pub(in crate::heapfeed) const OWN: usize = 3;
    pub(in crate::heapfeed) const SCANS: usize = 4;
    pub(in crate::heapfeed) const WRITTEN: usize = 5;
    pub(in crate::heapfeed) const COVERED: usize = 6;
    pub(in crate::heapfeed) const LATER: usize = 7;
    pub(in crate::heapfeed) const MISSED: usize = 8;
    pub(in crate::heapfeed) const MISSED_TRANSIENT: usize = 9;
    pub(in crate::heapfeed) const MISSED_OWN: usize = 10;
    pub(in crate::heapfeed) const UNANSWERED: usize = 11;
}

/// The flips between two lines of [`VERIFIED`].
pub(super) const VERIFIED_LINE_FLIPS: u64 = 300;

pub(super) fn verified_add(at: usize, n: u64) {
    VERIFIED[at].fetch_add(n, Ordering::Relaxed);
}

/// The flips a page the watch found written may wait for an announcement that covers it before it is a miss.
pub(crate) const MISS_FLIPS: u64 = 3;

/// The checker's write watch of the heap's range against the announcements: read-only, nothing it finds goes up. The watch's unit is [`crate::watch::PAGE`], so a page counts as covered by any announcement that meets it; the byte comparison ([`check`]) sees inside pages.
pub(super) struct Verify {
    pub(super) pieces: Vec<(usize, usize, u64)>,
    pub(super) announced: Vec<(usize, usize)>,
    pub(super) announced_bytes: Vec<(usize, usize)>,
    pub(super) retry_gaps: Vec<(usize, usize)>,
    pub(super) pending: std::collections::BTreeMap<usize, u64>,
}

pub(super) fn merge_ranges(mut ranges: Vec<(usize, usize)>) -> Vec<(usize, usize)> {
    ranges.retain(|&(a, b)| a < b);
    ranges.sort_unstable();
    let mut joined: Vec<(usize, usize)> = Vec::with_capacity(ranges.len());
    for (a, b) in ranges {
        match joined.last_mut() {
            Some(run) if a <= run.1 => run.1 = run.1.max(b),
            _ => joined.push((a, b)),
        }
    }
    joined
}

pub(super) fn subtract_ranges(ranges: &[(usize, usize)], remove: &[(usize, usize)]) -> Vec<(usize, usize)> {
    let remove = merge_ranges(remove.to_vec());
    let mut out = Vec::new();
    for &(a, b) in ranges {
        if a < b {
            out.extend(outside(a, b, &remove));
        }
    }
    merge_ranges(out)
}

pub(super) fn inside(from: usize, to: usize, ranges: &[(usize, usize)]) -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    for &(a, b) in ranges {
        let lo = from.max(a);
        let hi = to.min(b);
        if lo < hi {
            out.push((lo, hi));
        }
    }
    merge_ranges(out)
}

impl Verify {
    pub(super) const fn new() -> Verify {
        Verify {
            pieces: Vec::new(),
            announced: Vec::new(),
            announced_bytes: Vec::new(),
            retry_gaps: Vec::new(),
            pending: std::collections::BTreeMap::new(),
        }
    }

    pub(super) fn baseline(&mut self, from: usize, to: usize, mut writes: impl FnMut(usize, usize) -> Option<(u64, Vec<(usize, u64)>)>) {
        self.pieces.clear();
        self.announced.clear();
        self.announced_bytes.clear();
        self.retry_gaps.clear();
        self.pending.clear();
        watched_runs(from, to, &mut |a, b| writes(a, b).map(|(now, _)| now), &mut self.pieces);
    }

    pub(super) fn watched_bytes(&self) -> u64 {
        self.pieces.iter().map(|&(a, b, _)| (b - a) as u64).sum()
    }

    pub(super) fn has_retry_in_page(&self, page: usize) -> bool {
        let p_lo = page.saturating_mul(crate::watch::PAGE);
        let p_hi = page.saturating_add(1).saturating_mul(crate::watch::PAGE);
        let i = self.retry_gaps.partition_point(|&(_, b)| b <= p_lo);
        self.retry_gaps.get(i).is_some_and(|&(a, _)| a < p_hi)
    }

    pub(super) fn announced(&mut self, from: usize, to: usize) -> u64 {
        if from < to {
            match self.announced_bytes.last_mut() {
                Some(run) if run.0 <= from && from <= run.1 => run.1 = run.1.max(to),
                _ => self.announced_bytes.push((from, to)),
            }
            if !self.retry_gaps.is_empty() {
                self.retry_gaps = subtract_ranges(&self.retry_gaps, &[(from, to)]);
            }
        }
        let (first, last) = (from / crate::watch::PAGE, to.div_ceil(crate::watch::PAGE));
        match self.announced.last_mut() {
            Some(run) if run.0 <= first && first <= run.1 => run.1 = run.1.max(last),
            _ => self.announced.push((first, last)),
        }
        self.settle_pages(first, last)
    }

    pub(super) fn settle_pages(&mut self, first: usize, last: usize) -> u64 {
        if self.pending.is_empty() || first >= last {
            return 0;
        }
        let settled: Vec<usize> = self
            .pending
            .range(first..last)
            .map(|(&p, _)| p)
            .filter(|&p| !self.has_retry_in_page(p))
            .collect();
        for p in &settled {
            self.pending.remove(p);
        }
        verified_add(verified::LATER, settled.len() as u64);
        settled.len() as u64
    }

    pub(super) fn finish_reconcile(&mut self, succeeded: &[(usize, usize)], failed: &[(usize, usize)]) -> u64 {
        if !succeeded.is_empty() && !self.retry_gaps.is_empty() {
            self.retry_gaps = subtract_ranges(&self.retry_gaps, succeeded);
        }
        if !failed.is_empty() {
            self.retry_gaps.extend_from_slice(failed);
            self.retry_gaps = merge_ranges(std::mem::take(&mut self.retry_gaps));
        }
        let page_size = crate::watch::PAGE;
        let mut pages: Vec<usize> = Vec::new();
        for &(a, b) in succeeded {
            if a < b {
                pages.extend(a / page_size..b.div_ceil(page_size));
            }
        }
        pages.sort_unstable();
        pages.dedup();
        let mut settled = 0u64;
        for p in pages {
            if !self.has_retry_in_page(p) && self.pending.remove(&p).is_some() {
                settled += 1;
            }
        }
        if settled > 0 {
            verified_add(verified::LATER, settled);
        }
        settled
    }

    #[cfg(test)]
    pub(super) fn scan(&mut self, flip: u64, writes: impl FnMut(usize, usize) -> Option<(u64, Vec<(usize, u64)>)>) -> [u64; 4] {
        self.scan_with_gaps(flip, writes, 0, 0, &[]).0
    }

    pub(super) fn scan_with_gaps(
        &mut self,
        flip: u64,
        mut writes: impl FnMut(usize, usize) -> Option<(u64, Vec<(usize, u64)>)>,
        heap_start: usize,
        heap_end: usize,
        skip: &[(usize, usize)],
    ) -> ([u64; 4], Vec<(usize, usize)>) {
        let joined_pages = merge_ranges(std::mem::take(&mut self.announced));
        let joined_bytes = merge_ranges(std::mem::take(&mut self.announced_bytes));
        let retry_gaps = std::mem::take(&mut self.retry_gaps);
        let page_covered = |page: usize| {
            let i = joined_pages.partition_point(|&(_, b)| b <= page);
            joined_pages.get(i).is_some_and(|&(a, _)| a <= page)
        };
        let page_size = crate::watch::PAGE;
        let compute_gaps = heap_start < heap_end;
        let mut gaps: Vec<(usize, usize)> = Vec::new();
        if compute_gaps {
            let mut deferred_retry: Vec<(usize, usize)> = Vec::new();
            for (ra, rb) in retry_gaps {
                let lo = ra.max(heap_start);
                let hi = rb.min(heap_end);
                if lo >= hi {
                    continue;
                }
                for (ua, ub) in outside(lo, hi, &joined_bytes) {
                    for (ga, gb) in outside(ua, ub, skip) {
                        gaps.push((ga, gb));
                        for page in ga / page_size..gb.div_ceil(page_size) {
                            self.pending.entry(page).or_insert(flip);
                        }
                    }
                    for (sa, sb) in inside(ua, ub, skip) {
                        deferred_retry.push((sa, sb));
                        for page in sa / page_size..sb.div_ceil(page_size) {
                            self.pending.entry(page).or_insert(flip);
                        }
                    }
                }
            }
            if !deferred_retry.is_empty() {
                self.retry_gaps = merge_ranges(deferred_retry);
            }
        } else if !retry_gaps.is_empty() {
            self.retry_gaps = subtract_ranges(&retry_gaps, &joined_bytes);
        }
        let mut counts = [0u64; 4];
        for (from, to, mark) in &mut self.pieces {
            let Some((now, pages)) = writes(*from, *to) else {
                counts[3] += (*to - *from) as u64;
                continue;
            };
            for page in written_after(&pages, *mark) {
                counts[0] += 1;
                if compute_gaps {
                    let p_lo = page.saturating_mul(page_size).max(heap_start);
                    let p_hi = page.saturating_add(1).saturating_mul(page_size).min(heap_end);
                    let active = if p_lo < p_hi { outside(p_lo, p_hi, skip) } else { Vec::new() };
                    if !active.is_empty() {
                        let mut page_has_gap = false;
                        for (a, b) in active {
                            for gap in outside(a, b, &joined_bytes) {
                                gaps.push(gap);
                                page_has_gap = true;
                            }
                        }
                        if page_has_gap {
                            if let std::collections::btree_map::Entry::Vacant(e) = self.pending.entry(page) {
                                e.insert(flip);
                                counts[2] += 1;
                            }
                            continue;
                        }
                        counts[1] += 1;
                        continue;
                    }
                }
                if page_covered(page) {
                    counts[1] += 1;
                } else if let std::collections::btree_map::Entry::Vacant(e) = self.pending.entry(page) {
                    e.insert(flip);
                    counts[2] += 1;
                }
            }
            *mark = pages.iter().map(|&(_, asking)| asking).fold((*mark).max(now), u64::max);
        }
        (counts, merge_ranges(gaps))
    }

    pub(super) fn missed(&mut self, flip: u64) -> Vec<usize> {
        let missed: Vec<usize> = self.pending.iter().filter(|&(_, &found)| flip >= found + MISS_FLIPS).map(|(&p, _)| p).collect();
        for p in &missed {
            self.pending.remove(p);
        }
        missed
    }
}

pub(super) fn written_after(written: &[(usize, u64)], mark: u64) -> impl Iterator<Item = usize> + '_ {
    written.iter().filter(move |&&(_, asking)| asking > mark).map(|&(page, _)| page)
}

pub(super) fn watched_runs(from: usize, to: usize, ask: &mut impl FnMut(usize, usize) -> Option<u64>, out: &mut Vec<(usize, usize, u64)>) {
    if from >= to {
        return;
    }
    if let Some(now) = ask(from, to) {
        out.push((from, to, now));
        return;
    }
    let page = crate::watch::PAGE;
    let mut mid = (from + (to - from) / 2) / page * page;
    if mid <= from || mid >= to {
        mid = from.next_multiple_of(page);
    }
    if mid <= from || mid >= to {
        return;
    }
    watched_runs(from, mid, ask, out);
    watched_runs(mid, to, ask, out);
}

pub(super) static RECONCILED_RANGES: AtomicU64 = AtomicU64::new(0);
pub(super) static RECONCILED_BYTES: AtomicU64 = AtomicU64::new(0);

pub(super) fn verify_flip(flips: u64) {
    if !verify_on() {
        return;
    }
    let transient = (TRANSIENT[0].load(Ordering::Relaxed) as usize, TRANSIENT[1].load(Ordering::Relaxed) as usize);
    let (counts, gaps) = {
        let mut checks = checks();
        let Some((heap_start, heap_end)) = LANES.range() else {
            return;
        };
        let mut skip = LANES.own().to_vec();
        if transient.0 < transient.1 {
            skip.push(transient);
        }
        let skip = merge_ranges(skip);
        checks.verify.scan_with_gaps(flips, crate::watch::writes, heap_start, heap_end, &skip)
    };
    let page = crate::watch::PAGE;
    let mut all_succeeded: Vec<(usize, usize)> = Vec::new();
    let mut all_failed: Vec<(usize, usize)> = Vec::new();
    for (a, b) in gaps {
        let mut outcome = QueueOutcome::default();
        written_inner(a, b - a, Event::Flip, false, &mut outcome);
        for &(sa, sb) in &outcome.succeeded {
            RECONCILED_RANGES.fetch_add(1, Ordering::Relaxed);
            RECONCILED_BYTES.fetch_add((sb - sa) as u64, Ordering::Relaxed);
        }
        all_succeeded.extend(outcome.succeeded);
        all_failed.extend(outcome.failed);
    }
    let mut checks = checks();
    let settled_now = checks.verify.finish_reconcile(&all_succeeded, &all_failed);
    if !check_on() {
        let _ = checks.verify.missed(flips);
        return;
    }
    let missed = checks.verify.missed(flips);
    verified_add(verified::SCANS, 1);
    verified_add(verified::WRITTEN, counts[0]);
    verified_add(verified::COVERED, counts[1] + settled_now);
    verified_add(verified::UNANSWERED, counts[3]);
    if !missed.is_empty() {
        let in_transient = missed.iter().filter(|&&p| p * page >= transient.0 && (p + 1) * page <= transient.1).count() as u64;
        let own = LANES.own();
        let in_own = missed
            .iter()
            .filter(|&&p| {
                let i = own.partition_point(|&(_, b)| b <= p * page);
                own.get(i).is_some_and(|&(a, b)| a <= p * page && (p + 1) * page <= b)
            })
            .count() as u64;
        verified_add(verified::MISSED, missed.len() as u64);
        verified_add(verified::MISSED_TRANSIENT, in_transient);
        verified_add(verified::MISSED_OWN, in_own);
        let first: Vec<String> = missed
            .iter()
            .take(8)
            .map(|&p| {
                let at = p * page;
                let part = checks.regions.iter().find(|r| r.from < at + page && at < r.to).map_or("elsewhere in the heap", |r| r.name);
                format!("{at:#x} ({part})")
            })
            .collect();
        tracing::error!(
            flip = flips,
            pages = missed.len(),
            in_transient,
            in_own,
            missed_since_start = VERIFIED[verified::MISSED].load(Ordering::Relaxed),
            "the fed graphics heap's check (VSV_HEAP_CHECK=1): pages of {} KiB the title wrote that no announcement covered \
             within {MISS_FLIPS} flips, their bytes not fed (read-only check, nothing uploaded); the first: {}",
            page >> 10,
            first.join(", ")
        );
    }
    if flips % VERIFIED_LINE_FLIPS == 0 {
        let v = |i: usize| VERIFIED[i].load(Ordering::Relaxed);
        tracing::info!(
            flips_compared = v(verified::FLIPS),
            differing_bytes = v(verified::BYTES),
            differing_pages_4k = v(verified::PAGES),
            differing_bytes_in_cards_own = v(verified::OWN),
            scans = v(verified::SCANS),
            written_pages = v(verified::WRITTEN),
            covered_at_scan = v(verified::COVERED),
            covered_later = v(verified::LATER),
            missed = v(verified::MISSED),
            missed_in_transient = v(verified::MISSED_TRANSIENT),
            missed_in_cards_own = v(verified::MISSED_OWN),
            unanswered_bytes = v(verified::UNANSWERED),
            reconciled_ranges = RECONCILED_RANGES.load(Ordering::Relaxed),
            reconciled_bytes = RECONCILED_BYTES.load(Ordering::Relaxed),
            "the fed graphics heap's check (VSV_HEAP_CHECK=1) since the start (missed expected 0)"
        );
    }
}

/// At a flip, with the check: title memory over the heap's range but the
/// transient pool against the model, under the check's lock (no announcement
/// changes either meanwhile). One line when something differs: the bytes,
/// the 4 KiB pages they lie in, those in the card's own ranges, and the
/// first sixteen differing bytes with what went up and what is there now.
pub(super) fn check() {
    const CHUNK: usize = 1 << 20;
    let checks = checks();
    let (Some((start, end)), Some(model)) = (LANES.range(), &checks.model) else { return };
    let transient = (TRANSIENT[0].load(Ordering::Relaxed) as usize, TRANSIENT[1].load(Ordering::Relaxed) as usize);
    // Not before the transient pool is known: its pages would be compared.
    if transient.0 >= transient.1 {
        return;
    }
    let skip = [transient];
    // The bytes that differ, by named part; the last count is of those in
    // none.
    let mut by_part = vec![0u64; checks.regions.len() + 1];
    let cards_own = LANES.own();
    let own = |at: usize| {
        let i = cards_own.partition_point(|&(_, b)| b <= at);
        cards_own.get(i).is_some_and(|&(a, _)| a <= at)
    };
    let mut now = vec![0u8; CHUNK];
    let (mut bytes, mut pages, mut in_own, mut unread) = (0u64, 0u64, 0u64, 0u64);
    let mut last_page = usize::MAX;
    // The first differing bytes: the address, what went up, what title
    // memory holds.
    let mut first: Vec<(usize, u8, u8)> = Vec::new();
    for (a, b) in outside(start, end, &skip) {
        let mut at = a;
        while at < b {
            let n = (b - at).min(CHUNK);
            let now = &mut now[..n];
            if !crate::safecopy::copy_known(at as *const u8, now.as_mut_ptr(), n) && !crate::host::read_title(at as *const u8, now) {
                unread += n as u64;
                at += n;
                continue;
            }
            let was = &model[at - start..at - start + n];
            if now != was {
                for (i, (&is, &went)) in now.iter().zip(was).enumerate().filter(|(_, (x, y))| x != y) {
                    let address = at + i;
                    bytes += 1;
                    if address >> 12 != last_page {
                        last_page = address >> 12;
                        pages += 1;
                    }
                    in_own += u64::from(own(address));
                    let part = checks.regions.iter().position(|r| (r.from..r.to).contains(&address));
                    by_part[part.unwrap_or(checks.regions.len())] += 1;
                    if first.len() < 16 {
                        first.push((address, went, is));
                    }
                }
            }
            at += n;
        }
    }
    let parts: Vec<String> = by_part
        .iter()
        .enumerate()
        .filter(|(_, n)| **n > 0)
        .map(|(i, n)| format!("{} {n}", checks.regions.get(i).map_or("elsewhere in the heap", |r| r.name)))
        .collect();
    drop(checks);
    #[cfg(feature = "diagnostics")]
    for (c, v) in CHECKED.iter().zip([1, bytes, pages, in_own]) {
        c.fetch_add(v, Ordering::Relaxed);
    }
    for (at, v) in [(verified::FLIPS, 1), (verified::BYTES, bytes), (verified::PAGES, pages), (verified::OWN, in_own)] {
        verified_add(at, v);
    }
    if bytes > 0 || unread > 0 {
        let first: Vec<String> = first.iter().map(|(a, went, is)| format!("{a:#x} {went:02x}>{is:02x}")).collect();
        tracing::warn!(
            "the fed graphics heap at the flip: {bytes} bytes of title memory differ from what went up, in {pages} pages \
             of 4 KiB, {in_own} of them in the card's own ranges; by part: {}; the first (address, the byte that went \
             up > the byte there now) {}; {unread} bytes could not be read",
            parts.join(", "),
            first.join(", ")
        );
    }
}

/// The frame heaps' flips since the check began ([`flipped`]): the clock
/// the check measures lists and announcements by. The title records the
/// lists of frame k between the flip that begins k and the next one, and
/// states frame k's frame-heap bytes final at its write-back job (after
/// the first flip) and at the next flip's ranges.
pub(super) static FLIPS: AtomicU64 = AtomicU64::new(0);

