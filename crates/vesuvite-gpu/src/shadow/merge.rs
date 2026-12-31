#[allow(unused_imports)]
use super::*;

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum MergeOutcome {
    Clean,
    Stale(Vec<(usize, usize)>),
}

fn stale_from(mut busy: Vec<(usize, usize)>, idx: usize) -> MergeOutcome {
    if idx > 0 {
        busy.drain(..idx);
    }
    MergeOutcome::Stale(busy)
}

impl Shadow {
    /// Where [`Shadow::stale_why`] says yes: puts the bytes the
    /// title changed into the copy, in the ranges shaders may be writing,
    /// and only those bytes, so that what the shaders write beside them
    /// stays (`crate::host::late`). For each page of such a range
    /// that the title wrote since the copy last took it, title memory as
    /// it is now is compared with what the copy held when the range was
    /// given to the shaders: the copy's CPU side for a copy in the card's
    /// memory (the changed runs go up before the next submission, each a
    /// copy of its own bytes, `runs_left` of them at most), the snapshot
    /// for the others (the changed bytes go into the copy and into the
    /// snapshot, so the compare after the card ran takes them for the
    /// title's and not the shaders').
    ///
    /// Whether the caller must still settle the flights: the journal
    /// cannot say what was written, a snapshot is missing, or `runs_left`
    /// ran out. Pages done before that stay done.
    pub(crate) fn merge_under_writes(&self, address: usize, len: usize, runs_left: &mut usize) -> MergeOutcome {
        self.merge_under_writes_with(address, len, runs_left, crate::watch::writes)
    }

    fn merge_under_writes_with(
        &self,
        address: usize,
        len: usize,
        runs_left: &mut usize,
        mut writes_fn: impl FnMut(usize, usize) -> Option<(u64, Vec<(usize, u64)>)>,
    ) -> MergeOutcome {
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let (from, to) = (address.max(start), (address + len).min(end));
        // Memory the GPU owns: the title's bytes are never put in.
        if from >= to || self.owned {
            return MergeOutcome::Clean;
        }
        // Not the closed ranges ([`Shadow::closing`]): a card copy of a
        // flight writes them over whatever is put in now, and the step
        // that reads them is itself done on the card behind it.
        let busy: Vec<(usize, usize)> = {
            let pending = self.pending.lock().unwrap_or_else(|e| e.into_inner());
            pending
                .iter()
                .filter(|&&(a, e)| a < to && e > from && !pending.closed(&(a, e)))
                .map(|&(a, e)| (a.max(from), e.min(to)))
                .collect()
        };
        if busy.is_empty() {
            return MergeOutcome::Clean;
        }
        if self.card.is_none() && self.merge_meets_staged(&busy) {
            return MergeOutcome::Stale(busy);
        }
        if self.watched.load(Ordering::Relaxed) == NOT_WATCHED {
            MERGE_SETTLES[0].fetch_add(1, Ordering::Relaxed);
            return MergeOutcome::Stale(busy);
        }
        let base = start / PAGE;
        let mut title = Vec::new();
        for idx in 0..busy.len() {
            let (a, e) = busy[idx];
            // As the refresh itself asks (`update_free`): the journal if
            // the submission's asking covered the range, else the kernel,
            // else the guards. The journal alone said nothing for copies
            // of view memory, which is guarded and not write-watched, and
            // those were all of one run's cases: the flights were settled
            // 4-5 times a frame for "0 pages looked at".
            let Some((now, written)) = writes_fn(a, e) else {
                MERGE_SETTLES[1].fetch_add(1, Ordering::Relaxed);
                return stale_from(busy, idx);
            };
            let stale: Vec<usize> = {
                let copied = self.copied.lock().unwrap_or_else(|e| e.into_inner());
                written
                    .into_iter()
                    .filter(|&(page, write)| page >= base && copied.get(page - base).is_none_or(|&at| at == 0 || write > at))
                    .map(|(page, _)| page)
                    .collect()
            };
            for page in stale {
                let (lo, hi) = ((page * PAGE).max(a), ((page + 1) * PAGE).min(e));
                if lo >= hi {
                    continue;
                }
                let n = hi - lo;
                if title.is_empty() {
                    title.resize(PAGE, 0);
                }
                let title = &mut title[..n];
                // The lock of the copy's reference (the snapshot, or the
                // CPU's side of a copy in the card's memory), from before
                // title memory is read until the title's bytes are in: with
                // the copy-back on its own thread (the module's notes) that thread
                // puts what the card wrote into title memory and into the
                // reference under the same lock, and a page read before
                // such a merge and compared after it would take the card's
                // bytes for the title's.
                let mut before = self.before.lock().unwrap_or_else(|e| e.into_inner());
                // A page that is not there is left as it is, and looked at
                // again next time.
                if !crate::host::read_into(lo as *const u8, title) {
                    continue;
                }
                MERGED[0].fetch_add(1, Ordering::Relaxed);
                let at = lo - start;
                if self.card.is_some() {
                    // SAFETY: inside the mapping of the copy's CPU side,
                    // which only the submitting thread writes.
                    let held = unsafe { std::slice::from_raw_parts_mut(self.data.add(at), n) };
                    let runs = changed_runs(title, held);
                    if runs.len() > *runs_left {
                        MERGE_SETTLES[3].fetch_add(1, Ordering::Relaxed);
                        return stale_from(busy, idx);
                    }
                    *runs_left -= runs.len();
                    for (r, m) in runs {
                        held[r..r + m].copy_from_slice(&title[r..r + m]);
                        self.war_cpu_write(at + r, at + r + m);
                        self.card_changed(at + r, at + r + m);
                        MERGED[1].fetch_add(1, Ordering::Relaxed);
                        MERGED[2].fetch_add(m as u64, Ordering::Relaxed);
                    }
                } else {
                    let Some(snapshot) = before.as_mut() else {
                        MERGE_SETTLES[2].fetch_add(1, Ordering::Relaxed);
                        return stale_from(busy, idx);
                    };
                    // SAFETY: the snapshot's allocation holds the copy's
                    // bytes at the copy's offsets (`writing`), and these
                    // are in a declared range.
                    let held = unsafe { std::slice::from_raw_parts_mut(snapshot.as_mut_ptr().add(at), n) };
                    for (r, m) in changed_runs(title, held) {
                        // SAFETY: inside the copy's mapping. The card may be
                        // writing the copy beside these bytes; they are
                        // written here and nothing around them.
                        unsafe { std::ptr::copy_nonoverlapping(title.as_ptr().add(r), self.data.add(at + r), m) };
                        self.war_cpu_write(at + r, at + r + m);
                        held[r..r + m].copy_from_slice(&title[r..r + m]);
                        MERGED[1].fetch_add(1, Ordering::Relaxed);
                        MERGED[2].fetch_add(m as u64, Ordering::Relaxed);
                    }
                }
                drop(before);
                // Taken, if the range holds all of the page that is in the
                // copy; else the rest of it is the refresh's, which notes
                // only whole pages, and the page is looked at again.
                if (page * PAGE).max(start) >= a && ((page + 1) * PAGE).min(end) <= e {
                    let mut copied = self.copied.lock().unwrap_or_else(|e| e.into_inner());
                    if let Some(at) = copied.get_mut(page - base) {
                        *at = now;
                    }
                }
            }
        }
        MergeOutcome::Clean
    }

    #[cfg(test)]
    pub(crate) fn mark_pending_unwatched_for_test(&self, address: usize, len: usize, flight_id: u64) {
        self.note_gpu_written();
        self.watched.store(NOT_WATCHED, Ordering::Relaxed);
        let range = (address, address.saturating_add(len));
        let mut pending = self.pending.lock().unwrap_or_else(|e| e.into_inner());
        self.flights.lock().unwrap_or_else(|e| e.into_inner()).declare(range, flight_id);
        pending.push(range);
        self.has_pending_writes.store(true, Ordering::Release);
    }

    /// At submission: copies what changed of `[address, address + len)` since it was last copied (all of it if the memory is not write-watched); the bytes copied and whether a read faulted.
    pub(crate) fn update(&self, address: usize, len: usize) -> Result<Refreshed, StagingOom> {
        let _zone = vesuvite_tracy::zone_fine!("mirror: bring a range up to date");
        // Memory the GPU owns: the copy holds its bytes.
        if self.owned {
            return Ok(Refreshed::default());
        }
        self.staged_settle();
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let (from, to) = (address.max(start), (address + len).min(end));
        if from >= to {
            return Ok(Refreshed::default());
        }
        let mut busy: Vec<(usize, usize)> = self
            .pending
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .iter()
            .copied()
            .filter(|&(a, e)| a < to && e > from)
            .collect();
        #[cfg(feature = "diagnostics")]
        if !busy.is_empty() && crate::askwhy::on() {
            let left: usize = outside(from, to, busy.clone()).iter().map(|r| r.1 - r.0).sum();
            crate::askwhy::busy(to - from - left);
        }
        #[cfg(feature = "diagnostics")]
        if crate::regions::meets_wc_heap(from, to - from) {
            crate::wcheap::refresh(&self.held, &outside(from, to, busy.clone()));
        }
        if crate::finals::touches(from, to) {
            if let Some(bytes) = self.update_final(&outside(from, to, busy.clone()))? {
                return Ok(bytes);
            }
        }
        if !busy.is_empty() {
            busy.sort_unstable();
            let mut gaps = Vec::new();
            let mut at = from;
            for (a, e) in busy {
                if a > at {
                    gaps.push((at, a));
                }
                at = at.max(e);
            }
            if at < to {
                gaps.push((at, to));
            }
            #[cfg(feature = "diagnostics")]
            {
                GAPS[0].fetch_add(1, Ordering::Relaxed);
                GAPS[1].fetch_add(gaps.len() as u64, Ordering::Relaxed);
            }
            let mut total = Refreshed::default();
            for (a, e) in gaps {
                total += self.update_free(a, e)?;
            }
            return Ok(total);
        }
        self.update_free(from, to)
    }

    /// [`Shadow::update`] of `gaps` (in order, apart; where no shader
    /// writes) when final ranges lie there (`crate::finals::refresh`):
    /// their parts the copy does not hold at their generation are copied,
    /// the others left alone with nothing asked, and the rest of each gap
    /// is brought up to date as
    /// [`Shadow::update_free`] does ([`Shadow::update_pieces`]). `None`
    /// (nothing done) if no final range meets a gap.
    pub(super) fn update_final(&self, gaps: &[(usize, usize)]) -> Result<Option<Refreshed>, StagingOom> {
        let mut any = false;
        let mut bytes = Refreshed::default();
        // The parts outside final ranges, each with its gap.
        let mut pieces: Vec<(usize, usize, (usize, usize))> = Vec::new();
        for &(from, to) in gaps {
            let mut came = Refreshed::default();
            let once = |a: usize, b: usize| {
                #[cfg(feature = "diagnostics")]
                crate::regions::why(a, b, crate::regions::Why::Final);
                self.copy(a, b).map(|landed| {
                    came += landed;
                    landed.bytes()
                })
            };
            let refreshed = crate::finals::refresh(&self.held, from, to, crate::finals::Path::Refresh, once)?;
            bytes += came;
            match refreshed {
                Some((plain, _)) => {
                    any = true;
                    pieces.extend(plain.into_iter().map(|(a, b)| (a, b, (from, to))));
                }
                None => pieces.push((from, to, (from, to))),
            }
        }
        if !any {
            return Ok(None);
        }
        #[cfg(feature = "diagnostics")]
        if crate::askwhy::on() {
            let all: usize = gaps.iter().map(|g| g.1 - g.0).sum();
            let plain: usize = pieces.iter().map(|p| p.1 - p.0).sum();
            crate::askwhy::finals(all - plain);
        }
        bytes += self.update_pieces(&pieces)?;
        Ok(Some(bytes))
    }

    /// Brings `pieces` (in order, apart; each with the gap of
    /// [`Shadow::update`] it lies in) up to date as [`Shadow::update_free`]
    /// does, where the rest of their gaps is final ranges just brought up
    /// to date. The pieces of a gap whose pages meet are one asking of the
    /// write watch or the guards; a final range that covers a whole page
    /// between two pieces splits them, and its pages are not asked about. A
    /// page is noted copied if its gap holds all of it that is in the copy:
    /// the bytes of it outside the pieces are final and in the copy.
    pub(super) fn update_pieces(&self, pieces: &[(usize, usize, (usize, usize))]) -> Result<Refreshed, StagingOom> {
        let mut bytes = Refreshed::default();
        let mut i = 0;
        while i < pieces.len() {
            let span = pieces[i].2;
            let mut k = i + 1;
            while k < pieces.len() && pieces[k].2 == span && pieces[k].0 / PAGE <= (pieces[k - 1].1 - 1) / PAGE + 1 {
                k += 1;
            }
            let group: Vec<(usize, usize)> = pieces[i..k].iter().map(|&(a, b, _)| (a, b)).collect();
            i = k;
            let (first, last) = (group[0].0, group[group.len() - 1].1);
            if self.watched.load(Ordering::Relaxed) != NOT_WATCHED {
                #[cfg(feature = "diagnostics")]
                let asking = std::time::Instant::now();
                if let Some((now, written)) = crate::watch::writes(first, last) {
                    self.watched.store(1, Ordering::Relaxed);
                    #[cfg(feature = "diagnostics")]
                    {
                        crate::watch::observe(first, last);
                        let us = asking.elapsed().as_micros() as u64;
                        crate::regions::asked(first, us);
                        crate::askwhy::asked(first, last, us);
                    }
                    let copied = self.copy_stale_pieces(&group, span, now, &written)?;
                    #[cfg(feature = "diagnostics")]
                    {
                        use crate::copystat::{C, add};
                        let asked: usize = group.iter().map(|r| r.1 - r.0).sum();
                        add(C::Checked, asked as u64);
                        add(C::Unchanged, asked.saturating_sub(copied.bytes) as u64);
                    }
                    bytes += copied;
                    continue;
                }
                self.watched.store(NOT_WATCHED, Ordering::Relaxed);
            }
            // Not watched (or nothing asked): copied whole.
            for &(a, b) in &group {
                bytes += self.update_free(a, b)?;
            }
        }
        Ok(bytes)
    }

    /// [`Shadow::copy_stale`] of the pieces of one asking (in order, apart,
    /// in the gap `span`): which pages are stale is decided for all of
    /// them before any page is noted, so a page two pieces share is copied
    /// in both; a page is noted copied at `now` if `span` holds all of it
    /// that is in the copy.
    pub(super) fn copy_stale_pieces(&self, pieces: &[(usize, usize)], span: (usize, usize), now: u64, written: &[(usize, u64)]) -> Result<Refreshed, StagingOom> {
        let base = self.start as usize / PAGE;
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let first = pieces[0].0 / PAGE;
        let last = (pieces[pieces.len() - 1].1 - 1) / PAGE;
        let mut copied = self.copied.lock().unwrap_or_else(|e| e.into_inner());
        let mut writes = written.iter().skip_while(|&&(p, _)| p < first).peekable();
        // Per page of the pieces: stale, and why.
        let mut stale: Vec<Option<bool>> = Vec::with_capacity(last + 1 - first);
        for page in first..=last {
            let write = match writes.peek() {
                Some(&&(p, w)) if p == page => {
                    writes.next();
                    w
                }
                _ => 0,
            };
            let at = copied[page - base];
            if at == 0 || write > at {
                stale.push(Some(at == 0));
            } else {
                stale.push(None);
            }
        }
        let mut pending = vec![0usize; last + 1 - first];
        for &(a, b) in pieces {
            for page in a / PAGE..=(b - 1) / PAGE {
                if stale[page - first].is_some() {
                    pending[page - first] += 1;
                }
            }
        }
        let mut bytes = Refreshed::default();
        for &(a, b) in pieces {
            let mut run: Option<usize> = None;
            let (lo, hi) = (a / PAGE, (b - 1) / PAGE);
            for page in lo..=hi + 1 {
                let is_stale = page <= hi && stale[page - first].is_some();
                #[cfg(feature = "diagnostics")]
                if let Some(Some(never)) = (page <= hi).then(|| stale[page - first]) {
                    let (x, y) = ((page * PAGE).max(a), ((page + 1) * PAGE).min(b));
                    crate::regions::why(x, y, if never { crate::regions::Why::First } else { crate::regions::Why::Written });
                    crate::askwhy::said(y - x);
                }
                if is_stale {
                    run.get_or_insert(page);
                } else if let Some(r) = run.take() {
                    let landed = self.copy((r * PAGE).max(a), (page * PAGE).min(b))?;
                    bytes += landed;
                    // A refused read keeps its pages pending, so neither loop notes them copied.
                    if landed.bytes().is_none() {
                        continue;
                    }
                    for p in r..page {
                        pending[p - first] -= 1;
                        if pending[p - first] == 0
                            && (p * PAGE).max(start) >= span.0
                            && ((p + 1) * PAGE).min(end) <= span.1
                        {
                            copied[p - base] = now;
                        }
                    }
                }
            }
        }
        for page in first..=last {
            if stale[page - first].is_some()
                && pending[page - first] == 0
                && (page * PAGE).max(start) >= span.0
                && ((page + 1) * PAGE).min(end) <= span.1
            {
                copied[page - base] = now;
            }
        }
        Ok(bytes)
    }
}

#[cfg(test)]
mod stamp_tests {
    use super::*;

    #[test]
    fn an_uploaded_copys_stamps_are_never_moved_by_merge_or_update() {
        let mut backing = vec![0x5Au8; 6 * PAGE];
        let raw = backing.as_mut_ptr() as usize;
        let start = (raw + PAGE - 1) & !(PAGE - 1);
        let mut copy_buf = vec![0u8; 4 * PAGE];
        let span = (start, start + 2 * PAGE);
        let unblocked = start + 2 * PAGE;
        let mut shadow = Shadow::new(
            vesuvite_gpu_abi::BufferId::from_parts(1, 1),
            copy_buf.as_mut_ptr(),
            0,
            start as u64,
            (4 * PAGE) as u64,
        );
        *shadow.watched.get_mut() = NOT_WATCHED;
        *shadow.before.lock().unwrap() = Some(vec![0u8; 4 * PAGE]);
        shadow.owned = true;
        shadow.copied.lock().unwrap().fill(7);
        shadow.mark_pending_unwatched_for_test(start, 2 * PAGE, 1);
        let stamps = |shadow: &Shadow| shadow.copied.lock().unwrap().clone();

        let mut runs = 8;
        let mut watch_calls = 0usize;
        let first_page = start / PAGE;
        assert_eq!(
            shadow.merge_under_writes_with(start, 2 * PAGE, &mut runs, |_, _| {
                watch_calls += 1;
                Some((99, vec![(first_page, 99)]))
            }),
            MergeOutcome::Clean
        );
        assert_eq!(watch_calls, 0);
        assert_eq!(shadow.update(unblocked, 2 * PAGE).ok(), Some(Refreshed::default()));
        assert!(stamps(&shadow).iter().all(|&at| at == 7));
        assert!(copy_buf[2 * PAGE..].iter().all(|&b| b == 0));

        shadow.owned = false;
        assert!(shadow.card.is_none());
        assert!(!shadow.merge_meets_staged(&[span]));
        assert_eq!(
            shadow.merge_under_writes_with(start, 2 * PAGE, &mut runs, |_, _| {
                watch_calls += 1;
                Some((99, vec![(first_page, 99)]))
            }),
            MergeOutcome::Stale(vec![span])
        );
        assert_eq!(watch_calls, 0, "NOT_WATCHED must return before consulting write watch");
        assert_eq!(runs, 8);
        assert!(stamps(&shadow).iter().all(|&at| at == 7));

        let refreshed = shadow.update(unblocked, 2 * PAGE).expect("unblocked mapped pages update when unowned");
        assert!(refreshed.bytes > 0, "removing owned guard must observably refresh unblocked pages");
        *shadow.watched.get_mut() = 1;
        assert_eq!(
            shadow.merge_under_writes_with(start, 2 * PAGE, &mut runs, |_, _| {
                watch_calls += 1;
                Some((99, vec![(first_page, 99)]))
            }),
            MergeOutcome::Clean
        );
        assert_eq!(watch_calls, 1, "removing NOT_WATCHED guard reaches write watch");
        assert_eq!(stamps(&shadow)[0], 99);
    }
}
