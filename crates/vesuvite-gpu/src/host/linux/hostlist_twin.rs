use vesuvite_core::faults::{FaultCounter, FaultKind, should_warn_pow2};

#[allow(unused_imports)]
use super::*;

use crate::askwhy::Names;

pub(super) const WIDE_FROM: usize = 4;

#[cfg(test)]
pub(super) type RunGathered = Arc<dyn Fn(Gathered) + Send + Sync>;

pub(super) type TryRunGathered = Arc<dyn Fn(&mut Gathered) -> Result<(), crate::shadow::StagingOom> + Send + Sync>;

/// One refresh of `len` bytes at `at`, `exact` or through the write watch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct RefreshOp {
    pub(super) exact: bool,
    /// Only a view slot's name asked for it ([`crate::askwhy::Ask::by_view_heap`]).
    pub(super) by_view_heap: bool,
    /// Which of its bytes are known to be read.
    pub(super) names: Names,
    pub(super) at: usize,
    pub(super) len: usize,
}

static FREED_SLOT_READS: FaultCounter = FaultCounter::new(FaultKind::Count, "gpu.lists", "freed_slot_reads_skipped")
    .what("refreshes whose read of title memory failed, of copies that only view slots the title has freed name: skipped, their lists sent");

static PASSED: FaultCounter = FaultCounter::new(FaultKind::Fault, "gpu.lists", "given_back_pages_passed")
    .what("refreshes of a copy's whole reach that left out pages given back to the system: loaded textures' beside the bytes a view names; the copy keeps what it had there");

static PASSED_READ_ON: FaultCounter = FaultCounter::new(FaultKind::Fault, "gpu.lists", "given_back_pages_in_reach")
    .what("of given_back_pages_passed, those of a root view with no size, which may read on into them and then sees old bytes");

static MISSING: FaultCounter = FaultCounter::new(FaultKind::Count, "gpu.lists", "missing_pages_passed")
    .what("refreshes that left out pages the title has no memory in, beside those it has: the copy keeps what it had there");

/// What a refresh came to, or that staging memory ran out.
type Took = Result<crate::shadow::Refreshed, crate::shadow::StagingOom>;

impl RefreshOp {
    /// It again after it `came` to that, by the parts that can be read: a refresh reaches past what a view names, to a window's end or over all of it, and one page that is not there has the whole run it is in left out. Pages the title has no memory in are left out for every view, as nothing is read there; those that were given back, loaded textures' beside whose content went to the system, only where no byte is known to be read that is gone. None where it is no use.
    fn by_parts(&self, came: crate::shadow::Refreshed, take: impl Fn(usize, usize) -> Took) -> Option<Took> {
        let whole = (self.at, self.at.saturating_add(self.len));
        let kept = if came.faulted { self.beside_given_back(whole)? } else { vec![whole] };
        let there: Vec<_> = kept.iter().flat_map(|&(a, b)| crate::titleread::committed_in(a, b)).collect();
        if there == [whole] {
            return None;
        }
        if there != kept {
            MISSING.hit();
        }
        let mut all = crate::shadow::Refreshed { bytes: came.bytes, ..Default::default() };
        for (a, b) in there {
            match take(a, b - a) {
                Ok(took) => all += took,
                Err(oom) => return Some(Err(oom)),
            }
        }
        Some(Ok(all))
    }

    /// The parts of `whole` that were not given back; None if that is all of it, or a byte is known to be read that was.
    fn beside_given_back(&self, whole: (usize, usize)) -> Option<Vec<(usize, usize)>> {
        if self.names == Names::All || (self.names == Names::First && crate::titlepages::discarded_meets(self.at, self.at + 1)) {
            return None;
        }
        let kept = crate::titlepages::kept(whole.0, whole.1);
        if kept == [whole] {
            return None;
        }
        let mut passed = PASSED.hit();
        if self.names == Names::First {
            passed = passed.min(PASSED_READ_ON.hit());
        }
        if should_warn_pow2(passed) {
            let left_out = self.len - kept.iter().map(|(a, b)| b - a).sum::<usize>();
            tracing::warn!(address = format_args!("{:#x}", self.at), len = self.len, left_out, names = ?self.names, passed, "a copy reaches over title pages given back to the system, beside what its views name; they are left out (counted; said at each count that doubles)");
        }
        Some(kept)
    }

    /// Whether the failed read of `copy` refuses no list: the title freed every view slot that names it, and may have given the memory back since.
    fn excused(&self, copy: &crate::shadow::Shadow) -> bool {
        if !self.by_view_heap || !crate::descriptor::only_freed_slots_name(copy) {
            return false;
        }
        if FREED_SLOT_READS.hit() == 1 {
            tracing::warn!(
                address = format_args!("{:#x}", self.at),
                len = self.len,
                "a copy that only freed view slots name could not be read again; it keeps its old bytes and its lists are sent (said once; counted)"
            );
        }
        true
    }
}

pub(super) struct Gathered {
    pub(super) shadow: Arc<crate::shadow::Shadow>,
    pub(super) ops: Vec<RefreshOp>,
    /// The lists, by index in the batch, whose steps asked for these refreshes.
    pub(super) lists: Vec<usize>,
    /// A refresh run so far faulted ([`crate::shadow::Refreshed::faulted`]) and was not excused: its lists may not be submitted.
    pub(super) faulted: bool,
}

#[derive(Default)]
pub(super) struct RefreshBatch {
    gathered: Vec<Gathered>,
    index: FastMap<usize, usize>,
    /// The lists, by index in the batch, a refresh of which faulted.
    refused: Vec<usize>,
}

#[derive(Default)]
pub(super) struct RefreshCursor {
    pub(super) next_step: usize,
    pub(super) pending: RefreshBatch,
    pub(super) ran_title_step: bool,
}

/// Runs the gathered refreshes, a fault latched on `gathered` across a staging OOM's retry.
fn run_gathered(gathered: &mut Gathered) -> Result<(), crate::shadow::StagingOom> {
    let mut done = 0usize;
    for op in &gathered.ops {
        let take = |at: usize, len: usize| {
            if op.exact {
                gathered.shadow.take_exact(&[(at, at.saturating_add(len))]).map(|(_, refreshed, _)| refreshed)
            } else {
                gathered.shadow.update(at, len)
            }
        };
        let mut res = take(op.at, op.len);
        if let Ok(came) = res
            && (came.faulted || came.skipped)
            && let Some(parts) = op.by_parts(came, take)
        {
            res = parts;
        }
        match res {
            Ok(refreshed) => gathered.faulted |= refreshed.faulted && !op.excused(&gathered.shadow),
            Err(oom) => {
                gathered.ops.drain(..done);
                return Err(oom);
            }
        }
        done += 1;
    }
    gathered.ops.clear();
    Ok(())
}

/// Runs a title step; false where a fill's read of title memory was refused (counted on X1 by `copy_mapped`), its scratch not to be submitted.
fn run_title_step(step: &LinuxStep) -> bool {
    match step {
        LinuxStep::Copy(dst, src, len) => {
            copy_mapped(*dst as *mut u8, *src as *const u8, *len, true);
            crate::watch::wrote(*dst, *len);
            true
        }
        LinuxStep::Fill(dst, src, len) => copy_mapped(*dst as *mut u8, *src as *const u8, *len, false),
        LinuxStep::GpuWrite(shadow, addr, len) => {
            shadow.writing(*addr, *len);
            true
        }
        LinuxStep::Refresh(..) | LinuxStep::Exact(..) => true,
    }
}

/// What one step of a list did before its submission ([`RefreshBatch::try_step`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Stepped {
    /// Gathered into the batch of refreshes.
    Gathered,
    /// A title step ran.
    Title,
    /// A title step ran and its read was refused: the list may not be submitted.
    Refused,
}

impl RefreshBatch {
    fn add(&mut self, shadow: &Arc<crate::shadow::Shadow>, op: RefreshOp, list: usize) {
        let key = Arc::as_ptr(shadow) as usize;
        let at = *self.index.entry(key).or_insert_with(|| {
            self.gathered.push(Gathered { shadow: shadow.clone(), ops: Vec::new(), lists: Vec::new(), faulted: false });
            self.gathered.len() - 1
        });
        let g = &mut self.gathered[at];
        match g.ops.last_mut() {
            // The same refresh asked by a view slot's name, then by a bind.
            Some(last) if last.by_view_heap && !op.by_view_heap && *last == (RefreshOp { by_view_heap: true, ..op }) => *last = op,
            _ => g.ops.push(op),
        }
        if g.lists.last() != Some(&list) {
            g.lists.push(list);
        }
    }

    /// The lists of a refresh run to the end: refused where one of its reads faulted.
    fn ran(refused: &mut Vec<usize>, gathered: &Gathered) {
        if gathered.faulted {
            refused.extend_from_slice(&gathered.lists);
        }
    }

    /// The lists, by index in the batch, a refresh of which faulted, once all ran.
    pub(super) fn take_refused(&mut self) -> Vec<usize> {
        std::mem::take(&mut self.refused)
    }

    fn restore(&mut self, items: Vec<Gathered>) {
        self.gathered = items;
        self.index.clear();
        for (i, g) in self.gathered.iter().enumerate() {
            self.index.insert(Arc::as_ptr(&g.shadow) as usize, i);
        }
    }

    fn try_flush_one(
        &mut self,
        shadow: &Arc<crate::shadow::Shadow>,
        run: &TryRunGathered,
    ) -> Result<(), crate::shadow::StagingOom> {
        let Some(&at) = self.index.get(&(Arc::as_ptr(shadow) as usize)) else {
            return Ok(());
        };
        run(&mut self.gathered[at])?;
        self.index.remove(&(Arc::as_ptr(shadow) as usize));
        let done = self.gathered.swap_remove(at);
        Self::ran(&mut self.refused, &done);
        if let Some(moved) = self.gathered.get(at) {
            self.index.insert(Arc::as_ptr(&moved.shadow) as usize, at);
        }
        Ok(())
    }

    pub(super) fn try_flush(&mut self, run: &TryRunGathered) -> Result<(), crate::shadow::StagingOom> {
        self.index.clear();
        let items = std::mem::take(&mut self.gathered);
        if items.len() >= WIDE_FROM {
            let failed: Arc<Mutex<Vec<Gathered>>> = Arc::new(Mutex::new(Vec::new()));
            let refused: Arc<Mutex<Vec<usize>>> = Arc::new(Mutex::new(Vec::new()));
            let jobs: Vec<Box<dyn FnOnce() + Send>> = items
                .into_iter()
                .map(|mut gathered| {
                    let run = run.clone();
                    let (failed, refused) = (failed.clone(), refused.clone());
                    Box::new(move || {
                        if run(&mut gathered).is_err() {
                            failed.lock().unwrap_or_else(|e| e.into_inner()).push(gathered);
                        } else {
                            Self::ran(&mut refused.lock().unwrap_or_else(|e| e.into_inner()), &gathered);
                        }
                    }) as Box<dyn FnOnce() + Send>
                })
                .collect();
            crate::shadow::wide_run(jobs);
            self.refused.append(&mut refused.lock().unwrap_or_else(|e| e.into_inner()));
            let mut leftover = failed.lock().unwrap_or_else(|e| e.into_inner());
            if !leftover.is_empty() {
                self.restore(std::mem::take(&mut *leftover));
                return Err(crate::shadow::StagingOom);
            }
            Ok(())
        } else {
            let mut iter = items.into_iter();
            while let Some(mut gathered) = iter.next() {
                if run(&mut gathered).is_err() {
                    let mut leftover = Vec::with_capacity(1 + iter.len());
                    leftover.push(gathered);
                    leftover.extend(iter);
                    self.restore(leftover);
                    return Err(crate::shadow::StagingOom);
                }
                Self::ran(&mut self.refused, &gathered);
            }
            Ok(())
        }
    }

    /// Runs or gathers one step of list `list` (its index in the batch).
    fn try_step(
        &mut self,
        step: &LinuxStep,
        list: usize,
        run: &TryRunGathered,
        title_step: &mut impl FnMut(&LinuxStep) -> bool,
    ) -> Result<Stepped, crate::shadow::StagingOom> {
        let ran = |landed: bool| if landed { Stepped::Title } else { Stepped::Refused };
        match step {
            LinuxStep::Refresh(shadow, addr, len, ask) => {
                self.add(shadow, RefreshOp { exact: false, by_view_heap: ask.by_view_heap(), names: ask.names(), at: *addr, len: *len }, list);
                Ok(Stepped::Gathered)
            }
            LinuxStep::Exact(shadow, addr, len, ask) => {
                self.add(shadow, RefreshOp { exact: true, by_view_heap: ask.by_view_heap(), names: ask.names(), at: *addr, len: *len }, list);
                Ok(Stepped::Gathered)
            }
            LinuxStep::GpuWrite(shadow, ..) => {
                self.try_flush_one(shadow, run)?;
                Ok(ran(title_step(step)))
            }
            LinuxStep::Copy(..) | LinuxStep::Fill(..) => {
                self.try_flush(run)?;
                Ok(ran(title_step(step)))
            }
        }
    }

    #[cfg(test)]
    pub(super) fn flush(&mut self, run: &RunGathered) {
        let run = run.clone();
        let wrapped: TryRunGathered = Arc::new(move |g: &mut Gathered| {
            let ops = std::mem::take(&mut g.ops);
            run(Gathered { shadow: g.shadow.clone(), ops, lists: g.lists.clone(), faulted: false });
            Ok(())
        });
        let _ = self.try_flush(&wrapped);
    }

    #[cfg(test)]
    pub(super) fn step(&mut self, step: &LinuxStep, run: &RunGathered, title_step: &mut impl FnMut(&LinuxStep)) {
        let run = run.clone();
        let wrapped: TryRunGathered = Arc::new(move |g: &mut Gathered| {
            let ops = std::mem::take(&mut g.ops);
            run(Gathered { shadow: g.shadow.clone(), ops, lists: g.lists.clone(), faulted: false });
            Ok(())
        });
        let _ = self.try_step(step, 0, &wrapped, &mut |s: &LinuxStep| {
            title_step(s);
            true
        });
    }
}

/// Runs the lists' steps from `cursor` on; a title step whose read was refused, or a refresh whose read faulted, poisons its list ([`RecordFault::TitleReadRefused`]), which the submission then refuses.
fn run_lists_before_submit(
    lists: &[&HostList],
    mut cursor: RefreshCursor,
    run: &TryRunGathered,
    title_step: &mut impl FnMut(&LinuxStep) -> bool,
) -> Result<(), RefreshCursor> {
    let mut idx = 0usize;
    for (at, l) in lists.iter().enumerate() {
        let d = l.deferred.lock().unwrap_or_else(|e| e.into_inner());
        for step in &d.steps {
            if idx < cursor.next_step {
                idx += 1;
                continue;
            }
            match cursor.pending.try_step(step, at, run, title_step) {
                Ok(stepped) => {
                    cursor.ran_title_step |= stepped != Stepped::Gathered;
                    if stepped == Stepped::Refused {
                        l.fail(RecordFault::TitleReadRefused);
                    }
                    cursor.next_step = idx + 1;
                }
                Err(_) => return Err(cursor),
            }
            idx += 1;
        }
    }
    if cursor.pending.try_flush(run).is_err() {
        return Err(cursor);
    }
    for at in cursor.pending.take_refused() {
        lists[at].fail(RecordFault::TitleReadRefused);
    }
    Ok(())
}

pub(super) fn run_before_submit_batch(lists: &[&HostList], cursor: RefreshCursor) -> Result<(), RefreshCursor> {
    run_lists_before_submit(lists, cursor, &(Arc::new(run_gathered) as TryRunGathered), &mut run_title_step)
}

pub(super) struct AskOnce(bool);

impl Drop for AskOnce {
    fn drop(&mut self) {
        if self.0 {
            crate::watch::ask_once_end();
        }
    }
}

/// Into `ranges`: per copy, the span of the ranges `lists` refresh through the write watch.
fn asked_step_ranges(
    lists: &[&HostList],
    spans: &mut FastMap<usize, (usize, usize)>,
    ranges: &mut Vec<(usize, usize)>,
) {
    spans.clear();
    ranges.clear();
    for l in lists {
        let d = l.deferred.lock().unwrap_or_else(|e| e.into_inner());
        for step in &d.steps {
            if let LinuxStep::Refresh(shadow, address, len, _) = step
                && !shadow.unwatched()
            {
                let end = address.saturating_add(*len);
                let span = spans.entry(Arc::as_ptr(shadow) as usize).or_insert((*address, end));
                *span = (span.0.min(*address), span.1.max(end));
            }
        }
    }
    ranges.extend(spans.values().copied());
}

/// Into `ranges`: per copy, the span of the ranges `lists` refresh through the write watch, then the watched buffer objects' spans (`crate::shadow::watched_ranges`).
#[allow(dead_code)]
pub(super) fn asked_ranges(lists: &[&HostList], ranges: &mut Vec<(usize, usize)>) {
    let mut spans: FastMap<usize, (usize, usize)> = FastMap::default();
    asked_step_ranges(lists, &mut spans, ranges);
    crate::shadow::watched_ranges(ranges);
}

pub(super) fn ask_once_for_steps(lists: &[&HostList], has_steps: bool) -> AskOnce {
    struct AskScratch {
        spans: FastMap<usize, (usize, usize)>,
        steps: Vec<(usize, usize)>,
    }
    thread_local! {
        static ASK_SCRATCH: std::cell::RefCell<AskScratch> = std::cell::RefCell::new(AskScratch {
            spans: FastMap::default(),
            steps: Vec::new(),
        });
    }
    ASK_SCRATCH.with(|cell| {
        let mut scratch = cell.borrow_mut();
        let gather = Instant::now();
        let watched = crate::shadow::watched_index();
        if has_steps {
            let AskScratch { spans, steps } = &mut *scratch;
            asked_step_ranges(lists, spans, steps);
        } else {
            scratch.steps.clear();
        }
        super::execute::record_prep_subphase(super::execute::PrepPhase::AskRanges, gather.elapsed());
        let (watched_gen, watched_pages, watched_bytes): (u64, &[(usize, usize)], &[(usize, usize)]) = match &watched {
            Some(index) => (index.generation(), index.page_ranges(), index.ranges()),
            None => (0, &[], &[]),
        };
        if watched_pages.is_empty() && scratch.steps.is_empty() {
            return AskOnce(false);
        }
        crate::watch::ask_once_cached(watched_gen, watched_pages, watched_bytes, &scratch.steps);
        AskOnce(true)
    })
}

#[cfg(test)]
mod refresh_tests {
    #[test]
    fn a_refused_fill_poisons_only_its_own_list_and_leaves_its_scratch_alone() {
        use super::{Gathered, HostList, LinuxStep, RecordFault, RefreshCursor, TryRunGathered, run_lists_before_submit, run_title_step};
        use vesuvite_gpu_abi::CmdListHandle;
        use std::sync::Arc;

        let (mut bad_scratch, mut good_scratch) = ([0xA5u8; 8], [0xA5u8; 8]);
        let source = [7u8; 8];
        let bad = HostList::new(CmdListHandle::from_parts(0x7501, 1));
        bad.deferred.lock().unwrap().steps = vec![LinuxStep::Fill(bad_scratch.as_mut_ptr() as usize, 0x100, 8)];
        let good = HostList::new(CmdListHandle::from_parts(0x7502, 1));
        good.deferred.lock().unwrap().steps = vec![LinuxStep::Fill(good_scratch.as_mut_ptr() as usize, source.as_ptr() as usize, 8)];
        let run: TryRunGathered = Arc::new(|g: &mut Gathered| {
            g.ops.clear();
            Ok(())
        });
        let mut title = run_title_step;
        assert!(run_lists_before_submit(&[&bad, &good], RefreshCursor::default(), &run, &mut title).is_ok(), "a refused read is no staging OOM");
        assert_eq!(bad.fault_with(None), Some(RecordFault::TitleReadRefused), "the refusal reaches list admission");
        assert_eq!(good.fault_with(None), None);
        assert_eq!(bad_scratch, [0xA5; 8], "no zeros, no prefix");
        assert_eq!(good_scratch, source);
        assert!(!run_title_step(&LinuxStep::Fill(bad_scratch.as_mut_ptr() as usize, 0x100, 8)));
    }

    /// A list's use of the view heap's buffers stands behind its own writes, and behind those of the lists ahead of it.
    #[test]
    fn a_refresh_behind_declared_card_writes_leaves_their_bytes_and_brings_the_rest() {
        use super::{HostList, LinuxStep, RefreshCursor, TryRunGathered, run_gathered, run_lists_before_submit, run_title_step};
        use crate::askwhy::{Ask, Who};
        use vesuvite_gpu_abi::{BufferId, CmdListHandle};
        use std::sync::Arc;

        let title = vec![7u8; 64];
        // The write notes a snapshot for the whole process, which the next submission of any test takes: both of its ends stay for good.
        let held = Vec::leak(vec![0u8; 64]);
        let (at, on_card) = (title.as_ptr() as usize, held.as_mut_ptr() as usize);
        let copy = Arc::new(crate::shadow::Shadow::mapped_for_test(BufferId::from_parts(0x7507, 1), held.as_mut_ptr(), at as u64, 64));
        std::mem::forget(copy.clone());
        let heap_views = |list: &HostList| list.refresh_heap_shadows(&[copy.clone()], Ask::sizeless(Who::HeapViews));
        let [writes, reads] = [0x7508, 0x7509].map(|id| HostList::new(CmdListHandle::from_parts(id, 1)));
        writes.defer_refresh(&copy, at + 16, 16, Ask::sizeless(Who::Fill));
        writes.defer_gpu_write(&copy, at + 16, 16);
        heap_views(&writes);
        heap_views(&reads);
        let mut seen_by_writer = [0u8; 16];
        let mut title_step = |step: &LinuxStep| {
            let ran = run_title_step(step);
            if let LinuxStep::GpuWrite(_, from, len) = step {
                // SAFETY: inside `held`, whose bytes only this thread touches; the card's shaders, in the test's place.
                let card = unsafe { std::slice::from_raw_parts_mut((on_card + from - at) as *mut u8, *len) };
                seen_by_writer.copy_from_slice(card);
                card.fill(9);
            }
            ran
        };
        let run: TryRunGathered = Arc::new(run_gathered);
        assert!(run_lists_before_submit(&[&writes, &reads], RefreshCursor::default(), &run, &mut title_step).is_ok());
        assert_eq!(seen_by_writer, [7; 16], "what the title wrote is there before the shaders write");
        // SAFETY: as above.
        let now = unsafe { std::slice::from_raw_parts(on_card as *const u8, 64) };
        assert_eq!((&now[..16], &now[16..32], &now[32..]), (&[7; 16][..], &[9; 16][..], &[7; 32][..]));
    }

    #[test]
    fn a_faulted_refresh_poisons_the_list_that_asked_for_it_and_leaves_the_copy_whole() {
        use super::{HostList, LinuxStep, RecordFault, RefreshCursor, TryRunGathered, run_gathered, run_lists_before_submit, run_title_step};
        use crate::askwhy::{Ask, Who};
        use crate::titleread::Readout;
        use vesuvite_gpu_abi::{BufferId, CmdListHandle};
        use std::sync::Arc;

        fn prefix_then_fault(_: usize, into: &mut [u8]) -> Readout {
            into[..2].copy_from_slice(&[0xDE, 0xAD]);
            Readout::Unreadable
        }
        fn released(_: usize, into: &mut [u8]) -> Readout {
            into.fill(0x11);
            Readout::Released
        }

        let title = vec![7u8; 64];
        let mut held = vec![0xA5u8; 64];
        let at = title.as_ptr() as usize;
        let copy = Arc::new(crate::shadow::Shadow::mapped_for_test(BufferId::from_parts(0x7503, 1), held.as_mut_ptr(), at as u64, 64));
        let refresh = || LinuxStep::Refresh(copy.clone(), at, 64, Ask::sizeless(Who::Fill));
        let run: TryRunGathered = Arc::new(run_gathered);
        let mut title_step = run_title_step;
        let asks = HostList::new(CmdListHandle::from_parts(0x7504, 1));
        asks.deferred.lock().unwrap().steps = vec![refresh()];
        let other = HostList::new(CmdListHandle::from_parts(0x7505, 1));
        let ran = crate::shadow::with_test_read(prefix_then_fault, || {
            run_lists_before_submit(&[&other, &asks], RefreshCursor::default(), &run, &mut title_step).is_ok()
        });
        assert!(ran, "a faulted read is no staging OOM");
        assert_eq!(asks.fault_with(None), Some(RecordFault::TitleReadRefused), "the refresh's fault reaches list admission");
        assert_eq!(other.fault_with(None), None, "only the list that asked for the refresh");
        assert!(held.iter().all(|&b| b == 0xA5), "no prefix of the faulted read reached the copy the list reads");

        let later = HostList::new(CmdListHandle::from_parts(0x7506, 1));
        later.deferred.lock().unwrap().steps = vec![refresh()];
        let ran = crate::shadow::with_test_read(released, || {
            run_lists_before_submit(&[&later], RefreshCursor::default(), &run, &mut title_step).is_ok()
        });
        assert!(ran);
        assert_eq!(later.fault_with(None), None, "a released range is skipped, not a fault");
        assert!(held.iter().all(|&b| b == 0xA5));
    }

    /// A page of the first 64 KiB block has no memory, one of the third is given back.
    #[test]
    fn a_copy_over_a_hole_has_what_is_written_beside_it() {
        use super::{HostList, LinuxStep, MISSING, PASSED, RecordFault, RefreshCursor, TryRunGathered, run_gathered, run_lists_before_submit, run_title_step};
        use crate::askwhy::{Ask, Who};
        use crate::pager::CommitMap;
        use vesuvite_gpu_abi::{BufferId, CmdListHandle};
        use std::sync::Arc;

        if !crate::test_child::run_in_isolated_child_with("VSV_TEST_HOLE", "host::linux::hostlist_twin::refresh_tests::a_copy_over_a_hole_has_what_is_written_beside_it", |_| ()) {
            return;
        }
        const PAGE: usize = 0x1000;
        const PAGES: usize = 64;
        let title = vec![7u8; (PAGES + 16) * PAGE].leak();
        let at = (title.as_ptr() as usize).next_multiple_of(16 * PAGE);
        let map: &'static CommitMap = Box::leak(Box::new(CommitMap::new(at, PAGE, PAGES as u32)));
        assert!(map.commit_range(at, PAGES * PAGE, |_, _| true));
        assert!(map.decommit_range(at + 5 * PAGE, PAGE, || true));
        crate::titleread::track(map);
        let run: TryRunGathered = Arc::new(run_gathered);
        let mut held = vec![0xA5u8; PAGES * PAGE];
        let copy = Arc::new(crate::shadow::Shadow::mapped_for_test(BufferId::from_parts(0x7509, 1), held.as_mut_ptr(), at as u64, (PAGES * PAGE) as u64));
        let refresh = |exact: bool, ask: Ask| {
            let list = HostList::new(CmdListHandle::from_parts(0x750A, 1));
            let step = if exact { LinuxStep::Exact } else { LinuxStep::Refresh };
            list.deferred.lock().unwrap().steps = vec![step(copy.clone(), at, PAGES * PAGE, ask)];
            assert!(run_lists_before_submit(&[&list], RefreshCursor::default(), &run, &mut run_title_step).is_ok());
            list.fault_with(None)
        };
        let held = held.as_ptr();
        // SAFETY: the copy's memory, which nothing writes meanwhile.
        let page = |n: usize| unsafe { held.add(n * PAGE + 9).read_volatile() };
        // SAFETY: the test's own memory.
        let writes = |byte: u8| unsafe { std::ptr::write_bytes(at as *mut u8, byte, PAGES * PAGE) };
        // Beside a hole alone, for a view of a known size too, through the watch and by its size.
        for (i, (exact, ask)) in [(false, Ask::sizeless(Who::HeapViews)), (false, Ask::sized(Who::TableCbv, (PAGES * PAGE) as u64)), (true, Ask::sizeless(Who::RootCbv))].into_iter().enumerate() {
            let byte = 10 + i as u8;
            writes(byte);
            let missing = MISSING.get();
            assert_eq!(refresh(exact, ask), None);
            assert_eq!([4, 5, 6, 20, 63].map(page), [byte, 0xA5, byte, byte, byte], "all but the page without memory");
            assert_eq!(MISSING.get(), missing + 1);
        }
        assert_eq!(PASSED.get(), 0);
        // A block given back too.
        let gone = at + 33 * PAGE;
        crate::titlepages::registry().discard(&[(gone, gone + PAGE)], |_, _| true);
        writes(20);
        let missing = MISSING.get();
        assert_eq!(refresh(false, Ask::sizeless(Who::HeapViews)), None);
        assert_eq!([4, 5, 6, 32, 33, 34, 63].map(page), [20, 0xA5, 20, 20, 12, 20, 20]);
        assert_eq!((PASSED.get(), MISSING.get()), (1, missing + 1));
        assert_eq!(refresh(false, Ask::sized(Who::TableCbv, (PAGES * PAGE) as u64)), Some(RecordFault::TitleReadRefused), "a byte it names is gone");
        crate::titlepages::ended(gone, gone + PAGE);
        // With nothing missing there is no second read.
        assert!(map.commit_range(at + 5 * PAGE, PAGE, |_, _| true));
        writes(30);
        let missing = MISSING.get();
        assert_eq!(refresh(false, Ask::sizeless(Who::HeapViews)), None);
        assert!((0..PAGES).all(|n| page(n) == 30));
        assert_eq!(MISSING.get(), missing);
    }

    /// A copy of four pages, the second given back to the system.
    #[test]
    fn a_copy_that_reaches_over_given_back_pages_refuses_only_what_names_one() {
        use super::{HostList, LinuxStep, RecordFault, RefreshCursor, TryRunGathered, run_gathered, run_lists_before_submit, run_title_step};
        use crate::askwhy::{Ask, Who};
        use vesuvite_gpu_abi::{BufferId, CmdListHandle};
        use std::sync::Arc;

        const PAGE: usize = 0x1000;
        let title = vec![7u8; 5 * PAGE];
        let at = (title.as_ptr() as usize).next_multiple_of(PAGE);
        let run: TryRunGathered = Arc::new(run_gathered);
        let held = |address: usize, len: usize, ask: Ask| {
            let mut held = vec![0xA5u8; 4 * PAGE];
            let copy = Arc::new(crate::shadow::Shadow::mapped_for_test(BufferId::from_parts(0x7507, 1), held.as_mut_ptr(), at as u64, 4 * PAGE as u64));
            let list = HostList::new(CmdListHandle::from_parts(0x7508, 1));
            list.deferred.lock().unwrap().steps = vec![LinuxStep::Refresh(copy, address, len, ask)];
            assert!(run_lists_before_submit(&[&list], RefreshCursor::default(), &run, &mut run_title_step).is_ok());
            let pages: Vec<u8> = held.chunks(PAGE).map(|page| if page.iter().all(|&b| b == page[0]) { page[0] } else { 0 }).collect();
            (list.fault_with(None), pages)
        };
        let gone = at + PAGE;
        crate::titlepages::registry().discard(&[(gone, gone + PAGE)], |_, _| true);
        let refused = Some(RecordFault::TitleReadRefused);
        let whole = held(at, 4 * PAGE, Ask::sizeless(Who::HeapViews));
        let root = held(at, 4 * PAGE, Ask::sizeless(Who::RootSrv));
        let root_there = held(gone, 3 * PAGE, Ask::sizeless(Who::RootSrv));
        let sized = held(at, 2 * PAGE, Ask::sized(Who::HeapViews, 2 * PAGE as u64));
        let beside = held(at + 2 * PAGE, PAGE, Ask::sized(Who::TableCbv, PAGE as u64));
        crate::titlepages::ended(gone, gone + PAGE);
        assert_eq!(whole, (None, vec![7, 0xA5, 7, 7]), "all but the page that is gone");
        assert_eq!(root, (None, vec![7, 0xA5, 7, 7]), "its first byte is there");
        assert_eq!(root_there.0, refused, "its first byte is gone");
        assert_eq!(sized.0, refused, "a byte it names is gone");
        assert_eq!(beside, (None, vec![0xA5, 0xA5, 7, 0xA5]));
        assert_eq!(held(at, 4 * PAGE, Ask::sizeless(Who::HeapViews)), (None, vec![7; 4]), "once the title has the page again");
        assert_eq!(held(at, 4 * PAGE, Ask::sizeless(Who::RootCbv)), (None, vec![7; 4]));
    }

    #[test]
    fn resumable_batch_pauses_before_title_step_on_oom_and_does_not_replay_completed_steps() {
        use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
        use super::{Gathered, HostList, LinuxStep, RefreshCursor, TryRunGathered, WIDE_FROM, run_lists_before_submit};
        use crate::askwhy::{Ask, Who};
        use crate::shadow::{Shadow, StagingOom};
        use vesuvite_gpu_abi::{BufferId, CmdListHandle};
        use std::sync::{Arc, Mutex};

        let make_shadow = |id: u32, start: u64| {
            Arc::new(Shadow::pieces(BufferId::from_parts(id, 1), 0, start, 0x1_0000))
        };
        let a = make_shadow(0x7401, 0x10_0000);
        let b = make_shadow(0x7402, 0x20_0000);
        let list = HostList::new(CmdListHandle::from_parts(0x7401, 1));
        list.deferred.lock().unwrap().steps = vec![
            LinuxStep::Refresh(a.clone(), 0x10_0000, 16, Ask::sizeless(Who::Fill)),
            LinuxStep::Copy(0x30_0000, 0x40_0000, 8),
            LinuxStep::Refresh(a.clone(), 0x10_0100, 16, Ask::sizeless(Who::Fill)),
            LinuxStep::GpuWrite(a.clone(), 0x10_0100, 16),
            LinuxStep::Refresh(b.clone(), 0x20_0000, 16, Ask::sizeless(Who::Fill)),
        ];

        let events = Arc::new(Mutex::new(Vec::<String>::new()));
        let fail_second = Arc::new(AtomicBool::new(true));
        let calls = Arc::new(AtomicUsize::new(0));
        let run: TryRunGathered = {
            let events = events.clone();
            let fail_second = fail_second.clone();
            let calls = calls.clone();
            Arc::new(move |g: &mut Gathered| {
                let n = calls.fetch_add(1, Ordering::Relaxed);
                if n == 1 && fail_second.swap(false, Ordering::AcqRel) {
                    events.lock().unwrap().push(format!("oom:{:#x}", g.ops[0].at));
                    return Err(StagingOom);
                }
                events.lock().unwrap().push(format!("run:{:#x}", g.ops[0].at));
                g.ops.clear();
                Ok(())
            })
        };
        let mut title = |step: &LinuxStep| {
            let label = match step {
                LinuxStep::Copy(..) => "copy",
                LinuxStep::Fill(..) => "fill",
                LinuxStep::GpuWrite(..) => "gpu_write",
                _ => "other",
            };
            events.lock().unwrap().push(format!("title:{label}"));
            true
        };

        let Err(cursor) = run_lists_before_submit(&[&list], RefreshCursor::default(), &run, &mut title) else {
            panic!("expected StagingOom pause before GpuWrite");
        };
        assert!(cursor.ran_title_step);
        assert_eq!(cursor.next_step, 3, "must pause before GpuWrite at index 3");
        assert_eq!(*events.lock().unwrap(), vec!["run:0x100000", "title:copy", "oom:0x100100"]);

        assert!(run_lists_before_submit(&[&list], cursor, &run, &mut title).is_ok(), "resume succeeds");
        assert_eq!(
            *events.lock().unwrap(),
            vec!["run:0x100000", "title:copy", "oom:0x100100", "run:0x100100", "title:gpu_write", "run:0x200000"]
        );

        let wide_shadows: Vec<Arc<Shadow>> = (0..WIDE_FROM as u32 + 2)
            .map(|i| make_shadow(0x7410 + i, 0x50_0000 + u64::from(i) * 0x1_0000))
            .collect();
        let wide_list = HostList::new(CmdListHandle::from_parts(0x7402, 1));
        wide_list.deferred.lock().unwrap().steps = wide_shadows
            .iter()
            .enumerate()
            .map(|(i, sh)| LinuxStep::Refresh(sh.clone(), 0x50_0000 + i * 0x1_0000, 16, Ask::sizeless(Who::Fill)))
            .collect();
        let target_addr = 0x50_0000 + 2 * 0x1_0000;
        let fail_target = Arc::new(AtomicBool::new(true));
        let wide_runs = Arc::new(Mutex::new(Vec::<usize>::new()));
        let wide_run: TryRunGathered = {
            let fail_target = fail_target.clone();
            let wide_runs = wide_runs.clone();
            Arc::new(move |g: &mut Gathered| {
                let addr = g.ops[0].at;
                if addr == target_addr && fail_target.swap(false, Ordering::AcqRel) {
                    return Err(StagingOom);
                }
                wide_runs.lock().unwrap().push(addr);
                g.ops.clear();
                Ok(())
            })
        };
        let Err(wide_cursor) = run_lists_before_submit(&[&wide_list], RefreshCursor::default(), &wide_run, &mut |_| true) else {
            panic!("expected wide flush StagingOom");
        };
        assert!(!wide_cursor.ran_title_step);
        assert_eq!(wide_runs.lock().unwrap().len(), wide_shadows.len() - 1);
        assert!(run_lists_before_submit(&[&wide_list], wide_cursor, &wide_run, &mut |_| true).is_ok(), "wide resume succeeds");
        let mut ran = wide_runs.lock().unwrap().clone();
        ran.sort_unstable();
        let expected: Vec<usize> = (0..wide_shadows.len()).map(|i| 0x50_0000 + i * 0x1_0000).collect();
        assert_eq!(ran, expected, "only the failed shadow is retried on resume");
    }

    /// The feed's lines are the card's from the list's submission on, so the list keeps what it writes until then, and a list used again starts with none.
    #[test]
    fn a_list_keeps_its_writes_of_the_heap_until_it_is_taken() {
        use super::{CmdListHandle, HostList};
        let l = HostList::new(CmdListHandle::from_parts(0x8220, 1));
        [(0x100, 0x200), (0x300, 0x340), (0x100, 0x200), (0x100, 0x180)].into_iter().for_each(|(from, to)| l.note_heap_write(from, to));
        let mut writes = vec![(1, 2)];
        l.take_heap_writes(&mut writes);
        assert_eq!(writes, [(1, 2), (0x100, 0x200), (0x300, 0x340), (0x100, 0x180)], "a view bound again is noted once");
        l.note_heap_write(0x100, 0x200);
        l.release();
        writes.clear();
        l.take_heap_writes(&mut writes);
        assert!(writes.is_empty(), "never sent");
    }

    #[test]
    fn shared_held_copy_set_stamps_read_in_once_per_flight_and_restamps_on_newer_submission() {
        use std::sync::Arc;
        use vesuvite_gpu_abi::{BufferId, CmdListHandle};
        use crate::askwhy::{Ask, Who};
        use crate::shadow::Shadow;
        use super::{HeldCopySet, HostList, InFlightSubmit};

        let copies: Vec<Arc<Shadow>> = (0..8u32)
            .map(|i| Arc::new(Shadow::pieces(BufferId::from_parts(0x8200 + i, 1), 0, 0x200_0000 + u64::from(i) * 0x1_0000, 0x1_0000)))
            .collect();
        let set = HeldCopySet::new(copies);
        let mut stamped = Vec::new();

        set.stamp_read_in_with(0, |_, s| stamped.push(s));
        assert!(stamped.is_empty());
        assert_eq!(set.stamped_submission(), 0);

        set.stamp_read_in_with(42, |_, s| stamped.push(s));
        assert_eq!(stamped.len(), 8);
        assert!(stamped.iter().all(|&s| s == 42));
        assert_eq!(set.stamped_submission(), 42);

        stamped.clear();
        set.stamp_read_in_with(42, |_, s| stamped.push(s));
        set.stamp_read_in_with(41, |_, s| stamped.push(s));
        assert!(stamped.is_empty());

        set.stamp_read_in_with(43, |_, s| stamped.push(s));
        assert_eq!(stamped.len(), 8);
        assert!(stamped.iter().all(|&s| s == 43));
        assert_eq!(set.stamped_submission(), 43);

        let lists: Vec<HostList> = (0..4u32)
            .map(|i| {
                let l = HostList::new(CmdListHandle::from_parts(0x8210 + i, 1));
                l.refresh_heap_copy_set(&set, &[], Ask::sizeless(Who::HeapViews));
                l
            })
            .collect();
        let mut flight = InFlightSubmit { submission: 99, ..InFlightSubmit::default() };
        let stamped: Vec<usize> = lists.iter().map(|l| l.take_for_flight(&mut flight)).collect();
        assert_eq!(stamped, [8, 0, 0, 0], "the first list stamps the set for all of them");
        assert_eq!(set.stamped_submission(), 99);
        for l in &lists {
            l.release();
        }
    }
}

/// Names a copy between a depth texture and its twin for `crate::frameorder`: both stand for the title's one texture.
pub(super) fn order_twin(list: &HostList, kind: &'static str, image: vesuvite_gpu_abi::ImageId, sub: [u32; 6], mips: u32, slices: u32) {
    use crate::frameorder::{Images, Touch, Via, host_image_place, ours};
    ours(list, kind, || {
        let part = match sub {
            [u32::MAX, 0, ..] => Images::WHOLE,
            [index, 0, ..] => Images { mips: (index % mips.max(1), 1), slices: (index / mips.max(1) % slices.max(1), 1), planes: (0, u32::MAX) },
            [mip, n, slice, count, plane, planes] => Images { mips: (mip, n), slices: (slice, count), planes: (plane, planes.max(1)) },
        };
        host_image_place(image, part).map(|place| Touch::new(place, Via::Copy, true, true)).into_iter().collect()
    });
}

impl HostList {
    pub(crate) fn layouts_submitted(&self, txn: &mut crate::resource::LayoutTxn, phase: u32) {
        let d = self.deferred.lock().unwrap_or_else(|e| e.into_inner());
        for (copy, sub, layout) in &d.entries {
            if let Some(copy) = copy.upgrade() {
                txn.stage(&copy, phase, *sub, *layout);
            }
        }
    }

    /// Hands over what the flight keeps, and gives the number of copies stamped: a set's only for the first list of the submission that holds it.
    pub(super) fn take_for_flight(&self, dst: &mut InFlightSubmit) -> usize {
        let submission = dst.submission;
        dst.named.push(self.named.take());
        let mut live = self.take_live();
        if live.serial() != 0 {
            crate::areas::list_sent(&mut live, submission);
            dst.lives.push(live);
        }
        let mut d = self.deferred.lock().unwrap_or_else(|e| e.into_inner());
        let d = &mut *d;
        d.first_uses.reuse();
        let mut stamped = d.copies_held.len();
        for set in &d.held_copy_sets {
            stamped += set.stamp_read_in(submission);
        }
        for sh in d.copies_held.values() {
            sh.note_read_in(submission);
        }
        d.write_gen.reuse();
        d.alias_gen.reuse();
        dst.backs.append(&mut d.backs);
        dst.writes.append(&mut d.writes);
        dst.texture_backs.append(&mut d.texture_backs);
        dst.readback_backs.append(&mut d.readback_backs);
        for step in d.steps.drain(..) {
            match step {
                LinuxStep::GpuWrite(sh, a, l) => {
                    d.retain.retain(&sh);
                    dst.gpu_writes.push((sh, a, l));
                }
                LinuxStep::Refresh(sh, _, _, _) | LinuxStep::Exact(sh, _, _, _) => {
                    d.retain.retain(&sh);
                    sh.note_read_in(submission);
                }
                LinuxStep::Copy(_, _, _) | LinuxStep::Fill(_, _, _) => {}
            }
        }
        dst.retain(d.retain.flight_ref());
        stamped
    }

    #[cfg(feature = "diagnostics")]
    pub(crate) fn barrier_marks(&self) -> std::sync::MutexGuard<'_, crate::barriers::Marks> {
        self.barrier_marks.lock().unwrap_or_else(|e| e.into_inner())
    }

    #[cfg(feature = "diagnostics")]
    pub(crate) fn note_op(&self, _line: impl FnOnce() -> String) {}

    pub(crate) fn stated(
        &self,
        texture: &Arc<crate::resource::HostTexture>,
        sub: [u32; 6],
        after: u32,
        written: bool,
    ) {
        self.touch();
        let mut d = self.deferred.lock().unwrap_or_else(|e| e.into_inner());
        d.retain.retain(texture);
        d.note_stated_key(Arc::as_ptr(texture) as usize, written);
        d.entries.push((Arc::downgrade(texture), sub, after));
    }

    pub(crate) fn pass_state_left(&self) -> bool {
        self.pass_state.load(Ordering::Relaxed) && self.pass_state.swap(false, Ordering::Relaxed)
    }
}
