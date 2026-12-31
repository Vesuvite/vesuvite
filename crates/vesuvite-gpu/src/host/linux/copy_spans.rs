#[allow(unused_imports)]
use super::*;

/// Merged half-open byte ranges `[from, to)`, keyed by start.
#[derive(Default, Clone, Debug, PartialEq, Eq)]
pub(crate) struct CopySpans(pub(super) std::collections::BTreeMap<u64, u64>);

impl CopySpans {
    pub(crate) fn covers(&self, from: u64, to: u64) -> bool {
        self.0.range(..=from).next_back().is_some_and(|(_, &end)| end >= to)
    }

    /// Whether a span overlaps `[from, to)`; spans that only touch it do not.
    pub(crate) fn meets(&self, from: u64, to: u64) -> bool {
        self.0.range(..to).next_back().is_some_and(|(_, &end)| end > from)
    }

    pub(crate) fn add(&mut self, mut from: u64, mut to: u64) {
        if let Some((&a, &b)) = self.0.range(..=from).next_back()
            && b >= from
        {
            from = a;
            to = to.max(b);
        }
        loop {
            let Some(a) = self.0.range(from..=to).next().map(|(&a, _)| a) else {
                break;
            };
            if let Some(b) = self.0.remove(&a) {
                to = to.max(b);
            }
        }
        self.0.insert(from, to);
    }

    pub(crate) fn clear(&mut self) {
        self.0.clear();
    }
}

/// Bytes of buffers. Many title buffers can lie in one buffer (`crate::fixed`), so the buffer alone does not say whether two copies meet; an ask about a buffer with none here costs one lookup.
#[derive(Default, Clone, Debug)]
pub(super) struct BufferBytes {
    buffers: FastSet<BufferId>,
    /// Buffer, first byte, end; in order and apart once `sorted`.
    spans: Vec<(BufferId, u64, u64)>,
    sorted: bool,
}

impl BufferBytes {
    /// All of a buffer, for [`Self::add`].
    pub(super) const WHOLE: (u64, u64) = (0, u64::MAX);

    pub(super) fn add(&mut self, buffer: BufferId, (from, to): (u64, u64)) {
        if from >= to {
            return;
        }
        match self.spans.last_mut() {
            Some(last) if last.0 == buffer && last.2 == from => last.2 = to,
            last => {
                if last.is_none_or(|last| last.0 != buffer) {
                    self.buffers.insert(buffer);
                }
                self.spans.push((buffer, from, to));
            }
        }
        self.sorted = false;
    }

    /// Whether any byte of `buffer` is here.
    pub(super) fn has(&self, buffer: BufferId) -> bool {
        self.buffers.contains(&buffer)
    }

    pub(super) fn meets(&mut self, buffer: BufferId, (from, to): (u64, u64)) -> bool {
        if from >= to || !self.has(buffer) {
            return false;
        }
        self.sort();
        let next = self.spans.partition_point(|s| (s.0, s.2) <= (buffer, from));
        self.spans.get(next).is_some_and(|s| s.0 == buffer && s.1 < to)
    }

    fn sort(&mut self) {
        if std::mem::replace(&mut self.sorted, true) {
            return;
        }
        self.spans.sort_unstable();
        self.spans.dedup_by(|next, prev| {
            let joins = next.0 == prev.0 && next.1 <= prev.2;
            if joins {
                prev.2 = prev.2.max(next.2);
            }
            joins
        });
    }

    pub(super) fn clear(&mut self) {
        self.buffers.clear();
        self.spans.clear();
        self.sorted = true;
    }

    #[cfg(test)]
    pub(super) fn sorted(&self) -> Vec<(BufferId, u64, u64)> {
        let mut own = self.clone();
        own.sort();
        own.spans
    }
}

/// Where a title copy or fill a list defers runs: in title memory at submission (P1) or on the card in the list's order (P2).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Placement {
    Cpu,
    Card,
}

/// What a list's GPU work has read and written of title memory so far, the W0 L0 classifier's rules over [`CopySpans`].
#[derive(Default, Debug)]
pub(crate) struct ListSpans {
    writes: CopySpans,
    reads: CopySpans,
}

fn span(at: u64, len: u64) -> Option<(u64, u64)> {
    (len > 0).then(|| (at, at.saturating_add(len)))
}

impl ListSpans {
    pub(crate) fn note_read(&mut self, at: u64, len: u64) {
        if let Some((from, to)) = span(at, len) {
            self.reads.add(from, to);
        }
    }

    pub(crate) fn note_write(&mut self, at: u64, len: u64) {
        if let Some((from, to)) = span(at, len) {
            self.writes.add(from, to);
        }
    }

    /// A copy is hazardous when earlier GPU work of the list writes its source, or reads or writes its destination.
    pub(crate) fn copy_place(&self, dst: u64, src: u64, len: u64) -> Placement {
        let (Some(s), Some(d)) = (span(src, len), span(dst, len)) else {
            return Placement::Cpu;
        };
        let hazard = self.writes.meets(s.0, s.1) || self.writes.meets(d.0, d.1) || self.reads.meets(d.0, d.1);
        if hazard { Placement::Card } else { Placement::Cpu }
    }

    /// A fill of upload memory from title memory is hazardous when earlier GPU work of the list writes its source.
    pub(crate) fn fill_place(&self, src: u64, len: u64) -> Placement {
        match span(src, len) {
            Some((from, to)) if self.writes.meets(from, to) => Placement::Card,
            _ => Placement::Cpu,
        }
    }

    pub(crate) fn clear(&mut self) {
        self.writes.clear();
        self.reads.clear();
    }
}

/// Of `chunks` (a buffer and the GPU address it starts at), the one `gpu` lies in and its offset there: the last start at or below `gpu`, as chunks never overlap.
pub(super) fn chunk_holding(chunks: impl Iterator<Item = (BufferId, u64)>, gpu: u64) -> Option<(BufferId, u64)> {
    chunks.filter(|&(_, base)| base <= gpu).max_by_key(|&(_, base)| base).map(|(id, base)| (id, gpu - base))
}

static HAZARD_CARD_COPY_FAILED: vesuvite_core::FaultCounter =
    vesuvite_core::FaultCounter::new(vesuvite_core::FaultKind::Fault, "gpu.copy", "hazard_card_copy_failed")
        .what("intra-list hazardous copy or fill had no card route; list poisoned");

pub(crate) fn hazard_copy_refused(
    list: &HostList,
    what: &'static str,
    why: &'static str,
    dst: u64,
    src: u64,
    len: u64,
) {
    list.fail(RecordFault::CopyRange);
    let n = HAZARD_CARD_COPY_FAILED.hit();
    if vesuvite_core::should_warn_pow2(n) {
        tracing::error!(
            what,
            why,
            dst = format_args!("{dst:#x}"),
            src = format_args!("{src:#x}"),
            len,
            hits = n,
            "host: an intra-list hazardous {what} has no card route; list poisoned (logged at power-of-two hits)"
        );
    }
}

#[cfg(test)]
pub(crate) fn deferred_copies_for_test(list: &HostList) -> Vec<(usize, usize, usize)> {
    let d = list.deferred.lock().unwrap_or_else(|e| e.into_inner());
    d.steps
        .iter()
        .filter_map(|s| if let LinuxStep::Copy(dst, src, len) = s { Some((*dst, *src, *len)) } else { None })
        .collect()
}

/// The values it writes at the bottom of the pipe: where, what, bytes.
#[cfg(test)]
pub(crate) fn deferred_writes_for_test(list: &HostList) -> Vec<(usize, crate::queue::Written, usize)> {
    list.deferred.lock().unwrap_or_else(|e| e.into_inner()).writes.clone()
}

#[cfg(test)]
pub(crate) fn hazard_copy_refused_count_for_test() -> u64 {
    HAZARD_CARD_COPY_FAILED.get()
}

#[cfg(test)]
mod tests {
    use super::{CopySpans, ListSpans, Placement};

    #[test]
    fn spans_merge_touching_ranges_and_meet_only_on_overlap() {
        let mut s = CopySpans::default();
        s.add(0x100, 0x200);
        s.add(0x200, 0x300);
        s.add(0x500, 0x600);
        assert_eq!(s.0.len(), 2);
        assert!(s.covers(0x100, 0x300));
        assert!(!s.covers(0x100, 0x301));
        assert!(s.meets(0x2ff, 0x400));
        assert!(!s.meets(0x300, 0x500), "touching ends do not meet");
        s.clear();
        assert!(!s.meets(0, u64::MAX));
    }

    #[test]
    fn intra_list_raw_copy_goes_to_the_card_and_hazard_free_stays_cpu() {
        let mut l = ListSpans::default();
        assert_eq!(l.copy_place(0x2000, 0x1000, 0x40), Placement::Cpu, "no GPU work yet");
        l.note_write(0x1020, 0x10);
        assert_eq!(l.copy_place(0x2000, 0x1000, 0x40), Placement::Card, "earlier GPU write of the source");
        assert_eq!(l.copy_place(0x2000, 0x3000, 0x40), Placement::Cpu, "unrelated ranges");
        assert_eq!(l.copy_place(0x2000, 0x0fe0, 0x20), Placement::Cpu, "ends where the write starts");
    }

    #[test]
    fn earlier_gpu_read_or_write_of_the_destination_is_a_hazard() {
        let mut l = ListSpans::default();
        l.note_read(0x2030, 0x10);
        assert_eq!(l.copy_place(0x2000, 0x1000, 0x40), Placement::Card, "WAR on the destination");
        assert_eq!(l.copy_place(0x5000, 0x2030, 0x10), Placement::Cpu, "reading what the GPU reads is fine");
        let mut w = ListSpans::default();
        w.note_write(0x1ff0, 0x20);
        assert_eq!(w.copy_place(0x2000, 0x1000, 0x40), Placement::Card, "WAW on the destination");
    }

    #[test]
    fn fill_hazard_is_an_earlier_gpu_write_of_its_source_only() {
        let mut l = ListSpans::default();
        l.note_read(0x3000, 0x100);
        assert_eq!(l.fill_place(0x3000, 0x100), Placement::Cpu);
        l.note_write(0x30f0, 0x20);
        assert_eq!(l.fill_place(0x3000, 0x100), Placement::Card);
        assert_eq!(l.fill_place(0x4000, 0x100), Placement::Cpu);
        l.clear();
        assert_eq!(l.fill_place(0x3000, 0x100), Placement::Cpu, "a reset list starts clean");
    }

    #[test]
    fn a_gpu_address_names_the_chunk_it_lies_in() {
        use super::chunk_holding;
        use vesuvite_gpu_abi::BufferId;
        let (a, b) = (BufferId::from_parts(1, 1), BufferId::from_parts(2, 1));
        let chunks = || [(a, 0x1000u64), (b, 0x9000u64)].into_iter();
        assert_eq!(chunk_holding(chunks(), 0x1040), Some((a, 0x40)));
        assert_eq!(chunk_holding(chunks(), 0x9000), Some((b, 0)));
        assert_eq!(chunk_holding(chunks(), 0x95f0), Some((b, 0x5f0)));
        assert_eq!(chunk_holding(chunks(), 0x0fff), None, "below every chunk");
    }

    #[test]
    fn zero_lengths_are_never_hazards() {
        let mut l = ListSpans::default();
        l.note_write(0x1000, 0);
        l.note_write(0x1000, 0x100);
        assert_eq!(l.copy_place(0x1000, 0x1000, 0), Placement::Cpu);
        assert_eq!(l.fill_place(0x1000, 0), Placement::Cpu);
    }

    mod on_lists {
        use super::super::*;
        use vesuvite_gpu_abi::CmdListHandle;

        fn list() -> HostList {
            HostList::new(CmdListHandle::from_parts(77, 1))
        }

        fn ask() -> crate::askwhy::Ask {
            crate::askwhy::Ask::sized(crate::askwhy::Who::CopySource, 0x40)
        }

        fn refreshes(l: &HostList) -> usize {
            let d = l.deferred.lock().unwrap_or_else(|e| e.into_inner());
            d.steps.iter().filter(|s| matches!(s, LinuxStep::Refresh(..))).count()
        }

        #[test]
        fn a_list_escalates_a_copy_after_its_own_gpu_write_and_forgets_it_at_reset() {
            let l = list();
            let sh = crate::shadow::window_for_test(0x1000, 0x1000);
            assert_eq!(l.copy_place(0x1800, 0x1000, 0x40), Placement::Cpu);
            l.defer_gpu_write(&sh, 0x1000, 0x40);
            assert_eq!(l.copy_place(0x1800, 0x1000, 0x40), Placement::Card, "RAW in the list");
            assert_eq!(l.fill_place(0x1020, 0x10), Placement::Card, "fill of what the list's GPU work writes");
            assert_eq!(l.copy_place(0x1800, 0x1100, 0x40), Placement::Cpu, "hazard-free stays on the CPU");
            l.reset();
            assert_eq!(l.copy_place(0x1800, 0x1000, 0x40), Placement::Cpu);
        }

        #[test]
        fn a_refresh_is_a_gpu_read_of_the_destination() {
            let l = list();
            let sh = crate::shadow::window_for_test(0x4000, 0x1000);
            l.defer_refresh(&sh, 0x4000, 0x40, ask());
            assert_eq!(l.copy_place(0x4020, 0x9000, 0x10), Placement::Card, "WAR in the list");
            assert_eq!(l.copy_place(0x9000, 0x4000, 0x40), Placement::Cpu, "reading it again is no hazard");
        }

        #[test]
        fn defer_copy_clears_the_refresh_dedup() {
            let l = list();
            let sh = crate::shadow::window_for_test(0x6000, 0x1000);
            l.defer_refresh(&sh, 0x6000, 0x40, ask());
            l.defer_refresh(&sh, 0x6000, 0x40, ask());
            assert_eq!(refreshes(&l), 1, "a repeat refresh is deduped");
            l.defer_copy(0x6000 as *mut u8, 0x8000 as *const u8, 0x40, StepFrom::CopyRegion);
            l.defer_refresh(&sh, 0x6000, 0x40, ask());
            assert_eq!(refreshes(&l), 2, "a refresh after a title copy runs again, after the copy");
        }

        fn fills(l: &HostList) -> Vec<(usize, usize, usize)> {
            let d = l.deferred.lock().unwrap_or_else(|e| e.into_inner());
            d.steps
                .iter()
                .filter_map(|s| if let LinuxStep::Fill(dst, src, len) = s { Some((*dst, *src, *len)) } else { None })
                .collect()
        }

        fn dst() -> (BufferId, u64) {
            (BufferId::from_parts(0xf111, 3), 0x40)
        }

        #[test]
        fn a_hazardous_fill_without_a_card_route_poisons_the_list_without_a_fill_step() {
            let l = list();
            let sh = crate::shadow::window_for_test(0xa000, 0x1000);
            l.defer_gpu_write(&sh, 0xa000, 0x100);
            l.defer_fill_card(dst(), 0x10_0000 as *mut u8, 0xa080 as *const u8, 0x20, StepFrom::FillTable);
            assert_eq!(l.fault(), Some(crate::host::RecordFault::CopyRange));
            assert!(fills(&l).is_empty());
        }

        #[test]
        fn a_hazard_free_fill_stays_a_title_memory_step() {
            let l = list();
            l.defer_fill_card(dst(), 0x10_0000 as *mut u8, 0xb000 as *const u8, 0x20, StepFrom::FillTable);
            assert_eq!(l.fault(), None);
            assert_eq!(fills(&l), vec![(0x10_0000, 0xb000, 0x20)]);
        }
    }
}
