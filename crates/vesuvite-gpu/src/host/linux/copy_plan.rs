#[allow(unused_imports)]
use super::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(usize)]
pub(crate) enum CopyClass {
    Heap = 0,
    Object = 1,
    Taken = 2,
    Pieces = 3,
}

pub(crate) struct CopyUp {
    pub(crate) class: CopyClass,
    pub(crate) to: BufferId,
    pub(crate) from: OwnedBuffer,
    pub(crate) offset: u64,
    pub(crate) at: u64,
    pub(crate) len: u64,
}

/// Where a copy writes: a buffer of its own (exact geometry), or a buffer placed in an alias-pool heap that may share memory with any other pooled buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum CopyDst {
    Exact(BufferId),
    Pooled(BufferId),
}

impl CopyDst {
    pub(super) fn buffer(self) -> BufferId {
        match self {
            Self::Exact(id) | Self::Pooled(id) => id,
        }
    }

    pub(super) fn is_pooled(self) -> bool {
        matches!(self, Self::Pooled(_))
    }
}

/// A copy the plan refuses to record: nothing of the batch it belongs to is sent.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum CopyPlanError {
    UnsupportedCopyUpClass(CopyClass),
}

impl std::fmt::Display for CopyPlanError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::UnsupportedCopyUpClass(class) => write!(f, "a {class:?} copy reached the piece-copy path, which takes only piece copies"),
        }
    }
}

mod sealed {
    pub trait Sealed {}
    impl Sealed for crate::shadow::OwnedSend {}
}

#[cfg(test)]
pub(super) use sealed::Sealed as TestOwnedSendSealed;

/// What a copy plan reads of a small send ([`crate::shadow::OwnedSend`]); sealed in production so only `OwnedSend` can implement it.
pub(super) trait OwnedSendView: sealed::Sealed {
    fn copy_buffer(&self) -> BufferId;
    fn is_pooled(&self) -> bool;
    fn uploaded(&self) -> bool;
    fn upload_id(&self) -> BufferId;
    fn offset(&self) -> u64;
    fn dst_offset(&self) -> u64;
    fn len(&self) -> u64;
}

impl OwnedSendView for crate::shadow::OwnedSend {
    fn copy_buffer(&self) -> BufferId {
        self.copy.buffer
    }
    fn is_pooled(&self) -> bool {
        self.copy.is_pooled()
    }
    fn uploaded(&self) -> bool {
        self.copy.uploaded()
    }
    fn upload_id(&self) -> BufferId {
        self.upload.id()
    }
    fn offset(&self) -> u64 {
        self.offset
    }
    fn dst_offset(&self) -> u64 {
        self.dst_offset
    }
    fn len(&self) -> u64 {
        self.len
    }
}

/// One staging-to-destination buffer copy as the planner sees it, built only from its producers: the source is always an unpooled staging upload.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct CopySpec {
    class: CopyClass,
    dst: CopyDst,
    src_unpooled: BufferId,
    offset: u64,
    at: u64,
    len: u64,
}

impl CopySpec {
    pub(super) fn from_owned_send<S: OwnedSendView>(send: &S) -> Self {
        let buffer = send.copy_buffer();
        Self {
            class: if send.uploaded() { CopyClass::Object } else { CopyClass::Taken },
            dst: if send.is_pooled() { CopyDst::Pooled(buffer) } else { CopyDst::Exact(buffer) },
            src_unpooled: send.upload_id(),
            offset: send.offset(),
            at: send.dst_offset(),
            len: send.len(),
        }
    }

    pub(super) fn from_heap_queued(dst: BufferId, q: &crate::heapfeed::Queued) -> Self {
        Self {
            class: CopyClass::Heap,
            dst: CopyDst::Exact(dst),
            src_unpooled: q.buffer.id(),
            offset: q.offset,
            at: q.at,
            len: q.len,
        }
    }

    /// A piece copy (`crate::pieces`, which copies from an unpooled upload cut into a piece buffer of its own); any other class is refused.
    pub(super) fn try_from_piece_copy_up(c: &CopyUp) -> Result<Self, CopyPlanError> {
        if c.class != CopyClass::Pieces {
            return Err(CopyPlanError::UnsupportedCopyUpClass(c.class));
        }
        Ok(Self {
            class: CopyClass::Pieces,
            dst: CopyDst::Exact(c.to),
            src_unpooled: c.from.id(),
            offset: c.offset,
            at: c.at,
            len: c.len,
        })
    }

    #[cfg(test)]
    pub(super) fn for_test(dst: CopyDst, src: BufferId, offset: u64, at: u64, len: u64) -> Self {
        Self { class: CopyClass::Taken, dst, src_unpooled: src, offset, at, len }
    }

    /// Whether it is a small send of a taken buffer or buffer object (otherwise a piece or heap copy).
    pub(super) fn is_small_send(&self) -> bool {
        matches!(self.class, CopyClass::Object | CopyClass::Taken)
    }

    pub(super) fn dst(&self) -> CopyDst {
        self.dst
    }

    pub(super) fn src(&self) -> BufferId {
        self.src_unpooled
    }

    pub(super) fn offset(&self) -> u64 {
        self.offset
    }

    pub(super) fn at(&self) -> u64 {
        self.at
    }

    pub(super) fn len(&self) -> u64 {
        self.len
    }
}

pub(crate) struct CopyRegionBatcher {
    pub(super) pair: Option<(BufferId, BufferId)>,
    pub(super) regions: Vec<CopyBufferRegion>,
}

impl CopyRegionBatcher {
    pub(crate) fn new() -> Self {
        Self { pair: None, regions: Vec::new() }
    }

    pub(crate) fn push<F>(&mut self, dst: BufferId, src: BufferId, region: CopyBufferRegion, emit: &mut F)
    where
        F: FnMut(BufferId, BufferId, &[CopyBufferRegion]),
    {
        if region.size == 0 {
            return;
        }
        if self.pair != Some((dst, src)) {
            self.flush(emit);
            self.pair = Some((dst, src));
        }
        self.regions.push(region);
    }

    pub(crate) fn flush<F>(&mut self, emit: &mut F)
    where
        F: FnMut(BufferId, BufferId, &[CopyBufferRegion]),
    {
        if let Some((dst, src)) = self.pair.take()
            && !self.regions.is_empty()
        {
            emit(dst, src, &self.regions);
        }
        self.regions.clear();
    }
}

#[inline]
pub(super) fn can_sweep_retired(v: u64, copy_v: u64, done: u64, copy_done: u64) -> bool {
    v <= done && copy_v <= copy_done
}

#[inline]
pub(super) fn sparse_needs_copy_bridge(pending_copy: u64, waited_copy: u64) -> bool {
    pending_copy > waited_copy
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct CopySyncInput {
    pub(super) phase_count: usize,
    pub(super) sparse_sent: u64,
    pub(super) sparse_waited: u64,
    pub(super) prior_gfx_value: u64,
    pub(super) has_unwaited_copy: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct CopySyncPlan {
    pub(super) submit_copy: bool,
    pub(super) wait_sparse: Option<u64>,
    pub(super) wait_prior_gfx: Option<u64>,
    pub(super) leading_waw_barrier: bool,
    pub(super) inter_phase_barrier: bool,
    pub(super) gfx_wait_copy: bool,
}

impl CopySyncPlan {
    pub(super) fn combined_gfx_wait(self) -> Option<u64> {
        match (self.wait_sparse, self.wait_prior_gfx) {
            (Some(a), Some(b)) => Some(a.max(b)),
            (a, b) => a.or(b),
        }
    }
}

pub(super) fn plan_copy_sync(input: CopySyncInput) -> CopySyncPlan {
    if input.phase_count == 0 {
        return CopySyncPlan {
            submit_copy: false,
            wait_sparse: None,
            wait_prior_gfx: None,
            leading_waw_barrier: false,
            inter_phase_barrier: false,
            gfx_wait_copy: false,
        };
    }
    CopySyncPlan {
        submit_copy: true,
        wait_sparse: (input.sparse_sent > input.sparse_waited).then_some(input.sparse_sent),
        wait_prior_gfx: (input.prior_gfx_value > 0).then_some(input.prior_gfx_value),
        leading_waw_barrier: input.has_unwaited_copy,
        inter_phase_barrier: input.phase_count > 1,
        gfx_wait_copy: true,
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct GfxSubmitInput {
    pub(super) queue: QueueKind,
    pub(super) cur: u64,
    pub(super) after: u64,
    pub(super) pending_copy: u64,
    pub(super) waited_copy: u64,
    pub(super) wait_copy: bool,
    pub(super) track_gfx_work: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct GfxSubmitPlan {
    pub(super) next: u64,
    pub(super) wait_timeline: Option<u64>,
    pub(super) wait_copy_value: Option<u64>,
    pub(super) new_gfx_submitted: Option<u64>,
    pub(super) new_waited_copy: Option<u64>,
    pub(super) after_clamped: bool,
}

/// The ExecuteCommandLists contract: each graphics submission waits for the one before it (gfx->gfx, kept for good, so titles' lists run in submission order) and for the copy batches sent before it, of which a folded submission ([`CopyMode::Fold`]) sends none.
pub(super) fn plan_gfx_submit(input: GfxSubmitInput) -> GfxSubmitPlan {
    let after_clamped = input.after > input.cur;
    let eff_after = input.after.min(input.cur);
    let wait = input.cur.max(eff_after);
    let next = input.cur + 1;
    let on_graphics = input.queue == QueueKind::Graphics;
    let copy_wait = (input.wait_copy && on_graphics && input.pending_copy > input.waited_copy).then_some(input.pending_copy);
    GfxSubmitPlan {
        next,
        wait_timeline: (wait > 0).then_some(wait),
        wait_copy_value: copy_wait,
        new_gfx_submitted: (on_graphics && input.track_gfx_work).then_some(next),
        new_waited_copy: copy_wait,
        after_clamped,
    }
}

/// Where a submission's uploads are recorded ([`CopyMode`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum UploadRoute {
    None,
    Side,
    CopyQueue,
}

pub(super) fn plan_upload_route(mode: CopyMode, phases: usize) -> UploadRoute {
    match (phases, mode) {
        (0, _) => UploadRoute::None,
        (_, CopyMode::Fold) => UploadRoute::Side,
        (_, CopyMode::Dma) => UploadRoute::CopyQueue,
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum PreBatch {
    Empty,
    Merge,
    Separate,
}

pub(super) fn plan_pre_batch(staged: usize, copy_wait_pending: bool, per_list: bool) -> PreBatch {
    if staged == 0 {
        PreBatch::Empty
    } else if per_list || copy_wait_pending {
        PreBatch::Separate
    } else {
        PreBatch::Merge
    }
}

#[cfg(test)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum PhaseOf {
    Pre(usize),
    Side,
    Ordered(usize),
    Behind,
    CardFetch,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct SubmissionPhases {
    #[allow(dead_code)]
    pre_count: u32,
    side: u32,
    ordered_start: u32,
    ordered_count: u32,
    behind: u32,
    card_fetch: u32,
    last: u32,
}

impl SubmissionPhases {
    pub(super) const fn new() -> Self {
        Self {
            pre_count: 0,
            side: 0,
            ordered_start: 1,
            ordered_count: 0,
            behind: 1,
            card_fetch: 2,
            last: 2,
        }
    }

    pub(super) const fn side_phase(&self) -> u32 {
        self.side
    }

    pub(super) fn set_ordered_len(&mut self, len: usize) {
        let count = u32::try_from(len).expect("ordered run count fits in u32");
        self.ordered_count = count;
        self.behind = self.ordered_start + count;
        self.card_fetch = self.behind + 1;
        self.last = self.card_fetch;
    }

    pub(super) fn ordered_phase(&self, idx: usize) -> u32 {
        debug_assert!(idx < self.ordered_count as usize);
        self.ordered_start + idx as u32
    }

    pub(super) const fn behind_phase(&self) -> u32 {
        self.behind
    }

    pub(super) const fn card_fetch_phase(&self) -> u32 {
        self.card_fetch
    }

    pub(super) const fn last_phase(&self) -> u32 {
        self.last
    }

    #[cfg(test)]
    pub(super) fn phases_vec(&self) -> Vec<PhaseOf> {
        let pre = self.pre_count as usize;
        let ordered = self.ordered_count as usize;
        let mut out = Vec::with_capacity(pre + ordered + 3);
        for i in 0..pre {
            out.push(PhaseOf::Pre(i));
        }
        out.push(PhaseOf::Side);
        for i in 0..ordered {
            out.push(PhaseOf::Ordered(i));
        }
        out.push(PhaseOf::Behind);
        out.push(PhaseOf::CardFetch);
        out
    }

    #[cfg(test)]
    pub(super) fn with_pre(&self, pre_len: usize) -> Vec<PhaseOf> {
        let mut copy = *self;
        copy.pre_count = u32::try_from(pre_len).expect("pre count fits in u32");
        copy.phases_vec()
    }
}

pub(super) fn compose_gfx_batch(
    pre: &[CmdListHandle],
    side: Option<CmdListHandle>,
    lists: impl IntoIterator<Item = CmdListHandle>,
    behind: Option<CmdListHandle>,
    fetch: Option<CmdListHandle>,
) -> Vec<CmdListHandle> {
    let mut batch = Vec::with_capacity(pre.len() + 3);
    batch.extend_from_slice(pre);
    batch.extend(side);
    batch.extend(lists);
    batch.extend(behind);
    batch.extend(fetch);
    batch
}

#[derive(Clone, Copy, Default)]
pub(crate) struct Repeat {
    pub(crate) syncs: bool,
    pub(crate) again: bool,
    pub(crate) worked: bool,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum StepFrom {
    CopyRegion,
    CopyResource,
    FillTable,
    FillRoot,
    FillFootprint,
}

impl StepFrom {
    pub(crate) const N: usize = 5;
    pub(crate) const ALL: [StepFrom; Self::N] = [
        Self::CopyRegion,
        Self::CopyResource,
        Self::FillTable,
        Self::FillRoot,
        Self::FillFootprint,
    ];
    pub(crate) fn name(self) -> &'static str {
        match self {
            Self::CopyRegion => "title buffer-region copies",
            Self::CopyResource => "title whole-buffer copies",
            Self::FillTable => "fills for table constant views",
            Self::FillRoot => "fills for root constant views not on 256 bytes",
            Self::FillFootprint => "fills of texture copy footprints",
        }
    }
}

#[cfg(test)]
mod upload_route_tests {
    use super::*;

    fn cross_queue_waits(mode: CopyMode, frames: usize) -> usize {
        let (mut gfx, mut pending_copy, mut waited_copy, mut waits) = (0u64, 0u64, 0u64, 0usize);
        for _ in 0..frames {
            if plan_upload_route(mode, 3) == UploadRoute::CopyQueue {
                let copy = plan_copy_sync(CopySyncInput {
                    phase_count: 3,
                    sparse_sent: 0,
                    sparse_waited: 0,
                    prior_gfx_value: gfx,
                    has_unwaited_copy: pending_copy > waited_copy,
                });
                waits += usize::from(copy.combined_gfx_wait().is_some());
                pending_copy += 1;
            }
            let g = plan_gfx_submit(GfxSubmitInput {
                queue: QueueKind::Graphics,
                cur: gfx,
                after: 0,
                pending_copy,
                waited_copy,
                wait_copy: true,
                track_gfx_work: true,
            });
            waits += usize::from(g.wait_copy_value.is_some());
            waited_copy = g.new_waited_copy.unwrap_or(waited_copy);
            gfx = g.next;
        }
        waits
    }

    #[test]
    fn fold_sends_no_gfx_copy_semaphore_pairs_and_dma_keeps_them() {
        assert_eq!(cross_queue_waits(CopyMode::Fold, 8), 0, "folded uploads never cross queues");
        assert_eq!(cross_queue_waits(CopyMode::Dma, 8), 15, "gfx waits each copy batch, each copy batch after the first waits gfx");
    }

    #[test]
    fn a_submission_with_no_uploads_routes_nowhere() {
        assert_eq!(plan_upload_route(CopyMode::Fold, 0), UploadRoute::None);
        assert_eq!(plan_upload_route(CopyMode::Dma, 0), UploadRoute::None);
        assert_eq!(plan_upload_route(CopyMode::Fold, 1), UploadRoute::Side);
        assert_eq!(plan_upload_route(CopyMode::Dma, 2), UploadRoute::CopyQueue);
    }

    #[test]
    fn submission_phases_match_compose_gfx_batch_order() {
        let mut phases = SubmissionPhases::new();
        phases.set_ordered_len(3);
        assert_eq!(phases.side_phase(), 0);
        assert_eq!(phases.ordered_phase(0), 1);
        assert_eq!(phases.ordered_phase(1), 2);
        assert_eq!(phases.ordered_phase(2), 3);
        assert_eq!(phases.behind_phase(), 4);
        assert_eq!(phases.card_fetch_phase(), 5);
        assert_eq!(phases.last_phase(), 5);
        let copy = phases;
        assert_eq!(copy.phases_vec(), vec![
            PhaseOf::Side,
            PhaseOf::Ordered(0),
            PhaseOf::Ordered(1),
            PhaseOf::Ordered(2),
            PhaseOf::Behind,
            PhaseOf::CardFetch,
        ]);
        let pre_phases = phases.with_pre(2);
        assert_eq!(
            pre_phases,
            vec![
                PhaseOf::Pre(0),
                PhaseOf::Pre(1),
                PhaseOf::Side,
                PhaseOf::Ordered(0),
                PhaseOf::Ordered(1),
                PhaseOf::Ordered(2),
                PhaseOf::Behind,
                PhaseOf::CardFetch,
            ]
        );
        let h = |n: u32| CmdListHandle::from_parts(n, 1);
        let batch = compose_gfx_batch(&[h(1), h(2)], Some(h(10)), [h(20), h(21), h(22)], Some(h(30)), Some(h(40)));
        let mapped: Vec<CmdListHandle> = pre_phases
            .into_iter()
            .map(|p| match p {
                PhaseOf::Pre(i) => h(1 + i as u32),
                PhaseOf::Side => h(10),
                PhaseOf::Ordered(i) => h(20 + i as u32),
                PhaseOf::Behind => h(30),
                PhaseOf::CardFetch => h(40),
            })
            .collect();
        assert_eq!(batch, mapped);
    }
}
