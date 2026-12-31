#[allow(unused_imports)]
use super::*;
use std::collections::hash_map::Entry;

#[cfg(test)]
mod refresh_tests;

/// Parts of a cut list that went on from a part that was not live ([`HostList::go_on_live`]).
pub(super) static CUT_NOT_LIVE: vesuvite_core::FaultCounter = vesuvite_core::FaultCounter::new(vesuvite_core::FaultKind::Fault, "gpu.list", "cut_not_live")
    .what("parts of a cut list that went on from a part that was not live");

impl LinuxDeferred {
    /// A refresh at the submission, once per range of a copy; a bind's comes again after one the view heap asked for ([`crate::askwhy::Ask::by_view_heap`]).
    fn refresh(&mut self, shadow: &Arc<crate::shadow::Shadow>, address: usize, len: usize, ask: crate::askwhy::Ask) {
        let bind = !ask.by_view_heap();
        let new = match self.refreshed.entry((Arc::as_ptr(shadow) as usize, address, len)) {
            Entry::Vacant(place) => {
                place.insert(bind);
                true
            }
            Entry::Occupied(mut asked) => bind && !std::mem::replace(asked.get_mut(), true),
        };
        if new {
            self.steps.push(LinuxStep::Refresh(shadow.clone(), address, len, ask));
        }
    }
}

impl HostList {
    pub(crate) fn new(list: CmdListHandle) -> Self {
        Self::with_released(list, false)
    }

    pub(crate) fn new_released(list: CmdListHandle) -> Self {
        Self::with_released(list, true)
    }

    fn with_released(list: CmdListHandle, released: bool) -> Self {
        HostList {
            list,
            fault: Mutex::new(None),
            zones: std::sync::Arc::default(),
            queries: crate::query::OnList::default(),
            hudless: crate::hudless::OnList::default(),
            framegen: crate::dlssfg::OnList::default(),
            id: AtomicU64::new(fresh_id()),
            last_submit: AtomicU64::new(0),
            untouched: AtomicBool::new(true),
            ends_at_write: AtomicBool::new(false),
            pass_state: AtomicBool::new(false),
            reads_records: AtomicBool::new(false),
            picks_records: AtomicBool::new(false),
            picks_slots: AtomicBool::new(false),
            compares_picks: AtomicU64::new(0),
            untold_picks: AtomicBool::new(false),
            named: Default::default(),
            pipelines_full: AtomicBool::new(false),
            repeat: AtomicU8::new(0),
            stencil_gen: AtomicU64::new(0),
            heap_writes_told: AtomicU64::new(0),
            released: AtomicBool::new(released),
            has_micro_captures: AtomicBool::new(false),
            live_active: AtomicBool::new(false),
            live: Mutex::new(crate::reclaim::Live::default()),
            deferred: Mutex::new(LinuxDeferred::default()),
            held_recent: super::held_recent::HeldRecent::new(),
            #[cfg(feature = "diagnostics")]
            barrier_marks: Mutex::new(crate::barriers::Marks::default()),
        }
    }

    /// The recording is about to name a resource: live in `reclaim::HOST` from before the lookup until its flight lands.
    pub(crate) fn begin_live(&self) {
        if self.live_active.load(Ordering::Acquire) {
            return;
        }
        let mut live = self.live.lock().unwrap_or_else(|e| e.into_inner());
        crate::areas::list_names(live.begin());
        self.live_active.store(true, Ordering::Release);
    }

    /// Live from now on, though nothing is named yet: a title list from its making and each reset on. [`Self::close`] lets go again if nothing was named.
    pub(crate) fn open_live(&self) {
        self.live.lock().unwrap_or_else(|e| e.into_inner()).begin();
    }

    /// This list goes on where `earlier` is cut, on the same serial: the title may have named things for this part before the cut. Before `earlier` is closed, which lets go if it named nothing.
    pub(crate) fn go_on_live(&self, earlier: &HostList) {
        let shared = {
            let first = earlier.live.lock().unwrap_or_else(|e| e.into_inner());
            self.live.lock().unwrap_or_else(|e| e.into_inner()).adopt(&first)
        };
        if !shared {
            let times = CUT_NOT_LIVE.hit();
            tracing::error!(
                earlier = earlier.id(),
                list = self.id(),
                serial = self.live_serial(),
                times,
                "command lists: a list goes on from a part that is not live; what the title named for it may have been let go"
            );
        }
    }

    pub(super) fn end_live(&self) {
        drop(self.take_live());
    }

    pub(super) fn take_live(&self) -> crate::reclaim::Live {
        let mut live = self.live.lock().unwrap_or_else(|e| e.into_inner());
        self.live_active.store(false, Ordering::Release);
        std::mem::take(&mut *live)
    }

    /// The recording did GPU work: live from now, and no longer untouched.
    pub(super) fn touch(&self) {
        self.begin_live();
        self.untouched.store(false, Ordering::Relaxed);
    }

    /// The recording serial it holds, the same for all parts of one title recording; 0 if it holds none, as after its flight took it.
    pub(crate) fn live_serial(&self) -> u64 {
        self.live.lock().unwrap_or_else(|e| e.into_inner()).serial()
    }

    pub(super) fn note_submitted(&self, fence_val: u64) {
        self.last_submit.fetch_max(fence_val, Ordering::Release);
        self.released.store(true, Ordering::Release);
        crate::hudless::sent(&self.hudless);
        crate::dlssfg::sent(&self.framegen);
        if self.has_micro_captures.load(Ordering::Acquire) {
            let leases = {
                let mut d = self.deferred.lock().unwrap_or_else(|e| e.into_inner());
                let leases = std::mem::take(&mut d.micro_capture_leases);
                if d.micro_captures.is_empty() && d.probe_captures.is_empty() {
                    self.has_micro_captures.store(false, Ordering::Release);
                }
                leases
            };
            drop(leases);
        }
    }

    pub(crate) fn released(&self) -> bool {
        self.released.load(Ordering::Acquire)
    }

    pub(super) fn wait_submitted(&self) {
        let v = self.last_submit.load(Ordering::Acquire);
        if v > 0
            && let Some(h) = host()
            && h.reaped_fence.load(Ordering::Acquire) < v
        {
            let wt = Instant::now();
            h.wait_reaped(v);
            PROF_WAIT_RESET_NS.fetch_add(wt.elapsed().as_nanos() as u64, Ordering::Relaxed);
        }
    }

    pub(super) fn has_dump(&self) -> bool {
        let d = self.deferred.lock().unwrap_or_else(|e| e.into_inner());
        !d.dump_targets.is_empty()
    }

    /// Live before what follows looks up or records anything the list names; take it before `host_pipeline` and friends.
    pub(crate) fn recording(&self) -> Recording<'_> {
        self.begin_live();
        Recording { list: self }
    }

    /// The command list for name-free global barriers only: never live, never touched (7189738).
    pub(crate) fn unnamed(&self) -> CmdListHandle {
        self.list
    }

    /// Test-only alias of [`Self::unnamed`] for `hostlist_lifecycle_tests`; `pc-hostlist-fanout` renames those callers and removes it.
    #[cfg(test)]
    pub(crate) fn cmd(&self) -> CmdListHandle {
        self.unnamed()
    }

    pub(crate) fn id(&self) -> u64 {
        self.id.load(Ordering::Relaxed)
    }

    pub(crate) fn note_pipeline(&self, name: &str) {
        self.note_pipeline_named(kept_pipeline_name(name));
    }

    /// Notes a name of [`kept_pipeline_name`], the first time.
    pub(crate) fn note_pipeline_named(&self, name: &'static str) {
        if self.pipelines_full.load(Ordering::Relaxed) {
            return;
        }
        let mut d = self.deferred.lock().unwrap_or_else(|e| e.into_inner());
        if d.pipelines.len() < 256 && d.pipeline_seen.insert(name.as_ptr() as usize) {
            d.pipelines.push(name);
        }
        if d.pipelines.len() >= 256 {
            self.pipelines_full.store(true, Ordering::Relaxed);
        }
    }

    pub(crate) fn pipeline_names(&self) -> Vec<String> {
        self.deferred
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .pipelines
            .iter()
            .map(|s| s.to_string())
            .collect()
    }

    pub(crate) fn note_dump_target(&self, image: ImageId, width: u32, height: u32, format: DxgiFormat, label: String) {
        let mut d = self.deferred.lock().unwrap_or_else(|e| e.into_inner());
        if d.dump_targets.len() < 64 && !d.dump_targets.iter().any(|t| t.0 == image) {
            d.dump_targets.push((image, width, height, format, label));
        }
    }

    pub(crate) fn take_dump_targets(&self) -> Vec<(ImageId, u32, u32, DxgiFormat, String)> {
        std::mem::take(&mut self.deferred.lock().unwrap_or_else(|e| e.into_inner()).dump_targets)
    }

    /// Latches `f` as why this recording is poisoned: the first fault since the last open or release wins.
    pub(crate) fn fail(&self, f: RecordFault) {
        self.fault.lock().unwrap_or_else(|e| e.into_inner()).get_or_insert(f);
    }

    /// Why this recording may not be submitted, if it was poisoned here or the installed backend refused one of its calls.
    pub(crate) fn fault(&self) -> Option<RecordFault> {
        self.fault_with(crate::backend::backend())
    }

    /// [`Self::fault`] against backend `b`, the one the list records into.
    pub(crate) fn fault_with(&self, b: Option<&dyn HostBackend>) -> Option<RecordFault> {
        let local = *self.fault.lock().unwrap_or_else(|e| e.into_inner());
        local.or_else(|| b?.cmd_fault(self.list).map(RecordFault::Backend))
    }

    fn clear_fault(&self) {
        *self.fault.lock().unwrap_or_else(|e| e.into_inner()) = None;
    }

    pub(crate) fn open(&self) {
        self.open_with(crate::backend::backend());
    }

    /// [`Self::open`] on backend `b`; a refused open poisons the new recording.
    pub(crate) fn open_with(&self, b: Option<&dyn HostBackend>) {
        self.wait_submitted();
        if self.has_micro_captures.load(Ordering::Acquire) {
            let (caps, leases, probes) = {
                let mut d = self.deferred.lock().unwrap_or_else(|e| e.into_inner());
                self.has_micro_captures.store(false, Ordering::Release);
                d.take_micro_captures()
            };
            micro_capture::cancel_probes(&probes);
            drop(caps);
            drop(leases);
        }
        self.clear_fault();
        if let Some(b) = b
            && b.open_cmd_list(self.list).is_err()
        {
            self.fail(RecordFault::OpenFailed);
        }
        self.id.store(fresh_id(), Ordering::Relaxed);
        self.released.store(false, Ordering::Release);
    }

    pub(crate) fn close(&self) {
        crate::query::close(self);
        crate::cardzones::close(self);
        if let Some(b) = crate::backend::backend()
            && b.close_cmd_list(self.list).is_err()
        {
            self.fail(RecordFault::CloseFailed);
        }
        // Here, where a recording's last packet runs, and not in the title's own Close: until then packets may wait that name things.
        if !self.live_active.load(Ordering::Acquire) {
            self.end_live();
        }
    }

    pub(crate) fn reset(&self) {
        self.wait_submitted();
        self.last_submit.store(0, Ordering::Relaxed);
        self.clear_state();
        self.open();
    }

    // last_submit stays: a later open() must still wait for the list's last flight.
    fn clear_state(&self) {
        #[cfg(feature = "diagnostics")]
        crate::copystat::l0_reset_list(self.id());
        crate::rt::let_go(self);
        let (caps, leases, probes) = {
            let mut d = self.deferred.lock().unwrap_or_else(|e| e.into_inner());
            let taken = d.take_micro_captures();
            self.has_micro_captures.store(false, Ordering::Release);
            self.held_recent.clear();
            d.clear();
            taken
        };
        micro_capture::cancel_probes(&probes);
        drop(caps);
        drop(leases);
        self.clear_fault();
        self.hudless.clear();
        crate::dlssfg::never_sent(self.framegen.clear());
        self.end_live();
        self.zones.reset();
        crate::query::reset(self);
        self.id.store(fresh_id(), Ordering::Relaxed);
        self.untouched.store(true, Ordering::Relaxed);
        self.ends_at_write.store(false, Ordering::Relaxed);
        self.pass_state.store(false, Ordering::Relaxed);
        self.reads_records.store(false, Ordering::Relaxed);
        self.picks_records.store(false, Ordering::Relaxed);
        self.picks_slots.store(false, Ordering::Relaxed);
        self.compares_picks.store(0, Ordering::Relaxed);
        self.untold_picks.store(false, Ordering::Relaxed);
        self.named.clear();
        self.pipelines_full.store(false, Ordering::Relaxed);
        self.repeat.store(0, Ordering::Relaxed);
    }

    pub(crate) fn release(&self) {
        self.clear_state();
        self.released.store(true, Ordering::Release);
    }

    /// The list's one indirect budget, which the backend's own ExecuteIndirect clamp charges too.
    pub(crate) fn indirect_budget_va(&self) -> Option<u64> {
        let rec = self.recording();
        crate::backend::backend()?.cmd_indirect_budget(rec.cmd())
    }

    pub(crate) fn untouched(&self) -> bool {
        self.untouched.load(Ordering::Relaxed)
    }

    pub(crate) fn mark(&self, repeat: Repeat) {
        let bits = (repeat.syncs as u8) | ((repeat.again as u8) << 1) | ((repeat.worked as u8) << 2);
        self.repeat.store(bits, Ordering::Relaxed);
    }

    pub(crate) fn repeat(&self) -> Repeat {
        let bits = self.repeat.load(Ordering::Relaxed);
        Repeat { syncs: bits & 1 != 0, again: bits & 2 != 0, worked: bits & 4 != 0 }
    }

    /// A pipeline that reads records is bound.
    pub(crate) fn note_reads_records(&self) {
        self.reads_records.store(true, Ordering::Relaxed);
    }

    pub(crate) fn reads_records(&self) -> bool {
        self.reads_records.load(Ordering::Relaxed)
    }

    /// And one that picks buffers of the view heap by index, through its records.
    pub(crate) fn note_picks_records(&self) {
        self.picks_records.store(true, Ordering::Relaxed);
        self.untold_picks.store(true, Ordering::Relaxed);
    }

    /// Whether it picked since this was last asked ([`crate::descriptor::before_title_copy`]).
    pub(crate) fn take_untold_picks(&self) -> bool {
        self.untold_picks.load(Ordering::Relaxed) && self.untold_picks.swap(false, Ordering::Relaxed)
    }

    /// And one that picks them through slot lists.
    pub(crate) fn note_picks_slots(&self) {
        self.picks_slots.store(true, Ordering::Relaxed);
    }

    pub(crate) fn picks_slots(&self) -> bool {
        self.picks_slots.load(Ordering::Relaxed)
    }

    /// A walk of a program that picks was compared, in a run whose records have this upper word of K.
    pub(crate) fn note_compares_picks(&self, k_high: u32) {
        self.compares_picks.store(u64::from(k_high) + 1, Ordering::Relaxed);
    }

    /// K, if that was noted since the last call.
    pub(crate) fn take_compares_picks(&self) -> Option<u64> {
        if self.compares_picks.load(Ordering::Relaxed) == 0 {
            return None;
        }
        self.compares_picks.swap(0, Ordering::Relaxed).checked_sub(1).map(|k_high| k_high << 32)
    }

    /// And one that picks ray structures there ([`crate::descriptor::cardrec::at_bind::hold_picked_structures`]).
    pub(crate) fn note_picks_structures(&self) {
        self.structures(crate::rt::OnList::note_pick);
    }

    pub(crate) fn picks_structures(&self) -> bool {
        self.structures(|on| on.first_pick().is_some())
    }

    pub(crate) fn picks_records(&self) -> bool {
        self.picks_records.load(Ordering::Relaxed)
    }

    pub(crate) fn end_at_write(&self) {
        self.ends_at_write.store(true, Ordering::Relaxed);
    }

    pub(crate) fn ends_at_write(&self) -> bool {
        self.ends_at_write.load(Ordering::Relaxed)
    }

    pub(crate) fn uses(
        &self,
        resource: crate::object::This,
        copy: &Arc<crate::resource::HostTexture>,
        wanted: u32,
    ) {
        self.touch();
        let write = (wanted & WRITE_STATES) != 0;
        let mut d = self.deferred.lock().unwrap_or_else(|e| e.into_inner());
        let key = Arc::as_ptr(copy) as usize;
        d.retain.retain(copy);
        if write {
            d.wrote.insert(resource as usize, Arc::downgrade(copy));
        }
        d.note_use_key(key, wanted);
    }

    pub(crate) fn alias_refresh(
        &self,
        placed: &Arc<crate::resource::HostTexture>,
        source: &Arc<crate::resource::HostTexture>,
    ) -> bool {
        self.touch();
        let dst_key = Arc::as_ptr(placed) as usize;
        let src_key = Arc::as_ptr(source) as usize;
        let mut d = self.deferred.lock().unwrap_or_else(|e| e.into_inner());
        d.retain.retain(source);
        d.alias_refresh_key(dst_key, src_key)
    }

    #[cfg(test)]
    pub(super) fn uses_key_for_test(&self, key: usize, wanted: u32) {
        self.touch();
        self.deferred.lock().unwrap_or_else(|e| e.into_inner()).note_use_key(key, wanted);
    }

    #[cfg(test)]
    pub(super) fn stated_key_for_test(&self, key: usize, written: bool) {
        self.touch();
        self.deferred.lock().unwrap_or_else(|e| e.into_inner()).note_stated_key(key, written);
    }

    #[cfg(test)]
    pub(super) fn alias_refresh_key_for_test(&self, dst_key: usize, src_key: usize) -> bool {
        self.touch();
        self.deferred.lock().unwrap_or_else(|e| e.into_inner()).alias_refresh_key(dst_key, src_key)
    }

    pub(crate) fn retain_arc<T: Send + Sync + 'static>(&self, arc: &Arc<T>) {
        self.begin_live();
        self.deferred.lock().unwrap_or_else(|e| e.into_inner()).retain.retain(arc);
    }

    pub(crate) fn hold(&self, thing: Box<dyn std::any::Any + Send>) {
        self.begin_live();
        self.deferred.lock().unwrap_or_else(|e| e.into_inner()).retain.retain_owned(Mutex::new(thing));
    }

    /// It builds or reads a ray-tracing structure.
    pub(crate) fn uses_structure(&self, used: crate::rt::Use) {
        self.deferred.lock().unwrap_or_else(|e| e.into_inner()).structures.note(used);
    }

    pub(crate) fn structures<R>(&self, with: impl FnOnce(&mut crate::rt::OnList) -> R) -> R {
        with(&mut self.deferred.lock().unwrap_or_else(|e| e.into_inner()).structures)
    }

    pub(crate) fn hold_bda_chunk(&self, buf: OwnedBuffer) {
        self.touch();
        let mut d = self.deferred.lock().unwrap_or_else(|e| e.into_inner());
        d.retain.retain(&buf.0);
        if !d.bda_chunk_ids.contains(&buf.id()) {
            d.bda_chunk_ids.push(buf.id());
        }
    }

    pub(crate) fn holds_twin(&self, twin: &Arc<crate::resource::Twin>) {
        self.begin_live();
        self.deferred.lock().unwrap_or_else(|e| e.into_inner()).retain.retain(twin);
    }

    pub(crate) fn hold_copy(&self, shadow: &Arc<crate::shadow::Shadow>) -> bool {
        let key = Arc::as_ptr(shadow) as usize;
        // A frame's draws ask some ten thousands of times for copies their list holds already.
        if self.held_recent.has(key) && self.live_active.load(Ordering::Acquire) {
            return false;
        }
        self.begin_live();
        let mut d = self.deferred.lock().unwrap_or_else(|e| e.into_inner());
        if d.copies_held.contains_key(&key) {
            self.held_recent.note(key);
            return false;
        }
        d.retain.retain(shadow);
        d.copies_held.insert(key, Arc::clone(shadow));
        self.held_recent.note(key);
        drop(d);
        shadow.note_arena_used();
        true
    }

    #[cfg(any(test, feature = "diagnostics"))]
    pub(crate) fn holds_copy(&self, shadow: &Arc<crate::shadow::Shadow>) -> bool {
        let d = self.deferred.lock().unwrap_or_else(|e| e.into_inner());
        d.copies_held.contains_key(&(Arc::as_ptr(shadow) as usize))
            || d.held_copy_sets.iter().any(|set| set.contains(shadow))
    }

    #[cfg(feature = "diagnostics")]
    pub(crate) fn refresh_asked(&self, _shadow: &Arc<crate::shadow::Shadow>, _at: usize, _len: usize) -> bool {
        false
    }

    #[cfg(feature = "diagnostics")]
    pub(crate) fn fed_read(&self, _address: u64, _len: u64, _ask: crate::askwhy::Ask) {}

    pub(crate) fn note_open_use(&self, object: &Arc<crate::bufobj::Object>) -> bool {
        self.begin_live();
        let key = Arc::as_ptr(object) as usize;
        let mut d = self.deferred.lock().unwrap_or_else(|e| e.into_inner());
        if d.open_objects.contains_key(&key) {
            return false;
        }
        d.retain.retain(object);
        d.open_objects.insert(key, Arc::downgrade(object));
        true
    }

    /// It writes title memory `[from, to)` of the graphics heap on the card.
    pub(crate) fn note_heap_write(&self, from: usize, to: usize) {
        self.heap_writes_told.fetch_add(1, Ordering::Relaxed);
        let mut d = self.deferred.lock().unwrap_or_else(|e| e.into_inner());
        // The same views come again with each dispatch.
        if !d.heap_writes.iter().rev().take(8).any(|w| *w == (from, to)) {
            d.heap_writes.push((from, to));
        }
    }

    /// It writes `copy`, of title memory outside the graphics heap, on the card, which no list sent before does.
    pub(crate) fn note_copy_write(&self, copy: &Arc<crate::shadow::Shadow>) {
        self.touch();
        let mut d = self.deferred.lock().unwrap_or_else(|e| e.into_inner());
        // From the first one on every bind knows that title memory may lack it.
        if d.copies_written.insert(Arc::as_ptr(copy) as usize, Arc::downgrade(copy)).is_none() {
            self.heap_writes_told.fetch_add(1, Ordering::Relaxed);
        }
    }

    /// Those of [`Self::note_copy_write`], for the submission.
    pub(super) fn take_copies_written(&self) -> Vec<Arc<crate::shadow::Shadow>> {
        let written = std::mem::take(&mut self.deferred.lock().unwrap_or_else(|e| e.into_inner()).copies_written);
        written.into_values().filter_map(|copy| copy.upgrade()).collect()
    }

    /// Moves with every write of the heap it is told of, one it knows already too, and with the first of each other copy: a copy of title memory made before may be old.
    pub(crate) fn heap_writes_told(&self) -> u64 {
        self.heap_writes_told.load(Ordering::Relaxed)
    }

    pub(crate) fn note_heap_copy(&self, copy: HeapCopy) {
        self.deferred.lock().unwrap_or_else(|e| e.into_inner()).heap_copies.push(copy);
    }

    /// What [`Self::note_heap_write`] noted, put behind `into`'s, and the copies of [`Self::note_heap_copy`].
    pub(super) fn take_heap_writes(&self, into: &mut Vec<(usize, usize)>) -> Vec<HeapCopy> {
        let mut d = self.deferred.lock().unwrap_or_else(|e| e.into_inner());
        into.append(&mut d.heap_writes);
        std::mem::take(&mut d.heap_copies)
    }

    pub(super) fn take_open_uses(&self) -> Vec<Arc<crate::bufobj::Object>> {
        self.deferred
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .open_objects
            .drain()
            .filter_map(|(_, o)| o.upgrade())
            .collect()
    }

    pub(crate) fn first_use(&self, key: usize) -> bool {
        self.touch();
        self.deferred.lock().unwrap_or_else(|e| e.into_inner()).first_uses.insert(key)
    }

    pub(crate) fn queries(&self) -> &crate::query::OnList {
        &self.queries
    }

    /// Where a title copy of `len` bytes from `src` to `dst` recorded now runs ([`ListSpans::copy_place`]).
    pub(crate) fn copy_place(&self, dst: u64, src: u64, len: u64) -> Placement {
        self.deferred.lock().unwrap_or_else(|e| e.into_inner()).spans.copy_place(dst, src, len)
    }

    /// Where a fill from `len` bytes of title memory at `src` recorded now runs ([`ListSpans::fill_place`]).
    pub(crate) fn fill_place(&self, src: u64, len: u64) -> Placement {
        self.deferred.lock().unwrap_or_else(|e| e.into_inner()).spans.fill_place(src, len)
    }

    /// A copy in title memory at submission (P1); later refreshes of what it writes must run again after it.
    pub(crate) fn defer_copy(&self, dst: *mut u8, src: *const u8, len: usize, _from: StepFrom) {
        self.touch();
        let mut d = self.deferred.lock().unwrap_or_else(|e| e.into_inner());
        d.refreshed.clear();
        d.steps.push(LinuxStep::Copy(dst as usize, src as usize, len));
    }

    /// Records a fill in title memory or on the card in list order; a hazardous fill without a card route poisons the list.
    pub(crate) fn defer_fill_card(&self, dst: (BufferId, u64), ptr: *mut u8, src: *const u8, len: usize, from: StepFrom) {
        self.touch();
        if self.fill_place(src as u64, len as u64) == Placement::Card {
            if let Err(why) = self.fills_on_card(&[CardFill { into: dst, from: src as u64, len: len as u64 }]) {
                hazard_copy_refused(self, from.name(), why, ptr as u64, src as u64, len as u64);
                return;
            }
            #[cfg(feature = "diagnostics")]
            crate::copystat::l0_placed(crate::copystat::L0Op::Fill, len as u64, true, true);
            return;
        }
        self.deferred
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .steps
            .push(LinuxStep::Fill(ptr as usize, src as usize, len));
        #[cfg(feature = "diagnostics")]
        crate::copystat::l0_placed(crate::copystat::L0Op::Fill, len as u64, false, false);
    }

    /// The BDA chunk this list holds that `gpu`, an address `BdaArena` handed out to it, lies in, with the offset there.
    pub(crate) fn bda_destination(&self, gpu: u64) -> Option<(BufferId, u64)> {
        let backend = crate::backend::backend()?;
        let d = self.deferred.lock().unwrap_or_else(|e| e.into_inner());
        chunk_holding(d.bda_chunk_ids.iter().map(|&id| (id, backend.buffer_gpu_address(id))), gpu)
    }

    pub(crate) fn defer_refresh(
        &self,
        shadow: &Arc<crate::shadow::Shadow>,
        address: usize,
        len: usize,
        ask: crate::askwhy::Ask,
    ) {
        self.touch();
        let mut d = self.deferred.lock().unwrap_or_else(|e| e.into_inner());
        d.retain.retain(shadow);
        d.spans.note_read(address as u64, len as u64);
        d.refresh(shadow, address, len, ask);
    }

    pub(crate) fn refresh_heap_copy_set(
        &self,
        held: &Arc<HeldCopySet>,
        refresh: &[Arc<crate::shadow::Shadow>],
        ask: crate::askwhy::Ask,
    ) {
        let has_held = !held.is_empty();
        if !has_held && refresh.is_empty() {
            return;
        }
        self.begin_live();
        let mut inserted_held = false;
        let mut refreshed = false;
        {
            let mut d = self.deferred.lock().unwrap_or_else(|e| e.into_inner());
            let d = &mut *d;
            if has_held && !d.held_copy_sets.iter().any(|existing| Arc::ptr_eq(existing, held)) {
                d.retain.retain(held);
                d.held_copy_sets.push(Arc::clone(held));
                inserted_held = true;
            }
            for shadow in refresh {
                let (start, len) = shadow.span();
                d.retain.retain(shadow);
                d.spans.note_read(start, len);
                d.refresh(shadow, start as usize, len as usize, ask);
                refreshed = true;
            }
        }
        if refreshed {
            self.untouched.store(false, Ordering::Relaxed);
        }
        if !has_held {
            return;
        }
        if inserted_held {
            held.note_arenas_used();
        }
        #[cfg(feature = "diagnostics")]
        for shadow in held.copies() {
            let (start, len) = shadow.span();
            if shadow.uploaded() {
                shadow.used_by(self, start, len, ask);
            } else if !shadow.fed() {
                crate::regions::kept(start as usize, len as usize);
            }
        }
        #[cfg(not(feature = "diagnostics"))]
        for shadow in held.uploaded() {
            let (start, len) = shadow.span();
            shadow.used_by(self, start, len, ask);
        }
    }

    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn refresh_heap_shadows(&self, copies: &[Arc<crate::shadow::Shadow>], ask: crate::askwhy::Ask) {
        if copies.is_empty() {
            return;
        }
        let mut held = Vec::new();
        let mut refresh = Vec::new();
        for shadow in copies {
            if shadow.only_held() {
                held.push(Arc::clone(shadow));
            } else {
                refresh.push(Arc::clone(shadow));
            }
        }
        self.refresh_heap_copy_set(&HeldCopySet::new(held), &refresh, ask);
    }

    pub(crate) fn defer_exact(
        &self,
        shadow: &Arc<crate::shadow::Shadow>,
        address: usize,
        len: usize,
        ask: crate::askwhy::Ask,
    ) {
        self.touch();
        let mut d = self.deferred.lock().unwrap_or_else(|e| e.into_inner());
        d.retain.retain(shadow);
        d.spans.note_read(address as u64, len as u64);
        let key = (Arc::as_ptr(shadow) as usize, address, len | (1 << 63));
        if d.refreshed.insert(key, true).is_none() {
            d.steps.push(LinuxStep::Exact(shadow.clone(), address, len, ask));
        }
    }

    pub(crate) fn defer_gpu_write(&self, shadow: &Arc<crate::shadow::Shadow>, address: usize, len: usize) {
        self.touch();
        let mut d = self.deferred.lock().unwrap_or_else(|e| e.into_inner());
        d.retain.retain(shadow);
        d.spans.note_write(address as u64, len as u64);
        d.steps.push(LinuxStep::GpuWrite(shadow.clone(), address, len));
    }

    /// After the submission, lands only the read-back `rows` from staging `buffer` into the title footprint at `dst`.
    pub(crate) fn defer_read_back(&self, buffer: BufferId, dst: *mut u8, rows: BackRows) {
        self.touch();
        let owned = OwnedBuffer::new(buffer);
        let mut d = self.deferred.lock().unwrap_or_else(|e| e.into_inner());
        d.retain.retain(&owned.0);
        d.backs.push((owned, dst as usize, rows));
    }

    pub(crate) fn defer_write(&self, dst: *mut u8, what: crate::queue::Written, bytes: usize) {
        self.touch();
        self.deferred
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .writes
            .push((dst as usize, what, bytes));
    }

    /// What `wanted` holds by the resources the list wrote, each with the texture written.
    pub(crate) fn wrote<V: Clone>(
        &self,
        wanted: &std::collections::HashMap<usize, V>,
    ) -> Vec<(V, Arc<crate::resource::HostTexture>)> {
        let d = self.deferred.lock().unwrap_or_else(|e| e.into_inner());
        both(wanted, &d.wrote).filter_map(|(v, c)| Some((v.clone(), c.upgrade()?))).collect()
    }

    pub(crate) fn defer_texture_backs(&self, backs: Vec<crate::copyback::Back>) {
        self.begin_live();
        self.deferred
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .texture_backs
            .extend(backs);
    }

    pub(crate) fn note_readback(&self, shadow: &Arc<crate::shadow::Shadow>, address: usize, len: usize) {
        let end = address.saturating_add(len);
        if address == end {
            return;
        }
        self.begin_live();
        let mut d = self.deferred.lock().unwrap_or_else(|e| e.into_inner());
        let d = &mut *d;
        d.retain.retain(shadow);
        let next = d.readbacks.len();
        match d.readback_index.entry(Arc::as_ptr(shadow) as usize) {
            std::collections::hash_map::Entry::Occupied(at) => d.readbacks[*at.get()].insert(address, end),
            std::collections::hash_map::Entry::Vacant(at) => {
                at.insert(next);
                d.readbacks.push(crate::copyback::readbacks::Writes {
                    shadow: shadow.clone(),
                    ranges: vec![(address, end)],
                });
            }
        }
    }

    pub(crate) fn readback_writes(&self) -> Vec<crate::copyback::readbacks::Writes> {
        self.deferred
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .readbacks
            .clone()
    }

    pub(crate) fn defer_readback_backs(&self, backs: Vec<crate::copyback::readbacks::Back>) {
        self.begin_live();
        self.deferred
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .readback_backs
            .extend(backs);
    }

    pub(crate) fn push_micro_capture(&self, cap: micro_capture::PendingMicroCapture) {
        self.touch();
        let mut d = self.deferred.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(lease) = cap.staging.as_ref() {
            d.micro_capture_leases.push(Arc::clone(lease));
        }
        d.micro_captures.push(cap);
        self.has_micro_captures.store(true, Ordering::Release);
    }

    pub(crate) fn push_probe_capture(&self, probe: crate::host::linux::micro_capture::PendingProbe) {
        self.touch();
        let mut d = self.deferred.lock().unwrap_or_else(|e| e.into_inner());
        d.probe_captures.push(probe);
        self.has_micro_captures.store(true, Ordering::Release);
    }

    /// How many samples this list has for the recording, and its probes.
    #[cfg(test)]
    pub(crate) fn captures_for_test(&self) -> (usize, Vec<micro_capture::PendingProbe>) {
        let d = self.deferred.lock().unwrap();
        (d.micro_captures.len(), d.probe_captures.clone())
    }

    pub(crate) fn activate_probe_capture(&self, op_token: u64) {
        let mut d = self.deferred.lock().unwrap_or_else(|e| e.into_inner());
        for probe in d.probe_captures.iter_mut().rev() {
            if probe.op_token == op_token {
                probe.discarded_before_draw = false;
                break;
            }
        }
    }

    pub(super) fn take_probe_captures(&self) -> Vec<micro_capture::PendingProbe> {
        if !self.has_micro_captures.load(Ordering::Acquire) {
            return Vec::new();
        }
        let mut d = self.deferred.lock().unwrap_or_else(|e| e.into_inner());
        let probes = std::mem::take(&mut d.probe_captures);
        if d.micro_captures.is_empty() && d.micro_capture_leases.is_empty() {
            self.has_micro_captures.store(false, Ordering::Release);
        }
        probes
    }

    pub(crate) fn cancel_micro_capture_for_op(&self, op_token: u64) {
        if op_token == 0 || !self.has_micro_captures.load(Ordering::Acquire) {
            return;
        }
        let cancelled = {
            let mut d = self.deferred.lock().unwrap_or_else(|e| e.into_inner());
            let mut removed = Vec::new();
            let mut i = 0;
            while i < d.micro_captures.len() {
                if d.micro_captures[i].op_token == op_token {
                    removed.push(d.micro_captures.swap_remove(i));
                } else {
                    i += 1;
                }
            }
            // Keep probes whose zero-copy was already recorded pinned until GPU retirement or list reset/drop.
            for probe in &mut d.probe_captures {
                if probe.op_token == op_token {
                    probe.discarded_before_draw = true;
                }
            }
            if d.micro_captures.is_empty()
                && d.micro_capture_leases.is_empty()
                && d.probe_captures.is_empty()
            {
                self.has_micro_captures.store(false, Ordering::Release);
            }
            removed
        };
        for mut cap in cancelled {
            cap.cancel_publication_and_quota();
        }
    }

    pub(crate) fn recorded_subresource_layout(
        &self,
        texture: &Arc<crate::resource::HostTexture>,
        mip: u32,
        slice: u32,
        plane: u32,
    ) -> Option<u32> {
        let shape = texture.image_shape();
        let ptr = Arc::as_ptr(texture);
        let d = self.deferred.lock().unwrap_or_else(|e| e.into_inner());
        for (weak, sub, after) in d.entries.iter().rev() {
            if !std::ptr::eq(weak.as_ptr(), ptr) {
                continue;
            }
            let resolved = vesuvite_gpu_abi::ResolvedRange::resolve_raw(*sub, &shape);
            if mip >= resolved.mips.start
                && mip < resolved.mips.end
                && slice >= resolved.layers.start
                && slice < resolved.layers.end
                && plane >= resolved.guest_planes.start
                && plane < resolved.guest_planes.end
            {
                return Some(*after);
            }
        }
        None
    }

    /// Runs `with` on each draw recorded on the list for a replay and not sent yet.
    pub(crate) fn each_micro_capture(&self, with: impl FnMut(&mut super::micro_capture::PendingMicroCapture)) {
        if self.has_micro_captures.load(Ordering::Acquire) {
            self.deferred.lock().unwrap_or_else(|e| e.into_inner()).micro_captures.iter_mut().for_each(with);
        }
    }

    pub(super) fn attach_micro_captures_for_flight(&self, dst: &mut InFlightSubmit) {
        if !self.has_micro_captures.load(Ordering::Acquire) {
            return;
        }
        let mut d = self.deferred.lock().unwrap_or_else(|e| e.into_inner());
        dst.micro_captures.append(&mut d.micro_captures);
        dst.probe_captures.append(&mut d.probe_captures);
        dst.micro_capture_leases
            .extend(d.micro_capture_leases.iter().cloned());
        if d.micro_captures.is_empty()
            && d.micro_capture_leases.is_empty()
            && d.probe_captures.is_empty()
        {
            self.has_micro_captures.store(false, Ordering::Release);
        }
    }

    pub(super) fn take_micro_captures_for_failed_submit(&self, dst: &mut InFlightSubmit) {
        if !self.has_micro_captures.load(Ordering::Acquire) {
            return;
        }
        let mut d = self.deferred.lock().unwrap_or_else(|e| e.into_inner());
        dst.micro_captures.append(&mut d.micro_captures);
        dst.probe_captures.append(&mut d.probe_captures);
        dst.micro_capture_leases.append(&mut d.micro_capture_leases);
        self.has_micro_captures.store(false, Ordering::Release);
    }

    /// Runs what the list does before its submission, as the submission does; the fault that refuses the list then, if any.
    #[cfg(test)]
    pub(crate) fn before_submit_for_test(&self) -> Option<RecordFault> {
        assert!(super::run_before_submit_batch(&[self], super::RefreshCursor::default()).is_ok(), "staging memory");
        self.fault_with(None)
    }

    /// The refreshes recorded, `(address, bytes)` in order.
    #[cfg(test)]
    pub(crate) fn refresh_steps_for_test(&self) -> Vec<(usize, usize)> {
        let d = self.deferred.lock().unwrap_or_else(|e| e.into_inner());
        d.steps
            .iter()
            .filter_map(|s| match s {
                LinuxStep::Refresh(_, at, len, _) => Some((*at, *len)),
                _ => None,
            })
            .collect()
    }

    /// The writes of the card the list was told of, `(address, bytes)` in order.
    #[cfg(test)]
    pub(crate) fn gpu_writes_for_test(&self) -> Vec<(usize, usize)> {
        let d = self.deferred.lock().unwrap_or_else(|e| e.into_inner());
        d.steps
            .iter()
            .filter_map(|s| match s {
                LinuxStep::GpuWrite(_, at, len) => Some((*at, *len)),
                _ => None,
            })
            .collect()
    }

    #[cfg(test)]
    pub(crate) fn land_readbacks_for_test(&self) {
        let backs = std::mem::take(
            &mut self
                .deferred
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .readback_backs,
        );
        if !backs.is_empty() {
            crate::copyback::readbacks::land(backs);
        }
    }
}

impl Recording<'_> {
    /// The command list to record into: from here the list did GPU work ([`HostList::touch`]).
    pub(crate) fn cmd(&self) -> CmdListHandle {
        self.list.touch();
        self.list.list
    }

    /// Poisons the recording with `f` ([`HostList::fail`]): its batch is refused at execute.
    pub(crate) fn fail(&self, f: RecordFault) {
        self.list.fail(f);
    }

    /// The host pipeline of title pipeline `this`, looked up under this live recording and borrowed no longer than it.
    pub(crate) fn pipeline(&self, this: crate::object::This) -> Option<&'_ crate::pipeline::host::HostPipeline> {
        crate::pipeline::host_pipeline(this)
    }
}

/// The values of the keys in both maps, looked up from the smaller: a frame's lists write thousands of textures, and few have a readback buffer.
fn both<'a, V, W, S: std::hash::BuildHasher, T: std::hash::BuildHasher>(
    a: &'a std::collections::HashMap<usize, V, S>,
    b: &'a std::collections::HashMap<usize, W, T>,
) -> impl Iterator<Item = (&'a V, &'a W)> {
    let from_a = a.len() <= b.len();
    let of_a = a.iter().take(if from_a { usize::MAX } else { 0 }).filter_map(|(k, v)| Some((v, b.get(k)?)));
    let of_b = b.iter().take(if from_a { 0 } else { usize::MAX }).filter_map(|(k, w)| Some((a.get(k)?, w)));
    of_a.chain(of_b)
}

#[cfg(test)]
mod both_tests {
    #[test]
    fn both_gives_the_shared_keys_whichever_map_is_smaller() {
        let few: std::collections::HashMap<usize, &str> = [(3, "c"), (7, "g"), (900, "none")].into();
        let many: super::FastMap<usize, usize> = (0..100).map(|k| (k, k * 10)).collect();
        let mut from_few: Vec<_> = super::both(&few, &many).map(|(v, w)| (*v, *w)).collect();
        let mut from_many: Vec<_> = super::both(&many, &few).map(|(w, v)| (*v, *w)).collect();
        from_few.sort_unstable();
        from_many.sort_unstable();
        assert_eq!(from_few, [("c", 30), ("g", 70)]);
        assert_eq!(from_many, from_few);
        assert_eq!(super::both(&few, &super::FastMap::<usize, usize>::default()).count(), 0);
    }
}

#[cfg(test)]
mod recording_tests {
    use super::{HostList, ListRuns, RunSlot};
    use vesuvite_gpu_abi::CmdListHandle;

    fn cmd(index: u32) -> CmdListHandle {
        CmdListHandle::from_parts(index, 1)
    }

    #[test]
    fn recording_is_live_before_anything_is_recorded_and_cmd_touches() {
        let l = HostList::new(cmd(901));
        let rec = l.recording();
        let serial = l.live_serial();
        assert_ne!(serial, 0, "the token pins reclaim::HOST before any lookup");
        assert!(crate::reclaim::HOST.is_live(serial));
        assert!(l.untouched(), "a lookup alone records no GPU work");
        assert_eq!(rec.cmd(), cmd(901));
        assert!(!l.untouched(), "recording through the token marks the list touched");
        assert_eq!(l.recording().cmd(), cmd(901));
        assert_eq!(l.live_serial(), serial, "one serial per recording");
        l.release();
        assert!(!crate::reclaim::HOST.is_live(serial));
    }

    #[test]
    fn unnamed_global_barrier_handle_never_goes_live_or_touches() {
        let l = HostList::new(cmd(902));
        assert_eq!(l.unnamed(), cmd(902));
        assert_eq!(l.cmd(), l.unnamed());
        assert_eq!(l.live_serial(), 0, "a name-free global barrier does not pin reclaim::HOST");
        assert!(l.untouched());
    }

    #[test]
    fn pipeline_lookup_runs_under_a_live_recording() {
        let l = HostList::new(cmd(903));
        let rec = l.recording();
        let serial = l.live_serial();
        assert!(rec.pipeline(std::ptr::null()).is_none());
        assert!(crate::reclaim::HOST.is_live(serial), "the recording stays live across the lookup");
        assert!(l.untouched(), "a lookup that finds nothing records nothing");
        l.release();
    }

    #[test]
    fn readbacks_join_per_copy_through_the_index_and_a_reset_starts_them_over() {
        let l = HostList::new(cmd(905));
        let copies: Vec<_> = (0..300u64).map(|i| crate::shadow::window_for_test(0x100_0000 + i * 0x1000, 0x1000)).collect();
        for round in 0..2usize {
            for c in &copies {
                let at = c.span().0 as usize + round * 0x200;
                l.note_readback(c, at, 0x100);
            }
        }
        l.note_readback(&copies[0], 0x100_0000, 0);
        let writes = l.readback_writes();
        assert_eq!(writes.len(), copies.len(), "one entry per copy, in the order first noted");
        for (w, c) in writes.iter().zip(&copies) {
            let base = c.span().0 as usize;
            assert!(std::sync::Arc::ptr_eq(&w.shadow, c));
            assert_eq!(w.ranges, vec![(base, base + 0x100), (base + 0x200, base + 0x300)]);
        }
        l.release();
        l.note_readback(&copies[7], 0x100_7000, 0x10);
        let writes = l.readback_writes();
        assert_eq!(writes.len(), 1);
        assert!(std::sync::Arc::ptr_eq(&writes[0].shadow, &copies[7]) && writes[0].ranges == vec![(0x100_7000, 0x100_7010)]);
    }

    #[test]
    fn worked_repeat_stays_unrun_until_reset_and_reset_rearms_it() {
        let l = HostList::new(cmd(904));
        let _ = l.recording().cmd();
        let first = l.live_serial();
        l.mark(super::Repeat { syncs: true, again: false, worked: false });
        assert_eq!(ListRuns::plan(&[&l]).slots, vec![RunSlot::List(0)]);
        l.note_submitted(0);
        l.mark(super::Repeat { syncs: true, again: true, worked: true });
        let plan = ListRuns::plan(&[&l]);
        assert_eq!(plan.slots, vec![RunSlot::Sync], "the worked repeat's recording is not re-run (N44 parked)");
        assert_eq!(plan.repeats, vec![(true, true)], "and it is counted");
        l.reset();
        assert!(!crate::reclaim::HOST.is_live(first));
        assert_eq!(l.live_serial(), 0);
        let _ = l.recording().cmd();
        let again = l.live_serial();
        assert!(again > first, "a reset list re-pins with a fresh serial when it records again");
        assert_eq!(ListRuns::plan(&[&l]).slots, vec![RunSlot::List(0)]);
        l.release();
    }

    #[test]
    fn shared_held_copy_set_retains_once_dedupes_and_survives_reset_while_in_flight() {
        use std::sync::Arc;
        use vesuvite_gpu_abi::BufferId;
        use crate::askwhy::{Ask, Who};
        use crate::shadow::Shadow;
        use super::{HeldCopySet, InFlightSubmit};

        let copies: Vec<Arc<Shadow>> = (0..16u32)
            .map(|i| Arc::new(Shadow::pieces(BufferId::from_parts(0x8100 + i, 1), 0, 0x100_0000 + u64::from(i) * 0x1_0000, 0x1_0000)))
            .collect();
        let set = HeldCopySet::new(copies.clone());
        let l1 = HostList::new(cmd(920));
        let l2 = HostList::new(cmd(921));

        l1.refresh_heap_copy_set(&set, &[], Ask::sizeless(Who::HeapViews));
        l1.refresh_heap_copy_set(&set, &[], Ask::sizeless(Who::HeapViews));
        l2.refresh_heap_copy_set(&set, &[], Ask::sizeless(Who::HeapViews));

        {
            let d1 = l1.deferred.lock().unwrap();
            assert_eq!(d1.held_copy_sets.len(), 1);
            assert!(d1.copies_held.is_empty());
            assert_eq!(d1.retain.len(), 1);
        }
        assert_eq!(Arc::strong_count(&set), 5);
        for c in &copies {
            assert_eq!(Arc::strong_count(c), 2);
        }

        let mut flight = InFlightSubmit { submission: 55, ..InFlightSubmit::default() };
        l1.take_for_flight(&mut flight);
        l2.take_for_flight(&mut flight);
        assert_eq!(set.stamped_submission(), 55);

        l1.reset();
        l2.reset();
        assert_eq!(Arc::strong_count(&set), 3);
        drop(set);
        assert!(copies.iter().all(|c| Arc::strong_count(c) == 2));
        drop(flight);
        assert!(copies.iter().all(|c| Arc::strong_count(c) == 1));
    }
}
