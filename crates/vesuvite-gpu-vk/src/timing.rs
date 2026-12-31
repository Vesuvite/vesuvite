use std::sync::{Arc, Mutex};

use ash::vk;
use vesuvite_gpu_abi::{
    BackendError, BackendResult, BufferId, CmdListHandle, FenceHandle, QueryKind, QueryPoolHandle,
    QueueKind,
};

use super::device::VkDevice;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum QuerySlotState {
    Ready,
    UsedInFlight,
    Resolved(FenceHandle, u64),
    /// Reset by a vkCmdResetQueryPool at the start of this owner's current recording.
    CbReset(CmdListHandle),
}

#[derive(Clone, Copy, Debug)]
struct QuerySlot {
    state: QuerySlotState,
    last_use_seq: u64,
    unsubmitted_uses: u32,
    pending_fences: [Option<(FenceHandle, u64)>; 3],
    untracked_pending: bool,
    owner: Option<CmdListHandle>,
    tail: bool,
    /// Its last write was refused (it needed a reset no command could record there): a resolve writes 0 for it.
    refused: bool,
}

impl QuerySlot {
    const FRESH: Self = Self {
        state: QuerySlotState::UsedInFlight,
        last_use_seq: 0,
        unsubmitted_uses: 0,
        pending_fences: [None; 3],
        untracked_pending: false,
        owner: None,
        tail: false,
        refused: false,
    };

    /// Reset and not begun since, so a resolve must not wait on it.
    fn never_begun(&self) -> bool {
        matches!(self.state, QuerySlotState::Ready | QuerySlotState::CbReset(_))
    }

    fn record_submit_fence(&mut self, device: &VkDevice, submitted: Option<(FenceHandle, u64)>) {
        let Some((fence, value)) = submitted else {
            self.untracked_pending = true;
            return;
        };
        for entry in &mut self.pending_fences {
            if let Some((f, v)) = entry
                && *f == fence
            {
                *v = (*v).max(value);
                return;
            }
        }
        for entry in &mut self.pending_fences {
            let reusable = match *entry {
                None => true,
                Some((f, v)) => device.fence_value_raw(f).is_some_and(|cur| cur >= v),
            };
            if reusable {
                *entry = Some((fence, value));
                return;
            }
        }
        self.untracked_pending = true;
    }

    /// No recording holds it, and every submit that used it was tracked and has completed.
    fn submits_done(&self, done: impl Fn(FenceHandle, u64) -> bool) -> bool {
        self.unsubmitted_uses == 0 && !self.untracked_pending && self.pending_fences.iter().flatten().all(|&(f, v)| done(f, v))
    }

    /// A slot of a `host_read` pool is read only on the host, so a submitted one needs no resolve before its reset.
    fn can_host_reset(&self, device: &VkDevice, host_read: bool) -> bool {
        let consumed = match self.state {
            QuerySlotState::Resolved(_, _) => true,
            QuerySlotState::UsedInFlight => host_read && self.pending_fences.iter().any(Option::is_some),
            _ => false,
        };
        consumed && self.submits_done(|f, v| device.fence_value_raw(f).is_some_and(|cur| cur >= v))
    }
}

struct QueryPoolEntry {
    pool: vk::QueryPool,
    /// Timestamps read only by [`TimingManager::read_timestamps`], never resolved in a list.
    host_read: bool,
    /// Occlusion pools: slot i's continuation after a render-pass split, begun outside the pass.
    tail_pool: Option<vk::QueryPool>,
    kind: QueryKind,
    use_seq: u64,
    slots: Vec<QuerySlot>,
}

/// One piece of a resolve: copy `lo..hi` from the pool, or write 0 for queries never begun.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ResolveRun {
    Copy(u32, u32),
    Zero(u32, u32),
}

pub struct ResolvePlan {
    pub pool: vk::QueryPool,
    pub tail_pool: Option<vk::QueryPool>,
    pub seq: u64,
    pub runs: Vec<ResolveRun>,
    /// Slot ranges whose counts continued in `tail_pool`; the resolve adds them on.
    pub tails: Vec<(u32, u32)>,
}

/// What beginning a slot records: `cmd_reset` asks for a vkCmdResetQueryPool before the begin.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum SlotBegin {
    Use { pool: vk::QueryPool, kind: QueryKind, cmd_reset: bool },
    /// It needs a reset no command may record where it is begun (inside a render pass, or on a transfer-only queue): nothing is recorded.
    Refused,
}

/// How a slot is made ready when `owner` begins it.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum BeginReset {
    None,
    Host,
    /// vkCmdResetQueryPool in the recording, which has to leave any render pass first.
    Cmd,
}

fn reset_before_begin(state: QuerySlotState, owner: CmdListHandle, host_ok: bool) -> BeginReset {
    match state {
        QuerySlotState::Ready => BeginReset::None,
        QuerySlotState::CbReset(by) if by == owner => BeginReset::None,
        QuerySlotState::Resolved(_, _) if host_ok => BeginReset::Host,
        _ => BeginReset::Cmd,
    }
}

/// The reset a begin needs; `None`: refused, it needs a command reset where none may be recorded.
fn begin_reset(state: QuerySlotState, owner: CmdListHandle, host_ok: bool, cmd_reset_ok: bool) -> Option<BeginReset> {
    match reset_before_begin(state, owner, host_ok) {
        BeginReset::Cmd if !cmd_reset_ok => None,
        reset => Some(reset),
    }
}

fn push_run(runs: &mut Vec<(u32, u32)>, i: u32) {
    match runs.last_mut() {
        Some((_, hi)) if *hi == i => *hi = i + 1,
        _ => runs.push((i, i + 1)),
    }
}

/// Splits `lo..hi` into copy and zero runs, and the ranges with a tail to add.
fn plan_resolve(slots: &[QuerySlot], lo: usize, hi: usize) -> (Vec<ResolveRun>, Vec<(u32, u32)>) {
    let mut runs: Vec<ResolveRun> = Vec::new();
    let mut tails = Vec::new();
    for (i, s) in slots[lo..hi].iter().enumerate() {
        let i = (lo + i) as u32;
        let zero = s.never_begun() || s.refused;
        match runs.last_mut() {
            Some(ResolveRun::Copy(_, end)) if !zero && *end == i => *end = i + 1,
            Some(ResolveRun::Zero(_, end)) if zero && *end == i => *end = i + 1,
            _ if zero => runs.push(ResolveRun::Zero(i, i + 1)),
            _ => runs.push(ResolveRun::Copy(i, i + 1)),
        }
        if s.tail && !zero {
            push_run(&mut tails, i);
        }
    }
    (runs, tails)
}

/// Turns `owner`'s consumed, not yet host-resettable slots of `indices` into `CbReset(owner)`; returns their runs.
fn take_list_start_resets(
    slots: &mut [QuerySlot],
    indices: &mut Vec<u32>,
    owner: CmdListHandle,
    host_resettable: impl Fn(&QuerySlot) -> bool,
) -> Vec<(u32, u32)> {
    indices.sort_unstable();
    indices.dedup();
    let mut runs = Vec::new();
    for &i in indices.iter() {
        let Some(s) = slots.get_mut(i as usize) else {
            continue;
        };
        if s.owner != Some(owner)
            || s.unsubmitted_uses != 0
            || !matches!(s.state, QuerySlotState::Resolved(_, _))
            || host_resettable(s)
        {
            continue;
        }
        s.state = QuerySlotState::CbReset(owner);
        s.pending_fences = [None; 3];
        s.untracked_pending = false;
        push_run(&mut runs, i);
    }
    runs
}

/// Settles one pool's resolves of a submit (`(lo, hi, seq)` slot ranges): a slot whose latest resolve ran with the submit tracked is `Resolved`, else it stays in flight with `bumped` as its use. True when `bumped` was used.
fn settle_resolves(
    slots: &mut [QuerySlot],
    resolves: &[(usize, usize, u64)],
    submitted: Option<(FenceHandle, u64)>,
    bumped: u64,
    mut record: impl FnMut(&mut QuerySlot),
) -> bool {
    for &(lo, hi, _) in resolves {
        for s in &mut slots[lo..hi] {
            s.unsubmitted_uses = s.unsubmitted_uses.saturating_sub(1);
            record(s);
        }
    }
    let mut used_bump = false;
    for (n, &(lo, hi, seq)) in resolves.iter().enumerate() {
        for (i, s) in slots[lo..hi].iter_mut().enumerate() {
            let later = resolves
                .iter()
                .enumerate()
                .any(|(m, &(l, h, q))| m != n && (l..h).contains(&(lo + i)) && (q, m) > (seq, n));
            if later {
                continue;
            }
            if let Some((fence, value)) = submitted
                && !s.untracked_pending
                && s.last_use_seq == seq
                && s.unsubmitted_uses == 0
            {
                s.state = QuerySlotState::Resolved(fence, value);
            } else {
                s.state = QuerySlotState::UsedInFlight;
            }
        }
    }
    for &(lo, hi, _) in resolves {
        for s in &mut slots[lo..hi] {
            if !matches!(s.state, QuerySlotState::Resolved(_, _)) {
                s.last_use_seq = bumped;
                used_bump = true;
            }
        }
    }
    used_bump
}

/// What reading slots `lo..hi` on the host does: the runs to read or zero, and the ranges to host-reset behind the read.
#[derive(Debug, PartialEq, Eq)]
struct HostReadPlan {
    runs: Vec<ResolveRun>,
    resets: Vec<(u32, u32)>,
}

/// Plans a host read of `lo..hi`; `None` while a begun slot has no completed submit behind it (unsubmitted, untracked, or its fence not reached). A refused slot reads as 0 and is left as it is: its last use may still be in flight.
fn plan_host_read(slots: &[QuerySlot], lo: usize, hi: usize, done: impl Fn(FenceHandle, u64) -> bool) -> Option<HostReadPlan> {
    let settled = |s: &QuerySlot| s.pending_fences.iter().any(Option::is_some) && s.submits_done(&done);
    if !slots[lo..hi].iter().all(|s| s.never_begun() || s.refused || settled(s)) {
        return None;
    }
    let (runs, _) = plan_resolve(slots, lo, hi);
    let mut resets = Vec::new();
    for (i, s) in slots[lo..hi].iter().enumerate() {
        if !s.never_begun() && !s.refused {
            push_run(&mut resets, (lo + i) as u32);
        }
    }
    Some(HostReadPlan { runs, resets })
}

/// Slots read and host-reset: ready to be written again.
fn ready_after_host_reset(slots: &mut [QuerySlot]) {
    for s in slots {
        s.state = QuerySlotState::Ready;
        s.pending_fences = [None; 3];
        s.untracked_pending = false;
        s.tail = false;
    }
}

struct SlotTable<T> {
    slots: Vec<(u32, Option<T>)>,
    free: Vec<u32>,
}

impl<T> SlotTable<T> {
    fn new() -> Self {
        Self {
            slots: Vec::new(),
            free: Vec::new(),
        }
    }

    fn insert(&mut self, value: T) -> (u32, u32) {
        if let Some(index) = self.free.pop() {
            let slot = &mut self.slots[index as usize];
            slot.0 = slot.0.wrapping_add(1).max(1);
            slot.1 = Some(value);
            (index, slot.0)
        } else {
            let index = self.slots.len() as u32;
            self.slots.push((1, Some(value)));
            (index, 1)
        }
    }

    fn get(&self, index: u32, generation: u32) -> Option<&T> {
        let (slot_gen, entry) = self.slots.get(index as usize)?;
        if *slot_gen == generation {
            entry.as_ref()
        } else {
            None
        }
    }

    fn get_mut(&mut self, index: u32, generation: u32) -> Option<&mut T> {
        let (slot_gen, entry) = self.slots.get_mut(index as usize)?;
        if *slot_gen == generation {
            entry.as_mut()
        } else {
            None
        }
    }

    fn remove(&mut self, index: u32, generation: u32) -> Option<T> {
        let slot = self.slots.get_mut(index as usize)?;
        if slot.0 != generation {
            return None;
        }
        let value = slot.1.take()?;
        self.free.push(index);
        Some(value)
    }

    fn drain(&mut self) -> Vec<T> {
        self.free.clear();
        self.slots
            .drain(..)
            .filter_map(|(_, entry)| entry)
            .collect()
    }
}

/// A timestamp resolve on a transfer-only queue: read on the host into `dst` once `sig` is reached.
struct HostRead {
    owner: CmdListHandle,
    pool: vk::QueryPool,
    start: u32,
    runs: Vec<ResolveRun>,
    dst: BufferId,
    dst_offset: u64,
    sig: Option<(FenceHandle, u64)>,
    submitted: bool,
}

/// What each queue family can do with queries: timestamps written, and query commands (reset, copy results) recorded.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct QueueQueries {
    pub timestamps: bool,
    pub commands: bool,
}

impl QueueQueries {
    pub fn of(family: &vk::QueueFamilyProperties) -> Self {
        Self {
            timestamps: family.timestamp_valid_bits != 0,
            commands: family.queue_flags.intersects(vk::QueueFlags::GRAPHICS | vk::QueueFlags::COMPUTE),
        }
    }
}

pub struct TimingManager {
    device: Arc<VkDevice>,
    pools: Mutex<SlotTable<QueryPoolEntry>>,
    copy: QueueQueries,
    host_reads: Mutex<Vec<HostRead>>,
    calibrated_domain: std::sync::OnceLock<Option<vk::TimeDomainKHR>>,
    refused: std::sync::atomic::AtomicU64,
    unread: std::sync::atomic::AtomicU64,
}

impl TimingManager {
    pub fn new(device: Arc<VkDevice>) -> Self {
        let families = unsafe {
            device
                .instance
                .instance
                .get_physical_device_queue_family_properties(device.instance.physical_device)
        };
        let copy = families
            .get(device.copy_queue.family as usize)
            .map_or(QueueQueries { timestamps: false, commands: false }, QueueQueries::of);
        Self {
            device,
            pools: Mutex::new(SlotTable::new()),
            copy,
            host_reads: Mutex::new(Vec::new()),
            calibrated_domain: std::sync::OnceLock::new(),
            refused: std::sync::atomic::AtomicU64::new(0),
            unread: std::sync::atomic::AtomicU64::new(0),
        }
    }

    /// What `queue`'s family can do with queries.
    pub fn queue_queries(&self, queue: QueueKind) -> QueueQueries {
        match queue {
            QueueKind::Copy => self.copy,
            _ => QueueQueries { timestamps: true, commands: true },
        }
    }

    /// Query writes refused since the start because they needed a reset no command could record.
    pub fn refused_writes(&self) -> u64 {
        self.refused.load(std::sync::atomic::Ordering::Relaxed)
    }

    /// Host-read resolves that could not be read (no fence to wait on, no mapping, or the read failed) since the start.
    pub fn unread_host_reads(&self) -> u64 {
        self.unread.load(std::sync::atomic::Ordering::Relaxed)
    }

    pub fn create_query_pool(&self, kind: QueryKind, count: u32) -> BackendResult<QueryPoolHandle> {
        self.create_pool(kind, count, false)
    }

    /// A timestamp pool read only by [`Self::read_timestamps`]; unsupported without host query reset.
    pub fn create_host_read_timestamps(&self, count: u32) -> BackendResult<QueryPoolHandle> {
        if !self.device.host_query_reset() {
            return Err(BackendError::Unsupported("host-read timestamps need host query reset".into()));
        }
        self.create_pool(QueryKind::Timestamp, count, true)
    }

    fn create_pool(&self, kind: QueryKind, count: u32, host_read: bool) -> BackendResult<QueryPoolHandle> {
        if count == 0 {
            return Err(BackendError::InvalidArgument(
                "query pool count must be non-zero".into(),
            ));
        }
        let query_type = match kind {
            QueryKind::Timestamp => vk::QueryType::TIMESTAMP,
            QueryKind::Occlusion | QueryKind::BinaryOcclusion => vk::QueryType::OCCLUSION,
        };
        let info = vk::QueryPoolCreateInfo::default()
            .query_type(query_type)
            .query_count(count);
        let create = || {
            unsafe { self.device.raw.create_query_pool(&info, None) }.map_err(|e| {
                BackendError::Driver {
                    code: e.as_raw() as i64,
                    message: format!("vkCreateQueryPool failed: {e:?}"),
                }
            })
        };
        let pool = create()?;
        let tail_pool = if query_type == vk::QueryType::OCCLUSION {
            match create() {
                Ok(tail) => Some(tail),
                Err(e) => {
                    unsafe { self.device.raw.destroy_query_pool(pool, None) };
                    return Err(e);
                }
            }
        } else {
            None
        };
        let host_reset = self.device.host_query_reset();
        if host_reset {
            unsafe {
                self.device.raw.reset_query_pool(pool, 0, count);
            }
        }
        let initial = QuerySlot {
            state: if host_reset {
                QuerySlotState::Ready
            } else {
                QuerySlotState::UsedInFlight
            },
            ..QuerySlot::FRESH
        };
        let mut table = self.pools.lock().unwrap_or_else(|e| e.into_inner());
        let (index, generation) = table.insert(QueryPoolEntry {
            pool,
            host_read,
            tail_pool,
            kind,
            use_seq: 0,
            slots: vec![initial; count as usize],
        });
        Ok(QueryPoolHandle::from_parts(index, generation))
    }

    pub fn destroy_query_pool(&self, pool: QueryPoolHandle) {
        let removed = {
            let mut table = self.pools.lock().unwrap_or_else(|e| e.into_inner());
            table.remove(pool.index(), pool.generation())
        };
        if let Some(entry) = removed {
            let mut reads = self.host_reads.lock().unwrap_or_else(|e| e.into_inner());
            reads.retain(|r| r.pool != entry.pool);
            drop(reads);
            self.destroy_entry(&entry);
        }
    }

    fn destroy_entry(&self, entry: &QueryPoolEntry) {
        unsafe {
            self.device.raw.destroy_query_pool(entry.pool, None);
            if let Some(tail) = entry.tail_pool {
                self.device.raw.destroy_query_pool(tail, None);
            }
        }
    }

    pub fn get_pool(&self, pool: QueryPoolHandle) -> Option<(vk::QueryPool, QueryKind)> {
        let table = self.pools.lock().unwrap_or_else(|e| e.into_inner());
        table
            .get(pool.index(), pool.generation())
            .map(|entry| (entry.pool, entry.kind))
    }

    #[cfg(test)]
    pub(crate) fn raw_pools(&self) -> Vec<vk::QueryPool> {
        let table = self.pools.lock().unwrap_or_else(|e| e.into_inner());
        table.slots.iter().filter_map(|(_, entry)| entry.as_ref()).flat_map(|entry| [Some(entry.pool), entry.tail_pool]).flatten().collect()
    }

    /// [`Self::begin_slot`] where a command reset may be recorded: true when the slot still has to be reset in that recording.
    pub fn mark_and_needs_reset(
        &self,
        pool: QueryPoolHandle,
        index: u32,
        owner: CmdListHandle,
    ) -> Option<(vk::QueryPool, QueryKind, bool)> {
        match self.begin_slot(pool, index, owner, true)? {
            SlotBegin::Use { pool, kind, cmd_reset } => Some((pool, kind, cmd_reset)),
            SlotBegin::Refused => None,
        }
    }

    /// Begins slot `index` in the recording of `owner`; `cmd_reset_ok` says whether a vkCmdResetQueryPool may be recorded there.
    pub fn begin_slot(
        &self,
        pool: QueryPoolHandle,
        index: u32,
        owner: CmdListHandle,
        cmd_reset_ok: bool,
    ) -> Option<SlotBegin> {
        let mut table = self.pools.lock().unwrap_or_else(|e| e.into_inner());
        let entry = table.get_mut(pool.index(), pool.generation())?;
        let idx = index as usize;
        let Some(current) = entry.slots.get(idx).copied() else {
            return Some(SlotBegin::Use { pool: entry.pool, kind: entry.kind, cmd_reset: false });
        };
        let host_ok = self.device.host_query_reset()
            && !self.device.diag.is_device_lost()
            && current.can_host_reset(&self.device, entry.host_read);
        let cmd_reset = match begin_reset(current.state, owner, host_ok, cmd_reset_ok) {
            None => {
                entry.slots[idx].refused = true;
                self.refused.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                return Some(SlotBegin::Refused);
            }
            Some(BeginReset::None) => false,
            Some(BeginReset::Cmd) => true,
            Some(BeginReset::Host) => {
                let mut run_start = idx;
                while run_start > 0 && entry.slots[run_start - 1].can_host_reset(&self.device, entry.host_read) {
                    run_start -= 1;
                }
                let mut run_end = idx + 1;
                while run_end < entry.slots.len()
                    && entry.slots[run_end].can_host_reset(&self.device, entry.host_read)
                {
                    run_end += 1;
                }
                unsafe {
                    self.device.raw.reset_query_pool(
                        entry.pool,
                        run_start as u32,
                        (run_end - run_start) as u32,
                    );
                }
                for s in &mut entry.slots[run_start..run_end] {
                    s.state = QuerySlotState::Ready;
                    s.pending_fences = [None; 3];
                    s.untracked_pending = false;
                }
                false
            }
        };
        entry.use_seq = entry.use_seq.wrapping_add(1);
        entry.slots[idx].last_use_seq = entry.use_seq;
        let slot = &mut entry.slots[idx];
        slot.unsubmitted_uses = slot.unsubmitted_uses.saturating_add(1);
        slot.state = QuerySlotState::UsedInFlight;
        slot.owner = Some(owner);
        slot.tail = false;
        slot.refused = false;
        Some(SlotBegin::Use { pool: entry.pool, kind: entry.kind, cmd_reset })
    }

    /// Slot `index`'s count goes on in its tail query after a render-pass split; returns the tail pool.
    pub fn mark_tail(&self, pool: QueryPoolHandle, index: u32) -> Option<vk::QueryPool> {
        let mut table = self.pools.lock().unwrap_or_else(|e| e.into_inner());
        let entry = table.get_mut(pool.index(), pool.generation())?;
        let tail_pool = entry.tail_pool?;
        entry.slots.get_mut(index as usize)?.tail = true;
        Some(tail_pool)
    }

    /// `(pool, first, count)` resets for the start of `owner`'s recording, over its previous submit's slots `prev`.
    pub fn list_start_resets(
        &self,
        owner: CmdListHandle,
        prev: &mut Vec<(QueryPoolHandle, u32)>,
        out: &mut Vec<(QueryPoolHandle, vk::QueryPool, u32, u32)>,
    ) {
        if prev.is_empty() {
            return;
        }
        prev.sort_unstable_by_key(|&(p, i)| (p.index(), p.generation(), i));
        let host_reset = self.device.host_query_reset() && !self.device.diag.is_device_lost();
        let mut table = self.pools.lock().unwrap_or_else(|e| e.into_inner());
        let mut indices = Vec::new();
        let mut rest = prev.as_slice();
        while let Some(&(pool, _)) = rest.first() {
            let n = rest.iter().take_while(|&&(p, _)| p == pool).count();
            indices.clear();
            indices.extend(rest[..n].iter().map(|&(_, i)| i));
            rest = &rest[n..];
            let Some(entry) = table.get_mut(pool.index(), pool.generation()) else {
                continue;
            };
            let device = &*self.device;
            let host_read = entry.host_read;
            let runs = take_list_start_resets(&mut entry.slots, &mut indices, owner, |s| {
                host_reset && s.can_host_reset(device, host_read)
            });
            out.extend(runs.into_iter().map(|(lo, hi)| (pool, entry.pool, lo, hi - lo)));
        }
        prev.clear();
    }

    /// `owner`'s list-start resets were submitted (hold once `submitted` is reached) or discarded (`None`: unknown again).
    pub fn settle_list_start_resets(
        &self,
        owner: CmdListHandle,
        resets: &[(QueryPoolHandle, vk::QueryPool, u32, u32)],
        submitted: Option<(FenceHandle, u64)>,
    ) {
        if resets.is_empty() {
            return;
        }
        let mut table = self.pools.lock().unwrap_or_else(|e| e.into_inner());
        for &(pool, _, first, count) in resets {
            let Some(entry) = table.get_mut(pool.index(), pool.generation()) else {
                continue;
            };
            let lo = (first as usize).min(entry.slots.len());
            let hi = lo.saturating_add(count as usize).min(entry.slots.len());
            for s in &mut entry.slots[lo..hi] {
                if s.state != QuerySlotState::CbReset(owner) {
                    continue;
                }
                s.state = match submitted {
                    Some((fence, value)) => {
                        s.pending_fences[0] = Some((fence, value));
                        QuerySlotState::Resolved(fence, value)
                    }
                    None => QuerySlotState::UsedInFlight,
                };
            }
        }
    }

    pub fn mark_queries_submitted(
        &self,
        written: &[(QueryPoolHandle, u32)],
        resolved: &[(QueryPoolHandle, u32, u32, u64)],
        submitted: Option<(FenceHandle, u64)>,
    ) {
        if written.is_empty() && resolved.is_empty() {
            return;
        }
        let mut table = self.pools.lock().unwrap_or_else(|e| e.into_inner());
        for &(pool, index) in written {
            let Some(entry) = table.get_mut(pool.index(), pool.generation()) else {
                continue;
            };
            let matched_by_resolve = resolved.iter().any(|&(rp, start, count, seq)| {
                rp == pool
                    && index >= start
                    && index < start.saturating_add(count)
                    && entry
                        .slots
                        .get(index as usize)
                        .is_some_and(|s| s.last_use_seq == seq)
            });
            if !matched_by_resolve {
                entry.use_seq = entry.use_seq.wrapping_add(1);
            }
            let bumped = entry.use_seq;
            if let Some(s) = entry.slots.get_mut(index as usize) {
                s.unsubmitted_uses = s.unsubmitted_uses.saturating_sub(1);
                s.record_submit_fence(&self.device, submitted);
                s.state = QuerySlotState::UsedInFlight;
                if !matched_by_resolve {
                    s.last_use_seq = bumped;
                }
            }
        }
        let mut settled: Vec<QueryPoolHandle> = Vec::new();
        for &(pool, ..) in resolved {
            if settled.contains(&pool) {
                continue;
            }
            settled.push(pool);
            let Some(entry) = table.get_mut(pool.index(), pool.generation()) else {
                continue;
            };
            let len = entry.slots.len();
            let ranges: Vec<(usize, usize, u64)> = resolved
                .iter()
                .filter(|r| r.0 == pool)
                .map(|&(_, start, count, seq)| {
                    let lo = (start as usize).min(len);
                    (lo, lo.saturating_add(count as usize).min(len), seq)
                })
                .collect();
            let bumped = entry.use_seq.wrapping_add(1);
            if settle_resolves(&mut entry.slots, &ranges, submitted, bumped, |s| {
                s.record_submit_fence(&self.device, submitted)
            }) {
                entry.use_seq = bumped;
            }
        }
    }

    pub fn cancel_written(&self, written: &[(QueryPoolHandle, u32)]) {
        if written.is_empty() {
            return;
        }
        let mut table = self.pools.lock().unwrap_or_else(|e| e.into_inner());
        for &(pool, index) in written {
            let Some(entry) = table.get_mut(pool.index(), pool.generation()) else {
                continue;
            };
            if let Some(s) = entry.slots.get_mut(index as usize) {
                s.unsubmitted_uses = s.unsubmitted_uses.saturating_sub(1);
            }
        }
    }

    /// Records a resolve of `start..start + count` (clamped to the pool) and how to perform it.
    pub fn record_resolve(
        &self,
        pool: QueryPoolHandle,
        start: u32,
        count: u32,
    ) -> Option<ResolvePlan> {
        let mut table = self.pools.lock().unwrap_or_else(|e| e.into_inner());
        let entry = table.get_mut(pool.index(), pool.generation())?;
        entry.use_seq = entry.use_seq.wrapping_add(1);
        let seq = entry.use_seq;
        let lo = (start as usize).min(entry.slots.len());
        let hi = lo.saturating_add(count as usize).min(entry.slots.len());
        let (runs, tails) = plan_resolve(&entry.slots, lo, hi);
        for s in &mut entry.slots[lo..hi] {
            s.last_use_seq = seq;
            s.unsubmitted_uses = s.unsubmitted_uses.saturating_add(1);
            s.state = QuerySlotState::UsedInFlight;
        }
        Some(ResolvePlan {
            pool: entry.pool,
            tail_pool: entry.tail_pool,
            seq,
            runs,
            tails,
        })
    }

    pub fn cancel_resolved(&self, resolved: &[(QueryPoolHandle, u32, u32, u64)]) {
        if resolved.is_empty() {
            return;
        }
        let mut table = self.pools.lock().unwrap_or_else(|e| e.into_inner());
        for &(pool, start, count, _) in resolved {
            let Some(entry) = table.get_mut(pool.index(), pool.generation()) else {
                continue;
            };
            let lo = (start as usize).min(entry.slots.len());
            let hi = lo.saturating_add(count as usize).min(entry.slots.len());
            for s in &mut entry.slots[lo..hi] {
                s.unsubmitted_uses = s.unsubmitted_uses.saturating_sub(1);
            }
        }
    }

    /// A resolve on a queue that cannot copy query results: `plan` is read on the host into `dst` once `owner`'s submit has run.
    pub fn queue_host_read(&self, owner: CmdListHandle, plan: &ResolvePlan, start: u32, dst: BufferId, dst_offset: u64) {
        self.host_reads.lock().unwrap_or_else(|e| e.into_inner()).push(HostRead {
            owner,
            pool: plan.pool,
            start,
            runs: plan.runs.clone(),
            dst,
            dst_offset,
            sig: None,
            submitted: false,
        });
    }

    /// `owner`'s recording was submitted behind `sig`: its host reads wait for it (none when the submit cannot be tracked).
    pub fn submit_host_reads(&self, owner: CmdListHandle, sig: Option<(FenceHandle, u64)>) {
        let mut reads = self.host_reads.lock().unwrap_or_else(|e| e.into_inner());
        let before = reads.len();
        reads.retain_mut(|r| {
            if r.owner != owner || r.submitted {
                return true;
            }
            r.sig = sig;
            r.submitted = true;
            sig.is_some()
        });
        if reads.len() != before {
            self.unread.fetch_add((before - reads.len()) as u64, std::sync::atomic::Ordering::Relaxed);
            tracing::warn!(owner = ?owner, "query host reads: a submit with no fence to wait on; its resolves are not read (counted)");
        }
    }

    /// `owner`'s recording was discarded: its host reads never run.
    pub fn cancel_host_reads(&self, owner: CmdListHandle) {
        self.host_reads
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .retain(|r| r.owner != owner || r.submitted);
    }

    /// Reads every host read whose submit has run into its buffer's mapping (`mapped`).
    pub fn drain_host_reads(&self, mapped: impl Fn(BufferId) -> Option<*mut u8>) {
        let ready: Vec<HostRead> = {
            let mut reads = self.host_reads.lock().unwrap_or_else(|e| e.into_inner());
            if reads.is_empty() {
                return;
            }
            let lost = self.device.diag.is_device_lost();
            let (ready, waiting) = std::mem::take(&mut *reads).into_iter().partition(|r: &HostRead| {
                lost || r.sig.is_some_and(|(f, v)| self.device.fence_value_raw(f).is_some_and(|cur| cur >= v))
            });
            *reads = waiting;
            if lost {
                return;
            }
            ready
        };
        for r in ready {
            let Some(base) = mapped(r.dst) else {
                self.unread.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                continue;
            };
            for run in &r.runs {
                let (ResolveRun::Copy(lo, hi) | ResolveRun::Zero(lo, hi)) = *run;
                let at = r.dst_offset + 8 * u64::from(lo - r.start);
                // SAFETY: the resolve's destination range, mapped while the buffer lives; its submit has run.
                let out = unsafe { std::slice::from_raw_parts_mut(base.add(at as usize).cast::<u64>(), (hi - lo) as usize) };
                let read = matches!(run, ResolveRun::Copy(..))
                    && unsafe {
                        self.device.raw.get_query_pool_results(
                            r.pool,
                            lo,
                            out,
                            vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT,
                        )
                    }
                    .is_ok();
                if !read {
                    out.fill(0);
                }
                if !read && matches!(run, ResolveRun::Copy(..)) {
                    self.unread.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                }
            }
        }
    }

    /// Reads `out.len()` timestamps from slot `start` of a [`Self::create_host_read_timestamps`] pool with no command in any list: only once every submit that wrote them has completed, then host-resets them. False, counted unread, when it cannot.
    pub fn read_timestamps(&self, pool: QueryPoolHandle, start: u32, out: &mut [u64]) -> bool {
        if out.is_empty() {
            return true;
        }
        let unread = || {
            self.unread.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            false
        };
        if !self.device.host_query_reset() || self.device.diag.is_device_lost() {
            return unread();
        }
        let mut table = self.pools.lock().unwrap_or_else(|e| e.into_inner());
        let Some(entry) = table.get_mut(pool.index(), pool.generation()) else {
            return unread();
        };
        let (lo, hi) = (start as usize, (start as usize).saturating_add(out.len()));
        if !entry.host_read || hi > entry.slots.len() {
            return unread();
        }
        let reached = |f: FenceHandle, v: u64| self.device.fence_value_raw(f).is_some_and(|cur| cur >= v);
        let Some(plan) = plan_host_read(&entry.slots, lo, hi, reached) else {
            return unread();
        };
        for run in &plan.runs {
            let (ResolveRun::Copy(a, b) | ResolveRun::Zero(a, b)) = *run;
            let dst = &mut out[a as usize - lo..b as usize - lo];
            let read = match run {
                ResolveRun::Zero(..) => {
                    dst.fill(0);
                    true
                }
                // SAFETY: a begun slot is read only once its submits' fences were reached, so its query is available.
                ResolveRun::Copy(..) => unsafe {
                    self.device.raw.get_query_pool_results(entry.pool, a, dst, vk::QueryResultFlags::TYPE_64)
                }
                .is_ok(),
            };
            if !read {
                out.fill(0);
                return unread();
            }
        }
        for &(a, b) in &plan.resets {
            // SAFETY: the plan holds only slots whose submits completed and that no recording holds.
            unsafe { self.device.raw.reset_query_pool(entry.pool, a, b - a) };
            ready_after_host_reset(&mut entry.slots[a as usize..b as usize]);
        }
        true
    }

    fn resolve_calibrated_domain(&self) -> Option<vk::TimeDomainKHR> {
        *self.calibrated_domain.get_or_init(|| {
            let inst = &self.device.instance;
            let domains = if self.device.ext_calibrated_ts.is_some() {
                let loader = ash::ext::calibrated_timestamps::Instance::new(&inst.entry, &inst.instance);
                unsafe { loader.get_physical_device_calibrateable_time_domains(inst.physical_device) }.ok()?
            } else if self.device.ext_calibrated_ts_khr.is_some() {
                let loader = ash::khr::calibrated_timestamps::Instance::new(&inst.entry, &inst.instance);
                unsafe { loader.get_physical_device_calibrateable_time_domains(inst.physical_device) }.ok()?
            } else {
                return None;
            };
            pick_calibrated_host_domain(&domains)
        })
    }

    pub fn queue_clock(&self, queue: QueueKind) -> Option<(u64, u64)> {
        if !self.queue_queries(queue).timestamps {
            return None;
        }
        let period_ns = self.device.caps.timestamp_period_ns;
        if period_ns <= 0.0 || !period_ns.is_finite() {
            return None;
        }
        let hz = (1e9_f64 / period_ns as f64).round().max(1.0) as u64;
        let host_domain = self.resolve_calibrated_domain()?;
        if let Some(ext) = self.device.ext_calibrated_ts.as_ref() {
            let infos = [
                vk::CalibratedTimestampInfoEXT::default().time_domain(vk::TimeDomainEXT::DEVICE),
                vk::CalibratedTimestampInfoEXT::default().time_domain(host_domain),
            ];
            if let Ok((timestamps, _)) = unsafe { ext.get_calibrated_timestamps(&infos) }
                && let Some(&gpu_now) = timestamps.first()
            {
                return Some((gpu_now, hz));
            }
        }
        if let Some(khr) = self.device.ext_calibrated_ts_khr.as_ref() {
            let infos = [
                vk::CalibratedTimestampInfoKHR::default().time_domain(vk::TimeDomainKHR::DEVICE),
                vk::CalibratedTimestampInfoKHR::default().time_domain(host_domain),
            ];
            if let Ok((timestamps, _)) = unsafe { khr.get_calibrated_timestamps(&infos) }
                && let Some(&gpu_now) = timestamps.first()
            {
                return Some((gpu_now, hz));
            }
        }
        None
    }
}

fn pick_calibrated_host_domain(domains: &[vk::TimeDomainKHR]) -> Option<vk::TimeDomainKHR> {
    if !domains.contains(&vk::TimeDomainKHR::DEVICE) {
        return None;
    }
    #[cfg(windows)]
    let preferred = [vk::TimeDomainKHR::QUERY_PERFORMANCE_COUNTER];
    #[cfg(not(windows))]
    let preferred = [
        vk::TimeDomainKHR::CLOCK_MONOTONIC_RAW,
        vk::TimeDomainKHR::CLOCK_MONOTONIC,
    ];
    preferred.into_iter().find(|d| domains.contains(d))
}

impl TimingManager {
    // Idempotent (the pool table is drained); the device must be idle and alive, so it runs before vkDestroyDevice and from Drop.
    pub(crate) fn destroy_vk_children(&self) {
        let entries = {
            let mut table = self.pools.lock().unwrap_or_else(|e| e.into_inner());
            table.drain()
        };
        let Some(_alive) = self.device.try_live_read() else {
            return;
        };
        for entry in entries {
            self.destroy_entry(&entry);
        }
    }
}

impl Drop for TimingManager {
    fn drop(&mut self) {
        self.destroy_vk_children();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const OWNER: CmdListHandle = CmdListHandle::from_parts(7, 1);
    const OTHER: CmdListHandle = CmdListHandle::from_parts(9, 1);

    fn sig(v: u64) -> (FenceHandle, u64) {
        (FenceHandle::from_parts(1, 1), v)
    }

    fn slot(state: QuerySlotState, tail: bool) -> QuerySlot {
        QuerySlot { state, tail, owner: Some(OWNER), ..QuerySlot::FRESH }
    }

    fn used(tail: bool) -> QuerySlot {
        slot(QuerySlotState::UsedInFlight, tail)
    }

    #[test]
    fn unsplit_begun_range_resolves_as_one_waiting_copy() {
        let slots = [used(false); 4];
        let (runs, tails) = plan_resolve(&slots, 0, 4);
        assert_eq!(runs, vec![ResolveRun::Copy(0, 4)]);
        assert!(tails.is_empty(), "no tail sums when no query split");
    }

    #[test]
    fn never_begun_slots_are_zero_filled_and_split_slots_add_their_tails() {
        let slots = [
            used(false),
            slot(QuerySlotState::Ready, false),
            slot(QuerySlotState::Ready, false),
            used(true),
            slot(QuerySlotState::CbReset(OWNER), false),
            used(true),
            used(true),
        ];
        let (runs, tails) = plan_resolve(&slots, 0, slots.len());
        assert_eq!(
            runs,
            vec![
                ResolveRun::Copy(0, 1),
                ResolveRun::Zero(1, 3),
                ResolveRun::Copy(3, 4),
                ResolveRun::Zero(4, 5),
                ResolveRun::Copy(5, 7),
            ]
        );
        assert_eq!(tails, vec![(3, 4), (5, 7)]);
        let (runs, tails) = plan_resolve(&slots, 2, 6);
        assert_eq!(runs, vec![ResolveRun::Zero(2, 3), ResolveRun::Copy(3, 4), ResolveRun::Zero(4, 5), ResolveRun::Copy(5, 6)]);
        assert_eq!(tails, vec![(3, 4), (5, 6)]);
    }

    #[test]
    fn a_stale_tail_flag_on_a_never_begun_slot_adds_nothing() {
        let slots = [slot(QuerySlotState::Ready, true)];
        let (runs, tails) = plan_resolve(&slots, 0, 1);
        assert_eq!(runs, vec![ResolveRun::Zero(0, 1)]);
        assert!(tails.is_empty());
    }

    #[test]
    fn list_start_resets_take_only_the_owners_consumed_pending_slots() {
        let resolved = slot(QuerySlotState::Resolved(sig(5).0, 5), false);
        let mut slots = [
            resolved,
            resolved,
            QuerySlot { owner: Some(OTHER), ..resolved },
            resolved,
            QuerySlot { unsubmitted_uses: 1, ..resolved },
            used(false),
            resolved,
            resolved,
        ];
        let mut indices = vec![7, 0, 1, 2, 3, 4, 5, 6, 1];
        let runs = take_list_start_resets(&mut slots, &mut indices, OWNER, |_| false);
        assert_eq!(runs, vec![(0, 2), (3, 4), (6, 8)]);
        for i in [0, 1, 3, 6, 7] {
            assert_eq!(slots[i].state, QuerySlotState::CbReset(OWNER), "slot {i}");
        }
        assert_eq!(slots[2].state, resolved.state, "another list's slot is left to it");
        assert_eq!(slots[4].state, resolved.state, "a slot a recording still holds is not reset");
        assert_eq!(slots[5].state, QuerySlotState::UsedInFlight, "an unresolved result is not dropped");
    }

    #[test]
    fn host_resettable_slots_are_left_to_the_host_reset() {
        let mut slots = [slot(QuerySlotState::Resolved(sig(5).0, 5), false); 2];
        let runs = take_list_start_resets(&mut slots, &mut vec![0, 1], OWNER, |_| true);
        assert!(runs.is_empty());
        assert!(slots.iter().all(|s| matches!(s.state, QuerySlotState::Resolved(_, _))));
    }

    #[test]
    fn a_slot_reset_at_list_start_begins_in_a_render_pass_without_another_reset() {
        let (fence, value) = sig(5);
        assert_eq!(reset_before_begin(QuerySlotState::CbReset(OWNER), OWNER, false), BeginReset::None);
        assert_eq!(reset_before_begin(QuerySlotState::CbReset(OTHER), OWNER, false), BeginReset::Cmd);
        assert_eq!(reset_before_begin(QuerySlotState::Ready, OWNER, false), BeginReset::None);
        assert_eq!(reset_before_begin(QuerySlotState::Resolved(fence, value), OWNER, true), BeginReset::Host);
        assert_eq!(reset_before_begin(QuerySlotState::Resolved(fence, value), OWNER, false), BeginReset::Cmd);
        assert_eq!(reset_before_begin(QuerySlotState::UsedInFlight, OWNER, true), BeginReset::Cmd);
    }

    #[test]
    fn a_begin_that_needs_a_command_reset_where_none_may_be_recorded_is_refused() {
        let (fence, value) = sig(5);
        let in_flight = QuerySlotState::UsedInFlight;
        assert_eq!(begin_reset(in_flight, OWNER, false, true), Some(BeginReset::Cmd));
        assert_eq!(begin_reset(in_flight, OWNER, false, false), None, "inside a pass or on a transfer-only queue");
        assert_eq!(begin_reset(QuerySlotState::Resolved(fence, value), OWNER, true, false), Some(BeginReset::Host));
        assert_eq!(begin_reset(QuerySlotState::CbReset(OWNER), OWNER, false, false), Some(BeginReset::None));
        assert_eq!(begin_reset(QuerySlotState::Ready, OWNER, false, false), Some(BeginReset::None));
    }

    fn begun_and_resolved(uses: u32, seq: u64) -> QuerySlot {
        QuerySlot { unsubmitted_uses: uses, last_use_seq: seq, ..used(false) }
    }

    #[test]
    fn a_probed_list_resolving_its_timestamps_twice_leaves_every_slot_host_resettable() {
        let sig = sig(5);
        let mut slots = [begun_and_resolved(2, 9); 4];
        slots[3] = begun_and_resolved(1, 9);
        let first = (0, 3, 8);
        let second = (0, 4, 9);
        let used_bump = settle_resolves(&mut slots, &[first, second], Some(sig), 10, |_| {});
        assert!(!used_bump, "every slot's last resolve ran in the tracked submit");
        for (i, s) in slots.iter().enumerate() {
            assert_eq!(s.state, QuerySlotState::Resolved(sig.0, sig.1), "slot {i}");
            assert_eq!(s.unsubmitted_uses, 0, "slot {i}");
        }
        assert_eq!(
            begin_reset(slots[0].state, OTHER, true, false),
            Some(BeginReset::Host),
            "a resolved slot is begun again inside a render pass after its host reset"
        );
    }

    #[test]
    fn an_untracked_submit_leaves_resolved_slots_in_flight_with_a_fresh_use() {
        let mut slots = [begun_and_resolved(1, 9); 2];
        let used_bump = settle_resolves(&mut slots, &[(0, 2, 9)], None, 10, |_| {});
        assert!(used_bump);
        assert!(slots.iter().all(|s| s.state == QuerySlotState::UsedInFlight && s.last_use_seq == 10));
    }

    #[test]
    fn a_slot_begun_again_after_its_resolve_stays_in_flight() {
        let mut slots = [begun_and_resolved(1, 9), begun_and_resolved(2, 11)];
        let used_bump = settle_resolves(&mut slots, &[(0, 2, 9)], Some(sig(5)), 12, |_| {});
        assert!(used_bump);
        assert!(matches!(slots[0].state, QuerySlotState::Resolved(_, _)));
        assert_eq!((slots[1].state, slots[1].last_use_seq), (QuerySlotState::UsedInFlight, 12));
    }

    #[test]
    fn a_refused_slot_resolves_as_zero_without_waiting() {
        let slots = [used(false), QuerySlot { refused: true, ..used(false) }, used(false)];
        let (runs, _) = plan_resolve(&slots, 0, 3);
        assert_eq!(runs, vec![ResolveRun::Copy(0, 1), ResolveRun::Zero(1, 2), ResolveRun::Copy(2, 3)]);
    }

    fn submitted(value: u64) -> QuerySlot {
        QuerySlot { pending_fences: [Some(sig(value)), None, None], ..used(false) }
    }

    fn reached(upto: u64) -> impl Fn(FenceHandle, u64) -> bool {
        move |_, v| v <= upto
    }

    #[test]
    fn a_host_read_waits_for_every_submit_that_wrote_its_slots() {
        let slots = [submitted(5), submitted(6), submitted(5)];
        assert_eq!(plan_host_read(&slots, 0, 3, reached(5)), None, "the second slot's submit has not run");
        let plan = plan_host_read(&slots, 0, 3, reached(6)).expect("all submits ran");
        assert_eq!((plan.runs, plan.resets), (vec![ResolveRun::Copy(0, 3)], vec![(0, 3)]));
        let mut two = submitted(5);
        two.pending_fences[1] = Some((FenceHandle::from_parts(2, 1), 9));
        assert_eq!(plan_host_read(&[two], 0, 1, |f, v| f.index() == 1 && v <= 5), None, "every fence it waits on counts");
    }

    #[test]
    fn a_host_read_never_reads_a_slot_without_a_tracked_completed_submit() {
        let never_submitted = used(false);
        let held = QuerySlot { unsubmitted_uses: 1, ..submitted(1) };
        let untracked = QuerySlot { untracked_pending: true, ..submitted(1) };
        for (what, s) in [("no submit", never_submitted), ("a recording holds it", held), ("untracked submit", untracked)] {
            assert_eq!(plan_host_read(&[s], 0, 1, reached(u64::MAX)), None, "{what}");
        }
    }

    #[test]
    fn a_host_read_zero_fills_unbegun_and_refused_slots_and_resets_only_the_read_ones() {
        let cb_reset = slot(QuerySlotState::CbReset(OWNER), false);
        let refused = QuerySlot { refused: true, ..used(false) };
        let slots = [submitted(5), slot(QuerySlotState::Ready, false), cb_reset, refused, submitted(5)];
        let plan = plan_host_read(&slots, 0, 5, reached(5)).expect("a refused or unbegun slot has nothing to wait for");
        assert_eq!(
            plan.runs,
            vec![ResolveRun::Copy(0, 1), ResolveRun::Zero(1, 4), ResolveRun::Copy(4, 5)]
        );
        assert_eq!(plan.resets, vec![(0, 1), (4, 5)], "a recording's pending reset and an in-flight refused slot stay as they are");
    }

    #[test]
    fn an_empty_or_partial_range_plans_only_its_own_slots() {
        let slots = [used(false), submitted(5), submitted(5), used(false)];
        let plan = plan_host_read(&slots, 1, 3, reached(5)).expect("slots outside the range are not looked at");
        assert_eq!((plan.runs, plan.resets), (vec![ResolveRun::Copy(1, 3)], vec![(1, 3)]));
        let empty = plan_host_read(&slots, 2, 2, |_, _| false).expect("nothing to wait for");
        assert_eq!((empty.runs, empty.resets), (Vec::new(), Vec::new()));
    }

    #[test]
    fn a_host_read_slot_is_written_again_with_no_reset_command() {
        let mut slots = [QuerySlot { tail: true, untracked_pending: false, ..submitted(5) }; 2];
        ready_after_host_reset(&mut slots);
        for s in &slots {
            assert_eq!((s.state, s.pending_fences, s.tail), (QuerySlotState::Ready, [None; 3], false));
            assert_eq!(begin_reset(s.state, OTHER, true, false), Some(BeginReset::None), "begun inside a render pass too");
        }
    }

    #[test]
    fn transfer_only_families_time_stamps_but_record_no_query_commands() {
        let family = |flags, bits| vk::QueueFamilyProperties { queue_flags: flags, timestamp_valid_bits: bits, ..Default::default() };
        assert_eq!(
            QueueQueries::of(&family(vk::QueueFlags::TRANSFER, 64)),
            QueueQueries { timestamps: true, commands: false }
        );
        assert_eq!(
            QueueQueries::of(&family(vk::QueueFlags::TRANSFER | vk::QueueFlags::SPARSE_BINDING, 0)),
            QueueQueries { timestamps: false, commands: false },
            "no valid bits: no copy-queue clock"
        );
        assert_eq!(
            QueueQueries::of(&family(vk::QueueFlags::GRAPHICS | vk::QueueFlags::COMPUTE | vk::QueueFlags::TRANSFER, 64)),
            QueueQueries { timestamps: true, commands: true },
            "a copy queue on a graphics family resets and copies results itself"
        );
        assert_eq!(QueueQueries::of(&family(vk::QueueFlags::COMPUTE, 36)), QueueQueries { timestamps: true, commands: true });
    }

    #[test]
    fn calibrated_host_domain_matches_supported_platform_domains() {
        assert_eq!(pick_calibrated_host_domain(&[]), None);
        assert_eq!(pick_calibrated_host_domain(&[vk::TimeDomainKHR::DEVICE]), None);
        #[cfg(windows)]
        {
            assert_eq!(
                pick_calibrated_host_domain(&[
                    vk::TimeDomainKHR::DEVICE,
                    vk::TimeDomainKHR::CLOCK_MONOTONIC_RAW,
                ]),
                None
            );
            assert_eq!(
                pick_calibrated_host_domain(&[
                    vk::TimeDomainKHR::DEVICE,
                    vk::TimeDomainKHR::QUERY_PERFORMANCE_COUNTER,
                ]),
                Some(vk::TimeDomainKHR::QUERY_PERFORMANCE_COUNTER)
            );
        }
        #[cfg(not(windows))]
        {
            assert_eq!(
                pick_calibrated_host_domain(&[
                    vk::TimeDomainKHR::DEVICE,
                    vk::TimeDomainKHR::QUERY_PERFORMANCE_COUNTER,
                ]),
                None
            );
            assert_eq!(
                pick_calibrated_host_domain(&[
                    vk::TimeDomainKHR::DEVICE,
                    vk::TimeDomainKHR::CLOCK_MONOTONIC,
                    vk::TimeDomainKHR::CLOCK_MONOTONIC_RAW,
                ]),
                Some(vk::TimeDomainKHR::CLOCK_MONOTONIC_RAW)
            );
            assert_eq!(
                pick_calibrated_host_domain(&[
                    vk::TimeDomainKHR::DEVICE,
                    vk::TimeDomainKHR::CLOCK_MONOTONIC,
                ]),
                Some(vk::TimeDomainKHR::CLOCK_MONOTONIC)
            );
        }
    }
}
