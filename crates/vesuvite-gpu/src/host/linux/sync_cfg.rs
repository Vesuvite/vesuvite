#[allow(unused_imports)]
use super::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct SyncConfig {
    pub(super) frame_latency: u32,
    pub(super) sync_backs: bool,
    pub(super) sync_mapped: bool,
}

impl SyncConfig {
    pub(super) fn settles_backs(self) -> bool {
        self.sync_backs
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum SettleMode {
    Async,
    Reaped,
    Inline,
    PerList,
}

pub(super) fn needs_readback_settle(cfg: SyncConfig, has_backs: bool, has_mapped: bool) -> bool {
    (cfg.settles_backs() && has_backs) || (cfg.sync_mapped && has_mapped)
}

pub(super) fn plan_settle(per_list: bool, sync_submit: bool, has_dump: bool, readback: bool) -> SettleMode {
    if per_list {
        SettleMode::PerList
    } else if sync_submit || has_dump {
        SettleMode::Inline
    } else if readback {
        SettleMode::Reaped
    } else {
        SettleMode::Async
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct SyncModes {
    pub(super) backs: bool,
    pub(super) mapped: bool,
}

pub(super) fn parse_sync_modes(raw: Option<&str>, mut on_unknown: impl FnMut(&str)) -> SyncModes {
    let mut modes = SyncModes::default();
    for tok in raw.into_iter().flat_map(|r| r.split(',')).map(str::trim).filter(|s| !s.is_empty()) {
        if tok.eq_ignore_ascii_case("both") {
            modes = SyncModes { backs: true, mapped: true };
        } else if tok.eq_ignore_ascii_case("backs") {
            modes.backs = true;
        } else if tok.eq_ignore_ascii_case("mapped") {
            modes.mapped = true;
        } else {
            on_unknown(tok);
        }
    }
    modes
}

#[cfg(feature = "diagnostics")]
fn warn_ignored_sync_token(tok: &str) {
    tracing::warn!(token = tok, "host: VSV_SYNC_MODE token is retired or unknown and is ignored");
}

#[cfg(feature = "diagnostics")]
fn build_sync_modes(raw: Option<&str>) -> SyncModes {
    parse_sync_modes(raw, warn_ignored_sync_token)
}

#[cfg(not(feature = "diagnostics"))]
fn build_sync_modes(raw: Option<&str>) -> SyncModes {
    if raw.is_some_and(|r| !r.trim().is_empty()) {
        tracing::warn!("host: VSV_SYNC_MODE needs the diagnostics feature and is ignored");
    }
    SyncModes::default()
}

pub(super) fn resolve_sync_config(
    frame_latency_env: Option<&str>,
    sync_mode_env: Option<&str>,
    slot_count: u32,
    capture_world: bool,
    sync_submit: bool,
) -> SyncConfig {
    let modes = build_sync_modes(sync_mode_env);
    let serial = capture_world || sync_submit;
    if !serial && vesuvite_gpu_abi::explicit_frame_latency(frame_latency_env) == Some(0) {
        tracing::warn!("host: VSV_FRAME_LATENCY=0 only applies under VSV_CAPTURE_WORLD or VSV_SYNC_SUBMIT=1 and is ignored");
    }
    let frame_latency = vesuvite_gpu_abi::resolve_frame_latency(frame_latency_env, serial).min(slot_count.saturating_sub(1));
    SyncConfig { frame_latency, sync_backs: modes.backs, sync_mapped: modes.mapped }
}

/// Where a submission's uploads (pieces, small sends, heap feeds) are recorded: folded into its graphics side list, or on the copy queue behind semaphores both ways.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum CopyMode {
    Fold,
    Dma,
}

/// `VSV_LINUX_COPY=fold|dma`; anything else is the default, fold.
pub(super) fn parse_copy_mode(raw: Option<&str>) -> CopyMode {
    match raw.map(str::trim) {
        Some(v) if v.eq_ignore_ascii_case("dma") => CopyMode::Dma,
        _ => CopyMode::Fold,
    }
}

pub(crate) fn copy_fold() -> CopyMode {
    static MODE: OnceLock<CopyMode> = OnceLock::new();
    *MODE.get_or_init(|| {
        let mode = parse_copy_mode(std::env::var("VSV_LINUX_COPY").ok().as_deref());
        tracing::info!(?mode, "host: Linux submission uploads (VSV_LINUX_COPY=fold|dma)");
        mode
    })
}

pub(super) fn sync_submit_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(vesuvite_gpu_abi::sync_submit_requested)
}

pub(super) fn capture_world_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(vesuvite_gpu_abi::capture_world_requested)
}

pub(super) fn frame_latency_env() -> Option<&'static str> {
    static VAL: OnceLock<Option<String>> = OnceLock::new();
    VAL.get_or_init(|| std::env::var("VSV_FRAME_LATENCY").ok()).as_deref()
}

pub(super) fn sync_mode() -> &'static str {
    static MODE: OnceLock<String> = OnceLock::new();
    MODE.get_or_init(|| std::env::var("VSV_SYNC_MODE").unwrap_or_default())
}

pub(crate) fn late() -> bool {
    !sync_submit_on()
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum FenceSettleTarget {
    None,
    WaitReaped(u64),
    WaitReaping,
}

pub(super) fn find_fence_settle_target(
    q: &InFlightQueue,
    fence: usize,
    value: u64,
    fence_addr: usize,
) -> FenceSettleTarget {
    let mut write_fence = 0u64;
    for entry in &q.entries {
        if entry.signals.iter().any(|&(f, v)| f == fence && v >= value) {
            return FenceSettleTarget::WaitReaped(entry.fence_val);
        }
        if fence_addr != 0
            && entry.writes.iter().any(|&(at, _, n)| at < fence_addr.saturating_add(8) && fence_addr < at.saturating_add(n))
        {
            write_fence = write_fence.max(entry.fence_val);
        }
    }
    if q.reaping {
        FenceSettleTarget::WaitReaping
    } else if write_fence > 0 {
        FenceSettleTarget::WaitReaped(write_fence)
    } else {
        FenceSettleTarget::None
    }
}

pub(super) fn fence_after_in_queue(q: &InFlightQueue, fence: usize, value: u64) -> [u64; 2] {
    match find_fence_settle_target(q, fence, value, 0) {
        FenceSettleTarget::WaitReaped(v) => [v, 0],
        FenceSettleTarget::None | FenceSettleTarget::WaitReaping => [0; 2],
    }
}

pub(crate) fn fence_after(fence: usize, value: u64) -> [u64; 2] {
    let Some(h) = host() else {
        return [0; 2];
    };
    let q = h.in_flight.lock().unwrap_or_else(|e| e.into_inner());
    fence_after_in_queue(&q, fence, value)
}

pub(crate) fn value_force_after() -> [u64; 2] {
    host().map_or([0; 2], |h| [h.fence_value.load(Ordering::Acquire), 0])
}

pub(crate) fn reap_completed() {
    if let Some(h) = host() {
        h.reap_in_flight();
    }
}

pub(crate) fn settle_for_fence_value(fence: usize, value: u64, fence_addr: usize) {
    let Some(h) = host() else {
        return;
    };
    for _ in 0..4 {
        if crate::fence::value(fence as crate::object::This) >= value {
            return;
        }
        let target = {
            let q = h.in_flight.lock().unwrap_or_else(|e| e.into_inner());
            find_fence_settle_target(&q, fence, value, fence_addr)
        };
        match target {
            FenceSettleTarget::None => return,
            FenceSettleTarget::WaitReaped(v) => {
                h.wait_reaped(v);
                return;
            }
            FenceSettleTarget::WaitReaping => drop(h.reap_lock.lock().unwrap_or_else(|e| e.into_inner())),
        }
    }
}

pub(crate) fn settle_for_suspend() {
    if let Some(h) = host() {
        h.wait_idle();
    }
}

#[cfg(test)]
pub(crate) fn set_line_landing(_landing: bool) {}

pub(crate) fn late_signal(fence: usize, value: u64) -> bool {
    if !late() {
        return false;
    }
    let Some(h) = host() else {
        return false;
    };
    let mut q = h.in_flight.lock().unwrap_or_else(|e| e.into_inner());
    let routed = route_late_signal(&mut q, fence, value);
    if routed {
        PROF_LATE_SIGNALS.fetch_add(1, Ordering::Relaxed);
    }
    routed
}

pub(super) fn route_late_signal(q: &mut InFlightQueue, fence: usize, value: u64) -> bool {
    if let Some(last) = q.entries.back_mut() {
        last.signals.push((fence, value));
        true
    } else if q.reaping {
        q.reaping_signals.push((fence, value));
        true
    } else {
        false
    }
}

static LATE_MET_EXACT: AtomicU64 = AtomicU64::new(0);

pub(crate) fn take_late_met_exact() -> u64 {
    LATE_MET_EXACT.swap(0, Ordering::Relaxed)
}

fn overlaps(at: usize, n: usize, address: usize, end: usize) -> bool {
    at < end && address < at.saturating_add(n)
}

fn exact_value(what: crate::queue::Written, at: usize, n: usize, address: usize, bytes: usize) -> Option<u64> {
    match what {
        crate::queue::Written::Value(v) if at == address && n >= bytes => Some(v),
        _ => None,
    }
}

pub(super) fn match_exact_in_flight(q: &InFlightQueue, wait: &crate::list::ValueWait) -> Option<[u64; 2]> {
    let (address, bytes) = wait.place();
    match_exact_in_flight_at(q, address, bytes, |v| wait.holds_for(v))
}

pub(super) fn match_exact_in_flight_at(
    q: &InFlightQueue,
    address: usize,
    bytes: usize,
    holds_for: impl Fn(u64) -> bool,
) -> Option<[u64; 2]> {
    let holds = |&(at, what, n): &(usize, crate::queue::Written, usize)| {
        exact_value(what, at, n, address, bytes).is_some_and(&holds_for)
    };
    if q.reaping_writes.iter().any(holds) {
        return Some([0; 2]);
    }
    let entry = q.entries.iter().find(|entry| entry.writes.iter().any(holds))?;
    LATE_MET_EXACT.fetch_add(1, Ordering::Relaxed);
    Some([entry.fence_val, 0])
}

/// Whether a flight in the air, or the landing being reaped, may store into `[address, end)` a value not known now.
pub(super) fn written_in_flight(q: &InFlightQueue, address: usize, bytes: usize) -> bool {
    let end = address.saturating_add(bytes);
    let unsure = |&(at, what, n): &(usize, crate::queue::Written, usize)| {
        overlaps(at, n, address, end) && exact_value(what, at, n, address, bytes).is_none()
    };
    q.reaping
        || q.entries.iter().any(|entry| {
            entry.writes.iter().any(unsure)
                || entry.gpu_writes.iter().any(|&(_, a, len)| overlaps(a, len, address, end))
                || entry.backs.iter().any(|&(_, dst, rows)| {
                    let (lo, hi) = rows.title_range(dst);
                    overlaps(lo, hi - lo, address, end)
                })
        })
}

/// A value wait not met in memory now, as the flights in the air tell without waiting for the card: met behind the flight whose write meets it, pending a landing that may store it, or unmet.
pub(crate) fn late_value(wait: &crate::list::ValueWait) -> crate::queue::ValueGate {
    use crate::queue::ValueGate;
    let Some(h) = host() else {
        return ValueGate::Unmet;
    };
    let q = h.in_flight.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(after) = match_exact_in_flight(&q, wait) {
        return ValueGate::Met(crate::queues::QueueEdges::of_host_queues(after, crate::queues::mode()));
    }
    let (address, bytes) = wait.place();
    if written_in_flight(&q, address, bytes) { ValueGate::Pending } else { ValueGate::Unmet }
}

pub(crate) fn copy_line(_frames: f64) {}

pub(crate) fn watch_shown(_object: usize, _shape: String) {}

fn try_copy_mapped(dst: *mut u8, src: *const u8, len: usize) -> bool {
    if len == 0 {
        return true;
    }
    if (dst as usize) < 0x10000 || (src as usize) < 0x10000 {
        return false;
    }
    crate::safecopy::copy_known(src, dst, len)
}

/// Copies `len` bytes and says whether they all landed; a read out of title memory goes through `titleread`, which counts a refusal on X1.
pub(crate) fn copy_mapped(dst: *mut u8, src: *const u8, len: usize, title_dst: bool) -> bool {
    let copied = if title_dst || len == 0 {
        try_copy_mapped(dst, src, len)
    } else if (dst as usize) < 0x10000 {
        false
    } else {
        // SAFETY: the caller owns `len` writable bytes at `dst`, which is not title memory and does not overlap `src`.
        let into = unsafe { std::slice::from_raw_parts_mut(dst, len) };
        matches!(crate::titleread::read_resident(src as usize, into, crate::titleread::Site::FillTable), crate::titleread::Readout::Read)
    };
    if !copied {
        tracing::debug!(src = src as usize, dst = dst as usize, len, title_dst, "copy_mapped: not copied");
    }
    copied
}

static LANDING_FAULTS: AtomicU64 = AtomicU64::new(0);

pub(crate) fn landing_faults() -> u64 {
    LANDING_FAULTS.load(Ordering::Relaxed)
}

pub(super) fn note_landing_fault(dst: usize, src: usize, len: usize) {
    let total = LANDING_FAULTS.fetch_add(1, Ordering::Relaxed) + 1;
    if total.is_power_of_two() {
        tracing::error!(total, dst, src, len, "host: a readback landing into title memory faulted and is partial");
    }
}

pub(crate) fn write_mapped(dst: *mut u8, src: *const u8, len: usize) {
    if !try_copy_mapped(dst, src, len) {
        note_landing_fault(dst as usize, src as usize, len);
    }
}

pub(crate) fn read_into(src: *const u8, dst: &mut [u8]) -> bool {
    if dst.is_empty() {
        return true;
    }
    if (src as usize) < 0x10000 {
        return false;
    }
    if let Some(read) = crate::areas::read(src as usize, dst) {
        return read;
    }
    crate::safecopy::copy_known(src, dst.as_mut_ptr(), dst.len())
}

pub(crate) fn read_title(src: *const u8, dst: &mut [u8]) -> bool {
    read_into(src, dst)
}

#[cfg(test)]
mod fill_read_tests {
    use super::copy_mapped;

    fn unreadable_fill_table() -> u64 {
        vesuvite_core::faults::snapshot().iter().filter(|r| (r.subsystem, r.name) == ("gpu.upload", "unreadable_fill_table")).map(|r| r.count).sum()
    }

    #[test]
    fn fill_from_unreadable_source_is_x1_fault() {
        let mut dst = [0xA5u8; 8];
        let before = unreadable_fill_table();
        assert!(!copy_mapped(dst.as_mut_ptr(), 0x100 as *const u8, 8, false));
        assert_eq!(dst, [0xA5; 8], "a failed read leaves the scratch as it was");
        assert!(unreadable_fill_table() > before, "the refused read is counted on X1");
        assert!(!copy_mapped(0x100 as *mut u8, dst.as_ptr(), 8, true), "a write into unmapped title memory reports failure");
        let src = [7u8; 8];
        assert!(copy_mapped(dst.as_mut_ptr(), src.as_ptr(), 8, false));
        assert_eq!(dst, src);
    }
}

#[cfg(test)]
mod copy_mode_tests {
    use super::{CopyMode, parse_copy_mode};

    #[test]
    fn copy_mode_defaults_to_fold_and_dma_is_asked_for() {
        assert_eq!(parse_copy_mode(None), CopyMode::Fold);
        assert_eq!(parse_copy_mode(Some("fold")), CopyMode::Fold);
        assert_eq!(parse_copy_mode(Some(" DMA ")), CopyMode::Dma);
        assert_eq!(parse_copy_mode(Some("bogus")), CopyMode::Fold);
    }
}

#[cfg(test)]
mod late_value_tests {
    use super::{InFlightQueue, InFlightSubmit, written_in_flight};
    use crate::queue::Written;

    fn writing(fence_val: u64, at: usize, what: Written) -> InFlightSubmit {
        InFlightSubmit { fence_val, writes: vec![(at, what, 8)], ..InFlightSubmit::default() }
    }

    #[test]
    fn a_value_a_flight_may_store_is_pending_never_waited_for() {
        let idle = InFlightQueue::default();
        assert!(!written_in_flight(&idle, 0x1000, 8), "nothing in the air: unmet");
        let unsure = InFlightQueue { entries: vec![writing(5, 0x1000, Written::GpuTimestamp)].into(), ..InFlightQueue::default() };
        assert!(written_in_flight(&unsure, 0x1004, 4), "a landing may store it");
        assert!(!written_in_flight(&unsure, 0x1008, 8), "beside the write");
        let exact = InFlightQueue { entries: vec![writing(5, 0x1000, Written::Value(3))].into(), ..InFlightQueue::default() };
        assert!(!written_in_flight(&exact, 0x1000, 8), "a known value is matched, not pending");
        let reaping = InFlightQueue { reaping: true, ..InFlightQueue::default() };
        assert!(written_in_flight(&reaping, 0x1000, 8), "a reap under way may store it");
    }
}
