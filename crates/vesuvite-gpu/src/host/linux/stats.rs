#[allow(unused_imports)]
use super::*;

pub(super) static COPY_BYTES: AtomicU64 = AtomicU64::new(0);
pub(super) static PROF_EXEC_PREP_NS: AtomicU64 = AtomicU64::new(0);
pub(super) static PROF_EXEC_SUBMIT_NS: AtomicU64 = AtomicU64::new(0);
pub(super) static PROF_SUBMIT_CPU_NS: AtomicU64 = AtomicU64::new(0);
pub(super) static PROF_WAIT_SYNC_NS: AtomicU64 = AtomicU64::new(0);
pub(super) static PROF_SYNC_BACKS: AtomicU64 = AtomicU64::new(0);
pub(super) static PROF_SYNC_MAPPED: AtomicU64 = AtomicU64::new(0);
pub(super) static PROF_SYNC_CAP: AtomicU64 = AtomicU64::new(0);
pub(super) static PROF_SYNC_OTHER: AtomicU64 = AtomicU64::new(0);
pub(super) static PROF_WAIT_LATE_MET_NS: AtomicU64 = AtomicU64::new(0);
pub(super) static PROF_WAIT_RESET_NS: AtomicU64 = AtomicU64::new(0);
pub(super) static PROF_WAIT_IDLE_NS: AtomicU64 = AtomicU64::new(0);
pub(super) static PROF_WAIT_IDLE_CNT: AtomicU64 = AtomicU64::new(0);
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct PresentWaitSample {
    pub(super) slot_ns: u64,
    pub(super) lat_ns: u64,
    pub(super) cap_ns: u64,
}

impl PresentWaitSample {
    pub(super) const ZERO: Self = Self { slot_ns: 0, lat_ns: 0, cap_ns: 0 };

    pub(super) const fn total_ns(self) -> u64 {
        self.slot_ns.saturating_add(self.lat_ns).saturating_add(self.cap_ns)
    }

    pub(super) const fn saturating_add(self, rhs: Self) -> Self {
        Self {
            slot_ns: self.slot_ns.saturating_add(rhs.slot_ns),
            lat_ns: self.lat_ns.saturating_add(rhs.lat_ns),
            cap_ns: self.cap_ns.saturating_add(rhs.cap_ns),
        }
    }
}

pub(super) struct PresentWaitCounters {
    slot_ns: AtomicU64,
    lat_ns: AtomicU64,
    cap_ns: AtomicU64,
}

impl PresentWaitCounters {
    pub(super) const fn new() -> Self {
        Self {
            slot_ns: AtomicU64::new(0),
            lat_ns: AtomicU64::new(0),
            cap_ns: AtomicU64::new(0),
        }
    }

    pub(super) fn add_slot(&self, ns: u64) {
        self.slot_ns.fetch_add(ns, Ordering::Relaxed);
    }

    pub(super) fn add_lat(&self, ns: u64) {
        self.lat_ns.fetch_add(ns, Ordering::Relaxed);
    }

    pub(super) fn add_cap(&self, ns: u64) {
        self.cap_ns.fetch_add(ns, Ordering::Relaxed);
    }

    pub(super) fn take(&self) -> PresentWaitSample {
        PresentWaitSample {
            slot_ns: self.slot_ns.swap(0, Ordering::Relaxed),
            lat_ns: self.lat_ns.swap(0, Ordering::Relaxed),
            cap_ns: self.cap_ns.swap(0, Ordering::Relaxed),
        }
    }
}

pub(super) static PROF_PRESENT_WAIT: PresentWaitCounters = PresentWaitCounters::new();
pub(super) static PROF_WAIT_REAP_NS: AtomicU64 = AtomicU64::new(0);
pub(super) static PROF_EXEC_CALLS: AtomicU64 = AtomicU64::new(0);
pub(super) static PROF_WAIT_HAZARD_NS: AtomicU64 = AtomicU64::new(0);
pub(super) static PROF_HAZARD_CNT: AtomicU64 = AtomicU64::new(0);
pub(super) static PROF_EXEC_LOCK_WAIT_NS: AtomicU64 = AtomicU64::new(0);
pub(super) static HAZARD_UNATTRIBUTED: AtomicU64 = AtomicU64::new(0);
pub(super) static PROF_LATE_SIGNALS: AtomicU64 = AtomicU64::new(0);
pub(super) static COPY_STAT_COPY_SEND_BYTES: AtomicU64 = AtomicU64::new(0);
pub(super) static COPY_STAT_COPY_SEND_CNT: AtomicU64 = AtomicU64::new(0);
pub(super) static COPY_STAT_SMALL_SEND_BYTES: AtomicU64 = AtomicU64::new(0);
pub(super) static COPY_STAT_SMALL_SEND_CNT: AtomicU64 = AtomicU64::new(0);
pub(super) static COPY_STAT_CARD_SYNC_BYTES: AtomicU64 = AtomicU64::new(0);
pub(super) static COPY_STAT_CARD_SYNC_CNT: AtomicU64 = AtomicU64::new(0);
pub(super) static COPY_STAT_CARD_FETCH_BYTES: AtomicU64 = AtomicU64::new(0);
pub(super) static COPY_STAT_CARD_FETCH_CNT: AtomicU64 = AtomicU64::new(0);
pub(super) static COPY_STAT_READBACK_BYTES: AtomicU64 = AtomicU64::new(0);
pub(super) static COPY_STAT_READBACK_CNT: AtomicU64 = AtomicU64::new(0);
pub(super) static COPY_STAT_DEDUPED: AtomicU64 = AtomicU64::new(0);
pub(super) static COPY_STAT_COALESCED: AtomicU64 = AtomicU64::new(0);
pub(super) static COPY_STAT_WAW_BARRIERS: AtomicU64 = AtomicU64::new(0);
/// Title lists submitted again with no reset since the last report: all, those with a pipeline sync, those whose first submission did work.
pub(super) static REPEATS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
static WORKED_REPEATS_SEEN: AtomicU64 = AtomicU64::new(0);

/// A title list went to host queue `queue` again with no reset; a worked one's first-submission work is not run again.
pub(super) fn note_repeat(queue: usize, syncs: bool, worked: bool) {
    crate::queues::repeated(queue, syncs, worked);
    for (counter, on) in REPEATS.iter().zip([true, syncs, worked]) {
        if on {
            counter.fetch_add(1, Ordering::Relaxed);
        }
    }
    if worked && WORKED_REPEATS_SEEN.fetch_add(1, Ordering::Relaxed) == 0 {
        tracing::warn!(
            queue,
            syncs,
            "host: worked_repeats > 0: a title list submitted again with no reset did work at its first submission; \
             only its pipeline sync runs again (re-running the recording needs set0 re-pinning)"
        );
    }
}

fn repeat_line(frames: f64) {
    let [again, syncs, worked] = REPEATS.each_ref().map(|c| c.swap(0, Ordering::Relaxed));
    if again == 0 {
        return;
    }
    let line = format!(
        "repeats: title_repeats={again} sync_repeats={syncs} worked_repeats={worked} per_frame={:.2} worked_total={}",
        again as f64 / frames,
        WORKED_REPEATS_SEEN.load(Ordering::Relaxed),
    );
    if worked > 0 || vk_stats_log_enabled() {
        tracing::info!("{line}");
    } else {
        tracing::debug!("{line}");
    }
}

const VK_STATS_INIT_BIT: u8 = 1 << 0;
const VK_STATS_LOG_BIT: u8 = 1 << 1;
const VK_STATS_CAPTURE_BIT: u8 = 1 << 2;
static VK_STATS_FLAGS: AtomicU8 = AtomicU8::new(0);

fn parse_vk_stats_env() -> bool {
    std::env::var("VSV_VK_STATS").ok().is_some_and(|v| {
        let t = v.trim();
        t == "1" || t.eq_ignore_ascii_case("true")
    })
}

#[cold]
fn init_vk_stats_flags() -> u8 {
    let bits = VK_STATS_INIT_BIT | if parse_vk_stats_env() { VK_STATS_LOG_BIT } else { 0 };
    VK_STATS_FLAGS.fetch_or(bits, Ordering::Release) | bits
}

#[inline]
fn vk_stats_flags() -> u8 {
    let flags = VK_STATS_FLAGS.load(Ordering::Relaxed);
    if flags & VK_STATS_INIT_BIT != 0 {
        flags
    } else {
        init_vk_stats_flags()
    }
}

#[inline]
pub(super) fn vk_stats_log_enabled() -> bool {
    vk_stats_flags() & VK_STATS_LOG_BIT != 0
}

#[inline]
pub(crate) fn vk_stats_on() -> bool {
    vk_stats_flags() & (VK_STATS_LOG_BIT | VK_STATS_CAPTURE_BIT) != 0
}

static HEADER_ENRICHED_SESSION: AtomicU64 = AtomicU64::new(0);
static STATS_CAPTURE_ACTIVE_ID: AtomicU64 = AtomicU64::new(0);

/// Per-session transfer baseline and carried totals across log swaps; components are independent atomics so deltas are componentwise monotonic without count/byte pairing.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct TransferWindow {
    base: [u64; 4],
    carried: [u64; 4],
}

impl TransferWindow {
    fn new(raw: [u64; 4]) -> Self {
        Self { base: raw, carried: [0; 4] }
    }

    fn current(&self, raw: [u64; 4]) -> [u64; 4] {
        [
            self.carried[0].saturating_add(raw[0].saturating_sub(self.base[0])),
            self.carried[1].saturating_add(raw[1].saturating_sub(self.base[1])),
            self.carried[2].saturating_add(raw[2].saturating_sub(self.base[2])),
            self.carried[3].saturating_add(raw[3].saturating_sub(self.base[3])),
        ]
    }

    fn apply_log_swap(&mut self, swapped: [u64; 4]) {
        self.carried = self.current(swapped);
        self.base = [0; 4];
    }
}

struct VeprofStatsSession {
    id: u64,
    header: vesuvite_perf_format::v1::RunHeader,
    header_rev: u64,
    sent_rev: u64,
    accepting_samples: bool,
    metadata_warned: bool,
    transfers: TransferWindow,
}

impl VeprofStatsSession {
    fn has_pending_header(&self) -> bool {
        self.header_rev > self.sent_rev
    }
}

static VEPROF_STATS: Mutex<Option<VeprofStatsSession>> = Mutex::new(None);

fn read_raw_transfer_counters() -> [u64; 4] {
    [
        COPY_STAT_SMALL_SEND_CNT.load(Ordering::Relaxed),
        COPY_STAT_SMALL_SEND_BYTES.load(Ordering::Relaxed),
        COPY_STAT_READBACK_CNT.load(Ordering::Relaxed),
        COPY_STAT_READBACK_BYTES.load(Ordering::Relaxed),
    ]
}

fn swap_raw_transfer_counters() -> [u64; 4] {
    [
        COPY_STAT_SMALL_SEND_CNT.swap(0, Ordering::Relaxed),
        COPY_STAT_SMALL_SEND_BYTES.swap(0, Ordering::Relaxed),
        COPY_STAT_READBACK_CNT.swap(0, Ordering::Relaxed),
        COPY_STAT_READBACK_BYTES.swap(0, Ordering::Relaxed),
    ]
}

fn header_identity_complete(header: &vesuvite_perf_format::v1::RunHeader) -> bool {
    !header.gpu_name.is_empty() && !header.driver_version.is_empty() && !header.vulkan_version.is_empty()
}

fn missing_identity_fields(header: &vesuvite_perf_format::v1::RunHeader) -> Vec<&'static str> {
    let mut missing = Vec::new();
    if header.gpu_name.is_empty() {
        missing.push("gpu_name");
    }
    if header.driver_version.is_empty() {
        missing.push("driver_version");
    }
    if header.vulkan_version.is_empty() {
        missing.push("vulkan_version");
    }
    missing
}

fn merge_identity(
    header: &mut vesuvite_perf_format::v1::RunHeader,
    vk: &crate::cardzones::VkSubsystemTelemetry,
) -> bool {
    let mut changed = false;
    if !vk.gpu_name.is_empty() && header.gpu_name != vk.gpu_name {
        header.gpu_name.clone_from(&vk.gpu_name);
        changed = true;
    }
    if !vk.driver_version.is_empty() && header.driver_version != vk.driver_version {
        header.driver_version.clone_from(&vk.driver_version);
        changed = true;
    }
    if !vk.vulkan_version.is_empty() && header.vulkan_version != vk.vulkan_version {
        header.vulkan_version.clone_from(&vk.vulkan_version);
        changed = true;
    }
    changed
}

fn is_accepting_samples(id: u64) -> bool {
    if id == 0 || STATS_CAPTURE_ACTIVE_ID.load(Ordering::Acquire) != id {
        return false;
    }
    let guard = VEPROF_STATS.lock().unwrap_or_else(|e| e.into_inner());
    guard.as_ref().is_some_and(|s| s.id == id && s.accepting_samples)
}

fn publish_pending_header_locked(
    session: &mut VeprofStatsSession,
    allow_frozen: bool,
    mut publish: impl FnMut(u64, vesuvite_perf_format::v1::RunHeader) -> vesuvite_perf_format::recorder::Publish,
) -> Option<vesuvite_perf_format::recorder::Publish> {
    use vesuvite_perf_format::recorder::Publish;
    if !allow_frozen && !session.accepting_samples {
        return None;
    }
    if !session.has_pending_header() {
        return None;
    }
    let outcome = publish(session.id, session.header.clone());
    if outcome == Publish::Accepted {
        session.sent_rev = session.header_rev;
        if header_identity_complete(&session.header) {
            HEADER_ENRICHED_SESSION.store(session.id, Ordering::Release);
        }
    }
    Some(outcome)
}

pub(crate) fn prepare_veprof_stats(id: u64, header: vesuvite_perf_format::v1::RunHeader) {
    if id == 0 {
        return;
    }
    let _ = vk_stats_flags();
    let mut guard = VEPROF_STATS.lock().unwrap_or_else(|e| e.into_inner());
    let raw = read_raw_transfer_counters();
    let enriched = if header_identity_complete(&header) { id } else { 0 };
    *guard = Some(VeprofStatsSession {
        id,
        header,
        header_rev: 0,
        sent_rev: 0,
        accepting_samples: true,
        metadata_warned: false,
        transfers: TransferWindow::new(raw),
    });
    HEADER_ENRICHED_SESSION.store(enriched, Ordering::Release);
    STATS_CAPTURE_ACTIVE_ID.store(0, Ordering::Release);
    VK_STATS_FLAGS.fetch_and(!VK_STATS_CAPTURE_BIT, Ordering::Release);
}

#[inline]
pub(crate) fn is_veprof_stats_active(id: u64) -> bool {
    id != 0 && STATS_CAPTURE_ACTIVE_ID.load(Ordering::Acquire) == id
}

pub(crate) fn activate_veprof_stats(id: u64) {
    if id == 0 {
        return;
    }
    let mut guard = VEPROF_STATS.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(session) = guard.as_mut()
        && session.id == id
        && session.accepting_samples
    {
        VK_STATS_FLAGS.fetch_or(VK_STATS_CAPTURE_BIT, Ordering::Release);
        session.transfers = TransferWindow::new(read_raw_transfer_counters());
        STATS_CAPTURE_ACTIVE_ID.store(id, Ordering::Release);
    }
}

pub(crate) fn begin_veprof_stats(id: u64, header: vesuvite_perf_format::v1::RunHeader) {
    prepare_veprof_stats(id, header);
    activate_veprof_stats(id);
}

pub(crate) fn freeze_veprof_stats(id: u64) {
    if id == 0 {
        return;
    }
    let mut guard = VEPROF_STATS.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(session) = guard.as_mut()
        && session.id == id
    {
        session.accepting_samples = false;
        let _ = STATS_CAPTURE_ACTIVE_ID.compare_exchange(id, 0, Ordering::Release, Ordering::Relaxed);
        VK_STATS_FLAGS.fetch_and(!VK_STATS_CAPTURE_BIT, Ordering::Release);
    }
}

pub(crate) fn end_veprof_stats(id: u64) {
    if id == 0 {
        return;
    }
    let mut guard = VEPROF_STATS.lock().unwrap_or_else(|e| e.into_inner());
    if guard.as_ref().is_some_and(|s| s.id == id) {
        *guard = None;
        let _ = STATS_CAPTURE_ACTIVE_ID.compare_exchange(id, 0, Ordering::Release, Ordering::Relaxed);
        VK_STATS_FLAGS.fetch_and(!VK_STATS_CAPTURE_BIT, Ordering::Release);
        let _ = HEADER_ENRICHED_SESSION.compare_exchange(id, 0, Ordering::Release, Ordering::Relaxed);
    }
}

#[inline]
pub(crate) fn is_header_enriched(id: u64) -> bool {
    id != 0 && HEADER_ENRICHED_SESSION.load(Ordering::Acquire) == id
}

fn enrich_before_drain_with(
    id: u64,
    allow_fresh_poll: bool,
    mut poll_telemetry: impl FnMut(u64) -> Option<crate::cardzones::VkSubsystemTelemetry>,
    publish: impl FnMut(u64, vesuvite_perf_format::v1::RunHeader) -> vesuvite_perf_format::recorder::Publish,
) -> bool {
    use vesuvite_perf_format::recorder::Publish;
    if id == 0 {
        return false;
    }
    let complete_before = {
        let guard = VEPROF_STATS.lock().unwrap_or_else(|e| e.into_inner());
        let Some(session) = guard.as_ref() else {
            return false;
        };
        if session.id != id {
            return false;
        }
        header_identity_complete(&session.header)
    };
    let polled = if allow_fresh_poll && !complete_before {
        poll_telemetry(id)
    } else {
        None
    };
    let (result, warn_info) = {
        let mut guard = VEPROF_STATS.lock().unwrap_or_else(|e| e.into_inner());
        let Some(session) = guard.as_mut() else {
            return false;
        };
        if session.id != id {
            return false;
        }
        if let Some(vk) = polled.as_ref()
            && !header_identity_complete(&session.header)
            && merge_identity(&mut session.header, vk)
        {
            session.header_rev = session.header_rev.saturating_add(1);
        }
        let outcome = publish_pending_header_locked(session, true, publish);
        let missing = missing_identity_fields(&session.header);
        if missing.is_empty() {
            let delivered_or_retained =
                !session.has_pending_header() || matches!(outcome, Some(Publish::Accepted | Publish::Full));
            let warn = if !delivered_or_retained && !session.metadata_warned {
                session.metadata_warned = true;
                let reason = match outcome {
                    Some(Publish::Failed) => "recorder writer disconnected before header update",
                    Some(Publish::Stale) => "recorder session no longer active for header update",
                    _ => "pending header update was not accepted",
                };
                Some((String::new(), reason))
            } else {
                None
            };
            (delivered_or_retained, warn)
        } else {
            let warn = if !session.metadata_warned {
                session.metadata_warned = true;
                let reason = if !allow_fresh_poll {
                    "runtime telemetry unavailable"
                } else if polled.is_none() {
                    "telemetry provider returned no verified identity"
                } else {
                    "verified runtime telemetry missing identity fields"
                };
                Some((missing.join(", "), reason))
            } else {
                None
            };
            (false, warn)
        }
    };
    if let Some((missing, reason)) = warn_info {
        if missing.is_empty() {
            tracing::warn!(session_id = id, reason, "veprof: header update not delivered before drain");
        } else {
            tracing::warn!(session_id = id, missing = %missing, reason, "veprof: capture header metadata incomplete before drain");
        }
    }
    result
}

pub(crate) fn enrich_before_drain(id: u64, allow_fresh_poll: bool) -> bool {
    enrich_before_drain_with(
        id,
        allow_fresh_poll,
        crate::cardzones::poll_vk_telemetry,
        vesuvite_perf_format::recorder::update_header_for,
    )
}

fn note_veprof_card_times_with(
    id: u64,
    publish: impl FnMut(u64, vesuvite_perf_format::v1::RunHeader) -> vesuvite_perf_format::recorder::Publish,
) {
    if id == 0 {
        return;
    }
    let mut guard = VEPROF_STATS.lock().unwrap_or_else(|e| e.into_inner());
    let Some(session) = guard.as_mut() else {
        return;
    };
    if session.id != id
        || !session.accepting_samples
        || STATS_CAPTURE_ACTIVE_ID.load(Ordering::Acquire) != id
    {
        return;
    }
    if !session.header.card_times {
        session.header.card_times = true;
        session.header_rev = session.header_rev.saturating_add(1);
    }
    let _ = publish_pending_header_locked(session, false, publish);
}

pub(crate) fn note_veprof_card_times(id: u64) {
    note_veprof_card_times_with(id, vesuvite_perf_format::recorder::update_header_for);
}

/// Swaps the 4 independent transfer atomics for logs and folds them into the matching active session; guarantees componentwise monotonic deltas without atomic count/byte pairing.
pub(crate) fn take_transfer_log_window(host_id: Option<u64>) -> (u64, u64, u64, u64) {
    let swapped = if let Some(id) = host_id.filter(|&id| id != 0) {
        let mut guard = VEPROF_STATS.lock().unwrap_or_else(|e| e.into_inner());
        let swapped = swap_raw_transfer_counters();
        if let Some(session) = guard.as_mut()
            && session.id == id
            && session.accepting_samples
            && STATS_CAPTURE_ACTIVE_ID.load(Ordering::Acquire) == id
        {
            session.transfers.apply_log_swap(swapped);
        }
        swapped
    } else {
        swap_raw_transfer_counters()
    };
    (swapped[0], swapped[1], swapped[2], swapped[3])
}

pub(crate) fn breadcrumbs_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("VSV_VK_BREADCRUMBS").is_ok_and(|v| v == "1"))
}

pub(super) fn footprint_bytes(fp: &PlacedSubresourceFootprint) -> u64 {
    u64::from(fp.footprint.row_pitch)
        .saturating_mul(u64::from(fp.footprint.height))
        .saturating_mul(u64::from(fp.footprint.depth.max(1)))
}

pub(crate) trait Reuse {
    fn reuse(&mut self);
}

impl<T> Reuse for Vec<T> {
    fn reuse(&mut self) {
        if self.capacity().saturating_mul(std::mem::size_of::<T>()) > KEEP_BYTES {
            *self = Vec::new();
        } else {
            self.clear();
        }
    }
}

impl<K, V, S: Default> Reuse for std::collections::HashMap<K, V, S> {
    fn reuse(&mut self) {
        if self.capacity().saturating_mul(std::mem::size_of::<(K, V)>()) > KEEP_BYTES {
            *self = Self::default();
        } else {
            self.clear();
        }
    }
}

impl<K, S: Default> Reuse for std::collections::HashSet<K, S> {
    fn reuse(&mut self) {
        if self.capacity().saturating_mul(std::mem::size_of::<K>()) > KEEP_BYTES {
            *self = Self::default();
        } else {
            self.clear();
        }
    }
}

#[derive(Debug)]
pub(super) struct BufferGuard(pub(super) BufferId);

impl Drop for BufferGuard {
    fn drop(&mut self) {
        if let Some(h) = host() {
            h.retire_buffer(self.0);
        } else if let Some(b) = crate::backend::backend() {
            b.destroy_buffer(self.0);
        }
    }
}

#[derive(Clone, Debug)]
pub(crate) struct OwnedBuffer(pub(super) Arc<BufferGuard>);

impl PartialEq for OwnedBuffer {
    fn eq(&self, other: &Self) -> bool {
        self.id() == other.id()
    }
}

impl Eq for OwnedBuffer {}

impl OwnedBuffer {
    pub(crate) fn new(id: BufferId) -> Self {
        Self(Arc::new(BufferGuard(id)))
    }

    pub(crate) fn id(&self) -> BufferId {
        self.0.0
    }

    pub(crate) fn strong_count(&self) -> usize {
        Arc::strong_count(&self.0)
    }

    pub(crate) fn watched(&self) -> BufferHeld {
        BufferHeld(Arc::downgrade(&self.0))
    }
}

/// Tells whether anyone still holds an [`OwnedBuffer`], without holding it.
pub(crate) struct BufferHeld(std::sync::Weak<BufferGuard>);

impl BufferHeld {
    pub(crate) fn held(&self) -> bool {
        self.0.strong_count() != 0
    }
}

const BUFFER_REF_PAGE_SHIFT: usize = 10;
const BUFFER_REF_PAGE: usize = 1 << BUFFER_REF_PAGE_SHIFT;
const BUFFER_REF_PAGES_MAX: usize = 4096;
const BUFFER_REF_OVERFLOW_BIT: u64 = 1 << 31;
const BUFFER_REF_COUNT_MASK: u64 = BUFFER_REF_OVERFLOW_BIT - 1;
const BUFFER_REF_OVERFLOW_SENTINEL: u64 = BUFFER_REF_OVERFLOW_BIT;

#[inline]
const fn pack_buffer_ref(generation: u32, count: u32) -> u64 {
    ((generation as u64) << 32) | ((count as u64) & BUFFER_REF_COUNT_MASK)
}

#[inline]
const fn unpack_buffer_ref_gen(word: u64) -> u32 {
    (word >> 32) as u32
}

#[inline]
const fn unpack_buffer_ref_count(word: u64) -> u32 {
    (word & BUFFER_REF_COUNT_MASK) as u32
}

#[derive(Default)]
struct BufferRefOverflow {
    counts: FastMap<BufferId, u32>,
    index_gens: FastMap<u32, usize>,
}

impl BufferRefOverflow {
    fn add(&mut self, id: BufferId, delta: u32) {
        debug_assert!(delta > 0);
        match self.counts.entry(id) {
            std::collections::hash_map::Entry::Occupied(mut e) => {
                *e.get_mut() = e.get().saturating_add(delta);
            }
            std::collections::hash_map::Entry::Vacant(e) => {
                e.insert(delta);
                *self.index_gens.entry(id.index()).or_insert(0) += 1;
            }
        }
    }

    fn sub(&mut self, id: BufferId) -> bool {
        let std::collections::hash_map::Entry::Occupied(mut e) = self.counts.entry(id) else {
            return false;
        };
        let next = e.get().saturating_sub(1);
        if next > 0 {
            *e.get_mut() = next;
            return false;
        }
        e.remove();
        if let std::collections::hash_map::Entry::Occupied(mut g) = self.index_gens.entry(id.index()) {
            let rem = g.get().saturating_sub(1);
            if rem == 0 {
                g.remove();
                return true;
            }
            *g.get_mut() = rem;
        }
        false
    }

    fn get(&self, id: BufferId) -> u32 {
        self.counts.get(&id).copied().unwrap_or(0)
    }

    fn has_index(&self, index: u32) -> bool {
        self.index_gens.contains_key(&index)
    }
}

/// Paged lock-free buffer refcount table (`(generation:32, overflow:1, count:31)`); a colliding slot atomically migrates to `BUFFER_REF_OVERFLOW_SENTINEL` and stays overflow-owned until every generation for that index drains to zero.
pub(super) struct BufferRefTable<const PAGES: usize = BUFFER_REF_PAGES_MAX> {
    pages: [OnceLock<Box<[AtomicU64]>>; PAGES],
    overflow: OnceLock<Mutex<BufferRefOverflow>>,
}

impl<const PAGES: usize> BufferRefTable<PAGES> {
    pub(super) const fn new() -> Self {
        Self {
            pages: [const { OnceLock::new() }; PAGES],
            overflow: OnceLock::new(),
        }
    }

    #[inline]
    fn cell_if_init(&self, index: u32) -> Option<&AtomicU64> {
        let idx = index as usize;
        let page = self.pages.get(idx >> BUFFER_REF_PAGE_SHIFT)?.get()?;
        Some(&page[idx & (BUFFER_REF_PAGE - 1)])
    }

    #[inline]
    fn cell_or_init(&self, index: u32) -> Option<&AtomicU64> {
        let idx = index as usize;
        let slot = self.pages.get(idx >> BUFFER_REF_PAGE_SHIFT)?;
        let page = slot.get_or_init(|| (0..BUFFER_REF_PAGE).map(|_| AtomicU64::new(0)).collect());
        Some(&page[idx & (BUFFER_REF_PAGE - 1)])
    }

    #[inline]
    fn overflow_lock(&self) -> std::sync::MutexGuard<'_, BufferRefOverflow> {
        self.overflow
            .get_or_init(|| Mutex::new(BufferRefOverflow::default()))
            .lock()
            .unwrap_or_else(|e| e.into_inner())
    }

    pub(super) fn ref_buffer(&self, id: BufferId) {
        let Some(cell) = self.cell_or_init(id.index()) else {
            self.overflow_lock().add(id, 1);
            return;
        };
        let generation = id.generation();
        let mut cur = cell.load(Ordering::Acquire);
        loop {
            if cur == 0 {
                match cell.compare_exchange_weak(0, pack_buffer_ref(generation, 1), Ordering::AcqRel, Ordering::Acquire) {
                    Ok(_) => return,
                    Err(actual) => {
                        cur = actual;
                        continue;
                    }
                }
            }
            if cur != BUFFER_REF_OVERFLOW_SENTINEL
                && unpack_buffer_ref_gen(cur) == generation
                && unpack_buffer_ref_count(cur) < BUFFER_REF_COUNT_MASK as u32
            {
                let next = pack_buffer_ref(generation, unpack_buffer_ref_count(cur) + 1);
                match cell.compare_exchange_weak(cur, next, Ordering::AcqRel, Ordering::Acquire) {
                    Ok(_) => return,
                    Err(actual) => {
                        cur = actual;
                        continue;
                    }
                }
            }
            self.ref_buffer_overflow(cell, id);
            return;
        }
    }

    #[cold]
    fn ref_buffer_overflow(&self, cell: &AtomicU64, id: BufferId) {
        let mut state = self.overflow_lock();
        let index = id.index();
        let generation = id.generation();
        let mut cur = cell.load(Ordering::Acquire);
        loop {
            if cur == BUFFER_REF_OVERFLOW_SENTINEL {
                debug_assert!(state.has_index(index), "spilled cell must have overflow entries");
                state.add(id, 1);
                return;
            }
            debug_assert!(!state.has_index(index), "unspilled cell must not have overflow entries");
            if cur == 0 {
                match cell.compare_exchange_weak(0, pack_buffer_ref(generation, 1), Ordering::AcqRel, Ordering::Acquire) {
                    Ok(_) => return,
                    Err(actual) => {
                        cur = actual;
                        continue;
                    }
                }
            }
            let cell_gen = unpack_buffer_ref_gen(cur);
            let count = unpack_buffer_ref_count(cur);
            if cell_gen == generation && count < BUFFER_REF_COUNT_MASK as u32 {
                let next = pack_buffer_ref(generation, count + 1);
                match cell.compare_exchange_weak(cur, next, Ordering::AcqRel, Ordering::Acquire) {
                    Ok(_) => return,
                    Err(actual) => {
                        cur = actual;
                        continue;
                    }
                }
            }
            match cell.compare_exchange_weak(cur, BUFFER_REF_OVERFLOW_SENTINEL, Ordering::AcqRel, Ordering::Acquire) {
                Ok(_) => {
                    let prev_id = BufferId::from_raw(((cell_gen as u64) << 32) | (index as u64))
                        .expect("active primary cell holds a non-zero BufferId");
                    state.add(prev_id, count);
                    state.add(id, 1);
                    return;
                }
                Err(actual) => {
                    cur = actual;
                }
            }
        }
    }

    pub(super) fn unref_buffer(&self, id: BufferId) {
        let index = id.index();
        if (index as usize) >= PAGES * BUFFER_REF_PAGE {
            if let Some(m) = self.overflow.get() {
                m.lock().unwrap_or_else(|e| e.into_inner()).sub(id);
            }
            return;
        }
        let Some(cell) = self.cell_if_init(index) else {
            return;
        };
        let generation = id.generation();
        let mut cur = cell.load(Ordering::Acquire);
        loop {
            if cur == 0 {
                return;
            }
            if cur == BUFFER_REF_OVERFLOW_SENTINEL {
                self.unref_buffer_overflow(cell, id);
                return;
            }
            if unpack_buffer_ref_gen(cur) != generation {
                return;
            }
            let count = unpack_buffer_ref_count(cur);
            let next = if count <= 1 { 0 } else { pack_buffer_ref(generation, count - 1) };
            match cell.compare_exchange_weak(cur, next, Ordering::AcqRel, Ordering::Acquire) {
                Ok(_) => return,
                Err(actual) => cur = actual,
            }
        }
    }

    #[cold]
    fn unref_buffer_overflow(&self, cell: &AtomicU64, id: BufferId) {
        let mut state = self.overflow_lock();
        if cell.load(Ordering::Acquire) != BUFFER_REF_OVERFLOW_SENTINEL {
            return;
        }
        if state.sub(id) {
            debug_assert!(!state.has_index(id.index()));
            cell.store(0, Ordering::Release);
        }
    }

    pub(super) fn references(&self, id: BufferId) -> u32 {
        let index = id.index();
        if (index as usize) >= PAGES * BUFFER_REF_PAGE {
            let extra = self
                .overflow
                .get()
                .map(|m| m.lock().unwrap_or_else(|e| e.into_inner()).get(id))
                .unwrap_or(0);
            return 1u32.saturating_add(extra);
        }
        let Some(cell) = self.cell_if_init(index) else {
            return 1;
        };
        let cur = cell.load(Ordering::Acquire);
        if cur == 0 {
            return 1;
        }
        if cur == BUFFER_REF_OVERFLOW_SENTINEL {
            return 1u32.saturating_add(self.references_overflow(cell, id));
        }
        let extra = if unpack_buffer_ref_gen(cur) == id.generation() {
            unpack_buffer_ref_count(cur)
        } else {
            0
        };
        1u32.saturating_add(extra)
    }

    #[cold]
    fn references_overflow(&self, cell: &AtomicU64, id: BufferId) -> u32 {
        let state = self.overflow_lock();
        let cur = cell.load(Ordering::Acquire);
        if cur == BUFFER_REF_OVERFLOW_SENTINEL {
            return state.get(id);
        }
        if cur != 0 && unpack_buffer_ref_gen(cur) == id.generation() {
            unpack_buffer_ref_count(cur)
        } else {
            0
        }
    }
}

pub(super) static BUFFER_REFS: BufferRefTable = BufferRefTable::new();

pub(crate) fn ref_buffer(id: BufferId) {
    BUFFER_REFS.ref_buffer(id);
}

pub(crate) fn unref_buffer(id: BufferId) {
    BUFFER_REFS.unref_buffer(id);
}

pub(crate) fn references(buffer: &BufferId) -> u32 {
    BUFFER_REFS.references(*buffer)
}

pub(crate) type FastHash = std::hash::BuildHasherDefault<crate::descriptor::stage::KeyHasher>;
pub(crate) type FastMap<K, V> = std::collections::HashMap<K, V, FastHash>;
pub(crate) type FastSet<K> = std::collections::HashSet<K, FastHash>;

pub(crate) const STAMPS: u32 = 4096;
pub(crate) const KEEP_BYTES: usize = 256 << 10;
pub(crate) const TEXTURE_READ: u32 = 0x20 | 0x40 | 0x80;
pub(super) const WRITE_STATES: u32 = 0x4 | 0x8 | 0x10 | 0x100 | 0x400 | 0x1000 | 0x2_0000 | 0x8_0000 | 0x40_0000 | 0x80_0000;

pub(super) fn read_rss_mb() -> f64 {
    crate::os::process_rss_bytes() as f64 / (1024.0 * 1024.0)
}
pub(crate) const INFLIGHT_SLOT: u64 = (64 << 10) + 16;
pub(crate) const INFLIGHT_NONE: u32 = 0xffff_ffff;

pub(crate) static PREPARING: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
pub(crate) static MADE: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];
pub(crate) static ALIVE: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];
pub(crate) static LISTS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
pub(crate) static SCRATCH_ON_CARD: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

pub(super) static STARTED: AtomicU64 = AtomicU64::new(0);
pub(super) static FINISHED: AtomicU64 = AtomicU64::new(0);
pub(super) static NEXT_ID: AtomicU64 = AtomicU64::new(1);
pub(super) static TICK: AtomicU64 = AtomicU64::new(0);
pub(super) static START_TIME: OnceLock<Instant> = OnceLock::new();
pub(super) static FAILURE_HOOK: OnceLock<fn(&str) -> !> = OnceLock::new();
pub(super) static REPORT_HOOK: OnceLock<fn()> = OnceLock::new();
pub(super) static EVERY_REPORT_HOOK: OnceLock<fn()> = OnceLock::new();
pub(super) static FRAME_THREAD_HOOK: OnceLock<fn()> = OnceLock::new();
#[cfg(feature = "diagnostics")]
pub(super) static TRAIL: Mutex<VecDeque<(u64, u32, String)>> = Mutex::new(VecDeque::new());

const MEMORY_LINES_EVERY_MS: u64 = 10_000;
pub(super) static MEMORY_LINES: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

const SMAPS_EVERY_MS: u64 = 30_000;
static SMAPS_DUE: AtomicU64 = AtomicU64::new(0);
static SMAPS_WALKING: AtomicBool = AtomicBool::new(false);
static LAST_MAP: Mutex<Option<MemoryMap>> = Mutex::new(None);
static SCHED_SLOT: Mutex<SchedSlot<sched::SchedWindow>> = Mutex::new(SchedSlot::new());

/// Whether a thread walk is running and the finished window not yet printed, under one lock so a walk never overwrites an unread window.
struct SchedSlot<T> {
    walking: bool,
    pending: Option<T>,
}

impl<T> SchedSlot<T> {
    const fn new() -> Self {
        Self { walking: false, pending: None }
    }

    /// A summary tick's take: the window waiting to be printed, and whether the tick starts a walk (only when none runs, now that none waits).
    fn tick(&mut self, can_walk: bool) -> (Option<T>, bool) {
        let printed = self.pending.take();
        let start = can_walk && !self.walking;
        self.walking |= start;
        (printed, start)
    }

    /// A walk's end: its window, if it made one, waits for the next tick.
    fn finish(&mut self, window: Option<T>) {
        debug_assert!(self.pending.is_none(), "a walk starts only when no window waits");
        self.pending = window;
        self.walking = false;
    }
}

fn finish_sched_walk(window: Option<sched::SchedWindow>) {
    SCHED_SLOT.lock().unwrap_or_else(|e| e.into_inner()).finish(window);
}

/// Takes the slot's tick when `now` has reached it, moving it `every` on; the previous due time (0 before the first tick).
fn claim(slot: &AtomicU64, now: u64, every: u64) -> Option<u64> {
    let due = slot.load(Ordering::Relaxed);
    if now < due {
        return None;
    }
    slot.compare_exchange(due, now + every, Ordering::Relaxed, Ordering::Relaxed).ok()
}

pub(super) fn memory_lines_at(tick_now: Instant) {
    MEMORY_LINES[1].fetch_add(1, Ordering::Relaxed);
    let now = tick_now.saturating_duration_since(*START_TIME.get_or_init(|| tick_now)).as_millis() as u64;
    if !claim(&MEMORY_LINES[0], now, MEMORY_LINES_EVERY_MS).is_some_and(|due| due != 0) {
        return;
    }
    let frames = MEMORY_LINES[1].swap(0, Ordering::Relaxed).max(1) as f64;
    crate::hostmem::second();
    crate::pager::line(frames);
    crate::mips::line(frames);
    crate::shadow::memory_line();
    crate::listmem::memory_line();
    crate::fixed::alias::line();
    crate::areas::line(frames);
    crate::fixed::copies::line();
    crate::pieces::line();
    crate::heapfeed::line(frames);
    #[cfg(feature = "diagnostics")]
    crate::copystat::log(frames);
    l0_memory(now);
    super::mapped_card::line();
    indirect_line(frames);
    repeat_line(frames);
    query_line(frames);
}

/// The title's occlusion queries at info level whenever it ran any, a warning when an answer was not its measured count or was not written.
fn query_line(frames: f64) {
    let r = crate::query::take_release();
    let refused = crate::backend::backend().map(|b| b.query_refusals()).unwrap_or_default();
    static LAST: std::sync::Mutex<vesuvite_gpu_abi::QueryRefusals> =
        std::sync::Mutex::new(vesuvite_gpu_abi::QueryRefusals { writes: 0, host_reads: 0 });
    let fresh = {
        let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
        let fresh = vesuvite_gpu_abi::QueryRefusals {
            writes: refused.writes.saturating_sub(last.writes),
            host_reads: refused.host_reads.saturating_sub(last.host_reads),
        };
        *last = refused;
        fresh
    };
    let quiet = r == crate::query::Release::default() && fresh == vesuvite_gpu_abi::QueryRefusals::default();
    if quiet {
        return;
    }
    let line = format_query(&r, &fresh, frames);
    if r.dishonest() || fresh != vesuvite_gpu_abi::QueryRefusals::default() {
        tracing::warn!("{line}");
    } else {
        tracing::info!("{line}");
    }
}

fn format_query(r: &crate::query::Release, refused: &vesuvite_gpu_abi::QueryRefusals, frames: f64) -> String {
    let per = |n: u64| n as f64 / frames;
    format!(
        "query_stats: occlusion[begins={:.1} ends={:.1} resolves={:.1} segments={:.1} cut={:.1} deepest={} draws={:.1} \
         draws_dropped={:.1}] old_answers[open_at_close={} unbegun={} none_drawn={} no_slot={}] begun_twice={} \
         some_dropped={} resolves_not_written[refused={} no_copy={} beyond={}] sums_failed={} vk_refused[writes={} host_reads={}]",
        per(r.begins),
        per(r.ends),
        per(r.resolves),
        per(r.segments),
        per(r.cut),
        r.deepest,
        per(r.draws),
        per(r.draws_dropped),
        r.old[0],
        r.old[1],
        r.old[2],
        r.old[3],
        r.twice,
        r.some_dropped,
        r.refused,
        r.no_copy,
        r.beyond,
        r.sums_failed,
        refused.writes,
        refused.host_reads,
    )
}

/// Indirect tripwires and the lists' budget words read back at retire: a warning when one trips, else only with `VSV_VK_STATS`.
fn indirect_line(frames: f64) {
    let Some(backend) = crate::backend::backend() else { return };
    let t = backend.take_indirect_tripwires();
    if t.tripped() {
        tracing::warn!("{}", format_indirect(&t, frames));
    } else if vk_stats_log_enabled() {
        tracing::info!("{}", format_indirect(&t, frames));
    }
}

fn format_indirect(t: &vesuvite_gpu_abi::IndirectTripwires, frames: f64) -> String {
    let per = |n: u64| n as f64 / frames;
    format!(
        "indirect_stats: ind_counted={:.1} ind_max_gt1={:.1} ind_max_peak={} ind_dropped=[counted_dispatch={},count_missing={}] \
         budget[lists={:.1} peak={} exhausted={} of={}] records[changed={:.1} all={:.1}] exempt[over={} largest_x={} tag={:08x}]",
        per(t.counted),
        per(t.max_gt1),
        t.max_peak,
        t.dropped_counted_dispatch,
        t.dropped_count_missing,
        per(t.budget_lists),
        t.budget_peak,
        t.budget_exhausted,
        vesuvite_gpu_abi::INDIRECT_BUDGET,
        per(t.records_changed),
        per(t.records),
        t.exempt_over,
        t.exempt_largest_x,
        t.exempt_tag,
    )
}

/// Whether anything reads the thread walk: the log's summary or a running capture.
fn sched_wanted() -> bool {
    cfg!(target_os = "linux") && (tracing::enabled!(tracing::Level::INFO) || crate::cardzones::times())
}

/// Process and subsystem memory at info level, so release logs say where the resident set lies.
fn l0_memory(now: u64) {
    // The scan takes 100-500 ms under the address space's lock, so plain play goes without it (its values say "pending").
    if vk_stats_on() && claim(&SMAPS_DUE, now, SMAPS_EVERY_MS).is_some() {
        spawn_smaps_scan();
    }
    let (window, walk) = SCHED_SLOT.lock().unwrap_or_else(|e| e.into_inner()).tick(sched_wanted());
    if let Some(window) = window {
        tracing::info!("{}", sched::format(&window));
    }
    if walk {
        spawn_sched_scan();
    }
    let status = read_status_rss();
    let map = *LAST_MAP.lock().unwrap_or_else(|e| e.into_inner());
    let counters = read_counters();
    tracing::info!("{}", format_summary(&status, map.as_ref(), &counters));
    crate::ramheld::line((status.anon != 0).then_some([status.anon, status.file]));
    crate::reclaim::watch_oldest(&counters.reclaim_backlog);
    tracing::info!("{}", format_zero_copy(crate::titleslab::enabled(), &crate::titleslab::report()));
    crate::rt::log_stats("periodic");
}

/// The scan holds the address space's lock and reads megabytes, so it runs off the present thread.
fn spawn_smaps_scan() {
    if SMAPS_WALKING.swap(true, Ordering::Relaxed) {
        return;
    }
    let spawned = std::thread::Builder::new().name("vesuvite-l0-smaps".into()).spawn(|| {
        if let Some(map) = read_memory_map() {
            *LAST_MAP.lock().unwrap_or_else(|e| e.into_inner()) = Some(map);
            tracing::info!("{}", format_smaps(&map));
        }
        SMAPS_WALKING.store(false, Ordering::Relaxed);
    });
    if spawned.is_err() {
        SMAPS_WALKING.store(false, Ordering::Relaxed);
    }
}

static SCHED_WALK_FAILED: vesuvite_core::FaultCounter =
    vesuvite_core::FaultCounter::new(vesuvite_core::FaultKind::Fault, "gpu.stats", "sched_walk_failed")
        .what("Scheduler /proc walk thread spawn failed or worker panicked");

struct SchedWalkGuard<F: FnOnce()> {
    on_abort: Option<F>,
}

impl<F: FnOnce()> SchedWalkGuard<F> {
    fn new(on_abort: F) -> Self {
        Self { on_abort: Some(on_abort) }
    }

    fn disarm(&mut self) {
        self.on_abort = None;
    }
}

impl<F: FnOnce()> Drop for SchedWalkGuard<F> {
    fn drop(&mut self) {
        if let Some(on_abort) = self.on_abort.take() {
            on_abort();
        }
    }
}

fn run_sched_walk_with<T>(
    walk: impl FnOnce() -> Option<T>,
    finish: impl FnOnce(Option<T>),
    abort: impl FnOnce(),
) {
    let mut guard = SchedWalkGuard::new(abort);
    let result = walk();
    guard.disarm();
    finish(result);
}

/// One walk of every thread's `/proc` files is a few hundred small reads, so it runs off the present thread; the tick that started it holds the slot's walk.
fn spawn_sched_scan() {
    let spawned = std::thread::Builder::new().name("vesuvite-l0-sched".into()).spawn(|| {
        run_sched_walk_with(sched::window, finish_sched_walk, || {
            SCHED_WALK_FAILED.hit();
            tracing::warn!("l0_sched: worker panicked; releasing walk slot");
            finish_sched_walk(None);
        });
        #[cfg(target_os = "linux")]
        crate::ccd::held::look();
    });
    if let Err(err) = spawned {
        SCHED_WALK_FAILED.hit();
        tracing::warn!(error = %err, "l0_sched: worker spawn failed");
        finish_sched_walk(None);
    }
}

#[cfg(not(target_os = "linux"))]
mod sched {
    pub(super) enum SchedWindow {}

    pub(super) fn window() -> Option<SchedWindow> {
        None
    }

    pub(super) fn format(window: &SchedWindow) -> String {
        match *window {}
    }
}

#[cfg(target_os = "linux")]
mod card_state;
#[cfg(target_os = "linux")]
mod sched;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum MapKind {
    XmemPhys,
    TitleVa,
    GpuDriver,
    AnonHeap,
    /// This program's own heap, which mimalloc names.
    OurHeap,
    /// Mapped program files.
    File,
    Rest,
}

fn map_kind(start: u64, path: &str) -> MapKind {
    if path.starts_with("/memfd:xmem-phys") || path.starts_with("/memfd:vesuvite_xmem") {
        MapKind::XmemPhys
    } else if path.starts_with("/dev/nvidia") || path.starts_with("/dev/dri/") {
        MapKind::GpuDriver
    } else if start < (1u64 << 40) {
        MapKind::TitleVa
    } else if path.is_empty() || path == "[heap]" {
        MapKind::AnonHeap
    } else if path.starts_with("[anon:mimalloc") {
        MapKind::OurHeap
    } else if path.starts_with('/') && !path.starts_with("/memfd:") {
        MapKind::File
    } else {
        MapKind::Rest
    }
}

fn is_nvidia(path: &str) -> bool {
    path.as_bytes().windows(6).any(|w| w.eq_ignore_ascii_case(b"nvidia"))
}

/// What a title mapping is made of, by its header.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum TitleRegion {
    Image,
    Shared,
    Anon,
}

fn title_region(shared: bool, path: &str) -> TitleRegion {
    if shared {
        TitleRegion::Shared
    } else if path.is_empty() {
        TitleRegion::Anon
    } else {
        TitleRegion::Image
    }
}

struct SmapsHeader<'a> {
    start: u64,
    end: u64,
    shared: bool,
    path: &'a str,
}

fn smaps_header(line: &str) -> Option<SmapsHeader<'_>> {
    let mut fields = line.split_whitespace();
    let (lo, hi) = fields.next()?.split_once('-')?;
    let start = u64::from_str_radix(lo, 16).ok()?;
    let end = u64::from_str_radix(hi, 16).ok()?;
    let shared = fields.next()?.ends_with('s');
    let mut rest = line.trim_start();
    for _ in 0..5 {
        let end = rest.find(char::is_whitespace).unwrap_or(rest.len());
        rest = rest[end..].trim_start();
    }
    Some(SmapsHeader { start, end, shared, path: rest.trim() })
}

fn kb_field(line: &str, key: &str) -> Option<u64> {
    let value = line.strip_prefix(key)?.trim_start().strip_suffix("kB")?.trim();
    value.parse::<u64>().ok().map(|kb| kb.saturating_mul(1024))
}

fn parse_keys<const N: usize>(text: &str, keys: [&str; N]) -> [u64; N] {
    let mut out = [0u64; N];
    for line in text.lines() {
        for (slot, key) in keys.iter().enumerate() {
            if let Some(v) = kb_field(line, key) {
                out[slot] = v;
            }
        }
    }
    out
}

/// The kernel's resident-set account from `/proc/self/status`, in bytes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct StatusRss {
    rss: u64,
    anon: u64,
    file: u64,
    shmem: u64,
    swap: u64,
}

/// From `/proc/self/status` alone, so the present thread never walks page tables under `mmap_lock`.
fn parse_status_rss(status: &str) -> StatusRss {
    let [rss, anon, file, shmem, swap] = parse_keys(status, ["VmRSS:", "RssAnon:", "RssFile:", "RssShmem:", "VmSwap:"]);
    StatusRss { rss, anon, file, shmem, swap }
}

#[cfg(windows)]
fn read_status_rss() -> StatusRss {
    StatusRss {
        rss: crate::os::process_rss_bytes(),
        anon: 0,
        file: 0,
        shmem: 0,
        swap: 0,
    }
}

#[cfg(not(windows))]
fn read_status_rss() -> StatusRss {
    let status = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
    parse_status_rss(&status)
}

/// Private memory of this process, resident; none where the system does not say.
pub(crate) fn process_anon() -> Option<u64> {
    Some(read_status_rss().anon).filter(|anon| *anon != 0)
}

/// One mapping's span and its resident and huge-page bytes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct MapSpan {
    start: u64,
    len: u64,
    rss: u64,
    huge: u64,
}

const TITLE_TOP: usize = 4;

/// Resident and proportional bytes of the mappings by kind (`nvidia` overlaps them); `title_image`, `title_shared` and `title_anon` split `title_va`, `*_huge` are `AnonHugePages`, `title_top` the title's largest mappings.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct SmapsTotals {
    pss: u64,
    xmem_phys: u64,
    title_va: u64,
    title_image: u64,
    title_shared: u64,
    title_anon: u64,
    gpu_driver: u64,
    nvidia: u64,
    anon_heap: u64,
    our_heap: u64,
    files: u64,
    rest: u64,
    anon_huge: u64,
    title_huge: u64,
    heap_huge: u64,
    title_top: [MapSpan; TITLE_TOP],
    mappings: u64,
}

/// A mapping being read: what its header said, and its span as its fields come.
struct Walking {
    kind: MapKind,
    nvidia: bool,
    region: TitleRegion,
    span: MapSpan,
}

impl SmapsTotals {
    fn finish(&mut self, w: Walking) {
        let Walking { kind, nvidia, region, span } = w;
        let slot = match kind {
            MapKind::XmemPhys => &mut self.xmem_phys,
            MapKind::TitleVa => &mut self.title_va,
            MapKind::GpuDriver => &mut self.gpu_driver,
            MapKind::AnonHeap => &mut self.anon_heap,
            MapKind::OurHeap => &mut self.our_heap,
            MapKind::File => &mut self.files,
            MapKind::Rest => &mut self.rest,
        };
        *slot = slot.saturating_add(span.rss);
        if nvidia {
            self.nvidia = self.nvidia.saturating_add(span.rss);
        }
        self.anon_huge = self.anon_huge.saturating_add(span.huge);
        match kind {
            MapKind::TitleVa => {
                let part = match region {
                    TitleRegion::Image => &mut self.title_image,
                    TitleRegion::Shared => &mut self.title_shared,
                    TitleRegion::Anon => &mut self.title_anon,
                };
                *part = part.saturating_add(span.rss);
                self.title_huge = self.title_huge.saturating_add(span.huge);
                self.note_top(span);
            }
            MapKind::AnonHeap => self.heap_huge = self.heap_huge.saturating_add(span.huge),
            _ => {}
        }
    }

    fn note_top(&mut self, span: MapSpan) {
        let last = &mut self.title_top[TITLE_TOP - 1];
        if span.rss > last.rss {
            *last = span;
            self.title_top.sort_by_key(|m| std::cmp::Reverse(m.rss));
        }
    }
}

fn parse_smaps(text: &str) -> SmapsTotals {
    let mut totals = SmapsTotals::default();
    let mut current: Option<Walking> = None;
    for line in text.lines() {
        if let Some(h) = smaps_header(line) {
            if let Some(done) = current.take() {
                totals.finish(done);
            }
            totals.mappings += 1;
            current = Some(Walking {
                kind: map_kind(h.start, h.path),
                nvidia: is_nvidia(h.path),
                region: title_region(h.shared, h.path),
                span: MapSpan { start: h.start, len: h.end.saturating_sub(h.start), rss: 0, huge: 0 },
            });
        } else if let Some(w) = current.as_mut() {
            if let Some(rss) = kb_field(line, "Rss:") {
                w.span.rss = rss;
            } else if let Some(pss) = kb_field(line, "Pss:") {
                totals.pss = totals.pss.saturating_add(pss);
            } else if let Some(huge) = kb_field(line, "AnonHugePages:") {
                w.span.huge = huge;
            }
        }
    }
    if let Some(done) = current {
        totals.finish(done);
    }
    totals
}

/// The full scan: the process's account and its mappings' resident bytes by kind.
#[derive(Clone, Copy, Debug, PartialEq)]
struct MemoryMap {
    process: StatusRss,
    smaps: SmapsTotals,
    elapsed_ms: f64,
}

fn read_memory_map() -> Option<MemoryMap> {
    let started = Instant::now();
    let text = std::fs::read_to_string("/proc/self/smaps").ok()?;
    let smaps = parse_smaps(&text);
    drop(text);
    Some(MemoryMap { process: read_status_rss(), smaps, elapsed_ms: started.elapsed().as_secs_f64() * 1000.0 })
}

/// What the subsystems' always-built counters say, in bytes unless a count.
#[derive(Clone, Copy, Debug, Default)]
struct Counters {
    card: u64,
    pc: u64,
    streamed_card: u64,
    streamed_pc: u64,
    streamed_free: u64,
    vram: Option<[u64; 3]>,
    mips: [u64; 2],
    owned: [u64; 3],
    taken: [u64; 2],
    uploaded: [u64; 2],
    placed_textures: u64,
    kept: [u64; 4],
    reclaim: crate::reclaim::EpochReport,
    reclaim_backlog: crate::reclaim::Backlog,
    vkmem: Option<vesuvite_gpu_abi::VkMemoryStats>,
}

fn read_counters() -> Counters {
    use crate::hostmem::{Place, Pool};
    let account = crate::hostmem::now();
    let streamed = &account.pools[Pool::Streamed as usize];
    Counters {
        card: account.total(Place::Card),
        pc: account.total(Place::Pc),
        streamed_card: streamed[Place::Card as usize],
        streamed_pc: streamed[Place::Pc as usize],
        streamed_free: account.streamed_free,
        vram: crate::backend::backend()
            .and_then(|b| b.video_memory_info())
            .map(|v| [v.local_usage, v.local_budget, v.non_local_usage]),
        mips: [crate::mips::kept_bytes(), crate::mips::given_up_bytes()],
        owned: crate::shadow::owned_copies(),
        taken: crate::shadow::taken_copies(),
        uploaded: crate::shadow::uploaded_copies(),
        placed_textures: crate::resource::placed_textures(),
        kept: crate::pipeline::kept(),
        reclaim: crate::reclaim::HOST.report(),
        reclaim_backlog: crate::reclaim::HOST.backlog(),
        vkmem: crate::backend::backend().and_then(|b| b.memory_stats()),
    }
}

/// Live pools by place as `Name=pc/card` in MB, those holding anything.
fn format_vk_pools(m: &vesuvite_gpu_abi::VkMemoryStats) -> String {
    let pools: Vec<String> = vesuvite_gpu_abi::VkMemoryStats::POOLS
        .iter()
        .zip(m.pool_pc.iter().zip(&m.pool_card))
        .filter(|(_, (pc, card))| **pc != 0 || **card != 0)
        .map(|(pool, (pc, card))| format!("{pool:?}={}/{}", mb(*pc), mb(*card)))
        .collect();
    if pools.is_empty() { "none".to_owned() } else { pools.join(",") }
}

fn format_vkmem(vkmem: Option<&vesuvite_gpu_abi::VkMemoryStats>, usage: Option<u64>) -> String {
    let Some(m) = vkmem else {
        return "vkmem[n/a]".to_owned();
    };
    format!(
        "vkmem[pool_pc_mb={} pool_card_mb={} imported={}/{}mb slabs={}/{}mb slab_used_mb={} slab_spare={}/{}mb pools_pc_card_mb={}] slabs_mb[{}] card_unused_mb={} driver_mb={}",
        mb(m.pc_total()),
        mb(m.card_total()),
        m.imported_count,
        mb(m.imported_bytes),
        m.slab_count,
        mb(m.slab_bytes),
        mb(m.slab_used_bytes),
        m.slab_spare_count,
        mb(m.slab_spare_bytes),
        format_vk_pools(m),
        vesuvite_gpu_abi::SLAB_GROUPS.iter().zip(&m.slab_groups).map(|(name, [taken, used])| format!("{name}={}/{}", mb(*used), mb(*taken))).collect::<Vec<_>>().join(" "),
        mb(m.card_unused()),
        usage.map_or("n/a".to_owned(), |usage| mb(crate::hostmem::drivers_own(usage, m)).to_string()),
    )
}

fn mb(bytes: u64) -> u64 {
    bytes >> 20
}

fn parse_leading_u64(s: &str) -> Option<(u64, &str)> {
    let trimmed = s.trim_start();
    let end = trimmed.bytes().take_while(|b| b.is_ascii_digit()).count();
    if end == 0 {
        return None;
    }
    let val = trimmed[..end].parse::<u64>().ok()?;
    Some((val, &trimmed[end..]))
}

fn parse_u64_after<'a>(s: &'a str, marker: &str) -> Option<(u64, &'a str)> {
    let idx = s.find(marker)?;
    parse_leading_u64(&s[idx + marker.len()..])
}

pub(super) fn parse_placed_line(line: &str) -> vesuvite_perf_format::v1::PlacedArenaStats {
    let mut stats = vesuvite_perf_format::v1::PlacedArenaStats::default();
    if line.trim().is_empty() {
        return stats;
    }
    if let Some((count, rest)) = parse_u64_after(line, "placed=") {
        stats.count = count;
        if let Some(after_slash) = rest.strip_prefix('/')
            && let Some((placed_mb, _)) = parse_leading_u64(after_slash)
        {
            stats.mb = placed_mb;
        }
    }
    if let Some((alive_count, rest)) = parse_u64_after(line, "alive ") {
        stats.alive_count = alive_count;
        if let Some((alive_mb, _)) = parse_u64_after(rest, "(") {
            stats.alive_mb = alive_mb;
        }
    }
    if let Some((made, rest)) = parse_u64_after(line, "since the start made ") {
        stats.made = made;
        if let Some((placed, _)) = parse_u64_after(rest, ", placed ") {
            stats.placed = placed;
        }
    }
    let in_flight = parse_u64_after(line, "over a list that may run ").map_or(0, |(v, _)| v);
    let left = parse_u64_after(line, "for a leave of the class ").map_or(0, |(v, _)| v);
    let released = parse_u64_after(line, "at a release ").map_or(0, |(v, _)| v);
    let reused = parse_u64_after(line, "at a reuse ").map_or(0, |(v, _)| v);
    stats.taken_out = in_flight.saturating_add(left).saturating_add(released).saturating_add(reused);
    stats.closes_nothing_sent = parse_u64_after(line, "closes with nothing sent ").map_or(0, |(v, _)| v);
    stats
}

fn vk_mem_pools_from_stats(m: &vesuvite_gpu_abi::VkMemoryStats) -> vesuvite_perf_format::v1::VkMemPools {
    use vesuvite_gpu_abi::MemoryPool;
    let pool_bytes = |p: MemoryPool| m.pool_pc[p as usize].saturating_add(m.pool_card[p as usize]);
    let other_bytes = pool_bytes(MemoryPool::Geometry)
        .saturating_add(pool_bytes(MemoryPool::FrameGen))
        .saturating_add(pool_bytes(MemoryPool::Sharpen))
        .saturating_add(pool_bytes(MemoryPool::Diagnostics));
    vesuvite_perf_format::v1::VkMemPools {
        streamed_mb: mb(pool_bytes(MemoryPool::Streamed)),
        textures_mb: mb(pool_bytes(MemoryPool::Textures)),
        copies_mb: mb(pool_bytes(MemoryPool::Copies)),
        fed_heap_mb: mb(pool_bytes(MemoryPool::FedHeap)),
        ray_tracing_mb: mb(pool_bytes(MemoryPool::RayTracing)),
        bind_mb: mb(pool_bytes(MemoryPool::Bind).saturating_add(pool_bytes(MemoryPool::Directory)).saturating_add(pool_bytes(MemoryPool::Set0))),
        upload_mb: mb(pool_bytes(MemoryPool::Upload)),
        read_back_mb: mb(pool_bytes(MemoryPool::ReadBack)),
        alias_pool_mb: mb(pool_bytes(MemoryPool::AliasPool)),
        other_mb: mb(other_bytes),
    }
}

#[allow(clippy::too_many_arguments)]
fn record_veprof_1hz_ops(
    id: u64,
    backend: &dyn HostBackend,
    mut poll_telemetry: impl FnMut(u64) -> Option<crate::cardzones::VkSubsystemTelemetry>,
    publish_header: impl FnMut(u64, vesuvite_perf_format::v1::RunHeader) -> vesuvite_perf_format::recorder::Publish,
    mut elapsed_for: impl FnMut(u64) -> Option<u64>,
    mut publish_memory: impl FnMut(u64, vesuvite_perf_format::v1::MemorySnapshot) -> vesuvite_perf_format::recorder::Publish,
    mut publish_subsystem: impl FnMut(
        u64,
        vesuvite_perf_format::v1::Set0UploadStats,
        vesuvite_perf_format::v1::LtoStats,
        &[(&str, u64, u64, u64, u64, u64, u64, u64)],
        vesuvite_perf_format::v1::TransferStats,
        u64,
    ) -> vesuvite_perf_format::recorder::Publish,
    mut publish_counters: impl FnMut(u64, u64) -> vesuvite_perf_format::recorder::Publish,
) {
    use vesuvite_perf_format::recorder::Publish;
    if elapsed_for(id).is_none() || !is_accepting_samples(id) {
        return;
    }
    let status = read_status_rss();
    let map = *LAST_MAP.lock().unwrap_or_else(|e| e.into_inner());
    let (pss_mb, anon_huge_mb, title_va_mb) =
        map.map_or((0, 0, 0), |m| (mb(m.smaps.pss), mb(m.smaps.anon_huge), mb(m.smaps.title_va)));
    let (vram_mb, vram_budget_mb, non_local_mb) = backend
        .video_memory_info()
        .map_or((0, 0, 0), |v| (mb(v.local_usage), mb(v.local_budget), mb(v.non_local_usage)));
    let (vkmem, slabs, slab_used_mb, slab_spare_mb, slab_spare_count) = match backend.memory_stats() {
        Some(m) => (
            Some(vk_mem_pools_from_stats(&m)),
            m.slab_count,
            mb(m.slab_used_bytes),
            mb(m.slab_spare_bytes),
            m.slab_spare_count,
        ),
        None => (None, 0, 0, 0, 0),
    };
    let placed = parse_placed_line(&crate::shadow::placed::line());
    let vk = poll_telemetry(id);
    let mut guard = VEPROF_STATS.lock().unwrap_or_else(|e| e.into_inner());
    let Some(session) = guard.as_mut() else {
        return;
    };
    if session.id != id
        || !session.accepting_samples
        || STATS_CAPTURE_ACTIVE_ID.load(Ordering::Acquire) != id
    {
        return;
    }
    if let Some(vk) = vk.as_ref()
        && !header_identity_complete(&session.header)
        && merge_identity(&mut session.header, vk)
    {
        session.header_rev = session.header_rev.saturating_add(1);
    }
    let [small_sends_count, small_sends_bytes, readbacks_count, readbacks_bytes] =
        session.transfers.current(read_raw_transfer_counters());
    let transfers = vesuvite_perf_format::v1::TransferStats {
        small_sends_count,
        small_sends_bytes,
        readbacks_count,
        readbacks_bytes,
    };
    if matches!(
        publish_pending_header_locked(session, false, publish_header),
        Some(Publish::Failed | Publish::Stale)
    ) {
        return;
    }
    let Some(ts) = elapsed_for(id) else {
        return;
    };
    let mem_res = publish_memory(
        id,
        vesuvite_perf_format::v1::MemorySnapshot {
            timestamp_ns: ts,
            rss_mb: mb(status.rss),
            pss_mb,
            anon_mb: mb(status.anon),
            anon_huge_mb,
            title_va_mb,
            vram_mb,
            vram_budget_mb,
            vkmem,
            slabs,
            slab_used_mb,
            slab_spare_mb,
            placed: Some(placed),
            non_local_mb,
            slab_spare_count,
        },
    );
    if matches!(mem_res, Publish::Failed | Publish::Stale) {
        return;
    }
    let sub_res = if let Some(vk) = vk {
        publish_subsystem(id, vk.set0, vk.lto, &vk.barriers, transfers, ts)
    } else {
        publish_subsystem(id, Default::default(), Default::default(), &[], transfers, ts)
    };
    if matches!(sub_res, Publish::Failed | Publish::Stale) {
        return;
    }
    let _ = publish_counters(id, ts);
}

fn record_veprof_1hz_with(
    id: u64,
    backend: &dyn HostBackend,
    poll_telemetry: impl FnMut(u64) -> Option<crate::cardzones::VkSubsystemTelemetry>,
    publish_header: impl FnMut(u64, vesuvite_perf_format::v1::RunHeader) -> vesuvite_perf_format::recorder::Publish,
) {
    use vesuvite_perf_format::recorder::{
        elapsed_ns_for, record_counters_for, record_memory_for, record_subsystem_for,
    };
    record_veprof_1hz_ops(
        id,
        backend,
        poll_telemetry,
        publish_header,
        elapsed_ns_for,
        record_memory_for,
        record_subsystem_for,
        record_counters_for,
    );
}

pub(crate) fn record_veprof_1hz(id: u64, backend: &dyn HostBackend) {
    #[cfg(target_os = "linux")]
    card_state::wanted();
    record_veprof_1hz_with(
        id,
        backend,
        crate::cardzones::poll_vk_telemetry,
        vesuvite_perf_format::recorder::update_header_for,
    );
}

fn format_summary(p: &StatusRss, map: Option<&MemoryMap>, c: &Counters) -> String {
    let scanned = |pick: fn(&SmapsTotals) -> u64| map.map_or_else(|| "pending".to_owned(), |m| mb(pick(&m.smaps)).to_string());
    let oldest = c.reclaim.oldest.map_or_else(|| "none".to_owned(), |o| o.to_string());
    let oldest_age = c.reclaim_backlog.oldest.map_or_else(|| "none".to_owned(), |o| format!("{:.1}", o.age().as_secs_f64()));
    let [boxed, object, pipeline, accel, buffer, image, heap] = c.reclaim.kinds;
    let vram = c.vram.map_or_else(
        || "vram_mb=n/a".to_owned(),
        |[usage, budget, non_local]| format!("vram_mb={} vram_budget_mb={} non_local_mb={}", mb(usage), mb(budget), mb(non_local)),
    );
    format!(
        "l0_memory: rss_mb={} pss_mb={} anon_mb={} shmem_mb={} file_mb={} swap_mb={} nvidia_mb={} \
         hostmem[card_mb={} pc_mb={} streamed_card_mb={} streamed_pc_mb={} streamed_free_mb={} {}] \
         pager[streamed_card_mb={} streamed_pc_mb={} streamed_free_mb={} xmem_phys_mb={} title_va_mb={}] \
         mips[kept_mb={} given_up_mb={}] \
         shadow[owned={}/{}mb windows={} taken={}/{}mb uploaded={}/{}mb placed_tex={}] \
         pipelines[containers={}/{}mb translations={}/{}mb] \
         reclaim[waiting={} listed={} queued={} live={} oldest={} oldest_s={} frontier={} boxed={} object={} pipeline={} accel={} buffer={} image={} heap={}] \
         {}",
        mb(p.rss),
        scanned(|s| s.pss),
        mb(p.anon),
        mb(p.shmem),
        mb(p.file),
        mb(p.swap),
        scanned(|s| s.nvidia),
        mb(c.card),
        mb(c.pc),
        mb(c.streamed_card),
        mb(c.streamed_pc),
        mb(c.streamed_free),
        vram,
        mb(c.streamed_card),
        mb(c.streamed_pc),
        mb(c.streamed_free),
        scanned(|s| s.xmem_phys),
        scanned(|s| s.title_va),
        mb(c.mips[0]),
        mb(c.mips[1]),
        c.owned[0],
        mb(c.owned[1]),
        c.owned[2],
        c.taken[0],
        mb(c.taken[1]),
        c.uploaded[0],
        mb(c.uploaded[1]),
        c.placed_textures,
        c.kept[0],
        mb(c.kept[1]),
        c.kept[2],
        mb(c.kept[3]),
        c.reclaim.waiting,
        c.reclaim_backlog.listed,
        c.reclaim_backlog.queued,
        c.reclaim.live,
        oldest,
        oldest_age,
        c.reclaim.frontier(),
        boxed,
        object,
        pipeline,
        accel,
        buffer,
        image,
        heap,
        format_vkmem(c.vkmem.as_ref(), c.vram.map(|[usage, ..]| usage)),
    )
}

/// The title's largest mappings as `start+size_mb:rss_mb/huge_mb`, those holding anything.
fn format_title_top(top: &[MapSpan]) -> String {
    let named: Vec<String> =
        top.iter().filter(|m| m.rss != 0).map(|m| format!("{:#x}+{}mb:{}/{}", m.start, mb(m.len), mb(m.rss), mb(m.huge))).collect();
    if named.is_empty() { "none".to_owned() } else { named.join(",") }
}

fn format_smaps(m: &MemoryMap) -> String {
    let s = &m.smaps;
    format!(
        "l0_smaps: {} mappings in {:.0} ms: rss_mb={} pss_mb={} anon_mb={} shmem_mb={} file_mb={} swap_mb={} \
         xmem_phys_mb={} title_va_mb={} title_image_mb={} title_shared_mb={} title_anon_mb={} gpu_driver_mb={} nvidia_mb={} \
         anon_heap_mb={} our_heap_mb={} files_mb={} rest_mb={} anon_huge_mb={} title_huge_mb={} heap_huge_mb={} title_top[{}]",
        s.mappings,
        m.elapsed_ms,
        mb(m.process.rss),
        mb(s.pss),
        mb(m.process.anon),
        mb(m.process.shmem),
        mb(m.process.file),
        mb(m.process.swap),
        mb(s.xmem_phys),
        mb(s.title_va),
        mb(s.title_image),
        mb(s.title_shared),
        mb(s.title_anon),
        mb(s.gpu_driver),
        mb(s.nvidia),
        mb(s.anon_heap),
        mb(s.our_heap),
        mb(s.files),
        mb(s.rest),
        mb(s.anon_huge),
        mb(s.title_huge),
        mb(s.heap_huge),
        format_title_top(&s.title_top),
    )
}

/// Since the start: title copies by zero-copy slabs and by shadow copies, the lookups each gate stopped, and the section imports.
fn format_zero_copy(on: bool, r: &crate::titleslab::ZeroCopyReport) -> String {
    let stopped: Vec<String> = crate::titleslab::Gate::ALL.iter().zip(&r.stopped).map(|(g, n)| format!("{}={n}", g.name())).collect();
    format!(
        "zero_copy: enabled={on} slab[ops={} mb={}] fallback[ops={} mb={}] stopped[{}] imports[ok={} failed={} unimported={} again={}]",
        r.zero_ops,
        mb(r.zero_bytes),
        r.fallback_ops,
        mb(r.fallback_bytes),
        stopped.join(" "),
        r.imports,
        r.import_failures,
        r.unimports,
        r.reimports,
    )
}

static LAST_X1_SUM: AtomicU64 = AtomicU64::new(0);

pub(super) fn x1_line() -> Option<String> {
    x1_line_from(&LAST_X1_SUM, &vesuvite_core::faults::snapshot_nonzero())
}

fn x1_line_from(last_sum: &AtomicU64, rows: &[vesuvite_core::faults::FaultEntry]) -> Option<String> {
    let sum = rows.iter().fold(0u64, |acc, r| acc.saturating_add(r.count));
    if sum == 0 || last_sum.fetch_max(sum, Ordering::AcqRel) >= sum {
        return None;
    }
    Some(vesuvite_core::faults::format_compact_line(rows))
}

#[cfg(test)]
mod x1_tests {
    use super::*;
    use vesuvite_core::faults::{FaultEntry, FaultKind};

    fn row(count: u64) -> FaultEntry {
        FaultEntry { kind: FaultKind::Fault, subsystem: "gpu", name: "probe", what: "", count }
    }

    #[test]
    fn x1_line_is_none_until_a_counter_moves_then_once_per_change() {
        let last = AtomicU64::new(0);
        assert_eq!(x1_line_from(&last, &[]), None);
        assert_eq!(x1_line_from(&last, &[row(1)]).as_deref(), Some("gpu.probe=1"));
        assert_eq!(x1_line_from(&last, &[row(1)]), None);
        assert_eq!(x1_line_from(&last, &[row(2)]).as_deref(), Some("gpu.probe=2"));
        assert_eq!(x1_line_from(&last, &[row(2)]), None);
    }

    #[test]
    fn x1_line_never_moves_back_for_a_stale_lower_sum() {
        let last = AtomicU64::new(0);
        assert_eq!(x1_line_from(&last, &[row(5)]).as_deref(), Some("gpu.probe=5"));
        assert_eq!(x1_line_from(&last, &[row(3)]), None, "a stalled drain's lower total is not re-emitted");
        assert_eq!(last.load(Ordering::Relaxed), 5, "a lower total never moves the published sum back");
        assert_eq!(x1_line_from(&last, &[row(5)]), None);
        assert_eq!(x1_line_from(&last, &[row(6)]).as_deref(), Some("gpu.probe=6"));
    }
}

#[cfg(test)]
mod l0_tests {
    use super::*;

    #[test]
    fn claim_arms_the_first_memory_tick_then_fires_every_period() {
        let slot = AtomicU64::new(0);
        let fires = |now: u64| claim(&slot, now, MEMORY_LINES_EVERY_MS).is_some_and(|due| due != 0);
        assert!(!fires(500), "the first call only arms the timer");
        assert!(!fires(10_499));
        assert!(fires(10_500));
        assert!(!fires(10_501));
        assert!(fires(20_500));
    }

    #[test]
    fn smaps_claim_fires_on_the_first_tick_then_every_thirty_seconds() {
        let slot = AtomicU64::new(0);
        assert_eq!(claim(&slot, 10_000, SMAPS_EVERY_MS), Some(0));
        assert_eq!(claim(&slot, 20_000, SMAPS_EVERY_MS), None);
        assert_eq!(claim(&slot, 39_999, SMAPS_EVERY_MS), None);
        assert_eq!(claim(&slot, 40_000, SMAPS_EVERY_MS), Some(40_000));
        assert_eq!(claim(&slot, 50_000, SMAPS_EVERY_MS), None);
    }

    #[test]
    fn map_kind_orders_memfd_and_devices_before_title_addresses() {
        assert_eq!(map_kind(0x1000_0000, "/memfd:xmem-phys (deleted)"), MapKind::XmemPhys);
        assert_eq!(map_kind(0x1000_0000, "/memfd:vesuvite_xmem (deleted)"), MapKind::XmemPhys);
        assert_eq!(map_kind(0x1000_0000, "/dev/nvidia0"), MapKind::GpuDriver);
        assert_eq!(map_kind(0x7f00_0000_0000, "/dev/dri/renderD128"), MapKind::GpuDriver);
        assert_eq!(map_kind(0x1000_0000, ""), MapKind::TitleVa);
        assert_eq!(map_kind(1 << 40, ""), MapKind::AnonHeap);
        assert_eq!(map_kind(1 << 40, "[heap]"), MapKind::AnonHeap);
        assert_eq!(map_kind(1 << 40, "/usr/lib/libc.so.6"), MapKind::File);
        assert_eq!(["[anon:mimalloc]", "[stack]", "[anon:thread]", "/memfd:other (deleted)"].map(|path| map_kind(1 << 40, path)), [MapKind::OurHeap, MapKind::Rest, MapKind::Rest, MapKind::Rest]);
    }

    #[test]
    fn is_nvidia_matches_paths_in_any_case() {
        assert!(is_nvidia("/dev/nvidiactl"));
        assert!(is_nvidia("/usr/lib/x86_64-linux-gnu/libnvidia-glcore.so.570"));
        assert!(is_nvidia("/usr/lib/libNVIDIA-ml.so"));
        assert!(is_nvidia("/dev/nvidia-uvm"));
        assert!(!is_nvidia("/usr/lib/libc.so.6"));
        assert!(!is_nvidia(""));
    }

    #[test]
    fn parse_smaps_sums_resident_bytes_by_kind_and_nvidia() {
        let text = "\
7f0000000000-7f0000100000 rw-s 00000000 00:01 123 /memfd:xmem-phys (deleted)
Size:               1024 kB
Rss:                 512 kB
Pss:                 500 kB
7f0000200000-7f0000300000 rw-s 00000000 00:01 124 /memfd:xmem-phys (deleted)
Size:               1024 kB
Rss:                 256 kB
Pss:                 200 kB
10000000-10100000 rw-p 00000000 00:00 0
Size:               1024 kB
Rss:                 100 kB
Pss:                 100 kB
AnonHugePages:        64 kB
7f1000000000-7f1000001000 rw-p 00000000 00:00 0 [heap]
Size:                  4 kB
Rss:                   4 kB
Pss:                   4 kB
7f2000000000-7f2000001000 r--p 00000000 08:01 9 /usr/lib/libc.so.6
Rss:                   4 kB
Pss:                   2 kB
7f2100000000-7f2100002000 r-xp 00000000 08:01 10 /usr/lib/libnvidia-glcore.so.570
Rss:                  16 kB
Pss:                   8 kB
7f3000000000-7f3000001000 rw-s 00000000 00:05 9 /dev/nvidiactl
Rss:                   8 kB
Pss:                   8 kB
VmFlags: rd wr
";
        assert_eq!(
            parse_smaps(text),
            SmapsTotals {
                pss: 822 << 10,
                xmem_phys: 768 << 10,
                title_va: 100 << 10,
                title_anon: 100 << 10,
                gpu_driver: 8 << 10,
                nvidia: 24 << 10,
                anon_heap: 4 << 10,
                files: 20 << 10,
                anon_huge: 64 << 10,
                title_huge: 64 << 10,
                title_top: [MapSpan { start: 0x1000_0000, len: 0x10_0000, rss: 100 << 10, huge: 64 << 10 }, MapSpan::default(), MapSpan::default(), MapSpan::default()],
                mappings: 7,
                ..SmapsTotals::default()
            }
        );
        assert_eq!(parse_smaps(""), SmapsTotals::default());
        assert_eq!(parse_smaps("Rss: 100 kB\nPss: 50 kB\nnonsense\n"), SmapsTotals::default());
    }

    #[test]
    fn parse_smaps_splits_the_title_by_region_and_reads_huge_pages() {
        let map = |start: u64, perms: &str, path: &str, rss: u64, huge: u64| {
            format!("{start:x}-{:x} {perms} 00000000 00:00 0 {path}\nSize: 9999 kB\nRss: {rss} kB\nPss: {rss} kB\nAnonHugePages: {huge} kB\n", start + (8 << 20))
        };
        let text = [
            map(0x1_0000_0000, "rw-p", "", 4096, 2048),
            map(0x2_0000_0000, "rw-s", "/dev/zero (deleted)", 1024, 0),
            map(0x3_0000_0000, "r-xp", "/games/title.exe", 512, 0),
            map(0x4_0000_0000, "rw-p", "", 8192, 8192),
            map(0x5_0000_0000, "rw-p", "", 64, 0),
            map(0x6_0000_0000, "rw-p", "", 128, 0),
            map(1 << 41, "rw-p", "", 256, 128),
        ]
        .concat();
        let totals = parse_smaps(&text);
        assert_eq!((totals.title_anon, totals.title_shared, totals.title_image), ((4096 + 8192 + 64 + 128) << 10, 1024 << 10, 512 << 10));
        assert_eq!(totals.title_va, totals.title_anon + totals.title_shared + totals.title_image);
        assert_eq!((totals.title_huge, totals.heap_huge, totals.anon_huge), (10_240 << 10, 128 << 10, 10_368 << 10));
        let top: Vec<(u64, u64)> = totals.title_top.iter().map(|m| (m.start, m.huge)).collect();
        assert_eq!(top, [(0x4_0000_0000, 8192 << 10), (0x1_0000_0000, 2048 << 10), (0x2_0000_0000, 0), (0x3_0000_0000, 0)]);
        assert_eq!(totals.title_top[0].len, 8 << 20);
        let line = format_title_top(&totals.title_top);
        assert_eq!(line, "0x400000000+8mb:8/8,0x100000000+8mb:4/2,0x200000000+8mb:1/0,0x300000000+8mb:0/0");
        assert_eq!(format_title_top(&[MapSpan::default(); TITLE_TOP]), "none");
    }

    #[test]
    fn zero_copy_line_names_the_gates_and_imports() {
        let report = crate::titleslab::ZeroCopyReport {
            zero_ops: 12,
            zero_bytes: 5 << 20,
            fallback_ops: 3,
            fallback_bytes: 2 << 20,
            stopped: [1, 2, 3, 4, 5],
            imports: 6,
            import_failures: 7,
            unimports: 8,
            reimports: 9,
        };
        assert_eq!(
            format_zero_copy(true, &report),
            "zero_copy: enabled=true slab[ops=12 mb=5] fallback[ops=3 mb=2] stopped[off=1 no_view=2 no_slab=3 beyond=4 chunk=5] \
             imports[ok=6 failed=7 unimported=8 again=9]"
        );
        assert!(format_zero_copy(false, &Default::default()).starts_with("zero_copy: enabled=false slab[ops=0 mb=0]"));
    }

    #[test]
    fn parse_status_rss_reads_proc_status() {
        let status = "Name:\tvesuvite\nVmRSS:\t   900 kB\nRssAnon:\t    1832 kB\nRssFile:\t     100 kB\nRssShmem:\t       8 kB\nVmSwap:\t       5 kB\n";
        assert_eq!(
            parse_status_rss(status),
            StatusRss { rss: 900 << 10, anon: 1832 << 10, file: 100 << 10, shmem: 8 << 10, swap: 5 << 10 }
        );
        assert_eq!(parse_status_rss(""), StatusRss::default());
    }

    #[test]
    fn indirect_line_names_the_tripwires_per_frame() {
        let mut t = vesuvite_gpu_abi::IndirectTripwires { counted: 120, max_gt1: 60, max_peak: 4, dropped_counted_dispatch: 2, ..Default::default() };
        let mut words = [0u32; vesuvite_gpu_abi::INDIRECT_BUDGET_WORDS];
        words[0] = vesuvite_gpu_abi::INDIRECT_BUDGET;
        words[7] = 1;
        words[8] = 70_000;
        words[9] = 0x2dc3_64df;
        t.note_budget_words(&words);
        let line = format_indirect(&t, 60.0);
        for key in [
            "indirect_stats:", "ind_counted=2.0", "ind_max_gt1=1.0", "ind_max_peak=4", "counted_dispatch=2", "count_missing=0",
            "peak=134217728", "exhausted=1", "of=134217728", "over=1", "largest_x=70000", "tag=2dc364df",
        ] {
            assert!(line.contains(key), "{key} missing from {line}");
        }
    }

    #[test]
    fn query_line_names_every_reason() {
        let r = crate::query::Release {
            begins: 120,
            ends: 120,
            resolves: 60,
            segments: 240,
            old: [1, 2, 3, 4],
            twice: 5,
            some_dropped: 6,
            refused: 7,
            no_copy: 8,
            beyond: 9,
            sums_failed: 10,
            deepest: 3,
            ..Default::default()
        };
        assert!(r.dishonest());
        let line = format_query(&r, &vesuvite_gpu_abi::QueryRefusals { writes: 11, host_reads: 12 }, 60.0);
        for key in [
            "query_stats:", "begins=2.0", "resolves=1.0", "segments=4.0", "deepest=3", "open_at_close=1", "unbegun=2",
            "none_drawn=3", "no_slot=4", "begun_twice=5", "some_dropped=6", "refused=7", "no_copy=8", "beyond=9",
            "sums_failed=10", "writes=11", "host_reads=12",
        ] {
            assert!(line.contains(key), "{key} missing from {line}");
        }
        assert!(!crate::query::Release { begins: 1, ends: 1, resolves: 1, ..Default::default() }.dishonest());
    }

    #[test]
    fn summary_line_names_every_attribution_group() {
        let process = StatusRss { rss: 13_700 << 20, anon: 6_000 << 20, file: 500 << 20, shmem: 7_000 << 20, swap: 0 };
        let map = MemoryMap {
            process,
            smaps: SmapsTotals { pss: 13_600 << 20, nvidia: 900 << 20, xmem_phys: 6_200 << 20, title_va: 100 << 20, ..SmapsTotals::default() },
            elapsed_ms: 12.0,
        };
        let counters = Counters {
            card: 4_000 << 20,
            vram: Some([5_000 << 20, 8_000 << 20, 300 << 20]),
            vkmem: Some({
                let mut m = vesuvite_gpu_abi::VkMemoryStats {
                    imported_count: 2,
                    imported_bytes: 64 << 20,
                    slab_count: 5,
                    slab_bytes: 640 << 20,
                    slab_used_bytes: 400 << 20,
                    slab_spare_count: 1,
                    slab_spare_bytes: 128 << 20,
                    ..Default::default()
                };
                m.pool_card[vesuvite_gpu_abi::MemoryPool::Textures as usize] = 3_000 << 20;
                m.slab_groups[1] = [128 << 20, 90 << 20];
                m.slab_groups[5] = [40 << 20, 10 << 20];
                m.pool_pc[vesuvite_gpu_abi::MemoryPool::Copies as usize] = 64 << 20;
                m.pool_pc[vesuvite_gpu_abi::MemoryPool::Upload as usize] = 36 << 20;
                m
            }),
            reclaim: crate::reclaim::EpochReport {
                waiting: 965,
                live: 617,
                oldest: Some(3),
                serial: 700,
                kinds: [900, 1, 2, 3, 4, 50, 5],
            },
            reclaim_backlog: crate::reclaim::Backlog {
                listed: 900,
                queued: 65,
                oldest: None,
            },
            ..Counters::default()
        };
        let line = format_summary(&process, Some(&map), &counters);
        for key in [
            "l0_memory:", "rss_mb=13700", "pss_mb=13600", "anon_mb=6000", "shmem_mb=7000", "file_mb=500", "nvidia_mb=900",
            "hostmem[card_mb=4000", "vram_mb=5000", "vram_budget_mb=8000", "non_local_mb=300", "pager[", "xmem_phys_mb=6200",
            "title_va_mb=100", "mips[", "shadow[", "pipelines[", "reclaim[waiting=965 listed=900 queued=65 live=617 oldest=3 oldest_s=none frontier=3 boxed=900 object=1 pipeline=2 accel=3 buffer=4 image=50 heap=5]",
            "vkmem[pool_pc_mb=100 pool_card_mb=3000 imported=2/64mb slabs=5/640mb slab_used_mb=400 slab_spare=1/128mb pools_pc_card_mb=Textures=0/3000,Copies=64/0,Upload=36/0]",
            "slabs_mb[buffers=0/0 images=90/128 streamed_small=0/0 streamed_large=0/0 mapped=0/0 ram=10/40] card_unused_mb=38 driver_mb=1962",
        ] {
            assert!(line.contains(key), "{key} missing from {line}");
        }
        let pending = format_summary(&process, None, &Counters::default());
        assert!(
            pending.contains("pss_mb=pending")
                && pending.contains("nvidia_mb=pending")
                && pending.contains("vram_mb=n/a")
                && pending.contains("vkmem[n/a]")
                && pending.contains(
                    "reclaim[waiting=0 listed=0 queued=0 live=0 oldest=none oldest_s=none frontier=1 boxed=0 object=0 pipeline=0 accel=0 buffer=0 image=0 heap=0]"
                ),
            "{pending}"
        );
        let smaps = format_smaps(&map);
        assert!(
            smaps.starts_with("l0_smaps:")
                && smaps.contains("pss_mb=13600")
                && smaps.contains("nvidia_mb=900")
                && smaps.contains("gpu_driver_mb=0")
                && smaps.contains("title_image_mb=0 title_shared_mb=0 title_anon_mb=0")
                && smaps.contains("anon_huge_mb=0 title_huge_mb=0 heap_huge_mb=0 title_top[none]"),
            "{smaps}"
        );
    }

    #[test]
    fn parse_placed_line_empty_and_populated() {
        let empty = parse_placed_line("");
        assert_eq!(empty, vesuvite_perf_format::v1::PlacedArenaStats::default());
        let sample = "; placed arenas: placed=12/384MB, alive 15 (480 MB); since the start made 40, placed 35, not placed 5, taken out for a write lock over a list that may run 3, for a leave of the class 4, at a release 7, at a reuse 2, unmappings failed 1; closes with nothing sent 99";
        let parsed = parse_placed_line(sample);
        assert_eq!(parsed.count, 12);
        assert_eq!(parsed.mb, 384);
        assert_eq!(parsed.alive_count, 15);
        assert_eq!(parsed.alive_mb, 480);
        assert_eq!(parsed.made, 40);
        assert_eq!(parsed.placed, 35);
        assert_eq!(parsed.taken_out, 16);
        assert_eq!(parsed.closes_nothing_sent, 99);
    }

    #[test]
    fn vk_stats_on_is_false_when_both_disabled() {
        let _lock = crate::cardzones::veprof_test_lock();
        if !vk_stats_log_enabled() && vesuvite_perf_format::recorder::session_id() == 0 {
            assert!(!vk_stats_on());
        }
    }
}

#[cfg(test)]
mod veprof_stats_tests {
    use super::*;
    use crate::cardzones::VkSubsystemTelemetry;
    use std::fs::{self, OpenOptions};
    use std::path::PathBuf;
    use std::sync::atomic::AtomicUsize;
    use vesuvite_perf_format::recorder::{
        CaptureError, Publish, RecorderGuard, begin_drain_for, finish_for, prepare_file, session_id,
    };
    use vesuvite_perf_format::{read_capture_file, v1};

    static TEMP_SEQ: AtomicU64 = AtomicU64::new(0);
    static TEST_BACKEND: OnceLock<&'static MockDomainBackend> = OnceLock::new();

    fn mock_backend() -> &'static MockDomainBackend {
        *TEST_BACKEND.get_or_init(|| MockDomainBackend::new([0, 1, 2], true, false))
    }

    fn ignore_fault(_err: CaptureError) {}

    fn reset_raw_transfer_counters() {
        COPY_STAT_SMALL_SEND_CNT.store(0, Ordering::Relaxed);
        COPY_STAT_SMALL_SEND_BYTES.store(0, Ordering::Relaxed);
        COPY_STAT_READBACK_CNT.store(0, Ordering::Relaxed);
        COPY_STAT_READBACK_BYTES.store(0, Ordering::Relaxed);
    }

    fn snapshot_session_transfers(id: u64) -> Option<(u64, u64, u64, u64)> {
        let guard = VEPROF_STATS.lock().unwrap_or_else(|e| e.into_inner());
        let session = guard.as_ref()?;
        if session.id != id {
            return None;
        }
        let [sc, sb, rc, rb] = session.transfers.current(read_raw_transfer_counters());
        Some((sc, sb, rc, rb))
    }

    struct StatsTestEnv {
        _lock: std::sync::MutexGuard<'static, ()>,
        saved_flags: u8,
    }

    impl StatsTestEnv {
        fn new() -> Self {
            let lock = crate::cardzones::veprof_test_lock();
            let saved_flags = vk_stats_flags();
            let active = session_id();
            if active != 0 {
                let _ = finish_for(active, "test_pre_cleanup");
            }
            *VEPROF_STATS.lock().unwrap_or_else(|e| e.into_inner()) = None;
            HEADER_ENRICHED_SESSION.store(0, Ordering::Release);
            VK_STATS_FLAGS.store(saved_flags & !VK_STATS_CAPTURE_BIT, Ordering::Release);
            reset_raw_transfer_counters();
            crate::cardzones::register_vk_telemetry_provider(Box::new(|_| None));
            Self { _lock: lock, saved_flags }
        }

        fn set_log_enabled(&self, enabled: bool) {
            if enabled {
                VK_STATS_FLAGS.fetch_or(VK_STATS_INIT_BIT | VK_STATS_LOG_BIT, Ordering::Release);
            } else {
                VK_STATS_FLAGS.fetch_and(!VK_STATS_LOG_BIT, Ordering::Release);
            }
        }
    }

    impl Drop for StatsTestEnv {
        fn drop(&mut self) {
            let active = session_id();
            if active != 0 {
                let _ = finish_for(active, "test_post_cleanup");
            }
            *VEPROF_STATS.lock().unwrap_or_else(|e| e.into_inner()) = None;
            HEADER_ENRICHED_SESSION.store(0, Ordering::Release);
            VK_STATS_FLAGS.store(self.saved_flags, Ordering::Release);
            reset_raw_transfer_counters();
            crate::cardzones::register_vk_telemetry_provider(Box::new(|_| None));
        }
    }

    struct TempCaptureDir {
        path: PathBuf,
    }

    impl TempCaptureDir {
        fn new(tag: &str) -> Self {
            let seq = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!(
                "vesuvite_gpu_stats_{tag}_{}_{}",
                std::process::id(),
                seq
            ));
            fs::create_dir_all(&path).expect("create temp capture dir");
            Self { path }
        }

        fn join(&self, name: &str) -> PathBuf {
            self.path.join(name)
        }
    }

    impl Drop for TempCaptureDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.path);
        }
    }

    fn base_header(tag: &str) -> v1::RunHeader {
        v1::RunHeader {
            git_commit: format!("sha-{tag}"),
            display_mode: "fullscreen".to_owned(),
            build_profile: "test".to_owned(),
            ..Default::default()
        }
    }

    fn start_real_session(dir: &TempCaptureDir, name: &str, header: v1::RunHeader) -> (u64, PathBuf, RecorderGuard) {
        let path = dir.join(name);
        let file = OpenOptions::new().write(true).create_new(true).open(&path).expect("claim capture file");
        let prepared = prepare_file(file, path.clone(), header.clone(), ignore_fault).expect("prepare capture");
        let id = prepared.session_id();
        begin_veprof_stats(id, header);
        let guard = prepared.activate().expect("activate capture");
        (id, path, guard)
    }

    fn finish_real_session(id: u64, guard: RecorderGuard) {
        freeze_veprof_stats(id);
        let drain = begin_drain_for(id).expect("begin drain for active session");
        end_veprof_stats(id);
        drain.finish("test").expect("finish drain");
        drop(guard);
    }

    #[test]
    fn veprof_transfers_are_local_with_and_without_log_swaps() {
        let env = StatsTestEnv::new();
        let dir = TempCaptureDir::new("transfers_local");

        env.set_log_enabled(false);
        assert!(!vk_stats_log_enabled());
        assert!(!vk_stats_on());

        COPY_STAT_SMALL_SEND_CNT.store(5, Ordering::Relaxed);
        COPY_STAT_SMALL_SEND_BYTES.store(500, Ordering::Relaxed);
        COPY_STAT_READBACK_CNT.store(2, Ordering::Relaxed);
        COPY_STAT_READBACK_BYTES.store(200, Ordering::Relaxed);

        let id_a = 101;
        begin_veprof_stats(id_a, base_header("no-log-a"));
        assert!(vk_stats_on());
        assert!(!vk_stats_log_enabled());
        assert_eq!(snapshot_session_transfers(id_a), Some((0, 0, 0, 0)));

        COPY_STAT_SMALL_SEND_CNT.fetch_add(3, Ordering::Relaxed);
        COPY_STAT_SMALL_SEND_BYTES.fetch_add(300, Ordering::Relaxed);
        COPY_STAT_READBACK_CNT.fetch_add(1, Ordering::Relaxed);
        COPY_STAT_READBACK_BYTES.fetch_add(64, Ordering::Relaxed);
        assert_eq!(snapshot_session_transfers(id_a), Some((3, 300, 1, 64)));
        assert_eq!(snapshot_session_transfers(id_a), Some((3, 300, 1, 64)));

        COPY_STAT_SMALL_SEND_CNT.fetch_add(2, Ordering::Relaxed);
        COPY_STAT_SMALL_SEND_BYTES.fetch_add(128, Ordering::Relaxed);
        assert_eq!(snapshot_session_transfers(id_a), Some((5, 428, 1, 64)));

        freeze_veprof_stats(id_a);
        assert!(!vk_stats_on());
        end_veprof_stats(id_a);
        assert!(!vk_stats_on());

        let id_b = 102;
        begin_veprof_stats(id_b, base_header("no-log-b"));
        assert!(vk_stats_on());
        assert_eq!(snapshot_session_transfers(id_b), Some((0, 0, 0, 0)));
        COPY_STAT_READBACK_CNT.fetch_add(4, Ordering::Relaxed);
        COPY_STAT_READBACK_BYTES.fetch_add(1024, Ordering::Relaxed);
        assert_eq!(snapshot_session_transfers(id_b), Some((0, 0, 4, 1024)));

        freeze_veprof_stats(id_a);
        end_veprof_stats(id_a);
        assert!(vk_stats_on());
        assert_eq!(snapshot_session_transfers(id_b), Some((0, 0, 4, 1024)));
        end_veprof_stats(id_b);
        assert!(!vk_stats_on());

        env.set_log_enabled(true);
        assert!(vk_stats_log_enabled());
        assert!(vk_stats_on());
        reset_raw_transfer_counters();

        COPY_STAT_SMALL_SEND_CNT.fetch_add(7, Ordering::Relaxed);
        COPY_STAT_SMALL_SEND_BYTES.fetch_add(700, Ordering::Relaxed);
        COPY_STAT_READBACK_CNT.fetch_add(3, Ordering::Relaxed);
        COPY_STAT_READBACK_BYTES.fetch_add(300, Ordering::Relaxed);

        let (rec_a, path_a, guard_a) = start_real_session(&dir, "log_a.veprof", base_header("log-a"));
        record_veprof_1hz(rec_a, mock_backend());

        COPY_STAT_SMALL_SEND_CNT.fetch_add(2, Ordering::Relaxed);
        COPY_STAT_SMALL_SEND_BYTES.fetch_add(250, Ordering::Relaxed);
        COPY_STAT_READBACK_CNT.fetch_add(1, Ordering::Relaxed);
        COPY_STAT_READBACK_BYTES.fetch_add(96, Ordering::Relaxed);
        assert_eq!(snapshot_session_transfers(rec_a), Some((2, 250, 1, 96)));

        assert_eq!(take_transfer_log_window(Some(rec_a)), (9, 950, 4, 396));
        assert_eq!(snapshot_session_transfers(rec_a), Some((2, 250, 1, 96)));

        COPY_STAT_SMALL_SEND_CNT.fetch_add(1, Ordering::Relaxed);
        COPY_STAT_SMALL_SEND_BYTES.fetch_add(50, Ordering::Relaxed);
        COPY_STAT_READBACK_CNT.fetch_add(2, Ordering::Relaxed);
        COPY_STAT_READBACK_BYTES.fetch_add(104, Ordering::Relaxed);
        record_veprof_1hz(rec_a, mock_backend());
        assert_eq!(take_transfer_log_window(Some(rec_a)), (1, 50, 2, 104));
        assert_eq!(snapshot_session_transfers(rec_a), Some((3, 300, 3, 200)));

        COPY_STAT_SMALL_SEND_CNT.fetch_add(4, Ordering::Relaxed);
        COPY_STAT_SMALL_SEND_BYTES.fetch_add(400, Ordering::Relaxed);
        freeze_veprof_stats(rec_a);
        assert!(vk_stats_log_enabled());
        assert!(vk_stats_on());
        assert_eq!(take_transfer_log_window(None), (4, 400, 0, 0));

        let drain_a = begin_drain_for(rec_a).expect("drain a");
        end_veprof_stats(rec_a);
        drain_a.finish("test").expect("finish a");
        drop(guard_a);

        let decoded_a = read_capture_file(&path_a).expect("read capture a");
        assert!(decoded_a.finished);
        assert_eq!(decoded_a.capture.memory_snapshots.len(), 2);
        assert_eq!(decoded_a.capture.subsystem_snapshots.len(), 2);
        assert_eq!(decoded_a.capture.counter_samples.len(), 2);
        for i in 0..2 {
            let ts = decoded_a.capture.memory_snapshots[i].timestamp_ns;
            assert_eq!(decoded_a.capture.subsystem_snapshots[i].timestamp_ns, ts);
            assert_eq!(decoded_a.capture.counter_samples[i].timestamp_ns, ts);
        }
        assert_eq!(
            decoded_a.capture.subsystem_snapshots[0].transfers,
            Some(v1::TransferStats {
                small_sends_count: 0,
                small_sends_bytes: 0,
                readbacks_count: 0,
                readbacks_bytes: 0,
            })
        );
        assert_eq!(
            decoded_a.capture.subsystem_snapshots[1].transfers,
            Some(v1::TransferStats {
                small_sends_count: 3,
                small_sends_bytes: 300,
                readbacks_count: 3,
                readbacks_bytes: 200,
            })
        );

        COPY_STAT_SMALL_SEND_CNT.fetch_add(10, Ordering::Relaxed);
        COPY_STAT_SMALL_SEND_BYTES.fetch_add(1000, Ordering::Relaxed);
        COPY_STAT_READBACK_CNT.fetch_add(5, Ordering::Relaxed);
        COPY_STAT_READBACK_BYTES.fetch_add(500, Ordering::Relaxed);

        let (rec_b, path_b, guard_b) = start_real_session(&dir, "log_b.veprof", base_header("log-b"));
        assert_eq!(snapshot_session_transfers(rec_b), Some((0, 0, 0, 0)));
        COPY_STAT_SMALL_SEND_CNT.fetch_add(6, Ordering::Relaxed);
        COPY_STAT_SMALL_SEND_BYTES.fetch_add(600, Ordering::Relaxed);
        assert_eq!(take_transfer_log_window(Some(rec_b)), (16, 1600, 5, 500));
        COPY_STAT_READBACK_CNT.fetch_add(1, Ordering::Relaxed);
        COPY_STAT_READBACK_BYTES.fetch_add(64, Ordering::Relaxed);
        record_veprof_1hz(rec_b, mock_backend());
        assert_eq!(take_transfer_log_window(Some(rec_b)), (0, 0, 1, 64));
        COPY_STAT_SMALL_SEND_CNT.fetch_add(2, Ordering::Relaxed);
        COPY_STAT_SMALL_SEND_BYTES.fetch_add(200, Ordering::Relaxed);
        assert_eq!(take_transfer_log_window(Some(rec_a)), (2, 200, 0, 0));
        assert_eq!(snapshot_session_transfers(rec_b), Some((6, 600, 1, 64)));
        finish_real_session(rec_b, guard_b);

        let decoded_b = read_capture_file(&path_b).expect("read capture b");
        assert_eq!(decoded_b.capture.subsystem_snapshots.len(), 1);
        assert_eq!(
            decoded_b.capture.subsystem_snapshots[0].transfers,
            Some(v1::TransferStats {
                small_sends_count: 6,
                small_sends_bytes: 600,
                readbacks_count: 1,
                readbacks_bytes: 64,
            })
        );

        env.set_log_enabled(false);
        let id_rollback = 203;
        begin_veprof_stats(id_rollback, base_header("rollback"));
        assert!(vk_stats_on());
        end_veprof_stats(id_rollback);
        assert!(!vk_stats_on());
    }

    #[test]
    fn veprof_transfer_components_can_straddle_a_snapshot() {
        let env = StatsTestEnv::new();
        env.set_log_enabled(true);

        let id1 = 301;
        begin_veprof_stats(id1, base_header("straddle-tick"));
        let t0 = snapshot_session_transfers(id1).unwrap();
        assert_eq!(t0, (0, 0, 0, 0));

        COPY_STAT_SMALL_SEND_CNT.fetch_add(1, Ordering::Relaxed);
        let t1 = snapshot_session_transfers(id1).unwrap();
        assert_eq!(t1, (1, 0, 0, 0));

        COPY_STAT_SMALL_SEND_BYTES.fetch_add(256, Ordering::Relaxed);
        let t2 = snapshot_session_transfers(id1).unwrap();
        assert_eq!(t2, (1, 256, 0, 0));

        COPY_STAT_READBACK_CNT.fetch_add(1, Ordering::Relaxed);
        let t3 = snapshot_session_transfers(id1).unwrap();
        assert_eq!(t3, (1, 256, 1, 0));

        COPY_STAT_READBACK_BYTES.fetch_add(512, Ordering::Relaxed);
        let t4 = snapshot_session_transfers(id1).unwrap();
        assert_eq!(t4, (1, 256, 1, 512));

        for pair in [t0, t1, t2, t3, t4].windows(2) {
            assert!(pair[0].0 <= pair[1].0 && pair[0].1 <= pair[1].1);
            assert!(pair[0].2 <= pair[1].2 && pair[0].3 <= pair[1].3);
        }
        end_veprof_stats(id1);

        reset_raw_transfer_counters();
        let id2 = 302;
        begin_veprof_stats(id2, base_header("straddle-swap"));
        COPY_STAT_SMALL_SEND_CNT.fetch_add(1, Ordering::Relaxed);
        COPY_STAT_READBACK_CNT.fetch_add(1, Ordering::Relaxed);
        assert_eq!(snapshot_session_transfers(id2), Some((1, 0, 1, 0)));
        assert_eq!(take_transfer_log_window(Some(id2)), (1, 0, 1, 0));
        assert_eq!(snapshot_session_transfers(id2), Some((1, 0, 1, 0)));

        COPY_STAT_SMALL_SEND_BYTES.fetch_add(1024, Ordering::Relaxed);
        COPY_STAT_READBACK_BYTES.fetch_add(2048, Ordering::Relaxed);
        assert_eq!(snapshot_session_transfers(id2), Some((1, 1024, 1, 2048)));
        assert_eq!(take_transfer_log_window(Some(id2)), (0, 1024, 0, 2048));
        assert_eq!(snapshot_session_transfers(id2), Some((1, 1024, 1, 2048)));
        end_veprof_stats(id2);

        reset_raw_transfer_counters();
        COPY_STAT_SMALL_SEND_CNT.fetch_add(1, Ordering::Relaxed);
        COPY_STAT_READBACK_CNT.fetch_add(1, Ordering::Relaxed);
        let id3 = 303;
        begin_veprof_stats(id3, base_header("straddle-start"));
        assert_eq!(snapshot_session_transfers(id3), Some((0, 0, 0, 0)));

        COPY_STAT_SMALL_SEND_BYTES.fetch_add(768, Ordering::Relaxed);
        COPY_STAT_READBACK_BYTES.fetch_add(1536, Ordering::Relaxed);
        assert_eq!(snapshot_session_transfers(id3), Some((0, 768, 0, 1536)));
        assert_eq!(take_transfer_log_window(Some(id3)), (1, 768, 1, 1536));
        assert_eq!(snapshot_session_transfers(id3), Some((0, 768, 0, 1536)));
        end_veprof_stats(id3);

        reset_raw_transfer_counters();
        let id4 = 304;
        begin_veprof_stats(id4, base_header("straddle-prior-a"));
        COPY_STAT_SMALL_SEND_CNT.fetch_add(2, Ordering::Relaxed);
        COPY_STAT_SMALL_SEND_BYTES.fetch_add(900, Ordering::Relaxed);
        assert_eq!(snapshot_session_transfers(id4), Some((2, 900, 0, 0)));
        end_veprof_stats(id4);

        COPY_STAT_SMALL_SEND_CNT.fetch_add(1, Ordering::Relaxed);
        let id5 = 305;
        begin_veprof_stats(id5, base_header("straddle-prior-b"));
        assert_eq!(snapshot_session_transfers(id5), Some((0, 0, 0, 0)));
        COPY_STAT_SMALL_SEND_BYTES.fetch_add(333, Ordering::Relaxed);
        assert_eq!(snapshot_session_transfers(id5), Some((0, 333, 0, 0)));
        end_veprof_stats(id5);
    }

    #[test]
    fn veprof_header_retries_partial_and_rejects_stale() {
        let _env = StatsTestEnv::new();
        let dir = TempCaptureDir::new("header_enrichment");

        let telemetry_slot: Arc<Mutex<Option<VkSubsystemTelemetry>>> = Arc::new(Mutex::new(None));
        let poll_count = Arc::new(AtomicUsize::new(0));
        {
            let slot = Arc::clone(&telemetry_slot);
            let polls = Arc::clone(&poll_count);
            crate::cardzones::register_vk_telemetry_provider(Box::new(move |_id| {
                polls.fetch_add(1, Ordering::Relaxed);
                slot.lock().unwrap_or_else(|e| e.into_inner()).clone()
            }));
        }

        let (id_a, path_a, guard_a) = start_real_session(&dir, "cap_a.veprof", base_header("a"));
        assert!(!is_header_enriched(0));
        assert!(!is_header_enriched(id_a));

        record_veprof_1hz(id_a, mock_backend());
        assert!(!is_header_enriched(id_a));

        *telemetry_slot.lock().unwrap_or_else(|e| e.into_inner()) = Some(VkSubsystemTelemetry {
            gpu_name: "Test GPU A".to_owned(),
            driver_name: "debug-driver-id".to_owned(),
            driver_version: String::new(),
            vulkan_version: String::new(),
            ..Default::default()
        });
        record_veprof_1hz(id_a, mock_backend());
        assert!(!is_header_enriched(id_a));

        *telemetry_slot.lock().unwrap_or_else(|e| e.into_inner()) = Some(VkSubsystemTelemetry {
            gpu_name: "Test GPU A".to_owned(),
            driver_name: "debug-driver-id".to_owned(),
            driver_version: "570.12".to_owned(),
            vulkan_version: "1.4.303".to_owned(),
            ..Default::default()
        });
        record_veprof_1hz(id_a, mock_backend());
        assert!(is_header_enriched(id_a));

        note_veprof_card_times(id_a);
        assert!(is_header_enriched(id_a));

        freeze_veprof_stats(id_a);
        assert!(is_header_enriched(id_a));
        let polls_before_frozen = poll_count.load(Ordering::Relaxed);
        record_veprof_1hz(id_a, mock_backend());
        assert_eq!(poll_count.load(Ordering::Relaxed), polls_before_frozen);

        let drain_a = begin_drain_for(id_a).expect("drain a");
        end_veprof_stats(id_a);
        assert!(!is_header_enriched(id_a));
        drain_a.finish("test").expect("finish a");
        drop(guard_a);

        let decoded_a = read_capture_file(&path_a).expect("decode a");
        assert!(decoded_a.finished);
        assert_eq!(decoded_a.capture.memory_snapshots.len(), 3);
        assert_eq!(decoded_a.capture.subsystem_snapshots.len(), 3);
        assert_eq!(decoded_a.capture.headers.len(), 4);
        assert_eq!(decoded_a.capture.headers[0].gpu_name, "");
        assert_eq!(decoded_a.capture.headers[1].gpu_name, "Test GPU A");
        assert_eq!(decoded_a.capture.headers[1].driver_version, "");
        assert_eq!(decoded_a.capture.headers[1].vulkan_version, "");
        assert_eq!(decoded_a.capture.headers[2].driver_version, "570.12");
        assert_eq!(decoded_a.capture.headers[2].vulkan_version, "1.4.303");
        assert!(!decoded_a.capture.headers[2].card_times);
        let final_a = &decoded_a.capture.headers[3];
        assert_eq!(final_a.gpu_name, "Test GPU A");
        assert_eq!(final_a.driver_version, "570.12");
        assert_eq!(final_a.vulkan_version, "1.4.303");
        assert!(final_a.card_times);
        assert_eq!(final_a.git_commit, "sha-a");

        let (id_b, _path_b, guard_b) = start_real_session(&dir, "cap_b.veprof", base_header("b"));
        assert!(!is_header_enriched(id_b));

        let complete_b = VkSubsystemTelemetry {
            gpu_name: "Test GPU B".to_owned(),
            driver_version: "580.1".to_owned(),
            vulkan_version: "1.4.310".to_owned(),
            ..Default::default()
        };
        let mut emitted = Vec::new();
        record_veprof_1hz_with(id_b, mock_backend(), |_| Some(complete_b.clone()), |_id, hdr| {
            emitted.push(hdr);
            Publish::Full
        });
        assert!(!is_header_enriched(id_b));
        assert_eq!(emitted.len(), 1);
        assert_eq!(emitted[0].gpu_name, "Test GPU B");

        record_veprof_1hz_with(id_b, mock_backend(), |_| Some(complete_b.clone()), |_id, hdr| {
            emitted.push(hdr);
            Publish::Full
        });
        assert!(!is_header_enriched(id_b));
        assert_eq!(emitted.len(), 2);

        note_veprof_card_times_with(id_b, |_id, hdr| {
            emitted.push(hdr);
            Publish::Full
        });
        assert!(!is_header_enriched(id_b));
        assert_eq!(emitted.len(), 3);
        assert!(emitted[2].card_times);
        assert_eq!(emitted[2].gpu_name, "Test GPU B");
        assert_eq!(emitted[2].driver_version, "580.1");
        assert_eq!(emitted[2].vulkan_version, "1.4.310");

        record_veprof_1hz(id_a, mock_backend());
        note_veprof_card_times(id_a);
        assert!(!enrich_before_drain(id_a, true));
        freeze_veprof_stats(id_a);
        end_veprof_stats(id_a);
        assert!(is_accepting_samples(id_b));

        freeze_veprof_stats(id_b);
        let mut drain_polls = 0usize;
        let ok_full = enrich_before_drain_with(
            id_b,
            true,
            |_| {
                drain_polls += 1;
                None
            },
            |_id, hdr| {
                emitted.push(hdr);
                Publish::Full
            },
        );
        assert!(ok_full);
        assert_eq!(drain_polls, 0);
        assert!(!is_header_enriched(id_b));
        assert_eq!(emitted.len(), 4);
        assert!(emitted[3].card_times);
        assert_eq!(emitted[3].vulkan_version, "1.4.310");

        let ok_accepted = enrich_before_drain_with(
            id_b,
            true,
            |_| {
                drain_polls += 1;
                None
            },
            |_id, hdr| {
                emitted.push(hdr);
                Publish::Accepted
            },
        );
        assert!(ok_accepted);
        assert_eq!(drain_polls, 0);
        assert!(is_header_enriched(id_b));
        finish_real_session(id_b, guard_b);

        let (id_c, path_c, guard_c) = start_real_session(&dir, "cap_c.veprof", base_header("c"));
        *telemetry_slot.lock().unwrap_or_else(|e| e.into_inner()) = Some(VkSubsystemTelemetry {
            gpu_name: "Test GPU C".to_owned(),
            driver_version: "590.5".to_owned(),
            vulkan_version: "1.4.320".to_owned(),
            ..Default::default()
        });
        freeze_veprof_stats(id_c);
        assert!(enrich_before_drain(id_c, true));
        assert!(is_header_enriched(id_c));
        let drain_c = begin_drain_for(id_c).expect("drain c");
        end_veprof_stats(id_c);
        drain_c.finish("test").expect("finish c");
        drop(guard_c);

        let decoded_c = read_capture_file(&path_c).expect("decode c");
        assert!(decoded_c.finished);
        assert!(decoded_c.capture.memory_snapshots.is_empty());
        let last_c = decoded_c.capture.headers.last().expect("header c");
        assert_eq!(last_c.gpu_name, "Test GPU C");
        assert_eq!(last_c.driver_version, "590.5");
        assert_eq!(last_c.vulkan_version, "1.4.320");

        let (id_d, path_d, guard_d) = start_real_session(&dir, "cap_d.veprof", base_header("d"));
        let polls_before_d = poll_count.load(Ordering::Relaxed);
        freeze_veprof_stats(id_d);
        assert!(!enrich_before_drain(id_d, false));
        assert!(!enrich_before_drain(id_d, false));
        assert_eq!(poll_count.load(Ordering::Relaxed), polls_before_d);
        assert!(!is_header_enriched(id_d));
        let drain_d = begin_drain_for(id_d).expect("drain d");
        end_veprof_stats(id_d);
        drain_d.finish("test").expect("finish d");
        drop(guard_d);

        let decoded_d = read_capture_file(&path_d).expect("decode d");
        let last_d = decoded_d.capture.headers.last().expect("header d");
        assert_eq!(last_d.gpu_name, "");
        assert_eq!(last_d.driver_version, "");
        assert_eq!(last_d.vulkan_version, "");

        let mut ready_header = base_header("e");
        ready_header.gpu_name = "Test GPU E".to_owned();
        ready_header.driver_version = "595.1".to_owned();
        ready_header.vulkan_version = "1.4.330".to_owned();
        let (id_e, path_e, guard_e) = start_real_session(&dir, "cap_e.veprof", ready_header);
        assert!(is_header_enriched(id_e));
        freeze_veprof_stats(id_e);
        assert!(is_header_enriched(id_e));
        let drain_e = begin_drain_for(id_e).expect("drain e");
        end_veprof_stats(id_e);
        assert!(!is_header_enriched(id_e));
        drain_e.finish("test").expect("finish e");
        drop(guard_e);

        let decoded_e = read_capture_file(&path_e).expect("decode e");
        assert_eq!(decoded_e.capture.headers.len(), 1);
        assert_eq!(decoded_e.capture.headers[0].gpu_name, "Test GPU E");
        assert_eq!(decoded_e.capture.headers[0].driver_version, "595.1");
        assert_eq!(decoded_e.capture.headers[0].vulkan_version, "1.4.330");

        let (id_f, _path_f, guard_f) = start_real_session(&dir, "cap_f.veprof", base_header("f"));
        let complete_f = VkSubsystemTelemetry {
            gpu_name: "Test GPU F".to_owned(),
            driver_version: "600.0".to_owned(),
            vulkan_version: "1.4.340".to_owned(),
            ..Default::default()
        };
        let mut f_attempts = 0usize;
        record_veprof_1hz_with(id_f, mock_backend(), |_| Some(complete_f.clone()), |_id, _hdr| {
            f_attempts += 1;
            Publish::Full
        });
        assert_eq!(f_attempts, 1);
        assert!(!is_header_enriched(id_f));
        record_veprof_1hz_with(id_f, mock_backend(), |_| Some(complete_f.clone()), |_id, _hdr| {
            f_attempts += 1;
            Publish::Accepted
        });
        assert_eq!(f_attempts, 2);
        assert!(is_header_enriched(id_f));
        finish_real_session(id_f, guard_f);

        let (id_g, _path_g, guard_g) = start_real_session(&dir, "cap_g.veprof", base_header("g"));
        freeze_veprof_stats(id_g);
        assert!(!enrich_before_drain_with(id_g, true, |_| Some(complete_f.clone()), |_, _| Publish::Failed));
        assert!(!is_header_enriched(id_g));
        assert!(!enrich_before_drain_with(id_g, true, |_| None, |_, _| Publish::Stale));
        assert!(!is_header_enriched(id_g));
        finish_real_session(id_g, guard_g);
    }

    #[test]
    fn veprof_1hz_freeze_blocks_late_sample_enqueues() {
        let _env = StatsTestEnv::new();
        let dir = TempCaptureDir::new("freeze_1hz");
        let complete_vk = VkSubsystemTelemetry {
            gpu_name: "Freeze GPU".to_owned(),
            driver_version: "570.99".to_owned(),
            vulkan_version: "1.4.305".to_owned(),
            ..Default::default()
        };

        let (id_a, path_a, guard_a) = start_real_session(&dir, "freeze_during_poll.veprof", base_header("poll"));
        let (in_poll_tx, in_poll_rx) = std::sync::mpsc::channel();
        let (resume_poll_tx, resume_poll_rx) = std::sync::mpsc::channel();
        let vk_a = complete_vk.clone();
        let poll_thread = std::thread::spawn(move || {
            record_veprof_1hz_with(
                id_a,
                mock_backend(),
                move |_| {
                    in_poll_tx.send(()).unwrap();
                    resume_poll_rx.recv().unwrap();
                    Some(vk_a.clone())
                },
                vesuvite_perf_format::recorder::update_header_for,
            );
        });
        in_poll_rx.recv().unwrap();
        freeze_veprof_stats(id_a);
        assert_eq!(session_id(), id_a);
        resume_poll_tx.send(()).unwrap();
        poll_thread.join().unwrap();
        assert!(!is_header_enriched(id_a));
        let drain_a = begin_drain_for(id_a).expect("drain a");
        end_veprof_stats(id_a);
        drain_a.finish("test").expect("finish a");
        drop(guard_a);

        let decoded_a = read_capture_file(&path_a).expect("decode a");
        assert!(decoded_a.finished);
        assert_eq!(decoded_a.capture.headers.len(), 1);
        assert!(decoded_a.capture.memory_snapshots.is_empty());
        assert!(decoded_a.capture.subsystem_snapshots.is_empty());
        assert!(decoded_a.capture.counter_samples.is_empty());

        let (id_b, path_b, guard_b) = start_real_session(&dir, "freeze_during_commit.veprof", base_header("commit"));
        let (in_lock_tx, in_lock_rx) = std::sync::mpsc::channel();
        let (release_tx, release_rx) = std::sync::mpsc::channel();
        let (freeze_started_tx, freeze_started_rx) = std::sync::mpsc::channel();
        let freeze_done = Arc::new(AtomicBool::new(false));
        let freeze_done_mem = Arc::clone(&freeze_done);
        let freeze_done_sub = Arc::clone(&freeze_done);
        let freeze_done_cnt = Arc::clone(&freeze_done);
        let vk_b = complete_vk;
        let commit_thread = std::thread::spawn(move || {
            record_veprof_1hz_ops(
                id_b,
                mock_backend(),
                move |_| Some(vk_b.clone()),
                vesuvite_perf_format::recorder::update_header_for,
                vesuvite_perf_format::recorder::elapsed_ns_for,
                move |sid, snap| {
                    in_lock_tx.send(()).unwrap();
                    release_rx.recv().unwrap();
                    assert!(VEPROF_STATS.try_lock().is_err());
                    assert!(!freeze_done_mem.load(Ordering::Acquire));
                    vesuvite_perf_format::recorder::record_memory_for(sid, snap)
                },
                move |sid, set0, lto, barriers, transfers, ts| {
                    assert!(!freeze_done_sub.load(Ordering::Acquire));
                    vesuvite_perf_format::recorder::record_subsystem_for(sid, set0, lto, barriers, transfers, ts)
                },
                move |sid, ts| {
                    assert!(!freeze_done_cnt.load(Ordering::Acquire));
                    vesuvite_perf_format::recorder::record_counters_for(sid, ts)
                },
            );
        });
        in_lock_rx.recv().unwrap();
        let freeze_done_thread = Arc::clone(&freeze_done);
        let freeze_thread = std::thread::spawn(move || {
            freeze_started_tx.send(()).unwrap();
            freeze_veprof_stats(id_b);
            freeze_done_thread.store(true, Ordering::Release);
        });
        freeze_started_rx.recv().unwrap();
        assert!(VEPROF_STATS.try_lock().is_err());
        assert!(!freeze_done.load(Ordering::Acquire));
        release_tx.send(()).unwrap();

        commit_thread.join().unwrap();
        freeze_thread.join().unwrap();
        assert!(freeze_done.load(Ordering::Acquire));

        assert_eq!(session_id(), id_b);
        record_veprof_1hz(id_b, mock_backend());
        let drain_b = begin_drain_for(id_b).expect("drain b");
        end_veprof_stats(id_b);
        drain_b.finish("test").expect("finish b");
        drop(guard_b);

        let decoded_b = read_capture_file(&path_b).expect("decode b");
        assert!(decoded_b.finished);
        assert_eq!(decoded_b.capture.memory_snapshots.len(), 1);
        assert_eq!(decoded_b.capture.subsystem_snapshots.len(), 1);
        assert_eq!(decoded_b.capture.counter_samples.len(), 1);
    }

    #[test]
    fn veprof_header_revisions_never_regress_under_concurrency() {
        let _env = StatsTestEnv::new();
        let dir = TempCaptureDir::new("header_revs");
        let complete_vk = VkSubsystemTelemetry {
            gpu_name: "Linearized GPU".to_owned(),
            driver_version: "575.10".to_owned(),
            vulkan_version: "1.4.308".to_owned(),
            ..Default::default()
        };

        let (id_a, path_a, guard_a) = start_real_session(&dir, "linearized.veprof", base_header("lin"));
        let (in_pub_tx, in_pub_rx) = std::sync::mpsc::channel();
        let (release_tx, release_rx) = std::sync::mpsc::channel();
        let (card_started_tx, card_started_rx) = std::sync::mpsc::channel();
        let card_done = Arc::new(AtomicBool::new(false));
        let card_done_pub = Arc::clone(&card_done);
        let vk_a = complete_vk.clone();
        let enrich_thread = std::thread::spawn(move || {
            record_veprof_1hz_with(
                id_a,
                mock_backend(),
                move |_| Some(vk_a.clone()),
                move |sid, hdr| {
                    in_pub_tx.send(()).unwrap();
                    release_rx.recv().unwrap();
                    assert!(VEPROF_STATS.try_lock().is_err());
                    assert!(!card_done_pub.load(Ordering::Acquire));
                    vesuvite_perf_format::recorder::update_header_for(sid, hdr)
                },
            );
        });
        in_pub_rx.recv().unwrap();
        let card_done_thread = Arc::clone(&card_done);
        let card_thread = std::thread::spawn(move || {
            card_started_tx.send(()).unwrap();
            note_veprof_card_times(id_a);
            card_done_thread.store(true, Ordering::Release);
        });
        card_started_rx.recv().unwrap();
        assert!(VEPROF_STATS.try_lock().is_err());
        assert!(!card_done.load(Ordering::Acquire));
        release_tx.send(()).unwrap();

        enrich_thread.join().unwrap();
        card_thread.join().unwrap();
        assert!(card_done.load(Ordering::Acquire));
        finish_real_session(id_a, guard_a);

        let decoded_a = read_capture_file(&path_a).expect("decode linearized");
        assert_eq!(decoded_a.capture.headers.len(), 3);
        assert_eq!(decoded_a.capture.headers[0].gpu_name, "");
        assert!(!decoded_a.capture.headers[0].card_times);
        assert_eq!(decoded_a.capture.headers[1].gpu_name, "Linearized GPU");
        assert!(!decoded_a.capture.headers[1].card_times);
        assert_eq!(decoded_a.capture.headers[2].gpu_name, "Linearized GPU");
        assert_eq!(decoded_a.capture.headers[2].driver_version, "575.10");
        assert_eq!(decoded_a.capture.headers[2].vulkan_version, "1.4.308");
        assert!(decoded_a.capture.headers[2].card_times);

        let id_b = id_a + 100;
        begin_veprof_stats(id_b, base_header("pending"));
        let pending_slot: Arc<Mutex<Option<v1::RunHeader>>> = Arc::new(Mutex::new(None));
        let emitted: Arc<Mutex<Vec<v1::RunHeader>>> = Arc::new(Mutex::new(Vec::new()));
        let (in_poll_tx, in_poll_rx) = std::sync::mpsc::channel();
        let (resume_poll_tx, resume_poll_rx) = std::sync::mpsc::channel();
        let (card_in_pub_tx, card_in_pub_rx) = std::sync::mpsc::channel();
        let (card_release_tx, card_release_rx) = std::sync::mpsc::channel();
        let t2_done = Arc::new(AtomicBool::new(false));
        let pending_t2 = Arc::clone(&pending_slot);
        let emitted_t2 = Arc::clone(&emitted);
        let t2_done_thread = Arc::clone(&t2_done);
        let vk_b = complete_vk.clone();
        let t2 = std::thread::spawn(move || {
            let ok = enrich_before_drain_with(
                id_b,
                true,
                move |_| {
                    in_poll_tx.send(()).unwrap();
                    resume_poll_rx.recv().unwrap();
                    Some(vk_b.clone())
                },
                move |_sid, hdr| {
                    *pending_t2.lock().unwrap() = Some(hdr.clone());
                    emitted_t2.lock().unwrap().push(hdr);
                    Publish::Full
                },
            );
            t2_done_thread.store(true, Ordering::Release);
            ok
        });
        in_poll_rx.recv().unwrap();

        let pending_t1 = Arc::clone(&pending_slot);
        let emitted_t1 = Arc::clone(&emitted);
        let t2_done_t1 = Arc::clone(&t2_done);
        let t1 = std::thread::spawn(move || {
            note_veprof_card_times_with(id_b, move |_sid, hdr| {
                card_in_pub_tx.send(()).unwrap();
                card_release_rx.recv().unwrap();
                assert!(VEPROF_STATS.try_lock().is_err());
                assert!(!t2_done_t1.load(Ordering::Acquire));
                *pending_t1.lock().unwrap() = Some(hdr.clone());
                emitted_t1.lock().unwrap().push(hdr);
                Publish::Full
            });
        });
        card_in_pub_rx.recv().unwrap();
        resume_poll_tx.send(()).unwrap();
        assert!(VEPROF_STATS.try_lock().is_err());
        assert!(!t2_done.load(Ordering::Acquire));
        card_release_tx.send(()).unwrap();
        t1.join().unwrap();
        assert!(t2.join().unwrap());
        {
            let log = emitted.lock().unwrap();
            assert_eq!(log.len(), 2);
            assert!(log[0].card_times && log[0].gpu_name.is_empty());
            assert!(log[1].card_times && log[1].gpu_name == "Linearized GPU");
            let pending = pending_slot.lock().unwrap().clone().expect("pending slot set");
            assert!(pending.card_times);
            assert_eq!(pending.gpu_name, "Linearized GPU");
            assert_eq!(pending.driver_version, "575.10");
            assert_eq!(pending.vulkan_version, "1.4.308");
        }
        end_veprof_stats(id_b);

        for round in 0..10 {
            let name = format!("race_{round}.veprof");
            let (rid, rpath, rguard) = start_real_session(&dir, &name, base_header(&format!("r{round}")));
            let barrier = Arc::new(std::sync::Barrier::new(3));
            let b1 = Arc::clone(&barrier);
            let b2 = Arc::clone(&barrier);
            let b3 = Arc::clone(&barrier);
            let vk1 = complete_vk.clone();
            let vk3 = complete_vk.clone();
            let h1 = std::thread::spawn(move || {
                b1.wait();
                record_veprof_1hz_with(
                    rid,
                    mock_backend(),
                    move |_| Some(vk1.clone()),
                    vesuvite_perf_format::recorder::update_header_for,
                );
            });
            let h2 = std::thread::spawn(move || {
                b2.wait();
                note_veprof_card_times(rid);
            });
            let h3 = std::thread::spawn(move || {
                b3.wait();
                let _ = enrich_before_drain_with(
                    rid,
                    true,
                    move |_| Some(vk3.clone()),
                    vesuvite_perf_format::recorder::update_header_for,
                );
            });
            h1.join().unwrap();
            h2.join().unwrap();
            h3.join().unwrap();
            finish_real_session(rid, rguard);

            let decoded = read_capture_file(&rpath).expect("decode race");
            assert!(!decoded.capture.headers.is_empty());
            for pair in decoded.capture.headers.windows(2) {
                let (prev, next) = (&pair[0], &pair[1]);
                if !prev.gpu_name.is_empty() {
                    assert_eq!(next.gpu_name, prev.gpu_name);
                }
                if !prev.driver_version.is_empty() {
                    assert_eq!(next.driver_version, prev.driver_version);
                }
                if !prev.vulkan_version.is_empty() {
                    assert_eq!(next.vulkan_version, prev.vulkan_version);
                }
                if prev.card_times {
                    assert!(next.card_times);
                }
            }
            let last = decoded.capture.headers.last().expect("final header");
            assert_eq!(last.gpu_name, "Linearized GPU");
            assert_eq!(last.driver_version, "575.10");
            assert_eq!(last.vulkan_version, "1.4.308");
            assert!(last.card_times);
        }
    }

    #[test]
    fn veprof_provisional_log_swap_rebases_without_erasing_post_start_transfers() {
        let env = StatsTestEnv::new();
        reset_raw_transfer_counters();
        env.set_log_enabled(true);

        COPY_STAT_SMALL_SEND_CNT.store(100, Ordering::Relaxed);
        COPY_STAT_SMALL_SEND_BYTES.store(40_000, Ordering::Relaxed);
        COPY_STAT_READBACK_CNT.store(25, Ordering::Relaxed);
        COPY_STAT_READBACK_BYTES.store(10_000, Ordering::Relaxed);

        let id = 888;
        prepare_veprof_stats(id, base_header("provisional-rebase"));
        assert!(!is_veprof_stats_active(id));

        let swapped = take_transfer_log_window(Some(id));
        assert_eq!(swapped, (100, 40_000, 25, 10_000));

        COPY_STAT_SMALL_SEND_CNT.fetch_add(7, Ordering::Relaxed);
        COPY_STAT_SMALL_SEND_BYTES.fetch_add(2_800, Ordering::Relaxed);
        COPY_STAT_READBACK_CNT.fetch_add(2, Ordering::Relaxed);
        COPY_STAT_READBACK_BYTES.fetch_add(800, Ordering::Relaxed);

        activate_veprof_stats(id);
        assert!(is_veprof_stats_active(id));

        COPY_STAT_SMALL_SEND_CNT.fetch_add(10, Ordering::Relaxed);
        COPY_STAT_SMALL_SEND_BYTES.fetch_add(4_000, Ordering::Relaxed);
        COPY_STAT_READBACK_CNT.fetch_add(3, Ordering::Relaxed);
        COPY_STAT_READBACK_BYTES.fetch_add(1_200, Ordering::Relaxed);

        let got = {
            let guard = VEPROF_STATS.lock().unwrap_or_else(|e| e.into_inner());
            let s = guard.as_ref().expect("active stats session");
            s.transfers.current(read_raw_transfer_counters())
        };
        assert_eq!(got, [10, 4_000, 3, 1_200]);

        end_veprof_stats(id);

        for round in 0..8u64 {
            reset_raw_transfer_counters();
            COPY_STAT_SMALL_SEND_CNT.store(50 + round, Ordering::Relaxed);
            COPY_STAT_SMALL_SEND_BYTES.store(20_000, Ordering::Relaxed);
            let rid = 900 + round;
            prepare_veprof_stats(rid, base_header("overlap-activate-swap"));
            COPY_STAT_SMALL_SEND_CNT.fetch_add(7, Ordering::Relaxed);
            COPY_STAT_SMALL_SEND_BYTES.fetch_add(2_800, Ordering::Relaxed);

            let barrier = std::sync::Arc::new(std::sync::Barrier::new(2));
            let b_swap = std::sync::Arc::clone(&barrier);
            let swap_thread = std::thread::spawn(move || {
                b_swap.wait();
                take_transfer_log_window(Some(rid))
            });
            barrier.wait();
            activate_veprof_stats(rid);
            let _ = swap_thread.join().unwrap();

            COPY_STAT_SMALL_SEND_CNT.fetch_add(10, Ordering::Relaxed);
            COPY_STAT_SMALL_SEND_BYTES.fetch_add(4_000, Ordering::Relaxed);
            let got = {
                let guard = VEPROF_STATS.lock().unwrap_or_else(|e| e.into_inner());
                let s = guard.as_ref().expect("active overlap session");
                s.transfers.current(read_raw_transfer_counters())
            };
            assert_eq!(got[0], 10, "round {round}: neither provisional work nor swap may skew post-start count");
            assert_eq!(got[1], 4_000, "round {round}: neither provisional work nor swap may skew post-start bytes");
            end_veprof_stats(rid);
        }
    }
}

#[cfg(test)]
mod buffer_refs_tests {
    use super::*;

    #[test]
    fn buffer_refs_unreferenced_and_kept_buffer_return_one() {
        let table = BufferRefTable::<4>::new();
        let uninit_id = BufferId::from_parts(3000, 1);
        assert_eq!(table.references(uninit_id), 1);
        table.unref_buffer(uninit_id);
        assert_eq!(table.references(uninit_id), 1);

        let oob_id = BufferId::from_parts((4 * BUFFER_REF_PAGE + 7) as u32, 2);
        assert_eq!(table.references(oob_id), 1);
        table.ref_buffer(oob_id);
        assert_eq!(table.references(oob_id), 2);
        table.unref_buffer(oob_id);
        assert_eq!(table.references(oob_id), 1);

        let zero_gen = BufferId::from_raw(55).expect("non-zero raw");
        let one_gen = BufferId::from_parts(55, 1);
        assert_eq!(zero_gen.generation(), 0);
        table.ref_buffer(zero_gen);
        assert_eq!(table.references(zero_gen), 2);
        assert_eq!(table.references(one_gen), 1);
        table.ref_buffer(one_gen);
        assert_eq!(table.references(zero_gen), 2);
        assert_eq!(table.references(one_gen), 2);
        table.unref_buffer(zero_gen);
        assert_eq!(table.references(zero_gen), 1);
        assert_eq!(table.references(one_gen), 2);
        table.unref_buffer(one_gen);
        assert_eq!(table.references(one_gen), 1);

        let global_id = BufferId::from_parts(3_900_001, 11);
        assert_eq!(references(&global_id), 1);
        {
            let kept = crate::descriptor::host::KeptBuffer::new(global_id);
            assert_eq!(references(&global_id), 2);
            let cloned = kept.clone();
            assert_eq!(references(&global_id), 3);
            drop(cloned);
            assert_eq!(references(&global_id), 2);
        }
        assert_eq!(references(&global_id), 1);
    }

    #[test]
    fn buffer_refs_fastpath_acquires_zero_mutexes() {
        let table = BufferRefTable::<4>::new();
        for idx in [0u32, 1, 1023, 1024, 4095] {
            let g1 = BufferId::from_parts(idx, 1);
            let g2 = BufferId::from_parts(idx, 2);
            assert_eq!(table.references(g1), 1);
            table.ref_buffer(g1);
            table.ref_buffer(g1);
            assert_eq!(table.references(g1), 3);
            assert_eq!(table.references(g2), 1);
            table.unref_buffer(g2);
            assert_eq!(table.references(g1), 3);
            table.unref_buffer(g1);
            table.unref_buffer(g1);
            assert_eq!(table.references(g1), 1);
            table.ref_buffer(g2);
            assert_eq!(table.references(g2), 2);
            table.unref_buffer(g2);
            assert_eq!(table.references(g2), 1);
        }
        assert!(table.overflow.get().is_none(), "common path must never initialize or touch overflow mutex");

        let spill_a = BufferId::from_parts(0, 1);
        let spill_b = BufferId::from_parts(0, 2);
        table.ref_buffer(spill_a);
        table.ref_buffer(spill_b);
        table.unref_buffer(spill_a);
        table.unref_buffer(spill_b);
        assert!(table.overflow.get().is_some());

        let _hold = table.overflow_lock();
        let fast_new = BufferId::from_parts(77, 5);
        let fast_other = BufferId::from_parts(77, 6);
        table.ref_buffer(fast_new);
        table.ref_buffer(fast_new);
        assert_eq!(table.references(fast_new), 3);
        assert_eq!(table.references(fast_other), 1);
        table.unref_buffer(fast_other);
        table.unref_buffer(fast_new);
        table.unref_buffer(fast_new);
        assert_eq!(table.references(fast_new), 1);

        let post_drain = BufferId::from_parts(0, 3);
        table.ref_buffer(post_drain);
        assert_eq!(table.references(post_drain), 2);
        table.unref_buffer(post_drain);
        assert_eq!(table.references(post_drain), 1);
    }

    #[test]
    fn buffer_refs_collision_and_drain_never_splits_backing_stays_live() {
        let table = BufferRefTable::<2>::new();
        let slot = 42u32;
        let g1 = BufferId::from_parts(slot, 1);
        let g2 = BufferId::from_parts(slot, 2);
        let g3 = BufferId::from_parts(slot, 3);

        table.ref_buffer(g1);
        table.ref_buffer(g1);
        assert_eq!(table.references(g1), 3);

        table.ref_buffer(g2);
        assert_eq!(table.cell_if_init(slot).unwrap().load(Ordering::Acquire), BUFFER_REF_OVERFLOW_SENTINEL);
        assert_eq!(table.references(g1), 3);
        assert_eq!(table.references(g2), 2);

        table.unref_buffer(g1);
        table.unref_buffer(g1);
        assert_eq!(table.references(g1), 1);
        assert_eq!(table.cell_if_init(slot).unwrap().load(Ordering::Acquire), BUFFER_REF_OVERFLOW_SENTINEL);
        assert_eq!(table.references(g2), 2);

        table.ref_buffer(g2);
        table.ref_buffer(g2);
        table.ref_buffer(g3);
        assert_eq!(table.cell_if_init(slot).unwrap().load(Ordering::Acquire), BUFFER_REF_OVERFLOW_SENTINEL);
        assert_eq!(table.references(g2), 4);
        assert_eq!(table.references(g3), 2);

        let mut g2_backing_live = true;
        for expected_after in [3u32, 2, 1] {
            table.unref_buffer(g2);
            let refs = table.references(g2);
            assert_eq!(refs, expected_after);
            if expected_after > 1 {
                assert!(refs > 1 && g2_backing_live, "g2 backing must remain live while refs remain");
            } else {
                g2_backing_live = false;
            }
        }
        assert!(!g2_backing_live);
        assert_eq!(table.references(g3), 2);
        assert_eq!(table.cell_if_init(slot).unwrap().load(Ordering::Acquire), BUFFER_REF_OVERFLOW_SENTINEL);

        table.unref_buffer(g3);
        assert_eq!(table.references(g3), 1);
        assert_eq!(table.cell_if_init(slot).unwrap().load(Ordering::Acquire), 0);
        {
            let ov = table.overflow_lock();
            assert!(ov.counts.is_empty());
            assert!(ov.index_gens.is_empty());
        }

        let sat_slot = 99u32;
        let sat_id = BufferId::from_parts(sat_slot, 7);
        let max_primary = BUFFER_REF_COUNT_MASK as u32;
        table
            .cell_or_init(sat_slot)
            .unwrap()
            .store(pack_buffer_ref(7, max_primary), Ordering::Release);
        table.ref_buffer(sat_id);
        assert_eq!(table.cell_if_init(sat_slot).unwrap().load(Ordering::Acquire), BUFFER_REF_OVERFLOW_SENTINEL);
        assert_eq!(table.references(sat_id), 1 + max_primary + 1);
        table.unref_buffer(sat_id);
        assert_eq!(table.references(sat_id), 1 + max_primary);

        let shared = Arc::new(BufferRefTable::<2>::new());
        for round in 0..24u32 {
            let idx = 100 + (round % 4);
            let g1 = BufferId::from_parts(idx, round * 4 + 1);
            let g2 = BufferId::from_parts(idx, round * 4 + 2);
            let g3 = BufferId::from_parts(idx, round * 4 + 3);

            shared.ref_buffer(g1);
            shared.ref_buffer(g2);
            let stop = Arc::new(AtomicBool::new(false));
            let barrier = Arc::new(std::sync::Barrier::new(8));
            let mut handles = Vec::with_capacity(8);

            for tid in 0..8usize {
                let tbl = Arc::clone(&shared);
                let stop = Arc::clone(&stop);
                let barrier = Arc::clone(&barrier);
                handles.push(std::thread::spawn(move || {
                    barrier.wait();
                    match tid {
                        0 => {
                            tbl.unref_buffer(g1);
                            for _ in 0..250 {
                                tbl.ref_buffer(g1);
                                tbl.unref_buffer(g1);
                            }
                        }
                        1..=4 => {
                            let target = if tid % 2 == 0 { g2 } else { g3 };
                            for _ in 0..250 {
                                tbl.ref_buffer(target);
                                assert!(tbl.references(g2) >= 2, "pinned g2 dropped to 1 mid-collision");
                                tbl.unref_buffer(target);
                            }
                        }
                        5..=6 => {
                            for _ in 0..250 {
                                tbl.ref_buffer(g2);
                                tbl.ref_buffer(g1);
                                tbl.unref_buffer(g1);
                                assert!(tbl.references(g2) >= 3, "g2 refs split across primary and overflow");
                                tbl.unref_buffer(g2);
                            }
                        }
                        _ => {
                            let mut checks = 0u32;
                            while !stop.load(Ordering::Acquire) || checks < 200 {
                                assert!(tbl.references(g2) >= 2, "reader observed pinned g2 backing droppable");
                                checks = checks.saturating_add(1);
                                if checks > 50_000 {
                                    break;
                                }
                            }
                        }
                    }
                }));
            }

            for h in handles.drain(..7) {
                h.join().unwrap();
            }
            stop.store(true, Ordering::Release);
            handles.pop().unwrap().join().unwrap();

            assert_eq!(shared.references(g1), 1);
            assert_eq!(shared.references(g2), 2);
            assert_eq!(shared.references(g3), 1);
            shared.unref_buffer(g2);
            assert_eq!(shared.references(g2), 1);
            assert_eq!(shared.cell_if_init(idx).unwrap().load(Ordering::Acquire), 0);
        }
        let ov = shared.overflow_lock();
        assert!(ov.counts.is_empty());
        assert!(ov.index_gens.is_empty());
    }

    #[test]
    fn buffer_refs_eight_thread_balance() {
        let fast_table = Arc::new(BufferRefTable::<4>::new());
        let fast_ids: Arc<Vec<BufferId>> = Arc::new(
            [0u32, 17, 1023, 1024, 2048, 4095]
                .into_iter()
                .map(|i| BufferId::from_parts(i, 3))
                .collect(),
        );
        let barrier = Arc::new(std::sync::Barrier::new(8));
        let mut fast_handles = Vec::with_capacity(8);
        for tid in 0..8usize {
            let tbl = Arc::clone(&fast_table);
            let ids = Arc::clone(&fast_ids);
            let barrier = Arc::clone(&barrier);
            fast_handles.push(std::thread::spawn(move || {
                barrier.wait();
                for iter in 0..1_000usize {
                    let id = ids[(iter + tid) % ids.len()];
                    tbl.ref_buffer(id);
                    assert!(tbl.references(id) >= 2);
                    tbl.unref_buffer(id);
                }
            }));
        }
        for h in fast_handles {
            h.join().unwrap();
        }
        for &id in fast_ids.iter() {
            assert_eq!(fast_table.references(id), 1);
        }
        assert!(fast_table.overflow.get().is_none(), "8-thread non-colliding workload must stay lock-free");

        let mixed_base = 3_910_000u32;
        let global_ids: Arc<Vec<BufferId>> = Arc::new(vec![
            BufferId::from_parts(mixed_base, 1),
            BufferId::from_parts(mixed_base, 2),
            BufferId::from_parts(mixed_base, 3),
            BufferId::from_parts(mixed_base + 1, 1),
            BufferId::from_parts(mixed_base + 1024, 5),
            BufferId::from_parts((BUFFER_REF_PAGES_MAX * BUFFER_REF_PAGE + 99) as u32, 1),
        ]);
        let barrier = Arc::new(std::sync::Barrier::new(8));
        let mut global_handles = Vec::with_capacity(8);
        for tid in 0..8usize {
            let ids = Arc::clone(&global_ids);
            let barrier = Arc::clone(&barrier);
            global_handles.push(std::thread::spawn(move || {
                barrier.wait();
                for iter in 0..1_000usize {
                    let id = ids[(iter * 3 + tid) % ids.len()];
                    let kept = crate::descriptor::host::KeptBuffer::new(id);
                    assert!(references(&id) >= 2);
                    if iter % 4 == 0 {
                        let extra = kept.clone();
                        assert!(references(&id) >= 3);
                        drop(extra);
                    }
                    drop(kept);
                }
            }));
        }
        for h in global_handles {
            h.join().unwrap();
        }
        for &id in global_ids.iter() {
            assert_eq!(references(&id), 1);
        }
    }
}
