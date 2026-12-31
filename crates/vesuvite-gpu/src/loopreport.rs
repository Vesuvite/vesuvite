//! The loop report (diagnostics builds, `VSV_LOOP_REPORT=1`): which
//! translated loops end at the translator's iteration limit and not by
//! their own test (`vesuvite_shader::emit::loop_report`).
//!
//! A translation made with the switch stores, where the limit stops a
//! lane, its program's hash and the loop header's console offset into a
//! buffer the final set 0 shows at one slot
//! ([`show_in_final_set`]). The buffer lies in
//! memory the CPU maps: [`report`], with the diagnostics report, says each
//! loop the first time its entry is found, and clears what it read, so an
//! entry two loops share shows both in turn.
//!
//! Behind the loops' entries lie those of [`picks`]. Shaders store into final slot
//! `LOOP_REPORT_SLOT`, whatever they report.

#[cfg(feature = "diagnostics")]
use std::collections::BTreeMap;
#[cfg(feature = "diagnostics")]
use std::sync::Mutex;
use std::sync::OnceLock;
use std::sync::atomic::AtomicU32;
#[cfg(feature = "diagnostics")]
use std::sync::atomic::Ordering;

pub(crate) mod picks;

/// The dwords of the loops' entries: four each.
#[cfg(feature = "diagnostics")]
const DWORDS: usize = vesuvite_shader::emit::LOOP_REPORT_ENTRIES as usize * 4;

const BUFFER_BYTES: u64 = vesuvite_gpu_abi::pick_report::BUFFER_DWORDS as u64 * 4;

struct Made {
    buffer: vesuvite_gpu_abi::BufferId,
    data: usize,
}

// SAFETY: the buffer is a persistent mapping, read and written through volatile accesses.
unsafe impl Send for Made {}
// SAFETY: as above.
unsafe impl Sync for Made {}

static MADE: OnceLock<Option<Made>> = OnceLock::new();

fn made() -> Option<&'static Made> {
    MADE.get_or_init(|| {
        let backend = crate::backend::backend()?;
        let buffer = backend
            .create_buffer(
                vesuvite_gpu_abi::MemoryKind::Shared,
                vesuvite_gpu_abi::MemoryPool::Diagnostics,
                BUFFER_BYTES,
                true,
                false,
            )
            .ok()?;
        let data = backend.buffer_mapped_ptr(buffer)?;
        backend.set_buffer_debug_name(buffer, "loop report");
        tracing::debug!(
            slot = vesuvite_gpu_abi::view_record::LOOP_REPORT_SLOT,
            "loop report: translated loops stopped by the iteration limit are named (VSV_LOOP_REPORT)"
        );
        Some(Made { buffer, data: data as usize })
    })
    .as_ref()
}

/// Shows the report's buffer in the final set 0, once it is made, if any shader may report.
pub(crate) fn show_in_final_set(backend: &dyn vesuvite_gpu_abi::HostBackend) {
    if !vesuvite_shader::emit::loop_report() && !picks::on() {
        return;
    }
    let slot = vesuvite_gpu_abi::view_record::LOOP_REPORT_SLOT;
    let shown = made().map(|made| backend.write_final_buffer(slot, backend.buffer_gpu_address(made.buffer), BUFFER_BYTES));
    if shown != Some(vesuvite_gpu_abi::ViewWrite::Written) {
        tracing::error!(slot, ?shown, "loop report: not shown in the final set 0, so loops and picks under records go unreported");
    }
}

#[cfg(feature = "diagnostics")]
static FOUND: Mutex<BTreeMap<(u64, u8, u32), u64>> = Mutex::new(BTreeMap::new());

#[cfg(feature = "diagnostics")]
fn reason_label(reason: vesuvite_shader::emit::LoopReportReason) -> &'static str {
    match reason {
        vesuvite_shader::emit::LoopReportReason::LoopBody => "loop_body",
        vesuvite_shader::emit::LoopReportReason::DispatchStep => "dispatch_step",
    }
}

#[cfg(feature = "diagnostics")]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum EntryOutcome {
    Torn,
    First {
        hash: u64,
        reason: vesuvite_shader::emit::LoopReportReason,
        offset: u32,
    },
    Again,
}

#[cfg(feature = "diagnostics")]
fn record_entry(found: &mut BTreeMap<(u64, u8, u32), u64>, d: [u32; 4]) -> EntryOutcome {
    let Some((hash, reason, offset)) = vesuvite_shader::emit::loop_report_read_with_reason(d) else {
        return EntryOutcome::Torn;
    };
    let reports = found.entry((hash, reason as u8, offset)).or_insert(0);
    *reports += 1;
    if *reports == 1 {
        EntryOutcome::First { hash, reason, offset }
    } else {
        EntryOutcome::Again
    }
}

/// Says what shaders reported since the last look: loops stopped by the limit, picks behind the view pool.
#[cfg(feature = "diagnostics")]
pub(crate) fn report() {
    if let Some(Some(made)) = MADE.get()
        && vesuvite_shader::emit::loop_report()
    {
        report_loops(made);
    }
    look();
}

/// Says which picks lay behind the view pool since the last look.
pub(crate) fn look() {
    let Some(made) = picks::on().then(|| MADE.get()).flatten().and_then(Option::as_ref) else { return };
    // SAFETY: the mapping of BUFFER_BYTES bytes, never unmapped; both sides write its dwords whole.
    let words = unsafe { std::slice::from_raw_parts(made.data as *const AtomicU32, BUFFER_BYTES as usize / 4) };
    picks::report(words);
}

/// The last look, once the card is done, and what the run comes to.
pub(crate) fn end() {
    if picks::on() {
        look();
        picks::end();
    }
}

#[cfg(feature = "diagnostics")]
fn report_loops(made: &Made) {
    let data = made.data as *mut u32;
    let mut found = FOUND.lock().unwrap_or_else(|e| e.into_inner());
    let (mut again, mut torn) = (0u64, 0u64);
    for entry in 0..DWORDS / 4 {
        // SAFETY: the mapping of DWORDS dwords. Shaders store into it while it is read and
        // cleared: an entry read or cleared in the middle of a store is told by its mark, and
        // its loop stores again on its next stop.
        let d: [u32; 4] = std::array::from_fn(|i| unsafe { data.add(entry * 4 + i).read_volatile() });
        if d == [0; 4] {
            continue;
        }
        for i in 0..4 {
            // SAFETY: as above.
            unsafe { data.add(entry * 4 + i).write_volatile(0) };
        }
        match record_entry(&mut found, d) {
            EntryOutcome::Torn => {
                torn += 1;
            }
            EntryOutcome::First { hash, reason, offset } => {
                tracing::warn!(
                    hash = format_args!("{hash:016x}"),
                    reason = reason_label(reason),
                    loop_at = format_args!("{offset:#x}"),
                    "loop report: a translated shader watchdog tripped (said once per site and reason)"
                );
            }
            EntryOutcome::Again => {
                again += 1;
            }
        }
    }
    let programs = found.keys().map(|k| k.0).collect::<std::collections::BTreeSet<_>>().len();
    tracing::debug!(
        loops = found.len(),
        programs,
        stopped_again = again,
        torn_entries = torn,
        "  loop report: loops stopped by the iteration limit since the start, their programs, those found again \
         since the last report, entries read in the middle of a store"
    );
}

#[cfg(all(test, feature = "diagnostics"))]
mod tests {
    use super::*;
    use vesuvite_shader::emit::{LOOP_REPORT_REASON_SHIFT, LoopReportReason, loop_report_entry};

    fn tagged_entry(hash: u64, reason: LoopReportReason, offset: u32) -> [u32; 4] {
        let word = ((reason as u32) << LOOP_REPORT_REASON_SHIFT) | offset;
        loop_report_entry(hash, word).1
    }

    #[test]
    fn distinguishes_loop_body_and_dispatch_step_reasons() {
        let mut found = BTreeMap::new();
        let hash = 0x1234_5678_9abc_def0;
        let offset = 0x140;

        let body = tagged_entry(hash, LoopReportReason::LoopBody, offset);
        let dispatch = tagged_entry(hash, LoopReportReason::DispatchStep, offset);

        assert_eq!(
            record_entry(&mut found, body),
            EntryOutcome::First { hash, reason: LoopReportReason::LoopBody, offset }
        );
        assert_eq!(
            record_entry(&mut found, dispatch),
            EntryOutcome::First { hash, reason: LoopReportReason::DispatchStep, offset }
        );
        assert_eq!(record_entry(&mut found, body), EntryOutcome::Again);
        assert_eq!(record_entry(&mut found, dispatch), EntryOutcome::Again);
        assert_eq!(record_entry(&mut found, [1, 2, 3, 4]), EntryOutcome::Torn);

        assert_eq!(found.len(), 2);
        assert_eq!(reason_label(LoopReportReason::LoopBody), "loop_body");
        assert_eq!(reason_label(LoopReportReason::DispatchStep), "dispatch_step");
    }
}
