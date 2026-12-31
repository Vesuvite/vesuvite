//! What the layer sent to the card's queues, a frame, at each frame report.

use vesuvite_gpu_abi::{SUBMIT_PARTS, SubmitCounts};
use std::sync::Mutex;

static LAST: Mutex<Option<(u64, SubmitCounts)>> = Mutex::new(None);

pub(crate) fn report() {
    let Some(backend) = crate::backend::backend() else {
        return;
    };
    let now = (crate::frame::current(), backend.submit_counts());
    let before = LAST.lock().unwrap_or_else(|e| e.into_inner()).replace(now);
    if let Some((frame, counts)) = before
        && now.0 > frame
    {
        let since = now.1.since(counts);
        tracing::info!("{}", line(since, now.0 - frame));
        tracing::info!("{}", parts_line(since, now.0 - frame, backend.take_longest_submit()));
        if let Some(line) = crate::host::prep_cpu::take_line(now.0 - frame) {
            tracing::info!("{line}");
        }
    }
}

fn line(c: SubmitCounts, frames: u64) -> String {
    let a = |n: u64| n as f64 / frames as f64;
    format!(
        "submit_counts: frames={frames} per frame: submissions={:.1} semaphore_waits={:.1} lists={:.1} lists_left_out={:.1} lists_only_barriers={:.1} \
         list_end_barriers={:.1} table_copies={:.1} table_copy_kb={:.0} table_copy_regions={:.0} \
         changed_slots={:.0} changed_runs={:.0} changed_near_runs={:.0}",
        a(c.submissions),
        a(c.semaphore_waits),
        a(c.lists),
        a(c.lists_left_out),
        a(c.lists_only_barriers),
        a(c.list_end_barriers),
        a(c.table_copies),
        a(c.table_copy_bytes) / 1024.0,
        a(c.table_copy_regions),
        a(c.changed_slots),
        a(c.changed_runs),
        a(c.changed_near_runs),
    )
}

/// The backend's submit calls by part: ms a frame, and the longest call. Parts with a dot are inside the one they name.
fn parts_line(c: SubmitCounts, frames: u64, longest: [u64; SUBMIT_PARTS.len()]) -> String {
    let named = |ns: [u64; SUBMIT_PARTS.len()], by: f64| {
        SUBMIT_PARTS.iter().zip(ns).map(|(name, ns)| format!("{name}={:.3}", ns as f64 / 1e6 / by)).collect::<Vec<_>>().join(" ")
    };
    format!("submit_parts: ms per frame [{}] longest_call [{}]", named(c.parts_ns, frames as f64), named(longest, 1.0))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_line_is_a_frames_share_of_what_was_sent_since_the_last() {
        let before = SubmitCounts { submissions: 100, lists: 7, ..Default::default() };
        let now = SubmitCounts { submissions: 120, lists: 207, lists_left_out: 50, lists_only_barriers: 70, table_copy_bytes: 20480, ..Default::default() };
        let line = line(now.since(before), 2);
        assert!(line.contains("submissions=10.0 ") && line.contains(" lists=100.0 lists_left_out=25.0 lists_only_barriers=35.0 ") && line.contains("table_copy_kb=10 "), "{line}");
    }
    #[test]
    fn the_parts_are_a_frames_share_and_the_longest_call_is_whole() {
        let mut counts = SubmitCounts::default();
        counts.parts_ns[0] = 3_000_000;
        let mut longest = [0; SUBMIT_PARTS.len()];
        longest[0] = 2_500_000;
        let line = parts_line(counts, 2, longest);
        assert!(line.contains("ms per frame [handover=1.500 lists=0.000 ") && line.contains("longest_call [handover=2.500 "), "{line}");
    }
}
