//! Reduces a recorded draw to the heap slots it touched, known only once the GPU ran it.

use vesuvite_perf_format::v1::{BindingSourceKind, UnsupportedBindingReason};

use super::PendingMicroCapture;

/// Drops every resource-heap entry whose slot is not in `touched` (sorted); returns how many of them had been marked lost.
///
/// The saved set is what earlier draws of the pipeline touched, so it holds slots the title has reused since.
pub(crate) fn drop_untouched_heap_slots(cap: &mut PendingMicroCapture, touched: &[u32]) -> usize {
    let stale = |source: i32, slot: u32| source == BindingSourceKind::ResourceHeap as i32 && touched.binary_search(&slot).is_err();
    let sample = &mut cap.sample;

    let mut moved_to: Vec<Option<usize>> = Vec::with_capacity(sample.bindings.len());
    let mut kept = 0;
    for b in &sample.bindings {
        let keep = !stale(b.source, b.table_slot_offset);
        moved_to.push(keep.then_some(kept));
        kept += usize::from(keep);
    }
    if kept < sample.bindings.len() {
        sample.bindings.retain(|b| !stale(b.source, b.table_slot_offset));
        for slice in &mut cap.slices {
            slice.binding_indices = slice.binding_indices.iter().filter_map(|&i| moved_to[i]).collect();
        }
        cap.slices.retain(|s| !s.binding_indices.is_empty());
    }

    if let Some(records) = &mut sample.records {
        records.nulls.retain(|null| !stale(null.source, null.entry));
        records.picked.retain(|picked| touched.binary_search(&picked.place).is_ok());
    }

    let before = sample.unsupported_bindings.len();
    let keep: Vec<bool> = sample.unsupported_bindings.iter().map(|u| !stale(u.source, u.table_slot_offset)).collect();
    let mut at = keep.iter();
    sample.unsupported_bindings.retain(|_| *at.next().expect("one flag per entry"));
    let mut at = keep.iter();
    cap.unsupported_details.retain(|_| *at.next().expect("one detail per entry"));

    sample.touched_heap_slots = Some(touched.len() as u32);
    let cut = |u: &vesuvite_perf_format::v1::UnsupportedBinding| u.reason == UnsupportedBindingReason::PassCapExceeded as i32;
    sample.truncated_by_pass_cap &= sample.unsupported_bindings.iter().any(cut);
    before - sample.unsupported_bindings.len()
}
