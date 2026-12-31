use std::sync::TryLockError;

use super::*;

impl VkDevice {
    pub(super) fn dump_bound_section(&self, host_id: u32) {
        self.log_bound_marker("host_marker", None, host_id);
        if host_id != 0 && host_id != u32::MAX {
            self.log_bound_marker("stuck_next_host_marker", None, host_id + 1);
        }
        let Some(cp) = self.ext_diag_checkpoints.as_ref() else {
            return;
        };
        self.dump_checkpoint_bound(cp, "graphics", &self.graphics_queue);
        let compute_distinct = self.compute_queue.family != self.graphics_queue.family
            || self.compute_queue.index != self.graphics_queue.index;
        if compute_distinct {
            self.dump_checkpoint_bound(cp, "compute", &self.compute_queue);
        }
        let copy_distinct = (self.copy_queue.family != self.graphics_queue.family
            || self.copy_queue.index != self.graphics_queue.index)
            && (self.copy_queue.family != self.compute_queue.family
                || self.copy_queue.index != self.compute_queue.index);
        if copy_distinct {
            self.dump_checkpoint_bound(cp, "copy", &self.copy_queue);
        }
    }

    fn log_bound_marker(&self, role: &'static str, queue: Option<&str>, marker_id: u32) {
        let Some(snap) = self.diag.bound_for(marker_id) else {
            return;
        };
        let label = self
            .diag
            .label_for(marker_id)
            .unwrap_or_else(|| "<unknown>".to_string());
        let arg_va_verdict = (snap.arg_va != 0).then(|| self.describe_va(snap.arg_va).to_string());
        let globals_verdict =
            (snap.globals_bda != 0).then(|| self.describe_va(snap.globals_bda).to_string());
        let root1_verdict =
            (snap.root1_bda != 0).then(|| self.describe_va(snap.root1_bda).to_string());
        let root2_verdict =
            (snap.root2_bda != 0).then(|| self.describe_va(snap.root2_bda).to_string());
        let store = self.live_va.get().and_then(|w| w.upgrade());
        let arg_words = store.as_ref().and_then(|s| {
            (snap.arg_va != 0)
                .then(|| s.read_mapped_u32x4_at_va(snap.arg_va.saturating_add(snap.arg_off)))
                .flatten()
        });
        let arg_words_fmt = arg_words.map(|[a, b, c, d]| {
            format!("[{a:#x},{b:#x},{c:#x},{d:#x}] dec=[{a},{b},{c},{d}]")
        });
        let globals_words_fmt = store.as_ref().and_then(|s| {
            (snap.globals_bda != 0)
                .then(|| s.read_mapped_u64x4_at_va(snap.globals_bda))
                .flatten()
                .map(|[a, b, c, d]| format!("[{a:#x},{b:#x},{c:#x},{d:#x}]"))
        });
        tracing::error!(
            role,
            queue,
            marker_id,
            label = %label,
            bound = %snap,
            arg_va_verdict = arg_va_verdict.as_deref(),
            arg_mapped = arg_words_fmt.as_deref(),
            globals_verdict = globals_verdict.as_deref(),
            globals_qwords = globals_words_fmt.as_deref(),
            root1_verdict = root1_verdict.as_deref(),
            root2_verdict = root2_verdict.as_deref(),
            "vk diag bound state"
        );
    }

    fn dump_checkpoint_bound(
        &self,
        cp: &ash::nv::device_diagnostic_checkpoints::Device,
        queue_name: &'static str,
        slot: &QueueSlot,
    ) {
        let guard = match slot.queue.try_lock() {
            Ok(guard) => guard,
            Err(TryLockError::Poisoned(poisoned)) => poisoned.into_inner(),
            Err(TryLockError::WouldBlock) => {
                tracing::warn!(
                    queue = queue_name,
                    "vk diag bound checkpoints skipped: queue lock busy"
                );
                return;
            }
        };
        let len = unsafe { cp.get_queue_checkpoint_data_len(*guard) };
        if len == 0 {
            return;
        }
        let mut data = vec![vk::CheckpointDataNV::default(); len];
        let mut count = len as u32;
        unsafe {
            (cp.fp().get_queue_checkpoint_data_nv)(*guard, &mut count, data.as_mut_ptr());
        }
        drop(guard);
        data.truncate(count as usize);
        for entry in &data {
            if !entry.stage.contains(vk::PipelineStageFlags::BOTTOM_OF_PIPE) {
                continue;
            }
            let id = entry.p_checkpoint_marker as usize as u32;
            self.log_bound_marker("checkpoint_bottom", Some(queue_name), id);
            if id != 0 && id != u32::MAX {
                self.log_bound_marker("checkpoint_bottom_next", Some(queue_name), id + 1);
            }
            let taps = if id != 0 { self.diag.collect_indirect_taps(id, 0) } else { Vec::new() };
            for tap in taps {
                let [x, y, z] = tap.words;
                let va = self.describe_va(tap.arg_va);
                tracing::error!(
                    queue = queue_name,
                    marker_id = tap.marker_id,
                    cmd_raw = format_args!("{:#x}", tap.cmd_raw),
                    kind = tap.kind,
                    arg_va = format_args!("{:#x}", tap.arg_va),
                    va = %va,
                    arg_off = format_args!("{:#x}", tap.arg_offset),
                    max = tap.max_count,
                    raw = format_args!("[{x:#x}, {y:#x}, {z:#x}]"),
                    dec = format_args!("[{x}, {y}, {z}]"),
                    "vk diag checkpoint indirect tap"
                );
            }
        }
    }
}
