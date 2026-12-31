//! Tells whoever times a list ([`CardWorkWatch`]) of each command ahead of recording it.
//!
//! Every call stands behind the flush of the deferred barriers its command needs, so a barrier is told of right ahead of the real `vkCmdPipelineBarrier2` and the command behind it. Being told changes nothing that is recorded but the timestamp the watch asks for.

use super::*;
use vesuvite_gpu_abi::{CardWorkWatch, WorkBarrier, WorkImage};
use std::collections::HashMap;

/// The watch of one recording.
pub(super) struct Watched {
    cmd: CmdListHandle,
    watch: Arc<dyn CardWorkWatch>,
    /// Images whose layout a pending barrier changes; a barrier command names the largest it holds.
    layouts: HashMap<vk::Image, WorkImage>,
}

pub(super) fn image(entry: &VkImageEntry) -> WorkImage {
    WorkImage { width: entry.desc.width as u32, height: entry.desc.height, format: format_name(entry.vk_format) }
}

/// The name of `format`, made once.
fn format_name(format: vk::Format) -> &'static str {
    static NAMES: Mutex<Option<HashMap<vk::Format, &'static str>>> = Mutex::new(None);
    let mut names = NAMES.lock().unwrap_or_else(|e| e.into_inner());
    names
        .get_or_insert_with(HashMap::new)
        .entry(format)
        .or_insert_with(|| Box::leak(format!("{format:?}").into_boxed_str()))
}

fn changes_layout(b: &vk::ImageMemoryBarrier2<'_>) -> bool {
    b.old_layout != b.new_layout
}

pub(super) fn note_layout(slot: &mut CmdListSlot, b: &vk::ImageMemoryBarrier2<'_>, entry: &VkImageEntry) {
    if let Some(w) = slot.watched.as_mut()
        && changes_layout(b)
    {
        w.layouts.insert(b.image, image(entry));
    }
}

impl CmdManager {
    /// Tells `watch` of the rest of the recording; false for a list that is not open or a queue without timestamps.
    pub fn cmd_watch_work(&self, cmd: CmdListHandle, watch: Arc<dyn CardWorkWatch>) -> bool {
        self.with_slot_mut(cmd, |slot| {
            let can = slot.cb.is_recording() && self.timing.queue_queries(slot.queue).timestamps;
            if can {
                slot.watched = Some(Box::new(Watched { cmd, watch, layouts: HashMap::new() }));
            }
            can
        })
        .unwrap_or(false)
    }

    /// Call right ahead of the command, behind every flush it does. Also the second witness that the list holds something ([`ListBuffer`]).
    #[inline]
    #[track_caller]
    pub(super) fn begin_work(&self, slot: &mut CmdListSlot, work: impl FnOnce() -> CardWork) {
        slot.buf.told(std::panic::Location::caller());
        slot.room.command();
        if let Some(w) = slot.watched.as_deref() {
            let (cmd, stamp) = (w.cmd, w.watch.begins(work()));
            self.stamp(slot, cmd, stamp);
        }
    }

    /// Tells the watch of what the next copy moves.
    #[inline]
    pub(super) fn tell_copy(&self, slot: &CmdListSlot, ends: impl IntoIterator<Item = (vesuvite_gpu_abi::CopyEnd, vesuvite_gpu_abi::CopyEnd)>) {
        if let Some(w) = slot.watched.as_deref() {
            ends.into_iter().for_each(|(to, from)| w.watch.copies(to, from));
        }
    }

    /// Tells the watch of a barrier that joins the pending ones; `own` is the backend's place that asks for it, none for the caller's.
    #[inline]
    pub(super) fn ask_barrier(&self, slot: &CmdListSlot, own: Option<crate::prof::BarrierSite>, stages: impl IntoIterator<Item = vk::PipelineStageFlags2>) {
        if let Some(w) = slot.watched.as_deref() {
            let all_commands = stages.into_iter().any(|s| s.contains(vk::PipelineStageFlags2::ALL_COMMANDS));
            w.watch.asked(vesuvite_gpu_abi::BarrierAsk { own: own.map(crate::prof::BarrierSite::name), all_commands });
        }
    }

    /// [`Self::begin_work`] of the barrier command that `img` goes in.
    pub(super) fn begin_barrier(&self, slot: &mut CmdListSlot, all_commands: bool, img: &[vk::ImageMemoryBarrier2<'_>]) {
        let Some(w) = slot.watched.as_deref_mut() else {
            return;
        };
        let changed = || img.iter().filter(|b| changes_layout(b));
        let image = changed()
            .filter_map(|b| w.layouts.get(&b.image).copied())
            .max_by_key(|i| u64::from(i.width) * u64::from(i.height));
        let layouts = changed().count() as u32;
        for b in img {
            w.layouts.remove(&b.image);
        }
        self.begin_work(slot, || CardWork::Barrier(WorkBarrier { all_commands, layouts, image }));
    }

    /// The last command is recorded.
    pub(super) fn end_watch(&self, slot: &mut CmdListSlot) {
        if let Some(w) = slot.watched.take() {
            self.stamp(slot, w.cmd, w.watch.ends());
        }
    }

    fn stamp(&self, slot: &mut CmdListSlot, cmd: CmdListHandle, at: Option<(QueryPoolHandle, u32)>) {
        if let Some((pool, index)) = at {
            self.write_timestamp_in(slot, cmd, pool, index, ListBuffer::barriers);
        }
    }
}
