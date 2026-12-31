//! Push data and set 0 of the title's pipelines, all of the records interface.

use std::ops::Range;

use vesuvite_core::should_warn_pow2;
use vesuvite_gpu_abi::RecordsBind;
use vesuvite_gpu_abi::push_plan::{PUSH_WORDS, ROOTS_AT, head_is_card_address};

use super::*;

#[cfg(test)]
#[path = "records_tests.rs"]
mod tests;

/// Place of the final set's buffer among the bound descriptor buffers.
pub(super) const FINAL_BUFFER: u32 = 0;
const _: () = assert!(FINAL_BUFFER + 1 == crate::descriptors::RECORDS_BUFFERS);
const WORDS: usize = PUSH_WORDS as usize;

static REFUSED: FaultCounter = FaultCounter::new(FaultKind::Fault, "vk.records", "bind_refused").what("a bind of the records interface was refused, and its draw with it");

static BAD_HEAD: FaultCounter = FaultCounter::new(FaultKind::Fault, "vk.records", "push_head").what("push data did not begin with a card address, whose top byte shaders take for 0");

static LISTS_CALLS: FaultCounter = FaultCounter::new(FaultKind::Fault, "vk.records", "lists_calls").what("calls that bound heaps or root words for the slot lists, whose pipelines no longer exist: nothing was recorded");

/// `call` is one of the slot lists' binds: it has nothing left to record into, and says so.
pub(crate) fn refuse_lists_call(call: &'static str) {
    let count = LISTS_CALLS.hit();
    if should_warn_pow2(count) {
        tracing::error!(target: "vesuvite_gpu_vk::cmd", count, call, "a bind of the slot lists was refused: every pipeline is of the records interface");
    }
}

/// The push data of one bind point. Kept, not only sent: our own passes push over it, and the next draw sends it again.
#[derive(Clone, Debug)]
pub(super) struct RecordsPush {
    words: [u32; WORDS],
    first: Range<u8>,
    pixel: Range<u8>,
    /// Bit i: the card may hold something else than word i.
    stale: u64,
    /// The pipeline the words were made for.
    pipeline: Option<PipelineId>,
}

fn bytes_of(words: &[u32]) -> &[u8] {
    // SAFETY: a `u32` is four bytes that may be read as such.
    unsafe { std::slice::from_raw_parts(words.as_ptr().cast(), size_of_val(words)) }
}

/// The words of `range` as bits.
fn bits(range: &Range<u8>) -> u64 {
    range.clone().fold(0, |bits, word| bits | 1 << word)
}

impl RecordsPush {
    pub(super) const NEW: Self = Self { words: [0; WORDS], first: 0..0, pixel: 0..0, stale: u64::MAX, pipeline: None };

    fn take(&mut self, bind: &RecordsBind<'_>, pipeline: Option<PipelineId>) {
        for (i, (kept, &new)) in self.words.iter_mut().zip(bind.push).enumerate() {
            self.stale |= u64::from(*kept != new) << i;
            *kept = new;
        }
        (self.first, self.pixel) = (bind.first.clone(), bind.pixel.clone());
        self.pipeline = pipeline;
    }

    /// The pushes that bring the card up to date, at most one a stage. `lost`: something else was pushed since the last call.
    fn due(&mut self, lost: bool) -> [Range<usize>; 2] {
        if lost {
            self.stale = u64::MAX;
        }
        [self.first.clone(), self.pixel.clone()].map(|stage| {
            let due = self.stale & bits(&stage);
            if due == 0 {
                return 0..0;
            }
            let run = due.trailing_zeros() as usize..WORDS - due.leading_zeros() as usize;
            self.stale &= !due;
            run
        })
    }
}

/// Why `bind` cannot be recorded, whatever the list holds.
fn misshapen(bind: &RecordsBind<'_>) -> Option<&'static str> {
    let (first, pixel) = (&bind.first, &bind.pixel);
    if first.start != 0 || first.end < ROOTS_AT || first.end > PUSH_WORDS {
        return Some("the first stage's words do not start with the host's, or end past the push data");
    }
    (!pixel.is_empty() && (bind.compute || pixel.start < first.end || pixel.end > PUSH_WORDS))
        .then_some("the pixel stage's words lie on the first stage's, past the push data, or beside compute")
}

impl CmdListSlot {
    fn records(&mut self, compute: bool) -> &mut RecordsPush {
        if compute { &mut self.records_compute } else { &mut self.records_gfx }
    }

    /// Whether a draw or dispatch with `info` has its push data.
    pub(super) fn has_records_push(&self, info: &PipelineBindingInfo) -> bool {
        let (push, bound) = if info.bind_point == vk::PipelineBindPoint::COMPUTE {
            (&self.records_compute, self.bound_compute_handle)
        } else {
            (&self.records_gfx, self.bound_gfx_handle)
        };
        push.pipeline.is_some() && push.pipeline == bound
    }

    /// The words last bound for a draw or dispatch, all 0 before the first.
    pub(super) fn records_words(&self, compute: bool) -> &[u32; WORDS] {
        if compute { &self.records_compute.words } else { &self.records_gfx.words }
    }
}

/// Says so where push data does not begin with a card address: shaders then read wrong places (`push_plan::CARD_ADDRESS_BITS`).
pub(super) fn check_head(words: &[u32], by: &'static str) {
    if head_is_card_address(words) {
        return;
    }
    let count = BAD_HEAD.hit();
    if should_warn_pow2(count) {
        tracing::error!(target: "vesuvite_gpu_vk::cmd", count, by, head = ?words.get(..2), "push data does not begin with a card address below 2^56: shaders take its top byte for 0 and read wrong places");
    }
}

impl CmdManager {
    /// The final set 0, which the layout of every pipeline of the title has.
    pub(super) fn final_set0(&self) -> Set0Bind {
        self.descriptors.final_plain_set().map_or(Set0Bind::Final, Set0Bind::Set)
    }

    /// [`HostBackend::cmd_bind_records`](vesuvite_gpu_abi::HostBackend::cmd_bind_records).
    pub fn cmd_bind_records(&self, cmd: CmdListHandle, bind: &RecordsBind<'_>) -> BackendResult<()> {
        self.bind_records(cmd, bind).inspect_err(|e| {
            let count = REFUSED.hit();
            if should_warn_pow2(count) {
                tracing::error!(target: "vesuvite_gpu_vk::cmd", count, pipeline = ?bind.pipeline, compute = bind.compute, "a records bind was refused: {e}");
            }
        })
    }

    fn bind_records(&self, cmd: CmdListHandle, bind: &RecordsBind<'_>) -> BackendResult<()> {
        if let Some(why) = misshapen(bind) {
            return Err(BackendError::InvalidArgument(why.into()));
        }
        let Some(_alive) = self.device.try_live_read() else {
            return Err(BackendError::DeviceLost("device is shutting down".into()));
        };
        let wanted = if bind.compute { vk::PipelineBindPoint::COMPUTE } else { vk::PipelineBindPoint::GRAPHICS };
        let fits = |info: &PipelineBindingInfo| info.bind_point == wanted;
        self.with_slot_mut_locked(cmd, |slot| {
            let fit = match bind.pipeline {
                Some(id) => {
                    let named = self.pipelines.with_bound(id, |named| {
                        let fit = fits(&named.info);
                        if fit {
                            self.bind_pipeline_in_slot_with_parity(slot, id, named.info, Some(named.keep_alive), named.parity);
                        }
                        fit
                    });
                    named.ok_or(BackendError::InvalidHandle("records pipeline"))?
                }
                None => if bind.compute { slot.bound_compute } else { slot.bound_gfx }.as_ref().is_some_and(fits),
            };
            if !fit {
                return Err(match bind.pipeline {
                    None => BackendError::NoPipeline,
                    Some(_) => BackendError::InvalidArgument("the pipeline is one of another bind point".into()),
                });
            }
            let pipeline = if bind.compute { slot.bound_compute_handle } else { slot.bound_gfx_handle };
            slot.records(bind.compute).take(bind, pipeline);
            Ok(())
        })
        .unwrap_or(Err(BackendError::InvalidHandle("command list")))
    }

    /// Before a draw or dispatch: pushes the words the card does not hold.
    pub(super) fn flush_records_push(&self, slot: &mut CmdListSlot, compute: bool, layout: vk::PipelineLayout) {
        let mine = if compute { &mut slot.compute_push_dirty } else { &mut slot.gfx_push_dirty };
        let lost = std::mem::take(mine);
        let runs = slot.records(compute).due(lost);
        self.push_records_runs(slot, compute, layout, runs);
        if push_seen::on() {
            let (id, push) = if compute { (slot.bound_compute_handle, &slot.records_compute) } else { (slot.bound_gfx_handle, &slot.records_gfx) };
            let reads = [push.first.clone(), push.pixel.clone()].map(|words| usize::from(words.start)..usize::from(words.end));
            slot.push_seen.reads(slot.buf.id(), id, compute, &push.words, reads);
        }
    }

    fn push_records_runs(&self, slot: &mut CmdListSlot, compute: bool, layout: vk::PipelineLayout, runs: [Range<usize>; 2]) {
        if runs.iter().all(Range::is_empty) {
            return;
        }
        let buf = slot.buf.work();
        let words = slot.records(compute).words;
        for run in runs.into_iter().filter(|run| !run.is_empty()) {
            if run.start < 2 {
                check_head(&words, "a records pipeline");
            }
            let at = run.start as u32 * 4;
            unsafe { self.device.raw.cmd_push_constants(buf, layout, vk::ShaderStageFlags::ALL, at, bytes_of(&words[run.clone()])) };
            slot.push_seen.pushed(slot.buf.id(), state::PushConstantRangeKey::RECORDS, run.start, &words[run], "a records pipeline");
        }
        *if compute { &mut slot.gfx_push_dirty } else { &mut slot.compute_push_dirty } = true;
        slot.last_push_range = Some(state::PushConstantRangeKey::RECORDS);
    }
}
