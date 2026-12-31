//! Work of another part of this crate inside a list: FSR's passes, whose context outlives neither the list nor the card's use of it.
//!
//! [`CmdManager::with_guest`] holds the device-live guard and the lock of the list's slot for as long as its closure runs, so nobody closes, opens, submits, discards or destroys the list in between, and the device does not end. The closure is `for<'a> FnOnce(Scope<'a>) -> _`: its result cannot name `'a`, so neither [`Scope`] nor [`Work`] gets out, and none of their calls gives a `vk::CommandBuffer`.
//!
//! **Order of locks**, each only ahead of those behind it: a table of the caller's, the device-live guard, the slot table's `alloc`, ONE slot, the guest's own (its history), then the leaves: descriptor rings, `ResourceStore`, `TimingManager`, `RtManager`, the pool cache, `SubmitNotify`, `push_seen`.
//! - `alloc` is ahead of a slot: `remove_if`, `for_each_mut` and `drain_all` wait for a slot while they hold it. So a closure must not make or destroy a list, nor call [`CmdManager`] for the same list. While one destroys the list being recorded, whoever makes another list waits too.
//! - The device-live guard is only ever tried, and a thread that has it gets it again, so asking under a slot never waits. While somebody waits to end the device, other threads are refused as if it had ended.
//! - The queues' turn and `init_state` are never held with a slot: a submission lets go of each slot before it takes them, and settles behind them.
//! - `UpscaleManager`'s tables are held for a look alone, never over a slot.
//! - `ImageRecord::first_use` sits behind `ResourceStore`; when several are held together ([`crate::resource::claim_first_uses`]), they are locked in ascending pointer order, no other lock is taken under them, and all are dropped ahead of [`Scope::begin`].

use super::*;
use crate::prof::BarrierSite;
use crate::program::Program;

static REFUSED: FaultCounter =
    FaultCounter::new(FaultKind::Fault, "vk.cmd", "guest_refused").what("work inside a list that was refused at recording: the list was not open, or of another queue");
static OTHER_QUEUE: FaultCounter =
    FaultCounter::new(FaultKind::Fault, "vk.cmd", "guest_queue").what("submissions refused as a list with work of a guest was sent to another queue than that work was recorded for");

fn refused(counter: &'static FaultCounter, why: std::fmt::Arguments<'_>) -> BackendError {
    let nth = counter.hit();
    if should_warn_pow2(nth) {
        tracing::warn!(target: "vesuvite_gpu_vk::cmd", nth, "vk.cmd.{}: {why} (said at each count that doubles)", counter.name());
    }
    BackendError::InvalidArgument(why.to_string())
}

/// Whose work a recording holds. The recording and each of its submissions in flight keep it alive.
pub(crate) trait Guest: Send + Sync {
    /// The recording is gone and was never accepted by a queue. Told once for each recording, under the slot's lock or by its last owner: set a mark, take no lock.
    fn never_ran(&self);
}

/// The guests of one recording.
pub(super) struct Guests {
    /// Not submitted yet.
    waiting: Vec<Arc<dyn Guest>>,
    /// The only queue the recording may go to; it stays behind a submission, until the list is opened again.
    queue: Option<QueueKind>,
}

impl Guests {
    pub(super) const NONE: Self = Self { waiting: Vec::new(), queue: None };

    fn add(&mut self, queue: QueueKind, guest: Arc<dyn Guest>) {
        self.queue = Some(queue);
        if !self.waiting.iter().any(|g| std::ptr::addr_eq(Arc::as_ptr(g), Arc::as_ptr(&guest))) {
            self.waiting.push(guest);
        }
    }

    /// Refuses a submission to another queue than the guests' own.
    #[inline]
    pub(super) fn admit(&self, queue: QueueKind) -> BackendResult<()> {
        match self.queue {
            Some(own) if own != queue => Err(refused(&OTHER_QUEUE, format_args!("a list with work for the {own:?} queue was submitted to the {queue:?} queue"))),
            _ => Ok(()),
        }
    }

    /// A queue took the recording.
    #[inline]
    pub(super) fn submitted(&mut self) {
        if !self.waiting.is_empty() {
            self.waiting.clear();
        }
    }

    /// The recording is gone; those a queue took are not here any more.
    #[inline]
    pub(super) fn dropped(&mut self) {
        if !self.waiting.is_empty() {
            self.waiting.drain(..).for_each(|guest| guest.never_ran());
        }
    }

    /// A new recording begins.
    #[inline]
    pub(super) fn reset(&mut self) {
        self.dropped();
        self.queue = None;
    }
}

/// An open list, locked. Nothing is recorded before [`Self::begin`].
pub(crate) struct Scope<'a> {
    manager: &'a CmdManager,
    slot: &'a mut CmdListSlot,
}

/// The list with a guest in it.
pub(crate) struct Work<'a> {
    manager: &'a CmdManager,
    slot: &'a mut CmdListSlot,
}

impl CmdManager {
    /// For what must be made ahead of [`Self::with_guest`]; inside there is [`Scope::shaders`].
    pub(crate) fn internal_shaders(&self) -> &InternalShaders {
        &self.shaders
    }

    /// Runs `f` with `cmd` locked, which must be open and of `queue`. `f` must not call the manager for a list, nor make or destroy one.
    pub(crate) fn with_guest<R>(&self, cmd: CmdListHandle, queue: QueueKind, f: impl FnOnce(Scope<'_>) -> BackendResult<R>) -> BackendResult<R> {
        let Some(_alive) = self.device.try_live_read() else {
            return Err(BackendError::DeviceLost("with_guest: device shut down".into()));
        };
        let mut slot = self.lock_slot(cmd).ok_or(BackendError::InvalidHandle("cmd_list"))?;
        if !slot.cb.is_recording() {
            return Err(refused(&REFUSED, format_args!("work for a list that is not open ({:?})", slot.cb)));
        }
        if slot.queue != queue {
            return Err(refused(&REFUSED, format_args!("work for the {queue:?} queue in a list of the {:?} queue", slot.queue)));
        }
        f(Scope { manager: self, slot: &mut slot })
    }
}

impl<'a> Scope<'a> {
    /// Names the recording to the descriptor rings, and is good for nothing else.
    pub(crate) fn lease_owner(&self) -> u64 {
        self.slot.buf.id().as_raw()
    }

    pub(crate) fn shaders(&self) -> &'a InternalShaders {
        &self.manager.shaders
    }

    /// The recording keeps `guest` and takes its work, which is called `what`. Nothing can fail from here on.
    pub(crate) fn begin(self, what: &'static str, guest: Arc<dyn Guest>) -> Work<'a> {
        let Self { manager, slot } = self;
        slot.retain.retain_owned(Arc::clone(&guest));
        slot.guests.add(slot.queue, guest);
        manager.begin_layer(slot, what);
        Work { manager, slot }
    }
}

impl Work<'_> {
    /// Ahead of each command that gives the card work; gives the buffer to record it in.
    fn command(&mut self) -> vk::CommandBuffer {
        self.slot.room.command();
        crate::prof::note_work();
        self.slot.buf.work()
    }

    /// The recording and its flights keep `claimed` images alive as they do the guest, record each claimed first-use transition and tie the recording to it. Ahead of the first barrier of the work.
    pub(crate) fn use_images(&mut self, site: BarrierSite, claimed: impl IntoIterator<Item = crate::resource::ClaimedImage>) {
        let mut first = Vec::new();
        for crate::resource::ClaimedImage { image, image_use, tie } in claimed {
            self.slot.retain.retain(&image.0);
            self.slot.tie_first_use(tie.map(|tie| (image.clone(), tie)));
            if !image_use.first {
                continue;
            }
            let entry = image.entry();
            let (all, any) = (vk::PipelineStageFlags2::ALL_COMMANDS, vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE);
            let (old_layout, stage, access) = crate::resource::barrier_source(image_use, true, false, vk::ImageLayout::UNDEFINED, all, vk::AccessFlags2::MEMORY_WRITE);
            let range = vk::ImageSubresourceRange {
                aspect_mask: entry.aspect,
                base_mip_level: 0,
                level_count: vk::REMAINING_MIP_LEVELS,
                base_array_layer: 0,
                layer_count: vk::REMAINING_ARRAY_LAYERS,
            };
            let barrier = vk::ImageMemoryBarrier2::default()
                .src_stage_mask(stage)
                .src_access_mask(access)
                .dst_stage_mask(all)
                .dst_access_mask(any)
                .old_layout(old_layout)
                .new_layout(vk::ImageLayout::GENERAL)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .image(entry.image)
                .subresource_range(range);
            first.push(barrier);
        }
        if !first.is_empty() {
            self.barrier(site, &vk::DependencyInfo::default().image_memory_barriers(&first));
        }
    }

    /// Writes `data`, whole words and at most 64 KB, at `offset` of `buffer`, as a transfer.
    pub(crate) fn update_buffer(&mut self, buffer: vk::Buffer, offset: u64, data: &[u8]) {
        debug_assert!(offset.is_multiple_of(4) && data.len().is_multiple_of(4) && (4..=65536).contains(&data.len()), "{} bytes at {offset}", data.len());
        let cmd = self.command();
        unsafe { self.manager.device.raw.cmd_update_buffer(cmd, buffer, offset, data) };
    }

    /// Fills `range` of `image`, which is in the general layout, as a transfer.
    pub(crate) fn clear(&mut self, image: vk::Image, range: vk::ImageSubresourceRange, color: vk::ClearColorValue) {
        let cmd = self.command();
        unsafe { self.manager.device.raw.cmd_clear_color_image(cmd, image, vk::ImageLayout::GENERAL, &color, &[range]) };
    }

    pub(crate) fn barrier(&mut self, site: BarrierSite, dep: &vk::DependencyInfo<'_>) {
        crate::prof::note_barrier(site, self.slot.buf.id(), dep);
        unsafe { self.manager.device.raw.cmd_pipeline_barrier2(self.slot.buf.barriers(), dep) };
    }

    /// Runs `program` with `set` bound at 0 under `layout`.
    pub(crate) fn dispatch(&mut self, program: Program, layout: vk::PipelineLayout, set: vk::DescriptorSet, [x, y, z]: [u32; 3]) {
        let device = &self.manager.device;
        let cmd = self.command();
        unsafe {
            device.cmd_bind_program(cmd, vk::PipelineBindPoint::COMPUTE, program);
            device.raw.cmd_bind_descriptor_sets(cmd, vk::PipelineBindPoint::COMPUTE, layout, 0, &[set], &[]);
            device.raw.cmd_dispatch(cmd, x, y, z);
            crate::card_counts::recorded(crate::card_counts::Work::OurDispatches);
        }
    }
}

#[cfg(test)]
mod tests;
