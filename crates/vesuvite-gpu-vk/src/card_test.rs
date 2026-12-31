//! What the card tests of this crate share: a backend and submissions of which nothing is freed while the card may still use it, and a validation layer that is there when it was asked for.

use std::cell::RefCell;

use ash::vk::{self, Handle};
use vesuvite_gpu_abi::{BackendResult, CmdListHandle, CopyBufferRegion, FenceHandle, HostBackend, MemoryKind, MemoryPool, QueueKind};

use crate::VulkanBackend;
use crate::instance::WindowSurfaceDesc;

#[path = "../../vesuvite-gpu/src/list/stencil_card/held.rs"]
mod held;
#[path = "../../vesuvite-gpu/src/list/stencil_card/host_reads.rs"]
mod host_reads;
pub(crate) mod heard;
mod heard_tests;
pub(crate) mod order;
pub(crate) mod report;
mod sent_tests;
#[path = "../../vesuvite-gpu/src/list/stencil_card/validation_asked.rs"]
mod validation_asked;

use heard::{Heard, Judge};
pub(crate) use held::Held;
pub(crate) use host_reads::then_the_host_reads;

/// The longest wait for one submission.
pub(crate) const WAIT_NS: u64 = 20_000_000_000;

/// What a submission needs of the backend.
pub(crate) trait Line {
    fn submit(&self, list: CmdListHandle, fence: FenceHandle) -> BackendResult<()>;
    fn wait(&self, fence: FenceHandle) -> BackendResult<bool>;
    fn reached(&self, fence: FenceHandle) -> u64;
    fn free(&self, list: CmdListHandle, fence: FenceHandle);
}

impl Line for VulkanBackend {
    fn submit(&self, list: CmdListHandle, fence: FenceHandle) -> BackendResult<()> {
        self.queue_submit(QueueKind::Graphics, &[list], &[], &[(fence, 1)])
    }
    fn wait(&self, fence: FenceHandle) -> BackendResult<bool> {
        self.fence_wait_cpu(fence, 1, WAIT_NS)
    }
    fn reached(&self, fence: FenceHandle) -> u64 {
        self.fence_completed_value(fence)
    }
    fn free(&self, list: CmdListHandle, fence: FenceHandle) {
        self.destroy_fence(fence);
        self.destroy_cmd_list(list);
    }
}

/// A closed list on its way to the card, a new fence that it sets to 1, and what else it uses.
pub(crate) struct Sent<T>(Held<(CmdListHandle, FenceHandle, T)>);

impl<T> Sent<T> {
    pub(crate) fn new(line: &impl Line, what: &'static str, list: CmdListHandle, fence: FenceHandle, uses: T) -> Self {
        Self(Held::sent(what, (list, fence, uses), |_| line.submit(list, fence).expect("submit")))
    }

    /// Waits for exactly this submission, calls `after` while list and fence live, frees both and gives back the rest.
    pub(crate) fn done(self, line: &impl Line, after: impl FnOnce()) -> T {
        let (list, fence, uses) = self.0.back(|&(_, fence, _)| {
            let waited = line.wait(fence);
            match (&waited, line.reached(fence)) {
                (Ok(true), 1) => {
                    order::fence_waited();
                    after();
                    Ok(())
                }
                // A lost card may report every value as reached.
                (_, at) => Err(format!("{waited:?}, its fence is at {at}")),
            }
        });
        line.free(list, fence);
        uses
    }
}

/// The backend of a card test. [`Self::finish`] alone frees it: behind a failed check the card may still use anything it made.
pub(crate) struct CardBackend {
    held: Held<VulkanBackend>,
    judge: RefCell<Judge>,
}

impl std::ops::Deref for CardBackend {
    type Target = VulkanBackend;
    fn deref(&self) -> &VulkanBackend {
        &self.held
    }
}

impl CardBackend {
    pub(crate) fn new(surface: WindowSurfaceDesc) -> Self {
        order::tells_the_end_of_the_process();
        let backend = VulkanBackend::new(surface).expect("this test needs the card");
        println!("CARD {}", backend.driver());
        let active = backend.test_device().instance.validation_active();
        assert!(active || !validation_asked::validation_asked(), "the validation layer was asked for and is not there");
        let mut judge = Judge::default();
        if active {
            the_layer_tells_all(&backend, &mut judge);
            report::NvidiasCall::count();
        }
        Self { held: Held::sent("the backend with all it made", backend, |_| ()), judge: RefCell::new(judge) }
    }

    /// Ahead of a list whose messages are to be told from others.
    pub(crate) fn list_begins(&self) {
        self.judge.borrow_mut().hears(self.test_device().instance.hears(), None);
        report::NvidiasCall::count();
    }

    /// The list, which was command buffer `raw`, is through.
    pub(crate) fn list_ends(&self, raw: vk::CommandBuffer) {
        let mut judge = self.judge.borrow_mut();
        judge.hears(self.test_device().instance.hears(), Some((raw.as_raw(), report::NvidiasCall::count())));
        judge.knows_ours(self.raw_handles_made());
    }

    /// `idle` says whether the card is through with everything. Then the backend goes, and every message of the layer is red that [`Judge`] does not leave to NVIDIA. Gives back whether the instance went too.
    pub(crate) fn finish(self, idle: impl FnOnce(&VulkanBackend) -> Result<(), String>) -> bool {
        let Self { held, judge } = self;
        let instance = std::sync::Arc::clone(&held.test_device().instance);
        let on = instance.validation_active();
        let mut judge = judge.into_inner();
        judge.knows_ours(held.raw_handles_made());
        drop(held.back(idle));
        judge.hears(instance.hears(), None);
        let (lines, green) = judge.verdict();
        for (at, line) in lines.iter().enumerate() {
            let line = line.replace('\n', " ");
            if at == 0 { println!("VALIDATION {}, {line}", if on { "on" } else { "off" }) } else { println!("VALIDATION {line}") }
        }
        let last = std::sync::Arc::into_inner(instance);
        let gone = last.is_some();
        drop(last);
        order::says(if gone { "instance destroyed" } else { "NOT SHOWN: the instance is still held by somebody" });
        assert!(green, "the validation layer objects");
        gone
    }
}

/// The layer must report each of more copies into one buffer than its limit for one kind lets through, with nothing between them, when they are recorded: without that its silence says nothing.
/// The list is recorded, closed and given back; it NEVER goes to a queue. It does not vouch for what the layer finds between two submitted lists or queues.
fn the_layer_tells_all(backend: &VulkanBackend, judge: &mut Judge) {
    const TO: &str = "the control's target, never written";
    const COPIES: usize = 14;
    let instance = &backend.test_device().instance;
    let [from, to] = [(); 2].map(|()| backend.create_buffer(MemoryKind::ReadBack, MemoryPool::ReadBack, 4096, false, false).expect("a buffer"));
    backend.set_buffer_debug_name(to, TO);
    judge.hears(instance.hears(), None);
    let cmd = backend.create_cmd_list(QueueKind::Graphics, true).expect("a list");
    backend.cmd_begin_event(cmd, "the control's outer region");
    backend.cmd_begin_event(cmd, "the control's inner region");
    for _ in 0..COPIES {
        backend.cmd_copy_buffer_regions(cmd, to, from, &[CopyBufferRegion { src_offset: 0, dst_offset: 0, size: 4096 }]);
    }
    (0..2).for_each(|_| backend.cmd_end_event(cmd));
    let raw = backend.cmd_manager().raw_cmd_buf(cmd).expect("a command buffer");
    backend.close_cmd_list(cmd).expect("closed");
    let mut said = instance.hears();
    let ours = backend.raw_handles_made();
    backend.destroy_cmd_list(cmd);
    [from, to].into_iter().for_each(|buffer| backend.destroy_buffer(buffer));
    let control = said.take_out(|m| m.text.contains("WRITE_AFTER_WRITE hazard detected") && m.text.contains(TO));
    println!("CONTROL recorded only, {} messages for {COPIES} copies", control.len());
    if let Some(first) = control.first() {
        println!("CONTROL command buffer {:#x}, the layer's fields: {}", raw.as_raw(), first.fields());
    }
    assert!(!control.is_empty(), "the layer does not look at the order");
    assert!(control.len() == COPIES - 1 && said.complete(), "the layer does not tell all: set khronos_validation.enable_message_limit = false");
    judge.hears(said, None);
    // The layer's handles and those the backend lists are the same: the control's buffer is known as ours by nothing but its handle.
    let mut of_control = Judge::default();
    of_control.knows_ours(ours);
    of_control.hears(Heard::default().with(control.into_iter()), Some((raw.as_raw(), 0)));
    let (lines, _) = of_control.verdict();
    println!("CONTROL judged: {}", lines[1].chars().take(200).collect::<String>().replace('\n', " "));
    assert!(lines.len() == 2 && lines[1].starts_with(&format!("RED names a handle of ours {}x", COPIES - 1)), "a handle of ours is not known as ours");
}
