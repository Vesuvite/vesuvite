//! Copies of the title's pictures that a later present reads. The rule stands here and nowhere else:
//! a copy counts once the host has given the list it was recorded in to the card, for the frame the title gave that list in, and it is ordered against the title's own use of the picture.
//!
//! A list keeps what was recorded into it ([`Notes`]); its reset, its refusal and its end drop that. The host's one place of an accepted list (`HostList::note_submitted`) hands it on ([`Sent`]).

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
use std::sync::{Mutex, MutexGuard};

use vesuvite_core::{FaultCounter, FaultKind};
use vesuvite_gpu_abi::{
    BarrierAccess, BarrierLayout, BarrierSync, CmdListHandle, GlobalBarrier, HostBackend, ImageId, LegacyBarrier, ResourceState, TextureBarrier,
};

/// Notes kept at most, for a present that never asks.
const MOST_SENT: usize = 8;

static NO_FRAME: FaultCounter = FaultCounter::new(FaultKind::Fault, "gpu.titlecopy", "sent_without_a_frame")
    .what("a list with a copy for a present reached the card, but no title submission named its frame: the copy is not used");

static OTHER_QUEUE: FaultCounter = FaultCounter::new(FaultKind::Fault, "gpu.titlecopy", "sent_on_a_queue_that_presents_nothing")
    .what("copies for a present in lists of a queue the title presents nothing on: which frame they belong to is not known, and they are not used");

/// A frame of the title's: the queue it presents on and how many presents it posted there, this one with them. Given once, at the title's call (`crate::queue`), to its submissions and to the present itself.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Frame {
    queue: u32,
    post: u64,
}

impl Frame {
    /// Of a call that names no queue: nothing belongs to it.
    pub(crate) const UNKNOWN: Self = Self { queue: 0, post: 0 };

    pub(crate) fn of_queue(queue: u32, post: u64) -> Self {
        Self { queue, post }
    }

    /// Whether the title presented this frame right behind `earlier`.
    pub(crate) fn follows(self, earlier: Self) -> bool {
        self.queue == earlier.queue && self.post == earlier.post + 1
    }

    /// Of a queue of this thread's own: tests that run side by side do not wait for each other's lists.
    #[cfg(test)]
    pub(crate) fn for_test(post: u64) -> Self {
        static QUEUES: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(u32::MAX);
        thread_local! {
            static QUEUE: u32 = QUEUES.fetch_sub(1, Relaxed);
        }
        Self { queue: QUEUE.with(|q| *q), post }
    }
}

/// Whether anything can record a copy for a present. While nothing can, no submission is told its frame and nothing is kept of it.
#[inline(always)]
pub(crate) fn recording() -> bool {
    crate::dlssfg::generating() || crate::hudless::wanted()
}

/// Something of a frame that has its number and is not with the card yet: a submission call of the title's until its lists are named and given, a list with a copy until the host accepts or drops it. While there is one, nobody can say what the frame has.
pub(crate) struct Underway(Frame);

/// By frame, how many [`Underway`] live.
static UNDERWAY: Mutex<Vec<(Frame, usize)>> = Mutex::new(Vec::new());

impl Underway {
    /// `None` for no frame.
    pub(crate) fn of(frame: Frame) -> Option<Self> {
        if frame == Frame::UNKNOWN {
            return None;
        }
        let mut all = lock(&UNDERWAY);
        match all.iter_mut().find(|(of, _)| *of == frame) {
            Some((_, n)) => *n += 1,
            None => all.push((frame, 1)),
        }
        Some(Self(frame))
    }

    pub(crate) fn frame(&self) -> Frame {
        self.0
    }

    fn any(frame: Frame) -> bool {
        lock(&UNDERWAY).iter().any(|(of, _)| *of == frame)
    }
}

impl Drop for Underway {
    fn drop(&mut self) {
        let mut all = lock(&UNDERWAY);
        if let Some(at) = all.iter().position(|(of, _)| *of == self.0) {
            all[at].1 -= 1;
            if all[at].1 == 0 {
                all.swap_remove(at);
            }
        }
    }
}

/// The queues the title has presented on.
static PRESENTING: Mutex<Vec<u32>> = Mutex::new(Vec::new());

/// The title posts its first present on `queue`; said before that present has its number, so that no present of another queue takes its frame's copies for nobody's.
pub(crate) fn queue_presents(queue: u32) {
    lock(&PRESENTING).push(queue);
}

/// What one host list recorded of it since its reset.
pub(crate) struct Notes<T> {
    any: AtomicBool,
    /// The frame the list was submitted in, once it was.
    noted: Mutex<(Option<Underway>, Vec<T>)>,
}

impl<T> Default for Notes<T> {
    fn default() -> Self {
        Self { any: AtomicBool::new(false), noted: Mutex::new((None, Vec::new())) }
    }
}

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(|e| e.into_inner())
}

impl<T> Notes<T> {
    pub(crate) fn note(&self, what: T) {
        lock(&self.noted).1.push(what);
        self.any.store(true, Relaxed);
    }

    #[inline(always)]
    pub(crate) fn any(&self) -> bool {
        self.any.load(Relaxed)
    }

    /// The title submitted the list in its frame `frame`; the card may get it much later, or never.
    #[inline]
    pub(crate) fn given(&self, frame: Frame) {
        if self.any() {
            lock(&self.noted).0 = Underway::of(frame);
        }
    }

    fn take(&self) -> (Option<Underway>, Vec<T>) {
        self.any.store(false, Relaxed);
        std::mem::replace(&mut lock(&self.noted), (None, Vec::new()))
    }

    /// The list is reset, refused or gone: how many notes went with it.
    #[inline]
    pub(crate) fn clear(&self) -> usize {
        if self.any() { self.take().1.len() } else { 0 }
    }
}

/// Not all of a frame's notes are here: what is left does not say what the frame was.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Lost {
    /// Some went: for want of room, with a switching off, or while their queue had presented nothing.
    Gone,
    /// Its present passed a submission the title called before it.
    Underway,
}

/// What the card was given, by the title's frame.
pub(crate) struct Sent<T> {
    noted: VecDeque<(Frame, T)>,
    /// Of each queue the last frame a note of which went without its present.
    lost: Vec<Frame>,
}

impl<T> Sent<T> {
    pub(crate) const fn new() -> Self {
        Self { noted: VecDeque::new(), lost: Vec::new() }
    }

    fn went(&mut self, gone: Frame) {
        match self.lost.iter_mut().find(|lost| lost.queue == gone.queue) {
            Some(lost) => lost.post = lost.post.max(gone.post),
            None => self.lost.push(gone),
        }
    }

    /// The host gave the list of `notes` to the card.
    pub(crate) fn accept(&mut self, notes: &Notes<T>) {
        // Underway until the notes are in here.
        let (underway, noted) = notes.take();
        let frame = underway.as_ref().map_or(Frame::UNKNOWN, Underway::frame);
        if frame == Frame::UNKNOWN {
            if !noted.is_empty() {
                let nth = NO_FRAME.hit();
                if vesuvite_core::should_warn_pow2(nth) {
                    tracing::warn!(nth, "a copy of a title picture belongs to no frame and is not used");
                }
            }
            return;
        }
        self.noted.extend(noted.into_iter().map(|what| (frame, what)));
        let over = self.noted.len().saturating_sub(MOST_SENT);
        for _ in 0..over {
            if let Some((gone, _)) = self.noted.pop_front() {
                self.went(gone);
            }
        }
    }

    /// All of `frame`'s, in the order the card has them, or [`Lost`]. Its queue's older ones go, later ones stay, and so do those of another queue the title presents on.
    pub(crate) fn take(&mut self, frame: Frame) -> Result<Vec<T>, Lost> {
        let (mut own, mut elsewhere) = (Vec::new(), 0);
        for (of, what) in std::mem::take(&mut self.noted) {
            if of == frame {
                own.push(what);
            } else if of.queue == frame.queue {
                if of.post > frame.post {
                    self.noted.push_back((of, what));
                }
            } else if lock(&PRESENTING).contains(&of.queue) {
                self.noted.push_back((of, what));
            } else {
                elsewhere += 1;
                self.went(of);
            }
        }
        if elsewhere != 0 {
            let all = OTHER_QUEUE.add(elsewhere);
            static SAID: AtomicBool = AtomicBool::new(false);
            if !SAID.swap(true, Relaxed) {
                tracing::warn!(all, "copies of title pictures were submitted on a queue the title presents nothing on: they are not used (said once; counted)");
            }
        }
        if self.lost.iter().any(|lost| lost.queue == frame.queue && lost.post >= frame.post) {
            Err(Lost::Gone)
        } else if Underway::any(frame) {
            Err(Lost::Underway)
        } else {
            Ok(own)
        }
    }

    pub(crate) fn clear(&mut self) {
        for (gone, _) in std::mem::take(&mut self.noted) {
            self.went(gone);
        }
    }

    #[cfg(test)]
    pub(crate) fn len(&self) -> usize {
        self.noted.len()
    }
}

/// How many went as those of a queue that presents nothing.
#[cfg(test)]
pub(crate) fn elsewhere_for_test() -> u64 {
    OTHER_QUEUE.get()
}

/// Ahead of our copies: whatever the title did with the pictures is over. It names no layout: the title's own is not known while a list records, and on the card all of them are GENERAL, so none is left or taken back.
const BEHIND_THE_TITLE: GlobalBarrier = GlobalBarrier {
    sync: [BarrierSync::ALL.0, BarrierSync::COPY.0],
    access: [BarrierAccess::COMMON.0, BarrierAccess::COPY_SOURCE.0],
};

/// Behind them: the title may write the pictures again.
const AHEAD_OF_THE_TITLE: GlobalBarrier = GlobalBarrier {
    sync: [BarrierSync::COPY.0, BarrierSync::ALL.0],
    access: [BarrierAccess::COPY_SOURCE.0, BarrierAccess::COMMON.0],
};

/// Copies pictures of the title, no pass of which is open, into ours: `(ours, title's)`. `before` and `after` turn ours.
pub(crate) fn record(
    backend: &dyn HostBackend,
    cmd: CmdListHandle,
    pictures: &[(ImageId, ImageId)],
    before: &[vesuvite_gpu_abi::TextureBarrier],
    after: &[vesuvite_gpu_abi::TextureBarrier],
) {
    backend.cmd_barrier(cmd, &[BEHIND_THE_TITLE], before, &[]);
    for &(ours, titles) in pictures {
        backend.cmd_copy_image_whole(cmd, ours, titles);
    }
    backend.cmd_barrier(cmd, &[AHEAD_OF_THE_TITLE], after, &[]);
}

/// The end of a render pass stores its targets, also those only read, and the pass behind the copy loads and stores them again: no barrier of the title's says any of that.
const PASS_SPLIT: GlobalBarrier = GlobalBarrier {
    sync: [BarrierSync::RENDER_TARGET.0 | BarrierSync::DEPTH_STENCIL.0 | BarrierSync::COPY.0; 2],
    access: [
        BarrierAccess::RENDER_TARGET.0 | BarrierAccess::DEPTH_STENCIL_WRITE.0,
        BarrierAccess::RENDER_TARGET.0 | BarrierAccess::DEPTH_STENCIL_WRITE.0 | BarrierAccess::COPY_SOURCE.0,
    ],
};

/// Copies `target`, a color target of the title's open pass, into `ours`, which rests in `rest`: behind all that was drawn into it, and ahead of all that will be.
pub(crate) fn record_in_a_pass(backend: &dyn HostBackend, cmd: CmdListHandle, target: ImageId, ours: ImageId, rest: ResourceState) {
    let drawn = (BarrierSync::RENDER_TARGET.0, BarrierAccess::RENDER_TARGET.0, BarrierLayout::RENDER_TARGET.0);
    let read = (BarrierSync::COPY.0, BarrierAccess::COPY_SOURCE.0, BarrierLayout::COPY_SOURCE.0);
    let turn = |from: (u32, u32, u32), to: (u32, u32, u32)| {
        let whole = [u32::MAX, 0, 0, 0, 0, 0];
        let one = TextureBarrier { sync: [from.0, to.0], access: [from.1, to.1], layout: [from.2, to.2], image: target, sub: whole, discard: false };
        backend.cmd_barrier(cmd, &[PASS_SPLIT], &[one], &[]);
    };
    let ours_turns = |before: ResourceState, after: ResourceState| {
        backend.cmd_legacy_barriers(cmd, &[LegacyBarrier::ImageTransition { image: ours, subresource: u32::MAX, before: before.0, after: after.0 }]);
    };
    turn(drawn, read);
    ours_turns(rest, ResourceState::COPY_DEST);
    backend.cmd_copy_image_whole(cmd, ours, target);
    ours_turns(ResourceState::COPY_DEST, rest);
    turn(read, drawn);
}
