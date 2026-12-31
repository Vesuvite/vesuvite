//! `VSV_FRAME_ORDER`: writes what a few whole frames ran, in submission order, with the memory each step may read and write; `tools/frame-order` reads the file.

mod log;
mod session;
#[cfg(test)]
mod tests;
mod touch;
mod write;

use std::sync::atomic::{AtomicU8, Ordering};

use crate::cardzones::{OnList, TitleQueue};
use crate::host::HostList;

pub(crate) use log::{Entry, LogSlot, Op, Program, ProgramStage, Work};
pub(crate) use session::{Landed, LayerLog};
#[cfg(test)]
pub(crate) use session::WARM as PRESENTS_AHEAD;
pub(crate) use touch::{Images, Place, Reach, Touch, Unknown, Shadows, Via, depth_planes, host_image_place, image_place, of_buffer, of_texture, push_view};

pub(crate) const ENV: &str = "VSV_FRAME_ORDER";

const OFF: u8 = 0;
/// Asked for, its start not reached.
const WAITING: u8 = 1;
/// Lists keep logs.
const LOGGING: u8 = 2;
/// Every wanted frame is sent; the last ones still run on the card.
const LANDING: u8 = 3;

static PHASE: AtomicU8 = AtomicU8::new(OFF);

/// Whether lists keep logs now.
#[inline(always)]
pub(crate) fn on() -> bool {
    PHASE.load(Ordering::Relaxed) == LOGGING
}

#[inline(always)]
pub(crate) fn busy() -> bool {
    PHASE.load(Ordering::Relaxed) >= LOGGING
}

/// When the recording begins.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Start {
    /// A little after a `.veprof` recording started.
    Recording,
    /// At this many presents.
    Present(u64),
}

const MOST_FRAMES: u64 = 16;

/// `FRAMES` or `FRAMES@PRESENT`.
fn parse(value: &str) -> Result<(u64, Start), String> {
    let (frames, start) = match value.trim().split_once('@') {
        None => (value.trim(), Start::Recording),
        Some((frames, at)) => (frames, Start::Present(at.parse().map_err(|_| format!("{at:?} is no present number"))?)),
    };
    let frames = frames.parse().map_err(|_| format!("{frames:?} is no number of frames"))?;
    if !(1..=MOST_FRAMES).contains(&frames) {
        return Err(format!("{frames} frames asked for, 1 to {MOST_FRAMES} are possible"));
    }
    Ok((frames, start))
}

/// Reads the variable; true when frames are to be recorded, which needs the card's times from the start.
#[cold]
pub(crate) fn wanted() -> bool {
    let Some(value) = std::env::var(ENV).ok().filter(|v| !v.trim().is_empty() && v.trim() != "0") else {
        return false;
    };
    match parse(&value) {
        Ok((frames, start)) => {
            tracing::info!(frames, ?start, "frame order: waiting to record ({ENV})");
            session::wait(frames, start);
            true
        }
        Err(why) => {
            tracing::error!(value, why, "frame order: {ENV} is not FRAMES or FRAMES@PRESENT; nothing is recorded");
            false
        }
    }
}

/// At each present.
#[inline(always)]
pub(crate) fn presented() {
    if PHASE.load(Ordering::Relaxed) != OFF {
        session::presented(vesuvite_perf_format::recorder::session_id() != 0);
    }
}

/// Who asks for barriers on a thread unless it says so ([`asking`]).
const LAYER: &str = "layer";

thread_local! {
    static ASKER: std::cell::Cell<&'static str> = const { std::cell::Cell::new(LAYER) };
}

/// Until it is dropped, its asker's barriers are asked for on this thread.
pub(crate) struct Asking(Option<&'static str>);

impl Drop for Asking {
    #[inline(always)]
    fn drop(&mut self) {
        if let Some(before) = self.0 {
            ASKER.set(before);
        }
    }
}

/// The title's own barriers.
pub(crate) const TITLE: &str = "title";

/// Names who asks for the barriers recorded on this thread from here on.
#[inline(always)]
pub(crate) fn asking(who: &'static str) -> Asking {
    Asking(on().then(|| ASKER.replace(who)))
}

/// Notes a barrier asked for, which the next barrier command holds.
#[inline(always)]
pub(crate) fn asked(log: &LogSlot, ask: vesuvite_gpu_abi::BarrierAsk) {
    if on() {
        log.add(Entry::Asked { who: ask.own.unwrap_or_else(|| ASKER.get()), own: ask.own.is_some(), all_commands: ask.all_commands });
    }
}

/// Notes an operation of the title about to be recorded into `list`; the backend's commands from here on are its.
#[inline(always)]
pub(crate) fn op(list: &HostList, op: impl FnOnce() -> Op) {
    if on() {
        list.zones.order().add(Entry::Op(op()));
    }
}

/// Notes a barrier call of the title.
#[inline(always)]
pub(crate) fn barrier(list: &HostList, named: impl FnOnce() -> Vec<Touch>) {
    if on() {
        list.zones.order().add(Entry::Barrier(named()));
    }
}

/// Notes a value the title has the card write at the bottom of the pipe, or waits for.
#[inline(always)]
pub(crate) fn value(list: &HostList, what: &'static str, address: u64, value: u64) {
    if on() {
        list.zones.order().add(Entry::Value(what, address, value));
    }
}

/// Notes a wait or signal of one of the title's queues.
#[inline(always)]
pub(crate) fn edge(what: &'static str, queue: Option<TitleQueue>, object: u64, value: u64) {
    if on() {
        session::edge(what, queue, object, value);
    }
}

/// Notes a hidden copy of the layer's own in `list`, which the title never asked for; `kind` begins with "ours: ".
#[inline(always)]
pub(crate) fn ours(list: &HostList, kind: &'static str, touches: impl FnOnce() -> Vec<Touch>) {
    debug_assert!(kind.starts_with("ours: "));
    op(list, || Op { kind, touches: touches(), ..Op::default() });
}

/// `lists` were sent to the card in this order as `submission`, with the layer's own between them.
#[inline(always)]
pub(crate) fn sent(submission: u64, queue: TitleQueue, lists: &[&OnList], layers: impl FnOnce() -> Vec<LayerLog>) {
    if busy() {
        session::sent(submission, queue, lists.iter().map(|z| (z.recorded(), z.order().take())).collect(), layers());
    }
}

/// `submission` has run.
#[inline(always)]
pub(crate) fn landed(submission: u64, times: impl FnOnce() -> Landed) {
    if busy() && session::awaits(submission) {
        session::landed(submission, times());
    }
}
