//! What each of the title's threads does, learned from its own calls.
//!
//! The title names none of its threads, so a thread's role is what it is seen doing: recording draws, posting a frame's token, submitting lists or running the audio DSP. A thread is given a role once; on a split host the first three then keep to the frame's CCD, one system call in the thread's life.

use std::cell::Cell;
use std::collections::HashMap;
use std::sync::Mutex;

/// Presents a [`Tally`] looks back over.
const TALLY_FRAMES: u64 = 32;
/// Draws and dispatches in [`TALLY_FRAMES`] that make a recording thread: a recorder makes about 1,600 a frame in play, the render thread's few come after its role.
const RECORDER_DRAWS: u32 = 2_000;
/// `ExecuteCommandLists` calls in [`TALLY_FRAMES`] that make the submit thread, which makes about 8 a frame.
const SUBMIT_CALLS: u32 = 64;

/// What a title thread was seen doing.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Role {
    /// Records the frame's draws.
    Recorder,
    /// Begins the frame and posts its token.
    Render,
    /// Submits the frame's command lists.
    Submit,
    /// Mixes and decodes audio.
    Audio,
}

impl Role {
    /// Whether the thread works on the lists, tables and descriptors that the recording threads share.
    pub fn is_frame(self) -> bool {
        !matches!(self, Role::Audio)
    }
}

/// Events of one kind since a present, started again when [`TALLY_FRAMES`] have gone by.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Tally {
    since: u64,
    events: u32,
}

impl Tally {
    /// Adds `events` at present `frame`; whether they reach `enough`.
    fn add(&mut self, frame: u64, events: u32, enough: u32) -> bool {
        if frame.saturating_sub(self.since) >= TALLY_FRAMES {
            *self = Self { since: frame, events: 0 };
        }
        self.events = self.events.saturating_add(events);
        self.events >= enough
    }
}

static ROLES: Mutex<Option<HashMap<u32, Role>>> = Mutex::new(None);

/// Forgets the thread's role as it ends, before its number can be another's.
struct Registered(u32);

impl Drop for Registered {
    fn drop(&mut self) {
        if let Some(roles) = ROLES.lock().unwrap_or_else(|e| e.into_inner()).as_mut() {
            roles.remove(&self.0);
        }
    }
}

thread_local! {
    static ROLE: Cell<Option<Role>> = const { Cell::new(None) };
    static UNCOUNTED: Cell<u32> = const { Cell::new(0) };
    static DRAWS: Cell<Tally> = const { Cell::new(Tally { since: 0, events: 0 }) };
    static SUBMITS: Cell<Tally> = const { Cell::new(Tally { since: 0, events: 0 }) };
    static REGISTERED: Cell<Option<Registered>> = const { Cell::new(None) };
}

/// The calling thread does `role`'s work. The first role a thread is given stays.
#[inline]
pub fn noticed(role: Role) {
    if ROLE.get().is_none() {
        first_noticed(role);
    }
}

#[cold]
fn first_noticed(role: Role) {
    ROLE.set(Some(role));
    let tid = crate::os::current_tid();
    ROLES.lock().unwrap_or_else(|e| e.into_inner()).get_or_insert_default().insert(tid, role);
    REGISTERED.set(Some(Registered(tid)));
    let bound = role.is_frame() && super::pin_frame_thread();
    tracing::info!(tid, ?role, bound, "thread placement: a title thread's role is known; bound = it keeps to the frame's CCD");
}

/// The calling thread recorded a draw or a dispatch.
#[inline]
pub(crate) fn recorded() {
    UNCOUNTED.set(UNCOUNTED.get().wrapping_add(1));
}

/// The calling thread closed a list.
pub(crate) fn closed_list() {
    let events = UNCOUNTED.replace(0);
    if ROLE.get().is_none() && tallied(&DRAWS, events, RECORDER_DRAWS) {
        noticed(Role::Recorder);
    }
}

/// The calling thread called `ExecuteCommandLists`.
pub(crate) fn submitted() {
    if ROLE.get().is_none() && tallied(&SUBMITS, 1, SUBMIT_CALLS) {
        noticed(Role::Submit);
    }
}

fn tallied(tally: &'static std::thread::LocalKey<Cell<Tally>>, events: u32, enough: u32) -> bool {
    let mut now = tally.get();
    let reached = now.add(crate::queue::presented(), events, enough);
    tally.set(now);
    reached
}

/// The role of every live thread that has one, by thread number.
pub(crate) fn known() -> HashMap<u32, Role> {
    ROLES.lock().unwrap_or_else(|e| e.into_inner()).clone().unwrap_or_default()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_tally_needs_its_events_within_its_frames() {
        let mut t = Tally::default();
        assert!(!t.add(1, 1_999, 2_000));
        assert!(t.add(2, 1, 2_000));
        let mut slow = Tally::default();
        for frame in 0..10_000 {
            assert!(!slow.add(frame, 60, 2_000), "a few draws a frame never add up over a session (frame {frame})");
        }
        let mut recorder = Tally::default();
        assert!((0..TALLY_FRAMES).any(|frame| recorder.add(frame, 200, 2_000)));
    }

    #[test]
    fn a_thread_that_records_is_a_recorder_until_it_ends() {
        let tid = std::thread::spawn(|| {
            let tid = crate::os::current_tid();
            recorded();
            closed_list();
            assert_eq!(known().get(&tid), None, "one draw makes no recorder");
            (0..RECORDER_DRAWS).for_each(|_| recorded());
            closed_list();
            assert_eq!(known().get(&tid), Some(&Role::Recorder));
            noticed(Role::Audio);
            assert_eq!(known().get(&tid), Some(&Role::Recorder), "the first role stays");
            tid
        })
        .join()
        .expect("the recording thread");
        assert_eq!(known().get(&tid), None, "an ended thread's number is free for another");
    }

    #[test]
    fn a_thread_that_submits_is_the_submit_thread_and_the_render_thread_stays_one() {
        std::thread::spawn(|| {
            let tid = crate::os::current_tid();
            (0..SUBMIT_CALLS).for_each(|_| submitted());
            assert_eq!(known().get(&tid), Some(&Role::Submit));
        })
        .join()
        .expect("the submit thread");
        std::thread::spawn(|| {
            let tid = crate::os::current_tid();
            noticed(Role::Render);
            (0..RECORDER_DRAWS).for_each(|_| recorded());
            closed_list();
            assert_eq!(known().get(&tid), Some(&Role::Render));
        })
        .join()
        .expect("the render thread");
    }
}
