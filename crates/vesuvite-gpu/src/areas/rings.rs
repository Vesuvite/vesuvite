//! Whether the title comes back to a ring's member only when the card is done with it: by the frame the member was written for, and the completion of the lists that frame began.
//!
//! The title picks a member by a frame counter: threads of its render frame by the render counter, all others by the game's, which may be ahead (`crate::wcheap::ticks`). The lists that use the member are those the render frame with that number records. Each is noted with the render counter at the title's first call on it, or as it names its first resource, whichever is first ([`Frames::names`]): a title list has its serial from its reset on, which may be long before. What of them is not done the host's epoch knows ([`Open`]): the card has a list from its submission until that is finished; one that is not sent reads the member only if it is sent later, which is counted when it happens.
//!
//! **Not seen:** a member whose memory the title locks without the ring's own pick, and a list of one frame that reads the member of the frame before (counted apart, as the lists of the next frame).

use std::collections::{BTreeMap, HashMap, HashSet};

use crate::reclaim::Open;

/// Which counter picked a member.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Picked {
    Render = 0,
    Game = 1,
}

/// A write lock on a member: its frame, and the counter that says so.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Pick {
    pub(super) by: Picked,
    pub(super) frame: u32,
    /// How far the game's counter is ahead of the render frame.
    pub(super) ahead: u32,
}

impl Pick {
    /// The calling thread's, `None` where the title's counters cannot be read.
    pub(super) fn now() -> Option<Pick> {
        Self::of(crate::wcheap::ticks::state())
    }

    fn of(state: crate::wcheap::ticks::State) -> Option<Pick> {
        let (live, render) = (state.live?, state.snapshot?);
        let by = if state.flags? != 0 { Picked::Render } else { Picked::Game };
        Some(Pick { by, frame: if by == Picked::Render { render } else { live }, ahead: live.saturating_sub(render) })
    }
}

/// Render frames remembered: far more than the title has under way.
const FRAMES: usize = 16;

/// The serials of the lists one render frame recorded.
#[derive(Default)]
struct Lists {
    all: Vec<u64>,
    /// Those of `all` not found done.
    left: Vec<u64>,
}

/// The lists each render frame recorded, by its number.
#[derive(Default)]
pub(super) struct Frames {
    frames: BTreeMap<u32, Lists>,
    /// Every serial in `frames`: every list of the title's asks twice.
    named: HashSet<u64>,
}

impl Frames {
    /// The list with `serial` names its first resource in render frame `frame`.
    /// Only the first note of a list counts: a title list's is made in the title's call, and its packets may run when the next frame is rendered.
    pub(super) fn names(&mut self, frame: u32, serial: u64) {
        if !self.named.insert(serial) {
            return;
        }
        let lists = self.frames.entry(frame).or_default();
        lists.all.push(serial);
        lists.left.push(serial);
        if self.frames.len() > FRAMES
            && let Some((_, gone)) = self.frames.pop_first()
        {
            for serial in gone.all {
                self.named.remove(&serial);
            }
        }
    }

    /// What `ask` finds open of the lists of `frame`, or of the first frame after it.
    pub(super) fn open(&mut self, frame: u32, after: bool, ask: impl FnOnce(&mut Vec<u64>) -> Open) -> Open {
        let lists = match after {
            false => self.frames.get_mut(&frame),
            true => self.frames.range_mut(frame..).find(|(f, _)| **f > frame).map(|(_, lists)| lists),
        };
        lists.map(|lists| &mut lists.left).filter(|left| !left.is_empty()).map_or_else(Open::default, ask)
    }
}

/// What a write lock on a member met.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Turn {
    /// A member written for the same frame before.
    Same,
    /// A member not written before.
    First,
    /// A member written for this frame before.
    Again(u32),
}

/// The frame each member was last written for, by its address.
#[derive(Default)]
pub(super) struct Rings(HashMap<u64, u32>);

impl Rings {
    /// The member at `at` is locked to be written for `frame`.
    pub(super) fn locked(&mut self, at: u64, frame: u32) -> Turn {
        match self.0.insert(at, frame) {
            None => Turn::First,
            Some(before) if before == frame => Turn::Same,
            Some(before) => Turn::Again(before),
        }
    }

    /// The member at `at` is freed.
    pub(super) fn freed(&mut self, at: u64) {
        self.0.remove(&at);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::reclaim::ReclaimEpoch;
    use crate::wcheap::ticks::State;

    #[test]
    fn a_member_comes_back_with_the_frame_it_was_written_for() {
        let mut rings = Rings::default();
        assert_eq!((rings.locked(0xA, 5), rings.locked(0xA, 5), rings.locked(0xA, 7)), (Turn::First, Turn::Same, Turn::Again(5)));
        rings.freed(0xA);
        assert_eq!(rings.locked(0xA, 9), Turn::First, "its memory is another member's now");
    }

    #[test]
    fn a_frame_is_open_while_the_card_has_one_of_its_lists() {
        let (epoch, mut frames) = (ReclaimEpoch::<()>::new(), Frames::default());
        // A list reset early has a lower serial than the lists of the frame before the one that records it.
        let early = epoch.begin();
        let [a, b] = [(); 2].map(|()| epoch.begin());
        frames.names(5, a);
        frames.names(5, b);
        frames.names(6, early);
        assert!(!epoch.sent(a, 7) && !epoch.sent(b, 8));
        let open = |frames: &mut Frames, frame, after, finished| frames.open(frame, after, |lists| epoch.open_of(lists, finished, false));
        assert_eq!(open(&mut frames, 5, false, 7), Open { running: Some(b), unsent: None });
        assert_eq!(open(&mut frames, 5, true, 7), Open { running: None, unsent: Some(early) });
        assert_eq!(open(&mut frames, 5, false, 8), Open::default(), "finished, and its flight not taken apart yet");
        assert!(frames.frames[&5].left.is_empty(), "the next question looks at none");
        let up_to = |serial, finished| epoch.open_up_to(serial, finished);
        assert_eq!((up_to(b, 6), up_to(a, 7)), (Open { running: Some(a), unsent: Some(early) }, Open { running: None, unsent: Some(early) }), "the oldest of each");
        assert!(!epoch.sent(early, 8));
        assert_eq!((up_to(b, 8), up_to(0, 0)), (Open::default(), Open::default()), "held still, and done");
        assert_eq!(open(&mut frames, 4, false, 0), Open::default(), "a frame that was never rendered");
        assert_eq!(open(&mut frames, 6, true, 0), Open::default());
    }

    #[test]
    fn a_list_stays_with_the_frame_of_its_first_call() {
        let mut frames = Frames::default();
        frames.names(5, 40);
        // Its packets run, and a part after a cut begins, when the next frame is rendered.
        frames.names(6, 40);
        frames.names(6, 41);
        assert_eq!((&frames.frames[&5].left, &frames.frames[&6].left), (&vec![40], &vec![41]));
    }

    #[test]
    fn a_list_found_done_is_not_named_again() {
        let mut frames = Frames::default();
        frames.names(5, 40);
        frames.names(5, 41);
        let _ = frames.open(5, false, |lists| {
            lists.retain(|&serial| serial != 40);
            Open::default()
        });
        frames.names(6, 40);
        assert_eq!(frames.frames[&5].left, [41]);
        assert!(!frames.frames.contains_key(&6));
    }

    #[test]
    fn the_parts_of_a_cut_list_are_open_until_the_last_is_done() {
        let epoch = ReclaimEpoch::<()>::new();
        let serial = epoch.begin();
        assert!(epoch.share(serial));
        assert!(!epoch.sent(serial, 3));
        let open = |finished, mark| epoch.open_of(&mut vec![serial], finished, mark);
        assert_eq!(open(2, false), Open { running: Some(serial), unsent: None });
        assert_eq!(open(3, true), Open { running: None, unsent: Some(serial) }, "the second part is still recorded");
        assert!(epoch.sent(serial, 5), "met unsent, and sent after all");
        assert_eq!((open(4, false), open(5, false)), (Open { running: Some(serial), unsent: None }, Open::default()));
        let _ = epoch.end_of(serial, true);
        assert_eq!(open(4, false).running, Some(serial));
        let _ = epoch.end_of(serial, true);
        assert_eq!(open(4, false), Open::default());
    }

    #[test]
    fn the_threads_flags_say_which_counter_picked() {
        let state = |flags| State { flags, live: Some(8), snapshot: Some(7) };
        assert_eq!(Pick::of(state(Some(2))), Some(Pick { by: Picked::Render, frame: 7, ahead: 1 }));
        assert_eq!(Pick::of(state(Some(0))), Some(Pick { by: Picked::Game, frame: 8, ahead: 1 }));
        assert_eq!(Pick::of(state(None)), None, "no title thread");
    }

    #[test]
    fn only_the_latest_frames_are_remembered() {
        let mut frames = Frames::default();
        (0..40u32).for_each(|frame| frames.names(frame, u64::from(frame)));
        assert_eq!((frames.frames.len(), frames.frames.first_key_value().unwrap().0), (FRAMES, &24));
        assert_eq!(frames.named.len(), FRAMES, "a frame forgotten takes its serials along");
    }
}
