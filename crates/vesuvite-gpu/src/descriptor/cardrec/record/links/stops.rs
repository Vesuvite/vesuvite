//! Where a test holds a thread: at named points of a link, a note and a work-off.

use std::cell::RefCell;

use crate::descriptor::cardrec::now::Key;
use crate::descriptor::test_gate::TestGate;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Stop {
    /// A view call that looked for its buffer's copy, before it takes the place.
    CopyLooked,
    /// A list that read the view heap's copies, before it looks whether they changed.
    SetRead,
    /// A link, before it takes C.
    BeforeHold,
    /// A link in its hold: answered, the record not stored.
    Answered,
    /// A link, after its hold.
    AfterHold,
    /// A change: the state is written, its key not noted.
    BeforeNote,
    AfterNote,
    /// A work-off before it takes C.
    WorkOff,
    /// A submission, about to do its point 1.
    Collect,
    /// The count of keys that wait, between its two loads.
    BetweenCounts,
    /// A number asked again, in the hold: answered, its word not stored.
    AskedAgain,
    /// A bind of a persistent table, with nothing noted left to work off, before its two counts.
    CaughtUp,
    /// A view found by its key, before the object behind it is looked at.
    ViewFound,
    /// A version whose table is read, before it looks whether a write came meanwhile.
    TableRead,
}

thread_local! {
    static HELD: RefCell<Vec<(Stop, Option<Key>, TestGate)>> = const { RefCell::new(Vec::new()) };
}

/// The calling thread's next time at `stop`, with `key` if one is given, waits at `gate`.
pub(crate) fn hold_at(stop: Stop, key: Option<Key>, gate: &TestGate) {
    HELD.with_borrow_mut(|held| held.push((stop, key, gate.clone())));
}

pub(crate) fn at(stop: Stop, key: Option<Key>) {
    let gate = HELD.with_borrow_mut(|held| {
        let at = held.iter().position(|(s, k, _)| *s == stop && (k.is_none() || *k == key))?;
        Some(held.remove(at).2)
    });
    if let Some(gate) = gate {
        gate.pause();
    }
}
