//! Names the programs that declare a write with no size over the heap ([`super::lines::DECLARED_MOST`]): no rule sees which bytes they write.

use std::cell::Cell;
use std::collections::BTreeSet;
use std::panic::Location;
use std::sync::{Mutex, PoisonError};

const MOST_SAID: usize = 64;

thread_local! {
    /// The last one this thread declared and nobody named yet.
    static LAST: Cell<Option<(u64, u64, &'static Location<'static>)>> = const { Cell::new(None) };
}

pub(super) fn declared(address: u64, len: u64, by: &'static Location<'static>) {
    LAST.set(Some((address, len, by)));
}

/// Asked before a bind, whose program is not to blame for what came earlier, and after it. One load where nothing was declared.
#[inline]
pub(crate) fn name(program: impl FnOnce() -> String) {
    if let Some(last) = LAST.get() {
        LAST.set(None);
        say(program(), last);
    }
}

#[cold]
fn say(program: String, (address, len, by): (u64, u64, &'static Location<'static>)) {
    static SAID: Mutex<BTreeSet<String>> = Mutex::new(BTreeSet::new());
    let mut said = SAID.lock().unwrap_or_else(PoisonError::into_inner);
    if said.len() < MOST_SAID && !said.contains(&program) {
        tracing::info!(program, from = format_args!("{address:#x}"), len, %by, "the fed graphics heap: a program declares a write with no size, so nothing knows which bytes it writes (said once a program, for the first {MOST_SAID}; unsized_card_writes counts all)");
        said.insert(program);
    }
}
