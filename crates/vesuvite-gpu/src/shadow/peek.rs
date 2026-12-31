//! What [`found`] would answer, for the check of late packets: no copy is made, no answer kept, no use noted.

use super::*;

/// What an ask for title memory would be given.
pub(crate) enum Peeked {
    Copy(Arc<Shadow>),
    /// A copy that the ask would make.
    Unmade,
    /// None: the ask is refused.
    Refused,
}

/// [`found`] of `len` bytes at `address`, looked up only.
pub(crate) fn peek(address: u64, len: u64) -> Peeked {
    let Some(end) = address.checked_add(len.max(1)) else { return Peeked::Refused };
    if crate::pieces::holds(address, len) {
        return crate::pieces::peek(address).flatten().map_or(Peeked::Refused, Peeked::Copy);
    }
    if let Some(shadow) = crate::fixed::answer(address) {
        return Peeked::Copy(shadow);
    }
    let map = buffers();
    let Some((key, ..)) = holding_span(&map, address, end) else {
        drop(map);
        return peek_outside(address, end);
    };
    let entry = &map[&key];
    match &entry.shadow {
        // Its uploaded copy is replaced at the next ask once a buffer has left its class.
        Some(shadow) if entry.object.as_ref().is_none_or(|object| object.in_class()) || shadow.uploaded.is_none() => Peeked::Copy(shadow.clone()),
        _ if refused_at_plan(entry) => Peeked::Refused,
        _ => Peeked::Unmade,
    }
}

/// [`peek`] of memory in no title buffer.
fn peek_outside(address: u64, end: u64) -> Peeked {
    if address < NULL_PAGE {
        return Peeked::Refused;
    }
    if heap_ask(address, end).is_some() {
        return crate::heapfeed::copy_holding(address, 1).map_or(Peeked::Unmade, |fed| Peeked::Copy(fed.clone()));
    }
    let (start, len) = window_of(address, end, WINDOW);
    if start < NULL_PAGE {
        return Peeked::Refused;
    }
    LOOSE.lock().unwrap_or_else(|e| e.into_inner()).get(&(start, len)).map_or(Peeked::Unmade, |window| Peeked::Copy(window.clone()))
}
