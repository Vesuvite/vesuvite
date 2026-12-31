//! A moment in which no thread runs a list's packets, for the end of the run.

use super::*;

/// What `look` finds while this thread has the recording of every list and none can be made: no thread is between two calls of one packet, and all it wrote before is seen. None if a recording stays with its thread for `limit`. Recording goes on afterwards; `look` asks for no recording and no list.
pub(crate) fn while_none_records<T>(limit: Duration, look: impl FnOnce() -> T) -> Option<T> {
    if holds_recording() {
        return None;
    }
    let until = Instant::now() + limit;
    // Behind the registry's lock, which the last one to let go of a list takes.
    let alive: Vec<Arc<Work>>;
    let registry = lists();
    alive = registry.values().filter_map(Weak::upgrade).collect();
    let mut recs = Vec::with_capacity(alive.len());
    for work in &alive {
        let rec = loop {
            if let Some(rec) = work.free() {
                break rec;
            }
            if Instant::now() >= until {
                return None;
            }
            std::thread::sleep(LOOK_AGAIN);
        };
        recs.push(rec);
    }
    Some(look())
}
