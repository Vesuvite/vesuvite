//! The order in which a card test ends, with the kernel log's clock: what of ours was still there when something was reported.

use std::sync::{Mutex, Once};
use std::time::SystemTime;

static LAST_FENCE: Mutex<Option<SystemTime>> = Mutex::new(None);

unsafe extern "C" {
    fn atexit(call: extern "C" fn()) -> std::ffi::c_int;
}

fn stamp(at: SystemTime) -> String {
    let since = at.duration_since(SystemTime::UNIX_EPOCH).unwrap_or_default();
    format!("{}.{:06}", since.as_secs(), since.subsec_micros())
}

pub(crate) fn says(what: &str) {
    println!("ORDER {} {what}", stamp(SystemTime::now()));
}

pub(crate) fn fence_waited() {
    *LAST_FENCE.lock().unwrap_or_else(|e| e.into_inner()) = Some(SystemTime::now());
}

/// The wait itself is long over when this is said: its own time is printed.
pub(crate) fn last_fence() {
    if let Some(at) = LAST_FENCE.lock().unwrap_or_else(|e| e.into_inner()).take() {
        println!("ORDER {} the last wait for a submission's fence ended", stamp(at));
    }
}

/// Says when the process begins to end; drivers may still have work behind it.
pub(crate) fn tells_the_end_of_the_process() {
    extern "C" fn ends() {
        says(&format!("process {} ends: exit handlers run", std::process::id()));
    }
    static ONCE: Once = Once::new();
    // SAFETY: C's own signature, and the handler only prints.
    ONCE.call_once(|| assert_eq!(unsafe { atexit(ends) }, 0, "no exit handler"));
}
