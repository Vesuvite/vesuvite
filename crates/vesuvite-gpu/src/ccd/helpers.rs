//! Where the list workers (`crate::workers`, `vesuvite-list-<i>`) run on a host split between CCDs: `VSV_HELPERS_ON`.
//!
//! Unset, nobody binds them. They start with the device, before the thread placement is decided, so they keep the processors the process was started with, both halves. `title` binds them to the frame's half, beside the recording, render and submit threads whose tables they read; `other` to the background workers' half, which leaves the frame's to those threads; `all` to every processor of the process. Which is best was not measured when this was written.
//!
//! Workers that run when the split is decided are bound then, from outside; one that starts later binds itself. Each binding is read back, and one that did not take is an error in the log. Without two halves (one CCD, `VSV_CCD_SPLIT=0`, Windows) the setting has no effect, which is said.

use std::ffi::OsStr;
use std::sync::{Mutex, MutexGuard, OnceLock};

use super::{Halves, listed};

const ENV: &str = "VSV_HELPERS_ON";

/// A value of [`ENV`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum On {
    Title,
    Other,
    All,
}

impl On {
    fn mask(self, halves: Halves) -> u64 {
        match self {
            Self::Title => halves.frame,
            Self::Other => halves.background,
            Self::All => halves.process,
        }
    }
}

/// What a value of [`ENV`] asks for; none if it is unset or empty.
fn asked(value: Option<&OsStr>) -> Result<Option<On>, String> {
    match value.map(|value| value.to_str().map(str::trim)) {
        None | Some(Some("")) => Ok(None),
        Some(Some("title")) => Ok(Some(On::Title)),
        Some(Some("other")) => Ok(Some(On::Other)),
        Some(Some("all")) => Ok(Some(On::All)),
        Some(_) => Err(format!("{:?} is none of title, other and all", value.unwrap_or_default())),
    }
}

/// The run's setting, read once; a value that is refused is said and counts as unset.
fn setting() -> Option<On> {
    static SETTING: OnceLock<Option<On>> = OnceLock::new();
    *SETTING.get_or_init(|| {
        asked(std::env::var_os(ENV).as_deref()).unwrap_or_else(|why| {
            tracing::error!(why, "thread placement: {ENV} is refused; the list workers stay unbound, as without it");
            None
        })
    })
}

/// The setting as the log names it.
pub(super) fn named() -> &'static str {
    match setting() {
        None => "unset",
        Some(On::Title) => "title",
        Some(On::Other) => "other",
        Some(On::All) => "all",
    }
}

struct Workers {
    /// The thread numbers of those that run.
    alive: Vec<u32>,
    /// What each is bound to, once that is decided.
    mask: Option<u64>,
}

static WORKERS: Mutex<Workers> = Mutex::new(Workers { alive: Vec::new(), mask: None });

fn workers() -> MutexGuard<'static, Workers> {
    WORKERS.lock().unwrap_or_else(|e| e.into_inner())
}

/// A list worker while it runs.
pub(crate) struct Here(u32);

/// The calling thread is a list worker from now on, bound if it is decided to what.
pub(crate) fn begins() -> Here {
    let tid = crate::os::current_tid();
    let mut workers = workers();
    workers.alive.push(tid);
    if let Some(mask) = workers.mask {
        bind(tid, mask);
    }
    Here(tid)
}

impl Drop for Here {
    fn drop(&mut self) {
        // Its number may be another thread's next.
        workers().alive.retain(|&tid| tid != self.0);
    }
}

/// The placement is decided: `halves`, or a host that is not split.
pub(super) fn decided(halves: Option<Halves>) {
    let Some(on) = setting() else { return };
    let Some(halves) = halves else {
        tracing::warn!("thread placement: {ENV}={} has no effect: the process is not split between two halves (one CCD, VSV_CCD_SPLIT=0, VSV_CORES or Windows); the list workers stay unbound", named());
        return;
    };
    let mask = on.mask(halves);
    let mut workers = workers();
    workers.mask = Some(mask);
    workers.alive.iter().for_each(|&tid| bind(tid, mask));
}

/// Binds worker `tid` to `mask` and reads back whether it is.
fn bind(tid: u32, mask: u64) {
    let refused = super::confine(tid, mask).err();
    let held = super::held_by(tid);
    if refused.is_some() || held != Some(mask) {
        tracing::error!(
            tid,
            asked = listed(mask),
            held = held.map(listed),
            refused = refused.map(|error| error.to_string()),
            "thread placement: a list worker is not bound where {ENV}={} asks",
            named()
        );
    }
}

#[cfg(test)]
#[path = "helpers_tests.rs"]
mod tests;
