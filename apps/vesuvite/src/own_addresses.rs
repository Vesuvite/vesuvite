//! The title's address ranges, kept before anything else of this process can lie in them. On Windows a program with high-entropy addresses, as ours is, has its heaps and stacks anywhere in about the first TiB, so now and then one lies where the title's memory must; then `vesuvite` starts itself again, and the system draws other addresses.
//!
//! Without high entropy the ranges would be free but for one: Windows then fills the address space from the bottom, and mimalloc's first arena, 1 GiB made before `main`, would lie over the graphics heap's at every start.

use std::ffi::{OsStr, OsString};

/// How often this start began anew already, for the process that is started.
const RESTARTS: &str = "VSV_ADDRESS_RESTARTS";
/// About one start in sixteen needs one.
const MOST: u32 = 3;

/// The restart to come after `before` of them; none if they are used up, or if the count cannot be read.
fn next(before: Option<&OsStr>) -> Option<u32> {
    let before = before.map_or(Some(0), |count| count.to_str()?.parse::<u32>().ok())?;
    (before < MOST).then_some(before + 1)
}

/// Keeps the ranges by `reserve`, or starts this program again with the same arguments, environment, folder and output and waits for it: its exit code then. An error, in the words of `reserve`, once that was done [`MOST`] times.
fn keep(reserve: impl FnOnce() -> Result<(), String>) -> Result<Option<i32>, String> {
    let before = std::env::var_os(RESTARTS);
    // SAFETY: `main` has only parsed the arguments; no thread of ours runs. A process the title starts in our place counts from the beginning.
    unsafe { std::env::remove_var(RESTARTS) };
    let Err(why) = reserve() else { return Ok(None) };
    vesuvite_core::logging::init();
    let Some(restart) = next(before.as_deref()) else {
        return Err(why);
    };
    println!(
        "addresses      not free for the title in this process: vesuvite starts itself again ({restart} of at most {MOST})"
    );
    tracing::info!(
        restart,
        most = MOST,
        why,
        "addresses: a range of the title's is taken in this process, vesuvite starts itself again"
    );
    let args: Vec<OsString> = std::env::args_os().skip(1).collect();
    again(&args, restart)
        .map(Some)
        .map_err(|error| format!("{why}; vesuvite could not start itself again: {error}"))
}

fn again(args: &[OsString], restart: u32) -> std::io::Result<i32> {
    let mut command = std::process::Command::new(std::env::current_exe()?);
    command.args(args).env(RESTARTS, restart.to_string());
    #[cfg(windows)]
    windows::leave_the_end_to_the_child();
    let mut child = command.spawn()?;
    #[cfg(windows)]
    let _tied = windows::tie(&child).inspect_err(|error| tracing::warn!(%error, "addresses: if this process is ended by force, the one it started goes on"));
    child
        .wait()?
        .code()
        .ok_or_else(|| std::io::Error::other("it ended without an exit code"))
}

#[cfg(windows)]
pub use windows::{at_start, kept, say};

#[cfg(windows)]
#[path = "own_addresses/windows.rs"]
mod windows;

#[cfg(test)]
#[path = "own_addresses/tests.rs"]
mod tests;
