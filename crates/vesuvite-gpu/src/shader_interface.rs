//! Whether this run can start: the title's shaders read the final records in the title's own tables (`crate::descriptor::cardrec`), and a card that cannot run them ends the start. Beside it the switches of older builds that chose something else.

use std::ffi::OsStr;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU32, Ordering::Relaxed};

mod refused;
pub use refused::{EXIT_NO_RECORDS, RefusalKind, StartRefused};

const SETTING: &str = "VSV_SHADER_INTERFACE";

/// Why the start was refused before the first pipeline asked (`crate::pipeline::interface`).
static REFUSED: OnceLock<&'static str> = OnceLock::new();

pub(crate) fn refused_by_card() -> Option<&'static str> {
    REFUSED.get().copied()
}

const LISTS: &str = "VSV_LISTS";

const COMPARE: &str = "VSV_RECORD_COMPARE";

/// Of the walks of binds that read records, one in this many is compared with what the slot lists' bind finds.
static COMPARED_ONE_IN: AtomicU32 = AtomicU32::new(1024);

/// [`COMPARED_ONE_IN`]: one load, the same answer for the whole run.
#[inline]
pub(crate) fn compared_one_in() -> u32 {
    COMPARED_ONE_IN.load(Relaxed)
}

/// How many walks `value` asks for one compare in, or what to say of a value that is no choice.
fn compare_asked(value: Option<&OsStr>) -> Result<u32, String> {
    match value.map(|value| value.to_str()) {
        None | Some(Some("1024")) => Ok(1024),
        Some(Some("64")) => Ok(64),
        Some(_) => Err(format!("{COMPARE}={:?} is neither `64` nor `1024`", value.unwrap_or_default())),
    }
}

/// Whether the start may go on by `interface` and `lists`, the values of two switches that choose nothing any more, or what to say of one that asks for slot lists.
fn asks_for_no_lists(interface: Option<&OsStr>, lists: Option<&OsStr>) -> Result<(), String> {
    match interface.map(|value| value.to_str()) {
        None | Some(Some("records")) => {}
        Some(Some("lists")) => return Err(format!("{SETTING}=lists is no longer supported; slot lists were removed")),
        Some(_) => return Err(format!("{SETTING}={:?} is no value: leave it unset", interface.unwrap_or_default())),
    }
    if lists.is_some_and(|value| value == "on") { Err(format!("{LISTS}=on is no longer supported; slot lists were removed")) } else { Ok(()) }
}

const POSITIONS: &str = "VSV_RT_POSITION_FETCH";

/// Six ray programs have a records form with position fetch only: a start that switches it off would leave their dispatches out.
fn positions_asked(value: Option<&str>) -> Result<(), String> {
    if crate::shader_replace::parse_rt_position_fetch_env(value) { Ok(()) } else { Err(format!("{POSITIONS}={} is not supported by the game: six ray programs on records need position fetch", value.unwrap_or_default())) }
}

/// Switches of older builds, which do nothing: every program takes records without the first three, and what the others turned on is no longer built. `VSV_LISTS=on` ends the start ([`asks_for_no_lists`]).
const GONE: [&str; 8] = ["VSV_RECORDS_ALL", "VSV_RECORDS_UNCOMPARED", "VSV_RECORDS_TAKE", "VSV_LIST_BORDERS", "VSV_COPY_MEMO", "VSV_PICKS_AT_BIND", "VSV_ROOT_VIEW_SIZES", LISTS];

/// What to warn of where `set` finds one of [`GONE`] in the environment.
fn gone(set: impl Fn(&str) -> bool) -> Option<String> {
    let set: Vec<&str> = GONE.into_iter().filter(|name| set(name)).collect();
    (!set.is_empty()).then(|| format!("{} set, which this build no longer has: ignored", set.join(" and ")))
}

/// Reads [`COMPARE`], and ends the start where a switch asks for slot lists. Expects: called once, before the backend is made and the title runs, by whoever starts it. The backend is made then, and [`settle`] is told what its card refuses.
pub fn read_at_start() -> Result<(), StartRefused> {
    let value = std::env::var_os(SETTING);
    asks_for_no_lists(value.as_deref(), std::env::var_os(LISTS).as_deref()).map_err(StartRefused::by_switch)?;
    positions_asked(std::env::var(POSITIONS).ok().as_deref()).map_err(StartRefused::by_switch)?;
    let compared = std::env::var_os(COMPARE);
    let one_in = compare_asked(compared.as_deref()).map_err(StartRefused::by_switch)?;
    if let Some(why) = gone(|name| std::env::var_os(name).is_some()) {
        tracing::warn!("shader interface: {why}");
    }
    COMPARED_ONE_IN.store(one_in, Relaxed);
    if let Some(value) = value {
        tracing::warn!("shader interface: {SETTING}={} set, which chooses nothing any more: ignored", value.display());
    }
    let by = compared.map_or_else(|| format!("{COMPARE} not set"), |value| format!("{COMPARE}={}", value.display()));
    tracing::info!("view records: one walk in {one_in} of a thread's is compared with the slot lists' bind, by {by}");
    Ok(())
}

/// The backend stands, and `refused` is why its card cannot run records, if it cannot: that ends the start. Told by the game and by a preparation for it alike, before either makes a pipeline or a record. More can fail than the card is asked for here, which [`stands`] says.
pub fn settle(refused: Option<&str>) -> Result<(), StartRefused> {
    refused.map_or(Ok(()), |why| Err(refuse(why)))
}

/// This run cannot have records, and `why` is what everybody is told.
fn refuse(why: &str) -> StartRefused {
    if let Err(second) = REFUSED.set(Box::leak(Box::from(why))) {
        tracing::error!(why = second, "view records: refused a second time; the first reason stays");
    }
    // Counted there, and whoever asks later gets the same answer.
    _ = crate::pipeline::interface::run();
    StartRefused::new(why)
}

/// What the title's addresses lack of memory at them, by whether the buffers' areas and list memory are made: a card may give every address, and a view of such memory has no final one all the same. A bind would find its copy, but a shader that picks it from the view heap finds null.
fn lacks(areas: bool, lists: bool) -> Option<&'static str> {
    match (areas, lists) {
        (true, true) => None,
        (false, true) => Some("the title's buffers have no memory at their own addresses"),
        (true, false) => Some("command lists have no memory at their own addresses"),
        (false, false) => Some("neither the title's buffers nor its command lists have memory at their own addresses"),
    }
}

/// What the title's programs read in this run, for the player; an error where it cannot have records. Expects: the backend installed, all memory taken that the start takes, as this makes the final set, and in the game called before anything else asks.
pub fn stands() -> Result<String, StartRefused> {
    let in_the_game = crate::backend::backend().is_some_and(|backend| !backend.makes_only_pipelines());
    stands_with(if in_the_game { lacks(crate::areas::made(), crate::listmem::made()) } else { None })
}

/// [`stands`] in a run whose title's addresses lack `lack`.
pub(crate) fn stands_with(lack: Option<&str>) -> Result<String, StartRefused> {
    if let Some(why) = lack {
        return Err(refuse(why));
    }
    crate::pipeline::interface::as_asked()?;
    Ok("the title's programs read its own tables (records)".into())
}

#[cfg(test)]
mod tests;
