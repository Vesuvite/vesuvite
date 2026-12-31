use super::*;

/// Off for the rest of the run, from the next present on; the menu says `why`, and the log says it once with `detail`.
pub(super) fn give_up(generator: Generator, why: WhyOff, detail: &str) {
    if GAVE_UP[generator.index()].set(why).is_ok() {
        tracing::error!("{}", give_up_line(generator, detail, None));
    }
}

/// As [`give_up`], after failures: `last` says whether it was for want of memory.
pub(super) fn give_up_failing(generator: Generator, last: &Failure, detail: &str) {
    give_up(generator, if last.memory { WhyOff::GaveUpMemory } else { WhyOff::GaveUpFailures }, detail);
}

#[cfg(test)]
pub(crate) fn given_up_for_test(why: &str) {
    give_up(Generator::Dlss, WhyOff::GaveUpFailures, why);
}

pub(super) fn give_up_line(generator: Generator, why: &str, to_try: Option<&str>) -> String {
    let to_try = to_try.map_or(String::new(), |what| format!("\n  to try: {what}"));
    format!(
        "{} frame generation is off for the rest of the run: {why}; the title's frames are presented as they are{to_try}",
        generator.name()
    )
}

/// Of generations tried one after another, none of which worked.
pub(super) fn gives_up(failures: u32) -> bool {
    failures >= FAILURES_TO_GIVE_UP
}

pub(super) fn failures_in_a_row(why: &str) -> String {
    format!("{FAILURES_TO_GIVE_UP} generations failed in a row (frames without one are not counted), the last: {why}")
}

#[allow(dead_code)]
pub(super) fn to_try(
    generator: Generator,
    folder_named: bool,
    dlssg_version: impl FnOnce() -> String,
) -> Option<String> {
    (generator == Generator::Dlss).then(|| {
        format!(
            "another version of nvngx_dlssg.dll in {} ({}), or another generator: \
             VSV_FRAME_GENERATOR=fsr, mvfg or ditto, or the layer's menu (with none named, FSR takes over where it \
             can)",
            models_place(folder_named),
            dlssg_version()
        )
    })
}

pub(super) fn forget_inputs() {
    held(&HANDED).forget();
    let mut copies = held(&COPIES);
    *copies = None;
    COPIES_ANY.store(false, Relaxed);
}
