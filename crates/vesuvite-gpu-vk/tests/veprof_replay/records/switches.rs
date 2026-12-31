//! The compiler's switches of a recording ([`vesuvite_shader::SWITCHES`]) against this replay's. The recording names its modules by hash, so one translated under other switches is never the game's.
//!
//! Other options (the device's floats, its limits, the check of picks) stand in no recording: a module that differs under equal switches was made by another compiler or under one of those.

use std::collections::BTreeMap;

use vesuvite_perf_format::v1;

use super::super::capture::LoadedCapture;
use super::super::types::ENV_LOOP_REPORT;

/// Each switch's value by name, `None` where it does nothing.
pub type Switches = BTreeMap<&'static str, Option<String>>;

/// The switches `value` gives, in a build that reads them (`diagnostics`) or in one that does not.
fn effective(diagnostics: bool, value: impl Fn(&str) -> Option<String>) -> Switches {
    let of = |name: &'static str| value(name).filter(|v| diagnostics && !(name == ENV_LOOP_REPORT && v == "0"));
    vesuvite_shader::SWITCHES.iter().map(|&name| (name, of(name))).collect()
}

fn of_header(header: &v1::RunHeader) -> Switches {
    effective(header.build_profile == "diagnostics", |name| header.env_flags.get(name).cloned())
}

fn of_process() -> Switches {
    effective(true, |name| std::env::var(name).ok())
}

fn value(v: &Option<String>) -> &str {
    v.as_deref().unwrap_or("off")
}

/// Every switch in which `a` and `b` differ.
fn differences(a: &Switches, b: &Switches, names: [&str; 2]) -> Vec<String> {
    a.iter().filter(|(name, v)| b.get(*name) != Some(*v)).map(|(name, v)| format!("{name}: {} {}, {} {}", names[0], value(v), names[1], b.get(name).map_or("not said", value))).collect()
}

/// The switches of the captures that name the game's modules; `None` where none does. Two that differ cannot be replayed in one process.
fn recorded(captures: &[(String, LoadedCapture)]) -> Result<Option<Switches>, String> {
    let mut first: Option<(&str, Switches)> = None;
    for (tag, capture) in captures {
        let capture = &capture.read.capture;
        if !capture.pipeline_inputs.iter().filter_map(|s| s.records.as_ref()).any(|r| !r.modules.is_empty()) {
            continue;
        }
        if capture.headers.is_empty() {
            return Err(format!("{tag} names the game's modules and has no header, so nobody knows its switches"));
        }
        for now in capture.headers.iter().map(of_header) {
            match &first {
                None => first = Some((tag.as_str(), now)),
                Some((of, one)) => {
                    let differ = differences(one, &now, [*of, tag.as_str()]);
                    if !differ.is_empty() {
                        return Err(format!("captures of two ways to translate need a turn each: {}", differ.join("; ")));
                    }
                }
            }
        }
    }
    Ok(first.map(|f| f.1))
}

fn say_differences(recorded: &Switches) -> Vec<String> {
    let differ = differences(recorded, &of_process(), ["the game", "this replay"]);
    let said = if differ.is_empty() { "the same as the game's".to_owned() } else { format!("OTHERS THAN THE GAME'S: {}", differ.join("; ")) };
    println!("SWITCHES of the compiler: {said}");
    differ
}

/// Says which switch differs between the recordings and this process.
pub fn say(captures: &[(String, LoadedCapture)]) {
    match recorded(captures) {
        Ok(Some(recorded)) => drop(say_differences(&recorded)),
        Ok(None) => println!("SWITCHES of the compiler: no recording here names the game's modules"),
        Err(why) => println!("SWITCHES of the compiler: not held against the game's: {why}"),
    }
}

/// Set for a run that translates with the loop report whatever the recording says: none of its modules is the game's.
static WATCHING: std::sync::OnceLock<()> = std::sync::OnceLock::new();

pub fn watching() -> bool {
    WATCHING.get().is_some()
}

/// The switches a run translates under: the recording's, or without one that names modules this process's, and with `watch` the loop report in any case.
fn wanted(recorded: Option<Switches>, watch: bool) -> Switches {
    let mut wanted = recorded.unwrap_or_else(of_process);
    if watch {
        wanted.insert(ENV_LOOP_REPORT, Some("1".into()));
    }
    wanted
}

/// Has this process translate as the recordings that name the game's modules did, whatever it was started with; `watch` adds the loop report. To be called before anything asks the compiler for a switch.
pub fn as_recorded(captures: &[(String, LoadedCapture)], watch: bool) -> Result<(), String> {
    let recorded = recorded(captures)?;
    match &recorded {
        Some(recorded) => drop(say_differences(recorded)),
        None => println!("SWITCHES of the compiler: no recording here names the game's modules, this process's stay"),
    }
    if recorded.is_none() && !watch {
        return Ok(());
    }
    let wanted = wanted(recorded, watch);
    if !differences(&wanted, &of_process(), ["wanted", "set"]).is_empty() {
        for (name, value) in &wanted {
            // SAFETY: at the entry of a run that is alone in its process, behind the loader's threads and before the worker pools.
            unsafe {
                match value {
                    Some(value) => std::env::set_var(name, value),
                    None => std::env::remove_var(name),
                }
            }
        }
        println!("SWITCHES of the compiler: set for this run: {wanted:?}");
    }
    if watch {
        WATCHING.get_or_init(|| ());
        println!("SWITCHES of the compiler: this turn watches the loops, so every module has the loop report and none is compared with the game's");
    }
    let report = wanted.get(ENV_LOOP_REPORT).is_some_and(Option::is_some);
    if vesuvite_shader::emit::loop_report() != report {
        return Err(format!("{ENV_LOOP_REPORT} was read before this run could set it"));
    }
    if !report {
        println!("WARNING: the game ran without the loop report, and so do these modules: a loop that is cut off at {} turns is NOT seen in this run, and every case with a loop has the verdict LoopsNotWatched instead of a clean one", vesuvite_shader::emit::loop_limit());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::super::super::admit::tests::{header, loaded};
    use super::*;

    fn capture(tag: &str, profile: &str, env: &[(&str, &str)], modules: usize) -> (String, LoadedCapture) {
        let records = v1::RecordsBindSnapshot { modules: vec![v1::StageModuleSnapshot::default(); modules], ..Default::default() };
        let sample = v1::PipelineInputSample { records: Some(records), ..Default::default() };
        let mut capture = loaded(vec![v1::RunHeader { build_profile: profile.into(), ..header(env) }], Vec::new());
        capture.read.capture.pipeline_inputs = vec![sample];
        (tag.to_owned(), capture)
    }

    #[test]
    fn a_switch_counts_only_where_the_build_reads_it_and_it_is_on() {
        let report = |profile, env: &[(&str, &str)]| recorded(&[capture("a", profile, env, 1)]).unwrap().unwrap()[ENV_LOOP_REPORT].clone();
        assert_eq!(report("diagnostics", &[(ENV_LOOP_REPORT, "1")]).as_deref(), Some("1"));
        assert_eq!(report("diagnostics", &[(ENV_LOOP_REPORT, "0")]), None);
        assert_eq!(report("diagnostics", &[]), None);
        assert_eq!(report("release", &[(ENV_LOOP_REPORT, "1")]), None, "a release build does not read it");
    }

    #[test]
    fn the_switch_that_differs_is_named() {
        let of = |report: &str, limit: &str| effective(true, |name| Some(if name == ENV_LOOP_REPORT { report } else { limit }.to_owned()));
        assert_eq!(differences(&of("0", "64"), &of("1", "64"), ["the game", "this replay"]), ["VSV_LOOP_REPORT: the game off, this replay 1"]);
        assert_eq!(differences(&of("1", "64"), &of("1", "65"), ["a", "b"]), ["VSV_SHADER_LOOP_LIMIT: a 64, b 65"]);
        assert!(differences(&of("1", "64"), &of("1", "64"), ["a", "b"]).is_empty());
    }

    #[test]
    fn a_turn_that_watches_changes_the_loop_report_alone() {
        let game = recorded(&[capture("a", "diagnostics", &[("VSV_SHADER_LOOP_LIMIT", "64")], 1)]).unwrap();
        assert_eq!(game.as_ref().unwrap()[ENV_LOOP_REPORT], None);
        assert_eq!(wanted(game.clone(), false), game.clone().unwrap());
        let watched = wanted(game.clone(), true);
        assert_eq!(watched[ENV_LOOP_REPORT].as_deref(), Some("1"));
        assert_eq!(differences(&game.unwrap(), &watched, ["a", "b"]).len(), 1);
        assert_eq!(wanted(None, true)[ENV_LOOP_REPORT].as_deref(), Some("1"));
    }

    #[test]
    fn two_ways_to_translate_need_two_turns_and_captures_without_modules_ask_for_none() {
        let with = |tag, modules| capture(tag, "diagnostics", &[(ENV_LOOP_REPORT, "1")], modules);
        let without = |tag| capture(tag, "diagnostics", &[], 1);
        assert_eq!(recorded(&[with("a", 0)]).unwrap(), None);
        assert_eq!(recorded(&[with("a", 0), without("b")]).unwrap().unwrap()[ENV_LOOP_REPORT], None);
        let refused = recorded(&[with("a", 1), without("b")]).unwrap_err();
        assert!(refused.contains("VSV_LOOP_REPORT: a 1, b off"), "{refused}");
        let mut bare = without("c");
        bare.1.read.capture.headers.clear();
        assert!(recorded(&[bare]).unwrap_err().contains("no header"));
    }
}
