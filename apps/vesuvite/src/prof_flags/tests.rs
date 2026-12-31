use std::collections::BTreeMap;

use clap::Parser;

use super::*;
use crate::{Cli, Command};

fn parse(args: &[&str]) -> Result<ProfFlags, clap::Error> {
    let argv = ["vesuvite", "run", "game.exe"].iter().chain(args);
    match Cli::try_parse_from(argv)?.command {
        Command::Run { prof, .. } => Ok(prof),
        _ => unreachable!("parsed `run`"),
    }
}

/// The environment a process has after `flags` went into `inherited`.
fn applied(flags: &ProfFlags, inherited: &[(&str, &str)]) -> BTreeMap<String, String> {
    let mut env: BTreeMap<String, String> =
        inherited.iter().map(|&(k, v)| (k.to_owned(), v.to_owned())).collect();
    for (key, value) in flags.env_changes() {
        match value {
            Some(value) => env.insert(key.to_owned(), value.into_string().unwrap()),
            None => env.remove(key),
        };
    }
    env
}

fn prof_env(env: &BTreeMap<String, String>) -> ProfEnv {
    ProfEnv::from_lookup(|key| env.get(key).map(String::as_str))
}

fn pairs(env: &BTreeMap<String, String>) -> Vec<(&str, &str)> {
    env.iter().map(|(k, v)| (k.as_str(), v.as_str())).collect()
}

#[test]
fn each_flag_sets_only_its_own_variable() {
    for (args, expected) in [
        (&[][..], &[][..]),
        (&["--card-times"], &[("VSV_CARD_TIMES", "1")]),
        (&["--capture-inputs"], &[("VSV_CAPTURE_INPUTS", "1")]),
        (&["--breadcrumbs"], &[("VSV_VK_BREADCRUMBS", "1")]),
        (&["--cpu-profile"], &[("VSV_CPU_PROFILE", "1")]),
        (
            &["--cpu-profile", "--cpu-profile-hz", "250"],
            &[("VSV_CPU_PROFILE", "1"), ("VSV_CPU_PROFILE_HZ", "250")],
        ),
        (
            &["--capture-inputs", "--capture-hash", "CAFE,ab12", "--capture-hash", "00ff"],
            &[("VSV_CAPTURE_INPUTS", "1"), ("VSV_MICRO_CAPTURE_HASH", "ab12,cafe,00ff")],
        ),
    ] {
        let flags = parse(args).unwrap();
        assert_eq!(pairs(&applied(&flags, &[])), expected, "{args:?}");
    }
}

#[test]
fn dependent_flags_need_their_mode_and_a_usable_value() {
    for args in [
        &["--capture-hash", "cafe"][..],
        &["--capture-inputs", "--capture-hash", ""],
        &["--capture-inputs", "--capture-hash", " ,; "],
        &["--cpu-profile-hz", "999"],
        &["--cpu-profile", "--cpu-profile-hz", "0"],
        &["--cpu-profile", "--cpu-profile-hz", "10001"],
        &["--cpu-profile", "--cpu-profile-hz", "fast"],
    ] {
        assert!(parse(args).is_err(), "{args:?} must be refused");
    }
    for hz in ["1", "10000"] {
        assert!(parse(&["--cpu-profile", "--cpu-profile-hz", hz]).is_ok(), "{hz}");
    }
}

#[test]
fn a_flag_wins_over_the_inherited_value_and_absent_flags_leave_it() {
    let inherited = [
        ("VSV_CARD_TIMES", "0"),
        ("VSV_CAPTURE_INPUTS", "0"),
        ("VSV_CAPTURE_HASH", "dead"),
        ("VSV_MICRO_CAPTURE_HASH", "beef"),
        ("VSV_CPU_PROFILE", "0"),
        ("VSV_CPU_PROFILE_HZ", "50"),
    ];
    let none = parse(&[]).unwrap();
    assert_eq!(applied(&none, &inherited), applied(&ProfFlags::default(), &inherited));
    assert_eq!(applied(&none, &inherited).len(), inherited.len());

    let all = parse(&[
        "--card-times",
        "--capture-inputs",
        "--capture-hash",
        "cafe",
        "--cpu-profile",
        "--cpu-profile-hz",
        "200",
    ])
    .unwrap();
    assert_eq!(
        pairs(&applied(&all, &inherited)),
        [
            ("VSV_CAPTURE_INPUTS", "1"),
            ("VSV_CARD_TIMES", "1"),
            ("VSV_CPU_PROFILE", "1"),
            ("VSV_CPU_PROFILE_HZ", "200"),
            ("VSV_MICRO_CAPTURE_HASH", "cafe"),
        ]
    );
}

#[test]
fn a_relaunched_process_keeps_the_modes() {
    let args = ["--card-times", "--capture-inputs", "--capture-hash", "cafe", "--cpu-profile", "--cpu-profile-hz", "200"];
    let first = applied(&parse(&args).unwrap(), &[("VSV_CAPTURE_HASH", "dead")]);
    // The replacement inherits the environment and gets the same options.
    assert_eq!(applied(&parse(&args).unwrap(), &pairs(&first)), first);
    assert_eq!(applied(&ProfFlags::default(), &pairs(&first)), first);
}

#[test]
fn the_switches_take_the_usual_words() {
    let read = |key, value: &str| ProfEnv::from_lookup(|k| (k == key).then_some(value));
    for on in ["1", "true", "ON", " yes "] {
        assert!(read(CAPTURE_INPUTS_ENV, on).capture_inputs, "{on}");
        assert_eq!(read(CPU_PROFILE_ENV, on).cpu_profile_hz(), Ok(Some(999)), "{on}");
    }
    for off in ["", "0", "false", "off", "no"] {
        assert!(!read(CAPTURE_INPUTS_ENV, off).capture_inputs, "{off}");
        assert_eq!(read(CPU_PROFILE_ENV, off).cpu_profile_hz(), Ok(None), "{off}");
    }
}

#[test]
fn an_inherited_rate_is_checked_like_the_flag() {
    let read = |hz: &str| {
        prof_env(&BTreeMap::from([
            ("VSV_CPU_PROFILE".to_owned(), "1".to_owned()),
            ("VSV_CPU_PROFILE_HZ".to_owned(), hz.to_owned()),
        ]))
        .cpu_profile_hz()
    };
    assert_eq!(read("1"), Ok(Some(1)));
    assert_eq!(read(" 10000 "), Ok(Some(10_000)));
    assert_eq!(read(""), Ok(Some(999)));
    for bad in ["0", "10001", "-5", "fast"] {
        assert!(read(bad).unwrap_err().contains("VSV_CPU_PROFILE_HZ"), "{bad}");
    }
}

#[test]
fn breadcrumbs_on_a_build_without_them_is_an_error_for_the_flag_and_a_warning_for_the_variable() {
    let flags = parse(&["--breadcrumbs"]).unwrap();
    let err = flags.check_build(false).unwrap_err().to_string();
    assert!(err.contains("--features diagnostics"), "{err}");
    assert!(flags.check_build(true).is_ok());
    assert!(ProfFlags::default().check_build(false).is_ok());

    let env = ProfEnv { breadcrumbs: true, ..ProfEnv::default() };
    let warned = warnings(&ProfFlags::default(), &env, Modes::default(), false, true);
    assert_eq!(warned.len(), 1);
    assert!(warned[0].text.contains("--features diagnostics"), "{warned:?}");
    let on = Modes { breadcrumbs: true, ..Modes::default() };
    let warned = warnings(&ProfFlags::default(), &env, on, true, true);
    assert_eq!(warned.len(), 1);
    assert!(warned[0].text.contains("not a clean perf capture"), "{warned:?}");
}

#[test]
fn only_heavy_or_ineffective_modes_warn() {
    let modes_of = |flags: &ProfFlags, env: &ProfEnv, modes, auto| -> Vec<&'static str> {
        warnings(flags, env, modes, true, auto).iter().map(|w| w.mode).collect()
    };
    let light = parse(&["--card-times", "--cpu-profile"]).unwrap();
    let light_env = prof_env(&applied(&light, &[]));
    let light_modes = Modes { card_times: true, cpu_profile_hz: Some(999), ..Modes::default() };
    assert!(modes_of(&light, &light_env, light_modes, true).is_empty());
    assert_eq!(modes_of(&light, &light_env, light_modes, false), ["no-capture"]);
    assert!(modes_of(&ProfFlags::default(), &ProfEnv::default(), Modes::default(), false).is_empty());

    let inputs = Modes { capture_inputs: true, ..Modes::default() };
    let unfiltered = warnings(&ProfFlags::default(), &ProfEnv::default(), inputs, true, true);
    assert_eq!(unfiltered.len(), 1);
    assert!(unfiltered[0].text.contains("No hash filter"), "{unfiltered:?}");
    let filtered = Modes { capture_hashes: 2, ..inputs };
    let filtered = warnings(&ProfFlags::default(), &ProfEnv::default(), filtered, true, true);
    assert!(!filtered[0].text.contains("No hash filter"), "{filtered:?}");

    let stray_rate = ProfEnv { cpu_profile_hz: Some("50".to_owned()), ..ProfEnv::default() };
    assert_eq!(modes_of(&ProfFlags::default(), &stray_rate, Modes::default(), true), ["cpu-profile"]);
}

#[test]
fn the_info_line_lists_every_active_mode() {
    assert_eq!(Modes::default().describe(), None);
    let all = Modes { card_times: true, capture_inputs: true, capture_hashes: 2, breadcrumbs: true, cpu_profile_hz: Some(250), capture_pairs: false };
    assert_eq!(
        all.describe().as_deref(),
        Some("card-times, capture-inputs (2 hash filter), breadcrumbs, cpu-profile (250 Hz)")
    );
}

#[test]
fn capture_pairs_is_one_setting_and_a_wrong_one_is_refused() {
    let flags = parse(&["--capture-pairs", "characters"]).unwrap();
    let env = applied(&flags, &[]);
    assert_eq!(prof_env(&env).capture_pairs.as_deref(), Some("characters"));
    assert!(parse(&["--capture-pairs", "people"]).is_err());
    assert!(parse(&["--capture-inputs", "--capture-hash", "cafe", "--capture-pairs", "all"]).is_err());

    let modes_of = |modes: Modes, auto_start| -> Vec<&'static str> {
        warnings(&flags, &prof_env(&env), modes, true, auto_start).iter().map(|w| w.mode).collect()
    };
    let modes = Modes { capture_pairs: true, capture_inputs: true, ..Modes::default() };
    assert_eq!(modes.describe().as_deref(), Some("capture-inputs (pairs of draws)"));
    assert_eq!(modes_of(modes, false), ["capture-pairs"], "how to take the capture, no word about --veprof");
    let both = Modes { capture_hashes: 1, ..modes };
    assert_eq!(modes_of(both, true).len(), 2);
}
