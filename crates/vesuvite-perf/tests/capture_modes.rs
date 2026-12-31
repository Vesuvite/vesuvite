mod common;

use common::{Fixture, TempCapture, run_cli};
use vesuvite_perf_format::v1::{FramePhase, PipelineInputConfig, RunHeader};

const FORENSICS: &str = "its frame times are not a clean perf measurement";

fn capture(header: RunHeader) -> TempCapture {
    Fixture::new(header)
        .frames(10, FramePhase::FramePhase3d, 20)
        .write()
}

fn all_modes() -> TempCapture {
    capture(RunHeader {
        card_times: true,
        breadcrumbs: true,
        cpu_profile: true,
        cpu_profile_hz: 997,
        pipeline_inputs: Some(PipelineInputConfig {
            enabled: true,
            hash_filter: vec!["deadbeef".into(), "cafebabe".into()],
            ..PipelineInputConfig::default()
        }),
        ..RunHeader::default()
    })
}

#[test]
fn flags_line_shows_every_mode_and_warns_for_forensics() {
    let on = all_modes();
    let text = on.run("summary", &[]);
    assert!(text.contains(
        "card_times=true  capture_inputs=true (filter: deadbeef, cafebabe)  breadcrumbs=true  cpu_profile=true (997 Hz)"
    ));
    let lines: Vec<&str> = text.lines().collect();
    let flags = lines.iter().position(|l| l.starts_with("Flags:")).unwrap();
    assert!(lines[flags + 1].starts_with("WARNING:"));
    assert!(lines[flags + 1].contains("(capture_inputs, breadcrumbs)"));
    assert!(lines[flags + 1].contains(FORENSICS));

    let header = &on.json("summary", &[])["header"];
    assert_eq!(header["capture_inputs"], true);
    assert_eq!(header["capture_inputs_filter"][1], "cafebabe");
    assert_eq!(header["breadcrumbs"], true);
    assert_eq!(header["cpu_profile"], true);
    assert_eq!(header["cpu_profile_hz"], 997);

    let off = capture(RunHeader::default()).run("summary", &[]);
    assert!(off.contains("capture_inputs=false  breadcrumbs=false  cpu_profile=false"));
    assert!(!off.contains("WARNING"));
}

#[test]
fn a_cpu_profile_alone_is_not_forensics() {
    let cap = capture(RunHeader {
        cpu_profile: true,
        cpu_profile_hz: 100,
        ..RunHeader::default()
    });
    let text = cap.run("summary", &[]);
    assert!(text.contains("cpu_profile=true (100 Hz)"));
    assert!(!text.contains("WARNING"));
}

#[test]
fn diff_lists_the_modes_and_warns_when_they_differ() {
    let (plain, on) = (capture(RunHeader::default()), all_modes());
    let markdown = run_cli(&["diff", plain.path(), on.path(), "--markdown"]);
    let row = markdown.lines().last().unwrap();
    for flag in [
        "`VSV_CARD_TIMES=1`",
        "`capture_inputs` (2 hash filter)",
        "`breadcrumbs`",
        "`cpu_profile=997Hz`",
    ] {
        assert!(row.contains(flag), "{flag} missing in {row}");
    }
    assert_eq!(row.matches('|').count(), 11);
    assert!(markdown.starts_with("> WARNING: capture modes differ"));

    let table = run_cli(&["diff", plain.path(), on.path()]);
    assert!(table.starts_with("WARNING: capture modes differ"));
    assert!(table.contains("cpu_profile base=false candidate=true (997 Hz)"));
    assert!(table.contains("breadcrumbs base=false candidate=true"));

    for args in [vec!["diff"], vec!["diff", "--markdown"]] {
        let same = run_cli(&[args, vec![on.path(), on.path()]].concat());
        assert!(!same.contains("WARNING"));
    }
}
