mod common;

use std::path::Path;

use common::{TempCapture, run_cli};

const REAL_CAPTURES: &str = "/opt/vesuvite-lab/target/logs";

fn varint(mut v: u64) -> Vec<u8> {
    let mut out = Vec::new();
    while v >= 0x80 {
        out.push(v as u8 | 0x80);
        v >>= 7;
    }
    out.push(v as u8);
    out
}

fn int(field: u64, v: u64) -> Vec<u8> {
    [varint(field << 3), varint(v)].concat()
}

fn bytes(field: u64, payload: &[u8]) -> Vec<u8> {
    [
        varint(field << 3 | 2),
        varint(payload.len() as u64),
        payload.to_vec(),
    ]
    .concat()
}

fn message(field: u64, parts: &[Vec<u8>]) -> Vec<u8> {
    bytes(field, &parts.concat())
}

fn crc32(data: &[u8]) -> u32 {
    !data.iter().fold(!0u32, |crc, &b| {
        (0..8).fold(crc ^ u32::from(b), |c, _| {
            (c >> 1) ^ (0xedb8_8320 & (c & 1).wrapping_neg())
        })
    })
}

/// One gzip member with a single stored block.
fn gzip(data: &[u8]) -> Vec<u8> {
    let len = u16::try_from(data.len()).expect("one stored block");
    let mut out = vec![0x1f, 0x8b, 8, 0, 0, 0, 0, 0, 0, 0xff, 1];
    out.extend(len.to_le_bytes());
    out.extend((!len).to_le_bytes());
    out.extend(data);
    out.extend(crc32(data).to_le_bytes());
    out.extend(u32::from(len).to_le_bytes());
    out
}

/// The format before RunHeader 15..17 and Capture 14 existed, spelled out on the wire.
fn old_capture(build_profile: &str) -> TempCapture {
    let mut wire = vec![
        int(1, 1),
        message(
            2,
            &[
                bytes(2, b"RTX 4090"),
                int(9, 1),
                message(12, &[bytes(1, b"VSV_VK_BREADCRUMBS"), bytes(2, b"1")]),
                bytes(13, build_profile.as_bytes()),
            ],
        ),
        message(3, &[int(1, 1), bytes(2, b"cs_old")]),
    ];
    for i in 1..=14u64 {
        let phase = if i <= 4 { 2 } else { 3 };
        wire.push(message(
            6,
            &[int(1, i), int(2, i * 20_000_000), int(3, phase), int(4, 20_000)],
        ));
    }
    for (first, last, us) in [(1, 8, 90_000), (8, 14, 14_000)] {
        let entry = message(5, &[int(1, 1), int(2, 2), int(3, us), int(4, 6), int(5, 50)]);
        wire.push(message(9, &[int(3, first), int(4, last), entry]));
    }
    wire.push(message(11, &[int(2, 14), bytes(4, b"normal")]));
    TempCapture::from_bytes(&gzip(&wire.concat()))
}

#[test]
fn old_wire_bytes_still_read_in_every_command() {
    let cap = old_capture("diagnostics");
    let json = cap.json("summary", &[]);
    let header = &json["header"];
    assert_eq!(header["finished"], true);
    assert_eq!(header["gpu_name"], "RTX 4090");
    assert_eq!(header["breadcrumbs"], true, "derived from the env flag");
    assert_eq!(header["capture_inputs"], false);
    assert_eq!(header["cpu_profile"], false);
    assert_eq!(json["whole_3d"]["frame_count"], 10);
    assert!(json["cpu"].is_null());

    let shaders = cap.json("top-shaders", &[]);
    assert_eq!(shaders["entries"][0]["shader"], "cs_old");
    assert_eq!((&shaders["frames_3d"], &shaders["approx"]), (&7.into(), &false.into()));
    common::assert_near(&shaders["entries"][0]["ms_per_3d_frame"], 2.0);

    assert!(cap.run("summary", &[]).contains("WARNING:      forensics capture (breadcrumbs)"));
    assert!(cap.run("top-cpu", &[]).contains("No CPU samples in this capture"));
    assert!(cap.run("query", &["--metric", "frame_ms"]).contains("frame_ms"));
    let diff = run_cli(&["diff", cap.path(), cap.path(), "--markdown"]);
    assert!(diff.contains("`breadcrumbs`") && !diff.contains("WARNING"));
}

#[test]
fn old_release_captures_ignore_the_breadcrumb_env_flag() {
    let cap = old_capture("release");
    assert_eq!(cap.json("summary", &[])["header"]["breadcrumbs"], false);
    assert!(!cap.run("summary", &[]).contains("WARNING"));
}

fn real_capture(name: &str) -> Option<String> {
    let path = Path::new(REAL_CAPTURES).join(name);
    if !path.is_file() {
        println!("not present: {}; real-capture check skipped", path.display());
        return None;
    }
    Some(path.to_str().expect("utf-8 path").to_owned())
}

#[test]
fn real_perf_capture_reads() {
    let Some(path) = real_capture("perf-only.veprof") else {
        return;
    };
    let summary = run_cli(&["summary", &path]);
    assert!(summary.contains("card_times=true  capture_inputs=false"));
    assert!(!summary.contains("WARNING") && summary.contains("GPU 3D:"));
    let json = run_cli(&["top-shaders", &path, "--json"]);
    let shaders: serde_json::Value = serde_json::from_str(&json).unwrap();
    assert_eq!((&shaders["blocks_3d"], &shaders["frames_3d"]), (&4.into(), &100.into()));
    let top = &shaders["entries"][0];
    assert_eq!(top["shader"], "compute 90f66a7ce8cd6085");
    common::assert_near(&top["ms_per_3d_frame"], 218.315 / 100.0);
}

#[test]
fn real_input_capture_reads() {
    let Some(path) = real_capture("capture-full-abc.veprof") else {
        return;
    };
    let summary = run_cli(&["summary", &path]);
    assert!(summary.contains("capture_inputs=true"));
    assert!(summary.contains("WARNING:      forensics capture (capture_inputs)"));
    assert!(run_cli(&["top-shaders", &path]).contains("No shader timing blocks"));
    assert!(run_cli(&["top-cpu", &path]).contains("No CPU samples in this capture"));
}
