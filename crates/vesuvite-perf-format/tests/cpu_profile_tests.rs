use std::io::Write;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, MutexGuard};

use flate2::Compression;
use flate2::write::GzEncoder;
use prost::Message;
use vesuvite_perf_format::recorder::{
    Publish, begin_drain_for, finish_for, session_id, update_header_for,
};
use vesuvite_perf_format::v1::{
    Capture, CpuProfileBlock, CpuProfileEntry, FrameSample, RunFooter, RunHeader,
};
use vesuvite_perf_format::{
    CaptureField, CaptureWriter, CpuProfileRow, CpuProfileWindow, FORMAT, ReadCapture, ReadError,
    StrictReadLimits, finish, init_path, read_capture_bytes, read_capture_file,
    read_capture_strict_bytes, read_capture_strict_bytes_with_limits, read_capture_strict_file,
    record_cpu_profile_for,
};

static RECORDER_TEST_LOCK: Mutex<()> = Mutex::new(());
static NEXT_TEMP_ID: AtomicU64 = AtomicU64::new(0);

struct TempCapture {
    path: PathBuf,
    _lock: MutexGuard<'static, ()>,
}

impl TempCapture {
    fn new(tag: &str) -> Self {
        let lock = RECORDER_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        finish("cleanup");
        let path = std::env::temp_dir().join(format!(
            "veprof_cpu_profile_{tag}_{}_{}.veprof",
            std::process::id(),
            NEXT_TEMP_ID.fetch_add(1, Ordering::Relaxed)
        ));
        Self { path, _lock: lock }
    }
}

impl Drop for TempCapture {
    fn drop(&mut self) {
        finish("cleanup");
        let _ = std::fs::remove_file(&self.path);
    }
}

fn row(thread: &str, tid: u32, module: &str, symbol: &str, samples: u64) -> CpuProfileRow {
    CpuProfileRow {
        thread: thread.into(),
        tid,
        module: module.into(),
        symbol: symbol.into(),
        function_offset: 0x1_0000_0000 + samples,
        samples,
    }
}

fn window(start_ns: u64, rows: Vec<CpuProfileRow>) -> CpuProfileWindow {
    CpuProfileWindow {
        start_ns,
        end_ns: start_ns + 1_000,
        sample_period_ns: 1_001_001,
        lost_samples: 7,
        threads_sampled: 2,
        threads_unavailable: 1,
        rows,
    }
}

fn resolved(read: &ReadCapture) -> Vec<CpuProfileWindow> {
    let name = |id| read.strings.resolve(id).expect("interned name").to_owned();
    read.capture
        .cpu_profile
        .iter()
        .map(|b| CpuProfileWindow {
            start_ns: b.start_ns,
            end_ns: b.end_ns,
            sample_period_ns: b.sample_period_ns,
            lost_samples: b.lost_samples,
            threads_sampled: b.threads_sampled,
            threads_unavailable: b.threads_unavailable,
            rows: b
                .entries
                .iter()
                .map(|e| CpuProfileRow {
                    thread: name(e.thread_name_id),
                    tid: e.tid,
                    module: name(e.module_name_id),
                    symbol: name(e.symbol_name_id),
                    function_offset: e.function_offset,
                    samples: e.samples,
                })
                .collect(),
        })
        .collect()
}

fn block(start_ns: u64) -> CpuProfileBlock {
    CpuProfileBlock {
        start_ns,
        entries: vec![CpuProfileEntry { samples: start_ns, ..Default::default() }],
        ..Default::default()
    }
}

fn gzip(raw: &[u8]) -> Vec<u8> {
    let mut enc = GzEncoder::new(Vec::new(), Compression::default());
    enc.write_all(raw).expect("write gzip");
    enc.finish().expect("finish gzip")
}

fn capture_with(header: RunHeader, blocks: Vec<CpuProfileBlock>) -> Capture {
    Capture {
        format: FORMAT,
        headers: vec![header],
        footers: vec![RunFooter::default()],
        cpu_profile: blocks,
        ..Default::default()
    }
}

/// Raw capture whose single field `field` holds `payload`.
fn raw_with_field(field: u8, payload: &[u8]) -> Vec<u8> {
    let mut raw = capture_with(RunHeader::default(), Vec::new()).encode_to_vec();
    raw.push((field << 3) | 2);
    prost::encoding::encode_varint(payload.len() as u64, &mut raw);
    raw.extend_from_slice(payload);
    raw
}

#[test]
fn recorded_windows_round_trip_with_names_and_header_fields() {
    let tmp = TempCapture::new("round_trip");
    let guard = init_path(&tmp.path, RunHeader::default()).expect("start capture");
    let id = guard.session_id();
    let header = RunHeader {
        breadcrumbs: true,
        cpu_profile: true,
        cpu_profile_hz: 999,
        ..Default::default()
    };
    assert_eq!(update_header_for(id, header.clone()), Publish::Accepted);
    let first = window(
        10,
        vec![row("main", 41, "vesuvite", "present", 5), row("veprof-writer", 42, "libc.so.6", "write", 2)],
    );
    let last = window(2_000, vec![row("main", 41, "libc.so.6", "memcpy", 9)]);
    assert_eq!(record_cpu_profile_for(id, first.clone()), Publish::Accepted);
    assert_eq!(record_cpu_profile_for(id, last.clone()), Publish::Accepted);
    begin_drain_for(id).expect("drain").finish("done").expect("finish");

    for read in [
        read_capture_file(&tmp.path).expect("lenient read"),
        read_capture_strict_file(&tmp.path).expect("strict read"),
    ] {
        assert!(read.finished && !read.truncated);
        assert_eq!(resolved(&read), [first.clone(), last.clone()]);
        assert_eq!(read.capture.headers.last(), Some(&header));
        assert_eq!(read.capture.footers[0].dropped_messages, 0);
        assert_eq!(read.capture.strings.len(), 7, "shared names are interned once");
    }
}

#[test]
fn stale_sessions_are_refused() {
    let tmp = TempCapture::new("stale");
    let one = || window(1, vec![row("main", 1, "vesuvite", "tick", 1)]);
    assert_eq!(session_id(), 0);
    assert_eq!(record_cpu_profile_for(0, one()), Publish::Stale);

    let first = init_path(&tmp.path, RunHeader::default()).expect("first capture");
    let first_id = first.session_id();
    let drain = begin_drain_for(first_id).expect("drain first");
    assert_eq!(record_cpu_profile_for(first_id, one()), Publish::Stale);
    drain.finish("first").expect("finish first");

    let second = init_path(&tmp.path, RunHeader::default()).expect("second capture");
    let second_id = second.session_id();
    assert_ne!(first_id, second_id);
    assert_eq!(record_cpu_profile_for(first_id, one()), Publish::Stale);
    assert!(finish_for(second_id, "second").expect("finish second"));
    assert_eq!(record_cpu_profile_for(second_id, one()), Publish::Stale);

    let read = read_capture_strict_file(&tmp.path).expect("strict read");
    assert!(read.capture.cpu_profile.is_empty());
}

#[test]
fn truncated_file_keeps_earlier_blocks() {
    let mut writer = CaptureWriter::new(Vec::new()).unwrap();
    writer.write(CaptureField::Header(RunHeader::default())).unwrap();
    let mut third_end = 0;
    for i in 0..6 {
        writer.write(CaptureField::CpuProfile(block(i))).unwrap();
        if i == 2 {
            third_end = writer.get_ref().len();
        }
    }
    let full = writer.finish().unwrap();
    for cut in [third_end, third_end + 3] {
        let read = read_capture_bytes(&full[..cut]).expect("salvage");
        assert!(read.truncated && !read.finished);
        assert!(read.capture.cpu_profile.len() >= 3);
        for (i, got) in read.capture.cpu_profile.iter().enumerate() {
            assert_eq!(got, &block(i as u64));
        }
        assert!(read_capture_strict_bytes(&full[..cut]).is_err());
    }
}

#[test]
fn malformed_block_stops_salvage_and_fails_strict() {
    let mut raw = capture_with(RunHeader::default(), vec![block(1)]).encode_to_vec();
    raw.extend_from_slice(&[(14 << 3) | 2, 2, (7 << 3) | 2, 9]);
    let bytes = gzip(&raw);
    let read = read_capture_bytes(&bytes).expect("salvage");
    assert!(read.truncated);
    assert_eq!(read.capture.cpu_profile, [block(1)]);
    assert!(matches!(read_capture_strict_bytes(&bytes), Err(ReadError::CorruptProtobuf(_))));
}

#[test]
fn strict_reader_checks_wire_types_of_every_new_field() {
    let assert_rejected = |raw: &[u8], what: &str| {
        assert!(
            matches!(read_capture_strict_bytes(&gzip(raw)), Err(ReadError::CorruptProtobuf(_))),
            "{what} must be rejected"
        );
    };
    let bytes_field = |num: u8| {
        let mut out = Vec::new();
        prost::encoding::encode_varint(u64::from(num) << 3 | 2, &mut out);
        out.push(0);
        out
    };
    for num in 1..=6 {
        assert_rejected(&raw_with_field(14, &bytes_field(num)), "CpuProfileBlock scalar");
        let entry = bytes_field(num);
        let mut payload = vec![(7 << 3) | 2, entry.len() as u8];
        payload.extend_from_slice(&entry);
        assert_rejected(&raw_with_field(14, &payload), "CpuProfileEntry scalar");
    }
    assert_rejected(&raw_with_field(14, &[7 << 3, 1]), "CpuProfileBlock.entries varint");
    for num in 15..=17 {
        assert_rejected(&raw_with_field(2, &bytes_field(num)), "RunHeader scalar");
    }
    let mut varint_block = capture_with(RunHeader::default(), Vec::new()).encode_to_vec();
    varint_block.extend_from_slice(&[14 << 3, 1]);
    assert_rejected(&varint_block, "Capture.cpu_profile varint");
}

#[test]
fn strict_reader_charges_blocks_and_entries() {
    let limits = StrictReadLimits { max_decoded_mem_bytes: 64 * 1024, ..Default::default() };
    let empty_entries = [(7 << 3) | 2, 0].repeat(10_000);
    let mut many_blocks = capture_with(RunHeader::default(), Vec::new()).encode_to_vec();
    many_blocks.extend_from_slice(&[(14 << 3) | 2, 0].repeat(4_000));
    for raw in [raw_with_field(14, &empty_entries), many_blocks] {
        let bytes = gzip(&raw);
        assert!(matches!(
            read_capture_strict_bytes_with_limits(&bytes, limits),
            Err(ReadError::LimitExceeded { kind: "decoded_mem_bytes", .. })
        ));
        assert!(read_capture_strict_bytes(&bytes).is_ok());
    }
}

/// The schema as it was before the CPU profile fields.
#[derive(Clone, PartialEq, prost::Message)]
struct LegacyHeader {
    #[prost(string, tag = "1")]
    git_commit: String,
    #[prost(string, tag = "13")]
    build_profile: String,
}

#[derive(Clone, PartialEq, prost::Message)]
struct LegacyCapture {
    #[prost(uint32, tag = "1")]
    format: u32,
    #[prost(message, repeated, tag = "2")]
    headers: Vec<LegacyHeader>,
    #[prost(message, repeated, tag = "6")]
    frames: Vec<FrameSample>,
    #[prost(message, repeated, tag = "11")]
    footers: Vec<RunFooter>,
}

fn legacy_capture() -> LegacyCapture {
    LegacyCapture {
        format: FORMAT,
        headers: vec![LegacyHeader { git_commit: "abc".into(), build_profile: "release".into() }],
        frames: vec![FrameSample { frame_index: 4, ..Default::default() }],
        footers: vec![RunFooter { total_frames: 1, ..Default::default() }],
    }
}

#[test]
fn bytes_without_the_new_fields_decode_with_defaults() {
    let bytes = gzip(&legacy_capture().encode_to_vec());
    for read in [
        read_capture_bytes(&bytes).expect("lenient read"),
        read_capture_strict_bytes(&bytes).expect("strict read"),
    ] {
        let header = &read.capture.headers[0];
        assert_eq!(header.git_commit, "abc");
        assert!(!header.breadcrumbs && !header.cpu_profile);
        assert_eq!(header.cpu_profile_hz, 0);
        assert!(read.capture.cpu_profile.is_empty());
        assert_eq!(read.capture.frames.len(), 1);
    }
}

#[test]
fn a_schema_without_the_new_fields_skips_them() {
    let legacy = legacy_capture();
    let mut capture = Capture::decode(legacy.encode_to_vec().as_slice()).expect("upgrade");
    capture.headers[0].breadcrumbs = true;
    capture.headers[0].cpu_profile = true;
    capture.headers[0].cpu_profile_hz = 999;
    capture.cpu_profile = vec![block(1), block(2)];
    let bytes = capture.encode_to_vec();
    assert!(bytes.len() > legacy.encoded_len());
    assert_eq!(LegacyCapture::decode(bytes.as_slice()).expect("legacy decode"), legacy);
}

#[test]
fn a_flights_stretches_come_back_as_they_were_recorded() {
    use vesuvite_perf_format::StretchRow;
    use vesuvite_perf_format::recorder::record_stretch_for;
    use vesuvite_perf_format::v1::StretchPart;

    let cap = TempCapture::new("stretches");
    let guard = init_path(&cap.path, RunHeader::default()).expect("open");
    let id = session_id();
    let rows = [
        StretchRow { name: "a".into(), part: StretchPart::WarmUp, start_ns: 0, end_ns: 5, ..Default::default() },
        StretchRow { name: "a".into(), part: StretchPart::Measured, start_ns: 5, end_ns: 9, loaded_bytes: 7, loading_ms: 3, started_loading: true },
    ];
    for row in &rows {
        assert_eq!(record_stretch_for(id, row.clone()), Publish::Accepted);
    }
    vesuvite_perf_format::record_frame(FrameSample { frame_index: 1, cpu_us: 11, card_us: 12, ..Default::default() });
    finish("test");
    drop(guard);
    assert_eq!(record_stretch_for(id, rows[0].clone()), Publish::Stale);
    for read in [read_capture_file(&cap.path).unwrap(), read_capture_strict_file(&cap.path).unwrap()] {
        let back: Vec<StretchRow> = read
            .capture
            .stretches
            .iter()
            .map(|s| StretchRow {
                name: read.strings.resolve(s.name_id).unwrap().to_owned(),
                part: s.part(),
                start_ns: s.start_ns,
                end_ns: s.end_ns,
                loaded_bytes: s.loaded_bytes,
                loading_ms: s.loading_ms,
                started_loading: s.started_loading,
            })
            .collect();
        assert_eq!(back, rows);
        let frame = &read.capture.frames[0];
        assert_eq!((frame.cpu_us, frame.card_us), (11, 12));
    }
}
