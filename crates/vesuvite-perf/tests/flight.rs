use vesuvite_perf::{card_state, cpu_crowding, flight_report, format_flight, format_summary_text, summarize};
use vesuvite_perf_format::v1::{Capture, CounterDef, CounterSample, FrameSample, MemorySnapshot, RunFooter, RunHeader, Stretch, StretchPart, StringEntry};
use vesuvite_perf_format::{ReadCapture, StringTable};

const MS: u64 = 1_000_000;

/// 200 frames of 10 ms, then a cut of 500 ms, then 50 of 20 ms, one of them 90 ms.
fn capture() -> Capture {
    let mut cap = Capture {
        format: vesuvite_perf_format::FORMAT,
        headers: vec![RunHeader { gpu_name: "Card".into(), start_unix_ms: 1_798_042_140_000, ..Default::default() }],
        strings: vec![StringEntry { id: 1, value: "docks".into() }, StringEntry { id: 2, value: "beach".into() }],
        footers: vec![RunFooter::default()],
        ..Default::default()
    };
    cap.headers[0].env_flags =
        [("scene", "flight-streets"), ("scene_save", "0123456789abcdef0123")].map(|(k, v)| (k.into(), v.into())).into();
    let mut now = 1_000 * MS;
    let mut frame = |ms: u64| {
        now += ms * MS;
        let frame_index = cap.frames.len() as u64 + 1;
        cap.frames.push(FrameSample { frame_index, timestamp_ns: now, frame_us: ms * 1_000, cpu_us: 6_000, card_us: ms * 900, ..Default::default() });
        now
    };
    let a = (frame(10), (0..200).map(|_| frame(10)).last().unwrap());
    let b = (frame(500), (0..50).map(|i| frame(if i == 7 { 90 } else { 20 })).last().unwrap());
    let part = |name_id, part: StretchPart, (start_ns, end_ns), started_loading, loading_ms| Stretch {
        name_id,
        part: part as i32,
        start_ns,
        end_ns,
        loaded_bytes: 40_000_000,
        loading_ms,
        started_loading,
    };
    cap.stretches = vec![
        part(1, StretchPart::WarmUp, (0, a.0), false, 9_000),
        part(1, StretchPart::Measured, a, false, 0),
        part(2, StretchPart::WarmUp, (a.1, b.0), false, 0),
        part(2, StretchPart::Measured, b, true, 1_500),
        part(2, StretchPart::CoolDown, (b.1, b.1 + 1), false, 0),
    ];
    cap
}

fn read(cap: &Capture) -> ReadCapture {
    let mut strings = StringTable::default();
    for s in &cap.strings {
        strings.insert(s.id, s.value.clone());
    }
    ReadCapture { capture: cap.clone(), strings, truncated: false, finished: !cap.footers.is_empty(), salvaged_fields: 0 }
}

fn page(cap: &Capture) -> Result<String, String> {
    format_flight(&flight_report(&read(cap)))
}

#[test]
fn each_measured_stretch_has_its_own_times_and_the_cuts_are_in_none() {
    let report = flight_report(&read(&capture()));
    let [docks, beach] = &report.stretches[..] else { panic!("{:?}", report.stretches) };
    assert_eq!((docks.name.as_str(), docks.times.frames, docks.times.worst_ms), ("docks", 200, 10.0));
    assert!((docks.times.fps - 100.0).abs() < 1e-9);
    assert!((docks.times.low_1_percent_fps.unwrap() - 100.0).abs() < 1e-9);
    assert_eq!((docks.times.cpu_ms, docks.times.card_ms), (Some(6.0), Some(9.0)));
    assert_eq!((beach.times.frames, beach.times.worst_ms, beach.times.low_1_percent_fps), (50, 90.0, None));
    assert_eq!((report.all.frames, report.all.worst_ms), (250, 90.0));
    // The slowest 1% of 250 frames are three: 90, 20 and 20 ms.
    assert!((report.all.low_1_percent_fps.unwrap() - 3_000.0 / 130.0).abs() < 1e-6);
}

#[test]
fn the_page_says_where_loading_was_busy() {
    let page = page(&capture()).unwrap();
    assert!(page.contains("flight-streets, 2026-12-23") && page.contains("save 0123456789abcdef,"), "{page}");
    assert!(page.contains("beach began before its place had loaded"), "{page}");
    assert!(page.contains("beach: loading was still busy for 1.5 s"), "{page}");
    assert!(!page.contains("docks: loading") && !page.contains("9.0 s"), "a warm-up may load: {page}");
    assert!(page.lines().count() < 30, "one page");
}

#[test]
fn what_is_missing_from_a_recording_is_said() {
    let mut cap = capture();
    cap.frames.remove(100);
    cap.footers[0].dropped_messages = 4;
    let lost = page(&cap).unwrap();
    assert!(lost.contains("docks: 1 frames are not in the recording") && lost.contains("lost 4 messages"), "{lost}");
    cap.footers.clear();
    assert!(page(&cap).unwrap().contains("cut off"));
    for f in &mut cap.frames {
        (f.cpu_us, f.card_us) = (0, 0);
    }
    assert!(page(&cap).unwrap().contains("n/a"), "an older recording has no CPU or card time, not zero");
    cap.stretches.clear();
    assert!(page(&cap).unwrap_err().contains("no measured stretch"));
}

/// The recorders' counters over the whole capture: 100 s run, `queued` of it waiting besides.
fn with_counters(queued_ms: u64) -> Capture {
    let mut cap = capture();
    cap.strings.extend([(3, "sched.run_ns"), (4, "sched.queued_ns")].map(|(id, v)| StringEntry { id, value: v.into() }));
    let def = |id, name_id, group: &str| CounterDef { id, name_id, labels: [("group".to_owned(), group.to_owned())].into(), ..Default::default() };
    cap.counter_defs = vec![def(0, 3, "ours"), def(1, 3, "recorders"), def(2, 4, "ours"), def(3, 4, "recorders")];
    let sample = |timestamp_ns, run, queued| CounterSample { timestamp_ns, raw_values: vec![0, run * MS, u64::MAX / 2, queued * MS] };
    cap.counter_samples = vec![sample(1_000 * MS, 5, 5), sample(100_000 * MS, 100_005, 5 + queued_ms)];
    cap
}

#[test]
fn a_machine_busy_with_other_programs_is_told() {
    // 252 frames: 1% waiting is a quiet machine, 7% was one with builds running.
    let quiet = cpu_crowding(&read(&with_counters(1_000))).unwrap();
    assert!(!quiet.crowded && (quiet.queued_pct - 0.99).abs() < 0.01, "{quiet:?}");
    assert!((quiet.queued_ms_per_frame - 1_000.0 / 252.0).abs() < 1e-9, "{quiet:?}");
    let busy = with_counters(7_500);
    assert!(cpu_crowding(&read(&busy)).unwrap().crowded);
    for text in [page(&busy).unwrap(), format_summary_text(&summarize(&read(&busy), None), None)] {
        assert!(text.contains("WARNING") && text.contains("other programs were using the CPU"), "{text}");
    }
    assert!(!page(&with_counters(1_000)).unwrap().contains("other programs"));
    assert_eq!(cpu_crowding(&read(&capture())), None, "an older recording says nothing of it");
}

#[test]
fn the_cards_clock_heat_and_other_programs_memory_are_told() {
    let mut cap = capture();
    let names = ["card.clock", "card.temperature", "card.memory_used"];
    cap.strings.extend(names.iter().zip(10..).map(|(v, id)| StringEntry { id, value: (*v).into() }));
    cap.counter_defs = (0..3).map(|id| CounterDef { id, name_id: 10 + id, ..Default::default() }).collect();
    // The first sample is from before the first reading.
    let samples = [(1, [0, 0, 0]), (2, [2_700, 60, 14_000]), (3, [2_400, 66, 14_500]), (4, [2_745, 65, 14_200])];
    cap.counter_samples = samples.map(|(s, v)| CounterSample { timestamp_ns: s * 1_000 * MS, raw_values: v.to_vec() }).into();
    cap.memory_snapshots = vec![MemorySnapshot { timestamp_ns: 2_000 * MS, vram_mb: 11_000, ..Default::default() }];
    let state = card_state(&read(&cap)).unwrap();
    assert_eq!((state.clock_mhz.unwrap().min, state.clock_mhz.unwrap().median), (2_400, 2_700));
    assert_eq!((state.temperature_c.unwrap().max, state.others_memory_mb.unwrap().median), (66, 3_200));
    assert_eq!(state.power_w, None);
    for text in [page(&cap).unwrap(), format_summary_text(&summarize(&read(&cap), None), None)] {
        assert!(text.contains("2700 MHz (lowest 2400), at most 66 C, other programs held 3200 MB"), "{text}");
    }
    assert_eq!(card_state(&read(&capture())), None);
}
