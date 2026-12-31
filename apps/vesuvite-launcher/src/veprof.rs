use std::ffi::OsString;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime};

use crate::cli;
use crate::model::{
    FrameGroupStats, HeaderSummary, VesuvitePaths, LoadedProfile, PREP_PHASE_NAMES, ProfWindow,
    ShaderRankEntry, SummaryReport, TopShadersReport,
};
use crate::runner;

const PROF_TIMEOUT: Duration = Duration::from_secs(120);
const TOP_SHADERS: usize = 20;

fn with_window(mut args: Vec<OsString>, window: Option<&str>) -> Vec<OsString> {
    if let Some(window) = window {
        args.push("--window".into());
        args.push(window.into());
    }
    args
}

pub fn summary_args(file: &Path, window: Option<&str>) -> Vec<OsString> {
    let args = vec!["summary".into(), file.into(), "--json".into()];
    with_window(args, window)
}

pub fn top_shaders_args(file: &Path, n: usize, window: Option<&str>) -> Vec<OsString> {
    let args = vec![
        "top-shaders".into(),
        file.into(),
        "--n".into(),
        n.to_string().into(),
        "--json".into(),
    ];
    with_window(args, window)
}

pub fn export_args(file: &Path, out: &Path, window: Option<&str>) -> Vec<OsString> {
    let args = vec!["export".into(), file.into(), "--out".into(), out.into()];
    with_window(args, window)
}

pub fn parse_summary(json: &str) -> Result<SummaryReport, String> {
    serde_json::from_str(json).map_err(|e| format!("could not read the profile summary: {e}"))
}

pub fn parse_top_shaders(json: &str) -> Result<TopShadersReport, String> {
    serde_json::from_str(json).map_err(|e| format!("could not read the shader ranking: {e}"))
}

fn last_line(text: &str) -> Option<&str> {
    text.lines().rev().map(str::trim).find(|l| !l.is_empty())
}

fn run_prof(paths: &VesuvitePaths, args: &[OsString]) -> Result<String, String> {
    let spec = cli::prof_command(paths, args)
        .ok_or_else(|| "vesuvite was not found, so the profile cannot be read".to_owned())?;
    let captured = runner::run_capture(&spec, PROF_TIMEOUT)
        .map_err(|e| format!("vesuvite prof could not run: {e}"))?;
    if captured.exit.success {
        return Ok(captured.stdout);
    }
    let detail = last_line(&captured.stderr)
        .or_else(|| last_line(&captured.stdout))
        .map(str::to_owned);
    Err(detail.unwrap_or_else(|| match captured.exit.code {
        Some(code) => format!("vesuvite prof exited with code {code}"),
        None => "vesuvite prof was stopped before it finished".to_owned(),
    }))
}

pub fn load(paths: &VesuvitePaths, file: &Path, window: Option<&str>) -> Result<LoadedProfile, String> {
    if let Some(window) = window {
        validate_window(window)?;
    }
    let summary = parse_summary(&run_prof(paths, &summary_args(file, window))?)?;
    let top = parse_top_shaders(&run_prof(
        paths,
        &top_shaders_args(file, TOP_SHADERS, window),
    )?)?;
    Ok(LoadedProfile {
        file: file.to_path_buf(),
        summary,
        top,
    })
}

pub fn export_perfetto(paths: &VesuvitePaths, file: &Path) -> Result<PathBuf, String> {
    let stem = file.file_stem().map_or_else(
        || "profile".to_owned(),
        |s| s.to_string_lossy().into_owned(),
    );
    let out = file.with_file_name(format!("{stem}-perfetto.json"));
    run_prof(paths, &export_args(file, &out, None))?;
    Ok(out)
}

pub fn recent_veprofs(dir: &Path, limit: usize) -> Vec<PathBuf> {
    let Ok(mut found) = scan_captures(dir) else {
        return Vec::new();
    };
    found.truncate(limit);
    found
}

pub fn scan_captures(dir: &Path) -> io::Result<Vec<PathBuf>> {
    let read = match fs::read_dir(dir) {
        Ok(read) => read,
        Err(err) if err.kind() == io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(err) => return Err(err),
    };
    let mut found: Vec<(SystemTime, PathBuf)> = Vec::new();
    for entry in read {
        let entry = match entry {
            Ok(entry) => entry,
            Err(err) if err.kind() == io::ErrorKind::NotFound => continue,
            Err(err) => return Err(err),
        };
        let path = entry.path();
        if !path
            .extension()
            .is_some_and(|ext| ext.eq_ignore_ascii_case("veprof"))
        {
            continue;
        }
        let meta = match entry.metadata() {
            Ok(meta) => meta,
            Err(err) if err.kind() == io::ErrorKind::NotFound => continue,
            Err(err) => return Err(err),
        };
        if meta.is_file() {
            let modified = meta.modified().unwrap_or(SystemTime::UNIX_EPOCH);
            found.push((modified, path));
        }
    }
    found.sort_by(|a, b| b.cmp(a));
    Ok(found.into_iter().map(|(_, p)| p).collect())
}

pub fn group(s: &SummaryReport, w: ProfWindow) -> &FrameGroupStats {
    match w {
        ProfWindow::WholeRun => &s.whole_3d,
        ProfWindow::SteadyTail => &s.steady_tail,
    }
}

pub fn delta_pct(base: f64, cand: f64) -> Option<f64> {
    if !base.is_finite() || !cand.is_finite() || base == 0.0 {
        return None;
    }
    Some((cand - base) / base.abs() * 100.0)
}

pub fn validate_window(text: &str) -> Result<(), String> {
    let raw = text.trim();
    let expected = "expected A..B, A..=B, A.., ..B, or tail:N";
    if raw.is_empty() {
        return Err(format!("empty window; {expected}"));
    }
    if let Some(rest) = raw.strip_prefix("tail:") {
        return match rest.trim().parse::<usize>() {
            Ok(0) => Err("tail:N needs N of at least 1".to_owned()),
            Ok(_) => Ok(()),
            Err(_) => Err(format!("invalid tail count in '{raw}'")),
        };
    }
    let (left, right) = raw
        .split_once("..=")
        .or_else(|| raw.split_once(".."))
        .map(|(a, b)| (a.trim(), b.trim()))
        .ok_or_else(|| format!("invalid window '{raw}'; {expected}"))?;
    if left.is_empty() && right.is_empty() {
        return Err(format!(
            "invalid window '{raw}'; give at least one frame number"
        ));
    }
    let bound = |side: &str, what: &str| -> Result<Option<u64>, String> {
        if side.is_empty() {
            return Ok(None);
        }
        side.parse::<u64>()
            .map(Some)
            .map_err(|_| format!("invalid {what} frame '{side}' in '{raw}'"))
    };
    let start = bound(left, "start")?;
    let end = bound(right, "end")?;
    if let (Some(a), Some(b)) = (start, end)
        && a > b
    {
        return Err(format!(
            "invalid window '{raw}': start frame {a} is after end frame {b}"
        ));
    }
    Ok(())
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Kpis {
    pub fps: f64,
    pub p50_ms: f64,
    pub p95_ms: f64,
    pub p99_ms: f64,
    pub slow_frames: usize,
    pub longest_ms: f64,
    pub vram_peak_mb: u64,
    pub rss_peak_mb: u64,
}

pub fn kpis(s: &SummaryReport, w: ProfWindow) -> Kpis {
    let g = group(s, w);
    Kpis {
        fps: g.fps,
        p50_ms: g.frame_ms_p50,
        p95_ms: g.frame_ms_p95,
        p99_ms: g.frame_ms_p99,
        slow_frames: s.slow_frames.len(),
        longest_ms: g.frame_ms_max,
        vram_peak_mb: s.memory.vram_peak_mb,
        rss_peak_mb: s.memory.rss_peak_mb,
    }
}

pub fn phase_segments(g: &FrameGroupStats) -> [(usize, &'static str, f64); 14] {
    std::array::from_fn(|index| {
        let name = PREP_PHASE_NAMES[index];
        let mean = g
            .prep_phases
            .iter()
            .find(|p| p.name == name)
            .map_or(0.0, |p| p.mean_ms);
        (index, name, if mean.is_finite() { mean } else { 0.0 })
    })
}

pub fn filter_queue<'a>(r: &'a TopShadersReport, queue: Option<&str>) -> Vec<&'a ShaderRankEntry> {
    r.entries
        .iter()
        .filter(|e| queue.is_none_or(|q| e.queue.eq_ignore_ascii_case(q)))
        .collect()
}

pub fn forensics_note(h: &HeaderSummary) -> Option<String> {
    let what = match (h.capture_inputs, h.breadcrumbs) {
        (true, true) => "shader inputs and GPU breadcrumbs",
        (true, false) => "shader inputs",
        (false, true) => "GPU breadcrumbs",
        (false, false) => return None,
    };
    Some(format!(
        "This capture also recorded {what}, so its frame times are not a clean performance measurement."
    ))
}

#[cfg(test)]
mod parity_tests;

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use serde_json::{Value, json};

    use super::*;
    use super::parity_tests::filled_summary;
    use crate::model::{PrepPhaseStat, SlowFrameSummary};

    fn all_phases_json() -> Value {
        let phases: Vec<Value> = PREP_PHASE_NAMES
            .iter()
            .enumerate()
            .map(|(i, name)| json!({ "name": name, "mean_ms": i as f64 + 0.5, "p50_ms": i as f64 }))
            .collect();
        Value::Array(phases)
    }

    #[test]
    fn all_fourteen_prep_phases_and_sections_deserialize() {
        let json = json!({
            "header": { "gpu_name": "RTX 4090", "card_budget_mb": 10240, "finished": true },
            "whole_3d": { "label": "whole", "frame_count": 100, "fps": 61.5, "prep_phases": all_phases_json() },
            "steady_tail": { "label": "tail", "frame_count": 40, "fps": 72.25, "frame_ms_p99": 20.5, "prep_phases": all_phases_json() },
            "memory": { "vram_peak_mb": 9000, "rss_peak_mb": 12000, "vkmem": { "textures_mb": 5 }, "placed": { "count": 2 } },
            "subsystems": {
                "sample_count": 3,
                "lto": { "queued": 4 },
                "top_barrier_sites": [{ "site": "draw", "calls": 9 }],
                "transfers": { "readbacks_count": 7 }
            },
            "slow_frames": [{ "frame_index": 12, "frame_ms": 80.0, "trigger_reason": "prep" }]
        });
        let s = parse_summary(&json.to_string()).unwrap();
        assert_eq!(s.header.gpu_name, "RTX 4090");
        assert_eq!(s.header.card_budget_mb, 10240);
        assert!(s.header.finished);
        assert_eq!(s.whole_3d.prep_phases.len(), 14);
        assert_eq!(s.steady_tail.prep_phases.len(), 14);
        for (i, phase) in s.steady_tail.prep_phases.iter().enumerate() {
            assert_eq!(phase.name, PREP_PHASE_NAMES[i]);
            assert_eq!(phase.mean_ms, i as f64 + 0.5);
            assert_eq!(phase.p50_ms, i as f64);
        }
        assert_eq!(s.steady_tail.fps, 72.25);
        assert_eq!(s.memory.vkmem.textures_mb, 5);
        assert_eq!(s.memory.placed.count, 2);
        assert_eq!(s.subsystems.lto.queued, 4);
        assert_eq!(s.subsystems.top_barrier_sites[0].site, "draw");
        assert_eq!(s.subsystems.transfers.readbacks_count, 7);
        assert_eq!(s.slow_frames[0].frame_index, 12);
        assert_eq!(s.slow_frames[0].trigger_reason, "prep");
    }

    #[test]
    fn null_floats_become_nan() {
        let s = parse_summary(
            r#"{"whole_3d":{"fps":null,"frame_ms_p50":4.5,"prep_phases":[{"name":"plan","mean_ms":null,"p50_ms":1.0}]},
                "memory":{"vram_median_mb":null},"slow_frames":[{"frame_ms":null}]}"#,
        )
        .unwrap();
        assert!(s.whole_3d.fps.is_nan());
        assert_eq!(s.whole_3d.frame_ms_p50, 4.5);
        assert!(s.whole_3d.prep_phases[0].mean_ms.is_nan());
        assert!(s.memory.vram_median_mb.is_nan());
        assert!(s.slow_frames[0].frame_ms.is_nan());
        let top = parse_top_shaders(
            r#"{"entries":[{"rank":1,"shader":"a","pct_gpu_time":null,"longest_ms":null}]}"#,
        )
        .unwrap();
        assert!(top.entries[0].pct_gpu_time.is_nan());
        assert!(top.entries[0].longest_ms.is_nan());

        let mut perf = filled_summary();
        perf.whole_3d.fps = f64::NAN;
        perf.steady_tail.frame_ms_p99 = f64::INFINITY;
        let round = parse_summary(&serde_json::to_string(&perf).unwrap()).unwrap();
        assert!(round.whole_3d.fps.is_nan());
        assert!(round.steady_tail.frame_ms_p99.is_nan());
    }

    #[test]
    fn summary_from_older_vesuvite_has_no_modes_or_rankings() {
        let s = parse_summary(r#"{"header":{"gpu_name":"x","card_times":true}}"#).unwrap();
        assert!(s.gpu.is_none() && s.cpu.is_none());
        assert_eq!(forensics_note(&s.header), None);
        let s = parse_summary(r#"{"header":{"breadcrumbs":true},"gpu":null,"cpu":null}"#).unwrap();
        assert!(s.gpu.is_none() && s.cpu.is_none());
        assert!(forensics_note(&s.header).unwrap().contains("breadcrumbs"));
    }

    #[test]
    fn unknown_fields_are_ignored() {
        let s = parse_summary(
            r#"{"future":1,"header":{"gpu_name":"x","new_field":[1,2]},"whole_3d":{"fps":30.0,"extra":{"a":1}}}"#,
        )
        .unwrap();
        assert_eq!(s.header.gpu_name, "x");
        assert_eq!(s.whole_3d.fps, 30.0);
        let top = parse_top_shaders(r#"{"entries":[],"surprise":true}"#).unwrap();
        assert!(top.entries.is_empty());
        assert!(
            parse_summary("not json")
                .unwrap_err()
                .contains("profile summary")
        );
        assert!(
            parse_top_shaders("")
                .unwrap_err()
                .contains("shader ranking")
        );
        assert_eq!(parse_summary("{}").unwrap(), SummaryReport::default());
    }

    #[test]
    fn phase_segments_are_14_in_order() {
        let g = FrameGroupStats {
            prep_phases: vec![
                PrepPhaseStat {
                    name: "settle".into(),
                    mean_ms: 1.5,
                    p50_ms: 0.0,
                },
                PrepPhaseStat {
                    name: "mystery".into(),
                    mean_ms: 9.0,
                    p50_ms: 0.0,
                },
                PrepPhaseStat {
                    name: "plan".into(),
                    mean_ms: 0.25,
                    p50_ms: 0.0,
                },
                PrepPhaseStat {
                    name: "census".into(),
                    mean_ms: f64::NAN,
                    p50_ms: 0.0,
                },
            ],
            ..FrameGroupStats::default()
        };
        let segments = phase_segments(&g);
        assert_eq!(segments.len(), 14);
        for (i, (index, name, _)) in segments.iter().enumerate() {
            assert_eq!((*index, *name), (i, PREP_PHASE_NAMES[i]));
        }
        assert_eq!(segments[0].2, 0.25);
        assert_eq!(segments[1].2, 0.0);
        assert_eq!(segments[13].2, 1.5);
        assert!(segments.iter().all(|s| s.2.is_finite()));
        assert!(
            phase_segments(&FrameGroupStats::default())
                .iter()
                .all(|s| s.2 == 0.0)
        );
    }

    #[test]
    fn kpis_pick_window_group() {
        let mut s = SummaryReport {
            whole_3d: FrameGroupStats {
                fps: 50.0,
                frame_ms_p50: 20.0,
                frame_ms_p95: 30.0,
                frame_ms_p99: 40.0,
                frame_ms_max: 90.0,
                ..FrameGroupStats::default()
            },
            steady_tail: FrameGroupStats {
                fps: 70.0,
                frame_ms_p50: 14.0,
                frame_ms_p95: 18.0,
                frame_ms_p99: 22.0,
                frame_ms_max: 31.0,
                ..FrameGroupStats::default()
            },
            slow_frames: vec![SlowFrameSummary::default(); 3],
            ..SummaryReport::default()
        };
        s.memory.vram_peak_mb = 8000;
        s.memory.rss_peak_mb = 11000;
        let whole = kpis(&s, ProfWindow::WholeRun);
        assert_eq!(
            whole,
            Kpis {
                fps: 50.0,
                p50_ms: 20.0,
                p95_ms: 30.0,
                p99_ms: 40.0,
                slow_frames: 3,
                longest_ms: 90.0,
                vram_peak_mb: 8000,
                rss_peak_mb: 11000,
            }
        );
        let tail = kpis(&s, ProfWindow::SteadyTail);
        assert_eq!((tail.fps, tail.p99_ms, tail.longest_ms), (70.0, 22.0, 31.0));
        assert_eq!(tail.slow_frames, 3);
        assert_eq!(group(&s, ProfWindow::WholeRun).fps, 50.0);
        assert_eq!(group(&s, ProfWindow::SteadyTail).fps, 70.0);
    }

    #[test]
    fn kpi_diff_between_two_reports_uses_delta_pct() {
        let mut base = SummaryReport::default();
        base.steady_tail.fps = 50.0;
        base.steady_tail.frame_ms_p99 = 0.0;
        let mut cand = SummaryReport::default();
        cand.steady_tail.fps = 60.0;
        cand.steady_tail.frame_ms_p99 = 20.0;
        let (a, b) = (
            kpis(&base, ProfWindow::SteadyTail),
            kpis(&cand, ProfWindow::SteadyTail),
        );
        assert_eq!(delta_pct(a.fps, b.fps), Some(20.0));
        assert_eq!(delta_pct(a.p99_ms, b.p99_ms), None);
    }

    #[test]
    fn queue_filter() {
        let entry = |rank: usize, queue: &str| ShaderRankEntry {
            rank,
            queue: queue.to_owned(),
            ..ShaderRankEntry::default()
        };
        let report = TopShadersReport {
            entries: vec![
                entry(1, "direct"),
                entry(2, "compute"),
                entry(3, "Direct"),
                entry(4, "copy"),
            ],
            ..TopShadersReport::default()
        };
        assert_eq!(filter_queue(&report, None).len(), 4);
        let direct: Vec<usize> = filter_queue(&report, Some("direct"))
            .iter()
            .map(|e| e.rank)
            .collect();
        assert_eq!(direct, [1, 3]);
        assert!(filter_queue(&report, Some("layer")).is_empty());
    }

    #[test]
    fn delta_pct_handles_zero_and_nan() {
        assert_eq!(delta_pct(50.0, 60.0), Some(20.0));
        assert_eq!(delta_pct(50.0, 25.0), Some(-50.0));
        assert_eq!(delta_pct(-10.0, -5.0), Some(50.0));
        assert_eq!(delta_pct(0.0, 5.0), None);
        assert_eq!(delta_pct(f64::NAN, 5.0), None);
        assert_eq!(delta_pct(5.0, f64::NAN), None);
        assert_eq!(delta_pct(f64::INFINITY, 5.0), None);
        assert_eq!(delta_pct(4.0, 4.0), Some(0.0));
    }

    #[test]
    fn args_exact() {
        let file = Path::new("/tmp/run.veprof");
        let os = |items: &[&str]| -> Vec<OsString> { items.iter().map(OsString::from).collect() };
        assert_eq!(
            summary_args(file, None),
            os(&["summary", "/tmp/run.veprof", "--json"])
        );
        assert_eq!(
            summary_args(file, Some("tail:300")),
            os(&[
                "summary",
                "/tmp/run.veprof",
                "--json",
                "--window",
                "tail:300"
            ])
        );
        assert_eq!(
            top_shaders_args(file, 20, None),
            os(&["top-shaders", "/tmp/run.veprof", "--n", "20", "--json"])
        );
        assert_eq!(
            top_shaders_args(file, 5, Some("10..=99")),
            os(&[
                "top-shaders",
                "/tmp/run.veprof",
                "--n",
                "5",
                "--json",
                "--window",
                "10..=99"
            ])
        );
        assert_eq!(
            export_args(file, Path::new("/tmp/out.json"), None),
            os(&["export", "/tmp/run.veprof", "--out", "/tmp/out.json"])
        );
        assert_eq!(
            export_args(file, Path::new("/tmp/out.json"), Some("..50")),
            os(&[
                "export",
                "/tmp/run.veprof",
                "--out",
                "/tmp/out.json",
                "--window",
                "..50"
            ])
        );
    }

    #[test]
    fn window_syntax() {
        for good in [
            "10..20", "10..=20", "10..", "..20", "tail:300", " 5 .. 9 ", "tail: 7", "3..=3", "0..0",
        ] {
            assert!(validate_window(good).is_ok(), "{good}");
        }
        for bad in [
            "", "  ", "..", "..=", "tail:0", "tail:", "tail:x", "20..10", "a..b", "10", "-1..5",
            "1...2x",
        ] {
            assert!(validate_window(bad).is_err(), "{bad}");
        }
        assert!(validate_window("20..10").unwrap_err().contains("20"));
    }

    struct Scratch(PathBuf);

    impl Scratch {
        fn new() -> Scratch {
            static NEXT: AtomicUsize = AtomicUsize::new(0);
            let dir = std::env::temp_dir().join(format!(
                "vesuvite-veprof-{}-{}",
                std::process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed)
            ));
            let _ = fs::remove_dir_all(&dir);
            fs::create_dir_all(&dir).unwrap();
            Scratch(dir)
        }
    }

    impl Drop for Scratch {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn touch_capture(dir: &Path, name: &str, mtime: SystemTime) -> PathBuf {
        let path = dir.join(name);
        fs::write(&path, b"x").unwrap();
        let file = fs::File::options().write(true).open(&path).unwrap();
        file.set_modified(mtime).unwrap();
        path
    }

    fn file_names(paths: &[PathBuf]) -> Vec<String> {
        paths
            .iter()
            .map(|p| p.file_name().unwrap().to_string_lossy().into_owned())
            .collect()
    }

    #[test]
    fn recent_veprofs_are_newest_first_and_filtered() {
        let dir = Scratch::new();
        let base = SystemTime::UNIX_EPOCH + Duration::from_secs(1_700_000_000);
        for (name, age) in [
            ("old.veprof", 10),
            ("vesuvite-1700000000-1.veprof", 100),
            ("vesuvite-1700000000-2.veprof", 100),
            ("vesuvite-1700000000.veprof", 100),
            ("vesuvite-1700000000-relaunch-42.veprof", 200),
            ("custom capture (1).veprof", 250),
            ("new.VEPROF", 300),
            ("note.txt", 500),
            ("ignored.veprof.tmp", 600),
        ] {
            touch_capture(&dir.0, name, base + Duration::from_secs(age));
        }
        let sub = dir.0.join("folder.veprof");
        fs::create_dir(&sub).unwrap();
        touch_capture(&sub, "nested.veprof", base + Duration::from_secs(900));
        let expected = [
            "new.VEPROF",
            "custom capture (1).veprof",
            "vesuvite-1700000000-relaunch-42.veprof",
            "vesuvite-1700000000.veprof",
            "vesuvite-1700000000-2.veprof",
            "vesuvite-1700000000-1.veprof",
            "old.veprof",
        ];
        assert_eq!(file_names(&scan_captures(&dir.0).unwrap()), expected);
        assert_eq!(file_names(&recent_veprofs(&dir.0, 10)), expected);
        assert_eq!(file_names(&recent_veprofs(&dir.0, 2)), &expected[..2]);
        assert!(recent_veprofs(&dir.0.join("missing"), 5).is_empty());
        assert!(recent_veprofs(&dir.0.join("note.txt"), 5).is_empty());
    }

    #[test]
    fn scan_captures_does_not_truncate_and_breaks_mtime_ties_by_path() {
        let dir = Scratch::new();
        let tied = SystemTime::UNIX_EPOCH + Duration::from_secs(1_700_000_500);
        let mut expected = Vec::new();
        for i in 0..25 {
            let name = format!("vesuvite-1700000500-{i:02}.veprof");
            touch_capture(&dir.0, &name, tied);
            expected.push(name);
        }
        expected.reverse();
        assert_eq!(file_names(&scan_captures(&dir.0).unwrap()), expected);
    }

    #[test]
    fn scan_captures_handles_missing_and_non_directory_paths() {
        let dir = Scratch::new();
        assert!(scan_captures(&dir.0.join("missing")).unwrap().is_empty());
        let file = dir.0.join("not-a-dir.veprof");
        fs::write(&file, b"x").unwrap();
        assert!(scan_captures(&file).is_err());
    }

    #[cfg(unix)]
    #[test]
    fn scan_captures_surfaces_unreadable_directory_error() {
        use std::os::unix::fs::PermissionsExt;

        struct RestoreMode(PathBuf);
        impl Drop for RestoreMode {
            fn drop(&mut self) {
                let _ = fs::set_permissions(&self.0, fs::Permissions::from_mode(0o755));
            }
        }

        let dir = Scratch::new();
        let blocked = dir.0.join("blocked");
        fs::create_dir(&blocked).unwrap();
        fs::set_permissions(&blocked, fs::Permissions::from_mode(0o000)).unwrap();
        let _restore = RestoreMode(blocked.clone());
        let err = scan_captures(&blocked).unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::PermissionDenied);
        assert!(recent_veprofs(&blocked, 5).is_empty());
    }

    #[cfg(unix)]
    mod fake_vesuvite {
        use std::os::unix::fs::PermissionsExt;

        use super::*;
        use crate::model::Provenance;

        fn paths_with_script(dir: &Scratch, body: &str) -> VesuvitePaths {
            let exe = dir.0.join("vesuvite");
            fs::write(&exe, format!("#!/bin/sh\n{body}\n")).unwrap();
            fs::set_permissions(&exe, fs::Permissions::from_mode(0o755)).unwrap();
            VesuvitePaths {
                vesuvite_exe: Some(exe),
                vesuvite_root: None,
                cache_dir: dir.0.join("cache"),
                cache_from: Provenance::Default,
                data_dir: dir.0.join("data"),
                data_from: Provenance::Default,
            }
        }

        const SCRIPT: &str = r#"
case "$2" in
  summary) printf '%s' '{"header":{"gpu_name":"Test GPU"},"steady_tail":{"fps":null,"frame_ms_p99":16.5}}' ;;
  top-shaders) printf '%s' '{"total_frames":9,"entries":[{"rank":1,"shader":"s1","queue":"direct","pct_gpu_time":12.5}]}' ;;
  export) : > "$5" ;;
esac
"#;

        #[test]
        fn load_runs_summary_and_top_shaders() {
            let dir = Scratch::new();
            let paths = paths_with_script(&dir, SCRIPT);
            let file = dir.0.join("run.veprof");
            let loaded = load(&paths, &file, None).unwrap();
            assert_eq!(loaded.file, file);
            assert_eq!(loaded.summary.header.gpu_name, "Test GPU");
            assert!(loaded.summary.steady_tail.fps.is_nan());
            assert_eq!(loaded.summary.steady_tail.frame_ms_p99, 16.5);
            assert_eq!(loaded.top.entries[0].shader, "s1");
            assert_eq!(loaded.top.total_frames, 9);
            assert!(load(&paths, &file, Some("20..10")).is_err());
            assert!(load(&paths, &file, Some("tail:30")).is_ok());
        }

        #[test]
        fn load_reports_last_stderr_line_on_failure() {
            let dir = Scratch::new();
            let paths = paths_with_script(
                &dir,
                "echo noise >&2\necho 'Error: not a veprof file' >&2\necho >&2\nexit 2",
            );
            let err = load(&paths, &dir.0.join("bad.veprof"), None).unwrap_err();
            assert_eq!(err, "Error: not a veprof file");
            let silent = paths_with_script(&dir, "exit 3");
            assert_eq!(
                load(&silent, &dir.0.join("x.veprof"), None).unwrap_err(),
                "vesuvite prof exited with code 3"
            );
            let garbage = paths_with_script(&dir, "echo 'not json'");
            assert!(
                load(&garbage, &dir.0.join("x.veprof"), None)
                    .unwrap_err()
                    .contains("profile summary")
            );
        }

        #[test]
        fn load_without_vesuvite_is_an_error() {
            let dir = Scratch::new();
            let mut paths = paths_with_script(&dir, "exit 0");
            paths.vesuvite_exe = None;
            assert!(
                load(&paths, &dir.0.join("x.veprof"), None)
                    .unwrap_err()
                    .contains("vesuvite was not found")
            );
        }

        #[test]
        fn export_writes_perfetto_json_beside_the_file() {
            let dir = Scratch::new();
            let paths = paths_with_script(&dir, SCRIPT);
            let file = dir.0.join("session.veprof");
            let out = export_perfetto(&paths, &file).unwrap();
            assert_eq!(out, dir.0.join("session-perfetto.json"));
            assert!(out.is_file());
        }
    }
}
