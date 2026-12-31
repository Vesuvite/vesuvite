//! Pipeline-input precedence, header fields and the CPU sampler's place in a session.

use super::*;

fn env(pairs: &[(&str, &str)]) -> FrozenEnv {
    FrozenEnv::from_pairs(pairs.iter().map(|&(k, v)| (OsString::from(k), OsString::from(v))))
}

struct Mocked {
    ctrl: Arc<Controller>,
    shared: Arc<MockShared>,
    _tmp: TempDir,
}

fn mocked(label: &str, pairs: &[(&str, &str)]) -> Mocked {
    let tmp = TempDir::new(label);
    let shared = MockShared::new();
    let mut cfg = base_config(tmp.path());
    cfg.env = env(pairs);
    let ops = MockRuntimeOps::new(1_700_009_000, Arc::clone(&shared));
    let rt = Runtime::new(Box::new(ops), Arc::new(Mutex::new(None)));
    let ctrl = Controller::spawn_with_runtime(cfg, false, false, rt).unwrap();
    Mocked { ctrl, shared, _tmp: tmp }
}

impl Mocked {
    fn events(&self) -> Vec<String> {
        self.shared.events.lock().unwrap().clone()
    }

    fn last_header(&self) -> v1::RunHeader {
        self.shared.headers.lock().unwrap().last().cloned().expect("a header")
    }

    /// Where the only event starting with `prefix` stands.
    fn at(&self, prefix: &str) -> usize {
        let events = self.events();
        let hits: Vec<_> = (0..events.len()).filter(|&i| events[i].starts_with(prefix)).collect();
        assert_eq!(hits.len(), 1, "{prefix} in {events:?}");
        hits[0]
    }

    fn assert_sampler_ran_inside_the_session(&self) {
        let order = [
            "activate:",
            "cpu_start:",
            "update_header:",
            "activate_capture:",
            "cpu_stop:",
            "seal_capture:",
            "begin_drain:",
            "end_capture:",
        ]
        .map(|prefix| self.at(prefix));
        assert!(order.is_sorted(), "{order:?} in {:?}", self.events());
        assert_eq!(self.shared.cpu_running.load(Ordering::SeqCst), 0);
    }

    fn stop(&self) {
        let st = status_of(&self.ctrl);
        let deadline = Instant::now() + Duration::from_secs(5);
        // `Busy` also means that the worker held the lock for a moment.
        while self.ctrl.request_stop(st.revision, st.session_id) != CaptureRequest::Accepted {
            assert!(Instant::now() < deadline, "stop was never accepted");
            thread::yield_now();
        }
        self.ctrl.wait_until(|s| s.phase == CapturePhase::Idle && !s.pending);
    }
}

/// The pipeline-input config of a capture started by `request` with the menu's setting on.
fn inputs_with_menu_on(request: StartRequest, pairs: &[(&str, &str)]) -> Option<v1::PipelineInputConfig> {
    let tmp = TempDir::new("inputs-precedence");
    let settings = tmp.path().join("settings.ini");
    let menu = tmp.path().join("menu_style.ini");
    fs::write(&menu, "pipeline_inputs = 1\n").unwrap();
    let mut ops = RealRecorderTestOps::new(1_700_009_100);
    ops.startup_settings_path = Some(settings);
    let mut cfg = base_config(tmp.path());
    cfg.env = env(pairs);
    let rt = Runtime::new(Box::new(ops), Arc::new(Mutex::new(None)));
    let ctrl = Controller::spawn_with_runtime(cfg, false, false, rt).unwrap();
    ctrl.admit_start_with_ticket(request).unwrap().wait().unwrap();
    let path = status_of(&ctrl).path.clone().unwrap();
    ctrl.shutdown("normal").unwrap();
    assert_eq!(fs::read_to_string(&menu).unwrap(), "pipeline_inputs = 1\n");
    let read = read_capture_strict_file(&path).expect("strict decode");
    read.capture.headers[0].pipeline_inputs.clone()
}

#[test]
fn the_menu_setting_counts_in_game_only_and_an_explicit_request_everywhere() {
    let _lock = VEPROF_MAIN_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _vk = VkEnabledRestoreGuard;
    let explicit = || StartRequest::Explicit(PathBuf::from("run.veprof"));
    let off = [("VSV_CAPTURE_INPUTS", "0")];

    assert!(inputs_with_menu_on(explicit(), &[]).is_none());
    assert!(inputs_with_menu_on(explicit(), &off).is_none());
    assert!(inputs_with_menu_on(StartRequest::Auto, &[]).is_none());
    assert!(inputs_with_menu_on(StartRequest::Live, &[]).is_some_and(|c| c.enabled && c.hash_filter.is_empty()));

    for (key, value, filter) in [
        ("VSV_CAPTURE_INPUTS", "yes", &[][..]),
        ("VSV_MICRO_CAPTURE_HASH", "CAFE", &["cafe"]),
        ("VSV_CAPTURE_HASH", "ab12", &["ab12"]),
    ] {
        for request in [explicit(), StartRequest::Live] {
            let config = inputs_with_menu_on(request, &[(key, value)]).unwrap_or_else(|| panic!("{key} must enable inputs"));
            assert!(config.enabled);
            assert_eq!(config.hash_filter, filter, "{key}");
        }
    }
}

#[test]
fn a_run_starts_a_capture_for_a_path_or_a_hash_only() {
    let tmp = TempDir::new("auto-starts");
    let mut cfg = base_config(tmp.path());
    for (pairs, expected) in [
        (&[][..], false),
        (&[("VSV_CAPTURE_INPUTS", "1"), ("VSV_CPU_PROFILE", "1")], false),
        (&[("VSV_MICRO_CAPTURE_HASH", "cafe")], true),
        (&[("VSV_VEPROF", "a.veprof")], true),
    ] {
        cfg.env = env(pairs);
        assert_eq!(cfg.auto_starts().unwrap(), expected, "{pairs:?}");
    }
    cfg.env = env(&[]);
    cfg.cli_veprof = Some(PathBuf::from("a.veprof"));
    assert!(cfg.auto_starts().unwrap());
}

#[test]
fn the_header_names_breadcrumbs_and_a_running_sampler() {
    let plain = mocked("header-plain", &[]);
    plain.ctrl.start_live_sync().unwrap();
    let header = plain.last_header();
    assert!(!header.breadcrumbs && !header.cpu_profile);
    assert_eq!(header.cpu_profile_hz, 0);
    plain.ctrl.shutdown("normal").unwrap();

    // The build decides what is effective, not the variable.
    let ineffective = mocked("header-env-only", &[("VSV_VK_BREADCRUMBS", "1")]);
    ineffective.ctrl.start_live_sync().unwrap();
    assert!(!ineffective.last_header().breadcrumbs);
    ineffective.ctrl.shutdown("normal").unwrap();

    let on = mocked("header-on", &[("VSV_CPU_PROFILE", "1"), ("VSV_CPU_PROFILE_HZ", "250")]);
    on.shared.breadcrumbs.store(true, Ordering::SeqCst);
    on.ctrl.start_live_sync().unwrap();
    let first = on.shared.headers.lock().unwrap()[0].clone();
    assert!(first.breadcrumbs && !first.cpu_profile, "nothing samples when the first header is written");
    let header = on.last_header();
    assert!(header.breadcrumbs && header.cpu_profile);
    assert_eq!(header.cpu_profile_hz, 250);
    on.ctrl.shutdown("normal").unwrap();
}

#[test]
fn the_sampler_runs_once_per_session_and_ends_before_the_drain() {
    let stopped = mocked("cpu-stop", &[("VSV_CPU_PROFILE", "1")]);
    stopped.ctrl.start_live_sync().unwrap();
    assert!(stopped.events()[stopped.at("cpu_start:")].ends_with(":999"));
    stopped.stop();
    stopped.assert_sampler_ran_inside_the_session();
    stopped.ctrl.start_live_sync().unwrap();
    stopped.stop();
    stopped.ctrl.shutdown("normal").unwrap();
    let count = |prefix: &str| stopped.events().iter().filter(|e| e.starts_with(prefix)).count();
    assert_eq!((count("cpu_start:"), count("cpu_stop:")), (2, 2));

    for reason in ["normal", "atexit", "signal"] {
        let ended = mocked("cpu-shutdown", &[("VSV_CPU_PROFILE", "1")]);
        ended.ctrl.start_live_sync().unwrap();
        ended.ctrl.shutdown(reason).unwrap();
        ended.assert_sampler_ran_inside_the_session();
    }

    let faulted = mocked("cpu-fault", &[("VSV_CPU_PROFILE", "1")]);
    faulted.ctrl.start_live_sync().unwrap();
    faulted.ctrl.on_writer_fault(CaptureError {
        session_id: status_of(&faulted.ctrl).session_id,
        path: PathBuf::new(),
        stage: "write",
        kind: io::ErrorKind::StorageFull,
        message: "disk full".to_owned(),
    });
    faulted.ctrl.wait_until(|s| s.phase == CapturePhase::Idle && !s.pending);
    faulted.assert_sampler_ran_inside_the_session();
    faulted.ctrl.shutdown("normal").unwrap();
}

#[test]
fn a_worker_panic_still_stops_the_sampler() {
    let m = mocked("cpu-panic", &[("VSV_CPU_PROFILE", "1")]);
    let shared = Arc::clone(&m.shared);
    *shared.on_activate_capture.lock().unwrap() = Some(Box::new(|_| panic!("injected activate panic")));
    assert!(m.ctrl.start_live_sync().is_err());
    assert!(m.ctrl.shutdown("normal").is_err());
    assert!(m.at("cpu_stop:") < m.at("end_capture:"));
    assert_eq!(shared.cpu_running.load(Ordering::SeqCst), 0);
}

#[test]
fn no_request_means_no_sampler() {
    for pairs in [&[][..], &[("VSV_CPU_PROFILE", "0")], &[("VSV_CPU_PROFILE_HZ", "100")]] {
        let m = mocked("cpu-off", pairs);
        m.ctrl.start_live_sync().unwrap();
        m.stop();
        m.ctrl.shutdown("normal").unwrap();
        assert!(!m.events().iter().any(|e| e.starts_with("cpu_") || e.starts_with("update_header:")), "{pairs:?}");
    }
}

/// The events without session ids and rates.
fn steps(events: &[String]) -> Vec<&str> {
    events.iter().map(|e| e.split(':').next().unwrap()).collect()
}

#[test]
fn a_capture_started_with_the_run_fails_when_its_sampler_does_not_start() {
    for (label, request) in [
        ("cpu-refused-explicit", StartRequest::Explicit(PathBuf::from("run.veprof"))),
        ("cpu-refused-auto", StartRequest::Auto),
    ] {
        let m = mocked(label, &[("VSV_CPU_PROFILE", "1")]);
        *m.shared.cpu_start_err.lock().unwrap() = Some("too many open files");
        let err = match request {
            StartRequest::Explicit(path) => m.ctrl.start_explicit_sync(path),
            _ => m.ctrl.start_auto_sync(),
        }
        .unwrap_err();
        assert_eq!(err.stage, "cpu_profile", "{label}");
        assert!(err.message.contains("too many open files"), "{label}: {}", err.message);
        assert_eq!(
            steps(&m.events()),
            [
                "prepare_enter",
                "prepare_capture",
                "before_commit",
                "activate",
                "set_vk_enabled",
                "cpu_start",
                "set_vk_enabled",
                "seal_capture",
                "begin_drain",
                "end_capture",
                "finish_enter",
                "finish_done",
            ],
            "{label}"
        );
        assert!(!m.shared.vk_enabled.load(Ordering::SeqCst), "{label}");
        assert!(!err.path.as_os_str().is_empty() && !err.path.exists(), "{label}: {} is left", err.path.display());

        let st = status_of(&m.ctrl);
        assert_eq!((st.phase, st.session_id, st.pending), (CapturePhase::Idle, 0, false), "{label}");
        assert!(st.issue.as_ref().is_some_and(|i| i.fatal && i.stage == "cpu_profile"), "{label}: {:?}", st.issue);
        m.ctrl.shutdown("normal").unwrap();
        assert_eq!(status_of(&m.ctrl).phase, CapturePhase::Closed, "{label}");
    }
}

#[test]
fn an_in_game_capture_goes_on_without_a_sampler_and_the_next_one_works() {
    let m = mocked("cpu-refused-live", &[("VSV_CPU_PROFILE", "1")]);
    *m.shared.cpu_start_err.lock().unwrap() = Some("too many open files");
    m.ctrl.start_live_sync().unwrap();
    let st = status_of(&m.ctrl);
    assert_eq!(st.phase, CapturePhase::Recording);
    let issue = st.issue.clone().expect("an issue");
    assert_eq!((issue.stage, issue.fatal), ("cpu_profile", false));
    assert!(issue.message.contains("too many open files"), "{}", issue.message);
    assert!(m.shared.headers.lock().unwrap().iter().all(|h| !h.cpu_profile && h.cpu_profile_hz == 0));
    assert!(m.at("cpu_start:") < m.at("activate_capture:"));
    m.stop();
    let st = status_of(&m.ctrl);
    assert!(st.issue.as_ref().is_some_and(|i| i.stage == "cpu_profile" && !i.fatal));
    assert!(st.path.as_ref().is_some_and(|p| p.exists()));
    assert!(!steps(&m.events()).contains(&"cpu_stop"));

    *m.shared.cpu_start_err.lock().unwrap() = None;
    m.shared.events.lock().unwrap().clear();
    m.ctrl.start_live_sync().unwrap();
    let st = status_of(&m.ctrl);
    assert_eq!(st.phase, CapturePhase::Recording);
    assert!(st.issue.is_none(), "{:?}", st.issue);
    assert!(m.last_header().cpu_profile);
    m.stop();
    m.assert_sampler_ran_inside_the_session();
    m.ctrl.shutdown("normal").unwrap();
}

/// The production path end to end: a real sampler, the recorder's clock, and the last window before the drain.
#[cfg(target_os = "linux")]
#[test]
fn a_real_sampler_records_into_the_capture_it_was_started_for() {
    let _lock = VEPROF_MAIN_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _vk = VkEnabledRestoreGuard;
    if let Err(err) = vesuvite_perf::cpu_sampler::probe(999) {
        panic!("this test needs perf events: {err}");
    }
    let tmp = TempDir::new("cpu-real");
    let mut cfg = base_config(tmp.path());
    cfg.env = env(&[("VSV_CPU_PROFILE", "1")]);
    let rt = Runtime::production(Arc::new(Mutex::new(None)), None);
    let ctrl = Controller::spawn_with_runtime(cfg, false, false, rt).unwrap();
    ctrl.start_live_sync().unwrap();
    let st = status_of(&ctrl);
    assert!(st.issue.is_none(), "{:?}", st.issue);
    let busy = Instant::now();
    while busy.elapsed() < Duration::from_millis(200) {
        std::hint::spin_loop();
    }
    let ended_ns = vesuvite_perf_format::recorder::elapsed_ns_for(st.session_id).expect("still recording");
    ctrl.shutdown("normal").unwrap();

    let read = read_capture_strict_file(st.path.as_ref().unwrap()).expect("strict decode");
    let header = read.capture.headers.last().unwrap();
    assert!(header.cpu_profile);
    assert_eq!(header.cpu_profile_hz, 999);
    let last = read.capture.cpu_profile.last().expect("the final window reached the file");
    assert!(last.end_ns >= ended_ns, "the final window ends at {} before {ended_ns}", last.end_ns);
    assert!(read.capture.cpu_profile.iter().all(|w| w.start_ns <= w.end_ns));
    let samples: u64 = read.capture.cpu_profile.iter().flat_map(|w| &w.entries).map(|e| e.samples).sum();
    assert!(samples > 0);
}
