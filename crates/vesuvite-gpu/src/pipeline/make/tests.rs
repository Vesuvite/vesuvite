use super::*;
use super::super::host::sidecar::{AliasKind, ExpectedStageIdentity};
use vesuvite_gpu_abi::HostBackend as _;
use std::collections::BTreeSet;

#[test]
fn commit_headroom_saturates_at_zero() {
    let commit = SystemCommit { used: 60 << 30, limit: 64 << 30 };
    assert_eq!(commit.headroom(), 4 << 30);
    let over_limit = SystemCommit { used: 65 << 30, ..commit };
    assert_eq!(over_limit.headroom(), 0);
}

#[test]
fn only_disk_warmed_unasked_pipelines_become_eligible_for_recreation() {
    let base = Arc::new(crate::pipeline::interface::tests::pending(Vec::new(), None));
    let quad = Pending::quad_of(&base);
    for pipeline in [&*base, &quad] {
        pipeline.queue_state.store(MAKING, Ordering::Relaxed);
        assert!(!pipeline.release_if_unasked(true));
        assert!(!pipeline.warmed.load(Ordering::Relaxed));
        assert_eq!(pipeline.queue_state.load(Ordering::Relaxed), MAKING);

        pipeline.asked.store(0, Ordering::Relaxed);
        assert!(!pipeline.release_if_unasked(false));
        assert_eq!(pipeline.queue_state.load(Ordering::Relaxed), MAKING);

        pipeline.asked.store(u64::MAX, Ordering::Relaxed);
        assert!(pipeline.release_if_unasked(false));
        assert!(pipeline.warmed.load(Ordering::Relaxed));
        assert_eq!(pipeline.queue_state.load(Ordering::Relaxed), NOT_QUEUED);
    }
}

#[test]
fn preload_runs_only_when_asked_for() {
    assert!(!preload_asked(None));
    // `set VSV_PRELOAD=0 && vesuvite ...` in cmd keeps the space before `&&`.
    for off in ["0", "0 ", " 0", "", " ", "off", "OFF", "false", "no"] {
        assert!(!preload_asked(Some(off)), "{off:?}");
    }
    for on in ["1", " 1 ", "on", "True", "yes"] {
        assert!(preload_asked(Some(on)), "{on:?}");
    }
}

#[test]
fn flush_limit_reads_a_padded_number() {
    assert_eq!(flush_limit_s(None), PRELOAD_FLUSH_S);
    assert_eq!(flush_limit_s(Some("30")), 30);
    assert_eq!(flush_limit_s(Some("30 ")), 30);
    assert_eq!(flush_limit_s(Some("soon")), PRELOAD_FLUSH_S);
}

#[test]
fn parse_wait_budget_handles_opt_in_values() {
    assert_eq!(parse_wait_budget(None), None);
    assert_eq!(parse_wait_budget(Some("")), None);
    assert_eq!(parse_wait_budget(Some("0")), None);
    assert_eq!(parse_wait_budget(Some(" 0 ")), None);
    assert_eq!(parse_wait_budget(Some("-5")), None);
    assert_eq!(parse_wait_budget(Some("invalid")), None);
    assert_eq!(parse_wait_budget(Some("8")), Some(Duration::from_millis(8)));
    assert_eq!(parse_wait_budget(Some(" 12 ")), Some(Duration::from_millis(12)));
}

fn test_shader(stage: &'static str, hash: &str) -> Arc<Shader> {
    Arc::new(Shader {
        stage,
        hash: hash.to_owned(),
        container: Default::default(),
        translated: OnceLock::new(),
        quad: OnceLock::new(),
        dual_src: OnceLock::new(),
        quad_dual_src: OnceLock::new(),
        under: crate::pipeline::interface::tests::on_records(stage, &hash),
    })
}

fn test_gfx(vs: &Arc<Shader>, ps: Option<&Arc<Shader>>, num_rts: u32, topology: u32) -> Arc<Pending> {
    let mut shaders = vec![vs.clone()];
    if let Some(p) = ps {
        shaders.push(p.clone());
    }
    let mut g = GraphicsState::default();
    g.targets.num_render_targets = num_rts;
    g.topology = topology;
    Arc::new(crate::pipeline::interface::tests::pending(shaders, Some(Box::new(g))))
}

#[test]
fn order_listed_for_warm_partitions_and_preserves_all_jobs() {
    let vs1 = test_shader("vertex", "vs_01");
    let vs2 = test_shader("vertex", "vs_02");
    let ps1 = test_shader("pixel", "ps_01");
    let ps2 = test_shader("pixel", "ps_02");
    let cs1 = test_shader("compute", "cs_01");

    let g1 = test_gfx(&vs1, Some(&ps1), 1, 3);
    let g1_dup = test_gfx(&vs1, Some(&ps1), 2, 3);
    let g1_quad = Arc::new(Pending::quad_of(&g1));
    let g1_dup_quad = Arc::new(Pending::quad_of(&g1_dup));
    let g2 = test_gfx(&vs2, Some(&ps2), 1, 3);
    let g3_cross_dup = test_gfx(&vs1, Some(&ps2), 1, 3);
    let rect1 = test_gfx(&vs1, Some(&ps1), 1, 19);
    let rect2 = test_gfx(&vs1, Some(&ps2), 1, 19);
    let c1 = Arc::new(crate::pipeline::interface::tests::pending(vec![cs1.clone()], None));
    let c1_dup = Arc::new(crate::pipeline::interface::tests::pending(vec![cs1], None));

    let input = vec![
        g1.clone(),
        g1_dup.clone(),
        g1_quad.clone(),
        g1_dup_quad.clone(),
        g2.clone(),
        g3_cross_dup.clone(),
        rect1.clone(),
        rect2.clone(),
        c1.clone(),
        c1_dup.clone(),
    ];
    assert_eq!(c1.key(), c1_dup.key());
    let expected_keys: BTreeSet<String> = input.iter().map(|p| p.key().to_owned()).collect();
    assert_eq!(expected_keys.len(), 9, "c1 and c1_dup share one key");

    let (ListedWork { blocking: ordered, deferred }, unique_len) = order_listed_for_warm(input);
    assert!(deferred.is_empty());
    assert_eq!(ordered.len(), 9, "the catalog plan keeps every unique key once");
    let actual_keys: BTreeSet<String> = ordered.iter().map(|p| p.key().to_owned()).collect();
    assert_eq!(actual_keys, expected_keys);

    assert_eq!(unique_len, 6);
    let pos = |p: &Arc<Pending>| ordered.iter().position(|x| Arc::ptr_eq(x, p)).unwrap();
    let gfx_unique_max = [pos(&g1), pos(&g1_quad), pos(&g2), pos(&g3_cross_dup), pos(&rect1)]
        .into_iter()
        .max()
        .unwrap();
    let gfx_dup_min = [pos(&g1_dup), pos(&g1_dup_quad), pos(&rect2)].into_iter().min().unwrap();
    let gfx_dup_max = [pos(&g1_dup), pos(&g1_dup_quad), pos(&rect2)].into_iter().max().unwrap();
    assert!(gfx_unique_max < gfx_dup_min);
    assert!(gfx_dup_max < pos(&c1));
    assert!(!ordered.iter().any(|x| Arc::ptr_eq(x, &c1_dup)), "the listing's first job of a key is the one queued");
}

#[test]
fn only_unique_graphics_jobs_are_stage_jobs() {
    let [vs1, vs2] = [test_shader("vertex", "vs_s1"), test_shader("vertex", "vs_s2")];
    let [ps1, ps2] = [test_shader("pixel", "ps_s1"), test_shader("pixel", "ps_s2")];
    let cs = test_shader("compute", "cs_s1");
    let g1 = test_gfx(&vs1, Some(&ps1), 1, 3);
    let g1_dup = test_gfx(&vs1, Some(&ps1), 2, 3);
    let g2 = test_gfx(&vs2, Some(&ps2), 1, 3);
    let c1 = Arc::new(crate::pipeline::interface::tests::pending(vec![cs.clone()], None));
    let c1_dup = Arc::new(crate::pipeline::interface::tests::pending(vec![cs], None));
    let (ordered, _) = order_listed_with_hot(vec![g1.clone(), g1_dup.clone(), g2.clone(), c1.clone(), c1_dup.clone()], &HashSet::new());
    assert_eq!(ordered.len(), 5);
    let stage = |p: &Arc<Pending>| p.stage_job.load(Ordering::Relaxed);
    assert!(stage(&g1) && stage(&g2));
    assert!(!stage(&g1_dup));
    assert!(!stage(&c1) && !stage(&c1_dup));
}

fn prewarm_count(code: &Mutex<Option<PrewarmCode>>, s: &Arc<Shader>) -> Option<u32> {
    with_code_in(code, |c| c.refs.get(&(Arc::as_ptr(s) as usize)).map(|(n, _)| *n))
}

#[test]
fn prewarm_code_keeps_a_shared_shader_until_its_last_job_gives_it_back() {
    let vs = test_shader("vertex", "vs_p1");
    let [ps1, ps2] = [test_shader("pixel", "ps_p1"), test_shader("pixel", "ps_p2")];
    let ptr = |s: &Arc<Shader>| Arc::as_ptr(s) as usize;
    let mut code = PrewarmCode::default();
    let a = [vs.clone(), ps1.clone()];
    let b = [vs.clone(), ps2.clone()];
    code.add_refs(&a);
    code.add_refs(&b);
    assert!(code.keeps(ptr(&vs), 0, 100));
    let gone = code.dec_refs(&a);
    assert_eq!(gone.len(), 1);
    assert!(Arc::ptr_eq(&gone[0], &ps1));
    assert!(code.keeps(ptr(&vs), 0, 100), "still referenced by the second job");
    assert!(!code.keeps(ptr(&ps1), 0, 100));
    let gone = code.dec_refs(&b);
    assert_eq!(gone.len(), 2);
    assert!(!code.keeps(ptr(&vs), 0, 100));
    assert!(code.refs.is_empty());
    assert!(code.dec_refs(&b).is_empty(), "nothing left to give back");
}

#[test]
fn prewarm_code_budget_refuses_at_its_limit_and_tracks_the_peak() {
    let vs = test_shader("vertex", "vs_b1");
    let ptr = Arc::as_ptr(&vs) as usize;
    let mut code = PrewarmCode::default();
    assert!(!code.keeps(ptr, 10, 100), "not pinned: not kept, not refused");
    assert_eq!((code.peak, code.refused), (0, 0));
    code.add_refs(std::slice::from_ref(&vs));
    assert!(code.keeps(ptr, 99, 100));
    assert!(!code.keeps(ptr, 100, 100));
    assert!(!code.keeps(ptr, 150, 100));
    assert!(code.keeps(ptr, 20, 100));
    assert_eq!((code.peak, code.refused), (150, 2));
    assert_eq!(code.take_all().len(), 1);
    assert!(code.refs.is_empty());
}

#[test]
fn prewarm_code_budget_reads_megabytes_and_zero_disables() {
    assert_eq!(parse_prewarm_code_budget(None), PREWARM_CODE_BUDGET_DEFAULT_MB << 20);
    assert_eq!(parse_prewarm_code_budget(Some("garbage")), PREWARM_CODE_BUDGET_DEFAULT_MB << 20);
    assert_eq!(parse_prewarm_code_budget(Some(" 256 ")), 256 << 20);
    assert_eq!(parse_prewarm_code_budget(Some("0")), 0);
    assert_eq!(parse_prewarm_code_budget(Some("18446744073709551615")), 1 << 40);
}

#[test]
fn code_refs_give_back_once_and_release_drains_the_rest() {
    let vs = test_shader("vertex", "vs_r1");
    let [ps1, ps2] = [test_shader("pixel", "ps_r1"), test_shader("pixel", "ps_r2")];
    let j1 = test_gfx(&vs, Some(&ps1), 1, 3);
    let j2 = test_gfx(&vs, Some(&ps2), 1, 3);
    let code = Mutex::new(None);
    let refs = |job| CodeRefs { job, code: &code };
    for j in [&j1, &j2] {
        j.code_refs.store(true, Ordering::Release);
        with_code_in(&code, |c| c.add_refs(&j.shaders));
    }
    assert_eq!(prewarm_count(&code, &vs), Some(2));
    drop(refs(&j1));
    drop(refs(&j1));
    assert_eq!(prewarm_count(&code, &vs), Some(1), "a second end of the same making gives nothing back");
    assert_eq!(prewarm_count(&code, &ps1), None);
    assert_eq!(prewarm_count(&code, &ps2), Some(1));
    release_code_in(&code);
    assert_eq!(prewarm_count(&code, &vs), None);
    assert_eq!(prewarm_count(&code, &ps2), None);
    drop(refs(&j2));
    assert!(!j2.code_refs.load(Ordering::Acquire));
    assert_eq!(prewarm_count(&code, &vs), None, "given back after the release: no underflow, nothing re-added");
}

#[test]
fn graphics_prewarm_step_covers_every_residency_and_verdict() {
    use super::super::blobs::WarmCheck;
    use GraphicsPrewarmStep::*;
    let verdicts = [None, Some(WarmCheck::Trusted), Some(WarmCheck::Verified), Some(WarmCheck::Compile)];
    for v in verdicts {
        assert_eq!(graphics_prewarm_step(true, v), FastPath, "{v:?}");
    }
    assert_eq!(graphics_prewarm_step(false, Some(WarmCheck::Trusted)), Probe);
    assert_eq!(graphics_prewarm_step(false, Some(WarmCheck::Verified)), Probe);
    assert_eq!(graphics_prewarm_step(false, Some(WarmCheck::Compile)), Compile);
    assert_eq!(graphics_prewarm_step(false, None), Compile);
}

#[test]
fn order_listed_with_hot_puts_drawn_graphics_before_other_graphics_and_compute() {
    let [vs1, vs2, vs3] = ["vs_h1", "vs_h2", "vs_h3"].map(|h| test_shader("vertex", h));
    let [ps1, ps2, ps3] = ["ps_h1", "ps_h2", "ps_h3"].map(|h| test_shader("pixel", h));
    let cold1 = test_gfx(&vs1, Some(&ps1), 1, 3);
    let cold2 = test_gfx(&vs2, Some(&ps2), 1, 3);
    let hot = test_gfx(&vs3, Some(&ps3), 1, 3);
    let hot_dup = test_gfx(&vs3, Some(&ps3), 2, 3);
    let compute = Arc::new(crate::pipeline::interface::tests::pending(vec![test_shader("compute", "cs_h1")], None));
    let drawn: HashSet<String> = [hot.key().to_owned(), hot_dup.key().to_owned()].into();

    let input = vec![cold1.clone(), cold2.clone(), compute.clone(), hot.clone(), hot_dup.clone()];
    let (ordered, _) = order_listed_with_hot(input, &drawn);
    assert_eq!(ordered.len(), 5);
    let pos = |p: &Arc<Pending>| ordered.iter().position(|x| Arc::ptr_eq(x, p)).unwrap();
    assert!(pos(&hot).max(pos(&hot_dup)) < pos(&cold1).min(pos(&cold2)));
    assert!(pos(&cold1).max(pos(&cold2)) < pos(&compute));
    assert!(pos(&hot) < pos(&hot_dup));
}

#[test]
fn order_listed_with_hot_is_the_plain_order_when_nothing_was_drawn() {
    let [vs1, vs2] = [test_shader("vertex", "vs_n1"), test_shader("vertex", "vs_n2")];
    let [ps1, ps2] = [test_shader("pixel", "ps_n1"), test_shader("pixel", "ps_n2")];
    let jobs = vec![test_gfx(&vs1, Some(&ps1), 1, 3), test_gfx(&vs2, Some(&ps2), 1, 3)];
    let (ordered, unique_len) = order_listed_with_hot(jobs.clone(), &HashSet::new());
    assert_eq!(unique_len, 2);
    assert!(ordered.iter().zip(&jobs).all(|(a, b)| Arc::ptr_eq(a, b)));
}

#[test]
fn order_listed_for_warm_interleaves_to_avoid_adjacent_shader_convoys() {
    let vs1 = test_shader("vertex", "vs_a");
    let vs2 = test_shader("vertex", "vs_b");
    let vs3 = test_shader("vertex", "vs_c");
    let vs4 = test_shader("vertex", "vs_d");
    let ps1 = test_shader("pixel", "ps_1");
    let ps2 = test_shader("pixel", "ps_2");
    let ps3 = test_shader("pixel", "ps_3");
    let ps4 = test_shader("pixel", "ps_4");
    let ps5 = test_shader("pixel", "ps_5");
    let ps6 = test_shader("pixel", "ps_6");

    let input = vec![
        test_gfx(&vs1, Some(&ps1), 1, 3),
        test_gfx(&vs1, Some(&ps2), 1, 3),
        test_gfx(&vs1, Some(&ps3), 1, 3),
        test_gfx(&vs2, Some(&ps1), 1, 3),
        test_gfx(&vs2, Some(&ps4), 1, 3),
        test_gfx(&vs3, Some(&ps5), 1, 3),
        test_gfx(&vs4, Some(&ps6), 1, 3),
    ];
    let (ListedWork { blocking: ordered, .. }, unique_len) = order_listed_for_warm(input);
    assert_eq!(unique_len, 7);

    for pair in ordered.windows(2) {
        assert_ne!(pair[0].shaders[0].hash.as_str(), pair[1].shaders[0].hash.as_str());
        assert_ne!(
            pair[0].shaders.get(1).map(|s| s.hash.as_str()),
            pair[1].shaders.get(1).map(|s| s.hash.as_str()),
        );
    }
}

#[test]
fn default_workers_are_capped_by_memory_and_never_exceed_the_processors_share() {
    // 12 threads: 9 by the processors, 8 with 32 GiB (reported as 31).
    assert_eq!(default_workers_for(12, Some(31)), 9);
    assert_eq!(default_workers_for(12, Some(32)), 9);
    assert_eq!(default_workers_for(24, Some(31)), 12);
    assert_eq!(default_workers_for(12, Some(15)), 4);
    assert_eq!(default_workers_for(12, Some(23)), 6);
    assert_eq!(default_workers_for(12, Some(63)), 9);
    assert_eq!(default_workers_for(12, None), 8);
    // A large PC keeps what it had without the cap.
    assert_eq!(default_workers_for(32, Some(63)), 16);
    assert_eq!(default_workers_for(32, Some(127)), 24);
    assert_eq!(default_workers_for(64, Some(255)), 24);
    // Never fewer than 2, and memory never raises the count.
    assert_eq!(default_workers_for(1, Some(7)), 2);
    assert_eq!(default_workers_for(4, Some(127)), 3);
}

fn pending(stage: &'static str, name: &str) -> Arc<Pending> {
    let shader = Arc::new(Shader {
        stage,
        hash: name.to_owned(),
        container: Default::default(),
        translated: OnceLock::new(),
        quad: OnceLock::new(),
        dual_src: OnceLock::new(),
        quad_dual_src: OnceLock::new(),
        under: crate::pipeline::interface::tests::on_records(stage, &name),
    });
    Arc::new(crate::pipeline::interface::tests::pending(vec![shader], None))
}

#[test]
fn dispatched_compute_key_is_recorded_without_bounded_gpl_binary_startup() {
    let dir = std::env::temp_dir().join(format!("vesuvite-compute-census-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    crate::pipeline::blobs::use_pipeline_cache(dir);
    assert!(bounded_gpl_binary_active().is_none());
    let compute = pending("compute", "census-compute");
    let graphics = pending("vertex", "census-vertex");
    assert!(compute.computes() && !graphics.computes());
    for p in [&compute, &graphics] {
        residency::note_first_ask(p);
    }
    assert!(matches!(crate::pipeline::created::save(), Some(Ok(_))));
    let drawn = crate::pipeline::created::drawn();
    assert!(drawn.contains(&compute.key), "dispatched compute key missing from the drawn census");
    assert!(drawn.contains(&graphics.key));
}

fn drained(queue: &mut Queue) -> Vec<String> {
    std::iter::from_fn(|| queue.pop()).map(|p| p.shaders[0].hash.clone()).collect()
}

#[cfg(target_os = "linux")]
#[test]
fn live_workers_compile_deferred_stages_and_claim_cold_graphics() {
    use crate::pipeline::host::sidecar::test_containers;
    use crate::pipeline::prepare::tests::{PersistedBinaryStore, StatefulHostBackend};

    // Isolate the process-wide backend and persistent pipeline pool from other tests.
    if std::env::var_os("VSV_TEST_LIVE_PREWARM").is_none() {
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "pipeline::make::tests::live_workers_compile_deferred_stages_and_claim_cold_graphics",
                "--nocapture",
            ])
            .env("VSV_TEST_LIVE_PREWARM", "1")
            .env("VSV_PRELOAD_THREADS", "4")
            .env("VSV_NO_HOLD", "0")
            .env("VSV_SHADER_REPLACE", "0")
            .env_remove("VSV_PRELOAD")
            .env("VSV_PRELOAD_PIPELINES", "0")
            .output().unwrap();
        assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
        assert!(String::from_utf8_lossy(&output.stdout).contains("live prewarm verified"));
        return;
    }

    let (tx, rx) = std::sync::mpsc::channel();
    let release = Arc::new((Mutex::new(false), Condvar::new()));
    let gate = release.clone();
    let mut backend = StatefulHostBackend::new(Arc::new(PersistedBinaryStore::default()), true);
    backend.on_compile = Some(Box::new(move |kind| {
        tx.send((kind, std::thread::current().name().unwrap().to_owned())).unwrap();
        let (lock, event) = &*gate;
        let (_held, timeout) = event.wait_timeout_while(lock.lock().unwrap(), Duration::from_secs(10), |open| !*open).unwrap();
        assert!(!timeout.timed_out());
    }));
    crate::backend::install_backend(Box::new(backend));
    assert!(crate::host::host().is_some());
    assert_eq!(GplPrewarmScope::current(), GplPrewarmScope::BoundedStartup);
    let cs = crate::pipeline::shader("compute", &test_containers::minimal_cs_container());
    let vs = crate::pipeline::shader("vertex", &test_containers::minimal_vs_container());
    let ps = crate::pipeline::shader("pixel", &test_containers::minimal_ps_dual_target_container());
    let compute = Arc::new(crate::pipeline::interface::tests::pending(vec![cs], None));
    let gfx = test_gfx(&vs, Some(&ps), 1, 3);
    HOLD.store(true, Ordering::Release);
    let catalog = vec![compute.clone(), gfx.clone(), gfx.clone()];
    let batch = |jobs| ListedBatch { jobs, listed: 2, variants: 0, without_shader: 0 };
    let phase = std::rc::Rc::new(std::cell::Cell::new("listing"));
    progress::queue_listed(batch(vec![compute.clone()]), Instant::now(), || {
        assert_eq!(phase.replace("released"), "listing");
        assert_eq!((BOOT.left(), waiting()), (0, 0));
        assert!(!try_close_hold(), "the hold must not close before enumeration completes");
        assert!(HOLD.load(Ordering::Acquire));
    });
    assert_eq!(phase.get(), "released");
    assert!(ledger_summary().enumeration_complete);
    assert!(try_close_hold());
    assert!(!HOLD.load(Ordering::Acquire));
    HOLD.store(true, Ordering::Release);
    progress::queue_listed(batch(vec![gfx.clone(), gfx.clone()]), Instant::now(), || {});
    let mut seen = HashSet::new();
    let mut workers = HashSet::new();
    for _ in 0..3 {
        let (kind, worker) = rx.recv_timeout(Duration::from_secs(5)).unwrap();
        assert!(worker.starts_with("vesuvite-pipelines-"), "{worker}");
        seen.insert(kind);
        workers.insert(worker);
    }
    assert_eq!(seen, HashSet::from(["compute", "pre-rast", "frag"]));
    assert_eq!(workers.len(), 3);
    assert_eq!((BOOT.left(), waiting()), (0, 0));
    let (warm, _) = order_listed_for_warm(catalog);
    assert!(warm.blocking.is_empty());
    let caps = crate::backend::require_backend().capabilities();
    *release.0.lock().unwrap() = true;
    release.1.notify_all();
    let deadline = Instant::now() + Duration::from_secs(5);
    while !deferred_stage_jobs(&warm.deferred, &caps, &HostStagePrecompileOps).is_empty() {
        assert!(Instant::now() < deadline, "deferred stage jobs did not seal after workers were released");
        std::thread::sleep(Duration::from_millis(5));
    }

    for (i, watchdog) in [false, true].into_iter().enumerate() {
        let cold = test_gfx(&vs, None, i as u32 + 1, 3);
        assert!(record_first_ask_in(&QUEUE, &cold, 1));
        if watchdog {
            wait_for(&cold, 1);
        } else {
            wait(&cold, 1);
            until_made(&cold, Duration::from_secs(5));
        }
        assert_eq!(cold.maker.load(Ordering::Acquire), MAKER_WORKER);
        assert!(cold.made.get().is_some_and(Option::is_some));
    }
    let (kind, worker) = rx.recv_timeout(Duration::from_secs(5)).unwrap();
    assert_eq!(kind, "graphics");
    assert!(worker.starts_with("vesuvite-pipelines-"));
    println!("live prewarm verified");
}

#[cfg(target_os = "linux")]
#[test]
fn linux_workers_reserve_normal_priority_for_title_waiters_in_play() {
    let _counters = global_counters();
    for holding in [true, false] {
        for index in 0..4 {
            let queue = Mutex::new(Queue::new());
            let available = Condvar::new();
            let foreground = AtomicU64::new(1);
            let busy = AtomicUsize::new(0);
            let waiting = pending("vertex", "waiting");
            let hot = pending("compute", "hot");
            let _waiter = TitleWaiting::enter(&waiting);
            let (tx, rx) = std::sync::mpsc::channel();
            let eligible = holding || index == 0;
            let (work, background, role, before, after) = std::thread::scope(|scope| {
                let worker = scope.spawn(|| {
                    let mut schedule = WorkerSchedule::new(index, 4);
                    let nice = || unsafe { libc::getpriority(libc::PRIO_PROCESS, 0) };
                    let before = nice();
                    let (work, background) = next_work_for_worker_in(
                        &queue, &available, &mut schedule, || holding, &foreground, &busy,
                        |_| {
                            tx.send(()).unwrap();
                            true
                        },
                        |_| {},
                    ).unwrap();
                    schedule.apply(!background);
                    (work, background, schedule.role(), before, nice())
                });
                rx.recv_timeout(Duration::from_secs(5)).unwrap();
                let mut q = queue.lock().unwrap();
                let idle = q.idle_workers(holding);
                let idle_after_hold = q.idle_workers(false);
                q.push(&waiting, REQUESTED);
                q.push(&hot, HOT);
                wake_makers(&available);
                drop(q);
                let result = worker.join().unwrap();
                assert_eq!(idle, usize::from(eligible));
                assert_eq!(idle_after_hold, usize::from(index == 0));
                result
            });
            let WorkerPop::Pipeline(p, ClaimAccounting::Normal) = work else { panic!("wrong job") };
            assert_eq!(background, !eligible);
            assert!(Arc::ptr_eq(&p, if eligible { &waiting } else { &hot }));
            if eligible {
                assert_ne!(role, WorkerRole::Background);
                assert_eq!(after, before);
            } else {
                assert_eq!(role, WorkerRole::Background);
                assert_eq!(after, 5);
                assert!(Arc::ptr_eq(&queue.lock().unwrap().pop_requested().unwrap(), &waiting));
            }
            BOOT.leave(&hot);
        }
    }
}

#[cfg(target_os = "linux")]
#[test]
fn linux_background_claim_leaves_a_waiter_for_promotion_when_hold_closes() {
    let _counters = global_counters();
    let mut q = Queue::new();
    for index in [1, 2, 65] {
        *q.idle_count_for(index) += 1;
    }
    assert_eq!(q.idle_workers(true), 3);
    assert_eq!(q.idle_workers(false), 0);
    let waiting = pending("vertex", "promoting");
    let hot = pending("vertex", "other");
    q.push(&waiting, HOT);
    q.push(&hot, HOT);
    let _waiter = TitleWaiting::enter(&waiting);
    assert!(Arc::ptr_eq(&q.pop_background().unwrap(), &hot));
    assert_eq!(q.push(&waiting, REQUESTED), Some(false));
    assert!(q.pop_requested_for(false).is_none());
    assert!(Arc::ptr_eq(&q.pop_requested().unwrap(), &waiting));
    BOOT.leave(&hot);
    BOOT.leave(&waiting);
}

#[test]
fn worker_reserves_foreground_capacity_and_prioritizes_waiters_in_hold_and_play() {
    let _counters = global_counters();
    let cs = pending("compute", "deferred");
    for holding in [true, false] {
        for steady in [1, 4] {
            let index = steady - 1;
            let queue = Mutex::new(Queue::new());
            let available = Condvar::new();
            let busy = AtomicUsize::new(0);
            let foreground = AtomicU64::new(1);
            let asked = pending("vertex", "asked");
            let waiting = pending("vertex", "waiting");
            let blocking = pending("vertex", "blocking");
            let waiter = TitleWaiting::enter(&waiting);
            {
                let mut q = queue.lock().unwrap();
                q.defer_stages(&[Arc::new(Pending::stage_compute(&cs, [1; 32]))]);
                q.push(&blocking, HOT);
                q.push(&asked, REQUESTED);
                q.push(&waiting, REQUESTED);
            }
            for (expected, background) in [(&waiting, false), (&asked, false), (&blocking, true)] {
                let mut schedule = WorkerSchedule::new(if background { index } else { 0 }, steady);
                let (work, bg) = next_work_for_worker_in(
                    &queue, &available, &mut schedule, || holding, &foreground, &busy, |_| true, |_| {},
                ).unwrap();
                let WorkerPop::Pipeline(p, ClaimAccounting::Normal) = work else { panic!("wrong priority") };
                assert!(Arc::ptr_eq(&p, expected));
                assert_eq!(bg, background);
            }
            drop(waiter);
            BOOT.leave(&blocking);

            let cap: usize = match (steady, holding) {
                (1, _) => 0,
                (_, true) => 3,
                (_, false) => 1,
            };
            for (worker, active, waiting, admitted) in [
                (0, 0, 0, false),
                (index, 0, 1, false),
                (index, cap, 0, false),
                (index, cap.saturating_sub(1), 0, cap > 0),
            ] {
                let queue = Mutex::new(Queue::new());
                let deferred = Arc::new(Pending::stage_compute(&cs, [2; 32]));
                queue.lock().unwrap().defer_stages(&[deferred.clone()]);
                foreground.store(waiting, Ordering::Release);
                busy.store(active, Ordering::Release);
                let (tx, rx) = std::sync::mpsc::channel();
                let (work, bg) = std::thread::scope(|scope| {
                    let worker = scope.spawn(|| next_work_for_worker_in(
                        &queue, &available, &mut WorkerSchedule::new(worker, steady),
                        || holding, &foreground, &busy,
                        |_| {
                            tx.send(()).unwrap();
                            true
                        },
                        |_| {},
                    ));
                    rx.recv_timeout(Duration::from_secs(5)).unwrap();
                    // The queue lock serializes this wake with the worker's park or claim.
                    let mut q = queue.lock().unwrap();
                    q.push(&pending("vertex", "wake"), REQUESTED);
                    available.notify_one();
                    drop(q);
                    worker.join().unwrap().unwrap()
                });
                let WorkerPop::Pipeline(p, accounting) = work else { panic!("unexpected quad") };
                assert_eq!(bg, admitted);
                assert_eq!(Arc::ptr_eq(&p, &deferred), admitted);
                assert_eq!(accounting == ClaimAccounting::DeferredStage, admitted);
                assert_eq!(busy.load(Ordering::Acquire), active + usize::from(admitted));
            }
        }
    }
}

#[test]
fn graphics_claim_reserves_each_idle_worker_for_one_waiter_and_keeps_budgeted_work_async() {
    let _counters = global_counters();
    let queue = Mutex::new(Queue::new());
    let available = Condvar::new();
    let a = pending("vertex", "idle");
    let b = pending("vertex", "saturated");
    let c = pending("vertex", "budgeted");
    let _a = TitleWaiting::enter(&a);
    let _b = TitleWaiting::enter(&b);
    let _c = TitleWaiting::enter(&c);
    *queue.lock().unwrap().idle_count_for(0) = 1;
    assert_eq!(start_or_claim_in(&queue, &available, &a, ClaimPolicy::PreferIdle), Started::Worker);
    assert_eq!(start_or_claim_in(&queue, &available, &b, ClaimPolicy::PreferIdle), Started::Inline);
    assert_eq!(b.maker.load(Ordering::Acquire), MAKER_TITLE);
    *queue.lock().unwrap().idle_count_for(0) = 0;
    assert_eq!(start_or_claim_in(&queue, &available, &c, ClaimPolicy::Worker), Started::Worker);
    assert_eq!(start_or_claim_in(&queue, &available, &c, ClaimPolicy::PreferIdle), Started::Inline);
    assert_eq!(queue.lock().unwrap().requested.len(), 1);
    give_back_normal(3);
}

#[test]
fn queue_makes_asked_first_then_compute_then_graphics() {
    let mut queue = Queue::new();
    let [v1, c1, v2, c2] =
        [pending("vertex", "v1"), pending("compute", "c1"), pending("vertex", "v2"), pending("compute", "c2")];
    for p in [&v1, &c1, &v2, &c2] {
        assert_eq!(queue.push(p, QUEUED), Some(true));
    }
    // Queued again changes nothing; asked for, it goes ahead of all.
    assert_eq!(queue.push(&v1, QUEUED), None);
    assert_eq!(queue.push(&v2, REQUESTED), Some(false));
    assert_eq!(drained(&mut queue), ["v2", "c1", "c2", "v1"]);
    assert_eq!(v1.queue_state.load(Ordering::Relaxed), MAKING);
}

#[test]
fn queue_makes_hot_before_compute_and_queued_and_asked_before_hot() {
    let mut queue = Queue::new();
    let [v1, c1, h1, h2, r] = [
        pending("vertex", "v1"),
        pending("compute", "c1"),
        pending("vertex", "h1"),
        pending("vertex", "h2"),
        pending("vertex", "r"),
    ];
    for p in [&v1, &c1] {
        assert_eq!(queue.push(p, QUEUED), Some(true));
    }
    for p in [&h1, &h2] {
        assert_eq!(queue.push(p, HOT), Some(true));
    }
    assert_eq!(queue.push(&r, REQUESTED), Some(true));
    assert_eq!(queue.push(&h1, HOT), None);
    assert_eq!(drained(&mut queue), ["r", "h1", "h2", "c1", "v1"]);
    assert_eq!(h1.queue_state.load(Ordering::Relaxed), MAKING);
}

#[test]
fn queue_raises_a_queued_pipeline_to_hot_once_and_passes_over_its_stale_entry() {
    let mut queue = Queue::new();
    let [v1, v2] = [pending("vertex", "v1"), pending("vertex", "v2")];
    queue.push(&v1, QUEUED);
    queue.push(&v2, QUEUED);
    assert_eq!(queue.push(&v2, HOT), Some(false));
    assert_eq!(queue.push(&v2, QUEUED), None);
    assert_eq!(queue.pop_background().map(|p| p.shaders[0].hash.clone()).as_deref(), Some("v2"));
    assert_eq!(drained(&mut queue), ["v1"]);
}

#[test]
fn queue_passes_over_a_hot_pipeline_a_title_thread_claimed() {
    let mut queue = Queue::new();
    let [a, b] = [pending("vertex", "a"), pending("vertex", "b")];
    queue.push(&a, HOT);
    queue.push(&b, HOT);
    a.queue_state.store(MAKING, Ordering::Relaxed);
    assert_eq!(drained(&mut queue), ["b"]);
}

#[test]
fn queue_passes_over_one_a_title_thread_claimed() {
    let mut queue = Queue::new();
    let [a, b] = [pending("compute", "a"), pending("compute", "b")];
    queue.push(&a, QUEUED);
    queue.push(&b, QUEUED);
    a.queue_state.store(MAKING, Ordering::Relaxed);
    assert_eq!(drained(&mut queue), ["b"]);
}

#[test]
fn hold_priority_switch_parses() {
    assert!(parse_raise_in_hold(Some("normal")));
    assert!(parse_raise_in_hold(Some(" 1 ")));
    assert_eq!(parse_raise_in_hold(Some("other")), RAISE_IN_HOLD_DEFAULT);
    assert!(!parse_raise_in_hold(Some("Below")));
    assert_eq!(parse_raise_in_hold(None), RAISE_IN_HOLD_DEFAULT);
}

#[test]
fn the_hold_has_a_worker_for_each_processor_within_the_memory_and_the_extra_leave_after() {
    assert_eq!(hold_workers_for(12, Some(31)), 12);
    assert_eq!(hold_workers_for(12, Some(15)), 4);
    assert_eq!(hold_workers_for(12, Some(23)), 6);
    assert_eq!(hold_workers_for(16, Some(31)), 12);
    assert_eq!(hold_workers_for(32, Some(63)), 16);
    assert_eq!(hold_workers_for(64, Some(255)), 24);
    assert_eq!(hold_workers_for(1, None), 2);
    for (logical, ram) in [(1, None), (4, Some(7)), (12, Some(31)), (32, Some(127)), (128, Some(15))] {
        assert!(hold_workers_for(logical, ram) >= default_workers_for(logical, ram), "{logical} {ram:?}");
    }
    // Workers 0..9 stay; 9..12 leave once the hold is over, not before.
    assert!(!leaves(8, 9, false));
    assert!(!leaves(9, 9, true));
    assert!(leaves(9, 9, false));
    assert!(leaves(11, 9, false));
}

#[test]
fn a_preload_run_leaves_when_the_writer_has_none_queued_or_at_its_limit() {
    let s = Duration::from_secs;
    assert!(!flushed(5, s(0), s(120)));
    assert!(!flushed(5, s(119), s(120)));
    assert!(flushed(5, s(120), s(120)));
    // Not in its first second: the last blobs may not be queued yet.
    assert!(!flushed(0, Duration::from_millis(500), s(120)));
    assert!(flushed(0, s(1), s(120)));
    assert!(flushed(0, s(0), s(0)));
}

#[test]
fn a_wait_is_said_only_when_long_and_in_play() {
    assert!(long_in_play(LONG_WAIT, false));
    assert!(long_in_play(Duration::from_secs(5), false));
    assert!(!long_in_play(LONG_WAIT - Duration::from_millis(1), false));
    assert!(!long_in_play(Duration::from_secs(5), true));
}

#[test]
fn workers_are_raised_only_while_the_title_is_held_and_only_if_asked() {
    assert!(raised_now(true, true));
    assert!(!raised_now(false, true));
    assert!(!raised_now(true, false));
    assert!(!raised_now(false, false));
}

#[test]
fn drawn_pipeline_residency_defaults_on_with_opt_out_and_commit_guard() {
    assert!(parse_keep_drawn_pipelines(None));
    assert!(parse_keep_drawn_pipelines(Some("")));
    assert!(parse_keep_drawn_pipelines(Some("1")));
    assert!(parse_keep_drawn_pipelines(Some("on")));
    assert!(!parse_keep_drawn_pipelines(Some("0")));
    assert!(!parse_keep_drawn_pipelines(Some("off")));
    assert!(!parse_keep_drawn_pipelines(Some("FALSE")));
    assert!(!parse_keep_drawn_pipelines(Some(" no ")));

    assert!(drawn_commit_headroom_low(DRAWN_LOW_COMMIT_HEADROOM_BYTES - 1));
    assert!(!drawn_commit_headroom_low(DRAWN_LOW_COMMIT_HEADROOM_BYTES));
    assert!(!drawn_commit_headroom_low(16 << 30));
}

#[test]
fn quad_mask_variants_wait_like_any_pipeline_under_a_budget() {
    let b = Some(Duration::from_millis(8));
    for dropped_once in [false, true] {
        assert_eq!(budgeted_wait(false, dropped_once, None), BudgetedWait::DefaultPath);
        assert_eq!(budgeted_wait(true, dropped_once, None), BudgetedWait::DefaultPath);
        assert_eq!(budgeted_wait(true, dropped_once, b), BudgetedWait::DefaultPath);
    }
    assert_eq!(budgeted_wait(false, false, b), BudgetedWait::Wait(Duration::from_millis(8)));
    assert_eq!(budgeted_wait(false, true, b), BudgetedWait::DefaultPath);
}

#[test]
fn quad_mask_variants_stay_resident_only_while_commit_headroom_holds() {
    assert!(keeps_quad_variant(true, false));
    // Low Windows commit headroom pauses their retention, as the drawn pipelines'.
    assert!(!keeps_quad_variant(true, true));
    assert!(!keeps_quad_variant(false, false));
    assert!(!keeps_quad_variant(false, true));
}

#[test]
fn blocked_time_counts_the_whole_wait_past_the_frame_budget() {
    // A title thread making a pipeline itself counts full compile time past `left` without clamping.
    static SPENT: Mutex<(u64, Duration)> = Mutex::new((u64::MAX, Duration::ZERO));
    let before = BLOCKED_US.load(Ordering::Relaxed);
    run_with_frame_budget(&SPENT, Duration::from_millis(2), 42, |left| {
        assert!(left <= Duration::from_millis(2));
        std::thread::sleep(Duration::from_millis(20));
    });
    let added = BLOCKED_US.load(Ordering::Relaxed).saturating_sub(before);
    assert!(added >= 10_000, "only {added} us of a >=20 ms wait counted");
}

fn made_pending(name: &str) -> Arc<Pending> {
    pending("vertex", name)
}

fn make_it(p: &Pending) {
    let _ = p.made.set(None);
    let (lock, done) = &DONE;
    let _held = lock.lock().unwrap_or_else(|e| e.into_inner());
    done.notify_all();
}

#[test]
fn a_wait_ends_when_the_pipeline_is_made_and_never_reaches_its_deadline() {
    let p = made_pending("wait_made");
    let maker = p.clone();
    let thread = std::thread::spawn(move || {
        std::thread::sleep(Duration::from_millis(20));
        make_it(&maker);
    });
    let mut warned = 0u32;
    let made = block_until_made(&p, Duration::from_secs(60), Duration::from_secs(30), |_| warned += 1);
    thread.join().unwrap();
    assert!(made);
    assert_eq!(warned, 0);
    assert!(block_until_made(&p, Duration::ZERO, Duration::ZERO, |_| panic!("made: nothing to say")));
}

#[test]
fn a_wait_past_its_deadline_says_itself_at_doubling_times_and_gives_up() {
    let p = made_pending("wait_deadline");
    let deadline = Duration::from_millis(400);
    let began = Instant::now();
    let mut said = Vec::new();
    let made = block_until_made(&p, deadline, Duration::from_millis(20), |s| said.push(s));
    assert!(!made);
    assert!(began.elapsed() >= deadline);
    assert!(said.len() >= 3, "{said:?}");
    for (i, at) in said.iter().enumerate() {
        assert!(*at >= Duration::from_millis(20) * 2u32.pow(i as u32), "{said:?}");
    }
    assert!(p.made.get().is_none());
}

#[test]
fn a_zero_deadline_gives_up_at_once() {
    let p = made_pending("wait_zero");
    assert!(!block_until_made(&p, Duration::ZERO, Duration::from_secs(1), |_| panic!("no time to say")));
}

#[test]
fn the_stuck_report_names_the_key_the_state_and_the_makers() {
    let p = made_pending("report");
    for (state, name) in [
        (NOT_QUEUED, "not_queued"),
        (QUEUED, "queued"),
        (HOT, "hot"),
        (REQUESTED, "requested"),
        (MAKING, "making"),
        (200, "unknown"),
    ] {
        assert_eq!(queue_state_name(state), name);
    }
    p.queue_state.store(MAKING, Ordering::Relaxed);
    p.asked.store(7, Ordering::Relaxed);
    let report = stuck_report(&p);
    for part in ["state=making", "asked_frame=7", "report", "waiting=", "workers=", "workers_making=", "foreground="] {
        assert!(report.contains(part), "{part}: {report}");
    }
}

#[test]
fn a_pipeline_given_up_on_is_remembered_by_its_key_only() {
    let given_up = made_pending("given_up_key");
    let other = made_pending("not_given_up_key");
    assert!(!gave_up_on(given_up.key()));
    let before = GAVE_UP[0].load(Ordering::Relaxed);
    give_up(&given_up, Duration::from_secs(121));
    assert!(gave_up_on(given_up.key()));
    assert!(!gave_up_on(other.key()));
    assert!(GAVE_UP[0].load(Ordering::Relaxed) > before);
}

#[test]
fn the_watchdog_is_fed_only_inside_a_blocking_scope_or_a_phase_wait() {
    assert!(!watchdog_due(0, false));
    assert!(watchdog_due(1, false));
    assert!(watchdog_due(0, true));
    let before = BLOCKING.load(Ordering::Relaxed);
    {
        let _scope = BlockingScope::enter();
        assert!(BLOCKING.load(Ordering::Relaxed) > before);
        assert!(watchdog_due(BLOCKING.load(Ordering::Relaxed), false));
    }
    assert_eq!(BLOCKING.load(Ordering::Relaxed), before);
}

#[test]
fn queued_pipelines_alone_never_feed_the_watchdog() {
    let _counters = global_counters();
    let queued = waiting();
    COUNTS.lock().unwrap_or_else(|e| e.into_inner()).waiting += 88_000;
    let due = watchdog_due(BLOCKING.load(Ordering::Relaxed), false);
    COUNTS.lock().unwrap_or_else(|e| e.into_inner()).waiting -= 88_000;
    assert_eq!(waiting(), queued);
    assert_eq!(due, BLOCKING.load(Ordering::Relaxed) != 0);
}

#[test]
fn a_graphics_pipeline_gets_its_quad_variant_queued_with_it_unless_commit_is_low() {
    let vs = Arc::new(Shader {
        stage: "vertex",
        hash: "eager_vs".to_owned(),
        container: Default::default(),
        translated: OnceLock::new(),
        quad: OnceLock::new(),
        dual_src: OnceLock::new(),
        quad_dual_src: OnceLock::new(),
        under: crate::pipeline::interface::tests::on_records("vertex", &"eager_vs"),
    });
    let base = Arc::new(crate::pipeline::interface::tests::pending(vec![vs], Some(Box::new(GraphicsState::default()))));
    assert!(eager_quad_variant(&base, false, false));
    assert!(!eager_quad_variant(&base, true, false));
    assert!(!eager_quad_variant(&base, false, true), "GPL+pbin disables speculative quad variants");
    assert!(!eager_quad_variant(&base, true, true));
    let quad = quad_variant(&base);
    assert!(!eager_quad_variant(&quad, false, false), "a variant has no variant");
    assert!(!eager_quad_variant(&pending("compute", "eager_cs"), false, false), "compute has none");
    assert!(!eager_quad_variant(&pending("vertex", "no_state"), false, false), "no graphics state");
    assert_eq!(quad.key(), quad_key(base.key()));
    assert!(quad.base.as_ref().is_some_and(|b| Arc::ptr_eq(b, &base)));
    assert!(Arc::ptr_eq(&quad, &quad_variant(&base)), "the title pipeline's own ask finds the same one");
}

#[test]
fn the_prewarm_yield_toggle_is_gone_and_yielding_depends_on_load_alone() {
    assert!(should_yield_background(false, 1, 4, 16));
    assert!(!should_yield_background(true, 1, 4, 16));
}

#[test]
fn only_background_pushes_made_while_held_join_the_boot_batch() {
    let batch = BootBatch::new();
    let [queued, hot, asked, after_hold] = ["boot_queued", "boot_hot", "boot_asked", "boot_after"].map(|n| pending("vertex", n));
    batch.join(&queued, QUEUED, true);
    batch.join(&hot, HOT, true);
    batch.join(&asked, REQUESTED, true);
    batch.join(&after_hold, QUEUED, false);
    assert_eq!(batch.left(), 2);
    batch.join(&queued, HOT, true);
    assert_eq!(batch.left(), 2, "raising a queued one counts it once");
    batch.leave(&queued);
    batch.leave(&queued);
    batch.leave(&asked);
    batch.leave(&after_hold);
    assert_eq!(batch.left(), 1);
    batch.leave(&hot);
    assert_eq!(batch.left(), 0);
}

#[test]
fn the_hold_ends_once_the_boot_batch_has_been_made_for_the_settle_time() {
    let t0 = Instant::now();
    let mut since = None;
    assert_eq!(hold_step(true, false, 0, &mut since, t0), HoldStep::Idle, "the list is not queued yet");
    assert_eq!(hold_step(true, true, 5, &mut since, t0), HoldStep::Idle);
    assert_eq!(hold_step(true, true, 0, &mut since, t0), HoldStep::EndsAt(t0 + HOLD_EMPTY));
    let near = t0 + HOLD_EMPTY - Duration::from_millis(1);
    assert_eq!(hold_step(true, true, 0, &mut since, near), HoldStep::EndsAt(t0 + HOLD_EMPTY));
    assert_eq!(hold_step(true, true, 1, &mut since, near), HoldStep::Idle, "one more joined: the settle starts over");
    assert_eq!(hold_step(true, true, 0, &mut since, near), HoldStep::EndsAt(near + HOLD_EMPTY));
    assert_eq!(hold_step(true, true, 0, &mut since, near + HOLD_EMPTY), HoldStep::End);
    assert_eq!(hold_step(false, true, 0, &mut since, near + HOLD_EMPTY), HoldStep::Idle, "ended once");
}

#[test]
fn pipelines_created_or_asked_after_the_hold_never_delay_its_end() {
    let batch = BootBatch::new();
    let boot = pending("vertex", "marker_boot");
    batch.join(&boot, QUEUED, true);
    let t0 = Instant::now();
    let mut since = None;
    assert_eq!(hold_step(true, true, batch.left(), &mut since, t0), HoldStep::Idle);
    batch.leave(&boot);
    assert_eq!(hold_step(true, true, batch.left(), &mut since, t0), HoldStep::EndsAt(t0 + HOLD_EMPTY));
    for n in 0..50 {
        let in_play = pending("vertex", &format!("marker_in_play_{n}"));
        batch.join(&in_play, REQUESTED, true);
        batch.join(&in_play, QUEUED, false);
    }
    assert_eq!(batch.left(), 0, "draws' asks and creations after the hold leave the count alone");
    assert_eq!(hold_step(true, true, batch.left(), &mut since, t0 + HOLD_EMPTY), HoldStep::End);
}

#[test]
fn a_made_pipeline_leaves_the_boot_batch_on_every_path() {
    let _counters = global_counters();
    let p = pending("vertex", "boot_leaves_in_make");
    BOOT.join(&p, QUEUED, true);
    assert!(p.boot.load(Ordering::Relaxed));
    drop(BootLeave(&p));
    assert!(!p.boot.load(Ordering::Relaxed), "a guard dropped at the end of a making, or an unwind, gives it back");
}

/// What `start` leaves of a background push made while held: the entry, the pipeline's boot count and `COUNTS.waiting`.
fn queued_in_the_hold(queue: &mut Queue, p: &Arc<Pending>) {
    assert_eq!(queue.push(p, QUEUED), Some(true));
    BOOT.join(p, QUEUED, true);
    COUNTS.lock().unwrap_or_else(|e| e.into_inner()).waiting += 1;
}

#[test]
fn a_queued_pipeline_left_to_its_first_draw_gives_back_what_its_queueing_counted() {
    let _counters = global_counters();
    let (boot, before_waiting) = (BOOT.left(), waiting());
    let (mut queue, p) = (Queue::new(), pending("vertex", "defer_queued_in_hold"));
    queued_in_the_hold(&mut queue, &p);
    assert_eq!((BOOT.left(), waiting()), (boot + 1, before_waiting + 1));
    let t0 = Instant::now();
    let mut since = None;
    assert_eq!(hold_step(true, true, BOOT.left() - boot, &mut since, t0), HoldStep::Idle);

    assert!(p.defer_to_first_draw());
    assert_eq!((BOOT.left(), waiting()), (boot, before_waiting));
    assert!(p.warmed.load(Ordering::Relaxed));
    assert!(!p.boot.load(Ordering::Relaxed));
    assert_eq!(p.queue_state.load(Ordering::Relaxed), NOT_QUEUED);
    assert!(queue.pop_background().is_none(), "the worker passes over its stale entry");
    assert_eq!(hold_step(true, true, BOOT.left() - boot, &mut since, t0), HoldStep::EndsAt(t0 + HOLD_EMPTY));
    assert_eq!(hold_step(true, true, BOOT.left() - boot, &mut since, t0 + HOLD_EMPTY), HoldStep::End);
}

#[test]
fn a_hot_pipeline_left_to_its_first_draw_is_given_back_too() {
    let _counters = global_counters();
    let (boot, before_waiting) = (BOOT.left(), waiting());
    let (mut queue, p) = (Queue::new(), pending("vertex", "defer_hot_in_hold"));
    assert_eq!(queue.push(&p, HOT), Some(true));
    BOOT.join(&p, HOT, true);
    COUNTS.lock().unwrap_or_else(|e| e.into_inner()).waiting += 1;
    assert!(p.defer_to_first_draw());
    assert_eq!((BOOT.left(), waiting()), (boot, before_waiting));
    assert_eq!(p.queue_state.load(Ordering::Relaxed), NOT_QUEUED);
    assert!(queue.pop_background().is_none());
}

#[test]
fn a_pipeline_not_queued_is_left_to_its_first_draw_with_nothing_to_give_back() {
    let _counters = global_counters();
    let (boot, before_waiting) = (BOOT.left(), waiting());
    let p = pending("vertex", "defer_never_queued");
    assert!(p.defer_to_first_draw());
    assert!(p.warmed.load(Ordering::Relaxed));
    assert_eq!((BOOT.left(), waiting()), (boot, before_waiting));
}

#[test]
fn a_pipeline_being_made_or_requested_is_never_left_to_its_first_draw() {
    for state in [MAKING, REQUESTED] {
        let p = pending("vertex", &format!("defer_refused_{state}"));
        p.queue_state.store(state, Ordering::Relaxed);
        p.boot.store(true, Ordering::Relaxed);
        assert!(!p.defer_to_first_draw());
        assert_eq!(p.queue_state.load(Ordering::Relaxed), state, "an in-flight one is not clobbered");
        assert!(!p.warmed.load(Ordering::Relaxed));
        assert!(p.boot.load(Ordering::Relaxed), "it gives its boot count back when its making ends");
    }
    let asked = pending("vertex", "defer_refused_asked");
    asked.asked.store(3, Ordering::Relaxed);
    assert!(!asked.defer_to_first_draw());
    assert!(!asked.warmed.load(Ordering::Relaxed));
    let made = pending("vertex", "defer_refused_made");
    make_it(&made);
    assert!(!made.defer_to_first_draw());
    assert!(!made.warmed.load(Ordering::Relaxed));
}

#[test]
fn a_pipeline_left_to_its_first_draw_is_still_made_when_a_draw_asks_for_it() {
    let _counters = global_counters();
    let (mut queue, p) = (Queue::new(), pending("vertex", "defer_then_asked"));
    queued_in_the_hold(&mut queue, &p);
    assert!(p.defer_to_first_draw());
    queue_at(&p, QUEUED);
    assert_eq!(p.queue_state.load(Ordering::Relaxed), NOT_QUEUED, "a background push leaves it to its draw");
    assert_eq!(queue.push(&p, REQUESTED), Some(true), "the ask queues it as new");
    COUNTS.lock().unwrap_or_else(|e| e.into_inner()).waiting += 1;
    let claimed = queue.pop_requested().expect("asked for");
    assert!(Arc::ptr_eq(&claimed, &p));
    assert_eq!(p.queue_state.load(Ordering::Relaxed), MAKING);
    cancel_queued();
}

#[test]
fn a_listed_pipeline_created_ahead_of_the_plan_is_left_to_its_draw_unless_a_worker_has_it() {
    let _counters = global_counters();
    let (boot, before_waiting) = (BOOT.left(), waiting());
    let mut queue = Queue::new();
    let [queued, making, untouched] = ["plan_race_queued", "plan_race_making", "plan_race_untouched"].map(|n| pending("vertex", n));
    queued_in_the_hold(&mut queue, &making);
    queued_in_the_hold(&mut queue, &queued);
    let claimed = queue.pop_background().expect("queued");
    assert!(Arc::ptr_eq(&claimed, &making), "a worker takes the first queued");
    assert_eq!(making.queue_state.load(Ordering::Relaxed), MAKING);
    let plan = PrewarmPlan {
        warm: Vec::new(),
        deferred: vec![queued.clone(), making.clone(), untouched.clone()],
        sample: Default::default(),
    };
    let warm = defer_planned(plan);
    assert_eq!(warm.len(), 1);
    assert!(Arc::ptr_eq(&warm[0], &making));
    assert_eq!(making.queue_state.load(Ordering::Relaxed), MAKING);
    assert!(making.boot.load(Ordering::Relaxed));
    assert!(queued.warmed.load(Ordering::Relaxed) && untouched.warmed.load(Ordering::Relaxed));
    assert_eq!((BOOT.left(), waiting()), (boot + 1, before_waiting + 1), "only the one a worker has is still counted");
    BOOT.leave(&making);
    cancel_queued();
    assert_eq!((BOOT.left(), waiting()), (boot, before_waiting));
}

#[test]
fn cancelling_a_queued_pipeline_runs_the_drain_on_the_last_and_counts_none_as_finished() {
    let counts = Mutex::new(ProgressCounts { waiting: 2, undrawn: 0, finished: 7 });
    assert_eq!(cancel_queued_in(&counts, true), (false, 7));
    assert_eq!(counts.lock().unwrap().waiting, 1);
    assert_eq!(cancel_queued_in(&counts, true), (true, 7));
    let snap = *counts.lock().unwrap();
    assert_eq!((snap.waiting, snap.finished), (0, 7));
}

#[test]
fn claimed_job_guard_unwind_publishes_terminal_failure_balances_counts_and_wakes_waiters() {
    let _counters = global_counters();
    let before_boot = BOOT.left();
    let before_busy = BUSY.load(Ordering::Relaxed);
    let before_counts = counts_snapshot();

    let vs = test_shader("vertex", "guard_unwind_vs");
    let p = Arc::new(crate::pipeline::interface::tests::pending(vec![vs.clone()], Some(Box::new(GraphicsState::default()))));
    p.queue_state.store(MAKING, Ordering::Release);
    BOOT.join(&p, QUEUED, true);
    COUNTS.lock().unwrap_or_else(|e| e.into_inner()).waiting += 1;
    p.code_refs.store(true, Ordering::Release);
    with_prewarm_code(|c| c.add_refs(&p.shaders));
    assert_eq!(prewarm_count(&PREWARM_CODE, &vs), Some(1));

    let waiter_p = Arc::clone(&p);
    let (tx, rx) = std::sync::mpsc::channel();
    let waiter = std::thread::spawn(move || {
        let made = block_until_made(&waiter_p, Duration::from_secs(5), Duration::from_secs(5), |_| {});
        tx.send(made).expect("send");
    });

    let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let mut guard = ClaimedJobGuard::for_worker(&p);
        guard.enter_busy();
        assert_eq!(BUSY.load(Ordering::Relaxed), before_busy + 1);
        panic!("simulated worker panic");
    }));
    assert!(panicked.is_err());

    assert!(rx.recv_timeout(Duration::from_secs(5)).expect("waiter woke promptly"));
    waiter.join().expect("join waiter");
    assert!(p.made.get().is_some_and(Option::is_none));
    assert_eq!(BUSY.load(Ordering::Relaxed), before_busy);
    assert_eq!(BOOT.left(), before_boot);
    assert!(!p.boot.load(Ordering::Acquire));
    assert!(!p.code_refs.load(Ordering::Acquire));
    assert_eq!(prewarm_count(&PREWARM_CODE, &vs), None);
    let after = counts_snapshot();
    assert_eq!(after.waiting, before_counts.waiting);
    assert_eq!(after.finished, before_counts.finished + 1);
}

#[test]
fn claimed_job_guard_unwind_after_release_if_unasked_preserves_requeueability() {
    let _counters = global_counters();
    let before_boot = BOOT.left();
    let before_busy = BUSY.load(Ordering::Relaxed);
    let before_counts = counts_snapshot();

    let p = pending("vertex", "guard_unwind_after_release");
    p.queue_state.store(MAKING, Ordering::Release);
    BOOT.join(&p, QUEUED, true);
    COUNTS.lock().unwrap_or_else(|e| e.into_inner()).waiting += 1;

    let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let mut guard = ClaimedJobGuard::for_worker(&p);
        guard.enter_busy();
        assert!(p.release_if_unasked(false));
        panic!("simulated panic after release_if_unasked");
    }));
    assert!(panicked.is_err());

    assert!(p.made.get().is_none(), "released job must not be poisoned with terminal None");
    assert_eq!(p.queue_state.load(Ordering::Acquire), NOT_QUEUED);
    assert!(p.warmed.load(Ordering::Relaxed));
    assert_eq!(BUSY.load(Ordering::Relaxed), before_busy);
    assert_eq!(BOOT.left(), before_boot);
    assert_eq!(counts_snapshot().waiting, before_counts.waiting);

    let mut queue = Queue::new();
    assert_eq!(queue.push(&p, REQUESTED), Some(true));
    let popped = queue.pop_requested().expect("requeued after release");
    assert!(Arc::ptr_eq(&popped, &p));
}

#[test]
fn an_eager_quad_variant_is_made_ahead_of_the_queued_and_the_compute() {
    let mut queue = Queue::new();
    let cold = pending("vertex", "eager_cold");
    let compute = pending("compute", "eager_compute");
    let drawn = pending("vertex", "eager_drawn");
    let base = Arc::new(crate::pipeline::interface::tests::pending(
        vec![Arc::new(Shader {
            stage: "vertex",
            hash: "eager_quad_base".to_owned(),
            container: Default::default(),
            translated: OnceLock::new(),
            quad: OnceLock::new(),
            dual_src: OnceLock::new(),
            quad_dual_src: OnceLock::new(),
            under: crate::pipeline::interface::tests::on_records("vertex", &"eager_quad_base"),
        })],
        Some(Box::new(GraphicsState::default())),
    ));
    let quad = quad_variant(&base);
    for (p, priority) in [(&cold, QUEUED), (&compute, QUEUED), (&drawn, HOT), (&quad, HOT)] {
        assert_eq!(queue.push(p, priority), Some(true));
    }
    let order: Vec<String> = std::iter::from_fn(|| queue.pop_background()).map(|p| p.key().to_owned()).collect();
    let expected = [&drawn, &quad, &compute, &cold].map(|p| p.key().to_owned());
    assert_eq!(order, expected);
}

#[test]
fn a_listed_base_gets_its_variant_only_when_a_draw_asked_for_it() {
    let base = Arc::new(crate::pipeline::interface::tests::pending(
        vec![Arc::new(Shader {
            stage: "vertex",
            hash: "listed_quad_base".to_owned(),
            container: Default::default(),
            translated: OnceLock::new(),
            quad: OnceLock::new(),
            dual_src: OnceLock::new(),
            quad_dual_src: OnceLock::new(),
            under: crate::pipeline::interface::tests::on_records("vertex", &"listed_quad_base"),
        })],
        Some(Box::new(GraphicsState::default())),
    ));
    let quad = quad_variant(&base);
    let compute = pending("compute", "listed_quad_cs");
    let asked: std::collections::HashSet<String> = [base.key().to_owned(), quad.key().to_owned(), compute.key().to_owned()].into();
    assert!(has_quad_variant(&base, &asked));
    assert!(!has_quad_variant(&base, &Default::default()));
    assert!(!has_quad_variant(&quad, &asked), "a variant has none");
    assert!(!has_quad_variant(&compute, &asked), "compute has none");
}

#[test]
fn plan_prewarm_uses_alias_membership_without_probe() {
    let vs1 = test_shader("vertex", "pbin_vs_1");
    let vs2 = test_shader("vertex", "pbin_vs_2");
    let vs3 = test_shader("vertex", "pbin_vs_3");
    let ps1 = test_shader("pixel", "pbin_ps_1");
    let cs1 = test_shader("compute", "pbin_cs_1");

    let drawn_stored = test_gfx(&vs1, Some(&ps1), 1, 3);
    let undrawn_stored = test_gfx(&vs2, Some(&ps1), 1, 3);
    let undrawn_missing = test_gfx(&vs3, Some(&ps1), 1, 3);
    let quad_stored = Arc::new(Pending::quad_of(&drawn_stored));
    let compute_stored = Arc::new(crate::pipeline::interface::tests::pending(vec![cs1], None));

    let drawn: HashSet<String> = [drawn_stored.key().to_owned()].into();
    let mode = vesuvite_gpu_abi::identity::CacheModeSet::EMPTY;
    let alias_for = |p: &Pending| {
        super::super::host::sidecar::alias_of_pending(
            p.key(),
            p.shaders(),
            p.effective_graphics(),
            p.is_quad(),
            mode,
        )
    };
    let stored_aliases: HashSet<[u8; 32]> = [
        alias_for(&drawn_stored),
        alias_for(&undrawn_stored),
        alias_for(&quad_stored),
        alias_for(&compute_stored),
    ]
    .into();

    let jobs = vec![
        drawn_stored.clone(),
        undrawn_stored.clone(),
        undrawn_missing.clone(),
        quad_stored.clone(),
        compute_stored.clone(),
    ];
    let key_to_alias: HashMap<String, [u8; 32]> =
        jobs.iter().map(|p| (p.key().to_owned(), alias_for(p))).collect();
    let plan = plan_prewarm(
        jobs,
        &drawn,
        true,
        |k| key_to_alias.get(k).is_some_and(|a| stored_aliases.contains(a)),
        |_| panic!("binary store membership must skip the GLCache wipe probe"),
    );

    let deferred_keys: HashSet<String> = plan.deferred.iter().map(|p| p.key().to_owned()).collect();
    let warm_keys: HashSet<String> = plan.warm.iter().map(|p| p.key().to_owned()).collect();
    assert_eq!(deferred_keys, HashSet::from([undrawn_stored.key().to_owned()]));
    assert_eq!(
        warm_keys,
        HashSet::from([
            drawn_stored.key().to_owned(),
            undrawn_missing.key().to_owned(),
            quad_stored.key().to_owned(),
            compute_stored.key().to_owned(),
        ])
    );
    assert_eq!(plan.sample, Default::default());
}

#[test]
fn binary_store_trusted_keys_propagates_stage_pairs_to_sibling_plain_graphics() {
    let vs1 = test_shader("vertex", "pbin_prop_vs_1");
    let vs2 = test_shader("vertex", "pbin_prop_vs_2");
    let ps1 = test_shader("pixel", "pbin_prop_ps_1");

    let rep_drawn = test_gfx(&vs1, Some(&ps1), 1, 3);
    let sibling_undrawn = test_gfx(&vs1, Some(&ps1), 2, 3);
    let uncached_undrawn = test_gfx(&vs2, Some(&ps1), 1, 3);
    assert_ne!(rep_drawn.key(), sibling_undrawn.key());

    let mode = vesuvite_gpu_abi::identity::CacheModeSet::EMPTY;
    let stored_aliases = FakeStageOps::new();
    stored_aliases.insert_exact_alias(AliasKind::Monolithic, &rep_drawn);
    let jobs = vec![rep_drawn.clone(), sibling_undrawn.clone(), uncached_undrawn.clone()];
    let trusted = binary_store_trusted_keys(&jobs, mode, &stored_aliases);
    assert!(trusted.contains(rep_drawn.key()));
    assert!(trusted.contains(sibling_undrawn.key()));
    assert!(!trusted.contains(uncached_undrawn.key()));

    let drawn: HashSet<String> = [rep_drawn.key().to_owned()].into();
    let plan = plan_prewarm(
        jobs,
        &drawn,
        true,
        |k| trusted.contains(k),
        |_| panic!("binary store membership must skip the GLCache wipe probe"),
    );
    let deferred: HashSet<String> = plan.deferred.iter().map(|p| p.key().to_owned()).collect();
    let warm: HashSet<String> = plan.warm.iter().map(|p| p.key().to_owned()).collect();
    assert_eq!(deferred, HashSet::from([sibling_undrawn.key().to_owned()]));
    assert_eq!(warm, HashSet::from([rep_drawn.key().to_owned(), uncached_undrawn.key().to_owned()]));
}

fn translated_test_shader(
    stage: &'static str,
    hash: &str,
    caps: vesuvite_shader::emit_spirv::SpirvCapabilities,
) -> Arc<Shader> {
    let hw_stage = match stage {
        "pixel" => vesuvite_shader::HwStage::Ps,
        "mesh" => vesuvite_shader::HwStage::Ms,
        _ => vesuvite_shader::HwStage::Vs,
    };
    let spv = vesuvite_shader::emit_spirv::SpirvShader {
        stage: hw_stage,
        spirv: Vec::new(),
        entry_point: "main",
        workgroup_size: None,
        required_subgroup_size: None,
        mesh_info: None,
        capabilities: caps,
        user_data: Vec::new(),
        samplers: Vec::new(),
        static_samplers: Vec::new(),
        root_bindings: Vec::new(),
        half_views: Vec::new(),
        half_accesses: 0,
        lds_meetings: [0; 2],
        constant_reads: Vec::new(),
        input_semantics: Vec::new(),
        output_semantics: Vec::new(),
        prim_output_semantics: Vec::new(),
        push_plan: None,
    };
    let tr = super::super::Translated {
        host: vesuvite_shader::emit::HostShader {
            stage: hw_stage,
            user_data: Vec::new(),
            samplers: Vec::new(),
            static_samplers: Vec::new(),
            root_cbvs: Vec::new(),
            root_srvs: Vec::new(),
            root_uavs: Vec::new(),
            root_indexed_views: Vec::new(),
            half_views: Vec::new(),
            half_accesses: 0,
            lds_meetings: [0; 2],
            constant_reads: Vec::new(),
            slot_views: Vec::new(),
        },
        used: Vec::new(),
        stores: false,
        stores_by_address: false,
        stores_images: false,
        threads: None,
        replaced: false,
        spirv: Some(Arc::new(spv)),
        spirv_bytes: None,
        final_memo: super::super::FinalBytecodeMemo::default(),
        layout: crate::pipeline::interface::tests::stage_layout(hw_stage),
        roots: Vec::new(),
    };
    let cell = OnceLock::new();
    let _ = cell.set(Some(tr));
    Arc::new(Shader {
        stage,
        hash: hash.to_owned(),
        container: Default::default(),
        translated: cell,
        quad: OnceLock::new(),
        dual_src: OnceLock::new(),
        quad_dual_src: OnceLock::new(),
        under: crate::pipeline::interface::tests::on_records(stage, &hash),
    })
}

fn gpl_caps() -> vesuvite_gpu_abi::DeviceCapabilities {
    vesuvite_gpu_abi::DeviceCapabilities {
        eds3_depth_clip: true,
        eds3_polygon_mode: true,
        graphics_pipeline_library: true,
        conservative_raster_tier: 3,
        ..Default::default()
    }
}

struct FakeStageOps {
    binary_active: bool,
    /// Precompiles report success but persist no alias or stage sidecar, like a backend that dropped the store write.
    suppress_stage_persist: bool,
    aliases: Mutex<HashMap<[u8; 32], Vec<[u8; 32]>>>,
    sidecars: Mutex<HashMap<[u8; 32], Vec<u8>>>,
    stored: Mutex<HashSet<[u8; 32]>>,
    fail_frag_aliases: Mutex<HashSet<[u8; 32]>>,
    frag_key_overrides: Mutex<HashMap<[u8; 32], [u8; 32]>>,
    compute_calls: Mutex<Vec<String>>,
    pre_rast_calls: Mutex<Vec<(Vec<&'static str>, String)>>,
    frag_calls: Mutex<Vec<(Vec<&'static str>, Option<String>)>>,
    bind_keys_calls: Mutex<Vec<([u8; 32], usize)>>,
}

impl FakeStageOps {
    fn new() -> Self {
        Self {
            binary_active: true,
            suppress_stage_persist: false,
            aliases: Mutex::new(HashMap::new()),
            sidecars: Mutex::new(HashMap::new()),
            stored: Mutex::new(HashSet::new()),
            fail_frag_aliases: Mutex::new(HashSet::new()),
            frag_key_overrides: Mutex::new(HashMap::new()),
            compute_calls: Mutex::new(Vec::new()),
            pre_rast_calls: Mutex::new(Vec::new()),
            frag_calls: Mutex::new(Vec::new()),
            bind_keys_calls: Mutex::new(Vec::new()),
        }
    }

    /// Stores `alias` bound to itself without any sidecar.
    fn insert_alias(&self, alias: [u8; 32]) {
        self.stored.lock().unwrap().insert(alias);
        self.aliases.lock().unwrap().insert(alias, vec![alias]);
    }

    /// Stores `alias` holding the content `keys` (each stored) with exactly the `sidecar` bytes.
    fn store_alias(&self, alias: [u8; 32], keys: Vec<[u8; 32]>, sidecar: Vec<u8>) {
        self.stored.lock().unwrap().extend(keys.iter().copied());
        self.aliases.lock().unwrap().insert(alias, keys);
        self.sidecars.lock().unwrap().insert(alias, sidecar);
    }

    /// Stores a stage `alias` the way builds before stage sidecars did: bound, with an empty sidecar.
    fn write_legacy_empty_stage_alias(&self, alias: [u8; 32]) {
        self.store_alias(alias, vec![alias], Vec::new());
    }

    /// Stores a stage `alias` bound to itself as its one content key with exactly `sidecar`.
    fn insert_stage_alias_with(&self, alias: [u8; 32], sidecar: Vec<u8>) {
        self.store_alias(alias, vec![alias], sidecar);
    }

    /// `p`'s pre-raster stage alias under `caps` and the stage a backend realizes for it.
    fn pre_stage_of(
        &self,
        p: &Pending,
        caps: &vesuvite_gpu_abi::DeviceCapabilities,
    ) -> ([u8; 32], super::super::host::sidecar::PreRastStageSidecar) {
        let g = p.effective_graphics().expect("graphics pending");
        let pre = super::super::host::sidecar::PreRastRequestKey::of(p.shaders(), g, caps).expect("pre-raster request");
        let alias = super::super::host::sidecar::pre_stage_alias(&pre, self.cache_mode());
        (alias, pre_stage_meta(p.shaders(), g, self.cache_mode()))
    }

    /// `p`'s fragment stage alias and the stage a backend realizes for it.
    fn frag_stage_of(&self, p: &Pending) -> ([u8; 32], super::super::host::sidecar::FragStageSidecar) {
        let g = p.effective_graphics().expect("graphics pending");
        let frag = super::super::host::sidecar::FragRequestKey::of(p.shaders(), g, false).expect("fragment request");
        let alias = super::super::host::sidecar::frag_stage_alias(&frag, self.cache_mode());
        (alias, frag_stage_meta(p.shaders(), g, self.cache_mode()))
    }

    /// Stores `p`'s pre-raster stage alias with the bound v2 sidecar a backend binds for it under `caps`.
    fn insert_pre_stage(&self, p: &Pending, caps: &vesuvite_gpu_abi::DeviceCapabilities) -> [u8; 32] {
        let (alias, meta) = self.pre_stage_of(p, caps);
        let bytes = super::super::host::sidecar::encode_pre_rast_stage_sidecar_bound(&alias, &meta, &alias);
        self.insert_stage_alias_with(alias, bytes);
        alias
    }

    /// Stores `p`'s pre-raster stage alias with an exact but unbound v1 sidecar.
    fn insert_unbound_pre_stage(&self, p: &Pending, caps: &vesuvite_gpu_abi::DeviceCapabilities) -> [u8; 32] {
        let (alias, meta) = self.pre_stage_of(p, caps);
        self.insert_stage_alias_with(alias, super::super::host::sidecar::encode_pre_rast_stage_sidecar(&meta));
        alias
    }

    /// Stores `p`'s pre-raster stage alias with a valid bound v2 sidecar but a different content key than it was bound to.
    fn insert_swapped_key_pre_stage(&self, p: &Pending, caps: &vesuvite_gpu_abi::DeviceCapabilities) -> [u8; 32] {
        let (alias, meta) = self.pre_stage_of(p, caps);
        let bytes = super::super::host::sidecar::encode_pre_rast_stage_sidecar_bound(&alias, &meta, &alias);
        self.store_alias(alias, vec![swapped_key(alias)], bytes);
        alias
    }

    /// Stores `p`'s fragment stage alias with the bound v2 sidecar a backend binds for it.
    fn insert_frag_stage(&self, p: &Pending) -> [u8; 32] {
        let (alias, meta) = self.frag_stage_of(p);
        let bytes = super::super::host::sidecar::encode_frag_stage_sidecar_bound(&alias, &meta, &alias);
        self.insert_stage_alias_with(alias, bytes);
        alias
    }

    /// Stores `p`'s fragment stage alias with an exact but unbound v1 sidecar.
    fn insert_unbound_frag_stage(&self, p: &Pending) -> [u8; 32] {
        let (alias, meta) = self.frag_stage_of(p);
        self.insert_stage_alias_with(alias, super::super::host::sidecar::encode_frag_stage_sidecar(&meta));
        alias
    }

    /// Stores at `to`'s fragment stage alias the content key and bound sidecar bytes of `from`'s, copied verbatim.
    fn insert_copied_frag_stage(&self, from: &Pending, to: &Pending) -> [u8; 32] {
        let source = self.insert_frag_stage(from);
        let (alias, _) = self.frag_stage_of(to);
        let keys = self.aliases.lock().unwrap()[&source].clone();
        let bytes = self.sidecars.lock().unwrap()[&source].clone();
        self.store_alias(alias, keys, bytes);
        alias
    }

    fn insert_compute_alias(&self, alias: [u8; 32]) {
        let meta = super::super::host::sidecar::from_compute_stage(&crate::pipeline::interface::tests::records_schema(), None, vec![alias]);
        self.store_alias(alias, vec![alias], super::super::host::sidecar::encode_bound(&alias, &meta, &[alias]));
    }

    /// Stores `p`'s executable alias of `kind` with a bound v3 sidecar realizing exactly the identity `p` requires.
    fn insert_exact_alias(&self, kind: AliasKind, p: &Pending) -> [u8; 32] {
        let want = expected_identity_for_pending(p, kind).expect("graphics pending");
        self.insert_alias_realizing(kind, p, want)
    }

    /// Stores `p`'s executable alias of `kind` with a bound v3 sidecar realizing `written`, which may differ from what `p` requires.
    fn insert_alias_realizing(&self, kind: AliasKind, p: &Pending, written: ExpectedStageIdentity) -> [u8; 32] {
        let ids = fake_executable_ids(kind, executable_alias(p, self.cache_mode()));
        self.insert_alias_realizing_ids(kind, p, written, ids)
    }

    /// [`Self::insert_alias_realizing`] whose sidecar carries exactly the canonical identity digests `ids`.
    fn insert_alias_realizing_ids(
        &self,
        kind: AliasKind,
        p: &Pending,
        written: ExpectedStageIdentity,
        ids: Vec<[u8; 32]>,
    ) -> [u8; 32] {
        let (alias, keys, meta) = self.executable_parts(kind, p, written, ids);
        let bytes = super::super::host::sidecar::encode_bound(&alias, &meta, &keys);
        self.store_alias(alias, keys, bytes);
        alias
    }

    /// Stores `p`'s exact executable alias of `kind` with a legacy v2 sidecar that carries no evidence.
    fn insert_legacy_exact_alias(&self, kind: AliasKind, p: &Pending) -> [u8; 32] {
        let want = expected_identity_for_pending(p, kind).expect("graphics pending");
        let ids = fake_executable_ids(kind, executable_alias(p, self.cache_mode()));
        let (alias, keys, meta) = self.executable_parts(kind, p, want, ids);
        self.store_alias(alias, keys, super::super::host::sidecar::encode(&meta));
        alias
    }

    /// Stores `p`'s exact executable alias of `kind` with valid v3 sidecar bytes paired with different content keys than they were bound to.
    fn insert_swapped_key_alias(&self, kind: AliasKind, p: &Pending) -> [u8; 32] {
        let want = expected_identity_for_pending(p, kind).expect("graphics pending");
        let ids = fake_executable_ids(kind, executable_alias(p, self.cache_mode()));
        let (alias, keys, meta) = self.executable_parts(kind, p, want, ids);
        let bytes = super::super::host::sidecar::encode_bound(&alias, &meta, &keys);
        self.store_alias(alias, keys.into_iter().map(swapped_key).collect(), bytes);
        alias
    }

    /// Stores at `to`'s executable alias the content keys and v3 sidecar bytes of `from`'s exact alias, copied verbatim.
    fn insert_copied_alias(&self, kind: AliasKind, from: &Pending, to: &Pending) -> [u8; 32] {
        let source = self.insert_exact_alias(kind, from);
        let alias = executable_alias(to, self.cache_mode());
        let keys = self.aliases.lock().unwrap()[&source].clone();
        let bytes = self.sidecars.lock().unwrap()[&source].clone();
        self.store_alias(alias, keys, bytes);
        alias
    }

    /// `p`'s executable alias of `kind`, the content keys a backend stores under it, and a sidecar realizing `written` with digests `ids`.
    fn executable_parts(
        &self,
        kind: AliasKind,
        p: &Pending,
        written: ExpectedStageIdentity,
        ids: Vec<[u8; 32]>,
    ) -> ([u8; 32], Vec<[u8; 32]>, super::super::host::sidecar::PipelineSidecar) {
        let alias = executable_alias(p, self.cache_mode());
        let mut k2 = alias;
        k2[0] ^= 0xff;
        let keys = match kind {
            AliasKind::Gpl if written.has_ps => vec![alias, k2],
            AliasKind::Gpl | AliasKind::Monolithic | AliasKind::Compute => vec![alias],
        };
        let meta = super::super::host::sidecar::from_graphics_stages(
            kind,
            written.mesh,
            &crate::pipeline::interface::tests::records_schema(),
            written.has_ps.then_some(&crate::pipeline::interface::tests::records_schema()),
            written.slots,
            written.samples,
            written.sample_mask,
            written.rects,
            written.quad_stage,
            ids,
        );
        (alias, keys, meta)
    }

    fn remove_alias(&self, alias: &[u8; 32]) {
        self.aliases.lock().unwrap().remove(alias);
        self.sidecars.lock().unwrap().remove(alias);
    }

    fn fail_frag_alias(&self, alias: [u8; 32]) {
        self.fail_frag_aliases.lock().unwrap().insert(alias);
    }

    fn override_frag_key(&self, stage_alias: [u8; 32], content_key: [u8; 32]) {
        self.frag_key_overrides.lock().unwrap().insert(stage_alias, content_key);
    }

    fn apply_healed(&self, plan: &GplBinaryPlan) {
        if self.binary_active {
            for (ps_alias, keys, sidecar) in &plan.healed_ps_aliases {
                self.bind_keys(ps_alias, keys, sidecar);
            }
        }
    }
}

impl StagePrecompileOps for FakeStageOps {
    fn binary_active(&self) -> bool {
        self.binary_active
    }

    fn has_alias(&self, alias: &[u8; 32]) -> bool {
        self.alias_keys(alias).is_some()
    }

    fn alias_keys(&self, alias: &[u8; 32]) -> Option<Vec<[u8; 32]>> {
        let aliases = self.aliases.lock().unwrap();
        let keys = aliases.get(alias)?;
        let stored = self.stored.lock().unwrap();
        (!keys.is_empty() && keys.iter().all(|k| stored.contains(k))).then(|| keys.clone())
    }

    fn get_sidecar(&self, alias: &[u8; 32]) -> Option<Vec<u8>> {
        if !self.has_alias(alias) {
            return None;
        }
        self.sidecars.lock().unwrap().get(alias).cloned()
    }

    fn bind_keys(&self, alias: &[u8; 32], keys: &[[u8; 32]], sidecar: &[u8]) {
        self.bind_keys_calls.lock().unwrap().push((*alias, keys.len()));
        self.aliases.lock().unwrap().insert(*alias, keys.to_vec());
        self.sidecars.lock().unwrap().insert(*alias, sidecar.to_vec());
    }

    fn precompile_compute(
        &self,
        shaders: &[Arc<Shader>],
        alias_key: &str,
    ) -> Option<vesuvite_gpu_abi::PrecompileResult> {
        self.compute_calls.lock().unwrap().push(alias_key.to_owned());
        let alias = super::super::host::sidecar::alias_of_pending(
            alias_key,
            shaders,
            None,
            false,
            self.cache_mode(),
        );
        let outcome = if self.stored.lock().unwrap().insert(alias) {
            vesuvite_gpu_abi::PrecompileOutcome::Compiled
        } else {
            vesuvite_gpu_abi::PrecompileOutcome::AlreadyStored
        };
        if self.binary_active && !self.suppress_stage_persist {
            self.insert_compute_alias(alias);
        }
        Some(vesuvite_gpu_abi::PrecompileResult {
            outcome,
            binary_key: self.binary_active.then_some(alias),
            alias_bound: self.binary_active,
        })
    }

    fn precompile_pre_rast(
        &self,
        shaders: &[Arc<Shader>],
        graphics: &GraphicsState,
        alias: &[u8; 32],
    ) -> Option<vesuvite_gpu_abi::PrecompileResult> {
        let stages: Vec<&'static str> = shaders.iter().map(|s| s.stage).collect();
        let stage0 = shaders
            .iter()
            .find(|s| matches!(s.stage, "vertex" | "mesh"))?
            .hash
            .clone();
        self.pre_rast_calls.lock().unwrap().push((stages, stage0));
        let outcome = if self.stored.lock().unwrap().insert(*alias) {
            vesuvite_gpu_abi::PrecompileOutcome::Compiled
        } else {
            vesuvite_gpu_abi::PrecompileOutcome::AlreadyStored
        };
        if self.binary_active && !self.suppress_stage_persist {
            let meta = pre_stage_meta(shaders, graphics, self.cache_mode());
            let sc = super::super::host::sidecar::encode_pre_rast_stage_sidecar_bound(alias, &meta, alias);
            self.store_alias(*alias, vec![*alias], sc);
        }
        Some(vesuvite_gpu_abi::PrecompileResult {
            outcome,
            binary_key: self.binary_active.then_some(*alias),
            alias_bound: self.binary_active,
        })
    }

    fn precompile_frag(
        &self,
        shaders: &[Arc<Shader>],
        graphics: &GraphicsState,
        aliases: &[&[u8; 32]],
    ) -> Option<vesuvite_gpu_abi::PrecompileResult> {
        let stages: Vec<&'static str> = shaders.iter().map(|s| s.stage).collect();
        let ps = shaders.iter().find(|s| s.stage == "pixel").map(|s| s.hash.clone());
        self.frag_calls.lock().unwrap().push((stages, ps));
        let stage_alias = *aliases[0];
        if self.fail_frag_aliases.lock().unwrap().contains(&stage_alias) {
            return None;
        }
        let key = self
            .frag_key_overrides
            .lock()
            .unwrap()
            .get(&stage_alias)
            .copied()
            .unwrap_or(stage_alias);
        let outcome = if self.stored.lock().unwrap().insert(key) {
            vesuvite_gpu_abi::PrecompileOutcome::Compiled
        } else {
            vesuvite_gpu_abi::PrecompileOutcome::AlreadyStored
        };
        if self.binary_active && !self.suppress_stage_persist {
            let meta = frag_stage_meta(shaders, graphics, self.cache_mode());
            let mut map = self.aliases.lock().unwrap();
            let mut sidecars = self.sidecars.lock().unwrap();
            for &&alias in aliases {
                map.insert(alias, vec![key]);
                sidecars.insert(alias, super::super::host::sidecar::encode_frag_stage_sidecar_bound(&alias, &meta, &key));
            }
        }
        Some(vesuvite_gpu_abi::PrecompileResult {
            outcome,
            binary_key: self.binary_active.then_some(key),
            alias_bound: self.binary_active,
        })
    }
}

/// The pre-raster stage a backend realizes for `shaders` under `g` on the active device: the GS for rectangles, the mesh stage, and its exact `PreRastId` once translated.
fn pre_stage_meta(
    shaders: &[Arc<Shader>],
    g: &GraphicsState,
    mode: vesuvite_gpu_abi::identity::CacheModeSet,
) -> super::super::host::sidecar::PreRastStageSidecar {
    let mesh = shaders.iter().any(|s| s.stage == "mesh");
    let id = HostPipeline::expected_pre_rast_stage_id(shaders, g, super::super::host::active_device_caps(), mode);
    super::super::host::sidecar::PreRastStageSidecar {
        mesh,
        rects: !mesh && g.topology == RECT_TOPOLOGY,
        pre_rast_id: id.unwrap_or_default(),
    }
}

/// The fragment stage a backend realizes for `shaders` under `g`: its pixel stage and its exact `FragId` once translated.
fn frag_stage_meta(
    shaders: &[Arc<Shader>],
    g: &GraphicsState,
    mode: vesuvite_gpu_abi::identity::CacheModeSet,
) -> super::super::host::sidecar::FragStageSidecar {
    let id = HostPipeline::expected_frag_stage_id(shaders, g, false, mode);
    super::super::host::sidecar::FragStageSidecar {
        has_ps: shaders.iter().any(|s| s.stage == "pixel"),
        quad_stage: false,
        frag_id: id.unwrap_or_default(),
    }
}

/// The canonical identity digests a fake executable sidecar of `kind` carries for `alias`.
fn fake_executable_ids(kind: AliasKind, alias: [u8; 32]) -> Vec<[u8; 32]> {
    let mut k2 = alias;
    k2[0] ^= 0xff;
    match kind {
        AliasKind::Gpl => vec![alias, k2, [0x33u8; 32]],
        AliasKind::Monolithic | AliasKind::Compute => vec![alias],
    }
}

/// A content key other than `key`, stored in its place to pair a sidecar with keys it was never bound to.
fn swapped_key(mut key: [u8; 32]) -> [u8; 32] {
    key[31] ^= 0x5a;
    key
}

fn synthetic_503_corpus() -> (Vec<Arc<Pending>>, HashSet<String>) {
    let caps = vesuvite_shader::emit_spirv::SpirvCapabilities::default();
    let vss: Vec<Arc<Shader>> = (0..5)
        .map(|i| translated_test_shader("vertex", &format!("dedup_vs_{i}"), caps))
        .collect();
    let pss: Vec<Arc<Shader>> = (0..10)
        .map(|i| translated_test_shader("pixel", &format!("dedup_ps_{i}"), caps))
        .collect();
    let mut jobs = Vec::with_capacity(503);
    for vs in &vss {
        for ps in &pss {
            for variant in 0..10u32 {
                let mut g = GraphicsState::default();
                g.topology = 3;
                g.targets.num_render_targets = (variant % 5) + 1;
                g.rasterizer.cull_mode = (variant / 5) + 1;
                jobs.push(Arc::new(crate::pipeline::interface::tests::pending(
                    vec![Arc::clone(vs), Arc::clone(ps)],
                    Some(Box::new(g)),
                )));
            }
        }
    }
    assert_eq!(jobs.len(), 500);
    let drawn: HashSet<String> = [jobs[0].key().to_owned(), jobs[123].key().to_owned()].into();
    for i in 0..3 {
        let cs = test_shader("compute", &format!("dedup_cs_{i}"));
        jobs.push(Arc::new(crate::pipeline::interface::tests::pending(vec![cs], None)));
    }
    assert_eq!(jobs.len(), 503);
    (jobs, drawn)
}

#[test]
fn gpl_binary_cold_boot_deduplicates_500_psos_to_unique_stages_drawn_and_compute() {
    let (jobs, drawn) = synthetic_503_corpus();
    let caps = gpl_caps();
    let ops = FakeStageOps::new();

    let plan = plan_gpl_binary_prewarm(
        jobs.clone(),
        &drawn,
        &caps,
        &ops,
        1,
        GplPrewarmScope::FullCorpus,
    );
    ops.apply_healed(&plan);
    assert_eq!(plan.drawn_jobs, 2);
    assert_eq!(plan.compute_jobs, 3);
    assert_eq!(plan.pre_rast_jobs, 5);
    assert_eq!(plan.frag_jobs, 50);
    assert_eq!(plan.ordered.len(), 60, "cold boot must queue 5 + 50 + 2 + 3 = 60, not 503");
    assert_eq!(plan.deferred.len(), 498, "only undrawn graphics executables are left out; every compute is retained");
    let computes: Vec<&Arc<Pending>> = plan.ordered.iter().filter(|p| p.computes()).collect();
    assert_eq!(computes.len(), 3);
    assert!(computes.iter().all(|p| !p.is_stage_prewarm() && !p.key().starts_with("stage-")), "real compute executables");

    let mut queue = Queue::new();
    for p in &plan.ordered {
        let prio = if !p.computes() && !p.is_stage_prewarm() && (p.is_quad() || drawn.contains(p.key())) {
            HOT
        } else {
            QUEUED
        };
        assert_eq!(queue.push(p, prio), Some(true));
    }
    assert_eq!(queue.hot.len(), 2);
    assert_eq!(queue.compute_queued.len(), 3);
    assert_eq!(queue.queued.len(), 55);
    assert_eq!(queue.undrawn, 55);

    let mut in_play_drains = 0usize;
    while queue.pop_background_with(false).is_some() {
        in_play_drains += 1;
    }
    assert_eq!(in_play_drains, 5, "play mode drains only 2 drawn + 3 compute and pauses 55 stage libs");
    assert_eq!(queue.undrawn, 55);

    let mut stage_ran = 0usize;
    let mut full_drawn = 0usize;
    for p in &plan.ordered {
        if p.run_stage_prewarm(&ops) {
            stage_ran += 1;
        } else {
            full_drawn += 1;
        }
    }
    assert_eq!(full_drawn, 5, "2 drawn graphics + 3 compute executables are made, not stage-compiled");
    assert_eq!(stage_ran, 55);
    assert!(ops.compute_calls.lock().unwrap().is_empty(), "no throwaway compute stage job");
    let pre_calls = ops.pre_rast_calls.lock().unwrap();
    assert_eq!(pre_calls.len(), 5);
    assert!(
        pre_calls.iter().all(|(stages, _)| stages.as_slice() == ["vertex"]),
        "pre-rast stage jobs must carry only stage0 without pixel partner churn: {pre_calls:?}"
    );
    let frag_calls = ops.frag_calls.lock().unwrap();
    assert_eq!(frag_calls.len(), 50);
    drop(pre_calls);
    drop(frag_calls);

    let warm_plan = plan_gpl_binary_prewarm(jobs, &drawn, &caps, &ops, 1, GplPrewarmScope::FullCorpus);
    assert_eq!(warm_plan.drawn_jobs, 2);
    assert_eq!(warm_plan.compute_jobs, 3, "compute executables are retained handles, restored every boot");
    assert_eq!(warm_plan.pre_rast_jobs, 0);
    assert_eq!(warm_plan.frag_jobs, 0);
    assert!(warm_plan.healed_ps_aliases.is_empty());
    assert_eq!(warm_plan.ordered.len(), 5, "warm boot queues only drawn PSOs and computes with 0 undrawn");
}

#[test]
fn gpl_binary_warm_boot_skips_undrawn_stages_with_stage_and_compute_aliases_only() {
    let (jobs, drawn) = synthetic_503_corpus();
    let caps = gpl_caps();
    let ops = FakeStageOps::new();
    let mode = ops.cache_mode();
    for job in &jobs {
        if job.is_compute() {
            ops.insert_compute_alias(super::super::host::sidecar::alias_of_pending(
                job.key(),
                job.shaders(),
                None,
                false,
                mode,
            ));
        } else {
            ops.insert_pre_stage(job, &caps);
            ops.insert_frag_stage(job);
        }
    }

    let warm_plan = plan_gpl_binary_prewarm(jobs, &drawn, &caps, &ops, 1, GplPrewarmScope::FullCorpus);
    assert_eq!(warm_plan.drawn_jobs, 2);
    assert_eq!(warm_plan.compute_jobs, 3, "stored compute aliases still restore retained executables");
    assert!(warm_plan.ordered.iter().filter(|p| p.computes()).all(|p| !p.is_stage_prewarm()));
    assert_eq!(warm_plan.pre_rast_jobs, 0);
    assert_eq!(warm_plan.frag_jobs, 0);
    assert_eq!(warm_plan.healed_ps_aliases.len(), 10);
    assert_eq!(warm_plan.ordered.len(), 5);
}

#[test]
fn gpl_binary_multi_variant_frag_binds_ps_alias_only_when_all_variants_finish() {
    let caps = gpl_caps();
    let vs = translated_test_shader("vertex", "mv_vs", vesuvite_shader::emit_spirv::SpirvCapabilities::default());
    let ps = translated_test_shader(
        "pixel",
        "mv_ps",
        vesuvite_shader::emit_spirv::SpirvCapabilities(vesuvite_shader::emit_spirv::SpirvCapabilities::SAMPLE_RATE),
    );
    let mut g1 = GraphicsState::default();
    g1.topology = 3;
    g1.samples.count = 1;
    let mut g4 = GraphicsState::default();
    g4.topology = 3;
    g4.samples.count = 4;
    let p1 = Arc::new(crate::pipeline::interface::tests::pending(vec![vs.clone(), ps.clone()], Some(Box::new(g1))));
    let p4 = Arc::new(crate::pipeline::interface::tests::pending(vec![vs, ps], Some(Box::new(g4))));
    let mode = vesuvite_gpu_abi::identity::CacheModeSet::EMPTY;
    let ps_alias = super::super::host::sidecar::frag_ps_alias(Some(&ps_name("mv_ps")), mode);

    let ops = FakeStageOps::new();
    let plan = plan_gpl_binary_prewarm(
        vec![p1.clone(), p4.clone()],
        &HashSet::new(),
        &caps,
        &ops,
        1,
        GplPrewarmScope::FullCorpus,
    );
    assert_eq!(plan.pre_rast_jobs, 1);
    assert_eq!(plan.frag_jobs, 2);
    let frag_jobs: Vec<&Arc<Pending>> = plan
        .ordered
        .iter()
        .filter(|p| matches!(p.stage_prewarm, Some(StagePrewarm::Frag { .. })))
        .collect();
    assert_eq!(frag_jobs.len(), 2);

    assert!(frag_jobs[0].run_stage_prewarm(&ops));
    assert!(!ops.has_alias(&ps_alias), "ps_alias must wait until every variant finishes");
    assert!(frag_jobs[1].run_stage_prewarm(&ops));
    assert!(ops.has_alias(&ps_alias), "ps_alias binds once all variants finish");
    assert_eq!(ops.bind_keys_calls.lock().unwrap().as_slice(), &[(ps_alias, 2)]);

    let frag1 = super::super::host::sidecar::FragRequestKey::of(
        p1.shaders(),
        p1.effective_graphics().unwrap(),
        false,
    )
    .unwrap();
    let frag4 = super::super::host::sidecar::FragRequestKey::of(
        p4.shaders(),
        p4.effective_graphics().unwrap(),
        false,
    )
    .unwrap();
    let stage1_alias = super::super::host::sidecar::frag_stage_alias(&frag1, mode);
    let stage4_alias = super::super::host::sidecar::frag_stage_alias(&frag4, mode);

    let partial = FakeStageOps::new();
    assert_eq!(partial.insert_frag_stage(&p1), stage1_alias);
    let partial_plan = plan_gpl_binary_prewarm(
        vec![p1.clone(), p4.clone()],
        &HashSet::new(),
        &caps,
        &partial,
        1,
        GplPrewarmScope::FullCorpus,
    );
    assert_eq!(partial_plan.frag_jobs, 1, "already-stored stage variant is skipped");
    for p in &partial_plan.ordered {
        p.run_stage_prewarm(&partial);
    }
    assert!(partial.has_alias(&ps_alias), "1-stored + 1-compiled self-heals ps_alias");
    let bound_keys = partial.alias_keys(&ps_alias).expect("bound keys");
    assert_eq!(bound_keys.len(), 2);
    assert!(bound_keys.contains(&stage1_alias));
    assert!(bound_keys.contains(&stage4_alias));

    let failing = FakeStageOps::new();
    failing.insert_frag_stage(&p1);
    failing.fail_frag_alias(stage4_alias);
    let failing_plan = plan_gpl_binary_prewarm(
        vec![p1, p4],
        &HashSet::new(),
        &caps,
        &failing,
        1,
        GplPrewarmScope::FullCorpus,
    );
    assert_eq!(failing_plan.frag_jobs, 1);
    for p in &failing_plan.ordered {
        p.run_stage_prewarm(&failing);
    }
    assert!(!failing.has_alias(&ps_alias), "failed missing variant must leave ps_alias unbound");
}

#[test]
fn gpl_binary_apply_defers_undrawn_and_keeps_quad_and_asked_pipelines() {
    let caps = gpl_caps();
    let vs = translated_test_shader("vertex", "app_vs", vesuvite_shader::emit_spirv::SpirvCapabilities::default());
    let ps = translated_test_shader("pixel", "app_ps", vesuvite_shader::emit_spirv::SpirvCapabilities::default());
    let base = test_gfx(&vs, Some(&ps), 1, 3);
    let quad = Arc::new(Pending::quad_of(&base));
    let asked = test_gfx(&vs, Some(&ps), 2, 3);
    asked.asked.store(9, Ordering::Relaxed);
    let cs = Arc::new(crate::pipeline::interface::tests::pending(vec![test_shader("compute", "app_cs")], None));
    let ops = FakeStageOps::new();

    let plan = plan_gpl_binary_prewarm(
        vec![base.clone(), quad.clone(), asked.clone(), cs.clone()],
        &HashSet::new(),
        &caps,
        &ops,
        1,
        GplPrewarmScope::FullCorpus,
    );
    let (work, stage_count) = apply_gpl_binary_plan(plan, &ops);
    assert!(work.deferred.is_empty());
    let ordered = work.blocking;
    assert_eq!(stage_count, 2);
    assert!(base.warmed.load(Ordering::Relaxed));
    assert!(!cs.warmed.load(Ordering::Relaxed), "a compute is a retained executable, never left to its first dispatch");
    assert!(ordered.iter().any(|p| Arc::ptr_eq(p, &cs)));
    assert!(!asked.warmed.load(Ordering::Relaxed));
    assert!(!quad.warmed.load(Ordering::Relaxed));
    assert!(ordered.iter().any(|p| Arc::ptr_eq(p, &quad)));
    assert!(ordered.iter().any(|p| Arc::ptr_eq(p, &asked)));
}

#[test]
fn claimed_job_guard_unwind_on_frag_stage_job_fails_group_without_binding_partial_ps_alias() {
    let _counters = global_counters();
    let caps = gpl_caps();
    let vs = translated_test_shader("vertex", "unwind_mv_vs", vesuvite_shader::emit_spirv::SpirvCapabilities::default());
    let ps = translated_test_shader(
        "pixel",
        "unwind_mv_ps",
        vesuvite_shader::emit_spirv::SpirvCapabilities(vesuvite_shader::emit_spirv::SpirvCapabilities::SAMPLE_RATE),
    );
    let mut g1 = GraphicsState::default();
    g1.topology = 3;
    g1.samples.count = 1;
    let mut g4 = GraphicsState::default();
    g4.topology = 3;
    g4.samples.count = 4;
    let p1 = Arc::new(crate::pipeline::interface::tests::pending(vec![vs.clone(), ps.clone()], Some(Box::new(g1))));
    let p4 = Arc::new(crate::pipeline::interface::tests::pending(vec![vs, ps], Some(Box::new(g4))));
    let ps_alias = super::super::host::sidecar::frag_ps_alias(
        Some(&ps_name("unwind_mv_ps")),
        vesuvite_gpu_abi::identity::CacheModeSet::EMPTY,
    );

    let ops = FakeStageOps::new();
    let plan = plan_gpl_binary_prewarm(
        vec![p1, p4],
        &HashSet::new(),
        &caps,
        &ops,
        1,
        GplPrewarmScope::FullCorpus,
    );
    let frag_jobs: Vec<Arc<Pending>> = plan
        .ordered
        .iter()
        .filter(|p| matches!(p.stage_prewarm, Some(StagePrewarm::Frag { .. })))
        .cloned()
        .collect();
    assert_eq!(frag_jobs.len(), 2);

    let panicked_job = Arc::clone(&frag_jobs[0]);
    panicked_job.queue_state.store(MAKING, Ordering::Release);
    BOOT.join(&panicked_job, QUEUED, true);
    COUNTS.lock().unwrap_or_else(|e| e.into_inner()).waiting += 1;

    let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let mut guard = ClaimedJobGuard::for_worker(&panicked_job);
        guard.enter_busy();
        panic!("simulated frag stage panic");
    }));
    assert!(panicked.is_err());

    assert!(frag_jobs[1].run_stage_prewarm(&ops));
    assert!(!ops.has_alias(&ps_alias), "panicking frag variant must not bind partial ps_alias");
    assert!(ops.bind_keys_calls.lock().unwrap().is_empty());
}

#[test]
fn gpl_binary_bounded_cold_boot_skips_undrawn_stage_corpus_and_resolves_zero_undrawn_shaders() {
    let caps = gpl_caps();
    let ops = FakeStageOps::new();

    let drawn_vs = test_shader("vertex", "bnd_drawn_vs");
    let drawn_ps = test_shader("pixel", "bnd_drawn_ps");
    let undrawn_vs = test_shader("vertex", "bnd_undrawn_vs");
    let undrawn_ps = test_shader("pixel", "bnd_undrawn_ps");
    let bake_vs = test_shader("vertex", "bnd_bake_vs");
    let bake_ps = test_shader("pixel", crate::draw::BAKE_PIXEL_SHADERS[0]);
    let drawn_cs = test_shader("compute", "bnd_drawn_cs");
    let undrawn_cs = test_shader("compute", "bnd_undrawn_cs");

    let drawn_gfx = test_gfx(&drawn_vs, Some(&drawn_ps), 1, 3);
    let quad_gfx = Arc::new(Pending::quad_of(&drawn_gfx));
    let bake_gfx = test_gfx(&bake_vs, Some(&bake_ps), 1, 3);
    let undrawn_gfx = test_gfx(&undrawn_vs, Some(&undrawn_ps), 1, 3);
    let drawn_comp = Arc::new(crate::pipeline::interface::tests::pending(vec![drawn_cs], None));
    let undrawn_comp = Arc::new(crate::pipeline::interface::tests::pending(vec![undrawn_cs], None));

    let drawn: HashSet<String> = [drawn_gfx.key().to_owned(), drawn_comp.key().to_owned()].into();
    let jobs = vec![
        drawn_gfx.clone(),
        quad_gfx.clone(),
        bake_gfx.clone(),
        undrawn_gfx.clone(),
        drawn_comp.clone(),
        undrawn_comp.clone(),
    ];

    let plan = plan_gpl_binary_prewarm(
        jobs,
        &drawn,
        &caps,
        &ops,
        1,
        GplPrewarmScope::BoundedStartup,
    );
    assert_eq!(plan.pre_rast_jobs, 0);
    assert_eq!(plan.frag_jobs, 0);
    assert!(plan.healed_ps_aliases.is_empty());
    assert_eq!(plan.compute_jobs, 0, "dispatched compute is one full job, never a stage job too");
    assert_eq!(plan.drawn_jobs, 4, "drawn gfx + quad + uncached startup bake + dispatched compute");
    assert_eq!(plan.ordered.len(), 4);
    assert!(plan.ordered.iter().any(|p| Arc::ptr_eq(p, &drawn_comp)));
    assert!(plan.ordered.iter().any(|p| Arc::ptr_eq(p, &bake_gfx)));

    assert!(undrawn_vs.translated.get().is_none(), "bounded startup must resolve zero un-drawn VS");
    assert!(undrawn_ps.translated.get().is_none(), "bounded startup must resolve zero un-drawn PS");
    assert!(bake_vs.translated.get().is_none(), "bake coverage check must not resolve shaders");
    assert!(bake_ps.translated.get().is_none(), "bake coverage check must not resolve shaders");

    let deferred_keys: HashSet<String> = plan.deferred.iter().map(|p| p.key().to_owned()).collect();
    assert_eq!(
        deferred_keys,
        HashSet::from([undrawn_gfx.key().to_owned(), undrawn_comp.key().to_owned()])
    );
    assert!(record_first_ask_in(&QUEUE, &undrawn_gfx, 1));
    let (work, _) = apply_gpl_binary_plan(plan, &ops);
    assert!(work.blocking.iter().any(|p| Arc::ptr_eq(p, &undrawn_gfx)));
    assert_eq!(work.deferred.len(), 1);
    assert!(Arc::ptr_eq(&work.deferred[0], &undrawn_comp));
    let stages = deferred_stage_jobs(&work.deferred, &caps, &ops);
    assert_eq!(stages.len(), 1);
    assert!(stages[0].is_compute());
}

#[test]
fn gpl_binary_bounded_warm_boot_queues_zero_undrawn_and_restores_cached_compute() {
    let caps = gpl_caps();
    let ops = FakeStageOps::new();

    let drawn_vs = test_shader("vertex", "bnd_warm_drawn_vs");
    let drawn_ps = test_shader("pixel", "bnd_warm_drawn_ps");
    let bake_vs_mono = test_shader("vertex", "bnd_warm_bake_vs_1");
    let bake_vs_stage = test_shader("vertex", "bnd_warm_bake_vs_2");
    let bake_ps = test_shader("pixel", crate::draw::BAKE_PIXEL_SHADERS[0]);
    let undrawn_vs = test_shader("vertex", "bnd_warm_undrawn_vs");
    let undrawn_ps = test_shader("pixel", "bnd_warm_undrawn_ps");
    let drawn_cs = test_shader("compute", "bnd_warm_drawn_cs");
    let undrawn_cs = test_shader("compute", "bnd_warm_undrawn_cs");

    let drawn_gfx = test_gfx(&drawn_vs, Some(&drawn_ps), 1, 3);
    let quad_gfx = Arc::new(Pending::quad_of(&drawn_gfx));
    let bake_mono = test_gfx(&bake_vs_mono, Some(&bake_ps), 1, 3);
    let bake_stage = test_gfx(&bake_vs_stage, Some(&bake_ps), 1, 3);
    let undrawn_gfx = test_gfx(&undrawn_vs, Some(&undrawn_ps), 1, 3);
    let drawn_comp = Arc::new(crate::pipeline::interface::tests::pending(vec![drawn_cs], None));
    let undrawn_comp = Arc::new(crate::pipeline::interface::tests::pending(vec![undrawn_cs], None));

    let mode = ops.cache_mode();
    ops.insert_compute_alias(super::super::host::sidecar::alias_of_pending(
        drawn_comp.key(),
        drawn_comp.shaders(),
        None,
        false,
        mode,
    ));
    ops.insert_exact_alias(AliasKind::Gpl, &bake_mono);
    let pre_bake_stage = super::super::host::sidecar::PreRastRequestKey::of(
        bake_stage.shaders(),
        bake_stage.effective_graphics().unwrap(),
        &caps,
    )
    .unwrap();
    ops.insert_alias(super::super::host::sidecar::pre_stage_alias(&pre_bake_stage, mode));
    let bake_ps_alias = super::super::host::sidecar::frag_ps_alias(Some(bake_ps.name()), mode);
    let bake_cov = super::super::host::sidecar::frag_ps_coverage_sidecar(
        Some(bake_ps.name()),
        vec![
            super::super::host::sidecar::frag_coverage_entry_of(
                bake_mono.shaders(),
                bake_mono.effective_graphics().unwrap(),
            )
            .unwrap()
            .1,
            super::super::host::sidecar::frag_coverage_entry_of(
                bake_stage.shaders(),
                bake_stage.effective_graphics().unwrap(),
            )
            .unwrap()
            .1,
        ],
    );
    ops.insert_alias(bake_ps_alias);
    ops.bind_keys(&bake_ps_alias, &[bake_ps_alias], &bake_cov);

    let drawn: HashSet<String> = [drawn_gfx.key().to_owned(), drawn_comp.key().to_owned()].into();
    let jobs = vec![
        drawn_gfx.clone(),
        quad_gfx.clone(),
        bake_mono.clone(),
        bake_stage.clone(),
        undrawn_gfx.clone(),
        drawn_comp.clone(),
        undrawn_comp.clone(),
    ];

    let plan = plan_gpl_binary_prewarm(
        jobs,
        &drawn,
        &caps,
        &ops,
        1,
        GplPrewarmScope::BoundedStartup,
    );
    assert_eq!(
        plan.drawn_jobs, 5,
        "uncached drawn gfx + quad + stage-only bake are queued, cached bake + dispatched compute restored"
    );
    assert_eq!(plan.compute_jobs, 0, "cached dispatched compute is restored as a full job, not a stage job");
    assert_eq!(plan.pre_rast_jobs, 0);
    assert_eq!(plan.frag_jobs, 0);
    assert_eq!(plan.warm_startup_hits, 2, "cached bake + cached dispatched compute");
    assert_eq!(plan.ordered.len(), 5);
    assert!(plan.ordered.iter().any(|p| Arc::ptr_eq(p, &bake_stage)));
    assert!(plan.ordered.iter().any(|p| Arc::ptr_eq(p, &bake_mono)));
    assert!(plan.ordered.iter().any(|p| Arc::ptr_eq(p, &drawn_comp)));

    let deferred_keys: HashSet<String> = plan.deferred.iter().map(|p| p.key().to_owned()).collect();
    assert_eq!(
        deferred_keys,
        HashSet::from([undrawn_gfx.key().to_owned(), undrawn_comp.key().to_owned()])
    );
}

#[test]
fn frag_ps_group_self_heals_from_partial_store_and_all_stored_and_updates_on_catalog_growth() {
    let caps = gpl_caps();
    let sample_rate = vesuvite_shader::emit_spirv::SpirvCapabilities(vesuvite_shader::emit_spirv::SpirvCapabilities::SAMPLE_RATE);
    let vs = translated_test_shader("vertex", "heal_vs", vesuvite_shader::emit_spirv::SpirvCapabilities::default());
    let ps = translated_test_shader("pixel", "heal_ps", sample_rate);
    let make_ms = |samples: u32, v: &Arc<Shader>, p: &Arc<Shader>| {
        let mut g = GraphicsState::default();
        g.topology = 3;
        g.samples.count = samples;
        Arc::new(crate::pipeline::interface::tests::pending(vec![Arc::clone(v), Arc::clone(p)], Some(Box::new(g))))
    };
    let p1 = make_ms(1, &vs, &ps);
    let p4 = make_ms(4, &vs, &ps);
    let p8 = make_ms(8, &vs, &ps);
    let mode = vesuvite_gpu_abi::identity::CacheModeSet::EMPTY;
    let ps_alias = super::super::host::sidecar::frag_ps_alias(Some(&ps_name("heal_ps")), mode);
    let f1 = super::super::host::sidecar::FragRequestKey::of(p1.shaders(), p1.effective_graphics().unwrap(), false).unwrap();
    let f4 = super::super::host::sidecar::FragRequestKey::of(p4.shaders(), p4.effective_graphics().unwrap(), false).unwrap();
    let f8 = super::super::host::sidecar::FragRequestKey::of(p8.shaders(), p8.effective_graphics().unwrap(), false).unwrap();
    let s1 = super::super::host::sidecar::frag_stage_alias(&f1, mode);
    let s4 = super::super::host::sidecar::frag_stage_alias(&f4, mode);
    let s8 = super::super::host::sidecar::frag_stage_alias(&f8, mode);

    let ops = FakeStageOps::new();
    assert_eq!(ops.insert_frag_stage(&p1), s1);
    let partial_plan = plan_gpl_binary_prewarm(
        vec![p1.clone(), p4.clone()],
        &HashSet::new(),
        &caps,
        &ops,
        1,
        GplPrewarmScope::FullCorpus,
    );
    assert_eq!(partial_plan.frag_jobs, 1);
    assert!(partial_plan.healed_ps_aliases.is_empty());
    for p in &partial_plan.ordered {
        p.run_stage_prewarm(&ops);
    }
    let keys_two = ops.alias_keys(&ps_alias).expect("1-of-2 partial store binds both keys");
    assert_eq!(keys_two.len(), 2);
    assert!(keys_two.contains(&s1) && keys_two.contains(&s4));
    let cov_two = super::super::host::sidecar::frag_ps_coverage_sidecar(
        Some(&ps_name("heal_ps")),
        vec![
            super::super::host::sidecar::frag_coverage_entry_of(p1.shaders(), p1.effective_graphics().unwrap())
                .unwrap()
                .1,
            super::super::host::sidecar::frag_coverage_entry_of(p4.shaders(), p4.effective_graphics().unwrap())
                .unwrap()
                .1,
        ],
    );
    assert_eq!(ops.get_sidecar(&ps_alias).as_deref(), Some(cov_two.as_slice()));

    let raw_vs = test_shader("vertex", "heal_vs");
    let raw_ps = test_shader("pixel", "heal_ps");
    let warm_plan = plan_gpl_binary_prewarm(
        vec![make_ms(1, &raw_vs, &raw_ps), make_ms(4, &raw_vs, &raw_ps)],
        &HashSet::new(),
        &caps,
        &ops,
        1,
        GplPrewarmScope::FullCorpus,
    );
    assert_eq!(warm_plan.frag_jobs, 0);
    assert!(warm_plan.healed_ps_aliases.is_empty());
    assert!(raw_vs.translated.get().is_none() && raw_ps.translated.get().is_none(), "covered ps_alias resolves 0 shaders");

    ops.remove_alias(&ps_alias);
    let heal_plan = plan_gpl_binary_prewarm(
        vec![p1.clone(), p4.clone()],
        &HashSet::new(),
        &caps,
        &ops,
        1,
        GplPrewarmScope::FullCorpus,
    );
    assert_eq!(heal_plan.frag_jobs, 0, "2-of-2 stored heals ps_alias with 0 frag jobs");
    assert_eq!(heal_plan.healed_ps_aliases.len(), 1);
    apply_gpl_binary_plan(heal_plan, &ops);
    assert_eq!(ops.alias_keys(&ps_alias).unwrap().len(), 2);
    assert_eq!(ops.get_sidecar(&ps_alias).as_deref(), Some(cov_two.as_slice()));

    let growth_plan = plan_gpl_binary_prewarm(
        vec![p1.clone(), p4.clone(), p8.clone()],
        &HashSet::new(),
        &caps,
        &ops,
        1,
        GplPrewarmScope::FullCorpus,
    );
    assert_eq!(growth_plan.frag_jobs, 1, "catalog growth skips v1/v2 and compiles only v3");
    for p in &growth_plan.ordered {
        p.run_stage_prewarm(&ops);
    }
    let keys_three = ops.alias_keys(&ps_alias).expect("catalog growth re-binds all 3 keys");
    assert_eq!(keys_three.len(), 3);
    assert!(keys_three.contains(&s1) && keys_three.contains(&s4) && keys_three.contains(&s8));
    let cov_three = super::super::host::sidecar::frag_ps_coverage_sidecar(
        Some(&ps_name("heal_ps")),
        vec![
            super::super::host::sidecar::frag_coverage_entry_of(p1.shaders(), p1.effective_graphics().unwrap())
                .unwrap()
                .1,
            super::super::host::sidecar::frag_coverage_entry_of(p4.shaders(), p4.effective_graphics().unwrap())
                .unwrap()
                .1,
            super::super::host::sidecar::frag_coverage_entry_of(p8.shaders(), p8.effective_graphics().unwrap())
                .unwrap()
                .1,
        ],
    );
    assert_eq!(ops.get_sidecar(&ps_alias).as_deref(), Some(cov_three.as_slice()));

    let fail_ops = FakeStageOps::new();
    fail_ops.fail_frag_alias(s4);
    let fail_plan = plan_gpl_binary_prewarm(
        vec![p1.clone(), p4.clone()],
        &HashSet::new(),
        &caps,
        &fail_ops,
        1,
        GplPrewarmScope::FullCorpus,
    );
    for p in &fail_plan.ordered {
        p.run_stage_prewarm(&fail_ops);
    }
    assert!(!fail_ops.has_alias(&ps_alias), "variant failure must never bind ps_alias");

    let dedup_ops = FakeStageOps::new();
    let shared_key = [0xABu8; 32];
    dedup_ops.override_frag_key(s1, shared_key);
    dedup_ops.override_frag_key(s4, shared_key);
    let dedup_plan = plan_gpl_binary_prewarm(
        vec![p1, p4],
        &HashSet::new(),
        &caps,
        &dedup_ops,
        1,
        GplPrewarmScope::FullCorpus,
    );
    assert_eq!(dedup_plan.frag_jobs, 2);
    for p in &dedup_plan.ordered {
        p.run_stage_prewarm(&dedup_ops);
    }
    assert_eq!(
        dedup_ops.alias_keys(&ps_alias),
        Some(vec![shared_key]),
        "two distinct variants returning the same ContentKey still bind when covered_variants == 2"
    );
    assert_eq!(dedup_ops.get_sidecar(&ps_alias).as_deref(), Some(cov_two.as_slice()));
}

#[test]
fn startup_bake_with_stale_or_partial_ps_sidecar_is_not_falsely_deferred() {
    let caps = gpl_caps();
    let vs_a = test_shader("vertex", "bake_stale_vs_a");
    let vs_b = test_shader("vertex", "bake_stale_vs_b");
    let bake_ps = test_shader("pixel", crate::draw::BAKE_PIXEL_SHADERS[0]);
    let bake_a = test_gfx(&vs_a, Some(&bake_ps), 1, 3);
    let bake_b = test_gfx(&vs_b, Some(&bake_ps), 1, 3);

    let mode = vesuvite_gpu_abi::identity::CacheModeSet::EMPTY;
    let pre_b = super::super::host::sidecar::PreRastRequestKey::of(
        bake_b.shaders(),
        bake_b.effective_graphics().unwrap(),
        &caps,
    )
    .unwrap();
    let ps_alias = super::super::host::sidecar::frag_ps_alias(Some(bake_ps.name()), mode);
    let partial_cov = super::super::host::sidecar::frag_ps_coverage_sidecar(
        Some(bake_ps.name()),
        vec![
            super::super::host::sidecar::frag_coverage_entry_of(
                bake_a.shaders(),
                bake_a.effective_graphics().unwrap(),
            )
            .unwrap()
            .1,
        ],
    );

    let ops = FakeStageOps::new();
    ops.insert_exact_alias(AliasKind::Gpl, &bake_a);
    ops.insert_alias(super::super::host::sidecar::pre_stage_alias(&pre_b, mode));
    ops.insert_alias(ps_alias);
    ops.bind_keys(&ps_alias, &[ps_alias], &partial_cov);

    let stale_plan = plan_gpl_binary_prewarm(
        vec![bake_a.clone(), bake_b.clone()],
        &HashSet::new(),
        &caps,
        &ops,
        1,
        GplPrewarmScope::BoundedStartup,
    );
    assert!(
        stale_plan.ordered.iter().any(|p| Arc::ptr_eq(p, &bake_b)),
        "bake B must not be deferred without its exact binary alias"
    );
    assert!(
        !stale_plan.deferred.iter().any(|p| Arc::ptr_eq(p, &bake_b)),
        "bake B must stay out of deferred when only stage aliases exist"
    );
    assert!(bounded_startup_needs_queue(&bake_b, false, |a| ops.has_alias(a)));

    let full_cov = super::super::host::sidecar::frag_ps_coverage_sidecar(
        Some(bake_ps.name()),
        vec![
            super::super::host::sidecar::frag_coverage_entry_of(
                bake_a.shaders(),
                bake_a.effective_graphics().unwrap(),
            )
            .unwrap()
            .1,
            super::super::host::sidecar::frag_coverage_entry_of(
                bake_b.shaders(),
                bake_b.effective_graphics().unwrap(),
            )
            .unwrap()
            .1,
        ],
    );
    ops.bind_keys(&ps_alias, &[ps_alias], &full_cov);

    let stage_only_plan = plan_gpl_binary_prewarm(
        vec![bake_a.clone(), bake_b.clone()],
        &HashSet::new(),
        &caps,
        &ops,
        1,
        GplPrewarmScope::BoundedStartup,
    );
    assert!(
        stage_only_plan.ordered.iter().any(|p| Arc::ptr_eq(p, &bake_b)),
        "shared startup coverage predicate requires exact bake alias even with full stage coverage"
    );
    assert!(bounded_startup_needs_queue(&bake_b, false, |a| ops.has_alias(a)));

    ops.insert_exact_alias(AliasKind::Gpl, &bake_b);
    assert_eq!(
        bounded_startup_decision(&bake_b, false, |a| ops.has_alias(a)),
        BoundedStartupDecision::Restore
    );

    let covered_plan = plan_gpl_binary_prewarm(
        vec![bake_a, bake_b.clone()],
        &HashSet::new(),
        &caps,
        &ops,
        1,
        GplPrewarmScope::BoundedStartup,
    );
    assert_eq!(covered_plan.warm_startup_hits, 2, "both bakes restore from their exact binary aliases");
    assert!(covered_plan.ordered.iter().any(|p| Arc::ptr_eq(p, &bake_b)));
    assert!(covered_plan.deferred.is_empty(), "a restored startup bake is never left to its first draw");
}

#[test]
fn producer_translation_failure_withholds_ps_alias_certification() {
    let caps = gpl_caps();
    let vs_ok = translated_test_shader(
        "vertex",
        "taint_make_vs_ok",
        vesuvite_shader::emit_spirv::SpirvCapabilities::default(),
    );
    let vs_failed = test_shader("vertex", "taint_make_vs_failed");
    let _ = vs_failed.translated.set(None);
    let ps = translated_test_shader(
        "pixel",
        "taint_make_ps",
        vesuvite_shader::emit_spirv::SpirvCapabilities::default(),
    );
    let job_ok = test_gfx(&vs_ok, Some(&ps), 1, 3);
    let job_failed = test_gfx(&vs_failed, Some(&ps), 1, 3);
    let ps_alias = super::super::host::sidecar::frag_ps_alias(
        Some(&ps_name("taint_make_ps")),
        vesuvite_gpu_abi::identity::CacheModeSet::EMPTY,
    );

    let ops = FakeStageOps::new();
    let plan = plan_gpl_binary_prewarm(
        vec![job_ok.clone(), job_failed.clone()],
        &HashSet::new(),
        &caps,
        &ops,
        1,
        GplPrewarmScope::FullCorpus,
    );
    assert!(plan.healed_ps_aliases.is_empty());
    assert_eq!(plan.frag_jobs, 2);
    for p in &plan.ordered {
        p.run_stage_prewarm(&ops);
    }
    assert!(
        !ops.has_alias(&ps_alias),
        "failed producer translation must withhold ps_alias certification even when frag precompile returns keys"
    );

    let heal_plan = plan_gpl_binary_prewarm(
        vec![job_ok, job_failed],
        &HashSet::new(),
        &caps,
        &ops,
        1,
        GplPrewarmScope::FullCorpus,
    );
    assert!(
        heal_plan.healed_ps_aliases.is_empty(),
        "already-stored stage aliases must not heal ps_alias while a producer translation failed"
    );
}

#[test]
fn gpl_binary_bounded_warm_boot_restores_cached_drawn_and_dispatched_at_hold() {
    let caps = gpl_caps();
    assert_eq!(gpl_prewarm_scope(true, false), GplPrewarmScope::BoundedStartup);
    assert_eq!(gpl_prewarm_scope(true, true), GplPrewarmScope::FullCorpus);
    assert_eq!(gpl_prewarm_scope(false, false), GplPrewarmScope::FullCorpus);
    assert_eq!(gpl_prewarm_scope(false, true), GplPrewarmScope::FullCorpus);

    let drawn_vs = test_shader("vertex", "zero_warm_drawn_vs");
    let drawn_ps = test_shader("pixel", "zero_warm_drawn_ps");
    let bake_vs = test_shader("vertex", "zero_warm_bake_vs");
    let bake_ps = test_shader("pixel", crate::draw::BAKE_PIXEL_SHADERS[0]);
    let undrawn_vs = test_shader("vertex", "zero_warm_undrawn_vs");
    let undrawn_ps = test_shader("pixel", "zero_warm_undrawn_ps");
    let drawn_cs = test_shader("compute", "zero_warm_drawn_cs");
    let undrawn_cs = test_shader("compute", "zero_warm_undrawn_cs");

    let drawn_gfx = test_gfx(&drawn_vs, Some(&drawn_ps), 1, 3);
    let quad_gfx = Arc::new(Pending::quad_of(&drawn_gfx));
    let bake_gfx = test_gfx(&bake_vs, Some(&bake_ps), 1, 3);
    let undrawn_gfx = test_gfx(&undrawn_vs, Some(&undrawn_ps), 1, 3);
    let drawn_comp = Arc::new(crate::pipeline::interface::tests::pending(vec![drawn_cs], None));
    let undrawn_comp = Arc::new(crate::pipeline::interface::tests::pending(vec![undrawn_cs], None));

    let drawn: HashSet<String> = [drawn_gfx.key().to_owned(), drawn_comp.key().to_owned()].into();
    let jobs = vec![
        drawn_gfx.clone(),
        quad_gfx.clone(),
        bake_gfx.clone(),
        undrawn_gfx.clone(),
        drawn_comp.clone(),
        undrawn_comp.clone(),
    ];

    let cold_ops = FakeStageOps::new();
    assert!(bounded_startup_needs_queue(&drawn_gfx, true, |a| cold_ops.has_alias(a)));
    assert!(bounded_startup_needs_queue(&quad_gfx, false, |a| cold_ops.has_alias(a)));
    assert!(bounded_startup_needs_queue(&bake_gfx, false, |a| cold_ops.has_alias(a)));
    assert!(!bounded_startup_needs_queue(&undrawn_gfx, false, |a| cold_ops.has_alias(a)));
    assert!(bounded_startup_needs_queue(&drawn_comp, true, |a| cold_ops.has_alias(a)));
    assert!(!bounded_startup_needs_queue(&undrawn_comp, false, |a| cold_ops.has_alias(a)));

    let cold_plan = plan_gpl_binary_prewarm(
        jobs.clone(),
        &drawn,
        &caps,
        &cold_ops,
        1,
        GplPrewarmScope::BoundedStartup,
    );
    assert_eq!(
        cold_plan.drawn_jobs, 4,
        "cold boot queues missing drawn gfx + quad + startup bake + dispatched compute"
    );
    assert_eq!(cold_plan.compute_jobs, 0, "dispatched compute is one full job, never a stage job too");
    assert_eq!(cold_plan.pre_rast_jobs, 0);
    assert_eq!(cold_plan.frag_jobs, 0);
    assert_eq!(cold_plan.ordered.len(), 4);

    let warm_ops = FakeStageOps::new();
    let mode = warm_ops.cache_mode();
    for p in [&drawn_gfx, &quad_gfx, &bake_gfx] {
        warm_ops.insert_exact_alias(AliasKind::Gpl, p);
    }
    warm_ops.insert_compute_alias(super::super::host::sidecar::alias_of_pending(
        drawn_comp.key(),
        drawn_comp.shaders(),
        None,
        false,
        mode,
    ));

    for p in [&drawn_gfx, &quad_gfx, &bake_gfx, &drawn_comp] {
        assert_eq!(
            bounded_startup_decision(p, drawn.contains(p.key()), |a| warm_ops.has_alias(a)),
            BoundedStartupDecision::Restore,
            "warm store must restore {}",
            p.key()
        );
        assert!(bounded_startup_needs_queue(p, drawn.contains(p.key()), |a| warm_ops.has_alias(a)));
    }
    for p in [&undrawn_gfx, &undrawn_comp] {
        assert!(!bounded_startup_needs_queue(p, false, |a| warm_ops.has_alias(a)));
    }

    let warm_plan = plan_gpl_binary_prewarm(
        jobs.clone(),
        &drawn,
        &caps,
        &warm_ops,
        1,
        GplPrewarmScope::BoundedStartup,
    );
    assert_eq!(warm_plan.compute_jobs, 0);
    assert_eq!(warm_plan.pre_rast_jobs, 0);
    assert_eq!(warm_plan.frag_jobs, 0);
    assert_eq!(warm_plan.warm_startup_hits, 4, "warm startup must record exact alias hits");
    let ordered_keys: HashSet<String> = warm_plan.ordered.iter().map(|p| p.key().to_owned()).collect();
    assert_eq!(
        ordered_keys,
        HashSet::from([
            drawn_gfx.key().to_owned(),
            quad_gfx.key().to_owned(),
            bake_gfx.key().to_owned(),
            drawn_comp.key().to_owned(),
        ]),
        "warm boot restores every cached drawn, quad, lasting and dispatched pipeline at the hold"
    );
    assert_eq!(warm_plan.ordered.len(), 4);
    assert!(
        warm_plan.ordered.iter().all(|p| p.stage_prewarm.is_none()),
        "dispatched compute must not also get a compute_stage job"
    );
    let deferred_keys: HashSet<String> = warm_plan.deferred.iter().map(|p| p.key().to_owned()).collect();
    assert_eq!(
        deferred_keys,
        HashSet::from([undrawn_gfx.key().to_owned(), undrawn_comp.key().to_owned()])
    );

    let undrawn_only_cold = plan_gpl_binary_prewarm(
        vec![undrawn_gfx.clone(), undrawn_comp.clone()],
        &HashSet::new(),
        &caps,
        &cold_ops,
        1,
        GplPrewarmScope::BoundedStartup,
    );
    assert!(undrawn_only_cold.ordered.is_empty());
    assert_eq!(
        undrawn_only_cold.warm_startup_hits, 0,
        "nonempty undrawn-only cold catalog must not signal warm startup"
    );

    let full_plan = plan_gpl_binary_prewarm(
        vec![drawn_gfx.clone(), quad_gfx.clone()],
        &drawn,
        &caps,
        &warm_ops,
        1,
        GplPrewarmScope::FullCorpus,
    );
    assert_eq!(full_plan.drawn_jobs, 2, "FullCorpus retains existing hot_ordered drawn + quad behavior");
}

#[test]
fn binary_store_trusted_keys_rejects_dual_src_changes_despite_stale_ps_alias() {
    use super::super::host::sidecar::{self, FragRequestKey, PreRastRequestKey};
    use vesuvite_gpu_abi::identity::CacheModeSet;

    let vs_bytes = sidecar::test_containers::minimal_vs_container();
    let ps_bytes = sidecar::test_containers::minimal_ps_dual_target_container();
    let vs = Arc::new(Shader {
        stage: "vertex",
        hash: "trust_rule_vs_01".to_owned(),
        container: Arc::new(vs_bytes),
        translated: OnceLock::new(),
        quad: OnceLock::new(),
        dual_src: OnceLock::new(),
        quad_dual_src: OnceLock::new(),
        under: crate::pipeline::interface::tests::on_records("vertex", &"trust_rule_vs_01"),
    });
    let ps = Arc::new(Shader {
        stage: "pixel",
        hash: "trust_rule_ps_01".to_owned(),
        container: Arc::new(ps_bytes.clone()),
        translated: OnceLock::new(),
        quad: OnceLock::new(),
        dual_src: OnceLock::new(),
        quad_dual_src: OnceLock::new(),
        under: crate::pipeline::interface::tests::on_records("pixel", &"trust_rule_ps_01"),
    });

    let mut g_plain = GraphicsState::default();
    g_plain.topology = 3;
    g_plain.targets.num_render_targets = 1;
    g_plain.targets.rt_formats[0] = vesuvite_gpu_abi::DxgiFormat(28);
    let plain = Arc::new(crate::pipeline::interface::tests::pending(vec![vs.clone(), ps.clone()], Some(Box::new(g_plain.clone()))));

    let mut g_dual = g_plain;
    g_dual.blend.render_target[0] = vesuvite_gpu_abi::RenderTargetBlendDesc {
        blend_enable: 1,
        src_blend: 2,
        dest_blend: 17,
        blend_op: 1,
        src_blend_alpha: 2,
        dest_blend_alpha: 1,
        blend_op_alpha: 1,
        logic_op: 4,
        render_target_write_mask: 0xf,
        ..Default::default()
    };
    let dual = Arc::new(crate::pipeline::interface::tests::pending(vec![vs, ps], Some(Box::new(g_dual))));

    let caps = super::super::host::active_device_caps();
    let mode = CacheModeSet::EMPTY;
    let pre = PreRastRequestKey::of(plain.shaders(), plain.effective_graphics().unwrap(), &caps).unwrap();
    let frag = FragRequestKey::of(plain.shaders(), plain.effective_graphics().unwrap(), false).unwrap();
    let stored = FakeStageOps::new();
    assert_eq!(stored.insert_pre_stage(&plain, &caps), sidecar::pre_stage_alias(&pre, mode));
    assert_eq!(stored.insert_frag_stage(&plain), sidecar::frag_stage_alias(&frag, mode));
    stored.insert_alias(sidecar::frag_ps_alias(frag.ps_hash.as_deref(), mode));

    let trusted = binary_store_trusted_keys(&[plain.clone(), dual.clone()], mode, &stored);
    assert!(trusted.contains(plain.key()));
    assert!(!trusted.contains(dual.key()), "dual-src change must not inherit stale frag_ps_alias trust");
}

#[test]
fn bounded_startup_defers_only_undispatched_compute() {
    let caps = gpl_caps();
    let ops = FakeStageOps::new();
    let dispatched = Arc::new(crate::pipeline::interface::tests::pending(vec![test_shader("compute", "defer_cs_dispatched")], None));
    let undispatched = Arc::new(crate::pipeline::interface::tests::pending(vec![test_shader("compute", "defer_cs_undispatched")], None));
    let drawn: HashSet<String> = [dispatched.key().to_owned()].into();
    let jobs = vec![dispatched.clone(), undispatched.clone()];

    let plan = plan_gpl_binary_prewarm(
        jobs.clone(),
        &drawn,
        &caps,
        &ops,
        1,
        GplPrewarmScope::BoundedStartup,
    );
    assert_eq!(plan.ordered.len(), 1, "dispatched cold compute is one full job");
    assert!(Arc::ptr_eq(&plan.ordered[0], &dispatched));
    assert_eq!(plan.compute_jobs, 0, "dispatched cold compute is never compiled again as a stage job");
    assert_eq!(plan.warm_startup_hits, 0);
    assert_eq!(plan.deferred.len(), 1);
    assert!(Arc::ptr_eq(&plan.deferred[0], &undispatched));

    let full = plan_gpl_binary_prewarm(jobs, &drawn, &caps, &ops, 1, GplPrewarmScope::FullCorpus);
    assert_eq!(full.compute_jobs, 2, "FullCorpus makes every compute as a retained executable");
    assert_eq!(key_set(&full.ordered), key_set([&dispatched, &undispatched]));
    assert!(full.ordered.iter().all(|p| p.stage_prewarm.is_none()), "never a throwaway compute stage job");
    assert!(full.deferred.is_empty(), "no compute is left to its first dispatch");
}

#[test]
fn bounded_startup_decision_restores_cached_alias() {
    let ops = FakeStageOps::new();
    let mode = ops.cache_mode();
    let vs = test_shader("vertex", "restore_decision_vs");
    let ps = test_shader("pixel", "restore_decision_ps");
    let cached_gfx = test_gfx(&vs, Some(&ps), 1, 3);
    let cold_gfx = test_gfx(&vs, Some(&ps), 2, 3);
    let cached_comp = Arc::new(crate::pipeline::interface::tests::pending(vec![test_shader("compute", "restore_decision_cs")], None));
    ops.insert_exact_alias(AliasKind::Gpl, &cached_gfx);
    ops.insert_compute_alias(super::super::host::sidecar::alias_of_pending(
        cached_comp.key(),
        cached_comp.shaders(),
        None,
        false,
        mode,
    ));

    for p in [&cached_gfx, &cached_comp] {
        assert_eq!(
            bounded_startup_decision(p, true, |a| ops.has_alias(a)),
            BoundedStartupDecision::Restore
        );
        assert!(bounded_startup_needs_queue(p, true, |a| ops.has_alias(a)));
    }
    assert_eq!(
        bounded_startup_decision(&cold_gfx, true, |a| ops.has_alias(a)),
        BoundedStartupDecision::Queue
    );
    for p in [&cached_gfx, &cold_gfx, &cached_comp] {
        assert_eq!(
            bounded_startup_decision(p, false, |a| ops.has_alias(a)),
            BoundedStartupDecision::SkipIrrelevant
        );
        assert!(!bounded_startup_needs_queue(p, false, |a| ops.has_alias(a)));
    }
}

#[test]
fn warm_keeps_drawn_graphics_resident() {
    assert!(keeps_after_warm(false, false, false, true));
    assert!(keeps_after_warm(true, false, false, false));
    assert!(keeps_after_warm(false, true, false, false));
    assert!(keeps_after_warm(false, false, true, false));
    assert!(!keeps_after_warm(false, false, false, false));

    let vs = test_shader("vertex", "resident_drawn_vs");
    let ps = test_shader("pixel", "resident_drawn_ps");
    let drawn_gfx = test_gfx(&vs, Some(&ps), 1, 3);
    drawn_gfx.asked.store(u64::MAX, Ordering::Relaxed);
    drawn_gfx.queue_state.store(MAKING, Ordering::Relaxed);
    assert!(!drawn_gfx.release_if_unasked(keeps_after_warm(false, false, false, true)));
    assert!(!drawn_gfx.warmed.load(Ordering::Relaxed));
    assert_eq!(drawn_gfx.queue_state.load(Ordering::Relaxed), MAKING);
}

#[test]
fn start_or_claim_inline_leaves_nothing_for_a_parked_worker() {
    let _counters = global_counters();
    let queue = Arc::new(Mutex::new(Queue::new()));
    let avail = Arc::new(Condvar::new());
    let stop = Arc::new(AtomicBool::new(false));
    let (got_tx, got_rx) = std::sync::mpsc::channel();
    let (entered_tx, entered_rx) = std::sync::mpsc::channel();
    let worker = {
        let (queue, avail, stop) = (Arc::clone(&queue), Arc::clone(&avail), Arc::clone(&stop));
        std::thread::spawn(move || {
            let (foreground, background_busy) = (AtomicU64::new(0), AtomicUsize::new(0));
            let announced = AtomicBool::new(false);
            while let Some((job, _)) = next_for_worker_in(
                &queue,
                &avail,
                1,
                1,
                || {
                    if !announced.swap(true, Ordering::AcqRel) {
                        entered_tx.send(()).expect("worker entered");
                    }
                    !stop.load(Ordering::Acquire)
                },
                &foreground,
                &background_busy,
                |holding| holding,
                |_| {},
            ) {
                got_tx.send(job).expect("job received");
            }
        })
    };
    entered_rx.recv_timeout(Duration::from_secs(5)).expect("worker parked");

    let p = pending("vertex", "claim_inline_p");
    assert_eq!(queue.lock().unwrap().push(&p, REQUESTED), Some(true), "staged as asked, nothing woken");
    assert!(matches!(start_or_claim_in(&queue, &avail, &p, ClaimPolicy::Inline), Started::Inline));
    assert_eq!(p.queue_state.load(Ordering::Acquire), MAKING);
    assert!(
        matches!(got_rx.recv_timeout(Duration::from_millis(200)), Err(std::sync::mpsc::RecvTimeoutError::Timeout)),
        "an inline claim must leave nothing for a parked worker"
    );

    let fresh = pending("vertex", "claim_inline_fresh");
    assert_eq!(fresh.queue_state.load(Ordering::Acquire), NOT_QUEUED);
    let before = counts_waiting();
    assert!(matches!(start_or_claim_in(&queue, &avail, &fresh, ClaimPolicy::Inline), Started::Inline));
    assert_eq!(fresh.queue_state.load(Ordering::Acquire), MAKING);
    assert_eq!(counts_waiting(), before + 1, "an unstaged pipeline claimed inline counts as one waiting");
    assert!(
        matches!(got_rx.recv_timeout(Duration::from_millis(200)), Err(std::sync::mpsc::RecvTimeoutError::Timeout)),
        "a fresh inline claim must not wake a parked worker"
    );
    ClaimedJobGuard::for_inline(&fresh).finish_normal();
    assert_eq!(counts_waiting(), before);

    let q = pending("vertex", "claim_inline_q");
    assert!(matches!(start_or_claim_in(&queue, &avail, &q, ClaimPolicy::Worker), Started::Worker));
    let got = got_rx.recv_timeout(Duration::from_secs(5)).expect("the worker takes the queued pipeline");
    assert!(Arc::ptr_eq(&got, &q));
    COUNTS.lock().unwrap_or_else(|e| e.into_inner()).waiting -= 1;

    stop.store(true, Ordering::Release);
    drop(queue.lock().unwrap_or_else(|e| e.into_inner()));
    avail.notify_all();
    worker.join().expect("join parked worker");
}

fn preload_thread(
    ending: &Arc<AtomicBool>,
    claims: &Arc<AtomicUsize>,
    log: &Arc<Mutex<Vec<&'static str>>>,
    gate: Option<(std::sync::mpsc::Sender<()>, std::sync::mpsc::Receiver<()>)>,
) -> (std::thread::JoinHandle<()>, std::sync::mpsc::Receiver<()>) {
    let (ending, claims, log) = (Arc::clone(ending), Arc::clone(claims), Arc::clone(log));
    let (done_tx, done_rx) = std::sync::mpsc::channel();
    let handle = std::thread::spawn(move || {
        let (save_log, flush_log, end_log) = (Arc::clone(&log), Arc::clone(&log), Arc::clone(&log));
        finish_preload(
            42,
            move || save_log.lock().unwrap().push("save"),
            move || {
                if let Some((entered, go)) = gate {
                    entered.send(()).expect("flush entered");
                    go.recv_timeout(Duration::from_secs(5)).expect("window close claimed the end");
                }
                flush_log.lock().unwrap().push("flush");
                0
            },
            move || {
                let won = ending.compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire).is_ok();
                claims.fetch_add(usize::from(won), Ordering::AcqRel);
                end_log.lock().unwrap().push(if won { "end_claimed" } else { "end_already_ending" });
            },
        );
        done_tx.send(()).expect("preload finished");
    });
    (handle, done_rx)
}

#[test]
fn preload_done_racing_window_close_returns_without_exit() {
    let (ending, claims) = (Arc::new(AtomicBool::new(false)), Arc::new(AtomicUsize::new(0)));
    let log = Arc::new(Mutex::new(Vec::new()));

    let (entered_tx, entered_rx) = std::sync::mpsc::channel();
    let (go_tx, go_rx) = std::sync::mpsc::channel();
    let (handle, done) = preload_thread(&ending, &claims, &log, Some((entered_tx, go_rx)));
    entered_rx.recv_timeout(Duration::from_secs(5)).expect("preload reached its flush");
    assert!(ending.compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire).is_ok());
    claims.fetch_add(1, Ordering::AcqRel);
    log.lock().unwrap().push("window_close_claimed");
    go_tx.send(()).expect("release the flush");
    done.recv_timeout(Duration::from_secs(5)).expect("preload returns instead of blocking on the end");
    handle.join().expect("join preload");
    assert_eq!(
        *log.lock().unwrap(),
        ["save", "window_close_claimed", "flush", "end_already_ending"],
        "save, flush, then an end that sees the window close already ending"
    );
    assert_eq!(claims.load(Ordering::Acquire), 1, "the end is claimed once");

    ending.store(false, Ordering::Release);
    claims.store(0, Ordering::Release);
    log.lock().unwrap().clear();
    let (handle, done) = preload_thread(&ending, &claims, &log, None);
    done.recv_timeout(Duration::from_secs(5)).expect("preload returns");
    handle.join().expect("join preload");
    let window_close_won = ending.compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire).is_ok();
    assert!(!window_close_won, "a window close after the preload end sees it already ending");
    assert_eq!(*log.lock().unwrap(), ["save", "flush", "end_claimed"]);
    assert_eq!(claims.load(Ordering::Acquire), 1);
}

#[cfg(target_os = "linux")]
#[test]
fn preload_end_request_is_a_plain_terminate() {
    let req = preload_end_request();
    assert_eq!(req.code, 0);
    assert_eq!(req.reason, "preload done");
    assert!(!req.suspend_title);
    assert!(!req.detach_images);
}

#[cfg(target_os = "linux")]
static RACE_HOOK_CALLS: AtomicUsize = AtomicUsize::new(0);
#[cfg(target_os = "linux")]
static RACE_WINNER: Mutex<Option<vesuvite_win32_linux::ProcessEnd>> = Mutex::new(None);

#[cfg(target_os = "linux")]
fn race_hook(end: vesuvite_win32_linux::ProcessEnd) {
    RACE_HOOK_CALLS.fetch_add(1, Ordering::AcqRel);
    *RACE_WINNER.lock().unwrap_or_else(|e| e.into_inner()) = Some(end);
}

/// Child of [`preload_done_real_seam_race_in_subprocess`]: the real process-end seam with a hook that returns instead of exiting.
#[cfg(target_os = "linux")]
#[test]
fn preload_done_real_seam_race_child() {
    use vesuvite_win32_linux::{EndRequested, ProcessEnd, request_process_end, set_process_end_hook};
    use std::sync::mpsc;

    let Ok(mode) = std::env::var("VSV_PRELOAD_RACE_CHILD") else {
        return;
    };
    let window = ProcessEnd::window_closed("test window close");
    let window_first = match mode.as_str() {
        "window_wins" => true,
        "preload_wins" => false,
        other => panic!("unknown VSV_PRELOAD_RACE_CHILD mode {other:?}"),
    };
    set_process_end_hook(race_hook);

    let (release_end_tx, release_end_rx) = mpsc::channel::<()>();
    let (end_result_tx, end_result_rx) = mpsc::channel::<EndRequested>();
    let (joined_tx, joined_rx) = mpsc::channel::<()>();
    let preload = std::thread::spawn(move || {
        finish_preload(
            42,
            || {},
            || 0,
            move || {
                release_end_rx.recv_timeout(Duration::from_secs(5)).expect("the racing close released the end");
                end_result_tx.send(preload_request_end_linux()).expect("end result");
            },
        );
        joined_tx.send(()).expect("preload finished");
    });

    let (window_result, preload_result) = if window_first {
        let window_result = request_process_end(window);
        release_end_tx.send(()).expect("release the preload end");
        let preload_result = end_result_rx.recv_timeout(Duration::from_secs(5)).expect("preload end result");
        (window_result, preload_result)
    } else {
        release_end_tx.send(()).expect("release the preload end");
        let preload_result = end_result_rx.recv_timeout(Duration::from_secs(5)).expect("preload end result");
        (request_process_end(window), preload_result)
    };
    joined_rx.recv_timeout(Duration::from_secs(5)).expect("the preload thread returns instead of exiting");
    preload.join().expect("join preload");

    let (won, lost, winner) = if window_first {
        (window_result, preload_result, window)
    } else {
        (preload_result, window_result, preload_end_request())
    };
    assert_eq!(won, EndRequested::Started);
    assert_eq!(lost, EndRequested::AlreadyEnding);
    assert_eq!(RACE_HOOK_CALLS.load(Ordering::Acquire), 1, "the hook runs once, for the winning claim");
    assert_eq!(*RACE_WINNER.lock().unwrap_or_else(|e| e.into_inner()), Some(winner));
    println!("VSV_PRELOAD_RACE_OK:{mode}");
}

#[cfg(target_os = "linux")]
#[test]
fn preload_done_real_seam_race_in_subprocess() {
    use std::process::{Command, Stdio};

    for mode in ["window_wins", "preload_wins"] {
        let child = Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "pipeline::make::tests::preload_done_real_seam_race_child", "--nocapture"])
            .env("VSV_PRELOAD_RACE_CHILD", mode)
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .spawn()
            .unwrap();
        let pid = child.id() as libc::pid_t;
        let (done, finished) = std::sync::mpsc::channel();
        let reaper = std::thread::spawn(move || {
            let output = child.wait_with_output();
            let _ = done.send(());
            output
        });
        let timed_out = finished.recv_timeout(Duration::from_secs(5)).is_err();
        if timed_out {
            // SAFETY: a plain kill of the child this test spawned.
            unsafe { libc::kill(pid, libc::SIGKILL) };
        }
        let output = reaper.join().unwrap().unwrap();
        assert!(!timed_out, "the {mode} child hung instead of returning from the end request");
        let stdout = String::from_utf8_lossy(&output.stdout);
        assert!(output.status.success(), "the {mode} child failed: {:?}\n{stdout}", output.status);
        assert!(stdout.contains(&format!("VSV_PRELOAD_RACE_OK:{mode}")), "the {mode} child did not finish its checks:\n{stdout}");
    }
}

fn counts_waiting() -> u64 {
    COUNTS.lock().unwrap_or_else(|e| e.into_inner()).waiting
}

fn restore_waiting() -> u64 {
    RESTORE_WAITING.load(Ordering::Acquire)
}

fn in_flight_normal(queue: &Mutex<Queue>, avail: &Condvar, name: &str) -> Arc<Pending> {
    let p = pending("vertex", name);
    assert!(matches!(start_or_claim_in(queue, avail, &p, ClaimPolicy::Worker), Started::Worker));
    p
}

fn give_back_normal(n: u64) {
    COUNTS.lock().unwrap_or_else(|e| e.into_inner()).waiting -= n;
}

#[test]
fn restore_only_probe_miss_and_unsupported_skip_cold_compile() {
    use super::super::blobs::Probe;

    let _counters = global_counters();
    for step in [GraphicsPrewarmStep::Probe, GraphicsPrewarmStep::Compile] {
        for miss in [true, false] {
            let skipped = RESTORE_SKIPPED.load(Ordering::Relaxed);
            let probe = || if miss { Probe::Miss } else { Probe::Unsupported };
            let missed = std::cell::Cell::new(false);
            let left = restore_only_warm_step(
                step,
                probe,
                || missed.set(true),
                || panic!("a restore-only make never compiles cold ({step:?}, miss {miss})"),
            );
            assert!(!left, "nothing was restored");
            assert_eq!(missed.get(), miss, "only a miss invalidates the warmed record");
            assert_eq!(
                RESTORE_SKIPPED.load(Ordering::Relaxed),
                skipped + 1,
                "{step:?} with a {} probe is left to its first draw",
                if miss { "missed" } else { "unsupported" }
            );
        }
    }
}

#[test]
fn restore_accounting_promotion_in_flight_defer_and_unwind() {
    let _counters = global_counters();
    let (boot, w0, r0) = (BOOT.left(), counts_waiting(), restore_waiting());

    let (admitted, waiting_here) = (AtomicU64::new(0), AtomicU64::new(0));
    let mut queue = Queue::new();
    let refused = pending("vertex", "restore_refused");
    let (full_admitted, full_waiting) = (AtomicU64::new(8), AtomicU64::new(8));
    assert!(!queue.push_restore_in(&refused, true, false, &admitted, &waiting_here, 8), "refused while held");
    assert!(!queue.push_restore_in(&refused, false, true, &admitted, &waiting_here, 8), "refused at low commit");
    assert!(!queue.push_restore_in(&refused, false, false, &full_admitted, &full_waiting, 8), "refused at the cap");
    assert!(!refused.restore_only.load(Ordering::Acquire));
    assert_eq!(refused.queue_state.load(Ordering::Acquire), NOT_QUEUED);
    assert_eq!((admitted.load(Ordering::Acquire), waiting_here.load(Ordering::Acquire)), (0, 0));
    assert_eq!((full_admitted.load(Ordering::Acquire), full_waiting.load(Ordering::Acquire)), (8, 8));
    assert!(queue.pop_background_work(false, false).is_none(), "a refused restore is never listed");

    let optional = pending("vertex", "restore_admitted");
    assert!(queue.push_restore_in(&optional, false, false, &admitted, &waiting_here, 8));
    assert_eq!(optional.queue_state.load(Ordering::Acquire), RESTORE);
    assert!(optional.restore_only.load(Ordering::Acquire));
    assert_eq!(waiting_here.load(Ordering::Acquire), 1);
    assert_eq!((BOOT.left(), counts_waiting()), (boot, w0), "optional work joins neither the boot batch nor the waiting count");
    assert!(!optional.boot.load(Ordering::Acquire));
    assert_eq!(instant_warm_empty_delay(true, true, 0, BOOT.left() - boot, counts_waiting() - w0), Duration::ZERO);
    assert!(!is_bulk_warming());

    let promoted = pending("vertex", "restore_promoted");
    assert!(queue.push_restore(&promoted));
    assert_eq!(restore_waiting(), r0 + 1);
    assert_eq!(queue.push(&promoted, HOT), Some(true), "a left restore is new to the waiting count");
    assert_eq!(restore_waiting(), r0, "a RESTORE raised to HOT leaves restore accounting");
    assert!(!promoted.restore_only.load(Ordering::Acquire));

    let (deferring, avail) = (Mutex::new(Queue::new()), Condvar::new());
    let normal = in_flight_normal(&deferring, &avail, "restore_defer_normal");
    let deferred = pending("vertex", "restore_deferred");
    assert!(deferring.lock().unwrap().push_restore(&deferred));
    assert_eq!((restore_waiting(), counts_waiting()), (r0 + 1, w0 + 1));
    assert!(deferred.defer_to_first_draw_in(&deferring));
    assert_eq!((restore_waiting(), counts_waiting()), (r0, w0 + 1), "an unrelated normal job stays counted");
    assert_eq!(deferred.queue_state.load(Ordering::Acquire), NOT_QUEUED);
    assert!(deferred.warmed.load(Ordering::Acquire));
    assert_eq!(normal.queue_state.load(Ordering::Acquire), REQUESTED);
    assert!(deferring.lock().unwrap().pop_background_work(false, false).is_none(), "the stale restore entry is passed over");
    give_back_normal(1);

    let (claiming, avail) = (Mutex::new(Queue::new()), Condvar::new());
    let foreground = pending("vertex", "restore_foreground");
    assert!(claiming.lock().unwrap().push_restore(&foreground));
    assert_eq!((restore_waiting(), counts_waiting()), (r0 + 1, w0));
    assert!(matches!(start_or_claim_in(&claiming, &avail, &foreground, ClaimPolicy::Inline), Started::Inline));
    assert_eq!((restore_waiting(), counts_waiting()), (r0, w0 + 1), "a draw moves it into normal accounting");
    assert!(!foreground.restore_only.load(Ordering::Acquire));
    assert_eq!(foreground.queue_state.load(Ordering::Acquire), MAKING);
    ClaimedJobGuard::for_inline(&foreground).finish_normal();
    assert_eq!((restore_waiting(), counts_waiting()), (r0, w0));

    let (making, avail) = (Mutex::new(Queue::new()), Condvar::new());
    let in_flight = pending("vertex", "restore_in_flight");
    assert!(making.lock().unwrap().push_restore(&in_flight));
    let popped = making.lock().unwrap().pop_background_work(false, false);
    let Some(WorkerPop::Pipeline(got, accounting)) = popped else {
        panic!("a worker pops the restore in play");
    };
    assert!(Arc::ptr_eq(&got, &in_flight));
    assert!(matches!(accounting, ClaimAccounting::OptionalRestore));
    assert_eq!(in_flight.queue_state.load(Ordering::Acquire), MAKING);
    assert!(matches!(start_or_claim_in(&making, &avail, &in_flight, ClaimPolicy::Inline), Started::Worker));
    assert_eq!((restore_waiting(), counts_waiting()), (r0 + 1, w0), "joining an in-flight restore counts nothing");
    ClaimedJobGuard::for_worker_with(&in_flight, accounting).finish_normal();
    assert_eq!((restore_waiting(), counts_waiting()), (r0, w0));

    let (unwinding, avail) = (Mutex::new(Queue::new()), Condvar::new());
    let normal = in_flight_normal(&unwinding, &avail, "restore_unwind_normal");
    let unwound = pending("vertex", "restore_unwound");
    assert!(unwinding.lock().unwrap().push_restore(&unwound));
    let popped = unwinding.lock().unwrap().pop_background_work(false, false);
    let Some(WorkerPop::Pipeline(_, accounting)) = popped else {
        panic!("a worker pops the restore");
    };
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _job = ClaimedJobGuard::for_worker_with(&unwound, accounting);
        panic!("an optional restore unwinds");
    }));
    assert!(result.is_err());
    assert_eq!(restore_waiting(), r0, "an unwound restore gives back its own admission");
    assert_eq!(counts_waiting(), w0 + 1, "and never an unrelated normal job's waiting count");
    assert!(matches!(unwound.made.get(), Some(None)));
    assert_eq!(normal.queue_state.load(Ordering::Acquire), REQUESTED);
    give_back_normal(1);
    assert_eq!((BOOT.left(), counts_waiting(), restore_waiting()), (boot, w0, r0));
}

/// What the libraries of the pixel stage `hash` are grouped by.
fn ps_name(hash: &str) -> String {
    test_shader("pixel", hash).name().to_owned()
}

fn frag_key(ps_hash: &str) -> super::super::host::sidecar::FragRequestKey {
    super::super::host::sidecar::FragRequestKey {
        ps_hash: Some(ps_hash.to_owned()),
        producer: super::super::host::sidecar::FragProducer::None,
        ps_from_stage0: false,
        quad: true,
        dual_src: false,
        ms: None,
        interface: Default::default(),
    }
}

#[test]
fn quad_frag_admission_skips_existing_stage_alias_and_retries_after_hold_or_cap() {
    let _counters = global_counters();
    let vs = test_shader("vertex", "qf_vs");
    let (queue, avail) = (Mutex::new(Queue::new()), Condvar::new());
    let admit = |p: &Arc<Pending>, key: &str, alias: u8, present: bool, in_hold: bool| {
        try_admit_quad_frag_in(&queue, &avail, p, frag_key(key), [alias; 32], present, in_hold)
    };

    let stored = test_gfx(&vs, Some(&test_shader("pixel", "qf_stored_ps")), 1, 3);
    let _ = admit(&stored, "qf_stored", 1, true, false);
    assert!(stored.quad_frag_settled.load(Ordering::Acquire), "an existing stage alias settles the base");
    assert!(queue.lock().unwrap().pop_background_work(true, false).is_none(), "and queues nothing");

    let base = test_gfx(&vs, Some(&test_shader("pixel", "qf_retry_ps")), 1, 3);
    assert!(matches!(admit(&base, "qf_retry", 2, false, true), QuadFragPush::InHold));
    assert!(!base.quad_frag_settled.load(Ordering::Acquire), "a hold leaves the base to retry");

    for i in 0..QUAD_FRAG_QUEUE_CAP {
        let filler = test_gfx(&vs, Some(&test_shader("pixel", &format!("qf_fill_ps_{i}"))), 1, 3);
        assert!(matches!(admit(&filler, &format!("qf_fill_{i}"), 3, false, false), QuadFragPush::Admitted), "filler {i}");
    }
    assert!(matches!(admit(&base, "qf_retry", 2, false, false), QuadFragPush::Capped));
    assert!(!base.quad_frag_settled.load(Ordering::Acquire), "a full queue leaves the base to retry");

    let mut drained = 0;
    while queue.lock().unwrap().pop_background_work(true, false).is_some() {
        drained += 1;
    }
    assert_eq!(drained, QUAD_FRAG_QUEUE_CAP);
    assert!(
        matches!(admit(&base, "qf_retry", 2, false, false), QuadFragPush::Admitted),
        "the refused attempts left the key out of the seen set"
    );
    assert!(base.quad_frag_settled.load(Ordering::Acquire));
    assert!(matches!(admit(&base, "qf_retry", 2, false, false), QuadFragPush::AlreadySeen));
}

fn unbuildable_quad(name: &str) -> Arc<Pending> {
    let caps = vesuvite_shader::emit_spirv::SpirvCapabilities::default();
    let vs = translated_test_shader("vertex", &format!("{name}_vs"), caps);
    let ps = translated_test_shader("pixel", &format!("{name}_ps"), caps);
    ps.note_refused(true, false, "helper lanes");
    let quad = Arc::new(Pending::quad_of(&test_gfx(&vs, Some(&ps), 1, 3)));
    assert!(quad.is_refused());
    quad
}

#[test]
fn a_quad_variant_left_out_is_settled_at_its_creation_and_never_queued() {
    let _counters = global_counters();
    let (queue, avail) = (Mutex::new(Queue::new()), Condvar::new());
    let before = counts_snapshot();
    let quad = unbuildable_quad("ub_unqueued");
    assert!(matches!(quad.made.get(), Some(None)) && quad.why_left_out().is_some());
    for policy in [ClaimPolicy::Inline, ClaimPolicy::Worker] {
        assert!(matches!(start_or_claim_in(&queue, &avail, &quad, policy), Started::Made));
    }
    queue_at(&quad, HOT);
    assert_eq!(quad.queue_state.load(Ordering::Acquire), NOT_QUEUED);
    let after = counts_snapshot();
    assert_eq!((after.waiting, after.finished), (before.waiting, before.finished));
}

fn blocks_on_queue_lock<R: Send>(queue: &Mutex<Queue>, f: impl FnOnce() -> R + Send) -> R {
    let held = queue.lock().unwrap();
    std::thread::scope(|s| {
        let (tx, rx) = std::sync::mpsc::channel();
        let handle = s.spawn(move || tx.send(f()).expect("result"));
        assert!(
            matches!(rx.recv_timeout(Duration::from_millis(150)), Err(std::sync::mpsc::RecvTimeoutError::Timeout)),
            "the call must wait for the queue lock"
        );
        drop(held);
        let result = rx.recv_timeout(Duration::from_secs(5)).expect("the call finishes once the lock is free");
        handle.join().expect("join");
        result
    })
}

#[test]
fn waiter_published_before_worker_pop_and_first_ask_serializes_with_release() {
    let _counters = global_counters();
    let queue = Arc::new(Mutex::new(Queue::new()));
    let avail = Arc::new(Condvar::new());
    let stop = Arc::new(AtomicBool::new(false));
    let (seen_tx, seen_rx) = std::sync::mpsc::channel();
    let (entered_tx, entered_rx) = std::sync::mpsc::channel();
    let worker = {
        let (queue, avail, stop) = (Arc::clone(&queue), Arc::clone(&avail), Arc::clone(&stop));
        std::thread::spawn(move || {
            let (foreground, background_busy) = (AtomicU64::new(0), AtomicUsize::new(0));
            let announced = AtomicBool::new(false);
            while let Some((job, _)) = next_for_worker_in(
                &queue,
                &avail,
                1,
                1,
                || {
                    if !announced.swap(true, Ordering::AcqRel) {
                        entered_tx.send(()).expect("worker entered");
                    }
                    !stop.load(Ordering::Acquire)
                },
                &foreground,
                &background_busy,
                |holding| holding,
                |_| {},
            ) {
                let seen = (job.title_waiting.load(Ordering::Acquire), job.waited_in_play.load(Ordering::Acquire));
                seen_tx.send(seen).expect("seen");
            }
        })
    };
    entered_rx.recv_timeout(Duration::from_secs(5)).expect("worker parked");

    let p = pending("vertex", "waiter_published");
    let waiter = TitleWaiting::enter(&p);
    assert_eq!(p.title_waiting.load(Ordering::Acquire), 1);
    assert!(p.waited_in_play.load(Ordering::Acquire));
    assert!(matches!(start_or_claim_in(&queue, &avail, &p, ClaimPolicy::Worker), Started::Worker));
    let seen = seen_rx.recv_timeout(Duration::from_secs(5)).expect("the worker pops it");
    assert_eq!(seen, (1, true), "the worker finds the waiter already published");
    drop(waiter);
    assert_eq!(p.title_waiting.load(Ordering::Acquire), 0);
    assert!(p.waited_in_play.load(Ordering::Acquire), "a waiter that left still marks the make as waited in play");
    give_back_normal(1);

    stop.store(true, Ordering::Release);
    drop(queue.lock().unwrap_or_else(|e| e.into_inner()));
    avail.notify_all();
    worker.join().expect("join parked worker");

    let ask_wins = Mutex::new(Queue::new());
    let asked = pending("vertex", "first_ask_wins");
    asked.queue_state.store(MAKING, Ordering::Release);
    asked.asked.store(u64::MAX, Ordering::Release);
    asked.waited_in_play.store(true, Ordering::Release);
    assert!(blocks_on_queue_lock(&ask_wins, || record_first_ask_in(&ask_wins, &asked, 7)));
    assert_eq!(asked.asked.load(Ordering::Acquire), 7);
    assert!(!asked.release_if_unasked_in(&ask_wins, false), "a first ask refuses the release");
    assert!(asked.waited_in_play.load(Ordering::Acquire));
    assert_eq!(asked.queue_state.load(Ordering::Acquire), MAKING);

    let release_wins = Mutex::new(Queue::new());
    let released = pending("vertex", "release_wins");
    assert!(matches!(start_or_claim_in(&release_wins, &avail, &released, ClaimPolicy::Inline), Started::Inline));
    assert_eq!(released.maker.load(Ordering::Acquire), MAKER_TITLE, "an inline claim records the title as its maker");
    give_back_normal(1);
    released.asked.store(u64::MAX, Ordering::Release);
    released.waited_in_play.store(true, Ordering::Release);
    assert!(blocks_on_queue_lock(&release_wins, || released.release_if_unasked_in(&release_wins, false)));
    assert_eq!(released.queue_state.load(Ordering::Acquire), NOT_QUEUED);
    assert!(!released.waited_in_play.load(Ordering::Acquire), "a release clears the wait mark before any later first ask");
    assert_eq!(released.maker.load(Ordering::Acquire), MAKER_UNKNOWN);
    assert!(record_first_ask_in(&release_wins, &released, 7));
    assert_eq!(released.asked.load(Ordering::Acquire), 7);
}

#[test]
fn claim_sync_in_does_not_overwrite_requested_job() {
    let _counters = global_counters();
    let (queue, avail) = (Mutex::new(Queue::new()), Condvar::new());
    let requested = in_flight_normal(&queue, &avail, "claim_sync_requested");
    let gen_before = requested.claim_gen.load(Ordering::Acquire);
    assert!(!claim_sync_in(&queue, &requested), "a job a worker is handed is not claimed over");
    assert_eq!(requested.queue_state.load(Ordering::Acquire), REQUESTED);
    assert_eq!(requested.claim_gen.load(Ordering::Acquire), gen_before);
    give_back_normal(1);

    let fresh = pending("vertex", "claim_sync_fresh");
    let fresh_gen = fresh.claim_gen.load(Ordering::Acquire);
    assert!(claim_sync_in(&queue, &fresh));
    assert_eq!(fresh.queue_state.load(Ordering::Acquire), MAKING);
    assert_eq!(fresh.maker.load(Ordering::Acquire), MAKER_TITLE);
    assert_eq!(fresh.claim_gen.load(Ordering::Acquire), fresh_gen + 1);
    assert!(!claim_sync_in(&queue, &fresh), "a claimed job is not claimed twice");
}

#[test]
fn optional_restore_unwind_wakes_blocked_waiter_and_skips_replacement_claim() {
    let _counters = global_counters();
    let (boot, w0, r0) = (BOOT.left(), counts_waiting(), restore_waiting());
    let admitted = AtomicU64::new(0);
    let (queue, avail) = (Mutex::new(Queue::new()), Condvar::new());
    let normal = in_flight_normal(&queue, &avail, "restore_wake_normal");

    let p = pending("vertex", "restore_wake_waiter");
    assert!(queue.lock().unwrap().push_restore_in(&p, false, false, &admitted, &RESTORE_WAITING, 8));
    assert_eq!(restore_waiting(), r0 + 1);
    let popped = queue.lock().unwrap().pop_background_work(false, false);
    let Some(WorkerPop::Pipeline(got, accounting)) = popped else {
        panic!("a worker pops the restore");
    };
    assert!(Arc::ptr_eq(&got, &p));
    assert!(matches!(accounting, ClaimAccounting::OptionalRestore));
    assert_eq!(p.queue_state.load(Ordering::Acquire), MAKING);

    let guard = ClaimedJobGuard::for_worker_with(&p, accounting);
    let (ready_tx, ready_rx) = std::sync::mpsc::channel();
    let (done_tx, done_rx) = std::sync::mpsc::channel();
    let waiter_p = Arc::clone(&p);
    let waiter = std::thread::spawn(move || {
        ready_tx.send(()).expect("send ready");
        until_made(&waiter_p, Duration::from_secs(10));
        done_tx.send(waiter_p.made.get().is_some()).expect("send done");
    });
    ready_rx.recv_timeout(Duration::from_secs(5)).expect("waiter started");
    std::thread::sleep(Duration::from_millis(50));
    drop(guard);
    assert!(
        done_rx.recv_timeout(Duration::from_secs(2)).expect("an unwound optional restore wakes its blocked waiter"),
        "the waiter saw the terminal publish"
    );
    waiter.join().expect("join waiter");
    assert!(matches!(p.made.get(), Some(None)));
    assert_eq!(restore_waiting(), r0, "the restore's own admission is given back");
    assert_eq!(counts_waiting(), w0 + 1, "an unrelated normal job stays counted");
    assert_eq!(normal.queue_state.load(Ordering::Acquire), REQUESTED);
    give_back_normal(1);

    let (replacing, avail) = (Mutex::new(Queue::new()), Condvar::new());
    let replaced = pending("vertex", "restore_replacement_claim");
    assert!(replacing.lock().unwrap().push_restore_in(&replaced, false, false, &admitted, &RESTORE_WAITING, 8));
    let popped = replacing.lock().unwrap().pop_background_work(false, false);
    let Some(WorkerPop::Pipeline(_, accounting)) = popped else {
        panic!("a worker pops the restore");
    };
    let old_guard = ClaimedJobGuard::for_worker_with(&replaced, accounting);
    assert!(replaced.release_if_unasked_in(&replacing, false));
    assert_eq!(replaced.queue_state.load(Ordering::Acquire), NOT_QUEUED);
    assert!(matches!(start_or_claim_in(&replacing, &avail, &replaced, ClaimPolicy::Inline), Started::Inline));
    assert_eq!(replaced.queue_state.load(Ordering::Acquire), MAKING);
    drop(old_guard);
    assert!(replaced.made.get().is_none(), "a replacement claim is never terminalized by the old guard");
    assert_eq!(replaced.queue_state.load(Ordering::Acquire), MAKING);
    assert_eq!(restore_waiting(), r0, "the old guard still gives back its own admission");
    assert_eq!(counts_waiting(), w0 + 1, "the replacement claim keeps its waiting count");
    ClaimedJobGuard::for_inline(&replaced).finish_normal();
    BOOT.leave(&replaced);

    let inner = pending("vertex", "restore_inner_make_unwind");
    assert!(replacing.lock().unwrap().push_restore_in(&inner, false, false, &admitted, &RESTORE_WAITING, 8));
    let popped = replacing.lock().unwrap().pop_background_work(false, false);
    let Some(WorkerPop::Pipeline(_, inner_accounting)) = popped else {
        panic!("a worker pops the inner unwind restore");
    };
    let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _outer = ClaimedJobGuard::for_worker_with(&inner, inner_accounting);
        let _inner_guard = MakeTerminalGuard::enter(&inner);
        assert!(inner.release_if_unasked_in(&replacing, false));
        assert!(matches!(start_or_claim_in(&replacing, &avail, &inner, ClaimPolicy::Inline), Started::Inline));
        panic!("simulated inner make unwind after replacement");
    }));
    assert!(panicked.is_err());
    assert!(inner.made.get().is_none(), "inner MakeTerminalGuard unwind must never terminalize a replacement claim");
    assert_eq!(inner.queue_state.load(Ordering::Acquire), MAKING);
    assert_eq!(restore_waiting(), r0);
    assert_eq!(counts_waiting(), w0 + 1);
    ClaimedJobGuard::for_inline(&inner).finish_normal();
    BOOT.leave(&inner);
    assert_eq!((BOOT.left(), counts_waiting(), restore_waiting()), (boot, w0, r0));
}

#[test]
fn repeated_worker_handoffs_do_not_duplicate_requested_queue() {
    let _counters = global_counters();
    let (queue, avail) = (Mutex::new(Queue::new()), Condvar::new());
    let p = pending("vertex", "repeated_handoff");
    for _ in 0..5 {
        assert!(matches!(start_or_claim_in(&queue, &avail, &p, ClaimPolicy::Worker), Started::Worker));
        assert_eq!(queue.lock().unwrap().requested.len(), 1);
    }
    assert_eq!(p.queue_state.load(Ordering::Acquire), REQUESTED);
    give_back_normal(1);
}

#[test]
fn waited_probe_warm_records_stage_metric_and_single_final_link() {
    use super::super::blobs::Probe;
    use super::super::host::WarmOutcome;

    let _in_play_lock = super::super::blobs::in_play_counts_lock();
    let _counters = global_counters();
    let p = pending("vertex", "waited_probe_warm");
    let (warm_before, _) = super::super::blobs::in_play_warm_stats();
    let (_, compiled_before) = super::super::blobs::in_play_counts();
    super::super::blobs::for_job(&p.title_waiting, &p.waited_in_play, || {
        let probed = probe_warm_with_timing_in(
            |step| match step() {
                Some(()) => Probe::Hit(()),
                None => Probe::Miss,
            },
            || {
                let waiting = TitleWaiting::enter(&p);
                assert_eq!(p.title_waiting.load(Ordering::Acquire), 1);
                drop(waiting);
                assert_eq!(p.title_waiting.load(Ordering::Acquire), 0);
                assert!(p.waited_in_play.load(Ordering::Acquire));
                WarmOutcome::Warmed(None)
            },
        );
        assert!(matches!(probed, Probe::Hit(())));
        let (warm_after_probe, _) = super::super::blobs::in_play_warm_stats();
        let (_, compiled_after_probe) = super::super::blobs::in_play_counts();
        assert_eq!(warm_after_probe, warm_before + 1, "waited successful probe records one warm-stage sample");
        assert_eq!(compiled_after_probe.n, compiled_before.n, "probe warm must not increment compiled pipeline count");
        let _ = super::super::blobs::pipeline("waited_probe_link", "graphics", || {
            Ok(vesuvite_gpu_abi::PipelineId(std::num::NonZeroU64::new(1).unwrap()))
        });
        let (warm_after_link, _) = super::super::blobs::in_play_warm_stats();
        let (_, compiled_after_link) = super::super::blobs::in_play_counts();
        assert_eq!(warm_after_link, warm_before + 1, "final link must not double-count warm-stage metric");
        assert_eq!(compiled_after_link.n, compiled_before.n + 1, "final link increments compiled pipeline count once");
        let missed = probe_warm_with_timing_in(
            |step| {
                let _ = step();
                Probe::Miss
            },
            || WarmOutcome::Failed,
        );
        assert!(matches!(missed, Probe::Miss));
        let (warm_after_miss, _) = super::super::blobs::in_play_warm_stats();
        let (_, compiled_after_miss) = super::super::blobs::in_play_counts();
        assert_eq!(warm_after_miss, warm_before + 1);
        assert_eq!(compiled_after_miss.n, compiled_before.n + 1);
    });
}

#[test]
fn push_restore_rejects_asked_and_warmed_pipelines() {
    let (admitted, waiting) = (AtomicU64::new(0), AtomicU64::new(0));
    let mut queue = Queue::new();
    let asked = pending("vertex", "restore_rejects_asked");
    asked.asked.store(3, Ordering::Release);
    let warmed = pending("vertex", "restore_rejects_warmed");
    warmed.warmed.store(true, Ordering::Release);
    for p in [&asked, &warmed] {
        assert!(!queue.push_restore_in(p, false, false, &admitted, &waiting, 8));
        assert!(!p.restore_only.load(Ordering::Acquire));
        assert_eq!(p.queue_state.load(Ordering::Acquire), NOT_QUEUED);
    }
    assert_eq!((admitted.load(Ordering::Acquire), waiting.load(Ordering::Acquire)), (0, 0));
    assert!(queue.pop_background_work(false, false).is_none(), "a refused restore is never listed");
}

#[test]
fn prewarm_scope_is_full_by_default_and_bounded_only_on_an_explicit_linux_opt_out() {
    use GplPrewarmScope::{BoundedStartup, FullCorpus};
    let scope = workers::resolve_prewarm_scope;
    assert_eq!(scope(true, None, None), FullCorpus, "Linux/Wine defaults to the full corpus");
    for unknown in ["", "maybe", "2"] {
        assert_eq!(scope(true, None, Some(unknown)), FullCorpus, "{unknown:?}");
    }
    for off in ["0", " 0 ", "off", "FALSE", "no"] {
        assert_eq!(scope(true, None, Some(off)), BoundedStartup, "{off:?}");
        assert_eq!(scope(true, Some("0"), Some(off)), BoundedStartup, "VSV_PRELOAD=0 keeps the opt-out {off:?}");
        assert_eq!(scope(true, Some("1"), Some(off)), FullCorpus, "VSV_PRELOAD=1 overrides {off:?}");
        assert_eq!(scope(false, None, Some(off)), FullCorpus, "native Windows ignores {off:?}");
    }
    for on in ["1", " on ", "true", "YES"] {
        assert_eq!(scope(true, None, Some(on)), FullCorpus, "{on:?}");
        assert_eq!(scope(false, None, Some(on)), FullCorpus, "{on:?}");
    }
    assert_eq!(scope(false, None, None), FullCorpus, "native Windows defaults to the full corpus");
    assert_eq!(scope(false, Some("1"), None), FullCorpus);
}

/// A live startup device over [`FakeStageOps`]: GPL or monolithic, on a binary store or the driver cache.
struct LiveMock {
    stage: FakeStageOps,
    caps: vesuvite_gpu_abi::DeviceCapabilities,
    warmed: HashSet<String>,
    probe_hits: bool,
    probes: AtomicUsize,
}

/// What the list of warmed pipelines knows `jobs` by.
fn warm_names<'a>(jobs: impl IntoIterator<Item = &'a Arc<Pending>>) -> HashSet<String> {
    jobs.into_iter().map(|job| job.warm_name()).collect()
}

impl LiveMock {
    fn gpl() -> Self {
        Self::with(FakeStageOps::new(), gpl_caps())
    }

    fn monolithic(binary_active: bool) -> Self {
        let mut stage = FakeStageOps::new();
        stage.binary_active = binary_active;
        Self::with(stage, vesuvite_gpu_abi::DeviceCapabilities::default())
    }

    fn with(stage: FakeStageOps, caps: vesuvite_gpu_abi::DeviceCapabilities) -> Self {
        Self { stage, caps, warmed: HashSet::new(), probe_hits: true, probes: AtomicUsize::new(0) }
    }

    fn probes(&self) -> usize {
        self.probes.load(Ordering::Relaxed)
    }
}

impl StagePrecompileOps for LiveMock {
    fn binary_active(&self) -> bool {
        self.stage.binary_active()
    }

    fn cache_mode(&self) -> vesuvite_gpu_abi::identity::CacheModeSet {
        self.stage.cache_mode()
    }

    fn has_alias(&self, alias: &[u8; 32]) -> bool {
        self.stage.has_alias(alias)
    }

    fn alias_keys(&self, alias: &[u8; 32]) -> Option<Vec<[u8; 32]>> {
        self.stage.alias_keys(alias)
    }

    fn get_sidecar(&self, alias: &[u8; 32]) -> Option<Vec<u8>> {
        self.stage.get_sidecar(alias)
    }

    fn bind_keys(&self, alias: &[u8; 32], keys: &[[u8; 32]], sidecar: &[u8]) {
        self.stage.bind_keys(alias, keys, sidecar);
    }

    fn precompile_compute(&self, shaders: &[Arc<Shader>], alias_key: &str) -> Option<vesuvite_gpu_abi::PrecompileResult> {
        self.stage.precompile_compute(shaders, alias_key)
    }

    fn precompile_pre_rast(
        &self,
        shaders: &[Arc<Shader>],
        graphics: &GraphicsState,
        alias: &[u8; 32],
    ) -> Option<vesuvite_gpu_abi::PrecompileResult> {
        self.stage.precompile_pre_rast(shaders, graphics, alias)
    }

    fn precompile_frag(
        &self,
        shaders: &[Arc<Shader>],
        graphics: &GraphicsState,
        aliases: &[&[u8; 32]],
    ) -> Option<vesuvite_gpu_abi::PrecompileResult> {
        self.stage.precompile_frag(shaders, graphics, aliases)
    }
}

impl LivePrewarmOps for LiveMock {
    fn caps(&self) -> vesuvite_gpu_abi::DeviceCapabilities {
        self.caps.clone()
    }

    fn key_warmed(&self, key: &str) -> bool {
        self.warmed.contains(key)
    }

    fn probe_driver_cache(&self, _p: &Pending) -> Option<super::super::blobs::Probe<()>> {
        use super::super::blobs::Probe;
        self.probes.fetch_add(1, Ordering::Relaxed);
        Some(if self.probe_hits { Probe::Hit(()) } else { Probe::Miss })
    }
}

/// One live catalog: a drawn graphics pipeline, its quad mask variant, an undrawn graphics pipeline, and drawn and undrawn compute.
struct LiveCorpus {
    drawn_gfx: Arc<Pending>,
    quad_gfx: Arc<Pending>,
    undrawn_gfx: Arc<Pending>,
    drawn_cs: Arc<Pending>,
    undrawn_cs: Arc<Pending>,
}

impl LiveCorpus {
    fn new() -> Self {
        let spv = vesuvite_shader::emit_spirv::SpirvCapabilities::default();
        let [vs_d, vs_u] = ["mx_vs_drawn", "mx_vs_undrawn"].map(|h| translated_test_shader("vertex", h, spv));
        let [ps_d, ps_u] = ["mx_ps_drawn", "mx_ps_undrawn"].map(|h| translated_test_shader("pixel", h, spv));
        let drawn_gfx = test_gfx(&vs_d, Some(&ps_d), 1, 3);
        Self {
            quad_gfx: Arc::new(Pending::quad_of(&drawn_gfx)),
            drawn_gfx,
            undrawn_gfx: test_gfx(&vs_u, Some(&ps_u), 1, 3),
            drawn_cs: Arc::new(crate::pipeline::interface::tests::pending(vec![test_shader("compute", "mx_cs_drawn")], None)),
            undrawn_cs: Arc::new(crate::pipeline::interface::tests::pending(vec![test_shader("compute", "mx_cs_undrawn")], None)),
        }
    }

    fn all(&self) -> [&Arc<Pending>; 5] {
        [&self.drawn_gfx, &self.quad_gfx, &self.undrawn_gfx, &self.drawn_cs, &self.undrawn_cs]
    }

    fn jobs(&self) -> Vec<Arc<Pending>> {
        self.all().into_iter().cloned().collect()
    }

    fn drawn(&self) -> HashSet<String> {
        [self.drawn_gfx.key().to_owned(), self.drawn_cs.key().to_owned()].into()
    }
}

fn key_set<'a>(jobs: impl IntoIterator<Item = &'a Arc<Pending>>) -> BTreeSet<String> {
    jobs.into_iter().map(|p| p.key().to_owned()).collect()
}

fn executable_keys(work: &ListedWork) -> BTreeSet<String> {
    key_set(work.blocking.iter().filter(|p| !p.is_stage_prewarm()))
}

fn stage_job_count(work: &ListedWork) -> usize {
    work.blocking.iter().filter(|p| p.is_stage_prewarm()).count()
}

fn position_of(work: &ListedWork, p: &Arc<Pending>) -> usize {
    work.blocking.iter().position(|q| Arc::ptr_eq(q, p)).expect("blocking")
}

fn live_order(c: &LiveCorpus, scope: GplPrewarmScope, ops: &LiveMock) -> LiveListedOrder {
    order_listed_with_scope_and_backend(c.jobs(), &c.drawn(), scope, ops, Vec::new())
}

#[test]
fn matrix_full_corpus_gpl_cold_warms_every_unique_stage_and_links_only_drawn_and_quad() {
    let c = LiveCorpus::new();
    let mock = LiveMock::gpl();
    let plan = plan_gpl_binary_prewarm_reconciled(
        c.jobs(),
        &c.drawn(),
        &mock.caps,
        &mock,
        1,
        GplPrewarmScope::FullCorpus,
        Vec::new(),
    );
    assert_eq!((plan.compute_jobs, plan.pre_rast_jobs, plan.frag_jobs, plan.drawn_jobs), (2, 2, 2, 2));

    let c = LiveCorpus::new();
    let order = live_order(&c, GplPrewarmScope::FullCorpus, &mock);
    assert!(order.work.deferred.is_empty(), "FullCorpus leaves nothing to a later tier");
    assert_eq!(
        executable_keys(&order.work),
        key_set([&c.drawn_gfx, &c.quad_gfx, &c.drawn_cs, &c.undrawn_cs]),
        "drawn and quad graphics plus every compute are retained executables"
    );
    assert!(
        !order.work.blocking.iter().any(|p| p.key() == c.undrawn_gfx.key()),
        "undrawn non-quad graphics is never linked as an executable at startup"
    );
    assert_eq!(stage_job_count(&order.work), 4);
    assert_eq!(order.work.blocking.iter().filter(|p| p.run_stage_prewarm(&mock)).count(), 4);
    assert!(mock.stage.compute_calls.lock().unwrap().is_empty(), "computes are made, never stage-compiled");
    let pre: BTreeSet<String> = mock.stage.pre_rast_calls.lock().unwrap().iter().map(|(_, vs)| vs.clone()).collect();
    assert_eq!(pre, BTreeSet::from(["mx_vs_drawn".to_owned(), "mx_vs_undrawn".to_owned()]));
    let frag: BTreeSet<Option<String>> = mock.stage.frag_calls.lock().unwrap().iter().map(|(_, ps)| ps.clone()).collect();
    assert_eq!(frag, BTreeSet::from([Some("mx_ps_drawn".to_owned()), Some("mx_ps_undrawn".to_owned())]));
}

#[test]
fn matrix_full_corpus_gpl_warm_skips_stored_stages_and_still_restores_hot_executables() {
    let mock = LiveMock::gpl();
    let cold = live_order(&LiveCorpus::new(), GplPrewarmScope::FullCorpus, &mock);
    let stage_runs: Vec<bool> = cold.work.blocking.iter().filter_map(|p| p.run_stage_prewarm_outcome(&mock)).collect();
    assert_eq!(stage_runs, [true; 4], "2 pre-raster + 2 fragment stage libraries persist with their exact sidecars");

    let c = LiveCorpus::new();
    for p in [&c.drawn_gfx, &c.quad_gfx] {
        let alias = mock.stage.insert_exact_alias(AliasKind::Gpl, p);
        assert!(mock.has_alias(&alias));
    }
    let plan = plan_gpl_binary_prewarm_reconciled(
        c.jobs(),
        &c.drawn(),
        &mock.caps,
        &mock,
        1,
        GplPrewarmScope::FullCorpus,
        Vec::new(),
    );
    assert_eq!((plan.compute_jobs, plan.pre_rast_jobs, plan.frag_jobs, plan.drawn_jobs), (2, 0, 0, 2));
    assert!(plan.healed_ps_aliases.is_empty());

    let order = live_order(&c, GplPrewarmScope::FullCorpus, &mock);
    assert!(order.work.deferred.is_empty());
    assert_eq!(stage_job_count(&order.work), 0, "every stage library is stored already");
    assert_eq!(
        executable_keys(&order.work),
        key_set([&c.drawn_gfx, &c.quad_gfx, &c.drawn_cs, &c.undrawn_cs]),
        "a stored alias alone never completes a retained executable: it is still restored live"
    );
    assert!(order.work.blocking.iter().all(|p| p.made.get().is_none()));
}

#[test]
fn matrix_full_corpus_monolithic_cold_blocks_on_every_eligible_job_drawn_first() {
    let c = LiveCorpus::new();
    let mock = LiveMock::monolithic(true);
    let order = live_order(&c, GplPrewarmScope::FullCorpus, &mock);
    assert!(order.work.deferred.is_empty());
    assert_eq!(stage_job_count(&order.work), 0);
    assert_eq!(order.work.blocking.len(), 5);
    assert_eq!(key_set(&order.work.blocking), key_set(c.all()));
    assert!(Arc::ptr_eq(&order.work.blocking[0], &c.drawn_gfx), "drawn graphics first");
    let gfx_last = [&c.drawn_gfx, &c.quad_gfx, &c.undrawn_gfx].map(|p| position_of(&order.work, p)).into_iter().max().unwrap();
    let cs_first = [&c.drawn_cs, &c.undrawn_cs].map(|p| position_of(&order.work, p)).into_iter().min().unwrap();
    assert!(gfx_last < cs_first);
    assert_eq!(mock.probes(), 0);
    assert!(!c.undrawn_gfx.warmed.load(Ordering::Acquire), "never left to its first draw");
}

#[test]
fn matrix_full_corpus_monolithic_warm_still_bypasses_trusted_undrawn_deferral() {
    for binary_active in [true, false] {
        let c = LiveCorpus::new();
        let mut mock = LiveMock::monolithic(binary_active);
        for p in [&c.drawn_gfx, &c.undrawn_gfx] {
            mock.stage.insert_exact_alias(AliasKind::Monolithic, p);
        }
        mock.warmed = warm_names(c.all());
        if binary_active {
            let trusted = binary_store_trusted_keys(&c.jobs(), mock.cache_mode(), &mock);
            assert!(trusted.contains(c.undrawn_gfx.key()), "a bounded startup would defer it");
        }
        let order = live_order(&c, GplPrewarmScope::FullCorpus, &mock);
        assert!(order.work.deferred.is_empty(), "binary_active={binary_active}");
        assert_eq!(key_set(&order.work.blocking), key_set(c.all()), "binary_active={binary_active}");
        assert_eq!(mock.probes(), 0, "FullCorpus never probes the driver cache");
        assert!(!c.undrawn_gfx.warmed.load(Ordering::Acquire), "binary_active={binary_active}");
    }
}

#[test]
fn matrix_bounded_gpl_cold_queues_only_drawn_quad_and_dispatched_and_defers_the_rest() {
    let c = LiveCorpus::new();
    let mock = LiveMock::gpl();
    let order = live_order(&c, GplPrewarmScope::BoundedStartup, &mock);
    assert_eq!(stage_job_count(&order.work), 0);
    assert_eq!(executable_keys(&order.work), key_set([&c.drawn_gfx, &c.quad_gfx, &c.drawn_cs]));
    assert_eq!(key_set(&order.work.deferred), key_set([&c.undrawn_gfx, &c.undrawn_cs]));

    let c = LiveCorpus::new();
    let plan = plan_gpl_binary_prewarm_reconciled(
        c.jobs(),
        &c.drawn(),
        &mock.caps,
        &mock,
        1,
        GplPrewarmScope::BoundedStartup,
        Vec::new(),
    );
    assert_eq!(plan.warm_startup_hits, 0);
    assert_eq!((plan.compute_jobs, plan.pre_rast_jobs, plan.frag_jobs, plan.drawn_jobs), (0, 0, 0, 3));
}

#[test]
fn matrix_bounded_gpl_warm_restores_exact_aliases_and_defers_the_rest() {
    let mock = LiveMock::gpl();
    let c = LiveCorpus::new();
    for p in [&c.drawn_gfx, &c.quad_gfx] {
        mock.stage.insert_exact_alias(AliasKind::Gpl, p);
    }
    mock.stage.insert_compute_alias(super::super::host::sidecar::alias_of_pending(
        c.drawn_cs.key(),
        c.drawn_cs.shaders(),
        None,
        false,
        mock.cache_mode(),
    ));
    let plan = plan_gpl_binary_prewarm_reconciled(
        c.jobs(),
        &c.drawn(),
        &mock.caps,
        &mock,
        1,
        GplPrewarmScope::BoundedStartup,
        Vec::new(),
    );
    assert_eq!(plan.warm_startup_hits, 3);
    assert_eq!(key_set(&plan.ordered), key_set([&c.drawn_gfx, &c.quad_gfx, &c.drawn_cs]));
    assert_eq!(key_set(&plan.deferred), key_set([&c.undrawn_gfx, &c.undrawn_cs]));

    let c = LiveCorpus::new();
    let order = live_order(&c, GplPrewarmScope::BoundedStartup, &mock);
    assert_eq!(stage_job_count(&order.work), 0);
    assert_eq!(executable_keys(&order.work), key_set([&c.drawn_gfx, &c.quad_gfx, &c.drawn_cs]));
    assert_eq!(key_set(&order.work.deferred), key_set([&c.undrawn_gfx, &c.undrawn_cs]));
}

#[test]
fn matrix_bounded_monolithic_cold_blocks_on_everything_untrusted() {
    let c = LiveCorpus::new();
    let mock = LiveMock::monolithic(true);
    let order = live_order(&c, GplPrewarmScope::BoundedStartup, &mock);
    assert!(order.work.deferred.is_empty());
    assert_eq!(key_set(&order.work.blocking), key_set(c.all()));
    assert_eq!(mock.probes(), 0, "a binary store never probes the driver cache");
    assert!(!c.undrawn_gfx.warmed.load(Ordering::Acquire));
}

#[test]
fn matrix_bounded_monolithic_warm_defers_trusted_undrawn_and_escalates_on_a_wiped_driver_cache() {
    let c = LiveCorpus::new();
    let mock = LiveMock::monolithic(true);
    for p in [&c.drawn_gfx, &c.undrawn_gfx] {
        mock.stage.insert_exact_alias(AliasKind::Monolithic, p);
    }
    let order = live_order(&c, GplPrewarmScope::BoundedStartup, &mock);
    assert_eq!(key_set(&order.work.blocking), key_set([&c.drawn_gfx, &c.quad_gfx, &c.drawn_cs, &c.undrawn_cs]));
    assert!(c.undrawn_gfx.warmed.load(Ordering::Acquire), "trusted undrawn graphics is left to its first draw");
    assert_eq!(mock.probes(), 0);

    for (probe_hits, deferred) in [(true, true), (false, false)] {
        let c = LiveCorpus::new();
        let mut mock = LiveMock::monolithic(false);
        mock.warmed = warm_names([&c.drawn_gfx, &c.undrawn_gfx]);
        mock.probe_hits = probe_hits;
        let order = live_order(&c, GplPrewarmScope::BoundedStartup, &mock);
        assert!(mock.probes() > 0, "the driver cache is sampled");
        assert_eq!(
            order.work.blocking.iter().any(|p| Arc::ptr_eq(p, &c.undrawn_gfx)),
            !deferred,
            "probe_hits={probe_hits}: a wiped driver cache escalates to a full warm"
        );
        assert_eq!(c.undrawn_gfx.warmed.load(Ordering::Acquire), deferred, "probe_hits={probe_hits}");
        assert!(order.work.blocking.iter().any(|p| Arc::ptr_eq(p, &c.drawn_gfx)));
    }
}

/// The exact-identity startup decision production makes for a GPL executable alias.
fn exact_gpl_decision(p: &Pending, ops: &FakeStageOps) -> BoundedStartupDecision {
    bounded_startup_decision_with_mode(p, true, ops.cache_mode(), |a| {
        resolve_pending_alias_exact(p, a, AliasKind::Gpl, |k| ops.alias_keys(k), |k| ops.get_sidecar(k)).is_some()
    })
}

const RECT_TOPOLOGY: u32 = 19;

type StaleIdentity = fn(&mut ExpectedStageIdentity);

#[test]
fn live_gpl_warm_alias_with_stale_stage_identity_is_rejected_and_rebuilt() {
    let caps = gpl_caps();
    let spv = vesuvite_shader::emit_spirv::SpirvCapabilities::default();
    let vs = translated_test_shader("vertex", "stale_gpl_vs", spv);
    let ps = translated_test_shader("pixel", "stale_gpl_ps", spv);
    let rect = test_gfx(&vs, Some(&ps), 1, RECT_TOPOLOGY);
    let plain = test_gfx(&vs, Some(&ps), 1, 3);
    let ps_less = test_gfx(&vs, None, 1, 3);
    let quad = Arc::new(Pending::quad_of(&ps_less));
    let want = |p: &Pending| expected_identity_for_pending(p, AliasKind::Gpl).unwrap();
    assert!(want(&rect).rects && want(&plain).has_ps && want(&quad).has_ps && want(&quad).quad_stage);

    let cases: [(&str, &Arc<Pending>, StaleIdentity); 4] = [
        ("rect without its GS", &rect, |w| w.rects = false),
        ("PS pipeline without its PS", &plain, |w| w.has_ps = false),
        ("quad without its synthetic PS stage", &quad, |w| w.quad_stage = false),
        ("quad without any PS", &quad, |w| w.has_ps = false),
    ];
    for (what, p, stale) in cases {
        let jobs = if p.is_quad() { vec![ps_less.clone(), p.clone()] } else { vec![p.clone()] };
        let drawn: HashSet<String> = key_set(&jobs).into_iter().collect();
        let ops = FakeStageOps::new();
        let mut written = want(p);
        stale(&mut written);
        let alias = ops.insert_alias_realizing(AliasKind::Gpl, p, written);
        assert!(ops.has_alias(&alias), "{what}: bare membership would accept it");
        assert_eq!(exact_gpl_decision(p, &ops), BoundedStartupDecision::Queue, "{what}");
        let plan = plan_gpl_binary_prewarm_reconciled(
            jobs.clone(),
            &drawn,
            &caps,
            &ops,
            1,
            GplPrewarmScope::BoundedStartup,
            Vec::new(),
        );
        assert_eq!(plan.warm_startup_hits, 0, "{what}");
        assert!(plan.ordered.iter().any(|q| Arc::ptr_eq(q, p)), "{what}: rebuilt at startup");

        let exact = FakeStageOps::new();
        exact.insert_exact_alias(AliasKind::Gpl, p);
        assert_eq!(exact_gpl_decision(p, &exact), BoundedStartupDecision::Restore, "{what}");
        let plan = plan_gpl_binary_prewarm_reconciled(
            jobs,
            &drawn,
            &caps,
            &exact,
            1,
            GplPrewarmScope::BoundedStartup,
            Vec::new(),
        );
        assert_eq!(plan.warm_startup_hits, 1, "{what}: the exact alias restores");
        assert!(plan.ordered.iter().any(|q| Arc::ptr_eq(q, p)), "{what}");
    }

    let no_sidecar = FakeStageOps::new();
    no_sidecar.insert_alias(super::super::host::sidecar::alias_of_pending(
        plain.key(),
        plain.shaders(),
        plain.effective_graphics(),
        false,
        no_sidecar.cache_mode(),
    ));
    assert_eq!(exact_gpl_decision(&plain, &no_sidecar), BoundedStartupDecision::Queue, "keys without a sidecar");
    assert_eq!(exact_gpl_decision(&plain, &FakeStageOps::new()), BoundedStartupDecision::Queue, "missing alias");
}

#[test]
fn live_monolithic_warm_alias_with_stale_stage_identity_is_never_trusted() {
    let mode = vesuvite_gpu_abi::identity::CacheModeSet::EMPTY;
    let want = |p: &Pending| expected_identity_for_pending(p, AliasKind::Monolithic).unwrap();
    let rect = || test_gfx(&test_shader("vertex", "stale_mono_vs"), Some(&test_shader("pixel", "stale_mono_ps")), 1, RECT_TOPOLOGY);
    let plain = || test_gfx(&test_shader("vertex", "stale_mono_vs"), Some(&test_shader("pixel", "stale_mono_ps")), 1, 3);
    let cases: [(&str, fn() -> Arc<Pending>, StaleIdentity); 2] = [
        ("rect without its GS", rect, |w| w.rects = false),
        ("PS pipeline without its PS", plain, |w| w.has_ps = false),
    ];
    for (what, make, stale) in cases {
        let p = make();
        let mock = LiveMock::monolithic(true);
        let mut written = want(&p);
        stale(&mut written);
        let alias = mock.stage.insert_alias_realizing(AliasKind::Monolithic, &p, written);
        assert!(mock.has_alias(&alias), "{what}");
        assert!(!binary_store_trusted_keys(std::slice::from_ref(&p), mode, &mock).contains(p.key()), "{what}");
        let order = plan_monolithic_live_prewarm(vec![p.clone()], &HashSet::new(), GplPrewarmScope::BoundedStartup, &mock, Vec::new());
        assert!(order.work.blocking.iter().any(|q| Arc::ptr_eq(q, &p)), "{what}: rebuilt at startup");
        assert!(!p.warmed.load(Ordering::Acquire), "{what}");

        let p = make();
        let mock = LiveMock::monolithic(true);
        mock.stage.insert_exact_alias(AliasKind::Monolithic, &p);
        assert!(binary_store_trusted_keys(std::slice::from_ref(&p), mode, &mock).contains(p.key()), "{what}");
        let order = plan_monolithic_live_prewarm(vec![p.clone()], &HashSet::new(), GplPrewarmScope::BoundedStartup, &mock, Vec::new());
        assert!(order.work.blocking.is_empty(), "{what}: the exact alias leaves it to its first draw");
        assert!(p.warmed.load(Ordering::Acquire), "{what}");
    }

    let base = test_gfx(&test_shader("vertex", "stale_mono_quad_vs"), None, 1, 3);
    let quad = Arc::new(Pending::quad_of(&base));
    assert!(want(&quad).quad_stage && want(&quad).has_ps);
    let quad_cases: [StaleIdentity; 2] = [|w| w.quad_stage = false, |w| w.has_ps = false];
    for stale in quad_cases {
        let mock = LiveMock::monolithic(true);
        let mut written = want(&quad);
        stale(&mut written);
        let alias = mock.stage.insert_alias_realizing(AliasKind::Monolithic, &quad, written);
        let resolved = resolve_pending_alias_exact(&quad, &alias, AliasKind::Monolithic, |k| mock.alias_keys(k), |k| mock.get_sidecar(k));
        assert!(resolved.is_none(), "{written:?}");
        let jobs = vec![base.clone(), quad.clone()];
        assert!(!binary_store_trusted_keys(&jobs, mode, &mock).contains(quad.key()));
        let order = plan_monolithic_live_prewarm(jobs, &HashSet::new(), GplPrewarmScope::BoundedStartup, &mock, Vec::new());
        assert!(order.work.blocking.iter().any(|q| Arc::ptr_eq(q, &quad)), "a stale quad alias is rebuilt");
    }
    let exact = LiveMock::monolithic(true);
    let alias = exact.stage.insert_exact_alias(AliasKind::Monolithic, &quad);
    assert!(resolve_pending_alias_exact(&quad, &alias, AliasKind::Monolithic, |k| exact.alias_keys(k), |k| exact.get_sidecar(k)).is_some());
}

#[test]
fn late_concurrent_joins_count_once_and_keep_the_hold_until_ready() {
    static LEDGER: Mutex<PrewarmLedger> = Mutex::new(PrewarmLedger::new());
    static BATCH: BootBatch = BootBatch::with_ledger(&LEDGER);
    let queue = Mutex::new(());
    let available = Condvar::new();
    let hold = AtomicBool::new(true);
    let close = |timed_out| try_close_hold_gated_in(&queue, &available, &hold, &BATCH, Some(&LEDGER), timed_out, || {});
    let listed = pending("compute", "ledger_join_listed");
    let late = pending("compute", "ledger_join_late");
    LEDGER.lock().unwrap().register_selected([listed.ledger_key()], 0);

    std::thread::scope(|s| {
        for _ in 0..8 {
            s.spawn(|| {
                let _queue = queue.lock().unwrap();
                BATCH.join(&late, QUEUED, true);
            });
        }
    });
    assert_eq!(BATCH.left(), 1, "concurrent joins of one pipeline count once");
    let s = LEDGER.lock().unwrap().summary();
    assert_eq!((s.selected, s.pending), (2, 2));
    assert!(!LEDGER.lock().unwrap().join_key(&late.ledger_key()));

    assert_eq!(close(false), HoldClose::Refused, "the late joiner is not made yet");
    BATCH.leave(&late);
    assert_eq!(close(false), HoldClose::AwaitingLedger);
    for key in [listed.ledger_key(), late.ledger_key()] {
        assert!(LEDGER.lock().unwrap().mark_ready(&key));
    }
    assert!(!LEDGER.lock().unwrap().join_key(&late.ledger_key()), "a ready key is never downgraded by a rejoin");
    assert_eq!(close(false), HoldClose::AwaitingLedger, "enumeration has not completed");
    LEDGER.lock().unwrap().mark_enumeration_complete();
    assert_eq!(close(false), HoldClose::Closed);
    assert!(!hold.load(Ordering::Acquire));
    let s = LEDGER.lock().unwrap().summary();
    assert!(s.complete && s.incomplete_keys.is_empty(), "{s:?}");
    assert_eq!(close(false), HoldClose::Refused, "not holding any more");
}

#[test]
fn failed_timed_out_and_evicted_keys_close_the_hold_incomplete_with_their_exact_keys() {
    let queue = Mutex::new(());
    let available = Condvar::new();
    let boot = BootBatch::new();
    let terminal = Mutex::new(PrewarmLedger::new());
    {
        let mut l = terminal.lock().unwrap();
        l.register_selected(["exec:fail".to_owned(), "exec:evicted".to_owned()], 0);
        l.mark_enumeration_complete();
        assert!(l.mark_failed("exec:fail", KeyFailureReason::BuildFailed));
        assert!(l.mark_evicted("exec:evicted"));
    }
    let hold = AtomicBool::new(true);
    let closed = try_close_hold_gated_in(&queue, &available, &hold, &boot, Some(&terminal), false, || {});
    assert_eq!(closed, HoldClose::Closed, "terminal failures never hang the hold");
    let s = terminal.lock().unwrap().summary();
    assert!(!s.complete && !s.timed_out);
    assert_eq!(s.failed, 2);

    let ledger = Mutex::new(PrewarmLedger::new());
    {
        let mut l = ledger.lock().unwrap();
        let keys = ["exec:ok", "exec:fail", "exec:evicted", "exec:slow"].map(str::to_owned);
        l.register_selected(keys, 0);
        l.mark_enumeration_complete();
        assert!(l.mark_ready("exec:ok"));
        assert!(l.mark_failed("exec:fail", KeyFailureReason::BuildFailed));
        assert!(l.mark_ready("exec:evicted"));
        assert!(l.mark_evicted("exec:evicted"));
    }
    let hold = AtomicBool::new(true);
    let close = |timed_out| try_close_hold_gated_in(&queue, &available, &hold, &boot, Some(&ledger), timed_out, || {});
    assert_eq!(close(false), HoldClose::AwaitingLedger, "a pending key keeps the hold");
    assert!(hold.load(Ordering::Acquire));
    assert_eq!(close(true), HoldClose::Closed, "the hold timeout closes it anyway");
    assert!(!hold.load(Ordering::Acquire));
    let s = ledger.lock().unwrap().summary();
    assert!(!s.complete && s.timed_out);
    assert_eq!((s.selected, s.pending, s.ready, s.failed), (4, 0, 1, 3));
    assert_eq!(
        s.incomplete_keys,
        [
            ("exec:evicted".to_owned(), KeyReadiness::Failed(KeyFailureReason::Evicted)),
            ("exec:fail".to_owned(), KeyReadiness::Failed(KeyFailureReason::BuildFailed)),
            ("exec:slow".to_owned(), KeyReadiness::Failed(KeyFailureReason::TimedOut)),
        ]
    );
}

#[test]
fn duplicates_collapse_and_reconciliation_defects_flow_from_the_live_plan_into_an_incomplete_ledger() {
    use super::super::created::CatalogDefect;
    let c = LiveCorpus::new();
    let dup_distinct = Arc::new(crate::pipeline::interface::tests::pending(
        c.drawn_gfx.shaders().to_vec(),
        c.drawn_gfx.graphics.as_deref().cloned().map(Box::new),
    ));
    let cs_dup = Arc::new(crate::pipeline::interface::tests::pending(c.drawn_cs.shaders().to_vec(), None));
    assert_eq!((dup_distinct.key(), cs_dup.key()), (c.drawn_gfx.key(), c.drawn_cs.key()));
    let mut jobs = c.jobs();
    jobs.extend([c.drawn_gfx.clone(), dup_distinct.clone(), cs_dup.clone()]);
    let mut drawn = c.drawn();
    drawn.insert("missing:drawn-key".to_owned());
    let defects = vec![CatalogDefect::DuplicateEntry { ordinal: 6, key: c.drawn_gfx.key().to_owned() }];

    let mock = LiveMock::monolithic(true);
    let order = order_listed_with_scope_and_backend(jobs, &drawn, GplPrewarmScope::FullCorpus, &mock, defects);
    assert_eq!(order.work.blocking.len(), 5, "each key is planned once");
    assert_eq!(key_set(&order.work.blocking), key_set(c.all()));
    assert!(!order.work.blocking.iter().any(|p| Arc::ptr_eq(p, &dup_distinct) || Arc::ptr_eq(p, &cs_dup)));
    assert_eq!(order.reconciliation_defects, 1, "the duplicate counts; stale drawn keys are ignored (F488)");

    let settle = |defects: usize| {
        let mut l = PrewarmLedger::new();
        l.register_selected(order.work.blocking.iter().map(|p| p.ledger_key()), defects);
        for p in &order.work.blocking {
            assert!(l.mark_ready(&p.ledger_key()));
        }
        l.mark_enumeration_complete();
        assert!(!l.blocks_hold());
        l.summary()
    };
    let s = settle(order.reconciliation_defects);
    assert!(!s.complete, "reconciliation defects never report complete coverage");
    assert_eq!((s.ready, s.reconciliation_defects), (5, 1));
    assert!(settle(0).complete);
}

#[test]
fn explicit_and_requested_quad_variants_are_each_planned_once() {
    use super::super::created::CatalogDefect;
    let [vs_a, vs_b] = ["quad_req_vs_a", "quad_req_vs_b"].map(|h| test_shader("vertex", h));
    let ps = test_shader("pixel", "quad_req_ps");
    let base_a = test_gfx(&vs_a, Some(&ps), 1, 3);
    let quad_a = Arc::new(Pending::quad_of(&base_a));
    let base_b = test_gfx(&vs_b, Some(&ps), 1, 3);
    let jobs = vec![base_a.clone(), quad_a.clone(), base_b.clone()];
    let drawn: HashSet<String> = [base_a.key().to_owned()].into();
    let quads: HashSet<String> = [base_a.key().to_owned(), base_b.key().to_owned(), "stray-quad".to_owned()].into();

    let plan = super::super::prepare::plan_catalog_prewarm(&jobs, &drawn, &quads, GplPrewarmScope::FullCorpus, true, &[], Vec::new());
    let requests: BTreeSet<(String, bool)> =
        plan.monolithic_executables.iter().map(|r| (r.job.key().to_owned(), r.quad)).collect();
    assert_eq!(plan.monolithic_executables.len(), 3);
    assert_eq!(
        requests,
        BTreeSet::from([
            (base_a.key().to_owned(), false),
            (quad_a.key().to_owned(), true),
            (base_b.key().to_owned(), true),
        ]),
        "the explicit variant stands for its base's request; an undrawn GPL base only gets its requested quad"
    );
    assert_eq!(plan.defects, [CatalogDefect::UnmatchedQuadRequest { key: "stray-quad".to_owned() }]);
    let requested = plan.monolithic_executables.iter().find(|r| r.job.key() == base_b.key()).map(executable_job).unwrap();
    assert!(requested.is_quad() && requested.base_key() == Some(base_b.key()));
    assert!(Arc::ptr_eq(&executable_job(plan.monolithic_executables.iter().find(|r| r.job.is_quad()).unwrap()), &quad_a));
}

/// GPL caps whose identity fields are the active device's, so planner and runner derive the same stage ids.
fn gpl_identity_caps() -> vesuvite_gpu_abi::DeviceCapabilities {
    vesuvite_gpu_abi::DeviceCapabilities { graphics_pipeline_library: true, ..super::super::host::active_device_caps() }
}

/// A shader from a real test container, translated up front (its quad pixel variant too) so canonical ids are exact.
fn real_translated(stage: &'static str, hash: &str, container: Vec<u8>) -> Arc<Shader> {
    let s = Arc::new(Shader {
        stage,
        hash: hash.to_owned(),
        container: Arc::new(container),
        translated: OnceLock::new(),
        quad: OnceLock::new(),
        dual_src: OnceLock::new(),
        quad_dual_src: OnceLock::new(),
        under: crate::pipeline::interface::tests::on_records(stage, &hash),
    });
    let _device = crate::shader_cache::test_device::with_test_device(&crate::shader_cache::test_support::caps(1));
    assert!(s.translated().is_some(), "{hash} translates");
    if stage == "pixel" {
        assert!(s.ps_translated(true, false).is_some(), "{hash} has a quad variant");
    }
    s
}

/// A [`LiveCorpus`] of real translated shaders whose undrawn graphics draws rectangles; `tag` is 8 hex digits.
fn real_corpus(tag: &str) -> LiveCorpus {
    use super::super::host::sidecar::test_containers;
    let hash = |n: u32| format!("{tag}{n:08x}");
    let vs = real_translated("vertex", &hash(1), test_containers::minimal_vs_container());
    let ps = real_translated("pixel", &hash(2), test_containers::minimal_ps_dual_target_container());
    let [cs_d, cs_u] = [3, 4].map(|n| real_translated("compute", &hash(n), test_containers::minimal_cs_container()));
    let drawn_gfx = test_gfx(&vs, Some(&ps), 1, 3);
    LiveCorpus {
        quad_gfx: Arc::new(Pending::quad_of(&drawn_gfx)),
        drawn_gfx,
        undrawn_gfx: test_gfx(&vs, Some(&ps), 1, RECT_TOPOLOGY),
        drawn_cs: Arc::new(crate::pipeline::interface::tests::pending(vec![cs_d], None)),
        undrawn_cs: Arc::new(crate::pipeline::interface::tests::pending(vec![cs_u], None)),
    }
}

/// The canonical identity digests `p`'s executable alias of `kind` must carry on the active device.
fn exact_executable_ids(p: &Pending, kind: AliasKind, mode: vesuvite_gpu_abi::identity::CacheModeSet) -> Vec<[u8; 32]> {
    let icaps = vesuvite_gpu_abi::identity::IdentityCaps::of(&super::super::host::active_device_caps());
    let g = p.effective_graphics().expect("graphics pending");
    HostPipeline::expected_graphics_identity_digests(p.shaders(), g, p.is_quad(), kind, &icaps, mode).expect("translated shaders")
}

fn executable_alias(p: &Pending, mode: vesuvite_gpu_abi::identity::CacheModeSet) -> [u8; 32] {
    super::super::host::sidecar::alias_of_pending(p.key(), p.shaders(), p.effective_graphics(), p.is_quad(), mode)
}

/// A live startup device over a real [`StatefulHostBackend`](crate::pipeline::prepare::tests::StatefulHostBackend): stage and executable builds publish through the production `HostPipeline::*_with_backend` paths.
struct BackendLive {
    store: Arc<crate::pipeline::prepare::tests::PersistedBinaryStore>,
    backend: crate::pipeline::prepare::tests::StatefulHostBackend,
    caps: vesuvite_gpu_abi::DeviceCapabilities,
}

impl BackendLive {
    fn new(gpl: bool) -> Self {
        let store = Arc::new(crate::pipeline::prepare::tests::PersistedBinaryStore::default());
        let backend = crate::pipeline::prepare::tests::StatefulHostBackend::new(Arc::clone(&store), gpl);
        let caps = vesuvite_gpu_abi::DeviceCapabilities { graphics_pipeline_library: gpl, ..super::super::host::active_device_caps() };
        Self { store, backend, caps }
    }

    /// Whether `p`'s executable alias resolves with its exact stage identity and digests.
    fn resolves_exactly(&self, p: &Pending) -> bool {
        let kind = match (p.computes(), self.caps.graphics_pipeline_library) {
            (true, _) => AliasKind::Compute,
            (false, true) => AliasKind::Gpl,
            (false, false) => AliasKind::Monolithic,
        };
        let mode = self.cache_mode();
        let want = expected_identity_for_pending_in(p, kind, mode).expect("an executable");
        assert!(want.expected_ids.is_some(), "{}: exact digests, not shape alone", p.key());
        resolve_pending_alias_exact_in(p, &executable_alias(p, mode), kind, mode, |a| self.alias_keys(a), |a| self.get_sidecar(a))
            .is_some()
    }
}

impl StagePrecompileOps for BackendLive {
    fn binary_active(&self) -> bool {
        self.backend.pipeline_binary_active()
    }

    fn cache_mode(&self) -> vesuvite_gpu_abi::identity::CacheModeSet {
        super::super::host::sidecar::cache_mode_of(&self.backend)
    }

    fn has_alias(&self, alias: &[u8; 32]) -> bool {
        self.backend.pipeline_binary_has_alias(alias)
    }

    fn alias_keys(&self, alias: &[u8; 32]) -> Option<Vec<[u8; 32]>> {
        self.backend.pipeline_binary_alias_keys(alias)
    }

    fn get_sidecar(&self, alias: &[u8; 32]) -> Option<Vec<u8>> {
        self.backend.pipeline_binary_get_sidecar(alias)
    }

    fn bind_keys(&self, alias: &[u8; 32], keys: &[[u8; 32]], sidecar: &[u8]) {
        self.backend.pipeline_binary_bind_keys(alias, keys, sidecar);
    }

    fn precompile_compute(&self, shaders: &[Arc<Shader>], alias_key: &str) -> Option<vesuvite_gpu_abi::PrecompileResult> {
        HostPipeline::precompile_compute_with_backend(&self.backend, shaders, alias_key)
    }

    fn precompile_pre_rast(
        &self,
        shaders: &[Arc<Shader>],
        graphics: &GraphicsState,
        alias: &[u8; 32],
    ) -> Option<vesuvite_gpu_abi::PrecompileResult> {
        HostPipeline::precompile_pre_rast_with_backend(&self.backend, self.caps, shaders, graphics, alias)
    }

    fn precompile_frag(
        &self,
        shaders: &[Arc<Shader>],
        graphics: &GraphicsState,
        aliases: &[&[u8; 32]],
    ) -> Option<vesuvite_gpu_abi::PrecompileResult> {
        HostPipeline::precompile_frag_with_backend(&self.backend, self.caps, shaders, graphics, false, aliases)
    }
}

impl LivePrewarmOps for BackendLive {
    fn caps(&self) -> vesuvite_gpu_abi::DeviceCapabilities {
        self.caps
    }

    fn key_warmed(&self, _key: &str) -> bool {
        false
    }

    fn probe_driver_cache(&self, p: &Pending) -> Option<super::super::blobs::Probe<()>> {
        panic!("a binary store never probes the driver cache ({})", p.key())
    }
}

/// The production [`Pending::make_with`] path on `live`'s [`StatefulHostBackend`](crate::pipeline::prepare::tests::StatefulHostBackend): stage jobs run the production stage runner, executables build and warm through `HostPipeline::build_with_backend` (publishing their exact alias), and residency is the host policy except for the `denied` key.
struct LiveMaker<'a> {
    live: &'a BackendLive,
    /// A key whose drawn, quad and graphics retention is denied, as under low commit headroom; production always keeps compute.
    denied: Option<&'a str>,
}

impl LiveMakeBackend for LiveMaker<'_> {
    fn run_stage(&self, p: &Pending) -> Option<bool> {
        p.run_stage_prewarm_outcome(self.live)
    }

    fn build(&self, shaders: &[Arc<Shader>], graphics: Option<&Arc<GraphicsState>>, quad: bool, key: &str) -> Option<HostPipeline> {
        HostPipeline::build_with_backend(&self.live.backend, self.live.caps, shaders, graphics, quad, Some(key)).map(|(made, _)| made)
    }

    fn warm_graphics(
        &self,
        shaders: &[Arc<Shader>],
        graphics: Option<&GraphicsState>,
        quad: bool,
        _pin: bool,
        key: &str,
    ) -> super::super::host::WarmOutcome {
        let graphics = graphics.cloned().map(Arc::new);
        match self.build(shaders, graphics.as_ref(), quad, key) {
            Some(_) => super::super::host::WarmOutcome::Warmed(None),
            None => super::super::host::WarmOutcome::Failed,
        }
    }

    fn keep_resident(&self, p: &Pending) -> MakeResidency {
        if self.denied == Some(p.key()) {
            MakeResidency { keep_drawn: false, keep_quad: false, keep_graphics: false }
        } else {
            HostLiveMakeBackend.keep_resident(p)
        }
    }

    fn pipeline_binary_active(&self) -> bool {
        self.live.binary_active()
    }
}

/// Stage jobs only: with no device behind it, an executable's build or warm fails.
impl LiveMakeBackend for FakeStageOps {
    fn run_stage(&self, p: &Pending) -> Option<bool> {
        p.run_stage_prewarm_outcome(self)
    }

    fn build(&self, _shaders: &[Arc<Shader>], _graphics: Option<&Arc<GraphicsState>>, _quad: bool, _key: &str) -> Option<HostPipeline> {
        None
    }

    fn warm_graphics(
        &self,
        _shaders: &[Arc<Shader>],
        _graphics: Option<&GraphicsState>,
        _quad: bool,
        _pin: bool,
        _key: &str,
    ) -> super::super::host::WarmOutcome {
        super::super::host::WarmOutcome::Failed
    }

    fn keep_resident(&self, p: &Pending) -> MakeResidency {
        HostLiveMakeBackend.keep_resident(p)
    }
}

/// Plans `c` on `live` in FullCorpus under the given undrawn-deferral policy, registers every blocking key into `ledger` through production listing, and makes each job through [`Pending::make_with`], denying residency to `denied`.
fn run_live(
    c: &LiveCorpus,
    live: &BackendLive,
    bypass: bool,
    denied: Option<&Arc<Pending>>,
    ledger: &Mutex<PrewarmLedger>,
) -> (LiveListedOrder, PrewarmCoverageSummary) {
    let order = order_listed_with_policy(c.jobs(), &c.drawn(), GplPrewarmScope::FullCorpus, bypass, live, Vec::new());
    register_listed_selected_in(&order.work.blocking, order.reconciliation_defects, ledger);
    ledger.lock().unwrap().mark_enumeration_complete();
    let maker = LiveMaker { live, denied: denied.map(|d| d.key()) };
    for p in &order.work.blocking {
        p.make_with(&maker, ledger);
    }
    let summary = ledger.lock().unwrap().summary();
    (order, summary)
}

fn spirv_serial() -> std::sync::MutexGuard<'static, ()> {
    crate::pipeline::translate::spirv_bytes_tests::SERIAL.lock().unwrap_or_else(|e| e.into_inner())
}

#[test]
fn f300_gpl_without_a_binary_store_plans_every_unique_stage_and_links_only_drawn_quad_and_compute() {
    for bypass in [true, false] {
        let c = LiveCorpus::new();
        let mut stage = FakeStageOps::new();
        stage.binary_active = false;
        let mock = LiveMock::with(stage, gpl_caps());
        let order = order_listed_with_policy(c.jobs(), &c.drawn(), GplPrewarmScope::FullCorpus, bypass, &mock, Vec::new());
        assert!(order.work.deferred.is_empty(), "bypass={bypass}");
        assert_eq!(
            executable_keys(&order.work),
            key_set([&c.drawn_gfx, &c.quad_gfx, &c.drawn_cs, &c.undrawn_cs]),
            "bypass={bypass}: the GPL planner, not a monolithic executable per entry"
        );
        assert!(
            !order.work.blocking.iter().any(|p| p.key() == c.undrawn_gfx.key()),
            "bypass={bypass}: undrawn graphics is never linked monolithically"
        );
        let prefixed = |prefix: &str| order.work.blocking.iter().filter(|p| p.key().starts_with(prefix)).count();
        assert_eq!((prefixed("stage-pre:"), prefixed("stage-frag:"), stage_job_count(&order.work)), (2, 2, 4), "bypass={bypass}");
        assert_eq!(order.unique_stage_jobs, 4);
        assert_eq!(mock.probes(), 0, "bypass={bypass}");
        assert!(c.undrawn_gfx.warmed.load(Ordering::Acquire), "bypass={bypass}: made at its first draw from warmed stages");

        let outcomes: Vec<bool> = order.work.blocking.iter().filter_map(|p| p.run_stage_prewarm_outcome(&mock)).collect();
        assert_eq!(outcomes, [true; 4], "bypass={bypass}: the driver cache holds what each stage compiled");
        assert!(mock.stage.aliases.lock().unwrap().is_empty(), "bypass={bypass}: nothing is bound without a store");
        let pre: BTreeSet<String> = mock.stage.pre_rast_calls.lock().unwrap().iter().map(|(_, vs)| vs.clone()).collect();
        assert_eq!(pre, BTreeSet::from(["mx_vs_drawn".to_owned(), "mx_vs_undrawn".to_owned()]));
        let frag: BTreeSet<Option<String>> = mock.stage.frag_calls.lock().unwrap().iter().map(|(_, ps)| ps.clone()).collect();
        assert_eq!(frag, BTreeSet::from([Some("mx_ps_drawn".to_owned()), Some("mx_ps_undrawn".to_owned())]));
    }
}

#[test]
fn f300_gpl_full_corpus_orders_every_stage_library_before_hot_and_asked_graphics_executables() {
    for binary_active in [true, false] {
        let c = LiveCorpus::new();
        c.undrawn_gfx.asked.store(7, Ordering::Relaxed);
        let mut stage = FakeStageOps::new();
        stage.binary_active = binary_active;
        let mock = LiveMock::with(stage, gpl_caps());
        let order = order_listed_with_policy(c.jobs(), &c.drawn(), GplPrewarmScope::FullCorpus, true, &mock, Vec::new());
        let blocking = &order.work.blocking;
        assert!(blocking.iter().any(|p| Arc::ptr_eq(p, &c.undrawn_gfx)), "binary_active={binary_active}: asked meanwhile");
        assert!(!c.undrawn_gfx.warmed.load(Ordering::Acquire));
        let last_stage = blocking.iter().rposition(|p| p.key().starts_with("stage-pre:") || p.key().starts_with("stage-frag:"));
        let last_stage = last_stage.expect("stage libraries are planned");
        for p in [&c.drawn_gfx, &c.quad_gfx, &c.undrawn_gfx] {
            assert!(last_stage < position_of(&order.work, p), "binary_active={binary_active}: {} links after every stage", p.key());
        }
    }
}

#[test]
fn f301_native_full_corpus_keeps_deferring_trusted_undrawn_graphics_unlike_linux() {
    let native = workers::bypass_trusted_undrawn_deferral(false, None, None);
    let linux = workers::bypass_trusted_undrawn_deferral(true, None, None);
    assert!(!native && linux);
    assert_eq!(workers::resolve_prewarm_scope(false, None, None), GplPrewarmScope::FullCorpus);

    for bypass in [native, linux] {
        let c = LiveCorpus::new();
        let mock = LiveMock::monolithic(true);
        for p in [&c.drawn_gfx, &c.undrawn_gfx] {
            mock.stage.insert_exact_alias(AliasKind::Monolithic, p);
        }
        let order = order_listed_with_policy(c.jobs(), &c.drawn(), GplPrewarmScope::FullCorpus, bypass, &mock, Vec::new());
        let deferred = !bypass;
        assert_eq!(
            order.work.blocking.iter().any(|p| Arc::ptr_eq(p, &c.undrawn_gfx)),
            !deferred,
            "binary store bypass={bypass}"
        );
        assert_eq!(c.undrawn_gfx.warmed.load(Ordering::Acquire), deferred, "binary store bypass={bypass}");
        for p in [&c.drawn_gfx, &c.quad_gfx, &c.drawn_cs, &c.undrawn_cs] {
            assert!(order.work.blocking.iter().any(|q| Arc::ptr_eq(q, p)), "binary store bypass={bypass}: {}", p.key());
        }
        assert_eq!(mock.probes(), 0, "a binary store never probes the driver cache");
    }

    for (bypass, probe_hits, deferred) in [(native, true, true), (native, false, false), (linux, true, false)] {
        let c = LiveCorpus::new();
        let mut mock = LiveMock::monolithic(false);
        mock.warmed = warm_names([&c.drawn_gfx, &c.undrawn_gfx]);
        mock.probe_hits = probe_hits;
        let order = order_listed_with_policy(c.jobs(), &c.drawn(), GplPrewarmScope::FullCorpus, bypass, &mock, Vec::new());
        let what = format!("driver cache bypass={bypass} probe_hits={probe_hits}");
        assert_eq!(order.work.blocking.iter().any(|p| Arc::ptr_eq(p, &c.undrawn_gfx)), !deferred, "{what}");
        assert_eq!(c.undrawn_gfx.warmed.load(Ordering::Acquire), deferred, "{what}");
        assert_eq!(mock.probes() > 0, !bypass, "{what}: only the native policy samples the driver cache");
        assert!(order.work.blocking.iter().any(|p| Arc::ptr_eq(p, &c.drawn_gfx)), "{what}");
    }
}

#[test]
fn f302_an_unbuildable_quad_reaches_the_plan_as_a_defect_so_valid_keys_alone_never_complete() {
    for gpl in [true, false] {
        for with_defect in [false, true] {
            let what = format!("gpl={gpl} with_defect={with_defect}");
            let c = LiveCorpus::new();
            let broken = unbuildable_quad(if gpl { "f302_gpl" } else { "f302_mono" });
            let broken_base = broken.base.clone().expect("a quad variant");
            let mut jobs = c.jobs();
            jobs.push(broken_base.clone());
            if with_defect {
                jobs.push(broken.clone());
            }
            let mock = if gpl { LiveMock::gpl() } else { LiveMock::monolithic(true) };
            let order = order_listed_with_policy(jobs, &c.drawn(), GplPrewarmScope::FullCorpus, true, &mock, Vec::new());
            assert!(!order.work.blocking.iter().any(|p| Arc::ptr_eq(p, &broken)), "{what}: never compiled");
            for p in [&c.drawn_gfx, &c.quad_gfx, &c.drawn_cs, &c.undrawn_cs] {
                assert!(order.work.blocking.iter().any(|q| Arc::ptr_eq(q, p)), "{what}: {} still planned", p.key());
            }
            assert_eq!(
                order.work.blocking.iter().any(|q| Arc::ptr_eq(q, &broken_base)),
                !gpl,
                "{what}: the buildable base is an executable without GPL, else warmed through its stages"
            );
            assert_eq!(order.reconciliation_defects, usize::from(with_defect), "{what}: the one unbuildable variant");

            let mut ledger = PrewarmLedger::new();
            ledger.register_with_obligation(
                order.work.blocking.iter().map(|p| (p.ledger_key(), p.prewarm_obligation())),
                order.reconciliation_defects,
            );
            for p in &order.work.blocking {
                let key = p.ledger_key();
                let ready = if p.is_stage_prewarm() { ledger.mark_stage_ready(&key) } else { ledger.mark_retained_ready(&key) };
                assert!(ready, "{what}: {key}");
            }
            ledger.mark_enumeration_complete();
            assert!(!ledger.blocks_hold(), "{what}");
            let s = ledger.summary();
            assert_eq!((s.pending, s.failed, s.ready), (0, 0, order.work.blocking.len()), "{what}");
            assert_eq!(s.complete, !with_defect, "{what}: {s:?}");
        }
    }
}

#[test]
fn f303_a_same_shape_executable_alias_with_a_wrong_digest_is_rebuilt_on_gpl_and_monolithic() {
    let _serial = spirv_serial();
    let mode = vesuvite_gpu_abi::identity::CacheModeSet::EMPTY;
    for kind in [AliasKind::Gpl, AliasKind::Monolithic] {
        for exact in [false, true] {
            let what = format!("{kind:?} exact={exact}");
            let c = real_corpus("f303a0a0");
            let p = &c.drawn_gfx;
            let shape = ExpectedStageIdentity::graphics(kind, p.shaders(), p.effective_graphics().unwrap(), false);
            let mut ids = exact_executable_ids(p, kind, mode);
            if !exact {
                ids[0][0] ^= 0xff;
            }
            let ops = FakeStageOps::new();
            let alias = ops.insert_alias_realizing_ids(kind, p, shape, ids);
            let keys = |a: &[u8; 32]| ops.alias_keys(a);
            let sidecar = |a: &[u8; 32]| ops.get_sidecar(a);
            assert!(super::super::host::sidecar::check_warm_alias_exact(&alias, &shape, keys, sidecar).is_some(), "{what}: same shape");
            assert_eq!(resolve_pending_alias_exact_in(p, &alias, kind, mode, keys, sidecar).is_some(), exact, "{what}");
            match kind {
                AliasKind::Gpl => {
                    let plan = plan_gpl_binary_prewarm_reconciled(
                        vec![p.clone()],
                        &key_set([p]).into_iter().collect(),
                        &gpl_identity_caps(),
                        &ops,
                        1,
                        GplPrewarmScope::BoundedStartup,
                        Vec::new(),
                    );
                    assert_eq!(plan.warm_startup_hits, usize::from(exact), "{what}: only the exact digest restores");
                    assert!(plan.ordered.iter().any(|q| Arc::ptr_eq(q, p)), "{what}");
                }
                AliasKind::Monolithic | AliasKind::Compute => {
                    let mock = LiveMock::with(ops, vesuvite_gpu_abi::DeviceCapabilities::default());
                    assert_eq!(binary_store_trusted_keys(std::slice::from_ref(p), mode, &mock).contains(p.key()), exact, "{what}");
                    let order = plan_monolithic_live_prewarm_with_policy(
                        vec![p.clone()],
                        &HashSet::new(),
                        GplPrewarmScope::FullCorpus,
                        false,
                        &mock,
                        Vec::new(),
                    );
                    assert_eq!(order.work.blocking.iter().any(|q| Arc::ptr_eq(q, p)), !exact, "{what}: a wrong digest is rebuilt");
                    assert_eq!(p.warmed.load(Ordering::Acquire), exact, "{what}: only the exact digest is left to its first draw");
                }
            }
        }
    }
}

#[test]
fn f303_a_legacy_empty_gs_less_or_wrong_digest_pre_rast_stage_alias_is_rebuilt_and_the_exact_one_skipped() {
    use super::super::host::sidecar::{self, PreRastRequestKey, PreRastStageSidecar};
    let _serial = spirv_serial();
    let caps = gpl_identity_caps();
    let mode = vesuvite_gpu_abi::identity::CacheModeSet::EMPTY;
    let c = real_corpus("f303b0b0");
    let rect = &c.undrawn_gfx;
    let g = rect.effective_graphics().unwrap();
    assert_eq!(g.topology, RECT_TOPOLOGY);
    let alias = sidecar::pre_stage_alias(&PreRastRequestKey::of(rect.shaders(), g, &caps).unwrap(), mode);
    let id = HostPipeline::expected_pre_rast_stage_id(rect.shaders(), g, caps, mode).expect("a translated rect pre-raster id");
    let mut wrong = id;
    wrong[0] ^= 0xff;
    let stage_sidecar =
        |rects, pre_rast_id| sidecar::encode_pre_rast_stage_sidecar_bound(&alias, &PreRastStageSidecar { mesh: false, rects, pre_rast_id }, &alias);
    let stage_pre_jobs = |ops: &FakeStageOps| -> Vec<Arc<Pending>> {
        let plan = plan_gpl_binary_prewarm_reconciled(vec![rect.clone()], &HashSet::new(), &caps, ops, 1, GplPrewarmScope::FullCorpus, Vec::new());
        plan.ordered.into_iter().filter(|p| matches!(p.stage_prewarm, Some(StagePrewarm::PreRast { alias: a }) if a == alias)).collect()
    };

    let unbound = sidecar::encode_pre_rast_stage_sidecar(&PreRastStageSidecar { mesh: false, rects: true, pre_rast_id: id });
    let cases = [
        ("legacy empty", None),
        ("unbound v1 exact", Some(unbound)),
        ("GS-less", Some(stage_sidecar(false, id))),
        ("wrong digest", Some(stage_sidecar(true, wrong))),
    ];
    for (what, stored) in cases {
        let ops = FakeStageOps::new();
        match stored {
            None => ops.write_legacy_empty_stage_alias(alias),
            Some(bytes) => ops.insert_stage_alias_with(alias, bytes),
        }
        assert!(ops.has_alias(&alias), "{what}: bare membership would accept it");
        let jobs = stage_pre_jobs(&ops);
        assert_eq!(jobs.len(), 1, "{what}: the stage library is rebuilt");
        assert!(jobs[0].key().starts_with("stage-pre:"), "{what}");
        assert_eq!(jobs[0].run_stage_prewarm_outcome(&ops), Some(true), "{what}");
        let meta = sidecar::decode_pre_rast_stage_sidecar(&ops.get_sidecar(&alias).unwrap());
        assert_eq!(meta, Some(PreRastStageSidecar { mesh: false, rects: true, pre_rast_id: id }), "{what}: the rebuild persists the exact stage");
        assert!(stage_pre_jobs(&ops).is_empty(), "{what}: the rebuilt stage is durable");
    }
    let exact = FakeStageOps::new();
    exact.insert_stage_alias_with(alias, stage_sidecar(true, id));
    assert!(stage_pre_jobs(&exact).is_empty(), "the exact rectangle stage with its id is skipped");
}

#[test]
fn f303_a_stage_build_that_persists_nothing_fails_its_obligation_instead_of_readying() {
    let _counters = global_counters();
    let caps = gpl_caps();
    for suppress in [true, false] {
        let c = LiveCorpus::new();
        let mut ops = FakeStageOps::new();
        ops.suppress_stage_persist = suppress;
        let plan = plan_gpl_binary_prewarm(c.jobs(), &c.drawn(), &caps, &ops, 1, GplPrewarmScope::FullCorpus);
        let mut stages: Vec<Arc<Pending>> = plan.ordered.iter().filter(|p| p.is_stage_prewarm()).cloned().collect();
        stages.extend(deferred_stage_jobs(std::slice::from_ref(&c.undrawn_cs), &caps, &ops));
        let kinds = |pick: fn(&StagePrewarm) -> bool| stages.iter().filter(|p| p.stage_prewarm.as_ref().is_some_and(pick)).count();
        assert_eq!(
            (kinds(|s| matches!(s, StagePrewarm::PreRast { .. })), kinds(|s| matches!(s, StagePrewarm::Frag { .. })), kinds(|s| matches!(s, StagePrewarm::Compute { .. }))),
            (2, 2, 1)
        );

        let ledger = Mutex::new(PrewarmLedger::new());
        register_listed_selected_in(&stages, 0, &ledger);
        ledger.lock().unwrap().mark_enumeration_complete();
        for p in &stages {
            p.make_with(&ops, &ledger);
            let want = if suppress { LedgerOutcome::BuildFailed } else { LedgerOutcome::StageReady };
            assert_eq!(p.ledger_outcome(), want, "suppress={suppress}: {}", p.key());
        }
        assert_eq!(ops.pre_rast_calls.lock().unwrap().len(), 2, "every pre-raster build ran and reported success");
        assert_eq!(ops.frag_calls.lock().unwrap().len(), 2);
        assert_eq!(ops.compute_calls.lock().unwrap().len(), 1);
        let s = ledger.lock().unwrap().summary();
        assert_eq!((s.stage_selected, s.stage_ready, s.failed), (5, if suppress { 0 } else { 5 }, if suppress { 5 } else { 0 }), "suppress={suppress}");
        assert_eq!(s.complete, !suppress, "suppress={suppress}: {s:?}");
        if suppress {
            assert!(s.incomplete_keys.iter().all(|(_, r)| *r == KeyReadiness::Failed(KeyFailureReason::BuildFailed)));
        }
        let ps_alias = super::super::host::sidecar::frag_ps_alias(Some(&ps_name("mx_ps_drawn")), ops.cache_mode());
        assert_eq!(ops.has_alias(&ps_alias), !suppress, "suppress={suppress}: a PS group never binds over unpersisted variants");
    }
}

#[test]
fn f298_f306_gpl_live_run_publishes_and_settles_every_obligation_and_denied_retention_evicts() {
    let _serial = spirv_serial();
    let _made = super::super::blobs::in_play_counts_lock();
    let _counters = global_counters();
    let live = BackendLive::new(true);
    let c = real_corpus("f306a0a0");
    let ledger = Mutex::new(PrewarmLedger::new());
    let (order, s) = run_live(&c, &live, false, None, &ledger);
    assert!(order.work.deferred.is_empty());
    assert_eq!(executable_keys(&order.work), key_set([&c.drawn_gfx, &c.quad_gfx, &c.drawn_cs, &c.undrawn_cs]));
    let stage_jobs = stage_job_count(&order.work);
    assert!(stage_jobs >= 3, "a pre-raster stage per topology and the fragment stage: {stage_jobs}");
    for p in [&c.quad_gfx, &c.drawn_cs, &c.undrawn_cs] {
        assert_eq!(p.prewarm_obligation(), KeyObligation::RetainedExecutable, "{}", p.key());
        assert_eq!(p.ledger_outcome(), LedgerOutcome::RetainedReady, "{}", p.key());
        assert!(p.made.get().is_some_and(Option::is_some), "{}: retained through handoff", p.key());
        assert!(live.resolves_exactly(p), "{}: its exact alias is published", p.key());
    }
    for p in order.work.blocking.iter().filter(|p| p.is_stage_prewarm()) {
        assert_eq!(p.ledger_outcome(), LedgerOutcome::StageReady, "{}", p.key());
    }
    assert!(s.complete, "{s:?}");
    assert_eq!((s.stage_selected, s.stage_ready), (stage_jobs, stage_jobs));
    assert_eq!(s.retained_ready, s.retained_selected);
    assert!(s.retained_selected >= 3, "{s:?}");
    assert_eq!(s.warm_only_ready, s.warm_only_selected);
    assert_eq!(s.retained_selected + s.warm_only_selected, 4, "every executable has one obligation");

    let warm = plan_gpl_binary_prewarm_reconciled(real_corpus("f306a0a0").jobs(), &c.drawn(), &live.caps, &live, 1, GplPrewarmScope::FullCorpus, Vec::new());
    assert_eq!((warm.pre_rast_jobs, warm.frag_jobs), (0, 0), "every stage library persisted with its exact sidecar");

    let c = real_corpus("f306a1a1");
    let denied = c.quad_gfx.clone();
    let ledger = Mutex::new(PrewarmLedger::new());
    let (_, s) = run_live(&c, &BackendLive::new(true), false, Some(&denied), &ledger);
    assert!(!s.complete, "a released retained executable never completes coverage");
    assert_eq!(s.incomplete_keys, [(denied.ledger_key(), KeyReadiness::Failed(KeyFailureReason::Evicted))]);
    assert!(denied.warmed.load(Ordering::Acquire) && denied.made.get().is_none());

    let c = real_corpus("f306a2a2");
    let ledger = Mutex::new(PrewarmLedger::new());
    let (_, s) = run_live(&c, &BackendLive::new(true), false, Some(&c.drawn_cs), &ledger);
    assert!(s.complete, "production retains every compute whatever the residency policy: {s:?}");
    assert!(c.drawn_cs.made.get().is_some_and(Option::is_some) && !c.drawn_cs.warmed.load(Ordering::Acquire));
}

#[test]
fn f298_f306_monolithic_live_run_settles_retained_and_warm_only_and_rebuilds_a_stale_alias_exactly() {
    use super::super::host::sidecar;
    let _serial = spirv_serial();
    let _made = super::super::blobs::in_play_counts_lock();
    let _counters = global_counters();
    let live = BackendLive::new(false);
    let mode = live.cache_mode();
    let c = real_corpus("f306b0b0");
    let stale = &c.undrawn_gfx;
    let g = stale.effective_graphics().unwrap();
    let shape = ExpectedStageIdentity::graphics(AliasKind::Monolithic, stale.shaders(), g, false);
    let mut ids = exact_executable_ids(stale, AliasKind::Monolithic, mode);
    ids[0][0] ^= 0xff;
    let stale_meta = sidecar::from_graphics_stages(
        AliasKind::Monolithic,
        shape.mesh,
        &crate::pipeline::interface::tests::records_schema(),
        shape.has_ps.then_some(&crate::pipeline::interface::tests::records_schema()),
        shape.slots,
        shape.samples,
        shape.sample_mask,
        shape.rects,
        shape.quad_stage,
        ids,
    );
    let stale_alias = executable_alias(stale, mode);
    let stale_sidecar = sidecar::encode_bound(&stale_alias, &stale_meta, &[[0x5a; 32]]);
    assert!(live.store.put_binary([0x5a; 32], vec![0x33; 24]));
    assert!(live.store.put_alias_checked(stale_alias, &[[0x5a; 32]], &stale_sidecar, true));
    let keys = |a: &[u8; 32]| live.alias_keys(a);
    let sidecar_of = |a: &[u8; 32]| live.get_sidecar(a);
    assert!(sidecar::check_warm_alias_exact(&stale_alias, &shape, keys, sidecar_of).is_some(), "same shape, bound evidence");
    assert!(!live.resolves_exactly(stale), "a wrong digest never resolves");

    let ledger = Mutex::new(PrewarmLedger::new());
    let (order, s) = run_live(&c, &live, false, None, &ledger);
    assert_eq!(key_set(&order.work.blocking), key_set(c.all()), "the stale undrawn alias is rebuilt, never deferred");
    assert_eq!(stage_job_count(&order.work), 0);
    assert!(live.resolves_exactly(stale), "the rebuild publishes the exact identity over the stale alias");
    assert_eq!(stale.prewarm_obligation(), KeyObligation::WarmOnly);
    assert_eq!(stale.ledger_outcome(), LedgerOutcome::WarmOnlyReady);
    assert!(stale.warmed.load(Ordering::Acquire) && stale.made.get().is_none(), "released after its exact warm");
    for p in [&c.quad_gfx, &c.drawn_cs, &c.undrawn_cs] {
        assert_eq!(p.prewarm_obligation(), KeyObligation::RetainedExecutable, "{}", p.key());
        assert_eq!(p.ledger_outcome(), LedgerOutcome::RetainedReady, "{}", p.key());
        assert!(p.made.get().is_some_and(Option::is_some), "{}", p.key());
        assert!(live.resolves_exactly(p), "{}", p.key());
    }
    assert!(s.complete, "{s:?}");
    assert_eq!((s.stage_selected, s.failed, s.selected), (0, 0, 5));
    assert_eq!(s.retained_ready, s.retained_selected);
    assert!(s.retained_selected >= 3, "{s:?}");
    assert_eq!(s.warm_only_ready, s.warm_only_selected);
    assert!(s.warm_only_selected >= 1, "{s:?}");

    let next = real_corpus("f306b0b0");
    let order = order_listed_with_policy(next.jobs(), &next.drawn(), GplPrewarmScope::FullCorpus, false, &live, Vec::new());
    assert!(!order.work.blocking.iter().any(|p| Arc::ptr_eq(p, &next.undrawn_gfx)), "the next native boot trusts the rebuilt exact alias");
    assert!(next.undrawn_gfx.warmed.load(Ordering::Acquire));
}

#[test]
fn f298_release_before_registration_never_drops_evicted_obligation() {
    let _serial = spirv_serial();
    let _made = super::super::blobs::in_play_counts_lock();
    let _counters = global_counters();
    let runs = [(true, true, "f298a0a0"), (true, false, "f298a1a1"), (false, true, "f298b0b0"), (false, false, "f298b1b1")];
    for (gpl, release_first, tag) in runs {
        let what = format!("gpl={gpl} release_first={release_first}");
        let c = real_corpus(tag);
        let live = BackendLive::new(gpl);
        let p = c.quad_gfx.clone();
        assert_eq!(p.prewarm_obligation(), KeyObligation::RetainedExecutable, "{what}");
        let maker = LiveMaker { live: &live, denied: Some(p.key()) };
        let ledger = Mutex::new(PrewarmLedger::new());
        let listed = std::slice::from_ref(&p);
        if release_first {
            p.make_with(&maker, &ledger);
            assert!(p.warmed.load(Ordering::Acquire), "{what}: released warm before any registration");
            assert_eq!(p.ledger_outcome(), LedgerOutcome::WarmOnlyReady, "{what}");
            assert!(!ledger.lock().unwrap().summary().engaged, "{what}: nothing is registered yet");
            register_listed_selected_in(listed, 0, &ledger);
        } else {
            register_listed_selected_in(listed, 0, &ledger);
            p.make_with(&maker, &ledger);
        }
        ledger.lock().unwrap().mark_enumeration_complete();
        let s = ledger.lock().unwrap().summary();
        assert_eq!((s.selected, s.pending, s.ready, s.failed), (1, 0, 0, 1), "{what}: the warmed key is registered, never skipped: {s:?}");
        assert!(!s.complete, "{what}");
        assert_eq!(s.incomplete_keys, [(p.ledger_key(), KeyReadiness::Failed(KeyFailureReason::Evicted))], "{what}");
        assert!(p.warmed.load(Ordering::Acquire) && p.made.get().is_none(), "{what}");
    }
}

/// Takes the next background pipeline a worker would claim, title held and undrawn work allowed.
fn pop_background_pipeline(queue: &mut Queue) -> Option<Arc<Pending>> {
    match queue.pop_background_work(true, true)? {
        WorkerPop::Pipeline(p, _) => Some(p),
        WorkerPop::QuadFrag(_) => panic!("no quad fragment job was listed"),
    }
}

#[test]
fn f300_title_created_queued_drawn_job_promotes_to_hot_and_waits_for_blocking_stages() {
    let _counters = global_counters();
    let vs = test_shader("vertex", "f300_title_vs");
    let ps = test_shader("pixel", "f300_title_ps");
    for promote in [false, true] {
        let (queue, available) = (Mutex::new(Queue::new()), Condvar::new());
        let drawn = test_gfx(&vs, Some(&ps), 1, 3);
        let hot: HashSet<String> = [drawn.key().to_owned()].into();
        let g = drawn.effective_graphics().unwrap().clone();
        let pre = Arc::new(Pending::stage_pre_rast(&drawn, g.clone(), [0xa1; 32]));
        let frag = Arc::new(Pending::stage_frag(&drawn, g, [0xa2; 32], None));
        let mut q = queue.lock().unwrap();
        assert_eq!(q.push(&drawn, QUEUED), Some(true), "the title creates it while the catalog is enumerated");
        assert_eq!(q.undrawn, 1);
        let mut batch = vec![pre.clone(), frag.clone()];
        if promote {
            batch.push(drawn.clone());
        }
        for p in &batch {
            let priority = batch_priority(p, &hot);
            if p.queue_state.load(Ordering::Relaxed) < priority {
                assert!(q.push(p, priority).is_some(), "promote={promote}: {}", p.key());
            }
        }
        assert_eq!(batch_priority(&drawn, &hot), HOT);
        assert_eq!(drawn.queue_state.load(Ordering::Acquire), if promote { HOT } else { QUEUED }, "promote={promote}");
        assert_eq!(q.hot.iter().any(|p| Arc::ptr_eq(p, &drawn)), promote);
        assert_eq!(q.undrawn, u64::from(!promote), "promote={promote}: a promoted job leaves the undrawn count");
        assert_eq!(q.blocking_stages.len(), 2);
        assert!(!q.hot_gate_open());

        let asked = test_gfx(&vs, Some(&ps), 2, 3);
        assert_eq!(q.push(&asked, REQUESTED), Some(true));
        assert!(Arc::ptr_eq(&q.pop_requested().expect("a foreground draw is served while stages are queued"), &asked));
        assert!(Arc::ptr_eq(&pop_background_pipeline(&mut q).expect("a queued blocking stage goes first"), &pre));
        assert!(Arc::ptr_eq(&pop_background_pipeline(&mut q).expect("the second blocking stage"), &frag));
        assert!(pop_background_pipeline(&mut q).is_none(), "promote={promote}: the drawn executable never links while a stage is in flight");
        let late = test_gfx(&vs, Some(&ps), 3, 3);
        assert_eq!(q.push(&late, REQUESTED), Some(true));
        assert!(Arc::ptr_eq(&q.pop_requested().expect("a foreground draw is served while stages are in flight"), &late));
        drop(q);

        drop(BlockingStageEnd::enter_in(&pre, &queue, &available));
        assert!(pop_background_pipeline(&mut queue.lock().unwrap()).is_none(), "promote={promote}: one stage is still in flight");
        drop(BlockingStageEnd::enter_in(&frag, &queue, &available));
        let mut q = queue.lock().unwrap();
        assert!(q.hot_gate_open());
        let linked = pop_background_pipeline(&mut q).expect("the drawn executable links once every stage ended");
        assert!(Arc::ptr_eq(&linked, &drawn), "promote={promote}");
        assert_eq!(drawn.queue_state.load(Ordering::Acquire), MAKING);
        assert!(pop_background_pipeline(&mut q).is_none(), "promote={promote}: its stale entry is passed over");
        assert_eq!(q.undrawn, 0);
    }
}

#[test]
fn f302_live_pixel_only_graphics_record_fails_reconciliation_alongside_valid_compute() {
    use super::super::created::CatalogDefect;
    for gpl in [true, false] {
        for scope in [GplPrewarmScope::FullCorpus, GplPrewarmScope::BoundedStartup] {
            let what = format!("gpl={gpl} scope={scope:?}");
            let compute = Arc::new(crate::pipeline::interface::tests::pending(vec![test_shader("compute", "f302_px_cs")], None));
            let mut g = GraphicsState::default();
            g.topology = 3;
            g.targets.num_render_targets = 1;
            let pixel_only = Arc::new(crate::pipeline::interface::tests::pending(vec![test_shader("pixel", "f302_px_only_ps")], Some(Box::new(g))));
            let jobs = vec![compute.clone(), pixel_only.clone()];
            let drawn: HashSet<String> = [compute.key().to_owned()].into();
            let drawn_px: HashSet<String> = [compute.key().to_owned(), pixel_only.key().to_owned()].into();
            let catalog = super::super::prepare::plan_catalog_prewarm(&jobs, &drawn, &HashSet::new(), scope, gpl, &[], Vec::new());
            assert!(
                catalog.defects.contains(&CatalogDefect::UnplannedSkip { key: pixel_only.key().to_owned() }),
                "{what}: a record with no vertex or mesh producer is a defect"
            );

            let mock = if gpl { LiveMock::gpl() } else { LiveMock::monolithic(true) };
            let bypass = scope == GplPrewarmScope::FullCorpus;
            if gpl && scope == GplPrewarmScope::BoundedStartup {
                let drawn_order = order_listed_with_policy(jobs.clone(), &drawn_px, scope, bypass, &LiveMock::gpl(), Vec::new());
                let queued = |list: &[Arc<Pending>]| list.iter().any(|p| Arc::ptr_eq(p, &pixel_only));
                assert!(!queued(&drawn_order.work.blocking), "{what}: a drawn pixel-only record is never queued blocking");
                assert!(!queued(&drawn_order.work.deferred), "{what}: a drawn pixel-only record is never queued deferred");
                assert!(drawn_order.reconciliation_defects >= 1, "{what}: a drawn pixel-only record still fails reconciliation");
            }
            let order = order_listed_with_policy(jobs, &drawn, scope, bypass, &mock, Vec::new());
            assert!(order.work.blocking.iter().any(|p| Arc::ptr_eq(p, &compute)), "{what}: the valid compute is planned");
            assert!(!order.work.blocking.iter().any(|p| Arc::ptr_eq(p, &pixel_only)), "{what}: never made");
            assert!(order.reconciliation_defects >= 1, "{what}");

            let ledger = Mutex::new(PrewarmLedger::new());
            register_listed_selected_in(&order.work.blocking, order.reconciliation_defects, &ledger);
            for p in &order.work.blocking {
                p.record_ledger_outcome(p.held_outcome(true), &ledger);
            }
            ledger.lock().unwrap().mark_enumeration_complete();
            let s = ledger.lock().unwrap().summary();
            assert_eq!((s.pending, s.failed, s.ready), (0, 0, order.work.blocking.len()), "{what}: {s:?}");
            assert!(s.reconciliation_defects >= 1, "{what}");
            assert!(!s.complete, "{what}: the pixel-only record keeps coverage incomplete: {s:?}");
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ExecutableAliasWrite {
    Exact,
    SwappedKey,
    LegacyV2,
    Copied,
}

type StageAliasWrite = fn(&FakeStageOps, &Pending, &vesuvite_gpu_abi::DeviceCapabilities) -> [u8; 32];

#[test]
fn f303_live_fresh_process_rejects_swapped_key_legacy_v2_and_copied_alias() {
    use super::super::host::sidecar;
    let mode = vesuvite_gpu_abi::identity::CacheModeSet::EMPTY;
    let [vs_p, vs_q] = ["f303_fresh_vs_p", "f303_fresh_vs_q"].map(|h| test_shader("vertex", h));
    let [ps_p, ps_q] = ["f303_fresh_ps_p", "f303_fresh_ps_q"].map(|h| test_shader("pixel", h));
    let other = test_gfx(&vs_q, Some(&ps_q), 1, 3);
    for kind in [AliasKind::Gpl, AliasKind::Monolithic] {
        for write in [ExecutableAliasWrite::Exact, ExecutableAliasWrite::SwappedKey, ExecutableAliasWrite::LegacyV2, ExecutableAliasWrite::Copied] {
            let what = format!("{kind:?} {write:?}");
            let p = test_gfx(&vs_p, Some(&ps_p), 1, 3);
            let ops = FakeStageOps::new();
            let alias = match write {
                ExecutableAliasWrite::Exact => ops.insert_exact_alias(kind, &p),
                ExecutableAliasWrite::SwappedKey => ops.insert_swapped_key_alias(kind, &p),
                ExecutableAliasWrite::LegacyV2 => ops.insert_legacy_exact_alias(kind, &p),
                ExecutableAliasWrite::Copied => ops.insert_copied_alias(kind, &other, &p),
            };
            let want = expected_identity_for_pending(&p, kind).unwrap();
            assert!(want.expected_ids.is_none(), "{what}: untranslated, so only the evidence binds the sidecar");
            assert!(ops.has_alias(&alias), "{what}: bare membership would accept it");
            let meta = sidecar::decode(&ops.get_sidecar(&alias).unwrap()).expect("a decodable sidecar");
            assert!(meta.matches_expected(&want), "{what}: the realized shape alone would accept it");
            let accepted = write == ExecutableAliasWrite::Exact;
            let resolved = resolve_pending_alias_exact(&p, &alias, kind, |k| ops.alias_keys(k), |k| ops.get_sidecar(k));
            assert_eq!(resolved.is_some(), accepted, "{what}");
            match kind {
                AliasKind::Gpl => {
                    let drawn: HashSet<String> = key_set([&p]).into_iter().collect();
                    let plan = plan_gpl_binary_prewarm_reconciled(vec![p.clone()], &drawn, &gpl_caps(), &ops, 1, GplPrewarmScope::BoundedStartup, Vec::new());
                    assert_eq!(plan.warm_startup_hits, usize::from(accepted), "{what}: only the exact bound alias restores");
                    assert!(plan.ordered.iter().any(|q| Arc::ptr_eq(q, &p)), "{what}: queued, so a rejected alias is rebuilt");
                }
                AliasKind::Monolithic | AliasKind::Compute => {
                    let mock = LiveMock::with(ops, vesuvite_gpu_abi::DeviceCapabilities::default());
                    assert_eq!(binary_store_trusted_keys(std::slice::from_ref(&p), mode, &mock).contains(p.key()), accepted, "{what}");
                    let order = plan_monolithic_live_prewarm_with_policy(vec![p.clone()], &HashSet::new(), GplPrewarmScope::FullCorpus, false, &mock, Vec::new());
                    assert_eq!(order.work.blocking.iter().any(|q| Arc::ptr_eq(q, &p)), !accepted, "{what}: a rejected alias is rebuilt");
                    assert_eq!(p.warmed.load(Ordering::Acquire), accepted, "{what}: only the exact bound alias is left to its first draw");
                }
            }
        }
    }
    for s in [&vs_p, &vs_q, &ps_p, &ps_q] {
        assert!(s.translated.get().is_none(), "{}: a fresh process decides without translating", s.hash);
    }

    let spv = vesuvite_shader::emit_spirv::SpirvCapabilities::default();
    let vs = translated_test_shader("vertex", "f303_fresh_stage_vs", spv);
    let ps = translated_test_shader("pixel", "f303_fresh_stage_ps", spv);
    let bound_pre: StageAliasWrite = |o, p, c| o.insert_pre_stage(p, c);
    let unbound_pre: StageAliasWrite = |o, p, c| o.insert_unbound_pre_stage(p, c);
    let swapped_pre: StageAliasWrite = |o, p, c| o.insert_swapped_key_pre_stage(p, c);
    let bound_frag: StageAliasWrite = |o, p, _| o.insert_frag_stage(p);
    let unbound_frag: StageAliasWrite = |o, p, _| o.insert_unbound_frag_stage(p);
    let cases = [
        ("bound v2 pair", bound_pre, bound_frag, (false, false)),
        ("unbound v1 pre-raster", unbound_pre, bound_frag, (true, false)),
        ("unbound v1 fragment", bound_pre, unbound_frag, (false, true)),
        ("swapped key pre-raster", swapped_pre, bound_frag, (true, false)),
    ];
    for (what, write_pre, write_frag, (pre_rejected, frag_rejected)) in cases {
        let p = test_gfx(&vs, Some(&ps), 1, 3);
        let caps = gpl_caps();
        let ops = FakeStageOps::new();
        write_pre(&ops, &p, &caps);
        write_frag(&ops, &p, &caps);
        let plan = plan_gpl_binary_prewarm_reconciled(vec![p.clone()], &HashSet::new(), &caps, &ops, 1, GplPrewarmScope::FullCorpus, Vec::new());
        assert_eq!((plan.pre_rast_jobs, plan.frag_jobs), (usize::from(pre_rejected), usize::from(frag_rejected)), "GPL {what}");

        let p = test_gfx(&vs, Some(&ps), 1, 3);
        let caps = super::super::host::active_device_caps();
        let mock = LiveMock::monolithic(true);
        write_pre(&mock.stage, &p, &caps);
        write_frag(&mock.stage, &p, &caps);
        let accepted = !pre_rejected && !frag_rejected;
        assert_eq!(binary_store_trusted_keys(std::slice::from_ref(&p), mode, &mock).contains(p.key()), accepted, "monolithic {what}");
        let order = plan_monolithic_live_prewarm_with_policy(vec![p.clone()], &HashSet::new(), GplPrewarmScope::FullCorpus, false, &mock, Vec::new());
        assert_eq!(order.work.blocking.iter().any(|q| Arc::ptr_eq(q, &p)), !accepted, "monolithic {what}: rebuilt unless its stage pair verifies");
    }
}

#[test]
fn f303_live_frag_group_shortcut_rejects_missing_variant_or_mismatched_ps_keys() {
    use super::super::host::sidecar;
    let caps = gpl_caps();
    let mode = vesuvite_gpu_abi::identity::CacheModeSet::EMPTY;
    let sample_rate = vesuvite_shader::emit_spirv::SpirvCapabilities(vesuvite_shader::emit_spirv::SpirvCapabilities::SAMPLE_RATE);
    let vs = translated_test_shader("vertex", "f303_group_vs", vesuvite_shader::emit_spirv::SpirvCapabilities::default());
    let ps = translated_test_shader("pixel", "f303_group_ps", sample_rate);
    let variant = |samples: u32| {
        let mut g = GraphicsState::default();
        g.topology = 3;
        g.samples.count = samples;
        Arc::new(crate::pipeline::interface::tests::pending(vec![vs.clone(), ps.clone()], Some(Box::new(g))))
    };
    let (p1, p4) = (variant(1), variant(4));
    let ps_alias = sidecar::frag_ps_alias(Some(&ps_name("f303_group_ps")), mode);
    let expected_cov = sidecar::frag_ps_coverage_sidecar(
        Some(&ps_name("f303_group_ps")),
        vec![
            sidecar::frag_coverage_entry_of(p1.shaders(), p1.effective_graphics().unwrap()).unwrap().1,
            sidecar::frag_coverage_entry_of(p4.shaders(), p4.effective_graphics().unwrap()).unwrap().1,
        ],
    );
    let only_p1_cov = sidecar::frag_ps_coverage_sidecar(
        Some(&ps_name("f303_group_ps")),
        vec![sidecar::frag_coverage_entry_of(p1.shaders(), p1.effective_graphics().unwrap()).unwrap().1],
    );
    let probe = FakeStageOps::new();
    let (s1, s4) = (probe.frag_stage_of(&p1).0, probe.frag_stage_of(&p4).0);
    assert_ne!(s1, s4, "two fragment variants of one pixel shader");
    let mut union = vec![s1, s4];
    union.sort_unstable();
    let stray = [0x77u8; 32];
    let plan = |ops: &FakeStageOps| {
        plan_gpl_binary_prewarm_reconciled(vec![p1.clone(), p4.clone()], &HashSet::new(), &caps, ops, 1, GplPrewarmScope::FullCorpus, Vec::new())
    };
    let frag_aliases = |plan: &GplBinaryPlan| -> Vec<[u8; 32]> {
        plan.ordered
            .iter()
            .filter_map(|p| match &p.stage_prewarm {
                Some(StagePrewarm::Frag { stage_alias, .. }) => Some(*stage_alias),
                _ => None,
            })
            .collect()
    };
    let shortcut = |ops: &FakeStageOps, what: &str| {
        let plan = plan(ops);
        assert!(frag_aliases(&plan).is_empty() && plan.healed_ps_aliases.is_empty(), "{what}: the covered group is skipped whole");
    };

    let exact = FakeStageOps::new();
    exact.insert_frag_stage(&p1);
    exact.insert_frag_stage(&p4);
    exact.bind_keys(&ps_alias, &union, &expected_cov);
    shortcut(&exact, "both variants verify and the PS alias holds their exact sorted union");

    type CorruptVariant = fn(&FakeStageOps, &Pending, &Pending);
    let corrupt: [(&str, CorruptVariant); 4] = [
        ("missing variant", |_, _, _| {}),
        ("unbound v1 variant", |o, _, p4| {
            o.insert_unbound_frag_stage(p4);
        }),
        ("variant sidecar copied from its sibling", |o, p1, p4| {
            o.insert_copied_frag_stage(p1, p4);
        }),
        ("variant bound to a swapped key", |o, _, p4| {
            let (alias, meta) = o.frag_stage_of(p4);
            o.store_alias(alias, vec![swapped_key(alias)], sidecar::encode_frag_stage_sidecar_bound(&alias, &meta, &alias));
        }),
    ];
    for (what, write_p4) in corrupt {
        let ops = FakeStageOps::new();
        ops.insert_frag_stage(&p1);
        write_p4(&ops, &p1, &p4);
        ops.stored.lock().unwrap().insert(s4);
        ops.bind_keys(&ps_alias, &union, &expected_cov);
        assert_eq!(ops.alias_keys(&ps_alias).map(|mut k| { k.sort_unstable(); k }), Some(union.clone()), "{what}");
        assert_eq!(ops.get_sidecar(&ps_alias).as_deref(), Some(expected_cov.as_slice()), "{what}");
        let rebuilt = plan(&ops);
        assert_eq!(frag_aliases(&rebuilt), [s4], "{what}: the unverified variant is rebuilt, never skipped by the group shortcut");
        for p in &rebuilt.ordered {
            p.run_stage_prewarm(&ops);
        }
        shortcut(&ops, what);
    }

    let mismatched: [(&str, Vec<[u8; 32]>, [u8; 32]); 4] = [
        ("an extra stored key", vec![s1, s4, stray], expected_cov),
        ("a stale key in place of a variant's", vec![s1, stray], expected_cov),
        ("a subset of the variant keys", vec![s1], expected_cov),
        ("an exact union under a stale coverage sidecar", union.clone(), only_p1_cov),
    ];
    for (what, ps_keys, cov) in mismatched {
        let ops = FakeStageOps::new();
        ops.insert_frag_stage(&p1);
        ops.insert_frag_stage(&p4);
        ops.stored.lock().unwrap().insert(stray);
        ops.bind_keys(&ps_alias, &ps_keys, &cov);
        assert!(ops.alias_keys(&ps_alias).is_some(), "{what}: a non-empty stored PS alias");
        let healed = plan(&ops);
        assert!(frag_aliases(&healed).is_empty(), "{what}: both variants verify, so nothing recompiles");
        assert_eq!(healed.healed_ps_aliases, [(ps_alias, union.clone(), expected_cov)], "{what}: the PS alias is healed, never trusted");
        ops.apply_healed(&healed);
        shortcut(&ops, what);
    }
}

#[test]
fn gpl_pbin_disables_speculative_quad_and_frag_precompile_while_demand_still_notes_quad() {
    let vs = test_shader("vertex", "w17_gpl_pbin_quad_vs");
    let ps = test_shader("pixel", "w17_gpl_pbin_quad_ps");
    let base = test_gfx(&vs, Some(&ps), 1, 3);

    for commit_low in [false, true] {
        for first_ask in [false, true] {
            assert!(!eager_quad_variant(&base, commit_low, true));
            assert_eq!(
                speculative_quad_work(&base, first_ask, commit_low, true),
                SpeculativeQuadWork::None,
                "GPL+pbin never queues speculative quad builds or frag precompiles"
            );
        }
    }

    assert_eq!(speculative_quad_work(&base, true, false, false), SpeculativeQuadWork::QueueVariant);
    assert_eq!(speculative_quad_work(&base, false, false, false), SpeculativeQuadWork::None);
    assert_eq!(speculative_quad_work(&base, true, true, false), SpeculativeQuadWork::QueueFragPrecompile);

    queue_quad_frag_precompile_with(&base, true);
    assert!(base.quad_frag_settled.load(Ordering::Acquire));

    let dir = std::env::temp_dir().join(format!("vesuvite-quad-demand-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    crate::pipeline::blobs::use_pipeline_cache(dir);
    let quad = quad_variant(&base);
    assert!(quad.is_quad());
    assert_eq!(quad.base_key(), Some(base.key()));
    residency::note_first_ask(&quad);
    if let Some(res) = crate::pipeline::created::save() {
        res.unwrap();
    }
    assert!(crate::pipeline::created::quads().contains(base.key()), "explicit quad demand records note_quad");
    assert!(crate::pipeline::created::drawn().contains(quad.key()));
}

#[test]
fn depth_only_graphics_skips_stage_frag_under_probing_and_keeps_pre_rast() {
    let caps = gpl_caps();
    let vs_depth = test_shader("vertex", "w17_depth_only_vs");
    let vs_color = test_shader("vertex", "w17_color_vs");
    let ps_color = test_shader("pixel", "w17_color_ps");
    let depth_only = test_gfx(&vs_depth, None, 1, 3);
    let with_ps = test_gfx(&vs_color, Some(&ps_color), 1, 3);

    let probing_ops = FakeStageOps::new();
    assert!(probing_ops.binary_active());
    let plan = plan_gpl_binary_prewarm_reconciled(
        vec![depth_only.clone()],
        &HashSet::new(),
        &caps,
        &probing_ops,
        1,
        GplPrewarmScope::FullCorpus,
        Vec::new(),
    );
    assert_eq!(plan.pre_rast_jobs, 1, "depth-only pipeline still plans its pre-rast stage");
    assert_eq!(plan.frag_jobs, 0, "depth-only pipeline skips stage-frag under binary store probing");
    assert!(plan.healed_ps_aliases.is_empty());
    assert!(plan.ordered.iter().any(|p| matches!(p.stage_prewarm, Some(StagePrewarm::PreRast { .. }))));
    assert!(!plan.ordered.iter().any(|p| matches!(p.stage_prewarm, Some(StagePrewarm::Frag { .. }))));

    let mixed = plan_gpl_binary_prewarm_reconciled(
        vec![depth_only.clone(), with_ps.clone()],
        &HashSet::new(),
        &caps,
        &probing_ops,
        1,
        GplPrewarmScope::FullCorpus,
        Vec::new(),
    );
    assert_eq!(mixed.pre_rast_jobs, 2);
    assert_eq!(mixed.frag_jobs, 1, "pixel-shader sibling still plans its stage-frag job");

    let mut non_probing_ops = FakeStageOps::new();
    non_probing_ops.binary_active = false;
    let non_probing = plan_gpl_binary_prewarm_reconciled(
        vec![depth_only],
        &HashSet::new(),
        &caps,
        &non_probing_ops,
        1,
        GplPrewarmScope::FullCorpus,
        Vec::new(),
    );
    assert_eq!(non_probing.pre_rast_jobs, 1);
    assert_eq!(non_probing.frag_jobs, 1, "probing=false preserves existing depth-only frag stage planning");
}

#[test]
fn pbin_keep_resident_warm_graphics_skips_redundant_warm_prepass() {
    use vesuvite_gpu_abi::PipelineId;

    struct CountingMakeBackend {
        pbin_active: bool,
        residency: MakeResidency,
        warm_calls: AtomicUsize,
        build_calls: AtomicUsize,
    }

    impl CountingMakeBackend {
        fn new(pbin_active: bool, residency: MakeResidency) -> Self {
            Self {
                pbin_active,
                residency,
                warm_calls: AtomicUsize::new(0),
                build_calls: AtomicUsize::new(0),
            }
        }
    }

    impl LiveMakeBackend for CountingMakeBackend {
        fn run_stage(&self, _p: &Pending) -> Option<bool> {
            None
        }

        fn build(
            &self,
            shaders: &[Arc<Shader>],
            graphics: Option<&Arc<GraphicsState>>,
            quad: bool,
            key: &str,
        ) -> Option<HostPipeline> {
            self.build_calls.fetch_add(1, Ordering::Relaxed);
            Some(HostPipeline {
                compute: shaders.len() == 1 && shaders[0].stage == "compute",
                mesh: false,
                id: PipelineId::from_raw(1).expect("non-zero pipeline id"),
                layout: crate::pipeline::interface::tests::a_layout(true),
                stages: Vec::new(),
                slots: 0,
                inputs: Vec::new(),
                rects: false,
                name: key.to_owned(),
                state: String::new(),
                samples: 1,
                sample_mask: u32::MAX,
                quad_stage: quad,
                graphics: graphics.cloned(),
                card_name: OnceLock::new(),
                of_binds: Default::default(),
            })
        }

        fn warm_graphics(
            &self,
            _shaders: &[Arc<Shader>],
            _graphics: Option<&GraphicsState>,
            _quad: bool,
            _pin: bool,
            _key: &str,
        ) -> super::super::host::WarmOutcome {
            self.warm_calls.fetch_add(1, Ordering::Relaxed);
            super::super::host::WarmOutcome::Warmed(None)
        }

        fn keep_resident(&self, _p: &Pending) -> MakeResidency {
            self.residency
        }

        fn pipeline_binary_active(&self) -> bool {
            self.pbin_active
        }
    }

    let _counters = global_counters();
    let keep_drawn = MakeResidency { keep_drawn: true, keep_quad: false, keep_graphics: false };
    let release_after_warm = MakeResidency { keep_drawn: false, keep_quad: false, keep_graphics: false };

    let p_pbin = test_gfx(
        &test_shader("vertex", "w17_pbin_skip_vs_a"),
        Some(&test_shader("pixel", "w17_pbin_skip_ps_a")),
        1,
        3,
    );
    super::super::blobs::linux_invalidate_warmed(&p_pbin.warm_name());
    let ops_pbin = CountingMakeBackend::new(true, keep_drawn);
    let ledger = Mutex::new(PrewarmLedger::new());
    ledger.lock().unwrap().register_with_obligation([(p_pbin.ledger_key(), KeyObligation::RetainedExecutable)], 0);
    ledger.lock().unwrap().mark_enumeration_complete();
    p_pbin.make_with(&ops_pbin, &ledger);
    assert_eq!(ops_pbin.warm_calls.load(Ordering::Relaxed), 0, "pbin keep_resident skips warm_graphics pre-pass");
    assert_eq!(ops_pbin.build_calls.load(Ordering::Relaxed), 1, "pbin keep_resident calls build directly");
    assert!(p_pbin.made.get().is_some_and(Option::is_some));
    assert_eq!(p_pbin.ledger_outcome(), LedgerOutcome::RetainedReady);
    assert!(ledger.lock().unwrap().summary().complete);
    assert!(super::super::blobs::linux_key_warmed(&p_pbin.warm_name()));
    super::super::blobs::linux_invalidate_warmed(&p_pbin.warm_name());

    let p_non_pbin = test_gfx(
        &test_shader("vertex", "w17_pbin_skip_vs_b"),
        Some(&test_shader("pixel", "w17_pbin_skip_ps_b")),
        1,
        3,
    );
    super::super::blobs::linux_invalidate_warmed(&p_non_pbin.warm_name());
    let before_made = super::super::blobs::MADE.load(Ordering::Relaxed);
    let ops_non_pbin = CountingMakeBackend::new(false, keep_drawn);
    let ledger_non_pbin = Mutex::new(PrewarmLedger::new());
    p_non_pbin.make_with(&ops_non_pbin, &ledger_non_pbin);
    assert_eq!(ops_non_pbin.warm_calls.load(Ordering::Relaxed), 1, "non-pbin keeps warm_graphics pre-pass");
    assert_eq!(ops_non_pbin.build_calls.load(Ordering::Relaxed), 1);
    assert!(super::super::blobs::MADE.load(Ordering::Relaxed) >= before_made + 1);
    super::super::blobs::linux_invalidate_warmed(&p_non_pbin.warm_name());

    let p_release = test_gfx(
        &test_shader("vertex", "w17_pbin_skip_vs_c"),
        Some(&test_shader("pixel", "w17_pbin_skip_ps_c")),
        1,
        3,
    );
    super::super::blobs::linux_invalidate_warmed(&p_release.warm_name());
    let ops_release = CountingMakeBackend::new(true, release_after_warm);
    let ledger_release = Mutex::new(PrewarmLedger::new());
    ledger_release.lock().unwrap().register_with_obligation([(p_release.ledger_key(), KeyObligation::WarmOnly)], 0);
    ledger_release.lock().unwrap().mark_enumeration_complete();
    p_release.make_with(&ops_release, &ledger_release);
    assert_eq!(ops_release.warm_calls.load(Ordering::Relaxed), 1, "keep_resident=false still runs warm_graphics");
    assert_eq!(ops_release.build_calls.load(Ordering::Relaxed), 0);
    assert!(p_release.made.get().is_none() && p_release.warmed.load(Ordering::Acquire));
    assert_eq!(p_release.ledger_outcome(), LedgerOutcome::WarmOnlyReady);
    assert!(ledger_release.lock().unwrap().summary().complete);
    super::super::blobs::linux_invalidate_warmed(&p_release.warm_name());

    let p_restore = test_gfx(
        &test_shader("vertex", "w17_pbin_skip_vs_d"),
        Some(&test_shader("pixel", "w17_pbin_skip_ps_d")),
        1,
        3,
    );
    p_restore.restore_only.store(true, Ordering::Release);
    let ops_restore = CountingMakeBackend::new(true, keep_drawn);
    let ledger_restore = Mutex::new(PrewarmLedger::new());
    p_restore.make_with(&ops_restore, &ledger_restore);
    assert_eq!(ops_restore.build_calls.load(Ordering::Relaxed), 0, "restore_only never falls through to build");
    assert!(p_restore.made.get().is_none() && p_restore.warmed.load(Ordering::Acquire));
}

mod trace_validator_tests {
    use self::gameplay_trace_validator::*;
    use std::collections::BTreeSet;

    mod gameplay_trace_validator {
        use std::collections::BTreeSet;

        pub const MIN_TRACE_SECS: f64 = 60.0;
        pub const DEFAULT_MAX_GAP_SECS: f64 = 5.0;
        const FPS_TELEMETRY_MARKER: &str = "fps_telemetry:";
        const DISPATCH_PIPELINE_MISSING: &str = "dispatch_pipeline_missing";
        const FLUSH_MAX_FRAMES: u64 = 60;
        const FLUSH_MAX_SECS: f64 = 2.0;
        const FLUSH_LAST_FRAME_SLACK_SECS: f64 = 0.25;
        const CADENCE_TOL_SECS: f64 = 0.5;
        const WINDOW_SEQ_KEY: &str = "win=";

        #[derive(Debug, Clone, PartialEq)]
        pub struct GameplayTraceSummary {
            /// Independent count of flushed reports; `None` means the caller has no such evidence.
            pub expected_window_count: Option<usize>,
            pub dispatch_count: u64,
            pub draw_count: u64,
            pub expected_covered_keys: BTreeSet<String>,
            pub actual_covered_keys: BTreeSet<String>,
            pub pending_selected_keys: usize,
            pub failed_selected_keys: usize,
            pub first_use_compiles: usize,
            pub new_keys_observed: usize,
            pub driver_misses_observed: usize,
        }

        #[derive(Debug, Clone, Copy, PartialEq, Eq)]
        pub enum WindowDefect {
            Timestamp,
            Frame,
            FrameMs,
            MissingDropped,
            MalformedDropped,
            Sequence,
        }

        #[derive(Debug, Clone, PartialEq)]
        pub enum TraceViolation {
            NoWindows,
            MalformedWindow { line: usize, defect: WindowDefect },
            TimestampReset { line: usize, previous_secs: f64, secs: f64 },
            TimestampGap { line: usize, previous_secs: f64, secs: f64, gap_secs: f64 },
            FrameReset { line: usize, previous: u64, frame: u64 },
            FrameStalled { line: usize, frame: u64 },
            MissingReport { line: usize, prev_frame: u64, cur_frame: u64, delta_frames: u64, delta_secs: f64 },
            CadenceMismatch { line: usize, delta_frames: u64, delta_secs: f64, implied_secs: f64 },
            WindowSequenceGap { line: usize, previous: Option<u64>, seq: Option<u64> },
            WindowCountMismatch { expected: usize, observed: usize },
            MissingContinuityEvidence,
            InsufficientSpan { span_secs: f64, required_secs: f64 },
            DispatchPipelineMissing { total: u64, windows: Vec<(usize, u64)> },
            NoDispatches,
            NoDraws,
            PendingSelectedKeys(usize),
            FailedSelectedKeys(usize),
            FirstUseCompiles(usize),
            CoveredKeyMismatch { missing: BTreeSet<String>, unexpected: BTreeSet<String> },
        }

        #[derive(Debug, Clone, PartialEq)]
        pub struct TraceValidationReport {
            pub windows: usize,
            pub span_secs: f64,
            pub total_dispatch_pipeline_missing: u64,
            pub dispatch_count: u64,
            pub draw_count: u64,
            pub new_keys_observed: usize,
            pub driver_misses_observed: usize,
        }

        #[derive(Debug, Clone, PartialEq)]
        pub struct TraceWindow {
            pub line: usize,
            pub timestamp_secs: f64,
            pub frame: u64,
            pub frame_ms: f64,
            pub dispatch_pipeline_missing: u64,
            pub seq: Option<u64>,
        }

        fn parse_iso_utc(token: &str) -> Option<f64> {
            let (date, time) = token.strip_suffix('Z')?.split_once('T')?;
            let mut date = date.split('-');
            let year: i64 = date.next()?.parse().ok()?;
            let month: i64 = date.next()?.parse().ok()?;
            let day: i64 = date.next()?.parse().ok()?;
            let mut time = time.split(':');
            let hour: u32 = time.next()?.parse().ok()?;
            let minute: u32 = time.next()?.parse().ok()?;
            let second: f64 = time.next()?.parse().ok()?;
            let in_range = date.next().is_none()
                && time.next().is_none()
                && (1..=12).contains(&month)
                && (1..=31).contains(&day)
                && hour < 24
                && minute < 60
                && (0.0..61.0).contains(&second);
            if !in_range {
                return None;
            }
            let year = if month <= 2 { year - 1 } else { year };
            let era = year.div_euclid(400);
            let year_of_era = year.rem_euclid(400);
            let day_of_year = (153 * (if month > 2 { month - 3 } else { month + 9 }) + 2) / 5 + day - 1;
            let day_of_era = year_of_era * 365 + year_of_era / 4 - year_of_era / 100 + day_of_year;
            let days = era * 146_097 + day_of_era - 719_468;
            Some(days as f64 * 86_400.0 + f64::from(hour) * 3_600.0 + f64::from(minute) * 60.0 + second)
        }

        pub fn parse_timestamp(prefix: &str) -> Option<f64> {
            let prefix = prefix.trim_start();
            let token = match prefix.strip_prefix('[') {
                Some(rest) => rest.split(']').next()?,
                None => prefix.split_whitespace().next()?,
            }
            .trim();
            parse_iso_utc(token).or_else(|| token.parse::<f64>().ok().filter(|secs| secs.is_finite() && *secs >= 0.0))
        }

        fn parse_frame(body: &str) -> Option<u64> {
            let mut tokens = body.split_whitespace().filter_map(|token| token.strip_prefix("frame="));
            let value = tokens.next()?;
            if tokens.next().is_some() || value.is_empty() || !value.bytes().all(|b| b.is_ascii_digit()) {
                return None;
            }
            value.parse().ok()
        }

        fn parse_frame_ms(body: &str) -> Option<f64> {
            let mut tokens = body.split_whitespace().filter_map(|token| token.strip_prefix("frame_ms="));
            let value = tokens.next()?;
            if tokens.next().is_some() {
                return None;
            }
            value.parse::<f64>().ok().filter(|ms| ms.is_finite() && *ms > 0.0)
        }

        fn parse_window_seq(body: &str) -> Result<Option<u64>, WindowDefect> {
            let mut tokens = body.split_whitespace().filter_map(|token| token.strip_prefix(WINDOW_SEQ_KEY));
            let Some(value) = tokens.next() else {
                return Ok(None);
            };
            if tokens.next().is_some() || value.is_empty() || !value.bytes().all(|b| b.is_ascii_digit()) {
                return Err(WindowDefect::Sequence);
            }
            value.parse().map(Some).map_err(|_| WindowDefect::Sequence)
        }

        fn parse_dropped(body: &str) -> Result<u64, WindowDefect> {
            let mut tokens = body.split_whitespace().filter_map(|token| token.strip_prefix("dropped=["));
            let token = tokens.next().ok_or(WindowDefect::MissingDropped)?;
            if tokens.next().is_some() {
                return Err(WindowDefect::MalformedDropped);
            }
            let inner = token.strip_suffix(']').ok_or(WindowDefect::MalformedDropped)?;
            if inner.is_empty() {
                return Ok(0);
            }
            let mut seen = BTreeSet::new();
            let mut missing = 0;
            for entry in inner.split(',') {
                let (name, count) = entry.split_once('=').ok_or(WindowDefect::MalformedDropped)?;
                let name_ok = !name.is_empty() && name.bytes().all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_');
                let count_ok = !count.is_empty() && count.bytes().all(|b| b.is_ascii_digit());
                if !name_ok || !count_ok || !seen.insert(name) {
                    return Err(WindowDefect::MalformedDropped);
                }
                let count: u64 = count.parse().map_err(|_| WindowDefect::MalformedDropped)?;
                if name == DISPATCH_PIPELINE_MISSING {
                    missing = count;
                }
            }
            Ok(missing)
        }

        pub fn parse_fps_telemetry_line(line_no: usize, line: &str) -> Result<Option<TraceWindow>, TraceViolation> {
            let Some(at) = line.find(FPS_TELEMETRY_MARKER) else {
                return Ok(None);
            };
            let malformed = |defect| TraceViolation::MalformedWindow { line: line_no, defect };
            let timestamp_secs = parse_timestamp(&line[..at]).ok_or_else(|| malformed(WindowDefect::Timestamp))?;
            let body = &line[at + FPS_TELEMETRY_MARKER.len()..];
            let frame = parse_frame(body).ok_or_else(|| malformed(WindowDefect::Frame))?;
            let frame_ms = parse_frame_ms(body).ok_or_else(|| malformed(WindowDefect::FrameMs))?;
            let dispatch_pipeline_missing = parse_dropped(body).map_err(malformed)?;
            let seq = parse_window_seq(body).map_err(malformed)?;
            Ok(Some(TraceWindow { line: line_no, timestamp_secs, frame, frame_ms, dispatch_pipeline_missing, seq }))
        }

        fn check_window_cadence(prev: &TraceWindow, cur: &TraceWindow, continuous: bool, violations: &mut Vec<TraceViolation>) {
            let delta_frames = cur.frame - prev.frame;
            let delta_secs = cur.timestamp_secs - prev.timestamp_secs;
            let frame_secs = cur.frame_ms / 1000.0;
            let implied_secs = delta_frames as f64 * frame_secs;
            // Frames before the window's last end under the flush deadline; the last may overshoot it by one frame.
            let flushed_early_frames_secs = (delta_frames - 1) as f64 * frame_secs;
            let skipped = !continuous
                && (delta_frames > FLUSH_MAX_FRAMES
                    || flushed_early_frames_secs >= FLUSH_MAX_SECS + FLUSH_LAST_FRAME_SLACK_SECS
                    || delta_secs > implied_secs + CADENCE_TOL_SECS);
            if skipped {
                violations.push(TraceViolation::MissingReport {
                    line: cur.line,
                    prev_frame: prev.frame,
                    cur_frame: cur.frame,
                    delta_frames,
                    delta_secs,
                });
            } else if delta_secs + CADENCE_TOL_SECS < implied_secs {
                violations.push(TraceViolation::CadenceMismatch { line: cur.line, delta_frames, delta_secs, implied_secs });
            }
        }

        fn check_window_sequence(windows: &[TraceWindow], max_gap_secs: f64, violations: &mut Vec<TraceViolation>) {
            let sequenced = windows.iter().any(|w| w.seq.is_some());
            for pair in windows.windows(2) {
                let (prev, cur) = (&pair[0], &pair[1]);
                let continuous = matches!((prev.seq, cur.seq), (Some(p), Some(c)) if p.checked_add(1) == Some(c));
                if sequenced && !continuous {
                    violations.push(TraceViolation::WindowSequenceGap { line: cur.line, previous: prev.seq, seq: cur.seq });
                }
                if cur.timestamp_secs <= prev.timestamp_secs {
                    violations.push(TraceViolation::TimestampReset {
                        line: cur.line,
                        previous_secs: prev.timestamp_secs,
                        secs: cur.timestamp_secs,
                    });
                } else if cur.timestamp_secs - prev.timestamp_secs > max_gap_secs {
                    violations.push(TraceViolation::TimestampGap {
                        line: cur.line,
                        previous_secs: prev.timestamp_secs,
                        secs: cur.timestamp_secs,
                        gap_secs: cur.timestamp_secs - prev.timestamp_secs,
                    });
                }
                if cur.frame < prev.frame {
                    violations.push(TraceViolation::FrameReset { line: cur.line, previous: prev.frame, frame: cur.frame });
                } else if cur.frame == prev.frame {
                    violations.push(TraceViolation::FrameStalled { line: cur.line, frame: cur.frame });
                }
                if cur.timestamp_secs > prev.timestamp_secs && cur.frame > prev.frame {
                    check_window_cadence(prev, cur, continuous, violations);
                }
            }
        }

        pub fn validate_gameplay_trace(
            log: &str,
            summary: &GameplayTraceSummary,
            max_gap_secs: f64,
        ) -> Result<TraceValidationReport, Vec<TraceViolation>> {
            let mut violations = Vec::new();
            let mut windows = Vec::new();
            let mut reports = 0usize;
            for (index, line) in log.lines().enumerate() {
                match parse_fps_telemetry_line(index + 1, line) {
                    Ok(Some(window)) => {
                        reports += 1;
                        windows.push(window);
                    }
                    Ok(None) => {}
                    Err(violation) => {
                        reports += 1;
                        violations.push(violation);
                    }
                }
            }
            let span_secs = match (windows.first(), windows.last()) {
                (Some(first), Some(last)) => last.timestamp_secs - first.timestamp_secs,
                _ => 0.0,
            };
            if windows.is_empty() {
                violations.push(TraceViolation::NoWindows);
            } else {
                check_window_sequence(&windows, max_gap_secs, &mut violations);
                if span_secs < MIN_TRACE_SECS {
                    violations.push(TraceViolation::InsufficientSpan { span_secs, required_secs: MIN_TRACE_SECS });
                }
            }
            let fully_sequenced = !windows.is_empty() && windows.iter().all(|w| w.seq.is_some());
            if !windows.is_empty() && summary.expected_window_count.is_none() && !fully_sequenced {
                violations.push(TraceViolation::MissingContinuityEvidence);
            }
            if let Some(expected) = summary.expected_window_count.filter(|&expected| expected != reports) {
                violations.push(TraceViolation::WindowCountMismatch { expected, observed: reports });
            }
            let total_dispatch_pipeline_missing = windows.iter().fold(0u64, |sum, w| sum.saturating_add(w.dispatch_pipeline_missing));
            if total_dispatch_pipeline_missing != 0 {
                let windows = windows.iter().filter(|w| w.dispatch_pipeline_missing != 0).map(|w| (w.line, w.dispatch_pipeline_missing)).collect();
                violations.push(TraceViolation::DispatchPipelineMissing { total: total_dispatch_pipeline_missing, windows });
            }
            if summary.dispatch_count == 0 {
                violations.push(TraceViolation::NoDispatches);
            }
            if summary.draw_count == 0 {
                violations.push(TraceViolation::NoDraws);
            }
            if summary.pending_selected_keys != 0 {
                violations.push(TraceViolation::PendingSelectedKeys(summary.pending_selected_keys));
            }
            if summary.failed_selected_keys != 0 {
                violations.push(TraceViolation::FailedSelectedKeys(summary.failed_selected_keys));
            }
            if summary.first_use_compiles != 0 {
                violations.push(TraceViolation::FirstUseCompiles(summary.first_use_compiles));
            }
            if summary.actual_covered_keys != summary.expected_covered_keys {
                violations.push(TraceViolation::CoveredKeyMismatch {
                    missing: summary.expected_covered_keys.difference(&summary.actual_covered_keys).cloned().collect(),
                    unexpected: summary.actual_covered_keys.difference(&summary.expected_covered_keys).cloned().collect(),
                });
            }
            if !violations.is_empty() {
                return Err(violations);
            }
            Ok(TraceValidationReport {
                windows: windows.len(),
                span_secs,
                total_dispatch_pipeline_missing,
                dispatch_count: summary.dispatch_count,
                draw_count: summary.draw_count,
                new_keys_observed: summary.new_keys_observed,
                driver_misses_observed: summary.driver_misses_observed,
            })
        }
    }

    const BASE_EPOCH_SECS: f64 = 1_797_249_600.0;
    const CLEAN: &str = "dropped=[]";
    const FIRST_WINDOW_LINE: usize = 2;

    const FPS30_FRAME_MS: f64 = 100.0 / 3.0;

    #[derive(Clone, Copy)]
    struct Cadence {
        step_ms: u64,
        frames: u64,
        frame_ms: f64,
    }

    const FPS60: Cadence = Cadence { step_ms: 1000, frames: 60, frame_ms: 1000.0 / 60.0 };
    const FPS30: Cadence = Cadence { step_ms: 2000, frames: 60, frame_ms: FPS30_FRAME_MS };
    const FPS20: Cadence = Cadence { step_ms: 2000, frames: 40, frame_ms: 50.0 };
    const FPS10: Cadence = Cadence { step_ms: 2000, frames: 20, frame_ms: 100.0 };
    const STALL: Cadence = Cadence { step_ms: 2000, frames: 1, frame_ms: 2000.0 };

    struct WindowSpec {
        offset_ms: u64,
        frame: u64,
        frame_ms: f64,
        dropped: String,
        seq: Option<u64>,
    }

    fn keys(items: &[&str]) -> BTreeSet<String> {
        items.iter().map(|k| k.to_string()).collect()
    }

    fn clean_summary() -> GameplayTraceSummary {
        GameplayTraceSummary {
            expected_window_count: None,
            dispatch_count: 48_211,
            draw_count: 9_870,
            expected_covered_keys: keys(&["gfx:a1", "gfx:b2", "cs:c3"]),
            actual_covered_keys: keys(&["gfx:a1", "gfx:b2", "cs:c3"]),
            pending_selected_keys: 0,
            failed_selected_keys: 0,
            first_use_compiles: 0,
            new_keys_observed: 4,
            driver_misses_observed: 2,
        }
    }

    fn with_count(expected: usize) -> GameplayTraceSummary {
        GameplayTraceSummary { expected_window_count: Some(expected), ..clean_summary() }
    }

    fn counted(windows: &[WindowSpec]) -> GameplayTraceSummary {
        with_count(windows.len())
    }

    fn windows_at(offsets_ms: &[u64]) -> Vec<WindowSpec> {
        offsets_ms
            .iter()
            .enumerate()
            .map(|(i, &offset_ms)| WindowSpec { offset_ms, frame: 600 + i as u64 * FPS30.frames, frame_ms: FPS30.frame_ms, dropped: CLEAN.to_string(), seq: None })
            .collect()
    }

    fn gapped_windows(offsets_ms: &[u64]) -> Vec<WindowSpec> {
        offsets_ms
            .iter()
            .map(|&offset_ms| WindowSpec { offset_ms, frame: 600 + offset_ms * FPS30.frames / FPS30.step_ms, frame_ms: FPS30.frame_ms, dropped: CLEAN.to_string(), seq: None })
            .collect()
    }

    fn step_offsets(count: u64, step_ms: u64) -> Vec<u64> {
        (0..count).map(|i| i * step_ms).collect()
    }

    fn cadence_windows_up_to(cadence: Cadence, last_offset_ms: u64) -> Vec<WindowSpec> {
        (0..=last_offset_ms / cadence.step_ms)
            .map(|i| WindowSpec {
                offset_ms: i * cadence.step_ms,
                frame: 600 + i * cadence.frames,
                frame_ms: cadence.frame_ms,
                dropped: CLEAN.to_string(),
                seq: None,
            })
            .collect()
    }

    fn cadence_windows(cadence: Cadence) -> Vec<WindowSpec> {
        cadence_windows_up_to(cadence, 60_000)
    }

    fn number_windows(windows: &mut [WindowSpec]) {
        for (i, window) in windows.iter_mut().enumerate() {
            window.seq = Some(i as u64);
        }
    }

    fn clean_windows() -> Vec<WindowSpec> {
        cadence_windows(FPS30)
    }

    fn rebase_frames_from(windows: &mut [WindowSpec], from: usize, first_frame: u64) {
        for (j, window) in windows.iter_mut().skip(from).enumerate() {
            window.frame = first_frame + j as u64 * FPS30.frames;
        }
    }

    fn iso(offset_ms: u64) -> String {
        let total_secs = offset_ms / 1000;
        let hour = 12 + total_secs / 3600;
        assert!(hour < 24, "fixture offset stays within the day");
        format!("2026-12-14T{hour:02}:{:02}:{:02}.{:03}Z", (total_secs / 60) % 60, total_secs % 60, offset_ms % 1000)
    }

    fn expected_secs(offset_ms: u64) -> f64 {
        BASE_EPOCH_SECS + offset_ms as f64 / 1000.0
    }

    fn render_window(stamp: &str, frame: u64, frame_ms: f64, dropped: &str) -> String {
        render_numbered_window(stamp, None, frame, frame_ms, dropped)
    }

    fn render_numbered_window(stamp: &str, seq: Option<u64>, frame: u64, frame_ms: f64, dropped: &str) -> String {
        let fps = 1000.0 / frame_ms;
        let win = seq.map(|seq| format!(" win={seq}")).unwrap_or_default();
        format!(
            "{stamp} INFO vesuvite_gpu::host::linux::present: fps_telemetry:{win} frame={frame} fps={fps:.1} frame_ms={frame_ms:.2} rss_mb=2048 in_flight_batches=2 exec_calls=41.0 prep_ms=1.20 submit_ms=0.80 submit_cpu_ms=0.60 sync_ms=0.00 hazard_ms=0.00 late_met_ms=0.00 reset_ms=0.00 idle_ms=0.00 reap_ms=0.10 sync_cnts=[b=0,m=0,c=0,o=0,idle=0,haz=0,lsig=0] desc_writes=100 desc_replayed=0 desc_flip_waits=0 desc_flip_skips=0 race_copies=0 race_bytes=0 submits=[main=1.0,copy=0.0,pre=0.0,present=1.0,wait=0.0,bridge=0.0,sparse=0.0,other=0.0] order=[exact=1,ffw=0,fvw=0] {dropped} indirect_refused=[] exec_lock_ms=0.10"
        )
    }

    fn render_log(windows: &[WindowSpec]) -> String {
        let mut lines = vec!["2026-12-14T11:59:58.000Z INFO vesuvite: boot complete".to_string()];
        lines.extend(windows.iter().map(|w| render_numbered_window(&iso(w.offset_ms), w.seq, w.frame, w.frame_ms, &w.dropped)));
        lines.join("\n")
    }

    fn line_of(window_index: usize) -> usize {
        FIRST_WINDOW_LINE + window_index
    }

    fn unparsed_window_gap(index: usize) -> TraceViolation {
        TraceViolation::MissingReport {
            line: line_of(index + 1),
            prev_frame: 600 + (index as u64 - 1) * FPS30.frames,
            cur_frame: 600 + (index as u64 + 1) * FPS30.frames,
            delta_frames: 2 * FPS30.frames,
            delta_secs: 2.0 * FPS30.step_ms as f64 / 1000.0,
        }
    }

    fn delete_report_carrying_a_miss(cadence: Cadence, index: usize) -> Vec<WindowSpec> {
        let mut windows = cadence_windows(cadence);
        windows[index].dropped = "dropped=[dispatch_pipeline_missing=1]".to_string();
        windows.remove(index);
        windows
    }

    fn assert_deleted_report_is_rejected(cadence: Cadence, delta_frames: u64) {
        let index = 15;
        let windows = delete_report_carrying_a_miss(cadence, index);
        let captured = cadence_windows(cadence).len();
        assert_eq!(windows.len(), captured - 1);
        assert_eq!(
            validate(&windows, &with_count(captured)),
            Err(vec![
                TraceViolation::MissingReport {
                    line: line_of(index),
                    prev_frame: 600 + (index as u64 - 1) * cadence.frames,
                    cur_frame: 600 + (index as u64 + 1) * cadence.frames,
                    delta_frames,
                    delta_secs: 2.0 * cadence.step_ms as f64 / 1000.0,
                },
                TraceViolation::WindowCountMismatch { expected: captured, observed: captured - 1 },
            ])
        );
    }

    fn validate(windows: &[WindowSpec], summary: &GameplayTraceSummary) -> Result<TraceValidationReport, Vec<TraceViolation>> {
        validate_gameplay_trace(&render_log(windows), summary, DEFAULT_MAX_GAP_SECS)
    }

    #[test]
    fn parses_iso_and_monotonic_timestamps() {
        assert_eq!(parse_timestamp("2026-12-14T12:00:00.000Z INFO x: "), Some(BASE_EPOCH_SECS));
        assert_eq!(parse_timestamp("2026-12-14T12:00:02.250Z INFO x: "), Some(BASE_EPOCH_SECS + 2.25));
        assert_eq!(parse_timestamp("2026-12-14T12:00:02Z "), Some(BASE_EPOCH_SECS + 2.0));
        assert_eq!(parse_timestamp("2000-02-29T23:59:59Z "), Some(951_868_799.0));
        assert_eq!(parse_timestamp("   12.500 INFO x: "), Some(12.5));
        assert_eq!(parse_timestamp("[  12.500] INFO x: "), Some(12.5));
        for bad in ["", "garbage INFO", "2026-13-14T12:00:00Z ", "2026-12-14T24:00:00Z ", "2026-12-14 12:00:00Z ", "-3.0 ", "nan ", "inf ", "2026-12-14T12:00:00+01:00 "] {
            assert_eq!(parse_timestamp(bad), None, "{bad:?}");
        }
    }

    #[test]
    fn non_telemetry_lines_are_ignored() {
        assert_eq!(parse_fps_telemetry_line(1, "2026-12-14T12:00:00.000Z INFO faults: dropped=[dispatch_pipeline_missing=9]"), Ok(None));
        assert_eq!(parse_fps_telemetry_line(1, ""), Ok(None));
    }

    #[test]
    fn absent_dispatch_pipeline_missing_reason_is_zero_in_a_valid_report() {
        for dropped in ["dropped=[]", "dropped=[other=0]", "dropped=[draw_prepare=3,indirect_bind=1]", "dropped=[indirect_pipeline_missing=2]", "dropped=[dispatch_pipeline_missing=0]"] {
            let line = render_window(&iso(0), 600, FPS30.frame_ms, dropped);
            let window = parse_fps_telemetry_line(7, &line).unwrap().unwrap();
            assert_eq!((window.line, window.frame, window.dispatch_pipeline_missing), (7, 600, 0), "{dropped}");
        }
        let line = render_window(&iso(0), 600, FPS30.frame_ms, "dropped=[draw_prepare=2,dispatch_pipeline_missing=3,indirect_pipeline_missing=1]");
        assert_eq!(parse_fps_telemetry_line(1, &line).unwrap().unwrap().dispatch_pipeline_missing, 3);
    }

    #[test]
    fn clean_sixty_second_trace_passes_with_independent_counters() {
        let mut windows = clean_windows();
        windows[3].dropped = "dropped=[other=0]".to_string();
        windows[9].dropped = "dropped=[draw_prepare=2,indirect_pipeline_missing=1]".to_string();
        windows[20].dropped = "dropped=[dispatch_pipeline_missing=0]".to_string();
        let report = validate(&windows, &counted(&windows)).expect("clean trace is accepted");
        assert_eq!(
            report,
            TraceValidationReport {
                windows: 31,
                span_secs: 60.0,
                total_dispatch_pipeline_missing: 0,
                dispatch_count: 48_211,
                draw_count: 9_870,
                new_keys_observed: 4,
                driver_misses_observed: 2,
            }
        );
        let other = GameplayTraceSummary { new_keys_observed: 0, driver_misses_observed: 9, ..counted(&windows) };
        let report = validate(&windows, &other).expect("observed counters never fail a trace");
        assert_eq!((report.new_keys_observed, report.driver_misses_observed, report.total_dispatch_pipeline_missing), (0, 9, 0));
    }

    #[test]
    fn monotonic_second_timestamps_are_validated_like_iso_ones() {
        let log: Vec<String> = clean_windows().iter().map(|w| render_window(&format!("[{:>10.3}]", 100.0 + w.offset_ms as f64 / 1000.0), w.frame, w.frame_ms, &w.dropped)).collect();
        let report = validate_gameplay_trace(&log.join("\n"), &with_count(31), DEFAULT_MAX_GAP_SECS).expect("monotonic trace is accepted");
        assert_eq!((report.windows, report.span_secs), (31, 60.0));
    }

    #[test]
    fn single_positive_miss_mid_trace_is_rejected_despite_a_clean_final_window() {
        let mut windows = clean_windows();
        windows[14].dropped = "dropped=[dispatch_pipeline_missing=1]".to_string();
        assert_eq!(windows.last().unwrap().dropped, CLEAN);
        assert_eq!(
            validate(&windows, &counted(&windows)),
            Err(vec![TraceViolation::DispatchPipelineMissing { total: 1, windows: vec![(line_of(14), 1)] }])
        );
    }

    #[test]
    fn dispatch_pipeline_missing_is_summed_across_every_window() {
        let mut windows = clean_windows();
        windows[0].dropped = "dropped=[dispatch_pipeline_missing=1]".to_string();
        windows[30].dropped = "dropped=[draw_prepare=5,dispatch_pipeline_missing=2]".to_string();
        assert_eq!(
            validate(&windows, &counted(&windows)),
            Err(vec![TraceViolation::DispatchPipelineMissing { total: 3, windows: vec![(line_of(0), 1), (line_of(30), 2)] }])
        );
    }

    #[test]
    fn coverage_gap_beyond_the_limit_is_rejected_and_the_limit_itself_is_allowed() {
        let offsets: Vec<u64> = (0..=10).chain(15..=31).map(|i| i * 2000).collect();
        assert_eq!(
            validate(&gapped_windows(&offsets), &with_count(offsets.len())),
            Err(vec![
                TraceViolation::TimestampGap { line: line_of(11), previous_secs: expected_secs(20_000), secs: expected_secs(30_000), gap_secs: 10.0 },
                TraceViolation::MissingReport { line: line_of(11), prev_frame: 600 + 10 * 60, cur_frame: 600 + 15 * 60, delta_frames: 300, delta_secs: 10.0 },
            ])
        );
        let limit_secs = FPS30.step_ms as f64 / 1000.0;
        validate_gameplay_trace(&render_log(&clean_windows()), &with_count(31), limit_secs).expect("a gap equal to the limit is uninterrupted");
        let mut windows = clean_windows();
        windows[30].offset_ms += 1;
        assert_eq!(
            validate_gameplay_trace(&render_log(&windows), &with_count(31), limit_secs),
            Err(vec![TraceViolation::TimestampGap { line: line_of(30), previous_secs: expected_secs(58_000), secs: expected_secs(60_001), gap_secs: expected_secs(60_001) - expected_secs(58_000) }])
        );
    }

    #[test]
    fn timestamp_reset_mid_trace_is_rejected_even_when_the_endpoints_span_sixty_seconds() {
        let offsets: Vec<u64> = (0..=20).chain(0..=31).map(|i| i * 2000).collect();
        assert_eq!(
            validate(&windows_at(&offsets), &with_count(offsets.len())),
            Err(vec![TraceViolation::TimestampReset { line: line_of(21), previous_secs: expected_secs(40_000), secs: expected_secs(0) }])
        );
    }

    #[test]
    fn frame_counter_regression_and_stall_are_rejected() {
        let mut windows = clean_windows();
        rebase_frames_from(&mut windows, 20, 5);
        assert_eq!(
            validate(&windows, &counted(&windows)),
            Err(vec![TraceViolation::FrameReset { line: line_of(20), previous: 600 + 19 * 60, frame: 5 }])
        );
        let mut windows = clean_windows();
        let stalled = windows[9].frame;
        rebase_frames_from(&mut windows, 10, stalled);
        assert_eq!(
            validate(&windows, &counted(&windows)),
            Err(vec![TraceViolation::FrameStalled { line: line_of(10), frame: 600 + 9 * 60 }])
        );
    }

    #[test]
    fn process_restart_resets_both_timestamp_and_frame_counters() {
        let offsets: Vec<u64> = (0..=20).chain(0..=31).map(|i| i * 2000).collect();
        let mut windows = windows_at(&offsets);
        rebase_frames_from(&mut windows, 21, 600);
        assert_eq!(
            validate(&windows, &counted(&windows)),
            Err(vec![
                TraceViolation::TimestampReset { line: line_of(21), previous_secs: expected_secs(40_000), secs: expected_secs(0) },
                TraceViolation::FrameReset { line: line_of(21), previous: 600 + 20 * 60, frame: 600 },
            ])
        );
    }

    #[test]
    fn empty_short_or_idle_traces_are_rejected() {
        assert_eq!(validate(&[], &with_count(0)), Err(vec![TraceViolation::NoWindows]));
        assert_eq!(
            validate(&windows_at(&step_offsets(30, 2000)), &with_count(30)),
            Err(vec![TraceViolation::InsufficientSpan { span_secs: 58.0, required_secs: MIN_TRACE_SECS }])
        );
        assert_eq!(
            validate(&windows_at(&[0]), &with_count(1)),
            Err(vec![TraceViolation::InsufficientSpan { span_secs: 0.0, required_secs: MIN_TRACE_SECS }])
        );
        let no_dispatch = GameplayTraceSummary { dispatch_count: 0, ..with_count(31) };
        assert_eq!(validate(&clean_windows(), &no_dispatch), Err(vec![TraceViolation::NoDispatches]));
        let no_draw = GameplayTraceSummary { draw_count: 0, ..with_count(31) };
        assert_eq!(validate(&clean_windows(), &no_draw), Err(vec![TraceViolation::NoDraws]));
        let idle = GameplayTraceSummary { dispatch_count: 0, draw_count: 0, ..with_count(31) };
        assert_eq!(validate(&clean_windows(), &idle), Err(vec![TraceViolation::NoDispatches, TraceViolation::NoDraws]));
    }

    #[test]
    fn window_without_a_dropped_report_is_malformed_not_zero() {
        let mut windows = clean_windows();
        windows[5].dropped = "indirect_refused=[]".to_string();
        assert_eq!(
            validate(&windows, &counted(&windows)),
            Err(vec![TraceViolation::MalformedWindow { line: line_of(5), defect: WindowDefect::MissingDropped }, unparsed_window_gap(5)])
        );
    }

    #[test]
    fn malformed_dropped_reports_are_rejected() {
        for dropped in [
            "dropped=[dispatch_pipeline_missing=x]",
            "dropped=[dispatch_pipeline_missing]",
            "dropped=[dispatch_pipeline_missing=-1]",
            "dropped=[dispatch_pipeline_missing=]",
            "dropped=[dispatch_pipeline_missing=99999999999999999999999]",
            "dropped=[dispatch_pipeline_missing=1",
            "dropped=[dispatch_pipeline_missing=1,dispatch_pipeline_missing=1]",
            "dropped=[a=1] dropped=[]",
            "dropped=[=1]",
            "dropped=[a=1,]",
            "dropped=[Bad=1]",
        ] {
            let mut windows = clean_windows();
            windows[5].dropped = dropped.to_string();
            assert_eq!(
                validate(&windows, &counted(&windows)),
                Err(vec![TraceViolation::MalformedWindow { line: line_of(5), defect: WindowDefect::MalformedDropped }, unparsed_window_gap(5)]),
                "{dropped}"
            );
        }
    }

    #[test]
    fn window_without_a_frame_or_timestamp_is_malformed() {
        let line = render_window(&iso(0), 600, FPS30.frame_ms, CLEAN);
        let no_frame_ms = line.replacen(" frame_ms=", " fm=", 1);
        assert_eq!(parse_fps_telemetry_line(4, &no_frame_ms), Err(TraceViolation::MalformedWindow { line: 4, defect: WindowDefect::FrameMs }));
        let zero_frame_ms = line.replacen(" frame_ms=33.33", " frame_ms=0.00", 1);
        assert_eq!(parse_fps_telemetry_line(4, &zero_frame_ms), Err(TraceViolation::MalformedWindow { line: 4, defect: WindowDefect::FrameMs }));
        let no_frame = line.replacen(" frame=600", " fr=600", 1);
        assert_eq!(parse_fps_telemetry_line(4, &no_frame), Err(TraceViolation::MalformedWindow { line: 4, defect: WindowDefect::Frame }));
        let bad_frame = line.replacen(" frame=600", " frame=6x0", 1);
        assert_eq!(parse_fps_telemetry_line(4, &bad_frame), Err(TraceViolation::MalformedWindow { line: 4, defect: WindowDefect::Frame }));
        let no_stamp = line.replacen(&iso(0), "garbage", 1);
        assert_eq!(parse_fps_telemetry_line(4, &no_stamp), Err(TraceViolation::MalformedWindow { line: 4, defect: WindowDefect::Timestamp }));
        assert!(parse_fps_telemetry_line(4, &line).unwrap().is_some());
    }

    #[test]
    fn pending_failed_first_use_and_key_parity_failures_are_rejected() {
        let windows = clean_windows();
        let cases = [
            (GameplayTraceSummary { pending_selected_keys: 2, ..counted(&windows) }, TraceViolation::PendingSelectedKeys(2)),
            (GameplayTraceSummary { failed_selected_keys: 1, ..counted(&windows) }, TraceViolation::FailedSelectedKeys(1)),
            (GameplayTraceSummary { first_use_compiles: 3, ..counted(&windows) }, TraceViolation::FirstUseCompiles(3)),
            (
                GameplayTraceSummary { actual_covered_keys: keys(&["gfx:a1", "gfx:b2", "cs:z9"]), ..counted(&windows) },
                TraceViolation::CoveredKeyMismatch { missing: keys(&["cs:c3"]), unexpected: keys(&["cs:z9"]) },
            ),
            (
                GameplayTraceSummary { actual_covered_keys: keys(&["gfx:a1"]), ..counted(&windows) },
                TraceViolation::CoveredKeyMismatch { missing: keys(&["gfx:b2", "cs:c3"]), unexpected: BTreeSet::new() },
            ),
        ];
        for (summary, violation) in cases {
            assert_eq!(validate(&windows, &summary), Err(vec![violation]));
        }
    }

    #[test]
    fn every_violation_is_reported_in_a_stable_order() {
        let mut windows = clean_windows();
        windows[14].dropped = "dropped=[dispatch_pipeline_missing=1]".to_string();
        let summary = GameplayTraceSummary {
            dispatch_count: 0,
            draw_count: 0,
            pending_selected_keys: 1,
            failed_selected_keys: 1,
            first_use_compiles: 1,
            actual_covered_keys: keys(&[]),
            ..counted(&windows)
        };
        assert_eq!(
            validate(&windows, &summary),
            Err(vec![
                TraceViolation::DispatchPipelineMissing { total: 1, windows: vec![(line_of(14), 1)] },
                TraceViolation::NoDispatches,
                TraceViolation::NoDraws,
                TraceViolation::PendingSelectedKeys(1),
                TraceViolation::FailedSelectedKeys(1),
                TraceViolation::FirstUseCompiles(1),
                TraceViolation::CoveredKeyMismatch { missing: keys(&["gfx:a1", "gfx:b2", "cs:c3"]), unexpected: BTreeSet::new() },
            ])
        );
    }

    #[test]
    fn clean_traces_at_every_production_flush_cadence_pass() {
        for cadence in [FPS60, FPS30, FPS20, FPS10] {
            let windows = cadence_windows(cadence);
            let report = validate(&windows, &counted(&windows)).unwrap_or_else(|e| panic!("{}ms cadence rejected: {e:?}", cadence.step_ms));
            assert_eq!((report.windows, report.span_secs), (windows.len(), 60.0));
        }
    }

    #[test]
    fn single_deleted_report_at_60_fps_is_rejected() {
        assert_deleted_report_is_rejected(FPS60, 120);
    }

    #[test]
    fn single_deleted_report_at_30_fps_is_rejected() {
        assert_deleted_report_is_rejected(FPS30, 120);
    }

    #[test]
    fn single_deleted_report_at_20_fps_is_rejected() {
        assert_deleted_report_is_rejected(FPS20, 80);
    }

    #[test]
    fn single_deleted_report_at_10_fps_is_rejected() {
        assert_deleted_report_is_rejected(FPS10, 40);
    }

    #[test]
    fn window_whose_fps_disagrees_with_its_timestamps_is_rejected() {
        let mut windows = clean_windows();
        let last = windows.pop().unwrap();
        windows.push(WindowSpec { offset_ms: 59_000, frame: last.frame - 40, frame_ms: FPS10.frame_ms, dropped: CLEAN.to_string(), seq: None });
        windows.push(WindowSpec { offset_ms: 61_000, frame: last.frame + 20, ..last });
        assert_eq!(
            validate(&windows, &counted(&windows)),
            Err(vec![TraceViolation::CadenceMismatch { line: line_of(30), delta_frames: 20, delta_secs: 1.0, implied_secs: 20.0 * (100.0 / 1000.0) }])
        );
    }

    const MISS_REPORT: &str = "dropped=[dispatch_pipeline_missing=1]";

    fn numbered_stall_windows() -> Vec<WindowSpec> {
        let mut windows = cadence_windows(STALL);
        number_windows(&mut windows);
        windows
    }

    #[test]
    fn clean_one_frame_stall_trace_passes_with_window_count_and_sequence() {
        let windows = numbered_stall_windows();
        let report = validate(&windows, &with_count(31)).expect("every stall report present, counted and numbered");
        assert_eq!((report.windows, report.span_secs), (31, 60.0));
        let unnumbered = cadence_windows(STALL);
        let report = validate(&unnumbered, &with_count(31)).expect("cadence alone also accepts the complete stall trace");
        assert_eq!(report.windows, 31);
    }

    #[test]
    fn single_deleted_one_frame_stall_report_at_20_22_24s_is_rejected() {
        let mut windows = cadence_windows(STALL);
        assert_eq!((windows[10].offset_ms, windows[11].offset_ms, windows[12].offset_ms), (20_000, 22_000, 24_000));
        windows[11].dropped = MISS_REPORT.to_string();
        windows.remove(11);
        assert_eq!(
            validate(&windows, &with_count(31)),
            Err(vec![TraceViolation::WindowCountMismatch { expected: 31, observed: 30 }])
        );
        assert_eq!(validate(&windows, &clean_summary()), Err(vec![TraceViolation::MissingContinuityEvidence]));
        let mut numbered = numbered_stall_windows();
        numbered[11].dropped = MISS_REPORT.to_string();
        numbered.remove(11);
        let gap = TraceViolation::WindowSequenceGap { line: line_of(11), previous: Some(10), seq: Some(12) };
        assert_eq!(validate(&numbered, &clean_summary()), Err(vec![gap]));
    }

    #[test]
    fn valid_60_frame_window_crossing_two_seconds_on_last_frame_passes() {
        let mut windows = clean_windows();
        windows[10] = WindowSpec { offset_ms: 20_040, frame: windows[10].frame, frame_ms: 34.0, dropped: CLEAN.to_string(), seq: None };
        let report = validate(&windows, &with_count(31)).expect("frame 59 at 1.99 s and frame 60 at 2.04 s is one legitimate flush");
        assert_eq!(report.windows, 31);
        assert!(render_log(&windows).contains("frame_ms=34.00") && !render_log(&windows).contains(" win="));
    }

    #[test]
    fn trace_without_window_count_or_sequence_evidence_is_rejected() {
        assert_eq!(validate(&clean_windows(), &clean_summary()), Err(vec![TraceViolation::MissingContinuityEvidence]));
        let mut numbered = clean_windows();
        number_windows(&mut numbered);
        validate(&numbered, &clean_summary()).expect("a fully numbered trace is its own continuity evidence");
        numbered[5].seq = None;
        assert!(validate(&numbered, &clean_summary()).unwrap_err().contains(&TraceViolation::MissingContinuityEvidence));
    }

    #[test]
    fn asymmetric_stall_with_deleted_report_caught_by_window_sequence_and_count() {
        let mut merged = cadence_windows(STALL);
        merged.remove(11);
        let mut deleted = numbered_stall_windows();
        deleted[11].dropped = MISS_REPORT.to_string();
        deleted.remove(11);
        number_windows(&mut merged);
        assert_eq!(validate(&merged, &with_count(30)).map(|r| r.windows), Ok(30));
        merged.iter_mut().for_each(|w| w.seq = None);
        assert_eq!(
            validate(&merged, &with_count(31)),
            Err(vec![TraceViolation::WindowCountMismatch { expected: 31, observed: 30 }])
        );
        let gap = TraceViolation::WindowSequenceGap { line: line_of(11), previous: Some(10), seq: Some(12) };
        assert_eq!(validate(&deleted, &clean_summary()), Err(vec![gap.clone()]));
        assert_eq!(
            validate(&deleted, &with_count(31)),
            Err(vec![gap, TraceViolation::WindowCountMismatch { expected: 31, observed: 30 }])
        );
    }

    #[test]
    fn deleted_trailing_report_is_only_caught_by_the_window_count() {
        let mut windows = cadence_windows_up_to(STALL, 64_000);
        number_windows(&mut windows);
        windows.last_mut().unwrap().dropped = MISS_REPORT.to_string();
        windows.pop();
        assert_eq!(validate(&windows, &clean_summary()).map(|r| r.windows), Ok(32));
        assert_eq!(validate(&windows, &with_count(33)), Err(vec![TraceViolation::WindowCountMismatch { expected: 33, observed: 32 }]));
    }

    #[test]
    fn window_sequence_must_be_present_on_every_window_and_strictly_consecutive() {
        let mut missing = numbered_stall_windows();
        missing[5].seq = None;
        assert_eq!(
            validate(&missing, &with_count(31)),
            Err(vec![
                TraceViolation::WindowSequenceGap { line: line_of(5), previous: Some(4), seq: None },
                TraceViolation::WindowSequenceGap { line: line_of(6), previous: None, seq: Some(6) },
            ])
        );
        let mut duplicate = numbered_stall_windows();
        duplicate[7].seq = Some(6);
        assert_eq!(
            validate(&duplicate, &with_count(31)),
            Err(vec![
                TraceViolation::WindowSequenceGap { line: line_of(7), previous: Some(6), seq: Some(6) },
                TraceViolation::WindowSequenceGap { line: line_of(8), previous: Some(6), seq: Some(8) },
            ])
        );
        let line = render_numbered_window(&iso(0), Some(3), 600, STALL.frame_ms, CLEAN);
        assert_eq!(parse_fps_telemetry_line(4, &line).unwrap().unwrap().seq, Some(3));
        for bad in [" win=x", " win=-1", " win=", " win=1 win=2", " win=99999999999999999999999"] {
            let line = render_window(&iso(0), 600, STALL.frame_ms, CLEAN).replacen("fps_telemetry:", &format!("fps_telemetry:{bad}"), 1);
            assert_eq!(parse_fps_telemetry_line(4, &line), Err(TraceViolation::MalformedWindow { line: 4, defect: WindowDefect::Sequence }), "{bad}");
        }
    }
}
