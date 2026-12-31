use std::collections::HashSet;
use std::path::PathBuf;
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex, MutexGuard, OnceLock};

use vesuvite_gpu_abi::{GraphicsPrecompileStage, HostBackend};

use super::super::tests::{
    FakeBackend, PersistedBinaryStore, StatefulHostBackend, cached_spirv_shader, fake_translate,
    test_gfx, work_stealing_catalog,
};
use super::super::{
    Budget, CatalogPlan, ExecutableAliases, PrepareBackend, PrepareOptions, PrepareReport, PreparedSession,
    QueuePhase, ShardWorkerOutcome, SharedWorkQueueState, begin_prepare_session_in,
    begin_prepare_session_with, plan_catalog_prewarm, prepare_pipelines_with_resolver, prepare_plan, run_work_stealing_with,
};
use super::{UnitOutcome, rebind_unit};
use crate::pipeline::Shader;
use crate::pipeline::host::sidecar::{self, test_containers};
use crate::pipeline::make::{GplPrewarmScope, Pending};

fn serial() -> (MutexGuard<'static, ()>, MutexGuard<'static, ()>) {
    (
        sidecar::ALIAS_COUNTER_TEST_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner()),
        crate::pipeline::translate::spirv_bytes_tests::SERIAL
            .lock()
            .unwrap_or_else(|e| e.into_inner()),
    )
}

fn scratch(label: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("vesuvite-rebind-{label}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn real(stage: &'static str, hash: &str, container: Vec<u8>) -> Arc<Shader> {
    Arc::new(Shader {
        stage,
        hash: hash.to_owned(),
        container: Arc::new(container),
        translated: OnceLock::new(),
        quad: OnceLock::new(),
        dual_src: OnceLock::new(),
        quad_dual_src: OnceLock::new(),
        under: crate::pipeline::interface::tests::on_records(stage, &hash),
    })
}

fn real_translate(shader: &Shader, dual_src: bool) {
    let _ = shader.ps_translated(false, dual_src);
}

/// Fresh jobs, as each process loads them: two compute pipelines with one identity, then a drawn pipeline that also has a quad variant.
fn catalog() -> [Arc<Pending>; 3] {
    let compute = |hash| {
        Arc::new(crate::pipeline::interface::tests::pending(
            vec![real(
                "compute",
                hash,
                test_containers::minimal_cs_container(),
            )],
            None,
        ))
    };
    let vs = real(
        "vertex",
        "5eb1d00000000e01",
        test_containers::minimal_vs_container(),
    );
    let ps = real(
        "pixel",
        "5eb1d00000000f01",
        test_containers::minimal_ps_dual_target_container(),
    );
    [
        compute("5eb1d00000000c01"),
        compute("5eb1d00000000c02"),
        test_gfx(&vs, Some(&ps), 1),
    ]
}

fn graphics_keys(jobs: &[Arc<Pending>]) -> HashSet<String> {
    jobs.iter()
        .filter(|j| !j.is_compute())
        .map(|j| j.key().to_owned())
        .collect()
}

fn plan_of(jobs: &[Arc<Pending>]) -> CatalogPlan {
    let drawn = graphics_keys(jobs);
    plan_catalog_prewarm(
        jobs,
        &drawn,
        &drawn,
        GplPrewarmScope::FullCorpus,
        true,
        &[],
        Vec::new(),
    )
}

fn options(monolithic: bool) -> PrepareOptions {
    PrepareOptions {
        threads: Some(1),
        monolithic,
        ..Default::default()
    }
}

/// A store an earlier build prepared `jobs` into.
fn seeded_store(jobs: &[Arc<Pending>], opts: &PrepareOptions) -> Arc<PersistedBinaryStore> {
    let store = Arc::new(PersistedBinaryStore::default());
    let backend = StatefulHostBackend::new(Arc::clone(&store), true);
    let _device = crate::shader_cache::test_device::with_test_device(&backend.capabilities());
    let drawn = graphics_keys(jobs);
    let report = prepare_pipelines_with_resolver(
        &backend as &dyn HostBackend,
        jobs.to_vec(),
        &drawn,
        &drawn,
        opts,
        &real_translate,
    );
    assert!(report.is_complete(), "{report:?}");
    store
}

fn compiles(backend: &StatefulHostBackend) -> [u64; 4] {
    [
        &backend.compute_compiles,
        &backend.pre_rast_compiles,
        &backend.frag_compiles,
        &backend.mono_compiles,
    ]
    .map(|n| n.load(Ordering::Relaxed))
}

fn begin(
    backend: &StatefulHostBackend,
    jobs: &[Arc<Pending>],
    opts: &PrepareOptions,
) -> PreparedSession {
    begin_prepare_session_with(
        backend as &dyn HostBackend,
        plan_of(jobs),
        opts.clone(),
        &real_translate,
    )
    .unwrap()
}

fn cold_units(session: &PreparedSession) -> [usize; 4] {
    let q = &session.cold_queues;
    [
        q.compute.len(),
        q.pre_rast.len(),
        q.frag.len(),
        q.drawn_mono.len(),
    ]
}

/// Every item is warm, rebound or cold exactly once, and progress starts with the first two done.
fn assert_every_item_counted_once(session: &PreparedSession) {
    let q = &session.cold_queues;
    let cold: [usize; 4] = [
        q.compute.iter().map(|g| g.items.len()).sum(),
        q.pre_rast.iter().map(|g| g.items.len()).sum(),
        q.frag.iter().map(|g| g.items.len()).sum(),
        q.drawn_mono.len(),
    ];
    let warm = [
        session.warm_compute_skipped,
        session.warm_pre_rast_skipped,
        session.warm_frag_skipped,
        session.warm_drawn_mono_skipped,
    ];
    let t = session.scheduled_totals();
    let totals = [t.compute, t.pre_rast, t.frag, t.drawn_mono];
    let done = [
        t.warm_compute_skipped,
        t.warm_pre_rast_skipped,
        t.warm_frag_skipped,
        t.warm_drawn_mono_skipped,
    ];
    for phase in QueuePhase::ALL {
        let p = phase as usize;
        assert_eq!(
            warm[p] + session.rebound.items[p] + cold[p],
            totals[p],
            "{phase:?}"
        );
        assert_eq!(done[p], warm[p] + session.rebound.items[p], "{phase:?}");
        if cold[p] == 0 {
            assert_eq!(
                t.phase_warm_bytes[p], t.phase_total_bytes[p],
                "{phase:?}: nothing is left to progress"
            );
        }
    }
    assert_eq!(
        session.cold_compile_work_count(),
        cold_units(session).iter().sum::<usize>()
    );
}

/// Runs the session's queue in one worker process with an empty store and merges what it built.
fn run_worker(
    session: &PreparedSession,
    parent_store: &PersistedBinaryStore,
    opts: &PrepareOptions,
    label: &str,
) -> (ShardWorkerOutcome, [u64; 4]) {
    let dir = scratch(label);
    let (queue, state_path, plans) = session
        .build_work_stealing_plans(1, 1, [0x5e; 32], &dir, &dir, &dir)
        .expect("build plans");
    let store = Arc::new(PersistedBinaryStore::default());
    let backend = StatefulHostBackend::new(Arc::clone(&store), true);
    let state = SharedWorkQueueState::open(&state_path).unwrap();
    let outcome = run_work_stealing_with(
        &backend as &dyn HostBackend,
        &plan_of(&catalog()),
        &queue,
        &state,
        opts,
        u64::MAX,
        plans[0].host_giant_cap,
        &real_translate,
    );
    parent_store.merge_from(&store);
    let _ = std::fs::remove_dir_all(&dir);
    (outcome, compiles(&backend))
}

fn finalize(
    session: &PreparedSession,
    backend: &StatefulHostBackend,
    store: &PersistedBinaryStore,
    outcomes: &[ShardWorkerOutcome],
) -> PrepareReport {
    let (report, exclusions) =
        session.finalize_with_reloader(backend as &dyn HostBackend, outcomes, |_| {
            panic!("the session still holds its jobs")
        });
    assert!(report.is_complete(), "{report:?}");
    assert!(exclusions.is_empty(), "{exclusions:?}");
    let misses =
        session.verify_aliases_with_reader(|a| store.alias_keys(a), |a| store.get_sidecar(a));
    assert_eq!(misses, 0, "every alias reopens in a fresh reader");
    report
}

#[test]
fn stored_identities_with_stale_aliases_rebind_without_a_queue_or_a_compile() {
    let _serial = serial();
    for monolithic in [true, false] {
        let opts = options(monolithic);
        let store = seeded_store(&catalog(), &opts);
        store.retain_aliases(|_| false);
        let backend = StatefulHostBackend::new(Arc::clone(&store), true);
        let _device = crate::shader_cache::test_device::with_test_device(&backend.capabilities());

        let session = begin(&backend, &catalog(), &opts);
        let drawn_mono = if monolithic { 2 } else { 1 };
        assert_eq!(cold_units(&session), [0; 4], "monolithic={monolithic}");
        assert_eq!(
            session.rebound.items,
            [2, 1, 1, drawn_mono],
            "monolithic={monolithic}"
        );
        assert_eq!(
            session.rebound.units,
            [1, 1, 1, drawn_mono],
            "two compute aliases share one binary"
        );
        assert_every_item_counted_once(&session);

        let report = finalize(&session, &backend, &store, &[]);
        assert_eq!(
            compiles(&backend),
            [0; 4],
            "monolithic={monolithic}: {report:?}"
        );
        assert_eq!(
            (
                report.compute_aliased,
                report.pre_rast_aliased,
                report.frag_aliased
            ),
            (2, 1, 1),
            "{report:?}"
        );
        assert_eq!(
            (report.drawn_total, report.drawn_aliased),
            (2, 2),
            "monolithic={monolithic}: {report:?}"
        );
    }
}

#[test]
fn in_process_run_after_a_full_rebind_seals_the_gpl_primaries_without_compiling() {
    let _serial = serial();
    for monolithic in [true, false] {
        let opts = options(monolithic);
        let store = seeded_store(&catalog(), &opts);
        store.retain_aliases(|_| false);
        let backend = StatefulHostBackend::new(Arc::clone(&store), true);
        let _device = crate::shader_cache::test_device::with_test_device(&backend.capabilities());
        let session = begin(&backend, &catalog(), &opts);
        assert_eq!(session.cold_compile_work_count(), 0);

        let plan = &session
            .heavy
            .as_ref()
            .expect("an in-process run keeps its plan")
            .plan;
        let report = prepare_plan(&backend as &dyn HostBackend, plan, &opts, &real_translate).unwrap();
        assert!(report.is_complete(), "monolithic={monolithic}: {report:?}");
        assert_eq!(
            (
                report.compute_skipped,
                report.pre_rast_skipped,
                report.frag_skipped
            ),
            (2, 1, 1),
            "{report:?}"
        );
        assert_eq!(
            report.drawn_aliased, 2,
            "monolithic={monolithic}: {report:?}"
        );
        assert_eq!(compiles(&backend), [0; 4], "monolithic={monolithic}");
        let misses =
            session.verify_aliases_with_reader(|a| store.alias_keys(a), |a| store.get_sidecar(a));
        assert_eq!(misses, 0, "monolithic={monolithic}");
    }
}

#[test]
fn an_identity_the_store_lacks_is_queued_while_the_rest_rebinds() {
    let _serial = serial();
    let opts = options(true);
    let store = seeded_store(&catalog()[2..], &opts);
    store.retain_aliases(|_| false);
    let backend = StatefulHostBackend::new(Arc::clone(&store), true);
    let _device = crate::shader_cache::test_device::with_test_device(&backend.capabilities());

    let jobs = catalog();
    let session = begin(&backend, &jobs, &opts);
    assert_eq!(cold_units(&session), [1, 0, 0, 0]);
    assert_eq!(session.rebound.items, [0, 1, 1, 2]);
    let queued: HashSet<&str> = session.cold_queues.compute[0]
        .items
        .iter()
        .map(String::as_str)
        .collect();
    assert_eq!(queued, HashSet::from([jobs[0].key(), jobs[1].key()]));
    assert_every_item_counted_once(&session);

    let (outcome, worker_compiles) = run_worker(&session, &store, &opts, "changed");
    assert_eq!(
        worker_compiles,
        [1, 0, 0, 0],
        "the worker compiles the changed identity only"
    );
    let report = finalize(&session, &backend, &store, std::slice::from_ref(&outcome));
    assert_eq!(
        (report.compute_compiled, report.compute_aliased),
        (1, 1),
        "{report:?}"
    );
    assert_eq!(
        (
            report.pre_rast_aliased,
            report.frag_aliased,
            report.drawn_aliased
        ),
        (1, 1, 2),
        "{report:?}"
    );
    assert_eq!(compiles(&backend), [0; 4]);
}

#[test]
fn partly_warm_units_rebind_only_their_cold_members_and_count_each_item_once() {
    let _serial = serial();
    let opts = options(true);
    let store = seeded_store(&catalog(), &opts);
    let backend = StatefulHostBackend::new(Arc::clone(&store), true);
    let _device = crate::shader_cache::test_device::with_test_device(&backend.capabilities());
    let jobs = catalog();
    let mode = PrepareBackend::cache_mode(&backend as &dyn HostBackend);
    let stale_compute =
        sidecar::alias_of_pending(jobs[1].key(), jobs[1].shaders(), None, false, mode);
    let graphics = jobs[2].effective_graphics().unwrap();
    let (_, stale_primary) = ExecutableAliases::alias_pair(&jobs[2], graphics, false, mode);
    store.retain_aliases(|a| *a != stale_compute && *a != stale_primary);

    // A warm member joins its group only when its translation is already in memory.
    real_translate(&jobs[0].shaders()[0], false);
    let session = begin(&backend, &jobs, &opts);
    assert_eq!(cold_units(&session), [0; 4]);
    assert_eq!(session.rebound.items, [1, 0, 0, 1]);
    assert_eq!(
        [
            session.warm_compute_skipped,
            session.warm_pre_rast_skipped,
            session.warm_frag_skipped,
            session.warm_drawn_mono_skipped
        ],
        [1, 1, 1, 1]
    );
    assert_every_item_counted_once(&session);
    assert_eq!(
        backend.precompile_calls.load(Ordering::Relaxed),
        1,
        "only the stale compute alias needed its binary's key"
    );

    let report = finalize(&session, &backend, &store, &[]);
    assert_eq!(
        (report.compute_skipped, report.compute_aliased),
        (1, 1),
        "{report:?}"
    );
    assert_eq!(
        report.drawn_skipped, 2,
        "both monolithic aliases were still exact: {report:?}"
    );
    assert_eq!(compiles(&backend), [0; 4]);
}

#[test]
fn a_failed_rebind_queues_its_unit_and_leaves_the_report_clean() {
    let _serial = serial();
    let opts = options(true);
    let store = seeded_store(&catalog(), &opts);
    store.retain_aliases(|_| false);
    let mut backend = StatefulHostBackend::new(Arc::clone(&store), true);
    backend.fail_stage = Some(GraphicsPrecompileStage::Monolithic);
    let _device = crate::shader_cache::test_device::with_test_device(&backend.capabilities());

    let session = begin(&backend, &catalog(), &opts);
    assert_eq!(
        cold_units(&session),
        [0, 0, 0, 2],
        "both drawn units stay queued"
    );
    assert_eq!(session.rebound.items, [2, 1, 1, 0]);
    let r = &session.rebound.report;
    assert_eq!(
        (r.failed, r.untranslated, r.reopen_failures),
        (0, 0, 0),
        "{r:?}"
    );
    assert_every_item_counted_once(&session);

    let (outcome, worker_compiles) = run_worker(&session, &store, &opts, "failed");
    assert_eq!(worker_compiles, [0, 0, 0, 2]);
    let report = finalize(&session, &backend, &store, std::slice::from_ref(&outcome));
    assert_eq!(
        (report.drawn_compiled, report.drawn_aliased, report.failed),
        (2, 0, 0),
        "{report:?}"
    );
}

#[test]
fn a_store_that_claims_a_missing_binary_never_counts_as_a_rebind() {
    let _serial = serial();
    let opts = options(true);
    let mut backend = StatefulHostBackend::new(Arc::new(PersistedBinaryStore::default()), true);
    backend.claims_every_identity = true;
    let _device = crate::shader_cache::test_device::with_test_device(&backend.capabilities());
    let session = begin(&backend, &catalog(), &opts);
    assert_eq!(cold_units(&session), [1, 1, 1, 2]);
    assert_eq!(
        (
            session.rebound.units,
            session.rebound.items,
            session.rebound.bytes
        ),
        ([0; 4], [0; 4], [0; 4])
    );
    assert_eq!(session.rebound.report, PrepareReport::default());
    assert_every_item_counted_once(&session);
}

fn job_shaders(job: &Arc<Pending>) -> &[Arc<Shader>] {
    job.shaders()
}

#[test]
fn a_rebind_lets_its_code_go_whether_its_unit_settles_or_panics() {
    let _serial = serial();
    for panics in [false, true] {
        let cs = cached_spirv_shader(
            "compute",
            if panics {
                "a11c0de0rebind01"
            } else {
                "a11c0de0rebind02"
            },
        );
        let translated = cs.translated_if_ready().unwrap();
        let job = Arc::new(crate::pipeline::interface::tests::pending(vec![Arc::clone(&cs)], None));
        let outcome = rebind_unit(&[&job], &job_shaders, |_, _| {
            assert!(translated.code(&cs).is_some());
            assert!(!panics, "injected rebind panic");
        });
        match outcome {
            UnitOutcome::Rejected(Some(message)) => assert!(
                panics && message.contains("injected rebind panic"),
                "{message}"
            ),
            UnitOutcome::Rejected(None) => assert!(!panics, "an unsettled member is a rejection"),
            UnitOutcome::Rebound(_) | UnitOutcome::Recompiled => panic!("no member settled"),
        }
        assert!(
            !translated.has_resident_spirv(),
            "panics={panics}: the unit's hold is the code's last owner"
        );
    }
}

#[test]
fn committed_workers_counts_each_worker_once_per_phase_after_its_batch_drops() {
    let opts = options(true);
    let catalog = || work_stealing_catalog("rebind-commit", 2, 0).1;
    let session = begin_prepare_session_with(
        &FakeBackend::gpl(),
        catalog(),
        opts.clone(),
        &fake_translate,
    )
    .unwrap();
    let dir = scratch("commit");
    let (queue, state_path, _) = session
        .build_work_stealing_plans(2, 1, [0x5e; 32], &dir, &dir, &dir)
        .expect("build plans");
    assert_eq!(QueuePhase::ALL.map(|p| queue.units(p)), [2, 0, 0, 0]);
    let state = Arc::new(SharedWorkQueueState::open(&state_path).unwrap());
    assert_eq!(state.snapshot().committed_workers, [0; 4]);

    let at_drop: Arc<Mutex<Vec<[u64; 4]>>> = Arc::default();
    for finished in 1..=2u64 {
        let mut worker = FakeBackend::gpl();
        let (seen, probe) = (Arc::clone(&at_drop), Arc::clone(&state));
        worker.on_batch_drop = Some(Arc::new(move || {
            seen.lock()
                .unwrap()
                .push(probe.snapshot().committed_workers)
        }));
        let outcome = run_work_stealing_with(
            &worker,
            &catalog(),
            &queue,
            &state,
            &opts,
            u64::MAX,
            1,
            &fake_translate,
        );
        assert_eq!(outcome.report.failed, 0);
        assert_eq!(
            state.snapshot().committed_workers,
            [finished; 4],
            "empty and drained phases count too"
        );
    }
    assert_eq!(
        *at_drop.lock().unwrap(),
        [[0; 4], [1; 4]],
        "a phase counts only once its batch is committed"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

/// A records pipeline made for descriptor buffers is none for a plain final set, and the other way round: neither is found by the other's lookup, so a preparation makes its own and is complete only then. 
#[test]
fn a_store_made_for_the_other_kind_of_final_set_is_cold() {
    use crate::pipeline::interface::tests::a_run;
    let _serial = serial();
    let opts = options(true);
    for first in [false, true] {
        let what = format!("made for a plain set {first}");
        let jobs = || {
            catalog().map(|job| {
                Arc::new(Pending::new_in(a_run(), job.shaders().to_vec(), job.effective_graphics().map(|g| Box::new(g.clone()))))
            })
        };
        let backend = |store: &Arc<PersistedBinaryStore>, plain| {
            let mut backend = StatefulHostBackend::new(Arc::clone(store), true);
            backend.plain_final_set = Some(plain);
            backend
        };
        let store = Arc::new(PersistedBinaryStore::default());
        let _device = crate::shader_cache::test_device::with_test_device(&backend(&store, first).capabilities());
        let prepare = |plain| {
            let (backend, jobs) = (backend(&store, plain), jobs());
            let drawn = graphics_keys(&jobs);
            let report = prepare_pipelines_with_resolver(&backend as &dyn HostBackend, jobs.to_vec(), &drawn, &drawn, &opts, &real_translate);
            assert!(report.is_complete(), "{what}: {report:?}");
            compiles(&backend)
        };
        let nothing_there = Arc::new(PersistedBinaryStore::default());
        let all = cold_units(&begin(&backend(&nothing_there, first), &jobs(), &opts));
        assert!(all.iter().sum::<usize>() > 0, "{what}");
        assert_ne!(prepare(first), [0; 4], "{what}");

        let session = begin(&backend(&store, !first), &jobs(), &opts);
        let (cold, rebound) = (cold_units(&session), session.rebound.items);
        assert_eq!((cold, rebound), (all, [0; 4]), "{what}");
        assert_ne!(prepare(!first), [0; 4], "{what}");
        for plain in [false, true] {
            assert_eq!(prepare(plain), [0; 4], "{what}: both are there now");
        }
    }
}

/// Room that was there at the start and is gone when a phase binds ends the session; nothing is bound without a gate.
#[test]
fn a_phase_asks_for_room_itself_before_it_binds() {
    let _serial = serial();
    let opts = options(true);
    let store = seeded_store(&catalog(), &opts);
    store.retain_aliases(|_| false);
    let backend = StatefulHostBackend::new(Arc::clone(&store), true);
    let _device = crate::shader_cache::test_device::with_test_device(&backend.capabilities());
    let asked = std::sync::atomic::AtomicU64::new(0);
    let begun = begin_prepare_session_in(
        &backend as &dyn HostBackend,
        plan_of(&catalog()),
        opts,
        &real_translate,
        &|| Budget::of_plan(1 - asked.fetch_add(1, Ordering::Relaxed)),
    );
    assert!(begun.is_err());
    assert_eq!(asked.load(Ordering::Relaxed), 2);
    assert_eq!(compiles(&backend), [0; 4]);
}
