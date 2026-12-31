use std::collections::HashSet;
use std::sync::{Arc, OnceLock};

use vesuvite_gpu_abi::HostBackend;

use super::super::tests::{PersistedBinaryStore, StatefulHostBackend, test_gfx};
use super::super::{GplPrewarmScope, PrepareOptions, PrepareReport, begin_prepare_session_with, plan_catalog_prewarm, prepare_plan};
use super::*;
use crate::pipeline::created::CatalogDefect;
use crate::pipeline::interface::PLAN_FAULTS;
use crate::pipeline::interface::tests::{keep_a_bad_plan, on_records, pending, translate_with_far_reads};

const OPEN: &str = "0be7000000000001";

/// Of a program nothing is known of yet.
fn unseen(stage: &'static str, hash: &str) -> Arc<Shader> {
    Arc::new(Shader {
        stage,
        hash: hash.to_owned(),
        container: Arc::new(b"only its first translation says anything".to_vec()),
        translated: OnceLock::new(),
        quad: OnceLock::new(),
        dual_src: OnceLock::new(),
        quad_dual_src: OnceLock::new(),
        under: on_records(stage, hash),
    })
}

/// A sound pipeline and one with the program [`OPEN`], as each start of the preparation loads them.
fn catalog(compute: bool) -> [Arc<Pending>; 2] {
    if compute {
        return ["0be7000000000002", OPEN].map(|hash| Arc::new(pending(vec![unseen("compute", hash)], None)));
    }
    // One vertex stage for both: its library is the sound one's too.
    let first = unseen("vertex", "0be7000000000003");
    ["0be7000000000004", OPEN].map(|hash| test_gfx(&first, Some(&unseen("pixel", hash)), 1))
}

fn keys(jobs: &[Arc<Pending>]) -> HashSet<String> {
    jobs.iter().map(|job| job.key().to_owned()).collect()
}

fn plan(jobs: &[Arc<Pending>], gpl: bool) -> CatalogPlan {
    plan_catalog_prewarm(jobs, &keys(jobs), &HashSet::new(), GplPrewarmScope::FullCorpus, gpl, &[], Vec::new())
}

fn translate(open: bool) -> impl Fn(&Shader, bool) + Sync {
    move |shader, _| translate_with_far_reads(shader, u16::from(open && shader.hash == OPEN))
}

fn prepare(backend: &StatefulHostBackend, jobs: &[Arc<Pending>], open: bool) -> PrepareReport {
    let opts = PrepareOptions { threads: Some(1), ..Default::default() };
    prepare_plan(backend as &dyn HostBackend, &plan(jobs, backend.capabilities().graphics_pipeline_library), &opts, &translate(open)).unwrap()
}

fn holds(backend: &StatefulHostBackend, job: &Pending) -> bool {
    let alias = sidecar::alias_of_pending(job.key(), job.shaders(), job.effective_graphics(), false, sidecar::cache_mode_of(backend));
    backend.pipeline_binary_alias_keys(&alias).is_some()
}

/// Nothing is made or counted of the one the game leaves out, and the other is ready. In a store that has both by an earlier answer, the one is taken out if its program is known now; if none is known, nothing is translated and both stay ready.
fn leaves_out_what_the_game_does(compute: bool, gpl: bool) {
    let total = |report: &PrepareReport| if compute { report.compute_total } else { report.drawn_total };
    let ready = |report: &PrepareReport| {
        let [a, b, c] = if compute {
            [report.compute_compiled, report.compute_aliased, report.compute_skipped]
        } else {
            [report.drawn_compiled, report.drawn_aliased, report.drawn_skipped]
        };
        a + b + c
    };
    for (stored, known) in [(false, false), (true, true), (true, false)] {
        let what = format!("compute {compute}, libraries {gpl}, binaries there {stored}, programs known {known}");
        let backend = StatefulHostBackend::new(Arc::new(PersistedBinaryStore::default()), gpl);
        let _device = crate::shader_cache::test_device::with_test_device(&backend.capabilities());
        if stored {
            let report = prepare(&backend, &catalog(compute), false);
            assert!(report.is_complete() && total(&report) == 2, "{what}: {report:?}");
        }
        let jobs = || {
            let jobs = catalog(compute);
            assert!(jobs.iter().all(|job| !job.is_refused()), "{what}: nothing is known when the plan is made");
            if known {
                jobs.iter().flat_map(|job| job.shaders()).for_each(|shader| translate(true)(shader, false));
            }
            jobs
        };
        let (planned, session_jobs) = (jobs(), jobs());
        let report = prepare(&backend, &planned, true);
        let opts = PrepareOptions { threads: Some(1), ..Default::default() };
        // The preparation with workers plans by the same answers.
        let session = begin_prepare_session_with(&backend as &dyn HostBackend, plan(&session_jobs, gpl), opts, &translate(true)).unwrap();
        let in_session = if compute { session.compute_total } else { session.drawn_total };
        assert_eq!((report.failed, report.untranslated), (0, 0), "{what}: {report:?}");
        if stored && !known {
            assert_eq!((total(&report), ready(&report), in_session), (2, 2, 2), "{what}: {report:?}");
            assert!(report.is_complete() && session.defects.is_empty(), "{what}: {report:?}");
            let untouched = planned.iter().chain(&session_jobs).flat_map(|job| job.shaders()).all(|shader| shader.translated.get().is_none());
            assert!(untouched, "{what}: a warm start translates nothing");
            continue;
        }
        assert_eq!((total(&report), ready(&report), in_session), (1, 1, 1), "{what}: {report:?}");
        assert!(report.catalog_defects == 1 && !report.is_complete(), "{what}: {report:?}");
        assert_eq!([&planned[0], &planned[1]].map(|job| holds(&backend, job)), [true, stored], "{what}");
        // The game's own question.
        let asked = planned.each_ref().map(|job| interface::settled(job.shaders(), job.effective_graphics(), false, None));
        assert_eq!(asked, [Ok(()), Err(Why::OpenReads)], "{what}");
        assert_eq!(session.defects, [CatalogDefect::LeftOut { key: session_jobs[1].key().to_owned(), quad: false, why: Why::OpenReads.to_string() }], "{what}");
    }
}

/// The pipelines of [`catalog`]; what the shader cache keeps of [`OPEN`] does not hold.
fn catalog_with_a_bad_plan(compute: bool) -> [Arc<Pending>; 2] {
    let bad = |stage| {
        let shader = unseen(stage, OPEN);
        keep_a_bad_plan(&shader);
        shader
    };
    if compute {
        return [catalog(true)[0].clone(), Arc::new(pending(vec![bad("compute")], None))];
    }
    let first = unseen("vertex", "0be7000000000003");
    [unseen("pixel", "0be7000000000004"), bad("pixel")].map(|pixel| test_gfx(&first, Some(&pixel), 1))
}

#[test]
fn a_stored_pipeline_whose_kept_push_plan_does_not_hold_is_named_and_not_counted_ready() {
    for (compute, gpl) in [(true, true), (false, false), (false, true)] {
        let what = format!("compute {compute}, libraries {gpl}");
        let backend = StatefulHostBackend::new(Arc::new(PersistedBinaryStore::default()), gpl);
        let _device = crate::shader_cache::test_device::with_test_device(&backend.capabilities());
        let stored = prepare(&backend, &catalog(compute), false);
        assert!(stored.is_complete(), "{what}: {stored:?}");

        let jobs = catalog_with_a_bad_plan(compute);
        assert!(jobs.iter().all(|job| !job.is_refused() && holds(&backend, job)), "{what}");
        let game = |job: &Pending| interface::at_creation(job.shaders(), job.effective_graphics(), false);
        assert_eq!(game(&jobs[0]), AtCreation::Unknown, "{what}");
        let AtCreation::Fault(why) = game(&jobs[1]) else { panic!("{what}: the game takes it") };
        assert!(why.contains("push plan"), "{what}: {why}");

        let before = PLAN_FAULTS.get();
        let report = prepare(&backend, &jobs, false);
        assert!(PLAN_FAULTS.get() > before, "{what}: counted");
        let [total, skipped] = if compute { [report.compute_total, report.compute_skipped] } else { [report.drawn_total, report.drawn_skipped] };
        assert_eq!((total, skipped, report.catalog_defects, report.is_complete()), (1, 1, 1, false), "{what}: {report:?}");
        assert_eq!((report.failed, report.untranslated), (0, 0), "{what}: {report:?}");
        let opts = PrepareOptions { threads: Some(1), ..Default::default() };
        let session = begin_prepare_session_with(&backend as &dyn HostBackend, plan(&jobs, gpl), opts, &translate(false)).unwrap();
        let named = CatalogDefect::LeftOut { key: jobs[1].key().to_owned(), quad: false, why: format!("{}: {why}", Why::PlanFault) };
        assert_eq!(session.defects, [named], "{what}");
        assert!(jobs.iter().flat_map(|job| job.shaders()).all(|shader| shader.translated.get().is_none()), "{what}: nothing is translated for it");
    }
}

#[test]
fn a_compute_pipeline_the_game_leaves_out_by_its_first_translation_is_not_counted_ready() {
    leaves_out_what_the_game_does(true, true);
}

#[test]
fn a_graphics_pipeline_the_game_leaves_out_by_its_first_translation_is_not_counted_ready() {
    for gpl in [false, true] {
        leaves_out_what_the_game_does(false, gpl);
    }
}
