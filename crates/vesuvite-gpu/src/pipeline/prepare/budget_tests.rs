use std::io::ErrorKind;
use std::sync::atomic::{AtomicUsize, Ordering};

use super::super::tests::{FakeBackend, fake_translate, work_stealing_catalog};
use super::super::{
    PrepareOptions, ShardWorkerPlan, SharedWorkQueueState, WeightGate, begin_prepare_session_in,
    begin_prepare_session_with, run_shard_worker_plan_in,
};
use super::{Budget, FreeMemory, NoRoom};

const GIB: u64 = 1 << 30;

fn free(ram: u64, commit: u64) -> Option<FreeMemory> {
    Some(FreeMemory { ram, commit })
}

fn refused() -> Result<Budget, NoRoom> {
    Budget::on_windows(free(0, 0))
}

#[test]
fn windows_refuses_no_answer_and_no_room_and_says_both_numbers() {
    assert!(
        Budget::on_windows(None)
            .unwrap_err()
            .to_string()
            .contains("does not say")
    );
    for (ram, commit) in [
        (0, 0),
        (0, 16 * GIB),
        (16 * GIB, 0),
        (1, 16 * GIB),
        (16 * GIB, 1),
    ] {
        let why = Budget::on_windows(free(ram, commit))
            .unwrap_err()
            .to_string();
        assert!(
            why.contains(&format!(
                "only 0 MB of memory are free ({} MB of RAM, {} MB that",
                ram >> 20,
                commit >> 20
            )),
            "{why}"
        );
        assert_eq!(why.lines().count(), 1, "the player reads one line");
    }
}

#[test]
fn a_start_on_windows_needs_what_one_worker_takes_and_says_what_is_there_and_what_is_needed() {
    let enough = |ram, commit| Budget::enough_on_windows(free(ram, commit));
    let needed = 768 << 20;
    assert_eq!(enough(needed, needed), Ok(()));
    assert_eq!(enough(16 * GIB, 16 * GIB), Ok(()));
    for (ram, commit) in [(needed - 1, 16 * GIB), (16 * GIB, needed - 1)] {
        let why = enough(ram, commit).unwrap_err().to_string();
        assert!(why.starts_with("Cannot start: only 767 MB of memory are free"), "{why}");
        assert!(why.ends_with("needs 768 MB. Close other programs and start again."), "{why}");
        assert_eq!(why.lines().count(), 1, "the player reads one line");
    }
    assert!(Budget::enough_on_windows(None).is_err());
}

/// The share the parent asks for twice, for its queue and for its workers, and what a worker makes of it.
#[test]
fn linux_refuses_at_none_of_the_later_places_whatever_the_kernel_says() {
    for available in [None, Some(0), Some(1), Some(GIB), Some(u64::MAX)] {
        for workers in [0, 1, 8, 64] {
            let share = Budget::on_linux(available).share(workers).bytes();
            let worker = super::super::worker_budget(share, || Ok(Budget::on_linux(available)));
            assert!(worker.is_ok(), "{available:?}, {workers} workers");
        }
    }
    #[cfg(not(windows))]
    assert!([1, 8, 64].iter().all(|&n| super::super::shard_memory_budget_bytes(n).is_ok()));
}

#[test]
fn windows_gives_70_percent_of_the_smaller_of_ram_and_commit() {
    let part = 16 * GIB * 70 / 100;
    for (ram, commit) in [
        (16 * GIB, 16 * GIB),
        (16 * GIB, 40 * GIB),
        (40 * GIB, 16 * GIB),
    ] {
        assert_eq!(Budget::on_windows(free(ram, commit)).unwrap().bytes(), part);
    }
    assert_eq!(
        Budget::on_windows(free(2, 2)).unwrap().bytes(),
        1,
        "the least that is room"
    );
}

#[test]
fn linux_goes_on_as_ever_and_no_answer_is_no_limit() {
    let of = |available| Budget::on_linux(available).bytes();
    assert_eq!(of(None), u64::MAX);
    assert_eq!(
        [of(Some(0)), of(Some(1))],
        [1, 1],
        "no job weighs so little: as a limit of 0"
    );
    assert_eq!(of(Some(1000)), 700);
    assert_eq!(of(Some(16 * GIB)), 16 * GIB * 70 / 100);
    assert_eq!(of(Some(u64::MAX)), (u128::from(u64::MAX) * 70 / 100) as u64);
}

#[test]
fn a_share_is_never_zero_and_no_limit_stays_none() {
    let share = |available, workers| Budget::on_linux(available).share(workers).bytes();
    assert_eq!(share(None, 8), u64::MAX);
    assert_eq!(share(Some(1000), 7), 100);
    assert_eq!(share(Some(1000), 0), 700);
    assert_eq!(share(Some(2), 64), 1);
    assert!(Budget::of_plan(0).is_err());
    assert_eq!(Budget::of_plan(5).unwrap().bytes(), 5);
}

#[test]
fn one_thread_passes_its_gate_and_many_wait_at_theirs() {
    let budget = Budget::of_plan(700).unwrap();
    let alone = WeightGate::for_run(budget, 1, 3);
    assert_eq!(
        (alone.budget, alone.bypass, alone.max_giants),
        (700, true, usize::MAX)
    );
    let many = WeightGate::for_run(budget, 8, 3);
    assert_eq!((many.budget, many.bypass, many.max_giants), (700, false, 3));
    assert_eq!(WeightGate::for_run(budget, 8, 0).max_giants, 1);
}

#[test]
fn without_room_a_preparation_translates_nothing_on_one_thread_or_many() {
    for threads in [1, 8] {
        let translated = AtomicUsize::new(0);
        let begin = |room: &dyn Fn() -> Result<Budget, NoRoom>| {
            let opts = PrepareOptions {
                threads: Some(threads),
                monolithic: true,
                ..Default::default()
            };
            let (_, plan) = work_stealing_catalog(&format!("room{threads}"), 3, 1);
            begin_prepare_session_in(
                &FakeBackend::gpl(),
                plan,
                opts,
                &|shader, dual_src| {
                    translated.fetch_add(1, Ordering::Relaxed);
                    fake_translate(shader, dual_src);
                },
                room,
            )
        };
        assert_eq!(begin(&refused).err(), refused().err(), "threads={threads}");
        assert_eq!(translated.load(Ordering::Relaxed), 0, "threads={threads}");
        assert!(begin(&|| Budget::of_plan(GIB)).is_ok());
        assert!(
            translated.load(Ordering::Relaxed) > 0,
            "threads={threads}: with room the same catalog is translated"
        );
    }
}

#[test]
fn a_worker_takes_its_part_or_what_is_left_if_that_is_less() {
    let of = |planned, left| {
        super::super::worker_budget(planned, || Budget::of_plan(left)).map(Budget::bytes)
    };
    assert_eq!((of(4 * GIB, GIB), of(GIB, 4 * GIB)), (Ok(GIB), Ok(GIB)));
    assert_eq!(of(4 * GIB, u64::MAX), Ok(4 * GIB));
    assert!(of(0, GIB).is_err() && of(GIB, 0).is_err());
}

#[test]
fn a_worker_without_room_takes_no_unit_and_opens_no_queue() {
    let dir = std::env::temp_dir().join(format!("vesuvite-worker-room-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let opts = PrepareOptions {
        threads: Some(1),
        monolithic: true,
        ..Default::default()
    };
    let session = begin_prepare_session_with(
        &FakeBackend::gpl(),
        work_stealing_catalog("worker-room", 3, 0).1,
        opts,
        &fake_translate,
    )
    .unwrap();
    let (_, state_path, plans) = session
        .build_work_stealing_plans(1, 1, [0x55; 32], &dir, &dir, &dir)
        .unwrap();
    let state = SharedWorkQueueState::open(&state_path).unwrap();
    let before = state.snapshot();

    let no_queue = ShardWorkerPlan {
        work_queue_path: dir.join("none.txt"),
        work_state_path: dir.join("none.state"),
        ..plans[0].clone()
    };
    for threads in [1, 8] {
        for plan in [&plans[0], &no_queue] {
            let plan = ShardWorkerPlan {
                threads,
                ..plan.clone()
            };
            let why = run_shard_worker_plan_in(&plan, refused).unwrap_err();
            assert_eq!(
                (why.kind(), why.to_string()),
                (ErrorKind::OutOfMemory, refused().unwrap_err().to_string())
            );
            let zero = ShardWorkerPlan {
                budget_bytes: 0,
                ..plan
            };
            let why = run_shard_worker_plan_in(&zero, || Budget::of_plan(GIB)).unwrap_err();
            assert!(why.to_string().contains("0 bytes of memory"), "{why}");
        }
    }
    let after = state.snapshot();
    assert_eq!(
        (after.done_units, after.committed_workers),
        (before.done_units, before.committed_workers)
    );
    assert_eq!(
        state
            .claim_unit(super::super::QueuePhase::Compute, 0, 3, 1)
            .map(|unit| unit.index),
        Some(0),
        "the first unit is still there"
    );
    drop(state);
    let _ = std::fs::remove_dir_all(&dir);
}
