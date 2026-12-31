use std::sync::Mutex;
use std::sync::mpsc::channel;
use std::time::Duration;

use super::shutdown::shutdown_serialized;

type Log = Mutex<Vec<String>>;

fn note(lock: &Mutex<()>, log: &Log, step: impl Into<String>) {
    let step = step.into();
    assert!(lock.try_lock().is_err(), "{step} ran without the shutdown lock");
    log.lock().unwrap().push(step);
}

/// Runs one shutdown whose steps give the passed verdicts, and returns the order they ran in.
fn run(flushed: bool, settled: bool, allowed: bool) -> Vec<String> {
    let (lock, log) = (Mutex::new(()), Log::default());
    shutdown_serialized(
        &lock,
        || {
            note(&lock, &log, "flush");
            flushed
        },
        || {
            note(&lock, &log, "quiesce");
            settled
        },
        || allowed,
        || {
            note(&lock, &log, "children");
            true
        },
        |destroy, children| {
            note(&lock, &log, format!("device destroy={destroy}"));
            let children_ok = children();
            note(&lock, &log, format!("children_ok={children_ok}"));
        },
    );
    assert!(lock.try_lock().is_ok(), "the shutdown lock is released at the end");
    log.into_inner().unwrap()
}

#[test]
fn workers_flush_and_swapchains_quiesce_before_the_device_is_locked_and_destroyed() {
    assert_eq!(run(true, true, true), ["flush", "quiesce", "device destroy=true", "children", "children_ok=true"]);
}

#[test]
fn any_missing_confirmation_keeps_the_device_and_its_children_alive() {
    for bits in 0..7u8 {
        let (flushed, settled, allowed) = (bits & 1 != 0, bits & 2 != 0, bits & 4 != 0);
        assert_eq!(
            run(flushed, settled, allowed),
            ["flush", "quiesce", "device destroy=false", "children_ok=false"],
            "flushed={flushed} settled={settled} allowed={allowed}"
        );
    }
}

#[test]
fn a_failed_child_teardown_reaches_the_device_step() {
    let mut children_ok = None;
    shutdown_serialized(&Mutex::new(()), || true, || true, || true, || false, |_, children| children_ok = Some(children()));
    assert_eq!(children_ok, Some(false), "the device step must see that children are still alive");
}

#[test]
fn a_second_caller_starts_only_after_the_first_finished() {
    let (lock, log) = (Mutex::new(()), Log::default());
    let (first_inside_tx, first_inside_rx) = channel();
    let (second_started_tx, second_started_rx) = channel();
    let (second_inside_tx, second_inside_rx) = channel::<()>();
    let step = |who: &str, what: &str| {
        note(&lock, &log, format!("{who} {what}"));
        true
    };
    std::thread::scope(|scope| {
        let (step, lock) = (&step, &lock);
        scope.spawn(move || {
            shutdown_serialized(
                lock,
                || step("first", "flush"),
                || {
                    first_inside_tx.send(()).unwrap();
                    second_started_rx.recv_timeout(Duration::from_secs(10)).expect("the second caller started");
                    let overlap = second_inside_rx.recv_timeout(Duration::from_millis(200));
                    assert!(overlap.is_err(), "the second caller entered a shutdown that was still running");
                    step("first", "quiesce")
                },
                || true,
                || step("first", "children"),
                |_, children| assert!(children() && step("first", "device")),
            );
        });
        scope.spawn(move || {
            first_inside_rx.recv_timeout(Duration::from_secs(10)).expect("the first caller is inside");
            second_started_tx.send(()).unwrap();
            shutdown_serialized(
                lock,
                || {
                    let _ = second_inside_tx.send(());
                    step("second", "flush")
                },
                || step("second", "quiesce"),
                || true,
                || step("second", "children"),
                |_, children| assert!(children() && step("second", "device")),
            );
        });
    });
    let order = log.into_inner().unwrap();
    let steps = ["flush", "quiesce", "children", "device"];
    let expected: Vec<String> = ["first", "second"].iter().flat_map(|w| steps.map(|s| format!("{w} {s}"))).collect();
    assert_eq!(order, expected);
}
