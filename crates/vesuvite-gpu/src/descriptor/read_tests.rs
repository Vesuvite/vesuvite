use std::cell::{Cell, RefCell};
use std::sync::mpsc::{Sender, channel};
use std::time::Duration;

use vesuvite_gpu_abi::view_record;

#[derive(Debug, PartialEq)]
enum Step {
    Slept { spins: u32, duration: Duration },
    Copied,
}

thread_local! {
    static SPINS: Cell<u32> = const { Cell::new(0) };
    static STEPS: RefCell<Option<Sender<(Step, Sender<()>)>>> = const { RefCell::new(None) };
}

// Only the instrumented reader pauses. Dropping the reply lets it continue.
fn pause_at(step: Step) {
    STEPS.with_borrow(|steps| {
        if let Some(steps) = steps {
            let (resume, wait) = channel();
            if steps.send((step, resume)).is_ok() {
                let _ = wait.recv();
            }
        }
    });
}

pub(super) fn spin_loop() {
    std::hint::spin_loop();
    SPINS.set(SPINS.get().saturating_add(1));
}

pub(super) fn sleep(duration: Duration) {
    std::thread::sleep(duration);
    pause_at(Step::Slept {
        spins: SPINS.replace(0),
        duration,
    });
}

pub(super) fn read_words<const N: usize>(handle: u64) -> [u32; N] {
    let words = super::read_words(handle);
    pause_at(Step::Copied);
    words
}

/// A reader paused in every step of a writer finds one of its two records whole, whichever form they have; `second` 0 is a freed view.
fn reader_meets(sampler: bool, second: u64) {
    #[repr(align(32))]
    struct Slot([u32; 8]);
    let mut slot = Slot([0; 8]);
    let record = &raw mut slot.0;
    let handle = record as u64;
    let store = |key: u64| {
        if sampler {
            super::store_sampler(handle, view_record::pack_sampler(0, key));
        } else if key == 0 {
            super::clear_view(handle);
        } else {
            super::store_view(handle, view_record::null(key));
        }
    };
    let read = |key: u64| if key == 0 { [0; 3] } else { [view_record::TAG, key as u32, (key >> 32) as u32] };
    let first = 0x1111_1111_1111_1111;

    std::thread::scope(|scope| {
        let (steps, events) = channel();
        let next = || {
            events
                .recv_timeout(Duration::from_secs(10))
                .expect("reader did not reach checkpoint")
        };
        let writer = super::writing(handle);
        // SAFETY: this aligned slot outlives the reader; it has not started yet.
        unsafe { (*record)[if sampler { 1 } else { 6 }] = first as u32 };
        let reader = scope.spawn(move || {
            STEPS.set(Some(steps));
            super::read_key(handle, sampler)
        });

        let (step, resume) = next();
        assert_eq!(
            step,
            Step::Slept {
                spins: super::READ_SPINS,
                duration: Duration::from_millis(1)
            }
        );
        // The reader is paused after sleeping. Finish the partial record.
        store(first);
        drop(writer);
        drop(resume);

        // Other tests may briefly write a different slot in the same stripe.
        let resume = loop {
            let (step, resume) = next();
            if step == Step::Copied {
                break resume;
            }
        };
        // The reader copied the first record and is paused before validation.
        store(second);
        drop(events);
        drop(resume);
        assert_eq!(reader.join().unwrap(), read(second));
    });
}

#[test]
fn contended_reader_retries_until_the_record_is_published() {
    for sampler in [false, true] {
        reader_meets(sampler, 0x2222_2222_2222_2222);
    }
}

#[test]
fn a_reader_that_meets_a_free_finds_no_view_and_never_a_mix() {
    reader_meets(false, 0);
}
