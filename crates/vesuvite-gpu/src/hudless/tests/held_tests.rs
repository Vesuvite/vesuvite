//! What the card tests hold for the card stays when a check fails behind a submission: with the very type they use, and no device.

use std::cell::Cell;
use std::panic::{AssertUnwindSafe, catch_unwind};

use super::on_card::held::Held;

struct Memory<'a>(&'a Cell<u32>);

impl Drop for Memory<'_> {
    fn drop(&mut self) {
        self.0.set(self.0.get() + 1);
    }
}

/// How often the memory was freed, and whether the test that did this is red.
fn freed(test: impl FnOnce(Memory<'_>)) -> (u32, bool) {
    let count = Cell::new(0);
    let red = catch_unwind(AssertUnwindSafe(|| test(Memory(&count)))).is_err();
    (count.get(), red)
}

#[test]
fn it_is_freed_once_the_card_is_through() {
    assert_eq!(freed(|m| drop(Held::sent("a list", m, |_| ()).back(|_| Ok(())))), (1, false));
}

#[test]
fn a_check_that_fails_behind_a_submission_frees_nothing() {
    let test = |m: Memory<'_>| {
        let _held = Held::sent("a list", m, |_| ());
        panic!("a check");
    };
    assert_eq!(freed(test), (0, true));
}

#[test]
fn a_wait_that_fails_frees_nothing() {
    assert_eq!(freed(|m| drop(Held::sent("a list", m, |_| ()).back(|_| Err("not in time".into())))), (0, true));
    assert_eq!(freed(|m| drop(Held::sent("a list", m, |_| ()).back(|_| panic!("the wait itself")))), (0, true));
}

#[test]
fn a_submission_that_fails_frees_nothing() {
    assert_eq!(freed(|m| drop(Held::sent("a list", m, |_| panic!("refused")))), (0, true));
}

#[test]
fn a_submission_nobody_waits_for_is_red() {
    assert_eq!(freed(|m| drop(Held::sent("a list", m, |_| ()))), (0, true));
}
