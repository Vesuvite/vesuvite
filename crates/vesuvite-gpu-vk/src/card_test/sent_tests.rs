//! The very type the swapchain and the frame generation tests submit with, on a line that fails in every way: nothing is freed unless exactly this submission is through.

use std::cell::{Cell, RefCell};
use std::panic::{AssertUnwindSafe, catch_unwind};

use vesuvite_gpu_abi::BackendError;

use super::*;

struct Fake {
    submit: fn() -> BackendResult<()>,
    wait: fn() -> BackendResult<bool>,
    at: u64,
    calls: RefCell<Vec<&'static str>>,
}

const GOOD: fn() -> Fake = || Fake { submit: || Ok(()), wait: || Ok(true), at: 1, calls: RefCell::default() };

impl Line for Fake {
    fn submit(&self, _: CmdListHandle, _: FenceHandle) -> BackendResult<()> {
        self.calls.borrow_mut().push("submit");
        (self.submit)()
    }
    fn wait(&self, _: FenceHandle) -> BackendResult<bool> {
        self.calls.borrow_mut().push("wait");
        (self.wait)()
    }
    fn reached(&self, _: FenceHandle) -> u64 {
        self.at
    }
    fn free(&self, _: CmdListHandle, _: FenceHandle) {
        self.calls.borrow_mut().push("free");
    }
}

struct Memory<'a>(&'a Cell<u32>);

impl Drop for Memory<'_> {
    fn drop(&mut self) {
        self.0.set(self.0.get() + 1);
    }
}

fn sent<'a>(line: &Fake, count: &'a Cell<u32>) -> Sent<Memory<'a>> {
    Sent::new(line, "a list and its memory", CmdListHandle::from_parts(1, 1), FenceHandle::from_parts(1, 1), Memory(count))
}

/// The calls on the line, how often the memory was freed, and whether the test that did this is red.
fn ran(line: Fake, test: impl FnOnce(&Fake, &Cell<u32>)) -> (Vec<&'static str>, u32, bool) {
    let count = Cell::new(0);
    let red = catch_unwind(AssertUnwindSafe(|| test(&line, &count))).is_err();
    (line.calls.take(), count.get(), red)
}

#[test]
fn list_fence_and_memory_go_once_behind_the_wait() {
    let test = |line: &Fake, count: &Cell<u32>| {
        let memory = sent(line, count).done(line, || line.calls.borrow_mut().push("after"));
        assert_eq!(count.get(), 0);
        drop(memory);
    };
    assert_eq!(ran(GOOD(), test), (vec!["submit", "wait", "after", "free"], 1, false));
}

#[test]
fn a_failed_submission_frees_nothing() {
    let line = Fake { submit: || Err(BackendError::DeviceLost("planted".into())), ..GOOD() };
    assert_eq!(ran(line, |line, count| drop(sent(line, count).done(line, || ()))), (vec!["submit"], 0, true));
}

#[test]
fn a_failed_wait_or_another_value_frees_nothing() {
    let lines = [
        Fake { wait: || Ok(false), at: 0, ..GOOD() },
        Fake { wait: || Err(BackendError::DeviceLost("planted".into())), ..GOOD() },
        Fake { at: 0, ..GOOD() },
        Fake { at: 2, ..GOOD() },
        Fake { at: u64::MAX, ..GOOD() },
    ];
    for (at, line) in lines.into_iter().enumerate() {
        assert_eq!(ran(line, |line, count| drop(sent(line, count).done(line, || ()))), (vec!["submit", "wait"], 0, true), "line {at}");
    }
}

#[test]
fn a_check_that_fails_before_or_in_the_wait_frees_nothing() {
    let before = |line: &Fake, count: &Cell<u32>| {
        let _sent = sent(line, count);
        panic!("a check");
    };
    assert_eq!(ran(GOOD(), before), (vec!["submit"], 0, true));
    let after = |line: &Fake, count: &Cell<u32>| drop(sent(line, count).done(line, || panic!("the clock")));
    assert_eq!(ran(GOOD(), after), (vec!["submit", "wait"], 0, true));
}
