//! The ranges' host copy objects as a thread has them: taking one writes no count that the other recording threads read, where a range serves thousands of binds a frame.

use std::cell::RefCell;
use std::rc::Rc;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering::{Acquire, Release}};

use crate::shadow::Shadow;

/// How often the ranges changed.
static CHANGES: AtomicU64 = AtomicU64::new(0);

struct Kept {
    changes: u64,
    ranges: Vec<(u64, u64, Rc<Arc<Shadow>>)>,
}

thread_local! {
    static KEPT: RefCell<Kept> = const { RefCell::new(Kept { changes: 0, ranges: Vec::new() }) };
}

/// The list of ranges is another from now on.
pub(super) fn changed() {
    CHANGES.fetch_add(1, Release);
}

/// The host copy object of the range that holds `at` ([`super::answer`]), counted on this thread alone.
pub(crate) fn kept_answer(at: u64) -> Option<Rc<Arc<Shadow>>> {
    if !super::WINDOWS.contains(at as usize, 1) {
        return None;
    }
    let changes = CHANGES.load(Acquire);
    KEPT.with_borrow_mut(|kept| {
        if kept.changes != changes {
            kept.ranges.clear();
            kept.changes = changes;
        }
        if let Some((.., shadow)) = kept.ranges.iter().find(|r| r.0 <= at && at < r.1) {
            return Some(shadow.clone());
        }
        let shadow = Rc::new(super::answer(at)?);
        let (start, len) = shadow.span();
        kept.ranges.push((start, start + len, shadow.clone()));
        Some(shadow)
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use vesuvite_gpu_abi::BufferId;

    #[test]
    fn a_kept_answer_is_the_ranges_own_and_ends_with_it() {
        // Any other test's range has every thread ask anew.
        if !crate::test_child::run_in_isolated_child_with("VSV_TEST_KEPT_ANSWER", "fixed::kept::tests::a_kept_answer_is_the_ranges_own_and_ends_with_it", |_| ()) {
            return;
        }
        const AT: u64 = 0x6a_0000_0000;
        super::super::insert_for_test(BufferId::from_parts(0xfb, 1), AT, AT, 1 << 16);
        let first = kept_answer(AT + 8).expect("inside");
        let counted = Arc::strong_count(&first);
        let again = kept_answer(AT + 0xFFFF).expect("inside");
        assert!(Rc::ptr_eq(&first, &again) && Arc::strong_count(&again) == counted, "no shared count is written");
        assert!(kept_answer(AT + (1 << 16)).is_none() && kept_answer(AT - 1).is_none());
        assert!(super::super::release(AT));
        assert!(kept_answer(AT).is_none(), "a released range answers nothing");
        super::super::insert_for_test(BufferId::from_parts(0xfc, 1), AT, AT, 1 << 16);
        assert_eq!(kept_answer(AT).unwrap().buffer, BufferId::from_parts(0xfc, 1));
    }
}
