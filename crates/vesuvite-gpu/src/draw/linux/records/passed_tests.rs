//! Views of memory at the title's own address, of which a list that picks by index holds nothing. Each test alone in its process.

use super::*;
use vesuvite_gpu_abi::address_map::BUFFER_HEAP;

fn alone(name: &str) -> bool {
    crate::test_child::run_in_isolated_child_with("VSV_TEST_PASSED", &format!("draw::linux::records::live_tests::passed::{name}"), |_| ())
}

const RANGE: u64 = 1 << 16;

/// Memory at its own address on the card, range `n` of the test's.
pub(super) fn own(n: u64) -> u64 {
    let at = BUFFER_HEAP.at + n * RANGE;
    // One the backend knows, or no view could be made on it.
    let buffer = crate::backend::backend().unwrap().create_buffer(vesuvite_gpu_abi::MemoryKind::Card, vesuvite_gpu_abi::MemoryPool::Bind, RANGE, true, false).unwrap();
    crate::fixed::insert_for_test(buffer, at, at, RANGE);
    at
}

/// A list that picks and is sent late: the memory behind a view that was passed over waits for it, though the list holds no copy of it.
#[test]
fn memory_let_go_waits_for_a_list_that_picks_and_is_sent_late() {
    if !alone("memory_let_go_waits_for_a_list_that_picks_and_is_sent_late") {
        return;
    }
    struct Gone(Arc<std::sync::atomic::AtomicBool>);
    impl Drop for Gone {
        fn drop(&mut self) {
            self.0.store(true, Relaxed);
        }
    }
    let mut b = Bench::new();
    b.rig.card.as_the_run.store(true, Relaxed);
    let at = own(0);
    show_in_the_heap(false, 500, at);
    let late = b.list();
    b.bind(&late, &picks(1, false));
    let gone = Arc::new(std::sync::atomic::AtomicBool::new(false));
    // As the title's release of a buffer there: no answer any more, told, then left.
    assert!(crate::fixed::release(at));
    crate::shadow::leave_memory(RANGE, Gone(Arc::clone(&gone)));
    let mut others = |b: &mut Bench| {
        for _ in 0..8 {
            let list = b.list();
            b.bind(&list, &reads_nothing());
            crate::host::host().expect("a host").execute(&[&list]);
            list.reset();
            crate::host::reap_completed();
            crate::frame::reap();
        }
    };
    others(&mut b);
    assert!(!gone.load(Relaxed), "the late list may read it yet");
    crate::host::host().expect("a host").execute(&[&late]);
    late.reset();
    others(&mut b);
    assert!(gone.load(Relaxed), "and nobody does now");
}
