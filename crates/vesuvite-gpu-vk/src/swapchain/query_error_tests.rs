//! An error of a query frees and reuses nothing; a lost device and a shutdown still come to an end.

use std::cell::Cell;

use super::quiesce_tests::windowed;
use super::*;

const TIMELINE: FenceHandle = FenceHandle::from_parts(9, 1);
const SEM: u64 = 7;
const FAILED: FenceRead = FenceRead::Failed(vk::Result::ERROR_OUT_OF_HOST_MEMORY);

/// One picture the card writes until 5, whose acquire semaphore is free after that too.
fn waiting() -> SwapchainEntry {
    let mut entry = windowed(1);
    entry.chains.push(ImageChain {
        image: ImageId::from_parts(100, 1),
        timeline: TIMELINE,
        written: 5,
        present_sem: vk::Semaphore::null(),
        present_fence: vk::Fence::from_raw(3),
        sent: Sent::Surely,
        to_present: vk::CommandBuffer::null(),
        held: None,
    });
    entry.acquire_pool.push(AcquireSem { sem: vk::Semaphore::from_raw(SEM), wait: AcquireWait::After(TIMELINE, 5) });
    entry
}

fn retired() -> Mutex<SwapchainState> {
    let mut st = SwapchainState::new();
    st.push_retired(waiting(), None, false);
    Mutex::new(st)
}

/// One reclaim as the manager's: (something is still pending, entries freed).
fn reclaimed(state: &Mutex<SwapchainState>, read: FenceRead, shown: Result<bool, vk::Result>, lost: bool) -> (bool, usize) {
    let freed = Cell::new(0);
    let pending = reclaim_with(
        state,
        |r, successor| judge(r, successor, |_| read, |_| shown, true, lost),
        |_| panic!("nothing to drain"),
        || panic!("no wait on the queue with present fences"),
        |_| freed.set(freed.get() + 1),
    );
    (pending, freed.get())
}

#[test]
fn an_acquire_takes_a_semaphore_again_only_after_its_value_was_read() {
    for read in [FAILED, FenceRead::Lost, FenceRead::Gone, FenceRead::Buried(None), FenceRead::At(4)] {
        let mut st = SwapchainState::new();
        let sc = st.insert_live(waiting()).ok().expect("open");
        let taken = st.take_acquire_sem(sc, |_, v| read.passed(v)).expect("a live swapchain").1;
        assert_eq!(taken, None, "{read:?}");
        assert_eq!(st.live_entry(sc).unwrap().acquire_pool.len(), 1, "it stays in the pool: {read:?}");
        let taken = st.take_acquire_sem(sc, |_, v| FenceRead::At(5).passed(v)).expect("a live swapchain").1;
        assert_eq!(taken, Some(vk::Semaphore::from_raw(SEM)));
    }
}

#[test]
fn a_query_error_frees_nothing_and_the_next_good_answer_does() {
    let bad = Err(vk::Result::ERROR_OUT_OF_DEVICE_MEMORY);
    for (read, shown) in [(FAILED, Ok(true)), (FenceRead::At(5), bad), (FAILED, bad), (FenceRead::Gone, Ok(true)), (FenceRead::Buried(None), Ok(true))] {
        let state = retired();
        for _ in 0..3 {
            assert_eq!(reclaimed(&state, read, shown, false), (true, 0), "{read:?} {shown:?}");
        }
        assert_eq!(reclaimed(&state, FenceRead::At(5), Ok(true), false), (false, 1));
    }
}

#[test]
fn a_lost_device_frees_what_waits_for_a_value_that_never_comes() {
    for (read, shown, told) in [
        (FenceRead::At(4), Ok(false), true),
        (FAILED, Err(vk::Result::ERROR_UNKNOWN), true),
        (FenceRead::Lost, Err(vk::Result::ERROR_DEVICE_LOST), false),
    ] {
        assert_eq!(reclaimed(&retired(), read, shown, told), (false, 1), "{read:?} {shown:?}");
    }
}

#[test]
fn a_shutdown_ends_while_every_query_fails_and_frees_nothing() {
    let quiesced = |read, lost| {
        let mut st = SwapchainState::new();
        st.table.insert(waiting());
        let (state, idles, freed) = (Mutex::new(st), Cell::new(0), Cell::new(0));
        let settled = quiesce_with(
            &state,
            |entry| state.lock().unwrap().push_retired(entry, None, false),
            || {
                let (pending, now) = reclaimed(&state, read, Ok(true), lost);
                freed.set(freed.get() + now);
                pending
            },
            || idles.set(idles.get() + 1),
        );
        (settled, idles.get(), freed.get(), state.into_inner().unwrap())
    };
    let (settled, idles, freed, mut st) = quiesced(FAILED, false);
    assert_eq!((settled, idles, freed), (false, QUIESCE_ROUNDS, 0), "it ends, and says that it is not settled");
    assert!(st.take_for_teardown(false).is_none(), "so the device is left with its children");
    let (settled, idles, freed, _) = quiesced(FAILED, true);
    assert_eq!((settled, idles, freed), (true, 0, 1), "a lost device has nothing to wait for");
}
