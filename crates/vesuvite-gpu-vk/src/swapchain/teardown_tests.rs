use super::quiesce_tests::{undrained_entry, windowed};
use super::*;

fn widths(entries: &[SwapchainEntry]) -> Vec<u32> {
    entries.iter().map(|e| e.size.width).collect()
}

fn unsettled() -> SwapchainState {
    let mut st = SwapchainState::new();
    st.table.insert(windowed(7));
    st.push_retired(undrained_entry(), None, false);
    st
}

#[test]
fn a_settled_state_hands_over_nothing_and_allows_the_teardown() {
    let mut st = SwapchainState::new();
    assert!(st.take_for_teardown(false).is_some_and(|entries| entries.is_empty()));
    assert!(st.shutting_down, "the teardown closes admission");
}

#[test]
fn an_unsettled_state_on_a_live_device_refuses_the_teardown_and_keeps_every_entry() {
    let mut st = unsettled();
    assert!(st.take_for_teardown(false).is_none());
    assert!(st.shutting_down, "a refused teardown still closes admission");
    assert_eq!(st.table.values().map(|e| e.size.width).collect::<Vec<_>>(), [7], "the live swapchain is not retired");
    assert_eq!(st.retired.len(), 1, "the retired swapchain is not reclaimed");
    assert!(matches!(st.retired[0].entry.acquire_pool[0].wait, AcquireWait::Undrained(_)), "no drain is claimed");
}

#[test]
fn each_unsettled_kind_alone_refuses_the_teardown() {
    let mut live = SwapchainState::new();
    live.table.insert(windowed(1));
    let mut retired = SwapchainState::new();
    retired.push_retired(windowed(2), None, true);
    let mut cleaning = SwapchainState::new();
    cleaning.cleaning_surfaces.push(3);
    for (kind, mut st) in [("live", live), ("retired", retired), ("cleaning", cleaning)] {
        assert!(st.take_for_teardown(false).is_none(), "a {kind} swapchain must block the teardown");
    }
}

#[test]
fn a_lost_device_hands_over_every_live_and_retired_entry() {
    let mut st = unsettled();
    let entries = st.take_for_teardown(true).expect("nothing is pending on a lost device");
    assert_eq!(widths(&entries), [7, 1], "live entries first, then retired ones");
    assert!(st.wsi_settled(), "no entry is left behind to leak");
}
