//! Unit tests of which copies only freed places of the view heap name (`cardrec/freed.rs`).

use super::*;
use crate::descriptor::cardrec::test_rig::Rig;
use crate::fixed::HeapName;

/// Coherent-heap addresses no other test of the copies uses.
const FIRST: u64 = 0x08_2000_0000;
const LEN: u64 = 4 << 20;

fn view(unordered: bool, at: u64) -> View {
    let mut resource = [0u32; 14];
    (resource[0], resource[4]) = (1, 0x1_0000);
    let mut desc = [0u32; 16];
    let words = if unordered { [39, 1, 0, 0, 16, 0, 0, 0, 1, 0] } else { [39, 1, 0x1688, 0, 0, 0, 16, 0, 1, 0] };
    desc[..10].copy_from_slice(&words);
    (desc[10], desc[11]) = (at as u32, (at >> 32) as u32);
    View::Placed(unordered, resource, desc)
}

/// A rig that names each of its title ranges by a copy of its own.
fn rig(first: u64) -> (Rig, [(u64, Arc<Shadow>); 2]) {
    let rig = Rig::new();
    *rig.card.odd.lock().unwrap() = Some((first, CardAt::Copy(0x10_8000_0000)));
    (rig, [first, first + LEN].map(|at| (at, crate::shadow::loose_window_for_test(at, LEN))))
}

/// What the store says of `copy`, and what a failed read is told; the counts behind it add up.
fn said(rig: &Rig, copy: &Shadow) -> (Option<bool>, bool) {
    rig.all.buffers.assert_consistent();
    (rig.all.buffers.only_freed_name(copy.id()), rig.all.only_freed_slots_name(copy))
}

const IN_USE: (Option<bool>, bool) = (Some(false), false);
const FREED: (Option<bool>, bool) = (Some(true), true);
const GONE_BACK: (Option<bool>, bool) = (None, true);
const NOT_NAMED: (Option<bool>, bool) = (None, false);

#[test]
fn a_copy_is_freed_once_no_place_in_use_names_it_and_stays_so_after_the_last_went_back() {
    let (rig, [(at, copy), (other_at, other)]) = rig(FIRST);
    assert_eq!(said(&rig, &copy), NOT_NAMED);
    rig.write(0, &view(false, at));
    rig.write(1, &view(true, at));
    rig.write(2, &view(false, other_at));
    assert_eq!(said(&rig, &copy), IN_USE);
    rig.free(0);
    rig.free(0);
    assert_eq!(said(&rig, &copy), IN_USE, "place 1 names it, and a place freed twice is one");
    rig.free(1);
    assert_eq!((said(&rig, &copy), said(&rig, &other)), (FREED, IN_USE));
    rig.give_back(0);
    assert_eq!(said(&rig, &copy), FREED);
    rig.give_back(1);
    assert_eq!((said(&rig, &copy), said(&rig, &other)), (GONE_BACK, IN_USE));

    rig.write(0, &view(false, at));
    assert_eq!(said(&rig, &copy), IN_USE, "a new view");
    rig.copy(0, 3);
    rig.free(0);
    assert_eq!(said(&rig, &copy), IN_USE, "its copy at place 3 stands");
    rig.write(3, &View::Shader(0, None));
    assert_eq!(said(&rig, &copy), FREED);
    rig.give_back(0);
    assert_eq!(said(&rig, &copy), GONE_BACK);
    rig.write(2, &View::Shader(0, None));
    assert_eq!(said(&rig, &other), NOT_NAMED, "written over without a free");
    rig.all_given_back();
}

#[test]
fn a_freed_place_written_again_waits_no_more() {
    let (rig, [(at, copy), (other_at, other)]) = rig(FIRST + 2 * LEN);
    rig.write(0, &view(false, at));
    rig.free(0);
    rig.write(0, &view(false, at));
    assert_eq!(said(&rig, &copy), IN_USE, "the same view");
    rig.give_back(0);
    assert_eq!(said(&rig, &copy), IN_USE, "the first use's return ends nothing");
    rig.free(0);
    assert_eq!(said(&rig, &copy), FREED);
    rig.write(0, &view(false, other_at));
    assert_eq!((said(&rig, &copy), said(&rig, &other)), (GONE_BACK, IN_USE), "another view");
    rig.write(1, &view(false, at));
    rig.free(1);
    rig.copy(0, 1);
    assert_eq!((said(&rig, &copy), said(&rig, &other)), (GONE_BACK, IN_USE), "a copy of another place");
    rig.all_given_back();
}

/// The title may release the memory first and free the slot after it.
#[test]
fn a_place_kept_for_picks_and_then_freed_counts_as_freed() {
    let (rig, [(at, copy), _]) = rig(FIRST + 4 * LEN);
    rig.write(0, &view(false, at));
    let list = rig.lists.begin();
    *rig.card.odd.lock().unwrap() = Some((at, CardAt::NotMoved(HeapName::Coherent)));
    rig.all.unmoved.tell(at, at + 0x1000);
    rig.submit();
    assert_eq!(said(&rig, &copy), IN_USE, "kept, not freed");
    rig.free(0);
    assert_eq!(said(&rig, &copy), FREED);
    let _ = rig.lists.end(list);
    rig.submit();
    rig.submit();
    assert_eq!(said(&rig, &copy), FREED);
    rig.give_back(0);
    assert_eq!(said(&rig, &copy), GONE_BACK);
    rig.all_given_back();
}
