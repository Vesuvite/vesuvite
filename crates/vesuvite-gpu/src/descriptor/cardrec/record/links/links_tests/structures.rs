//! Views of ray structures: the slot of what stands at the title's address, and that address by number.

use std::sync::atomic::Ordering::Acquire;

use super::*;
use crate::host::HostList;
use crate::rt::stand::{self, Stands};

const TITLE: u64 = 0x5_8500_0000;
const OTHER: u64 = 0x5_8600_0000;

pub(super) fn view(title: u64) -> View {
    let mut words = [0; 10];
    (words[1], words[4], words[5]) = (11, title as u32, (title >> 32) as u32);
    View::Shader(0, Some(words))
}

pub(super) fn is(top: AccelStructHandle) -> Option<InSlot> {
    Some(InSlot::Image(ShownId::Structure(top)))
}

/// The title's address that the number at `place` has.
fn named(rig: &Rig, place: u32) -> u64 {
    rig.all.structures[rig.number(place).0 as usize].load(Acquire)
}

/// As [`agrees`], and only the places of `moved` go to the card again.
#[track_caller]
fn follows(rig: &Rig, places: &[(u32, Option<InSlot>)], moved: &[u32], what: &str) {
    let filled: Vec<u32> = places.iter().map(|&(place, _)| rig.filled(place)).collect();
    let sent = collected(rig);
    assert_eq!(sent.iter().map(|&(place, _)| place).collect::<Vec<_>>(), moved, "{what}: what goes to the card");
    for (&slot, (place, shown)) in filled.iter().zip(places) {
        assert_eq!((slot != NULL_SLOT).then(|| rig.card.at(slot)).flatten(), *shown, "{what}: a table filled from place {place} now");
        assert_eq!(rig.recorded(*place), slot, "{what}: the view heap at {place}");
    }
    let (lost, looked) = rig.all.test_lost();
    assert!(lost.is_empty() && looked > 0, "{what}: lost {lost:?} of {looked}");
}

alone!(a_structures_slot_follows_what_the_title_builds_at_its_address, |rig| {
    let empty = stand::rays();
    rig.write(0, &view(TITLE));
    rig.copy(0, 1);
    rig.write(2, &view(OTHER));
    follows(rig, &[(0, is(empty)), (1, is(empty)), (2, is(empty))], &[0, 1, 2], "nothing is built: rays miss");
    assert_eq!([0, 1, 2].map(|place| named(rig, place)), [TITLE, TITLE, OTHER], "the title's address is known before anything stands there");

    let first = stand::build(TITLE, false);
    follows(rig, &[(0, is(first.handle)), (1, is(first.handle)), (2, is(empty))], &[0, 1], "built");
    let slot = rig.recorded(0);
    let again = stand::build(TITLE, false);
    follows(rig, &[(0, is(first.handle)), (1, is(first.handle)), (2, is(empty))], &[], "built again in its memory");
    assert_eq!((again.handle, rig.recorded(0)), (first.handle, slot), "in place the slot stays");

    let moved = stand::build(TITLE, true);
    follows(rig, &[(0, is(moved.handle)), (1, is(moved.handle)), (2, is(empty))], &[0, 1], "built in other memory");
    assert_ne!(rig.recorded(0), slot);
    assert_eq!(rig.card.at(slot), is(first.handle), "lists of before go on with the one they had");
    rig.settle();
    assert_eq!(rig.card.at(slot), None, "and once they are done nobody has it");

    stand::end(TITLE);
    follows(rig, &[(0, is(empty)), (1, is(empty)), (2, is(empty))], &[0, 1], "a refused build leaves nothing standing");
    rig.all_given_back();
});

/// The title records a list anew that built there: what stood before stands again.
alone!(a_build_on_a_list_let_go_unsent_gives_the_slot_back_to_the_one_before, |rig| {
    let empty = stand::rays();
    let first = stand::build(TITLE, false);
    rig.write(0, &view(TITLE));
    follows(rig, &[(0, is(first.handle))], &[0], "built");
    let slot = rig.recorded(0);
    let list = HostList::new(vesuvite_gpu_abi::CmdListHandle::from_parts(0x9100, 1));
    let second = stand::build_on(Some(&list), TITLE, true);
    follows(rig, &[(0, is(second.handle))], &[0], "built in other memory, on a list");
    crate::rt::let_go(&list);
    follows(rig, &[(0, is(first.handle))], &[0], "the list never went");
    assert_eq!(rig.recorded(0), slot, "the slot it had, which lists of before may still name");
    drop(list);
    assert!(!second.holds_its_bottom());

    let list = HostList::new(vesuvite_gpu_abi::CmdListHandle::from_parts(0x9101, 1));
    stand::bottom_on(&list, TITLE);
    follows(rig, &[(0, is(empty))], &[0], "a bottom level lies there");
    crate::rt::let_go(&list);
    follows(rig, &[(0, is(first.handle))], &[0], "nor did that list go");
    drop(list);
    rig.all_given_back();
});

alone!(a_structure_seen_before_the_host_traces_rays_shows_with_its_first_build, |rig| {
    rig.write(0, &view(TITLE));
    follows(rig, &[(0, None)], &[0], "no rays yet");
    assert_eq!(named(rig, 0), TITLE);
    let _ = stand::rays();
    let first = stand::build(TITLE, false);
    follows(rig, &[(0, is(first.handle))], &[0], "the first build");
    rig.all_given_back();
});

alone!(a_slot_holds_the_memory_of_a_top_level_and_no_bottom_level, |rig| {
    let _ = stand::rays();
    let first: Stands = stand::build(TITLE, false);
    rig.write(0, &view(TITLE));
    follows(rig, &[(0, is(first.handle))], &[0], "built");
    assert!(first.holds_its_bottom() && first.held_by() == 1, "the table of what stands has it");
    let second = stand::build(TITLE, false);
    follows(rig, &[(0, is(first.handle))], &[], "built again in its memory");
    assert!(!first.holds_its_bottom() && first.held_by() == 0, "the slot shows the same memory and keeps nothing of the first build");
    assert!(second.holds_its_bottom());
    rig.all_given_back();
});

alone!(a_number_given_out_again_has_the_address_of_its_new_view, |rig| {
    let (empty, address) = (stand::rays(), 0x5_3200_0000);
    rig.write(0, &view(TITLE));
    let number = rig.number(0);
    for (view, title, shows) in [(view(OTHER), OTHER, is(empty)), (writes(address, flat(28, UNORDERED)), 0, None), (view(TITLE), TITLE, is(empty))] {
        rig.free(0);
        rig.give_back(0);
        rig.settle();
        rig.write(0, &view);
        assert_eq!((rig.number(0), named(rig, 0)), (number, title), "an image names no structure");
        assert_eq!(rig.seen(0), shows);
    }
    rig.all_given_back();
});
