//! A title object that ends on another thread while one that holds nothing of the title's follows a view of it.

use std::sync::atomic::AtomicBool;

use super::tables::memory;
use super::*;
use crate::descriptor::cardrec::memory_moved;
use crate::descriptor::cardrec::now::named_cell;
use crate::descriptor::cardrec::record::shows;
use crate::descriptor::cardrec::slots::{Class, Hands};
use crate::descriptor::cardrec::test_rig::BLOCK;
use crate::descriptor::host::{buffer_range, view_stride};
use crate::descriptor::{key_for, view_behind};
use crate::resource::test_buffer_at;

const PIECE: u64 = vesuvite_gpu_abi::address_map::PIECES.at;
const COPY: u64 = 0x5_E000_0000;

fn words([format, count, stride, flags]: [u32; 4]) -> Option<[u32; 10]> {
    Some([format, 1, 0x1688, 0, 0, 0, count, stride, flags, 0])
}

/// A buffer of the title's at `at` and a typed view of it, which is made through the object.
fn viewed(at: u64) -> (usize, View) {
    let object = test_buffer_at(at, 4096) as usize;
    (object, View::Shader(object, words([10, 16, 0, 0])))
}

/// The title's last release of `object` runs on another thread while `follows` is held between its look at the view and at the object behind it.
fn released_in_between(object: usize, follows: impl FnOnce() + Send) {
    let (gate, freed) = (&TestGate::new(), &AtomicBool::new(false));
    let early = std::thread::scope(|scope| {
        scope.spawn(move || {
            stops::hold_at(stops::Stop::ViewFound, None, gate);
            follows();
        });
        gate.wait_paused();
        scope.spawn(move || {
            test_release(object as This);
            freed.store(true, SeqCst);
        });
        // Time for the release, if nothing holds it.
        std::thread::sleep(std::time::Duration::from_millis(300));
        let early = freed.load(SeqCst);
        gate.resume();
        early
    });
    assert!(!early && freed.load(SeqCst), "the object is freed only once nobody follows a view of it");
}

alone!(a_record_of_memory_that_moved_is_written_anew_beside_the_release_of_its_object, |rig| {
    let (object, view) = viewed(PIECE);
    rig.write(0, &view);
    memory_moved(PIECE, PIECE + BLOCK);
    released_in_between(object, || rig.submit());
    assert!(view_behind(key_for(&View::Constant(PIECE, 256))).is_some(), "constants name no object");
    rig.all_given_back();
});

alone!(a_copy_of_a_record_is_made_beside_the_release_of_its_object, |rig| {
    let (object, view) = viewed(PIECE);
    rig.write(0, &view);
    released_in_between(object, || rig.copy(0, 1));
    rig.all_given_back();
});

alone!(a_kept_pick_is_written_anew_beside_the_release_of_its_object, |rig| {
    let (object, view) = viewed(COPY);
    rig.write(0, &view);
    collected(rig);
    let list = rig.lists.begin();
    // The copy goes, its place is kept for the list, and it is there again.
    rig.card.away.lock().unwrap().insert(COPY / BLOCK);
    memory_moved(COPY, COPY + BLOCK);
    rig.submit();
    collected(rig);
    assert_eq!(rig.words(0)[2], 0, "null in the title's memory");
    rig.card.away.lock().unwrap().clear();
    let _ = rig.lists.end(list);
    released_in_between(object, || (0..3).for_each(|_| rig.submit()));
    rig.all_given_back();
});

#[test]
fn a_view_that_waited_gets_its_slot_beside_the_release_of_its_object() {
    if !alone(module_path!(), "a_view_that_waited_gets_its_slot_beside_the_release_of_its_object") {
        return;
    }
    let rig = &Rig::over(memory(64), 64, 128).installed();
    let mut hands = Hands::new(rig.all.slots);
    let taken: Vec<u32> = std::iter::from_fn(|| Some(hands.take(Class::Pair)).filter(|&slot| slot != NULL_SLOT)).collect();
    let (object, view) = viewed(PIECE);
    rig.write(0, &view);
    assert_eq!(rig.all.slots_waiting(), [0, 1]);
    taken.iter().for_each(|&slot| rig.all.slots.let_go(slot));
    drop(hands);
    released_in_between(object, || (0..4).for_each(|_| rig.submit()));
    assert_eq!(rig.all.slots_waiting(), [0, 0]);
    rig.all_given_back();
}

alone!(a_view_found_by_its_key_leaves_nothing_to_follow, |_rig| {
    let object = test_buffer_at(PIECE, 4096) as usize;
    let typed = [10, 16, 0, 0];
    let views = [View::Shader(object, words(typed)), View::Shader(object, words([39, 16, 0, 1])), View::Unordered(object, 0, words([0, 4, 32, 0])), View::Shader(object, None)];
    for view in &views {
        let behind = view_behind(key_for(view)).expect("it stands");
        assert_eq!((behind.view.resources(), behind.cell.is_none()), ([0; 2], true), "{view:?}");
        assert_eq!((behind.shows, shows(&behind.view)), (shows(view), shows(view)), "{view:?}");
        assert_eq!((buffer_range(&behind.view), view_stride(&behind.view)), (buffer_range(view), view_stride(view)), "{view:?}");
    }
    let keys = views.each_ref().map(key_for);
    test_release(object as This);
    assert!(keys.iter().all(|&key| view_behind(key).is_none()), "they ended with it");

    let texture = test_texture_at(0x5_A000_0000, &flat(28, UNORDERED));
    let view = View::Shader(texture as usize, None);
    let behind = view_behind(key_for(&view)).expect("it stands");
    let cell = behind.cell.expect("an image's");
    assert_eq!((behind.shows, cell.id()), (crate::descriptor::cardrec::record::Shows::Image, named_cell(&view).expect("a texture").id()));
    test_release(texture);
    assert!(matches!(cell.image(), crate::resource::CellImage::Ended), "the cell outlives the object");
});
