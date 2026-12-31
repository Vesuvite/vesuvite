//! A snapshot's memory ends with its copy, or with the last range shaders may write: what is noted for it then is counted and never carried out. Each test alone in its process, as the notes are one list for all copies.

use super::*;

fn alone(name: &str) -> bool {
    crate::test_child::run_in_isolated_child_with("VSV_TEST_SNAPSHOT_END", &format!("shadow::snapshot_end_tests::{name}"), |_| ())
}

/// A copy of `title` whose card side is `held`.
fn copy_of(id: u32, title: &[u8], held: &mut [u8]) -> Shadow {
    assert_eq!(title.len(), held.len());
    Shadow::mapped_for_test(BufferId::from_parts(id, 1), held.as_mut_ptr(), title.as_ptr() as u64, title.len() as u64)
}

/// Parts noted for any snapshot.
fn noted() -> usize {
    SNAPS.lock().unwrap().len()
}

/// `N` bytes of the snapshot of `copy` from byte `from` on, which were carried out: it holds them in its room, without a length.
fn snapshot_of<const N: usize>(copy: &Shadow, from: usize) -> [u8; N] {
    let before = copy.before.lock().unwrap();
    let before = before.as_ref().expect("a declared range");
    assert!(from + N <= before.capacity());
    // SAFETY: inside its room, and written by `take_snapshots`.
    unsafe { before.as_ptr().add(from).cast::<[u8; N]>().read() }
}

#[test]
fn a_copy_that_ends_with_a_part_noted_is_counted_and_the_part_is_not_carried_out() {
    if !alone("a_copy_that_ends_with_a_part_noted_is_counted_and_the_part_is_not_carried_out") {
        return;
    }
    let title = [0u8; 64];
    let at = title.as_ptr() as usize;
    let (mut ends, mut stays) = ([5u8; 64], [6u8; 64]);
    let (ends, stays) = (copy_of(0x7601, &title, &mut ends), copy_of(0x7602, &title, &mut stays));
    ends.writing(at + 16, 16);
    stays.writing(at + 32, 8);
    assert_eq!((noted(), NOTE_OUTLIVED.get()), (2, 0));
    drop(ends);
    assert_eq!((noted(), NOTE_OUTLIVED.get()), (1, 1), "its own part alone");
    take_snapshots();
    assert_eq!((noted(), snapshot_of(&stays, 32)), (0, [6; 8]), "the other copy's part was carried out");
    drop(stays);
    assert_eq!(NOTE_OUTLIVED.get(), 1, "a copy whose parts were taken ends without a word");
}

#[test]
fn a_snapshot_given_back_with_a_part_noted_is_counted_and_the_part_is_not_carried_out() {
    if !alone("a_snapshot_given_back_with_a_part_noted_is_counted_and_the_part_is_not_carried_out") {
        return;
    }
    let title = [0u8; 64];
    let range = (title.as_ptr() as usize + 16, title.as_ptr() as usize + 32);
    let mut held = [5u8; 64];
    let copy = copy_of(0x7603, &title, &mut held);
    copy.writing(range.0, 16);
    copy.copy_back_done(&[range]);
    assert!(copy.before.lock().unwrap().is_none(), "given back");
    assert_eq!((noted(), NOTE_OUTLIVED.get()), (0, 1));
    // In the order of a submission.
    copy.writing(range.0, 16);
    take_snapshots();
    assert_eq!(snapshot_of(&copy, 16), [5; 16]);
    copy.copy_back_done(&[range]);
    assert_eq!((noted(), NOTE_OUTLIVED.get()), (0, 1));
}
