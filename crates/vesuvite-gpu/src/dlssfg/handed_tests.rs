//! Which inputs a present gets, and what is told of them.

use vesuvite_gpu_abi::{CmdListHandle, DxgiFormat, ImageId};

use super::copies_tests::{inputs, picture};
use super::matrices_tests::{camera, view};
use super::*;
use crate::titlecopy::Frame;

thread_local! {
    /// Frame generation counts as on for this thread: no version turns it on yet.
    pub(super) static ON: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

fn of(n: u32) -> Inputs {
    let made_for = [picture(2560, 1440, 40), picture(2560, 1440, 34)];
    inputs(Arc::new(InputCopies { depth: ImageId::from_parts(n, 1), vectors: ImageId::from_parts(n, 2), made_for }), false)
}

fn sends(handed: &mut Handed, frame: u64, what: Option<Inputs>) {
    let notes = OnList::default();
    notes.note(what.ok_or(None));
    notes.given(Frame::for_test(frame));
    handed.accept(&notes);
}

/// The depth picture and whether it starts anew.
fn asks(handed: &mut Handed, frame: u64) -> Option<(u32, bool)> {
    handed.for_present(Frame::for_test(frame)).ok().map(|i| (i.copies.depth.index(), i.reset))
}

#[test]
fn a_present_gets_its_own_frames_inputs_and_never_anothers() {
    let mut handed = Handed::new();
    sends(&mut handed, 10, Some(of(1)));
    assert_eq!(asks(&mut handed, 10), Some((1, true)), "the first has no frame before it");
    sends(&mut handed, 12, Some(of(3)));
    assert_eq!(asks(&mut handed, 11), None, "those of the next frame are here already");
    assert_eq!(asks(&mut handed, 12), Some((3, true)), "frame 11 had none: the vectors do not lead to 10");
    sends(&mut handed, 13, Some(of(4)));
    assert_eq!(asks(&mut handed, 13), Some((4, false)));
    // The card got it after its present.
    sends(&mut handed, 13, Some(of(5)));
    assert_eq!(asks(&mut handed, 14), None);
    assert_eq!(handed.waiting(), 0);
}

#[test]
fn a_dispatch_without_copies_leaves_its_frame_none() {
    let mut handed = Handed::new();
    sends(&mut handed, 1, Some(of(1)));
    sends(&mut handed, 1, None);
    assert_eq!(asks(&mut handed, 1), None, "the later dispatch is the frame's");
    sends(&mut handed, 2, Some(of(2)));
    sends(&mut handed, 2, Some(of(3)));
    assert_eq!(asks(&mut handed, 2), Some((3, true)));
    sends(&mut handed, 3, Some(of(4)));
    sends(&mut handed, 3, Some(of(5)));
    assert_eq!(asks(&mut handed, 3), Some((5, true)), "its vectors lead to the first of the two");
}

#[test]
fn a_list_no_title_submission_named_and_presents_nobody_asks_for_keep_nothing() {
    let mut handed = Handed::new();
    let notes = OnList::default();
    notes.note(Ok(of(1)));
    handed.accept(&notes);
    assert_eq!(handed.waiting(), 0);
    (1..100).for_each(|frame| sends(&mut handed, frame, Some(of(1))));
    assert!(handed.waiting() <= 8);
}

#[test]
fn a_frame_some_dispatches_of_which_went_has_none_and_the_next_starts_anew() {
    let mut handed = Handed::new();
    sends(&mut handed, 1, Some(of(1)));
    assert_eq!(asks(&mut handed, 1), Some((1, true)));
    sends(&mut handed, 2, Some(of(2)));
    sends(&mut handed, 2, Some(of(3)));
    (3..10).for_each(|frame| sends(&mut handed, frame, Some(of(4))));
    assert_eq!(asks(&mut handed, 2), None, "the second dispatch alone looks like a whole frame");
    assert_eq!(asks(&mut handed, 3), Some((4, true)));
    assert_eq!(asks(&mut handed, 4), Some((4, false)));
}

#[test]
fn off_the_dispatchs_arguments_are_not_even_read() {
    let list = HostList::new(CmdListHandle::from_parts(0x7_fa01, 1));
    dispatched(&list, || panic!("read"));
    assert!(!list.framegen.any());
}

#[test]
fn sent_while_it_is_off_nothing_is_kept() {
    let list = HostList::new(CmdListHandle::from_parts(0x7_fa00, 1));
    let inputs = of(1);
    let copies = Arc::downgrade(&inputs.copies);
    list.framegen.note(Ok(inputs));
    sent(&list.framegen);
    assert_eq!(copies.strong_count(), 0);
}

#[test]
fn a_feature_is_another_one_when_anything_it_was_made_with_changes() {
    let made = |change: fn(&mut Inputs), size, format, hdr, most| {
        let mut inputs = of(1);
        change(&mut inputs);
        made_with(Generator::Dlss, &inputs, size, format, hdr, most)
    };
    let (size, format) = ([2560, 1440], DxgiFormat::R10G10B10A2_UNORM);
    let first = made(|_| (), size, format, false, 1);
    assert_eq!(first, made(|i| i.reset = true, size, format, false, 1));
    let other_formats: fn(&mut Inputs) = |i| {
        let mut made_for = i.copies.made_for;
        made_for[1].format = DxgiFormat(10);
        i.copies = Arc::new(InputCopies { depth: i.copies.depth, vectors: i.copies.vectors, made_for });
    };
    for other in [
        made(|_| (), [3840, 2160], format, false, 1),
        made(|_| (), size, DxgiFormat::R8G8B8A8_UNORM, false, 1),
        made(|_| (), size, format, true, 1),
        made(|_| (), size, format, false, 2),
        made(|i| i.depth_inverted = false, size, format, false, 1),
        made(other_formats, size, format, false, 1),
    ] {
        assert_ne!(first, other);
        assert!(!first.serves(&other) && !other.serves(&first));
    }
    let less = made(|i| i.render = [1280, 720], size, format, false, 1);
    assert_eq!(first, less, "another part of the same picture filled: the same feature");
}

#[test]
fn a_feature_made_for_more_pixels_serves_fewer_and_never_the_other_way() {
    let made = |width, height| {
        let mut inputs = of(1);
        let made_for = [picture(width, height, 40), picture(width, height, 34)];
        inputs.copies = Arc::new(InputCopies { depth: inputs.copies.depth, vectors: inputs.copies.vectors, made_for });
        inputs.render = [64, 64];
        made_with(Generator::Dlss, &inputs, [2560, 1440], DxgiFormat::R8G8B8A8_UNORM, false, 1)
    };
    let (most, less, wide) = (made(2560, 1440), made(1920, 1080), made(3840, 1080));
    assert!(most.serves(&most) && most.serves(&less));
    assert!(!less.serves(&most) && !most.serves(&wide) && !wide.serves(&most));
}

#[test]
fn a_new_feature_starts_anew_whatever_else_holds() {
    assert!(goes_on(false, false, true));
    assert!(!goes_on(false, false, false));
    assert!(!goes_on(true, false, true) && !goes_on(false, true, true));
}

#[test]
fn the_aspect_told_is_the_one_in_the_matrix_also_where_the_window_has_another() {
    let mut camera = camera([0.0; 3], 0.0, 0.0, 50.0);
    camera.aspect = 1.6;
    let view = view(&camera, true);
    let matrices = view.matrices(None).expect("matrices");
    let image = ImageId::from_parts(9, 1);
    let of_call = Call { backbuffer: image, hudless: None, output: image, size: [3440, 1440], index: 1, count: 1, reset: true, frame_index: 1 };
    let told = told(&view, &of(1), matrices, &of_call);
    let in_matrix = told.matrices.view_to_clip[1][1] / told.matrices.view_to_clip[0][0];
    assert!((told.camera_aspect - 1.6).abs() < 1e-6 && (in_matrix - 1.6).abs() < 1e-5, "{} {in_matrix}", told.camera_aspect);
}
