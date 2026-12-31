//! The line that says once a run what the title gives an upscaler.

use super::*;

const LINE: &str = "first upscaler dispatch";

#[test]
fn it_has_every_field_and_comes_once() {
    let Some(_) = isolated("first_line::it_has_every_field_and_comes_once", &[("VSV_DLSS_JITTER", "negate")]) else { return };
    crate::test_log::listen();
    let (list, mut made) = (WaitingList::new(), Made::titles());
    let given = Given { reactive: texture(61, 1), exposure: buffer(), reset: true, flags: 2, ..Given::new() };
    made.dispatches(&list, &given);
    let lines = crate::test_log::lines_with(LINE);
    let [line] = &lines[..] else { panic!("{lines:?}") };
    let (before, behind) = line.split_once(" list=0x").expect("the list");
    assert_eq!(before, "INFO upscaler: the title's first upscaler dispatch upscaler=\"DLSS\" context_flags=0x3d max_render=1280x720 max_upscale=2560x1440");
    assert_eq!(
        behind.split_once(' ').expect("more").1,
        "color=64x64 format 10 depth=64x64 format 40 motion_vectors=64x64 format 34 exposure=given, no texture of a known layout \
         reactive=64x64 format 61 transparency=not given output=64x64 format 10 jitter=0.25 -0.125 jitter_passed=-0.25 0.125 \
         motion_scale=-1280 720 render=1280x720 upscale=2560x1440 sharpen=1 sharpness=0.75 frame_ms=16.5 pre_exposure=1.5 reset=1 \
         near=10000.0 far=0.10000000149011612 fov=0.875 metres=2.0 flags=0x2"
    );
    for _ in 0..3 {
        made.dispatches(&list, &Given { exposure: std::ptr::null(), ..given });
    }
    assert_eq!(crate::test_log::lines_with(LINE).len(), 1);
}

#[test]
fn a_mask_that_points_nowhere_is_named_and_not_looked_into() {
    let Some(card) = isolated("first_line::a_mask_that_points_nowhere_is_named_and_not_looked_into", &[]) else { return };
    crate::test_log::listen();
    let (list, mut made) = (WaitingList::new(), Made::titles());
    let not_ours = [0u64; 64];
    let given = Given { reactive: std::ptr::without_provenance(0x10), transparency: not_ours.as_ptr().cast(), ..Given::new() };
    assert_eq!(made.dispatches(&list, &given), 0);
    assert_eq!(card.told()[1], Told::Evaluate(1, UpscalerEvalDesc { reset: true, ..evaluated(&given) }), "DLSS runs as without them");
    let lines = crate::test_log::lines_with(LINE);
    let [line] = &lines[..] else { panic!("{lines:?}") };
    assert!(line.contains(" reactive=given, not known to us transparency=given, not known to us output=64x64 format 10 "), "{line}");
}
