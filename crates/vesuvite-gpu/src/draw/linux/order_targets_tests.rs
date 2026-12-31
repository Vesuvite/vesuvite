//! What [`Found::reads_any_of`] says of pictures whose memory is or is not known; the draws themselves are in `records::worker_tests::hudless`.

use super::*;

fn image(at: u64) -> Place {
    Place::Image { at, len: 0x1000, shape: [0; 6], part: Images::WHOLE }
}

fn reads(at: u64) -> Found {
    Found { touches: vec![Touch::new(image(at), Via::Read, true, false)], unknown: Vec::new() }
}

#[test]
fn a_bound_picture_of_unknown_memory_is_never_said_to_be_unread() {
    let (color, depth) = (image(0x1_0000), image(0x2_0000));
    let bound = || [Some(color.clone()), Some(depth.clone())].into_iter();
    assert_eq!(reads(0x3_0000).reads_any_of(bound()), Some(false));
    assert_eq!(reads(0x2_0fff).reads_any_of(bound()), Some(true), "a part of it is enough");
    assert_eq!(reads(0x3_0000).reads_any_of([Some(color.clone()), None].into_iter()), None);
    assert_eq!(reads(0x1_0000).reads_any_of([None, Some(color.clone())].into_iter()), Some(true), "what is known to be read is");
    let mut lost = reads(0x3_0000);
    lost.unknown(Unknown { why: Reach::Lost, at: 0, reads_buffers: false, reads_images: true, writes_buffers: false, writes_images: false });
    assert_eq!(lost.reads_any_of(bound()), None);
}
