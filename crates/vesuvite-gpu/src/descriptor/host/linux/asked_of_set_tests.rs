use vesuvite_gpu_abi::ViewWrite;

use super::super::buffer_views_tests::{placed, view};
use super::super::mock_backend::{heap_handle, leaked_mock, refusal_gate};
use super::*;
use crate::descriptor::cardrec::shared::{show_typed_for_test, shows_typed_for_test};

/// The set is asked in the words the backend was written in: format, first element, bytes and side, of a view and of its 16-bit twin.
#[test]
fn a_typed_view_and_its_twin_are_asked_as_they_were_written() {
    let _gate = refusal_gate();
    let mock = leaked_mock(ViewWrite::Written);
    let _guard = with_test_backend(mock);
    let base = 0x5FA0_0000_0000u64;
    let window = crate::shadow::loose_window_for_test(base, 4 << 20);
    let copy = Arc::as_ptr(&window) as usize;
    mock.buffers_begin_at(window.gpu(base));
    // Format, bytes of an element; a typeless one is made as float.
    for (format, element) in [(10, 8u64), (54, 2), (42, 4), (39, 4)] {
        let typed = placed(false, base + 0x100, 256, view(format, 2, 4, 0, 0));
        assert!(show_typed_for_test(mock, 6, &typed));
        let card = window.gpu(base + 0x100 + 2 * element);
        let is = |card, len, twin| shows_typed_for_test(mock, 6, card, len, &typed, twin);
        assert_eq!([false, true].map(|twin| is(card, 4 * element, twin)), [Some(true); 2], "format {format}");
        assert_eq!([is(card + element, 4 * element, false), is(card, 3 * element, true)], [Some(false); 2], "format {format}");
        let other = placed(false, base + 0x100, 256, view(2, 0, 4, 0, 0));
        assert_eq!(shows_typed_for_test(mock, 6, window.gpu(base + 0x100), 64, &other, false), Some(false), "format {format} is not 2");
    }
    mock.cannot_tell(true);
    let typed = placed(false, base + 0x100, 256, view(42, 0, 4, 0, 0));
    assert_eq!(shows_typed_for_test(mock, 6, window.gpu(base + 0x100), 16, &typed, false), None);
    drop(window);
    assert_eq!(crate::shadow::let_go_idle_for_test(|w| std::ptr::from_ref(w) as usize == copy), 1);
}

#[test]
fn a_view_of_an_image_is_asked_as_it_was_written_and_not_in_the_titles_words() {
    const RGBA8: u32 = 28;
    const SRGB: u32 = 29;
    let _gate = refusal_gate();
    let mock = leaked_mock(ViewWrite::Written);
    let _guard = with_test_backend(mock);
    let image = ImageId::from_parts(0x5EF3, 1);
    let other = ImageId::from_parts(0x5EF4, 1);
    let mut words = [0; 10];
    (words[0], words[1], words[5]) = (SRGB, 4, 1);
    write_event_srv_image_meta(mock, heap_handle(), 3, image, &words).expect("written");
    let mut raw = words;
    raw[0] = RGBA8;
    let reads = |image, words| read_in_set(mock, 3, image, Some(words), &[]);
    assert_eq!([reads(image, &words), reads(other, &words), reads(image, &raw)], [Some(true), Some(false), Some(false)]);
    // Shaders write no sRGB: the backend is given the linear format.
    let desc = |format| ImageUavDesc { format: DxgiFormat(format), dimension: 4, array_size: 1, ..Default::default() };
    let (given, _) = resolve_uav_image(4, image, &mock.image_desc(image), desc(SRGB)).expect("fits");
    assert_eq!(given.format, DxgiFormat(RGBA8));
    assert_eq!(mock.write_uav_image_with_meta(heap_handle(), 4, image, &given, [0; 2]), ViewWrite::Written);
    let writes = |slot, image, format| written_in_set(mock, slot, image, desc(format));
    assert_eq!([writes(4, image, SRGB), writes(4, image, RGBA8), writes(4, other, SRGB), writes(3, image, SRGB)], [Some(true), Some(true), Some(false), Some(false)]);
    mock.cannot_tell(true);
    assert_eq!([reads(image, &words), writes(4, image, SRGB)], [None; 2]);
}

/// Finding 20: a question about a slot of memory whose copy nobody made yet has no answer, and makes none.
#[test]
fn a_question_about_a_typed_view_makes_no_copy() {
    use crate::shadow::{Peeked, peek};
    let _gate = refusal_gate();
    let mock = leaked_mock(ViewWrite::Written);
    let _guard = with_test_backend(mock);
    let base = 0x5FB0_0000_0000u64;
    crate::shadow::register(base as usize, base, 256);
    let typed = placed(false, base, 256, view(10, 0, 4, 0, 0));
    let before = crate::descriptor::stage::seq();
    assert_eq!([false, true].map(|twin| shows_typed_for_test(mock, 6, base, 32, &typed, twin)), [None; 2]);
    assert!(matches!(peek(base, 256), Peeked::Unmade));
    assert!(!crate::descriptor::stage::met_since(before, (base, base + 256)));
    crate::shadow::unregister(base as usize, base);
}
