use vesuvite_gpu_abi::ViewWrite;

use super::mock_backend::{MockImageViewBackend, heap_handle, leaked_mock, refusal_gate};
use super::*;

const REFUSALS: [(BufferViewRefusal, &str, bool); 9] = [
    (BufferViewRefusal::Empty, "empty", true),
    (BufferViewRefusal::PastTitleBuffer, "past_title_buffer", true),
    (BufferViewRefusal::PastCopy, "past_copy", false),
    (BufferViewRefusal::RawShape, "raw_shape", false),
    (BufferViewRefusal::Stride, "stride", false),
    (BufferViewRefusal::TypedFormat, "typed_format", false),
    (BufferViewRefusal::Misaligned, "misaligned", false),
    (BufferViewRefusal::NotWritable, "not_writable", false),
    (BufferViewRefusal::NoCopy, "no_copy", true),
];

#[test]
fn each_refusal_counts_its_own_srv_or_uav_counter_and_never_refused_views() {
    let _gate = refusal_gate();
    for uav in [false, true] {
        let (side, counters) = if uav { ("uav", &UAV_REFUSED) } else { ("srv", &SRV_REFUSED) };
        for (at, &(why, name, _)) in REFUSALS.iter().enumerate() {
            assert_eq!(why as usize, at, "{name} indexes its own counter");
            let before: Vec<u64> = counters.iter().map(FaultCounter::get).collect();
            let refused_before = REFUSED_VIEWS.get();
            assert!(refuse(uav, why, None).is_none());
            for (i, counter) in counters.iter().enumerate() {
                let want = before[i] + u64::from(i == at);
                assert_eq!(counter.get(), want, "{side} {name}: counter {i}");
            }
            assert_eq!(REFUSED_VIEWS.get(), refused_before, "{side} {name} is the layer's, not the backend's");
            assert_eq!((counters[at].subsystem(), counters[at].name().to_owned()), ("gpu.desc", format!("{side}_view_{name}")));
        }
    }
}

#[test]
fn empty_and_past_title_views_are_counts_not_faults() {
    use vesuvite_core::faults::FaultKind;
    for counters in [&SRV_REFUSED, &UAV_REFUSED] {
        for (&(why, name, legal), counter) in REFUSALS.iter().zip(counters.iter()) {
            assert_eq!(why.is_legal(), legal, "{name}");
            let kind = if legal { FaultKind::Count } else { FaultKind::Fault };
            assert_eq!(counter.kind(), kind, "{name}");
        }
    }
    let _gate = refusal_gate();
    assert_eq!(on_copy(raw(0, 0), 0, 64, 64), Err(BufferViewRefusal::Empty));
    assert_eq!(on_copy(raw(16, 4), 0, 64, 64), Err(BufferViewRefusal::PastTitleBuffer));
    assert_eq!(on_copy(raw(0, 0), 0, 0, 64), Err(BufferViewRefusal::Empty), "empty is judged before the title's room");
}

const RAW: u32 = 1;

pub(super) fn view(format: u32, first: u64, count: u32, stride: u32, flags: u32) -> BufferView {
    BufferView { format, first, count, stride, flags }
}

fn raw(first: u64, count: u32) -> BufferView {
    view(39, first, count, 0, RAW)
}

fn on_grid(
    asked: BufferView,
    offset: u64,
    title: u64,
    copy: u64,
    grid: impl FnOnce(u64) -> Option<(u64, u64)>,
) -> Result<(BufferView, u32), BufferViewRefusal> {
    title_view_range(asked, title).and_then(|range| host_view(asked, range, offset, copy, grid))
}

fn on_copy(asked: BufferView, offset: u64, title: u64, copy: u64) -> Result<(BufferView, u32), BufferViewRefusal> {
    on_grid(asked, offset, title, copy, |_| None)
}

fn srv_words(asked: BufferView) -> [u32; 10] {
    let mut words = [0u32; 10];
    words[0] = asked.format;
    words[1] = 1;
    words[4] = asked.first as u32;
    words[5] = (asked.first >> 32) as u32;
    words[6] = asked.count;
    words[7] = asked.stride;
    words[8] = asked.flags;
    words
}

#[test]
fn a_view_past_our_copy_inside_the_title_buffer_is_a_fault() {
    let _gate = refusal_gate();
    assert_eq!(on_copy(raw(0, 16), 0, 256, 32), Err(BufferViewRefusal::PastCopy));
    assert!(!BufferViewRefusal::PastCopy.is_legal());
    assert_eq!(on_copy(raw(0, 16), 0, 256, 256), Ok((raw(0, 16), 0)));
    assert_eq!(on_copy(raw(!3, 16), 0, u64::MAX, u64::MAX), Err(BufferViewRefusal::PastTitleBuffer));
}

#[test]
fn a_view_running_past_the_title_buffer_is_clamped_and_counted() {
    let _gate = refusal_gate();
    let before = BUFFER_VIEW_CLAMPED.get();
    assert_eq!(on_copy(raw(4, 100), 0, 64, 64), Ok((raw(4, 12), 0)));
    assert_eq!(BUFFER_VIEW_CLAMPED.get(), before + 1);
    assert_eq!(on_copy(raw(4, 12), 0, 64, 64), Ok((raw(4, 12), 0)));
    assert_eq!(BUFFER_VIEW_CLAMPED.get(), before + 1, "a view that fits is not clamped");
    assert_eq!(on_copy(view(0, 0, 100, 16, 0), 0, 64, 64), Ok((raw(0, 16), 0)), "structured elements clamp too");
    assert_eq!(BUFFER_VIEW_CLAMPED.get(), before + 2);
    assert_eq!(on_copy(raw(4, u32::MAX), 0, 64, 64), Ok((raw(4, 12), 0)));
    assert_eq!(BUFFER_VIEW_CLAMPED.get(), before + 3);
}

#[test]
fn raw_stride_typed_shapes_are_refused_in_order() {
    let _gate = refusal_gate();
    let shape = |format, count, stride, flags| on_copy(view(format, 0, count, stride, flags), 0, 4096, 4096).map(|_| ());
    assert_eq!(shape(41, 4, 0, RAW), Err(BufferViewRefusal::RawShape));
    assert_eq!(shape(39, 4, 16, RAW), Err(BufferViewRefusal::RawShape));
    assert_eq!(shape(41, 4, 16, 0), Err(BufferViewRefusal::Stride));
    assert_eq!(shape(0, 4, 2052, 0), Err(BufferViewRefusal::Stride));
    assert_eq!(shape(0, 4, 6, 0), Err(BufferViewRefusal::Stride));
    assert_eq!(shape(0, 4, 0, 0), Err(BufferViewRefusal::TypedFormat));
    assert_eq!(shape(39, 4, 0, 0), Err(BufferViewRefusal::TypedFormat), "typeless has no typed view");
    assert_eq!(shape(0xffff, 4, 0, 0), Err(BufferViewRefusal::TypedFormat));
    assert_eq!(shape(0xffff, 0, 0, 0), Err(BufferViewRefusal::TypedFormat), "shape before empty");
    assert_eq!(on_copy(view(41, 0, 4, 0, 0), 0, 4096, 4096), Ok((view(41, 0, 4, 0, 0), 0)));
    assert_eq!(on_copy(raw(0, 4), 0, 4096, 4096), Ok((raw(0, 4), 0)));
    assert_eq!(on_copy(view(0, 0, 4, 16, 0), 0, 4096, 4096), Ok((raw(0, 16), 0)));
}

#[test]
fn a_title_raw_first_is_a_dword_index_and_only_the_lowered_first_is_on_16_bytes() {
    let _gate = refusal_gate();
    assert_eq!(on_copy(raw(1, 4), 0, 4096, 4096), Ok((raw(0, 5), 4)));
    let gridded = on_grid(raw(0, 4), 2, 4096, 4096, |element| (element == 4).then_some((8, 4096)));
    assert_eq!(gridded, Err(BufferViewRefusal::RawShape), "a grid start of 2 dwords is no host raw first");
    assert_eq!(on_copy(raw(0, 4), 2, 4096, 4096), Err(BufferViewRefusal::Misaligned), "off its grid with no grid buffer");
}

#[test]
fn a_twenty_byte_raw_buffer_has_no_view_at_dword_5_not_even_its_alignment_prefix() {
    let _gate = refusal_gate();
    for offset in [0, 4, 8, 12, 0x104] {
        assert_eq!(on_copy(raw(5, 1), offset, 20, 0x1_0000), Err(BufferViewRefusal::PastTitleBuffer), "offset {offset:#x}");
    }
    let before = BUFFER_VIEW_CLAMPED.get();
    assert_eq!(on_copy(raw(4, 2), 4, 20, 0x1_0000), Ok((raw(4, 2), 4)), "dword 4 alone, ending on the buffer's 20th byte");
    assert_eq!(BUFFER_VIEW_CLAMPED.get(), before + 1);
}

#[test]
fn a_structured_view_keeps_whole_elements_never_a_trailing_partial_one() {
    let _gate = refusal_gate();
    let before = BUFFER_VIEW_CLAMPED.get();
    assert_eq!(on_copy(view(0, 0, 2, 12, 0), 0, 20, 0x1_0000), Ok((raw(0, 3), 0)), "12 bytes, not the 8 after them");
    assert_eq!(BUFFER_VIEW_CLAMPED.get(), before + 1);
    assert_eq!(on_copy(view(0, 1, 1, 12, 0), 0, 20, 0x1_0000), Err(BufferViewRefusal::PastTitleBuffer));
    assert_eq!(on_copy(view(6, 0, 2, 0, 0), 0, 20, 0x1_0000), Ok((view(6, 0, 1, 0, 0), 0)), "typed 12-byte elements too");
    assert_eq!(on_copy(view(6, 1, 1, 0, 0), 0, 20, 0x1_0000), Err(BufferViewRefusal::PastTitleBuffer));
}

#[test]
fn a_copy_larger_than_the_title_buffer_never_shows_its_bytes_past_that_buffer() {
    let _gate = refusal_gate();
    for offset in [0, 0x100] {
        assert_eq!(on_copy(raw(16, 1), offset, 64, 0x1_0000), Err(BufferViewRefusal::PastTitleBuffer));
        assert_eq!(on_copy(view(41, 16, 1, 0, 0), offset, 64, 0x1_0000), Err(BufferViewRefusal::PastTitleBuffer));
        assert_eq!(on_copy(view(0, 4, 1, 16, 0), offset, 64, 0x1_0000), Err(BufferViewRefusal::PastTitleBuffer));
    }
    assert_eq!(on_copy(raw(12, 8), 0x100, 64, 0x1_0000), Ok((raw(0x4c, 4), 0)), "clamped at the title buffer's end");
    assert_eq!(on_copy(view(41, 12, 8, 0, 0), 0x100, 64, 0x1_0000), Ok((view(41, 0x4c, 4, 0, 0), 0)));
}

#[test]
fn a_first_element_past_u64_after_lowering_is_past_the_copy_not_wrapped() {
    let _gate = refusal_gate();
    let r8 = |first| view(62, first, 1, 0, 0);
    assert_eq!(on_copy(r8(u64::MAX), 16, u64::MAX, u64::MAX), Err(BufferViewRefusal::PastTitleBuffer));
    assert_eq!(on_copy(r8(u64::MAX - 1), 16, u64::MAX, u64::MAX), Err(BufferViewRefusal::PastCopy));
    let structured = view(0, u64::MAX / 16 - 1, 1, 16, 0);
    assert_eq!(on_copy(structured, 64, u64::MAX, u64::MAX), Err(BufferViewRefusal::PastCopy));
    let typed = view(6, u64::MAX / 12 - 1, 1, 0, 0);
    assert_eq!(on_grid(typed, 4, u64::MAX, u64::MAX, |_| Some((u64::MAX - 3, u64::MAX))), Err(BufferViewRefusal::PastCopy));
}

#[test]
fn a_view_on_an_element_grid_is_bounded_by_the_copy_in_that_buffer() {
    let _gate = refusal_gate();
    let grid = |element| (element == 12).then_some((12, 36));
    assert_eq!(on_grid(view(6, 0, 2, 0, 0), 4, 4096, 4096, grid), Ok((view(6, 1, 2, 0, 0), 12)));
    assert_eq!(on_grid(view(6, 0, 3, 0, 0), 4, 4096, 4096, grid), Err(BufferViewRefusal::PastCopy));
}

fn uav_words(asked: BufferView) -> [u32; 10] {
    let mut words = [0u32; 10];
    words[0] = asked.format;
    words[1] = 1;
    words[2] = asked.first as u32;
    words[3] = (asked.first >> 32) as u32;
    words[4] = asked.count;
    words[5] = asked.stride;
    words[8] = asked.flags;
    words
}

pub(super) fn placed(unordered: bool, address: u64, title: u64, asked: BufferView) -> View {
    let mut resource = [0u32; 14];
    resource[0] = 1;
    resource[4] = title as u32;
    resource[5] = (title >> 32) as u32;
    let mut desc = [0u32; 16];
    desc[..10].copy_from_slice(&if unordered { uav_words(asked) } else { srv_words(asked) });
    desc[10] = address as u32;
    desc[11] = (address >> 32) as u32;
    View::Placed(unordered, resource, desc)
}

fn written(mock: &MockImageViewBackend) -> Option<BufferSrvDesc> {
    mock.srv_buffer.lock().unwrap_or_else(|e| e.into_inner()).take()
}

#[test]
fn a_shader_view_is_bounded_by_the_title_buffer_not_the_copy() {
    let mock = leaked_mock(ViewWrite::Written);
    let _guard = with_test_backend(mock);
    let _gate = refusal_gate();
    let heap = heap_handle();
    let base = 0x5C00_0000_0000u64;
    let copy = crate::shadow::window_for_test(base, 0x1_0000);
    let address = base + 0x100;
    let past = &SRV_REFUSED[BufferViewRefusal::PastTitleBuffer as usize];
    let fitted = BufferSrvDesc {
        format: DxgiFormat(39),
        first_element: 0x40,
        num_elements: 5,
        structure_byte_stride: 0,
        flags: 1,
        byte_offset: 0,
    };
    let before = past.get();
    let srv_on = |asked| titled(false, address, 20, &srv_words(asked)).and_then(|v| v.make_on(&copy, heap, 0));
    assert!(srv_on(raw(5, 1)).is_none());
    assert_eq!(past.get(), before + 1);
    assert_eq!(written(mock), None, "nothing past the title's buffer reaches the host");
    let made = srv_on(raw(0, 100));
    assert_eq!(made.map(|(_, shift)| shift), Some(0));
    assert_eq!(written(mock), Some(fitted), "the 20 bytes, not 400 of the copy");
}

#[test]
fn the_title_range_is_judged_once_without_counting_and_never_overflows() {
    let _gate = refusal_gate();
    let before = BUFFER_VIEW_CLAMPED.get();
    let range = |asked, title| title_view_range(asked, title).map(|r| r.bytes());
    assert_eq!(range(raw(0, 100), 20), Ok((0, 20)));
    assert_eq!(range(view(0, 0, 100, 12, 0), 20), Ok((0, 12)));
    assert_eq!(range(raw(4, 2), 20), Ok((16, 4)));
    assert_eq!(range(raw(5, 1), 20), Err(BufferViewRefusal::PastTitleBuffer));
    assert_eq!(range(raw(u64::MAX, 1), 20), Err(BufferViewRefusal::PastTitleBuffer));
    assert_eq!(range(raw(u64::MAX, 1), u64::MAX), Err(BufferViewRefusal::PastTitleBuffer));
    let last = u64::MAX / 4 - 1;
    assert_eq!(range(raw(last, u32::MAX), u64::MAX), Ok((last * 4, 4)), "the last whole element of a 2^64 buffer");
    assert_eq!(range(raw(0, 0), 20), Err(BufferViewRefusal::Empty));
    assert_eq!(range(view(41, 0, 1, 0, RAW), 20), Err(BufferViewRefusal::RawShape));
    assert_eq!(range(view(0, 0, 1, 6, 0), 20), Err(BufferViewRefusal::Stride));
    assert_eq!(range(view(39, 0, 1, 0, 0), 20), Err(BufferViewRefusal::TypedFormat));
    assert_eq!(BUFFER_VIEW_CLAMPED.get(), before, "only making counts a clamp");
}

#[test]
fn the_copy_is_looked_up_for_the_same_clamped_title_range_making_shows() {
    let _gate = refusal_gate();
    let base = 0x5E00_0000_0000u64;
    let window = crate::shadow::loose_window_for_test(base, 4 << 20);
    let copy = Arc::as_ptr(&window) as usize;
    let address = base + 0x100;
    let clamped_before = BUFFER_VIEW_CLAMPED.get();
    for unordered in [false, true] {
        let side = if unordered { "uav" } else { "srv" };
        let resolved = |asked| {
            let v = placed(unordered, address, 20, asked);
            let range = buffer_range(&v);
            let copied = buffer_copy_by(&v).map(|((shadow, at, len), (at_base, width))| {
                assert_eq!(Arc::as_ptr(&shadow) as usize, copy, "{side}: the shared window");
                assert_eq!((at_base, width), (address, 20), "{side}: the title buffer's base and width");
                (at, len)
            });
            assert_eq!(range, copied, "{side}: the copy is asked for the range the view shows");
            range
        };
        assert_eq!(resolved(raw(0, 100)), Some((address, 20)), "{side}: 20 bytes, not 400 of the window");
        assert_eq!(resolved(view(0, 0, 100, 12, 0)), Some((address, 12)), "{side}: one whole 12-byte element");
        assert_eq!(resolved(raw(4, 2)), Some((address + 16, 4)), "{side}");
        assert_eq!(resolved(raw(5, 1)), None, "{side}: past the title buffer");
        assert_eq!(resolved(raw(u64::MAX, 1)), None, "{side}: a u64::MAX first element");
        assert_eq!(resolved(view(0, u64::MAX, 1, 12, 0)), None, "{side}");
        assert_eq!(resolved(raw(0, 0)), None, "{side}: empty");
        assert_eq!(resolved(view(41, 0, 1, 0, RAW)), None, "{side}: raw shape");
        assert_eq!(resolved(view(0, 0, 1, 6, 0)), None, "{side}: stride");
        assert_eq!(resolved(view(0xffff, 0, 1, 0, 0)), None, "{side}: typed format");
    }
    assert_eq!(BUFFER_VIEW_CLAMPED.get(), clamped_before, "resolution counts nothing");
    drop(window);
    assert_eq!(crate::shadow::let_go_idle_for_test(|w| std::ptr::from_ref(w) as usize == copy), 1);
}

#[test]
fn a_title_range_ending_past_u64_resolves_to_nothing() {
    for unordered in [false, true] {
        for (address, title, asked) in [
            (u64::MAX - 3, 20, raw(1, 1)),
            (u64::MAX - 8, 20, raw(0, 4)),
            (0x10_0000, u64::MAX, raw(u64::MAX / 4 - 1, 1)),
        ] {
            let v = placed(unordered, address, title, asked);
            assert_eq!(buffer_range(&v), None, "{address:#x}+{title:#x} {asked:?}");
            assert!(buffer_copy_watched(&v).is_none());
        }
    }
}

/// Which refusals `make` counts on side `uav`, once per count; none of them is ever the backend's total.
fn refused_by<T>(uav: bool, make: impl FnOnce() -> Option<T>) -> Vec<BufferViewRefusal> {
    let counters = if uav { &UAV_REFUSED } else { &SRV_REFUSED };
    let before: Vec<u64> = counters.iter().map(FaultCounter::get).collect();
    let refused_before = REFUSED_VIEWS.get();
    assert!(make().is_none(), "a refused view makes nothing");
    assert_eq!(REFUSED_VIEWS.get(), refused_before, "the layer's refusals never count the backend's total");
    let mut seen = Vec::new();
    for ((&(why, _, _), counter), was) in REFUSALS.iter().zip(counters.iter()).zip(before) {
        seen.extend(std::iter::repeat_n(why, (counter.get() - was) as usize));
    }
    seen
}

/// An address no copy holds.
const NO_COPY_AT: u64 = 0x5F20_0000_0000;

fn title_refusals() -> [(BufferView, BufferViewRefusal); 5] {
    [
        (raw(0, 0), BufferViewRefusal::Empty),
        (raw(5, 1), BufferViewRefusal::PastTitleBuffer),
        (view(41, 0, 1, 0, RAW), BufferViewRefusal::RawShape),
        (view(0, 0, 1, 6, 0), BufferViewRefusal::Stride),
        (view(u32::MAX, 0, 1, 0, 0), BufferViewRefusal::TypedFormat),
    ]
}

fn side_words(uav: bool, asked: BufferView) -> [u32; 10] {
    if uav { uav_words(asked) } else { srv_words(asked) }
}

#[test]
fn a_maximum_format_is_refused_as_a_typed_format_without_overflowing() {
    let _gate = refusal_gate();
    let max = view(u32::MAX, 0, 1, 0, 0);
    assert_eq!(view_element(u32::MAX, 0, false), Err(BufferViewRefusal::TypedFormat));
    assert_eq!(title_view_range(max, 4096), Err(BufferViewRefusal::TypedFormat));
    assert_eq!(on_copy(max, 0, 4096, 4096), Err(BufferViewRefusal::TypedFormat));
    assert_eq!(shader_view(&srv_words(max)), max, "nor is it read as a typeless float");
    for unordered in [false, true] {
        let v = placed(unordered, NO_COPY_AT, 4096, max);
        assert_eq!(buffer_range(&v), None, "unordered {unordered}");
        assert!(buffer_copy_watched(&v).is_none(), "unordered {unordered}");
    }
}

#[test]
fn the_title_range_is_refused_before_the_copy_is_looked_up() {
    let _gate = refusal_gate();
    let heap = heap_handle();
    for uav in [false, true] {
        let make = |asked| buffer_view(uav, NO_COPY_AT, 20, &side_words(uav, asked), heap, 0);
        for (asked, why) in title_refusals() {
            assert_eq!(refused_by(uav, || make(asked)), [why], "uav {uav}: {asked:?}");
        }
        assert_eq!(refused_by(uav, || make(raw(0, 1))), [BufferViewRefusal::NoCopy], "uav {uav}");
        let past_u64 = || buffer_view(uav, u64::MAX - 3, 20, &side_words(uav, raw(1, 1)), heap, 0);
        assert_eq!(refused_by(uav, past_u64), [BufferViewRefusal::PastTitleBuffer], "uav {uav}: ends past u64");
    }
}

#[test]
fn an_unordered_view_refused_by_its_title_range_is_never_counted_not_writable() {
    let _gate = refusal_gate();
    let heap = heap_handle();
    let base = 0x5F30_0000_0000u64;
    let copy = crate::shadow::window_for_test(base, 0x1_0000);
    let make = |asked| titled(true, base, 20, &uav_words(asked)).and_then(|v| v.make_on(&copy, heap, 1));
    for (asked, why) in title_refusals() {
        assert_eq!(refused_by(true, || make(asked)), [why], "{asked:?}");
    }
    assert_eq!(refused_by(true, || make(raw(0, 1))), [BufferViewRefusal::NotWritable], "a test copy has no host buffer shaders can write");
}

#[test]
fn a_buffer_view_hands_its_shift_and_stride_to_the_backend_with_the_write() {
    let _gate = refusal_gate();
    let mock = leaked_mock(ViewWrite::Written);
    let _guard = with_test_backend(mock);
    let base = 0x5F90_0000_0000u64;
    let window = crate::shadow::loose_window_for_test(base, 4 << 20);
    let copy = Arc::as_ptr(&window) as usize;
    let cases = [
        ("structured", base + 4, 256, view(0, 0, 4, 32, 0), [4, 32]),
        ("raw", base + 8, 64, raw(0, 4), [8, 1]),
        ("typed", base + 16, 128, view(2, 0, 4, 0, 0), [0, 16]),
    ];
    for (slot, (name, at, title, asked, words)) in (1..).zip(cases) {
        let made = make_meta(&placed(false, at, title, asked), heap_handle(), slot).unwrap_or_else(|| panic!("{name}"));
        assert_eq!(made.meta, SlotMeta::Buffer { shift: words[0], stride: words[1], atomic: true }, "{name}");
        assert_eq!(mock.take_srv_buffer_meta(), [(slot, words)], "{name}");
    }
    drop(window);
    assert_eq!(crate::shadow::let_go_idle_for_test(|w| std::ptr::from_ref(w) as usize == copy), 1);
}
