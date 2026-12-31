use vesuvite_gpu_abi::view_record::{
    ADDRESS_END, Content, LAST_HALF, SLOT_END, START_SHIFT, Unfit, WORD_SLOT, ZEROS, key_of, unpack, unpack_sampler,
};

use vesuvite_gpu_abi::CONSTANT_STRIDE;

use super::*;
use crate::descriptor::{view_of_key, words_for};

const SRV: bool = false;
const UAV: bool = true;
const CARD: u64 = 0x2134_5000;

/// Format, first element, elements, stride, flags of a buffer view.
type Asked = (u32, u64, u32, u32, u32);

fn asked_words(unordered: bool, (format, first, count, stride, flags): Asked) -> [u32; 10] {
    let (low, high) = (first as u32, (first >> 32) as u32);
    if unordered {
        [format, 1, low, high, count, stride, 0, 0, flags, 0]
    } else {
        [format, 1, 0x1688, 0, low, high, count, stride, flags, 0]
    }
}

fn placed_buffer(unordered: bool, at: u64, width: u64, asked: Asked) -> View {
    let mut resource = [0; 14];
    (resource[0], resource[4], resource[5]) = (1, width as u32, (width >> 32) as u32);
    let mut desc = [0; 16];
    desc[..10].copy_from_slice(&asked_words(unordered, asked));
    (desc[10], desc[11]) = (at as u32, (at >> 32) as u32);
    View::Placed(unordered, resource, desc)
}

fn placed_texture(at: u64) -> View {
    let mut resource = [0; 14];
    (resource[0], resource[4], resource[6], resource[7], resource[8]) = (3, 64, 64, 1 << 16 | 1, 28);
    let mut desc = [0; 16];
    (desc[0], desc[1], desc[2], desc[5]) = (28, 4, 0x1688, 1);
    (desc[10], desc[11]) = (at as u32, (at >> 32) as u32);
    View::Placed(false, resource, desc)
}

/// Today's key of `view`, which must name it.
fn key(view: &View) -> u64 {
    let [low, high] = words_for(view.clone());
    let key = u64::from(high) << 32 | u64::from(low);
    assert_eq!(view_of_key(key).as_ref(), Some(view));
    key
}

fn shown(view: &View) -> Shown {
    match shows(view) {
        Shows::Memory(shown) => shown,
        other => panic!("{view:?} shows {other:?}"),
    }
}

/// `view`'s record with its first byte at `card`, read back: address, bytes, stride, slot, and the start inside its descriptor.
fn there_and_back(view: &View, card: u64) -> (u64, u64, u32, u32, u32) {
    let key = key(view);
    let words = Record::memory(shown(view), card, 9, key).words();
    match unpack(words) {
        Ok((Content::Memory { address, size, stride, slot }, read)) if read == key => {
            (address, size, stride, slot, words[WORD_SLOT] >> START_SHIFT)
        }
        other => panic!("{view:?}: {other:?}"),
    }
}

#[test]
fn constants_and_every_shape_of_buffer_view_come_back() {
    assert_eq!(there_and_back(&View::Constant(0x2100_0100, 256), CARD), (CARD, 256, CONSTANT_STRIDE, 9, 0));
    for side in [SRV, UAV] {
        let at = 0x5_0000_0000;
        let view = |asked| placed_buffer(side, at, 4096, asked);
        for (asked, first, size, stride) in [
            ((39, 4, 16, 0, 1), 16, 64, 1),
            ((0, 3, 10, 48, 0), 144, 480, 48),
            ((42, 2, 100, 0, 0), 8, 400, 4),
            ((2, 1, 2, 0, 0), 16, 32, 16),
        ] {
            assert_eq!(shown(&view(asked)), Shown { at: at + first, size, stride }, "{asked:?}");
            assert_eq!(there_and_back(&view(asked), CARD), (CARD, size, stride, 9, 0), "{asked:?}");
        }
        let cut = shown(&view((0, 0, 1000, 48, 0)));
        assert_eq!(cut.size, 85 * 48, "whole elements inside the title's buffer, as today's slot shows");
    }
}

#[test]
fn a_view_off_16_bytes_keeps_its_address_and_says_its_start() {
    for off in [4, 8, 12] {
        assert_eq!(there_and_back(&View::Constant(0x2100_0100 + off, 80), CARD + off), (CARD + off, 80, CONSTANT_STRIDE, 9, off as u32));
        let raw = placed_buffer(SRV, 0x5_0000_0000, 4096, (39, off / 4, 16, 0, 1));
        assert_eq!(there_and_back(&raw, CARD + off), (CARD + off, 64, 1, 9, off as u32));
    }
}

#[test]
fn views_of_resource_objects_show_their_buffer_or_an_image() {
    const RESOURCE: crate::object::Iid =
        crate::object::guid(0x696442be, 0xa72e, 0x4059, [0xbc, 0x79, 0x5b, 0x5c, 0x98, 0x04, 0x0f, 0xad]);
    let at = 0x5_1000_0000u64;
    let object = |at: u64, desc: [u32; 14]| {
        let mut out: This = std::ptr::null();
        let made = crate::resource::create_at_address(std::ptr::null(), at, desc.as_ptr().cast(), 0, std::ptr::null(), &RESOURCE, &mut out);
        assert_eq!(made, crate::object::S_OK);
        out as usize
    };
    let buffer = object(at, [1, 0, 0, 0, 4096, 0, 1, 1 << 16 | 1, 0, 1, 0, 1, 0, 0]);
    let texture = object(at + 0x10_0000, [3, 0, 0, 0, 64, 0, 64, 1 << 16 | 1, 28, 1, 0, 0, 0, 0]);
    let structured = (0, 2, 4, 32, 0);
    let expected = Shown { at: at + 64, size: 128, stride: 32 };
    let views = [
        View::Shader(buffer, Some(asked_words(SRV, structured))),
        View::Unordered(buffer, 0, Some(asked_words(UAV, structured))),
    ];
    for view in &views {
        assert_eq!(shown(view), expected);
        assert_eq!(there_and_back(view, CARD), (CARD, 128, 32, 9, 0));
    }
    for view in [View::Shader(texture, None), View::Unordered(texture, 0, None)] {
        assert_eq!(shows(&view), Shows::Image);
    }
    assert_eq!(shows(&View::Shader(buffer, None)), Shows::Null, "a buffer needs a description");
    crate::object::release(buffer as This);
    crate::object::release(texture as This);
}

#[test]
fn images_and_ray_structures_carry_their_number() {
    let image = placed_texture(0x5_2000_0000);
    assert_eq!(shows(&image), Shows::Image);
    let mut desc = [0; 10];
    (desc[1], desc[4], desc[5]) = (11, 0x4000, 5);
    let structure = View::Shader(0, Some(desc));
    assert_eq!(shows(&structure), Shows::Structure(0x5_0000_4000));
    for view in [image, structure] {
        let key = key(&view);
        for slot in [0, 77] {
            let words = Record::image(Linked::new(131_071, slot), key).words();
            assert_eq!(unpack(words), Ok((Content::Numbered { number: 131_071, slot }, key)));
            assert_eq!(u64::from(words[1]) << 32 | u64::from(words[0]), ZEROS.at, "read as constants it is zeros");
        }
    }
}

#[test]
fn views_of_nothing_are_null_and_read_the_zeros() {
    let mut no_structure = [0; 10];
    no_structure[1] = 11;
    for view in [
        View::Constant(0, 256),
        View::Constant(0x2100_0100, 0),
        View::Shader(0, None),
        View::Shader(0, Some(asked_words(SRV, (42, 0, 1, 0, 0)))),
        View::Shader(0, Some(no_structure)),
        View::Unordered(0, 0, Some(asked_words(UAV, (42, 0, 1, 0, 0)))),
        placed_buffer(SRV, 0x5_0000_0000, 4096, (39, 0, 0, 0, 1)),
        placed_buffer(UAV, 0x5_0000_0000, 4096, (39, 1024, 1, 0, 1)),
    ] {
        assert_eq!(shows(&view), Shows::Null, "{view:?}");
        let key = key(&view);
        let words = Record::null(key).words();
        assert_eq!(unpack(words), Ok((Content::Null, key)));
        assert_eq!(u64::from(words[1]) << 32 | u64::from(words[0]), ZEROS.at);
    }
}

#[test]
fn what_no_record_can_hold_is_counted_and_null_with_its_key() {
    let view = View::Constant(0x2100_0100, 256);
    let (key, fits) = (key(&view), shown(&view));
    for (why, shown, card, slot) in [
        (Unfit::PastAddresses, fits, ADDRESS_END, 9),
        (Unfit::PastAddresses, fits, ADDRESS_END - 128, 9),
        (Unfit::WideStride, Shown { stride: 1 << 19, ..fits }, CARD, 9),
        (Unfit::WideSize, Shown { size: 1 << 32, ..fits }, CARD, 9),
        (Unfit::NoMemory, fits, 0, 9),
        (Unfit::WideSlot, fits, CARD, SLOT_END),
    ] {
        let before = refused(why).get();
        assert_eq!(Record::memory(shown, card, slot, key), Record::null(key), "{why:?}");
        assert!(refused(why).get() > before, "{why:?}");
    }
    let last = Record::memory(fits, ADDRESS_END - 256, 9, key).words();
    assert!(matches!(unpack(last), Ok((Content::Memory { size: 256, .. }, _))), "the last bytes below the limit");
    let named = |name| vesuvite_core::faults::snapshot().iter().any(|e| (e.subsystem, e.name) == ("gpu.cardrec", name) && e.count > 0);
    assert!(named("past_128_gib") && named("wide_stride"));
}

#[test]
fn a_view_of_too_wide_a_stride_is_counted_and_null() {
    let view = |stride| placed_buffer(SRV, 0x5_0000_0000, 1 << 24, (0, 0, 4, stride, 0));
    let count = || refused(Unfit::WideStride).get();
    let before = count();
    assert_eq!(shows(&view(1 << 19)), Shows::Null);
    assert!(count() > before);
    assert_eq!(shown(&view(2048)).stride, 2048, "the widest stride today's slots take");
    assert_eq!(shows(&view(2052)), Shows::Null, "as today's slot");
}

#[test]
fn a_copied_record_gives_tag_and_key_in_one_aligned_load_of_its_last_half() {
    let view = View::Constant(0x2100_0100, 256);
    let key = key(&view);
    let mut table = [Record::null(0); 3];
    table[1] = Record::memory(shown(&view), CARD, 9, key);
    let last_half = |place: &Record| {
        let at = std::ptr::from_ref(place) as usize + 4 * LAST_HALF;
        assert!(at.is_multiple_of(16));
        let [_, _, _, _, last @ ..] = place.words();
        key_of(last)
    };
    table[2] = table[1];
    assert_eq!([last_half(&table[0]), last_half(&table[1]), last_half(&table[2])], [Some(0), Some(key), Some(key)]);
}

#[test]
fn a_freed_place_reads_as_no_view_after_the_titles_link_is_stored() {
    let mut words = Record::null(5).words();
    words[LAST_HALF..].fill(0);
    words[0] = 0x2001_0040;
    let [_, _, _, _, last @ ..] = words;
    assert_eq!(key_of(last), None);
    assert!(unpack(words).is_err());
}

#[test]
fn samplers_have_their_own_form() {
    for view in [View::Sampler([3; 13]), View::ConsoleSampler([4; 27])] {
        assert_eq!(shows(&view), Shows::Sampler);
        let key = key(&view);
        assert_eq!(unpack_sampler(SamplerRecord::new(12, key).words()), Some((12, key)));
    }
}
