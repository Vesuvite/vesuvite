use std::cell::Cell;

use super::super::plain::{Telling, begin, record_clear, record_show};
use super::super::wrote::{Named, Words};
use super::*;

const CARD: Limits = Limits { maintenance5: true, texels: 1 << 27, storage_align: 16, storage_range: u32::MAX as u64 };
const BASE: u64 = 0x2100_0000;
const SIZE: u64 = 1 << 20;
const OWN: u64 = 0xBEEF;

/// 16-bit formats and the unsigned ones a program that moves halves is shown in `slot + 1` (`vesuvite-gpu/src/halves.rs`).
const TWINS: [(u32, u32); 6] = [(10, 12), (14, 12), (34, 36), (38, 36), (54, 57), (59, 57)];
/// Others, which stand in both slots: 16, 12, 8, 4, 2 and 1 bytes an element.
const ALONE: [u32; 11] = [2, 3, 6, 11, 16, 26, 28, 42, 56, 61, 65];

struct Slots {
    shown: SlotMasks,
    wrote: Wrote,
}

fn alive(buffer: vk::Buffer, base: u64, end: u64) -> bool {
    (buffer.as_raw(), base) == (OWN, BASE) && end <= SIZE
}

impl Slots {
    fn new() -> Self {
        Self { shown: SlotMasks::new(16), wrote: Wrote::new(16) }
    }

    /// `slot` as `PlainSet::show` tells it, of views in the buffer [`OWN`].
    fn tell(&self, slot: u32, views: &[(u32, Set0Src)]) {
        begin(&self.shown, &self.wrote, slot);
        let (mut said, mut now) = (Telling::default(), SlotMask::EMPTY);
        for &(binding, src) in views {
            let named = match src {
                Set0Src::Buffer { addr, range, .. } | Set0Src::Texel { addr, range, .. } => Named { buffer: vk::Buffer::from_raw(OWN), offset: addr - BASE, bytes: range },
                _ => Named::NULL,
            };
            said.add(binding, src, named);
            now |= SlotMask::of_view_binding(binding);
        }
        record_show(&self.shown, &self.wrote, slot, said.words(), now);
    }

    fn typed(&self, slot: u32, at: u64, len: u64, format: u32, written: bool) -> Option<bool> {
        self.typed_if(slot, at, len, format, written, alive)
    }

    fn typed_if(&self, slot: u32, at: u64, len: u64, format: u32, written: bool, lives: impl FnOnce(vk::Buffer, u64, u64) -> bool) -> Option<bool> {
        typed_matches(&self.shown, &self.wrote, slot, typed_wanted(at, len, DxgiFormat(format), written, CARD).expect("a view"), lives)
    }

    fn images(&self, slot: u32, image: u64, wanted: Option<ImageWanted>) -> Option<bool> {
        image_matches(&self.shown, &self.wrote, slot, id(image), wanted, on)
    }
}

fn texel(at: u64, len: u64, format: u32) -> Set0Src {
    Set0Src::Texel { view: vk::BufferView::null(), of: None, addr: at, range: len, format: dxgi_to_vk_format(DxgiFormat(format), false) }
}

/// The views `writes.rs` writes for `len` bytes at `at`, which lie on 16 bytes.
fn views(at: u64, len: u64, format: u32, written: bool) -> Vec<(u32, Set0Src)> {
    let raw = Set0Src::Buffer { buffer: vk::Buffer::null(), offset: 0, range: len & !3, avail: len, addr: at };
    let mut all = vec![(BIND_UNIFORM_TEXEL, texel(at, len, format)), (BIND_STORAGE_BUFFER, raw)];
    if written {
        all.insert(0, (BIND_STORAGE_TEXEL, texel(at, len, format)));
    }
    all
}

#[test]
fn every_typed_format_and_its_twin_answer_for_their_own_slot() {
    let every = || TWINS.into_iter().chain(ALONE.map(|format| (format, format)));
    let mut asked = 0;
    for (format, twin) in every() {
        for written in [false, true] {
            let slots = Slots::new();
            let (at, len) = (BASE + 0x100, 240);
            slots.tell(4, &views(at, len, format, written));
            slots.tell(5, &views(at, len, twin, written));
            assert_eq!([slots.typed(4, at, len, format, written), slots.typed(5, at, len, twin, written)], [Some(true); 2], "{format} and {twin}");
            for (slot, own) in [(4, format), (5, twin)] {
                for (other, _) in every().chain(TWINS.map(|(_, twin)| (twin, twin))) {
                    let same = dxgi_to_vk_format(DxgiFormat(other), false) == dxgi_to_vk_format(DxgiFormat(own), false);
                    assert_eq!(slots.typed(slot, at, len, other, written), Some(same), "slot {slot} has {own}, asked for {other}");
                    asked += 1;
                }
                assert_eq!(slots.typed(slot, at, len, own, !written), Some(false), "read and written are not one");
            }
        }
    }
    assert_eq!(asked, 17 * 2 * 2 * 23);
}

#[test]
fn a_typed_view_is_its_address_its_length_and_a_buffer_that_lives() {
    let slots = Slots::new();
    let at = BASE + 0x100;
    slots.tell(4, &views(at, 256, 42, false));
    assert_eq!(slots.typed(4, at, 256, 42, false), Some(true));
    assert_eq!(slots.typed(4, at, 259, 42, false), Some(true), "whole texels only");
    for (at, len) in [(at + 4, 256), (at - 4, 256), (at, 252), (at, 260), (4, 256)] {
        assert_eq!(slots.typed(4, at, len, 42, false), Some(false), "{len} bytes at {at:#x}");
    }
    assert_eq!(slots.typed(5, at, 256, 42, false), Some(false), "another slot");
    assert_eq!(slots.typed_if(4, at, 256, 42, false, |_, _, _| false), Some(false), "the buffer ended");
    // Without the storage buffer beside it, and that one alone.
    slots.tell(4, &[(BIND_UNIFORM_TEXEL, texel(at, 256, 42))]);
    assert_eq!(slots.typed(4, at, 256, 42, false), Some(false));
    slots.tell(4, &views(at, 256, 42, false)[1..]);
    assert_eq!(slots.typed(4, at, 256, 42, false), Some(false));
    // Two bytes have no storage buffer beside them.
    slots.tell(4, &[(BIND_UNIFORM_TEXEL, texel(at, 2, 57))]);
    assert_eq!(slots.typed(4, at, 2, 57, false), Some(true));
    // Two arrays of two views, which no question asks for.
    slots.tell(4, &[(BIND_STORAGE_TEXEL, texel(at, 256, 42)), (BIND_UNIFORM_TEXEL, texel(at, 256, 41)), views(at, 256, 42, true)[2]]);
    assert_eq!([42, 41].map(|format| slots.typed(4, at, 256, format, true)), [Some(false); 2]);
    // What no slot shows.
    for (at, len, format) in [(at, 256, 0), (at, 3, 42), (at, 0, 42), (0, 256, 42)] {
        assert!(typed_wanted(at, len, DxgiFormat(format), false, CARD).is_none(), "{len} bytes at {at:#x} in {format}");
    }
    let small = Limits { texels: 8, ..CARD };
    assert_eq!(typed_wanted(at, 256, DxgiFormat(42), false, small).expect("a view").bytes, 32, "cut at the card's most, as the writer does");
    let format = |maintenance5| typed_wanted(at, 256, DxgiFormat(65), false, Limits { maintenance5, ..CARD }).expect("a view").format;
    assert_eq!([format(true), format(false)], [vk::Format::A8_UNORM_KHR, vk::Format::R8_UNORM]);
}

#[test]
fn a_slot_whose_buffer_nobody_named_has_no_answer() {
    let slots = Slots::new();
    let mut said = Telling::default();
    let at = BASE + 0x104;
    said.add(BIND_UNIFORM_TEXEL, texel(at, 256, 42), Named::NULL);
    record_show(&slots.shown, &slots.wrote, 4, said.words(), SlotMask::UNIFORM_TEXEL | BUFFER);
    assert_eq!(slots.typed(4, at, 256, 42, false), None);
    assert_eq!(slots.typed(4, at, 256, 41, false), Some(false), "the format is known");
}

fn id(raw: u64) -> ImageId {
    ImageId::from_raw(raw).expect("no zero")
}

const COLOUR: ViewOn = ViewOn {
    kind: vk::ImageViewType::TYPE_2D,
    format: vk::Format::R8G8B8A8_UNORM,
    aspect: vk::ImageAspectFlags::COLOR,
    levels: (0, 5),
    layers: (0, 1),
    slices: (0, 0),
    swizzle: [0; 4],
    usage: vk::ImageUsageFlags::SAMPLED,
};
const WRITES: ViewOn = ViewOn { levels: (2, 1), usage: vk::ImageUsageFlags::STORAGE, ..COLOUR };
const BESIDE: ViewOn = ViewOn { levels: (2, 1), ..COLOUR };

/// The views 1 to 3 of an image; any other is none of its, or the image is gone.
fn on(view: vk::ImageView) -> Option<ViewOn> {
    [COLOUR, WRITES, BESIDE].get((view.as_raw() as usize).wrapping_sub(1)).copied()
}

fn image(view: u64, image: Option<u64>) -> Set0Src {
    Set0Src::Image { view: vk::ImageView::from_raw(view), image_id: image.map(id) }
}

#[test]
fn an_image_is_its_id_and_each_of_its_views_by_itself() {
    let slots = Slots::new();
    let read = |sampled| Some(ImageWanted { sampled: Some(sampled), storage: None });
    let written = Some(ImageWanted { sampled: Some(BESIDE), storage: Some(WRITES) });
    slots.tell(4, &[(BIND_SAMPLED_IMAGE, image(1, Some(9)))]);
    assert_eq!(slots.images(4, 9, read(COLOUR)), Some(true));
    let others = [
        ViewOn { format: vk::Format::R8G8B8A8_SRGB, ..COLOUR },
        ViewOn { levels: (1, 4), ..COLOUR },
        ViewOn { levels: (0, 4), ..COLOUR },
        ViewOn { layers: (1, 1), ..COLOUR },
        ViewOn { layers: (0, 6), ..COLOUR },
        ViewOn { kind: vk::ImageViewType::TYPE_2D_ARRAY, ..COLOUR },
        ViewOn { aspect: vk::ImageAspectFlags::STENCIL, ..COLOUR },
        ViewOn { swizzle: [3; 4], ..COLOUR },
        ViewOn { slices: (1, 2), ..COLOUR },
    ];
    for other in others {
        assert_eq!(slots.images(4, 9, read(other)), Some(false), "{other:?}");
    }
    assert_eq!(slots.images(4, 8, read(COLOUR)), Some(false), "another image");
    assert_eq!(slots.images(5, 9, read(COLOUR)), Some(false), "another slot");
    assert_eq!(slots.images(4, 9, written), Some(false), "for reading only");
    assert_eq!(slots.images(4, 9, None), Some(false), "a view the writer refuses, or an image that is gone");
    let gone = |_| None;
    assert_eq!(image_matches(&slots.shown, &slots.wrote, 4, id(9), read(COLOUR), gone), Some(false));

    slots.tell(4, &[(BIND_STORAGE_IMAGE, image(2, Some(9))), (BIND_SAMPLED_IMAGE, image(3, Some(9)))]);
    assert_eq!(slots.images(4, 9, written), Some(true));
    assert_eq!(slots.images(4, 9, read(BESIDE)), Some(false), "it is written too");
    assert_eq!(slots.images(4, 9, Some(ImageWanted { sampled: None, storage: Some(WRITES) })), Some(false));
    // Each of the two wrong alone, the two the wrong way round, and one of them of no image or another one.
    for (storage, sampled) in [(2, 1), (3, 3), (3, 2), (2, 7), (7, 3)] {
        slots.tell(4, &[(BIND_STORAGE_IMAGE, image(storage, Some(9))), (BIND_SAMPLED_IMAGE, image(sampled, Some(9)))]);
        assert_eq!(slots.images(4, 9, written), Some(false), "views {storage} and {sampled}");
    }
    for named in [[None, Some(9)], [Some(9), None], [None, None]] {
        slots.tell(4, &[(BIND_STORAGE_IMAGE, image(2, named[0])), (BIND_SAMPLED_IMAGE, image(3, named[1]))]);
        assert_eq!(slots.images(4, 9, written), None, "nobody said which image: {named:?}");
    }
}

#[test]
fn a_slot_answers_for_the_kind_it_shows_and_for_nothing_once_it_is_null() {
    let slots = Slots::new();
    let at = BASE + 0x100;
    let typed = || slots.typed(4, at, 256, 42, false);
    let read = || slots.images(4, 9, Some(ImageWanted { sampled: Some(COLOUR), storage: None }));
    assert_eq!([typed(), read()], [Some(false); 2], "never written");
    slots.tell(4, &views(at, 256, 42, false));
    assert_eq!([typed(), read()], [Some(true), Some(false)]);
    slots.tell(4, &[(BIND_SAMPLED_IMAGE, image(1, Some(9)))]);
    assert_eq!([typed(), read()], [Some(false), Some(true)]);
    slots.tell(4, &[(BIND_TLAS, Set0Src::null_accel())]);
    assert_eq!([typed(), read()], [Some(false); 2]);
    for show in [&views(at, 256, 42, false)[..], &[(BIND_SAMPLED_IMAGE, image(1, Some(9)))]] {
        slots.tell(4, show);
        begin(&slots.shown, &slots.wrote, 4);
        assert_eq!([typed(), read()], [None; 2], "being nulled");
        record_clear(&slots.shown, &slots.wrote, &[4]);
        assert_eq!([typed(), read()], [Some(false); 2]);
        assert_eq!(slots.wrote.get(4), Named::NULL);
    }
}

#[test]
fn a_write_under_way_or_within_the_look_leaves_no_answer() {
    let slots = Slots::new();
    let at = BASE + 0x100;
    let picture = [(BIND_SAMPLED_IMAGE, image(1, Some(9)))];
    let read = Some(ImageWanted { sampled: Some(COLOUR), storage: None });
    let whole = views(at, 256, 42, false);
    slots.tell(4, &whole);
    begin(&slots.shown, &slots.wrote, 4);
    assert_eq!([slots.typed(4, at, 256, 42, false), slots.typed(4, at, 256, 41, false), slots.images(4, 9, read), slots.images(4, 9, None)], [None; 4]);
    slots.tell(4, &whole);
    assert_eq!(slots.typed(4, at, 256, 42, false), Some(true));
    // The same words again, or others: what was read before says nothing.
    for (then, lives) in [(&whole[..], true), (&whole, false), (&picture, true)] {
        slots.tell(4, &whole);
        let said = slots.typed_if(4, at, 256, 42, false, |_, _, _| {
            slots.tell(4, then);
            lives
        });
        assert_eq!(said, None);
    }
    slots.tell(4, &picture);
    let looks = Cell::new(0);
    let said = image_matches(&slots.shown, &slots.wrote, 4, id(9), read, |view| {
        looks.set(looks.get() + 1);
        slots.tell(4, &picture);
        on(view)
    });
    assert_eq!((said, looks.get()), (None, 1));
    let said = image_matches(&slots.shown, &slots.wrote, 4, id(9), read, |view| {
        slots.tell(5, &whole);
        on(view)
    });
    assert_eq!(said, Some(true), "another slot's write is none of its own");
}

#[test]
fn a_typed_view_after_another_leaves_no_word_of_it() {
    let slots = Slots::new();
    for (at, len, format) in [(BASE, 256, 42), (BASE + 0x40, 64, 10), (BASE + 0x40, 64, 12)] {
        slots.tell(4, &views(at, len, format, false));
        let raw = Words::Buffer(Named { buffer: vk::Buffer::from_raw(OWN), offset: at - BASE, bytes: len });
        assert_eq!(slots.typed(4, at, len, format, false), Some(true));
        // A raw view of the same bytes behind it keeps the format's word, which the mark says is nobody's.
        begin(&slots.shown, &slots.wrote, 4);
        record_show(&slots.shown, &slots.wrote, 4, raw, BUFFER);
        assert_eq!(slots.typed(4, at, len, format, false), Some(false));
    }
}

fn entry(kind: u32, format: u32, vk_format: vk::Format, aspect: vk::ImageAspectFlags, layers: u16) -> VkImageEntry {
    let volume = kind == 4;
    VkImageEntry {
        image: vk::Image::null(),
        alloc: None,
        desc: ResourceDesc { dimension: kind, width: 64, height: 64, depth_or_array_size: layers, mip_levels: 6, format: DxgiFormat(format), ..Default::default() },
        vk_format,
        aspect,
        usage: vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::STORAGE,
        mip_levels: 6,
        array_layers: if volume { 1 } else { layers.into() },
        swapchain_owned: false,
        can_clear: false,
    }
}

#[test]
fn what_a_description_asks_of_an_image_is_counted_out() {
    let colour = entry(3, 28, vk::Format::R8G8B8A8_UNORM, vk::ImageAspectFlags::COLOR, 12);
    let read = |entry: &VkImageEntry, desc: ImageSrvDesc| image_wanted(entry, FinalImage::Read(&desc), true, true).map(|wanted| (wanted.sampled.expect("read"), wanted.storage));
    let base = ImageSrvDesc { format: DxgiFormat(29), dimension: 4, mip_levels: u32::MAX, most_detailed_mip: 2, ..Default::default() };
    let (sampled, storage) = read(&colour, base).expect("a view");
    assert_eq!((sampled.format, sampled.levels, sampled.layers, sampled.usage, storage), (vk::Format::R8G8B8A8_SRGB, (2, 4), (0, 1), vk::ImageUsageFlags::SAMPLED, None));
    let kinds = [(5, 3, u32::MAX, (3, 9)), (5, 3, 2, (3, 2)), (9, 6, 1, (6, 6)), (10, 0, 2, (0, 12)), (10, 6, u32::MAX, (6, 6))];
    for (dimension, first_array_slice, array_size, layers) in kinds {
        assert_eq!(read(&colour, ImageSrvDesc { dimension, first_array_slice, array_size, ..base }).expect("a view").0.layers, layers, "kind {dimension}");
    }
    assert!(read(&colour, ImageSrvDesc { dimension: 1, ..base }).is_none(), "a buffer is no image");
    // Depth and stencil have one format and differ in the aspect.
    let both = vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL;
    let depth = entry(3, 19, vk::Format::D32_SFLOAT_S8_UINT, both, 1);
    let aspect = |format, plane_slice| read(&depth, ImageSrvDesc { format: DxgiFormat(format), plane_slice, ..base }).map(|(view, _)| (view.format, view.aspect));
    assert_eq!(aspect(21, 0), Some((vk::Format::D32_SFLOAT_S8_UINT, vk::ImageAspectFlags::DEPTH)));
    assert_eq!(aspect(22, 1), Some((vk::Format::D32_SFLOAT_S8_UINT, vk::ImageAspectFlags::STENCIL)));

    let written = |entry: &VkImageEntry, desc: ImageUavDesc, sliced| image_wanted(entry, FinalImage::Written(&desc), true, sliced);
    let base = ImageUavDesc { format: DxgiFormat(28), dimension: 5, mip_slice: 3, first_array_slice: 2, array_size: 4, ..Default::default() };
    let ImageWanted { sampled, storage } = written(&colour, base, true).expect("a view");
    let storage = storage.expect("written");
    assert_eq!((storage.levels, storage.layers, storage.slices, storage.usage), ((3, 1), (2, 4), (0, 0), vk::ImageUsageFlags::STORAGE));
    assert_eq!(sampled, Some(ViewOn { usage: vk::ImageUsageFlags::SAMPLED, ..storage }));
    let only_written = VkImageEntry { usage: vk::ImageUsageFlags::STORAGE, ..colour };
    assert_eq!(written(&only_written, base, true), Some(ImageWanted { sampled: None, storage: Some(storage) }));
    // A volume of 64 slices, 32 at level 1: some of them are written, all are read.
    let volume = entry(4, 28, vk::Format::R8G8B8A8_UNORM, vk::ImageAspectFlags::COLOR, 64);
    let some = ImageUavDesc { dimension: 8, mip_slice: 1, first_array_slice: 4, array_size: 8, ..base };
    let ImageWanted { sampled, storage } = written(&volume, some, true).expect("a view");
    assert_eq!([sampled, storage].map(|view| view.map(|view| (view.layers, view.slices))), [Some(((0, 1), (0, 0))), Some(((0, 1), (4, 8)))]);
    assert!(written(&volume, some, false).is_none(), "the card has no such views");
    assert!(written(&volume, ImageUavDesc { first_array_slice: 32, ..some }, true).is_none(), "past the last slice");
}
