//! Every buffer view's bytes, stride and number of records against the `V#` the console would have for it.
//! Beside the encoder's words stand numbers written by hand, so that a fault in both is seen too.

use vesuvite_gpu_abi::view_record::{Content, START_SHIFT, WORD_SLOT, unpack};
use vesuvite_gpu_abi::vsharp::{BufferKind, FIRST_IMAGE_ONLY, VsharpFormat, XYZW, encode_vsharp, vsharp_records, vsharp_stride};

use super::*;

const CARD: u64 = 0x2134_5000;
const KEY: u64 = 0x1234_5678;
const BASE: u64 = 0x5_3000_0000;
/// Stands for the number of any format a `V#` can hold; the numbers themselves are held in `pm4_oracle/formats.rs`.
const SOME_BUFFER_FORMAT: u32 = 20;

/// The fields of a buffer view as the title writes them.
#[derive(Clone, Copy, Debug)]
struct Asked {
    format: u32,
    first: u64,
    count: u32,
    stride: u32,
    flags: u32,
}

const fn raw(first: u64, count: u32) -> Asked {
    Asked { format: 39, first, count, stride: 0, flags: 1 }
}

const fn structured(first: u64, count: u32, stride: u32) -> Asked {
    Asked { format: 0, first, count, stride, flags: 0 }
}

const fn typed(format: u32, first: u64, count: u32) -> Asked {
    Asked { format, first, count, stride: 0, flags: 0 }
}

impl Asked {
    fn words(self, unordered: bool) -> [u32; 10] {
        let Self { format, first, count, stride, flags } = self;
        let (low, high) = (first as u32, (first >> 32) as u32);
        if unordered {
            [format, 1, low, high, count, stride, 0, 0, flags, 0]
        } else {
            [format, 1, 0x1688, 0, low, high, count, stride, flags, 0]
        }
    }
}

/// A title buffer, as an object and as a description at an address.
struct Buffer {
    object: usize,
    at: u64,
    width: u64,
}

impl Buffer {
    fn new(at: u64, width: u64) -> Self {
        const RESOURCE: crate::object::Iid =
            crate::object::guid(0x696442be, 0xa72e, 0x4059, [0xbc, 0x79, 0x5b, 0x5c, 0x98, 0x04, 0x0f, 0xad]);
        let desc: [u32; 14] = [1, 0, 0, 0, width as u32, (width >> 32) as u32, 1, 1 << 16 | 1, 0, 1, 0, 1, 0, 0];
        let mut out: This = std::ptr::null();
        let made = crate::resource::create_at_address(std::ptr::null(), at, desc.as_ptr().cast(), 0, std::ptr::null(), &RESOURCE, &mut out);
        assert_eq!(made, crate::object::S_OK);
        Self { object: out as usize, at, width }
    }

    /// `asked` by the buffer's object and by its place, on one side.
    fn side(&self, unordered: bool, asked: Asked) -> [View; 2] {
        let words = asked.words(unordered);
        let mut resource = [0; 14];
        (resource[0], resource[4], resource[5]) = (1, self.width as u32, (self.width >> 32) as u32);
        let mut desc = [0; 16];
        desc[..10].copy_from_slice(&words);
        (desc[10], desc[11]) = (self.at as u32, (self.at >> 32) as u32);
        let object = if unordered { View::Unordered(self.object, 0, Some(words)) } else { View::Shader(self.object, Some(words)) };
        [object, View::Placed(unordered, resource, desc)]
    }

    /// `asked` in all four forms.
    fn views(&self, asked: Asked) -> [View; 4] {
        let ([a, b], [c, d]) = (self.side(false, asked), self.side(true, asked));
        [a, b, c, d]
    }
}

impl Drop for Buffer {
    fn drop(&mut self) {
        crate::object::release(self.object as This);
    }
}

/// What a view must say, written by hand. `records` is the console's `NUM_RECORDS`.
#[derive(Clone, Copy, Debug)]
struct Want {
    at: u64,
    size: u64,
    stride: u32,
    records: u32,
}

/// `view` says `want`, its record gives that back, and the console's `V#` over the same bytes has the same stride and records.
fn agrees(view: &View, kind: BufferKind, want: Want) {
    let Want { at, size, stride, records } = want;
    let Shows::Memory(shown) = shows(view) else { panic!("{view:?} shows no memory") };
    assert_eq!(shown, Shown { at, size, stride }, "{view:?}");
    let card = CARD + at % 16;
    let words = Record::memory(shown, card, 9, KEY).words();
    let Ok((Content::Memory { address, size: held, stride: step, slot: 9 }, KEY)) = unpack(words) else {
        panic!("{view:?}: {words:x?}");
    };
    assert_eq!((held, step), (size, stride), "{view:?}: bytes and stride of its record");
    assert_eq!((address, u64::from(words[WORD_SLOT] >> START_SHIFT)), (card, at % 16), "{view:?}");
    let format = (kind == BufferKind::Typed).then_some(VsharpFormat { hw: SOME_BUFFER_FORMAT, dst_sel: XYZW, bytes: stride, block: 1 });
    let console = encode_vsharp(held, step, format, kind).unwrap_or_else(|why| panic!("{view:?}: {why}"));
    assert_eq!(vsharp_stride(console), if kind == BufferKind::Raw { 0 } else { step }, "{view:?}");
    // As `draw/linux/records/late.rs` counts a view's records from its record.
    assert_eq!(vsharp_records(console), held as u32 / step.max(1), "{view:?}");
    assert_eq!(vsharp_records(console), records, "{view:?}");
}

#[test]
fn constants_are_whole_rows_of_16_bytes_and_at_most_64_kib() {
    for (asked, size, records) in [
        (16, 16, 1),
        (80, 80, 5),
        (256, 256, 16),
        (65_536, 65_536, 4096),
        (1, 16, 1),
        (4, 16, 1),
        (20, 32, 2),
        (255, 256, 16),
        (65_535, 65_536, 4096),
        (65_537, 65_536, 4096),
        (1 << 20, 65_536, 4096),
        (u32::MAX, 65_536, 4096),
    ] {
        for off in [0, 4, 8, 12] {
            let at = 0x2100_0100 + off;
            agrees(&View::Constant(at, asked), BufferKind::Cbv, Want { at, size, stride: 16, records });
        }
    }
}

#[test]
fn raw_views_count_bytes_and_end_with_their_buffer() {
    let whole = Buffer::new(BASE, 4096);
    let odd = Buffer::new(BASE + 0x1_0000, 4099);
    for (buffer, asked, offset, size) in [
        (&whole, raw(0, 1024), 0, 4096),
        (&whole, raw(4, 16), 16, 64),
        (&whole, raw(1, 16), 4, 64),
        (&whole, raw(2, 1), 8, 4),
        (&whole, raw(3, 7), 12, 28),
        (&whole, raw(0, u32::MAX), 0, 4096),
        (&whole, raw(1020, 1000), 4080, 16),
        (&whole, raw(1023, 2), 4092, 4),
        (&odd, raw(0, 2000), 0, 4096),
    ] {
        for view in buffer.views(asked) {
            agrees(&view, BufferKind::Raw, Want { at: buffer.at + offset, size, stride: 1, records: size as u32 });
        }
    }
}

#[test]
fn structured_views_count_whole_elements_inside_their_buffer() {
    let buffer = Buffer::new(BASE + 0x2_0000, 4096);
    for (asked, offset, size, records) in [
        (structured(0, 1024, 4), 0, 4096, 1024),
        (structured(3, 5, 4), 12, 20, 5),
        (structured(1, 10, 16), 16, 160, 10),
        (structured(3, 10, 48), 144, 480, 10),
        (structured(0, 1000, 48), 0, 4080, 85),
        (structured(80, 1000, 48), 3840, 240, 5),
        (structured(1, 1, 12), 12, 12, 1),
        (structured(15, 9, 256), 3840, 256, 1),
        (structured(1, 9, 2048), 2048, 2048, 1),
    ] {
        for view in buffer.views(asked) {
            agrees(&view, BufferKind::Structured, Want { at: buffer.at + offset, size, stride: asked.stride, records });
        }
    }
}

/// How the console holds a typed buffer view of a DXGI format.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Typed {
    /// Texels of this many bytes.
    Texels(u32),
    /// Typeless: read as float by a shader view, no unordered view.
    ReadAsFloat(u32),
    /// Single texels of this many bytes here, but no `V#`: the console has the format for images only, or not at all.
    ImagesOnly(u32),
    /// Typeless with no float to stand for it, block-compressed, or no format.
    Never,
}

/// By hand from the DXGI list, and not from `format_geometry`.
fn typed_view(format: u32) -> Typed {
    match format {
        1 => Typed::ReadAsFloat(16),
        5 => Typed::ReadAsFloat(12),
        15 => Typed::ReadAsFloat(8),
        39 => Typed::ReadAsFloat(4),
        2..=4 => Typed::Texels(16),
        6..=8 => Typed::Texels(12),
        10..=14 | 16..=18 => Typed::Texels(8),
        24..=26 | 28 | 30..=32 | 34..=38 | 40..=43 | 87 | 88 | 189 => Typed::Texels(4),
        49..=52 | 54..=59 => Typed::Texels(2),
        61..=65 => Typed::Texels(1),
        20..=22 => Typed::ImagesOnly(8),
        // The console's 16-bit depth with stencil, 118 to 120, has the 24-bit one's numbers here.
        29 | 45..=47 | 67 | 89 | 91 | 93 | 116..=120 | 191 => Typed::ImagesOnly(4),
        68 | 69 | 85 | 86 | 115 => Typed::ImagesOnly(2),
        190 => Typed::ImagesOnly(1),
        _ => Typed::Never,
    }
}

#[test]
fn typed_views_of_every_format_count_texels() {
    // 4,099 bytes: no texel wider than one byte ends with it.
    let buffer = Buffer::new(BASE + 0x3_0000, 4099);
    let (mut held, mut images_only, mut never) = (0, 0, 0);
    for format in 0..=191 {
        for unordered in [false, true] {
            let whole = buffer.side(unordered, typed(format, 0, u32::MAX));
            let part = buffer.side(unordered, typed(format, 3, 5));
            let (bytes, console_has_it) = match typed_view(format) {
                Typed::Texels(bytes) => (bytes, true),
                Typed::ReadAsFloat(bytes) if !unordered => (bytes, true),
                Typed::ImagesOnly(bytes) => (bytes, false),
                Typed::ReadAsFloat(_) | Typed::Never => {
                    for view in whole.iter().chain(&part) {
                        assert_eq!(shows(view), Shows::Null, "{view:?}");
                    }
                    never += 1;
                    continue;
                }
            };
            let records = match bytes {
                1 => 4099,
                2 => 2049,
                4 => 1024,
                8 => 512,
                12 => 341,
                16 => 256,
                other => panic!("{other} bytes"),
            };
            let texel = u64::from(bytes);
            let cut = Want { at: buffer.at, size: u64::from(records) * texel, stride: bytes, records };
            let inner = Want { at: buffer.at + 3 * texel, size: 5 * texel, stride: bytes, records: 5 };
            for (views, want) in [(&whole, cut), (&part, inner)] {
                for view in views {
                    if console_has_it {
                        agrees(view, BufferKind::Typed, want);
                    } else {
                        let Want { at, size, stride, .. } = want;
                        assert_eq!(shows(view), Shows::Memory(Shown { at, size, stride }), "{view:?}");
                        let image = VsharpFormat { hw: FIRST_IMAGE_ONLY, dst_sel: XYZW, bytes, block: 1 };
                        assert!(encode_vsharp(size, stride, Some(image), BufferKind::Typed).is_err(), "{view:?}");
                    }
                }
            }
            if console_has_it { held += 1 } else { images_only += 1 }
        }
    }
    // 48 formats on both sides and 4 typeless ones for shader views; 23 on both sides; the rest of 192 formats.
    assert_eq!((held, images_only, never), (100, 46, 238), "formats and sides: held against a V#, images only, null");
}

#[test]
fn views_the_console_cannot_have_are_null() {
    let buffer = Buffer::new(BASE + 0x4_0000, 4096);
    for asked in [
        raw(0, 0),
        structured(0, 0, 16),
        typed(42, 0, 0),
        raw(1024, 1),
        structured(256, 1, 16),
        structured(85, 1, 48),
        typed(42, 1024, 1),
        typed(2, u64::MAX, 1),
        structured(0, 1, 2052),
        structured(0, 1, 4096),
        structured(0, 4, 6),
        structured(0, 4, 1),
        Asked { stride: 4, ..raw(0, 4) },
        Asked { format: 42, ..raw(0, 4) },
        Asked { stride: 8, ..typed(42, 0, 4) },
    ] {
        for view in buffer.views(asked) {
            assert_eq!(shows(&view), Shows::Null, "{view:?}");
        }
    }
    let in_null_page = Buffer::new(0x100, 4096);
    for unordered in [false, true] {
        for asked in [raw(0, 4), structured(0, 4, 16), typed(42, 0, 4)] {
            for view in in_null_page.side(unordered, asked) {
                assert_eq!(shows(&view), Shows::Null, "{view:?}");
            }
        }
    }
    for view in [View::Constant(0x100, 256), View::Constant(0, 256), View::Constant(0x2100_0100, 0)] {
        assert_eq!(shows(&view), Shows::Null, "{view:?}");
    }
}

#[test]
fn the_encoder_refuses_numbers_no_view_of_its_kind_has() {
    let texel = VsharpFormat { hw: SOME_BUFFER_FORMAT, dst_sel: XYZW, bytes: 4, block: 1 };
    for (size, stride, format, kind) in [
        (256, 1, None, BufferKind::Cbv),
        (20, 16, None, BufferKind::Cbv),
        (64, 4, None, BufferKind::Raw),
        (1 << 32, 1, None, BufferKind::Raw),
        (4096, 48, None, BufferKind::Structured),
        (64, 0, None, BufferKind::Structured),
        (64, 1, None, BufferKind::Structured),
        (1 << 15, 1 << 14, None, BufferKind::Structured),
        (64, 8, Some(texel), BufferKind::Typed),
        (6, 4, Some(texel), BufferKind::Typed),
        (64, 0, Some(VsharpFormat { bytes: 0, ..texel }), BufferKind::Typed),
        (64, 4, None, BufferKind::Typed),
        (64, 4, Some(VsharpFormat { hw: FIRST_IMAGE_ONLY, ..texel }), BufferKind::Typed),
        (64, 4, Some(VsharpFormat { block: 4, ..texel }), BufferKind::Typed),
    ] {
        assert!(encode_vsharp(size, stride, format, kind).is_err(), "{kind:?}: {size} bytes, stride {stride}, {format:?}");
    }
    let words = encode_vsharp(4080, 48, None, BufferKind::Structured).unwrap();
    assert_eq!(words, [0, 48 << 16, 85, 0x1101_4fac]);
    assert_eq!((vsharp_stride(words), vsharp_records(words)), (48, 85));
}
