use vesuvite_gpu_abi::{ResourceDesc, SampleDesc, ViewWrite};
use vesuvite_shader::emit_spirv::HeapImageDims;

use super::mock_backend::MockImageViewBackend;
use super::*;

const TEXTURE_2D_ARRAY: u32 = 5;
const R32_FLOAT: u32 = 41;
const RGBA8_TYPELESS: u32 = 27;
const RGBA8_UNORM: u32 = 28;
const RGBA8_SRGB: u32 = 29;
const ALLOW_UNORDERED: u32 = 0x4;
const DENY_SHADER: u32 = 0x8;

/// A 256x128 image of 4 layers and 3 mips.
fn image_desc(format: u32, flags: u32) -> ResourceDesc {
    ResourceDesc {
        dimension: 3,
        alignment: 0x1_0000,
        width: 256,
        height: 128,
        depth_or_array_size: 4,
        mip_levels: 3,
        format: DxgiFormat(format),
        sample_desc: SampleDesc { count: 1, quality: 0 },
        layout: 0,
        flags,
    }
}

fn title_words() -> [u32; 14] {
    let mut words = [0u32; 14];
    words[0] = 3;
    words[2] = 0x1_0000;
    words[4] = 256;
    words[6] = 128;
    words[7] = 4 | (3 << 16);
    words[8] = RGBA8_UNORM;
    words[9] = 1;
    words[12] = ALLOW_UNORDERED;
    words
}

fn srv(format: u32, [mip, mips]: [u32; 2], [first, count]: [u32; 2]) -> [u32; 10] {
    [format, TEXTURE_2D_ARRAY, 0, 0, mip, mips, first, count, 0, 0]
}

fn uav(format: u32, mip: u32, [first, count]: [u32; 2]) -> [u32; 10] {
    [format, TEXTURE_2D_ARRAY, mip, first, count, 0, 0, 0, 0, 0]
}

fn leaked_mock() -> &'static MockImageViewBackend {
    Box::leak(Box::new(MockImageViewBackend::new(ViewWrite::Written, ViewWrite::Written)))
}

fn test_heap_handle() -> DescHeapHandle {
    DescHeapHandle(std::num::NonZeroU64::new(0x5EF1).unwrap())
}

#[test]
fn an_srv_is_made_only_when_its_format_and_range_fit_the_injected_image() {
    let mock = leaked_mock();
    let _backend = with_test_backend(mock);
    let heap = test_heap_handle();
    let image = ImageId::from_parts(0x5EF1, 1);
    let hosted = crate::resource::test_hosted_texture(0x5EF1_0000_0000, &title_words(), image);
    let res = hosted.this() as usize;
    let whole = srv(RGBA8_UNORM, [0, 3], [0, 4]);
    let colour = image_desc(RGBA8_UNORM, ALLOW_UNORDERED);

    let refused = [
        ("another format family", colour, srv(R32_FLOAT, [0, 3], [0, 4])),
        ("more mips than are left", colour, srv(RGBA8_UNORM, [1, 3], [0, 4])),
        ("no mips", colour, srv(RGBA8_UNORM, [0, 0], [0, 4])),
        ("more layers than are left", colour, srv(RGBA8_UNORM, [0, 3], [2, 3])),
        ("no format on a typeless image", image_desc(RGBA8_TYPELESS, ALLOW_UNORDERED), srv(0, [0, 3], [0, 4])),
        ("an image that denies shader reads", image_desc(RGBA8_UNORM, DENY_SHADER), whole),
        ("a typed depth image", image_desc(40, 0), srv(40, [0, 3], [0, 4])),
    ];
    for (why, desc, words) in refused {
        mock.set_image_desc(desc);
        assert!(make_meta(&View::Shader(res, Some(words)), heap, 1).is_none(), "{why}: ordinary view");
        assert!(write_event_srv_image_meta(mock, heap, 1, image, &words).is_none(), "{why}: event view");
        assert!(mock.take_srv_image_meta().is_empty(), "{why}: nothing reaches the backend");
    }

    let packed = |mips: [u32; 2], layers| HeapImageDims::pack_raw(256, 128, layers, mips[0], mips[1], HeapImageDims::HW_TYPE_2D_ARRAY).unwrap();
    let fitting = [
        ("the whole image", colour, whole, packed([0, 2], 4)),
        ("its last mips and layers", colour, srv(RGBA8_UNORM, [1, 2], [2, 2]), packed([1, 2], 2)),
        ("every remaining mip and layer", colour, srv(RGBA8_UNORM, [1, u32::MAX], [1, u32::MAX]), packed([1, 2], 3)),
        ("a format of its family", colour, srv(RGBA8_SRGB, [0, 3], [0, 4]), packed([0, 2], 4)),
        ("a typed view of a typeless image", image_desc(RGBA8_TYPELESS, 0), whole, packed([0, 2], 4)),
    ];
    for (why, desc, words, meta) in fitting {
        mock.set_image_desc(desc);
        let made = make_meta(&View::Shader(res, Some(words)), heap, 2).unwrap_or_else(|| panic!("{why}: ordinary view"));
        assert_eq!(made.meta, SlotMeta::Image { words: meta, atomic: true }, "{why}");
        assert_eq!(write_event_srv_image_meta(mock, heap, 3, image, &words), Some(meta), "{why}: event view");
        assert_eq!(mock.take_srv_image_meta(), [(2, meta), (3, meta)], "{why}");
    }
}

#[test]
fn a_uav_is_made_only_when_its_format_and_range_fit_the_injected_image() {
    let mock = leaked_mock();
    let _backend = with_test_backend(mock);
    let heap = test_heap_handle();
    let image = ImageId::from_parts(0x5EF2, 1);
    let hosted = crate::resource::test_hosted_texture(0x5EF2_0000_0000, &title_words(), image);
    let res = hosted.this() as usize;
    let whole = uav(RGBA8_UNORM, 0, [0, 4]);
    let colour = image_desc(RGBA8_UNORM, ALLOW_UNORDERED);

    let refused = [
        ("another format family", colour, uav(R32_FLOAT, 0, [0, 4])),
        ("more layers than are left", colour, uav(RGBA8_UNORM, 0, [2, 3])),
        ("no format on a typeless image", image_desc(RGBA8_TYPELESS, ALLOW_UNORDERED), uav(0, 0, [0, 4])),
        ("an image without unordered access", image_desc(RGBA8_UNORM, 0), whole),
    ];
    for (why, desc, words) in refused {
        mock.set_image_desc(desc);
        assert!(make_meta(&View::Unordered(res, 0, Some(words)), heap, 1).is_none(), "{why}");
        assert!(mock.take_uav_image_meta().is_empty(), "{why}: nothing reaches the backend");
    }

    let packed = |mip, layers| HeapImageDims::pack_raw(256, 128, layers, mip, mip, HeapImageDims::HW_TYPE_2D_ARRAY).unwrap();
    let fitting = [
        ("a whole mip", colour, whole, packed(0, 4)),
        ("the last layers of the last mip", colour, uav(RGBA8_UNORM, 2, [2, 2]), packed(2, 2)),
        ("every remaining layer", colour, uav(RGBA8_UNORM, 1, [1, u32::MAX]), packed(1, 3)),
        ("an sRGB view, made linear", colour, uav(RGBA8_SRGB, 0, [0, 4]), packed(0, 4)),
    ];
    for (why, desc, words, meta) in fitting {
        mock.set_image_desc(desc);
        let made = make_meta(&View::Unordered(res, 0, Some(words)), heap, 2).unwrap_or_else(|| panic!("{why}"));
        assert_eq!(made.meta, SlotMeta::Image { words: meta, atomic: true }, "{why}");
        assert_eq!(mock.take_uav_image_meta(), [(2, meta)], "{why}");
    }
}
