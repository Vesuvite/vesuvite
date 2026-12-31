use ash::vk::{Format as F, ImageAspectFlags, ImageViewType as V};
use vesuvite_formats::texture::Swizzle;
use vesuvite_shader::emit::StaticSampler;

use super::super::formats::buffer_format;
use super::super::textures::tests::texture;
use super::*;

fn view(ty: V, format: F, mips: [u32; 2], layers: [u32; 2]) -> ImageViewPlan {
    ImageViewPlan {
        tex_idx: 0,
        view_type_raw: ty.as_raw(),
        vk_format_raw: format.as_raw(),
        aspect_mask: vk_format_aspect(format).as_raw(),
        base_mip_level: mips[0],
        level_count: mips[1],
        base_array_layer: layers[0],
        layer_count: layers[1],
        swizzle: [0; 4],
    }
}

/// `[width, height, depth field, base array, base level, last level, type, swizzle mode, max mip, array pitch]`.
fn fields(w: [u32; 8]) -> [u32; 10] {
    assert_eq!([w[0], w[1] & 0xf_ffff, w[6], w[7]], [0; 4], "address, MIN_LOD and metadata stay clear");
    assert_eq!(w[2] >> 31, 1, "RESOURCE_LEVEL");
    [
        1 + (w[1] >> 30 | (w[2] & 0xfff) << 2),
        1 + (w[2] >> 14 & 0x3fff),
        w[4] & 0x1fff,
        w[4] >> 16,
        w[3] >> 12 & 15,
        w[3] >> 16 & 15,
        w[3] >> 28,
        w[3] >> 20 & 31,
        w[5] >> 4,
        w[5] & 15,
    ]
}

fn texture_refusal(t: &TextureUploadPlan, v: &ImageViewPlan, storage: bool) -> String {
    match encode_tsharp(t, v, storage) {
        Err(SkipReason::TextureEncoding(e)) => e,
        other => panic!("expected a texture refusal, got {other:x?}"),
    }
}

#[test]
fn vsharps_count_bytes_or_elements_and_match_the_proven_words() {
    use BufferKind::*;
    assert_eq!(encode_vsharp(48, 0, None, Raw).unwrap(), [0, 0, 48, 0x3101_4fac]);
    assert_eq!(encode_vsharp(48, 1, None, Raw).unwrap(), [0, 0, 48, 0x3101_4fac]);
    assert_eq!(encode_vsharp(0x1_0000, 16, None, Cbv).unwrap(), [0, 16 << 16, 0x1000, 0x0101_4fac]);
    assert_eq!(encode_vsharp(48, 16, None, Structured).unwrap(), [0, 16 << 16, 3, 0x1101_4fac]);
    let r11 = buffer_format(F::B10G11R11_UFLOAT_PACK32.as_raw()).unwrap();
    assert_eq!(encode_vsharp(64, 4, Some(r11), Typed).unwrap(), [0, 4 << 16, 16, 0x1102_43ac]);
    let rgb = buffer_format(F::R32G32B32_SFLOAT.as_raw()).unwrap();
    assert_eq!(encode_vsharp(36, 12, Some(rgb), Typed).unwrap()[2], 3);
    for w in [encode_vsharp(48, 16, None, Structured).unwrap(), encode_vsharp(64, 4, Some(r11), Typed).unwrap()] {
        assert_eq!((w[1] >> 30, w[3] >> 23 & 1, w[3] >> 30), (0, 0, 0), "swizzle, ADD_TID and type");
    }
}

#[test]
fn inexact_buffer_views_are_refused() {
    use BufferKind::*;
    let r32 = buffer_format(F::R32_UINT.as_raw()).unwrap();
    let bc = image_format(F::BC1_RGBA_UNORM_BLOCK.as_raw()).unwrap();
    let srgb = image_format(F::R8G8B8A8_SRGB.as_raw()).unwrap();
    for (len, stride, format, kind) in [
        (50, 16, None, Structured),
        (48, 0, None, Structured),
        (1 << 15, 1 << 14, None, Structured),
        (48, 16, None, Raw),
        (40, 16, None, Cbv),
        (48, 0, None, Cbv),
        (1 << 32, 0, None, Raw),
        (48, 0, Some(r32), Raw),
        (6, 4, Some(r32), Typed),
        (48, 8, Some(r32), Typed),
        (48, 4, None, Typed),
        (48, 8, Some(bc), Typed),
        (48, 4, Some(srgb), Typed),
    ] {
        let got = encode_vsharp(len, stride, format, kind);
        assert!(matches!(got, Err(SkipReason::BufferEncoding(_))), "{len} {stride} {format:?} {kind:?}: {got:x?}");
    }
}

#[test]
fn tsharps_describe_each_view_shape() {
    let f = F::R32_UINT;
    let (linear, tiled) = (Swizzle::LINEAR.0, Swizzle::SW_4KB_S.0);
    let arr1 = texture(V::TYPE_1D_ARRAY, f, [67, 1, 1], 3, 5);
    let arr = texture(V::TYPE_2D_ARRAY, f, [67, 33, 1], 5, 12);
    let cube = texture(V::CUBE_ARRAY, f, [64, 64, 1], 4, 12);
    let vol = texture(V::TYPE_3D, f, [67, 33, 21], 4, 1);
    let bc = texture(V::TYPE_2D, F::BC7_UNORM_BLOCK, [66, 34, 1], 3, 1);
    let check = |t: &TextureUploadPlan, v: ImageViewPlan, storage: bool, want: [u32; 10]| {
        assert_eq!(fields(encode_tsharp(t, &v, storage).unwrap()), want, "{v:?} storage={storage}");
    };
    check(&arr1, view(V::TYPE_1D, f, [0, 3], [0, 1]), false, [67, 1, 0, 0, 0, 2, 8, linear, 2, 0]);
    check(&arr1, view(V::TYPE_1D, f, [0, 3], [4, 1]), false, [67, 1, 4, 4, 0, 2, 12, linear, 2, 0]);
    check(&arr1, view(V::TYPE_1D_ARRAY, f, [1, 1], [1, 3]), true, [67, 1, 3, 1, 1, 1, 12, linear, 2, 0]);
    check(&arr, view(V::TYPE_2D, f, [1, 3], [0, 1]), false, [67, 33, 0, 0, 1, 3, 9, linear, 4, 0]);
    check(&arr, view(V::TYPE_2D, f, [2, 1], [7, 1]), true, [67, 33, 7, 7, 2, 2, 13, linear, 4, 0]);
    check(&arr, view(V::TYPE_2D_ARRAY, f, [0, 5], [2, 9]), false, [67, 33, 10, 2, 0, 4, 13, linear, 4, 0]);
    check(&cube, view(V::CUBE, f, [0, 4], [6, 6]), false, [64, 64, 11, 6, 0, 3, 11, linear, 3, 0]);
    check(&cube, view(V::CUBE_ARRAY, f, [0, 4], [0, 12]), false, [64, 64, 11, 0, 0, 3, 11, linear, 3, 0]);
    check(&cube, view(V::CUBE, f, [1, 1], [6, 6]), true, [64, 64, 11, 6, 1, 1, 13, linear, 3, 0]);
    check(&vol, view(V::TYPE_3D, f, [1, 3], [0, 1]), false, [67, 33, 20, 0, 1, 3, 10, linear, 3, 0]);
    check(&vol, view(V::TYPE_3D, f, [0, 1], [0, 1]), true, [67, 33, 20, 0, 0, 0, 10, linear, 3, 1]);
    check(&vol, view(V::TYPE_3D, f, [2, 1], [0, 1]), true, [67, 33, 4, 0, 2, 2, 10, linear, 3, 1]);
    check(&bc, view(V::TYPE_2D, F::BC7_SRGB_BLOCK, [0, 3], [0, 1]), false, [66, 34, 0, 0, 0, 2, 9, tiled, 2, 0]);
}

#[test]
fn tsharps_take_format_and_swizzle_from_the_view() {
    let t = texture(V::TYPE_2D, F::R32_UINT, [8, 8, 1], 1, 1);
    for (f, hw, dst_sel, border) in [
        (F::R32_SFLOAT, 22, 0x204, 0),
        (F::B8G8R8A8_UNORM, 56, 0xf2e, 4),
        (F::R16G16_SFLOAT, 29, 0x22c, 0),
        (F::R8G8B8A8_SRGB, 130, 0xfac, 0),
        (F::D32_SFLOAT, 22, 0x204, 0),
    ] {
        let w = encode_tsharp(&t, &view(V::TYPE_2D, f, [0, 1], [0, 1]), false).unwrap();
        assert_eq!((w[1] >> 20 & 0x1ff, w[3] & 0xfff, w[3] >> 25 & 7), (hw, dst_sel, border), "{f:?}");
    }
}

#[test]
fn views_outside_the_surface_or_the_hardware_are_refused() {
    let f = F::R32_UINT;
    let t = texture(V::TYPE_2D_ARRAY, f, [8, 4, 1], 2, 6);
    let vol = texture(V::TYPE_3D, f, [8, 8, 8], 2, 1);
    let ok = view(V::TYPE_2D, f, [0, 1], [0, 1]);
    assert!(encode_tsharp(&t, &ok, false).is_ok());
    for (v, storage, why) in [
        (view(V::TYPE_2D, F::R16_UINT, [0, 1], [0, 1]), false, "texel size"),
        (view(V::TYPE_2D, F::R4G4_UNORM_PACK8, [0, 1], [0, 1]), false, "R4G4"),
        (view(V::TYPE_2D, F::R8G8B8A8_SRGB, [0, 1], [0, 1]), true, "storage form"),
        (view(V::TYPE_2D, f, [1, 2], [0, 1]), false, "outside"),
        (view(V::TYPE_2D, f, [0, 0], [0, 1]), false, "outside"),
        (view(V::TYPE_2D, f, [0, 1], [6, 1]), false, "outside"),
        (view(V::TYPE_2D, f, [0, 1], [u32::MAX, 1]), false, "outside"),
        (view(V::TYPE_2D, f, [0, 1], [0, 2]), false, "no T# type"),
        (view(V::CUBE, f, [0, 1], [0, 6]), false, "no T# type"),
        (view(V::TYPE_3D, f, [0, 1], [0, 1]), false, "no T# type"),
        (ImageViewPlan { aspect_mask: ImageAspectFlags::STENCIL.as_raw(), ..ok }, false, "aspect"),
    ] {
        let e = texture_refusal(&t, &v, storage);
        assert!(e.contains(why), "{v:?}: {e}");
    }
    assert!(texture_refusal(&vol, &view(V::TYPE_2D, f, [0, 1], [0, 1]), false).contains("no T# type"));
    assert!(texture_refusal(&vol, &view(V::TYPE_3D, f, [0, 2], [0, 1]), true).contains("one mip"));
}

const WRAP: u32 = 1;
const CLAMP: u32 = 3;
const BORDER: u32 = 4;
const LESS_EQUAL: u32 = 4;

struct Desc {
    filter: u32,
    address: [u32; 3],
    bias: f32,
    aniso: u32,
    compare: u32,
    border: [f32; 4],
    lod: [f32; 2],
}

const LINEAR_WRAP: Desc = Desc { filter: 0x15, address: [WRAP; 3], bias: 0.0, aniso: 1, compare: 0, border: [0.0; 4], lod: [0.0, 12.0] };

impl Desc {
    fn encode(&self) -> Result<[u32; 4], SkipReason> {
        let [u, v, w] = self.address;
        let [r, g, b, a] = self.border.map(f32::to_bits);
        let [min, max] = self.lod.map(f32::to_bits);
        encode_ssharp(&[self.filter, u, v, w, self.bias.to_bits(), self.aniso, self.compare, r, g, b, a, min, max])
    }
}

/// Words the console's compiler embedded in the title's own shaders, each with the D3D12 sampler it stands for.
#[test]
fn d3d12_samplers_become_the_words_the_console_compiler_embeds() {
    let white = [1.0; 4];
    for (d, words) in [
        (LINEAR_WRAP, [0x0000, 0x00c0_0000, 0x1850_0000, 0]),
        (Desc { filter: 0x00, ..LINEAR_WRAP }, [0x0000, 0x00c0_0000, 0x1400_0000, 0]),
        (Desc { filter: 0x14, address: [CLAMP; 3], ..LINEAR_WRAP }, [0x0092, 0x00c0_0000, 0x1450_0000, 0]),
        (
            Desc { filter: 0x95, address: [BORDER, BORDER, CLAMP], compare: LESS_EQUAL, border: white, ..LINEAR_WRAP },
            [0x30b6, 0x00c0_0000, 0x1850_0000, 0x8000_0000],
        ),
        (Desc { filter: 0x95, address: [CLAMP; 3], compare: LESS_EQUAL, ..LINEAR_WRAP }, [0x3092, 0x00c0_0000, 0x1850_0000, 0]),
        (Desc { address: [BORDER; 3], ..LINEAR_WRAP }, [0x01b6, 0x00c0_0000, 0x1850_0000, 0]),
        (Desc { filter: 0x55, aniso: 4, ..LINEAR_WRAP }, [0x0400, 0x00c0_0000, 0x18f0_0000, 0]),
        (Desc { filter: 0x55, aniso: 8, address: [CLAMP; 3], ..LINEAR_WRAP }, [0x0692, 0x00c0_0000, 0x18f0_0000, 0]),
        (Desc { bias: -0.5, ..LINEAR_WRAP }, [0x0000, 0x00c0_0000, 0x1850_3f80, 0]),
        (Desc { filter: 0x55, aniso: 2, bias: -1.5, ..LINEAR_WRAP }, [0x0200, 0x00c0_0000, 0x18f0_3e80, 0]),
    ] {
        let got = d.encode().unwrap();
        assert_eq!(got, words, "{got:08x?}, console {words:08x?}");
        assert_eq!(encode_ssharp(&words).unwrap(), words, "native words pass through");
    }
}

#[test]
fn every_sampler_field_decodes_back() {
    let borders = [[0.0; 4], [0.0, 0.0, 0.0, 1.0], [1.0; 4]];
    let mut cases = 0;
    for filter in [0x00, 0x01, 0x04, 0x05, 0x10, 0x11, 0x14, 0x15, 0x55] {
        for reduction in 0..4 {
            for i in 0..8u32 {
                let d = Desc {
                    filter: filter | reduction << 7,
                    address: [1 + i % 5, 1 + (i + 1) % 5, 1 + (i + 3) % 5],
                    bias: i as f32 * 1.25 - 6.0,
                    aniso: 1 << (1 + i % 4),
                    compare: 1 + i,
                    border: borders[i as usize % 3],
                    lod: [i as f32 * 0.5, 9.75],
                };
                let s = StaticSampler::from_words(d.encode().unwrap());
                let compares = reduction == 1;
                assert_eq!(s.filter, if compares { filter } else { d.filter });
                assert_eq!(s.address, d.address);
                assert_eq!((s.mip_lod_bias, [s.min_lod, s.max_lod]), (d.bias, d.lod));
                assert_eq!(s.max_anisotropy, if filter == 0x55 { d.aniso } else { 1 });
                assert_eq!(s.comparison, if compares { d.compare } else { 1 });
                assert_eq!(s.border, if d.address.contains(&BORDER) { i % 3 } else { 0 });
                cases += 1;
            }
        }
    }
    assert_eq!(cases, 9 * 4 * 8);
}

#[test]
fn sampler_ranges_saturate_and_order_like_the_replay() {
    let w = Desc { lod: [f32::MIN, f32::MAX], bias: 99.0, ..LINEAR_WRAP }.encode().unwrap();
    assert_eq!((w[1], w[2] & 0x3fff), (0xff_f000, 4093));
    let w = Desc { lod: [3.0, 1.0], bias: -99.0, ..LINEAR_WRAP }.encode().unwrap();
    assert_eq!((w[1], w[2] & 0x3fff), (0x30_0300, 0x3000));
    let one = Desc { filter: 0x55, aniso: 1, ..LINEAR_WRAP }.encode().unwrap();
    assert_eq!(one, LINEAR_WRAP.encode().unwrap(), "1x anisotropy is plain linear, as the replay makes it");
    let unused = Desc { border: [0.5; 4], ..LINEAR_WRAP }.encode().unwrap();
    assert_eq!(unused[3], 0, "a border colour no address mode reads");
}

#[test]
fn inexact_samplers_are_refused() {
    let grey = Desc { address: [BORDER; 3], border: [0.5; 4], ..LINEAR_WRAP };
    let bad = [
        grey.encode(),
        Desc { filter: 0x54, ..LINEAR_WRAP }.encode(),
        Desc { filter: 0x215, ..LINEAR_WRAP }.encode(),
        Desc { filter: 0x95, compare: 9, ..LINEAR_WRAP }.encode(),
        Desc { filter: 0x95, compare: 0, ..LINEAR_WRAP }.encode(),
        Desc { address: [WRAP, 0, WRAP], ..LINEAR_WRAP }.encode(),
        Desc { bias: f32::NAN, ..LINEAR_WRAP }.encode(),
        Desc { lod: [f32::NAN, 1.0], ..LINEAR_WRAP }.encode(),
        encode_ssharp(&[0, 0, 0, 3 << 30]),
        encode_ssharp(&[0; 5]),
        encode_ssharp(&[]),
    ];
    for (i, got) in bad.into_iter().enumerate() {
        assert!(matches!(got, Err(SkipReason::SamplerEncoding(_))), "case {i}: {got:x?}");
    }
}
