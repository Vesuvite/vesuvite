//! The descriptors against the gfx1036 texture unit, on small hand-assembled programs.

use ash::vk::{Format as F, ImageViewType as V};
use vesuvite_shader::HwStage;
use vesuvite_shader::native::{ComputeIo, NativeProgram, StageIo};

use super::super::exec::{NativeCase, NativeGpu, NativePart, Reloc, RelocEncoding, RelocSite, RelocTarget};
use super::super::formats::buffer_format;
use super::super::program::{NativeLaunch, launch_program};
use super::super::textures::tests::texture;
use super::super::textures::{pack, unpack};
use super::*;

const DIM_1D: u32 = 0;
const DIM_2D: u32 = 1;
const DIM_3D: u32 = 2;
const DIM_1D_ARRAY: u32 = 4;
const DIM_2D_ARRAY: u32 = 5;

/// `s_waitcnt 0`.
const WAIT: u32 = 0xbf8c_0000;

fn bytes(words: impl IntoIterator<Item = u32>) -> Vec<u8> {
    words.into_iter().flat_map(u32::to_le_bytes).collect()
}

fn dwords(bytes: &[u8]) -> Vec<[u32; 4]> {
    let word = |b: &[u8], i: usize| u32::from_le_bytes(b[4 * i..4 * i + 4].try_into().unwrap());
    bytes.chunks_exact(16).map(|b| [0, 1, 2, 3].map(|i| word(b, i))).collect()
}

/// Per thread `i`: loads `v[4:7]` from record `i` of the `V#` in entry 1, runs `body` over the descriptor in `s[8:15]`
/// and stores `v[8:11]` to record `i` of the `V#` behind it.
fn launch(body: &[u32], store: bool) -> NativeLaunch {
    let mut code = vec![
        0xbe81_0380, // s_mov_b32 s1, 0
        0xf40c_0200, 0xfa00_0000, // s_load_dwordx8 s[8:15], s[0:1], null
        0xf408_0400, 0xfa00_0020, // s_load_dwordx4 s[16:19], s[0:1], 0x20
        0xf408_0500, 0xfa00_0030, // s_load_dwordx4 s[20:23], s[0:1], 0x30
        WAIT,
        0xd746_0000, 0x0401_0c02, // v_lshl_add_u32 v0, s2, 6, v0
        0xe038_2000, 0x8004_0400, // buffer_load_dwordx4 v[4:7], v0, s[16:19], 0 idxen
        WAIT,
    ];
    code.extend(body);
    code.push(WAIT);
    if store {
        code.extend([0xe078_2000, 0x8005_0800]); // buffer_store_dwordx4 v[8:11], v0, s[20:23], 0 idxen
    }
    code.push(0xbf81_0000); // s_endpgm
    launch_program(NativeProgram {
        stage: HwStage::Cs,
        wave64: false,
        vgprs: 12,
        layout: Vec::new(),
        used: Vec::new(),
        // Two user SGPRs, then the X group id.
        io: StageIo::Cs(ComputeIo { rsrc2: 2 << 1 | 1 << 7, threads: [64, 1, 1] }),
        code: bytes(code),
    })
    .expect("a launchable program")
}

/// `image_load[_mip] v[8:11], v[4:7], s[8:15] dmask:0xf unorm`.
fn image_load(dim: u32, mip: bool) -> [u32; 2] {
    [0xf000_1f00 | u32::from(mip) << 18 | dim << 3, 0x0002_0804]
}

/// Runs `launch` over `records` with `memory` behind `descriptor`, and returns the stored records and `memory` afterwards.
fn run(gpu: &mut NativeGpu, launch: &NativeLaunch, descriptor: &[u32], encoding: RelocEncoding, memory: Vec<u8>, records: &[[u32; 4]]) -> (Vec<[u32; 4]>, Vec<u8>) {
    let mut records = records.to_vec();
    let used = records.len();
    records.resize(used.next_multiple_of(64), *records.last().unwrap());
    let len = 16 * records.len();
    let view = encode_vsharp(len as u64, 16, None, BufferKind::Structured).unwrap();
    let mut table = descriptor.to_vec();
    table.resize(8, 0);
    table.extend(view.iter().chain(&view));
    let entry = |byte| RelocSite::Table { index: 0, byte };
    let reloc = |site, target, encoding| Reloc { site, target, byte_offset: 0, encoding };
    let case = NativeCase {
        launch,
        buffers: vec![memory, bytes(records.iter().copied().flatten()), vec![0; len]],
        tables: vec![bytes(table)],
        relocs: vec![
            reloc(entry(0), RelocTarget::Buffer(0), encoding),
            reloc(entry(0x20), RelocTarget::Buffer(1), RelocEncoding::VSharpBase),
            reloc(entry(0x30), RelocTarget::Buffer(2), RelocEncoding::VSharpBase),
            reloc(RelocSite::UserSgpr { part: 0, index: 0 }, RelocTarget::Table(0), RelocEncoding::Va32),
        ],
        parts: vec![NativePart { groups: [records.len() as u32 / 64, 1, 1], user_data: [0; 16] }],
    };
    let [memory, out] = <[Vec<u8>; 2]>::try_from(gpu.run(&case, &[0, 2]).unwrap_or_else(|e| panic!("{e}"))).unwrap();
    let mut out = dwords(&out);
    out.truncate(used);
    (out, memory)
}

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

/// Instruction addresses of every element of `v`, one per 4x4 block for block compression, with its captured bytes.
fn elements<'a>(t: &'a TextureUploadPlan, v: &ImageViewPlan, dim: u32, mip_operand: bool) -> Vec<([u32; 4], &'a [u8])> {
    let f = image_format(t.vk_format_raw).unwrap();
    let mut out = Vec::new();
    for s in &t.subresources {
        let (Some(mip), Some(layer)) = (s.mip_level.checked_sub(v.base_mip_level), s.array_slice.checked_sub(v.base_array_layer)) else {
            continue;
        };
        if mip >= v.level_count || layer >= v.layer_count {
            continue;
        }
        let mut texels = s.bytes.chunks_exact(f.bytes as usize);
        for z in 0..s.depth {
            for y in (0..s.height).step_by(f.block as usize) {
                for x in (0..s.width).step_by(f.block as usize) {
                    let mut at = match dim {
                        DIM_1D => vec![x],
                        DIM_2D => vec![x, y],
                        DIM_1D_ARRAY => vec![x, layer],
                        DIM_3D => vec![x, y, z],
                        _ => vec![x, y, layer],
                    };
                    if mip_operand {
                        at.push(mip);
                    }
                    at.resize(4, 0);
                    out.push((at.try_into().unwrap(), texels.next().unwrap()));
                }
            }
        }
    }
    assert!(!out.is_empty());
    out
}

#[test]
#[ignore = "submits to the gfx1036 iGPU"]
fn live_every_element_of_every_view_loads_from_where_pack_put_it() {
    let mut gpu = NativeGpu::open().expect("the gfx1036 iGPU");
    let f = F::R32_UINT;
    let arr1 = texture(V::TYPE_1D_ARRAY, f, [131, 1, 1], 4, 5);
    let arr = texture(V::TYPE_2D_ARRAY, f, [131, 67, 1], 8, 4);
    let cube = texture(V::CUBE_ARRAY, f, [65, 65, 1], 4, 12);
    let vol = texture(V::TYPE_3D, f, [67, 35, 21], 7, 1);
    let mut elements_read = 0;
    for (t, v, storage, dim) in [
        (&arr1, view(V::TYPE_1D, f, [0, 4], [0, 1]), false, DIM_1D),
        (&arr1, view(V::TYPE_1D, f, [1, 3], [3, 1]), false, DIM_1D),
        (&arr1, view(V::TYPE_1D_ARRAY, f, [0, 4], [1, 4]), false, DIM_1D_ARRAY),
        (&arr, view(V::TYPE_2D, f, [0, 8], [0, 1]), false, DIM_2D),
        (&arr, view(V::TYPE_2D, f, [2, 3], [3, 1]), false, DIM_2D),
        (&arr, view(V::TYPE_2D_ARRAY, f, [1, 7], [1, 3]), false, DIM_2D_ARRAY),
        (&arr, view(V::TYPE_2D, f, [3, 1], [2, 1]), true, DIM_2D),
        (&arr, view(V::TYPE_2D_ARRAY, f, [1, 1], [1, 2]), true, DIM_2D_ARRAY),
        (&cube, view(V::CUBE_ARRAY, f, [1, 1], [6, 6]), true, DIM_2D_ARRAY),
        (&vol, view(V::TYPE_3D, f, [0, 7], [0, 1]), false, DIM_3D),
        (&vol, view(V::TYPE_3D, f, [2, 3], [0, 1]), false, DIM_3D),
        (&vol, view(V::TYPE_3D, f, [0, 1], [0, 1]), true, DIM_3D),
        (&vol, view(V::TYPE_3D, f, [1, 1], [0, 1]), true, DIM_3D),
        (&vol, view(V::TYPE_3D, f, [3, 1], [0, 1]), true, DIM_3D),
    ] {
        let mip_operand = !storage;
        let l = launch(&image_load(dim, mip_operand), true);
        let wanted = elements(t, &v, dim, mip_operand);
        let at: Vec<_> = wanted.iter().map(|e| e.0).collect();
        let words = encode_tsharp(t, &v, storage).unwrap();
        let packed = pack(t).unwrap();
        let (seen, _) = run(&mut gpu, &l, &words, packed.base(), packed.bytes, &at);
        for ((at, texel), seen) in wanted.iter().zip(&seen) {
            let texel = u32::from_le_bytes((*texel).try_into().unwrap());
            assert_eq!(*seen, [texel, 0, 0, 1], "{v:?} storage={storage} at {at:?}");
        }
        elements_read += seen.len();
    }
    println!("{elements_read} texels");
}

#[test]
#[ignore = "submits to the gfx1036 iGPU"]
fn live_every_compressed_block_loads_from_where_pack_put_it() {
    check_blocks(&[
        (F::BC4_UNORM_BLOCK, V::TYPE_2D_ARRAY, [130, 70, 1], 8, 3, DIM_2D_ARRAY),
        (F::BC5_UNORM_BLOCK, V::TYPE_2D_ARRAY, [130, 70, 1], 8, 3, DIM_2D_ARRAY),
        (F::BC5_UNORM_BLOCK, V::TYPE_2D, [260, 516, 1], 10, 1, DIM_2D),
        (F::BC4_UNORM_BLOCK, V::TYPE_3D, [68, 36, 20], 1, 1, DIM_3D),
        (F::BC5_UNORM_BLOCK, V::TYPE_3D, [68, 36, 20], 1, 1, DIM_3D),
    ]);
}

#[test]
#[ignore = "submits to the gfx1036 iGPU"]
fn live_mipmapped_compressed_volumes_match_the_hardware_slab_layout() {
    check_blocks(&[
        (F::BC4_UNORM_BLOCK, V::TYPE_3D, [68, 36, 20], 7, 1, DIM_3D),
        (F::BC5_UNORM_BLOCK, V::TYPE_3D, [68, 36, 20], 7, 1, DIM_3D),
    ]);
}

/// Every block holds one flat colour that names it: BC4 endpoints with index 0, once per channel for BC5.
fn check_blocks(cases: &[(F, V, [u32; 3], u32, u32, u32)]) {
    let mut gpu = NativeGpu::open().expect("the gfx1036 iGPU");
    let mut blocks_read = 0;
    for &(format, ty, size, mips, layers, dim) in cases {
        let mut t = texture(ty, format, size, mips, layers);
        let channels = if format == F::BC5_UNORM_BLOCK { 2 } else { 1 };
        let mut id = 0u32;
        for s in &mut t.subresources {
            for block in s.bytes.chunks_exact_mut(8 * channels) {
                for (c, channel) in block.chunks_exact_mut(8).enumerate() {
                    let v = [id % 251, id / 251 % 256][c] as u8;
                    channel.copy_from_slice(&[v, v, 0, 0, 0, 0, 0, 0]);
                }
                id += 1;
            }
        }
        let v = view(ty, format, [0, mips], [0, layers]);
        let l = launch(&image_load(dim, true), true);
        let wanted = elements(&t, &v, dim, true);
        let at: Vec<_> = wanted.iter().map(|e| e.0).collect();
        let words = encode_tsharp(&t, &v, false).unwrap();
        let packed = pack(&t).unwrap();
        let (seen, _) = run(&mut gpu, &l, &words, packed.base(), packed.bytes, &at);
        for ((at, block), seen) in wanted.iter().zip(&seen) {
            let unorm = |w: u32| (f32::from_bits(w) * 255.0).round() as u8;
            let got: Vec<u8> = seen[..channels].iter().map(|&w| unorm(w)).collect();
            let want: Vec<u8> = block.chunks_exact(8).map(|c| c[0]).collect();
            assert_eq!(got, want, "{format:?} {ty:?} at {at:?}");
            assert_eq!(seen[3], 1f32.to_bits());
        }
        blocks_read += seen.len();
    }
    println!("{blocks_read} blocks");
}

/// The texel whose channel codes are small distinct values, as `format` stores it, and what a load returns.
fn probe(format: F) -> (Vec<u8>, [u32; 4]) {
    let name = format!("{format:?}");
    let f = image_format(format.as_raw()).or_else(|_| buffer_format(format.as_raw())).unwrap();
    let mut channels: Vec<(char, u32)> = Vec::new();
    for c in name.split('_').next().unwrap().replace('D', "R").chars() {
        match c.to_digit(10) {
            Some(d) => {
                let last = channels.last_mut().unwrap();
                last.1 = last.1 * 10 + d;
            }
            None => channels.push((c, 0)),
        }
    }
    if name.contains("_PACK") {
        channels.reverse();
    }
    let integer = name.contains("INT");
    let floats = [1.0f32, 0.5, 2.0, 4.0];
    let mut word = 0u128;
    let mut at = 0;
    let mut loaded = [0, 0, 0, if integer { 1 } else { 1f32.to_bits() }];
    for (c, width) in channels {
        let i = "RGBA".find(c).unwrap();
        let small = [1u32, 2, 3, 1][i];
        let (code, value) = if name.contains("FLOAT") {
            let x = floats[i];
            let exponent = (x.to_bits() >> 23) + 15 - 127;
            let code = match width {
                32 => x.to_bits(),
                16 | 11 | 10 => exponent << if width == 10 { 5 } else if width == 11 { 6 } else { 10 },
                _ => unreachable!("{name}"),
            };
            (code, x.to_bits())
        } else if integer {
            (small, small)
        } else if name.contains("SRGB") {
            let code = [255, 0, 0, 51][i];
            (code, [1.0f32, 0.0, 0.0, 0.2][i].to_bits())
        } else {
            let max = (1u64 << (width - u32::from(name.contains("SNORM")))) - 1;
            (small, (small as f32 / max as f32).to_bits())
        };
        word |= u128::from(code) << at;
        at += width;
        loaded[i] = value;
    }
    assert_eq!(at, 8 * f.bytes, "{name}");
    (word.to_le_bytes()[..f.bytes as usize].to_vec(), loaded)
}

fn same(format: F, seen: [u32; 4], want: [u32; 4]) -> bool {
    let normalized = format!("{format:?}").contains("NORM") || format!("{format:?}").contains("SRGB");
    seen.iter().zip(want).all(|(&s, w)| s == w || (normalized && s.abs_diff(w) <= 1))
}

const PROBED: [F; 46] = [
    F::R8_UNORM, F::A8_UNORM_KHR, F::R8_SNORM, F::R8_UINT, F::R8_SINT, F::R16_UNORM, F::R16_SNORM, F::R16_UINT, F::R16_SINT,
    F::R16_SFLOAT, F::R8G8_UNORM, F::R8G8_SNORM, F::R8G8_UINT, F::R8G8_SINT, F::R32_UINT, F::R32_SINT, F::R32_SFLOAT,
    F::R16G16_UNORM, F::R16G16_SNORM, F::R16G16_UINT, F::R16G16_SINT, F::R16G16_SFLOAT, F::B10G11R11_UFLOAT_PACK32,
    F::A2B10G10R10_UNORM_PACK32, F::A2B10G10R10_UINT_PACK32, F::R8G8B8A8_UNORM, F::B8G8R8A8_UNORM, F::R8G8B8A8_SNORM,
    F::R8G8B8A8_UINT, F::R8G8B8A8_SINT, F::R32G32_UINT, F::R32G32_SINT, F::R32G32_SFLOAT, F::R16G16B16A16_UNORM,
    F::R16G16B16A16_SNORM, F::R16G16B16A16_UINT, F::R16G16B16A16_SINT, F::R16G16B16A16_SFLOAT, F::R32G32B32_UINT,
    F::R32G32B32_SINT, F::R32G32B32_SFLOAT, F::R32G32B32A32_UINT, F::R32G32B32A32_SINT, F::R32G32B32A32_SFLOAT,
    F::D16_UNORM, F::D32_SFLOAT,
];

#[test]
#[ignore = "submits to the gfx1036 iGPU"]
fn live_formats_decode_like_vulkan_through_both_descriptor_kinds() {
    let mut gpu = NativeGpu::open().expect("the gfx1036 iGPU");
    // buffer_load_format_xyzw v[8:11], v4, s[8:11], 0 idxen
    let typed = launch(&[0xe00c_2000, 0x8002_0804], true);
    let image = launch(&image_load(DIM_2D, true), true);
    let image_only = [F::R8G8B8A8_SRGB, F::B8G8R8A8_SRGB, F::R5G6B5_UNORM_PACK16, F::A1R5G5B5_UNORM_PACK16, F::A4R4G4B4_UNORM_PACK16];
    let (mut buffers, mut images, mut wrong) = (0, 0, Vec::new());
    for format in PROBED.into_iter().chain(image_only) {
        let (texel, want) = probe(format);
        if let Ok(f) = buffer_format(format.as_raw()) {
            let words = encode_vsharp(3 * u64::from(f.bytes), f.bytes, Some(f), BufferKind::Typed).unwrap();
            let mut memory = vec![0; f.bytes as usize];
            memory.extend(texel.repeat(3));
            // Three records, the first zero, and a fourth texel past NUM_RECORDS.
            let (seen, _) = run(&mut gpu, &typed, &words, RelocEncoding::VSharpBase, memory, &[[2, 0, 0, 0], [3, 0, 0, 0]]);
            if !same(format, seen[0], want) || seen[1][..3] != [0; 3] {
                wrong.push(format!("buffer {format:?}: {seen:x?}, want {want:x?}"));
            }
            buffers += 1;
        }
        if image_format(format.as_raw()).is_ok() {
            let mut t = texture(V::TYPE_2D, format, [1, 1, 1], 1, 1);
            t.subresources[0].bytes = texel;
            let words = encode_tsharp(&t, &view(V::TYPE_2D, format, [0, 1], [0, 1]), false).unwrap();
            let packed = pack(&t).unwrap();
            let (seen, _) = run(&mut gpu, &image, &words, packed.base(), packed.bytes, &[[0; 4]]);
            if !same(format, seen[0], want) {
                wrong.push(format!("image {format:?}: {seen:x?}, want {want:x?}"));
            }
            images += 1;
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
    assert_eq!((buffers, images), (44, 48));
}

/// Row and scalar reads of one constant buffer, inside it and past its end, with foreign bytes behind it.
#[test]
#[ignore = "submits to the gfx1036 iGPU"]
fn live_constant_buffers_read_by_row_and_by_scalar_offset() {
    const ROWS: u32 = 5;
    let mut gpu = NativeGpu::open().expect("the gfx1036 iGPU");
    let word = |i: u32| 0xc0de_0000 | i;
    let memory = bytes((0..4 * ROWS).map(word).chain([0xbad0_bad0; 32]));
    let view = encode_vsharp(u64::from(16 * ROWS), CBV_ROW_BYTES, None, BufferKind::Cbv).unwrap();
    let reads = |gpu: &mut NativeGpu, body: &[u32], records: &[[u32; 4]]| run(gpu, &launch(body, true), &view, RelocEncoding::VSharpBase, memory.clone(), records).0;

    let rows: Vec<[u32; 4]> = (0..ROWS + 2).chain([u32::MAX]).map(|i| [i, 0, 0, 0]).collect();
    // buffer_load_dwordx4 v[8:11], v4, s[8:11], 0 idxen
    let seen = reads(&mut gpu, &[0xe038_2000, 0x8002_0804], &rows);
    for (r, seen) in rows.iter().zip(&seen) {
        let want = if r[0] < ROWS { [0, 1, 2, 3].map(|c| word(4 * r[0] + c)) } else { [0; 4] };
        assert_eq!(*seen, want, "row {}", r[0]);
    }
    // buffer_load_dwordx2 v[8:9], v4, s[8:11], 0 idxen offset:8
    let seen = reads(&mut gpu, &[0xe034_2008, 0x8002_0804], &rows);
    for (r, seen) in rows.iter().zip(&seen).filter(|(r, _)| r[0] < ROWS) {
        assert_eq!(seen[..2], [2, 3].map(|c| word(4 * r[0] + c)), "the end of row {}", r[0]);
    }
    for first in [0, 7, 4 * ROWS - 4, 4 * ROWS - 2, 4 * ROWS] {
        // s_buffer_load_dwordx4 s[24:27], s[8:11], 4 * first; v_mov_b32 v[8:11], s[24:27]
        let seen = reads(&mut gpu, &[0xf428_0604, 0xfa00_0000 | 4 * first, WAIT, 0x7e10_0218, 0x7e12_0219, 0x7e14_021a, 0x7e16_021b], &[[0; 4]]);
        let want = [0, 1, 2, 3].map(|c| if first + c < 4 * ROWS { word(first + c) } else { 0 });
        assert_eq!(seen, [want], "scalar dwords from {first}");
    }
}

/// Stores a new value to every second texel of one bound mip, then `unpack` must differ from the capture there and nowhere else.
#[test]
#[ignore = "submits to the gfx1036 iGPU"]
fn live_image_stores_come_back_in_the_readback_order() {
    let mut gpu = NativeGpu::open().expect("the gfx1036 iGPU");
    let f = F::R32_UINT;
    let arr = texture(V::TYPE_2D_ARRAY, f, [131, 67, 1], 4, 4);
    let vol = texture(V::TYPE_3D, f, [67, 35, 21], 5, 1);
    for (t, v, dim) in [
        (&arr, view(V::TYPE_2D_ARRAY, f, [1, 1], [1, 2]), DIM_2D_ARRAY),
        (&vol, view(V::TYPE_3D, f, [0, 1], [0, 1]), DIM_3D),
        (&vol, view(V::TYPE_3D, f, [2, 1], [0, 1]), DIM_3D),
    ] {
        // image_store v7, v[4:6], s[8:15] dmask:0x1 unorm
        let l = launch(&[0xf020_1100 | dim << 3, 0x0002_0704], false);
        let mut expected = t.clone();
        let mut records = Vec::new();
        for s in &mut expected.subresources {
            let Some(layer) = s.array_slice.checked_sub(v.base_array_layer).filter(|&l| l < v.layer_count) else { continue };
            if s.mip_level != v.base_mip_level {
                continue;
            }
            for (i, texel) in s.bytes.chunks_exact_mut(4).enumerate().filter(|(i, _)| i % 2 == 1) {
                let i = i as u32;
                let (x, y, z) = (i % s.width, i / s.width % s.height, i / s.width / s.height);
                let value = 0xc000_0000 | layer << 24 | i;
                texel.copy_from_slice(&value.to_le_bytes());
                records.push([x, y, if dim == DIM_3D { z } else { layer }, value]);
            }
        }
        let words = encode_tsharp(t, &v, true).unwrap();
        let packed = pack(t).unwrap();
        let (_, memory) = run(&mut gpu, &l, &words, packed.base(), packed.bytes, &records);
        let expected: Vec<u8> = expected.subresources.iter().flat_map(|s| s.bytes.iter().copied()).collect();
        assert!(unpack(t, &memory).unwrap() == expected, "{v:?}: {} stores", records.len());
    }
}
