use std::collections::{BTreeMap, BTreeSet};

use vesuvite_shader::emit_spirv::HeapImageDims;
use vesuvite_shader::emit_spirv::SpirvOptions;
use vesuvite_shader::gfx10::{self, Fields, Instruction, Operand};
use vesuvite_shader::native::NativeProgram;

use super::linear_image::linear_image_byte_size;
use super::resources::invalid;
use super::types::*;

const XYZW: u32 = 0xfac;
const VA_LIMIT: u64 = 1 << 48;

pub fn encode_vsharp(base_va: u64, spec: &BufferSpec) -> Result<[u32; 4], Failure> {
    if base_va >= VA_LIMIT || spec.stride > 0x3fff || spec.format > 0x7f {
        return Err(invalid(format!(
            "{:?}: V# address, stride or format exceeds its field",
            spec.id
        )));
    }
    if !matches!(spec.oob_select, 0 | 1 | 3) || (spec.oob_select == 3 && spec.stride != 0) {
        return Err(invalid(format!(
            "{:?}: invalid OOB_SELECT {} with stride {}",
            spec.id, spec.oob_select, spec.stride
        )));
    }
    // NUM_RECORDS already counts bytes for raw views, and excludes any BO guard.
    Ok([
        base_va as u32,
        (base_va >> 32) as u32 | (spec.stride << 16),
        spec.num_records,
        XYZW | (spec.format << 12) | (1 << 24) | (u32::from(spec.oob_select) << 28),
    ])
}

pub fn encode_tsharp(base_va: u64, spec: &ImageSpec) -> Result<[u32; 8], Failure> {
    let size = linear_image_byte_size(spec)? as u64;
    if !base_va.is_multiple_of(256) || base_va >= VA_LIMIT || size > VA_LIMIT - base_va {
        return Err(invalid(format!(
            "{:?}: T# needs a 256-byte aligned 48-bit range",
            spec.id
        )));
    }
    let ty = match spec.shape {
        ImageShape::Dim1D => HeapImageDims::HW_TYPE_1D,
        ImageShape::Dim2D => HeapImageDims::HW_TYPE_2D,
        ImageShape::Dim3D => HeapImageDims::HW_TYPE_3D,
        ImageShape::Cube => HeapImageDims::HW_TYPE_CUBE,
        ImageShape::Dim1DArray => HeapImageDims::HW_TYPE_1D_ARRAY,
        ImageShape::Dim2DArray => HeapImageDims::HW_TYPE_2D_ARRAY,
    };
    let format = match spec.format {
        ImageFormat::R32Uint => 20,
        ImageFormat::R32Sfloat | ImageFormat::D32Sfloat => 22,
        ImageFormat::R64Uint => 62,
        ImageFormat::Rgba32Sfloat => 77,
        ImageFormat::Rgba16Sfloat => 71,
        ImageFormat::Rgba32Uint => 75,
    };
    let width = spec.width - 1;
    let height = spec.height - 1;
    let max_mip = spec.mips - 1;
    let array_pitch = u32::from(spec.shape == ImageShape::Dim3D && spec.storage);
    Ok([
        (base_va >> 8) as u32,
        (base_va >> 40) as u32 | (format << 20) | (width << 30),
        (width >> 2) | (height << 14) | (1 << 31),
        XYZW | (max_mip << 16) | (ty << 28),
        spec.depth_or_layers - 1,
        array_pitch | (max_mip << 4),
        0,
        0,
    ])
}

pub fn verify_static_sampler(
    native: &NativeProgram,
    expected_words: [u32; 4],
    expect_bound: bool,
) -> Result<(), Failure> {
    verify_native_sampler_words(native, expected_words)?;
    let opts = SpirvOptions {
        heap_image_dims: true,
        quad_control: true,
        maximal_reconvergence: true,
        compute_derivative_group_linear: true,
        disable_opt: true,
        ..Default::default()
    };
    // Same-width host: implicit-derivative samples have no guest32-on-host64 route.
    let wave = if native.wave64 { 64 } else { 32 };
    let selected = crate::selector::translate_raw(&[], native, opts, wave)
        .map_err(|e| invalid(format!("translating static sampler: {e}")))?;
    let samplers = &selected.translated.shader.samplers;
    if !expect_bound {
        return match samplers.as_slice() {
            [] => Ok(()),
            bound => Err(invalid(format!("unexpected bound samplers {bound:x?}"))),
        };
    }
    if samplers.is_empty() {
        return Err(invalid("native sampler operand has no bound static sampler"));
    }
    for &words in samplers {
        if words != expected_words {
            return Err(invalid(format!(
                "sampler words: expected {expected_words:x?}, got {words:x?}"
            )));
        }
    }
    Ok(())
}

/// Every MIMG sampler operand must read `expected` from SGPRs set by `s_mov_b32` constants in straight-line code.
fn verify_native_sampler_words(native: &NativeProgram, expected: [u32; 4]) -> Result<(), Failure> {
    let code = gfx10::decode(&native.code)
        .map_err(|e| invalid(format!("decoding native program: {e}")))?;
    let targets: BTreeSet<usize> = code.iter().filter_map(branch_target).collect();
    let mut known = BTreeMap::<u8, u32>::new();
    let mut sites = 0;
    for inst in &code {
        if targets.contains(&inst.offset) {
            known.clear();
        }
        let name = inst.name().unwrap_or("");
        let fields = inst.fields(native.wave64);
        if let Fields::Image { sampler: Some(sampler), .. } = &fields {
            let Operand::Scalar { code: base, dwords: 4 } = *sampler else {
                return Err(invalid(format!("{name} at {:#x}: sampler operand {sampler:?}", inst.offset)));
            };
            let got: Vec<Option<u32>> = (base..base + 4).map(|r| known.get(&r).copied()).collect();
            if got != expected.map(Some) {
                return Err(invalid(format!(
                    "{name} at {:#x}: sampler s[{base}:{}] expected {expected:x?}, got {got:x?}",
                    inst.offset,
                    base + 3
                )));
            }
            sites += 1;
        }
        if name.starts_with("s_movrel") || matches!(name, "s_branch" | "s_setpc_b64" | "s_swappc_b64") {
            known.clear();
            continue;
        }
        let writes: Vec<&Operand> = match &fields {
            Fields::Sop { dst, .. } => dst.iter().collect(),
            Fields::Smem { data, .. } => data.iter().collect(),
            Fields::Valu(v) => v.dst.iter().chain(&v.carry).collect(),
            _ => Vec::new(),
        };
        for w in writes {
            if let &Operand::Scalar { code, dwords } = w {
                known.retain(|&r, _| !(code..code.saturating_add(dwords)).contains(&r));
            }
        }
        if let (
            "s_mov_b32",
            Fields::Sop { dst: Some(Operand::Scalar { code, dwords: 1 }), src, .. },
        ) = (name, &fields)
            && let Some(value) = src.first().and_then(constant_word)
        {
            known.insert(*code, value);
        }
    }
    if sites == 0 {
        return Err(invalid("no sampler operand in native program"));
    }
    Ok(())
}

fn branch_target(inst: &Instruction) -> Option<usize> {
    let name = inst.name()?;
    (name == "s_branch" || name.starts_with("s_cbranch"))
        .then(|| (inst.offset as isize + 4 + 4 * isize::from(inst.words[0] as u16 as i16)) as usize)
}

fn constant_word(op: &Operand) -> Option<u32> {
    match *op {
        Operand::Literal(v) => Some(v),
        Operand::Const(c @ 128..=192) => Some(u32::from(c - 128)),
        Operand::Const(c @ 193..=208) => Some((192 - i32::from(c)) as u32),
        Operand::Const(c @ 240..=247) => {
            let v = [0.5f32, -0.5, 1.0, -1.0, 2.0, -2.0, 4.0, -4.0][usize::from(c - 240)];
            Some(v.to_bits())
        }
        Operand::Const(248) => Some(0x3e22_f983),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::asm::{self, Asm, op};
    use vesuvite_shader::emit::StaticSampler;
    use vesuvite_shader::native::{ComputeIo, RootParam, RootType, StageIo};

    #[test]
    fn vsharp_preserves_record_units_and_clear_control_bits() {
        let mut b = BufferSpec {
            id: BufferId(0),
            name: String::new(),
            usage: BufferUsage::StorageReadOnly,
            stride: 16,
            num_records: 3,
            format: 20,
            oob_select: 1,
            init_bytes: vec![0; 48],
            guard_tail_bytes: 32,
            readback: false,
        };
        let words = encode_vsharp(0xabcd_1234_5678, &b).unwrap();
        assert_eq!(words, [0x1234_5678, 0x0010_abcd, 3, 0x1101_4fac]);
        assert_eq!(words[1] & (1 << 31), 0);
        assert_eq!(words[3] & (1 << 23), 0);
        b.stride = 0;
        b.oob_select = 3;
        b.num_records = 48;
        assert_eq!(encode_vsharp(0, &b).unwrap(), [0, 0, 48, 0x3101_4fac]);
        assert!(encode_vsharp(VA_LIMIT, &b).is_err());
        b.format = 128;
        assert!(encode_vsharp(0, &b).is_err());
        b.format = 20;
        b.oob_select = 0;
        b.stride = 1 << 14;
        assert!(encode_vsharp(0, &b).is_err());
    }

    fn image() -> ImageSpec {
        ImageSpec {
            id: ImageId(0),
            name: String::new(),
            shape: ImageShape::Dim2D,
            format: ImageFormat::R32Sfloat,
            width: 67,
            height: 67,
            depth_or_layers: 1,
            mips: 3,
            storage: false,
            canonical_texels: Vec::new(),
            readback: false,
        }
    }

    #[test]
    fn linear_tsharp_matches_the_translator_dimension_fields() {
        use ImageShape::*;
        let va = 0xab12_3456_7800;
        for (shape, ty, depth) in [
            (Dim1D, 8, 1),
            (Dim2D, 9, 1),
            (Dim3D, 10, 5),
            (Cube, 11, 6),
            (Dim1DArray, 12, 3),
            (Dim2DArray, 13, 4),
        ] {
            let spec = ImageSpec {
                shape,
                depth_or_layers: depth,
                storage: shape == Dim3D,
                height: if matches!(shape, Dim1D | Dim1DArray) {
                    1
                } else {
                    67
                },
                ..image()
            };
            let w = encode_tsharp(va, &spec).unwrap();
            assert_eq!(w[0], 0x1234_5678);
            assert_eq!(w[1] & 0xff, 0xab);
            assert_eq!(w[2] >> 31, 1);
            assert_eq!(w[3] & 0x0ff0_ffff, XYZW);
            assert_eq!(w[5], 0x20 | u32::from(shape == Dim3D));
            assert_eq!(w[6..], [0, 0]);
            let decoded = HeapImageDims {
                width: 1 + ((w[1] >> 30) | ((w[2] & 0x3fff) << 2)),
                height: 1 + ((w[2] >> 14) & 0x3fff),
                depth: 1 + w[4],
                base_level: w[3] >> 12 & 15,
                last_level: w[3] >> 16 & 15,
                hw_type: w[3] >> 28,
            };
            assert_eq!(
                decoded.to_words(),
                HeapImageDims::pack(67, spec.height, depth, 3, ty)
            );
            if shape == Dim3D {
                assert_eq!(
                    encode_tsharp(
                        va,
                        &ImageSpec {
                            storage: false,
                            ..spec
                        }
                    )
                    .unwrap()[5],
                    0x20
                );
            }
        }
    }

    #[test]
    fn formats_and_alignment_are_gfx103() {
        use ImageFormat::*;
        for (format, expected) in [
            (R32Uint, 20),
            (R32Sfloat, 22),
            (D32Sfloat, 22),
            (R64Uint, 62),
            (Rgba32Sfloat, 77),
            (Rgba16Sfloat, 71),
            (Rgba32Uint, 75),
        ] {
            let spec = ImageSpec { format, ..image() };
            assert_eq!(encode_tsharp(0, &spec).unwrap()[1] >> 20 & 511, expected);
        }
        assert!(encode_tsharp(1, &image()).is_err());
        assert!(encode_tsharp(VA_LIMIT, &image()).is_err());
        assert!(encode_tsharp(VA_LIMIT - 256, &image()).is_err());
    }

    fn sampled_program(sgpr_words: [u32; 4], mimg: [u32; 2]) -> NativeProgram {
        let mut asm = Asm::new();
        asm.s_mov_lit(1, 0)
            .push2(asm::smem(3, 24, 0, 0, asm::NULL))
            .push(asm::sopp(op::S_WAITCNT, 0));
        for (i, word) in sgpr_words.into_iter().enumerate() {
            asm.s_mov_lit(32 + i as u32, word);
        }
        asm.push2(mimg);
        program(asm)
    }

    fn program(asm: Asm) -> NativeProgram {
        NativeProgram {
            stage: vesuvite_shader::HwStage::Cs,
            wave64: true,
            vgprs: 64,
            layout: vec![RootParam {
                root: RootType::Table,
                table_offset_dwords: 0,
                sgprs: 1,
                base_register: 0,
                user_data: 0,
                slot: 0,
            }],
            used: Vec::new(),
            io: StageIo::Cs(ComputeIo {
                rsrc2: 2,
                threads: [64, 1, 1],
            }),
            code: asm
                .finish()
                .into_iter()
                .flat_map(u32::to_le_bytes)
                .collect(),
        }
    }

    fn mutated(mut words: [u32; 4], i: usize) -> [u32; 4] {
        words[i] ^= 1 << 20;
        words
    }

    #[test]
    fn sampler_words_survive_real_ir_and_resource_tracking() {
        for (words, filter) in [
            (SAMPLER_POINT_POINT_CLAMP, 0),
            (SAMPLER_LINEAR_POINT_CLAMP, 0x14),
        ] {
            let s = StaticSampler::from_words(words);
            assert_eq!(s.address, [3; 3]);
            assert_eq!(s.filter, filter);
            assert_eq!((s.min_lod, s.max_lod), (0.0, 2.0));
            let native = sampled_program(words, frozen_vectors().sampler.tested);
            verify_static_sampler(&native, words, true).unwrap();
            assert!(verify_static_sampler(&native, [0; 4], true).is_err());
            assert!(verify_static_sampler(&native, words, false).is_err());
            for i in 0..4 {
                let wrong = sampled_program(mutated(words, i), frozen_vectors().sampler.tested);
                assert!(verify_static_sampler(&wrong, words, true).is_err());
            }
            let empty = program(Asm::new());
            assert!(verify_static_sampler(&empty, words, true).is_err());
            assert!(verify_static_sampler(&empty, words, false).is_err());
        }
    }

    #[test]
    fn explicit_level_gather_checks_native_sampler_words_without_a_binding() {
        let [w0, w1] = frozen_vectors().sampler.tested;
        let gather = [(w0 & !(0x7f << 18)) | (0x44 << 18), w1];
        let decoded = gfx10::decode(&sampled_program([0; 4], gather).code).unwrap();
        assert!(decoded.iter().any(|i| i.name() == Some("image_gather4_l")));
        for words in [SAMPLER_POINT_POINT_CLAMP, SAMPLER_LINEAR_POINT_CLAMP] {
            let native = sampled_program(words, gather);
            verify_static_sampler(&native, words, false).unwrap();
            assert!(verify_static_sampler(&native, words, true).is_err());
            for i in 0..4 {
                let wrong = sampled_program(mutated(words, i), gather);
                assert!(verify_static_sampler(&wrong, words, false).is_err());
            }
            let mut clobbered = Asm::new();
            clobbered.s_mov_lit(1, 0).push2(asm::smem(3, 24, 0, 0, asm::NULL));
            for (i, word) in words.into_iter().enumerate() {
                clobbered.s_mov_lit(32 + i as u32, word);
            }
            clobbered
                .push2(asm::smem(0, 34, 0, 0, asm::NULL))
                .push(asm::sopp(op::S_WAITCNT, 0))
                .push2(gather);
            assert!(verify_static_sampler(&program(clobbered), words, false).is_err());
        }
    }
}
