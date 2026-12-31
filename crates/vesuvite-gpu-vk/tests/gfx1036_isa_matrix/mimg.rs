use vesuvite_shader::gfx10::{Fields, Operand};

use super::buffer::{
    capture_words, finish, input, invalid, load_descriptor, memory_kernel, unsigned_texel,
};
use super::capture::{
    default_mask_for_kind, image_format_texel_bytes, observe_image_region, observe_vgpr_masked,
};
use super::container_abi::parse;
use super::descriptors::verify_static_sampler;
use super::image_inputs::{address_columns, fixture, sampler, write_column};
use super::kernel_gen::{
    KernelBuilder, S_TEST_RSRC, S_TEST_SAMPLER, V_TEST_OPERAND_BASE, V_TEST_RESULT_BASE,
};
use super::types::*;

pub fn emit_mimg_case(id: CaseId, witness: &Witness) -> Result<Case, Failure> {
    let (mut b, fields) = memory_kernel(id, witness)?;
    let Fields::Image {
        data: Operand::Vector { dwords, .. },
        addr,
        dim,
        dmask,
        unorm,
        a16,
        d16,
        cache,
        sampler: sampler_operand,
        tfe,
        lwe,
        ..
    } = fields
    else {
        return Err(invalid(id, "expected image instruction"));
    };
    let name = witness.key.name.as_str();
    let image = fixture(id, b.alloc_image_id(), name, dim, dmask, d16)?;
    let columns = address_columns(&image, id.variant, a16, unorm);
    let expected: usize = addr
        .iter()
        .map(|a| match a {
            Operand::Vector { dwords, .. } => usize::from(*dwords),
            _ => 0,
        })
        .sum();
    if columns.len() != expected {
        return Err(invalid(
            id,
            format!(
                "{} address words for {name}, expected {expected}",
                columns.len()
            ),
        ));
    }
    let nsa = witness.words.len() > 2;
    let mut words = vec![
        witness.words[0],
        (witness.words[1] & 0xc000_0000)
            | (u32::from(S_TEST_RSRC / 4) << 16)
            | (u32::from(V_TEST_RESULT_BASE) << 8)
            | u32::from(V_TEST_OPERAND_BASE),
    ];
    words.resize(witness.words.len(), 0);
    for (i, column) in columns.into_iter().enumerate() {
        let reg = V_TEST_OPERAND_BASE + (if nsa { 2 } else { 1 }) * i as u8;
        if nsa && i > 0 {
            let Some(extra) = words.get_mut(2 + (i - 1) / 4) else {
                return Err(invalid(id, "truncated NSA register list"));
            };
            *extra |= u32::from(reg) << (8 * ((i - 1) % 4));
        }
        if i == 0 && name.ends_with("_o") {
            b.v_mov_lit(reg.into(), column[0]);
        } else {
            input(&mut b, reg, column);
        }
    }

    let storage = image.storage;
    let atomic = name.starts_with("image_atomic_");
    let status = u8::from(tfe || lwe);
    let payload = dwords - status;
    if storage {
        for word in 0..payload {
            input(
                &mut b,
                V_TEST_RESULT_BASE + word,
                write_column(&image, id.variant, word),
            );
        }
        if !atomic {
            unsigned_texel(&mut b, payload);
        }
        let texels = image.canonical_texels.len() as u32 / image_format_texel_bytes(image.format);
        b.push_observations(observe_image_region(
            image.id,
            "image",
            0,
            texels,
            image.format,
            PrecisionRule::ExactBits,
        ));
    }
    let image_id = b.add_image(image);
    load_descriptor(&mut b, HeapTarget::Image(image_id));
    let mut precision = PrecisionRule::ExactBits;
    if sampler_operand.is_some() {
        let spec = sampler(b.alloc_sampler_id(), id.variant, name.contains("_c_"));
        words[1] |= u32::from(S_TEST_SAMPLER / 4) << 21;
        for (i, word) in spec.words.iter().enumerate() {
            b.s_mov_lit(u32::from(S_TEST_SAMPLER) + i as u32, *word);
        }
        precision = if name.starts_with("image_gather4") {
            PrecisionRule::ExactBits
        } else if spec.linear_filter {
            PrecisionRule::FilteredLinearMimg3Ulp
        } else {
            PrecisionRule::ExactBits
        };
        b.add_sampler(spec);
    }
    if status != 0 {
        b.v_mov_lit(u32::from(V_TEST_RESULT_BASE + payload), 0);
    }
    b.mark_target_pc();
    b.emit_words(&words).wait_all();
    if atomic && cache.glc {
        let returned = if name == "image_atomic_cmpswap" {
            payload / 2
        } else {
            payload
        };
        capture_words(&mut b, V_TEST_RESULT_BASE, returned, "image.atomic");
    } else if !storage {
        if name.starts_with("image_load") && !d16 {
            unsigned_texel(&mut b, payload);
        }
        let channels = if name.starts_with("image_gather4") {
            4
        } else {
            dmask.count_ones() as u8
        };
        observe_result(&mut b, channels, d16, sampler_operand.is_some(), precision);
    }
    if status != 0 {
        b.emit_store_extra(0, V_TEST_RESULT_BASE + payload)
            .observe_extra(
                0,
                "image.status",
                ValueKind::Bits32,
                PrecisionRule::ExactBits,
            );
    }
    let case = finish(b, id, witness)?;
    if let Some(spec) = case.resources.samplers.first() {
        let bound = !matches!(name, "image_gather4_l" | "image_gather4_l_o");
        verify_static_sampler(&parse(&case.container)?, spec.words, bound)?;
    }
    Ok(case)
}

fn observe_result(
    b: &mut KernelBuilder,
    channels: u8,
    d16: bool,
    sampled: bool,
    precision: PrecisionRule,
) {
    let per_word = if d16 { 2 } else { 1 };
    for slot in 0..channels.div_ceil(per_word) {
        b.emit_store_vgpr_slot(slot, V_TEST_RESULT_BASE + slot);
    }
    for channel in 0..channels {
        let kind = match (d16, sampled) {
            (true, _) if channel % 2 == 0 => ValueKind::Float16Lo,
            (true, _) => ValueKind::Float16Hi,
            (_, true) => ValueKind::Float32,
            _ => ValueKind::Bits32,
        };
        b.push_observations(observe_vgpr_masked(
            channel / per_word,
            "image.result",
            channel,
            kind,
            precision,
            default_mask_for_kind(kind),
        ));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::asm::{self, op};
    use crate::buffer::tests::{cases, synthetic_witness};
    use crate::manifest::{guest32_on_radv64, manifest};
    use vesuvite_shader::gfx10::Encoding;

    #[test]
    fn frozen_explicit_lod_sample_has_literal_static_sampler_and_table_load() {
        let frozen = frozen_vectors().sampler;
        let entry = manifest().by_key(&frozen.key).unwrap();
        let witness = synthetic_witness(entry, Encoding::Mimg, |_| frozen.tested.to_vec());
        for id in cases(entry.id) {
            let case = emit_mimg_case(id, &witness).unwrap();
            let at = case.target_pc / 4;
            assert_eq!(case.code[at..at + 2], frozen.tested);
            assert_eq!(
                case.code[at - 11..at - 9],
                asm::smem(3, 24, 8, 0, asm::NULL)
            );
            assert_eq!(case.code[at - 9], asm::sopp(op::S_WAITCNT, 0));
            let expected = if id.variant == VariantId::Directed {
                frozen.sampler
            } else {
                SAMPLER_POINT_POINT_CLAMP
            };
            assert_eq!(case.resources.samplers[0].words, expected);
            for (i, word) in expected.into_iter().enumerate() {
                assert_eq!(
                    case.code[at - 8 + 2 * i..at - 6 + 2 * i],
                    [asm::sop1(op::S_MOV_B32, 32 + i as u32, asm::LITERAL), word]
                );
            }
            verify_static_sampler(&parse(&case.container).unwrap(), expected, true).unwrap();
            let image = &case.resources.images[0];
            assert_eq!(image.format, ImageFormat::R32Sfloat);
            let lod_words = &case.resources.buffers[1].init_bytes[512..768];
            if id.variant == VariantId::Directed {
                assert_eq!(image.mips, 3);
                assert_eq!(image.canonical_texels.len(), (256 + 64 + 16) * 4);
                let expected_lod: Vec<u8> = std::iter::repeat_n(1.0f32.to_bits(), 64)
                    .flat_map(u32::to_le_bytes)
                    .collect();
                assert_eq!(lod_words, expected_lod.as_slice());
            } else {
                assert_eq!(image.mips, 1);
                assert_eq!(
                    image.canonical_texels,
                    frozen
                        .texels
                        .into_iter()
                        .flat_map(f32::to_le_bytes)
                        .collect::<Vec<_>>()
                );
                assert_eq!(lod_words, &[0u8; 256]);
            }
        }
    }

    fn witness(entry: &ManifestEntry) -> Witness {
        let has = |token: &str| entry.key.modifiers.iter().any(|m| m == token);
        let dim = ["1D", "2D", "3D", "CUBE", "1D_ARRAY", "2D_ARRAY"]
            .iter()
            .position(|&d| has(d))
            .unwrap();
        let dmask = entry
            .key
            .modifiers
            .iter()
            .find_map(|m| m.strip_prefix("dmask"))
            .unwrap();
        let mask = u32::from_str_radix(dmask, 16).unwrap();
        synthetic_witness(entry, Encoding::Mimg, |opcode| {
            let mut w0 = 0xf000_0000
                | ((opcode & 0x7f) << 18)
                | (opcode >> 7)
                | (mask << 8)
                | ((dim as u32) << 3);
            for (token, bit) in [
                ("nsa", 1),
                ("dlc", 7),
                ("unorm", 12),
                ("glc", 13),
                ("r128", 15),
                ("tfe", 16),
                ("lwe", 17),
                ("slc", 25),
            ] {
                w0 |= u32::from(has(token)) << bit;
            }
            let w1 = 0x0082_1404 | u32::from(has("a16")) << 30 | u32::from(has("d16")) << 31;
            let mut w = vec![w0, w1];
            if has("nsa") {
                w.push(0x100e_0c0a);
            }
            w
        })
    }

    #[test]
    fn every_compute_image_cell_preserves_modifiers_and_observes_live_components() {
        let mut count = 0;
        let mut wide = 0;
        let mut gather4 = 0;
        for entry in manifest()
            .entries()
            .iter()
            .filter(|e| e.key.encoding == CensusEncoding::Mimg && e.route == Route::Compute)
        {
            count += 1;
            let w = witness(entry);
            let name = w.key.name.as_str();
            let glc = w.words[0] & (1 << 13) != 0;
            let mask = w.words[0] >> 8 & 15;
            let d16 = w.words[1] & (1 << 31) != 0;
            let is_gather4 = name.starts_with("image_gather4");
            let sampled = name.starts_with("image_sample") || is_gather4;
            let is_wide = name == "image_atomic_umax" && mask == 3;
            wide += usize::from(is_wide);
            gather4 += usize::from(is_gather4);
            for id in cases(entry.id) {
                let c = emit_mimg_case(id, &w).unwrap_or_else(|e| panic!("{:?}: {e}", w.key));
                let image = &c.resources.images[0];
                let at = c.target_pc / 4;
                assert_eq!(c.key, w.key);
                assert_eq!(c.code[at], w.words[0]);
                assert_eq!(c.code[at + 1] >> 30, w.words[1] >> 30);
                assert_eq!(c.code[at + w.words.len()], asm::sopp(op::S_WAITCNT, 0));
                if w.words.len() > 2 {
                    assert_eq!(c.code[at + 2] & 255, 10);
                }
                assert_eq!(c.resources.samplers.len(), usize::from(sampled));
                if guest32_on_radv64(entry) {
                    assert!(c.observations.iter().all(|o| {
                        o.region != RegionName::Output
                            || !(FLAGS_OFFSET..TAGS_OFFSET)
                                .contains(&(o.byte_offset % LANE_RECORD_BYTES))
                    }));
                }
                assert_eq!(image.format == ImageFormat::R64Uint, is_wide);
                assert_eq!(image.format == ImageFormat::D32Sfloat, name.contains("_c_"));
                if image.storage {
                    assert!(image.readback);
                    assert!(
                        c.observations
                            .iter()
                            .any(|o| o.region == RegionName::MutableImage(image.id))
                    );
                    let returned = c
                        .observations
                        .iter()
                        .filter(|o| o.id.starts_with("image.atomic."))
                        .count();
                    assert_eq!(
                        returned,
                        if glc {
                            if is_wide { 128 } else { 64 }
                        } else {
                            0
                        }
                    );
                } else {
                    let channels = if name.starts_with("image_gather4") {
                        4
                    } else {
                        mask.count_ones() as usize
                    };
                    let results: Vec<_> = c
                        .observations
                        .iter()
                        .filter(|o| o.id == "image.result")
                        .collect();
                    assert_eq!(results.len(), 64 * channels);
                    let linear = sampled
                        && !is_gather4
                        && id.variant == VariantId::Directed
                        && !name.contains("_c_");
                    for r in results {
                        if is_gather4 {
                            assert_eq!(r.precision, PrecisionRule::ExactBits);
                        }
                        assert_eq!(r.precision == PrecisionRule::FilteredLinearMimg3Ulp, linear);
                        if d16 {
                            assert_eq!(
                                r.mask,
                                if r.component % 2 == 0 {
                                    0xffff
                                } else {
                                    0xffff_0000
                                }
                            );
                            assert_eq!(
                                r.byte_offset % LANE_RECORD_BYTES,
                                VGPR_OFFSET + 4 * u32::from(r.component / 2)
                            );
                        }
                    }
                }
            }
        }
        assert_eq!((count, wide, gather4), (293, 3, 25));
    }
}
