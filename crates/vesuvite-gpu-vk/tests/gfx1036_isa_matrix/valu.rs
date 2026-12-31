use vesuvite_shader::gfx10::{Encoding, Fields, Instruction, Operand, Valu};

use super::asm::{EXEC_LO, LITERAL, M0, VCC_LO, int, op, v};
use super::capture;
use super::control::{alu_template, begin, complete, invalid};
use super::inputs::{self, MAX_LANES};
use super::kernel_gen::{
    KernelBuilder, build_input_load_v, build_seed_sgpr_sentinel, build_seed_vgpr_sentinel,
};
use super::types::{
    Case, CaseId, CensusEncoding, Failure, PrecisionRule, ValueKind, VariantId, Wave, Witness,
    frozen_vectors,
};

const DIRECTED_MASK: u64 = 0xd6b5_9e73_b6cd_6db6;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Input {
    Bits,
    Half,
    Float,
    Double,
    Wide,
    Shift,
    Class,
}

fn input_class(name: &str, fields: &Valu, i: usize) -> Input {
    if i == 1 && name.contains("_class_") {
        return Input::Class;
    }
    if name.starts_with("v_fma_mix") {
        return if fields.opsel_hi & (1 << i) != 0 {
            Input::Half
        } else {
            Input::Float
        };
    }
    if name == "v_cvt_pk_u8_f32" && i != 0 {
        return Input::Bits;
    }
    if i == 0 && (name.contains("shlrev") || name.contains("shrrev")) && !name.starts_with("v_pk_")
    {
        return Input::Shift;
    }
    match name.rsplit('_').next() {
        Some("f16") => Input::Half,
        Some("f32") => Input::Float,
        Some("f64") => Input::Double,
        Some("b64" | "u64" | "i64") => Input::Wide,
        _ => Input::Bits,
    }
}

fn literal(class: Input, variant: VariantId) -> u32 {
    let directed = variant == VariantId::Directed;
    match class {
        Input::Float => {
            if directed {
                inputs::F32_NEG_ZERO
            } else {
                0x3fa0_0000
            }
        }
        Input::Half => {
            if directed {
                0x7e55_8000
            } else {
                0x3900_3d00
            }
        }
        Input::Double => {
            if directed {
                0x8000_0000
            } else {
                0x3ff4_0000
            }
        }
        Input::Class => {
            if directed {
                0x303
            } else {
                0x0cc
            }
        }
        Input::Shift => {
            if directed {
                31
            } else {
                5
            }
        }
        Input::Bits | Input::Wide => {
            if directed {
                0x8000_0001
            } else {
                0x1357_9bdf
            }
        }
    }
}

fn source_code(name: &str, i: usize, wide: bool) -> u32 {
    match (name, i) {
        ("v_writelane_b32", 0) => 38,
        ("v_readlane_b32" | "v_writelane_b32", 1) => 39,
        ("v_permlane16_b32" | "v_permlanex16_b32", 1 | 2) => 37 + i as u32,
        (_, 2) if name == "v_cndmask_b32" || name.ends_with("_co_ci_u32") => VCC_LO,
        _ => v(8 + i as u32 * if wide { 2 } else { 1 }),
    }
}

fn retarget(id: CaseId, inst: &mut Instruction, fields: &Valu) -> Result<(), Failure> {
    let name = inst.name().unwrap_or_default();
    let wide = name.ends_with("64");
    let dst = match fields.dst {
        Some(Operand::Scalar { .. }) if name.starts_with("v_cmpx_") => EXEC_LO,
        Some(Operand::Scalar { .. }) => 36,
        _ => 32,
    };
    let words = &mut inst.words;
    match inst.encoding {
        Encoding::Vop1 | Encoding::Vop2 | Encoding::Vopc => {
            if inst.encoding != Encoding::Vopc {
                words[0] = (words[0] & !(0xff << 17)) | dst << 17;
            }
            if inst.encoding != Encoding::Vop1 {
                let reg = source_code(name, 1, wide) - 256;
                words[0] = (words[0] & !(0xff << 9)) | reg << 9;
            }
            if words[0] & 0x1ff != LITERAL {
                words[0] = (words[0] & !0x1ff) | v(8);
            }
            if words.len() == 2 {
                // The AK/MK forms carry a literal even without a literal source selector.
                words[1] = literal(input_class(name, fields, 0), id.variant);
            }
        }
        Encoding::Vop3 | Encoding::Vop3p => {
            words[0] = (words[0] & !0xff) | dst;
            if fields.carry.is_some() {
                words[0] = (words[0] & !(0x7f << 8)) | (36 << 8);
            }
            for i in 0..3 {
                let shift = 9 * i;
                if words[1] >> shift & 0x1ff == LITERAL {
                    words[2] = literal(input_class(name, fields, i), id.variant);
                    continue;
                }
                let code = if i < fields.src.len() {
                    source_code(name, i, wide)
                } else {
                    int(0)
                };
                words[1] = (words[1] & !(0x1ff << shift)) | code << shift;
            }
        }
        _ => return Err(invalid(id, "unexpected VALU encoding")),
    }
    Ok(())
}

fn result_kind(name: &str, fields: &Valu) -> ValueKind {
    use ValueKind::*;
    if name.starts_with("v_pk_") || name == "v_pack_b32_f16" {
        return Float16Pair;
    }
    let ty = if let Some(rest) = name.strip_prefix("v_cvt_") {
        rest.split('_').next()
    } else {
        name.rsplit('_').next()
    };
    match ty {
        Some("f16" | "b16" | "i16" | "u16") => {
            if name == "v_fma_mixhi_f16"
                || fields.opsel & 8 != 0
                || fields.sdwa.is_some_and(|s| s.dst_sel == 5)
            {
                Float16Hi
            } else {
                Float16Lo
            }
        }
        Some("f32") => Float32,
        Some("f64") => Float64,
        Some("b64" | "u64" | "i64") => Bits64,
        _ => Bits32,
    }
}

fn load(b: &mut KernelBuilder, reg: u8, column: [u32; MAX_LANES]) {
    let col = b.add_input_column(column);
    build_input_load_v(b, reg, col);
}

fn is_frozen(id: CaseId, w: &Witness) -> bool {
    id.variant == VariantId::Baseline
        && w.key.encoding == CensusEncoding::Vopc
        && w.key.name == "v_cmpx_eq_u32"
        && w.key.modifiers.is_empty()
}

fn column(id: CaseId, w: &Witness, fields: &Valu, i: usize, class: Input) -> [u32; MAX_LANES] {
    let name = w.key.name.as_str();
    let variant = id.variant;
    if is_frozen(id, w) {
        let frozen = frozen_vectors().exec;
        return if i == 0 { frozen.lhs } else { frozen.rhs };
    }
    let trans = PrecisionRule::for_transcendental(name) != PrecisionRule::ExactBits
        || name.starts_with("v_rcp_iflag_")
        || name.starts_with("v_sqrt_");
    if fields.dpp.is_some() || fields.sdwa.is_some() {
        return super::dpp_sdwa::neighbor_column(class, variant, i, trans);
    }
    if name.contains("_co_") && i < 2 {
        let (a, b) = inputs::u32_carry_pair(variant);
        return if i == 0 { a } else { b };
    }
    if name.contains("lane") {
        return std::array::from_fn(|lane| 0x7351_0000 | lane as u32);
    }
    let mut col = match class {
        Input::Float if trans => inputs::f32_transcendental_column(variant),
        Input::Float => inputs::f32_column(variant, i),
        Input::Half if trans => inputs::f16_transcendental_packed_column(variant),
        Input::Half => inputs::f16_packed_column(variant, i),
        Input::Shift => inputs::u32_shift_column(variant),
        Input::Class => std::array::from_fn(|lane| 1 << (lane % 10)),
        Input::Bits => inputs::u32_column(variant, i),
        Input::Double | Input::Wide => unreachable!("wide inputs use pairs"),
    };
    if name.starts_with("v_cmp") && !name.contains("_class_") && fields.src.len() == 2 {
        let other = fields.src[1 - i];
        let counterpart = match (other, i, class) {
            (Operand::Literal(bits), _, _) => [bits; MAX_LANES],
            (_, 0, _) => return col,
            (_, _, Input::Float) => inputs::f32_column(variant, 0),
            (_, _, Input::Half) => inputs::f16_packed_column(variant, 0),
            _ => inputs::u32_column(variant, 0),
        };
        for lane in (2..MAX_LANES).step_by(4) {
            col[lane] = counterpart[lane];
        }
    }
    if trans && variant == VariantId::Baseline && fields.neg & 1 != 0 && fields.abs & 1 == 0 {
        for x in &mut col {
            *x ^= 0x8000_0000;
        }
    }
    col
}

fn seed_sources(b: &mut KernelBuilder, id: CaseId, w: &Witness, fields: &Valu) {
    let name = w.key.name.as_str();
    let directed = id.variant == VariantId::Directed;
    for (i, src) in fields.src.iter().enumerate() {
        let class = input_class(name, fields, i);
        match *src {
            Operand::Vector { reg, dwords: 2 } => {
                let mut pairs = if class == Input::Double {
                    inputs::f64_pair_column(id.variant, i)
                } else {
                    inputs::u64_pair_column(id.variant, i)
                };
                if i == 1 && name.starts_with("v_cmp") {
                    let lhs = inputs::u64_pair_column(id.variant, 0);
                    for lane in (2..MAX_LANES).step_by(4) {
                        pairs[lane] = lhs[lane];
                    }
                }
                let (lo, hi) = b.add_input_pair(&pairs);
                build_input_load_v(b, reg, lo);
                build_input_load_v(b, reg + 1, hi);
            }
            Operand::Vector { reg, .. } => load(b, reg, column(id, w, fields, i, class)),
            Operand::Scalar {
                code: code @ 38..=39,
                ..
            } => {
                let value = match (name, i) {
                    ("v_writelane_b32", 0) => 0x89ab_cdef,
                    ("v_readlane_b32" | "v_writelane_b32", 1) => {
                        if directed {
                            id.guest.lanes() - 1
                        } else {
                            5
                        }
                    }
                    ("v_permlane16_b32" | "v_permlanex16_b32", 1) => {
                        if directed {
                            0xc3a5_1f08
                        } else {
                            0x89ab_cdef
                        }
                    }
                    ("v_permlane16_b32" | "v_permlanex16_b32", 2) => {
                        if directed {
                            0x2b7e_d964
                        } else {
                            0x0123_4567
                        }
                    }
                    _ => literal(class, id.variant),
                };
                b.s_mov_lit(code.into(), value);
            }
            _ => {}
        }
    }
}

fn seed_destinations(b: &mut KernelBuilder, id: CaseId, w: &Witness, fields: &Valu) {
    let name = w.key.name.as_str();
    for dst in fields.dst.into_iter().chain(fields.carry) {
        match dst {
            Operand::Scalar { code: 36, dwords } => {
                for reg in 36..36 + dwords {
                    build_seed_sgpr_sentinel(b, reg);
                }
            }
            Operand::Vector { reg, dwords } => {
                for r in reg..reg + dwords {
                    build_seed_vgpr_sentinel(b, r);
                }
            }
            _ => {}
        }
    }
    if name.starts_with("v_cmpx_") {
        if is_frozen(id, w) {
            b.v_mov_lit(32, frozen_vectors().exec.inactive_destination);
        } else {
            build_seed_vgpr_sentinel(b, 32);
        }
    }
    if name.starts_with("v_movrel") {
        for k in 1..8 {
            build_seed_vgpr_sentinel(b, 8 + k);
            build_seed_vgpr_sentinel(b, 32 + k);
        }
        let index = if id.variant == VariantId::Directed {
            3
        } else {
            1
        };
        b.sop1(op::S_MOV_B32, M0, int(index)).sopp(0, 1);
    }
}

fn store_results(b: &mut KernelBuilder, id: CaseId, name: &str, fields: &Valu, exec: u64) {
    use PrecisionRule::ExactBits;
    use ValueKind::*;
    if name.starts_with("v_cmpx_") {
        b.emit_store_vgpr_slot(0, 32)
            .observe_vgpr(0, "cmpx.active", Bits32, ExactBits);
        return;
    }
    if name.starts_with("v_movreld") || name.starts_with("v_movrelsd") {
        for k in 0..8 {
            b.emit_store_vgpr_slot(k, 32 + k).observe_vgpr(
                k,
                &format!("relative.{k}"),
                Bits32,
                ExactBits,
            );
        }
        return;
    }
    for dst in fields.dst.into_iter().chain(fields.carry) {
        match dst {
            Operand::Vector { reg, dwords } => {
                for k in 0..dwords {
                    b.emit_store_vgpr_slot(k, reg + k);
                }
                let kind = result_kind(name, fields);
                let precision = PrecisionRule::for_transcendental(name);
                let mut observations = capture::observe_vgpr(0, "vector.result", kind, precision);
                for obs in &mut observations {
                    if exec & (1 << (u32::from(obs.lane) % id.guest.lanes())) == 0 {
                        obs.precision = ExactBits;
                    }
                }
                b.push_observations(observations);
                if name == "v_swap_b32" {
                    b.emit_store_vgpr_slot(1, 8)
                        .observe_vgpr(1, "swap.source", Bits32, ExactBits);
                }
            }
            Operand::Scalar { code: 36, dwords } => {
                let (field, kind) = if name.starts_with("v_read") {
                    ("lane.value", Bits32)
                } else {
                    let field = if fields.carry.is_some() {
                        "vector.carry"
                    } else {
                        "compare.mask"
                    };
                    (field, if dwords == 2 { Mask64 } else { Mask32 })
                };
                b.emit_store_sgprs(&[36, 37][..usize::from(dwords)])
                    .observe_sgpr(0, field, kind, ExactBits);
            }
            _ => {}
        }
    }
}

pub(super) fn emit_vector(
    id: CaseId,
    witness: &Witness,
    inst: Instruction,
) -> Result<Case, Failure> {
    let Fields::Valu(fields) = inst.fields(id.guest == Wave::W64) else {
        return Err(invalid(id, "expected VALU operands"));
    };
    let mut b = begin(id);
    let name = witness.key.name.as_str();
    seed_sources(&mut b, id, witness, &fields);
    seed_destinations(&mut b, id, witness, &fields);
    let accumulate = name.starts_with("v_mac_") || name.starts_with("v_fmac_");
    if accumulate {
        let acc = if name.ends_with("_f16") {
            inputs::f16_packed_column(id.variant, 2)
        } else {
            inputs::f32_column(id.variant, 2)
        };
        load(&mut b, 33, acc);
    }
    let directed = id.variant == VariantId::Directed;
    let exec = if directed {
        DIRECTED_MASK & id.guest.full_mask()
    } else {
        id.guest.full_mask()
    };
    b.s_set_vcc(if directed {
        inputs::EXEC_W64_SPARSE_A
    } else {
        inputs::EXEC_W64_ALT_ODD
    })
    .s_set_scc(directed)
    .s_set_exec(exec);
    if accumulate {
        b.vop1(op::V_MOV_B32, 32, v(33));
    }
    b.mark_target_pc();
    b.emit_words(&inst.words).emit_capture_flags();
    if name.starts_with("v_cmpx_") {
        b.vop1(
            op::V_MOV_B32,
            32,
            if is_frozen(id, witness) { v(8) } else { int(1) },
        );
    }
    b.emit_restore_exec();
    store_results(&mut b, id, name, &fields, exec);
    let coverage = if super::types::raw_isa_unsupported_on_gfx1036(&witness.key).is_some() {
        "gfx1036_removed_rdna1_opcode"
    } else {
        "exact"
    };
    complete(b, id, witness, coverage)
}

pub fn emit_valu_case(id: CaseId, witness: &Witness) -> Result<Case, Failure> {
    let mut inst = alu_template(id, witness)?;
    let Fields::Valu(fields) = inst.fields(id.guest == Wave::W64) else {
        return Err(invalid(id, "expected VALU witness"));
    };
    if fields.sdwa.is_some() || fields.dpp.is_some() {
        return Err(invalid(
            id,
            "extended VALU witness requires the DPP/SDWA emitter",
        ));
    }
    retarget(id, &mut inst, &fields)?;
    emit_vector(id, witness, inst)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::asm;
    use crate::control::tests::{fixture, ids};
    use crate::kernel_gen::INPUT_BUFFER_ID;

    #[test]
    fn frozen_cmpx_snapshot_precedes_lane_write_and_exec_restore() {
        let frozen = frozen_vectors().exec;
        let w = fixture(&frozen.tested);
        for id in ids(&w).filter(|id| id.variant == VariantId::Baseline) {
            let case = emit_valu_case(id, &w).unwrap();
            let pc = case.target_pc / 4;
            assert_eq!(case.code[pc], frozen.tested[0]);
            let input = case
                .resources
                .buffers
                .iter()
                .find(|buf| buf.id == INPUT_BUFFER_ID)
                .unwrap();
            let expected: Vec<_> = frozen
                .lhs
                .into_iter()
                .chain(frozen.rhs)
                .flat_map(u32::to_le_bytes)
                .collect();
            assert_eq!(input.init_bytes, expected);
            assert!(case.code[..pc].contains(&frozen.inactive_destination));
            let mut expected_tail = Vec::new();
            capture::emit_capture_flags(&mut expected_tail, id.guest, false);
            expected_tail.push(asm::vop1(op::V_MOV_B32, 32, v(8)));
            capture::emit_restore_exec(&mut expected_tail, id.guest, false);
            assert!(case.code[pc + 1..].starts_with(&expected_tail));
            assert_eq!(
                case.observations
                    .iter()
                    .filter(|o| o.id == "cmpx.active")
                    .count(),
                MAX_LANES
            );
            assert!(
                case.observations
                    .iter()
                    .any(|o| o.id == "flags.exec" && o.mask == id.guest.full_mask())
            );
        }
    }

    #[test]
    fn vop3b_captures_vector_and_wave_sized_carry() {
        let w = fixture(&asm::vop3b(
            op::V3_ADD_CO_U32,
            1,
            4,
            v(2),
            v(3),
            int(0),
            false,
        ));
        for id in ids(&w) {
            let case = emit_valu_case(id, &w).unwrap();
            let pc = case.target_pc / 4;
            assert_eq!(
                &case.code[pc..pc + 2],
                &asm::vop3b(op::V3_ADD_CO_U32, 32, 36, v(8), v(9), int(0), false)
            );
            assert_eq!(
                case.observations
                    .iter()
                    .filter(|o| o.id == "vector.result")
                    .count(),
                MAX_LANES
            );
            assert_eq!(
                case.observations
                    .iter()
                    .filter(|o| o.id == "vector.carry" && o.mask == id.guest.full_mask())
                    .count(),
                capture::wave_rep_lanes(id.guest).len()
            );
        }
    }

    #[test]
    fn wide_sources_and_destination_use_aligned_pairs() {
        let w = fixture(&asm::vop3(0x164, 2, v(4), v(6), int(0)));
        for id in ids(&w) {
            let case = emit_valu_case(id, &w).unwrap();
            let pc = case.target_pc / 4;
            assert_eq!(
                &case.code[pc..pc + 2],
                &asm::vop3(0x164, 32, v(8), v(10), int(0))
            );
            assert_eq!(
                case.observations
                    .iter()
                    .filter(|o| o.kind == ValueKind::Float64)
                    .count(),
                MAX_LANES
            );
        }
    }

    #[test]
    fn fma_literal_replaces_payload_only_and_preserves_modifier_bits() {
        let [a, b] = asm::vop3_mod(op::V3_FMA_F32, 5, v(0), LITERAL, v(7), 1, 2, 0, 0, false);
        let w = fixture(&[a, b, 0xdead_beef]);
        for id in ids(&w) {
            let case = emit_valu_case(id, &w).unwrap();
            let pc = case.target_pc / 4;
            assert_eq!(
                &case.code[pc..pc + 2],
                &asm::vop3_mod(op::V3_FMA_F32, 32, v(8), LITERAL, v(10), 1, 2, 0, 0, false)
            );
            assert_eq!(case.code[pc + 2], literal(Input::Float, id.variant));
        }
    }

    #[test]
    fn implicit_ak_payload_is_controlled_even_without_a_lit_token() {
        let w = fixture(&[asm::vop2(0x21, 1, v(2), 3), 0xfeed_face]);
        assert!(w.key.modifiers.is_empty());
        for id in ids(&w) {
            let case = emit_valu_case(id, &w).unwrap();
            let pc = case.target_pc / 4;
            assert_eq!(case.code[pc], asm::vop2(0x21, 32, v(8), 9));
            assert_eq!(case.code[pc + 1], literal(Input::Float, id.variant));
        }
    }

    #[test]
    fn packed_fma_keeps_both_half_selects_and_negations() {
        let w = fixture(&[
            0xcc0e_0301,
            (5 << 29) | (1 << 27) | (v(4) << 18) | (v(3) << 9) | v(2),
        ]);
        for id in ids(&w) {
            let case = emit_valu_case(id, &w).unwrap();
            let pc = case.target_pc / 4;
            assert_eq!(case.code[pc], 0xcc0e_0320);
            assert_eq!(
                case.code[pc + 1],
                (5 << 29) | (1 << 27) | (v(10) << 18) | (v(9) << 9) | v(8)
            );
            assert_eq!(
                case.observations
                    .iter()
                    .filter(|o| o.kind == ValueKind::Float16Pair
                        && o.precision == PrecisionRule::ExactBits)
                    .count(),
                MAX_LANES
            );
        }
    }

    #[test]
    fn transcendental_tolerance_never_applies_to_inactive_lanes_or_non_allowlisted() {
        for (opcode, expects_tol) in [(0x2a, true), (0x2b, true), (0x05, false)] {
            let w = fixture(&[asm::vop1(opcode, 2, v(4))]);
            for id in ids(&w) {
                let case = emit_valu_case(id, &w).unwrap();
                for obs in case.observations.iter().filter(|o| o.id == "vector.result") {
                    let enabled = id.variant == VariantId::Baseline
                        || DIRECTED_MASK & (1 << (u32::from(obs.lane) % id.guest.lanes())) != 0;
                    assert_eq!(
                        obs.precision != PrecisionRule::ExactBits,
                        enabled && expects_tol
                    );
                }
            }
        }
    }

    #[test]
    fn removed_rdna1_encodings_are_pinned_across_manifest() {
        use std::collections::BTreeMap;

        use crate::manifest::manifest;
        use crate::types::{Route, raw_isa_unsupported_on_gfx1036};

        let mut counts: BTreeMap<(CensusEncoding, &str), usize> = BTreeMap::new();
        let mut legacy_count = 0usize;
        for entry in manifest().entries() {
            if entry.key.name == "v_mad_legacy_f32" {
                assert_eq!(raw_isa_unsupported_on_gfx1036(&entry.key), None);
                legacy_count += 1;
            }
            if raw_isa_unsupported_on_gfx1036(&entry.key).is_some() {
                assert_eq!(entry.route, Route::Compute);
                *counts
                    .entry((entry.key.encoding, entry.key.name.as_str()))
                    .or_default() += 1;
            }
        }
        assert_eq!(counts.values().sum::<usize>(), 24);
        assert_eq!(
            counts,
            BTreeMap::from([
                ((CensusEncoding::Vop2, "v_mac_f32"), 2),
                ((CensusEncoding::Vop3, "v_mac_f32"), 9),
                ((CensusEncoding::Vop2, "v_madak_f32"), 1),
                ((CensusEncoding::Vop3, "v_mad_f32"), 12),
            ])
        );
        assert_eq!(legacy_count, 8);

        for words in [
            vec![asm::vop2(0x1f, 1, v(2), 3)],
            asm::vop3(0x11f, 1, v(2), v(3), int(0)).to_vec(),
            vec![asm::vop2(0x21, 1, v(2), 3), 0x3f80_0000],
            asm::vop3(0x141, 1, v(2), v(3), v(4)).to_vec(),
        ] {
            let w = fixture(&words);
            for id in ids(&w) {
                let case = emit_valu_case(id, &w).unwrap();
                assert_eq!(case.coverage_kind, "gfx1036_removed_rdna1_opcode");
                assert_eq!(case.key, w.key);
                assert_eq!(case.representative.opcode, w.opcode);
            }
        }
        let legacy = fixture(&asm::vop3(0x140, 1, v(2), v(3), v(4)));
        for id in ids(&legacy) {
            let case = emit_valu_case(id, &legacy).unwrap();
            assert_eq!(case.coverage_kind, "exact");
            assert_eq!(case.key, legacy.key);
        }
    }
}
