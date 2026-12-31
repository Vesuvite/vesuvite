use vesuvite_shader::gfx10::{Encoding, Fields};

use super::control::{alu_template, invalid};
use super::inputs::{self, MAX_LANES, pack_f16};
use super::types::{Case, CaseId, Failure, VariantId, Wave, Witness};
use super::valu::{Input, emit_vector};

pub(super) fn neighbor_column(
    class: Input,
    variant: VariantId,
    slot: usize,
    trans: bool,
) -> [u32; MAX_LANES] {
    let directed = variant == VariantId::Directed;
    std::array::from_fn(|lane| {
        let index = ((lane + 17 * slot) % MAX_LANES) as u32;
        let edge = directed && index < 8;
        match class {
            Input::Float if edge => [
                inputs::F32_POS_ZERO,
                inputs::F32_NEG_ZERO,
                inputs::F32_POS_INF,
                inputs::F32_NEG_INF,
                inputs::F32_POS_QNAN_PAYLOAD1,
                inputs::F32_POS_SUBNORMAL_MIN,
                inputs::F32_MAX_BITS,
                inputs::F32_POS_NORMAL_MIN,
            ][index as usize],
            Input::Float => {
                let x = (index + 1) as f32 / 64.0;
                if slot == 0 {
                    x.to_bits()
                } else {
                    (1.25 - x).to_bits()
                }
            }
            Input::Half if edge => {
                let edges = [
                    inputs::F16_POS_ZERO,
                    inputs::F16_NEG_ZERO,
                    inputs::F16_POS_INF,
                    inputs::F16_NEG_INF,
                    inputs::F16_POS_QNAN_PAYLOAD,
                    inputs::F16_POS_SUBNORMAL_MIN,
                    inputs::F16_MAX_BITS,
                    inputs::F16_POS_NORMAL_MIN,
                ];
                pack_f16(edges[index as usize], edges[7 - index as usize])
            }
            Input::Half => {
                let k = index as u16;
                let sign = if !trans && slot == 1 { 0x8000 } else { 0 };
                pack_f16(sign | (0x3400 + k * 23), 0x4100 - k * 13)
            }
            _ if edge => [
                0,
                1,
                31,
                32,
                0x8000_0000,
                0x7fff_ffff,
                0xffff_0000,
                u32::MAX,
            ][index as usize],
            _ => (index * 0x0101_0101) ^ if directed { 0x80ff_7f00 } else { 0x6123_48b5 },
        }
    })
}

pub fn emit_dpp_sdwa_case(id: CaseId, witness: &Witness) -> Result<Case, Failure> {
    let mut inst = alu_template(id, witness)?;
    let Fields::Valu(fields) = inst.fields(id.guest == Wave::W64) else {
        return Err(invalid(id, "expected extended VALU witness"));
    };
    if fields.sdwa.is_none() && fields.dpp.is_none() {
        return Err(invalid(id, "missing DPP/SDWA extension"));
    }
    let [base, ext] = inst.words.as_mut_slice() else {
        return Err(invalid(id, "invalid DPP/SDWA length"));
    };
    if inst.encoding != Encoding::Vopc {
        *base = (*base & !(0xff << 17)) | (32 << 17);
    }
    if inst.encoding != Encoding::Vop1 {
        *base = (*base & !(0xff << 9)) | (9 << 9);
    }
    *ext = (*ext & !0xff) | 8;
    if fields.sdwa.is_some() {
        // S0/S1 are operand-class bits. Leaving them set would read reserved s8/s9.
        *ext &= !(1 << 23);
        if inst.encoding != Encoding::Vop1 {
            *ext &= !(1 << 31);
        }
        if inst.encoding == Encoding::Vopc && *ext & (1 << 15) != 0 {
            *ext = (*ext & !(0x7f << 8)) | (36 << 8);
        }
    }
    emit_vector(id, witness, inst)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::asm::{self, op};
    use crate::control::tests::{fixture, ids};
    use crate::types::{PrecisionRule, ValueKind};

    #[test]
    fn dpp_and_sdwa_preserve_control_fields_and_round_trip_keys() {
        for (selector, ext) in [
            (0xfa, asm::dpp_word(49, 0x140, true, 15, 15)),
            (0xfa, asm::dpp_word(49, 0x113, false, 15, 15)),
            (0xe9, 0x0539_7731),
            (0xea, 0x0539_7731),
            (0xf9, 0x0604_0631),
        ] {
            let w = fixture(&[asm::vop2(op::V_ADD_NC_U32, 1, selector, 55), ext]);
            for id in ids(&w) {
                let case = emit_dpp_sdwa_case(id, &w).unwrap();
                assert_eq!(case.key, w.key);
                let pc = case.target_pc / 4;
                assert_eq!(
                    &case.code[pc..pc + 2],
                    &[
                        asm::vop2(op::V_ADD_NC_U32, 32, selector, 9),
                        (ext & !0xff) | 8
                    ]
                );
            }
        }
    }

    #[test]
    fn sdwa_half_write_and_explicit_mask_destination_are_observed() {
        let w = fixture(&[asm::vop1(op::V_CVT_F16_F32, 2, 0xf9), 0x0006_1503]);
        for id in ids(&w) {
            let case = emit_dpp_sdwa_case(id, &w).unwrap();
            assert!(
                case.observations
                    .iter()
                    .any(|o| o.kind == ValueKind::Float16Hi && o.mask == 0xffff_0000)
            );
            assert!(case.observations.iter().any(|o| o.component == 1
                && o.precision == PrecisionRule::ExactBits
                && o.mask == 0xffff));
        }
        let cmp = fixture(&[asm::vopc(op::V_CMP_EQ_U32, 0xf9, 3), 0x0684_8402]);
        for id in ids(&cmp) {
            let case = emit_dpp_sdwa_case(id, &cmp).unwrap();
            assert_eq!(case.code[case.target_pc / 4 + 1], 0x0604_a408);
            assert!(case.observations.iter().any(|o| o.id == "compare.mask"));
        }
    }

    #[test]
    fn neighbor_inputs_distinguish_all_sixty_four_lanes() {
        for class in [Input::Float, Input::Half, Input::Bits, Input::Shift] {
            for variant in [VariantId::Baseline, VariantId::Directed] {
                for slot in 0..2 {
                    let col = neighbor_column(class, variant, slot, false);
                    assert_eq!(
                        col.into_iter()
                            .collect::<std::collections::BTreeSet<_>>()
                            .len(),
                        MAX_LANES
                    );
                }
            }
        }
    }
}
