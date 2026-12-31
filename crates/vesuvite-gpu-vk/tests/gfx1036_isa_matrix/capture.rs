use super::asm::{self, EXEC_HI, EXEC_LO, LITERAL, VCC_HI, VCC_LO, WAIT_ALL, int, neg, op};
use super::types::{
    BufferId, CASE_TAG_OFFSET, COMPLETION_OFFSET, COMPLETION_SENTINEL, EXEC_HI_OFFSET,
    EXEC_LO_OFFSET, EXTRA_OFFSET, GUARD_OFFSET, ImageFormat, ImageId, LANE_RECORD_BYTES,
    LOCAL_ID_OFFSET, Observation, POISON_OFFSET, POISON_SENTINEL, PrecisionRule, RegionName,
    SCC_OFFSET, SGPR_OFFSET, TAGS_OFFSET, VCC_HI_OFFSET, VCC_LO_OFFSET, VGPR_OFFSET, ValueKind,
    Wave,
};

pub const TOTAL_LANES: u16 = 64;
pub const VGPR_SLOTS: u8 = 16;
pub const SGPR_SLOTS: u8 = 16;
pub const TAG_SLOTS: u8 = 4;
pub const EXTRA_SLOTS: u8 = 15;
pub const GUARD_SLOTS: u8 = 4;
pub const GUARD_WORDS: [u32; 4] = [0x6775_6172, 0x645f_3031, 0x645f_3233, 0x5a5a_a5a5];

pub const S_CSELECT_B32: u32 = 0x0a;

pub const S_ROOT_CONST_BASE: u8 = 0;
pub const S_OUT_UAV: u8 = 4;
pub const S_IN_CBV: u8 = 6;
pub const S_GUEST_TABLE: u8 = 8;
pub const S_EXTRA_ROOT_BASE: u8 = 12;
pub const S_OUT_RSRC: u8 = 16;
pub const S_IN_RSRC: u8 = 20;
pub const S_TEST_RSRC: u8 = 24;
pub const S_TEST_SAMPLER: u8 = 32;
pub const S_TEST_OPERAND_BASE: u8 = 36;
pub const S_SNAP_BASE: u8 = 48;
pub const S_SCC_SNAP: u8 = 48;
pub const S_VCC_LO_SNAP: u8 = 49;
pub const S_VCC_HI_SNAP: u8 = 50;
pub const S_EXEC_LO_SNAP: u8 = 51;
pub const S_EXEC_HI_SNAP: u8 = 52;
pub const S_SCRATCH0: u8 = 53;
pub const S_SCRATCH1: u8 = 54;
pub const S_SCRATCH2: u8 = 55;

pub const V_LOCAL_ID: u8 = 0;
pub const V_OUT_OFF: u8 = 1;
pub const V_IN_OFF: u8 = 2;
pub const V_SCRATCH_ADDR: u8 = 3;
pub const V_SCRATCH_DATA: u8 = 4;
pub const V_SCRATCH_TMP: u8 = 5;
pub const V_TEST_OPERAND_BASE: u8 = 8;
pub const V_TEST_RESULT_BASE: u8 = 32;
pub const V_SNAP_BASE: u8 = 48;

pub const fn lane_record_offset(lane: u16, field_offset: u32) -> u32 {
    (lane as u32) * LANE_RECORD_BYTES + field_offset
}

pub const fn vgpr_slot_offset(slot: u8) -> u32 {
    VGPR_OFFSET + (slot as u32) * 4
}

pub const fn sgpr_slot_offset(slot: u8) -> u32 {
    SGPR_OFFSET + (slot as u32) * 4
}

pub const fn tag_slot_offset(slot: u8) -> u32 {
    TAGS_OFFSET + (slot as u32) * 4
}

pub const fn extra_slot_offset(slot: u8) -> u32 {
    EXTRA_OFFSET + (slot as u32) * 4
}

pub const fn guard_slot_offset(slot: u8) -> u32 {
    GUARD_OFFSET + (slot as u32) * 4
}

pub fn wave_rep_lanes(wave: Wave) -> &'static [u16] {
    match wave {
        Wave::W64 => &[0],
        Wave::W32 => &[0, 32],
    }
}

pub const fn value_kind_bytes(kind: ValueKind) -> u32 {
    match kind {
        ValueKind::Bits32
        | ValueKind::Float32
        | ValueKind::Float16Lo
        | ValueKind::Float16Hi
        | ValueKind::Float16Pair
        | ValueKind::Mask32
        | ValueKind::RelocatedAddr => 4,
        ValueKind::Bits64 | ValueKind::Float64 | ValueKind::Mask64 => 8,
    }
}

pub const fn default_mask_for_kind(kind: ValueKind) -> u64 {
    match kind {
        ValueKind::Bits32
        | ValueKind::Float32
        | ValueKind::Float16Pair
        | ValueKind::Mask32
        | ValueKind::RelocatedAddr => u32::MAX as u64,
        ValueKind::Float16Lo => 0x0000_ffff,
        ValueKind::Float16Hi => 0xffff_0000,
        ValueKind::Bits64 | ValueKind::Float64 | ValueKind::Mask64 => u64::MAX,
    }
}

pub const fn image_format_texel_bytes(format: ImageFormat) -> u32 {
    match format {
        ImageFormat::R32Uint | ImageFormat::R32Sfloat | ImageFormat::D32Sfloat => 4,
        ImageFormat::R64Uint | ImageFormat::Rgba16Sfloat => 8,
        ImageFormat::Rgba32Sfloat | ImageFormat::Rgba32Uint => 16,
    }
}

pub fn init_output_buffer(lanes: u32) -> Vec<u8> {
    let total = (lanes * LANE_RECORD_BYTES) as usize;
    let mut bytes = Vec::with_capacity(total);
    let poison = POISON_SENTINEL.to_le_bytes();
    let poison_words = (GUARD_OFFSET / 4) as usize;
    for _ in 0..lanes {
        for _ in 0..poison_words {
            bytes.extend_from_slice(&poison);
        }
        for word in GUARD_WORDS {
            bytes.extend_from_slice(&word.to_le_bytes());
        }
    }
    bytes
}

fn emit_out_store_v(code: &mut Vec<u32>, vreg: u8, field_offset: u32) {
    debug_assert!(field_offset + 4 <= LANE_RECORD_BYTES);
    code.extend_from_slice(&asm::global(
        op::GLOBAL_STORE_DWORD,
        u32::from(vreg),
        u32::from(V_OUT_OFF),
        u32::from(S_OUT_UAV),
        field_offset as i32,
    ));
}

fn emit_out_store_s(code: &mut Vec<u32>, sreg: u8, field_offset: u32) {
    code.push(asm::vop1(
        op::V_MOV_B32,
        u32::from(V_SCRATCH_DATA),
        u32::from(sreg),
    ));
    emit_out_store_v(code, V_SCRATCH_DATA, field_offset);
}

fn emit_out_store_imm(code: &mut Vec<u32>, value: u32, field_offset: u32) {
    code.push(asm::vop1(op::V_MOV_B32, u32::from(V_SCRATCH_DATA), LITERAL));
    code.push(value);
    emit_out_store_v(code, V_SCRATCH_DATA, field_offset);
}

pub fn emit_prologue(code: &mut Vec<u32>, case_tag: u32, wave: Wave, lane_local: bool) {
    code.push(asm::vop2(
        op::V_LSHLREV_B32,
        u32::from(V_OUT_OFF),
        int(8),
        u32::from(V_LOCAL_ID),
    ));
    code.push(asm::vop2(
        op::V_LSHLREV_B32,
        u32::from(V_IN_OFF),
        int(2),
        u32::from(V_LOCAL_ID),
    ));
    emit_out_store_imm(code, case_tag, CASE_TAG_OFFSET);
    emit_out_store_v(code, V_LOCAL_ID, LOCAL_ID_OFFSET);
    if !lane_local {
        // Seed SCC and VCC deterministically so flag snapshots never read undef.
        code.push(asm::sopc(op::S_CMP_EQ_U32, int(0), int(1)));
        match wave {
            Wave::W64 => code.push(asm::sop1(op::S_MOV_B64, VCC_LO, int(0))),
            Wave::W32 => code.push(asm::sop1(op::S_MOV_B32, VCC_LO, int(0))),
        }
    }
}

pub fn emit_capture_flags(code: &mut Vec<u32>, wave: Wave, lane_local: bool) {
    if lane_local {
        return;
    }
    // Capture SCC first before any subsequent instruction can alter SCC.
    code.push(asm::sop2(
        S_CSELECT_B32,
        u32::from(S_SCC_SNAP),
        int(1),
        int(0),
    ));
    code.push(asm::sop1(op::S_MOV_B32, u32::from(S_VCC_LO_SNAP), VCC_LO));
    if wave == Wave::W64 {
        code.push(asm::sop1(op::S_MOV_B32, u32::from(S_VCC_HI_SNAP), VCC_HI));
    }
    code.push(asm::sop1(op::S_MOV_B32, u32::from(S_EXEC_LO_SNAP), EXEC_LO));
    if wave == Wave::W64 {
        code.push(asm::sop1(op::S_MOV_B32, u32::from(S_EXEC_HI_SNAP), EXEC_HI));
    }
}

pub fn emit_restore_exec(code: &mut Vec<u32>, wave: Wave, lane_local: bool) {
    if lane_local {
        return;
    }
    match wave {
        Wave::W64 => code.push(asm::sop1(op::S_MOV_B64, EXEC_LO, neg(1))),
        Wave::W32 => code.push(asm::sop1(op::S_MOV_B32, EXEC_LO, neg(1))),
    }
}

pub fn emit_store_vgpr_slot(code: &mut Vec<u32>, slot: u8, vreg: u8) {
    assert!(slot < VGPR_SLOTS, "VGPR slot {slot} >= {VGPR_SLOTS}");
    emit_out_store_v(code, vreg, vgpr_slot_offset(slot));
}

pub fn emit_store_vgprs(code: &mut Vec<u32>, vgprs: &[u8]) {
    assert!(
        vgprs.len() <= usize::from(VGPR_SLOTS),
        "too many VGPR captures ({} > {VGPR_SLOTS})",
        vgprs.len()
    );
    for (slot, &vreg) in vgprs.iter().enumerate() {
        emit_store_vgpr_slot(code, slot as u8, vreg);
    }
}

pub fn emit_store_sgpr_slot(code: &mut Vec<u32>, slot: u8, sreg: u8) {
    assert!(slot < SGPR_SLOTS, "SGPR slot {slot} >= {SGPR_SLOTS}");
    emit_out_store_s(code, sreg, sgpr_slot_offset(slot));
}

pub fn emit_store_sgprs(code: &mut Vec<u32>, sgprs: &[u8]) {
    assert!(
        sgprs.len() <= usize::from(SGPR_SLOTS),
        "too many SGPR captures ({} > {SGPR_SLOTS})",
        sgprs.len()
    );
    for (slot, &sreg) in sgprs.iter().enumerate() {
        emit_store_sgpr_slot(code, slot as u8, sreg);
    }
}

pub fn emit_store_flags(code: &mut Vec<u32>, wave: Wave, lane_local: bool) {
    if lane_local {
        return;
    }
    emit_out_store_s(code, S_SCC_SNAP, SCC_OFFSET);
    emit_out_store_s(code, S_VCC_LO_SNAP, VCC_LO_OFFSET);
    if wave == Wave::W64 {
        emit_out_store_s(code, S_VCC_HI_SNAP, VCC_HI_OFFSET);
    }
    emit_out_store_s(code, S_EXEC_LO_SNAP, EXEC_LO_OFFSET);
    if wave == Wave::W64 {
        emit_out_store_s(code, S_EXEC_HI_SNAP, EXEC_HI_OFFSET);
    }
}

pub fn emit_store_tag(code: &mut Vec<u32>, slot: u8, vreg: u8) {
    assert!(slot < TAG_SLOTS, "tag slot {slot} >= {TAG_SLOTS}");
    emit_out_store_v(code, vreg, tag_slot_offset(slot));
}

pub fn emit_store_tag_imm(code: &mut Vec<u32>, slot: u8, value: u32) {
    assert!(slot < TAG_SLOTS, "tag slot {slot} >= {TAG_SLOTS}");
    emit_out_store_imm(code, value, tag_slot_offset(slot));
}

pub fn emit_store_extra(code: &mut Vec<u32>, slot: u8, vreg: u8) {
    assert!(slot < EXTRA_SLOTS, "extra slot {slot} >= {EXTRA_SLOTS}");
    emit_out_store_v(code, vreg, extra_slot_offset(slot));
}

pub fn emit_store_extra_sgpr(code: &mut Vec<u32>, slot: u8, sreg: u8) {
    assert!(slot < EXTRA_SLOTS, "extra slot {slot} >= {EXTRA_SLOTS}");
    emit_out_store_s(code, sreg, extra_slot_offset(slot));
}

pub fn emit_store_completion(code: &mut Vec<u32>) {
    code.push(asm::sopp(op::S_WAITCNT, WAIT_ALL));
    emit_out_store_imm(code, COMPLETION_SENTINEL, COMPLETION_OFFSET);
}

pub fn emit_epilogue(code: &mut Vec<u32>) {
    code.push(asm::sopp(op::S_WAITCNT, WAIT_ALL));
    code.push(asm::sopp(op::S_ENDPGM, 0));
}

pub fn observe_header() -> Vec<Observation> {
    let mut out = Vec::with_capacity(usize::from(TOTAL_LANES) * 4);
    for lane in 0..TOTAL_LANES {
        for (id, off) in [
            ("header.case_tag", CASE_TAG_OFFSET),
            ("header.local_id", LOCAL_ID_OFFSET),
            ("header.completion", COMPLETION_OFFSET),
            ("header.poison", POISON_OFFSET),
        ] {
            out.push(Observation {
                id: id.to_owned(),
                region: RegionName::Output,
                byte_offset: lane_record_offset(lane, off),
                lane,
                component: 0,
                kind: ValueKind::Bits32,
                precision: PrecisionRule::ExactBits,
                mask: default_mask_for_kind(ValueKind::Bits32),
            });
        }
    }
    out
}

pub fn observe_vgpr_masked(
    slot: u8,
    id: &str,
    component: u8,
    kind: ValueKind,
    precision: PrecisionRule,
    mask: u64,
) -> Vec<Observation> {
    let slots_needed = value_kind_bytes(kind) / 4;
    assert!(
        u32::from(slot) + slots_needed <= u32::from(VGPR_SLOTS),
        "VGPR slot {slot} width {slots_needed} exceeds {VGPR_SLOTS}"
    );
    let field_offset = vgpr_slot_offset(slot);
    (0..TOTAL_LANES)
        .map(|lane| Observation {
            id: id.to_owned(),
            region: RegionName::Output,
            byte_offset: lane_record_offset(lane, field_offset),
            lane,
            component,
            kind,
            precision,
            mask,
        })
        .collect()
}

pub fn observe_vgpr(
    slot: u8,
    id: &str,
    kind: ValueKind,
    precision: PrecisionRule,
) -> Vec<Observation> {
    let mut out = observe_vgpr_masked(slot, id, 0, kind, precision, default_mask_for_kind(kind));
    // Verify the untouched complementary packed half with exact bit matching.
    let complement_mask = match kind {
        ValueKind::Float16Lo => Some(0xffff_0000u64),
        ValueKind::Float16Hi => Some(0x0000_ffffu64),
        _ => None,
    };
    if let Some(mask) = complement_mask {
        let preserved_id = format!("{id}.preserved_half");
        out.extend(observe_vgpr_masked(
            slot,
            &preserved_id,
            1,
            ValueKind::Bits32,
            PrecisionRule::ExactBits,
            mask,
        ));
    }
    out
}

pub fn observe_sgpr(
    slot: u8,
    id: &str,
    wave: Wave,
    kind: ValueKind,
    precision: PrecisionRule,
) -> Vec<Observation> {
    let slots_needed = value_kind_bytes(kind) / 4;
    assert!(
        u32::from(slot) + slots_needed <= u32::from(SGPR_SLOTS),
        "SGPR slot {slot} width {slots_needed} exceeds {SGPR_SLOTS}"
    );
    let field_offset = sgpr_slot_offset(slot);
    let mask = default_mask_for_kind(kind);
    wave_rep_lanes(wave)
        .iter()
        .copied()
        .map(|lane| Observation {
            id: id.to_owned(),
            region: RegionName::Output,
            byte_offset: lane_record_offset(lane, field_offset),
            lane,
            component: 0,
            kind,
            precision,
            mask,
        })
        .collect()
}

pub fn observe_flags(wave: Wave, lane_local: bool) -> Vec<Observation> {
    if lane_local {
        return Vec::new();
    }
    let mask_kind = match wave {
        Wave::W64 => ValueKind::Mask64,
        Wave::W32 => ValueKind::Mask32,
    };
    let mask_bits = default_mask_for_kind(mask_kind);
    let mut out = Vec::new();
    for &lane in wave_rep_lanes(wave) {
        out.push(Observation {
            id: "flags.scc".to_owned(),
            region: RegionName::Output,
            byte_offset: lane_record_offset(lane, SCC_OFFSET),
            lane,
            component: 0,
            kind: ValueKind::Bits32,
            precision: PrecisionRule::ExactBits,
            mask: default_mask_for_kind(ValueKind::Bits32),
        });
        out.push(Observation {
            id: "flags.vcc".to_owned(),
            region: RegionName::Output,
            byte_offset: lane_record_offset(lane, VCC_LO_OFFSET),
            lane,
            component: 0,
            kind: mask_kind,
            precision: PrecisionRule::ExactBits,
            mask: mask_bits,
        });
        out.push(Observation {
            id: "flags.exec".to_owned(),
            region: RegionName::Output,
            byte_offset: lane_record_offset(lane, EXEC_LO_OFFSET),
            lane,
            component: 0,
            kind: mask_kind,
            precision: PrecisionRule::ExactBits,
            mask: mask_bits,
        });
    }
    out
}

pub fn observe_tag(slot: u8, id: &str) -> Vec<Observation> {
    assert!(slot < TAG_SLOTS, "tag slot {slot} >= {TAG_SLOTS}");
    let field_offset = tag_slot_offset(slot);
    (0..TOTAL_LANES)
        .map(|lane| Observation {
            id: id.to_owned(),
            region: RegionName::Output,
            byte_offset: lane_record_offset(lane, field_offset),
            lane,
            component: 0,
            kind: ValueKind::Bits32,
            precision: PrecisionRule::ExactBits,
            mask: default_mask_for_kind(ValueKind::Bits32),
        })
        .collect()
}

pub fn observe_tag_wave(slot: u8, id: &str, wave: Wave) -> Vec<Observation> {
    assert!(slot < TAG_SLOTS, "tag slot {slot} >= {TAG_SLOTS}");
    let field_offset = tag_slot_offset(slot);
    wave_rep_lanes(wave)
        .iter()
        .copied()
        .map(|lane| Observation {
            id: id.to_owned(),
            region: RegionName::Output,
            byte_offset: lane_record_offset(lane, field_offset),
            lane,
            component: 0,
            kind: ValueKind::Bits32,
            precision: PrecisionRule::ExactBits,
            mask: default_mask_for_kind(ValueKind::Bits32),
        })
        .collect()
}

pub fn observe_extra(
    slot: u8,
    id: &str,
    kind: ValueKind,
    precision: PrecisionRule,
) -> Vec<Observation> {
    let slots_needed = value_kind_bytes(kind) / 4;
    assert!(
        u32::from(slot) + slots_needed <= u32::from(EXTRA_SLOTS),
        "extra slot {slot} width {slots_needed} exceeds {EXTRA_SLOTS}"
    );
    let field_offset = extra_slot_offset(slot);
    let mask = default_mask_for_kind(kind);
    (0..TOTAL_LANES)
        .map(|lane| Observation {
            id: id.to_owned(),
            region: RegionName::Output,
            byte_offset: lane_record_offset(lane, field_offset),
            lane,
            component: 0,
            kind,
            precision,
            mask,
        })
        .collect()
}

pub fn observe_extra_wave(
    slot: u8,
    id: &str,
    wave: Wave,
    kind: ValueKind,
    precision: PrecisionRule,
) -> Vec<Observation> {
    let slots_needed = value_kind_bytes(kind) / 4;
    assert!(
        u32::from(slot) + slots_needed <= u32::from(EXTRA_SLOTS),
        "extra slot {slot} width {slots_needed} exceeds {EXTRA_SLOTS}"
    );
    let field_offset = extra_slot_offset(slot);
    let mask = default_mask_for_kind(kind);
    wave_rep_lanes(wave)
        .iter()
        .copied()
        .map(|lane| Observation {
            id: id.to_owned(),
            region: RegionName::Output,
            byte_offset: lane_record_offset(lane, field_offset),
            lane,
            component: 0,
            kind,
            precision,
            mask,
        })
        .collect()
}

pub fn observe_guard() -> Vec<Observation> {
    let mut out = Vec::with_capacity(usize::from(TOTAL_LANES) * usize::from(GUARD_SLOTS));
    for lane in 0..TOTAL_LANES {
        for word in 0..GUARD_SLOTS {
            out.push(Observation {
                id: format!("guard.{word}"),
                region: RegionName::Output,
                byte_offset: lane_record_offset(lane, guard_slot_offset(word)),
                lane,
                component: word,
                kind: ValueKind::Bits32,
                precision: PrecisionRule::ExactBits,
                mask: default_mask_for_kind(ValueKind::Bits32),
            });
        }
    }
    out
}

pub fn observe_buffer_region(
    buffer: BufferId,
    id_prefix: &str,
    byte_offset: u32,
    count: u32,
    stride_bytes: u32,
    kind: ValueKind,
    precision: PrecisionRule,
) -> Vec<Observation> {
    assert!(
        stride_bytes >= value_kind_bytes(kind),
        "buffer observation stride {stride_bytes} smaller than value width {}",
        value_kind_bytes(kind)
    );
    let mask = default_mask_for_kind(kind);
    (0..count)
        .map(|i| Observation {
            id: format!("{id_prefix}.{i}"),
            region: RegionName::MutableBuffer(buffer),
            byte_offset: byte_offset + i * stride_bytes,
            lane: u16::try_from(i).expect("buffer observation index exceeds u16"),
            component: 0,
            kind,
            precision,
            mask,
        })
        .collect()
}

pub fn observe_image_region(
    image: ImageId,
    id_prefix: &str,
    start_texel: u32,
    texel_count: u32,
    format: ImageFormat,
    precision: PrecisionRule,
) -> Vec<Observation> {
    let texel_bytes = image_format_texel_bytes(format);
    let mut out = Vec::new();
    for i in 0..texel_count {
        let texel = start_texel + i;
        let base = texel * texel_bytes;
        let lane = u16::try_from(texel).expect("texel index exceeds u16");
        match format {
            ImageFormat::R32Uint => out.push(Observation {
                id: format!("{id_prefix}.{texel}.r"),
                region: RegionName::MutableImage(image),
                byte_offset: base,
                lane,
                component: 0,
                kind: ValueKind::Bits32,
                precision,
                mask: default_mask_for_kind(ValueKind::Bits32),
            }),
            ImageFormat::R32Sfloat | ImageFormat::D32Sfloat => out.push(Observation {
                id: format!("{id_prefix}.{texel}.r"),
                region: RegionName::MutableImage(image),
                byte_offset: base,
                lane,
                component: 0,
                kind: ValueKind::Float32,
                precision,
                mask: default_mask_for_kind(ValueKind::Float32),
            }),
            ImageFormat::R64Uint => out.push(Observation {
                id: format!("{id_prefix}.{texel}.r"),
                region: RegionName::MutableImage(image),
                byte_offset: base,
                lane,
                component: 0,
                kind: ValueKind::Bits64,
                precision,
                mask: default_mask_for_kind(ValueKind::Bits64),
            }),
            ImageFormat::Rgba32Uint => {
                for (c, chan) in ["r", "g", "b", "a"].into_iter().enumerate() {
                    out.push(Observation {
                        id: format!("{id_prefix}.{texel}.{chan}"),
                        region: RegionName::MutableImage(image),
                        byte_offset: base + (c as u32) * 4,
                        lane,
                        component: c as u8,
                        kind: ValueKind::Bits32,
                        precision,
                        mask: default_mask_for_kind(ValueKind::Bits32),
                    });
                }
            }
            ImageFormat::Rgba32Sfloat => {
                for (c, chan) in ["r", "g", "b", "a"].into_iter().enumerate() {
                    out.push(Observation {
                        id: format!("{id_prefix}.{texel}.{chan}"),
                        region: RegionName::MutableImage(image),
                        byte_offset: base + (c as u32) * 4,
                        lane,
                        component: c as u8,
                        kind: ValueKind::Float32,
                        precision,
                        mask: default_mask_for_kind(ValueKind::Float32),
                    });
                }
            }
            ImageFormat::Rgba16Sfloat => {
                let channels = [
                    ("r", 0u32, ValueKind::Float16Lo),
                    ("g", 0u32, ValueKind::Float16Hi),
                    ("b", 4u32, ValueKind::Float16Lo),
                    ("a", 4u32, ValueKind::Float16Hi),
                ];
                for (c, (chan, dword_off, kind)) in channels.into_iter().enumerate() {
                    out.push(Observation {
                        id: format!("{id_prefix}.{texel}.{chan}"),
                        region: RegionName::MutableImage(image),
                        byte_offset: base + dword_off,
                        lane,
                        component: c as u8,
                        kind,
                        precision,
                        mask: default_mask_for_kind(kind),
                    });
                }
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use vesuvite_shader::gfx10::{self, Fields, Operand};

    use super::*;
    use crate::types::{FLAGS_OFFSET, HEADER_OFFSET};

    fn decode_words(code: &[u32]) -> Vec<gfx10::Instruction> {
        let bytes: Vec<u8> = code.iter().flat_map(|w| w.to_le_bytes()).collect();
        gfx10::decode(&bytes).expect("valid GFX10 stream")
    }

    #[test]
    fn record_layout_sections_partition_256_bytes_without_overlap() {
        let sections: [(u32, u32); 7] = [
            (HEADER_OFFSET, 16),
            (VGPR_OFFSET, u32::from(VGPR_SLOTS) * 4),
            (SGPR_OFFSET, u32::from(SGPR_SLOTS) * 4),
            (FLAGS_OFFSET, 20),
            (TAGS_OFFSET, u32::from(TAG_SLOTS) * 4),
            (EXTRA_OFFSET, u32::from(EXTRA_SLOTS) * 4),
            (GUARD_OFFSET, u32::from(GUARD_SLOTS) * 4),
        ];
        let mut cursor = 0u32;
        for (start, len) in sections {
            assert_eq!(start, cursor);
            cursor += len;
        }
        assert_eq!(cursor, LANE_RECORD_BYTES);
        assert_eq!(CASE_TAG_OFFSET, 0);
        assert_eq!(LOCAL_ID_OFFSET, 4);
        assert_eq!(COMPLETION_OFFSET, 8);
        assert_eq!(POISON_OFFSET, 12);
        assert_eq!(SCC_OFFSET, 144);
        assert_eq!(VCC_LO_OFFSET, 148);
        assert_eq!(VCC_HI_OFFSET, 152);
        assert_eq!(EXEC_LO_OFFSET, 156);
        assert_eq!(EXEC_HI_OFFSET, 160);

        let init = init_output_buffer(u32::from(TOTAL_LANES));
        assert_eq!(
            init.len(),
            usize::from(TOTAL_LANES) * (LANE_RECORD_BYTES as usize)
        );
        let read = |off: usize| u32::from_le_bytes(init[off..off + 4].try_into().unwrap());
        assert_eq!(read(POISON_OFFSET as usize), POISON_SENTINEL);
        for g in 0..GUARD_SLOTS {
            assert_eq!(read(guard_slot_offset(g) as usize), GUARD_WORDS[g as usize]);
        }
    }

    #[test]
    fn capture_flags_orders_scc_before_vcc_exec_and_restore_for_both_waves() {
        for wave in [Wave::W64, Wave::W32] {
            let mut code = Vec::new();
            emit_capture_flags(&mut code, wave, false);
            emit_restore_exec(&mut code, wave, false);
            emit_epilogue(&mut code);
            let insts = decode_words(&code);
            let names: Vec<_> = insts.iter().map(|i| i.name().unwrap()).collect();

            assert_eq!(names[0], "s_cselect_b32");
            let Fields::Sop { dst, src, .. } = insts[0].fields(wave == Wave::W64) else {
                panic!("expected SOP2 for s_cselect_b32");
            };
            assert_eq!(
                dst,
                Some(Operand::Scalar {
                    code: S_SCC_SNAP,
                    dwords: 1
                })
            );
            assert_eq!(src, vec![Operand::Const(129), Operand::Const(128)]);

            if wave == Wave::W64 {
                assert_eq!(
                    &names[..6],
                    &[
                        "s_cselect_b32",
                        "s_mov_b32",
                        "s_mov_b32",
                        "s_mov_b32",
                        "s_mov_b32",
                        "s_mov_b64"
                    ]
                );
                let Fields::Sop { src: s1, .. } = insts[1].fields(true) else {
                    panic!()
                };
                let Fields::Sop { src: s2, .. } = insts[2].fields(true) else {
                    panic!()
                };
                let Fields::Sop { src: s3, .. } = insts[3].fields(true) else {
                    panic!()
                };
                let Fields::Sop { src: s4, .. } = insts[4].fields(true) else {
                    panic!()
                };
                assert_eq!(
                    s1[0],
                    Operand::Scalar {
                        code: 106,
                        dwords: 1
                    }
                );
                assert_eq!(
                    s2[0],
                    Operand::Scalar {
                        code: 107,
                        dwords: 1
                    }
                );
                assert_eq!(
                    s3[0],
                    Operand::Scalar {
                        code: 126,
                        dwords: 1
                    }
                );
                assert_eq!(
                    s4[0],
                    Operand::Scalar {
                        code: 127,
                        dwords: 1
                    }
                );
                let Fields::Sop {
                    dst: rd, src: rs, ..
                } = insts[5].fields(true)
                else {
                    panic!()
                };
                assert_eq!(
                    rd,
                    Some(Operand::Scalar {
                        code: 126,
                        dwords: 2
                    })
                );
                assert_eq!(rs, vec![Operand::Const(193)]);
            } else {
                assert_eq!(
                    &names[..4],
                    &["s_cselect_b32", "s_mov_b32", "s_mov_b32", "s_mov_b32"]
                );
                let Fields::Sop { src: s1, .. } = insts[1].fields(false) else {
                    panic!()
                };
                let Fields::Sop { src: s2, .. } = insts[2].fields(false) else {
                    panic!()
                };
                let Fields::Sop {
                    dst: rd, src: rs, ..
                } = insts[3].fields(false)
                else {
                    panic!()
                };
                assert_eq!(
                    s1[0],
                    Operand::Scalar {
                        code: 106,
                        dwords: 1
                    }
                );
                assert_eq!(
                    s2[0],
                    Operand::Scalar {
                        code: 126,
                        dwords: 1
                    }
                );
                assert_eq!(
                    rd,
                    Some(Operand::Scalar {
                        code: 126,
                        dwords: 1
                    })
                );
                assert_eq!(rs, vec![Operand::Const(193)]);
            }
        }
    }

    #[test]
    fn lane_local_mode_emits_no_vcc_exec_or_scc_instructions() {
        let mut code = Vec::new();
        emit_prologue(&mut code, 0x1234, Wave::W32, true);
        emit_capture_flags(&mut code, Wave::W32, true);
        emit_restore_exec(&mut code, Wave::W32, true);
        emit_store_vgprs(&mut code, &[32]);
        emit_store_flags(&mut code, Wave::W32, true);
        emit_store_completion(&mut code);
        emit_epilogue(&mut code);

        let insts = decode_words(&code);
        for inst in &insts {
            let name = inst.name().unwrap();
            assert_ne!(name, "s_cselect_b32");
            assert_ne!(name, "s_cmp_eq_u32");
            assert_ne!(name, "s_mov_b64");
            if let Fields::Sop { dst, src, .. } = inst.fields(false) {
                for op in dst.into_iter().chain(src) {
                    if let Operand::Scalar { code, .. } = op {
                        assert!(
                            !matches!(code, 106 | 107 | 126 | 127),
                            "lane_local touched wave mask register {code}"
                        );
                    }
                }
            }
        }
        assert!(observe_flags(Wave::W32, true).is_empty());
    }

    #[test]
    fn observations_cover_exact_written_offsets_and_are_unique() {
        let mut obs = Vec::new();
        obs.extend(observe_header());
        obs.extend(observe_vgpr(
            0,
            "v32",
            ValueKind::Float16Lo,
            PrecisionRule::TranscendentalRcpRsq1Ulp,
        ));
        obs.extend(observe_sgpr(
            0,
            "s36",
            Wave::W32,
            ValueKind::Bits32,
            PrecisionRule::ExactBits,
        ));
        obs.extend(observe_flags(Wave::W32, false));
        obs.extend(observe_tag(0, "tag0"));
        obs.extend(observe_guard());
        obs.extend(observe_buffer_region(
            BufferId(2),
            "buf",
            0,
            4,
            4,
            ValueKind::Bits32,
            PrecisionRule::ExactBits,
        ));
        obs.extend(observe_image_region(
            ImageId(0),
            "img",
            0,
            2,
            ImageFormat::Rgba16Sfloat,
            PrecisionRule::ExactBits,
        ));

        let mut seen = BTreeSet::new();
        for o in &obs {
            assert!(
                seen.insert((o.region, o.byte_offset, o.lane, o.component)),
                "duplicate observation {o:?}"
            );
        }
        let f16_primary = obs
            .iter()
            .filter(|o| o.id == "v32" && o.component == 0 && o.mask == 0x0000_ffff)
            .count();
        let f16_preserved = obs
            .iter()
            .filter(|o| {
                o.id == "v32.preserved_half"
                    && o.component == 1
                    && o.mask == 0xffff_0000
                    && o.precision == PrecisionRule::ExactBits
            })
            .count();
        assert_eq!(f16_primary, usize::from(TOTAL_LANES));
        assert_eq!(f16_preserved, usize::from(TOTAL_LANES));
        let sgpr_lanes: Vec<u16> = obs
            .iter()
            .filter(|o| o.id == "s36")
            .map(|o| o.lane)
            .collect();
        assert_eq!(sgpr_lanes, vec![0, 32]);
        let flag_vcc_w32: Vec<_> = obs.iter().filter(|o| o.id == "flags.vcc").collect();
        assert_eq!(flag_vcc_w32.len(), 2);
        assert!(flag_vcc_w32.iter().all(|o| o.kind == ValueKind::Mask32));
        let flag_vcc_w64 = observe_flags(Wave::W64, false);
        assert_eq!(flag_vcc_w64.len(), 3);
        assert!(flag_vcc_w64.iter().any(|o| o.kind == ValueKind::Mask64));
    }
}
