use vesuvite_shader::gfx10::{Fields, Operand};

use super::asm;
use super::buffer::{finish, invalid, load_descriptor, memory_kernel};
use super::control::WAIT_VSCNT;
use super::inputs::{COLUMN_BYTES, MAX_LANES};
use super::kernel_gen::{S_TEST_OPERAND_BASE, S_TEST_RSRC};
use super::types::*;

const S_GETPC_B64: u32 = 0x1f;

pub fn emit_smem_case(id: CaseId, witness: &Witness) -> Result<Case, Failure> {
    let (mut b, fields) = memory_kernel(id, witness)?;
    let Fields::Smem {
        data: Some(Operand::Scalar { dwords, .. }),
        ..
    } = fields
    else {
        return Err(invalid(id, "expected scalar memory load"));
    };
    let width = u32::from(dwords) * 4;
    let directed = id.variant == VariantId::Directed;
    let words: [_; MAX_LANES] = std::array::from_fn(|i| 0x5370_0000 + i as u32 * 0x0101);
    let is_buffer = witness.key.name.starts_with("s_buffer_load_");
    let (base, offset, code_table_patch) = if is_buffer {
        let buffer = b.alloc_buffer_id();
        let num_records = COLUMN_BYTES / 2;
        let live_words = if directed { dwords / 2 } else { dwords };
        let offset = num_records - u32::from(live_words) * 4;
        b.add_buffer(BufferSpec {
            id: buffer,
            name: "scalar_view".into(),
            usage: BufferUsage::StorageReadOnly,
            stride: 0,
            num_records,
            format: 20,
            oob_select: 3,
            init_bytes: words.into_iter().flat_map(u32::to_le_bytes).collect(),
            guard_tail_bytes: 64,
            readback: false,
        });
        load_descriptor(&mut b, HeapTarget::Buffer(buffer));
        b.add_buffer_check(BufferAccessCheck {
            buffer,
            soffset: 0,
            inst_offset: offset as i32,
            stride: 0,
            num_records,
            oob_select: 3,
            swizzle_enable: false,
            add_tid_enable: false,
            granularity: AccessGranularity::SmemPerDword(dwords.into()),
            lane_indices: vec![0; MAX_LANES],
            lane_voffsets: vec![0; MAX_LANES],
            active_mask: u64::MAX,
        });
        (S_TEST_RSRC, offset, None)
    } else {
        b.sop1(S_GETPC_B64, S_TEST_RSRC.into(), 0);
        let pc_base = b.pc_bytes();
        let sub_offset = if directed { COLUMN_BYTES - width } else { 0 };
        (S_TEST_RSRC, 0, Some((pc_base, sub_offset)))
    };
    b.mark_target_pc();
    let smem_word = b.code.len();
    b.smem(
        witness.opcode.into(),
        S_TEST_OPERAND_BASE.into(),
        base.into(),
        offset as i32,
        asm::NULL,
    )
    .wait_all();
    for slot in 0..dwords {
        b.emit_store_sgpr_slot(slot, S_TEST_OPERAND_BASE + slot)
            .observe_sgpr(
                slot,
                &format!("scalar.{slot}"),
                ValueKind::Bits32,
                PrecisionRule::ExactBits,
            );
    }
    if let Some((pc_base, sub_offset)) = code_table_patch {
        b.emit_capture_flags()
            .emit_store_flags()
            .observe_standard_frame()
            .emit_store_completion()
            .emit_word(WAIT_VSCNT)
            .emit_epilogue();
        while !b.pc_bytes().is_multiple_of(32) {
            b.emit_word(0);
        }
        let table_start = b.pc_bytes();
        let rel_offset = (table_start - pc_base) as u32 + sub_offset;
        b.code[smem_word + 1] = (asm::NULL << 25) | (rel_offset & 0x1f_ffff);
        b.emit_words(&words);
        b.finalize(id, witness, "exact")
    } else {
        finish(b, id, witness)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::buffer::tests::{cases, synthetic_witness};
    use crate::manifest::manifest;
    use vesuvite_shader::gfx10::Encoding;

    #[test]
    fn all_scalar_loads_cover_full_tuples_and_mapped_boundaries() {
        let mut count = 0;
        for entry in manifest()
            .entries()
            .iter()
            .filter(|e| e.key.encoding == CensusEncoding::Smem)
        {
            let witness = synthetic_witness(entry, Encoding::Smem, |op| {
                asm::smem(op, 36, 24, 0, asm::NULL).to_vec()
            });
            count += 1;
            for id in cases(entry.id) {
                let c = emit_smem_case(id, &witness).unwrap();
                let words = 1usize << (witness.opcode & 7);
                let at = c.target_pc / 4;
                assert_eq!(c.code[at + 2], asm::sopp(asm::op::S_WAITCNT, 0));
                assert_eq!(
                    c.observations
                        .iter()
                        .filter(|o| o.id.starts_with("scalar."))
                        .count(),
                    words * (64 / id.guest.lanes()) as usize
                );
                if entry.key.name.starts_with("s_buffer_load_") {
                    let check = &c.resources.buffer_checks[0];
                    assert_eq!(
                        check.granularity,
                        AccessGranularity::SmemPerDword(words as u32)
                    );
                }
                if entry.key.name == "s_buffer_load_dwordx4" {
                    assert_eq!(
                        c.code[at - 3..at - 1],
                        frozen_vectors().memory.descriptor_load
                    );
                    let check = &c.resources.buffer_checks[0];
                    assert_eq!(check.granularity, AccessGranularity::SmemPerDword(4));
                    assert_eq!(
                        check.inst_offset,
                        if id.variant == VariantId::Directed {
                            120
                        } else {
                            112
                        }
                    );
                    assert_eq!(
                        c.code[at..at + 2],
                        asm::smem(10, 36, 24, check.inst_offset, asm::NULL)
                    );
                }
                if entry.key.name.starts_with("s_load_") {
                    assert_eq!(
                        c.code[at - 1],
                        asm::sop1(S_GETPC_B64, S_TEST_RSRC.into(), 0)
                    );
                    let rel_offset = c.code[at + 1] & 0x1f_ffff;
                    let table_end_bytes = c.code.len() * 4;
                    let read_start = c.target_pc + rel_offset as usize;
                    let read_end = read_start + words * 4;
                    assert!(read_end <= table_end_bytes);
                    if id.variant == VariantId::Directed {
                        assert_eq!(read_end, table_end_bytes);
                    } else {
                        assert_eq!(read_start + COLUMN_BYTES as usize, table_end_bytes);
                    }
                    for host_wave in [64, 32] {
                        crate::kernel_gen::tests::assert_case_translates(&c, host_wave);
                    }
                }
            }
        }
        assert_eq!(count, 9);
    }
}
