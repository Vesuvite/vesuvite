use vesuvite_shader::gfx10::{self, Fields, Operand};

use super::asm::{self, int, op};
use super::capture::observe_buffer_region;
pub(super) use super::control::invalid;
use super::inputs::{COLUMN_BYTES, MAX_LANES};
use super::kernel_gen::{
    INPUT_BUFFER_ID, KernelBuilder, S_GUEST_TABLE, S_IN_CBV, S_TEST_RSRC, V_TEST_OPERAND_BASE,
    V_TEST_RESULT_BASE, build_input_load_v, build_seed_vgpr_sentinel,
};
use super::manifest::{guest32_on_radv64, manifest};
use super::modifiers::cell_key_for_inst;
use super::types::*;

pub(super) fn memory_kernel(
    id: CaseId,
    witness: &Witness,
) -> Result<(KernelBuilder, Fields), Failure> {
    let entry = manifest()
        .by_id(id.cell)
        .filter(|e| e.key == witness.key && e.route == Route::Compute)
        .ok_or_else(|| invalid(id, "memory witness does not match compute cell"))?;
    if id.variant == VariantId::GraphicsStage {
        return Err(invalid(
            id,
            "graphics variant for compute memory instruction",
        ));
    }
    let bytes: Vec<_> = witness
        .words
        .iter()
        .copied()
        .chain([asm::sopp(op::S_ENDPGM, 0)])
        .flat_map(u32::to_le_bytes)
        .collect();
    let insts = gfx10::decode(&bytes).map_err(|e| invalid(id, e.to_string()))?;
    let [target, _] = insts.as_slice() else {
        return Err(invalid(id, "expected one memory instruction"));
    };
    if target.opcode != witness.opcode
        || target.words != witness.words
        || cell_key_for_inst(target)? != witness.key
    {
        return Err(invalid(id, "memory encoding and witness disagree"));
    }
    let mut b = KernelBuilder::new(id.guest, guest32_on_radv64(entry), u32::from(id.cell.0));
    b.emit_prologue();
    Ok((b, target.fields(id.guest == Wave::W64)))
}

pub(super) fn finish(mut b: KernelBuilder, id: CaseId, witness: &Witness) -> Result<Case, Failure> {
    b.emit_capture_flags();
    super::control::complete(b, id, witness, "exact")
}

pub(super) fn load_descriptor(b: &mut KernelBuilder, target: HeapTarget) {
    let entry = HeapEntry(TABLE_ENTRY_BASE);
    b.enable_guest_table(entry)
        .add_table_binding(HeapTableBinding {
            entry,
            slot: HeapSlot(LIVE_HEAP_SLOT),
            target,
        });
    let opcode = match target {
        HeapTarget::Buffer(_) => 2,
        HeapTarget::Image(_) => 3,
    };
    b.sop1(3, u32::from(S_GUEST_TABLE) + 1, 0x80)
        .smem(
            opcode,
            S_TEST_RSRC.into(),
            S_GUEST_TABLE.into(),
            0,
            asm::NULL,
        )
        .wait_all();
}

pub(super) fn input(b: &mut KernelBuilder, reg: u8, values: [u32; MAX_LANES]) {
    let col = b.add_input_column(values);
    build_input_load_v(b, reg, col);
}

pub(super) fn capture_words(b: &mut KernelBuilder, base: u8, count: u8, prefix: &str) {
    for slot in 0..count {
        b.emit_store_vgpr_slot(slot, base + slot).observe_vgpr(
            slot,
            &format!("{prefix}.{slot}"),
            ValueKind::Bits32,
            PrecisionRule::ExactBits,
        );
    }
}

pub fn emit_buffer_case(id: CaseId, witness: &Witness) -> Result<Case, Failure> {
    let (mut b, fields) = memory_kernel(id, witness)?;
    let Fields::Buffer {
        data: Some(Operand::Vector { dwords, .. }),
        offen,
        idxen,
        format,
        lds,
        cache,
        ..
    } = fields
    else {
        if let Fields::Flat {
            dst: Some(Operand::Vector { dwords, .. }),
            ..
        } = fields
        {
            return global_load(b, id, witness, dwords);
        }
        return Err(invalid(id, "expected buffer or global load"));
    };
    let name = witness.key.name.as_str();
    let atomic = name.starts_with("buffer_atomic_");
    let write = atomic || name.contains("_store_");
    let typed = name.contains("_format_");
    let d16 = name.contains("_d16_");
    let uniform = !offen && !idxen;
    let single_writer = uniform && write;
    if single_writer {
        b.set_threads([1, 1, 1]);
    }
    let directed = id.variant == VariantId::Directed;
    let format = match format {
        Some(code) => u32::from(code),
        None if d16 => {
            if dwords == 1 {
                11
            } else {
                69
            }
        }
        None if typed => [20, 62, 72, 75][usize::from(dwords - 1)],
        None => 20,
    };
    let width = if typed {
        format_bytes(format)
            .ok_or_else(|| invalid(id, format!("unsupported GFX10 buffer format {format}")))?
    } else if atomic {
        4
    } else {
        u32::from(dwords) * 4
    };
    let step = width + if idxen && offen { 4 } else { 0 };
    let stride = if idxen { step } else { 0 };
    let oob_select = if idxen { 0 } else { 3 };
    let records = if uniform { 1 } else { MAX_LANES as u32 };
    let valid = records - u32::from(directed && !uniform);
    let num_records = if idxen { valid } else { valid * step };
    let inst_offset = if uniform && directed && !typed {
        num_records
    } else {
        0
    };
    let indices: [_; MAX_LANES] = std::array::from_fn(|i| if idxen { i as u32 } else { 0 });
    let offsets: [_; MAX_LANES] = std::array::from_fn(|i| match (idxen, offen) {
        (true, true) => 4,
        (false, true) => i as u32 * step,
        _ => 0,
    });
    if idxen {
        input(&mut b, V_TEST_OPERAND_BASE, indices);
    }
    if offen {
        input(&mut b, V_TEST_OPERAND_BASE + u8::from(idxen), offsets);
    }
    let buffer = b.alloc_buffer_id();
    let mut init_bytes = buffer_bytes(records * step, format);
    if uniform && typed && directed {
        init_bytes.reverse();
    }
    let texel_view = typed && witness.key.encoding == CensusEncoding::Mubuf;
    let usage = match (texel_view, write) {
        (true, true) => BufferUsage::TypedReadWrite,
        (true, false) => BufferUsage::TypedReadOnly,
        (false, true) => BufferUsage::StorageReadWrite,
        (false, false) => BufferUsage::StorageReadOnly,
    };
    if write {
        let payload_words: [_; MAX_LANES] = std::array::from_fn(|i| {
            let lane = if uniform { 0 } else { i as u32 };
            let value = match name {
                "buffer_atomic_add" => 1 + lane,
                "buffer_atomic_umin" | "buffer_atomic_smax" => 0x1234_0000 + lane,
                "buffer_atomic_umax" => 0xfedc_0000 + lane,
                "buffer_atomic_smin" => 0x8000_0000 + lane,
                "buffer_atomic_and" => 0x0fff_ffff,
                "buffer_atomic_or" => 0x0100_0000,
                _ if d16 => 0x3800_3400 + lane,
                _ => 0x5030_0000 + lane,
            };
            let second = match name {
                "buffer_atomic_cmpswap" => 0x9876_0000 + lane,
                _ if d16 => 0x4100_4000 + lane,
                _ => 0x6230_0000 + lane,
            };
            [value, second, 0x7340_0000 + lane, 0x8450_0000 + lane]
        });
        for j in 0..dwords {
            input(
                &mut b,
                V_TEST_RESULT_BASE + j,
                payload_words.map(|v| v[usize::from(j)]),
            );
        }
        if texel_view {
            unsigned_texel(&mut b, dwords);
        }
        b.push_observations(observe_buffer_region(
            buffer,
            "buffer",
            0,
            records * step / 4,
            4,
            ValueKind::Bits32,
            PrecisionRule::ExactBits,
        ));
    } else {
        for j in 0..dwords {
            build_seed_vgpr_sentinel(&mut b, V_TEST_RESULT_BASE + j);
        }
    }
    b.add_buffer(BufferSpec {
        id: buffer,
        name: name.to_owned(),
        usage,
        stride,
        num_records,
        format,
        oob_select,
        init_bytes,
        guard_tail_bytes: 64,
        readback: write,
    });
    b.add_buffer_check(BufferAccessCheck {
        buffer,
        soffset: 0,
        inst_offset: inst_offset as i32,
        stride,
        num_records,
        oob_select,
        swizzle_enable: false,
        add_tid_enable: false,
        granularity: if typed {
            AccessGranularity::Formatted {
                opcode_dwords: u32::from(dwords),
                payload_bytes: width,
            }
        } else if atomic {
            AccessGranularity::AllOrNothing(width)
        } else {
            AccessGranularity::PerDword(dwords.into())
        },
        lane_indices: indices.to_vec(),
        lane_voffsets: offsets.map(|x| x as i32).to_vec(),
        active_mask: if single_writer { 1 } else { u64::MAX },
    });
    load_descriptor(&mut b, HeapTarget::Buffer(buffer));
    if lds {
        b.set_lds_bytes(512).s_mov_lit(asm::M0, 0);
    }
    let w0 = (witness.words[0] & !0xfff) | inst_offset;
    let addr = if uniform { 0 } else { V_TEST_OPERAND_BASE };
    let w1 = (witness.words[1] & 0x00e0_0000)
        | (int(0) << 24)
        | (u32::from(S_TEST_RSRC / 4) << 16)
        | (u32::from(V_TEST_RESULT_BASE) << 8)
        | u32::from(addr);
    b.mark_target_pc();
    b.emit_pair([w0, w1]).wait_all();
    if lds {
        b.barrier()
            .ds(
                op::DS_READ_B32,
                V_TEST_RESULT_BASE.into(),
                super::kernel_gen::V_IN_OFF.into(),
                0,
                0,
            )
            .wait_all();
        capture_words(&mut b, V_TEST_RESULT_BASE, 1, "lds");
    } else if !write || cache.glc && atomic {
        if texel_view {
            unsigned_texel(&mut b, dwords);
        }
        capture_words(
            &mut b,
            V_TEST_RESULT_BASE,
            if atomic { 1 } else { dwords },
            "buffer.result",
        );
    }
    finish(b, id, witness)
}

// A bit-preserving unsigned use or definition supplies type evidence to the SPIR-V image lowering.
pub(super) fn unsigned_texel(b: &mut KernelBuilder, words: u8) {
    for reg in V_TEST_RESULT_BASE..V_TEST_RESULT_BASE + words {
        b.vop2(op::V_MAX_U32, reg.into(), int(0), reg.into());
    }
}

fn format_bytes(format: u32) -> Option<u32> {
    Some(match format {
        1..=6 => 1,
        7..=19 => 2,
        20..=61 => 4,
        62..=71 => 8,
        72..=74 => 12,
        75..=77 => 16,
        _ => return None,
    })
}

fn buffer_bytes(len: u32, format: u32) -> Vec<u8> {
    let mut bytes: Vec<_> = (0..len.div_ceil(4))
        .flat_map(|i| {
            let word = match format {
                11 | 69 => {
                    let lo = (0x1200 + 2 * i) & 0xffff;
                    let hi = (0x3400 + 2 * i + 1) & 0xffff;
                    lo | (hi << 16)
                }
                13 | 29 | 71 => 0x4000_3800 + i * 0x0001_0001,
                22 | 64 | 74 | 77 => (i as f32 + 0.5).to_bits(),
                _ => 0x9876_0000 + i,
            };
            word.to_le_bytes()
        })
        .collect();
    bytes.truncate(len as usize);
    bytes
}

fn global_load(
    mut b: KernelBuilder,
    id: CaseId,
    witness: &Witness,
    dwords: u8,
) -> Result<Case, Failure> {
    let width = if witness.key.name == "global_load_ushort" {
        2
    } else {
        4 * u32::from(dwords)
    };
    let imm = if id.variant == VariantId::Directed {
        -16
    } else {
        16
    };
    let addresses = std::array::from_fn(|i| COLUMN_BYTES + 16 + (i as u32) * width);
    input(&mut b, V_TEST_OPERAND_BASE, addresses);
    for column in 0..5 {
        b.add_input_column(std::array::from_fn(|i| {
            0x9234_5000 + (column * 64 + i as u32) * 0x0001_0001
        }));
    }
    for addr in addresses {
        b.add_direct_check(DirectAccessCheck {
            buffer: INPUT_BUFFER_ID,
            base_offset: u64::from(addr),
            signed_offset: i64::from(imm),
            width_bytes: width,
        });
    }
    for j in 0..dwords {
        build_seed_vgpr_sentinel(&mut b, V_TEST_RESULT_BASE + j);
    }
    b.mark_target_pc();
    b.global(
        witness.opcode.into(),
        V_TEST_RESULT_BASE.into(),
        V_TEST_OPERAND_BASE.into(),
        S_IN_CBV.into(),
        imm,
    )
    .wait_all();
    capture_words(&mut b, V_TEST_RESULT_BASE, dwords, "global");
    finish(b, id, witness)
}

const OP_BUFFER_LOAD_DWORDX4: u32 = 0x0e;
const PARTIAL_TAIL_LENGTHS: [u32; 6] = [1, 2, 3, 5, 6, 7];
const PARTIAL_TAIL_TAG_BASE: u32 = 0x5054_0000;
const PARTIAL_TAIL_VALID_WORD0: u32 = 0x1122_3344;
const PARTIAL_TAIL_POISON_TAIL: u32 = 0xDEAD_BEEF;
const PARTIAL_TAIL_POISON_SUB4: u32 = 0xCAFE_BABE;
const PARTIAL_TAIL_POISON_HIGH: u32 = 0xFEED_FACE;

#[derive(Debug, Clone)]
pub struct PartialTailBufferCase {
    pub name: String,
    pub byte_len: u32,
    pub structured: bool,
    pub dwords: u8,
    pub guest: Wave,
    pub case: Case,
    pub expected_words: [[u32; 4]; MAX_LANES],
}

fn partial_tail_backing(byte_len: u32) -> [u32; 4] {
    if byte_len < 4 {
        [
            PARTIAL_TAIL_POISON_SUB4,
            PARTIAL_TAIL_POISON_TAIL,
            PARTIAL_TAIL_VALID_WORD0,
            PARTIAL_TAIL_POISON_HIGH,
        ]
    } else {
        [
            PARTIAL_TAIL_VALID_WORD0,
            PARTIAL_TAIL_POISON_TAIL,
            PARTIAL_TAIL_POISON_SUB4,
            PARTIAL_TAIL_POISON_HIGH,
        ]
    }
}

pub fn emit_partial_tail_buffer_case(
    index: usize,
    byte_len: u32,
    structured: bool,
    dwords: u8,
    guest: Wave,
) -> Result<PartialTailBufferCase, Failure> {
    assert!(matches!(dwords, 1 | 4));
    assert!((1..=7).contains(&byte_len) && byte_len != 4);
    assert!(!structured || dwords == 1);

    let opc = if dwords == 1 {
        op::BUFFER_LOAD_DWORD
    } else {
        OP_BUFFER_LOAD_DWORDX4
    };
    let op_name = if dwords == 1 {
        "buffer_load_dword"
    } else {
        "buffer_load_dwordx4"
    };
    let mut modifiers = vec!["offen".to_owned()];
    if structured {
        modifiers.insert(0, "idxen".to_owned());
    }
    let mut w = asm::mubuf(
        opc,
        V_TEST_RESULT_BASE.into(),
        V_TEST_OPERAND_BASE.into(),
        S_TEST_RSRC.into(),
        int(0),
        0,
        true,
        false,
    );
    if structured {
        w[0] |= 1 << 13;
    }
    let id = CaseId {
        cell: CellId(u16::MAX),
        guest,
        variant: VariantId::Directed,
    };
    let witness = Witness {
        key: CellKey {
            encoding: CensusEncoding::Mubuf,
            name: op_name.to_owned(),
            modifiers,
        },
        opcode: opc as u16,
        words: w.to_vec(),
        stage: HwStage::Cs,
        wave: guest,
        hash: 0,
        offset: 0,
    };

    let mut b = KernelBuilder::new(guest, true, PARTIAL_TAIL_TAG_BASE + index as u32);
    b.emit_prologue();

    let (stride, num_records, oob_select) = if structured {
        (byte_len, 1, 0u8)
    } else {
        (0, byte_len, 3u8)
    };
    let indices: [u32; MAX_LANES] = std::array::from_fn(|lane| {
        if structured && lane % 4 == 2 { 1 } else { 0 }
    });
    let offsets: [u32; MAX_LANES] = std::array::from_fn(|lane| {
        if structured {
            match lane % 4 {
                0 | 2 => 0,
                1 => 4,
                _ => 8,
            }
        } else {
            match lane {
                0 => 0,
                1 => 4,
                2 => 8,
                3 => 12,
                4 => 0xFFFF_FFF0,
                5 => 0xFFFF_FFFC,
                6 => 0xFFFF_FFE0,
                _ => ((lane % 4) as u32) * 4,
            }
        }
    });
    if structured {
        input(&mut b, V_TEST_OPERAND_BASE, indices);
        input(&mut b, V_TEST_OPERAND_BASE + 1, offsets);
    } else {
        input(&mut b, V_TEST_OPERAND_BASE, offsets);
    }
    for j in 0..dwords {
        build_seed_vgpr_sentinel(&mut b, V_TEST_RESULT_BASE + j);
    }

    let backing = partial_tail_backing(byte_len);
    let init_bytes: Vec<u8> = backing.into_iter().flat_map(u32::to_le_bytes).collect();
    let buffer = b.alloc_buffer_id();
    b.add_buffer(BufferSpec {
        id: buffer,
        name: format!("partial_tail_{}_{byte_len}b", if structured { "struct" } else { "raw" }),
        usage: BufferUsage::StorageReadOnly,
        stride,
        num_records,
        format: 20,
        oob_select,
        init_bytes,
        guard_tail_bytes: 64,
        readback: false,
    });
    b.add_buffer_check(BufferAccessCheck {
        buffer,
        soffset: 0,
        inst_offset: 0,
        stride,
        num_records,
        oob_select,
        swizzle_enable: false,
        add_tid_enable: false,
        granularity: AccessGranularity::PerDword(u32::from(dwords)),
        lane_indices: indices.to_vec(),
        lane_voffsets: offsets.map(|x| x as i32).to_vec(),
        active_mask: u64::MAX,
    });
    load_descriptor(&mut b, HeapTarget::Buffer(buffer));
    b.mark_target_pc();
    b.emit_pair(w).wait_all();
    capture_words(&mut b, V_TEST_RESULT_BASE, dwords, "buffer.result");
    let case = finish(b, id, &witness)?;

    let expected_words = std::array::from_fn(|lane| {
        let mut out = [0u32; 4];
        let idx = indices[lane];
        let off = u64::from(offsets[lane]);
        for k in 0..usize::from(dwords) {
            let start = off + (k as u64) * 4;
            let in_bounds = if structured {
                idx < num_records && start + 4 <= u64::from(stride)
            } else {
                start + 4 <= u64::from(num_records)
            };
            if in_bounds {
                out[k] = backing[(start / 4) as usize];
            }
        }
        out
    });

    Ok(PartialTailBufferCase {
        name: format!(
            "{}_{}b_x{}_{:?}",
            if structured { "structured" } else { "raw" },
            byte_len,
            dwords,
            guest,
        ),
        byte_len,
        structured,
        dwords,
        guest,
        case,
        expected_words,
    })
}

pub fn partial_tail_cases() -> Result<Vec<PartialTailBufferCase>, Failure> {
    let mut out = Vec::new();
    let mut idx = 0usize;
    for &byte_len in &PARTIAL_TAIL_LENGTHS {
        for guest in [Wave::W32, Wave::W64] {
            for dwords in [1u8, 4u8] {
                out.push(emit_partial_tail_buffer_case(idx, byte_len, false, dwords, guest)?);
                idx += 1;
            }
            out.push(emit_partial_tail_buffer_case(idx, byte_len, true, 1, guest)?);
            idx += 1;
        }
    }
    Ok(out)
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;
    use vesuvite_shader::gfx10::{Encoding, Instruction};
    use std::collections::BTreeSet;

    pub(crate) fn cases(cell: CellId) -> impl Iterator<Item = CaseId> {
        [Wave::W32, Wave::W64].into_iter().flat_map(move |guest| {
            [VariantId::Baseline, VariantId::Directed]
                .into_iter()
                .map(move |variant| CaseId {
                    cell,
                    guest,
                    variant,
                })
        })
    }

    pub(crate) fn synthetic_witness(
        entry: &ManifestEntry,
        encoding: Encoding,
        words: impl FnOnce(u32) -> Vec<u32>,
    ) -> Witness {
        let mut inst = Instruction {
            offset: 0,
            encoding,
            opcode: 0,
            words: Vec::new(),
        };
        let opcode = (0..=255)
            .find(|&opcode| {
                inst.opcode = opcode;
                inst.name() == Some(entry.key.name.as_str())
            })
            .unwrap();
        Witness {
            key: entry.key.clone(),
            opcode,
            words: words(opcode.into()),
            stage: HwStage::Cs,
            wave: Wave::W64,
            hash: 1,
            offset: 0,
        }
    }

    #[test]
    fn frozen_pointer_table_and_raw_offset_load_are_exact() {
        let v = frozen_vectors().memory;
        let entry = manifest().by_key(&v.key).unwrap();
        let witness = synthetic_witness(entry, Encoding::Mubuf, |_| v.tested.to_vec());
        for id in cases(entry.id) {
            let case = emit_buffer_case(id, &witness).unwrap();
            let at = case.target_pc / 4;
            assert_eq!(case.code[at - 3..at - 1], v.descriptor_load);
            assert_eq!(case.code[at - 1], asm::sopp(op::S_WAITCNT, 0));
            assert_eq!(case.code[at..at + 2], v.tested);
            let binding = case.resources.table_bindings[0];
            assert_eq!((binding.entry, binding.slot), (v.heap_entry, v.heap_slot));
            let check = &case.resources.buffer_checks[0];
            assert_eq!(binding.target, HeapTarget::Buffer(check.buffer));
            let buffer = case
                .resources
                .buffers
                .iter()
                .find(|b| b.id == check.buffer)
                .unwrap();
            assert_eq!(
                buffer.init_bytes,
                v.input
                    .into_iter()
                    .flat_map(u32::to_le_bytes)
                    .collect::<Vec<_>>()
            );
            assert_eq!(
                check.lane_voffsets,
                (0..64).map(|i| i * 4).collect::<Vec<_>>()
            );
            assert_eq!(
                check.num_records,
                if id.variant == VariantId::Baseline {
                    256
                } else {
                    252
                }
            );
        }
    }

    #[test]
    fn all_buffer_forms_preserve_flags_format_and_covered_ranges() {
        let mut count = 0;
        let mut single_writers = 0;
        for entry in manifest().entries().iter().filter(|e| {
            matches!(
                e.key.encoding,
                CensusEncoding::Mubuf | CensusEncoding::Mtbuf
            )
        }) {
            count += 1;
            let has = |token: &str| entry.key.modifiers.iter().any(|s| s == token);
            let write = !entry.key.name.contains("_load_");
            let single_writer = write && !has("idxen") && !has("offen");
            single_writers += usize::from(single_writer);
            let mtbuf = entry.key.encoding == CensusEncoding::Mtbuf;
            let encoding = if mtbuf {
                Encoding::Mtbuf
            } else {
                Encoding::Mubuf
            };
            let witness = synthetic_witness(entry, encoding, |op| {
                let mut w = asm::mubuf(op, 4, 2, 12, int(0), 17, has("offen"), has("glc"));
                w[0] |= u32::from(has("idxen")) << 13;
                if mtbuf {
                    w[0] = 0xe800_1000 | (op << 16) | ([22u32, 64, 74, 77][op as usize] << 19);
                }
                w.to_vec()
            });
            for id in cases(entry.id) {
                let c = emit_buffer_case(id, &witness).unwrap();
                let check = &c.resources.buffer_checks[0];
                let at = c.target_pc / 4;
                assert_eq!(c.code[at] >> 12, witness.words[0] >> 12);
                assert_eq!(check.active_mask, if single_writer { 1 } else { u64::MAX });
                assert_eq!(
                    c.launch.threads,
                    if single_writer { [1, 1, 1] } else { [64, 1, 1] }
                );
                assert_eq!(
                    c.resources.buffers[0].init_bytes.len(),
                    (if single_writer { 1 } else { 64 }) * LANE_RECORD_BYTES as usize
                );
                assert_eq!(check.inst_offset as u32, c.code[at] & 0xfff);
                if has("idxen") || has("offen") {
                    let starts: BTreeSet<_> = (0..64)
                        .map(|i| {
                            check.lane_indices[i] * check.stride + check.lane_voffsets[i] as u32
                        })
                        .collect();
                    assert_eq!(starts.len(), 64);
                    let bound = check.num_records * check.stride.max(1);
                    assert_eq!(
                        starts.iter().filter(|&&a| a < bound).count(),
                        if id.variant == VariantId::Directed {
                            63
                        } else {
                            64
                        }
                    );
                }
                if single_writer {
                    assert!(
                        c.observations
                            .iter()
                            .filter(|o| o.region == RegionName::Output)
                            .all(|o| o.lane == 0)
                    );
                }
                assert_eq!(
                    c.observations
                        .iter()
                        .any(|o| o.region == RegionName::MutableBuffer(check.buffer)),
                    write
                );
                assert_eq!(
                    c.observations
                        .iter()
                        .filter(|o| o.id == "buffer.result.0")
                        .count(),
                    if !write || has("glc") {
                        if single_writer { 1 } else { 64 }
                    } else {
                        0
                    }
                );
                if has("glc") && single_writer {
                    let buf = c
                        .resources
                        .buffers
                        .iter()
                        .find(|b| b.id == check.buffer)
                        .unwrap();
                    if entry.key.name == "buffer_atomic_add" {
                        assert_eq!(
                            &c.resources.buffers[1].init_bytes[0..4],
                            &1u32.to_le_bytes()
                        );
                    } else if entry.key.name == "buffer_atomic_cmpswap" {
                        assert_eq!(
                            &c.resources.buffers[1].init_bytes[0..4],
                            &0x5030_0000u32.to_le_bytes()
                        );
                        assert_eq!(
                            &c.resources.buffers[1].init_bytes[256..260],
                            &buf.init_bytes[0..4]
                        );
                        assert_ne!(
                            &c.resources.buffers[1].init_bytes[0..4],
                            &buf.init_bytes[0..4]
                        );
                    }
                }
                if single_writer {
                    for host_wave in [64, 32] {
                        crate::kernel_gen::tests::assert_case_translates(&c, host_wave);
                    }
                }
            }
        }
        assert_eq!((count, single_writers), (66, 11));
    }

    #[test]
    fn global_loads_have_signed_offsets_and_per_lane_physical_checks() {
        let mut count = 0;
        for entry in manifest()
            .entries()
            .iter()
            .filter(|e| e.key.encoding == CensusEncoding::Flat)
        {
            count += 1;
            let witness = synthetic_witness(entry, Encoding::Global, |op| {
                asm::global(op, 32, 8, 6, 0).to_vec()
            });
            for id in cases(entry.id) {
                let c = emit_buffer_case(id, &witness).unwrap();
                let at = c.target_pc / 4;
                let imm = if id.variant == VariantId::Directed {
                    -16
                } else {
                    16
                };
                if entry.key.name == "global_load_dword" {
                    assert_eq!(
                        c.code[at..at + 2],
                        asm::global(op::GLOBAL_LOAD_DWORD, 32, 8, 6, imm)
                    );
                }
                assert_eq!(c.code[at + 2], asm::sopp(op::S_WAITCNT, 0));
                let ranges: Vec<_> = c
                    .resources
                    .direct_checks
                    .iter()
                    .filter(|a| a.buffer == INPUT_BUFFER_ID && a.signed_offset == i64::from(imm))
                    .collect();
                assert_eq!(ranges.len(), 64);
                assert!(ranges.windows(2).all(|p| p[0].base_offset + u64::from(p[0].width_bytes) == p[1].base_offset));
                assert_eq!(
                    c.observations
                        .iter()
                        .filter(|o| o.id.starts_with("global."))
                        .count(),
                    64 * ranges[0].width_bytes.div_ceil(4) as usize
                );
            }
        }
        assert_eq!(count, 5);
    }

    #[test]
    fn buffer_and_global_loads_seed_result_sentinels_and_u16_formats_are_nonzero() {
        for (format, len) in [(11, 2), (11, 128), (69, 8), (69, 512)] {
            let bytes = buffer_bytes(len, format);
            assert_eq!(bytes.len(), len as usize);
            let halfs: Vec<u16> = bytes
                .chunks_exact(2)
                .map(|c| u16::from_le_bytes([c[0], c[1]]))
                .collect();
            assert!(halfs.iter().all(|&v| v != 0));
            assert_eq!(
                halfs.iter().copied().collect::<BTreeSet<_>>().len(),
                halfs.len()
            );
        }
        let d16_entries: Vec<_> = manifest()
            .entries()
            .iter()
            .filter(|e| e.key.name == "buffer_load_format_d16_x")
            .collect();
        assert!(!d16_entries.is_empty());
        for entry in d16_entries {
            let has = |token: &str| entry.key.modifiers.iter().any(|s| s == token);
            let witness = synthetic_witness(entry, Encoding::Mubuf, |op| {
                let mut w = asm::mubuf(op, 4, 2, 12, int(0), 0, has("offen"), has("glc"));
                w[0] |= u32::from(has("idxen")) << 13;
                w.to_vec()
            });
            for id in cases(entry.id) {
                let case = emit_buffer_case(id, &witness).unwrap();
                let pre: Vec<_> = case.code[..case.target_pc / 4]
                    .iter()
                    .copied()
                    .chain([asm::sopp(op::S_ENDPGM, 0)])
                    .flat_map(u32::to_le_bytes)
                    .collect();
                let insts = gfx10::decode(&pre).unwrap();
                assert!(insts.iter().any(|i| {
                    i.name() == Some("v_or_b32")
                        && matches!(
                            i.fields(id.guest == Wave::W64),
                            Fields::Valu(v) if v.dst == Some(Operand::Vector { reg: V_TEST_RESULT_BASE, dwords: 1 })
                        )
                }));
                let check = &case.resources.buffer_checks[0];
                let buf = case
                    .resources
                    .buffers
                    .iter()
                    .find(|b| b.id == check.buffer)
                    .unwrap();
                assert_eq!(buf.format, 11);
                assert!(
                    buf.init_bytes
                        .chunks_exact(2)
                        .all(|c| u16::from_le_bytes([c[0], c[1]]) != 0)
                );
                for host_wave in [64, 32] {
                    crate::kernel_gen::tests::assert_case_translates(&case, host_wave);
                }
            }
        }
        let gl_entry = manifest()
            .entries()
            .iter()
            .find(|e| e.key.name == "global_load_ushort")
            .unwrap();
        let gl_witness = synthetic_witness(gl_entry, Encoding::Global, |op| {
            asm::global(op, 32, 8, 6, 0).to_vec()
        });
        for id in cases(gl_entry.id) {
            let case = emit_buffer_case(id, &gl_witness).unwrap();
            let pre: Vec<_> = case.code[..case.target_pc / 4]
                .iter()
                .copied()
                .chain([asm::sopp(op::S_ENDPGM, 0)])
                .flat_map(u32::to_le_bytes)
                .collect();
            let insts = gfx10::decode(&pre).unwrap();
            assert!(insts.iter().any(|i| {
                i.name() == Some("v_or_b32")
                    && matches!(
                        i.fields(id.guest == Wave::W64),
                        Fields::Valu(v) if v.dst == Some(Operand::Vector { reg: V_TEST_RESULT_BASE, dwords: 1 })
                    )
            }));
        }
    }

    #[test]
    fn partial_tail_buffer_cases_floor_and_translate_for_d3() {
        use vesuvite_shader::emit_spirv::types::op as spv_op;
        use vesuvite_shader::emit_spirv::{SpirvOptions, SubgroupPinStages};

        let cases = partial_tail_cases().expect("generate partial-tail buffer cases");
        assert_eq!(cases.len(), PARTIAL_TAIL_LENGTHS.len() * 2 * 3);

        for item in &cases {
            crate::resources::validate_resource_plan(&item.case.resources)
                .unwrap_or_else(|e| panic!("{}: invalid resource plan: {e}", item.name));
            let spec = &item.case.resources.buffers[2];
            assert_eq!(spec.init_bytes.len(), 16, "{}: 16B backing allocation", item.name);
            assert!(
                spec.init_bytes.chunks_exact(4).all(|w| u32::from_le_bytes(w.try_into().unwrap()) != 0),
                "{}: backing/tail bytes must be non-zero poison",
                item.name,
            );
            if item.byte_len < 4 {
                assert_eq!(item.expected_words[0][0], 0, "{}: <4B dword 0 must expect 0", item.name);
            } else {
                assert_eq!(
                    item.expected_words[0][0], PARTIAL_TAIL_VALID_WORD0,
                    "{}: full dword 0 must expect exact data",
                    item.name,
                );
                assert_eq!(item.expected_words[1][0], 0, "{}: partial tail dword 1 must expect 0", item.name);
                if item.dwords == 4 {
                    assert_eq!(
                        item.expected_words[0],
                        [PARTIAL_TAIL_VALID_WORD0, 0, 0, 0],
                        "{}: vec4 across partial tail must zero tail lanes",
                        item.name,
                    );
                }
            }

            for host_wave in [32u32, 64] {
                let stages = SubgroupPinStages::RADV_DEFAULT;
                let opts = SpirvOptions {
                    compiler: vesuvite_shader::CompilerProvenance::V2,
                    host_wave: Some(crate::selector::host_width(host_wave)),
                    pinnable_subgroup_stages: Some(stages),
                    pin32_stages: Some(if host_wave == 32 { stages } else { SubgroupPinStages(0) }),
                    pin64_stages: Some(if host_wave == 64 { stages } else { SubgroupPinStages(0) }),
                    heap_image_dims: true,
                    maximal_reconvergence: true,
                    robust_ssbo_loads: true,
                    ..SpirvOptions::default()
                };
                let selected = crate::vk_runner::with_emit_settings(host_wave, || {
                    vesuvite_shader::translate_selected_with(
                        &item.case.container,
                        &opts,
                        vesuvite_shader::Validation::Required,
                    )
                    .map_err(|e| invalid(item.case.id, e.to_string()))
                })
                .unwrap_or_else(|e| panic!("{} wave{host_wave}: {e}", item.name));
                assert!(
                    selected.translation_identity.as_ref().is_some_and(|id| id.options.robust_ssbo_loads),
                    "{}: D3 identity must attest robust_ssbo_loads",
                    item.name,
                );
                let array_lens = crate::vk_bindings::instructions(&selected.translated.shader.spirv)
                    .filter(|&(code, _)| code == spv_op::ARRAY_LENGTH)
                    .count();
                assert_eq!(
                    array_lens, 0,
                    "{} wave{host_wave}: load-only D3 partial-tail case must emit zero OpArrayLength",
                    item.name,
                );
                let mut job = crate::vk_bindings::build_job(&item.case, &selected.translated)
                    .unwrap_or_else(|e| panic!("{}: build_job failed: {e}", item.name));
                crate::vk_runner::normalize_set0_ssbo_ranges(&mut job.set0);
                let slot = job.set0[0].slots[LIVE_HEAP_SLOT as usize];
                if item.byte_len < 4 {
                    assert_eq!(slot, crate::gpu::Set0Desc::Null, "{}: <4B must floor to Null", item.name);
                } else {
                    assert!(
                        matches!(slot, crate::gpu::Set0Desc::Buffer { range: 4, .. }),
                        "{}: {}B must floor to 4B, got {slot:?}",
                        item.name,
                        item.byte_len,
                    );
                }
            }
        }
    }

    #[test]
    #[ignore]
    fn partial_tail_buffer_d3_matches_raw_and_expected() {
        let mut raw = crate::pm4_runner::RawGfx1036Runner::open().expect("open raw GFX1036 runner");
        let preflight = raw.run_self_tests().expect("raw GFX1036 self-tests");
        assert!(preflight.all_passed(), "raw preflight failed: {preflight:#?}");
        let mut vk = crate::vk_runner::open_all().expect("open Vulkan compute runners");
        let cases = partial_tail_cases().expect("generate partial-tail buffer cases");

        for item in &cases {
            let raw_rb = raw
                .run(&item.case)
                .unwrap_or_else(|e| panic!("raw {}: {e}", item.name));
            let raw_frame = crate::compare::verify_capture_frame(&item.case, &raw_rb);
            assert!(raw_frame.is_empty(), "raw {} frame errors: {raw_frame:?}", item.name);

            let check_expected = |who: &str, rb: &Readback| {
                let out = rb.regions.get(&RegionName::Output).expect("missing output region");
                for lane in 0..MAX_LANES {
                    for slot in 0..item.dwords {
                        let off = crate::capture::lane_record_offset(
                            lane as u16,
                            crate::capture::vgpr_slot_offset(slot),
                        ) as usize;
                        let got = u32::from_le_bytes(out[off..off + 4].try_into().unwrap());
                        let want = item.expected_words[lane][usize::from(slot)];
                        assert_eq!(
                            got, want,
                            "{who} {} lane {lane} word {slot}: got {got:#010x}, want {want:#010x}",
                            item.name,
                        );
                    }
                }
            };
            check_expected("raw", &raw_rb);

            let targets: &[Target] = match item.guest {
                Wave::W64 => &[Target::Radv64, Target::Radv32, Target::Rtx4090_32],
                Wave::W32 => &[Target::Radv32, Target::Rtx4090_32],
            };
            for &target in targets {
                let runner = match target {
                    Target::Radv64 => &mut vk.radv64,
                    Target::Radv32 => &mut vk.radv32,
                    Target::Rtx4090_32 => &mut vk.rtx4090_32,
                    Target::RawGfx1036 => unreachable!(),
                };
                let (vk_rb, array_len_ops) = runner
                    .run_d3_attested(&item.case)
                    .unwrap_or_else(|e| panic!("{target:?} {}: {e}", item.name));
                assert_eq!(
                    array_len_ops, 0,
                    "{target:?} {}: load-only D3 shader emitted {array_len_ops} OpArrayLength ops",
                    item.name,
                );
                let frame = crate::compare::verify_capture_frame(&item.case, &vk_rb);
                assert!(frame.is_empty(), "{target:?} {} frame errors: {frame:?}", item.name);
                let cmp = crate::compare::compare_readbacks(&item.case, &raw_rb, &vk_rb);
                assert!(
                    cmp.mismatches.is_empty(),
                    "{target:?} {} mismatched raw ({} mismatches, first {:?})",
                    item.name,
                    cmp.mismatches.len(),
                    cmp.mismatches.first(),
                );
                check_expected(&format!("{target:?}"), &vk_rb);
            }
        }
    }
}
