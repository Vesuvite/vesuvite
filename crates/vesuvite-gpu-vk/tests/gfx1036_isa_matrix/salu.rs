use vesuvite_shader::gfx10::{Encoding, Fields, Instruction, Operand};

use super::asm::{self, LITERAL, int, op, v};
use super::capture::observe_buffer_region;
use super::control::{WAIT_VSCNT, alu_template, begin, complete, invalid};
use super::inputs::{self, COLUMN_BYTES, F32_HALFWAY_A, MAX_LANES};
use super::kernel_gen::{
    KernelBuilder, ROOT_KIND_UAV, S_EXTRA_ROOT_BASE, V_IN_OFF, build_input_load_v,
    build_seed_vgpr_sentinel,
};
use super::types::{
    BufferSpec, BufferUsage, Case, CaseId, DirectAccessCheck, Failure, PrecisionRule::ExactBits,
    RootArg, RootSlot, ValueKind, VariantId, Wave, Witness,
};

const GETPC: u32 = 0x1f;
const SETPC: u32 = 0x20;
const MODE_ROUND_16_64: u32 = 0xba80_0881;
const GLOBAL_GLC: u32 = 1 << 16;
const WAIT_VMCNT0: u32 = 0x3f70;
const DST: u32 = 40;

fn seed_flags(b: &mut KernelBuilder, id: CaseId, exec: u64) {
    b.s_set_vcc(if id.variant == VariantId::Directed {
        inputs::EXEC_W64_CROSS_HALF
    } else {
        inputs::EXEC_W64_ALT_ODD
    })
    .s_set_exec(exec & id.guest.full_mask())
    .s_set_scc(id.variant == VariantId::Directed);
}

fn is_lane_mask_salu(name: &str) -> bool {
    matches!(
        name,
        "s_and_saveexec_b32"
            | "s_and_saveexec_b64"
            | "s_or_saveexec_b32"
            | "s_or_saveexec_b64"
            | "s_andn2_wrexec_b32"
            | "s_andn2_wrexec_b64"
            | "s_wqm_b32"
            | "s_wqm_b64"
    )
}

fn mode_round_trip(b: &mut KernelBuilder, id: CaseId) {
    b.v_mov_lit(8, F32_HALFWAY_A)
        .vop1(op::V_MOV_B32, 32, int(0))
        .vop1(op::V_MOV_B32, 33, int(0));
    seed_flags(b, id, id.guest.full_mask());
    b.mark_target_pc();
    b.emit_pair([MODE_ROUND_16_64, 3])
        .sopp(0, 3)
        .vop1(op::V_CVT_F16_F32, 32, v(8))
        .emit_pair([MODE_ROUND_16_64, 0])
        .sopp(0, 3)
        .vop1(op::V_CVT_F16_F32, 33, v(8))
        .emit_capture_flags()
        .emit_restore_exec()
        .emit_store_vgprs(&[32, 33])
        .observe_vgpr(0, "mode.rtz", ValueKind::Bits32, ExactBits)
        .observe_vgpr(1, "mode.rne", ValueKind::Bits32, ExactBits);
}

fn pc_delta(b: &mut KernelBuilder, id: CaseId) {
    seed_flags(b, id, id.guest.full_mask());
    b.sop1(GETPC, 36, 0);
    if id.variant == VariantId::Directed {
        b.sopp(0, 3);
    }
    b.mark_target_pc();
    b.sop1(GETPC, DST, 0)
        .emit_capture_flags()
        .emit_restore_exec()
        .sop2(op::S_SUB_U32, DST, DST, 36)
        .sop2(op::S_SUBB_U32, DST + 1, DST + 1, 37)
        .emit_store_sgprs(&[40, 41])
        .observe_sgpr(0, "pc.delta", ValueKind::Bits64, ExactBits);
}

fn far_jump(b: &mut KernelBuilder, id: CaseId) {
    seed_flags(b, id, id.guest.full_mask());
    b.s_mov_lit(
        DST,
        if id.variant == VariantId::Directed {
            0x2222_0002
        } else {
            0x1111_0001
        },
    )
    .sop1(GETPC, 36, 0);
    let base = b.pc_bytes();
    b.emit_lit(asm::sop2(op::S_ADD_U32, 36, 36, LITERAL), 0)
        .sop2(op::S_ADDC_U32, 37, 37, int(0))
        .s_set_scc(id.variant == VariantId::Directed);
    b.mark_target_pc();
    b.sop1(SETPC, 0, 36).s_mov_lit(DST, 0xbad0_dead);
    b.code[base / 4 + 1] = (b.pc_bytes() - base) as u32;
    b.emit_capture_flags()
        .emit_restore_exec()
        .emit_store_sgpr_slot(0, 40)
        .observe_sgpr(0, "pc.jump_tag", ValueKind::Bits32, ExactBits);
}

fn scalar_words(id: CaseId, name: &str) -> [u32; 6] {
    let directed = id.variant == VariantId::Directed;
    let table = inputs::scalar_u64_inputs(id.variant);
    let [mut a, mut ah] = inputs::split_u64(table[if directed { 6 } else { 9 }]);
    let [mut b, mut bh] = inputs::split_u64(table[if directed { 5 } else { 4 }]);
    let mut old = inputs::sgpr_sentinel(DST as u8);
    match name {
        "s_add_u32" | "s_add_i32" | "s_addc_u32" | "s_addk_i32" => {
            a = if directed { u32::MAX } else { i32::MAX as u32 };
            b = 1;
            old = a;
        }
        "s_sub_u32" | "s_sub_i32" | "s_subb_u32" => {
            a = if directed { 0 } else { i32::MIN as u32 };
            b = 1;
        }
        "s_abs_i32" => {
            a = if directed {
                0x8000_0000
            } else {
                (-12345i32) as u32
            }
        }
        "s_ff1_i32_b64" | "s_bcnt1_i32_b64" if directed => {
            a = 0;
            ah = 1 << 31;
        }
        "s_ff1_i32_b32" | "s_flbit_i32_b32" if directed => a = 0,
        "s_bitset0_b32" | "s_bitset1_b32" => {
            a = if directed { 31 } else { 7 };
            old = if name == "s_bitset0_b32" { u32::MAX } else { 0 };
        }
        "s_bfe_i32" | "s_bfe_u32" => b = if directed { 0x0001_001f } else { 0x000c_0005 },
        "s_bfm_b32" => {
            a = if directed { 31 } else { 7 };
            b = 3;
        }
        n if n.contains("shl") || n.contains("shr") => b = if directed { 63 } else { 5 },
        n if n.contains("exec") || n.starts_with("s_wqm_") => {
            [a, ah] = inputs::split_u64(if directed {
                inputs::EXEC_W64_CROSS_HALF
            } else {
                inputs::EXEC_W64_SPARSE_A
            });
        }
        n if n.starts_with("s_cmpk_") => old = if directed { 0x8000_0000 } else { 7 },
        n if n.starts_with("s_cmp_") => {
            if directed {
                a = 0x8000_0000;
                b = 1;
            } else {
                b = a;
                bh = ah;
            }
        }
        _ => {}
    }
    [a, ah, b, bh, old, inputs::sgpr_sentinel(41)]
}

fn scalar_alu(b: &mut KernelBuilder, id: CaseId, inst: &Instruction) -> Result<(), Failure> {
    let Fields::Sop { src, dst, .. } = inst.fields(id.guest == Wave::W64) else {
        return Err(invalid(id, "expected scalar ALU instruction"));
    };
    let name = inst.name().unwrap_or_default();
    let values = scalar_words(id, name);
    for (reg, value) in (36..).zip(values) {
        b.s_mov_lit(reg, value);
    }
    if is_lane_mask_salu(name) {
        let mask = u64::from(values[0]) | (u64::from(values[1]) << 32);
        b.s_set_mask_sgpr(36, mask);
    }
    let exec = if id.variant == VariantId::Directed {
        inputs::EXEC_W64_SPARSE_B
    } else if name.contains("exec") {
        inputs::EXEC_W64_ALT_EVEN
    } else {
        id.guest.full_mask()
    };
    seed_flags(b, id, exec);
    let opcode = u32::from(inst.opcode);
    let source = |i: usize| {
        if matches!(src[i], Operand::Literal(_)) {
            LITERAL
        } else {
            36 + i as u32 * 2
        }
    };
    let word = match inst.encoding {
        Encoding::Sop1 => asm::sop1(opcode, DST, source(0)),
        Encoding::Sop2 => asm::sop2(opcode, DST, source(0), source(1)),
        Encoding::Sopc => asm::sopc(opcode, source(0), source(1)),
        Encoding::Sopk
            if name.starts_with("s_cmpk_")
                || matches!(
                    name,
                    "s_movk_i32" | "s_cmovk_i32" | "s_mulk_i32" | "s_addk_i32" | "s_getreg_b32"
                ) =>
        {
            let imm = if name == "s_getreg_b32" {
                0x1801
            } else if id.variant == VariantId::Directed {
                0x8001
            } else {
                7
            };
            0xb000_0000 | (opcode << 23) | (DST << 16) | imm
        }
        _ => return Err(invalid(id, "unexpected scalar instruction")),
    };
    b.mark_target_pc();
    b.emit_word(word);
    if let Some(i) = src
        .iter()
        .position(|operand| matches!(operand, Operand::Literal(_)))
    {
        b.emit_word(values[i * 2]);
    }
    b.emit_capture_flags().emit_restore_exec();
    if let Some(Operand::Scalar { dwords, .. }) = dst {
        let kind = if dwords == 2 {
            ValueKind::Bits64
        } else {
            ValueKind::Bits32
        };
        b.emit_store_sgprs(&[40, 41][..usize::from(dwords)])
            .observe_sgpr(0, "scalar.result", kind, ExactBits);
    }
    Ok(())
}

fn waitcnt_vscnt(b: &mut KernelBuilder, id: CaseId) {
    let scratch = b.alloc_buffer_id();
    let init_bytes: Vec<u8> = (0..MAX_LANES as u32)
        .flat_map(|lane| (0x0bad_0000 | lane).to_le_bytes())
        .collect();
    b.add_buffer(BufferSpec {
        id: scratch,
        name: "vscnt_scratch".to_owned(),
        usage: BufferUsage::StorageReadWrite,
        stride: 0,
        num_records: COLUMN_BYTES,
        format: 20,
        oob_select: 3,
        init_bytes,
        guard_tail_bytes: 64,
        readback: true,
    });
    b.add_root_arg(RootArg::BufferBda {
        slot: RootSlot(4),
        buffer: scratch,
        kind: ROOT_KIND_UAV,
    })
    .add_direct_check(DirectAccessCheck {
        buffer: scratch,
        base_offset: 0,
        signed_offset: 0,
        width_bytes: 4,
    })
    .add_direct_check(DirectAccessCheck {
        buffer: scratch,
        base_offset: u64::from((MAX_LANES - 1) as u32) * 4,
        signed_offset: 0,
        width_bytes: 4,
    });
    let col = b.add_input_column(inputs::u32_column(id.variant, 0));
    build_input_load_v(b, 8, col);
    build_seed_vgpr_sentinel(b, 32);
    seed_flags(b, id, id.guest.full_mask());
    let mut store = asm::global(
        op::GLOBAL_STORE_DWORD,
        8,
        V_IN_OFF.into(),
        S_EXTRA_ROOT_BASE.into(),
        0,
    );
    store[0] |= GLOBAL_GLC;
    let mut load = asm::global(
        op::GLOBAL_LOAD_DWORD,
        32,
        V_IN_OFF.into(),
        S_EXTRA_ROOT_BASE.into(),
        0,
    );
    load[0] |= GLOBAL_GLC;
    b.emit_pair(store);
    b.mark_target_pc();
    b.emit_word(WAIT_VSCNT)
        .emit_pair(load)
        .sopp(op::S_WAITCNT, WAIT_VMCNT0)
        .emit_capture_flags()
        .emit_restore_exec()
        .emit_store_vgpr_slot(0, 32)
        .observe_vgpr(0, "wait.loaded", ValueKind::Bits32, ExactBits)
        .push_observations(observe_buffer_region(
            scratch,
            "wait.store",
            0,
            MAX_LANES as u32,
            4,
            ValueKind::Bits32,
            ExactBits,
        ));
}

pub fn emit_salu_case(id: CaseId, witness: &Witness) -> Result<Case, Failure> {
    let inst = alu_template(id, witness)?;
    let mut b = begin(id);
    match witness.key.name.as_str() {
        "s_setreg_imm32_b32" => mode_round_trip(&mut b, id),
        "s_getpc_b64" => pc_delta(&mut b, id),
        "s_setpc_b64" => far_jump(&mut b, id),
        "s_waitcnt_vscnt" => waitcnt_vscnt(&mut b, id),
        _ => scalar_alu(&mut b, id, &inst)?,
    }
    complete(b, id, witness, "exact")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::capture::{S_CSELECT_B32, S_SCC_SNAP};
    use crate::control::tests::{fixture, ids};

    #[test]
    fn setreg_only_changes_mode_rounding_and_restores_it() {
        let w = fixture(&[0xba80_1019, 0xdead_beef]);
        for id in ids(&w) {
            let case = emit_salu_case(id, &w).unwrap();
            let pc = case.target_pc / 4;
            assert_eq!(
                &case.code[pc..pc + 8],
                &[
                    0xba80_0881,
                    3,
                    0xbf80_0003,
                    0x7e40_1508,
                    0xba80_0881,
                    0,
                    0xbf80_0003,
                    0x7e42_1508
                ]
            );
            assert!(case.code[..pc].contains(&0x3f80_1800));
            for field in ["mode.rtz", "mode.rne"] {
                assert_eq!(
                    case.observations
                        .iter()
                        .filter(|o| o.id == field
                            && o.precision == ExactBits
                            && o.mask == u64::from(u32::MAX))
                        .count(),
                    64
                );
            }
        }
    }

    #[test]
    fn setpc_skips_poison_and_getpc_only_exports_the_delta() {
        for opcode in [GETPC, SETPC] {
            let w = fixture(&[asm::sop1(opcode, 0, 0)]);
            for id in ids(&w) {
                let case = emit_salu_case(id, &w).unwrap();
                let pc = case.target_pc / 4;
                let next = if opcode == SETPC {
                    assert_eq!(case.code[pc + 2], 0xbad0_dead);
                    assert_eq!(case.code[pc - 3], 28);
                    pc + 3
                } else {
                    assert!(
                        case.observations
                            .iter()
                            .any(|o| o.id == "pc.delta" && o.kind == ValueKind::Bits64)
                    );
                    pc + 1
                };
                assert_eq!(
                    case.code[next],
                    asm::sop2(S_CSELECT_B32, S_SCC_SNAP.into(), int(1), int(0))
                );
            }
        }
    }

    #[test]
    fn scalar_literal_is_controlled_and_flags_are_captured_first() {
        let w = fixture(&[asm::sop2(op::S_ADD_U32, 6, 1, LITERAL), 0xbaad_f00d]);
        for id in ids(&w) {
            let case = emit_salu_case(id, &w).unwrap();
            let pc = case.target_pc / 4;
            assert_eq!(
                &case.code[pc..pc + 3],
                &[
                    asm::sop2(op::S_ADD_U32, DST, 36, LITERAL),
                    1,
                    asm::sop2(S_CSELECT_B32, S_SCC_SNAP.into(), int(1), int(0))
                ]
            );
            let host_waves: &[u32] = if id.guest == Wave::W64 {
                &[64, 32]
            } else {
                &[32]
            };
            for &host_wave in host_waves {
                crate::kernel_gen::tests::assert_case_translates(&case, host_wave);
            }
        }
    }

    #[test]
    fn lane_mask_salu_and_w64_directed_cases_translate_cleanly() {
        let cases_w64 = [
            asm::sop1(op::S_AND_SAVEEXEC_B64, 4, 6),
            asm::sop1(op::S_OR_SAVEEXEC_B64, 4, 6),
            asm::sop1(0x3a, 4, 6),
            asm::sop1(op::S_WQM_B64, 4, 6),
            asm::sop2(op::S_AND_B64, 4, 6, 8),
        ];
        for word in cases_w64 {
            let w = fixture(&[word]);
            for id in ids(&w).filter(|id| id.guest == Wave::W64) {
                let case = emit_salu_case(id, &w).unwrap();
                let bytes: Vec<_> = case
                    .code
                    .iter()
                    .copied()
                    .flat_map(u32::to_le_bytes)
                    .collect();
                let insts = vesuvite_shader::gfx10::decode(&bytes).unwrap();
                let cmp_vcc = insts
                    .iter()
                    .position(|i| i.encoding == Encoding::Vopc && i.name() == Some("v_cmp_ne_u32"));
                let cmpx_exec = insts.iter().position(|i| {
                    i.encoding == Encoding::Vopc && i.name() == Some("v_cmpx_ne_u32")
                });
                if let (Some(vcc_at), Some(exec_at)) = (cmp_vcc, cmpx_exec) {
                    assert!(vcc_at < exec_at, "s_set_vcc must precede s_set_exec");
                }
                for host_wave in [64, 32] {
                    crate::kernel_gen::tests::assert_case_translates(&case, host_wave);
                }
            }
        }
        let cases_w32 = [
            asm::sop1(0x3c, 4, 6),
            asm::sop1(0x3d, 4, 6),
            asm::sop1(0x47, 4, 6),
            asm::sop1(0x09, 4, 6),
        ];
        for word in cases_w32 {
            let w = fixture(&[word]);
            for id in ids(&w).filter(|id| id.guest == Wave::W32) {
                let case = emit_salu_case(id, &w).unwrap();
                crate::kernel_gen::tests::assert_case_translates(&case, 32);
            }
        }
    }

    #[test]
    fn waitcnt_vscnt_round_trips_through_scratch_buffer_and_translates() {
        use crate::types::{BufferId, RegionName};

        let w = fixture(&[WAIT_VSCNT]);
        let mut expected_store = asm::global(
            op::GLOBAL_STORE_DWORD,
            8,
            V_IN_OFF.into(),
            S_EXTRA_ROOT_BASE.into(),
            0,
        );
        expected_store[0] |= GLOBAL_GLC;
        let mut expected_load = asm::global(
            op::GLOBAL_LOAD_DWORD,
            32,
            V_IN_OFF.into(),
            S_EXTRA_ROOT_BASE.into(),
            0,
        );
        expected_load[0] |= GLOBAL_GLC;

        for id in ids(&w) {
            let case = emit_salu_case(id, &w).unwrap();
            let pc = case.target_pc / 4;
            assert_eq!(&case.code[pc - 2..pc], &expected_store);
            assert_eq!(case.code[pc], WAIT_VSCNT);
            assert_eq!(&case.code[pc + 1..pc + 3], &expected_load);
            assert_eq!(case.code[pc + 3], asm::sopp(op::S_WAITCNT, WAIT_VMCNT0));
            assert!(case.resources.buffers.iter().any(|buf| {
                buf.id == BufferId(2) && buf.usage == BufferUsage::StorageReadWrite && buf.readback
            }));
            assert!(case.resources.root_args.iter().any(|arg| {
                *arg == RootArg::BufferBda {
                    slot: RootSlot(4),
                    buffer: BufferId(2),
                    kind: ROOT_KIND_UAV,
                }
            }));
            assert_eq!(
                case.observations
                    .iter()
                    .filter(|o| o.id == "wait.loaded" && o.region == RegionName::Output)
                    .count(),
                MAX_LANES
            );
            assert_eq!(
                case.observations
                    .iter()
                    .filter(|o| o.region == RegionName::MutableBuffer(BufferId(2)))
                    .count(),
                MAX_LANES
            );
            let host_waves: &[u32] = if id.guest == Wave::W64 {
                &[64, 32]
            } else {
                &[32]
            };
            for &host_wave in host_waves {
                crate::kernel_gen::tests::assert_case_translates(&case, host_wave);
            }
        }
    }
}
