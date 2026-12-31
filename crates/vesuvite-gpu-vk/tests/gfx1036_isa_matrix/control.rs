use vesuvite_shader::gfx10::{self, Instruction};

use super::asm::{self, LITERAL, int, op};
use super::capture::{
    self, S_EXEC_HI_SNAP, S_EXEC_LO_SNAP, S_OUT_UAV, S_SCC_SNAP, S_VCC_HI_SNAP, S_VCC_LO_SNAP,
    V_IN_OFF, V_OUT_OFF,
};
use super::inputs::{self, MAX_LANES};
use super::kernel_gen::{KernelBuilder, OUTPUT_BUFFER_ID, build_input_load_v};
use super::types::{
    Case, CaseId, DirectAccessCheck, Failure, FailurePhase, LANE_RECORD_BYTES, POISON_OFFSET,
    PrecisionRule::ExactBits, ValueKind::Bits32, VariantId, Wave, Witness,
};

pub(super) const WAIT_VSCNT: u32 = 0xbbfd_0000;
const TAKEN: u32 = 0x1111_0001;
const UNTAKEN: u32 = 0x2222_0002;
const PREFETCH: u32 = 0xbfa0_0003;

pub(super) fn invalid(id: CaseId, detail: impl Into<String>) -> Failure {
    Failure {
        phase: FailurePhase::Generate,
        target: None,
        case: Some(id),
        detail: detail.into(),
        is_gpu_fault: false,
    }
}

fn check_compute_cell(id: CaseId, witness: &Witness) -> Result<(), Failure> {
    if id.variant == VariantId::GraphicsStage
        || super::manifest::manifest()
            .by_id(id.cell)
            .is_none_or(|entry| {
                entry.key != witness.key || entry.route != super::types::Route::Compute
            })
    {
        return Err(invalid(id, "expected a matching compute cell"));
    }
    Ok(())
}

pub(super) fn alu_template(id: CaseId, witness: &Witness) -> Result<Instruction, Failure> {
    check_compute_cell(id, witness)?;
    let bytes: Vec<_> = witness
        .words
        .iter()
        .copied()
        .chain([asm::sopp(op::S_ENDPGM, 0)])
        .flat_map(u32::to_le_bytes)
        .collect();
    let inst = gfx10::decode(&bytes)
        .map_err(|err| invalid(id, format!("invalid ALU witness: {err}")))?
        .into_iter()
        .next()
        .ok_or_else(|| invalid(id, "empty ALU witness"))?;
    if inst.words != witness.words
        || inst.opcode != witness.opcode
        || super::modifiers::cell_key_for_inst(&inst)? != witness.key
    {
        return Err(invalid(id, "ALU witness does not match its key or opcode"));
    }
    Ok(inst)
}

pub(super) fn begin(id: CaseId) -> KernelBuilder {
    let mut b = KernelBuilder::new(id.guest, false, u32::from(id.cell.0));
    b.emit_prologue();
    b
}

pub(super) fn complete(
    mut b: KernelBuilder,
    id: CaseId,
    witness: &Witness,
    coverage: &str,
) -> Result<Case, Failure> {
    b.emit_store_flags()
        .observe_standard_frame()
        .emit_store_completion()
        .emit_word(WAIT_VSCNT)
        .emit_epilogue();
    b.finalize(id, witness, coverage)
}

fn endpgm(mut b: KernelBuilder, id: CaseId, witness: &Witness) -> Result<Case, Failure> {
    b.emit_capture_flags()
        .emit_store_flags()
        .observe_standard_frame()
        .emit_store_completion()
        .emit_word(WAIT_VSCNT);
    b.mark_target_pc();
    b.sopp(op::S_ENDPGM, 0);
    // The reachable decoder stops here. Declare the unreachable store's register and bounds explicitly.
    b.note_vgpr_range(32, 1)
        .v_mov_lit(32, 0xbad0_dead)
        .global(
            op::GLOBAL_STORE_DWORD,
            32,
            V_OUT_OFF.into(),
            S_OUT_UAV.into(),
            POISON_OFFSET as i32,
        )
        .emit_word(WAIT_VSCNT)
        .sopp(op::S_ENDPGM, 0);
    for lane in [0, capture::TOTAL_LANES - 1] {
        b.add_direct_check(DirectAccessCheck {
            buffer: OUTPUT_BUFFER_ID,
            base_offset: u64::from(lane) * u64::from(LANE_RECORD_BYTES),
            signed_offset: POISON_OFFSET.into(),
            width_bytes: 4,
        });
    }
    b.finalize(id, witness, "exact")
}

fn branch(b: &mut KernelBuilder, id: CaseId, opcode: u32) {
    let first = id.variant == VariantId::Baseline;
    let target_cond = first
        == matches!(
            opcode,
            op::S_CBRANCH_SCC1 | op::S_CBRANCH_VCCNZ | op::S_CBRANCH_EXECNZ
        );
    let hi_lane = 1u64 << (id.guest.lanes() - 1);
    let cond_mask = if target_cond { hi_lane } else { 0 };
    let (vcc_mask, exec_mask, scc) = match opcode {
        op::S_CBRANCH_VCCZ | op::S_CBRANCH_VCCNZ => (cond_mask, None, true),
        op::S_CBRANCH_EXECZ | op::S_CBRANCH_EXECNZ => (hi_lane, Some(cond_mask), true),
        _ => (hi_lane, None, target_cond),
    };
    b.s_set_vcc(vcc_mask);
    if let Some(mask) = exec_mask {
        b.s_set_exec(mask);
    }
    b.s_set_scc(scc);
    let taken = b.label();
    let fallthrough = b.label();
    let join = b.label();
    b.mark_target_pc();
    if opcode == op::S_BRANCH {
        // Both unconditional variants jump over a trap tag, to different arms.
        b.branch(opcode, if first { taken } else { fallthrough })
            .s_mov_lit(36, 0xbad0_dead)
            .branch(op::S_BRANCH, join);
    } else {
        b.branch(opcode, taken);
    }
    b.bind(fallthrough)
        .s_mov_lit(36, UNTAKEN)
        .branch(op::S_BRANCH, join)
        .bind(taken)
        .s_mov_lit(36, TAKEN)
        .bind(join)
        .emit_capture_flags()
        .emit_restore_exec()
        .vop1(op::V_MOV_B32, 32, 36)
        .emit_store_tag(0, 32)
        .observe_tag(0, "branch.path");
}

fn checksum(b: &mut KernelBuilder, dst: u32) {
    b.emit_capture_flags().vop2(op::V_XOR_B32, dst, 36, 8);
    let regs: &[u8] = if b.guest_wave == Wave::W64 {
        &[
            S_SCC_SNAP,
            S_VCC_LO_SNAP,
            S_VCC_HI_SNAP,
            S_EXEC_LO_SNAP,
            S_EXEC_HI_SNAP,
        ]
    } else {
        &[S_SCC_SNAP, S_VCC_LO_SNAP, S_EXEC_LO_SNAP]
    };
    for &reg in regs {
        b.vop2(op::V_XOR_B32, dst, reg.into(), dst);
    }
}

fn preserve(b: &mut KernelBuilder, id: CaseId, target: u32) {
    let directed = id.variant == VariantId::Directed;
    b.s_set_exec(id.guest.full_mask())
        .s_mov_lit(36, if directed { 0x8000_0001 } else { 0x1234_abcd })
        .s_set_vcc(if directed {
            inputs::EXEC_W64_SPARSE_A
        } else {
            inputs::EXEC_W64_ALT_EVEN
        })
        .s_set_scc(directed);
    checksum(b, 32);
    b.mark_target_pc();
    b.emit_word(target);
    checksum(b, 33);
    b.emit_restore_exec()
        .emit_store_vgprs(&[32, 33, 8])
        .emit_store_sgpr_slot(0, 36)
        .observe_vgpr(0, "state.before", Bits32, ExactBits)
        .observe_vgpr(1, "state.after", Bits32, ExactBits)
        .observe_vgpr(2, "state.vgpr", Bits32, ExactBits)
        .observe_sgpr(0, "state.sgpr", Bits32, ExactBits);
}

fn barrier(b: &mut KernelBuilder) {
    // Each lane reads its partner across the wave32 boundary.
    b.set_lds_bytes(MAX_LANES as u32 * 4)
        .emit_lit(
            asm::vop2(op::V_XOR_B32, 9, LITERAL, V_IN_OFF.into()),
            32 * 4,
        )
        .ds(op::DS_WRITE_B32, 0, V_IN_OFF.into(), 8, 0)
        .wait_all();
    b.mark_target_pc();
    b.barrier()
        .ds(op::DS_READ_B32, 32, 9, 0, 0)
        .wait_all()
        .emit_capture_flags()
        .emit_store_vgpr_slot(0, 32)
        .observe_vgpr(0, "barrier.partner", Bits32, ExactBits);
}

pub fn emit_control_case(id: CaseId, witness: &Witness) -> Result<Case, Failure> {
    check_compute_cell(id, witness)?;
    if !matches!(witness.words.as_slice(), [word] if word & 0xffff_0000 == asm::sopp(witness.opcode.into(), 0))
    {
        return Err(invalid(id, "inconsistent SOPP witness"));
    }
    let mut b = begin(id);
    let name = witness.key.name.as_str();
    let mut coverage = "exact";
    match name {
        "s_endpgm" => return endpgm(b, id, witness),
        "s_branch" | "s_cbranch_scc0" | "s_cbranch_scc1" | "s_cbranch_vccz" | "s_cbranch_vccnz"
        | "s_cbranch_execz" | "s_cbranch_execnz" => {
            branch(&mut b, id, witness.opcode.into());
        }
        "s_inst_prefetch" | "s_nop" | "s_barrier" | "s_waitcnt" => {
            let col = b.add_input_column(inputs::u32_column(id.variant, 0));
            build_input_load_v(&mut b, 8, col);
            match name {
                "s_waitcnt" => {
                    // The shared load helper already emits its dependent wait.
                    b.target_pc = Some(b.pc_bytes() - 4);
                    b.vop2(op::V_XOR_B32, 32, int(37), 8)
                        .emit_capture_flags()
                        .emit_store_vgpr_slot(0, 32)
                        .observe_vgpr(0, "wait.loaded", Bits32, ExactBits);
                }
                "s_barrier" => barrier(&mut b),
                _ => {
                    coverage = "arch_state_preservation";
                    preserve(
                        &mut b,
                        id,
                        if name == "s_inst_prefetch" {
                            PREFETCH
                        } else {
                            asm::sopp(0, 3)
                        },
                    );
                }
            }
        }
        _ => {
            return Err(invalid(
                id,
                format!("unexpected control instruction {name}"),
            ));
        }
    }
    complete(b, id, witness, coverage)
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;
    use crate::manifest::manifest;
    use crate::types::{COMPLETION_SENTINEL, HwStage, POISON_SENTINEL, Route};

    pub(crate) fn fixture(words: &[u32]) -> Witness {
        let bytes: Vec<_> = words
            .iter()
            .copied()
            .chain([asm::sopp(op::S_ENDPGM, 0)])
            .flat_map(u32::to_le_bytes)
            .collect();
        let inst = gfx10::decode(&bytes).unwrap().remove(0);
        assert_eq!(inst.words, words);
        let key = crate::modifiers::cell_key_for_inst(&inst).unwrap();
        assert_eq!(manifest().by_key(&key).unwrap().route, Route::Compute);
        Witness {
            key,
            opcode: inst.opcode,
            words: words.to_vec(),
            stage: HwStage::Cs,
            wave: Wave::W64,
            hash: 0,
            offset: 0,
        }
    }

    pub(crate) fn ids(w: &Witness) -> impl Iterator<Item = CaseId> + use<> {
        let cell = manifest().by_key(&w.key).unwrap().id;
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

    #[test]
    fn endpgm_has_a_physical_but_unreachable_poison_store() {
        let end = asm::sopp(op::S_ENDPGM, 0);
        let w = fixture(&[end]);
        for id in ids(&w) {
            let case = emit_control_case(id, &w).unwrap();
            let pc = case.target_pc / 4;
            let store = asm::global(
                op::GLOBAL_STORE_DWORD,
                32,
                V_OUT_OFF.into(),
                S_OUT_UAV.into(),
                12,
            );
            assert_eq!(
                &case.code[pc - 1..],
                &[
                    WAIT_VSCNT,
                    end,
                    asm::vop1(op::V_MOV_B32, 32, LITERAL),
                    0xbad0_dead,
                    store[0],
                    store[1],
                    WAIT_VSCNT,
                    end
                ]
            );
            assert_eq!(case.code[pc - 4], COMPLETION_SENTINEL);
            let bytes: Vec<_> = case
                .code
                .iter()
                .copied()
                .flat_map(u32::to_le_bytes)
                .collect();
            assert_eq!(
                gfx10::decode(&bytes).unwrap().last().unwrap().offset,
                case.target_pc
            );
            let output = &case.resources.buffers[0].init_bytes;
            for lane in 0..capture::TOTAL_LANES {
                let off = capture::lane_record_offset(lane, POISON_OFFSET) as usize;
                assert_eq!(&output[off..off + 4], &POISON_SENTINEL.to_le_bytes());
            }
        }
    }

    #[test]
    fn synchronization_targets_have_real_producers_and_consumers() {
        for opcode in [op::S_WAITCNT, op::S_BARRIER] {
            let w = fixture(&[asm::sopp(opcode, 0)]);
            for id in ids(&w) {
                let case = emit_control_case(id, &w).unwrap();
                let pc = case.target_pc / 4;
                if opcode == op::S_BARRIER {
                    assert_eq!(case.launch.lds_bytes, 256);
                    assert_eq!(
                        &case.code[pc - 3..pc - 1],
                        &asm::ds(op::DS_WRITE_B32, 0, V_IN_OFF.into(), 8, 0)
                    );
                    assert_eq!(
                        &case.code[pc + 1..pc + 3],
                        &asm::ds(op::DS_READ_B32, 32, 9, 0, 0)
                    );
                } else {
                    assert_eq!(
                        &case.code[pc - 2..pc],
                        &asm::global(
                            op::GLOBAL_LOAD_DWORD,
                            8,
                            V_IN_OFF.into(),
                            capture::S_IN_CBV.into(),
                            0
                        )
                    );
                    assert_eq!(case.code[pc + 1], asm::vop2(op::V_XOR_B32, 32, int(37), 8));
                }
            }
        }
    }

    #[test]
    fn prefetch_is_bracketed_by_state_checksums() {
        let w = fixture(&[0xbfa0_ffff]);
        for id in ids(&w) {
            let case = emit_control_case(id, &w).unwrap();
            assert_eq!(case.coverage_kind, "arch_state_preservation");
            assert_eq!(case.code[case.target_pc / 4], PREFETCH);
            for field in ["state.before", "state.after"] {
                assert_eq!(
                    case.observations.iter().filter(|o| o.id == field).count(),
                    64
                );
            }
        }
    }

    #[test]
    fn branches_have_bounded_targets_and_store_a_path_tag() {
        for opcode in [
            op::S_BRANCH,
            op::S_CBRANCH_SCC0,
            op::S_CBRANCH_SCC1,
            op::S_CBRANCH_EXECZ,
            op::S_CBRANCH_EXECNZ,
            op::S_CBRANCH_VCCZ,
            op::S_CBRANCH_VCCNZ,
        ] {
            let w = fixture(&[asm::sopp(opcode, 0)]);
            for id in ids(&w) {
                let case = emit_control_case(id, &w).unwrap();
                let pc = case.target_pc / 4;
                let dst = pc + 1 + usize::from(case.code[pc] as u16);
                assert!(dst > pc + 1);
                let directed_jump = opcode == op::S_BRANCH && id.variant == VariantId::Directed;
                assert_eq!(
                    case.code[dst + 1],
                    if directed_jump { UNTAKEN } else { TAKEN }
                );
                assert!(
                    case.observations
                        .iter()
                        .any(|o| o.byte_offset == crate::types::TAGS_OFFSET)
                );
                if matches!(opcode, op::S_CBRANCH_EXECZ | op::S_CBRANCH_EXECNZ) {
                    let bytes: Vec<_> = case
                        .code
                        .iter()
                        .copied()
                        .flat_map(u32::to_le_bytes)
                        .collect();
                    let insts = gfx10::decode(&bytes).unwrap();
                    let cmp_idx = insts.iter().position(|i| i.name() == Some("v_cmp_ne_u32"));
                    let cmpx_idx = insts.iter().position(|i| i.name() == Some("v_cmpx_ne_u32"));
                    if let (Some(vcc_at), Some(exec_at)) = (cmp_idx, cmpx_idx) {
                        assert!(vcc_at < exec_at, "s_set_vcc must precede s_set_exec");
                    }
                }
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

    #[test]
    fn preserve_checksum_hashes_only_written_flag_snapshots_and_translates() {
        for word in [0xbfa0_ffff, asm::sopp(0, 3)] {
            let w = fixture(&[word]);
            for id in ids(&w) {
                let case = emit_control_case(id, &w).unwrap();
                let bytes: Vec<_> = case
                    .code
                    .iter()
                    .copied()
                    .flat_map(u32::to_le_bytes)
                    .collect();
                let insts = gfx10::decode(&bytes).unwrap();
                let xor_sgprs: Vec<u8> = insts
                    .iter()
                    .filter(|i| i.name() == Some("v_xor_b32"))
                    .filter_map(|i| match i.fields(id.guest == Wave::W64) {
                        gfx10::Fields::Valu(v) => match v.src.first() {
                            Some(gfx10::Operand::Scalar { code, .. })
                                if (S_SCC_SNAP..=S_EXEC_HI_SNAP).contains(code) =>
                            {
                                Some(*code)
                            }
                            _ => None,
                        },
                        _ => None,
                    })
                    .collect();
                let expected: &[u8] = if id.guest == Wave::W64 {
                    &[
                        S_SCC_SNAP,
                        S_VCC_LO_SNAP,
                        S_VCC_HI_SNAP,
                        S_EXEC_LO_SNAP,
                        S_EXEC_HI_SNAP,
                        S_SCC_SNAP,
                        S_VCC_LO_SNAP,
                        S_VCC_HI_SNAP,
                        S_EXEC_LO_SNAP,
                        S_EXEC_HI_SNAP,
                    ]
                } else {
                    &[
                        S_SCC_SNAP,
                        S_VCC_LO_SNAP,
                        S_EXEC_LO_SNAP,
                        S_SCC_SNAP,
                        S_VCC_LO_SNAP,
                        S_EXEC_LO_SNAP,
                    ]
                };
                assert_eq!(xor_sgprs, expected);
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

    #[test]
    fn conditional_branches_distinguish_all_five_alternative_opcodes() {
        const ALL_COND: [u32; 6] = [
            op::S_CBRANCH_SCC0,
            op::S_CBRANCH_SCC1,
            op::S_CBRANCH_VCCZ,
            op::S_CBRANCH_VCCNZ,
            op::S_CBRANCH_EXECZ,
            op::S_CBRANCH_EXECNZ,
        ];
        fn eval_cond(opcode: u32, state: (bool, bool, bool)) -> bool {
            let (scc, vcc_nonzero, exec_nonzero) = state;
            match opcode {
                op::S_CBRANCH_SCC0 => !scc,
                op::S_CBRANCH_SCC1 => scc,
                op::S_CBRANCH_VCCZ => !vcc_nonzero,
                op::S_CBRANCH_VCCNZ => vcc_nonzero,
                op::S_CBRANCH_EXECZ => !exec_nonzero,
                op::S_CBRANCH_EXECNZ => exec_nonzero,
                _ => unreachable!(),
            }
        }
        fn extract_predicates(case: &Case, wave64: bool) -> (bool, bool, bool) {
            let pc = case.target_pc / 4;
            let pre_bytes: Vec<_> = case.code[..pc]
                .iter()
                .copied()
                .chain([asm::sopp(op::S_ENDPGM, 0)])
                .flat_map(u32::to_le_bytes)
                .collect();
            let insts = gfx10::decode(&pre_bytes).unwrap();
            let mut scc = None;
            let mut vcc_nonzero = None;
            let mut exec_nonzero = Some(true);
            for inst in &insts {
                match (inst.name(), inst.fields(wave64)) {
                    (Some("s_cmp_eq_u32"), gfx10::Fields::Sop { src, .. }) => {
                        scc = Some(src[0] == src[1]);
                    }
                    (
                        Some("s_mov_b32" | "s_mov_b64"),
                        gfx10::Fields::Sop {
                            dst: Some(gfx10::Operand::Scalar { code, .. }),
                            src,
                            ..
                        },
                    ) if code == asm::VCC_LO as u8 => {
                        vcc_nonzero = Some(src != [gfx10::Operand::Const(128)]);
                    }
                    (
                        Some("s_mov_b32" | "s_mov_b64"),
                        gfx10::Fields::Sop {
                            dst: Some(gfx10::Operand::Scalar { code, .. }),
                            src,
                            ..
                        },
                    ) if code == asm::EXEC_LO as u8 => {
                        exec_nonzero = Some(src != [gfx10::Operand::Const(128)]);
                    }
                    (Some("v_cmp_ne_u32"), _) => vcc_nonzero = Some(true),
                    (Some("v_cmpx_ne_u32"), _) => exec_nonzero = Some(true),
                    _ => {}
                }
            }
            (
                scc.expect("branch must seed SCC"),
                vcc_nonzero.expect("branch must seed VCC"),
                exec_nonzero.expect("branch must have EXEC state"),
            )
        }

        for opcode in ALL_COND {
            let w = fixture(&[asm::sopp(opcode, 0)]);
            let cell = manifest().by_key(&w.key).unwrap().id;
            for guest in [Wave::W64, Wave::W32] {
                let base_id = CaseId {
                    cell,
                    guest,
                    variant: VariantId::Baseline,
                };
                let dir_id = CaseId {
                    cell,
                    guest,
                    variant: VariantId::Directed,
                };
                let base_case = emit_control_case(base_id, &w).unwrap();
                let dir_case = emit_control_case(dir_id, &w).unwrap();
                let wave64 = guest == Wave::W64;
                let base = extract_predicates(&base_case, wave64);
                let dir = extract_predicates(&dir_case, wave64);
                match opcode {
                    op::S_CBRANCH_SCC0 | op::S_CBRANCH_SCC1 => {
                        assert_ne!(base.0, dir.0, "SCC must toggle for {opcode:#x} {guest:?}");
                        assert_eq!(base.1, dir.1, "VCC must stay constant for {opcode:#x}");
                        assert_eq!(base.2, dir.2, "EXEC must stay constant for {opcode:#x}");
                    }
                    op::S_CBRANCH_VCCZ | op::S_CBRANCH_VCCNZ => {
                        assert_eq!(base.0, dir.0, "SCC must stay constant for {opcode:#x}");
                        assert_ne!(base.1, dir.1, "VCC must toggle for {opcode:#x} {guest:?}");
                        assert_eq!(base.2, dir.2, "EXEC must stay constant for {opcode:#x}");
                    }
                    op::S_CBRANCH_EXECZ | op::S_CBRANCH_EXECNZ => {
                        assert_eq!(base.0, dir.0, "SCC must stay constant for {opcode:#x}");
                        assert_eq!(base.1, dir.1, "VCC must stay constant for {opcode:#x}");
                        assert_ne!(base.2, dir.2, "EXEC must toggle for {opcode:#x} {guest:?}");
                    }
                    _ => unreachable!(),
                }
                let intended = (eval_cond(opcode, base), eval_cond(opcode, dir));
                assert_eq!(
                    intended,
                    (true, false),
                    "intended opcode {opcode:#x} must take Baseline and fall through Directed"
                );
                for alt in ALL_COND {
                    if alt == opcode {
                        continue;
                    }
                    let alt_path = (eval_cond(alt, base), eval_cond(alt, dir));
                    assert_ne!(
                        alt_path, intended,
                        "alternative opcode {alt:#x} aliases {opcode:#x} on {guest:?}: base={base:?} dir={dir:?}"
                    );
                }
            }
        }
    }
}
