use std::collections::BTreeSet;

use vesuvite_shader::gfx10::{self, Fields, Instruction, Operand};

use super::asm::{self, EXEC_LO, LITERAL, VCC_LO, WAIT_ALL, int, neg, op, v};
use super::capture::{
    self, TOTAL_LANES, V_SCRATCH_TMP, extra_slot_offset, sgpr_slot_offset, tag_slot_offset,
    value_kind_bytes, vgpr_slot_offset,
};
pub use super::capture::{
    S_EXTRA_ROOT_BASE, S_GUEST_TABLE, S_IN_CBV, S_OUT_UAV, S_SCC_SNAP, S_TEST_OPERAND_BASE,
    S_TEST_RSRC, S_TEST_SAMPLER, V_IN_OFF, V_LOCAL_ID, V_OUT_OFF, V_SCRATCH_ADDR, V_SCRATCH_DATA,
    V_TEST_OPERAND_BASE, V_TEST_RESULT_BASE,
};
use super::inputs::{
    COLUMN_BYTES, InputSpec, MAX_LANES, build_input_buffer, dst_sentinel_base, sgpr_sentinel,
    split_u64_column,
};
use super::types::{
    BufferAccessCheck, BufferId, BufferSpec, BufferUsage, CASE_TAG_OFFSET, COMPLETION_OFFSET, Case,
    CaseId, DirectAccessCheck, EXEC_HI_OFFSET, EXEC_LO_OFFSET, Failure, FailurePhase, HeapEntry,
    HeapTableBinding, ImageId, ImageSpec, LANE_RECORD_BYTES, LOCAL_ID_OFFSET, Launch, Observation,
    PrecisionRule, RAW_DX10_CLAMP, RAW_FLOAT_MODE, RAW_IEEE_MODE, RegionName, ResourcePlan,
    RootArg, RootSlot, SCC_OFFSET, SamplerId, SamplerSpec, VCC_HI_OFFSET, VCC_LO_OFFSET, ValueKind,
    Wave, Witness,
};

pub const MAX_VGPRS: u16 = 64;
pub const MAX_SGPRS: u16 = 104;
pub const DEFAULT_THREADS: [u32; 3] = [64, 1, 1];
pub const DEFAULT_GROUPS: [u32; 3] = [1, 1, 1];
pub const DEFAULT_USER_SGPRS: u8 = 8;

pub const OUTPUT_BUFFER_ID: BufferId = BufferId(0);
pub const INPUT_BUFFER_ID: BufferId = BufferId(1);
pub const FIRST_EXTRA_BUFFER_ID: u32 = 2;
pub const ROOT_KIND_SRV: u32 = 0;
pub const ROOT_KIND_CBV: u32 = 2;
pub const ROOT_KIND_UAV: u32 = 3;

const MAX_GLOBAL_IMM_OFFSET: u64 = 2047;
const GENERAL_SGPR_LIMIT: u8 = 106;
const V_CMPX_NE_U32: u32 = 0xd5;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Label(usize);

pub struct KernelBuilder {
    pub code: Vec<u32>,
    pub target_pc: Option<usize>,
    pub max_vgpr: u16,
    pub max_sgpr: u16,
    pub lds_bytes: u32,
    pub guest_wave: Wave,
    pub lane_local: bool,
    pub resources: ResourcePlan,
    pub observations: Vec<Observation>,
    pub input_columns: Vec<Vec<u32>>,
    input_scalars: Vec<u32>,
    case_tag: u32,
    user_sgpr_count: u8,
    float_mode: u8,
    dx10_clamp: bool,
    ieee_mode: bool,
    threads: [u32; 3],
    groups: [u32; 3],
    prologue_end_pc: Option<usize>,
    labels: Vec<Option<usize>>,
    fixups: Vec<(usize, Label)>,
    next_buffer_id: u32,
    next_image_id: u32,
    next_sampler_id: u32,
}

impl KernelBuilder {
    pub fn new(guest_wave: Wave, lane_local: bool, case_tag: u32) -> Self {
        let output_buf = BufferSpec {
            id: OUTPUT_BUFFER_ID,
            name: "output_uav".to_owned(),
            usage: BufferUsage::OutputUav,
            stride: 0,
            num_records: u32::from(TOTAL_LANES) * LANE_RECORD_BYTES,
            format: 0,
            oob_select: 3,
            init_bytes: capture::init_output_buffer(u32::from(TOTAL_LANES)),
            guard_tail_bytes: LANE_RECORD_BYTES,
            readback: true,
        };
        let input_buf = BufferSpec {
            id: INPUT_BUFFER_ID,
            name: "input_srv".to_owned(),
            usage: BufferUsage::StorageReadOnly,
            stride: 0,
            num_records: COLUMN_BYTES,
            format: 0,
            oob_select: 3,
            init_bytes: vec![0u8; COLUMN_BYTES as usize],
            guard_tail_bytes: LANE_RECORD_BYTES,
            readback: false,
        };
        let resources = ResourcePlan {
            root_args: vec![
                RootArg::Constants {
                    slot: RootSlot(0),
                    words: vec![case_tag, 0, 0, 0],
                },
                RootArg::BufferBda {
                    slot: RootSlot(1),
                    buffer: OUTPUT_BUFFER_ID,
                    kind: ROOT_KIND_UAV,
                },
                RootArg::BufferBda {
                    slot: RootSlot(2),
                    buffer: INPUT_BUFFER_ID,
                    kind: ROOT_KIND_SRV,
                },
            ],
            buffers: vec![output_buf, input_buf],
            images: Vec::new(),
            samplers: Vec::new(),
            table_bindings: Vec::new(),
            buffer_checks: Vec::new(),
            direct_checks: Vec::new(),
        };
        Self {
            code: Vec::new(),
            target_pc: None,
            max_vgpr: 1,
            max_sgpr: u16::from(DEFAULT_USER_SGPRS),
            lds_bytes: 0,
            guest_wave,
            lane_local,
            resources,
            observations: Vec::new(),
            input_columns: Vec::new(),
            input_scalars: Vec::new(),
            case_tag,
            user_sgpr_count: DEFAULT_USER_SGPRS,
            float_mode: RAW_FLOAT_MODE,
            dx10_clamp: RAW_DX10_CLAMP,
            ieee_mode: RAW_IEEE_MODE,
            threads: DEFAULT_THREADS,
            groups: DEFAULT_GROUPS,
            prologue_end_pc: None,
            labels: Vec::new(),
            fixups: Vec::new(),
            next_buffer_id: FIRST_EXTRA_BUFFER_ID,
            next_image_id: 0,
            next_sampler_id: 0,
        }
    }

    pub fn case_tag(&self) -> u32 {
        self.case_tag
    }

    pub fn active_lanes(&self) -> u16 {
        self.threads[0] as u16
    }

    pub fn prologue_end_pc(&self) -> Option<usize> {
        self.prologue_end_pc
    }

    pub fn set_threads(&mut self, threads: [u32; 3]) -> &mut Self {
        let lanes = threads[0];
        assert!(
            threads[1] == 1 && threads[2] == 1 && (1..=u32::from(TOTAL_LANES)).contains(&lanes),
            "expected 1D threads in 1..={TOTAL_LANES}, got {threads:?}"
        );
        assert!(
            self.lane_local || lanes == u32::from(TOTAL_LANES),
            "shrinking threads below {TOTAL_LANES} requires lane_local mode"
        );
        self.threads = threads;
        if let Some(buf) = self
            .resources
            .buffers
            .iter_mut()
            .find(|b| b.id == OUTPUT_BUFFER_ID)
        {
            buf.num_records = lanes * LANE_RECORD_BYTES;
            buf.init_bytes = capture::init_output_buffer(lanes);
        }
        let max_base = u64::from(lanes - 1) * u64::from(LANE_RECORD_BYTES);
        if max_base == 0 {
            self.resources
                .direct_checks
                .retain(|c| c.buffer != OUTPUT_BUFFER_ID || c.base_offset == 0);
        } else {
            for check in &mut self.resources.direct_checks {
                if check.buffer == OUTPUT_BUFFER_ID && check.base_offset > max_base {
                    check.base_offset = max_base;
                }
            }
        }
        let active = lanes as u16;
        self.observations
            .retain(|obs| obs.region != RegionName::Output || obs.lane < active);
        self
    }

    pub fn set_root_constants(&mut self, words: [u32; 4]) -> &mut Self {
        for arg in &mut self.resources.root_args {
            if let RootArg::Constants {
                slot: RootSlot(0),
                words: dst,
            } = arg
            {
                *dst = words.to_vec();
                return self;
            }
        }
        self.resources.root_args.insert(
            0,
            RootArg::Constants {
                slot: RootSlot(0),
                words: words.to_vec(),
            },
        );
        self
    }

    pub fn set_lds_bytes(&mut self, lds_bytes: u32) -> &mut Self {
        self.lds_bytes = lds_bytes;
        self
    }

    pub fn set_user_sgpr_count(&mut self, count: u8) -> &mut Self {
        self.user_sgpr_count = self.user_sgpr_count.max(count);
        self.max_sgpr = self.max_sgpr.max(u16::from(self.user_sgpr_count));
        self
    }

    pub fn set_float_env(
        &mut self,
        float_mode: u8,
        dx10_clamp: bool,
        ieee_mode: bool,
    ) -> &mut Self {
        self.float_mode = float_mode;
        self.dx10_clamp = dx10_clamp;
        self.ieee_mode = ieee_mode;
        self
    }

    pub fn enable_guest_table(&mut self, base_entry: HeapEntry) -> &mut Self {
        let existing = self.resources.root_args.iter_mut().find(|arg| {
            matches!(
                arg,
                RootArg::GuestTable {
                    slot: RootSlot(3),
                    ..
                }
            )
        });
        if let Some(RootArg::GuestTable {
            base_entry: dst, ..
        }) = existing
        {
            *dst = base_entry;
        } else {
            self.resources.root_args.push(RootArg::GuestTable {
                slot: RootSlot(3),
                base_entry,
            });
        }
        self.set_user_sgpr_count(10);
        self.note_sgpr_range(S_GUEST_TABLE, 2)
    }

    pub fn alloc_buffer_id(&mut self) -> BufferId {
        let id = BufferId(self.next_buffer_id);
        self.next_buffer_id += 1;
        id
    }

    pub fn add_buffer(&mut self, spec: BufferSpec) -> BufferId {
        let id = spec.id;
        if id.0 >= self.next_buffer_id {
            self.next_buffer_id = id.0 + 1;
        }
        self.resources.buffers.push(spec);
        id
    }

    pub fn alloc_image_id(&mut self) -> ImageId {
        let id = ImageId(self.next_image_id);
        self.next_image_id += 1;
        id
    }

    pub fn add_image(&mut self, spec: ImageSpec) -> ImageId {
        let id = spec.id;
        if id.0 >= self.next_image_id {
            self.next_image_id = id.0 + 1;
        }
        self.resources.images.push(spec);
        id
    }

    pub fn alloc_sampler_id(&mut self) -> SamplerId {
        let id = SamplerId(self.next_sampler_id);
        self.next_sampler_id += 1;
        id
    }

    pub fn add_sampler(&mut self, spec: SamplerSpec) -> SamplerId {
        let id = spec.id;
        if id.0 >= self.next_sampler_id {
            self.next_sampler_id = id.0 + 1;
        }
        self.resources.samplers.push(spec);
        id
    }

    pub fn add_root_arg(&mut self, arg: RootArg) -> &mut Self {
        match &arg {
            RootArg::GuestTable {
                slot: RootSlot(3), ..
            } => {
                self.set_user_sgpr_count(10);
                self.note_sgpr_range(S_GUEST_TABLE, 2);
            }
            RootArg::Constants {
                slot: RootSlot(4),
                words,
            } => {
                let count = words.len().min(4) as u8;
                self.set_user_sgpr_count(S_EXTRA_ROOT_BASE + count);
                self.note_sgpr_range(S_EXTRA_ROOT_BASE, count);
            }
            RootArg::BufferBda {
                slot: RootSlot(4), ..
            } => {
                self.set_user_sgpr_count(S_EXTRA_ROOT_BASE + 2);
                self.note_sgpr_range(S_EXTRA_ROOT_BASE, 2);
            }
            _ => {}
        }
        self.resources.root_args.push(arg);
        self
    }

    pub fn add_table_binding(&mut self, binding: HeapTableBinding) -> &mut Self {
        self.resources.table_bindings.push(binding);
        self
    }

    pub fn add_buffer_check(&mut self, check: BufferAccessCheck) -> &mut Self {
        self.resources.buffer_checks.push(check);
        self
    }

    pub fn add_direct_check(&mut self, check: DirectAccessCheck) -> &mut Self {
        self.resources.direct_checks.push(check);
        self
    }

    pub fn add_input_column(&mut self, col: [u32; MAX_LANES]) -> u32 {
        let idx = self.input_columns.len() as u32;
        self.input_columns.push(col.to_vec());
        idx
    }

    pub fn add_input_column_slice(&mut self, values: &[u32], pad: u32) -> u32 {
        assert!(
            values.len() <= MAX_LANES,
            "column exceeds {MAX_LANES} lanes"
        );
        let mut col = vec![pad; MAX_LANES];
        col[..values.len()].copy_from_slice(values);
        let idx = self.input_columns.len() as u32;
        self.input_columns.push(col);
        idx
    }

    pub fn add_input_pair(&mut self, pairs: &[[u32; 2]; MAX_LANES]) -> (u32, u32) {
        let (lo, hi) = split_u64_column(pairs);
        let lo_idx = self.add_input_column(lo);
        let hi_idx = self.add_input_column(hi);
        (lo_idx, hi_idx)
    }

    pub fn add_input_scalar(&mut self, word: u32) -> u32 {
        let idx = self.input_scalars.len() as u32;
        self.input_scalars.push(word);
        idx
    }

    pub fn input_scalar_byte_offset(&self, scalar_idx: u32) -> u32 {
        (self.input_columns.len() as u32) * COLUMN_BYTES + scalar_idx * 4
    }

    pub fn pc_bytes(&self) -> usize {
        self.code.len() * 4
    }

    pub fn mark_target_pc(&mut self) -> usize {
        let pc = self.pc_bytes();
        self.target_pc = Some(pc);
        pc
    }

    pub fn note_vgpr_range(&mut self, start: u8, count: u8) -> &mut Self {
        self.max_vgpr = self.max_vgpr.max(u16::from(start) + u16::from(count));
        self
    }

    pub fn note_sgpr_range(&mut self, start: u8, count: u8) -> &mut Self {
        if start < GENERAL_SGPR_LIMIT {
            let end = (u16::from(start) + u16::from(count)).min(u16::from(GENERAL_SGPR_LIMIT));
            self.max_sgpr = self.max_sgpr.max(end);
        }
        self
    }

    pub fn emit_word(&mut self, word: u32) -> &mut Self {
        self.code.push(word);
        self
    }

    pub fn emit_words(&mut self, words: &[u32]) -> &mut Self {
        self.code.extend_from_slice(words);
        self
    }

    pub fn emit_pair(&mut self, words: [u32; 2]) -> &mut Self {
        self.code.extend_from_slice(&words);
        self
    }

    pub fn emit_lit(&mut self, word: u32, literal: u32) -> &mut Self {
        self.code.push(word);
        self.code.push(literal);
        self
    }

    pub fn sop1(&mut self, op_code: u32, sdst: u32, ssrc0: u32) -> &mut Self {
        self.emit_word(asm::sop1(op_code, sdst, ssrc0))
    }

    pub fn sop2(&mut self, op_code: u32, sdst: u32, ssrc0: u32, ssrc1: u32) -> &mut Self {
        self.emit_word(asm::sop2(op_code, sdst, ssrc0, ssrc1))
    }

    pub fn sopc(&mut self, op_code: u32, ssrc0: u32, ssrc1: u32) -> &mut Self {
        self.emit_word(asm::sopc(op_code, ssrc0, ssrc1))
    }

    pub fn sopp(&mut self, op_code: u32, simm16: u32) -> &mut Self {
        self.emit_word(asm::sopp(op_code, simm16))
    }

    pub fn s_mov_lit(&mut self, sdst: u32, value: u32) -> &mut Self {
        self.emit_lit(asm::sop1(op::S_MOV_B32, sdst, LITERAL), value)
    }

    pub fn emit_lane_mask_bit(&mut self, mask: u64) -> &mut Self {
        let lo = mask as u32;
        self.v_mov_lit(u32::from(V_SCRATCH_DATA), lo);
        self.vop2(
            op::V_LSHRREV_B32,
            u32::from(V_SCRATCH_DATA),
            v(u32::from(V_LOCAL_ID)),
            u32::from(V_SCRATCH_DATA),
        );
        if self.guest_wave == Wave::W64 {
            let hi = (mask >> 32) as u32;
            self.v_mov_lit(u32::from(V_SCRATCH_TMP), hi);
            self.vop2(
                op::V_LSHRREV_B32,
                u32::from(V_SCRATCH_TMP),
                v(u32::from(V_LOCAL_ID)),
                u32::from(V_SCRATCH_TMP),
            );
            self.vop2(
                op::V_LSHLREV_B32,
                u32::from(V_SCRATCH_ADDR),
                int(26),
                u32::from(V_LOCAL_ID),
            );
            self.vop2(
                op::V_ASHRREV_I32,
                u32::from(V_SCRATCH_ADDR),
                int(31),
                u32::from(V_SCRATCH_ADDR),
            );
            self.vop2(
                op::V_XOR_B32,
                u32::from(V_SCRATCH_TMP),
                v(u32::from(V_SCRATCH_DATA)),
                u32::from(V_SCRATCH_TMP),
            );
            self.vop2(
                op::V_AND_B32,
                u32::from(V_SCRATCH_TMP),
                v(u32::from(V_SCRATCH_ADDR)),
                u32::from(V_SCRATCH_TMP),
            );
            self.vop2(
                op::V_XOR_B32,
                u32::from(V_SCRATCH_DATA),
                v(u32::from(V_SCRATCH_TMP)),
                u32::from(V_SCRATCH_DATA),
            );
            self.note_vgpr_range(V_SCRATCH_ADDR, 3);
        } else {
            self.note_vgpr_range(V_SCRATCH_DATA, 1);
        }
        self.vop2(
            op::V_AND_B32,
            u32::from(V_SCRATCH_DATA),
            int(1),
            u32::from(V_SCRATCH_DATA),
        )
    }

    pub fn s_set_mask_sgpr(&mut self, sdst: u8, mask: u64) -> &mut Self {
        let masked = mask & self.guest_wave.full_mask();
        let dwords = if self.guest_wave == Wave::W64 { 2 } else { 1 };
        self.note_sgpr_range(sdst, dwords);
        self.emit_lane_mask_bit(masked).vop3(
            op::V_CMP_NE_U32,
            u32::from(sdst),
            int(0),
            v(u32::from(V_SCRATCH_DATA)),
            0,
        )
    }

    pub fn s_set_exec(&mut self, mask: u64) -> &mut Self {
        assert!(
            !self.lane_local,
            "cannot modify EXEC in lane_local wave-agnostic mode"
        );
        let full = self.guest_wave.full_mask();
        let masked = mask & full;
        if masked == full {
            match self.guest_wave {
                Wave::W64 => self.sop1(op::S_MOV_B64, EXEC_LO, neg(1)),
                Wave::W32 => self.sop1(op::S_MOV_B32, EXEC_LO, neg(1)),
            }
        } else if masked == 0 {
            match self.guest_wave {
                Wave::W64 => self.sop1(op::S_MOV_B64, EXEC_LO, int(0)),
                Wave::W32 => self.sop1(op::S_MOV_B32, EXEC_LO, int(0)),
            }
        } else {
            match self.guest_wave {
                Wave::W64 => self.sop1(op::S_MOV_B64, EXEC_LO, neg(1)),
                Wave::W32 => self.sop1(op::S_MOV_B32, EXEC_LO, neg(1)),
            };
            self.emit_lane_mask_bit(masked)
                .vopc(V_CMPX_NE_U32, int(0), u32::from(V_SCRATCH_DATA))
        }
    }

    pub fn s_set_vcc(&mut self, mask: u64) -> &mut Self {
        assert!(
            !self.lane_local,
            "cannot modify VCC in lane_local wave-agnostic mode"
        );
        let full = self.guest_wave.full_mask();
        let masked = mask & full;
        if masked == full {
            match self.guest_wave {
                Wave::W64 => self.sop1(op::S_MOV_B64, VCC_LO, neg(1)),
                Wave::W32 => self.sop1(op::S_MOV_B32, VCC_LO, neg(1)),
            }
        } else if masked == 0 {
            match self.guest_wave {
                Wave::W64 => self.sop1(op::S_MOV_B64, VCC_LO, int(0)),
                Wave::W32 => self.sop1(op::S_MOV_B32, VCC_LO, int(0)),
            }
        } else {
            self.emit_lane_mask_bit(masked).vopc(
                op::V_CMP_NE_U32,
                int(0),
                u32::from(V_SCRATCH_DATA),
            )
        }
    }

    pub fn s_set_scc(&mut self, value: bool) -> &mut Self {
        assert!(
            !self.lane_local,
            "cannot modify SCC in lane_local wave-agnostic mode"
        );
        let rhs = if value { int(0) } else { int(1) };
        self.sopc(op::S_CMP_EQ_U32, int(0), rhs)
    }

    pub fn vop1(&mut self, op_code: u32, vdst: u32, src0: u32) -> &mut Self {
        self.emit_word(asm::vop1(op_code, vdst, src0))
    }

    pub fn vop2(&mut self, op_code: u32, vdst: u32, src0: u32, vsrc1: u32) -> &mut Self {
        self.emit_word(asm::vop2(op_code, vdst, src0, vsrc1))
    }

    pub fn vopc(&mut self, op_code: u32, src0: u32, vsrc1: u32) -> &mut Self {
        self.emit_word(asm::vopc(op_code, src0, vsrc1))
    }

    pub fn vop3(&mut self, op_code: u32, dst: u32, src0: u32, src1: u32, src2: u32) -> &mut Self {
        self.emit_pair(asm::vop3(op_code, dst, src0, src1, src2))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn vop3_mod(
        &mut self,
        op_code: u32,
        dst: u32,
        src0: u32,
        src1: u32,
        src2: u32,
        abs: u32,
        neg_bits: u32,
        opsel: u32,
        omod: u32,
        clamp: bool,
    ) -> &mut Self {
        self.emit_pair(asm::vop3_mod(
            op_code, dst, src0, src1, src2, abs, neg_bits, opsel, omod, clamp,
        ))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn vop3b(
        &mut self,
        op_code: u32,
        vdst: u32,
        sdst: u32,
        src0: u32,
        src1: u32,
        src2: u32,
        clamp: bool,
    ) -> &mut Self {
        self.emit_pair(asm::vop3b(op_code, vdst, sdst, src0, src1, src2, clamp))
    }

    pub fn v_mov_lit(&mut self, vdst: u32, value: u32) -> &mut Self {
        self.emit_lit(asm::vop1(op::V_MOV_B32, vdst, LITERAL), value)
    }

    pub fn ds(&mut self, op_code: u32, vdst: u32, addr: u32, data0: u32, offset: u32) -> &mut Self {
        self.emit_pair(asm::ds(op_code, vdst, addr, data0, offset))
    }

    pub fn ds2(
        &mut self,
        op_code: u32,
        vdst: u32,
        addr: u32,
        data0: u32,
        data1: u32,
        offset: u32,
    ) -> &mut Self {
        self.emit_pair(asm::ds2(op_code, vdst, addr, data0, data1, offset))
    }

    pub fn global(
        &mut self,
        op_code: u32,
        vdst_or_data: u32,
        vaddr: u32,
        saddr: u32,
        offset: i32,
    ) -> &mut Self {
        self.emit_pair(encode_global(op_code, vdst_or_data, vaddr, saddr, offset))
    }

    pub fn smem(
        &mut self,
        op_code: u32,
        sdata: u32,
        sbase: u32,
        offset: i32,
        soffset: u32,
    ) -> &mut Self {
        self.emit_pair(asm::smem(op_code, sdata, sbase, offset, soffset))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn mubuf(
        &mut self,
        op_code: u32,
        vdata: u32,
        vaddr: u32,
        srsrc: u32,
        soffset: u32,
        offset: u32,
        offen: bool,
        glc: bool,
    ) -> &mut Self {
        self.emit_pair(asm::mubuf(
            op_code, vdata, vaddr, srsrc, soffset, offset, offen, glc,
        ))
    }

    pub fn wait_all(&mut self) -> &mut Self {
        self.sopp(op::S_WAITCNT, WAIT_ALL)
    }

    pub fn barrier(&mut self) -> &mut Self {
        self.sopp(op::S_BARRIER, 0)
    }

    pub fn label(&mut self) -> Label {
        let id = self.labels.len();
        self.labels.push(None);
        Label(id)
    }

    pub fn bind(&mut self, label: Label) -> &mut Self {
        assert!(self.labels[label.0].is_none(), "label bound twice");
        self.labels[label.0] = Some(self.code.len());
        self
    }

    pub fn here(&mut self) -> Label {
        let label = self.label();
        self.bind(label);
        label
    }

    pub fn branch(&mut self, sopp_op: u32, to: Label) -> &mut Self {
        self.fixups.push((self.code.len(), to));
        self.sopp(sopp_op, 0)
    }

    fn register_output_check(&mut self, field_offset: u32) {
        self.resources.direct_checks.push(DirectAccessCheck {
            buffer: OUTPUT_BUFFER_ID,
            base_offset: 0,
            signed_offset: i64::from(field_offset),
            width_bytes: 4,
        });
        let last = u64::from(self.threads[0] - 1) * u64::from(LANE_RECORD_BYTES);
        if last > 0 {
            self.resources.direct_checks.push(DirectAccessCheck {
                buffer: OUTPUT_BUFFER_ID,
                base_offset: last,
                signed_offset: i64::from(field_offset),
                width_bytes: 4,
            });
        }
    }

    pub fn emit_prologue(&mut self) -> &mut Self {
        capture::emit_prologue(
            &mut self.code,
            self.case_tag,
            self.guest_wave,
            self.lane_local,
        );
        self.prologue_end_pc = Some(self.pc_bytes());
        self.note_vgpr_range(V_LOCAL_ID, 5);
        self.note_sgpr_range(S_OUT_UAV, 2);
        self.register_output_check(CASE_TAG_OFFSET);
        self.register_output_check(LOCAL_ID_OFFSET);
        self
    }

    pub fn emit_capture_flags(&mut self) -> &mut Self {
        capture::emit_capture_flags(&mut self.code, self.guest_wave, self.lane_local);
        if !self.lane_local {
            let snap_count = if self.guest_wave == Wave::W64 { 5 } else { 4 };
            self.note_sgpr_range(S_SCC_SNAP, snap_count);
        }
        self
    }

    pub fn emit_restore_exec(&mut self) -> &mut Self {
        capture::emit_restore_exec(&mut self.code, self.guest_wave, self.lane_local);
        self
    }

    pub fn emit_store_vgpr_slot(&mut self, slot: u8, vreg: u8) -> &mut Self {
        capture::emit_store_vgpr_slot(&mut self.code, slot, vreg);
        self.note_vgpr_range(vreg, 1);
        self.note_vgpr_range(V_OUT_OFF, 1);
        self.register_output_check(vgpr_slot_offset(slot));
        self
    }

    pub fn emit_store_vgprs(&mut self, vgprs: &[u8]) -> &mut Self {
        for (slot, &vreg) in vgprs.iter().enumerate() {
            self.emit_store_vgpr_slot(slot as u8, vreg);
        }
        self
    }

    pub fn emit_store_sgpr_slot(&mut self, slot: u8, sreg: u8) -> &mut Self {
        capture::emit_store_sgpr_slot(&mut self.code, slot, sreg);
        self.note_sgpr_range(sreg, 1);
        self.note_vgpr_range(V_SCRATCH_DATA, 1);
        self.register_output_check(sgpr_slot_offset(slot));
        self
    }

    pub fn emit_store_sgprs(&mut self, sgprs: &[u8]) -> &mut Self {
        for (slot, &sreg) in sgprs.iter().enumerate() {
            self.emit_store_sgpr_slot(slot as u8, sreg);
        }
        self
    }

    pub fn emit_store_flags(&mut self) -> &mut Self {
        capture::emit_store_flags(&mut self.code, self.guest_wave, self.lane_local);
        if !self.lane_local {
            let snap_count = if self.guest_wave == Wave::W64 { 5 } else { 4 };
            self.note_vgpr_range(V_SCRATCH_DATA, 1);
            self.note_sgpr_range(S_SCC_SNAP, snap_count);
            self.register_output_check(SCC_OFFSET);
            self.register_output_check(VCC_LO_OFFSET);
            self.register_output_check(EXEC_LO_OFFSET);
            if self.guest_wave == Wave::W64 {
                self.register_output_check(VCC_HI_OFFSET);
                self.register_output_check(EXEC_HI_OFFSET);
            }
        }
        self
    }

    pub fn emit_store_tag(&mut self, slot: u8, vreg: u8) -> &mut Self {
        capture::emit_store_tag(&mut self.code, slot, vreg);
        self.note_vgpr_range(vreg, 1);
        self.register_output_check(tag_slot_offset(slot));
        self
    }

    pub fn emit_store_tag_imm(&mut self, slot: u8, value: u32) -> &mut Self {
        capture::emit_store_tag_imm(&mut self.code, slot, value);
        self.note_vgpr_range(V_SCRATCH_DATA, 1);
        self.register_output_check(tag_slot_offset(slot));
        self
    }

    pub fn emit_store_extra(&mut self, slot: u8, vreg: u8) -> &mut Self {
        capture::emit_store_extra(&mut self.code, slot, vreg);
        self.note_vgpr_range(vreg, 1);
        self.register_output_check(extra_slot_offset(slot));
        self
    }

    pub fn emit_store_extra_sgpr(&mut self, slot: u8, sreg: u8) -> &mut Self {
        capture::emit_store_extra_sgpr(&mut self.code, slot, sreg);
        self.note_sgpr_range(sreg, 1);
        self.note_vgpr_range(V_SCRATCH_DATA, 1);
        self.register_output_check(extra_slot_offset(slot));
        self
    }

    pub fn emit_store_completion(&mut self) -> &mut Self {
        capture::emit_store_completion(&mut self.code);
        self.note_vgpr_range(V_SCRATCH_DATA, 1);
        self.register_output_check(COMPLETION_OFFSET);
        self
    }

    pub fn emit_epilogue(&mut self) -> &mut Self {
        capture::emit_epilogue(&mut self.code);
        self
    }

    fn extend_observations(&mut self, obs: impl IntoIterator<Item = Observation>) {
        let active = self.active_lanes();
        self.observations.extend(
            obs.into_iter()
                .filter(|o| o.region != RegionName::Output || o.lane < active),
        );
    }

    pub fn push_observations(&mut self, obs: impl IntoIterator<Item = Observation>) -> &mut Self {
        self.extend_observations(obs);
        self
    }

    pub fn observe_standard_frame(&mut self) -> &mut Self {
        self.extend_observations(capture::observe_header());
        self.extend_observations(capture::observe_guard());
        self.extend_observations(capture::observe_flags(self.guest_wave, self.lane_local));
        self
    }

    pub fn observe_vgpr(
        &mut self,
        slot: u8,
        id: &str,
        kind: ValueKind,
        precision: PrecisionRule,
    ) -> &mut Self {
        self.extend_observations(capture::observe_vgpr(slot, id, kind, precision));
        self
    }

    pub fn observe_sgpr(
        &mut self,
        slot: u8,
        id: &str,
        kind: ValueKind,
        precision: PrecisionRule,
    ) -> &mut Self {
        self.extend_observations(capture::observe_sgpr(
            slot,
            id,
            self.guest_wave,
            kind,
            precision,
        ));
        self
    }

    pub fn observe_tag(&mut self, slot: u8, id: &str) -> &mut Self {
        self.extend_observations(capture::observe_tag(slot, id));
        self
    }

    pub fn observe_extra(
        &mut self,
        slot: u8,
        id: &str,
        kind: ValueKind,
        precision: PrecisionRule,
    ) -> &mut Self {
        self.extend_observations(capture::observe_extra(slot, id, kind, precision));
        self
    }

    fn patch_fixups(&mut self, case_id: Option<CaseId>) -> Result<(), Failure> {
        for &(at, label) in &self.fixups {
            let to = self.labels[label.0].ok_or_else(|| {
                gen_failure(
                    case_id,
                    format!("branch at dword {at} references unbound label {}", label.0),
                )
            })?;
            let rel = to as i64 - (at as i64 + 1);
            let simm16 = i16::try_from(rel).map_err(|_| {
                gen_failure(
                    case_id,
                    format!("branch displacement {rel} at dword {at} overflows simm16"),
                )
            })?;
            self.code[at] = (self.code[at] & 0xffff_0000) | u32::from(simm16 as u16);
        }
        self.fixups.clear();
        Ok(())
    }

    fn finalize_input_buffer(&mut self, case_id: Option<CaseId>) -> Result<(), Failure> {
        let mut spec = InputSpec::new();
        for (idx, col) in self.input_columns.iter().enumerate() {
            if col.len() > MAX_LANES {
                return Err(gen_failure(
                    case_id,
                    format!(
                        "input column {idx} has {} lanes, max is {MAX_LANES}",
                        col.len()
                    ),
                ));
            }
            spec.push_column_padded(col, 0);
        }
        spec.scalar_words = self.input_scalars.clone();
        let bytes = build_input_buffer(&spec);
        let num_records = bytes.len() as u32;
        if let Some(buf) = self
            .resources
            .buffers
            .iter_mut()
            .find(|b| b.id == INPUT_BUFFER_ID)
        {
            buf.stride = 0;
            buf.num_records = num_records;
            buf.init_bytes = bytes;
        }
        Ok(())
    }

    pub fn finalize(
        mut self,
        id: CaseId,
        witness: &Witness,
        coverage_kind: &str,
    ) -> Result<Case, Failure> {
        self.patch_fixups(Some(id))?;
        let target_pc = self
            .target_pc
            .ok_or_else(|| gen_failure(Some(id), "target_pc was not marked before finalize"))?;
        validate_observations_for_lanes(&self.observations, self.active_lanes(), Some(id))?;
        self.finalize_input_buffer(Some(id))?;

        let (vgpr_count, sgpr_count, insts) = validate_kernel_code_with_prologue(
            &self.code,
            self.guest_wave,
            self.max_vgpr,
            self.max_sgpr,
            self.user_sgpr_count,
            self.prologue_end_pc,
            Some(id),
        )?;

        let target_inst = insts
            .iter()
            .find(|inst| inst.offset == target_pc)
            .ok_or_else(|| {
                gen_failure(
                    Some(id),
                    format!("no reachable instruction decoded at target_pc {target_pc:#x}"),
                )
            })?;
        let actual_key = super::modifiers::cell_key_for_inst(target_inst)?;
        if actual_key != witness.key {
            return Err(gen_failure(
                Some(id),
                format!(
                    "target instruction at {target_pc:#x} decoded as {actual_key:?}, expected witness key {:?}",
                    witness.key
                ),
            ));
        }

        super::resources::validate_resource_plan(&self.resources)?;

        let launch = Launch {
            guest_wave: self.guest_wave,
            threads: self.threads,
            groups: self.groups,
            vgpr_count,
            sgpr_count,
            lds_bytes: self.lds_bytes,
            user_sgpr_count: self.user_sgpr_count,
            float_mode: self.float_mode,
            dx10_clamp: self.dx10_clamp,
            ieee_mode: self.ieee_mode,
        };
        let container = super::container_abi::wrap_compute(&self.code, &launch, &self.resources)?;
        let representative = super::modifiers::build_representative(witness, &target_inst.words);

        Ok(Case {
            id,
            key: actual_key,
            code: self.code,
            target_pc,
            container,
            launch,
            resources: self.resources,
            observations: self.observations,
            representative,
            coverage_kind: coverage_kind.to_owned(),
        })
    }
}

pub fn build_input_load_v(b: &mut KernelBuilder, dst_vgpr: u8, col_idx: u32) {
    assert!(dst_vgpr != V_LOCAL_ID, "cannot clobber reserved v0");
    let byte_off = u64::from(col_idx) * u64::from(COLUMN_BYTES);
    let max_lane_off = u64::from(TOTAL_LANES - 1) * 4;
    if byte_off <= MAX_GLOBAL_IMM_OFFSET {
        b.global(
            op::GLOBAL_LOAD_DWORD,
            u32::from(dst_vgpr),
            u32::from(V_IN_OFF),
            u32::from(S_IN_CBV),
            byte_off as i32,
        );
        b.add_direct_check(DirectAccessCheck {
            buffer: INPUT_BUFFER_ID,
            base_offset: 0,
            signed_offset: byte_off as i64,
            width_bytes: 4,
        });
        b.add_direct_check(DirectAccessCheck {
            buffer: INPUT_BUFFER_ID,
            base_offset: max_lane_off,
            signed_offset: byte_off as i64,
            width_bytes: 4,
        });
    } else {
        b.emit_lit(
            asm::vop2(
                op::V_ADD_NC_U32,
                u32::from(V_SCRATCH_ADDR),
                LITERAL,
                u32::from(V_IN_OFF),
            ),
            byte_off as u32,
        );
        b.global(
            op::GLOBAL_LOAD_DWORD,
            u32::from(dst_vgpr),
            u32::from(V_SCRATCH_ADDR),
            u32::from(S_IN_CBV),
            0,
        );
        b.note_vgpr_range(V_SCRATCH_ADDR, 1);
        b.add_direct_check(DirectAccessCheck {
            buffer: INPUT_BUFFER_ID,
            base_offset: byte_off,
            signed_offset: 0,
            width_bytes: 4,
        });
        b.add_direct_check(DirectAccessCheck {
            buffer: INPUT_BUFFER_ID,
            base_offset: byte_off + max_lane_off,
            signed_offset: 0,
            width_bytes: 4,
        });
    }
    // Wait immediately so loaded operands cannot race on raw GFX1036 hardware.
    b.wait_all();
    b.note_vgpr_range(dst_vgpr, 1);
    b.note_vgpr_range(V_IN_OFF, 1);
    b.note_sgpr_range(S_IN_CBV, 2);
}

pub fn build_input_load_s(b: &mut KernelBuilder, dst_sgpr: u8, byte_offset: u32) {
    assert!(
        !(4..=9).contains(&dst_sgpr),
        "cannot clobber reserved SGPR s{dst_sgpr}"
    );
    b.smem(
        op::S_LOAD_DWORD,
        u32::from(dst_sgpr),
        u32::from(S_IN_CBV),
        byte_offset as i32,
        asm::NULL,
    );
    b.wait_all();
    b.add_direct_check(DirectAccessCheck {
        buffer: INPUT_BUFFER_ID,
        base_offset: 0,
        signed_offset: i64::from(byte_offset),
        width_bytes: 4,
    });
    b.note_sgpr_range(dst_sgpr, 1);
    b.note_sgpr_range(S_IN_CBV, 2);
}

pub fn build_seed_vgpr_sentinel(b: &mut KernelBuilder, dst_vgpr: u8) {
    assert!(dst_vgpr != V_LOCAL_ID, "cannot clobber reserved v0");
    b.emit_lit(
        asm::vop2(
            op::V_OR_B32,
            u32::from(dst_vgpr),
            LITERAL,
            u32::from(V_LOCAL_ID),
        ),
        dst_sentinel_base(dst_vgpr),
    );
    b.note_vgpr_range(dst_vgpr, 1);
}

pub fn build_seed_vgpr_pair_sentinel(b: &mut KernelBuilder, dst_vgpr_lo: u8) {
    build_seed_vgpr_sentinel(b, dst_vgpr_lo);
    build_seed_vgpr_sentinel(b, dst_vgpr_lo + 1);
}

pub fn build_seed_sgpr_sentinel(b: &mut KernelBuilder, dst_sgpr: u8) {
    assert!(
        !(4..=9).contains(&dst_sgpr),
        "cannot clobber reserved SGPR s{dst_sgpr}"
    );
    b.s_mov_lit(u32::from(dst_sgpr), sgpr_sentinel(dst_sgpr));
    b.note_sgpr_range(dst_sgpr, 1);
}

fn encode_global(op_code: u32, vdst_or_data: u32, vaddr: u32, saddr: u32, offset: i32) -> [u32; 2] {
    // Store and atomic opcodes carry payload in bits 15:8; loads put dst in 31:24.
    let is_data_in_src = (0x17..=0x1f).contains(&op_code) || op_code >= 0x30;
    let payload = if is_data_in_src {
        (vdst_or_data & 0xff) << 8
    } else {
        (vdst_or_data & 0xff) << 24
    };
    [
        (0x37 << 26) | ((op_code & 0x7f) << 18) | (2 << 14) | ((offset as u32) & 0xfff),
        payload | ((saddr & 0x7f) << 16) | (vaddr & 0xff),
    ]
}

fn gen_failure(case: Option<CaseId>, detail: impl Into<String>) -> Failure {
    Failure {
        phase: FailurePhase::Generate,
        target: None,
        case,
        detail: detail.into(),
        is_gpu_fault: false,
    }
}

pub fn validate_observations(
    observations: &[Observation],
    case_id: Option<CaseId>,
) -> Result<(), Failure> {
    validate_observations_for_lanes(observations, TOTAL_LANES, case_id)
}

fn validate_observations_for_lanes(
    observations: &[Observation],
    active_lanes: u16,
    case_id: Option<CaseId>,
) -> Result<(), Failure> {
    if observations.is_empty() {
        return Err(gen_failure(case_id, "observations must not be empty"));
    }
    let out_bytes = u32::from(active_lanes) * LANE_RECORD_BYTES;
    let mut seen = BTreeSet::new();
    for obs in observations {
        let key = (obs.region, obs.byte_offset, obs.lane, obs.component);
        if !seen.insert(key) {
            return Err(gen_failure(
                case_id,
                format!(
                    "duplicate observation {:?} offset={} lane={} component={}",
                    obs.region, obs.byte_offset, obs.lane, obs.component
                ),
            ));
        }
        if obs.region == RegionName::Output {
            let end = obs.byte_offset.saturating_add(value_kind_bytes(obs.kind));
            if end > out_bytes {
                return Err(gen_failure(
                    case_id,
                    format!(
                        "output observation '{}' [{}..{}) exceeds {} bytes",
                        obs.id, obs.byte_offset, end, out_bytes
                    ),
                ));
            }
        }
    }
    Ok(())
}

fn note_operand_regs(op: Operand, max_vgpr: &mut u16, max_sgpr: &mut u16) {
    match op {
        Operand::Vector { reg, dwords } => {
            *max_vgpr = (*max_vgpr).max(u16::from(reg) + u16::from(dwords));
        }
        Operand::Scalar { code, dwords } if code < GENERAL_SGPR_LIMIT => {
            *max_sgpr = (*max_sgpr).max(u16::from(code) + u16::from(dwords));
        }
        _ => {}
    }
}

fn check_written_operand(
    op: Operand,
    inst: &Instruction,
    prologue_end_pc: Option<usize>,
    case_id: Option<CaseId>,
) -> Result<(), Failure> {
    let name = inst.name().unwrap_or("<unknown>");
    let post_prologue = prologue_end_pc.is_some_and(|end| inst.offset >= end);
    match op {
        Operand::Vector { reg, dwords } if reg == V_LOCAL_ID && dwords > 0 => Err(gen_failure(
            case_id,
            format!(
                "instruction '{name}' at {:#x} clobbers reserved v0 (local ID)",
                inst.offset
            ),
        )),
        Operand::Vector { reg, dwords }
            if post_prologue
                && dwords > 0
                && reg <= V_IN_OFF
                && reg.saturating_add(dwords) > V_OUT_OFF =>
        {
            Err(gen_failure(
                case_id,
                format!(
                    "instruction '{name}' at {:#x} clobbers reserved post-prologue VGPR range v{reg}..v{}",
                    inst.offset,
                    reg.saturating_add(dwords) - 1
                ),
            ))
        }
        Operand::Scalar { code, dwords }
            if code < GENERAL_SGPR_LIMIT
                && code < 10
                && code.saturating_add(dwords) > 4
                && !(code == 9 && dwords == 1 && inst.words.as_slice() == [0xbe89_0380]) =>
        {
            Err(gen_failure(
                case_id,
                format!(
                    "instruction '{name}' at {:#x} clobbers reserved SGPR range s{code}..s{}",
                    inst.offset,
                    code.saturating_add(dwords) - 1
                ),
            ))
        }
        _ => Ok(()),
    }
}

pub fn validate_kernel_code(
    code: &[u32],
    guest_wave: Wave,
    declared_max_vgpr: u16,
    declared_max_sgpr: u16,
    user_sgpr_count: u8,
    case_id: Option<CaseId>,
) -> Result<(u16, u16, Vec<Instruction>), Failure> {
    validate_kernel_code_with_prologue(
        code,
        guest_wave,
        declared_max_vgpr,
        declared_max_sgpr,
        user_sgpr_count,
        None,
        case_id,
    )
}

pub fn validate_kernel_code_with_prologue(
    code: &[u32],
    guest_wave: Wave,
    declared_max_vgpr: u16,
    declared_max_sgpr: u16,
    user_sgpr_count: u8,
    prologue_end_pc: Option<usize>,
    case_id: Option<CaseId>,
) -> Result<(u16, u16, Vec<Instruction>), Failure> {
    if code.is_empty() {
        return Err(gen_failure(case_id, "generated kernel code is empty"));
    }
    let bytes: Vec<u8> = code.iter().flat_map(|w| w.to_le_bytes()).collect();
    let insts = gfx10::decode(&bytes)
        .map_err(|err| gen_failure(case_id, format!("failed to decode kernel: {err}")))?;

    let wave64 = guest_wave == Wave::W64;
    let mut vgpr_count = declared_max_vgpr.max(1);
    let mut sgpr_count = declared_max_sgpr.max(u16::from(user_sgpr_count));

    for inst in &insts {
        let name = inst.name().unwrap_or("");
        match inst.fields(wave64) {
            Fields::Sop { dst, src, .. } => {
                for op in src {
                    note_operand_regs(op, &mut vgpr_count, &mut sgpr_count);
                }
                if let Some(op) = dst {
                    note_operand_regs(op, &mut vgpr_count, &mut sgpr_count);
                    check_written_operand(op, inst, prologue_end_pc, case_id)?;
                }
            }
            Fields::Sopp { .. } => {}
            Fields::Smem {
                data,
                base,
                soffset,
                cache,
                ..
            } => {
                note_operand_regs(base, &mut vgpr_count, &mut sgpr_count);
                note_operand_regs(soffset, &mut vgpr_count, &mut sgpr_count);
                if let Some(op) = data {
                    note_operand_regs(op, &mut vgpr_count, &mut sgpr_count);
                    let writes_data =
                        !name.contains("_store_") && (!name.contains("_atomic_") || cache.glc);
                    if writes_data {
                        check_written_operand(op, inst, prologue_end_pc, case_id)?;
                    }
                }
            }
            Fields::Valu(valu) => {
                for &op in &valu.src {
                    note_operand_regs(op, &mut vgpr_count, &mut sgpr_count);
                }
                if let Some(op) = valu.dst {
                    note_operand_regs(op, &mut vgpr_count, &mut sgpr_count);
                    check_written_operand(op, inst, prologue_end_pc, case_id)?;
                }
                if name == "v_swap_b32"
                    && let Some(&op) = valu.src.first()
                {
                    check_written_operand(op, inst, prologue_end_pc, case_id)?;
                }
                if let Some(op) = valu.carry {
                    note_operand_regs(op, &mut vgpr_count, &mut sgpr_count);
                    check_written_operand(op, inst, prologue_end_pc, case_id)?;
                }
            }
            Fields::Vintrp { dst, src, attr } => {
                note_operand_regs(src, &mut vgpr_count, &mut sgpr_count);
                note_operand_regs(attr, &mut vgpr_count, &mut sgpr_count);
                note_operand_regs(dst, &mut vgpr_count, &mut sgpr_count);
                check_written_operand(dst, inst, prologue_end_pc, case_id)?;
            }
            Fields::Ds {
                dst, addr, data, ..
            } => {
                if let Some(op) = addr {
                    note_operand_regs(op, &mut vgpr_count, &mut sgpr_count);
                }
                for op in data {
                    note_operand_regs(op, &mut vgpr_count, &mut sgpr_count);
                }
                if let Some(op) = dst {
                    note_operand_regs(op, &mut vgpr_count, &mut sgpr_count);
                    check_written_operand(op, inst, prologue_end_pc, case_id)?;
                }
            }
            Fields::Buffer {
                data,
                addr,
                rsrc,
                soffset,
                lds,
                cache,
                ..
            } => {
                note_operand_regs(addr, &mut vgpr_count, &mut sgpr_count);
                note_operand_regs(rsrc, &mut vgpr_count, &mut sgpr_count);
                note_operand_regs(soffset, &mut vgpr_count, &mut sgpr_count);
                if let Some(op) = data {
                    note_operand_regs(op, &mut vgpr_count, &mut sgpr_count);
                    let writes_data = !lds
                        && (name.contains("_load_") || (name.contains("_atomic_") && cache.glc));
                    if writes_data {
                        check_written_operand(op, inst, prologue_end_pc, case_id)?;
                    }
                }
            }
            Fields::Image {
                data,
                addr,
                rsrc,
                sampler,
                cache,
                ..
            } => {
                for op in addr {
                    note_operand_regs(op, &mut vgpr_count, &mut sgpr_count);
                }
                note_operand_regs(rsrc, &mut vgpr_count, &mut sgpr_count);
                if let Some(op) = sampler {
                    note_operand_regs(op, &mut vgpr_count, &mut sgpr_count);
                }
                note_operand_regs(data, &mut vgpr_count, &mut sgpr_count);
                let writes_data = !name.starts_with("image_store")
                    && (!name.starts_with("image_atomic_") || cache.glc);
                if writes_data {
                    check_written_operand(data, inst, prologue_end_pc, case_id)?;
                }
            }
            Fields::Flat {
                dst,
                addr,
                data,
                saddr,
                ..
            } => {
                if let Some(op) = addr {
                    note_operand_regs(op, &mut vgpr_count, &mut sgpr_count);
                }
                if let Some(op) = data {
                    note_operand_regs(op, &mut vgpr_count, &mut sgpr_count);
                }
                if let Some(op) = saddr {
                    note_operand_regs(op, &mut vgpr_count, &mut sgpr_count);
                }
                if let Some(op) = dst {
                    note_operand_regs(op, &mut vgpr_count, &mut sgpr_count);
                    check_written_operand(op, inst, prologue_end_pc, case_id)?;
                }
            }
            Fields::Exp { src, .. } => {
                for op in src.into_iter().flatten() {
                    note_operand_regs(op, &mut vgpr_count, &mut sgpr_count);
                }
            }
        }
    }

    if vgpr_count > MAX_VGPRS {
        return Err(gen_failure(
            case_id,
            format!("VGPR budget exceeded: {vgpr_count} > {MAX_VGPRS}"),
        ));
    }
    if sgpr_count > MAX_SGPRS {
        return Err(gen_failure(
            case_id,
            format!("SGPR budget exceeded: {sgpr_count} > {MAX_SGPRS}"),
        ));
    }

    Ok((vgpr_count, sgpr_count, insts))
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::inputs::{EXEC_W64_CROSS_HALF, EXEC_W64_SPARSE_A, dst_sentinel, f32_column};
    use crate::types::VariantId;

    pub(crate) fn assert_case_translates(case: &Case, host_wave: u32) {
        use vesuvite_shader::emit_spirv::{self as spv, SpirvOptions, SubgroupPinStages};

        let opts = SpirvOptions {
            pinnable_subgroup_stages: Some(SubgroupPinStages::RADV_DEFAULT),
            heap_image_dims: true,
            maximal_reconvergence: true,
            ..Default::default()
        };
        let translated = crate::vk_runner::with_emit_settings(host_wave, || {
            crate::selector::translate(&case.container, opts, host_wave)
                .map(|selected| selected.translated)
                .map_err(|detail| Failure {
                    phase: FailurePhase::Translate,
                    target: None,
                    case: Some(case.id),
                    detail,
                    is_gpu_fault: false,
                })
        })
        .unwrap_or_else(|err| {
            panic!(
                "translate failed for {:?} {:?} host_wave={host_wave}: {err}",
                case.id, case.key
            )
        });
        vesuvite_shader::spirv_val::validate(translated.shader.spirv_bytes(), "vulkan1.3")
            .unwrap_or_else(|err| {
                panic!(
                    "spirv-val failed for {:?} {:?} host_wave={host_wave}: {err}",
                    case.id, case.key
                )
            });
        assert_eq!(translated.substitution, spv::Substitution::None);
        assert!(
            translated
                .shader
                .required_subgroup_size
                .is_none_or(|n| n == host_wave)
        );
        let expected_wg = if translated.form.lane_pairs {
            let n: u32 = case.launch.threads.iter().product();
            [n / 2, 1, 1]
        } else {
            case.launch.threads
        };
        assert_eq!(translated.shader.workgroup_size, Some(expected_wg));
        crate::vk_bindings::build_job(case, &translated).unwrap_or_else(|err| {
            panic!(
                "build_job failed for {:?} {:?} host_wave={host_wave}: {err}",
                case.id, case.key
            )
        });
    }

    #[test]
    fn set_exec_vcc_and_mask_sgpr_decode_cleanly_without_partial_s_mov_b32() {
        for wave in [Wave::W32, Wave::W64] {
            let full = wave.full_mask();
            let mov_name = if wave == Wave::W64 {
                "s_mov_b64"
            } else {
                "s_mov_b32"
            };
            let mask_dwords = if wave == Wave::W64 { 2 } else { 1 };
            for (mask, expected_const) in [(0u64, 128u8), (full, 193u8)] {
                let mut b = KernelBuilder::new(wave, false, 1);
                b.s_set_vcc(mask).s_set_exec(mask).emit_epilogue();
                assert!(b.input_columns.is_empty());
                let (_, _, insts) =
                    validate_kernel_code(&b.code, wave, b.max_vgpr, b.max_sgpr, 8, None).unwrap();
                assert_eq!(insts[0].name(), Some(mov_name));
                assert_eq!(insts[1].name(), Some(mov_name));
                for (inst, reg) in [(&insts[0], VCC_LO as u8), (&insts[1], EXEC_LO as u8)] {
                    assert!(matches!(
                        inst.fields(wave == Wave::W64),
                        Fields::Sop {
                            dst: Some(Operand::Scalar { code, dwords }),
                            src,
                            ..
                        } if code == reg && dwords == mask_dwords && src == [Operand::Const(expected_const)]
                    ));
                }
            }
            for mask in [
                EXEC_W64_SPARSE_A,
                EXEC_W64_CROSS_HALF,
                1u64 << (wave.lanes() - 1),
            ] {
                let mut b = KernelBuilder::new(wave, false, 1);
                b.s_set_mask_sgpr(36, mask)
                    .s_set_vcc(mask)
                    .s_set_exec(mask)
                    .emit_epilogue();
                assert!(b.input_columns.is_empty());
                let (_, _, insts) =
                    validate_kernel_code(&b.code, wave, b.max_vgpr, b.max_sgpr, 8, None).unwrap();
                let cmp_sgpr = insts
                    .iter()
                    .find(|i| {
                        i.encoding == gfx10::Encoding::Vop3 && i.name() == Some("v_cmp_ne_u32")
                    })
                    .expect("expected VOP3 v_cmp_ne_u32 for s_set_mask_sgpr");
                let Fields::Valu(v_sgpr) = cmp_sgpr.fields(wave == Wave::W64) else {
                    panic!("expected VALU fields");
                };
                assert_eq!(
                    v_sgpr.dst,
                    Some(Operand::Scalar {
                        code: 36,
                        dwords: mask_dwords
                    })
                );
                assert_eq!(
                    v_sgpr.src,
                    vec![
                        Operand::Const(128),
                        Operand::Vector {
                            reg: V_SCRATCH_DATA,
                            dwords: 1
                        }
                    ]
                );
                let cmp_vcc = insts
                    .iter()
                    .find(|i| {
                        i.encoding == gfx10::Encoding::Vopc && i.name() == Some("v_cmp_ne_u32")
                    })
                    .expect("expected VOPC v_cmp_ne_u32 for s_set_vcc");
                let Fields::Valu(v_vcc) = cmp_vcc.fields(wave == Wave::W64) else {
                    panic!("expected VALU fields");
                };
                assert_eq!(
                    v_vcc.src,
                    vec![
                        Operand::Const(128),
                        Operand::Vector {
                            reg: V_SCRATCH_DATA,
                            dwords: 1
                        }
                    ]
                );
                let cmpx = insts
                    .iter()
                    .find(|i| {
                        i.encoding == gfx10::Encoding::Vopc && i.name() == Some("v_cmpx_ne_u32")
                    })
                    .expect("expected VOPC v_cmpx_ne_u32 for s_set_exec");
                let Fields::Valu(v_exec) = cmpx.fields(wave == Wave::W64) else {
                    panic!("expected VALU fields");
                };
                assert_eq!(
                    v_exec.src,
                    vec![
                        Operand::Const(128),
                        Operand::Vector {
                            reg: V_SCRATCH_DATA,
                            dwords: 1
                        }
                    ]
                );
                if wave == Wave::W64 {
                    assert!(
                        !insts.iter().any(|i| {
                            i.name() == Some("s_mov_b32")
                                && matches!(
                                    i.fields(true),
                                    Fields::Sop {
                                        dst: Some(Operand::Scalar { code, .. }),
                                        ..
                                    } if matches!(code, 106 | 107 | 126 | 127)
                                )
                        }),
                        "W64 must never write EXEC/VCC via s_mov_b32"
                    );
                }
            }
        }
    }

    #[test]
    fn reserved_register_clobbers_are_rejected_and_reads_are_allowed() {
        let mut ok = KernelBuilder::new(Wave::W64, false, 7);
        ok.emit_prologue();
        let col = ok.add_input_column(f32_column(VariantId::Baseline, 0));
        build_input_load_v(&mut ok, 8, col);
        build_seed_vgpr_sentinel(&mut ok, 32);
        ok.mark_target_pc();
        ok.vop2(op::V_ADD_F32, 32, asm::v(8), 8);
        ok.emit_capture_flags();
        ok.emit_restore_exec();
        ok.emit_store_vgprs(&[32]);
        ok.emit_store_flags();
        ok.emit_store_completion();
        ok.emit_epilogue();

        let (vgprs, sgprs, insts) = validate_kernel_code(
            &ok.code,
            ok.guest_wave,
            ok.max_vgpr,
            ok.max_sgpr,
            ok.user_sgpr_count,
            None,
        )
        .expect("clean kernel must pass validation");
        assert!(vgprs <= MAX_VGPRS && vgprs >= 33);
        assert!(sgprs <= MAX_SGPRS && sgprs >= 53);
        let target_pc = ok.target_pc.unwrap();
        let target_inst = insts.iter().find(|i| i.offset == target_pc).unwrap();
        assert_eq!(target_inst.name(), Some("v_add_f32"));

        let mut clobber_v0 = KernelBuilder::new(Wave::W64, false, 1);
        clobber_v0.vop1(op::V_MOV_B32, 0, int(1));
        clobber_v0.emit_epilogue();
        assert!(validate_kernel_code(&clobber_v0.code, Wave::W64, 1, 8, 8, None).is_err());

        for bad_sgpr in [4u32, 5, 6, 7, 8, 9] {
            let mut bad = KernelBuilder::new(Wave::W64, false, 1);
            bad.sop1(op::S_MOV_B32, bad_sgpr, int(1));
            bad.emit_epilogue();
            assert!(
                validate_kernel_code(&bad.code, Wave::W64, 1, 8, 8, None).is_err(),
                "expected clobber of s{bad_sgpr} to be rejected"
            );
        }
        let mut clear_s9 = KernelBuilder::new(Wave::W64, false, 1);
        clear_s9.sop1(op::S_MOV_B32, 9, int(0));
        clear_s9.emit_epilogue();
        assert!(validate_kernel_code(&clear_s9.code, Wave::W64, 1, 10, 10, None).is_ok());

        let mut pair_overlap = KernelBuilder::new(Wave::W64, false, 1);
        pair_overlap.sop1(op::S_MOV_B64, 8, int(0));
        pair_overlap.emit_epilogue();
        assert!(validate_kernel_code(&pair_overlap.code, Wave::W64, 1, 8, 8, None).is_err());
    }

    #[test]
    fn register_budget_enforces_64_vgprs_and_104_sgprs() {
        let mut ok_v63 = KernelBuilder::new(Wave::W64, false, 1);
        ok_v63.vop1(op::V_MOV_B32, 63, int(1));
        ok_v63.emit_epilogue();
        let (vgprs, _, _) = validate_kernel_code(&ok_v63.code, Wave::W64, 1, 8, 8, None).unwrap();
        assert_eq!(vgprs, 64);

        let mut bad_v64 = KernelBuilder::new(Wave::W64, false, 1);
        bad_v64.vop1(op::V_MOV_B32, 64, int(1));
        bad_v64.emit_epilogue();
        assert!(validate_kernel_code(&bad_v64.code, Wave::W64, 1, 8, 8, None).is_err());

        let mut ok_s103 = KernelBuilder::new(Wave::W64, false, 1);
        ok_s103.sop1(op::S_MOV_B32, 103, int(1));
        ok_s103.sop1(op::S_MOV_B64, EXEC_LO, neg(1));
        ok_s103.emit_epilogue();
        let (_, sgprs, _) = validate_kernel_code(&ok_s103.code, Wave::W64, 1, 8, 8, None).unwrap();
        assert_eq!(sgprs, 104);

        let mut bad_s104 = KernelBuilder::new(Wave::W64, false, 1);
        bad_s104.sop1(op::S_MOV_B32, 104, int(1));
        bad_s104.emit_epilogue();
        assert!(validate_kernel_code(&bad_s104.code, Wave::W64, 1, 8, 8, None).is_err());
    }

    #[test]
    fn input_load_v_handles_inline_and_large_column_offsets() {
        let mut b = KernelBuilder::new(Wave::W32, true, 99);
        b.emit_prologue();
        for i in 0..10 {
            b.add_input_column([i; MAX_LANES]);
        }
        build_input_load_v(&mut b, 8, 0);
        build_input_load_v(&mut b, 9, 7);
        build_input_load_v(&mut b, 10, 9);
        b.emit_epilogue();
        b.finalize_input_buffer(None).unwrap();

        let (_, _, insts) =
            validate_kernel_code(&b.code, b.guest_wave, b.max_vgpr, b.max_sgpr, 8, None).unwrap();
        let loads: Vec<_> = insts
            .iter()
            .filter(|i| i.name() == Some("global_load_dword"))
            .collect();
        assert_eq!(loads.len(), 3);
        let offsets: Vec<i16> = loads
            .iter()
            .map(|i| match i.fields(false) {
                Fields::Flat { offset, .. } => offset,
                _ => panic!("expected global flat fields"),
            })
            .collect();
        assert_eq!(offsets, vec![0, 1792, 0]);

        let input_buf = b
            .resources
            .buffers
            .iter()
            .find(|buf| buf.id == INPUT_BUFFER_ID)
            .unwrap();
        let input_checks: Vec<_> = b
            .resources
            .direct_checks
            .iter()
            .filter(|c| c.buffer == INPUT_BUFFER_ID)
            .collect();
        assert_eq!(input_checks.len(), 6);
        for check in input_checks {
            let eff = (check.base_offset as i64) + check.signed_offset;
            assert!(eff >= 0);
            assert!((eff as usize) + (check.width_bytes as usize) <= input_buf.init_bytes.len());
        }
    }

    #[test]
    fn seed_vgpr_sentinel_decodes_and_matches_lane_formula() {
        let mut b = KernelBuilder::new(Wave::W64, true, 5);
        build_seed_vgpr_sentinel(&mut b, 32);
        b.emit_epilogue();
        let (_, _, insts) = validate_kernel_code(&b.code, Wave::W64, 33, 8, 8, None).unwrap();
        assert_eq!(insts[0].name(), Some("v_or_b32"));
        let Fields::Valu(valu) = insts[0].fields(true) else {
            panic!("expected VALU");
        };
        assert_eq!(valu.dst, Some(Operand::Vector { reg: 32, dwords: 1 }));
        assert_eq!(
            valu.src,
            vec![
                Operand::Literal(dst_sentinel_base(32)),
                Operand::Vector { reg: 0, dwords: 1 }
            ]
        );
        for lane in 0u32..64 {
            assert_eq!(dst_sentinel_base(32) | lane, dst_sentinel(32, lane));
        }
    }

    #[test]
    fn branches_and_observation_validation_behave_strictly() {
        let mut b = KernelBuilder::new(Wave::W64, false, 3);
        let skip = b.label();
        b.s_set_scc(true);
        b.branch(op::S_CBRANCH_SCC1, skip);
        b.mark_target_pc();
        b.v_mov_lit(32, 0x1111_2222);
        b.bind(skip);
        b.emit_epilogue();
        b.patch_fixups(None).unwrap();

        let (_, _, insts) = validate_kernel_code(&b.code, Wave::W64, 33, 8, 8, None).unwrap();
        assert!(insts.iter().any(|i| i.offset == b.target_pc.unwrap()));

        assert!(validate_observations(&[], None).is_err());
        let mut obs = capture::observe_header();
        obs.extend(capture::observe_vgpr(
            0,
            "res",
            ValueKind::Float16Hi,
            PrecisionRule::TranscendentalSinCos3Ulp,
        ));
        assert!(validate_observations(&obs, None).is_ok());

        let dup = obs[0].clone();
        obs.push(dup);
        assert!(validate_observations(&obs, None).is_err());
    }

    #[test]
    fn finalize_round_trips_with_modifiers_resources_and_container_abi() {
        use crate::types::{CellId, CellKey, CensusEncoding, HwStage};

        let target_word = asm::vop2(op::V_ADD_F32, 32, asm::v(8), 9);
        let witness = Witness {
            key: CellKey {
                encoding: CensusEncoding::Vop2,
                name: "v_add_f32".to_owned(),
                modifiers: Vec::new(),
            },
            opcode: op::V_ADD_F32 as u16,
            words: vec![target_word],
            stage: HwStage::Cs,
            wave: Wave::W64,
            hash: 0x0123_4567_89ab_cdef,
            offset: 0,
        };

        for (wave, lane_local) in [(Wave::W64, false), (Wave::W32, true)] {
            let mut b = KernelBuilder::new(wave, lane_local, 0x42);
            b.emit_prologue();
            let c0 = b.add_input_column(f32_column(VariantId::Baseline, 0));
            let c1 = b.add_input_column(f32_column(VariantId::Baseline, 1));
            build_input_load_v(&mut b, 8, c0);
            build_input_load_v(&mut b, 9, c1);
            build_seed_vgpr_sentinel(&mut b, 32);
            let marked_pc = b.mark_target_pc();
            b.emit_word(target_word);
            b.emit_capture_flags();
            b.emit_restore_exec();
            b.emit_store_vgprs(&[32]);
            b.emit_store_flags();
            b.emit_store_completion();
            b.emit_epilogue();
            b.observe_standard_frame();
            b.observe_vgpr(0, "v32", ValueKind::Float32, PrecisionRule::ExactBits);

            let id = CaseId {
                cell: CellId(0),
                guest: wave,
                variant: VariantId::Baseline,
            };
            let case = b
                .finalize(id, &witness, "exact")
                .expect("finalize must succeed end to end");
            assert_eq!(case.id, id);
            assert_eq!(case.key, witness.key);
            assert_eq!(case.target_pc, marked_pc);
            assert!(!case.container.is_empty());
            assert!(case.launch.vgpr_count <= MAX_VGPRS);
            assert!(case.launch.sgpr_count <= MAX_SGPRS);
            assert_eq!(case.representative.witness_hash, witness.hash);
            assert_eq!(case.coverage_kind, "exact");
        }

        let wrong_witness = Witness {
            key: CellKey {
                encoding: CensusEncoding::Vop2,
                name: "v_mul_f32".to_owned(),
                modifiers: Vec::new(),
            },
            ..witness
        };
        let mut bad = KernelBuilder::new(Wave::W64, false, 1);
        bad.emit_prologue();
        bad.mark_target_pc();
        bad.emit_word(target_word);
        bad.emit_store_completion();
        bad.emit_epilogue();
        bad.observe_standard_frame();
        let id = CaseId {
            cell: CellId(0),
            guest: Wave::W64,
            variant: VariantId::Baseline,
        };
        assert!(bad.finalize(id, &wrong_witness, "exact").is_err());
    }

    #[test]
    fn v_swap_b32_and_post_prologue_v1_v2_writes_are_rejected() {
        const V_SWAP_B32: u32 = 0x65;

        let mut bad_swap_v0 = KernelBuilder::new(Wave::W64, false, 1);
        bad_swap_v0.vop1(V_SWAP_B32, 32, asm::v(0));
        bad_swap_v0.emit_epilogue();
        assert!(validate_kernel_code(&bad_swap_v0.code, Wave::W64, 33, 8, 8, None).is_err());

        let mut ok_swap = KernelBuilder::new(Wave::W64, false, 1);
        ok_swap.emit_prologue();
        ok_swap.vop1(V_SWAP_B32, 32, asm::v(8));
        ok_swap.emit_epilogue();
        assert!(
            validate_kernel_code_with_prologue(
                &ok_swap.code,
                Wave::W64,
                33,
                8,
                8,
                ok_swap.prologue_end_pc(),
                None,
            )
            .is_ok()
        );

        for bad_reg in [V_OUT_OFF, V_IN_OFF] {
            let mut mov_clobber = KernelBuilder::new(Wave::W64, false, 1);
            mov_clobber.emit_prologue();
            mov_clobber.vop1(op::V_MOV_B32, u32::from(bad_reg), int(1));
            mov_clobber.emit_epilogue();
            assert!(
                validate_kernel_code_with_prologue(
                    &mov_clobber.code,
                    Wave::W64,
                    33,
                    8,
                    8,
                    mov_clobber.prologue_end_pc(),
                    None,
                )
                .is_err(),
                "expected post-prologue write to v{bad_reg} to be rejected"
            );

            let mut swap_clobber = KernelBuilder::new(Wave::W64, false, 1);
            swap_clobber.emit_prologue();
            swap_clobber.vop1(V_SWAP_B32, 32, asm::v(u32::from(bad_reg)));
            swap_clobber.emit_epilogue();
            assert!(
                validate_kernel_code_with_prologue(
                    &swap_clobber.code,
                    Wave::W64,
                    33,
                    8,
                    8,
                    swap_clobber.prologue_end_pc(),
                    None,
                )
                .is_err(),
                "expected post-prologue v_swap_b32 source write to v{bad_reg} to be rejected"
            );
        }
    }

    #[test]
    fn set_threads_shrinks_output_checks_and_observations_to_active_lanes() {
        use crate::types::{CellId, CellKey, CensusEncoding, HwStage};

        let target_word = asm::vop2(op::V_ADD_F32, 32, asm::v(8), 9);
        let witness = Witness {
            key: CellKey {
                encoding: CensusEncoding::Vop2,
                name: "v_add_f32".to_owned(),
                modifiers: Vec::new(),
            },
            opcode: op::V_ADD_F32 as u16,
            words: vec![target_word],
            stage: HwStage::Cs,
            wave: Wave::W64,
            hash: 1,
            offset: 0,
        };
        let mut b = KernelBuilder::new(Wave::W64, true, 0x11);
        b.emit_prologue().set_threads([1, 1, 1]);
        let c0 = b.add_input_column(f32_column(VariantId::Baseline, 0));
        let c1 = b.add_input_column(f32_column(VariantId::Baseline, 1));
        build_input_load_v(&mut b, 8, c0);
        build_input_load_v(&mut b, 9, c1);
        b.mark_target_pc();
        b.emit_word(target_word)
            .emit_store_vgpr_slot(0, 32)
            .observe_vgpr(0, "v32", ValueKind::Float32, PrecisionRule::ExactBits)
            .observe_standard_frame()
            .emit_store_completion()
            .emit_epilogue();
        let id = CaseId {
            cell: CellId(0),
            guest: Wave::W64,
            variant: VariantId::Baseline,
        };
        let case = b.finalize(id, &witness, "exact").unwrap();
        assert_eq!(case.launch.threads, [1, 1, 1]);
        assert_eq!(case.resources.buffers[0].num_records, LANE_RECORD_BYTES);
        assert_eq!(
            case.resources.buffers[0].init_bytes.len(),
            LANE_RECORD_BYTES as usize
        );
        assert!(
            case.resources
                .direct_checks
                .iter()
                .filter(|c| c.buffer == OUTPUT_BUFFER_ID)
                .all(|c| c.base_offset == 0)
        );
        assert!(
            case.observations
                .iter()
                .filter(|o| o.region == RegionName::Output)
                .all(|o| o.lane == 0)
        );
        assert_eq!(
            case.observations.iter().filter(|o| o.id == "v32").count(),
            1
        );
    }
}
