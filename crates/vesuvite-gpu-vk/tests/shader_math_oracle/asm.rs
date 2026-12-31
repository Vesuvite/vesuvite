//! GFX10 (RDNA2) instruction encoders and a small assembler with labels for the oracle kernels.
#![allow(dead_code)]

pub const VCC_LO: u32 = 106;
pub const VCC_HI: u32 = 107;
pub const NULL: u32 = 125;
pub const EXEC_LO: u32 = 126;
pub const EXEC_HI: u32 = 127;
pub const M0: u32 = 124;
pub const LITERAL: u32 = 255;

pub const GS_ALLOC_REQ: u32 = 0x09;
// RESOURCE_LEVEL = 1 (bit 24), OOB_SELECT = 3 (bits 29:28).
pub const VIEW_DWORD3_OOB3: u32 = 0x3102_7fac;

pub const INLINE_HALF: u32 = 240;
pub const INLINE_NEG_HALF: u32 = 241;
pub const INLINE_ONE_F: u32 = 242;
pub const INLINE_NEG_ONE_F: u32 = 243;
pub const INLINE_TWO_F: u32 = 244;
pub const INLINE_NEG_TWO_F: u32 = 245;
pub const INLINE_FOUR_F: u32 = 246;
pub const INLINE_NEG_FOUR_F: u32 = 247;

pub const EXP_MRT0: u32 = 0;
pub const EXP_NULL: u32 = 9;
pub const EXP_POS0: u32 = 12;
pub const EXP_PRIM: u32 = 20;
pub const EXP_PARAM0: u32 = 32;
pub const EXP_PARAM1: u32 = 33;

pub const fn int(n: u32) -> u32 {
    128 + n
}

pub const fn neg(n: u32) -> u32 {
    192 + n
}

pub const fn v(n: u32) -> u32 {
    256 + n
}

pub mod op {
    pub const S_MOV_B32: u32 = 0x03;
    pub const S_MOV_B64: u32 = 0x04;
    pub const S_BCNT1_I32_B64: u32 = 0x10;
    pub const S_FF1_I32_B64: u32 = 0x14;
    pub const S_FLBIT_I32_B64: u32 = 0x16;
    pub const S_AND_SAVEEXEC_B64: u32 = 0x24;
    pub const S_OR_SAVEEXEC_B64: u32 = 0x25;
    pub const S_WQM_B64: u32 = 0x0a;
    pub const S_ANDN2_SAVEEXEC_B64: u32 = 0x27;

    pub const S_ADD_U32: u32 = 0x00;
    pub const S_ADDC_U32: u32 = 0x04;
    pub const S_SUB_U32: u32 = 0x01;
    pub const S_SUBB_U32: u32 = 0x05;
    pub const S_AND_B32: u32 = 0x0e;
    pub const S_AND_B64: u32 = 0x0f;
    pub const S_OR_B32: u32 = 0x10;
    pub const S_OR_B64: u32 = 0x11;
    pub const S_XOR_B32: u32 = 0x12;
    pub const S_XOR_B64: u32 = 0x13;
    pub const S_ANDN2_B64: u32 = 0x15;
    pub const S_LSHL_B32: u32 = 0x1e;
    pub const S_LSHR_B32: u32 = 0x20;
    pub const S_ASHR_I32: u32 = 0x22;
    pub const S_BFM_B32: u32 = 0x24;
    pub const S_BFE_U32: u32 = 0x27;
    pub const S_BFE_I32: u32 = 0x28;
    pub const S_MAX_U32: u32 = 0x09;
    pub const S_MUL_I32: u32 = 0x26;

    pub const S_CMP_EQ_U32: u32 = 0x06;
    pub const S_CMP_LG_U32: u32 = 0x07;
    pub const S_CMP_GT_U32: u32 = 0x08;
    pub const S_CMP_LT_U32: u32 = 0x0a;

    pub const S_ENDPGM: u32 = 0x01;
    pub const S_BRANCH: u32 = 0x02;
    pub const S_CBRANCH_SCC0: u32 = 0x04;
    pub const S_CBRANCH_SCC1: u32 = 0x05;
    pub const S_CBRANCH_VCCZ: u32 = 0x06;
    pub const S_CBRANCH_VCCNZ: u32 = 0x07;
    pub const S_CBRANCH_EXECZ: u32 = 0x08;
    pub const S_CBRANCH_EXECNZ: u32 = 0x09;
    pub const S_SENDMSG: u32 = 0x10;
    pub const S_BARRIER: u32 = 0x0a;
    pub const S_WAITCNT: u32 = 0x0c;

    pub const V_MOV_B32: u32 = 0x01;
    pub const V_READFIRSTLANE_B32: u32 = 0x02;
    pub const V_CVT_F32_I32: u32 = 0x05;
    pub const V_CVT_F32_U32: u32 = 0x06;
    pub const V_CVT_U32_F32: u32 = 0x07;
    pub const V_CVT_I32_F32: u32 = 0x08;
    pub const V_CVT_F16_F32: u32 = 0x0a;
    pub const V_CVT_F32_F16: u32 = 0x0b;
    pub const V_FRACT_F32: u32 = 0x20;
    pub const V_TRUNC_F32: u32 = 0x21;
    pub const V_CEIL_F32: u32 = 0x22;
    pub const V_RNDNE_F32: u32 = 0x23;
    pub const V_FLOOR_F32: u32 = 0x24;
    pub const V_NOT_B32: u32 = 0x37;
    pub const V_BFREV_B32: u32 = 0x38;
    pub const V_FFBH_U32: u32 = 0x39;
    pub const V_FFBL_B32: u32 = 0x3a;
    pub const V_FFBH_I32: u32 = 0x3b;

    pub const V_CNDMASK_B32: u32 = 0x01;
    pub const V_ADD_F32: u32 = 0x03;
    pub const V_SUB_F32: u32 = 0x04;
    pub const V_SUBREV_F32: u32 = 0x05;
    pub const V_MUL_F32: u32 = 0x08;
    pub const V_MIN_F32: u32 = 0x0f;
    pub const V_MAX_F32: u32 = 0x10;
    pub const V_MIN_I32: u32 = 0x11;
    pub const V_MAX_I32: u32 = 0x12;
    pub const V_MIN_U32: u32 = 0x13;
    pub const V_ASHRREV_I32: u32 = 0x18;
    pub const V_OR_B32: u32 = 0x1c;
    pub const V_SUBREV_NC_U32: u32 = 0x27;
    pub const V_ADD_CO_CI_U32: u32 = 0x28;
    pub const V_SUB_CO_CI_U32: u32 = 0x29;
    pub const V_SUBREV_CO_CI_U32: u32 = 0x2a;
    pub const V_CVT_PKRTZ_F16_F32: u32 = 0x2f;
    pub const V_ADD_F16: u32 = 0x32;
    pub const V_SUB_F16: u32 = 0x33;
    pub const V_SUBREV_F16: u32 = 0x34;
    pub const V_MUL_F16: u32 = 0x35;
    pub const V_MAX_F16: u32 = 0x39;
    pub const V_MIN_F16: u32 = 0x3a;
    pub const V_MAX_U32: u32 = 0x14;
    pub const V_LSHRREV_B32: u32 = 0x16;
    pub const V_LSHLREV_B32: u32 = 0x1a;
    pub const V_AND_B32: u32 = 0x1b;
    pub const V_XOR_B32: u32 = 0x1d;
    pub const V_ADD_NC_U32: u32 = 0x25;
    pub const V_SUB_NC_U32: u32 = 0x26;

    pub const V_CMP_LT_U32: u32 = 0xc1;

    pub const V_CMP_GT_U32: u32 = 0xc4;
    pub const V_CMP_NE_U32: u32 = 0xc5;
    pub const V_CMP_LT_F32: u32 = 0x01;
    pub const V_CMP_EQ_F32: u32 = 0x02;
    pub const V_CMP_LE_F32: u32 = 0x03;
    pub const V_CMP_GT_F32: u32 = 0x04;
    pub const V_CMP_O_F32: u32 = 0x07;
    pub const V_CMP_U_F32: u32 = 0x08;
    pub const V_CMP_CLASS_F32: u32 = 0x88;
    pub const V_CMP_CLASS_F16: u32 = 0x8f;
    pub const V_CMP_EQ_U32: u32 = 0xc2;
    pub const V_CMP_LE_U32: u32 = 0xc3;
    pub const V_CMP_GE_U32: u32 = 0xc6;
    pub const V_CMPX_LT_U32: u32 = 0xd1;
    pub const V_CMPX_EQ_U32: u32 = 0xd2;
    pub const V_CMPX_GT_U32: u32 = 0xd4;
    pub const V_CMPX_GE_U32: u32 = 0xd6;

    pub const V3_CNDMASK_B32: u32 = 0x101;
    pub const V3_ADD_F32: u32 = 0x103;
    pub const V3_SUB_F32: u32 = 0x104;
    pub const V3_SUBREV_F32: u32 = 0x105;
    pub const V3_MUL_F32: u32 = 0x108;
    pub const V3_MIN_F32: u32 = 0x10f;
    pub const V3_MAX_F32: u32 = 0x110;
    pub const V3_ADD_CO_CI_U32: u32 = 0x128;
    pub const V3_SUB_CO_CI_U32: u32 = 0x129;
    pub const V3_SUBREV_CO_CI_U32: u32 = 0x12a;
    pub const V3_ADD_F16: u32 = 0x132;
    pub const V3_SUB_F16: u32 = 0x133;
    pub const V3_SUBREV_F16: u32 = 0x134;
    pub const V3_MUL_F16: u32 = 0x135;
    pub const V3_MAX_F16: u32 = 0x139;
    pub const V3_MIN_F16: u32 = 0x13a;
    pub const V3_BFE_U32: u32 = 0x148;
    pub const V3_BFE_I32: u32 = 0x149;
    pub const V3_BFI_B32: u32 = 0x14a;
    pub const V3_FMA_F32: u32 = 0x14b;
    pub const V3_ALIGNBIT_B32: u32 = 0x14e;
    pub const V3_ALIGNBYTE_B32: u32 = 0x14f;
    pub const V3_MIN3_F32: u32 = 0x151;
    pub const V3_MAX3_F32: u32 = 0x154;
    pub const V3_MED3_F32: u32 = 0x157;
    pub const V3_CVT_F16_F32: u32 = 0x18a;
    pub const V3_CVT_F32_F16: u32 = 0x18b;
    pub const V3_LSHLREV_B64: u32 = 0x2ff;
    pub const V3_LSHRREV_B64: u32 = 0x300;
    pub const V3_ASHRREV_I64: u32 = 0x301;
    pub const V3_ADD_CO_U32: u32 = 0x30f;
    pub const V3_SUB_CO_U32: u32 = 0x310;
    pub const V3_PACK_B32_F16: u32 = 0x311;
    pub const V3_SUBREV_CO_U32: u32 = 0x319;
    pub const V3_FMA_F16: u32 = 0x34b;
    pub const V3_BFM_B32: u32 = 0x363;
    pub const V3_BCNT_U32_B32: u32 = 0x364;
    pub const V3_MAD_U32_U24: u32 = 0x143;
    pub const V3_READLANE_B32: u32 = 0x360;
    pub const V3_WRITELANE_B32: u32 = 0x361;
    pub const V3_MBCNT_LO: u32 = 0x365;
    pub const V3_MBCNT_HI: u32 = 0x366;
    pub const V3_PERMLANE16: u32 = 0x377;
    pub const V3_PERMLANEX16: u32 = 0x378;

    pub const DS_ADD_U32: u32 = 0x00;
    pub const DS_WRITE_B32: u32 = 0x0d;
    pub const DS_ADD_RTN_U32: u32 = 0x20;
    pub const DS_SUB_RTN_U32: u32 = 0x21;
    pub const DS_MIN_RTN_I32: u32 = 0x25;
    pub const DS_MAX_RTN_I32: u32 = 0x26;
    pub const DS_MIN_RTN_U32: u32 = 0x27;
    pub const DS_MAX_RTN_U32: u32 = 0x28;
    pub const DS_AND_RTN_B32: u32 = 0x29;
    pub const DS_OR_RTN_B32: u32 = 0x2a;
    pub const DS_XOR_RTN_B32: u32 = 0x2b;
    pub const DS_WRXCHG_RTN_B32: u32 = 0x2d;
    pub const DS_CMPST_RTN_B32: u32 = 0x30;
    pub const DS_SWIZZLE_B32: u32 = 0x35;
    pub const DS_READ_B32: u32 = 0x36;
    pub const DS_BPERMUTE_B32: u32 = 0xb3;

    pub const GLOBAL_LOAD_DWORD: u32 = 0x0c;
    pub const GLOBAL_STORE_DWORD: u32 = 0x1c;

    pub const BUFFER_LOAD_DWORD: u32 = 0x0c;
    pub const BUFFER_STORE_DWORD: u32 = 0x1c;
    pub const BUFFER_STORE_DWORDX4: u32 = 0x1e;
    pub const BUFFER_ATOMIC_ADD: u32 = 0x32;
    pub const BUFFER_ATOMIC_UMAX: u32 = 0x38;

    pub const S_LOAD_DWORD: u32 = 0x00;
    pub const S_LOAD_DWORDX2: u32 = 0x01;
    pub const S_BUFFER_LOAD_DWORD: u32 = 0x08;
    pub const S_BUFFER_LOAD_DWORDX2: u32 = 0x09;
}

pub const fn sop1(op: u32, sdst: u32, ssrc0: u32) -> u32 {
    0xbe80_0000 | (sdst << 16) | (op << 8) | ssrc0
}

pub const fn sop2(op: u32, sdst: u32, ssrc0: u32, ssrc1: u32) -> u32 {
    0x8000_0000 | (op << 23) | (sdst << 16) | (ssrc1 << 8) | ssrc0
}

pub const fn sopc(op: u32, ssrc0: u32, ssrc1: u32) -> u32 {
    0xbf00_0000 | (op << 16) | (ssrc1 << 8) | ssrc0
}

pub const fn sopp(op: u32, simm16: u32) -> u32 {
    0xbf80_0000 | (op << 16) | (simm16 & 0xffff)
}

pub const fn vop1(op: u32, vdst: u32, src0: u32) -> u32 {
    0x7e00_0000 | (vdst << 17) | (op << 9) | src0
}

pub const fn vop2(op: u32, vdst: u32, src0: u32, vsrc1: u32) -> u32 {
    (op << 25) | (vdst << 17) | (vsrc1 << 9) | src0
}

pub const fn vopc(op: u32, src0: u32, vsrc1: u32) -> u32 {
    0x7c00_0000 | (op << 17) | (vsrc1 << 9) | src0
}

pub const VINTRP_P1_F32: u32 = 0;
pub const VINTRP_P2_F32: u32 = 1;
pub const VINTRP_MOV_F32: u32 = 2;
pub const INTERP_P0: u32 = 2;

/// `src` is the i/j VGPR, or for `VINTRP_MOV_F32` the parameter (`INTERP_P0` is the raw dword).
pub const fn vintrp(op: u32, vdst: u32, src: u32, attr: u32, chan: u32) -> u32 {
    0xc800_0000 | (vdst << 18) | (op << 16) | (attr << 10) | (chan << 8) | src
}

pub const fn vop3(op: u32, dst: u32, src0: u32, src1: u32, src2: u32) -> [u32; 2] {
    [0xd400_0000 | (op << 16) | dst, src0 | (src1 << 9) | (src2 << 18)]
}

pub const fn vop3_mod(op: u32, dst: u32, src0: u32, src1: u32, src2: u32, abs: u32, neg: u32, opsel: u32, omod: u32, clamp: bool) -> [u32; 2] {
    [
        0xd400_0000 | (op << 16) | ((clamp as u32) << 15) | ((opsel & 0xf) << 11) | ((abs & 7) << 8) | dst,
        src0 | (src1 << 9) | (src2 << 18) | ((omod & 3) << 27) | ((neg & 7) << 29),
    ]
}

pub const fn vop3b(op: u32, vdst: u32, sdst: u32, src0: u32, src1: u32, src2: u32, clamp: bool) -> [u32; 2] {
    [0xd400_0000 | (op << 16) | ((clamp as u32) << 15) | ((sdst & 0x7f) << 8) | vdst, src0 | (src1 << 9) | (src2 << 18)]
}

pub const fn dpp_word(src_vgpr: u32, ctrl: u32, bound_ctrl: bool, row_mask: u32, bank_mask: u32) -> u32 {
    (row_mask << 28) | (bank_mask << 24) | ((bound_ctrl as u32) << 19) | (ctrl << 8) | src_vgpr
}

pub const fn ds(op: u32, vdst: u32, addr: u32, data0: u32, offset: u32) -> [u32; 2] {
    [0xd800_0000 | (op << 18) | (offset & 0xffff), (vdst << 24) | (data0 << 8) | addr]
}

pub const fn ds2(op: u32, vdst: u32, addr: u32, data0: u32, data1: u32, offset: u32) -> [u32; 2] {
    [0xd800_0000 | (op << 18) | (offset & 0xffff), (vdst << 24) | (data1 << 16) | (data0 << 8) | addr]
}

pub const fn global(op: u32, vdst_or_data: u32, vaddr: u32, saddr: u32, offset: i32) -> [u32; 2] {
    let data = if op == op::GLOBAL_STORE_DWORD { vdst_or_data << 8 } else { vdst_or_data << 24 };
    [(0x37 << 26) | (op << 18) | (2 << 14) | ((offset as u32) & 0xfff), data | (saddr << 16) | vaddr]
}

pub const fn smem(op: u32, sdata: u32, sbase: u32, offset: i32, soffset: u32) -> [u32; 2] {
    [(0x3d << 26) | (op << 18) | (sdata << 6) | (sbase >> 1), (soffset << 25) | ((offset as u32) & 0x1f_ffff)]
}

pub const fn mubuf_load(vdata: u32, vaddr: u32, srsrc: u32, soffset: u32, offset: u32, offen: bool) -> [u32; 2] {
    [
        (0x38 << 26) | (op::BUFFER_LOAD_DWORD << 18) | ((offen as u32) << 12) | (offset & 0xfff),
        (soffset << 24) | ((srsrc >> 2) << 16) | (vdata << 8) | vaddr,
    ]
}

pub const fn mubuf(op: u32, vdata: u32, vaddr: u32, srsrc: u32, soffset: u32, offset: u32, offen: bool, glc: bool) -> [u32; 2] {
    [
        (0x38 << 26) | (op << 18) | ((glc as u32) << 14) | ((offen as u32) << 12) | (offset & 0xfff),
        (soffset << 24) | ((srsrc >> 2) << 16) | (vdata << 8) | vaddr,
    ]
}

pub const fn exp(target: u32, vsrc: [u32; 4], en: u32, done: bool, vm: bool) -> [u32; 2] {
    [
        0xf800_0000 | ((vm as u32) << 12) | ((done as u32) << 11) | (target << 4) | (en & 0xf),
        vsrc[0] | (vsrc[1] << 8) | (vsrc[2] << 16) | (vsrc[3] << 24),
    ]
}

pub const fn s_sendmsg(msg_id: u32) -> u32 {
    sopp(op::S_SENDMSG, msg_id)
}

pub const fn quad_ctrl(pick: [u32; 4]) -> u32 {
    pick[0] | (pick[1] << 2) | (pick[2] << 4) | (pick[3] << 6)
}

pub const WAIT_ALL: u32 = 0;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Label(usize);

pub struct Asm {
    pub code: Vec<u32>,
    labels: Vec<Option<usize>>,
    fixups: Vec<(usize, Label)>,
}

impl Default for Asm {
    fn default() -> Self {
        Self::new()
    }
}

impl Asm {
    pub fn new() -> Self {
        Asm { code: Vec::new(), labels: Vec::new(), fixups: Vec::new() }
    }

    pub fn push(&mut self, w: u32) -> &mut Self {
        self.code.push(w);
        self
    }

    pub fn push2(&mut self, w: [u32; 2]) -> &mut Self {
        self.code.extend_from_slice(&w);
        self
    }

    pub fn lit(&mut self, w: u32, literal: u32) -> &mut Self {
        self.code.push(w);
        self.code.push(literal);
        self
    }

    pub fn label(&mut self) -> Label {
        self.labels.push(None);
        Label(self.labels.len() - 1)
    }

    pub fn bind(&mut self, l: Label) {
        assert!(self.labels[l.0].is_none(), "label bound twice");
        self.labels[l.0] = Some(self.code.len());
    }

    pub fn here(&mut self) -> Label {
        let l = self.label();
        self.bind(l);
        l
    }

    pub fn branch(&mut self, sopp_op: u32, to: Label) -> &mut Self {
        self.fixups.push((self.code.len(), to));
        self.code.push(sopp(sopp_op, 0));
        self
    }

    pub fn s_mov_lit(&mut self, sdst: u32, value: u32) -> &mut Self {
        self.lit(sop1(op::S_MOV_B32, sdst, LITERAL), value)
    }

    pub fn v_mov_lit(&mut self, vdst: u32, value: u32) -> &mut Self {
        self.lit(vop1(op::V_MOV_B32, vdst, LITERAL), value)
    }

    pub fn exec_split(&mut self, mask: u64) -> &mut Self {
        self.s_mov_lit(EXEC_LO, mask as u32);
        self.s_mov_lit(EXEC_HI, (mask >> 32) as u32)
    }

    pub fn wait(&mut self) -> &mut Self {
        self.push(sopp(op::S_WAITCNT, WAIT_ALL))
    }

    pub fn finish(mut self) -> Vec<u32> {
        self.push(sopp(op::S_ENDPGM, 0));
        for &(at, l) in &self.fixups {
            let to = self.labels[l.0].expect("branch to an unbound label");
            let rel = to as i64 - (at as i64 + 1);
            self.code[at] = (self.code[at] & 0xffff_0000) | (rel as i16 as u16 as u32);
        }
        self.code
    }
}
