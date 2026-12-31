//! RDNA2 words of the raw buffer loads, stores and atomics these tests run, one output column per dword read.
use super::*;

fn s_mov_zero(dst: u8) -> u32 {
    (0x17du32 << 23) | (u32::from(dst) << 16) | (3 << 8) | INLINE_ZERO
}

fn s_mov_literal(dst: u8, literal: u32) -> [u32; 2] {
    [(0x17du32 << 23) | (u32::from(dst) << 16) | (3 << 8) | 255, literal]
}

fn s_load_desc(opc: u32, dst_sgpr: u8, base_sgpr: u8, byte_off: u32) -> [u32; 2] {
    let w0 = (0x3Du32 << 26)
        | ((opc & 0xFF) << 18)
        | ((u32::from(dst_sgpr) & 0x7F) << 6)
        | ((u32::from(base_sgpr) >> 1) & 0x3F);
    let w1 = (125u32 << 25) | (byte_off & 0x1F_FFFF);
    [w0, w1]
}

fn v_mov_v(dst: u8, src: u8) -> u32 {
    (0x3Fu32 << 25) | (u32::from(dst) << 17) | (0x01 << 9) | (VGPR_BASE + u32::from(src))
}

fn v_mov_literal(dst: u8, literal: u32) -> [u32; 2] {
    [(0x3Fu32 << 25) | (u32::from(dst) << 17) | (0x01 << 9) | 255, literal]
}

fn v_cmp_eq_u32_imm0(vsrc: u8) -> u32 {
    (0x3Eu32 << 25) | (0xC2 << 17) | (u32::from(vsrc) << 9) | INLINE_ZERO
}

fn s_and_saveexec_b32(dst: u8, src: u32) -> u32 {
    (0x17Du32 << 23) | (u32::from(dst) << 16) | (0x3C << 8) | src
}

fn s_or_b32(dst: u32, src1: u32, src0: u32) -> u32 {
    0x8000_0000 | (0x10 << 23) | (dst << 16) | (src1 << 8) | src0
}

fn s_cbranch_execz(rel: i16) -> u32 {
    0xBF80_0000 | (0x08 << 16) | u32::from(rel as u16)
}

fn mubuf(opc: u32, vdata: u8, vaddr: u8, srsrc: u8, soffset: u32, inst_off: u32, offen: bool, glc: bool) -> [u32; 2] {
    let w0 = (0x38u32 << 26)
        | ((opc & 0x7F) << 18)
        | (u32::from(glc) << 14)
        | (u32::from(offen) << 12)
        | (inst_off & 0xFFF);
    let w1 = (soffset << 24)
        | (((u32::from(srsrc) >> 2) & 0x1F) << 16)
        | (u32::from(vdata) << 8)
        | u32::from(vaddr);
    [w0, w1]
}

fn mimg_store(vdata: u8, vaddr: u8, rsrc_sgpr: u8) -> [u32; 2] {
    let w0 = (0x3Cu32 << 26) | (OP_IMAGE_STORE << 18) | (0x1 << 8) | (1u32 << 3);
    let w1 = (((u32::from(rsrc_sgpr) >> 2) & 0x1F) << 16) | (u32::from(vdata) << 8) | u32::from(vaddr);
    [w0, w1]
}

pub(crate) struct Program {
    pub(crate) words: Vec<u32>,
    pub(crate) labels: Vec<String>,
}

impl Program {
    pub(crate) fn new() -> Self {
        let mut p = Self { words: Vec::new(), labels: Vec::new() };
        p.words.extend([s_mov_zero(1), s_mov_zero(3)]);
        p.words.extend(s_load_desc(0x03, OUT_SGPR, OUT_USER_DATA, 0));
        p.words.push(S_WAITCNT_ZERO);
        // Each invocation writes its own row y = v0 (LocalInvocationID.x) to prevent cross-lane output races.
        p.words.push(v_mov_v(7, 0));
        p
    }

    pub(crate) fn begin_lane0_only(&mut self) -> usize {
        self.words.push(v_cmp_eq_u32_imm0(0));
        self.words.push(s_and_saveexec_b32(SAVE_EXEC_SGPR, VCC_LO));
        let branch_idx = self.words.len();
        self.words.push(0);
        branch_idx
    }

    pub(crate) fn end_lane0_only(&mut self, branch_idx: usize) {
        let rel = (self.words.len() as isize - branch_idx as isize - 1) as i16;
        self.words[branch_idx] = s_cbranch_execz(rel);
        self.words.push(s_or_b32(EXEC_LO, EXEC_LO, u32::from(SAVE_EXEC_SGPR)));
    }

    pub(crate) fn bind_buf(&mut self, table_idx: u32) {
        self.bind_buf_reg(BUF_SGPR, table_idx);
    }

    pub(crate) fn bind_buf_reg(&mut self, dst_sgpr: u8, table_idx: u32) {
        self.words.extend(s_load_desc(0x02, dst_sgpr, BUF_USER_DATA, table_idx * 32));
        self.words.push(S_WAITCNT_ZERO);
    }

    pub(crate) fn out(&mut self, label: impl Into<String>, vsrc: u8) {
        let n = self.labels.len() as u32;
        assert!(n < OUT_W, "output image column overflow at {n}");
        self.words.extend(v_mov_literal(6, n));
        self.words.extend(mimg_store(vsrc, 6, OUT_SGPR));
        self.labels.push(label.into());
    }

    pub(crate) fn seed_vdata(&mut self, count: u8) {
        for k in 0..count {
            self.words.extend(v_mov_literal(8 + k, LOAD_SENTINEL));
        }
    }

    pub(crate) fn load_buf(&mut self, prefix: &str, count: u8, voffset: u32, inst_off: u32, soffset: Option<u32>) {
        self.load_buf_reg(BUF_SGPR, prefix, count, voffset, inst_off, soffset);
    }

    /// Four dwords at byte `16 * LocalId.x`.
    pub(crate) fn load_lane_rows(&mut self, prefix: &str) {
        self.seed_vdata(4);
        self.words.push((0x1A << 25) | (4 << 17) | (7 << 9) | (INLINE_ZERO + 4));
        self.words.extend(mubuf(OP_BUFFER_LOAD_DWORDX4, 8, 4, BUF_SGPR, INLINE_ZERO, 0, true, false));
        self.words.push(S_WAITCNT_ZERO);
        for k in 0..4 {
            self.out(format!("{prefix}.{k}"), 8 + k);
        }
    }

    pub(crate) fn load_buf_reg(&mut self, srsrc: u8, prefix: &str, count: u8, voffset: u32, inst_off: u32, soffset: Option<u32>) {
        let opc = match count {
            1 => OP_BUFFER_LOAD_DWORD,
            2 => OP_BUFFER_LOAD_DWORDX2,
            3 => OP_BUFFER_LOAD_DWORDX3,
            4 => OP_BUFFER_LOAD_DWORDX4,
            _ => panic!("unsupported load width {count}"),
        };
        self.seed_vdata(count);
        self.words.extend(v_mov_literal(4, voffset));
        let soff = match soffset {
            Some(lit) => {
                self.words.extend(s_mov_literal(SOFF_SGPR, lit));
                u32::from(SOFF_SGPR)
            }
            None => INLINE_ZERO,
        };
        self.words.extend(mubuf(opc, 8, 4, srsrc, soff, inst_off, true, false));
        self.words.push(S_WAITCNT_ZERO);
        for k in 0..count {
            self.out(format!("{prefix}.{k}"), 8 + k);
        }
    }

    pub(crate) fn store_u32_reg(&mut self, srsrc: u8, value: u32, voffset: u32, inst_off: u32) {
        self.words.extend(v_mov_literal(8, value));
        self.words.extend(v_mov_literal(4, voffset));
        self.words.extend(mubuf(OP_BUFFER_STORE_DWORD, 8, 4, srsrc, INLINE_ZERO, inst_off, true, false));
        self.words.push(S_WAITCNT_ZERO);
    }

    pub(crate) fn atomic_u32_reg(&mut self, srsrc: u8, label: &str, opc: u32, value: u32, voffset: u32, inst_off: u32) {
        self.words.extend(v_mov_literal(8, value));
        self.words.extend(v_mov_literal(4, voffset));
        self.words.extend(mubuf(opc, 8, 4, srsrc, INLINE_ZERO, inst_off, true, true));
        self.words.push(S_WAITCNT_ZERO);
        self.out(label, 8);
    }

    pub(crate) fn finish(mut self) -> Self {
        self.words.push(S_ENDPGM);
        self
    }

    pub(crate) fn word(&self, label: &str) -> usize {
        self.labels.iter().position(|l| l == label).unwrap_or_else(|| panic!("no output word {label}"))
    }
}
