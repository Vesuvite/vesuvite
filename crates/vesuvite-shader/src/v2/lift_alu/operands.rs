//! Operand decoding, mode modifiers, lane permutation, and result placement for `Alu`.
use super::super::ir::{Args, DppCtrl, FpMode, IntOp, LaneOp, MaskOp, Op, Precision, Ty, ValueId};
use super::super::lift_cfg::{
    Implicit, MODE_CLAMP_IEEE, ModeState, Operand, mode_denorm_bits, mode_round_bits,
};
use super::{Alu, Enc, R, all_lanes, constant, dpp_ctrl, dpp_read, is_reg, mode};
use crate::gfx10::{Dpp, Encoding, Operand as Field};

impl<'a> Alu<'a> {
    /// vccz/execz/scc/lds_direct as a 32-bit source.
    fn special(&mut self, code: u8) -> R<ValueId> {
        match code {
            251 | 252 => {
                let m = if code == 251 {
                    self.read(Operand::Implicit(Implicit::Vcc), Ty::Mask)?
                } else {
                    self.exec()
                };
                let any = self.mask(MaskOp::Any, Ty::BOOL, &[m]);
                let (zero, one) = (self.konst(Ty::U32, 0), self.konst(Ty::U32, 1));
                Ok(self.select(Ty::U32, any, zero, one))
            }
            253 => {
                let scc = self.scc()?;
                Ok(self.b2u(scc))
            }
            _ => self.read(Operand::Implicit(Implicit::LdsDirect), Ty::U32),
        }
    }

    pub(super) fn reinterpret(&mut self, x: ValueId, from: Ty, to: Ty) -> ValueId {
        if from == to {
            x
        } else {
            self.push(to, Op::Bitcast(x))
        }
    }

    /// A 32-bit source as `ty` (`U32`, `F32` or another 32-bit data type), with SDWA and DPP applied.
    pub fn src32(&mut self, k: usize, ty: Ty) -> R<ValueId> {
        let f = self.field(k)?;
        let x = if is_reg(f) {
            self.read(Operand::Src(k as u8), ty)?
        } else if let Field::Const(c @ 251..=254) = f {
            let u = self.special(c)?;
            self.reinterpret(u, Ty::U32, ty)
        } else {
            let bits = constant(f, Enc::B32).map_err(|e| self.refuse(e))?;
            self.konst(ty, bits.unwrap_or(0))
        };
        let x = if k == 0 && self.v.dpp.is_some() {
            self.permute(x, ty)?
        } else {
            x
        };
        match self.v.sdwa.map(|s| (s.src_sel.get(k).copied(), s.sext >> k & 1 != 0)) {
            Some((Some(sel @ 0..=5), sext)) => {
                let u = self.reinterpret(x, ty, Ty::U32);
                let (at, width) = sel_field(sel);
                let (at, width) = (self.konst(Ty::U32, at), self.konst(Ty::U32, width));
                let picked = self.int(IntOp::Bfe { signed: sext }, Ty::U32, &[u, at, width]);
                Ok(self.reinterpret(picked, Ty::U32, ty))
            }
            _ => Ok(x),
        }
    }

    /// Which half a 16-bit source reads: VOP3 `opsel`, or SDWA WORD_1.
    pub fn half_sel(&self, k: usize) -> R<bool> {
        match self.v.sdwa {
            Some(s) => match s.src_sel.get(k).copied().unwrap_or(6) {
                4 | 6 => Ok(false),
                5 => Ok(true),
                _ => Err(self.refuse("a byte select on a 16-bit operand")),
            },
            None => Ok(self.v.opsel >> k & 1 != 0),
        }
    }

    /// The 32-bit container of a 16-bit source (DPP applied), and its constant image if any.
    pub fn container(&mut self, k: usize, enc: Enc) -> R<Result<ValueId, u32>> {
        let f = self.field(k)?;
        if is_reg(f) {
            let x = self.read(Operand::Src(k as u8), Ty::U32)?;
            return Ok(Ok(if k == 0 && self.v.dpp.is_some() {
                self.permute(x, Ty::U32)?
            } else {
                x
            }));
        }
        if let Field::Const(c @ 251..=254) = f {
            return Ok(Ok(self.special(c)?));
        }
        let bits = constant(f, enc).map_err(|e| self.refuse(e))?;
        Ok(Err(bits.unwrap_or(0) as u32))
    }

    /// A 16-bit source as `ty` (`F16` or `U16`).
    pub fn src16(&mut self, k: usize, ty: Ty) -> R<ValueId> {
        let high = self.half_sel(k)?;
        let enc = if ty == Ty::F16 { Enc::H16 } else { Enc::I16 };
        Ok(match self.container(k, enc)? {
            Ok(x) => self.push(
                ty,
                Op::Extract {
                    value: x,
                    index: u8::from(high),
                },
            ),
            Err(image) => self.konst(ty, u64::from(image >> (16 * u32::from(high)) & 0xFFFF)),
        })
    }

    /// A 64-bit source as `ty` (`U64` or `F64`).
    pub fn src64(&mut self, k: usize, ty: Ty, signed: bool) -> R<ValueId> {
        if self.v.sdwa.is_some() || self.v.dpp.is_some() {
            return Err(self.refuse("SDWA or DPP on a 64-bit operand"));
        }
        let f = self.field(k)?;
        if is_reg(f) {
            return self.read(Operand::Src(k as u8), ty);
        }
        if let Field::Const(c @ 251..=254) = f {
            let u = self.special(c)?;
            let zero = self.konst(Ty::U32, 0);
            let wide = self.push(Ty::U64, Op::Compose(vec![u, zero]));
            return Ok(self.reinterpret(wide, Ty::U64, ty));
        }
        let enc = match (ty, signed) {
            (Ty::F64, _) => Enc::F64,
            (_, true) => Enc::I64,
            _ => Enc::U64,
        };
        let bits = constant(f, enc).map_err(|e| self.refuse(e))?;
        Ok(self.konst(ty, bits.unwrap_or(0)))
    }

    /// The site MODE, refused when any `read` bit (`ModeState::bits`) differs across the reaching paths.
    pub fn mode_of(&self, read: u32) -> R<ModeState> {
        if self.unknown & read != 0 {
            return Err(self.refuse("dynamic MODE"));
        }
        Ok(self.mode)
    }

    /// `(f32, f16)` input flush of a mixed-precision op, reading only the MODE bits of the precisions present.
    pub fn mixed_input_flush(&self, single: bool, half: bool) -> R<(bool, bool)> {
        let bit = |on: bool, p: Precision| if on { mode_denorm_bits(p) } else { 0 };
        let read = bit(single, Precision::Single) | bit(half, Precision::Half);
        Ok(mode::mixed_input_flush(self.mode_of(read)?, single, half))
    }

    /// Float input modifiers for the sources feeding op arguments `srcs` (argument order).
    pub fn fp_mode(&self, out: Precision, input: Precision, srcs: &[usize]) -> R<FpMode> {
        self.fp_mode_rounding(out, input, srcs, true)
    }

    /// `fp_mode` for an op whose rounding ignores MODE (`rounds == false`), so FP_ROUND may be unknown.
    pub fn fp_mode_rounding(
        &self,
        out: Precision,
        input: Precision,
        srcs: &[usize],
        rounds: bool,
    ) -> R<FpMode> {
        let round = if rounds { mode_round_bits(out) } else { 0 };
        let read = round | mode_denorm_bits(out) | mode_denorm_bits(input) | MODE_CLAMP_IEEE;
        let mut m = mode::fp_mode(self.mode_of(read)?, out, input);
        for (i, &k) in srcs.iter().enumerate().take(3) {
            m.absolute[i] = self.v.abs >> k & 1 != 0;
            m.negate[i] = self.v.neg >> k & 1 != 0;
        }
        m.scale = mode::omod(self.v.omod, &m);
        m.clamp = self.v.clamp;
        Ok(m)
    }

    /// Integer operations take no float input modifiers.
    pub fn no_fp_mods(&self) -> R<()> {
        if self.v.abs != 0 || self.v.neg != 0 || self.v.omod != 0 {
            Err(self.refuse("float modifiers on an integer operation"))
        } else {
            Ok(())
        }
    }

    /// Integer sources of a float-result op take no `abs`/`neg`; OMOD and clamp act on the float result.
    pub fn no_int_input_mods(&self) -> R<()> {
        if self.v.abs != 0 || self.v.neg != 0 {
            Err(self.refuse("float input modifiers on an integer source"))
        } else {
            Ok(())
        }
    }

    /// Apply VOP3 `abs`/`neg` of source `k` as sign-bit operations on raw 32-bit data.
    pub fn bit_mods(&mut self, k: usize, x: ValueId) -> ValueId {
        let mut x = x;
        if self.v.abs >> k & 1 != 0 {
            let m = self.konst(Ty::U32, 0x7FFF_FFFF);
            x = self.int(IntOp::And, Ty::U32, &[x, m]);
        }
        if self.v.neg >> k & 1 != 0 {
            let m = self.konst(Ty::U32, 0x8000_0000);
            x = self.int(IntOp::Xor, Ty::U32, &[x, m]);
        }
        x
    }

    /// Lane index within the guest wave.
    pub fn lane_id(&mut self) -> ValueId {
        let all = self.konst(Ty::Mask, all_lanes(self.guest));
        let zero = self.konst(Ty::U32, 0);
        let lo = self.mask(MaskOp::Mbcnt { high: false }, Ty::U32, &[all, zero]);
        match self.guest {
            super::super::ir::Width::W32 => lo,
            super::super::ir::Width::W64 => self.mask(MaskOp::Mbcnt { high: true }, Ty::U32, &[all, lo]),
        }
    }

    fn and_enable(&mut self, b: ValueId) {
        self.enable = Some(match self.enable {
            None => b,
            Some(e) => {
                let (eu, bu) = (self.b2u(e), self.b2u(b));
                let both = self.int(IntOp::And, Ty::U32, &[eu, bu]);
                let op = self.nonzero(Ty::U32, both);
                self.push(Ty::BOOL, op)
            }
        });
    }

    /// The current lane's EXEC bit, and a source with inactive lanes reading zero.
    fn active_source(&mut self, x: ValueId, ty: Ty) -> (ValueId, ValueId) {
        let exec = self.exec();
        let active = self.mask(MaskOp::LaneBit, Ty::BOOL, &[exec]);
        let zero = self.konst(ty, 0);
        (active, self.select(ty, active, x, zero))
    }

    /// Write enable from the source lane's EXEC bit, fetched through `fetch`.
    fn source_active(&mut self, fetch: impl Fn(ValueId) -> (LaneOp, Vec<ValueId>)) {
        let exec = self.exec();
        let active = self.mask(MaskOp::LaneBit, Ty::BOOL, &[exec]);
        let bit = self.b2u(active);
        let (op, mut args) = fetch(bit);
        args.insert(0, bit);
        let got = self.push(Ty::U32, Op::Lane(op, Args::new(&args)));
        let op = self.nonzero(Ty::U32, got);
        let on = self.push(Ty::BOOL, op);
        self.and_enable(on);
    }

    /// DPP16/DPP8 on source 0 (RDNA2 §13.3.9-10): FI=0 reads 0 from inactive lanes with BC, else no write.
    fn permute(&mut self, x: ValueId, ty: Ty) -> R<ValueId> {
        if !matches!(self.field(0)?, Field::Vector { .. }) {
            return Err(self.refuse("DPP on a non-VGPR source"));
        }
        let zero = self.konst(ty, 0);
        match self.v.dpp {
            Some(Dpp::Row {
                ctrl,
                row_mask,
                bank_mask,
                bound_ctrl,
                fi,
            }) => {
                let ctrl = dpp_ctrl(ctrl).ok_or_else(|| self.refuse("a DPP16 control GFX10 lacks"))?;
                // FI=0 sources are 0 where inactive, so a lane the host never launched reads as the guest gates it.
                let src = if fi { x } else { self.active_source(x, ty).1 };
                let value = self.push(ty, Op::Lane(dpp_read(ctrl), Args::new(&[src, zero])));
                let zero32 = self.konst(Ty::U32, 0);
                if !fi && !bound_ctrl {
                    self.source_active(|_| (dpp_read(ctrl), vec![zero32]));
                } else if !bound_ctrl && matches!(ctrl, DppCtrl::RowShl(_) | DppCtrl::RowShr(_)) {
                    let one = self.konst(Ty::U32, 1);
                    let inside =
                        self.push(Ty::U32, Op::Lane(dpp_read(ctrl), Args::new(&[one, zero32])));
                    let op = self.nonzero(Ty::U32, inside);
                    let on = self.push(Ty::BOOL, op);
                    self.and_enable(on);
                }
                if row_mask & 0xF != 0xF || bank_mask & 0xF != 0xF {
                    self.row_bank_enable(row_mask, bank_mask);
                }
                Ok(value)
            }
            Some(Dpp::Lanes { sel, fi }) => {
                let src = if fi { x } else { self.active_source(x, ty).1 };
                let lanes = std::array::from_fn(|i| ((sel >> (3 * i)) & 7) as u8);
                Ok(self.push(ty, Op::Lane(dpp_read(DppCtrl::Lanes8(lanes)), Args::new(&[src, zero]))))
            }
            None => Ok(x),
        }
    }

    fn row_bank_enable(&mut self, row_mask: u8, bank_mask: u8) {
        let lane = self.lane_id();
        let k = |s: &mut Self, v: u64| s.konst(Ty::U32, v);
        let (c4, c2, c3, c1) = (k(self, 4), k(self, 2), k(self, 3), k(self, 1));
        let (rows, banks) = (k(self, u64::from(row_mask & 0xF)), k(self, u64::from(bank_mask & 0xF)));
        let row = self.int(IntOp::Lshr, Ty::U32, &[lane, c4]);
        let row = self.int(IntOp::And, Ty::U32, &[row, c3]);
        let bank = self.int(IntOp::Lshr, Ty::U32, &[lane, c2]);
        let bank = self.int(IntOp::And, Ty::U32, &[bank, c3]);
        let r = self.int(IntOp::Lshr, Ty::U32, &[rows, row]);
        let b = self.int(IntOp::Lshr, Ty::U32, &[banks, bank]);
        let both = self.int(IntOp::And, Ty::U32, &[r, b]);
        let both = self.int(IntOp::And, Ty::U32, &[both, c1]);
        let op = self.nonzero(Ty::U32, both);
        let on = self.push(Ty::BOOL, op);
        self.and_enable(on);
    }

    /// `v_permlane16`/`v_permlanex16`: OP_SEL[0] = FI, OP_SEL[1] = BOUND_CTRL.
    pub fn permlane(&mut self, cross: bool) -> R<()> {
        if !matches!(self.field(0)?, Field::Vector { .. }) {
            return Err(self.refuse("permlane of a non-VGPR source"));
        }
        let (fi, bc) = (self.v.opsel & 1 != 0, self.v.opsel & 2 != 0);
        let x = self.read(Operand::Src(0), Ty::U32)?;
        let s1 = self.src32(1, Ty::U32)?;
        let s2 = self.src32(2, Ty::U32)?;
        let op = LaneOp::Permlane16 {
            cross,
            fetch_inactive: true,
            bound_ctrl: true,
        };
        let src = if fi { x } else { self.active_source(x, Ty::U32).1 };
        if !fi && !bc {
            self.source_active(|_| (op, vec![s1, s2]));
        }
        let r = Op::Lane(op, Args::new(&[src, s1, s2]));
        self.out32(Ty::U32, r)
    }

    /// Write a 32-bit result to `Dst(0)` through SDWA placement and the DPP write enable.
    pub fn out32(&mut self, ty: Ty, op: Op) -> R<()> {
        let placed = match self.v.sdwa {
            Some(s) if s.dst_sel < 6 && self.enc != Encoding::Vopc => {
                let r = self.push(ty, op);
                let u = self.reinterpret(r, ty, Ty::U32);
                (Ty::U32, self.place(u, s.dst_sel, s.dst_unused)?)
            }
            _ => (ty, op),
        };
        self.finish(placed.0, placed.1)
    }

    fn finish(&mut self, ty: Ty, op: Op) -> R<()> {
        if !self.wants(Operand::Dst(0)) {
            return Ok(());
        }
        let Some(enable) = self.enable else {
            return self.put(Operand::Dst(0), ty, op);
        };
        let new = self.push(ty, op);
        let old = self.old(ty)?;
        self.put(
            Operand::Dst(0),
            ty,
            Op::Select {
                condition: enable,
                yes: new,
                no: old,
            },
        )
    }

    /// SDWA DST_SEL placement of 32-bit raw bits (RDNA2 §13.3.8: pad, sign-extend, preserve).
    fn place(&mut self, x: ValueId, sel: u8, unused: u8) -> R<Op> {
        let (at, width) = sel_field(sel);
        let field_mask = ((1u64 << width) - 1) << at;
        Ok(match unused {
            1 => {
                let up = self.konst(Ty::U32, 32 - width);
                let down = self.konst(Ty::U32, 32 - width - at);
                let t = self.int(IntOp::Shl, Ty::U32, &[x, up]);
                Op::Int(IntOp::Ashr, Args::new(&[t, down]))
            }
            0 | 2 => {
                let low = self.konst(Ty::U32, (1u64 << width) - 1);
                let t = self.int(IntOp::And, Ty::U32, &[x, low]);
                let shift = self.konst(Ty::U32, at);
                let field = Op::Int(IntOp::Shl, Args::new(&[t, shift]));
                if unused == 0 {
                    field
                } else {
                    let field = self.push(Ty::U32, field);
                    let old = self.old(Ty::U32)?;
                    let keep = self.konst(Ty::U32, !field_mask & 0xFFFF_FFFF);
                    let kept = self.int(IntOp::And, Ty::U32, &[old, keep]);
                    Op::Int(IntOp::Or, Args::new(&[kept, field]))
                }
            }
            _ => return Err(self.refuse("a reserved SDWA DST_UNUSED")),
        })
    }

    /// Write a 16-bit result: GFX10 keeps the other half (VOP3 `opsel[3]` picks the high half).
    pub fn out16(&mut self, ty: Ty, op: Op) -> R<()> {
        if !self.wants(Operand::Dst(0)) {
            return Ok(());
        }
        let r = self.push(ty, op);
        if let Some(s) = self.v.sdwa {
            let bits = self.reinterpret(r, ty, Ty::U16);
            let zero = self.konst(Ty::U16, 0);
            let wide = self.push(Ty::U32, Op::Compose(vec![bits, zero]));
            if s.dst_sel == 6 {
                return self.finish(Ty::U32, Op::Bitcast(wide));
            }
            if s.dst_sel < 4 {
                return Err(self.refuse("a byte destination select on a 16-bit result"));
            }
            let op = self.place(wide, s.dst_sel, s.dst_unused)?;
            return self.finish(Ty::U32, op);
        }
        let high = self.v.opsel >> 3 & 1 != 0;
        let old = self.old(Ty::U32)?;
        let other = self.push(
            Ty::U16,
            Op::Extract {
                value: old,
                index: u8::from(!high),
            },
        );
        let parts = if high { vec![other, r] } else { vec![r, other] };
        self.finish(Ty::U32, Op::Compose(parts))
    }

    /// Write a 64-bit result.
    pub fn out64(&mut self, ty: Ty, op: Op) -> R<()> {
        if self.v.sdwa.is_some() || self.v.dpp.is_some() {
            return Err(self.refuse("SDWA or DPP on a 64-bit result"));
        }
        self.put(Operand::Dst(0), ty, op)
    }
}

/// `(bit offset, width)` of an SDWA select: 0-3 bytes, 4-5 words, 6 dword.
fn sel_field(sel: u8) -> (u64, u64) {
    match sel {
        0..=3 => (8 * u64::from(sel), 8),
        4 | 5 => (16 * u64::from(sel - 4), 16),
        _ => (0, 32),
    }
}
