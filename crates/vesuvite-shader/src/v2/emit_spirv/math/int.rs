use super::super::super::ir::{CmpOp, IntOp, Scalar, Ty};
use super::super::helpers::HelperKey;
use super::super::types::{TypeKey, glsl, op};
use super::super::{Ctx, R, no};

impl Ctx<'_> {
    /// Sign-extend the low `w` bits of a u32 to i32 bits.
    pub fn sext(&mut self, x: u32, w: u32) -> u32 {
        if w >= 32 {
            return x;
        }
        let (i, u) = (self.s.i32(), self.s.u32());
        let sh = self.uc(32 - w);
        let l = self.uop(op::SHIFT_LEFT_LOGICAL, x, sh);
        let li = self.bitcast(i, l);
        let r = self.o(op::SHIFT_RIGHT_ARITHMETIC, i, &[li, sh]);
        self.bitcast(u, r)
    }

    /// `v_bfe_{u,i}32`: field `[off, off + width)` of `x`, offset and width taken mod 32; a field past bit 31 reads the shifted-in fill bits.
    pub fn bfe(&mut self, x: u32, off: u32, width: u32, signed: bool) -> u32 {
        let (u, i) = (self.s.u32(), self.s.i32());
        let off_k = self.literal(off).map(|o| o & 31);
        let wid_k = self.literal(width).map(|w| w & 31);
        if wid_k == Some(0) {
            let zero = self.uc(0);
            return if self.plan.host().model != super::super::WaveModel::LanePairs {
                zero
            } else {
                self.uop(op::BITWISE_AND, x, zero)
            };
        }
        let off_id = match off_k {
            Some(0) => None,
            Some(o) => Some(self.uc(o)),
            None => {
                let m31 = self.uc(31);
                Some(self.uop(op::BITWISE_AND, off, m31))
            }
        };
        if let Some(w) = wid_k {
            let full = off_k.is_some_and(|o| o + w >= 32);
            if signed {
                let xi = self.bitcast(i, x);
                let s = match off_id {
                    Some(o) => self.o(op::SHIFT_RIGHT_ARITHMETIC, i, &[xi, o]),
                    None => xi,
                };
                if full {
                    return self.bitcast(u, s);
                }
                let up = self.uc(32 - w);
                let l = self.o(op::SHIFT_LEFT_LOGICAL, i, &[s, up]);
                let r = self.o(op::SHIFT_RIGHT_ARITHMETIC, i, &[l, up]);
                return self.bitcast(u, r);
            }
            let s = match off_id {
                Some(o) => self.uop(op::SHIFT_RIGHT_LOGICAL, x, o),
                None => x,
            };
            if full {
                return s;
            }
            let mask = self.uc((1u32 << w) - 1);
            return self.uop(op::BITWISE_AND, s, mask);
        }
        let (m31, zero, c32) = (self.uc(31), self.uc(0), self.uc(32));
        let wid = self.uop(op::BITWISE_AND, width, m31);
        let up = self.uop(op::I_SUB, c32, wid);
        let r = if signed {
            let xi = self.bitcast(i, x);
            let s = match off_id {
                Some(o) => self.o(op::SHIFT_RIGHT_ARITHMETIC, i, &[xi, o]),
                None => xi,
            };
            let l = self.o(op::SHIFT_LEFT_LOGICAL, i, &[s, up]);
            let r = self.o(op::SHIFT_RIGHT_ARITHMETIC, i, &[l, up]);
            self.bitcast(u, r)
        } else {
            let s = match off_id {
                Some(o) => self.uop(op::SHIFT_RIGHT_LOGICAL, x, o),
                None => x,
            };
            let l = self.uop(op::SHIFT_LEFT_LOGICAL, s, up);
            self.uop(op::SHIFT_RIGHT_LOGICAL, l, up)
        };
        let empty = self.icmp(op::I_EQUAL, wid, zero);
        self.sel(u, empty, zero, r)
    }

    pub(super) fn int(&mut self, iop: IntOp, a: &[(u32, Ty)], out: Ty) -> R<u32> {
        let ity = a[0].1;
        let w = ity.bits().unwrap_or(32);
        if w == 64 && !matches!(ity, Ty::S(Scalar::U64)) {
            return Err(no("64-bit integer vector op"));
        }
        if !matches!(ity, Ty::S(_)) {
            return Err(no("vector integer op"));
        }
        let t = self.repr(ity)?;
        let ot = self.repr(out)?;
        let x = |i: usize| a[i].0;
        let narrow = |c: &mut Self, r: u32| -> u32 {
            if w == 16 {
                let m = c.uc(0xffff);
                c.uop(op::BITWISE_AND, r, m)
            } else {
                r
            }
        };
        let k = |c: &mut Self, v: u64| -> u32 {
            if w == 64 {
                let t = c.s.ty(TypeKey::Int(64, false));
                c.s.constant(t, &[v as u32, (v >> 32) as u32])
            } else {
                c.uc(v as u32)
            }
        };
        let signed_of = |c: &mut Self, v: u32| -> u32 {
            if w == 16 { c.sext(v, 16) } else { v }
        };
        let sty = if w == 64 {
            self.s.ty(TypeKey::Int(64, true))
        } else {
            self.s.i32()
        };
        let bty = self.s.bool();
        let r = match iop {
            IntOp::Add => {
                let r = self.bin(op::I_ADD, t, x(0), x(1));
                narrow(self, r)
            }
            IntOp::Sub => {
                let r = self.bin(op::I_SUB, t, x(0), x(1));
                narrow(self, r)
            }
            IntOp::Mul => {
                let r = self.bin(op::I_MUL, t, x(0), x(1));
                narrow(self, r)
            }
            IntOp::AddCarry | IntOp::SubBorrow => {
                let (one, zero) = (k(self, 1), k(self, 0));
                let c = self.sel(t, x(2), one, zero);
                let o = if iop == IntOp::AddCarry { op::I_ADD } else { op::I_SUB };
                let r = self.bin(o, t, x(0), x(1));
                let r = self.bin(o, t, r, c);
                narrow(self, r)
            }
            IntOp::CarryOut | IntOp::CarryOutWith => {
                let s = self.bin(op::I_ADD, t, x(0), x(1));
                let s = narrow(self, s);
                let c1 = self.icmp(op::U_LESS_THAN, s, x(0));
                if iop == IntOp::CarryOut {
                    c1
                } else {
                    let (one, zero) = (k(self, 1), k(self, 0));
                    let cin = self.sel(t, x(2), one, zero);
                    let s2 = self.bin(op::I_ADD, t, s, cin);
                    let s2 = narrow(self, s2);
                    let c2 = self.icmp(op::U_LESS_THAN, s2, s);
                    self.bor(c1, c2)
                }
            }
            IntOp::BorrowOut => self.icmp(op::U_LESS_THAN, x(0), x(1)),
            IntOp::BorrowOutWith => {
                let b1 = self.icmp(op::U_LESS_THAN, x(0), x(1));
                let d = self.bin(op::I_SUB, t, x(0), x(1));
                let d = narrow(self, d);
                let (one, zero) = (k(self, 1), k(self, 0));
                let bin = self.sel(t, x(2), one, zero);
                let b2 = self.icmp(op::U_LESS_THAN, d, bin);
                self.bor(b1, b2)
            }
            IntOp::AddSat { signed } | IntOp::SubSat { signed } => {
                let add = matches!(iop, IntOp::AddSat { .. });
                let o = if add { op::I_ADD } else { op::I_SUB };
                let r = self.bin(o, t, x(0), x(1));
                let r = narrow(self, r);
                if !signed {
                    let over = if add {
                        self.icmp(op::U_LESS_THAN, r, x(0))
                    } else {
                        self.icmp(op::U_LESS_THAN, x(0), x(1))
                    };
                    let lim = if add { k(self, (1u64 << w) - 1 | if w == 64 { u64::MAX } else { 0 }) } else { k(self, 0) };
                    self.sel(t, over, lim, r)
                } else {
                    let (sa, sb, sr) = (signed_of(self, x(0)), signed_of(self, x(1)), signed_of(self, r));
                    let ta = self.bin(op::BITWISE_XOR, t, sa, sr);
                    let tb = if add {
                        self.bin(op::BITWISE_XOR, t, sb, sr)
                    } else {
                        let nb = self.bin(op::BITWISE_XOR, t, sa, sb);
                        nb
                    };
                    let both = self.bin(op::BITWISE_AND, t, ta, tb);
                    let bi = self.bitcast(sty, both);
                    let z = self.s.null(sty);
                    let over = self.icmp(op::S_LESS_THAN, bi, z);
                    let sai = self.bitcast(sty, sa);
                    let neg = self.icmp(op::S_LESS_THAN, sai, z);
                    let (min, max) = (k(self, 1u64 << (w - 1)), k(self, (1u64 << (w - 1)) - 1));
                    let min = narrow(self, min);
                    let lim = self.sel(t, neg, min, max);
                    self.sel(t, over, lim, r)
                }
            }
            IntOp::MulHi { signed } => {
                let st = self.s.ty(TypeKey::Struct(vec![t, t], false));
                let (o, xa, xb) = if signed {
                    let (sa, sb) = (self.bitcast(sty, x(0)), self.bitcast(sty, x(1)));
                    let s2 = self.s.ty(TypeKey::Struct(vec![sty, sty], false));
                    let r = self.o(op::S_MUL_EXTENDED, s2, &[sa, sb]);
                    let hi = self.o(op::COMPOSITE_EXTRACT, sty, &[r, 1]);
                    (Some(self.bitcast(t, hi)), 0, 0)
                } else {
                    (None, x(0), x(1))
                };
                match o {
                    Some(r) => r,
                    None => {
                        let r = self.o(op::U_MUL_EXTENDED, st, &[xa, xb]);
                        self.o(op::COMPOSITE_EXTRACT, t, &[r, 1])
                    }
                }
            }
            IntOp::Mul24 { signed } | IntOp::MulHi24 { signed } | IntOp::Mad24 { signed } => {
                let ext = |c: &mut Self, v: u32| {
                    if signed {
                        c.sext(v, 24)
                    } else {
                        let m = c.uc(0x00ff_ffff);
                        c.uop(op::BITWISE_AND, v, m)
                    }
                };
                let (ea, eb) = (ext(self, x(0)), ext(self, x(1)));
                match iop {
                    IntOp::MulHi24 { .. } => {
                        let st = self.s.ty(TypeKey::Struct(vec![t, t], false));
                        if signed {
                            let s2 = self.s.ty(TypeKey::Struct(vec![sty, sty], false));
                            let (sa, sb) = (self.bitcast(sty, ea), self.bitcast(sty, eb));
                            let r = self.o(op::S_MUL_EXTENDED, s2, &[sa, sb]);
                            let hi = self.o(op::COMPOSITE_EXTRACT, sty, &[r, 1]);
                            self.bitcast(t, hi)
                        } else {
                            let r = self.o(op::U_MUL_EXTENDED, st, &[ea, eb]);
                            self.o(op::COMPOSITE_EXTRACT, t, &[r, 1])
                        }
                    }
                    IntOp::Mad24 { .. } => {
                        let p = self.bin(op::I_MUL, t, ea, eb);
                        self.bin(op::I_ADD, t, p, x(2))
                    }
                    _ => self.bin(op::I_MUL, t, ea, eb),
                }
            }
            IntOp::Mad64 { signed } => {
                let u64t = self.s.ty(TypeKey::Int(64, false));
                let (ea, eb) = if signed {
                    let i64t = self.s.ty(TypeKey::Int(64, true));
                    let (sa, sb) = (self.bitcast(sty, x(0)), self.bitcast(sty, x(1)));
                    let (wa, wb) = (
                        self.o(op::S_CONVERT, i64t, &[sa]),
                        self.o(op::S_CONVERT, i64t, &[sb]),
                    );
                    (self.bitcast(u64t, wa), self.bitcast(u64t, wb))
                } else {
                    (
                        self.o(op::U_CONVERT, u64t, &[x(0)]),
                        self.o(op::U_CONVERT, u64t, &[x(1)]),
                    )
                };
                let p = self.bin(op::I_MUL, u64t, ea, eb);
                self.bin(op::I_ADD, u64t, p, x(2))
            }
            IntOp::Min { signed }
            | IntOp::Max { signed }
            | IntOp::Min3 { signed }
            | IntOp::Max3 { signed }
            | IntOp::Med3 { signed } => {
                let (fmin, fmax) = if signed {
                    (glsl::S_MIN, glsl::S_MAX)
                } else {
                    (glsl::U_MIN, glsl::U_MAX)
                };
                let conv = |c: &mut Self, v: u32| -> u32 {
                    if signed {
                        let e = signed_of(c, v);
                        c.bitcast(sty, e)
                    } else {
                        v
                    }
                };
                let at = if signed { sty } else { t };
                let xs: Vec<u32> = (0..a.len()).map(|i| conv(self, x(i))).collect();
                let r = match iop {
                    IntOp::Min { .. } => self.g(fmin, at, &[xs[0], xs[1]]),
                    IntOp::Max { .. } => self.g(fmax, at, &[xs[0], xs[1]]),
                    IntOp::Min3 { .. } => {
                        let m = self.g(fmin, at, &[xs[0], xs[1]]);
                        self.g(fmin, at, &[m, xs[2]])
                    }
                    IntOp::Max3 { .. } => {
                        let m = self.g(fmax, at, &[xs[0], xs[1]]);
                        self.g(fmax, at, &[m, xs[2]])
                    }
                    _ => {
                        let lo = self.g(fmin, at, &[xs[0], xs[1]]);
                        let hi = self.g(fmax, at, &[xs[0], xs[1]]);
                        let m = self.g(fmin, at, &[hi, xs[2]]);
                        self.g(fmax, at, &[lo, m])
                    }
                };
                let r = if signed { self.bitcast(t, r) } else { r };
                narrow(self, r)
            }
            IntOp::And | IntOp::Or | IntOp::Xor => {
                let o = match iop {
                    IntOp::And => op::BITWISE_AND,
                    IntOp::Or => op::BITWISE_OR,
                    _ => op::BITWISE_XOR,
                };
                self.bin(o, t, x(0), x(1))
            }
            IntOp::Not | IntOp::AndN2 | IntOp::OrN2 | IntOp::Nand | IntOp::Nor | IntOp::Xnor => {
                let not = |c: &mut Self, v: u32| {
                    let r = c.o(op::NOT, t, &[v]);
                    narrow(c, r)
                };
                match iop {
                    IntOp::Not => not(self, x(0)),
                    IntOp::AndN2 => {
                        let nb = not(self, x(1));
                        self.bin(op::BITWISE_AND, t, x(0), nb)
                    }
                    IntOp::OrN2 => {
                        let nb = not(self, x(1));
                        self.bin(op::BITWISE_OR, t, x(0), nb)
                    }
                    IntOp::Nand => {
                        let r = self.bin(op::BITWISE_AND, t, x(0), x(1));
                        not(self, r)
                    }
                    IntOp::Nor => {
                        let r = self.bin(op::BITWISE_OR, t, x(0), x(1));
                        not(self, r)
                    }
                    _ => {
                        let r = self.bin(op::BITWISE_XOR, t, x(0), x(1));
                        not(self, r)
                    }
                }
            }
            IntOp::Shl | IntOp::Lshr | IntOp::Ashr => {
                let amount = self.bits32(x(1), a[1].1)?;
                let sh_k = self.literal(amount).map(|k| k & (w - 1));
                if sh_k == Some(0) && self.same_slice(x(0)) {
                    if iop == IntOp::Lshr { x(0) } else { narrow(self, x(0)) }
                } else {
                    let sh = match sh_k {
                        Some(s) => self.uc(s),
                        None => {
                            let m = self.uc(w - 1);
                            self.uop(op::BITWISE_AND, amount, m)
                        }
                    };
                    match iop {
                        IntOp::Shl => {
                            let r = self.bin(op::SHIFT_LEFT_LOGICAL, t, x(0), sh);
                            narrow(self, r)
                        }
                        IntOp::Lshr => self.bin(op::SHIFT_RIGHT_LOGICAL, t, x(0), sh),
                        _ => {
                            let s = signed_of(self, x(0));
                            let si = self.bitcast(sty, s);
                            let r = self.o(op::SHIFT_RIGHT_ARITHMETIC, sty, &[si, sh]);
                            let r = self.bitcast(t, r);
                            narrow(self, r)
                        }
                    }
                }
            }
            IntOp::SignExtend { from } => {
                if w == 64 {
                    let i64t = self.s.ty(TypeKey::Int(64, true));
                    let shv = self.uc(64 - u32::from(from));
                    let l = self.bin(op::SHIFT_LEFT_LOGICAL, t, x(0), shv);
                    let li = self.bitcast(i64t, l);
                    let r = self.o(op::SHIFT_RIGHT_ARITHMETIC, i64t, &[li, shv]);
                    self.bitcast(t, r)
                } else {
                    let r = self.sext(x(0), u32::from(from));
                    narrow(self, r)
                }
            }
            IntOp::Cmp { op: c, signed } => {
                let (xa, xb) = if signed {
                    let (sa, sb) = (signed_of(self, x(0)), signed_of(self, x(1)));
                    (self.bitcast(sty, sa), self.bitcast(sty, sb))
                } else {
                    (x(0), x(1))
                };
                let o = match (c, signed) {
                    (CmpOp::False, _) => return Ok(self.s.bc(false)),
                    (CmpOp::True, _) => return Ok(self.s.bc(true)),
                    (CmpOp::Eq, _) => op::I_EQUAL,
                    (CmpOp::Lg | CmpOp::Neq, _) => op::I_NOT_EQUAL,
                    (CmpOp::Lt, false) => op::U_LESS_THAN,
                    (CmpOp::Lt, true) => op::S_LESS_THAN,
                    (CmpOp::Le, false) => op::U_LESS_THAN_EQUAL,
                    (CmpOp::Le, true) => op::S_LESS_THAN_EQUAL,
                    (CmpOp::Gt, false) => op::U_GREATER_THAN,
                    (CmpOp::Gt, true) => op::S_GREATER_THAN,
                    (CmpOp::Ge, false) => op::U_GREATER_THAN_EQUAL,
                    (CmpOp::Ge, true) => op::S_GREATER_THAN_EQUAL,
                    _ => return Err(no("unordered integer compare")),
                };
                self.bin(o, bty, xa, xb)
            }
            _ if w != 32 => return Err(no("bit op on a non-32-bit integer")),
            IntOp::Bfe { signed } => self.bfe(x(0), x(1), x(2), signed),
            IntOp::Bfi => {
                let a0 = self.uop(op::BITWISE_AND, x(0), x(1));
                let n = self.o(op::NOT, t, &[x(0)]);
                let a1 = self.uop(op::BITWISE_AND, n, x(2));
                self.uop(op::BITWISE_OR, a0, a1)
            }
            IntOp::Bfm => {
                let wd_k = self.literal(x(0)).map(|k| k & 31);
                let off_k = self.literal(x(1)).map(|k| k & 31);
                let shared_const = self.plan.host().model != super::super::WaveModel::LanePairs;
                if let (Some(wd), Some(off)) = (wd_k, off_k) {
                    let c = self.uc(((1u32 << wd).wrapping_sub(1)).wrapping_shl(off));
                    if shared_const {
                        c
                    } else {
                        let zero = self.uc(0);
                        self.uop(op::BITWISE_OR, c, zero)
                    }
                } else {
                    let (m31, one) = (self.uc(31), self.uc(1));
                    let mask = match wd_k {
                        Some(wd) => self.uc((1u32 << wd).wrapping_sub(1)),
                        None => {
                            let wd = self.uop(op::BITWISE_AND, x(0), m31);
                            let b = self.uop(op::SHIFT_LEFT_LOGICAL, one, wd);
                            self.uop(op::I_SUB, b, one)
                        }
                    };
                    match off_k {
                        Some(0) => {
                            if self.same_slice(mask) {
                                mask
                            } else {
                                let zero = self.uc(0);
                                self.uop(op::BITWISE_OR, mask, zero)
                            }
                        }
                        Some(o) => {
                            let off = self.uc(o);
                            self.uop(op::SHIFT_LEFT_LOGICAL, mask, off)
                        }
                        None => {
                            let off = self.uop(op::BITWISE_AND, x(1), m31);
                            self.uop(op::SHIFT_LEFT_LOGICAL, mask, off)
                        }
                    }
                }
            }
            IntOp::BitReverse => self.o(op::BIT_REVERSE, t, &[x(0)]),
            IntOp::PopCount => self.o(op::BIT_COUNT, t, &[x(0)]),
            IntOp::FindMsb { signed } => {
                let f = if signed { glsl::FIND_S_MSB } else { glsl::FIND_U_MSB };
                let src = if signed { self.bitcast(sty, x(0)) } else { x(0) };
                let i = self.s.i32();
                let p = self.g(f, i, &[src]);
                self.bitcast(t, p)
            }
            IntOp::FindLsb => {
                let i = self.s.i32();
                let p = self.g(glsl::FIND_I_LSB, i, &[x(0)]);
                self.bitcast(t, p)
            }
            IntOp::AlignBit | IntOp::AlignByte => {
                let shift_k = self.literal(x(2)).map(|k| {
                    if iop == IntOp::AlignBit { k & 31 } else { (k & 3) << 3 }
                });
                if let Some(s) = shift_k {
                    if s == 0 && self.same_slice(x(1)) {
                        x(1)
                    } else if s == 0 {
                        let zero = self.uc(0);
                        self.uop(op::BITWISE_OR, x(1), zero)
                    } else {
                        let (lo_s, hi_s) = (self.uc(s), self.uc(32 - s));
                        let lo = self.uop(op::SHIFT_RIGHT_LOGICAL, x(1), lo_s);
                        let hi = self.uop(op::SHIFT_LEFT_LOGICAL, x(0), hi_s);
                        self.uop(op::BITWISE_OR, lo, hi)
                    }
                } else {
                    let s = if iop == IntOp::AlignBit {
                        let m = self.uc(31);
                        self.uop(op::BITWISE_AND, x(2), m)
                    } else {
                        let (m, three) = (self.uc(3), self.uc(3));
                        let b = self.uop(op::BITWISE_AND, x(2), m);
                        self.uop(op::SHIFT_LEFT_LOGICAL, b, three)
                    };
                    let lo = self.uop(op::SHIFT_RIGHT_LOGICAL, x(1), s);
                    let (c32, zero) = (self.uc(32), self.uc(0));
                    let up = self.uop(op::I_SUB, c32, s);
                    let hi = self.uop(op::SHIFT_LEFT_LOGICAL, x(0), up);
                    let none = self.icmp(op::I_EQUAL, s, zero);
                    let hi = self.sel(t, none, zero, hi);
                    self.uop(op::BITWISE_OR, lo, hi)
                }
            }
            IntOp::Perm => {
                if let Some(sel) = self.literal(a[2].0) {
                    self.perm_const(a[0].0, a[1].0, sel)
                } else {
                    let args: Vec<u32> = a.iter().map(|p| p.0).collect();
                    self.call(HelperKey::Int(iop), &args)?
                }
            }
            IntOp::Sad { .. } | IntOp::Lerp | IntOp::Dot { .. } => {
                let key = HelperKey::Int(iop);
                let args: Vec<u32> = a.iter().map(|p| p.0).collect();
                self.call(key, &args)?
            }
        };
        let _ = ot;
        Ok(r)
    }

    /// Bit-exact constant-selector `v_perm_b32`, active under both `Exact` and `NvObservation`.
    fn perm_const(&mut self, src0: u32, src1: u32, sel: u32) -> u32 {
        let mut copies: Vec<((u32, i8), u32)> = Vec::new();
        let mut sext = [0u32; 4];
        let mut const_or = 0u32;
        for i in 0..4u32 {
            let s = (sel >> (8 * i)) & 0xff;
            let byte_mask = 0xffu32 << (8 * i);
            match s {
                0..=7 => {
                    let (src, sb) = if s < 4 { (src1, s as i8) } else { (src0, (s - 4) as i8) };
                    let key = (src, i as i8 - sb);
                    if let Some((_, m)) = copies.iter_mut().find(|(k, _)| *k == key) {
                        *m |= byte_mask;
                    } else {
                        copies.push((key, byte_mask));
                    }
                }
                8..=11 => sext[(s - 8) as usize] |= byte_mask,
                12 => {}
                _ => const_or |= byte_mask,
            }
        }
        let mut parts: Vec<u32> = Vec::new();
        let mut emitted = false;
        for ((src, delta), out_mask) in copies {
            let (shifted, surviving) = if delta == 0 {
                (src, u32::MAX)
            } else if delta > 0 {
                let sh = u32::from(delta as u8) * 8;
                let k = self.uc(sh);
                emitted = true;
                (self.uop(op::SHIFT_LEFT_LOGICAL, src, k), u32::MAX << sh)
            } else {
                let sh = u32::from((-delta) as u8) * 8;
                let k = self.uc(sh);
                emitted = true;
                (self.uop(op::SHIFT_RIGHT_LOGICAL, src, k), u32::MAX >> sh)
            };
            let part = if out_mask == surviving {
                shifted
            } else {
                let m = self.uc(out_mask);
                emitted = true;
                self.uop(op::BITWISE_AND, shifted, m)
            };
            parts.push(part);
        }
        let (u, i32t) = (self.s.u32(), self.s.i32());
        for (c, &dst_mask) in sext.iter().enumerate() {
            if dst_mask == 0 {
                continue;
            }
            emitted = true;
            let (src, bit) = [(src1, 15u32), (src1, 31), (src0, 15), (src0, 31)][c];
            let top = if bit == 15 {
                let k16 = self.uc(16);
                self.uop(op::SHIFT_LEFT_LOGICAL, src, k16)
            } else {
                src
            };
            let k31 = self.uc(31);
            let ti = self.bitcast(i32t, top);
            let fi = self.o(op::SHIFT_RIGHT_ARITHMETIC, i32t, &[ti, k31]);
            let fill = self.bitcast(u, fi);
            let part = if dst_mask == u32::MAX {
                fill
            } else {
                let m = self.uc(dst_mask);
                self.uop(op::BITWISE_AND, fill, m)
            };
            parts.push(part);
        }
        if const_or != 0 {
            parts.push(self.uc(const_or));
        }
        let out = match parts.split_first() {
            None => self.uc(0),
            Some((&first, rest)) => {
                if !rest.is_empty() {
                    emitted = true;
                }
                rest.iter().fold(first, |acc, &p| self.uop(op::BITWISE_OR, acc, p))
            }
        };
        if !emitted && self.plan.host().model == super::super::WaveModel::LanePairs {
            let zero = self.uc(0);
            self.uop(op::BITWISE_OR, out, zero)
        } else {
            out
        }
    }
}
