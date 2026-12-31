use super::super::super::ir::{CvtOp, FpOp, IntOp, MixDst, MixSel, MixSrc, Scale};
use super::super::types::{TypeKey, glsl, op};
use super::super::{Ctx, R, no};
use super::{EXP, FpSite, HelperKey, LEGACY_DEFAULT_NAN, SIGN};

const GLSL_PACK_HALF_2X16: u32 = 58;

impl Ctx<'_> {
    /// Host f32 to f16 bits (RNE) in the low half of a `u32`.
    pub(in crate::v2::emit_spirv) fn pack_f16_lo(&mut self, x: u32) -> u32 {
        let (f, u) = (self.s.f32(), self.s.u32());
        let v2 = self.s.vec(f, 2);
        let z = self.s.fc(0.0);
        let pair = self.o(op::COMPOSITE_CONSTRUCT, v2, &[x, z]);
        self.g(GLSL_PACK_HALF_2X16, u, &[pair])
    }

    fn half_f32_min_max(&mut self, max: bool, a: u32, b: u32) -> u32 {
        let (f, u, bt) = (self.s.f32(), self.s.u32(), self.s.bool());
        let r = self.g(if max { glsl::N_MAX } else { glsl::N_MIN }, f, &[a, b]);
        let eq = self.bin(op::F_ORD_EQUAL, bt, a, b);
        let merge = if max { op::BITWISE_AND } else { op::BITWISE_OR };
        let (x, y) = (self.bitcast(u, a), self.bitcast(u, b));
        let m = self.uop(merge, x, y);
        let signed = self.bitcast(f, m);
        self.sel(f, eq, signed, r)
    }

    fn half_f32_unary(&mut self, fop: FpOp, x: &[u32]) -> R<u32> {
        let (f, bt) = (self.s.f32(), self.s.bool());
        Ok(match fop {
            FpOp::Min3 | FpOp::Max3 => {
                let max = fop == FpOp::Max3;
                let m = self.half_f32_min_max(max, x[0], x[1]);
                self.half_f32_min_max(max, m, x[2])
            }
            FpOp::Med3 => {
                let lo = self.half_f32_min_max(false, x[0], x[1]);
                let hi = self.half_f32_min_max(true, x[0], x[1]);
                let t = self.half_f32_min_max(false, hi, x[2]);
                let median = self.half_f32_min_max(true, lo, t);
                let least = self.half_f32_min_max(false, lo, x[2]);
                let n0 = self.o(op::IS_NAN, bt, &[x[0]]);
                let n1 = self.o(op::IS_NAN, bt, &[x[1]]);
                let n2 = self.o(op::IS_NAN, bt, &[x[2]]);
                let ab = self.bor(n0, n1);
                let any = self.bor(ab, n2);
                self.sel(f, any, least, median)
            }
            FpOp::Floor => self.g(glsl::FLOOR, f, &[x[0]]),
            FpOp::Ceil => self.g(glsl::CEIL, f, &[x[0]]),
            FpOp::Trunc => self.g(glsl::TRUNC, f, &[x[0]]),
            FpOp::RoundEven => self.g(glsl::ROUND_EVEN, f, &[x[0]]),
            FpOp::Fract => {
                let fl = self.g(glsl::FLOOR, f, &[x[0]]);
                let d = self.bin(op::F_SUB, f, x[0], fl);
                let below = self.s.fc(f32::from_bits(0x3f7f_ffff));
                let over = self.bin(op::F_ORD_GREATER_THAN, bt, d, below);
                let r = self.sel(f, over, below, d);
                if self.relaxed() {
                    r
                } else {
                    let nan = self.o(op::IS_NAN, bt, &[x[0]]);
                    self.sel(f, nan, x[0], r)
                }
            }
            FpOp::Exp2 => {
                let r = self.g(glsl::EXP2, f, &[x[0]]);
                if self.relaxed() {
                    r
                } else {
                    let nan = self.o(op::IS_NAN, bt, &[x[0]]);
                    self.sel(f, nan, x[0], r)
                }
            }
            FpOp::Log2 => self.call(HelperKey::Log2_32, &[x[0]])?,
            FpOp::Sin | FpOp::Cos => self.call(HelperKey::Trig32 { cos: fop == FpOp::Cos }, &[x[0]])?,
            _ => return Err(no("16-bit float op not lowered")),
        })
    }

    /// An f16 op over carried bits: exact in f32 (or round-to-odd for FMA), RNE back, F82 NaNs.
    pub(super) fn half(&mut self, fop: FpOp, site: FpSite, p: &[u32]) -> R<u32> {
        let (u, f, bt) = (self.s.u32(), self.s.f32(), self.s.bool());
        let ins: Vec<u32> = p
            .iter()
            .map(|&h| if site.flush_in { self.ftz16(h) } else { h })
            .collect();
        let wide: Vec<u32> = ins
            .iter()
            .map(|&h| self.call(HelperKey::H2F, &[h]))
            .collect::<R<_>>()?;
        let w = |i: usize| wide[i];
        let narrow = |c: &mut Self, v: u32| c.call(HelperKey::F2H { rtz: false }, &[v]);
        let (one, zero) = (self.uc(1), self.uc(0));
        let r = match fop {
            FpOp::Cmp(c) => {
                let b = self.fcmp(c, w(0), w(1));
                return Ok(self.sel(u, b, one, zero));
            }
            FpOp::Class => {
                let class = self.call(HelperKey::Class16, &[p[0]])?;
                let m = self.uop(op::BITWISE_AND, class, p[1]);
                let hit = self.icmp(op::I_NOT_EQUAL, m, zero);
                return Ok(self.sel(u, hit, one, zero));
            }
            FpOp::FrexpExp => {
                let i = self.s.i32();
                let st = self.s.ty(TypeKey::Struct(vec![f, i], false));
                let r = self.g(glsl::FREXP_STRUCT, st, &[w(0)]);
                let e = self.o(op::COMPOSITE_EXTRACT, i, &[r, 1]);
                let e = self.bitcast(u, e);
                let nan = self.o(op::IS_NAN, bt, &[w(0)]);
                let inf = self.o(op::IS_INF, bt, &[w(0)]);
                let sp = self.bor(nan, inf);
                let m = self.uc(0xffff);
                let e = self.uop(op::BITWISE_AND, e, m);
                return Ok(self.sel(u, sp, zero, e));
            }
            FpOp::FrexpMant => {
                let i = self.s.i32();
                let st = self.s.ty(TypeKey::Struct(vec![f, i], false));
                let r = self.g(glsl::FREXP_STRUCT, st, &[w(0)]);
                self.o(op::COMPOSITE_EXTRACT, f, &[r, 0])
            }
            FpOp::Add => self.bin(op::F_ADD, f, w(0), w(1)),
            FpOp::Sub => self.bin(op::F_SUB, f, w(0), w(1)),
            FpOp::Mul => self.bin(op::F_MUL, f, w(0), w(1)),
            FpOp::Mad => {
                let prod = self.bin(op::F_MUL, f, w(0), w(1));
                let ph = narrow(self, prod)?;
                let ph = if site.flush_in { self.ftz16(ph) } else { ph };
                let pw = self.call(HelperKey::H2F, &[ph])?;
                self.bin(op::F_ADD, f, pw, w(2))
            }
            FpOp::Fma => self.fma16_odd(w(0), w(1), w(2)),
            FpOp::Min | FpOp::Max => self.half_f32_min_max(fop == FpOp::Max, w(0), w(1)),
            FpOp::Min3 | FpOp::Max3 | FpOp::Med3 | FpOp::Floor | FpOp::Ceil | FpOp::Trunc
            | FpOp::RoundEven | FpOp::Fract | FpOp::Exp2 | FpOp::Log2 | FpOp::Sin | FpOp::Cos => {
                self.half_f32_unary(fop, &wide)?
            }
            FpOp::Rcp => {
                let one = self.s.fc(1.0);
                self.bin(op::F_DIV, f, one, w(0))
            }
            FpOp::Sqrt => self.g(glsl::SQRT, f, &[w(0)]),
            FpOp::Rsq => {
                let s = self.g(glsl::SQRT, f, &[w(0)]);
                let one = self.s.fc(1.0);
                self.bin(op::F_DIV, f, one, s)
            }
            FpOp::Ldexp => {
                let i = self.s.i32();
                let e = self.bitcast(i, p[1]);
                self.g(glsl::LDEXP, f, &[w(0), e])
            }
            _ => return Err(no("16-bit float op not lowered")),
        };
        let h = narrow(self, r)?;
        let h = self.repair16(fop, &ins, h, site.ieee);
        self.post16(h, site)
    }

    /// RDNA f16 exceptional results on bits, shared by the emulated and native routes: the first NaN operand wins (quieted only under `MODE.IEEE`), a generated NaN is `0xfe00`, min/max of two NaNs is the first.
    pub(in crate::v2::emit_spirv) fn repair16(&mut self, fop: FpOp, ins: &[u32], h: u32, ieee: bool) -> u32 {
        let u = self.s.u32();
        let pass = |c: &mut Self, x: u32| {
            if ieee {
                let q = c.uc(0x0200);
                c.uop(op::BITWISE_OR, x, q)
            } else {
                x
            }
        };
        let n = match fop {
            FpOp::Min | FpOp::Max => {
                let (a, b) = (self.is_nan_bits(ins[0], 0x7fff, 0x7c00), self.is_nan_bits(ins[1], 0x7fff, 0x7c00));
                let both = self.band(a, b);
                let first = pass(self, ins[0]);
                return self.sel(u, both, first, h);
            }
            FpOp::FrexpMant => {
                let e = self.uc(0x7c00);
                let exp = self.uop(op::BITWISE_AND, ins[0], e);
                let special = self.icmp(op::I_EQUAL, exp, e);
                return self.sel(u, special, ins[0], h);
            }
            FpOp::Add | FpOp::Sub | FpOp::Mul => 2,
            FpOp::Fma | FpOp::Mad => 3,
            FpOp::Rcp | FpOp::Sqrt | FpOp::Rsq | FpOp::Exp2 | FpOp::Log2 | FpOp::Sin | FpOp::Cos
            | FpOp::Floor | FpOp::Ceil | FpOp::Trunc | FpOp::RoundEven | FpOp::Fract | FpOp::Ldexp => 1,
            _ => return h,
        };
        let generated = self.is_nan_bits(h, 0x7fff, 0x7c00);
        let indef = self.uc(0xfe00);
        let mut h = self.sel(u, generated, indef, h);
        let mul_inv = if n == 3 {
            let (m, z, inf) = (self.uc(0x7fff), self.uc(0), self.uc(0x7c00));
            let mag: Vec<u32> = ins[..2].iter().map(|&x| self.uop(op::BITWISE_AND, x, m)).collect();
            let (az, bz) = (self.icmp(op::I_EQUAL, mag[0], z), self.icmp(op::I_EQUAL, mag[1], z));
            let (ai, bi) = (self.icmp(op::I_EQUAL, mag[0], inf), self.icmp(op::I_EQUAL, mag[1], inf));
            let (x, y) = (self.band(az, bi), self.band(ai, bz));
            Some(self.bor(x, y))
        } else {
            None
        };
        for i in (0..n).rev() {
            let nan = self.is_nan_bits(ins[i], 0x7fff, 0x7c00);
            let nan = match mul_inv {
                Some(inv) if i == 2 => {
                    let keep = self.bnot(inv);
                    self.band(nan, keep)
                }
                _ => nan,
            };
            let v = pass(self, ins[i]);
            // `a - b` is `a + (-b)` on silicon: a NaN subtrahend propagates with its sign flipped.
            let v = if fop == FpOp::Sub && i == 1 {
                let s = self.uc(0x8000);
                self.uop(op::BITWISE_XOR, v, s)
            } else {
                v
            };
            h = self.sel(u, nan, v, h);
        }
        h
    }

    /// Output flush, OMOD, flush again and clamp on f16 bits, in the f32 order ([`Self::post_native`]).
    pub(in crate::v2::emit_spirv) fn post16(&mut self, h: u32, site: FpSite) -> R<u32> {
        let (u, f) = (self.s.u32(), self.s.f32());
        let mut h = if site.flush_out { self.ftz16(h) } else { h };
        if site.scale != Scale::One {
            let k = self.s.fc(match site.scale {
                Scale::Two => 2.0,
                Scale::Four => 4.0,
                _ => 0.5,
            });
            let x = self.call(HelperKey::H2F, &[h])?;
            let y = self.bin(op::F_MUL, f, x, k);
            let s = self.call(HelperKey::F2H { rtz: false }, &[y])?;
            let nan = self.is_nan_bits(h, 0x7fff, 0x7c00);
            let s = self.sel(u, nan, h, s);
            h = self.omod_unsign_zero(h, s, 0x8000);
        }
        if site.flush_out {
            h = self.ftz16(h);
        }
        if site.clamp {
            let x = self.call(HelperKey::H2F, &[h])?;
            let c = self.clamp01(x, f, site.dx10);
            h = self.call(HelperKey::F2H { rtz: false }, &[c])?;
        }
        Ok(h)
    }

    /// An f32 add or subtract the host must round exactly as written (`NoContraction`): drivers fold inexact `s - (s - a)` to `a`.
    fn exact_sum(&mut self, opcode: u16, a: u32, b: u32) -> u32 {
        let f = self.s.f32();
        let id = self.bin(opcode, f, a, b);
        self.f.no_contraction.push(id);
        id
    }

    /// `v_fma_f16` over f32-widened halves: the product is exact in f32 and the sum rounds to odd, so one RNE narrowing is the single-rounded f16 FMA (hosts may double-round a native f16 `Fma`).
    pub(in crate::v2::emit_spirv) fn fma16_odd(&mut self, a: u32, b: u32, c: u32) -> u32 {
        let f = self.s.f32();
        let prod = self.bin(op::F_MUL, f, a, b);
        let s = self.exact_sum(op::F_ADD, prod, c);
        let e = self.two_sum_err(s, prod, c);
        self.round_to_odd(s, e)
    }

    /// The exact error of `s = RN(a + b)` (TwoSum); exact for every finite pair under gradual underflow.
    fn two_sum_err(&mut self, s: u32, a: u32, b: u32) -> u32 {
        let bb = self.exact_sum(op::F_SUB, s, a);
        let ab = self.exact_sum(op::F_SUB, s, bb);
        let ea = self.exact_sum(op::F_SUB, a, ab);
        let eb = self.exact_sum(op::F_SUB, b, bb);
        self.exact_sum(op::F_ADD, ea, eb)
    }

    /// `s` rounded to odd given the sign of the exact remainder `e`: an inexact even `s` steps one ulp toward `e`.
    fn round_to_odd(&mut self, s: u32, e: u32) -> u32 {
        let (f, u, bt) = (self.s.f32(), self.s.u32(), self.s.bool());
        let bits = self.bitcast(u, s);
        let (one, zero) = (self.uc(1), self.uc(0));
        let lsb = self.uop(op::BITWISE_AND, bits, one);
        let even = self.icmp(op::I_EQUAL, lsb, zero);
        let z = self.s.fc(0.0);
        let inexact = self.bin(op::F_ORD_NOT_EQUAL, bt, e, z);
        let need = self.band(even, inexact);
        let epos = self.bin(op::F_ORD_GREATER_THAN, bt, e, z);
        let spos = self.bin(op::F_ORD_GREATER_THAN, bt, s, z);
        let away = self.o(op::LOGICAL_EQUAL, bt, &[epos, spos]);
        let up = self.uop(op::I_ADD, bits, one);
        let dn = self.uop(op::I_SUB, bits, one);
        let adj = self.sel(u, away, up, dn);
        let r = self.sel(u, need, adj, bits);
        self.bitcast(f, r)
    }

    /// f16 bits (high half zero) widened exactly to f32, flushed first when asked.
    fn half_to_f32(&mut self, h: u32, flush: bool) -> R<u32> {
        let h = if flush { self.ftz16(h) } else { h };
        self.call(HelperKey::H2F, &[h])
    }

    /// The low (or high) f16 of register word `w` widened bitwise to f32 so NVVM cannot fold `fpext(fptrunc(x)) -> x`.
    fn half_word_to_f32(&mut self, w: u32, hi: bool, flush: bool) -> R<u32> {
        let h = if hi {
            let k = self.uc(16);
            self.uop(op::SHIFT_RIGHT_LOGICAL, w, k)
        } else {
            w
        };
        let m = self.uc(0xffff);
        let h = self.uop(op::BITWISE_AND, h, m);
        self.half_to_f32(h, flush)
    }

    /// The three `v_fma_mix*` sources of register words `p` widened exactly to f32; F32 sources take the site's input flush.
    pub(in crate::v2::emit_spirv) fn fma_mix_inputs(&mut self, sel: MixSel, site: FpSite, p: &[u32]) -> R<[u32; 3]> {
        let f = self.s.f32();
        let mut x = [0; 3];
        for (i, &w) in p.iter().enumerate().take(3) {
            x[i] = match sel.src[i] {
                MixSrc::F32 => {
                    let b = if site.flush_in { self.ftz_bits(w) } else { w };
                    self.bitcast(f, b)
                }
                MixSrc::Lo16 | MixSrc::Hi16 => self.half_word_to_f32(w, sel.src[i] == MixSrc::Hi16, sel.flush_half)?,
            };
        }
        Ok(x)
    }

    /// `v_fma_mix*` in native f32: one host FMA for an f32 result; an f16 result rounds once from the f32 FMA rounded to odd.
    pub(super) fn fma_mix(&mut self, sel: MixSel, site: FpSite, p: &[u32]) -> R<u32> {
        let (f, u) = (self.s.f32(), self.s.u32());
        let x = self.fma_mix_inputs(sel, site, p)?;
        let r = if sel.dst == MixDst::F32 { self.g(glsl::FMA, f, &x) } else { self.fma_odd32(x[0], x[1], x[2]) };
        let rb = self.bitcast(u, r);
        // A generated NaN is GFX1036's negative default; otherwise the first NaN operand wins, quieted, whatever the host propagates.
        let generated = self.is_nan_bits(rb, 0x7fff_ffff, EXP);
        let indef = self.uc(LEGACY_DEFAULT_NAN);
        let mut rb = self.sel(u, generated, indef, rb);
        for &v in x.iter().rev() {
            let vb = self.bitcast(u, v);
            let nan = self.is_nan_bits(vb, 0x7fff_ffff, EXP);
            let q = self.quiet32(vb);
            rb = self.sel(u, nan, q, rb);
        }
        if sel.dst == MixDst::F32 {
            return self.post_native(rb, site);
        }
        let r = self.bitcast(f, rb);
        let h = self.call(HelperKey::F2H { rtz: false }, &[r])?;
        self.post16(h, site)
    }

    /// `a * b + c` rounded to odd in f32 (exact pre-rounding for f16), by ErrFma; a product below 2^-60 only decides the sticky bit.
    pub(super) fn fma_odd32(&mut self, a: u32, b: u32, c: u32) -> u32 {
        let (f, bt) = (self.s.f32(), self.s.bool());
        let z = self.s.fc(0.0);
        let u1 = self.bin(op::F_MUL, f, a, b);
        let r1 = self.g(glsl::FMA, f, &[a, b, c]);
        let nu1 = self.o(op::F_NEGATE, f, &[u1]);
        let u2 = self.g(glsl::FMA, f, &[a, b, nu1]);
        let alpha1 = self.exact_sum(op::F_ADD, c, u2);
        let z1 = self.two_sum_err(alpha1, c, u2);
        let beta1 = self.exact_sum(op::F_ADD, u1, alpha1);
        let beta2 = self.two_sum_err(beta1, u1, alpha1);
        let d = self.exact_sum(op::F_SUB, beta1, r1);
        let gamma = self.exact_sum(op::F_ADD, d, beta2);
        let rem = self.exact_sum(op::F_ADD, gamma, z1);
        let mag = self.g(glsl::F_ABS, f, &[u1]);
        let tiny = self.s.fc(f32::from_bits((127 - 60) << 23));
        let small = self.bin(op::F_ORD_LESS_THAN, bt, mag, tiny);
        let (az, bz) = (self.bin(op::F_ORD_EQUAL, bt, a, z), self.bin(op::F_ORD_EQUAL, bt, b, z));
        let ab_zero = self.bor(az, bz);
        let u = self.s.u32();
        let ub = self.bitcast(u, u1);
        let sm = self.uc(SIGN);
        let sign = self.uop(op::BITWISE_AND, ub, sm);
        let tb = self.uc((127 - 60) << 23);
        let proxy = self.uop(op::BITWISE_OR, sign, tb);
        let proxy = self.bitcast(f, proxy);
        let proxy = self.sel(f, ab_zero, u1, proxy);
        let ps = self.exact_sum(op::F_ADD, proxy, c);
        let pe = self.two_sum_err(ps, proxy, c);
        let cmag = self.g(glsl::F_ABS, f, &[c]);
        let floor = self.s.fc(f32::from_bits((127 - 58) << 23));
        let big_c = self.bin(op::F_ORD_GREATER_THAN_EQUAL, bt, cmag, floor);
        let proxied = self.band(small, big_c);
        let s = self.sel(f, proxied, ps, r1);
        let e = self.sel(f, small, z, rem);
        let e = self.sel(f, proxied, pe, e);
        self.round_to_odd(s, e)
    }

    /// `a.lo * b.lo + a.hi * b.hi + acc` rounded once in f32: the products are exact, the two sums carry TwoSum errors whose sum is rounded to odd.
    pub(super) fn dot2_body(&mut self, site: FpSite, flush_half: bool, p: &[u32]) -> R<u32> {
        let (f, u, bt) = (self.s.f32(), self.s.u32(), self.s.bool());
        let mut h = Vec::new();
        for &x in &p[..4] {
            h.push(self.half_to_f32(x, flush_half)?);
        }
        let acc = if site.flush_in { self.ftz_bits(p[4]) } else { p[4] };
        let acc = self.bitcast(f, acc);
        let p0 = self.bin(op::F_MUL, f, h[0], h[2]);
        let p1 = self.bin(op::F_MUL, f, h[1], h[3]);
        let s = self.exact_sum(op::F_ADD, p0, p1);
        let e1 = self.two_sum_err(s, p0, p1);
        let t = self.exact_sum(op::F_ADD, s, acc);
        let e2 = self.two_sum_err(t, s, acc);
        let v = self.exact_sum(op::F_ADD, e1, e2);
        let ev = self.two_sum_err(v, e1, e2);
        let vo = self.round_to_odd(v, ev);
        let r = self.exact_sum(op::F_ADD, t, vo);
        // An exact sum keeps `t` and its signed zero; a non-finite `t` leaves NaN error terms.
        let z = self.s.fc(0.0);
        let exact = self.bin(op::F_ORD_EQUAL, bt, vo, z);
        let inf = self.o(op::IS_INF, bt, &[t]);
        let nan = self.o(op::IS_NAN, bt, &[t]);
        let special = self.bor(inf, nan);
        let keep = self.bor(exact, special);
        let r = self.sel(f, keep, t, r);
        let rb = self.bitcast(u, r);
        self.post_native(rb, site)
    }

    fn byte(&mut self, x: u32, i: u32) -> u32 {
        let (sh, m) = (self.uc(8 * i), self.uc(0xff));
        let b = self.uop(op::SHIFT_RIGHT_LOGICAL, x, sh);
        self.uop(op::BITWISE_AND, b, m)
    }

    pub(super) fn int_helper(&mut self, iop: IntOp, p: &[u32]) -> R<u32> {
        let u = self.s.u32();
        let (zero, ff) = (self.uc(0), self.uc(0xff));
        Ok(match iop {
            IntOp::Perm => {
                let mut acc = zero;
                for i in 0..4 {
                    let s = self.byte(p[2], i);
                    let k4 = self.uc(4);
                    let k3 = self.uc(3);
                    let k8 = self.uc(8);
                    let hi_word = self.icmp(op::U_GREATER_THAN_EQUAL, s, k4);
                    let word = self.sel(u, hi_word, p[0], p[1]);
                    let bi = self.uop(op::BITWISE_AND, s, k3);
                    let sh = self.uop(op::I_MUL, bi, k8);
                    let v = self.uop(op::SHIFT_RIGHT_LOGICAL, word, sh);
                    let v = self.uop(op::BITWISE_AND, v, ff);
                    let mut r = v;
                    for (code, src, bit) in [(8u32, 1usize, 15u32), (9, 1, 31), (10, 0, 15), (11, 0, 31)] {
                        let kc = self.uc(code);
                        let is = self.icmp(op::I_EQUAL, s, kc);
                        let kb = self.uc(bit);
                        let one = self.uc(1);
                        let t = self.uop(op::SHIFT_RIGHT_LOGICAL, p[src], kb);
                        let t = self.uop(op::BITWISE_AND, t, one);
                        let set = self.icmp(op::I_NOT_EQUAL, t, zero);
                        let rep = self.sel(u, set, ff, zero);
                        r = self.sel(u, is, rep, r);
                    }
                    let k12 = self.uc(12);
                    let k13 = self.uc(13);
                    let is12 = self.icmp(op::I_EQUAL, s, k12);
                    r = self.sel(u, is12, zero, r);
                    let ge13 = self.icmp(op::U_GREATER_THAN_EQUAL, s, k13);
                    r = self.sel(u, ge13, ff, r);
                    let sh = self.uc(8 * i);
                    let r = self.uop(op::SHIFT_LEFT_LOGICAL, r, sh);
                    acc = self.uop(op::BITWISE_OR, acc, r);
                }
                acc
            }
            IntOp::Sad { bits } => {
                let n = 32 / u32::from(bits.max(8));
                let w = u32::from(bits.max(8));
                let mask = self.uc(if w == 32 { u32::MAX } else { (1 << w) - 1 });
                let mut acc = p[2];
                for i in 0..n {
                    let sh = self.uc(w * i);
                    let a = self.uop(op::SHIFT_RIGHT_LOGICAL, p[0], sh);
                    let a = self.uop(op::BITWISE_AND, a, mask);
                    let b = self.uop(op::SHIFT_RIGHT_LOGICAL, p[1], sh);
                    let b = self.uop(op::BITWISE_AND, b, mask);
                    let gt = self.icmp(op::U_GREATER_THAN, a, b);
                    let d1 = self.uop(op::I_SUB, a, b);
                    let d2 = self.uop(op::I_SUB, b, a);
                    let dd = self.sel(u, gt, d1, d2);
                    acc = self.uop(op::I_ADD, acc, dd);
                }
                acc
            }
            IntOp::Lerp => {
                let mut acc = zero;
                for i in 0..4 {
                    let (a, b, c) = (self.byte(p[0], i), self.byte(p[1], i), self.byte(p[2], i));
                    let one = self.uc(1);
                    let r = self.uop(op::I_ADD, a, b);
                    let cb = self.uop(op::BITWISE_AND, c, one);
                    let r = self.uop(op::I_ADD, r, cb);
                    let r = self.uop(op::SHIFT_RIGHT_LOGICAL, r, one);
                    let sh = self.uc(8 * i);
                    let r = self.uop(op::SHIFT_LEFT_LOGICAL, r, sh);
                    acc = self.uop(op::BITWISE_OR, acc, r);
                }
                acc
            }
            IntOp::Dot {
                elem_bits,
                signed,
                clamp,
            } => {
                if clamp {
                    return Err(no("clamped integer dot product"));
                }
                let w = u32::from(elem_bits);
                let mask = self.uc((1u32 << w) - 1);
                let mut acc = p[2];
                for i in 0..32 / w {
                    let sh = self.uc(w * i);
                    let a = self.uop(op::SHIFT_RIGHT_LOGICAL, p[0], sh);
                    let a = self.uop(op::BITWISE_AND, a, mask);
                    let b = self.uop(op::SHIFT_RIGHT_LOGICAL, p[1], sh);
                    let b = self.uop(op::BITWISE_AND, b, mask);
                    let (a, b) = if signed {
                        (self.sext(a, w), self.sext(b, w))
                    } else {
                        (a, b)
                    };
                    let m = self.uop(op::I_MUL, a, b);
                    acc = self.uop(op::I_ADD, acc, m);
                }
                acc
            }
            _ => return Err(no("integer helper")),
        })
    }

    pub(super) fn pack(&mut self, c: CvtOp, p: &[u32]) -> R<u32> {
        let (u, f, bt) = (self.s.u32(), self.s.f32(), self.s.bool());
        let k16 = self.uc(16);
        let pack = |c: &mut Self, lo: u32, hi: u32| {
            let m = c.uc(0xffff);
            let lo = c.uop(op::BITWISE_AND, lo, m);
            let hi = c.uop(op::BITWISE_AND, hi, m);
            let hi = c.uop(op::SHIFT_LEFT_LOGICAL, hi, k16);
            c.uop(op::BITWISE_OR, lo, hi)
        };
        Ok(match c {
            CvtOp::PackRtz => {
                let a = self.call(HelperKey::F2H { rtz: true }, &[p[0]])?;
                let b = self.call(HelperKey::F2H { rtz: true }, &[p[1]])?;
                pack(self, a, b)
            }
            CvtOp::PackNorm { signed } => {
                let mut v = Vec::new();
                for &x in &p[..2] {
                    let (lo, hi, scale) = if signed {
                        (self.s.fc(-1.0), self.s.fc(1.0), self.s.fc(32767.0))
                    } else {
                        (self.s.fc(0.0), self.s.fc(1.0), self.s.fc(65535.0))
                    };
                    let a = self.g(glsl::N_MAX, f, &[x, lo]);
                    let a = self.g(glsl::N_MIN, f, &[a, hi]);
                    let s = self.bin(op::F_MUL, f, a, scale);
                    let r = self.g(glsl::ROUND_EVEN, f, &[s]);
                    let i = self.s.i32();
                    let r = self.o(op::CONVERT_F_TO_S, i, &[r]);
                    let r = self.bitcast(u, r);
                    let nan = self.o(op::IS_NAN, bt, &[x]);
                    let zero = self.uc(0);
                    v.push(self.sel(u, nan, zero, r));
                }
                pack(self, v[0], v[1])
            }
            CvtOp::PackInt { signed } => {
                let mut v = Vec::new();
                for &x in &p[..2] {
                    let r = if signed {
                        let i = self.s.i32();
                        let xi = self.bitcast(i, x);
                        let (lo, hi) = (self.s.ic(-32768), self.s.ic(32767));
                        let a = self.g(glsl::S_MAX, i, &[xi, lo]);
                        let a = self.g(glsl::S_MIN, i, &[a, hi]);
                        self.bitcast(u, a)
                    } else {
                        let hi = self.uc(0xffff);
                        self.g(glsl::U_MIN, u, &[x, hi])
                    };
                    v.push(r);
                }
                pack(self, v[0], v[1])
            }
            CvtOp::PackU8 => {
                let (lo, hi) = (self.s.fc(0.0), self.s.fc(255.0));
                let r = self.g(glsl::ROUND_EVEN, f, &[p[0]]);
                let a = self.g(glsl::N_MAX, f, &[r, lo]);
                let a = self.g(glsl::N_MIN, f, &[a, hi]);
                let v = self.o(op::CONVERT_F_TO_U, u, &[a]);
                let nan = self.o(op::IS_NAN, bt, &[p[0]]);
                let zero = self.uc(0);
                let v = self.sel(u, nan, zero, v);
                let (k3, k8, ff) = (self.uc(3), self.uc(8), self.uc(0xff));
                let b = self.uop(op::BITWISE_AND, p[1], k3);
                let sh = self.uop(op::I_MUL, b, k8);
                let m = self.uop(op::SHIFT_LEFT_LOGICAL, ff, sh);
                let nm = self.o(op::NOT, u, &[m]);
                let keep = self.uop(op::BITWISE_AND, p[2], nm);
                let v = self.uop(op::SHIFT_LEFT_LOGICAL, v, sh);
                self.uop(op::BITWISE_OR, keep, v)
            }
            _ => return Err(no("pack conversion")),
        })
    }

    /// GFX1036 `v_cube*_f32` on bits: faces from guest-flushed magnitudes, sc/tc unflushed sources, ma = `fma(major, 2, +0)`.
    pub(super) fn cube(&mut self, fop: FpOp, flush: bool, p: &[u32]) -> R<u32> {
        let u = self.s.u32();
        let (abs_m, sign, exp, zero) = (self.uc(0x7fff_ffff), self.uc(SIGN), self.uc(EXP), self.uc(0));
        let fl: Vec<u32> = p.iter().map(|&b| if flush { self.ftz_bits(b) } else { b }).collect();
        let mag: Vec<u32> = fl.iter().map(|&b| self.uop(op::BITWISE_AND, b, abs_m)).collect();
        let nan: Vec<u32> = mag.iter().map(|&m| self.icmp(op::U_GREATER_THAN, m, exp)).collect();
        let ge = |c: &mut Self, i: usize, j: usize| {
            let g = c.icmp(op::U_GREATER_THAN_EQUAL, mag[i], mag[j]);
            let any = c.bor(nan[i], nan[j]);
            let ordered = c.bnot(any);
            c.band(g, ordered)
        };
        let (zx, zy, ymaj) = (ge(self, 2, 0), ge(self, 2, 1), ge(self, 1, 0));
        let zmaj = self.band(zx, zy);
        let neg: Vec<u32> = (0..3)
            .map(|i| {
                let s = self.uop(op::BITWISE_AND, fl[i], sign);
                let s = self.icmp(op::I_NOT_EQUAL, s, zero);
                let nz = self.icmp(op::I_NOT_EQUAL, mag[i], zero);
                let ordered = self.bnot(nan[i]);
                let t = self.band(s, nz);
                self.band(t, ordered)
            })
            .collect();
        let flip: Vec<u32> = p.iter().map(|&b| self.uop(op::BITWISE_XOR, b, sign)).collect();
        let pick = |c: &mut Self, zv: u32, yv: u32, xv: u32| {
            let r = c.sel(u, ymaj, yv, xv);
            c.sel(u, zmaj, zv, r)
        };
        Ok(match fop {
            FpOp::CubeId => {
                let [k0, k1, k2, k3, k4, k5] = [0.0f32, 1.0, 2.0, 3.0, 4.0, 5.0].map(|v| self.uc(v.to_bits()));
                let zid = self.sel(u, neg[2], k5, k4);
                let yid = self.sel(u, neg[1], k3, k2);
                let xid = self.sel(u, neg[0], k1, k0);
                pick(self, zid, yid, xid)
            }
            FpOp::CubeMa => {
                let m = pick(self, fl[2], fl[1], fl[0]);
                let e = self.uop(op::BITWISE_AND, m, exp);
                let mm = self.uop(op::BITWISE_AND, m, abs_m);
                let s = self.uop(op::BITWISE_AND, m, sign);
                let (one_e, top) = (self.uc(1 << 23), self.uc(254 << 23));
                let one = self.uc(1);
                let den = self.icmp(op::I_EQUAL, e, zero);
                let sh = self.uop(op::SHIFT_LEFT_LOGICAL, mm, one);
                let den_r = self.uop(op::BITWISE_OR, s, sh);
                let norm_r = self.uop(op::I_ADD, m, one_e);
                let inf = self.uop(op::BITWISE_OR, s, exp);
                let ovf = self.icmp(op::I_EQUAL, e, top);
                let special = self.icmp(op::I_EQUAL, e, exp);
                let r = self.sel(u, den, den_r, norm_r);
                let r = self.sel(u, ovf, inf, r);
                let r = self.sel(u, special, m, r);
                let is_zero = self.icmp(op::I_EQUAL, mm, zero);
                self.sel(u, is_zero, zero, r)
            }
            FpOp::CubeSc => {
                let zs = self.sel(u, neg[2], flip[0], p[0]);
                let xs = self.sel(u, neg[0], p[2], flip[2]);
                pick(self, zs, p[0], xs)
            }
            FpOp::CubeTc => {
                let ys = self.sel(u, neg[1], flip[2], p[2]);
                pick(self, flip[1], ys, flip[1])
            }
            _ => return Err(no("not a cube op")),
        })
    }
}
