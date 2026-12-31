use super::super::super::ir::{Scale, Ty};
use super::super::types::{glsl, op};
use super::super::{Ctx, R};
use super::{
    EXP, F16_MIN_NORMAL_F32_EXP, FpSite, GLSL_N_CLAMP, GLSL_S_CLAMP, LEGACY_DEFAULT_NAN,
    OP_BIT_FIELD_U_EXTRACT, QUIET, SIGN,
};

impl Ctx<'_> {
    /// Flush an f32 denormal to signed zero on its bits.
    pub fn ftz_bits(&mut self, b: u32) -> u32 {
        let u = self.s.u32();
        let (e, s, zero) = (self.uc(EXP), self.uc(SIGN), self.uc(0));
        let exp = self.uop(op::BITWISE_AND, b, e);
        let den = self.icmp(op::I_EQUAL, exp, zero);
        let sign = self.uop(op::BITWISE_AND, b, s);
        self.sel(u, den, sign, b)
    }

    /// `a / den` rounded once, for every integer of the format: `1 / den` in two parts, of which the lower one adds what rounding took from the upper. No intermediate is a denormal, so no float control changes a bit.
    pub(super) fn norm_to_f32(&mut self, a: u32, den: u16, signed: bool) -> u32 {
        let f = self.s.f32();
        let a = if signed {
            let i = self.s.i32();
            let a = self.bitcast(i, a);
            self.o(op::CONVERT_S_TO_F, f, &[a])
        } else {
            self.o(op::CONVERT_U_TO_F, f, &[a])
        };
        let exact = 1.0 / f64::from(den);
        let upper = exact as f32;
        let lower = (exact - f64::from(upper)) as f32;
        let (upper, lower) = (self.s.fc(upper), self.s.fc(lower));
        let rest = self.bin(op::F_MUL, f, a, lower);
        self.f.mark_no_contraction(rest);
        self.g(glsl::FMA, f, &[a, upper, rest])
    }

    pub(super) fn is_nan_bits(&mut self, b: u32, abs_mask: u32, inf: u32) -> u32 {
        let (m, i) = (self.uc(abs_mask), self.uc(inf));
        let a = self.uop(op::BITWISE_AND, b, m);
        self.icmp(op::U_GREATER_THAN, a, i)
    }

    /// f64 to f32 bits, round to nearest even or to odd; NaNs are quieted with their payload.
    pub(super) fn f64_to_f32(&mut self, x: u32, odd: bool) -> R<u32> {
        let (u, d, u2) = (self.s.u32(), self.s.f64(), self.s.uvec(2));
        let v = self.bitcast(u2, x);
        let lo = self.o(op::COMPOSITE_EXTRACT, u, &[v, 0]);
        let hi = self.o(op::COMPOSITE_EXTRACT, u, &[v, 1]);
        let (s_m, k20, x7ff, m20, k3, k29, zero, one) = (
            self.uc(SIGN),
            self.uc(20),
            self.uc(0x7ff),
            self.uc(0x000f_ffff),
            self.uc(3),
            self.uc(29),
            self.uc(0),
            self.uc(1),
        );
        let sign = self.uop(op::BITWISE_AND, hi, s_m);
        let e = self.uop(op::SHIFT_RIGHT_LOGICAL, hi, k20);
        let e = self.uop(op::BITWISE_AND, e, x7ff);
        let mh = self.uop(op::BITWISE_AND, hi, m20);
        let top = self.uop(op::SHIFT_LEFT_LOGICAL, mh, k3);
        let low3 = self.uop(op::SHIFT_RIGHT_LOGICAL, lo, k29);
        let m23 = self.uop(op::BITWISE_OR, top, low3);
        let rem_m = self.uc(0x1fff_ffff);
        let rem = self.uop(op::BITWISE_AND, lo, rem_m);
        let (k896, k23, half) = (self.uc(896), self.uc(23), self.uc(0x1000_0000));
        let eb = self.uop(op::I_SUB, e, k896);
        let eb = self.uop(op::SHIFT_LEFT_LOGICAL, eb, k23);
        let base = self.uop(op::BITWISE_OR, sign, eb);
        let base = self.uop(op::BITWISE_OR, base, m23);
        let up = if odd {
            let inexact = self.icmp(op::I_NOT_EQUAL, rem, zero);
            let lsb = self.uop(op::BITWISE_AND, m23, one);
            let even = self.icmp(op::I_EQUAL, lsb, zero);
            let need = self.band(inexact, even);
            self.sel(u, need, one, zero)
        } else {
            let gt = self.icmp(op::U_GREATER_THAN, rem, half);
            let tie = self.icmp(op::I_EQUAL, rem, half);
            let lsb = self.uop(op::BITWISE_AND, m23, one);
            let oddl = self.icmp(op::I_NOT_EQUAL, lsb, zero);
            let tie_up = self.band(tie, oddl);
            let r = self.bor(gt, tie_up);
            self.sel(u, r, one, zero)
        };
        let normal = self.uop(op::I_ADD, base, up);
        let k1151 = self.uc(1151);
        let big = self.icmp(op::U_GREATER_THAN_EQUAL, e, k1151);
        let inf = {
            let i = self.uc(if odd { 0x7f7f_ffff } else { 0x7f80_0000 });
            self.uop(op::BITWISE_OR, sign, i)
        };
        let finite = self.sel(u, big, inf, normal);
        let a = self.g(glsl::F_ABS, d, &[x]);
        let scale = self.s.dc(f64::from_bits((1023u64 + 149) << 52));
        let y = self.bin(op::F_MUL, d, a, scale);
        let mant = if odd {
            let t = self.g(glsl::TRUNC, d, &[y]);
            let ti = self.o(op::CONVERT_F_TO_U, u, &[t]);
            let bt = self.s.bool();
            let exact = self.bin(op::F_ORD_EQUAL, bt, t, y);
            let sticky = self.sel(u, exact, zero, one);
            self.uop(op::BITWISE_OR, ti, sticky)
        } else {
            let r = self.g(glsl::ROUND_EVEN, d, &[y]);
            self.o(op::CONVERT_F_TO_U, u, &[r])
        };
        let denorm = self.uop(op::BITWISE_OR, sign, mant);
        let k897 = self.uc(897);
        let small = self.icmp(op::U_LESS_THAN, e, k897);
        let finite = self.sel(u, small, denorm, finite);
        let nan_m = self.uop(op::BITWISE_OR, mh, lo);
        let is_nan = self.icmp(op::I_NOT_EQUAL, nan_m, zero);
        let (q, infb) = (self.uc(EXP | QUIET), self.uc(EXP));
        let qn = self.uop(op::BITWISE_OR, m23, q);
        let payload = self.sel(u, is_nan, qn, infb);
        let special = self.uop(op::BITWISE_OR, sign, payload);
        let is_special = self.icmp(op::I_EQUAL, e, x7ff);
        Ok(self.sel(u, is_special, special, finite))
    }

    pub(super) fn h2f(&mut self, h: u32) -> R<u32> {
        Ok(self.h2f_bits(h))
    }

    /// Bitwise binary16 (low half of `h`; the high half is ignored) to f32: signs, infinities and NaN payloads kept exactly.
    pub(super) fn h2f_bits(&mut self, h: u32) -> u32 {
        let (u, f) = (self.s.u32(), self.s.f32());
        let (k8000, k16, k10, k1f, k3ff, k112, k23, k13, zero, inf) = (
            self.uc(0x8000),
            self.uc(16),
            self.uc(10),
            self.uc(0x1f),
            self.uc(0x3ff),
            self.uc(112),
            self.uc(23),
            self.uc(13),
            self.uc(0),
            self.uc(0xff),
        );
        let sign = self.uop(op::BITWISE_AND, h, k8000);
        let sign = self.uop(op::SHIFT_LEFT_LOGICAL, sign, k16);
        let e = self.uop(op::SHIFT_RIGHT_LOGICAL, h, k10);
        let e = self.uop(op::BITWISE_AND, e, k1f);
        let m = self.uop(op::BITWISE_AND, h, k3ff);
        let special = self.icmp(op::I_EQUAL, e, k1f);
        let eb = self.uop(op::I_ADD, e, k112);
        let eb = self.sel(u, special, inf, eb);
        let eb = self.uop(op::SHIFT_LEFT_LOGICAL, eb, k23);
        let mb = self.uop(op::SHIFT_LEFT_LOGICAL, m, k13);
        let n = self.uop(op::BITWISE_OR, sign, eb);
        let n = self.uop(op::BITWISE_OR, n, mb);
        let mf = self.o(op::CONVERT_U_TO_F, f, &[m]);
        let scale = self.s.fc(f32::from_bits((127 - 24) << 23));
        let den = self.bin(op::F_MUL, f, mf, scale);
        let db = self.bitcast(u, den);
        let db = self.uop(op::BITWISE_OR, db, sign);
        let small = self.icmp(op::I_EQUAL, e, zero);
        let r = self.sel(u, small, db, n);
        self.bitcast(f, r)
    }

    /// `(f32 bits) -> f16 bits`; f32 exponents below [`F16_MIN_NORMAL_F32_EXP`] land in the f16 subnormal range.
    pub(super) fn f2h(&mut self, x: u32, rtz: bool) -> R<u32> {
        if rtz {
            return self.f2h_rtz(x);
        }
        let (u, f) = (self.s.u32(), self.s.f32());
        let b = self.bitcast(u, x);
        let (k16, k8000, k23, ff, m23, k13, zero, one) = (
            self.uc(16),
            self.uc(0x8000),
            self.uc(23),
            self.uc(0xff),
            self.uc(0x007f_ffff),
            self.uc(13),
            self.uc(0),
            self.uc(1),
        );
        let sign = self.uop(op::SHIFT_RIGHT_LOGICAL, b, k16);
        let sign = self.uop(op::BITWISE_AND, sign, k8000);
        let e = self.uop(op::SHIFT_RIGHT_LOGICAL, b, k23);
        let e = self.uop(op::BITWISE_AND, e, ff);
        let m = self.uop(op::BITWISE_AND, b, m23);
        let (k112, k10, rem_m, half) = (self.uc(112), self.uc(10), self.uc(0x1fff), self.uc(0x1000));
        let mant = self.uop(op::SHIFT_RIGHT_LOGICAL, m, k13);
        let rem = self.uop(op::BITWISE_AND, m, rem_m);
        let eb = self.uop(op::I_SUB, e, k112);
        let eb = self.uop(op::SHIFT_LEFT_LOGICAL, eb, k10);
        let base = self.uop(op::BITWISE_OR, sign, eb);
        let base = self.uop(op::BITWISE_OR, base, mant);
        let gt = self.icmp(op::U_GREATER_THAN, rem, half);
        let tie = self.icmp(op::I_EQUAL, rem, half);
        let lsb = self.uop(op::BITWISE_AND, mant, one);
        let oddl = self.icmp(op::I_NOT_EQUAL, lsb, zero);
        let t = self.band(tie, oddl);
        let r = self.bor(gt, t);
        let upv = self.sel(u, r, one, zero);
        let normal = self.uop(op::I_ADD, base, upv);
        let k143 = self.uc(143);
        let big = self.icmp(op::U_GREATER_THAN_EQUAL, e, k143);
        let inf = self.uc(0x7c00);
        let inf = self.uop(op::BITWISE_OR, sign, inf);
        let finite = self.sel(u, big, inf, normal);
        let a = self.g(glsl::F_ABS, f, &[x]);
        let scale = self.s.fc(16_777_216.0);
        let y = self.bin(op::F_MUL, f, a, scale);
        let r = self.g(glsl::ROUND_EVEN, f, &[y]);
        let dm = self.o(op::CONVERT_F_TO_U, u, &[r]);
        let denorm = self.uop(op::BITWISE_OR, sign, dm);
        let k113 = self.uc(F16_MIN_NORMAL_F32_EXP);
        let small = self.icmp(op::U_LESS_THAN, e, k113);
        let finite = self.sel(u, small, denorm, finite);
        let (k255, k7c00, q) = (self.uc(255), self.uc(0x7c00), self.uc(0x7e00));
        let nan = self.icmp(op::I_NOT_EQUAL, m, zero);
        let payload = self.uop(op::BITWISE_OR, mant, q);
        let special = self.sel(u, nan, payload, k7c00);
        let special = self.uop(op::BITWISE_OR, sign, special);
        let is_special = self.icmp(op::I_EQUAL, e, k255);
        Ok(self.sel(u, is_special, special, finite))
    }

    /// Round-toward-zero `f32 -> f16` bits (GFX10 D16 return): one-way pre-truncated `OpFConvert` under `NvObservation` + `Float16`, integer ALU otherwise.
    fn f2h_rtz(&mut self, x: u32) -> R<u32> {
        if self.relaxed() && self.native_half {
            return self.f2h_rtz_native(x);
        }
        let u = self.s.u32();
        let b = self.bitcast(u, x);
        let (abs_m, k16, k8000, k13, k23) =
            (self.uc(0x7fff_ffff), self.uc(16), self.uc(0x8000), self.uc(13), self.uc(23));
        let a = self.uop(op::BITWISE_AND, b, abs_m);
        let sign = self.uop(op::SHIFT_RIGHT_LOGICAL, b, k16);
        let sign = self.uop(op::BITWISE_AND, sign, k8000);
        let (rebias, max_finite) = (self.uc((F16_MIN_NORMAL_F32_EXP - 1) << 23), self.uc(0x7bff));
        let nrm = self.uop(op::I_SUB, a, rebias);
        let nrm = self.uop(op::SHIFT_RIGHT_LOGICAL, nrm, k13);
        let nrm = self.g(glsl::U_MIN, u, &[nrm, max_finite]);
        let (m23, implicit, k126, k31) = (self.uc(0x007f_ffff), self.uc(0x0080_0000), self.uc(126), self.uc(31));
        let sig = self.uop(op::BITWISE_AND, a, m23);
        let sig = self.uop(op::BITWISE_OR, sig, implicit);
        let e = self.uop(op::SHIFT_RIGHT_LOGICAL, a, k23);
        // `126 - e` wraps above the subnormal range; the clamp keeps the shift defined and zeroes f32 zeros and subnormals.
        let sh = self.uop(op::I_SUB, k126, e);
        let sh = self.g(glsl::U_MIN, u, &[sh, k31]);
        let sub = self.uop(op::SHIFT_RIGHT_LOGICAL, sig, sh);
        let min_normal = self.uc(F16_MIN_NORMAL_F32_EXP << 23);
        let small = self.icmp(op::U_LESS_THAN, a, min_normal);
        let fin = self.sel(u, small, sub, nrm);
        let (inf_bits, k7c00, q, k3ff) = (self.uc(0x7f80_0000), self.uc(0x7c00), self.uc(0x7e00), self.uc(0x3ff));
        let is_inf = self.icmp(op::I_EQUAL, a, inf_bits);
        let is_nan = self.icmp(op::U_GREATER_THAN, a, inf_bits);
        let mant = self.uop(op::SHIFT_RIGHT_LOGICAL, b, k13);
        let mant = self.uop(op::BITWISE_AND, mant, k3ff);
        let payload = self.uop(op::BITWISE_OR, mant, q);
        let r = self.sel(u, is_inf, k7c00, fin);
        let r = self.sel(u, is_nan, payload, r);
        Ok(self.uop(op::BITWISE_OR, r, sign))
    }

    /// Zero-round-trip RTZ `f32 -> f16` bits (`Float16` only, no `Int16`): masks discarded mantissa bits before one-way `OpFConvert`, immune to NV 620.85 round-trip folding.
    fn f2h_rtz_native(&mut self, x: u32) -> R<u32> {
        let (u, i, f, h) = (self.s.u32(), self.s.i32(), self.s.f32(), self.s.f16());
        let b = self.bitcast(u, x);
        let (k23, k8) = (self.uc(23), self.uc(8));
        let e = self.o(OP_BIT_FIELD_U_EXTRACT, u, &[b, k23, k8]);
        let ei = self.bitcast(i, e);
        let (k126, k13, k31) = (self.s.ic(126), self.s.ic(13), self.s.ic(31));
        let sh = self.bin(op::I_SUB, i, k126, ei);
        let sh = self.g(GLSL_S_CLAMP, i, &[sh, k13, k31]);
        let all1 = self.uc(u32::MAX);
        let mask = self.bin(op::SHIFT_LEFT_LOGICAL, u, all1, sh);
        let tb = self.uop(op::BITWISE_AND, b, mask);
        let tf = self.bitcast(f, tb);
        let (lo, hi) = (self.s.fc(-65504.0), self.s.fc(65504.0));
        let cf = self.g(GLSL_N_CLAMP, f, &[tf, lo, hi]);
        let k255 = self.uc(255);
        let sp = self.icmp(op::I_EQUAL, e, k255);
        let vf = self.sel(f, sp, x, cf);
        let half = self.o(op::F_CONVERT, h, &[vf]);
        self.bits32(half, Ty::F16)
    }

    /// One-hot class bit: sNaN 0, qNaN 1, -inf 2 … -0 5, +0 6 … +inf 9.
    pub(super) fn class(&mut self, b: u32, ebits: u32, mbits: u32) -> R<u32> {
        let u = self.s.u32();
        let width = 1 + ebits + mbits;
        let (emax, mmask, quiet) = ((1 << ebits) - 1, (1 << mbits) - 1, 1 << (mbits - 1));
        let (ks, km, ke, kq, zero, one) = (
            self.uc(width - 1),
            self.uc(mmask),
            self.uc(emax),
            self.uc(quiet),
            self.uc(0),
            self.uc(1),
        );
        let kmb = self.uc(mbits);
        let sign = self.uop(op::SHIFT_RIGHT_LOGICAL, b, ks);
        let sign = self.uop(op::BITWISE_AND, sign, one);
        let e = self.uop(op::SHIFT_RIGHT_LOGICAL, b, kmb);
        let e = self.uop(op::BITWISE_AND, e, ke);
        let m = self.uop(op::BITWISE_AND, b, km);
        let top = self.icmp(op::I_EQUAL, e, ke);
        let low = self.icmp(op::I_EQUAL, e, zero);
        let mz = self.icmp(op::I_EQUAL, m, zero);
        let (n2, n3, n4, n5) = (self.uc(2), self.uc(3), self.uc(4), self.uc(5));
        let n = self.sel(u, mz, n5, n4);
        let n = self.sel(u, low, n, n3);
        let n = self.sel(u, top, n2, n);
        let k11 = self.uc(11);
        let pos = self.uop(op::I_SUB, k11, n);
        let neg = self.icmp(op::I_NOT_EQUAL, sign, zero);
        let idx = self.sel(u, neg, n, pos);
        let qb = self.uop(op::BITWISE_AND, m, kq);
        let qn = self.icmp(op::I_NOT_EQUAL, qb, zero);
        let nan_idx = self.sel(u, qn, one, zero);
        let nmz = self.bnot(mz);
        let nan = self.band(top, nmz);
        let idx = self.sel(u, nan, nan_idx, idx);
        Ok(self.uop(op::SHIFT_LEFT_LOGICAL, one, idx))
    }

    /// Quiet an f32 NaN's bits, keeping sign and payload.
    pub(super) fn quiet32(&mut self, b: u32) -> u32 {
        let q = self.uc(QUIET);
        self.uop(op::BITWISE_OR, b, q)
    }

    /// Flush, OMOD, flush, clamp on host f32 result bits.
    pub(in crate::v2::emit_spirv) fn post_native(&mut self, rb: u32, site: FpSite) -> R<u32> {
        let (f, u, bt) = (self.s.f32(), self.s.u32(), self.s.bool());
        let rb = if site.flush_out { self.ftz_bits(rb) } else { rb };
        let rb = match site.scale {
            Scale::One => rb,
            s => {
                let k = self.s.fc(match s {
                    Scale::Two => 2.0,
                    Scale::Four => 4.0,
                    _ => 0.5,
                });
                let r = self.bitcast(f, rb);
                let nan = (!self.relaxed()).then(|| self.o(op::IS_NAN, bt, &[r]));
                let m = self.bin(op::F_MUL, f, r, k);
                let mb = self.bitcast(u, m);
                let mb = match nan {
                    Some(nan) => self.sel(u, nan, rb, mb),
                    None => mb,
                };
                self.omod_unsign_zero(rb, mb, 0x8000_0000)
            }
        };
        let rb = if site.flush_out { self.ftz_bits(rb) } else { rb };
        if !site.clamp {
            return Ok(rb);
        }
        let r = self.bitcast(f, rb);
        let c = self.clamp01(r, f, site.dx10);
        Ok(self.bitcast(u, c))
    }

    /// OMOD writes an existing signed zero `src` as +0; a nonzero value underflowing in the scale keeps its sign.
    pub(super) fn omod_unsign_zero(&mut self, src: u32, scaled: u32, neg_zero: u32) -> u32 {
        let u = self.s.u32();
        let (nz, zero) = (self.uc(neg_zero), self.uc(0));
        let was = self.icmp(op::I_EQUAL, src, nz);
        self.sel(u, was, zero, scaled)
    }

    /// A zero-factor sum `+0 + c` on bits: an exact zero is +0 under RNE, whatever the host folds `0 + c` to.
    fn plus_zero_sum(&mut self, sum: u32) -> u32 {
        let u = self.s.u32();
        let (m, zero) = (self.uc(0x7fff_ffff), self.uc(0));
        let a = self.uop(op::BITWISE_AND, sum, m);
        let z = self.icmp(op::I_EQUAL, a, zero);
        self.sel(u, z, zero, sum)
    }

    /// `v_mul/mad/mac/fma_legacy_f32`: `0 * anything = +0`, first NaN operand propagated (quieted only under `MODE.IEEE`).
    pub(super) fn legacy(&mut self, site: FpSite, p: &[u32], mad: Option<bool>) -> R<u32> {
        let (u, f) = (self.s.u32(), self.s.f32());
        let bits: Vec<u32> = p.iter().map(|&x| self.bitcast(u, x)).collect();
        let abs_zero = |c: &mut Self, b: u32| {
            let m = c.uc(0x7fff_ffff);
            let a = c.uop(op::BITWISE_AND, b, m);
            let zero = c.uc(0);
            c.icmp(op::I_EQUAL, a, zero)
        };
        let za = abs_zero(self, bits[0]);
        let zb = abs_zero(self, bits[1]);
        let zero = self.bor(za, zb);
        let nans: Vec<u32> = bits
            .iter()
            .map(|&b| self.is_nan_bits(b, 0x7fff_ffff, EXP))
            .collect();
        let quiet: Vec<u32> = if site.ieee {
            bits.iter().map(|&b| self.quiet32(b)).collect()
        } else {
            bits.to_vec()
        };
        let prod = self.bin(op::F_MUL, f, p[0], p[1]);
        let pzf = self.s.fc(0.0);
        let r = match mad {
            None => self.sel(f, zero, pzf, prod),
            Some(false) => {
                let pr = self.sel(f, zero, pzf, prod);
                let pr = if site.flush_in {
                    let pb = self.bitcast(u, pr);
                    let fb = self.ftz_bits(pb);
                    self.bitcast(f, fb)
                } else {
                    pr
                };
                let s = self.bin(op::F_ADD, f, pr, p[2]);
                let sb = self.bitcast(u, s);
                let sb = self.plus_zero_sum(sb);
                self.bitcast(f, sb)
            }
            Some(true) => {
                let fused = self.g(glsl::FMA, f, &[p[0], p[1], p[2]]);
                let zs = self.bin(op::F_ADD, f, pzf, p[2]);
                let zb = self.bitcast(u, zs);
                let zb = self.plus_zero_sum(zb);
                let zs = self.bitcast(f, zb);
                self.sel(f, zero, zs, fused)
            }
        };
        let rb = self.bitcast(u, r);
        let rb = self.nan_priority(rb, &nans, &quiet, zero, mad.is_some());
        let rb = self.post_native(rb, site)?;
        Ok(self.bitcast(f, rb))
    }

    /// First NaN operand wins; a zero factor masks the multiply's NaNs; a generated NaN is the legacy default NaN.
    fn nan_priority(&mut self, r: u32, nans: &[u32], quiet: &[u32], zero: u32, mad: bool) -> u32 {
        let u = self.s.u32();
        let generated = self.is_nan_bits(r, 0x7fff_ffff, EXP);
        let indef = self.uc(LEGACY_DEFAULT_NAN);
        let mut r = self.sel(u, generated, indef, r);
        if mad {
            r = self.sel(u, nans[2], quiet[2], r);
        }
        let nz = self.bnot(zero);
        let b = self.band(nans[1], nz);
        r = self.sel(u, b, quiet[1], r);
        let a = self.band(nans[0], nz);
        self.sel(u, a, quiet[0], r)
    }

    pub(in crate::v2::emit_spirv) fn ftz16(&mut self, h: u32) -> u32 {
        let u = self.s.u32();
        let (e, s, zero) = (self.uc(0x7c00), self.uc(0x8000), self.uc(0));
        let exp = self.uop(op::BITWISE_AND, h, e);
        let den = self.icmp(op::I_EQUAL, exp, zero);
        let sign = self.uop(op::BITWISE_AND, h, s);
        self.sel(u, den, sign, h)
    }
}
