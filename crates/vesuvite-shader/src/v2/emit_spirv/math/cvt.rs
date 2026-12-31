use super::super::super::ir::{CvtOp, FpMode, IntRound, Ty};
use super::super::helpers::HelperKey;
use super::super::types::{glsl, op};
use super::super::{Ctx, R, no};
use super::fp32::check_canonical_mode;

impl Ctx<'_> {
    pub(super) fn cvt(&mut self, cop: CvtOp, a: &[(u32, Ty)], mode: FpMode, out: Ty) -> R<u32> {
        check_canonical_mode(&mode)?;
        let (x, src) = a[0];
        Ok(match cop {
            CvtOp::Float => {
                let valid = matches!(
                    (src, out),
                    (Ty::F16, Ty::F32) | (Ty::F32, Ty::F16) | (Ty::F32, Ty::F64) | (Ty::F64, Ty::F32)
                );
                if !valid || ((src == Ty::F16 || out == Ty::F16) && !self.native_half) {
                    return Err(no("unlowered float conversion shape in emit_spirv"));
                }
                let dst = self.repr(out)?;
                self.o(op::F_CONVERT, dst, &[x])
            }
            CvtOp::ToInt { signed, round } => {
                if !matches!(src, Ty::F32 | Ty::F64) {
                    return Err(no("unlowered ToInt source in emit_spirv"));
                }
                let wide = src == Ty::F64;
                let ft = if wide { self.s.f64() } else { self.s.f32() };
                let v = match round {
                    IntRound::Trunc => x,
                    IntRound::Floor => self.g(glsl::FLOOR, ft, &[x]),
                    IntRound::Nearest => self.floor_plus_half(x, wide),
                };
                self.to_int(v, ft, signed, wide, out)?
            }
            CvtOp::FromInt { signed } => {
                if !matches!(out, Ty::F32 | Ty::F64) {
                    return Err(no("unlowered int-to-float result in emit_spirv"));
                }
                let src_v = if signed {
                    let w = src.bits().unwrap_or(32);
                    let e = self.sext(x, w);
                    let i = self.s.i32();
                    self.bitcast(i, e)
                } else {
                    x
                };
                let o = if signed { op::CONVERT_S_TO_F } else { op::CONVERT_U_TO_F };
                let dst = self.repr(out)?;
                self.o(o, dst, &[src_v])
            }
            CvtOp::FromByte(n) => {
                if out != Ty::F32 {
                    return Err(no("unlowered FromByte result in emit_spirv"));
                }
                let b = match n {
                    0 => {
                        let m = self.uc(0xff);
                        self.uop(op::BITWISE_AND, x, m)
                    }
                    3 => {
                        let sh = self.uc(24);
                        self.uop(op::SHIFT_RIGHT_LOGICAL, x, sh)
                    }
                    _ => {
                        let sh = self.uc(8 * u32::from(n));
                        let m = self.uc(0xff);
                        let b = self.uop(op::SHIFT_RIGHT_LOGICAL, x, sh);
                        self.uop(op::BITWISE_AND, b, m)
                    }
                };
                let f = self.s.f32();
                self.o(op::CONVERT_U_TO_F, f, &[b])
            }
            CvtOp::FromNibbleOffset => {
                if out != Ty::F32 {
                    return Err(no("unlowered FromNibbleOffset result in emit_spirv"));
                }
                let m = self.uc(0xf);
                let n = self.uop(op::BITWISE_AND, x, m);
                let e = self.sext(n, 4);
                let i = self.s.i32();
                let ei = self.bitcast(i, e);
                let f = self.s.f32();
                let r = self.o(op::CONVERT_S_TO_F, f, &[ei]);
                let k = self.s.fc(1.0 / 16.0);
                self.bin(op::F_MUL, f, r, k)
            }
            CvtOp::FromHalfBits => return Err(no("unlowered FromHalfBits in emit_spirv")),
            CvtOp::FromNorm { .. } => return Err(no("unlowered FromNorm in emit_spirv")),
            CvtOp::PackRtz | CvtOp::PackNorm { .. } | CvtOp::PackInt { .. } | CvtOp::PackU8 => {
                let ids: Vec<u32> = a.iter().map(|&(v, _)| v).collect();
                let r = self.call(HelperKey::Pack(cop), &ids)?;
                if out == Ty::U32 { r } else { self.from_words(&[r], out)? }
            }
        })
    }

    /// `v_cvt_rpi`'s exact `floor(v + 0.5)`: `v - floor(v)` is exact, whereas a rounded `v + 0.5` lifts `0.49999997` to `1.0`.
    pub(super) fn floor_plus_half(&mut self, v: u32, wide: bool) -> u32 {
        let ft = if wide { self.s.f64() } else { self.s.f32() };
        let (half, one) = if wide {
            (self.s.dc(0.5), self.s.dc(1.0))
        } else {
            (self.s.fc(0.5), self.s.fc(1.0))
        };
        let fl = self.g(glsl::FLOOR, ft, &[v]);
        let frac = self.bin(op::F_SUB, ft, v, fl);
        let b = self.s.bool();
        let up = self.bin(op::F_ORD_GREATER_THAN_EQUAL, b, frac, half);
        let next = self.bin(op::F_ADD, ft, fl, one);
        self.sel(ft, up, next, fl)
    }

    /// Saturating float to integer: NaN gives 0.
    /// The f32 of the binary16 in the low half of `b`, which the driver must not trace back to the float it was rounded from.
    pub(super) fn unpack_rounded(&mut self, b: u32) -> u32 {
        let zero = self.unknown_zero();
        let b = self.uop(op::BITWISE_OR, b, zero);
        let (f, f2) = (self.s.f32(), self.s.f32x2());
        let pair = self.g(glsl::UNPACK_HALF_2X16, f2, &[b]);
        self.o(op::COMPOSITE_EXTRACT, f, &[pair, 0])
    }

    fn to_int(&mut self, v: u32, ft: u32, signed: bool, wide: bool, out: Ty) -> R<u32> {
        // The device was asked and saturates by itself. A constant keeps the long form: folding one out of range is left open.
        if self.plan.options().driver_floats.int_casts && !wide && self.literal(v).is_none() {
            let (o, t) = if signed { (op::CONVERT_F_TO_S, self.s.i32()) } else { (op::CONVERT_F_TO_U, self.s.u32()) };
            let r = self.o(o, t, &[v]);
            let u = self.s.u32();
            let r = if signed { self.bitcast(u, r) } else { r };
            return if out == Ty::U32 { Ok(r) } else { self.from_bits32(r, out) };
        }
        let (lo, hi) = if signed {
            (-2_147_483_648.0f64, 2_147_483_647.0f64)
        } else {
            (0.0, 4_294_967_295.0)
        };
        let (klo, khi) = if wide {
            (self.s.dc(lo), self.s.dc(hi))
        } else {
            (
                self.s.fc(lo as f32),
                self.s.fc(if signed { 2_147_483_520.0 } else { 4_294_967_040.0 }),
            )
        };
        let a = self.g(glsl::N_MAX, ft, &[v, klo]);
        let c = self.g(glsl::N_MIN, ft, &[a, khi]);
        let u = self.s.u32();
        let r = if signed {
            let i = self.s.i32();
            let r = self.o(op::CONVERT_F_TO_S, i, &[c]);
            self.bitcast(u, r)
        } else {
            self.o(op::CONVERT_F_TO_U, u, &[c])
        };
        let bt = self.s.bool();
        let r = if !wide {
            let edge = if signed { self.s.fc(2_147_483_648.0) } else { self.s.fc(4_294_967_296.0) };
            let over = self.bin(op::F_ORD_GREATER_THAN_EQUAL, bt, v, edge);
            let max = self.uc(if signed { 0x7fff_ffff } else { u32::MAX });
            self.sel(u, over, max, r)
        } else {
            r
        };
        // `NMax(NaN, 0) = 0` already converts a NaN to `0u`; the signed floor `-2^31` does not.
        let r = if signed {
            let nan = self.o(op::IS_NAN, bt, &[v]);
            let zero = self.uc(0);
            self.sel(u, nan, zero, r)
        } else {
            r
        };
        if out == Ty::U32 { Ok(r) } else { self.from_bits32(r, out) }
    }
}
