use super::super::super::contracts::RELEASED;
use super::super::super::ir::{FpMode, FpOp, Precision, Rounding, Scale, Ty};
use super::super::helpers::GLSL_N_CLAMP;
use super::super::types::{TypeKey, glsl, op};
use super::super::{Ctx, R, no};

pub(super) fn check_canonical_mode(mode: &FpMode) -> R<()> {
    if mode.flush_input
        || mode.flush_output
        || mode.absolute.iter().any(|&b| b)
        || mode.negate.iter().any(|&b| b)
        || mode.negate_hi.iter().any(|&b| b)
        || mode.scale != Scale::One
        || mode.clamp
        || mode.legacy
    {
        return Err(no("unlowered non-canonical FpMode in emit_spirv"));
    }
    Ok(())
}

impl Ctx<'_> {
    pub(super) fn fp(&mut self, fop: FpOp, a: &[(u32, Ty)], mode: FpMode, out: Ty) -> R<u32> {
        check_canonical_mode(&mode)?;
        let rounding_free = matches!(
            fop,
            FpOp::Min
                | FpOp::Max
                | FpOp::Cmp(_)
                | FpOp::Floor
                | FpOp::Ceil
                | FpOp::Trunc
                | FpOp::RoundEven
                | FpOp::FrexpMant
                | FpOp::FrexpExp
        );
        if mode.rounding != Rounding::NearestEven && !rounding_free {
            return Err(no("directed rounding at an arithmetic site"));
        }
        match mode.precision {
            Precision::Single => self.fp32_canonical(fop, a, out),
            Precision::Half => self.fp16_canonical(fop, a),
            Precision::PackedHalf => self.fp_packed16_canonical(fop, a, out),
            Precision::Double => self.fp64_canonical(fop, a),
        }
    }

    fn fp32_canonical(&mut self, fop: FpOp, a: &[(u32, Ty)], out: Ty) -> R<u32> {
        let f = self.s.f32();
        let x = |i: usize| a[i].0;
        Ok(match fop {
            FpOp::Add => {
                let id = self.bin(op::F_ADD, f, x(0), x(1));
                if !self.f.contract_freely {
                    self.f.mark_no_contraction(id);
                }
                id
            }
            FpOp::Sub => {
                let id = self.bin(op::F_SUB, f, x(0), x(1));
                if !self.f.contract_freely {
                    self.f.mark_no_contraction(id);
                }
                id
            }
            FpOp::Mul => self.bin(op::F_MUL, f, x(0), x(1)),
            FpOp::Fma => self.g(glsl::FMA, f, &[x(0), x(1), x(2)]),
            FpOp::Min => self.g(glsl::N_MIN, f, &[x(0), x(1)]),
            FpOp::Max => self.g(glsl::N_MAX, f, &[x(0), x(1)]),
            FpOp::Cmp(c) => return Ok(self.fcmp(c, x(0), x(1))),
            FpOp::FrexpExp => {
                let i = self.s.i32();
                let st = self.s.ty(TypeKey::Struct(vec![f, i], false));
                let r = self.g(glsl::FREXP_STRUCT, st, &[x(0)]);
                let e = self.o(op::COMPOSITE_EXTRACT, i, &[r, 1]);
                let u = self.s.u32();
                let e = self.bitcast(u, e);
                let bt = self.s.bool();
                let nan = self.o(op::IS_NAN, bt, &[x(0)]);
                let inf = self.o(op::IS_INF, bt, &[x(0)]);
                let special = self.bor(nan, inf);
                let zero = self.uc(0);
                let r = self.sel(u, special, zero, e);
                return if out == Ty::U32 { Ok(r) } else { self.from_bits32(r, out) };
            }
            FpOp::FrexpMant => {
                let i = self.s.i32();
                let st = self.s.ty(TypeKey::Struct(vec![f, i], false));
                let r = self.g(glsl::FREXP_STRUCT, st, &[x(0)]);
                let m = self.o(op::COMPOSITE_EXTRACT, f, &[r, 0]);
                let bt = self.s.bool();
                let nan = self.o(op::IS_NAN, bt, &[x(0)]);
                let inf = self.o(op::IS_INF, bt, &[x(0)]);
                let special = self.bor(nan, inf);
                self.sel(f, special, x(0), m)
            }
            FpOp::Rcp | FpOp::RcpIflag => {
                let one = self.s.fc(1.0);
                self.bin(op::F_DIV, f, one, x(0))
            }
            FpOp::Rsq => self.g(glsl::INVERSE_SQRT, f, &[x(0)]),
            FpOp::Sqrt => self.g(glsl::SQRT, f, &[x(0)]),
            FpOp::Log2 => self.g(glsl::LOG2, f, &[x(0)]),
            FpOp::Exp2 => self.g(glsl::EXP2, f, &[x(0)]),
            FpOp::Sin if self.f.contract_freely => self.g(glsl::SIN, f, &[x(0)]),
            FpOp::Cos if self.f.contract_freely => self.g(glsl::COS, f, &[x(0)]),
            FpOp::Floor => self.g(glsl::FLOOR, f, &[x(0)]),
            FpOp::Ceil => self.g(glsl::CEIL, f, &[x(0)]),
            FpOp::Trunc => self.g(glsl::TRUNC, f, &[x(0)]),
            FpOp::RoundEven => self.g(glsl::ROUND_EVEN, f, &[x(0)]),
            FpOp::Ldexp => {
                let i = self.s.i32();
                let e = self.bitcast(i, x(1));
                self.g(glsl::LDEXP, f, &[x(0), e])
            }
            _ => return Err(no("unlowered float op in emit_spirv")),
        })
    }

    /// Clamp to `[0, 1]` in f64, f32, f16 or `vec2<f16>`; without DX10 clamp a NaN passes.
    pub fn clamp01(&mut self, r: u32, f: u32, dx10: bool) -> u32 {
        self.clamp01_inner(r, f, dx10, false)
    }

    /// [`Self::clamp01`] with optional f32 positive-subnormal flush after `[0, 1]` clamping, which `NvObservation` always has.
    pub(in crate::v2::emit_spirv) fn clamp01_inner(&mut self, r: u32, f: u32, dx10: bool, flush_f32_subnorm: bool) -> u32 {
        let half_pair = match self.s.key(f) {
            Some(&TypeKey::Vector(e, 2)) if matches!(self.s.key(e), Some(TypeKey::Float(16))) => Some(e),
            _ => None,
        };
        let (zero, one) = match (self.s.key(f), half_pair) {
            (_, Some(h)) => {
                let (z, o) = (self.s.constant(h, &[0]), self.s.constant(h, &[0x3c00]));
                (self.s.composite(f, &[z, z]), self.s.composite(f, &[o, o]))
            }
            (Some(TypeKey::Float(64)), _) => (self.s.dc(0.0), self.s.dc(1.0)),
            (Some(TypeKey::Float(16)), _) => (self.s.constant(f, &[0]), self.s.constant(f, &[0x3c00])),
            _ => (self.s.fc(0.0), self.s.fc(1.0)),
        };
        // One operation that flushes; the host merges the two below into its saturate without the flush, so `inf * denormal` gives 1.
        if RELEASED.exact_minmax && self.relaxed() && self.s.key(f) != Some(&TypeKey::Float(64)) {
            let c = self.g(GLSL_N_CLAMP, f, &[r, zero, one]);
            return if dx10 { c } else { self.keep_nan_of(r, c, f) };
        }
        let lo = self.g(glsl::N_MAX, f, &[r, zero]);
        let c = self.g(glsl::N_MIN, f, &[lo, one]);
        let c = if flush_f32_subnorm {
            let bt = self.s.bool();
            let min_norm = self.s.fc(f32::MIN_POSITIVE);
            let ok = self.bin(op::F_ORD_GREATER_THAN_EQUAL, bt, c, min_norm);
            self.sel(f, ok, c, zero)
        } else {
            c
        };
        if dx10 { c } else { self.keep_nan_of(r, c, f) }
    }

    /// `r` where it is a NaN, else `c`.
    fn keep_nan_of(&mut self, r: u32, c: u32, f: u32) -> u32 {
        let b = self.s.bool();
        let bt = if matches!(self.s.key(f), Some(&TypeKey::Vector(_, 2))) { self.s.vec(b, 2) } else { b };
        let nan = self.o(op::IS_NAN, bt, &[r]);
        self.sel(f, nan, r, c)
    }
}
