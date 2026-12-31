use super::super::super::ir::{CmpOp, FpOp, Ty};
use super::super::types::{glsl, op};
use super::super::{Ctx, R, no};

impl Ctx<'_> {
    pub fn fcmp(&mut self, c: CmpOp, a: u32, b: u32) -> u32 {
        let bt = self.s.bool();
        let o = match c {
            CmpOp::False => return self.s.bc(false),
            CmpOp::True => return self.s.bc(true),
            CmpOp::Lt => op::F_ORD_LESS_THAN,
            CmpOp::Eq => op::F_ORD_EQUAL,
            CmpOp::Le => op::F_ORD_LESS_THAN_EQUAL,
            CmpOp::Gt => op::F_ORD_GREATER_THAN,
            CmpOp::Lg => op::F_ORD_NOT_EQUAL,
            CmpOp::Ge => op::F_ORD_GREATER_THAN_EQUAL,
            CmpOp::Nge => op::F_UNORD_LESS_THAN,
            CmpOp::Nlg => op::F_UNORD_EQUAL,
            CmpOp::Ngt => op::F_UNORD_LESS_THAN_EQUAL,
            CmpOp::Nle => op::F_UNORD_GREATER_THAN,
            CmpOp::Neq => op::F_UNORD_NOT_EQUAL,
            CmpOp::Nlt => op::F_UNORD_GREATER_THAN_EQUAL,
            CmpOp::Ordered | CmpOp::Unordered => {
                let na = self.o(op::IS_NAN, bt, &[a]);
                let nb = self.o(op::IS_NAN, bt, &[b]);
                let any = self.bor(na, nb);
                return if c == CmpOp::Unordered { any } else { self.bnot(any) };
            }
        };
        self.bin(o, bt, a, b)
    }

    pub(super) fn fp16_canonical(&mut self, fop: FpOp, a: &[(u32, Ty)]) -> R<u32> {
        if !self.native_half {
            return Err(no("native f16 op without Float16"));
        }
        let h = self.s.f16();
        let x = |i: usize| a[i].0;
        Ok(match fop {
            FpOp::Add => self.bin(op::F_ADD, h, x(0), x(1)),
            FpOp::Sub => self.bin(op::F_SUB, h, x(0), x(1)),
            FpOp::Mul => self.bin(op::F_MUL, h, x(0), x(1)),
            FpOp::Fma => self.g(glsl::FMA, h, &[x(0), x(1), x(2)]),
            FpOp::Min => self.g(glsl::N_MIN, h, &[x(0), x(1)]),
            FpOp::Max => self.g(glsl::N_MAX, h, &[x(0), x(1)]),
            FpOp::Floor => self.g(glsl::FLOOR, h, &[x(0)]),
            FpOp::Ceil => self.g(glsl::CEIL, h, &[x(0)]),
            FpOp::Trunc => self.g(glsl::TRUNC, h, &[x(0)]),
            FpOp::RoundEven => self.g(glsl::ROUND_EVEN, h, &[x(0)]),
            FpOp::Cmp(c) => return Ok(self.fcmp(c, x(0), x(1))),
            FpOp::Rcp | FpOp::RcpIflag => {
                let one = self.s.constant(h, &[0x3c00]);
                self.bin(op::F_DIV, h, one, x(0))
            }
            FpOp::Rsq => self.g(glsl::INVERSE_SQRT, h, &[x(0)]),
            FpOp::Sqrt => self.g(glsl::SQRT, h, &[x(0)]),
            FpOp::Log2 => self.g(glsl::LOG2, h, &[x(0)]),
            FpOp::Exp2 => self.g(glsl::EXP2, h, &[x(0)]),
            _ => return Err(no("unlowered 16-bit float op in emit_spirv")),
        })
    }

    pub(super) fn fp_packed16_canonical(&mut self, fop: FpOp, a: &[(u32, Ty)], out: Ty) -> R<u32> {
        if !self.native_half || out != Ty::F16X2 || a.iter().any(|&(_, t)| t != Ty::F16X2) {
            return Err(no("unlowered packed f16 op in emit_spirv"));
        }
        let h = self.s.f16();
        let h2 = self.s.vec(h, 2);
        let x = |i: usize| a[i].0;
        Ok(match fop {
            FpOp::Add => self.bin(op::F_ADD, h2, x(0), x(1)),
            FpOp::Sub => self.bin(op::F_SUB, h2, x(0), x(1)),
            FpOp::Mul => self.bin(op::F_MUL, h2, x(0), x(1)),
            FpOp::Fma => self.g(glsl::FMA, h2, &[x(0), x(1), x(2)]),
            FpOp::Min => self.g(glsl::N_MIN, h2, &[x(0), x(1)]),
            FpOp::Max => self.g(glsl::N_MAX, h2, &[x(0), x(1)]),
            _ => return Err(no("unlowered packed f16 op in emit_spirv")),
        })
    }

    pub(super) fn fp64_canonical(&mut self, fop: FpOp, a: &[(u32, Ty)]) -> R<u32> {
        let d = self.s.f64();
        let x = |i: usize| a[i].0;
        Ok(match fop {
            FpOp::Add => self.bin(op::F_ADD, d, x(0), x(1)),
            FpOp::Sub => self.bin(op::F_SUB, d, x(0), x(1)),
            FpOp::Mul => self.bin(op::F_MUL, d, x(0), x(1)),
            FpOp::Fma => self.g(glsl::FMA, d, &[x(0), x(1), x(2)]),
            FpOp::Min => self.g(glsl::N_MIN, d, &[x(0), x(1)]),
            FpOp::Max => self.g(glsl::N_MAX, d, &[x(0), x(1)]),
            FpOp::Floor => self.g(glsl::FLOOR, d, &[x(0)]),
            FpOp::Ceil => self.g(glsl::CEIL, d, &[x(0)]),
            FpOp::Trunc => self.g(glsl::TRUNC, d, &[x(0)]),
            FpOp::RoundEven => self.g(glsl::ROUND_EVEN, d, &[x(0)]),
            FpOp::Sqrt => self.g(glsl::SQRT, d, &[x(0)]),
            FpOp::Rcp => {
                let one = self.s.dc(1.0);
                self.bin(op::F_DIV, d, one, x(0))
            }
            FpOp::Rsq => self.g(glsl::INVERSE_SQRT, d, &[x(0)]),
            FpOp::Ldexp => {
                let i = self.s.i32();
                let e = self.bitcast(i, x(1));
                self.g(glsl::LDEXP, d, &[x(0), e])
            }
            FpOp::Cmp(c) => return Ok(self.fcmp(c, x(0), x(1))),
            _ => return Err(no("unlowered 64-bit float op in emit_spirv")),
        })
    }
}
