use super::*;

impl Ctx<'_> {
    /// The `(src, cmp)` operands of an atomic as u32 bits.
    fn mem_atomic_operands(&mut self, m: &MemAccess) -> R<(u32, Option<u32>)> {
        let d: Vec<ValueId> = m.data.as_slice().to_vec();
        let u = self.s.u32();
        let word = |c: &mut Self, x: ValueId| -> R<u32> {
            let t = c.value(x).ty;
            let id = c.val(x);
            c.bits32(id, t)
        };
        Ok(match d.as_slice() {
            [s] => match self.value(*s).ty {
                Ty::V(_, 2) => {
                    let pair = self.val(*s);
                    let src = self.o(op::COMPOSITE_EXTRACT, u, &[pair, 0]);
                    let cmp = self.o(op::COMPOSITE_EXTRACT, u, &[pair, 1]);
                    (src, Some(cmp))
                }
                _ => (word(self, *s)?, None),
            },
            [s, c] => (word(self, *s)?, Some(word(self, *c)?)),
            _ => return Err(no("atomic data shape")),
        })
    }

    fn mem_signed(&mut self, x: u32, signed: bool) -> u32 {
        if !signed {
            return x;
        }
        let i = self.s.i32();
        self.bitcast(i, x)
    }
    fn mem_unsign(&mut self, x: u32, signed: bool) -> u32 {
        if !signed {
            return x;
        }
        let u = self.s.u32();
        self.bitcast(u, x)
    }

    /// One 32-bit atomic on `p`; returns the old value as u32 bits.
    pub(super) fn emit_atomic(
        &mut self,
        p: u32,
        scope: u32,
        aop: AtomicOp,
        m: &MemAccess,
        signed: bool,
    ) -> R<u32> {
        let (src, cmp) = self.mem_atomic_operands(m)?;
        let u = self.s.u32();
        let ty = if signed { self.s.i32() } else { u };
        let sc = self.uc(scope);
        let relaxed = self.uc(0);
        let native = match aop {
            AtomicOp::Swap => Some(op::ATOMIC_EXCHANGE),
            AtomicOp::Add => Some(op::ATOMIC_I_ADD),
            AtomicOp::Sub => Some(op::ATOMIC_I_SUB),
            AtomicOp::SMin => Some(op::ATOMIC_S_MIN),
            AtomicOp::UMin => Some(op::ATOMIC_U_MIN),
            AtomicOp::SMax => Some(op::ATOMIC_S_MAX),
            AtomicOp::UMax => Some(op::ATOMIC_U_MAX),
            AtomicOp::And => Some(op::ATOMIC_AND),
            AtomicOp::Or => Some(op::ATOMIC_OR),
            AtomicOp::Xor => Some(op::ATOMIC_XOR),
            _ => None,
        };
        if let Some(o) = native {
            let src = self.mem_signed(src, signed);
            let r = self.mem_atomic_op(o, ty, &[p, sc, relaxed, src]);
            return Ok(self.mem_unsign(r, signed));
        }
        if aop == AtomicOp::CmpSwap {
            let cmp = cmp.ok_or_else(|| no("compare-swap without a comparand"))?;
            let (s, k) = (self.mem_signed(src, signed), self.mem_signed(cmp, signed));
            let r = self.mem_atomic_op(op::ATOMIC_COMPARE_EXCHANGE, ty, &[p, sc, relaxed, relaxed, s, k]);
            return Ok(self.mem_unsign(r, signed));
        }
        if signed {
            return Err(no("loop-lowered atomic on a signed view"));
        }
        self.mem_cas_loop(p, sc, |c, old| {
            let f = c.s.f32();
            Ok(match aop {
                AtomicOp::Inc => {
                    let ge = c.icmp(op::U_GREATER_THAN_EQUAL, old, src);
                    let (zero, inc) = (c.uc(0), c.mem_addc(old, 1));
                    c.sel(u, ge, zero, inc)
                }
                AtomicOp::Dec => {
                    let zero = c.uc(0);
                    let z = c.icmp(op::I_EQUAL, old, zero);
                    let gt = c.icmp(op::U_GREATER_THAN, old, src);
                    let wrap = c.bor(z, gt);
                    let one = c.uc(1);
                    let dec = c.uop(op::I_SUB, old, one);
                    c.sel(u, wrap, src, dec)
                }
                AtomicOp::FAdd | AtomicOp::FMin | AtomicOp::FMax => {
                    let (a, b) = (c.bitcast(f, old), c.bitcast(f, src));
                    let r = match aop {
                        AtomicOp::FAdd => c.o(op::F_ADD, f, &[a, b]),
                        AtomicOp::FMin => c.g(glsl::N_MIN, f, &[a, b]),
                        _ => c.g(glsl::N_MAX, f, &[a, b]),
                    };
                    c.bitcast(u, r)
                }
                AtomicOp::FCmpSwap => {
                    let cmp = cmp.ok_or_else(|| no("compare-swap without a comparand"))?;
                    let (a, b) = (c.bitcast(f, old), c.bitcast(f, cmp));
                    let bt = c.s.bool();
                    let eq = c.o(op::F_ORD_EQUAL, bt, &[a, b]);
                    c.sel(u, eq, src, old)
                }
                _ => return Err(no("atomic operation")),
            })
        })
    }

    /// `do { old = *p; } while (cas(p, f(old), old) != old)`; returns the old value.
    fn mem_cas_loop(
        &mut self,
        p: u32,
        scope: u32,
        f: impl FnOnce(&mut Self, u32) -> R<u32>,
    ) -> R<u32> {
        let u = self.s.u32();
        let relaxed = self.uc(0);
        let init = self.o(op::ATOMIC_LOAD, u, &[p, scope, relaxed]);
        let pre = self.f.label;
        let (header, body, cont, merge) = (self.s.id(), self.s.id(), self.s.id(), self.s.id());
        self.f.raw(op::BRANCH, &[header]);
        self.f.label(header);
        let old = self.s.id();
        let seen_word = self.f.words.len() + 5;
        self.f.raw(op::PHI, &[u, old, init, pre, 0, cont]);
        self.f.raw(op::LOOP_MERGE, &[merge, cont, 0]);
        self.f.raw(op::BRANCH, &[body]);
        self.f.label(body);
        let new = f(self, old)?;
        let got = self.mem_atomic_op(op::ATOMIC_COMPARE_EXCHANGE, u, &[p, scope, relaxed, relaxed, new, old]);
        let done = self.icmp(op::I_EQUAL, got, old);
        self.f.raw(op::BRANCH_CONDITIONAL, &[done, merge, cont]);
        self.f.label(cont);
        self.f.words[seen_word] = got;
        self.f.raw(op::BRANCH, &[header]);
        self.f.label(merge);
        Ok(old)
    }

    /// A 64-bit atomic on a physical address.
    pub(super) fn emit_atomic64(&mut self, m: &MemAccess, addr: u32) -> R<Option<u32>> {
        self.s.cap(cap::INT64_ATOMICS);
        let t = self.mem_u64t();
        let p = self.mem_psb_ptr(t, addr);
        self.mem_atomic64_at(m, p).map(Some)
    }

    /// A 64-bit atomic through `u64` pointer `p` (physical or image texel).
    pub(super) fn mem_atomic64_at(&mut self, m: &MemAccess, p: u32) -> R<u32> {
        let MemOp::Atomic { op: aop, .. } = m.op else {
            return Err(no("atomic expected"));
        };
        let t = self.mem_u64t();
        let sc = self.uc(SCOPE_DEVICE);
        let relaxed = self.uc(0);
        let d: Vec<ValueId> = m.data.as_slice().to_vec();
        let get = |c: &mut Self, v: ValueId| -> R<u32> {
            let id = c.val(v);
            match c.value(v).ty {
                Ty::S(Scalar::U64) => Ok(id),
                Ty::S(Scalar::F64) => {
                    let t = c.mem_u64t();
                    Ok(c.bitcast(t, id))
                }
                _ => Err(no("64-bit atomic data")),
            }
        };
        let (src, cmp) = match d.as_slice() {
            [s] => (get(self, *s)?, None),
            [s, c] => (get(self, *s)?, Some(get(self, *c)?)),
            _ => return Err(no("atomic data shape")),
        };
        let o = match aop {
            AtomicOp::Swap => op::ATOMIC_EXCHANGE,
            AtomicOp::Add => op::ATOMIC_I_ADD,
            AtomicOp::Sub => op::ATOMIC_I_SUB,
            AtomicOp::SMin => op::ATOMIC_S_MIN,
            AtomicOp::UMin => op::ATOMIC_U_MIN,
            AtomicOp::SMax => op::ATOMIC_S_MAX,
            AtomicOp::UMax => op::ATOMIC_U_MAX,
            AtomicOp::And => op::ATOMIC_AND,
            AtomicOp::Or => op::ATOMIC_OR,
            AtomicOp::Xor => op::ATOMIC_XOR,
            AtomicOp::CmpSwap => {
                let cmp = cmp.ok_or_else(|| no("compare-swap without a comparand"))?;
                return Ok(self.mem_atomic_op(op::ATOMIC_COMPARE_EXCHANGE, t, &[p, sc, relaxed, relaxed, src, cmp]));
            }
            _ => return Err(no("64-bit atomic operation")),
        };
        Ok(self.mem_atomic_op(o, t, &[p, sc, relaxed, src]))
    }

    pub(super) fn mem_is_wide_image_rw(&self, a: &MemAccess, d: ValueId) -> bool {
        if a.space != MemSpace::Image
            || !self.mem_storage_view(a, d)
            || a.dmask != 0x3
            || a.flags.d16
            || a.flags.tfe
            || a.flags.lwe
        {
            return false;
        }
        let is_64 = |ty: Ty| {
            matches!(
                ty,
                Ty::S(Scalar::U64 | Scalar::F64)
                    | Ty::V(Scalar::U32 | Scalar::F32, 2)
            )
        };
        match a.op {
            MemOp::Image(ImageOp::Load { mip: false }) => a.result.is_some_and(is_64),
            MemOp::Image(ImageOp::Store { mip: false }) => {
                a.data.as_slice().len() == 1 && is_64(self.value(a.data.as_slice()[0]).ty)
            }
            _ => false,
        }
    }
}
