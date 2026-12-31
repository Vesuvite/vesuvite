//! G: arithmetic, bit movement, masks and lane exchange.
mod casts;
mod cvt;
mod fp16_64;
mod fp32;
mod host_ops;
mod int;
mod lanes;
mod masks;
#[cfg(test)]
mod tests;

use super::super::ir::{CvtOp, FxMap, Op, Scalar, Ty, ValueId, Width};
use super::helpers::HelperKey;
use super::types::{TypeKey, glsl, op};
use super::{Ctx, R, no, refuse_at};

/// GLSL.std.450 `PackSnorm2x16` and `PackUnorm2x16`.
const GLSL_PACK_SNORM_2X16: u32 = 56;
const GLSL_PACK_UNORM_2X16: u32 = 57;
/// `OpBitFieldInsert`.
const OP_BIT_FIELD_INSERT: u16 = 201;

pub(super) struct CompositeElems {
    pub(super) elem_ty: u32,
    pub(super) ty: u32,
    pub(super) parts: Vec<u32>,
    pub(super) virtual_only: bool,
}

/// Bitcast reuse: a memo per `(block label, in_pre, operand, type, slice)` and the source of each cast.
#[derive(Default)]
pub(super) struct Casts {
    memo: FxMap<(u32, bool, u32, u32, u8), u32>,
    /// Cast result -> (source id, source type), indexed by result id (`(0, 0)` = unset).
    src_of: Vec<(u32, u32)>,
    /// Result types of ids built through `o` and `g`, indexed by result id (`0` = unset).
    ty_of: Vec<u32>,
    /// The word of each 32-bit scalar constant, so a cast or flush of it folds to a constant.
    lit: FxMap<u32, u32>,
    /// Words of `Spv::globals` already indexed into `lit`.
    scanned: usize,
    /// Scalar elements of composites built via `composite_construct`: composite id -> element metadata.
    composite_elems: FxMap<u32, CompositeElems>,
    /// SPIR-V id whose bits are all-zero (`0` / `+0.0`) whenever boolean `pred` is false, indexed by id (`0` = unset).
    zero_when_false: Vec<u32>,
    /// `OpLogicalNot` result id -> negated operand id, indexed by result id (`0` = unset).
    not_of: Vec<u32>,
    /// Per-SPIR-V-id slice tag (`0` = Shared, `1` = Slice(0), `2` = Slice(1)).
    id_slice: Vec<u8>,
    pub(in crate::v2::emit_spirv) bitcast_used: Vec<bool>,
    pub(in crate::v2::emit_spirv) bitcast_peel: Vec<Option<ValueId>>,
}

fn at_offset(e: super::super::contracts::V2Error, at: usize) -> super::super::contracts::V2Error {
    match e {
        super::super::contracts::V2Error::Refused(mut r) if r.offset.is_none() => {
            r.offset = Some(at);
            super::super::contracts::V2Error::Refused(r)
        }
        e => e,
    }
}

impl Ctx<'_> {
    /// Bind the value's reserved id to `id`: forward `OpPhi` operands are rewritten to it, and any other early read gets a copy.
    pub fn finish(&mut self, v: ValueId, id: u32) -> R<()> {
        match self.vals.lookup(v) {
            Some(r) if r != id && self.phi_only_placeholder(&self.vals, r) => {
                let id = self.materialize_if_virtual(id);
                self.f.patch_phi_val(r, id);
                self.vals.rebind(v, id);
                self.vals.define(v, id);
            }
            Some(r) if r != id => {
                let id = self.materialize_if_virtual(id);
                let ty = self.value_ty(v)?;
                self.f.raw(op::COPY_OBJECT, &[ty, r, id]);
                self.note_ty(r, ty);
                self.note_slice(r, self.f.slice);
                self.vals.define(v, r);
            }
            Some(_) => {
                self.vals.define(v, id);
            }
            None => {
                self.vals.alias(v, id);
                self.vals.define(v, id);
            }
        }
        Ok(())
    }

    /// A 32-bit integer or float scalar type.
    pub(super) fn is_word32(&self, ty: u32) -> bool {
        self.s.is_word32(ty)
    }

    pub(super) fn compute(&mut self, v: ValueId) -> R<()> {
        let value = self.value(v);
        let at = value.offset;
        let ty = value.ty;
        if let Op::Host(host) = value.op {
            let id = self.host_op(v, host).map_err(|e| at_offset(e, at))?;
            return self.finish(v, id);
        }
        let id = match &value.op {
            Op::Bits(bits) => self.constant(ty, *bits)?,
            Op::EntryExec => self.entry_exec()?,
            Op::Input(input) => self.input(v, *input)?,
            Op::Sys(sys) => self.sys(v, *sys)?,
            Op::Select { .. }
            | Op::Compose(_)
            | Op::Extract { .. }
            | Op::Bitcast(_)
            | Op::Int(..)
            | Op::Fp(..)
            | Op::Cvt(..) => self.pure(v, &mut |c, x| Ok(c.val(x)))?,
            Op::Mask(mop, args) => {
                let xs = args.as_slice();
                if xs.len() <= 4 {
                    let mut a = [ValueId(0); 4];
                    a[..xs.len()].copy_from_slice(xs);
                    self.mask(*mop, &a[..xs.len()]).map_err(|e| at_offset(e, at))?
                } else {
                    let a: Vec<ValueId> = xs.to_vec();
                    self.mask(*mop, &a).map_err(|e| at_offset(e, at))?
                }
            }
            Op::Lane(lop, args) => {
                let xs = args.as_slice();
                if xs.len() <= 4 {
                    let mut a = [ValueId(0); 4];
                    a[..xs.len()].copy_from_slice(xs);
                    self.lane(v, *lop, &a[..xs.len()]).map_err(|e| at_offset(e, at))?
                } else {
                    let a: Vec<ValueId> = xs.to_vec();
                    self.lane(v, *lop, &a).map_err(|e| at_offset(e, at))?
                }
            }
            Op::Descriptor(p) => self.descriptor(v, p)?,
            Op::Loaded(effect) => self
                .result_of(effect.0)
                .ok_or_else(|| refuse_at(at, "projection of an effect without a result"))?,
            Op::DescWord { desc, word } => self.desc_word(*desc, *word).map_err(|e| at_offset(e, at))?,
            Op::Phi(_) | Op::DescriptorPhi(_) => return Err(refuse_at(at, "phi after body")),
            Op::Refused(why) => return Err(refuse_at(at, why)),
            Op::Host(_) => unreachable!(),
            Op::EntryEffect | Op::Mem(_) | Op::Io(_) | Op::Slot(_) => {
                return Err(refuse_at(at, "effect as value"));
            }
        };
        self.finish(v, id)
    }

    fn eval_args4(
        &mut self,
        xs: &[ValueId],
        arg: &mut dyn FnMut(&mut Self, ValueId) -> R<u32>,
    ) -> R<([(u32, Ty); 4], usize)> {
        let mut buf = [(0u32, Ty::U32); 4];
        for (dst, &x) in buf.iter_mut().zip(xs.iter()) {
            *dst = (arg(self, x)?, self.value(x).ty);
        }
        Ok((buf, xs.len()))
    }

    /// A pure op of `v` over operands `arg` emits: the one lowering `compute` and pinned lane reads share.
    pub(super) fn pure(&mut self, v: ValueId, arg: &mut dyn FnMut(&mut Self, ValueId) -> R<u32>) -> R<u32> {
        let value = self.value(v);
        let (at, ty) = (value.offset, value.ty);
        Ok(match &value.op {
            Op::Bits(bits) => self.constant(ty, *bits)?,
            Op::Select { condition, yes, no } => {
                let t = self.value_ty(v)?;
                let c = arg(self, *condition)?;
                let y = arg(self, *yes)?;
                let n = arg(self, *no)?;
                self.sel(t, c, y, n)
            }
            Op::Compose(parts) => {
                let skip = self.extract_only.get(v.index()).copied().unwrap_or(false)
                    && self.vals.lookup(v).is_none();
                if parts.len() <= 4 {
                    let (buf, n) = self.eval_args4(parts, arg)?;
                    self.compose(&buf[..n], ty, skip)?
                } else {
                    let ids: Vec<(u32, Ty)> = parts
                        .iter()
                        .map(|&x| Ok((arg(self, x)?, self.value(x).ty)))
                        .collect::<R<_>>()?;
                    self.compose(&ids, ty, skip)?
                }
            }
            Op::Extract { value: src, index } => {
                let s = (arg(self, *src)?, self.value(*src).ty);
                self.extract(s.0, s.1, *index, ty)?
            }
            Op::Bitcast(src) => {
                let src = self
                    .casts
                    .bitcast_peel
                    .get(v.index())
                    .copied()
                    .flatten()
                    .unwrap_or(*src);
                let s = (arg(self, src)?, self.value(src).ty);
                self.recast(s.0, s.1, ty)?
            }
            Op::Int(iop, args) => {
                let xs = args.as_slice();
                if xs.len() <= 4 {
                    let (buf, n) = self.eval_args4(xs, arg)?;
                    self.int(*iop, &buf[..n], ty).map_err(|e| at_offset(e, at))?
                } else {
                    let a: Vec<(u32, Ty)> = xs
                        .iter()
                        .map(|&x| Ok((arg(self, x)?, self.value(x).ty)))
                        .collect::<R<_>>()?;
                    self.int(*iop, &a, ty).map_err(|e| at_offset(e, at))?
                }
            }
            Op::Fp(fop, args, mode) => {
                let xs = args.as_slice();
                if xs.len() <= 4 {
                    let (buf, n) = self.eval_args4(xs, arg)?;
                    self.fp(*fop, &buf[..n], *mode, ty).map_err(|e| at_offset(e, at))?
                } else {
                    let a: Vec<(u32, Ty)> = xs
                        .iter()
                        .map(|&x| Ok((arg(self, x)?, self.value(x).ty)))
                        .collect::<R<_>>()?;
                    self.fp(*fop, &a, *mode, ty).map_err(|e| at_offset(e, at))?
                }
            }
            Op::Cvt(cop, args, mode) => {
                let xs = args.as_slice();
                if xs.len() <= 4 {
                    let (buf, n) = self.eval_args4(xs, arg)?;
                    self.cvt(*cop, &buf[..n], *mode, ty).map_err(|e| at_offset(e, at))?
                } else {
                    let a: Vec<(u32, Ty)> = xs
                        .iter()
                        .map(|&x| Ok((arg(self, x)?, self.value(x).ty)))
                        .collect::<R<_>>()?;
                    self.cvt(*cop, &a, *mode, ty).map_err(|e| at_offset(e, at))?
                }
            }
            Op::Host(host) => self.pure_host_op(v, *host, arg).map_err(|e| at_offset(e, at))?,
            _ => return Err(refuse_at(at, "pure lowering of an impure op")),
        })
    }

    /// A constant of an IR type from little-endian bits.
    pub fn constant(&mut self, ty: Ty, bits: u64) -> R<u32> {
        let t = self.repr(ty)?;
        let id = self.constant_of(ty, t, bits)?;
        self.note_ty(id, t);
        if matches!(ty, Ty::S(_)) && self.is_word32(t) {
            self.casts.lit.insert(id, bits as u32);
        }
        Ok(id)
    }

    fn constant_of(&mut self, ty: Ty, t: u32, bits: u64) -> R<u32> {
        Ok(match ty {
            Ty::S(Scalar::Bool) => self.s.bc(bits != 0),
            Ty::S(Scalar::U64 | Scalar::F64) => self.s.constant(t, &[bits as u32, (bits >> 32) as u32]),
            Ty::S(Scalar::F16) if self.native_half => self.s.constant(t, &[bits as u32 & 0xffff]),
            Ty::S(_) => self.s.constant(t, &[bits as u32]),
            Ty::Mask if self.m.guest == Width::W64 => {
                let (lo, hi) = (self.uc(bits as u32), self.uc((bits >> 32) as u32));
                self.s.composite(t, &[lo, hi])
            }
            Ty::Mask => self.s.constant(t, &[bits as u32]),
            Ty::V(s, n) => {
                let w = s.bits();
                let mask = u64::MAX.checked_shr(64 - w).unwrap_or(0);
                let mut parts = Vec::new();
                for i in 0..u32::from(n) {
                    let b = bits.checked_shr(i * w).unwrap_or(0) & mask;
                    parts.push(self.constant(Ty::S(s), b)?);
                }
                self.s.composite(t, &parts)
            }
            _ => return Err(no("constant type")),
        })
    }

    /// Whether the SPIR-V carrier of `ty` has exactly `ty`'s bit width.
    fn exact_width(&self, ty: Ty) -> bool {
        match ty.scalar() {
            Some(Scalar::U16) => false,
            Some(Scalar::F16) => self.native_half,
            Some(Scalar::Bool) | None => false,
            _ => true,
        }
    }

    /// The low 16 or all 32 bits of a 16/32-bit scalar as `u32`.
    pub fn bits32(&mut self, x: u32, ty: Ty) -> R<u32> {
        let u = self.s.u32();
        Ok(match ty {
            Ty::S(Scalar::U32 | Scalar::U16) => x,
            Ty::S(Scalar::F16) if !self.native_half => x,
            Ty::S(Scalar::F32) => self.bitcast(u, x),
            Ty::S(Scalar::F16) => {
                let h = self.s.ty(TypeKey::Float(16));
                let h2 = self.s.vec(h, 2);
                let zero = self.s.null(h);
                let v = self.composite_construct(h2, vec![x, zero]);
                self.bitcast(u, v)
            }
            Ty::S(Scalar::Bool) => {
                let (one, zero) = (self.uc(1), self.uc(0));
                self.sel(u, x, one, zero)
            }
            _ => return Err(no("not a 32-bit scalar")),
        })
    }

    /// A 16/32-bit scalar from the low bits of a `u32`.
    pub fn from_bits32(&mut self, w: u32, ty: Ty) -> R<u32> {
        let mask = self.uc(0xffff);
        Ok(match ty {
            Ty::S(Scalar::U32) => w,
            Ty::S(Scalar::U16) => self.uop(op::BITWISE_AND, w, mask),
            Ty::S(Scalar::F16) if !self.native_half => self.uop(op::BITWISE_AND, w, mask),
            Ty::S(Scalar::F32) => {
                let f = self.s.f32();
                self.bitcast(f, w)
            }
            Ty::S(Scalar::F16) => {
                let h = self.s.ty(TypeKey::Float(16));
                let h2 = self.s.vec(h, 2);
                let v = self.bitcast(h2, w);
                self.composite_elem(v, h, 0)
                    .unwrap_or_else(|| self.o(op::COMPOSITE_EXTRACT, h, &[v, 0]))
            }
            Ty::S(Scalar::Bool) => {
                let zero = self.uc(0);
                self.icmp(op::I_NOT_EQUAL, w, zero)
            }
            _ => return Err(no("not a 32-bit scalar")),
        })
    }

    /// The value as 16-bit or 32-bit little-endian chunks `(u32 id, bits)`.
    pub(super) fn chunks(&mut self, x: u32, ty: Ty) -> R<Vec<(u32, u32)>> {
        let u = self.s.u32();
        Ok(match ty {
            Ty::S(s) if s.bits() <= 32 && s != Scalar::Bool => vec![(self.bits32(x, ty)?, s.bits())],
            Ty::S(Scalar::U64 | Scalar::F64) => {
                let u2 = self.s.uvec(2);
                let v = self.bitcast(u2, x);
                let lo = self
                    .composite_elem(v, u, 0)
                    .unwrap_or_else(|| self.o(op::COMPOSITE_EXTRACT, u, &[v, 0]));
                let hi = self
                    .composite_elem(v, u, 1)
                    .unwrap_or_else(|| self.o(op::COMPOSITE_EXTRACT, u, &[v, 1]));
                vec![(lo, 32), (hi, 32)]
            }
            Ty::V(s, n) => {
                let et = self.scalar(s);
                let mut out = Vec::new();
                for i in 0..u32::from(n) {
                    let e = match self.composite_elem(x, et, i as usize) {
                        Some(e) => e,
                        None => self.o(op::COMPOSITE_EXTRACT, et, &[x, i]),
                    };
                    out.extend(self.chunks(e, Ty::S(s))?);
                }
                out
            }
            _ => return Err(no("value has no bit layout")),
        })
    }

    /// Pack chunks into whole `u32` words.
    pub(super) fn words(&mut self, chunks: &[(u32, u32)]) -> R<Vec<u32>> {
        let mut out = Vec::new();
        let mut cur: Option<(u32, u32)> = None;
        for &(c, bits) in chunks {
            match (cur, bits) {
                (None, 32) => out.push(c),
                (None, 16) => cur = Some((c, 16)),
                (Some((lo, 16)), 16) => {
                    let sh = self.uc(16);
                    let hi = self.uop(op::SHIFT_LEFT_LOGICAL, c, sh);
                    out.push(self.uop(op::BITWISE_OR, lo, hi));
                    cur = None;
                }
                _ => return Err(no("misaligned bit composition")),
            }
        }
        if cur.is_some() {
            return Err(no("misaligned bit composition"));
        }
        Ok(out)
    }

    /// A value of `ty` from whole `u32` words.
    pub(super) fn from_words(&mut self, w: &[u32], ty: Ty) -> R<u32> {
        self.from_words_opt(w, ty, false)
    }

    fn from_words_opt(&mut self, w: &[u32], ty: Ty, skip_construct: bool) -> R<u32> {
        let t = self.repr(ty)?;
        Ok(match ty {
            Ty::S(s) if s.bits() == 32 => self.from_bits32(w[0], ty)?,
            Ty::S(s) if s.bits() == 16 => self.from_bits32(w[0], ty)?,
            Ty::S(Scalar::U64 | Scalar::F64) => {
                let u2 = self.s.uvec(2);
                let v = self.composite_construct(u2, vec![w[0], w[1]]);
                self.bitcast(t, v)
            }
            Ty::V(s, n) => {
                let mut parts = Vec::new();
                let sh = self.uc(16);
                for i in 0..usize::from(n) {
                    let part = match s.bits() {
                        16 => {
                            let word = w[i / 2];
                            let p = if i % 2 == 1 {
                                self.uop(op::SHIFT_RIGHT_LOGICAL, word, sh)
                            } else {
                                word
                            };
                            self.from_bits32(p, Ty::S(s))?
                        }
                        32 => self.from_bits32(w[i], Ty::S(s))?,
                        64 => self.from_words(&w[2 * i..2 * i + 2], Ty::S(s))?,
                        _ => return Err(no("vector element width")),
                    };
                    parts.push(part);
                }
                self.composite_construct_opt(t, parts, skip_construct)
            }
            _ => return Err(no("value has no bit layout")),
        })
    }

    fn compose(&mut self, parts: &[(u32, Ty)], ty: Ty, skip_construct: bool) -> R<u32> {
        if let Ty::V(s, _) = ty
            && parts.iter().all(|&(_, t)| t == Ty::S(s))
        {
            let t = self.repr(ty)?;
            let ids: Vec<u32> = parts.iter().map(|p| p.0).collect();
            return Ok(self.composite_construct_opt(t, ids, skip_construct));
        }
        let mut chunks = Vec::new();
        for &(x, t) in parts {
            chunks.extend(self.chunks(x, t)?);
        }
        if ty.bits() == Some(16) {
            if chunks.len() != 1 {
                return Err(no("misaligned bit composition"));
            }
            return self.from_bits32(chunks[0].0, ty);
        }
        let w = self.words(&chunks)?;
        self.from_words_opt(&w, ty, skip_construct)
    }

    fn extract(&mut self, x: u32, src: Ty, index: u8, ty: Ty) -> R<u32> {
        let zpred = self.zero_pred_of(x);
        let res = if let Ty::V(s, n) = src
            && ty == Ty::S(s)
        {
            let t = self.repr(ty)?;
            let idx = usize::from(index);
            if let Some(e) = self.composite_elem(x, t, idx) {
                e
            } else if let Some((src_id, src_ty)) = self.src_of(x)
                && let Some(&TypeKey::Vector(se, m)) = self.s.key(src_ty)
                && m == u32::from(n)
                && self.is_word32(se)
                && self.is_word32(t)
                && let Some(e) = self.composite_elem(src_id, se, idx)
            {
                self.bitcast(t, e)
            } else {
                self.o(op::COMPOSITE_EXTRACT, t, &[x, u32::from(index)])
            }
        } else {
            let chunks = self.chunks(x, src)?;
            let part = ty.bits().ok_or_else(|| no("extract width"))?;
            let i = usize::from(index);
            if part == 16 {
                let all16 = chunks.iter().all(|c| c.1 == 16);
                let w = if all16 {
                    chunks[i].0
                } else {
                    let word = self.words(&chunks)?[i / 2];
                    if i % 2 == 1 {
                        let sh = self.uc(16);
                        self.uop(op::SHIFT_RIGHT_LOGICAL, word, sh)
                    } else {
                        word
                    }
                };
                self.from_bits32(w, ty)?
            } else {
                let words = self.words(&chunks)?;
                let n = (part / 32) as usize;
                let slice = words
                    .get(i * n..i * n + n)
                    .ok_or_else(|| no("extract out of range"))?
                    .to_vec();
                self.from_words(&slice, ty)?
            }
        };
        if let Some(p) = zpred {
            self.note_zero_when_false(res, p);
        }
        Ok(res)
    }

    /// Reinterpret bits, reusing the id when the carriers already agree.
    fn recast(&mut self, x: u32, src: Ty, ty: Ty) -> R<u32> {
        let (a, b) = (self.repr(src)?, self.repr(ty)?);
        if a == b {
            return Ok(x);
        }
        let array = |c: &Self, t: u32| matches!(c.s.key(t), Some(TypeKey::Array(..)));
        if self.exact_width(src)
            && self.exact_width(ty)
            && src.bits() == ty.bits()
            && !array(self, a)
            && !array(self, b)
        {
            return Ok(self.bitcast(b, x));
        }
        let chunks = self.chunks(x, src)?;
        if ty.bits() == Some(16) {
            return self.from_bits32(chunks[0].0, ty);
        }
        let w = self.words(&chunks)?;
        self.from_words(&w, ty)
    }

    pub(super) fn call_outlined(&mut self, key: HelperKey, args: &[u32]) -> R<u32> {
        let (f, ret) = self.helper(key)?;
        self.helpers.note_call(key);
        let mut a = vec![f];
        a.extend_from_slice(args);
        Ok(self.o(op::FUNCTION_CALL, ret, &a))
    }

    pub(super) fn call(&mut self, key: HelperKey, args: &[u32]) -> R<u32> {
        if self.native_alu()
            && let Some(r) = self.native_helper(key, args)
        {
            return Ok(r);
        }
        if self.relaxed() && key.inlines_relaxed() {
            self.helper_body(key, args)
        } else {
            self.call_outlined(key, args)
        }
    }

    /// A helper's result as native f32 ALU in an `NvObservation` entry body ([`Self::native_alu`]).
    fn native_helper(&mut self, key: HelperKey, p: &[u32]) -> Option<u32> {
        let (f, u) = (self.s.f32(), self.s.u32());
        Some(match key {
            HelperKey::F2H { rtz: false } => self.pack_f16_lo(p[0]),
            HelperKey::Pack(CvtOp::PackNorm { signed }) => {
                let v2 = self.s.vec(f, 2);
                let pair = self.o(op::COMPOSITE_CONSTRUCT, v2, &[p[0], p[1]]);
                self.g(if signed { GLSL_PACK_SNORM_2X16 } else { GLSL_PACK_UNORM_2X16 }, u, &[pair])
            }
            // `NMax(NaN, 0)` is already the guest's NaN-to-zero.
            HelperKey::Pack(CvtOp::PackU8) => {
                let (lo, hi) = (self.s.fc(0.0), self.s.fc(255.0));
                let r = self.g(glsl::ROUND_EVEN, f, &[p[0]]);
                let a = self.g(glsl::N_MAX, f, &[r, lo]);
                let a = self.g(glsl::N_MIN, f, &[a, hi]);
                let v = self.o(op::CONVERT_F_TO_U, u, &[a]);
                let (k3, k8) = (self.uc(3), self.uc(8));
                let b = self.uop(op::BITWISE_AND, p[1], k3);
                let sh = self.uop(op::I_MUL, b, k8);
                self.o(OP_BIT_FIELD_INSERT, u, &[p[2], v, sh, k8])
            }
            _ => return None,
        })
    }
}
