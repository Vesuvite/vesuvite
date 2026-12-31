mod cvt;
#[cfg(test)]
mod deopaque_tests;
mod dot2_mix;
#[cfg(test)]
mod eval_tests;
mod flush;
mod flush_facts;
mod fp16_64;
mod fp32;
#[cfg(test)]
mod half_unpack_tests;
#[cfg(test)]
mod h12_tests;
mod half_bits;
#[cfg(test)]
mod nv_input_ftz_tests;
#[cfg(test)]
mod nvobs_debloat_tests;
#[cfg(test)]
mod radv_trig_tests;
#[cfg(test)]
mod tests;
#[cfg(test)]
mod w216_tests;
#[cfg(test)]
mod w23_tests;

use super::PostCtx;
use super::fp_facts::{self, NvFloat};
use crate::v2::contracts::{EntryFp32Mode, FloatContract, Phase, V2Error, V2Options, refuse};
use crate::v2::host::{HostFpMode, HostLivenessOpts, HostModule, HostRemap, SliceOwner};
use crate::v2::ir::{
    Args, BoolOp, CmpOp, CvtOp, FpMode, FpOp, FxMap, HostOp, IntOp, NanPolicy, Op, Precision, Rounding, Scalar, Scale,
    Ty, Value, ValueId,
};
use crate::v2::pass::PassSpec;
pub(in crate::v2::opt::post) use fp16_64::comes_from_f32_narrow;
use flush_facts::FlushFacts;

#[allow(dead_code, reason = "wired into POST_PIPELINE in Wave B2a")]
pub(in crate::v2) const SPEC: PassSpec = PassSpec::required("post::fp_lower", Phase::Wave);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::v2) struct FpLowerConfig {
    pub entry_mode: EntryFp32Mode,
    pub contract: FloatContract,
    pub native_half: bool,
    pub radv_aco_exact: bool,
    /// [`crate::DriverFloats::half_rounding`]
    pub half_rounding: bool,
}

#[allow(dead_code, reason = "wired into POST_PIPELINE and tests in Wave B2a")]
impl FpLowerConfig {
    pub(in crate::v2) fn from_host_ctx(host: &HostModule, ctx: &PostCtx<'_>) -> Self {
        let entry_mode = match ctx.execution.fp32_mode {
            EntryFp32Mode::Unconstrained => host.lowering_meta.fp.entry_mode,
            mode => mode,
        };
        Self {
            entry_mode,
            contract: host.lowering_meta.fp.contract,
            native_half: false,
            radv_aco_exact: false,
            half_rounding: false,
        }
    }

    pub(in crate::v2) fn from_options(entry_mode: EntryFp32Mode, options: &V2Options) -> Self {
        Self {
            entry_mode,
            contract: options.float,
            native_half: options.target.profile.native_half(),
            radv_aco_exact: options.target.host_isa_rdna2_aco && options.float == FloatContract::Exact,
            half_rounding: options.driver_floats.half_rounding,
        }
    }

    pub(super) fn relaxed(self) -> bool {
        self.contract == FloatContract::NvObservation
    }

    pub(super) fn native_alu(self) -> bool {
        self.relaxed()
    }

    pub(super) fn radv_exact(self) -> bool {
        self.radv_aco_exact && !self.relaxed()
    }

    /// The host `v_sin`/`v_cos` runs in the guest's own f32 denormal mode.
    pub(super) fn radv_bare_trig(self) -> bool {
        self.radv_exact() && self.entry_mode != EntryFp32Mode::Unconstrained
    }

    pub(super) fn radv_aco_ftz32(self) -> bool {
        self.radv_exact() && self.entry_mode == EntryFp32Mode::FlushToZero
    }
}

#[allow(dead_code, reason = "wired into POST_PIPELINE in Wave B2a")]
pub(in crate::v2) fn run(host: &mut HostModule, ctx: &PostCtx<'_>) -> Result<HostRemap, V2Error> {
    let cfg = FpLowerConfig::from_host_ctx(host, ctx);
    run_with_config(host, ctx, cfg, None)
}

#[allow(dead_code, reason = "wired into POST_PIPELINE and tests in Wave B2a")]
pub(in crate::v2) fn run_with_config(
    host: &mut HostModule,
    ctx: &PostCtx<'_>,
    cfg: FpLowerConfig,
    nv: Option<&NvFloat>,
) -> Result<HostRemap, V2Error> {
    let old_len = host.module.values.len();
    let blocks = host.module.blocks.len();
    let had_f64 = host.lowering_meta.fp.had_f64_before_lower || fp_facts::module_has_f64(&host.module);
    host.lowering_meta.fp = HostFpMode {
        entry_mode: cfg.entry_mode,
        contract: cfg.contract,
        canonicalized: false,
        had_f64_before_lower: had_f64,
    };
    let unconstrained_nv = flush::unconstrained_nv(cfg.entry_mode, cfg.relaxed());
    if unconstrained_nv {
        flush::drop_input_ftz_in_nv(&mut host.module);
    }
    let owned_nv;
    let nv = match nv {
        Some(n) => n,
        None => {
            owned_nv = fp_facts::analyze_nv_float(&host.module, cfg.contract);
            &owned_nv
        }
    };
    if unconstrained_nv {
        flush::drop_root_input_ftz_in_nv(&mut host.module, nv);
    }
    let flush_facts = FlushFacts::of(&host.module, nv, cfg.entry_mode, cfg.relaxed(), cfg.radv_aco_ftz32());
    let live = live_set(host, ctx);
    let mut known_flushed = flush_facts.known;
    let subnormal_observed = flush_facts.subnormal_observed;
    let clamp_flushes = flush_facts.clamp_flushes;
    let legacy_flush_mask = flush_facts.legacy_flush_mask;
    let mut shared_ftz: Vec<Option<ValueId>> = vec![None; old_len];
    let mut shared_ftz_pos0: Vec<Option<ValueId>> = vec![None; old_len];
    let mut after_phi: Vec<Option<ValueId>> = vec![None; old_len];
    let mut after_def: Vec<Option<ValueId>> = vec![None; old_len];
    for i in 0..old_len {
        let pos_zero = if flush_facts.shared[i] {
            false
        } else if cfg.relaxed() && flush_facts.shared_pos0[i] {
            true
        } else {
            continue;
        };
        let src = ValueId(i as u32);
        let own = owner_of(host, src);
        let offset = host.module.values[i].offset;
        let is_phi = matches!(host.module.values[i].op, Op::Phi(_) | Op::DescriptorPhi(_));
        let nonneg = cfg.relaxed() && nv.is_known_nonneg(src);
        let ftz = super::alloc_value(
            host,
            Value {
                offset,
                ty: Ty::F32,
                op: Op::Host(HostOp::Ftz32 { value: src, inline: cfg.relaxed(), pos_zero, nonneg }),
                guard: None,
            },
            own,
        );
        known_flushed.push(true);
        if pos_zero {
            shared_ftz_pos0[i] = Some(ftz);
        } else {
            shared_ftz[i] = Some(ftz);
        }
        if is_phi {
            after_phi[i] = Some(ftz);
        } else {
            after_def[i] = Some(ftz);
        }
    }
    let mut cx = LowerCtx {
        host,
        cfg,
        nv,
        known_flushed,
        subnormal_observed,
        clamp_flushes,
        legacy_flush_mask,
        shared_ftz,
        shared_ftz_pos0,
        block_ftz: FxMap::default(),
        block_ftz_pos0: FxMap::default(),
        prefix: Vec::new(),
        cur_offset: 0,
        cur_owner: SliceOwner::Shared,
    };
    for bi in 0..blocks {
        let insts = std::mem::take(&mut cx.host.module.blocks[bi].instructions);
        let mut new_insts = Vec::with_capacity(insts.len());
        cx.block_ftz.clear();
        cx.block_ftz_pos0.clear();
        let mut idx = 0;
        let mut phi_flushes = Vec::new();
        while idx < insts.len() {
            let id = insts[idx];
            if !matches!(cx.host.module.values[id.index()].op, Op::Phi(_) | Op::DescriptorPhi(_)) {
                break;
            }
            new_insts.push(id);
            if let Some(ftz) = after_phi.get(id.index()).copied().flatten() {
                phi_flushes.push(ftz);
            }
            idx += 1;
        }
        new_insts.extend(phi_flushes);
        for &id in &insts[idx..] {
            let kind = match &cx.host.module.values[id.index()].op {
                Op::Fp(fop, args, mode) => Some(LowerKind::Fp(*fop, *args, *mode)),
                Op::Cvt(cop, args, mode) => Some(LowerKind::Cvt(*cop, *args, *mode)),
                Op::Bitcast(src) if cfg.relaxed() && cx.host.module.values[id.index()].ty == Ty::F32 => {
                    bit_sign_mod_source(cx.host, id, *src).map(|(f_src, abs, neg)| LowerKind::SignMod {
                        value: f_src,
                        abs,
                        neg,
                    })
                }
                _ => None,
            };
            if let Some(kind) = kind {
                let out = cx.host.module.values[id.index()].ty;
                let offset = cx.host.module.values[id.index()].offset;
                cx.cur_offset = offset;
                cx.cur_owner = owner_of(cx.host, id);
                cx.prefix.clear();
                let mark = cx.host.module.values.len();
                let res = match kind {
                    LowerKind::Fp(fop, args, mode) => lower_fp(&mut cx, id, fop, args.as_slice(), mode, out),
                    LowerKind::Cvt(cop, args, mode) => cvt::lower_cvt(&mut cx, id, cop, args.as_slice(), mode, out),
                    LowerKind::SignMod { value, abs, neg } => {
                        Ok(cx.emit(Ty::F32, Op::Host(HostOp::FpSignMod { value, abs, neg })))
                    }
                };
                match res {
                    Ok(res_id) => {
                        cx.finish_value(id, res_id);
                        new_insts.extend(cx.prefix.drain(..));
                        new_insts.push(id);
                    }
                    Err(err) => {
                        if !live.get(id.index()).copied().unwrap_or(false) {
                            cx.rollback(mark);
                            cx.host.module.values[id.index()].op = Op::Bits(0);
                            new_insts.push(id);
                        } else {
                            return Err(attach_refusal(err, offset));
                        }
                    }
                }
            } else {
                new_insts.push(id);
            }
            if let Some(ftz) = after_def.get(id.index()).copied().flatten() {
                new_insts.push(ftz);
            }
        }
        cx.host.module.blocks[bi].instructions = new_insts;
    }
    cx.host.lowering_meta.fp.canonicalized = true;
    let new_len = cx.host.module.values.len();
    if new_len == old_len {
        Ok(HostRemap::identity(old_len, blocks))
    } else {
        Ok(HostRemap::grown(old_len, new_len, blocks, blocks))
    }
}

enum LowerKind {
    Fp(FpOp, Args, FpMode),
    Cvt(CvtOp, Args, FpMode),
    SignMod { value: ValueId, abs: bool, neg: bool },
}

fn bit_sign_mod_source(host: &HostModule, id: ValueId, src: ValueId) -> Option<(ValueId, bool, bool)> {
    let m = &host.module;
    let v = m.values.get(id.index())?;
    if v.guard.is_some() {
        return None;
    }
    let mv = m.values.get(src.index())?;
    if mv.ty != Ty::U32 || mv.guard.is_some() {
        return None;
    }
    let Op::Int(kind @ (IntOp::And | IntOp::Xor), args) = &mv.op else {
        return None;
    };
    let &[a, b] = args.as_slice() else { return None };
    let (mask, abs, neg) = if *kind == IntOp::And {
        (0x7fff_ffffu64, true, false)
    } else {
        (0x8000_0000u64, false, true)
    };
    let is_mask = |x: ValueId| {
        m.values.get(x.index()).is_some_and(|kv| {
            kv.ty == Ty::U32 && kv.guard.is_none() && matches!(kv.op, Op::Bits(w) if w == mask)
        })
    };
    let u = if is_mask(b) { a } else if is_mask(a) { b } else { return None };
    let uv = m.values.get(u.index())?;
    if uv.guard.is_some() {
        return None;
    }
    let Op::Bitcast(f_src) = uv.op else { return None };
    let fv = m.values.get(f_src.index())?;
    if fv.ty != Ty::F32 {
        return None;
    }
    let dst_owner = owner_of(host, id);
    let src_owner = owner_of(host, f_src);
    if src_owner != SliceOwner::Shared && src_owner != dst_owner {
        return None;
    }
    Some((f_src, abs, neg))
}

fn lower_fp(
    cx: &mut LowerCtx<'_>,
    id: ValueId,
    fop: FpOp,
    args: &[ValueId],
    mode: FpMode,
    out: Ty,
) -> Result<ValueId, V2Error> {
    if matches!(fop, FpOp::DivScale { .. } | FpOp::DivFmas | FpOp::DivFixup | FpOp::TrigPreop) {
        return Err(refuse(Phase::Wave, "division-scaling float ops are not lowered"));
    }
    let rounding_free = matches!(
        fop,
        FpOp::Min
            | FpOp::Max
            | FpOp::Min3
            | FpOp::Max3
            | FpOp::Med3
            | FpOp::Cmp(_)
            | FpOp::Class
            | FpOp::Floor
            | FpOp::Ceil
            | FpOp::Trunc
            | FpOp::RoundEven
            | FpOp::FrexpMant
            | FpOp::FrexpExp
    );
    if mode.rounding != Rounding::NearestEven && !rounding_free {
        return Err(refuse(Phase::Wave, "directed rounding at an arithmetic site"));
    }
    match fop {
        FpOp::FmaMix(sel) => dot2_mix::lower_fma_mix(cx, id, args, mode, sel, out),
        FpOp::Dot2 { flush_half } => dot2_mix::lower_dot2(cx, id, args, mode, flush_half, out),
        _ => match mode.precision {
            Precision::Single => fp32::lower_fp32(cx, id, fop, args, mode, out),
            Precision::Half => fp16_64::lower_half(cx, id, fop, args, mode, out),
            Precision::PackedHalf => fp16_64::lower_packed_half(cx, id, fop, args, mode, out),
            Precision::Double => fp16_64::lower_double(cx, id, fop, args, mode, out),
        },
    }
}

fn attach_refusal(err: V2Error, offset: usize) -> V2Error {
    match err {
        V2Error::Refused(mut r) => {
            if r.offset.is_none() {
                r.offset = Some(offset);
            }
            if r.pass.is_none() {
                r.pass = Some(SPEC.name);
            }
            V2Error::Refused(r)
        }
        other => other,
    }
}

fn owner_of(host: &HostModule, v: ValueId) -> SliceOwner {
    host.origin_of(v).map_or(SliceOwner::Shared, |o| o.owner)
}

fn live_set(host: &HostModule, ctx: &PostCtx<'_>) -> Vec<bool> {
    let m = &host.module;
    let mut live = host.entry_liveness(HostLivenessOpts::LOWER_DESC, None);
    let quad = ctx.execution.quad_derivatives;
    let mut extra: Vec<ValueId> = super::anchors(host, ctx)
        .into_iter()
        .filter(|v| !live.get(v.index()).copied().unwrap_or(true))
        .collect();
    for (i, v) in m.values.iter().enumerate() {
        if live[i] {
            continue;
        }
        let extra_root = matches!(
            v.op,
            Op::Host(
                HostOp::VoteClear
                    | HostOp::VotePublish { .. }
                    | HostOp::VoteRead { .. }
                    | HostOp::ScratchStore { .. }
            )
        ) || (quad && v.op.uses_quad_derivatives(m.stage));
        if extra_root {
            extra.push(ValueId(i as u32));
        }
    }
    if !extra.is_empty() {
        let paired = !host.half_origin.is_empty();
        while let Some(v) = extra.pop() {
            if live.get_mut(v.index()).is_none_or(|slot| std::mem::replace(slot, true)) {
                continue;
            }
            host.for_each_inst_input(v, paired, |u| {
                if !live.get(u.index()).copied().unwrap_or(true) {
                    extra.push(u);
                }
            });
        }
    }
    live
}

pub(super) struct LowerCtx<'a> {
    pub(super) host: &'a mut HostModule,
    pub(super) cfg: FpLowerConfig,
    pub(super) nv: &'a NvFloat,
    known_flushed: Vec<bool>,
    subnormal_observed: Vec<bool>,
    clamp_flushes: Vec<bool>,
    legacy_flush_mask: FxMap<ValueId, u8>,
    shared_ftz: Vec<Option<ValueId>>,
    shared_ftz_pos0: Vec<Option<ValueId>>,
    block_ftz: FxMap<(ValueId, SliceOwner), ValueId>,
    block_ftz_pos0: FxMap<(ValueId, SliceOwner), ValueId>,
    prefix: Vec<ValueId>,
    cur_offset: usize,
    cur_owner: SliceOwner,
}

#[allow(dead_code, reason = "helpers shared with Wave 2 fp16_64/cvt lowering")]
impl LowerCtx<'_> {
    pub(super) fn ty(&self, v: ValueId) -> Ty {
        self.host.module.values[v.index()].ty
    }

    pub(super) fn const_u32(&self, mut v: ValueId) -> Option<u32> {
        for _ in 0..8 {
            let val = self.host.module.values.get(v.index())?;
            match val.op {
                Op::Bits(b) if matches!(val.ty, Ty::F32 | Ty::U32 | Ty::U16) => return Some(b as u32),
                Op::Bitcast(src) if matches!(val.ty, Ty::F32 | Ty::U32) => v = src,
                _ => return None,
            }
        }
        None
    }

    /// Computed from literals alone through casts and integer ops, so a driver can fold it.
    pub(super) fn is_literal(&self, v: ValueId) -> bool {
        let mut work = vec![v];
        for _ in 0..16 {
            let Some(v) = work.pop() else { return true };
            match &self.host.module.values[v.index()].op {
                Op::Bits(_) => {}
                Op::Bitcast(src) => work.push(*src),
                Op::Int(_, args) => work.extend(args.as_slice()),
                _ => return false,
            }
        }
        work.is_empty()
    }

    pub(super) fn is_normal_f32_const(&self, v: ValueId) -> bool {
        flush::is_normal_f32_const_in(&self.host.module, v)
    }

    pub(super) fn known_flushed(&self) -> &[bool] {
        &self.known_flushed
    }

    pub(super) fn is_known_flushed(&self, v: ValueId) -> bool {
        self.known_flushed.get(v.index()).copied().unwrap_or(false)
    }

    pub(super) fn subnormal_observed(&self, v: ValueId) -> bool {
        self.subnormal_observed.get(v.index()).copied().unwrap_or(false)
    }

    pub(super) fn clamp_flushes(&self, v: ValueId) -> bool {
        self.clamp_flushes.get(v.index()).copied().unwrap_or(false)
    }

    pub(super) fn legacy_flush_mask(&self, v: ValueId) -> u8 {
        self.legacy_flush_mask.get(&v).copied().unwrap_or(0)
    }

    pub(super) fn mark_flushed(&mut self, v: ValueId) {
        if let Some(slot) = self.known_flushed.get_mut(v.index()) {
            *slot = true;
        }
    }

    pub(super) fn emit(&mut self, ty: Ty, op: Op) -> ValueId {
        self.emit_with_owner(ty, op, self.cur_owner)
    }

    pub(super) fn emit_with_owner(&mut self, ty: Ty, op: Op, own: SliceOwner) -> ValueId {
        let id = super::alloc_value(self.host, Value { offset: self.cur_offset, ty, op, guard: None }, own);
        self.known_flushed.push(false);
        self.prefix.push(id);
        id
    }

    pub(super) fn bits(&mut self, ty: Ty, bits: u64) -> ValueId {
        let id = self.emit(ty, Op::Bits(bits));
        if matches!(ty, Ty::F32 | Ty::U32) && flush::non_subnormal(bits as u32) {
            self.mark_flushed(id);
        }
        id
    }

    pub(super) fn bitcast(&mut self, ty: Ty, v: ValueId) -> ValueId {
        let src_ty = self.ty(v);
        if src_ty == ty {
            return v;
        }
        let id = self.emit(ty, Op::Bitcast(v));
        if matches!(src_ty, Ty::F32 | Ty::U32) && matches!(ty, Ty::F32 | Ty::U32) && self.is_known_flushed(v) {
            self.mark_flushed(id);
        }
        id
    }

    pub(super) fn bits32(&mut self, v: ValueId) -> Result<ValueId, V2Error> {
        Ok(match self.ty(v) {
            Ty::U32 => v,
            Ty::F32 => self.bitcast(Ty::U32, v),
            Ty::F16 => {
                let z = self.bits(Ty::F16, 0);
                let pair = self.emit(Ty::F16X2, Op::Compose(vec![v, z]));
                self.bitcast(Ty::U32, pair)
            }
            Ty::U16 => {
                let z = self.bits(Ty::U16, 0);
                let pair = self.emit(Ty::U16X2, Op::Compose(vec![v, z]));
                self.bitcast(Ty::U32, pair)
            }
            Ty::BOOL => {
                let one = self.bits(Ty::U32, 1);
                let zero = self.bits(Ty::U32, 0);
                self.select(Ty::U32, v, one, zero)
            }
            _ => return Err(refuse(Phase::Wave, "not a 32-bit scalar")),
        })
    }

    pub(super) fn from_bits32(&mut self, w: ValueId, ty: Ty) -> Result<ValueId, V2Error> {
        Ok(match ty {
            Ty::U32 => w,
            Ty::F32 => self.bitcast(Ty::F32, w),
            Ty::F16 => {
                let pair = self.bitcast(Ty::F16X2, w);
                self.emit(Ty::F16, Op::Extract { value: pair, index: 0 })
            }
            Ty::U16 => self.emit(Ty::U16, Op::Extract { value: w, index: 0 }),
            Ty::BOOL => {
                let zero = self.bits(Ty::U32, 0);
                self.int(Ty::BOOL, IntOp::Cmp { op: CmpOp::Lg, signed: false }, &[w, zero])
            }
            _ => return Err(refuse(Phase::Wave, "not a 32-bit scalar")),
        })
    }

    pub(super) fn int(&mut self, ty: Ty, op: IntOp, args: &[ValueId]) -> ValueId {
        self.emit(ty, Op::Int(op, Args::new(args)))
    }

    pub(super) fn bool_and(&mut self, a: ValueId, b: ValueId) -> ValueId {
        self.emit(Ty::BOOL, Op::Host(HostOp::BoolLogic { op: BoolOp::And, lhs: a, rhs: Some(b) }))
    }

    pub(super) fn bool_or(&mut self, a: ValueId, b: ValueId) -> ValueId {
        self.emit(Ty::BOOL, Op::Host(HostOp::BoolLogic { op: BoolOp::Or, lhs: a, rhs: Some(b) }))
    }

    pub(super) fn bool_not(&mut self, a: ValueId) -> ValueId {
        self.emit(Ty::BOOL, Op::Host(HostOp::BoolLogic { op: BoolOp::Not, lhs: a, rhs: None }))
    }

    pub(super) fn canonical_mode(&self, precision: Precision, base: FpMode) -> FpMode {
        FpMode {
            precision,
            rounding: base.rounding,
            nan: base.nan,
            flush_input: false,
            flush_output: false,
            absolute: [false; 3],
            negate: [false; 3],
            negate_hi: [false; 3],
            scale: Scale::One,
            clamp: false,
            legacy: false,
            ieee: base.ieee,
            dx10_clamp: base.dx10_clamp,
        }
    }

    pub(super) fn canonical_mode_default(&self, precision: Precision) -> FpMode {
        FpMode {
            precision,
            rounding: Rounding::NearestEven,
            nan: NanPolicy::PreservePayload,
            flush_input: false,
            flush_output: false,
            absolute: [false; 3],
            negate: [false; 3],
            negate_hi: [false; 3],
            scale: Scale::One,
            clamp: false,
            legacy: false,
            ieee: true,
            dx10_clamp: true,
        }
    }

    pub(super) fn fp_clean(&mut self, ty: Ty, op: FpOp, args: &[ValueId], mode: FpMode) -> ValueId {
        let clean = self.canonical_mode(mode.precision, mode);
        self.emit(ty, Op::Fp(op, Args::new(args), clean))
    }

    pub(super) fn cvt_clean(&mut self, ty: Ty, op: CvtOp, args: &[ValueId], mode: FpMode) -> ValueId {
        let clean = self.canonical_mode(mode.precision, mode);
        self.emit(ty, Op::Cvt(op, Args::new(args), clean))
    }

    pub(super) fn select(&mut self, ty: Ty, cond: ValueId, yes: ValueId, no: ValueId) -> ValueId {
        let id = self.emit(ty, Op::Select { condition: cond, yes, no });
        if matches!(ty, Ty::F32 | Ty::U32) && self.is_known_flushed(yes) && self.is_known_flushed(no) {
            self.mark_flushed(id);
        }
        id
    }

    pub(super) fn emit_sign_bit_mods_u32(&mut self, x: ValueId, sign_bit: u32, abs: bool, neg: bool) -> ValueId {
        if !(abs || neg) {
            return x;
        }
        if let Some(mut w) = self.const_u32(x) {
            if abs {
                w &= !(1u32 << sign_bit);
            }
            if neg {
                w ^= 1u32 << sign_bit;
            }
            return self.bits(Ty::U32, u64::from(w));
        }
        let was_flushed = sign_bit == 31 && self.is_known_flushed(x);
        let mut r = x;
        if abs {
            let m = self.bits(Ty::U32, u64::from(!(1u32 << sign_bit)));
            r = self.int(Ty::U32, IntOp::And, &[r, m]);
        }
        if neg {
            let m = self.bits(Ty::U32, u64::from(1u32 << sign_bit));
            r = self.int(Ty::U32, IntOp::Xor, &[r, m]);
        }
        if was_flushed {
            self.mark_flushed(r);
        }
        r
    }

    pub(super) fn emit_f32_abs_neg(&mut self, x: ValueId, abs: bool, neg: bool) -> ValueId {
        if !(abs || neg) {
            return x;
        }
        if let Some(mut w) = self.const_u32(x) {
            if abs {
                w &= 0x7fff_ffff;
            }
            if neg {
                w ^= 0x8000_0000;
            }
            return self.bits(Ty::F32, u64::from(w));
        }
        let was_flushed = self.is_known_flushed(x);
        let r = if self.cfg.relaxed() {
            self.emit(Ty::F32, Op::Host(HostOp::FpSignMod { value: x, abs, neg }))
        } else {
            let b = self.bitcast(Ty::U32, x);
            let b = self.emit_sign_bit_mods_u32(b, 31, abs, neg);
            self.bitcast(Ty::F32, b)
        };
        if was_flushed {
            self.mark_flushed(r);
        }
        r
    }

    pub(super) fn bitcast_root(&self, mut v: ValueId) -> ValueId {
        for _ in 0..8 {
            let Some(val) = self.host.module.values.get(v.index()) else { break };
            if !matches!(val.ty, Ty::S(Scalar::F32 | Scalar::U32)) {
                break;
            }
            match val.op {
                Op::Bitcast(src)
                    if self
                        .host
                        .module
                        .values
                        .get(src.index())
                        .is_some_and(|s| matches!(s.ty, Ty::S(Scalar::F32 | Scalar::U32))) =>
                {
                    v = src;
                }
                _ => break,
            }
        }
        v
    }

    pub(super) fn is_nonneg_ftz(&self, x: ValueId, root: ValueId) -> bool {
        self.cfg.relaxed()
            && (self.nv.is_known_nonneg(x)
                || self.nv.is_known_nonneg(root)
                || self
                    .host
                    .module
                    .values
                    .get(x.index())
                    .is_some_and(|v| matches!(v.op, Op::Host(HostOp::FpSignMod { abs: true, neg: false, .. }))))
    }

    fn lookup_cached_ftz(&self, x: ValueId, root: ValueId, own: SliceOwner, pos_zero: bool) -> Option<ValueId> {
        if let Some(ftz) = self
            .shared_ftz
            .get(x.index())
            .copied()
            .flatten()
            .or_else(|| self.shared_ftz.get(root.index()).copied().flatten())
        {
            return Some(ftz);
        }
        if let Some(&r) = self.block_ftz.get(&(root, own)) {
            return Some(r);
        }
        if pos_zero {
            if let Some(ftz) = self
                .shared_ftz_pos0
                .get(x.index())
                .copied()
                .flatten()
                .or_else(|| self.shared_ftz_pos0.get(root.index()).copied().flatten())
            {
                return Some(ftz);
            }
            if let Some(&r) = self.block_ftz_pos0.get(&(root, own)) {
                return Some(r);
            }
        }
        None
    }

    fn has_free_ftz(&self, x: ValueId, kind: flush::FlushIn) -> bool {
        if kind == flush::FlushIn::None || self.is_known_flushed(x) || self.const_u32(x).is_some() {
            return true;
        }
        let root = self.bitcast_root(x);
        if self.is_known_flushed(root) {
            return true;
        }
        let own = owner_of(self.host, x);
        let pos_zero = kind == flush::FlushIn::PosZero && self.cfg.relaxed();
        self.lookup_cached_ftz(x, root, own, pos_zero).is_some()
    }

    fn emit_ftz32_inner(&mut self, x: ValueId, mut pos_zero: bool, nonneg_hint: bool) -> ValueId {
        if pos_zero && !self.cfg.relaxed() {
            pos_zero = false;
        }
        if self.is_known_flushed(x) {
            return x;
        }
        if let Some(w) = self.const_u32(x) {
            let flushed = if flush::non_subnormal(w) {
                w
            } else if pos_zero {
                0
            } else {
                w & 0x8000_0000
            };
            if flushed == w && self.ty(x) == Ty::F32 {
                self.mark_flushed(x);
                return x;
            }
            return self.bits(Ty::F32, u64::from(flushed));
        }
        let root = self.bitcast_root(x);
        if self.is_known_flushed(root) {
            self.mark_flushed(x);
            return x;
        }
        let own = owner_of(self.host, x);
        // Reuse an already materialized sign-preserving FTZ when available.
        if let Some(ftz) = self.lookup_cached_ftz(x, root, own, pos_zero) {
            return ftz;
        }
        let nonneg = self.cfg.relaxed() && (nonneg_hint || self.is_nonneg_ftz(x, root));
        let inline = pos_zero || self.cfg.relaxed();
        let r = self.emit_with_owner(
            Ty::F32,
            Op::Host(HostOp::Ftz32 { value: x, inline, pos_zero, nonneg }),
            own,
        );
        self.mark_flushed(r);
        if pos_zero {
            self.block_ftz_pos0.insert((root, own), r);
        } else {
            self.block_ftz.insert((root, own), r);
        }
        r
    }

    pub(super) fn emit_ftz32(&mut self, x: ValueId) -> ValueId {
        self.emit_ftz32_inner(x, false, false)
    }

    pub(super) fn emit_ftz32_pos0(&mut self, x: ValueId) -> ValueId {
        self.emit_ftz32_inner(x, true, false)
    }

    pub(super) fn emit_ftz32_out(&mut self, x: ValueId, pos_zero: bool, nonneg_hint: bool) -> ValueId {
        self.emit_ftz32_inner(x, pos_zero, nonneg_hint)
    }

    fn emit_ftz32_kind(&mut self, x: ValueId, kind: flush::FlushIn) -> ValueId {
        match kind {
            flush::FlushIn::None => x,
            flush::FlushIn::Signed => self.emit_ftz32(x),
            flush::FlushIn::PosZero => self.emit_ftz32_pos0(x),
        }
    }

    fn finish_value(&mut self, id: ValueId, res: ValueId) {
        if res == id {
            return;
        }
        let res_flushed = self.is_known_flushed(res);
        // Move a fresh tail op directly into id so canonical ops allocate zero extra values or bitcasts.
        let can_inline = self.prefix.last() == Some(&res)
            && res.index() + 1 == self.host.module.values.len()
            && self.host.module.values[res.index()].ty == self.host.module.values[id.index()].ty
            && owner_of(self.host, res) == owner_of(self.host, id);
        if can_inline {
            self.prefix.pop();
            let val = self.host.module.values.pop().expect("checked non-empty");
            if !self.host.half_origin.is_empty() {
                self.host.half_origin.pop();
            }
            if !self.host.mem_meta.desc_repr.is_empty() {
                self.host.mem_meta.desc_repr.pop();
            }
            if !self.host.mem_meta.desc_flags.is_empty() {
                self.host.mem_meta.desc_flags.pop();
            }
            self.known_flushed.pop();
            if matches!(val.op, Op::Host(HostOp::Ftz32 { .. })) {
                for v in self.block_ftz.values_mut() {
                    if *v == res {
                        *v = id;
                    }
                }
                for v in self.block_ftz_pos0.values_mut() {
                    if *v == res {
                        *v = id;
                    }
                }
            }
            self.host.module.values[id.index()].op = val.op;
        } else {
            self.host.module.values[id.index()].op = Op::Bitcast(res);
        }
        if res_flushed {
            self.mark_flushed(id);
        }
    }

    fn rollback(&mut self, mark: usize) {
        self.host.module.values.truncate(mark);
        if !self.host.half_origin.is_empty() {
            self.host.half_origin.truncate(mark);
        }
        if !self.host.mem_meta.desc_repr.is_empty() {
            self.host.mem_meta.desc_repr.truncate(mark);
        }
        if !self.host.mem_meta.desc_flags.is_empty() {
            self.host.mem_meta.desc_flags.truncate(mark);
        }
        self.known_flushed.truncate(mark);
        self.prefix.clear();
        self.block_ftz.retain(|_, v| v.index() < mark);
        self.block_ftz_pos0.retain(|_, v| v.index() < mark);
    }
}
