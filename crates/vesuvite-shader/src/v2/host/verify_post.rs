use super::{
    DescFlags, DescRepr, HostLivenessOpts, HostModule, MemEmitPlan, RelaxedView, ViewFacts, addressable_constants, addressed_byte,
    constant_views::constant_view, early_loads::plain_raw_load, unshifted_load,
};
use crate::v2::cfg::{Dominance, StructuredNode, Terminator};
use crate::ResourceType;
use crate::v2::contracts::{FloatContract, Phase, V2Error, refuse};
use crate::v2::ir::{
    Address, CvtOp, DescKind, DescriptorArm, FpHelperKind, FpOp, FxSet, HalfHelperOp, HandleKey, HostOp,
    ImageOp, ImageShape, IoOp, MaskOp, MemAccess, MemOp, MemSpace, Module, Op, Precision,
    ResourceProvenance, Rounding, Scalar, Scale, Ty, ValueId,
};
use crate::v2::schedule::every_descriptor_leaf;

pub(in crate::v2) fn mem_writes_buffer(m: &Module, a: &MemAccess) -> bool {
    let writes = matches!(a.op, MemOp::Store | MemOp::Atomic { .. } | MemOp::Image(ImageOp::Store { .. }));
    if !writes {
        return false;
    }
    match a.space {
        MemSpace::Buffer | MemSpace::Global | MemSpace::Scalar | MemSpace::Flat => true,
        MemSpace::Image => !a.descriptor.is_some_and(|d| {
            m.values.get(d.index()).is_some_and(|v| matches!(v.ty, Ty::Desc(DescKind::Image(_))))
        }),
        MemSpace::Lds | MemSpace::Private | MemSpace::Gds | MemSpace::CodeConst => false,
    }
}

/// A plain raw load of declared constant buffers only: D3D12 forbids writing them while bound, so it needs no view of the
/// module's own writes. Once `lower_desc` drops the descriptor, its leaves are no longer checked.
pub(in crate::v2) fn constant_load(m: &Module, a: &MemAccess) -> bool {
    let constant = |p: &ResourceProvenance| {
        matches!(
            p,
            ResourceProvenance::Root { kind: ResourceType::Cbv, .. }
                | ResourceProvenance::Table { kind: ResourceType::Cbv, .. }
                | ResourceProvenance::Heap { kind: ResourceType::Cbv, .. }
        )
    };
    plain_raw_load(a)
        && !a.flags.inferred_kind
        && a.descriptor.is_none_or(|d| every_descriptor_leaf(m, d, constant))
}

impl HostModule {
    pub(in crate::v2) fn has_immutable_cbv(&self, a: &MemAccess) -> bool {
        let immutable = |id: ValueId| {
            self.mem_meta.desc_flags.get(id.index()).is_some_and(|f| f.contains(DescFlags::IMMUTABLE_CBV))
        };
        a.descriptor.is_some_and(immutable)
            || matches!(a.address, Address::BufferSlot { slot: view, .. } | Address::Pointer { address: view, .. } if immutable(view))
    }

    /// A load by address reads one fixed place of declared constants, before `lower_desc` by its entry and afterwards by an address
    /// flagged as theirs, and once predicates are lowered it runs in every lane.
    fn addressed_constants(&self, a: &MemAccess, plan: MemEmitPlan) -> bool {
        let named = match a.address {
            Address::Pointer { address, .. } => {
                let constants = self.mem_meta.desc_flags[address.index()].contains(DescFlags::READ_ONLY.union(DescFlags::SHIFT_ZERO));
                constants && a.descriptor.is_none() && !a.flags.inferred_kind && plain_raw_load(a) && addressed_byte(a).is_some()
            }
            _ => addressable_constants(&self.module, a),
        };
        let no_view = plan.relaxed_view.is_none() && !plan.ssbo_ro && !plan.uses_rba2() && plan.wide_width == 0 && !plan.already_guarded;
        named && no_view && (a.guard.is_none() || !self.lowering_meta.predicates_lowered)
    }

    /// `id` loads through a slot no UAV leaf reaches and still meets the obligation of `view`.
    fn relaxed_view_holds(&self, id: ValueId, view: RelaxedView, facts: &ViewFacts) -> bool {
        let Op::Mem(a) = &self.module.values[id.index()].op else { return false };
        let slot = match a.address {
            Address::BufferSlot { slot, .. } => Some(slot),
            _ => a.descriptor,
        };
        slot.is_some_and(|s| self.slot_holds(s, DescFlags::READ_ONLY)) && facts.admits(&self.module, id, a, view)
    }

    /// The module writes a buffer from now on: takes back what rests on there being no such write.
    pub(in crate::v2) fn note_buffer_writes(&mut self) {
        if std::mem::take(&mut self.mem_meta.read_only_buffers) {
            let writable = |id: &ValueId| match &self.module.values[id.index()].op {
                Op::Mem(a) => a.space != MemSpace::CodeConst && !self.has_immutable_cbv(a),
                _ => false,
            };
            let late: Vec<ValueId> = self.mem_meta.mem_plan.iter().filter(|(id, p)| p.ssbo_ro && writable(id)).map(|(&id, _)| id).collect();
            for id in late {
                self.mem_meta.mem_plan.entry(id).and_modify(|p| p.ssbo_ro = false);
            }
            let flags = &self.mem_meta.desc_flags;
            for v in &mut self.module.values {
                if let Op::Host(HostOp::BufferLen { slot, ro }) = &mut v.op {
                    *ro &= flags[slot.index()].contains(DescFlags::IMMUTABLE_CBV);
                }
            }
        }
        self.refresh_relaxed_views();
    }

    /// Clears `relaxed_view` where a pass that moved or merged loads took its proof away.
    pub(in crate::v2) fn refresh_relaxed_views(&mut self) {
        let facts = ViewFacts::of(self);
        let planned = self.mem_meta.mem_plan.iter().filter_map(|(&id, p)| Some((id, p.relaxed_view?)));
        let late: Vec<ValueId> = planned
            .filter(|&(id, view)| view != RelaxedView::Constant && !self.relaxed_view_holds(id, view, &facts))
            .map(|(id, _)| id)
            .collect();
        for id in late {
            self.mem_meta.mem_plan.entry(id).and_modify(|p| p.relaxed_view = None);
        }
    }

    /// `id` is flagged `flag`, the constant null slot of an out-of-bounds read, or a choice between such slots.
    fn slot_holds(&self, id: ValueId, flag: DescFlags) -> bool {
        let (mut seen, mut work) = (FxSet::default(), vec![id]);
        while let Some(x) = work.pop() {
            if !seen.insert(x) || self.mem_meta.desc_flags.get(x.index()).is_some_and(|f| f.contains(flag)) {
                continue;
            }
            match self.module.values.get(x.index()).map(|v| &v.op) {
                Some(Op::Bits(_)) => {}
                Some(Op::Select { yes, no, .. }) => work.extend([*yes, *no]),
                Some(Op::Phi(arms)) => work.extend(arms.iter().map(|&(_, a)| a)),
                // A record's word says nothing about its view by itself: whoever made it flagged it above, and the slot cut from it.
                Some(Op::Host(HostOp::PushWord { .. } | HostOp::TableWord { .. } | HostOp::HeapWord { .. } | HostOp::HostBlockAddress { .. })) => return false,
                _ => return false,
            }
        }
        true
    }

    /// The raw robust load `id` reads a declared constant buffer, by its descriptor or, once `lower_desc` drops that, by its slot's flag.
    fn loads_unshifted(&self, id: ValueId, plan: MemEmitPlan) -> bool {
        let Op::Mem(a) = &self.module.values[id.index()].op else { return false };
        plan.uses_rba2()
            && !a.flags.tfe
            && !a.flags.lwe
            && match a.address {
                Address::BufferSlot { slot, .. } => {
                    a.op == MemOp::Load && !a.flags.inferred_kind && self.slot_holds(slot, DescFlags::SHIFT_ZERO)
                }
                _ => unshifted_load(&self.module, a),
            }
    }

    pub(super) fn verify_mem_meta(&self) -> Result<(), V2Error> {
        if !self.mem_meta.sealed {
            return Ok(());
        }
        let n = self.module.values.len();
        if self.mem_meta.desc_repr.len() != n || self.mem_meta.desc_flags.len() != n {
            return Err(refuse(Phase::Wave, "host mem_meta table length mismatch"));
        }
        if self.mem_meta.read_only_buffers
            && self.module.values.iter().any(|v| matches!(&v.op, Op::Mem(a) if mem_writes_buffer(&self.module, a)))
        {
            return Err(refuse(Phase::Wave, "read_only_buffers set on module with buffer writes"));
        }
        let has_flag = |id: ValueId, flag: DescFlags| {
            self.mem_meta.desc_flags.get(id.index()).is_some_and(|f| f.contains(flag))
        };
        let facts = ViewFacts::of(self);
        for (&vid, plan) in &self.mem_meta.mem_plan {
            let Some(v) = self.module.values.get(vid.index()) else {
                return Err(refuse(Phase::Wave, "mem_plan value out of bounds"));
            };
            if plan.by_address && !matches!(&v.op, Op::Mem(a) if self.addressed_constants(a, *plan)) {
                return Err(refuse(Phase::Wave, "load by address of what is not constants at a fixed offset"));
            }
            if plan.ssbo_ro
                && let Op::Mem(a) = &v.op
                && !self.mem_meta.read_only_buffers
                && !self.has_immutable_cbv(a)
                && a.space != MemSpace::CodeConst
            {
                return Err(refuse(Phase::Wave, "ssbo_ro plan on writable buffer access"));
            }
            let slot_load = matches!(&v.op, Op::Mem(a) if match a.address {
                Address::BufferSlot { .. } => true,
                _ => a.descriptor.is_some_and(|d| self.mem_meta.desc_repr[d.index()] == Some(DescRepr::Slot)),
            });
            if (plan.rows && !plan.by_address || (slot_load && plan.wide_width != 0)) && !self.loads_unshifted(vid, *plan) {
                return Err(refuse(Phase::Wave, "vec4 plan on a view that may start off 16 bytes"));
            }
            if plan.relaxed_view.is_some_and(|view| !self.relaxed_view_holds(vid, view, &facts)) {
                return Err(refuse(Phase::Wave, "relaxed view plan on an access that may see the module's writes"));
            }
        }
        for (vi, v) in self.module.values.iter().enumerate() {
            let id = ValueId(vi as u32);
            if matches!(v.ty, Ty::Desc(_)) && has_flag(id, DescFlags::SHIFT_ZERO) && !constant_view(&self.module, id) {
                return Err(refuse(Phase::Wave, "zero shift on a view that is not a constant buffer"));
            }
        }
        let mut mixed_joins = Vec::new();
        for (vi, v) in self.module.values.iter().enumerate() {
            match &v.op {
                Op::Host(HostOp::BufferLen { slot, ro: true }) => {
                    if !self.mem_meta.read_only_buffers && !has_flag(*slot, DescFlags::IMMUTABLE_CBV) {
                        return Err(refuse(Phase::Wave, "read-only BufferLen on writable buffer slot"));
                    }
                }
                Op::Host(HostOp::BindHandle { slot, key }) => {
                    let (want, storage, depth) = match *key {
                        HandleKey::Image { dim, arrayed, msaa, storage, depth, .. } => {
                            (Ty::Desc(DescKind::Image(ImageShape { dim, arrayed, msaa })), storage, depth)
                        }
                        HandleKey::TypedBuffer { storage, .. } => (Ty::Desc(DescKind::TypedBuffer), storage, false),
                        HandleKey::Sampler => (Ty::Desc(DescKind::Sampler), false, false),
                    };
                    if v.ty != want || (depth && storage) {
                        return Err(refuse(Phase::Wave, "BindHandle key disagrees with descriptor type"));
                    }
                    if storage && (self.mem_meta.desc_flags[vi].contains(DescFlags::ATOMIC64_IMG) || has_flag(*slot, DescFlags::ATOMIC64_IMG)) {
                        return Err(refuse(Phase::Wave, "storage BindHandle on ATOMIC64_IMG descriptor"));
                    }
                }
                Op::DescriptorPhi(_) | Op::Phi(_) | Op::Select { .. } if matches!(v.ty, Ty::Desc(_)) => {
                    let (mut want, mut mixed) = (self.mem_meta.desc_repr[vi], false);
                    let mut check = |a: ValueId| {
                        if let Some(r) = self.mem_meta.desc_repr.get(a.index()).copied().flatten()
                            && want.replace(r).is_some_and(|old| old != r)
                        {
                            mixed = true;
                        }
                    };
                    match &v.op {
                        Op::DescriptorPhi(arms) => arms.iter().for_each(|(_, arm)| if let DescriptorArm::Bound(b) = arm { check(*b); }),
                        Op::Phi(arms) => arms.iter().for_each(|(_, b)| check(*b)),
                        Op::Select { yes, no, .. } => { check(*yes); check(*no); }
                        _ => {}
                    }
                    if mixed { mixed_joins.push(vi); }
                }
                _ => {}
            }
        }
        let live = self.entry_liveness(HostLivenessOpts::DESC_VERIFY, None);
        if mixed_joins.into_iter().any(|vi| live[vi]) {
            return Err(refuse(Phase::Wave, "root and bindless descriptors meet at one join"));
        }
        for (vi, v) in self.module.values.iter().enumerate() {
            if !live[vi] {
                continue;
            }
            if matches!(v.ty, Ty::Desc(_))
                && self.mem_meta.desc_repr[vi].is_none()
                && !matches!(v.op, Op::Host(HostOp::SlotDesc { .. }))
            {
                return Err(refuse(Phase::Wave, "live descriptor missing desc_repr"));
            }
            if matches!(v.op, Op::Mem(_)) && !self.mem_meta.mem_plan.contains_key(&ValueId(vi as u32)) {
                return Err(refuse(Phase::Wave, "live memory op missing mem_plan"));
            }
            if self.lowering_meta.desc_lowered
                && matches!(
                    v.op,
                    Op::Descriptor(
                        ResourceProvenance::Root { .. }
                            | ResourceProvenance::Table { .. }
                            | ResourceProvenance::Heap { .. }
                    )
                )
            {
                return Err(refuse(Phase::Wave, "unlowered descriptor survived descriptor lowering"));
            }
        }
        Ok(())
    }

    pub(super) fn verify_fp_canonical(&self) -> Result<(), V2Error> {
        if !self.lowering_meta.fp.canonicalized {
            return Ok(());
        }
        for v in &self.module.values {
            if !self.lowering_meta.fp.had_f64_before_lower && v.ty.scalar() == Some(Scalar::F64) {
                return Err(refuse(Phase::Wave, "spurious f64 introduced during host lowering"));
            }
            if let Op::Fp(_, _, mode) | Op::Cvt(_, _, mode) = v.op {
                let ok = mode.absolute == [false; 3]
                    && mode.negate == [false; 3]
                    && mode.negate_hi == [false; 3]
                    && mode.scale == Scale::One
                    && !mode.clamp
                    && !mode.legacy
                    && !mode.flush_input
                    && !mode.flush_output;
                if !ok {
                    return Err(refuse(Phase::Wave, "non-canonical fp mode after fp canonicalization"));
                }
            }
            match v.op {
                Op::Fp(fop, args, mode) => {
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
                        return Err(refuse(Phase::Wave, "non-canonical fp rounding after fp canonicalization"));
                    }
                    let legal = match mode.precision {
                        Precision::Single => {
                            matches!(
                                fop,
                                FpOp::Add
                                    | FpOp::Sub
                                    | FpOp::Mul
                                    | FpOp::Fma
                                    | FpOp::Min
                                    | FpOp::Max
                                    | FpOp::Cmp(_)
                                    | FpOp::FrexpExp
                                    | FpOp::FrexpMant
                                    | FpOp::Rcp
                                    | FpOp::RcpIflag
                                    | FpOp::Rsq
                                    | FpOp::Sqrt
                                    | FpOp::Log2
                                    | FpOp::Exp2
                                    | FpOp::Floor
                                    | FpOp::Ceil
                                    | FpOp::Trunc
                                    | FpOp::RoundEven
                                    | FpOp::Ldexp
                            ) || (self.lowering_meta.fp.contract == FloatContract::NvObservation
                                && matches!(fop, FpOp::Sin | FpOp::Cos))
                        }
                        Precision::Half => matches!(
                            fop,
                            FpOp::Add
                                | FpOp::Sub
                                | FpOp::Mul
                                | FpOp::Fma
                                | FpOp::Min
                                | FpOp::Max
                                | FpOp::Floor
                                | FpOp::Ceil
                                | FpOp::Trunc
                                | FpOp::RoundEven
                                | FpOp::Cmp(_)
                                | FpOp::Rcp
                                | FpOp::RcpIflag
                                | FpOp::Rsq
                                | FpOp::Sqrt
                                | FpOp::Log2
                                | FpOp::Exp2
                        ),
                        Precision::PackedHalf => {
                            v.ty == Ty::F16X2
                                && args.as_slice().iter().all(|&a| {
                                    self.module.values.get(a.index()).is_some_and(|av| av.ty == Ty::F16X2)
                                })
                                && matches!(
                                    fop,
                                    FpOp::Add | FpOp::Sub | FpOp::Mul | FpOp::Fma | FpOp::Min | FpOp::Max
                                )
                        }
                        Precision::Double => matches!(
                            fop,
                            FpOp::Add
                                | FpOp::Sub
                                | FpOp::Mul
                                | FpOp::Fma
                                | FpOp::Min
                                | FpOp::Max
                                | FpOp::Floor
                                | FpOp::Ceil
                                | FpOp::Trunc
                                | FpOp::RoundEven
                                | FpOp::Sqrt
                                | FpOp::Rcp
                                | FpOp::Rsq
                                | FpOp::Ldexp
                                | FpOp::Cmp(_)
                        ),
                    };
                    if !legal {
                        return Err(refuse(Phase::Wave, "unlowered float op after fp canonicalization"));
                    }
                }
                Op::Cvt(cop, args, _) => {
                    let src = args.as_slice().first().and_then(|id| self.module.values.get(id.index())).map(|av| av.ty);
                    let out = v.ty;
                    let legal = match cop {
                        CvtOp::FromHalfBits | CvtOp::FromNorm { .. } => false,
                        CvtOp::Float => matches!(
                            (src, out),
                            (Some(Ty::F16), Ty::F32)
                                | (Some(Ty::F32), Ty::F16)
                                | (Some(Ty::F32), Ty::F64)
                                | (Some(Ty::F64), Ty::F32)
                        ),
                        CvtOp::ToInt { .. } => matches!(src, Some(Ty::F32 | Ty::F64)),
                        CvtOp::FromInt { .. } => matches!(out, Ty::F32 | Ty::F64),
                        CvtOp::FromByte(_) | CvtOp::FromNibbleOffset => out == Ty::F32,
                        CvtOp::PackRtz | CvtOp::PackNorm { .. } | CvtOp::PackInt { .. } | CvtOp::PackU8 => true,
                    };
                    if !legal {
                        return Err(refuse(Phase::Wave, "unlowered cvt op after fp canonicalization"));
                    }
                }
                _ => {}
            }
        }
        Ok(())
    }

    pub(super) fn verify_fp_host_op(&self, ty: Ty, host: HostOp) -> Result<(), V2Error> {
        let val_ty = |id: ValueId| self.module.values.get(id.index()).map(|v| v.ty);
        let all_ty = |args: &[ValueId], pred: fn(Ty) -> bool| {
            args.iter().all(|&id| val_ty(id).is_some_and(pred))
        };
        let ok = match host {
            HostOp::Ftz32 { value, pos_zero, nonneg, .. } => {
                ty == Ty::F32
                    && val_ty(value) == Some(Ty::F32)
                    && (!(pos_zero || nonneg) || self.lowering_meta.fp.contract == FloatContract::NvObservation)
            }
            HostOp::FpSignMod { value, abs, neg } => {
                ty == Ty::F32
                    && val_ty(value) == Some(Ty::F32)
                    && (abs || neg)
                    && self.lowering_meta.fp.contract == FloatContract::NvObservation
            }
            HostOp::Clamp01 { value, flush_subnorm, .. } => {
                val_ty(value) == Some(ty)
                    && matches!(ty, Ty::F16 | Ty::F16X2 | Ty::F32 | Ty::F64)
                    && (!flush_subnorm || ty == Ty::F32)
            }
            HostOp::Dot2Helper { a, b, acc, .. } => {
                ty == Ty::F32
                    && val_ty(a) == Some(Ty::F16X2)
                    && val_ty(b) == Some(Ty::F16X2)
                    && val_ty(acc) == Some(Ty::F32)
            }
            HostOp::FpHelper { kind, args } => {
                let a = args.as_slice();
                match kind {
                    FpHelperKind::LegacyMul(_) => {
                        a.len() == 2 && all_ty(a, |t| t == Ty::F32) && ty == Ty::F32
                    }
                    FpHelperKind::LegacyMad { .. } => {
                        a.len() == 3 && all_ty(a, |t| t == Ty::F32) && ty == Ty::F32
                    }
                    FpHelperKind::CubeId
                    | FpHelperKind::CubeSc
                    | FpHelperKind::CubeTc
                    | FpHelperKind::CubeMa => {
                        a.len() == 3
                            && all_ty(a, |t| matches!(t, Ty::U32 | Ty::F32))
                            && matches!(ty, Ty::U32 | Ty::F32)
                    }
                    FpHelperKind::Class32 => {
                        a.len() == 1 && all_ty(a, |t| t == Ty::U32) && ty == Ty::U32
                    }
                    FpHelperKind::Class16 => {
                        a.len() == 1 && all_ty(a, |t| matches!(t, Ty::U32 | Ty::F16)) && ty == Ty::U32
                    }
                    FpHelperKind::FmaMix { .. } => {
                        a.len() == 3
                            && all_ty(a, |t| t == Ty::U32)
                            && matches!(ty, Ty::U32 | Ty::F32 | Ty::F16)
                    }
                    FpHelperKind::Rcp32
                    | FpHelperKind::Rsq32
                    | FpHelperKind::Sqrt32
                    | FpHelperKind::Log2_32
                    | FpHelperKind::Trig32 { .. } => {
                        a.len() == 1 && all_ty(a, |t| t == Ty::F32) && ty == Ty::F32
                    }
                    FpHelperKind::TrigTurns { .. } => {
                        self.lowering_meta.fp.contract == FloatContract::Exact
                            && a.len() == 1
                            && val_ty(a[0]) == Some(ty)
                            && matches!(ty, Ty::F32 | Ty::F16)
                    }
                    FpHelperKind::H2F | FpHelperKind::HalfBitsToF32 | FpHelperKind::UnpackRounded => {
                        a.len() == 1 && all_ty(a, |t| matches!(t, Ty::U32 | Ty::F16)) && ty == Ty::F32
                    }
                    FpHelperKind::NormToF32 { .. } => a.len() == 1 && all_ty(a, |t| t == Ty::U32) && ty == Ty::F32,
                    FpHelperKind::F2H { .. } => {
                        a.len() == 1 && all_ty(a, |t| t == Ty::F32) && matches!(ty, Ty::F16 | Ty::U32)
                    }
                    FpHelperKind::F64ToF32 { .. } => {
                        a.len() == 1 && all_ty(a, |t| t == Ty::F64) && ty == Ty::F32
                    }
                    FpHelperKind::Half { op, .. } => {
                        let n = match op {
                            HalfHelperOp::Fma | HalfHelperOp::Mad => 3,
                            HalfHelperOp::Add
                            | HalfHelperOp::Sub
                            | HalfHelperOp::Mul
                            | HalfHelperOp::Min
                            | HalfHelperOp::Max => 2,
                            HalfHelperOp::Rcp
                            | HalfHelperOp::Rsq
                            | HalfHelperOp::Sqrt
                            | HalfHelperOp::Exp2
                            | HalfHelperOp::Log2
                            | HalfHelperOp::Sin
                            | HalfHelperOp::Cos
                            | HalfHelperOp::Floor
                            | HalfHelperOp::Ceil
                            | HalfHelperOp::Trunc
                            | HalfHelperOp::RoundEven
                            | HalfHelperOp::Fract => 1,
                        };
                        a.len() == n
                            && all_ty(a, |t| matches!(t, Ty::F16 | Ty::U32))
                            && matches!(ty, Ty::F16 | Ty::U32)
                    }
                }
            }
            _ => true,
        };
        if !ok {
            return Err(refuse(Phase::Wave, "malformed host op"));
        }
        Ok(())
    }

    pub(super) fn verify_guards(&self) -> Result<(), V2Error> {
        let m = &self.module;
        if self.lowering_meta.predicates_lowered {
            for (i, v) in m.values.iter().enumerate() {
                match &v.op {
                    Op::Mask(MaskOp::LaneBit, _) => {
                        return Err(refuse(Phase::Wave, "MaskOp::LaneBit survived predicate lowering"));
                    }
                    Op::Mem(a) => {
                        let id = ValueId(i as u32);
                        if self.mem_meta.mem_plan.get(&id).is_some_and(|p| p.already_guarded) { continue; }
                        if !self.is_lowered_serial_effect(id) && !v.op.traits().wave_level && v.guard.is_some() {
                            return Err(refuse(Phase::Wave, "value guard survived predicate lowering on Mem"));
                        }
                        if let Some(g) = a.guard && m.values.get(g.index()).is_none_or(|gv| gv.ty != Ty::BOOL) {
                            return Err(refuse(Phase::Wave, "Mem guard is not Ty::BOOL"));
                        }
                    }
                    Op::Io(io) => {
                        let id = ValueId(i as u32);
                        let slot_lowered = matches!(io.op, IoOp::Export { slot: Some(_), .. });
                        if !self.is_lowered_serial_effect(id) && !v.op.traits().wave_level && !slot_lowered && v.guard.is_some() {
                            return Err(refuse(Phase::Wave, "value guard survived predicate lowering on Io"));
                        }
                        if let Some(g) = io.guard && m.values.get(g.index()).is_none_or(|gv| gv.ty != Ty::BOOL) {
                            return Err(refuse(Phase::Wave, "Io guard is not Ty::BOOL"));
                        }
                    }
                    _ => {}
                }
            }
        }
        if self.mem_meta.mem_plan.values().any(|p| p.already_guarded) {
            let mut placed_block: Vec<Option<usize>> = vec![None; m.values.len()];
            for (bi, b) in m.blocks.iter().enumerate() {
                for &id in &b.instructions {
                    if let Some(slot) = placed_block.get_mut(id.index()) { *slot = Some(bi); }
                }
            }
            let (dom, if_hdrs) = if self.lowering_meta.guards_coalesced {
                let mut hdrs = vec![None; m.blocks.len()];
                collect_if_arm_headers(&m.regions, None, &mut hdrs);
                (Some(Dominance::forward(m)), hdrs)
            } else {
                (None, Vec::new())
            };
            for (&vid, plan) in &self.mem_meta.mem_plan {
                if !plan.already_guarded { continue; }
                let Some(v) = m.values.get(vid.index()) else {
                    return Err(refuse(Phase::Wave, "already_guarded value out of bounds"));
                };
                let Op::Mem(a) = &v.op else {
                    return Err(refuse(Phase::Wave, "already_guarded set on non-memory op"));
                };
                if a.guard.is_some() || v.guard.is_some() {
                    return Err(refuse(Phase::Wave, "already_guarded memory op still carries a guard"));
                }
                let Some(b) = placed_block.get(vid.index()).copied().flatten() else {
                    return Err(refuse(Phase::Wave, "already_guarded memory op is not placed"));
                };
                if b == m.entry.0 {
                    return Err(refuse(Phase::Wave, "already_guarded memory op placed in entry block"));
                }
                if let Some(dom) = dom.as_ref() {
                    let guarded = if_hdrs.get(b).copied().flatten().is_some_and(|hdr| {
                        hdr != b && dom.reachable(b) && dom.dominates(hdr, b)
                            && matches!(m.blocks.get(hdr).map(|blk| &blk.terminator), Some(Terminator::If { .. }))
                    });
                    if !guarded {
                        return Err(refuse(Phase::Wave, "already_guarded memory op not dominated by If guard"));
                    }
                }
            }
        }
        if self.lowering_meta.loop_caps_lowered {
            if self.lowering_meta.loop_cap_guards.iter().any(|g| g.limit == 0) {
                return Err(refuse(Phase::Wave, "loop cap guard has zero limit"));
            }
            let mut expected: Vec<u32> = self.lowering_meta.loop_cap_guards.iter().filter(|g| g.has_report).map(|g| g.offset).collect();
            let mut actual: Vec<u32> = m.values.iter().filter_map(|v| match v.op {
                Op::Host(HostOp::LoopReport { offset, .. }) => Some(offset),
                _ => None,
            }).collect();
            expected.sort_unstable();
            actual.sort_unstable();
            if expected != actual {
                return Err(refuse(Phase::Wave, "loop reports disagree with loop cap guards"));
            }
        }
        Ok(())
    }
}

fn collect_if_arm_headers(nodes: &[StructuredNode], enclosing: Option<usize>, out: &mut [Option<usize>]) {
    for node in nodes {
        match node {
            StructuredNode::Block(b) | StructuredNode::Return(b)
            | StructuredNode::Break(b) | StructuredNode::Continue(b) => {
                if let Some(slot) = out.get_mut(b.0) { *slot = enclosing; }
            }
            StructuredNode::If { header, yes, no, .. } => {
                if let Some(slot) = out.get_mut(header.0) { *slot = enclosing; }
                collect_if_arm_headers(yes, Some(header.0), out);
                collect_if_arm_headers(no, Some(header.0), out);
            }
            StructuredNode::Switch { header, arms, .. } => {
                if let Some(slot) = out.get_mut(header.0) { *slot = enclosing; }
                for arm in arms { collect_if_arm_headers(arm, enclosing, out); }
            }
            StructuredNode::Loop { header, body, exit, continuing, .. } => {
                if let Some(slot) = out.get_mut(header.0) { *slot = enclosing; }
                if let Some(slot) = out.get_mut(continuing.0) { *slot = enclosing; }
                collect_if_arm_headers(body, enclosing, out);
                collect_if_arm_headers(exit, enclosing, out);
            }
        }
    }
}
