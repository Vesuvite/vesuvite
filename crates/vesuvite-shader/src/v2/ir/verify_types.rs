use super::traits::{OpUse, op_uses_ref};
use super::verify::{IncomingEdges, arity};
use super::*;

/// A [`CvtOp::FromNorm`] divisor: `2^m - 1`, `2 <= m <= 16`.
fn norm_den(den: u16) -> bool {
    den >= 3 && (u32::from(den) + 1).is_power_of_two()
}

impl LaneOp {
    pub(in crate::v2) fn fetch_needs_exec(self) -> bool {
        matches!(
            self,
            Self::Dpp { fetch_inactive: false, .. }
                | Self::Permlane16 { fetch_inactive: false, .. }
        )
    }
}

impl Module {
    pub(super) fn check_value(
        &self,
        id: ValueId,
        v: &Value,
        block: usize,
        incoming: &mut IncomingEdges,
    ) -> Result<(), Invalid> {
        let ty = |id: ValueId| {
            self.values
                .get(id.index())
                .map(|v| v.ty)
                .ok_or(Invalid::Value(id))
        };
        let bad = || Invalid::Type(id);
        let expect = |a: ValueId, wanted: Ty| {
            if ty(a)? == wanted {
                Ok(())
            } else {
                Err(Invalid::Type(a))
            }
        };
        let data = |a: ValueId| {
            if ty(a)?.is_data() {
                Ok(())
            } else {
                Err(Invalid::Type(a))
            }
        };
        let result = |ok: bool| if ok { Ok(()) } else { Err(bad()) };
        match &v.op {
            Op::Slot(slot) => return Err(Invalid::Unfilled(*slot)),
            Op::EntryEffect => {
                if block != self.entry.0 {
                    return Err(Invalid::Effect(id));
                }
                result(v.ty == Ty::Effect)?;
            }
            Op::EntryExec => {
                if block != self.entry.0 {
                    return Err(Invalid::Definition(id));
                }
                result(v.ty == Ty::Mask)?;
            }
            Op::Bits(bits) => {
                let width = match v.ty {
                    Ty::Mask => self.guest.lanes(),
                    t => t.bits().ok_or_else(bad)?,
                };
                if bits.checked_shr(width).unwrap_or(0) != 0 {
                    return Err(bad());
                }
            }
            Op::Sys(SysValue::Pc(_)) => result(v.ty == Ty::U64)?,
            Op::Input(_) | Op::Sys(_) => result(v.ty.is_data())?,
            // A stale descriptor select lane is a `Desc`-typed refusal; `refuse_survivors` fails closed on any survivor.
            Op::Refused(_) => result(v.ty.is_data() || matches!(v.ty, Ty::Desc(_)))?,
            Op::DescWord { desc, word } => {
                result(v.ty == Ty::U32)?;
                let ok = match (ty(*desc)?, word) {
                    (Ty::Desc(DescKind::Image(_)), DescWord::Image(1..=4)) => true,
                    (
                        Ty::Desc(DescKind::Buffer | DescKind::TypedBuffer),
                        DescWord::BufferAddress(0 | 1) | DescWord::BufferRecords,
                    ) => true,
                    _ => false,
                };
                if !ok {
                    return Err(Invalid::Type(*desc));
                }
            }
            Op::Phi(args) => {
                let mut arms = incoming.begin(block);
                for (pos, &(edge, a)) in args.iter().enumerate() {
                    expect(a, v.ty)?;
                    if !arms.insert(edge, || args[..pos].iter().any(|&(e, _)| e == edge)) {
                        return Err(Invalid::Phi(id));
                    }
                }
                if !arms.exact() {
                    return Err(Invalid::Phi(id));
                }
            }
            Op::DescriptorPhi(desc_arms) => {
                result(matches!(v.ty, Ty::Desc(_)))?;
                let mut arms = incoming.begin(block);
                for (pos, (edge, arm)) in desc_arms.iter().enumerate() {
                    if !arms.insert(*edge, || desc_arms[..pos].iter().any(|(e, _)| e == edge)) {
                        return Err(Invalid::Phi(id));
                    }
                    if let DescriptorArm::Bound(a) = arm {
                        expect(*a, v.ty)?;
                    }
                }
                if !arms.exact() {
                    return Err(Invalid::Phi(id));
                }
            }
            Op::Select { condition, yes, no } => {
                expect(*condition, Ty::BOOL)?;
                expect(*yes, v.ty)?;
                expect(*no, v.ty)?;
                result(v.ty != Ty::Effect)?;
            }
            Op::Compose(parts) => {
                result(v.ty.is_data())?;
                let mut bits = 0;
                for &p in parts {
                    data(p)?;
                    bits += ty(p)?.bits().ok_or(Invalid::Type(p))?;
                }
                if parts.len() < 2 || Some(bits) != v.ty.bits() {
                    return Err(Invalid::Width(id));
                }
            }
            Op::Extract { value, index } => {
                let src = ty(*value)?;
                result(v.ty.is_data())?;
                let ok = match src {
                    Ty::V(s, n) => v.ty == Ty::S(s) && *index < n,
                    t if t.is_data() => {
                        let (whole, part) = (t.bits().unwrap_or(0), v.ty.bits().unwrap_or(0));
                        part > 0 && whole % part == 0 && u32::from(*index) < whole / part
                    }
                    _ => false,
                };
                if !ok {
                    return Err(Invalid::Projection(id));
                }
            }
            Op::Bitcast(a) => {
                let src = ty(*a)?;
                if src == v.ty && v.ty != Ty::Effect {
                    return Ok(());
                }
                result(v.ty.is_data() && src.is_data())?;
                if src.scalar() == Some(Scalar::Bool) || v.ty.scalar() == Some(Scalar::Bool) {
                    return Err(bad());
                }
                if src.bits() != v.ty.bits() {
                    return Err(Invalid::Width(id));
                }
            }
            Op::Int(op, args) => self.check_int(id, v.ty, *op, args.as_slice())?,
            Op::Fp(op, args, mode) => self.check_fp(id, v.ty, *op, args.as_slice(), *mode)?,
            Op::Cvt(op, args, _) => {
                result(v.ty.is_data())?;
                if args.as_slice().is_empty() {
                    return Err(Invalid::Args(id));
                }
                if *op == CvtOp::FromHalfBits {
                    arity(args.as_slice().len(), 1, id)?;
                    expect(args.as_slice()[0], Ty::U32)?;
                    result(v.ty == Ty::F32)?;
                }
                if let CvtOp::FromNorm { den, .. } = *op {
                    arity(args.as_slice().len(), 1, id)?;
                    expect(args.as_slice()[0], Ty::U32)?;
                    result(v.ty == Ty::F32 && norm_den(den))?;
                }
                for &a in args.as_slice() {
                    data(a)?;
                }
            }
            Op::Mask(op, args) => self.check_mask(id, v.ty, *op, args.as_slice())?,
            Op::Lane(op, args) => self.check_lane(id, v.ty, *op, args.as_slice())?,
            Op::Descriptor(src) => {
                result(matches!(v.ty, Ty::Desc(_)))?;
                if matches!(src, ResourceProvenance::ImmediateSampler(_)) {
                    result(v.ty == Ty::Desc(DescKind::Sampler))?;
                }
                if let ResourceProvenance::Table { index, .. }
                | ResourceProvenance::Heap { index, .. } = src
                {
                    expect(*index, Ty::U32)?;
                }
            }
            Op::Mem(m) => {
                result(v.ty == Ty::Effect)?;
                expect(m.after.0, Ty::Effect)?;
                expect(m.lanes.0, Ty::Mask)?;
                if let Some(g) = m.guard {
                    expect(g, Ty::BOOL)?;
                }
                if let Some(d) = m.descriptor {
                    result(matches!(ty(d)?, Ty::Desc(_)))?;
                }
                if m.flags.non_uniform {
                    result(
                        m.descriptor.is_some_and(|d| {
                            self.values.get(d.index()).is_some_and(|dv| {
                                matches!(
                                    dv.op,
                                    Op::Descriptor(ResourceProvenance::Table { .. } | ResourceProvenance::Heap { .. })
                                        | Op::Host(HostOp::BindHandle { .. } | HostOp::SlotDesc { .. })
                                )
                            })
                        }) || matches!(m.address, Address::BufferSlot { .. }),
                    )?;
                }
                if let Address::BufferSlot { slot, byte } = m.address {
                    expect(slot, Ty::U32)?;
                    expect(byte, Ty::U32)?;
                }
                if m.space == MemSpace::CodeConst {
                    result(
                        m.op == MemOp::Load
                            && m.descriptor.is_none()
                            && m.sampler.is_none()
                            && !matches!(
                                m.address,
                                Address::Image { .. }
                                    | Address::Ray(_)
                                    | Address::Lds { .. }
                                    | Address::BufferSlot { .. }
                            )
                            && m.result.is_some_and(Ty::is_data),
                    )?;
                }
                if let Some(s) = m.sampler {
                    expect(s, Ty::Desc(DescKind::Sampler))?;
                }
                for &a in m.data.as_slice() {
                    data(a)?;
                }
                if m.result.is_some_and(|t| !t.is_data()) {
                    return Err(bad());
                }
                let mut skipped_first = false;
                let mut err = None;
                op_uses_ref(&v.op, &mut |kind, &a| {
                    if kind != OpUse::Operand || err.is_some() {
                        return;
                    }
                    if !std::mem::replace(&mut skipped_first, true) {
                        return;
                    }
                    err = match ty(a) {
                        Ok(Ty::Desc(_)) => None,
                        Ok(_) => data(a).err(),
                        Err(e) => Some(e),
                    };
                });
                if let Some(e) = err {
                    return Err(e);
                }
            }
            Op::Io(io) => {
                result(v.ty == Ty::Effect)?;
                expect(io.after.0, Ty::Effect)?;
                expect(io.lanes.0, Ty::Mask)?;
                if let Some(g) = io.guard {
                    expect(g, Ty::BOOL)?;
                }
                match &io.op {
                    IoOp::Export { data: values, slot, .. } => {
                        for &a in values {
                            data(a)?;
                        }
                        if let Some(s) = slot {
                            expect(*s, Ty::U32)?;
                        }
                    }
                    IoOp::Kill { condition: Some(c) } => expect(*c, Ty::BOOL)?,
                    IoOp::GsAllocReq {
                        vertices,
                        primitives,
                    } => {
                        expect(*vertices, Ty::U32)?;
                        expect(*primitives, Ty::U32)?;
                    }
                    _ => {}
                }
            }
            Op::Loaded(EffectId(effect)) => {
                let producer = &self
                    .values
                    .get(effect.index())
                    .ok_or(Invalid::Value(*effect))?
                    .op;
                let produced = match producer {
                    Op::Mem(m) => m.result,
                    Op::Io(io) => io.op.result(),
                    _ => None,
                };
                if produced != Some(v.ty) {
                    return Err(Invalid::Projection(id));
                }
            }
            Op::Host(host) => match host {
                HostOp::SubgroupAny { exec } => {
                    expect(*exec, Ty::Mask)?;
                    result(v.ty == Ty::BOOL)?;
                }
                HostOp::SubgroupAnyBool { pred } => {
                    expect(*pred, Ty::BOOL)?;
                    result(v.ty == Ty::BOOL)?;
                }
                HostOp::SubgroupBallot { pred } => {
                    expect(*pred, Ty::BOOL)?;
                    result(v.ty == Ty::V(Scalar::U32, 4))?;
                }
                HostOp::Elect => {
                    result(v.ty == Ty::BOOL)?;
                }
                HostOp::BallotFindLsb { ballot } | HostOp::BallotFindMsb { ballot } => {
                    expect(*ballot, Ty::V(Scalar::U32, 4))?;
                    result(v.ty == Ty::U32)?;
                }
                HostOp::SubgroupBroadcast { value, lane } => {
                    data(*value)?;
                    expect(*lane, Ty::U32)?;
                    result(v.ty == ty(*value)?)?;
                }
                HostOp::SubgroupBroadcastFirst { value } => {
                    data(*value)?;
                    result(v.ty == ty(*value)?)?;
                }
                HostOp::Shuffle { value, lane, .. } => {
                    data(*value)?;
                    expect(*lane, Ty::U32)?;
                    result(v.ty == ty(*value)? && v.ty != Ty::Mask)?;
                }
                HostOp::SubgroupLocalId | HostOp::LaneZero => {
                    result(v.ty == Ty::U32)?;
                }
                HostOp::BoolLogic { op, lhs, rhs } => {
                    expect(*lhs, Ty::BOOL)?;
                    match (op, rhs) {
                        (BoolOp::And | BoolOp::Or, Some(r)) => expect(*r, Ty::BOOL)?,
                        (BoolOp::Not, None) => {}
                        _ => return Err(Invalid::Args(id)),
                    }
                    result(v.ty == Ty::BOOL)?;
                }
                HostOp::LaneExists { half } => {
                    result(*half < 2 && v.ty == Ty::BOOL)?;
                }
                HostOp::PairBallot { lo, hi } => {
                    expect(*lo, Ty::BOOL)?;
                    expect(*hi, Ty::BOOL)?;
                    result(v.ty == Ty::Mask)?;
                }
                HostOp::PairRead { lo, hi, lane, exec } => {
                    let lt = ty(*lo)?;
                    expect(*hi, lt)?;
                    result(lt != Ty::Effect && v.ty == lt)?;
                    match (lane, exec) {
                        (Some(l), None) => expect(*l, Ty::U32)?,
                        (None, Some(e)) => expect(*e, Ty::Mask)?,
                        _ => return Err(Invalid::Args(id)),
                    }
                }
                HostOp::ScratchStore { slot, kind, .. } => {
                    result(v.ty == Ty::U32 && *slot % 4 == 0)?;
                    match kind {
                        ScratchStoreKind::MaskWords { mask } => expect(*mask, Ty::Mask)?,
                        ScratchStoreKind::LaneScalar { src, lane, dwords } => {
                            data(*src)?;
                            expect(*lane, Ty::U32)?;
                            result(ty(*src)?.dwords().map(u32::from) == Some(*dwords) && *dwords > 0)?;
                        }
                        ScratchStoreKind::FirstLane { src, exec, dwords }
                        | ScratchStoreKind::Lanes { src, exec, dwords } => {
                            data(*src)?;
                            expect(*exec, Ty::Mask)?;
                            result(ty(*src)?.dwords().map(u32::from) == Some(*dwords) && *dwords > 0)?;
                        }
                    }
                }
                HostOp::ScratchLoad { site, slot, kind } => {
                    expect(*slot, Ty::U32)?;
                    let Op::Host(HostOp::ScratchStore { site: store_site, kind: store_kind, .. }) =
                        self.values.get(slot.index()).ok_or(Invalid::Value(*slot))?.op
                    else {
                        return Err(Invalid::Type(*slot));
                    };
                    if store_site != *site {
                        return Err(Invalid::Type(id));
                    }
                    match (kind, store_kind) {
                        (ScratchLoadKind::MaskWords { op, extra }, ScratchStoreKind::MaskWords { .. }) => {
                            let guest = Ty::S(match self.guest {
                                Width::W32 => Scalar::U32,
                                Width::W64 => Scalar::U64,
                            });
                            let want = match op {
                                MaskOp::ToBits => guest,
                                MaskOp::Any => Ty::BOOL,
                                MaskOp::Count | MaskOp::FindLsb | MaskOp::Half { .. } => Ty::U32,
                                MaskOp::Mbcnt { .. } => Ty::U32,
                                _ => return Err(Invalid::Type(id)),
                            };
                            match (op, extra) {
                                (MaskOp::Mbcnt { .. }, Some(acc)) => expect(*acc, Ty::U32)?,
                                (MaskOp::Mbcnt { .. }, None) => return Err(Invalid::Type(id)),
                                (_, Some(_)) => return Err(Invalid::Type(id)),
                                (_, None) => {}
                            }
                            result(v.ty == want)?;
                        }
                        (
                            ScratchLoadKind::LaneScalar { dwords },
                            ScratchStoreKind::LaneScalar { src, dwords: sd, .. },
                        )
                        | (
                            ScratchLoadKind::FirstLane { dwords },
                            ScratchStoreKind::FirstLane { src, dwords: sd, .. },
                        ) => {
                            result(*dwords == sd && v.ty == ty(src)?)?;
                        }
                        (
                            ScratchLoadKind::Lanes { op, src, index, dwords },
                            ScratchStoreKind::Lanes { src: store_src, dwords: sd, .. },
                        ) => {
                            expect(*index, Ty::U32)?;
                            result(
                                matches!(op, LaneOp::Read | LaneOp::Bpermute)
                                    && *src == store_src
                                    && *dwords == sd
                                    && v.ty == ty(*src)?,
                            )?;
                        }
                        _ => return Err(Invalid::Type(id)),
                    }
                }
                HostOp::WorkgroupBarrier { after, slot, scope, semantics } => {
                    expect(after.0, Ty::Effect)?;
                    result(v.ty == Ty::Effect)?;
                    if let Some(s) = slot {
                        expect(*s, Ty::U32)?;
                        let is_store = matches!(
                            self.values.get(s.index()).map(|sv| &sv.op),
                            Some(Op::Host(HostOp::ScratchStore { .. }))
                        );
                        result(is_store && *scope == HostScope::Workgroup)?;
                    }
                    match scope {
                        HostScope::Workgroup => {
                            result(*semantics & BARRIER_WORKGROUP_SEMANTICS == BARRIER_WORKGROUP_SEMANTICS)?;
                        }
                        HostScope::Device => {
                            result(
                                slot.is_none()
                                    && *semantics & BARRIER_DEVICE_FENCE_SEMANTICS == BARRIER_DEVICE_FENCE_SEMANTICS,
                            )?;
                        }
                        HostScope::Subgroup => {
                            result(
                                slot.is_none()
                                    && *semantics & BARRIER_WORKGROUP_SEMANTICS == BARRIER_WORKGROUP_SEMANTICS,
                            )?;
                        }
                    }
                }
                HostOp::VoteClear => {
                    result(v.ty == Ty::U32)?;
                }
                HostOp::VotePublish { clear, take_yes, take_no } => {
                    expect(*clear, Ty::U32)?;
                    result(matches!(
                        self.values.get(clear.index()).map(|sv| &sv.op),
                        Some(Op::Host(HostOp::VoteClear))
                    ))?;
                    expect(*take_yes, Ty::BOOL)?;
                    expect(*take_no, Ty::BOOL)?;
                    result(v.ty == Ty::U32)?;
                }
                HostOp::VoteRead { clear, publish } => {
                    expect(*clear, Ty::U32)?;
                    expect(*publish, Ty::U32)?;
                    result(matches!(
                        self.values.get(publish.index()).map(|sv| &sv.op),
                        Some(Op::Host(HostOp::VotePublish { clear: pc, .. })) if pc == clear
                    ))?;
                    result(v.ty == Ty::U32)?;
                }
                HostOp::SamplerHeapSlot { index } => {
                    expect(*index, Ty::U32)?;
                    result(v.ty == Ty::U32)?;
                }
                HostOp::BufferLen { slot, .. } => {
                    expect(*slot, Ty::U32)?;
                    result(v.ty == Ty::U32)?;
                }
                HostOp::BindHandle { slot, key } => {
                    expect(*slot, Ty::U32)?;
                    let want = match *key {
                        HandleKey::Image { dim, arrayed, msaa, depth, storage, .. } => {
                            result(!(depth && storage))?;
                            Ty::Desc(DescKind::Image(ImageShape { dim, arrayed, msaa }))
                        }
                        HandleKey::TypedBuffer { .. } => Ty::Desc(DescKind::TypedBuffer),
                        HandleKey::Sampler => Ty::Desc(DescKind::Sampler),
                    };
                    result(v.ty == want)?;
                }
                HostOp::ImageExtent { image, level } => {
                    expect(*level, Ty::U32)?;
                    let shape = self.sampled_mip_image(*image).ok_or_else(bad)?;
                    result(v.ty == shape.extent_ty())?;
                }
                HostOp::ImageLevels { image } => {
                    result(self.sampled_mip_image(*image).is_some() && v.ty == Ty::U32)?;
                }
                HostOp::Ftz32 { value, .. } => {
                    expect(*value, Ty::F32)?;
                    result(v.ty == Ty::F32)?;
                }
                HostOp::FpSignMod { value, abs, neg } => {
                    expect(*value, Ty::F32)?;
                    result((*abs || *neg) && v.ty == Ty::F32)?;
                }
                HostOp::Clamp01 { value, flush_subnorm, .. } => {
                    let t = ty(*value)?;
                    result(
                        matches!(t, Ty::F16 | Ty::F16X2 | Ty::F32 | Ty::F64)
                            && (!*flush_subnorm || t == Ty::F32)
                            && v.ty == t,
                    )?;
                }
                HostOp::FpHelper { kind, args } => {
                    self.check_fp_helper(id, v.ty, *kind, args.as_slice())?;
                }
                HostOp::Dot2Helper { a, b, acc, .. } => {
                    expect(*a, Ty::F16X2)?;
                    expect(*b, Ty::F16X2)?;
                    expect(*acc, Ty::F32)?;
                    result(v.ty == Ty::F32)?;
                }
                HostOp::SubgroupIAdd { value, .. } => {
                    expect(*value, Ty::U32)?;
                    result(v.ty == Ty::U32)?;
                }
                HostOp::SubgroupReduce { op, value } => {
                    expect(*value, Ty::U32)?;
                    result(
                        matches!(
                            op,
                            IntOp::Add
                                | IntOp::And
                                | IntOp::Or
                                | IntOp::Xor
                                | IntOp::Min { .. }
                                | IntOp::Max { .. }
                        ) && v.ty == Ty::U32,
                    )?;
                }
                HostOp::LeaderBroadcastStore { after, value, .. } => {
                    expect(after.0, Ty::Effect)?;
                    data(*value)?;
                    result(v.ty == Ty::Effect)?;
                }
                HostOp::LeaderBroadcastLoad { after, .. } => {
                    expect(after.0, Ty::Effect)?;
                    result(v.ty.is_data())?;
                }
                HostOp::LogicalIndex { half } | HostOp::GuestLaneId { half } => {
                    result(*half < 2 && v.ty == Ty::U32)?;
                }
                HostOp::LaneBit { mask, half } => {
                    expect(*mask, Ty::Mask)?;
                    result(*half < 2 && v.ty == Ty::BOOL)?;
                }
                HostOp::LoopReport { after, .. } => {
                    expect(after.0, Ty::Effect)?;
                    result(v.ty == Ty::Effect)?;
                }
                HostOp::LaneFetch { op, args, gate } => {
                    result(matches!(
                        op,
                        LaneOp::Bpermute
                            | LaneOp::Dpp { .. }
                            | LaneOp::Swizzle(_)
                            | LaneOp::Permlane16 { .. }
                    ))?;
                    self.check_lane(id, v.ty, *op, args.as_slice())?;
                    if let Some(m) = gate.exec {
                        expect(m, Ty::Mask)?;
                    }
                    result(gate.exec.is_some() == op.fetch_needs_exec())?;
                }
                HostOp::RecordCount { bytes, stride } => {
                    expect(*bytes, Ty::U32)?;
                    expect(*stride, Ty::U32)?;
                    result(v.ty == Ty::U32)?;
                }
                HostOp::SlotDesc { slot, kind } => {
                    expect(*slot, Ty::U32)?;
                    result(v.ty == Ty::Desc(*kind))?;
                }
                HostOp::PushWord { key } => result(key.names_a_word() && v.ty == Ty::U32)?,
                HostOp::HostBlockAddress { field } => result(v.ty == field.ty())?,
                HostOp::TableWord { word, .. } => result(*word < RECORD_WORDS_READ && v.ty == Ty::U32)?,
                HostOp::HeapWord { base, index, word } => {
                    expect(*base, Ty::U64)?;
                    expect(*index, Ty::U32)?;
                    result(*word < RECORD_WORDS_READ && v.ty == Ty::U32)?;
                }
            },
        }
        Ok(())
    }

    fn check_lane(&self, id: ValueId, out: Ty, op: LaneOp, a: &[ValueId]) -> Result<(), Invalid> {
        let ty = |x: ValueId| {
            self.values
                .get(x.index())
                .map(|v| v.ty)
                .ok_or(Invalid::Value(x))
        };
        let expect = |x: ValueId, wanted: Ty| {
            if ty(x)? == wanted {
                Ok(())
            } else {
                Err(Invalid::Type(x))
            }
        };
        let n = match op {
            LaneOp::ReadFirst | LaneOp::Swizzle(_) => 1,
            LaneOp::Read | LaneOp::Dpp { .. } => 2,
            LaneOp::Bpermute | LaneOp::Permute => 2,
            LaneOp::Write | LaneOp::Permlane16 { .. } => 3,
        };
        arity(a.len(), n, id)?;
        if !out.is_data() {
            return Err(Invalid::Type(id));
        }
        let value = match op {
            LaneOp::Bpermute | LaneOp::Permute => {
                expect(a[0], Ty::U32)?;
                a[1]
            }
            _ => a[0],
        };
        expect(value, out)?;
        match op {
            LaneOp::Read => expect(a[1], Ty::U32)?,
            LaneOp::Write => {
                expect(a[1], Ty::U32)?;
                expect(a[2], out)?;
            }
            LaneOp::Dpp { .. } => expect(a[1], out)?,
            LaneOp::Permlane16 { .. } => {
                expect(a[1], Ty::U32)?;
                expect(a[2], Ty::U32)?;
            }
            _ => {}
        }
        Ok(())
    }

    fn check_int(&self, id: ValueId, out: Ty, op: IntOp, a: &[ValueId]) -> Result<(), Invalid> {
        let ty = |x: ValueId| self.values.get(x.index()).map(|v| v.ty).ok_or(Invalid::Value(x));
        let n = match op {
            IntOp::Not | IntOp::BitReverse | IntOp::PopCount | IntOp::FindMsb { .. } => 1,
            IntOp::FindLsb | IntOp::SignExtend { .. } => 1,
            IntOp::AddCarry
            | IntOp::SubBorrow
            | IntOp::CarryOutWith
            | IntOp::BorrowOutWith
            | IntOp::Mad24 { .. }
            | IntOp::Mad64 { .. }
            | IntOp::Min3 { .. }
            | IntOp::Max3 { .. }
            | IntOp::Med3 { .. }
            | IntOp::Bfe { .. }
            | IntOp::Bfi
            | IntOp::AlignBit
            | IntOp::AlignByte
            | IntOp::Perm
            | IntOp::Sad { .. }
            | IntOp::Lerp
            | IntOp::Dot { .. } => 3,
            _ => 2,
        };
        arity(a.len(), n, id)?;
        for &x in a {
            if !ty(x)?.is_data() {
                return Err(Invalid::Type(x));
            }
        }
        let boolean = matches!(
            op,
            IntOp::Cmp { .. }
                | IntOp::CarryOut
                | IntOp::BorrowOut
                | IntOp::CarryOutWith
                | IntOp::BorrowOutWith
        );
        let ok = if boolean {
            out == Ty::BOOL
        } else {
            out.is_int()
        };
        if !ok {
            return Err(Invalid::Type(id));
        }
        Ok(())
    }

    fn check_fp(
        &self,
        id: ValueId,
        out: Ty,
        op: FpOp,
        a: &[ValueId],
        mode: FpMode,
    ) -> Result<(), Invalid> {
        let ty = |x: ValueId| self.values.get(x.index()).map(|v| v.ty).ok_or(Invalid::Value(x));
        let n = match op {
            FpOp::Rcp
            | FpOp::RcpIflag
            | FpOp::Rsq
            | FpOp::Sqrt
            | FpOp::Exp2
            | FpOp::Log2
            | FpOp::Sin
            | FpOp::Cos
            | FpOp::Floor
            | FpOp::Ceil
            | FpOp::Trunc
            | FpOp::RoundEven
            | FpOp::Fract
            | FpOp::FrexpMant
            | FpOp::FrexpExp => 1,
            FpOp::Fma
            | FpOp::Mad
            | FpOp::Min3
            | FpOp::Max3
            | FpOp::Med3
            | FpOp::FmaMix(_)
            | FpOp::CubeId
            | FpOp::CubeSc
            | FpOp::CubeTc
            | FpOp::CubeMa
            | FpOp::DivScale { .. }
            | FpOp::DivFmas
            | FpOp::DivFixup
            | FpOp::Dot2 { .. } => 3,
            _ => 2,
        };
        arity(a.len(), n, id)?;
        if mode.legacy && !matches!(op, FpOp::Mul | FpOp::Mad | FpOp::Fma) {
            return Err(Invalid::Type(id));
        }
        for &x in a {
            if !ty(x)?.is_data() {
                return Err(Invalid::Type(x));
            }
        }
        let want = match op {
            FpOp::Cmp(_) | FpOp::Class | FpOp::DivScale { flag: true, .. } => Ty::BOOL,
            FpOp::FrexpExp => {
                return if out.is_int() {
                    Ok(())
                } else {
                    Err(Invalid::Type(id))
                };
            }
            FpOp::FmaMix(_) | FpOp::Dot2 { .. } => {
                return if out.is_float() {
                    Ok(())
                } else {
                    Err(Invalid::Type(id))
                };
            }
            _ => mode.ty(),
        };
        if out != want {
            return Err(Invalid::Type(id));
        }
        if matches!(
            op,
            FpOp::Add | FpOp::Sub | FpOp::Mul | FpOp::Fma | FpOp::Mad | FpOp::Min | FpOp::Max
        ) {
            for &x in a {
                if ty(x)? != out {
                    return Err(Invalid::Type(x));
                }
            }
        }
        Ok(())
    }

    fn check_mask(&self, id: ValueId, out: Ty, op: MaskOp, a: &[ValueId]) -> Result<(), Invalid> {
        let ty = |x: ValueId| self.values.get(x.index()).map(|v| v.ty).ok_or(Invalid::Value(x));
        let guest = Ty::S(match self.guest {
            Width::W32 => Scalar::U32,
            Width::W64 => Scalar::U64,
        });
        let (inputs, want): (&[Ty], Ty) = match op {
            MaskOp::And
            | MaskOp::Or
            | MaskOp::Xor
            | MaskOp::AndN2
            | MaskOp::OrN2
            | MaskOp::Nand
            | MaskOp::Nor
            | MaskOp::Xnor => (&[Ty::Mask, Ty::Mask], Ty::Mask),
            MaskOp::Not | MaskOp::Wqm => (&[Ty::Mask], Ty::Mask),
            MaskOp::Any | MaskOp::LaneBit => (&[Ty::Mask], Ty::BOOL),
            MaskOp::Count | MaskOp::FindLsb | MaskOp::Half { .. } => (&[Ty::Mask], Ty::U32),
            MaskOp::Ballot => (&[Ty::BOOL], Ty::Mask),
            MaskOp::ToBits => (&[Ty::Mask], guest),
            MaskOp::FromBits => (std::slice::from_ref(&guest), Ty::Mask),
            MaskOp::Mbcnt { .. } => (&[Ty::Mask, Ty::U32], Ty::U32),
            MaskOp::Launch | MaskOp::Helpers => (&[], Ty::Mask),
        };
        arity(a.len(), inputs.len(), id)?;
        for (&x, &t) in a.iter().zip(inputs) {
            if ty(x)? != t {
                return Err(Invalid::Type(x));
            }
        }
        if out != want {
            return Err(Invalid::Type(id));
        }
        Ok(())
    }

    fn check_fp_helper(
        &self,
        id: ValueId,
        out: Ty,
        kind: FpHelperKind,
        a: &[ValueId],
    ) -> Result<(), Invalid> {
        let ty = |x: ValueId| self.values.get(x.index()).map(|v| v.ty).ok_or(Invalid::Value(x));
        let expect_in = |x: ValueId, ok: bool| if ok { Ok(()) } else { Err(Invalid::Type(x)) };
        let expect_out = |ok: bool| if ok { Ok(()) } else { Err(Invalid::Type(id)) };
        match kind {
            FpHelperKind::LegacyMul(_) => {
                arity(a.len(), 2, id)?;
                for &x in a {
                    expect_in(x, ty(x)? == Ty::F32)?;
                }
                expect_out(out == Ty::F32)
            }
            FpHelperKind::LegacyMad { .. }
            | FpHelperKind::CubeId
            | FpHelperKind::CubeSc
            | FpHelperKind::CubeTc
            | FpHelperKind::CubeMa => {
                arity(a.len(), 3, id)?;
                for &x in a {
                    expect_in(x, ty(x)? == Ty::F32)?;
                }
                expect_out(out == Ty::F32)
            }
            FpHelperKind::Class32 => {
                arity(a.len(), 1, id)?;
                expect_in(a[0], matches!(ty(a[0])?, Ty::F32 | Ty::U32))?;
                expect_out(out == Ty::U32)
            }
            FpHelperKind::Class16 => {
                arity(a.len(), 1, id)?;
                expect_in(a[0], matches!(ty(a[0])?, Ty::F16 | Ty::U32))?;
                expect_out(out == Ty::U32)
            }
            FpHelperKind::FmaMix { .. } => {
                arity(a.len(), 3, id)?;
                for &x in a {
                    expect_in(x, matches!(ty(x)?, Ty::U32 | Ty::F32))?;
                }
                expect_out(matches!(out, Ty::U32 | Ty::F32 | Ty::F16))
            }
            FpHelperKind::Rcp32
            | FpHelperKind::Rsq32
            | FpHelperKind::Sqrt32
            | FpHelperKind::Log2_32
            | FpHelperKind::Trig32 { .. } => {
                arity(a.len(), 1, id)?;
                expect_in(a[0], ty(a[0])? == Ty::F32)?;
                expect_out(out == Ty::F32)
            }
            FpHelperKind::TrigTurns { .. } => {
                arity(a.len(), 1, id)?;
                expect_in(a[0], ty(a[0])? == out)?;
                expect_out(matches!(out, Ty::F32 | Ty::F16))
            }
            FpHelperKind::H2F | FpHelperKind::HalfBitsToF32 | FpHelperKind::UnpackRounded => {
                arity(a.len(), 1, id)?;
                expect_in(a[0], matches!(ty(a[0])?, Ty::U32 | Ty::F16))?;
                expect_out(out == Ty::F32)
            }
            FpHelperKind::NormToF32 { den, .. } => {
                arity(a.len(), 1, id)?;
                expect_in(a[0], ty(a[0])? == Ty::U32)?;
                expect_out(out == Ty::F32 && norm_den(den))
            }
            FpHelperKind::F2H { .. } => {
                arity(a.len(), 1, id)?;
                expect_in(a[0], ty(a[0])? == Ty::F32)?;
                expect_out(matches!(out, Ty::U32 | Ty::F16))
            }
            FpHelperKind::F64ToF32 { .. } => {
                arity(a.len(), 1, id)?;
                expect_in(a[0], ty(a[0])? == Ty::F64)?;
                expect_out(matches!(out, Ty::U32 | Ty::F32))
            }
            FpHelperKind::Half { op, .. } => {
                let n = match op {
                    HalfHelperOp::Fma | HalfHelperOp::Mad => 3,
                    HalfHelperOp::Add
                    | HalfHelperOp::Sub
                    | HalfHelperOp::Mul
                    | HalfHelperOp::Min
                    | HalfHelperOp::Max => 2,
                    _ => 1,
                };
                arity(a.len(), n, id)?;
                for &x in a {
                    expect_in(x, matches!(ty(x)?, Ty::F16 | Ty::F16X2 | Ty::U32))?;
                }
                expect_out(matches!(out, Ty::F16 | Ty::F16X2 | Ty::U32))
            }
        }
    }
}
