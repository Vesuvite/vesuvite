use super::*;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct OpTraits {
    pub effect: Option<EffectId>,
    pub collective: bool,
    pub derivative: bool,
    pub helper_sensitive: bool,
    pub volatile: bool,
    pub may_trap: bool,
    /// Executes once per wave independent of EXEC.
    pub wave_level: bool,
}

/// How an op reads one of its operands.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum OpUse {
    Operand,
    ProvenanceIndex,
    MemLanes,
    MemGuard,
    Descriptor,
    PhiArm(EdgeId),
    DescArm(EdgeId),
}

macro_rules! op_uses {
    ($name:ident, $iter:ident $(, $m:tt)?) => {
        #[inline]
        pub(super) fn $name<'a>(op: &'a $($m)? Op, f: &mut impl FnMut(OpUse, &'a $($m)? ValueId)) {
            use OpUse::Operand as O;
            match op {
                Op::EntryEffect
                | Op::EntryExec
                | Op::Bits(_)
                | Op::Input(_)
                | Op::Slot(_)
                | Op::Sys(_)
                | Op::Refused(_) => {}
                Op::Phi(arms) => {
                    for (edge, value) in arms {
                        f(OpUse::PhiArm(*edge), value);
                    }
                }
                Op::DescriptorPhi(arms) => {
                    for (edge, arm) in arms {
                        if let DescriptorArm::Bound(value) = arm {
                            f(OpUse::DescArm(*edge), value);
                        }
                    }
                }
                Op::Select { condition, yes, no } => {
                    f(O, condition);
                    f(O, yes);
                    f(O, no);
                }
                Op::Compose(parts) => {
                    for part in parts {
                        f(O, part);
                    }
                }
                Op::Extract { value, .. } | Op::Bitcast(value) => f(O, value),
                Op::DescWord { desc, .. } => f(OpUse::Descriptor, desc),
                Op::Int(_, args)
                | Op::Fp(_, args, _)
                | Op::Cvt(_, args, _)
                | Op::Mask(_, args)
                | Op::Lane(_, args) => {
                    let len = args.len as usize;
                    for a in args.ids[..len].$iter() {
                        f(O, a);
                    }
                }
                Op::Descriptor(src) => match src {
                    ResourceProvenance::Root { .. } | ResourceProvenance::ImmediateSampler(_) => {}
                    ResourceProvenance::Table { index, .. }
                    | ResourceProvenance::Heap { index, .. } => f(OpUse::ProvenanceIndex, index),
                },
                Op::Loaded(EffectId(effect)) => f(O, effect),
                Op::Mem(m) => {
                    let MemAccess {
                        after,
                        descriptor,
                        sampler,
                        address,
                        data,
                        lanes,
                        guard,
                        ..
                    } = &$($m)? **m;
                    f(O, &$($m)? after.0);
                    if let Some(d) = descriptor {
                        f(O, d);
                    }
                    if let Some(s) = sampler {
                        f(O, s);
                    }
                    match address {
                        Address::None => {}
                        Address::Offset {
                            index,
                            offset,
                            soffset,
                            ..
                        } => {
                            if let Some(v) = index {
                                f(O, v);
                            }
                            if let Some(v) = offset {
                                f(O, v);
                            }
                            if let Some(v) = soffset {
                                f(O, v);
                            }
                        }
                        Address::BufferSlot { slot, byte } => {
                            f(O, slot);
                            f(O, byte);
                        }
                        Address::Pointer {
                            address, offset, ..
                        } => {
                            f(O, address);
                            if let Some(o) = offset {
                                f(O, o);
                            }
                        }
                        Address::Lds { address, .. } => f(O, address),
                        Address::Image {
                            coords,
                            offset,
                            bias,
                            compare,
                            lod,
                            gradients,
                        } => {
                            for v in coords {
                                f(O, v);
                            }
                            if let Some(v) = offset {
                                f(O, v);
                            }
                            if let Some(v) = bias {
                                f(O, v);
                            }
                            if let Some(v) = compare {
                                f(O, v);
                            }
                            if let Some(v) = lod {
                                f(O, v);
                            }
                            for v in gradients {
                                f(O, v);
                            }
                        }
                        Address::Ray(parts) => {
                            for v in parts {
                                f(O, v);
                            }
                        }
                    }
                    let len = data.len as usize;
                    for a in data.ids[..len].$iter() {
                        f(O, a);
                    }
                    f(OpUse::MemLanes, &$($m)? lanes.0);
                    if let Some(g) = guard {
                        f(OpUse::MemGuard, g);
                    }
                }
                Op::Io(io) => {
                    let IoAccess { after, op, lanes, guard } = &$($m)? **io;
                    f(O, &$($m)? after.0);
                    match op {
                        IoOp::Export { data, slot, .. } => {
                            for v in data {
                                f(O, v);
                            }
                            if let Some(s) = slot {
                                f(O, s);
                            }
                        }
                        IoOp::Kill {
                            condition: Some(c),
                        } => f(O, c),
                        IoOp::GsAllocReq {
                            vertices,
                            primitives,
                        } => {
                            f(O, vertices);
                            f(O, primitives);
                        }
                        IoOp::VertexFetch { .. }
                        | IoOp::Kill { condition: None }
                        | IoOp::Demote
                        | IoOp::Barrier { .. } => {}
                    }
                    f(OpUse::MemLanes, &$($m)? lanes.0);
                    if let Some(g) = guard {
                        f(OpUse::MemGuard, g);
                    }
                }
                Op::Host(host) => match host {
                    HostOp::SubgroupAny { exec } => f(O, exec),
                    HostOp::SubgroupAnyBool { pred } => f(O, pred),
                    HostOp::SubgroupBallot { pred } => f(O, pred),
                    HostOp::Elect | HostOp::SubgroupLocalId | HostOp::LaneZero | HostOp::LaneExists { .. } => {}
                    HostOp::BallotFindLsb { ballot } | HostOp::BallotFindMsb { ballot } => f(O, ballot),
                    HostOp::SubgroupBroadcast { value, lane } | HostOp::Shuffle { value, lane, .. } => {
                        f(O, value);
                        f(O, lane);
                    }
                    HostOp::SubgroupBroadcastFirst { value } => f(O, value),
                    HostOp::BoolLogic { lhs, rhs, .. } => {
                        f(O, lhs);
                        if let Some(r) = rhs {
                            f(O, r);
                        }
                    }
                    HostOp::PairBallot { lo, hi } => {
                        f(O, lo);
                        f(O, hi);
                    }
                    HostOp::PairRead { lo, hi, lane, exec } => {
                        f(O, lo);
                        f(O, hi);
                        if let Some(l) = lane {
                            f(O, l);
                        }
                        if let Some(e) = exec {
                            f(O, e);
                        }
                    }
                    HostOp::ScratchStore { kind, .. } => match kind {
                        ScratchStoreKind::MaskWords { mask } => f(O, mask),
                        ScratchStoreKind::LaneScalar { src, lane, .. } => {
                            f(O, src);
                            f(O, lane);
                        }
                        ScratchStoreKind::FirstLane { src, exec, .. }
                        | ScratchStoreKind::Lanes { src, exec, .. } => {
                            f(O, src);
                            f(O, exec);
                        }
                    },
                    HostOp::ScratchLoad { slot, kind, .. } => {
                        f(O, slot);
                        match kind {
                            ScratchLoadKind::MaskWords { extra: Some(e), .. } => f(O, e),
                            ScratchLoadKind::MaskWords { extra: None, .. }
                            | ScratchLoadKind::LaneScalar { .. }
                            | ScratchLoadKind::FirstLane { .. } => {}
                            ScratchLoadKind::Lanes { src, index, .. } => {
                                f(O, src);
                                f(O, index);
                            }
                        }
                    }
                    HostOp::WorkgroupBarrier { after, slot, .. } => {
                        f(O, &$($m)? after.0);
                        if let Some(s) = slot {
                            f(O, s);
                        }
                    }
                    HostOp::VoteClear => {}
                    HostOp::VotePublish { clear, take_yes, take_no } => {
                        f(O, clear);
                        f(O, take_yes);
                        f(O, take_no);
                    }
                    HostOp::VoteRead { clear, publish } => {
                        f(O, clear);
                        f(O, publish);
                    }
                    HostOp::PushWord { .. }
                    | HostOp::HostBlockAddress { .. }
                    | HostOp::TableWord { .. }
                    | HostOp::LogicalIndex { .. }
                    | HostOp::GuestLaneId { .. } => {}
                    HostOp::HeapWord { base, index, .. } => {
                        f(O, base);
                        f(O, index);
                    }
                    HostOp::SamplerHeapSlot { index } => f(O, index),
                    HostOp::BufferLen { slot, .. }
                    | HostOp::BindHandle { slot, .. } => f(O, slot),
                    HostOp::ImageExtent { image, level } => {
                        f(O, image);
                        f(O, level);
                    }
                    HostOp::ImageLevels { image } => f(O, image),
                    HostOp::Ftz32 { value, .. }
                    | HostOp::FpSignMod { value, .. }
                    | HostOp::Clamp01 { value, .. }
                    | HostOp::SubgroupIAdd { value, .. }
                    | HostOp::SubgroupReduce { value, .. } => f(O, value),
                    HostOp::FpHelper { args, .. } => {
                        let len = args.len as usize;
                        for a in args.ids[..len].$iter() {
                            f(O, a);
                        }
                    }
                    HostOp::Dot2Helper { a, b, acc, .. } => {
                        f(O, a);
                        f(O, b);
                        f(O, acc);
                    }
                    HostOp::LeaderBroadcastStore { after, value, .. } => {
                        f(O, &$($m)? after.0);
                        f(O, value);
                    }
                    HostOp::LeaderBroadcastLoad { after, .. }
                    | HostOp::LoopReport { after, .. } => f(O, &$($m)? after.0),
                    HostOp::LaneBit { mask, .. } => f(O, mask),
                    HostOp::LaneFetch { args, gate, .. } => {
                        let len = args.len as usize;
                        for a in args.ids[..len].$iter() {
                            f(O, a);
                        }
                        if let Some(m) = &$($m)? gate.exec {
                            f(O, m);
                        }
                    }
                    HostOp::RecordCount { bytes, stride } => {
                        f(O, bytes);
                        f(O, stride);
                    }
                    HostOp::SlotDesc { slot, .. } => f(O, slot),
                },
            }
        }
    };
}

op_uses!(op_uses_ref, iter);
op_uses!(op_uses_mut, iter_mut, mut);

impl LaneOp {
    /// The quad permutation of a DPP or `ds_swizzle_b32` whose every source lane lies in the reader's own quad.
    fn quad_perm(self) -> Option<QuadPerm> {
        match self {
            LaneOp::Dpp { ctrl, .. } => ctrl.quad_perm(),
            LaneOp::Swizzle(pattern) => LaneOp::swizzle_quad_perm(pattern),
            _ => None,
        }
    }
}

impl Op {
    /// Single source of op properties for verify, E, F and G.
    #[inline]
    pub fn traits(&self) -> OpTraits {
        let mut t = OpTraits::default();
        match self {
            Op::Mask(MaskOp::Ballot, _) => {
                t.collective = true;
                t.helper_sensitive = true;
            }
            Op::Mask(MaskOp::Helpers, _) => t.helper_sensitive = true,
            Op::Lane(op, _) => {
                let quad = matches!(
                    op,
                    LaneOp::Dpp {
                        ctrl: DppCtrl::Quad(_),
                        ..
                    }
                );
                t.collective = !quad;
                t.derivative = quad;
                t.helper_sensitive = true;
            }
            Op::Mem(m) => {
                t.effect = Some(m.after);
                t.may_trap = true;
                t.volatile = !matches!(m.op, MemOp::Load | MemOp::Bvh)
                    && !matches!(
                        m.op,
                        MemOp::Image(
                            ImageOp::Load { .. }
                                | ImageOp::Sample { .. }
                                | ImageOp::Gather4 { .. }
                                | ImageOp::GetResinfo
                                | ImageOp::GetLod
                        )
                    );
                t.derivative = matches!(
                    m.op,
                    MemOp::Image(
                        ImageOp::Sample {
                            lod: LodMode::Implicit | LodMode::Bias,
                            ..
                        } | ImageOp::Gather4 {
                            lod: LodMode::Implicit | LodMode::Bias,
                            ..
                        } | ImageOp::GetLod
                    )
                );
                t.helper_sensitive = t.derivative;
                t.wave_level = m.space == MemSpace::Scalar;
            }
            Op::Io(io) => {
                t.effect = Some(io.after);
                t.volatile = !matches!(io.op, IoOp::VertexFetch { .. });
                t.helper_sensitive = matches!(io.op, IoOp::Kill { .. } | IoOp::Demote);
                t.wave_level = matches!(io.op, IoOp::Barrier { .. } | IoOp::GsAllocReq { .. });
            }
            Op::Host(host) => match host {
                HostOp::SubgroupAny { .. }
                | HostOp::Elect
                | HostOp::BallotFindLsb { .. }
                | HostOp::BallotFindMsb { .. }
                | HostOp::SubgroupBroadcast { .. }
                | HostOp::SubgroupBroadcastFirst { .. }
                | HostOp::Shuffle { .. }
                | HostOp::ScratchStore { .. }
                | HostOp::ScratchLoad { .. }
                | HostOp::SubgroupIAdd { .. }
                | HostOp::SubgroupReduce { .. } => {
                    t.collective = true;
                }
                HostOp::SubgroupAnyBool { .. } => {
                    t.collective = true;
                    t.wave_level = true;
                }
                HostOp::SubgroupBallot { .. } => {
                    t.collective = true;
                    t.helper_sensitive = true;
                }
                HostOp::PairBallot { .. } | HostOp::PairRead { .. } => {
                    t.collective = true;
                    t.helper_sensitive = true;
                    t.wave_level = true;
                }
                HostOp::LaneFetch { op, .. } => {
                    t.collective = true;
                    t.derivative = matches!(op, LaneOp::Dpp { ctrl: DppCtrl::Quad(_), .. });
                    t.helper_sensitive = true;
                }
                HostOp::SubgroupLocalId
                | HostOp::LaneZero
                | HostOp::BoolLogic { .. }
                | HostOp::LaneExists { .. }
                | HostOp::SamplerHeapSlot { .. }
                | HostOp::BufferLen { .. }
                | HostOp::BindHandle { .. }
                | HostOp::ImageExtent { .. }
                | HostOp::ImageLevels { .. }
                | HostOp::Ftz32 { .. }
                | HostOp::FpSignMod { .. }
                | HostOp::Clamp01 { .. }
                | HostOp::FpHelper { .. }
                | HostOp::Dot2Helper { .. }
                | HostOp::LogicalIndex { .. }
                | HostOp::GuestLaneId { .. }
                | HostOp::LaneBit { .. }
                | HostOp::RecordCount { .. }
                | HostOp::SlotDesc { .. }
                | HostOp::PushWord { .. }
                | HostOp::HostBlockAddress { .. }
                | HostOp::TableWord { .. }
                | HostOp::HeapWord { .. } => {}
                HostOp::WorkgroupBarrier { after, .. }
                | HostOp::LeaderBroadcastStore { after, .. }
                | HostOp::LoopReport { after, .. } => {
                    t.effect = Some(*after);
                    t.volatile = true;
                    t.wave_level = true;
                }
                HostOp::LeaderBroadcastLoad { after, .. } => {
                    t.effect = Some(*after);
                    t.wave_level = true;
                }
                HostOp::VoteClear | HostOp::VotePublish { .. } | HostOp::VoteRead { .. } => {
                    t.collective = true;
                    t.wave_level = true;
                }
            },
            _ => {}
        }
        t
    }

    /// Whether `self` in `stage` lowers to a quad-derivative SPIR-V operation (including a PS quad-local DPP or `ds_swizzle_b32`, a quad swap or broadcast).
    pub fn uses_quad_derivatives(&self, stage: HwStage) -> bool {
        self.traits().derivative
            || (stage == HwStage::Ps
                && matches!(
                    self,
                    Op::Lane(op, _) | Op::Host(HostOp::LaneFetch { op, .. })
                        if op.quad_perm().is_some_and(|p| p != QuadPerm([0, 1, 2, 3]))
                ))
    }

    pub fn operands(&self) -> Operands {
        let mut out = Operands { inline: [ValueId(0); INLINE_OPERANDS], len: 0, at: 0, spill: Vec::new() };
        op_uses_ref(self, &mut |_, v| out.push(*v));
        out
    }

    #[inline]
    pub(in crate::v2) fn for_each_operand(&self, mut visit: impl FnMut(ValueId)) {
        op_uses_ref(self, &mut |_, &id| visit(id));
    }

    pub(in crate::v2) fn is_phi(&self) -> bool {
        matches!(self, Op::Phi(_) | Op::DescriptorPhi(_))
    }
}
