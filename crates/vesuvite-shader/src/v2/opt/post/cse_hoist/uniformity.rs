use super::super::PostCtx;
use super::super::remat::CfgLoops;
use crate::v2::host::{DescFlags, HostModule};
use crate::v2::ir::{
    Address, EffectId, HostOp, Input, LaneOp, MaskOp, MemOp, MemSpace, Module, Op, ResourceProvenance, ScratchLoadKind,
    ScratchStoreKind, SysValue, Value, ValueId,
};

/// How alike the lanes that run one instance of a value in a host subgroup find it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::v2::opt::post) enum Sameness {
    Varying,
    /// Uniform to the pressure models only: a mask, descriptor or memory fact nothing here proves for every lane.
    Assumed,
    /// Proven equal, from constants, group ids and subgroup ops the driver takes for uniform itself.
    Native,
    /// Proven equal, but read back from shared memory, which the driver takes for per-lane data; `at` is the RPO position of the last such read.
    Readback { at: u32 },
}

impl Sameness {
    pub(in crate::v2::opt::post) fn is_proven(self) -> bool {
        matches!(self, Self::Native | Self::Readback { .. })
    }

    /// The class of a pure function of two values.
    fn and(self, other: Self) -> Self {
        match (self, other) {
            (Self::Varying, _) | (_, Self::Varying) => Self::Varying,
            (Self::Assumed, _) | (_, Self::Assumed) => Self::Assumed,
            (Self::Readback { at: a }, Self::Readback { at: b }) => Self::Readback { at: a.max(b) },
            (r @ Self::Readback { .. }, _) | (_, r) => r,
        }
    }
}

/// Every value's [`Sameness`]; with `loops`, a value read outside a loop it was computed in is no longer proven.
pub(in crate::v2::opt::post) struct SubgroupWords<'a> {
    class: Vec<Sameness>,
    /// RPO position of each value's block; `u32::MAX` while the walk has not reached it.
    home: Vec<u32>,
    rpo_blocks: &'a [usize],
    loops: Option<&'a CfgLoops>,
}

impl<'a> SubgroupWords<'a> {
    pub(in crate::v2::opt::post) fn proven(
        host: &HostModule,
        ctx: &PostCtx<'_>,
        rpo_blocks: &'a [usize],
        loops: &'a CfgLoops,
    ) -> Self {
        Self::solve(host, ctx, rpo_blocks, Some(loops))
    }

    fn solve(host: &HostModule, ctx: &PostCtx<'_>, rpo_blocks: &'a [usize], loops: Option<&'a CfgLoops>) -> Self {
        let m = &host.module;
        let n = m.values.len();
        let mut words = Self { class: vec![Sameness::Varying; n], home: vec![u32::MAX; n], rpo_blocks, loops };
        let mut need_extra = false;
        // In valid SSA RPO order, every non-Phi operand is finalized before its uses.
        for (pos, &b) in rpo_blocks.iter().enumerate() {
            for &id in &m.blocks[b].instructions {
                words.home[id.index()] = pos as u32;
                words.class[id.index()] = words.classify(host, ctx, id, pos, &mut need_extra);
            }
        }
        if !need_extra {
            return words;
        }
        for i in 0..n {
            if words.home[i] == u32::MAX && seed(host, ctx, i, u32::MAX) != Sameness::Varying {
                words.class[i] = Sameness::Assumed;
            }
        }
        let mut dummy = false;
        for _ in 0..16 {
            let mut changed = false;
            for (pos, &b) in rpo_blocks.iter().enumerate() {
                for &id in &m.blocks[b].instructions {
                    if words.class[id.index()] == Sameness::Varying {
                        words.class[id.index()] = words.classify(host, ctx, id, pos, &mut dummy);
                        changed |= words.class[id.index()] != Sameness::Varying;
                    }
                }
            }
            if !changed {
                break;
            }
        }
        words
    }

    /// The class of `v` as the block at RPO position `pos` reads it.
    pub(in crate::v2::opt::post) fn at(&self, v: ValueId, pos: usize) -> Sameness {
        let class = self.class.get(v.index()).copied().unwrap_or(Sameness::Varying);
        match self.loops {
            Some(loops) if class.is_proven() && self.home[v.index()] as usize != pos => {
                let block = |p: usize| self.rpo_blocks.get(p).map_or(&[][..], |&b| &loops.block_loops[b]);
                let around = block(pos);
                let within = block(self.home[v.index()] as usize).iter().all(|h| around.contains(h));
                if within { class } else { Sameness::Assumed }
            }
            _ => class,
        }
    }

    fn read(&self, v: ValueId, pos: usize, need_extra: &mut bool) -> Sameness {
        *need_extra |= self.home.get(v.index()) == Some(&u32::MAX);
        self.at(v, pos)
    }

    fn operands(&self, op: &Op, pos: usize, need_extra: &mut bool) -> Sameness {
        let mut all = Sameness::Native;
        op.for_each_operand(|u| all = all.and(self.read(u, pos, need_extra)));
        all
    }

    fn classify(&self, host: &HostModule, ctx: &PostCtx<'_>, id: ValueId, pos: usize, need_extra: &mut bool) -> Sameness {
        let seed = seed(host, ctx, id.index(), pos as u32);
        if self.loops.is_none() && seed != Sameness::Varying {
            return seed;
        }
        let class = self.combine(&host.module, id, seed, pos, need_extra);
        if class.is_proven() && !self.op_is_shared(&host.module, id, pos) { Sameness::Assumed } else { class }
    }

    /// Whether the op of `id` gives every lane that runs it one result when its operands are the same.
    fn op_is_shared(&self, m: &Module, id: ValueId, pos: usize) -> bool {
        let v = &m.values[id.index()];
        // A lane the guard leaves out reads zero.
        if v.guard.is_some() {
            return false;
        }
        let once = |x: ValueId| self.at(x, pos).is_proven();
        match &v.op {
            // The lane read may be off, or past the subgroup, and its value is undefined then.
            Op::Lane(..) | Op::DescWord { .. } | Op::Descriptor(ResourceProvenance::Table { .. } | ResourceProvenance::Heap { .. }) => false,
            // A lane or mask each lane sees its own way elects more than one writer.
            Op::Host(HostOp::ScratchLoad { slot, kind: ScratchLoadKind::LaneScalar { .. } | ScratchLoadKind::FirstLane { .. }, .. }) => {
                match m.values[slot.index()].op {
                    Op::Host(HostOp::ScratchStore { kind: ScratchStoreKind::LaneScalar { lane, .. }, .. }) => once(lane),
                    Op::Host(HostOp::ScratchStore { kind: ScratchStoreKind::FirstLane { exec, .. }, .. }) => once(exec),
                    _ => false,
                }
            }
            Op::Host(h) => matches!(
                h,
                HostOp::SubgroupAny { .. }
                    | HostOp::SubgroupAnyBool { .. }
                    | HostOp::SubgroupBallot { .. }
                    | HostOp::SubgroupBroadcastFirst { .. }
                    | HostOp::SubgroupIAdd { scan: false, .. }
                    | HostOp::SubgroupReduce { .. }
                    | HostOp::VoteRead { .. }
                    | HostOp::LeaderBroadcastLoad { .. }
                    | HostOp::ScratchLoad { .. }
                    | HostOp::BoolLogic { .. }
                    | HostOp::Ftz32 { .. }
                    | HostOp::FpSignMod { .. }
                    | HostOp::Clamp01 { .. }
                    | HostOp::FpHelper { .. }
                    | HostOp::Dot2Helper { .. }
                    // Nothing writes this memory while a shader runs, so equal operands read one word.
                    | HostOp::PushWord { .. }
                    | HostOp::HostBlockAddress { .. }
                    | HostOp::TableWord { .. }
                    | HostOp::HeapWord { .. }
            ),
            _ => true,
        }
    }

    fn combine(&self, m: &Module, id: ValueId, seed: Sameness, pos: usize, need_extra: &mut bool) -> Sameness {
        let v = &m.values[id.index()];
        match (seed, &v.op) {
            (Sameness::Readback { .. }, _) | (_, Op::Bits(_)) => return seed,
            // Read off a mask: as proven as the mask is.
            (Sameness::Assumed, Op::Mask(..)) => {
                let mask = self.operands(&v.op, pos, &mut false);
                return if mask.is_proven() { mask } else { seed };
            }
            _ => {}
        }
        let derived = self.derived(m, v, pos, need_extra);
        match (seed, derived) {
            (Sameness::Varying, _) => derived,
            (_, Sameness::Readback { .. }) => derived,
            (Sameness::Assumed, Sameness::Native) => derived,
            _ => seed,
        }
    }

    fn derived(&self, m: &Module, v: &Value, pos: usize, need_extra: &mut bool) -> Sameness {
        let guard = v.guard.map_or(Sameness::Native, |g| self.read(g.0, pos, need_extra));
        if guard == Sameness::Varying {
            return guard;
        }
        let op = match &v.op {
            Op::Loaded(EffectId(e)) => self.read(*e, pos, need_extra),
            Op::Mem(a) if a.op == MemOp::Load && a.space == MemSpace::CodeConst && a.guard.is_none() => {
                // A lane outside the access reads zero.
                let all_lanes = matches!(m.values[a.lanes.0.index()].op, Op::EntryExec);
                self.address(&a.address, pos, need_extra).and(if all_lanes { Sameness::Native } else { Sameness::Assumed })
            }
            Op::Select { .. }
            | Op::Compose(_)
            | Op::Extract { .. }
            | Op::Bitcast(_)
            | Op::DescWord { .. }
            | Op::Int(..)
            | Op::Fp(..)
            | Op::Cvt(..)
            | Op::Descriptor(ResourceProvenance::Table { .. } | ResourceProvenance::Heap { .. })
            | Op::Lane(LaneOp::Read, _)
            | Op::Mask(
                MaskOp::And
                | MaskOp::Or
                | MaskOp::Xor
                | MaskOp::AndN2
                | MaskOp::OrN2
                | MaskOp::Not
                | MaskOp::Nand
                | MaskOp::Nor
                | MaskOp::Xnor
                | MaskOp::Wqm
                | MaskOp::FromBits,
                _,
            ) => self.operands(&v.op, pos, need_extra),
            Op::Host(h) if is_propagating_uniform_host(*h) => self.operands(&v.op, pos, need_extra),
            _ => Sameness::Varying,
        };
        guard.and(op)
    }

    fn address(&self, addr: &Address, pos: usize, need_extra: &mut bool) -> Sameness {
        let mut all = Sameness::Native;
        let mut add = |v: ValueId| all = all.and(self.read(v, pos, need_extra));
        match addr {
            Address::None => {}
            Address::Offset { index, offset, soffset, .. } => [index, offset, soffset].into_iter().flatten().copied().for_each(add),
            Address::BufferSlot { slot, byte } => [*slot, *byte].into_iter().for_each(add),
            Address::Pointer { address, offset, .. } => {
                add(*address);
                offset.iter().copied().for_each(add);
            }
            Address::Lds { address, .. } => add(*address),
            Address::Image { coords, offset, bias, compare, lod, gradients } => {
                coords.iter().chain(gradients).copied().for_each(&mut add);
                [offset, bias, compare, lod].into_iter().flatten().copied().for_each(add);
            }
            Address::Ray(parts) => parts.iter().copied().for_each(add),
        }
        all
    }
}

/// Per value, whether the register model may count it once for the host subgroup.
pub(in crate::v2::opt::post) fn compute_uniformity(
    host: &HostModule,
    ctx: &PostCtx<'_>,
    rpo_blocks: &[usize],
) -> Vec<bool> {
    let words = SubgroupWords::solve(host, ctx, rpo_blocks, None);
    words.class.into_iter().map(|c| c != Sameness::Varying).collect()
}

/// What value `i`'s op says by itself, before its operands are looked at.
fn seed(host: &HostModule, ctx: &PostCtx<'_>, i: usize, pos: u32) -> Sameness {
    let v = &host.module.values[i];
    if matches!(v.op, Op::Bits(_)) {
        return Sameness::Native;
    }
    let own = match &v.op {
        _ if v.guard.is_some() => Sameness::Varying,
        Op::Input(Input::UserSgpr(_))
        | Op::Sys(SysValue::WorkgroupId(_) | SysValue::GroupInfo | SysValue::WaveInGroup | SysValue::Pc(_))
        | Op::Descriptor(ResourceProvenance::Root { .. } | ResourceProvenance::ImmediateSampler(_))
        | Op::Mask(MaskOp::Ballot | MaskOp::Launch | MaskOp::Helpers, _) => Sameness::Native,
        Op::Lane(LaneOp::ReadFirst, _)
        | Op::Mask(MaskOp::Any | MaskOp::Count | MaskOp::FindLsb | MaskOp::ToBits | MaskOp::Half { .. }, _) => {
            Sameness::Assumed
        }
        Op::Host(h) => seed_host(*h, pos),
        Op::Mem(a) if a.op == MemOp::Load && a.space == MemSpace::Scalar && a.guard.is_none() => Sameness::Assumed,
        _ => Sameness::Varying,
    };
    if matches!(own, Sameness::Readback { .. }) {
        return own;
    }
    if ctx.guest_uniform(host, ValueId(i as u32)) {
        return Sameness::Native;
    }
    let slot = host.mem_meta.desc_flags.get(i).is_some_and(|f| f.contains(DescFlags::UNIFORM_SLOT));
    if slot && own == Sameness::Varying { Sameness::Assumed } else { own }
}

fn seed_host(h: HostOp, pos: u32) -> Sameness {
    match h {
        HostOp::PushWord { .. }
        | HostOp::HostBlockAddress { .. }
        | HostOp::TableWord { .. }
        | HostOp::SubgroupAny { .. }
        | HostOp::SubgroupAnyBool { .. }
        | HostOp::SubgroupBallot { .. }
        | HostOp::SubgroupBroadcast { .. }
        | HostOp::SubgroupBroadcastFirst { .. }
        | HostOp::SubgroupIAdd { scan: false, .. }
        | HostOp::SubgroupReduce { .. } => Sameness::Native,
        HostOp::PairBallot { .. } => Sameness::Assumed,
        // The bits a `VotePublish` found are per lane, but all in the word the read loads.
        HostOp::VoteRead { .. }
        | HostOp::LeaderBroadcastLoad { .. }
        | HostOp::ScratchLoad {
            kind: ScratchLoadKind::LaneScalar { .. }
                | ScratchLoadKind::FirstLane { .. }
                | ScratchLoadKind::MaskWords {
                    op: MaskOp::Any | MaskOp::Count | MaskOp::FindLsb | MaskOp::ToBits | MaskOp::Half { .. },
                    extra: None,
                },
            ..
        } => Sameness::Readback { at: pos },
        // As its operands: `is_propagating_uniform_host`.
        HostOp::HeapWord { .. } => Sameness::Varying,
        _ => Sameness::Varying,
    }
}

fn is_propagating_uniform_host(h: HostOp) -> bool {
    matches!(
        h,
        HostOp::BoolLogic { .. }
            | HostOp::BallotFindLsb { .. }
            | HostOp::BallotFindMsb { .. }
            | HostOp::SamplerHeapSlot { .. }
            | HostOp::BufferLen { .. }
            | HostOp::BindHandle { .. }
            | HostOp::ImageExtent { .. }
            | HostOp::ImageLevels { .. }
            | HostOp::RecordCount { .. }
            | HostOp::SlotDesc { .. }
            | HostOp::HeapWord { .. }
            | HostOp::Ftz32 { .. }
            | HostOp::FpSignMod { .. }
            | HostOp::Clamp01 { .. }
            | HostOp::FpHelper { .. }
            | HostOp::Dot2Helper { .. }
            | HostOp::Shuffle { .. }
    )
}
