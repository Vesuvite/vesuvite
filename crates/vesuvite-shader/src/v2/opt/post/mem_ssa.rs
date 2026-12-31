#![allow(dead_code, reason = "consumed by cse_hoist and remat in Wave 2")]

use super::seal_mem_meta::is_static_table_cbv;
use crate::v2::cfg::Dominance;
use crate::v2::host::{HostModule, mem_writes_buffer};
use crate::v2::ir::{DescKind, HostOp, ImageOp, IoOp, MemAccess, MemOp, MemSpace, Module, Op, Ty, ValueId};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) enum MemDomain {
    Immutable,
    Device,
    Lds,
    Other,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) enum MemVersion {
    Entry,
    Join(usize),
    After(ValueId),
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct Clobber {
    pub device: bool,
    pub lds: bool,
    pub other: bool,
    pub barrier: bool,
    pub demote: bool,
}

impl Clobber {
    pub const NONE: Self = Self { device: false, lds: false, other: false, barrier: false, demote: false };
    pub const ALL: Self = Self { device: true, lds: true, other: true, barrier: false, demote: false };
    pub const ALL_BARRIER: Self = Self { device: true, lds: true, other: true, barrier: true, demote: false };
    pub const DEMOTE: Self = Self { device: true, lds: true, other: true, barrier: false, demote: true };

    #[inline]
    pub fn merge(&mut self, other: Self) {
        self.device |= other.device;
        self.lds |= other.lds;
        self.other |= other.other;
        self.barrier |= other.barrier;
        self.demote |= other.demote;
    }
}

pub(super) fn classify_clobber(op: &Op) -> Clobber {
    match op {
        Op::Mem(a) => {
            if !op.traits().volatile {
                return Clobber::NONE;
            }
            match a.space {
                MemSpace::Lds => Clobber { lds: true, other: true, ..Clobber::NONE },
                MemSpace::Private | MemSpace::Gds => Clobber { other: true, ..Clobber::NONE },
                MemSpace::Buffer | MemSpace::Scalar | MemSpace::Global | MemSpace::Image => {
                    Clobber { device: true, other: true, ..Clobber::NONE }
                }
                MemSpace::Flat | MemSpace::CodeConst => Clobber::ALL,
            }
        }
        Op::Io(io) => match io.op {
            IoOp::Export { .. } | IoOp::VertexFetch { .. } => Clobber::NONE,
            IoOp::Barrier { .. } | IoOp::GsAllocReq { .. } => Clobber::ALL_BARRIER,
            IoOp::Kill { .. } | IoOp::Demote => Clobber::DEMOTE,
        },
        Op::Host(h) => match h {
            HostOp::WorkgroupBarrier { .. }
            | HostOp::VoteClear
            | HostOp::VotePublish { .. }
            | HostOp::VoteRead { .. } => Clobber::ALL_BARRIER,
            HostOp::LeaderBroadcastStore { .. } | HostOp::ScratchStore { .. } => {
                Clobber { lds: true, other: true, ..Clobber::NONE }
            }
            HostOp::LoopReport { .. } => Clobber { device: true, other: true, ..Clobber::NONE },
            HostOp::SubgroupAny { .. }
            | HostOp::SubgroupAnyBool { .. }
            | HostOp::SubgroupBallot { .. }
            | HostOp::Elect
            | HostOp::BallotFindLsb { .. }
            | HostOp::BallotFindMsb { .. }
            | HostOp::SubgroupBroadcast { .. }
            | HostOp::SubgroupBroadcastFirst { .. }
            | HostOp::Shuffle { .. }
            | HostOp::SubgroupLocalId
            | HostOp::LaneZero
            | HostOp::BoolLogic { .. }
            | HostOp::LaneExists { .. }
            | HostOp::PairBallot { .. }
            | HostOp::PairRead { .. }
            | HostOp::ScratchLoad { .. }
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
            | HostOp::SubgroupIAdd { .. }
            | HostOp::SubgroupReduce { .. }
            | HostOp::LeaderBroadcastLoad { .. }
            | HostOp::LogicalIndex { .. }
            | HostOp::GuestLaneId { .. }
            | HostOp::LaneBit { .. }
            | HostOp::LaneFetch { .. }
            | HostOp::RecordCount { .. }
            | HostOp::SlotDesc { .. }
            | HostOp::PushWord { .. }
            | HostOp::HostBlockAddress { .. }
            | HostOp::TableWord { .. }
            | HostOp::HeapWord { .. } => Clobber::NONE,
        },
        _ => Clobber::NONE,
    }
}

#[inline]
pub(super) fn blocks_domain(c: Clobber, domain: MemDomain) -> bool {
    c.demote
        || match domain {
            MemDomain::Immutable => false,
            MemDomain::Device => c.device || c.barrier,
            MemDomain::Lds => c.lds || c.barrier,
            MemDomain::Other => c.other || c.device || c.lds || c.barrier,
        }
}

pub(super) struct MemoryJoins {
    pub device: Vec<bool>,
    pub lds: Vec<bool>,
    pub other: Vec<bool>,
    pub barrier: Vec<bool>,
}

fn propagate_joins(
    n: usize,
    entry: usize,
    frontier: &[Vec<usize>],
    entry_is_loop: bool,
    mut work: Vec<usize>,
) -> Vec<bool> {
    let mut joins = vec![false; n];
    if work.is_empty() {
        return joins;
    }
    let mut queued = vec![false; n];
    for &b in &work {
        queued[b] = true;
    }
    while let Some(b) = work.pop() {
        for &f in &frontier[b] {
            joins[f] = true;
            if !queued[f] {
                queued[f] = true;
                work.push(f);
            }
        }
    }
    if entry < n {
        joins[entry] |= entry_is_loop;
    }
    joins
}

pub(super) fn compute_joins(m: &Module, dom: &Dominance) -> MemoryJoins {
    let n = m.blocks.len();
    let mut dev_work = Vec::new();
    let mut lds_work = Vec::new();
    let mut oth_work = Vec::new();
    let mut bar_work = Vec::new();
    for b in 0..n {
        if !dom.reachable(b) {
            continue;
        }
        let (mut d, mut l, mut o, mut bar) = (false, false, false, false);
        for &id in &m.blocks[b].instructions {
            let c = classify_clobber(&m.values[id.index()].op);
            d |= c.device;
            l |= c.lds;
            o |= c.other;
            bar |= c.barrier;
        }
        if d {
            dev_work.push(b);
        }
        if l {
            lds_work.push(b);
        }
        if o {
            oth_work.push(b);
        }
        if bar {
            bar_work.push(b);
        }
    }
    if dev_work.is_empty() && lds_work.is_empty() && oth_work.is_empty() && bar_work.is_empty() {
        return MemoryJoins {
            device: vec![false; n],
            lds: vec![false; n],
            other: vec![false; n],
            barrier: vec![false; n],
        };
    }
    let entry = m.entry.0;
    let entry_is_loop = (0..n).any(|b| dom.reachable(b) && m.blocks[b].terminator.edges().any(|e| e.to.0 == entry));
    let frontier = dom.frontiers(m);
    MemoryJoins {
        device: propagate_joins(n, entry, &frontier, entry_is_loop, dev_work),
        lds: propagate_joins(n, entry, &frontier, entry_is_loop, lds_work),
        other: propagate_joins(n, entry, &frontier, entry_is_loop, oth_work),
        barrier: propagate_joins(n, entry, &frontier, entry_is_loop, bar_work),
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Versions {
    device: MemVersion,
    lds: MemVersion,
    other: MemVersion,
    pub barrier: MemVersion,
}

impl Versions {
    pub const ENTRY: Self = Self {
        device: MemVersion::Entry,
        lds: MemVersion::Entry,
        other: MemVersion::Entry,
        barrier: MemVersion::Entry,
    };

    pub fn at_block(b: usize, entry: usize, idom: Option<usize>, joins: &MemoryJoins, exit: &[Self]) -> Self {
        let pick = |join: bool, parent: MemVersion| -> MemVersion {
            if join {
                MemVersion::Join(b)
            } else if b != entry && idom.is_some() {
                parent
            } else {
                MemVersion::Entry
            }
        };
        let p = idom.map_or(Self::ENTRY, |d| exit[d]);
        Self {
            device: pick(joins.device[b], p.device),
            lds: pick(joins.lds[b], p.lds),
            other: pick(joins.other[b], p.other),
            barrier: pick(joins.barrier[b], p.barrier),
        }
    }

    pub fn advance(&mut self, id: ValueId, c: Clobber) {
        if c.device {
            self.device = MemVersion::After(id);
        }
        if c.lds {
            self.lds = MemVersion::After(id);
        }
        if c.other {
            self.other = MemVersion::After(id);
        }
        if c.barrier {
            self.barrier = MemVersion::After(id);
        }
    }

    pub fn get(&self, domain: MemDomain) -> MemVersion {
        match domain {
            MemDomain::Immutable => MemVersion::Entry,
            MemDomain::Device => self.device,
            MemDomain::Lds => self.lds,
            MemDomain::Other => self.other,
        }
    }
}

pub(super) fn module_read_only_buffers(host: &HostModule) -> bool {
    if host.mem_meta.sealed {
        return host.mem_meta.read_only_buffers;
    }
    !host.module.values.iter().any(|v| matches!(&v.op, Op::Mem(a) if mem_writes_buffer(&host.module, a)))
}

fn mem_writes_image(a: &MemAccess) -> bool {
    matches!(a.op, MemOp::Store | MemOp::Atomic { .. } | MemOp::Image(ImageOp::Store { .. }))
        && matches!(a.space, MemSpace::Image | MemSpace::Flat)
}

pub(super) fn module_read_only_images(host: &HostModule) -> bool {
    !host.module.values.iter().any(|v| matches!(&v.op, Op::Mem(a) if mem_writes_image(a)))
}

fn classify_load_space_domain(host: &HostModule, a: &MemAccess, ro_buffers: bool) -> MemDomain {
    match a.space {
        MemSpace::CodeConst => MemDomain::Immutable,
        MemSpace::Lds => MemDomain::Lds,
        MemSpace::Private | MemSpace::Gds | MemSpace::Flat => MemDomain::Other,
        MemSpace::Buffer | MemSpace::Scalar | MemSpace::Global => {
            if ro_buffers {
                return MemDomain::Immutable;
            }
            // F533 permits buffer writes to alias ordinary CBV and SRV views, while static table CBVs carry a per-view proof.
            let immutable_cbv = if host.mem_meta.sealed {
                host.has_immutable_cbv(a)
            } else {
                a.descriptor.is_some_and(|d| is_static_table_cbv(&host.module, d))
            };
            if immutable_cbv {
                MemDomain::Immutable
            } else {
                MemDomain::Device
            }
        }
        MemSpace::Image => {
            if a.op == MemOp::Image(ImageOp::GetResinfo) {
                MemDomain::Immutable
            } else {
                let is_typed_buf = a.descriptor.is_some_and(|d| {
                    host.module
                        .values
                        .get(d.index())
                        .is_some_and(|v| v.ty == Ty::Desc(DescKind::TypedBuffer))
                });
                if is_typed_buf && ro_buffers {
                    MemDomain::Immutable
                } else {
                    MemDomain::Device
                }
            }
        }
    }
}

pub(super) fn load_domain(host: &HostModule, mem_id: ValueId, a: &MemAccess, ro_buffers: bool) -> Option<MemDomain> {
    if !matches!(a.op, MemOp::Load | MemOp::Image(ImageOp::Load { .. } | ImageOp::GetResinfo)) {
        return None;
    }
    let t = host.module.values.get(mem_id.index())?.op.traits();
    if t.volatile || t.derivative || t.helper_sensitive || a.flags.glc || a.flags.dlc || a.flags.tfe || a.flags.lwe {
        return None;
    }
    Some(classify_load_space_domain(host, a, ro_buffers))
}

pub(super) fn remat_load_domain(
    host: &HostModule,
    mem_id: ValueId,
    a: &MemAccess,
    ro_buffers: bool,
    sample_ro_images: Option<bool>,
) -> Option<MemDomain> {
    if host.mem_meta.mem_plan.get(&mem_id).is_some_and(|p| p.already_guarded) {
        return None;
    }
    let val = host.module.values.get(mem_id.index())?;
    let t = val.op.traits();
    if val.guard.is_some()
        || t.volatile
        || t.derivative
        || t.helper_sensitive
        || a.flags.glc
        || a.flags.dlc
        || a.flags.tfe
        || a.flags.lwe
        || val.op.uses_quad_derivatives(host.module.stage)
    {
        return None;
    }
    if matches!(a.op, MemOp::Image(ImageOp::Sample { .. } | ImageOp::Gather4 { .. })) {
        let ro_images = sample_ro_images?;
        return (a.space == MemSpace::Image)
            .then_some(if ro_images { MemDomain::Immutable } else { MemDomain::Device });
    }
    if !matches!(a.op, MemOp::Load | MemOp::Image(ImageOp::Load { .. } | ImageOp::GetResinfo)) {
        return None;
    }
    Some(classify_load_space_domain(host, a, ro_buffers))
}
