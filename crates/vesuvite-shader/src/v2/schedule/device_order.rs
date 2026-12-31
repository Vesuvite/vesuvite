//! What each group barrier owes the card's memory, and which views must show one invocation's writes to another.
use super::{Action, ScheduledBlock, Step, writes_device_memory};
use crate::v2::cfg::BlockId;
use crate::v2::contracts::Released;
use crate::v2::host::{DescFlags, HostModule, RelaxedView};
use crate::v2::ir::{DescKind, FxMap, HandleKey, HostOp, HostScope, ImageOp, MemAccess, MemOp, MemSpace, Module, Op, Ty, ValueId};
use crate::v2::wave::barriers::is_barrier;
use crate::v2::write_order::{Fact, entry_facts};

#[cfg(test)]
mod tests;

/// Kinds of device memory. Two views of one kind may share memory whatever they are bound to (F533, and picture slots with one
/// address); a picture and a buffer never do while both are in use.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(in crate::v2) struct Memories(u8);

impl Memories {
    pub(in crate::v2) const NONE: Self = Self(0);
    pub(in crate::v2) const BUFFERS: Self = Self(1);
    pub(in crate::v2) const IMAGES: Self = Self(2);
    pub(in crate::v2) const ALL: Self = Self(3);

    pub(in crate::v2) const fn holds(self, kind: Self) -> bool {
        self.0 & kind.0 == kind.0
    }

    pub(in crate::v2) const fn is_none(self) -> bool {
        self.0 == 0
    }

    const fn or(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    const fn both(self, other: Self) -> Self {
        Self(self.0 & other.0)
    }

    const fn without(self, other: Self) -> Self {
        Self(self.0 & !other.0)
    }
}

/// How far a group barrier reaches beyond shared memory, least first.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
pub(in crate::v2) enum Reach {
    /// Nothing on its two sides can meet in device memory.
    #[default]
    Shared,
    /// Reads before it may meet writes after it: the group's accesses keep their order, but no write has to become visible.
    Group,
    /// A write before it may meet a read or a write after it.
    Device,
}

/// The device memory some steps read and write.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Touch {
    reads: Memories,
    writes: Memories,
}

impl Fact for Touch {
    fn join(self, other: Self) -> Self {
        Self { reads: self.reads.or(other.reads), writes: self.writes.or(other.writes) }
    }
}

impl Touch {
    /// An atomic or a GLC or DLC access may tell another group of any write before it, or be told of one.
    const PUBLISHES: Self = Self { reads: Memories::ALL, writes: Memories::ALL };

    fn of(m: &Module, host: Option<&HostModule>, step: &Step) -> Self {
        match &m.values[step.value.index()].op {
            Op::Mem(a) if step.action != Action::Barrier => Self::of_access(m, host, step.value, a),
            _ => Self::default(),
        }
    }

    fn of_access(m: &Module, host: Option<&HostModule>, id: ValueId, a: &MemAccess) -> Self {
        let described = a.descriptor.map(|d| m.values[d.index()].ty);
        let kind = match (a.space, described) {
            (MemSpace::Lds | MemSpace::Private | MemSpace::CodeConst, _) => return Self::default(),
            (MemSpace::Buffer | MemSpace::Scalar | MemSpace::Global, _) => Memories::BUFFERS,
            (MemSpace::Image, Some(Ty::Desc(DescKind::Image(_)))) => Memories::IMAGES,
            (MemSpace::Image, Some(Ty::Desc(DescKind::Buffer | DescKind::TypedBuffer))) => Memories::BUFFERS,
            (MemSpace::Image | MemSpace::Flat | MemSpace::Gds, _) => Memories::ALL,
        };
        match a.op {
            MemOp::Atomic { .. } => Self::PUBLISHES,
            _ if a.flags.glc || a.flags.dlc => Self::PUBLISHES,
            MemOp::Store | MemOp::Image(ImageOp::Store { .. }) => Self { writes: kind, ..Self::default() },
            MemOp::Image(ImageOp::GetResinfo | ImageOp::GetLod) => Self::default(),
            MemOp::Load | MemOp::Bvh | MemOp::Image(_) if host.is_some_and(|h| never_written(h, id, a)) => Self::default(),
            MemOp::Load | MemOp::Bvh | MemOp::Image(_) => Self { reads: kind, ..Self::default() },
        }
    }

    fn reach(self, after: Self) -> Reach {
        if !self.writes.both(after.reads.or(after.writes)).is_none() {
            Reach::Device
        } else if !self.reads.both(after.writes).is_none() {
            Reach::Group
        } else {
            Reach::Shared
        }
    }
}

/// `a` loads declared constants, which D3D12 lets nothing write while they are bound.
pub(in crate::v2) fn loads_constants(host: &HostModule, id: ValueId, a: &MemAccess) -> bool {
    let planned = host.mem_meta.mem_plan.get(&id);
    a.op == MemOp::Load
        && (host.has_immutable_cbv(a) || planned.is_some_and(|p| p.by_address || p.relaxed_view == Some(RelaxedView::Constant)))
}

/// D3D12 lets no write reach what `a` reads while this program runs: declared constants, or a picture bound for sampling. A
/// declared buffer view is no such promise (F533).
fn never_written(host: &HostModule, id: ValueId, a: &MemAccess) -> bool {
    if loads_constants(host, id, a) {
        return true;
    }
    let sampled = |d: ValueId| match host.module.values[d.index()].op {
        Op::Host(HostOp::BindHandle { key: HandleKey::Image { storage, .. }, .. }) => !storage,
        Op::Host(HostOp::SlotDesc { kind: DescKind::Image(_), .. }) => {
            host.mem_meta.desc_flags.get(d.index()).is_some_and(|f| f.contains(DescFlags::READ_ONLY))
        }
        _ => false,
    };
    a.space == MemSpace::Image && !a.flags.inferred_kind && a.descriptor.is_some_and(sampled)
}

/// What a schedule's barriers owe device memory.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(in crate::v2) struct DeviceOrder {
    /// The guest barriers and device fences that owe more than shared memory.
    reach: FxMap<ValueId, Reach>,
    /// Kinds in which one invocation may read, behind a barrier, what another wrote before it: their written views are `Coherent`.
    pub(in crate::v2) coherent: Memories,
    /// Kinds a barrier orders without that: their written views stay `Aliased`, as the bindings behind them may share memory.
    pub(in crate::v2) aliased: Memories,
}

impl DeviceOrder {
    pub(super) fn of(m: &Module, host: Option<&HostModule>, blocks: &[ScheduledBlock], released: Released) -> Self {
        let device_writes = blocks.iter().flat_map(|b| &b.steps).any(|s| writes_device_memory(&m.values[s.value.index()].op));
        // The least a barrier may be: our own fences stand where two halves of a wave meet in device memory. Without a write here
        // no group of this dispatch writes, so even an atomic's news would lead to nothing.
        let least = |s: &Step| match &m.values[s.value.index()].op {
            Op::Host(HostOp::WorkgroupBarrier { scope: HostScope::Device, .. }) => Some(Reach::Group),
            op if device_writes && is_barrier(op) => Some(Reach::Shared),
            _ => None,
        };
        if !blocks.iter().flat_map(|b| &b.steps).any(|s| least(s).is_some()) {
            return Self::default();
        }
        let touches: Vec<Vec<Touch>> =
            blocks.iter().map(|b| b.steps.iter().map(|s| Touch::of(m, host, s)).collect()).collect();
        let whole: Vec<Touch> = touches.iter().map(|t| t.iter().fold(Touch::default(), |x, &y| x.join(y))).collect();
        let at: FxMap<BlockId, usize> = blocks.iter().enumerate().map(|(i, b)| (b.block, i)).collect();
        let mut next = vec![Vec::new(); blocks.len()];
        let mut back = vec![Vec::new(); blocks.len()];
        for (i, b) in blocks.iter().enumerate() {
            for to in m.blocks[b.block.0].terminator.edges().map(|e| at[&e.to]) {
                next[i].push(to);
                back[to].push(i);
            }
        }
        let through = |edges: &[Vec<usize>]| {
            entry_facts(blocks.len(), |b, visit| edges[b].iter().for_each(|&to| visit(to)), |b, t: Touch| t.join(whole[b]))
        };
        let (before, after) = (through(&next), through(&back));
        let mut order = Self::default();
        for (i, b) in blocks.iter().enumerate() {
            let mut later = vec![after[i]; b.steps.len()];
            for k in (1..b.steps.len()).rev() {
                later[k - 1] = later[k].join(touches[i][k]);
            }
            let mut earlier = before[i];
            for (k, step) in b.steps.iter().enumerate() {
                if let Some(least) = least(step) {
                    let reach = if released.narrow_barriers { earlier.reach(later[k]).max(least) } else { Reach::Device };
                    order.reach.insert(step.value, reach);
                    order.coherent = order.coherent.or(earlier.writes.both(later[k].reads));
                }
                earlier = earlier.join(touches[i][k]);
            }
        }
        if !released.plain_views {
            order.coherent = Memories::ALL;
        }
        order.aliased = Memories::ALL.without(order.coherent);
        order
    }

    pub(in crate::v2) fn reach(&self, barrier: ValueId) -> Reach {
        self.reach.get(&barrier).copied().unwrap_or_default()
    }
}
