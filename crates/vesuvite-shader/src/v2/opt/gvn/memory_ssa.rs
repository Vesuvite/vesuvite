//! Per-domain memory SSA versions, clobber classification, and module-wide write summary for GVN.
use super::super::super::ir::{DescKind, FxMap, FxSet, IoOp, MemAccess, MemSpace, Module, Op, OpTraits, Ty, ValueId};
use super::super::{Forward, Tree};
use super::keys::{BindingKey, DESC_WALK_DEPTH, DescLeaf, RoDesc, collect_desc_leaves, resolve_ro_buffer_desc};
use std::cell::OnceCell;

/// Maximum dominator-tree depth distance for cross-block `Domain::Immutable` load GVN reuse.
pub(super) const MAX_IMMUTABLE_LOAD_DOM_DIST: u32 = 3;

/// Per-load metadata tracked in `GvnScratch` to validate memory/barrier/loop/dominator reuse bounds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct LoadMeta {
    pub(super) domain: Domain,
    pub(super) version: Version,
    pub(super) block: usize,
    pub(super) barrier: Version,
}

/// Memory domain a mergeable load observes: immutable loads never alias any volatile effect.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(in crate::v2::opt) enum Domain {
    Immutable,
    Device,
    Lds,
    Other,
}

/// The memory state a read observes: SSA of one per-domain memory version.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) enum Version {
    Entry,
    Join(usize),
    After(ValueId),
}

/// Which mutable memory domains a volatile effect may modify or synchronize.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct Clobber {
    device: bool,
    lds: bool,
    other: bool,
}

impl Clobber {
    const NONE: Self = Self { device: false, lds: false, other: false };
    const ALL: Self = Self { device: true, lds: true, other: true };
}

/// Classifies which mutable memory domains `op` clobbers; exports do not mutate shader-readable memory.
#[inline]
pub(super) fn clobbers_with_traits(op: &Op, t: OpTraits) -> Clobber {
    if t.effect.is_none() || !t.volatile {
        return Clobber::NONE;
    }
    match op {
        Op::Mem(a) => match a.space {
            MemSpace::Lds => Clobber { device: false, lds: true, other: true },
            MemSpace::Private | MemSpace::Gds => Clobber { device: false, lds: false, other: true },
            MemSpace::Buffer | MemSpace::Scalar | MemSpace::Global | MemSpace::Image => {
                Clobber { device: true, lds: false, other: true }
            }
            MemSpace::Flat | MemSpace::CodeConst => Clobber::ALL,
        },
        Op::Io(io) => match io.op {
            IoOp::Export { .. } | IoOp::VertexFetch { .. } => Clobber::NONE,
            IoOp::Barrier { .. } | IoOp::Kill { .. } | IoOp::Demote | IoOp::GsAllocReq { .. } => Clobber::ALL,
        },
        _ => Clobber::ALL,
    }
}

/// Per-domain block-entry join flags: iterated dominance frontier of clobbering blocks, plus entry loop header.
pub(super) struct MemoryJoins {
    device: Vec<bool>,
    lds: Vec<bool>,
    other: Vec<bool>,
    barrier: Vec<bool>,
}

fn propagate_joins(n: usize, entry: usize, frontier: &[Vec<usize>], entry_is_loop: bool, mut work: Vec<usize>) -> Vec<bool> {
    let mut joins = vec![false; n];
    if work.is_empty() {
        return joins;
    }
    let mut queued = vec![false; n];
    work.iter().for_each(|&b| queued[b] = true);
    while let Some(b) = work.pop() {
        for &f in &frontier[b] {
            joins[f] = true;
            if !queued[f] {
                queued[f] = true;
                work.push(f);
            }
        }
    }
    joins[entry] |= entry_is_loop;
    joins
}

/// Active mutable memory versions during the dominator-tree walk.
#[derive(Clone, Copy, Debug)]
pub(super) struct Versions {
    device: Version,
    lds: Version,
    other: Version,
    pub(super) barrier: Version,
}

impl Versions {
    pub(super) const ENTRY: Self = Self {
        device: Version::Entry,
        lds: Version::Entry,
        other: Version::Entry,
        barrier: Version::Entry,
    };

    pub(super) fn at_block(b: usize, entry: usize, idom: Option<usize>, joins: &MemoryJoins, exit: &[Self]) -> Self {
        let pick = |join: bool, parent: Version| -> Version {
            if join {
                Version::Join(b)
            } else if b != entry && idom.is_some() {
                parent
            } else {
                Version::Entry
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

    pub(super) fn advance(&mut self, id: ValueId, c: Clobber) {
        if c.device {
            self.device = Version::After(id);
        }
        if c.lds {
            self.lds = Version::After(id);
        }
        if c.other {
            self.other = Version::After(id);
        }
    }

    pub(super) fn advance_barrier(&mut self, id: ValueId) {
        self.barrier = Version::After(id);
    }

    pub(super) fn get(&self, domain: Domain) -> Version {
        match domain {
            Domain::Immutable => Version::Entry,
            Domain::Device => self.device,
            Domain::Lds => self.lds,
            Domain::Other => self.other,
        }
    }
}

/// Module-wide summary of reachable mutating memory ops, shared across GVN, `pre_hoist` and `split_scalar_loads`.
#[derive(Default)]
pub(in crate::v2::opt) struct WriteSummary {
    written_bindings: FxSet<BindingKey>,
    writes_buffer_uav: bool,
    writes_unknown_or_dynamic_buffer: bool,
    writes_bda: bool,
    writes_flat: bool,
    writes_lds: bool,
    writes_gds: bool,
    writes_private: bool,
    has_dynamic_image_write: bool,
    dev_clobbers: Vec<usize>,
    lds_clobbers: Vec<usize>,
    oth_clobbers: Vec<usize>,
    barrier_blocks: Vec<usize>,
    joins: OnceCell<MemoryJoins>,
}

impl WriteSummary {
    pub(in crate::v2::opt) fn scan(m: &Module, tree: &Tree) -> Self {
        let n = m.blocks.len();
        let mut s = Self::default();
        let mut seen = Vec::new();
        let mut leaves = Vec::new();
        for b in 0..n {
            if !tree.dom.reachable(b) {
                continue;
            }
            let (mut d, mut l, mut o, mut bar) = (false, false, false, false);
            for &id in &m.blocks[b].instructions {
                let v = &m.values[id.index()];
                match &v.op {
                    Op::Mem(a) => {
                        let t = v.op.traits();
                        if t.volatile {
                            s.record_mem(m, a, &mut seen, &mut leaves);
                            let c = clobbers_with_traits(&v.op, t);
                            d |= c.device;
                            l |= c.lds;
                            o |= c.other;
                        }
                    }
                    Op::Io(io) => {
                        if matches!(io.op, IoOp::Barrier { .. }) {
                            bar = true;
                        }
                        let c = clobbers_with_traits(&v.op, v.op.traits());
                        d |= c.device;
                        l |= c.lds;
                        o |= c.other;
                    }
                    Op::Host(_) => {
                        let c = clobbers_with_traits(&v.op, v.op.traits());
                        d |= c.device;
                        l |= c.lds;
                        o |= c.other;
                    }
                    _ => {}
                }
            }
            if d {
                s.dev_clobbers.push(b);
            }
            if l {
                s.lds_clobbers.push(b);
            }
            if o {
                s.oth_clobbers.push(b);
            }
            if bar {
                s.barrier_blocks.push(b);
            }
        }
        s
    }

    pub(super) fn joins(&self, m: &Module, tree: &Tree) -> &MemoryJoins {
        self.joins.get_or_init(|| {
            let (frontier, entry_is_loop) = tree.frontiers(m);
            let n = m.blocks.len();
            let entry = m.entry.0;
            MemoryJoins {
                device: propagate_joins(n, entry, frontier, entry_is_loop, self.dev_clobbers.clone()),
                lds: propagate_joins(n, entry, frontier, entry_is_loop, self.lds_clobbers.clone()),
                other: propagate_joins(n, entry, frontier, entry_is_loop, self.oth_clobbers.clone()),
                barrier: propagate_joins(n, entry, frontier, entry_is_loop, self.barrier_blocks.clone()),
            }
        })
    }

    pub(in crate::v2::opt) fn has_dynamic_image_write(&self) -> bool {
        self.has_dynamic_image_write
    }

    fn record_mem(&mut self, m: &Module, a: &MemAccess, seen: &mut Vec<ValueId>, leaves: &mut Vec<DescLeaf>) {
        match a.space {
            MemSpace::Private => self.writes_private = true,
            MemSpace::Lds => self.writes_lds = true,
            MemSpace::Gds => self.writes_gds = true,
            MemSpace::Flat => self.writes_flat = true,
            MemSpace::Global => {
                self.writes_bda = true;
            }
            MemSpace::Scalar if a.descriptor.is_none() => self.writes_bda = true,
            MemSpace::Buffer | MemSpace::Scalar => {
                self.writes_buffer_uav = true;
            }
            MemSpace::Image => {
                if let Some(d) = a.descriptor {
                    let is_buf = matches!(
                        m.values.get(d.index()).map(|v| v.ty),
                        Some(Ty::Desc(DescKind::Buffer | DescKind::TypedBuffer))
                    );
                    if is_buf {
                        self.writes_buffer_uav = true;
                    } else if !self.has_any_global_buffer_write() {
                        self.record_desc(m, d, seen, leaves);
                    }
                }
            }
            MemSpace::CodeConst => self.writes_unknown_or_dynamic_buffer = true,
        }
    }

    fn record_desc(
        &mut self,
        m: &Module,
        d: ValueId,
        seen: &mut Vec<ValueId>,
        leaves: &mut Vec<DescLeaf>,
    ) {
        seen.clear();
        leaves.clear();
        let all_known = collect_desc_leaves(m, None, d, DESC_WALK_DEPTH, seen, leaves);
        let mut has_dynamic = false;
        for &leaf in leaves.iter() {
            match leaf {
                DescLeaf::Exact { binding, .. } => {
                    self.written_bindings.insert(binding);
                }
                DescLeaf::Dynamic { .. } => has_dynamic = true,
            }
        }
        if !all_known || has_dynamic || leaves.is_empty() {
            self.has_dynamic_image_write = true;
        }
    }

    pub(in crate::v2::opt) fn has_any_global_buffer_write(&self) -> bool {
        self.writes_flat || self.writes_bda || self.writes_buffer_uav || self.writes_unknown_or_dynamic_buffer
    }

    #[inline]
    fn buffer_desc_domain(&self, m: &Module, fwd: Option<&Forward>, d: ValueId) -> Domain {
        match resolve_ro_buffer_desc(m, fwd, d) {
            Some(RoDesc::Static(binding)) if !self.written_bindings.contains(&binding) => Domain::Immutable,
            Some(RoDesc::Dynamic) => Domain::Immutable,
            _ => Domain::Device,
        }
    }

    pub(in crate::v2::opt) fn load_domain(&self, m: &Module, fwd: Option<&Forward>, a: &MemAccess) -> Domain {
        self.load_domain_inner(m, fwd, a, None)
    }

    #[inline]
    pub(super) fn load_domain_cached(
        &self,
        m: &Module,
        fwd: Option<&Forward>,
        a: &MemAccess,
        ro_desc_cache: &mut FxMap<ValueId, Domain>,
    ) -> Domain {
        self.load_domain_inner(m, fwd, a, Some(ro_desc_cache))
    }

    #[inline]
    fn load_domain_inner(
        &self,
        m: &Module,
        fwd: Option<&Forward>,
        a: &MemAccess,
        ro_desc_cache: Option<&mut FxMap<ValueId, Domain>>,
    ) -> Domain {
        match a.space {
            MemSpace::CodeConst => Domain::Immutable,
            MemSpace::Lds => Domain::Lds,
            MemSpace::Gds | MemSpace::Private => Domain::Other,
            MemSpace::Flat => {
                if !self.has_any_global_buffer_write() && !self.writes_lds && !self.writes_private && !self.writes_gds {
                    Domain::Immutable
                } else {
                    Domain::Other
                }
            }
            MemSpace::Global | MemSpace::Scalar if a.descriptor.is_none() => {
                if !self.has_any_global_buffer_write() { Domain::Immutable } else { Domain::Device }
            }
            MemSpace::Buffer | MemSpace::Scalar | MemSpace::Global => {
                if self.has_any_global_buffer_write() {
                    return Domain::Device;
                }
                let Some(d) = a.descriptor else {
                    return Domain::Device;
                };
                if let Some(cache) = ro_desc_cache {
                    let key = fwd.map_or(d, |f| f.get(d));
                    if let Some(&dom) = cache.get(&key) {
                        return dom;
                    }
                    let dom = self.buffer_desc_domain(m, fwd, key);
                    cache.insert(key, dom);
                    dom
                } else {
                    self.buffer_desc_domain(m, fwd, d)
                }
            }
            MemSpace::Image => Domain::Device,
        }
    }
}
