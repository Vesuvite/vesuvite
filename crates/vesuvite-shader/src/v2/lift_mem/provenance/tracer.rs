use super::super::super::cfg::{BlockId, EdgeId};
use super::super::super::ir::{DescKind, FxMap, FxSet, LaneOp, MaskOp, Module, Op, ValueId};
#[cfg(test)]
use super::super::super::lift_cfg::Skeleton;
use super::super::super::lift_cfg::{Operand, SiteId};
use super::super::{Facts, role};
use super::address::{const_src, register_source, root_origin, waterfall_source};
use super::code_addr::same_type_source;
#[cfg(test)]
use super::waterfall::blocks_of;
use super::*;
use crate::gfx10::Fields;
use crate::{NativeProgram, ResourceType};

/// A constant buffer's `idxen` element is one 16-byte row (`cb[i]` is a float4); its declared stride is 0.
pub(crate) const CBV_ROW_BYTES: u32 = 16;

/// Read-only provenance over the skeleton: origins of every resource operand and fetch needs.
pub(crate) struct Plan {
    pub(super) fetches: FxMap<ValueId, Fetch>,
    pub(super) base_origins: Vec<(SiteId, (Origin, AccessUse))>,
    pub(super) sampler_origins: Vec<(SiteId, (Origin, AccessUse))>,
    /// Descriptor values each fetch site must materialize: `(kind, resource type)`.
    pub needs: FxMap<ValueId, Vec<(DescKind, ResourceType)>>,
    /// Fetches whose words are read as data, with the descriptor their `DescWord`s query.
    pub data: FxMap<ValueId, (DescKind, ResourceType)>,
}

/// The skeleton's module with each value in the block `seal` places it in: a site's slots and the values it pushed
/// in its block, a retype beside its source. Mask proofs read a lane op's exec and a value's dominance from its block;
/// a value queued at an earlier block head is placed later than seal places it, which only loses proofs.
#[cfg(test)]
pub(crate) fn placed(s: &Skeleton) -> Module {
    let m = s.module();
    let mut blocks = m.blocks.clone();
    let mut at = blocks_of(m);
    let mut site_block: FxMap<usize, usize> = FxMap::default();
    for site in (0..).map_while(|i| s.site(SiteId(i))) {
        let b = site.block.0;
        site_block.entry(site.offset).and_modify(|x| if *x != b { *x = usize::MAX }).or_insert(b);
        let values = site.defs.iter().map(|d| d.value).chain(site.effects.iter().map(|e| e.value));
        for v in values {
            if let (Some(blk), Some(slot)) = (blocks.get_mut(b), at.get_mut(v.index())) {
                blk.instructions.push(v);
                *slot = b;
            }
        }
    }
    // Ids grow along a retype chain and from a site's pushed values to its slots' users, so one pass places both.
    for i in 0..m.values.len() {
        if at[i] != usize::MAX || matches!(m.values[i].op, Op::Phi(_) | Op::Slot(_)) {
            continue;
        }
        let b = match m.values[i].op {
            Op::Bitcast(x) if at.get(x.index()).is_some_and(|&b| b != usize::MAX) => at[x.index()],
            _ => site_block.get(&m.values[i].offset).copied().unwrap_or(usize::MAX),
        };
        if b != usize::MAX {
            blocks[b].instructions.push(ValueId(i as u32));
            at[i] = b;
        }
    }
    Module {
        stage: m.stage,
        guest: m.guest,
        entry: m.entry,
        blocks,
        values: m.values.clone(),
        regions: m.regions.clone(),
        workgroup_size: m.workgroup_size,
        lds_bytes: m.lds_bytes,
        private_words: m.private_words,
        code_consts: m.code_consts.clone(),
        interface: m.interface.clone(),
    }
}

/// The value and dword each descriptor dword copies; a whole-value join and one join per register look alike.
pub(super) type Dwords = Vec<(ValueId, u8)>;

/// Phis one web walk may visit before the web counts as varying.
const WEB_PHIS: usize = 32;

pub(super) struct Tracer<'a> {
    pub(super) m: &'a Module,
    pub(super) native: &'a NativeProgram,
    fetches: &'a FxMap<ValueId, Fetch>,
    phi_block: std::cell::OnceCell<Vec<u32>>,
    visiting: FxSet<Dwords>,
    memo: FxMap<Dwords, Origin>,
    /// `settle` results by `(dword source, mask)`.
    settled: FxMap<((ValueId, u8), ValueId), (ValueId, u8)>,
    /// `a ⊆ b` proofs by `(a, b)`.
    within: FxMap<(ValueId, ValueId), bool>,
    /// Dominance for backedges and loop invariance, with the optimizer's mask-proof memo.
    placement: std::cell::OnceCell<super::super::super::opt::Placement>,
    pub(super) joins: u32,
    /// C-owned sites, scanned lazily only on the refusal path for v1's first-lane reasons.
    facts: &'a [Facts],
}

/// v1's reason (`resource::per_lane`) for a descriptor read from the first lane of what vector load `name` returned.
fn first_lane_of_load(name: &str) -> Option<&'static str> {
    if name.starts_with("ds_read") {
        Some("a descriptor read from the first lane of an LDS read")
    } else if name.starts_with("buffer_load") {
        Some("a descriptor read from the first lane of a buffer load")
    } else if name.starts_with("global_load") || name.starts_with("flat_load") {
        Some("a descriptor read from the first lane of a partial or mixed load")
    } else {
        None
    }
}

/// Lane-masked selects one `strip` walks through before it stops (fail-closed: the rest is traced unrestricted).
const STRIP_HOPS: usize = 64;

/// Mask algebra depth of one `a ⊆ b` proof.
const WITHIN_DEPTH: u32 = 6;

/// The mask `x` of a `LaneBit(x)` select condition.
pub(super) fn lane_mask(m: &Module, condition: ValueId) -> Option<ValueId> {
    m.values.get(condition.index())?;
    match &m.values[same_type_source(m, condition).index()].op {
        Op::Mask(MaskOp::LaneBit, a) => a.as_slice().first().copied(),
        _ => None,
    }
}

/// Two origins every lane reads alike: one join, or equal leaves (pending leaves alike whatever their reason).
fn same_origin(a: &Origin, b: &Origin) -> bool {
    match (a, b) {
        (Origin::Join(x), Origin::Join(y)) => x.id == y.id,
        (Origin::Join(_), _) | (_, Origin::Join(_)) => false,
        (Origin::Pending(_), Origin::Pending(_)) => true,
        _ => a == b,
    }
}

impl<'a> Tracer<'a> {
    #[cfg(test)]
    pub(super) fn new(
        m: &'a Module,
        native: &'a NativeProgram,
        fetches: &'a FxMap<ValueId, Fetch>,
        phi_block: FxMap<ValueId, BlockId>,
    ) -> Self {
        let mut dense = vec![u32::MAX; m.values.len()];
        for (v, b) in phi_block {
            if let Some(slot) = dense.get_mut(v.index()) {
                *slot = b.0 as u32;
            }
        }
        Tracer {
            m,
            native,
            fetches,
            phi_block: std::cell::OnceCell::from(dense),
            visiting: FxSet::default(),
            memo: FxMap::default(),
            settled: FxMap::default(),
            within: FxMap::default(),
            placement: std::cell::OnceCell::new(),
            joins: 0,
            facts: &[],
        }
    }

    pub(super) fn new_lazy(
        m: &'a Module,
        native: &'a NativeProgram,
        fetches: &'a FxMap<ValueId, Fetch>,
        facts: &'a [Facts],
    ) -> Self {
        Tracer {
            m,
            native,
            fetches,
            phi_block: std::cell::OnceCell::new(),
            visiting: FxSet::default(),
            memo: FxMap::default(),
            settled: FxMap::default(),
            within: FxMap::default(),
            placement: std::cell::OnceCell::new(),
            joins: 0,
            facts,
        }
    }

    fn placement(&self) -> &super::super::super::opt::Placement {
        self.placement.get_or_init(|| super::super::super::opt::Placement::of(self.m))
    }

    pub(super) fn phi_block_map(&self) -> &[u32] {
        self.phi_block.get_or_init(|| {
            let mut map = vec![u32::MAX; self.m.values.len()];
            for (i, b) in self.m.blocks.iter().enumerate() {
                for &id in &b.instructions {
                    match self.m.values[id.index()].op {
                        Op::Phi(_) => {
                            map[id.index()] = i as u32;
                        }
                        Op::DescriptorPhi(_) => {}
                        _ => break,
                    }
                }
            }
            map
        })
    }

    fn phi_block_of(&self, v: ValueId) -> Option<BlockId> {
        self.phi_block_map()
            .get(v.index())
            .copied()
            .filter(|&b| b != u32::MAX)
            .map(|b| BlockId(b as usize))
    }

    /// Why a descriptor dword read by `readfirstlane`/`readlane` from a vector load's result is refused, as in v1.
    fn first_lane_load(&self, (s, _): (ValueId, u8)) -> Option<&'static str> {
        let Op::Lane(LaneOp::ReadFirst | LaneOp::Read, args) = &self.m.values[s.index()].op else {
            return None;
        };
        let (def, _) = register_source(self.m, *args.as_slice().first()?, 0);
        let name = self.facts.iter().find_map(|f| {
            matches!(
                f.inst.encoding,
                crate::gfx10::Encoding::Mubuf
                    | crate::gfx10::Encoding::Global
                    | crate::gfx10::Encoding::Flat
                    | crate::gfx10::Encoding::Ds
            )
            .then(|| f.defs.iter().any(|d| d.2 == def).then(|| f.name()))
            .flatten()
        })?;
        first_lane_of_load(name)
    }

    fn within(&mut self, a: ValueId, b: ValueId) -> bool {
        let m = self.m;
        let loops = &self.placement.get_or_init(|| super::super::super::opt::Placement::of(m)).loops;
        *self
            .within
            .entry((a, b))
            .or_insert_with(|| super::super::super::opt::implies_in(m, loops, a, b, WITHIN_DEPTH))
    }

    /// A select join; one origin when both arms read alike, a pending leaf when both are stale.
    fn select(&mut self, condition: ValueId, anchor: ValueId, yes: Origin, no: Origin) -> Origin {
        if same_origin(&yes, &no) {
            return yes;
        }
        if let (Some(reason), Some(_)) = (pending_arm(&yes), pending_arm(&no)) {
            return Origin::Pending(reason);
        }
        self.join(Shape::Select {
            condition,
            anchor,
            yes,
            no,
        })
    }

    /// Dword `at` as lanes outside `lanes` see it: through every `Select(LaneBit(l), _, no)` with `l ⊆ lanes` to `no`.
    fn strip(&mut self, mut at: (ValueId, u8), lanes: ValueId) -> (ValueId, u8) {
        for _ in 0..STRIP_HOPS {
            let Op::Select { condition, no, .. } = self.m.values[at.0.index()].op else {
                break;
            };
            match lane_mask(self.m, condition) {
                Some(l) if self.within(l, lanes) => at = dword_source(self.m, no, at.1),
                _ => break,
            }
        }
        at
    }

    /// Dword `at` as lanes outside `lanes` see it, one register at a time: stripped, then through each one-register
    /// phi web whose every stripped arm is the web or one outside source.
    fn settle(&mut self, at: (ValueId, u8), lanes: ValueId) -> (ValueId, u8) {
        if let Some(&s) = self.settled.get(&(at, lanes)) {
            return s;
        }
        let mut s = self.strip(at, lanes);
        for _ in 0..STRIP_HOPS {
            match self.phi_web_source(&vec![s], Some(lanes)) {
                Some(only) => s = self.strip(only[0], lanes),
                None => break,
            }
        }
        self.settled.insert((at, lanes), s);
        s
    }

    /// The descriptor lanes outside `lanes` read from `srcs`, each register settled on its own.
    pub(super) fn outside_of(&mut self, srcs: Dwords, lanes: ValueId) -> Origin {
        let srcs: Dwords = srcs.into_iter().map(|at| self.settle(at, lanes)).collect();
        self.trace(srcs)
    }

    fn join(&mut self, shape: Shape) -> Origin {
        let id = OriginId(self.joins);
        self.joins += 1;
        Origin::join(id, shape, self.fetches)
    }

    /// The descriptor an access under EXEC `lanes` reads from operand `v`.
    pub(super) fn origin(&mut self, v: ValueId, dwords: u8, lanes: ValueId) -> Origin {
        let srcs: Dwords = (0..dwords).map(|d| dword_source(self.m, v, d)).collect();
        let srcs = waterfall_source(self.m, &srcs, lanes).unwrap_or(srcs);
        self.trace(srcs)
    }

    /// Dword `d` of each source's operand `pick`, through copies.
    fn project(&self, srcs: &Dwords, pick: impl Fn(&Op) -> Option<ValueId>) -> Option<Dwords> {
        srcs.iter()
            .map(|&(s, d)| pick(&self.m.values[s.index()].op).map(|x| dword_source(self.m, x, d)))
            .collect()
    }

    /// Each source tuple is traced once; a result cut at an enclosing cycle is reused as is, since every
    /// unfolding of a cycle still ends in a pending arm on it.
    pub(super) fn trace(&mut self, srcs: Dwords) -> Origin {
        if let Some(o) = self.memo.get(&srcs) {
            return o.clone();
        }
        if self.visiting.contains(&srcs) {
            return Origin::Pending("descriptor varies around a cycle");
        }
        let out = self.trace_once(&srcs);
        self.memo.insert(srcs, out.clone());
        out
    }

    fn trace_once(&mut self, srcs: &Dwords) -> Origin {
        let m = self.m;
        match &m.values[srcs[0].0.index()].op {
            Op::Select { condition, .. } => {
                let condition = *condition;
                if !srcs[1..].iter().all(|&(s, _)| {
                    matches!(m.values[s.index()].op, Op::Select { condition: c, .. } if c == condition)
                }) {
                    return self.leaves(srcs);
                }
                let yes = self.project(srcs, |op| match op {
                    Op::Select { yes, .. } => Some(*yes),
                    _ => None,
                });
                let no = self.project(srcs, |op| match op {
                    Op::Select { no, .. } => Some(*no),
                    _ => None,
                });
                let (Some(yes), Some(no)) = (yes, no) else {
                    return self.leaves(srcs);
                };
                let yes = self.trace(yes);
                let no = match lane_mask(m, condition) {
                    Some(lanes) => self.outside_of(no, lanes),
                    None => self.trace(no),
                };
                self.select(condition, srcs[0].0, yes, no)
            }
            _ => {
                let Some((anchor, arms)) = self.phi_arms(srcs) else {
                    return self.leaves(srcs);
                };
                let others: FxSet<&Dwords> = arms.iter().map(|a| &a.1).filter(|&a| a != srcs).collect();
                let only = match others.len() {
                    1 => others.into_iter().next().cloned(),
                    _ => self.phi_web_source(srcs, None),
                };
                let block = self.phi_block_of(anchor);
                self.visiting.insert(srcs.clone());
                let out = if let Some(only) = only {
                    self.trace(only)
                } else if let Some(block) = block {
                    let arms = arms
                        .into_iter()
                        .map(|(edge, arm)| (edge, self.trace(arm)))
                        .collect();
                    self.join(Shape::Phi {
                        phi: anchor,
                        block,
                        arms,
                    })
                } else {
                    Origin::Pending("descriptor phi outside a block head")
                };
                self.visiting.remove(srcs);
                out
            }
        }
    }

    /// The join phi of `srcs`: a dword phi every other dword phi sits beside or strictly dominates (v1's
    /// `resource::classify` rule). `None` without a phi, or with phis in blocks neither dominates.
    fn anchor(&self, srcs: &Dwords) -> Option<ValueId> {
        let m = self.m;
        let mut first = None;
        let mut many = false;
        for &(s, _) in srcs {
            if matches!(m.values[s.index()].op, Op::Phi(_)) {
                if first.is_none() {
                    first = Some(s);
                } else {
                    many = true;
                    break;
                }
            }
        }
        let first = first?;
        if !many {
            return Some(first);
        }
        let phi_block = self.phi_block_map();
        let placement = self.placement();
        let block = |p: ValueId| phi_block.get(p.index()).copied().unwrap_or(u32::MAX);
        srcs.iter()
            .map(|&(s, _)| s)
            .filter(|&s| matches!(m.values[s.index()].op, Op::Phi(_)))
            .find(|&c| {
                let cb = block(c);
                srcs.iter()
                    .map(|&(s, _)| s)
                    .filter(|&p| matches!(m.values[p.index()].op, Op::Phi(_)))
                    .all(|p| block(p) == cb || placement.invariant_at(p, c))
            })
    }

    /// `s` is a phi of `anchor`'s block over `anchor`'s edges, so each edge reads its own arm.
    fn joins_at(&self, s: ValueId, anchor: ValueId) -> bool {
        if s == anchor {
            return matches!(self.m.values[s.index()].op, Op::Phi(_));
        }
        let m = self.m;
        let (Op::Phi(arms), Op::Phi(first)) = (&m.values[s.index()].op, &m.values[anchor.index()].op) else {
            return false;
        };
        arms.len() == first.len()
            && arms.iter().map(|a| a.0).eq(first.iter().map(|a| a.0))
            && self.phi_block_of(s) == self.phi_block_of(anchor)
    }

    /// Each edge's arm tuple at the `anchor` join: a phi of its block takes that edge's arm, a dword strictly
    /// dominating it is the same instance on every edge. `None` when any dword is neither.
    fn phi_arms(&self, srcs: &Dwords) -> Option<(ValueId, Vec<(EdgeId, Dwords)>)> {
        let m = self.m;
        let anchor = self.anchor(srcs)?;
        let Op::Phi(first) = &m.values[anchor.index()].op else {
            return None;
        };
        let joined: Vec<bool> = srcs.iter().map(|&(s, _)| self.joins_at(s, anchor)).collect();
        if !(srcs.iter().zip(&joined)).all(|(&(s, _), &j)| j || self.placement().invariant_at(s, anchor)) {
            return None;
        }
        let arms = (first.iter().enumerate())
            .map(|(j, &(edge, _))| {
                let arm = (srcs.iter().zip(&joined))
                    .map(|(&(s, d), &at_join)| match &m.values[s.index()].op {
                        Op::Phi(arms) if at_join => dword_source(m, arms[j].1, d),
                        _ => (s, d),
                    })
                    .collect();
                (edge, arm)
            })
            .collect();
        Some((anchor, arms))
    }

    /// The one tuple outside a web of phis around `srcs`: every phi of the web copies it on every edge, around any
    /// cycle. The web is every phi reachable through phi arms, else the cycle through `srcs` (its strongly connected
    /// component, entered only along edges carrying that tuple). `None` with two outside tuples, none, or past
    /// `WEB_PHIS` phis. With `lanes`, each arm is first `strip`ped: the web as lanes outside `lanes` see it.
    pub(super) fn phi_web_source(&mut self, srcs: &Dwords, lanes: Option<ValueId>) -> Option<Dwords> {
        self.phi_arms(srcs)?;
        let mut graph: FxMap<Dwords, Vec<Dwords>> = FxMap::default();
        let mut work = vec![srcs.clone()];
        let mut leaves: FxSet<Dwords> = FxSet::default();
        while let Some(node) = work.pop() {
            if graph.contains_key(&node) {
                continue;
            }
            let Some((anchor, arms)) = self.phi_arms(&node) else {
                leaves.insert(node);
                continue;
            };
            if graph.len() >= WEB_PHIS {
                return None;
            }
            let arms: Vec<Dwords> = arms
                .into_iter()
                .enumerate()
                .map(|(j, (_, arm))| match lanes {
                    Some(l) if self.same_lanes_on_arm(&node, anchor, j, l) => arm.into_iter().map(|at| self.strip(at, l)).collect(),
                    _ => arm,
                })
                .collect();
            work.extend(arms.iter().filter(|&a| !graph.contains_key(a)).cloned());
            graph.insert(node, arms);
        }
        fn one<'a>(mut outside: impl Iterator<Item = &'a Dwords>) -> Option<Dwords> {
            let first = outside.next()?.clone();
            outside.all(|o| *o == first).then_some(first)
        }
        if let Some(only) = one(leaves.iter()) {
            return Some(only);
        }
        let mut cycle: FxSet<&Dwords> = FxSet::from_iter([srcs]);
        loop {
            let before = cycle.len();
            for (node, arms) in &graph {
                if arms.iter().any(|a| cycle.contains(a)) {
                    cycle.insert(node);
                }
            }
            if cycle.len() == before {
                break;
            }
        }
        one(cycle.iter().flat_map(|n| &graph[*n]).filter(|a| !cycle.contains(a)))
    }

    /// Lanes outside `lanes` on arm `j` of phi tuple `node` are the lanes outside it at the phi: a forward arm, or a
    /// backedge of a loop `lanes` is invariant across. A mask redefined per iteration may exclude a lane now that an
    /// earlier iteration's write took, so stripping across that backedge would drop the write (F383).
    /// Dwords invariant at `anchor` are one instance on every arm, so only its join phis are checked.
    fn same_lanes_on_arm(&self, node: &Dwords, anchor: ValueId, j: usize, lanes: ValueId) -> bool {
        let m = self.m;
        let lanes = same_type_source(m, lanes);
        node.iter().filter(|&&(s, _)| self.joins_at(s, anchor)).all(|&(phi, _)| {
            let Op::Phi(arms) = &m.values[phi.index()].op else {
                return false;
            };
            let Some(&(_, arm)) = arms.get(j) else {
                return false;
            };
            let placement = self.placement();
            !placement.back_arm(m, phi, arm) || placement.invariant_at(lanes, phi)
        })
    }

    fn leaves(&self, srcs: &Dwords) -> Origin {
        let dwords = srcs.len();
        let (first, d0) = srcs[0];
        if self.fetches.contains_key(&first)
            && srcs
                .iter()
                .enumerate()
                .all(|(i, &(s, d))| s == first && d == d0 + i as u8)
        {
            return Origin::Fetch {
                def: first,
                dword: d0,
            };
        }
        if let Some(root) = root_origin(self.m, self.native, srcs, true) {
            return root;
        }
        let loaded = srcs.iter().any(|&(s, _)| {
            matches!(
                self.m.values[s.index()].op,
                Op::Loaded(_) | Op::Extract { .. }
            ) || matches!(&self.m.values[s.index()].op, Op::Slot(_))
        });
        if dwords == 4
            && let [Some(a), Some(b), Some(c), Some(d)] = [0, 1, 2, 3].map(|k| const_src(self.m, srcs[k]))
        {
            return Origin::Immediate([a, b, c, d]);
        }
        if loaded {
            Origin::Pending("descriptor from an unresolved uniform load")
        } else if let Some(reason) = srcs.iter().find_map(|&s| self.first_lane_load(s)) {
            Origin::Pending(reason)
        } else {
            Origin::Pending("descriptor register holds data")
        }
    }
}

pub(super) fn writes_memory(name: &str) -> bool {
    name.contains("store") || name.contains("atomic")
}

const DUMMY_USE: (Operand, u8, AccessUse) = (
    role::BASE,
    0,
    AccessUse {
        kind: DescKind::Buffer,
        writes: false,
        scalar: false,
    },
);

/// Stack-allocated descriptor operands a site consumes (at most BASE and SAMPLER).
pub(crate) struct ResourceUses {
    items: [(Operand, u8, AccessUse); 2],
    len: u8,
}

impl ResourceUses {
    pub(crate) fn as_slice(&self) -> &[(Operand, u8, AccessUse)] {
        &self.items[..usize::from(self.len)]
    }
}

/// The descriptor operands a site consumes.
pub(crate) fn resource_uses(f: &Facts) -> ResourceUses {
    let mut out = ResourceUses {
        items: [DUMMY_USE; 2],
        len: 0,
    };
    let name = f.name();
    let writes = writes_memory(name);
    match &f.fields {
        Fields::Smem { base, .. } if name.starts_with("s_buffer_load") => {
            out.items[0] = (
                role::BASE,
                super::super::dwords(*base),
                AccessUse {
                    kind: DescKind::Buffer,
                    writes: false,
                    scalar: true,
                },
            );
            out.len = 1;
        }
        Fields::Buffer { format, .. } => {
            let typed = (format.is_some() || name.contains("_format_"))
                && !super::super::formatted_raw(&f.fields);
            out.items[0] = (
                role::BASE,
                4,
                AccessUse {
                    kind: super::super::buffer_kind(typed),
                    writes,
                    scalar: false,
                },
            );
            out.len = 1;
        }
        Fields::Image {
            rsrc, sampler, dim, ..
        } => {
            let kind = if name.contains("bvh") {
                DescKind::Bvh
            } else {
                DescKind::Image(super::super::image::shape(*dim))
            };
            out.items[0] = (
                role::BASE,
                super::super::dwords(*rsrc),
                AccessUse {
                    kind,
                    writes,
                    scalar: false,
                },
            );
            out.len = 1;
            if sampler.is_some() {
                out.items[1] = (
                    role::SAMPLER,
                    4,
                    AccessUse {
                        kind: DescKind::Sampler,
                        writes: false,
                        scalar: false,
                    },
                );
                out.len = 2;
            }
        }
        _ => {}
    }
    out
}
